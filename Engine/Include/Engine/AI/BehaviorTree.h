#pragma once

/**
 * @file BehaviorTree.h
 * @brief Small, allocation-light behaviour tree library (header only, templated on a context type).
 *
 *     struct Ctx { float health; bool hasTarget; };
 *     using namespace Engine::AI::BT;
 *     auto tree = makeTree<Ctx>(
 *         selector<Ctx>("root",
 *             sequence<Ctx>("fight", condition<Ctx>("has target", [](Ctx& c) { return c.hasTarget; }),
 *                                    action<Ctx>("shoot", [](Ctx& c, float dt) { return Status::Running; })),
 *             action<Ctx>("idle", [](Ctx&, float) { return Status::Running; })));
 *     tree.tick(ctx, dt);
 *
 * Nodes:
 *  - sequence / selector: with memory (resume the running child);
 *  - reactiveSequence / reactiveSelector: re-evaluate from the first child each tick and abort a running
 *    lower-priority branch when a higher one takes over (the classic "priority selector");
 *  - utilitySelector: scores children, runs the best, keeps it until it ends or a rival wins by a margin;
 *  - parallel, inverter, succeeder, failer, repeat, cooldown, timeout, guard, wait, condition, action.
 * The context is plain game data, so there are no string blackboard lookups on the hot path.
 */

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace Engine::AI::BT {

enum class Status : std::uint8_t { Success, Failure, Running };

template <class Ctx> class Node {
  public:
    explicit Node(std::string name = {}) : name_(std::move(name)) {}
    virtual ~Node() = default;
    Node(const Node&) = delete;
    Node& operator=(const Node&) = delete;

    Status tick(Ctx& ctx, const float dt) {
        const Status result = onTick(ctx, dt);
        last_ = result;
        if (result != Status::Running)
            onFinished(ctx);
        return result;
    }
    /** Called when the node is interrupted or the tree restarts. */
    virtual void abort(Ctx& ctx) {
        (void)ctx;
        last_ = Status::Failure;
    }
    [[nodiscard]] const std::string& name() const noexcept {
        return name_;
    }
    [[nodiscard]] Status lastStatus() const noexcept {
        return last_;
    }
    /** Children for debugging / editors. */
    virtual void forEachChild(const std::function<void(const Node&)>& fn) const {
        (void)fn;
    }

  protected:
    virtual Status onTick(Ctx& ctx, float dt) = 0;
    virtual void onFinished(Ctx& ctx) {
        (void)ctx;
    }

  private:
    std::string name_;
    Status last_ = Status::Failure;
};

template <class Ctx> using NodePtr = std::unique_ptr<Node<Ctx>>;

// ---------------------------------------------------------------------------------------------
// Leaves
// ---------------------------------------------------------------------------------------------

template <class Ctx> class ActionNode final : public Node<Ctx> {
  public:
    using Fn = std::function<Status(Ctx&, float)>;
    using AbortFn = std::function<void(Ctx&)>;
    ActionNode(std::string name, Fn fn, AbortFn onAbort = {})
        : Node<Ctx>(std::move(name)), fn_(std::move(fn)), abortFn_(std::move(onAbort)) {}
    void abort(Ctx& ctx) override {
        if (this->lastStatus() == Status::Running && abortFn_)
            abortFn_(ctx);
        Node<Ctx>::abort(ctx);
    }

  protected:
    Status onTick(Ctx& ctx, const float dt) override {
        return fn_(ctx, dt);
    }

  private:
    Fn fn_;
    AbortFn abortFn_;
};

template <class Ctx> class ConditionNode final : public Node<Ctx> {
  public:
    ConditionNode(std::string name, std::function<bool(Ctx&)> fn) : Node<Ctx>(std::move(name)), fn_(std::move(fn)) {}

  protected:
    Status onTick(Ctx& ctx, float) override {
        return fn_(ctx) ? Status::Success : Status::Failure;
    }

  private:
    std::function<bool(Ctx&)> fn_;
};

template <class Ctx> class WaitNode final : public Node<Ctx> {
  public:
    WaitNode(std::string name, const float seconds) : Node<Ctx>(std::move(name)), seconds_(seconds) {}
    void abort(Ctx& ctx) override {
        elapsed_ = 0.0F;
        Node<Ctx>::abort(ctx);
    }

  protected:
    Status onTick(Ctx&, const float dt) override {
        elapsed_ += dt;
        if (elapsed_ >= seconds_) {
            elapsed_ = 0.0F;
            return Status::Success;
        }
        return Status::Running;
    }

  private:
    float seconds_;
    float elapsed_ = 0.0F;
};

// ---------------------------------------------------------------------------------------------
// Composites
// ---------------------------------------------------------------------------------------------

template <class Ctx> class Composite : public Node<Ctx> {
  public:
    explicit Composite(std::string name) : Node<Ctx>(std::move(name)) {}
    Composite& add(NodePtr<Ctx> child) {
        children_.push_back(std::move(child));
        return *this;
    }
    void abort(Ctx& ctx) override {
        for (auto& child : children_)
            if (child->lastStatus() == Status::Running)
                child->abort(ctx);
        running_ = 0;
        Node<Ctx>::abort(ctx);
    }
    void forEachChild(const std::function<void(const Node<Ctx>&)>& fn) const override {
        for (const auto& child : children_)
            fn(*child);
    }
    [[nodiscard]] std::size_t runningChild() const noexcept {
        return running_;
    }

  protected:
    void onFinished(Ctx&) override {
        running_ = 0;
    }
    std::vector<NodePtr<Ctx>> children_;
    std::size_t running_ = 0;
};

/** Runs children in order until one fails. `reactive` re-checks earlier children every tick. */
template <class Ctx> class SequenceNode final : public Composite<Ctx> {
  public:
    SequenceNode(std::string name, const bool reactive) : Composite<Ctx>(std::move(name)), reactive_(reactive) {}

  protected:
    Status onTick(Ctx& ctx, const float dt) override {
        auto& children = this->children_;
        std::size_t start = reactive_ ? 0 : this->running_;
        for (std::size_t i = start; i < children.size(); ++i) {
            const Status status = children[i]->tick(ctx, dt);
            if (status == Status::Running) {
                if (reactive_ && this->running_ != i && this->running_ < children.size() && this->running_ > i)
                    children[this->running_]->abort(ctx);
                this->running_ = i;
                return Status::Running;
            }
            if (status == Status::Failure) {
                if (reactive_ && this->running_ < children.size() && this->running_ > i)
                    children[this->running_]->abort(ctx);
                return Status::Failure;
            }
        }
        return Status::Success;
    }

  private:
    bool reactive_;
};

/** Tries children in order until one does not fail. `reactive` makes earlier children interrupt later ones. */
template <class Ctx> class SelectorNode final : public Composite<Ctx> {
  public:
    SelectorNode(std::string name, const bool reactive) : Composite<Ctx>(std::move(name)), reactive_(reactive) {}

  protected:
    Status onTick(Ctx& ctx, const float dt) override {
        auto& children = this->children_;
        const std::size_t start = reactive_ ? 0 : this->running_;
        for (std::size_t i = start; i < children.size(); ++i) {
            const Status status = children[i]->tick(ctx, dt);
            if (status == Status::Running || status == Status::Success) {
                if (reactive_ && hadRunning_ && this->running_ != i && this->running_ < children.size())
                    children[this->running_]->abort(ctx);
                this->running_ = i;
                hadRunning_ = status == Status::Running;
                return status;
            }
        }
        hadRunning_ = false;
        return Status::Failure;
    }
    void onFinished(Ctx& ctx) override {
        Composite<Ctx>::onFinished(ctx);
        hadRunning_ = false;
    }

  private:
    bool reactive_;
    bool hadRunning_ = false;
};

enum class ParallelPolicy : std::uint8_t { RequireAll, RequireOne };

/** Ticks every child each frame. */
template <class Ctx> class ParallelNode final : public Composite<Ctx> {
  public:
    ParallelNode(std::string name, const ParallelPolicy success, const ParallelPolicy failure)
        : Composite<Ctx>(std::move(name)), success_(success), failure_(failure) {}

  protected:
    Status onTick(Ctx& ctx, const float dt) override {
        std::size_t succeeded = 0;
        std::size_t failed = 0;
        for (auto& child : this->children_) {
            switch (child->tick(ctx, dt)) {
            case Status::Success: ++succeeded; break;
            case Status::Failure: ++failed; break;
            case Status::Running: break;
            }
        }
        const std::size_t total = this->children_.size();
        const bool done = failure_ == ParallelPolicy::RequireOne ? failed > 0 : failed == total;
        if (done) {
            this->abort(ctx);
            return Status::Failure;
        }
        const bool win = success_ == ParallelPolicy::RequireOne ? succeeded > 0 : succeeded == total;
        if (win) {
            this->abort(ctx);
            return Status::Success;
        }
        return Status::Running;
    }

  private:
    ParallelPolicy success_;
    ParallelPolicy failure_;
};

/**
 * Utility selector: every child is paired with a scorer in [0,1]; the highest score runs. A running child
 * keeps the lead until a rival beats it by `hysteresis`, so behaviours do not flicker.
 */
template <class Ctx> class UtilitySelectorNode final : public Node<Ctx> {
  public:
    using Scorer = std::function<float(Ctx&)>;
    UtilitySelectorNode(std::string name, const float hysteresis)
        : Node<Ctx>(std::move(name)), hysteresis_(hysteresis) {}
    UtilitySelectorNode& add(Scorer scorer, NodePtr<Ctx> child) {
        entries_.push_back({std::move(scorer), std::move(child)});
        return *this;
    }
    void abort(Ctx& ctx) override {
        if (current_ < entries_.size() && entries_[current_].child->lastStatus() == Status::Running)
            entries_[current_].child->abort(ctx);
        current_ = npos;
        Node<Ctx>::abort(ctx);
    }
    void forEachChild(const std::function<void(const Node<Ctx>&)>& fn) const override {
        for (const auto& e : entries_)
            fn(*e.child);
    }
    [[nodiscard]] std::size_t chosen() const noexcept {
        return current_;
    }

    static constexpr std::size_t npos = static_cast<std::size_t>(-1);

  protected:
    Status onTick(Ctx& ctx, const float dt) override {
        float bestScore = -1.0F;
        std::size_t best = npos;
        float currentScore = -1.0F;
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            const float score = entries_[i].scorer(ctx);
            if (i == current_)
                currentScore = score;
            if (score > bestScore) {
                bestScore = score;
                best = i;
            }
        }
        if (best == npos || bestScore <= 0.0F) {
            abort(ctx);
            return Status::Failure;
        }
        std::size_t pick = best;
        if (current_ != npos && current_ < entries_.size() && currentScore > 0.0F &&
            bestScore < currentScore + hysteresis_)
            pick = current_;
        if (pick != current_ && current_ != npos && current_ < entries_.size())
            entries_[current_].child->abort(ctx);
        current_ = pick;
        const Status status = entries_[pick].child->tick(ctx, dt);
        if (status != Status::Running)
            current_ = npos;
        return status;
    }

  private:
    struct Entry {
        Scorer scorer;
        NodePtr<Ctx> child;
    };
    std::vector<Entry> entries_;
    float hysteresis_;
    std::size_t current_ = npos;
};

// ---------------------------------------------------------------------------------------------
// Decorators
// ---------------------------------------------------------------------------------------------

template <class Ctx> class Decorator : public Node<Ctx> {
  public:
    Decorator(std::string name, NodePtr<Ctx> child) : Node<Ctx>(std::move(name)), child_(std::move(child)) {}
    void abort(Ctx& ctx) override {
        if (child_->lastStatus() == Status::Running)
            child_->abort(ctx);
        Node<Ctx>::abort(ctx);
    }
    void forEachChild(const std::function<void(const Node<Ctx>&)>& fn) const override {
        fn(*child_);
    }

  protected:
    NodePtr<Ctx> child_;
};

enum class DecoratorKind : std::uint8_t { Inverter, Succeeder, Failer };

template <class Ctx> class ResultDecorator final : public Decorator<Ctx> {
  public:
    ResultDecorator(std::string name, const DecoratorKind kind, NodePtr<Ctx> child)
        : Decorator<Ctx>(std::move(name), std::move(child)), kind_(kind) {}

  protected:
    Status onTick(Ctx& ctx, const float dt) override {
        const Status status = this->child_->tick(ctx, dt);
        if (status == Status::Running)
            return status;
        switch (kind_) {
        case DecoratorKind::Inverter: return status == Status::Success ? Status::Failure : Status::Success;
        case DecoratorKind::Succeeder: return Status::Success;
        case DecoratorKind::Failer: return Status::Failure;
        }
        return status;
    }

  private:
    DecoratorKind kind_;
};

/** Repeats the child `count` times (0 = forever, never finishing). Fails if the child fails. */
template <class Ctx> class RepeatNode final : public Decorator<Ctx> {
  public:
    RepeatNode(std::string name, const int count, NodePtr<Ctx> child)
        : Decorator<Ctx>(std::move(name), std::move(child)), count_(count) {}
    void abort(Ctx& ctx) override {
        done_ = 0;
        Decorator<Ctx>::abort(ctx);
    }

  protected:
    Status onTick(Ctx& ctx, const float dt) override {
        const Status status = this->child_->tick(ctx, dt);
        if (status == Status::Failure) {
            done_ = 0;
            return Status::Failure;
        }
        if (status == Status::Success) {
            if (count_ > 0 && ++done_ >= count_) {
                done_ = 0;
                return Status::Success;
            }
        }
        return Status::Running;
    }

  private:
    int count_;
    int done_ = 0;
};

/** After the child finishes it cannot start again for `seconds`; fails while cooling down. */
template <class Ctx> class CooldownNode final : public Decorator<Ctx> {
  public:
    CooldownNode(std::string name, const float seconds, NodePtr<Ctx> child)
        : Decorator<Ctx>(std::move(name), std::move(child)), seconds_(seconds) {}
    /** Cooldowns run on the time passed to tick(). */
  protected:
    Status onTick(Ctx& ctx, const float dt) override {
        remaining_ -= dt;
        if (remaining_ > 0.0F && !running_)
            return Status::Failure;
        const Status status = this->child_->tick(ctx, dt);
        running_ = status == Status::Running;
        if (!running_)
            remaining_ = seconds_;
        return status;
    }

  private:
    float seconds_;
    float remaining_ = 0.0F;
    bool running_ = false;
};

/** Fails (and aborts the child) when it runs longer than `seconds`. */
template <class Ctx> class TimeoutNode final : public Decorator<Ctx> {
  public:
    TimeoutNode(std::string name, const float seconds, NodePtr<Ctx> child)
        : Decorator<Ctx>(std::move(name), std::move(child)), seconds_(seconds) {}
    void abort(Ctx& ctx) override {
        elapsed_ = 0.0F;
        Decorator<Ctx>::abort(ctx);
    }

  protected:
    Status onTick(Ctx& ctx, const float dt) override {
        elapsed_ += dt;
        if (elapsed_ > seconds_) {
            elapsed_ = 0.0F;
            this->child_->abort(ctx);
            return Status::Failure;
        }
        const Status status = this->child_->tick(ctx, dt);
        if (status != Status::Running)
            elapsed_ = 0.0F;
        return status;
    }

  private:
    float seconds_;
    float elapsed_ = 0.0F;
};

/** Runs the child only while the condition holds; aborts it the moment the condition turns false. */
template <class Ctx> class GuardNode final : public Decorator<Ctx> {
  public:
    GuardNode(std::string name, std::function<bool(Ctx&)> condition, NodePtr<Ctx> child)
        : Decorator<Ctx>(std::move(name), std::move(child)), condition_(std::move(condition)) {}

  protected:
    Status onTick(Ctx& ctx, const float dt) override {
        if (!condition_(ctx)) {
            if (this->child_->lastStatus() == Status::Running)
                this->child_->abort(ctx);
            return Status::Failure;
        }
        return this->child_->tick(ctx, dt);
    }

  private:
    std::function<bool(Ctx&)> condition_;
};

// ---------------------------------------------------------------------------------------------
// Builders
// ---------------------------------------------------------------------------------------------

template <class Ctx, class... Children>
NodePtr<Ctx> sequence(std::string name, Children&&... children) {
    auto node = std::make_unique<SequenceNode<Ctx>>(std::move(name), false);
    (node->add(std::forward<Children>(children)), ...);
    return node;
}
template <class Ctx, class... Children>
NodePtr<Ctx> reactiveSequence(std::string name, Children&&... children) {
    auto node = std::make_unique<SequenceNode<Ctx>>(std::move(name), true);
    (node->add(std::forward<Children>(children)), ...);
    return node;
}
template <class Ctx, class... Children>
NodePtr<Ctx> selector(std::string name, Children&&... children) {
    auto node = std::make_unique<SelectorNode<Ctx>>(std::move(name), false);
    (node->add(std::forward<Children>(children)), ...);
    return node;
}
template <class Ctx, class... Children>
NodePtr<Ctx> reactiveSelector(std::string name, Children&&... children) {
    auto node = std::make_unique<SelectorNode<Ctx>>(std::move(name), true);
    (node->add(std::forward<Children>(children)), ...);
    return node;
}
template <class Ctx, class... Children>
NodePtr<Ctx> parallel(std::string name, const ParallelPolicy success, const ParallelPolicy failure,
                      Children&&... children) {
    auto node = std::make_unique<ParallelNode<Ctx>>(std::move(name), success, failure);
    (node->add(std::forward<Children>(children)), ...);
    return node;
}
template <class Ctx> NodePtr<Ctx> action(std::string name, typename ActionNode<Ctx>::Fn fn,
                                         typename ActionNode<Ctx>::AbortFn onAbort = {}) {
    return std::make_unique<ActionNode<Ctx>>(std::move(name), std::move(fn), std::move(onAbort));
}
template <class Ctx> NodePtr<Ctx> condition(std::string name, std::function<bool(Ctx&)> fn) {
    return std::make_unique<ConditionNode<Ctx>>(std::move(name), std::move(fn));
}
template <class Ctx> NodePtr<Ctx> wait(std::string name, const float seconds) {
    return std::make_unique<WaitNode<Ctx>>(std::move(name), seconds);
}
template <class Ctx> NodePtr<Ctx> inverter(NodePtr<Ctx> child) {
    return std::make_unique<ResultDecorator<Ctx>>("not", DecoratorKind::Inverter, std::move(child));
}
template <class Ctx> NodePtr<Ctx> succeeder(NodePtr<Ctx> child) {
    return std::make_unique<ResultDecorator<Ctx>>("succeed", DecoratorKind::Succeeder, std::move(child));
}
template <class Ctx> NodePtr<Ctx> failer(NodePtr<Ctx> child) {
    return std::make_unique<ResultDecorator<Ctx>>("fail", DecoratorKind::Failer, std::move(child));
}
template <class Ctx> NodePtr<Ctx> repeat(const int count, NodePtr<Ctx> child) {
    return std::make_unique<RepeatNode<Ctx>>("repeat", count, std::move(child));
}
template <class Ctx> NodePtr<Ctx> cooldown(const float seconds, NodePtr<Ctx> child) {
    return std::make_unique<CooldownNode<Ctx>>("cooldown", seconds, std::move(child));
}
template <class Ctx> NodePtr<Ctx> timeout(const float seconds, NodePtr<Ctx> child) {
    return std::make_unique<TimeoutNode<Ctx>>("timeout", seconds, std::move(child));
}
template <class Ctx> NodePtr<Ctx> guard(std::string name, std::function<bool(Ctx&)> condition, NodePtr<Ctx> child) {
    return std::make_unique<GuardNode<Ctx>>(std::move(name), std::move(condition), std::move(child));
}

/** Owns a root node and drives it. */
template <class Ctx> class Tree final {
  public:
    Tree() = default;
    explicit Tree(NodePtr<Ctx> root) : root_(std::move(root)) {}
    Status tick(Ctx& ctx, const float dt) {
        return root_ ? root_->tick(ctx, dt) : Status::Failure;
    }
    void abort(Ctx& ctx) {
        if (root_)
            root_->abort(ctx);
    }
    [[nodiscard]] bool valid() const noexcept {
        return root_ != nullptr;
    }
    [[nodiscard]] const Node<Ctx>* root() const noexcept {
        return root_.get();
    }

  private:
    NodePtr<Ctx> root_;
};

template <class Ctx> Tree<Ctx> makeTree(NodePtr<Ctx> root) {
    return Tree<Ctx>(std::move(root));
}

} // namespace Engine::AI::BT
