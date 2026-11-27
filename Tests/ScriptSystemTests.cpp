#include "Engine/Core/Diagnostics.h"
#include "Engine/Core/Transform.h"
#include "Engine/ECS/Components/ScriptComponent.h"
#include "Engine/ECS/Registry.h"
#include "Engine/Scene/Scene.h"
#include "Engine/Scripting/Script.h"
#include "Engine/Scripting/ScriptRegistry.h"
#include "Engine/Scripting/ScriptEvents.h"
#include "Engine/Scripting/ScriptSystem.h"
#include "Engine/Scripting/ScriptTimers.h"

#include <gtest/gtest.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

class LifecycleTestScript final : public Engine::Script {
  public:
    static inline int created = 0;
    static inline int updated = 0;
    static inline int destroyed = 0;
    static inline int enabled = 0;
    static inline int disabled = 0;
    static inline float lastDeltaTime = 0.0F;

    static void reset() {
        created = 0;
        updated = 0;
        destroyed = 0;
        enabled = 0;
        disabled = 0;
        lastDeltaTime = 0.0F;
    }

    void onCreate() override {
        ++created;
    }
    void onUpdate(const float deltaTime) override {
        ++updated;
        lastDeltaTime = deltaTime;
    }
    void onDestroy() override {
        ++destroyed;
    }
    void onEnable() override {
        ++enabled;
    }
    void onDisable() override {
        ++disabled;
    }
};

class SceneAwareTestScript final : public Engine::Script {
  public:
    static inline std::string actorName;
    static inline bool foundInScene = false;
    static inline Engine::Physics* scenePhysics = nullptr;

    static void reset() {
        actorName.clear();
        foundInScene = false;
        scenePhysics = nullptr;
    }

    void onCreate() override {
        actorName = actor().name();
        foundInScene = scene().findActor(actorName).valid();
        scenePhysics = &physics();
    }

    void onUpdate(float) override {
        setPosition({0.0F, 7.0F, 0.0F});
    }
};

class ThrowingTestScript final : public Engine::Script {
  public:
    void onUpdate(float) override {
        throw std::runtime_error{"test failure"};
    }
};

class SelfDestroyingTestScript final : public Engine::Script {
  public:
    static inline int updates = 0;

    void onUpdate(float) override {
        ++updates;
        actor().destroy();
    }
};

class SpawningTestScript final : public Engine::Script {
  public:
    static inline int updates = 0;

    void onUpdate(float) override {
        ++updates;
        (void)actor().createChild("Spawned enemy");
    }
};

TEST(ScriptSystem, ManagesRuntimeLifecycleWithoutSpuriousTransformChanges) {
    LifecycleTestScript::reset();
    auto& scripts = Engine::ScriptRegistry::instance();
    scripts.registerClass<LifecycleTestScript>("LifecycleTestScript");
    Engine::ScriptSystem system{scripts};
    Engine::Registry registry;
    const auto entity = registry.create();
    registry.add<Engine::Transform>(entity);
    registry.add<Engine::ScriptComponent>(entity, Engine::ScriptComponent{"LifecycleTestScript"});
    const auto transformRevision = registry.componentRevision<Engine::Transform>();

    system.update(registry, 0.25F);
    auto& component = registry.get<Engine::ScriptComponent>(entity);
    EXPECT_EQ(LifecycleTestScript::created, 1);
    EXPECT_EQ(LifecycleTestScript::updated, 1);
    EXPECT_FLOAT_EQ(LifecycleTestScript::lastDeltaTime, 0.25F);
    EXPECT_EQ(registry.componentRevision<Engine::Transform>(), transformRevision);

    system.update(registry, 0.5F);
    EXPECT_EQ(LifecycleTestScript::created, 1);
    EXPECT_EQ(LifecycleTestScript::updated, 2);
    EXPECT_FLOAT_EQ(LifecycleTestScript::lastDeltaTime, 0.5F);

    component.className = "UnknownScript";
    system.update(registry, 1.0F);
    EXPECT_EQ(LifecycleTestScript::destroyed, 1);
}

TEST(ScriptSystem, SkipsDisabledAndEmptyScriptComponents) {
    LifecycleTestScript::reset();
    auto& scripts = Engine::ScriptRegistry::instance();
    scripts.registerClass<LifecycleTestScript>("LifecycleTestScript");
    Engine::ScriptSystem system{scripts};
    Engine::Registry registry;
    const auto disabled = registry.create();
    registry.add<Engine::ScriptComponent>(disabled, Engine::ScriptComponent{"LifecycleTestScript", false});
    const auto empty = registry.create();
    registry.add<Engine::ScriptComponent>(empty);

    system.update(registry, 0.1F);
    EXPECT_EQ(LifecycleTestScript::created, 0);
    EXPECT_EQ(LifecycleTestScript::updated, 0);
}

TEST(ScriptSystem, PreservesScriptStateAcrossDisableAndEnable) {
    LifecycleTestScript::reset();
    auto& scripts = Engine::ScriptRegistry::instance();
    scripts.registerClass<LifecycleTestScript>("EnableDisableLifecycleTestScript");
    Engine::ScriptSystem system{scripts};
    Engine::Registry registry;
    const auto entity = registry.create();
    registry.add<Engine::ScriptComponent>(entity, Engine::ScriptComponent{"EnableDisableLifecycleTestScript"});

    system.update(registry, 0.1F);
    auto& component = registry.get<Engine::ScriptComponent>(entity);
    component.enabled = false;
    system.update(registry, 0.1F);
    component.enabled = true;
    system.update(registry, 0.1F);

    EXPECT_EQ(LifecycleTestScript::created, 1);
    EXPECT_EQ(LifecycleTestScript::enabled, 2);
    EXPECT_EQ(LifecycleTestScript::disabled, 1);
    EXPECT_EQ(LifecycleTestScript::updated, 2);
}

TEST(ScriptSystem, ReportsMissingScriptWithContextOnlyOnce) {
    Engine::Diagnostics::instance().clear();
    Engine::Registry registry;
    const auto entity = registry.create();
    registry.add<Engine::ScriptComponent>(entity, Engine::ScriptComponent{"PlayerController"});
    Engine::ScriptSystem system{Engine::ScriptRegistry::instance()};

    system.update(registry, 0.1F);
    system.update(registry, 0.1F);

    const auto diagnostics = Engine::Diagnostics::instance().entries();
    ASSERT_EQ(diagnostics.size(), 1U);
    EXPECT_EQ(diagnostics.front().severity, Engine::DiagnosticSeverity::Warning);
    EXPECT_EQ(diagnostics.front().context.component, "ScriptComponent");
    EXPECT_EQ(diagnostics.front().context.object, "Entity " + std::to_string(entity));
    EXPECT_EQ(diagnostics.front().message,
              "Script PlayerController is not registered; register it or remove the component.");
    EXPECT_FALSE(diagnostics.front().context.suggestedAction.empty());
}

TEST(ScriptSystem, ReportsRuntimeScriptExceptionsInsteadOfPropagatingThem) {
    Engine::Diagnostics::instance().clear();
    auto& scripts = Engine::ScriptRegistry::instance();
    scripts.registerClass<ThrowingTestScript>("ThrowingTestScript", "Tests/ScriptSystemTests.cpp");
    Engine::Scene scene;
    const auto actor = scene.createActor("Broken controller");
    actor.addScript("ThrowingTestScript");

    Engine::ScriptSystem{scripts}.update(scene, 0.1F);

    const auto diagnostics = Engine::Diagnostics::instance().entries();
    ASSERT_EQ(diagnostics.size(), 1U);
    EXPECT_EQ(diagnostics.front().severity, Engine::DiagnosticSeverity::Error);
    EXPECT_EQ(diagnostics.front().context.object, "Broken controller");
    EXPECT_EQ(diagnostics.front().context.component, "ScriptComponent");
    EXPECT_EQ(diagnostics.front().context.file, "Tests/ScriptSystemTests.cpp");
    EXPECT_NE(diagnostics.front().message.find("test failure"), std::string::npos);
}

TEST(ScriptSystem, AttachesSceneAwareScriptsToTheirActor) {
    SceneAwareTestScript::reset();
    auto& scripts = Engine::ScriptRegistry::instance();
    scripts.registerClass<SceneAwareTestScript>("SceneAwareTestScript");
    Engine::Scene scene;
    const auto actor = scene.createActor("Scripted actor");
    actor.addScript("SceneAwareTestScript");

    Engine::ScriptSystem system{scripts};
    system.update(scene, 1.0F / 60.0F);
    EXPECT_EQ(SceneAwareTestScript::actorName, "Scripted actor");
    EXPECT_TRUE(SceneAwareTestScript::foundInScene);
    EXPECT_EQ(SceneAwareTestScript::scenePhysics, &scene.physics());
    EXPECT_FLOAT_EQ(actor.position().y(), 7.0F);
}

TEST(ScriptSystem, AllowsStructuralGameplayChangesDuringScriptUpdate) {
    SelfDestroyingTestScript::updates = 0;
    SpawningTestScript::updates = 0;
    auto& scripts = Engine::ScriptRegistry::instance();
    scripts.registerClass<SelfDestroyingTestScript>("SelfDestroyingTestScript");
    scripts.registerClass<SpawningTestScript>("SpawningTestScript");
    Engine::Scene scene;
    const auto doomed = scene.createActor("Doomed");
    const auto spawner = scene.createActor("Spawner");
    doomed.addScript("SelfDestroyingTestScript");
    spawner.addScript("SpawningTestScript");

    Engine::ScriptSystem{scripts}.update(scene, 0.1F);

    EXPECT_EQ(SelfDestroyingTestScript::updates, 1);
    EXPECT_EQ(SpawningTestScript::updates, 1);
    EXPECT_FALSE(doomed.valid());
    EXPECT_TRUE(scene.findActor("Spawned enemy").valid());
}


// ---------------------------------------------------------------------------
// High-level script API
// ---------------------------------------------------------------------------

TEST(ScriptTimers, RunsDelayedRepeatingAndCancelledCallbacks) {
    Engine::ScriptTimers timers;
    int once = 0;
    int repeated = 0;
    int cancelled = 0;
    timers.after(0.5F, [&] { ++once; });
    const auto repeating = timers.every(0.25F, [&] { ++repeated; });
    const auto doomed = timers.after(0.1F, [&] { ++cancelled; });
    EXPECT_TRUE(timers.cancel(doomed));
    EXPECT_FALSE(timers.cancel(doomed));

    timers.tick(0.3F);
    EXPECT_EQ(once, 0);
    EXPECT_EQ(repeated, 1);
    timers.tick(0.3F);
    EXPECT_EQ(once, 1);
    EXPECT_EQ(repeated, 2);
    EXPECT_TRUE(timers.active(repeating));
    // A long frame catches up on a repeating timer.
    timers.tick(0.75F);
    EXPECT_EQ(repeated, 5);
    EXPECT_EQ(once, 1);
    EXPECT_EQ(cancelled, 0);
    EXPECT_EQ(timers.size(), 1U);
}

TEST(ScriptTimers, CallbacksMayScheduleAndCancelTimers) {
    Engine::ScriptTimers timers;
    std::vector<int> order;
    Engine::TimerId self = Engine::NullTimerId;
    self = timers.every(0.1F, [&] {
        order.push_back(1);
        timers.after(0.1F, [&] { order.push_back(2); });
        EXPECT_TRUE(timers.cancel(self));
    });
    timers.tick(0.1F);
    timers.tick(0.1F);
    timers.tick(0.1F);
    EXPECT_EQ(order, (std::vector<int>{1, 2}));
    EXPECT_EQ(timers.size(), 0U);
}

struct TestDamageEvent {
    int amount{};
};

TEST(EventBus, DeliversTypedAndNamedEventsUntilUnsubscribed) {
    Engine::EventBus bus;
    int damage = 0;
    int named = 0;
    {
        auto typed = bus.subscribe<TestDamageEvent>([&](const TestDamageEvent& event) { damage += event.amount; });
        auto door = bus.subscribe("door.opened", [&] { ++named; });
        bus.publish(TestDamageEvent{3});
        bus.publish("door.opened");
        bus.publish(std::string{"door.opened"});
        bus.publish("other");
        EXPECT_EQ(bus.subscriberCount<TestDamageEvent>(), 1U);
    }
    bus.publish(TestDamageEvent{10});
    bus.publish("door.opened");
    EXPECT_EQ(damage, 3);
    EXPECT_EQ(named, 2);
    EXPECT_EQ(bus.subscriberCount<TestDamageEvent>(), 0U);
}

TEST(EventBus, HandlerMayUnsubscribeAnotherDuringDelivery) {
    Engine::EventBus bus;
    int first = 0;
    int second = 0;
    Engine::EventBus::Subscription later;
    auto early = bus.subscribe("tick", [&] {
        ++first;
        later.reset();
    });
    later = bus.subscribe("tick", [&] { ++second; });
    bus.publish("tick");
    bus.publish("tick");
    EXPECT_EQ(first, 2);
    EXPECT_EQ(second, 0);
}

class TimedTestScript final : public Engine::Script {
  public:
    static inline int fired = 0;
    static inline int updates = 0;
    static inline int lateUpdates = 0;
    static inline bool lateSawUpdate = false;

    void onCreate() override {
        after(0.5F, [this] {
            ++fired;
            setEnabled(false);
        });
    }
    void onUpdate(float) override {
        ++updates;
    }
    void onLateUpdate(float) override {
        ++lateUpdates;
        lateSawUpdate = updates == lateUpdates;
    }
};

TEST(ScriptApi, TimersRunBeforeUpdateAndCanDisableTheScript) {
    TimedTestScript::fired = 0;
    TimedTestScript::updates = 0;
    TimedTestScript::lateUpdates = 0;
    auto& scripts = Engine::ScriptRegistry::instance();
    scripts.registerClass<TimedTestScript>("TimedTestScript");
    Engine::Scene scene;
    const auto actor = scene.createActor("Timed");
    actor.addScript("TimedTestScript");
    Engine::ScriptSystem system{scripts};

    system.update(scene, 0.25F);
    system.update(scene, 0.25F); // timer fires and disables before onUpdate
    system.update(scene, 0.25F);
    EXPECT_EQ(TimedTestScript::fired, 1);
    EXPECT_EQ(TimedTestScript::updates, 1);
    EXPECT_EQ(TimedTestScript::lateUpdates, 1);
    EXPECT_TRUE(TimedTestScript::lateSawUpdate);
}

struct TestScoreEvent {
    int points{};
};

class ScoreKeeperTestScript final : public Engine::Script {
  public:
    int score = 0;
    void onCreate() override {
        on<TestScoreEvent>([this](const TestScoreEvent& event) { score += event.points; });
        on("reset", [this] { score = 0; });
    }
};

class ScorerTestScript final : public Engine::Script {
  public:
    static inline ScoreKeeperTestScript* keeper = nullptr;
    static inline ScoreKeeperTestScript* foundByType = nullptr;
    static inline Engine::Actor spawned;

    void onUpdate(float) override {
        keeper = getScript<ScoreKeeperTestScript>(find("Keeper"));
        foundByType = findScript<ScoreKeeperTestScript>();
        emit(TestScoreEvent{5});
        if (!spawned.valid())
            spawned = spawnWith<LifecycleTestScript>("Spawned", {1.0F, 2.0F, 3.0F});
    }
};

TEST(ScriptApi, ScriptsFindEachOtherAndCommunicateThroughEvents) {
    ScorerTestScript::keeper = nullptr;
    ScorerTestScript::foundByType = nullptr;
    ScorerTestScript::spawned = {};
    LifecycleTestScript::reset();
    auto& scripts = Engine::ScriptRegistry::instance();
    scripts.registerClass<ScoreKeeperTestScript>("ScoreKeeperTestScript");
    scripts.registerClass<ScorerTestScript>("ScorerTestScript");
    scripts.registerClass<LifecycleTestScript>("LifecycleTestScript");
    Engine::Scene scene;
    const auto keeperActor = scene.createActor("Keeper");
    keeperActor.addScript("ScoreKeeperTestScript");
    const auto scorer = scene.createActor("Scorer");
    scorer.addScript("ScorerTestScript");
    Engine::ScriptSystem system{scripts};

    system.update(scene, 0.1F);
    ASSERT_NE(ScorerTestScript::keeper, nullptr);
    EXPECT_EQ(ScorerTestScript::keeper, ScorerTestScript::foundByType);
    EXPECT_EQ(ScorerTestScript::keeper->score, 5);
    ASSERT_TRUE(ScorerTestScript::spawned.valid());
    EXPECT_FLOAT_EQ(ScorerTestScript::spawned.position().y(), 2.0F);

    system.update(scene, 0.1F);
    EXPECT_EQ(ScorerTestScript::keeper->score, 10);
    EXPECT_EQ(LifecycleTestScript::created, 1);
    Engine::EventBus::global().publish("reset");
    EXPECT_EQ(ScorerTestScript::keeper->score, 0);

    // Destroying the keeper ends its subscriptions.
    scene.destroy(keeperActor);
    EXPECT_EQ(Engine::EventBus::global().subscriberCount<TestScoreEvent>(), 0U);
    ScorerTestScript::spawned = {};
}

} // namespace
