#include "Engine/Scripting/ScriptSystem.h"

#include "ConsoleSource.h"
#include "Engine/Core/Diagnostics.h"
#include "Engine/ECS/Components/ScriptComponent.h"
#include "Engine/Scene/Components/IdentityComponents.h"
#include "Engine/Scene/Scene.h"

#include <exception>
#include <vector>

namespace Engine {
namespace {
std::string objectName(const Registry& registry, const Entity entity) {
    if (registry.has<NameComponent>(entity)) {
        return registry.get<NameComponent>(entity).value;
    }
    return "Entity " + std::to_string(entity);
}

// Names the scripted object and script class in console messages logged from
// one script callback. Names are looked up only if something is logged.
class ScriptConsoleScope final {
  public:
    // The name is read only if something is logged. Prefer the registry's
    // copy: a script callback that adds a ScriptComponent may move `className`.
    ScriptConsoleScope(const ScriptRegistry& scripts, const Registry& registry, const Entity entity,
                       const std::string& className)
        : owner_{&scripts, &registry, entity, stableName(scripts, className)}, source_{&owner_, &context},
          scope_{source_} {}

  private:
    static const std::string* stableName(const ScriptRegistry& scripts, const std::string& className) {
        const auto* descriptor = scripts.descriptor(className);
        return descriptor != nullptr ? &descriptor->name : &className;
    }

    struct Owner final {
        const ScriptRegistry* scripts;
        const Registry* registry;
        Entity entity;
        const std::string* className;
    };

    static DiagnosticContext context(const void* owner) {
        const auto& script = *static_cast<const Owner*>(owner);
        return {
            .subsystem = "Script",
            .object = objectName(*script.registry, script.entity),
            .component = *script.className,
            .file = script.scripts->sourceFile(*script.className).value_or(std::string{}),
            .suggestedAction = {},
        };
    }

    Owner owner_;
    ConsoleSource source_;
    ScopedConsoleSource scope_;
};
} // namespace

DiagnosticContext ScriptSystem::diagnosticContext(const Registry& registry, const Entity entity,
                                                  const ScriptComponent& component, std::string action) const {
    return {
        .subsystem = "ScriptSystem",
        .object = objectName(registry, entity),
        .component = "ScriptComponent",
        .file = scripts_.sourceFile(component.className).value_or("Source file registration not found"),
        .suggestedAction = std::move(action),
    };
}

void ScriptSystem::reportOnce(ScriptComponent& component, std::string key, const DiagnosticSeverity severity,
                              std::string message, DiagnosticContext context) {
    if (component.lastDiagnosticKey == key) {
        return;
    }
    component.lastDiagnosticKey = std::move(key);
    Diagnostics::instance().report(severity, std::move(message), std::move(context));
}

void ScriptSystem::destroyRuntime(const Registry& registry, const Entity entity, ScriptComponent& component) const {
    if (!component.runtime) {
        return;
    }
    const ScriptConsoleScope consoleScope{scripts_, registry, entity,
                                          component.runtimeClassName.empty() ? component.className
                                                                             : component.runtimeClassName};
    if (component.runtimeEnabled) {
        try {
            component.runtime->onDisable();
        } catch (const std::exception& error) {
            reportOnce(component, "disable:" + component.runtimeClassName, DiagnosticSeverity::Error,
                       "Script " + component.runtimeClassName + " threw an exception during onDisable: " + error.what(),
                       diagnosticContext(registry, entity, component, "Fix onDisable or remove the script component."));
        } catch (...) {
            reportOnce(component, "disable:" + component.runtimeClassName, DiagnosticSeverity::Error,
                       "Script " + component.runtimeClassName + " threw an unknown exception during onDisable.",
                       diagnosticContext(registry, entity, component, "Fix onDisable or remove the script component."));
        }
        component.runtimeEnabled = false;
    }
    try {
        component.runtime->onDestroy();
    } catch (const std::exception& error) {
        reportOnce(component, "destroy:" + component.runtimeClassName, DiagnosticSeverity::Error,
                   "Script " + component.runtimeClassName + " threw an exception during onDestroy: " + error.what(),
                   diagnosticContext(registry, entity, component, "Fix onDestroy or remove the script component."));
    } catch (...) {
        reportOnce(component, "destroy:" + component.runtimeClassName, DiagnosticSeverity::Error,
                   "Script " + component.runtimeClassName + " threw an unknown exception during onDestroy.",
                   diagnosticContext(registry, entity, component, "Fix onDestroy or remove the script component."));
    }
    component.runtime.reset();
    component.runtimeClassName.clear();
}

void ScriptSystem::disableRuntime(const Registry& registry, const Entity entity, ScriptComponent& component) const {
    if (!component.runtime || !component.runtimeEnabled) {
        return;
    }
    const ScriptConsoleScope consoleScope{scripts_, registry, entity,
                                          component.runtimeClassName.empty() ? component.className
                                                                             : component.runtimeClassName};
    try {
        component.runtime->onDisable();
        component.runtimeEnabled = false;
    } catch (const std::exception& error) {
        reportOnce(component, "disable:" + component.className, DiagnosticSeverity::Error,
                   "Script " + component.className + " threw an exception during onDisable: " + error.what(),
                   diagnosticContext(registry, entity, component, "Fix onDisable or remove the script component."));
    } catch (...) {
        reportOnce(component, "disable:" + component.className, DiagnosticSeverity::Error,
                   "Script " + component.className + " threw an unknown exception during onDisable.",
                   diagnosticContext(registry, entity, component, "Fix onDisable or remove the script component."));
    }
}

bool ScriptSystem::createRuntime(Registry& registry, const Entity entity, ScriptComponent& component,
                                 Scene* scene) const {
    component.runtime = scripts_.create(component.className);
    if (!component.runtime) {
        reportOnce(
            component, "missing:" + component.className, DiagnosticSeverity::Warning,
            "Script " + component.className + " is not registered; register it or remove the component.",
            diagnosticContext(registry, entity, component, "Register the script or remove the ScriptComponent."));
        return false;
    }
    component.runtimeClassName = component.className;
    component.lastDiagnosticKey.clear();
    const ScriptConsoleScope consoleScope{scripts_, registry, entity,
                                          component.runtimeClassName.empty() ? component.className
                                                                             : component.runtimeClassName};
    try {
        if (scene != nullptr) {
            component.runtime->attach(*scene, registry, entity);
        } else {
            component.runtime->attach(registry, entity);
        }
        scripts_.applyFields(component.className, component.fields, *component.runtime.instance);
        component.runtime->onCreate();
        if (component.hasHotReloadState) {
            component.runtime->loadHotReloadState(component.hotReloadState);
            component.hotReloadState.clear();
            component.hasHotReloadState = false;
        }
        return true;
    } catch (const std::exception& error) {
        reportOnce(component, "create:" + component.className, DiagnosticSeverity::Error,
                   "Script " + component.className + " threw an exception during onCreate: " + error.what(),
                   diagnosticContext(registry, entity, component, "Fix onCreate or remove the script component."));
    } catch (...) {
        reportOnce(component, "create:" + component.className, DiagnosticSeverity::Error,
                   "Script " + component.className + " threw an unknown exception during onCreate.",
                   diagnosticContext(registry, entity, component, "Fix onCreate or remove the script component."));
    }
    destroyRuntime(registry, entity, component);
    return false;
}

bool ScriptSystem::enableRuntime(const Registry& registry, const Entity entity, ScriptComponent& component) const {
    if (component.runtimeEnabled) {
        return true;
    }
    const ScriptConsoleScope consoleScope{scripts_, registry, entity,
                                          component.runtimeClassName.empty() ? component.className
                                                                             : component.runtimeClassName};
    try {
        component.runtime->onEnable();
        component.runtimeEnabled = true;
        return true;
    } catch (const std::exception& error) {
        reportOnce(component, "enable:" + component.className, DiagnosticSeverity::Error,
                   "Script " + component.className + " threw an exception during onEnable: " + error.what(),
                   diagnosticContext(registry, entity, component, "Fix onEnable or remove the script component."));
    } catch (...) {
        reportOnce(component, "enable:" + component.className, DiagnosticSeverity::Error,
                   "Script " + component.className + " threw an unknown exception during onEnable.",
                   diagnosticContext(registry, entity, component, "Fix onEnable or remove the script component."));
    }
    destroyRuntime(registry, entity, component);
    return false;
}

namespace {
// A callback may add a ScriptComponent elsewhere (spawnWith, addScript),
// which can move every ScriptComponent in the pool. Re-resolve before use.
ScriptComponent* resolveComponent(Registry& registry, const Entity entity, const Script* expected) {
    if (!registry.valid(entity) || !registry.has<ScriptComponent>(entity))
        return nullptr;
    auto& component = registry.get<ScriptComponent>(entity);
    return component.instance() == expected ? &component : nullptr;
}
} // namespace

bool ScriptSystem::updateRuntime(Registry& registry, const Entity entity, ScriptComponent& component,
                                 const float deltaTime) const {
    Script* const script = component.runtime.instance;
    const ScriptConsoleScope consoleScope{scripts_, registry, entity,
                                          component.runtimeClassName.empty() ? component.className
                                                                             : component.runtimeClassName};
    const char* phase = "onUpdate";
    try {
        // Timers fire first, so a callback's changes are visible to onUpdate.
        phase = "a timer callback";
        script->timers_.tick(deltaTime);
        const auto* current = resolveComponent(registry, entity, script);
        if (current == nullptr || !current->enabled) {
            return current != nullptr;
        }
        phase = "onUpdate";
        script->onUpdate(deltaTime);
        return true;
    } catch (const std::exception& error) {
        if (auto* current = resolveComponent(registry, entity, script)) {
            reportOnce(*current, "update:" + current->className, DiagnosticSeverity::Error,
                       "Script " + current->className + " threw an exception during " + phase + ": " + error.what(),
                       diagnosticContext(registry, entity, *current, "Fix onUpdate or remove the script component."));
        }
    } catch (...) {
        if (auto* current = resolveComponent(registry, entity, script)) {
            reportOnce(*current, "update:" + current->className, DiagnosticSeverity::Error,
                       "Script " + current->className + " threw an unknown exception during " + phase + ".",
                       diagnosticContext(registry, entity, *current, "Fix onUpdate or remove the script component."));
        }
    }
    if (auto* current = resolveComponent(registry, entity, script)) {
        destroyRuntime(registry, entity, *current);
    }
    return false;
}

void ScriptSystem::lateUpdateOne(Registry& registry, const Entity entity, ScriptComponent& component,
                                 const float deltaTime) const {
    // Only scripts that ran onUpdate this frame, and are still enabled, get a late update.
    if (!component.runtime || !component.runtimeEnabled || !component.enabled ||
        component.runtimeClassName != component.className) {
        return;
    }
    Script* const script = component.runtime.instance;
    const ScriptConsoleScope consoleScope{scripts_, registry, entity, component.runtimeClassName};
    std::string error;
    try {
        script->onLateUpdate(deltaTime);
        return;
    } catch (const std::exception& exception) {
        error = std::string{"an exception during onLateUpdate: "} + exception.what();
    } catch (...) {
        error = "an unknown exception during onLateUpdate.";
    }
    if (auto* current = resolveComponent(registry, entity, script)) {
        reportOnce(*current, "lateUpdate:" + current->className, DiagnosticSeverity::Error,
                   "Script " + current->className + " threw " + error,
                   diagnosticContext(registry, entity, *current, "Fix onLateUpdate or remove the script component."));
        destroyRuntime(registry, entity, *current);
    }
}

void ScriptSystem::updateOne(Registry& registry, const Entity entity, ScriptComponent& component, const float deltaTime,
                             Scene* scene) const {
    if (component.runtime && component.runtimeClassName != component.className) {
        destroyRuntime(registry, entity, component);
    }
    if (component.className.empty()) {
        return;
    }
    scripts_.syncFields(component);

    // Disabling preserves a script's runtime state. It will receive
    // onEnable on reactivation rather than being recreated.
    if (!component.enabled) {
        disableRuntime(registry, entity, component);
        return;
    }

    if (!component.runtime && !createRuntime(registry, entity, component, scene)) {
        return;
    }
    if (!enableRuntime(registry, entity, component)) {
        return;
    }
    (void)updateRuntime(registry, entity, component, deltaTime);
}

void ScriptSystem::update(Scene& scene, const float deltaTime) const {
    auto& registry = scene.registry();
    // A script is gameplay-facing code: it may destroy itself, spawn an
    // actor, or add/remove components.  Do not run it from a mutable view,
    // because Registry deliberately rejects those structural changes while
    // such a view is being iterated.  Capture the work list first, then
    // resolve every component again immediately before it is executed.
    std::vector<Entity> scriptedEntities;
    registry.view<ScriptComponent>(
        [&](const Entity entity, const ScriptComponent&) { scriptedEntities.push_back(entity); });
    scene.beginScriptUpdateCommands();
    try {
        for (const Entity entity : scriptedEntities) {
            if (!registry.valid(entity) || !registry.has<ScriptComponent>(entity)) {
                continue;
            }
            updateOne(registry, entity, registry.get<ScriptComponent>(entity), deltaTime, &scene);
        }
        for (const Entity entity : scriptedEntities) {
            if (registry.valid(entity) && registry.has<ScriptComponent>(entity)) {
                lateUpdateOne(registry, entity, registry.get<ScriptComponent>(entity), deltaTime);
            }
        }
    } catch (...) {
        scene.flushScriptUpdateCommands();
        throw;
    }
    scene.flushScriptUpdateCommands();
}

void ScriptSystem::update(Registry& registry, const float deltaTime) const {
    std::vector<Entity> scriptedEntities;
    registry.view<ScriptComponent>(
        [&](const Entity entity, const ScriptComponent&) { scriptedEntities.push_back(entity); });
    for (const Entity entity : scriptedEntities) {
        if (!registry.valid(entity) || !registry.has<ScriptComponent>(entity)) {
            continue;
        }
        updateOne(registry, entity, registry.get<ScriptComponent>(entity), deltaTime, nullptr);
    }
    for (const Entity entity : scriptedEntities) {
        if (registry.valid(entity) && registry.has<ScriptComponent>(entity)) {
            lateUpdateOne(registry, entity, registry.get<ScriptComponent>(entity), deltaTime);
        }
    }
}
} // namespace Engine
