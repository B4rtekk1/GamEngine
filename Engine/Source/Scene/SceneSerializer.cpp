#include "Engine/Scene/SceneSerializer.h"

#include "Engine/Assets/AssetManager.h"
#include "Engine/Core/Transform.h"
#include "Engine/ECS/Components/CameraComponent.h"
#include "Engine/ECS/Components/ColliderComponent.h"
#include "Engine/ECS/Components/ParticleEmitterComponent.h"
#include "Engine/ECS/Components/ProceduralCloudComponent.h"
#include "Engine/ECS/Components/ReflectionProbeComponent.h"
#include "Engine/ECS/Components/CharacterControllerComponent.h"
#include "Engine/ECS/Components/DestructibleComponent.h"
#include "Engine/ECS/Components/DecalComponent.h"
#include "Engine/AI/AISerialization.h"
#include "Engine/ECS/Components/ThermalSignatureComponent.h"
#include "Engine/ECS/Components/RigidbodyComponent.h"
#include "Engine/ECS/Components/ScriptComponent.h"
#include "Engine/ECS/Components/FlipbookEmitterComponent.h"
#include "Engine/ECS/Components/TerrainComponent.h"
#include "Engine/ECS/Components/TerrainStreamerComponent.h"
#include "Engine/ECS/Components/TerrainGrassComponent.h"
#include "Engine/ECS/Components/WaterBodyComponent.h"
#include "Engine/ECS/Components/WaterShapeComponent.h"
#include "Engine/ECS/Components/WindComponent.h"
#include "Engine/ECS/Registry.h"
#include "Engine/Project.h"
#include "Engine/Renderer/MeshRenderer.h"
#include "Engine/Renderer/Water/WaterSystem.h"
#include "Engine/Scene/Components/IdentityComponents.h"
#include "Engine/Scene/Components/LightComponent.h"
#include "Engine/Scene/Scene.h"
#include "Engine/Scene/TransformSystem.h"
#include "Engine/Scripting/ScriptRegistry.h"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <fstream>
#include <limits>
#include <type_traits>
#include <locale>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifndef SCENE_SERIALIZER_REGISTRY_ONLY
#define SCENE_SERIALIZER_SCENE_ONLY
#endif

// NOLINTBEGIN(readability-magic-numbers)

namespace Engine {
namespace {
constexpr std::size_t MaxMeshes = 1'000'000;
constexpr std::size_t MaxVertices = 50'000'000;

// 64-bit FNV-1a. Snapshot hashing only needs a stable, cheap content
// fingerprint; operator== still compares the bytes for exactness.
constexpr std::uint64_t SnapshotHashOffset = 1469598103934665603ULL;
constexpr std::uint64_t SnapshotHashPrime = 1099511628211ULL;

void hashSnapshotPayload(std::uint64_t& hash, const std::string& value) noexcept {
    for (const char character : value) {
        hash ^= static_cast<unsigned char>(character);
        hash *= SnapshotHashPrime;
    }
}

[[nodiscard]] std::uint64_t hashSnapshotPayload(const std::string& scene, const std::string& data) noexcept {
    std::uint64_t hash = SnapshotHashOffset;
    hashSnapshotPayload(hash, scene);
    hashSnapshotPayload(hash, data);
    return hash;
}
constexpr std::size_t MaxIndices = 150'000'000;
constexpr std::size_t MaxEntities = 10'000'000;
constexpr std::size_t FloatBufferSize = 32;
constexpr std::uint32_t LegacyFormatVersion = 11;
constexpr std::uint32_t TerrainFormatVersion = 12;
constexpr std::uint32_t EmissiveFormatVersion = 13;
constexpr std::uint32_t MaterialOverrideFormatVersion = 14;
constexpr std::uint32_t RigidbodyStateFormatVersion = 16;
constexpr std::uint32_t ScriptFieldsFormatVersion = 17;
constexpr std::uint32_t MaterialShaderFormatVersion = 18;
constexpr std::uint32_t ShaderGraphMaterialFormatVersion = 19;
constexpr std::uint32_t MaterialShaderSourceFormatVersion = 20;
constexpr std::uint32_t ReflectionProbeFormatVersion = 21;
constexpr std::uint32_t TerrainMaterialLayersFormatVersion = 22;
constexpr std::uint32_t WaterBodyFormatVersion = 23;
constexpr std::uint32_t WaterExecutionPolicyFormatVersion = 24;
constexpr std::uint32_t WaterExecutionTierFormatVersion = 25;
constexpr std::uint32_t DisplacementFormatVersion = 27;
constexpr std::uint32_t MaterialDisplacementFormatVersion = 28;
constexpr std::uint32_t GlassMaterialFormatVersion = 29;
// Glass destruction was removed in this version, together with the glass
// material fields; files 29-33 still carry glass components, which are read
// and discarded.
constexpr std::uint32_t GlassRemovedFormatVersion = 34;
// Glass material fields are written again (GlassPass); same layout as 29-33.
constexpr std::uint32_t GlassRestoredFormatVersion = 35;
// Materials end with their specular factor (KHR_materials_specular), which
// glass uses as its reflectivity.
constexpr std::uint32_t MaterialSpecularFormatVersion = 36;
// Point and spot lights end with their photometric profile and IES path.
constexpr std::uint32_t LightProfileFormatVersion = 37;
// Projected decals (DECAL) and thermal-vision heat (THERMAL_SIGNATURE).
constexpr std::uint32_t DecalFormatVersion = 38;
constexpr std::uint32_t TerrainDataVersion = 1;
constexpr std::array<char, 8> TerrainDataMagic{'G', 'E', 'T', 'E', 'R', 'R', '1', '\0'};

[[nodiscard]] const char* antialiasingName(const AntialiasingLevel level) {
    switch (level) {
    case AntialiasingLevel::Off:
        return "Off";
    case AntialiasingLevel::MSAA2x:
        return "MSAA2x";
    case AntialiasingLevel::MSAA4x:
        return "MSAA4x";
    case AntialiasingLevel::TAA:
        return "TAA";
    }
    return "TAA";
}

[[nodiscard]] AntialiasingLevel antialiasingFromMsaa(const std::uint32_t samples) {
    if (samples == 2)
        return AntialiasingLevel::MSAA2x;
    if (samples == 4)
        return AntialiasingLevel::MSAA4x;
    if (samples == 0)
        return AntialiasingLevel::Off;
    throw std::invalid_argument("MSAA samples must be 0, 2 or 4");
}

[[nodiscard]] std::uint32_t msaaFromAntialiasing(const AntialiasingLevel level) {
    return level == AntialiasingLevel::MSAA2x ? 2U : level == AntialiasingLevel::MSAA4x ? 4U : 0U;
}

[[nodiscard]] int terrainDataStreamSlot() {
    static const int slot = std::ios_base::xalloc();
    return slot;
}

[[noreturn]] void invalidScene(const std::string& message) {
    throw std::runtime_error("Invalid scene: " + message);
}

[[nodiscard]] std::filesystem::path terrainDataPath(const std::filesystem::path& scenePath) {
    return std::filesystem::path{scenePath.string() + ".terrain"};
}

void writeLittleEndianU32(std::ostream& output, const std::uint32_t value) {
    const std::array<char, 4> bytes{
        static_cast<char>(value & 0xFFU),
        static_cast<char>((value >> 8U) & 0xFFU),
        static_cast<char>((value >> 16U) & 0xFFU),
        static_cast<char>((value >> 24U) & 0xFFU),
    };
    output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

[[nodiscard]] std::uint32_t readLittleEndianU32(std::istream& input, const std::string_view description) {
    std::array<unsigned char, 4> bytes{};
    input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!input) {
        invalidScene("could not read " + std::string(description));
    }
    return static_cast<std::uint32_t>(bytes[0]) | (static_cast<std::uint32_t>(bytes[1]) << 8U) |
           (static_cast<std::uint32_t>(bytes[2]) << 16U) | (static_cast<std::uint32_t>(bytes[3]) << 24U);
}

void writeLittleEndianU64(std::ostream& output, const std::uint64_t value) {
    for (unsigned shift = 0; shift < 64; shift += 8) {
        output.put(static_cast<char>((value >> shift) & 0xFFU));
    }
}

[[nodiscard]] std::uint64_t readLittleEndianU64(std::istream& input, const std::string_view description) {
    std::uint64_t value = 0;
    for (unsigned shift = 0; shift < 64; shift += 8) {
        const int byte = input.get();
        if (byte == EOF) {
            invalidScene("could not read " + std::string(description));
        }
        value |= static_cast<std::uint64_t>(static_cast<unsigned char>(byte)) << shift;
    }
    return value;
}

[[nodiscard]] std::uint64_t terrainChecksum(const TerrainComponent& terrain) noexcept {
    std::uint64_t hash = 1469598103934665603ULL;
    const auto append = [&hash](const float value) {
        const auto bits = std::bit_cast<std::uint32_t>(value);
        for (unsigned shift = 0; shift < 32; shift += 8) {
            hash ^= (bits >> shift) & 0xFFU;
            hash *= 1099511628211ULL;
        }
    };
    for (const float value : terrain.heights) {
        append(value);
    }
    for (const Vec3& color : terrain.colors) {
        append(color.x());
        append(color.y());
        append(color.z());
    }
    return hash;
}

[[nodiscard]] std::uint64_t byteChecksum(const std::vector<std::uint8_t>& bytes) noexcept {
    std::uint64_t hash = 1469598103934665603ULL;
    for (const std::uint8_t byte : bytes) {
        hash ^= byte;
        hash *= 1099511628211ULL;
    }
    return hash;
}

void expect(std::istream& input, const std::string_view expected) {
    std::string token;
    input >> token;
    if (input.fail() || token != expected) {
        invalidScene("expected '" + std::string(expected) + "'");
    }
}

template <typename T> T read(std::istream& input, const std::string_view description) {
    T value{};
    input >> value;
    if (input.fail()) {
        invalidScene("could not read " + std::string(description));
    }
    return value;
}

float readFloat(std::istream& input, const std::string_view description) {
    const auto value = read<float>(input, description);
    if (!std::isfinite(value)) {
        invalidScene(std::string(description) + " must be finite");
    }
    return value;
}

std::size_t readCount(std::istream& input, const std::string_view description, const std::size_t maximum) {
    const auto value = read<unsigned long long>(input, description);
    if (value > maximum) {
        invalidScene(std::string(description) + " exceeds the supported limit");
    }
    return static_cast<std::size_t>(value);
}

bool readBool(std::istream& input, const std::string_view description) {
    const int value = read<int>(input, description);
    if (value != 0 && value != 1) {
        invalidScene(std::string(description) + " must be 0 or 1");
    }
    return value != 0;
}

Vec3 readVec3(std::istream& input, const std::string_view description) {
    return {
        readFloat(input, description),
        readFloat(input, description),
        readFloat(input, description),
    };
}

Math::Color readColor(std::istream& input, const std::string_view description) {
    const float red = readFloat(input, description);
    const float green = readFloat(input, description);
    const float blue = readFloat(input, description);
    return Math::Color::from_rgb(red, green, blue);
}

Math::Color readColorRgba(std::istream& input, const std::string_view description) {
    return {readFloat(input, std::string(description) + " red"), readFloat(input, std::string(description) + " green"),
            readFloat(input, std::string(description) + " blue"),
            readFloat(input, std::string(description) + " alpha")};
}

void writeFloat(std::ostream& output, const float value) {
    char buffer[FloatBufferSize];
    const auto result = std::to_chars(std::begin(buffer), std::end(buffer), value);
    if (result.ec != std::errc{}) {
        throw std::runtime_error("Could not format scene float");
    }
    output.write(buffer, result.ptr - buffer);
}

void writeVec3(std::ostream& output, const Vec3& value) {
    writeFloat(output, value.x());
    output << ' ';
    writeFloat(output, value.y());
    output << ' ';
    writeFloat(output, value.z());
}

void writeColor(std::ostream& output, const Math::Color& value) {
    writeFloat(output, value.r());
    output << ' ';
    writeFloat(output, value.g());
    output << ' ';
    writeFloat(output, value.b());
}

void writeColorRgba(std::ostream& output, const Math::Color& value) {
    writeFloat(output, value.r());
    output << ' ';
    writeFloat(output, value.g());
    output << ' ';
    writeFloat(output, value.b());
    output << ' ';
    writeFloat(output, value.a());
}

void writeScriptField(std::ostream& output, const std::string& name, const ScriptFieldValue& value) {
    output << "SCRIPT_FIELD " << std::quoted(name) << ' ';
    std::visit(
        [&]<typename T>(const T& typed) {
            using ValueType = std::decay_t<T>;
            if constexpr (std::is_same_v<ValueType, bool>) {
                output << "BOOL " << static_cast<int>(typed);
            } else if constexpr (std::is_same_v<ValueType, int>) {
                output << "INT " << typed;
            } else if constexpr (std::is_same_v<ValueType, float>) {
                output << "FLOAT ";
                writeFloat(output, typed);
            } else if constexpr (std::is_same_v<ValueType, double>) {
                output << "DOUBLE " << typed;
            } else if constexpr (std::is_same_v<ValueType, Vec3>) {
                output << "VEC3 ";
                writeVec3(output, typed);
            } else if constexpr (std::is_same_v<ValueType, Color>) {
                output << "COLOR ";
                writeColorRgba(output, typed);
            } else if constexpr (std::is_same_v<ValueType, std::string>) {
                output << "STRING " << std::quoted(typed);
            }
        },
        value);
    output << '\n';
}

void writeMaterial(std::ostream& output, const PBRMaterial& material) {
    writeColorRgba(output, material.baseColor);
    output << ' ';
    writeFloat(output, material.metallic);
    output << ' ';
    writeFloat(output, material.roughness);
    output << ' ';
    writeFloat(output, material.aoStrength);
    output << ' ' << material.baseColorTexture << ' ' << material.metallicRoughnessTexture << ' '
           << material.normalTexture << ' ';
    writeFloat(output, material.normalScale);
    output << ' ' << static_cast<int>(material.alphaMode) << ' ' << static_cast<int>(material.doubleSided) << ' ';
    writeFloat(output, material.alphaCutoff);
    output << ' ';
    writeColorRgba(output, material.emissiveColor);
    output << ' ';
    writeFloat(output, material.emissiveIntensity);
    output << ' ' << material.emissiveTexture << ' ' << material.displacementTexture << ' ';
    writeFloat(output, material.displacementScale);
    output << ' ';
    writeFloat(output, material.displacementOffset);
    output << ' ';
    writeFloat(output, material.transmission);
    output << ' ';
    writeFloat(output, material.ior);
    output << ' ';
    writeFloat(output, material.thickness);
    output << ' ';
    writeColorRgba(output, material.attenuationColor);
    output << ' ';
    writeFloat(output, material.attenuationDistance);
    output << ' ';
    writeFloat(output, material.dirtIntensity);
    output << ' ' << material.transmissionTexture << ' ' << material.thicknessTexture << ' ' << material.dirtTexture;
    for (const auto& uv : material.glassTextureTransforms) {
        output << ' ' << static_cast<unsigned>(uv.texCoord) << ' ';
        writeFloat(output, uv.offsetX);
        output << ' ';
        writeFloat(output, uv.offsetY);
        output << ' ';
        writeFloat(output, uv.scaleX);
        output << ' ';
        writeFloat(output, uv.scaleY);
        output << ' ';
        writeFloat(output, uv.rotation);
    }
    output << ' ';
    writeFloat(output, material.specular);
}

// Consumes a glass component written before glass was removed, field for
// field in its original order, so the rest of the entity still parses.
void skipLegacyGlassComponent(std::istream& input, const std::string_view component, const std::uint32_t version) {
    if (component == "GLASS_FRAGMENT_BINDING") {
        static_cast<void>(read<std::uint64_t>(input, "legacy glass pane uuid"));
        static_cast<void>(read<unsigned>(input, "legacy glass fragment index"));
        return;
    }
    if (component == "GLASS_DEBRIS") {
        static_cast<void>(readFloat(input, "legacy glass debris lifetime"));
        return;
    }
    for (int value = 0; value < 5; ++value) // size x/y, thickness, threshold, density
        static_cast<void>(readFloat(input, "legacy glass setting"));
    for (int value = 0; value < 3; ++value) // fragment budget, physics budget, seed
        static_cast<void>(read<unsigned>(input, "legacy glass setting"));
    static_cast<void>(readFloat(input, "legacy glass lifetime"));
    static_cast<void>(read<bool>(input, "legacy glass fractured"));
    static_cast<void>(read<bool>(input, "legacy glass destroyed"));
    const auto fragmentCount = readCount(input, "legacy glass fragments", 128);
    const auto bondCount = readCount(input, "legacy glass bonds", 8192);
    if (version >= 31)
        static_cast<void>(read<bool>(input, "legacy glass physical support"));
    std::size_t crackCount = 0;
    if (version >= 33) {
        for (int value = 0; value < 4; ++value) // type, support, support edges, layers
            static_cast<void>(read<unsigned>(input, "legacy glass setting"));
        for (int value = 0; value < 3; ++value) // bond strength, crack width, accumulated energy
            static_cast<void>(readFloat(input, "legacy glass setting"));
        static_cast<void>(read<unsigned>(input, "legacy glass render state"));
        static_cast<void>(read<unsigned>(input, "legacy glass impact count"));
        crackCount = readCount(input, "legacy glass cracks", 128);
    }
    for (std::size_t fragment = 0; fragment < fragmentCount; ++fragment) {
        for (int value = 0; value < 4; ++value) // center x/y, area, damage
            static_cast<void>(readFloat(input, "legacy glass fragment"));
        static_cast<void>(read<bool>(input, "legacy glass fragment attached"));
        static_cast<void>(read<bool>(input, "legacy glass fragment support"));
        if (version >= 33) {
            static_cast<void>(readFloat(input, "legacy glass fragment anchor damage"));
            const auto layers = readCount(input, "legacy glass fragment layers", 16);
            for (std::size_t layer = 0; layer < layers; ++layer)
                static_cast<void>(readFloat(input, "legacy glass fragment layer damage"));
        }
        const auto points = readCount(input, "legacy glass fragment vertices", 256);
        for (std::size_t point = 0; point < points * 2; ++point)
            static_cast<void>(readFloat(input, "legacy glass fragment vertex"));
    }
    for (std::size_t bond = 0; bond < bondCount; ++bond) {
        static_cast<void>(read<unsigned>(input, "legacy glass bond first"));
        static_cast<void>(read<unsigned>(input, "legacy glass bond second"));
        for (int value = 0; value < 3; ++value) // center x/y, damage
            static_cast<void>(readFloat(input, "legacy glass bond"));
        if (version >= 33) {
            for (int value = 0; value < 7; ++value) // edge, length, strength, accumulated damage
                static_cast<void>(readFloat(input, "legacy glass bond"));
            static_cast<void>(read<bool>(input, "legacy glass bond broken"));
        }
    }
    for (std::size_t crack = 0; crack < crackCount; ++crack) {
        for (int value = 0; value < 4; ++value) // position x/y, radius, intensity
            static_cast<void>(readFloat(input, "legacy glass crack"));
        static_cast<void>(read<unsigned>(input, "legacy glass crack seed"));
    }
}

PBRMaterial readMaterial(std::istream& input, const std::uint32_t version) {
    PBRMaterial material;
    material.baseColor = readColorRgba(input, "material base color");
    material.metallic = readFloat(input, "material metallic");
    material.roughness = readFloat(input, "material roughness");
    material.aoStrength = readFloat(input, "material AO strength");
    material.baseColorTexture = read<std::int32_t>(input, "base-color texture index");
    material.metallicRoughnessTexture = read<std::int32_t>(input, "metallic-roughness texture index");
    material.normalTexture = read<std::int32_t>(input, "normal texture index");
    material.normalScale = readFloat(input, "normal scale");
    const int alphaMode = read<int>(input, "alpha mode");
    if (alphaMode < 0 || alphaMode > static_cast<int>(AlphaMode::Blend)) {
        throw std::runtime_error("invalid material alpha mode");
    }
    material.alphaMode = static_cast<AlphaMode>(alphaMode);
    material.doubleSided = readBool(input, "double-sided flag");
    material.alphaCutoff = readFloat(input, "alpha cutoff");
    if (version >= EmissiveFormatVersion) {
        material.emissiveColor = readColorRgba(input, "material emissive color");
        material.emissiveIntensity = readFloat(input, "material emissive intensity");
        material.emissiveTexture = read<std::int32_t>(input, "emissive texture index");
    }
    if (version >= MaterialDisplacementFormatVersion) {
        material.displacementTexture = read<std::int32_t>(input, "material displacement texture index");
    }
    if (version >= DisplacementFormatVersion) {
        material.displacementScale = readFloat(input, "material displacement scale");
        material.displacementOffset = readFloat(input, "material displacement offset");
    }
    if ((version >= GlassMaterialFormatVersion && version < GlassRemovedFormatVersion) ||
        version >= GlassRestoredFormatVersion) {
        material.transmission = readFloat(input, "glass transmission");
        material.ior = readFloat(input, "glass IOR");
        material.thickness = readFloat(input, "glass thickness");
        material.attenuationColor = readColorRgba(input, "glass attenuation color");
        material.attenuationDistance = readFloat(input, "glass attenuation distance");
        material.dirtIntensity = readFloat(input, "glass dirt intensity");
        material.transmissionTexture = read<std::int32_t>(input, "glass transmission texture");
        material.thicknessTexture = read<std::int32_t>(input, "glass thickness texture");
        material.dirtTexture = read<std::int32_t>(input, "glass dirt texture");
        for (auto& uv : material.glassTextureTransforms) {
            const auto set = read<unsigned>(input, "glass UV set");
            if (set > 1)
                invalidScene("invalid glass UV set");
            uv.texCoord = static_cast<std::uint8_t>(set);
            uv.offsetX = readFloat(input, "glass UV offset X");
            uv.offsetY = readFloat(input, "glass UV offset Y");
            uv.scaleX = readFloat(input, "glass UV scale X");
            uv.scaleY = readFloat(input, "glass UV scale Y");
            uv.rotation = readFloat(input, "glass UV rotation");
        }
        const auto unit = [](const float value) { return value >= 0.0F && value <= 1.0F; };
        if (!unit(material.transmission) || material.ior < 1.0F || material.thickness < 0.0F ||
            material.attenuationDistance < 0.0F || !unit(material.dirtIntensity) ||
            !unit(material.attenuationColor.r()) || !unit(material.attenuationColor.g()) ||
            !unit(material.attenuationColor.b()))
            invalidScene("invalid glass material");
    }
    if (version >= MaterialSpecularFormatVersion) {
        material.specular = readFloat(input, "material specular factor");
        if (!(material.specular >= 0.0F) || material.specular > 100.0F)
            invalidScene("invalid material specular factor");
    }
    return material;
}

void writeParticleEmitter(std::ostream& output, const Particles::ParticleEmitter& emitter) {
    writeVec3(output, emitter.position);
    output << ' ';
    writeVec3(output, emitter.minVelocity);
    output << ' ';
    writeVec3(output, emitter.maxVelocity);
    output << ' ';
    writeColorRgba(output, emitter.color);
    output << ' ';
    writeFloat(output, emitter.minLifeTime);
    output << ' ';
    writeFloat(output, emitter.maxLifeTime);
    output << ' ';
    writeFloat(output, emitter.minSize);
    output << ' ';
    writeFloat(output, emitter.maxSize);
    output << ' ';
    writeFloat(output, emitter.spawnRate);
}

void writeFlipbookEmitter(std::ostream& output, const Particles::FlipbookEmitter& emitter) {
    writeParticleEmitter(output, emitter);
    output << ' ';
    writeFloat(output, emitter.buoyancy);
    output << ' ';
    writeFloat(output, emitter.drag);
    output << ' ';
    writeFloat(output, emitter.turbulence);
    output << ' ';
    writeFloat(output, emitter.collisionRadius);
    const Particles::FlipbookSettings& flipbook = emitter.flipbook;
    output << ' ' << std::quoted(flipbook.texture) << ' ' << flipbook.columns << ' ' << flipbook.rows << ' '
           << flipbook.firstFrame << ' ' << flipbook.lastFrame << ' ';
    writeFloat(output, flipbook.brightness);
    output << ' ';
    writeFloat(output, flipbook.emission);
    output << ' ';
    writeFloat(output, flipbook.ambientInfluence);
}

void writeCollider(std::ostream& output, const ColliderComponent& collider) {
    output << static_cast<int>(collider.shape.index()) << ' ';
    writeVec3(output, collider.offset);
    output << ' ' << static_cast<int>(collider.isTrigger) << ' ';
    writeFloat(output, collider.friction);
    output << ' ';
    writeFloat(output, collider.restitution);
    std::visit(
        [&output]<typename T>(const T& shape) {
            using Shape = std::decay_t<T>;
            if constexpr (std::is_same_v<Shape, BoxCollider> || std::is_same_v<Shape, RampCollider>) {
                output << ' ';
                writeVec3(output, shape.halfExtents);
            } else if constexpr (std::is_same_v<Shape, SphereCollider>) {
                output << ' ';
                writeFloat(output, shape.radius);
            } else if constexpr (std::is_same_v<Shape, CapsuleCollider>) {
                output << ' ';
                writeFloat(output, shape.radius);
                output << ' ';
                writeFloat(output, shape.height);
            }
        },
        collider.shape);
    output << '\n';
}

void writeRigidbody(std::ostream& output, const RigidbodyComponent& body) {
    output << static_cast<int>(body.type) << ' ';
    writeFloat(output, body.mass);
    output << ' ';
    writeFloat(output, body.linearDamping);
    output << ' ';
    writeFloat(output, body.angularDamping);
    output << ' ';
    output << static_cast<int>(body.useGravity) << ' ' << static_cast<int>(body.fixedRotation);
    output << '\n';
}

RigidbodyComponent readRigidbody(std::istream& input, const std::uint32_t version) {
    RigidbodyComponent body;
    const int type = read<int>(input, "rigidbody type");
    if (type < static_cast<int>(RigidbodyType::Static) || type > static_cast<int>(RigidbodyType::Kinematic)) {
        invalidScene("unknown rigidbody type");
    }
    body.type = static_cast<RigidbodyType>(type);
    body.mass = readFloat(input, "rigidbody mass");
    body.linearDamping = readFloat(input, "rigidbody linear damping");
    body.angularDamping = readFloat(input, "rigidbody angular damping");
    body.useGravity = readBool(input, "rigidbody gravity flag");
    body.fixedRotation = readBool(input, "rigidbody fixed-rotation flag");
    // v15 and earlier persisted runtime velocity in the configuration
    // record. It is now mirrored by RigidbodyState, so discard it.
    if (version < RigidbodyStateFormatVersion) {
        static_cast<void>(readVec3(input, "legacy rigidbody linear velocity"));
        static_cast<void>(readVec3(input, "legacy rigidbody angular velocity"));
    }
    if (body.mass <= 0.0F || body.linearDamping < 0.0F || body.angularDamping < 0.0F) {
        invalidScene("rigidbody values are invalid");
    }
    return body;
}

ColliderComponent readCollider(std::istream& input) {
    const int type = read<int>(input, "collider shape");
    if (type < 0 || type > 4) {
        invalidScene("unknown collider shape");
    }
    ColliderComponent collider;
    collider.offset = readVec3(input, "collider offset");
    collider.isTrigger = readBool(input, "collider trigger flag");
    collider.friction = readFloat(input, "collider friction");
    collider.restitution = readFloat(input, "collider restitution");
    if (collider.friction < 0.0F || collider.restitution < 0.0F || collider.restitution > 1.0F) {
        invalidScene("collider material values are invalid");
    }
    if (type == 0) {
        collider.shape = BoxCollider{readVec3(input, "box collider half extents")};
        if (std::get<BoxCollider>(collider.shape).halfExtents.x() <= 0.0F ||
            std::get<BoxCollider>(collider.shape).halfExtents.y() <= 0.0F ||
            std::get<BoxCollider>(collider.shape).halfExtents.z() <= 0.0F) {
            invalidScene("box collider half extents must be positive");
        }
    } else if (type == 1) {
        collider.shape = SphereCollider{readFloat(input, "sphere collider radius")};
        if (std::get<SphereCollider>(collider.shape).radius <= 0.0F) {
            invalidScene("sphere collider radius must be positive");
        }
    } else if (type == 2) {
        collider.shape = CapsuleCollider{
            readFloat(input, "capsule collider radius"),
            readFloat(input, "capsule collider height"),
        };
        const auto& capsule = std::get<CapsuleCollider>(collider.shape);
        if (capsule.radius <= 0.0F || capsule.height <= 0.0F) {
            invalidScene("capsule collider dimensions must be positive");
        }
    } else if (type == 3) {
        collider.shape = RampCollider{readVec3(input, "ramp collider half extents")};
        const auto& ramp = std::get<RampCollider>(collider.shape);
        if (ramp.halfExtents.x() <= 0.0F || ramp.halfExtents.y() <= 0.0F || ramp.halfExtents.z() <= 0.0F) {
            invalidScene("ramp collider half extents must be positive");
        }
    } else {
        // The renderer mesh is assigned after all entity components
        // have been decoded, so its shared geometry is not duplicated
        // in the collider record.
        collider.shape = MeshCollider{};
    }
    return collider;
}

Particles::ParticleEmitter readParticleEmitter(std::istream& input) {
    Particles::ParticleEmitter emitter;
    emitter.position = readVec3(input, "particle emitter position");
    emitter.minVelocity = readVec3(input, "particle emitter minimum velocity");
    emitter.maxVelocity = readVec3(input, "particle emitter maximum velocity");
    emitter.color = readColorRgba(input, "particle emitter color");
    emitter.minLifeTime = readFloat(input, "particle emitter minimum lifetime");
    emitter.maxLifeTime = readFloat(input, "particle emitter maximum lifetime");
    emitter.minSize = readFloat(input, "particle emitter minimum size");
    emitter.maxSize = readFloat(input, "particle emitter maximum size");
    emitter.spawnRate = readFloat(input, "particle emitter spawn rate");
    emitter.accumulator = 0.0F;
    if (emitter.minLifeTime < 0.0F || emitter.maxLifeTime < emitter.minLifeTime || emitter.minSize < 0.0F ||
        emitter.maxSize < emitter.minSize || emitter.spawnRate < 0.0F) {
        invalidScene("particle emitter settings are invalid");
    }
    return emitter;
}

/** `legacy`: a SMOKE_EMITTER of before flipbooks existed (dynamics only; the default atlas plays). */
Particles::FlipbookEmitter readFlipbookEmitter(std::istream& input, const bool legacy = false) {
    Particles::FlipbookEmitter emitter;
    static_cast<Particles::ParticleEmitter&>(emitter) = readParticleEmitter(input);
    emitter.buoyancy = readFloat(input, "smoke buoyancy");
    emitter.drag = readFloat(input, "smoke drag");
    emitter.turbulence = readFloat(input, "smoke turbulence");
    emitter.collisionRadius = readFloat(input, "smoke collision radius");
    if (emitter.buoyancy < 0.0F || emitter.drag < 0.0F || emitter.turbulence < 0.0F || emitter.collisionRadius < 0.0F) {
        invalidScene("smoke emitter settings are invalid");
    }
    if (legacy) {
        // Procedural puffs were small and numerous; the flipbook defaults draw big, few clouds.
        const Particles::FlipbookEmitter defaults;
        emitter.minSize = defaults.minSize;
        emitter.maxSize = defaults.maxSize;
        emitter.spawnRate = std::min(emitter.spawnRate, defaults.spawnRate);
        emitter.minLifeTime = defaults.minLifeTime;
        emitter.maxLifeTime = defaults.maxLifeTime;
        emitter.color = defaults.color;
        return emitter;
    }
    Particles::FlipbookSettings& flipbook = emitter.flipbook;
    if (!(input >> std::quoted(flipbook.texture) >> flipbook.columns >> flipbook.rows >> flipbook.firstFrame >>
          flipbook.lastFrame)) {
        invalidScene("flipbook emitter settings are invalid");
    }
    flipbook.brightness = readFloat(input, "flipbook brightness");
    flipbook.emission = readFloat(input, "flipbook emission");
    flipbook.ambientInfluence = readFloat(input, "flipbook ambient influence");
    if (flipbook.columns == 0 || flipbook.rows == 0 || flipbook.columns > 32 || flipbook.rows > 32 ||
        flipbook.lastFrame < flipbook.firstFrame || flipbook.lastFrame >= flipbook.columns * flipbook.rows ||
        flipbook.brightness < 0.0F || flipbook.emission < 0.0F || flipbook.ambientInfluence < 0.0F) {
        invalidScene("flipbook emitter settings are invalid");
    }
    return emitter;
}

void writeProceduralCloud(std::ostream& output, const ProceduralCloudComponent& cloud) {
    output << cloud.seed << ' ' << cloud.puffCount << ' ';
    writeVec3(output, cloud.dimensions);
    output << ' ';
    writeFloat(output, cloud.puffRadius);
}

ProceduralCloudComponent readProceduralCloud(std::istream& input) {
    ProceduralCloudComponent cloud;
    cloud.seed = read<std::uint32_t>(input, "cloud seed");
    cloud.puffCount = read<std::uint32_t>(input, "cloud puff count");
    cloud.dimensions = readVec3(input, "cloud dimensions");
    cloud.puffRadius = readFloat(input, "cloud puff radius");
    if (cloud.puffCount == 0U || cloud.puffCount > 128U || cloud.dimensions.x() <= 0.0F ||
        cloud.dimensions.y() <= 0.0F || cloud.dimensions.z() <= 0.0F || cloud.puffRadius <= 0.0F) {
        invalidScene("procedural cloud settings are invalid");
    }
    return cloud;
}

void writeTerrain(std::ostream& output, const TerrainComponent& terrain) {
    output << terrain.resolution << ' ';
    writeFloat(output, terrain.width);
    output << ' ';
    writeFloat(output, terrain.depth);
    output << ' ';
    writeFloat(output, terrain.minimumHeight);
    output << ' ';
    writeFloat(output, terrain.maximumHeight);
    output << ' ' << terrain.heights.size();
    for (const float height : terrain.heights) {
        output << ' ';
        writeFloat(output, height);
    }
    output << ' ' << terrain.colors.size();
    for (const Vec3& color : terrain.colors) {
        output << ' ';
        writeVec3(output, color);
    }
    output << '\n';
}

TerrainComponent readTerrain(std::istream& input, const bool hasColors) {
    const auto resolution = read<std::uint32_t>(input, "terrain resolution");
    const float width = readFloat(input, "terrain width");
    const float depth = readFloat(input, "terrain depth");
    const float minimumHeight = readFloat(input, "terrain minimum height");
    const float maximumHeight = readFloat(input, "terrain maximum height");
    if (resolution < TerrainComponent::MinimumResolution || resolution > TerrainComponent::MaximumResolution) {
        invalidScene("terrain resolution is outside the supported range");
    }
    TerrainComponent terrain{resolution, width, depth, minimumHeight, maximumHeight};
    const std::size_t count =
        readCount(input, "terrain height count",
                  static_cast<std::size_t>(TerrainComponent::MaximumResolution) * TerrainComponent::MaximumResolution);
    if (count != terrain.sampleCount()) {
        invalidScene("terrain height count does not match its resolution");
    }
    for (float& height : terrain.heights) {
        height = readFloat(input, "terrain height");
    }
    if (hasColors) {
        const std::size_t colorCount = readCount(input, "terrain colour count", terrain.sampleCount());
        if (colorCount != terrain.sampleCount()) {
            invalidScene("terrain colour count does not match its resolution");
        }
        for (Vec3& color : terrain.colors) {
            color = readVec3(input, "terrain colour");
        }
    }
    if (!terrain.valid()) {
        invalidScene("terrain data is invalid");
    }
    return terrain;
}

void writeTerrainBinary(std::ostream& scene, std::ostream& data, const TerrainComponent& terrain) {
    const auto offset = data.tellp();
    if (offset < 0) {
        throw std::runtime_error("Could not determine terrain data offset");
    }
    const std::uint64_t byteCount =
        (terrain.heights.size() * 4ULL) + (static_cast<std::uint64_t>(terrain.colors.size()) * 12ULL);
    scene << "TERRAIN_BIN " << terrain.resolution << ' ';
    writeFloat(scene, terrain.width);
    scene << ' ';
    writeFloat(scene, terrain.depth);
    scene << ' ';
    writeFloat(scene, terrain.minimumHeight);
    scene << ' ';
    writeFloat(scene, terrain.maximumHeight);
    scene << ' ' << terrain.heights.size() << ' ' << terrain.colors.size() << ' ' << static_cast<std::uint64_t>(offset)
          << ' ' << byteCount << ' ' << terrainChecksum(terrain) << '\n';
    for (const float height : terrain.heights) {
        writeLittleEndianU32(data, std::bit_cast<std::uint32_t>(height));
    }
    for (const Vec3& color : terrain.colors) {
        writeLittleEndianU32(data, std::bit_cast<std::uint32_t>(color.x()));
        writeLittleEndianU32(data, std::bit_cast<std::uint32_t>(color.y()));
        writeLittleEndianU32(data, std::bit_cast<std::uint32_t>(color.z()));
    }
    if (!data) {
        throw std::runtime_error("Could not write terrain data");
    }
}

TerrainComponent readTerrainBinary(std::istream& scene, std::istream& data) {
    const auto resolution = read<std::uint32_t>(scene, "terrain resolution");
    const float width = readFloat(scene, "terrain width");
    const float depth = readFloat(scene, "terrain depth");
    const float minimumHeight = readFloat(scene, "terrain minimum height");
    const float maximumHeight = readFloat(scene, "terrain maximum height");
    if (resolution < TerrainComponent::MinimumResolution || resolution > TerrainComponent::MaximumResolution) {
        invalidScene("terrain resolution is outside the supported range");
    }
    TerrainComponent terrain{resolution, width, depth, minimumHeight, maximumHeight};
    const auto heightCount = readCount(scene, "terrain height count", terrain.sampleCount());
    const auto colorCount = readCount(scene, "terrain colour count", terrain.sampleCount());
    const auto offset = read<std::uint64_t>(scene, "terrain data offset");
    const auto byteCount = read<std::uint64_t>(scene, "terrain data size");
    const auto checksum = read<std::uint64_t>(scene, "terrain data checksum");
    const auto expectedBytes =
        (static_cast<std::uint64_t>(heightCount) * 4ULL) + (static_cast<std::uint64_t>(colorCount) * 12ULL);
    if (heightCount != terrain.sampleCount() || colorCount != terrain.sampleCount() || byteCount != expectedBytes) {
        invalidScene("terrain binary data dimensions are invalid");
    }
    data.clear();
    data.seekg(static_cast<std::streamoff>(offset));
    if (!data) {
        invalidScene("could not seek terrain data");
    }
    for (float& height : terrain.heights) {
        height = std::bit_cast<float>(readLittleEndianU32(data, "terrain height"));
    }
    for (Vec3& color : terrain.colors) {
        // Decode in separate statements: function-argument evaluation
        // order must not determine the byte order of a colour.
        const float red = std::bit_cast<float>(readLittleEndianU32(data, "terrain colour red"));
        const float green = std::bit_cast<float>(readLittleEndianU32(data, "terrain colour green"));
        const float blue = std::bit_cast<float>(readLittleEndianU32(data, "terrain colour blue"));
        color = {red, green, blue};
    }
    if (terrainChecksum(terrain) != checksum) {
        invalidScene("terrain binary data checksum does not match");
    }
    if (!terrain.valid()) {
        invalidScene("terrain binary values are invalid");
    }
    return terrain;
}

void writeImageBinary(std::ostream& scene, std::ostream& data, const std::uint32_t width, const std::uint32_t height,
                      const std::vector<std::uint8_t>& rgbaPixels) {
    const auto offset = data.tellp();
    if (offset < 0) {
        throw std::runtime_error("Could not determine embedded image data offset");
    }
    scene << "IMAGE_BIN " << width << ' ' << height << ' ' << rgbaPixels.size() << ' '
          << static_cast<std::uint64_t>(offset) << ' ' << byteChecksum(rgbaPixels) << '\n';
    data.write(reinterpret_cast<const char*>(rgbaPixels.data()), static_cast<std::streamsize>(rgbaPixels.size()));
    if (!data) {
        throw std::runtime_error("Could not write embedded image data");
    }
}

Mesh::Image readImageBinary(std::istream& scene, std::istream& data) {
    Mesh::Image image;
    image.width = read<std::uint32_t>(scene, "image width");
    image.height = read<std::uint32_t>(scene, "image height");
    const auto byteCount = readCount(scene, "image byte count", MaxIndices * 4);
    const auto offset = read<std::uint64_t>(scene, "image data offset");
    const auto checksum = read<std::uint64_t>(scene, "image data checksum");
    if (image.width == 0 || image.height == 0 ||
        byteCount != static_cast<std::size_t>(image.width) * image.height * 4) {
        invalidScene("image dimensions do not match RGBA pixel data");
    }
    image.rgbaPixels.resize(byteCount);
    data.clear();
    data.seekg(static_cast<std::streamoff>(offset));
    if (!data) {
        invalidScene("could not seek embedded image data");
    }
    data.read(reinterpret_cast<char*>(image.rgbaPixels.data()), static_cast<std::streamsize>(byteCount));
    if (!data || byteChecksum(image.rgbaPixels) != checksum) {
        invalidScene("embedded image data is invalid");
    }
    return image;
}

void writeTerrainLayers(std::ostream& scene, std::ostream* data, const TerrainComponent& terrain,
                        const MeshRenderer& renderer) {
    scene << "TERRAIN_LAYERS 4\n";
    for (std::size_t layer = 0; layer < terrain.materialLayers.size(); ++layer) {
        const Mesh::Image* image = terrain.materialLayers[layer] ? &*terrain.materialLayers[layer] : nullptr;
        const auto localIndex = renderer.material.pbr.terrainLayerTextures[layer];
        const auto sourceMesh = renderer.mesh.source();
        if (image == nullptr && sourceMesh && localIndex >= 0 &&
            static_cast<std::size_t>(localIndex) < sourceMesh->images.size()) {
            image = &sourceMesh->images[static_cast<std::size_t>(localIndex)];
        }
        if (image == nullptr || image->width == 0 || image->height == 0 ||
            image->rgbaPixels.size() != static_cast<std::size_t>(image->width) * image->height * 4) {
            scene << "EMPTY\n";
        } else if (data != nullptr) {
            writeImageBinary(scene, *data, image->width, image->height, image->rgbaPixels);
        } else {
            scene << "IMAGE " << image->width << ' ' << image->height << ' ' << image->rgbaPixels.size() << "\nPIXELS";
            for (const std::uint8_t pixel : image->rgbaPixels) {
                scene << ' ' << static_cast<unsigned>(pixel);
            }
            scene << '\n';
        }
    }
}

void readTerrainLayers(std::istream& scene, std::istream* data, TerrainComponent& terrain) {
    const auto count = readCount(scene, "terrain material layer count", terrain.materialLayers.size());
    if (count != terrain.materialLayers.size()) {
        invalidScene("terrain must have exactly four material layers");
    }
    for (std::size_t layer = 0; layer < count; ++layer) {
        const auto record = read<std::string>(scene, "terrain material layer record");
        if (record == "EMPTY") {
            continue;
        }
        if (record == "IMAGE_BIN") {
            if (data == nullptr) {
                invalidScene("terrain material image sidecar is missing");
            }
            terrain.materialLayers[layer] = readImageBinary(scene, *data);
            continue;
        }
        if (record != "IMAGE") {
            invalidScene("invalid terrain material layer record");
        }
        Mesh::Image image;
        image.width = read<std::uint32_t>(scene, "terrain layer image width");
        image.height = read<std::uint32_t>(scene, "terrain layer image height");
        const auto pixels = readCount(scene, "terrain layer image pixels", MaxIndices * 4);
        if (image.width == 0 || image.height == 0 ||
            pixels != static_cast<std::size_t>(image.width) * image.height * 4) {
            invalidScene("terrain layer image dimensions do not match RGBA pixel data");
        }
        expect(scene, "PIXELS");
        image.rgbaPixels.reserve(pixels);
        for (std::size_t pixel = 0; pixel < pixels; ++pixel) {
            const auto byte = read<unsigned>(scene, "terrain layer image pixel");
            if (byte > std::numeric_limits<std::uint8_t>::max()) {
                invalidScene("terrain layer image pixel is outside byte range");
            }
            image.rgbaPixels.push_back(static_cast<std::uint8_t>(byte));
        }
        terrain.materialLayers[layer] = std::move(image);
    }
}

void writeTerrainGrass(std::ostream& output, const TerrainGrassComponent& grass, const std::size_t meshId) {
    output << meshId << ' ';
    writeMaterial(output, grass.material);
    output << ' ' << static_cast<int>(grass.castShadow) << ' ' << grass.instances.size();
    for (const auto& instance : grass.instances) {
        output << ' ';
        writeVec3(output, instance.position);
        output << ' ';
        writeFloat(output, instance.yaw);
        output << ' ';
        writeFloat(output, instance.scale);
        output << ' ';
        writeFloat(output, instance.bendX);
        output << ' ';
        writeFloat(output, instance.bendZ);
        output << ' ';
        writeFloat(output, instance.trampled);
    }
    output << '\n';
}

std::vector<Entity> sortedEntities(const Registry& registry) {
    std::vector<Entity> entities;
    entities.reserve(registry.size());
    // Streamed terrain tiles are rebuilt from their world at runtime.
    registry.view<>([&](const Entity entity) {
        if (!registry.has<TerrainTileComponent>(entity))
            entities.push_back(entity);
    });
    std::ranges::sort(entities);
    return entities;
}
} // namespace

#ifndef SCENE_SERIALIZER_REGISTRY_ONLY
namespace {
std::filesystem::path environmentDataPath(const std::filesystem::path& scenePath) {
    return std::filesystem::path{scenePath.string() + ".environment"};
}

void saveEnvironment(const Scene& scene, const std::filesystem::path& scenePath) {
    std::ofstream output{environmentDataPath(scenePath), std::ios::trunc};
    if (!output) {
        throw std::runtime_error("Could not write scene environment settings");
    }
    output << std::quoted(scene.environmentEquirectangular().generic_string()) << '\n';
}

void loadEnvironment(Scene& scene, const std::filesystem::path& scenePath) {
    std::ifstream input{environmentDataPath(scenePath)};
    if (!input) {
        scene.setEnvironmentEquirectangular({});
        return;
    }
    std::string path;
    if (input >> std::quoted(path)) {
        scene.setEnvironmentEquirectangular(std::filesystem::path{path});
    }
}

// GI choice sidecar: one line, so the scene format itself is unchanged.
// GI <mode> SSGI <quality> <radius> <thickness> <intensity> DDGI <quality> <spacing> <intensity>
std::filesystem::path globalIlluminationDataPath(const std::filesystem::path& scenePath) {
    return std::filesystem::path{scenePath.string() + ".gi"};
}

void saveGlobalIllumination(const Scene& scene, const std::filesystem::path& scenePath) {
    const auto path = globalIlluminationDataPath(scenePath);
    if (!scene.globalIllumination()) {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
        return;
    }
    const GlobalIlluminationSettings& gi = *scene.globalIllumination();
    std::ofstream output{path, std::ios::trunc};
    if (!output)
        throw std::runtime_error("Could not write scene global illumination settings");
    output << "GI " << static_cast<int>(gi.mode) << " SSGI " << static_cast<int>(gi.ssgi.quality) << ' '
           << gi.ssgi.radius << ' ' << gi.ssgi.thickness << ' ' << gi.ssgi.intensity << " DDGI "
           << static_cast<int>(gi.ddgi.quality) << ' ' << gi.ddgi.probeSpacing << ' ' << gi.ddgi.intensity << '\n';
}

void loadGlobalIllumination(Scene& scene, const std::filesystem::path& scenePath) {
    scene.setGlobalIllumination(std::nullopt);
    std::ifstream input{globalIlluminationDataPath(scenePath)};
    std::string giTag, ssgiTag, ddgiTag;
    int mode = 0, ssgiQuality = 0, ddgiQuality = 0;
    GlobalIlluminationSettings gi{};
    if (!(input >> giTag >> mode >> ssgiTag >> ssgiQuality >> gi.ssgi.radius >> gi.ssgi.thickness >>
          gi.ssgi.intensity >> ddgiTag >> ddgiQuality >> gi.ddgi.probeSpacing >> gi.ddgi.intensity) ||
        giTag != "GI" || ssgiTag != "SSGI" || ddgiTag != "DDGI" || mode < 0 ||
        mode > static_cast<int>(GlobalIlluminationMode::RayTracedProbes) || ssgiQuality < 0 ||
        ssgiQuality > static_cast<int>(SsgiQuality::High) || ddgiQuality < 0 ||
        ddgiQuality > static_cast<int>(DdgiQuality::High))
        return;
    gi.mode = static_cast<GlobalIlluminationMode>(mode);
    gi.ssgi.quality = static_cast<SsgiQuality>(ssgiQuality);
    gi.ddgi.quality = static_cast<DdgiQuality>(ddgiQuality);
    scene.setGlobalIllumination(gi);
}

// Post-process sidecar: one "key value" pair per line, so fields can be added
// later without invalidating files written by an older editor.
std::filesystem::path postProcessDataPath(const std::filesystem::path& scenePath) {
    return std::filesystem::path{scenePath.string() + ".post"};
}

template <typename Visitor> void visitPostProcessFields(PostProcessSettings& settings, Visitor&& visit) {
    visit("autoExposure", settings.autoExposure);
    visit("exposureCompensation", settings.exposureCompensation);
    visit("minLuminanceEv", settings.minLuminanceEv);
    visit("maxLuminanceEv", settings.maxLuminanceEv);
    visit("adaptationSpeedUp", settings.adaptationSpeedUp);
    visit("adaptationSpeedDown", settings.adaptationSpeedDown);
    visit("tonemapper", settings.tonemapper);
    visit("contrast", settings.contrast);
    visit("saturation", settings.saturation);
    visit("temperature", settings.temperature);
    visit("tint", settings.tint);
    visit("bloom", settings.bloom);
    visit("vignette", settings.vignette);
    visit("chromaticAberration", settings.chromaticAberration);
    visit("motionBlur", settings.motionBlur);
    visit("depthOfField", settings.depthOfField);
    visit("focusDistance", settings.focusDistance);
    visit("aperture", settings.aperture);
    visit("maxBlurPixels", settings.maxBlurPixels);
}

void savePostProcess(const Scene& scene, const std::filesystem::path& scenePath) {
    const auto path = postProcessDataPath(scenePath);
    if (!scene.postProcess()) {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
        return;
    }
    std::ofstream output{path, std::ios::trunc};
    if (!output)
        throw std::runtime_error("Could not write scene post-process settings");
    PostProcessSettings settings = *scene.postProcess();
    visitPostProcessFields(settings, [&]<typename T>(const char* key, T& value) {
        if constexpr (std::is_enum_v<T>)
            output << key << ' ' << static_cast<int>(value) << '\n';
        else
            output << key << ' ' << value << '\n';
    });
}

void loadPostProcess(Scene& scene, const std::filesystem::path& scenePath) {
    scene.setPostProcess(std::nullopt);
    std::ifstream input{postProcessDataPath(scenePath)};
    if (!input)
        return;
    PostProcessSettings settings{};
    std::string key;
    while (input >> key) {
        bool known = false;
        visitPostProcessFields(settings, [&]<typename T>(const char* name, T& value) {
            if (known || key != name)
                return;
            known = true;
            if constexpr (std::is_enum_v<T>) {
                int raw = 0;
                if (input >> raw && raw >= 0 && raw <= static_cast<int>(TonemapOperator::AcesLuminance))
                    value = static_cast<T>(raw);
            } else {
                input >> value;
            }
        });
        if (!input)
            return;
        if (!known)
            input.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
    scene.setPostProcess(settings);
}

// Reflection and wetness sidecar, "key value" per line like the post-process one.
std::filesystem::path surfaceDataPath(const std::filesystem::path& scenePath) {
    return std::filesystem::path{scenePath.string() + ".surface"};
}

template <typename Visitor> void visitSurfaceFields(SurfaceSettings& settings, Visitor&& visit) {
    visit("screenSpaceReflections", settings.screenSpaceReflections);
    visit("ssrIntensity", settings.ssrIntensity);
    visit("ssrMaxRoughness", settings.ssrMaxRoughness);
    visit("ssrThickness", settings.ssrThickness);
    visit("ssrMaxSteps", settings.ssrMaxSteps);
    visit("rayTracedReflections", settings.rayTracedReflections);
    visit("rtReflectionMaxRoughness", settings.rtReflectionMaxRoughness);
    visit("rtReflectionMaxDistance", settings.rtReflectionMaxDistance);
    visit("wetness", settings.wetness);
    visit("puddleCoverage", settings.puddleCoverage);
    visit("puddleScale", settings.puddleScale);
    visit("rainRipples", settings.rainRipples);
    visit("rainIntensity", settings.rainIntensity);
    visit("rippleFrequency", settings.rippleFrequency);
    visit("rippleSize", settings.rippleSize);
}

void saveSurface(const Scene& scene, const std::filesystem::path& scenePath) {
    const auto path = surfaceDataPath(scenePath);
    if (!scene.surface()) {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
        return;
    }
    std::ofstream output{path, std::ios::trunc};
    if (!output)
        throw std::runtime_error("Could not write scene surface settings");
    SurfaceSettings settings = *scene.surface();
    visitSurfaceFields(settings, [&](const char* key, const auto& value) { output << key << ' ' << value << '\n'; });
}

void loadSurface(Scene& scene, const std::filesystem::path& scenePath) {
    scene.setSurface(std::nullopt);
    std::ifstream input{surfaceDataPath(scenePath)};
    if (!input)
        return;
    SurfaceSettings settings{};
    std::string key;
    while (input >> key) {
        bool known = false;
        visitSurfaceFields(settings, [&](const char* name, auto& value) {
            if (known || key != name)
                return;
            known = true;
            input >> value;
        });
        if (!input)
            return;
        if (!known)
            input.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
    scene.setSurface(settings);
}

// Volumetric fog sidecar, "key value" per line.
std::filesystem::path fogDataPath(const std::filesystem::path& scenePath) {
    return std::filesystem::path{scenePath.string() + ".fog"};
}

template <typename Visitor> void visitFogFields(FogSettings& settings, Visitor&& visit) {
    visit("enabled", settings.enabled);
    visit("quality", settings.quality);
    visit("density", settings.density);
    visit("heightFalloff", settings.heightFalloff);
    visit("baseHeight", settings.baseHeight);
    visit("albedoR", settings.albedoR);
    visit("albedoG", settings.albedoG);
    visit("albedoB", settings.albedoB);
    visit("anisotropy", settings.anisotropy);
    visit("localLightScattering", settings.localLightScattering);
    visit("directionalScattering", settings.directionalScattering);
    visit("ambientScattering", settings.ambientScattering);
    visit("noise", settings.noise);
    visit("distance", settings.distance);
    visit("temporalBlend", settings.temporalBlend);
}

void saveFog(const Scene& scene, const std::filesystem::path& scenePath) {
    const auto path = fogDataPath(scenePath);
    if (!scene.fog()) {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
        return;
    }
    std::ofstream output{path, std::ios::trunc};
    if (!output)
        throw std::runtime_error("Could not write scene fog settings");
    FogSettings settings = *scene.fog();
    visitFogFields(settings, [&]<typename T>(const char* key, const T& value) {
        if constexpr (std::is_enum_v<T>)
            output << key << ' ' << static_cast<int>(value) << '\n';
        else
            output << key << ' ' << value << '\n';
    });
}

void loadFog(Scene& scene, const std::filesystem::path& scenePath) {
    scene.setFog(std::nullopt);
    std::ifstream input{fogDataPath(scenePath)};
    if (!input)
        return;
    FogSettings settings{};
    std::string key;
    while (input >> key) {
        bool known = false;
        visitFogFields(settings, [&]<typename T>(const char* name, T& value) {
            if (known || key != name)
                return;
            known = true;
            if constexpr (std::is_enum_v<T>) {
                int raw = 0;
                if (input >> raw && raw >= 0 && raw <= static_cast<int>(VolumetricFogQuality::High))
                    value = static_cast<T>(raw);
            } else {
                input >> value;
            }
        });
        if (!input)
            return;
        if (!known)
            input.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
    scene.setFog(settings);
}
} // namespace

void SceneSerializer::save(const Scene& scene, const std::filesystem::path& path) {
    save(scene.registry(), path);
    saveEnvironment(scene, path);
    saveGlobalIllumination(scene, path);
    savePostProcess(scene, path);
    saveSurface(scene, path);
    saveFog(scene, path);
}

void SceneSerializer::save(const Scene& scene, const std::filesystem::path& path,
                           const AntialiasingLevel antialiasing) {
    save(scene.registry(), path, antialiasing);
    saveEnvironment(scene, path);
    saveGlobalIllumination(scene, path);
    savePostProcess(scene, path);
    saveSurface(scene, path);
    saveFog(scene, path);
}

void SceneSerializer::save(const Scene& scene, const std::filesystem::path& path, const std::uint32_t msaaSamples) {
    save(scene, path, antialiasingFromMsaa(msaaSamples));
}

void SceneSerializer::save(const Scene& scene, std::ostream& output) {
    save(scene.registry(), output);
}

void SceneSerializer::save(const Scene& scene, std::ostream& output, const AntialiasingLevel antialiasing) {
    save(scene.registry(), output, antialiasing);
}

void SceneSerializer::save(const Scene& scene, std::ostream& output, const std::uint32_t msaaSamples) {
    save(scene, output, antialiasingFromMsaa(msaaSamples));
}

void SceneSerializer::load(Scene& scene, const std::filesystem::path& path) {
    scene.detachObjectHandles();
    try {
        load(scene.registry(), path);
    } catch (...) {
        // Registry loading is transactional. Reconnect the still-valid
        // previous registry to its GameObject wrappers before propagating
        // the actual load error to the editor.
        scene.rebuildObjectHandles();
        throw;
    }
    scene.rebuildObjectHandles();
    loadEnvironment(scene, path);
    loadGlobalIllumination(scene, path);
    loadPostProcess(scene, path);
    loadSurface(scene, path);
    loadFog(scene, path);
}

void SceneSerializer::load(Scene& scene, const std::filesystem::path& path,
                           std::optional<AntialiasingLevel>& antialiasing) {
    scene.detachObjectHandles();
    try {
        load(scene.registry(), path, antialiasing);
    } catch (...) {
        scene.rebuildObjectHandles();
        throw;
    }
    scene.rebuildObjectHandles();
    loadEnvironment(scene, path);
    loadGlobalIllumination(scene, path);
    loadPostProcess(scene, path);
    loadSurface(scene, path);
    loadFog(scene, path);
}

void SceneSerializer::load(Scene& scene, const std::filesystem::path& path, std::optional<std::uint32_t>& msaaSamples) {
    std::optional<AntialiasingLevel> antialiasing;
    load(scene, path, antialiasing);
    msaaSamples = antialiasing ? std::optional{msaaFromAntialiasing(*antialiasing)} : std::nullopt;
}

void SceneSerializer::load(Scene& scene, std::istream& input) {
    scene.detachObjectHandles();
    try {
        load(scene.registry(), input);
    } catch (...) {
        scene.rebuildObjectHandles();
        throw;
    }
    scene.rebuildObjectHandles();
}

void SceneSerializer::load(Scene& scene, std::istream& input, std::optional<AntialiasingLevel>& antialiasing) {
    scene.detachObjectHandles();
    try {
        load(scene.registry(), input, antialiasing);
    } catch (...) {
        scene.rebuildObjectHandles();
        throw;
    }
    scene.rebuildObjectHandles();
}

void SceneSerializer::load(Scene& scene, std::istream& input, std::optional<std::uint32_t>& msaaSamples) {
    std::optional<AntialiasingLevel> antialiasing;
    load(scene, input, antialiasing);
    msaaSamples = antialiasing ? std::optional{msaaFromAntialiasing(*antialiasing)} : std::nullopt;
}

SceneSerializer::Snapshot SceneSerializer::saveSnapshot(const Scene& scene) {
    return saveSnapshot(scene.registry());
}

SceneSerializer::Snapshot SceneSerializer::saveSnapshot(const Scene& scene, const AntialiasingLevel antialiasing) {
    return saveSnapshot(scene.registry(), antialiasing);
}

void SceneSerializer::loadSnapshot(Scene& scene, const Snapshot& snapshot) {
    std::optional<AntialiasingLevel> ignoredAntialiasing;
    loadSnapshot(scene, snapshot, ignoredAntialiasing);
}

void SceneSerializer::loadSnapshot(Scene& scene, const Snapshot& snapshot,
                                   std::optional<AntialiasingLevel>& antialiasing) {
    scene.detachObjectHandles();
    try {
        loadSnapshot(scene.registry(), snapshot, antialiasing);
    } catch (...) {
        scene.rebuildObjectHandles();
        throw;
    }
    scene.rebuildObjectHandles();
}

void SceneSerializer::replace(Scene& destination, Scene& source) {
    if (&destination == &source) {
        return;
    }

    // GameObject wrappers keep references to their owning Registry. Drop
    // them before moving the registry and recreate wrappers bound to the
    // destination scene afterwards. No GPU state is touched here: callers
    // synchronize it on the render thread after the hand-off.
    destination.detachObjectHandles();
    destination.registry_ = std::move(source.registry_);
    destination.environmentEquirectangular_ = std::move(source.environmentEquirectangular_);
    // The sidecar settings belong to the loaded scene too: leaving the old
    // ones in place applied (and on the next save, wrote) the previous
    // scene's GI, post-process, surface and fog over this scene's files.
    destination.globalIllumination_ = source.globalIllumination_;
    destination.postProcess_ = source.postProcess_;
    destination.surface_ = source.surface_;
    destination.fog_ = source.fog_;
    source.detachObjectHandles();
    destination.rebuildObjectHandles();
}

void SceneSerializer::removeSidecars(const std::filesystem::path& scenePath) noexcept {
    for (const char* suffix : {".terrain", ".environment", ".gi", ".post", ".surface", ".fog"}) {
        std::error_code ignored;
        std::filesystem::remove(std::filesystem::path{scenePath.string() + suffix}, ignored);
    }
}
#endif

#ifndef SCENE_SERIALIZER_SCENE_ONLY
namespace {
// Mesh assets that a live scene still references, by source path. Loading
// a scene that names the same unchanged .gmesh again (leaving Play Mode
// restores the editor snapshot, for instance) shares that resource instead
// of decoding the file into a new one: the renderer keys its geometry heap
// and material textures to the resource, so they stay resident on the GPU.
// Only weak references are held; a resource no scene uses expires.
// Scene files store MESH_ASSET paths inside the project's asset root
// relative to it, so a project folder can move and an exported game (whose
// GamEngine.project names Content/ as asset root) finds its meshes on any
// machine. The root is found from the scene file's location.
[[nodiscard]] int assetRootStreamSlot() {
    static const int slot = std::ios_base::xalloc();
    return slot;
}

[[nodiscard]] std::filesystem::path assetRootForScene(const std::filesystem::path& scenePath) {
    try {
        return Project::discover(std::filesystem::absolute(scenePath)).assetRoot().lexically_normal();
    } catch (...) {
        // A scene outside any project keeps absolute paths.
        return {};
    }
}

// The path written for a mesh asset: relative when it lies in @p assetRoot.
[[nodiscard]] std::string storedMeshPath(const std::filesystem::path& source, const std::filesystem::path* assetRoot) {
    const auto normalized = source.lexically_normal();
    if (assetRoot != nullptr && !assetRoot->empty() && normalized.is_absolute()) {
        const auto relative = normalized.lexically_relative(*assetRoot);
        if (!relative.empty() && *relative.begin() != ".." && !relative.is_absolute())
            return relative.generic_string();
    }
    return normalized.generic_string();
}

class LiveMeshAssets final {
  public:
    [[nodiscard]] static std::shared_ptr<MeshGpuResource> find(const std::filesystem::path& path) {
        const std::string key = normalizedKey(path);
        const auto stamp = fileStamp(path);
        std::scoped_lock lock(mutex());
        auto& entries = table();
        const auto found = entries.find(key);
        if (found == entries.end())
            return {};
        auto resource = found->second.resource.lock();
        // A re-cooked file must be decoded again, even while the old
        // resource is still alive.
        if (!resource || !stamp || *stamp != found->second.stamp) {
            entries.erase(found);
            return {};
        }
        return resource;
    }

    static void remember(const std::filesystem::path& path, const std::shared_ptr<MeshGpuResource>& resource) {
        const auto stamp = fileStamp(path);
        if (!resource || !stamp)
            return;
        std::scoped_lock lock(mutex());
        auto& entries = table();
        std::erase_if(entries, [](const auto& entry) { return entry.second.resource.expired(); });
        entries[normalizedKey(path)] = {resource, *stamp};
    }

  private:
    struct Stamp final {
        std::uintmax_t size{};
        std::filesystem::file_time_type modified{};
        bool operator==(const Stamp&) const = default;
    };
    struct Entry final {
        std::weak_ptr<MeshGpuResource> resource;
        Stamp stamp;
    };

    [[nodiscard]] static std::optional<Stamp> fileStamp(const std::filesystem::path& path) {
        std::error_code error;
        const auto size = std::filesystem::file_size(path, error);
        if (error)
            return std::nullopt;
        const auto modified = std::filesystem::last_write_time(path, error);
        if (error)
            return std::nullopt;
        return Stamp{size, modified};
    }
    [[nodiscard]] static std::string normalizedKey(const std::filesystem::path& path) {
        std::error_code error;
        const auto absolute = std::filesystem::absolute(path, error);
        return (error ? path : absolute).lexically_normal().string();
    }
    [[nodiscard]] static std::mutex& mutex() {
        static std::mutex instance;
        return instance;
    }
    [[nodiscard]] static std::unordered_map<std::string, Entry>& table() {
        static std::unordered_map<std::string, Entry> instance;
        return instance;
    }
};
} // namespace

void SceneSerializer::save(const Registry& registry, const std::filesystem::path& path) {
    save(registry, path, AntialiasingLevel::TAA);
}

void SceneSerializer::save(const Registry& registry, const std::filesystem::path& path,
                           const AntialiasingLevel antialiasing) {
    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("Could not open scene for writing: " + path.string());
    }
    const auto dataPath = terrainDataPath(path);
    std::ofstream terrainData(dataPath, std::ios::binary | std::ios::trunc);
    if (!terrainData)
        throw std::runtime_error("Could not open terrain data for writing: " + dataPath.string());
    terrainData.write(TerrainDataMagic.data(), static_cast<std::streamsize>(TerrainDataMagic.size()));
    writeLittleEndianU32(terrainData, TerrainDataVersion);
    output.pword(terrainDataStreamSlot()) = &terrainData;
    const std::filesystem::path assetRoot = assetRootForScene(path);
    output.pword(assetRootStreamSlot()) = assetRoot.empty() ? nullptr : const_cast<std::filesystem::path*>(&assetRoot);
    save(registry, output, antialiasing);
    output.pword(terrainDataStreamSlot()) = nullptr;
    output.pword(assetRootStreamSlot()) = nullptr;
    if (!output) {
        throw std::runtime_error("Could not finish writing scene: " + path.string());
    }
    if (!terrainData)
        throw std::runtime_error("Could not finish writing terrain data: " + dataPath.string());
}

void SceneSerializer::save(const Registry& registry, const std::filesystem::path& path,
                           const std::uint32_t msaaSamples) {
    save(registry, path, antialiasingFromMsaa(msaaSamples));
}

void SceneSerializer::save(const Registry& registry, std::ostream& output) {
    save(registry, output, AntialiasingLevel::TAA);
}

SceneSerializer::Snapshot SceneSerializer::saveSnapshot(const Registry& registry) {
    return saveSnapshot(registry, AntialiasingLevel::TAA);
}

SceneSerializer::Snapshot SceneSerializer::saveSnapshot(const Registry& registry,
                                                         const AntialiasingLevel antialiasing) {
    std::ostringstream scene;
    std::ostringstream data{std::ios::out | std::ios::binary};
    data.write(TerrainDataMagic.data(), static_cast<std::streamsize>(TerrainDataMagic.size()));
    writeLittleEndianU32(data, TerrainDataVersion);
    scene.pword(terrainDataStreamSlot()) = &data;
    save(registry, scene, antialiasing);
    scene.pword(terrainDataStreamSlot()) = nullptr;
    if (!scene || !data) {
        throw std::runtime_error("Could not serialize in-memory scene snapshot");
    }
    Snapshot snapshot{scene.str(), data.str()};
    snapshot.hash = hashSnapshotPayload(snapshot.scene, snapshot.data);
    return snapshot;
}

bool SceneSerializer::Snapshot::operator==(const Snapshot& other) const noexcept {
    if (hash != other.hash) {
        return false;
    }
    return scene == other.scene && data == other.data;
}

void SceneSerializer::loadSnapshot(Registry& registry, const Snapshot& snapshot) {
    std::optional<AntialiasingLevel> ignoredAntialiasing;
    loadSnapshot(registry, snapshot, ignoredAntialiasing);
}

void SceneSerializer::loadSnapshot(Registry& registry, const Snapshot& snapshot,
                                   std::optional<AntialiasingLevel>& antialiasing) {
    std::istringstream scene{snapshot.scene};
    if (snapshot.data.empty()) {
        // Empty sidecars are tolerated so that a snapshot written by an
        // older in-memory path (text-only image payloads) still loads.
        load(registry, scene, antialiasing);
        return;
    }

    std::istringstream data{snapshot.data, std::ios::in | std::ios::binary};
    std::array<char, TerrainDataMagic.size()> magic{};
    data.read(magic.data(), static_cast<std::streamsize>(magic.size()));
    if (magic != TerrainDataMagic || readLittleEndianU32(data, "terrain data version") != TerrainDataVersion) {
        invalidScene("unsupported in-memory terrain data sidecar");
    }
    scene.pword(terrainDataStreamSlot()) = &data;
    try {
        load(registry, scene, antialiasing);
    } catch (...) {
        scene.pword(terrainDataStreamSlot()) = nullptr;
        throw;
    }
    scene.pword(terrainDataStreamSlot()) = nullptr;
}

// The serializer's format branches are kept together to make the output
// grammar explicit and preserve field ordering.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
void SceneSerializer::save(const Registry& registry, std::ostream& output, const AntialiasingLevel antialiasing) {
    output.imbue(std::locale::classic());
    std::ostream& serialized = output;
    auto* terrainData = static_cast<std::ostream*>(output.pword(terrainDataStreamSlot()));
    const std::vector<Entity> entities = sortedEntities(registry);
    struct SerializedMesh final {
        std::shared_ptr<const Mesh> source;
        std::filesystem::path sourcePath;
    };
    std::vector<SerializedMesh> meshes;
    // MeshRenderer identity is the renderer-owned resource, not the
    // optional decoded MeshSourceData payload.
    std::unordered_map<const void*, std::size_t> meshIds;

    for (const Entity entity : entities) {
        if (!registry.has<MeshRenderer>(entity)) {
            continue;
        }
        // Terrain geometry is deterministic from its compact heightmap and
        // is rebuilt while loading instead of being duplicated in MESHES.
        if (registry.has<TerrainComponent>(entity))
            continue;
        const auto& renderer = registry.get<MeshRenderer>(entity);
        const auto resource = renderer.mesh.resource();
        if (renderer.mesh && resource && !meshIds.contains(resource.get())) {
            meshIds.emplace(resource.get(), meshes.size());
            meshes.push_back({renderer.mesh.source(), resource->sourcePath});
        }
    }
    for (const Entity entity : entities) {
        if (!registry.has<TerrainGrassComponent>(entity))
            continue;
        const auto& grass = registry.get<TerrainGrassComponent>(entity);
        if (grass.mesh && !meshIds.contains(grass.mesh.get())) {
            meshIds.emplace(grass.mesh.get(), meshes.size());
            meshes.push_back({grass.mesh, grass.mesh->sourcePath});
        }
    }

    serialized << "GAMENGINE_SCENE " << FormatVersion << '\n';
    serialized << "SETTINGS AA " << antialiasingName(antialiasing) << '\n';
    serialized << "MESHES " << meshes.size() << '\n';
    for (std::size_t meshId = 0; meshId < meshes.size(); ++meshId) {
        const SerializedMesh& saved = meshes[meshId];
        if (!saved.sourcePath.empty()) {
            serialized << "MESH_ASSET " << meshId << ' '
                       << std::quoted(storedMeshPath(
                              saved.sourcePath,
                              static_cast<const std::filesystem::path*>(output.pword(assetRootStreamSlot()))))
                       << '\n';
            continue;
        }
        if (!saved.source) {
            throw std::runtime_error("Cannot serialize a procedural mesh after its source data was released");
        }
        const Mesh& mesh = *saved.source;
        serialized << "MESH " << meshId << ' ' << mesh.vertices.size() << ' ' << mesh.indices.size() << ' '
                   << mesh.materials.size() << ' ' << mesh.images.size() << '\n';
        for (const Vertex& vertex : mesh.vertices) {
            serialized << "VERTEX ";
            writeVec3(serialized, vertex.position);
            serialized << ' ';
            writeVec3(serialized, vertex.color);
            serialized << ' ';
            writeFloat(serialized, vertex.texCoord.x());
            serialized << ' ';
            writeFloat(serialized, vertex.texCoord.y());
            serialized << ' ';
            writeVec3(serialized, vertex.normal);
            serialized << ' ';
            writeFloat(serialized, vertex.tangent.x());
            serialized << ' ';
            writeFloat(serialized, vertex.tangent.y());
            serialized << ' ';
            writeFloat(serialized, vertex.tangent.z());
            serialized << ' ';
            writeFloat(serialized, vertex.tangent.w());
            serialized << ' ' << vertex.materialIndex;
            serialized << '\n';
        }
        serialized << "INDICES";
        for (const std::uint32_t index : mesh.indices) {
            serialized << ' ' << index;
        }
        serialized << '\n';
        for (const PBRMaterial& material : mesh.materials) {
            serialized << "MATERIAL ";
            writeMaterial(serialized, material);
            serialized << '\n';
        }
        for (const auto& image : mesh.images) {
            const auto width = image.width;
            const auto height = image.height;
            const auto& rgbaPixels = image.rgbaPixels;
            if (terrainData) {
                writeImageBinary(serialized, *terrainData, width, height, rgbaPixels);
                continue;
            }
            serialized << "IMAGE " << width << ' ' << height << ' ' << rgbaPixels.size() << '\n' << "PIXELS";
            for (const std::uint8_t pixel : rgbaPixels) {
                serialized << ' ' << static_cast<unsigned>(pixel);
            }
            serialized << '\n';
        }
    }

    serialized << "ENTITIES " << entities.size() << '\n';
    for (const Entity entity : entities) {
        serialized << "ENTITY\n";
        const UUID uuid = registry.has<UUIDComponent>(entity) ? registry.get<UUIDComponent>(entity).value : entity;
        const std::string name = registry.has<NameComponent>(entity) ? registry.get<NameComponent>(entity).value
                                                                     : "Entity " + std::to_string(entityIndex(entity));
        serialized << "IDENTITY " << uuid << ' ' << std::quoted(name) << '\n';
        if (registry.has<TagComponent>(entity)) {
            serialized << "TAG " << std::quoted(registry.get<TagComponent>(entity).value) << '\n';
        }
        if (registry.has<ParentComponent>(entity)) {
            serialized << "PARENT " << registry.get<ParentComponent>(entity).parentUuid << '\n';
        }
        if (registry.has<HierarchyOrderComponent>(entity)) {
            serialized << "HIERARCHY_ORDER " << registry.get<HierarchyOrderComponent>(entity).value << '\n';
        }
        if (registry.has<Transform>(entity)) {
            const auto& transform = registry.get<Transform>(entity);
            serialized << "TRANSFORM ";
            writeVec3(serialized, transform.position);
            serialized << ' ';
            writeVec3(serialized, transform.rotation);
            serialized << ' ';
            writeVec3(serialized, transform.scale);
            serialized << '\n';
        }
        if (registry.has<ColliderComponent>(entity)) {
            serialized << "COLLIDER ";
            writeCollider(serialized, registry.get<ColliderComponent>(entity));
        }
        if (registry.has<RigidbodyComponent>(entity)) {
            serialized << "RIGIDBODY ";
            writeRigidbody(serialized, registry.get<RigidbodyComponent>(entity));
        }
        if (registry.has<CharacterControllerComponent>(entity)) {
            const auto& character = registry.get<CharacterControllerComponent>(entity);
            serialized << "CHARACTER_CONTROLLER ";
            for (const float value : {character.radius, character.height, character.crouchHeight, character.stepOffset,
                                      character.slopeLimit, character.skinWidth, character.pushForce,
                                      character.gravityScale}) {
                writeFloat(serialized, value);
                serialized << ' ';
            }
            serialized << '\n';
        }
        if (registry.has<DestructibleComponent>(entity)) {
            const auto& destructible = registry.get<DestructibleComponent>(entity);
            serialized << "DESTRUCTIBLE " << static_cast<int>(destructible.mode) << ' '
                       << static_cast<int>(destructible.material) << ' ' << destructible.pieces << ' '
                       << destructible.seed << ' ';
            for (const float value : {destructible.density, destructible.toughness, destructible.bondStrength,
                                      destructible.anchorTolerance, destructible.minDebrisSize}) {
                writeFloat(serialized, value);
                serialized << ' ';
            }
            serialized << (destructible.anchorToGround ? 1 : 0) << ' ' << (destructible.persistent ? 1 : 0) << '\n';
        }
        AI::writeComponents(serialized, registry, entity);
        if (registry.has<TerrainStreamerComponent>(entity)) {
            const auto& streamer = registry.get<TerrainStreamerComponent>(entity);
            serialized << "TERRAIN_STREAMER " << std::quoted(streamer.world.generic_string()) << ' '
                       << (streamer.enabled ? 1 : 0) << ' ';
            for (const float value : {streamer.loadRadius, streamer.unloadMargin, streamer.colliderRadius,
                                      streamer.lodDistances[0], streamer.lodDistances[1], streamer.lodDistances[2],
                                      streamer.lodDistances[3], streamer.lodDistances[4], streamer.skirtDepth}) {
                writeFloat(serialized, value);
                serialized << ' ';
            }
            serialized << streamer.colliderStep << ' ' << streamer.tilesPerFrame << ' ' << streamer.maxJobs << ' ';
            writeFloat(serialized, streamer.propRadius);
            serialized << ' ' << streamer.propsPerFrame << ' ' << streamer.shadowMinLod << '\n';
        }
        if (registry.has<TerrainComponent>(entity)) {
            if (terrainData) {
                writeTerrainBinary(serialized, *terrainData, registry.get<TerrainComponent>(entity));
            } else {
                serialized << "TERRAIN_V2 ";
                writeTerrain(serialized, registry.get<TerrainComponent>(entity));
            }
            if (registry.has<MeshRenderer>(entity)) {
                writeTerrainLayers(serialized, terrainData, registry.get<TerrainComponent>(entity),
                                   registry.get<MeshRenderer>(entity));
            }
        }
        if (registry.has<TerrainGrassComponent>(entity)) {
            const auto& grass = registry.get<TerrainGrassComponent>(entity);
            if (grass.mesh) {
                serialized << "TERRAIN_GRASS_V2 ";
                writeTerrainGrass(serialized, grass, meshIds.at(grass.mesh.get()));
            }
        }
        if (registry.has<MeshRenderer>(entity)) {
            const auto& renderer = registry.get<MeshRenderer>(entity);
            const long long meshId = renderer.mesh && !registry.has<TerrainComponent>(entity)
                                         ? static_cast<long long>(meshIds.at(renderer.mesh.resource().get()))
                                         : -1;
            serialized << "MESH_RENDERER " << meshId << ' ';
            serialized << static_cast<unsigned>(renderer.material.shader) << ' ';
            serialized << static_cast<unsigned>(renderer.material.shaderSource) << ' ';
            if (renderer.material.shaderGraphAsset.is_absolute() ||
                (!renderer.material.shaderGraphAsset.empty() &&
                 *renderer.material.shaderGraphAsset.lexically_normal().begin() == "..")) {
                throw std::invalid_argument("Shader Graph material asset must be relative to Assets");
            }
            serialized << std::quoted(renderer.material.shaderGraphAsset.lexically_normal().generic_string()) << ' ';
            writeMaterial(serialized, renderer.material.pbr);
            serialized << ' ' << static_cast<int>(renderer.materialOverride) << ' '
                       << static_cast<int>(renderer.castShadow) << ' ' << renderer.cullingBatch << '\n';
        }
        if (registry.has<WaterBodyComponent>(entity)) {
            const auto& water = registry.get<WaterBodyComponent>(entity);
            serialized << "WATER " << static_cast<unsigned>(water.type) << ' ';
            writeVec3(serialized, water.shallowColor);
            serialized << ' ';
            writeVec3(serialized, water.deepColor);
            serialized << ' ';
            writeVec3(serialized, water.absorptionCoefficient);
            serialized << ' ';
            writeVec3(serialized, water.scatteringCoefficient);
            serialized << ' ';
            writeFloat(serialized, water.roughness);
            serialized << ' ';
            writeFloat(serialized, water.ior);
            serialized << ' ';
            writeFloat(serialized, water.refractionStrength);
            serialized << ' ';
            writeFloat(serialized, water.normalStrength);
            serialized << ' ';
            writeFloat(serialized, water.foamIntensity);
            serialized << ' ';
            writeFloat(serialized, water.foamThreshold);
            serialized << ' ';
            writeFloat(serialized, water.maxDepth);
            serialized << ' ' << water.normalMap << ' ' << water.foamTexture << ' ' << water.flowMap << ' '
                       << static_cast<int>(water.enableSSR) << ' ' << static_cast<int>(water.enableCaustics) << ' '
                       << static_cast<int>(water.enableUnderwater) << ' ' << static_cast<unsigned>(water.execution.tier)
                       << ' ' << static_cast<unsigned>(water.execution.geometry) << ' '
                       << static_cast<unsigned>(water.execution.shading) << ' '
                       << static_cast<unsigned>(water.execution.state) << ' ';
            writeFloat(serialized, water.execution.switchMargin);
            serialized << ' ' << water.execution.minGeometryHoldFrames << ' ' << water.execution.minShadingHoldFrames
                       << ' ' << std::min(water.waveCount, static_cast<std::uint32_t>(water.waves.size())) << ' '
                       << water.lakeBoundary.size() << ' ' << water.riverSpline.size();
            for (std::uint32_t index = 0;
                 index < std::min(water.waveCount, static_cast<std::uint32_t>(water.waves.size())); ++index) {
                const auto& wave = water.waves[index];
                serialized << ' ';
                writeFloat(serialized, wave.direction.x());
                serialized << ' ';
                writeFloat(serialized, wave.direction.y());
                serialized << ' ';
                writeFloat(serialized, wave.amplitude);
                serialized << ' ';
                writeFloat(serialized, wave.wavelength);
                serialized << ' ';
                writeFloat(serialized, wave.speed);
                serialized << ' ';
                writeFloat(serialized, wave.steepness);
            }
            for (const Vec3& point : water.lakeBoundary) {
                serialized << ' ';
                writeVec3(serialized, point);
            }
            for (const RiverSplinePoint& point : water.riverSpline) {
                serialized << ' ';
                writeVec3(serialized, point.position);
                serialized << ' ';
                writeFloat(serialized, point.width);
                serialized << ' ';
                writeFloat(serialized, point.depth);
                serialized << ' ';
                writeFloat(serialized, point.flowSpeed);
            }
            serialized << '\n';
        }
        if (registry.has<LightComponent>(entity)) {
            const auto& light = registry.get<LightComponent>(entity);
            serialized << "LIGHT " << static_cast<int>(light.type) << ' ';
            writeColor(serialized, light.color);
            serialized << ' ';
            writeFloat(serialized, light.intensity);
            serialized << ' ';
            writeFloat(serialized, light.range);
            serialized << ' ';
            writeFloat(serialized, light.innerConeAngle);
            serialized << ' ';
            writeFloat(serialized, light.outerConeAngle);
            serialized << ' ' << static_cast<int>(light.enabled) << ' ' << static_cast<int>(light.castShadows) << ' '
                       << static_cast<int>(light.mainLight) << ' ' << static_cast<int>(light.profile) << ' '
                       << std::quoted(light.iesProfile.lexically_normal().generic_string()) << '\n';
        }
        if (registry.has<ReflectionProbeComponent>(entity)) {
            const auto& probe = registry.get<ReflectionProbeComponent>(entity);
            serialized << "REFLECTION_PROBE " << static_cast<unsigned>(probe.shape) << ' ';
            writeVec3(serialized, probe.extents);
            serialized << ' ';
            writeFloat(serialized, probe.blendDistance);
            serialized << ' ' << probe.priority << ' ' << static_cast<int>(probe.enabled) << ' '
                       << static_cast<int>(probe.boxProjection) << '\n';
        }
        if (registry.has<DecalComponent>(entity)) {
            const auto& decal = registry.get<DecalComponent>(entity);
            serialized << "DECAL " << static_cast<unsigned>(decal.shape) << ' ' << std::quoted(decal.albedoTexture)
                       << ' ' << std::quoted(decal.normalTexture) << ' ';
            writeVec3(serialized, decal.color);
            for (const float value : {decal.opacity, decal.roughness, decal.metallic, decal.normalStrength}) {
                serialized << ' ';
                writeFloat(serialized, value);
            }
            serialized << ' ';
            writeVec3(serialized, decal.emissiveColor);
            for (const float value : {decal.emissiveIntensity, decal.angleFade, decal.edgeFade}) {
                serialized << ' ';
                writeFloat(serialized, value);
            }
            serialized << ' ' << decal.sortOrder << ' ' << decal.seed << ' ' << static_cast<unsigned>(decal.channels)
                       << ' ' << static_cast<int>(decal.enabled) << '\n';
        }
        if (registry.has<ThermalSignatureComponent>(entity)) {
            const auto& thermal = registry.get<ThermalSignatureComponent>(entity);
            serialized << "THERMAL_SIGNATURE ";
            writeFloat(serialized, thermal.temperature);
            serialized << ' ';
            writeFloat(serialized, thermal.intensity);
            serialized << ' ' << static_cast<int>(thermal.enabled) << '\n';
        }
        if (registry.has<WindComponent>(entity)) {
            const auto& wind = registry.get<WindComponent>(entity);
            serialized << "WIND_V2 ";
            writeVec3(serialized, wind.direction);
            serialized << ' ';
            writeFloat(serialized, wind.strength);
            serialized << ' ';
            writeFloat(serialized, wind.gustStrength);
            serialized << ' ';
            writeFloat(serialized, wind.frequency);
            serialized << ' ';
            writeFloat(serialized, wind.range);
            serialized << ' ' << static_cast<int>(wind.enabled) << '\n';
        }
        if (registry.has<CameraComponent>(entity)) {
            const auto& camera = registry.get<CameraComponent>(entity);
            serialized << "CAMERA " << static_cast<int>(camera.projection) << ' ';
            writeFloat(serialized, camera.fieldOfView);
            serialized << ' ';
            writeFloat(serialized, camera.orthographicSize);
            serialized << ' ';
            writeFloat(serialized, camera.nearClip);
            serialized << ' ';
            writeFloat(serialized, camera.farClip);
            serialized << ' ';
            writeFloat(serialized, camera.aspectRatio);
            serialized << ' ' << static_cast<int>(camera.primary) << '\n';
        }
        if (registry.has<ParticleEmitterComponent>(entity)) {
            serialized << "PARTICLE_EMITTER ";
            writeParticleEmitter(serialized, registry.get<ParticleEmitterComponent>(entity).emitter);
            serialized << '\n';
        }
        if (registry.has<FlipbookEmitterComponent>(entity)) {
            serialized << "FLIPBOOK_EMITTER ";
            writeFlipbookEmitter(serialized, registry.get<FlipbookEmitterComponent>(entity).emitter);
            serialized << '\n';
        }
        if (registry.has<ProceduralCloudComponent>(entity)) {
            serialized << "PROCEDURAL_CLOUD ";
            writeProceduralCloud(serialized, registry.get<ProceduralCloudComponent>(entity));
            serialized << '\n';
        }
        if (registry.has<ScriptComponent>(entity)) {
            const auto& script = registry.get<ScriptComponent>(entity);
            std::vector<std::pair<std::string, ScriptFieldValue>> scriptFields;
            if (const auto* descriptor = ScriptRegistry::instance().descriptor(script.className)) {
                for (const auto& field : descriptor->fields) {
                    const auto found = script.fields.find(field.name);
                    if (found != script.fields.end())
                        scriptFields.emplace_back(found->first, found->second);
                }
            } else {
                for (const auto& field : script.fields)
                    scriptFields.push_back(field);
            }
            serialized << "SCRIPT " << std::quoted(script.className) << ' ' << static_cast<int>(script.enabled) << ' '
                       << scriptFields.size() << '\n';
            for (const auto& [name, value] : scriptFields)
                writeScriptField(serialized, name, value);
        }
        serialized << "END_ENTITY\n";
    }
    serialized << "END_SCENE\n";

    if (!output) {
        throw std::runtime_error("Could not write serialized scene");
    }
}

void SceneSerializer::save(const Registry& registry, std::ostream& output, const std::uint32_t msaaSamples) {
    save(registry, output, antialiasingFromMsaa(msaaSamples));
}

void SceneSerializer::load(Registry& registry, const std::filesystem::path& path) {
    std::optional<AntialiasingLevel> ignoredAntialiasing;
    load(registry, path, ignoredAntialiasing);
}

void SceneSerializer::load(Registry& registry, const std::filesystem::path& path,
                           std::optional<AntialiasingLevel>& antialiasing) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Could not open scene for reading: " + path.string());
    }
    const auto dataPath = terrainDataPath(path);
    std::ifstream terrainData(dataPath, std::ios::binary);
    // A legacy scene does not need a sidecar.  The decoder below reports a
    // precise error if a v12 terrain record is encountered without one.
    if (terrainData) {
        std::array<char, TerrainDataMagic.size()> magic{};
        terrainData.read(magic.data(), static_cast<std::streamsize>(magic.size()));
        if (magic != TerrainDataMagic ||
            readLittleEndianU32(terrainData, "terrain data version") != TerrainDataVersion) {
            invalidScene("unsupported terrain data sidecar");
        }
        input.pword(terrainDataStreamSlot()) = &terrainData;
    }
    const std::filesystem::path assetRoot = assetRootForScene(path);
    input.pword(assetRootStreamSlot()) = assetRoot.empty() ? nullptr : const_cast<std::filesystem::path*>(&assetRoot);
    load(registry, input, antialiasing);
    input.pword(terrainDataStreamSlot()) = nullptr;
    input.pword(assetRootStreamSlot()) = nullptr;
}

void SceneSerializer::load(Registry& registry, const std::filesystem::path& path,
                           std::optional<std::uint32_t>& msaaSamples) {
    std::optional<AntialiasingLevel> antialiasing;
    load(registry, path, antialiasing);
    msaaSamples = antialiasing ? std::optional{msaaFromAntialiasing(*antialiasing)} : std::nullopt;
}

void SceneSerializer::load(Registry& registry, std::istream& input) {
    std::optional<AntialiasingLevel> ignoredAntialiasing;
    load(registry, input, ignoredAntialiasing);
}

// The scene format is intentionally decoded in one transaction so that a
// partially loaded registry is never exposed to the caller. The branches
// below are format validation and component dispatch, rather than
// independent business logic that can be simplified without obscuring
// the on-disk format.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
void SceneSerializer::load(Registry& registry, std::istream& input, std::optional<AntialiasingLevel>& antialiasing) {
    antialiasing.reset();
    input.imbue(std::locale::classic());
    expect(input, "GAMENGINE_SCENE");
    const auto version = read<unsigned>(input, "format version");
    if (version != LegacyFormatVersion && version != TerrainFormatVersion && version != EmissiveFormatVersion &&
        version != MaterialOverrideFormatVersion && version != MaterialOverrideFormatVersion + 1 &&
        version != ScriptFieldsFormatVersion && version != MaterialShaderFormatVersion &&
        version != MaterialShaderSourceFormatVersion && version != ReflectionProbeFormatVersion &&
        version != TerrainMaterialLayersFormatVersion && version != WaterBodyFormatVersion &&
        version != WaterExecutionPolicyFormatVersion && version != WaterExecutionTierFormatVersion && version != 26 &&
        version != 27 && version != 28 && version != 29 && version != 30 && version != 31 && version != 32 &&
        version != 33 && version != GlassRemovedFormatVersion && version != GlassRestoredFormatVersion &&
        version != MaterialSpecularFormatVersion && version != LightProfileFormatVersion &&
        version != FormatVersion) {
        invalidScene("unsupported format version " + std::to_string(version));
    }
    auto* terrainData = static_cast<std::istream*>(input.pword(terrainDataStreamSlot()));

    std::string section;
    input >> section;
    if (!input) {
        invalidScene("expected 'MESHES'");
    }
    if (section == "SETTINGS") {
        const auto setting = read<std::string>(input, "render setting");
        if (setting == "MSAA") {
            antialiasing = antialiasingFromMsaa(read<unsigned>(input, "MSAA sample count"));
        } else if (setting == "AA" || setting == "ANTIALIASING") {
            const auto mode = read<std::string>(input, "antialiasing mode");
            if (mode == "Off")
                antialiasing = AntialiasingLevel::Off;
            else if (mode == "MSAA2x")
                antialiasing = AntialiasingLevel::MSAA2x;
            else if (mode == "MSAA4x")
                antialiasing = AntialiasingLevel::MSAA4x;
            else if (mode == "TAA")
                antialiasing = AntialiasingLevel::TAA;
            else
                invalidScene("unsupported antialiasing mode: " + mode);
        } else {
            invalidScene("expected 'MSAA', 'AA' or 'ANTIALIASING'");
        }
        expect(input, "MESHES");
    } else if (section != "MESHES") {
        invalidScene("expected 'MESHES'");
    }
    const std::size_t meshCount = readCount(input, "mesh count", MaxMeshes);
    std::vector<std::shared_ptr<const Mesh>> meshes;
    meshes.reserve(meshCount);
    // One render handle per mesh asset record, shared by every MeshRenderer
    // that references it. A record reusing a live resource has no decoded
    // source (meshes[i] stays null) until grass or a collider asks for it.
    std::vector<MeshHandle> assetHandles;
    std::vector<std::filesystem::path> assetPaths;
    assetHandles.reserve(meshCount);
    assetPaths.reserve(meshCount);
    std::unordered_set<const MeshGpuResource*> sharedLiveResources;
    Assets::AssetManager assetManager;
    const auto meshSource = [&](const std::size_t meshId) -> const std::shared_ptr<const Mesh>& {
        if (!meshes[meshId] && !assetPaths[meshId].empty()) {
            auto decoded = assetManager.loadMesh(assetPaths[meshId]).shared();
            meshes[meshId] = decoded ? std::move(decoded) : std::make_shared<Mesh>();
        }
        return meshes[meshId];
    };
    for (std::size_t meshIndex = 0; meshIndex < meshCount; ++meshIndex) {
        const auto recordType = read<std::string>(input, "mesh record type");
        if (recordType != "MESH" && recordType != "MESH_ASSET") {
            invalidScene("expected 'MESH' or 'MESH_ASSET'");
        }
        const std::size_t serializedId = readCount(input, "mesh id", MaxMeshes);
        if (serializedId != meshIndex) {
            invalidScene("mesh identifiers must be contiguous");
        }
        if (recordType == "MESH_ASSET") {
            std::string sourcePath;
            input >> std::quoted(sourcePath);
            if (!input || sourcePath.empty()) {
                invalidScene("could not read mesh asset path");
            }
            std::filesystem::path assetPath{sourcePath};
            if (assetPath.is_relative()) {
                // Relative to the asset root of the scene file's project.
                if (const auto* assetRoot = static_cast<const std::filesystem::path*>(input.pword(assetRootStreamSlot())))
                    assetPath = (*assetRoot / assetPath).lexically_normal();
            }
            if (auto live = LiveMeshAssets::find(assetPath)) {
                sharedLiveResources.insert(live.get());
                meshes.emplace_back();
                assetHandles.push_back(MeshHandle::fromResource(std::move(live)));
                assetPaths.push_back(assetPath);
                continue;
            }
            auto mesh = assetManager.loadMesh(assetPath).shared();
            if (!mesh) {
                // Keep the scene loadable when an imported source asset was
                // removed. The entity remains in the scene without render
                // geometry and can be repaired by assigning another mesh.
                // The placeholder keeps the asset path, so saving the scene
                // writes the MESH_ASSET reference back unchanged instead of
                // an empty inline mesh, and the editor can name the missing
                // file. Its (empty) source stays pinned: there is nothing on
                // disk to stream it back from after a GPU upload.
                auto placeholder = std::make_shared<Mesh>();
                placeholder->sourcePath = assetPath;
                MeshHandle handle{placeholder};
                handle.setSourceDataRetained(true);
                meshes.push_back(std::move(placeholder));
                assetHandles.push_back(std::move(handle));
                assetPaths.push_back(assetPath);
                continue;
            }
            MeshHandle handle{mesh};
            LiveMeshAssets::remember(assetPath, handle.resource());
            meshes.push_back(std::move(mesh));
            assetHandles.push_back(std::move(handle));
            assetPaths.push_back(assetPath);
            continue;
        }
        const std::size_t vertexCount = readCount(input, "vertex count", MaxVertices);
        const std::size_t indexCount = readCount(input, "index count", MaxIndices);
        const std::size_t materialCount = readCount(input, "material count", MaxMeshes);
        const std::size_t imageCount = readCount(input, "image count", MaxMeshes);

        auto mesh = std::make_shared<Mesh>();
        mesh->vertices.reserve(vertexCount);
        for (std::size_t vertexIndex = 0; vertexIndex < vertexCount; ++vertexIndex) {
            expect(input, "VERTEX");
            Vertex vertex;
            vertex.position = readVec3(input, "vertex position");
            vertex.color = readVec3(input, "vertex color");
            vertex.texCoord = {
                readFloat(input, "texture coordinate"),
                readFloat(input, "texture coordinate"),
            };
            vertex.normal = readVec3(input, "vertex normal");
            // Read sequentially before construction. MSVC may evaluate the
            // conversion used by braced assignment right-to-left, which
            // swapped tangent.x with tangent.w during scene round-trips.
            const float tangentX = readFloat(input, "tangent x");
            const float tangentY = readFloat(input, "tangent y");
            const float tangentZ = readFloat(input, "tangent z");
            const float tangentW = readFloat(input, "tangent handedness");
            vertex.tangent = Vec4{tangentX, tangentY, tangentZ, tangentW};
            vertex.materialIndex = read<std::uint32_t>(input, "vertex material index");
            mesh->vertices.push_back(vertex);
        }
        expect(input, "INDICES");
        mesh->indices.reserve(indexCount);
        for (std::size_t index = 0; index < indexCount; ++index) {
            const auto value = read<unsigned long long>(input, "mesh index");
            if (value > std::numeric_limits<std::uint32_t>::max() || value >= mesh->vertices.size()) {
                invalidScene("mesh index is outside the vertex array");
            }
            mesh->indices.push_back(static_cast<std::uint32_t>(value));
        }
        mesh->materials.reserve(materialCount);
        for (std::size_t material = 0; material < materialCount; ++material) {
            expect(input, "MATERIAL");
            mesh->materials.push_back(readMaterial(input, version));
        }
        mesh->images.reserve(imageCount);
        for (std::size_t image = 0; image < imageCount; ++image) {
            const auto imageRecord = read<std::string>(input, "image record type");
            if (imageRecord == "IMAGE_BIN") {
                if (version < TerrainFormatVersion || terrainData == nullptr) {
                    invalidScene("embedded image data sidecar is missing");
                }
                mesh->images.push_back(readImageBinary(input, *terrainData));
                continue;
            }
            if (imageRecord != "IMAGE")
                invalidScene("expected 'IMAGE' or 'IMAGE_BIN'");
            Mesh::Image value;
            value.width = read<std::uint32_t>(input, "image width");
            value.height = read<std::uint32_t>(input, "image height");
            const std::size_t pixelCount = readCount(input, "image pixel count", MaxIndices * 4);
            if (value.width == 0 || value.height == 0 ||
                pixelCount != static_cast<std::size_t>(value.width) * value.height * 4) {
                invalidScene("image dimensions do not match RGBA pixel data");
            }
            expect(input, "PIXELS");
            value.rgbaPixels.reserve(pixelCount);
            for (std::size_t pixel = 0; pixel < pixelCount; ++pixel) {
                const auto byte = read<unsigned>(input, "image pixel");
                if (byte > std::numeric_limits<std::uint8_t>::max()) {
                    invalidScene("image pixel is outside byte range");
                }
                value.rgbaPixels.push_back(static_cast<std::uint8_t>(byte));
            }
            mesh->images.push_back(std::move(value));
        }
        mesh->recalculateLocalBounds();
        meshes.push_back(std::move(mesh));
        // Inline geometry keeps one render handle per MeshRenderer.
        assetHandles.emplace_back();
        assetPaths.emplace_back();
    }

    expect(input, "ENTITIES");
    const std::size_t entityCount = readCount(input, "entity count", MaxEntities);
    Registry loaded;
    bool legacyMainLightAssigned = false;
    for (std::size_t entityIndex = 0; entityIndex < entityCount; ++entityIndex) {
        expect(input, "ENTITY");
        const Entity entity = loaded.create();
        bool hasTransform = false;
        bool hasRenderer = false;
        bool hasLight = false;
        bool hasReflectionProbe = false;
        bool hasDecal = false;
        bool hasThermalSignature = false;
        bool hasWind = false;
        bool hasCamera = false;
        bool hasScript = false;
        // Legacy COLOR_PICKER records are migrated into the component
        // that owns the rendered color. They are never written again.
        std::optional<Color> legacyColorPicker;
        bool hasParticleEmitter = false;
        bool hasFlipbookEmitter = false;
        bool hasProceduralCloud = false;
        bool hasCollider = false;
        bool hasRigidbody = false;
        bool hasTerrain = false;
        bool hasTerrainGrass = false;
        bool hasIdentity = false;
        bool hasTag = false;
        bool hasParent = false;
        bool hasHierarchyOrder = false;
        bool hasWater = false;

        while (true) {
            const auto component = read<std::string>(input, "component name");
            if (component == "END_ENTITY") {
                break;
            }
            if (component == "IDENTITY") {
                if (hasIdentity) {
                    invalidScene("entity contains an invalid IDENTITY component");
                }
                UUIDComponent uuid;
                uuid.value = read<UUID>(input, "object UUID");
                if (uuid.value == NullUUID) {
                    invalidScene("object UUID cannot be zero");
                }
                NameComponent name;
                input >> std::quoted(name.value);
                if (!input || name.value.empty()) {
                    invalidScene("could not read a non-empty object name");
                }
                loaded.add<UUIDComponent>(entity, uuid);
                loaded.add<NameComponent>(entity, std::move(name));
                reserveUUID(uuid.value);
                hasIdentity = true;
            } else if (component == "TAG") {
                if (hasTag) {
                    invalidScene("entity contains more than one TAG component");
                }
                TagComponent tag;
                input >> std::quoted(tag.value);
                if (!input || tag.value.empty()) {
                    invalidScene("could not read a non-empty actor tag");
                }
                loaded.add<TagComponent>(entity, std::move(tag));
                hasTag = true;
            } else if (component == "PARENT") {
                if (hasParent) {
                    invalidScene("entity contains an invalid PARENT component");
                }
                const UUID parent = read<UUID>(input, "parent UUID");
                if (parent == NullUUID) {
                    invalidScene("parent UUID cannot be zero");
                }
                loaded.add<ParentComponent>(entity, ParentComponent{.parentUuid = parent});
                hasParent = true;
            } else if (component == "HIERARCHY_ORDER") {
                if (hasHierarchyOrder) {
                    invalidScene("entity contains an invalid HIERARCHY_ORDER component");
                }
                loaded.add<HierarchyOrderComponent>(
                    entity, HierarchyOrderComponent{.value = read<std::uint32_t>(input, "hierarchy order")});
                hasHierarchyOrder = true;
            } else if (component == "TRANSFORM") {
                if (hasTransform) {
                    invalidScene("entity contains more than one Transform");
                }
                hasTransform = true;
                loaded.add<Transform>(entity, Transform{
                                                  .position = readVec3(input, "transform position"),
                                                  .rotation = readVec3(input, "transform rotation"),
                                                  .scale = readVec3(input, "transform scale"),
                                              });
            } else if (component == "GLASS_DESTRUCTION" || component == "GLASS_FRAGMENT_BINDING" ||
                       component == "GLASS_DEBRIS") {
                // Glass destruction was removed; the pane keeps its saved
                // mesh and collider as an ordinary static object.
                skipLegacyGlassComponent(input, component, version);
            } else if (component == "COLLIDER") {
                if (hasCollider) {
                    invalidScene("entity contains an invalid ColliderComponent");
                }
                hasCollider = true;
                loaded.add<ColliderComponent>(entity, readCollider(input));
            } else if (component == "RIGIDBODY") {
                if (hasRigidbody) {
                    invalidScene("entity contains an invalid RigidbodyComponent");
                }
                hasRigidbody = true;
                loaded.add<RigidbodyComponent>(entity, readRigidbody(input, version));
            } else if (component == "CHARACTER_CONTROLLER") {
                if (loaded.has<CharacterControllerComponent>(entity))
                    invalidScene("entity contains more than one CharacterControllerComponent");
                CharacterControllerComponent character;
                character.radius = readFloat(input, "character radius");
                character.height = readFloat(input, "character height");
                character.crouchHeight = readFloat(input, "character crouch height");
                character.stepOffset = readFloat(input, "character step offset");
                character.slopeLimit = readFloat(input, "character slope limit");
                character.skinWidth = readFloat(input, "character skin width");
                character.pushForce = readFloat(input, "character push force");
                character.gravityScale = readFloat(input, "character gravity scale");
                if (character.radius <= 0.0F || character.height < 2.0F * character.radius ||
                    character.crouchHeight < 2.0F * character.radius || character.crouchHeight > character.height ||
                    character.stepOffset < 0.0F || character.slopeLimit < 0.0F || character.slopeLimit >= 90.0F ||
                    character.skinWidth <= 0.0F || character.pushForce < 0.0F) {
                    invalidScene("character controller settings are invalid");
                }
                loaded.add<CharacterControllerComponent>(entity, character);
            } else if (component == "DESTRUCTIBLE") {
                if (loaded.has<DestructibleComponent>(entity))
                    invalidScene("entity contains more than one DestructibleComponent");
                DestructibleComponent destructible;
                const int mode = read<int>(input, "destructible fracture mode");
                const int material = read<int>(input, "destructible material");
                if (mode < 0 || mode > static_cast<int>(FractureMode::Children) || material < 0 ||
                    material > static_cast<int>(DestructibleMaterial::Custom))
                    invalidScene("destructible mode or material is invalid");
                destructible.mode = static_cast<FractureMode>(mode);
                destructible.material = static_cast<DestructibleMaterial>(material);
                destructible.pieces = read<std::uint32_t>(input, "destructible pieces");
                destructible.seed = read<std::uint32_t>(input, "destructible seed");
                destructible.density = readFloat(input, "destructible density");
                destructible.toughness = readFloat(input, "destructible toughness");
                destructible.bondStrength = readFloat(input, "destructible bond strength");
                destructible.anchorTolerance = readFloat(input, "destructible anchor tolerance");
                destructible.minDebrisSize = readFloat(input, "destructible minimum debris size");
                destructible.anchorToGround = readBool(input, "destructible anchor flag");
                destructible.persistent = readBool(input, "destructible persistence flag");
                if (destructible.pieces == 0 || destructible.pieces > 512 || destructible.density <= 0.0F ||
                    destructible.toughness <= 0.0F || destructible.bondStrength < 0.0F ||
                    destructible.anchorTolerance < 0.0F || destructible.minDebrisSize < 0.0F)
                    invalidScene("destructible settings are invalid");
                loaded.add<DestructibleComponent>(entity, destructible);
            } else if (component == "TERRAIN_STREAMER") {
                if (loaded.has<TerrainStreamerComponent>(entity))
                    invalidScene("entity contains more than one TerrainStreamerComponent");
                TerrainStreamerComponent streamer;
                std::string world;
                if (!(input >> std::quoted(world)))
                    invalidScene("terrain streamer world path is missing");
                streamer.world = world;
                streamer.enabled = readBool(input, "terrain streamer enabled flag");
                streamer.loadRadius = readFloat(input, "terrain streamer load radius");
                streamer.unloadMargin = readFloat(input, "terrain streamer unload margin");
                streamer.colliderRadius = readFloat(input, "terrain streamer collider radius");
                for (float& distance : streamer.lodDistances)
                    distance = readFloat(input, "terrain streamer LOD distance");
                streamer.skirtDepth = readFloat(input, "terrain streamer skirt depth");
                streamer.colliderStep = read<std::uint32_t>(input, "terrain streamer collider step");
                streamer.tilesPerFrame = read<std::uint32_t>(input, "terrain streamer tiles per frame");
                streamer.maxJobs = read<std::uint32_t>(input, "terrain streamer job limit");
                streamer.propRadius = readFloat(input, "terrain streamer prop radius");
                streamer.propsPerFrame = read<std::uint32_t>(input, "terrain streamer props per frame");
                streamer.shadowMinLod = read<std::uint32_t>(input, "terrain streamer shadow LOD");
                if (!(streamer.loadRadius > 0.0F) || streamer.unloadMargin < 0.0F || streamer.colliderRadius < 0.0F ||
                    streamer.colliderStep == 0 || streamer.tilesPerFrame == 0 || streamer.maxJobs == 0 ||
                    streamer.propRadius < 0.0F || streamer.propsPerFrame == 0)
                    invalidScene("terrain streamer settings are invalid");
                loaded.add<TerrainStreamerComponent>(entity, std::move(streamer));
            } else if (component == "TERRAIN" || component == "TERRAIN_V2" || component == "TERRAIN_BIN") {
                if (hasTerrain) {
                    invalidScene("entity contains more than one TerrainComponent");
                }
                hasTerrain = true;
                TerrainComponent terrain;
                if (component == "TERRAIN_BIN") {
                    if (version < TerrainFormatVersion || terrainData == nullptr) {
                        invalidScene("terrain binary data sidecar is missing");
                    }
                    terrain = readTerrainBinary(input, *terrainData);
                } else {
                    terrain = readTerrain(input, component == "TERRAIN_V2");
                }
                loaded.add<TerrainComponent>(entity, std::move(terrain));
            } else if (component == "TERRAIN_LAYERS") {
                if (version < TerrainMaterialLayersFormatVersion || !hasTerrain) {
                    invalidScene("terrain material layers must follow TerrainComponent");
                }
                readTerrainLayers(input, terrainData, loaded.get<TerrainComponent>(entity));
            } else if (component == "TERRAIN_GRASS" || component == "TERRAIN_GRASS_V2") {
                if (hasTerrainGrass)
                    invalidScene("entity contains more than one TerrainGrassComponent");
                hasTerrainGrass = true;
                const std::size_t meshId = readCount(input, "grass mesh reference", meshes.size());
                if (meshId >= meshes.size())
                    invalidScene("grass references an unknown mesh");
                TerrainGrassComponent grass;
                grass.mesh = meshSource(meshId);
                grass.material = readMaterial(input, version);
                grass.castShadow = readBool(input, "grass cast-shadow flag");
                const std::size_t count =
                    readCount(input, "grass instance count", TerrainGrassComponent::MaximumInstances);
                grass.instances.reserve(count);
                for (std::size_t i = 0; i < count; ++i) {
                    TerrainGrassInstance instance;
                    instance.position = readVec3(input, "grass instance position");
                    instance.yaw = readFloat(input, "grass instance yaw");
                    instance.scale = readFloat(input, "grass instance scale");
                    if (component == "TERRAIN_GRASS_V2") {
                        instance.bendX = readFloat(input, "grass instance bend x");
                        instance.bendZ = readFloat(input, "grass instance bend z");
                        instance.trampled = readFloat(input, "grass instance trample amount");
                    }
                    if (instance.scale <= 0.0F || instance.trampled < 0.0F || instance.trampled > 1.0F ||
                        std::hypot(instance.bendX, instance.bendZ) > 1.001F) {
                        invalidScene("grass instance deformation is invalid");
                    }
                    grass.instances.push_back(instance);
                }
                loaded.add<TerrainGrassComponent>(entity, std::move(grass));
            } else if (component == "MESH_RENDERER") {
                if (hasRenderer) {
                    invalidScene("entity contains more than one MeshRenderer");
                }
                if (hasLight) {
                    invalidScene("a LightComponent cannot have a MeshRenderer");
                }
                hasRenderer = true;
                const auto meshId = read<long long>(input, "mesh reference");
                if (meshId < -1 || (meshId >= 0 && static_cast<std::size_t>(meshId) >= meshes.size())) {
                    invalidScene("MeshRenderer references an unknown mesh");
                }
                MeshRenderer renderer;
                if (meshId >= 0) {
                    const auto index = static_cast<std::size_t>(meshId);
                    if (assetHandles[index])
                        renderer.mesh = assetHandles[index];
                    else
                        renderer.mesh = meshes[index];
                }
                if (version >= MaterialShaderFormatVersion) {
                    const auto shader = read<unsigned>(input, "material shader");
                    if (shader > static_cast<unsigned>(MaterialShader::Water)) {
                        invalidScene("invalid material shader");
                    }
                    renderer.material.shader = static_cast<MaterialShader>(shader);
                }
                if (version >= MaterialShaderSourceFormatVersion) {
                    const auto shaderSource = read<unsigned>(input, "material shader source");
                    if (shaderSource > static_cast<unsigned>(MaterialShaderSource::ShaderGraph)) {
                        invalidScene("invalid material shader source");
                    }
                    renderer.material.shaderSource = static_cast<MaterialShaderSource>(shaderSource);
                }
                if (version >= ShaderGraphMaterialFormatVersion) {
                    std::string shaderGraphAsset;
                    input >> std::quoted(shaderGraphAsset);
                    const std::filesystem::path asset = std::filesystem::path{shaderGraphAsset}.lexically_normal();
                    if (!input || asset.is_absolute() || (!asset.empty() && *asset.begin() == "..")) {
                        invalidScene("Shader Graph asset must be relative to Assets");
                    }
                    renderer.material.shaderGraphAsset = asset;
                    // Before v20, a non-empty graph asset was the only persisted indication
                    // that the material used a Shader Graph.
                    if (version < MaterialShaderSourceFormatVersion && !asset.empty()) {
                        renderer.material.shaderSource = MaterialShaderSource::ShaderGraph;
                    }
                }
                renderer.material.pbr = readMaterial(input, version);
                renderer.material.synchronizeRenderStateFromPbr();
                renderer.materialOverride =
                    version >= MaterialOverrideFormatVersion ? readBool(input, "material-override flag") : false;
                renderer.castShadow = readBool(input, "cast-shadow flag");
                renderer.cullingBatch = read<std::uint32_t>(input, "culling batch");
                loaded.add<MeshRenderer>(entity, std::move(renderer));
            } else if (component == "WATER") {
                if (version < WaterBodyFormatVersion || hasWater)
                    invalidScene("invalid WaterBodyComponent");
                const unsigned type = read<unsigned>(input, "water type");
                if (type > static_cast<unsigned>(WaterBodyType::River))
                    invalidScene("unknown water type");
                WaterBodyComponent water;
                water.type = static_cast<WaterBodyType>(type);
                water.shallowColor = readVec3(input, "water shallow color");
                water.deepColor = readVec3(input, "water deep color");
                water.absorptionCoefficient = readVec3(input, "water absorption");
                water.scatteringCoefficient = readVec3(input, "water scattering");
                water.roughness = readFloat(input, "water roughness");
                water.ior = readFloat(input, "water IOR");
                water.refractionStrength = readFloat(input, "water refraction strength");
                water.normalStrength = readFloat(input, "water normal strength");
                water.foamIntensity = readFloat(input, "water foam intensity");
                water.foamThreshold = readFloat(input, "water foam threshold");
                water.maxDepth = readFloat(input, "water max depth");
                water.normalMap = read<std::int32_t>(input, "water normal map");
                water.foamTexture = read<std::int32_t>(input, "water foam texture");
                water.flowMap = read<std::int32_t>(input, "water flow map");
                water.enableSSR = readBool(input, "water SSR flag");
                water.enableCaustics = readBool(input, "water caustics flag");
                water.enableUnderwater = readBool(input, "water underwater flag");
                if (version >= WaterExecutionPolicyFormatVersion) {
                    if (version >= WaterExecutionTierFormatVersion) {
                        const unsigned tier = read<unsigned>(input, "water execution tier");
                        if (tier > static_cast<unsigned>(WaterExecutionTier::FullVirtual)) {
                            invalidScene("invalid water execution tier");
                        }
                        water.execution.tier = static_cast<WaterExecutionTier>(tier);
                    } else {
                        water.execution.tier = WaterExecutionTier::Auto;
                    }
                    const unsigned geometry = read<unsigned>(input, "water geometry mode");
                    const unsigned shading = read<unsigned>(input, "water shading mode");
                    const unsigned state = read<unsigned>(input, "water state mode");
                    if (geometry > static_cast<unsigned>(WaterGeometryMode::VirtualClipmap) ||
                        shading > static_cast<unsigned>(WaterShadingMode::Budgeted) ||
                        state > static_cast<unsigned>(WaterStateMode::Sparse)) {
                        invalidScene("invalid water execution policy");
                    }
                    water.execution.geometry = static_cast<WaterGeometryMode>(geometry);
                    water.execution.shading = static_cast<WaterShadingMode>(shading);
                    water.execution.state = static_cast<WaterStateMode>(state);
                    water.execution.switchMargin = readFloat(input, "water switch margin");
                    water.execution.minGeometryHoldFrames = read<std::uint32_t>(input, "water geometry hold frames");
                    water.execution.minShadingHoldFrames = read<std::uint32_t>(input, "water shading hold frames");
                    if (water.execution.switchMargin < 0.0F || water.execution.switchMargin > 4.0F ||
                        water.execution.minGeometryHoldFrames > 100000U ||
                        water.execution.minShadingHoldFrames > 100000U) {
                        invalidScene("invalid water execution policy thresholds");
                    }
                }
                water.waveCount = static_cast<std::uint32_t>(readCount(input, "water wave count", water.waves.size()));
                const std::size_t boundaryCount = readCount(input, "water boundary count", 100000);
                const std::size_t splineCount = readCount(input, "water spline count", 100000);
                for (std::uint32_t index = 0; index < water.waveCount; ++index) {
                    auto& wave = water.waves[index];
                    wave.direction = {readFloat(input, "wave direction x"), readFloat(input, "wave direction y")};
                    wave.amplitude = readFloat(input, "wave amplitude");
                    wave.wavelength = readFloat(input, "wave wavelength");
                    wave.speed = readFloat(input, "wave speed");
                    wave.steepness = readFloat(input, "wave steepness");
                    if (wave.direction.length() < 1.0e-4F || wave.amplitude < 0.0F || wave.wavelength <= 0.0F ||
                        wave.steepness < 0.0F || wave.steepness > 1.0F)
                        invalidScene("water wave is invalid");
                }
                water.lakeBoundary.resize(boundaryCount);
                for (Vec3& point : water.lakeBoundary)
                    point = readVec3(input, "water boundary point");
                water.riverSpline.resize(splineCount);
                for (RiverSplinePoint& point : water.riverSpline) {
                    point.position = readVec3(input, "river spline point");
                    point.width = readFloat(input, "river width");
                    point.depth = readFloat(input, "river depth");
                    point.flowSpeed = readFloat(input, "river flow speed");
                    if (point.width <= 0.0F || point.depth < 0.0F)
                        invalidScene("river spline is invalid");
                }
                if (water.roughness < 0.0F || water.roughness > 1.0F || water.ior <= 1.0F || water.maxDepth <= 0.0F ||
                    water.refractionStrength < 0.0F || water.normalStrength < 0.0F)
                    invalidScene("water material is invalid");
                loaded.add<WaterBodyComponent>(entity, std::move(water));
                // Older scene versions stored shape data in the water
                // material component.  Materialise the new authoring
                // component on load so every live water entity follows
                // the WaterBody + WaterShape archetype.
                const WaterBodyComponent& loadedWater = loaded.get<WaterBodyComponent>(entity);
                WaterShapeComponent shape{};
                shape.type = loadedWater.type;
                shape.lakePolygon = loadedWater.lakeBoundary;
                shape.riverSpline = loadedWater.riverSpline;
                loaded.add<WaterShapeComponent>(entity, std::move(shape));
                hasWater = true;
            } else if (component == "WIND" || component == "WIND_V2") {
                if (hasWind)
                    invalidScene("entity contains more than one WindComponent");
                hasWind = true;
                WindComponent wind;
                wind.direction = readVec3(input, "wind direction");
                wind.strength = readFloat(input, "wind strength");
                wind.gustStrength = readFloat(input, "wind gust strength");
                wind.frequency = readFloat(input, "wind frequency");
                if (component == "WIND_V2")
                    wind.range = readFloat(input, "wind range");
                wind.enabled = readBool(input, "wind enabled flag");
                if (wind.direction.length() <= 1.0e-4F || wind.strength < 0.0F || wind.gustStrength < 0.0F ||
                    wind.frequency < 0.0F || wind.range <= 0.0F) {
                    invalidScene("wind settings are invalid");
                }
                loaded.add<WindComponent>(entity, wind);
            } else if (component == "LIGHT") {
                if (hasLight) {
                    invalidScene("entity contains more than one LightComponent");
                }
                if (hasRenderer) {
                    invalidScene("a LightComponent cannot have a MeshRenderer");
                }
                hasLight = true;
                const int type = read<int>(input, "light type");
                if (type < static_cast<int>(LightType::Directional) || type > static_cast<int>(LightType::Spot)) {
                    invalidScene("unknown light type");
                }
                LightComponent light;
                light.type = static_cast<LightType>(type);
                light.color = readColor(input, "light color");
                light.intensity = readFloat(input, "light intensity");
                light.range = readFloat(input, "light range");
                light.innerConeAngle = readFloat(input, "spot inner cone angle");
                light.outerConeAngle = readFloat(input, "spot outer cone angle");
                light.enabled = readBool(input, "light enabled flag");
                light.castShadows = readBool(input, "light cast-shadows flag");
                light.mainLight =
                    version >= RigidbodyStateFormatVersion - 1 && readBool(input, "light main-light flag");
                // Prior formats made the sole enabled directional light
                // implicit. Preserve that scene intent on migration.
                if (version < RigidbodyStateFormatVersion - 1 && light.type == LightType::Directional &&
                    light.enabled && !legacyMainLightAssigned) {
                    light.mainLight = true;
                    legacyMainLightAssigned = true;
                }
                if (version >= LightProfileFormatVersion) {
                    const int profile = read<int>(input, "light profile");
                    if (profile < 0 || profile >= LightProfileCount)
                        invalidScene("invalid light profile");
                    light.profile = static_cast<LightProfile>(profile);
                    std::string iesPath;
                    if (!(input >> std::quoted(iesPath)))
                        invalidScene("could not read light IES profile path");
                    light.iesProfile = iesPath;
                }
                if (light.range <= 0.0F || light.innerConeAngle < 0.0F || light.outerConeAngle <= 0.0F ||
                    light.innerConeAngle > light.outerConeAngle || light.outerConeAngle >= 90.0F) {
                    invalidScene("local light settings are invalid");
                }
                loaded.add<LightComponent>(entity, light);
            } else if (component == "REFLECTION_PROBE") {
                if (version < ReflectionProbeFormatVersion || hasReflectionProbe) {
                    invalidScene("invalid ReflectionProbeComponent");
                }
                const auto shape = read<unsigned>(input, "reflection probe shape");
                if (shape > static_cast<unsigned>(ReflectionProbeShape::Sphere)) {
                    invalidScene("unknown reflection probe shape");
                }
                ReflectionProbeComponent probe;
                probe.shape = static_cast<ReflectionProbeShape>(shape);
                probe.extents = readVec3(input, "reflection probe extents");
                probe.blendDistance = readFloat(input, "reflection probe blend distance");
                probe.priority = read<std::int32_t>(input, "reflection probe priority");
                probe.enabled = readBool(input, "reflection probe enabled flag");
                probe.boxProjection = readBool(input, "reflection probe box-projection flag");
                if (probe.extents.x() <= 0.0F ||
                    (probe.shape == ReflectionProbeShape::Box &&
                     (probe.extents.y() <= 0.0F || probe.extents.z() <= 0.0F)) ||
                    probe.blendDistance < 0.0F) {
                    invalidScene("reflection probe volume is invalid");
                }
                loaded.add<ReflectionProbeComponent>(entity, probe);
                hasReflectionProbe = true;
            } else if (component == "DECAL") {
                if (version < DecalFormatVersion || hasDecal)
                    invalidScene("invalid DecalComponent");
                const auto shape = read<unsigned>(input, "decal shape");
                if (shape > static_cast<unsigned>(DecalShape::Crack))
                    invalidScene("unknown decal shape");
                DecalComponent decal;
                decal.shape = static_cast<DecalShape>(shape);
                if (!(input >> std::quoted(decal.albedoTexture) >> std::quoted(decal.normalTexture)))
                    invalidScene("could not read decal texture paths");
                decal.color = readVec3(input, "decal colour");
                decal.opacity = readFloat(input, "decal opacity");
                decal.roughness = readFloat(input, "decal roughness");
                decal.metallic = readFloat(input, "decal metallic");
                decal.normalStrength = readFloat(input, "decal normal strength");
                decal.emissiveColor = readVec3(input, "decal emissive colour");
                decal.emissiveIntensity = readFloat(input, "decal emissive intensity");
                decal.angleFade = readFloat(input, "decal angle fade");
                decal.edgeFade = readFloat(input, "decal edge fade");
                decal.sortOrder = read<std::int32_t>(input, "decal sort order");
                decal.seed = read<std::uint32_t>(input, "decal seed");
                const auto channels = read<unsigned>(input, "decal channels");
                if (channels > DecalChannelAll)
                    invalidScene("decal channel mask is invalid");
                decal.channels = static_cast<std::uint8_t>(channels);
                decal.enabled = readBool(input, "decal enabled flag");
                loaded.add<DecalComponent>(entity, decal);
                hasDecal = true;
            } else if (component == "THERMAL_SIGNATURE") {
                if (version < DecalFormatVersion || hasThermalSignature)
                    invalidScene("invalid ThermalSignatureComponent");
                ThermalSignatureComponent thermal;
                thermal.temperature = readFloat(input, "thermal temperature");
                thermal.intensity = readFloat(input, "thermal intensity");
                thermal.enabled = readBool(input, "thermal enabled flag");
                loaded.add<ThermalSignatureComponent>(entity, thermal);
                hasThermalSignature = true;
            } else if (AI::readComponent(component, input, loaded, entity)) {
                // AI_AGENT, AI_PERCEIVABLE, AI_PATROL, NAV_SURFACE, NAV_LINK
            } else if (component == "CAMERA") {
                if (hasCamera) {
                    invalidScene("entity contains more than one CameraComponent");
                }
                hasCamera = true;
                const int projection = read<int>(input, "camera projection");
                if (projection < static_cast<int>(CameraProjection::Perspective) ||
                    projection > static_cast<int>(CameraProjection::Orthographic)) {
                    invalidScene("unknown camera projection");
                }
                CameraComponent camera;
                camera.projection = static_cast<CameraProjection>(projection);
                camera.fieldOfView = readFloat(input, "camera field of view");
                camera.orthographicSize = readFloat(input, "camera orthographic size");
                camera.nearClip = readFloat(input, "camera near clip");
                camera.farClip = readFloat(input, "camera far clip");
                camera.aspectRatio = readFloat(input, "camera aspect ratio");
                camera.primary = readBool(input, "camera primary flag");
                if (!camera.isValid()) {
                    invalidScene("camera settings are invalid");
                }
                loaded.add<CameraComponent>(entity, camera);
            } else if (component == "SCRIPT") {
                if (hasScript) {
                    invalidScene("entity contains more than one ScriptComponent");
                }
                hasScript = true;
                ScriptComponent script;
                input >> std::quoted(script.className);
                if (!input) {
                    invalidScene("could not read script class name");
                }
                script.enabled = readBool(input, "script enabled flag");
                if (version >= ScriptFieldsFormatVersion) {
                    const auto fieldCount = readCount(input, "script field count", 10000);
                    for (std::size_t fieldIndex = 0; fieldIndex < fieldCount; ++fieldIndex) {
                        expect(input, "SCRIPT_FIELD");
                        std::string fieldName;
                        input >> std::quoted(fieldName);
                        std::string type;
                        input >> type;
                        if (!input || fieldName.empty())
                            invalidScene("invalid script field");
                        if (type == "BOOL")
                            script.fields[fieldName] = readBool(input, "script bool field");
                        else if (type == "INT")
                            script.fields[fieldName] = read<int>(input, "script int field");
                        else if (type == "FLOAT")
                            script.fields[fieldName] = readFloat(input, "script float field");
                        else if (type == "DOUBLE")
                            script.fields[fieldName] = read<double>(input, "script double field");
                        else if (type == "VEC3")
                            script.fields[fieldName] = readVec3(input, "script vec3 field");
                        else if (type == "COLOR")
                            script.fields[fieldName] = readColorRgba(input, "script color field");
                        else if (type == "STRING") {
                            std::string value;
                            input >> std::quoted(value);
                            if (!input)
                                invalidScene("could not read script string field");
                            script.fields[fieldName] = std::move(value);
                        } else
                            invalidScene("unknown script field type '" + type + "'");
                    }
                }
                loaded.add<ScriptComponent>(entity, std::move(script));
            } else if (component == "COLOR_PICKER") {
                if (legacyColorPicker) {
                    invalidScene("entity contains more than one legacy COLOR_PICKER record");
                }
                legacyColorPicker = readColorRgba(input, "color picker color");
            } else if (component == "PARTICLE_EMITTER") {
                if (hasParticleEmitter) {
                    invalidScene("entity contains more than one ParticleEmitterComponent");
                }
                hasParticleEmitter = true;
                loaded.add<ParticleEmitterComponent>(entity, ParticleEmitterComponent{
                                                                 .emitter = readParticleEmitter(input),
                                                             });
            } else if (component == "SMOKE_EMITTER" || component == "FLIPBOOK_EMITTER") {
                if (hasFlipbookEmitter || hasParticleEmitter) {
                    invalidScene("entity contains an invalid FlipbookEmitterComponent");
                }
                hasFlipbookEmitter = true;
                loaded.add<FlipbookEmitterComponent>(
                    entity, FlipbookEmitterComponent{.emitter = readFlipbookEmitter(input, component == "SMOKE_EMITTER")});
            } else if (component == "PROCEDURAL_CLOUD") {
                if (hasProceduralCloud) {
                    invalidScene("entity contains more than one ProceduralCloudComponent");
                }
                hasProceduralCloud = true;
                loaded.add<ProceduralCloudComponent>(entity, readProceduralCloud(input));
            } else {
                invalidScene("unknown component '" + component + "'");
            }
        }
        if (!hasIdentity) {
            invalidScene("entity is missing IDENTITY");
        }
        if (legacyColorPicker) {
            if (hasLight) {
                loaded.get<LightComponent>(entity).color = *legacyColorPicker;
            }
            if (hasParticleEmitter) {
                loaded.get<ParticleEmitterComponent>(entity).emitter.color = *legacyColorPicker;
            }
            if (hasFlipbookEmitter) {
                loaded.get<FlipbookEmitterComponent>(entity).emitter.color = *legacyColorPicker;
            }
        }
        if (hasTerrain) {
            if (!hasRenderer)
                invalidScene("terrain entity is missing MeshRenderer");
            const auto mesh = std::make_shared<Mesh>(loaded.get<TerrainComponent>(entity).createMesh());
            loaded.get<MeshRenderer>(entity).mesh = mesh;
            loaded.get<TerrainComponent>(entity).applyMaterialLayers(*mesh,
                                                                     loaded.get<MeshRenderer>(entity).material.pbr);
            if (hasCollider) {
                if (auto* meshCollider = std::get_if<MeshCollider>(&loaded.get<ColliderComponent>(entity).shape)) {
                    meshCollider->mesh = mesh;
                }
            }
        }
        if (hasRenderer && hasCollider &&
            std::holds_alternative<RampCollider>(loaded.get<ColliderComponent>(entity).shape)) {
            // Ramps must remain legible from either side in the editor and
            // use the renderer's dedicated two-sided material stream.
            auto& material = loaded.get<MeshRenderer>(entity).material;
            material.pbr.doubleSided = true;
            material.synchronizeRenderStateFromPbr();
        }
        if (hasTerrainGrass && !hasTerrain) {
            invalidScene("TerrainGrassComponent requires TerrainComponent");
        }
        if (hasWater)
            WaterSystem{}.rebuild(loaded, entity);
    }

    expect(input, "END_SCENE");
    std::string trailing;
    if (input >> trailing) {
        invalidScene("unexpected data after END_SCENE");
    }

    std::unordered_map<UUID, Entity> entitiesByUuid;
    std::unordered_map<UUID, UUID> parentsByUuid;
    loaded.view<UUIDComponent>([&](const Entity entity, const UUIDComponent& uuid) {
        if (!entitiesByUuid.emplace(uuid.value, entity).second) {
            invalidScene("object UUID is duplicated");
        }
        if (loaded.has<ParentComponent>(entity)) {
            const UUID parent = loaded.get<ParentComponent>(entity).parentUuid;
            if (parent == uuid.value) {
                invalidScene("object cannot be its own parent");
            }
            parentsByUuid.emplace(uuid.value, parent);
        }
    });
    for (const auto& [child, parent] : parentsByUuid) {
        if (!entitiesByUuid.contains(parent)) {
            invalidScene("parent UUID does not refer to an object in this scene");
        }
        std::unordered_set<UUID> visited;
        UUID current = child;
        auto parentIt = parentsByUuid.find(current);
        while (parentIt != parentsByUuid.end()) {
            current = parentIt->second;
            if (!visited.insert(current).second) {
                invalidScene("parent hierarchy contains a cycle");
            }
            parentIt = parentsByUuid.find(current);
        }
    }

    TransformSystem::invalidate(loaded);
    TransformSystem::updateDirty(loaded);
    loaded.view<ColliderComponent, MeshRenderer>(
        [&](const Entity, ColliderComponent& collider, const MeshRenderer& renderer) {
            if (auto* meshCollider = std::get_if<MeshCollider>(&collider.shape)) {
                // A shared live resource belongs to a scene the renderer may
                // be using on another thread, which releases its decoded
                // geometry after upload. Do not read its source; decode a
                // private copy for PhysX to cook instead.
                const auto& resource = renderer.mesh.resource();
                if (resource && sharedLiveResources.contains(resource.get()))
                    meshCollider->mesh = assetManager.loadMesh(resource->sourcePath).shared();
                else
                    meshCollider->mesh = renderer.mesh.source();
            }
        });
    registry = std::move(loaded);
    // Registry replacement preserves its address, but invalidates all
    // address-keyed runtime caches and every deserialized world transform.
    TransformSystem::invalidate(registry);
    TransformSystem::updateDirty(registry);
}

void SceneSerializer::load(Registry& registry, std::istream& input, std::optional<std::uint32_t>& msaaSamples) {
    std::optional<AntialiasingLevel> antialiasing;
    load(registry, input, antialiasing);
    msaaSamples = antialiasing ? std::optional{msaaFromAntialiasing(*antialiasing)} : std::nullopt;
}
#endif
} // namespace Engine

// NOLINTEND(readability-magic-numbers)
