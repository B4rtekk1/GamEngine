#include "Engine/Assets/Gmesh.h"

#include "CookCache.h"
#include "Engine/Assets/Gtex.h"
#include "Engine/Assets/TextureCooker.h"
#include "Engine/Renderer/Geometry/GpuVertex.h"
#include "Engine/Renderer/Geometry/Mesh.h"
#include "Engine/Renderer/Geometry/MeshLod.h"
#include "Engine/Renderer/Geometry/Meshlet.h"
#include "FbxLoader.h"
#include "GlbLoader.h"

#include <meshoptimizer.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstring>
#include <fstream>
#include <limits>
#include <ranges>
#include <string>
#include <thread>
#include <type_traits>

namespace Engine::Assets {
namespace {
constexpr std::array<char, 8> magic{'G', 'M', 'E', 'S', 'H', '\0', '\0', '\0'};
// 8: meshlet-friendly triangle order (build_meshlets); same layout as 7.
// 9: automatic per-section LOD chains (HeaderLodV9 + lodIndices stream, LOD
//    nodes appended to meshletClusters).
// 10: compressed container: vertices stored as GpuVertex (the exact data the
//     renderer uploads) in fetch order, every large stream encoded with the
//     meshoptimizer vertex/index codecs and prefixed by its byte size.
constexpr std::uint32_t version = 10;
// Version of the cooked geometry itself, used in cook keys. A container-only
// change (like 9 -> 10) re-encodes existing files without re-importing sources.
constexpr std::uint32_t contentVersion = 9;
constexpr std::uint32_t VertexChunk = 1U << 16U;
constexpr std::uint64_t maxBlobBytes = 1ULL << 36U;
// 12: leaf-strewn ground materials are no longer classified as foliage.
constexpr std::uint32_t FbxImporterVersion = 26; // 26: sidecar maps also used when the FBX names textures that are not on disk (UEFN exports); 25: Megascans sidecar Fuzz sheen and Specular F0 tint; 24: Megascans sidecar cavity multiplied into AO; 23: Megascans sidecar displacement and metadata scale; 13: FBX emission; 14: Bistro glass; 16: Bistro lamp and window glow; 17: brighter string lights; 18: dimmer lamp glass; 19: transmissive Bistro glass; 20: glass reflectivity; 21: Bistro lamp and string-light glow halved; 22: interior facade duplicate dropped
constexpr std::uint32_t maxElements = 100'000'000;

struct HeaderV1 {
    std::array<char, 8> magic;
    std::uint32_t version;
    std::uint32_t vertices;
    std::uint32_t indices;
    std::uint32_t materials;
    std::uint32_t images;
};

struct FilePrefix final {
    std::array<char, 8> magic;
    std::uint32_t version;
};

struct Header final {
    std::array<char, 8> magic;
    std::uint32_t version;
    std::uint32_t vertices;
    std::uint32_t indices;
    std::uint32_t meshlets;
    std::uint32_t meshletVertices;
    std::uint32_t meshletTriangles;
    std::uint32_t materials;
    std::uint32_t images;
    std::uint32_t renderSections;
    std::uint32_t meshletClusters;
    std::uint32_t meshletClusterRoot;
    AABB localBounds;
};

/** Follows Header from version 9; the lodIndices stream follows meshletClusters. */
struct HeaderLodV9 final {
    std::uint32_t lodIndices;
    std::uint32_t reserved;
};

struct RenderSectionV3 final {
    std::uint32_t firstIndex, indexCount, firstMeshlet, meshletCount, materialIndex;
    AABB localBounds{};
};

static_assert(std::is_trivially_copyable_v<Vertex>);
static_assert(std::is_trivially_copyable_v<PBRMaterial>);

// gmesh v7 stores PBRMaterial records including the glass tail
// (transmission ... glassTextureTransforms). Versions before 7 stored only
// the fields preceding `transmission`.
constexpr std::size_t LegacyMaterialStride = offsetof(PBRMaterial, transmission);
static_assert(std::is_standard_layout_v<PBRMaterial>);
static_assert(std::is_trivially_copyable_v<Meshlet>);
static_assert(std::is_trivially_copyable_v<Mesh::RenderSection>);
static_assert(std::is_trivially_copyable_v<MeshletClusterNode>);

template <class T> bool write(std::ofstream& file, const T& value) {
    file.write(reinterpret_cast<const char*>(&value), sizeof value);
    return static_cast<bool>(file);
}

template <class T> bool read(std::ifstream& file, T& value) {
    file.read(reinterpret_cast<char*>(&value), sizeof value);
    return static_cast<bool>(file);
}

template <class T> bool write_vector(std::ofstream& file, const std::vector<T>& values) {
    if (values.empty())
        return true;
    file.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(T)));
    return static_cast<bool>(file);
}

template <class T> bool read_vector(std::ifstream& file, std::vector<T>& values) {
    if (values.empty())
        return true;
    file.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(T)));
    return static_cast<bool>(file);
}

bool read_materials(std::ifstream& file, std::vector<PBRMaterial>& materials, std::uint32_t fileVersion) {
    if (fileVersion >= 7)
        return read_vector(file, materials);
    for (auto& material : materials) {
        material = PBRMaterial{};
        file.read(reinterpret_cast<char*>(&material), static_cast<std::streamsize>(LegacyMaterialStride));
        if (!file)
            return false;
    }
    return true;
}

bool write_materials(std::ofstream& file, const std::vector<PBRMaterial>& materials) {
    return write_vector(file, materials);
}

// ---------------------------------------------------------------------------
// v10 stream codecs. Every encoded stream is written as a uint64 byte size
// followed by its payload, so readers can skip streams they do not need.
using Blob = std::vector<unsigned char>;

bool write_blob(std::ofstream& file, const Blob& blob) {
    const std::uint64_t size = blob.size();
    if (!write(file, size))
        return false;
    if (!blob.empty())
        file.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
    return static_cast<bool>(file);
}

bool read_blob(std::ifstream& file, Blob& blob) {
    std::uint64_t size{};
    if (!read(file, size) || size > maxBlobBytes)
        return false;
    blob.resize(static_cast<std::size_t>(size));
    if (!blob.empty())
        file.read(reinterpret_cast<char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
    return static_cast<bool>(file);
}

bool skip_blob(std::ifstream& file) {
    std::uint64_t size{};
    if (!read(file, size) || size > maxBlobBytes)
        return false;
    file.seekg(static_cast<std::streamoff>(size), std::ios::cur);
    return static_cast<bool>(file);
}

[[nodiscard]] Vertex unpack_vertex(const GpuVertex& packed) noexcept {
    Vertex vertex;
    vertex.position = Vec3{packed.px, packed.py, packed.pz};
    vertex.color = Vec3{glm::vec3{glm::unpackUnorm4x8(packed.color)}};
    vertex.texCoord = Vec2{glm::unpackHalf2x16(packed.texCoord)};
    vertex.normal = Vec3{GpuVertex::unpackNormal(packed.tangentFrame)};
    vertex.tangent = Vec4{GpuVertex::unpackTangent(packed.tangentFrame)};
    vertex.texCoord1 = Vec2{glm::unpackHalf2x16(packed.texCoord1)};
    vertex.materialIndex = packed.materialIndex;
    return vertex;
}

void append_bytes(Blob& blob, const void* data, const std::size_t size) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    blob.insert(blob.end(), bytes, bytes + size);
}

/** GpuVertex stream in independent 64Ki-vertex chunks (bounded scratch memory). */
[[nodiscard]] bool encode_vertices(const std::vector<Vertex>& vertices, Blob& blob) {
    blob.clear();
    std::vector<GpuVertex> packed(VertexChunk);
    Blob scratch(meshopt_encodeVertexBufferBound(VertexChunk, sizeof(GpuVertex)));
    for (std::size_t first = 0; first < vertices.size(); first += VertexChunk) {
        const std::size_t count = std::min<std::size_t>(VertexChunk, vertices.size() - first);
        for (std::size_t index = 0; index < count; ++index)
            packed[index] = GpuVertex::pack(vertices[first + index]);
        const std::size_t bytes = meshopt_encodeVertexBufferLevel(scratch.data(), scratch.size(), packed.data(), count,
                                                                  sizeof(GpuVertex), 2, 1);
        if (bytes == 0 || bytes > std::numeric_limits<std::uint32_t>::max())
            return false;
        const auto chunkBytes = static_cast<std::uint32_t>(bytes);
        append_bytes(blob, &chunkBytes, sizeof chunkBytes);
        append_bytes(blob, scratch.data(), bytes);
    }
    return true;
}

[[nodiscard]] bool decode_vertices(const Blob& blob, std::vector<Vertex>& vertices) {
    // Chunks are independent: locate them first, then decode in parallel.
    struct Chunk {
        std::size_t offset{};
        std::uint32_t bytes{};
    };
    std::vector<Chunk> chunks;
    chunks.reserve((vertices.size() + VertexChunk - 1U) / VertexChunk);
    std::size_t cursor = 0;
    for (std::size_t first = 0; first < vertices.size(); first += VertexChunk) {
        std::uint32_t bytes{};
        if (blob.size() - cursor < sizeof bytes)
            return false;
        std::memcpy(&bytes, blob.data() + cursor, sizeof bytes);
        cursor += sizeof bytes;
        if (bytes > blob.size() - cursor)
            return false;
        chunks.push_back({cursor, bytes});
        cursor += bytes;
    }
    if (cursor != blob.size())
        return false;
    std::atomic<std::size_t> next{0};
    std::atomic<bool> failed{false};
    const auto worker = [&] {
        std::vector<GpuVertex> packed(VertexChunk);
        for (std::size_t chunk = next.fetch_add(1); chunk < chunks.size() && !failed.load(std::memory_order_relaxed);
             chunk = next.fetch_add(1)) {
            const std::size_t first = chunk * VertexChunk;
            const std::size_t count = std::min<std::size_t>(VertexChunk, vertices.size() - first);
            if (meshopt_decodeVertexBuffer(packed.data(), count, sizeof(GpuVertex), blob.data() + chunks[chunk].offset,
                                           chunks[chunk].bytes) != 0) {
                failed = true;
                return;
            }
            for (std::size_t index = 0; index < count; ++index)
                vertices[first + index] = unpack_vertex(packed[index]);
        }
    };
    const std::size_t threads =
        std::min<std::size_t>(chunks.size(), std::max(1U, std::thread::hardware_concurrency()));
    std::vector<std::jthread> pool;
    for (std::size_t thread = 1; thread < threads; ++thread)
        pool.emplace_back(worker);
    worker();
    pool.clear();
    return !failed;
}

/** Triangle lists (Mesh::indices, Mesh::lodIndices). */
[[nodiscard]] bool encode_triangles(const std::vector<std::uint32_t>& indices, const std::size_t vertexCount,
                                    Blob& blob) {
    blob.clear();
    if (indices.empty())
        return true;
    blob.resize(meshopt_encodeIndexBufferBound(indices.size(), vertexCount));
    blob.resize(meshopt_encodeIndexBuffer(blob.data(), blob.size(), indices.data(), indices.size()));
    return !blob.empty();
}

[[nodiscard]] bool decode_triangles(const Blob& blob, std::vector<std::uint32_t>& indices) {
    return indices.empty() ? blob.empty()
                           : meshopt_decodeIndexBuffer(indices.data(), indices.size(), sizeof(std::uint32_t),
                                                       blob.data(), blob.size()) == 0;
}

/** Arbitrary index sequences (Mesh::meshletVertices). */
[[nodiscard]] bool encode_sequence(const std::vector<std::uint32_t>& indices, const std::size_t vertexCount,
                                   Blob& blob) {
    blob.clear();
    if (indices.empty())
        return true;
    blob.resize(meshopt_encodeIndexSequenceBound(indices.size(), vertexCount));
    blob.resize(meshopt_encodeIndexSequence(blob.data(), blob.size(), indices.data(), indices.size()));
    return !blob.empty();
}

[[nodiscard]] bool decode_sequence(const Blob& blob, std::vector<std::uint32_t>& indices) {
    return indices.empty() ? blob.empty()
                           : meshopt_decodeIndexSequence(indices.data(), indices.size(), sizeof(std::uint32_t),
                                                         blob.data(), blob.size()) == 0;
}

/** Fixed-size records (meshlets, packed meshlet triangles) via the byte-delta codec. */
template <class T> [[nodiscard]] bool encode_records(const std::vector<T>& records, Blob& blob) {
    static_assert(sizeof(T) % 4U == 0U && sizeof(T) <= 256U);
    blob.clear();
    if (records.empty())
        return true;
    blob.resize(meshopt_encodeVertexBufferBound(records.size(), sizeof(T)));
    blob.resize(meshopt_encodeVertexBufferLevel(blob.data(), blob.size(), records.data(), records.size(), sizeof(T),
                                                2, 1));
    return !blob.empty();
}

template <class T> [[nodiscard]] bool decode_records(const Blob& blob, std::vector<T>& records) {
    return records.empty() ? blob.empty()
                           : meshopt_decodeVertexBuffer(records.data(), records.size(), sizeof(T), blob.data(),
                                                        blob.size()) == 0;
}

/** The five leading geometry streams of a v10 file. */
[[nodiscard]] bool read_v10_geometry(std::ifstream& file, Mesh& mesh) {
    Blob blob;
    return read_blob(file, blob) && decode_vertices(blob, mesh.vertices) && read_blob(file, blob) &&
           decode_triangles(blob, mesh.indices) && read_blob(file, blob) && decode_records(blob, mesh.meshlets) &&
           read_blob(file, blob) && decode_sequence(blob, mesh.meshletVertices) && read_blob(file, blob) &&
           decode_records(blob, mesh.meshletTriangles);
}

[[nodiscard]] bool read_v10_lod_indices(std::ifstream& file, Mesh& mesh) {
    Blob blob;
    return read_blob(file, blob) && decode_triangles(blob, mesh.lodIndices);
}

/**
 * The meshopt index codec may rotate the corners of a triangle (a, b, c) ->
 * (b, c, a); winding is preserved, but the decoded index streams no longer
 * list corners in the order of Mesh::meshletTriangles. Meshlets must mirror
 * the index heap exactly (indexed meshlet draws address it through the
 * meshlet's first index), so rotate each packed meshlet triangle to match.
 * @p sections are the render sections of the stored mesh.
 */
[[nodiscard]] bool align_meshlet_corners(Mesh& mesh, const std::vector<Mesh::RenderSection>& sections) {
    const auto alignRange = [&](const std::vector<std::uint32_t>& indices, const std::uint32_t firstMeshlet,
                                const std::uint32_t meshletCount, const std::uint32_t firstIndex,
                                const std::uint32_t indexCount) {
        if (firstMeshlet > mesh.meshlets.size() || meshletCount > mesh.meshlets.size() - firstMeshlet ||
            firstIndex > indices.size() || indexCount > indices.size() - firstIndex)
            return false;
        std::size_t cursor = firstIndex;
        const std::size_t end = static_cast<std::size_t>(firstIndex) + indexCount;
        for (std::uint32_t m = firstMeshlet; m < firstMeshlet + meshletCount; ++m) {
            const Meshlet& meshlet = mesh.meshlets[m];
            if (meshlet.triangleOffset > mesh.meshletTriangles.size() ||
                meshlet.triangleCount > mesh.meshletTriangles.size() - meshlet.triangleOffset ||
                meshlet.vertexOffset > mesh.meshletVertices.size() ||
                meshlet.vertexCount > mesh.meshletVertices.size() - meshlet.vertexOffset)
                return false;
            for (std::uint32_t triangle = 0; triangle < meshlet.triangleCount; ++triangle) {
                if (end - cursor < 3U)
                    return false;
                std::uint32_t& packed = mesh.meshletTriangles[meshlet.triangleOffset + triangle];
                std::array<std::uint32_t, 3> local{packed & 0xffU, (packed >> 8U) & 0xffU, (packed >> 16U) & 0xffU};
                std::array<std::uint32_t, 3> global{};
                for (std::size_t corner = 0; corner < 3U; ++corner) {
                    if (local[corner] >= meshlet.vertexCount)
                        return false;
                    global[corner] = mesh.meshletVertices[meshlet.vertexOffset + local[corner]];
                }
                std::size_t rotation = 3U;
                for (std::size_t candidate = 0; candidate < 3U && rotation == 3U; ++candidate)
                    if (global[candidate] == indices[cursor] && global[(candidate + 1U) % 3U] == indices[cursor + 1U] &&
                        global[(candidate + 2U) % 3U] == indices[cursor + 2U])
                        rotation = candidate;
                if (rotation == 3U)
                    return false;
                if (rotation != 0U)
                    packed = local[rotation] | (local[(rotation + 1U) % 3U] << 8U) |
                             (local[(rotation + 2U) % 3U] << 16U);
                cursor += 3U;
            }
        }
        return true;
    };
    const std::uint32_t baseMeshlets = lod0_meshlet_count(mesh);
    std::uint32_t next = 0;
    bool sectionsCover = !sections.empty();
    for (const Mesh::RenderSection& section : sections) {
        sectionsCover = sectionsCover && section.firstMeshlet == next && section.meshletCount <= baseMeshlets - next;
        if (!sectionsCover)
            break;
        next += section.meshletCount;
    }
    if (sectionsCover && next == baseMeshlets) {
        for (const Mesh::RenderSection& section : sections)
            if (!alignRange(mesh.indices, section.firstMeshlet, section.meshletCount, section.firstIndex,
                            section.indexCount))
                return false;
    } else if (!alignRange(mesh.indices, 0U, baseMeshlets, 0U, static_cast<std::uint32_t>(mesh.indices.size()))) {
        return false;
    }
    for (const MeshletClusterNode& node : mesh.meshletClusters)
        if (is_meshlet_lod_node(node) &&
            !alignRange(mesh.lodIndices, node.firstMeshlet, node.meshletCount, node.reserved[1], node.reserved[2]))
            return false;
    return true;
}

/**
 * Reorders vertices by first use (base then LOD triangles) so the vertex
 * codec sees neighbouring data and the GPU fetches it with locality.
 * Unreferenced vertices are dropped.
 */
void optimize_vertex_order(Mesh& mesh) {
    if (mesh.vertices.empty() || mesh.indices.empty())
        return;
    std::vector<std::uint32_t> all;
    all.reserve(mesh.indices.size() + mesh.lodIndices.size());
    all.insert(all.end(), mesh.indices.begin(), mesh.indices.end());
    all.insert(all.end(), mesh.lodIndices.begin(), mesh.lodIndices.end());
    std::vector<std::uint32_t> remap(mesh.vertices.size());
    const std::size_t unique =
        meshopt_optimizeVertexFetchRemap(remap.data(), all.data(), all.size(), mesh.vertices.size());
    std::vector<std::uint32_t>{}.swap(all);
    std::vector<Vertex> reordered(unique);
    for (std::size_t vertex = 0; vertex < mesh.vertices.size(); ++vertex)
        if (remap[vertex] != ~0U)
            reordered[remap[vertex]] = mesh.vertices[vertex];
    mesh.vertices = std::move(reordered);
    for (std::uint32_t& index : mesh.indices)
        index = remap[index];
    for (std::uint32_t& index : mesh.lodIndices)
        index = remap[index];
    for (std::uint32_t& index : mesh.meshletVertices)
        index = remap[index];
    mesh.markGeometryChanged();
}

/** Writes an already cooked mesh as the current container, atomically. */
[[nodiscard]] bool write_gmesh_file(const std::filesystem::path& path, const Mesh& cooked) {
    if (cooked.vertices.size() > maxElements || cooked.indices.size() > maxElements ||
        cooked.meshlets.size() > maxElements || cooked.meshletVertices.size() > maxElements ||
        cooked.meshletTriangles.size() > maxElements || cooked.materials.size() > maxElements ||
        cooked.images.size() > maxElements || cooked.renderSections.size() > maxElements ||
        cooked.meshletClusters.size() > maxElements || cooked.lodIndices.size() > maxElements)
        return false;
    auto temporary = path;
    temporary += ".tmp";
    {
        std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
        const Header header{magic,
                            version,
                            static_cast<std::uint32_t>(cooked.vertices.size()),
                            static_cast<std::uint32_t>(cooked.indices.size()),
                            static_cast<std::uint32_t>(cooked.meshlets.size()),
                            static_cast<std::uint32_t>(cooked.meshletVertices.size()),
                            static_cast<std::uint32_t>(cooked.meshletTriangles.size()),
                            static_cast<std::uint32_t>(cooked.materials.size()),
                            static_cast<std::uint32_t>(cooked.images.size()),
                            static_cast<std::uint32_t>(cooked.renderSections.size()),
                            static_cast<std::uint32_t>(cooked.meshletClusters.size()),
                            cooked.meshletClusterRoot,
                            cooked.localBounds};
        const HeaderLodV9 lodHeader{static_cast<std::uint32_t>(cooked.lodIndices.size()), 0U};
        const std::size_t vertexCount = cooked.vertices.size();
        Blob blob;
        bool ok = file && write(file, header) && write(file, lodHeader);
        ok = ok && encode_vertices(cooked.vertices, blob) && write_blob(file, blob);
        ok = ok && encode_triangles(cooked.indices, vertexCount, blob) && write_blob(file, blob);
        ok = ok && encode_records(cooked.meshlets, blob) && write_blob(file, blob);
        ok = ok && encode_sequence(cooked.meshletVertices, vertexCount, blob) && write_blob(file, blob);
        ok = ok && encode_records(cooked.meshletTriangles, blob) && write_blob(file, blob);
        ok = ok && write_materials(file, cooked.materials) && write_vector(file, cooked.renderSections) &&
             write_vector(file, cooked.meshletClusters);
        ok = ok && encode_triangles(cooked.lodIndices, vertexCount, blob) && write_blob(file, blob);
        for (const auto& image : cooked.images) {
            if (!ok)
                break;
            const auto pathText = image.cookedPath.generic_string();
            const auto length = static_cast<std::uint32_t>(pathText.size());
            ok = write(file, length);
            file.write(pathText.data(), length);
            ok = ok && static_cast<bool>(file);
        }
        file.close();
        if (!ok || !file) {
            std::error_code ignored;
            std::filesystem::remove(temporary, ignored);
            return false;
        }
    }
    std::error_code error;
    std::filesystem::rename(temporary, path, error);
    return !error;
}

std::filesystem::path texture_path(const std::filesystem::path& mesh, const std::size_t index) {
    return mesh.parent_path() / (mesh.stem().string() + ".image" + std::to_string(index) + ".gtex");
}

[[nodiscard]] TextureFormat image_format(const Mesh& mesh, const std::size_t imageIndex) {
    const auto index = static_cast<std::int32_t>(imageIndex);
    bool color = false, normal = false, scalar = false, other = false;
    for (const PBRMaterial& material : mesh.materials) {
        // The glass dirt map is a grime colour map (its red channel is the
        // coverage), so it keeps sRGB like the base colour.
        color |= material.baseColorTexture == index || material.emissiveTexture == index ||
                 material.specularColorTexture == index || material.dirtTexture == index;
        normal |= material.normalTexture == index;
        scalar |=
            material.aoTexture == index || material.opacityTexture == index || material.displacementTexture == index ||
            material.fuzzTexture == index;
        other |= material.metallicRoughnessTexture == index || material.translucencyTexture == index ||
                 material.specularTexture == index || material.transmissionTexture == index ||
                 material.thicknessTexture == index;
    }
    if (color)
        return TextureFormat::BC7_SRGB;
    if (other)
        return TextureFormat::BC7_UNORM;
    if (normal)
        return TextureFormat::BC5_UNORM;
    if (scalar)
        return TextureFormat::BC4_UNORM;
    return mesh.images[imageIndex].sourcePath.empty() ? TextureFormat::BC7_UNORM
                                                      : default_texture_format(mesh.images[imageIndex].sourcePath);
}

[[nodiscard]] std::string_view format_suffix(TextureFormat format);

[[nodiscard]] CutoutMipSettings cutout_mip_settings(const Mesh& mesh, const std::size_t imageIndex) {
    const auto index = static_cast<std::int32_t>(imageIndex);
    CutoutMipSettings settings;
    for (const PBRMaterial& material : mesh.materials) {
        if (material.alphaMode == AlphaMode::Opaque)
            continue;
        const float cutoff = material.alphaMode == AlphaMode::Mask ? material.alphaCutoff : 0.3F;
        if (material.baseColorTexture == index) {
            settings.channel = CutoutChannel::Alpha;
            settings.cutoff = std::max(settings.cutoff, cutoff);
        } else if (material.opacityTexture == index && settings.channel != CutoutChannel::Alpha) {
            settings.channel = CutoutChannel::Red;
            settings.cutoff = std::max(settings.cutoff, cutoff);
        }
    }
    return settings;
}

[[nodiscard]] std::filesystem::path cooked_source_texture_path(const Mesh& mesh, const std::size_t imageIndex,
                                                               const TextureFormat format) {
    auto path = mesh.images[imageIndex].sourcePath;
    const auto cutout = cutout_mip_settings(mesh, imageIndex);
    if (cutout.channel != CutoutChannel::None) {
        path.replace_extension(".cutout" + std::to_string(static_cast<unsigned>(cutout.channel)) + "." +
                               std::to_string(std::bit_cast<std::uint32_t>(cutout.cutoff)) +
                               std::string{format_suffix(format)});
    } else {
        path.replace_extension(format == default_texture_format(path) ? std::string_view{".gtex"}
                                                                      : format_suffix(format));
    }
    return path;
}

void separate_normal_images(Mesh& mesh) {
    const auto originalCount = mesh.images.size();
    for (std::size_t imageIndex = 0; imageIndex < originalCount; ++imageIndex) {
        const auto index = static_cast<std::int32_t>(imageIndex);
        bool usedAsNormal = false;
        bool usedElsewhere = false;
        for (const PBRMaterial& material : mesh.materials) {
            usedAsNormal |= material.normalTexture == index;
            usedElsewhere |= material.baseColorTexture == index || material.emissiveTexture == index ||
                             material.specularColorTexture == index || material.metallicRoughnessTexture == index ||
                             material.aoTexture == index || material.opacityTexture == index ||
                             material.displacementTexture == index || material.translucencyTexture == index ||
                             material.specularTexture == index || material.transmissionTexture == index ||
                             material.thicknessTexture == index || material.dirtTexture == index ||
                             material.fuzzTexture == index;
        }
        if (!usedAsNormal || !usedElsewhere)
            continue;
        const auto normalIndex = static_cast<std::int32_t>(mesh.images.size());
        mesh.images.push_back(mesh.images[imageIndex]);
        for (PBRMaterial& material : mesh.materials)
            if (material.normalTexture == index)
                material.normalTexture = normalIndex;
    }
}

[[nodiscard]] std::string_view format_suffix(const TextureFormat format) {
    switch (format) {
    case TextureFormat::BC4_UNORM:
        return ".bc4.gtex";
    case TextureFormat::BC5_UNORM:
        return ".bc5.gtex";
    case TextureFormat::BC7_SRGB:
        return ".bc7-srgb.gtex";
    default:
        return ".bc7-linear.gtex";
    }
}

[[nodiscard]] bool current_references_exist(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    Header header{};
    HeaderLodV9 lodHeader{};
    if (!file || !read(file, header) || header.magic != magic || header.version != version ||
        !read(file, lodHeader) || lodHeader.lodIndices > maxElements || header.vertices > maxElements || header.indices > maxElements || header.meshlets > maxElements ||
        header.meshletVertices > maxElements || header.meshletTriangles > maxElements ||
        header.materials > maxElements || header.images > maxElements || header.renderSections > maxElements ||
        header.meshletClusters > maxElements)
        return false;
    for (int stream = 0; stream < 5; ++stream)
        if (!skip_blob(file))
            return false;
    const std::uint64_t bytes = static_cast<std::uint64_t>(header.materials) * sizeof(PBRMaterial) +
                                static_cast<std::uint64_t>(header.renderSections) * sizeof(Mesh::RenderSection) +
                                static_cast<std::uint64_t>(header.meshletClusters) * sizeof(MeshletClusterNode);
    file.seekg(static_cast<std::streamoff>(bytes), std::ios::cur);
    if (!file || !skip_blob(file))
        return false;
    for (std::uint32_t i = 0; i < header.images; ++i) {
        std::uint32_t length{};
        if (!read(file, length) || length == 0 || length > 32'768)
            return false;
        std::string name(length, '\0');
        file.read(name.data(), length);
        if (!file || !load_gtex(path.parent_path() / name))
            return false;
    }
    return true;
}

[[nodiscard]] bool valid_meshlets(const Mesh& mesh) {
    for (const Meshlet& meshlet : mesh.meshlets) {
        if (meshlet.vertexCount == 0 || meshlet.vertexCount > MeshletBuildOptions::MaxVertices ||
            meshlet.triangleCount == 0 || meshlet.triangleCount > MeshletBuildOptions::MaxTriangles ||
            meshlet.vertexOffset > mesh.meshletVertices.size() ||
            meshlet.vertexCount > mesh.meshletVertices.size() - meshlet.vertexOffset ||
            meshlet.triangleOffset > mesh.meshletTriangles.size() ||
            meshlet.triangleCount > mesh.meshletTriangles.size() - meshlet.triangleOffset)
            return false;
        for (std::uint32_t index = 0; index < meshlet.vertexCount; ++index)
            if (mesh.meshletVertices[meshlet.vertexOffset + index] >= mesh.vertices.size())
                return false;
        for (std::uint32_t index = 0; index < meshlet.triangleCount; ++index) {
            const std::uint32_t triangle = mesh.meshletTriangles[meshlet.triangleOffset + index];
            if ((triangle & 0xffU) >= meshlet.vertexCount || ((triangle >> 8U) & 0xffU) >= meshlet.vertexCount ||
                ((triangle >> 16U) & 0xffU) >= meshlet.vertexCount || (triangle >> 24U) != 0U)
                return false;
        }
    }
    return !mesh.indices.empty() ? !mesh.meshlets.empty() : mesh.meshlets.empty();
}

[[nodiscard]] bool valid_render_sections(const Mesh& mesh) {
    for (const Mesh::RenderSection& section : mesh.renderSections) {
        if (section.indexCount == 0 || section.indexCount % 3U != 0U || section.firstIndex > mesh.indices.size() ||
            section.indexCount > mesh.indices.size() - section.firstIndex ||
            section.firstMeshlet > mesh.meshlets.size() ||
            section.meshletCount > mesh.meshlets.size() - section.firstMeshlet ||
            (!mesh.materials.empty() && section.materialIndex >= mesh.materials.size()) ||
            section.meshletClusterRoot >= mesh.meshletClusters.size())
            return false;
    }
    return true;
}

[[nodiscard]] bool valid_cluster_hierarchy(const Mesh& mesh) {
    if (mesh.meshletClusters.empty())
        return false;
    for (const MeshletClusterNode& node : mesh.meshletClusters) {
        if (node.radius < 0.0F || node.geometricError < 0.0F ||
            (node.childCount == 0U && (node.meshletCount == 0U || node.firstMeshlet > mesh.meshlets.size() ||
                                       node.meshletCount > mesh.meshlets.size() - node.firstMeshlet)) ||
            (node.childCount != 0U && (node.firstChild > mesh.meshletClusters.size() ||
                                       node.childCount > mesh.meshletClusters.size() - node.firstChild)))
            return false;
    }
    return mesh.renderSections.empty() ? mesh.meshletClusterRoot < mesh.meshletClusters.size() : true;
}
[[nodiscard]] bool upgrade_gmesh_container(const std::filesystem::path& path);
} // namespace

bool current_gmesh_version(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    FilePrefix prefix{};
    return file && read(file, prefix) && prefix.magic == magic && prefix.version == version;
}

std::optional<std::uint64_t> gltf_cook_key(const std::filesystem::path& source) {
    const auto dependencies = gltf_source_hash(source);
    if (!dependencies)
        return std::nullopt;
    CookCache::Hash64 hash;
    hash.add("gmesh-cook-v1");
    hash.add(source.lexically_normal().generic_string());
    hash.add(*dependencies);
    hash.add(CookCache::texture_settings_key());
    hash.add(contentVersion);
    return hash.value;
}

bool current_gltf_mesh(const std::filesystem::path& source, const std::filesystem::path& cooked) {
    const auto key = gltf_cook_key(source);
    // A current cook in an older container is re-encoded in place.
    return key && CookCache::artifact_has_key(cooked, *key) && upgrade_gmesh_container(cooked);
}

std::optional<std::uint64_t> fbx_cook_key(const std::filesystem::path& source) {
    const auto dependencies = fbx_source_hash(source);
    if (!dependencies)
        return std::nullopt;
    CookCache::Hash64 hash;
    hash.add("fbx-gmesh-cook");
    hash.add(FbxImporterVersion);
    hash.add(source.lexically_normal().generic_string());
    hash.add(*dependencies);
    hash.add(CookCache::texture_settings_key());
    hash.add(contentVersion);
    return hash.value;
}

bool current_fbx_mesh(const std::filesystem::path& source, const std::filesystem::path& cooked) {
    const auto key = fbx_cook_key(source);
    // A current cook in an older container is re-encoded in place.
    return key && CookCache::artifact_has_key(cooked, *key) && upgrade_gmesh_container(cooked);
}

bool save_gmesh(const std::filesystem::path& path, const Mesh& mesh, GltfPhaseTimings* const timings) {
    const auto meshletStarted = std::chrono::steady_clock::now();
    Mesh cooked = mesh;
    cooked.recalculateLocalBounds();
    subdivide_render_sections(cooked);
    if (!build_meshlets(cooked))
        return false;
    // Automatic LODs: every section gets a crack-free chain of simplified
    // levels that the GPU meshlet culler selects per instance.
    cooked.lodIndices.clear();
    if (!build_mesh_lods(cooked))
        return false;
    if (timings != nullptr)
        timings->meshletBuildMilliseconds +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - meshletStarted).count();
    optimize_vertex_order(cooked);
    const auto writeStarted = std::chrono::steady_clock::now();
    if (!write_gmesh_file(path, cooked))
        return false;
    if (timings != nullptr)
        timings->meshWriteMilliseconds +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - writeStarted).count();
    return true;
}

namespace {
/** Decodes a complete mesh of any supported container version. */
[[nodiscard]] bool load_gmesh_into(const std::filesystem::path& path, Mesh& mesh) {
    std::ifstream file(path, std::ios::binary);
    FilePrefix prefix{};
    if (!file || !read(file, prefix) || prefix.magic != magic || (prefix.version < 1 || prefix.version > version))
        return {};
    file.seekg(0);
    if (prefix.version >= 5) {
        Header header{};
        if (!read(file, header) || header.vertices > maxElements || header.indices > maxElements ||
            header.meshlets > maxElements || header.meshletVertices > maxElements ||
            header.meshletTriangles > maxElements || header.materials > maxElements || header.images > maxElements ||
            header.renderSections > maxElements || header.meshletClusters > maxElements)
            return {};
        HeaderLodV9 lodHeader{};
        if (prefix.version >= 9 && (!read(file, lodHeader) || lodHeader.lodIndices > maxElements))
            return {};
        mesh.vertices.resize(header.vertices);
        mesh.indices.resize(header.indices);
        mesh.meshlets.resize(header.meshlets);
        mesh.meshletVertices.resize(header.meshletVertices);
        mesh.meshletTriangles.resize(header.meshletTriangles);
        mesh.materials.resize(header.materials);
        mesh.images.resize(header.images);
        mesh.renderSections.resize(header.renderSections);
        mesh.meshletClusters.resize(header.meshletClusters);
        mesh.lodIndices.resize(lodHeader.lodIndices);
        mesh.meshletClusterRoot = header.meshletClusterRoot;
        mesh.localBounds = header.localBounds;
        const bool compressed = prefix.version >= 10;
        const bool geometry = compressed ? read_v10_geometry(file, mesh)
                                         : read_vector(file, mesh.vertices) && read_vector(file, mesh.indices) &&
                                               read_vector(file, mesh.meshlets) &&
                                               read_vector(file, mesh.meshletVertices) &&
                                               read_vector(file, mesh.meshletTriangles);
        if (!geometry || !read_materials(file, mesh.materials, prefix.version) ||
            !read_vector(file, mesh.renderSections) || !read_vector(file, mesh.meshletClusters) ||
            !(compressed ? read_v10_lod_indices(file, mesh) : read_vector(file, mesh.lodIndices)) ||
            (compressed && !align_meshlet_corners(mesh, mesh.renderSections)))
            return {};
    } else if (prefix.version == 4) {
        struct HeaderV4 final {
            std::array<char, 8> magic;
            std::uint32_t version, vertices, indices, meshlets, meshletVertices, meshletTriangles, materials, images,
                renderSections, meshletClusters, meshletClusterRoot;
        } header{};
        if (!read(file, header) || header.vertices > maxElements || header.indices > maxElements ||
            header.meshlets > maxElements || header.meshletVertices > maxElements ||
            header.meshletTriangles > maxElements || header.materials > maxElements || header.images > maxElements ||
            header.renderSections > maxElements || header.meshletClusters > maxElements)
            return {};
        mesh.vertices.resize(header.vertices);
        mesh.indices.resize(header.indices);
        mesh.meshlets.resize(header.meshlets);
        mesh.meshletVertices.resize(header.meshletVertices);
        mesh.meshletTriangles.resize(header.meshletTriangles);
        mesh.materials.resize(header.materials);
        mesh.images.resize(header.images);
        mesh.renderSections.resize(header.renderSections);
        mesh.meshletClusters.resize(header.meshletClusters);
        mesh.meshletClusterRoot = header.meshletClusterRoot;
        if (!read_vector(file, mesh.vertices) || !read_vector(file, mesh.indices) ||
            !read_vector(file, mesh.meshlets) || !read_vector(file, mesh.meshletVertices) ||
            !read_vector(file, mesh.meshletTriangles) || !read_materials(file, mesh.materials, prefix.version) ||
            !read_vector(file, mesh.renderSections) || !read_vector(file, mesh.meshletClusters))
            return {};
    } else if (prefix.version == 3) {
        struct HeaderV3 final {
            std::array<char, 8> magic;
            std::uint32_t version, vertices, indices, meshlets, meshletVertices, meshletTriangles, materials, images,
                renderSections;
        } header{};
        if (!read(file, header) || header.vertices > maxElements || header.indices > maxElements ||
            header.meshlets > maxElements || header.meshletVertices > maxElements ||
            header.meshletTriangles > maxElements || header.materials > maxElements || header.images > maxElements ||
            header.renderSections > maxElements)
            return {};
        mesh.vertices.resize(header.vertices);
        mesh.indices.resize(header.indices);
        mesh.meshlets.resize(header.meshlets);
        mesh.meshletVertices.resize(header.meshletVertices);
        mesh.meshletTriangles.resize(header.meshletTriangles);
        mesh.materials.resize(header.materials);
        mesh.images.resize(header.images);
        std::vector<RenderSectionV3> sections(header.renderSections);
        if (!read_vector(file, mesh.vertices) || !read_vector(file, mesh.indices) ||
            !read_vector(file, mesh.meshlets) || !read_vector(file, mesh.meshletVertices) ||
            !read_vector(file, mesh.meshletTriangles) || !read_materials(file, mesh.materials, prefix.version) ||
            !read_vector(file, sections))
            return {};
        mesh.renderSections.reserve(sections.size());
        for (const RenderSectionV3& section : sections)
            mesh.renderSections.push_back({section.firstIndex, section.indexCount, section.firstMeshlet,
                                           section.meshletCount, section.materialIndex, section.localBounds});
        if (!build_meshlet_cluster_hierarchy(mesh))
            return {};
    } else if (prefix.version == 2) {
        struct HeaderV2 final {
            std::array<char, 8> magic;
            std::uint32_t version, vertices, indices, meshlets, meshletVertices, meshletTriangles, materials, images;
        } header{};
        if (!read(file, header) || header.vertices > maxElements || header.indices > maxElements ||
            header.meshlets > maxElements || header.meshletVertices > maxElements ||
            header.meshletTriangles > maxElements || header.materials > maxElements || header.images > maxElements)
            return {};
        mesh.vertices.resize(header.vertices);
        mesh.indices.resize(header.indices);
        mesh.meshlets.resize(header.meshlets);
        mesh.meshletVertices.resize(header.meshletVertices);
        mesh.meshletTriangles.resize(header.meshletTriangles);
        mesh.materials.resize(header.materials);
        mesh.images.resize(header.images);
        if (!read_vector(file, mesh.vertices) || !read_vector(file, mesh.indices) ||
            !read_vector(file, mesh.meshlets) || !read_vector(file, mesh.meshletVertices) ||
            !read_vector(file, mesh.meshletTriangles) || !read_materials(file, mesh.materials, prefix.version))
            return {};
    } else {
        HeaderV1 header{};
        if (!read(file, header) || header.vertices > maxElements || header.indices > maxElements ||
            header.materials > maxElements || header.images > maxElements)
            return {};
        mesh.vertices.resize(header.vertices);
        mesh.indices.resize(header.indices);
        mesh.materials.resize(header.materials);
        mesh.images.resize(header.images);
        if (!read_vector(file, mesh.vertices) || !read_vector(file, mesh.indices) ||
            !read_vector(file, mesh.materials) || !build_meshlets(mesh))
            return {};
    }
    for (auto& image : mesh.images) {
        std::uint32_t length{};
        if (!read(file, length) || length > 32'768)
            return {};
        std::string text(length, '\0');
        file.read(text.data(), length);
        if (!file)
            return {};
        image.cookedPath = text;
        auto gtex = load_gtex(path.parent_path() / image.cookedPath);
        if (!gtex)
            return {};
        image.width = gtex->width;
        image.height = gtex->height;
        image.gtex.emplace(std::move(*gtex));
    }
    if (mesh.empty() || !valid_meshlets(mesh))
        return {};
    mesh.recalculateLocalBounds();
    if (mesh.renderSections.empty()) {
        AABB bounds{.min = Vec3{std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
                                std::numeric_limits<float>::max()},
                    .max = Vec3{std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest(),
                                std::numeric_limits<float>::lowest()}};
        for (const Vertex& vertex : mesh.vertices) {
            bounds.min.setX(std::min(bounds.min.x(), vertex.position.x()));
            bounds.min.setY(std::min(bounds.min.y(), vertex.position.y()));
            bounds.min.setZ(std::min(bounds.min.z(), vertex.position.z()));
            bounds.max.setX(std::max(bounds.max.x(), vertex.position.x()));
            bounds.max.setY(std::max(bounds.max.y(), vertex.position.y()));
            bounds.max.setZ(std::max(bounds.max.z(), vertex.position.z()));
        }
        mesh.renderSections.push_back(
            {0, mesh.indexCount(), 0, static_cast<std::uint32_t>(mesh.meshlets.size()), 0, bounds});
    }
    if (mesh.meshletClusters.empty() && !build_meshlet_cluster_hierarchy(mesh))
        return {};
    if (!valid_render_sections(mesh) || !valid_cluster_hierarchy(mesh) || !valid_mesh_lods(mesh))
        return {};
    mesh.sourcePath = path;
    return true;
}

/**
 * Brings a file whose cooked geometry is current (cook key matches) to the
 * current container without re-importing its source. Returns false when the
 * file must be cooked again.
 */
[[nodiscard]] bool upgrade_gmesh_container(const std::filesystem::path& path) {
    FilePrefix prefix{};
    {
        std::ifstream file(path, std::ios::binary);
        if (!file || !read(file, prefix) || prefix.magic != magic)
            return false;
    }
    if (prefix.version == version)
        return current_references_exist(path);
    if (prefix.version != contentVersion)
        return false;
    Mesh mesh;
    if (!load_gmesh_into(path, mesh))
        return false;
    optimize_vertex_order(mesh);
    return write_gmesh_file(path, mesh) && current_references_exist(path);
}
} // namespace

std::shared_ptr<const Mesh> load_gmesh(const std::filesystem::path& path) {
    Mesh mesh;
    if (!load_gmesh_into(path, mesh))
        return {};
    return std::make_shared<const Mesh>(std::move(mesh));
}

std::shared_ptr<Mesh> load_gmesh_geometry(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    FilePrefix prefix{};
    if (!file || !read(file, prefix) || prefix.magic != magic)
        return {};
    // Older versions do not have the same independently skippable payload
    // layout. Keep them loadable while current cooked assets use streaming.
    if (prefix.version < 5 || prefix.version > version) {
        const auto complete = load_gmesh(path);
        return complete ? std::make_shared<Mesh>(*complete) : nullptr;
    }
    file.seekg(0);
    Header header{};
    if (!read(file, header) || header.vertices > maxElements || header.indices > maxElements ||
        header.meshlets > maxElements || header.meshletVertices > maxElements ||
        header.meshletTriangles > maxElements || header.materials > maxElements || header.images > maxElements ||
        header.renderSections > maxElements || header.meshletClusters > maxElements)
        return {};
    HeaderLodV9 lodHeader{};
    if (prefix.version >= 9 && (!read(file, lodHeader) || lodHeader.lodIndices > maxElements))
        return {};

    Mesh mesh;
    mesh.vertices.resize(header.vertices);
    mesh.indices.resize(header.indices);
    mesh.meshlets.resize(header.meshlets);
    mesh.meshletVertices.resize(header.meshletVertices);
    mesh.meshletTriangles.resize(header.meshletTriangles);
    mesh.meshletClusters.resize(header.meshletClusters);
    mesh.lodIndices.resize(lodHeader.lodIndices);
    mesh.meshletClusterRoot = header.meshletClusterRoot;
    mesh.localBounds = header.localBounds;
    const bool compressed = prefix.version >= 10;
    if (compressed ? !read_v10_geometry(file, mesh)
                   : (!read_vector(file, mesh.vertices) || !read_vector(file, mesh.indices) ||
                      !read_vector(file, mesh.meshlets) || !read_vector(file, mesh.meshletVertices) ||
                      !read_vector(file, mesh.meshletTriangles)))
        return {};

    const auto skipRecords = [&file](const std::uint32_t count, const std::size_t stride) {
        const auto bytes = static_cast<std::uint64_t>(count) * stride;
        if (bytes > static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max()))
            return false;
        file.seekg(static_cast<std::streamoff>(bytes), std::ios::cur);
        return static_cast<bool>(file);
    };
    // Sections are only needed to align meshlet corners; the renderer keeps
    // its own copy in the resource metadata.
    std::vector<Mesh::RenderSection> sections(header.renderSections);
    if (!skipRecords(header.materials, prefix.version >= 7 ? sizeof(PBRMaterial) : LegacyMaterialStride) ||
        !read_vector(file, sections) || !read_vector(file, mesh.meshletClusters) ||
        !(compressed ? read_v10_lod_indices(file, mesh) : read_vector(file, mesh.lodIndices)) ||
        (compressed && !align_meshlet_corners(mesh, sections)) || mesh.empty() || !valid_meshlets(mesh) ||
        !valid_cluster_hierarchy(mesh) || !valid_mesh_lods(mesh))
        return {};
    mesh.recalculateLocalBounds();
    mesh.sourcePath = path;
    return std::make_shared<Mesh>(std::move(mesh));
}

namespace {
// Reports a model's images to the project cook progress and honours pause.
struct ModelTextureProgress {
    TextureCookProgress* progress{};
    explicit ModelTextureProgress(TextureCookSummary* summary, const std::size_t images)
        : progress(summary == nullptr ? nullptr : summary->progress) {
        if (progress != nullptr)
            progress->discovered.fetch_add(static_cast<std::uint32_t>(images), std::memory_order_release);
    }
    void begin(const std::filesystem::path& image) const {
        if (progress == nullptr)
            return;
        while (progress->paused.load(std::memory_order_acquire))
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        if (!image.empty())
            progress->setCurrent(image.filename().string());
    }
    void done() const {
        if (progress != nullptr)
            progress->completed.fetch_add(1, std::memory_order_release);
    }
};
} // namespace

bool cook_gltf_mesh(const std::filesystem::path& source, const std::filesystem::path& requestedCacheRoot,
                    TextureCookSummary* const summary) {
    const auto scanStarted = std::chrono::steady_clock::now();
    const auto meshKey = gltf_cook_key(source);
    if (summary != nullptr)
        summary->gltf.sourceScanMilliseconds +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - scanStarted).count();
    if (!meshKey)
        return false;
    auto output = source;
    output.replace_extension(".gmesh");
    if (CookCache::artifact_has_key(output, *meshKey) && upgrade_gmesh_container(output))
        return true;
    const auto cacheRoot = requestedCacheRoot.empty() ? CookCache::root_for_source(source) : requestedCacheRoot;
    GltfImportTimings importTimings;
    const auto imported = load_gltf_mesh_for_cooking(source, summary == nullptr ? nullptr : &importTimings);
    if (!imported)
        return false;
    if (summary != nullptr) {
        const auto asMilliseconds = [](const std::chrono::nanoseconds duration) {
            return std::chrono::duration<double, std::milli>(duration).count();
        };
        summary->gltf.parseMilliseconds += asMilliseconds(importTimings.parse);
        summary->gltfTextures.decodeMilliseconds += asMilliseconds(importTimings.imageDecode);
        summary->gltf.geometryImportMilliseconds += asMilliseconds(importTimings.geometryImport);
        summary->gltf.meshletBuildMilliseconds += asMilliseconds(importTimings.meshletBuild);
    }
    const auto copyStarted = std::chrono::steady_clock::now();
    Mesh mesh = *imported;
    separate_normal_images(mesh);
    if (summary != nullptr)
        summary->gltf.geometryImportMilliseconds +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - copyStarted).count();
    const ModelTextureProgress textureProgress{summary, mesh.images.size()};
    for (std::size_t i = 0; i < mesh.images.size(); ++i) {
        auto& image = mesh.images[i];
        if (image.sourcePath.empty())
            continue;
        textureProgress.begin(image.sourcePath);
        const auto format = image_format(mesh, i);
        auto texture = cooked_source_texture_path(mesh, i, format);
        if (cook_source_texture_cached(image.sourcePath, texture, format, cacheRoot,
                                       summary == nullptr ? nullptr : &summary->gltfTextures,
                                       cutout_mip_settings(mesh, i)) == TextureCookResult::Failed)
            return false;
        image.cookedPath = texture.lexically_relative(output.parent_path().empty() ? std::filesystem::path{"."}
                                                                                   : output.parent_path());
        if (image.cookedPath.empty())
            return false;
        textureProgress.done();
    }
    std::chrono::nanoseconds embeddedDecodeTime{};
    const bool hasEmbeddedImages =
        std::ranges::any_of(mesh.images, [](const Mesh::Image& image) { return image.sourcePath.empty(); });
    if (hasEmbeddedImages &&
        !visit_gltf_embedded_images_for_cooking(
            source,
            [&](const std::uint32_t sourceIndex, const std::span<const std::uint8_t> rgba, const std::uint32_t width,
                const std::uint32_t height) {
                for (std::size_t i = 0; i < mesh.images.size(); ++i) {
                    auto& image = mesh.images[i];
                    if (!image.sourcePath.empty() || image.sourceImageIndex != sourceIndex)
                        continue;
                    textureProgress.begin({});
                    const auto texture = texture_path(output, i);
                    if (cook_image_texture_cached(rgba, width, height, texture, image_format(mesh, i), cacheRoot,
                                                  summary == nullptr ? nullptr : &summary->gltfTextures,
                                                  cutout_mip_settings(mesh, i)) == TextureCookResult::Failed)
                        return false;
                    image.width = width;
                    image.height = height;
                    image.cookedPath = texture.filename();
                    textureProgress.done();
                }
                return true;
            },
            &embeddedDecodeTime))
        return false;
    if (summary != nullptr)
        summary->gltfTextures.decodeMilliseconds +=
            std::chrono::duration<double, std::milli>(embeddedDecodeTime).count();
    for (const auto& image : mesh.images)
        if (image.cookedPath.empty())
            return false;
    return save_gmesh(output, mesh, summary == nullptr ? nullptr : &summary->gltf) &&
           CookCache::write_artifact_key(output, *meshKey);
}

bool cook_fbx_mesh(const std::filesystem::path& source, const std::filesystem::path& requestedCacheRoot,
                   TextureCookSummary* const summary) {
    const auto key = fbx_cook_key(source);
    if (!key)
        return false;
    auto output = source;
    output.replace_extension(".gmesh");
    if (CookCache::artifact_has_key(output, *key) && upgrade_gmesh_container(output))
        return true;
    const auto imported = load_fbx_mesh(source, true);
    if (!imported)
        return false;
    Mesh mesh = *imported;
    separate_normal_images(mesh);
    const auto cacheRoot = requestedCacheRoot.empty() ? CookCache::root_for_source(source) : requestedCacheRoot;
    const ModelTextureProgress textureProgress{summary, mesh.images.size()};
    for (std::size_t i = 0; i < mesh.images.size(); ++i) {
        auto& image = mesh.images[i];
        if (!image.sourcePath.empty() || !image.rgbaPixels.empty())
            textureProgress.begin(image.sourcePath);
        if (image.sourcePath.empty() && !image.rgbaPixels.empty()) {
            const auto texture = texture_path(output, i);
            if (cook_image_texture_cached(image.rgbaPixels, image.width, image.height, texture, image_format(mesh, i),
                                          cacheRoot, summary == nullptr ? nullptr : &summary->gltfTextures,
                                          cutout_mip_settings(mesh, i)) == TextureCookResult::Failed)
                return false;
            image.cookedPath = texture.filename();
            textureProgress.done();
            continue;
        }
        if (image.sourcePath.empty())
            continue;
        const auto format = image_format(mesh, i);
        auto texture = cooked_source_texture_path(mesh, i, format);
        if (cook_source_texture_cached(image.sourcePath, texture, format, cacheRoot,
                                       summary == nullptr ? nullptr : &summary->gltfTextures,
                                       cutout_mip_settings(mesh, i)) == TextureCookResult::Failed)
            return false;
        image.cookedPath = texture.lexically_relative(output.parent_path().empty() ? std::filesystem::path{"."}
                                                                                   : output.parent_path());
        if (image.cookedPath.empty())
            return false;
        textureProgress.done();
    }
    const bool hasEmbedded = std::ranges::any_of(
        mesh.images, [](const Mesh::Image& image) { return image.sourcePath.empty() && image.rgbaPixels.empty(); });
    if (hasEmbedded &&
        !visit_fbx_embedded_images(source, [&](std::uint32_t sourceIndex, std::span<const std::uint8_t> rgba,
                                               std::uint32_t width, std::uint32_t height) {
            for (std::size_t i = 0; i < mesh.images.size(); ++i) {
                auto& image = mesh.images[i];
                if (!image.sourcePath.empty() || image.sourceImageIndex != sourceIndex)
                    continue;
                textureProgress.begin({});
                const auto texture = texture_path(output, i);
                if (cook_image_texture_cached(rgba, width, height, texture, image_format(mesh, i), cacheRoot,
                                              summary == nullptr ? nullptr : &summary->gltfTextures,
                                              cutout_mip_settings(mesh, i)) == TextureCookResult::Failed)
                    return false;
                image.cookedPath = texture.filename();
                textureProgress.done();
            }
            return true;
        }))
        return false;
    for (const auto& image : mesh.images)
        if (image.cookedPath.empty())
            return false;
    return save_gmesh(output, mesh, summary == nullptr ? nullptr : &summary->gltf) &&
           CookCache::write_artifact_key(output, *key);
}

} // namespace Engine::Assets
