#pragma once

#include "Engine/Assets/AssetTypes.h"
#include "Engine/Math/AABB.h"
#include "Engine/Renderer/Geometry/Meshlet.h"
#include "Engine/Renderer/Geometry/Vertex.h"
#include "Engine/Renderer/Materials/PBRMaterial.h"

#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

/**
 * @file Mesh.h
 * @brief Defines decoded mesh source data used before GPU upload.
 */

namespace Engine {
/**
 * @brief Stores decoded vertex data, indices, materials, and embedded image data.
 *
 * GPU buffers and textures created from this data are managed by the renderer.
 * Keeping source arrays is intentional only while an asset needs CPU access
 * (editing, collision cooking, or a renderer resource rebuild).  Once a
 * mesh has a persistent GPU resource and any requested collider is cooked,
 * releaseSourceData() frees the decoded payload.
 */
class Mesh final {
  public:
    /**
     * An independently drawable contiguous range in the index stream.
     *
     * Procedural systems use this to retain their logical work units after
     * geometry has been packed into the shared renderer heap.  Ordinary
     * imported meshes leave the list empty and retain their single-draw
     * behaviour.
     */
    struct DrawRange final {
        std::uint32_t firstIndex{};
        std::uint32_t indexCount{};
        /// Local-space bounds of only this range, not the whole mesh.
        AABB localBounds{};
    };

    /** A normal imported submesh, independently culled and materialized. */
    struct RenderSection final {
        std::uint32_t firstIndex{};
        std::uint32_t indexCount{};
        std::uint32_t firstMeshlet{};
        std::uint32_t meshletCount{};
        std::uint32_t materialIndex{};
        AABB localBounds{};
        /// Root in meshletClusters for this independently drawable range.
        std::uint32_t meshletClusterRoot{};
    };

    /**
     * @brief Stores one image associated with the mesh.
     *
     * Pixels are stored in row-major order as four 8-bit channels per pixel.
     */
    struct Image final {
        /** @brief Image width in pixels. */
        uint32_t width{};

        /** @brief Image height in pixels. */
        uint32_t height{};

        /** @brief Raw RGBA8 pixel data. */
        std::vector<std::uint8_t> rgbaPixels;

        /** GPU-ready data loaded from a cooked .gtex sidecar. */
        std::optional<Assets::CookedTexture> cooked;

        /** Header-only reference to a cooked texture; its payload is streamed at upload time. */
        std::optional<Assets::GtexTexture> gtex;

        /** Path stored by .gmesh, relative to that mesh file. */
        std::filesystem::path cookedPath;

        /** External source image, when this glTF image comes from a file. */
        std::filesystem::path sourcePath;

        /** glTF image index used to decode embedded images only when cooking. */
        std::uint32_t sourceImageIndex{~std::uint32_t{0}};
    };

    /** @brief Vertex array referenced by the mesh indices. */
    std::vector<Vertex> vertices;

    /** Bounds of all vertices in mesh local space, persisted in cooked meshes. */
    AABB localBounds{};

    /** @brief Index array used for indexed rendering. */
    std::vector<uint32_t> indices;

    /** Optional logical sub-draws, expressed in @ref indices coordinates. */
    std::vector<DrawRange> drawRanges;

    /** Imported asset sections. Unlike drawRanges, these are ordinary geometry. */
    std::vector<RenderSection> renderSections;

    /** Fine-grained geometry used by the GPU-driven mesh-shader path. */
    std::vector<Meshlet> meshlets;
    /** Global vertex indices addressed by each Meshlet::vertexOffset range. */
    std::vector<std::uint32_t> meshletVertices;
    /** Packed uint8x3 local triangle indices addressed by Meshlet::triangleOffset. */
    std::vector<std::uint32_t> meshletTriangles;
    /**
     * Index stream of the automatically generated coarser LOD levels
     * (build_mesh_lods). It references the same vertices as @ref indices and
     * is uploaded right after them in the index heap. Draw, collision and
     * ray-tracing paths that use @ref indices never see these triangles.
     */
    std::vector<std::uint32_t> lodIndices;
    /** Baked hierarchy used for coarse meshlet culling and runtime LOD. */
    std::vector<MeshletClusterNode> meshletClusters;
    /** Root for meshes without renderSections. */
    std::uint32_t meshletClusterRoot{};

    /**
     * @brief Monotonically increasing version of the mesh's collision geometry.
     *
     * Call markGeometryChanged() after changing vertices or indices in place.
     * Systems which cache derived geometry (for example PhysX cooked meshes)
     * use this value to avoid reusing stale data.
     */
    std::uint64_t geometryRevision{};

    /** Runtime convex decomposition for concave procedural rigid bodies.
     * Parts share the mesh coordinate system; rendering uses the outer mesh.
     */
    std::vector<std::shared_ptr<const Mesh>> convexCollisionParts;

    /** Optional PhysX-cooked convex hull of the vertices at scale 1
     * (PhysicsSystem::cookConvexHull), prepared off the main thread. The
     * physics system loads it instead of cooking; stale once the vertices change.
     */
    std::shared_ptr<const std::vector<std::uint8_t>> cookedConvex;

    /** Optional PhysX-cooked triangle mesh of the vertices and indices at scale 1
     * (PhysicsSystem::cookTriangleMesh), prepared off the main thread so a static
     * mesh collider only loads it. Stale once the geometry changes.
     */
    std::shared_ptr<const std::vector<std::uint8_t>> cookedTriangles;

    /** @brief Physically based materials used by the mesh. */
    std::vector<PBRMaterial> materials;

    /** @brief Images embedded in or associated with the mesh. */
    std::vector<Image> images;

    /**
     * @brief Source asset used to create this mesh, when one exists.
     *
     * Scene persistence stores this reference instead of expanding imported
     * geometry and decoded textures into the text scene format.
     */
    std::filesystem::path sourcePath;

    /**
     * @brief Checks whether the mesh lacks either vertices or indices.
     * @return true if the mesh cannot produce indexed geometry; otherwise false.
     */
    [[nodiscard]] bool empty() const noexcept {
        return vertices.empty() || indices.empty();
    }

    /**
     * @brief Returns the number of vertices.
     * @return Vertex count converted to uint32_t.
     */
    [[nodiscard]] uint32_t vertexCount() const noexcept {
        return static_cast<uint32_t>(vertices.size());
    }

    /**
     * @brief Returns the number of indices.
     * @return Index count converted to uint32_t.
     */
    [[nodiscard]] uint32_t indexCount() const noexcept {
        return static_cast<uint32_t>(indices.size());
    }

    /** Computes bounds directly from the current vertex positions. */
    [[nodiscard]] AABB calculatedLocalBounds() const noexcept {
        if (vertices.empty()) {
            return {};
        }
        glm::vec3 minimum{std::numeric_limits<float>::max()};
        glm::vec3 maximum{std::numeric_limits<float>::lowest()};
        for (const Vertex& vertex : vertices) {
            minimum = glm::min(minimum, vertex.position.native());
            maximum = glm::max(maximum, vertex.position.native());
        }
        return {Vec3{minimum}, Vec3{maximum}};
    }

    /** Rebuilds the cached local-space bounds after vertex positions change. */
    void recalculateLocalBounds() noexcept {
        localBounds = calculatedLocalBounds();
    }

    /** @brief Marks CPU-side vertex or index geometry as having changed. */
    void markGeometryChanged() noexcept {
        ++geometryRevision;
    }

    /**
     * @brief Releases decoded CPU geometry and image payloads.
     *
     * This is a terminal operation for the current decoded representation:
     * callers must retain or be able to reload source data before calling
     * it.  In particular, it must run only after GPU upload and PhysX
     * cooking have completed.  Materials are retained because they are
     * small authored data and can still be used to create material tables.
     */
    void releaseSourceData() noexcept {
        std::vector<Vertex>{}.swap(vertices);
        std::vector<uint32_t>{}.swap(indices);
        std::vector<uint32_t>{}.swap(lodIndices);
        for (Image& image : images) {
            std::vector<std::uint8_t>{}.swap(image.rgbaPixels);
            image.cooked.reset();
            image.gtex.reset();
        }
        std::vector<Image>{}.swap(images);
    }

    /** @brief Whether decoded CPU geometry is still available. */
    [[nodiscard]] bool hasSourceGeometry() const noexcept {
        return !vertices.empty() && !indices.empty();
    }
};

/**
 * Explicit name for decoded, CPU-resident asset data.  Mesh is retained as
 * the compatibility spelling while call sites are migrated to source/GPU
 * resource ownership.
 */
using MeshSourceData = Mesh;
} // namespace Engine
