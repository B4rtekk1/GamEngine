#include "FbxLoader.h"

#include "CookCache.h"
#include "DdsImage.h"
#include "MegascansMetadata.h"
#include "Engine/Renderer/Geometry/Mesh.h"
#include "Engine/Renderer/Geometry/Meshlet.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <fstream>
#include <glm/glm.hpp>
#include <iostream>
#include <limits>
#include <memory>
#include <ranges>
#include <stb_image.h>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <ufbx.h>
#include <unordered_map>
#include <vector>

namespace Engine::Assets {
namespace {
using Scene = std::unique_ptr<ufbx_scene, decltype(&ufbx_free_scene)>;

std::string utf8_path(const std::filesystem::path& path) {
    const auto value = path.u8string();
    return {reinterpret_cast<const char*>(value.data()), value.size()};
}

Scene open_scene(const std::filesystem::path& path) {
    ufbx_load_opts opts{};
    opts.target_axes = ufbx_axes_right_handed_y_up;
    opts.target_unit_meters = 1.0;
    opts.generate_missing_normals = true;
    opts.retain_vertex_attrib_w = true;
    const auto name = utf8_path(path);
    return Scene{ufbx_load_file(name.c_str(), &opts, nullptr), &ufbx_free_scene};
}

std::filesystem::path texture_path(const std::filesystem::path& model, const ufbx_texture_file& file);

// True when the FBX names at least one texture that exists (or embeds its data).
// UEFN and other exports can name textures that are not on disk; those fall back
// to the Megascans sidecar maps beside the model.
bool has_resolvable_texture_files(const ufbx_scene& scene, const std::filesystem::path& model) {
    for (std::size_t i = 0; i < scene.texture_files.count; ++i) {
        const auto& file = scene.texture_files.data[i];
        if (file.content.size || !texture_path(model, file).empty())
            return true;
    }
    return false;
}

std::filesystem::path texture_path(const std::filesystem::path& model, const ufbx_texture_file& file) {
    const auto from_string = [](ufbx_string str) -> std::filesystem::path {
        if (!str.data || !str.length)
            return {};
        std::string value{str.data, str.length};
        std::replace(value.begin(), value.end(), '\\', '/');
        return std::filesystem::path{std::u8string{value.begin(), value.end()}};
    };
    const auto relative = from_string(file.relative_filename);
    if (!relative.empty()) {
        const auto candidate = (model.parent_path() / relative).lexically_normal();
        if (std::filesystem::is_regular_file(candidate))
            return candidate;
    }
    const auto resolved = from_string(file.filename);
    if (!resolved.empty() && std::filesystem::is_regular_file(resolved))
        return resolved;
    const auto leaf = !relative.empty() ? relative.filename() : resolved.filename();
    if (!leaf.empty()) {
        const auto candidate = model.parent_path() / leaf;
        if (std::filesystem::is_regular_file(candidate))
            return candidate;
    }
    return {};
}

bool decode_image(std::span<const std::uint8_t> encoded, Mesh::Image& image) {
    if (encoded.empty() || encoded.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        return false;
    int width{}, height{}, channels{};
    auto* pixels = stbi_load_from_memory(encoded.data(), static_cast<int>(encoded.size()), &width, &height, &channels,
                                         STBI_rgb_alpha);
    if (!pixels || width <= 0 || height <= 0) {
        stbi_image_free(pixels);
        return false;
    }
    image.width = static_cast<std::uint32_t>(width);
    image.height = static_cast<std::uint32_t>(height);
    image.rgbaPixels.assign(pixels, pixels + static_cast<std::size_t>(width) * height * STBI_rgb_alpha);
    stbi_image_free(pixels);
    return true;
}

std::int32_t image_index(const ufbx_texture* texture, const std::vector<std::int32_t>& files) {
    if (!texture)
        return -1;
    if (!texture->has_file && texture->file_textures.count == 1)
        texture = texture->file_textures.data[0];
    if (!texture || !texture->has_file || texture->file_index >= files.size())
        return -1;
    return files[texture->file_index];
}

std::int32_t image_index(const ufbx_material_map& map, const std::vector<std::int32_t>& files) {
    return map.texture_enabled ? image_index(map.texture, files) : -1;
}

bool read_image_rgba(const Mesh::Image& image, const ufbx_texture_file* file, std::vector<std::uint8_t>& decoded,
                     std::uint32_t& width, std::uint32_t& height) {
    if (!image.rgbaPixels.empty()) {
        decoded = image.rgbaPixels;
        width = image.width;
        height = image.height;
        return true;
    }
    if (file && file->content.size) {
        Mesh::Image embedded;
        if (!decode_image({static_cast<const std::uint8_t*>(file->content.data), file->content.size}, embedded))
            return false;
        width = embedded.width;
        height = embedded.height;
        decoded = std::move(embedded.rgbaPixels);
    } else if (!image.sourcePath.empty()) {
        const auto extension = image.sourcePath.extension().string();
        if (extension == ".dds" || extension == ".DDS") {
            if (!decode_dds_image(image.sourcePath, decoded, width, height))
                return false;
        } else {
            int w{}, h{}, channels{};
            const auto filename = utf8_path(image.sourcePath);
            auto* pixels = stbi_load(filename.c_str(), &w, &h, &channels, STBI_rgb_alpha);
            if (!pixels || w <= 0 || h <= 0) {
                stbi_image_free(pixels);
                return false;
            }
            width = static_cast<std::uint32_t>(w);
            height = static_cast<std::uint32_t>(h);
            decoded.assign(pixels, pixels + static_cast<std::size_t>(w) * h * STBI_rgb_alpha);
            stbi_image_free(pixels);
        }
    }
    return !decoded.empty();
}

bool has_cutout_alpha(const Mesh::Image& image, const ufbx_texture_file* file) {
    if (!image.rgbaPixels.empty()) {
        for (std::size_t i = 3; i < image.rgbaPixels.size(); i += 4)
            if (image.rgbaPixels[i] < 255)
                return true;
        return false;
    }
    std::vector<std::uint8_t> decoded;
    std::uint32_t width{}, height{};
    if (!read_image_rgba(image, file, decoded, width, height))
        return false;
    for (std::size_t i = 3; i < decoded.size(); i += 4)
        if (decoded[i] < 255)
            return true;
    return false;
}

bool foliage_name(const ufbx_string name) {
    if (!name.data)
        return false;
    std::string label{name.data, name.length};
    std::ranges::transform(label, label.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (label.find("foliage") != std::string::npos)
        return true;
    // A tiled ground strewn with leaves (Bistro's "Pavement_Cobblestone_Wet_
    // Leaves") is a surface, not a card: as foliage it became double-sided,
    // alpha-tested and lit with card normals.
    for (const std::string_view surface : {"pavement", "cobble", "ground", "floor", "road", "street", "asphalt",
                                           "terrain", "brick", "sidewalk"})
        if (label.find(surface) != std::string::npos)
            return false;
    return label.find("leaves") != std::string::npos ||
           label.find("leaf") != std::string::npos || label.find("plant") != std::string::npos ||
           label.find("grass") != std::string::npos;
}

bool bistro_asset(const std::filesystem::path& path) {
    std::ifstream readme(path.parent_path() / "README.txt");
    std::string title;
    if (std::getline(readme, title) && title.starts_with("Amazon Lumberyard Bistro"))
        return true;

    // Copies of Bistro often omit the README or rename the FBX. Its
    // unusually large set of BaseColor/Specular/Normal DDS triplets is a
    // useful signature without relying on the model's filename.
    const auto textureRoot = path.parent_path() / "Textures";
    std::error_code error;
    std::filesystem::directory_iterator it(textureRoot, error), end;
    if (error)
        return false;
    std::size_t triplets = 0;
    for (; it != end; it.increment(error)) {
        if (error)
            return false;
        const auto stem = it->path().stem().string();
        constexpr std::string_view suffix = "_Specular";
        if (it->path().extension() != ".dds" || !stem.ends_with(suffix))
            continue;
        const auto prefix = stem.substr(0, stem.size() - suffix.size());
        if (std::filesystem::is_regular_file(textureRoot / (prefix + "_BaseColor.dds")) &&
            std::filesystem::is_regular_file(textureRoot / (prefix + "_Normal.dds")) && ++triplets >= 16)
            return true;
    }
    return false;
}

struct FbxOpacitySource {
    std::int32_t image{-1};
    bool transparency{false};
};

FbxOpacitySource find_opacity_source(const ufbx_material& source, const std::vector<std::int32_t>& imageIndices) {
    if (const auto image = image_index(source.pbr.opacity, imageIndices); image >= 0)
        return {image, false};
    for (const auto* map : {&source.fbx.transparency_color, &source.fbx.transparency_factor})
        if (const auto image = image_index(*map, imageIndices); image >= 0)
            return {image, true};
    for (const auto* property : {"TransparentColor", "TransparencyFactor"})
        if (const auto image = image_index(ufbx_find_prop_texture(&source, property), imageIndices); image >= 0)
            return {image, true};
    return {};
}

std::int32_t append_opacity_mask(Mesh& mesh, const ufbx_scene& scene, const std::vector<std::size_t>& imageFiles,
                                 const FbxOpacitySource source) {
    if (source.image < 0)
        return -1;
    if (!source.transparency)
        return source.image;
    const auto index = static_cast<std::size_t>(source.image);
    if (index >= imageFiles.size())
        return -1;
    std::vector<std::uint8_t> rgba;
    std::uint32_t width{}, height{};
    if (!read_image_rgba(mesh.images[index], &scene.texture_files.data[imageFiles[index]], rgba, width, height))
        return -1;
    // FBX transparency is the inverse of the engine's opacity convention.
    for (std::size_t i = 0; i < rgba.size(); i += 4) {
        const auto opacity = static_cast<std::uint8_t>(255 - rgba[i]);
        rgba[i] = rgba[i + 1] = rgba[i + 2] = opacity;
        rgba[i + 3] = 255;
    }
    Mesh::Image mask;
    mask.width = width;
    mask.height = height;
    mask.rgbaPixels = std::move(rgba);
    const auto result = static_cast<std::int32_t>(mesh.images.size());
    mesh.images.push_back(std::move(mask));
    return result;
}

glm::vec3 normalize_or(glm::vec3 value, const glm::vec3 fallback) {
    const float length2 = glm::dot(value, value);
    return std::isfinite(length2) && length2 > 1.0e-12F ? value / std::sqrt(length2) : fallback;
}

using VertexKey = std::array<std::uint32_t, 16>;
struct VertexKeyHash {
    std::size_t operator()(const VertexKey& key) const noexcept {
        std::size_t value = 14695981039346656037ULL;
        for (const auto part : key)
            value = (value ^ part) * 1099511628211ULL;
        return value;
    }
};

VertexKey vertex_key(const Vertex& vertex, std::uint32_t logicalIndex) {
    const auto bits = [](float value) { return std::bit_cast<std::uint32_t>(value); };
    const auto n = vertex.normal.native();
    const auto uv = vertex.texCoord.native();
    const auto uv1 = vertex.texCoord1.native();
    const auto color = vertex.color.native();
    const auto tangent = vertex.tangent.native();
    return {logicalIndex,    bits(n.x),       bits(n.y),       bits(n.z),           bits(uv.x),    bits(uv.y),
            bits(uv1.x),     bits(uv1.y),     bits(color.x),   bits(color.y),       bits(color.z), bits(tangent.x),
            bits(tangent.y), bits(tangent.z), bits(tangent.w), vertex.materialIndex};
}

void accumulate_tangents(const Mesh& mesh, const std::array<std::uint32_t, 3>& indices, std::size_t vertexStart,
                         std::vector<glm::vec3>& tangents, std::vector<glm::vec3>& bitangents) {
    const auto& a = mesh.vertices[indices[0]];
    const auto& b = mesh.vertices[indices[1]];
    const auto& c = mesh.vertices[indices[2]];
    const glm::vec3 e1 = b.position.native() - a.position.native();
    const glm::vec3 e2 = c.position.native() - a.position.native();
    const glm::vec2 uv1 = b.texCoord.native() - a.texCoord.native();
    const glm::vec2 uv2 = c.texCoord.native() - a.texCoord.native();
    const float det = uv1.x * uv2.y - uv1.y * uv2.x;
    const glm::vec3 tangent = std::abs(det) > 1.0e-12F ? (e1 * uv2.y - e2 * uv1.y) / det : glm::vec3{};
    const glm::vec3 bitangent = std::abs(det) > 1.0e-12F ? (e2 * uv1.x - e1 * uv2.x) / det : glm::vec3{};
    for (const auto index : indices) {
        tangents[index - vertexStart] += tangent;
        bitangents[index - vertexStart] += bitangent;
    }
}

void finish_tangents(Mesh& mesh, std::size_t vertexStart, const std::vector<glm::vec3>& tangents,
                     const std::vector<glm::vec3>& bitangents) {
    for (std::size_t i = 0; i < tangents.size(); ++i) {
        auto& vertex = mesh.vertices[vertexStart + i];
        const glm::vec3 normal = normalize_or(vertex.normal.native(), {0, 1, 0});
        const glm::vec3 axis = std::abs(normal.y) < 0.999F ? glm::vec3{0, 1, 0} : glm::vec3{1, 0, 0};
        const glm::vec3 t = normalize_or(tangents[i] - normal * glm::dot(normal, tangents[i]),
                                         normalize_or(glm::cross(axis, normal), {1, 0, 0}));
        const float sign = glm::dot(glm::cross(normal, t), bitangents[i]) < 0 ? -1.0F : 1.0F;
        vertex.tangent = Vec4{t.x, t.y, t.z, sign};
    }
}

// BistroInterior*.fbx ships its own copy of the shop front (door, window
// frames and glass under "Bistro_Research_Exterior_*" nodes) a few
// centimetres off the one in BistroExterior.fbx. Opaque panes hid the second
// copy; through transmissive glass both frames show. The interior is
// assembled with the exterior, so its copy of the facade is dropped. Its
// concrete wall pieces stay: the exterior's walls face the street only.
[[nodiscard]] bool bistro_interior_facade_duplicate(const ufbx_node& node) {
    const std::string_view name{node.name.data ? node.name.data : "", node.name.length};
    if (name.find("Bistro_Research_Exterior") == std::string_view::npos)
        return false;
    for (std::size_t slot = 0; slot < node.materials.count; ++slot) {
        const ufbx_material* material = node.materials.data[slot];
        if (material == nullptr)
            continue;
        const std::string_view materialName{material->name.data ? material->name.data : "", material->name.length};
        if (materialName.find("Concrete") != std::string_view::npos)
            return false;
    }
    return true;
}

// Quixel Megascans exports (Fab "FBX" downloads) reference no textures: each
// asset folder holds <stem>.fbx beside <stem>_<size>K_<Map>.jpg files. These
// are the maps the engine material can use, found by that naming.
struct SidecarMaps {
    std::filesystem::path baseColor;
    std::filesystem::path normal;
    std::filesystem::path roughness;
    std::filesystem::path gloss;
    std::filesystem::path metalness;
    std::filesystem::path ao;
    std::filesystem::path opacity;
    // Megascans "Displacement" (8-bit height, tier-1 scale in the metadata json).
    std::filesystem::path displacement;
    // Megascans "Cavity": darkens crevices, multiplied into the packed AO.
    std::filesystem::path cavity;
    // Megascans "Fuzz": sheen mask.
    std::filesystem::path fuzz;
    // Megascans "Specular": dielectric F0 at 0.5 (Unreal convention, F0 = 0.08 * value).
    std::filesystem::path specular;
    [[nodiscard]] bool empty() const noexcept {
        return baseColor.empty() && normal.empty() && roughness.empty() && gloss.empty() && metalness.empty() &&
               ao.empty() && opacity.empty() && displacement.empty() && cavity.empty() && fuzz.empty() &&
               specular.empty();
    }
};

std::string lowercase(std::string value) {
    std::ranges::transform(value, value.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

SidecarMaps find_sidecar_maps(const std::filesystem::path& model) {
    SidecarMaps maps;
    const std::string prefix = lowercase(model.stem().string()) + "_";
    // Per map slot: the chosen file's name rank (lower wins), then its size.
    struct Pick {
        int rank{};
        std::uint32_t size{};
    };
    std::unordered_map<const std::filesystem::path*, Pick> picks;
    std::error_code error;
    for (std::filesystem::directory_iterator it(model.parent_path(), error), end; !error && it != end;
         it.increment(error)) {
        if (!it->is_regular_file(error))
            continue;
        const auto extension = lowercase(it->path().extension().string());
        if (extension != ".jpg" && extension != ".jpeg" && extension != ".png" && extension != ".tga")
            continue;
        const auto stem = lowercase(it->path().stem().string());
        if (!stem.starts_with(prefix))
            continue;
        // "<size>k_<map>", e.g. "2k_basecolor".
        const std::string_view rest = std::string_view{stem}.substr(prefix.size());
        const auto separator = rest.find("k_");
        if (separator == std::string_view::npos || separator == 0)
            continue;
        std::uint32_t size = 0;
        bool digits = true;
        for (const char c : rest.substr(0, separator)) {
            digits = digits && std::isdigit(static_cast<unsigned char>(c)) != 0;
            size = size * 10 + static_cast<std::uint32_t>(c - '0');
        }
        if (!digits)
            continue;
        const std::string_view map = rest.substr(separator + 2);
        // Diffuse is the legacy map Megascans ships beside BaseColor on metals.
        const std::array<std::tuple<std::string_view, std::filesystem::path*, int>, 13> names{{
            {"displacement", &maps.displacement, 0},
            {"cavity", &maps.cavity, 0},
            {"fuzz", &maps.fuzz, 0},
            {"specular", &maps.specular, 0},
            {"basecolor", &maps.baseColor, 0},
            {"albedo", &maps.baseColor, 1},
            {"diffuse", &maps.baseColor, 2},
            {"normal", &maps.normal, 0},
            {"roughness", &maps.roughness, 0},
            {"gloss", &maps.gloss, 0},
            {"metalness", &maps.metalness, 0},
            {"ao", &maps.ao, 0},
            {"opacity", &maps.opacity, 0},
        }};
        const auto match = std::ranges::find(names, map, [](const auto& entry) { return std::get<0>(entry); });
        if (match == names.end())
            continue;
        auto* const slot = std::get<1>(*match);
        const int rank = std::get<2>(*match);
        auto [entry, inserted] = picks.try_emplace(slot, Pick{rank, size});
        if (!inserted && (rank > entry->second.rank || (rank == entry->second.rank && size <= entry->second.size)))
            continue;
        entry->second = {rank, size};
        *slot = it->path();
    }
    return maps;
}

bool load_rgba_file(const std::filesystem::path& file, std::vector<std::uint8_t>& rgba, std::uint32_t& width,
                    std::uint32_t& height) {
    int w{}, h{}, channels{};
    const auto filename = utf8_path(file);
    auto* pixels = stbi_load(filename.c_str(), &w, &h, &channels, STBI_rgb_alpha);
    if (!pixels || w <= 0 || h <= 0) {
        stbi_image_free(pixels);
        return false;
    }
    width = static_cast<std::uint32_t>(w);
    height = static_cast<std::uint32_t>(h);
    rgba.assign(pixels, pixels + static_cast<std::size_t>(w) * h * STBI_rgb_alpha);
    stbi_image_free(pixels);
    return true;
}

std::int32_t append_file_image(Mesh& mesh, const std::filesystem::path& file, const bool forCooking) {
    if (file.empty())
        return -1;
    Mesh::Image image;
    image.sourcePath = file;
    if (!forCooking && !load_rgba_file(file, image.rgbaPixels, image.width, image.height))
        return -1;
    const auto index = static_cast<std::int32_t>(mesh.images.size());
    mesh.images.push_back(std::move(image));
    return index;
}

// The engine's metallic/roughness image (glTF layout): occlusion in red,
// roughness in green, metalness in blue. Megascans ships each as its own
// grey map, and only a few assets carry metalness or nothing but gloss.
// Megascans specular is an F0 scale of 0.5 for dielectrics. The shader's F0
// path reads a plain tint (F0 = 0.04 * tint), so the map is doubled here, and
// stored as decoded pixels so the cooker takes the same embedded path.
std::int32_t append_specular_image(Mesh& mesh, const std::filesystem::path& file) {
    if (file.empty())
        return -1;
    Mesh::Image image;
    if (!load_rgba_file(file, image.rgbaPixels, image.width, image.height))
        return -1;
    for (std::size_t i = 0; i < image.rgbaPixels.size(); i += 4)
        for (std::size_t channel = 0; channel < 3; ++channel)
            image.rgbaPixels[i + channel] =
                static_cast<std::uint8_t>(std::min(255U, 2U * image.rgbaPixels[i + channel]));
    const auto index = static_cast<std::int32_t>(mesh.images.size());
    mesh.images.push_back(std::move(image));
    return index;
}

std::int32_t append_packed_orm(Mesh& mesh, const SidecarMaps& maps) {
    const bool invertGloss = maps.roughness.empty();
    const auto& roughnessFile = invertGloss ? maps.gloss : maps.roughness;
    std::vector<std::uint8_t> ao, roughness, metalness, cavity;
    std::uint32_t width{}, height{};
    const auto load = [&](const std::filesystem::path& file, std::vector<std::uint8_t>& rgba) {
        if (file.empty())
            return true;
        std::uint32_t w{}, h{};
        if (!load_rgba_file(file, rgba, w, h))
            return false;
        if (width == 0) {
            width = w;
            height = h;
        }
        // Mismatched sizes are dropped rather than resampled.
        if (w != width || h != height)
            rgba.clear();
        return true;
    };
    if (!load(roughnessFile, roughness) || !load(maps.metalness, metalness) || !load(maps.ao, ao) ||
        !load(maps.cavity, cavity) || width == 0)
        return -1;
    Mesh::Image packed;
    packed.width = width;
    packed.height = height;
    packed.rgbaPixels.resize(static_cast<std::size_t>(width) * height * 4);
    for (std::size_t i = 0; i < packed.rgbaPixels.size(); i += 4) {
        // Cavity darkens AO in crevices: ao * cavity / 255.
        const unsigned aoValue = ao.empty() ? 255U : ao[i];
        const unsigned cavityValue = cavity.empty() ? 255U : cavity[i];
        packed.rgbaPixels[i] = static_cast<std::uint8_t>(aoValue * cavityValue / 255U);
        packed.rgbaPixels[i + 1] =
            roughness.empty() ? 255 : (invertGloss ? static_cast<std::uint8_t>(255 - roughness[i]) : roughness[i]);
        packed.rgbaPixels[i + 2] = metalness.empty() ? 0 : metalness[i];
        packed.rgbaPixels[i + 3] = 255;
    }
    const auto index = static_cast<std::int32_t>(mesh.images.size());
    mesh.images.push_back(std::move(packed));
    return index;
}

bool append_node(const ufbx_node& node, const ufbx_scene& scene, Mesh& result) {
    const auto* source = node.mesh;
    if (!source || !source->vertex_position.exists)
        return true;
    const auto& matrix = node.geometry_to_world;
    const glm::mat3 linear{
        {static_cast<float>(matrix.m00), static_cast<float>(matrix.m10), static_cast<float>(matrix.m20)},
        {static_cast<float>(matrix.m01), static_cast<float>(matrix.m11), static_cast<float>(matrix.m21)},
        {static_cast<float>(matrix.m02), static_cast<float>(matrix.m12), static_cast<float>(matrix.m22)}};
    const float determinant = glm::determinant(linear);
    if (!std::isfinite(determinant) || std::abs(determinant) < 1.0e-12F)
        return false;
    const glm::mat3 normalMatrix = glm::transpose(glm::inverse(linear));
    const bool mirrored = determinant < 0.0F;
    const auto material_for_face = [&](std::size_t face) -> std::uint32_t {
        const auto slot = face < source->face_material.count ? source->face_material.data[face] : 0;
        if (slot >= node.materials.count || !node.materials.data[slot])
            return static_cast<std::uint32_t>(scene.materials.count);
        return node.materials.data[slot]->typed_id;
    };
    const bool hasTangents = source->vertex_tangent.exists;
    const std::size_t vertexStart = result.vertices.size();
    std::unordered_map<VertexKey, std::uint32_t, VertexKeyHash> vertexLookup;
    vertexLookup.reserve(std::min<std::size_t>(source->num_indices, 1'000'000));
    std::vector<glm::vec3> tangentSums, bitangentSums;
    std::uint32_t currentMaterial = std::numeric_limits<std::uint32_t>::max();
    for (std::size_t faceIndex = 0; faceIndex < source->faces.count; ++faceIndex) {
        if (source->face_hole.count > faceIndex && source->face_hole.data[faceIndex])
            continue;
        const auto face = source->faces.data[faceIndex];
        if (face.num_indices < 3)
            continue;
        const auto material = material_for_face(faceIndex);
        if (material != currentMaterial) {
            currentMaterial = material;
            result.renderSections.push_back(
                {.firstIndex = static_cast<std::uint32_t>(result.indices.size()), .materialIndex = material});
        }
        std::vector<std::uint32_t> corners((static_cast<std::size_t>(face.num_indices) - 2) * 3);
        const auto triangleCount = ufbx_triangulate_face(corners.data(), corners.size(), source, face);
        for (std::uint32_t triangle = 0; triangle < triangleCount; ++triangle) {
            std::array<std::uint32_t, 3> triangleIndices{};
            for (int corner = 0; corner < 3; ++corner) {
                const auto sourceCorner = corners[triangle * 3 + (mirrored ? 2 - corner : corner)];
                if (sourceCorner >= source->num_indices)
                    return false;
                const auto position = ufbx_get_vertex_vec3(&source->vertex_position, sourceCorner);
                const glm::vec3 world = linear * glm::vec3{position.x, position.y, position.z} +
                                        glm::vec3{matrix.m03, matrix.m13, matrix.m23};
                Vertex vertex{};
                vertex.position = Vec3{world};
                vertex.color = Vec3{1, 1, 1};
                vertex.materialIndex = material;
                if (source->vertex_normal.exists) {
                    const auto n = ufbx_get_vertex_vec3(&source->vertex_normal, sourceCorner);
                    vertex.normal = Vec3{normalize_or(normalMatrix * glm::vec3{n.x, n.y, n.z}, {0, 1, 0})};
                }
                if (source->vertex_uv.exists) {
                    const auto uv = ufbx_get_vertex_vec2(&source->vertex_uv, sourceCorner);
                    vertex.texCoord = Vec2{static_cast<float>(uv.x), static_cast<float>(1.0 - uv.y)};
                }
                vertex.texCoord1 = vertex.texCoord;
                if (source->uv_sets.count > 1 && source->uv_sets.data[1].vertex_uv.exists) {
                    const auto uv = ufbx_get_vertex_vec2(&source->uv_sets.data[1].vertex_uv, sourceCorner);
                    vertex.texCoord1 = Vec2{static_cast<float>(uv.x), static_cast<float>(1.0 - uv.y)};
                }
                if (source->vertex_color.exists) {
                    const auto color = ufbx_get_vertex_vec4(&source->vertex_color, sourceCorner);
                    vertex.color =
                        Vec3{static_cast<float>(color.x), static_cast<float>(color.y), static_cast<float>(color.z)};
                }
                if (hasTangents) {
                    const auto tangent = ufbx_get_vertex_vec3(&source->vertex_tangent, sourceCorner);
                    const auto t = normalize_or(linear * glm::vec3{tangent.x, tangent.y, tangent.z}, {1, 0, 0});
                    float sign = 1.0F;
                    if (source->vertex_bitangent.exists) {
                        const auto bitangent = ufbx_get_vertex_vec3(&source->vertex_bitangent, sourceCorner);
                        sign = glm::dot(glm::cross(vertex.normal.native(), t),
                                        linear * glm::vec3{bitangent.x, bitangent.y, bitangent.z}) < 0
                                   ? -1.0F
                                   : 1.0F;
                    }
                    // UV V is inverted above to match the engine texture convention.
                    vertex.tangent = Vec4{t.x, t.y, t.z, -sign};
                }
                const auto key = vertex_key(vertex, source->vertex_indices.data[sourceCorner]);
                if (const auto found = vertexLookup.find(key); found != vertexLookup.end()) {
                    triangleIndices[corner] = found->second;
                    result.indices.push_back(found->second);
                    continue;
                }
                if (result.vertices.size() >= std::numeric_limits<std::uint32_t>::max())
                    return false;
                const auto index = static_cast<std::uint32_t>(result.vertices.size());
                vertexLookup.emplace(key, index);
                triangleIndices[corner] = index;
                result.indices.push_back(index);
                result.vertices.push_back(vertex);
                if (!hasTangents) {
                    tangentSums.emplace_back(0.0F);
                    bitangentSums.emplace_back(0.0F);
                }
            }
            if (!hasTangents)
                accumulate_tangents(result, triangleIndices, vertexStart, tangentSums, bitangentSums);
            result.renderSections.back().indexCount += 3;
        }
    }
    if (!hasTangents)
        finish_tangents(result, vertexStart, tangentSums, bitangentSums);
    return true;
}
} // namespace

std::shared_ptr<const Mesh> load_fbx_mesh(const std::filesystem::path& path, bool forCooking) {
    const auto scene = open_scene(path);
    if (!scene || scene->materials.count >= std::numeric_limits<std::uint32_t>::max())
        return {};
    const bool bistro = bistro_asset(path);
    Mesh result;
    std::vector<std::int32_t> imageIndices(scene->texture_files.count, -1);
    std::vector<std::size_t> imageFiles;
    for (std::size_t i = 0; i < scene->texture_files.count; ++i) {
        const auto& file = scene->texture_files.data[i];
        Mesh::Image image;
        if (file.content.size)
            image.sourceImageIndex = static_cast<std::uint32_t>(i);
        else
            image.sourcePath = texture_path(path, file);
        if (image.sourcePath.empty() && !file.content.size)
            continue;
        if (!forCooking) {
            if (file.content.size) {
                if (!decode_image({static_cast<const std::uint8_t*>(file.content.data), file.content.size}, image))
                    return {};
            } else if (image.sourcePath.extension() == ".dds" || image.sourcePath.extension() == ".DDS") {
                if (!decode_dds_image(image.sourcePath, image.rgbaPixels, image.width, image.height))
                    return {};
            } else {
                int w{}, h{}, channels{};
                const auto filename = utf8_path(image.sourcePath);
                auto* pixels = stbi_load(filename.c_str(), &w, &h, &channels, STBI_rgb_alpha);
                if (!pixels)
                    return {};
                image.width = static_cast<std::uint32_t>(w);
                image.height = static_cast<std::uint32_t>(h);
                image.rgbaPixels.assign(pixels, pixels + static_cast<std::size_t>(w) * h * STBI_rgb_alpha);
                stbi_image_free(pixels);
            }
        }
        imageIndices[i] = static_cast<std::int32_t>(result.images.size());
        result.images.push_back(std::move(image));
        imageFiles.push_back(i);
    }
    std::vector<std::int8_t> imageAlpha(imageFiles.size(), -1);
    // An FBX that references no texture at all may still have its maps
    // beside it by name (Megascans). They are loaded once for every material.
    struct SidecarImages {
        std::int32_t baseColor{-1};
        std::int32_t normal{-1};
        std::int32_t orm{-1};
        std::int32_t opacity{-1};
        std::int32_t displacement{-1};
        std::int32_t fuzz{-1};
        std::int32_t specular{-1};
        std::optional<MegascansDisplacement> displacementSettings;
        bool hasAo{false};
        bool hasRoughness{false};
    } sidecar;
    if (!has_resolvable_texture_files(*scene, path) && !bistro) {
        if (const auto maps = find_sidecar_maps(path); !maps.empty()) {
            sidecar.baseColor = append_file_image(result, maps.baseColor, forCooking);
            sidecar.normal = append_file_image(result, maps.normal, forCooking);
            sidecar.opacity = append_file_image(result, maps.opacity, forCooking);
            sidecar.displacement = append_file_image(result, maps.displacement, forCooking);
            sidecar.fuzz = append_file_image(result, maps.fuzz, forCooking);
            sidecar.specular = append_specular_image(result, maps.specular);
            if (sidecar.displacement >= 0)
                if (const auto metadata = megascans_metadata_file(path))
                    sidecar.displacementSettings = megascans_displacement(*metadata);
            sidecar.orm = append_packed_orm(result, maps);
            sidecar.hasAo = !maps.ao.empty() || !maps.cavity.empty();
            sidecar.hasRoughness = !maps.roughness.empty() || !maps.gloss.empty() || !maps.metalness.empty();
        }
    }
    const auto bistro_specular = [&](const std::int32_t baseColor, const std::int32_t fbxSpecular,
                                     const std::int32_t pbrSpecular, const std::int32_t ao) -> std::int32_t {
        const auto isSpecular = [&](const std::int32_t index) {
            if (index < 0 || static_cast<std::size_t>(index) >= result.images.size())
                return false;
            const auto& image = result.images[static_cast<std::size_t>(index)];
            return image.sourcePath.stem().string().ends_with("_Specular");
        };
        if (isSpecular(fbxSpecular))
            return fbxSpecular;
        if (isSpecular(pbrSpecular))
            return pbrSpecular;
        if (isSpecular(ao))
            return ao;
        if (baseColor < 0 || static_cast<std::size_t>(baseColor) >= result.images.size())
            return -1;
        const auto& basePath = result.images[static_cast<std::size_t>(baseColor)].sourcePath;
        const auto stem = basePath.stem().string();
        constexpr std::string_view suffix = "_BaseColor";
        if (!stem.ends_with(suffix))
            return -1;
        const auto companion = basePath.parent_path() / (stem.substr(0, stem.size() - suffix.size()) + "_Specular.dds");
        if (!std::filesystem::is_regular_file(companion))
            return -1;
        for (std::size_t i = 0; i < result.images.size(); ++i)
            if (result.images[i].sourcePath == companion)
                return static_cast<std::int32_t>(i);
        Mesh::Image image;
        image.sourcePath = companion;
        if (!forCooking && !decode_dds_image(companion, image.rgbaPixels, image.width, image.height))
            return -1;
        const auto index = static_cast<std::int32_t>(result.images.size());
        result.images.push_back(std::move(image));
        return index;
    };
    for (std::size_t i = 0; i < scene->materials.count; ++i) {
        const auto& source = *scene->materials.data[i];
        PBRMaterial material;
        material.vertexColorUsage = VertexColorUsage::None;
        const auto& base = source.pbr.base_color.has_value ? source.pbr.base_color : source.fbx.diffuse_color;
        // FBX transparency is a factor multiplied by TransparentColor. A
        // factor of one with a black color still describes an opaque surface.
        const auto* fbxOpacity = ufbx_find_prop(&source.props, "Opacity");
        const float transparency = source.fbx.transparency_factor.has_value
                                       ? static_cast<float>(source.fbx.transparency_factor.value_real)
                                       : 0.0F;
        const auto& transparentColor = source.fbx.transparency_color;
        const float transparentIntensity =
            transparentColor.has_value
                ? static_cast<float>(
                      (transparentColor.value_vec3.x + transparentColor.value_vec3.y + transparentColor.value_vec3.z) /
                      3.0)
                : 1.0F;
        const float fbxTransparencyOpacity = 1.0F - transparency * transparentIntensity;
        const float fbxPropertyOpacity = fbxOpacity ? static_cast<float>(fbxOpacity->value_real) : 1.0F;
        const auto opacitySource = find_opacity_source(source, imageIndices);
        const float opacity =
            std::clamp(source.pbr.opacity.has_value
                           ? static_cast<float>(source.pbr.opacity.value_real)
                           : std::min(fbxPropertyOpacity, opacitySource.transparency ? 1.0F : fbxTransparencyOpacity),
                       0.0F, 1.0F);
        material.baseColor = Math::Color{base.has_value ? static_cast<float>(base.value_vec3.x) : 1.0F,
                                         base.has_value ? static_cast<float>(base.value_vec3.y) : 1.0F,
                                         base.has_value ? static_cast<float>(base.value_vec3.z) : 1.0F, opacity};
        if (source.pbr.metalness.has_value)
            material.metallic = static_cast<float>(source.pbr.metalness.value_real);
        if (source.pbr.roughness.has_value)
            material.roughness = static_cast<float>(source.pbr.roughness.value_real);
        material.baseColorTexture = image_index(source.pbr.base_color, imageIndices);
        if (material.baseColorTexture < 0)
            material.baseColorTexture = image_index(source.fbx.diffuse_color, imageIndices);
        material.normalTexture = image_index(source.pbr.normal_map, imageIndices);
        if (material.normalTexture < 0)
            material.normalTexture = image_index(source.fbx.normal_map, imageIndices);
        material.aoTexture = image_index(source.pbr.ambient_occlusion, imageIndices);
        material.emissiveTexture = image_index(source.pbr.emission_color, imageIndices);
        // Emission used to keep the texture with a zero intensity, so glowing
        // surfaces (lamp glass, signs) imported dark. An emission map is the
        // colour itself; a stated non-black colour tints it.
        const auto& emissionColor = source.pbr.emission_color;
        const bool explicitEmissionColor =
            emissionColor.has_value && (emissionColor.value_vec3.x > 0.0 || emissionColor.value_vec3.y > 0.0 ||
                                        emissionColor.value_vec3.z > 0.0);
        const float emissionFactor =
            source.pbr.emission_factor.has_value ? static_cast<float>(source.pbr.emission_factor.value_real) : 1.0F;
        if ((material.emissiveTexture >= 0 || explicitEmissionColor) && emissionFactor > 0.0F) {
            material.emissiveColor = explicitEmissionColor
                                         ? Math::Color{static_cast<float>(emissionColor.value_vec3.x),
                                                       static_cast<float>(emissionColor.value_vec3.y),
                                                       static_cast<float>(emissionColor.value_vec3.z)}
                                         : Math::Color::white();
            material.emissiveIntensity = emissionFactor;
            // Bistro's emission maps encode lamp glass at a fraction of its
            // brightness relative to the lights the lamps carry. Coloured
            // string-light bulbs stay a little dimmer so the display transform
            // keeps their hue instead of clipping them to white.
            if (bistro) {
                const std::string_view materialName{source.name.data ? source.name.data : "", source.name.length};
                material.emissiveIntensity *= materialName.find("StringLights") != std::string_view::npos ? 3.0F : 1.5F;
            }
        }
        if (opacitySource.image >= 0 && opacitySource.image == material.baseColorTexture) {
            const std::string_view name{source.name.data ? source.name.data : "", source.name.length};
            std::clog << "FBX material '" << name << "': BaseColor and opacity reference the same image"
                      << (bistro ? "; using BaseColor alpha\n" : "; opacity samples red separately\n");
        }
        // Bistro specifies opacity in BaseColor.A. FBX opacity links may
        // point to that image, but the separate shader slot samples red.
        if (!bistro || material.baseColorTexture < 0) {
            material.opacityTexture = append_opacity_mask(result, *scene, imageFiles, opacitySource);
            if (opacitySource.image >= 0 && material.opacityTexture < 0)
                return {};
        }
        material.displacementTexture = image_index(source.pbr.displacement_map, imageIndices);
        // Megascans sidecar maps are the only displacement source for FBX
        // files that reference no textures.
        if (material.displacementTexture < 0 && sidecar.displacement >= 0)
            material.displacementTexture = sidecar.displacement;
        if (sidecar.fuzz >= 0)
            material.fuzzTexture = sidecar.fuzz;
        if (sidecar.displacementSettings)
            apply_megascans_displacement(material, *sidecar.displacementSettings);
        material.specularColorTexture = image_index(source.pbr.specular_color, imageIndices);
        // Megascans specular is the F0 tint: the extension path reads it from
        // specularColorTexture with strength 1.
        if (sidecar.specular >= 0 && material.specularColorTexture < 0) {
            material.specularColorTexture = sidecar.specular;
            material.hasSpecularExtension = true;
        }
        if (bistro) {
            const auto packed = image_index(source.fbx.specular_color, imageIndices);
            const auto specular =
                bistro_specular(material.baseColorTexture, packed, material.specularColorTexture, material.aoTexture);
            material.specularColorTexture = -1;
            // Bistro's packed red channel is zero in its default maps. FBX
            // AO links must never feed that channel into indirect visibility.
            material.aoTexture = -1;
            // ufbx can infer metalness from Bistro's FBX material even when
            // its packed map is missing. Such a value removes all diffuse light.
            material.metallic = 0.0F;
            material.roughness = 0.55F;
            if (specular >= 0) {
                // The green and blue channels contain roughness and metalness.
                material.metallicRoughnessTexture = specular;
                material.metallic = 1.0F;
                material.roughness = 1.0F;
            }
            material.normalConvention = NormalConvention::DirectX;
        }
        if (sidecar.baseColor >= 0 || sidecar.normal >= 0 || sidecar.orm >= 0) {
            // The exporter's material carries no maps; its colour factors
            // would tint the scanned albedo, so the maps alone describe it.
            material.baseColor = Math::Color{1.0F, 1.0F, 1.0F, 1.0F};
            material.baseColorTexture = sidecar.baseColor;
            material.normalTexture = sidecar.normal;
            if (sidecar.orm >= 0 && sidecar.hasRoughness) {
                material.metallicRoughnessTexture = sidecar.orm;
                material.metallic = 1.0F;
                material.roughness = 1.0F;
            } else {
                material.metallic = 0.0F;
            }
            if (sidecar.orm >= 0 && sidecar.hasAo)
                material.aoTexture = sidecar.orm;
            // White is opaque, as the engine's opacity map; the cutout
            // follows from the opacity texture below.
            if (sidecar.opacity >= 0)
                material.opacityTexture = sidecar.opacity;
        }
        if (opacity < 1.0F)
            material.alphaMode = AlphaMode::Blend;
        bool baseHasAlpha = false;
        // Sidecar images lie past the FBX's own files and carry no cutout
        // alpha (Megascans ships opacity as its own map).
        if (material.baseColorTexture >= 0 && static_cast<std::size_t>(material.baseColorTexture) < imageAlpha.size()) {
            const auto index = static_cast<std::size_t>(material.baseColorTexture);
            if (imageAlpha[index] < 0)
                imageAlpha[index] =
                    has_cutout_alpha(result.images[index], &scene->texture_files.data[imageFiles[index]]) ? 1 : 0;
            baseHasAlpha = imageAlpha[index] != 0;
        }
        const bool foliage = foliage_name(source.name);
        if (material.opacityTexture >= 0 || (baseHasAlpha && (opacity >= 1.0F || foliage))) {
            material.alphaMode = AlphaMode::Mask;
            material.alphaCutoff = 0.3F;
        }
        const std::string_view name{source.name.data ? source.name.data : "", source.name.length};
        material.doubleSided = source.features.double_sided.enabled ||
                               name.find(".DoubleSided") != std::string_view::npos ||
                               (foliage && material.alphaMode == AlphaMode::Mask);
        if (foliage) {
            material.shadingModel = MaterialShadingModel::Foliage;
            material.vertexColorUsage = VertexColorUsage::FoliageData;
            material.doubleSided = true;
            if (material.alphaMode == AlphaMode::Opaque) {
                material.alphaMode = AlphaMode::Mask;
                material.alphaCutoff = 0.3F;
            }
        }
        // Bistro's glass is authored for specular transmission, which the
        // FBX material does not carry: its BaseColor maps are flat dark
        // greys (frosted panes mid grey) and FBX transparency marks every
        // pane as blended. Render each one as transmissive glass (GlassPass),
        // chosen by name. The emissive lamp glass stays an opaque emitter
        // and the *_MASKED panes, fully transparent in BaseColor.A, stay cut
        // out as authored.
        const bool glass = name.find("Glass") != std::string_view::npos ||
                           name.find("glass") != std::string_view::npos;
        if (bistro && glass && material.emissiveIntensity <= 0.0F &&
            name.find("MASKED") == std::string_view::npos) {
            const bool frosted = name.find("Frosted") != std::string_view::npos ||
                                 name.find("Frozen") != std::string_view::npos;
            const bool bottle = name.find("Bottle") != std::string_view::npos;
            material.baseColorTexture = -1;
            material.opacityTexture = -1;
            material.metallicRoughnessTexture = -1;
            material.emissiveTexture = -1;
            material.alphaMode = AlphaMode::Opaque;
            material.shadingModel = MaterialShadingModel::Standard;
            material.vertexColorUsage = VertexColorUsage::None;
            // Window panes are single quads seen from the street and the room.
            material.doubleSided = true;
            material.metallic = 0.0F;
            material.roughness = frosted ? 0.3F : 0.02F;
            material.transmission = 1.0F;
            material.ior = 1.52F;
            // Glass reflectivity (F0 scale): shop windows read as mirrors of
            // the street at night, which physical F0 alone undersells.
            material.specular = frosted ? 1.5F : 2.5F;
            material.baseColor = Math::Color{1.0F, 1.0F, 1.0F, 1.0F};
            if (bottle) {
                // Coloured bottle glass: green, wine bottles nearly opaque.
                const bool wine = name.find("Wine") != std::string_view::npos;
                material.thickness = 0.004F;
                material.attenuationColor =
                    wine ? Math::Color{0.18F, 0.32F, 0.12F, 1.0F} : Math::Color{0.55F, 0.75F, 0.45F, 1.0F};
                material.attenuationDistance = wine ? 0.004F : 0.008F;
            } else {
                // ~5 mm float glass with its faint green tint.
                material.thickness = 0.005F;
                material.attenuationColor = Math::Color{0.85F, 0.95F, 0.9F, 1.0F};
                material.attenuationDistance = 0.08F;
                material.dirtIntensity = frosted ? 0.0F : 0.04F;
            }
        }
        result.materials.push_back(material);
    }
    result.materials.emplace_back();
    result.materials.back().vertexColorUsage = VertexColorUsage::None;
    const bool bistroInterior = bistro && path.stem().string().starts_with("BistroInterior");
    for (std::size_t i = 0; i < scene->nodes.count; ++i) {
        if (bistroInterior && bistro_interior_facade_duplicate(*scene->nodes.data[i]))
            continue;
        if (!append_node(*scene->nodes.data[i], *scene, result))
            return {};
    }
    if (result.empty())
        return {};
    for (auto& section : result.renderSections) {
        if (!section.indexCount)
            continue;
        glm::vec3 low{std::numeric_limits<float>::max()}, high{std::numeric_limits<float>::lowest()};
        for (std::size_t i = section.firstIndex; i < section.firstIndex + section.indexCount; ++i) {
            const auto p = result.vertices[result.indices[i]].position.native();
            low = glm::min(low, p);
            high = glm::max(high, p);
        }
        section.localBounds = {Vec3{low}, Vec3{high}};
    }
    result.renderSections.erase(std::remove_if(result.renderSections.begin(), result.renderSections.end(),
                                               [](const auto& section) { return section.indexCount == 0; }),
                                result.renderSections.end());
    result.recalculateLocalBounds();
    result.sourcePath = path;
    if (!forCooking && !build_meshlets(result))
        return {};
    return std::make_shared<const Mesh>(std::move(result));
}

std::optional<std::uint64_t> fbx_source_hash(const std::filesystem::path& path) {
    if (bistro_asset(path)) {
        // Bistro contains hundreds of textures. Checking file metadata avoids
        // parsing the multi-million-triangle FBX just to validate its cache.
        CookCache::Hash64 hash;
        hash.add("bistro-dependencies-metadata-v1");
        const auto addFile = [&](const std::filesystem::path& file) {
            std::error_code error;
            const auto size = std::filesystem::file_size(file, error);
            if (error)
                return false;
            const auto modified = std::filesystem::last_write_time(file, error);
            if (error)
                return false;
            hash.add(file.lexically_normal().generic_string());
            hash.add(size);
            hash.add(static_cast<std::uint64_t>(modified.time_since_epoch().count()));
            return true;
        };
        if (!addFile(path))
            return std::nullopt;
        const auto textureRoot = path.parent_path() / "Textures";
        std::error_code error;
        std::vector<std::filesystem::path> textures;
        for (std::filesystem::recursive_directory_iterator it(textureRoot, error), end; !error && it != end;
             it.increment(error)) {
            if (!it->is_regular_file(error))
                continue;
            const auto extension = it->path().extension().string();
            if (extension == ".dds" || extension == ".DDS" || extension == ".png" || extension == ".tga" ||
                extension == ".jpg" || extension == ".jpeg")
                textures.push_back(it->path());
        }
        if (error || textures.empty())
            return std::nullopt;
        std::ranges::sort(textures);
        for (const auto& texture : textures)
            if (!addFile(texture))
                return std::nullopt;
        return hash.value;
    }
    const auto sourceHash = CookCache::hash_file(path);
    if (!sourceHash)
        return std::nullopt;
    const auto scene = open_scene(path);
    if (!scene)
        return std::nullopt;
    CookCache::Hash64 hash;
    hash.add("fbx-dependencies-v1");
    hash.add(*sourceHash);
    hash.add(bistro_asset(path));
    for (std::size_t i = 0; i < scene->texture_files.count; ++i) {
        const auto& file = scene->texture_files.data[i];
        if (file.content.size)
            continue;
        const auto dependency = texture_path(path, file);
        if (dependency.empty())
            continue;
        const auto contentHash = CookCache::hash_file(dependency);
        if (!contentHash)
            return std::nullopt;
        hash.add(dependency.lexically_normal().generic_string());
        hash.add(*contentHash);
    }
    // Maps found beside the model by name (see load_fbx_mesh). Added only
    // when present, so other models keep their existing cache keys.
    if (!has_resolvable_texture_files(*scene, path)) {
        const auto maps = find_sidecar_maps(path);
        if (!maps.empty())
            hash.add("fbx-sidecar-maps-v1");
        for (const auto* file : {&maps.baseColor, &maps.normal, &maps.roughness, &maps.gloss, &maps.metalness,
                                 &maps.ao, &maps.opacity, &maps.displacement, &maps.cavity, &maps.fuzz, &maps.specular}) {
            if (file->empty())
                continue;
            const auto contentHash = CookCache::hash_file(*file);
            if (!contentHash)
                return std::nullopt;
            hash.add(file->lexically_normal().generic_string());
            hash.add(*contentHash);
        }
        // The displacement scale comes from the metadata json beside the model.
        if (!maps.displacement.empty()) {
            if (const auto metadata = megascans_metadata_file(path)) {
                const auto contentHash = CookCache::hash_file(*metadata);
                if (!contentHash)
                    return std::nullopt;
                hash.add(metadata->lexically_normal().generic_string());
                hash.add(*contentHash);
            }
        }
    }
    return hash.value;
}

bool visit_fbx_embedded_images(const std::filesystem::path& path, const FbxEmbeddedImageVisitor& visitor) {
    const auto scene = open_scene(path);
    if (!scene)
        return false;
    for (std::size_t i = 0; i < scene->texture_files.count; ++i) {
        const auto content = scene->texture_files.data[i].content;
        if (!content.size)
            continue;
        Mesh::Image image;
        if (!decode_image({static_cast<const std::uint8_t*>(content.data), content.size}, image) ||
            !visitor(static_cast<std::uint32_t>(i), image.rgbaPixels, image.width, image.height))
            return false;
    }
    return true;
}
} // namespace Engine::Assets
