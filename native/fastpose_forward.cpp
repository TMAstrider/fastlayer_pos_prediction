// FastPose Type1 forward-only CLI.
//
// Pipeline: mesh (STL/PLY) -> deterministic area-weighted 4096-point sampling
// -> ONNX Runtime forward pass -> hard-priority ranking -> result.json.
//
// This build intentionally skips the deterministic geometric verification
// (feature recognition, 256-direction source scan, projection rasterisation).
// FastLayer consumes only panels.conditioned.directions, which the model
// produces directly.
#include <onnxruntime_cxx_api.h>

#include <windows.h>
#include <bcrypt.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "nlohmann/json.hpp"

namespace fs = std::filesystem;
using nlohmann::ordered_json;

namespace {

constexpr int kPointCount = 4096;
constexpr int kDirectionCount = 256;
constexpr double kTolerance = 1e-12;

struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

struct Mesh {
    std::vector<Vec3> vertices;
    std::vector<std::array<int, 3>> faces;
};

struct Args {
    fs::path mesh;
    fs::path query;
    fs::path output_dir;
    fs::path model;
    fs::path rules;
    int top_k = 256;
    bool has_threshold = false;
    double threshold = 0.0;
    long long seed = 20261202;
    std::string material = "AlSi10Mg";
    std::string mode = "standard";
};

std::string to_utf8(const std::wstring& text) {
    if (text.empty()) {
        return {};
    }
    const int size = WideCharToMultiByte(CP_UTF8, 0, text.c_str(),
                                         static_cast<int>(text.size()), nullptr,
                                         0, nullptr, nullptr);
    std::string result(static_cast<std::size_t>(size), '\0');
    WideCharToMultiByte(CP_UTF8, 0, text.c_str(),
                        static_cast<int>(text.size()), result.data(), size,
                        nullptr, nullptr);
    return result;
}

std::string to_lower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

std::vector<unsigned char> read_file(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("Cannot open file: " + to_utf8(path.wstring()));
    }
    stream.seekg(0, std::ios::end);
    const std::streamoff size = stream.tellg();
    stream.seekg(0, std::ios::beg);
    std::vector<unsigned char> data(static_cast<std::size_t>(size));
    if (size > 0) {
        stream.read(reinterpret_cast<char*>(data.data()), size);
    }
    return data;
}

Mesh read_stl(const fs::path& path, const std::vector<unsigned char>& data) {
    Mesh mesh;
    std::uint32_t triangle_count = 0;
    bool binary = false;
    if (data.size() >= 84) {
        std::memcpy(&triangle_count, data.data() + 80, sizeof(triangle_count));
        binary = data.size() == 84ull + 50ull * triangle_count;
    }
    if (binary) {
        mesh.vertices.resize(static_cast<std::size_t>(triangle_count) * 3);
        mesh.faces.resize(triangle_count);
        const unsigned char* cursor = data.data() + 84;
        for (std::uint32_t index = 0; index < triangle_count; ++index) {
            cursor += 12;  // facet normal
            float values[9];
            std::memcpy(values, cursor, sizeof(values));
            cursor += 36;
            cursor += 2;  // attribute byte count
            for (int vertex = 0; vertex < 3; ++vertex) {
                Vec3 point;
                point.x = static_cast<double>(values[vertex * 3 + 0]);
                point.y = static_cast<double>(values[vertex * 3 + 1]);
                point.z = static_cast<double>(values[vertex * 3 + 2]);
                mesh.vertices[static_cast<std::size_t>(index) * 3 + vertex] = point;
            }
            mesh.faces[index] = {static_cast<int>(index) * 3 + 0,
                                 static_cast<int>(index) * 3 + 1,
                                 static_cast<int>(index) * 3 + 2};
        }
        return mesh;
    }

    // ASCII STL: collect the three numbers after every "vertex" token.
    const std::string text(data.begin(), data.end());
    std::vector<double> numbers;
    std::size_t position = 0;
    while (position < text.size()) {
        while (position < text.size() &&
               std::isspace(static_cast<unsigned char>(text[position]))) {
            ++position;
        }
        const std::size_t start = position;
        while (position < text.size() &&
               !std::isspace(static_cast<unsigned char>(text[position]))) {
            ++position;
        }
        const std::string token = text.substr(start, position - start);
        if (to_lower(token) != "vertex") {
            continue;
        }
        for (int axis = 0; axis < 3; ++axis) {
            while (position < text.size() &&
                   std::isspace(static_cast<unsigned char>(text[position]))) {
                ++position;
            }
            const std::size_t value_start = position;
            while (position < text.size() &&
                   !std::isspace(static_cast<unsigned char>(text[position]))) {
                ++position;
            }
            numbers.push_back(
                std::stod(text.substr(value_start, position - value_start)));
        }
    }
    if (numbers.size() % 9 != 0) {
        throw std::runtime_error("ASCII STL must contain whole triangles");
    }
    const std::size_t triangle_count_ascii = numbers.size() / 9;
    mesh.vertices.resize(triangle_count_ascii * 3);
    mesh.faces.resize(triangle_count_ascii);
    for (std::size_t index = 0; index < triangle_count_ascii; ++index) {
        for (int vertex = 0; vertex < 3; ++vertex) {
            const std::size_t base = index * 9 + vertex * 3;
            mesh.vertices[index * 3 + vertex] =
                Vec3{numbers[base], numbers[base + 1], numbers[base + 2]};
        }
        mesh.faces[index] = {static_cast<int>(index) * 3 + 0,
                             static_cast<int>(index) * 3 + 1,
                             static_cast<int>(index) * 3 + 2};
    }
    return mesh;
}

struct PlyProperty {
    std::string name;
    std::string type;
};

std::size_t ply_type_size(const std::string& type) {
    if (type == "char" || type == "uchar" || type == "int8" || type == "uint8") {
        return 1;
    }
    if (type == "short" || type == "ushort" || type == "int16" ||
        type == "uint16") {
        return 2;
    }
    if (type == "int" || type == "uint" || type == "int32" || type == "uint32" ||
        type == "float" || type == "float32") {
        return 4;
    }
    if (type == "double" || type == "float64" || type == "int64" ||
        type == "uint64") {
        return 8;
    }
    throw std::runtime_error("Unsupported PLY type: " + type);
}

double ply_read_scalar(const unsigned char* data, const std::string& type) {
    if (type == "char" || type == "int8") {
        return static_cast<double>(*reinterpret_cast<const std::int8_t*>(data));
    }
    if (type == "uchar" || type == "uint8") {
        return static_cast<double>(*data);
    }
    if (type == "short" || type == "int16") {
        std::int16_t value;
        std::memcpy(&value, data, 2);
        return static_cast<double>(value);
    }
    if (type == "ushort" || type == "uint16") {
        std::uint16_t value;
        std::memcpy(&value, data, 2);
        return static_cast<double>(value);
    }
    if (type == "int" || type == "int32") {
        std::int32_t value;
        std::memcpy(&value, data, 4);
        return static_cast<double>(value);
    }
    if (type == "uint" || type == "uint32") {
        std::uint32_t value;
        std::memcpy(&value, data, 4);
        return static_cast<double>(value);
    }
    if (type == "float" || type == "float32") {
        float value;
        std::memcpy(&value, data, 4);
        return static_cast<double>(value);
    }
    if (type == "double" || type == "float64") {
        double value;
        std::memcpy(&value, data, 8);
        return value;
    }
    std::uint64_t value;
    std::memcpy(&value, data, 8);
    return static_cast<double>(value);
}

Mesh read_ply(const fs::path& path, const std::vector<unsigned char>& data) {
    const std::string header_limit = "end_header";
    std::size_t header_end = std::string::npos;
    std::size_t body_start = 0;
    for (std::size_t index = 0; index + header_limit.size() < data.size(); ++index) {
        if (std::memcmp(data.data() + index, header_limit.data(),
                        header_limit.size()) == 0) {
            header_end = index;
            body_start = index + header_limit.size();
            while (body_start < data.size() &&
                   (data[body_start] == '\r' || data[body_start] == '\n')) {
                ++body_start;
            }
            break;
        }
    }
    if (header_end == std::string::npos) {
        throw std::runtime_error("PLY header is missing end_header");
    }
    const std::string header(
        data.begin(), data.begin() + static_cast<std::ptrdiff_t>(header_end));
    std::vector<std::string> lines;
    std::size_t line_start = 0;
    while (line_start < header.size()) {
        std::size_t line_end = header.find('\n', line_start);
        if (line_end == std::string::npos) {
            line_end = header.size();
        }
        std::string line = header.substr(line_start, line_end - line_start);
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        lines.push_back(line);
        line_start = line_end + 1;
    }
    std::string format;
    std::size_t vertex_count = 0;
    std::size_t face_count = 0;
    std::vector<PlyProperty> vertex_properties;
    std::string face_index_type;
    std::string face_count_type;
    bool in_vertex = false;
    bool in_face = false;
    for (const std::string& line : lines) {
        std::vector<std::string> tokens;
        std::size_t start = 0;
        while (start < line.size()) {
            std::size_t stop = line.find(' ', start);
            if (stop == std::string::npos) {
                stop = line.size();
            }
            if (stop > start) {
                tokens.push_back(line.substr(start, stop - start));
            }
            start = stop + 1;
        }
        if (tokens.empty()) {
            continue;
        }
        if (tokens[0] == "format" && tokens.size() >= 2) {
            format = tokens[1];
        } else if (tokens[0] == "element" && tokens.size() >= 3) {
            in_vertex = tokens[1] == "vertex";
            in_face = tokens[1] == "face";
            const std::size_t count = std::stoull(tokens[2]);
            if (in_vertex) {
                vertex_count = count;
            } else if (in_face) {
                face_count = count;
            }
        } else if (tokens[0] == "property" && in_vertex && tokens.size() >= 3) {
            vertex_properties.push_back({tokens[2], tokens[1]});
        } else if (tokens[0] == "property" && in_face && tokens.size() >= 5 &&
                   tokens[1] == "list") {
            face_count_type = tokens[2];
            face_index_type = tokens[3];
        }
    }
    if (vertex_count == 0 || face_count == 0) {
        throw std::runtime_error("PLY must contain vertices and faces");
    }

    Mesh mesh;
    mesh.vertices.resize(vertex_count);
    mesh.faces.reserve(face_count);
    if (format == "ascii") {
        std::size_t cursor = body_start;
        auto next_token = [&]() {
            while (cursor < data.size() &&
                   std::isspace(static_cast<unsigned char>(data[cursor]))) {
                ++cursor;
            }
            const std::size_t start = cursor;
            while (cursor < data.size() &&
                   !std::isspace(static_cast<unsigned char>(data[cursor]))) {
                ++cursor;
            }
            return std::string(data.begin() + static_cast<std::ptrdiff_t>(start),
                               data.begin() + static_cast<std::ptrdiff_t>(cursor));
        };
        for (std::size_t index = 0; index < vertex_count; ++index) {
            for (const PlyProperty& property : vertex_properties) {
                const double value = std::stod(next_token());
                if (property.name == "x") {
                    mesh.vertices[index].x = value;
                } else if (property.name == "y") {
                    mesh.vertices[index].y = value;
                } else if (property.name == "z") {
                    mesh.vertices[index].z = value;
                }
            }
        }
        for (std::size_t index = 0; index < face_count; ++index) {
            const std::size_t count = std::stoull(next_token());
            std::vector<int> indices(count);
            for (std::size_t corner = 0; corner < count; ++corner) {
                indices[corner] = static_cast<int>(std::stoll(next_token()));
            }
            for (std::size_t corner = 2; corner < count; ++corner) {
                mesh.faces.push_back({indices[0], indices[corner - 1],
                                      indices[corner]});
            }
        }
        return mesh;
    }
    if (format != "binary_little_endian") {
        throw std::runtime_error("Unsupported PLY format: " + format);
    }
    std::size_t stride = 0;
    std::size_t x_offset = 0, y_offset = 0, z_offset = 0;
    std::string x_type = "float", y_type = "float", z_type = "float";
    for (const PlyProperty& property : vertex_properties) {
        if (property.name == "x") {
            x_offset = stride;
            x_type = property.type;
        } else if (property.name == "y") {
            y_offset = stride;
            y_type = property.type;
        } else if (property.name == "z") {
            z_offset = stride;
            z_type = property.type;
        }
        stride += ply_type_size(property.type);
    }
    const unsigned char* cursor = data.data() + body_start;
    for (std::size_t index = 0; index < vertex_count; ++index) {
        mesh.vertices[index].x =
            ply_read_scalar(cursor + x_offset, x_type);
        mesh.vertices[index].y =
            ply_read_scalar(cursor + y_offset, y_type);
        mesh.vertices[index].z =
            ply_read_scalar(cursor + z_offset, z_type);
        cursor += stride;
    }
    for (std::size_t index = 0; index < face_count; ++index) {
        const std::size_t count = static_cast<std::size_t>(
            ply_read_scalar(cursor, face_count_type.empty() ? "uchar"
                                                            : face_count_type));
        cursor += ply_type_size(face_count_type.empty() ? "uchar"
                                                        : face_count_type);
        std::vector<int> indices(count);
        for (std::size_t corner = 0; corner < count; ++corner) {
            indices[corner] = static_cast<int>(
                ply_read_scalar(cursor, face_index_type.empty() ? "int"
                                                                : face_index_type));
            cursor += ply_type_size(face_index_type.empty() ? "int"
                                                            : face_index_type);
        }
        for (std::size_t corner = 2; corner < count; ++corner) {
            mesh.faces.push_back({indices[0], indices[corner - 1],
                                  indices[corner]});
        }
    }
    return mesh;
}

Mesh read_mesh(const fs::path& path) {
    const std::string extension = to_lower(path.extension().string());
    const std::vector<unsigned char> data = read_file(path);
    Mesh mesh = extension == ".ply" ? read_ply(path, data)
                                    : read_stl(path, data);
    if (mesh.vertices.empty() || mesh.faces.empty()) {
        throw std::runtime_error("Mesh has no triangles");
    }
    return mesh;
}

Vec3 cross(const Vec3& a, const Vec3& b) {
    return Vec3{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z,
                a.x * b.y - a.y * b.x};
}

Vec3 subtract(const Vec3& a, const Vec3& b) {
    return Vec3{a.x - b.x, a.y - b.y, a.z - b.z};
}

double length(const Vec3& v) {
    return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

double triangle_area(const Mesh& mesh, int face) {
    const Vec3& a = mesh.vertices[mesh.faces[face][0]];
    const Vec3& b = mesh.vertices[mesh.faces[face][1]];
    const Vec3& c = mesh.vertices[mesh.faces[face][2]];
    return 0.5 * length(cross(subtract(b, a), subtract(c, a)));
}

// SplitMix64: small deterministic PRNG so the C++ build keeps the i.i.d.
// uniform sampling the model was trained with (no external RNG dependency).
class SplitMix64 {
  public:
    explicit SplitMix64(std::uint64_t seed) : state_(seed) {}

    std::uint64_t next() {
        std::uint64_t z = (state_ += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }

    double uniform() {
        return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
    }

  private:
    std::uint64_t state_;
};

struct Sample {
    std::vector<float> points;   // point_count * 6 (xyz + normal)
    std::vector<float> mask;     // point_count
    std::vector<int> faces;      // point_count
    int mask_points = 0;
};

Sample sample_surface(const Mesh& mesh, const std::vector<int>& protected_faces,
                      long long seed) {
    const std::size_t face_count = mesh.faces.size();
    std::vector<double> areas(face_count);
    std::vector<int> valid_faces;
    valid_faces.reserve(face_count);
    double total_area = 0.0;
    for (std::size_t index = 0; index < face_count; ++index) {
        const double area = triangle_area(mesh, static_cast<int>(index));
        areas[index] = area;
        if (area > 1e-14) {
            valid_faces.push_back(static_cast<int>(index));
            total_area += area;
        }
    }
    if (valid_faces.empty() || total_area <= 0.0) {
        throw std::runtime_error("Mesh contains no nondegenerate triangles");
    }
    std::vector<double> cumulative(valid_faces.size());
    double running = 0.0;
    for (std::size_t index = 0; index < valid_faces.size(); ++index) {
        running += areas[valid_faces[index]] / total_area;
        cumulative[index] = running;
    }
    cumulative.back() = 1.0;

    Sample sample;
    sample.points.assign(static_cast<std::size_t>(kPointCount) * 6, 0.0f);
    sample.mask.assign(kPointCount, 0.0f);
    sample.faces.resize(kPointCount);

    SplitMix64 rng(static_cast<std::uint64_t>(seed));
    for (int index = 0; index < kPointCount; ++index) {
        const double h_face = rng.uniform();
        double u = rng.uniform();
        double v = rng.uniform();
        if (u + v > 1.0) {
            u = 1.0 - u;
            v = 1.0 - v;
        }
        const auto position =
            std::upper_bound(cumulative.begin(), cumulative.end(), h_face);
        const std::size_t slot = std::min<std::size_t>(
            static_cast<std::size_t>(position - cumulative.begin()),
            valid_faces.size() - 1);
        const int face = valid_faces[slot];
        const Vec3& a = mesh.vertices[mesh.faces[face][0]];
        const Vec3& b = mesh.vertices[mesh.faces[face][1]];
        const Vec3& c = mesh.vertices[mesh.faces[face][2]];
        Vec3 point{a.x + u * (b.x - a.x) + v * (c.x - a.x),
                   a.y + u * (b.y - a.y) + v * (c.y - a.y),
                   a.z + u * (b.z - a.z) + v * (c.z - a.z)};
        Vec3 normal = cross(subtract(b, a), subtract(c, a));
        const double normal_length = length(normal);
        if (normal_length > 1e-14) {
            normal.x /= normal_length;
            normal.y /= normal_length;
            normal.z /= normal_length;
        } else {
            normal = Vec3{0.0, 0.0, 1.0};
        }
        const std::size_t base = static_cast<std::size_t>(index) * 6;
        sample.points[base + 0] = static_cast<float>(point.x);
        sample.points[base + 1] = static_cast<float>(point.y);
        sample.points[base + 2] = static_cast<float>(point.z);
        sample.points[base + 3] = static_cast<float>(normal.x);
        sample.points[base + 4] = static_cast<float>(normal.y);
        sample.points[base + 5] = static_cast<float>(normal.z);
        sample.faces[index] = face;
    }

    std::vector<unsigned char> protected_lookup(face_count, 0);
    for (int face : protected_faces) {
        protected_lookup[face] = 1;
    }
    std::vector<unsigned char> selected(kPointCount, 0);
    int mask_points = 0;
    for (int index = 0; index < kPointCount; ++index) {
        if (protected_lookup[static_cast<std::size_t>(sample.faces[index])]) {
            selected[index] = 1;
            ++mask_points;
        }
    }
    if (!protected_faces.empty() && mask_points < 16) {
        std::vector<Vec3> targets;
        targets.reserve(protected_faces.size());
        for (int face : protected_faces) {
            const Vec3& a = mesh.vertices[mesh.faces[face][0]];
            const Vec3& b = mesh.vertices[mesh.faces[face][1]];
            const Vec3& c = mesh.vertices[mesh.faces[face][2]];
            targets.push_back(Vec3{(a.x + b.x + c.x) / 3.0,
                                   (a.y + b.y + c.y) / 3.0,
                                   (a.z + b.z + c.z) / 3.0});
        }
        if (targets.size() < 16) {
            targets.clear();
            for (int face : protected_faces) {
                for (int corner = 0; corner < 3; ++corner) {
                    targets.push_back(mesh.vertices[mesh.faces[face][corner]]);
                }
            }
        }
        for (const Vec3& target : targets) {
            int best = -1;
            double best_distance = 1e300;
            for (int index = 0; index < kPointCount; ++index) {
                const float* point = &sample.points[static_cast<std::size_t>(index) * 6];
                const double dx = static_cast<double>(point[0]) - target.x;
                const double dy = static_cast<double>(point[1]) - target.y;
                const double dz = static_cast<double>(point[2]) - target.z;
                const double distance = dx * dx + dy * dy + dz * dz;
                if (distance < best_distance) {
                    best_distance = distance;
                    best = index;
                }
            }
            if (best >= 0 && !selected[best]) {
                selected[best] = 1;
                ++mask_points;
                if (mask_points >= 16) {
                    break;
                }
            }
        }
    }
    for (int index = 0; index < kPointCount; ++index) {
        sample.mask[index] = selected[index] ? 1.0f : 0.0f;
    }
    sample.mask_points = mask_points;
    return sample;
}

std::vector<int> read_query(const fs::path& path) {
    nlohmann::json document;
    std::ifstream stream(path);
    if (!stream) {
        throw std::runtime_error("Cannot open query: " + to_utf8(path.wstring()));
    }
    stream >> document;
    const nlohmann::json* block = &document;
    if (document.contains("query")) {
        block = &document["query"];
    }
    if (block->is_object() && block->contains("no_support")) {
        block = &(*block)["no_support"];
    }
    std::vector<int> faces;
    if (block->is_object() && block->contains("face_indices")) {
        for (const auto& value : (*block)["face_indices"]) {
            faces.push_back(value.get<int>());
        }
    } else if (document.contains("protected_face_indices")) {
        for (const auto& value : document["protected_face_indices"]) {
            faces.push_back(value.get<int>());
        }
    } else {
        throw std::runtime_error("query JSON must provide no_support.face_indices");
    }
    std::sort(faces.begin(), faces.end());
    faces.erase(std::unique(faces.begin(), faces.end()), faces.end());
    return faces;
}

std::string sha256_file(const fs::path& path) {
    BCRYPT_ALG_HANDLE algorithm = nullptr;
    if (BCryptOpenAlgorithmProvider(&algorithm, BCRYPT_SHA256_ALGORITHM, nullptr, 0) < 0) {
        throw std::runtime_error("BCryptOpenAlgorithmProvider failed");
    }
    BCRYPT_HASH_HANDLE hash = nullptr;
    BCryptCreateHash(algorithm, &hash, nullptr, 0, nullptr, 0, 0);
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        BCryptDestroyHash(hash);
        BCryptCloseAlgorithmProvider(algorithm, 0);
        throw std::runtime_error("Cannot open model: " + to_utf8(path.wstring()));
    }
    std::vector<char> buffer(1 << 20);
    while (stream) {
        stream.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const std::streamsize read = stream.gcount();
        if (read > 0) {
            BCryptHashData(hash, reinterpret_cast<PUCHAR>(buffer.data()),
                           static_cast<ULONG>(read), 0);
        }
    }
    unsigned char digest[32];
    BCryptFinishHash(hash, digest, 32, 0);
    BCryptDestroyHash(hash);
    BCryptCloseAlgorithmProvider(algorithm, 0);
    static const char* hex = "0123456789abcdef";
    std::string result;
    result.reserve(64);
    for (unsigned char byte : digest) {
        result.push_back(hex[byte >> 4]);
        result.push_back(hex[byte & 0x0F]);
    }
    return result;
}

Args parse_args(int argc, wchar_t** argv) {
    Args args;
    for (int index = 1; index < argc; ++index) {
        const std::string flag = to_utf8(argv[index]);
        auto next = [&]() -> std::wstring {
            if (index + 1 >= argc) {
                throw std::runtime_error("missing value for " + flag);
            }
            return argv[++index];
        };
        if (flag == "--mesh") {
            args.mesh = fs::path(next());
        } else if (flag == "--query") {
            args.query = fs::path(next());
        } else if (flag == "--output-dir") {
            args.output_dir = fs::path(next());
        } else if (flag == "--model") {
            args.model = fs::path(next());
        } else if (flag == "--rules") {
            args.rules = fs::path(next());
        } else if (flag == "--top-k") {
            args.top_k = std::stoi(next());
        } else if (flag == "--threshold") {
            args.threshold = std::stod(next());
            args.has_threshold = true;
        } else if (flag == "--seed") {
            args.seed = std::stoll(next());
        } else if (flag == "--material") {
            args.material = to_utf8(next());
        } else if (flag == "--process-mode") {
            args.mode = to_utf8(next());
        } else if (flag == "--help" || flag == "-h") {
            std::cout << "FastPose_Type1 --mesh <stl|ply> --query <json> "
                         "--output-dir <dir> --model <onnx>\n";
            std::exit(0);
        } else {
            throw std::runtime_error("unknown argument: " + flag);
        }
    }
    if (args.mesh.empty() || args.query.empty() || args.output_dir.empty() ||
        args.model.empty()) {
        throw std::runtime_error(
            "--mesh, --query, --output-dir and --model are required");
    }
    return args;
}

double default_angle(const std::string& material, const std::string& mode) {
    if (material == "316L") {
        return mode == "am_build" ? 40.0 : 55.0;
    }
    if (material == "TC4") {
        return mode == "am_build" ? 25.0 : 40.0;
    }
    return mode == "am_build" ? 35.0 : 45.0;  // AlSi10Mg
}

}  // namespace

int wmain(int argc, wchar_t** argv) {
    Args args;
    try {
        args = parse_args(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 2;
    }

    try {
        const Mesh mesh = read_mesh(args.mesh);
        const std::vector<int> protected_faces = read_query(args.query);
        for (int face : protected_faces) {
            if (face < 0 || face >= static_cast<int>(mesh.faces.size())) {
                throw std::runtime_error("query face index is outside the mesh");
            }
        }
        Sample sample = sample_surface(mesh, protected_faces, args.seed);

        Ort::Env environment(ORT_LOGGING_LEVEL_WARNING, "FastPose");
        Ort::SessionOptions options;
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        options.SetIntraOpNumThreads(4);
        const fs::path model_path = fs::absolute(args.model);
        Ort::Session session(environment, model_path.c_str(), options);

        Ort::AllocatorWithDefaultOptions allocator;
        Ort::ModelMetadata metadata = session.GetModelMetadata();
        std::unordered_map<std::string, std::string> metadata_map;
        for (const auto& key : metadata.GetCustomMetadataMapKeysAllocated(allocator)) {
            const std::string name = key.get();
            metadata_map[name] =
                metadata.LookupCustomMetadataMapAllocated(name.c_str(), allocator).get();
        }
        const int point_count =
            std::stoi(metadata_map.count("point_count") ? metadata_map["point_count"]
                                                        : "4096");
        const int direction_count =
            std::stoi(metadata_map.count("direction_count")
                          ? metadata_map["direction_count"]
                          : "256");
        double threshold = metadata_map.count("threshold")
                               ? std::stod(metadata_map["threshold"])
                               : 0.5;
        if (args.has_threshold) {
            threshold = args.threshold;
        }
        if (point_count != kPointCount) {
            throw std::runtime_error("Model expects an unsupported point count");
        }

        std::array<int64_t, 3> point_shape{1, kPointCount, 6};
        std::array<int64_t, 3> mask_shape{1, kPointCount, 1};
        Ort::MemoryInfo memory =
            Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value point_tensor = Ort::Value::CreateTensor<float>(
            memory, sample.points.data(), sample.points.size(),
            point_shape.data(), point_shape.size());
        Ort::Value mask_tensor = Ort::Value::CreateTensor<float>(
            memory, sample.mask.data(), sample.mask.size(),
            mask_shape.data(), mask_shape.size());
        const char* input_names[] = {"points", "query_mask"};
        const char* output_names[] = {"area_scores", "violation_probabilities",
                                      "directions"};
        std::vector<Ort::Value> inputs;
        inputs.push_back(std::move(point_tensor));
        inputs.push_back(std::move(mask_tensor));
        std::vector<Ort::Value> outputs = session.Run(
            Ort::RunOptions{nullptr}, input_names, inputs.data(), inputs.size(),
            output_names, 3);
        const float* area_scores = outputs[0].GetTensorData<float>();
        const float* probabilities = outputs[1].GetTensorData<float>();
        const float* directions = outputs[2].GetTensorData<float>();

        std::vector<int> order(direction_count);
        std::iota(order.begin(), order.end(), 0);
        std::vector<int> feasible;
        std::vector<int> infeasible;
        for (int index = 0; index < direction_count; ++index) {
            (probabilities[index] <= threshold ? feasible : infeasible)
                .push_back(index);
        }
        std::stable_sort(feasible.begin(), feasible.end(), [&](int left, int right) {
            return area_scores[left] > area_scores[right];
        });
        std::stable_sort(infeasible.begin(), infeasible.end(),
                         [&](int left, int right) {
                             if (probabilities[left] != probabilities[right]) {
                                 return probabilities[left] < probabilities[right];
                             }
                             return area_scores[left] > area_scores[right];
                         });
        order.assign(feasible.begin(), feasible.end());
        order.insert(order.end(), infeasible.begin(), infeasible.end());

        const std::string mesh_name = args.mesh.stem().string();
        std::ifstream query_stream(args.query);
        nlohmann::json query_document;
        query_stream >> query_document;
        const nlohmann::json* query_block = &query_document;
        if (query_document.contains("query")) {
            query_block = &query_document["query"];
        }
        const std::string query_id =
            query_block->is_object() && query_block->contains("query_id")
                ? (*query_block)["query_id"].get<std::string>()
                : "user_query";
        const std::string query_text =
            query_block->is_object() && query_block->contains("query_text")
                ? (*query_block)["query_text"].get<std::string>()
                : "Protect selected faces from support.";

        double selected_area = 0.0;
        for (int face : protected_faces) {
            selected_area += triangle_area(mesh, face);
        }

        ordered_json conditioned;
        conditioned["threshold"] = threshold;
        conditioned["has_predicted_feasible"] = !feasible.empty();
        conditioned["predicted_feasible_direction_count"] =
            static_cast<int>(feasible.size());
        conditioned["top1_direction_index"] = order.empty() ? -1 : order.front();
        ordered_json top1_vector = ordered_json::array();
        if (!order.empty()) {
            for (int axis = 0; axis < 3; ++axis) {
                top1_vector.push_back(
                    static_cast<double>(directions[order.front() * 3 + axis]));
            }
        }
        conditioned["top1_build_up"] = top1_vector;
        ordered_json direction_indices = ordered_json::array();
        ordered_json direction_vectors = ordered_json::array();
        ordered_json scores = ordered_json::array();
        ordered_json violation = ordered_json::array();
        for (int index : order) {
            direction_indices.push_back(index);
            ordered_json vector = ordered_json::array();
            for (int axis = 0; axis < 3; ++axis) {
                vector.push_back(
                    static_cast<double>(directions[index * 3 + axis]));
            }
            direction_vectors.push_back(vector);
            scores.push_back(static_cast<double>(area_scores[index]));
            violation.push_back(static_cast<double>(probabilities[index]));
        }
        conditioned["direction_indices"] = direction_indices;
        conditioned["directions"] = direction_vectors;
        conditioned["score"] = scores;
        conditioned["predicted_violation_probability"] = violation;

        ordered_json metadata_json = ordered_json::object();
        for (const auto& entry : metadata_map) {
            metadata_json[entry.first] = entry.second;
        }
        const std::string model_path_utf8 = to_utf8(model_path.wstring());
        ordered_json root;
        root["schema_version"] = 1;
        root["status"] = "ok";
        root["case_id"] = mesh_name + "__" + query_id;
        root["job_id"] = mesh_name;
        root["query_id"] = query_id;
        root["query_text"] = query_text;
        root["input"] = {
            {"mesh", to_utf8(fs::absolute(args.mesh).wstring())},
            {"query", to_utf8(fs::absolute(args.query).wstring())},
            {"triangle_count", static_cast<int>(mesh.faces.size())},
            {"selected_face_count", static_cast<int>(protected_faces.size())},
            {"selected_area_mm2", selected_area},
            {"point_count", point_count},
            {"query_mask_point_count", sample.mask_points},
            {"seed", args.seed},
        };
        root["model"] = {
            {"path", model_path_utf8},
            {"sha256", sha256_file(model_path)},
            {"version",
             metadata_map.count("model_version") ? metadata_map["model_version"]
                                                 : "weights-v1"},
            {"checkpoint_config_name",
             metadata_map.count("checkpoint_config_name")
                 ? metadata_map["checkpoint_config_name"]
                 : ""},
            {"checkpoint_sha256",
             metadata_map.count("checkpoint_sha256")
                 ? metadata_map["checkpoint_sha256"]
                 : ""},
            {"metadata", metadata_json},
        };
        root["direction_set"] = {
            {"version",
             metadata_map.count("direction_set_version")
                 ? metadata_map["direction_set_version"]
                 : "directions-v1"},
            {"count", direction_count},
            {"sha256", metadata_map.count("direction_set_sha256")
                           ? metadata_map["direction_set_sha256"]
                           : ""},
        };
        root["process"] = {
            {"material", args.material},
            {"mode", args.mode},
            {"self_support_angle_threshold_deg",
             default_angle(args.material, args.mode)},
            {"verification", "none_forward_only"},
        };
        root["conditioned"] = conditioned;
        root["panels"] = {{"conditioned", conditioned}};
        root["recommended"] = nullptr;
        root["limitations"] = ordered_json::array(
            {"forward-only build: no deterministic protected-face support-source "
             "verification, no projected support-area scoring",
             "candidate directions are discrete; the output is not a continuous "
             "orientation regression"});

        const fs::path output_dir = fs::absolute(args.output_dir);
        fs::create_directories(output_dir);
        std::ofstream result_file(output_dir / "result.json");
        result_file << root.dump(2);

        ordered_json echo;
        echo["query_id"] = query_id;
        echo["query_text"] = query_text;
        echo["no_support"]["face_indices"] = protected_faces;
        std::ofstream query_file(output_dir / "query.json");
        query_file << echo.dump(2);

        std::cout << ordered_json{{"status", "ok"},
                                  {"output", to_utf8((output_dir / "result.json").wstring())},
                                  {"top1_direction_index", order.empty() ? -1 : order.front()},
                                  {"recommended_direction_index", nullptr}}
                         .dump()
                  << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        try {
            const fs::path output_dir = fs::absolute(args.output_dir);
            fs::create_directories(output_dir);
            ordered_json failure;
            failure["schema_version"] = 1;
            failure["status"] = "error";
            failure["error"] = {{"type", "RuntimeError"}, {"message", error.what()}};
            std::ofstream error_file(output_dir / "result.json");
            error_file << failure.dump(2);
        } catch (...) {
        }
        return 1;
    }
}
