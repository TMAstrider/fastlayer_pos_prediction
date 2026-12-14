// Projected-union rasterizer used by tools/support_area_scoring.py.
//
// Semantics mirror the NumPy implementation exactly:
//   * pixel centres are the occupancy samples;
//   * the grid is anchored at the coordinate origin;
//   * rows/columns use the same ceil/floor formulas with a 1e-10 tolerance;
//   * intervals are merged per row, so overlaps count once.
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#ifdef _WIN32
#define FASTPOSE_EXPORT extern "C" __declspec(dllexport)
#else
#define FASTPOSE_EXPORT extern "C"
#endif

namespace {

constexpr double kTolerance = 1e-10;

}  // namespace

// triangles: triangle_count * 6 doubles (x0,y0, x1,y1, x2,y2)
// mask:      height * width bytes, row-major, zeroed by the caller
// returns the number of covered cells
FASTPOSE_EXPORT std::int64_t raster_union(
    const double* triangles,
    std::int64_t triangle_count,
    double cell_size,
    std::int64_t min_cell_x,
    std::int64_t min_cell_y,
    std::int64_t width,
    std::int64_t height,
    unsigned char* mask) {
    if (triangles == nullptr || mask == nullptr || triangle_count <= 0 ||
        width <= 0 || height <= 0 || !(cell_size > 0.0)) {
        return 0;
    }

    const std::int64_t max_cell_x = min_cell_x + width - 1;
    const std::int64_t max_cell_y = min_cell_y + height - 1;
    // One extra column so an interval may end on the last cell: subtracting at
    // ``end + 1`` stays inside the row.
    const std::int64_t stride = width + 1;
    std::vector<std::int32_t> coverage(
        static_cast<std::size_t>(height) * static_cast<std::size_t>(stride), 0);

    for (std::int64_t index = 0; index < triangle_count; ++index) {
        const double* p = triangles + index * 6;
        const double ax = p[0], ay = p[1];
        const double bx = p[2], by = p[3];
        const double cx = p[4], cy = p[5];

        const double cross =
            (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        if (!(std::fabs(cross) > 1e-12)) {
            continue;
        }

        const double y_min = std::min(ay, std::min(by, cy));
        const double y_max = std::max(ay, std::max(by, cy));
        std::int64_t row_start = static_cast<std::int64_t>(
            std::ceil(y_min / cell_size - 0.5 - kTolerance));
        std::int64_t row_end = static_cast<std::int64_t>(
            std::floor(y_max / cell_size - 0.5 + kTolerance));
        if (row_start < min_cell_y) {
            row_start = min_cell_y;
        }
        if (row_end > max_cell_y) {
            row_end = max_cell_y;
        }
        if (row_start > row_end) {
            continue;
        }

        for (std::int64_t row = row_start; row <= row_end; ++row) {
            const double y = (static_cast<double>(row) + 0.5) * cell_size;
            double x_lower = std::numeric_limits<double>::infinity();
            double x_upper = -std::numeric_limits<double>::infinity();

            const auto visit_edge = [&](double x0, double y0, double x1,
                                        double y1) {
                const double delta_y = y1 - y0;
                if (!(std::fabs(delta_y) > kTolerance)) {
                    return;
                }
                const double low = std::min(y0, y1);
                const double high = std::max(y0, y1);
                if (y < low - kTolerance || y > high + kTolerance) {
                    return;
                }
                const double x = x0 + (y - y0) / delta_y * (x1 - x0);
                if (x < x_lower) {
                    x_lower = x;
                }
                if (x > x_upper) {
                    x_upper = x;
                }
            };
            visit_edge(ax, ay, bx, by);
            visit_edge(bx, by, cx, cy);
            visit_edge(cx, cy, ax, ay);

            if (!std::isfinite(x_lower) || !std::isfinite(x_upper)) {
                continue;
            }
            std::int64_t column_start = static_cast<std::int64_t>(
                std::ceil(x_lower / cell_size - 0.5 - kTolerance));
            std::int64_t column_end = static_cast<std::int64_t>(
                std::floor(x_upper / cell_size - 0.5 + kTolerance));
            if (column_start < min_cell_x) {
                column_start = min_cell_x;
            }
            if (column_end > max_cell_x) {
                column_end = max_cell_x;
            }
            if (column_start > column_end) {
                continue;
            }
            std::int32_t* row_diff =
                coverage.data() + (row - min_cell_y) * stride;
            ++row_diff[column_start - min_cell_x];
            --row_diff[column_end - min_cell_x + 1];
        }
    }

    std::int64_t covered = 0;
    for (std::int64_t row = 0; row < height; ++row) {
        const std::int32_t* row_diff = coverage.data() + row * stride;
        unsigned char* out = mask + row * width;
        std::int32_t running = 0;
        for (std::int64_t column = 0; column < width; ++column) {
            running += row_diff[column];
            if (running > 0) {
                out[column] = 1;
                ++covered;
            }
        }
    }
    return covered;
}
