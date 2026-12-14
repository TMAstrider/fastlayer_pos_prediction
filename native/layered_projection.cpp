// Layered support-projection rasterizer.
//
// Semantics mirror tools/layered_support_projection.py:
//   * pixel centres are the occupancy samples, grid anchored at the origin;
//   * each triangle contributes (row, column, height) records for every cell
//     its row intervals cover;
//   * records are sorted by (row, column, height);
//   * within one cell, a new layer starts when the height jumps by more than
//     ``layer_gap``;
//   * area = sum(layer_count per cell) * cell_area.
//
// The native path only computes the two scalars (layered and protected cell
// counts). Callers that need the full grid still use the NumPy path.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#ifdef _WIN32
#define FASTPOSE_EXPORT extern "C" __declspec(dllexport)
#else
#define FASTPOSE_EXPORT extern "C"
#endif

namespace {

constexpr double kTolerance = 1e-10;

struct CellEvent {
    std::int64_t row;
    std::int64_t col;
    double height;
    std::int32_t protected_flag;
};

}  // namespace

// triangles: triangle_count * 9 doubles (x0,y0,z0, x1,y1,z1, x2,y2,z2)
// protected_flags: triangle_count bytes (0/1)
// Returns the number of cell layers; writes protected layers to
// *protected_layers and the number of distinct cells to *cell_count.
FASTPOSE_EXPORT std::int64_t layered_projection(
    const double* triangles,
    std::int64_t triangle_count,
    const unsigned char* protected_flags,
    double cell_size,
    double layer_gap,
    std::int64_t* protected_layers,
    std::int64_t* cell_count) {
    if (triangles == nullptr || protected_layers == nullptr ||
        cell_count == nullptr || triangle_count <= 0 ||
        !(cell_size > 0.0) || layer_gap < 0.0) {
        if (protected_layers) *protected_layers = 0;
        if (cell_count) *cell_count = 0;
        return 0;
    }

    std::vector<CellEvent> events;
    events.reserve(static_cast<std::size_t>(triangle_count) * 8);

    double min_xy[2] = {0.0, 0.0};
    double max_xy[2] = {0.0, 0.0};
    bool have_bounds = false;
    for (std::int64_t index = 0; index < triangle_count; ++index) {
        const double* p = triangles + index * 9;
        for (int v = 0; v < 3; ++v) {
            const double x = p[v * 3];
            const double y = p[v * 3 + 1];
            if (!have_bounds) {
                min_xy[0] = max_xy[0] = x;
                min_xy[1] = max_xy[1] = y;
                have_bounds = true;
            } else {
                min_xy[0] = std::min(min_xy[0], x);
                max_xy[0] = std::max(max_xy[0], x);
                min_xy[1] = std::min(min_xy[1], y);
                max_xy[1] = std::max(max_xy[1], y);
            }
        }
    }
    const std::int64_t min_cell_x =
        static_cast<std::int64_t>(std::floor(min_xy[0] / cell_size));
    const std::int64_t min_cell_y =
        static_cast<std::int64_t>(std::floor(min_xy[1] / cell_size));
    const std::int64_t max_cell_x =
        static_cast<std::int64_t>(std::floor(max_xy[0] / cell_size));
    const std::int64_t max_cell_y =
        static_cast<std::int64_t>(std::floor(max_xy[1] / cell_size));

    const double cell = cell_size;
    for (std::int64_t index = 0; index < triangle_count; ++index) {
        const double* p = triangles + index * 9;
        const double ax = p[0], ay = p[1];
        const double bx = p[3], by = p[4];
        const double cx = p[6], cy = p[7];
        const double height = (p[2] + p[5] + p[8]) / 3.0;
        const std::int32_t is_protected =
            protected_flags ? static_cast<std::int32_t>(protected_flags[index]) : 0;

        const double cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        if (!(std::fabs(cross) > 1e-12)) {
            continue;
        }

        const double y_min = std::min(ay, std::min(by, cy));
        const double y_max = std::max(ay, std::max(by, cy));
        std::int64_t row_start = static_cast<std::int64_t>(
            std::ceil(y_min / cell - 0.5 - kTolerance));
        std::int64_t row_end = static_cast<std::int64_t>(
            std::floor(y_max / cell - 0.5 + kTolerance));
        row_start = std::max(row_start, min_cell_y);
        row_end = std::min(row_end, max_cell_y);
        if (row_start > row_end) {
            continue;
        }

        for (std::int64_t row = row_start; row <= row_end; ++row) {
            const double y = (static_cast<double>(row) + 0.5) * cell;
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
                std::ceil(x_lower / cell - 0.5 - kTolerance));
            std::int64_t column_end = static_cast<std::int64_t>(
                std::floor(x_upper / cell - 0.5 + kTolerance));
            column_start = std::max(column_start, min_cell_x);
            column_end = std::min(column_end, max_cell_x);
            if (column_start > column_end) {
                continue;
            }
            for (std::int64_t col = column_start; col <= column_end; ++col) {
                events.push_back(
                    CellEvent{row, col, height, is_protected});
            }
        }
    }

    if (events.empty()) {
        *protected_layers = 0;
        *cell_count = 0;
        return 0;
    }

    std::sort(events.begin(), events.end(),
              [](const CellEvent& a, const CellEvent& b) {
                  if (a.row != b.row) return a.row < b.row;
                  if (a.col != b.col) return a.col < b.col;
                  if (a.height != b.height) return a.height < b.height;
                  return a.protected_flag < b.protected_flag;
              });

    std::int64_t total_layers = 0;
    std::int64_t total_protected = 0;
    std::int64_t cells = 0;
    std::int64_t index = 0;
    const std::int64_t event_count = static_cast<std::int64_t>(events.size());
    while (index < event_count) {
        const std::int64_t row = events[index].row;
        const std::int64_t col = events[index].col;
        std::int64_t stop = index + 1;
        while (stop < event_count && events[stop].row == row &&
               events[stop].col == col) {
            ++stop;
        }
        ++cells;
        std::int64_t layer_start = index;
        for (std::int64_t cursor = index + 1; cursor <= stop; ++cursor) {
            const bool new_layer =
                cursor == stop ||
                events[cursor].height - events[cursor - 1].height > layer_gap;
            if (new_layer) {
                ++total_layers;
                for (std::int64_t scan = layer_start; scan < cursor; ++scan) {
                    if (events[scan].protected_flag) {
                        ++total_protected;
                        break;
                    }
                }
                layer_start = cursor;
            }
        }
        index = stop;
    }

    *protected_layers = total_protected;
    *cell_count = cells;
    return total_layers;
}
