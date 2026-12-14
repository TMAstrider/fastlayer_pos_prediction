import unittest

import numpy as np

from tools.layered_support_projection import (
    evaluate_layered_support_projection,
    layered_projection_area,
    layered_projection_areas_multi,
)


def limits():
    return {
        "self_support_angle_threshold_deg": 45.0,
        "horizontal_hole_diameter_threshold_mm": 6.0,
        "overhang_bridge_span_threshold_mm": 2.0,
        "overhang_boss_size_threshold_mm": 1.0,
    }


def square_plate(z: float, size: float = 40.0):
    half = size / 2
    vertices = np.array([
        [-half, -half, z], [half, -half, z], [half, half, z], [-half, half, z],
    ], dtype=float)
    # Downward-facing square: normal is -Z.
    # Clockwise when viewed from +Z, so the face normal points down.
    faces = np.array([[0, 2, 1], [0, 3, 2]], dtype=int)
    return vertices, faces


def stacked_plates(heights, size: float = 40.0):
    vertex_parts = []
    face_parts = []
    offset = 0
    for z in heights:
        vertices, faces = square_plate(z, size)
        face_parts.append(faces + offset)
        vertex_parts.append(vertices)
        offset += len(vertices)
    return np.concatenate(vertex_parts), np.concatenate(face_parts)


class LayeredSupportProjectionTests(unittest.TestCase):
    def test_single_layer_matches_union(self):
        triangles = np.array([
            [[-20.0, -20.0, 1.0], [20.0, -20.0, 1.0], [20.0, 20.0, 1.0]],
            [[-20.0, -20.0, 1.0], [20.0, 20.0, 1.0], [-20.0, 20.0, 1.0]],
        ])
        result = layered_projection_area(
            triangles, np.array([0, 1]), cell_size_mm=2.0
        )
        self.assertAlmostEqual(result.area_mm2, 1600.0, delta=4.0)
        self.assertAlmostEqual(result.union_area_mm2, result.area_mm2, places=6)

    def test_three_stacked_plates_count_three_layers(self):
        triangles = np.array([
            [[-20.0, -20.0, 1.0], [20.0, -20.0, 1.0], [20.0, 20.0, 1.0]],
            [[-20.0, -20.0, 1.0], [20.0, 20.0, 1.0], [-20.0, 20.0, 1.0]],
            [[-20.0, -20.0, 11.0], [20.0, -20.0, 11.0], [20.0, 20.0, 11.0]],
            [[-20.0, -20.0, 11.0], [20.0, 20.0, 11.0], [-20.0, 20.0, 11.0]],
            [[-20.0, -20.0, 21.0], [20.0, -20.0, 21.0], [20.0, 20.0, 21.0]],
            [[-20.0, -20.0, 21.0], [20.0, 20.0, 21.0], [-20.0, 20.0, 21.0]],
        ])
        result = layered_projection_area(
            triangles, np.arange(6), cell_size_mm=2.0
        )
        self.assertAlmostEqual(result.area_mm2, 4800.0, delta=12.0)
        self.assertAlmostEqual(result.union_area_mm2, 1600.0, delta=4.0)
        self.assertAlmostEqual(result.layer_count / 400.0, 3.0, delta=0.05)

    def test_protected_area_counts_only_protected_layers(self):
        triangles = np.array([
            [[-20.0, -20.0, 1.0], [20.0, -20.0, 1.0], [20.0, 20.0, 1.0]],
            [[-20.0, -20.0, 1.0], [20.0, 20.0, 1.0], [-20.0, 20.0, 1.0]],
            [[-20.0, -20.0, 11.0], [20.0, -20.0, 11.0], [20.0, 20.0, 11.0]],
            [[-20.0, -20.0, 11.0], [20.0, 20.0, 11.0], [-20.0, 20.0, 11.0]],
        ])
        protected = np.array([True, True, False, False])
        result = layered_projection_area(
            triangles,
            np.arange(4),
            protected_face_mask=protected,
            cell_size_mm=2.0,
        )
        self.assertAlmostEqual(result.area_mm2, 3200.0, delta=8.0)
        self.assertAlmostEqual(
            result.protected_area_mm2, 1600.0, delta=4.0
        )

    def test_multi_query_protected_areas_share_one_rasterization(self):
        triangles = np.array([
            [[-20.0, -20.0, 1.0], [20.0, -20.0, 1.0], [20.0, 20.0, 1.0]],
            [[-20.0, -20.0, 1.0], [20.0, 20.0, 1.0], [-20.0, 20.0, 1.0]],
            [[-20.0, -20.0, 11.0], [20.0, -20.0, 11.0], [20.0, 20.0, 11.0]],
            [[-20.0, -20.0, 11.0], [20.0, 20.0, 11.0], [-20.0, 20.0, 11.0]],
        ])
        masks = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=bool)
        area, union, protected = layered_projection_areas_multi(
            triangles, np.arange(4), masks, cell_size_mm=2.0
        )
        self.assertAlmostEqual(area, 3200.0, delta=8.0)
        self.assertAlmostEqual(union, 1600.0, delta=4.0)
        self.assertEqual(len(protected), 2)
        for value in protected:
            self.assertAlmostEqual(value, 1600.0, delta=4.0)

    def test_evaluate_reports_protected_areas_for_query_groups(self):
        vertices, faces = stacked_plates([1.0, 11.0])
        result = evaluate_layered_support_projection(
            vertices,
            faces,
            limits(),
            protected_face_index_groups=[np.array([0, 1])],
            projection_grid_mm=2.0,
        )
        self.assertEqual(len(result["protected_areas"]), 1)
        self.assertAlmostEqual(
            result["protected_areas"][0], 1600.0, delta=4.0
        )

    def test_small_gap_merges_layers(self):
        triangles = np.array([
            [[-20.0, -20.0, 1.0], [20.0, -20.0, 1.0], [20.0, 20.0, 1.0]],
            [[-20.0, -20.0, 1.0], [20.0, 20.0, 1.0], [-20.0, 20.0, 1.0]],
            [[-20.0, -20.0, 1.3], [20.0, -20.0, 1.3], [20.0, 20.0, 1.3]],
            [[-20.0, -20.0, 1.3], [20.0, 20.0, 1.3], [-20.0, 20.0, 1.3]],
        ])
        result = layered_projection_area(
            triangles, np.arange(4), cell_size_mm=2.0, layer_gap_mm=0.5
        )
        self.assertAlmostEqual(result.area_mm2, 1600.0, delta=4.0)

    def test_evaluate_layered_support_projection_reports_layers(self):
        vertices, faces = stacked_plates([1.0, 11.0, 21.0])
        result = evaluate_layered_support_projection(
            vertices, faces, limits(), projection_grid_mm=2.0
        )
        projection = result["report"]["projection"]
        self.assertGreater(projection["layer_count"], 800)
        self.assertLess(projection["layer_count"], 1600)
        self.assertAlmostEqual(
            projection["layered_area_mm2"] / projection["union_area_mm2"],
            3.0,
            delta=0.05,
        )


if __name__ == "__main__":
    unittest.main()
