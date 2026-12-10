import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.build_query_support_labels import (
    automatic_query_specs,
    build_query_support_labels,
    load_query_specs,
    source_only_source_faces_by_direction,
)
from tools.generate_simplified_supports import (
    annotation_masks,
    classify_overhang_faces,
    evaluate_supports,
    rotation_align_to_z,
    triangle_geometry,
)
from models.query_support_scoring import (
    hard_priority_ranking,
    point_query_mask,
    query_violation_labels,
    rank_fusion_candidate_order,
    verified_candidate_ranking,
)
from tools.recognize_part_features import (
    merge_annotations,
    reclassify_features_for_build_direction,
)


def limits():
    return {
        "self_support_angle_threshold_deg": 45.0,
        "horizontal_hole_diameter_threshold_mm": 6.0,
        "overhang_bridge_span_threshold_mm": 2.0,
        "overhang_boss_size_threshold_mm": 1.0,
    }


def suspended_plate_mesh():
    vertices = np.array([
        [0, 0, 4], [2, 0, 4], [2, 2, 4], [0, 2, 4],
        [0, 0, 1], [2, 0, 1], [2, 2, 1], [0, 2, 1],
    ], dtype=float)
    faces = np.array([
        [0, 2, 1], [0, 3, 2],
        [4, 5, 6], [4, 6, 7],
    ], dtype=int)
    return vertices, faces


class QuerySupportScoringTests(unittest.TestCase):
    def test_automatic_queries_cover_features_and_support_regions(self) -> None:
        recognized = {
            "features": [
                {
                    "feature_id": "internal_cylinder_0002",
                    "face_indices": [4, 5],
                    "surface_area_mm2": 3.0,
                },
                {
                    "feature_id": "internal_cylinder_0001",
                    "face_indices": [1, 2],
                    "surface_area_mm2": 5.0,
                },
            ]
        }
        queries = automatic_query_specs(
            recognized,
            areas=np.asarray([10.0, 2.0]),
            source_faces_by_direction=[
                np.asarray([3, 3, 4]),
                np.asarray([7, 8]),
            ],
            landing_faces_by_direction=[
                np.asarray([-1, 9]),
                np.asarray([-1, 10]),
            ],
            include_features=True,
            include_support_regions=True,
            include_all_support_source_query=True,
            max_feature_queries=8,
            max_support_queries=2,
        )

        self.assertEqual(
            [query["query_id"] for query in queries],
            [
                "feature_internal_cylinder_0001",
                "feature_internal_cylinder_0002",
                "all_recognized_internal_cylinders",
                "support_minimum_area_source_faces",
                "support_minimum_area_landing_faces",
                "all_support_source_faces",
            ],
        )
        self.assertEqual(
            queries[-3]["no_support"]["face_indices"],
            [7, 8],
        )
        self.assertEqual(
            queries[-1]["no_support"]["face_indices"],
            [3, 4, 7, 8],
        )
        self.assertEqual(
            queries[-2]["no_support"]["face_indices"],
            [10],
        )

    def test_query_violation_checks_source_and_landing_faces(self) -> None:
        labels = query_violation_labels(
            source_face_indices=np.asarray([0, 1, 2]),
            landing_face_indices=np.asarray([-1, 2, 3]),
            protected_face_indices=[0, 2],
            face_count=4,
        )

        self.assertFalse(labels["feasible"])
        self.assertEqual(labels["violation_count"], 3)
        self.assertEqual(labels["source_contact_count"], 2)
        self.assertEqual(labels["landing_contact_count"], 1)
        self.assertEqual(labels["violation_sample_indices"].tolist(), [0, 1, 2])

    def test_feasible_candidate_wins_before_lower_area_violation(self) -> None:
        ranking = hard_priority_ranking(
            areas=np.asarray([1.0, 2.0, 3.0]),
            predicted_violation=np.asarray([0.9, 0.1, 0.2]),
            violation_threshold=0.5,
        )

        self.assertTrue(ranking["has_feasible"])
        self.assertEqual(ranking["ranked_indices"].tolist(), [1, 2, 0])

    def test_no_feasible_prediction_is_explicit(self) -> None:
        ranking = hard_priority_ranking(
            areas=np.asarray([3.0, 1.0]),
            predicted_violation=np.asarray([0.9, 0.8]),
            violation_threshold=0.5,
        )

        self.assertFalse(ranking["has_feasible"])
        self.assertEqual(ranking["ranked_indices"].tolist(), [1, 0])

    def test_probability_weight_only_reorders_predicted_feasible_candidates(self) -> None:
        ranking = hard_priority_ranking(
            areas=np.asarray([0.0, 0.2, 0.1, 0.3]),
            predicted_violation=np.asarray([0.1, 0.2, 0.8, 0.9]),
            violation_threshold=0.5,
            feasible_probability_weight=1.0,
        )

        # Candidate 1 has the lower area, but candidate 0 is more confidently
        # feasible. The two predicted-infeasible candidates remain last.
        self.assertEqual(ranking["ranked_indices"].tolist(), [0, 1, 2, 3])

    def test_probability_weight_does_not_change_hard_feasibility_partition(self) -> None:
        ranking = hard_priority_ranking(
            areas=np.asarray([0.0, 1.0, 2.0]),
            predicted_violation=np.asarray([0.9, 0.1, 0.8]),
            violation_threshold=0.5,
            feasible_probability_weight=10.0,
        )

        self.assertEqual(ranking["ranked_indices"].tolist()[:1], [1])
        self.assertEqual(set(ranking["ranked_indices"].tolist()[1:]), {0, 2})

    def test_rank_fusion_is_invariant_to_probability_scale_transforms(self) -> None:
        costs = np.asarray([0.3, 0.0, 0.8, 0.1])
        probabilities = np.asarray([
            [0.1, 0.8, 0.6, 0.2],
            [0.02, 0.95, 0.75, 0.10],
        ])
        scaled = probabilities * 100.0 + 7.0
        first = rank_fusion_candidate_order(costs, probabilities, 1.5)
        second = rank_fusion_candidate_order(costs, scaled, 1.5)
        np.testing.assert_array_equal(
            first["ranked_indices"], second["ranked_indices"]
        )

    def test_rank_fusion_rewards_low_risk_and_low_area_ranks(self) -> None:
        result = rank_fusion_candidate_order(
            area_costs=np.asarray([0.0, 1.0, 2.0]),
            violation_probabilities=np.asarray([[0.9, 0.1, 0.2]]),
            area_rank_weight=0.0,
        )
        self.assertEqual(result["ranked_indices"].tolist(), [1, 2, 0])

    def test_verified_candidate_ranking_never_selects_unverified_directions(self) -> None:
        result = verified_candidate_ranking(
            proposal_order=np.asarray([2, 0, 3, 1]),
            verified_feasible=np.asarray([True, False, False, True]),
            actual_area_costs=np.asarray([4.0, 0.0, 0.0, 2.0]),
        )
        self.assertTrue(result["has_verified_feasible"])
        self.assertEqual(result["ranked_indices"].tolist(), [3, 0])
        self.assertEqual(
            result["unverified_or_infeasible_indices"].tolist(), [2, 1]
        )

    def test_verified_candidate_ranking_reports_no_solution(self) -> None:
        result = verified_candidate_ranking(
            proposal_order=np.asarray([0, 1]),
            verified_feasible=np.asarray([False, False]),
            actual_area_costs=np.asarray([1.0, 2.0]),
        )
        self.assertFalse(result["has_verified_feasible"])
        self.assertEqual(result["ranked_indices"].tolist(), [])

    def test_point_query_mask_keeps_selection_attached_to_faces(self) -> None:
        mask = point_query_mask(
            np.asarray([2, 0, 1, 2]),
            protected_face_indices=[2],
            face_count=3,
        )

        self.assertEqual(mask.tolist(), [True, False, False, True])

    def test_support_result_preserves_source_and_landing_faces(self) -> None:
        vertices, faces = suspended_plate_mesh()
        result = evaluate_supports(
            vertices,
            faces,
            limits(),
            sample_spacing_mm=0.8,
        )

        source_faces = result["source_face_indices"]
        landing_faces = result["landing_face_indices"]
        self.assertEqual(len(source_faces), len(result["source_points_aligned"]))
        self.assertEqual(source_faces.shape, landing_faces.shape)
        self.assertTrue(np.all(np.isin(source_faces, [0, 1])))
        self.assertTrue(np.all(np.isin(landing_faces, [-1, 2, 3])))

    def test_query_builder_uses_fixed_selected_faces_for_each_direction(self) -> None:
        vertices, faces = suspended_plate_mesh()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mesh_path = root / "mesh.npz"
            label_path = root / "label.npz"
            query_path = root / "queries.json"
            np.savez(mesh_path, vertices=vertices, faces=faces)
            np.savez(
                label_path,
                directions=np.asarray([
                    [0.0, 0.0, 1.0],
                    [0.0, 0.0, -1.0],
                ], dtype=np.float32),
                projected_area_mm2=np.asarray([4.0, 1.0], dtype=np.float32),
                points=vertices.astype(np.float32),
                normals=np.tile(
                    np.asarray([[0.0, 0.0, 1.0]], dtype=np.float32),
                    (len(vertices), 1),
                ),
            )
            query_path.write_text(json.dumps({
                "queries": [{
                    "query_id": "protected_underside",
                    "no_support": {"face_indices": [0]},
                }]
            }), encoding="utf-8")
            queries = load_query_specs(query_path)

            payload, metadata = build_query_support_labels(
                label_path,
                mesh_path,
                queries,
                limits(),
                lift_mm=1.0,
                sample_spacing_mm=0.8,
            )

        self.assertEqual(payload["violation_counts"].shape, (1, 2))
        self.assertTrue(np.array_equal(
            payload["source_face_offsets"],
            payload["landing_face_offsets"],
        ))
        self.assertGreater(payload["violation_counts"][0, 0], 0)
        self.assertFalse(payload["feasible"][0].any())
        self.assertEqual(
            payload["point_face_indices"].shape,
            (len(vertices),),
        )
        self.assertGreater(len(payload["query_point_indices"]), 0)
        self.assertEqual(payload["query_exact_point_counts"].tolist(), [3])
        self.assertGreater(payload["query_fallback_point_counts"][0], 0)
        self.assertEqual(metadata["queries"][0]["query_id"], "protected_underside")
        self.assertNotIn(
            "face_indices",
            metadata["queries"][0]["no_support"],
        )
        self.assertEqual(
            metadata["resolved_queries"][0]["no_support_face_count"],
            1,
        )

    def test_source_only_query_mode_skips_landing_rays(self) -> None:
        vertices, faces = suspended_plate_mesh()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mesh_path = root / "mesh.npz"
            label_path = root / "label.npz"
            np.savez(mesh_path, vertices=vertices, faces=faces)
            np.savez(
                label_path,
                directions=np.asarray([
                    [0.0, 0.0, 1.0],
                    [0.0, 0.0, -1.0],
                ], dtype=np.float32),
                projected_area_mm2=np.asarray([4.0, 1.0], dtype=np.float32),
                points=vertices.astype(np.float32),
                normals=np.tile(
                    np.asarray([[0.0, 0.0, 1.0]], dtype=np.float32),
                    (len(vertices), 1),
                ),
            )

            payload, metadata = build_query_support_labels(
                label_path,
                mesh_path,
                [{
                    "query_id": "protected_underside",
                    "no_support": {"face_indices": [0]},
                }],
                limits(),
                lift_mm=1.0,
                sample_spacing_mm=0.8,
                label_mode="source_only",
            )

        self.assertEqual(metadata["label_mode"], "source_only")
        self.assertEqual(payload["landing_contact_counts"].tolist(), [[0, 0]])
        self.assertGreater(payload["source_contact_counts"][0, 0], 0)

    def test_vectorised_source_only_faces_match_direction_rotation(
        self,
    ) -> None:
        vertices, faces = suspended_plate_mesh()
        _, normals, areas = triangle_geometry(vertices, faces)
        directions = np.asarray([
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
        ])
        recognized = {
            "features": [{
                "feature_id": "small_hole",
                "axis_input": [1.0, 0.0, 0.0],
                "diameter_mm": 4.0,
                "face_indices": [0, 1],
                "surface_area_mm2": 4.0,
                "confidence": 0.9,
            }],
        }
        limits_value = limits()

        actual = source_only_source_faces_by_direction(
            directions,
            normals,
            areas,
            recognized,
            limits_value,
        )
        expected = []
        for direction in directions:
            oriented = reclassify_features_for_build_direction(
                recognized,
                direction,
                limits_value[
                    "horizontal_hole_diameter_threshold_mm"
                ],
            )
            aligned_vertices = vertices @ rotation_align_to_z(
                direction
            ).T
            _, aligned_normals, aligned_areas = triangle_geometry(
                aligned_vertices,
                faces,
            )
            annotations = merge_annotations(
                {},
                oriented,
                len(faces),
            )
            _, feature_exempt, _ = annotation_masks(
                len(faces),
                annotations,
                limits_value,
            )
            _, candidates, _ = classify_overhang_faces(
                aligned_normals,
                aligned_areas,
                limits_value[
                    "self_support_angle_threshold_deg"
                ],
                feature_exempt,
            )
            expected.append(np.flatnonzero(candidates))

        for actual_faces, expected_faces in zip(actual, expected):
            self.assertTrue(np.array_equal(actual_faces, expected_faces))


if __name__ == "__main__":
    unittest.main()
