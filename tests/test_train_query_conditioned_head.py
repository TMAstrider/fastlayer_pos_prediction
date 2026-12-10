import unittest

import numpy as np
import torch

from scripts.evaluate_query_conditioned import recommendation_details
from scripts.train_query_conditioned import (
    PointDirectionInteractionScorer,
    forward_conditioned_grouped,
    make_query_inputs,
    query_feasibility_pairwise_loss,
    query_metrics,
)


def conditional_part():
    points = np.asarray([
        [-1.0, -1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
    ], dtype=np.float32)
    return {
        "points": points,
        "normals": np.tile(
            np.asarray([[0.0, 0.0, 1.0]], dtype=np.float32),
            (4, 1),
        ),
        "directions": np.asarray([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float32),
        "areas": np.asarray([3.0, 1.0, 2.0], dtype=np.float32),
        "query_point_offsets": np.asarray([0, 2, 3], dtype=np.int64),
        "query_point_indices": np.asarray([0, 1, 2], dtype=np.int64),
        "violation_counts": np.asarray([
            [0, 2, 1],
            [1, 0, 1],
        ], dtype=np.float32),
        "feasible": np.asarray([
            [True, False, False],
            [False, True, False],
        ]),
    }


class QueryConditionedTrainingTests(unittest.TestCase):
    def test_query_pairwise_loss_prefers_violation_after_feasible(self) -> None:
        logits = torch.tensor([[0.0, 1.0, -1.0]])
        targets = torch.tensor([[0.0, 1.0, 1.0]])
        good = query_feasibility_pairwise_loss(
            torch.tensor([[-1.0, 1.0, 1.0]]), targets, margin=0.5
        )
        bad = query_feasibility_pairwise_loss(
            torch.tensor([[1.0, -1.0, -1.0]]), targets, margin=0.5
        )
        self.assertLess(float(good), float(bad))
        self.assertTrue(torch.isfinite(query_feasibility_pairwise_loss(logits, targets)))

    def test_query_masks_follow_selected_indices(self) -> None:
        (
            points,
            directions,
            query_masks,
            targets,
            areas,
        ) = make_query_inputs(
            [conditional_part()],
            [(0, 1)],
            point_count=4,
            device=torch.device("cpu"),
            augment=False,
            generator=None,
        )

        self.assertEqual(tuple(points.shape), (1, 4, 6))
        self.assertEqual(tuple(directions.shape), (1, 3, 3))
        self.assertEqual(query_masks[:, :, 0].tolist(), [[0.0, 0.0, 1.0, 0.0]])
        self.assertEqual(targets.tolist(), [[1.0, 0.0, 1.0]])
        self.assertEqual(areas.tolist(), [[3.0, 1.0, 2.0]])

    def test_queries_for_one_part_share_the_same_augmented_geometry(self) -> None:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(7)
        (
            points,
            _,
            query_masks,
            _,
            _,
        ) = make_query_inputs(
            [conditional_part()],
            [(0, 0), (0, 1)],
            point_count=4,
            device=torch.device("cpu"),
            augment=True,
            generator=generator,
        )

        self.assertTrue(torch.equal(points[0], points[1]))
        self.assertFalse(torch.equal(query_masks[0], query_masks[1]))

    def test_grouped_queries_match_individual_forward_passes(self) -> None:
        torch.manual_seed(11)
        model = PointDirectionInteractionScorer(
            point_channels=6,
            point_embedding_dim=16,
            interaction_hidden_dim=8,
            direction_hidden_dim=8,
            candidate_chunk_size=2,
            dropout=0.0,
            enable_query_head=True,
            query_hidden_dim=8,
            query_point_pool=True,
            query_support_angle_feature=True,
        ).eval()
        points = torch.randn(2, 5, 6)
        points[1] = points[0]
        directions = torch.tensor([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ])
        batched_directions = directions[None].expand(2, -1, -1)
        masks = torch.zeros(2, 5, 1)
        masks[0, :2, 0] = 1.0
        masks[1, 3:, 0] = 1.0

        expected_areas, expected_logits = model.forward_conditioned(
            points,
            batched_directions,
            masks,
        )
        actual_areas, actual_logits = forward_conditioned_grouped(
            model,
            points,
            batched_directions,
            masks,
            [0, 0],
        )

        self.assertTrue(torch.allclose(actual_areas, expected_areas))
        self.assertTrue(torch.allclose(actual_logits, expected_logits))

    def test_pooled_grouped_queries_share_encoding_and_match_individual_passes(
        self,
    ) -> None:
        torch.manual_seed(29)
        model = PointDirectionInteractionScorer(
            point_channels=6,
            point_embedding_dim=16,
            interaction_hidden_dim=8,
            direction_hidden_dim=8,
            candidate_chunk_size=2,
            dropout=0.0,
            enable_query_head=True,
            query_hidden_dim=8,
            query_point_pool=True,
        ).eval()
        points = torch.randn(2, 7, 6)
        points[1] = points[0]
        directions = torch.randn(2, 4, 3)
        directions[1] = directions[0]
        masks = torch.zeros(2, 7, 1)
        masks[0, :2] = 1.0
        masks[1, 4:] = 1.0
        expected = model.forward_conditioned(points, directions, masks)
        actual = forward_conditioned_grouped(
            model, points, directions, masks, [3, 3]
        )
        self.assertTrue(torch.allclose(actual[0], expected[0]))
        self.assertTrue(torch.allclose(actual[1], expected[1]))

    def test_grouped_queries_match_query_area_forward_passes(self) -> None:
        torch.manual_seed(17)
        model = PointDirectionInteractionScorer(
            point_channels=6,
            point_embedding_dim=16,
            interaction_hidden_dim=8,
            direction_hidden_dim=8,
            candidate_chunk_size=2,
            dropout=0.0,
            enable_query_head=True,
            query_hidden_dim=8,
            query_point_pool=True,
            enable_query_area_head=True,
            query_area_hidden_dim=8,
        ).eval()
        points = torch.randn(1, 5, 6)
        directions = torch.tensor([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ])[None]
        masks = torch.zeros(2, 5, 1)
        masks[0, :2, 0] = 1.0
        masks[1, 3:, 0] = 1.0
        grouped = model.forward_conditioned_queries(points, directions, masks)
        individual = [
            model.forward_conditioned_with_query_area(
                points,
                directions,
                masks[index:index + 1],
            )
            for index in range(2)
        ]
        for output_index in range(3):
            expected = torch.cat([
                output[output_index] for output in individual
            ], dim=0)
            self.assertTrue(torch.allclose(grouped[output_index], expected))

    def test_query_area_head_can_be_disabled_without_changing_old_interface(self) -> None:
        model = PointDirectionInteractionScorer(
            point_channels=6,
            point_embedding_dim=8,
            interaction_hidden_dim=4,
            direction_hidden_dim=4,
            candidate_chunk_size=2,
            dropout=0.0,
            enable_query_head=True,
            query_hidden_dim=4,
        )
        self.assertIsNone(model.query_area_head)
        points = torch.randn(1, 4, 6)
        directions = torch.randn(1, 2, 3)
        masks = torch.ones(1, 4, 1)
        areas, logits = model.forward_conditioned(points, directions, masks)
        self.assertEqual(tuple(areas.shape), (1, 2))
        self.assertEqual(tuple(logits.shape), (1, 2))

    def test_multiple_conditioning_stages_keep_query_interface(self) -> None:
        torch.manual_seed(23)
        model = PointDirectionInteractionScorer(
            point_channels=6,
            point_embedding_dim=8,
            interaction_hidden_dim=4,
            direction_hidden_dim=4,
            candidate_chunk_size=2,
            dropout=0.0,
            enable_query_head=True,
            query_hidden_dim=4,
            conditioning_stages=2,
        ).eval()
        self.assertEqual(model.conditioning_stages, 2)
        self.assertEqual(len(model.extra_direction_conditions), 1)
        points = torch.randn(1, 5, 6)
        directions = torch.randn(1, 3, 3)
        masks = torch.zeros(1, 5, 1)
        masks[:, :2] = 1.0
        areas, logits = model.forward_conditioned(points, directions, masks)
        self.assertEqual(tuple(areas.shape), (1, 3))
        self.assertEqual(tuple(logits.shape), (1, 3))

    def test_query_metrics_verify_feasibility_before_area(self) -> None:
        parts = [conditional_part()]
        examples = [(0, 0), (0, 1)]
        probabilities = [
            np.asarray([0.1, 0.9, 0.9]),
            np.asarray([0.9, 0.1, 0.9]),
        ]

        metrics = query_metrics(
            parts,
            examples,
            probabilities,
            threshold=0.5,
        )

        self.assertEqual(metrics["top1_exact_verified_feasible_count"], 2)
        self.assertEqual(metrics["top5_exact_verified_feasible_count"], 2)
        self.assertEqual(metrics["top10_exact_verified_feasible_count"], 2)
        self.assertAlmostEqual(
            metrics["top5_condition_oracle_coverage_rate"],
            1.0,
        )
        self.assertAlmostEqual(metrics["conditional_area_ratio_median"], 1.0)
        self.assertAlmostEqual(
            metrics["top1_conditional_area_ratio_median"],
            1.0,
        )
        self.assertAlmostEqual(metrics["feasible_precision"], 1.0)
        self.assertAlmostEqual(metrics["feasible_recall"], 1.0)
        self.assertAlmostEqual(metrics["violation_precision"], 1.0)
        self.assertAlmostEqual(metrics["violation_recall"], 1.0)
        self.assertEqual(metrics["false_feasible_direction_count"], 0)
        self.assertEqual(metrics["false_violation_direction_count"], 0)

    def test_recommendation_details_report_geometric_skip(self) -> None:
        details = recommendation_details(
            [conditional_part()],
            [(0, 0)],
            [np.asarray([0.9, 0.1, 0.9])],
            [np.asarray([3.0, 2.0, 1.0])],
            threshold=0.5,
            evaluation_areas=[np.asarray([3.0, 2.0, 1.0])],
        )

        self.assertEqual(details[0]["predicted_top1_direction_index"], 1)
        self.assertFalse(details[0]["predicted_top1_actual_feasible"])
        self.assertEqual(
            details[0]["first_geometrically_verified_direction_index"],
            0,
        )
        self.assertEqual(
            details[0]["first_geometrically_verified_rank"],
            3,
        )
        self.assertAlmostEqual(details[0]["first_verified_area_ratio"], 1.0)

    def test_top1_metric_requires_the_first_ranked_direction_to_be_feasible(
        self,
    ) -> None:
        parts = [conditional_part()]
        metrics = query_metrics(
            parts,
            [(0, 0)],
            [np.asarray([0.9, 0.1, 0.9])],
            threshold=0.5,
            area_costs=[np.asarray([3.0, 2.0, 1.0])],
            evaluation_areas=[np.asarray([3.0, 2.0, 1.0])],
        )

        self.assertEqual(metrics["top1_exact_verified_feasible_count"], 0)
        self.assertEqual(metrics["top5_exact_verified_feasible_count"], 1)
        self.assertEqual(
            metrics["geometrically_verified_recommendation_count"],
            1,
        )
        self.assertAlmostEqual(metrics["conditional_area_ratio_median"], 1.0)

    def test_predicted_ranking_uses_geometry_areas_for_regret(self) -> None:
        part = conditional_part()
        part["feasible"][0] = np.asarray([True, True, False])
        metrics = query_metrics(
            [part],
            [(0, 0)],
            [np.asarray([0.1, 0.9, 0.9])],
            threshold=0.5,
            area_costs=[np.asarray([3.0, 2.0, 1.0])],
            evaluation_areas=[np.asarray([30.0, 1.0, 5.0])],
        )

        self.assertAlmostEqual(
            metrics["conditional_area_ratio_median"],
            30.0,
        )

    def test_no_feasible_query_is_detected(self) -> None:
        part = conditional_part()
        part["feasible"] = np.zeros_like(part["feasible"])
        metrics = query_metrics(
            [part],
            [(0, 0)],
            [np.asarray([0.8, 0.9, 0.7])],
            threshold=0.5,
        )

        self.assertEqual(metrics["correctly_detected_no_feasible_count"], 1)
        self.assertAlmostEqual(metrics["no_feasible_detection_rate"], 1.0)
        self.assertEqual(metrics["top1_exact_verified_feasible_count"], 0)


if __name__ == "__main__":
    unittest.main()
