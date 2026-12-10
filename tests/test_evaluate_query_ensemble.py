import unittest

import numpy as np

from scripts.evaluate_query_ensemble import (
    candidate_pool_metrics,
    probability_aggregates,
    query_point_count_bin,
)


class QueryEnsembleEvaluationTests(unittest.TestCase):
    def test_probability_aggregates_preserve_models_and_combine_candidates(self):
        first = np.asarray([[0.1, 0.9], [0.3, 0.7]])
        second = np.asarray([[0.5, 0.2], [0.7, 0.1]])

        result = probability_aggregates({"first": first, "second": second})

        np.testing.assert_array_equal(result["first"], first)
        np.testing.assert_array_equal(result["second"], second)
        np.testing.assert_allclose(result["mean"], [[0.3, 0.55], [0.5, 0.4]])
        np.testing.assert_allclose(result["max"], [[0.5, 0.9], [0.7, 0.7]])
        np.testing.assert_allclose(result["min"], [[0.1, 0.2], [0.3, 0.1]])
        np.testing.assert_allclose(
            result["mean_without_first"], [[0.5, 0.2], [0.7, 0.1]]
        )

    def test_probability_aggregates_reject_mismatched_shapes(self):
        with self.assertRaisesRegex(ValueError, "equal shape"):
            probability_aggregates({
                "first": np.zeros((1, 2)),
                "second": np.zeros((1, 3)),
            })

    def test_probability_aggregates_can_select_a_subset_without_area_model(self):
        predictions = {
            "area": np.asarray([[0.2, 0.8]]),
            "query_a": np.asarray([[0.1, 0.9]]),
            "query_b": np.asarray([[0.3, 0.7]]),
        }
        selected = probability_aggregates({
            name: predictions[name] for name in ("query_a", "query_b")
        })

        self.assertNotIn("area", selected)
        np.testing.assert_allclose(selected["mean"], [[0.2, 0.8]])

    def test_query_point_count_bins_are_stable_at_boundaries(self):
        self.assertEqual(query_point_count_bin(16), "16_31")
        self.assertEqual(query_point_count_bin(31), "16_31")
        self.assertEqual(query_point_count_bin(32), "32_127")
        self.assertEqual(query_point_count_bin(127), "32_127")
        self.assertEqual(query_point_count_bin(128), "128_plus")

    def test_candidate_pool_metrics_reports_exact_filtering_ceiling(self):
        parts = [{
            "feasible": np.asarray([[True, False, True]]),
            "areas": np.asarray([1.0, 10.0, 1.05]),
        }]
        result = candidate_pool_metrics(
            parts,
            [(0, 0)],
            [np.asarray([0.1, 0.2, 0.3])],
            [np.asarray([0.0, 1.0, 2.0])],
            threshold=0.5,
            pool_sizes=[1, 2, 3],
        )
        self.assertEqual(result["1"]["pool_feasible_found_rate"], 1.0)
        self.assertEqual(result["1"]["pool_near_optimal_found_rate"], 1.0)
        self.assertEqual(result["1"]["predicted_area_top1_near_optimal_rate"], 1.0)
        self.assertEqual(result["1"]["exact_area_top1_near_optimal_ceiling"], 1.0)

    def test_candidate_pool_rank_fusion_uses_each_model_probability_rank(self):
        parts = [{
            "feasible": np.asarray([[True, True, False]]),
            "areas": np.asarray([1.0, 1.05, 3.0]),
        }]
        probabilities = np.asarray([
            [[0.01, 0.9, 0.8]],
            [[0.02, 90.0, 80.0]],
        ])
        result = candidate_pool_metrics(
            parts,
            [(0, 0)],
            probabilities,
            [np.asarray([0.0, 1.0, 2.0])],
            threshold=0.5,
            pool_sizes=[2],
            ranking_mode="rank_fusion",
            area_rank_weight=0.0,
        )
        self.assertEqual(result["2"]["pool_feasible_found_rate"], 1.0)
        self.assertEqual(result["2"]["pool_near_optimal_found_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
