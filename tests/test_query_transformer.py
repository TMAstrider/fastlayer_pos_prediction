import unittest

import torch

from models.query_transformer import (
    LocalPointTransformerQueryScorer,
    chunked_knn,
    gather_neighbors,
)
from scripts.train_query_conditioned import forward_conditioned_grouped


def small_model(**overrides):
    arguments = {
        "hidden_dim": 32,
        "num_layers": 2,
        "num_heads": 4,
        "neighbor_count": 4,
        "superpoint_count": 8,
        "candidate_chunk_size": 3,
        "direction_hidden_dim": 32,
        "dropout": 0.0,
        "enable_query_head": True,
        "query_hidden_dim": 16,
    }
    arguments.update(overrides)
    return LocalPointTransformerQueryScorer(**arguments).eval()


class QueryTransformerTests(unittest.TestCase):
    def test_chunked_knn_returns_valid_unique_neighbors(self) -> None:
        torch.manual_seed(3)
        points = torch.randn(2, 17, 3)
        neighbors = chunked_knn(points, k=5, query_chunk_size=4)
        self.assertEqual(tuple(neighbors.shape), (2, 17, 5))
        for batch in range(2):
            for center in range(17):
                values = neighbors[batch, center].tolist()
                self.assertNotIn(center, values)
                self.assertEqual(len(values), len(set(values)))

    def test_neighbor_gather_matches_direct_indexing(self) -> None:
        features = torch.arange(4 * 5 * 3, dtype=torch.float32).reshape(
            4,
            5,
            3,
        )
        indices = torch.tensor([
            [[1, 2], [0, 3], [4, 1], [2, 2], [3, 0]],
            [[2, 3], [4, 0], [1, 4], [0, 2], [1, 3]],
            [[4, 0], [1, 2], [3, 1], [2, 4], [0, 2]],
            [[3, 1], [0, 4], [2, 0], [4, 3], [1, 2]],
        ])
        gathered = gather_neighbors(features, indices)
        expected = torch.stack([
            features[batch, indices[batch]]
            for batch in range(4)
        ])
        torch.testing.assert_close(gathered, expected)

    def test_area_score_preserves_candidate_order(self) -> None:
        torch.manual_seed(11)
        model = small_model(enable_query_head=False)
        points = torch.randn(1, 20, 6)
        directions = torch.randn(1, 7, 3)
        permutation = torch.tensor([4, 1, 6, 0, 3, 2, 5])
        with torch.no_grad():
            scores = model(points, directions)
            permuted = model(points, directions[:, permutation])
        self.assertEqual(tuple(scores.shape), (1, 7))
        torch.testing.assert_close(
            permuted,
            scores[:, permutation],
            atol=1e-6,
            rtol=1e-6,
        )

    def test_query_mask_changes_only_violation_scores(self) -> None:
        torch.manual_seed(17)
        model = small_model()
        points = torch.randn(1, 20, 6)
        directions = torch.randn(1, 7, 3)
        first_mask = torch.zeros(1, 20, 1)
        first_mask[:, :5] = 1.0
        second_mask = torch.zeros(1, 20, 1)
        second_mask[:, 12:] = 1.0
        with torch.no_grad():
            first_area, first_logits = model.forward_conditioned(
                points,
                directions,
                first_mask,
            )
            second_area, second_logits = model.forward_conditioned(
                points,
                directions,
                second_mask,
            )
        torch.testing.assert_close(first_area, second_area)
        self.assertFalse(torch.allclose(first_logits, second_logits))
        self.assertTrue(torch.isfinite(first_logits).all())

    def test_shared_query_encoding_matches_direct_rows(self) -> None:
        torch.manual_seed(23)
        model = small_model()
        points = torch.randn(1, 20, 6)
        directions = torch.randn(1, 7, 3)
        masks = torch.zeros(2, 20, 1)
        masks[0, :4] = 1.0
        masks[1, 9:15] = 1.0
        with torch.no_grad():
            shared_area, shared_logits = model.forward_conditioned_queries(
                points,
                directions,
                masks,
            )
            direct_area, direct_logits = model.forward_conditioned(
                points.expand(2, -1, -1),
                directions.expand(2, -1, -1),
                masks,
            )
        torch.testing.assert_close(shared_area, direct_area[0])
        torch.testing.assert_close(shared_area, direct_area[1])
        torch.testing.assert_close(shared_logits, direct_logits)

    def test_empty_query_produces_finite_scores(self) -> None:
        torch.manual_seed(29)
        model = small_model()
        points = torch.randn(1, 20, 6)
        directions = torch.randn(1, 7, 3)
        masks = torch.zeros(1, 20, 1)
        with torch.no_grad():
            areas, logits = model.forward_conditioned(
                points,
                directions,
                masks,
            )
        self.assertEqual(tuple(areas.shape), (1, 7))
        self.assertEqual(tuple(logits.shape), (1, 7))
        self.assertTrue(torch.isfinite(logits).all())

    def test_grouped_queries_reuse_one_part_representation(self) -> None:
        torch.manual_seed(31)
        model = small_model()
        points = torch.randn(3, 20, 6)
        directions = torch.randn(3, 7, 3)
        masks = torch.zeros(3, 20, 1)
        masks[0, :4] = 1.0
        masks[1, 8:12] = 1.0
        masks[2, :] = 1.0
        with torch.no_grad():
            areas, logits = forward_conditioned_grouped(
                model,
                points,
                directions,
                masks,
                [0, 0, 0],
            )
            direct_areas, direct_logits = (
                model.forward_conditioned_queries(
                    points[:1],
                    directions[:1],
                    masks,
                )
            )
        self.assertEqual(tuple(areas.shape), (3, 7))
        torch.testing.assert_close(areas, direct_areas.expand(3, -1))
        torch.testing.assert_close(logits, direct_logits)


if __name__ == "__main__":
    unittest.main()
