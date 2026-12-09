import unittest

import torch

from models.query_conditioned import PointDirectionInteractionScorer


class MultiStageQueryScorerTests(unittest.TestCase):
    def test_multiple_direction_injections_train_joint_heads(self):
        model = PointDirectionInteractionScorer(
            point_embedding_dim=32,
            interaction_hidden_dim=16,
            direction_hidden_dim=24,
            candidate_chunk_size=4,
            enable_query_head=True,
            conditioning_stages=3,
            dropout=0.0,
            query_point_pool=True,
        )
        points = torch.randn(2, 64, 6)
        directions = torch.nn.functional.normalize(torch.randn(2, 12, 3), dim=-1)
        masks = torch.zeros(2, 64, 1)
        masks[:, 12:24] = 1
        area_scores, query_logits = model.forward_conditioned(points, directions, masks)
        self.assertEqual(area_scores.shape, (2, 12))
        self.assertEqual(query_logits.shape, (2, 12))
        loss = area_scores.square().mean() + query_logits.square().mean()
        loss.backward()
        for module in (model.extra_direction_conditions, model.extra_condition_refines):
            self.assertTrue(all(parameter.grad is not None for parameter in module.parameters()))

    def test_pooling_respects_query_without_changing_area_scores(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(7)
            model = PointDirectionInteractionScorer(
                point_embedding_dim=32,
                interaction_hidden_dim=16,
                direction_hidden_dim=24,
                candidate_chunk_size=4,
                enable_query_head=True,
                conditioning_stages=3,
                query_point_pool=True,
            ).eval()
            points = torch.randn(1, 32, 6)
            directions = torch.nn.functional.normalize(torch.randn(1, 8, 3), dim=-1)
        mask = torch.zeros(1, 32, 1)
        mask[:, :8] = 1
        with torch.no_grad():
            area, logits = model.forward_conditioned(points, directions, mask)
            other_area, other_logits = model.forward_conditioned(points, directions, 1 - mask)
            empty_area, empty_logits = model.forward_conditioned(points, directions, mask * 0)
            _, pooled = model._encode_directions(points, directions, mask)
            _, other_pooled = model._encode_directions(points, directions, 1 - mask)
            _, empty_pooled = model._encode_directions(points, directions, mask * 0)
        torch.testing.assert_close(area, other_area)
        torch.testing.assert_close(area, empty_area)
        self.assertFalse(torch.allclose(logits, other_logits))
        self.assertFalse(torch.allclose(pooled, other_pooled))
        torch.testing.assert_close(empty_pooled, torch.zeros_like(empty_pooled))
        self.assertTrue(torch.isfinite(empty_logits).all())

    def test_old_point_direction_weights_load_into_multistage_model(self):
        original = PointDirectionInteractionScorer(
            point_embedding_dim=32,
            interaction_hidden_dim=16,
            direction_hidden_dim=24,
            candidate_chunk_size=4,
            dropout=0.0,
        )
        multistage = PointDirectionInteractionScorer(
            point_embedding_dim=32,
            interaction_hidden_dim=16,
            direction_hidden_dim=24,
            candidate_chunk_size=4,
            dropout=0.0,
            conditioning_stages=3,
        )
        result = multistage.load_state_dict(original.state_dict(), strict=False)
        self.assertFalse(result.unexpected_keys)
        self.assertEqual(
            len(result.missing_keys),
            sum(parameter.numel() > 0 for parameter in multistage.extra_direction_conditions.parameters())
            + sum(parameter.numel() > 0 for parameter in multistage.extra_condition_refines.parameters()),
        )


if __name__ == "__main__":
    unittest.main()
