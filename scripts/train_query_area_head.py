#!/usr/bin/env python3
"""Train a query-conditioned area head on frozen geometry and query features."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.query_conditioned import PointDirectionInteractionScorer
from models.runtime import load_query_model
from scripts.train_query_conditioned import (
    discover_label_paths,
    load_dataset,
    make_query_inputs,
    query_metrics,
)


def examples_for(parts: list[dict[str, Any]]) -> list[tuple[int, int]]:
    return [
        (part_index, query_index)
        for part_index, part in enumerate(parts)
        for query_index in range(len(part["feasible"]))
    ]


def pairwise_feasible_area_loss(
    scores: torch.Tensor,
    areas: torch.Tensor,
    feasible: torch.Tensor,
    top_count: int,
    pairs_per_query: int,
    margin: float,
    generator: torch.Generator,
) -> torch.Tensor:
    if scores.shape != areas.shape or scores.shape != feasible.shape:
        raise ValueError("scores, areas, and feasible must have equal shapes")
    losses = []
    for row in range(scores.shape[0]):
        candidates = torch.nonzero(feasible[row], as_tuple=False).flatten()
        if len(candidates) < 2:
            continue
        ordered = candidates[torch.argsort(areas[row, candidates], stable=True)]
        positive_count = min(max(1, top_count), len(ordered) - 1)
        positives = ordered[:positive_count]
        negatives = ordered[positive_count:]
        if not len(negatives):
            continue
        count = min(pairs_per_query, max(len(positives), len(negatives)))
        positive_indices = torch.randint(
            len(positives), (count,), device=scores.device, generator=generator
        )
        negative_indices = torch.randint(
            len(negatives), (count,), device=scores.device, generator=generator
        )
        losses.append(F.softplus(
            margin
            - scores[row, positives[positive_indices]]
            + scores[row, negatives[negative_indices]]
        ).mean())
    if not losses:
        return scores.sum() * 0.0
    return torch.stack(losses).mean()


@torch.no_grad()
def predict(
    model: PointDirectionInteractionScorer,
    parts: list[dict[str, Any]],
    examples: list[tuple[int, int]],
    point_count: int,
    batch_size: int,
    device: torch.device,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    model.eval()
    scores: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    for start in range(0, len(examples), batch_size):
        selected = examples[start:start + batch_size]
        points, directions, masks, _, _ = make_query_inputs(
            parts, selected, point_count, device, False, None
        )
        _, logits, query_area_scores = model.forward_conditioned_with_query_area(
            points, directions, masks
        )
        scores.extend(query_area_scores.float().cpu().numpy())
        probabilities.extend(torch.sigmoid(logits.float()).cpu().numpy())
    return scores, probabilities


def build_model(
    checkpoint: dict[str, Any],
    device: torch.device,
    query_area_hidden_dim: int,
) -> PointDirectionInteractionScorer:
    config = checkpoint["config"]
    model_config = dict(config["model_config"])
    state = checkpoint["model_state_dict"]
    query_weight = state.get("query_head.0.weight")
    pool = bool(model_config.get("query_point_pool", False))
    angle_feature = bool(model_config.get("query_support_angle_feature", pool))
    if query_weight is not None:
        representation_dim = int(model_config["direction_hidden_dim"]) + 2 * int(
            model_config["interaction_hidden_dim"]
        )
        width = int(query_weight.shape[1]) - representation_dim
        pool_dim = int(model_config["interaction_hidden_dim"])
        if width == 12:
            pool, angle_feature = False, False
        elif width == 13:
            pool, angle_feature = False, True
        elif width == 12 + pool_dim:
            pool, angle_feature = True, False
        elif width == 13 + pool_dim:
            pool, angle_feature = True, True
        else:
            raise ValueError(f"cannot infer query feature layout from width {width}")
    model = PointDirectionInteractionScorer(
        point_channels=int(model_config["point_channels"]),
        point_embedding_dim=int(model_config["interaction_point_dim"]),
        interaction_hidden_dim=int(model_config["interaction_hidden_dim"]),
        direction_hidden_dim=int(model_config["direction_hidden_dim"]),
        candidate_chunk_size=int(model_config["candidate_chunk_size"]),
        dropout=float(model_config["dropout"]),
        enable_query_head=True,
        query_hidden_dim=int(config.get("query_hidden_dim", 64)),
        conditioning_stages=int(model_config.get("conditioning_stages", 1)),
        query_point_pool=pool,
        query_support_angle_deg=float(model_config.get("query_support_angle_deg", 45.0)),
        query_support_angle_feature=bool(
            angle_feature
        ),
        enable_query_area_head=True,
        query_area_hidden_dim=query_area_hidden_dim,
    ).to(device)
    compatible = model.load_state_dict(state, strict=False)
    if compatible.unexpected_keys or any(
        not key.startswith("query_area_head.") for key in compatible.missing_keys
    ):
        raise RuntimeError(
            f"checkpoint mismatch: missing={compatible.missing_keys}, "
            f"unexpected={compatible.unexpected_keys}"
        )
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-dir", type=Path, required=True)
    parser.add_argument("--dev-dir", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-examples", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--query-area-hidden-dim", type=int, default=64)
    parser.add_argument("--top-count", type=int, default=10)
    parser.add_argument("--pairs-per-query", type=int, default=128)
    parser.add_argument("--margin", type=float, default=0.05)
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_examples,
           args.query_area_hidden_dim, args.top_count, args.pairs_per_query) < 1:
        parser.error("training dimensions and counts must be positive")
    if args.learning_rate <= 0 or args.margin < 0 or not 0 <= args.threshold <= 1:
        parser.error("learning rate, margin, or threshold is invalid")

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    fit_parts = load_dataset(discover_label_paths((ROOT / args.fit_dir).resolve()))
    dev_parts = load_dataset(discover_label_paths((ROOT / args.dev_dir).resolve()))
    checkpoint_path = (ROOT / args.init_checkpoint).resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = build_model(checkpoint, device, args.query_area_hidden_dim)
    point_count = int(checkpoint["config"].get("point_count", len(fit_parts[0]["points"])))
    if any(len(part["points"]) != point_count for part in (*fit_parts, *dev_parts)):
        raise ValueError("point count differs from checkpoint")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.query_area_head.parameters():
        parameter.requires_grad_(True)

    fit_examples = examples_for(fit_parts)
    dev_examples = examples_for(dev_parts)
    optimizer = torch.optim.AdamW(
        model.query_area_head.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )
    run_dir = ROOT / "runs" / args.name
    report_dir = ROOT / "reports" / args.name
    if run_dir.exists() or report_dir.exists():
        parser.error(f"output already exists: {run_dir} or {report_dir}")
    run_dir.mkdir(parents=True)
    report_dir.mkdir(parents=True)
    base_config = checkpoint["config"]
    model_config = dict(base_config["model_config"])
    model_config.update({
        "enable_query_area_head": True,
        "query_area_hidden_dim": args.query_area_hidden_dim,
    })
    config = {
        "name": args.name,
        "architecture": base_config.get("architecture", "point_direction"),
        "model_config": model_config,
        "query_hidden_dim": int(base_config.get("query_hidden_dim", 64)),
        "query_area_hidden_dim": args.query_area_hidden_dim,
        "point_count": point_count,
        "fit_dir": str((ROOT / args.fit_dir).resolve()),
        "dev_dir": str((ROOT / args.dev_dir).resolve()),
        "init_checkpoint": str(checkpoint_path),
        "fit_part_count": len(fit_parts),
        "dev_part_count": len(dev_parts),
        "fit_query_count": len(fit_examples),
        "dev_query_count": len(dev_examples),
        "epochs": args.epochs,
        "patience": args.patience,
        "batch_examples": args.batch_examples,
        "learning_rate": args.learning_rate,
        "top_count": args.top_count,
        "pairs_per_query": args.pairs_per_query,
        "margin": args.margin,
        "threshold": args.threshold,
        "seed": args.seed,
        "device": str(device),
        "trainable_parameters": sum(
            parameter.numel() for parameter in model.query_area_head.parameters()
        ),
        "training": "frozen geometry and query violation head; pairwise area ranking inside feasible query directions",
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    best_state = None
    best_selection = None
    best_epoch = 0
    stale = 0
    history = []
    started = time.monotonic()
    order = np.arange(len(fit_parts))
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.query_area_head.train()
        np.random.shuffle(order)
        losses = []
        for start in range(0, len(order), args.batch_examples):
            for part_index in order[start:start + args.batch_examples]:
                part_index = int(part_index)
                part = fit_parts[part_index]
                selected = [(part_index, query_index)
                            for query_index in range(len(part["feasible"]))]
                points, directions, masks, _, _ = make_query_inputs(
                    fit_parts, selected, point_count, device, False, None
                )
                _, _, query_area_scores = model.forward_conditioned_queries(
                    points[:1], directions[:1], masks
                )
                areas = torch.from_numpy(np.repeat(
                    part["areas"][None, :], len(selected), axis=0
                )).to(device)
                feasible = torch.from_numpy(part["feasible"]).to(device)
                loss = pairwise_feasible_area_loss(
                    query_area_scores.float(),
                    areas,
                    feasible,
                    args.top_count,
                    args.pairs_per_query,
                    args.margin,
                    generator,
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.query_area_head.parameters(), 2.0)
                optimizer.step()
                losses.append(float(loss.detach()))
        scheduler.step()
        dev_scores, dev_probabilities = predict(
            model, dev_parts, dev_examples, point_count, args.batch_examples, device
        )
        metrics = query_metrics(
            dev_parts,
            dev_examples,
            dev_probabilities,
            args.threshold,
            area_costs=[-score for score in dev_scores],
        )
        selection = (
            float(metrics["top5_conditional_within_10pct_rate"] or 0.0),
            float(metrics["top5_condition_oracle_coverage_rate"] or 0.0),
            -float(metrics["conditional_area_ratio_median"] or 999.0),
        )
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "dev_top5_within_10pct": metrics["top5_conditional_within_10pct_rate"],
            "dev_top5_coverage": metrics["top5_condition_oracle_coverage_rate"],
            "dev_conditional_area_ratio_median": metrics["conditional_area_ratio_median"],
            "dev_top1_verified": metrics["top1_exact_verified_feasible_rate"],
            "elapsed_seconds": time.monotonic() - started,
        }
        history.append(row)
        (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(json.dumps(row), flush=True)
        if best_selection is None or selection > best_selection:
            best_selection = selection
            best_epoch = epoch
            stale = 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            torch.save({
                "model_state_dict": best_state,
                "config": config,
                "best_epoch": best_epoch,
            }, run_dir / "query_head_model.pt")
        else:
            stale += 1
            if stale >= args.patience:
                break

    model.load_state_dict(best_state)
    dev_scores, dev_probabilities = predict(
        model, dev_parts, dev_examples, point_count, args.batch_examples, device
    )
    dev_metrics = query_metrics(
        dev_parts,
        dev_examples,
        dev_probabilities,
        args.threshold,
        area_costs=[-score for score in dev_scores],
    )
    metrics = {
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "elapsed_seconds": time.monotonic() - started,
        "dev": dev_metrics,
    }
    (report_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (report_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
