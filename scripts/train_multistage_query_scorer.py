#!/usr/bin/env python3
"""Jointly fine-tune a multi-stage direction-conditioned PointNet scorer."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.query_conditioned import PointDirectionInteractionScorer
from scripts.train_query_conditioned import (
    discover_label_paths,
    load_dataset,
    make_query_inputs,
    query_metrics,
)
from tools.train_pointnet_direction_scorer import (
    development_selection_score,
    listwise_softmax_loss,
    seed_everything,
    topk_pairwise_loss,
)
from tools.train_pointnet_projection_scorer import evaluate_parts
from tools.train_projection_score_mlp import score_from_lower_is_better


def build_examples(parts):
    return [(part_index, query_index)
            for part_index, part in enumerate(parts)
            for query_index in range(len(part["feasible"]))]


@torch.no_grad()
def predict_area(model, parts, device, use_bf16):
    model.eval()
    outputs = []
    for part in parts:
        points = np.concatenate([part["points"], part["normals"]], axis=-1)
        points = torch.from_numpy(points[None]).to(device)
        dirs = torch.from_numpy(part["directions"][None]).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            score = model(points, dirs)
        outputs.append(score[0].float().cpu().numpy())
    return outputs


@torch.no_grad()
def predict_queries(model, parts, examples, point_count, batch_size, device, use_bf16):
    model.eval()
    all_scores, all_probabilities = [], []
    for start in range(0, len(examples), batch_size):
        batch_examples = examples[start:start + batch_size]
        points, directions, masks, _, _ = make_query_inputs(
            parts, batch_examples, point_count, device, False, None
        )
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            area, logits = model.forward_conditioned(points, directions, masks)
        all_scores.extend(area.float().cpu().numpy())
        all_probabilities.extend(torch.sigmoid(logits.float()).cpu().numpy())
    return all_scores, all_probabilities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-dir", type=Path, default=Path("labels/query_support_fast_source_only_932_100_v2/fit"))
    parser.add_argument("--dev-dir", type=Path, default=Path("labels/query_support_fast_source_only_932_100_v2/dev"))
    parser.add_argument("--test-dir", type=Path, default=Path("labels/query_support_fast_source_only_932_100_v2/test"))
    parser.add_argument("--init-model", type=Path, default=Path("runs/pointnet_point_direction_topk_controlled_4096_922_10_100_2026-11-20/best_model.pt"))
    parser.add_argument("--name", default="pointnet_multistage_joint_query_4096_922_10_100_2026-12-10")
    parser.add_argument("--point-count", type=int, default=4096)
    parser.add_argument("--conditioning-stages", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-examples", type=int, default=4)
    parser.add_argument("--area-lr", type=float, default=5e-5)
    parser.add_argument("--query-lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--area-weight", type=float, default=1.0)
    parser.add_argument("--query-weight", type=float, default=1.0)
    parser.add_argument("--query-hidden-dim", type=int, default=64)
    parser.add_argument("--query-threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()
    if min(args.point_count, args.conditioning_stages, args.epochs,
           args.patience, args.batch_examples) < 1:
        parser.error("point count, stages, and training sizes must be positive")

    seed_everything(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    amp = bool(args.amp and device.type == "cuda")
    generator = torch.Generator(device=device).manual_seed(args.seed)
    fit_parts, dev_parts, test_parts = (
        load_dataset(discover_label_paths((ROOT / directory).resolve()))
        for directory in (args.fit_dir, args.dev_dir, args.test_dir)
    )
    if any(len(part["points"]) != args.point_count
           for split in (fit_parts, dev_parts, test_parts) for part in split):
        raise ValueError("point count does not match dataset")
    for part in (*fit_parts, *dev_parts, *test_parts):
        part["targets"] = score_from_lower_is_better(part["areas"]).astype(np.float32)
        part["record"] = {
            "source_project": part["metadata"].get("source_project", ""),
            "source_part_id": Path(part["path"]).stem,
        }

    checkpoint = torch.load((ROOT / args.init_model).resolve(), map_location="cpu", weights_only=False)
    base_config = checkpoint["config"]
    model = PointDirectionInteractionScorer(
        point_channels=6,
        point_embedding_dim=int(base_config["interaction_point_dim"]),
        interaction_hidden_dim=int(base_config["interaction_hidden_dim"]),
        direction_hidden_dim=int(base_config["direction_hidden_dim"]),
        candidate_chunk_size=int(base_config["candidate_chunk_size"]),
        dropout=float(base_config["dropout"]),
        enable_query_head=True,
        query_hidden_dim=args.query_hidden_dim,
        conditioning_stages=args.conditioning_stages,
        query_point_pool=True,
    )
    # Both depths start with the same query head weights and training seed.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(args.seed)
        for layer in model.query_head:
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()
    model.to(device)
    seed_everything(args.seed)
    compatible = model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    unexpected = compatible.unexpected_keys
    allowed_missing = ("extra_direction_conditions.", "extra_condition_refines.", "query_head.")
    if unexpected or any(not key.startswith(allowed_missing) for key in compatible.missing_keys):
        raise RuntimeError(f"checkpoint mismatch: missing={compatible.missing_keys}, unexpected={unexpected}")

    train_examples = build_examples(fit_parts)
    dev_examples = build_examples(dev_parts)
    positive = sum(int((part["violation_counts"] > 0).sum()) for part in fit_parts)
    negative = sum(part["violation_counts"].size for part in fit_parts) - positive
    pos_weight = torch.tensor(min(max(negative / max(positive, 1), 1.0), 20.0), device=device)
    run_dir, report_dir = ROOT / "runs" / args.name, ROOT / "reports" / args.name
    if run_dir.exists() or report_dir.exists():
        parser.error(f"experiment output already exists: {run_dir} or {report_dir}")
    run_dir.mkdir(parents=True)
    report_dir.mkdir(parents=True)
    model_config = {
        "point_channels": 6,
        "interaction_point_dim": int(base_config["interaction_point_dim"]),
        "interaction_hidden_dim": int(base_config["interaction_hidden_dim"]),
        "direction_hidden_dim": int(base_config["direction_hidden_dim"]),
        "candidate_chunk_size": int(base_config["candidate_chunk_size"]),
        "dropout": float(base_config["dropout"]),
        "conditioning_stages": args.conditioning_stages,
        "query_point_pool": True,
    }
    config = {
        "name": args.name,
        "architecture": "point_direction_multistage",
        "fit_dir": str((ROOT / args.fit_dir).resolve()),
        "dev_dir": str((ROOT / args.dev_dir).resolve()),
        "test_dir": str((ROOT / args.test_dir).resolve()),
        "init_model": str((ROOT / args.init_model).resolve()),
        "point_count": args.point_count,
        "direction_count": len(fit_parts[0]["directions"]),
        "fit_count": len(fit_parts), "dev_count": len(dev_parts), "test_count": len(test_parts),
        "fit_query_count": len(train_examples), "dev_query_count": len(dev_examples),
        "model_config": model_config,
        "epochs": args.epochs, "patience": args.patience, "batch_examples": args.batch_examples,
        "area_learning_rate": args.area_lr, "query_learning_rate": args.query_lr,
        "area_weight": args.area_weight, "query_weight": args.query_weight,
        "query_positive_weight": float(pos_weight), "query_hidden_dim": args.query_hidden_dim,
        "threshold": args.query_threshold, "weight_decay": args.weight_decay,
        "amp_bfloat16": amp, "seed": args.seed, "device": str(device),
        "parameters": sum(p.numel() for p in model.parameters()),
        "training": "one query sampled per part per epoch; area and query losses jointly update all stages",
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    parameters = list(model.named_parameters())
    optimizer = torch.optim.AdamW([
        {"params": [p for n, p in parameters if not n.startswith("query_head.")], "lr": args.area_lr},
        {"params": [p for n, p in parameters if n.startswith("query_head.")], "lr": args.query_lr},
    ], weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    history, best_state, best_selection, best_epoch, stale = [], None, None, 0, 0
    started = time.monotonic()

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = np.random.permutation(len(fit_parts))
        chosen = [(int(i), int(np.random.randint(len(fit_parts[int(i)]["feasible"])))) for i in order]
        sums = {k: 0.0 for k in ("loss", "area_mse", "area_listwise", "area_topk", "query_bce")}
        batches = 0
        for start in range(0, len(chosen), args.batch_examples):
            examples = chosen[start:start + args.batch_examples]
            points, directions, masks, violation_targets, _ = make_query_inputs(
                fit_parts, examples, args.point_count, device, True, generator
            )
            targets = torch.from_numpy(np.stack([
                fit_parts[i]["targets"]
                for i, _ in examples
            ])).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                area_scores, violation_logits = model.forward_conditioned(points, directions, masks)
            area_scores, violation_logits = area_scores.float(), violation_logits.float()
            area_mse = F.mse_loss(area_scores, targets)
            area_listwise = listwise_softmax_loss(area_scores, targets, 0.1)
            area_topk = topk_pairwise_loss(area_scores, targets, 10, 128)
            query_bce = F.binary_cross_entropy_with_logits(
                violation_logits, violation_targets, pos_weight=pos_weight
            )
            area_loss = 0.05 * area_mse + 0.05 * area_listwise + 2.0 * area_topk
            loss = args.area_weight * area_loss + args.query_weight * query_bce
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            for key, value in zip(sums, (loss, area_mse, area_listwise, area_topk, query_bce), strict=True):
                sums[key] += float(value.detach())
            batches += 1
        scheduler.step()

        dev_scores, dev_probabilities = predict_queries(
            model, dev_parts, dev_examples, args.point_count, args.batch_examples, device, amp
        )
        query_metric = query_metrics(dev_parts, dev_examples, dev_probabilities, args.query_threshold,
                                     area_costs=[-x for x in dev_scores])
        area_predictions = predict_area(model, dev_parts, device, amp)
        area_metric, _ = evaluate_parts(dev_parts, area_predictions)
        query_coverage = float(query_metric["top5_condition_oracle_coverage_rate"] or 0.0)
        query_top1 = float(query_metric["top1_exact_verified_feasible_rate"] or 0.0)
        area_selection = development_selection_score(area_metric)
        # Query feasibility has strict priority; optimize area only after matching
        # query top-K coverage and Top-1 feasibility on the development parts.
        selection = (query_coverage, query_top1, area_selection)
        row = {
            "epoch": epoch,
            **{f"train_{k}": v / batches for k, v in sums.items()},
            "train_total_loss": sums["loss"] / batches,
            "dev_area_spearman": area_metric["spearman_median"],
            "dev_area_ndcg5": area_metric["ndcg_at_5_median"],
            "dev_top5_area_ratio": area_metric["top5_area_ratio_median"],
            "dev_top5_within_10pct": area_metric["top5_within_10pct_rate"],
            "dev_query_accuracy": query_metric["direction_accuracy"],
            "dev_feasible_recall": query_metric["feasible_recall"],
            "dev_query_top1_verified": query_metric["top1_exact_verified_feasible_rate"],
            "dev_query_top5_coverage": query_metric["top5_condition_oracle_coverage_rate"],
            "dev_query_top5_within_10pct": query_metric["top5_conditional_within_10pct_rate"],
            "dev_area_selection_score": area_selection,
            "selection_query_top5_coverage": query_coverage,
            "selection_query_top1_verified": query_top1,
            "elapsed_seconds": time.monotonic() - started,
        }
        history.append(row)
        (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print("epoch {epoch:03d} loss={train_total_loss:.4f} dev_spear={dev_area_spearman:.3f} "
              "dev_top5={dev_top5_area_ratio:.3f} q_acc={dev_query_accuracy:.3f} "
              "q_recall={dev_feasible_recall:.3f} q_top1={dev_query_top1_verified:.3f}".format(**row), flush=True)
        if best_selection is None or selection > best_selection:
            best_selection, best_epoch, stale = selection, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({"model_state_dict": best_state, "config": config,
                        "best_epoch": best_epoch}, run_dir / "best_model.pt")
        else:
            stale += 1
            if stale >= args.patience:
                break

    model.load_state_dict(best_state)
    test_examples = build_examples(test_parts)
    test_scores, test_probabilities = predict_queries(
        model, test_parts, test_examples, args.point_count,
        args.batch_examples, device, amp
    )
    query_test = query_metrics(test_parts, test_examples, test_probabilities,
                               args.query_threshold, area_costs=[-x for x in test_scores])
    area_test_scores = predict_area(model, test_parts, device, amp)
    area_test, per_part = evaluate_parts(test_parts, area_test_scores)
    metrics = {
        "dataset": {"fit_parts": len(fit_parts), "dev_parts": len(dev_parts),
                    "test_parts": len(test_parts), "fit_queries": len(train_examples),
                    "dev_queries": len(dev_examples), "test_queries": len(test_examples)},
        "training": {"best_epoch": best_epoch, "epochs_completed": len(history),
                     "elapsed_seconds": time.monotonic() - started},
        "area_test": area_test, "query_test": query_test,
    }
    (report_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (report_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (report_dir / "per_part.json").write_text(json.dumps(per_part, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
