#!/usr/bin/env python3
"""Train a local Point Transformer on the 45-degree support-area target."""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.query_transformer import LocalPointTransformerQueryScorer
from models.query_ptv3 import PTv3QueryScorer, UPSTREAM_REVISION
from tools.train_pointnet_direction_scorer import (
    development_selection_score,
    listwise_softmax_loss,
    topk_pairwise_loss,
)
from tools.train_pointnet_projection_scorer import (
    evaluate_parts,
    fixed_point_indices,
    normalise_cloud,
    random_rotations,
    seed_everything,
    write_csv,
)
from tools.train_projection_score_mlp import score_from_lower_is_better


def discover_parts(directory: Path, point_count: int) -> list[dict[str, Any]]:
    paths = sorted(directory.glob("*.npz"))
    if not paths:
        raise ValueError(f"no label files in {directory}")
    parts = []
    direction_count = None
    for path in paths:
        with np.load(path) as data:
            required = {"points", "normals", "directions", "projected_area_mm2"}
            if not required.issubset(data.files):
                missing = sorted(required - set(data.files))
                raise ValueError(f"{path} is missing arrays: {missing}")
            raw_points = np.asarray(data["points"], dtype=np.float32)
            raw_normals = np.asarray(data["normals"], dtype=np.float32)
            directions = np.asarray(data["directions"], dtype=np.float32)
            areas = np.asarray(data["projected_area_mm2"], dtype=np.float32)
        if raw_points.shape != raw_normals.shape:
            raise ValueError(f"point/normal mismatch in {path}")
        if raw_points.ndim != 2 or raw_points.shape[1] != 3:
            raise ValueError(f"invalid point shape in {path}")
        if len(raw_points) < point_count:
            raise ValueError(
                f"{path} has {len(raw_points)} points, expected >= {point_count}"
            )
        if directions.shape != (256, 3):
            raise ValueError(f"invalid direction shape in {path}")
        if areas.shape != (256,):
            raise ValueError(f"invalid area shape in {path}")
        if direction_count is None:
            direction_count = len(directions)
        elif len(directions) != direction_count:
            raise ValueError("inconsistent direction counts")
        points, normals = normalise_cloud(raw_points, raw_normals)
        metadata_path = path.with_suffix(".json")
        metadata = (
            json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata_path.is_file()
            else {}
        )
        targets = score_from_lower_is_better(areas).astype(np.float32)
        parts.append({
            "record": {
                "job_id": str(metadata.get("job_id", path.stem)),
                "source_project": metadata.get("source_project", path.stem),
                "source_part_id": str(metadata.get("job_id", path.stem)),
                "label_file": str(path.resolve()),
            },
            "points": points,
            "normals": normals,
            "directions": directions,
            "areas": areas,
            "targets": targets,
        })
    return parts


def make_area_inputs(
    parts: list[dict[str, Any]],
    point_count: int,
    device: torch.device,
    augment: bool,
    generator: torch.Generator | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    points = np.empty((len(parts), point_count, 6), dtype=np.float32)
    directions = np.empty(
        (len(parts), len(parts[0]["directions"]), 3),
        dtype=np.float32,
    )
    targets = np.empty_like(directions[:, :, 0])
    for index, part in enumerate(parts):
        if augment:
            selected = np.random.choice(
                len(part["points"]),
                point_count,
                replace=False,
            )
        else:
            selected = fixed_point_indices(point_count, len(part["points"]))
        points[index, :, :3] = part["points"][selected]
        points[index, :, 3:] = part["normals"][selected]
        directions[index] = part["directions"]
        targets[index] = part["targets"]
    point_tensor = torch.from_numpy(points).to(device)
    direction_tensor = torch.from_numpy(directions).to(device)
    target_tensor = torch.from_numpy(targets).to(device)
    if augment:
        if generator is None:
            raise ValueError("augmentation requires a random generator")
        rotations = random_rotations(len(parts), generator, device)
        point_tensor[:, :, :3] = torch.bmm(
            point_tensor[:, :, :3],
            rotations.transpose(1, 2),
        )
        point_tensor[:, :, 3:] = torch.bmm(
            point_tensor[:, :, 3:],
            rotations.transpose(1, 2),
        )
        direction_tensor = torch.bmm(
            direction_tensor,
            rotations.transpose(1, 2),
        )
    return point_tensor, direction_tensor, target_tensor


def ptv3_config(args: argparse.Namespace) -> dict:
    return dict(grid_size=args.grid_size, patch_size=args.patch_size,
                candidate_chunk_size=args.candidate_chunk_size,
                enable_flash=args.flash_attention)


def make_model(args: argparse.Namespace) -> torch.nn.Module:
    if args.architecture == "ptv3":
        return PTv3QueryScorer(**ptv3_config(args))
    return LocalPointTransformerQueryScorer(
        point_channels=6,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        neighbor_count=args.neighbor_count,
        superpoint_count=args.superpoint_count,
        candidate_chunk_size=args.candidate_chunk_size,
        direction_hidden_dim=args.direction_hidden_dim,
        dropout=args.dropout,
        enable_query_head=False,
    )


@torch.no_grad()
def predict_parts(
    model: torch.nn.Module,
    parts: list[dict[str, Any]],
    point_count: int,
    batch_shapes: int,
    device: torch.device,
    use_bfloat16: bool,
) -> list[np.ndarray]:
    model.eval()
    predictions = []
    for start in range(0, len(parts), batch_shapes):
        points, directions, _ = make_area_inputs(
            parts[start:start + batch_shapes],
            point_count,
            device,
            augment=False,
            generator=None,
        )
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=use_bfloat16,
        ):
            output = model(points, directions)
        predictions.extend(output.float().cpu().numpy())
    return predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fit-dir",
        type=Path,
        default=Path("labels/query_support_fast_source_only_932_100_v2/fit"),
    )
    parser.add_argument(
        "--dev-dir",
        type=Path,
        default=Path("labels/query_support_fast_source_only_932_100_v2/dev"),
    )
    parser.add_argument(
        "--test-dir",
        type=Path,
        default=Path("labels/query_support_fast_source_only_932_100_v2/test"),
    )
    parser.add_argument(
        "--name",
        default="point_transformer_local_4096_922_10_100_2026-12-08",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--architecture", choices=["point_transformer", "ptv3"],
                        default="point_transformer")
    parser.add_argument("--grid-size", type=float, default=0.018)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--flash-attention", action="store_true")
    parser.add_argument("--batch-shapes", type=int, default=4)
    parser.add_argument("--point-count", type=int, default=4096)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--neighbor-count", type=int, default=16)
    parser.add_argument("--superpoint-count", type=int, default=512)
    parser.add_argument("--candidate-chunk-size", type=int, default=32)
    parser.add_argument("--direction-hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--mse-weight", type=float, default=0.05)
    parser.add_argument("--pairwise-weight", type=float, default=0.25)
    parser.add_argument("--pairwise-samples", type=int, default=128)
    parser.add_argument("--listwise-weight", type=float, default=0.05)
    parser.add_argument("--listwise-temperature", type=float, default=0.1)
    parser.add_argument("--topk-weight", type=float, default=2.0)
    parser.add_argument("--topk-positive-count", type=int, default=10)
    parser.add_argument("--topk-pairwise-samples", type=int, default=128)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--amp-dtype",
        choices=["auto", "bf16", "none"],
        default="auto",
        help="'auto' enables BF16 autocast on CUDA",
    )
    args = parser.parse_args()
    if min(
        args.epochs,
        args.batch_shapes,
        args.point_count,
        args.hidden_dim,
        args.num_layers,
        args.num_heads,
        args.neighbor_count,
        args.superpoint_count,
        args.candidate_chunk_size,
        args.direction_hidden_dim,
        args.pairwise_samples,
        args.topk_positive_count,
        args.topk_pairwise_samples,
        args.patience,
    ) < 1:
        parser.error("dimensions and training counts must be positive")
    if args.hidden_dim % args.num_heads:
        parser.error("hidden-dim must be divisible by num-heads")
    if min(
        args.learning_rate,
        args.mse_weight,
        args.listwise_temperature,
    ) <= 0 or min(args.weight_decay, args.pairwise_weight) < 0:
        parser.error("learning rate/temperature and loss weights are invalid")
    if args.listwise_weight < 0 or args.topk_weight < 0:
        parser.error("loss weights must be non-negative")

    seed_everything(args.seed)
    random.seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu"
        if args.device == "auto"
        else args.device
    )
    use_bfloat16 = (
        device.type == "cuda"
        and (
            args.amp_dtype == "bf16"
            or args.amp_dtype == "auto"
        )
    )
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)
    fit_dir = (ROOT / args.fit_dir).resolve()
    dev_dir = (ROOT / args.dev_dir).resolve()
    test_dir = (ROOT / args.test_dir).resolve()
    fit_parts = discover_parts(fit_dir, args.point_count)
    dev_parts = discover_parts(dev_dir, args.point_count)
    test_parts = discover_parts(test_dir, args.point_count)
    run_dir = ROOT / "runs" / args.name
    report_dir = ROOT / "reports" / args.name
    if run_dir.exists() or report_dir.exists():
        parser.error(f"existing run/report directory for {args.name}")
    run_dir.mkdir(parents=True)
    report_dir.mkdir(parents=True)

    model = make_model(args).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    model_config = {
        "point_channels": 6,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "num_heads": args.num_heads,
        "neighbor_count": args.neighbor_count,
        "superpoint_count": args.superpoint_count,
        "candidate_chunk_size": args.candidate_chunk_size,
        "direction_hidden_dim": args.direction_hidden_dim,
        "dropout": args.dropout,
    }
    if args.architecture == "ptv3":
        model_config = ptv3_config(args)
    config = {
        "name": args.name,
        "architecture": args.architecture,
        "fit_dir": str(fit_dir),
        "dev_dir": str(dev_dir),
        "test_dir": str(test_dir),
        "point_count": args.point_count,
        "direction_count": len(fit_parts[0]["directions"]),
        "fit_count": len(fit_parts),
        "dev_count": len(dev_parts),
        "test_count": len(test_parts),
        "target": "45-degree projected support area",
        "candidate_input": ["direction_x", "direction_y", "direction_z"],
        "point_channels": ["x", "y", "z", "normal_x", "normal_y", "normal_z"],
        "model_config": model_config,
        "epochs": args.epochs,
        "batch_shapes": args.batch_shapes,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "mse_weight": args.mse_weight,
        "pairwise_weight": args.pairwise_weight,
        "pairwise_samples": args.pairwise_samples,
        "listwise_weight": args.listwise_weight,
        "listwise_temperature": args.listwise_temperature,
        "topk_weight": args.topk_weight,
        "topk_positive_count": args.topk_positive_count,
        "topk_pairwise_samples": args.topk_pairwise_samples,
        "patience": args.patience,
        "seed": args.seed,
        "device": str(device),
        "amp_dtype": "bf16" if use_bfloat16 else None,
        "parameters": parameter_count,
    }
    if args.architecture == "ptv3":
        config["upstream_revision"] = UPSTREAM_REVISION
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.learning_rate * 0.02,
    )
    history: list[dict[str, float | int]] = []
    best_score = -math.inf
    best_epoch = 0
    best_state = None
    stale = 0
    started = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = np.random.permutation(len(fit_parts))
        totals = {
            "total": 0.0,
            "mse": 0.0,
            "pairwise": 0.0,
            "listwise": 0.0,
            "topk": 0.0,
        }
        batches = 0
        for start in range(0, len(order), args.batch_shapes):
            selected = [
                fit_parts[int(index)]
                for index in order[start:start + args.batch_shapes]
            ]
            points, directions, targets = make_area_inputs(
                selected,
                args.point_count,
                device,
                augment=True,
                generator=generator,
            )
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_bfloat16,
            ):
                predictions = model(points, directions)
            predictions = predictions.float()
            mse = F.mse_loss(predictions, targets)
            batch, candidate_count = targets.shape
            left = torch.randint(
                0,
                candidate_count,
                (batch, args.pairwise_samples),
                device=device,
            )
            right = torch.randint(
                0,
                candidate_count,
                (batch, args.pairwise_samples),
                device=device,
            )
            target_gap = (
                torch.gather(targets, 1, left)
                - torch.gather(targets, 1, right)
            )
            valid = target_gap.abs() > 1e-5
            pairwise = (
                F.softplus(
                    -torch.sign(target_gap[valid])
                    * (
                        torch.gather(predictions, 1, left)[valid]
                        - torch.gather(predictions, 1, right)[valid]
                    )
                ).mean()
                if valid.any()
                else torch.zeros((), device=device)
            )
            listwise = (
                listwise_softmax_loss(
                    predictions,
                    targets,
                    args.listwise_temperature,
                )
                if args.listwise_weight
                else torch.zeros((), device=device)
            )
            topk = (
                topk_pairwise_loss(
                    predictions,
                    targets,
                    args.topk_positive_count,
                    args.topk_pairwise_samples,
                )
                if args.topk_weight
                else torch.zeros((), device=device)
            )
            loss = (
                args.mse_weight * mse
                + args.pairwise_weight * pairwise
                + args.listwise_weight * listwise
                + args.topk_weight * topk
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            totals["total"] += float(loss.item())
            totals["mse"] += float(mse.item())
            totals["pairwise"] += float(pairwise.item())
            totals["listwise"] += float(listwise.item())
            totals["topk"] += float(topk.item())
            batches += 1
        scheduler.step()
        dev_predictions = predict_parts(
            model,
            dev_parts,
            args.point_count,
            args.batch_shapes,
            device,
            use_bfloat16,
        )
        dev_metrics, _ = evaluate_parts(dev_parts, dev_predictions)
        current_score = development_selection_score(dev_metrics)
        row = {
            "epoch": epoch,
            "train_total_loss": totals["total"] / batches,
            "train_mse": totals["mse"] / batches,
            "train_pairwise_loss": totals["pairwise"] / batches,
            "train_listwise_loss": totals["listwise"] / batches,
            "train_topk_loss": totals["topk"] / batches,
            "validation_spearman": dev_metrics["spearman_median"],
            "validation_ndcg_at_5": dev_metrics["ndcg_at_5_median"],
            "validation_top1_area_ratio": dev_metrics[
                "top1_area_ratio_median"
            ],
            "validation_top5_area_ratio": dev_metrics[
                "top5_area_ratio_median"
            ],
            "validation_top10_area_ratio": dev_metrics[
                "top10_area_ratio_median"
            ],
            "validation_top5_within_10pct": dev_metrics[
                "top5_within_10pct_rate"
            ],
            "validation_top10_within_10pct": dev_metrics[
                "top10_within_10pct_rate"
            ],
            "validation_selection_score": current_score,
            "learning_rate": scheduler.get_last_lr()[0],
            "elapsed_seconds": time.monotonic() - started,
        }
        history.append(row)
        (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if current_score > best_score:
            best_score = current_score
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            torch.save({"model_state_dict": best_state, "best_epoch": best_epoch, "config": config},
                       run_dir / "best_model.pt")
            stale = 0
        else:
            stale += 1
        print(
            f"epoch {epoch:03d} loss={row['train_total_loss']:.5f} "
            f"val_spearman={row['validation_spearman']:.4f} "
            f"val_ndcg5={row['validation_ndcg_at_5']:.4f} "
            f"val_top5_ratio={row['validation_top5_area_ratio']:.4f} "
            f"best={best_epoch}",
            flush=True,
        )
        if stale >= args.patience:
            break

    if best_state is None:
        raise RuntimeError("training did not produce a checkpoint")
    model.load_state_dict(best_state)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    test_started = time.monotonic()
    test_predictions = predict_parts(
        model,
        test_parts,
        args.point_count,
        args.batch_shapes,
        device,
        use_bfloat16,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    test_seconds = time.monotonic() - test_started
    test_metrics, test_rows = evaluate_parts(test_parts, test_predictions)
    elapsed = time.monotonic() - started
    config["best_epoch"] = best_epoch
    config["best_selection_score"] = best_score
    config["epochs_completed"] = len(history)
    metrics = {
        "dataset": {
            "fit_dir": str(fit_dir),
            "dev_dir": str(dev_dir),
            "test_dir": str(test_dir),
            "fit_count": len(fit_parts),
            "dev_count": len(dev_parts),
            "test_count": len(test_parts),
            "point_count": args.point_count,
            "direction_count": len(fit_parts[0]["directions"]),
            "target": "45-degree projected support area",
        },
        "model": {
            "architecture": args.architecture,
            "parameters": parameter_count,
            "model_config": model_config,
        },
        "training": {
            "best_epoch": best_epoch,
            "epochs_completed": len(history),
            "elapsed_seconds": elapsed,
            "device": str(device),
            "peak_cuda_allocated_bytes": (
                int(torch.cuda.max_memory_allocated(device))
                if device.type == "cuda"
                else None
            ),
            "peak_cuda_reserved_bytes": (
                int(torch.cuda.max_memory_reserved(device))
                if device.type == "cuda"
                else None
            ),
        },
        "timing": {
            "test_inference_seconds": test_seconds,
            "test_inference_milliseconds_per_part": (
                1000.0 * test_seconds / len(test_parts)
            ),
        },
        "test": test_metrics,
        "test_per_part": test_rows,
    }
    torch.save({
        "model_state_dict": best_state,
        "best_epoch": best_epoch,
        "config": config,
    }, run_dir / "best_model.pt")
    for directory in (run_dir, report_dir):
        (directory / "config.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (directory / "history.json").write_text(
            json.dumps(history, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    (report_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_csv(report_dir / "per_part.csv", test_rows)
    print(json.dumps({
        "name": args.name,
        "best_epoch": best_epoch,
        "elapsed_seconds": round(elapsed, 2),
        "test": test_metrics,
        "run_dir": str(run_dir),
        "report_dir": str(report_dir),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
