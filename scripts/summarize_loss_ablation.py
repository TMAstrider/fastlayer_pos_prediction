#!/usr/bin/env python3
"""Summarize the fixed 6848-part loss ablation and draw evaluation curves."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

EXPERIMENTS = [
    {
        "id": "A",
        "name": "ablation_A_pairwise_6848_do005",
        "description": "普通 pairwise only",
    },
    {
        "id": "B",
        "name": "ablation_B_pairwise_topk_6848_do005",
        "description": "普通 pairwise + Top-K pairwise",
    },
    {
        "id": "C",
        "name": "ablation_C_hit_global_topk_pairwise_6848_do005",
        "description": "Hit + 全局 listwise + Top-K + 普通 pairwise",
    },
    {
        "id": "D",
        "name": "topk_hit_6848_do005_v10_scratch_topk",
        "description": "Hit + 全局 listwise + Top-K",
    },
    {
        "id": "E",
        "name": "ablation_E_hit_global_6848_do005",
        "description": "Hit + 全局 listwise",
    },
]

TABLE_FIELDS = [
    "id",
    "name",
    "description",
    "step",
    "top1_within_5pct",
    "top5_within_5pct",
    "top10_within_5pct",
    "top1_area_ratio_median",
    "top5_area_ratio_median",
    "top1_regret_median",
    "top5_regret_median",
    "spearman_median",
    "ndcg_at_5_median",
    "acceptable_in_top5_mean",
    "inference_ms_per_part",
    "target_hit_cv_reference",
    "best_balanced_step",
    "best_balanced_top1_within_5pct",
    "best_balanced_top5_within_5pct",
    "best_balanced_top10_within_5pct",
    "best_balanced_top1_area_ratio_median",
    "best_balanced_spearman_median",
    "best_balanced_ndcg_at_5_median",
]


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def row_at_step(history: list[dict[str, Any]], step: int) -> dict[str, Any]:
    matching = [row for row in history if int(row.get("step", -1)) == step]
    if len(matching) != 1:
        raise ValueError(f"expected one history row at step {step}, found {len(matching)}")
    return matching[0]


def load_experiment(item: dict[str, str], target_step: int) -> tuple[dict, list]:
    run_dir = ROOT / "runs" / item["name"]
    report_dir = ROOT / "reports" / item["name"]
    history_path = run_dir / "history.json"
    if not history_path.is_file():
        raise FileNotFoundError(f"missing history for {item['id']}: {history_path}")
    history = read_json(history_path)
    row = row_at_step(history, target_step)
    config = read_json(
        report_dir / "config.json"
        if (report_dir / "config.json").is_file()
        else run_dir / "config.json"
    )
    metrics_path = report_dir / "metrics.json"
    final_metrics = read_json(metrics_path) if metrics_path.is_file() else {}
    timing = final_metrics.get("timing", {})
    final_last_metrics = None
    if item["id"] == "D":
        last_report = (
            ROOT
            / "reports"
            / "ablation_D_final_step10580"
            / "metrics.json"
        )
        if last_report.is_file():
            payload = read_json(last_report)
            final_last_metrics = {
                "step": payload.get("checkpoint_epoch"),
                "metrics": payload.get("test"),
                "timing": payload.get("timing"),
            }

    # Show metric stability across the common second half without mixing
    # checkpoint selection into the fixed-step comparison.
    reference_rows = [
        float(history_row["validation_top5_within_5pct"])
        for history_row in history
        if int(history_row.get("step", 0)) >= target_step // 2
    ]
    mean = sum(reference_rows) / len(reference_rows)
    variance = sum((value - mean) ** 2 for value in reference_rows) / len(reference_rows)
    cv = (variance ** 0.5 / mean) if mean else None
    candidates = [
        history_row
        for history_row in history
        if int(history_row.get("step", 0)) <= target_step
    ]

    def topk_average(history_row: dict[str, Any]) -> float:
        return (
            float(history_row["validation_top1_within_5pct"])
            + float(history_row["validation_top5_within_5pct"])
            + float(history_row["validation_top10_within_5pct"])
        ) / 3.0

    best_balanced_row = max(candidates, key=topk_average)
    best_by_metric = {}
    for output_name, history_key in (
        ("top1_within_5pct", "validation_top1_within_5pct"),
        ("top5_within_5pct", "validation_top5_within_5pct"),
        ("top10_within_5pct", "validation_top10_within_5pct"),
        ("spearman_median", "validation_spearman"),
        ("ndcg_at_5_median", "validation_ndcg_at_5"),
    ):
        peak = max(candidates, key=lambda history_row: history_row[history_key])
        best_by_metric[output_name] = {
            "step": int(peak["step"]),
            "value": float(peak[history_key]),
        }

    summary = {
        "id": item["id"],
        "name": item["name"],
        "description": item["description"],
        "step": target_step,
        "top1_within_5pct": row["validation_top1_within_5pct"],
        "top5_within_5pct": row["validation_top5_within_5pct"],
        "top10_within_5pct": row["validation_top10_within_5pct"],
        "top1_area_ratio_median": row["validation_top1_area_ratio"],
        "top5_area_ratio_median": row["validation_top5_area_ratio"],
        "top1_regret_median": row["validation_top1_regret"],
        "top5_regret_median": row["validation_top5_regret"],
        "spearman_median": row["validation_spearman"],
        "ndcg_at_5_median": row["validation_ndcg_at_5"],
        "acceptable_in_top5_mean": row.get(
            "validation_acceptable_in_top5_mean"
        ),
        "inference_ms_per_part": timing.get(
            "test_model_forward_milliseconds_per_part"
        ),
        "target_hit_cv_reference": cv,
        "loss_weights": {
            key: config.get(key, 0.0)
            for key in (
                "pairwise_weight",
                "topk_weight",
                "hit_weight",
                "global_listwise_weight",
                "coverage_weight",
                "mse_weight",
                "listwise_weight",
            )
        },
        "training_elapsed_seconds": final_metrics.get("training", {}).get(
            "elapsed_seconds"
        ),
        "best_step": final_metrics.get("training", {}).get("best_epoch"),
        "final_best_checkpoint_metrics": final_metrics.get("test", {}).get("network"),
        "full_five_epoch_final_checkpoint": final_last_metrics,
        "best_balanced_step": int(best_balanced_row["step"]),
        "best_balanced_topk_average": topk_average(best_balanced_row),
        "best_balanced_top1_within_5pct": best_balanced_row[
            "validation_top1_within_5pct"
        ],
        "best_balanced_top5_within_5pct": best_balanced_row[
            "validation_top5_within_5pct"
        ],
        "best_balanced_top10_within_5pct": best_balanced_row[
            "validation_top10_within_5pct"
        ],
        "best_balanced_top1_area_ratio_median": best_balanced_row[
            "validation_top1_area_ratio"
        ],
        "best_balanced_spearman_median": best_balanced_row[
            "validation_spearman"
        ],
        "best_balanced_ndcg_at_5_median": best_balanced_row[
            "validation_ndcg_at_5"
        ],
        "best_by_metric": best_by_metric,
    }
    return summary, history


def write_csv(path: Path, summaries: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TABLE_FIELDS)
        writer.writeheader()
        for summary in summaries:
            writer.writerow({key: summary.get(key) for key in TABLE_FIELDS})


def save_line_chart(
    path: Path,
    histories: dict[str, list[dict[str, Any]]],
    specs: list[tuple[str, str]],
    ylabel: str,
    title: str,
    percent: bool = False,
) -> None:
    fig, axis = plt.subplots(figsize=(10, 5.4))
    for experiment_id, history in histories.items():
        steps = [row["step"] for row in history]
        for key, label in specs:
            if key not in history[0]:
                continue
            values = [row[key] for row in history]
            if percent:
                values = [100.0 * value for value in values]
            suffix = f" ({label})" if len(specs) > 1 else ""
            axis.plot(steps, values, marker="o", linewidth=1.5, label=f"{experiment_id}{suffix}")
    axis.set_title(title)
    axis.set_xlabel("Optimizer step")
    axis.set_ylabel(ylabel)
    axis.grid(alpha=0.25)
    axis.legend(ncol=min(3, len(histories)), fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_tensorboard_loss_curve(
    path: Path,
    event_dirs: dict[str, Path],
) -> bool:
    try:
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )
    except ImportError:
        return False

    fig, axis = plt.subplots(figsize=(10, 5.4))
    plotted = False
    for experiment_id, event_dir in event_dirs.items():
        if not event_dir.is_dir():
            continue
        accumulator = EventAccumulator(
            str(event_dir), size_guidance={"scalars": 0}
        )
        accumulator.Reload()
        tags = accumulator.Tags().get("scalars", [])
        for tag in (
            "train/optimization/total_loss",
            "train/objectives/pairwise",
            "train/objectives/legacy_topk",
            "train/objectives/top1_hit",
            "train/objectives/top5_global_listwise",
        ):
            if tag not in tags:
                continue
            events = accumulator.Scalars(tag)
            if not events:
                continue
            steps = [event.step for event in events]
            values = [event.value for event in events]
            axis.plot(
                steps,
                values,
                linewidth=0.8,
                alpha=0.8,
                label=f"{experiment_id} {tag.rsplit('/', 1)[-1]}",
            )
            plotted = True
    if not plotted:
        plt.close(fig)
        return False
    axis.set_title("Training objectives from TensorBoard events")
    axis.set_xlabel("Optimizer step")
    axis.set_ylabel("Loss")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return True


def pct(value: float | None, digits: int = 1) -> str:
    return "—" if value is None else f"{100.0 * value:.{digits}f}%"


def number(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def write_report(
    output: Path,
    summaries: list[dict[str, Any]],
    has_loss_curve: bool,
) -> None:
    rows = []
    for item in summaries:
        rows.append(
            "| "
            + " | ".join(
                [
                    item["id"],
                    item["description"],
                    pct(item["top1_within_5pct"]),
                    pct(item["top5_within_5pct"]),
                    pct(item["top10_within_5pct"]),
                    number(item["top1_area_ratio_median"]),
                    number(item["top1_regret_median"], 4),
                    number(item["spearman_median"]),
                    number(item["ndcg_at_5_median"]),
                    number(item["inference_ms_per_part"], 1),
                ]
            )
            + " |"
        )
    best_rows = []
    for item in summaries:
        best_rows.append(
            "| "
            + " | ".join(
                [
                    item["id"],
                    str(item["best_balanced_step"]),
                    pct(item["best_balanced_top1_within_5pct"]),
                    pct(item["best_balanced_top5_within_5pct"]),
                    pct(item["best_balanced_top10_within_5pct"]),
                    number(item["best_balanced_topk_average"]),
                    number(item["best_balanced_top1_area_ratio_median"]),
                    number(item["best_balanced_spearman_median"]),
                ]
            )
            + " |"
        )

    markdown = f"""# 6848 零件 loss 消融

统一比较点为 step 10,000。数据固定为 6348 个训练零件和 500 个测试零件；
网络为 32,768 点 `point_direction`，三卡 DDP、每卡 batch 1、dropout 0.05。
所有实验从随机初始化开始，使用相同种子和优化参数。

| 实验 | Loss 组合 | Top-1 ≤5% | Top-5 ≤5% | Top-10 ≤5% | Top-1 面积比 | Top-1 regret | Spearman | NDCG@5 | 推理 ms/件 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

面积比、面积 regret、Spearman 和 NDCG 使用 500 个测试零件的中位数。
Top-K 命中率是测试零件比例。推理耗时来自每组训练完成的最终测试报告；
它与 step 10,000 权重不同，因此只比较模型开销，不参与质量排序。

## 中途最佳 checkpoint

“综合最佳”取该实验在 step 10,000 以内，Top-1、Top-5、Top-10 ≤5%
三项命中率平均最高的一次评估。它是基于已经查看多次的测试零件挑出的峰值，
适合描述可达上限，不等于独立测试成绩。

| 实验 | 最佳 step | Top-1 ≤5% | Top-5 ≤5% | Top-10 ≤5% | 三项均值 | Top-1 面积比 | Spearman |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(best_rows)}

各实验还有不同峰值：例如有些 checkpoint 的 Top-1 更高，有些的 Top-5 或
全局 Spearman 更高；它们不存在一个 checkpoint 同时占满所有指标。

## 曲线

![Top-K](holdout_topk.png)

![排名指标](holdout_ranking.png)

![面积 regret](holdout_regret.png)
"""
    if has_loss_curve:
        markdown += "\n![训练目标](objective_losses.png)\n"
    d_summary = next(item for item in summaries if item["id"] == "D")
    d_final = d_summary.get("full_five_epoch_final_checkpoint")
    if d_final:
        metrics = d_final["metrics"]
        markdown += f"""
## D 的完整 5-epoch 最终权重

重新评估 D 的 `last_model.pt`（step {d_final['step']}）：
Top-1 ≤5% 为 {pct(metrics['top1_within_5pct_rate'])}，
Top-5 ≤5% 为 {pct(metrics['top5_within_5pct_rate'])}，
Top-10 ≤5% 为 {pct(metrics['top10_within_5pct_rate'])}，
Spearman 中位数 {number(metrics['spearman_median'])}，
NDCG@5 中位数 {number(metrics['ndcg_at_5_median'])}。
"""
    (output / "README.md").write_text(markdown, encoding="utf-8")

    html_rows = []
    for item in summaries:
        html_rows.append(
            "<tr>"
            f"<td>{item['id']}</td><td>{item['description']}</td>"
            f"<td>{pct(item['top1_within_5pct'])}</td>"
            f"<td>{pct(item['top5_within_5pct'])}</td>"
            f"<td>{pct(item['top10_within_5pct'])}</td>"
            f"<td>{number(item['top1_area_ratio_median'])}</td>"
            f"<td>{number(item['top1_regret_median'], 4)}</td>"
            f"<td>{number(item['spearman_median'])}</td>"
            f"<td>{number(item['ndcg_at_5_median'])}</td>"
            f"<td>{number(item['inference_ms_per_part'], 1)}</td>"
            "</tr>"
        )
    curve_html = """
<img src="holdout_topk.png" alt="Top-K">
<img src="holdout_ranking.png" alt="Ranking">
<img src="holdout_regret.png" alt="Regret">
"""
    if has_loss_curve:
        curve_html += '<img src="objective_losses.png" alt="Objectives">\n'
    html = f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<title>6848 loss ablation</title>
<style>
body {{ font: 15px/1.55 system-ui, sans-serif; max-width: 1180px; margin: 32px auto; padding: 0 20px; color: #17202a; }}
h1 {{ margin-bottom: 8px; }} .muted {{ color: #5c6670; }}
table {{ width: 100%; border-collapse: collapse; margin: 24px 0; font-variant-numeric: tabular-nums; }}
th, td {{ border-bottom: 1px solid #d9dee4; padding: 9px 7px; text-align: right; white-space: nowrap; }}
th:nth-child(1), td:nth-child(1), th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
th {{ background: #f3f5f7; position: sticky; top: 0; }}
img {{ display: block; width: 100%; max-width: 1080px; margin: 18px auto; border: 1px solid #e1e5e9; }}
</style>
<h1>6848 零件 loss 消融</h1>
<p class="muted">统一比较点：step 10,000；32,768 点；6348 train / 500 test；指标为测试集零件中位数或命中比例。</p>
<table>
<thead><tr><th>实验</th><th>Loss</th><th>Top-1 ≤5%</th><th>Top-5 ≤5%</th>
<th>Top-10 ≤5%</th><th>Top-1 面积比</th><th>Top-1 regret</th>
<th>Spearman</th><th>NDCG@5</th><th>推理 ms/件</th></tr></thead>
<tbody>{''.join(html_rows)}</tbody>
</table>
{curve_html}
</html>
"""
    (output / "index.html").write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=int, default=10000)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/loss_ablation_6848_2026-12-16"),
    )
    args = parser.parse_args()
    summaries = []
    histories = {}
    for item in EXPERIMENTS:
        summary, history = load_experiment(item, args.step)
        summaries.append(summary)
        histories[item["id"]] = history

    output = (ROOT / args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "summary.csv", summaries)
    (output / "summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    save_line_chart(
        output / "holdout_topk.png",
        histories,
        [
            ("validation_top1_within_5pct", "top1"),
            ("validation_top5_within_5pct", "top5"),
            ("validation_top10_within_5pct", "top10"),
        ],
        "Parts within 5% of oracle (%)",
        "Holdout Top-K coverage by optimizer step",
        percent=True,
    )
    save_line_chart(
        output / "holdout_ranking.png",
        histories,
        [("validation_spearman", "Spearman"), ("validation_ndcg_at_5", "NDCG@5")],
        "Median score",
        "Holdout global ranking by optimizer step",
    )
    save_line_chart(
        output / "holdout_regret.png",
        histories,
        [
            ("validation_top1_regret", "Top-1"),
            ("validation_top5_regret", "Top-5"),
        ],
        "Median area regret",
        "Holdout area regret by optimizer step",
    )
    has_loss_curve = write_tensorboard_loss_curve(
        output / "objective_losses.png",
        {
            item["id"]: ROOT / "runs" / item["name"] / "tensorboard"
            for item in EXPERIMENTS
        },
    )
    write_report(output, summaries, has_loss_curve)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
