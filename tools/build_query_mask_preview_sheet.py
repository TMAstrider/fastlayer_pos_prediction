#!/usr/bin/env python3
"""Compose the three rendered panels from a single preview request."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.output_dir.resolve()
    result = json.loads((root / "result.json").read_text(encoding="utf-8"))
    image_dir = root / "images"
    names = [("query", "1. User query"), ("conditioned", "2. With query: recommended Top-1"), ("no_condition", "3. No query: recommended Top-1")]
    images = []
    for name, _ in names:
        source = Image.open(image_dir / f"{name}.png").convert("RGBA")
        background = Image.new("RGBA", source.size, "#f8fafb")
        background.alpha_composite(source)
        images.append(background.convert("RGB"))
    width = 720
    height = 590
    margin = 28
    canvas = Image.new("RGB", (width * 3 + margin * 4, height + 195), "#f5f7f8")
    draw = ImageDraw.Draw(canvas)
    try:
        title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 30)
        label = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
        body = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    except OSError:
        title = label = body = ImageFont.load_default()
    query_id = result["query_id"]
    draw.text((margin, 18), f"Query-conditioned pose handoff | {query_id}", fill="#1d3039", font=title)
    draw.text((margin, 63), "Same part, same sampled points and candidate directions; only the query mask changes.", fill="#344c57", font=body)
    for column, ((name, label_text), image) in enumerate(zip(names, images)):
        x = margin + column * (width + margin)
        fitted = image.copy()
        fitted.thumbnail((width - 20, height - 20), Image.Resampling.LANCZOS)
        canvas.paste(fitted, (x + (width - fitted.width) // 2, 105 + (height - fitted.height) // 2))
        draw.text((x + 12, 105 + height + 12), label_text, fill="#1d3039", font=label)
        if name != "query":
            panel = result["panels"][name]
            status = "PASS" if panel["top1_actual_feasible"] else "FAIL"
            draw.text((x + 12, 105 + height + 46), f"{status} | direction {panel['top1_direction_index']} | protected-face violations {panel['top1_violation_count']}", fill="#344c57", font=body)
    output = root / "query_three_way.png"
    canvas.save(output)
    print(output)


if __name__ == "__main__":
    main()
