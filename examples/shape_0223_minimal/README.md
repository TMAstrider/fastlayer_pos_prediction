# Shape 0223 minimal query inference

Fixed-input reproduction for the weekly-report case:

```text
shape_0223__442a4ddd085a
query_id: feature_internal_cylinder_0002
```

The package contains:

- `part.stl`: original 19,218-triangle part mesh
- `query.json`: the 218 protected internal-cylinder faces
- `fixed_input.npz`: the exact 4096 points, normals and query mask used by the
  weekly-report comparison
- `expected_result.json`: expected conditioned and zero-mask Top-1 results

Run from the repository root:

```bash
python examples/shape_0223_minimal/reproduce.py
```

The script reads the existing inference bundle from:

```text
runs/query_head_fast_source_only_932_all_100_test_v2_2026-11-25/inference_bundle
```

Use `--bundle` to point to a different exported bundle.

Expected conditioned result:

```text
direction index: 107
query violation probability: 0.466086
protected-face violation count: 0
source-only check: PASS
```

This example intentionally reuses `fixed_input.npz`. Re-sampling `part.stl`
would create a different 4096-point query mask and may produce a different
recommendation.
