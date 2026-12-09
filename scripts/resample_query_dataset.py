#!/usr/bin/env python3
"""Resample a source-only dataset without changing its splits or supervision."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from scripts.build_query_dataset import write_json_atomic
from tools.build_query_support_labels import build_query_support_labels

LABEL_KEYS = ('directions', 'projected_area_mm2', 'query_ids', 'feasible',
              'violation_counts', 'source_contact_counts', 'landing_contact_counts')


def resample(task):
    old, new, old_record, config, count = task
    seed = int.from_bytes(hashlib.sha256(old.stem.encode()).digest()[:8], 'little')
    arrays, metadata = build_query_support_labels(
        old, Path(old_record['mesh_path']), [], config['limits'],
        **{key: config[key] for key in (
            'label_mode', 'include_feature_queries', 'include_support_region_queries',
            'include_all_support_source_query', 'max_feature_queries', 'max_support_queries',
            'minimum_query_points', 'direction_limit')},
        resample_point_count=count, resample_seed=seed,
    )
    with np.load(old) as original:
        for key in LABEL_KEYS:
            if not np.array_equal(arrays[key], original[key]):
                raise ValueError(f'{old}: changed {key}; refusing to replace supervision')
    if metadata['queries'] != old_record['queries']:
        raise ValueError(f'{old}: changed query definitions')
    for key in ('source_face_offsets', 'source_face_indices', 'landing_face_offsets',
                'landing_face_indices'):
        del arrays[key]
    metadata = {**old_record, **metadata, 'label_file': str(new), 'resample_seed': seed}
    new.parent.mkdir(parents=True, exist_ok=True)
    temp = new.with_suffix('.tmp.npz')
    np.savez_compressed(temp, **arrays)
    temp.replace(new)
    write_json_atomic(new.with_suffix('.json'), metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--point-count', type=int, default=8192)
    parser.add_argument('--jobs', type=int, default=24)
    parser.add_argument('--limit-per-split', type=int)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if output == source or (output / 'manifest.json').exists():
        parser.error('output must differ from source and have no completed manifest')
    if min(args.point_count, args.jobs) < 1 or (args.limit_per_split is not None and args.limit_per_split < 1):
        parser.error('counts must be positive')
    config = json.loads((source / 'manifest.json').read_text())
    if config['label_mode'] != 'source_only':
        parser.error('this script requires source_only labels')
    by_id = {str(row['job_id']): row for row in config['records']}
    settings = {key: val for key, val in config.items() if key != 'records'}
    tasks = []
    for split in ('fit', 'dev', 'test'):
        paths = sorted((source / split).glob('*.npz'))[:args.limit_per_split]
        if not paths:
            raise ValueError(f'no input labels for {split}')
        for path in paths:
            tasks.append((path, output / split / path.name, by_id[path.stem], settings,
                          args.point_count))
    if len({task[0].stem for task in tasks}) != len(tasks):
        raise ValueError('part occurs in more than one split')
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(resample, task) for task in tasks]
        records = []
        for future in as_completed(futures):
            records.append(future.result())
            if len(records) % 50 == 0 or len(records) == len(tasks):
                print(f'{len(records)}/{len(tasks)} parts verified', flush=True)
    sizes = {s: sum(task[1].parent.name == s for task in tasks) for s in ('fit', 'dev', 'test')}
    write_json_atomic(output / 'manifest.json', {
        'status': 'complete', 'source': str(source), 'point_count': args.point_count,
        'split_counts': sizes, 'part_count': len(records), 'label_mode': config['label_mode'],
        'query_count': sum(row['query_count'] for row in records),
        'records': sorted(records, key=lambda row: row['job_id']),
    })


if __name__ == '__main__':
    main()
