"""Embed h5ad rows with the sparse oral scGPT backend."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from oracle.features import matrix_path_from_layer
from oracle.h5ad_io import read_csr_rows, read_index, read_obs_column, read_obs_columns, read_var_names
from oracle.scgpt_backend import embed_sparse_matrix


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5ad", required=True)
    parser.add_argument("--model-dir", default="models/scGPT-human")
    parser.add_argument("--out-npy", required=True)
    parser.add_argument("--out-obs-csv")
    parser.add_argument("--out-stats-json")
    parser.add_argument("--matrix-layer", default="counts")
    parser.add_argument("--obs-filter-column")
    parser.add_argument("--obs-filter-value")
    parser.add_argument("--obs-columns", nargs="*", default=[])
    parser.add_argument("--max-cells", type=int)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=1200)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--use-fast-transformer", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    obs_names = read_index(args.h5ad).astype(str)
    if args.obs_filter_column:
        values = read_obs_column(args.h5ad, args.obs_filter_column).astype(str)
        if args.obs_filter_value is None:
            raise ValueError("--obs-filter-value is required with --obs-filter-column")
        rows = np.flatnonzero(values == str(args.obs_filter_value)).astype(np.int64)
    else:
        rows = np.arange(len(obs_names), dtype=np.int64)
    if args.max_cells is not None and args.max_cells > 0:
        rows = rows[: args.max_cells]

    x = read_csr_rows(args.h5ad, matrix_path_from_layer(args.matrix_layer), rows)
    var_names = read_var_names(args.h5ad)
    emb, stats = embed_sparse_matrix(
        x,
        var_names,
        model_dir=args.model_dir,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=args.device,
        use_fast_transformer=args.use_fast_transformer,
        num_workers=args.num_workers,
    )

    out_npy = Path(args.out_npy)
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, emb)

    stats.update(
        {
            "h5ad": str(args.h5ad),
            "model_dir": str(args.model_dir),
            "matrix_layer": args.matrix_layer,
            "obs_filter_column": args.obs_filter_column,
            "obs_filter_value": args.obs_filter_value,
            "batch_size": args.batch_size,
            "max_length": args.max_length,
        }
    )
    stats_path = Path(args.out_stats_json) if args.out_stats_json else out_npy.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    if args.out_obs_csv:
        columns = list(dict.fromkeys(args.obs_columns))
        obs = read_obs_columns(args.h5ad, columns) if columns else pd.DataFrame(index=np.arange(len(obs_names)))
        obs.insert(0, "obs_name", obs_names)
        obs.iloc[rows].to_csv(args.out_obs_csv, index=False)

    print(out_npy)
    print(stats_path)


if __name__ == "__main__":
    main()
