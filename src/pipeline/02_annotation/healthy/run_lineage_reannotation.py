#!/usr/bin/env python
"""Annotate the healthy reference, one lineage at a time.

Each lineage is re-integrated with scVI on its own cells, clustered with Leiden --
first at 0.5 and 1.0, then recursively splitting the clusters that carry more than
one state -- and the resulting clusters are mapped to cell-state labels.

The per-lineage settings -- the object, the scVI epochs and batch size, the UMAP
neighbours and min_dist, the recursive split chain and the cluster-to-label map --
live in lineage_config.py.

    python run_lineage_reannotation.py            # all lineages
    python run_lineage_reannotation.py t_cell     # one lineage
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import scanpy as sc

sys.path.insert(0, str(next(p / "_shared" for p in Path(__file__).resolve().parents if (p / "_shared").is_dir())))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import annotation  # noqa: E402
from lineage_config import LEIDEN_BASE, LEIDEN_PREFIX, LINEAGES  # noqa: E402

HOCA_DATA = os.environ.get("HOCA_DATA", "data")


def resolve(path: str) -> str:
    return path.format(HOCA_DATA=HOCA_DATA)


def run(name: str, cfg: dict) -> None:
    print(f"\n=== {name} ===", flush=True)

    adata = sc.read_h5ad(resolve(cfg["input"]))

    annotation.annotate_qc_genes(adata)
    annotation.select_hvgs(adata)
    annotation.score_cell_cycle(adata)
    annotation.run_scvi(adata, cfg["max_epochs"], cfg["batch_size"])
    annotation.embed(adata, cfg["n_neighbors"], cfg["min_dist"])
    annotation.cluster(adata, LEIDEN_BASE, LEIDEN_PREFIX, cfg["restrict"])

    annotation.apply_labels(adata, cfg["label_source"], cfg["labels"], cfg["label_col"])

    print(adata.obs[cfg["label_col"]].value_counts().to_string(), flush=True)

    outputs = [resolve(o) for o in cfg["outputs"]]
    annotated = [o for o in outputs if not o.endswith("_clean.h5ad")]
    clean = [o for o in outputs if o.endswith("_clean.h5ad")]

    for path in annotated:
        adata.write_h5ad(path)
        print(f"wrote {path}", flush=True)

    if clean:
        drop = list(cfg.get("drop_labels", ["LowQ"]))
        if cfg.get("drop_clusters"):
            adata = adata[~adata.obs[cfg["label_source"]].astype(str).isin(cfg["drop_clusters"])].copy()
        adata = annotation.drop_labels(adata, drop)
        for path in clean:
            adata.write_h5ad(path, compression="gzip")
            print(f"wrote {path}", flush=True)


def main() -> None:
    wanted = sys.argv[1:] or list(LINEAGES)
    for name in wanted:
        run(name, LINEAGES[name])


if __name__ == "__main__":
    main()
