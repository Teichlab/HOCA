#!/usr/bin/env python
"""Annotate the joint healthy + disease atlas, one lineage at a time.

Same procedure as the healthy side: scVI on the lineage's own cells, Leiden at 0.5
and 1.0, then the recursive splits that lineage needs, then the cluster-to-label map.
The disease cells make the clusters finer, so the joint run carries its own split
chains and label maps -- they are in lineage_config.py.

    python run_lineage_annotation.py            # all lineages
    python run_lineage_annotation.py t_cell     # one lineage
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

    if cfg.get("fix_celltype_level4"):
        annotation.fix_labels(adata, "celltype_level4", cfg["fix_celltype_level4"])

    annotation.apply_labels(adata, cfg["label_source"], cfg["labels"], cfg["label_col"])

    if cfg.get("build_celltype_joint"):
        annotation.build_celltype_joint(
            adata, cfg["label_source"], cfg["labels"], replace=cfg.get("celltype_joint_fix")
        )

    print(adata.obs[cfg["label_col"]].value_counts().to_string(), flush=True)

    for path in (resolve(o) for o in cfg["outputs"]):
        adata.write_h5ad(path)
        print(f"wrote {path}", flush=True)

    # The non-glandular epithelium is split into its malignant and non-malignant objects;
    # each is the input of a lineage of its own.
    for label, out in cfg.get("split_outputs", {}).items():
        sub = adata[adata.obs[cfg["label_col"]].astype(str).eq(label)].copy()
        path = resolve(out)
        sub.write_h5ad(path, compression="gzip")
        print(f"wrote {path} ({sub.n_obs:,} cells)", flush=True)


def run_order(names: list[str]) -> list[str]:
    """A lineage whose input is another lineage's split output has to run after it."""
    produced_by = {
        out: name for name, cfg in LINEAGES.items() for out in cfg.get("split_outputs", {}).values()
    }
    ordered: list[str] = []

    def add(name: str) -> None:
        if name in ordered:
            return
        source = produced_by.get(LINEAGES[name]["input"])
        if source is not None and source != name:
            add(source)
        ordered.append(name)

    for name in names:
        add(name)
    return ordered


def main() -> None:
    wanted = sys.argv[1:] or list(LINEAGES)
    for name in run_order(wanted):
        run(name, LINEAGES[name])


if __name__ == "__main__":
    main()
