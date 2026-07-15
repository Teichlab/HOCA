#!/usr/bin/env python
"""Aggregate the six-tier anatomical paths behind ED Fig. 1c from the atlas obs.

For each anatomical path (tier_1 … tier_6) the panel needs, per subset, how many samples
and cells sit on it. The two subsets it draws are the full healthy + disease atlas
("joint_full") and the healthy reference alone ("healthy_ref"). This writes the table
ed1c_tier1_6_path_hierarchy.py reads.
"""

from __future__ import annotations

import os
from pathlib import Path

import anndata as ad
import pandas as pd

HOCA_DATA = os.environ.get("HOCA_DATA", "data")

JOINT_H5AD = Path(f"{HOCA_DATA}/h5ad/Joint_all_lineages_Disease_annotated.h5ad")
HEALTHY_H5AD = Path(f"{HOCA_DATA}/h5ad/Joint_all_lineages_Healthy_annotated.h5ad")
OUT = Path(f"{HOCA_DATA}/h5ad/Figure1_QC/tier_hierarchy_review/hoca_tier1_6_paths.tsv")

TIERS = [f"tier_{i}" for i in range(1, 7)]
SAMPLE_KEY = "sample_batch"


def paths_for_subset(obs: pd.DataFrame, dataset: str) -> pd.DataFrame:
    cols = TIERS + [SAMPLE_KEY]
    df = obs[cols].astype("string").fillna("na")
    grouped = (
        df.groupby(TIERS, observed=True)
        .agg(cells=(SAMPLE_KEY, "size"), samples=(SAMPLE_KEY, "nunique"))
        .reset_index()
    )
    grouped.insert(0, "dataset", dataset)
    return grouped


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)

    healthy = ad.read_h5ad(HEALTHY_H5AD, backed="r").obs
    joint = ad.read_h5ad(JOINT_H5AD, backed="r").obs

    table = pd.concat(
        [
            paths_for_subset(joint, "joint_full"),
            paths_for_subset(healthy, "healthy_ref"),
        ],
        ignore_index=True,
    )
    table.to_csv(OUT, sep="\t", index=False)
    print(f"{len(table)} paths -> {OUT}")


if __name__ == "__main__":
    main()
