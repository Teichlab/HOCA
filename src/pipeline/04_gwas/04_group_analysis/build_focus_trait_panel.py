#!/usr/bin/env python3

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(f"{HOCA_DATA}/scDRS")
BASE = ROOT / "analyses/dental_periodontal_focus"
PANEL = BASE / "inputs/focus_trait_panel.tsv"
EXISTING_GENE_PVAL = ROOT / "oral_traits_plus_glide.gene.pval.tsv"
MAGMA_EXTRA = BASE / "magma_extra"
ENV_BIN = Path(f"{HOCA_DATA}/software/envs/scdrs/bin")

def read_two_col(path: Path, trait: str) -> pd.Series:
    df = pd.read_csv(path, sep="\t")
    if "GENE" not in df.columns or trait not in df.columns:
        raise KeyError(f"{path} does not contain GENE and {trait}")
    out = df[["GENE", trait]].dropna().copy()
    out[trait] = pd.to_numeric(out[trait], errors="coerce")
    out = out.dropna()
    out = out[(out[trait] > 0) & (out[trait] <= 1)]
    out[trait] = out[trait].clip(lower=1e-300, upper=1 - 1e-15)
    return out.drop_duplicates("GENE").set_index("GENE")[trait]

def load_trait_series(trait: str, needs_magma: bool, existing: pd.DataFrame) -> pd.Series:
    if not needs_magma and trait in existing.columns:
        out = existing[["GENE", trait]].dropna().copy()
        out[trait] = pd.to_numeric(out[trait], errors="coerce")
        out = out.dropna()
        out = out[(out[trait] > 0) & (out[trait] <= 1)]
        out[trait] = out[trait].clip(lower=1e-300, upper=1 - 1e-15)
        return out.drop_duplicates("GENE").set_index("GENE")[trait]

    path = MAGMA_EXTRA / "traits" / trait / f"{trait}.gene.pval.tsv"
    if not path.exists():
        raise FileNotFoundError(path)
    return read_two_col(path, trait)

def split_gs(gs_file: Path, split_dir: Path, traits: list[str]) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    rows = {}
    with gs_file.open() as handle:
        header = handle.readline()
        if not header.startswith("TRAIT\t"):
            raise ValueError(f"Unexpected gs header in {gs_file}: {header!r}")
        for line in handle:
            if not line.strip():
                continue
            trait = line.split("\t", 1)[0]
            rows[trait] = line
    missing = [trait for trait in traits if trait not in rows]
    if missing:
        raise ValueError(f"Traits missing from munged gs: {missing}")
    for trait in traits:
        with (split_dir / f"{trait}.gs").open("w") as out:
            out.write(header)
            out.write(rows[trait])

def main() -> None:
    BASE.joinpath("gene_sets/split").mkdir(parents=True, exist_ok=True)
    BASE.joinpath("tables").mkdir(parents=True, exist_ok=True)

    panel = pd.read_csv(PANEL, sep="\t")
    traits = panel["trait"].tolist()
    existing = pd.read_csv(EXISTING_GENE_PVAL, sep="\t")

    series = []
    for row in panel.itertuples(index=False):
        series.append(load_trait_series(row.trait, bool(row.needs_magma), existing).rename(row.trait))

    genes = set(series[0].index)
    for s in series[1:]:
        genes &= set(s.index)
    genes = sorted(genes)
    if len(genes) < 10000:
        raise RuntimeError(f"Unexpectedly small gene intersection: {len(genes)}")

    merged = pd.DataFrame({"GENE": genes})
    for s in series:
        merged[s.name] = s.reindex(genes).to_numpy()

    out_gene_pval = BASE / "gene_sets/focus_dental_periodontal_traits.gene.pval.tsv"
    out_gs = BASE / "gene_sets/focus_dental_periodontal_traits.gs"
    merged.to_csv(out_gene_pval, sep="\t", index=False)

    subprocess.run(
        [
            str(ENV_BIN / "scdrs"),
            "munge-gs",
            "--pval-file",
            str(out_gene_pval),
            "--weight",
            "uniform",
            "--n-max",
            "1000",
            "--out-file",
            str(out_gs),
        ],
        check=True,
    )
    split_gs(out_gs, BASE / "gene_sets/split", traits)

    summary = panel.copy()
    summary["n_gene_intersection"] = len(genes)
    summary.to_csv(BASE / "tables/focus_trait_panel.with_gene_counts.tsv", sep="\t", index=False)
    print(f"Wrote {out_gene_pval}")
    print(f"Wrote {out_gs}")
    print(f"n_traits={len(traits)} n_genes={len(genes)}")

if __name__ == "__main__":
    main()
