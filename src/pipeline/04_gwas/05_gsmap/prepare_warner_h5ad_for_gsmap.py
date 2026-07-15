#!/usr/bin/env python

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path

import anndata as ad
import pandas as pd

BASE = Path(f"{HOCA_DATA}/scDRS/analyses/gsmap_warner_salivary_dfss")
MANIFEST_IN = BASE / "inputs/spatial_manifest/warner_cellxgene_spatial_manifest.tsv"
OUTDIR = BASE / "inputs/processed_h5ad"
MANIFEST_OUT = BASE / "inputs/spatial_manifest/warner_gsmap_manifest.ready.tsv"

def abundance_columns(obs: pd.DataFrame) -> list[str]:
    cols = []
    started = False
    for col in obs.columns:
        if col == "Arterioles":
            started = True
        if started:
            cols.append(col)
        if col == "Venules":
            break
    return cols

def make_unique(names: pd.Series) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for raw in names.astype(str).tolist():
        name = raw if raw and raw != "nan" else "unknown_gene"
        count = seen.get(name, 0)
        out.append(name if count == 0 else f"{name}_{count}")
        seen[name] = count + 1
    return out

def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(MANIFEST_IN, sep="\t")
    rows = []
    for _, row in manifest.iterrows():
        sample = row["sample_name"]
        src = Path(row["h5ad_path"])
        dst = OUTDIR / f"{sample}.warner_gsmap_ready.h5ad"
        adata = ad.read_h5ad(src)
        ab_cols = abundance_columns(adata.obs)
        if not ab_cols:
            raise RuntimeError(f"No abundance columns found in {src}")

        ab = adata.obs[ab_cols].apply(pd.to_numeric, errors="coerce")
        has_ab = ab.notna().any(axis=1)
        in_tissue = adata.obs["in_tissue"].astype(str).eq("1") if "in_tissue" in adata.obs else pd.Series(True, index=adata.obs_names)
        known_celltype = adata.obs["cell_type"].astype(str).ne("unknown") if "cell_type" in adata.obs else pd.Series(True, index=adata.obs_names)
        keep = in_tissue & has_ab & known_celltype
        sub = adata[keep.to_numpy()].copy()
        sub_ab = ab.loc[keep].fillna(0)
        sub.obs["author_top1_celltype"] = sub_ab.idxmax(axis=1).astype(str).to_numpy()
        sub.obs["author_top1_abundance"] = sub_ab.max(axis=1).astype(float).to_numpy()
        sub.obs["author_coarse_celltype"] = sub.obs["cell_type"].astype(str).to_numpy()
        sub.obs["sample_name"] = sample
        sub.obs_names = [f"{sample}_{x}" for x in sub.obs_names.astype(str)]

        sub.var["ensembl_id_original"] = sub.var_names.astype(str)
        if "feature_name" in sub.var:
            sub.var_names = make_unique(sub.var["feature_name"])
        sub.var_names_make_unique()
        sub.layers["counts"] = sub.X.copy()
        sub.write_h5ad(dst, compression="gzip")

        coarse_n = sub.obs["author_coarse_celltype"].nunique()
        fine_n = sub.obs["author_top1_celltype"].nunique()
        rows.append(
            {
                **row.to_dict(),
                "processed_h5ad_path": str(dst),
                "annotation_coarse": "author_coarse_celltype",
                "annotation_fine": "author_top1_celltype",
                "data_layer": "counts",
                "spatial_key": "spatial",
                "n_obs_processed": sub.n_obs,
                "n_vars_processed": sub.n_vars,
                "n_coarse_celltypes": coarse_n,
                "n_fine_celltypes": fine_n,
            }
        )
        print(f"{sample}: kept {sub.n_obs}/{adata.n_obs} spots, coarse={coarse_n}, fine={fine_n}")
    pd.DataFrame(rows).to_csv(MANIFEST_OUT, sep="\t", index=False)
    print(f"Wrote {MANIFEST_OUT}")

if __name__ == "__main__":
    main()
