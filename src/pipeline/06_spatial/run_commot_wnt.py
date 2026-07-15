#!/usr/bin/env python3

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import commot as ct

ROOT = Path(f"{HOCA_DATA}/bin2cell/Gingiva")
OUT = ROOT / "current_analysis" / "COMMOT_WNT_HG"
TAB = OUT / "tables"
INTER = OUT / "intermediate"

SAMPLE = "HG"
H5AD_ROOT = ROOT / "current_analysis" / "tacco_gingiva"
CCF_TABLE = (
    ROOT
    / "current_analysis"
    / "CCF_EpiTop1_BM0_CTminus1"
    / "TNFRSF11B_FIB_full_axis"
    / "tables"
    / "HG_PG1_TNFRSF11B_FIB_cells_with_full_CCF.csv.gz"
)

DB_NAME = "customWNT"
DIS_THR = 120.0
CCF_BINS = np.linspace(-1.0, 1.0, 17)
CCF_CENTERS = (CCF_BINS[:-1] + CCF_BINS[1:]) / 2

def make_wnt_database() -> pd.DataFrame:
    rows: list[tuple[str, str, str]] = []
    canonical_ligs = ["WNT10A", "WNT7B", "WNT3", "WNT3A", "WNT2B", "WNT6"]
    canonical_recs = ["FZD1", "FZD2", "FZD5", "FZD7", "LRP5", "LRP6"]
    noncanonical_ligs = ["WNT5A", "WNT5B", "WNT11", "WNT16", "WNT4"]
    noncanonical_recs = ["ROR1", "ROR2", "RYK", "FZD2", "FZD5", "FZD6"]
    inhibitory_ligs = ["DKK1", "DKK2", "DKK3", "DKK4"]
    inhibitory_recs = ["LRP5", "LRP6"]
    sfrp_ligs = ["SFRP1", "SFRP2", "SFRP4", "SFRP5"]
    sfrp_recs = ["FZD1", "FZD2", "FZD5", "FZD7"]
    for lig in canonical_ligs:
        for rec in canonical_recs:
            rows.append((lig, rec, "canonical_WNT"))
    for lig in noncanonical_ligs:
        for rec in noncanonical_recs:
            rows.append((lig, rec, "noncanonical_WNT"))
    for lig in inhibitory_ligs:
        for rec in inhibitory_recs:
            rows.append((lig, rec, "WNT_negative_regulator"))
    for lig in sfrp_ligs:
        for rec in sfrp_recs:
            rows.append((lig, rec, "WNT_negative_regulator"))
    return pd.DataFrame(rows, columns=["ligand", "receptor", "pathway"]).drop_duplicates()

def list_tissues() -> list[str]:
    root = H5AD_ROOT / SAMPLE
    return sorted(p.parent.name for p in root.glob(f"{SAMPLE}_tissue_*/*_level3_level4.h5ad"))

def h5ad_path(tissue: str) -> Path:
    return next((H5AD_ROOT / SAMPLE / tissue).glob("*_level3_level4.h5ad"))

def load_mask(tissue: str, ccf: pd.DataFrame, ligrec: pd.DataFrame) -> sc.AnnData:
    path = h5ad_path(tissue)
    adata = sc.read_h5ad(path)
    sub_ccf = ccf[ccf["tissue"].eq(tissue)].set_index("cell_id")
    common = adata.obs_names.intersection(sub_ccf.index)
    adata = adata[common].copy()
    sub_ccf = sub_ccf.loc[adata.obs_names]
    adata.obs["CCF_EpiTop1_BM0_CTminus1"] = sub_ccf["CCF_EpiTop1_BM0_CTminus1"].to_numpy(float)
    adata.obs["CCF_bin"] = np.digitize(adata.obs["CCF_EpiTop1_BM0_CTminus1"], CCF_BINS, right=False) - 1
    adata.obs.loc[adata.obs["CCF_EpiTop1_BM0_CTminus1"] >= 1, "CCF_bin"] = len(CCF_CENTERS) - 1
    keep = adata.obs["CCF_bin"].between(0, len(CCF_CENTERS) - 1).to_numpy()
    adata = adata[keep].copy()
    adata.obs["CCF_bin_center"] = adata.obs["CCF_bin"].map(lambda i: float(CCF_CENTERS[int(i)]))
    if "spatial" not in adata.obsm:
        adata.obsm["spatial"] = adata.obs[["x_hires", "y_hires"]].to_numpy(float)

    genes = sorted(set(ligrec["ligand"]).union(ligrec["receptor"]))
    present = [g for g in genes if g in adata.var_names]
    adata = adata[:, present].copy()
    return adata

def run_one(tissue: str, ccf: pd.DataFrame, ligrec: pd.DataFrame, save_h5ad: bool = False) -> None:
    start = time.time()
    adata = load_mask(tissue, ccf, ligrec)
    available = set(adata.var_names)
    filt_ligrec = ligrec[ligrec["ligand"].isin(available) & ligrec["receptor"].isin(available)].copy()
    filt_ligrec.to_csv(TAB / f"{tissue}_COMMOT_customWNT_database_used.csv", index=False)

    print(
        f"[{tissue}] n={adata.n_obs}, genes={adata.n_vars}, "
        f"LR_pairs={len(filt_ligrec)}, dis_thr={DIS_THR}",
        flush=True,
    )
    ct.tl.spatial_communication(
        adata,
        database_name=DB_NAME,
        df_ligrec=filt_ligrec,
        pathway_sum=True,
        heteromeric=False,
        dis_thr=DIS_THR,
        cot_eps_p=0.1,
        cot_nitermax=2000,
    )

    sender = adata.obsm[f"commot-{DB_NAME}-sum-sender"].copy()
    receiver = adata.obsm[f"commot-{DB_NAME}-sum-receiver"].copy()
    sender.index = adata.obs_names
    receiver.index = adata.obs_names

    coord_cols = [c for c in ["x_hires", "y_hires", "x_fullres", "y_fullres"] if c in adata.obs.columns]
    cell = adata.obs[["CCF_EpiTop1_BM0_CTminus1", "CCF_bin", "CCF_bin_center"] + coord_cols].copy()
    cell["cell_id"] = adata.obs_names
    cell["sample"] = SAMPLE
    cell["tissue"] = tissue
    for col in sender.columns:
        cell[f"sender__{col.removeprefix('s-')}"] = sender[col].to_numpy(float)
    for col in receiver.columns:
        cell[f"receiver__{col.removeprefix('r-')}"] = receiver[col].to_numpy(float)
    cell.to_csv(TAB / f"{tissue}_COMMOT_WNT_cell_scores.csv.gz", index=False)

    if save_h5ad:
        adata.write_h5ad(INTER / f"{tissue}_COMMOT_WNT_result.h5ad", compression="gzip")
    print(f"[{tissue}] done in {(time.time() - start) / 60:.2f} min", flush=True)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tissues", default="all", help="all or comma-separated tissue names.")
    parser.add_argument("--save-h5ad", action="store_true")
    args = parser.parse_args()
    for d in [TAB, INTER]:
        d.mkdir(parents=True, exist_ok=True)

    ligrec = make_wnt_database()
    ligrec.to_csv(TAB / "COMMOT_customWNT_database_full.csv", index=False)
    ccf = pd.read_csv(CCF_TABLE)
    if args.tissues == "all":
        tissues = list_tissues()
    else:
        tissues = [t.strip() for t in args.tissues.split(",") if t.strip()]
    for tissue in tissues:
        run_one(tissue, ccf, ligrec, save_h5ad=args.save_h5ad)

if __name__ == "__main__":
    main()
