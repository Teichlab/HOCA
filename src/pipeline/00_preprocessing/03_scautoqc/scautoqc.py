#!/usr/bin/env python
import os
import sys

HOCA_DATA = os.environ.get("HOCA_DATA", "data")

# HOCA — automated QC (sctk / scAutoQC): min_genes=10 -> sctk.calculate_qc ->
# sctk.run_scrublet -> QC clustering -> cellwise & clusterwise thresholds
# (n_counts, n_genes, percent_mito, scrublet_score).
#
# Studies and samples are read from a tab-separated sample sheet with columns
# study_id and sample_id (one library per row); scAutoQC is applied per sample
# and the passing cells are merged per study.
# ----------------------------------------------------------------------------

import numpy as np
import pandas as pd
import scanpy as sc
import sctk
import tables

sc.settings.verbosity = 3


def cellbender_h5(sample_dir, sample_id):
    return os.path.join(sample_dir, "cellbender", f"{sample_id}_output_filtered.h5")


def load_studies(sample_sheet):
    df = pd.read_csv(sample_sheet, sep="\t", dtype=str)
    missing = {"study_id", "sample_id"} - set(df.columns)
    if missing:
        raise ValueError(f"{sample_sheet} must contain columns study_id, sample_id")
    return [
        {"study_id": study_id, "sample_ids": group["sample_id"].tolist()}
        for study_id, group in df.groupby("study_id", sort=False)
    ]


def repair_cellbender_h5(orig_h5):
    """
    If scanpy cannot read the CellBender h5 directly,
    patch in a /matrix/features/genome field.
    """
    try:
        _ = sc.read_10x_h5(orig_h5)
        print(f"[OK] readable: {orig_h5}")
    except Exception as e:
        print(f"[WARN] read failed, trying repair: {orig_h5}")
        print(f"       reason: {e}")

        fixed_h5 = orig_h5.replace(".h5", ".fixed.h5")
        tables.copy_file(orig_h5, fixed_h5, overwrite=True)

        with tables.open_file(fixed_h5, "r+") as f:
            n = f.get_node("/matrix/features")
            n_genes = f.get_node("/matrix/shape")[0]
            if "genome" not in n:
                f.create_array(n, "genome", np.repeat("GRCh38", n_genes))

        os.replace(fixed_h5, orig_h5)
        print(f"[OK] repaired in place: {orig_h5}")


def pre_save(adata):
    """
    Avoid object dtype errors when writing h5ad.
    """
    for col in adata.obs.columns:
        if adata.obs[col].dtype == "O":
            adata.obs[col] = adata.obs[col].astype(str)

    for col in adata.var.columns:
        if adata.var[col].dtype == "O":
            adata.var[col] = adata.var[col].astype(str)

    return adata


def run_scautoqc(adata):
    # 1. QC metrics
    sctk.calculate_qc(adata)

    # 2. scrublet
    sctk.run_scrublet(adata, inplace=True)

    # 3. QC clustering
    metrics_list = [
        "log1p_n_counts",
        "log1p_n_genes",
        "percent_mito",
        "percent_ribo",
        "percent_hb",
        "scrublet_score",
        "bh_pval",
    ]
    metrics_list = [x for x in metrics_list if x in adata.obs.columns and adata.obs[x].nunique() > 1]

    sctk.generate_qc_clusters(adata, metrics=metrics_list, res=1)

    # 4. cellwise QC thresholds
    metrics = {
        "n_counts": (200, None, "log", "min_only", 0.1),
        "n_genes": (200, None, "log", "min_only", 0.1),
        "percent_mito": (0.01, 30, "log", "max_only", 0.1),
        "scrublet_score": (None, 0.3, "linear", "max_only", 0.95),
    }
    sctk.cellwise_qc(adata, metrics=metrics)

    # 5. clusterwise QC
    sctk.clusterwise_qc(adata)

    return adata


def qc_one_sample(sample_id, study_id, h5_path, sample_outdir):
    sc.settings.figdir = sample_outdir

    repair_cellbender_h5(h5_path)

    adata = sc.read_10x_h5(h5_path)
    adata.var_names_make_unique()
    adata.obs["sample_id_raw"] = sample_id
    adata.obs["study_id_raw"] = study_id

    sc.pp.filter_cells(adata, min_genes=10)
    n_input = adata.n_obs

    adata = run_scautoqc(adata)

    # int labels for plotting/filtering
    for col in ["cell_passed_qc", "cluster_passed_qc"]:
        if col in adata.obs.columns:
            adata.obs[col + "_int"] = adata.obs[col].astype(int)

    plot_vars = ["n_counts", "n_genes", "percent_mito", "percent_hb", "scrublet_score", "bh_pval"]
    plot_vars = [x for x in plot_vars if x in adata.obs.columns]

    if len(plot_vars) > 0:
        sc.pl.violin(
            adata,
            plot_vars,
            jitter=0.4,
            multi_panel=True,
            save=f"_{study_id}_{sample_id}_beforeQC.png",
            show=False
        )

    if "X_umap_qc" in adata.obsm.keys():
        sc.pl.embedding(
            adata,
            "X_umap_qc",
            color=["cell_passed_qc_int", "cluster_passed_qc_int"],
            save=f"_{study_id}_{sample_id}_QC_clustering.png",
            show=False
        )

    mask = (
        (adata.obs["cell_passed_qc_int"] == 1) &
        (adata.obs["cluster_passed_qc_int"] == 1)
    )
    adata_qc = adata[mask].copy()
    n_passed = adata_qc.n_obs

    if adata_qc.n_obs > 0 and len(plot_vars) > 0:
        plot_vars_qc = [x for x in plot_vars if x in adata_qc.obs.columns]
        sc.pl.violin(
            adata_qc,
            plot_vars_qc,
            jitter=0.4,
            multi_panel=True,
            save=f"_{study_id}_{sample_id}_afterQC.png",
            show=False
        )

    adata_full = pre_save(adata.copy())
    adata_full.write(
        os.path.join(sample_outdir, f"{sample_id}_scAutoQC_full.h5ad"),
        compression="gzip"
    )

    adata_qc = pre_save(adata_qc)
    adata_qc.write(
        os.path.join(sample_outdir, f"{sample_id}_scAutoQC_filtered.h5ad"),
        compression="gzip"
    )

    pd.Series(adata_qc.obs_names).to_csv(
        os.path.join(sample_outdir, f"{sample_id}_passed_barcodes.csv"),
        index=False,
        header=False
    )

    return adata_qc, n_input, n_passed


def qc_one_study(study_id, sample_ids):
    base_dir = f"{HOCA_DATA}/Datahub/{study_id}"
    out_base = os.path.join(base_dir, "scAutoQC_results")
    os.makedirs(out_base, exist_ok=True)

    passed_holder = []
    summary_rows = []

    for sample_id in sample_ids:
        print(f"\n========== {study_id} / {sample_id} ==========")

        sample_dir = os.path.join(base_dir, sample_id)
        h5_path = cellbender_h5(sample_dir, sample_id)

        if not os.path.exists(h5_path):
            print(f"[SKIP] missing file: {h5_path}")
            summary_rows.append({
                "sample_id": sample_id,
                "input_cells": np.nan,
                "passed_cells": np.nan,
                "status": "missing_h5"
            })
            continue

        sample_outdir = os.path.join(out_base, sample_id)
        os.makedirs(sample_outdir, exist_ok=True)

        try:
            adata_qc, n_input, n_passed = qc_one_sample(
                sample_id, study_id, h5_path, sample_outdir
            )

            if adata_qc.n_obs > 0:
                passed_holder.append(adata_qc)

            summary_rows.append({
                "sample_id": sample_id,
                "input_cells": n_input,
                "passed_cells": n_passed,
                "status": "done"
            })
            print(f"[DONE] {sample_id}: input={n_input}, passed={n_passed}")

        except Exception as e:
            print(f"[FAIL] {sample_id}: {e}")
            summary_rows.append({
                "sample_id": sample_id,
                "input_cells": np.nan,
                "passed_cells": np.nan,
                "status": f"failed: {e}"
            })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(out_base, f"{study_id}_scAutoQC_summary.csv"), index=False)

    if len(passed_holder) == 0:
        print("\n[WARN] no sample produced passed cells, merged file not written.")
        return

    if len(passed_holder) == 1:
        adata_merged = passed_holder[0].copy()
    else:
        adata_merged = passed_holder[0].concatenate(
            passed_holder[1:],
            index_unique="-",
            join="outer"
        )

    adata_merged = pre_save(adata_merged)
    merged_path = os.path.join(out_base, f"{study_id}_scAutoQC_merged_filtered.h5ad")
    adata_merged.write(merged_path, compression="gzip")
    print(f"\n[OK] merged file saved: {merged_path}")


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: scautoqc.py <sample_sheet.tsv>  (columns: study_id, sample_id)")
    for study in load_studies(sys.argv[1]):
        qc_one_study(study["study_id"], study["sample_ids"])


if __name__ == "__main__":
    main()
