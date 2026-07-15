#!/usr/bin/env python3

"""TACCO cell-type mapping of the gingival Visium HD sections.

The healthy (HG) and periodontitis (PG1) sections are both mapped against the same
gingival single-cell reference at level 3 and level 4.
"""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


import csv
import gc
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import tacco as tc

ANNOTATION_KEYS = ["celltype_level3", "celltype_level4"]

BASE_DIR = Path(f"{HOCA_DATA}/bin2cell/Gingiva")
GINGIVA_REF_IN = Path(
    f"{HOCA_DATA}/h5ad/TACCO_reference/gingiva.h5ad"
)
OUTDIR = BASE_DIR / "current_analysis/tacco_gingiva"
REF_OUTDIR = OUTDIR / "reference_h5ad"
RUN_LABEL = "gingiva"
INPUT_SUFFIX = "qc"
# One capture area per condition, carrying one gingival tissue block per donor. The ROIs
# below are those blocks.
SAMPLE_CONFIG = {
    "HG": {
        "rois": [1, 2, 3, 4, 5],
        "per_roi_dir": BASE_DIR
        / "HG/bin2cell_nuclei/bin2cell_nuclei_loose/per_roi_cells",
        "ref_key": "gingiva",
        "run_label": "gingiva",
    },
    "PG1": {
        "rois": [1, 2, 3, 4],
        "per_roi_dir": BASE_DIR
        / "PG1/bin2cell_nuclei/bin2cell_nuclei_loose/per_roi_cells",
        "ref_key": "gingiva",
        "run_label": "gingiva",
    },
}


def to_count_csr(mat, name: str, allow_round: bool) -> sp.csr_matrix:
    if sp.issparse(mat):
        out = mat.tocsr(copy=True)
        data = out.data
        if np.any(data < 0):
            raise ValueError(f"{name}: counts contain negative values")
        if data.size and not np.allclose(data, np.rint(data), atol=1e-6):
            if not allow_round:
                raise ValueError(f"{name}: counts are not integer-valued")
            out.data = np.rint(out.data)
        out.data = out.data.astype(np.float32, copy=False)
        return out

    arr = np.asarray(mat)
    if np.any(arr < 0):
        raise ValueError(f"{name}: counts contain negative values")
    if arr.size and not np.allclose(arr, np.rint(arr), atol=1e-6):
        if not allow_round:
            raise ValueError(f"{name}: counts are not integer-valued")
        arr = np.rint(arr)
    return sp.csr_matrix(arr.astype(np.float32))

def set_counts_and_lognorm(adata: ad.AnnData, source, name: str, allow_round: bool) -> ad.AnnData:
    counts = to_count_csr(source, name=name, allow_round=allow_round)
    adata.layers["counts"] = counts
    adata.X = counts.copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    if sp.issparse(adata.X):
        adata.X = adata.X.tocsr()
        adata.X.data = adata.X.data.astype(np.float32, copy=False)
    else:
        adata.X = np.asarray(adata.X, dtype=np.float32)
    return adata

def clean_reference(reference: ad.AnnData) -> ad.AnnData:
    if "counts" not in reference.layers:
        raise ValueError("Reference does not contain layers['counts']")
    for key in ANNOTATION_KEYS + ["celltype_level2"]:
        if key not in reference.obs.columns:
            raise ValueError(f"Reference obs does not contain {key!r}")

    valid = pd.Series(True, index=reference.obs_names)
    for key in ANNOTATION_KEYS:
        labels = reference.obs[key].astype(str).str.strip()
        valid &= reference.obs[key].notna() & labels.ne("") & labels.str.lower().ne("nan") & labels.str.lower().ne("none")
    reference = reference[valid].copy()
    for key in ["celltype_level1", "celltype_level2", "celltype_level3", "celltype_level4"]:
        if key in reference.obs.columns:
            reference.obs[key] = pd.Categorical(reference.obs[key].astype(str).str.strip())
    return reference

def majority_mapping(reference: ad.AnnData, source_key: str, target_key: str) -> pd.Series:
    rows = []
    for label, sub in reference.obs.groupby(source_key, observed=True):
        target = sub[target_key].astype(str).value_counts().idxmax()
        rows.append((str(label), target))
    return pd.Series(dict(rows), name=f"{target_key}_from_{source_key}")

def h5ad_safe(value):
    if isinstance(value, pd.Series):
        return value.to_dict()
    if isinstance(value, pd.DataFrame):
        return value.astype(str).to_dict()
    if isinstance(value, dict):
        return {k: h5ad_safe(v) for k, v in value.items()}
    return value

def sanitize_uns_for_h5ad(adata: ad.AnnData) -> None:
    adata.uns = {k: h5ad_safe(v) for k, v in adata.uns.items()}

def count_table(values: pd.Series, name: str, total: int | None = None) -> pd.DataFrame:
    out = values.astype(str).value_counts().rename_axis("cell_type").reset_index(name=name)
    if total is None:
        total = int(out[name].sum())
    out[f"{name}_fraction"] = out[name] / total
    return out

def spatial_xy(adata: ad.AnnData) -> tuple[np.ndarray, np.ndarray]:
    if {"x_hires", "y_hires"}.issubset(adata.obs.columns):
        return adata.obs["x_hires"].to_numpy(dtype=float), adata.obs["y_hires"].to_numpy(dtype=float)
    coords = np.asarray(adata.obsm["spatial"], dtype=float)
    return coords[:, 0], coords[:, 1]

def save_categorical_plot(
    query: ad.AnnData,
    key: str,
    out_png: Path,
    title: str,
    top_n: int | None = None,
) -> None:
    x, y = spatial_xy(query)
    labels_series = query.obs[key].astype(str)
    counts = labels_series.value_counts()
    if top_n is not None and len(counts) > top_n:
        keep = set(counts.head(top_n).index)
        labels_series = labels_series.where(labels_series.isin(keep), other="Other")
        counts = labels_series.value_counts()

    labels = counts.index.tolist()
    colors = list(plt.get_cmap("tab20").colors) + list(plt.get_cmap("tab20b").colors) + list(plt.get_cmap("tab20c").colors)
    color_map = {label: colors[i % len(colors)] for i, label in enumerate(labels)}

    fig, ax = plt.subplots(figsize=(8.8, 6.0))
    labels_array = labels_series.to_numpy()
    for label in reversed(labels):
        mask = labels_array == label
        ax.scatter(
            x[mask],
            y[mask],
            s=3,
            c=[color_map[label]],
            linewidths=0,
            alpha=0.85,
            label=f"{label} ({counts[label]})",
        )
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, markerscale=3, fontsize=7)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)

def add_tacco_obs_columns(
    query: ad.AnnData,
    annotation_key: str,
    mapping_to_level3: pd.Series | None,
    mapping_to_level2: pd.Series,
) -> None:
    result_key = f"TACCO_{annotation_key}"
    frac = query.obsm[result_key]
    if not isinstance(frac, pd.DataFrame):
        frac = pd.DataFrame(frac, index=query.obs_names)
    frac = frac.apply(pd.to_numeric, errors="coerce")
    empty_assignment = frac.isna().all(axis=1) | frac.fillna(0).sum(axis=1).le(0)
    frac = frac.fillna(0).astype(np.float32)
    query.obsm[result_key] = frac

    top_key = f"TACCO_top1_{annotation_key}"
    top_frac_key = f"TACCO_top1_fraction_{annotation_key}"
    top = pd.DataFrame(index=query.obs_names)
    top[top_key] = frac.idxmax(axis=1).astype(str).values
    top[top_frac_key] = frac.max(axis=1).astype(float).values
    top.loc[empty_assignment, top_key] = "Unknown"
    top.loc[empty_assignment, top_frac_key] = 0.0

    if mapping_to_level3 is not None:
        top[f"TACCO_top1_celltype_level3_from_{annotation_key}"] = top[top_key].map(mapping_to_level3).fillna("Unknown").values
    top[f"TACCO_top1_celltype_level2_from_{annotation_key}"] = top[top_key].map(mapping_to_level2).fillna("Unknown").values

    frac_cols = frac.copy()
    prefix = "TACCO_l3__" if annotation_key == "celltype_level3" else "TACCO_l4__"
    frac_cols.columns = [f"{prefix}{col}" for col in frac_cols.columns]
    query.obs = pd.concat([query.obs, top, frac_cols], axis=1).copy()

def run_tacco_one_key(
    query: ad.AnnData,
    reference: ad.AnnData,
    annotation_key: str,
    mappings: dict[str, pd.Series],
) -> None:
    result_key = f"TACCO_{annotation_key}"
    reconstruction_key = f"rec_{annotation_key}"
    ref_labels = reference.obs[annotation_key].astype(str)
    ref_counts = np.asarray(reference.layers["counts"].sum(axis=1)).ravel()
    prior = pd.DataFrame({annotation_key: ref_labels.values, "total_counts": ref_counts})
    type_prior = prior.groupby(annotation_key, observed=True)["total_counts"].sum()
    type_prior = type_prior[type_prior > 0]
    type_prior = (type_prior / type_prior.sum()).astype(float)

    print(f"  running TACCO {annotation_key} with {len(type_prior):,} categories", flush=True)
    tc.tl.annotate(
        query,
        reference,
        annotation_key=annotation_key,
        result_key=result_key,
        reconstruction_key=reconstruction_key,
        counts_location=("layer", "counts"),
        annotation_prior=type_prior,
        multi_center=10,
        bisections=0,
    )
    add_tacco_obs_columns(
        query,
        annotation_key,
        mappings.get(f"{annotation_key}->celltype_level3"),
        mappings[f"{annotation_key}->celltype_level2"],
    )

def write_summaries_and_figures(
    query: ad.AnnData,
    reference: ad.AnnData,
    common_genes: pd.Index,
    tissue_dir: Path,
    tissue_name: str,
    run_label: str,
    reference_h5ad: Path,
) -> dict:
    figures = tissue_dir / "figures"
    tables = tissue_dir / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    result = {"tissue": tissue_name, "n_cells": query.n_obs, "outdir": str(tissue_dir)}
    for annotation_key in ANNOTATION_KEYS:
        top_key = f"TACCO_top1_{annotation_key}"
        top_frac_key = f"TACCO_top1_fraction_{annotation_key}"
        result_key = f"TACCO_{annotation_key}"

        top_summary = count_table(query.obs[top_key], "n_cells", total=query.n_obs)
        top_summary.to_csv(tables / f"{tissue_name}_TACCO_{annotation_key}_top1_summary.csv", index=False)
        prob = query.obsm[result_key]
        pd.DataFrame(
            {
                "cell_type": prob.columns.astype(str),
                "mean_fraction": prob.mean(axis=0).to_numpy(dtype=float),
                "median_fraction": prob.median(axis=0).to_numpy(dtype=float),
                "max_fraction": prob.max(axis=0).to_numpy(dtype=float),
                "top1_n_cells": [int(query.obs[top_key].astype(str).eq(label).sum()) for label in prob.columns.astype(str)],
            }
        ).sort_values("mean_fraction", ascending=False).to_csv(
            tables / f"{tissue_name}_TACCO_{annotation_key}_probability_summary.csv",
            index=False,
        )

        save_categorical_plot(
            query,
            top_key,
            figures / f"{tissue_name}_TACCO_{annotation_key}_top1_top30_spatial.png",
            f"{tissue_name} TACCO {annotation_key} top1",
            top_n=30,
        )
        save_categorical_plot(
            query,
            f"TACCO_top1_celltype_level2_from_{annotation_key}",
            figures / f"{tissue_name}_TACCO_{annotation_key}_collapsed_level2_spatial.png",
            f"{tissue_name} TACCO {annotation_key} collapsed to level2",
        )
        count_table(query.obs[f"TACCO_top1_celltype_level2_from_{annotation_key}"], "n_cells", total=query.n_obs).to_csv(
            tables / f"{tissue_name}_TACCO_{annotation_key}_collapsed_level2_summary.csv",
            index=False,
        )
        if annotation_key == "celltype_level4":
            save_categorical_plot(
                query,
                f"TACCO_top1_celltype_level3_from_{annotation_key}",
                figures / f"{tissue_name}_TACCO_{annotation_key}_collapsed_level3_spatial.png",
                f"{tissue_name} TACCO {annotation_key} collapsed to level3",
            )
            count_table(query.obs[f"TACCO_top1_celltype_level3_from_{annotation_key}"], "n_cells", total=query.n_obs).to_csv(
                tables / f"{tissue_name}_TACCO_{annotation_key}_collapsed_level3_summary.csv",
                index=False,
            )

        result[f"{annotation_key}_mean_top1_fraction"] = float(query.obs[top_frac_key].mean())
        for _, row in count_table(query.obs[f"TACCO_top1_celltype_level2_from_{annotation_key}"], "n_cells", total=query.n_obs).iterrows():
            result[f"{annotation_key}_level2_{row['cell_type']}_fraction"] = row["n_cells_fraction"]

    with (tables / f"{tissue_name}_TACCO_{run_label}_run_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["metric", "value"])
        writer.writeheader()
        writer.writerow({"metric": "query_cells", "value": query.n_obs})
        writer.writerow({"metric": "input_suffix", "value": INPUT_SUFFIX})
        writer.writerow({"metric": "run_label", "value": run_label})
        writer.writerow({"metric": "reference_h5ad", "value": str(reference_h5ad)})
        writer.writerow({"metric": "reference_cells", "value": reference.n_obs})
        writer.writerow({"metric": "common_genes", "value": len(common_genes)})
        for annotation_key in ANNOTATION_KEYS:
            writer.writerow({"metric": f"{annotation_key}_categories", "value": reference.obs[annotation_key].nunique()})
    return result


def load_reference(in_path: Path, ref_name: str) -> ad.AnnData:
    print(f"Preparing reference {ref_name}", flush=True)
    reference = ad.read_h5ad(in_path)
    reference.var_names_make_unique()
    reference = clean_reference(reference)
    print(f"  {ref_name}: {reference.n_obs:,} cells", flush=True)
    return reference

def prepare_refs() -> dict[str, dict]:
    specs = {
        "gingiva": {"in_path": GINGIVA_REF_IN},
    }
    refs = {}
    for ref_name, spec in specs.items():
        reference = load_reference(spec["in_path"], ref_name)
        refs[ref_name] = {
            "adata": reference,
            "path": spec["in_path"],
            "mappings": {
                "celltype_level3->celltype_level2": majority_mapping(
                    reference, "celltype_level3", "celltype_level2"
                ),
                "celltype_level4->celltype_level3": majority_mapping(
                    reference, "celltype_level4", "celltype_level3"
                ),
                "celltype_level4->celltype_level2": majority_mapping(
                    reference, "celltype_level4", "celltype_level2"
                ),
            },
        }
    return refs

def write_qc_summary(input_rows: list[dict]) -> None:
    tables = OUTDIR / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(input_rows).to_csv(tables / "qc_input_h5ad_summary.csv", index=False)

    raw_rows = []
    for sample, cfg in SAMPLE_CONFIG.items():
        for roi in cfg["rois"]:
            tissue = f"{sample}_tissue_{roi}"
            raw = cfg["per_roi_dir"] / f"{tissue}_cdata_nuclei_loose_raw.h5ad"
            qc = cfg["per_roi_dir"] / f"{tissue}_cdata_nuclei_loose_qc.h5ad"
            row = {"sample": sample, "tissue": tissue, "raw_h5ad": str(raw), "qc_h5ad": str(qc)}
            for suffix, path in [("raw", raw), ("qc", qc)]:
                if path.exists():
                    a = ad.read_h5ad(path, backed="r")
                    row[f"n_{suffix}_cells"] = int(a.n_obs)
                    row[f"n_{suffix}_genes"] = int(a.n_vars)
                    a.file.close()
            if row.get("n_raw_cells") and row.get("n_qc_cells"):
                row["qc_removed_cells"] = int(row["n_raw_cells"] - row["n_qc_cells"])
                row["qc_retained_fraction"] = float(row["n_qc_cells"] / row["n_raw_cells"])
            raw_rows.append(row)
    pd.DataFrame(raw_rows).to_csv(tables / "raw_vs_qc_cell_count_summary.csv", index=False)

def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    refs = prepare_refs()

    combined_rows = []
    input_rows = []
    for sample, cfg in SAMPLE_CONFIG.items():
        ref_info = refs[cfg["ref_key"]]
        reference_base = ref_info["adata"]
        mappings = ref_info["mappings"]

        for roi in cfg["rois"]:
            tissue = f"{sample}_tissue_{roi}"
            print(f"\n=== {tissue} with {cfg['ref_key']} ===", flush=True)
            query_h5ad = cfg["per_roi_dir"] / f"{tissue}_cdata_nuclei_loose_{INPUT_SUFFIX}.h5ad"
            if not query_h5ad.exists():
                raise FileNotFoundError(query_h5ad)
            tissue_dir = OUTDIR / sample / tissue
            tissue_dir.mkdir(parents=True, exist_ok=True)

            query = ad.read_h5ad(query_h5ad)
            query.var_names_make_unique()
            query = set_counts_and_lognorm(query, query.X, name=tissue, allow_round=True)
            common_genes = query.var_names.intersection(reference_base.var_names)
            print(
                f"  query cells={query.n_obs:,}; query genes={query.n_vars:,}; "
                f"common genes={len(common_genes):,}; ref cells={reference_base.n_obs:,}",
                flush=True,
            )
            input_rows.append(
                {
                    "sample": sample,
                    "tissue": tissue,
                    "input_h5ad": str(query_h5ad),
                    "input_suffix": INPUT_SUFFIX,
                    "reference_key": cfg["ref_key"],
                    "reference_h5ad": str(ref_info["path"]),
                    "n_qc_cells": int(query.n_obs),
                    "n_query_genes": int(query.n_vars),
                    "n_common_genes": int(len(common_genes)),
                    "n_reference_cells": int(reference_base.n_obs),
                }
            )

            query = query[:, common_genes].copy()
            reference = reference_base[:, common_genes].copy()
            reference = set_counts_and_lognorm(
                reference, reference.layers["counts"], name=cfg["ref_key"], allow_round=False
            )

            for annotation_key in ANNOTATION_KEYS:
                run_tacco_one_key(query, reference, annotation_key, mappings)

            sanitize_uns_for_h5ad(query)
            row = write_summaries_and_figures(
                query, reference_base, common_genes, tissue_dir, tissue,
                run_label=cfg["run_label"], reference_h5ad=ref_info["path"],
            )
            row["sample"] = sample
            row["reference_key"] = cfg["ref_key"]
            row["reference_h5ad"] = str(ref_info["path"])
            row["input_h5ad"] = str(query_h5ad)
            combined_rows.append(row)

            out_h5ad = tissue_dir / f"{tissue}_cdata_nuclei_loose_{INPUT_SUFFIX}_tacco_{cfg['run_label']}_level3_level4.h5ad"
            if out_h5ad.exists():
                out_h5ad.unlink()
            query.write_h5ad(out_h5ad)
            print(f"  wrote {out_h5ad}", flush=True)

            del query, reference
            gc.collect()

    write_qc_summary(input_rows)
    pd.DataFrame(combined_rows).to_csv(OUTDIR / f"HG_PG1_tissues_{RUN_LABEL}_level3_level4_summary.csv", index=False)
    (OUTDIR / "README.md").write_text(
        "\n".join(
            [
                "# TACCO gingival reference",
                "",
                f"- Run label: `{RUN_LABEL}`",
                f"- Reference: gingival single-cell ref `{GINGIVA_REF_IN}` (same reference for HG and PG1).",
                "- Query input: existing bin2cell nuclei-loose `*_qc.h5ad` files.",
                "- Samples: HG tissues 1-5 and PG1 tissues 1-4.",
                "- Annotation keys: `celltype_level3`, `celltype_level4`.",
            ]
        ),
        encoding="utf-8",
    )
    print(f"\nDone. Wrote outputs under {OUTDIR}", flush=True)


if __name__ == "__main__":
    main()
