#!/usr/bin/env python3

"""Compute lineage-internal exclusive markers and dotplot candidate genes.

The original notebook function materializes `adata.to_df()`, which is too
large for the B/T joint lineage h5ads. This script uses sparse matrix group
operations and processes one lineage at a time.
"""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from dataclasses import dataclass
from pathlib import Path
import re

import anndata as ad
import matplotlib as mpl

mpl.use("Agg")
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "DejaVu Sans"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp

HEALTHY_DIR = Path(f"{HOCA_DATA}/h5ad/healthy_lineages_plotting")
DISEASE_DIR = Path(f"{HOCA_DATA}/h5ad/disease_lineages_plotting")
OUT_ROOT = Path(f"{HOCA_DATA}/h5ad/lineage_exclusive_markers")
TABLE_DIR = OUT_ROOT / "tables"
FIG_DIR = OUT_ROOT / "dotplots"
FORCE_RECOMPUTE = True

LOWQ_RE = re.compile(r"(?:lowq|low\s*q|lowq_r2|doublet|doulet)", re.IGNORECASE)

FC_THRESHOLD = 2.0
MIN_EXPR_FRACTION = 0.10
MAX_EXPR_FRACTION_OTHER = 0.50
TOP_N = 50
TOP3_N = 3
MIN_CELLS_PER_CLUSTER = 20

FILTER_COLS = (
    "Annotated",
    "celltype_joint",
    "celltype_state",
    "celltype_level4",
    "celltype_level3",
    "celltype_level2",
)

@dataclass
class MarkerDataset:
    name: str
    group: str
    files: tuple[Path, ...]
    label_col: str

BAD_GENE_PREFIXES = (
    "MT-",
    "RPL",
    "RPS",
)
BAD_GENES = {
    "MALAT1",
    "XIST",
    "TSIX",
    "NEAT1",
    "TMSB4X",
    "TMSB10",
    "B2M",
    "HBB",
    "HBA1",
    "HBA2",
}

CANONICAL_HINTS = {
    "T": ["CD3D", "CD3E", "TRAC", "IL7R", "CCR7", "NKG7", "GNLY", "GZMB", "FOXP3", "IL2RA", "CXCL13"],
    "B": ["MS4A1", "CD79A", "CD79B", "BANK1", "FCRL4", "AICDA", "MKI67", "MZB1", "JCHAIN", "XBP1"],
    "Myeloid": ["LYZ", "LST1", "FCGR3A", "S100A8", "S100A9", "FCER1A", "CLEC9A", "CD1C", "LAMP3", "TPSAB1"],
    "Endothelium": ["PECAM1", "VWF", "KDR", "ACKR1", "GJA4", "PROX1", "LYVE1", "PDPN", "GPIHBP1"],
    "Mural": ["RGS5", "PDGFRB", "CSPG4", "ACTA2", "TAGLN", "MYH11", "SPARC", "NRXN1"],
    "Fibro": ["COL1A1", "COL1A2", "DCN", "LUM", "PDGFRA", "CCL21", "CXCL12", "ASIP", "PRSS35", "TNFRSF11B", "CXCL6", "CTHRC1"],
    "Epithelial": ["EPCAM", "KRT14", "KRT5", "KRT4", "KRT13", "KRT78", "KRT19", "MUC5B", "MUC7", "AQP5", "MKI67"],
    "Neural": ["SOX10", "S100B", "MPZ", "PLP1", "NRXN1", "GFRA3", "PPP2R2B"],
    "Muscle": ["ACTA2", "TAGLN", "MYH11", "MYL9", "DES", "TNNT1", "TNNT3", "MYH7", "PAX7"],
}

GENE_ALIAS_IN_LABEL = {
    "CD8": ["CD8A", "CD8B"],
    "CD4": ["CD4"],
    "CD16": ["FCGR3A"],
    "CD56": ["NCAM1"],
    "IGM": ["IGHM"],
    "IGD": ["IGHD"],
    "IGA": ["IGHA1", "IGHA2"],
    "IGG": ["IGHG1", "IGHG2", "IGHG3", "IGHG4"],
    "IGK": ["IGKC"],
    "IGL": ["IGLC2"],
    "GD": ["TRDC"],
    "GDT": ["TRDC"],
}

def setup() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

def safe_name(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.+-]+", "_", text)
    return text.strip("_")[:160]

def infer_family(dataset_name: str) -> str:
    low = dataset_name.lower()
    if "_t_" in low or low.startswith("healthy_t") or "joint_t" in low:
        return "T"
    if "_b_" in low or low.startswith("healthy_b") or "joint_b" in low:
        return "B"
    if "myeloid" in low:
        return "Myeloid"
    if "endo" in low or "endothelium" in low:
        return "Endothelium"
    if "mural" in low:
        return "Mural"
    if "epi" in low or "epith" in low or "non_gland" in low:
        return "Epithelial"
    if "fib" in low or "mesenchyme" in low:
        return "Fibro"
    if "neural" in low:
        return "Neural"
    if "muscle" in low:
        return "Muscle"
    return "Other"

def is_bad_gene(gene: str) -> bool:
    g = str(gene)
    return g in BAD_GENES or any(g.startswith(prefix) for prefix in BAD_GENE_PREFIXES)

def genes_in_label(label: str, var_names: pd.Index) -> set[str]:
    out = set()
    upper_to_gene = {g.upper(): g for g in var_names}
    text = str(label).upper()

    # Positive name markers in the label, such as KRT14+, MUC5B+, CCL19+.
    positive_tokens = set(re.findall(r"\b([A-Z][A-Z0-9]*(?:-[A-Z0-9]+)?)\+", text))
    for token in positive_tokens:
        if token in upper_to_gene:
            out.add(upper_to_gene[token])
        for alias_gene in GENE_ALIAS_IN_LABEL.get(token, []):
            if alias_gene.upper() in upper_to_gene:
                out.add(upper_to_gene[alias_gene.upper()])

    # A few immunology labels encode markers without a plus sign.
    alias_tokens = set(re.findall(r"\b(CD4|CD8|CD16|CD56|IGM|IGD|IGA|IGG|IGK|IGL)\b", text))
    alias_tokens |= set(re.findall(r"\b(CD16|CD56)DIM\b", text))
    for token in alias_tokens:
        for alias_gene in GENE_ALIAS_IN_LABEL.get(token, []):
            if alias_gene.upper() in upper_to_gene:
                out.add(upper_to_gene[alias_gene.upper()])
    return out

def source_datasets() -> list[MarkerDataset]:
    datasets: list[MarkerDataset] = []
    for p in sorted(HEALTHY_DIR.glob("*.h5ad")):
        datasets.append(MarkerDataset(p.stem, "healthy", (p,), "celltype_level4"))
    for p in sorted(DISEASE_DIR.glob("*.h5ad")):
        datasets.append(MarkerDataset(p.stem, "disease", (p,), "Annotated"))
    return datasets

def filter_obs(obs: pd.DataFrame, dataset_name: str) -> pd.Series:
    keep = pd.Series(True, index=obs.index)
    lowq = pd.Series(False, index=obs.index)
    for col in [c for c in FILTER_COLS if c in obs.columns]:
        vals = obs[col].astype("string")
        lowq |= vals.str.contains(LOWQ_RE, na=False)
    keep &= ~lowq
    return keep

def load_dataset(ds: MarkerDataset) -> tuple[sp.csr_matrix, pd.DataFrame, pd.Index]:
    xs = []
    obs_tables = []
    var_names_ref: pd.Index | None = None
    for p in ds.files:
        backed = ad.read_h5ad(p, backed="r")
        obs_cols = sorted({c for c in (ds.label_col, *FILTER_COLS) if c in backed.obs.columns})
        obs = backed.obs[obs_cols].copy()
        obs.index = [f"{p.stem}:{x}" for x in obs.index.astype(str)]
        keep = filter_obs(obs, ds.name)
        obs = obs.loc[keep].copy()

        var_names = pd.Index(backed.var_names.astype(str))
        if var_names_ref is None:
            var_names_ref = var_names
        elif not var_names_ref.equals(var_names):
            raise ValueError(f"var_names do not match while merging {ds.name}")

        x = backed.X.to_memory() if hasattr(backed.X, "to_memory") else backed.X[:]
        if not sp.issparse(x):
            x = sp.csr_matrix(x)
        x = x.tocsr()[keep.to_numpy()]
        xs.append(x)
        obs_tables.append(obs)
        if hasattr(backed, "file") and backed.file is not None:
            backed.file.close()

    X = sp.vstack(xs, format="csr") if len(xs) > 1 else xs[0]
    obs_all = pd.concat(obs_tables, axis=0)
    assert var_names_ref is not None
    return X, obs_all, var_names_ref

def compute_group_stats(X: sp.csr_matrix, labels: pd.Series) -> tuple[np.ndarray, np.ndarray, pd.Series]:
    labels = labels.astype(str)
    counts = labels.value_counts()
    valid_clusters = counts[counts >= MIN_CELLS_PER_CLUSTER].index.tolist()
    mask = labels.isin(valid_clusters).to_numpy()
    X = X[mask]
    labels = labels.loc[mask]

    cats = pd.Categorical(labels, categories=valid_clusters)
    row = np.arange(len(cats), dtype=np.int64)
    col = cats.codes.astype(np.int64)
    G = sp.csr_matrix((np.ones(len(row), dtype=np.float32), (row, col)), shape=(len(row), len(valid_clusters)))
    n_per_cluster = np.asarray(G.sum(axis=0)).ravel().astype(np.float64)

    mean = (G.T @ X).toarray() / n_per_cluster[:, None]
    frac = (G.T @ X.astype(bool).astype(np.float32)).toarray() / n_per_cluster[:, None]
    return mean, frac, pd.Series(n_per_cluster.astype(int), index=valid_clusters, name="n_cells")

def exclusive_markers(
    mean: np.ndarray,
    frac: np.ndarray,
    cluster_counts: pd.Series,
    var_names: pd.Index,
    family: str,
) -> pd.DataFrame:
    clusters = cluster_counts.index.tolist()
    rows = []
    eps = 1e-9
    for i, cluster in enumerate(clusters):
        other_idx = [j for j in range(len(clusters)) if j != i]
        other_max_mean = mean[other_idx].max(axis=0) if other_idx else np.zeros(mean.shape[1])
        other_max_frac = frac[other_idx].max(axis=0) if other_idx else np.zeros(frac.shape[1])
        fc = (mean[i] + eps) / (other_max_mean + eps)
        specificity = frac[i] - other_max_frac
        mask = (
            (fc >= FC_THRESHOLD)
            & (frac[i] >= MIN_EXPR_FRACTION)
            & (other_max_frac <= MAX_EXPR_FRACTION_OTHER)
        )
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            # Fallback for clusters without strict exclusive markers: keep
            # high-specificity genes but label them as relaxed candidates.
            relaxed = np.where((frac[i] >= MIN_EXPR_FRACTION) & (specificity > 0))[0]
            order = np.lexsort((-fc[relaxed], -specificity[relaxed])) if len(relaxed) else []
            idxs = relaxed[order][:TOP_N] if len(relaxed) else np.array([], dtype=int)
            relaxed_flag = True
        else:
            order = np.lexsort((-frac[i, idxs], -fc[idxs]))
            idxs = idxs[order][:TOP_N]
            relaxed_flag = False

        for rank, gidx in enumerate(idxs[:TOP_N], start=1):
            gene = str(var_names[gidx])
            rows.append(
                {
                    "cluster": cluster,
                    "rank": rank,
                    "gene": gene,
                    "fold_change_vs_max_other": float(fc[gidx]),
                    "target_mean": float(mean[i, gidx]),
                    "target_fraction": float(frac[i, gidx]),
                    "max_other_mean": float(other_max_mean[gidx]),
                    "max_other_fraction": float(other_max_frac[gidx]),
                    "specificity_fraction_delta": float(specificity[gidx]),
                    "n_cells": int(cluster_counts.loc[cluster]),
                    "relaxed_candidate": relaxed_flag,
                    "is_bad_gene": is_bad_gene(gene),
                    "gene_in_label": gene in genes_in_label(cluster, var_names),
                    "forced_from_celltype_name": False,
                    "canonical_hint": gene in CANONICAL_HINTS.get(family, []),
                }
            )
        existing_genes = {r["gene"] for r in rows if r["cluster"] == cluster}
        for gene in sorted(genes_in_label(cluster, var_names)):
            if gene in existing_genes:
                continue
            gidx = int(var_names.get_loc(gene))
            rows.append(
                {
                    "cluster": cluster,
                    "rank": 0,
                    "gene": gene,
                    "fold_change_vs_max_other": float(fc[gidx]),
                    "target_mean": float(mean[i, gidx]),
                    "target_fraction": float(frac[i, gidx]),
                    "max_other_mean": float(other_max_mean[gidx]),
                    "max_other_fraction": float(other_max_frac[gidx]),
                    "specificity_fraction_delta": float(specificity[gidx]),
                    "n_cells": int(cluster_counts.loc[cluster]),
                    "relaxed_candidate": True,
                    "is_bad_gene": is_bad_gene(gene),
                    "gene_in_label": True,
                    "forced_from_celltype_name": True,
                    "canonical_hint": gene in CANONICAL_HINTS.get(family, []),
                }
            )
    return pd.DataFrame(rows)

def select_top3(markers: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if markers.empty:
        return pd.DataFrame()
    for cluster, sub in markers.groupby("cluster", sort=False):
        sub = sub.copy()
        if sub.empty:
            continue
        sub["selection_score"] = (
            np.log2(sub["fold_change_vs_max_other"].clip(lower=1e-9)) * 2.0
            + sub["target_fraction"] * 2.5
            + sub["specificity_fraction_delta"] * 2.0
            + sub["gene_in_label"].astype(float) * 4.0
            + sub["canonical_hint"].astype(float) * 2.0
            - sub["is_bad_gene"].astype(float) * 4.0
            - sub["relaxed_candidate"].astype(float) * 0.75
        )
        # Hard rule: genes explicitly present in the cell type name enter top3.
        # If more than 3 genes are present in the name, choose the best 3 among
        # those name-derived genes and record the truncation in the table.
        ordered = sub.sort_values(
            [
                "gene_in_label",
                "forced_from_celltype_name",
                "canonical_hint",
                "selection_score",
                "fold_change_vs_max_other",
                "target_fraction",
            ],
            ascending=[False, False, False, False, False, False],
        )
        forced = ordered[ordered["gene_in_label"]].copy()
        forced = forced.sort_values(
            ["forced_from_celltype_name", "target_fraction", "specificity_fraction_delta", "fold_change_vs_max_other"],
            ascending=[False, False, False, False],
        )
        chosen = []
        forced_truncated = False
        if len(forced) > TOP3_N:
            forced_truncated = True
        for row in forced.itertuples(index=False):
            if len(chosen) >= TOP3_N:
                break
            if row.gene not in chosen:
                chosen.append(row.gene)
        for row in ordered.itertuples(index=False):
            if row.gene in chosen:
                continue
            if len(chosen) >= TOP3_N:
                break
            if row.is_bad_gene and len(sub[~sub["is_bad_gene"]]) >= TOP3_N:
                continue
            chosen.append(row.gene)
        chosen_df = sub[sub["gene"].isin(chosen)].copy()
        chosen_df["selected_rank"] = chosen_df["gene"].map({g: i + 1 for i, g in enumerate(chosen)})
        chosen_df["celltype_name_genes_truncated_to_top3"] = forced_truncated
        rows.append(chosen_df.sort_values("selected_rank"))
    return pd.concat(rows, axis=0, ignore_index=True) if rows else pd.DataFrame()

def make_dotplot_matrix(
    mean: np.ndarray,
    frac: np.ndarray,
    cluster_counts: pd.Series,
    var_names: pd.Index,
    top3: pd.DataFrame,
    dataset_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if top3.empty:
        return pd.DataFrame(), pd.DataFrame()
    clusters = cluster_counts.index.tolist()
    genes = top3["gene"].drop_duplicates().tolist()
    gene_to_idx = {g: i for i, g in enumerate(var_names)}
    genes = [g for g in genes if g in gene_to_idx]
    if not genes:
        return pd.DataFrame(), pd.DataFrame()

    gidx = [gene_to_idx[g] for g in genes]
    mean_df = pd.DataFrame(mean[:, gidx], index=clusters, columns=genes)
    frac_df = pd.DataFrame(frac[:, gidx], index=clusters, columns=genes)
    long_rows = []
    for cluster in clusters:
        for gene in genes:
            long_rows.append(
                {
                    "dataset": dataset_name,
                    "cluster": cluster,
                    "gene": gene,
                    "mean_expression": float(mean_df.loc[cluster, gene]),
                    "fraction_expressing": float(frac_df.loc[cluster, gene]),
                    "n_cells": int(cluster_counts.loc[cluster]),
                }
            )
    return mean_df, pd.DataFrame(long_rows)

def plot_dotplot(mean_df: pd.DataFrame, frac_df: pd.DataFrame, out_pdf: Path, out_png: Path) -> None:
    if mean_df.empty:
        return
    genes = mean_df.columns.tolist()
    clusters = mean_df.index.tolist()

    # Gene-wise scaling highlights specificity within the lineage.
    scaled = mean_df.copy()
    for g in genes:
        vals = scaled[g].to_numpy(dtype=float)
        lo, hi = np.nanpercentile(vals, [2, 98])
        if hi <= lo:
            scaled[g] = 0
        else:
            scaled[g] = np.clip((vals - lo) / (hi - lo), 0, 1)

    fig_w = max(5.2, min(22, 0.22 * len(genes) + 2.2))
    fig_h = max(3.8, 0.30 * len(clusters) + 1.4)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.patch.set_alpha(0)
    ax.set_facecolor((1, 1, 1, 0))

    x = np.arange(len(genes))
    y = np.arange(len(clusters))
    for yi, cluster in enumerate(clusters):
        vals = scaled.loc[cluster, genes].to_numpy(dtype=float)
        fracs = frac_df.loc[cluster, genes].to_numpy(dtype=float)
        ax.scatter(
            x,
            np.full_like(x, yi),
            s=10 + fracs * 80,
            c=vals,
            cmap="rocket_r" if "rocket_r" in plt.colormaps() else "magma_r",
            vmin=0,
            vmax=1,
            edgecolors="#4A4A4A",
            linewidths=0.12,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(genes, rotation=45, ha="right", fontsize=6.5)
    ax.set_yticks(y)
    ax.set_yticklabels(clusters, fontsize=7.0)
    ax.invert_yaxis()
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(color="#E8E8E8", linewidth=0.35)
    ax.set_axisbelow(True)

    fig.subplots_adjust(left=0.22, right=0.98, top=0.98, bottom=0.22)
    fig.savefig(out_pdf, transparent=True, dpi=300)
    fig.savefig(out_png, transparent=True, dpi=260)
    plt.close(fig)

def main() -> None:
    setup()
    manifest_rows = []
    top50_tables = []
    top3_tables = []
    dotplot_tables = []

    datasets = source_datasets()
    print(f"Datasets: {len(datasets)}")
    for i, ds in enumerate(datasets, start=1):
        print(f"[{i}/{len(datasets)}] {ds.name} label={ds.label_col}", flush=True)
        family = infer_family(ds.name)
        top50_path = TABLE_DIR / f"{safe_name(ds.name)}_{safe_name(ds.label_col)}_exclusive_top50.tsv"
        top3_path = TABLE_DIR / f"{safe_name(ds.name)}_{safe_name(ds.label_col)}_exclusive_top3.tsv"
        if not FORCE_RECOMPUTE and top50_path.exists() and top3_path.exists():
            markers_existing = pd.read_csv(top50_path, sep="\t")
            top3_existing = pd.read_csv(top3_path, sep="\t")
            top50_tables.append(markers_existing)
            if not top3_existing.empty:
                top3_tables.append(top3_existing)
            manifest_rows.append(
                {
                    "dataset": ds.name,
                    "dataset_group": ds.group,
                    "files": "; ".join(str(p) for p in ds.files),
                    "label_col": ds.label_col,
                    "family": family,
                    "n_cells_after_filter": pd.NA,
                    "n_clusters": markers_existing["cluster"].nunique() if "cluster" in markers_existing else pd.NA,
                    "n_genes": pd.NA,
                    "fc_threshold": FC_THRESHOLD,
                    "min_expr_fraction": MIN_EXPR_FRACTION,
                    "max_expr_fraction_other": MAX_EXPR_FRACTION_OTHER,
                    "top50_path": str(top50_path),
                    "top3_path": str(top3_path),
                }
            )
            print(f"  existing marker tables found; reused {top50_path}", flush=True)
            continue
        X, obs, var_names = load_dataset(ds)
        if ds.label_col not in obs.columns:
            print(f"  missing {ds.label_col}; skipped", flush=True)
            continue
        labels = obs[ds.label_col].astype("string").fillna("NA")
        valid = ~labels.str.contains(LOWQ_RE, na=False)
        labels = labels.loc[valid]
        X = X[valid.to_numpy()]

        mean, frac, cluster_counts = compute_group_stats(X, labels)
        markers = exclusive_markers(mean, frac, cluster_counts, var_names, family)
        markers.insert(0, "dataset", ds.name)
        markers.insert(1, "dataset_group", ds.group)
        markers.insert(2, "label_col", ds.label_col)
        markers.insert(3, "family", family)

        top3 = select_top3(markers)
        if not top3.empty:
            for col, value in [
                ("family", family),
                ("label_col", ds.label_col),
                ("dataset_group", ds.group),
                ("dataset", ds.name),
            ]:
                if col not in top3.columns:
                    top3.insert(0, col, value)

        mean_df, dot_long = make_dotplot_matrix(mean, frac, cluster_counts, var_names, top3, ds.name)
        if not mean_df.empty:
            frac_df = dot_long.pivot(index="cluster", columns="gene", values="fraction_expressing").reindex(index=mean_df.index, columns=mean_df.columns)
            out_base = FIG_DIR / f"{safe_name(ds.name)}_{safe_name(ds.label_col)}_exclusive_top3_dotplot"
            plot_dotplot(mean_df, frac_df, out_base.with_suffix(".pdf"), out_base.with_suffix(".png"))
            dot_long["dotplot_pdf"] = str(out_base.with_suffix(".pdf"))
            dotplot_tables.append(dot_long)

        markers.to_csv(top50_path, sep="\t", index=False)
        top3.to_csv(top3_path, sep="\t", index=False)
        top50_tables.append(markers)
        if not top3.empty:
            top3_tables.append(top3)

        manifest_rows.append(
            {
                "dataset": ds.name,
                "dataset_group": ds.group,
                "files": "; ".join(str(p) for p in ds.files),
                "label_col": ds.label_col,
                "family": family,
                "n_cells_after_filter": int(X.shape[0]),
                "n_clusters": int(len(cluster_counts)),
                "n_genes": int(X.shape[1]),
                "fc_threshold": FC_THRESHOLD,
                "min_expr_fraction": MIN_EXPR_FRACTION,
                "max_expr_fraction_other": MAX_EXPR_FRACTION_OTHER,
                "top50_path": str(top50_path),
                "top3_path": str(top3_path),
            }
        )
        print(f"  clusters={len(cluster_counts)} cells={X.shape[0]} top50={top50_path}", flush=True)

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(TABLE_DIR / "exclusive_marker_manifest.tsv", sep="\t", index=False)
    if top50_tables:
        pd.concat(top50_tables, ignore_index=True).to_csv(TABLE_DIR / "all_lineages_exclusive_top50.tsv", sep="\t", index=False)
    if top3_tables:
        pd.concat(top3_tables, ignore_index=True).to_csv(TABLE_DIR / "all_lineages_exclusive_top3_selected.tsv", sep="\t", index=False)
    if dotplot_tables:
        pd.concat(dotplot_tables, ignore_index=True).to_csv(TABLE_DIR / "all_lineages_exclusive_top3_dotplot_values.tsv", sep="\t", index=False)
    print("Done", TABLE_DIR / "exclusive_marker_manifest.tsv")

if __name__ == "__main__":
    main()
