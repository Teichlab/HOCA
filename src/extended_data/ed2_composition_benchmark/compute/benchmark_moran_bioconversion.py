#!/usr/bin/env python
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from sklearn.cluster import MiniBatchKMeans
from tqdm import tqdm

DEFAULT_GENE_SETS = {
    "Treg": ["CTLA4", "KLRB1", "ICOS", "IL2RA", "TIGIT", "TNFRSF4", "TNFRSF18", "BATF"],
    "Mast cell": ["TPSAB1", "TPSB2", "CPA3", "HPGDS", "HPGD", "MS4A2", "HDC", "CTSG"],
    "Monocytes/Macrophages": ["C1QA", "C1QB", "CD14", "C1QC", "CCL3", "IL1B", "MSR1", "CD163"],
    "Mural cells": ["RGS5", "LMOD1", "GPR20", "EDNRA", "MUSTN1", "FHL5", "RERGL", "MYOCD"],
    "Lymphatic endothelial cells": ["CCL21", "MMRN1", "PKHD1L1", "PROX1", "KLHL4", "PDE1A", "NTS", "LINC00636"],
    "Arterial endothelial cell": ["SEMA3G", "GJA5", "SULF1", "ACE", "SOX17", "LINC00840", "SSUH2", "LINC01695"],
    "Venous endothelial cells": ["ACKR1", "CLDN5", "CCL14", "SELE", "VWF", "PLVAP", "CCL23", "FAM110D", "APLNR"],
}

def parse_args():
    p = argparse.ArgumentParser(description="Run Moran's I and subcluster bio-conservation metrics on saved embeddings.")
    p.add_argument("-i", "--input-h5ad", required=True)
    p.add_argument("-o", "--output-dir", required=True)
    p.add_argument("--embedding-dir", default=None)
    p.add_argument("--gene-set-json", default=None)
    p.add_argument("--n-neighbors", type=int, default=15)
    p.add_argument("--batch-key", default="sample_batch")
    p.add_argument("--cluster-resolution", type=float, default=1.0)
    p.add_argument("--cluster-algorithm", choices=["leiden", "louvain", "minibatch_kmeans"], default="leiden")
    p.add_argument("--leiden-flavor", choices=["igraph", "leidenalg"], default="igraph")
    p.add_argument("--leiden-n-iterations", type=int, default=2)
    p.add_argument("--kmeans-n-clusters", type=int, default=80)
    p.add_argument("--kmeans-batch-size", type=int, default=20000)
    p.add_argument("--min-cluster-cells", type=int, default=50)
    p.add_argument("--min-samples", type=int, default=2)
    p.add_argument("--max-sample-proportion", type=float, default=0.90)
    p.add_argument("--min-normalized-sample-entropy", type=float, default=0.50)
    p.add_argument("--entropy-normalization", choices=["all_samples", "detected_samples"], default="all_samples")
    p.add_argument("--min-marker-genes", type=int, default=10)
    p.add_argument("--marker-method", default="wilcoxon")
    p.add_argument("--marker-padj-cutoff", type=float, default=0.05)
    p.add_argument("--marker-logfc-cutoff", type=float, default=0.25)
    p.add_argument("--marker-max-cells-per-cluster", type=int, default=5000)
    p.add_argument("--random-state", type=int, default=0)
    p.add_argument("--skip-subcluster-metrics", action="store_true")
    return p.parse_args()

def parse_gene_names(adata, gene_list):
    var_names = adata.var_names.astype(str)
    genes = [g for g in gene_list if g in var_names]
    return list(dict.fromkeys(genes))

def morans_i_from_values(adata, values):
    values = values.T
    try:
        score = sc.metrics.morans_i(adata.obsp["connectivities"], vals=values)
    except ZeroDivisionError:
        return np.nan
    if isinstance(score, np.ndarray):
        return float(np.nanmean(score))
    return float(score)

def morans_i_gene_sets(adata, gene_sets):
    records = []
    for set_name, gene_list in tqdm(gene_sets.items(), desc="MoranI gene sets"):
        genes = parse_gene_names(adata, gene_list)
        if not genes:
            score = np.nan
        else:
            score = morans_i_from_values(adata, adata[:, genes].X)
        records.append({
            "metric_names": f"M's I genes_m:{set_name}",
            "MoransI_scores": score,
            "n_genes_found": len(genes),
            "genes_found": ";".join(genes),
        })
    return pd.DataFrame(records)

def load_gene_sets(path):
    if path is None:
        return DEFAULT_GENE_SETS
    with open(path) as handle:
        return json.load(handle)

def normalized_entropy(counts, total_samples, mode="all_samples"):
    values = np.asarray(counts, dtype=float)
    values = values[values > 0]
    if values.size <= 1:
        return 0.0
    p = values / values.sum()
    entropy = float(-(p * np.log(p)).sum())
    denom_n = total_samples if mode == "all_samples" else values.size
    if denom_n <= 1:
        return 0.0
    return float(entropy / np.log(denom_n))

def cluster_embedding(
    adata,
    emb_key,
    resolution,
    algorithm,
    leiden_flavor,
    leiden_n_iterations,
    kmeans_n_clusters,
    kmeans_batch_size,
    random_state,
):
    cluster_key = f"{emb_key}_subcluster"
    if algorithm == "minibatch_kmeans":
        emb = np.asarray(adata.obsm[emb_key])
        n_clusters = max(2, min(int(kmeans_n_clusters), adata.n_obs))
        labels = MiniBatchKMeans(
            n_clusters=n_clusters,
            batch_size=kmeans_batch_size,
            random_state=random_state,
            n_init=3,
        ).fit_predict(emb)
        adata.obs[cluster_key] = pd.Categorical(labels.astype(str))
    elif algorithm == "louvain":
        sc.tl.louvain(adata, resolution=resolution, key_added=cluster_key, random_state=random_state)
    else:
        try:
            sc.tl.leiden(
                adata,
                resolution=resolution,
                key_added=cluster_key,
                flavor=leiden_flavor,
                n_iterations=leiden_n_iterations,
                directed=False,
                random_state=random_state,
            )
        except TypeError:
            sc.tl.leiden(adata, resolution=resolution, key_added=cluster_key, random_state=random_state)
    return cluster_key

def sample_marker_adata(adata, cluster_key, max_cells_per_cluster, random_state):
    if max_cells_per_cluster <= 0:
        return adata.copy(), adata.obs[cluster_key].astype(str).value_counts().to_dict()

    rng = np.random.default_rng(random_state)
    keep_indices = []
    used_counts = {}
    clusters = adata.obs[cluster_key].astype(str).to_numpy()
    for cluster in pd.unique(clusters):
        idx = np.flatnonzero(clusters == cluster)
        if idx.size > max_cells_per_cluster:
            idx = rng.choice(idx, size=max_cells_per_cluster, replace=False)
        keep_indices.append(idx)
        used_counts[str(cluster)] = int(idx.size)
    keep_indices = np.concatenate(keep_indices)
    return adata[keep_indices].copy(), used_counts

def matrix_max_value(x):
    if sparse.issparse(x):
        if x.nnz == 0:
            return 0.0
        return float(x.data.max())
    return float(np.nanmax(x))

def prepare_marker_expression(marker_adata):
    max_value = matrix_max_value(marker_adata.X)
    if max_value > 30:
        sc.pp.normalize_total(marker_adata, target_sum=1e4)
        sc.pp.log1p(marker_adata)
        return "log1p_normalized_sample"
    return "as_is"

def count_significant_markers(
    adata,
    cluster_key,
    marker_method,
    padj_cutoff,
    logfc_cutoff,
    max_cells_per_cluster,
    random_state,
):
    marker_adata, marker_cells_used = sample_marker_adata(
        adata,
        cluster_key,
        max_cells_per_cluster,
        random_state,
    )
    marker_expression_transform = prepare_marker_expression(marker_adata)
    sc.tl.rank_genes_groups(
        marker_adata,
        groupby=cluster_key,
        method=marker_method,
        corr_method="benjamini-hochberg",
        pts=True,
        use_raw=False,
    )
    marker_counts = {}
    for group in marker_adata.obs[cluster_key].astype(str).unique():
        df = sc.get.rank_genes_groups_df(marker_adata, group=group)
        if "pvals_adj" not in df or "logfoldchanges" not in df:
            marker_counts[str(group)] = 0
            continue
        keep = (df["pvals_adj"] <= padj_cutoff) & (df["logfoldchanges"] >= logfc_cutoff)
        marker_counts[str(group)] = int(keep.fillna(False).sum())
    return marker_counts, marker_cells_used, marker_expression_transform

def compute_subcluster_quality(
    adata,
    method,
    emb_key,
    batch_key,
    resolution,
    cluster_algorithm,
    leiden_flavor,
    leiden_n_iterations,
    kmeans_n_clusters,
    kmeans_batch_size,
    min_cluster_cells,
    min_samples,
    max_sample_proportion,
    min_normalized_entropy,
    entropy_normalization,
    min_marker_genes,
    marker_method,
    marker_padj_cutoff,
    marker_logfc_cutoff,
    marker_max_cells_per_cluster,
    random_state,
):
    if batch_key not in adata.obs:
        raise KeyError(f"{batch_key} not found in adata.obs")
    adata.obs[batch_key] = adata.obs[batch_key].astype(str)
    total_samples = int(adata.obs[batch_key].nunique())
    cluster_key = cluster_embedding(
        adata,
        emb_key,
        resolution,
        cluster_algorithm,
        leiden_flavor,
        leiden_n_iterations,
        kmeans_n_clusters,
        kmeans_batch_size,
        random_state,
    )
    marker_counts, marker_cells_used, marker_expression_transform = count_significant_markers(
        adata,
        cluster_key,
        marker_method,
        marker_padj_cutoff,
        marker_logfc_cutoff,
        marker_max_cells_per_cluster,
        random_state,
    )

    cluster_records = []
    for cluster, obs_sub in adata.obs.groupby(cluster_key, observed=False):
        sample_counts = obs_sub[batch_key].value_counts()
        n_cells = int(obs_sub.shape[0])
        n_samples = int((sample_counts > 0).sum())
        max_prop = float(sample_counts.max() / n_cells) if n_cells > 0 else np.nan
        entropy = normalized_entropy(sample_counts, total_samples, mode=entropy_normalization)
        sample_criteria_pass = (
            n_cells >= min_cluster_cells
            and n_samples >= min_samples
            and max_prop <= max_sample_proportion
            and entropy >= min_normalized_entropy
        )
        n_markers = int(marker_counts.get(str(cluster), 0))
        n_marker_cells_used = int(marker_cells_used.get(str(cluster), 0))
        marker_supported = sample_criteria_pass and n_markers >= min_marker_genes
        cluster_records.append(
            {
                "method": method,
                "cluster": str(cluster),
                "n_cells": n_cells,
                "n_samples": n_samples,
                "max_sample_proportion": max_prop,
                "normalized_sample_entropy": entropy,
                "n_marker_cells_used": n_marker_cells_used,
                "n_significant_marker_genes": n_markers,
                "cross_sample_detected": bool(sample_criteria_pass),
                "marker_supported": bool(marker_supported),
            }
        )

    cluster_df = pd.DataFrame(cluster_records)
    n_clusters = int(cluster_df.shape[0])
    detected_mask = cluster_df["cross_sample_detected"] if n_clusters else pd.Series(dtype=bool)
    marker_mask = cluster_df["marker_supported"] if n_clusters else pd.Series(dtype=bool)
    summary = {
        "method": method,
        "n_subclusters": n_clusters,
        "cross_sample_detected_subclusters": int(detected_mask.sum()) if n_clusters else 0,
        "cross_sample_detected_subcluster_fraction": float(detected_mask.mean()) if n_clusters else np.nan,
        "marker_supported_subclusters": int(marker_mask.sum()) if n_clusters else 0,
        "marker_supported_subcluster_fraction": float(marker_mask.mean()) if n_clusters else np.nan,
        "n_cells_in_cross_sample_detected_subclusters": int(cluster_df.loc[detected_mask, "n_cells"].sum()) if n_clusters else 0,
        "n_cells_in_marker_supported_subclusters": int(cluster_df.loc[marker_mask, "n_cells"].sum()) if n_clusters else 0,
        "cluster_resolution": resolution,
        "cluster_algorithm": cluster_algorithm,
        "leiden_flavor": leiden_flavor,
        "leiden_n_iterations": leiden_n_iterations,
        "kmeans_n_clusters": kmeans_n_clusters,
        "kmeans_batch_size": kmeans_batch_size,
        "min_cluster_cells": min_cluster_cells,
        "min_samples": min_samples,
        "max_sample_proportion": max_sample_proportion,
        "min_normalized_sample_entropy": min_normalized_entropy,
        "entropy_normalization": entropy_normalization,
        "min_marker_genes": min_marker_genes,
        "marker_method": marker_method,
        "marker_padj_cutoff": marker_padj_cutoff,
        "marker_logfc_cutoff": marker_logfc_cutoff,
        "marker_max_cells_per_cluster": marker_max_cells_per_cluster,
        "marker_expression_transform": marker_expression_transform,
        "random_state": random_state,
    }
    return cluster_df, summary

def main():
    args = parse_args()
    outdir = Path(args.output_dir)
    emb_dir = Path(args.embedding_dir) if args.embedding_dir else outdir / "embeddings"
    metric_dir = outdir / "morani_bioconversion_metrics"
    metric_dir.mkdir(parents=True, exist_ok=True)

    adata = sc.read_h5ad(args.input_h5ad)
    if matrix_max_value(adata.X) > 30:
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
    gene_sets = load_gene_sets(args.gene_set_json)
    all_records = []
    subcluster_cluster_records = []
    subcluster_summary_records = []

    for emb_path in sorted(emb_dir.glob("*.npy")):
        method = emb_path.stem
        emb = np.load(emb_path)
        if emb.shape[0] != adata.n_obs:
            raise ValueError(f"{emb_path} has {emb.shape[0]} rows, expected {adata.n_obs}")
        adata.obsm[method] = emb.astype(np.float32, copy=False)
        sc.pp.neighbors(adata, use_rep=method, n_neighbors=args.n_neighbors)
        df = morans_i_gene_sets(adata, gene_sets)
        df.insert(0, "method", method)
        df.to_csv(metric_dir / f"{method}_MoranI.csv", index=False)
        all_records.append(df)
        if not args.skip_subcluster_metrics:
            cluster_df, summary = compute_subcluster_quality(
                adata=adata,
                method=method,
                emb_key=method,
                batch_key=args.batch_key,
                resolution=args.cluster_resolution,
                cluster_algorithm=args.cluster_algorithm,
                leiden_flavor=args.leiden_flavor,
                leiden_n_iterations=args.leiden_n_iterations,
                kmeans_n_clusters=args.kmeans_n_clusters,
                kmeans_batch_size=args.kmeans_batch_size,
                min_cluster_cells=args.min_cluster_cells,
                min_samples=args.min_samples,
                max_sample_proportion=args.max_sample_proportion,
                min_normalized_entropy=args.min_normalized_sample_entropy,
                entropy_normalization=args.entropy_normalization,
                min_marker_genes=args.min_marker_genes,
                marker_method=args.marker_method,
                marker_padj_cutoff=args.marker_padj_cutoff,
                marker_logfc_cutoff=args.marker_logfc_cutoff,
                marker_max_cells_per_cluster=args.marker_max_cells_per_cluster,
                random_state=args.random_state,
            )
            cluster_df.to_csv(metric_dir / f"{method}_subcluster_quality_clusters.csv", index=False)
            subcluster_cluster_records.append(cluster_df)
            subcluster_summary_records.append(summary)
        del adata.obsm[method]

    if not all_records:
        raise FileNotFoundError(f"No .npy embeddings found in {emb_dir}")
    pd.concat(all_records, ignore_index=True).to_csv(metric_dir / "all_MoranI.csv", index=False)
    if subcluster_summary_records:
        pd.DataFrame(subcluster_summary_records).to_csv(
            metric_dir / "subcluster_quality_metrics.csv",
            index=False,
        )
        pd.concat(subcluster_cluster_records, ignore_index=True).to_csv(
            metric_dir / "subcluster_quality_clusters.csv",
            index=False,
        )

if __name__ == "__main__":
    main()
