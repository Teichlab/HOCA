from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import wilcoxon
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

BENCH_DIR = Path(f"{HOCA_DATA}/scGPT/reports/pi_embedding_method_benchmark")
EMB_DIR = BENCH_DIR / "embeddings"
OUTDIR = Path(f"{HOCA_DATA}/scGPT/reports/Figure6")
PREFIX = OUTDIR / "Figure6_PI_embedding_method_benchmark"

# Two evaluation label sets, scored separately.
#
# QUERY_NATIVE are the peri-implantitis dataset's own annotations, made from its own scVI
# clustering and seen by none of the methods below.
#
# REFERENCE_TRANSFERRED are CellTypist predictions in the HOCA joint-atlas taxonomy.
QUERY_NATIVE_LABELS = {
    "broad": "large_celltype",
    "fine": "fined_celltype",
}
REFERENCE_TRANSFERRED_LABELS = {
    "level3": "celltypist_joint_level3_pred",
    "level4": "celltypist_joint_level4_pred",
}
LABELS = {**QUERY_NATIVE_LABELS, **REFERENCE_TRANSFERRED_LABELS}
LABEL_SOURCE = {
    **{k: "query_native" for k in QUERY_NATIVE_LABELS},
    **{k: "reference_transferred" for k in REFERENCE_TRANSFERRED_LABELS},
}
METHODS = {
    "PCA_HVG": {"label": "PCA", "kind": "embedding", "metric": "cosine", "color": "#8c8c8c", "supervised": False},
    "Harmony_PCA": {"label": "Harmony", "kind": "embedding", "metric": "cosine", "color": "#6baed6", "supervised": False},
    "Scanorama": {"label": "Scanorama", "kind": "embedding", "metric": "cosine", "color": "#9ecae1", "supervised": False},
    "Seurat_RPCA": {"label": "Seurat RPCA", "kind": "embedding", "metric": "cosine", "color": "#bcbddc", "supervised": False},
    "scVI": {"label": "scVI", "kind": "embedding", "metric": "euclidean", "color": "#fd8d3c", "supervised": False},
    "public_scGPT": {"label": "public scGPT", "kind": "embedding", "metric": "cosine", "color": "#9c9ede", "supervised": False},
    "oral_scGPT_unsupervised": {"label": "oral scGPT (adaptation only)", "kind": "embedding", "metric": "cosine", "color": "#6b6ecf", "supervised": False},
    "oral_adapted_scGPT": {"label": "ORACLE", "kind": "embedding", "metric": "cosine", "color": "#393b79", "supervised": True},
    "BBKNN_graph": {"label": "BBKNN", "kind": "graph", "metric": "graph", "color": "#74c476", "supervised": False},
}
# oral_scGPT_unsupervised is the oral adaptation (continued pre-training) without the level-4
# classification head. "supervised" marks the one arm that has seen the reference taxonomy.
METHOD_ORDER = [
    "PCA_HVG", "Harmony_PCA", "Scanorama", "Seurat_RPCA", "scVI",
    "public_scGPT", "oral_scGPT_unsupervised", "oral_adapted_scGPT", "BBKNN_graph",
]
RANDOM_STATE = 20260521

def load_embeddings() -> dict[str, np.ndarray]:
    out = {}
    for method in METHOD_ORDER:
        if METHODS[method]["kind"] == "embedding":
            path = EMB_DIR / f"{method}.npy"
            if path.exists():
                out[method] = np.load(path).astype(np.float32, copy=False)
    return out

def knn_indices(x: np.ndarray, k: int, metric: str) -> np.ndarray:
    nn = NearestNeighbors(n_neighbors=k + 1, metric=metric, n_jobs=-1)
    nn.fit(x)
    return nn.kneighbors(x, return_distance=False)[:, 1:]

def graph_knn_indices(connectivities: sparse.csr_matrix, k: int) -> np.ndarray:
    conn = connectivities.tocsr()
    n = conn.shape[0]
    idx = np.empty((n, k), dtype=np.int32)
    for i in range(n):
        start, end = conn.indptr[i], conn.indptr[i + 1]
        cols = conn.indices[start:end]
        vals = conn.data[start:end]
        if len(cols) == 0:
            idx[i] = i
            continue
        order = np.argsort(vals)[::-1]
        chosen = cols[order][:k]
        if len(chosen) < k:
            chosen = np.pad(chosen, (0, k - len(chosen)), mode="edge")
        idx[i] = chosen[:k]
    return idx

def normalized_entropy(sample_labels: np.ndarray, neighbor_labels: np.ndarray) -> np.ndarray:
    categories = pd.Index(pd.unique(sample_labels.astype(str)))
    cat_to_i = {cat: i for i, cat in enumerate(categories)}
    encoded = np.vectorize(cat_to_i.get)(neighbor_labels.astype(str))
    n_cat = len(categories)
    out = np.zeros(encoded.shape[0], dtype=np.float32)
    for i, row in enumerate(encoded):
        counts = np.bincount(row, minlength=n_cat).astype(np.float32)
        p = counts[counts > 0] / counts.sum()
        ent = -np.sum(p * np.log(p))
        out[i] = ent / np.log(n_cat) if n_cat > 1 else 0.0
    return out

def normalized_ilisi(sample_labels: np.ndarray, neighbor_labels: np.ndarray) -> np.ndarray:
    categories = pd.Index(pd.unique(sample_labels.astype(str)))
    cat_to_i = {cat: i for i, cat in enumerate(categories)}
    encoded = np.vectorize(cat_to_i.get)(neighbor_labels.astype(str))
    n_cat = len(categories)
    out = np.zeros(encoded.shape[0], dtype=np.float32)
    for i, row in enumerate(encoded):
        counts = np.bincount(row, minlength=n_cat).astype(np.float32)
        p = counts / counts.sum()
        inv_simpson = 1.0 / np.sum(p * p)
        out[i] = (inv_simpson - 1.0) / (n_cat - 1.0) if n_cat > 1 else 0.0
    return out

def biological_sample_metrics(x: np.ndarray, obs: pd.DataFrame, method: str, metric: str) -> list[dict[str, object]]:
    rng = np.random.default_rng(RANDOM_STATE)
    rows = []
    for sample_id, sub in obs.groupby("sample_id", sort=True):
        idx = sub.index.to_numpy()
        xs = x[idx]
        for level, label_col in LABELS.items():
            labels = sub[label_col].astype("string").to_numpy()
            # kNN purity on all cells in a sample.
            if len(idx) > 51:
                nn = knn_indices(xs, 50, metric)
                for k in [15, 50]:
                    purity = (labels[nn[:, :k]] == labels[:, None]).mean()
                    rows.append({"method": method, "sample_id": sample_id, "label_level": level, "label_source": LABEL_SOURCE[level], "metric": f"{level}_knn{k}_purity", "value": float(purity)})
            # Silhouette: fixed subsample for large samples to avoid quadratic blow-up.
            counts = pd.Series(labels, dtype="string").value_counts()
            keep_labels = set(counts[counts >= 5].index.astype(str))
            valid = pd.Series(labels, dtype="string").astype(str).isin(keep_labels).to_numpy()
            valid_idx = np.flatnonzero(valid)
            if len(valid_idx) > 3000:
                valid_idx = rng.choice(valid_idx, size=3000, replace=False)
            kept_labels = labels[valid_idx].astype(str)
            if len(np.unique(kept_labels)) >= 2 and len(valid_idx) > len(np.unique(kept_labels)):
                sil = silhouette_score(xs[valid_idx], kept_labels, metric=metric)
                rows.append({"method": method, "sample_id": sample_id, "label_level": level, "label_source": LABEL_SOURCE[level], "metric": f"{level}_silhouette", "value": float(sil)})
    return rows

def graph_biological_sample_metrics(knn: np.ndarray, obs: pd.DataFrame, method: str) -> list[dict[str, object]]:
    rows = []
    for sample_id, sub in obs.groupby("sample_id", sort=True):
        idx = sub.index.to_numpy()
        idx_set = set(idx.tolist())
        local_rows = []
        for i in idx:
            nbs = [j for j in knn[i, :50] if j in idx_set]
            if len(nbs) >= 15:
                local_rows.append((i, np.asarray(nbs[:50], dtype=np.int64)))
        if not local_rows:
            continue
        source_idx = np.asarray([x[0] for x in local_rows], dtype=np.int64)
        max_len = max(len(x[1]) for x in local_rows)
        nb_mat = np.full((len(local_rows), max_len), -1, dtype=np.int64)
        for r, (_, nbs) in enumerate(local_rows):
            nb_mat[r, : len(nbs)] = nbs
        for level, label_col in LABELS.items():
            labels = obs[label_col].astype("string").to_numpy()
            for k in [15, min(50, max_len)]:
                valid = np.all(nb_mat[:, :k] >= 0, axis=1)
                if valid.any():
                    purity = (labels[nb_mat[valid, :k]] == labels[source_idx[valid], None]).mean()
                    rows.append({"method": method, "sample_id": sample_id, "label_level": level, "label_source": LABEL_SOURCE[level], "metric": f"{level}_knn{k}_purity", "value": float(purity)})
    return rows

def batch_mixing_from_knn(knn: np.ndarray, obs: pd.DataFrame, method: str, k: int) -> list[dict[str, object]]:
    sample = obs["sample_id"].astype(str).to_numpy()
    nb = knn[:, :k]
    nb_samples = sample[nb]
    ent = normalized_entropy(sample, nb_samples)
    ilisi = normalized_ilisi(sample, nb_samples)
    same = (nb_samples == sample[:, None]).mean(axis=1)
    rows = [
        {"method": method, "scope": "global", "metric": f"sample_entropy_k{k}", "value": float(np.mean(ent))},
        {"method": method, "scope": "global", "metric": f"sample_ilisi_k{k}", "value": float(np.mean(ilisi))},
        {"method": method, "scope": "global", "metric": f"same_sample_fraction_k{k}", "value": float(np.mean(same))},
    ]
    for level, label_col in LABELS.items():
        labels = obs[label_col].astype(str)
        per_label = []
        for label, idx in labels.groupby(labels).groups.items():
            idx = np.asarray(list(idx), dtype=np.int64)
            if len(idx) < max(100, k + 1):
                continue
            sub_nb = nb[idx]
            sub_nb_samples = sample[sub_nb]
            sub_sample = sample[idx]
            per_label.append(
                {
                    "entropy": float(np.mean(normalized_entropy(sample, sub_nb_samples))),
                    "ilisi": float(np.mean(normalized_ilisi(sample, sub_nb_samples))),
                    "same": float(np.mean(sub_nb_samples == sub_sample[:, None])),
                }
            )
        if per_label:
            frame = pd.DataFrame(per_label)
            rows.extend(
                [
                    {"method": method, "scope": f"within_{level}", "metric": f"sample_entropy_k{k}", "value": float(frame["entropy"].mean())},
                    {"method": method, "scope": f"within_{level}", "metric": f"sample_ilisi_k{k}", "value": float(frame["ilisi"].mean())},
                    {"method": method, "scope": f"within_{level}", "metric": f"same_sample_fraction_k{k}", "value": float(frame["same"].mean())},
                ]
            )
    return rows

def rare_metrics_from_knn(knn: np.ndarray, obs: pd.DataFrame, method: str, k: int) -> list[dict[str, object]]:
    rows = []
    definitions = [
        ("Lymphatic endo", "level3", "celltypist_joint_level3_pred", ["Capillary endo", "Venous endo", "Arterial endo", "Lymphatic endo"]),
        ("Osteoclast", "level4", "celltypist_joint_level4_pred", None),
    ]
    for rare_label, level, label_col, parent_labels in definitions:
        labels = obs[label_col].astype(str).to_numpy()
        rare = labels == rare_label
        if rare.sum() == 0:
            continue
        if parent_labels is None:
            parent = np.ones_like(rare, dtype=bool)
        else:
            parent = np.isin(labels, parent_labels)
        rare_idx = np.flatnonzero(rare)
        nb = knn[rare_idx, :k]
        rare_frac = (labels[nb] == rare_label).mean(axis=1)
        expected = rare.sum() / len(labels)
        parent_expected = rare.sum() / parent.sum() if parent.sum() else np.nan
        parent_nb = np.isin(labels[nb], labels[parent]).mean(axis=1)
        rows.extend(
            [
                {"method": method, "rare_label": rare_label, "label_level": level, "metric": f"rare_neighbor_fraction_k{k}", "value": float(np.mean(rare_frac)), "n_rare": int(rare.sum())},
                {"method": method, "rare_label": rare_label, "label_level": level, "metric": f"rare_neighbor_enrichment_global_k{k}", "value": float(np.mean(rare_frac) / expected) if expected > 0 else np.nan, "n_rare": int(rare.sum())},
                {"method": method, "rare_label": rare_label, "label_level": level, "metric": f"rare_neighbor_enrichment_parent_k{k}", "value": float(np.mean(rare_frac) / parent_expected) if parent_expected > 0 else np.nan, "n_rare": int(rare.sum())},
                {"method": method, "rare_label": rare_label, "label_level": level, "metric": f"rare_cells_with_any_same_neighbor_k{k}", "value": float((rare_frac > 0).mean()), "n_rare": int(rare.sum())},
                {"method": method, "rare_label": rare_label, "label_level": level, "metric": f"parent_neighbor_fraction_k{k}", "value": float(np.mean(parent_nb)), "n_rare": int(rare.sum())},
            ]
        )
    return rows

def paired_tests_against_oral(bio: pd.DataFrame) -> pd.DataFrame:
    rows = []
    oral = "oral_adapted_scGPT"
    metrics = [f"{lv}_{m}" for lv in LABELS for m in ("silhouette", "knn15_purity", "knn50_purity")]
    for metric in metrics:
        sub = bio[bio["metric"].eq(metric)]
        wide = sub.pivot(index="sample_id", columns="method", values="value")
        if oral not in wide.columns:
            continue
        for method in wide.columns:
            if method == oral:
                continue
            pair = wide[[oral, method]].dropna()
            if pair.shape[0] >= 3:
                diff = pair[oral] - pair[method]
                stat, p = wilcoxon(pair[oral], pair[method], alternative="two-sided", zero_method="wilcox")
                rows.append(
                    {
                        "metric": metric,
                        "comparison": f"oral_adapted_scGPT_vs_{method}",
                        "n_samples": int(pair.shape[0]),
                        "mean_delta_oral_minus_other": float(diff.mean()),
                        "median_delta_oral_minus_other": float(diff.median()),
                        "n_oral_greater": int((diff > 0).sum()),
                        "label_source": LABEL_SOURCE.get(metric.split("_")[0], "unknown"),
                        "wilcoxon_p": float(p),
                    }
                )
    out = pd.DataFrame(rows)
    if not out.empty:
        # Many comparisons (every method x every metric); correct within each metric family.
        out["wilcoxon_p_bh"] = np.nan
        for metric, sub in out.groupby("metric"):
            p = sub["wilcoxon_p"].to_numpy()
            order = np.argsort(p)
            n = len(p)
            adj = np.empty(n)
            adj[order] = np.minimum.accumulate((p[order] * n / (np.arange(n) + 1))[::-1])[::-1]
            out.loc[sub.index, "wilcoxon_p_bh"] = np.clip(adj, 0, 1)
    return out

def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    obs = pd.read_csv(BENCH_DIR / "benchmark_obs.csv")
    embeddings = load_embeddings()
    bio_rows = []
    batch_rows = []
    rare_rows = []
    for method, x in embeddings.items():
        info = METHODS[method]
        print(f"Metrics for {method}", flush=True)
        bio_rows.extend(biological_sample_metrics(x, obs, method, info["metric"]))
        knn = knn_indices(x, 50, info["metric"])
        for k in [15, 50]:
            batch_rows.extend(batch_mixing_from_knn(knn, obs, method, k))
            rare_rows.extend(rare_metrics_from_knn(knn, obs, method, k))

    bb_conn = EMB_DIR / "BBKNN_connectivities.npz"
    if bb_conn.exists():
        print("Metrics for BBKNN_graph", flush=True)
        knn = graph_knn_indices(sparse.load_npz(bb_conn), 50)
        bio_rows.extend(graph_biological_sample_metrics(knn, obs, "BBKNN_graph"))
        for k in [15, 50]:
            batch_rows.extend(batch_mixing_from_knn(knn, obs, "BBKNN_graph", k))
            rare_rows.extend(rare_metrics_from_knn(knn, obs, "BBKNN_graph", k))

    bio = pd.DataFrame(bio_rows)
    batch = pd.DataFrame(batch_rows)
    rare = pd.DataFrame(rare_rows)

    tests = paired_tests_against_oral(bio)

    bio.to_csv(PREFIX.with_name(PREFIX.name + "_biological_sample_metrics.tsv"), sep="\t", index=False)
    batch.to_csv(PREFIX.with_name(PREFIX.name + "_batch_mixing_metrics.tsv"), sep="\t", index=False)
    rare.to_csv(PREFIX.with_name(PREFIX.name + "_rare_cell_metrics.tsv"), sep="\t", index=False)
    tests.to_csv(PREFIX.with_name(PREFIX.name + "_oral_vs_other_paired_tests.tsv"), sep="\t", index=False)
    (PREFIX.with_name(PREFIX.name + "_metadata.json")).write_text(
        json.dumps(
            {
                "labels": LABELS,
                "methods": METHODS,
                "notes": {
                    "query_native_labels": "large_celltype / fined_celltype -- the query dataset's own annotation, unseen by every method scored here.",
                    "reference_transferred_labels": "celltypist_joint_level3/level4_pred -- CellTypist predictions in the HOCA joint-atlas taxonomy.",
                    "supervision": "oral_adapted_scGPT (ORACLE) is the only arm that has seen the reference taxonomy. oral_scGPT_unsupervised is the oral adaptation without the level-4 classification head.",
                    "biological_metrics": "Computed per sample_id Silhouette uses fixed subsampling to <=3000 cells per sample.",
                    "batch_metrics": "sample_id entropy/iLISI/same-sample fraction from kNN neighborhoods; within-label summaries average over labels with >=100 cells.",
                    "rare_metrics": "Lymphatic endo uses level3 label; Osteoclast uses level4 label.",
                    "BBKNN": "Graph-based method; silhouette unavailable, but graph kNN purity and mixing are computed from connectivities.",
                },
            },
            indent=2,
        )
        + "\n"
    )
    print(PREFIX.with_name(PREFIX.name + "_biological_sample_metrics.tsv"))
    print(PREFIX.with_name(PREFIX.name + "_oral_vs_other_paired_tests.tsv"))

if __name__ == "__main__":
    main()
