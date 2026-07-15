#!/usr/bin/env python3

"""Export the TNFRSF11B+ C1 program genes and their full-background GO BP ORA.

Recomputes the fibroblast NMF spectra, clusters them into consensus components,
identifies the consensus component matching the TNFRSF11B+ C1 program, and
exports its top-ranked genes for the GO enrichment. Parameters are set below.
"""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics.pairwise import cosine_similarity

PROJECT = Path(
    f"{HOCA_DATA}/fibroblast_analysis/"
    "fibroblast_program_screen"
)
RECAP_SCRIPT = Path(__file__).resolve().parent / "run_consensus_nmf.py"
OUT_DIR = PROJECT / "Healthy_clean_all_fibroblast_CD_NMF"
TABLES = OUT_DIR / "tables"
FIGURES = OUT_DIR / "figures"
CONFIG_NAME = "healthy_clean_allfib_fro"
K = 24
REPS = 3
N_HVGS = 7500
MAX_CELLS_PER_STATE = 1000
MAX_ITER = 700
CONSENSUS_DISTANCE_THRESHOLD = 0.28

TARGET_STATE = "TNFRSF11B+ fib"
TOP_N = 200   # gene-list size for the GO enrichment shown in Fig. 3e

def load_recap_module():
    spec = importlib.util.spec_from_file_location("healthy_clean_c1_spectrum_export", RECAP_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {RECAP_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["healthy_clean_c1_spectrum_export"] = module
    spec.loader.exec_module(module)
    return module

def bh_fdr(pvalues: np.ndarray) -> np.ndarray:
    pvalues = np.asarray(pvalues, dtype=float)
    order = np.argsort(pvalues)
    ranked = pvalues[order] * pvalues.size / np.arange(1, pvalues.size + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(ranked)
    out[order] = np.minimum(ranked, 1.0)
    return out

def parse_gmt(path: Path) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    with path.open() as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                out[parts[0]] = {gene for gene in parts[2:] if gene}
    return out

def clean_term(term: str) -> str:
    import re

    return re.sub(r"\s*\([^)]*\)$", "", str(term))

def full_go_bp_ora(query_genes: set[str], universe: set[str], go_bp: dict[str, set[str]]) -> pd.DataFrame:
    query = query_genes & universe
    rows = []
    for term, members in go_bp.items():
        members = members & universe
        if len(members) < 5 or len(members) > 1000:
            continue
        overlap = sorted(query & members)
        if len(overlap) < 2:
            continue
        pvalue = stats.hypergeom.sf(len(overlap) - 1, len(universe), len(members), len(query))
        rows.append(
            {
                "library": "GO_Biological_Process_2023",
                "term": term,
                "term_clean": clean_term(term),
                "overlap": len(overlap),
                "term_size": len(members),
                "n_top_genes": len(query),
                "pvalue": float(pvalue),
                "overlap_genes": ";".join(overlap),
            }
        )
    out = pd.DataFrame(rows)
    out["fdr"] = bh_fdr(out["pvalue"].to_numpy())
    return out.sort_values(["fdr", "pvalue", "term_clean"]).reset_index(drop=True)

def configure_recap(recap) -> None:
    recap.OUT = OUT_DIR
    recap.TABLES = TABLES
    recap.FIGURES = FIGURES
    recap.NMF.OUT = OUT_DIR
    recap.NMF.TABLES = TABLES
    recap.NMF.FIGURES = FIGURES
    recap.NMF.CLUSTER_KEY = recap.FINAL_CLUSTER_KEY
    recap.NMF.TARGET_STATE = TARGET_STATE
    recap.NMF.PREFERRED_CLUSTER_ORDER = recap.PREFERRED_ORDER

def rerun_k24_spectra(recap):
    obs, genes, counts, log_norm = recap.load_healthy_mesenchyme()
    detected_mask = np.asarray((counts > 0).sum(axis=0)).ravel() > 0
    detected_universe = set(genes[detected_mask].astype(str))
    nmf = recap.NMF
    hvg_idx = nmf.choose_hvgs(log_norm, counts, genes, N_HVGS)
    hvg_genes = genes[hvg_idx].astype(str)
    cell_idx = nmf.balanced_cell_indices(obs, MAX_CELLS_PER_STATE, nmf.RANDOM_SEED + N_HVGS)
    labels = obs.iloc[cell_idx][recap.FINAL_CLUSTER_KEY].astype(str).to_numpy()
    cluster_order = [cluster for cluster in recap.PREFERRED_ORDER if cluster in set(labels)]
    x = log_norm[cell_idx][:, hvg_idx].toarray().astype(np.float32)

    raw_spectra = []
    normalized_spectra = []
    component_rows = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        for rep in range(REPS):
            seed = nmf.RANDOM_SEED + 1000 * (len(CONFIG_NAME) + 1) + K * 100 + rep
            model = NMF(
                n_components=K,
                init="nndsvda",
                solver="cd",
                beta_loss="frobenius",
                max_iter=MAX_ITER,
                random_state=seed,
                tol=1e-4,
            )
            w = model.fit_transform(x)
            h = model.components_.astype(np.float32)
            converged = not any(isinstance(item.message, ConvergenceWarning) for item in caught)
            caught.clear()
            for comp in range(K):
                global_index = len(component_rows)
                usage = w[:, comp]
                means = pd.Series({cluster: float(usage[labels == cluster].mean()) for cluster in cluster_order})
                top_state = str(means.idxmax())
                top_usage = float(means.max())
                second_usage = float(means.drop(index=top_state).max())
                weights = h[comp]
                raw_spectra.append(weights.astype(np.float32))
                normalized_spectra.append((weights / (np.linalg.norm(weights) + 1e-9)).astype(np.float32))
                row = {
                    "component_global_index": global_index,
                    "rep": rep,
                    "component": comp,
                    "seed": seed,
                    "converged": converged,
                    "reconstruction_error": float(model.reconstruction_err_),
                    "top_usage_state": top_state,
                    "top_usage_mean": top_usage,
                    "second_usage_mean": second_usage,
                    "usage_specificity_ratio": top_usage / (second_usage + 1e-9),
                    "usage_delta": top_usage - second_usage,
                }
                for cluster in cluster_order:
                    row[f"usage_mean__{cluster}"] = float(means.get(cluster, np.nan))
                component_rows.append(row)
            print(f"finished rep {rep}", flush=True)
    raw_spectra_mat = np.vstack(raw_spectra)
    normalized_spectra_mat = np.vstack(normalized_spectra)
    comp_df = pd.DataFrame(component_rows)

    distance = 1.0 - cosine_similarity(normalized_spectra_mat)
    try:
        clusterer = AgglomerativeClustering(
            n_clusters=None,
            metric="precomputed",
            linkage="average",
            distance_threshold=CONSENSUS_DISTANCE_THRESHOLD,
        )
    except TypeError:
        clusterer = AgglomerativeClustering(
            n_clusters=None,
            affinity="precomputed",
            linkage="average",
            distance_threshold=CONSENSUS_DISTANCE_THRESHOLD,
        )
    labels_consensus = clusterer.fit_predict(distance)
    comp_df["recomputed_consensus_cluster"] = labels_consensus
    return (
        genes.astype(str),
        detected_universe,
        hvg_genes,
        raw_spectra_mat,
        normalized_spectra_mat,
        comp_df,
        cluster_order,
    )

def save_full_spectra(
    hvg_genes: np.ndarray,
    raw_spectra_mat: np.ndarray,
    normalized_spectra_mat: np.ndarray,
    comp_df: pd.DataFrame,
) -> None:
    hvg_table = pd.DataFrame({"hvg_index": np.arange(hvg_genes.size), "gene": hvg_genes})
    hvg_table.to_csv(TABLES / "TNFRSF11B_C1_recomputed_gene_order.csv", index=False)

    member_rows = []
    for _, row in comp_df.iterrows():
        idx = int(row["component_global_index"])
        member = pd.DataFrame(
            {
                "component_global_index": idx,
                "rep": int(row["rep"]),
                "component": int(row["component"]),
                "recomputed_consensus_cluster": int(row["recomputed_consensus_cluster"]),
                "hvg_index": np.arange(hvg_genes.size),
                "gene": hvg_genes,
                "raw_spectrum_weight": raw_spectra_mat[idx],
                "l2_normalized_spectrum_weight": normalized_spectra_mat[idx],
            }
        )
        member_rows.append(member)
    pd.concat(member_rows, ignore_index=True).to_csv(
        TABLES / "TNFRSF11B_C1_recomputed_member_component_full_spectra.csv.gz",
        index=False,
    )

def build_consensus_spectra(
    hvg_genes: np.ndarray,
    normalized_spectra_mat: np.ndarray,
    comp_df: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for cid in sorted(comp_df["recomputed_consensus_cluster"].unique()):
        idx = comp_df.index[comp_df["recomputed_consensus_cluster"].eq(cid)].to_numpy()
        if idx.size < 2:
            continue
        avg = normalized_spectra_mat[idx].mean(axis=0)
        ranks = np.empty(avg.size, dtype=np.int32)
        order = np.argsort(avg)[::-1]
        ranks[order] = np.arange(1, avg.size + 1)
        rows.append(
            pd.DataFrame(
                {
                    "recomputed_consensus_cluster": int(cid),
                    "hvg_index": np.arange(hvg_genes.size),
                    "gene": hvg_genes,
                    "mean_l2_normalized_spectrum_weight": avg,
                    "rank": ranks,
                }
            )
        )
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(
        TABLES / "TNFRSF11B_C1_recomputed_consensus_full_spectra.csv.gz",
        index=False,
    )
    return out

def identify_target_consensus(hvg_genes: np.ndarray, spectra_mat: np.ndarray, comp_df: pd.DataFrame, cluster_order: list[str]):
    saved_top = pd.read_csv(TABLES / "TNFRSF11B_target_program_top100_genes.csv")
    saved_top100 = set(saved_top["gene"].astype(str))
    usage_cols = [f"usage_mean__{cluster}" for cluster in cluster_order]
    rows = []
    top_rows = []
    for cid in sorted(comp_df["recomputed_consensus_cluster"].unique()):
        idx = np.flatnonzero(comp_df["recomputed_consensus_cluster"].to_numpy() == cid)
        if idx.size < 2:
            continue
        members = comp_df.iloc[idx]
        avg = spectra_mat[idx].mean(axis=0)
        order = np.argsort(avg)[::-1]
        top100 = set(hvg_genes[order[:100]])
        mean_usage = members[usage_cols].mean(axis=0)
        top_col = str(mean_usage.idxmax())
        top_state = top_col.replace("usage_mean__", "")
        top_usage = float(mean_usage.max())
        second_usage = float(mean_usage.drop(index=top_col).max())
        rows.append(
            {
                "recomputed_consensus_cluster": int(cid),
                "n_member_components": int(idx.size),
                "top_usage_state": top_state,
                "top_usage_mean": top_usage,
                "second_usage_mean": second_usage,
                "usage_specificity_ratio": top_usage / (second_usage + 1e-9),
                "usage_delta": top_usage - second_usage,
                "saved_C1_top100_overlap": len(top100 & saved_top100),
                "saved_C1_top100_overlap_fraction": len(top100 & saved_top100) / 100,
                "top_genes_30": ";".join(hvg_genes[order[:30]]),
            }
        )
        for rank, gene_idx in enumerate(order[:TOP_N], start=1):
            top_rows.append(
                {
                    "recomputed_consensus_cluster": int(cid),
                    "rank": rank,
                    "gene": hvg_genes[gene_idx],
                    "mean_spectrum_weight": float(avg[gene_idx]),
                }
            )
    summary = pd.DataFrame(rows)
    top = pd.DataFrame(top_rows)
    candidates = summary.loc[summary["top_usage_state"].eq(TARGET_STATE)].copy()
    if candidates.empty:
        candidates = summary.copy()
    target = candidates.sort_values(
        ["saved_C1_top100_overlap", "usage_specificity_ratio", "usage_delta"],
        ascending=False,
    ).iloc[0]
    return target, summary, top

def main() -> None:
    recap = load_recap_module()
    configure_recap(recap)
    genes, detected_universe, hvg_genes, raw_spectra_mat, normalized_spectra_mat, comp_df, cluster_order = rerun_k24_spectra(recap)
    save_full_spectra(hvg_genes, raw_spectra_mat, normalized_spectra_mat, comp_df)
    consensus_full = build_consensus_spectra(hvg_genes, normalized_spectra_mat, comp_df)
    target, summary, top = identify_target_consensus(hvg_genes, normalized_spectra_mat, comp_df, cluster_order)
    cid = int(target["recomputed_consensus_cluster"])
    summary.to_csv(TABLES / "TNFRSF11B_C1_recomputed_consensus_summary.csv", index=False)
    comp_df.to_csv(TABLES / "TNFRSF11B_C1_recomputed_component_summary.csv", index=False)
    top.to_csv(TABLES / "TNFRSF11B_C1_recomputed_all_consensus_top_genes.csv", index=False)
    c1_top = top.loc[top["recomputed_consensus_cluster"].eq(cid)].sort_values("rank").copy()
    c1_top.insert(0, "matched_saved_consensus_cluster", 1)
    c1_top.to_csv(TABLES / f"TNFRSF11B_C1_recomputed_top{TOP_N}_genes.csv", index=False)
    c1_full = consensus_full.loc[consensus_full["recomputed_consensus_cluster"].eq(cid)].sort_values("rank").copy()
    c1_full.insert(0, "matched_saved_consensus_cluster", 1)
    c1_full.to_csv(TABLES / "TNFRSF11B_C1_recomputed_full_ranked_spectrum.csv.gz", index=False)

    manifest = {
        "purpose": "Recompute the final NMF spectra, export the full spectra and the C1 top-ranked genes.",
        "config_name": CONFIG_NAME,
        "input_h5ad": str(recap.H5AD),
        "cluster_key": recap.FINAL_CLUSTER_KEY,
        "target_state": TARGET_STATE,
        "n_hvgs": N_HVGS,
        "n_var_genes_in_h5ad": int(len(genes)),
        "n_detected_background_genes": int(len(detected_universe)),
        "max_cells_per_state": MAX_CELLS_PER_STATE,
        "k": K,
        "reps": REPS,
        "solver": "cd",
        "beta_loss": "frobenius",
        "max_iter": MAX_ITER,
        "nmf_init": "nndsvda",
        "nmf_tol": 1e-4,
        "random_seed_base": int(recap.NMF.RANDOM_SEED),
        "balanced_cell_seed": int(recap.NMF.RANDOM_SEED + N_HVGS),
        "replicate_seeds": [
            int(recap.NMF.RANDOM_SEED + 1000 * (len(CONFIG_NAME) + 1) + K * 100 + rep)
            for rep in range(REPS)
        ],
        "consensus_distance_threshold": CONSENSUS_DISTANCE_THRESHOLD,
        "n_top_genes_for_ora": TOP_N,
        "spectrum_used_for_consensus": "L2-normalized NMF H component weights averaged within consensus cluster",
        "matched_saved_consensus_cluster": 1,
        "recomputed_target_consensus_cluster": cid,
        "saved_C1_top100_overlap": int(target["saved_C1_top100_overlap"]),
        "saved_C1_top100_overlap_fraction": float(target["saved_C1_top100_overlap_fraction"]),
        "outputs": {
            "hvg_gene_order": "TNFRSF11B_C1_recomputed_gene_order.csv",
            "member_component_full_spectra": "TNFRSF11B_C1_recomputed_member_component_full_spectra.csv.gz",
            "consensus_full_spectra": "TNFRSF11B_C1_recomputed_consensus_full_spectra.csv.gz",
            "target_C1_full_ranked_spectrum": "TNFRSF11B_C1_recomputed_full_ranked_spectrum.csv.gz",
            "target_C1_top_genes": f"TNFRSF11B_C1_recomputed_top{TOP_N}_genes.csv",
            "GO_BP_ORA": f"TNFRSF11B_C1_top{TOP_N}_detected_background_GO_BP_ORA.csv",
        },
    }
    (TABLES / "TNFRSF11B_C1_recomputed_spectrum_export_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )

    go_bp = parse_gmt(recap.NMF.GMT_FILES["GO_Biological_Process_2023"])
    ora = full_go_bp_ora(
        set(c1_top.head(TOP_N)["gene"].astype(str)),
        detected_universe,
        go_bp,
    )
    ora.to_csv(TABLES / f"TNFRSF11B_C1_top{TOP_N}_detected_background_GO_BP_ORA.csv", index=False)

    print("Matched target consensus:")
    print(target.to_string())
    print(f"\nTop GO BP terms for the C1 top-{TOP_N} genes:")
    print(ora.nsmallest(10, "fdr")[["term_clean", "overlap", "term_size", "fdr"]].to_string(index=False))

if __name__ == "__main__":
    main()
