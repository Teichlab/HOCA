#!/usr/bin/env python3
"""Broad multi-parameter NMF screen for healthy gingival fibroblast states.

The goal is to recover de novo, state-associated programs. Components are ranked by:
- consensus stability across K/replicate runs,
- cell-state usage specificity,
- public GO/Reactome/Hallmark enrichment of top genes.
"""

from __future__ import annotations

import os

HOCA_DATA = os.environ.get("HOCA_DATA", "data")

import re
import warnings
from dataclasses import dataclass
import sys
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import sparse, stats
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics.pairwise import cosine_similarity


PROJECT = Path(
    f"{HOCA_DATA}/fibroblast_analysis/"
    "gingival_fibroblast_programs"
)
H5AD = Path(
    f"{HOCA_DATA}/h5ad/"
    "gingival_scVI_annotated.h5ad"
)
OUT = PROJECT / "fibroblast_multik_nmf_screen"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"

RESOURCES = Path(f"{HOCA_DATA}/cell_proportion/pathway_module_analysis/resources")
GMT_FILES = {
    "GO_Biological_Process_2023": RESOURCES / "GO_Biological_Process_2023.gmt",
    "Reactome_2022": RESOURCES / "Reactome_2022.gmt",
    "MSigDB_Hallmark_2020": RESOURCES / "MSigDB_Hallmark_2020.gmt",
}

CLUSTER_KEY = "celltype_level4"
RANDOM_SEED = 31
CONSENSUS_DISTANCE_THRESHOLD = 0.28

PREFERRED_CLUSTER_ORDER = [
    "DKK3+ gingival fib",
    "CXCL6+ fib",
    "PRSS35+ gingival fib",
    "ASIP+ gingival fib",
    "Peri-epithelial fib",
    "Universal fib",
    "Perivascular fib",
    "Stress-response fib",
    "Inflammatory fib",
    "CCL21+ FRC-like fib",
    "WNT16+ fib",
    "Perineural fib",
]

BIOLOGY_PATTERNS = {
    "WNT_BMP_epithelial": re.compile(r"wnt|bmp|epithe|epiderm|keratin", re.IGNORECASE),
    "Inflammation_chemokine": re.compile(r"inflamm|chemokine|cytokine|interleukin|leukocyte|neutrophil|myeloid|immune", re.IGNORECASE),
    "ECM_matrix_remodeling": re.compile(r"extracellular matrix|collagen|matrix|adhesion|integrin|migration|wound", re.IGNORECASE),
    "Osteogenic_skeletal": re.compile(r"bone|skelet|ossification|mineral", re.IGNORECASE),
    "Hypoxia_stress": re.compile(r"hypoxia|stress|response to oxygen|unfolded protein|heat shock", re.IGNORECASE),
    "Vascular_perivascular": re.compile(r"vascular|endothelial|angiogenesis|blood vessel|smooth muscle|pericyte", re.IGNORECASE),
}


@dataclass(frozen=True)
class NMFConfig:
    config_name: str
    n_hvgs: int
    max_cells_per_state: int
    ks: tuple[int, ...]
    reps: int
    solver: str
    beta_loss: str
    max_iter: int


CONFIGS = [
    NMFConfig(
        config_name="hvg2500_bal800_fro",
        n_hvgs=2500,
        max_cells_per_state=800,
        ks=(8, 12, 16, 20, 24, 28, 34, 40, 46, 54),
        reps=4,
        solver="cd",
        beta_loss="frobenius",
        max_iter=700,
    ),
    NMFConfig(
        config_name="hvg4000_bal1200_fro",
        n_hvgs=4000,
        max_cells_per_state=1200,
        ks=(10, 14, 18, 22, 26, 34, 42, 50, 60),
        reps=3,
        solver="cd",
        beta_loss="frobenius",
        max_iter=700,
    ),
    NMFConfig(
        config_name="hvg3000_bal1000_kl",
        n_hvgs=3000,
        max_cells_per_state=1000,
        ks=(12, 18, 24, 30, 40, 50),
        reps=3,
        solver="mu",
        beta_loss="kullback-leibler",
        max_iter=900,
    ),
]


SCRIPT_DIR = Path(__file__).resolve().parent
_SHARED = next(p / "_shared" for p in SCRIPT_DIR.parents if (p / "_shared").is_dir())
sys.path.insert(0, str(_SHARED))
import h5ad_io as BASE  # noqa: E402


def parse_gmt(path: Path) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    with path.open() as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                out[parts[0]] = {gene for gene in parts[2:] if gene}
    return out


def bh_fdr(pvalues: np.ndarray) -> np.ndarray:
    pvalues = np.asarray(pvalues, dtype=float)
    if pvalues.size == 0:
        return pvalues
    order = np.argsort(pvalues)
    ranked = pvalues[order] * pvalues.size / np.arange(1, pvalues.size + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(ranked)
    out[order] = np.minimum(ranked, 1.0)
    return out


def load_healthy_fibroblasts():
    obs_cols = [
        "source",
        "disease",
        "sampled_site_condition",
        "tissue",
        "celltype_level3",
        "celltype_level4",
        "donor_id",
        "sample_id_raw",
        "dataset_name",
        "study",
    ]
    with h5py.File(H5AD, "r") as h5:
        obs_group = h5["obs"]
        obs_all = pd.DataFrame({col: BASE.read_obs_col(obs_group, col) for col in obs_cols if col in obs_group})
        genes = BASE.read_var_names(h5)
        mask = (
            obs_all["source"].astype(str).eq("Healthy")
            & obs_all["disease"].astype(str).eq("Normal")
            & obs_all["sampled_site_condition"].astype(str).eq("healthy")
            & obs_all["tissue"].astype(str).eq("Gingival Mucosa")
            & obs_all["celltype_level3"].astype(str).eq("Stromal fib")
        )
        rows = np.flatnonzero(mask.to_numpy())
        obs = obs_all.loc[mask].reset_index(drop=True).copy()
        counts = BASE.read_csr_rows(h5["layers"]["counts"], rows)
    _, log_norm, library_size = BASE.normalize_counts(counts)
    obs["library_size"] = library_size
    return obs, genes, counts, log_norm


def choose_hvgs(log_norm: sparse.csr_matrix, counts: sparse.csr_matrix, genes: np.ndarray, n_hvgs: int) -> np.ndarray:
    detected = counts.copy()
    detected.data = np.ones_like(detected.data, dtype=np.float32)
    pct = np.asarray(detected.mean(axis=0)).ravel()
    mean = np.asarray(log_norm.mean(axis=0)).ravel()
    mean_sq = np.asarray(log_norm.power(2).mean(axis=0)).ravel()
    variance = np.maximum(mean_sq - mean**2, 0)
    dispersion = variance / (mean + 1e-3)
    gene_series = pd.Series(genes)
    exclude = gene_series.str.startswith(("MT-", "RPL", "RPS", "MTRNR"), na=False).to_numpy()
    eligible = np.flatnonzero((pct >= 0.02) & (pct <= 0.98) & (mean >= 0.02) & ~exclude)
    ranked = eligible[np.argsort(dispersion[eligible])[::-1]]
    return ranked[: min(n_hvgs, ranked.size)]


def balanced_cell_indices(obs: pd.DataFrame, max_cells_per_state: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    chosen = []
    for cluster in PREFERRED_CLUSTER_ORDER:
        idx = np.flatnonzero(obs[CLUSTER_KEY].astype(str).to_numpy() == cluster)
        if idx.size == 0:
            continue
        n = min(idx.size, max_cells_per_state)
        if idx.size > n:
            idx = rng.choice(idx, size=n, replace=False)
        chosen.append(idx)
    return np.sort(np.concatenate(chosen))


def public_category_unions(gmts: dict[str, dict[str, set[str]]], universe: set[str]) -> dict[str, set[str]]:
    unions = {name: set() for name in BIOLOGY_PATTERNS}
    for lib in gmts.values():
        for term, members in lib.items():
            for label, pattern in BIOLOGY_PATTERNS.items():
                if pattern.search(term):
                    unions[label] |= members
    return {label: genes & universe for label, genes in unions.items()}


def ora_top_terms(top_genes: set[str], universe: set[str], gmts: dict[str, dict[str, set[str]]], max_terms: int = 5) -> pd.DataFrame:
    rows = []
    genes = top_genes & universe
    if len(genes) < 5:
        return pd.DataFrame()
    for library, gene_sets in gmts.items():
        for term, members in gene_sets.items():
            members = members & universe
            if len(members) < 5 or len(members) > 1000:
                continue
            overlap = sorted(genes & members)
            if len(overlap) < 2:
                continue
            pvalue = stats.hypergeom.sf(len(overlap) - 1, len(universe), len(members), len(genes))
            rows.append(
                {
                    "library": library,
                    "term": term,
                    "overlap": len(overlap),
                    "term_size": len(members),
                    "n_top_genes": len(genes),
                    "pvalue": float(pvalue),
                    "overlap_genes": ";".join(overlap),
                }
            )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["fdr"] = bh_fdr(out["pvalue"].to_numpy())
    return out.sort_values(["fdr", "pvalue", "term"]).head(max_terms).reset_index(drop=True)


def run_single_config(
    config: NMFConfig,
    obs: pd.DataFrame,
    genes: np.ndarray,
    counts: sparse.csr_matrix,
    log_norm: sparse.csr_matrix,
    gmts: dict[str, dict[str, set[str]]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    print(f"[config] {config.config_name}", flush=True)
    config_dir = TABLES / config.config_name
    config_dir.mkdir(parents=True, exist_ok=True)

    hvg_idx = choose_hvgs(log_norm, counts, genes, config.n_hvgs)
    hvg_genes = genes[hvg_idx]
    cell_idx = balanced_cell_indices(obs, config.max_cells_per_state, RANDOM_SEED + config.n_hvgs)
    labels = obs.iloc[cell_idx][CLUSTER_KEY].astype(str).to_numpy()
    cell_counts = pd.Series(labels).value_counts().rename_axis(CLUSTER_KEY).reset_index(name="n_cells")
    pd.DataFrame({"gene": hvg_genes}).to_csv(config_dir / "hvg_genes.csv", index=False)
    cell_counts.to_csv(config_dir / "balanced_cell_counts.csv", index=False)

    X = log_norm[cell_idx][:, hvg_idx].toarray().astype(np.float32)
    cluster_order = [c for c in PREFERRED_CLUSTER_ORDER if c in set(labels)]
    category_unions = public_category_unions(gmts, set(hvg_genes))

    component_rows = []
    top_gene_rows = []
    spectra = []
    usage_means = []
    run_id = 0

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        for k in config.ks:
            for rep in range(config.reps):
                seed = RANDOM_SEED + 1000 * (len(config.config_name) + 1) + k * 100 + rep
                model = NMF(
                    n_components=k,
                    init="nndsvda",
                    solver=config.solver,
                    beta_loss=config.beta_loss,
                    max_iter=config.max_iter,
                    random_state=seed,
                    tol=1e-4,
                )
                W = model.fit_transform(X)
                H = model.components_.astype(np.float32)
                converged = not any(isinstance(w.message, ConvergenceWarning) for w in caught)
                caught.clear()
                for comp in range(k):
                    usage = W[:, comp]
                    means = pd.Series({cluster: float(usage[labels == cluster].mean()) for cluster in cluster_order})
                    top_state = str(means.idxmax())
                    top_usage = float(means.max())
                    second_usage = float(means.drop(index=top_state).max()) if means.size > 1 else 0.0
                    weights = H[comp]
                    norm_weights = weights / (np.linalg.norm(weights) + 1e-9)
                    spectra.append(norm_weights)
                    top_order = np.argsort(weights)[::-1]
                    top50 = set(hvg_genes[top_order[:50]])
                    top100 = set(hvg_genes[top_order[:100]])
                    row = {
                        "config_name": config.config_name,
                        "run_id": run_id,
                        "k": k,
                        "rep": rep,
                        "component": comp,
                        "solver": config.solver,
                        "beta_loss": config.beta_loss,
                        "n_hvgs": config.n_hvgs,
                        "max_cells_per_state": config.max_cells_per_state,
                        "converged": converged,
                        "reconstruction_error": float(model.reconstruction_err_),
                        "top_usage_state": top_state,
                        "top_usage_mean": top_usage,
                        "second_usage_mean": second_usage,
                        "usage_specificity_ratio": top_usage / (second_usage + 1e-9),
                        "usage_delta": top_usage - second_usage,
                        "top_genes_30": ";".join(hvg_genes[top_order[:30]]),
                    }
                    for cluster in cluster_order:
                        row[f"usage_mean__{cluster}"] = float(means.get(cluster, np.nan))
                    for label, ref_genes in category_unions.items():
                        row[f"{label}_top50_overlap"] = len(top50 & ref_genes)
                        row[f"{label}_top100_overlap"] = len(top100 & ref_genes)
                    component_rows.append(row)
                    usage_means.append(means)
                    for rank, gene_idx in enumerate(top_order[:100], start=1):
                        top_gene_rows.append(
                            {
                                "config_name": config.config_name,
                                "run_id": run_id,
                                "k": k,
                                "rep": rep,
                                "component": comp,
                                "rank": rank,
                                "gene": hvg_genes[gene_idx],
                                "weight": float(weights[gene_idx]),
                            }
                        )
                print(f"  finished k={k} rep={rep}", flush=True)
                run_id += 1

    comp_df = pd.DataFrame(component_rows)
    top_genes_df = pd.DataFrame(top_gene_rows)
    spectra_mat = np.vstack(spectra)
    comp_df.to_csv(config_dir / "component_summary.csv", index=False)
    top_genes_df.to_csv(config_dir / "component_top100_genes.csv", index=False)

    distance = 1.0 - cosine_similarity(spectra_mat)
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
    consensus_labels = clusterer.fit_predict(distance)
    comp_df["consensus_cluster"] = consensus_labels
    comp_df.to_csv(config_dir / "component_summary_with_consensus.csv", index=False)

    consensus_rows = []
    consensus_top_rows = []
    ora_rows = []
    usage_cols = [f"usage_mean__{cluster}" for cluster in cluster_order]
    for cid in sorted(np.unique(consensus_labels)):
        member_idx = np.flatnonzero(consensus_labels == cid)
        members = comp_df.iloc[member_idx].copy()
        if members.shape[0] < 2:
            continue
        avg_spectrum = spectra_mat[member_idx].mean(axis=0)
        top_order = np.argsort(avg_spectrum)[::-1]
        top50 = set(hvg_genes[top_order[:50]])
        top100 = set(hvg_genes[top_order[:100]])
        mean_usage = members[usage_cols].mean(axis=0)
        top_usage_col = str(mean_usage.idxmax())
        top_state = top_usage_col.replace("usage_mean__", "")
        top_usage = float(mean_usage.max())
        second_usage = float(mean_usage.drop(index=top_usage_col).max()) if mean_usage.size > 1 else 0.0
        intra_cos = cosine_similarity(spectra_mat[member_idx])
        if intra_cos.shape[0] > 1:
            mean_pairwise_cosine = float(intra_cos[np.triu_indices_from(intra_cos, k=1)].mean())
        else:
            mean_pairwise_cosine = np.nan
        row = {
            "config_name": config.config_name,
            "consensus_cluster": int(cid),
            "n_member_components": int(members.shape[0]),
            "n_k_values": int(members["k"].nunique()),
            "k_values": ";".join(map(str, sorted(members["k"].unique()))),
            "n_replicates": int(members[["k", "rep"]].drop_duplicates().shape[0]),
            "mean_pairwise_cosine": mean_pairwise_cosine,
            "top_usage_state": top_state,
            "top_usage_mean": top_usage,
            "second_usage_mean": second_usage,
            "usage_specificity_ratio": top_usage / (second_usage + 1e-9),
            "usage_delta": top_usage - second_usage,
            "fraction_members_same_top_state": float((members["top_usage_state"] == top_state).mean()),
            "top_genes_30": ";".join(hvg_genes[top_order[:30]]),
        }
        for cluster in cluster_order:
            col = f"usage_mean__{cluster}"
            row[col] = float(mean_usage.get(col, np.nan))
        for label, ref_genes in category_unions.items():
            row[f"{label}_top50_overlap"] = len(top50 & ref_genes)
            row[f"{label}_top100_overlap"] = len(top100 & ref_genes)

        ora = ora_top_terms(top100, set(hvg_genes), gmts, max_terms=8)
        if not ora.empty:
            for _, term_row in ora.iterrows():
                ora_rows.append(
                    {
                        "config_name": config.config_name,
                        "consensus_cluster": int(cid),
                        **term_row.to_dict(),
                    }
                )
            best = ora.iloc[0]
            row["top_public_term_library"] = best["library"]
            row["top_public_term"] = best["term"]
            row["top_public_term_fdr"] = float(best["fdr"])
            row["top_public_term_overlap_genes"] = best["overlap_genes"]
        else:
            row["top_public_term_library"] = ""
            row["top_public_term"] = ""
            row["top_public_term_fdr"] = np.nan
            row["top_public_term_overlap_genes"] = ""
        row["public_biology_score"] = sum(row[f"{label}_top50_overlap"] for label in BIOLOGY_PATTERNS)
        row["state_program_score"] = (
            np.log2(row["usage_specificity_ratio"] + 1.0) * 2.0
            + row["usage_delta"]
            + row["fraction_members_same_top_state"] * 1.5
            + min(row["n_k_values"], 5) * 0.25
            + row["mean_pairwise_cosine"] * 1.5
            + row["public_biology_score"] * 0.03
        )
        consensus_rows.append(row)
        for rank, gene_idx in enumerate(top_order[:100], start=1):
            consensus_top_rows.append(
                {
                    "config_name": config.config_name,
                    "consensus_cluster": int(cid),
                    "rank": rank,
                    "gene": hvg_genes[gene_idx],
                    "mean_spectrum_weight": float(avg_spectrum[gene_idx]),
                }
            )

    consensus_df = pd.DataFrame(consensus_rows).sort_values(["top_usage_state", "state_program_score"], ascending=[True, False])
    consensus_top_df = pd.DataFrame(consensus_top_rows)
    ora_df = pd.DataFrame(ora_rows)
    consensus_df.to_csv(config_dir / "consensus_component_summary.csv", index=False)
    consensus_top_df.to_csv(config_dir / "consensus_component_top100_genes.csv", index=False)
    ora_df.to_csv(config_dir / "consensus_component_top100_public_ORA.csv", index=False)
    return consensus_df, consensus_top_df, ora_df


def combine_and_rank(all_consensus: list[pd.DataFrame], all_top: list[pd.DataFrame], all_ora: list[pd.DataFrame]) -> pd.DataFrame:
    consensus = pd.concat(all_consensus, ignore_index=True) if all_consensus else pd.DataFrame()
    top = pd.concat(all_top, ignore_index=True) if all_top else pd.DataFrame()
    ora = pd.concat(all_ora, ignore_index=True) if all_ora else pd.DataFrame()
    consensus.to_csv(TABLES / "all_consensus_component_summary.csv", index=False)
    top.to_csv(TABLES / "all_consensus_component_top100_genes.csv", index=False)
    ora.to_csv(TABLES / "all_consensus_component_top100_public_ORA.csv", index=False)
    if consensus.empty:
        return consensus

    counts = pd.read_csv(TABLES / "healthy_fibroblast_state_counts.csv")
    count_map = dict(zip(counts[CLUSTER_KEY], counts["n_cells"]))
    consensus["target_state_n_cells"] = consensus["top_usage_state"].map(count_map).fillna(0).astype(int)
    consensus["reliability"] = np.where(
        consensus["target_state_n_cells"] >= 100,
        "well_powered",
        np.where(consensus["target_state_n_cells"] >= 30, "limited_cells", "very_few_cells"),
    )
    ranked = consensus.sort_values(
        ["top_usage_state", "state_program_score", "n_k_values", "mean_pairwise_cosine"],
        ascending=[True, False, False, False],
    )
    ranked.to_csv(TABLES / "ranked_state_specific_consensus_components.csv", index=False)
    best = ranked.groupby("top_usage_state", sort=False).head(5).reset_index(drop=True)
    best.to_csv(TABLES / "best_components_by_fibroblast_state.csv", index=False)
    return best


def plot_best_components(best: pd.DataFrame) -> None:
    if best.empty:
        return
    top = best.groupby("top_usage_state", sort=False).head(1).copy()
    state_order = [s for s in PREFERRED_CLUSTER_ORDER if s in set(top["top_usage_state"])]
    top["top_usage_state"] = pd.Categorical(top["top_usage_state"], categories=state_order, ordered=True)
    top = top.sort_values("top_usage_state")
    labels = [
        f"{row.top_usage_state}\n{row.config_name} C{int(row.consensus_cluster)}"
        for _, row in top.iterrows()
    ]
    sns.set_theme(style="whitegrid", context="paper")
    fig, ax = plt.subplots(figsize=(9.5, max(4.0, 0.55 * len(labels))), constrained_layout=True)
    ax.barh(labels, top["state_program_score"], color="#2c7fb8", edgecolor="#333333", linewidth=0.3)
    ax.set_xlabel("State-specific NMF support score")
    ax.set_ylabel("")
    ax.set_title("Best de novo NMF program per healthy fibroblast state")
    for y, (_, row) in enumerate(top.iterrows()):
        genes = ";".join(str(row["top_genes_30"]).split(";")[:5])
        term = str(row.get("top_public_term", ""))
        if len(term) > 52:
            term = term[:49] + "..."
        ax.text(row["state_program_score"] + 0.04, y, genes + ("\n" + term if term else ""), va="center", fontsize=6)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"figure_best_nmf_program_per_fibroblast_state.{ext}", dpi=300)
    plt.close(fig)


def write_readme(best: pd.DataFrame) -> None:
    lines = [
        "# PD Healthy Fibroblast Multi-K NMF Screen",
        "",
        "Input subset: Healthy/Normal Gingival Mucosa stromal fibroblasts only.",
        "",
        "This is a broad cNMF-style consensus NMF screen across multiple parameter configurations:",
    ]
    for cfg in CONFIGS:
        lines.append(
            f"- `{cfg.config_name}`: HVGs={cfg.n_hvgs}, max cells/state={cfg.max_cells_per_state}, "
            f"K={list(cfg.ks)}, reps={cfg.reps}, solver={cfg.solver}, beta={cfg.beta_loss}."
        )
    lines.extend(
        [
            "",
            "Components are ranked by consensus stability, state-specific usage, and public GO/Reactome/Hallmark enrichment of their top genes.",
                "",
            "Best component per state:",
        ]
    )
    if not best.empty:
        for state, sub in best.groupby("top_usage_state", sort=False):
            row = sub.iloc[0]
            lines.append(
                f"- `{state}` ({row['reliability']}): `{row['config_name']}` C{int(row['consensus_cluster'])}, "
                f"score={row['state_program_score']:.2f}, ratio={row['usage_specificity_ratio']:.2f}, "
                f"top genes={';'.join(str(row['top_genes_30']).split(';')[:12])}, "
                f"top public term={row.get('top_public_term', '')}"
            )
    (OUT / "README_fibroblast_multik_nmf_screen.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    gmts = {name: parse_gmt(path) for name, path in GMT_FILES.items()}
    obs, genes, counts, log_norm = load_healthy_fibroblasts()
    obs[CLUSTER_KEY].astype(str).value_counts().rename_axis(CLUSTER_KEY).reset_index(name="n_cells").to_csv(
        TABLES / "healthy_fibroblast_state_counts.csv",
        index=False,
    )

    all_consensus = []
    all_top = []
    all_ora = []
    for config in CONFIGS:
        consensus, top, ora = run_single_config(config, obs, genes, counts, log_norm, gmts)
        all_consensus.append(consensus)
        all_top.append(top)
        all_ora.append(ora)
    best = combine_and_rank(all_consensus, all_top, all_ora)
    plot_best_components(best)
    write_readme(best)
    print(f"Done: {OUT}")


if __name__ == "__main__":
    main()
