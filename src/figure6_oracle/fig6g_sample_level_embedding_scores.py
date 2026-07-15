from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
from scipy.stats import gaussian_kde, ttest_rel, wilcoxon
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

EMBEDDINGS = {
    "public scGPT": {
        "embedding": f"{HOCA_DATA}/scGPT/reports/pi_scvi_benchmark/pi_public_scgpt_human_embeddings.npy",
        "obs": f"{HOCA_DATA}/scGPT/reports/pi_scvi_benchmark/pi_public_scgpt_human_obs.csv",
    },
    "oral-adapted scGPT": {
        "embedding": f"{HOCA_DATA}/scGPT/reports/oral_scgpt_cap_gradient/embeddings/pi_joint_c4cap5000_supervised_l4_public_e3.npy",
        "obs": f"{HOCA_DATA}/scGPT/reports/oral_scgpt_cap_gradient/embeddings/pi_joint_c4cap5000_supervised_l4_public_e3_obs.csv",
    },
}
# large_celltype / fined_celltype are the peri-implantitis dataset's own scVI annotation.
PRED_CSV = Path(f"{HOCA_DATA}/scGPT/reports/pi_embedding_method_benchmark/benchmark_obs.csv")
OUTDIR = Path(f"{HOCA_DATA}/scGPT/reports/Figure6")
PREFIX = OUTDIR / "pi_embedding_public_vs_oral_query_labels_by_sample"

LABELS = {
    "Query broad type": "large_celltype",
    "Query fine type": "fined_celltype",
}
METRICS = ["silhouette_cosine", "knn15_purity_cosine", "knn50_purity_cosine"]
METRIC_TITLES = {
    "silhouette_cosine": "Silhouette",
    "knn15_purity_cosine": "kNN15 purity",
    "knn50_purity_cosine": "kNN50 purity",
}
MODEL_ORDER = ["public scGPT", "oral-adapted scGPT"]
MODEL_LABELS = {"public scGPT": "public\nscGPT", "oral-adapted scGPT": "oral-adapted\nscGPT"}
COLORS = {
    "silhouette_cosine": ("#9c9ede", "#393b79"),
    "knn15_purity_cosine": ("#cedb9c", "#637939"),
    "knn50_purity_cosine": ("#e7cb94", "#8c6d31"),
}

def load_and_align() -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    loaded: dict[str, tuple[np.ndarray, pd.DataFrame]] = {}
    for name, paths in EMBEDDINGS.items():
        x = np.load(paths["embedding"]).astype(np.float32, copy=False)
        obs = pd.read_csv(paths["obs"], dtype={"obs_name": str})
        if x.shape[0] != obs.shape[0]:
            raise ValueError(f"{name}: embedding rows {x.shape[0]} != obs rows {obs.shape[0]}")
        loaded[name] = (x, obs)

    pred = pd.read_csv(PRED_CSV, usecols=["obs_name", *LABELS.values()], dtype={"obs_name": str})
    pred = pred.drop_duplicates("obs_name").set_index("obs_name")
    common = loaded[MODEL_ORDER[0]][1]["obs_name"].astype(str)
    for name in MODEL_ORDER[1:]:
        common = common[common.isin(set(loaded[name][1]["obs_name"].astype(str)))]
    common = common[common.isin(set(pred.index.astype(str)))]
    common_names = common.tolist()
    if not common_names:
        raise ValueError("No common cells")

    aligned_obs = loaded[MODEL_ORDER[0]][1].set_index("obs_name").loc[common_names].reset_index()
    aligned_obs = pd.concat([aligned_obs, pred.loc[common_names].reset_index(drop=True)], axis=1)
    aligned_x = {}
    for name, (x, obs) in loaded.items():
        order = obs.reset_index().set_index("obs_name").loc[common_names]["index"].to_numpy()
        aligned_x[name] = x[order]
    return aligned_x, aligned_obs

def knn_purity(x: np.ndarray, labels: np.ndarray, k: int) -> float:
    labels = pd.Series(labels, dtype="string")
    valid = labels.notna().to_numpy()
    x = x[valid]
    labels = labels[valid].astype(str).to_numpy()
    if x.shape[0] <= k:
        return float("nan")
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine", n_jobs=-1)
    nn.fit(x)
    idx = nn.kneighbors(x, return_distance=False)[:, 1:]
    return float((labels[idx] == labels[:, None]).mean())

def silhouette(x: np.ndarray, labels: np.ndarray, min_label_cells: int = 5) -> float:
    labels = pd.Series(labels, dtype="string")
    counts = labels.value_counts()
    keep = set(counts[counts >= min_label_cells].index.astype(str))
    valid = labels.astype(str).isin(keep).to_numpy()
    x = x[valid]
    labels = labels[valid].astype(str).to_numpy()
    n_labels = len(np.unique(labels))
    if n_labels < 2 or x.shape[0] <= n_labels:
        return float("nan")
    return float(silhouette_score(x, labels, metric="cosine"))

def stars(p: float) -> str:
    if not np.isfinite(p):
        return "n.s."
    if p < 1e-4:
        return "****"
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."

def darken(color: str, factor: float = 0.50) -> tuple[float, float, float]:
    return tuple(np.clip(np.asarray(to_rgb(color)) * factor, 0, 1))

def draw_violin_box(ax: plt.Axes, values: np.ndarray, x_pos: float, color: str, rng: np.random.Generator) -> None:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return
    vmin = float(values.min())
    vmax = float(values.max())
    span = max(vmax - vmin, 1e-7)
    grid = np.linspace(vmin - span * 0.35, vmax + span * 0.35, 180)
    if values.size >= 3 and np.unique(values).size >= 2:
        try:
            density = gaussian_kde(values)(grid)
            density = density / density.max() * 0.20
            density[0] = 0.0
            density[-1] = 0.0
            ax.fill_betweenx(
                grid,
                x_pos - density,
                x_pos + density,
                facecolor=color,
                edgecolor=darken(color),
                linewidth=1.15,
                alpha=0.24,
                zorder=1,
            )
        except Exception:
            pass

    q1, med, q3 = np.quantile(values, [0.25, 0.5, 0.75])
    iqr = q3 - q1
    low = values[values >= q1 - 1.5 * iqr].min()
    high = values[values <= q3 + 1.5 * iqr].max()
    edge = "#2b2b2b"
    box_width = 0.11
    ax.add_patch(
        Rectangle(
            (x_pos - box_width / 2, q1),
            box_width,
            q3 - q1,
            facecolor=color,
            edgecolor=edge,
            linewidth=0.8,
            alpha=0.88,
            zorder=4,
        )
    )
    ax.plot([x_pos - box_width / 2, x_pos + box_width / 2], [med, med], color=edge, lw=1.0, zorder=5)
    ax.plot([x_pos, x_pos], [q3, high], color=edge, lw=0.8, zorder=4)
    ax.plot([x_pos, x_pos], [q1, low], color=edge, lw=0.8, zorder=4)
    ax.plot([x_pos - box_width * 0.55, x_pos + box_width * 0.55], [high, high], color=edge, lw=0.8, zorder=4)
    ax.plot([x_pos - box_width * 0.55, x_pos + box_width * 0.55], [low, low], color=edge, lw=0.8, zorder=4)
    jitter = rng.normal(0, 0.027, size=values.size)
    ax.scatter(
        np.full(values.size, x_pos) + jitter,
        values,
        s=15,
        color=color,
        edgecolor="#202020",
        linewidth=0.22,
        alpha=0.70,
        zorder=5,
    )

def nice_ylim(values: np.ndarray, metric: str, label_name: str) -> tuple[float, float, float, float]:
    values = values[np.isfinite(values)]
    vmin = float(values.min())
    vmax = float(values.max())
    span = max(vmax - vmin, 1e-7)
    lower = vmin - span * 0.55
    upper = vmax + span * 0.95
    if metric == "silhouette_cosine":
        lower = max(lower, -0.10)
    else:
        lower = max(lower, 0.0)
        upper = min(max(upper, vmax + 0.01), 1.02)
    bracket_y = vmax + span * 0.25
    bracket_h = span * 0.07
    upper = max(upper, bracket_y + bracket_h * 2.6)
    return lower, upper, bracket_y, bracket_h

def plot(metrics: pd.DataFrame, pvalues: pd.DataFrame) -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(6.4, 6.4), constrained_layout=True)
    rng = np.random.default_rng(20260520)
    x_positions = [0.0, 0.58]
    for row_idx, label_name in enumerate(LABELS):
        for col_idx, metric in enumerate(METRICS):
            ax = axes[row_idx, col_idx]
            sub = metrics[metrics["label_name"].eq(label_name) & metrics["metric"].eq(metric)]
            wide = sub.pivot(index="sample_id", columns="embedding", values="value").loc[:, MODEL_ORDER]
            colors = COLORS[metric]
            for x_pos, model, color in zip(x_positions, MODEL_ORDER, colors, strict=True):
                draw_violin_box(ax, wide[model].to_numpy(float), x_pos, color, rng)
            values = wide.to_numpy(float).ravel()
            ymin, ymax, bracket_y, bracket_h = nice_ylim(values, metric, label_name)
            ax.set_ylim(ymin, ymax)
            p_row = pvalues[pvalues["label_name"].eq(label_name) & pvalues["metric"].eq(metric)].iloc[0]
            ax.plot(
                [x_positions[0], x_positions[0], x_positions[1], x_positions[1]],
                [bracket_y, bracket_y + bracket_h, bracket_y + bracket_h, bracket_y],
                color="#2f2f2f",
                lw=0.8,
                clip_on=False,
            )
            ax.text(
                np.mean(x_positions),
                bracket_y + bracket_h * 1.35,
                stars(float(p_row["wilcoxon_p_bh"])),
                ha="center",
                va="bottom",
                fontsize=9.0,
                color="#202020",
            )
            ax.set_xticks(x_positions)
            ax.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER])
            ax.set_xlim(-0.28, 0.86)
            ax.grid(False)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#333333")
            ax.spines["bottom"].set_color("#333333")
            ax.spines["left"].set_linewidth(0.75)
            ax.spines["bottom"].set_linewidth(0.75)
            ax.tick_params(axis="x", length=0, pad=2)
            ax.tick_params(axis="y", width=0.65, length=2.2)
            if row_idx == 0:
                ax.set_title(METRIC_TITLES[metric], loc="center", pad=6)
            if col_idx == 0:
                ax.set_ylabel(f"{label_name}\nscore")
            else:
                ax.set_ylabel("")
    fig.suptitle("PI embedding benchmark by independent samples", x=0.02, y=1.02, ha="left", fontsize=10.0)
    fig.savefig(PREFIX.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(PREFIX.with_suffix(".png"), dpi=500, bbox_inches="tight")
    plt.close(fig)

def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    x_by_model, obs = load_and_align()
    rows: list[dict[str, object]] = []
    for sample_id, sample_obs in obs.groupby("sample_id", sort=True):
        idx = sample_obs.index.to_numpy()
        print(f"sample {sample_id}: {len(idx)} cells", flush=True)
        for model, x in x_by_model.items():
            xs = x[idx]
            for label_name, label_col in LABELS.items():
                labels = sample_obs[label_col].astype("string").to_numpy()
                rows.extend(
                    [
                        {
                            "sample_id": sample_id,
                            "n_cells": int(len(idx)),
                            "embedding": model,
                            "label_name": label_name,
                            "label_col": label_col,
                            "metric": "silhouette_cosine",
                            "value": silhouette(xs, labels),
                        },
                        {
                            "sample_id": sample_id,
                            "n_cells": int(len(idx)),
                            "embedding": model,
                            "label_name": label_name,
                            "label_col": label_col,
                            "metric": "knn15_purity_cosine",
                            "value": knn_purity(xs, labels, 15),
                        },
                        {
                            "sample_id": sample_id,
                            "n_cells": int(len(idx)),
                            "embedding": model,
                            "label_name": label_name,
                            "label_col": label_col,
                            "metric": "knn50_purity_cosine",
                            "value": knn_purity(xs, labels, 50),
                        },
                    ]
                )
    metrics = pd.DataFrame(rows)
    p_rows = []
    for label_name in LABELS:
        for metric in METRICS:
            sub = metrics[metrics["label_name"].eq(label_name) & metrics["metric"].eq(metric)]
            wide = sub.pivot(index="sample_id", columns="embedding", values="value").loc[:, MODEL_ORDER]
            public = wide["public scGPT"].to_numpy(float)
            oral = wide["oral-adapted scGPT"].to_numpy(float)
            valid = np.isfinite(public) & np.isfinite(oral)
            if valid.sum() >= 3:
                w_stat, w_p = wilcoxon(oral[valid], public[valid], alternative="two-sided", zero_method="wilcox")
                t_stat, t_p = ttest_rel(oral[valid], public[valid])
            else:
                w_stat = w_p = t_stat = t_p = np.nan
            delta = oral[valid] - public[valid]
            p_rows.append(
                {
                    "label_name": label_name,
                    "metric": metric,
                    "n_samples": int(valid.sum()),
                    "wilcoxon_stat": float(w_stat),
                    "wilcoxon_p": float(w_p),
                    "paired_t_stat": float(t_stat),
                    "paired_t_p": float(t_p),
                    "delta_oral_minus_public_mean": float(delta.mean()) if len(delta) else np.nan,
                    "delta_oral_minus_public_median": float(np.median(delta)) if len(delta) else np.nan,
                    "n_oral_greater_than_public": int((delta > 0).sum()),
                }
            )
    pvalues = pd.DataFrame(p_rows)
    valid_p = pvalues["wilcoxon_p"].notna().to_numpy()
    pvalues["wilcoxon_p_bh"] = np.nan
    if valid_p.any():
        p = pvalues.loc[valid_p, "wilcoxon_p"].to_numpy(float)
        order = np.argsort(p)
        n = len(p)
        ranks = np.arange(1, n + 1)
        bh = np.minimum.accumulate((p[order] * n / ranks)[::-1])[::-1]
        corrected = np.empty(n)
        corrected[order] = np.minimum(bh, 1.0)
        pvalues.loc[valid_p, "wilcoxon_p_bh"] = corrected
    summary = (
        metrics.groupby(["embedding", "label_name", "label_col", "metric"], observed=True)["value"]
        .agg(["mean", "median", "std", "count"])
        .reset_index()
    )
    metrics.to_csv(PREFIX.with_name(PREFIX.name + "_metrics.tsv"), sep="\t", index=False)
    summary.to_csv(PREFIX.with_name(PREFIX.name + "_summary.tsv"), sep="\t", index=False)
    pvalues.to_csv(PREFIX.with_name(PREFIX.name + "_paired_tests.tsv"), sep="\t", index=False)
    (PREFIX.with_name(PREFIX.name + "_metadata.json")).write_text(
        json.dumps(
            {
                "statistical_unit": "sample_id",
                "n_samples": int(obs["sample_id"].nunique()),
                "query_label_source": str(PRED_CSV),
                "labels": LABELS,
                "embeddings": EMBEDDINGS,
                "test": "paired Wilcoxon and paired t-test across sample_id values",
                "silhouette_note": "For each sample, labels with fewer than 5 cells were excluded from silhouette only.",
            },
            indent=2,
        )
        + "\n"
    )
    plot(metrics, pvalues)
    print(PREFIX.with_suffix(".pdf"))
    print(PREFIX.with_name(PREFIX.name + "_paired_tests.tsv"))

if __name__ == "__main__":
    main()
