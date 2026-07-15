"""Run a cap-size gradient benchmark for oral supervised scGPT adaptation.

This benchmark asks whether supervised oral atlas adaptation makes public
scGPT more suitable for oral query data, and whether the effect scales with
the number of reference cells per level4 class.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import anndata as ad
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

HERE = Path(__file__).resolve().parent
DEFAULT_CAPS = [50, 100, 250, 500, 1000, 2500, 5000]
RESOLUTIONS = [0.5, 1.0, 2.0]
Cap = int | str | None


def cap_token(cap: Cap) -> str:
    """Return the artifact token for a finite cap or the uncapped endpoint."""
    return "all" if cap is None else str(cap)

def run(cmd: list[str], *, dry_run: bool = False) -> None:
    print(" ".join(cmd), flush=True)
    if not dry_run:
        subprocess.run(cmd, check=True)

def train_artifact(
    *,
    cap: Cap,
    outdir: Path,
    reference_h5ad: str,
    model_dir: str,
    epochs: int,
    batch_size: int,
    eval_batch_size: int,
    lr: float,
    random_state: int,
    dry_run: bool,
) -> Path:
    token = cap_token(cap)
    artifact = outdir / "artifacts" / f"joint_c4cap{token}_supervised_l4_public_e{epochs}"
    if (artifact / "summary.json").exists() and (artifact / "best_model.pt").exists():
        print(f"[skip train] {artifact}", flush=True)
        return artifact
    cmd = [
        sys.executable,
        str(HERE / "train_oracle_supervised.py"),
        "--mode",
        "joint",
        "--label-level",
        "level4",
        "--h5ad",
        reference_h5ad,
        "--outdir",
        str(artifact),
        "--model-dir",
        model_dir,
        "--matrix-layer",
        "counts",
        "--max-cells-per-class",
        str(0 if cap is None else cap),
        "--balance-level",
        "level4",
        "--test-size",
        "0.2",
        "--random-state",
        str(random_state),
        "--epochs",
        str(epochs),
        "--batch-size",
        str(batch_size),
        "--eval-batch-size",
        str(eval_batch_size),
        "--lr",
        str(lr),
        "--weight-decay",
        "1e-4",
        "--class-weight-power",
        "0.5",
        "--max-length",
        "1200",
        "--device",
        "cuda",
        "--unfreeze-last-n-layers",
        "4",
        "--train-embeddings",
        "--seed-training-rng",
        "--log-every",
        "100",
    ]
    run(cmd, dry_run=dry_run)
    return artifact

def embed_pi(
    *,
    cap: Cap,
    artifact: Path,
    outdir: Path,
    pi_h5ad: str,
    batch_size: int,
    epochs: int,
    dry_run: bool,
) -> tuple[Path, Path]:
    token = cap_token(cap)
    emb = outdir / "embeddings" / f"pi_joint_c4cap{token}_supervised_l4_public_e{epochs}.npy"
    obs = outdir / "embeddings" / f"pi_joint_c4cap{token}_supervised_l4_public_e{epochs}_obs.csv"
    stats = outdir / "embeddings" / f"pi_joint_c4cap{token}_supervised_l4_public_e{epochs}.stats.json"
    if emb.exists() and obs.exists():
        print(f"[skip embed] {emb}", flush=True)
        return emb, obs
    cmd = [
        sys.executable,
        str(HERE / "embed_scgpt_sparse.py"),
        "--h5ad",
        pi_h5ad,
        "--model-dir",
        str(artifact),
        "--out-npy",
        str(emb),
        "--out-obs-csv",
        str(obs),
        "--out-stats-json",
        str(stats),
        "--matrix-layer",
        "counts",
        "--obs-columns",
        "condition",
        "sample_id",
        "large_celltype",
        "fined_celltype",
        "--batch-size",
        str(batch_size),
        "--max-length",
        "1200",
        "--device",
        "cuda",
    ]
    run(cmd, dry_run=dry_run)
    return emb, obs

def _knn_indices(x: np.ndarray, k: int) -> np.ndarray:
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine")
    nn.fit(x)
    return nn.kneighbors(x, return_distance=False)[:, 1:]

def _knn_purity(labels: np.ndarray, indices: np.ndarray) -> float:
    return float((labels[indices] == labels[:, None]).mean())

def _silhouette(x: np.ndarray, labels: np.ndarray, max_cells: int, seed: int) -> float:
    valid = pd.Series(labels).notna().to_numpy()
    x = x[valid]
    labels = labels[valid]
    if len(np.unique(labels)) < 2:
        return float("nan")
    if max_cells > 0 and x.shape[0] > max_cells:
        rng = np.random.default_rng(seed)
        keep = rng.choice(x.shape[0], size=max_cells, replace=False)
        x = x[keep]
        labels = labels[keep]
    return float(silhouette_score(x, labels, metric="cosine"))

def metric_rows_for_embedding(
    *,
    embedding_name: str,
    cap: Cap,
    x: np.ndarray,
    obs: pd.DataFrame,
    seed: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    metric_rows: list[dict[str, object]] = []
    leiden_rows: list[dict[str, object]] = []
    x = np.asarray(x, dtype=np.float32)
    knn15 = _knn_indices(x, 15)
    knn50 = _knn_indices(x, 50)
    for label_col in ["large_celltype", "fined_celltype"]:
        labels = obs[label_col].astype("string").to_numpy()
        metric_rows.append(
            {
                "embedding": embedding_name,
                "cap_per_level4_class": cap_token(cap),
                "label": label_col,
                "n_cells": int(x.shape[0]),
                "n_labels": int(pd.Series(labels).nunique(dropna=True)),
                "silhouette_cosine": _silhouette(x, labels, 20000, seed),
                "knn15_purity_cosine": _knn_purity(labels, knn15),
                "knn50_purity_cosine": _knn_purity(labels, knn50),
            }
        )

    adata = ad.AnnData(X=x)
    adata.obs = obs[["large_celltype", "fined_celltype"]].copy()
    sc.pp.neighbors(adata, n_neighbors=25, metric="cosine", use_rep="X", random_state=seed)
    for resolution in RESOLUTIONS:
        key = f"leiden_r{str(resolution).replace('.', 'p')}"
        sc.tl.leiden(adata, resolution=resolution, key_added=key, random_state=seed)
        cluster = adata.obs[key].astype(str)
        for label_col in ["large_celltype", "fined_celltype"]:
            labels = adata.obs[label_col].astype(str)
            leiden_rows.append(
                {
                    "embedding": embedding_name,
                    "cap_per_level4_class": cap_token(cap),
                    "resolution": resolution,
                    "n_clusters": int(cluster.nunique()),
                    "label": label_col,
                    "n_labels": int(labels.nunique()),
                    "ARI": float(adjusted_rand_score(labels, cluster)),
                    "NMI": float(normalized_mutual_info_score(labels, cluster)),
                }
            )
    return metric_rows, leiden_rows

def collect_metrics(
    *,
    outdir: Path,
    caps: list[Cap],
    seed: int,
    epochs: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    leiden_rows: list[dict[str, object]] = []
    training_rows: list[dict[str, object]] = []

    public_emb = Path("reports/pi_scvi_benchmark/pi_public_scgpt_human_embeddings.npy")
    public_obs = Path("reports/pi_scvi_benchmark/pi_public_scgpt_human_obs.csv")
    if public_emb.exists() and public_obs.exists():
        r, l = metric_rows_for_embedding(
            embedding_name="public_scGPT_human",
            cap="public",
            x=np.load(public_emb),
            obs=pd.read_csv(public_obs),
            seed=seed,
        )
        rows.extend(r)
        leiden_rows.extend(l)

    for cap in caps:
        token = cap_token(cap)
        artifact = outdir / "artifacts" / f"joint_c4cap{token}_supervised_l4_public_e{epochs}"
        summary_path = artifact / "summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            training_rows.append(
                {
                    "embedding": f"oral_supervised_l4_cap{token}",
                    "cap_per_level4_class": token,
                    "n_selected_cells": summary.get("n_selected_cells"),
                    "n_train_cells": summary.get("n_train_cells"),
                    "n_validation_cells": summary.get("n_validation_cells"),
                    "n_classes": summary.get("n_classes"),
                    "best_reference_macro_f1": summary.get("best_macro_f1"),
                    "epochs": summary.get("epochs"),
                    "lr": summary.get("lr"),
                }
            )
        emb = outdir / "embeddings" / f"pi_joint_c4cap{token}_supervised_l4_public_e{epochs}.npy"
        obs = outdir / "embeddings" / f"pi_joint_c4cap{token}_supervised_l4_public_e{epochs}_obs.csv"
        if emb.exists() and obs.exists():
            r, l = metric_rows_for_embedding(
                embedding_name=f"oral_supervised_l4_cap{token}",
                cap=cap,
                x=np.load(emb),
                obs=pd.read_csv(obs),
                seed=seed,
            )
            rows.extend(r)
            leiden_rows.extend(l)

    embedding_metrics = pd.DataFrame(rows)
    leiden_metrics = pd.DataFrame(leiden_rows)
    training_metrics = pd.DataFrame(training_rows)
    embedding_metrics.to_csv(outdir / "pi_embedding_scale_metrics.tsv", sep="\t", index=False)
    leiden_metrics.to_csv(outdir / "pi_leiden_scale_metrics.tsv", sep="\t", index=False)
    training_metrics.to_csv(outdir / "reference_training_scale_metrics.tsv", sep="\t", index=False)
    return embedding_metrics, leiden_metrics, training_metrics

def best_leiden(leiden: pd.DataFrame) -> pd.DataFrame:
    if leiden.empty:
        return leiden
    rows = []
    for (embedding, label), sub in leiden.groupby(["embedding", "label"], observed=True):
        rows.append(sub.sort_values("ARI", ascending=False).iloc[0])
    return pd.DataFrame(rows)

def _cap_numeric(series: pd.Series) -> pd.Series:
    # Map the categorical "public" and uncapped "all" endpoints to numeric x
    # positions for the log-scale axis.
    return pd.to_numeric(series.replace({"public": 0, "all": 10000}), errors="coerce")

def plot_metrics(
    *,
    outdir: Path,
    embedding_metrics: pd.DataFrame,
    leiden_metrics: pd.DataFrame,
    training_metrics: pd.DataFrame,
) -> None:
    figdir = outdir / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 450,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
        }
    )
    sns.set_theme(style="whitegrid", context="paper")

    plot_embed = embedding_metrics.copy()
    plot_embed["cap_numeric"] = _cap_numeric(plot_embed["cap_per_level4_class"])
    plot_embed["label"] = plot_embed["label"].replace(
        {"large_celltype": "large", "fined_celltype": "fine"}
    )
    public = plot_embed[plot_embed["embedding"].eq("public_scGPT_human")]
    oral = plot_embed[~plot_embed["embedding"].eq("public_scGPT_human")]

    best_l = best_leiden(leiden_metrics)
    best_l["cap_numeric"] = _cap_numeric(best_l["cap_per_level4_class"])
    best_l["label"] = best_l["label"].replace(
        {"large_celltype": "large", "fined_celltype": "fine"}
    )
    public_l = best_l[best_l["embedding"].eq("public_scGPT_human")]
    oral_l = best_l[~best_l["embedding"].eq("public_scGPT_human")]

    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.4), constrained_layout=True)
    if not training_metrics.empty:
        train = training_metrics.copy()
        train["cap_numeric"] = _cap_numeric(train["cap_per_level4_class"])
        sns.lineplot(
            data=train,
            x="cap_numeric",
            y="best_reference_macro_f1",
            marker="o",
            color="#4b6fa9",
            ax=axes[0, 0],
        )
    axes[0, 0].set_xscale("log")
    axes[0, 0].set_xlabel("Training cap per level4 class")
    axes[0, 0].set_ylabel("Reference validation macro-F1 (best epoch)")
    axes[0, 0].set_title("A. Reference validation macro-F1 (best epoch)", loc="left")

    sns.lineplot(
        data=oral,
        x="cap_numeric",
        y="silhouette_cosine",
        hue="label",
        marker="o",
        palette=["#709fba", "#d28b65"],
        ax=axes[0, 1],
    )
    for _, row in public.iterrows():
        axes[0, 1].axhline(
            row["silhouette_cosine"],
            color="#709fba" if row["label"] == "large" else "#d28b65",
            ls="--",
            lw=0.9,
            alpha=0.8,
        )
    axes[0, 1].set_xscale("log")
    axes[0, 1].set_xlabel("Training cap per level4 class")
    axes[0, 1].set_ylabel("PI cosine silhouette")
    axes[0, 1].set_title("B. PI cosine silhouette", loc="left")
    axes[0, 1].legend(title="", frameon=False)

    sns.lineplot(
        data=oral,
        x="cap_numeric",
        y="knn15_purity_cosine",
        hue="label",
        marker="o",
        palette=["#709fba", "#d28b65"],
        ax=axes[1, 0],
    )
    for _, row in public.iterrows():
        axes[1, 0].axhline(
            row["knn15_purity_cosine"],
            color="#709fba" if row["label"] == "large" else "#d28b65",
            ls="--",
            lw=0.9,
            alpha=0.8,
        )
    axes[1, 0].set_xscale("log")
    axes[1, 0].set_xlabel("Training cap per level4 class")
    axes[1, 0].set_ylabel("PI kNN15 label purity")
    axes[1, 0].set_title("C. PI kNN15 label purity", loc="left")
    axes[1, 0].legend(title="", frameon=False)

    sns.lineplot(
        data=oral_l,
        x="cap_numeric",
        y="ARI",
        hue="label",
        marker="o",
        palette=["#709fba", "#d28b65"],
        ax=axes[1, 1],
    )
    for _, row in public_l.iterrows():
        axes[1, 1].axhline(
            row["ARI"],
            color="#709fba" if row["label"] == "large" else "#d28b65",
            ls="--",
            lw=0.9,
            alpha=0.8,
        )
    axes[1, 1].set_xscale("log")
    axes[1, 1].set_xlabel("Training cap per level4 class")
    axes[1, 1].set_ylabel("PI best Leiden ARI")
    axes[1, 1].set_title("D. PI best Leiden ARI", loc="left")
    axes[1, 1].legend(title="", frameon=False)

    if (
        not training_metrics.empty
        and "cap_per_level4_class" in training_metrics
        and training_metrics["cap_per_level4_class"].astype(str).eq("all").any()
    ):
        ticks = DEFAULT_CAPS + [10000]
        labels = [str(cap) for cap in DEFAULT_CAPS] + ["all"]
        for ax in axes.flat:
            ax.set_xticks(ticks)
            ax.set_xticklabels(labels, rotation=35, ha="right")

    fig.savefig(figdir / "oral_scgpt_cap_gradient_benchmark.png")
    fig.savefig(figdir / "oral_scgpt_cap_gradient_benchmark.pdf")
    plt.close(fig)

def write_summary(
    *,
    outdir: Path,
    embedding_metrics: pd.DataFrame,
    leiden_metrics: pd.DataFrame,
    training_metrics: pd.DataFrame,
) -> None:
    best_l = best_leiden(leiden_metrics)
    lines = [
        "# Oral scGPT Cap Gradient Benchmark",
        "",
        "This experiment fixes the supervised level4 fine-tuning recipe and only varies the maximum number of cells used per level4 cell type in the joint oral reference.",
        "public scGPT serves as the horizontal dashed-line baseline.",
        "",
    ]
    if not training_metrics.empty:
        train_best = training_metrics.sort_values(
            "best_reference_macro_f1", ascending=False
        ).iloc[0]
        lines.append(
            f"- Best cap by reference validation macro-F1: {train_best['cap_per_level4_class']} "
            f"({train_best['best_reference_macro_f1']:.4f})."
        )
    for label in ["large_celltype", "fined_celltype"]:
        sub = embedding_metrics[
            (embedding_metrics["label"].eq(label))
            & ~embedding_metrics["embedding"].eq("public_scGPT_human")
        ]
        pub = embedding_metrics[
            (embedding_metrics["label"].eq(label))
            & embedding_metrics["embedding"].eq("public_scGPT_human")
        ]
        if not sub.empty and not pub.empty:
            best = sub.sort_values("silhouette_cosine", ascending=False).iloc[0]
            lines.append(
                f"- {label} silhouette: public={pub.iloc[0]['silhouette_cosine']:.4f}, "
                f"best oral cap={best['cap_per_level4_class']} "
                f"({best['silhouette_cosine']:.4f})."
            )
    for label in ["large_celltype", "fined_celltype"]:
        sub = best_l[
            (best_l["label"].eq(label))
            & ~best_l["embedding"].eq("public_scGPT_human")
        ]
        pub = best_l[
            (best_l["label"].eq(label))
            & best_l["embedding"].eq("public_scGPT_human")
        ]
        if not sub.empty and not pub.empty:
            best = sub.sort_values("ARI", ascending=False).iloc[0]
            lines.append(
                f"- {label} best Leiden ARI: public={pub.iloc[0]['ARI']:.4f}, "
                f"best oral cap={best['cap_per_level4_class']} ({best['ARI']:.4f})."
            )
    lines.extend(
        [
            "",
            "## Outputs",
            "",
            f"- Figure: `{outdir / 'figures' / 'oral_scgpt_cap_gradient_benchmark.pdf'}`",
            f"- Embedding metrics: `{outdir / 'pi_embedding_scale_metrics.tsv'}`",
            f"- Leiden metrics: `{outdir / 'pi_leiden_scale_metrics.tsv'}`",
            f"- Training metrics: `{outdir / 'reference_training_scale_metrics.tsv'}`",
        ]
    )
    (outdir / "oral_scgpt_cap_gradient_benchmark_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default="reports/oral_scgpt_cap_gradient")
    parser.add_argument("--pi-h5ad", default="PI_annotated.h5ad")
    parser.add_argument(
        "--reference-h5ad",
        default=f"{os.environ.get('HOCA_DATA', 'data')}/reference_mapping_outputs/"
        "Disease_scANVI_healthy_joint_full/joint_full_all_features_all_obs.h5ad",
    )
    parser.add_argument("--model-dir", default="models/scGPT-human")
    parser.add_argument("--caps", nargs="*", type=int, default=DEFAULT_CAPS)
    parser.add_argument(
        "--include-all",
        action="store_true",
        help=(
            "Also train the uncapped endpoint in the same Python process and for the "
            "same number of epochs as the finite caps."
        ),
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--embed-batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--random-state", type=int, default=471)
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--skip-embedding", action="store_true")
    parser.add_argument("--only-plot", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    caps: list[Cap] = list(args.caps)
    if args.include_all:
        caps.append(None)
    if not args.only_plot:
        artifacts: dict[Cap, Path] = {}
        for cap in caps:
            token = cap_token(cap)
            if args.skip_training:
                artifacts[cap] = (
                    outdir
                    / "artifacts"
                    / f"joint_c4cap{token}_supervised_l4_public_e{args.epochs}"
                )
            else:
                artifacts[cap] = train_artifact(
                    cap=cap,
                    outdir=outdir,
                    reference_h5ad=args.reference_h5ad,
                    model_dir=args.model_dir,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    eval_batch_size=args.eval_batch_size,
                    lr=args.lr,
                    random_state=args.random_state,
                    dry_run=args.dry_run,
                )
            if not args.skip_embedding:
                embed_pi(
                    cap=cap,
                    artifact=artifacts[cap],
                    outdir=outdir,
                    pi_h5ad=args.pi_h5ad,
                    batch_size=args.embed_batch_size,
                    epochs=args.epochs,
                    dry_run=args.dry_run,
                )
    if args.dry_run:
        return
    embedding_metrics, leiden_metrics, training_metrics = collect_metrics(
        outdir=outdir, caps=caps, seed=args.random_state, epochs=args.epochs
    )
    plot_metrics(
        outdir=outdir,
        embedding_metrics=embedding_metrics,
        leiden_metrics=leiden_metrics,
        training_metrics=training_metrics,
    )
    write_summary(
        outdir=outdir,
        embedding_metrics=embedding_metrics,
        leiden_metrics=leiden_metrics,
        training_metrics=training_metrics,
    )
    print(outdir)
    print(outdir / "figures" / "oral_scgpt_cap_gradient_benchmark.pdf")

if __name__ == "__main__":
    main()
