#!/usr/bin/env python
import argparse
import json
import os
import traceback
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

ALL_METHODS = ["scvi", "scanvi", "scvi_layer2", "harmony", "bbknn", "combat", "scanorama", "pca", "liger", "scalex"]

def parse_args():
    p = argparse.ArgumentParser(description="Run single-cell integration methods and save embeddings.")
    p.add_argument("-i", "--input-h5ad", required=True)
    p.add_argument("-o", "--output-dir", required=True)
    p.add_argument("-m", "--methods", default=",".join(ALL_METHODS))
    p.add_argument("-b", "--batch-key", default="sample_batch")
    p.add_argument("-l", "--label-key", default="celltype_level3")
    p.add_argument("--counts-layer", default="counts")
    p.add_argument("--n-pcs", type=int, default=50)
    p.add_argument("--n-latent", type=int, default=20)
    p.add_argument("--harmony-theta", type=float, default=2.0)
    p.add_argument("--harmony-max-iter-harmony", type=int, default=20)
    p.add_argument("--harmony-verbose", action="store_true")
    p.add_argument("--bbknn-embedding-dims", type=int, default=20)
    p.add_argument("--bbknn-neighbors-within-batch", type=int, default=3)
    p.add_argument("--bbknn-trim", type=int, default=20)
    p.add_argument("--scanorama-dimred", type=int, default=50)
    p.add_argument("--scanorama-approx", action="store_true")
    p.add_argument("--scanorama-knn", type=int, default=20)
    p.add_argument("--scanorama-sigma", type=float, default=15.0)
    p.add_argument("--scanorama-alpha", type=float, default=0.1)
    p.add_argument("--scanorama-verbose", type=int, default=0)
    p.add_argument("--scvi-max-epochs", type=int, default=120)
    p.add_argument("--scvi-n-latent", type=int, default=30)
    p.add_argument("--scvi-n-hidden", type=int, default=256)
    p.add_argument("--scvi-n-layers", type=int, default=2)
    p.add_argument("--scvi-dropout-rate", type=float, default=0.1)
    p.add_argument("--scvi-gene-likelihood", default="nb")
    p.add_argument("--scvi-dispersion", default="gene")
    p.add_argument("--scvi-train-size", type=float, default=0.9)
    p.add_argument("--scvi-batch-size", type=int, default=2048)
    p.add_argument("--scvi-accelerator", default="auto")
    p.add_argument("--scvi-devices", default="auto")
    p.add_argument("--scvi-progress-bar", action="store_true")
    p.add_argument("--scanvi-label-key", default=None)
    p.add_argument("--scanvi-unlabeled-category", default="Unknown")
    p.add_argument("--scanvi-pretrain-max-epochs", type=int, default=80)
    p.add_argument("--scanvi-max-epochs", type=int, default=60)
    p.add_argument("--scanvi-n-latent", type=int, default=30)
    p.add_argument("--scanvi-n-hidden", type=int, default=256)
    p.add_argument("--scanvi-n-layers", type=int, default=2)
    p.add_argument("--scanvi-dropout-rate", type=float, default=0.1)
    p.add_argument("--scanvi-gene-likelihood", default="nb")
    p.add_argument("--scanvi-dispersion", default="gene")
    p.add_argument("--scanvi-train-size", type=float, default=0.9)
    p.add_argument("--scanvi-batch-size", type=int, default=2048)
    p.add_argument("--scanvi-accelerator", default="auto")
    p.add_argument("--scanvi-devices", default="auto")
    p.add_argument("--scanvi-progress-bar", action="store_true")
    p.add_argument("--scvi-layer2-max-epochs", type=int, default=180)
    p.add_argument("--scvi-layer2-n-latent", type=int, default=50)
    p.add_argument("--scvi-layer2-n-hidden", type=int, default=512)
    p.add_argument("--scvi-layer2-n-layers", type=int, default=2)
    p.add_argument("--scvi-layer2-dropout-rate", type=float, default=0.05)
    p.add_argument("--scvi-layer2-gene-likelihood", default="nb")
    p.add_argument("--scvi-layer2-dispersion", default="gene-batch")
    p.add_argument("--scvi-layer2-train-size", type=float, default=0.9)
    p.add_argument("--scvi-layer2-batch-size", type=int, default=2048)
    p.add_argument("--scvi-layer2-accelerator", default="gpu")
    p.add_argument("--scvi-layer2-devices", default="1")
    p.add_argument("--scalex-processed", action="store_true")
    p.add_argument("--scalex-use-layer", default="X")
    p.add_argument("--scalex-min-features", type=int, default=0)
    p.add_argument("--scalex-min-cells", type=int, default=0)
    p.add_argument("--scalex-keep-mt", action="store_true")
    p.add_argument("--scalex-batch-size", type=int, default=2048)
    p.add_argument("--scalex-lr", type=float, default=5e-5)
    p.add_argument("--scalex-max-iteration", type=int, default=3000)
    p.add_argument("--scalex-ignore-umap", action="store_true")
    p.add_argument("--scalex-verbose", action="store_true")
    p.add_argument("--scalex-num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--save-method-h5ad", action="store_true")
    return p.parse_args()

def ensure_dirs(outdir):
    outdir = Path(outdir)
    paths = {
        "root": outdir,
        "emb": outdir / "embeddings",
        "h5ad": outdir / "method_h5ad",
        "logs": outdir / "logs",
        "models": outdir / "models",
        "history": outdir / "training_history",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths

def dense_or_sparse_max(X):
    data = X.data if sparse.issparse(X) else np.asarray(X).ravel()
    return float(np.nanmax(data)) if data.size else float("nan")

def is_integer_like(X, max_check=200000):
    data = X.data if sparse.issparse(X) else np.asarray(X).ravel()
    data = data[: min(data.size, max_check)]
    return bool(data.size and np.allclose(data, np.round(data)))

def validate_adata(adata, batch_key, label_key, counts_layer):
    missing = [k for k in [batch_key, label_key] if k not in adata.obs]
    if missing:
        raise KeyError(f"Missing obs columns: {missing}")
    if counts_layer not in adata.layers:
        raise KeyError(f"Missing counts layer: {counts_layer}")

    adata.obs[batch_key] = adata.obs[batch_key].astype(str).astype("category")
    adata.obs[label_key] = adata.obs[label_key].astype(str).astype("category")
    manifest = {
        "shape": list(adata.shape),
        "batch_key": batch_key,
        "label_key": label_key,
        "n_batches": int(adata.obs[batch_key].nunique()),
        "n_labels": int(adata.obs[label_key].nunique()),
        "X_max": dense_or_sparse_max(adata.X),
        "X_integer_like": is_integer_like(adata.X),
        f"{counts_layer}_max": dense_or_sparse_max(adata.layers[counts_layer]),
        f"{counts_layer}_integer_like": is_integer_like(adata.layers[counts_layer]),
        "raw_present": adata.raw is not None,
    }
    return manifest

def make_count_adata(adata, counts_layer):
    out = adata.copy()
    out.X = out.layers[counts_layer].copy()
    return out

def make_log_adata(adata):
    out = adata.copy()
    if is_integer_like(out.X) or dense_or_sparse_max(out.X) > 100:
        sc.pp.normalize_total(out, target_sum=1e4)
        sc.pp.log1p(out)
    return out

def compute_pca(adata, n_pcs, seed):
    x = adata.copy()
    sanitize_X(x)
    sc.pp.scale(x, max_value=10)
    sanitize_X(x)
    n_comps = min(n_pcs, x.n_obs - 1, x.n_vars - 1)
    sc.tl.pca(x, n_comps=n_comps, random_state=seed, svd_solver="randomized")
    return np.asarray(x.obsm["X_pca"], dtype=np.float32)

def sanitize_X(adata):
    if sparse.issparse(adata.X):
        adata.X.data = np.nan_to_num(adata.X.data, nan=0.0, posinf=0.0, neginf=0.0)
    else:
        adata.X = np.nan_to_num(np.asarray(adata.X), nan=0.0, posinf=0.0, neginf=0.0)

def save_embedding(embedding, paths, method):
    embedding = np.asarray(embedding, dtype=np.float32)
    np.save(paths["emb"] / f"{method}.npy", embedding)

def save_status(paths, records):
    df = pd.DataFrame(records)
    for record in records:
        pd.DataFrame([record]).to_csv(paths["logs"] / f"integration_status_{record['method']}.csv", index=False)

    combined_path = paths["root"] / "integration_status.csv"
    if combined_path.exists():
        old = pd.read_csv(combined_path)
        df = pd.concat([old, df], ignore_index=True)
        df = df.drop_duplicates(subset=["method"], keep="last")
    df.sort_values("method").to_csv(combined_path, index=False)

def history_to_dataframe(history):
    if history is None:
        return pd.DataFrame()
    if isinstance(history, pd.DataFrame):
        return history.copy()
    if not isinstance(history, dict):
        return pd.DataFrame()

    frames = []
    scalars = {}
    for name, values in history.items():
        if isinstance(values, pd.DataFrame):
            frame = values.copy()
            if frame.shape[1] == 1:
                frame = frame.rename(columns={frame.columns[0]: name})
            else:
                frame = frame.add_prefix(f"{name}.")
            frames.append(frame)
        elif isinstance(values, pd.Series):
            frames.append(values.rename(name).to_frame())
        elif np.isscalar(values):
            scalars[name] = values
        else:
            try:
                frames.append(pd.Series(values, name=name).to_frame())
            except Exception:
                scalars[name] = repr(values)

    if frames:
        df = pd.concat(frames, axis=1)
    else:
        df = pd.DataFrame()
    for name, value in scalars.items():
        df[name] = value
    return df

def save_training_history(model, paths, method, stage=None):
    history_dir = paths["history"]
    label = method if stage is None else f"{method}_{stage}"
    try:
        df = history_to_dataframe(getattr(model, "history", None))
        if df.empty:
            (paths["logs"] / f"{label}_training_history.warning.txt").write_text(
                "No model.history entries were available for plotting.\n"
            )
            return

        df.index.name = "epoch"
        csv_path = history_dir / f"{label}_history.csv"
        df.to_csv(csv_path)

        numeric = df.apply(pd.to_numeric, errors="coerce")
        numeric = numeric.dropna(axis=1, how="all")
        if numeric.empty:
            (paths["logs"] / f"{label}_training_history.warning.txt").write_text(
                f"Training history was saved to {csv_path}, but no numeric columns were available for plotting.\n"
            )
            return

        preferred = [
            col
            for col in numeric.columns
            if any(key in str(col).lower() for key in ["loss", "elbo", "reconstruction", "kl"])
        ]
        plot_cols = preferred or list(numeric.columns)

        import matplotlib.pyplot as plt

        fig_w = max(5.0, min(12.0, 1.0 + 0.55 * len(plot_cols)))
        fig, ax = plt.subplots(figsize=(fig_w, 3.4))
        for col in plot_cols:
            ax.plot(numeric.index, numeric[col], linewidth=1.2, label=str(col))
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Value")
        ax.set_title(f"{label} training history")
        ax.grid(True, linewidth=0.4, alpha=0.35)
        ax.legend(frameon=False, fontsize=6)
        fig.tight_layout()
        fig.savefig(history_dir / f"{label}_training_history.png", dpi=300)
        fig.savefig(history_dir / f"{label}_training_history.pdf")
        plt.close(fig)
    except Exception:
        (paths["logs"] / f"{label}_training_history.warning.txt").write_text(traceback.format_exc())

def restore_original_order(source_obs_names, grouped_obs_names, grouped_embedding):
    grouped_embedding = np.asarray(grouped_embedding, dtype=np.float32)
    pos = pd.Series(np.arange(len(source_obs_names)), index=pd.Index(source_obs_names))
    order = pos.loc[pd.Index(grouped_obs_names)].to_numpy()
    out = np.zeros((len(source_obs_names), grouped_embedding.shape[1]), dtype=np.float32)
    out[order] = grouped_embedding
    return out

def keep_if_none(current, maybe_new):
    return current if maybe_new is None else maybe_new

def run_pca(adata_log, args):
    return compute_pca(adata_log, args.n_pcs, args.seed)

def run_harmony(adata_log, args):
    import harmonypy as hm

    x = adata_log.copy()
    x.obsm["X_pca"] = compute_pca(x, args.n_pcs, args.seed)
    harmony = hm.run_harmony(
        x.obsm["X_pca"],
        x.obs,
        vars_use=[args.batch_key],
        theta=args.harmony_theta,
        max_iter_harmony=args.harmony_max_iter_harmony,
        verbose=args.harmony_verbose,
        random_state=args.seed,
    )
    emb = np.asarray(harmony.Z_corr, dtype=np.float32)
    if emb.shape[0] != x.n_obs and emb.shape[1] == x.n_obs:
        emb = emb.T
    if emb.shape[0] != x.n_obs:
        raise ValueError(f"Harmony returned shape {emb.shape}, expected first dimension {x.n_obs}")
    return emb

def run_bbknn(adata_log, args):
    import bbknn

    x = adata_log.copy()
    x.obsm["X_pca"] = compute_pca(x, args.n_pcs, args.seed)
    min_batch_size = int(x.obs[args.batch_key].value_counts().min())
    neighbors_within_batch = max(1, min(args.bbknn_neighbors_within_batch, min_batch_size - 1))
    bbknn.bbknn(
        x,
        batch_key=args.batch_key,
        use_rep="X_pca",
        neighbors_within_batch=neighbors_within_batch,
        trim=args.bbknn_trim,
    )
    graph = x.obsp["connectivities"].maximum(x.obsp["connectivities"].T).astype(np.float32)
    n_components = min(args.bbknn_embedding_dims, x.n_obs - 1, graph.shape[1] - 1)
    # SpectralEmbedding on hundreds of thousands of cells triggers a sparse LU
    # factorization and can exhaust memory. Randomized sparse SVD gives a compact
    # graph embedding from the BBKNN-corrected connectivities without densifying.
    emb = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=args.seed,
    ).fit_transform(graph)
    return np.asarray(emb, dtype=np.float32)

def run_combat(adata_log, args):
    x = adata_log.copy()
    sc.pp.combat(x, key=args.batch_key)
    sanitize_X(x)
    return compute_pca(x, args.n_pcs, args.seed)

def run_scanorama(adata_log, args):
    import scanorama

    batches = list(adata_log.obs[args.batch_key].cat.categories)
    parts = [adata_log[adata_log.obs[args.batch_key] == b].copy() for b in batches]
    scanorama.integrate_scanpy(
        parts,
        dimred=args.scanorama_dimred,
        approx=args.scanorama_approx,
        knn=args.scanorama_knn,
        sigma=args.scanorama_sigma,
        alpha=args.scanorama_alpha,
        verbose=args.scanorama_verbose,
    )
    dim = parts[0].obsm["X_scanorama"].shape[1]
    emb = np.zeros((adata_log.n_obs, dim), dtype=np.float32)
    for b, part in zip(batches, parts):
        emb[adata_log.obs[args.batch_key].to_numpy() == b] = part.obsm["X_scanorama"]
    return emb

def run_scvi(adata_count, args, paths):
    import scvi
    import torch

    x = adata_count.copy()
    torch.set_float32_matmul_precision("high")
    scvi.settings.seed = args.seed
    scvi.model.SCVI.setup_anndata(x, layer=args.counts_layer, batch_key=args.batch_key)
    model = scvi.model.SCVI(
        x,
        n_latent=args.scvi_n_latent,
        n_hidden=args.scvi_n_hidden,
        n_layers=args.scvi_n_layers,
        dropout_rate=args.scvi_dropout_rate,
        gene_likelihood=args.scvi_gene_likelihood,
        dispersion=args.scvi_dispersion,
    )
    model.train(
        max_epochs=args.scvi_max_epochs,
        train_size=args.scvi_train_size,
        batch_size=args.scvi_batch_size,
        early_stopping=True,
        accelerator=args.scvi_accelerator,
        devices=args.scvi_devices,
        enable_progress_bar=args.scvi_progress_bar,
    )
    save_training_history(model, paths, "scvi")
    model.save(paths["models"] / "scvi_model", overwrite=True)
    return model.get_latent_representation()

def run_scanvi(adata_count, args, paths):
    import scvi
    import torch

    x = adata_count.copy()
    label_key = args.scanvi_label_key or args.label_key
    if label_key not in x.obs:
        raise KeyError(f"{label_key} not found in adata.obs")
    x.obs[label_key] = x.obs[label_key].astype(str).astype("category")
    if args.scanvi_unlabeled_category not in x.obs[label_key].cat.categories:
        x.obs[label_key] = x.obs[label_key].cat.add_categories([args.scanvi_unlabeled_category])
    torch.set_float32_matmul_precision("high")
    scvi.settings.seed = args.seed
    scvi.model.SCVI.setup_anndata(x, layer=args.counts_layer, batch_key=args.batch_key)
    vae = scvi.model.SCVI(
        x,
        n_latent=args.scanvi_n_latent,
        n_hidden=args.scanvi_n_hidden,
        n_layers=args.scanvi_n_layers,
        dropout_rate=args.scanvi_dropout_rate,
        gene_likelihood=args.scanvi_gene_likelihood,
        dispersion=args.scanvi_dispersion,
    )
    vae.train(
        max_epochs=args.scanvi_pretrain_max_epochs,
        train_size=args.scanvi_train_size,
        batch_size=args.scanvi_batch_size,
        early_stopping=True,
        accelerator=args.scanvi_accelerator,
        devices=args.scanvi_devices,
        enable_progress_bar=args.scanvi_progress_bar,
    )
    save_training_history(vae, paths, "scanvi", stage="pretrain_scvi")
    model = scvi.model.SCANVI.from_scvi_model(
        vae,
        labels_key=label_key,
        unlabeled_category=args.scanvi_unlabeled_category,
    )
    model.train(
        max_epochs=args.scanvi_max_epochs,
        train_size=args.scanvi_train_size,
        batch_size=args.scanvi_batch_size,
        early_stopping=True,
        accelerator=args.scanvi_accelerator,
        devices=args.scanvi_devices,
        enable_progress_bar=args.scanvi_progress_bar,
    )
    save_training_history(model, paths, "scanvi", stage="fine_tune")
    model.save(paths["models"] / "scanvi_model", overwrite=True)
    return model.get_latent_representation()

def run_scvi_layer2(adata_count, args, paths):
    import scvi
    import torch

    x = adata_count.copy()
    torch.set_float32_matmul_precision("high")
    scvi.settings.seed = args.seed
    scvi.model.SCVI.setup_anndata(x, layer=args.counts_layer, batch_key=args.batch_key)
    model = scvi.model.SCVI(
        x,
        n_latent=args.scvi_layer2_n_latent,
        n_hidden=args.scvi_layer2_n_hidden,
        n_layers=args.scvi_layer2_n_layers,
        dropout_rate=args.scvi_layer2_dropout_rate,
        gene_likelihood=args.scvi_layer2_gene_likelihood,
        dispersion=args.scvi_layer2_dispersion,
    )
    model.train(
        max_epochs=args.scvi_layer2_max_epochs,
        train_size=args.scvi_layer2_train_size,
        batch_size=args.scvi_layer2_batch_size,
        early_stopping=True,
        accelerator=args.scvi_layer2_accelerator,
        devices=args.scvi_layer2_devices,
        enable_progress_bar=False,
    )
    save_training_history(model, paths, "scvi_layer2")
    model.save(paths["models"] / "scvi_layer2_model", overwrite=True)
    return model.get_latent_representation()

def run_liger(adata_count, args):
    import pyliger

    batches = list(adata_count.obs[args.batch_key].cat.categories)
    parts = []
    for b in batches:
        part = adata_count[adata_count.obs[args.batch_key] == b].copy()
        part.X = part.layers[args.counts_layer].copy()
        part.obs_names = part.obs_names.astype(str)
        part.var_names = part.var_names.astype(str)
        part.obs.index.name = "cell"
        part.var.index.name = "gene"
        part.uns["sample_name"] = str(b)
        parts.append(part)

    liger = pyliger.create_liger(parts, remove_missing=True)
    liger = keep_if_none(liger, pyliger.normalize(liger))
    liger = keep_if_none(liger, pyliger.select_genes(liger, var_thresh=0))
    liger = keep_if_none(liger, pyliger.scale_not_center(liger))
    liger = keep_if_none(liger, pyliger.optimize_ALS(liger, k=args.n_latent, rand_seed=args.seed))
    liger = keep_if_none(liger, pyliger.quantile_norm(liger, rand_seed=args.seed))
    grouped_obs = np.concatenate([np.asarray(part.obs_names) for part in liger.adata_list])
    grouped_embedding = np.vstack([part.obsm["H_norm"] for part in liger.adata_list])
    return restore_original_order(adata_count.obs_names, grouped_obs, grouped_embedding)

def run_scalex(adata_count, args, paths):
    import scalex

    x = adata_count.copy()
    batches = list(x.obs[args.batch_key].cat.categories)
    parts = []
    for b in batches:
        part = x[x.obs[args.batch_key] == b].copy()
        if not args.scalex_processed and args.scalex_use_layer == "X":
            part.X = part.layers[args.counts_layer].copy()
        parts.append(part)

    out = scalex.SCALEX(
        parts,
        batch_categories=[str(b) for b in batches],
        processed=args.scalex_processed,
        batch_key=args.batch_key,
        use_layer=args.scalex_use_layer,
        min_features=args.scalex_min_features,
        min_cells=args.scalex_min_cells,
        keep_mt=args.scalex_keep_mt,
        batch_size=args.scalex_batch_size,
        lr=args.scalex_lr,
        n_top_features=None,
        max_iteration=args.scalex_max_iteration,
        outdir=str(paths["models"] / "scalex"),
        ignore_umap=args.scalex_ignore_umap,
        verbose=args.scalex_verbose,
        show=args.scalex_verbose,
        num_workers=args.scalex_num_workers,
    )
    for key in ["latent", "X_latent", "X_scalex", "X_SCALEX"]:
        if key in out.obsm:
            return restore_original_order(adata_count.obs_names, out.obs_names, out.obsm[key])
    raise KeyError(f"Cannot find SCALEX latent embedding in obsm keys: {list(out.obsm.keys())}")

RUNNERS = {
    "pca": lambda a_log, a_count, args, paths: run_pca(a_log, args),
    "harmony": lambda a_log, a_count, args, paths: run_harmony(a_log, args),
    "bbknn": lambda a_log, a_count, args, paths: run_bbknn(a_log, args),
    "combat": lambda a_log, a_count, args, paths: run_combat(a_log, args),
    "scanorama": lambda a_log, a_count, args, paths: run_scanorama(a_log, args),
    "scvi": lambda a_log, a_count, args, paths: run_scvi(a_count, args, paths),
    "scanvi": lambda a_log, a_count, args, paths: run_scanvi(a_count, args, paths),
    "scvi_layer2": lambda a_log, a_count, args, paths: run_scvi_layer2(a_count, args, paths),
    "liger": lambda a_log, a_count, args, paths: run_liger(a_count, args),
    "scalex": lambda a_log, a_count, args, paths: run_scalex(
        a_log if args.scalex_processed else a_count,
        args,
        paths,
    ),
}

def main():
    args = parse_args()
    paths = ensure_dirs(args.output_dir)
    methods = [m.strip().lower() for m in args.methods.split(",") if m.strip()]
    unknown = sorted(set(methods) - set(ALL_METHODS))
    if unknown:
        raise ValueError(f"Unknown methods: {unknown}")

    adata = sc.read_h5ad(args.input_h5ad)
    manifest = validate_adata(adata, args.batch_key, args.label_key, args.counts_layer)
    (paths["root"] / "input_data_manifest.json").write_text(json.dumps(manifest, indent=2))

    adata_log = make_log_adata(adata)
    adata_count = make_count_adata(adata, args.counts_layer)

    for method in methods:
        record = {"method": method, "status": "started"}
        try:
            emb = RUNNERS[method](adata_log, adata_count, args, paths)
            save_embedding(emb, paths, method)
            record.update({"status": "ok", "embedding_shape": list(np.asarray(emb).shape)})
            if args.save_method_h5ad:
                tmp = adata.copy()
                tmp.obsm[f"X_{method}"] = np.asarray(emb, dtype=np.float32)
                tmp.write_h5ad(paths["h5ad"] / f"{method}.h5ad", compression="gzip")
        except Exception as exc:
            record.update({"status": "failed", "error": repr(exc)})
            (paths["logs"] / f"{method}.traceback.txt").write_text(traceback.format_exc())
        save_status(paths, [record])

if __name__ == "__main__":
    main()
