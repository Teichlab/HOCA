#!/usr/bin/env python
import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np
import scanpy as sc
from scib_metrics.benchmark import BatchCorrection, Benchmarker

def parse_args():
    p = argparse.ArgumentParser(description="Run scib-metrics batch-correction metrics on saved embeddings.")
    p.add_argument("-i", "--input-h5ad", required=True)
    p.add_argument("-o", "--output-dir", required=True)
    p.add_argument("-b", "--batch-key", default="sample_batch")
    p.add_argument("-l", "--label-key", default="celltype_level3")
    p.add_argument("--embedding-dir", default=None)
    p.add_argument("--pre-integrated", default="pca")
    p.add_argument("--use-faiss", action="store_true")
    p.add_argument("--n-jobs", type=int, default=-1)
    return p.parse_args()

def faiss_brute_force_nn(X, k):
    import faiss
    from scib_metrics.nearest_neighbors import NeighborsResults

    X = np.ascontiguousarray(X, dtype=np.float32)
    try:
        res = faiss.StandardGpuResources()
        index = faiss.IndexFlatL2(X.shape[1])
        index = faiss.index_cpu_to_gpu(res, 0, index)
    except (AttributeError, RuntimeError):
        index = faiss.IndexFlatL2(X.shape[1])
    index.add(X)
    distances, indices = index.search(X, k)
    return NeighborsResults(indices=indices, distances=np.sqrt(distances))

def load_embeddings(adata, emb_dir):
    emb_paths = sorted(Path(emb_dir).glob("*.npy"))
    if not emb_paths:
        raise FileNotFoundError(f"No .npy embeddings found in {emb_dir}")
    keys = []
    for path in emb_paths:
        key = path.stem
        emb = np.load(path)
        if emb.shape[0] != adata.n_obs:
            raise ValueError(f"{path} has {emb.shape[0]} rows, expected {adata.n_obs}")
        adata.obsm[key] = emb.astype(np.float32, copy=False)
        keys.append(key)
    return keys

def main():
    args = parse_args()
    outdir = Path(args.output_dir)
    emb_dir = Path(args.embedding_dir) if args.embedding_dir else outdir / "embeddings"
    metric_dir = outdir / "batch_correction_metrics"
    metric_dir.mkdir(parents=True, exist_ok=True)

    adata = sc.read_h5ad(args.input_h5ad)
    for key in [args.batch_key, args.label_key]:
        if key not in adata.obs:
            raise KeyError(f"{key} not found in adata.obs")
        adata.obs[key] = adata.obs[key].astype(str).astype("category")

    emb_keys = load_embeddings(adata, emb_dir)
    if args.pre_integrated not in emb_keys:
        raise KeyError(f"pre_integrated={args.pre_integrated} not found among embeddings: {emb_keys}")

    bm = Benchmarker(
        adata,
        batch_key=args.batch_key,
        label_key=args.label_key,
        embedding_obsm_keys=emb_keys,
        pre_integrated_embedding_obsm_key=args.pre_integrated,
        bio_conservation_metrics=None,
        batch_correction_metrics=BatchCorrection(),
        n_jobs=args.n_jobs,
    )
    if args.use_faiss:
        bm.prepare(neighbor_computer=faiss_brute_force_nn)
    else:
        bm.prepare()
    bm.benchmark()

    raw = bm.get_results(min_max_scale=False)
    scaled = bm.get_results(min_max_scale=True)
    raw.to_csv(metric_dir / "scib_batch_correction_metrics.csv")
    scaled.to_csv(metric_dir / "scib_batch_correction_metrics_minmax.csv")
    raw.drop(index="Metric Type", errors="ignore").T.to_csv(metric_dir / "scib_batch_correction_metrics_transposed.csv")
    bm.plot_results_table(min_max_scale=False, save_dir=str(metric_dir))

if __name__ == "__main__":
    main()
