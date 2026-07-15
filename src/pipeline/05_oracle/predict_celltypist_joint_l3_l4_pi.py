#!/usr/bin/env python

"""Apply joint-atlas CellTypist level3/level4 models to the PI h5ad."""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import anndata as ad
import celltypist
import numpy as np
import pandas as pd
import scanpy as sc
from celltypist.models import Model
from scipy import sparse

from oracle.h5ad_io import h5ad_shape, read_csr_rows, read_index, read_obs_columns, read_var_names

DEFAULT_H5AD = f"{HOCA_DATA}/scGPT/PI_annotated.h5ad"
DEFAULT_MODEL_DIR = f"{HOCA_DATA}/scGPT/artifacts/celltypist/joint_atlas_l3_l4_gpu/models"
DEFAULT_OUTDIR = f"{HOCA_DATA}/scGPT/reports/celltypist_joint_atlas_pi"

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5ad", default=DEFAULT_H5AD)
    parser.add_argument("--matrix-path", default="layers/counts")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--outdir", default=DEFAULT_OUTDIR)
    parser.add_argument("--target-sum", type=float, default=1e4)
    return parser.parse_args()

def setup_logging(outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(outdir / "predict_celltypist_joint_l3_l4_pi.log"),
        ],
    )

def source_to_target(query_genes: list[str], target_genes: list[str]) -> np.ndarray:
    target_pos = {gene: i for i, gene in enumerate(target_genes)}
    mapping = np.full(len(query_genes), -1, dtype=np.int64)
    for i, gene in enumerate(query_genes):
        pos = target_pos.get(gene)
        if pos is not None:
            mapping[i] = pos
    return mapping

def normalize(adata: ad.AnnData, target_sum: float) -> None:
    sc.pp.normalize_total(adata, target_sum=target_sum)
    sc.pp.log1p(adata)
    if sparse.issparse(adata.X):
        adata.X = adata.X.astype(np.float32)
    else:
        adata.X = np.asarray(adata.X, dtype=np.float32)

def extract_prediction(result: Any, prefix: str, index: pd.Index) -> pd.DataFrame:
    labels = result.predicted_labels
    if isinstance(labels, pd.DataFrame):
        labels = labels.copy()
        labels.index = index
        if "predicted_labels" in labels:
            pred = labels["predicted_labels"].astype(str)
        else:
            pred = labels.iloc[:, 0].astype(str)
    else:
        pred = pd.Series(labels, index=index).astype(str)
    return pd.DataFrame({f"{prefix}_pred": pred}, index=index)

def annotate_one(
    h5ad_path: Path,
    matrix_path: str,
    obs: pd.DataFrame,
    query_genes: list[str],
    model_path: Path,
    prefix: str,
    target_sum: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    model = Model.load(str(model_path))
    features = list(model.features)
    mapping = source_to_target(query_genes, features)
    matched = int((mapping >= 0).sum())
    logging.info("%s matched %s/%s model genes", prefix, matched, len(features))
    rows = np.arange(obs.shape[0], dtype=np.int64)
    x = read_csr_rows(
        h5ad_path,
        matrix_path,
        rows,
        source_to_target=mapping,
        n_target_cols=len(features),
        dtype=np.float32,
    )
    adata = ad.AnnData(X=x, obs=obs.copy(), var=pd.DataFrame(index=pd.Index(features, name="gene")))
    normalize(adata, target_sum)
    result = celltypist.annotate(adata, model=model, majority_voting=False)
    pred = extract_prediction(result, prefix, obs.index)
    meta = {
        "prefix": prefix,
        "model_path": str(model_path.resolve()),
        "model_features": int(len(features)),
        "matched_model_features": matched,
        "missing_model_features": int(len(features) - matched),
    }
    return pred, meta

def write_crosstabs(pred: pd.DataFrame, outdir: Path) -> None:
    for pred_col in ["celltypist_joint_level3_pred", "celltypist_joint_level4_pred"]:
        counts = pred[pred_col].astype(str).value_counts().rename_axis(pred_col).reset_index(name="n_cells")
        counts["fraction"] = counts["n_cells"] / len(pred)
        counts.to_csv(outdir / f"{pred_col}_counts.tsv", sep="\t", index=False)
        for ref_col in ["condition", "large_celltype", "fined_celltype", "sample_id"]:
            if ref_col in pred:
                pd.crosstab(pred[ref_col].astype(str), pred[pred_col].astype(str)).to_csv(
                    outdir / f"{pred_col}_by_{ref_col}.tsv",
                    sep="\t",
                )

def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    setup_logging(outdir)
    h5ad_path = Path(args.h5ad)
    model_dir = Path(args.model_dir)
    model_l3 = model_dir / "joint_atlas_celltype_level3_celltypist.pkl"
    model_l4 = model_dir / "joint_atlas_celltype_level4_celltypist.pkl"
    if not model_l3.exists() or not model_l4.exists():
        raise FileNotFoundError(f"Missing one or both models in {model_dir}")

    n_cells, _ = h5ad_shape(h5ad_path)
    obs_names = read_index(h5ad_path).astype(str)
    obs = read_obs_columns(h5ad_path, ["sample_id", "condition", "large_celltype", "fined_celltype"])
    obs.index = pd.Index(obs_names, name="obs_name")
    query_genes = read_var_names(h5ad_path)
    logging.info("Predicting %s PI cells", n_cells)

    l3, meta_l3 = annotate_one(h5ad_path, args.matrix_path, obs, query_genes, model_l3, "celltypist_joint_level3", args.target_sum)
    l4, meta_l4 = annotate_one(h5ad_path, args.matrix_path, obs, query_genes, model_l4, "celltypist_joint_level4", args.target_sum)
    pred = pd.concat([obs, l3, l4], axis=1)
    pred.insert(0, "obs_name", pred.index.astype(str))
    pred.to_csv(outdir / "PI_celltypist_joint_level3_level4_predictions.csv", index=False)
    write_crosstabs(pred, outdir)
    config = {
        "h5ad": str(h5ad_path.resolve()),
        "matrix_path": args.matrix_path,
        "n_cells": int(n_cells),
        "target_sum": float(args.target_sum),
        "models": [meta_l3, meta_l4],
        "output": str((outdir / "PI_celltypist_joint_level3_level4_predictions.csv").resolve()),
    }
    (outdir / "prediction_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    logging.info("Wrote %s", outdir / "PI_celltypist_joint_level3_level4_predictions.csv")

if __name__ == "__main__":
    main()
