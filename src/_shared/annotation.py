#!/usr/bin/env python
"""The per-lineage annotation run: scVI on the lineage, recursive Leiden, then labels.

Every lineage goes through the same steps. The lineage configs supply the object,
the scVI and UMAP settings, the recursive Leiden chain and the cluster-to-label map.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import scanpy as sc
import scvi

scvi.settings.seed = 0

MIN_CELLS_PER_BATCH = 50
N_TOP_GENES = 7500
HVG_SPAN = 0.95
N_LATENT = 50

ARCHES_PARAMS = {
    "use_layer_norm": "both",
    "use_batch_norm": "both",
    "encode_covariates": True,
    "dropout_rate": 0.1,
    "n_layers": 1,
}


def _resource(name: str) -> str:
    return os.path.join(os.environ.get("HOCA_PKG", "."), "resources", name)


def annotate_qc_genes(adata) -> None:
    """Flag mitochondrial and ribosomal genes and score QC off the counts layer."""
    adata.layers["counts"] = adata.X.copy()

    gene_names = pd.Index(adata.var_names.astype(str))
    ribo_genes = pd.read_table(_resource("KEGG_RIBOSOME.txt"), header=None)
    ribo_list = pd.Index(pd.Series(ribo_genes[0]).astype(str))

    adata.var["mt"] = np.asarray(gene_names.str.upper().str.startswith("MT-"), dtype=bool)
    adata.var["ribo"] = np.asarray(gene_names.isin(ribo_list), dtype=bool)

    sc.pp.calculate_qc_metrics(
        adata,
        qc_vars=["mt", "ribo"],
        percent_top=None,
        log1p=False,
        inplace=True,
        layer="counts",
    )


def select_hvgs(adata) -> None:
    """Rank HVGs on the batches with enough cells, then carry the flags back."""
    vc = adata.obs["sample_batch"].value_counts()
    keep_batches = vc[vc >= MIN_CELLS_PER_BATCH].index

    adata_hvg = adata[adata.obs["sample_batch"].isin(keep_batches)].copy()
    adata_hvg.obs["sample_batch"] = adata_hvg.obs["sample_batch"].astype("category")

    sc.pp.highly_variable_genes(
        adata_hvg,
        flavor="seurat_v3",
        batch_key="sample_batch",
        layer="counts",
        n_top_genes=N_TOP_GENES,
        span=HVG_SPAN,
        subset=False,
    )

    adata.var["highly_variable"] = (
        adata_hvg.var["highly_variable"].reindex(adata.var_names).fillna(False).to_numpy()
    )
    for col in ["highly_variable_rank", "means", "variances", "variances_norm"]:
        if col in adata_hvg.var.columns:
            adata.var[col] = adata_hvg.var[col].reindex(adata.var_names).to_numpy()


def score_cell_cycle(adata) -> None:
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    cell_cycle_genes = [x.strip() for x in open(_resource("regev_lab_cell_cycle_genes.txt"))]
    sc.tl.score_genes_cell_cycle(
        adata, s_genes=cell_cycle_genes[:43], g2m_genes=cell_cycle_genes[43:]
    )


def run_scvi(adata, max_epochs: int, batch_size: int):
    train_adata = adata[:, adata.var["highly_variable"]].copy()

    scvi.model.SCVI.setup_anndata(
        train_adata,
        layer="counts",
        batch_key="sample_batch",
        continuous_covariate_keys=["G2M_score", "S_score"],
    )

    vae = scvi.model.SCVI(train_adata, n_latent=N_LATENT, gene_likelihood="nb", **ARCHES_PARAMS)
    vae.train(
        early_stopping=True,
        train_size=0.9,
        early_stopping_patience=45,
        max_epochs=max_epochs,
        batch_size=batch_size,
        limit_train_batches=20,
    )

    adata.obsm["X_scVI"] = vae.get_latent_representation()
    return vae


def embed(adata, n_neighbors: int, min_dist: float) -> None:
    sc.pp.neighbors(adata, use_rep="X_scVI", n_neighbors=n_neighbors)
    sc.tl.umap(adata, min_dist=min_dist)


def cluster(adata, base_resolutions, base_prefix: str, restrict) -> None:
    """Leiden at the base resolutions, then the recursive splits the lineage needs."""
    for res in base_resolutions:
        sc.tl.leiden(adata, resolution=res, key_added=f"{base_prefix}_{str(res).replace('.', '_')}")

    for source, clusters, resolution, key_added in restrict:
        sc.tl.leiden(
            adata,
            resolution=resolution,
            restrict_to=(source, clusters),
            key_added=key_added,
        )


def apply_labels(adata, source_key: str, labels: dict, label_col: str) -> None:
    adata.obs[label_col] = adata.obs[source_key].astype(str).replace(labels)


MISSING_LABELS = [
    None, "None", "none", "nan", "NaN", "NA", "N/A", "", " ",
    "#d3d3d3ff", "#d3d3d3", "lightgray", "lightgrey",
]


def fix_labels(adata, column: str, mapping: dict) -> None:
    """Correct existing labels in a level column in place."""
    values = adata.obs[column].astype(str).replace(mapping)
    adata.obs[column] = pd.Categorical(values).remove_unused_categories()


def build_celltype_joint(adata, source_key: str, labels: dict, replace: dict | None = None) -> None:
    """Keep the level-4 call a cell already carries; where it has none, take the new label."""
    new_label = adata.obs[source_key].astype(str).replace(labels)

    existing = adata.obs["celltype_level4"].copy().astype("object").replace(MISSING_LABELS, pd.NA)
    existing = existing.astype("string").str.strip().replace("", pd.NA)

    joint = existing.fillna(new_label)
    if replace:
        joint = joint.replace(replace)
    adata.obs["celltype_joint"] = joint


def drop_labels(adata, labels):
    """Drop annotated clusters (LowQ and anything else the lineage rules out)."""
    mask = ~adata.obs["celltype_state"].astype(str).isin(labels)
    out = adata[mask.values, :].copy()
    if hasattr(out.obs["celltype_state"], "cat"):
        out.obs["celltype_state"] = out.obs["celltype_state"].cat.remove_unused_categories()
    return out
