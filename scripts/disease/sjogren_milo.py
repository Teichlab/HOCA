from pathlib import Path
import os

os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMBA_NUM_THREADS"] = "4"
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
import hashlib
import importlib.metadata
import json
import random
from functools import partial
from unittest.mock import patch
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
import scanpy as sc
import anndata as ad
import pertpy as pt

root = Path(
    os.environ.get(
        "HOCA_SJOGREN_INPUT",
        Path(os.environ.get("HOCA_DATA", "data")) / "analyses/sjogren_sicca",
    )
)
inputs = root / "inputs"
OUT = Path(os.environ.get("HOCA_OUTPUT", "results")) / "sjogren_sicca/milo"
for directory in ["tables", "analysis", "provenance"]:
    (OUT / directory).mkdir(parents=True, exist_ok=True)
assert (inputs / "READY_INPUTS.json").is_file()
random.seed(100)
np.random.seed(100)
sc.settings.n_jobs = 4
versions = {
    name: importlib.metadata.version(name)
    for name in [
        "pertpy",
        "pydeseq2",
        "scanpy",
        "numpy",
        "pandas",
        "scikit-learn",
        "anndata",
        "mudata",
    ]
}
assert versions["pertpy"] == "1.1.1"
assert versions["pydeseq2"] == "0.5.4"
obs = pd.read_csv(
    inputs / "cells.tsv.gz",
    sep="\t",
    dtype={"cell_id": str, "sample_id": str, "donor_id": str},
).set_index("cell_id", verify_integrity=True)
latent = np.load(inputs / "X_scVI.npy")
assert len(obs) == latent.shape[0] == 44362
assert np.isfinite(latent).all()
assert obs.whole_tissue_abundance_eligible.astype(str).str.lower().eq("true").all()
assert set(obs.study) == {"Nayar et al. 2025"}
assert (
    obs.groupby("donor_id", observed=True)[["study", "Disease_level4", "sample_id"]]
    .nunique()
    .eq(1)
    .all()
    .all()
)
units = obs[["donor_id", "sample_id", "study", "Disease_level4"]].drop_duplicates()
assert units.donor_id.is_unique and units.sample_id.is_unique and len(units) == 13
assert set(units.sample_id) == set(
    pd.read_csv(inputs / "primary_units.tsv", sep="\t").sample_id
)
units.to_csv(OUT / "tables/independent_donor_units.tsv", sep="\t", index=False)
input_signatures = {
    name: hashlib.sha256((inputs / name).read_bytes()).hexdigest()
    for name in ["cells.tsv.gz", "X_scVI.npy", "primary_units.tsv"]
}
latent_hash = hashlib.sha256(latent.tobytes()).hexdigest()
adata = ad.AnnData(
    X=csr_matrix((len(obs), 1)),
    obs=obs,
    var=pd.DataFrame(index=["neighbourhood_input"]),
)
adata.obsm["X_scVI"] = latent.copy()
adata.obs["disease_model"] = pd.Categorical(
    adata.obs.Disease_level4.map(
        {"Sjogren's Disease": "Sjogren", "Sicca Syndrome": "Sicca"}
    ),
    categories=["Sicca", "Sjogren"],
)
assert adata.obs.disease_model.notna().all()
assert adata.obs[["donor_id", "disease_model"]].drop_duplicates().groupby(
    "disease_model", observed=True
).size().to_dict() == {"Sicca": 6, "Sjogren": 7}
adata.obs["study"] = adata.obs.study.astype("category")
adata.obs["donor_id"] = adata.obs.donor_id.astype(str)
with threadpool_limits(limits=4):
    sc.pp.neighbors(
        adata,
        n_neighbors=100,
        use_rep="X_scVI",
        transformer="sklearn",
        random_state=100,
    )
milo = pt.tl.Milo()
mdata = milo.load(adata)
milo.make_nhoods(mdata["rna"], prop=0.1, seed=100)
mdata = milo.count_nhoods(mdata, sample_col="donor_id")
milo.annotate_nhoods(mdata, anno_col="celltype_level3")
assert set(mdata["milo"].obs_names) == set(units.donor_id)
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

with patch("pydeseq2.dds.DeseqDataSet", partial(DeseqDataSet, n_cpus=4)):
    with patch("pydeseq2.ds.DeseqStats", partial(DeseqStats, n_cpus=4)):
        with threadpool_limits(limits=4):
            milo.da_nhoods(
                mdata,
                design="~disease_model",
                model_contrasts="disease_modelSjogren-disease_modelSicca",
                solver="pydeseq2",
            )
results = mdata["milo"].var.copy()
assert results.index.is_unique
for column in ["PValue", "FDR", "SpatialFDR"]:
    assert results[column].dropna().between(0, 1).all()
results["nhood_cells"] = (
    np.asarray(mdata["rna"].obsm["nhoods"].sum(axis=0)).ravel().astype(int)
)
results["valid_test"] = (
    np.isfinite(results.logFC)
    & np.isfinite(results.PValue)
    & np.isfinite(results.SpatialFDR)
)
results["substantial"] = (
    results.valid_test & results.SpatialFDR.lt(0.1) & results.logFC.abs().ge(1)
)
results["direction"] = np.where(
    results.logFC.gt(0), "Sjogren", np.where(results.logFC.lt(0), "Sicca", "zero")
)
results.to_csv(OUT / "tables/current_Milo_Sjogren_vs_Sicca.tsv", sep="\t")
results.loc[~results.valid_test].to_csv(
    OUT / "tables/neighbourhoods_without_valid_test.tsv", sep="\t"
)
plot = results.loc[results.valid_test].copy()
order = (
    plot.groupby("nhood_annotation", observed=True)
    .logFC.median()
    .sort_values()
    .index.tolist()
)
plot["celltype_plot_order"] = pd.Categorical(
    plot.nhood_annotation, categories=order, ordered=True
)
plot.sort_values(["celltype_plot_order", "logFC"]).to_csv(
    OUT / "tables/current_plotted_neighbourhoods.tsv", sep="\t"
)
summary_rows = []
for name in sorted(obs.celltype_level3.unique()):
    block = results.loc[results.nhood_annotation.eq(name)]
    summary_rows.append(
        {
            "celltype_level3": name,
            "captured_cells": int(obs.celltype_level3.eq(name).sum()),
            "neighbourhoods": len(block),
            "valid_neighbourhoods": int(block.valid_test.sum()),
            "SpatialFDR_lt_0_1": int(
                (block.valid_test & block.SpatialFDR.lt(0.1)).sum()
            ),
            "substantial_Sjogren": int((block.substantial & block.logFC.ge(1)).sum()),
            "substantial_Sicca": int((block.substantial & block.logFC.le(-1)).sum()),
            "median_logFC": float(block.loc[block.valid_test, "logFC"].median()),
        }
    )
summary = pd.DataFrame(summary_rows)
summary.to_csv(
    OUT / "tables/all_celltype_neighbourhood_summary.tsv", sep="\t", index=False
)
count_table = pd.DataFrame(
    mdata["milo"].X.toarray(),
    index=mdata["milo"].obs_names,
    columns=mdata["milo"].var_names,
)
count_table.to_csv(OUT / "tables/donor_neighbourhood_counts.tsv.gz", sep="\t")
assert hashlib.sha256(mdata["rna"].obsm["X_scVI"].tobytes()).hexdigest() == latent_hash
mdata.write_h5mu(
    OUT / "analysis/current_unsorted_Milo_Sjogren_vs_Sicca.h5mu", compression="gzip"
)
for name, signature in input_signatures.items():
    assert hashlib.sha256((inputs / name).read_bytes()).hexdigest() == signature
record = {
    "status": "COMPLETE_ELIGIBLE_ONLY_MILO",
    "input_files_sha256": input_signatures,
    "cells": len(obs),
    "independent_donors": 13,
    "independent_libraries": 13,
    "disease_donors": {"Sjogren": 7, "Sicca": 6},
    "studies": ["Nayar et al. 2025"],
    "neighbourhoods": len(results),
    "valid_tests": int(results.valid_test.sum()),
    "SpatialFDR_lt_0_1": int((results.valid_test & results.SpatialFDR.lt(0.1)).sum()),
    "SpatialFDR_lt_0_1_and_abs_logFC_ge_1": int(results.substantial.sum()),
    "all_supported_celltypes_plotted": order,
    "seed": 100,
    "n_neighbors": 100,
    "nhood_sampling_prop": 0.1,
    "cpu_cores": 4,
    "design": "~disease_model",
    "contrast": "Sjogren-Sicca",
    "solver": "pydeseq2",
    "statistical_test": "PyDESeq2 Wald test, poscounts size factors, refit_cooks=True; Milo graph-spatial weighted FDR",
    "scVI_or_UMAP_recomputed": False,
    "H5AD_modified": False,
    "latent_hash_preserved": latent_hash,
    "old_P_or_q_reused": False,
    "versions": versions,
}
(OUT / "provenance/current_Milo.json").write_text(json.dumps(record, indent=2))
print(json.dumps(record, indent=2))
print(summary.to_string(index=False))
