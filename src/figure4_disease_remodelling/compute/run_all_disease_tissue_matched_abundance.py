#!/usr/bin/env python3

"""All-disease tissue-matched abundance analysis.

Design:
- include all curated disease groups;
- match each disease to a biologically appropriate healthy tissue reference;
- keep oral/periodontal site matching strict where possible;
- keep salivary gland, dental pulp/tooth and tonsil analyses in their own
  tissue reference panels.
"""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from dataclasses import dataclass
from pathlib import Path
import re

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import stats
import seaborn as sns

ROOT = Path(f"{HOCA_DATA}/cell_proportion")
BASE = ROOT / "disease_response_similarity_map"
OUT = Path(f"{HOCA_DATA}/disease_abundance")
RESULTS = OUT / "results"
FIGURES = OUT / "figures"
CONTRAST_DIR = OUT / "contrast_design"
LOGS = OUT / "logs"
for d in [RESULTS, FIGURES, CONTRAST_DIR, LOGS]:
    d.mkdir(parents=True, exist_ok=True)

H5AD = Path(
    f"{HOCA_DATA}/reference_mapping_outputs/"
    "Disease_scANVI_healthy_joint_full/"
    "joint_full_all_features_all_obs.h5ad"
)
SAMPLE_META = (
    BASE
    / "tissue_matched_abundance_analysis"
    / "contrast_design"
    / "sample_level_tissue_disease_metadata_curated_frozen.tsv"
)

MIN_PARENT_CELLS_PER_REPLICATE = 20
MIN_STATE_CELLS_PER_DISEASE_CONTRAST = 30
MIN_REPLICATES_PER_GROUP = 3
PSEUDO_PROP = 1e-5

EXCLUDE_LEVEL4_PATTERNS = [
    r"tumou?r",
    r"malignan",
    r"carcinoma",
    r"neoplastic",
    r"\bHNSCC\b",
    r"\bACC\b",
    r"\bPA\b.*tumou?r",
]
CELLTYPE_LABEL_ABBREV = {
    "FCGR3A+ non-classical monocyte": "FCGR3A+ non-class. mono",
    "S100A8+ classical monocyte": "S100A8+ class. mono",
    "GPIHBP1+ barrier-like capillary endo": "GPIHBP1+ cap endo",
}

@dataclass(frozen=True)
class RefSpec:
    ref_group: str
    tissues: tuple[str, ...]
    tissue_groups: tuple[str, ...]
    note: str

@dataclass(frozen=True)
class ContrastSpec:
    label: str
    disease: str
    tissues: tuple[str, ...]
    tissue_groups: tuple[str, ...]
    ref_group: str
    display: str
    panel: str
    note: str

REF_SPECS = {
    "Normal_buccal_mucosa": RefSpec(
        "Normal_buccal_mucosa", ("Buccal Mucosa",), ("oral_mucosa",), "Exact healthy buccal mucosa."
    ),
    "Normal_tongue_mucosa": RefSpec(
        "Normal_tongue_mucosa", ("Tongue",), ("oral_mucosa",), "Exact healthy oral tongue mucosa."
    ),
    "Normal_gingival_mucosa": RefSpec(
        "Normal_gingival_mucosa", ("Gingival Mucosa",), ("periodontal_gingiva",), "Exact healthy gingival mucosa; excludes periodontium."
    ),
    "Normal_generic_oral_cavity": RefSpec(
        "Normal_generic_oral_cavity", ("Oral Cavity",), ("oral_mucosa",), "Generic healthy oral cavity reference for non-specific oral cavity HNSCC sites."
    ),
    "Normal_oropharyngeal_mucosa": RefSpec(
        "Normal_oropharyngeal_mucosa",
        ("Oropharynx", "Hypopharynx", "Soft Palate", "Tongue"),
        ("oropharyngeal_mucosa",),
        "Healthy oropharyngeal mucosa reference for OPSCC-like mucosal sites.",
    ),
    "Normal_tonsil": RefSpec(
        "Normal_tonsil", ("Palatine Tonsil", "Tonsil"), ("tonsil_lymphoid",), "Healthy tonsil/tonsil lymphoid reference."
    ),
    "Normal_salivary_gland": RefSpec(
        "Normal_salivary_gland",
        (
            "Labial Minor Salivary Gland",
            "Lingual Minor Salivary Gland",
            "Parotid Gland",
            "Submandibular Gland",
        ),
        ("salivary_gland",),
        "Broad healthy salivary gland reference.",
    ),
    "Normal_dental_pulp": RefSpec(
        "Normal_dental_pulp", ("Dental Pulp",), ("dental_pulp_tooth",), "Healthy dental pulp only."
    ),
}

CONTRAST_SPECS = [
    # Oral mucosa / OSCC site-specific contrasts
    # These HNSCC contrasts are computed site-specifically for tissue matching,
    # but displayed as one disease-level OSCC/OPSCC label in downstream figures.
    ContrastSpec("OSCC_buccal_mucosa", "HNSCC", ("Buccal Mucosa",), ("oral_mucosa",), "Normal_buccal_mucosa", "OSCC", "Oral mucosa", "OSCC buccal mucosa vs healthy buccal mucosa."),
    ContrastSpec("OSCC_tongue_mucosa", "HNSCC", ("Tongue",), ("oral_mucosa",), "Normal_tongue_mucosa", "OSCC", "Oral mucosa", "Oral tongue OSCC vs healthy oral tongue mucosa."),
    ContrastSpec("OSCC_gingival_mucosa", "HNSCC", ("Gingival Mucosa",), ("periodontal_gingiva",), "Normal_gingival_mucosa", "OSCC", "Oral mucosa", "Gingival OSCC vs healthy gingival mucosa."),
    ContrastSpec("OSCC_other_oral_cavity_generic", "HNSCC", ("Floor of Mouth", "Mouth Floor", "Mandible", "Maxilla"), ("oral_mucosa",), "Normal_generic_oral_cavity", "OSCC", "Oral mucosa", "Other oral-cavity HNSCC sites vs generic healthy oral cavity."),
    ContrastSpec("Oral_Leukoplakia_tongue_mucosa", "Oral Leukoplakia", ("Tongue",), ("oral_mucosa",), "Normal_tongue_mucosa", "Leukoplakia", "Oral mucosa", "Leukoplakia samples are tongue in the curated metadata."),
    ContrastSpec("OLP_buccal_mucosa", "Oral Lichen Planus", ("Buccal Mucosa",), ("oral_mucosa",), "Normal_buccal_mucosa", "OLP", "Oral mucosa", "Buccal OLP vs healthy buccal mucosa."),
    ContrastSpec("OSF_buccal_mucosa", "Oral Submucosal Fibrosis", ("Buccal Mucosa",), ("oral_mucosa",), "Normal_buccal_mucosa", "OSF", "Oral mucosa", "Buccal OSF vs healthy buccal mucosa."),
    ContrastSpec("Pemphigoid_buccal_mucosa", "Pemphigoid", ("Buccal Mucosa",), ("oral_mucosa",), "Normal_buccal_mucosa", "Pemphigoid", "Oral mucosa", "Membrane pemphigoid vs healthy buccal mucosa."),
    ContrastSpec("Pemphigus_buccal_mucosa", "Pemphigus", ("Buccal Mucosa",), ("oral_mucosa",), "Normal_buccal_mucosa", "Pemphigus", "Oral mucosa", "Pemphigus vulgaris vs healthy buccal mucosa."),
    # Periodontal / periapical
    ContrastSpec("Gingivitis_gingival_mucosa", "Gingivitis", ("Gingival Mucosa",), ("periodontal_gingiva",), "Normal_gingival_mucosa", "Gingivitis", "Periodontal", "Gingivitis vs healthy gingival mucosa."),
    ContrastSpec("Periodontitis_gingival_mucosa", "Periodontitis", ("Gingival Mucosa",), ("periodontal_gingiva",), "Normal_gingival_mucosa", "Periodontitis", "Periodontal", "Periodontitis vs healthy gingival mucosa."),
    ContrastSpec("Apical_Periodontitis_periapical_vs_gingival_mucosa_ref", "Apical Periodontitis", ("Periapical tissue",), ("periodontal_gingiva",), "Normal_gingival_mucosa", "Apical Periodontitis", "Periodontal", "Apical periodontitis vs healthy gingival mucosa."),
    # OPSCC / tonsil
    ContrastSpec("OPSCC_oropharyngeal_mucosa", "HNSCC", ("Base of Tongue", "Hypopharynx", "Larynx", "Oropharynx", "Soft Palate", "Tongue", "Tonsil"), ("oropharyngeal_mucosa",), "Normal_oropharyngeal_mucosa", "OPSCC", "Oropharyngeal", "OPSCC-like mucosal sites vs healthy oropharyngeal mucosa."),
    ContrastSpec("Tonsillitis_tonsil", "Tonsillitis", ("Palatine Tonsil",), ("tonsil_lymphoid",), "Normal_tonsil", "Tonsillitis", "Tonsil", "Tonsillitis vs healthy tonsil."),
    # Salivary
    ContrastSpec("Sjogren_salivary_gland", "Sjogren's Disease", ("Labial Minor Salivary Gland", "Soft Palate Minor Salivary Gland"), ("salivary_gland",), "Normal_salivary_gland", "Sjogren's Disease", "Salivary", "Sjogren's disease vs broad healthy salivary gland."),
    ContrastSpec("Sicca_salivary_gland", "Sicca Syndrome", ("Labial Minor Salivary Gland",), ("salivary_gland",), "Normal_salivary_gland", "Sicca", "Salivary", "Sicca syndrome vs broad healthy salivary gland."),
    ContrastSpec("Chronic_Sialadenitis_salivary_gland", "Chronic Sialadenitis", ("Labial Minor Salivary Gland",), ("salivary_gland",), "Normal_salivary_gland", "Chronic Sialadenitis", "Salivary", "Chronic sialadenitis vs broad healthy salivary gland."),
    ContrastSpec("Pleomorphic_Adenoma_salivary_gland", "Pleomorphic Adenoma", ("Parotid Gland",), ("salivary_gland",), "Normal_salivary_gland", "Pleomorphic Adenoma", "Salivary", "Pleomorphic adenoma vs broad healthy salivary gland, tumor epithelial removed."),
    ContrastSpec("ACC_salivary_gland", "Adenoid Cystic Carcinoma", ("Lingual Minor Salivary Gland",), ("salivary_gland",), "Normal_salivary_gland", "ACC", "Salivary", "ACC vs broad healthy salivary gland, tumor epithelial removed."),
    # Dental pulp/tooth
    ContrastSpec("Caries_dental_pulp", "Caries", ("Dental Pulp",), ("dental_pulp_tooth",), "Normal_dental_pulp", "Caries", "Dental pulp", "Caries vs healthy dental pulp."),
    ContrastSpec("Pulpitis_dental_pulp", "Pulpitis", ("Dental Pulp",), ("dental_pulp_tooth",), "Normal_dental_pulp", "Pulpitis", "Dental pulp", "Pulpitis vs healthy dental pulp."),
]

DISPLAY_ORDER = list(dict.fromkeys(c.display for c in CONTRAST_SPECS))

PANEL_ORDER = ["Oral mucosa", "Periodontal", "Oropharyngeal", "Tonsil", "Salivary", "Dental pulp"]
PANEL_COLORS = {
    "Oral mucosa": "#008B8B",
    "Periodontal": "#4C78A8",
    "Oropharyngeal": "#7A5FA8",
    "Tonsil": "#9A8F2F",
    "Salivary": "#739E3C",
    "Dental pulp": "#B279A2",
}
DISPLAY_PANEL_ORDER = ["Oral / periodontal", "Oropharyngeal", "Tonsil", "Salivary", "Dental pulp"]
DISPLAY_PANEL_COLORS = {
    "Oral / periodontal": "#007B67",
    "Oropharyngeal": "#7A5FA8",
    "Tonsil": "#9A8F2F",
    "Salivary": "#739E3C",
    "Dental pulp": "#B279A2",
}

def setup_plotting() -> None:
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "DejaVu Sans",
            "axes.linewidth": 0.8,
        }
    )
    sns.set_theme(style="white", context="paper")

def dec(x):
    if isinstance(x, (bytes, bytearray)):
        return x.decode("utf-8")
    if x is None:
        return None
    return str(x)

def read_obs_col(h5: h5py.File, col: str) -> np.ndarray:
    obj = h5["obs"][col]
    if isinstance(obj, h5py.Group) and {"categories", "codes"}.issubset(obj.keys()):
        cats = np.array([dec(x) for x in obj["categories"][:]], dtype=object)
        codes = obj["codes"][:]
        vals = np.empty(codes.shape[0], dtype=object)
        vals[codes < 0] = None
        ok = codes >= 0
        vals[ok] = cats[codes[ok]]
        return vals
    arr = obj[:]
    if arr.dtype.kind in {"O", "S", "U"}:
        return np.array([dec(x) for x in arr], dtype=object)
    return arr

def read_cell_metadata() -> pd.DataFrame:
    cols = [
        "sample_batch",
        "dataset_name",
        "source",
        "donor_id",
        "celltype_level1",
        "celltype_level2",
        "celltype_level3",
        "celltype_level4",
    ]
    print("Reading h5ad obs columns...", flush=True)
    with h5py.File(H5AD, "r") as h5:
        data = {c: read_obs_col(h5, c) for c in cols}
    obs = pd.DataFrame(data)
    for c in ["celltype_level1", "celltype_level2", "celltype_level3", "celltype_level4"]:
        obs[c] = obs[c].fillna("Unknown").astype(str)
    return obs

def is_tumor_or_lowq(df: pd.DataFrame) -> pd.Series:
    joined = (
        df[["celltype_level1", "celltype_level2", "celltype_level3", "celltype_level4"]]
        .fillna("")
        .astype(str)
        .agg(" | ".join, axis=1)
        .str.lower()
    )
    tumor = joined.str.contains(
        "malignant|tumou?r|carcinoma|adenoma epithelial|pleomorphic adenoma epithelial|acc tumor",
        regex=True,
        na=False,
    )
    lowq = (
        df["celltype_level1"].eq("LowQ")
        | df["celltype_level2"].eq("LowQ")
        | df["celltype_level3"].eq("LowQ")
        | df["celltype_level4"].str.startswith("LowQ", na=False)
    )
    return tumor | lowq

def clean_meta(meta: pd.DataFrame) -> pd.DataFrame:
    meta = meta.copy()
    for c in ["sample_batch", "donor_id", "dataset_name", "source", "disease", "tissue", "tissue_group_curated"]:
        meta[c] = meta[c].astype(str)
    # Default sample-exclusion rule. Generic healthy oral-cavity samples serve only as the
    # matched reference for the non-specific oral-cavity HNSCC sites; they are not pooled
    # into the buccal, tongue or gingival controls.
    reason = meta["sample_exclusion_reason_default"].astype(str)
    generic_oral_ref = (
        meta["source"].eq("Healthy")
        & meta["disease"].eq("Normal")
        & meta["tissue"].eq("Oral Cavity")
        & meta["tissue_group_curated"].eq("oral_mucosa")
        & reason.eq("unspecified_oral_cavity")
    )
    meta = meta[reason.eq("none") | generic_oral_ref].copy()
    return meta

def select_ref(meta: pd.DataFrame, ref_group: str) -> pd.DataFrame:
    ref = REF_SPECS[ref_group]
    return meta[
        meta["source"].eq("Healthy")
        & meta["disease"].eq("Normal")
        & meta["tissue"].isin(ref.tissues)
        & meta["tissue_group_curated"].isin(ref.tissue_groups)
    ].copy()

def select_disease(meta: pd.DataFrame, spec: ContrastSpec) -> pd.DataFrame:
    return meta[
        meta["source"].eq("Disease")
        & meta["disease"].eq(spec.disease)
        & meta["tissue"].isin(spec.tissues)
        & meta["tissue_group_curated"].isin(spec.tissue_groups)
    ].copy()

def build_design(meta: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    design_rows = []
    maps = []
    for spec in CONTRAST_SPECS:
        ds = select_disease(meta, spec)
        rf = select_ref(meta, spec.ref_group)
        design_rows.append(
            {
                "contrast_disease_label": spec.label,
                "display_label": spec.display,
                "panel": spec.panel,
                "disease": spec.disease,
                "disease_tissues": ";".join(spec.tissues),
                "disease_tissue_groups": ";".join(spec.tissue_groups),
                "matched_ref_group": spec.ref_group,
                "healthy_ref_tissues": ";".join(REF_SPECS[spec.ref_group].tissues),
                "healthy_ref_tissue_groups": ";".join(REF_SPECS[spec.ref_group].tissue_groups),
                "disease_samples": ds["sample_batch"].nunique(),
                "disease_donors": ds["donor_id"].nunique(),
                "disease_cells_sample_metadata": int(ds["n_cells"].sum()),
                "disease_sample_batches": ";".join(ds["sample_batch"].tolist()),
                "healthy_ref_samples": rf["sample_batch"].nunique(),
                "healthy_ref_donors": rf["donor_id"].nunique(),
                "healthy_ref_cells_sample_metadata": int(rf["n_cells"].sum()),
                "healthy_ref_sample_batches": ";".join(rf["sample_batch"].tolist()),
                "design_note": spec.note,
                "include_analysis": bool(len(ds) > 0 and len(rf) > 0),
            }
        )
        if not ds.empty:
            dm = ds[["sample_batch", "donor_id", "dataset_name", "disease", "tissue", "tissue_group_curated"]].copy()
            dm["analysis_group_type"] = "Disease"
            dm["analysis_label"] = spec.label
            dm["analysis_ref_group"] = spec.ref_group
            dm["display_label"] = spec.display
            dm["panel"] = spec.panel
            maps.append(dm)
        if not rf.empty:
            hm = rf[["sample_batch", "donor_id", "dataset_name", "disease", "tissue", "tissue_group_curated"]].copy()
            hm["analysis_group_type"] = "Healthy"
            hm["analysis_label"] = spec.ref_group
            hm["analysis_ref_group"] = spec.ref_group
            hm["display_label"] = spec.ref_group
            hm["panel"] = "Healthy reference"
            maps.append(hm)
    design = pd.DataFrame(design_rows)
    sample_map = pd.concat(maps, ignore_index=True).drop_duplicates(
        ["sample_batch", "analysis_group_type", "analysis_label", "analysis_ref_group"]
    )
    design.to_csv(CONTRAST_DIR / "all_disease_tissue_matched_contrast_design.tsv", sep="\t", index=False)
    sample_map.to_csv(CONTRAST_DIR / "all_disease_tissue_matched_sample_map.tsv", sep="\t", index=False)
    return design, sample_map

def build_analysis_cells(obs: pd.DataFrame, sample_map: pd.DataFrame) -> pd.DataFrame:
    merged = obs.merge(
        sample_map[
            [
                "sample_batch",
                "donor_id",
                "dataset_name",
                "disease",
                "tissue",
                "tissue_group_curated",
                "analysis_group_type",
                "analysis_label",
                "analysis_ref_group",
                "display_label",
                "panel",
            ]
        ],
        on="sample_batch",
        how="inner",
        suffixes=("_obs", ""),
    )
    n0 = len(merged)
    merged = merged[~is_tumor_or_lowq(merged)].copy()
    n1 = len(merged)
    LOGS.joinpath("all_disease_filtering_log.txt").write_text(
        "\n".join(
            [
                f"Cells after sample map merge (references may be reused by multiple matched panels): {n0:,}",
                f"Cells after excluding tumor/LowQ states: {n1:,}",
            ]
        )
    )
    merged["donor_id"] = merged["donor_id"].fillna(merged["donor_id_obs"]).astype(str)
    keep = [
        "sample_batch",
        "dataset_name",
        "donor_id",
        "source",
        "disease",
        "tissue",
        "tissue_group_curated",
        "analysis_group_type",
        "analysis_label",
        "analysis_ref_group",
        "display_label",
        "panel",
        "celltype_level3",
        "celltype_level4",
    ]
    return merged[keep].copy()

def complete_donor_proportions(analysis: pd.DataFrame, level_col: str) -> pd.DataFrame:
    work = analysis.rename(columns={level_col: "celltype"}).copy()
    celltypes = sorted(work["celltype"].dropna().unique())
    donor_groups = work[
        [
            "analysis_group_type",
            "analysis_label",
            "analysis_ref_group",
            "display_label",
            "panel",
            "donor_id",
            "source",
            "disease",
            "tissue",
        ]
    ].drop_duplicates()
    count = (
        work.groupby(["analysis_group_type", "analysis_label", "analysis_ref_group", "donor_id", "celltype"], observed=True)
        .size()
        .rename("n_cells")
        .reset_index()
    )
    total = (
        work.groupby(["analysis_group_type", "analysis_label", "analysis_ref_group", "donor_id"], observed=True)
        .size()
        .rename("total_non_tumor_cells")
        .reset_index()
    )
    grid = donor_groups.merge(pd.DataFrame({"celltype": celltypes}), how="cross")
    props = grid.merge(
        count,
        on=["analysis_group_type", "analysis_label", "analysis_ref_group", "donor_id", "celltype"],
        how="left",
    ).merge(total, on=["analysis_group_type", "analysis_label", "analysis_ref_group", "donor_id"], how="left")
    props["n_cells"] = props["n_cells"].fillna(0).astype(int)
    props["proportion"] = props["n_cells"] / props["total_non_tumor_cells"].replace(0, np.nan)
    props["proportion_pct"] = props["proportion"] * 100
    props.to_csv(RESULTS / f"{level_col}_all_disease_tissue_matched_donor_proportions.tsv.gz", sep="\t", index=False)
    return props

def welch_ttest(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    try:
        res = stats.ttest_ind(a, b, equal_var=False, nan_policy="omit")
    except ValueError:
        return np.nan, np.nan
    return float(res.statistic), float(res.pvalue)

def add_bh_fdr(df: pd.DataFrame) -> pd.DataFrame:
    df["welch_fdr_bh"] = np.nan
    valid = df["welch_pvalue"].notna()
    if valid.sum() == 0:
        return df
    p = df.loc[valid, "welch_pvalue"].to_numpy(float)
    order = np.argsort(p)
    q_sorted = p[order] * len(p) / np.arange(1, len(p) + 1)
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    q = np.empty_like(q_sorted)
    q[order] = np.clip(q_sorted, 0, 1)
    df.loc[valid, "welch_fdr_bh"] = q
    return df

def build_effects(props: pd.DataFrame, design: pd.DataFrame, level_col: str) -> pd.DataFrame:
    rows = []
    active = design[design["include_analysis"].astype(bool)].copy()
    celltypes = sorted(props["celltype"].dropna().unique())
    for row in active.itertuples(index=False):
        disease = props[
            props["analysis_group_type"].eq("Disease")
            & props["analysis_label"].eq(row.contrast_disease_label)
            & props["analysis_ref_group"].eq(row.matched_ref_group)
        ]
        healthy = props[props["analysis_group_type"].eq("Healthy") & props["analysis_ref_group"].eq(row.matched_ref_group)]
        if disease.empty or healthy.empty:
            continue
        for ct in celltypes:
            d = disease[disease["celltype"].eq(ct)]["proportion_pct"].to_numpy(float)
            h = healthy[healthy["celltype"].eq(ct)]["proportion_pct"].to_numpy(float)
            if len(d) < MIN_REPLICATES_PER_GROUP or len(h) < MIN_REPLICATES_PER_GROUP:
                continue
            stat, pval = welch_ttest(d, h)
            dmean = float(np.nanmean(d))
            hmean = float(np.nanmean(h))
            rows.append(
                {
                    "level": level_col,
                    "contrast_disease_label": row.contrast_disease_label,
                    "display_label": row.display_label,
                    "panel": row.panel,
                    "matched_ref_group": row.matched_ref_group,
                    "celltype": ct,
                    "disease_mean_pct": dmean,
                    "healthy_mean_pct": hmean,
                    "delta_pp": dmean - hmean,
                    "abs_delta_pp": abs(dmean - hmean),
                    "log2fc_prop": float(np.log2((dmean + 0.05) / (hmean + 0.05))),
                    "n_disease_donors_used": int(disease["donor_id"].nunique()),
                    "n_healthy_donors_used": int(healthy["donor_id"].nunique()),
                    "n_disease_cells_used": int(disease[disease["celltype"].eq(ct)]["n_cells"].sum()),
                    "n_healthy_cells_used": int(healthy[healthy["celltype"].eq(ct)]["n_cells"].sum()),
                    "welch_t": stat,
                    "welch_pvalue": pval,
                }
            )
    out = add_bh_fdr(pd.DataFrame(rows))
    out.to_csv(RESULTS / f"{level_col}_all_disease_tissue_matched_contrast_effects.tsv", sep="\t", index=False)
    return out

def mode_or_first(x: pd.Series):
    x = x.dropna()
    x = x[~x.astype(str).isin(["", "None", "nan"])]
    if x.empty:
        return np.nan
    return x.astype(str).value_counts().index[0]

def bh_adjust_values(pvalues: pd.Series | np.ndarray) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    vals = p[ok]
    order = np.argsort(vals)
    ranked = vals[order]
    n = len(ranked)
    q = ranked * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    tmp = np.empty(n)
    tmp[order] = q
    out[ok] = tmp
    return out

def is_excluded_level4_state(state: str, parent: str | None = None) -> bool:
    s = str(state)
    if str(parent) == "Malignant epi":
        return True
    if s.lower() in {"nan", "none", "unknown", ""}:
        return True
    return any(re.search(pat, s, flags=re.IGNORECASE) for pat in EXCLUDE_LEVEL4_PATTERNS)

def infer_level4_parent_map(analysis: pd.DataFrame) -> pd.DataFrame:
    parent = (
        analysis.groupby("celltype_level4", observed=True)["celltype_level3"]
        .agg(mode_or_first)
        .reset_index()
        .rename(columns={"celltype_level3": "parent_level3"})
    )
    parent = parent[parent["parent_level3"].notna()].copy()
    parent = parent[
        ~parent.apply(lambda r: is_excluded_level4_state(r["celltype_level4"], r["parent_level3"]), axis=1)
    ].copy()
    return parent

def build_level4_within_parent_effects(analysis: pd.DataFrame, design: pd.DataFrame) -> pd.DataFrame:
    """Level4 abundance as a fraction of its level3 parent, tested per contrast."""
    work = analysis.copy()
    work["replicate_id"] = work["dataset_name"].astype(str) + "||" + work["donor_id"].astype(str)
    parent_df = infer_level4_parent_map(work)
    parent_map = dict(zip(parent_df["celltype_level4"], parent_df["parent_level3"]))
    states = parent_df["celltype_level4"].tolist()
    parents = set(parent_df["parent_level3"])

    sample_meta = (
        work.groupby(["replicate_id", "analysis_label", "analysis_ref_group", "analysis_group_type"], observed=True)
        .agg(
            donor_id=("donor_id", mode_or_first),
            dataset_name=("dataset_name", mode_or_first),
            sample_batches=("sample_batch", lambda x: ";".join(sorted(set(map(str, x))))),
        )
        .reset_index()
    )
    obs_sub = work[work["celltype_level3"].isin(parents) | work["celltype_level4"].isin(states)].copy()
    parent_counts = (
        obs_sub[obs_sub["celltype_level3"].isin(parents)]
        .groupby(["replicate_id", "analysis_label", "analysis_ref_group", "celltype_level3"], observed=True)
        .size()
        .rename("n_parent")
        .reset_index()
    )
    state_counts = (
        obs_sub[obs_sub["celltype_level4"].isin(states)]
        .groupby(["replicate_id", "analysis_label", "analysis_ref_group", "celltype_level4"], observed=True)
        .size()
        .rename("n_state")
        .reset_index()
    )
    parent_dict = {
        (r.replicate_id, r.analysis_label, r.analysis_ref_group, r.celltype_level3): int(r.n_parent)
        for r in parent_counts.itertuples(index=False)
    }
    state_dict = {
        (r.replicate_id, r.analysis_label, r.analysis_ref_group, r.celltype_level4): int(r.n_state)
        for r in state_counts.itertuples(index=False)
    }

    def sample_props(samples: pd.DataFrame, state: str, parent: str) -> tuple[np.ndarray, int, int]:
        vals = []
        state_total = 0
        parent_total = 0
        for s in samples.itertuples(index=False):
            denom = parent_dict.get((s.replicate_id, s.analysis_label, s.analysis_ref_group, parent), 0)
            if denom < MIN_PARENT_CELLS_PER_REPLICATE:
                continue
            numer = state_dict.get((s.replicate_id, s.analysis_label, s.analysis_ref_group, state), 0)
            vals.append(numer / denom)
            state_total += numer
            parent_total += denom
        return np.asarray(vals, dtype=float), state_total, parent_total

    rows = []
    active = design[design["include_analysis"].astype(bool)].copy()
    for row in active.itertuples(index=False):
        disease_samples = sample_meta[
            sample_meta["analysis_group_type"].eq("Disease")
            & sample_meta["analysis_label"].eq(row.contrast_disease_label)
            & sample_meta["analysis_ref_group"].eq(row.matched_ref_group)
        ]
        healthy_samples = sample_meta[
            sample_meta["analysis_group_type"].eq("Healthy")
            & sample_meta["analysis_ref_group"].eq(row.matched_ref_group)
        ]
        for state in states:
            parent = parent_map[state]
            dvals, d_state, d_parent = sample_props(disease_samples, state, parent)
            hvals, h_state, h_parent = sample_props(healthy_samples, state, parent)
            if len(dvals) < MIN_REPLICATES_PER_GROUP or len(hvals) < MIN_REPLICATES_PER_GROUP:
                continue
            mean_d = float(np.mean(dvals))
            mean_h = float(np.mean(hvals))
            delta = mean_d - mean_h
            if d_state < MIN_STATE_CELLS_PER_DISEASE_CONTRAST:
                continue
            try:
                pval = float(stats.mannwhitneyu(dvals, hvals, alternative="two-sided").pvalue)
            except ValueError:
                pval = np.nan
            rows.append(
                {
                    "celltype_level4": state,
                    "parent_level3": parent,
                    "contrast_disease_label": row.contrast_disease_label,
                    "display_label": row.display_label,
                    "panel": row.panel,
                    "matched_ref_group": row.matched_ref_group,
                    "n_replicates_disease": int(len(dvals)),
                    "n_replicates_normal": int(len(hvals)),
                    "n_state_cells_disease": int(d_state),
                    "n_state_cells_normal": int(h_state),
                    "n_parent_cells_disease": int(d_parent),
                    "n_parent_cells_normal": int(h_parent),
                    "mean_prop_disease": mean_d,
                    "mean_prop_normal": mean_h,
                    "delta_pp_within_parent": 100 * delta,
                    "log2_relative_fc": float(np.log2((mean_d + PSEUDO_PROP) / (mean_h + PSEUDO_PROP)))
                    if np.isfinite(mean_d) and np.isfinite(mean_h) else np.nan,
                    "p_value": pval,
                }
            )
    effects = pd.DataFrame(rows)
    effects["FDR_by_contrast"] = np.nan
    for contrast, idx in effects.groupby("contrast_disease_label").groups.items():
        effects.loc[idx, "FDR_by_contrast"] = bh_adjust_values(effects.loc[idx, "p_value"])
    effects["significant"] = effects["FDR_by_contrast"].lt(0.05)
    effects.to_csv(RESULTS / "celltype_level4_all_disease_tissue_matched_within_parent_effects.tsv", sep="\t", index=False)
    return effects

def select_level4_up_down_within_parent(effects: pd.DataFrame, top_up=20, top_down=20) -> pd.DataFrame:
    effects = effects.copy()
    effects["increased_sig"] = (
        effects["FDR_by_contrast"].lt(0.05)
        & effects["delta_pp_within_parent"].gt(0)
        & effects["n_state_cells_disease"].ge(MIN_STATE_CELLS_PER_DISEASE_CONTRAST)
    )
    pos = effects[effects["increased_sig"]].copy()
    pos = pos[~pos.apply(lambda r: is_excluded_level4_state(r["celltype_level4"], r["parent_level3"]), axis=1)].copy()
    pos["positive_sig_disease"] = pos["display_label"]
    up = (
        pos.groupby(["celltype_level4", "parent_level3"], observed=True)
        .agg(
            n_positive_sig_contrasts=("contrast_disease_label", "nunique"),
            max_delta_pp=("delta_pp_within_parent", "max"),
            mean_positive_delta_pp=("delta_pp_within_parent", "mean"),
            best_FDR=("FDR_by_contrast", "min"),
            max_relative_fc=("log2_relative_fc", "max"),
            total_disease_state_cells=("n_state_cells_disease", "sum"),
            positive_sig_diseases=("positive_sig_disease", lambda x: ";".join(dict.fromkeys(map(str, x)))),
        )
        .reset_index()
    )
    if not up.empty:
        top_idx = pos.sort_values("delta_pp_within_parent", ascending=False).drop_duplicates("celltype_level4")
        top_map = dict(zip(top_idx["celltype_level4"], top_idx["display_label"]))
        up["top_positive_disease"] = up["celltype_level4"].map(top_map)
        up["passes_increased_screen"] = (
            up["n_positive_sig_contrasts"].ge(1)
            & (up["max_delta_pp"].ge(0.5) | up["max_relative_fc"].ge(2.0))
        )
        up = up[up["passes_increased_screen"]].copy()
        top_selected = up.sort_values(
            ["passes_increased_screen", "n_positive_sig_contrasts", "max_delta_pp", "mean_positive_delta_pp"],
            ascending=[False, False, False, False],
        ).head(top_up)
        up = (
            top_selected
            .drop_duplicates("celltype_level4")
            .sort_values(["n_positive_sig_contrasts", "max_delta_pp"], ascending=[False, False])
            .reset_index(drop=True)
        )
    else:
        up["top_positive_disease"] = []
        up["passes_increased_screen"] = []
    up["selection_direction"] = "Increased"
    up["selection_score_pp"] = up["max_delta_pp"].astype(float) if "max_delta_pp" in up else np.nan
    up["min_delta_pp"] = np.nan
    up["max_abs_change_pp"] = up["selection_score_pp"].abs()

    used = set(up["celltype_level4"]) if not up.empty else set()
    neg = effects[(effects["FDR_by_contrast"].lt(0.05)) & (effects["delta_pp_within_parent"].lt(0))].copy()
    neg = neg[~neg.apply(lambda r: is_excluded_level4_state(r["celltype_level4"], r["parent_level3"]), axis=1)].copy()
    neg = neg[~neg["celltype_level4"].isin(used)].copy()
    down = (
        neg.groupby(["celltype_level4", "parent_level3"], observed=True)
        .agg(
            n_negative_sig_contrasts=("contrast_disease_label", "nunique"),
            min_delta_pp=("delta_pp_within_parent", "min"),
            mean_negative_delta_pp=("delta_pp_within_parent", "mean"),
            best_FDR=("FDR_by_contrast", "min"),
            total_disease_state_cells=("n_state_cells_disease", "sum"),
        )
        .reset_index()
    )
    if not down.empty:
        down["max_delta_pp"] = down["min_delta_pp"].abs()
        down["selection_score_pp"] = down["min_delta_pp"].abs()
        down["max_abs_change_pp"] = down["selection_score_pp"]
        down["selection_direction"] = "Decreased"
        down = down.sort_values(
            ["selection_score_pp", "n_negative_sig_contrasts", "total_disease_state_cells"],
            ascending=[False, False, False],
        ).head(top_down)
    else:
        down["max_delta_pp"] = []
        down["selection_score_pp"] = []
        down["max_abs_change_pp"] = []
        down["selection_direction"] = []

    keep = [
        "celltype_level4",
        "parent_level3",
        "selection_direction",
        "selection_score_pp",
        "max_abs_change_pp",
        "max_delta_pp",
        "min_delta_pp",
        "best_FDR",
        "n_positive_sig_contrasts",
        "top_positive_disease",
        "positive_sig_diseases",
    ]
    for col in keep:
        if col not in up:
            up[col] = np.nan
        if col not in down:
            down[col] = np.nan
    selected = pd.concat([up[keep], down[keep]], ignore_index=True)
    selected["selection_rank"] = np.arange(1, len(selected) + 1)
    selected.to_csv(RESULTS / f"selected_level4_increased_top{top_up}_decreased_top{top_down}_within_parent_states.tsv", sep="\t", index=False)
    return selected

def classify_pattern(top_fraction: float) -> str:
    if not np.isfinite(top_fraction):
        return "Mixed"
    if top_fraction >= 0.70:
        return "Dominant"
    if top_fraction <= 0.45:
        return "Shared"
    return "Mixed"

def summarize_effects(effects: pd.DataFrame, level_col: str) -> pd.DataFrame:
    rows = []
    for ct, sub in effects.groupby("celltype", observed=True):
        deltas = sub["delta_pp"].astype(float)
        mean_delta = float(deltas.mean())
        direction = 1 if mean_delta >= 0 else -1
        same = sub[(sub["delta_pp"] * direction) > 0].copy()
        if same.empty:
            same = sub.iloc[[sub["delta_pp"].abs().idxmax()]].copy()
        same["contribution_abs_pp"] = same["delta_pp"].abs()
        same = same.sort_values("contribution_abs_pp", ascending=False)
        denom = float(same["contribution_abs_pp"].sum())
        top_frac = float(same["contribution_abs_pp"].iloc[0] / denom) if denom > 0 else np.nan
        rows.append(
            {
                "level": level_col,
                "celltype": ct,
                "mean_delta_pp": mean_delta,
                "median_delta_pp": float(deltas.median()),
                "abs_mean_delta_pp": abs(mean_delta),
                "mean_abs_delta_pp": float(deltas.abs().mean()),
                "max_abs_delta_pp": float(deltas.abs().max()),
                "direction": "Increased" if mean_delta >= 0 else "Decreased",
                "n_contrasts": int(sub["contrast_disease_label"].nunique()),
                "n_increased_contrasts": int((sub["delta_pp"] > 0).sum()),
                "n_decreased_contrasts": int((sub["delta_pp"] < 0).sum()),
                "mean_disease_pct": float(sub["disease_mean_pct"].mean()),
                "mean_healthy_pct": float(sub["healthy_mean_pct"].mean()),
                "top_disease_contributors": " / ".join(same["display_label"].drop_duplicates().head(5)),
                "top_contribution_fraction": top_frac,
                "contributor_pattern": classify_pattern(top_frac),
                "top_panel_contributors": " / ".join(same["panel"].drop_duplicates().head(5)),
            }
        )
    summary = pd.DataFrame(rows).sort_values("abs_mean_delta_pp", ascending=False)
    summary.to_csv(RESULTS / f"{level_col}_all_disease_tissue_matched_summary_equal_contrast_weight.tsv", sep="\t", index=False)
    mat = effects.pivot_table(index="celltype", columns="display_label", values="delta_pp", aggfunc="mean")
    mat = mat.loc[summary["celltype"]]
    mat.to_csv(RESULTS / f"{level_col}_all_disease_tissue_matched_delta_pp_matrix.tsv", sep="\t")
    return summary

def savefig(fig: plt.Figure, path: Path, dpi: int = 340) -> None:
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    plt.close(fig)

def scale_sizes(x: pd.Series, low=45, high=280) -> np.ndarray:
    arr = x.astype(float).to_numpy()
    if not np.isfinite(arr).any() or np.nanmax(arr) <= np.nanmin(arr):
        return np.repeat((low + high) / 2, len(arr))
    y = np.log1p(np.clip(arr, 0, None))
    return low + (y - np.nanmin(y)) / (np.nanmax(y) - np.nanmin(y)) * (high - low)

def plot_level3_square_lollipop(summary: pd.DataFrame, top_n=28) -> None:
    work = summary.head(top_n).sort_values("abs_mean_delta_pp", ascending=True).copy()
    y = np.arange(len(work))
    xmax = max(float(work["abs_mean_delta_pp"].max()), 0.1)
    colors = [PANEL_COLORS.get(x.split(" / ")[0], "#777777") for x in work["top_panel_contributors"]]
    sizes = scale_sizes((work["mean_disease_pct"] + work["mean_healthy_pct"]) / 2, 40, 250)
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    for yi, row, color in zip(y, work.itertuples(index=False), colors):
        ax.hlines(yi, 0, row.abs_mean_delta_pp, color=color, linewidth=2.2, alpha=0.85)
        ax.text(0.02 * xmax, yi + 0.16, row.top_disease_contributors, color=color, fontsize=5.6, ha="left", va="bottom")
    ax.scatter(work["abs_mean_delta_pp"], y, s=sizes, c=colors, edgecolor="#222222", linewidth=0.75, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(work["celltype"], fontsize=6.8)
    for tick, direction in zip(ax.get_yticklabels(), work["direction"]):
        tick.set_color("#8F1D1D" if direction == "Increased" else "#174A8B")
        tick.set_fontweight("bold")
    ax.set_xlabel("Mean absolute tissue-matched change (pp)", fontsize=7.6)
    ax.set_title("Major abundance shifts across tissue-matched oral diseases", fontsize=9.2, weight="bold")
    ax.set_xlim(0, xmax * 1.22)
    ax.grid(axis="x", color="0.88", linewidth=0.55)
    ax.spines[["top", "right"]].set_visible(False)
    handles = [
        Line2D([0], [0], color=PANEL_COLORS[p], marker="o", linestyle="-", lw=2, ms=5, label=p)
        for p in PANEL_ORDER
        if p in " / ".join(work["top_panel_contributors"])
    ]
    ax.legend(handles=handles, frameon=False, fontsize=6.3, loc="lower right", title="Top contributor panel", title_fontsize=6.7)
    out = FIGURES / "level3_major_abundance_shift_disease_contribution"
    savefig(fig, out)
    work.sort_values("abs_mean_delta_pp", ascending=False).to_csv(RESULTS / f"{out.name}.tsv", sep="\t", index=False)

def clean_cell_label(x: str) -> str:
    x = CELLTYPE_LABEL_ABBREV.get(str(x), str(x))
    return (
        x.replace("GPIHBP1+ barrier-like capillary endo", "GPIHBP1+ cap endo")
        .replace("FCGR3A+ non-classical monocyte", "FCGR3A+ non-class. mono")
        .replace("S100A8+ classical monocyte", "S100A8+ class. mono")
        .replace("Antigen-presenting fib", "AP fib")
        .replace("Homeostatic basal epi", "Homeostatic basal")
        .replace("FOLR2+ resident macrophage", "FOLR2+ resident mac")
        .replace("activated", "act.")
        .replace("macrophage", "mac")
        .replace("capillary", "cap.")
        .replace("squamous", "sq.")
    )

def lineage_palette(lineages: list[str]) -> dict[str, tuple]:
    raw = list(mpl.cm.tab20b(np.linspace(0, 1, 20)))
    idx = [0, 4, 8, 12, 16, 2, 6, 10, 14, 18, 1, 5, 9, 13, 17, 3, 7, 11, 15, 19]
    return {lin: raw[idx[i % len(idx)]] for i, lin in enumerate(lineages)}

def fdr_stars(x: float) -> str:
    if pd.isna(x):
        return ""
    if x < 0.001:
        return "***"
    if x < 0.01:
        return "**"
    if x < 0.05:
        return "*"
    return ""

def draw_level4_annotation_panel(
    ax: plt.Axes,
    row_info: pd.DataFrame,
    lineage_unique: list[str],
    lineage_cols: dict[str, tuple],
) -> None:
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    y = 0.98
    ax.text(0.0, y, "FDR", fontsize=10.2, fontweight="bold", va="top")
    y -= 0.046
    for star, label in [("*", "< 0.05"), ("**", "< 0.01"), ("***", "< 0.001")]:
        ax.text(0.02, y, star, fontsize=10.6, fontweight="bold", va="center", ha="left")
        ax.text(0.18, y, label, fontsize=9.0, va="center", ha="left")
        y -= 0.038

    y -= 0.026
    ax.text(0.0, y, "Tissue region", fontsize=10.2, fontweight="bold", va="top")
    y -= 0.043
    present_panels = [p for p in DISPLAY_PANEL_ORDER if p in set(row_info["panel"])]
    row_gap = min(0.035, 0.26 / max(len(present_panels), 1))
    for i, panel in enumerate(present_panels):
        yy = y - i * row_gap
        ax.scatter(0.04, yy, s=36, marker="s", color=DISPLAY_PANEL_COLORS[panel], edgecolor="#222222", linewidth=0.35)
        ax.text(0.092, yy, panel, fontsize=8.8, va="center", ha="left")
    y -= row_gap * len(present_panels) + 0.028

    ax.text(0.0, y, "Cell lineage", fontsize=10.2, fontweight="bold", va="top")
    y -= 0.043
    row_gap = min(0.029, 0.52 / max(len(lineage_unique), 1))
    for i, lin in enumerate(lineage_unique):
        yy = y - i * row_gap
        ax.scatter(0.04, yy, s=31, marker="s", color=lineage_cols[lin], edgecolor="#222222", linewidth=0.28)
        ax.text(0.092, yy, lin, fontsize=8.05, va="center", ha="left")

def plot_level4_heatmap(effects: pd.DataFrame, top_up=20, top_down=20) -> None:
    selected = select_level4_up_down_within_parent(effects, top_up=top_up, top_down=top_down)
    effects = effects[effects["celltype_level4"].isin(selected["celltype_level4"])].copy()

    cell_order = selected["celltype_level4"].tolist()
    selected_idx = selected.set_index("celltype_level4")
    parent_map = dict(zip(selected["celltype_level4"], selected["parent_level3"]))
    direction_map = dict(zip(selected["celltype_level4"], selected["selection_direction"]))
    lineage_vals = [parent_map[c] for c in cell_order]
    lineage_unique = list(dict.fromkeys(lineage_vals))
    lineage_cols = lineage_palette(lineage_unique)

    display_panel = {}
    for spec in CONTRAST_SPECS:
        panel = "Oral / periodontal" if spec.panel in {"Oral mucosa", "Periodontal"} else spec.panel
        display_panel.setdefault(spec.display, panel)
    mat = effects.pivot_table(
        index="display_label",
        columns="celltype_level4",
        values="delta_pp_within_parent",
        aggfunc="mean",
    ).reindex(DISPLAY_ORDER, columns=cell_order)
    fdr = effects.pivot_table(
        index="display_label",
        columns="celltype_level4",
        values="FDR_by_contrast",
        aggfunc="min",
    ).reindex(DISPLAY_ORDER, columns=cell_order)
    keep = mat.notna().any(axis=1)
    mat = mat.loc[keep]
    fdr = fdr.loc[keep]
    row_info = pd.DataFrame({"label": mat.index.tolist()})
    row_info["panel"] = row_info["label"].map(lambda x: display_panel.get(x, "Oral mucosa"))

    y_positions = np.arange(len(row_info), dtype=float)
    x_positions = np.arange(len(cell_order), dtype=float)
    panel_boundary_y = [
        float(i) - 0.5
        for i in range(1, len(row_info))
        if row_info.loc[i, "panel"] != row_info.loc[i - 1, "panel"]
    ]
    direction_boundary_x = [
        float(i) - 0.5
        for i in range(1, len(cell_order))
        if direction_map[cell_order[i]] != direction_map[cell_order[i - 1]]
    ]

    finite = mat.to_numpy(dtype=float)
    finite = finite[np.isfinite(finite)]
    vmax = max(5, np.nanpercentile(np.abs(finite), 95)) if finite.size else 5
    vmax = min(vmax, 80)
    cmap = mpl.cm.RdBu_r
    norm = mpl.colors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)

    bar_values = np.array([selected_idx.loc[c, "selection_score_pp"] for c in cell_order], dtype=float)
    bar_colors = [lineage_cols[lin] for lin in lineage_vals]

    n_rows, n_cols = mat.shape
    fig_w = max(15.0, 0.34 * n_cols + 5.7)
    fig_h = max(6.4, 0.41 * n_rows + 2.8)
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(
        nrows=2,
        ncols=4,
        width_ratios=[1, 0.022, 0.038, 0.19],
        height_ratios=[0.28, 1],
        hspace=0.12,
        wspace=0.035,
    )
    ax_top = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[1, 0], sharex=ax_top)
    cax = fig.add_subplot(gs[1, 1])
    ax_gap = fig.add_subplot(gs[:, 2])
    ax_gap.set_axis_off()
    ax_anno = fig.add_subplot(gs[:, 3])

    ax_top.bar(x_positions, bar_values, color=bar_colors, alpha=0.78, width=0.72, linewidth=0)
    for xx in direction_boundary_x:
        ax_top.axvline(xx, color="#3F3F3F", linewidth=1.25)
    if direction_boundary_x:
        split_x = direction_boundary_x[0]
        ax_top.text(
            (0 + split_x) / 2,
            1.02,
            "Increased states",
            transform=ax_top.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color="#333333",
        )
        ax_top.text(
            (split_x + (len(cell_order) - 1)) / 2,
            1.02,
            "Decreased states",
            transform=ax_top.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color="#333333",
        )
    ax_top.set_ylabel("Max |pp|", fontsize=9.4)
    ax_top.tick_params(axis="x", bottom=False, labelbottom=False)
    ax_top.tick_params(axis="y", labelsize=8.3)
    ax_top.spines[["top", "right"]].set_visible(False)

    for yi, rid in zip(y_positions, mat.index):
        for xi, cell in zip(x_positions, cell_order):
            val = mat.loc[rid, cell]
            color = "#F3F3F3" if not np.isfinite(val) else cmap(norm(val))
            ax.add_patch(
                plt.Rectangle(
                    (xi - 0.5, yi - 0.5),
                    1,
                    1,
                    facecolor=color,
                    edgecolor="white",
                    linewidth=0.72,
                )
            )
            star = fdr_stars(fdr.loc[rid, cell])
            if star:
                ax.text(
                    xi,
                    yi,
                    star,
                    ha="center",
                    va="center",
                    fontsize=6.4,
                    fontweight="bold",
                    color="black",
                    path_effects=[pe.withStroke(linewidth=0.75, foreground="white")],
                )

    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(max(y_positions) + 0.5, min(y_positions) - 0.5)
    for yy in panel_boundary_y:
        ax.axhline(yy, color="#565656", linewidth=1.15, zorder=5)
    for xx in direction_boundary_x:
        ax.axvline(xx, color="#3F3F3F", linewidth=1.25, zorder=5)
    ax.set_xticks(x_positions)
    ax.set_xticklabels([clean_cell_label(x) for x in cell_order], rotation=45, ha="right", va="top", fontsize=7.55)
    for tick, lin in zip(ax.get_xticklabels(), lineage_vals):
        tick.set_color(lineage_cols[lin])
        tick.set_fontweight("bold")
        tick.set_rotation_mode("anchor")
        tick.set_horizontalalignment("right")
        tick.set_verticalalignment("top")

    ax.set_yticks(y_positions)
    ax.set_yticklabels(row_info["label"].tolist(), fontsize=9.35)
    for tick, panel in zip(ax.get_yticklabels(), row_info["panel"]):
        tick.set_color(DISPLAY_PANEL_COLORS.get(panel, "#222222"))
        tick.set_fontweight("bold")
    ax.tick_params(length=0)
    ax.set_title("Tissue-matched level4 abundance change", loc="left", fontsize=12.0, fontweight="bold", pad=8)
    for sp in ax.spines.values():
        sp.set_linewidth(0.9)
        sp.set_color("#222222")

    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, cax=cax)
    cb.ax.set_title("Change (pp)", fontsize=8.4, pad=6)
    cb.ax.tick_params(labelsize=7.8)
    draw_level4_annotation_panel(ax_anno, row_info, lineage_unique, lineage_cols)

    out = FIGURES / "level4_tissue_matched_contributionheatmap"
    savefig(fig, out, dpi=500)
    mat.to_csv(RESULTS / f"{out.name}_matrix.tsv", sep="\t")
    selected.to_csv(RESULTS / f"{out.name}_cell_order.tsv", sep="\t", index=False)

def plot_level4_lollipop(summary: pd.DataFrame, top_n=45) -> None:
    work = summary.head(top_n).sort_values("abs_mean_delta_pp", ascending=True).copy()
    y = np.arange(len(work))
    xmax = max(float(work["abs_mean_delta_pp"].max()), 0.1)
    colors = [PANEL_COLORS.get(x.split(" / ")[0], "#777777") for x in work["top_panel_contributors"]]
    sizes = scale_sizes((work["mean_disease_pct"] + work["mean_healthy_pct"]) / 2, 35, 230)
    fig, ax = plt.subplots(figsize=(8.2, max(7.0, 0.25 * len(work) + 1.3)))
    for yi, row, color in zip(y, work.itertuples(index=False), colors):
        ax.hlines(yi, 0, row.abs_mean_delta_pp, color=color, linewidth=2.0, alpha=0.82)
        ax.text(0.015 * xmax, yi + 0.13, row.top_disease_contributors, color=color, fontsize=5.2, ha="left", va="bottom")
    ax.scatter(work["abs_mean_delta_pp"], y, s=sizes, c=colors, edgecolor="#222", linewidth=0.7, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(work["celltype"], fontsize=6.5)
    for tick, direction in zip(ax.get_yticklabels(), work["direction"]):
        tick.set_color("#8F1D1D" if direction == "Increased" else "#174A8B")
        tick.set_fontweight("bold")
    ax.set_xlabel("Mean absolute tissue-matched change (pp)", fontsize=8)
    ax.set_title("Level4 major abundance shifts across tissue-matched diseases", fontsize=10.5, weight="bold")
    ax.set_xlim(0, xmax * 1.2)
    ax.grid(axis="x", color="0.88", linewidth=0.55)
    ax.spines[["top", "right"]].set_visible(False)
    savefig(fig, FIGURES / "celltype_level4_all_disease_tissue_matched_lollipop_top45")

def write_report(design: pd.DataFrame, analysis: pd.DataFrame, summaries: dict[str, pd.DataFrame]) -> None:
    def md_table(df: pd.DataFrame, floatfmt=".3f") -> str:
        if df.empty:
            return "_None_"
        cols = list(df.columns)
        lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
        for _, row in df.iterrows():
            vals = []
            for c in cols:
                v = row[c]
                vals.append(format(float(v), floatfmt) if isinstance(v, (float, np.floating)) and np.isfinite(v) else str(v))
            lines.append("| " + " | ".join(vals) + " |")
        return "\n".join(lines)

    qc = (
        analysis.groupby(["analysis_group_type", "analysis_label", "analysis_ref_group"], observed=True)
        .agg(n_donors=("donor_id", "nunique"), n_samples=("sample_batch", "nunique"), n_cells=("celltype_level3", "size"))
        .reset_index()
        .sort_values(["analysis_group_type", "analysis_ref_group", "analysis_label"])
    )
    qc.to_csv(RESULTS / "all_disease_tissue_matched_analysis_group_qc_after_filters.tsv", sep="\t", index=False)
    lines = [
        "# All-disease tissue-matched abundance analysis",
        "",
        "This analysis includes oral mucosa, periodontal/periapical, OPSCC/tonsil, salivary gland, dental pulp/tooth diseases.",
        "Malignant/tumor epithelial and LowQ states are excluded before abundance testing.",
        "HNSCC contrasts are computed site-specifically for tissue matching, but OSCC site-specific contrasts are displayed as one OSCC disease label and OPSCC contrasts as one OPSCC label using equal contrast weight.",
        "Non-disease control categories are not included as disease contrasts.",
        "",
        "## Contrast design",
        "",
        md_table(design[["contrast_disease_label", "display_label", "panel", "disease", "disease_tissues", "matched_ref_group", "healthy_ref_tissues", "disease_samples", "disease_donors", "healthy_ref_samples", "healthy_ref_donors", "include_analysis"]]),
        "",
        "## Analysis group QC after filtering",
        "",
        md_table(qc),
    ]
    for level, summary in summaries.items():
        lines += [
            "",
            f"## Top {level} abundance shifts",
            "",
            md_table(summary.head(20)[["celltype", "direction", "mean_delta_pp", "abs_mean_delta_pp", "top_disease_contributors", "top_panel_contributors", "contributor_pattern"]]),
        ]
    (OUT / "all_disease_tissue_matched_abundance_summary.md").write_text("\n".join(lines))

def main() -> None:
    setup_plotting()
    meta = clean_meta(pd.read_csv(SAMPLE_META, sep="\t"))
    design, sample_map = build_design(meta)
    obs = read_cell_metadata()
    analysis = build_analysis_cells(obs, sample_map)
    analysis.to_csv(RESULTS / "all_disease_tissue_matched_analysis_cells_metadata.tsv.gz", sep="\t", index=False)
    summaries = {}
    for level in ["celltype_level3", "celltype_level4"]:
        print(f"Processing {level}", flush=True)
        props = complete_donor_proportions(analysis, level)
        effects = build_effects(props, design, level)
        summary = summarize_effects(effects, level)
        summaries[level] = summary
        if level == "celltype_level3":
            plot_level3_square_lollipop(summary, top_n=28)
        else:
            within_parent_effects = build_level4_within_parent_effects(analysis, design)
            plot_level4_heatmap(within_parent_effects, top_up=20, top_down=20)
            plot_level4_lollipop(summary, top_n=45)
    write_report(design, analysis, summaries)
    print("Done:", OUT)

if __name__ == "__main__":
    main()
