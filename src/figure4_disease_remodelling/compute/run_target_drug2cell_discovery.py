#!/usr/bin/env python3

"""Curated target-cell Drug2Cell scoring for oral/periodontal and OPSCC cells.

Target-gene expression summaries are computed from the lineage h5ad files after
restricting cells to the tissue-matched oral mucosa, periodontal and OPSCC
oropharyngeal sample map.  Two ChEMBL threshold libraries are scored and
visualised as concentric-bubble and Sankey plots.
"""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


import importlib.util
import json
import time
import urllib.parse
import urllib.request
from collections import OrderedDict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

import sys
_SHARED = next(p / "_shared" for p in Path(__file__).resolve().parents if (p / "_shared").is_dir())
sys.path.insert(0, str(_SHARED))
from h5ad_io import read_obs_col, read_var_names  # noqa: E402

ROOT = Path(f"{HOCA_DATA}")
ANALYSIS_ROOT = Path(f"{HOCA_DATA}/disease_abundance")
NEW_ROOT = ANALYSIS_ROOT / "drug2cell"
OUT_SHARED = NEW_ROOT / "oral_periodontal_opscc_recomputed_inputs"
THRESHOLD_ROOT = (
    ROOT
    / "cell_proportion/miloR_publication_figures"
    / "ChEMBL_drug2cell_expansion/threshold_sensitivity"
)
CHEMBL_API = "https://www.ebi.ac.uk/chembl/api/data"
ORIG_CHEMBL_RESULTS = (
    ROOT
    / "cell_proportion/miloR_publication_figures"
    / "ChEMBL_drug2cell_expansion/results"
)
PLOT_WRAPPER = Path(__file__).resolve().parent / "run_target_drug2cell.py"
SAMPLE_MAP = ANALYSIS_ROOT / "contrast_design/all_disease_tissue_matched_sample_map.tsv"

TIERS = OrderedDict(
    [
        ("mechanism_approved_maxphase4", THRESHOLD_ROOT / "mechanism_approved_maxphase4"),
        ("discovery_expanded_named_activity_pchembl7", THRESHOLD_ROOT / "discovery_expanded_named_activity_pchembl7"),
    ]
)

FOCUS_DISEASE_ORDER = [
    "OSCC",
    "OPSCC",
    "Leukoplakia",
    "OLP",
    "OSF",
    "Pemphigoid",
    "Pemphigus",
    "Gingivitis",
    "Periodontitis",
    "Apical Periodontitis",
]
FOCUS_PANELS = {"Oral mucosa", "Periodontal", "Oropharyngeal"}
STANDARD_TYPES = "IC50,Ki,Kd,EC50"

LINEAGE_H5AD_INPUTS = OrderedDict(
    [
        (
            ROOT / "h5ad/Joint_non_malignant_epi_annotated.h5ad",
            OrderedDict(
                [
                    ("MHC-II+ basal epi", "Epithelial"),
                    ("FSCN1+ activated basal", "Epithelial"),
                ]
            ),
        ),
        (
            ROOT / "h5ad/Joint_non_pulp_fib_annotated.h5ad",
            OrderedDict(
                [
                    ("CXCL6+ fib", "Fibro-stroma"),
                    ("CTHRC1+ myofib", "Fibro-stroma"),
                ]
            ),
        ),
        (
            ROOT / "h5ad/Joint_myeloid_annotated.h5ad",
            OrderedDict([("CXCL9+ macrophage", "Myeloid")]),
        ),
        (
            ROOT / "h5ad/Joint_T_annotated.h5ad",
            OrderedDict(
                [
                    ("EM cytotoxic CD8 T", "T"),
                    ("Exhausted CD8 T", "T"),
                    ("CXCL13+ Tph", "T"),
                    ("γδ T", "T"),
                ]
            ),
        ),
        (
            ROOT / "h5ad/Joint_mural_annotated.h5ad",
            OrderedDict([("SPARC+ pericyte", "Mural")]),
        ),
        (
            ROOT / "h5ad/Joint_endo_annotated.h5ad",
            OrderedDict([("IL6+ venous endo", "Endothelium")]),
        ),
    ]
)
TARGET_LINEAGE = OrderedDict()
for _states in LINEAGE_H5AD_INPUTS.values():
    TARGET_LINEAGE.update(_states)

def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

plotwrap = import_module(PLOT_WRAPPER, "curated_plot_wrapper")


def make_runs(rows: np.ndarray, max_gap: int = 5) -> list[tuple[int, int, int, int]]:
    if len(rows) == 0:
        return []
    breaks = np.flatnonzero(np.diff(rows) > max_gap) + 1
    starts = np.r_[0, breaks]
    ends = np.r_[breaks, len(rows)]
    return [(int(s), int(e), int(rows[s]), int(rows[e - 1]) + 1) for s, e in zip(starts, ends)]


def extract_target_matrix(
    f: h5py.File,
    selected_rows: np.ndarray,
    target_genes: list[str],
    layer: str = "X",
    max_gap: int = 5,
) -> np.ndarray:
    xgrp = f[layer] if layer == "X" else f["layers"][layer]
    indptr = xgrp["indptr"][:]
    indices_ds = xgrp["indices"]
    data_ds = xgrp["data"]
    var_names = read_var_names(f)
    gene_to_idx = {g: i for i, g in enumerate(var_names)}
    target_idx = np.array([gene_to_idx[g] for g in target_genes], dtype=np.int64)
    target_lookup = np.full(len(var_names), -1, dtype=np.int32)
    target_lookup[target_idx] = np.arange(len(target_genes), dtype=np.int32)
    matrix = np.zeros((len(selected_rows), len(target_genes)), dtype=np.float32)
    runs = make_runs(selected_rows, max_gap=max_gap)
    print(f"Reading {len(selected_rows):,} cells x {len(target_genes):,} genes as {len(runs):,} spans.", flush=True)
    for run_i, (sel_start, sel_end, row_start, row_end) in enumerate(runs, start=1):
        ptr0 = int(indptr[row_start])
        ptr1 = int(indptr[row_end])
        idx_seg = indices_ds[ptr0:ptr1]
        dat_seg = data_ds[ptr0:ptr1]
        for out_i in range(sel_start, sel_end):
            row = int(selected_rows[out_i])
            rs = int(indptr[row] - ptr0)
            re_ = int(indptr[row + 1] - ptr0)
            row_idx = idx_seg[rs:re_]
            cols = target_lookup[row_idx]
            hit = cols >= 0
            if np.any(hit):
                matrix[out_i, cols[hit]] = dat_seg[rs:re_][hit]
        if run_i % 1000 == 0 or run_i == len(runs):
            print(f"  processed {run_i:,}/{len(runs):,} spans", flush=True)
    return matrix


def gene_symbol_from_target(target: dict) -> str | None:
    comps = target.get("target_components") or []
    if len(comps) != 1:
        return None
    for syn in comps[0].get("target_component_synonyms") or []:
        if syn.get("syn_type") == "GENE_SYMBOL":
            return str(syn.get("component_synonym"))
    return None


def safe_zscore(values: pd.Series) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce")
    sd = values.std(ddof=0)
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(np.zeros(len(values)), index=values.index)
    return (values - values.mean()) / sd

def build_sample_filter() -> tuple[set[str], pd.DataFrame, pd.DataFrame]:
    sm = pd.read_csv(SAMPLE_MAP, sep="\t")
    disease = sm[
        sm["analysis_group_type"].eq("Disease")
        & sm["display_label"].isin(FOCUS_DISEASE_ORDER)
        & sm["panel"].isin(FOCUS_PANELS)
    ].copy()
    ref_groups = set(disease["analysis_ref_group"].dropna().astype(str))
    healthy = sm[
        sm["analysis_group_type"].eq("Healthy")
        & sm["analysis_label"].isin(ref_groups)
    ].copy()
    selected = pd.concat([disease, healthy], ignore_index=True)
    selected = selected.drop_duplicates("sample_batch").copy()
    selected.to_csv(OUT_SHARED / "oral_periodontal_opscc_selected_sample_map.tsv", sep="\t", index=False)
    return set(selected["sample_batch"].astype(str)), selected, disease

def target_tables() -> dict[str, pd.DataFrame]:
    mech = pd.read_csv(
        TIERS["mechanism_approved_maxphase4"] / "results/chembl_threshold_target_table.tsv",
        sep="\t",
    )
    mech = add_component_expanded_mechanism_rows(mech)
    mech = apply_enhanced_drug_classes(mech)
    discovery_activity = build_pchembl7_named_activity_target_table()
    discovery_union = pd.concat([mech, discovery_activity], ignore_index=True, sort=False)
    discovery_union = discovery_union.drop_duplicates(
        ["molecule_chembl_id", "drug", "target_gene", "action_type"]
    ).reset_index(drop=True)
    discovery_union["confidence"] = discovery_union["confidence"].fillna(
        "Mechanism-approved plus pChEMBL>=7 named ChEMBL activity expansion"
    )
    discovery_union = apply_enhanced_drug_classes(discovery_union)
    out = {
        "mechanism_approved_maxphase4": mech,
        "discovery_expanded_named_activity_pchembl7": discovery_union,
    }
    return out

def enhanced_target_drug_class(targets: tuple[str, ...], action_type: str, drug_name: str) -> str:
    """Assign a broad mechanism bin for approved-drug screening."""
    t = set(map(str, targets))
    name = f"{drug_name} {action_type}".upper()
    if t & {"JAK1", "JAK2", "JAK3", "TYK2"}:
        return "JAK-STAT"
    if t & {"EGFR", "ERBB2", "ERBB3", "ERBB4"}:
        return "EGFR/ERBB"
    if t & {"KDR", "FLT1", "FLT4", "VEGFA", "ANGPT2", "PGF", "PDGFRB", "PDGFRA", "FGFR1", "FGFR2", "FGFR3", "FGFR4"}:
        return "fibrovascular RTK"
    if t & {"PDCD1", "CD274", "PDCD1LG2", "CTLA4", "LAG3", "TIGIT"}:
        return "checkpoint"
    if t & {"TNF", "IL6R", "IL6", "IL17A", "IL17F", "IL23A", "IL12B", "IL4R", "IL5"}:
        return "cytokine"
    if t & {"CCR5", "CCR4", "CXCR4", "CCR2", "CXCR3"}:
        return "chemokine"
    if "KINASE" in name or (action_type in {"INHIBITOR", "BLOCKER"} and t & {"ABL1", "KIT", "FLT3", "CSF1R"}):
        return "kinase/immune"
    if t & {"NR3C1"}:
        return "glucocorticoid receptor"
    if t & {"PPIA", "PPIB", "FKBP1A", "FKBP1B", "MTOR"}:
        return "immunophilin/mTOR axis"
    if t & {"EPAS1", "HIF1A", "EGLN1", "EGLN2", "EGLN3", "VHL"}:
        return "HIF/oxygen-sensing"
    if t & {"PDE5A", "PDE3A", "EDNRA", "EDNRB", "AGTR1", "AGTR2", "ROCK1", "ROCK2", "CALCRL", "RAMP1"}:
        return "vascular tone"
    if t & {"TFPI", "A2M", "SERPING1", "C1S", "C1R", "C5", "F2", "F7", "F9", "F10", "F11", "PLG", "PROC", "PROS1"}:
        return "coagulation/complement"
    if t & {"AHR", "ESR1", "ESR2", "AR", "PPARG", "RARA", "RXRA", "NR1I2", "NR1I3"}:
        return "nuclear receptor/AHR"
    if t & {"EEF2", "TOP1", "TOP2A", "TACSTD2", "TUBB", "TUBA1A", "RRM1"}:
        return "cytotoxic payload/proliferation"
    return "other approved"

def apply_enhanced_drug_classes(target_table: pd.DataFrame) -> pd.DataFrame:
    target_table = target_table.copy()
    grouped_targets = target_table.groupby(["molecule_chembl_id", "drug"], observed=True)["target_gene"].agg(
        lambda x: tuple(sorted(set(map(str, x))))
    )
    class_map = {}
    for key, targets in grouped_targets.items():
        action = ",".join(
            target_table.loc[
                target_table["molecule_chembl_id"].eq(key[0]) & target_table["drug"].eq(key[1]),
                "action_type",
            ]
            .dropna()
            .astype(str)
            .unique()
        )
        class_map[key] = enhanced_target_drug_class(targets, action, key[1])
    target_table["drug_class"] = [
        class_map[(row.molecule_chembl_id, row.drug)] for row in target_table.itertuples()
    ]
    return target_table

def load_jsonl_by_id(path: Path, id_fields: tuple[str, ...]) -> dict[str, dict]:
    cache: dict[str, dict] = {}
    if not path.exists():
        return cache
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            rec = json.loads(line)
            for field in id_fields:
                key = rec.get(field)
                if key:
                    cache[str(key)] = rec
                    break
    return cache

def gene_symbols_from_components(target: dict) -> list[str]:
    genes: set[str] = set()
    for component in target.get("target_components") or []:
        for synonym in component.get("target_component_synonyms") or []:
            if synonym.get("syn_type") == "GENE_SYMBOL" and synonym.get("component_synonym"):
                genes.add(str(synonym["component_synonym"]))
    return sorted(genes)

def add_component_expanded_mechanism_rows(mech: pd.DataFrame) -> pd.DataFrame:
    """Recover approved mechanism targets recorded by ChEMBL as families/complexes.

    Drug2Cell requires gene-level target sets, so approved direct mechanism records
    annotated to human protein families, complexes or selectivity groups are expanded
    to their named human component genes, keeping the same max_phase=4,
    molecular_mechanism=1 and direct_interaction=1 source and the same <=12 target cap.
    """
    raw_path = ORIG_CHEMBL_RESULTS / "chembl_mechanism_max_phase4_raw.tsv"
    target_cache_path = ORIG_CHEMBL_RESULTS / "chembl_target_detail_cache.jsonl"
    molecule_cache_path = ORIG_CHEMBL_RESULTS / "chembl_molecule_detail_cache.jsonl"
    if not raw_path.exists():
        return mech

    raw = pd.read_csv(raw_path, sep="\t", low_memory=False)
    target_cache = load_jsonl_by_id(target_cache_path, ("target_chembl_id",))
    molecule_cache = load_jsonl_by_id(molecule_cache_path, ("molecule_chembl_id",))

    rows: list[dict] = []
    for rec in raw.to_dict("records"):
        tid = str(rec.get("target_chembl_id"))
        target = target_cache.get(tid, {})
        target_type = target.get("target_type")
        if target.get("organism") != "Homo sapiens":
            continue
        if target_type == "SINGLE PROTEIN":
            continue
        if target_type not in {"PROTEIN FAMILY", "PROTEIN COMPLEX", "SELECTIVITY GROUP"}:
            continue
        genes = gene_symbols_from_components(target)
        if not genes:
            continue

        mid = rec.get("parent_molecule_chembl_id") or rec.get("molecule_chembl_id")
        molecule = molecule_cache.get(str(mid), {})
        pref_name = molecule.get("pref_name") or mid
        if not pref_name:
            continue
        for gene in genes:
            rows.append(
                {
                    "drug": str(pref_name).title(),
                    "drug_upper": str(pref_name).upper(),
                    "molecule_chembl_id": mid,
                    "target_gene": gene,
                    "target_chembl_id": tid,
                    "target_pref_name": target.get("pref_name"),
                    "action_type": rec.get("action_type") or "UNKNOWN",
                    "mechanism_of_action": rec.get("mechanism_of_action"),
                    "max_phase": rec.get("max_phase"),
                    "first_approval": molecule.get("first_approval"),
                    "molecule_type": molecule.get("molecule_type"),
                    "therapeutic_flag": molecule.get("therapeutic_flag"),
                    "confidence": "ChEMBL mechanism max_phase4 human family/complex component-expanded",
                }
            )

    if not rows:
        return mech
    expanded = pd.DataFrame(rows).drop_duplicates(
        ["molecule_chembl_id", "drug", "target_gene", "action_type"]
    )
    combined = pd.concat([mech, expanded], ignore_index=True, sort=False).drop_duplicates(
        ["molecule_chembl_id", "drug", "target_gene", "action_type"]
    )

    combined["n_targets_for_drug"] = combined.groupby(
        ["molecule_chembl_id", "drug"], observed=True
    )["target_gene"].transform("nunique")
    combined = combined[combined["n_targets_for_drug"].between(1, 12)].copy()

    added_keys = set(map(tuple, expanded[["molecule_chembl_id", "drug", "target_gene", "action_type"]].to_numpy()))
    retained_keys = set(map(tuple, combined[["molecule_chembl_id", "drug", "target_gene", "action_type"]].to_numpy()))
    audit = expanded.copy()
    audit["retained_after_target_cap"] = [tuple(x) in retained_keys for x in audit[["molecule_chembl_id", "drug", "target_gene", "action_type"]].to_numpy()]
    OUT_SHARED.mkdir(parents=True, exist_ok=True)
    audit.to_csv(OUT_SHARED / "mechanism_approved_component_expanded_added_rows.tsv", sep="\t", index=False)
    pd.DataFrame(
        [
            {
                "base_rows": len(mech),
                "component_expanded_candidate_rows": len(expanded),
                "retained_rows_after_union_and_target_cap": len(combined),
                "added_rows_retained": len(added_keys & retained_keys),
                "unique_drugs_retained": combined["drug"].nunique(),
                "nintedanib_rows_retained": int(combined["drug"].str.contains("Nintedanib", case=False, na=False).sum()),
            }
        ]
    ).to_csv(OUT_SHARED / "mechanism_approved_component_expansion_summary.tsv", sep="\t", index=False)
    return combined

def chembl_get(resource: str, params: dict | None = None, sleep: float = 0.02) -> dict:
    params = params or {}
    query = urllib.parse.urlencode(params, doseq=True)
    url = f"{CHEMBL_API}/{resource}.json"
    if query:
        url = f"{url}?{query}"
    with urllib.request.urlopen(url, timeout=120) as handle:
        out = json.loads(handle.read().decode("utf-8"))
    if sleep:
        time.sleep(sleep)
    return out

def fetch_paginated(resource: str, params: dict, cache_path: Path, key: str, limit: int = 1000) -> list[dict]:
    if cache_path.exists():
        with cache_path.open() as handle:
            return [json.loads(line) for line in handle if line.strip()]
    rows: list[dict] = []
    offset = 0
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w") as out:
        while True:
            page_params = dict(params)
            page_params.update({"limit": limit, "offset": offset})
            payload = chembl_get(resource, page_params, sleep=0.02)
            page_rows = payload.get(key, [])
            for row in page_rows:
                out.write(json.dumps(row) + "\n")
            rows.extend(page_rows)
            meta = payload.get("page_meta", {})
            total = meta.get("total_count")
            print(f"Fetched {resource}: {len(rows):,}/{total if total is not None else '?'}", flush=True)
            if not meta.get("next"):
                break
            offset += limit
    return rows

def load_detail_cache(paths: list[Path], key_field: str) -> dict[str, dict]:
    cache: dict[str, dict] = {}
    for path in paths:
        if not path.exists():
            continue
        with path.open() as handle:
            for line in handle:
                if not line.strip():
                    continue
                rec = json.loads(line)
                key = rec.get(key_field)
                if key:
                    cache[str(key)] = rec
    return cache

def fetch_target_detail_cache(target_ids: list[str], cache_path: Path) -> dict[str, dict]:
    seed_paths = [
        ROOT
        / "cell_proportion/miloR_publication_figures"
        / "ChEMBL_drug2cell_expansion/results/chembl_target_detail_cache.jsonl",
        THRESHOLD_ROOT / "discovery_expanded_named_activity_pchembl7/cache/chembl_target_detail_cache.jsonl",
        cache_path,
    ]
    cache = load_detail_cache(seed_paths, "target_chembl_id")
    missing = [x for x in sorted(set(target_ids)) if x and x not in cache]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if missing:
        print(f"Fetching {len(missing):,} missing ChEMBL target detail records.", flush=True)
    with cache_path.open("a") as out:
        for i, target_id in enumerate(missing, start=1):
            try:
                rec = chembl_get(f"target/{target_id}", sleep=0.02)
                cache[target_id] = rec
                out.write(json.dumps(rec) + "\n")
            except Exception as exc:
                print(f"WARNING failed target/{target_id}: {exc}", flush=True)
            if i % 250 == 0 or i == len(missing):
                print(f"  target details {i:,}/{len(missing):,}", flush=True)
    return cache

def build_pchembl7_named_activity_target_table() -> pd.DataFrame:
    """Build the discovery-tier table at the pChEMBL>=7 potency threshold.

    Rows are kept where the molecule is named, the activity is an exact nM
    IC50/Ki/Kd/EC50, the target is a Homo sapiens SINGLE PROTEIN, and the ChEMBL
    target assignment has confidence_score >= 8.
    """

    cache_dir = OUT_SHARED / "discovery_pchembl7_activity_cache"
    result_path = OUT_SHARED / "discovery_named_activity_pchembl7_target_table.tsv"
    if result_path.exists():
        return pd.read_csv(result_path, sep="\t")

    params = {
        "standard_type__in": STANDARD_TYPES,
        "standard_units": "nM",
        "standard_relation": "=",
        "standard_flag": 1,
        "pchembl_value__gte": 7,
        "confidence_score__gte": 8,
        "target_organism": "Homo sapiens",
        "target_type": "SINGLE PROTEIN",
        "molecule_pref_name__isnull": "false",
    }
    activities = fetch_paginated(
        "activity",
        params,
        cache_dir / "chembl_activity_discovery_named_pchembl7_raw.jsonl",
        "activities",
        limit=1000,
    )
    act = pd.DataFrame(activities)
    act.to_csv(cache_dir / "chembl_activity_discovery_named_pchembl7_raw.tsv.gz", sep="\t", index=False)
    target_ids = sorted(set(act["target_chembl_id"].dropna().astype(str)))
    target_cache = fetch_target_detail_cache(target_ids, cache_dir / "chembl_target_detail_cache.jsonl")

    rows = []
    for rec in act.to_dict("records"):
        tid = str(rec.get("target_chembl_id") or "")
        target = target_cache.get(tid, {})
        gene = gene_symbol_from_target(target)
        if not gene:
            continue
        if target.get("organism") != "Homo sapiens":
            continue
        if target.get("target_type") != "SINGLE PROTEIN":
            continue
        mid = rec.get("parent_molecule_chembl_id") or rec.get("molecule_chembl_id")
        pref = rec.get("molecule_pref_name")
        if not mid or not pref:
            continue
        try:
            standard_value = float(rec.get("standard_value"))
        except Exception:
            standard_value = np.nan
        try:
            pchembl = float(rec.get("pchembl_value"))
        except Exception:
            pchembl = np.nan
        rows.append(
            {
                "drug": str(pref).title(),
                "drug_upper": str(pref).upper(),
                "molecule_chembl_id": str(mid),
                "target_gene": gene,
                "target_chembl_id": tid,
                "target_pref_name": target.get("pref_name") or rec.get("target_pref_name"),
                "action_type": rec.get("action_type") or "BIOACTIVITY",
                "mechanism_of_action": np.nan,
                "max_phase": np.nan,
                "first_approval": np.nan,
                "molecule_type": np.nan,
                "therapeutic_flag": np.nan,
                "standard_type": rec.get("standard_type"),
                "standard_value_nM": standard_value,
                "pchembl_value": pchembl,
                "assay_chembl_id": rec.get("assay_chembl_id"),
                "document_chembl_id": rec.get("document_chembl_id"),
                "confidence_score": rec.get("confidence_score"),
            }
        )
    pair = pd.DataFrame(rows)
    if pair.empty:
        raise RuntimeError("No pChEMBL>=7 discovery activity rows survived parsing.")
    grouped = (
        pair.groupby(
            ["molecule_chembl_id", "drug", "target_gene", "target_chembl_id", "target_pref_name"],
            observed=True,
        )
        .agg(
            drug_upper=("drug_upper", "first"),
            action_type=("action_type", lambda x: ",".join(sorted(set(map(str, x))))),
            max_phase=("max_phase", "first"),
            first_approval=("first_approval", "first"),
            molecule_type=("molecule_type", "first"),
            therapeutic_flag=("therapeutic_flag", "first"),
            standard_type=("standard_type", lambda x: ",".join(sorted(set(map(str, x))))),
            min_standard_value_nM=("standard_value_nM", "min"),
            best_pchembl=("pchembl_value", "max"),
            median_pchembl=("pchembl_value", "median"),
            n_activity_records=("standard_value_nM", "size"),
            n_assays=("assay_chembl_id", "nunique"),
            n_documents=("document_chembl_id", "nunique"),
            confidence_score_min=("confidence_score", "min"),
        )
        .reset_index()
    )
    grouped["n_targets_for_drug"] = grouped.groupby(["molecule_chembl_id", "drug"], observed=True)[
        "target_gene"
    ].transform("nunique")
    grouped["confidence"] = (
        "pChEMBL>=7 named ChEMBL activity expansion: named molecule, "
        "human SINGLE PROTEIN target, confidence_score>=8, exact nM IC50/Ki/Kd/EC50; "
        "no phase, min-evidence or target-count threshold."
    )
    grouped["mechanism_of_action"] = np.nan
    grouped = grouped.sort_values(["drug", "target_gene"]).reset_index(drop=True)
    grouped.to_csv(result_path, sep="\t", index=False)
    return grouped

def summarize_matrix(mat: np.ndarray, obs: pd.DataFrame, target_genes: list[str], group_cols: list[str]) -> pd.DataFrame:
    records = []
    grouped = obs.groupby(group_cols, observed=True, dropna=False).indices
    for key, idx in grouped.items():
        if not isinstance(key, tuple):
            key = (key,)
        idx = np.asarray(idx)
        sub = mat[idx]
        mean = np.asarray(sub.mean(axis=0)).ravel()
        frac = np.asarray((sub > 0).mean(axis=0)).ravel()
        base = dict(zip(group_cols, key))
        for gene, m, f in zip(target_genes, mean, frac):
            rec = dict(base)
            rec.update(
                {
                    "target_gene": gene,
                    "mean_expr": float(m),
                    "fraction_expr": float(f),
                    "n_cells": int(len(idx)),
                }
            )
            records.append(rec)
    return pd.DataFrame(records)

def extract_oral_periodontal_opscc_expression(target_genes: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    OUT_SHARED.mkdir(parents=True, exist_ok=True)
    obs_cache = OUT_SHARED / "oral_periodontal_opscc_target_cell_obs.tsv.gz"
    cell_expr_cache = OUT_SHARED / "target_gene_expression_by_curated_celltype.tsv.gz"
    disease_expr_cache = OUT_SHARED / "target_gene_expression_by_disease_curated_celltype.tsv.gz"
    if obs_cache.exists() and cell_expr_cache.exists() and disease_expr_cache.exists():
        return (
            pd.read_csv(obs_cache, sep="\t"),
            pd.read_csv(cell_expr_cache, sep="\t"),
            pd.read_csv(disease_expr_cache, sep="\t"),
        )

    allowed_samples, sample_meta, _ = build_sample_filter()
    sample_meta_idx = sample_meta.set_index("sample_batch", drop=False)
    obs_parts = []
    cell_expr_parts = []
    disease_expr_parts = []
    target_genes_found: list[str] | None = None

    for h5ad_path, state_to_lineage in LINEAGE_H5AD_INPUTS.items():
        states = list(state_to_lineage)
        print(f"Reading {h5ad_path.name}: {', '.join(states)}", flush=True)
        with h5py.File(h5ad_path, "r") as f:
            var_names = set(read_var_names(f))
            if target_genes_found is None:
                target_genes_found = sorted(g for g in target_genes if g in var_names)
                missing = sorted(set(target_genes) - set(target_genes_found))
                pd.Series(missing, name="missing_target_gene").to_csv(
                    OUT_SHARED / "target_genes_missing_from_lineage_h5ads.tsv",
                    sep="\t",
                    index=False,
                )
                print(
                    f"Target genes retained in lineage h5ads: {len(target_genes_found):,}; missing {len(missing):,}",
                    flush=True,
                )
            obs = pd.DataFrame(
                {
                    "cell_id": read_obs_col(f["obs"], "_index"),
                    "source": read_obs_col(f["obs"], "source"),
                    "dataset_name": read_obs_col(f["obs"], "dataset_name"),
                    "sample_batch": read_obs_col(f["obs"], "sample_batch"),
                    "donor_id": read_obs_col(f["obs"], "donor_id"),
                    "Disease_level4": read_obs_col(f["obs"], "Disease_level4"),
                    "tissue": read_obs_col(f["obs"], "tissue"),
                    "celltype_level3": read_obs_col(f["obs"], "celltype_level3"),
                    "celltype_level4": read_obs_col(f["obs"], "celltype_level4"),
                }
            )
            mask = (
                obs["celltype_level4"].isin(states)
                & obs["sample_batch"].astype(str).isin(allowed_samples)
                & obs["source"].isin(["Disease", "Healthy"])
            )
            if not mask.any():
                continue
            focus_obs = obs.loc[mask].copy()
            focus_obs["lineage"] = focus_obs["celltype_level4"].map(state_to_lineage)
            focus_obs = focus_obs.join(
                sample_meta_idx[
                    [
                        "analysis_group_type",
                        "analysis_label",
                        "analysis_ref_group",
                        "display_label",
                        "panel",
                        "tissue_group_curated",
                    ]
                ],
                on="sample_batch",
                rsuffix="_samplemap",
            )
            selected_rows = np.flatnonzero(mask.to_numpy())
            mat = extract_target_matrix(f, selected_rows, target_genes_found, layer="X", max_gap=5)
            cell_expr_parts.append(
                summarize_matrix(
                    mat,
                    focus_obs.reset_index(drop=True),
                    target_genes_found,
                    ["celltype_level4", "lineage"],
                )
            )
            disease_obs = focus_obs[focus_obs["analysis_group_type"].eq("Disease")].reset_index(drop=True)
            if not disease_obs.empty:
                disease_idx = np.flatnonzero(focus_obs["analysis_group_type"].eq("Disease").to_numpy())
                disease_expr_parts.append(
                    summarize_matrix(
                        mat[disease_idx],
                        disease_obs,
                        target_genes_found,
                        ["display_label", "analysis_label", "celltype_level4", "lineage"],
                    )
                )
            obs_parts.append(focus_obs)
            print(f"  selected {len(focus_obs):,} cells", flush=True)
            del mat

    if target_genes_found is None or not obs_parts:
        raise RuntimeError("No target cells selected for oral/periodontal+OPSCC recomputation.")
    focus_obs_all = pd.concat(obs_parts, ignore_index=True)
    cell_expr = pd.concat(cell_expr_parts, ignore_index=True)
    disease_expr = pd.concat(disease_expr_parts, ignore_index=True)
    focus_obs_all.to_csv(obs_cache, sep="\t", index=False)
    cell_expr.to_csv(cell_expr_cache, sep="\t", index=False)
    disease_expr.to_csv(disease_expr_cache, sep="\t", index=False)
    counts = (
        focus_obs_all.groupby(["celltype_level4", "lineage", "analysis_group_type", "display_label"], observed=True)
        .size()
        .reset_index(name="n_cells")
    )
    counts.to_csv(OUT_SHARED / "selected_target_cell_counts_by_group.tsv", sep="\t", index=False)
    return focus_obs_all, cell_expr, disease_expr

def score_from_expression(
    tier_name: str,
    target_table: pd.DataFrame,
    cell_expr: pd.DataFrame,
    disease_expr: pd.DataFrame,
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    results = out_dir / "results"
    results.mkdir(parents=True, exist_ok=True)
    target_table = target_table[target_table["target_gene"].isin(cell_expr["target_gene"].unique())].copy()
    target_table.to_csv(results / "chembl_threshold_target_table_in_h5ad.tsv", sep="\t", index=False)
    drug_meta = (
        target_table.groupby("drug", observed=True)
        .agg(
            drug_class=("drug_class", lambda x: x.mode().iloc[0] if not x.mode().empty else x.iloc[0]),
            confidence=("confidence", "first"),
            molecule_chembl_id=("molecule_chembl_id", "first"),
            targets=("target_gene", lambda x: ",".join(sorted(set(map(str, x))))),
            n_targets=("target_gene", "nunique"),
            action_type=("action_type", lambda x: ",".join(sorted(set(map(str, x))))),
        )
        .reset_index()
    )

    def score_table(expr: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
        merged = expr.merge(target_table[["drug", "target_gene"]], on="target_gene", how="inner")
        score = (
            merged.groupby(group_cols + ["drug"], observed=True)
            .agg(
                mean_score=("mean_expr", "mean"),
                median_target_mean_expr=("mean_expr", "median"),
                max_target_fraction=("fraction_expr", "max"),
                mean_target_fraction=("fraction_expr", "mean"),
                n_detected_target_genes=("target_gene", "nunique"),
            )
            .reset_index()
        )
        return score.merge(drug_meta, on="drug", how="left")

    cell_scores = score_table(cell_expr, ["celltype_level4", "lineage"])
    cell_scores["drug_score_z_across_focus_states"] = (
        cell_scores.groupby("drug", group_keys=False)["mean_score"].apply(safe_zscore)
    )
    cell_scores.to_csv(results / "chembl_drug2cell_celltype_scores.tsv", sep="\t", index=False)

    disease_scores = score_table(
        disease_expr,
        ["display_label", "analysis_label", "celltype_level4", "lineage"],
    )
    disease_scores["tier"] = tier_name
    disease_scores.to_csv(results / "chembl_drug2cell_disease_celltype_scores.tsv", sep="\t", index=False)

    target_expr = cell_expr.merge(target_table, on="target_gene", how="inner")
    target_expr.to_csv(results / "chembl_target_gene_expression_by_focus_celltype.tsv", sep="\t", index=False)
    return cell_scores, disease_scores, target_expr

def run_plotting(tier_name: str, source_tier_dir: Path, out_dir: Path) -> None:
    availability = plotwrap.availability_table(tier_name, out_dir, out_dir / "results")
    mod = plotwrap.import_reference_module()
    plotwrap.patch_reference_module(mod, tier_name, out_dir, out_dir)
    mod.setup()
    raw, dcell, cdrug = mod.prepare_flow(top_n_axes=4, max_drug_axes_factor=None, top_n_diseases_per_cell=None)
    raw.to_csv(out_dir / "results/curated_target_cells_raw_flow_table.tsv", sep="\t", index=False)
    dcell.to_csv(out_dir / "results/curated_target_cells_disease_cell_edges.tsv", sep="\t", index=False)
    cdrug.to_csv(out_dir / "results/curated_target_cells_cell_drug_axis_edges.tsv", sep="\t", index=False)
    mod.plot_bubble_concentric(raw, cdrug)
    mod.plot_sankey(dcell, cdrug)
    plotwrap.write_readme(tier_name, out_dir, out_dir, availability)
    readme = out_dir / "README_curated_target_drug2cell.md"
    with readme.open("a") as handle:
        handle.write(
            "\n## Recomputed Score Source\n\n"
            "Drug2Cell score tables in this folder were recomputed from lineage h5ad "
            "target-gene expression after restricting cells to oral mucosa, "
            "periodontal and OPSCC oropharyngeal sample-map entries plus matched "
            "healthy references.\n\n"
            f"- Source ChEMBL threshold table: `{source_tier_dir / 'results/chembl_threshold_target_table.tsv'}`\n"
            f"- Recompute script: `{Path(__file__)}`\n"
            f"- Shared recomputed expression cache: `{OUT_SHARED}`\n"
        )

def main() -> None:
    for p in [NEW_ROOT, OUT_SHARED]:
        p.mkdir(parents=True, exist_ok=True)
    tables = target_tables()
    union_targets = sorted(set().union(*[set(tab["target_gene"].dropna().astype(str)) for tab in tables.values()]))
    obs, cell_expr, disease_expr = extract_oral_periodontal_opscc_expression(union_targets)
    summary_rows = []
    for tier_name, tier_dir in TIERS.items():
        out_dir = NEW_ROOT / tier_name
        for sub in ["figures", "results", "logs"]:
            (out_dir / sub).mkdir(parents=True, exist_ok=True)
        cell_scores, disease_scores, target_expr = score_from_expression(
            tier_name, tables[tier_name], cell_expr, disease_expr, out_dir
        )
        run_plotting(tier_name, tier_dir, out_dir)
        summary_rows.append(
            {
                "tier": tier_name,
                "n_selected_cells": int(len(obs)),
                "n_celltypes_scored": int(cell_scores["celltype_level4"].nunique()),
                "n_drugs_scored": int(cell_scores["drug"].nunique()),
                "n_target_genes_in_h5ad": int(target_expr["target_gene"].nunique()),
                "score_source": "recomputed_from_oral_periodontal_OPSCC_lineage_h5ads",
            }
        )
        (out_dir / "logs/recompute_oral_periodontal_opscc_drug2cell.log").write_text(
            "\n".join(
                [
                    f"Tier: {tier_name}",
                    "Scores recomputed from lineage h5ad target-gene expression.",
                    "Sample filter: oral mucosa + periodontal disease contrasts and OPSCC oropharyngeal mucosa, with matched oral/periodontal/oropharyngeal healthy references.",
                    f"Selected target cells: {', '.join(TARGET_LINEAGE.keys())}",
                    f"Selected cells: {len(obs):,}",
                    f"Drugs scored: {cell_scores['drug'].nunique():,}",
                    f"Target genes scored: {target_expr['target_gene'].nunique():,}",
                ]
            )
            + "\n"
        )

    pd.DataFrame(summary_rows).to_csv(
        NEW_ROOT / "oral_periodontal_opscc_recomputed_summary.tsv",
        sep="\t",
        index=False,
    )
    (NEW_ROOT / "README.md").write_text(
        "\n".join(
            [
                "# Drug2Cell curated target analysis",
                "",
                "This version recomputes curated target-cell Drug2Cell scores from lineage h5ad expression.",
                "",
                "Cell input is restricted to tissue-matched oral mucosa, periodontal and OPSCC oropharyngeal samples plus their matched healthy references.",
                "",
                "Threshold folders:",
                "- `mechanism_approved_maxphase4`",
                "- `discovery_expanded_named_activity_pchembl7`",
                "",
                "Primary figures in each folder:",
                "- `figures/Drug2Cell_curated_target_cells_concentricEvidence.pdf`",
                "- `figures/Drug2Cell_curated_target_cells_sankey.pdf`",
                "",
                f"Recompute script: `{Path(__file__)}`",
            ]
        )
    )

if __name__ == "__main__":
    main()
