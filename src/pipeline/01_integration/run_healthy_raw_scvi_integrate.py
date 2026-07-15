#!/usr/bin/env python
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")

# HOCA — Healthy 7.5k-HVG raw scVI reference model (feeds disease projection).


import pandas as pd
import scanpy as sc

import numpy as np
import scvi

scvi.settings.seed = 0

import gc

os.chdir(f"{HOCA_DATA}/h5ad/healthy_subset/")

import anndata as ad

base_dir = f"{HOCA_DATA}/h5ad/healthy_subset/"

files = [
    "Healthy_muscle_well_annotated.h5ad",
    "Healthy_myeloid_well_annotated.h5ad",
    "Healthy_T_well_annotated.h5ad",
    "Healthy_neural_well_annotated.h5ad",
    "Healthy_B_well_annotated.h5ad",
    "Healthy_endothelium_well_annotated.h5ad",
    "Healthy_mural_well_annotated.h5ad",
    "Healthy_gland_epithelium_well_annotated_clean.h5ad",
    "Healthy_pulp_mesenchyme_well_annotated.h5ad",
    "Healthy_non_gland_epithelium_well_annotated_clean.h5ad",
    "Healthy_non_pulp_mesenchyme_well_annotated_clean.h5ad",
]

adatas = {}
for f in files:
    path = os.path.join(base_dir, f)
    key = f.replace(".h5ad", "")
    adatas[key] = sc.read_h5ad(path)

adata = ad.concat(
    adatas,
    axis=0,
    join="outer",
    merge="same",
    uns_merge="same",
    label=None,          # do not add any obs info
    index_unique=None,   # keep original obs_names
)

print(adata)
print(adata.obs.columns.tolist())
print(adata.var.shape)
print(adata.var.columns.tolist())


print(adata.obs["celltype_state"].value_counts(dropna=False).to_string())

# Cell types to remove
LABELS_TO_REMOVE = [
    "LowQ",
]

# First filter out these cells
adata = adata[~adata.obs["celltype_state"].isin(LABELS_TO_REMOVE)].copy()

# Rename
rename_dict = {
    "Myoepithelial": "Myoepithelial cell",
}

adata.obs["celltype_state"] = adata.obs["celltype_state"].replace(rename_dict)

# If this column is a category, also drop unused categories
if str(adata.obs["celltype_state"].dtype) == "category":
    adata.obs["celltype_state"] = adata.obs["celltype_state"].cat.remove_unused_categories()


# =========================================================
# 0. Set input and output columns
# =========================================================
input_col = "celltype_state"
short_col = "celltype_level4"
detailed_col = "C4_detailed"

# Whether to strictly check that all celltype_state labels are covered by the dictionary
STRICT = True

if input_col not in adata.obs.columns:
    raise KeyError(f"Column not found in adata.obs: {input_col}")

# =========================================================
# 1. Back up original celltype_state
# =========================================================
adata.obs[f"{input_col}_original"] = adata.obs[input_col].astype("string")

# =========================================================
# 2. Clean celltype_state labels
# =========================================================
source_label = (
    adata.obs[input_col]
    .astype("string")
    .str.strip()
    .replace({
        "": pd.NA,
        "NA": pd.NA,
        "N/A": pd.NA,
        "NaN": pd.NA,
        "nan": pd.NA,
        "None": pd.NA,
        "none": pd.NA,
    })
)

# =========================================================
# 3. celltype_level4: short names, for UMAP / dotplot / stacked bar
# =========================================================
c4_short_map = {
    # =====================
    # B cells / Plasma cells
    # =====================
    "Naive B": "Naive B",
    "Class-switch Mem B": "Class-switched mem B",
    "Non-class-switch Mem B": "Unswitched mem B",
    "GC commited Naive B": "GC-committed B",
    "Non-class-switch FCRL4+ Mem B": "FCRL4+ unswitched mem B",
    "Class-switch FCRL4+ Mem B": "FCRL4+ class-switched mem B",
    "DZ_LZ transition": "DZ-to-LZ GC B",
    "LZ_DZ transition": "LZ-to-DZ GC B",
    "LZ_DZ reentry commitment": "LZ-to-DZ re-entry GC B",
    "LZ": "LZ GC B",
    "DZ non proliferative": "Non-cycling DZ GC B",
    "DZ proliferative": "Cycling DZ GC B",
    "MBC-derived PC precursor": "Mem B-derived PC precursor",
    "GC BC-derived PC precursor": "GC B-derived PC precursor",
    "PC": "Plasma cell",
    "Plasmablast": "Plasmablast",
    "IgM+ Plasmablast": "IgM+ plasmablast",

    # =====================
    # T / NK / ILC
    # =====================
    "Naive CD4 T": "Naive CD4 T",
    "Activated naive CD4 T": "Activated naive CD4 T",
    "CM CD8 T": "CM CD8 T",
    "EM CD8 T": "EM CD8 T",
    "Naive CD8 T": "Naive CD8 T",
    "EM cytotoxic CD8 T": "EM cytotoxic CD8 T",
    "Eff cytotoxic CD8 T": "Effector cytotoxic CD8 T",
    "CM pre-Tfh": "CM pre-Tfh",
    "CM non-Tfh": "CM non-Tfh CD4 T",
    "Tfh T:B border": "Tfh T-B border",
    "Mem Tfh": "Memory Tfh",
    "GC-Tfh": "GC Tfh",
    "Tfh_LZ-GC": "LZ-GC Tfh",
    "Tfr": "Tfr",
    "Rest Treg": "Resting Treg",
    "IL32+ Eff Treg": "Effector Treg",
    "T helper": "Helper CD4 T",
    "Trans Mem T": "Transitional memory T",
    "MAIT": "MAIT",
    "γδ T": "γδ T",
    "IFN-responsive T": "IFN-responsive T",
    "DNTT+ Immature T": "DNTT+ immature T",
    "SOX4+ Immature T": "SOX4+ immature T",
    "CD16dim CD56+ NK": "CD16dim CD56+ NK",
    "CD16+ CD56dim NK": "CD16+ CD56dim NK",
    "ILC": "ILC",

    # =====================
    # Myeloid / granulocytes / mast cells
    # =====================
    "Homeostatic neutrophil": "Homeostatic neutrophil",
    "S100A8+ Classic monocyte": "S100A8+ classical monocyte",
    "FCGR3A+ Non-classical monocyte": "FCGR3A+ non-classical monocyte",
    "FOLR2+ Resident macrophage": "FOLR2+ resident macrophage",
    "C3+ Macrophage": "C3+ macrophage",
    "CXCL9+ Macrophage": "CXCL9+ macrophage",
    "SPP1+ Macrophage": "SPP1+ macrophage",
    "CCL2+ Resident macrophage": "CCL2+ resident macrophage",
    "cDC1": "cDC1",
    "cDC2": "cDC2",
    "cDC2A": "cDC2A",
    "DC3": "DC3",
    "CERS6+ migratory DC": "CERS6+ migratory DC",
    "AXL+ SIGLEC6+ DC": "AXL+ SIGLEC6+ DC",
    "aDC2": "Activated DC2",
    "pDC": "pDC",
    "CD207+ Langerhans cell": "CD207+ Langerhans cell",
    "Mast": "Mast cell",
    "Basophil/Eosinophil": "Basophil/eosinophil",
    "Osteoclast": "Osteoclast",

    # =====================
    # Fibroblast / stromal cells
    # =====================
    "Universal fib": "Universal fib",
    "RSPO2+ pulp fib": "RSPO2+ pulp fib",
    "POSTN+ pulp fib": "POSTN+ pulp fib",
    "CD24+ pulp fib": "CD24+ pulp fib",
    "CD44+ pulp fib": "CD44+ pulp fib",
    "Osteogenic-like pulp fib": "Osteogenic-like pulp fib",
    "Stressed-response pulp fib": "Stress-response pulp fib",
    "Peri-epithelial fib": "Peri-epithelial fib",
    "Perivascular fib": "Perivascular fib",
    "WNT16+ fib": "WNT16+ fib",
    "Perineural fib": "Perineural fib",
    "Inflammatory fib": "Inflammatory fib",
    "Stress-responsive fib": "Stress-responsive fib",
    "CXCL6+ fib": "CXCL6+ fib",
    "TNFRSF11B+ fib": "TNFRSF11B+ fib",
    "PRSS35+ fib": "PRSS35+ fib",
    "ASIP+ fib": "ASIP+ fib",
    "CCL21+ FRC-like fib": "CCL21+ FRC-like fib",
    "Antigen-presenting fib": "Antigen-presenting fib",

    # =====================
    # Endothelial / mural cells
    # =====================
    "Venous endo": "Venous endo",
    "IL6+ Venous endo": "IL6+ venous endo",
    "DKK3+ venous endo": "DKK3+ venous endo",
    "THY1+ VenouS endo": "THY1+ venous endo",
    "Arterial endo": "Arterial endo",
    "Pre-capillary endo": "Pre-capillary endo",
    "PDGFD+ Capillary endo": "PDGFD+ capillary endo",
    "CD36+ Capillary endo": "CD36+ capillary endo",
    "GPIHBP1+ Barrier-like capillary endo": "GPIHBP1+ barrier-like capillary endo",
    "Lymph endo": "Lymphatic endo",
    "GJA4+ Low valve lymph endo": "GJA4+ low-valve lymphatic endo",
    "CD24+ Up valve lymph endo": "CD24+ up-valve lymphatic endo",
    "Pericyte": "Pericyte",
    "CCL19+ pericyte": "CCL19+ pericyte",
    "NRXN1+ pericyte": "NRXN1+ pericyte",
    "SPARC+ pericyte": "SPARC+ pericyte",
    "VSMC": "VSMC",

    # =====================
    # Oral / squamous epithelial cells
    # =====================
    "Homeostatic basal cell": "Homeostatic basal epi",
    "KRT23+ Basal cell": "KRT23+ basal epi",
    "LGR4+ Basal cell": "LGR4+ basal epi",
    "CCL2+ basal cell": "CCL2+ basal epi",
    "MHCII+ basal cell": "MHC-II+ basal epi",
    "Cycling basal cell": "Cycling basal epi",
    "KRT14+ Parabasal cell": "KRT14+ parabasal epi",
    "IVL+ suprabasal cell": "IVL+ suprabasal epi",
    "TJP1+ Suprabasal cell": "TJP1+ suprabasal epi",
    "KRT13+ Squamous cell": "KRT13+ squamous epi",
    "KRT36+ Squamous cell": "KRT36+ squamous epi",
    "KRT78+ Keratinized cell": "KRT78+ keratinized epi",
    "KRT14+ Cycling squamous cell": "Cycling KRT14+ squamous epi",
    "KRT14+ basal junctional epithelium": "KRT14+ basal JE cell",
    "SPRR+ Stratified squamous junctional epithelium": "SPRR+ stratified JE cell",
    "CCL20+ epi": "CCL20+ epi",
    "Merkel cell": "Merkel cell",
    "Melanocyte": "Melanocyte",

    # =====================
    # Ductal / glandular epithelial cells
    # =====================
    "Seromucous acinar cell": "Seromucous acinar cell",
    "Serous acinar cell": "Serous acinar cell",
    "MEIS2+ Serous acinar cell": "MEIS2+ serous acinar cell",
    "MUC5B+ TFF3+ Mucous acinar cell": "MUC5B+ TFF3+ mucous acinar cell",
    "MUC5B+ TFF3- Mucous acinar cell": "MUC5B+ TFF3- mucous acinar cell",
    "Intercalated duct cell": "Intercalated duct cell",
    "Striated ductal cell": "Striated duct cell",
    "Luminal excretory ductual cell": "Luminal excretory duct cell",
    "Basal ductal cell": "Basal duct cell",
    "Basal duct progenitor": "Basal duct progenitor",
    "MHC-II+ ductal epithelial": "MHC-II+ ductal epi",
    "Myoepithelial cell": "Myoepithelial cell",
    "Ionocyte": "Ionocyte",
    "Ciliated cell": "Ciliated cell",

    # =====================
    # Neural / muscle / dental hard tissue-related cells
    # =====================
    "Non-myelinating Schwann cell": "Non-myelinating Schwann cell",
    "Myelinating Schwann cell": "Myelinating Schwann cell",
    "GRIA1+ Schwann cell": "GRIA1+ Schwann cell",
    "PPP2R2B+ Neural cell": "PPP2R2B+ neural-like cell",
    "Skeletal muscle satellite cell": "Skeletal muscle satellite cell",
    "Fast skeletal muscle cell": "Fast skeletal muscle cell",
    "Slow skeletal muscle cell": "Slow skeletal muscle cell",
    "Odontoblast": "Odontoblast",
}

# =========================================================
# 4. C4_detailed: full names, for manuscript / supplementary table
# =========================================================
c4_detailed_map = {
    # =====================
    # B cells / Plasma cells
    # =====================
    "Naive B": "Naive B cell",
    "Class-switch Mem B": "Class-switched memory B cell",
    "Non-class-switch Mem B": "Unswitched memory B cell",
    "GC commited Naive B": "GC-committed B cell",
    "Non-class-switch FCRL4+ Mem B": "FCRL4+ unswitched memory B cell",
    "Class-switch FCRL4+ Mem B": "FCRL4+ class-switched memory B cell",
    "DZ_LZ transition": "Dark zone-to-light zone transitional germinal center B cell",
    "LZ_DZ transition": "Light zone-to-dark zone transitional germinal center B cell",
    "LZ_DZ reentry commitment": "Light zone-to-dark zone re-entry germinal center B cell",
    "LZ": "Light zone germinal center B cell",
    "DZ non proliferative": "Non-cycling dark zone germinal center B cell",
    "DZ proliferative": "Cycling dark zone germinal center B cell",
    "MBC-derived PC precursor": "Memory B cell-derived plasma cell precursor",
    "GC BC-derived PC precursor": "Germinal center B cell-derived plasma cell precursor",
    "PC": "Plasma cell",
    "Plasmablast": "Plasmablast",
    "IgM+ Plasmablast": "IgM+ plasmablast",

    # =====================
    # T / NK / ILC
    # =====================
    "Naive CD4 T": "Naive CD4 T cell",
    "Activated naive CD4 T": "Activated naive CD4 T cell",
    "CM CD8 T": "Central memory CD8 T cell",
    "EM CD8 T": "Effector memory CD8 T cell",
    "Naive CD8 T": "Naive CD8 T cell",
    "EM cytotoxic CD8 T": "Effector memory cytotoxic CD8 T cell",
    "Eff cytotoxic CD8 T": "Effector cytotoxic CD8 T cell",
    "CM pre-Tfh": "Central memory pre-follicular helper T cell",
    "CM non-Tfh": "Central memory non-follicular helper CD4 T cell",
    "Tfh T:B border": "Follicular helper T cell at the T-B border",
    "Mem Tfh": "Memory follicular helper T cell",
    "GC-Tfh": "Germinal center follicular helper T cell",
    "Tfh_LZ-GC": "Light zone germinal center follicular helper T cell",
    "Tfr": "Follicular regulatory T cell",
    "Rest Treg": "Resting regulatory T cell",
    "IL32+ Eff Treg": "Effector regulatory T cell",
    "T helper": "Helper CD4 T cell",
    "Trans Mem T": "Transitional memory T cell",
    "MAIT": "Mucosal-associated invariant T cell",
    "γδ T": "Gamma delta T cell",
    "IFN-responsive T": "Interferon-response T cell",
    "DNTT+ Immature T": "DNTT+ immature T cell",
    "SOX4+ Immature T": "SOX4+ immature T cell",
    "CD16dim CD56+ NK": "CD16dim CD56+ natural killer cell",
    "CD16+ CD56dim NK": "CD16+ CD56dim natural killer cell",
    "ILC": "Innate lymphoid cell",

    # =====================
    # Myeloid / granulocytes / mast cells
    # =====================
    "Homeostatic neutrophil": "Homeostatic neutrophil",
    "S100A8+ Classic monocyte": "S100A8+ classical monocyte",
    "FCGR3A+ Non-classical monocyte": "FCGR3A+ non-classical monocyte",
    "FOLR2+ Resident macrophage": "FOLR2+ resident macrophage",
    "C3+ Macrophage": "C3+ macrophage",
    "CXCL9+ Macrophage": "CXCL9+ macrophage",
    "SPP1+ Macrophage": "SPP1+ macrophage",
    "CCL2+ Resident macrophage": "CCL2+ resident macrophage",
    "cDC1": "Conventional dendritic cell type 1",
    "cDC2": "Conventional dendritic cell type 2",
    "cDC2A": "Conventional dendritic cell type 2A",
    "DC3": "Dendritic cell 3",
    "CERS6+ migratory DC": "CERS6+ migratory dendritic cell",
    "AXL+ SIGLEC6+ DC": "AXL+ SIGLEC6+ dendritic cell",
    "aDC2": "Activated dendritic cell type 2",
    "pDC": "Plasmacytoid dendritic cell",
    "CD207+ Langerhans cell": "CD207+ Langerhans cell",
    "Mast": "Mast cell",
    "Basophil/Eosinophil": "Basophil/eosinophil",
    "Osteoclast": "Osteoclast",

    # =====================
    # Fibroblast / stromal cells
    # =====================
    "Universal fib": "Universal fibroblast",
    "RSPO2+ pulp fib": "RSPO2+ pulp fibroblast",
    "POSTN+ pulp fib": "POSTN+ pulp fibroblast",
    "CD24+ pulp fib": "CD24+ pulp fibroblast",
    "CD44+ pulp fib": "CD44+ pulp fibroblast",
    "Osteogenic-like pulp fib": "Osteogenic-like pulp fibroblast",
    "Stressed-response pulp fib": "Stress-responsive pulp fibroblast",
    "Peri-epithelial fib": "Peri-epithelial fibroblast",
    "Perivascular fib": "Perivascular fibroblast",
    "WNT16+ fib": "WNT16+ fibroblast",
    "Perineural fib": "Perineural fibroblast",
    "Inflammatory fib": "Inflammatory fibroblast",
    "Stress-responsive fib": "Stress-responsive fibroblast",
    "CXCL6+ fib": "CXCL6+ fibroblast",
    "TNFRSF11B+ fib": "TNFRSF11B+ fibroblast",
    "PRSS35+ fib": "PRSS35+ fibroblast",
    "ASIP+ fib": "ASIP+ fibroblast",
    "CCL21+ FRC-like fib": "CCL21+ fibroblastic reticular cell-like fibroblast",
    "Antigen-presenting fib": "Antigen-presenting fibroblast",

    # =====================
    # Endothelial / mural cells
    # =====================
    "Venous endo": "Venous endothelial cell",
    "IL6+ Venous endo": "IL6+ venous endothelial cell",
    "DKK3+ venous endo": "DKK3+ venous endo",
    "THY1+ VenouS endo": "THY1+ venous endothelial cell",
    "Arterial endo": "Arterial endothelial cell",
    "Pre-capillary endo": "Pre-capillary endothelial cell",
    "PDGFD+ Capillary endo": "PDGFD+ capillary endothelial cell",
    "CD36+ Capillary endo": "CD36+ capillary endothelial cell",
    "GPIHBP1+ Barrier-like capillary endo": "GPIHBP1+ barrier-like capillary endothelial cell",
    "Lymph endo": "Lymphatic endothelial cell",
    "GJA4+ Low valve lymph endo": "GJA4+ low-valve lymphatic endothelial cell",
    "CD24+ Up valve lymph endo": "CD24+ up-valve lymphatic endothelial cell",
    "Pericyte": "Pericyte",
    "CCL19+ pericyte": "CCL19+ pericyte",
    "NRXN1+ pericyte": "NRXN1+ pericyte",
    "SPARC+ pericyte": "SPARC+ pericyte",
    "VSMC": "Vascular smooth muscle cell",

    # =====================
    # Oral / squamous epithelial cells
    # =====================
    "Homeostatic basal cell": "Homeostatic basal epithelial cell",
    "KRT23+ Basal cell": "KRT23+ basal epithelial cell",
    "LGR4+ Basal cell": "LGR4+ basal epithelial cell",
    "CCL2+ basal cell": "CCL2+ basal epithelial cell",
    "MHCII+ basal cell": "MHC-II+ basal epithelial cell",
    "Cycling basal cell": "Cycling basal epithelial cell",
    "KRT14+ Parabasal cell": "KRT14+ parabasal epithelial cell",
    "IVL+ suprabasal cell": "IVL+ suprabasal epithelial cell",
    "TJP1+ Suprabasal cell": "TJP1+ suprabasal epithelial cell",
    "KRT13+ Squamous cell": "KRT13+ squamous epithelial cell",
    "KRT36+ Squamous cell": "KRT36+ squamous epithelial cell",
    "KRT78+ Keratinized cell": "KRT78+ keratinized epithelial cell",
    "KRT14+ Cycling squamous cell": "Cycling KRT14+ squamous epithelial cell",
    "KRT14+ basal junctional epithelium": "KRT14+ basal junctional epithelial cell",
    "SPRR+ Stratified squamous junctional epithelium": "SPRR+ stratified junctional epithelial cell",
    "CCL20+ epi": "M cell-like epithelial cell",
    "Merkel cell": "Merkel cell",
    "Melanocyte": "Melanocyte",

    # =====================
    # Ductal / glandular epithelial cells
    # =====================
    "Seromucous acinar cell": "Seromucous acinar cell",
    "Serous acinar cell": "Serous acinar cell",
    "MEIS2+ Serous acinar cell": "MEIS2+ serous acinar cell",
    "MUC5B+ TFF3+ Mucous acinar cell": "MUC5B+ TFF3+ mucous acinar cell",
    "MUC5B+ TFF3- Mucous acinar cell": "MUC5B+ TFF3- mucous acinar cell",
    "Intercalated duct cell": "Intercalated ductal epithelial cell",
    "Striated ductal cell": "Striated ductal epithelial cell",
    "Luminal excretory ductual cell": "Luminal excretory ductal epithelial cell",
    "Basal ductal cell": "Basal ductal epithelial cell",
    "Basal duct progenitor": "Basal ductal progenitor cell",
    "MHC-II+ ductal epithelial": "MHC-II+ ductal epithelial cell",
    "Myoepithelial cell": "Myoepithelial cell",
    "Ionocyte": "Ionocyte",
    "Ciliated cell": "Ciliated cell",

    # =====================
    # Neural / muscle / dental hard tissue-related cells
    # =====================
    "Non-myelinating Schwann cell": "Non-myelinating Schwann cell",
    "Myelinating Schwann cell": "Myelinating Schwann cell",
    "GRIA1+ Schwann cell": "GRIA1+ Schwann cell",
    "PPP2R2B+ Neural cell": "PPP2R2B+ neural-like cell",
    "Skeletal muscle satellite cell": "Skeletal muscle satellite cell",
    "Fast skeletal muscle cell": "Fast skeletal muscle cell",
    "Slow skeletal muscle cell": "Slow skeletal muscle cell",
    "Odontoblast": "Odontoblast",
}

# =========================================================
# 5. Check whether the dictionary covers all celltype_state labels
# =========================================================
original_labels = set(source_label.dropna().astype(str).unique())

missing_short = sorted(original_labels - set(c4_short_map.keys()))
missing_detailed = sorted(original_labels - set(c4_detailed_map.keys()))

extra_short = sorted(set(c4_short_map.keys()) - original_labels)
extra_detailed = sorted(set(c4_detailed_map.keys()) - original_labels)

print("Number of unique labels in celltype_state:", len(original_labels))
print("Number of labels in c4_short_map:", len(c4_short_map))
print("Number of labels in c4_detailed_map:", len(c4_detailed_map))

print("\nMissing in c4_short_map:")
print(missing_short)

print("\nMissing in c4_detailed_map:")
print(missing_detailed)

print("\nExtra labels in c4_short_map but not in celltype_state:")
print(extra_short)

print("\nExtra labels in c4_detailed_map but not in celltype_state:")
print(extra_detailed)

if STRICT and (len(missing_short) > 0 or len(missing_detailed) > 0):
    raise ValueError(
        "Some celltype_state labels are not covered by the mapping."
        "Please add these labels to c4_short_map and c4_detailed_map first."
    )

# =========================================================
# 6. Generate celltype_level4 and C4_detailed
# =========================================================
adata.obs[short_col] = source_label.map(c4_short_map)
adata.obs[detailed_col] = source_label.map(c4_detailed_map)

# If STRICT=False, uncovered labels keep their original names to avoid becoming NA
if not STRICT:
    adata.obs[short_col] = adata.obs[short_col].fillna(source_label)
    adata.obs[detailed_col] = adata.obs[detailed_col].fillna(source_label)

# Convert to category
adata.obs[short_col] = adata.obs[short_col].astype("category")
adata.obs[detailed_col] = adata.obs[detailed_col].astype("category")

# =========================================================
# 7. Order categories by original celltype_state abundance
#    so that legend / category order is more stable when plotting
# =========================================================
label_order_original = source_label.value_counts(dropna=True).index.astype(str).tolist()

c4_order = []
c4_detailed_order = []

for x in label_order_original:
    if x in c4_short_map:
        c4_order.append(c4_short_map[x])
    if x in c4_detailed_map:
        c4_detailed_order.append(c4_detailed_map[x])

# Deduplicate while preserving order
c4_order = list(dict.fromkeys(c4_order))
c4_detailed_order = list(dict.fromkeys(c4_detailed_order))

adata.obs[short_col] = adata.obs[short_col].cat.reorder_categories(c4_order, ordered=False)
adata.obs[detailed_col] = adata.obs[detailed_col].cat.reorder_categories(c4_detailed_order, ordered=False)

# =========================================================
# 8. Build an annotation mapping table for inspection and saving
# =========================================================
annotation_table = (
    pd.DataFrame({
        input_col: source_label,
        short_col: adata.obs[short_col].astype("string"),
        detailed_col: adata.obs[detailed_col].astype("string"),
    })
    .drop_duplicates()
)

# Add the number of cells for each original label
counts = source_label.value_counts(dropna=False).rename("n_cells")
annotation_table = annotation_table.merge(
    counts,
    left_on=input_col,
    right_index=True,
    how="left"
)

annotation_table = annotation_table.sort_values("n_cells", ascending=False)

print("\nAnnotation table:")
print(annotation_table.to_string(index=False))

print("\nC4 value counts:")
print(adata.obs[short_col].value_counts(dropna=False))

print("\nC4_detailed value counts:")
print(adata.obs[detailed_col].value_counts(dropna=False))


del adata.obsm
del adata.raw
del adata.uns

gc.collect()


adata.write_h5ad(
    "Healthy_all_merged_well_annotated_filtered.h5ad",
    compression="gzip"
)

adata = sc.read_h5ad('HOCA_normal_raw.h5ad')

adata.X = adata.layers['counts'].copy()

def check_all_batches_integer(
    adata,
    batch_col="sample_batch",
    cells_per_batch=300,
    atol=1e-8,
    random_state=0,
):
    rng = np.random.default_rng(random_state)

    if batch_col not in adata.obs.columns:
        raise ValueError(f"{batch_col} not in adata.obs")

    batches = adata.obs[batch_col].astype(str)
    unique_batches = batches.unique()

    results = []

    for b in unique_batches:
        idx = np.flatnonzero(batches.values == b)

        if len(idx) > cells_per_batch:
            idx = rng.choice(idx, size=cells_per_batch, replace=False)

        X_sub = adata.X[idx]

        if sp.issparse(X_sub):
            vals = X_sub.data
        else:
            vals = np.asarray(X_sub).ravel()

        if vals.size == 0:
            is_int_like = True
        else:
            is_int_like = np.all(np.isclose(vals, np.round(vals), atol=atol))

        results.append({
            "sample_batch": b,
            "n_cells_checked": len(idx),
            "n_values_checked": vals.size,
            "integer_like": bool(is_int_like),
        })

    return pd.DataFrame(results).sort_values("sample_batch").reset_index(drop=True)

import scipy.sparse as sp
res_all = check_all_batches_integer(
    adata,
    batch_col="sample_batch",
    cells_per_batch=2,
    random_state=0
)

print(res_all)
print("\nNon-integer-like batches:")
print(res_all.loc[~res_all["integer_like"], "sample_batch"].tolist())

print(adata.X)


# =========================================================
# 0) basic settings
# =========================================================
source_col = "celltype_state"
exclude_labels = {"LowQ"}   # if present, exclude from the hierarchy

adata.obs[source_col] = adata.obs[source_col].astype(str)

# =========================================================
# 1) Initialize columns
# =========================================================
for col in ["celltype_level1", "celltype_level2", "celltype_level3", "celltype_level4"]:
    adata.obs[col] = pd.NA

valid_mask = ~adata.obs[source_col].isin(exclude_labels)

# =========================================================
# 2) First fix + shorten celltype_level4 naming
#    only change short labels here, do not overwrite original celltype_state
# =========================================================
adata.obs.loc[valid_mask, "celltype_level4"] = (
    adata.obs.loc[valid_mask, source_col]
    .replace(c4_short_map)
    .astype(str)
)

# Only show labels that were actually changed
rename_report = (
    adata.obs[[source_col]]
    .drop_duplicates()
    .rename(columns={source_col: "old"})
)
rename_report["new"] = rename_report["old"].replace(c4_short_map)
rename_report = rename_report[rename_report["old"] != rename_report["new"]].sort_values("old")

print("===== Renamed labels =====")
if rename_report.shape[0] == 0:
    print("No labels were renamed.")
else:
    print(rename_report.to_string(index=False))


# =========================================================
# 0) Basic settings
# =========================================================
c4_col = "celltype_level4"
c3_col = "celltype_level3"
c2_col = "celltype_level2"
c1_col = "celltype_level1"

exclude_labels = {"LowQ", "Unknown", "nan", "None", "NA", "N/A", ""}
min_c3_n = 300

if c4_col not in adata.obs.columns:
    raise KeyError(f"{c4_col} not found in adata.obs. Please generate the new celltype_level4 column first.")

# Read the already-defined new celltype_level4
c4_series = (
    adata.obs[c4_col]
    .astype("string")
    .str.strip()
    .replace({
        "": pd.NA,
        "NA": pd.NA,
        "N/A": pd.NA,
        "NaN": pd.NA,
        "nan": pd.NA,
        "None": pd.NA,
        "none": pd.NA,
    })
)

valid_mask = c4_series.notna() & (~c4_series.isin(exclude_labels))

# Only reinitialize celltype_level1/celltype_level2/celltype_level3, leave celltype_level4 untouched
for col in [c1_col, c2_col, c3_col]:
    adata.obs[col] = pd.NA

# =========================================================
# 1) celltype_level4 -> celltype_level3
#    use the newly defined celltype_level4 short labels here
# =========================================================
c4_to_c3 = {
    # =====================================================
    # B cells / plasma cells
    # =====================================================
    "Naive B": "Naive B",
    "GC-committed B": "Naive B",

    "Class-switched mem B": "Memory B",
    "Unswitched mem B": "Memory B",
    "FCRL4+ unswitched mem B": "Memory B",
    "FCRL4+ class-switched mem B": "Memory B",

    "LZ GC B": "GC B",
    "DZ-to-LZ GC B": "GC B",
    "LZ-to-DZ GC B": "GC B",
    "LZ-to-DZ re-entry GC B": "GC B",
    "Non-cycling DZ GC B": "GC B",
    "Cycling DZ GC B": "GC B",

    "Plasma cell": "Plasma",
    "Plasmablast": "Plasma",
    "IgM+ plasmablast": "Plasma",
    "Mem B-derived PC precursor": "Plasma",
    "GC B-derived PC precursor": "Plasma",

    # =====================================================
    # T cells / NK / ILC
    # =====================================================
    "Naive CD4 T": "CD4 T",
    "Activated naive CD4 T": "CD4 T",
    "CM non-Tfh CD4 T": "CD4 T",
    "Helper CD4 T": "CD4 T",
    "Transitional memory T": "CD4 T",
    "DNTT+ immature T": "CD4 T",
    "SOX4+ immature T": "CD4 T",

    "CM pre-Tfh": "Follicular T",
    "Tfh T-B border": "Follicular T",
    "Memory Tfh": "Follicular T",
    "GC Tfh": "Follicular T",
    "LZ-GC Tfh": "Follicular T",
    "Tfr": "Follicular T",

    "Resting Treg": "Treg",
    "Effector Treg": "Treg",

    "Naive CD8 T": "CD8 T",
    "CM CD8 T": "CD8 T",
    "EM CD8 T": "CD8 T",
    "EM cytotoxic CD8 T": "CD8 T",
    "Effector cytotoxic CD8 T": "CD8 T",
    "IFN-responsive T": "CD8 T",

    "MAIT": "Innate-like T",
    "γδ T": "Innate-like T",

    "CD16dim CD56+ NK": "NK/ILC",
    "CD16+ CD56dim NK": "NK/ILC",
    "ILC": "NK/ILC",

    # =====================================================
    # Myeloid / granulocytes / mast cells
    # =====================================================
    "Homeostatic neutrophil": "Granulocyte",
    "Basophil/eosinophil": "Granulocyte",

    "S100A8+ classical monocyte": "Monocyte",
    "FCGR3A+ non-classical monocyte": "Monocyte",

    "FOLR2+ resident macrophage": "Macrophage",
    "C3+ macrophage": "Macrophage",
    "CXCL9+ macrophage": "Macrophage",
    "SPP1+ macrophage": "Macrophage",
    "CCL2+ resident macrophage": "Macrophage",
    "Osteoclast": "Macrophage",

    "cDC1": "DC",
    "cDC2": "DC",
    "cDC2A": "DC",
    "DC3": "DC",
    "CERS6+ migratory DC": "DC",
    "AXL+ SIGLEC6+ DC": "DC",
    "Activated DC2": "DC",
    "pDC": "DC",
    "CD207+ Langerhans cell": "DC",

    "Mast cell": "Mast",

    # =====================================================
    # Endothelial cells
    # =====================================================
    "Arterial endo": "Arterial endo",
    "Pre-capillary endo": "Arterial endo",

    "Venous endo": "Venous endo",
    "IL6+ venous endo": "Venous endo",
    "DKK3+ venous endo": "Venous endo",
    "THY1+ venous endo": "Venous endo",

    "PDGFD+ capillary endo": "Capillary endo",
    "CD36+ capillary endo": "Capillary endo",
    "GPIHBP1+ barrier-like capillary endo": "Capillary endo",

    "Lymphatic endo": "Lymphatic endo",
    "GJA4+ low-valve lymphatic endo": "Lymphatic endo",
    "CD24+ up-valve lymphatic endo": "Lymphatic endo",

    # =====================================================
    # Mural cells
    # =====================================================
    "Pericyte": "Pericyte",
    "CCL19+ pericyte": "Pericyte",
    "NRXN1+ pericyte": "Pericyte",
    "SPARC+ pericyte": "Pericyte",
    "VSMC": "VSMC",

    # =====================================================
    # Fibroblast / stromal cells
    # =====================================================
    "Universal fib": "Stromal fib",
    "Inflammatory fib": "Stromal fib",
    "Stress-responsive fib": "Stromal fib",
    "Peri-epithelial fib": "Stromal fib",
    "Perivascular fib": "Stromal fib",
    "WNT16+ fib": "Stromal fib",
    "Perineural fib": "Stromal fib",
    "CCL21+ FRC-like fib": "Stromal fib",
    "Antigen-presenting fib": "Stromal fib",

 "CXCL6+ fib": "Stromal fib",
"TNFRSF11B+ fib": "Stromal fib",
"PRSS35+ fib": "Stromal fib",
"ASIP+ fib": "Stromal fib",

    "RSPO2+ pulp fib": "Pulp stroma",
    "POSTN+ pulp fib": "Pulp stroma",
    "CD24+ pulp fib": "Pulp stroma",
    "CD44+ pulp fib": "Pulp stroma",
    "Stress-response pulp fib": "Pulp stroma",
    "Osteogenic-like pulp fib": "Pulp stroma",
    "Odontoblast": "Pulp stroma",

    # =====================================================
    # Glandular / ductal epithelial cells
    # =====================================================
    "Seromucous acinar cell": "Acinar",
    "Serous acinar cell": "Acinar",
    "MEIS2+ serous acinar cell": "Acinar",
    "MUC5B+ TFF3+ mucous acinar cell": "Acinar",
    "MUC5B+ TFF3- mucous acinar cell": "Acinar",

    "Intercalated duct cell": "Ductal",
    "Striated duct cell": "Ductal",
    "Luminal excretory duct cell": "Ductal",
    "Basal duct cell": "Ductal",
    "Basal duct progenitor": "Ductal",
    "MHC-II+ ductal epi": "Ductal",
    "Ionocyte": "Ductal",

    "Myoepithelial cell": "Myoepithelial",

    # =====================================================
    # Oral / squamous epithelial cells
    # =====================================================
    "Homeostatic basal epi": "Basal epi",
    "KRT23+ basal epi": "Basal epi",
    "LGR4+ basal epi": "Basal epi",
    "CCL2+ basal epi": "Basal epi",
    "MHC-II+ basal epi": "Basal epi",
    "Cycling basal epi": "Basal epi",
    "KRT14+ parabasal epi": "Basal epi",

    "IVL+ suprabasal epi": "Suprabasal epi",
    "TJP1+ suprabasal epi": "Suprabasal epi",
    "KRT13+ squamous epi": "Suprabasal epi",
    "KRT36+ squamous epi": "Suprabasal epi",
    "KRT78+ keratinized epi": "Suprabasal epi",
    "Cycling KRT14+ squamous epi": "Suprabasal epi",

    "KRT14+ basal JE cell": "Junctional epi",
    "SPRR+ stratified JE cell": "Junctional epi",

    "CCL20+ epi": "Specialized epi",
    "Merkel cell": "Specialized epi",
    "Ciliated cell": "Specialized epi",

    # =====================================================
    # Neural crest / Schwann / muscle
    # =====================================================
    "Non-myelinating Schwann cell": "Schwann",
    "Myelinating Schwann cell": "Schwann",
    "GRIA1+ Schwann cell": "Schwann",

    "Melanocyte": "Neural",
    "PPP2R2B+ neural-like cell": "Neural",

    "Skeletal muscle satellite cell": "Muscle",
    "Fast skeletal muscle cell": "Muscle",
    "Slow skeletal muscle cell": "Muscle",
}

# =========================================================
# 2) celltype_level3 -> celltype_level2
# =========================================================
c3_to_c2 = {
    # B / plasma
    "Naive B": "B",
    "Memory B": "B",
    "GC B": "B",
    "Plasma": "Plasma",

    # T / NK / ILC
    "CD4 T": "T",
    "Follicular T": "T",
    "Treg": "T",
    "CD8 T": "T",
    "Innate-like T": "T",
    "NK/ILC": "NK/ILC",

    # Myeloid
    "Granulocyte": "Myeloid",
    "Monocyte": "Myeloid",
    "Macrophage": "Myeloid",
    "DC": "Myeloid",
    "Mast": "Myeloid",

    # Endothelial / mural
    "Arterial endo": "Endothelium",
    "Venous endo": "Endothelium",
    "Capillary endo": "Endothelium",
    "Lymphatic endo": "Endothelium",

    "Pericyte": "Mural",
    "VSMC": "Mural",

    # Fibroblast / stromal
    "Stromal fib": "Fibro-stroma",
    "Gingival fib": "Fibro-stroma",
    "Pulp stroma": "Fibro-stroma",

    # Epithelial
    "Acinar": "Epithelial",
    "Ductal": "Epithelial",
    "Myoepithelial": "Epithelial",
    "Basal epi": "Epithelial",
    "Suprabasal epi": "Epithelial",
    "Junctional epi": "Epithelial",
    "Specialized epi": "Epithelial",

    # Neural / muscle
    "Schwann": "Neural",
    "Neural": "Neural",
    "Muscle": "Muscle",
}

# =========================================================
# 3) celltype_level2 -> celltype_level1
# =========================================================
c2_to_c1 = {
    "B": "Immune",
    "Plasma": "Immune",
    "T": "Immune",
    "NK/ILC": "Immune",
    "Myeloid": "Immune",

    "Endothelium": "Non-immune",
    "Mural": "Non-immune",
    "Fibro-stroma": "Non-immune",
    "Epithelial": "Non-immune",
    "Neural": "Non-immune",
    "Muscle": "Non-immune",
}

# =========================================================
# 4) Apply mapping
# =========================================================
adata.obs.loc[valid_mask, c3_col] = c4_series.loc[valid_mask].map(c4_to_c3)
adata.obs.loc[valid_mask, c2_col] = adata.obs.loc[valid_mask, c3_col].map(c3_to_c2)
adata.obs.loc[valid_mask, c1_col] = adata.obs.loc[valid_mask, c2_col].map(c2_to_c1)

# =========================================================
# 5) Check for unmapped labels
# =========================================================
actual_c4 = sorted(set(c4_series.loc[valid_mask].dropna().astype(str).unique()))

unmapped_c4 = sorted(set(actual_c4) - set(c4_to_c3.keys()))
unmapped_c3 = sorted(
    set(adata.obs.loc[valid_mask, c3_col].dropna().astype(str).unique())
    - set(c3_to_c2.keys())
)
unmapped_c2 = sorted(
    set(adata.obs.loc[valid_mask, c2_col].dropna().astype(str).unique())
    - set(c2_to_c1.keys())
)

print("\n===== Mapping check =====")
print("Number of unique celltype_level4 labels:", len(actual_c4))
print("Unmapped celltype_level4 -> celltype_level3:")
print(unmapped_c4)

print("\nUnmapped celltype_level3 -> celltype_level2:")
print(unmapped_c3)

print("\nUnmapped celltype_level2 -> celltype_level1:")
print(unmapped_c2)

failed_rows = adata.obs.loc[
    valid_mask & (
        adata.obs[c3_col].isna()
        | adata.obs[c2_col].isna()
        | adata.obs[c1_col].isna()
    ),
    [c4_col, c3_col, c2_col, c1_col]
].drop_duplicates()

print("\n===== Rows with missing mapping =====")
if failed_rows.shape[0] == 0:
    print("No missing mappings.")
else:
    print(failed_rows.to_string(index=False))
    raise ValueError(
        "Some celltype_level4 labels were not successfully mapped to celltype_level1/celltype_level2/celltype_level3."
        "Please extend c4_to_c3 based on the unmapped labels above."
    )

# =========================================================
# 6) Hierarchy uniqueness check
# =========================================================
c4_c3_check = (
    adata.obs.loc[valid_mask, [c4_col, c3_col]]
    .drop_duplicates()
    .groupby(c4_col)[c3_col]
    .nunique()
)

c3_c2_check = (
    adata.obs.loc[valid_mask, [c3_col, c2_col]]
    .drop_duplicates()
    .groupby(c3_col)[c2_col]
    .nunique()
)

c2_c1_check = (
    adata.obs.loc[valid_mask, [c2_col, c1_col]]
    .drop_duplicates()
    .groupby(c2_col)[c1_col]
    .nunique()
)

print("\n===== Hierarchy consistency =====")

print("Any celltype_level4 mapping to >1 celltype_level3?:", (c4_c3_check > 1).any())
if (c4_c3_check > 1).any():
    print(c4_c3_check[c4_c3_check > 1])

print("Any celltype_level3 mapping to >1 celltype_level2?:", (c3_c2_check > 1).any())
if (c3_c2_check > 1).any():
    print(c3_c2_check[c3_c2_check > 1])

print("Any celltype_level2 mapping to >1 celltype_level1?:", (c2_c1_check > 1).any())
if (c2_c1_check > 1).any():
    print(c2_c1_check[c2_c1_check > 1])

# =========================================================
# 7) Set category order
# =========================================================
c1_order = [
    "Immune",
    "Non-immune",
]

c2_order = [
    "B",
    "Plasma",
    "T",
    "NK/ILC",
    "Myeloid",
    "Endothelium",
    "Mural",
    "Fibro-stroma",
    "Epithelial",
    "Neural",
    "Muscle",
]

c3_order = [
    # immune
    "Naive B",
    "Memory B",
    "GC B",
    "Plasma",
    "CD4 T",
    "Follicular T",
    "Treg",
    "CD8 T",
    "Innate-like T",
    "NK/ILC",
    "Granulocyte",
    "Monocyte",
    "Macrophage",
    "DC",
    "Mast",

    # non-immune
    "Arterial endo",
    "Venous endo",
    "Capillary endo",
    "Lymphatic endo",
    "Pericyte",
    "VSMC",
    "Stromal fib",
    "Gingival fib",
    "Pulp stroma",
    "Acinar",
    "Ductal",
    "Myoepithelial",
    "Basal epi",
    "Suprabasal epi",
    "Junctional epi",
    "Specialized epi",
    "Schwann",
    "Neural",
    "Muscle",
]

# Keep only categories that actually appear, to avoid reorder errors
actual_c1 = [x for x in c1_order if x in set(adata.obs[c1_col].dropna().astype(str))]
actual_c2 = [x for x in c2_order if x in set(adata.obs[c2_col].dropna().astype(str))]
actual_c3 = [x for x in c3_order if x in set(adata.obs[c3_col].dropna().astype(str))]

adata.obs[c1_col] = pd.Categorical(adata.obs[c1_col], categories=actual_c1, ordered=False)
adata.obs[c2_col] = pd.Categorical(adata.obs[c2_col], categories=actual_c2, ordered=False)
adata.obs[c3_col] = pd.Categorical(adata.obs[c3_col], categories=actual_c3, ordered=False)

# Ensure celltype_level4 is also a category, but keep its existing order
adata.obs[c4_col] = adata.obs[c4_col].astype("category")

# =========================================================
# 8) Output statistics
# =========================================================
print("\n===== celltype_level1 counts =====")
print(adata.obs[c1_col].value_counts(dropna=False))

print("\n===== celltype_level2 counts =====")
print(adata.obs[c2_col].value_counts(dropna=False))

print("\n===== celltype_level3 counts =====")
c3_counts = adata.obs[c3_col].value_counts(dropna=False)
print(c3_counts)

print(f"\n===== celltype_level3 classes with n < {min_c3_n} =====")
small_c3 = c3_counts[(c3_counts.index.notna()) & (c3_counts < min_c3_n)]
if len(small_c3) == 0:
    print("No very small celltype_level3 classes remain.")
else:
    print(small_c3)

# =========================================================
# 9) Output full hierarchy paths
# =========================================================
cols_for_path = [c1_col, c2_col, c3_col, c4_col]
if "C4_detailed" in adata.obs.columns:
    cols_for_path.append("C4_detailed")

path_df = (
    adata.obs.loc[valid_mask, cols_for_path]
    .drop_duplicates()
    .sort_values([c1_col, c2_col, c3_col, c4_col])
)

print("\n===== Unique hierarchy paths =====")
print(path_df.to_string(index=False))


adata = adata[~adata.obs['celltype_level4'].isin(['Doub', 'LowQ'])].copy()

del adata.raw

gc.collect()


adata.X = adata.layers['counts'].copy()

ribo_genes = pd.read_table(
    os.path.join(os.environ.get("HOCA_PKG", "."), "resources", "KEGG_RIBOSOME.txt"),
    header=None,
)
adata.var['mt'] = adata.var_names.str.startswith('MT-')  # annotate the group of mitochondrial genes as 'mt'
adata.var['ribo'] = adata.var_names.isin(ribo_genes[0].values)
sc.pp.calculate_qc_metrics(adata, qc_vars=['mt', 'ribo'], percent_top=None, log1p=False, inplace=True)

sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)


cell_cycle_genes = [x.strip() for x in open(os.path.join(os.environ.get("HOCA_PKG", "."), "resources", "regev_lab_cell_cycle_genes.txt"))]
s_genes = cell_cycle_genes[:43]
g2m_genes = cell_cycle_genes[43:]
sc.tl.score_genes_cell_cycle(adata, s_genes=s_genes, g2m_genes=g2m_genes)


gc.collect()


sc.pp.highly_variable_genes(
    adata,
    flavor="seurat_v3",
    batch_key="sample_batch",layer = 'counts',
    n_top_genes=7500,span=0.95,   
    subset=False
)

# Subset to HVGs
train_adata = adata[:, adata.var['highly_variable']].copy()

# Set up data for the scVI model
scvi.model.SCVI.setup_anndata(train_adata,layer = 'counts', batch_key='sample_batch',
                              continuous_covariate_keys=['G2M_score','S_score'])

# Define model parameters
arches_params = {
    "use_layer_norm": "both",
    "use_batch_norm": "both",
    "encode_covariates": True,
    "dropout_rate": 0.1,
    "n_layers": 1,
}

# Initialize and train the model
vae = scvi.model.SCVI(train_adata, n_latent=50, gene_likelihood="nb", **arches_params)
vae.train(
    early_stopping=True,
    train_size=0.9,
    early_stopping_patience=45,
    max_epochs=500, 
    batch_size=9192, 
    limit_train_batches=20
)

# Get the latent representation and store it in adata
adata.obsm['X_scVI'] = vae.get_latent_representation()

train_adata.obsm['X_scVI'] = vae.get_latent_representation()

# Save the model together with the training anndata
vae.save("healthy_HOCA_raw_scvi_model", overwrite=True, save_anndata=True)

# Compute neighbor graph
print("knn graph")
sc.pp.neighbors(adata, use_rep='X_scVI', n_neighbors=15)
# Compute UMAP

print("UMAP")
sc.tl.umap(adata, min_dist=0.7)


sample_col = "sample_batch"
sex_col = "sex_ontology_term"   # existing column, values are male/female/unknown

# human sex marker genes
female_genes = ["XIST"]
male_genes = ["RPS4Y1", "DDX3Y", "EIF1AY", "KDM5D", "UTY"]

female_genes = [g for g in female_genes if g in adata.var_names]
male_genes = [g for g in male_genes if g in adata.var_names]

print("female genes found:", female_genes)
print("male genes found:", male_genes)

def get_expr_matrix(adata, genes):
    X = adata[:, genes].X
    if sp.issparse(X):
        X = X.toarray()
    return X

sample_ids = adata.obs[sample_col].astype(str).values
unique_samples = pd.unique(sample_ids)

# expression matrix
X_f = get_expr_matrix(adata, female_genes) if len(female_genes) > 0 else None
X_m = get_expr_matrix(adata, male_genes) if len(male_genes) > 0 else None

# Clean existing sex information
sex_series = adata.obs[sex_col].astype("string").str.strip().str.lower()
sex_series = sex_series.replace({
    "na": pd.NA,
    "nan": pd.NA,
    "none": pd.NA,
    "": pd.NA
})

# treat unknown as "no available label"
sex_series = sex_series.where(sex_series.isin(["male", "female"]), pd.NA)

obs_sample_str = adata.obs[sample_col].astype(str)

# First aggregate the existing sex labels for each sample
sample_existing_sex = {}
for sid in unique_samples:
    vals = sex_series[obs_sample_str == sid].dropna().unique()

    if len(vals) == 1:
        sample_existing_sex[sid] = vals[0]
    elif len(vals) > 1:
        # same sample has both male and female
        sample_existing_sex[sid] = "unknown"
    else:
        sample_existing_sex[sid] = pd.NA

rows = []
for sid in unique_samples:
    idx = np.where(sample_ids == sid)[0]

    row = {
        "sample_batch": sid,
        "n_cells": len(idx),
        "metadata_sex": sample_existing_sex.get(sid, pd.NA)
    }

    # XIST
    if X_f is not None and X_f.shape[1] > 0:
        xf = X_f[idx, :]
        row["xist_mean"] = xf.mean()
        row["xist_pos_rate"] = (xf > 0).any(axis=1).mean()
    else:
        row["xist_mean"] = np.nan
        row["xist_pos_rate"] = np.nan

    # Y genes
    if X_m is not None and X_m.shape[1] > 0:
        xm = X_m[idx, :]
        row["y_mean"] = xm.mean()
        row["y_pos_rate"] = (xm > 0).any(axis=1).mean()
    else:
        row["y_mean"] = np.nan
        row["y_pos_rate"] = np.nan

    row["sex_score"] = row["y_mean"] - row["xist_mean"]
    rows.append(row)

sample_sex_df = pd.DataFrame(rows)

def infer_sample_sex(row):
    if pd.notna(row["xist_mean"]) and pd.notna(row["y_mean"]):
        if row["xist_mean"] > 0.2 and row["y_mean"] < 0.05:
            return "female"
        elif row["y_mean"] > 0.05 and row["xist_mean"] < 0.2:
            return "male"
        else:
            return "unknown"
    return "unknown"

sample_sex_df["expr_inferred_sex"] = sample_sex_df.apply(infer_sample_sex, axis=1)

# Final sex: prefer metadata, otherwise infer from expression
def get_final_sex(row):
    if pd.notna(row["metadata_sex"]) and row["metadata_sex"] in ["male", "female"]:
        return row["metadata_sex"]
    return row["expr_inferred_sex"]

def get_final_method(row):
    if pd.notna(row["metadata_sex"]) and row["metadata_sex"] in ["male", "female"]:
        return "metadata"
    return "expression_inference"

sample_sex_df["sample_sex"] = sample_sex_df.apply(get_final_sex, axis=1)
sample_sex_df["sample_sex_method"] = sample_sex_df.apply(get_final_method, axis=1)

# Write back to adata.obs
sex_map = dict(zip(sample_sex_df["sample_batch"], sample_sex_df["sample_sex"]))
method_map = dict(zip(sample_sex_df["sample_batch"], sample_sex_df["sample_sex_method"]))

adata.obs["sample_sex"] = adata.obs[sample_col].astype(str).map(sex_map)
adata.obs["sample_sex_method"] = adata.obs[sample_col].astype(str).map(method_map)

import re

# Automatically choose the likely age / developmental-stage column
candidate_cols = [
    "developmental_stage",
    "development_stage",
    "development_stage_age_range",
    "development_stage_ontology_term_id"
]

available_cols = [c for c in candidate_cols if c in adata.obs.columns]
print("Available columns:", available_cols)

for c in available_cols:
    print("\n" + "="*80)
    print(c)
    print(adata.obs[c].value_counts(dropna=False).head(100))


age_col = "development_stage_age_range"

def parse_age_midpoint(x):
    if pd.isna(x):
        return np.nan

    s = str(x).strip().lower()

    if s in ["", "na", "nan", "none", "unknown", "not available", "not applicable"]:
        return np.nan

    # Normalize the separator
    s = s.replace("–", "-").replace("—", "-")
    s = s.replace("years", "").replace("year", "").replace("yrs", "").replace("yr", "").replace("y", "")
    s = s.strip()

    nums = re.findall(r"\d+\.?\d*", s)
    nums = [float(n) for n in nums]

    if len(nums) == 0:
        return np.nan
    elif len(nums) == 1:
        return nums[0]
    else:
        return np.mean(nums[:2])

adata.obs["age_midpoint"] = adata.obs[age_col].apply(parse_age_midpoint)

# Check parsing results
print(
    adata.obs[[age_col, "age_midpoint"]]
    .drop_duplicates()
    .sort_values("age_midpoint")
    .to_string()
)

adata.obs["age_group"] = pd.cut(
    adata.obs["age_midpoint"],
    bins=[0, 20, 30, 40, 50, 60, 70, 120],
    labels=["<20", "20-29", "30-39", "40-49", "50-59", "60-69", "70+"],
    right=False
)

# keep unknown/na separately, can be filtered out later
adata.obs["age_group"] = adata.obs["age_group"].astype("object")
adata.obs.loc[adata.obs["age_midpoint"].isna(), "age_group"] = "unknown"
adata.obs["age_group"] = adata.obs["age_group"].astype("category")

print(adata.obs["age_group"].value_counts(dropna=False))
# The healthy reference the figure and GWAS scripts read.
adata.write_h5ad("healthy_HOCA.h5ad", compression="gzip")

adata.write_h5ad(
    "HOCA_healthy_core_merge.h5ad",
    compression="gzip",
    compression_opts=2,
)

