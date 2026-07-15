#!/usr/bin/env python3

"""Export joint healthy+disease lineage UMAP and marker dotplot components.

Points are rasterized at 1200 dpi in the UMAP PDFs, while labels/connectors
remain vector text. Dotplots are vector PDFs. The marker candidates come from
the precomputed top50 exclusive marker tables, then are selected with
lineage-aware biological preferences and healthy-reference marker reuse where
possible.
"""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path
import colorsys
import re
import sys

import anndata as ad
import matplotlib as mpl

mpl.use("Agg")
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib import font_manager
import numpy as np
import pandas as pd
import scipy.sparse as sp
from adjustText import adjust_text

_SRC = next(p for p in Path(__file__).resolve().parents if (p / "_shared").is_dir())
_ED3 = _SRC / "extended_data" / "ed3_lineage_umaps"
sys.path.insert(0, str(_ED3))
sys.path.insert(0, str(_ED3 / "compute"))
import ed3abcdefghi_healthy_lineage_dotplot_mosaic as healthy_style  # noqa: E402
_SHARED = next(p / "_shared" for p in Path(__file__).resolve().parents if (p / "_shared").is_dir())
sys.path.insert(0, str(_SHARED))
from plot_lineage_umaps_cns import transform_umap_to_square  # noqa: E402

ROOT = Path(f"{HOCA_DATA}/h5ad")
OUT = ROOT / "joint_lineage_annotation_components"
UMAP_DIR = OUT / "umap"
DOT_DIR = OUT / "dotplots"
TABLE_DIR = OUT / "tables"
for d in [OUT, UMAP_DIR, DOT_DIR, TABLE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

for _font_path in [
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf",
]:
    if Path(_font_path).exists():
        font_manager.fontManager.addfont(_font_path)

mpl.rcParams["font.family"] = "Liberation Sans"
mpl.rcParams["font.sans-serif"] = ["Liberation Sans", "Arial", "DejaVu Sans"]

RASTER_DPI = 1200
LABEL_FONT = 6.2
LABEL_STROKE = 1.02
DOT_FONT = 5.5
POINT_SCALE = 0.82
LOWQ_RE = re.compile(r"(lowq|low\s*q|lowq_r2|doublet|doulet)", re.I)
NUMERIC_CLUSTER_RE = re.compile(r"^\s*\d+\s*,\s*\d+\s*$")
HEALTHY_PALETTE_TABLE = ROOT / "lineage_umap_square_cns/tables/lineage_square_cns_umap_palette.tsv"

LINEAGES = [
    {
        "letter": "A",
        "lineage": "Non-gland epithelium",
        "h5ad": ROOT / "non_gland_epi_combined_scVI/Joint_non_gland_epi_combined_malignant_non_malignant.h5ad",
        "top50": ROOT / "non_gland_epi_combined_scVI/tables/Joint_non_gland_epi_combined_Annotated_exclusive_top50.tsv",
        "label_col": "Annotated",
        "top_k": 3,
        "side_in": 2.45,
        "family_color": "#4AAE79",
    },
    {
        "letter": "B",
        "lineage": "T / NK / ILC",
        "h5ad": ROOT / "disease_lineages_plotting/Joint_T_annotated.h5ad",
        "top50": ROOT / "lineage_exclusive_markers/tables/Joint_T_annotated_Annotated_exclusive_top50.tsv",
        "label_col": "Annotated",
        "top_k": 2,
        "side_in": 2.71,
        "family_color": "#7B62B3",
    },
    {
        "letter": "C",
        "lineage": "Mural",
        "h5ad": ROOT / "disease_lineages_plotting/Joint_mural_annotated.h5ad",
        "top50": ROOT / "lineage_exclusive_markers/tables/Joint_mural_annotated_Annotated_exclusive_top50.tsv",
        "label_col": "Annotated",
        "top_k": 3,
        "side_in": 2.10,
        "family_color": "#8F7AAE",
    },
    {
        "letter": "D",
        "lineage": "Myeloid",
        "h5ad": ROOT / "disease_lineages_plotting/Joint_myeloid_annotated.h5ad",
        "top50": ROOT / "lineage_exclusive_markers/tables/Joint_myeloid_annotated_Annotated_exclusive_top50.tsv",
        "label_col": "Annotated",
        "top_k": 1,
        "side_in": 2.71,
        "family_color": "#C45A55",
    },
    {
        "letter": "E",
        "lineage": "Neural",
        "h5ad": ROOT / "disease_lineages_plotting/Joint_neural_annotated.h5ad",
        "top50": ROOT / "lineage_exclusive_markers/tables/Joint_neural_annotated_Annotated_exclusive_top50.tsv",
        "label_col": "Annotated",
        "top_k": 3,
        "side_in": 2.10,
        "family_color": "#5F73A8",
    },
    {
        "letter": "F",
        "lineage": "B / plasma",
        "h5ad": ROOT / "disease_lineages_plotting/Joint_B_annotated.h5ad",
        "top50": ROOT / "lineage_exclusive_markers/tables/Joint_B_annotated_Annotated_exclusive_top50.tsv",
        "label_col": "Annotated",
        "top_k": 1,
        "side_in": 2.56,
        "family_color": "#5077B8",
    },
    {
        "letter": "G",
        "lineage": "Muscle",
        "h5ad": ROOT / "disease_lineages_plotting/Joint_muscle_annotated.h5ad",
        "top50": ROOT / "lineage_exclusive_markers/tables/Joint_muscle_annotated_Annotated_exclusive_top50.tsv",
        "label_col": "Annotated",
        "top_k": 3,
        "side_in": 2.10,
        "family_color": "#8EA34E",
    },
    {
        "letter": "H",
        "lineage": "Gland epithelium",
        "h5ad": ROOT / "disease_lineages_plotting/Joint_gland_epi_annotated.h5ad",
        "top50": ROOT / "lineage_exclusive_markers/tables/Joint_gland_epi_annotated_Annotated_exclusive_top50.tsv",
        "label_col": "Annotated",
        "top_k": 1,
        "side_in": 2.17,
        "family_color": "#5A9E8C",
    },
    {
        "letter": "I",
        "lineage": "Endothelial",
        "h5ad": ROOT / "disease_lineages_plotting/Joint_endo_annotated.h5ad",
        "top50": ROOT / "lineage_exclusive_markers/tables/Joint_endo_annotated_Annotated_exclusive_top50.tsv",
        "label_col": "Annotated",
        "top_k": 1,
        "side_in": 1.65,
        "family_color": "#4AA6B5",
    },
]

LINEAGE_MARKERS = {
    "Non-gland epithelium": {
        "Malignant basal": ["CDKN2C", "TCF19", "NEFH"],
        "KRT14+ parabasal": ["KRT14", "KRT5", "CRIP2"],
        "KRT14+ cycling squamous": ["KRT14", "MAGEA4", "BIRC5"],
        "IVL+ suprabasal": ["IVL", "WNK4", "CRYGS"],
        "KRT14+ malignant squamous": ["KRT14", "PRR9", "KRT79"],
        "Homeostatic basal": ["CCBE1"],
        "KRT13+ squamous": ["KRT13"],
        "MUC1+ malignant squamous": ["MUC1", "AQP5", "PTPRH"],
        "AKR+ malignant basal": ["NR0B1", "SOST", "FGF19"],
        "GPNMB+ malignant squamous": ["GPNMB", "PAGE2", "LINC00221"],
        "CCL2+ basal": ["CCL2", "ADAMTS1", "IFITM1"],
        "IFN-responsive basal": ["IFIT1", "IFIT3", "CXCL9"],
        "FSCN1+ activated basal": ["FSCN1", "PROB1"],
        "LGR4+ basal": ["LGR4", "TRAF1", "ARHGAP31"],
        "Cycling basal": ["MKI67", "CDKN3", "PTTG1"],
        "HES6+ neural-like epi": ["HES6", "TRPM5", "PRAC1"],
        "SPRR+ stratified JE cell": ["ODAPH", "PRAP1", "HAS1"],
        "KRT23+ basal": ["KRT23", "CORIN", "KLHL14"],
        "TJP1+ suprabasal": ["TJP1", "CYP2C19", "CYP2C9"],
        "MHC-II+ basal": ["HLA-DRA", "CTSK", "SRPX"],
        "VEGFA+ angiogenic malignant squamous": ["VEGFA", "STC2", "SLAMF9"],
        "AKR+ squamous": ["FGFBP2", "CT83", "ESRG"],
        "KRT36+ squamous": ["KRT36", "KRT3"],
        "KRT4+ differentiated squamous": ["KRT4", "KRT13", "CALML5"],
        "CFH+ inflammatory JE cell": ["CR1", "HSD11B1-AS1"],
        "KRT78+ keratinized": ["KRT78", "SPRR2B", "SERPINB12"],
        "Ciliated cell": ["LRRC74B", "CCDC180", "CCDC13"],
        "CCL20+ epi": ["LGI2", "CLDN10", "BEST2"],
        "Merkel cell": ["ASCL3", "GPRC6A", "ATP6V1G3"],
    },
    "T / NK / ILC": {
        "EM CD8 T": ["TNFSF9", "CRTAM"],
        "CM CD8 T": ["IER5L", "CITED2"],
        "IL32+ eff Treg": ["FOXP3", "IL32"],
        "pre-Tfh": ["LINC00402"],
        "Trans mem T": ["KDSR", "GLIPR1"],
        "EM cytotoxic CD8 T": ["AC243829.1"],
        "Exhausted CD8 T": ["ENTPD1", "CD101"],
        "Naive CD4 T": ["AK5", "CSGALNACT1"],
        "CM CD4 T": ["S1PR1", "LPAR6"],
        "GC Tfh": ["PTPN14", "WNK2"],
        "CD16dim CD56+ NK": ["NCAM1", "KLHL23"],
        "Tfr": ["IL10", "ADTRP"],
        "Resting Treg": ["RBMS3", "TAFA2"],
        "Naive CD8 T": ["PTPRK", "ROBO1"],
        "Border Tfh": ["ITGAL", "PTPN13"],
        "CXCL13+ Tph": ["CXCL13", "NMB"],
        "IFN-responsive T": ["IFIT1", "RSAD2"],
        "CD16+ CD56dim NK": ["PTGDS", "KIR2DL1"],
        "gd T": ["TRDV1", "KLRC4"],
        "MAIT": ["TRAV1-2", "SLC4A10"],
        "Eff cytotoxic CD8 T": ["GZMH", "KLRG1"],
        "ILC": ["KIT", "NCR2"],
        "Mem Tfh": ["DTX1", "MEOX1"],
        "Activated naive CD4 T": ["LINC01115", "ARL4D"],
        "Helper T": ["IL13", "IL17A"],
        "LZ-GC Tfh": ["RMRP", "PDCD1"],
    },
    "Mural": {
        "VSMC": ["DES", "GPR20", "HRH2"],
        "Pericyte": ["DACH1", "FRMD3", "GALNT14"],
        "CCL19+ pericyte": ["CXCL12", "CCL21", "CCL19"],
        "SPARC+ pericyte": ["SPARC", "LAMB3", "MMP11"],
        "NRXN1+ pericyte": ["PI16", "CILP", "GDF10"],
    },
    "Neural": {
        "Non-myelinating Schwann cell": ["AQP1", "KITLG", "A2M"],
        "Myelinating Schwann cell": ["MAG", "PRX", "SLC36A2"],
        "Melanocyte": ["TYRP1", "IRF4", "SLCO4A1-AS1"],
        "GRIA1+ Schwann cell": ["GRIA1", "THBS2", "AGT"],
        "PPP2R2B+ Neural cell": ["PPP2R2B", "CALB2", "PLPP4"],
    },
    "Muscle": {
        "Skeletal muscle satellite cell": ["MYF5", "PAX7", "FGFR4"],
        "Slow skeletal muscle cell": ["MYH7", "MYL3", "TMOD4"],
        "Fast skeletal muscle cell": ["CALML6", "TPM1", "ATP2A1"],
    },
    "Gland epithelium": {
        "Seromucous acinar": ["CABS1"],
        "MUC5B+TFF3+ mucous acinar": ["MUC5B"],
        "Serous acinar": ["AMY2A"],
        "MEIS2+ serous acinar": ["MEIS2"],
        "CYB5R2+ Seromucous acinar": ["CYB5R2"],
        "Ionocyte": ["FOXI1"],
        "Striated duct": ["SLC5A5"],
        "Myoepithelial": ["CNN1"],
        "Luminal excretory duct": ["KLK7"],
        "Intercalated duct": ["DMBT1"],
        "Basal duct": ["ALDH3A1"],
        "MUC5B+TFF3- mucous acinar": ["MUC5B"],
        "PA myoepithelial-like": ["PLP1"],
        "PA neural-like": ["NCAM1"],
        "PA neural-like stroma": ["SCG3"],
        "PA myxoid": ["STMN2"],
        "PA chondroid": ["GDF10"],
        "ACC myoepithelial-like": ["SOX14"],
        "ACC duct-like": ["BMP6"],
        "ACC basal-myoepithelial": ["POU3F2"],
        "MHC-II+ ductal epi": ["HLA-DRB5"],
        "PA sebaceous-like": ["HSD3B1"],
    },
    "B / plasma": {
        "Naive B": ["ZBTB16"],
        "Switched Mem B": ["NR4A2"],
        "PC": ["MUC7"],
        "Unswitched Mem B": ["MNDA"],
        "DZ-LZ transition": ["DBNDD1"],
        "GC-committed Naive B": ["LILRA4"],
        "Unswitched FCRL4+ Mem B": ["FCRL4"],
        "LZ": ["GADD45G"],
        "DZ proliferative": ["PPP1R12A-AS1"],
        "LZ-DZ reentry": ["E2F7"],
        "DZ non-proliferative": ["SMAD1"],
        "Switched FCRL4+ Mem B": ["FCRL4"],
        "GC-PC precursor": ["LINC00658"],
        "LZ-DZ transition": ["GCAT"],
        "Plasmablast": ["HPGD"],
        "MBC-PC precursor": ["IGLC3"],
        "IgM+ plasmablast": ["IGHM"],
    },
    "Myeloid": {
        "FOLR2+ resident macro": ["FOLR2"],
        "cDC2": ["CLEC10A"],
        "SPP1+ macro": ["SPP1"],
        "Mast": ["TPSD1"],
        "CXCL9+ macro": ["CXCL9"],
        "IL1RN+ inflammatory monocyte": ["IL1RN"],
        "pDC": ["PTCRA"],
        "Homeostatic neutrophil": ["SIGLEC5"],
        "S100A8+ monocyte": ["S100A8"],
        "C3+ macro": ["C3"],
        "SOCS3+ neutrophil": ["SOCS3"],
        "cDC1": ["XCR1"],
        "CERS6+ migDC": ["CERS6"],
        "DC3": ["CCR2"],
        "VEGFA+ neutrophil": ["VEGFA"],
        "CCL2+ activated macro": ["CCL2"],
        "AXL+ SIGLEC6+ DC": ["AXL"],
        "Langerhans cell": ["CD207"],
        "FCGR3A+ monocyte": ["FCGR3A"],
        "cDC2A": ["CIB3"],
        "Osteoclast": ["ITGA2"],
        "aDC2": ["PRDM16"],
        "Baso/Eos": ["CLC"],
    },
    "Endothelial": {
        "Venous endo": ["CCL14"],
        "Arterial endo": ["GJA5"],
        "Cap endo": ["EDIL3"],
        "PDGFD+ cap endo": ["PDGFD"],
        "Lymphatic endo": ["STAB2"],
        "THY1+ venous endo": ["THY1"],
        "IL6+ venous endo": ["IL6"],
        "Precapillary endo": ["AGTR1"],
        "DKK3+ venous endo": ["DKK3"],
        "GPIHBP1+ cap endo": ["GPIHBP1"],
        "CD36+ cap endo": ["CD36"],
        "GJA4+ valve lymph endo": ["GJA4"],
        "CD24+ valve lymph endo": ["NEO1"],
    },
}

BAD_PREFIXES = ("AC", "AL", "AP", "LINC", "MIR", "MT-", "RPL", "RPS", "HIST")

PRIORITY_CLUSTERS = {
    "Non-gland epithelium": {
        "KRT14+ cycling squamous",
        "LGR4+ basal",
        "MHC-II+ basal",
        "SPRR+ stratified JE cell",
        "KRT4+ differentiated squamous",
        "Merkel cell",
    },
    "T / NK / ILC": {
        "CM CD8 T",
        "LZ-GC Tfh",
    },
    "Gland epithelium": {
        "Basal duct",
        "Luminal excretory duct",
        "MUC5B+TFF3- mucous acinar",
    },
}

def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_")

def darken(hex_color: str, factor: float = 0.62) -> str:
    rgb = mpl.colors.to_rgb(hex_color)
    h, l, s = colorsys.rgb_to_hls(*rgb)
    return mpl.colors.to_hex(colorsys.hls_to_rgb(h, max(0, l * factor), min(1, s * 1.05)))

def family_palette(labels: list[str], base_hex: str) -> dict[str, str]:
    base = mpl.colors.to_rgb(base_hex)
    h, l, s = colorsys.rgb_to_hls(*base)
    n = max(len(labels), 1)
    colors = []
    offsets = np.linspace(-0.115, 0.115, n)
    for i, off in enumerate(offsets):
        hh = (h + off + (0.025 if i % 2 else 0)) % 1.0
        ll = float(np.clip(l + np.linspace(-0.10, 0.10, n)[i], 0.36, 0.72))
        ss = float(np.clip(s * (0.86 + 0.30 * ((i * 7) % max(n, 2)) / max(n - 1, 1)), 0.34, 0.78))
        colors.append(mpl.colors.to_hex(colorsys.hls_to_rgb(hh, ll, ss)))
    # Reorder to avoid adjacent categories being too similar.
    order = sorted(range(n), key=lambda i: (i * 7) % n)
    return {labels[i]: colors[order[i]] for i in range(n)}

def canonical_label(label: str) -> str:
    text = str(label).lower()
    replacements = [
        ("activated", "act"),
        ("inflammatory", "infl"),
        ("macrophage", "macro"),
        ("mac", "macro"),
        ("monocyte", "mono"),
        ("memory", "mem"),
        ("class-switched", "switched"),
        ("class-sw.", "switched"),
        ("non-myelinating", "nonmyel"),
        ("non-myel.", "nonmyel"),
        ("myelinating", "myelin"),
        ("lymphatic", "lymph"),
        ("capillary", "cap"),
        ("squamous", "sq"),
        ("epithelial", "epi"),
        ("epithelium", "epi"),
        (" cell", ""),
    ]
    for old, new in replacements:
        text = text.replace(old, new)
    text = text.replace("+ ", "+")
    text = re.sub(r"[^a-z0-9+]+", " ", text)
    text = re.sub(r"\b(epi|endo|cell|cells)\b", " ", text)
    return " ".join(text.split()).strip()

def load_healthy_palette_reference() -> dict[str, dict[str, str]]:
    df = pd.read_csv(HEALTHY_PALETTE_TABLE, sep="\t")
    df = df[(df["dataset_group"].astype(str) == "healthy") & (df["label_col"].astype(str) == "celltype_level4")].copy()
    ref: dict[str, dict[str, str]] = {}
    for r in df.itertuples(index=False):
        candidates = {
            str(r.label_raw),
            str(r.label_display),
            healthy_style.umap_panel_label(str(r.label_raw)),
        }
        for c in candidates:
            if c and c.lower() != "nan":
                ref.setdefault(
                    canonical_label(c),
                    {"cluster_color": str(r.cluster_color), "label_color": str(r.label_color), "source_label": str(r.label_raw)},
                )
    return ref

HEALTHY_PALETTE_REF = load_healthy_palette_reference()

def nearest_existing_color(cluster: str, palette: dict[str, str], fallback: str) -> str:
    cluster_can = canonical_label(cluster)
    best = None
    best_score = -1
    cluster_tokens = set(cluster_can.split())
    for lab, color in palette.items():
        toks = set(canonical_label(lab).split())
        if not toks:
            continue
        score = len(cluster_tokens & toks)
        # Strongly favor shared gene/name tokens.
        score += 2 * len({t for t in cluster_tokens & toks if "+" in t})
        if score > best_score:
            best = color
            best_score = score
    return best if best is not None and best_score > 0 else fallback

def lighten_color(hex_color: str, amount: float = 0.12, hue_shift: float = 0.015) -> str:
    rgb = mpl.colors.to_rgb(hex_color)
    h, l, s = colorsys.rgb_to_hls(*rgb)
    h = (h + hue_shift) % 1.0
    l = min(0.78, l + amount)
    s = min(0.72, s * 0.96)
    return mpl.colors.to_hex(colorsys.hls_to_rgb(h, l, s))

def matched_joint_palette(labels: list[str], base_hex: str) -> tuple[dict[str, str], dict[str, str], pd.DataFrame]:
    fallback = family_palette(labels, base_hex)
    palette: dict[str, str] = {}
    rows = []
    used = set()
    for i, lab in enumerate(labels):
        can = canonical_label(lab)
        matched = HEALTHY_PALETTE_REF.get(can)
        # Additional common disease/healthy name harmonization.
        if matched is None:
            alt = can
            alt = alt.replace("eff treg", "effector treg")
            alt = alt.replace("trans mem t", "transitional mem t")
            alt = alt.replace("border tfh", "tfh t b border")
            alt = alt.replace("eff cytotoxic cd8 t", "effector cytotoxic cd8 t")
            alt = alt.replace("ifn response t", "ifn responsive t")
            alt = alt.replace("gc committed naive b", "gc committed b")
            alt = alt.replace("pc", "plasma")
            matched = HEALTHY_PALETTE_REF.get(alt)
        if matched is not None:
            color = matched["cluster_color"]
            source = matched["source_label"]
        else:
            parent = nearest_existing_color(lab, palette, fallback[lab])
            color = lighten_color(parent, amount=0.06 + 0.018 * (i % 5), hue_shift=0.018 * ((i % 3) - 1))
            source = "new_joint_matched_nearby"
        # Avoid exact duplicate colors among new adjacent labels while preserving exact healthy matches.
        if color in used and matched is None:
            color = lighten_color(color, amount=0.045, hue_shift=0.027)
        used.add(color)
        palette[lab] = color
        rows.append({"label": lab, "cluster_color": color, "source": source, "matched_healthy": matched is not None})
    label_colors = {lab: darken(col) for lab, col in palette.items()}
    return palette, label_colors, pd.DataFrame(rows)

def display_label(label: str) -> str:
    raw = str(label)
    replacements = {
        "Luminal excretory duct": "Excretory duct",
        "CCL19+ pericyte": "CCL19+ peri.",
        "SPARC+ pericyte": "SPARC+ peri.",
        "NRXN1+ pericyte": "NRXN1+ peri.",
        "Non-myelinating Schwann cell": "Non-myel. Schwann",
        "Myelinating Schwann cell": "Myelin Schwann",
        "PPP2R2B+ Neural cell": "PPP2R2B+ neural",
        "Skeletal muscle satellite cell": "Skel. satellite",
        "Slow skeletal muscle cell": "Slow muscle",
        "Fast skeletal muscle cell": "Fast muscle",
        "VEGFA+ angiogenic malignant squamous": "VEGFA+ angiogenic malig.",
        "KRT14+ malignant squamous": "KRT14+ malig. sq.",
        "MUC1+ malignant squamous": "MUC1+ malig. sq.",
        "GPNMB+ malignant squamous": "GPNMB+ malig. sq.",
        "KRT14+ cycling squamous": "KRT14+ cycling sq.",
        "KRT4+ differentiated squamous": "KRT4+ diff. sq.",
        "HES6+ neural-like epi": "HES6+ neural-like",
        "CFH+ inflammatory JE cell": "CFH+ infl. JE",
        "SPRR+ stratified JE cell": "SPRR+ strat. JE",
    }
    if raw in replacements:
        return replacements[raw]
    if raw in HEALTHY_PALETTE_REF:
        return raw
    text = healthy_style.umap_panel_label(raw)
    text = text.replace(" malignant ", " malig. ")
    text = text.replace(" squamous", " sq.")
    text = text.replace(" activated ", " act. ")
    text = text.replace(" inflammatory ", " infl. ")
    text = text.replace(" pericyte", " peri.")
    text = text.replace(" Pericyte", " peri.")
    text = text.replace(" cell", "")
    return " ".join(text.split())

def filter_obs(obs: pd.DataFrame, label_col: str) -> pd.Series:
    labels = obs[label_col].astype("string")
    keep = labels.notna()
    keep &= ~labels.str.contains(LOWQ_RE, na=False)
    keep &= ~labels.str.match(NUMERIC_CLUSTER_RE, na=False)
    return keep

def is_bad_gene(gene: str) -> bool:
    g = str(gene)
    return g.startswith(BAD_PREFIXES)

def name_genes(cluster: str) -> list[str]:
    out = []
    for tok in re.findall(r"([A-Z0-9]+)\+", str(cluster)):
        if len(tok) >= 2 and tok not in {"CD16DIM", "CD56DIM"}:
            out.append(tok)
    return out

def healthy_curated_genes(lineage: str, cluster: str, matched_source: str | None = None) -> list[str]:
    """Return healthy reference curated markers for the equivalent cell type."""
    marker_map = healthy_style.MARKERS.get(lineage, {})
    if not marker_map:
        return []

    query_labels = []
    if matched_source and str(matched_source).lower() not in {"nan", "none", "new_joint_matched_nearby"}:
        query_labels.append(str(matched_source))
    query_labels.append(str(cluster))
    query_canons = [canonical_label(x) for x in query_labels]

    for query_can in query_canons:
        for healthy_cluster, genes in marker_map.items():
            if canonical_label(healthy_cluster) == query_can:
                return list(genes)
    return []

def choose_markers(
    lineage: str,
    top50: pd.DataFrame,
    top_k: int,
    var_genes: set[str] | None = None,
    match_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    rows = []
    overrides = LINEAGE_MARKERS.get(lineage, {})
    match_source = {}
    if match_df is not None and not match_df.empty:
        tmp = match_df[match_df["matched_healthy"].astype(bool)].copy()
        match_source = dict(zip(tmp["label"].astype(str), tmp["source"].astype(str)))

    def gene_is_available(gene: str) -> bool:
        return var_genes is None or str(gene) in var_genes

    for cluster, sub in top50.groupby("cluster", sort=False):
        sub = sub.sort_values("rank").copy()
        preferred = []
        preferred_notes = {}
        healthy_genes = healthy_curated_genes(lineage, str(cluster), match_source.get(str(cluster)))
        source_blocks = []
        manual_genes = overrides.get(str(cluster), [])
        if str(cluster) in PRIORITY_CLUSTERS.get(lineage, set()):
            source_blocks.append(("manual_joint_or_disease_specific", manual_genes))
            if healthy_genes:
                source_blocks.append(("healthy_ref_curated", healthy_genes))
        else:
            if healthy_genes:
                source_blocks.append(("healthy_ref_curated", healthy_genes))
            source_blocks.append(("manual_joint_or_disease_specific", manual_genes))
        source_blocks.append(("celltype_name_gene", name_genes(str(cluster))))
        for note, source in source_blocks:
            for gene in source:
                if gene_is_available(gene) and gene not in preferred:
                    preferred.append(gene)
                    preferred_notes[gene] = note
        selected = preferred[:top_k]
        # Fill any remaining slots from the precomputed top50 exclusive-marker
        # ranking, preferring informative gene symbols over the BAD_PREFIXES families.
        if len(selected) < top_k:
            for allow_bad in (False, True):
                for rec in sub.itertuples(index=False):
                    gene = str(rec.gene)
                    if gene in selected:
                        continue
                    if is_bad_gene(gene) and not allow_bad:
                        continue
                    selected.append(gene)
                    if len(selected) >= top_k:
                        break
                if len(selected) >= top_k:
                    break
        for rank, gene in enumerate(selected[:top_k], start=1):
            rec = sub[sub["gene"].astype(str).eq(gene)].head(1)
            rows.append(
                {
                    "lineage": lineage,
                    "cluster": str(cluster),
                    "selected_rank": rank,
                    "gene": gene,
                    "source_rank": int(rec["rank"].iloc[0]) if not rec.empty and "rank" in rec else np.nan,
                    "selection_note": preferred_notes.get(gene, "top50_rank_fallback"),
                }
            )
    return pd.DataFrame(rows)

def load_obs_coords(spec: dict) -> tuple[pd.Series, np.ndarray]:
    a = ad.read_h5ad(spec["h5ad"], backed="r")
    label_col = spec["label_col"] if spec["label_col"] in a.obs.columns else "celltype_level4"
    obs = a.obs.copy()
    obs[label_col] = obs[label_col].astype("string")
    keep = filter_obs(obs, label_col)
    labels = obs.loc[keep, label_col].astype(str)
    coords = np.asarray(a.obsm["X_umap"], dtype=np.float32)[keep.to_numpy()]
    if hasattr(a, "file") and a.file is not None:
        a.file.close()
    coords = transform_umap_to_square(coords)
    return labels, coords

def load_var_genes(h5ad_path: Path) -> set[str]:
    a = ad.read_h5ad(h5ad_path, backed="r")
    genes = set(map(str, a.var_names))
    if hasattr(a, "file") and a.file is not None:
        a.file.close()
    return genes

def plot_umap(spec: dict, labels: pd.Series, coords: np.ndarray, palette: dict[str, str], label_colors: dict[str, str]) -> Path:
    out = UMAP_DIR / f"{spec['letter']}_{safe_name(spec['lineage'])}_UMAP.pdf"
    counts = labels.value_counts()
    fig, ax = plt.subplots(figsize=(spec["side_in"], spec["side_in"]), facecolor="none")
    fig.patch.set_alpha(0)
    ax.set_facecolor((1, 1, 1, 0))
    point_size = float(np.clip((spec["side_in"] / 1.65) * 72000.0 / max(len(labels), 1), 0.58, 7.5)) * POINT_SCALE
    if len(labels) < 5000:
        point_size = float(np.clip((spec["side_in"] / 1.65) * 15000.0 / max(len(labels), 1), 3.3, 8.0)) * POINT_SCALE
    alpha = 0.78 if len(labels) < 100000 else 0.72
    for lab in counts.sort_values(ascending=False).index.astype(str):
        idx = labels.eq(lab).to_numpy()
        ax.scatter(coords[idx, 0], coords[idx, 1], s=point_size, c=palette[lab], alpha=alpha, linewidths=0, rasterized=True, antialiaseds=False, zorder=1)
    min_label_cells = max(20, int(len(labels) * 0.0004))
    texts, anchors = [], []
    for lab, n in counts.items():
        lab = str(lab)
        if n < min_label_cells:
            continue
        sub = coords[labels.eq(lab).to_numpy()]
        x0, y0 = float(np.median(sub[:, 0])), float(np.median(sub[:, 1]))
        color = label_colors[lab]
        t = ax.text(x0, y0, display_label(lab), ha="center", va="center", fontsize=LABEL_FONT, fontweight="bold", color=color, path_effects=[pe.withStroke(linewidth=LABEL_STROKE, foreground="white", alpha=0.95)], clip_on=False, rasterized=False, zorder=5)
        texts.append(t)
        anchors.append((x0, y0, color))
    ax.set_xlim(-0.035, 1.035)
    ax.set_ylim(-0.035, 1.035)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if len(texts) > 1:
        adjust_text(texts, ax=ax, expand=(1.04, 1.12), force_text=(0.045, 0.080), force_static=(0.010, 0.020), only_move={"text": "xy"}, prevent_crossings=True, ensure_inside_axes=True, iter_lim=120)
    for txt, (x0, y0, color) in zip(texts, anchors):
        xp, yp = txt.get_position()
        if np.hypot(xp - x0, yp - y0) > 0.065:
            ax.plot([x0, xp], [y0, yp], color=color, linewidth=0.30, alpha=0.50, zorder=2, clip_on=False, rasterized=False)
            txt.set_zorder(5)
    ax.set_xlim(-0.035, 1.035)
    ax.set_ylim(-0.035, 1.035)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.savefig(out, dpi=RASTER_DPI, transparent=True)
    plt.close(fig)
    return out

def compute_dot_matrices(spec: dict, selected: pd.DataFrame, labels: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    clusters = list(dict.fromkeys(selected["cluster"].astype(str)))
    genes = list(dict.fromkeys(selected["gene"].astype(str)))
    a = ad.read_h5ad(spec["h5ad"], backed="r")
    label_col = spec["label_col"] if spec["label_col"] in a.obs.columns else "celltype_level4"
    obs = a.obs.copy()
    obs[label_col] = obs[label_col].astype("string")
    keep = filter_obs(obs, label_col)
    row_idx = np.where(keep.to_numpy())[0]
    genes = [g for g in genes if g in a.var_names]
    X = a[row_idx, genes].X
    if sp.issparse(X):
        X = X.tocsr()
    else:
        X = sp.csr_matrix(np.asarray(X))
    if hasattr(a, "file") and a.file is not None:
        a.file.close()
    label_arr = labels.to_numpy()
    mean = pd.DataFrame(index=clusters, columns=genes, dtype=float)
    frac = pd.DataFrame(index=clusters, columns=genes, dtype=float)
    for cl in clusters:
        idx = np.where(label_arr == cl)[0]
        if len(idx) == 0:
            mean.loc[cl, :] = 0.0
            frac.loc[cl, :] = 0.0
            continue
        sub = X[idx]
        mean.loc[cl, :] = np.asarray(sub.mean(axis=0)).ravel()
        frac.loc[cl, :] = np.asarray((sub > 0).mean(axis=0)).ravel()
    scaled = mean.copy()
    for g in genes:
        vals = scaled[g].astype(float)
        vmin, vmax = float(vals.min()), float(vals.max())
        scaled[g] = 0.0 if vmax <= vmin else (vals - vmin) / (vmax - vmin)
    return scaled, frac

def plot_dotplot(spec: dict, scaled: pd.DataFrame, frac: pd.DataFrame, selected: pd.DataFrame, label_colors: dict[str, str]) -> Path:
    out = DOT_DIR / f"{spec['letter']}_{safe_name(spec['lineage'])}_dotplot_top{spec['top_k']}.pdf"
    n_rows, n_cols = scaled.shape
    y_label_space = 0.82 if n_rows >= 12 else 0.62
    target_col_w = 0.125
    target_row_h = 0.105
    fig_w = y_label_space + max(0.50, n_cols * target_col_w) + 0.10
    fig_h = max(0.45, n_rows * target_row_h) + 0.52
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="none")
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.axis("off")
    marker_cluster = dict(zip(selected["gene"].astype(str), selected["cluster"].astype(str)))
    x_label_colors = {g: label_colors.get(marker_cluster.get(g, ""), "#111111") for g in scaled.columns}
    y_label_colors = {cl: label_colors.get(cl, "#111111") for cl in scaled.index}
    healthy_style.draw_dotplot_direct(
        ax,
        scaled,
        frac,
        (0.03, 0.03, fig_w - 0.06, fig_h - 0.06),
        y_label_space=y_label_space,
        x_font=DOT_FONT,
        y_font=DOT_FONT,
        max_s=14.5,
        target_col_w=target_col_w,
        target_row_h=target_row_h,
        y_label_colors=y_label_colors,
        x_label_colors=x_label_colors,
    )
    fig.savefig(out, transparent=True)
    plt.close(fig)
    return out

def main() -> None:
    manifest_rows = []
    all_selected = []
    all_palette = []
    for spec in LINEAGES:
        print(f"[{spec['letter']}] {spec['lineage']}", flush=True)
        labels, coords = load_obs_coords(spec)
        counts = labels.value_counts()
        ordered_labels = list(counts.index.astype(str))
        palette, label_colors, match_df = matched_joint_palette(ordered_labels, spec["family_color"])
        umap_pdf = plot_umap(spec, labels, coords, palette, label_colors)

        top50 = pd.read_csv(spec["top50"], sep="\t")
        top50 = top50[top50["cluster"].astype(str).isin(set(ordered_labels))].copy()
        var_genes = load_var_genes(spec["h5ad"])
        selected = choose_markers(spec["lineage"], top50, spec["top_k"], var_genes=var_genes, match_df=match_df)
        selected = selected[selected["cluster"].astype(str).isin(set(ordered_labels))].copy()
        scaled, frac = compute_dot_matrices(spec, selected, labels)
        dot_pdf = plot_dotplot(spec, scaled, frac, selected, label_colors)

        safe = safe_name(spec["lineage"])
        selected_path = TABLE_DIR / f"{spec['letter']}_{safe}_selected_markers.tsv"
        scaled_path = TABLE_DIR / f"{spec['letter']}_{safe}_dotplot_scaled_mean.tsv"
        frac_path = TABLE_DIR / f"{spec['letter']}_{safe}_dotplot_fraction.tsv"
        palette_path = TABLE_DIR / f"{spec['letter']}_{safe}_palette.tsv"
        palette_match_path = TABLE_DIR / f"{spec['letter']}_{safe}_palette_matching.tsv"
        selected.to_csv(selected_path, sep="\t", index=False)
        scaled.to_csv(scaled_path, sep="\t")
        frac.to_csv(frac_path, sep="\t")
        palette_df = pd.DataFrame(
            [
                {"label": lab, "cluster_color": palette[lab], "label_color": label_colors[lab], "n_cells": int(counts[lab])}
                for lab in ordered_labels
            ]
        )
        palette_df.to_csv(palette_path, sep="\t", index=False)
        palette_df.merge(match_df, on=["label", "cluster_color"], how="left").to_csv(palette_match_path, sep="\t", index=False)

        all_selected.append(selected.assign(letter=spec["letter"], lineage=spec["lineage"]))
        all_palette.extend(
            [
                {"letter": spec["letter"], "lineage": spec["lineage"], "label": lab, "cluster_color": palette[lab], "label_color": label_colors[lab], "n_cells": int(counts[lab])}
                for lab in ordered_labels
            ]
        )
        manifest_rows.append(
            {
                "letter": spec["letter"],
                "lineage": spec["lineage"],
                "source_h5ad": str(spec["h5ad"]),
                "label_col": spec["label_col"],
                "top50_marker_table": str(spec["top50"]),
                "top_k_requested": spec["top_k"],
                "n_cells_plotted": int(len(labels)),
                "n_celltypes": int(len(ordered_labels)),
                "n_marker_genes": int(scaled.shape[1]),
                "umap_pdf": str(umap_pdf),
                "dotplot_pdf": str(dot_pdf),
                "selected_marker_table": str(selected_path),
                "dotplot_scaled_mean": str(scaled_path),
                "dotplot_fraction": str(frac_path),
                "palette_table": str(palette_path),
                "palette_matching_table": str(palette_match_path),
                "points": f"rasterized_{RASTER_DPI}dpi",
                "labels_and_connectors": "vector",
                "transparent_background": True,
                "font": "Liberation Sans (Arial-compatible fallback)",
            }
        )
    pd.DataFrame(manifest_rows).to_csv(OUT / "joint_lineage_annotation_component_manifest.tsv", sep="\t", index=False)
    pd.concat(all_selected, ignore_index=True).to_csv(TABLE_DIR / "all_selected_markers.tsv", sep="\t", index=False)
    pd.DataFrame(all_palette).to_csv(TABLE_DIR / "all_palettes.tsv", sep="\t", index=False)
    print(OUT)
    print(OUT / "joint_lineage_annotation_component_manifest.tsv")

if __name__ == "__main__":
    main()
