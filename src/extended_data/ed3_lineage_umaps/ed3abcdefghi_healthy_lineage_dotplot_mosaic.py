#!/usr/bin/env python3

"""Healthy lineage mosaic: one-page A4 portrait UMAP + direct dotplot layout."""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path
import sys

import anndata as ad
import matplotlib as mpl

mpl.use("Agg")
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "DejaVu Sans"

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from adjustText import adjust_text

ROOT = Path(f"{HOCA_DATA}/h5ad")
OUT = ROOT / "supplement_lineage_layout_portrait_2page_healthy"
OUT.mkdir(parents=True, exist_ok=True)

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

_SHARED = next(p / "_shared" for p in Path(__file__).resolve().parents if (p / "_shared").is_dir())
sys.path.insert(0, str(_SHARED))
from lineage_layout_helpers import PAGE_H, PAGE_W  # noqa: E402
from make_healthy_lineage_2page_dotplot_layout import (  # noqa: E402
    DOT_DIR,
    HEALTHY_H5AD,
    compute_dotplot_matrices,
    dotplot_path,
    filter_obs,
    load_manifest,
    make_compact_dotplot,
)
from plot_lineage_umaps_cns import display_label, transform_umap_to_square  # noqa: E402

DOT_FONT = 5.50
UMAP_FONT = 5.50
UMAP_STROKE = 0.92
UMAP_PANEL_DPI = 650
UMAP_PANEL_VERSION = "v3short55"
PANEL_UMAP_DIR = OUT / "panel_umaps_for_layout"
PANEL_UMAP_DIR.mkdir(parents=True, exist_ok=True)
UMAP_PALETTE_TABLE = ROOT / "lineage_umap_square_cns/tables/lineage_square_cns_umap_palette.tsv"
UMAP_LABEL_TABLE = ROOT / "lineage_umap_square_cns/tables/lineage_square_cns_umap_label_positions.tsv"

TITLE_RENAME = {}

UMAP_FLIP_Y_LINEAGES = {"Muscle"}

def orient_umap_coords(lineage: str, coords: np.ndarray) -> np.ndarray:
    """Apply lineage-specific display orientation after square normalization."""
    out = np.array(coords, copy=True)
    if str(lineage) in UMAP_FLIP_Y_LINEAGES:
        out[:, 1] = 1.0 - out[:, 1]
    return out

UMAP_SHORT_LABELS = {
    "Activated naive CD4 T": "Act. CD4",
    "Act. naive CD4 T": "Act. CD4",
    "CD16+ CD56dim NK": "CD16+ NK",
    "CD16dim CD56+ NK": "CD56+ NK",
    "CM non-Tfh CD4 T": "CM CD4",
    "CM non-Tfh CD4": "CM CD4",
    "CM pre-Tfh": "pre-Tfh",
    "Effector cytotoxic CD8 T": "Eff. CD8",
    "Eff. cytotox. CD8 T": "Eff. CD8",
    "EM cytotoxic CD8 T": "EM cytotox. CD8",
    "Effector regulatory T cell": "Eff. Treg",
    "Effector Treg": "Eff. Treg",
    "Helper CD4 T": "Helper CD4",
    "IFN-responsive T": "IFN-resp. T",
    "LZ-GC Tfh": "LZ Tfh",
    "Tfh T-B border": "T-B Tfh",
    "Transitional memory T": "Trans. mem. T",
    "Trans. memory T": "Trans. mem. T",
    "Class-switched mem B": "Class-sw. B",
    "Class-sw. mem B": "Class-sw. B",
    "Unswitched mem B": "Unsw. B",
    "Unsw. mem B": "Unsw. B",
    "FCRL4+ class-switched mem B": "FCRL4+ class-sw.",
    "FCRL4+ class-sw. B": "FCRL4+ class-sw.",
    "FCRL4+ unswitched mem B": "FCRL4+ unsw.",
    "FCRL4+ unsw. B": "FCRL4+ unsw.",
    "GC B-derived PC precursor": "GC-B PC precur.",
    "GC-B PC precur.": "GC-B PC precur.",
    "Memory B-derived PC precursor": "Mem-B PC precur.",
    "Mem-B PC precur.": "Mem-B PC precur.",
    "LZ-to-DZ GC B": "LZ-DZ GC B",
    "DZ-to-LZ GC B": "DZ-LZ GC B",
    "LZ-to-DZ re-entry GC B": "LZ-DZ re-entry B",
    "Non-cycling DZ GC B": "Non-cyc. DZ B",
    "Cycling DZ GC B": "Cycling DZ B",
    "CCL2+ basal epi": "CCL2+ basal",
    "CCL20+ epi": "CCL20+ epi",
    "Ciliated cell": "Ciliated",
    "Cycling KRT14+ squamous epi": "Cycling K14+ sq.",
    "Cycling KRT14+ sq.": "Cycling K14+ sq.",
    "Cycling basal epi": "Cycling basal",
    "Homeostatic basal epi": "Homeostat. basal",
    "IVL+ suprabasal epi": "IVL+ suprabasal",
    "KRT13+ squamous epi": "KRT13+ sq.",
    "KRT13+ sq. epi": "KRT13+ sq.",
    "KRT14+ basal JE cell": "K14+ JE",
    "KRT14+ parabasal epi": "K14+ parabasal",
    "KRT23+ basal epi": "KRT23+ basal",
    "KRT36+ squamous epi": "KRT36+ sq.",
    "KRT36+ sq. epi": "KRT36+ sq.",
    "KRT78+ keratinized epi": "KRT78+ keratin.",
    "LGR4+ basal epi": "LGR4+ basal",
    "MHC-II+ basal epi": "MHC-II+ basal",
    "Merkel cell": "Merkel",
    "SPRR+ stratified JE cell": "SPRR+ strat. JE",
    "SPRR+ strat. JE": "SPRR+ strat. JE",
    "TJP1+ suprabasal epi": "TJP1+ supra.",
    "AXL+ SIGLEC6+ DC": "AXL+ DC",
    "Bas./eosin.": "Bas./eos.",
    "Basophil/eosinophil": "Bas./eos.",
    "CD207+ Langerhans cell": "Langerhans",
    "CD207+ Langerhans": "Langerhans",
    "CERS6+ migratory DC": "CERS6+ migr. DC",
    "CER56+ migratory DC": "CERS6+ migr. DC",
    "FCGR3A+ non-classical monocyte": "FCGR3A+ mono",
    "FCGR3A+ non-class. mono": "FCGR3A+ mono",
    "FOLR2+ resident macrophage": "FOLR2+ mac",
    "FOLR2+ res. mac": "FOLR2+ mac",
    "Homeostatic neutro": "Homeostat. neutro",
    "S100A8+ classical monocyte": "S100A8+ mono",
    "S100A8+ class. mono": "S100A8+ mono",
    "Basal duct cell": "Basal duct",
    "Intercalated duct cell": "Intercalated",
    "Luminal excretory duct cell": "Excretory duct",
    "Luminal duct": "Excretory duct",
    "MEIS2+ serous acinar cell": "MEIS2+ acinar",
    "MEIS2+ serous acinar": "MEIS2+ acinar",
    "Basal duct progenitor": "Basal duct prog.",
    "MUC5B+ TFF3+ mucous acinar cell": "MUC5B+TFF3+ muc.",
    "MUC5B+TFF3+ mucous acinar": "MUC5B+TFF3+ muc.",
    "MUC5B+TFF3+ mucous": "MUC5B+TFF3+ muc.",
    "MUC5B+ TFF3- mucous acinar cell": "MUC5B+TFF3- muc.",
    "MUC5B+TFF3- mucous acinar": "MUC5B+TFF3- muc.",
    "MUC5B+TFF3- mucous": "MUC5B+TFF3- muc.",
    "Myoepithelial cell": "Myoepi",
    "Seromucous acinar cell": "Sero-muc.",
    "Sero-muc. acinar cell": "Sero-muc.",
    "Serous acinar cell": "Serous acinar",
    "Striated duct cell": "Striated duct",
    "DKK3+ venous endo": "DKK3+ venous",
    "IL6+ venous endo": "IL6+ venous",
    "THY1+ venous endo": "THY1+ venous",
    "GPIHBP1+ cap. endo": "GPIHBP1+ cap.",
    "GJA4+ low-valve lymphatic endo": "GJA4+ low-valve Ly.",
    "GJA4+ low-valve ly. endo": "GJA4+ low-valve Ly.",
    "CD24+ up-valve lymphatic endo": "CD24+ up-valve Ly.",
    "CD24+ up-valve ly. endo": "CD24+ up-valve Ly.",
    "CD24+ ly. endo": "CD24+ ly.",
    "CD36+ cap. endo": "CD36+ cap.",
    "CD36+ lymphatic endo": "CD36+ lymph.",
    "CD36+ ly. endo": "CD36+ ly.",
    "Arterial endo": "Arterial",
    "Venous endo": "Venous",
    "Pre-cap. endo": "Pre-cap.",
    "CD24+ pulp fib": "CD24+ pulp",
    "CD44+ pulp fib": "CD44+ pulp",
    "Osteogenic pulp fib": "Osteogenic",
    "POSTN+ pulp fib": "POSTN+ pulp",
    "RSPO2+ pulp fib": "RSPO2+ pulp",
    "RPSO2+ pulp fib": "RPSO2+ pulp",
    "Stress-responsive pulp fib": "Stress-resp. pulp",
    "Stress-resp. pulp fib": "Stress-resp. pulp",
    "Osteogenic-like pulp fib": "Osteogenic pulp",
    "GRIA1+ Schwann cell": "GRIA1+ Schwann",
    "Non-myelinating Schwann cell": "Non-myel. Schwann",
    "Non-myelin Schwann": "Non-myel. Schwann",
    "Myelinating Schwann cell": "Myelin Schwann",
    "Myelin Schwann": "Myelin Schwann",
    "PPP2R2B+ neural-like cell": "PPP2R2B+ neural",
    "PPP2R2B+ neural-like": "PPP2R2B+ neural",
    "SPARC+ peri.": "SPARC+ peri.",
}

def umap_panel_label(label: str) -> str:
    raw = str(label)
    if raw in UMAP_SHORT_LABELS:
        return UMAP_SHORT_LABELS[raw]
    text = display_label(raw)
    if text in UMAP_SHORT_LABELS:
        return UMAP_SHORT_LABELS[text]
    text = text.replace(" epithelial", " epi")
    text = text.replace(" epithelium", " epi")
    text = text.replace(" cell", "")
    text = text.replace(" fibroblast", " fib")
    text = text.replace(" macrophage", " mac")
    text = text.replace(" monocyte", " mono")
    text = text.replace(" pericyte", " peri.")
    text = text.replace(" acinar", " acin.")
    text = text.replace(" squamous", " sq.")
    text = text.replace(" basal epi", " basal")
    text = text.replace(" epi", "")
    text = " ".join(text.split())
    return text

def dotplot_display_label(label: str) -> str:
    raw = str(label)
    if raw in UMAP_SHORT_LABELS:
        return UMAP_SHORT_LABELS[raw]
    text = display_label(raw)
    return UMAP_SHORT_LABELS.get(text, text)

MARKERS = {
    "T / NK / ILC": {
        "Activated naive CD4 T": ["LINC01115"],
        "CD16+ CD56dim NK": ["FCGR3A"],
        "CD16dim CD56+ NK": ["KLRC1"],
        "CM CD8 T": ["CD8B"],
        "CM non-Tfh CD4 T": ["S1PR1"],
        "CM pre-Tfh": ["ANK3", "SELENOM"],
        "EM CD8 T": ["TNFSF9"],
        "EM cytotoxic CD8 T": ["EOMES"],
        "Effector Treg": ["FANK1"],
        "Effector cytotoxic CD8 T": ["GZMH"],
        "GC Tfh": ["PTPN14"],
        "Helper CD4 T": ["IL13"],
        "IFN-responsive T": ["IFIT1"],
        "ILC": ["NCR2"],
        "LZ-GC Tfh": ["ARHGEF28"],
        "MAIT": ["SLC4A10"],
        "Memory Tfh": ["MYB"],
        "Naive CD4 T": ["CSGALNACT1"],
        "Naive CD8 T": ["CD8B"],
        "Resting Treg": ["RBMS3"],
        "Tfh T-B border": ["IL21-AS1"],
        "Tfr": ["IL10"],
        "Transitional memory T": ["PPARG"],
        "γδ T": ["ZNF683"],
    },
    "Non-gland epithelium": {
        "CCL2+ basal epi": ["CCL2", "TSLP"],
        "CCL20+ epi": ["CCL20", "VCAM1"],
        "Ciliated cell": ["C20orf85", "TSPAN19", "WDR38"],
        "Cycling KRT14+ squamous epi": ["MKI67", "TOP2A", "CENPF"],
        "Cycling basal epi": ["BIRC5", "CENPF"],
        "Homeostatic basal epi": ["KRT15", "COL17A1"],
        "IVL+ suprabasal epi": ["IVL", "WNK4"],
        "KRT13+ squamous epi": ["KRT4", "SERPINB3", "KRT13"],
        "KRT14+ basal JE cell": ["PLA2G2A", "MMP7"],
        "KRT14+ parabasal epi": ["KRT14", "KRT5"],
        "KRT23+ basal epi": ["KRT23", "WIF1"],
        "KRT36+ squamous epi": ["KRT36", "KRT3"],
        "KRT78+ keratinized epi": ["KRT78", "CRISP3"],
        "LGR4+ basal epi": ["LGR4", "GPR135"],
        "MHC-II+ basal epi": ["HLA-DRA", "HLA-DPB1", "HLA-DMB"],
        "Merkel cell": ["CHGA", "NPY", "VIP"],
        "SPRR+ stratified JE cell": ["SPRR2A", "PRAP1", "HAS1"],
        "TJP1+ suprabasal epi": ["TJP1", "PGLYRP3", "LIPG"],
    },
    "Gland epithelium": {
        "Basal duct cell": ["DSG3", "KRT6A"],
        "Basal duct progenitor": ["ITGB3", "TMEM176B"],
        "Intercalated duct cell": ["DMBT1"],
        "Ionocyte": ["FOXI1", "ATP6V1G3"],
        "Luminal excretory duct cell": ["KRT6B", "KLK7"],
        "MEIS2+ serous acinar cell": ["TSHR", "AMY2A"],
        "MHC-II+ ductal epi": ["HLA-DRA", "HLA-DMB"],
        "MUC5B+ TFF3+ mucous acinar cell": ["MUC5B", "TFF3"],
        "MUC5B+ TFF3- mucous acinar cell": ["GLYATL1", "HS3ST2"],
        "Myoepithelial cell": ["CARMN", "CNN1"],
        "Seromucous acinar cell": ["OPRPN", "CES5A"],
        "Serous acinar cell": ["AMY2A", "MUCL1"],
        "Striated duct cell": ["SLC5A5", "KLK1"],
    },
    "Mural": {
        "CCL19+ pericyte": ["CXCL12", "CCL19"],
        "NRXN1+ pericyte": ["NRXN1", "PI16", "CILP"],
        "Pericyte": ["DACH1", "FRMD3", "GALNT14"],
        "SPARC+ pericyte": ["SPARC", "LAMB3"],
        "VSMC": ["RGS6", "RERGL"],
    },
    "Neural": {
        "GRIA1+ Schwann cell": ["GRIA1", "THBS2"],
        "Melanocyte": ["NSG1", "CYGB"],
        "Myelinating Schwann cell": ["SLC36A2", "PRX"],
        "Non-myelinating Schwann cell": ["SERPINA3", "A2M"],
        "PPP2R2B+ neural-like cell": ["PPP2R2B", "CALB2"],
    },
    "Pulp mesenchyme": {
        "CD24+ pulp fib": ["CD24", "ST6GAL2", "COL1A1"],
        "CD44+ pulp fib": ["CD44", "GREM1", "COL1A1"],
        "Odontoblast": ["DSPP", "DMP1", "MMP20"],
        "Osteogenic-like pulp fib": ["RUNX2", "SPP1", "MMP13"],
        "POSTN+ pulp fib": ["POSTN", "SPARC", "COL1A1"],
        "RSPO2+ pulp fib": ["RSPO2", "CHRDL1", "COL1A1"],
        "Stress-responsive pulp fib": ["FOSB", "JUN", "ATF3"],
    },
}

def new_page() -> tuple[plt.Figure, plt.Axes]:
    fig = plt.figure(figsize=(PAGE_W, PAGE_H), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, PAGE_W)
    ax.set_ylim(0, PAGE_H)
    ax.axis("off")
    return fig, ax

def lineage_title(lineage: str) -> str:
    return TITLE_RENAME.get(str(lineage), str(lineage))

def _read_umap_tables(h5ad_path: Path) -> tuple[dict[str, str], dict[str, str], pd.DataFrame]:
    palette_df = pd.read_csv(UMAP_PALETTE_TABLE, sep="\t")
    palette_df = palette_df[
        (palette_df["input_file"].astype(str) == str(h5ad_path))
        & (palette_df["dataset_group"].astype(str) == "healthy")
        & (palette_df["label_col"].astype(str) == "celltype_level4")
    ].copy()
    palette = dict(zip(palette_df["label_raw"].astype(str), palette_df["cluster_color"].astype(str)))
    label_colors = dict(zip(palette_df["label_raw"].astype(str), palette_df["label_color"].astype(str)))

    labels_df = pd.read_csv(UMAP_LABEL_TABLE, sep="\t")
    labels_df = labels_df[
        (labels_df["input_file"].astype(str) == str(h5ad_path))
        & (labels_df["dataset_group"].astype(str) == "healthy")
        & (labels_df["label_col"].astype(str) == "celltype_level4")
    ].copy()
    return palette, label_colors, labels_df

def make_panel_umap_png(row: pd.Series, side_in: float, panel_tag: str) -> Path:
    """Draw a UMAP at the exact final panel size so label fonts stay constant."""
    h5ad_path = HEALTHY_H5AD[row["lineage"]]
    safe = "".join(c if c.isalnum() else "_" for c in str(row["lineage"])).strip("_")
    side_key = int(round(side_in * 1000))
    out_png = PANEL_UMAP_DIR / f"{safe}_{panel_tag}_{UMAP_PANEL_VERSION}_side{side_key}_font{int(round(UMAP_FONT * 10))}.png"
    out_pdf = out_png.with_suffix(".pdf")
    if out_png.exists() and out_pdf.exists() and out_png.stat().st_mtime >= h5ad_path.stat().st_mtime:
        return out_png

    a = ad.read_h5ad(h5ad_path, backed="r")
    label_col = "celltype_level4"
    obs = a.obs.copy()
    obs[label_col] = obs[label_col].astype(str)
    keep = filter_obs(obs, str(row["lineage"]), label_col)
    labels = obs.loc[keep, label_col].astype("string").fillna("NA").astype(str)
    coords = np.asarray(a.obsm["X_umap"], dtype=np.float32)[keep.to_numpy()]
    if hasattr(a, "file") and a.file is not None:
        a.file.close()

    coords = orient_umap_coords(str(row["lineage"]), transform_umap_to_square(coords))
    counts = labels.value_counts()
    palette, label_colors, label_df = _read_umap_tables(h5ad_path)
    fallback_colors = plt.get_cmap("tab20").colors
    for i, lab in enumerate(counts.index.astype(str)):
        palette.setdefault(lab, mpl.colors.to_hex(fallback_colors[i % len(fallback_colors)]))
        label_colors.setdefault(lab, "#333333")

    fig, ax = plt.subplots(figsize=(side_in, side_in), facecolor="none")
    fig.patch.set_alpha(0)
    ax.set_facecolor((1, 1, 1, 0))

    point_size = float(np.clip((side_in / 1.65) * 72000.0 / max(len(labels), 1), 0.52, 6.6))
    if len(labels) < 5000:
        point_size = float(np.clip((side_in / 1.65) * 15000.0 / max(len(labels), 1), 3.0, 7.2))
    point_alpha = 0.78 if len(labels) < 100000 else 0.72

    for lab in counts.sort_values(ascending=False).index.astype(str):
        idx = labels.eq(lab).to_numpy()
        ax.scatter(
            coords[idx, 0],
            coords[idx, 1],
            s=point_size,
            c=palette[lab],
            alpha=point_alpha,
            linewidths=0,
            rasterized=True,
            antialiaseds=False,
            zorder=1,
        )

    if label_df.empty:
        rows = []
        min_label_cells = max(20, int(len(labels) * 0.0004))
        for lab, n in counts.items():
            if n < min_label_cells:
                continue
            sub = coords[labels.eq(str(lab)).to_numpy()]
            rows.append(
                {
                    "label_raw": str(lab),
                    "label": umap_panel_label(str(lab)),
                    "x": float(np.median(sub[:, 0])),
                    "y": float(np.median(sub[:, 1])),
                    "x_plot": float(np.median(sub[:, 0])),
                    "y_plot": float(np.median(sub[:, 1])),
                }
            )
        label_df = pd.DataFrame(rows)
    else:
        label_df = label_df.copy()
        if str(row["lineage"]) in UMAP_FLIP_Y_LINEAGES:
            for col in ["y", "y_plot"]:
                if col in label_df.columns:
                    label_df[col] = 1.0 - pd.to_numeric(label_df[col], errors="coerce")

    ax.set_xlim(-0.035, 1.035)
    ax.set_ylim(-0.035, 1.035)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    texts = []
    text_meta = []
    for r in label_df.itertuples(index=False):
        x0 = float(getattr(r, "x", getattr(r, "x_plot", 0.5)))
        y0 = float(getattr(r, "y", getattr(r, "y_plot", 0.5)))
        lab_raw = str(getattr(r, "label_raw"))
        lab = umap_panel_label(lab_raw)
        color = label_colors.get(lab_raw, "#333333")
        texts.append(
            ax.text(
                x0,
                y0,
                lab,
                ha="center",
                va="center",
                fontsize=UMAP_FONT,
                fontweight="bold",
                color=color,
                path_effects=[pe.withStroke(linewidth=UMAP_STROKE, foreground="white", alpha=0.95)],
                clip_on=False,
                zorder=5,
            )
        )
        text_meta.append((x0, y0, color))

    if len(texts) > 1:
        adjust_text(
            texts,
            ax=ax,
            expand=(1.04, 1.12),
            force_text=(0.045, 0.080),
            force_static=(0.010, 0.020),
            only_move={"text": "xy"},
            prevent_crossings=True,
            ensure_inside_axes=True,
            iter_lim=120,
        )

    for txt, (x0, y0, color) in zip(texts, text_meta):
        xp, yp = txt.get_position()
        if np.hypot(xp - x0, yp - y0) > 0.065:
            ax.plot([x0, xp], [y0, yp], color=color, linewidth=0.28, alpha=0.50, zorder=2, clip_on=False)
            txt.set_zorder(5)
        txt.set_path_effects([pe.withStroke(linewidth=UMAP_STROKE, foreground="white", alpha=0.95)])
        txt.set_fontsize(UMAP_FONT)
        txt.set_fontweight("bold")
        txt.set_clip_on(False)

    # Keep axes clean after adjustText, which may update limits internally.
    ax.set_xlim(-0.035, 1.035)
    ax.set_ylim(-0.035, 1.035)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.savefig(out_pdf, transparent=True)
    fig.savefig(out_png, dpi=UMAP_PANEL_DPI, transparent=True)
    plt.close(fig)
    return out_png

def place_panel_umap(ax, row: pd.Series, box: tuple[float, float, float, float], panel_tag: str) -> None:
    x, y, w, h = box
    side = min(w, h)
    png = make_panel_umap_png(row, side, panel_tag)
    img = Image.open(png).convert("RGBA")
    x0 = x + (w - side) / 2
    y0 = y + (h - side) / 2
    ax.imshow(img, extent=(x0, x0 + side, y0, y0 + side), interpolation="lanczos")

def curated_marker_table(row: pd.Series) -> Path | None:
    lineage = str(row["lineage"])
    marker_map = MARKERS.get(lineage)
    if marker_map is None:
        return None
    safe = "".join(c if c.isalnum() else "_" for c in lineage).strip("_")
    dst = OUT / f"Healthy_{safe}_curated_display_markers.tsv"
    rows = []
    for cluster, genes in marker_map.items():
        for rank, gene in enumerate(genes, start=1):
            rows.append({"cluster": cluster, "rank": rank, "gene": gene})
    pd.DataFrame(rows).to_csv(dst, sep="\t", index=False)
    return dst

def dotplot_label_color_maps(
    row: pd.Series,
    scaled: pd.DataFrame,
    top_k: int | None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Use UMAP label colors for celltype rows and their selected marker genes."""
    lineage = str(row["lineage"])
    _, label_colors, _ = _read_umap_tables(HEALTHY_H5AD[lineage])
    y_label_colors = {str(lab): label_colors.get(str(lab), "#111111") for lab in scaled.index}

    marker_to_cluster: dict[str, str] = {}
    marker_map = MARKERS.get(lineage)
    if marker_map is not None:
        for cluster, genes in marker_map.items():
            limit = top_k if top_k is not None else len(genes)
            for gene in list(genes)[:limit]:
                if str(gene) in scaled.columns:
                    marker_to_cluster.setdefault(str(gene), str(cluster))
    else:
        marker_path = ROOT / row["top3_table"]
        if marker_path.exists():
            df = pd.read_csv(marker_path, sep="\t")
            rank_col = "selected_rank" if "selected_rank" in df.columns else "rank"
            df = df[df["cluster"].astype(str).isin(set(map(str, scaled.index)))].copy()
            df = df[df["gene"].astype(str).isin(set(map(str, scaled.columns)))].copy()
            if top_k is not None and rank_col in df.columns:
                df = df[pd.to_numeric(df[rank_col], errors="coerce") <= top_k]
            df = df.sort_values(["cluster", rank_col])
            for _, rec in df.iterrows():
                marker_to_cluster.setdefault(str(rec["gene"]), str(rec["cluster"]))

    x_label_colors = {
        str(gene): label_colors.get(marker_to_cluster.get(str(gene), ""), "#111111")
        for gene in scaled.columns
    }
    return y_label_colors, x_label_colors

def dot_matrices(row: pd.Series, top1_only: bool = False, top_k: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    if top1_only:
        top_k = 1
    if top_k is not None:
        safe = "".join(c if c.isalnum() else "_" for c in str(row["lineage"])).strip("_")
        curated_path = curated_marker_table(row)
        suffix = "_curated" if curated_path is not None else ""
        scaled_path = DOT_DIR / f"Healthy_{safe}_compact_marker_dotplot_top{top_k}{suffix}.scaled_mean.tsv"
        frac_path = DOT_DIR / f"Healthy_{safe}_compact_marker_dotplot_top{top_k}{suffix}.fraction.tsv"
        stale_curated_cache = (
            curated_path is not None
            and scaled_path.exists()
            and frac_path.exists()
            and (
                scaled_path.stat().st_mtime < curated_path.stat().st_mtime
                or frac_path.stat().st_mtime < curated_path.stat().st_mtime
            )
        )
        if not scaled_path.exists() or not frac_path.exists() or stale_curated_cache:
            scaled, frac = compute_dotplot_matrices(
                HEALTHY_H5AD[row["lineage"]],
                curated_path if curated_path is not None else ROOT / row["top3_table"],
                row["lineage"],
                top_k,
            )
            scaled.to_csv(scaled_path, sep="\t")
            frac.to_csv(frac_path, sep="\t")
        else:
            scaled = pd.read_csv(scaled_path, sep="\t", index_col=0)
            frac = pd.read_csv(frac_path, sep="\t", index_col=0)
        return scaled, frac

    pdf = dotplot_path(row)
    scaled_path = pdf.with_suffix(".scaled_mean.tsv")
    frac_path = pdf.with_suffix(".fraction.tsv")
    if not scaled_path.exists() or not frac_path.exists():
        make_compact_dotplot(row)
    scaled = pd.read_csv(scaled_path, sep="\t", index_col=0)
    frac = pd.read_csv(frac_path, sep="\t", index_col=0)
    return scaled, frac

def draw_dotplot_direct(
    ax,
    scaled: pd.DataFrame,
    frac: pd.DataFrame,
    box: tuple[float, float, float, float],
    y_label_space: float,
    x_font: float,
    y_font: float,
    max_s: float,
    show_ylabels: bool = True,
    show_xlabels: bool = True,
    x_rotation: float = 45,
    target_col_w: float = 0.125,
    target_row_h: float = 0.105,
    y_label_colors: dict[str, str] | None = None,
    x_label_colors: dict[str, str] | None = None,
) -> None:
    x, y, w, h = box
    n_rows, n_cols = scaled.shape
    label_space = y_label_space if show_ylabels else 0.02
    hx0 = x + label_space
    hw0 = max(0.08, w - label_space)
    # Reserve a small lower strip for angled gene labels.
    x_label_margin = 0.42 if show_xlabels else 0.02
    gy0 = y + x_label_margin
    gh0 = max(0.08, h - (x_label_margin + 0.04 if show_xlabels else 0.04))
    hw = min(hw0, max(0.08, n_cols * target_col_w))
    gh = min(gh0, max(0.08, n_rows * target_row_h))
    hx = hx0 + max(0.0, hw0 - hw) * 0.50
    gy = gy0 + max(0.0, gh0 - gh) * 0.50
    row_h = gh / max(n_rows, 1)
    col_w = hw / max(n_cols, 1)

    # Very light guide grid only, no heavy dot borders.
    for i in range(n_rows + 1):
        yy = gy + gh - i * row_h
        ax.plot([hx, hx + hw], [yy, yy], color="#EFEFEF", lw=0.18, solid_capstyle="butt", zorder=0)
    for j in range(n_cols + 1):
        xx = hx + j * col_w
        ax.plot([xx, xx], [gy, gy + gh], color="#F4F4F4", lw=0.16, solid_capstyle="butt", zorder=0)

    xs = []
    ys = []
    cs = []
    ss = []
    vals = scaled.to_numpy(dtype=float)
    fr = frac.reindex(index=scaled.index, columns=scaled.columns).fillna(0).to_numpy(dtype=float)
    for i in range(n_rows):
        for j in range(n_cols):
            xs.append(hx + (j + 0.5) * col_w)
            ys.append(gy + gh - (i + 0.5) * row_h)
            cs.append(vals[i, j])
            ss.append(0.8 + max_s * np.sqrt(max(0.0, min(1.0, fr[i, j]))))
    ax.scatter(xs, ys, c=cs, s=ss, cmap="Reds", vmin=0, vmax=1, edgecolors="none", linewidths=0, zorder=2)

    if show_ylabels:
        for i, lab in enumerate(scaled.index):
            yy = gy + gh - (i + 0.5) * row_h
            color = (y_label_colors or {}).get(str(lab), "#111111")
            ax.text(hx - 0.025, yy, dotplot_display_label(str(lab)), fontsize=y_font, ha="right", va="center", color=color)
    if show_xlabels:
        for j, lab in enumerate(scaled.columns):
            xx = hx + (j + 0.5) * col_w
            ha = "right" if x_rotation else "center"
            color = (x_label_colors or {}).get(str(lab), "#111111")
            ax.text(xx, gy - 0.030, str(lab), fontsize=x_font, rotation=x_rotation, ha=ha, va="top", color=color)

def draw_tile(
    ax,
    row: pd.Series,
    x: float,
    y: float,
    w: float,
    h: float,
    letter: str,
    mode: str,
    top1_only: bool = False,
    top_k: int | None = None,
) -> None:
    scaled, frac = dot_matrices(row, top1_only=top1_only, top_k=top_k)
    effective_top_k = 1 if top1_only else top_k
    y_label_colors, x_label_colors = dotplot_label_color_maps(row, scaled, effective_top_k)

    def draw_dp(*args, **kwargs) -> None:
        kwargs.setdefault("y_label_colors", y_label_colors)
        kwargs.setdefault("x_label_colors", x_label_colors)
        draw_dotplot_direct(*args, **kwargs)

    n_state = int(row["n_celltypes"]) if pd.notna(row["n_celltypes"]) else 0
    ax.text(x, y + h - 0.005, letter, fontsize=6.7, fontweight="bold", ha="left", va="top")
    ax.text(x + 0.18, y + h - 0.005, f"{lineage_title(row['lineage'])} ({n_state})", fontsize=5.75, fontweight="bold", ha="left", va="top")

    cy = y + 0.035
    ch = h - 0.20
    ax.plot([x, x + w], [cy + ch, cy + ch], color="#D8D8D8", lw=0.22)
    if mode == "wide":
        umap_size = min(ch - 0.02, max(1.05, min(2.35, w * 0.35)))
        place_panel_umap(ax, row, (x, cy + (ch - umap_size) / 2, umap_size, umap_size), f"{letter}_wide")
        dx = x + umap_size + 0.045
        draw_dp(ax, scaled, frac, (dx, cy, w - (dx - x), ch), y_label_space=0.58, x_font=DOT_FONT, y_font=DOT_FONT, max_s=15)
    elif mode == "epiTop":
        umap_size = min(ch - 0.02, 1.58)
        place_panel_umap(ax, row, (x + 0.005, cy + (ch - umap_size) / 2, umap_size, umap_size), f"{letter}_epiTop")
        dx = x + umap_size + 0.050
        draw_dp(ax, scaled, frac, (dx, cy, w - (dx - x), ch), y_label_space=0.62, x_font=DOT_FONT, y_font=DOT_FONT, max_s=15)
    elif mode == "stack":
        umap_size = min(w * 0.54, ch * 0.45)
        place_panel_umap(ax, row, (x + 0.01, cy + ch - umap_size, umap_size, umap_size), f"{letter}_stack")
        draw_dp(ax, scaled, frac, (x + 0.01, cy, w - 0.02, ch - umap_size - 0.04), y_label_space=0.52, x_font=DOT_FONT, y_font=DOT_FONT, max_s=13)
    elif mode == "smallwide":
        umap_size = min(ch - 0.02, w * 0.37)
        place_panel_umap(ax, row, (x, cy + (ch - umap_size) / 2, umap_size, umap_size), f"{letter}_smallwide")
        dx = x + umap_size + 0.035
        draw_dp(ax, scaled, frac, (dx, cy, w - (dx - x), ch), y_label_space=0.46, x_font=DOT_FONT, y_font=DOT_FONT, max_s=13)
    elif mode == "smallcompact":
        umap_size = min(ch - 0.02, w * 0.42)
        place_panel_umap(ax, row, (x, cy + (ch - umap_size) / 2, umap_size, umap_size), f"{letter}_smallcompact")
        dx = x + umap_size + 0.040
        avail_w = w - (dx - x)
        n_rows, n_cols = scaled.shape
        natural_w = min(avail_w, max(0.95, 0.145 * n_cols + 0.62))
        natural_h = min(ch, max(0.72, 0.145 * n_rows + 0.36))
        dy = cy + (ch - natural_h) / 2
        draw_dp(ax, scaled, frac, (dx, dy, natural_w, natural_h), y_label_space=0.42, x_font=DOT_FONT, y_font=DOT_FONT, max_s=14)
    elif mode == "miniStack":
        umap_size = min(w * 0.88, ch * 0.60)
        place_panel_umap(ax, row, (x + (w - umap_size) / 2, cy + ch - umap_size - 0.015, umap_size, umap_size), f"{letter}_miniStack")
        dot_h = max(0.74, ch - umap_size - 0.055)
        draw_dp(ax, scaled, frac, (x + 0.005, cy, w - 0.010, dot_h), y_label_space=0.64, x_font=DOT_FONT, y_font=DOT_FONT, max_s=14)
    elif mode == "sideTight":
        umap_size = min(ch - 0.02, w * 0.36)
        place_panel_umap(ax, row, (x, cy + (ch - umap_size) / 2, umap_size, umap_size), f"{letter}_sideTight")
        dx = x + umap_size + 0.035
        draw_dp(
            ax,
            scaled,
            frac,
            (dx, cy, w - (dx - x), ch),
            y_label_space=0.42,
            x_font=DOT_FONT,
            y_font=DOT_FONT,
            max_s=13.5,
        )
    elif mode == "tinySide":
        umap_size = min(ch - 0.02, w * 0.43)
        place_panel_umap(ax, row, (x, cy + (ch - umap_size) / 2, umap_size, umap_size), f"{letter}_tinySide")
        dx = x + umap_size + 0.030
        draw_dp(
            ax,
            scaled,
            frac,
            (dx, cy + 0.02, w - (dx - x), ch - 0.02),
            y_label_space=0.40,
            x_font=DOT_FONT,
            y_font=DOT_FONT,
            max_s=13.2,
        )

def rows_by_lineage(manifest: pd.DataFrame) -> dict[str, pd.Series]:
    return {r["lineage"]: r for _, r in manifest.iterrows()}

def draw_one_page_non_gland_top_mosaic_pdf_panel_umap(pdf: PdfPages, manifest: pd.DataFrame) -> None:
    rows = rows_by_lineage(manifest)
    fig, ax = new_page()
    ax.text(
        0.08,
        11.66,
        "Healthy lineage annotation summary",
        fontsize=5.6,
        fontweight="bold",
        ha="left",
        va="top",
    )

    margin = 0.08
    left_w = 4.86
    right_x = margin + left_w + 0.10
    right_w = PAGE_W - right_x - margin

    # Full-width primary epithelial lineage. The UMAP and dotplot are redrawn
    # at final panel size, so label fonts stay comparable across the page.
    draw_tile(ax, rows["Non-gland epithelium"], margin, 9.18, PAGE_W - 2 * margin, 2.38, "A", "epiTop", top_k=3)

    # Mixed large/small pairs avoid making every row the same height. Small
    # lineages now use side-by-side dotplots instead of bottom dotplots.
    draw_tile(ax, rows["T / NK / ILC"], margin, 6.94, left_w, 2.08, "B", "sideTight", top_k=2)
    draw_tile(ax, rows["Mural"], right_x, 6.94, right_w, 2.08, "C", "tinySide", top_k=3)

    draw_tile(ax, rows["Myeloid"], margin, 4.78, left_w, 2.00, "D", "sideTight", top_k=1)
    draw_tile(ax, rows["Neural"], right_x, 4.78, right_w, 2.00, "E", "tinySide", top_k=3)

    draw_tile(ax, rows["B / plasma"], margin, 2.75, left_w, 1.87, "F", "sideTight", top_k=1)
    draw_tile(ax, rows["Muscle"], right_x, 2.75, right_w, 1.87, "G", "tinySide", top_k=3)

    bottom_y = 0.34
    bottom_h = 2.25
    draw_tile(ax, rows["Gland epithelium"], margin, bottom_y, 3.25, bottom_h, "H", "tinySide", top_k=1)
    draw_tile(ax, rows["Endothelial"], 3.44, bottom_y, 2.47, bottom_h, "I", "tinySide", top_k=1)
    draw_tile(ax, rows["Pulp mesenchyme"], 6.02, bottom_y, 2.17, bottom_h, "J", "tinySide", top_k=2)

    pdf.savefig(fig, dpi=300)
    plt.close(fig)

def main() -> None:
    manifest = load_manifest()
    out = OUT / "Healthy_lineage_annotation_1page_A4_portrait_mosaicDotplot_nonGlandTop_curatedMarkers_panelUMAP.pdf"
    with PdfPages(out) as pdf:
        draw_one_page_non_gland_top_mosaic_pdf_panel_umap(pdf, manifest)
    print(out)

if __name__ == "__main__":
    main()
