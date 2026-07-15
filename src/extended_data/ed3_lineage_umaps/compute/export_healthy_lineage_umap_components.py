#!/usr/bin/env python3

"""Export per-lineage UMAP and dot plot component PDFs for the healthy mosaic."""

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

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib import font_manager
import numpy as np
import pandas as pd
from adjustText import adjust_text

_SRC = next(p for p in Path(__file__).resolve().parents if (p / "_shared").is_dir())
_ED3 = _SRC / "extended_data" / "ed3_lineage_umaps"
sys.path.insert(0, str(_ED3))
sys.path.insert(0, str(_ED3 / "compute"))
import ed3abcdefghi_healthy_lineage_dotplot_mosaic as m  # noqa: E402
_SHARED = next(p / "_shared" for p in Path(__file__).resolve().parents if (p / "_shared").is_dir())
sys.path.insert(0, str(_SHARED))
from make_healthy_lineage_2page_dotplot_layout import filter_obs  # noqa: E402
from plot_lineage_umaps_cns import transform_umap_to_square  # noqa: E402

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

SCALE = 1.55
POINT_SCALE = 0.82
LABEL_FONT = 6.2
LABEL_STROKE = 1.02
OUT_DIR = m.OUT / "components_healthy_lineage_umap_dotplot"
OUT_DIR.mkdir(parents=True, exist_ok=True)

UMAP_COORD_H5AD_OVERRIDE = {
    "Gland epithelium": Path(
        f"{HOCA_DATA}/h5ad/healthy_subset/Healthy_gland_epithelium_well_annotated_clean.h5ad"
    ),
}

PANEL_SPECS = [
    ("A", "Non-gland epithelium", 3, 1.58),
    ("B", "T / NK / ILC", 2, 1.75),
    ("C", "Mural", 3, 1.354),
    ("D", "Myeloid", 1, 1.75),
    ("E", "Neural", 3, 1.354),
    ("F", "B / plasma", 1, 1.65),
    ("G", "Muscle", 3, 1.354),
    ("H", "Gland epithelium", 1, 1.398),
    ("I", "Endothelial", 1, 1.062),
    ("J", "Pulp mesenchyme", 2, 0.933),
]

def safe_name(text: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in text).strip("_")

def rows_by_lineage(manifest: pd.DataFrame) -> dict[str, pd.Series]:
    return {str(r["lineage"]): r for _, r in manifest.iterrows()}

def vector_umap_pdf(row: pd.Series, letter: str, side_in: float) -> Path:
    lineage = str(row["lineage"])
    h5ad_path = m.HEALTHY_H5AD[lineage]
    coord_h5ad_path = UMAP_COORD_H5AD_OVERRIDE.get(lineage, h5ad_path)
    out = OUT_DIR / f"{letter}_{safe_name(lineage)}_UMAP_{side_in:.2f}in.pdf"

    a = ad.read_h5ad(coord_h5ad_path, backed="r")
    label_col = "celltype_level4"
    obs = a.obs.copy()
    obs[label_col] = obs[label_col].astype(str)
    keep = filter_obs(obs, lineage, label_col)
    labels = obs.loc[keep, label_col].astype("string").fillna("NA").astype(str)
    coords = np.asarray(a.obsm["X_umap"], dtype=np.float32)[keep.to_numpy()]
    if hasattr(a, "file") and a.file is not None:
        a.file.close()

    coords = m.orient_umap_coords(lineage, transform_umap_to_square(coords))
    counts = labels.value_counts()
    palette, label_colors, _ = m._read_umap_tables(h5ad_path)
    fallback_colors = plt.get_cmap("tab20").colors
    for i, lab in enumerate(counts.index.astype(str)):
        palette.setdefault(lab, mpl.colors.to_hex(fallback_colors[i % len(fallback_colors)]))
        label_colors.setdefault(lab, "#333333")

    fig, ax = plt.subplots(figsize=(side_in, side_in), facecolor="none")
    fig.patch.set_alpha(0)
    ax.set_facecolor((1, 1, 1, 0))

    point_size = float(np.clip((side_in / 1.65) * 72000.0 / max(len(labels), 1), 0.58, 7.5)) * POINT_SCALE
    if len(labels) < 5000:
        point_size = float(np.clip((side_in / 1.65) * 15000.0 / max(len(labels), 1), 3.3, 8.0)) * POINT_SCALE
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
            rasterized=False,
            antialiaseds=False,
            zorder=1,
        )

    min_label_cells = max(20, int(len(labels) * 0.0004))
    texts = []
    anchors = []
    for lab, n in counts.items():
        if n < min_label_cells:
            continue
        lab = str(lab)
        sub = coords[labels.eq(lab).to_numpy()]
        x0, y0 = float(np.median(sub[:, 0])), float(np.median(sub[:, 1]))
        color = label_colors.get(lab, "#333333")
        txt = ax.text(
            x0,
            y0,
            m.umap_panel_label(lab),
            ha="center",
            va="center",
            fontsize=LABEL_FONT,
            fontweight="bold",
            color=color,
            path_effects=[pe.withStroke(linewidth=LABEL_STROKE, foreground="white", alpha=0.95)],
            clip_on=False,
            zorder=5,
        )
        texts.append(txt)
        anchors.append((x0, y0, color))

    ax.set_xlim(-0.035, 1.035)
    ax.set_ylim(-0.035, 1.035)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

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
    for txt, (x0, y0, color) in zip(texts, anchors):
        xp, yp = txt.get_position()
        if np.hypot(xp - x0, yp - y0) > 0.065:
            ax.plot([x0, xp], [y0, yp], color=color, linewidth=0.30, alpha=0.50, zorder=2, clip_on=False)
            txt.set_zorder(5)

    ax.set_xlim(-0.035, 1.035)
    ax.set_ylim(-0.035, 1.035)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.savefig(out, transparent=True)
    plt.close(fig)
    return out

def save_dotplot_pdf(row: pd.Series, letter: str, lineage: str, top_k: int) -> Path:
    scaled, frac = m.dot_matrices(row, top_k=top_k)
    n_rows, n_cols = scaled.shape
    y_label_space = 0.82 if n_rows >= 12 else 0.62
    grid_w = max(0.50, n_cols * 0.125)
    grid_h = max(0.45, n_rows * 0.105)
    fig_w = y_label_space + grid_w + 0.10
    fig_h = grid_h + 0.52
    out = OUT_DIR / f"{letter}_{safe_name(lineage)}_dotplot_top{top_k}.pdf"
    y_label_colors, x_label_colors = m.dotplot_label_color_maps(row, scaled, top_k)

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="none")
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.axis("off")
    m.draw_dotplot_direct(
        ax,
        scaled,
        frac,
        (0.03, 0.03, fig_w - 0.06, fig_h - 0.06),
        y_label_space=y_label_space,
        x_font=m.DOT_FONT,
        y_font=m.DOT_FONT,
        max_s=14.5,
        target_col_w=0.125,
        target_row_h=0.105,
        y_label_colors=y_label_colors,
        x_label_colors=x_label_colors,
    )
    fig.savefig(out, transparent=True)
    plt.close(fig)
    return out

def main() -> None:
    manifest = m.load_manifest()
    rows = rows_by_lineage(manifest)
    out_rows = []
    for letter, lineage, top_k, side in PANEL_SPECS:
        row = rows[lineage]
        umap_side = side * SCALE
        umap_pdf = vector_umap_pdf(row, letter, umap_side)
        dotplot_pdf = save_dotplot_pdf(row, letter, lineage, top_k)
        out_rows.append(
            {
                "letter": letter,
                "lineage": lineage,
                "display_lineage": m.lineage_title(lineage),
                "umap_side_in": umap_side,
                "umap_scale": SCALE,
                "umap_pdf": str(umap_pdf),
                "dotplot_pdf": str(dotplot_pdf),
                "source_h5ad": str(m.HEALTHY_H5AD[lineage]),
                "umap_coordinate_h5ad": str(UMAP_COORD_H5AD_OVERRIDE.get(lineage, m.HEALTHY_H5AD[lineage])),
                "vector_points": True,
                "transparent_background": True,
                "font_family": "Liberation Sans",
                "font_fallback": "Arial, DejaVu Sans",
            }
        )
        print(umap_pdf, flush=True)
    df = pd.DataFrame(out_rows)
    manifest_path = OUT_DIR / "component_manifest.tsv"
    df.to_csv(manifest_path, sep="\t", index=False)
    print(OUT_DIR)
    print(manifest_path)

if __name__ == "__main__":
    main()
