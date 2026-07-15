#!/usr/bin/env python3

"""Portrait A4 layouts for the HOCA lineage annotation supplements."""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path
import subprocess
import sys

import matplotlib as mpl

mpl.use("Agg")
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "DejaVu Sans"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(f"{HOCA_DATA}/h5ad")
INTERMEDIATE = ROOT / "supplement_lineage_layout_intermediate"
RESOURCES = Path(os.environ.get("HOCA_PKG", ".")) / "resources"
OUT = ROOT / "supplement_lineage_layout_portrait"
CACHE = OUT / "render_cache"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from plot_lineage_umaps_cns import display_label  # noqa: E402

PAGE_W, PAGE_H = 8.27, 11.69  # A4 portrait, inches
MIN_FONT = 5.5

def render_pdf(pdf: Path, dpi: int = 230) -> Path:
    safe = pdf.as_posix().replace("/", "__").replace(" ", "_")
    png = CACHE / f"{safe}.dpi{dpi}.png"
    if png.exists() and png.stat().st_mtime >= pdf.stat().st_mtime:
        return png
    tmp = CACHE / f"{safe}.tmp.png"
    cmd = [
        "gs",
        "-dSAFER",
        "-dBATCH",
        "-dNOPAUSE",
        "-dFirstPage=1",
        "-dLastPage=1",
        "-sDEVICE=pngalpha",
        f"-r{dpi}",
        f"-sOutputFile={tmp}",
        str(pdf),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    crop_to_content(tmp, png)
    tmp.unlink(missing_ok=True)
    return png

def crop_to_content(src: Path, dst: Path, pad: int = 22) -> None:
    img = Image.open(src).convert("RGBA")
    arr = np.asarray(img)
    alpha = arr[..., 3]
    rgb = arr[..., :3]
    non_transparent = alpha > 10
    non_white = np.any(rgb < 246, axis=2) & non_transparent
    mask = non_white if non_white.sum() > 20 else non_transparent
    ys, xs = np.where(mask)
    if len(xs) == 0:
        img.save(dst)
        return
    x0 = max(0, xs.min() - pad)
    x1 = min(img.width, xs.max() + pad)
    y0 = max(0, ys.min() - pad)
    y1 = min(img.height, ys.max() + pad)
    img.crop((x0, y0, x1, y1)).save(dst)

def place_image(ax, pdf: Path, box: tuple[float, float, float, float], dpi: int = 230) -> None:
    png = render_pdf(pdf, dpi=dpi)
    img = Image.open(png).convert("RGBA")
    x, y, w, h = box
    iw, ih = img.size
    scale = min(w / iw, h / ih)
    dw = iw * scale
    dh = ih * scale
    x0 = x + (w - dw) / 2
    y0 = y + (h - dh) / 2
    ax.imshow(img, extent=(x0, x0 + dw, y0, y0 + dh), interpolation="lanczos")

def load_manifest() -> pd.DataFrame:
    manifest = pd.read_csv(RESOURCES / "lineage_annotation_layout_manifest.tsv", sep="\t")
    complexity = pd.read_csv(RESOURCES / "lineage_layout_complexity_summary.tsv", sep="\t")
    cols = ["group", "lineage", "n_celltypes", "n_unique_marker_genes", "n_marker_rows", "layout_class"]
    return manifest.merge(complexity[cols], on=["group", "lineage"], how="left")

def top3_path(row: pd.Series) -> Path | None:
    if "non_gland_epi_combined" in str(row["umap_pdf"]):
        p = ROOT / "non_gland_epi_combined_scVI/tables/Joint_non_gland_epi_combined_Annotated_curated_top3_markers.tsv"
        return p if p.exists() else None
    dot = str(row.get("dotplot_pdf", ""))
    if not dot or dot == "nan":
        return None
    p = ROOT / "lineage_exclusive_markers/tables" / Path(dot).name.replace("_dotplot.pdf", ".tsv")
    return p if p.exists() else None

def marker_table(row: pd.Series) -> pd.DataFrame:
    p = top3_path(row)
    if p is None:
        return pd.DataFrame(columns=["cluster", "display_cluster", "marker_1", "marker_2", "marker_3", "n_cells"])
    df = pd.read_csv(p, sep="\t")
    if "cluster" not in df.columns or "gene" not in df.columns:
        return pd.DataFrame(columns=["cluster", "display_cluster", "marker_1", "marker_2", "marker_3", "n_cells"])
    rank_col = "selected_rank" if "selected_rank" in df.columns else "rank"
    df = df.sort_values(["cluster", rank_col])
    rows = []
    for cluster, sub in df.groupby("cluster", sort=False):
        genes = sub["gene"].astype(str).head(3).tolist()
        n_cells = int(sub["n_cells"].dropna().iloc[0]) if "n_cells" in sub.columns and len(sub["n_cells"].dropna()) else np.nan
        rows.append(
            {
                "cluster": cluster,
                "display_cluster": display_label(cluster),
                "marker_1": genes[0] if len(genes) > 0 else "",
                "marker_2": genes[1] if len(genes) > 1 else "",
                "marker_3": genes[2] if len(genes) > 2 else "",
                "n_cells": n_cells,
            }
        )
    return pd.DataFrame(rows)

def new_page() -> tuple[plt.Figure, plt.Axes]:
    fig = plt.figure(figsize=(PAGE_W, PAGE_H), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, PAGE_W)
    ax.set_ylim(0, PAGE_H)
    ax.axis("off")
    return fig, ax

def draw_header(ax, title: str, subtitle: str = "") -> None:
    ax.text(0.38, 11.38, title, fontsize=10.2, fontweight="bold", ha="left", va="top")
    if subtitle:
        ax.text(0.38, 11.12, subtitle, fontsize=5.8, color="#555555", ha="left", va="top")
    ax.plot([0.38, 7.90], [10.94, 10.94], color="#D4D4D4", lw=0.45)

def draw_marker_table(ax, table: pd.DataFrame, box: tuple[float, float, float, float], title: str) -> None:
    x, y, w, h = box
    ax.text(x, y + h + 0.12, title, fontsize=7.0, fontweight="bold", ha="left", va="bottom")
    if table.empty:
        ax.text(x + w / 2, y + h / 2, "Marker table not available", fontsize=7, color="#777777", ha="center", va="center")
        return
    n = len(table)
    row_h = min(0.205, h / max(n + 1.1, 1))
    font = max(MIN_FONT, min(6.3, row_h * 72 * 0.50))
    col_w = [w * 0.44, w * 0.17, w * 0.17, w * 0.17, w * 0.05]
    xs = np.cumsum([x] + col_w)
    y_top = y + h
    headers = ["Cell state", "M1", "M2", "M3", "n"]
    for j, lab in enumerate(headers):
        ax.text(xs[j] + 0.02, y_top, lab, fontsize=font, fontweight="bold", ha="left", va="top")
    ax.plot([x, x + w], [y_top - row_h * 0.55, y_top - row_h * 0.55], color="#CFCFCF", lw=0.45)
    for i, r in enumerate(table.itertuples(index=False), start=1):
        yy = y_top - row_h * (i + 0.15)
        if i % 2 == 0:
            ax.add_patch(plt.Rectangle((x, yy - row_h * 0.48), w, row_h * 0.92, facecolor="#F7F7F7", edgecolor="none", zorder=-1))
        cl = str(r.display_cluster)
        if len(cl) > 27:
            cl = cl[:26] + "."
        ax.text(xs[0] + 0.02, yy, cl, fontsize=font, ha="left", va="center", color="#222222")
        ax.text(xs[1] + 0.02, yy, str(r.marker_1), fontsize=font, ha="left", va="center", color="#111111")
        ax.text(xs[2] + 0.02, yy, str(r.marker_2), fontsize=font, ha="left", va="center", color="#111111")
        ax.text(xs[3] + 0.02, yy, str(r.marker_3), fontsize=font, ha="left", va="center", color="#111111")
        n_text = "" if pd.isna(r.n_cells) else f"{int(r.n_cells)/1000:.1f}k" if int(r.n_cells) >= 1000 else str(int(r.n_cells))
        ax.text(xs[4] + 0.02, yy, n_text, fontsize=font, ha="left", va="center", color="#444444")

def draw_full_portrait_card(ax, row: pd.Series) -> None:
    n_state = int(row["n_celltypes"]) if pd.notna(row["n_celltypes"]) else 0
    n_gene = int(row["n_unique_marker_genes"]) if pd.notna(row["n_unique_marker_genes"]) else 0
    draw_header(
        ax,
        f"{row['group']} lineage annotation | {row['lineage']}",
        f"{n_state} cell states; {n_gene} unique top-marker genes; portrait A4 target minimum font: 5.5 pt.",
    )
    # UMAP height is reduced slightly for complex lineages so the marker table
    # still has enough row height for 5.5 pt text.
    complex_like = n_state > 22
    umap_size = 4.75 if complex_like else 5.20
    umap_x = (PAGE_W - umap_size) / 2
    umap_y = 10.62 - umap_size
    ax.text(0.45, 10.72, "a", fontsize=8.4, fontweight="bold", ha="left", va="top")
    ax.text(0.72, 10.72, "UMAP annotation", fontsize=7.2, fontweight="bold", ha="left", va="top")
    place_image(ax, ROOT / row["umap_pdf"], (umap_x, umap_y, umap_size, umap_size), dpi=240)

    table_y = 0.60
    table_h = max(3.85, umap_y - 1.02)
    ax.text(0.45, table_y + table_h + 0.38, "b", fontsize=8.4, fontweight="bold", ha="left", va="top")
    draw_marker_table(ax, marker_table(row), (0.62, table_y, 7.05, table_h), "Compact top markers")

def draw_half_portrait_card(ax, row: pd.Series, y0: float) -> None:
    ax.text(0.42, y0 + 5.02, f"{row['group']} | {row['lineage']}", fontsize=7.7, fontweight="bold", ha="left", va="top")
    ax.text(0.42, y0 + 4.80, f"{int(row['n_celltypes']) if pd.notna(row['n_celltypes']) else 'NA'} cell states", fontsize=5.5, color="#555555", ha="left", va="top")
    place_image(ax, ROOT / row["umap_pdf"], (0.42, y0 + 1.63, 3.05, 3.05), dpi=210)
    draw_marker_table(ax, marker_table(row), (3.70, y0 + 0.58, 4.08, 4.10), "Top markers")
