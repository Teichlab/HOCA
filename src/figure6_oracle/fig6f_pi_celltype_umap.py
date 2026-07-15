from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


import textwrap
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from matplotlib import patheffects as pe
from matplotlib.colors import to_rgb

H5AD = Path(f"{HOCA_DATA}/scGPT/PI_annotated.h5ad")
OUTDIR = Path(f"{HOCA_DATA}/scGPT/reports/Figure6")
LARGE_PREFIX = OUTDIR / "PI_large_celltype_umap"
FINE_PREFIX = OUTDIR / "PI_fined_celltype_umap"
SAMPLE_PREFIX = OUTDIR / "PI_sample_id_umap"
COUNTS = OUTDIR / "PI_celltype_umap_counts.tsv"

UMAP_KEY = "X_umap"
LARGE_LABEL_FONTSIZE = 6.4
FINE_LABEL_FONTSIZE = 5.8
RANDOM_SEED = 20260518

def color_pool(n: int) -> list[tuple[float, float, float]]:
    names = ["tab20", "tab20b", "tab20c", "Set3", "Dark2", "Paired"]
    colors: list[tuple[float, float, float]] = []
    for name in names:
        cmap = mpl.colormaps[name]
        if hasattr(cmap, "colors"):
            colors.extend([tuple(to_rgb(c)) for c in cmap.colors])
        else:
            colors.extend([tuple(to_rgb(cmap(i))) for i in np.linspace(0, 1, 20)])
        if len(colors) >= n:
            break
    return colors[:n]

def balanced_tab20b(n: int) -> list[tuple[float, float, float]]:
    tab20b = [tuple(to_rgb(c)) for c in mpl.colormaps["tab20b"].colors]
    order = [0, 4, 8, 12, 16, 2, 6, 10, 14, 18, 1, 5, 9, 13, 17, 3, 7, 11, 15, 19]
    return [tab20b[i] for i in order[:n]]

def darken(color: tuple[float, float, float], factor: float = 0.42) -> tuple[float, float, float]:
    rgb = np.asarray(color)
    return tuple(np.clip(rgb * factor, 0, 1))

def wrap_label(label: str, width: int = 18) -> str:
    label = label.replace(" endothelial ", " endothelial\n")
    label = label.replace(" keratinocyte", "\nkeratinocyte")
    label = label.replace(" fibroblast", "\nfibroblast")
    label = label.replace(" monocyte", "\nmonocyte")
    label = label.replace(" macrophage", "\nmacrophage")
    label = label.replace(" Neutrophil", "\nNeutrophil")
    if "\n" in label:
        return "\n".join(textwrap.fill(part, width=width, break_long_words=False) for part in label.split("\n"))
    return textwrap.fill(label, width=width, break_long_words=False)

def robust_center(points: np.ndarray) -> np.ndarray:
    if points.shape[0] == 1:
        return points[0]
    center = np.median(points, axis=0)
    d = np.sum((points - center) ** 2, axis=1)
    keep = points[d <= np.quantile(d, 0.8)]
    if keep.shape[0] >= 3:
        center = np.median(keep, axis=0)
    return center

def estimate_label_boxes(
    labels: list[str],
    x_range: float,
    y_range: float,
    fig_size: float,
    fontsize: float,
) -> tuple[np.ndarray, np.ndarray]:
    widths = []
    heights = []
    for label in labels:
        lines = label.split("\n")
        max_chars = max(len(line) for line in lines)
        n_lines = len(lines)
        width_in = max_chars * fontsize / 72.0 * 0.52
        height_in = n_lines * fontsize / 72.0 * 1.12
        widths.append(width_in / fig_size * x_range)
        heights.append(height_in / fig_size * y_range)
    return np.asarray(widths), np.asarray(heights)

def repel_positions(
    anchors: np.ndarray,
    labels: list[str],
    x_range: float,
    y_range: float,
    fig_size: float,
    fontsize: float,
    max_shift_frac: float,
) -> np.ndarray:
    pos = anchors.astype(float).copy()
    widths, heights = estimate_label_boxes(labels, x_range, y_range, fig_size, fontsize)
    rng = np.random.default_rng(RANDOM_SEED)
    pos += rng.normal(scale=[x_range * 0.001, y_range * 0.001], size=pos.shape)
    max_shift = np.array([x_range * max_shift_frac, y_range * max_shift_frac])

    for _ in range(380):
        force = np.zeros_like(pos)
        for i in range(len(pos)):
            for j in range(i + 1, len(pos)):
                dx = pos[i, 0] - pos[j, 0]
                dy = pos[i, 1] - pos[j, 1]
                ox = (widths[i] + widths[j]) * 0.55 - abs(dx)
                oy = (heights[i] + heights[j]) * 0.64 - abs(dy)
                if ox > 0 and oy > 0:
                    vec = np.array([dx, dy], dtype=float)
                    norm = np.linalg.norm(vec)
                    if norm < 1e-8:
                        vec = rng.normal(size=2)
                        norm = np.linalg.norm(vec)
                    direction = vec / norm
                    push = direction * min(ox / max(x_range, 1e-6), oy / max(y_range, 1e-6)) * 0.36
                    push *= np.array([x_range, y_range])
                    force[i] += push
                    force[j] -= push
        force += (anchors - pos) * 0.018
        pos += force
        delta = np.clip(pos - anchors, -max_shift, max_shift)
        pos = anchors + delta
    return pos

def pixel_repel_texts(
    fig: plt.Figure,
    ax: plt.Axes,
    texts: list[plt.Text],
    anchors: np.ndarray,
    max_shift_frac: float,
    n_iter: int = 120,
) -> None:
    """Second-pass label repel using actual rendered text boxes."""
    rng = np.random.default_rng(RANDOM_SEED)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax_box = ax.get_window_extent(renderer=renderer)
    anchor_px = ax.transData.transform(anchors)
    pos_px = ax.transData.transform([text.get_position() for text in texts])
    max_shift = np.array([ax_box.width * max_shift_frac, ax_box.height * max_shift_frac])

    for _ in range(n_iter):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        boxes = [text.get_window_extent(renderer=renderer).expanded(1.04, 1.12) for text in texts]
        force = np.zeros_like(pos_px)
        centers = np.array([[(box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2] for box in boxes])

        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                ox = min(boxes[i].x1, boxes[j].x1) - max(boxes[i].x0, boxes[j].x0)
                oy = min(boxes[i].y1, boxes[j].y1) - max(boxes[i].y0, boxes[j].y0)
                if ox <= 0 or oy <= 0:
                    continue
                vec = centers[i] - centers[j]
                if np.linalg.norm(vec) < 1e-6:
                    vec = rng.normal(size=2)
                vec = vec / np.linalg.norm(vec)
                # Push in the direction of current separation, scaled by overlap.
                push = vec * max(min(ox, oy), 1.0) * 0.18
                force[i] += push
                force[j] -= push

        force += (anchor_px - pos_px) * 0.010
        pos_px += force
        delta = np.clip(pos_px - anchor_px, -max_shift, max_shift)
        pos_px = anchor_px + delta
        data_pos = ax.transData.inverted().transform(pos_px)
        for text, (x, y) in zip(texts, data_pos, strict=False):
            text.set_position((x, y))

def plot_umap(
    adata: sc.AnnData,
    column: str,
    prefix: Path,
    fig_size: float,
    point_size: float,
    label_wrap: int,
    max_shift_frac: float,
    label_min_cells: int,
    label_fontsize: float,
    label_stroke_width: float,
) -> pd.DataFrame:
    if UMAP_KEY not in adata.obsm:
        raise KeyError(f"Missing adata.obsm['{UMAP_KEY}']")
    if column not in adata.obs:
        raise KeyError(f"Missing adata.obs['{column}']")

    xy = np.asarray(adata.obsm[UMAP_KEY])
    labels = adata.obs[column].astype(str).to_numpy()
    counts = pd.Series(labels).value_counts()
    categories = counts.index.tolist()
    colors = dict(zip(categories, color_pool(len(categories)), strict=False))

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.0,
        }
    )

    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")

    for cat in categories:
        mask = labels == cat
        ax.scatter(
            xy[mask, 0],
            xy[mask, 1],
            s=point_size,
            c=[colors[cat]],
            alpha=0.86,
            linewidths=0,
            rasterized=True,
        )

    x_min, x_max = float(np.min(xy[:, 0])), float(np.max(xy[:, 0]))
    y_min, y_max = float(np.min(xy[:, 1])), float(np.max(xy[:, 1]))
    x_pad = (x_max - x_min) * 0.040
    y_pad = (y_max - y_min) * 0.040
    ax.set_xlim(x_min - x_pad, x_max + x_pad)
    ax.set_ylim(y_min - y_pad, y_max + y_pad)
    ax.set_aspect("equal", adjustable="box")

    anchors = []
    wrapped_labels = []
    label_categories = [cat for cat in categories if int(counts.loc[cat]) >= label_min_cells]
    for cat in label_categories:
        pts = xy[labels == cat]
        anchors.append(robust_center(pts))
        wrapped_labels.append(wrap_label(cat, width=label_wrap))
    anchors_arr = np.vstack(anchors)
    x_range = (x_max - x_min) + 2 * x_pad
    y_range = (y_max - y_min) + 2 * y_pad
    label_pos = repel_positions(
        anchors_arr,
        wrapped_labels,
        x_range=x_range,
        y_range=y_range,
        fig_size=fig_size,
        fontsize=label_fontsize,
        max_shift_frac=max_shift_frac,
    )

    text_artists = []
    for cat, text, pos in zip(label_categories, wrapped_labels, label_pos, strict=False):
        text_artists.append(
            ax.text(
            pos[0],
            pos[1],
            text,
            ha="center",
            va="center",
            fontsize=label_fontsize,
            color=darken(colors[cat]),
            linespacing=0.92,
            path_effects=[pe.Stroke(linewidth=label_stroke_width, foreground="white"), pe.Normal()],
            zorder=20,
            )
        )
    pixel_repel_texts(fig, ax, text_artists, anchors_arr, max_shift_frac=max_shift_frac * 1.25)

    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.015, top=0.985)
    fig.savefig(prefix.with_suffix(".pdf"), dpi=450)
    fig.savefig(prefix.with_suffix(".png"), dpi=450)
    plt.close(fig)

    return pd.DataFrame({"column": column, "label": counts.index, "n_cells": counts.values})

def sort_sample_ids(values: list[str]) -> list[str]:
    def key(x: str) -> tuple[str, int]:
        prefix = "".join(ch for ch in x if not ch.isdigit())
        suffix = "".join(ch for ch in x if ch.isdigit())
        return (prefix, int(suffix) if suffix else -1)

    return sorted(values, key=key)

def plot_umap_with_legend(
    adata: sc.AnnData,
    column: str,
    prefix: Path,
    fig_size: float,
    point_size: float,
    point_alpha: float,
) -> pd.DataFrame:
    if UMAP_KEY not in adata.obsm:
        raise KeyError(f"Missing adata.obsm['{UMAP_KEY}']")
    if column not in adata.obs:
        raise KeyError(f"Missing adata.obs['{column}']")

    xy = np.asarray(adata.obsm[UMAP_KEY])
    labels = adata.obs[column].astype(str).to_numpy()
    counts = pd.Series(labels).value_counts()
    categories = sort_sample_ids(counts.index.tolist())
    colors = dict(zip(categories, balanced_tab20b(len(categories)), strict=False))

    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    for cat in categories:
        mask = labels == cat
        ax.scatter(
            xy[mask, 0],
            xy[mask, 1],
            s=point_size,
            c=[colors[cat]],
            alpha=point_alpha,
            linewidths=0,
            rasterized=True,
            label=cat,
        )

    x_min, x_max = float(np.min(xy[:, 0])), float(np.max(xy[:, 0]))
    y_min, y_max = float(np.min(xy[:, 1])), float(np.max(xy[:, 1]))
    x_pad = (x_max - x_min) * 0.040
    y_pad = (y_max - y_min) * 0.040
    ax.set_xlim(x_min - x_pad, x_max + x_pad)
    ax.set_ylim(y_min - y_pad, y_max + y_pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=False,
        markerscale=4.2,
        handlelength=0.9,
        handletextpad=0.35,
        borderpad=0.0,
        labelspacing=0.55,
        fontsize=6.2,
    )
    fig.subplots_adjust(left=0.015, right=0.785, bottom=0.015, top=0.985)
    fig.savefig(prefix.with_suffix(".pdf"), dpi=450)
    fig.savefig(prefix.with_suffix(".png"), dpi=450)
    plt.close(fig)

    out = counts.reindex(categories).reset_index()
    out.columns = ["label", "n_cells"]
    out.insert(0, "column", column)
    return out

def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    adata = sc.read_h5ad(H5AD)
    large_counts = plot_umap(
        adata,
        "large_celltype",
        LARGE_PREFIX,
        fig_size=4.8,
        point_size=1.0,
        label_wrap=13,
        max_shift_frac=0.080,
        label_min_cells=1,
        label_fontsize=LARGE_LABEL_FONTSIZE,
        label_stroke_width=2.15,
    )
    fine_counts = plot_umap(
        adata,
        "fined_celltype",
        FINE_PREFIX,
        fig_size=9.6,
        point_size=2.0,
        label_wrap=14,
        max_shift_frac=0.235,
        label_min_cells=20,
        label_fontsize=FINE_LABEL_FONTSIZE,
        label_stroke_width=1.20,
    )
    sample_counts = plot_umap_with_legend(
        adata,
        "sample_id",
        SAMPLE_PREFIX,
        fig_size=4.8,
        point_size=0.42,
        point_alpha=0.58,
    )
    pd.concat([large_counts, fine_counts, sample_counts], ignore_index=True).to_csv(COUNTS, sep="\t", index=False)
    print(LARGE_PREFIX.with_suffix(".pdf"))
    print(FINE_PREFIX.with_suffix(".pdf"))
    print(SAMPLE_PREFIX.with_suffix(".pdf"))
    print(COUNTS)

if __name__ == "__main__":
    main()
