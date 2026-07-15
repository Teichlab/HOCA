#!/usr/bin/env python
"""Fig. 4e-g: the mural compartment in disease.

All three read the annotated mural object: the state UMAP (e), the healthy/disease
split per state (f), and the matrix-signature ridge (g).
"""

from __future__ import annotations
import os
from pathlib import Path
import h5py
import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


HOCA_DATA = os.environ.get("HOCA_DATA", "data")
mpl.use("Agg")
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)
H5AD = Path(f"{HOCA_DATA}/h5ad/Joint_mural_annotated.h5ad")
FIG_DIR = Path(f"{HOCA_DATA}/h5ad/figures")
STEM = "Joint_mural_Annotated_umap"
MANIFEST = FIG_DIR / f"{STEM}_manifest.tsv"
PALETTE = FIG_DIR / f"{STEM}_palette.tsv"
LABEL_POSITIONS = FIG_DIR / f"{STEM}_label_positions.tsv"
CELL_COUNTS = FIG_DIR / f"{STEM}_cell_counts.tsv"
PDF = FIG_DIR / f"{STEM}.pdf"
PNG = FIG_DIR / f"{STEM}.png"
LABEL_ABBREV = {
    "CCL19+ pericyte": "CCL19+ peri.",
}
def decode(values) -> list[str]:
    return [x.decode() if isinstance(x, bytes) else str(x) for x in values]
def read_obs_category(handle: h5py.File, key: str) -> np.ndarray:
    node = handle["obs"][key]
    codes = node["codes"][:]
    categories = np.array(decode(node["categories"][:]), dtype=object)
    out = np.empty(len(codes), dtype=object)
    valid = codes >= 0
    out[~valid] = ""
    out[valid] = categories[codes[valid]]
    return out
def lighten(color: str, amount: float) -> tuple[float, float, float]:
    rgb = np.array(mcolors.to_rgb(color), dtype=float)
    return tuple(rgb + (1.0 - rgb) * amount)
def darken(color: str, factor: float) -> tuple[float, float, float]:
    rgb = np.array(mcolors.to_rgb(color), dtype=float)
    return tuple(np.clip(rgb * factor, 0.0, 1.0))


def darken_hex(hex_color: str, factor: float = 0.78) -> str:
    hex_color = hex_color.lstrip("#")
    rgb = np.array([int(hex_color[i : i + 2], 16) for i in (0, 2, 4)], dtype=float)
    rgb = rgb * factor
    return "#" + "".join(f"{int(round(v)):02X}" for v in np.clip(rgb, 0, 255))
def apply_y_scale(coords: np.ndarray, scale: float) -> np.ndarray:
    out = coords.copy()
    midpoint = (float(out[:, 1].min()) + float(out[:, 1].max())) / 2.0
    out[:, 1] = midpoint + (out[:, 1] - midpoint) * scale
    return out
def panel_e() -> None:
    manifest = pd.read_csv(MANIFEST, sep="\t").iloc[0]
    label_col = str(manifest["plot_column"])
    umap_key = str(manifest["umap_key"])
    point_size = float(manifest["point_size"])
    point_alpha = float(manifest["alpha"])
    lighten_amount = float(manifest["point_color_lighten_amount"])
    label_darken_factor = float(manifest["label_darken_factor"])
    label_font_size = 16.5
    label_stroke_width = 2.3
    y_scale = float(manifest["umap2_plot_scale"])
    draw_seed = int(manifest["random_seed_for_draw_order"])

    palette = pd.read_csv(PALETTE, sep="\t")
    label_positions = pd.read_csv(LABEL_POSITIONS, sep="\t")

    palette["display_label"] = palette.apply(
        lambda row: LABEL_ABBREV.get(str(row[label_col]), row["display_label"]),
        axis=1,
    )
    label_positions["display_label"] = label_positions.apply(
        lambda row: LABEL_ABBREV.get(str(row[label_col]), row["display_label"]),
        axis=1,
    )
    color_by_label = dict(zip(palette[label_col].astype(str), palette["color"].astype(str)))

    with h5py.File(H5AD, "r") as handle:
        coords = np.asarray(handle["obsm"][umap_key][:], dtype=np.float32)
        labels = read_obs_category(handle, label_col)

    coords = apply_y_scale(coords, y_scale)
    mask = np.isin(labels, palette[label_col].astype(str).to_numpy())
    coords = coords[mask]
    labels = labels[mask]

    colors = np.array([lighten(color_by_label[str(label)], lighten_amount) for label in labels], dtype=float)
    order = np.random.default_rng(draw_seed).permutation(len(labels))

    fig, ax = plt.subplots(figsize=(8.2, 8.2))
    fig.patch.set_alpha(0.0)
    ax.set_facecolor((1, 1, 1, 0))
    ax.scatter(
        coords[order, 0],
        coords[order, 1],
        s=point_size,
        c=colors[order],
        alpha=point_alpha,
        linewidths=0,
        rasterized=True,
        antialiaseds=False,
    )

    for row in label_positions.itertuples(index=False):
        color = color_by_label[str(getattr(row, label_col))]
        text = ax.text(
            float(row.final_x),
            float(row.final_y),
            str(row.display_label),
            ha="center",
            va="center",
            fontsize=label_font_size,
            fontweight="bold",
            color=darken(color, label_darken_factor),
            path_effects=[pe.withStroke(linewidth=label_stroke_width, foreground="white", alpha=0.96)],
            zorder=5,
        )
        text.set_clip_on(False)

    x_min, x_max = float(coords[:, 0].min()), float(coords[:, 0].max())
    y_min, y_max = float(coords[:, 1].min()), float(coords[:, 1].max())
    x_pad = (x_max - x_min) * 0.035
    y_pad = (y_max - y_min) * 0.035
    ax.set_xlim(x_min - x_pad, x_max + x_pad)
    ax.set_ylim(y_min - y_pad, y_max + y_pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)

    fig.savefig(PDF, dpi=300, transparent=True)
    fig.savefig(PNG, dpi=420, transparent=True)
    plt.close(fig)

    palette.to_csv(PALETTE, sep="\t", index=False)
    label_positions.to_csv(LABEL_POSITIONS, sep="\t", index=False)
    manifest_out = pd.DataFrame([manifest.to_dict()])
    manifest_out.loc[0, "label_font_size"] = label_font_size
    manifest_out.loc[0, "label_stroke_width"] = label_stroke_width
    manifest_out.to_csv(MANIFEST, sep="\t", index=False)
    counts = pd.Series(labels).value_counts().rename_axis(label_col).reset_index(name="n_cells")
    counts.to_csv(CELL_COUNTS, sep="\t", index=False)
    print(PDF)
    print(PNG)

PROPORTIONS_F = FIG_DIR / f"{STEM}_state_proportions.tsv"
OUT_F = FIG_DIR / "Joint_mural_state_proportions_stacked_bar.pdf"

def panel_f() -> None:
    mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans"})
    prop = pd.read_csv(PROPORTIONS_F, sep="\t")
    pal = pd.read_csv(PALETTE, sep="\t")
    pcols = list(prop.columns)
    group_col = next((c for c in pcols if c.lower() in {"group", "condition", "display_group"}), pcols[0])
    cell_col = next((c for c in pcols if "annotated" in c.lower() or "cell" in c.lower() or "label" in c.lower()), pcols[1])
    frac_col = next((c for c in pcols if "prop" in c.lower() or "frac" in c.lower() or "fraction" in c.lower()), pcols[-1])

    label_col = next((c for c in pal.columns if c.lower() in {"label", "celltype", "group", "category"}), pal.columns[0])
    color_col = next((c for c in pal.columns if "color" in c.lower() or "hex" in c.lower()), pal.columns[-1])
    color = dict(zip(pal[label_col].astype(str), pal[color_col].astype(str)))

    groups = list(dict.fromkeys(prop[group_col].astype(str)))
    cells = list(dict.fromkeys(prop[cell_col].astype(str)))
    pivot = prop.pivot_table(index=group_col, columns=cell_col, values=frac_col, aggfunc="sum").reindex(groups).fillna(0)

    fig, ax = plt.subplots(figsize=(2.7, 5.4))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    bottom = [0.0] * len(groups)
    for cell in cells:
        vals = pivot[cell].to_numpy() if cell in pivot else [0.0] * len(groups)
        ax.bar(groups, vals, bottom=bottom, color=color.get(cell, "#BDBDBD"), edgecolor="#4A4A4A", linewidth=0.55, width=0.64)
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_ylabel("Fraction")
    ax.set_ylim(0, 1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", labelrotation=45)
    OUT_F.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_F, transparent=True, bbox_inches="tight")
    fig.savefig(OUT_F.with_suffix(".png"), dpi=400, transparent=True, bbox_inches="tight")

ROOT = Path(f"{HOCA_DATA}/disease_abundance")
FIG = ROOT / "figures"
RES = ROOT / "results"
SOURCE_RES = Path(
    f"{HOCA_DATA}/cell_proportion/"
    "disease_response_similarity_map/tissue_matched_abundance_analysis/"
    "level4_oral_niche_response/SPARC_pericyte_functional_characterization/"
    "results"
)
SCORE_FILE = SOURCE_RES / "SPARC_pericyte_global_optimized_signature_cell_scores.tsv.gz"
SCORE_COL = "global_optimized_signature_score"
STATE_ORDER = [
    "SPARC+ pericyte",
    "NRXN1+ pericyte",
    "CCL19+ pericyte",
    "Pericyte",
    "VSMC",
]
STATE_LABELS = {
    "SPARC+ pericyte": "SPARC+\nact peri",
    "NRXN1+ pericyte": "NRXN1+\nperi",
    "CCL19+ pericyte": "CCL19+\nperi",
    "Pericyte": "Peri",
    "VSMC": "VSMC",
}
STATE_COLORS = {
    "SPARC+ pericyte": "#B84C4E",
    "NRXN1+ pericyte": "#7B5B91",
    "CCL19+ pericyte": "#A3823D",
    "Pericyte": "#738F54",
    "VSMC": "#5F67A6",
}
def ridge_density(vals: np.ndarray, xs: np.ndarray, bw_adjust: float = 0.68) -> np.ndarray:
    vals = vals[np.isfinite(vals)]
    if vals.size < 10 or np.nanstd(vals) == 0:
        return np.zeros_like(xs)
    kde = stats.gaussian_kde(vals)
    kde.set_bandwidth(kde.factor * bw_adjust)
    den = kde(xs)
    max_den = np.nanmax(den)
    return den / max_den if max_den > 0 else np.zeros_like(xs)
def panel_g() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(SCORE_FILE, sep="\t")
    df = df[df["celltype_level4"].isin(STATE_ORDER)].copy()
    df[SCORE_COL] = pd.to_numeric(df[SCORE_COL], errors="coerce")
    df = df[np.isfinite(df[SCORE_COL])]

    x_min = float(min(-1.05, df[SCORE_COL].quantile(0.001) - 0.15))
    x_max = float(max(3.45, df[SCORE_COL].max() + 0.10))
    xs = np.linspace(x_min, x_max, 900)

    y_gap = 0.54
    ridge_height = 0.76
    y_pos = {state: (len(STATE_ORDER) - 1 - i) * y_gap for i, state in enumerate(STATE_ORDER)}

    fig, ax = plt.subplots(figsize=(3.52, 5.04))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    fig.subplots_adjust(left=0.40, right=0.975, top=0.955, bottom=0.115)

    summary_rows = []
    for state in STATE_ORDER:
        vals = df.loc[df["celltype_level4"].eq(state), SCORE_COL].to_numpy(float)
        y = y_pos[state]
        color = STATE_COLORS[state]
        den = ridge_density(vals, xs)
        ax.fill_between(xs, y, y + den * ridge_height, color=color, alpha=0.82, linewidth=0, zorder=2)
        ax.plot(xs, y + den * ridge_height, color=darken_hex(color, factor=0.86), linewidth=1.08, zorder=3)

        med = float(np.nanmedian(vals))
        ax.vlines(med, y, y + 0.18, color="#202020", linewidth=0.78, zorder=5)
        summary_rows.append(
            {
                "celltype_level4": state,
                "display_label": STATE_LABELS[state].replace("\n", " "),
                "n_cells": int(vals.size),
                "median_score": med,
                "mean_score": float(np.nanmean(vals)),
                "q25_score": float(np.nanquantile(vals, 0.25)),
                "q75_score": float(np.nanquantile(vals, 0.75)),
            }
        )

    yticks = [y_pos[state] + ridge_height * 0.40 for state in STATE_ORDER]
    ax.set_yticks(yticks)
    ax.set_yticklabels([STATE_LABELS[state] for state in STATE_ORDER], fontsize=9.3, fontweight="bold")
    for label, state in zip(ax.get_yticklabels(), STATE_ORDER, strict=False):
        label.set_color(darken_hex(STATE_COLORS[state], factor=0.60))
        label.set_linespacing(0.92)

    ax.axvline(0, color="#6D6D6D", linestyle=(0, (3, 2)), linewidth=0.72, zorder=1)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(-0.05, max(y_pos.values()) + ridge_height + 0.06)
    ax.set_xlabel("Signature score", fontsize=9.8, color="#222222")
    ax.set_ylabel("")
    ax.set_title(
        "Basement membrane\nmatrix signature",
        loc="left",
        fontsize=9.7,
        fontweight="bold",
        color="#222222",
        pad=3,
    )

    ax.grid(axis="x", color="#E2E2E2", linestyle=(0, (2, 2)), linewidth=0.48, zorder=0)
    ax.grid(axis="y", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#333333")
    ax.spines["bottom"].set_color("#333333")
    ax.spines["left"].set_linewidth(0.82)
    ax.spines["bottom"].set_linewidth(0.82)
    ax.tick_params(axis="x", labelsize=9.2, colors="#333333", length=2.8, width=0.72)
    ax.tick_params(axis="y", length=0, pad=4)

    prefix = "SPARC_pericyte_basement_matrix_signature_ridgeplot"
    fig.savefig(FIG / f"{prefix}.pdf", bbox_inches="tight", pad_inches=0.035, transparent=True)
    fig.savefig(FIG / f"{prefix}.png", dpi=450, bbox_inches="tight", pad_inches=0.035, transparent=True)
    plt.close(fig)

    pd.DataFrame(summary_rows).to_csv(RES / f"{prefix}_state_summary.tsv", sep="\t", index=False)
    df.to_csv(RES / f"{prefix}_cell_scores.tsv.gz", sep="\t", index=False, compression="gzip")


if __name__ == "__main__":
    panel_e()
    panel_f()
    panel_g()
