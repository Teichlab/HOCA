#!/usr/bin/env python
"""ED Fig. 5h and 5j: the ASIP+ fibroblast niche in the gingiva.

h maps the ASIP+ fibroblast state probability in a healthy and a periodontitis
window; j overlays the ligand-receptor signal in the healthy window.
"""

from __future__ import annotations
import os
import math
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle
import numpy as np
import pandas as pd
from PIL import Image
import anndata as ad
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy import sparse
from scipy.spatial import cKDTree


HOCA_DATA = os.environ.get("HOCA_DATA", "data")
matplotlib.use("Agg")
Image.MAX_IMAGE_PIXELS = None
ROOT = Path(f"{HOCA_DATA}/bin2cell/Gingiva")
HEALTHY_SECTION, HEALTHY_ROI = "HG", 5
DISEASE_SECTION, DISEASE_ROI = "PG1", 1
HEALTHY_SCORED_ROIS = (1, 5)
HEALTHY_SCORED_ROI_TOKEN = "_".join(str(roi) for roi in HEALTHY_SCORED_ROIS)
OUT = ROOT / "current_analysis/ASIP_MC1R_spatial"
FIG = OUT / "figures"
TAB = OUT / "tables"
HEALTHY_HE = ROOT / f"{HEALTHY_SECTION}/{HEALTHY_SECTION}_HE.jpg"
DISEASE_HE = ROOT / f"{DISEASE_SECTION}/{DISEASE_SECTION}_HE.jpg"
HEALTHY_CELL_TABLE = TAB / (
    f"{HEALTHY_SECTION}_masks{HEALTHY_SCORED_ROI_TOKEN}"
    "_ASIP_MC1R_expressionOnly_noAnnotation_cell_scores.csv.gz"
)
DISEASE_CELL_TABLE = TAB / f"{DISEASE_SECTION}_ASIP_MC1R_expressionOnly_noAnnotation_cell_scores.csv.gz"
HEALTHY_WINDOWS = TAB / f"{HEALTHY_SECTION}_ASIP_mRNA_rich_windows_ranked.csv"
DISEASE_WINDOWS = TAB / f"{DISEASE_SECTION}_mask{DISEASE_ROI}_ASIPfib_candidate_windows.csv"
PROB = "TACCO_l4__ASIP+ fib"
PLOT_THRESHOLD = 0.01
PROB_VMAX = 0.165
WINDOW_PX = 3000
SIGNAL_RADIUS_PX = 20
BACKGROUND_RADIUS_PX = 5
for font_path in [
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
]:
    if Path(font_path).exists():
        font_manager.fontManager.addfont(font_path)
plt.rcParams.update(
    {
        "font.family": "Liberation Sans",
        "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)
def dim_image(img: Image.Image) -> Image.Image:
    arr = np.asarray(img.convert("RGB")).astype(np.float32)
    arr = 255.0 - (255.0 - arr) * 0.68
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
def probability_color(prob: float, alpha: bool = True) -> tuple[float, float, float, float] | tuple[float, float, float]:
    t = (prob - PLOT_THRESHOLD) / max(PROB_VMAX - PLOT_THRESHOLD, 1e-9)
    t = float(np.clip(t, 0, 1))
    stops = np.array(
        [
            [255, 245, 240],
            [252, 187, 161],
            [251, 106, 74],
            [203, 24, 29],
            [103, 0, 13],
        ],
        dtype=float,
    )
    pos = t * (len(stops) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(stops) - 1)
    frac = pos - lo
    rgb = (stops[lo] * (1 - frac) + stops[hi] * frac) / 255.0
    if not alpha:
        return float(rgb[0]), float(rgb[1]), float(rgb[2])
    a = (35 + 210 * (t**0.75)) / 255.0
    return float(rgb[0]), float(rgb[1]), float(rgb[2]), float(a)
def probability_cmap() -> LinearSegmentedColormap:
    stops = [
        "#fff5f0",
        "#fcbba1",
        "#fb6a4a",
        "#cb181d",
        "#67000d",
    ]
    return LinearSegmentedColormap.from_list("ASIPfib_probability", stops)
def load_cells(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=["x_fullres", "y_fullres", "tissue", PROB])
    for col in ["x_fullres", "y_fullres", PROB]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    df["tissue"] = df["tissue"].astype(str)
    return df
def draw_panel(
    *,
    he_path: Path,
    cells: pd.DataFrame,
    tissue: str,
    crop_x0: int,
    crop_y0: int,
    out_stem: str,
) -> None:
    x0, y0 = int(crop_x0), int(crop_y0)
    x1, y1 = x0 + WINDOW_PX, y0 + WINDOW_PX

    full = Image.open(he_path).convert("RGB")
    bg = full.crop((x0, y0, x1, y1)).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    bg = dim_image(bg)

    sub = cells.loc[
        cells["tissue"].eq(tissue)
        & cells["x_fullres"].between(x0, x1)
        & cells["y_fullres"].between(y0, y1)
    ].copy()
    sub["plot_x"] = sub["x_fullres"] - x0
    sub["plot_y"] = WINDOW_PX - (sub["y_fullres"] - y0)
    sig = sub.loc[sub[PROB] >= PLOT_THRESHOLD].sort_values(PROB)

    fig = plt.figure(figsize=(6.0, 6.33), dpi=500)
    fig.patch.set_alpha(0)

    ax = fig.add_axes([0.0, 0.052, 1.0, 0.948])
    ax.set_facecolor("none")
    ax.imshow(bg)

    for _, row in sub.iterrows():
        ax.add_patch(
            Circle(
                (float(row["plot_x"]), float(row["plot_y"])),
                BACKGROUND_RADIUS_PX,
                facecolor=(0.27, 0.27, 0.27, 0.105),
                edgecolor="none",
                linewidth=0,
                zorder=2,
            )
        )

    for _, row in sig.iterrows():
        ax.add_patch(
            Circle(
                (float(row["plot_x"]), float(row["plot_y"])),
                SIGNAL_RADIUS_PX,
                facecolor=probability_color(float(row[PROB])),
                edgecolor="none",
                linewidth=0,
                zorder=3,
            )
        )

    ax.set_xlim(0, WINDOW_PX)
    ax.set_ylim(WINDOW_PX, 0)
    ax.set_aspect("equal")
    ax.axis("off")

    title_ax = fig.add_axes([0.0, 0.0, 1.0, 0.07])
    title_ax.set_facecolor("none")
    title_ax.axis("off")
    title_ax.text(
        0.5,
        0.82,
        "ASIP+ fib probability",
        ha="center",
        va="center",
        color="#1F1F1F",
        fontsize=10.5,
        family="Liberation Sans",
    )

    bar_ax = fig.add_axes([0.23, 0.013, 0.54, 0.018])
    bar_ax.set_facecolor("none")
    grad = np.linspace(0, 1, 512).reshape(1, -1)
    bar_ax.imshow(grad, aspect="auto", cmap=probability_cmap(), extent=(0, 1, 0, 1))
    for spine in bar_ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#464646")
        spine.set_linewidth(0.65)
    bar_ax.set_xticks([])
    bar_ax.set_yticks([])

    title_ax.text(0.23, 0.15, "Low", ha="left", va="center", color="#282828", fontsize=9.5, family="Liberation Sans")
    title_ax.text(0.77, 0.15, "High", ha="right", va="center", color="#282828", fontsize=9.5, family="Liberation Sans")

    out_prefix = FIG / f"{out_stem}"
    for ext, dpi in [("pdf", 300), ("svg", 300), ("png", 500)]:
        fig.savefig(
            out_prefix.with_suffix(f".{ext}"),
            dpi=dpi,
            transparent=True,
            facecolor="none",
            edgecolor="none",
            bbox_inches=None,
            pad_inches=0,
        )
    fig.savefig(
        out_prefix.with_suffix(".jpg"),
        dpi=500,
        facecolor="white",
        edgecolor="none",
        bbox_inches=None,
        pad_inches=0,
    )
    plt.close(fig)
    print("wrote", out_prefix.with_suffix(".pdf"), "cells", len(sub), "signal", len(sig))
def panel_h() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    healthy_cells = load_cells(HEALTHY_CELL_TABLE)
    disease_cells = load_cells(DISEASE_CELL_TABLE)

    healthy_win = pd.read_csv(HEALTHY_WINDOWS).loc[lambda d: d["rank"].eq(1)].iloc[0]
    disease_win = pd.read_csv(DISEASE_WINDOWS).loc[lambda d: d["label"].eq("S01")].iloc[0]

    draw_panel(
        he_path=HEALTHY_HE,
        cells=healthy_cells,
        tissue=str(healthy_win["tissue"]),
        crop_x0=int(healthy_win["crop_x0"]),
        crop_y0=int(healthy_win["crop_y0"]),
        out_stem="healthy_ASIPfib_TACCOprob",
    )
    draw_panel(
        he_path=DISEASE_HE,
        cells=disease_cells,
        tissue=f"{DISEASE_SECTION}_tissue_{DISEASE_ROI}",
        crop_x0=int(disease_win["crop_x0"]),
        crop_y0=int(disease_win["crop_y0"]),
        out_stem="periodontitis_ASIPfib_TACCOprob",
    )

matplotlib.use("Agg")
Image.MAX_IMAGE_PIXELS = None
HEALTHY_SECTION = "HG"
HEALTHY_TACCO = ROOT / f"current_analysis/tacco_gingiva/{HEALTHY_SECTION}"
ASIP_FIB = "TACCO_l4__ASIP+ fib"
ASIP = "ASIP"
MC1R = "MC1R"
W = 3000
H = 3000
RADIUS = 760.0
SENDER_THRESHOLD = 0.03
SENDER = "ASIP_fib_sender_probability_thr0p03"
RECEIVER = "MC1R_receiver_scaled"
LOCAL_RECEIVER = "local_MC1R_receiver_mean"
SIGNAL = "ASIP_MC1R_TACCOprob_sender_signal"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)
def tacco_path(condition: str, tissue: str) -> Path:
    if condition != HEALTHY_SECTION:
        raise ValueError(condition)
    return HEALTHY_TACCO / tissue / f"{tissue}_cdata_nuclei_loose_qc_tacco_gingiva_level3_level4.h5ad"
def to_array(x) -> np.ndarray:
    if sparse.issparse(x):
        return np.asarray(x.toarray()).ravel()
    return np.asarray(x).ravel()
def scaled_gene_expression(a: ad.AnnData, gene: str) -> tuple[np.ndarray, np.ndarray, float]:
    if gene not in a.var_names:
        raise KeyError(f"{gene} missing from {a.filename}")
    arr = to_array(a[:, gene].X).astype(float)
    pos = arr[arr > 0]
    q99 = float(np.quantile(pos, 0.99)) if len(pos) else 1.0
    q99 = max(q99, 1e-9)
    return arr, np.clip(arr / q99, 0, 1), q99
def local_receiver_mean(
    xy: np.ndarray,
    receiver_score: np.ndarray,
    radius: float = RADIUS,
    min_dist: float = 35.0,
) -> np.ndarray:
    receivers = np.where(receiver_score > 0)[0]
    out = np.zeros(len(xy), dtype=float)
    if len(receivers) == 0:
        return out
    tree = cKDTree(xy[receivers])
    hits = tree.query_ball_point(xy, r=radius)
    rx = xy[receivers, 0]
    ry = xy[receivers, 1]
    rs = receiver_score[receivers]
    for i, idxs in enumerate(hits):
        if not idxs:
            continue
        ids = np.asarray(idxs, dtype=int)
        dist = np.maximum(np.hypot(rx[ids] - xy[i, 0], ry[ids] - xy[i, 1]), min_dist)
        w = rs[ids] / dist
        if np.sum(w) > 0:
            out[i] = float(np.average(rs[ids], weights=w))
    return out
def load_scores(condition: str, tissue: str) -> pd.DataFrame:
    a = ad.read_h5ad(tacco_path(condition, tissue))
    mc1r_raw, mc1r_scaled, mc1r_q99 = scaled_gene_expression(a, MC1R)
    asip_raw, asip_scaled, asip_q99 = scaled_gene_expression(a, ASIP)
    obs_cols = ["x_fullres", "y_fullres", ASIP_FIB, "TACCO_top1_celltype_level4"]
    obs = a.obs[obs_cols].copy()
    obs["cell_id"] = obs.index.astype(str)
    obs["condition"] = condition
    obs["tissue"] = tissue
    obs["ASIP_expr"] = asip_raw
    obs["ASIP_expr_scaled"] = asip_scaled
    obs["ASIP_expr_q99"] = asip_q99
    obs["MC1R_expr"] = mc1r_raw
    obs[RECEIVER] = mc1r_scaled
    obs["MC1R_expr_q99"] = mc1r_q99
    for col in ["x_fullres", "y_fullres", ASIP_FIB]:
        obs[col] = pd.to_numeric(obs[col], errors="coerce").fillna(0)
    obs[SENDER] = np.where(obs[ASIP_FIB].to_numpy(float) >= SENDER_THRESHOLD, obs[ASIP_FIB].to_numpy(float), 0.0)
    xy = obs[["x_fullres", "y_fullres"]].to_numpy(float)
    obs[LOCAL_RECEIVER] = local_receiver_mean(xy, obs[RECEIVER].to_numpy(float))
    obs[SIGNAL] = np.sqrt(obs[SENDER].to_numpy(float) * obs[LOCAL_RECEIVER].to_numpy(float))
    try:
        a.file.close()
    except Exception:
        pass
    return obs.reset_index(drop=True)
def select_sender_origins(df: pd.DataFrame, min_dist: float = 170.0, max_n: int = 42) -> pd.DataFrame:
    senders = df.loc[df[SENDER] > 0].copy()
    if senders.empty:
        return senders
    cutoff = max(SENDER_THRESHOLD, float(senders[SENDER].quantile(0.62)))
    senders = senders.loc[senders[SENDER] >= cutoff].sort_values(SENDER, ascending=False)
    chosen: list[dict] = []
    for _, row in senders.iterrows():
        if len(chosen) >= max_n:
            break
        x, y = float(row["plot_x"]), float(row["plot_y"])
        if all((x - c["plot_x"]) ** 2 + (y - c["plot_y"]) ** 2 >= min_dist**2 for c in chosen):
            chosen.append(row.to_dict())
    return pd.DataFrame(chosen)
def make_vectors(df: pd.DataFrame, origins: pd.DataFrame) -> pd.DataFrame:
    receivers = df.loc[df[RECEIVER] > 0].copy()
    if origins.empty or receivers.empty:
        return pd.DataFrame()
    rx = receivers["plot_x"].to_numpy(float)
    ry = receivers["plot_y"].to_numpy(float)
    rw = receivers[RECEIVER].to_numpy(float)
    rows: list[dict[str, object]] = []
    for _, row in origins.iterrows():
        x0, y0 = float(row["plot_x"]), float(row["plot_y"])
        d2 = (rx - x0) ** 2 + (ry - y0) ** 2
        near = d2 <= RADIUS**2
        if near.sum() < 1:
            continue
        w = rw[near] / np.maximum(np.sqrt(d2[near]), 35.0)
        if w.sum() <= 0:
            continue
        tx = float(np.average(rx[near], weights=w))
        ty = float(np.average(ry[near], weights=w))
        vx, vy = tx - x0, ty - y0
        norm = float(np.hypot(vx, vy))
        if norm < 35:
            continue
        scale = min(1.0, 260.0 / norm)
        rows.append(
            {
                "cell_id": row["cell_id"],
                "x": x0,
                "y": y0,
                "target_x": tx,
                "target_y": ty,
                "vx": vx * scale,
                "vy": vy * scale,
                "raw_distance": norm,
                "sender_probability": float(row[SENDER]),
                "receiver_mean": float(rw[near].mean()),
                "receiver_sum": float(rw[near].sum()),
                "n_receiver_cells": int(near.sum()),
                "strength": float(row[SENDER]) * float(rw[near].mean()) * np.log1p(int(near.sum())),
                "sender_top1_l4": row.get("TACCO_top1_celltype_level4", ""),
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    cutoff = float(out["strength"].quantile(0.08))
    return out.loc[out["strength"] >= cutoff].copy()
def signal_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "asip_mc1r_tacco_signal",
        ["#F8F4E8", "#E7B955", "#B86B2B", "#60220E"],
    )
def arrow_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list("asip_mc1r_tacco_arrow", ["#1F6F8B", "#0B8F83", "#C6781E"])
def save_fig(fig: plt.Figure, prefix: Path) -> None:
    for ext, dpi in [("pdf", 300), ("png", 520), ("jpg", 520)]:
        kwargs = {"bbox_inches": "tight"}
        if ext != "pdf":
            kwargs["dpi"] = dpi
        if ext == "jpg":
            kwargs["facecolor"] = "white"
        fig.savefig(prefix.with_suffix(f".{ext}"), **kwargs)
    plt.close(fig)
def plot_window(
    *,
    condition: str,
    tissue: str,
    image_path: Path,
    crop_x0: int,
    crop_y0: int,
    label: str,
    stem: str,
) -> dict[str, object]:
    df_all = load_scores(condition, tissue)
    x0, y0 = crop_x0, crop_y0
    x1, y1 = x0 + W, y0 + H
    df = df_all.loc[df_all["x_fullres"].between(x0, x1) & df_all["y_fullres"].between(y0, y1)].copy()
    df["plot_x"] = df["x_fullres"] - x0
    df["plot_y"] = df["y_fullres"] - y0
    origins = select_sender_origins(df)
    vectors = make_vectors(df, origins)

    bg = Image.open(image_path).convert("RGB").crop((x0, y0, x1, y1)).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    df["plot_y"] = H - df["plot_y"]
    if not vectors.empty:
        vectors["y"] = H - vectors["y"]
        vectors["target_y"] = H - vectors["target_y"]
        vectors["vy"] = -vectors["vy"]

    sig = df.loc[df[SIGNAL] > 0].copy()
    pos = sig[SIGNAL].to_numpy(float)
    vmin = float(np.quantile(pos, 0.15)) if len(pos) else 0.0
    vmax = float(np.quantile(pos, 0.985)) if len(pos) else 1.0
    if vmax <= vmin:
        vmax = max(vmin + 1e-6, float(np.max(pos)) if len(pos) else 1.0)
    sig = sig.loc[sig[SIGNAL] >= vmin].sort_values(SIGNAL)

    fig, ax = plt.subplots(figsize=(6.7, 6.7))
    ax.imshow(bg)
    ax.scatter(
        df["plot_x"],
        df["plot_y"],
        s=2.2,
        color="#263238",
        alpha=0.11,
        lw=0,
        rasterized=True,
        zorder=2,
    )
    if not sig.empty:
        sc = ax.scatter(
            sig["plot_x"],
            sig["plot_y"],
            c=np.clip(sig[SIGNAL], vmin, vmax),
            s=18,
            cmap=signal_cmap(),
            vmin=vmin,
            vmax=vmax,
            alpha=0.92,
            lw=0,
            rasterized=True,
            zorder=3,
        )
        cb = fig.colorbar(sc, ax=ax, fraction=0.036, pad=0.012)
        cb.set_label("ASIP-MC1R score", labelpad=4)
        cb.set_ticks([vmin, vmax])
        cb.set_ticklabels(["Low", "High"])
        cb.ax.tick_params(length=0, width=0)

    if not vectors.empty:
        strength = vectors["strength"].to_numpy(float)
        norm = Normalize(vmin=float(np.quantile(strength, 0.05)), vmax=float(np.quantile(strength, 0.95)))
        ax.quiver(
            vectors["x"],
            vectors["y"],
            vectors["vx"],
            vectors["vy"],
            color="#1F1F1F",
            angles="xy",
            scale_units="xy",
            scale=1,
            width=0.0060,
            headwidth=5.2,
            headlength=7.0,
            headaxislength=5.5,
            alpha=0.26,
            zorder=5,
        )
        ax.quiver(
            vectors["x"],
            vectors["y"],
            vectors["vx"],
            vectors["vy"],
            strength,
            cmap=arrow_cmap(),
            norm=norm,
            angles="xy",
            scale_units="xy",
            scale=1,
            width=0.0044,
            headwidth=5.2,
            headlength=7.0,
            headaxislength=5.5,
            alpha=0.98,
            zorder=6,
        )
        ax.scatter(
            vectors["x"],
            vectors["y"],
            s=24,
            facecolor="#FFF0A6",
            edgecolor="#1F1F1F",
            linewidth=0.45,
            zorder=7,
        )

    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(label, loc="left", pad=6)
    out_prefix = FIG / stem
    save_fig(fig, out_prefix)

    cell_path = TAB / f"{stem}_cell_scores.csv.gz"
    vec_path = TAB / f"{stem}_vectors.csv"
    df.to_csv(cell_path, index=False, compression="gzip")
    vectors.to_csv(vec_path, index=False)
    return {
        "condition": condition,
        "tissue": tissue,
        "crop_x0": x0,
        "crop_y0": y0,
        "crop_x1": x1,
        "crop_y1": y1,
        "n_cells": int(len(df)),
        "n_sender_cells_thr0p03": int((df[SENDER] > 0).sum()),
        "n_MC1R_positive_cells": int((df["MC1R_expr"] > 0).sum()),
        "n_signal_cells_plotted": int(len(sig)),
        "n_vectors": int(len(vectors)),
        "sender_threshold": SENDER_THRESHOLD,
        "radius_fullres_px": RADIUS,
        "figure_pdf": str(out_prefix.with_suffix(".pdf")),
        "cell_table": str(cell_path),
        "vector_table": str(vec_path),
    }
def panel_j() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)

    healthy_win = pd.read_csv(HEALTHY_WINDOWS).loc[lambda d: d["rank"].eq(1)].iloc[0]

    outputs = [
        plot_window(
            condition=HEALTHY_SECTION,
            tissue=str(healthy_win["tissue"]),
            image_path=HEALTHY_HE,
            crop_x0=int(healthy_win["crop_x0"]),
            crop_y0=int(healthy_win["crop_y0"]),
            label="HG: ASIP+ fib – MC1R proximity",
            stem="healthy_ASIP_MC1R_TACCOprob_vector",
        ),
    ]
    pd.DataFrame(outputs).to_csv(TAB / "selected_ASIP_MC1R_TACCOprob_summary.csv", index=False)
    for out in outputs:
        print(out["figure_pdf"])
    print(TAB / "selected_ASIP_MC1R_TACCOprob_summary.csv")


if __name__ == "__main__":
    panel_h()
    panel_j()
