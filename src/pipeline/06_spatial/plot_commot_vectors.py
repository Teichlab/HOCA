#!/usr/bin/env python3

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

ROOT = Path(f"{HOCA_DATA}/bin2cell/Gingiva")

SECTION = "HG"
ROI = 3
CROP_SOURCE_ROIS = (1, 2, 3)
CROP_SOURCE_TAG = f"{SECTION}_masks{'_'.join(str(r) for r in CROP_SOURCE_ROIS)}"

COMMOT_TABLE = ROOT / f"current_analysis/COMMOT_WNT_HG/tables/{SECTION}_tissue_{ROI}_COMMOT_WNT_cell_scores.csv.gz"
TACCO_H5AD = (
    ROOT
    / f"current_analysis/tacco_gingiva/{SECTION}/{SECTION}_tissue_{ROI}/"
    f"{SECTION}_tissue_{ROI}_cdata_nuclei_loose_qc_tacco_gingiva_level3_level4.h5ad"
)
TNF_ZOOM_SUMMARY = (
    ROOT
    / f"current_analysis/{CROP_SOURCE_TAG}_TNFRSF11B_celltype_display/tables/"
    f"{CROP_SOURCE_TAG}_TNFRSF11B_FIB_summary.csv"
)
HE_PATH = ROOT / f"{SECTION}/{SECTION}_HE.jpg"
OUT = ROOT / f"current_analysis/COMMOT_WNT_{SECTION}_mask{ROI}"
FIG = OUT / "figures"
TAB = OUT / "tables"

SENDER = "sender__WNT_negative_regulator"
RECEIVER = "receiver__WNT_negative_regulator"
SIGNAL = "WNT_regulatory_signal"
ZOOM_REGION = f"{SECTION}_mask{ROI}"
ZOOM_RANK = 1.0

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.labelsize": 9,
        "axes.titlesize": 10.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

def signal_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "wnt_signal_blue_to_red",
        ["#08306B", "#2171B5", "#F7FBFF", "#FEE0D2", "#DE2D26", "#67000D"],
    )

def arrow_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list("wnt_arrow_teal_gold", ["#00A6D6", "#00B894", "#FFD166"])

def save_all(fig: plt.Figure, prefix: Path) -> list[Path]:
    paths = []
    for ext, dpi in [("pdf", 300), ("png", 520), ("jpg", 520)]:
        path = prefix.with_suffix(f".{ext}")
        kwargs = {"bbox_inches": "tight"}
        if ext != "pdf":
            kwargs["dpi"] = dpi
        if ext == "jpg":
            kwargs["facecolor"] = "white"
        fig.savefig(path, **kwargs)
        paths.append(path)
    plt.close(fig)
    return paths

def get_zoom_crop() -> tuple[int, int, int, int]:
    z = pd.read_csv(TNF_ZOOM_SUMMARY)
    row = z.loc[(z["mask"].eq(ZOOM_REGION)) & (z["kind"].eq("auto_zoom")) & (z["zoom_rank"].astype(float).eq(ZOOM_RANK))]
    if row.empty:
        raise RuntimeError(f"Could not find {ZOOM_REGION} zoom crop in TNFRSF11B summary")
    r = row.iloc[0]
    return int(r["crop_x0"]), int(r["crop_y0"]), int(r["crop_x1"]), int(r["crop_y1"])

def load_data(crop: tuple[int, int, int, int]) -> pd.DataFrame:
    comm = pd.read_csv(COMMOT_TABLE)
    keep = ["cell_id", "x_fullres", "y_fullres", SENDER, RECEIVER]
    comm = comm[keep].copy()
    for col in ["x_fullres", "y_fullres", SENDER, RECEIVER]:
        comm[col] = pd.to_numeric(comm[col], errors="coerce")
    comm = comm.dropna(subset=["cell_id", "x_fullres", "y_fullres"]).copy()

    a = ad.read_h5ad(TACCO_H5AD, backed="r")
    obs_cols = [
        "TACCO_top1_celltype_level2_from_celltype_level4",
        "TACCO_top1_celltype_level3_from_celltype_level4",
        "TACCO_top1_celltype_level4",
    ]
    obs = a.obs[obs_cols].copy()
    obs["cell_id"] = obs.index.astype(str)
    a.file.close()

    df = comm.merge(obs, on="cell_id", how="left")
    df[SIGNAL] = 0.5 * (df[SENDER].fillna(0) + df[RECEIVER].fillna(0))
    x0, y0, x1, y1 = crop
    df = df.loc[df["x_fullres"].between(x0, x1) & df["y_fullres"].between(y0, y1)].copy()
    df["plot_x"] = df["x_fullres"] - x0
    df["plot_y"] = df["y_fullres"] - y0
    df["is_sender_fib"] = (
        df["TACCO_top1_celltype_level2_from_celltype_level4"].astype(str).eq("Fibro-stroma")
        | df["TACCO_top1_celltype_level3_from_celltype_level4"].astype(str).eq("Stromal fib")
        | df["TACCO_top1_celltype_level4"].astype(str).str.contains("fib", case=False, na=False)
    )
    df["is_receiver_epi"] = (
        df["TACCO_top1_celltype_level2_from_celltype_level4"].astype(str).eq("Epithelial")
        | df["TACCO_top1_celltype_level3_from_celltype_level4"].astype(str).str.contains("epi", case=False, na=False)
        | df["TACCO_top1_celltype_level4"].astype(str).str.contains("epi|basal|suprabasal|keratinized|squamous", case=False, na=False)
    )
    return df

def select_sender_origins(df: pd.DataFrame, quantile: float = 0.70, min_dist: float = 135.0, max_n: int = 34) -> pd.DataFrame:
    senders = df.loc[df["is_sender_fib"] & (df[SENDER] > 0)].copy()
    if senders.empty:
        return senders
    cutoff = float(senders[SENDER].quantile(quantile))
    senders = senders.loc[senders[SENDER] >= cutoff].copy()
    senders = senders.sort_values(SENDER, ascending=False)
    # Non-maximum suppression so arrows do not pile up on adjacent cells.
    chosen = []
    for _, row in senders.iterrows():
        if len(chosen) >= max_n:
            break
        x, y = float(row["plot_x"]), float(row["plot_y"])
        if all((x - c["plot_x"]) ** 2 + (y - c["plot_y"]) ** 2 >= min_dist**2 for c in chosen):
            chosen.append(row.to_dict())
    return pd.DataFrame(chosen)

def make_tacco_anchored_vectors(
    df: pd.DataFrame,
    origins: pd.DataFrame,
    radius: float = 620.0,
    min_receiver_cells: int = 3,
    strength_quantile: float = 0.20,
) -> pd.DataFrame:
    receivers = df.loc[df["is_receiver_epi"] & (df[RECEIVER] > 0)].copy()
    if origins.empty or receivers.empty:
        return pd.DataFrame()
    rx = receivers["plot_x"].to_numpy(float)
    ry = receivers["plot_y"].to_numpy(float)
    rw = receivers[RECEIVER].to_numpy(float)
    rows = []
    for _, row in origins.iterrows():
        x0, y0 = float(row["plot_x"]), float(row["plot_y"])
        d2 = (rx - x0) ** 2 + (ry - y0) ** 2
        near = d2 <= radius**2
        if near.sum() < min_receiver_cells:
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
        max_len = 260.0
        scale = min(1.0, max_len / norm)
        strength = float(row[SENDER]) * float(rw[near].mean()) * np.log1p(near.sum())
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
                "sender_score": float(row[SENDER]),
                "local_receiver_mean": float(rw[near].mean()),
                "local_receiver_sum": float(rw[near].sum()),
                "n_receiver_cells": int(near.sum()),
                "strength": strength,
                "sender_top1_l4": row.get("TACCO_top1_celltype_level4", ""),
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    cutoff = float(out["strength"].quantile(strength_quantile))
    return out.loc[out["strength"] >= cutoff].copy()

def plot_zoom(
    df: pd.DataFrame,
    vectors: pd.DataFrame,
    crop: tuple[int, int, int, int],
    suffix: str,
) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    x0, y0, x1, y1 = crop
    he = Image.open(HE_PATH).convert("RGB")
    bg = he.crop(crop)
    img_w, img_h = bg.size
    plot_df = df.copy()
    plot_vectors = vectors.copy()

    vals = plot_df[SIGNAL].fillna(0).to_numpy(float)
    pos = vals[vals > 0]
    vmax = float(np.quantile(pos, 0.985)) if len(pos) else 1.0
    vmin = float(np.quantile(pos, 0.05)) if len(pos) else 0.0

    fig, ax = plt.subplots(figsize=(6.7, 6.7))
    ax.imshow(bg)
    ax.scatter(plot_df["plot_x"], plot_df["plot_y"], s=2.0, color="#2b2b2b", alpha=0.10, linewidths=0, rasterized=True, zorder=2)
    nonzero = plot_df[SIGNAL] > 0
    if nonzero.any():
        sub = plot_df.loc[nonzero].copy()
        sub = sub.sort_values(SIGNAL)
        ax.scatter(
            sub["plot_x"],
            sub["plot_y"],
            c=np.clip(sub[SIGNAL], vmin, vmax),
            s=14.0,
            cmap=signal_cmap(),
            vmin=vmin,
            vmax=vmax,
            alpha=0.86,
            linewidths=0,
            rasterized=True,
            zorder=3,
        )

    if not plot_vectors.empty:
        strength = plot_vectors["strength"].to_numpy(float)
        norm = Normalize(vmin=float(np.quantile(strength, 0.05)), vmax=float(np.quantile(strength, 0.95)))
        ax.quiver(
            plot_vectors["x"],
            plot_vectors["y"],
            plot_vectors["vx"],
            plot_vectors["vy"],
            angles="xy",
            scale_units="xy",
            scale=1,
            color="black",
            width=0.0062,
            headwidth=5.0,
            headlength=6.8,
            headaxislength=5.4,
            alpha=0.35,
            zorder=5,
        )
        ax.quiver(
            plot_vectors["x"],
            plot_vectors["y"],
            plot_vectors["vx"],
            plot_vectors["vy"],
            strength,
            cmap=arrow_cmap(),
            norm=norm,
            angles="xy",
            scale_units="xy",
            scale=1,
            width=0.0043,
            headwidth=5.0,
            headlength=6.8,
            headaxislength=5.4,
            alpha=0.98,
            zorder=6,
        )
        ax.scatter(plot_vectors["x"], plot_vectors["y"], s=20, facecolor="#FFF7BC", edgecolor="#252525", linewidth=0.45, zorder=7)

    ax.set_xlim(0, img_w)
    ax.set_ylim(img_h, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(
        "WNT regulatory score (COMMOT)\nsender fibroblasts anchored to local receiver epithelium",
        pad=8,
    )
    sm = plt.cm.ScalarMappable(cmap=signal_cmap(), norm=Normalize(vmin=vmin, vmax=vmax))
    cb = fig.colorbar(sm, ax=ax, fraction=0.034, pad=0.012)
    cb.set_label("WNT regulatory score")

    stem = FIG / f"COMMOT_WNT_regulatory_TACCO_fib_to_epi_vector_{suffix}"
    paths = save_all(fig, stem)
    print("\n".join(str(p) for p in paths), flush=True)

    plot_vectors.to_csv(TAB / f"COMMOT_WNT_regulatory_TACCO_fib_to_epi_vectors_{suffix}.csv", index=False)
    pd.DataFrame(
        [
            {
                "crop_x0": x0,
                "crop_y0": y0,
                "crop_x1": x1,
                "crop_y1": y1,
                "n_cells_in_crop": int(len(df)),
                "n_nonzero_signal_cells": int(nonzero.sum()),
                "n_sender_fib_cells": int(df["is_sender_fib"].sum()),
                "n_receiver_epi_cells": int(df["is_receiver_epi"].sum()),
                "display_mode": suffix,
                "n_vectors": int(len(plot_vectors)),
                "sender_score": SENDER,
                "receiver_score": RECEIVER,
                "signal_score": SIGNAL,
            }
        ]
    ).to_csv(TAB / f"COMMOT_WNT_regulatory_TACCO_fib_to_epi_vector_summary_{suffix}.csv", index=False)

def main() -> None:
    crop = get_zoom_crop()
    df = load_data(crop)
    origins = select_sender_origins(df, quantile=0.70, min_dist=135.0, max_n=34)
    vectors = make_tacco_anchored_vectors(df, origins, radius=620.0, min_receiver_cells=3, strength_quantile=0.20)
    plot_zoom(df, vectors, crop, "strict")

if __name__ == "__main__":
    main()
