#!/usr/bin/env python

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
import numpy as np
import pandas as pd
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve
import scanpy as sc

ROOT = Path(f"{HOCA_DATA}/bin2cell/Gingiva")
OUT = ROOT / "current_analysis" / "BM_centered_CCF"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
SPATIAL_QC = FIGURES / "spatial_QC"

HG_BASE = ROOT / "HG/bin2cell_nuclei/tacco_gingiva_level3_level4"
PG1_BASE = ROOT / "PG1/bin2cell_nuclei/tacco_gingiva_level3_level4"

GRID_UM = 10.0
OBSERVED_MAX_UM = 220.0
PAD_HIRES_PX = 220
EPITOP_BAND_UM = 15.0
BM_BAND_UM = 15.0
CT_BAND_UM = 45.0
BIN_EDGES = np.linspace(-1.0, 1.0, 17)
BIN_CENTERS = (BIN_EDGES[:-1] + BIN_EDGES[1:]) / 2

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

def sample_cfg(sample: str) -> dict:
    if sample == "HG":
        rois = [1, 2, 3, 4, 5]
    else:
        rois = [1, 2, 3, 4]
    return {
        "sample": sample,
        "rois": rois,
        "geojson": ROOT / sample / "stitched_highres_qupath_ome_jpeg_qupath_annotations.geojson",
        "scalefactors": ROOT / sample / "Spaceranger_result/binned_outputs/square_002um/spatial/scalefactors_json.json",
    }

def h5ad_path(sample: str, roi: int) -> Path:
    tissue = f"{sample}_tissue_{roi}"
    if sample == "HG":
        return HG_BASE / tissue / f"{tissue}_cdata_nuclei_loose_raw_tacco_gingiva_level3_level4.h5ad"
    return PG1_BASE / tissue / f"{tissue}_cdata_nuclei_loose_raw_tacco_gingiva_level3_level4.h5ad"

def feature_name(feature: dict) -> str:
    return feature.get("properties", {}).get("classification", {}).get("name") or feature.get("properties", {}).get("name") or "unnamed"

def load_features(path: Path) -> dict[str, dict]:
    js = json.loads(path.read_text())
    features = {}
    for f in js["features"]:
        name = feature_name(f)
        features[name] = f
    return features

def iter_polygons(geometry: dict):
    if geometry["type"] == "Polygon":
        yield geometry["coordinates"]
    elif geometry["type"] == "MultiPolygon":
        yield from geometry["coordinates"]
    else:
        return

def iter_points(geometry: dict):
    for polygon in iter_polygons(geometry):
        for ring in polygon:
            for x, y, *_ in ring:
                yield float(x), float(y)

def hires_bbox(geometries: list[dict], hires_scale: float) -> tuple[float, float, float, float]:
    pts = []
    for geom in geometries:
        pts.extend(iter_points(geom))
    arr = np.asarray(pts, dtype=float) * hires_scale
    return float(arr[:, 0].min()), float(arr[:, 1].min()), float(arr[:, 0].max()), float(arr[:, 1].max())

def rasterize_geometry_grid(
    geometry: dict,
    shape: tuple[int, int],
    crop_hires: tuple[int, int, int, int],
    hires_scale: float,
    grid_px_hires: float,
) -> np.ndarray:
    x0, y0, _, _ = crop_hires
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    pts = np.column_stack([xx.ravel() + 0.5, yy.ravel() + 0.5])
    mask = np.zeros(h * w, dtype=bool)
    for polygon in iter_polygons(geometry):
        exterior = np.asarray(polygon[0], dtype=float)
        ext = np.column_stack(
            [
                (exterior[:, 0] * hires_scale - x0) / grid_px_hires,
                (exterior[:, 1] * hires_scale - y0) / grid_px_hires,
            ]
        )
        poly_mask = MplPath(ext).contains_points(pts)
        for hole in polygon[1:]:
            hole_arr = np.asarray(hole, dtype=float)
            hole_xy = np.column_stack(
                [
                    (hole_arr[:, 0] * hires_scale - x0) / grid_px_hires,
                    (hole_arr[:, 1] * hires_scale - y0) / grid_px_hires,
                ]
            )
            poly_mask &= ~MplPath(hole_xy).contains_points(pts)
        mask |= poly_mask
    return mask.reshape(shape)

def cell_coverage_mask(shape: tuple[int, int], cells: pd.DataFrame, crop_hires: tuple[int, int, int, int], grid_px_hires: float) -> np.ndarray:
    x0, y0, _, _ = crop_hires
    xi = np.rint((cells["x_hires"].to_numpy(float) - x0) / grid_px_hires).astype(int)
    yi = np.rint((cells["y_hires"].to_numpy(float) - y0) / grid_px_hires).astype(int)
    ok = (xi >= 0) & (xi < shape[1]) & (yi >= 0) & (yi < shape[0])
    seeds = np.zeros(shape, dtype=bool)
    seeds[yi[ok], xi[ok]] = True
    if int(seeds.sum()) == 0:
        raise RuntimeError("No cells inside grid crop")
    return ndimage.distance_transform_edt(~seeds) <= (OBSERVED_MAX_UM / GRID_UM)

def make_reference_band(raw_mask: np.ndarray, domain: np.ndarray, label: str, base_band_um: float) -> tuple[np.ndarray, float]:
    if int(raw_mask.sum()) == 0:
        raise RuntimeError(f"{label} raw mask is empty")
    dist = ndimage.distance_transform_edt(~raw_mask)
    for band_um in [base_band_um, 20, 30, 45, 60, 80, 120, 160, 220, 300]:
        if band_um < base_band_um:
            continue
        band = (dist <= max(1, band_um / GRID_UM)) & domain
        if int(band.sum()) > 0:
            return band, float(band_um)
    raise RuntimeError(f"{label} reference band empty after clipping")

def keep_components(domain: np.ndarray, epitop_band: np.ndarray, bm_band: np.ndarray, ct_band: np.ndarray) -> np.ndarray:
    labels, n = ndimage.label(domain)
    keep = np.zeros_like(domain, dtype=bool)
    for lab in range(1, n + 1):
        comp = labels == lab
        refs = int((comp & epitop_band).any()) + int((comp & bm_band).any()) + int((comp & ct_band).any())
        if refs >= 2 and int((comp & bm_band).any()):
            keep |= comp
    return keep

def solve_harmonic_multi(domain: np.ndarray, ref_values: list[tuple[np.ndarray, float]]) -> np.ndarray:
    dirichlet = np.zeros(domain.shape, dtype=bool)
    values = np.full(domain.shape, np.nan, dtype=float)
    for band, value in ref_values:
        band = band & domain
        dirichlet |= band
        values[band] = value
    unknown = domain & ~dirichlet
    ids = -np.ones(domain.shape, dtype=np.int64)
    ids[unknown] = np.arange(int(unknown.sum()))
    n = int(unknown.sum())
    if n == 0:
        raise RuntimeError("No unknown grid cells for harmonic solve")
    rows, cols, data = [], [], []
    rhs = np.zeros(n, dtype=float)
    h, w = domain.shape
    for y, x in zip(*np.where(unknown)):
        i = int(ids[y, x])
        degree = 0
        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            yy, xx = y + dy, x + dx
            if yy < 0 or yy >= h or xx < 0 or xx >= w or not domain[yy, xx]:
                continue
            degree += 1
            if unknown[yy, xx]:
                rows.append(i)
                cols.append(int(ids[yy, xx]))
                data.append(-1.0)
            elif dirichlet[yy, xx]:
                rhs[i] += values[yy, xx]
        rows.append(i)
        cols.append(i)
        data.append(float(degree))
    mat = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
    sol = spsolve(mat, rhs)
    out = np.full(domain.shape, np.nan, dtype=float)
    out[dirichlet & domain] = values[dirichlet & domain]
    out[unknown] = sol
    return np.clip(out, -1.0, 1.0)

def map_grid_values_to_cells(grid: np.ndarray, cells: pd.DataFrame, crop_hires: tuple[int, int, int, int], grid_px_hires: float) -> np.ndarray:
    x0, y0, _, _ = crop_hires
    xi = np.rint((cells["x_hires"].to_numpy(float) - x0) / grid_px_hires).astype(int)
    yi = np.rint((cells["y_hires"].to_numpy(float) - y0) / grid_px_hires).astype(int)
    xi = np.clip(xi, 0, grid.shape[1] - 1)
    yi = np.clip(yi, 0, grid.shape[0] - 1)
    return grid[yi, xi]

def map_score_to_cells(score: np.ndarray, cells: pd.DataFrame, crop_hires: tuple[int, int, int, int], grid_px_hires: float) -> np.ndarray:
    valid = np.isfinite(score)
    _, inds = ndimage.distance_transform_edt(~valid, return_indices=True)
    filled = score.copy()
    filled[~valid] = score[inds[0][~valid], inds[1][~valid]]
    return map_grid_values_to_cells(filled, cells, crop_hires, grid_px_hires)

def feature_for_roi(features: dict[str, dict], sample: str, base: str, roi: int) -> str:
    if sample == "HG" and roi == 1 and f"{sample}_{base}_{roi}_new" in features:
        return f"{sample}_{base}_{roi}_new"
    return f"{sample}_{base}_{roi}"

def load_cell_obs(sample: str, roi: int) -> pd.DataFrame:
    adata = sc.read_h5ad(h5ad_path(sample, roi), backed="r")
    obs = adata.obs[["x_hires", "y_hires"]].copy()
    obs["cell_id"] = obs.index.astype(str)
    obs["tissue"] = f"{sample}_tissue_{roi}"
    obs["condition"] = "HG" if sample == "HG" else "PG1"
    try:
        adata.file.close()
    except Exception:
        pass
    return obs

def compute_one_ccf(sample: str, roi: int, features: dict[str, dict], hires_scale: float, grid_px_hires: float) -> tuple[pd.DataFrame, dict]:
    tissue = f"{sample}_tissue_{roi}"
    tissue_feature = feature_for_roi(features, sample, "tissue", roi)
    bm_feature = feature_for_roi(features, sample, "BM", roi)
    ct_feature = feature_for_roi(features, sample, "CT", roi)
    epitop_feature = feature_for_roi(features, sample, "epitop", roi)
    missing = [x for x in [tissue_feature, bm_feature, ct_feature, epitop_feature] if x not in features]
    if missing:
        raise RuntimeError(f"{tissue}: missing features {missing}")

    cells = load_cell_obs(sample, roi)
    geoms = [features[x]["geometry"] for x in [tissue_feature, bm_feature, ct_feature, epitop_feature]]
    bx0, by0, bx1, by1 = hires_bbox(geoms, hires_scale)
    x = cells["x_hires"].to_numpy(float)
    y = cells["y_hires"].to_numpy(float)
    x0 = max(0, int(np.floor(min(np.nanmin(x), bx0))) - PAD_HIRES_PX)
    y0 = max(0, int(np.floor(min(np.nanmin(y), by0))) - PAD_HIRES_PX)
    x1 = int(np.ceil(max(np.nanmax(x), bx1))) + PAD_HIRES_PX
    y1 = int(np.ceil(max(np.nanmax(y), by1))) + PAD_HIRES_PX
    crop = (x0, y0, x1, y1)
    shape = (int(np.ceil((y1 - y0) / grid_px_hires)), int(np.ceil((x1 - x0) / grid_px_hires)))

    tissue_mask = rasterize_geometry_grid(features[tissue_feature]["geometry"], shape, crop, hires_scale, grid_px_hires)
    epitop_raw = rasterize_geometry_grid(features[epitop_feature]["geometry"], shape, crop, hires_scale, grid_px_hires)
    bm_raw = rasterize_geometry_grid(features[bm_feature]["geometry"], shape, crop, hires_scale, grid_px_hires)
    ct_raw = rasterize_geometry_grid(features[ct_feature]["geometry"], shape, crop, hires_scale, grid_px_hires)
    observed = cell_coverage_mask(shape, cells, crop, grid_px_hires)
    domain0 = tissue_mask & observed
    epitop_band0, epitop_band_um = make_reference_band(epitop_raw, domain0, "EpiTop", EPITOP_BAND_UM)
    bm_band0, bm_band_um = make_reference_band(bm_raw, domain0, "BM", BM_BAND_UM)
    ct_band0, ct_band_um = make_reference_band(ct_raw, domain0, "CT", CT_BAND_UM)
    domain = keep_components(domain0, epitop_band0, bm_band0, ct_band0)
    epitop_band = epitop_band0 & domain
    bm_band = bm_band0 & domain
    ct_band = ct_band0 & domain
    if int(domain.sum()) == 0:
        raise RuntimeError(f"{tissue}: empty final domain")
    score = solve_harmonic_multi(domain, [(epitop_band, 1.0), (ct_band, -1.0), (bm_band, 0.0)])
    in_domain = map_grid_values_to_cells(domain.astype(np.uint8), cells, crop, grid_px_hires).astype(bool)
    cells = cells[in_domain].copy()
    cells["BM_centered_CCF_EpiTop1_BM0_CTminus1"] = map_score_to_cells(score, cells, crop, grid_px_hires)
    cells["CCF_bin"] = np.digitize(cells["BM_centered_CCF_EpiTop1_BM0_CTminus1"], BIN_EDGES, right=False) - 1
    cells.loc[cells["BM_centered_CCF_EpiTop1_BM0_CTminus1"] >= 1, "CCF_bin"] = len(BIN_CENTERS) - 1
    cells = cells[(cells["CCF_bin"] >= 0) & (cells["CCF_bin"] < len(BIN_CENTERS))].copy()

    summary = {
        "condition": "HG" if sample == "HG" else "PG1",
        "sample": sample,
        "tissue": tissue,
        "tissue_feature": tissue_feature,
        "epitop_feature": epitop_feature,
        "BM_feature": bm_feature,
        "CT_feature": ct_feature,
        "n_cells_in_domain": int(len(cells)),
        "domain_grid_px": int(domain.sum()),
        "epitop_band_grid_px": int(epitop_band.sum()),
        "BM_band_grid_px": int(bm_band.sum()),
        "CT_band_grid_px": int(ct_band.sum()),
        "epitop_band_um_used": epitop_band_um,
        "BM_band_um_used": bm_band_um,
        "CT_band_um_used": ct_band_um,
        "score_min": float(np.nanmin(score)),
        "score_max": float(np.nanmax(score)),
    }
    plot_spatial_qc(tissue, score, epitop_band, bm_band, ct_band, crop, grid_px_hires, cells)
    return cells, summary

def plot_spatial_qc(tissue: str, score: np.ndarray, epitop_band: np.ndarray, bm_band: np.ndarray, ct_band: np.ndarray, crop: tuple[int, int, int, int], grid_px_hires: float, cells: pd.DataFrame) -> None:
    x0, y0, _, _ = crop
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8), constrained_layout=True)
    im = axes[0].imshow(score, cmap="coolwarm", vmin=-1, vmax=1, origin="upper")
    for band, color, label in [(epitop_band, "#d73027", "EpiTop=+1"), (bm_band, "black", "BM=0"), (ct_band, "#2166ac", "CT=-1")]:
        yy, xx = np.where(band)
        axes[0].scatter(xx, yy, s=1, color=color, alpha=0.35, label=label)
    axes[0].legend(frameon=False, fontsize=6, markerscale=4)
    axes[0].set_title(f"{tissue}: BM-centered CCF")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.02)
    gx = (cells["x_hires"].to_numpy(float) - x0) / grid_px_hires
    gy = (cells["y_hires"].to_numpy(float) - y0) / grid_px_hires
    sca = axes[1].scatter(gx, gy, c=cells["BM_centered_CCF_EpiTop1_BM0_CTminus1"], cmap="coolwarm", vmin=-1, vmax=1, s=2, linewidths=0)
    axes[1].set_title("Cells mapped to CCF")
    fig.colorbar(sca, ax=axes[1], fraction=0.046, pad=0.02)
    for ax in axes:
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_yticks([])
    SPATIAL_QC.mkdir(parents=True, exist_ok=True)
    fig.savefig(SPATIAL_QC / f"{tissue}_BM_centered_CCF_QC.png", dpi=250, bbox_inches="tight")
    fig.savefig(SPATIAL_QC / f"{tissue}_BM_centered_CCF_QC.pdf", bbox_inches="tight")
    plt.close(fig)

def compute_all_ccf() -> pd.DataFrame:
    all_cells = []
    summaries = []
    for sample in ["HG", "PG1"]:
        cfg = sample_cfg(sample)
        features = load_features(cfg["geojson"])
        scalefactors = json.loads(cfg["scalefactors"].read_text())
        hires_scale = float(scalefactors["tissue_hires_scalef"])
        microns_per_pixel = float(scalefactors["microns_per_pixel"])
        grid_px_hires = GRID_UM / (microns_per_pixel / hires_scale)
        for roi in cfg["rois"]:
            print(f"Computing BM-centered CCF {sample} tissue {roi}", flush=True)
            cells, summary = compute_one_ccf(sample, roi, features, hires_scale, grid_px_hires)
            all_cells.append(cells)
            summaries.append(summary)
    coords = pd.concat(all_cells, ignore_index=True)
    pd.DataFrame(summaries).to_csv(TABLES / "BM_centered_CCF_domain_summary_by_mask.csv", index=False)
    coords.to_csv(TABLES / "HG_PG1_cells_with_BM_centered_CCF.csv.gz", index=False)
    return coords

def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    compute_all_ccf()
    print(f"Wrote BM-centered CCF coordinates to {OUT}")

if __name__ == "__main__":
    main()
