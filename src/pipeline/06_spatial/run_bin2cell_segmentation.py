#!/usr/bin/env python3

"""Nuclei segmentation and bin2cell object construction for a Visium HD section.

Three stages, run in order:

  1. prepare -- crop each QuPath tissue ROI from the full-resolution H&E,
     resample to 0.5 um/px and write the hematoxylin channel;
  2. segment -- run Cellpose on those crops and filter the nuclei labels;
  3. build   -- assign the 2 um bins to nuclei and build the per-ROI cell objects.

The section is selected with SPATIAL_SECTION (HG or PG1).

    python run_bin2cell_segmentation.py            # all three stages
    python run_bin2cell_segmentation.py segment    # one stage
"""

from __future__ import annotations


import csv
import json
import os
from pathlib import Path
import numpy as np
from skimage.color import rgb2hed
import argparse
import torch
from cellpose import models
from PIL import Image, ImageDraw, ImageFont
from scipy import sparse
from skimage.segmentation import find_boundaries
import anndata as ad
import bin2cell as b2c
import pandas as pd
import scanpy as sc


HOCA_DATA = os.environ.get("HOCA_DATA", "data")
SECTION = os.environ.get("SPATIAL_SECTION", "HG")
ROOT = Path(os.environ.get("SPATIAL_ROOT", f"{HOCA_DATA}/bin2cell/Gingiva/{SECTION}"))
WORKDIR = Path(os.environ.get("SPATIAL_WORKDIR", str(ROOT / "bin2cell_nuclei")))
ROI_SUMMARY = WORKDIR / "roi_masks" / "tables" / f"{SECTION}_qupath_roi_summary.csv"
FULLRES_IMAGE = ROOT / f"{SECTION}_HE.jpg"
SCALEFACTORS = ROOT / "Spaceranger_result" / "binned_outputs" / "square_002um" / "spatial" / "scalefactors_json.json"
SEG_DIR = WORKDIR / "cellpose_nuclei_loose_mpp0p5"
INPUTS = SEG_DIR / "inputs"
SEG_TABLES = SEG_DIR / "tables"
TARGET_MPP = 0.5
def normalize_to_uint8(values: np.ndarray, mask: np.ndarray, low: float = 1.0, high: float = 99.8) -> np.ndarray:
    selected = values[mask]
    if selected.size == 0:
        raise ValueError("No tissue pixels available for normalization")
    lo, hi = np.percentile(selected, [low, high])
    if hi <= lo:
        hi = lo + 1e-6
    out = (values - lo) / (hi - lo)
    out = np.clip(out, 0, 1)
    out[~mask] = 0
    return (out * 255).astype(np.uint8)
def read_roi_rows() -> list[dict]:
    rows = []
    with ROI_SUMMARY.open() as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row["roi_kind"] == "tissue":
                rows.append(row)
    rows.sort(key=lambda r: int(r["roi_number"]))
    return rows
def prepare() -> None:
    Image.MAX_IMAGE_PIXELS = None
    INPUTS.mkdir(parents=True, exist_ok=True)
    SEG_TABLES.mkdir(parents=True, exist_ok=True)

    scalefactors = json.loads(SCALEFACTORS.read_text())
    source_mpp = float(scalefactors["microns_per_pixel"])
    scale = source_mpp / TARGET_MPP

    rows_out = []
    fullres = Image.open(FULLRES_IMAGE).convert("RGB")
    for row in read_roi_rows():
        name = row["name"]
        roi_number = int(row["roi_number"])
        x0, y0, x1, y1 = [int(row[k]) for k in ["fullres_x0", "fullres_y0", "fullres_x1", "fullres_y1"]]
        crop = fullres.crop((x0, y0, x1, y1))
        target_size = (
            max(1, int(round(crop.size[0] * scale))),
            max(1, int(round(crop.size[1] * scale))),
        )
        crop_mpp = crop.resize(target_size, Image.Resampling.LANCZOS)

        mask = Image.open(WORKDIR / row["fullres_crop_mask"])
        mask_mpp = mask.resize(target_size, Image.Resampling.NEAREST)
        mask_arr = np.asarray(mask_mpp) > 0

        rgb = np.asarray(crop_mpp)
        rgb_masked = rgb.copy()
        rgb_masked[~mask_arr] = 255

        hed = rgb2hed(rgb_masked)
        hematoxylin = normalize_to_uint8(hed[:, :, 0], mask_arr)

        he_path = INPUTS / f"{name}_mpp0p5_HE.png"
        h_path = INPUTS / f"{name}_mpp0p5_hematoxylin.png"
        mask_path = INPUTS / f"{name}_mpp0p5_roi_mask.png"
        crop_mpp.save(he_path)
        Image.fromarray(hematoxylin).save(h_path)
        Image.fromarray((mask_arr.astype(np.uint8) * 255)).save(mask_path)

        rows_out.append(
            {
                "roi_number": roi_number,
                "name": name,
                "source_mpp": source_mpp,
                "target_mpp": TARGET_MPP,
                "scale": scale,
                "fullres_x0": x0,
                "fullres_y0": y0,
                "fullres_x1": x1,
                "fullres_y1": y1,
                "mpp0p5_width": target_size[0],
                "mpp0p5_height": target_size[1],
                "he_image": str(he_path.relative_to(WORKDIR)),
                "hematoxylin_image": str(h_path.relative_to(WORKDIR)),
                "roi_mask": str(mask_path.relative_to(WORKDIR)),
            }
        )
        print(f"Prepared {name}: {target_size[0]} x {target_size[1]}")

    with (SEG_TABLES / f"{SECTION}_cellpose_nuclei_input_manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(rows_out)

MANIFEST = SEG_DIR / "tables" / f"{SECTION}_cellpose_nuclei_input_manifest.csv"
RAW_LABELS = SEG_DIR / "raw_labels"
FILTERED_LABELS = SEG_DIR / "filtered_labels"
LABELS_NPZ = SEG_DIR / "labels_npz"
PREVIEWS = SEG_DIR / "previews"
DIAMETER = 20.0
CELLPROB_THRESHOLD = -4.0
FLOW_THRESHOLD = 2.0
MIN_SIZE = 5
AREA_MEAN_FRACTION = 0.20
TILE_SIZE = 2048
TILE_OVERLAP = 256
def read_manifest() -> list[dict]:
    with MANIFEST.open() as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda r: int(r["roi_number"]))
    return rows
def relabel_sequential(labels: np.ndarray) -> np.ndarray:
    unique = np.unique(labels)
    unique = unique[unique != 0]
    if len(unique) == 0:
        return np.zeros(labels.shape, dtype=np.int32)
    mapping = np.zeros(int(labels.max()) + 1, dtype=np.int32)
    mapping[unique] = np.arange(1, len(unique) + 1, dtype=np.int32)
    return mapping[labels]
def clip_labels_to_mask(labels: np.ndarray, roi_mask: np.ndarray, min_overlap_fraction: float = 0.5) -> np.ndarray:
    labels = labels.copy().astype(np.int32, copy=False)
    original_counts = np.bincount(labels.ravel())
    labels[~roi_mask] = 0
    ids, counts = np.unique(labels[labels > 0], return_counts=True)
    if len(ids) == 0:
        return labels

    keep = np.zeros(labels.max() + 1, dtype=bool)
    for label_id, clipped_count in zip(ids, counts):
        before = original_counts[label_id]
        if before > 0 and (clipped_count / before) >= min_overlap_fraction:
            keep[label_id] = True
    labels[~keep[labels]] = 0
    return relabel_sequential(labels)
def filter_small_by_mean(labels: np.ndarray) -> tuple[np.ndarray, dict]:
    ids, areas = np.unique(labels[labels > 0], return_counts=True)
    if len(ids) == 0:
        return labels.astype(np.int32), {
            "raw_labels": 0,
            "mean_area_px": 0.0,
            "area_threshold_px": 0.0,
            "filtered_labels": 0,
            "removed_small_labels": 0,
            "removed_small_area_px": 0,
        }
    mean_area = float(np.mean(areas))
    threshold = mean_area * AREA_MEAN_FRACTION
    keep_ids = ids[areas >= threshold]
    keep = np.zeros(labels.max() + 1, dtype=bool)
    keep[keep_ids] = True
    filtered = labels.copy()
    removed = (filtered > 0) & (~keep[filtered])
    removed_area = int(removed.sum())
    filtered[removed] = 0
    filtered = relabel_sequential(filtered)
    return filtered, {
        "raw_labels": int(len(ids)),
        "mean_area_px": mean_area,
        "area_threshold_px": threshold,
        "filtered_labels": int(len(keep_ids)),
        "removed_small_labels": int(len(ids) - len(keep_ids)),
        "removed_small_area_px": removed_area,
    }
def save_sparse_labels(labels: np.ndarray, path: Path) -> None:
    csr = sparse.csr_matrix(labels.astype(np.int32, copy=False))
    sparse.save_npz(path, csr)
def iter_tile_cores(height: int, width: int, tile_size: int, overlap: int):
    core_size = tile_size - 2 * overlap
    if core_size <= 0:
        raise ValueError("tile_size must be larger than 2 * overlap")
    y0 = 0
    while y0 < height:
        y1 = min(height, y0 + core_size)
        x0 = 0
        while x0 < width:
            x1 = min(width, x0 + core_size)
            tile_y0 = max(0, y0 - overlap)
            tile_x0 = max(0, x0 - overlap)
            tile_y1 = min(height, y1 + overlap)
            tile_x1 = min(width, x1 + overlap)
            yield (y0, y1, x0, x1), (tile_y0, tile_y1, tile_x0, tile_x1)
            x0 = x1
        y0 = y1
def segment_tiled(model: models.CellposeModel, image: np.ndarray, roi_mask: np.ndarray) -> np.ndarray:
    height, width = image.shape
    labels = np.zeros((height, width), dtype=np.int32)
    next_label = 1
    tiles = list(iter_tile_cores(height, width, TILE_SIZE, TILE_OVERLAP))
    for idx, (core, tile) in enumerate(tiles, start=1):
        y0, y1, x0, x1 = core
        ty0, ty1, tx0, tx1 = tile
        tile_mask = roi_mask[ty0:ty1, tx0:tx1]
        if int(tile_mask.sum()) < 500:
            continue
        tile_image = image[ty0:ty1, tx0:tx1]
        tile_labels, _, _ = model.eval(
            tile_image,
            channels=[0, 0],
            diameter=DIAMETER,
            flow_threshold=FLOW_THRESHOLD,
            cellprob_threshold=CELLPROB_THRESHOLD,
            min_size=MIN_SIZE,
            batch_size=64,
            normalize=True,
            invert=False,
            resample=False,
            tile_overlap=0.12,
        )
        tile_labels = np.asarray(tile_labels, dtype=np.int32)
        tile_labels[~tile_mask] = 0

        cy0 = y0 - ty0
        cy1 = y1 - ty0
        cx0 = x0 - tx0
        cx1 = x1 - tx0
        core_labels = tile_labels[cy0:cy1, cx0:cx1]
        present = np.unique(core_labels)
        present = present[present != 0]
        if len(present) == 0:
            print(f"  tile {idx}/{len(tiles)}: no labels", flush=True)
            continue
        mapping = np.zeros(int(core_labels.max()) + 1, dtype=np.int32)
        mapping[present] = np.arange(next_label, next_label + len(present), dtype=np.int32)
        relabeled = mapping[core_labels]
        next_label += len(present)
        labels[y0:y1, x0:x1] = relabeled
        print(f"  tile {idx}/{len(tiles)}: +{len(present):,} labels", flush=True)
    return labels
def overlay_boundaries(rgb: np.ndarray, labels: np.ndarray, color=(0, 255, 255)) -> np.ndarray:
    canvas = rgb.copy()
    boundaries = find_boundaries(labels, mode="outer")
    canvas[boundaries] = color
    return canvas
def make_preview(he_path: Path, raw_labels: np.ndarray, filtered_labels: np.ndarray, outpath: Path, title: str) -> None:
    rgb = np.asarray(Image.open(he_path).convert("RGB"))
    raw_overlay = Image.fromarray(overlay_boundaries(rgb, raw_labels, color=(255, 200, 0)))
    filtered_overlay = Image.fromarray(overlay_boundaries(rgb, filtered_labels, color=(0, 255, 255)))

    max_panel_width = 1500
    panels = []
    for image in [Image.open(he_path).convert("RGB"), raw_overlay, filtered_overlay]:
        image.thumbnail((max_panel_width, 1100), Image.Resampling.LANCZOS)
        panels.append(image.copy())

    w = sum(p.width for p in panels)
    h = max(p.height for p in panels) + 110
    canvas = Image.new("RGB", (w, h), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    try:
        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 32)
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 24)
    except Exception:
        font_title = font = ImageFont.load_default()
    draw.text((20, 16), title, fill=(20, 20, 20), font=font_title)
    labels = ["H&E crop", "raw nuclei labels", "filtered labels"]
    x = 0
    for panel, label in zip(panels, labels):
        draw.text((x + 20, 62), label, fill=(60, 60, 60), font=font)
        canvas.paste(panel, (x, 105))
        x += panel.width
    canvas.save(outpath)
def run_one(model: models.CellposeModel, row: dict) -> dict:
    name = row["name"]
    he_path = WORKDIR / row["he_image"]
    h_path = WORKDIR / row["hematoxylin_image"]
    mask_path = WORKDIR / row["roi_mask"]
    image = np.asarray(Image.open(h_path))
    roi_mask = np.asarray(Image.open(mask_path)) > 0

    print(f"Running Cellpose nuclei for {name} on {image.shape[1]} x {image.shape[0]}")
    raw = segment_tiled(model, image, roi_mask)
    raw = clip_labels_to_mask(raw, roi_mask)
    filtered, stats = filter_small_by_mean(raw)

    raw_path = RAW_LABELS / f"{name}_cellpose_nuclei_raw.tif"
    filtered_path = FILTERED_LABELS / f"{name}_cellpose_nuclei_filtered_area20pct.tif"
    npz_path = LABELS_NPZ / f"{name}_cellpose_nuclei_filtered_area20pct_mpp0p5.npz"
    preview_path = PREVIEWS / f"{name}_cellpose_nuclei_review.png"

    Image.fromarray(raw.astype(np.uint32)).save(raw_path, compression="tiff_deflate")
    Image.fromarray(filtered.astype(np.uint32)).save(filtered_path, compression="tiff_deflate")
    save_sparse_labels(filtered, npz_path)
    make_preview(
        he_path,
        raw,
        filtered,
        preview_path,
        (
            f"{name}: raw={stats['raw_labels']:,}, "
            f"filtered={stats['filtered_labels']:,}, "
            f"threshold={stats['area_threshold_px']:.1f}px"
        ),
    )
    del raw, filtered, image
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    stats.update(
        {
            "roi_number": int(row["roi_number"]),
            "name": name,
            "diameter": DIAMETER,
            "cellprob_threshold": CELLPROB_THRESHOLD,
            "flow_threshold": FLOW_THRESHOLD,
            "min_size": MIN_SIZE,
            "area_mean_fraction": AREA_MEAN_FRACTION,
            "tile_size": TILE_SIZE,
            "tile_overlap": TILE_OVERLAP,
            "raw_label_tif": str(raw_path.relative_to(WORKDIR)),
            "filtered_label_tif": str(filtered_path.relative_to(WORKDIR)),
            "filtered_label_npz": str(npz_path.relative_to(WORKDIR)),
            "preview": str(preview_path.relative_to(WORKDIR)),
        }
    )
    return stats
def segment(rois: list[int] | None = None) -> None:
    for path in [RAW_LABELS, FILTERED_LABELS, LABELS_NPZ, PREVIEWS, SEG_TABLES]:
        path.mkdir(parents=True, exist_ok=True)

    rows = read_manifest()
    if rois:
        wanted = set(rois)
        rows = [r for r in rows if int(r["roi_number"]) in wanted]
    if not rows:
        raise RuntimeError("No ROI rows selected")

    model = models.CellposeModel(gpu=True, model_type="nuclei")
    results = []
    for row in rows:
        results.append(run_one(model, row))

    summary_path = SEG_TABLES / f"{SECTION}_cellpose_nuclei_loose_area20pct_summary.csv"
    existing = []
    if summary_path.exists():
        with summary_path.open() as handle:
            existing = list(csv.DictReader(handle))
        processed = {int(r["roi_number"]) for r in results}
        existing = [r for r in existing if int(r["roi_number"]) not in processed]
    combined = existing + results
    combined.sort(key=lambda r: int(r["roi_number"]))

    with summary_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(combined[0].keys()))
        writer.writeheader()
        writer.writerows(combined)
    print(f"Wrote summary: {summary_path}")

SPACERANGER_BINS = ROOT / "Spaceranger_result" / "binned_outputs" / "square_002um"
SPACERANGER_IMAGES = ROOT / "Spaceranger_result" / "spatial"
ROI_MEMBERSHIP = WORKDIR / "roi_bins" / f"{SECTION}_qupath_roi_bin_membership.parquet"
SEG_SUMMARY = SEG_TABLES / f"{SECTION}_cellpose_nuclei_loose_area20pct_summary.csv"
CELL_DIR = WORKDIR / "bin2cell_nuclei_loose"
PER_ROI_BINS = CELL_DIR / "per_roi_bins"
PER_ROI_CELLS = CELL_DIR / "per_roi_cells"
CELL_TABLES = CELL_DIR / "tables"
LABELS_KEY = "labels_nuclei"
EXPANDED_LABELS_KEY = "labels_nuclei_expanded"
QC_BIN_COUNT_MIN = 5
QC_TOTAL_COUNTS_MIN = 50
QC_N_GENES_MIN = 40
def read_csv_dict(path: Path, key: str) -> dict:
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    return {row[key]: row for row in rows}
def ensure_dirs() -> None:
    for path in [CELL_DIR, PER_ROI_BINS, PER_ROI_CELLS, CELL_TABLES]:
        path.mkdir(parents=True, exist_ok=True)
def load_base_adata() -> ad.AnnData:
    print("Loading 2 um Visium HD bins", flush=True)
    adata = b2c.read_visium(
        SPACERANGER_BINS,
        source_image_path=FULLRES_IMAGE,
        spaceranger_image_path=SPACERANGER_IMAGES,
    )
    adata.var_names_make_unique()
    adata.uns["sample_id"] = SECTION
    return adata
def add_local_spatial(adata: ad.AnnData, roi_row: dict) -> None:
    x0 = int(roi_row["fullres_x0"])
    y0 = int(roi_row["fullres_y0"])
    adata.obsm["spatial_fullres"] = adata.obsm["spatial"].copy()
    adata.obsm["spatial"] = adata.obsm["spatial"].copy()
    adata.obsm["spatial"][:, 0] -= x0
    adata.obsm["spatial"][:, 1] -= y0
    adata.obs["x_fullres"] = adata.obsm["spatial_fullres"][:, 0]
    adata.obs["y_fullres"] = adata.obsm["spatial_fullres"][:, 1]
    adata.obs["x_local_fullres"] = adata.obsm["spatial"][:, 0]
    adata.obs["y_local_fullres"] = adata.obsm["spatial"][:, 1]
def annotate_cell_coordinates(cdata: ad.AnnData, roi_number: int, roi_name: str) -> None:
    cdata.obs["roi_number"] = roi_number
    cdata.obs["roi_name"] = roi_name
    cdata.obs["sample_id"] = SECTION
    cdata.obs["x_local_fullres"] = cdata.obsm["spatial"][:, 0]
    cdata.obs["y_local_fullres"] = cdata.obsm["spatial"][:, 1]
    cdata.obs["x_fullres"] = cdata.obsm["spatial_fullres"][:, 0]
    cdata.obs["y_fullres"] = cdata.obsm["spatial_fullres"][:, 1]
    scale_hires = cdata.uns["spatial"][list(cdata.uns["spatial"].keys())[0]]["scalefactors"]["tissue_hires_scalef"]
    cdata.obs["x_hires"] = cdata.obs["x_fullres"].to_numpy() * scale_hires
    cdata.obs["y_hires"] = cdata.obs["y_fullres"].to_numpy() * scale_hires
    cdata.obs["object_id_local"] = cdata.obs["object_id"].astype(int).to_numpy()
    cdata.obs["global_object_id"] = [f"{SECTION}_tissue_{roi_number}_cell_{oid}" for oid in cdata.obs["object_id_local"]]
    cdata.obs_names = cdata.obs["global_object_id"].astype(str)
def make_qc(cdata: ad.AnnData) -> ad.AnnData:
    qc = cdata.copy()
    sc.pp.calculate_qc_metrics(qc, inplace=True, percent_top=[50, 100, 200, 500], log1p=True)
    keep = (
        (qc.obs["bin_count"] >= QC_BIN_COUNT_MIN)
        & (qc.obs["total_counts"] >= QC_TOTAL_COUNTS_MIN)
        & (qc.obs["n_genes_by_counts"] >= QC_N_GENES_MIN)
    )
    return qc[keep].copy()
def build() -> None:
    ensure_dirs()
    roi_rows = read_csv_dict(ROI_SUMMARY, "name")
    seg_rows = read_csv_dict(SEG_SUMMARY, "name")
    membership = pd.read_parquet(ROI_MEMBERSHIP, columns=["barcode", "roi_kind", "roi_number", "roi_name"])
    membership = membership[membership["roi_kind"] == "tissue"].copy()

    base = load_base_adata()
    base_barcodes = set(base.obs_names)
    raw_cells = []
    qc_cells = []
    summary_rows = []

    for roi_number in (int(r["roi_number"]) for r in read_roi_rows()):
        roi_name = f"{SECTION}_tissue_{roi_number}"
        print(f"\nProcessing {roi_name}", flush=True)
        roi_barcodes = membership.loc[membership["roi_name"] == roi_name, "barcode"].astype(str)
        roi_barcodes = [bc for bc in roi_barcodes if bc in base_barcodes]
        if not roi_barcodes:
            raise RuntimeError(f"No matrix barcodes found for {roi_name}")

        adata = base[roi_barcodes, :].copy()
        adata.obs["roi_number"] = roi_number
        adata.obs["roi_name"] = roi_name
        adata.obs["sample_id"] = SECTION
        add_local_spatial(adata, roi_rows[roi_name])

        labels_npz = WORKDIR / seg_rows[roi_name]["filtered_label_npz"]
        print(f"  bins: {adata.n_obs:,}; inserting labels from {labels_npz.name}", flush=True)
        b2c.insert_labels(
            adata,
            str(labels_npz),
            basis="spatial",
            spatial_key="spatial",
            mpp=TARGET_MPP,
            labels_key=LABELS_KEY,
        )
        assigned_bins = int((adata.obs[LABELS_KEY] > 0).sum())
        assigned_labels = int(adata.obs.loc[adata.obs[LABELS_KEY] > 0, LABELS_KEY].nunique())
        print(f"  assigned bins: {assigned_bins:,}; assigned labels: {assigned_labels:,}", flush=True)

        b2c.expand_labels(
            adata,
            labels_key=LABELS_KEY,
            expanded_labels_key=EXPANDED_LABELS_KEY,
            algorithm="max_bin_distance",
            max_bin_distance=2,
            k=4,
            subset_pca=True,
        )
        expanded_bins = int((adata.obs[EXPANDED_LABELS_KEY] > 0).sum())
        expanded_labels = int(adata.obs.loc[adata.obs[EXPANDED_LABELS_KEY] > 0, EXPANDED_LABELS_KEY].nunique())
        print(f"  expanded bins: {expanded_bins:,}; expanded labels: {expanded_labels:,}", flush=True)

        cdata = b2c.bin_to_cell(
            adata,
            labels_key=EXPANDED_LABELS_KEY,
            spatial_keys=["spatial", "spatial_fullres"],
        )
        annotate_cell_coordinates(cdata, roi_number, roi_name)
        qc = make_qc(cdata)

        bin_path = PER_ROI_BINS / f"{roi_name}_bins_with_nuclei_labels.h5ad"
        raw_path = PER_ROI_CELLS / f"{roi_name}_cdata_nuclei_loose_raw.h5ad"
        qc_path = PER_ROI_CELLS / f"{roi_name}_cdata_nuclei_loose_qc.h5ad"
        print(f"  cells raw: {cdata.n_obs:,}; cells QC: {qc.n_obs:,}", flush=True)
        adata.write_h5ad(bin_path)
        cdata.write_h5ad(raw_path)
        qc.write_h5ad(qc_path)

        raw_cells.append(cdata)
        qc_cells.append(qc)
        summary_rows.append(
            {
                "roi_number": roi_number,
                "roi_name": roi_name,
                "bins_in_matrix_roi": adata.n_obs,
                "bins_with_nucleus_label": assigned_bins,
                "nucleus_labels_observed_in_bins": assigned_labels,
                "bins_with_expanded_label": expanded_bins,
                "expanded_labels_observed_in_bins": expanded_labels,
                "cells_raw": cdata.n_obs,
                "cells_qc": qc.n_obs,
                "qc_bin_count_min": QC_BIN_COUNT_MIN,
                "qc_total_counts_min": QC_TOTAL_COUNTS_MIN,
                "qc_n_genes_by_counts_min": QC_N_GENES_MIN,
                "bin_h5ad": str(bin_path.relative_to(WORKDIR)),
                "cell_raw_h5ad": str(raw_path.relative_to(WORKDIR)),
                "cell_qc_h5ad": str(qc_path.relative_to(WORKDIR)),
            }
        )

    print("\nConcatenating per-ROI cell AnnData objects", flush=True)
    combined_raw = ad.concat(raw_cells, axis=0, join="outer", merge="same", uns_merge="first", index_unique=None)
    combined_qc = ad.concat(qc_cells, axis=0, join="outer", merge="same", uns_merge="first", index_unique=None)
    combined_raw.write_h5ad(CELL_DIR / f"{SECTION}_cdata_nuclei_loose_raw.h5ad")
    combined_qc.write_h5ad(CELL_DIR / f"{SECTION}_cdata_nuclei_loose_qc.h5ad")

    with (CELL_TABLES / f"{SECTION}_bin2cell_nuclei_loose_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    with (CELL_TABLES / f"{SECTION}_bin2cell_nuclei_loose_combined_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["metric", "value"])
        writer.writeheader()
        writer.writerow({"metric": "raw_cells", "value": combined_raw.n_obs})
        writer.writerow({"metric": "qc_cells", "value": combined_qc.n_obs})
        writer.writerow({"metric": "n_genes", "value": combined_raw.n_vars})
        writer.writerow({"metric": "qc_bin_count_min", "value": QC_BIN_COUNT_MIN})
        writer.writerow({"metric": "qc_total_counts_min", "value": QC_TOTAL_COUNTS_MIN})
        writer.writerow({"metric": "qc_n_genes_by_counts_min", "value": QC_N_GENES_MIN})
    print(f"Done. Wrote outputs under {CELL_DIR}", flush=True)


STAGES = {"prepare": prepare, "segment": segment, "build": build}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="*", choices=list(STAGES), help="stage(s) to run; default all")
    parser.add_argument("--roi", type=int, nargs="*", help="ROI number(s) for the segment stage; default all")
    args = parser.parse_args()

    for name in args.stage or list(STAGES):
        print(f"\n=== {name} ===", flush=True)
        if name == "segment":
            segment(args.roi)
        else:
            STAGES[name]()


if __name__ == "__main__":
    main()
