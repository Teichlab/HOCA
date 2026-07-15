#!/usr/bin/env python3

"""Plot square CNS-style UMAPs for healthy and joint lineages.

Reads obs metadata and the embedding (the stored X_umap, or X_scVI when
ALWAYS_USE_EXISTING_UMAP is off and neighbours/UMAP are recomputed), drops the
low-quality labels from the plot, and writes transparent UMAPs.
"""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path
import colorsys
import re

import anndata as ad
import matplotlib as mpl

mpl.use("Agg")
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "DejaVu Sans"

import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from adjustText import adjust_text

HEALTHY_DIR = Path(f"{HOCA_DATA}/h5ad/healthy_lineages_plotting")
DISEASE_DIR = Path(f"{HOCA_DATA}/h5ad/disease_lineages_plotting")
OUT_ROOT = Path(f"{HOCA_DATA}/h5ad/lineage_umap_square_cns")
FIG_DIR = OUT_ROOT / "figures"
TABLE_DIR = OUT_ROOT / "tables"

N_NEIGHBORS = 20
UMAP_MIN_DIST = 0.5
RANDOM_STATE = 0
ALWAYS_USE_EXISTING_UMAP = True

LOWQ_RE = re.compile(r"(?:lowq|low\s*q|lowq_r2|doublet|doulet)", re.IGNORECASE)

# Fibroblast, mesenchyme and mural lineages have dedicated UMAPs in Fig. 3 and Fig. 4.
SKIP_FILES = {
    "Healthy_non_pulp_mesenchyme_well_annotated_clean.h5ad",
    "Joint_non_pulp_fib_annotated.h5ad",
    "Joint_mural_annotated.h5ad",
}

LABEL_COLS_HEALTHY = ("celltype_level4",)
LABEL_COLS_DISEASE = ("Annotated", "celltype_level4")
FILTER_COLS = (
    "Annotated",
    "celltype_joint",
    "celltype_state",
    "celltype_level4",
    "celltype_level3",
    "celltype_level2",
)

FAMILY_PALETTES = {
    "T": [
        "#315C8C", "#4B78A8", "#5E8DB8", "#7B6FAE", "#8D5D9F", "#B46AA0",
        "#C2788D", "#D28B72", "#9FA65C", "#6AA66F", "#4E9B88", "#5C93A6",
        "#A6B6D8", "#C6A6C9", "#D7B49E", "#8B7A5E",
    ],
    "B": [
        "#2D6F73", "#3C8B91", "#5AA7A8", "#7EBDB8", "#A6D0C8", "#4F6FAE",
        "#7588C0", "#9A8EC8", "#C0A6CF", "#D1B6B2", "#7A9C63", "#B5A35B",
    ],
    "Myeloid": [
        "#8F3A22", "#B85032", "#C66C3E", "#D88A52", "#E5A76C", "#A67C52",
        "#7E5B45", "#B45F5A", "#C9827A", "#E0B091", "#8B6B3C", "#AFA05B",
    ],
    "Endothelium": [
        "#7F1D1D", "#9F3434", "#B94A4A", "#CF6666", "#DE8A8A", "#C75D86",
        "#9E6599", "#7D7FAE", "#5B8EAA", "#6EA8A5", "#A0B48A", "#D2A56C",
    ],
    "Mural": [
        "#4C4C4C", "#666666", "#7D7D7D", "#969696", "#B0B0B0", "#7B6A8E",
        "#9E7BB5", "#8A6F5C", "#B28A63", "#6F8A7A", "#4F7F7A",
    ],
    "Epithelial": [
        "#005A32", "#0B6E4F", "#1B7837", "#2E7D46", "#4F9F5A", "#79B96F",
        "#A0C96D", "#C5D982", "#E1E6A3", "#8CA35A", "#5E8B63", "#2F6F73",
        "#B58A4A", "#D19C63", "#C0785A",
    ],
    "Fibro": [
        "#4AAE79", "#2F8F83", "#4EA7B7", "#5B7894", "#7B4EA3", "#9E7BB5",
        "#D49A2A", "#E39C37", "#B56C5E", "#C43C39", "#8F2D2E", "#4F6FAE",
        "#9FA65C", "#7E8F72",
    ],
    "Neural": [
        "#5E4A8A", "#7A63A5", "#9A82BE", "#B9A6CF", "#8A6F5C", "#A88462",
        "#6E8E7A", "#4E7F87", "#8D7DB5",
    ],
    "Muscle": [
        "#6B4A3A", "#8C564B", "#A66A5A", "#B98470", "#C7A27E", "#8A7A5E",
        "#6F8A72", "#7B6A8E",
    ],
}

LINEAGE_HINTS = [
    ("_T_", "T"),
    ("Healthy_T", "T"),
    ("_B_", "B"),
    ("Healthy_B", "B"),
    ("myeloid", "Myeloid"),
    ("endo", "Endothelium"),
    ("endothelium", "Endothelium"),
    ("mural", "Mural"),
    ("gland_epi", "Epithelial"),
    ("gland_epith", "Epithelial"),
    ("non_malignant_epi", "Epithelial"),
    ("malignant_epi", "Epithelial"),
    ("epithelium", "Epithelial"),
    ("epithelium", "Epithelial"),
    ("pulp_fib", "Fibro"),
    ("mesenchyme", "Fibro"),
    ("neural", "Neural"),
    ("muscle", "Muscle"),
]


ABBREV_REPLACE = {
    "ACC basal-myoepithelial": "ACC basal-myoepi",
    "CCL19+ pericyte": "CCL19+ peri.",
    "CCL2+ resident macrophage": "CCL2+ res. mac",
    "CD24+ up-valve lymphatic endo": "CD24+ ly. endo",
    "CFH+ inflammatory JE cell": "CFH+ infl. JE",
    "CYB5R2+ Seromucous acinar": "CYB5R2+ sero-muc.",
    "Cycling KRT14+ squamous epi": "Cycling KRT14+ sq.",
    "FCGR3A+ non-classical monocyte": "FCGR3A+ non-class. mono",
    "FCRL4+ class-switched mem B": "FCRL4+ class-sw. B",
    "FCRL4+ unswitched mem B": "FCRL4+ unsw. B",
    "FOLR2+ resident macrophage": "FOLR2+ res. mac",
    "Fast skeletal muscle cell": "Fast skel. muscle",
    "GC B-derived PC precursor": "GC-B PC precur.",
    "GJA4+ low-valve lymphatic endo": "GJA4+ ly. endo",
    "GPIHBP1+ barrier-like capillary endo": "GPIHBP1+ cap. endo",
    "GPNMB+ malignant squamous": "GPNMB+ malig. sq.",
    "IL1RN+ inflammatory monocyte": "IL1RN+ infl. mono",
    "KRT14+ cycling squamous": "KRT14+ cycling sq.",
    "KRT14+ malignant squamous": "KRT14+ malig. sq.",
    "KRT4+ differentiated squamous": "KRT4+ diff. sq.",
    "Luminal excretory duct cell": "Luminal duct",
    "MEIS2+ serous acinar cell": "MEIS2+ serous acinar",
    "MUC1+ malignant squamous": "MUC1+ malig. sq.",
    "MUC5B+ TFF3+ mucous acinar cell": "MUC5B+TFF3+ mucous",
    "MUC5B+ TFF3- mucous acinar cell": "MUC5B+TFF3- mucous",
    "MUC5B+TFF3+ mucous acinar": "MUC5B+TFF3+ mucous",
    "MUC5B+TFF3- mucous acinar": "MUC5B+TFF3- mucous",
    "Mem B-derived PC precursor": "Mem-B PC precur.",
    "Myelinating Schwann cell": "Myelin Schwann",
    "Non-myelinating Schwann cell": "Non-myelin Schwann",
    "Osteogenic-like pulp fib": "Osteogenic pulp fib",
    "PA neural-myxoid stroma": "PA neural-myxoid",
    "PPP2R2B+ neural-like cell": "PPP2R2B+ neural-like",
    "S100A8+ classical monocyte": "S100A8+ class. mono",
    "SPARC+ pericyte": "SPARC+ pericyte",
    "SPRR+ stratified JE cell": "SPRR+ strat. JE",
    "Skeletal muscle satellite cell": "Skel. muscle sat.",
    "Slow skeletal muscle cell": "Slow skel. muscle",
    "Stress-responsive pulp fib": "Stress-resp. pulp fib",
    "Stressed-response pulp fib": "Stress-resp. pulp fib",
    "Unswitched FCRL4+ Mem B": "FCRL4+ unsw. B",
    "VEGFA+ angiogenic malignant squamous": "VEGFA+ angio. malig.",
    "Effector cytotoxic CD8 T": "Eff. cytotox. CD8 T",
    "Transitional memory T": "Trans. memory T",
    "Activated naive CD4 T": "Act. naive CD4 T",
    "CM non-Tfh CD4 T": "CM non-Tfh CD4",
    "IFN-responsive T": "IFN-resp. T",
    "Stress-responsive fib": "Stress-responsive fib",
    "Antigen-presenting fib": "AP fib",
    "Peri-epithelial fib": "Peri-epithelial fib",
    "Inflammatory fib": "Inflam. fib",
    "Perivascular fib": "Perivas. fib",
    "Class-switched mem B": "Class-sw. mem B",
    "Unswitched mem B": "Unsw. mem B",
    "Memory B-derived PC precursor": "Mem-B PC precur.",
    "Activated DC2": "Act. DC2",
    "Activated neutrophil": "Act. neutrophil",
    "Basophil/eosinophil": "Bas./eosin.",
    "HNSCC malignant epithelial": "HNSCC malig. epi",
    "Pleomorphic adenoma epithelial": "PA epi",
    "ACC tumor epithelial": "ACC tumor epi",
}

def setup_dirs() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

def display_label(label: str) -> str:
    text = ABBREV_REPLACE.get(str(label), str(label))
    text = text.replace("lymphatic endo", "ly. endo")
    text = text.replace("capillary endo", "cap. endo")
    text = text.replace("macrophage", "mac")
    text = text.replace("monocyte", "mono")
    text = text.replace("neutrophil", "neutro")
    text = text.replace("pericyte", "peri.")
    text = text.replace("epithelial", "epi")
    text = text.replace("squamous", "sq.")
    text = text.replace("malignant", "malig.")
    text = text.replace("inflammatory", "infl.")
    text = text.replace("classical", "class.")
    text = text.replace("differentiated", "diff.")
    text = text.replace("activated", "act.")
    text = text.replace("seromucous", "sero-muc.")
    text = text.replace("Seromucous", "Sero-muc.")
    text = text.replace(" precursor", " precur.")
    text = text.replace(" memory ", " mem. ")
    text = text.replace("Memory ", "Mem. ")
    text = text.replace(" regulatory T cell", " Treg")
    text = text.replace(" regulatory T", " Treg")
    text = text.replace(" resident ", " res. ")
    text = text.replace(" activated ", " act. ")
    text = text.replace(" derived ", "-der. ")
    text = text.replace(" class-switched ", " class-sw. ")
    text = text.replace(" gingival ", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text

def transform_umap_to_square(coords: np.ndarray, q_low: float = 0.0005, q_high: float = 0.9995) -> np.ndarray:
    """Rescale the embedding into the unit square."""
    lo = np.quantile(coords, q_low, axis=0)
    hi = np.quantile(coords, q_high, axis=0)
    span = float(np.max(np.maximum(hi - lo, 1e-6)))
    centre = (hi + lo) / 2.0
    out = (coords - centre) / span + 0.5
    return np.clip(out, -0.035, 1.035)

def infer_family(path: Path) -> str:
    name = path.name
    low = name.lower()
    for token, family in LINEAGE_HINTS:
        if token.lower() in low or token in name:
            return family
    return "Other"

def darken_color(color: str, light_mult: float = 0.56, sat_mult: float = 1.05) -> str:
    r, g, b = mcolors.to_rgb(color)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    l = max(0.12, min(0.45, l * light_mult))
    s = max(0.25, min(0.72, s * sat_mult))
    return mcolors.to_hex(colorsys.hls_to_rgb(h, l, s))

def make_palette(labels: list[str], family: str) -> dict[str, str]:
    base = FAMILY_PALETTES.get(family, FAMILY_PALETTES["Muscle"])
    # Interleave colors so adjacent abundance-ranked clusters are not too close.
    if len(base) > 4:
        evens = base[::2]
        odds = base[1::2]
        base = evens + odds
    extra = []
    for cmap_name in ("tab20b", "tab20c", "Set2", "Dark2"):
        cmap = plt.get_cmap(cmap_name)
        extra.extend(mcolors.to_hex(cmap(i)) for i in range(cmap.N))
    pool = base + [c for c in extra if c not in base]
    return {lab: pool[i % len(pool)] for i, lab in enumerate(labels)}

def output_pdf_path(path: Path, label_col: str, dataset_group: str) -> Path:
    safe_label = label_col.replace("/", "_")
    stem = f"{path.stem}_{safe_label}_umap_XscVI_n20_minDist05"
    return FIG_DIR / dataset_group / f"{stem}.pdf"

def read_light_adata(path: Path, use_existing_umap: bool) -> tuple[ad.AnnData, dict[str, int]]:
    backed = ad.read_h5ad(path, backed="r")
    obs_cols = [c for c in FILTER_COLS if c in backed.obs.columns]
    obs = backed.obs[obs_cols].copy()
    obs.index = obs.index.astype(str)

    keep = pd.Series(True, index=obs.index)
    lowq_mask = pd.Series(False, index=obs.index)
    for col in obs_cols:
        vals = obs[col].astype("string")
        lowq_mask |= vals.str.contains(LOWQ_RE, na=False)
    keep &= ~lowq_mask

    if use_existing_umap:
        x_umap = np.asarray(backed.obsm["X_umap"], dtype=np.float32)
        x_umap = x_umap[keep.to_numpy()]
        x_scvi_dim = int(backed.obsm["X_scVI"].shape[1]) if "X_scVI" in backed.obsm else -1
    else:
        x_scvi = np.asarray(backed.obsm["X_scVI"], dtype=np.float32)
        x_scvi = x_scvi[keep.to_numpy()]
        x_scvi_dim = int(x_scvi.shape[1])
    obs = obs.loc[keep].copy()
    if hasattr(backed, "file") and backed.file is not None:
        backed.file.close()

    light = ad.AnnData(obs=obs)
    if use_existing_umap:
        light.obsm["X_umap"] = x_umap
    else:
        light.obsm["X_scVI"] = x_scvi
    stats = {
        "n_before": int(len(keep)),
        "n_lowq_doublet_removed": int(lowq_mask.sum()),
        "n_after": int(light.n_obs),
        "x_scvi_dim": x_scvi_dim,
    }
    return light, stats

def compute_umap(adata: ad.AnnData) -> None:
    sc.pp.neighbors(adata, use_rep="X_scVI", n_neighbors=N_NEIGHBORS)
    sc.tl.umap(adata, min_dist=UMAP_MIN_DIST, random_state=RANDOM_STATE)

def plot_umap(
    adata: ad.AnnData,
    path: Path,
    label_col: str,
    dataset_group: str,
    family: str,
) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    obs = adata.obs.copy()
    labels = obs[label_col].astype("string").fillna("NA").astype(str)
    valid = ~labels.str.contains(LOWQ_RE, na=False)
    obs = obs.loc[valid].copy()
    labels = labels.loc[valid]
    coords_raw = np.asarray(adata.obsm["X_umap"], dtype=np.float32)[valid.to_numpy()]
    coords = transform_umap_to_square(coords_raw)

    counts = labels.value_counts()
    labels_order = counts.index.tolist()
    palette = make_palette(labels_order, family)

    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    fig.patch.set_alpha(0)
    ax.set_facecolor((1, 1, 1, 0))

    point_size = float(np.clip(70000.0 / max(len(labels), 1), 0.55, 8.0))
    if len(labels) < 5000:
        point_size = float(np.clip(15000.0 / max(len(labels), 1), 3.2, 8.0))
    point_alpha = 0.78 if len(labels) < 100000 else 0.72

    draw_order = counts.sort_values(ascending=False).index.tolist()
    for lab in draw_order:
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
        )

    min_label_cells = max(20, int(len(labels) * 0.0004))
    label_rows = []
    for lab, n in counts.items():
        if n < min_label_cells:
            continue
        sub = coords[labels.eq(lab).to_numpy()]
        label_rows.append(
            {
                "label_raw": lab,
                "label": display_label(lab),
                "n_cells": int(n),
                "x": float(np.median(sub[:, 0])),
                "y": float(np.median(sub[:, 1])),
                "cluster_color": palette[lab],
                "label_color": darken_color(palette[lab]),
            }
        )
    label_df = pd.DataFrame(label_rows)

    fontsize = float(np.clip(10.8 - 0.055 * max(len(label_rows) - 8, 0), 7.6, 10.8))
    texts = []
    for row in label_df.itertuples(index=False):
        texts.append(
            ax.text(
                row.x,
                row.y,
                row.label,
                ha="center",
                va="center",
                fontsize=fontsize,
                fontweight="bold",
                color=row.label_color,
                path_effects=[pe.withStroke(linewidth=1.55, foreground="white", alpha=0.95)],
                clip_on=False,
                zorder=5,
            )
        )
    if len(texts) > 1:
        adjust_text(
            texts,
            ax=ax,
            expand=(1.04, 1.10),
            force_text=(0.05, 0.10),
            force_static=(0.02, 0.04),
            only_move={"text": "xy"},
            prevent_crossings=True,
            iter_lim=120,
        )
        for text, idx in zip(texts, label_df.index):
            label_df.loc[idx, "x_plot"] = text.get_position()[0]
            label_df.loc[idx, "y_plot"] = text.get_position()[1]
    else:
        label_df["x_plot"] = label_df["x"] if len(label_df) else []
        label_df["y_plot"] = label_df["y"] if len(label_df) else []

    if len(label_df):
        for row in label_df.itertuples(index=False):
            dist = float(np.hypot(row.x_plot - row.x, row.y_plot - row.y))
            if dist > 0.055:
                ax.plot(
                    [row.x, row.x_plot],
                    [row.y, row.y_plot],
                    color=row.label_color,
                    linewidth=0.45,
                    alpha=0.55,
                    zorder=3,
                    solid_capstyle="round",
                    clip_on=False,
                )

    ax.set_xlim(-0.045, 1.045)
    ax.set_ylim(-0.045, 1.045)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.subplots_adjust(left=0.025, right=0.975, bottom=0.025, top=0.975)

    pdf = output_pdf_path(path, label_col, dataset_group)
    out_prefix = pdf.with_suffix("")
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    png = out_prefix.with_suffix(".png")
    fig.savefig(pdf, dpi=300, transparent=True)
    fig.savefig(png, dpi=420, transparent=True)
    plt.close(fig)

    palette_df = pd.DataFrame(
        {
            "input_file": str(path),
            "dataset_group": dataset_group,
            "label_col": label_col,
            "family": family,
            "label_raw": labels_order,
            "label_display": [display_label(x) for x in labels_order],
            "n_cells": [int(counts[x]) for x in labels_order],
            "cluster_color": [palette[x] for x in labels_order],
            "label_color": [darken_color(palette[x]) for x in labels_order],
            "point_size": point_size,
            "point_alpha": point_alpha,
            "label_fontsize": fontsize,
            "pdf": str(pdf),
            "png": str(png),
        }
    )
    if len(label_df):
        label_df.insert(0, "input_file", str(path))
        label_df.insert(1, "dataset_group", dataset_group)
        label_df.insert(2, "label_col", label_col)
        label_df.insert(3, "family", family)
        label_df["pdf"] = str(pdf)
    else:
        label_df = pd.DataFrame(columns=["input_file", "dataset_group", "label_col", "family", "pdf"])
    return palette_df, label_df, pdf

def source_files() -> list[tuple[str, Path]]:
    items: list[tuple[str, Path]] = []
    for p in sorted(HEALTHY_DIR.glob("*.h5ad")):
        if p.name not in SKIP_FILES:
            items.append(("healthy", p))
    for p in sorted(DISEASE_DIR.glob("*.h5ad")):
        if p.name not in SKIP_FILES:
            items.append(("disease", p))
    return items

def main() -> None:
    setup_dirs()
    manifest_rows = []
    palette_tables = []
    label_tables = []

    files = source_files()
    print(f"Files to process: {len(files)}")
    for i, (group, path) in enumerate(files, start=1):
        family = infer_family(path)
        print(f"[{i}/{len(files)}] {group} {path.name} family={family}", flush=True)
        label_cols = LABEL_COLS_HEALTHY if group == "healthy" else LABEL_COLS_DISEASE
        use_existing_umap = ALWAYS_USE_EXISTING_UMAP or group == "disease"
        adata, stats = read_light_adata(path, use_existing_umap=use_existing_umap)
        if adata.n_obs == 0:
            manifest_rows.append({"input_file": str(path), "dataset_group": group, "status": "empty_after_filter", **stats})
            continue

        if not use_existing_umap:
            compute_umap(adata)

        made = []
        for label_col in label_cols:
            if label_col not in adata.obs.columns:
                continue
            if adata.obs[label_col].dropna().astype(str).nunique() < 2:
                continue
            palette_df, label_df, pdf = plot_umap(adata, path, label_col, group, family)
            palette_tables.append(palette_df)
            label_tables.append(label_df)
            made.append(str(pdf))
            print(f"    wrote {pdf}", flush=True)

        manifest_rows.append(
            {
                "input_file": str(path),
                "dataset_group": group,
                "family": family,
                "status": "ok",
                **stats,
                "n_neighbors": N_NEIGHBORS,
                "umap_min_dist": UMAP_MIN_DIST,
                "random_state": RANDOM_STATE,
                "umap_source": "existing_X_umap" if use_existing_umap else "recomputed_from_X_scVI",
                "figures": "; ".join(made),
            }
        )

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(TABLE_DIR / "lineage_square_cns_umap_manifest.tsv", sep="\t", index=False)
    if palette_tables:
        pd.concat(palette_tables, ignore_index=True).to_csv(
            TABLE_DIR / "lineage_square_cns_umap_palette.tsv", sep="\t", index=False
        )
    if label_tables:
        pd.concat(label_tables, ignore_index=True).to_csv(
            TABLE_DIR / "lineage_square_cns_umap_label_positions.tsv", sep="\t", index=False
        )
    print(f"Done. Manifest: {TABLE_DIR / 'lineage_square_cns_umap_manifest.tsv'}")

if __name__ == "__main__":
    main()
