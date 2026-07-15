import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")

import colorsys
from pathlib import Path
from datetime import datetime

import anndata as ad
import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Polygon, Rectangle
from pandas.api.types import CategoricalDtype

def _to_hex(color):
    return mcolors.to_hex(color)

def _adjust_hls(color, hue_shift=0.0, light_shift=0.0, sat_mult=1.0):
    r, g, b = mcolors.to_rgb(color)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    h = (h + hue_shift) % 1.0
    if light_shift >= 0:
        l = l + (1 - l) * light_shift
    else:
        l = l * (1 + light_shift)
    s = np.clip(s * sat_mult, 0, 1)
    return _to_hex(colorsys.hls_to_rgb(h, l, s))

def _blend_colors(colors):
    if not colors:
        return "#BBBBBB"
    arr = np.array([mcolors.to_rgb(c) for c in colors], dtype=float)
    return _to_hex(arr.mean(axis=0))

def _get_cmap(cmap, name="custom_cmap"):
    if isinstance(cmap, mcolors.Colormap):
        return cmap
    if isinstance(cmap, (list, tuple)):
        return mcolors.LinearSegmentedColormap.from_list(name, list(cmap))
    return plt.get_cmap(cmap)

def _display_label(label, label_map=None, max_len=18):
    """Return a compact display label."""
    text = str(label)
    if label_map is not None and text in label_map:
        return str(label_map[text])
    if len(text) <= max_len:
        return text
    replacements = {
        "Epithelial": "Epi",
        "epithelial": "epi",
        "Endothelium": "Endo",
        "endothelium": "endo",
        "Lymphatic": "Lymph",
        "Capillary": "Cap",
        "Arterial": "Art",
        "Venous": "Ven",
        "Stromal": "Str",
        "Fibroblast": "Fib",
        "Macrophage": "Macro",
        "Granulocyte": "Gran",
        "Follicular": "Fol",
        "Innate-like": "Inn-like",
        "Suprabasal": "Supra",
        "Junctional": "Junc",
        "Specialized": "Spec",
        "Myoepithelial": "Myoepi",
    }
    compact = text
    for old, new in replacements.items():
        compact = compact.replace(old, new)
    if len(compact) <= max_len:
        return compact
    parts = compact.replace("/", " /").split()
    if len(parts) > 1:
        compact = " ".join([parts[0]] + [x[:4].rstrip("-_") for x in parts[1:]])
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 1].rstrip() + "."

def _darken_label_color(color):
    r, g, b = mcolors.to_rgb(color)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    l = min(0.44, max(0.24, l * 0.58))
    s = min(0.82, s * 0.88)
    return _to_hex(colorsys.hls_to_rgb(h, l, s))

def _draw_flow(ax, x0, x1, sy0, sy1, ty0, ty1, color, alpha=0.74):
    t = np.linspace(0, 1, 120)
    s = 3 * t**2 - 2 * t**3
    xs = x0 + (x1 - x0) * t
    top = sy1 + (ty1 - sy1) * s
    bot = sy0 + (ty0 - sy0) * s
    poly_x = np.concatenate([xs, xs[::-1]])
    poly_y = np.concatenate([top, bot[::-1]])
    ax.add_patch(
        Polygon(
            np.column_stack([poly_x, poly_y]),
            closed=True,
            facecolor=color,
            edgecolor="none",
            alpha=alpha,
        )
    )

def _repel_positions(targets, ymin=0.0, ymax=1.0, min_gap=0.006):
    if len(targets) == 0:
        return np.array([])
    ys = np.array(targets, dtype=float)
    ys[0] = max(ys[0], ymin)
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + min_gap)
    overflow = ys[-1] - ymax
    if overflow > 0:
        ys -= overflow
    if ys[0] < ymin:
        ys += ymin - ys[0]
    for i in range(len(ys) - 2, -1, -1):
        ys[i] = min(ys[i], ys[i + 1] - min_gap)
    return np.clip(ys, ymin, ymax)

def _categorical_order(raw_obs, col, present_values, fallback_df=None):
    present = set(map(str, present_values))
    s = raw_obs[col]
    if isinstance(s.dtype, CategoricalDtype):
        ordered = [str(x) for x in s.cat.categories if str(x) in present]
        if ordered:
            return ordered
    if fallback_df is not None and col in fallback_df:
        ordered = fallback_df[col].value_counts().index.astype(str).tolist()
        ordered = [x for x in ordered if x in present]
        if ordered:
            return ordered
    return sorted(present)

def _build_orders(obs, raw_obs, level_cols):
    orders = {}
    first = level_cols[0]
    orders[first] = _categorical_order(raw_obs, first, obs[first].unique(), obs)
    for i in range(1, len(level_cols)):
        parent = level_cols[i - 1]
        child = level_cols[i]
        global_child_order = _categorical_order(raw_obs, child, obs[child].unique(), obs)
        child_order = []
        for p in orders[parent]:
            child_set = set(obs.loc[obs[parent] == p, child])
            for c in global_child_order:
                if c in child_set and c not in child_order:
                    child_order.append(c)
        for c in global_child_order:
            if c not in child_order:
                child_order.append(c)
        orders[child] = child_order
    return orders

def _build_color_maps(
    obs,
    level_cols,
    orders,
    level2_palette=None,
):
    l1, l2, l3, l4 = level_cols
    color_maps = {l1: {}, l2: {}, l3: {}, l4: {}}
    celltype_level3_colors = {
        "Muscle": "#8c564b",
        "Neural": "#5e4a8a",
        "Schwann": "#b9a6cf",
        "Arterial endo": "#7f1d1d",
        "Venous endo": "#a33a3a",
        "Lymphatic endo": "#c75d5d",
        "Capillary endo": "#de8a8a",
        "Pericyte": "#525252",
        "VSMC": "#bdbdbd",
        "Ductal": "#1b7837",
        "Acinar": "#2f8f46",
        "Myoepithelial": "#4f9f5a",
        "Basal epi": "#79b96f",
        "Specialized epi": "#a0c96d",
        "Suprabasal epi": "#c5d982",
        "Junctional epi": "#e1e6a3",
        "Pulp stroma": "#7f7a34",
        "Stromal fib": "#c7bf63",
        "Macrophage": "#9c5a1a",
        "DC": "#c2742d",
        "Monocyte": "#dc944c",
        "Mast": "#e8b27a",
        "Granulocyte": "#f0cda5",
        "CD4 T": "#084081",
        "CD8 T": "#0868ac",
        "Follicular T": "#2b8cbe",
        "Innate-like T": "#74a9cf",
        "Treg": "#d0d1e6",
        "NK/ILC": "#c77dbb",
        "Memory B": "#1b6f73",
        "Naive B": "#4fa7aa",
        "GC B": "#9bd2d0",
        "Plasma": "#c7a6cf",
    }
    fallback = sns.color_palette("tab20c", max(len(orders[l3]), 1))
    for i, cat in enumerate(orders[l3]):
        color_maps[l3][cat] = celltype_level3_colors.get(cat, _to_hex(fallback[i % len(fallback)]))

    for parent in orders[l3]:
        children = [x for x in orders[l4] if x in set(obs.loc[obs[l3] == parent, l4])]
        for child in children:
            color_maps[l4][child] = color_maps[l3].get(parent, "#CCCCCC")

    for parent in orders[l2]:
        children = [x for x in orders[l3] if x in set(obs.loc[obs[l2] == parent, l3])]
        child_colors = [color_maps[l3][c] for c in children if c in color_maps[l3]]
        if level2_palette is not None and parent in level2_palette:
            color_maps[l2][parent] = level2_palette[parent]
        elif child_colors:
            color_maps[l2][parent] = _adjust_hls(_blend_colors(child_colors), light_shift=0.18, sat_mult=0.78)
        else:
            color_maps[l2][parent] = "#BBBBBB"

    for parent in orders[l1]:
        children = [x for x in orders[l2] if x in set(obs.loc[obs[l1] == parent, l2])]
        child_colors = [color_maps[l2][c] for c in children if c in color_maps[l2]]
        if child_colors:
            color_maps[l1][parent] = _adjust_hls(_blend_colors(child_colors), light_shift=0.45, sat_mult=0.55)
        else:
            color_maps[l1][parent] = "#CCCCCC"
    return color_maps

def _enrichment_tables(
    count_df,
    percent_df=None,
    min_cells=20,
    min_within_leaf_percent=10.0,
    min_obs_expected_ratio=2.0,
):
    """Mark the leaf x group cells whose observed count exceeds what the margins expect.

    The mark is an enrichment call: a cell is marked when it holds at
    least min_cells cells, accounts for at least min_within_leaf_percent of its leaf, and its
    observed/expected ratio reaches min_obs_expected_ratio.
    """
    total = float(count_df.to_numpy().sum())

    if total <= 0:
        expected = pd.DataFrame(0.0, index=count_df.index, columns=count_df.columns)
        return expected, expected.copy(), pd.DataFrame("", index=count_df.index, columns=count_df.columns)

    row_sums = count_df.sum(axis=1)
    col_sums = count_df.sum(axis=0)
    expected = pd.DataFrame(
        (row_sums.values[:, None] * col_sums.values[None, :]) / total,
        index=count_df.index,
        columns=count_df.columns,
    )
    obs_expected_ratio = count_df.div(expected.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)

    if percent_df is None:
        percent_df = pd.DataFrame(np.inf, index=count_df.index, columns=count_df.columns)
    enriched = (
        (count_df >= min_cells)
        & (percent_df >= min_within_leaf_percent)
        & (obs_expected_ratio >= min_obs_expected_ratio)
    )
    marks = pd.DataFrame("", index=count_df.index, columns=count_df.columns)
    marks[enriched] = "*"
    return expected, obs_expected_ratio, marks

def _entropy_summary_from_counts(count_df):
    """Row-wise Shannon entropy for each leaf across heatmap tissues."""
    n_tissues = count_df.shape[1]
    max_entropy = np.log(n_tissues) if n_tissues > 1 else np.nan
    rows = []
    for leaf, row in count_df.iterrows():
        counts = row.to_numpy(dtype=float)
        total = float(counts.sum())
        if total <= 0:
            rows.append(
                {
                    "celltype_level4": leaf,
                    "total_cells": 0,
                    "n_tissues_detected": 0,
                    "dominant_tissue": np.nan,
                    "dominant_tissue_percent": np.nan,
                    "shannon_entropy": np.nan,
                    "normalized_entropy": np.nan,
                    "specificity_score": np.nan,
                }
            )
            continue

        p = counts / total
        p_nonzero = p[p > 0]
        shannon_entropy = float(-np.sum(p_nonzero * np.log(p_nonzero)))
        if np.isfinite(max_entropy) and max_entropy > 0:
            normalized_entropy = float(shannon_entropy / max_entropy)
        else:
            normalized_entropy = 0.0
        dominant_idx = int(np.argmax(counts))
        rows.append(
            {
                "celltype_level4": leaf,
                "total_cells": int(total),
                "n_tissues_detected": int((counts > 0).sum()),
                "dominant_tissue": row.index[dominant_idx],
                "dominant_tissue_percent": float(p[dominant_idx] * 100),
                "shannon_entropy": shannon_entropy,
                "normalized_entropy": normalized_entropy,
                "specificity_score": float(1.0 - normalized_entropy),
            }
        )
    return pd.DataFrame(rows).set_index("celltype_level4")

def plot_hierarchy_bar_tissue_heatmap(
    adata,
    sample_col="sample_batch",
    tissue_col="tissue_plot",
    level_cols=("celltype_level1", "celltype_level2", "celltype_level3", "celltype_level4"),
    level_titles=("L1", "L2", "L3", "L4"),
    remove_labels=("Doub", "LowQ", "Unk", "Unknown"),
    heatmap_tissue_exclude=(),
    parent_col="celltype_level3",
    leaf_col="celltype_level4",
    composition_metric="within_parent_percent",
    min_parent_cells=20,
    save_pdf=None,
    save_png=None,
    save_tables_prefix=None,
    celltype_label_map=None,
    figure_width=None,
    figure_height=None,
    fig_height_min=9,
    fig_height_scale=0.155,
    alluvial_panel_width=3.45,
    label_panel_width=2.35,
    bar_panel_width=1.55,
    bar_heatmap_gap_width=0.16,
    entropy_panel_width=None,
    entropy_heatmap_gap_width=0.045,
    heatmap_panel_width=2.65,
    x_positions=(0.00, 0.18, 0.42, 0.78),
    bar_width=0.052,
    alluvial_xlim_left_pad=0.11,
    alluvial_xlim_right_pad=0.08,
    usable_height=0.997,
    gap_budget=0.018,
    level_shrink=(0.32, 0.50, 0.86, 1.00),
    left_label_fontsize=7.8,
    leaf_label_fontsize=7.0,
    column_title_fontsize=9.2,
    heatmap_tick_fontsize=6.8,
    axis_label_fontsize=8.5,
    axis_title_fontsize=9.2,
    panel_title_y=1.000,
    tick_fontsize=8,
    dpi=180,
    level1_label_threshold=0.012,
    level2_label_threshold=0.010,
    level3_label_min_gap=0.006,
    level3_label_x_offset=0.006,
    level3_label_side="right",
    level3_connector_lw=0.35,
    level3_connector_alpha=0.50,
    vertical_level_label_cols=(),
    bar_alpha=0.88,
    level2_palette=None,
    tissue_order=None,
    heatmap_metric="within_leaf_percent",
    bar_title="Composition",
    heatmap_title="Tissue",
    heatmap_cmap="Reds",
    heatmap_vmin=0,
    heatmap_vmax=None,
    show_entropy_column=True,
    entropy_title="Entropy",
    entropy_cmap="YlOrBr",
    tissue_label_map=None,
    show_heatmap_xticklabels=True,
    show_tissue_color_strip=False,
    show_tissue_color_legend=False,
    tissue_legend_title="Tissue",
    tissue_legend_ncol=4,
    tissue_legend_fontsize=None,
    tissue_legend_y=0.006,
    tissue_color_strip_height=0.010,
    tissue_color_strip_gap=0.006,
    show_heatmap_enrichment=True,
    enrichment_min_cells=20,
    enrichment_min_within_leaf_percent=10.0,
    enrichment_min_obs_expected_ratio=2.0,
    enrichment_star_fontsize=5.2,
    subplots_left=0.015,
    subplots_right=0.985,
    subplots_top=0.965,
    subplots_bottom=0.075,
    subplots_wspace=0.010,
    save_bbox_inches="tight",
):
    raw_obs = adata.obs.copy()
    required = list(level_cols) + [sample_col, tissue_col, parent_col, leaf_col]
    missing = [c for c in required if c not in raw_obs.columns]
    if missing:
        raise ValueError(f"Missing obs columns: {missing}")

    obs = raw_obs.dropna(subset=required).copy()
    for col in required:
        obs[col] = obs[col].astype(str)
    if remove_labels is not None:
        bad = set(map(str, remove_labels))
        mask = np.zeros(len(obs), dtype=bool)
        for col in level_cols:
            mask |= obs[col].isin(bad).to_numpy()
        obs = obs.loc[~mask].copy()

    amb = obs.groupby(leaf_col, observed=False)[parent_col].nunique()
    bad_leaf = amb[amb > 1]
    if len(bad_leaf) > 0:
        raise ValueError("Some leaf labels map to multiple parents:\n" + bad_leaf.to_string())

    l1, l2, l3, l4 = level_cols
    orders = _build_orders(obs, raw_obs, level_cols)
    color_maps = _build_color_maps(
        obs,
        level_cols,
        orders,
        level2_palette=level2_palette,
    )
    uniq = obs[[l1, l2, l3, l4]].drop_duplicates().copy()

    children_map = {}
    for parent, child in zip(level_cols[:-1], level_cols[1:]):
        mp = {}
        for p in orders[parent]:
            child_set = set(uniq.loc[uniq[parent] == p, child])
            mp[p] = [c for c in orders[child] if c in child_set]
        children_map[(parent, child)] = mp

    n_leaf = len(orders[l4])
    gap = gap_budget / max(n_leaf - 1, 1)
    leaf_h = min((usable_height - gap * (n_leaf - 1)) / n_leaf, 1.0 / n_leaf)
    margin = max((1 - (leaf_h * n_leaf + gap * (n_leaf - 1))) / 2, 0.001)

    subtree_pos = {col: {} for col in level_cols}
    display_pos = {col: {} for col in level_cols}
    y = margin
    for leaf in orders[l4]:
        subtree_pos[l4][leaf] = (y, y + leaf_h)
        display_pos[l4][leaf] = (y, y + leaf_h)
        y += leaf_h + gap

    shrink_map = {l1: level_shrink[0], l2: level_shrink[1], l3: level_shrink[2], l4: level_shrink[3]}
    min_height_map = {l1: leaf_h * 1.6, l2: leaf_h * 1.4, l3: leaf_h * 1.2, l4: leaf_h}
    for parent, child in [(l3, l4), (l2, l3), (l1, l2)]:
        for p in orders[parent]:
            ch = children_map[(parent, child)].get(p, [])
            if not ch:
                continue
            y0 = subtree_pos[child][ch[0]][0]
            y1 = subtree_pos[child][ch[-1]][1]
            subtree_pos[parent][p] = (y0, y1)
            center = (y0 + y1) / 2
            h = max((y1 - y0) * shrink_map[parent], min_height_map[parent])
            dy0 = max(0.0, center - h / 2)
            dy1 = min(1.0, center + h / 2)
            if dy1 - dy0 < h:
                if dy0 <= 0:
                    dy1 = min(1.0, dy0 + h)
                elif dy1 >= 1:
                    dy0 = max(0.0, dy1 - h)
            display_pos[parent][p] = (dy0, dy1)

    descendant_leaf_count = {l4: {leaf: 1 for leaf in orders[l4]}}
    for parent, child in [(l3, l4), (l2, l3), (l1, l2)]:
        descendant_leaf_count[parent] = {}
        for p in orders[parent]:
            ch = children_map[(parent, child)].get(p, [])
            descendant_leaf_count[parent][p] = sum(descendant_leaf_count[child][c] for c in ch)

    parent_leaf = obs[[parent_col, leaf_col]].drop_duplicates()
    leaf_counts = (
        obs.groupby([sample_col, parent_col, leaf_col], observed=False)
        .size()
        .rename("n")
        .reset_index()
    )
    if composition_metric != "within_parent_percent":
        raise ValueError("composition_metric must be within_parent_percent")
    parent_counts = (
        obs.groupby([sample_col, parent_col], observed=False)
        .size()
        .rename("denom")
        .reset_index()
    )
    parent_counts["passes_min_parent_cells"] = parent_counts["denom"] >= min_parent_cells
    prop_df = parent_counts.loc[parent_counts["passes_min_parent_cells"]].merge(
        parent_leaf, on=parent_col, how="left"
    )
    prop_df = prop_df.merge(
        leaf_counts,
        on=[sample_col, parent_col, leaf_col],
        how="left",
    )
    prop_df["n"] = prop_df["n"].fillna(0)
    prop_df["value"] = 100 * prop_df["n"] / prop_df["denom"]

    heatmap_obs = obs
    if heatmap_tissue_exclude is not None:
        exclude = set(map(str, heatmap_tissue_exclude))
        heatmap_obs = heatmap_obs.loc[~heatmap_obs[tissue_col].isin(exclude)].copy()
    heatmap_count_df = (
        heatmap_obs.groupby([leaf_col, tissue_col], observed=False)
        .size()
        .unstack(fill_value=0)
    )
    # Order tissues by anatomical group.
    tissue_group_map = {
        "Buccal Mucosa": "Oral Mucosa",
        "Gingival Mucosa": "Oral Mucosa",
        "Labial Mucosa": "Oral Mucosa",
        "Hard Palate": "Oral Mucosa",
        "Tongue": "Oral Tongue",
        "Papillae": "Oral Tongue",
        "Dental Pulp": "Tooth & Supporting Periodontium",
        "Apical Papilla": "Tooth & Supporting Periodontium",
        "Dental Follicle": "Tooth & Supporting Periodontium",
        "Periodontium": "Tooth & Supporting Periodontium",
        "Parotid Gland": "Salivary Glands",
        "Labial Minor Salivary Gland": "Salivary Glands",
        "Lingual Minor Salivary Gland": "Salivary Glands",
        "Submandibular Gland": "Salivary Glands",
        "Soft Palate": "Soft Palate",
        "Oropharynx": "Pharyngeal Mucosa",
        "Hypopharynx": "Pharyngeal Mucosa",
        "Tonsil": "Tonsils & Waldeyer's Ring",
    }
    tissue_group_order = [
        "Oral Mucosa",
        "Oral Tongue",
        "Tooth & Supporting Periodontium",
        "Salivary Glands",
        "Soft Palate",
        "Pharyngeal Mucosa",
        "Tonsils & Waldeyer's Ring",
        "Other",
    ]
    if tissue_order is None:
        tissue_totals = heatmap_count_df.sum(axis=0)
        tissue_order = sorted(
            tissue_totals.index.tolist(),
            key=lambda t: (
                tissue_group_order.index(tissue_group_map.get(str(t), "Other"))
                if tissue_group_map.get(str(t), "Other") in tissue_group_order
                else len(tissue_group_order),
                -float(tissue_totals.loc[t]),
                str(t),
            ),
        )
    else:
        tissue_order = [str(x) for x in tissue_order if str(x) not in set(map(str, heatmap_tissue_exclude or []))]
    heatmap_count_df = heatmap_count_df.reindex(index=orders[l4], columns=tissue_order, fill_value=0)
    if tissue_label_map is None:
        tissue_label_map = {
            "Buccal Mucosa": "Buccal",
            "Gingival Mucosa": "Gingiva",
            "Labial Mucosa": "Labial",
            "Dental Pulp": "Pulp",
            "Parotid Gland": "Parotid",
            "Labial Minor Salivary Gland": "Labial SG",
            "Lingual Minor Salivary Gland": "Lingual SG",
            "Submandibular Gland": "Submand.",
            "Apical Papilla": "Apical pap.",
            "Dental Follicle": "Follicle",
            "Hard Palate": "Hard pal.",
            "Soft Palate": "Soft pal.",
            "Hypopharynx": "Hypophar.",
            "Periodontium": "Period.",
            "Oropharynx": "Orophar.",
        }
    tissue_ticklabels = [tissue_label_map.get(t, t) for t in tissue_order]
    tissue_group_color_map = {
        "Oral Mucosa": "#4E79A7",
        "Oral Tongue": "#59A14F",
        "Tooth & Supporting Periodontium": "#E15759",
        "Salivary Glands": "#F28E2B",
        "Soft Palate": "#B07AA1",
        "Pharyngeal Mucosa": "#76B7B2",
        "Tonsils & Waldeyer's Ring": "#9C755F",
        "Other": "#BAB0AC",
    }
    tissue_color_map = {
        tissue: tissue_group_color_map.get(tissue_group_map.get(str(tissue), "Other"), "#BAB0AC")
        for tissue in tissue_order
    }
    tissue_group_rows = [
        {
            "tissue": tissue,
            "tissue_display_label": tissue_label_map.get(tissue, tissue),
            "tissue_group": tissue_group_map.get(str(tissue), "Other"),
            "group_color": tissue_color_map[tissue],
            "plot_order": i + 1,
        }
        for i, tissue in enumerate(tissue_order)
    ]
    if celltype_label_map is None:
        celltype_label_map = {
            "Neural": "Neural cr.",
            "Arterial endo": "Art. endo",
            "Venous endo": "Ven. endo",
            "Lymphatic endo": "Lymph. endo",
            "Capillary endo": "Cap. endo",
            "Pulp stroma": "Pulp str.",
            "Stromal fib": "Str. fib",
            "Macrophage": "Macro",
            "Granulocyte": "Gran",
            "Follicular T": "Tfh",
            "Innate-like T": "Inn-like T",
            "Myoepithelial": "Myoepi",
            "Specialized epi": "Spec. epi",
            "Suprabasal epi": "Supra epi",
            "Junctional epi": "Junc. epi",
        }
    celltype_label_rows = []
    for level_name, level_col in zip(level_titles, level_cols):
        for label in orders[level_col]:
            display = _display_label(label, celltype_label_map, max_len=16 if level_col == l4 else 12)
            if display != str(label):
                celltype_label_rows.append(
                    {"level": level_name, "column": level_col, "original_label": label, "display_label": display}
                )
    for tissue, display in zip(tissue_order, tissue_ticklabels):
        if display != str(tissue):
            celltype_label_rows.append(
                {"level": "tissue", "column": tissue_col, "original_label": tissue, "display_label": display}
            )

    if heatmap_metric == "within_leaf_percent":
        heatmap_df = heatmap_count_df.div(heatmap_count_df.sum(axis=1).replace(0, np.nan), axis=0) * 100
        heatmap_df = heatmap_df.fillna(0)
        cbar_label = f"% within {leaf_col.replace('celltype_', '')}"
    elif heatmap_metric == "within_tissue_percent":
        heatmap_df = heatmap_count_df.div(heatmap_count_df.sum(axis=0).replace(0, np.nan), axis=1) * 100
        heatmap_df = heatmap_df.fillna(0)
        cbar_label = f"% within {tissue_col}"
    elif heatmap_metric == "log1p_count":
        heatmap_df = np.log1p(heatmap_count_df)
        cbar_label = "log1p(cell count)"
    else:
        raise ValueError("heatmap_metric must be within_leaf_percent, within_tissue_percent, or log1p_count")

    entropy_df = _entropy_summary_from_counts(heatmap_count_df)

    expected_df = obs_expected_ratio_df = marks_df = None
    if show_heatmap_enrichment:
        (
            expected_df,
            obs_expected_ratio_df,
            marks_df,
        ) = _enrichment_tables(
            heatmap_count_df,
            percent_df=heatmap_df if heatmap_metric == "within_leaf_percent" else None,
            min_cells=enrichment_min_cells,
            min_within_leaf_percent=enrichment_min_within_leaf_percent,
            min_obs_expected_ratio=enrichment_min_obs_expected_ratio,
        )

    vals = heatmap_df.to_numpy().ravel()
    vals = vals[np.isfinite(vals)]
    if heatmap_vmax is None:
        heatmap_vmax = np.nanpercentile(vals, 98) if len(vals) else 1
        if heatmap_vmax <= 0:
            heatmap_vmax = np.nanmax(vals) if len(vals) else 1
        if heatmap_vmax == 0:
            heatmap_vmax = 1
    norm = mcolors.Normalize(vmin=heatmap_vmin, vmax=heatmap_vmax)
    cmap = plt.get_cmap(heatmap_cmap)

    leaf_centers = {leaf: (display_pos[l4][leaf][0] + display_pos[l4][leaf][1]) / 2 for leaf in orders[l4]}
    y_positions = np.array([leaf_centers[leaf] for leaf in orders[l4]])
    bar_counts = obs.groupby(leaf_col, observed=False).size().reindex(orders[l4], fill_value=0)
    bar_values = np.log10(bar_counts.to_numpy(dtype=float) + 1.0)
    xmax = max(1.0, float(np.nanmax(bar_values)) * 1.08 if len(bar_values) else 1.0)

    summary_rows = []
    for leaf, count, log_count in zip(orders[l4], bar_counts.to_numpy(dtype=int), bar_values):
        summary_rows.append(
            {
                leaf_col: leaf,
                "total_cells": int(count),
                "log10_cell_count_plus1": float(log_count),
            }
        )
    prop_summary_df = pd.DataFrame(summary_rows)

    if save_tables_prefix is not None:
        prefix = Path(save_tables_prefix)
        prop_df.to_csv(prefix.with_name(prefix.name + "_prop_df.tsv"), sep="\t", index=False)
        prop_summary_df.to_csv(prefix.with_name(prefix.name + "_prop_summary.tsv"), sep="\t", index=False)
        heatmap_df.to_csv(prefix.with_name(prefix.name + "_heatmap_df.tsv"), sep="\t")
        heatmap_count_df.to_csv(prefix.with_name(prefix.name + "_heatmap_counts.tsv"), sep="\t")
        entropy_df.to_csv(prefix.with_name(prefix.name + "_heatmap_entropy.tsv"), sep="\t")
        pd.DataFrame(celltype_label_rows).to_csv(
            prefix.with_name(prefix.name + "_label_abbreviations.tsv"), sep="\t", index=False
        )
        pd.DataFrame(tissue_group_rows).to_csv(
            prefix.with_name(prefix.name + "_tissue_group_colorbar.tsv"), sep="\t", index=False
        )
        if show_heatmap_enrichment:
            expected_df.to_csv(prefix.with_name(prefix.name + "_heatmap_expected_counts.tsv"), sep="\t")
            obs_expected_ratio_df.to_csv(prefix.with_name(prefix.name + "_heatmap_obs_expected_ratio.tsv"), sep="\t")
            marks_df.to_csv(prefix.with_name(prefix.name + "_heatmap_enrichment_marks.tsv"), sep="\t")
            pd.DataFrame(
                [
                    {
                        "generated_at": datetime.now().isoformat(timespec="seconds"),
                        "mark_rule": "* marks compositional enrichment: "
                                     "observed/expected ratio, minimum cell count and minimum "
                                     "within-leaf percentage must all be met",
                        "min_observed_cells": enrichment_min_cells,
                        "min_within_leaf_percent": enrichment_min_within_leaf_percent,
                        "min_observed_expected_ratio": enrichment_min_obs_expected_ratio,
                        "heatmap_metric": heatmap_metric,
                        "heatmap_tissue_exclude": ",".join(map(str, heatmap_tissue_exclude or [])),
                        "n_enriched_cells": int((marks_df == "*").sum().sum()),
                    }
                ]
            ).to_csv(prefix.with_name(prefix.name + "_heatmap_enrichment_manifest.tsv"), sep="\t", index=False)

    n_tissue = len(tissue_order)
    if entropy_panel_width is None:
        effective_entropy_panel_width = heatmap_panel_width / max(n_tissue, 1)
    else:
        effective_entropy_panel_width = entropy_panel_width

    fig_h = figure_height if figure_height is not None else max(fig_height_min, n_leaf * fig_height_scale)
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": axis_label_fontsize,
            "axes.titlesize": axis_title_fontsize,
            "xtick.labelsize": tick_fontsize,
            "ytick.labelsize": tick_fontsize,
        }
    )
    fig_w = (
        figure_width
        if figure_width is not None
        else alluvial_panel_width
        + label_panel_width
        + bar_panel_width
        + bar_heatmap_gap_width
        + (effective_entropy_panel_width + entropy_heatmap_gap_width if show_entropy_column else 0)
        + heatmap_panel_width
    )
    fig = plt.figure(
        figsize=(fig_w, fig_h),
        dpi=dpi,
        constrained_layout=False,
    )
    if show_entropy_column:
        width_ratios = [
            alluvial_panel_width,
            label_panel_width,
            bar_panel_width,
            bar_heatmap_gap_width,
            effective_entropy_panel_width,
            entropy_heatmap_gap_width,
            heatmap_panel_width,
        ]
    else:
        width_ratios = [
            alluvial_panel_width,
            label_panel_width,
            bar_panel_width,
            bar_heatmap_gap_width,
            heatmap_panel_width,
        ]
    gs = fig.add_gridspec(1, len(width_ratios), width_ratios=width_ratios, wspace=0.006)
    ax_alluvial = fig.add_subplot(gs[0, 0])
    ax_label = fig.add_subplot(gs[0, 1], sharey=ax_alluvial)
    ax_bar = fig.add_subplot(gs[0, 2], sharey=ax_alluvial)
    if show_entropy_column:
        ax_entropy = fig.add_subplot(gs[0, 4], sharey=ax_alluvial)
        ax_heatmap = fig.add_subplot(gs[0, 6], sharey=ax_alluvial)
        ax_entropy.set_zorder(5)
        ax_entropy.patch.set_alpha(0)
        ax_heatmap.set_zorder(4)
    else:
        ax_entropy = None
        ax_heatmap = fig.add_subplot(gs[0, 4], sharey=ax_alluvial)
    xbars = np.array(x_positions, dtype=float)

    for i, (parent, child) in enumerate(zip(level_cols[:-1], level_cols[1:])):
        for p in orders[parent]:
            ch = children_map[(parent, child)].get(p, [])
            if not ch:
                continue
            py0, py1 = display_pos[parent][p]
            parent_h = py1 - py0
            total_w = sum(descendant_leaf_count[child][c] for c in ch)
            cursor = py0
            for c in ch:
                frac = descendant_leaf_count[child][c] / total_w if total_w > 0 else 0
                sy0, sy1 = cursor, cursor + parent_h * frac
                cursor = sy1
                ty0, ty1 = display_pos[child][c]
                _draw_flow(
                    ax_alluvial,
                    xbars[i] + bar_width / 2,
                    xbars[i + 1] - bar_width / 2,
                    sy0,
                    sy1,
                    ty0,
                    ty1,
                    color=color_maps[child].get(c, color_maps[parent].get(p, "#999999")),
                    alpha=0.74,
                )

    label_threshold = {l1: level1_label_threshold, l2: level2_label_threshold, l3: 999.0, l4: 999.0}
    for i, col in enumerate(level_cols):
        for cat in orders[col]:
            if cat not in display_pos[col]:
                continue
            y0, y1 = display_pos[col][cat]
            h = y1 - y0
            ax_alluvial.add_patch(
                Rectangle(
                    (xbars[i] - bar_width / 2, y0),
                    bar_width,
                    h,
                    facecolor=color_maps[col].get(cat, "#CCCCCC"),
                    edgecolor="white",
                    linewidth=0.7,
                )
            )
            if col != l3 and h > label_threshold[col]:
                use_vertical = col in set(vertical_level_label_cols)
                ax_alluvial.text(
                    xbars[i] if use_vertical else xbars[i] + bar_width / 2 + 0.010,
                    y0 + h / 2,
                    _display_label(cat, celltype_label_map, max_len=12),
                    va="center",
                    ha="center" if use_vertical else "left",
                    fontsize=left_label_fontsize,
                    fontweight="medium",
                    color="#2B2B2B",
                    rotation=90 if use_vertical else 0,
                    rotation_mode="anchor" if use_vertical else None,
                    clip_on=False,
                )

    l3_centers, l3_names, l3_colors = [], [], []
    for cat in orders[l3]:
        if cat in display_pos[l3]:
            y0, y1 = display_pos[l3][cat]
            l3_centers.append((y0 + y1) / 2)
            l3_names.append(cat)
            l3_colors.append(color_maps[l3].get(cat, "#333333"))
    y_repel = _repel_positions(l3_centers, ymin=0.01, ymax=0.99, min_gap=level3_label_min_gap)
    if level3_label_side == "left":
        x_text = xbars[2] - bar_width / 2 - level3_label_x_offset
        x_anchor = xbars[2] - bar_width / 2
        l3_label_ha = "right"
        connector_start = x_anchor - 0.002
        connector_end = x_text + 0.003
    else:
        x_text = xbars[2] + bar_width / 2 + level3_label_x_offset
        x_anchor = xbars[2] + bar_width / 2
        l3_label_ha = "left"
        connector_start = x_anchor + 0.002
        connector_end = x_text - 0.003
    for cat, y_raw, y_txt, colr in zip(l3_names, l3_centers, y_repel, l3_colors):
        if abs(y_txt - y_raw) > 0.0008:
            ax_alluvial.plot(
                [connector_start, connector_end],
                [y_raw, y_txt],
                color=colr,
                linewidth=level3_connector_lw,
                alpha=level3_connector_alpha,
                solid_capstyle="round",
                zorder=5,
                clip_on=False,
            )
        ax_alluvial.text(
            x_text,
            y_txt,
            _display_label(cat, celltype_label_map, max_len=12),
            va="center",
            ha=l3_label_ha,
            fontsize=left_label_fontsize,
            fontweight="medium",
            color="#2B2B2B",
            clip_on=False,
            zorder=6,
        )

    ax_alluvial.set_xlim(xbars[0] - alluvial_xlim_left_pad, xbars[-1] + alluvial_xlim_right_pad)
    ax_alluvial.set_ylim(0, 1)
    ax_alluvial.invert_yaxis()
    for i, title in enumerate(level_titles):
        ax_alluvial.text(
            xbars[i],
            panel_title_y,
            title,
            transform=ax_alluvial.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=column_title_fontsize,
            fontweight="semibold",
            color="#222222",
            clip_on=False,
        )
    ax_alluvial.axis("off")

    ax_label.set_xlim(0, 1)
    ax_label.set_ylim(0, 1)
    ax_label.invert_yaxis()
    ax_label.axis("off")
    for leaf, y in zip(orders[l4], y_positions):
        ax_label.text(
            0.01,
            y,
            _display_label(leaf, celltype_label_map, max_len=16),
            va="center",
            ha="left",
            fontsize=leaf_label_fontsize,
            color=_darken_label_color(color_maps[l4].get(leaf, "#333333")),
        )

    for leaf, y0, y1, value in zip(orders[l4], [display_pos[l4][x][0] for x in orders[l4]], [display_pos[l4][x][1] for x in orders[l4]], bar_values):
        color = color_maps[l4].get(leaf, "#999999")
        ax_bar.add_patch(
            Rectangle(
                (0, y0 + (y1 - y0) * 0.16),
                value,
                (y1 - y0) * 0.68,
                facecolor=color,
                edgecolor="none",
                alpha=bar_alpha,
            )
        )

    ax_bar.set_yticks([])
    ax_bar.set_xlabel("log10(cell count + 1)", fontsize=axis_label_fontsize, labelpad=0)
    ax_bar.tick_params(axis="x", pad=0)
    ax_bar.text(
        0.5,
        panel_title_y,
        bar_title,
        transform=ax_bar.transAxes,
        ha="center",
        va="bottom",
        fontsize=axis_title_fontsize,
        fontweight="semibold",
        color="#111111",
        zorder=20,
        clip_on=False,
    )
    ax_bar.set_xlim(0, xmax)
    ax_bar.set_ylim(0, 1)
    ax_bar.invert_yaxis()
    ax_bar.grid(axis="x", color="#E3E3E3", linewidth=0.45)
    ax_bar.set_axisbelow(True)
    for spine in ["top", "right", "left"]:
        ax_bar.spines[spine].set_visible(False)

    if show_entropy_column and ax_entropy is not None:
        entropy_norm = mcolors.Normalize(vmin=0, vmax=1)
        entropy_cmap_obj = _get_cmap(entropy_cmap, name="entropy_cmap")
        for leaf in orders[l4]:
            y0, y1 = display_pos[l4][leaf]
            val = entropy_df.loc[leaf, "normalized_entropy"] if leaf in entropy_df.index else np.nan
            facecolor = "#F2F2F2" if not np.isfinite(val) else entropy_cmap_obj(entropy_norm(val))
            ax_entropy.add_patch(
                Rectangle(
                    (0, y0),
                    1.0,
                    y1 - y0,
                    facecolor=facecolor,
                    edgecolor="none",
                    linewidth=0,
                )
            )
        ax_entropy.set_xlim(0, 1)
        ax_entropy.set_ylim(0, 1)
        ax_entropy.invert_yaxis()
        ax_entropy.set_yticks([])
        ax_entropy.set_xticks([0.5])
        ax_entropy.set_xticklabels(["H"], fontsize=heatmap_tick_fontsize)
        ax_entropy.tick_params(axis="x", pad=0)
        ax_entropy.text(
            0.5,
            panel_title_y,
            entropy_title,
            transform=ax_entropy.transAxes,
            ha="center",
            va="bottom",
            fontsize=axis_title_fontsize,
            fontweight="semibold",
            color="#111111",
            clip_on=False,
        )
        for spine in ["top", "right", "left"]:
            ax_entropy.spines[spine].set_visible(False)

    for j, tissue in enumerate(tissue_order):
        for leaf in orders[l4]:
            y0, y1 = display_pos[l4][leaf]
            val = heatmap_df.loc[leaf, tissue] if leaf in heatmap_df.index and tissue in heatmap_df.columns else 0
            ax_heatmap.add_patch(
                Rectangle(
                    (j, y0),
                    1.0,
                    y1 - y0,
                    facecolor=cmap(norm(val)),
                    edgecolor="none",
                    linewidth=0,
                )
            )
            if show_heatmap_enrichment and marks_df is not None:
                star = marks_df.loc[leaf, tissue] if leaf in marks_df.index and tissue in marks_df.columns else ""
                if star:
                    ax_heatmap.text(
                        j + 0.5,
                        (y0 + y1) / 2,
                        star,
                        ha="center",
                        va="center",
                        color="#111111",
                        fontsize=enrichment_star_fontsize,
                        fontweight="bold",
                        zorder=8,
                    )
    ax_heatmap.set_xlim(0, n_tissue)
    ax_heatmap.set_ylim(0, 1)
    ax_heatmap.invert_yaxis()
    ax_heatmap.set_yticks([])
    if show_heatmap_xticklabels:
        ax_heatmap.set_xticks(np.arange(n_tissue) + 0.5)
        ax_heatmap.set_xticklabels(tissue_ticklabels, rotation=90, ha="center", va="top", fontsize=heatmap_tick_fontsize)
        ax_heatmap.tick_params(axis="x", pad=0)
    else:
        ax_heatmap.set_xticks([])
        ax_heatmap.tick_params(axis="x", length=0, pad=0)
    if show_tissue_color_strip:
        strip_y = -tissue_color_strip_gap - tissue_color_strip_height
        for j, tissue in enumerate(tissue_order):
            ax_heatmap.add_patch(
                Rectangle(
                    (j, strip_y),
                    1.0,
                    tissue_color_strip_height,
                    transform=ax_heatmap.get_xaxis_transform(),
                    facecolor=tissue_color_map[tissue],
                    edgecolor="#FFFFFF",
                    linewidth=0.25,
                    clip_on=False,
                    zorder=12,
                )
            )
    ax_heatmap.text(
        0.5,
        panel_title_y,
        heatmap_title,
        transform=ax_heatmap.transAxes,
        ha="center",
        va="bottom",
        fontsize=axis_title_fontsize,
        fontweight="semibold",
        color="#111111",
        clip_on=False,
    )
    for spine in ["top", "right", "left"]:
        ax_heatmap.spines[spine].set_visible(False)
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax_heatmap, fraction=0.04, pad=0.02)
    cbar.set_label(cbar_label, fontsize=axis_label_fontsize)
    cbar.ax.tick_params(labelsize=tick_fontsize)

    if show_tissue_color_legend:
        legend_fontsize = heatmap_tick_fontsize if tissue_legend_fontsize is None else tissue_legend_fontsize
        handles = [
            Rectangle((0, 0), 1, 1, facecolor=tissue_color_map[t], edgecolor="#555555", linewidth=0.35)
            for t in tissue_order
        ]
        legend = fig.legend(
            handles,
            tissue_ticklabels,
            title=tissue_legend_title,
            loc="lower center",
            bbox_to_anchor=(0.5, tissue_legend_y),
            ncol=tissue_legend_ncol,
            frameon=False,
            fontsize=legend_fontsize,
            title_fontsize=axis_title_fontsize,
            handlelength=0.95,
            handleheight=0.75,
            handletextpad=0.35,
            columnspacing=0.8,
            borderaxespad=0.0,
        )
        legend.set_zorder(30)

    fig.subplots_adjust(
        left=subplots_left,
        right=subplots_right,
        top=subplots_top,
        bottom=subplots_bottom,
        wspace=subplots_wspace,
    )
    if save_pdf is not None:
        fig.savefig(save_pdf, dpi=300, bbox_inches=save_bbox_inches)
    if save_png is not None:
        fig.savefig(save_png, dpi=220, bbox_inches=save_bbox_inches)
    return fig, prop_df, heatmap_df, color_maps, prop_summary_df

def main():
    h5ad_path = Path(f"{HOCA_DATA}/h5ad/healthy_subset/healthy_HOCA.h5ad")
    outdir = Path(f"{HOCA_DATA}/Fig2/Fig2_plots")
    outdir.mkdir(parents=True, exist_ok=True)
    prefix = outdir / "Fig2_celltype_level_hierarchy_bar_tissue_heatmap"
    adata = ad.read_h5ad(h5ad_path, backed="r")
    tissue_col = "tissue_plot" if "tissue_plot" in adata.obs.columns else "tissue"
    try:
        fig, prop_df, heatmap_df, color_maps, prop_summary_df = plot_hierarchy_bar_tissue_heatmap(
            adata,
            sample_col="sample_batch",
            tissue_col=tissue_col,
            level_cols=("celltype_level1", "celltype_level2", "celltype_level3", "celltype_level4"),
            level_titles=("L1", "L2", "L3", "L4"),
            parent_col="celltype_level3",
            leaf_col="celltype_level4",
            composition_metric="within_parent_percent",
            min_parent_cells=20,
            heatmap_metric="within_leaf_percent",
            heatmap_tissue_exclude=(),
            show_heatmap_enrichment=True,
            enrichment_min_cells=20,
            enrichment_min_within_leaf_percent=10.0,
            enrichment_min_obs_expected_ratio=2.0,
            show_heatmap_xticklabels=True,
            show_tissue_color_strip=False,
            tissue_color_strip_height=0.018,
            tissue_color_strip_gap=0.004,
            figure_width=3.30,
            figure_height=11.69,
            fig_height_min=11.69,
            fig_height_scale=0.075,
            alluvial_panel_width=1.15,
            label_panel_width=1.05,
            bar_panel_width=0.48,
            bar_heatmap_gap_width=0.035,
            entropy_heatmap_gap_width=0.015,
            heatmap_panel_width=0.58,
            x_positions=(0.00, 0.18, 0.42, 0.78),
            bar_width=0.040,
            alluvial_xlim_left_pad=0.070,
            alluvial_xlim_right_pad=0.055,
            left_label_fontsize=5,
            leaf_label_fontsize=5,
            column_title_fontsize=5,
            heatmap_tick_fontsize=5,
            axis_label_fontsize=5,
            axis_title_fontsize=5,
            tick_fontsize=5,
            enrichment_star_fontsize=4.2,
            level3_label_min_gap=0.0068,
            level3_label_x_offset=0.004,
            subplots_left=0.008,
            subplots_right=0.992,
            subplots_top=0.988,
            subplots_bottom=0.045,
            save_pdf=prefix.with_suffix(".pdf"),
            save_png=prefix.with_suffix(".png"),
            save_tables_prefix=prefix,
        )
    finally:
        adata.file.close()
    plt.close(fig)
    print(f"wrote {prefix.with_suffix('.pdf')}")
    print(f"wrote {prefix.with_suffix('.png')}")
    print(f"prop_df rows: {len(prop_df)}")
    print(f"heatmap_df shape: {heatmap_df.shape}")
    print(f"summary rows: {len(prop_summary_df)}")

if __name__ == "__main__":
    main()
