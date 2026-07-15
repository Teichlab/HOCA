#!/usr/bin/env python3

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
import pandas as pd
import seaborn as sns

BASE = Path(f"{HOCA_DATA}/scDRS/analyses/dental_periodontal_focus")
MATRIX = BASE / "tables/healthy_ref_display_subset/healthy_ref.C3_assoc_mcz_matrix.focus.tsv"
OUT = BASE / "figures/healthy_ref_display_subset/c3_heatmap_ordered_modules"

GRID_DARK = "#111111"
POSITIVE_PLATEAU_Z = 4.0

TRAIT_MODULES = {
    "Mucosal inflammation": [
        "Lichen planus",
        "Mouth ulcers",
    ],
    "Autoimmune/blistering": [
        "Sjogren/sicca",
        "Pemphigoid",
    ],
    "Periodontal/microbiome": [
        "Periodontal disease (EAS)",
        "Oral microbiome composition",
    ],
    "Dental/salivary": [
        "DFSS (GLIDE EUR)",
        "Toothache (UKB)",
    ],
}

CELL_MODULES = {
    "Myeloid": [
        "DC",
        "Macrophage",
        "Monocyte",
        "Granulocyte",
        "Mast",
    ],
    "B": [
        "GC B",
        "Memory B",
        "Naive B",
        "Plasma",
    ],
    "T / ILC": [
        "NK/ILC",
        "CD4 T",
        "CD8 T",
        "Treg",
        "Follicular T",
        "Innate-like T",
    ],
    "Epithelial": [
        "Basal epi",
        "Suprabasal epi",
        "Junctional epi",
        "Ductal",
        "Acinar",
        "Myoepithelial",
    ],
    "Pulp": [
        "Schwann",
        "Pulp stroma",
    ],
    "Stromal": [
        "Venous endo",
        "Capillary endo",
        "Arterial endo",
        "Lymphatic endo",
        "Pericyte",
        "VSMC",
        "Stromal fib",
    ],
}

CELL_MODULE_COLORS = {
    "Myeloid": "#393b79",
    "B": "#637939",
    "T / ILC": "#8c6d31",
    "Epithelial": "#843c39",
    "Pulp": "#7b4173",
    "Stromal": "#3182bd",
    "Other": "#bdbdbd",
}

PRETTY_TRAIT_LABELS = {
    "Lichen planus": "Lichen planus",
    "Mouth ulcers": "Mouth ulcers",
    "Sjogren/sicca": "Sjogren's disease",
    "Pemphigoid": "Pemphigoid",
    "Periodontal disease (EAS)": "Periodontitis",
    "Oral microbiome composition": "Saliva microbiome",
    "DFSS (GLIDE EUR)": "Caries",
    "Toothache (UKB)": "Toothache",
}

def flatten_modules(modules: dict[str, list[str]]) -> tuple[list[str], list[int]]:
    names: list[str] = []
    dividers: list[int] = []
    for values in modules.values():
        names.extend(values)
        dividers.append(len(names))
    return names, dividers[:-1]

def positive_plateau_teal_rust_cmap(norm: TwoSlopeNorm) -> LinearSegmentedColormap:
    threshold_pos = float(norm(POSITIVE_PLATEAU_Z))
    threshold_pos = max(0.5001, min(0.999, threshold_pos))
    return LinearSegmentedColormap.from_list(
        "teal_rust_plateau",
        [
            (0.0, "#2f6f73"),
            (0.5, "#f7f3ea"),
            (threshold_pos, "#b9472f"),
            (1.0, "#b9472f"),
        ],
    )

def cell_to_module() -> dict[str, str]:
    out = {}
    for module, values in CELL_MODULES.items():
        for value in values:
            out[value] = module
    return out



def plot_ordered_heatmap_with_colored_row_labels(
    ordered: pd.DataFrame,
    norm: TwoSlopeNorm,
    cmap: LinearSegmentedColormap,
    trait_dividers: list[int],
    cell_dividers: list[int],
    stem: str,
) -> None:
    plot_mat = ordered.rename(columns=PRETTY_TRAIT_LABELS)
    module_map = cell_to_module()

    sns.set_theme(style="white", font="DejaVu Sans", font_scale=0.82)
    fig = plt.figure(figsize=(4.50, 11.2), dpi=260)
    outer = GridSpec(1, 2, width_ratios=[3.65, 1.00], wspace=0.12, figure=fig)
    ax = fig.add_subplot(outer[0, 0])
    right = outer[0, 1].subgridspec(3, 1, height_ratios=[0.22, 0.38, 0.40], hspace=0.14)
    cbar_slot = right[1, 0].subgridspec(1, 3, width_ratios=[0.24, 0.08, 0.68], wspace=0.0)
    cax = fig.add_subplot(cbar_slot[0, 0])
    legend_ax = fig.add_subplot(right[2, 0])
    legend_ax.axis("off")
    sns.heatmap(
        plot_mat,
        cmap=cmap,
        norm=norm,
        linewidths=0.46,
        linecolor=GRID_DARK,
        cbar_ax=cax,
        cbar_kws={"label": "scDRS association z"},
        ax=ax,
    )

    for x in trait_dividers:
        ax.axvline(x, color=GRID_DARK, linewidth=1.45)
    for y in cell_dividers:
        ax.axhline(y, color=GRID_DARK, linewidth=1.45)

    ax.set_xlabel("Trait", fontsize=11)
    ax.set_ylabel("Cell type level 3", fontsize=11)
    ax.set_title("Cell type level 3 trait association z", fontsize=11, pad=8)
    ax.tick_params(axis="x", rotation=45, labelsize=9.5)
    ax.tick_params(axis="y", labelsize=9.5)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    for label in ax.get_yticklabels():
        cell = label.get_text()
        module = module_map.get(cell, "Other")
        label.set_color(CELL_MODULE_COLORS[module])
        label.set_fontweight("bold")

    handles = [
        Patch(facecolor=color, edgecolor="none", label=module)
        for module, color in CELL_MODULE_COLORS.items()
        if module != "Other"
    ]
    legend_ax.legend(
        handles=handles,
        title="Lineage",
        loc="upper left",
        bbox_to_anchor=(0.0, 1.0),
        frameon=False,
        fontsize=9.5,
        title_fontsize=9.5,
        borderaxespad=0,
    )
    cbar = ax.collections[0].colorbar
    if cbar is not None:
        cbar.ax.tick_params(labelsize=9.5)
        cbar.ax.yaxis.label.set_size(10)
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")
    cax.set_facecolor("none")
    legend_ax.set_facecolor("none")
    fig.savefig(OUT / f"healthy_ref.C3_trait_assoc_mcz_heatmap.{stem}.png", bbox_inches="tight", transparent=True)
    fig.savefig(OUT / f"healthy_ref.C3_trait_assoc_mcz_heatmap.{stem}.pdf", bbox_inches="tight", transparent=True)
    plt.close(fig)



def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    mat = pd.read_csv(MATRIX, sep="\t", index_col=0)

    trait_order, trait_dividers = flatten_modules(TRAIT_MODULES)
    cell_order, cell_dividers = flatten_modules(CELL_MODULES)

    missing_traits = [x for x in trait_order if x not in mat.columns]
    missing_cells = [x for x in cell_order if x not in mat.index]
    if missing_traits or missing_cells:
        raise ValueError(f"Missing traits={missing_traits}; missing celltype_level3 cell types={missing_cells}")

    # Append any rows/columns not covered by the module definitions.
    extra_traits = [x for x in mat.columns if x not in trait_order]
    extra_cells = [x for x in mat.index if x not in cell_order]
    ordered = mat.loc[cell_order + extra_cells, trait_order + extra_traits]

    order_table = []
    for module, values in CELL_MODULES.items():
        order_table.extend({"axis": "celltype_level3 cell type", "module": module, "label": x} for x in values)
    for module, values in TRAIT_MODULES.items():
        order_table.extend({"axis": "Trait", "module": module, "label": x} for x in values)
    pd.DataFrame(order_table).to_csv(
        OUT / "healthy_ref.C3_trait_assoc_mcz_heatmap.ordered_modules_order.tsv",
        sep="\t",
        index=False,
    )

    norm = TwoSlopeNorm(vmin=float(mat.min().min()), vcenter=0.0, vmax=float(mat.max().max()))
    cmap = positive_plateau_teal_rust_cmap(norm)

    base_stem = "ordered_modules"
    plot_ordered_heatmap_with_colored_row_labels(
        ordered,
        norm=norm,
        cmap=cmap,
        trait_dividers=trait_dividers,
        cell_dividers=cell_dividers,
        stem=base_stem,
    )
    print(f"Wrote ordered heatmap to {OUT}")

if __name__ == "__main__":
    main()
