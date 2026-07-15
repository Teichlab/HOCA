import colorsys
import h5py
import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
from pathlib import Path
_SHARED = next(p / "_shared" for p in Path(__file__).resolve().parents if (p / "_shared").is_dir())
sys.path.insert(0, str(_SHARED))
from plot_joint_full_umaps import (
    DISEASE_COL,
    DISEASE_COLORS,
    DISEASE_LABEL_MAP,
    DISEASE_PLOT_ORDER,
    H5AD_PATH,
    OUTDIR,
    _add_disease_plot_column,
    _clean_level4_names,
)

LEVEL2_COL = "celltype_level2"
LEVEL_COLS_FOR_FILTER = ["celltype_level1", "celltype_level2", "celltype_level3", "celltype_level4"]

LEVEL2_ORDER = [
    "Muscle",
    "Neural",
    "Endothelium",
    "Mural",
    "Epithelial",
    "Fibro-stroma",
    "Myeloid",
    "T",
    "NK/ILC",
    "B",
    "Plasma",
]

LEVEL2_COLORS = {
    "Muscle": "#8c564b",
    "Neural": "#8d7db5",
    "Endothelium": "#c75d5d",
    "Mural": "#737373",
    "Epithelial": "#2f8f46",
    "Fibro-stroma": "#b8b64e",
    "Myeloid": "#c9823d",
    "T": "#2b7fb8",
    "NK/ILC": "#c77dbb",
    "B": "#4fa7aa",
    "Plasma": "#c7a6cf",
}

MATCHED_NORMAL_GROUPS = [
    {
        "control_id": "N-Gingiva",
        "control_label": "N-Gingiva",
        "diseases": ["Gingivitis", "Periodontitis", "Apical Periodontitis"],
        "normal_tissues": ["Gingival Mucosa"],
        "group_color": "#C05A4A",
    },
    {
        "control_id": "N-Oral mucosa",
        "control_label": "N-Oral muc.",
        "diseases": ["OLP", "OSF", "Pemphigoid", "Pemphigus", "Leukoplakia", "OSCC"],
        "normal_tissues": ["Buccal Mucosa", "Tongue", "Labial Mucosa", "Hard Palate", "Soft Palate"],
        "group_color": "#9A4D61",
    },
    {
        "control_id": "N-Oropharynx",
        "control_label": "N-Orophar.",
        "diseases": ["OPSCC"],
        "normal_tissues": ["Oropharynx", "Hypopharynx", "Soft Palate"],
        "group_color": "#7E3A50",
    },
    {
        "control_id": "N-Pulp",
        "control_label": "N-Pulp",
        "diseases": ["Pulpitis", "Caries"],
        "normal_tissues": ["Dental Pulp"],
        "group_color": "#D6A15E",
    },
    {
        "control_id": "N-Salivary gland",
        "control_label": "N-SG",
        "diseases": ["Sjogren's Disease", "Sicca", "Chronic Sialadenitis", "Pleomorphic Adenoma", "ACC"],
        "normal_tissues": [
            "Parotid Gland",
            "Submandibular Gland",
            "Labial Minor Salivary Gland",
            "Lingual Minor Salivary Gland",
        ],
        "group_color": "#7C6BAA",
    },
    {
        "control_id": "N-Tonsil",
        "control_label": "N-Tonsil",
        "diseases": ["Tonsillitis"],
        "normal_tissues": ["Tonsil"],
        "group_color": "#4F8B8B",
    },
]

def _decode_array(arr):
    if arr.dtype.kind in {"S", "O"}:
        return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in arr], dtype=object)
    return arr

def _read_obs_columns(h5ad_path, columns):
    with h5py.File(h5ad_path, "r") as f:
        obs_group = f["obs"]
        index_key = obs_group.attrs.get("_index", "_index")
        index_obj = obs_group[index_key]
        if isinstance(index_obj, h5py.Group) and index_obj.attrs.get("encoding-type") == "categorical":
            codes = index_obj["codes"][:]
            cats = _decode_array(index_obj["categories"][:])
            index = np.array([cats[c] if c >= 0 else None for c in codes], dtype=object)
        else:
            index = _decode_array(index_obj[:])

        data = {}
        for col in columns:
            obj = obs_group[col]
            if isinstance(obj, h5py.Group) and obj.attrs.get("encoding-type") == "categorical":
                codes = obj["codes"][:]
                cats = _decode_array(obj["categories"][:])
                values = np.array([cats[c] if c >= 0 else None for c in codes], dtype=object)
                data[col] = pd.Categorical(values, categories=list(cats), ordered=bool(obj.attrs.get("ordered", False)))
            else:
                data[col] = _decode_array(obj[:])
    return pd.DataFrame(data, index=pd.Index(index, name="obs_name"))

def _desaturate_lighten(color, light_mult=1.22, sat_mult=0.36):
    r, g, b = mcolors.to_rgb(color)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    l = min(0.72, l * light_mult)
    s = min(0.55, s * sat_mult)
    return mcolors.to_hex(colorsys.hls_to_rgb(h, l, s))

def _label_for_disease(disease):
    return DISEASE_LABEL_MAP.get(disease, disease)

def _plot_level2_composition(
    prop_df,
    out_pdf,
    out_png,
    xtick_labels,
    xtick_colors,
    ylabel="Cell proportion within disease",
    figsize=(8.8, 4.4),
    bar_width=0.78,
    bottom_margin=0.28,
):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_alpha(0)
    ax.set_facecolor((1, 1, 1, 0))

    x = np.arange(prop_df.shape[0])
    bottom = np.zeros(prop_df.shape[0], dtype=float)
    for level2 in prop_df.columns:
        vals = prop_df[level2].to_numpy(dtype=float)
        ax.bar(
            x,
            vals,
            bottom=bottom,
            color=LEVEL2_COLORS.get(level2, "#BBBBBB"),
            edgecolor="white",
            linewidth=0.35,
            width=bar_width,
            label=level2,
        )
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels(xtick_labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=7.0)
    for tick, color in zip(ax.get_xticklabels(), xtick_colors):
        tick.set_color(color)
        tick.set_fontweight("semibold")

    ax.set_ylabel(ylabel, fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_yticklabels([f"{int(v * 100)}" for v in np.linspace(0, 1, 6)], fontsize=7)
    ax.set_xlim(-0.55, len(x) - 0.45)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.tick_params(axis="y", length=2, width=0.6, pad=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.7)
    ax.spines["bottom"].set_linewidth(0.7)
    ax.grid(axis="y", color="#E8E8E8", linewidth=0.45)
    ax.set_axisbelow(True)

    handles, legend_labels = ax.get_legend_handles_labels()
    ax.legend(
        handles,
        legend_labels,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=False,
        fontsize=7.0,
        title=LEVEL2_COL,
        title_fontsize=7.5,
        handlelength=1.1,
        handletextpad=0.35,
        labelspacing=0.35,
        borderaxespad=0,
    )

    fig.subplots_adjust(left=0.07, right=0.82, bottom=bottom_margin, top=0.97)
    fig.savefig(out_pdf, dpi=300, transparent=True)
    fig.savefig(out_png, dpi=260, transparent=True)
    plt.close(fig)

def _count_and_prop(obs, row_col, level2_order, row_order):
    count_df = pd.crosstab(obs[row_col], obs[LEVEL2_COL])
    count_df = count_df.reindex(index=row_order, columns=level2_order, fill_value=0)
    prop_df = count_df.div(count_df.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    return count_df, prop_df

def _matched_group_layout(disease_order):
    disease_set = set(disease_order)
    groups = []
    for group in MATCHED_NORMAL_GROUPS:
        diseases = [d for d in group["diseases"] if d in disease_set]
        if diseases:
            group = dict(group)
            group["diseases"] = diseases
            groups.append(group)
    remaining = [d for d in disease_order if not any(d in g["diseases"] for g in groups)]
    if remaining:
        groups.append(
            {
                "control_id": "N-All normal",
                "control_label": "N-All",
                "diseases": remaining,
                "normal_tissues": [],
                "group_color": "#888888",
            }
        )
    return groups

def _build_matched_normal_obs(clean_obs, disease_order):
    normal_pool = clean_obs.loc[
        clean_obs["Disease_level4"].astype("string").eq("Normal")
        & clean_obs["Disease_level5"].astype("string").eq("Normal")
    ].copy()
    rows = []
    manifest_rows = []
    paired_order = []
    paired_labels = []
    paired_colors = []
    for group in _matched_group_layout(disease_order):
        control_id = group["control_id"]
        tissues = group["normal_tissues"]
        group_color = group["group_color"]
        matched = normal_pool.loc[normal_pool["tissue_plot"].astype("string").isin(tissues)].copy()
        fallback_used = False
        if matched.empty:
            matched = normal_pool.copy()
            fallback_used = True
        matched["comparison_group"] = control_id
        matched["comparison_disease"] = "Normal"
        matched["comparison_control_id"] = control_id
        rows.append(matched)
        paired_order.append(control_id)
        paired_labels.append(group["control_label"])
        paired_colors.append(_desaturate_lighten(group_color))
        manifest_rows.append(
            {
                "control_id": control_id,
                "disease": "matched normal",
                "matched_normal_tissues": "; ".join(tissues),
                "matched_normal_cells": int(matched.shape[0]),
                "matched_normal_samples": int(matched["sample_batch"].nunique()) if "sample_batch" in matched else np.nan,
                "diseases_using_this_control": "; ".join(group["diseases"]),
                "group_color": group_color,
                "fallback_all_normal_used": fallback_used,
            }
        )

        for disease in group["diseases"]:
            disease_obs = clean_obs.loc[clean_obs[DISEASE_COL].astype("string").eq(disease)].copy()
            disease_obs["comparison_group"] = disease
            disease_obs["comparison_disease"] = disease
            disease_obs["comparison_control_id"] = control_id
            rows.append(disease_obs)
            paired_order.append(disease)
            paired_labels.append(_label_for_disease(disease))
            paired_colors.append(group_color)
            manifest_rows.append(
                {
                    "control_id": control_id,
                    "disease": disease,
                    "matched_normal_tissues": "disease cells",
                    "matched_normal_cells": int(disease_obs.shape[0]),
                    "matched_normal_samples": int(disease_obs["sample_batch"].nunique()) if "sample_batch" in disease_obs else np.nan,
                    "diseases_using_this_control": "",
                    "group_color": group_color,
                    "fallback_all_normal_used": False,
                }
            )

    return pd.concat(rows, axis=0), pd.DataFrame(manifest_rows), paired_order, paired_labels, paired_colors

def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    cols = sorted(
        set(
            [
                "dataset_name",
                "Disease_level4",
                "Disease_level5",
                "tissue_plot",
                "sample_batch",
                *LEVEL_COLS_FOR_FILTER,
            ]
        )
    )
    obs = _read_obs_columns(H5AD_PATH, cols)
    obs = _clean_level4_names(obs)
    obs = _add_disease_plot_column(obs)

    bad_pattern = r"(?i)LowQ|Doublet|Doub|Unknown|\bUnk\b"
    keep = np.ones(obs.shape[0], dtype=bool)
    for col in LEVEL_COLS_FOR_FILTER:
        keep &= ~obs[col].astype("string").str.contains(bad_pattern, regex=True, na=False).to_numpy()
    clean_obs = obs.loc[keep].copy()

    disease_order = [
        x
        for x in DISEASE_PLOT_ORDER
        if x != "Normal" and x in set(clean_obs[DISEASE_COL].dropna().astype(str))
    ]
    level2_order = [x for x in LEVEL2_ORDER if x in set(clean_obs[LEVEL2_COL].dropna().astype(str))]
    extra_level2 = sorted(set(clean_obs[LEVEL2_COL].dropna().astype(str)).difference(level2_order))
    level2_order.extend(extra_level2)

    disease_obs = clean_obs.loc[clean_obs[DISEASE_COL].astype("string").isin(disease_order)].copy()
    disease_count_df, disease_prop_df = _count_and_prop(disease_obs, DISEASE_COL, level2_order, disease_order)

    prefix = OUTDIR / "Joint_full_Disease_level4_celltype_level2_composition_stacked_bar"
    disease_count_df.to_csv(prefix.with_name(prefix.name + "_counts.tsv"), sep="\t")
    disease_prop_df.to_csv(prefix.with_name(prefix.name + "_proportions.tsv"), sep="\t")
    pd.DataFrame(
        [
            {
                "plot": "disease_only_no_pooled_normal",
                "n_cells": int(disease_count_df.to_numpy().sum()),
                "n_diseases": int(disease_count_df.shape[0]),
                "n_level2": int(disease_count_df.shape[1]),
                "disease_order": "; ".join(disease_order),
                "level2_order": "; ".join(level2_order),
                "oscc_definition": "dataset_name in HRA001006,GSE172577,GSE280982,GSE185965",
                "opscc_definition": "dataset_name in GSE286827,GSE173468,GSE182227,GarethThomas",
            }
        ]
    ).to_csv(prefix.with_name(prefix.name + "_manifest.tsv"), sep="\t", index=False)
    _plot_level2_composition(
        disease_prop_df,
        prefix.with_suffix(".pdf"),
        prefix.with_suffix(".png"),
        xtick_labels=[_label_for_disease(d) for d in disease_prop_df.index],
        xtick_colors=[DISEASE_COLORS.get(d, "#333333") for d in disease_prop_df.index],
        ylabel="Cell proportion within disease",
        figsize=(8.8, 4.4),
        bar_width=0.78,
        bottom_margin=0.27,
    )

    paired_obs, matched_manifest, paired_order, paired_labels, paired_colors = _build_matched_normal_obs(
        clean_obs, disease_order
    )
    paired_count_df, paired_prop_df = _count_and_prop(
        paired_obs, "comparison_group", level2_order, paired_order
    )

    paired_prefix = OUTDIR / "Joint_full_Disease_level4_matchedNormal_celltype_level2_composition_stacked_bar"
    paired_count_df.to_csv(paired_prefix.with_name(paired_prefix.name + "_counts.tsv"), sep="\t")
    paired_prop_df.to_csv(paired_prefix.with_name(paired_prefix.name + "_proportions.tsv"), sep="\t")
    matched_manifest.to_csv(paired_prefix.with_name(paired_prefix.name + "_matched_normal_manifest.tsv"), sep="\t", index=False)
    pd.DataFrame(
        [
            {
                "plot": "disease_vs_matched_normal",
                "n_cells": int(paired_count_df.to_numpy().sum()),
                "n_groups": int(paired_count_df.shape[0]),
                "n_level2": int(paired_count_df.shape[1]),
                "group_order": "; ".join(paired_order),
                "normal_definition": "Disease_level4 == Normal and Disease_level5 == Normal",
                "normal_label_color": "desaturated/lightened matched disease color",
            }
        ]
    ).to_csv(paired_prefix.with_name(paired_prefix.name + "_manifest.tsv"), sep="\t", index=False)
    _plot_level2_composition(
        paired_prop_df,
        paired_prefix.with_suffix(".pdf"),
        paired_prefix.with_suffix(".png"),
        xtick_labels=paired_labels,
        xtick_colors=paired_colors,
        ylabel="Cell proportion within group",
        figsize=(11.0, 5.5),
        bar_width=0.76,
        bottom_margin=0.29,
    )

    print("wrote", prefix.with_suffix(".pdf"))
    print("wrote", paired_prefix.with_suffix(".pdf"))

if __name__ == "__main__":
    main()
