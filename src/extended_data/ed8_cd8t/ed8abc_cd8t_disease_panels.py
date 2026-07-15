#!/usr/bin/env python3

"""CD8 T-cell disease panels.

Panel a: disease-associated genes grouped into canonical CD8 T programmes.
Panel b: disease-level t-SNE of the residual differential-expression profiles.
Panel c: cytotoxic score against exhaustion/checkpoint score across diseases.

Panels a and b read the CD8 limma statistics; panel c reads the sample-level
programme scores written by ed8d_cd8t_program_radar.py.
"""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from adjustText import adjust_text
from matplotlib import colors as mcolors
from matplotlib import font_manager
import matplotlib.patheffects as path_effects
from matplotlib.patches import Ellipse
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from scipy.stats import chi2
import matplotlib.patheffects as pe


ROOT = Path(f"{HOCA_DATA}/disease_abundance")
FIG_A = ROOT / "figures"
RES = ROOT / "results"
IN = RES / "CD8T_selected_mechanistic_genes_limma_all_contrasts.tsv"
OUT_PREFIX_A = "CD8T_selected_mechanistic_DEG_bar_dot"
DISEASE_ORDER_A = [
    "OSCC",
    "Leukoplakia",
    "OLP",
    "OSF",
    "Pemphigoid",
    "Pemphigus",
    "Gingivitis",
    "Periodontitis",
    "Apical Periodontitis",
    "OPSCC",
    "Tonsillitis",
    "Sjogren's Disease",
    "Sicca",
    "Chronic Sialadenitis",
    "Pleomorphic Adenoma",
    "ACC",
    "Caries",
    "Pulpitis",
]
DISEASE_COLORS = [
    "#4E79A7",
    "#F28E2B",
    "#59A14F",
    "#E15759",
    "#76B7B2",
    "#B07AA1",
    "#FF9DA7",
    "#9C755F",
    "#BAB0AC",
    "#86BCB6",
    "#1F77B4",
    "#FF7F0E",
    "#2CA02C",
    "#D62728",
    "#9467BD",
    "#8C564B",
    "#E377C2",
    "#7F7F7F",
]
DISEASE_COLOR_A = dict(zip(DISEASE_ORDER_A, DISEASE_COLORS))
MODULES = [
    (
        "Cytotoxic effector",
        "#F7E6E6",
        [
            ("GZMB", "granzyme B cytotoxicity"),
            ("PRF1", "perforin cytolysis"),
            ("GNLY", "cytolytic granule"),
            ("NKG7", "NK/T cytotoxic granule"),
            ("IFNG", "type II IFN effector"),
            ("CTSW", "cytotoxic protease"),
        ],
    ),
    (
        "IFN/antiviral",
        "#EAF1FB",
        [
            ("OASL", "interferon-stimulated antiviral"),
            ("OAS1", "interferon-stimulated antiviral"),
            ("MX1", "interferon-induced antiviral"),
            ("STAT1", "IFN signal transduction"),
            ("IRF7", "IFN transcriptional regulator"),
            ("ISG15", "ISGylation / antiviral"),
            ("IFIT1", "interferon-stimulated antiviral"),
            ("IFIT3", "interferon-stimulated antiviral"),
        ],
    ),
    (
        "Exhaustion/checkpoint",
        "#EFE8F7",
        [
            ("ENTPD1", "CD39 exhaustion/activation"),
            ("HAVCR2", "TIM-3 checkpoint"),
            ("PDCD1", "PD-1 checkpoint"),
            ("LAG3", "checkpoint / exhaustion"),
            ("TIGIT", "checkpoint / inhibitory receptor"),
            ("TOX", "exhaustion-associated transcription factor"),
            ("CTLA4", "checkpoint / inhibitory receptor"),
        ],
    ),
    (
        "Resident",
        "#E7F3EE",
        [
            ("CD69", "tissue retention / activation"),
            ("ZNF683", "Hobit tissue residency"),
            ("ITGAE", "CD103 tissue residency"),
            ("CXCR6", "tissue-homing receptor"),
            ("ITGA1", "CD49a tissue retention"),
            ("CD101", "resident CD8 subset marker"),
            ("CRTAM", "epithelial retention / activation"),
        ],
    ),
    (
        "Chemokine receptor",
        "#E8F4F7",
        [
            ("CCR7", "central-memory homing receptor"),
            ("CXCR3", "inflammatory chemotaxis"),
            ("CCR5", "inflammatory chemotaxis"),
            ("CXCR4", "homing receptor"),
            ("CXCR5", "follicular-like trafficking"),
            ("CCR6", "mucosal/Th17-associated chemotaxis"),
        ],
    ),
    (
        "Proliferation",
        "#FFF3D9",
        [
            ("MKI67", "cell-cycle entry"),
            ("TOP2A", "DNA replication / mitosis"),
            ("PCLAF", "proliferating-cell nuclear factor"),
            ("RRM2", "DNA synthesis"),
            ("TYMS", "thymidylate synthesis"),
            ("DHFR", "folate / DNA synthesis"),
        ],
    ),
    (
        "Memory",
        "#F1F1E7",
        [
            ("SELL", "L-selectin naive/central memory"),
            ("TCF7", "stem-like memory program"),
            ("IL7R", "survival / memory maintenance"),
            ("LEF1", "naive-memory transcription factor"),
            ("BACH2", "quiescence / memory restraint"),
            ("KLF2", "recirculation / quiescence"),
            ("FOXO1", "naive-memory maintenance"),
        ],
    ),
    (
        "TCR/co-stim",
        "#EEF0F7",
        [
            ("CD3D", "TCR complex"),
            ("CD3G", "TCR complex"),
            ("CD247", "TCR zeta chain"),
            ("LCK", "proximal TCR kinase"),
            ("LAT", "TCR adaptor"),
            ("THEMIS", "TCR signaling threshold"),
            ("CD28", "costimulation"),
            ("ICOS", "costimulation"),
            ("CD226", "DNAM-1 costimulation"),
            ("TNFRSF9", "4-1BB costimulation"),
            ("PPP3CA", "calcineurin/NFAT signaling"),
        ],
    ),
]
MODULE_DISPLAY = {
    "Cytotoxic effector": "Cytotoxic\neffector",
    "Exhaustion/checkpoint": "Exhaustion\ncheckpoint",
    "Chemokine receptor": "Chemokine\nreceptor",
}
def setup_A() -> None:
    FIG_A.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "DejaVu Sans",
            "axes.linewidth": 0.8,
            "axes.labelsize": 12,
            "xtick.labelsize": 10.5,
            "ytick.labelsize": 12.2,
            "legend.fontsize": 12.0,
        }
    )
def darken(color: str, factor: float = 0.78):
    r, g, b, a = mpl.colors.to_rgba(color)
    return (r * factor, g * factor, b * factor, a)
def size_from_fdr(fdr: pd.Series) -> np.ndarray:
    vals = pd.to_numeric(fdr, errors="coerce").fillna(1.0).clip(lower=1e-12).to_numpy()
    score = np.clip(-np.log10(vals), 0.0, 8.0)
    return 24 + 54 * np.sqrt(score / 8.0)
def build_gene_table() -> pd.DataFrame:
    rows = []
    for m, (module, color, genes) in enumerate(MODULES):
        for i, (gene, function_short) in enumerate(genes):
            rows.append(
                {
                    "gene": gene,
                    "module": module,
                    "module_color": color,
                    "function_short": function_short,
                    "module_basis": {
                        "Cytotoxic effector": "canonical CD8 effector/cytolytic genes",
                        "IFN/antiviral": "interferon-stimulated antiviral response genes",
                        "Exhaustion/checkpoint": "canonical exhaustion/checkpoint-associated CD8 T-cell genes",
                        "Resident": "canonical tissue-resident and tissue-homing CD8 T-cell genes",
                        "Chemokine receptor": "chemokine receptor genes, not chemokine ligands",
                        "Proliferation": "cell-cycle and DNA synthesis genes",
                        "Memory": "naive/memory maintenance and quiescence-associated T-cell genes",
                        "TCR/co-stim": "TCR complex, proximal signaling, and co-stimulation genes",
                    }.get(module, ""),
                    "module_order": m,
                    "within_module_order": i,
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(RES / "CD8T_selected_mechanistic_gene_functions.tsv", sep="\t", index=False)
    return out
def panel_a() -> None:
    setup_A()
    gene_tbl = build_gene_table()
    df = pd.read_csv(IN, sep="\t")
    df = df.merge(gene_tbl, on="gene", how="inner")
    df = df[df["status"].eq("tested") & df["gene_status"].eq("tested")].copy()
    df["logFC"] = pd.to_numeric(df["logFC"], errors="coerce")
    df["FDR"] = pd.to_numeric(df["FDR"], errors="coerce")
    df["P.Value"] = pd.to_numeric(df["P.Value"], errors="coerce")
    df = df[np.isfinite(df["logFC"])].copy()
    df["significance"] = np.select(
        [
            df["FDR"].lt(0.05) & df["logFC"].abs().ge(0.5),
            df["P.Value"].lt(0.05) & df["logFC"].abs().ge(0.5),
        ],
        ["FDR < 0.05", "P < 0.05"],
        default="ns",
    )
    df["disease_order"] = df["display_label"].map({d: i for i, d in enumerate(DISEASE_ORDER_A)}).fillna(999).astype(int)

    gene_order = gene_tbl["gene"].tolist()
    y_map = {g: len(gene_order) - 1 - i for i, g in enumerate(gene_order)}
    df["y"] = df["gene"].map(y_map)
    df.to_csv(RES / f"{OUT_PREFIX_A}_plot_data.tsv", sep="\t", index=False)

    fig_h = max(8.2, 0.255 * len(gene_order) + 1.7)
    fig, ax = plt.subplots(figsize=(8.6, fig_h))
    fig.patch.set_alpha(0)
    ax.set_facecolor((1, 1, 1, 0))

    # Module row backgrounds.
    for module, color, genes in MODULES:
        ys = [y_map[g] for g, _ in genes if g in y_map]
        if not ys:
            continue
        y0, y1 = min(ys) - 0.45, max(ys) + 0.45
        ax.axhspan(y0, y1, color=color, alpha=0.72, zorder=0)
        ax.text(
            -5.35,
            (y0 + y1) / 2,
            MODULE_DISPLAY.get(module, module),
            fontsize=10.0,
            color=darken(color, 0.55),
            ha="left",
            va="center",
            fontweight="bold",
            zorder=2,
        )

    # Central zero line and per-gene median/IQR summaries.
    ax.axvline(0, color="#4B4B4B", linewidth=1.2, zorder=1)
    summary = (
        df.groupby("gene", observed=True)["logFC"]
        .agg(q25=lambda x: np.nanquantile(x, 0.25), q75=lambda x: np.nanquantile(x, 0.75), median="median")
        .reset_index()
    )
    for row in summary.itertuples(index=False):
        y = y_map[row.gene]
        ax.hlines(y, row.q25, row.q75, color="#6F6F6F", linewidth=2.0, alpha=0.78, zorder=2)
        ax.scatter(row.median, y, marker="D", s=30, color="#555555", alpha=0.55, edgecolor="none", zorder=3)

    # Disease-level points, draw nonsignificant first.
    edge_map = {
        "FDR < 0.05": ("#171717", 0.90, 1.0),
        "P < 0.05": ("#707070", 0.55, 0.92),
        "ns": ("#D3D3D3", 0.35, 0.42),
    }
    for sig in ["ns", "P < 0.05", "FDR < 0.05"]:
        sub = df[df["significance"].eq(sig)].sort_values("disease_order")
        edge, lw, alpha = edge_map[sig]
        ax.scatter(
            sub["logFC"],
            sub["y"],
            s=size_from_fdr(sub["FDR"]),
            c=[DISEASE_COLOR_A.get(d, "#777777") for d in sub["display_label"]],
            edgecolors=edge,
            linewidths=lw,
            alpha=alpha,
            zorder=5 if sig != "ns" else 4,
        )

    ax.set_yticks([y_map[g] for g in gene_order])
    ax.set_yticklabels(gene_order)
    for tick in ax.get_yticklabels():
        tick.set_fontweight("normal")
        tick.set_color("#1F1F1F")

    ax.set_xlabel("log2FC", labelpad=2)
    ax.set_xlim(-5.7, 7.0)
    ax.set_ylim(-0.7, len(gene_order) - 0.25)
    ax.grid(axis="x", color="#D8D8D8", linewidth=0.55, alpha=0.75)
    ax.tick_params(axis="y", length=4.0, width=0.8, color="#555555")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)

    sig_handles = [
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor="#171717", markeredgewidth=1.0, markersize=7.8, label="FDR < 0.05"),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor="#707070", markeredgewidth=0.8, markersize=7.0, label="P < 0.05"),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="#CCCCCC", markeredgecolor="#D3D3D3", markeredgewidth=0.5, markersize=6.2, label="ns"),
        Line2D([0], [0], marker="D", linestyle="none", markerfacecolor="#555555", markeredgecolor="none", alpha=0.55, markersize=6.2, label="median"),
    ]
    module_handles = [
        Patch(facecolor=color, edgecolor=darken(color, 0.65), alpha=0.72, label=MODULE_DISPLAY.get(module, module))
        for module, color, _ in MODULES
    ]
    disease_present = [d for d in DISEASE_ORDER_A if d in set(df["display_label"])]
    disease_handles = [
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=DISEASE_COLOR_A[d], markeredgecolor="#2A2A2A", markeredgewidth=0.55, markersize=6.8, label=d)
        for d in disease_present
    ]
    leg1 = ax.legend(
        handles=sig_handles,
        title="Significance",
        title_fontsize=13.2,
        fontsize=12.0,
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0,
        labelspacing=0.35,
        handletextpad=0.55,
    )
    ax.add_artist(leg1)
    leg2 = ax.legend(
        handles=module_handles,
        title="Module",
        title_fontsize=13.2,
        fontsize=11.5,
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(1.02, 0.78),
        borderaxespad=0,
        labelspacing=0.28,
        handletextpad=0.45,
    )
    ax.add_artist(leg2)
    ax.legend(
        handles=disease_handles,
        title="Disease",
        title_fontsize=13.2,
        fontsize=11.0,
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(1.02, 0.42),
        borderaxespad=0,
        ncol=1,
        labelspacing=0.14,
        handletextpad=0.42,
    )

    fig.subplots_adjust(left=0.12, right=0.71, bottom=0.06, top=0.985)
    fig.savefig(FIG_A / f"{OUT_PREFIX_A}_pub.pdf", transparent=True, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(FIG_A / f"{OUT_PREFIX_A}_pub.png", dpi=440, transparent=True, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)

    print(f"Wrote {FIG_A / f'{OUT_PREFIX_A}_pub.pdf'}")

FIG_B = ROOT / "figures"
ARTICLE_FIG = Path(f"{HOCA_DATA}/figure_files/SI_Fig4")
IN_META = RES / "level3_top5_increased_deltaPP_DEG_residual_pearson_tsne_splitCelltype_CD8_T_point_metadata.tsv"
IN_RESIDUAL = RES / "level3_top5_increased_deltaPP_DEG_residual_pearson_tsne_splitCelltype_CD8_T_residual_log2fc_matrix.tsv"
OUT_PREFIX_B = "CD8T_DEG_residual_pearson_tsne_square_onDataContours"
DISEASE_ORDER_B = [
    "OSCC",
    "Leukoplakia",
    "OLP",
    "OSF",
    "Pemphigoid",
    "Pemphigus",
    "Gingivitis",
    "Periodontitis",
    "Apical Periodontitis",
    "OPSCC",
    "Tonsillitis",
    "Sjogren's Disease",
    "Sicca",
    "Chronic Sialadenitis",
    "Pleomorphic Adenoma",
    "ACC",
    "Caries",
    "Pulpitis",
]
DISEASE_COLOR_B = {
    "Leukoplakia": "#D7A22A",
    "OLP": "#5B4BA8",
    "OSF": "#B85C38",
    "OSCC": "#E64B35",
    "OPSCC": "#8B1E5A",
    "Pemphigoid": "#2B8CBE",
    "Pemphigus": "#E377C2",
    "Gingivitis": "#1B9E77",
    "Periodontitis": "#66A61E",
    "Apical Periodontitis": "#56B4E9",
    "Tonsillitis": "#0072B2",
    "Sjogren's Disease": "#984EA3",
    "Sicca": "#A6761D",
    "Chronic Sialadenitis": "#6A3D9A",
    "Pleomorphic Adenoma": "#7F7F7F",
    "ACC": "#4D4D4D",
    "Caries": "#8DD3C7",
    "Pulpitis": "#FDB462",
}
DISEASE_SHORT = {
    "Apical Periodontitis": "Apical PD",
    "Chronic Sialadenitis": "Chronic Sial.",
    "Leukoplakia": "Leuko",
    "Periodontitis": "PD",
    "Pemphigoid": "Pemphig.",
    "Sjogren's Disease": "Sjogren",
    "Tonsillitis": "Tonsil.",
}
CONTOUR_GROUPS = {
    "mucosal_tumour_lichenoid_fibrotic": {
        "members": ["OSCC", "OPSCC", "OLP", "OSF"],
        "color": "#B13A55",
    },
    "immune_blistering": {
        "members": ["Pemphigoid", "Pemphigus"],
        "color": "#4C78A8",
    },
    "salivary_lymphoid_PD_like": {
        "members": ["Chronic Sialadenitis", "Sjogren's Disease", "Sicca", "Tonsillitis", "Periodontitis"],
        "color": "#7B5BA7",
    },
    "gingival_apical_dental": {
        "members": ["Gingivitis", "Apical Periodontitis"],
        "color": "#2CA02C",
    },
    "epithelial_neoplasm_low_response": {
        "members": ["Pleomorphic Adenoma", "ACC"],
        "color": "#6E6E6E",
    },
}
INNER_CONTOUR_LEVEL = 0.70
OUTER_CONTOUR_LEVEL = 0.95
LABEL_OFFSETS = {
    "OSCC": (-7.0, -2.7),
    "OPSCC": (-8.8, -5.5),
    "OLP": (-7.2, -1.7),
    "OSF": (-3.2, 1.6),
    "Pemphigoid": (-10.2, 5.0),
    "Pemphigus": (-10.0, -2.8),
    "Gingivitis": (4.5, 6.0),
    "Periodontitis": (4.4, -2.3),
    "Apical Periodontitis": (5.2, -3.2),
    "Tonsillitis": (4.0, 5.2),
    "Sjogren's Disease": (-4.2, 6.0),
    "Sicca": (6.5, 0.0),
    "Chronic Sialadenitis": (-10.2, 6.2),
    "Pleomorphic Adenoma": (5.0, 3.8),
    "ACC": (5.0, -2.2),
    "Caries": (-2.8, -5.2),
    "Pulpitis": (5.0, -4.4),
    "Leukoplakia": (5.5, -4.5),
}
def setup_B() -> None:
    FIG_B.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    ARTICLE_FIG.mkdir(parents=True, exist_ok=True)
    font_path = Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")
    bold_path = Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf")
    if font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
    if bold_path.exists():
        font_manager.fontManager.addfont(str(bold_path))
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "Liberation Sans",
            "axes.linewidth": 0.9,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
        }
    )
def scale_sizes(values: pd.Series) -> np.ndarray:
    vals = values.to_numpy(dtype=float)
    vmax = max(float(np.nanmax(vals)), 1e-9)
    return 28.0 + 520.0 * np.power(np.clip(vals, 0, None) / vmax, 1.18)
def set_square_limits(ax: plt.Axes, x: pd.Series, y: pd.Series) -> None:
    xmin, xmax = float(x.min()), float(x.max())
    ymin, ymax = float(y.min()), float(y.max())
    xmid = (xmin + xmax) / 2.0
    ymid = (ymin + ymax) / 2.0
    span = max(xmax - xmin, ymax - ymin) * 1.20
    ax.set_xlim(xmid - span / 2.0, xmid + span / 2.0)
    ax.set_ylim(ymid - span / 2.0, ymid + span / 2.0)
    ax.set_aspect("equal", adjustable="box")
def rgba(color: str, alpha: float) -> tuple[float, float, float, float]:
    r, g, b, _ = mcolors.to_rgba(color)
    return r, g, b, alpha
def light_rgba(color: str, white_mix: float, alpha: float) -> tuple[float, float, float, float]:
    rgb = np.array(mcolors.to_rgb(color), dtype=float)
    light = rgb * (1.0 - white_mix) + np.ones(3) * white_mix
    return float(light[0]), float(light[1]), float(light[2]), alpha
def add_halo(ax: plt.Axes, xy: np.ndarray, color: str, min_width: float = 13.0) -> None:
    """Draw inner/outer contours around a disease-response group.

    For n >= 3, contours are covariance ellipses at 70% and 95% bivariate
    normal-equivalent levels. For n = 2, covariance is not estimable, so a
    line-buffer ellipse is used as a descriptive tight/wide range around the
    two points.
    """
    if xy.shape[0] < 2:
        return

    center = xy.mean(axis=0)
    if xy.shape[0] == 2:
        diff = xy[1] - xy[0]
        angle = float(np.degrees(np.arctan2(diff[1], diff[0])))
        length = float(np.linalg.norm(diff))
        outer_width = max(length + 11.0, min_width)
        outer_height = max(min_width, min_width * 0.72)
        inner_width = max(length + 5.5, min_width * 0.70)
        inner_height = max(min_width * 0.62, min_width * 0.50)
        contours = [
            (outer_width, outer_height, 0.78, 0.34, 0.38, 0.95),
            (inner_width, inner_height, 0.70, 0.46, 0.84, 1.35),
        ]
    else:
        cov = np.cov(xy.T)
        cov = cov + np.eye(2) * 1e-6
        vals, vecs = np.linalg.eigh(cov)
        order = vals.argsort()[::-1]
        vals = vals[order]
        vecs = vecs[:, order]
        angle = float(np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0])))
        q_outer = chi2.ppf(OUTER_CONTOUR_LEVEL, df=2)
        q_inner = chi2.ppf(INNER_CONTOUR_LEVEL, df=2)
        outer_width = max(2.0 * np.sqrt(max(vals[0], 1e-6) * q_outer), min_width)
        outer_height = max(2.0 * np.sqrt(max(vals[1], 1e-6) * q_outer), min_width * 0.72)
        inner_width = max(2.0 * np.sqrt(max(vals[0], 1e-6) * q_inner), min_width * 0.70)
        inner_height = max(2.0 * np.sqrt(max(vals[1], 1e-6) * q_inner), min_width * 0.50)
        contours = [
            (outer_width, outer_height, 0.78, 0.30, 0.38, 0.95),
            (inner_width, inner_height, 0.70, 0.42, 0.84, 1.35),
        ]

    for width, height, fill_mix, fill_alpha, edge_alpha, lw in contours:
        ellipse = Ellipse(
            center,
            width,
            height,
            angle=angle,
            facecolor=light_rgba(color, fill_mix, fill_alpha),
            edgecolor=rgba(color, edge_alpha),
            linewidth=lw,
            zorder=1,
        )
        ax.add_patch(ellipse)
def assign_contour_groups(df: pd.DataFrame) -> pd.DataFrame:
    mapping = {}
    for group, spec in CONTOUR_GROUPS.items():
        for disease in spec["members"]:
            mapping[disease] = group
    df["contour_group"] = df["display_label"].map(mapping).fillna("not_grouped")
    return df
def add_pearson_hcluster(df: pd.DataFrame) -> pd.DataFrame:
    residual = pd.read_csv(IN_RESIDUAL, sep="\t", index_col=0).fillna(0)
    idx = [f"CD8 T||{d}" for d in df["display_label"]]
    residual = residual.loc[idx]
    values = residual.to_numpy(dtype=float)
    keep = np.nanstd(values, axis=0) > 1e-12
    values = values[:, keep]
    d = pdist(values, metric="correlation")
    clusters = fcluster(linkage(d, method="average"), 6, criterion="maxclust")
    df["pearson_hcluster_k6"] = clusters
    return df
def draw_labels(ax: plt.Axes, df: pd.DataFrame) -> None:
    texts = []
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    pad_x = (xmax - xmin) * 0.012
    pad_y = (ymax - ymin) * 0.012
    for row in df.itertuples(index=False):
        dx, dy = LABEL_OFFSETS.get(row.display_label, (3.0, 3.0))
        tx = float(np.clip(row.tSNE1 + dx, xmin + pad_x, xmax - pad_x))
        ty = float(np.clip(row.tSNE2 + dy, ymin + pad_y, ymax - pad_y))
        text = ax.text(
            tx,
            ty,
            row.disease_short,
            fontsize=9.7,
            color=DISEASE_COLOR_B.get(row.display_label, "#333333"),
            ha="center",
            va="center",
            zorder=12,
            path_effects=[
                path_effects.Stroke(linewidth=1.45, foreground=(1, 1, 1, 0.84)),
                path_effects.Normal(),
            ],
        )
        texts.append(text)
    adjust_text(
        texts,
        ax=ax,
        only_move={"text": "xy", "static": "xy", "explode": "xy", "pull": "xy"},
        expand=(1.04, 1.08),
        force_text=(0.18, 0.22),
        force_static=(0.12, 0.14),
        force_pull=(0.015, 0.018),
        lim=220,
    )
    for text in texts:
        x, y = text.get_position()
        text.set_position((float(np.clip(x, xmin + pad_x, xmax - pad_x)), float(np.clip(y, ymin + pad_y, ymax - pad_y))))
def panel_b() -> None:
    setup_B()
    df = pd.read_csv(IN_META, sep="\t")
    df["disease_short"] = df["display_label"].map(DISEASE_SHORT).fillna(df["display_label"])
    df["disease_order"] = df["display_label"].map({d: i for i, d in enumerate(DISEASE_ORDER_B)}).fillna(999).astype(int)
    df = df.sort_values("disease_order").reset_index(drop=True)
    df = assign_contour_groups(df)
    df = add_pearson_hcluster(df)

    fig, ax = plt.subplots(figsize=(5.65, 5.65))
    fig.patch.set_alpha(0)
    ax.set_facecolor((1, 1, 1, 0))

    set_square_limits(ax, df["tSNE1"], df["tSNE2"])

    for group, spec in CONTOUR_GROUPS.items():
        sub = df[df["contour_group"] == group]
        add_halo(ax, sub[["tSNE1", "tSNE2"]].to_numpy(dtype=float), spec["color"])

    ax.scatter(
        df["tSNE1"],
        df["tSNE2"],
        s=scale_sizes(df["residual_response_rms"]),
        c=[DISEASE_COLOR_B.get(d, "#777777") for d in df["display_label"]],
        edgecolors="#1F1F1F",
        linewidths=0.75,
        alpha=0.94,
        zorder=8,
    )

    draw_labels(ax, df)

    ax.set_xlabel("tSNE1", labelpad=1)
    ax.set_ylabel("tSNE2", labelpad=1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("CD8 T", fontsize=12.6, fontweight="bold", loc="left", pad=3)

    for side in ["top", "right", "bottom", "left"]:
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(0.9)
        ax.spines[side].set_color("#2B2B2B")

    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.075, top=0.965)
    pdf = FIG_B / f"{OUT_PREFIX_B}_pub.pdf"
    png = FIG_B / f"{OUT_PREFIX_B}_pub.png"
    fig.savefig(pdf, transparent=True)
    fig.savefig(png, dpi=520, transparent=True)

    article_pdf = ARTICLE_FIG / f"SI_Fig4_2b_{OUT_PREFIX_B}_pub.pdf"
    article_png = ARTICLE_FIG / f"SI_Fig4_2b_{OUT_PREFIX_B}_pub.png"
    fig.savefig(article_pdf, transparent=True)
    fig.savefig(article_png, dpi=520, transparent=True)

    df.to_csv(RES / f"{OUT_PREFIX_B}_point_metadata.tsv", sep="\t", index=False)
    summary = (
        df[df["contour_group"].isin(CONTOUR_GROUPS)]
        .groupby("contour_group", dropna=False)
        .agg(
            n_diseases=("display_label", "size"),
            diseases=("display_label", lambda x: "; ".join(x)),
            mean_residual_response_rms=("residual_response_rms", "mean"),
            mean_selected_nonzero_genes=("n_selected_genes_nonzero", "mean"),
        )
        .reset_index()
    )
    summary["contour_method"] = np.where(
        summary["n_diseases"] >= 3,
        "covariance_ellipse_in_tsne_space",
        "line_buffer_ellipse_for_two_disease_group",
    )
    summary["inner_contour_definition"] = np.where(
        summary["n_diseases"] >= 3,
        f"{INNER_CONTOUR_LEVEL:.0%} bivariate-normal equivalent covariance ellipse",
        "tight line-buffer range around the two disease points",
    )
    summary["outer_contour_definition"] = np.where(
        summary["n_diseases"] >= 3,
        f"{OUTER_CONTOUR_LEVEL:.0%} bivariate-normal equivalent covariance ellipse",
        "wider line-buffer range around the two disease points",
    )
    summary["contour_note"] = (
        "Contours describe local structure in the residual-DEG tSNE space."
    )
    summary.to_csv(RES / f"{OUT_PREFIX_B}_contour_group_summary.tsv", sep="\t", index=False)
    plt.close(fig)

    print(f"Wrote {pdf}")
    print(f"Wrote {png}")
    print(f"Wrote {article_pdf}")
    print(f"Wrote {RES / f'{OUT_PREFIX_B}_point_metadata.tsv'}")

OUT_ROOT = ROOT / "CD8T_include_sorted"
FIG_C = OUT_ROOT / "figures"
TAB = OUT_ROOT / "tables"
IN_PREFIX = "CD8T_canonical8_radar_expanded"
OUT_PREFIX_C = "CD8T_canonical8_cytotoxicScore_exhaustion_state_map"
HEALTHY_LABEL = "Healthy"
DISEASE_ORDER_C = [
    HEALTHY_LABEL,
    "Leukoplakia",
    "OLP",
    "OSF",
    "OSCC",
    "OPSCC",
    "Pemphigoid",
    "Pemphigus",
    "Gingivitis",
    "Periodontitis",
    "Apical Periodontitis",
]
PALETTE = {
    HEALTHY_LABEL: "#3B3B3B",
    "Leukoplakia": "#D7A22A",
    "OLP": "#5B4BA8",
    "OSF": "#B85C38",
    "OSCC": "#E64B35",
    "OPSCC": "#8B1E5A",
    "Pemphigoid": "#2B8CBE",
    "Pemphigus": "#E377C2",
    "Gingivitis": "#1B9E77",
    "Periodontitis": "#66A61E",
    "Apical Periodontitis": "#56B4E9",
}
SHORT = {
    "Leukoplakia": "Leuko",
    "Periodontitis": "PD",
    "Apical Periodontitis": "Apical PD",
    "Pemphigoid": "Pemphig",
}
LABEL_DATA_OFFSETS = {
    "Leukoplakia": (-0.012, 0.010),
    "OLP": (-0.012, 0.012),
    "OSF": (-0.012, 0.006),
    "OSCC": (0.010, -0.012),
    "OPSCC": (-0.013, 0.013),
    "Pemphigoid": (0.011, -0.011),
    "Pemphigus": (0.009, 0.011),
    "Gingivitis": (0.010, 0.005),
    "Periodontitis": (-0.012, -0.011),
    "Apical Periodontitis": (0.008, -0.013),
    HEALTHY_LABEL: (-0.010, -0.010),
}
def setup_C() -> None:
    FIG_C.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "DejaVu Sans",
            "axes.linewidth": 0.85,
            "axes.labelsize": 11.0,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
        }
    )
def sem(s: pd.Series) -> float:
    x = pd.to_numeric(s, errors="coerce").dropna().astype(float)
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan
def limits_with_origin(x: pd.Series, y: pd.Series) -> tuple[tuple[float, float], tuple[float, float]]:
    xmin, xmax = min(float(x.min()), 0.0), max(float(x.max()), 0.0)
    ymin, ymax = min(float(y.min()), 0.0), max(float(y.max()), 0.0)
    xr = xmax - xmin
    yr = ymax - ymin
    return (xmin - max(0.08, xr * 0.16), xmax + max(0.08, xr * 0.16)), (
        ymin - max(0.08, yr * 0.18),
        ymax + max(0.08, yr * 0.18),
    )
def add_quadrant_labels(ax: plt.Axes) -> None:
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    ax.text(xmax, ymax, "Cytotoxic + checkpoint", ha="right", va="top", fontsize=8.4, color="#4A4A4A")
    ax.text(xmin, ymax, "Checkpoint-skewed", ha="left", va="top", fontsize=8.4, color="#4A4A4A")
    ax.text(xmax, ymin, "Cytotoxic-skewed", ha="right", va="bottom", fontsize=8.4, color="#4A4A4A")
def label_position(x: float, y: float, disease: str, ax: plt.Axes) -> tuple[float, float, str, str]:
    dx, dy = LABEL_DATA_OFFSETS.get(disease, (0.010, 0.010))
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    xpad = (xmax - xmin) * 0.035
    ypad = (ymax - ymin) * 0.045
    lx = min(max(x + dx, xmin + xpad), xmax - xpad)
    ly = min(max(y + dy, ymin + ypad), ymax - ypad)
    ha = "right" if dx < 0 else "left"
    va = "top" if dy < 0 else "bottom"
    return lx, ly, ha, va
def load_sample_scores() -> pd.DataFrame:
    path = TAB / f"{IN_PREFIX}_sample_level_scores.tsv"
    df = pd.read_csv(path, sep="\t")
    for col in ["Cytotoxic/effector", "Exhaustion/checkpoint"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    healthy = df.loc[df["display_label"].astype(str).eq(HEALTHY_LABEL)].copy()
    healthy_x = healthy["Cytotoxic/effector"].mean()
    healthy_y = healthy["Exhaustion/checkpoint"].mean()
    df["cytotoxic_score_delta_vs_healthy"] = df["Cytotoxic/effector"] - healthy_x
    df["exhaustion_delta_vs_healthy"] = df["Exhaustion/checkpoint"] - healthy_y
    df = df.loc[df["display_label"].astype(str).isin(DISEASE_ORDER_C)].copy()
    df["display_label"] = pd.Categorical(df["display_label"].astype(str), DISEASE_ORDER_C, ordered=True)
    df.to_csv(TAB / f"{OUT_PREFIX_C}_sample_level_scores.tsv", sep="\t", index=False)
    return df
def plot_centroid_map(sample: pd.DataFrame) -> None:
    g = (
        sample.groupby("display_label", observed=True)
        .agg(
            x=("cytotoxic_score_delta_vs_healthy", "mean"),
            y=("exhaustion_delta_vs_healthy", "mean"),
            x_sem=("cytotoxic_score_delta_vs_healthy", sem),
            y_sem=("exhaustion_delta_vs_healthy", sem),
            n_samples=("sample_batch", "nunique"),
            median_cd8=("n_cd8_cells", "median"),
        )
        .reindex([d for d in DISEASE_ORDER_C if d in set(sample["display_label"].astype(str))])
        .dropna(how="all")
    )
    g.to_csv(TAB / f"{OUT_PREFIX_C}_centroid_table.tsv", sep="\t")

    fig, ax = plt.subplots(figsize=(5.65, 5.15))
    fig.patch.set_alpha(0)
    ax.set_facecolor((1, 1, 1, 0))

    plot_g = g.drop(index=HEALTHY_LABEL, errors="ignore")
    xlim, ylim = limits_with_origin(plot_g["x"], plot_g["y"])
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axhline(0, color="#727272", lw=0.85, ls="--", zorder=1)
    ax.axvline(0, color="#727272", lw=0.85, ls="--", zorder=1)
    add_quadrant_labels(ax)

    max_cd8 = max(float(plot_g["median_cd8"].max()), 1.0)
    for disease, row in plot_g.iterrows():
        color = PALETTE.get(str(disease), "#777777")
        ax.errorbar(row["x"], row["y"], xerr=row["x_sem"], yerr=row["y_sem"], color=color, alpha=0.4, lw=1.0, capsize=0, zorder=2)
        ax.annotate(
            "",
            xy=(row["x"], row["y"]),
            xytext=(0, 0),
            arrowprops=dict(arrowstyle="-|>", lw=1.18, color=color, alpha=0.8, shrinkA=2, shrinkB=7),
            zorder=3,
        )
        size = 72 + 42 * np.sqrt(max(float(row["median_cd8"]), 1.0) / max_cd8)
        ax.scatter(row["x"], row["y"], s=size, color=color, edgecolor="#1F1F1F", linewidth=0.7, zorder=4)
        lx, ly, ha, va = label_position(float(row["x"]), float(row["y"]), str(disease), ax)
        ax.annotate(
            SHORT.get(str(disease), str(disease)),
            xy=(row["x"], row["y"]),
            xytext=(lx, ly),
            textcoords="data",
            ha=ha,
            va=va,
            fontsize=8.6,
            color=color,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", fc=(1, 1, 1, 0.74), ec="none"),
            arrowprops=dict(arrowstyle="-", lw=0.65, color=color, alpha=0.55, shrinkA=1, shrinkB=6),
            path_effects=[pe.withStroke(linewidth=2.2, foreground="white", alpha=0.96)],
            zorder=5,
        )

    ax.scatter(0, 0, s=86, marker="s", color=PALETTE[HEALTHY_LABEL], edgecolor="#1F1F1F", linewidth=0.7, zorder=5)
    hx, hy, hha, hva = label_position(0.0, 0.0, HEALTHY_LABEL, ax)
    ax.annotate(
        "Healthy",
        xy=(0, 0),
        xytext=(hx, hy),
        textcoords="data",
        ha=hha,
        va=hva,
        fontsize=8.5,
        color=PALETTE[HEALTHY_LABEL],
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.12", fc=(1, 1, 1, 0.74), ec="none"),
        arrowprops=dict(arrowstyle="-", lw=0.65, color=PALETTE[HEALTHY_LABEL], alpha=0.55, shrinkA=1, shrinkB=6),
        path_effects=[pe.withStroke(linewidth=2.2, foreground="white", alpha=0.96)],
        zorder=6,
    )

    ax.set_xlabel("Cytotoxic score change")
    ax.set_ylabel("Checkpoint/exhaustion program score change")
    ax.set_title("CD8 T cytotoxic-checkpoint state direction", loc="left", fontsize=12.0, fontweight="bold", pad=4)
    ax.grid(color="#E2E2E2", lw=0.55)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.subplots_adjust(left=0.13, right=0.975, bottom=0.12, top=0.93)
    fig.savefig(FIG_C / f"{OUT_PREFIX_C}_centroidArrows_pub.pdf", transparent=True, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(FIG_C / f"{OUT_PREFIX_C}_centroidArrows_pub.png", dpi=430, transparent=True, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
def panel_c() -> None:
    setup_C()
    sample = load_sample_scores()
    plot_centroid_map(sample)
    print(f"Wrote {FIG_C / f'{OUT_PREFIX_C}_centroidArrows_pub.pdf'}")


if __name__ == "__main__":
    panel_a()
    panel_b()
    panel_c()
