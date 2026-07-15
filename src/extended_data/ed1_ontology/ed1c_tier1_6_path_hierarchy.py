#!/usr/bin/env python3

"""Plot path-preserving Tier1-6 hierarchy trees for HOCA anatomy metadata."""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import textwrap

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch

ROOT = Path(f"{HOCA_DATA}/h5ad/Figure1_QC/tier_hierarchy_review")
PATHS = ROOT / "hoca_tier1_6_paths.tsv"
TIERS = [f"tier_{i}" for i in range(1, 7)]
TIER_LABELS = [
    "Tier 1\nAtlas domain",
    "Tier 2\nCompartment",
    "Tier 3\nAnatomical region",
    "Tier 4\nTissue class",
    "Tier 5\nRefined unit",
    "Tier 6\nFine structure",
]
MISSING = {"Missing", "na", "nan", "", "None"}

ORDER_HINTS = {
    "tier_2": ["Oral Cavity", "Pharynx"],
    "tier_3": [
        "Oral Mucosa",
        "Oral Tongue (Ant 2/3)",
        "Tooth & Supporting Periodontium",
        "Salivary Glands",
        "Cranial Bones",
        "Soft Palate",
        "Posterior Tongue (Post 1/3)",
        "Pharyngeal Tongue (Post 1/3)",
        "Pharyngeal Mucosa",
        "Tonsils & Waldeyer's Ring",
        "Larynx",
        "Epiglottis",
    ],
    "tier_4": [
        "Keratinized (Masticatory)",
        "Non-Keratinized (Lining)",
        "Specialized (Masticatory + Lining)",
        "Taste Papillae",
        "Tooth",
        "Periodontium",
        "Major Salivary Glands",
        "Minor Salivary Glands",
        "Tonsils",
        "Mandible",
    ],
    "tier_5": [
        "Labial Mucosa",
        "Buccal Mucosa",
        "Gingival Mucosa",
        "Hard Palatal Mucosa",
        "Floor of Mouth Mucosa",
        "Lateral Tongue Mucosa",
        "Filiform Papillae",
        "Circumvallate Papillae",
        "Dental Pulp",
        "Periodontal Ligament (PDL)",
        "Alveolar Bone",
        "Alveolar Process of Mandible",
        "Maxilla",
        "Parotid Gland",
        "Submandibular Gland",
        "Labial Minor SGs",
        "Lingual Minor SGs",
        "Palatal Minor SGs",
        "Soft Palatal Mucosa",
        "Posterior Tongue Mucosa",
        "Oropharyngeal Mucosa",
        "Lower Laryngopharyngeal Mucosa",
        "Glottic Region (Vocal Fold) Mucosa",
        "Lingual Surface Mucosa",
        "Palatine Tonsil",
        "Tonsillar Mucosa",
    ],
    "tier_6": ["Rugae", "Attached Gingiva", "Gingival Margin", "Interdental Papilla"],
}

LEVEL_COLORS = {
    1: "#3F6173",
    2: "#5B9BA6",
    3: "#73A07B",
    4: "#C59B55",
    5: "#B86A6A",
    6: "#8C6AA8",
}
BRANCH_COLORS = {"Oral Cavity": "#4B9AA3", "Pharynx": "#B86A6A", "Mixed": "#8A8A8A"}

def canonical(value: object) -> str:
    text = str(value).strip()
    text = " ".join(text.split())
    return text

def is_missing(value: object) -> bool:
    return canonical(value) in MISSING

def order_key(labels: tuple[str, ...]) -> tuple:
    parts = []
    for idx, label in enumerate(labels, start=1):
        tier = f"tier_{idx}"
        hints = ORDER_HINTS.get(tier, [])
        try:
            rank = hints.index(label)
        except ValueError:
            rank = len(hints) + 100
        parts.append((rank, label))
    return tuple(parts)

@dataclass(frozen=True)
class Node:
    level: int
    labels: tuple[str, ...]

    @property
    def label(self) -> str:
        return self.labels[-1]

def resolved_rows(paths: pd.DataFrame, dataset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = paths.loc[paths["dataset"].eq(dataset)].copy()
    for col in TIERS:
        df[col] = df[col].map(canonical)
    required = df[TIERS[:5]].applymap(lambda x: not is_missing(x)).all(axis=1)
    shown = df.loc[required].copy()
    hidden = df.loc[~required].copy()
    shown["sort_key"] = shown.apply(lambda r: order_key(tuple(r[t] for t in TIERS if not is_missing(r[t]))), axis=1)
    shown = shown.sort_values("sort_key").drop(columns=["sort_key"])
    return shown, hidden

def build_tree(rows: pd.DataFrame):
    node_weight = defaultdict(float)
    children = defaultdict(set)
    terminal_nodes = []

    for row in rows.itertuples(index=False):
        labels = []
        for tier in TIERS:
            value = getattr(row, tier)
            if is_missing(value):
                break
            labels.append(value)
        prev = None
        for level, _ in enumerate(labels, start=1):
            node = Node(level=level, labels=tuple(labels[:level]))
            node_weight[node] += float(row.samples)
            if prev is not None:
                children[prev].add(node)
            prev = node
        if prev is not None:
            terminal_nodes.append((prev, float(row.samples), float(row.cells), tuple(labels)))

    terminal_nodes = sorted(terminal_nodes, key=lambda x: order_key(x[3]))
    return node_weight, children, terminal_nodes

def descendant_terminal_weight(node: Node, terminal_nodes: list[tuple[Node, float, float, tuple[str, ...]]]) -> float:
    prefix = node.labels
    return sum(w for terminal, w, _cells, labels in terminal_nodes if labels[: len(prefix)] == prefix)

def assign_positions(node_weight, terminal_nodes):
    y_terminal = {}
    n = len(terminal_nodes)
    y_values = np.linspace(0.92, 0.08, n) if n > 1 else np.array([0.5])
    for (terminal, _w, _cells, _labels), y in zip(terminal_nodes, y_values):
        y_terminal[terminal] = float(y)

    nodes = sorted(node_weight, key=lambda n: (-n.level, n.labels))
    y_pos = dict(y_terminal)
    for node in nodes:
        if node in y_pos:
            continue
        desc = []
        weights = []
        for terminal, w, _cells, labels in terminal_nodes:
            if labels[: len(node.labels)] == node.labels:
                desc.append(y_terminal[terminal])
                weights.append(max(w, 1.0))
        y_pos[node] = float(np.average(desc, weights=weights)) if desc else 0.5
    return y_pos

def branch_color(node: Node) -> str:
    if len(node.labels) >= 2:
        return BRANCH_COLORS.get(node.labels[1], BRANCH_COLORS["Mixed"])
    return LEVEL_COLORS.get(node.level, "#777777")

def edge_width(weight: float, max_weight: float) -> float:
    if max_weight <= 0:
        return 0.5
    return 0.35 + 5.2 * np.sqrt(weight / max_weight)

def curved_edge(ax, x0, y0, x1, y1, color, lw, alpha=0.33):
    dx = x1 - x0
    verts = [(x0, y0), (x0 + 0.48 * dx, y0), (x1 - 0.48 * dx, y1), (x1, y1)]
    codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4]
    patch = PathPatch(
        MplPath(verts, codes),
        facecolor="none",
        edgecolor=color,
        lw=lw,
        alpha=alpha,
        capstyle="round",
        zorder=1,
    )
    ax.add_patch(patch)

def wrap_label(label: str, width: int = 20) -> str:
    if len(label) <= width:
        return label
    return "\n".join(textwrap.wrap(label, width=width, break_long_words=False))

def draw_dataset(paths: pd.DataFrame, dataset: str, out_stem: str, title: str) -> None:
    shown, hidden = resolved_rows(paths, dataset)
    node_weight, children, terminal_nodes = build_tree(shown)
    y_pos = assign_positions(node_weight, terminal_nodes)
    max_edge_weight = max(node_weight.values()) if node_weight else 1

    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "DejaVu Sans",
            "axes.linewidth": 0.7,
        }
    )
    fig_h = max(9.5, 0.36 * max(len(terminal_nodes), 24))
    fig, ax = plt.subplots(figsize=(17.8, fig_h))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0.02, 0.995)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    x_coords = [0.055, 0.220, 0.385, 0.550, 0.715, 0.865]
    x_pos = {level: x_coords[level - 1] for level in range(1, 7)}
    for level, label in enumerate(TIER_LABELS, start=1):
        ax.text(
            x_pos[level],
            0.985,
            label,
            ha="center",
            va="top",
            fontsize=11,
            fontweight="bold",
            color="#2B2B2B",
        )
        ax.axvline(x_pos[level], ymin=0.045, ymax=0.94, color="#E7E7E7", lw=0.7, zorder=0)

    # Edges first.
    for pnode, child_nodes in children.items():
        for cnode in sorted(child_nodes, key=lambda n: y_pos[n]):
            weight = descendant_terminal_weight(cnode, terminal_nodes)
            curved_edge(
                ax,
                x_pos[pnode.level] + 0.018,
                y_pos[pnode],
                x_pos[cnode.level] - 0.018,
                y_pos[cnode],
                color=branch_color(cnode),
                lw=edge_width(weight, max_edge_weight),
                alpha=0.30,
            )

    # Nodes and labels.
    for node in sorted(node_weight, key=lambda n: (n.level, y_pos[n])):
        x, y = x_pos[node.level], y_pos[node]
        color = branch_color(node) if node.level >= 2 else LEVEL_COLORS[node.level]
        samples = int(round(node_weight[node]))
        label = wrap_label(node.label, width=24 if node.level < 5 else 22)
        text = f"{label}\n{samples} samples"
        ax.scatter(
            [x],
            [y],
            s=36 + 18 * np.sqrt(max(samples, 1)),
            color=color,
            edgecolor="#2F2F2F",
            linewidth=0.55,
            zorder=3,
        )
        tx = x + 0.012
        ax.text(
            tx,
            y,
            text,
            ha="left",
            va="center",
            fontsize=7.2 if node.level >= 5 else 7.5,
            color="#242424",
            linespacing=0.93,
            bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.06", fc="white", ec=color, lw=0.65, alpha=0.93),
            zorder=4,
        )

    ax.text(
        0.02,
        1.035,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=15,
        fontweight="bold",
    )
    ax.text(
        0.02,
        1.005,
        f"Path-preserving Tier1-6 tree; {len(shown)} resolved terminal paths shown; "
        f"{len(hidden)} paths with unresolved Tier3-5 metadata omitted from the schematic.",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.5,
        color="#4A4A4A",
    )

    # Legend.
    legend_y = 0.035
    for i, (name, color) in enumerate([("Oral Cavity branch", BRANCH_COLORS["Oral Cavity"]), ("Pharynx branch", BRANCH_COLORS["Pharynx"])]):
        ax.scatter([0.045 + i * 0.17], [legend_y], s=70, color=color, edgecolor="#333333", lw=0.5)
        ax.text(0.057 + i * 0.17, legend_y, name, va="center", fontsize=8.5)
    for j, samples in enumerate([5, 25, 75]):
        x0 = 0.42 + j * 0.11
        curved_edge(ax, x0, legend_y, x0 + 0.055, legend_y, "#777777", edge_width(samples, max_edge_weight), alpha=0.42)
        ax.text(x0 + 0.062, legend_y, f"{samples} samples", va="center", fontsize=8.1)

    fig.subplots_adjust(left=0.025, right=0.99, top=0.92, bottom=0.06)
    out_pdf = ROOT / f"{out_stem}.pdf"
    out_png = ROOT / f"{out_stem}.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=360)
    plt.close(fig)
    print(f"Wrote {out_pdf}")
    print(f"Wrote {out_png}")

    write_outline(shown, hidden, dataset, out_stem)

def write_outline(shown: pd.DataFrame, hidden: pd.DataFrame, dataset: str, out_stem: str) -> None:
    lines = [f"# {dataset} Tier1-6 resolved hierarchy outline\n\n"]
    for row in shown.itertuples(index=False):
        labels = [getattr(row, tier) for tier in TIERS if not is_missing(getattr(row, tier))]
        lines.append(f"- {' > '.join(labels)}  ({int(row.samples)} samples; {int(row.cells)} cells)\n")
    if len(hidden):
        lines.append("\n## Omitted unresolved paths\n\n")
        for row in hidden.itertuples(index=False):
            labels = [getattr(row, tier) for tier in TIERS]
            lines.append(f"- {' > '.join(labels)}  ({int(row.samples)} samples; {int(row.cells)} cells)\n")
    out = ROOT / f"{out_stem}_outline.md"
    out.write_text("".join(lines), encoding="utf-8")
    print(f"Wrote {out}")

def main() -> None:
    paths = pd.read_csv(PATHS, sep="\t")
    draw_dataset(
        paths,
        "joint_full",
        "HOCA_Tier1_6_path_hierarchy_joint_full",
        "HOCA anatomical tissue ontology across healthy and disease datasets",
    )
    draw_dataset(
        paths,
        "healthy_ref",
        "HOCA_Tier1_6_path_hierarchy_healthy_ref",
        "HOCA anatomical tissue ontology in the healthy reference",
    )

if __name__ == "__main__":
    main()
