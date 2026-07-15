#!/usr/bin/env python
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Build celltype_level3-level scDRS-aligned trait-cell-gene-SNP prioritization. "
            "Genes are restricted to the same scDRS gene sets used for scoring; "
            "within each selected celltype_level3 cell type they are ranked by scDRS gene weight, "
            "cell-type specificity, and MAGMA gene support."
        )
    )
    p.add_argument("--pairs", required=True)
    p.add_argument("--magma-manifest", required=True)
    p.add_argument("--mapping", required=True)
    p.add_argument("--sscore-c3", required=True)
    p.add_argument("--scdrs-c3-dir", required=True)
    p.add_argument("--gs-dir", required=True)
    p.add_argument("--annot", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--fig-dir", required=True)
    p.add_argument("--top-genes", type=int, default=25)
    p.add_argument("--top-genes-plot", type=int, default=6)
    p.add_argument("--top-genes-network", type=int, default=3)
    p.add_argument("--top-snps-per-gene", type=int, default=3)
    p.add_argument("--chunk-size", type=int, default=1_000_000)
    return p.parse_args()

def rank01(values: pd.Series, ascending: bool = True) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce")
    if values.notna().sum() <= 1:
        return pd.Series(np.ones(len(values)), index=values.index)
    ranks = values.rank(method="average", ascending=ascending, na_option="bottom")
    return (ranks - 1) / (len(values) - 1)

def short_trait(trait: str) -> str:
    repl = {
        "lichen_planus": "Lichen",
        "mouth_ulcers": "Ulcers",
        "sjogren_sicca": "Sjogren",
        "pemphigoid": "Pemphigoid",
        "oral_microbiome_composition": "Oral microbe",
        "glide_dfss_eur": "DFSS",
        "ukb_toothache_raw": "Toothache",
        "periodontal_disease_eas": "Periodontal EAS",
    }
    return repl.get(trait, trait)

def pair_label(row: pd.Series) -> str:
    trait_label = row.get("trait_label", short_trait(row["trait"]))
    return f"{trait_label}\n{row['cell_type']}"

def pair_id(row: pd.Series) -> str:
    return f"{row['trait']}|{row['cell_type']}"

def parse_gs(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    if "GENESET" not in df.columns or df.empty:
        raise ValueError(f"Invalid scDRS .gs file: {path}")
    entries = str(df.iloc[0]["GENESET"]).split(",")
    rows = []
    for entry in entries:
        entry = entry.strip()
        if not entry:
            continue
        if ":" in entry:
            gene, weight = entry.rsplit(":", 1)
        else:
            gene, weight = entry, 1.0
        try:
            weight = float(weight)
        except ValueError:
            weight = 1.0
        rows.append({"gene_symbol": gene, "scdrs_gene_weight": weight})
    out = pd.DataFrame(rows).drop_duplicates("gene_symbol")
    return out

def read_sscore(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    return df.rename(columns={df.columns[0]: "gene_symbol"})

def load_magma(path: Path, mapping: pd.DataFrame) -> pd.DataFrame:
    magma = pd.read_csv(path, sep=r"\s+", dtype={"GENE": str})
    magma = magma.rename(columns={"GENE": "entrez_id"})
    magma = magma.merge(mapping, on="entrez_id", how="left")
    magma = magma.dropna(subset=["gene_symbol", "ZSTAT", "P"]).copy()
    magma["ZSTAT"] = pd.to_numeric(magma["ZSTAT"], errors="coerce")
    magma["P"] = pd.to_numeric(magma["P"], errors="coerce")
    magma = magma.dropna(subset=["ZSTAT", "P"])
    magma["magma_neglog10p"] = -np.log10(np.maximum(magma["P"], np.finfo(float).tiny))
    return magma.drop_duplicates(["entrez_id", "gene_symbol"])

def read_scdrs_group(scdrs_c3_dir: Path, trait: str, cell_type: str) -> dict:
    path = scdrs_c3_dir / f"{trait}.scdrs_group.celltype_level3"
    if not path.exists():
        return {}
    df = pd.read_csv(path, sep="\t")
    hit = df[df["group"].astype(str).eq(str(cell_type))]
    if hit.empty:
        return {}
    row = hit.iloc[0]
    keep = ["n_cell", "assoc_mcp", "assoc_mcz", "hetero_mcp", "hetero_mcz", "n_fdr_0.05", "n_fdr_0.1", "n_fdr_0.2"]
    return {f"scdrs_{k}": row[k] for k in keep if k in row.index}

def compute_pair_contribution(
    pair: pd.Series,
    manifest: pd.DataFrame,
    mapping: pd.DataFrame,
    sscore: pd.DataFrame,
    scdrs_c3_dir: Path,
    gs_dir: Path,
) -> pd.DataFrame:
    trait = pair["trait"]
    cell_type = pair["cell_type"]
    if cell_type not in sscore.columns:
        raise ValueError(f"celltype_level3 cell type not found in specificity matrix: {cell_type}")

    gs = parse_gs(gs_dir / f"{trait}.gs")
    magma = load_magma(Path(manifest.loc[trait, "genes_out"]), mapping)

    spec = sscore[["gene_symbol", cell_type]].copy()
    spec = spec.rename(columns={cell_type: "c3_specificity"})
    spec["c3_specificity"] = pd.to_numeric(spec["c3_specificity"], errors="coerce")
    spec["c3_specificity_percentile_all_genes"] = rank01(spec["c3_specificity"], ascending=True)

    dt = gs.merge(magma, on="gene_symbol", how="inner").merge(spec, on="gene_symbol", how="inner")
    dt = dt.dropna(subset=["c3_specificity", "P", "ZSTAT"]).copy()
    dt["magma_neglog10p_percentile_in_scdrs_genes"] = rank01(dt["magma_neglog10p"], ascending=True)

    # Genes are ranked by scDRS gene weight x celltype_level3 specificity x MAGMA gene support.
    dt["scdrs_aligned_c3_gene_priority"] = (
        dt["scdrs_gene_weight"].clip(lower=0)
        * dt["c3_specificity_percentile_all_genes"].clip(lower=0)
        * dt["magma_neglog10p_percentile_in_scdrs_genes"].clip(lower=0)
    )
    total = float(dt["scdrs_aligned_c3_gene_priority"].sum())
    dt["scdrs_aligned_priority_fraction"] = 0.0 if total <= 0 else dt["scdrs_aligned_c3_gene_priority"] / total

    for col in pair.index:
        dt[col] = pair[col]
    dt["pair_id"] = pair_id(pair)
    dt["pair_label"] = pair_label(pair)
    dt["method_context"] = "scDRS_aligned_C3"
    for key, value in read_scdrs_group(scdrs_c3_dir, trait, cell_type).items():
        dt[key] = value

    dt = dt.sort_values(
        [
            "scdrs_aligned_c3_gene_priority",
            "c3_specificity_percentile_all_genes",
            "magma_neglog10p",
        ],
        ascending=[False, False, False],
    ).copy()
    dt["rank_in_pair"] = np.arange(1, len(dt) + 1)
    return dt

def magma_pval_path(genes_out: str) -> Path:
    p = Path(genes_out)
    if p.name.endswith(".genes.out"):
        stem = p.name.replace(".genes.out", "")
        candidates = [
            p.with_name(f"{stem}.magma.pval.tsv"),
            p.with_name(f"{stem}.mapped.fixedN.magma.pval.tsv"),
            p.with_name(f"{stem}.fixedN.magma.pval.tsv"),
            p.with_name(f"{stem}.observedN.magma.pval.tsv"),
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return candidates[0]
    candidate = p.with_suffix(".magma.pval.tsv")
    return candidate

def read_gene_snps(annot_path: Path, needed_entrez: set[str]) -> tuple[dict[str, list[str]], dict[str, str]]:
    gene_to_snps: dict[str, list[str]] = {}
    gene_locus: dict[str, str] = {}
    with open(annot_path) as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            entrez = parts[0]
            if entrez not in needed_entrez:
                continue
            gene_locus[entrez] = parts[1]
            gene_to_snps[entrez] = parts[2:]
    return gene_to_snps, gene_locus

def map_candidate_snps(
    top: pd.DataFrame,
    manifest: pd.DataFrame,
    annot: Path,
    top_snps_per_gene: int,
    chunk_size: int,
) -> pd.DataFrame:
    needed_entrez = set(top["entrez_id"].dropna().astype(str))
    gene_to_snps, gene_locus = read_gene_snps(annot, needed_entrez)
    selected = top[top["entrez_id"].astype(str).isin(gene_to_snps)].copy()
    if selected.empty:
        return pd.DataFrame()

    out_parts = []
    for trait, sub_trait in selected.groupby("trait", sort=False):
        pval_path = magma_pval_path(manifest.loc[trait, "genes_out"])
        if not pval_path.exists():
            print(f"WARNING missing SNP p-value file for {trait}: {pval_path}")
            continue

        snp_to_gene: dict[str, list[str]] = defaultdict(list)
        for entrez in sub_trait["entrez_id"].dropna().astype(str).unique():
            for snp in gene_to_snps.get(entrez, []):
                snp_to_gene[snp].append(entrez)
        use_snps = set(snp_to_gene)
        if not use_snps:
            continue

        print(f"{trait}: scanning {pval_path} for {len(use_snps):,} SNPs in candidate gene windows")
        hits = []
        for chunk in pd.read_csv(pval_path, sep="\t", chunksize=chunk_size):
            chunk = chunk[chunk["SNP"].isin(use_snps)].copy()
            if len(chunk):
                hits.append(chunk)
        if not hits:
            continue

        pvals = pd.concat(hits, ignore_index=True)
        expanded = []
        for _, snp_row in pvals.iterrows():
            for entrez in snp_to_gene.get(snp_row["SNP"], []):
                expanded.append(
                    {
                        "trait": trait,
                        "entrez_id": entrez,
                        "SNP": snp_row["SNP"],
                        "snp_pvalue": snp_row["P"],
                        "snp_N": snp_row.get("N", pd.NA),
                    }
                )
        snp_dt = pd.DataFrame(expanded)
        snp_dt["snp_pvalue"] = pd.to_numeric(snp_dt["snp_pvalue"], errors="coerce")
        snp_dt = snp_dt.dropna(subset=["snp_pvalue"])
        meta_cols = [
            "priority",
            "module",
            "trait",
            "trait_label",
            "cell_type",
            "cell_label",
            "pair_id",
            "pair_label",
            "entrez_id",
            "gene_symbol",
            "gene_name",
            "rank_in_pair",
            "scdrs_aligned_c3_gene_priority",
            "scdrs_aligned_priority_fraction",
            "magma_neglog10p",
            "ZSTAT",
            "P",
            "c3_specificity",
            "c3_specificity_percentile_all_genes",
        ]
        snp_dt = snp_dt.merge(selected[meta_cols].drop_duplicates(), on=["trait", "entrez_id"], how="left")
        snp_dt["gene_locus_window"] = snp_dt["entrez_id"].astype(str).map(gene_locus)
        snp_dt = (
            snp_dt.sort_values(["trait", "pair_id", "rank_in_pair", "snp_pvalue"])
            .groupby(["trait", "pair_id", "entrez_id"], sort=False)
            .head(top_snps_per_gene)
            .copy()
        )
        out_parts.append(snp_dt)

    if not out_parts:
        return pd.DataFrame()
    return pd.concat(out_parts, ignore_index=True).sort_values(["pair_id", "rank_in_pair", "snp_pvalue"])

def plot_gene_dotplot(gene_top: pd.DataFrame, pairs: pd.DataFrame, out: Path, top_n: int) -> None:
    pair_order = [pair_id(row) for _, row in pairs.iterrows()]
    parts = []
    for pid in pair_order:
        parts.append(gene_top[gene_top["pair_id"].eq(pid)].head(top_n))
    plot_df = pd.concat(parts, ignore_index=True)
    pair_labels = {pair_id(row): pair_label(row) for _, row in pairs.iterrows()}
    plot_df["pair_display"] = plot_df["pair_id"].map(pair_labels)

    gene_order = (
        plot_df.groupby("gene_symbol")["scdrs_aligned_c3_gene_priority"]
        .max()
        .sort_values(ascending=True)
        .index.tolist()
    )
    pair_display_order = [pair_labels[pid] for pid in pair_order if pid in set(plot_df["pair_id"])]

    gene_pos = {gene: i for i, gene in enumerate(gene_order)}
    pair_pos = {label: i for i, label in enumerate(pair_display_order)}

    sns.set_theme(style="whitegrid", font_scale=0.72)
    fig, ax = plt.subplots(figsize=(max(8.2, len(pair_display_order) * 0.72), max(6.5, len(gene_order) * 0.18)))
    scatter = ax.scatter(
        plot_df["pair_display"].map(pair_pos),
        plot_df["gene_symbol"].map(gene_pos),
        s=35 + 420 * (plot_df["scdrs_aligned_priority_fraction"].clip(upper=0.045) / 0.045),
        c=plot_df["magma_neglog10p"].clip(upper=8),
        cmap="YlOrRd",
        edgecolor="#1F1F1F",
        linewidth=0.28,
    )
    ax.set_xticks(range(len(pair_display_order)))
    ax.set_xticklabels(pair_display_order, rotation=50, ha="right")
    ax.set_yticks(range(len(gene_order)))
    ax.set_yticklabels(gene_order)
    ax.set_xlabel("Disease / trait x celltype_level3 risk cell")
    ax.set_ylabel("scDRS gene-set genes")
    ax.set_title("celltype_level3 scDRS-aligned candidate gene priorities")
    cbar = fig.colorbar(scatter, ax=ax, pad=0.01)
    cbar.set_label("MAGMA gene -log10(P), capped at 8")
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=300)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)

def format_pvalue(p: float | str | None) -> str:
    try:
        value = float(p)
    except (TypeError, ValueError):
        return "NA"
    if not np.isfinite(value):
        return "NA"
    if value < 1e-3:
        return f"{value:.1e}"
    return f"{value:.3g}"

def plot_gene_snp_network(gene_top: pd.DataFrame, snps: pd.DataFrame, pairs: pd.DataFrame, out: Path, top_n: int) -> pd.DataFrame:
    best_snp = pd.DataFrame()
    if not snps.empty:
        best_snp = (
            snps.sort_values(["pair_id", "rank_in_pair", "snp_pvalue"])
            .groupby(["pair_id", "entrez_id"], sort=False)
            .head(1)
            .copy()
        )

    rows = []
    for _, pair in pairs.iterrows():
        pid = pair_id(pair)
        sub = gene_top[gene_top["pair_id"].eq(pid)].head(top_n).copy()
        for _, gene in sub.iterrows():
            hit = best_snp[
                best_snp["pair_id"].eq(pid)
                & best_snp["entrez_id"].astype(str).eq(str(gene["entrez_id"]))
            ]
            if hit.empty:
                snp = "no SNP mapped"
                snp_p = np.nan
            else:
                snp = str(hit.iloc[0]["SNP"])
                snp_p = hit.iloc[0]["snp_pvalue"]
            rows.append(
                {
                    "pair_id": pid,
                    "pair_label": pair_label(pair),
                    "gene_symbol": gene["gene_symbol"],
                    "entrez_id": gene["entrez_id"],
                    "rank_in_pair": gene["rank_in_pair"],
                    "priority_fraction": gene["scdrs_aligned_priority_fraction"],
                    "magma_neglog10p": gene["magma_neglog10p"],
                    "SNP": snp,
                    "snp_pvalue": snp_p,
                }
            )
    net = pd.DataFrame(rows)
    if net.empty:
        return net

    sns.set_theme(style="white", font_scale=0.74)
    height = max(5.5, len(net) * 0.23)
    fig, ax = plt.subplots(figsize=(8.4, height))
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.8, len(net) + 1.0)
    ax.axis("off")

    colors = sns.color_palette("tab10", n_colors=max(3, pairs["module"].nunique()))
    module_color = dict(zip(pairs["module"].drop_duplicates(), colors))
    pair_to_module = {pair_id(row): row["module"] for _, row in pairs.iterrows()}

    y_positions = np.arange(len(net))[::-1]
    for y, (_, row) in zip(y_positions, net.iterrows()):
        module = pair_to_module.get(row["pair_id"], "main")
        color = module_color.get(module, "#444444")
        lw = 0.6 + 5.0 * min(float(row["priority_fraction"]) / 0.035, 1.0)
        ax.plot([0.14, 0.43], [y, y], color=color, linewidth=lw, alpha=0.58, solid_capstyle="round")
        ax.plot([0.56, 0.80], [y, y], color="#555555", linewidth=max(0.5, lw * 0.55), alpha=0.50, solid_capstyle="round")
        ax.scatter([0.14], [y], s=25, color=color, edgecolor="black", linewidth=0.2, zorder=3)
        ax.scatter([0.50], [y], s=42 + 220 * min(float(row["priority_fraction"]) / 0.035, 1.0), color="#D95F02", edgecolor="black", linewidth=0.25, zorder=3)
        ax.scatter([0.82], [y], s=24, color="#7570B3", edgecolor="black", linewidth=0.2, zorder=3)
        ax.text(0.48, y, str(row["gene_symbol"]), va="center", ha="right", fontsize=7.3)
        ax.text(0.84, y, f"{row['SNP']}  P={format_pvalue(row['snp_pvalue'])}", va="center", ha="left", fontsize=6.4)

    for pid, sub in net.assign(y=y_positions).groupby("pair_id", sort=False):
        y_mid = float(sub["y"].mean())
        ax.text(0.02, y_mid, sub["pair_label"].iloc[0], va="center", ha="left", fontsize=7.2, fontweight="bold")

    header_y = len(net) + 0.35
    ax.text(0.02, header_y, "Trait x celltype_level3 cell", ha="left", va="bottom", fontsize=8, fontweight="bold")
    ax.text(0.48, header_y, "Gene", ha="right", va="bottom", fontsize=8, fontweight="bold")
    ax.text(0.84, header_y, "Top SNP in MAGMA gene window", ha="left", va="bottom", fontsize=8, fontweight="bold")
    ax.set_title("scDRS-aligned celltype_level3 trait-cell-gene-SNP links", fontsize=10, pad=18)
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=300)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    return net

def plot_compact_snp_table(link_top: pd.DataFrame, out: Path) -> None:
    if link_top.empty:
        return
    table_df = link_top.copy()
    table_df["Gene -> SNP"] = table_df["gene_symbol"].astype(str) + " -> " + table_df["SNP"].astype(str)
    table_df["SNP P"] = table_df["snp_pvalue"].map(format_pvalue)
    table_df["MAGMA -log10P"] = table_df["magma_neglog10p"].map(lambda x: f"{float(x):.2f}")
    display = table_df[["pair_label", "Gene -> SNP", "SNP P", "MAGMA -log10P"]].head(30)

    sns.set_theme(style="white", font_scale=0.72)
    fig, ax = plt.subplots(figsize=(8.6, max(4.5, 0.28 * len(display))))
    ax.axis("off")
    tbl = ax.table(
        cellText=display.values,
        colLabels=["Trait x celltype_level3 cell", "Gene -> SNP", "SNP P", "MAGMA -log10P"],
        loc="center",
        cellLoc="left",
        colLoc="left",
        colWidths=[0.28, 0.34, 0.18, 0.20],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(6.5)
    tbl.scale(1, 1.25)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#333333")
        cell.set_linewidth(0.25)
        if r == 0:
            cell.set_facecolor("#E6E6E6")
            cell.set_text_props(weight="bold")
    ax.set_title("Top celltype_level3 scDRS-aligned gene-SNP candidates", fontsize=10, pad=10)
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=300)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)

def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    fig_dir = Path(args.fig_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    pairs = pd.read_csv(args.pairs, sep="\t")
    pairs["pair_id"] = pairs.apply(pair_id, axis=1)
    pairs["pair_label"] = pairs.apply(pair_label, axis=1)
    manifest = pd.read_csv(args.magma_manifest, sep="\t").set_index("trait")
    mapping = pd.read_csv(args.mapping, sep="\t", dtype={"entrez_id": str})
    sscore = read_sscore(Path(args.sscore_c3))

    all_parts = []
    summary_rows = []
    for _, pair in pairs.iterrows():
        print(f"Computing celltype_level3 gene priorities: {pair['trait']} x {pair['cell_type']}")
        dt = compute_pair_contribution(
            pair=pair,
            manifest=manifest,
            mapping=mapping,
            sscore=sscore,
            scdrs_c3_dir=Path(args.scdrs_c3_dir),
            gs_dir=Path(args.gs_dir),
        )
        all_parts.append(dt)
        top_genes = ", ".join(dt.head(8)["gene_symbol"].astype(str))
        summary = {
            "priority": pair["priority"],
            "module": pair["module"],
            "trait": pair["trait"],
            "trait_label": pair["trait_label"],
            "cell_type": pair["cell_type"],
            "pair_id": pair["pair_id"],
            "pair_label": pair["pair_label"],
            "method_context": "scDRS_aligned_C3",
            "n_scdrs_genes_with_magma_and_specificity": len(dt),
            "top_genes": top_genes,
        }
        group_stat_cols = [
            "scdrs_n_cell",
            "scdrs_assoc_mcp",
            "scdrs_assoc_mcz",
            "scdrs_hetero_mcp",
            "scdrs_hetero_mcz",
            "scdrs_n_fdr_0.05",
            "scdrs_n_fdr_0.1",
            "scdrs_n_fdr_0.2",
        ]
        for col in [c for c in group_stat_cols if c in dt.columns]:
            summary[col] = dt[col].iloc[0]
        summary_rows.append(summary)

    all_dt = pd.concat(all_parts, ignore_index=True)
    top_dt = all_dt[all_dt["rank_in_pair"] <= args.top_genes].copy()
    summary = pd.DataFrame(summary_rows)

    all_path = out_dir / "scdrs_c3_focus_gene_contributions.all.tsv.gz"
    top_path = out_dir / "scdrs_c3_focus_gene_contributions.top.tsv"
    summary_path = out_dir / "scdrs_c3_focus_pair_summary.tsv"
    all_dt.to_csv(all_path, sep="\t", index=False)
    top_dt.to_csv(top_path, sep="\t", index=False)
    summary.to_csv(summary_path, sep="\t", index=False)

    snps = map_candidate_snps(
        top=top_dt,
        manifest=manifest,
        annot=Path(args.annot),
        top_snps_per_gene=args.top_snps_per_gene,
        chunk_size=args.chunk_size,
    )
    snp_path = out_dir / "scdrs_c3_focus_candidate_gene_top_snps.tsv"
    snps.to_csv(snp_path, sep="\t", index=False)

    plot_gene_dotplot(
        gene_top=top_dt,
        pairs=pairs,
        out=fig_dir / "scdrs_C3_gene_cell_priority_dotplot",
        top_n=args.top_genes_plot,
    )
    link_top = plot_gene_snp_network(
        gene_top=top_dt,
        snps=snps,
        pairs=pairs,
        out=fig_dir / "scdrs_C3_gene_snp_link_network",
        top_n=args.top_genes_network,
    )
    link_path = out_dir / "scdrs_c3_focus_gene_snp_links.top_network.tsv"
    link_top.to_csv(link_path, sep="\t", index=False)
    plot_compact_snp_table(link_top, fig_dir / "scdrs_C3_gene_snp_link_table")

    print(f"Wrote {all_path} ({all_dt.shape[0]} rows)")
    print(f"Wrote {top_path} ({top_dt.shape[0]} rows)")
    print(f"Wrote {summary_path} ({summary.shape[0]} rows)")
    print(f"Wrote {snp_path} ({snps.shape[0]} rows)")
    print(f"Wrote {link_path} ({link_top.shape[0]} rows)")

if __name__ == "__main__":
    main()
