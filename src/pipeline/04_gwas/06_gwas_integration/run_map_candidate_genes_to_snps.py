#!/usr/bin/env python
import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd

def parse_args():
    p = argparse.ArgumentParser(
        description="Map candidate trait-cell genes to the strongest MAGMA input SNPs in their gene windows."
    )
    p.add_argument("--gene-top", required=True)
    p.add_argument("--magma-manifest", required=True)
    p.add_argument("--annot", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--top-genes-per-pair", type=int, default=8)
    p.add_argument("--top-snps-per-gene", type=int, default=5)
    p.add_argument("--chunk-size", type=int, default=1_000_000)
    return p.parse_args()

def read_gene_snps(annot_path, needed_entrez):
    needed_entrez = set(str(x) for x in needed_entrez)
    gene_to_snps = {}
    gene_locus = {}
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

def magma_pval_path(genes_out):
    p = Path(genes_out)
    # For files named trait.genes.out, replace the suffix explicitly.
    if p.name.endswith(".genes.out"):
        return p.with_name(p.name.replace(".genes.out", ".magma.pval.tsv"))
    candidate = p.with_suffix("").with_suffix("")
    return candidate.with_suffix(".magma.pval.tsv")

def main():
    args = parse_args()
    top = pd.read_csv(args.gene_top, sep="\t", dtype={"entrez_id": str})
    manifest = pd.read_csv(args.magma_manifest, sep="\t").set_index("trait")

    selected = (
        top.sort_values(["trait", "cell_type", "rank_in_pair"])
        .groupby(["trait", "cell_type"], sort=False)
        .head(args.top_genes_per_pair)
        .copy()
    )
    gene_to_snps, gene_locus = read_gene_snps(args.annot, selected["entrez_id"].dropna().unique())
    selected = selected[selected["entrez_id"].astype(str).isin(gene_to_snps)].copy()

    out_parts = []
    for trait, sub_trait in selected.groupby("trait", sort=False):
        genes_out = manifest.loc[trait, "genes_out"]
        pval_path = magma_pval_path(genes_out)
        if not pval_path.exists():
            print(f"WARNING missing SNP p-value file for {trait}: {pval_path}")
            continue

        snp_to_gene = defaultdict(list)
        for entrez in sub_trait["entrez_id"].astype(str).unique():
            for snp in gene_to_snps.get(entrez, []):
                snp_to_gene[snp].append(entrez)
        if not snp_to_gene:
            continue

        hits = []
        use_snps = set(snp_to_gene)
        print(f"{trait}: scanning {pval_path} for {len(use_snps):,} candidate window SNPs")
        for chunk in pd.read_csv(pval_path, sep="\t", chunksize=args.chunk_size):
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
        snp_dt = (
            snp_dt.sort_values(["trait", "entrez_id", "snp_pvalue"])
            .groupby(["trait", "entrez_id"], sort=False)
            .head(args.top_snps_per_gene)
            .copy()
        )
        out_parts.append(snp_dt)

    if out_parts:
        snps = pd.concat(out_parts, ignore_index=True)
        meta_cols = [
            "priority",
            "module",
            "trait",
            "trait_label",
            "granularity",
            "cell_type",
            "method_context",
            "entrez_id",
            "gene_symbol",
            "gene_name",
            "rank_in_pair",
            "ZSTAT",
            "P",
            "specificity",
            "positive_contribution_fraction",
        ]
        meta = selected[meta_cols].drop_duplicates()
        snps = snps.merge(meta, on=["trait", "entrez_id"], how="left")
        snps["gene_locus_window"] = snps["entrez_id"].map(gene_locus)
        snps = snps.sort_values(["trait", "cell_type", "rank_in_pair", "snp_pvalue"])
    else:
        snps = pd.DataFrame()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    snps.to_csv(args.out, sep="\t", index=False)
    print(f"Wrote {args.out}: {snps.shape[0]} rows")

if __name__ == "__main__":
    main()
