#!/usr/bin/env python3
"""Batch-convert OpenGWAS VCFs to MAGMA gene p-values and a multi-trait scDRS input.

Pipeline
--------
1. Read a manifest TSV.
2. Create a single MAGMA SNP->gene annotation file if needed.
3. For each trait:
   a. Extract rsID and LP from the GWAS-VCF using bcftools.
   b. Convert LP (-log10 P) to a MAGMA p-value table with columns SNP, P, N.
   c. Run MAGMA gene analysis.
   d. Convert MAGMA genes.out from Entrez IDs to gene symbols.
4. Merge all per-trait gene p-value tables into one multi-trait file for `scdrs munge-gs`.

Notes
-----
- The GWAS VCF is assumed to contain the LP field (OpenGWAS GWAS-VCF convention).
- MAGMA expects total sample size N for case-control traits when using p-values.
- The merged table defaults to the intersection of genes across all traits,
  because scDRS expects numeric trait columns in pval_file.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
from collections import OrderedDict
from dataclasses import dataclass
from decimal import Decimal, getcontext
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

getcontext().prec = 80

@dataclass
class TraitRow:
    trait_id: str
    trait_name: str
    n_total: int

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, help="Trait manifest TSV")
    p.add_argument(
        "--vcf-root",
        required=True,
        help="Root directory with one subdir per trait_name, each containing the trait's GWAS-VCF files",
    )
    p.add_argument(
        "--magma-dir",
        required=True,
        help="Directory containing magma, NCBI37.3.gene.loc, and g1000_eur.{bed,bim,fam}",
    )
    p.add_argument("--outdir", required=True, help="Output directory")
    p.add_argument(
        "--only-use-in-scdrs",
        action="store_true",
        help="Only process rows where use_in_scdrs == 1",
    )
    p.add_argument(
        "--trait-ids",
        default="",
        help="Comma-separated trait_id values to keep",
    )
    p.add_argument(
        "--trait-names",
        default="",
        help="Comma-separated trait_name values to keep",
    )
    p.add_argument(
        "--merge-mode",
        choices=["intersection", "union"],
        default="intersection",
        help="How to merge gene tables across traits (default: intersection)",
    )
    p.add_argument(
        "--window-kb",
        default="10,10",
        help="MAGMA annotation window in kb as left,right (default: 10,10)",
    )
    p.add_argument(
        "--bcftools",
        default="bcftools",
        help="Path to bcftools (default: bcftools from PATH)",
    )
    p.add_argument(
        "--magma-bin",
        default="",
        help="Optional explicit path to MAGMA binary; defaults to <magma-dir>/magma",
    )
    p.add_argument(
        "--force-annotate",
        action="store_true",
        help="Recreate the step1 MAGMA gene annotation even if it already exists",
    )
    return p.parse_args()

def normalize_bool(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "t", "yes", "y"}

def read_manifest(
    path: Path,
    only_use_in_scdrs: bool,
    trait_ids: Sequence[str],
    trait_names: Sequence[str],
) -> List[TraitRow]:
    keep_ids = {x for x in trait_ids if x}
    keep_names = {x for x in trait_names if x}
    out: List[TraitRow] = []
    with path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        required = {"trait_id", "trait_name", "n_total"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Manifest missing required columns: {sorted(missing)}")
        for row in reader:
            if only_use_in_scdrs and not normalize_bool(row.get("use_in_scdrs", "0")):
                continue
            if keep_ids and row["trait_id"] not in keep_ids:
                continue
            if keep_names and row["trait_name"] not in keep_names:
                continue
            n_total_raw = row.get("n_total", "").strip()
            if not n_total_raw or n_total_raw.upper() == "NA":
                raise ValueError(f"Trait {row['trait_id']} is missing n_total")
            out.append(
                TraitRow(
                    trait_id=row["trait_id"],
                    trait_name=row["trait_name"],
                    n_total=int(float(n_total_raw)),
                )
            )
    return out

def require_executable(path_or_name: str) -> str:
    resolved = shutil.which(path_or_name)
    if resolved:
        return resolved
    p = Path(path_or_name)
    if p.exists() and p.is_file():
        return str(p)
    raise FileNotFoundError(f"Executable not found: {path_or_name}")

def run(cmd: Sequence[str], stdout_path: Optional[Path] = None) -> None:
    print("+", " ".join(str(x) for x in cmd))
    if stdout_path is None:
        subprocess.run(cmd, check=True)
        return
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    with stdout_path.open("w", encoding="utf-8") as fh:
        subprocess.run(cmd, check=True, stdout=fh)

def prepare_magma_annotation(magma_bin: str, magma_dir: Path, outdir: Path, window_kb: str, force: bool) -> Path:
    gene_loc = magma_dir / "NCBI37.3.gene.loc"
    g1000_bim = magma_dir / "g1000_eur.bim"
    annot_prefix = outdir / "step1" / "step1"
    annot_file = annot_prefix.with_suffix(".genes.annot")
    if annot_file.exists() and not force:
        return annot_file
    annot_prefix.parent.mkdir(parents=True, exist_ok=True)
    run(
        [
            magma_bin,
            "--annotate",
            f"window={window_kb}",
            "--snp-loc",
            str(g1000_bim),
            "--gene-loc",
            str(gene_loc),
            "--out",
            str(annot_prefix),
        ]
    )
    if not annot_file.exists():
        raise FileNotFoundError(f"Expected MAGMA annotation not found: {annot_file}")
    return annot_file

def find_vcf(vcf_root: Path, trait: TraitRow) -> Path:
    candidates = [
        vcf_root / trait.trait_name / f"{trait.trait_id}.vcf.gz",
        vcf_root / trait.trait_name / f"{trait.trait_name}.vcf.gz",
        vcf_root / f"{trait.trait_id}.vcf.gz",
        vcf_root / f"{trait.trait_name}.vcf.gz",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"VCF not found for {trait.trait_id} under {vcf_root}")

def decimal_to_sci(dec: Decimal, digits: int = 3) -> str:
    return f"{dec:.{digits}E}"

def convert_lp_to_magma_pval(infile: Path, outfile: Path, n_total: int) -> int:
    written = 0
    seen: Dict[str, Decimal] = {}
    with infile.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                continue
            snp, lp = parts
            if snp in {"", "."} or lp in {"", "."}:
                continue
            try:
                lp_dec = Decimal(lp)
            except Exception:
                continue
            # Keep the most significant instance if a SNP appears multiple times.
            prev = seen.get(snp)
            if prev is None or lp_dec > prev:
                seen[snp] = lp_dec
    outfile.parent.mkdir(parents=True, exist_ok=True)
    with outfile.open("w", encoding="utf-8") as out:
        out.write("SNP\tP\tN\n")
        for snp, lp_dec in seen.items():
            p = Decimal(10) ** (-lp_dec)
            out.write(f"{snp}\t{decimal_to_sci(p)}\t{n_total}\n")
            written += 1
    return written

def load_gene_symbol_map(gene_loc_path: Path) -> Dict[int, str]:
    mapping: Dict[int, str] = {}
    with gene_loc_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) < 6:
                continue
            try:
                entrez = int(parts[0])
            except ValueError:
                continue
            symbol = parts[5]
            mapping.setdefault(entrez, symbol)
    return mapping

def parse_magma_genes_out(path: Path) -> Tuple[str, str, Optional[str], List[Dict[str, str]]]:
    rows: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8") as fh:
        header = fh.readline().strip().split()
        if not header:
            raise ValueError(f"Empty MAGMA genes.out file: {path}")
        gene_col = "GENE" if "GENE" in header else header[0]
        p_col = "P" if "P" in header else ("PVAL" if "PVAL" in header else None)
        z_col = "ZSTAT" if "ZSTAT" in header else ("Z" if "Z" in header else None)
        if p_col is None:
            raise ValueError(f"Cannot find P column in {path.name}; columns={header}")
        for line in fh:
            vals = line.strip().split()
            if not vals:
                continue
            row = dict(zip(header, vals))
            rows.append(row)
    return gene_col, p_col, z_col, rows

def write_gene_tables(
    genes_out: Path,
    gene_loc_map: Dict[int, str],
    trait_name: str,
    out_pval: Path,
    out_z: Path,
) -> Tuple[int, int]:
    gene_col, p_col, z_col, rows = parse_magma_genes_out(genes_out)
    pvals: OrderedDict[str, str] = OrderedDict()
    zscores: OrderedDict[str, str] = OrderedDict()
    for row in rows:
        gene_id_raw = row.get(gene_col, "")
        try:
            entrez = int(float(gene_id_raw))
        except ValueError:
            continue
        symbol = gene_loc_map.get(entrez)
        if not symbol:
            continue
        pvals.setdefault(symbol, row[p_col])
        if z_col and row.get(z_col, ""):
            zscores.setdefault(symbol, row[z_col])
    out_pval.parent.mkdir(parents=True, exist_ok=True)
    with out_pval.open("w", encoding="utf-8") as fh:
        fh.write(f"GENE\t{trait_name}\n")
        for gene, value in pvals.items():
            fh.write(f"{gene}\t{value}\n")
    z_written = 0
    if zscores:
        with out_z.open("w", encoding="utf-8") as fh:
            fh.write(f"GENE\t{trait_name}\n")
            for gene, value in zscores.items():
                fh.write(f"{gene}\t{value}\n")
                z_written += 1
    return len(pvals), z_written

def read_two_column_tsv(path: Path) -> Dict[str, str]:
    with path.open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="\t")
        header = next(reader)
        if len(header) < 2 or header[0] != "GENE":
            raise ValueError(f"Unexpected gene table format: {path}")
        data: Dict[str, str] = {}
        for row in reader:
            if len(row) < 2:
                continue
            data[row[0]] = row[1]
    return data

def merge_gene_tables(
    tables: Sequence[Tuple[str, Path]],
    outpath: Path,
    merge_mode: str,
) -> int:
    loaded = [(trait_name, read_two_column_tsv(path)) for trait_name, path in tables]
    if not loaded:
        raise ValueError("No gene tables to merge")
    if merge_mode == "intersection":
        genes: Set[str] = set(loaded[0][1].keys())
        for _, table in loaded[1:]:
            genes &= set(table.keys())
    else:
        genes = set()
        for _, table in loaded:
            genes |= set(table.keys())
    ordered_genes = sorted(genes)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    with outpath.open("w", encoding="utf-8") as out:
        out.write("GENE\t" + "\t".join(trait_name for trait_name, _ in loaded) + "\n")
        for gene in ordered_genes:
            values = []
            for _, table in loaded:
                values.append(table.get(gene, "NA"))
            out.write(gene + "\t" + "\t".join(values) + "\n")
    return len(ordered_genes)

def main() -> int:
    args = parse_args()
    manifest = Path(args.manifest)
    vcf_root = Path(args.vcf_root)
    magma_dir = Path(args.magma_dir)
    outdir = Path(args.outdir)

    bcftools = require_executable(args.bcftools)
    magma_bin = require_executable(args.magma_bin or str(magma_dir / "magma"))

    for required in [
        magma_dir / "NCBI37.3.gene.loc",
        magma_dir / "g1000_eur.bed",
        magma_dir / "g1000_eur.bim",
        magma_dir / "g1000_eur.fam",
    ]:
        if not required.exists():
            raise FileNotFoundError(f"Required MAGMA resource missing: {required}")

    traits = read_manifest(
        manifest,
        only_use_in_scdrs=args.only_use_in_scdrs,
        trait_ids=[x.strip() for x in args.trait_ids.split(",")],
        trait_names=[x.strip() for x in args.trait_names.split(",")],
    )
    if not traits:
        raise ValueError("No traits selected")

    annot_file = prepare_magma_annotation(
        magma_bin=magma_bin,
        magma_dir=magma_dir,
        outdir=outdir,
        window_kb=args.window_kb,
        force=args.force_annotate,
    )
    gene_loc_map = load_gene_symbol_map(magma_dir / "NCBI37.3.gene.loc")
    g1000_prefix = magma_dir / "g1000_eur"

    merged_inputs: List[Tuple[str, Path]] = []
    summary_rows: List[Dict[str, str]] = []

    for trait in traits:
        print(f"\n=== Processing {trait.trait_id} ({trait.trait_name}) ===")
        vcf_path = find_vcf(vcf_root, trait)
        trait_dir = outdir / "traits" / trait.trait_name
        trait_dir.mkdir(parents=True, exist_ok=True)

        rsid_lp = trait_dir / f"{trait.trait_name}.rsid_lp.tsv"
        magma_pval = trait_dir / f"{trait.trait_name}.magma.pval.tsv"
        magma_prefix = trait_dir / trait.trait_name
        genes_out = trait_dir / f"{trait.trait_name}.genes.out"
        gene_pval = trait_dir / f"{trait.trait_name}.gene.pval.tsv"
        gene_z = trait_dir / f"{trait.trait_name}.gene.zscore.tsv"

        run([bcftools, "query", "-f", "%ID\t[%LP]\n", str(vcf_path)], stdout_path=rsid_lp)
        n_snp = convert_lp_to_magma_pval(rsid_lp, magma_pval, trait.n_total)

        run(
            [
                magma_bin,
                "--bfile",
                str(g1000_prefix),
                "--pval",
                str(magma_pval),
                "use=SNP,P",
                "ncol=N",
                "--gene-annot",
                str(annot_file),
                "--out",
                str(magma_prefix),
            ]
        )
        if not genes_out.exists():
            raise FileNotFoundError(f"MAGMA output missing: {genes_out}")

        n_gene_p, n_gene_z = write_gene_tables(genes_out, gene_loc_map, trait.trait_name, gene_pval, gene_z)
        merged_inputs.append((trait.trait_name, gene_pval))
        summary_rows.append(
            {
                "trait_id": trait.trait_id,
                "trait_name": trait.trait_name,
                "vcf_path": str(vcf_path),
                "n_total": str(trait.n_total),
                "n_snp_in_magma_pval": str(n_snp),
                "n_gene_pval": str(n_gene_p),
                "n_gene_zscore": str(n_gene_z),
                "gene_pval_file": str(gene_pval),
            }
        )

    merged_dir = outdir / "merged"
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged_pval = merged_dir / f"{manifest.stem}.gene.pval.tsv"
    n_merged = merge_gene_tables(merged_inputs, merged_pval, args.merge_mode)

    summary_file = outdir / "magma_batch_summary.tsv"
    with summary_file.open("w", newline="", encoding="utf-8") as fh:
        fieldnames = list(summary_rows[0].keys())
        writer = csv.DictWriter(fh, delimiter="\t", fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\nDone.")
    print(f"Merged gene p-value file: {merged_pval}")
    print(f"Merged genes ({args.merge_mode}): {n_merged}")
    print(f"Summary: {summary_file}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
