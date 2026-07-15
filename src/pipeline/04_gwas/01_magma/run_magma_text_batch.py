#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import shutil
import subprocess
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Run MAGMA batch processing from plain-text GWAS summary statistics using a manifest TSV.')
    p.add_argument('--manifest', required=True)
    p.add_argument('--data-root', required=True)
    p.add_argument('--magma-dir', required=True)
    p.add_argument('--outdir', required=True)
    p.add_argument('--only-use-in-scdrs', action='store_true')
    p.add_argument('--trait-names', default='')
    p.add_argument('--merge-mode', choices=['intersection', 'union'], default='intersection')
    p.add_argument('--window-kb', default='10,10')
    p.add_argument('--magma-bin', default='')
    p.add_argument('--force-annotate', action='store_true')
    return p.parse_args()

def norm_bool(x: str) -> bool:
    return str(x).strip().lower() in {'1', 'true', 't', 'yes', 'y'}

def require_executable(path_or_name: str) -> str:
    resolved = shutil.which(path_or_name)
    if resolved:
        return resolved
    p = Path(path_or_name)
    if p.exists() and p.is_file():
        return str(p)
    raise FileNotFoundError(path_or_name)

def run(cmd: Sequence[str]) -> None:
    print('+', ' '.join(str(x) for x in cmd))
    subprocess.run(list(cmd), check=True)

def read_manifest(path: Path, only_use_in_scdrs: bool, trait_names: Set[str]) -> List[dict]:
    out = []
    with path.open('r', encoding='utf-8', newline='') as fh:
        reader = csv.DictReader(fh, delimiter='	')
        for row in reader:
            if only_use_in_scdrs and not norm_bool(row.get('use_in_scdrs', '0')):
                continue
            if trait_names and row['trait_name'] not in trait_names:
                continue
            out.append(row)
    if not out:
        raise ValueError('No traits selected')
    return out

def prepare_magma_annotation(magma_bin: str, magma_dir: Path, outdir: Path, window_kb: str, force: bool) -> Path:
    gene_loc = magma_dir / 'NCBI37.3.gene.loc'
    g1000_bim = magma_dir / 'g1000_eur.bim'
    annot_prefix = outdir / 'step1' / 'step1'
    annot_file = annot_prefix.with_suffix('.genes.annot')
    if annot_file.exists() and not force:
        return annot_file
    annot_prefix.parent.mkdir(parents=True, exist_ok=True)
    run([magma_bin, '--annotate', f'window={window_kb}', '--snp-loc', str(g1000_bim), '--gene-loc', str(gene_loc), '--out', str(annot_prefix)])
    return annot_file

def load_gene_symbol_map(gene_loc_path: Path) -> Dict[int, str]:
    mapping: Dict[int, str] = {}
    with gene_loc_path.open('r', encoding='utf-8') as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) < 6:
                continue
            try:
                entrez = int(parts[0])
            except ValueError:
                continue
            mapping.setdefault(entrez, parts[5])
    return mapping

def parse_magma_genes_out(path: Path) -> Tuple[str, str, Optional[str], List[Dict[str, str]]]:
    rows: List[Dict[str, str]] = []
    with path.open('r', encoding='utf-8') as fh:
        header = fh.readline().strip().split()
        gene_col = 'GENE' if 'GENE' in header else header[0]
        p_col = 'P' if 'P' in header else ('PVAL' if 'PVAL' in header else None)
        z_col = 'ZSTAT' if 'ZSTAT' in header else ('Z' if 'Z' in header else None)
        if p_col is None:
            raise ValueError(f'Cannot find P column in {path}')
        for line in fh:
            vals = line.strip().split()
            if vals:
                rows.append(dict(zip(header, vals)))
    return gene_col, p_col, z_col, rows

def write_gene_tables(genes_out: Path, gene_loc_map: Dict[int, str], trait_name: str, out_pval: Path, out_z: Path) -> Tuple[int, int]:
    gene_col, p_col, z_col, rows = parse_magma_genes_out(genes_out)
    pvals: OrderedDict[str, str] = OrderedDict()
    zscores: OrderedDict[str, str] = OrderedDict()
    for row in rows:
        try:
            entrez = int(float(row.get(gene_col, '')))
        except ValueError:
            continue
        symbol = gene_loc_map.get(entrez)
        if not symbol:
            continue
        pvals.setdefault(symbol, row[p_col])
        if z_col and row.get(z_col, ''):
            zscores.setdefault(symbol, row[z_col])
    out_pval.parent.mkdir(parents=True, exist_ok=True)
    with out_pval.open('w', encoding='utf-8') as fh:
        fh.write(f'GENE\t{trait_name}\n')
        for gene, val in pvals.items():
            fh.write(f'{gene}\t{val}\n')
    z_written = 0
    if zscores:
        with out_z.open('w', encoding='utf-8') as fh:
            fh.write(f'GENE\t{trait_name}\n')
            for gene, val in zscores.items():
                fh.write(f'{gene}\t{val}\n')
                z_written += 1
    return len(pvals), z_written

def read_two_col(path: Path) -> Dict[str, str]:
    with path.open('r', encoding='utf-8') as fh:
        reader = csv.reader(fh, delimiter='	')
        next(reader)
        data = {}
        for row in reader:
            if len(row) >= 2:
                data[row[0]] = row[1]
    return data

def merge_gene_tables(tables: Sequence[Tuple[str, Path]], outpath: Path, merge_mode: str) -> int:
    loaded = [(trait_name, read_two_col(path)) for trait_name, path in tables]
    if merge_mode == 'intersection':
        genes = set(loaded[0][1])
        for _, tab in loaded[1:]:
            genes &= set(tab)
    else:
        genes = set()
        for _, tab in loaded:
            genes |= set(tab)
    ordered = sorted(genes)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    with outpath.open('w', encoding='utf-8') as out:
        out.write('GENE\t' + '\t'.join(x for x, _ in loaded) + '\n')
        for gene in ordered:
            out.write(gene + '\t' + '\t'.join(tab.get(gene, 'NA') for _, tab in loaded) + '\n')
    return len(ordered)

def load_summary(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=r'\s+', engine='python')

def normalize_coord_id(value: object) -> str:
    s = str(value).strip()
    if not s or s.lower() == 'nan':
        return ''
    s = s.replace('chr', '').replace('CHR', '')
    parts = s.split(':')
    if len(parts) < 2:
        return s
    chrom = parts[0].strip()
    pos = parts[1].strip()
    if not chrom or not pos:
        return ''
    if chrom.isdigit():
        chrom = str(int(chrom))
    else:
        chrom = chrom.upper()
    return f'{chrom}:{pos}'

def build_coord_to_rsid_map(values: Sequence[object], bim_path: Path) -> Dict[str, str]:
    needed = {normalize_coord_id(v) for v in values}
    needed.discard('')
    if not needed:
        return {}
    mapping: Dict[str, str] = {}
    with bim_path.open('r', encoding='utf-8') as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            chrom, rsid, _cm, bp = parts[:4]
            key = normalize_coord_id(f'{chrom}:{bp}')
            if key in needed and rsid.startswith('rs'):
                mapping.setdefault(key, rsid)
                if len(mapping) == len(needed):
                    break
    return mapping

def resolve_snp_series(df: pd.DataFrame, row: dict, bim_path: Path) -> Tuple[pd.Series, str, int]:
    rsid_col = row.get('rsid_col', '').strip()
    snp_col = row['snp_col'].strip()
    if rsid_col and rsid_col in df.columns:
        rs = df[rsid_col].astype(str)
        if rs.str.startswith('rs').mean() > 0.5:
            return rs, rsid_col, int(rs.str.startswith('rs').sum())
    snp = df[snp_col].astype(str)
    if snp.str.startswith('rs').mean() > 0.5:
        return snp, snp_col, int(snp.str.startswith('rs').sum())
    coord_map = build_coord_to_rsid_map(snp.tolist(), bim_path)
    mapped = snp.map(lambda x: coord_map.get(normalize_coord_id(x), ''))
    return mapped, f'{snp_col}->rsid', int((mapped != '').sum())

def compute_n(df: pd.DataFrame, row: dict) -> int:
    ncol = row.get('sample_size_col', '').strip()
    strat = row.get('n_strategy', 'median').strip().lower()
    if not ncol or ncol not in df.columns:
        raise KeyError(f"Missing sample_size_col for {row['trait_name']}: {ncol}")
    vals = pd.to_numeric(df[ncol], errors='coerce').dropna()
    if vals.empty:
        raise ValueError(f'No valid sample size values in {ncol} for {row["trait_name"]}')
    if strat == 'median':
        return int(round(float(vals.median())))
    if strat == 'max':
        return int(round(float(vals.max())))
    if strat == 'min':
        return int(round(float(vals.min())))
    raise ValueError(f'Unsupported n_strategy: {strat}')

def write_magma_pval(df: pd.DataFrame, row: dict, outfile: Path, bim_path: Path) -> Tuple[int, int, str, int]:
    p_col = row['p_col'].strip()
    if p_col not in df.columns:
        raise KeyError(f'{row["trait_name"]}: missing p_col {p_col}')
    n_total = compute_n(df, row)
    snp_series, snp_source, n_mapped = resolve_snp_series(df, row, bim_path)
    tmp = pd.DataFrame({
        'SNP': snp_series.astype(str),
        'P': pd.to_numeric(df[p_col], errors='coerce'),
    })
    tmp = tmp.replace([math.inf, -math.inf], pd.NA).dropna()
    tmp = tmp[(tmp['SNP'] != '') & (tmp['SNP'] != '.') & (tmp['SNP'] != 'nan')]
    tmp = tmp[tmp['SNP'].str.startswith('rs')]
    tmp = tmp[(tmp['P'] > 0) & (tmp['P'] <= 1)]
    tmp = tmp.sort_values('P').drop_duplicates('SNP', keep='first')
    tmp['N'] = n_total
    outfile.parent.mkdir(parents=True, exist_ok=True)
    tmp.to_csv(outfile, sep='	', index=False)
    return int(tmp.shape[0]), n_total, snp_source, n_mapped

def count_data_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open('r', encoding='utf-8') as fh:
        return max(sum(1 for _ in fh) - 1, 0)

def main() -> int:
    args = parse_args()
    data_root = Path(args.data_root)
    magma_dir = Path(args.magma_dir)
    outdir = Path(args.outdir)
    manifest = read_manifest(Path(args.manifest), args.only_use_in_scdrs, {x.strip() for x in args.trait_names.split(',') if x.strip()})
    magma_bin = require_executable(args.magma_bin or str(magma_dir / 'magma'))
    for required in [magma_dir / 'NCBI37.3.gene.loc', magma_dir / 'g1000_eur.bed', magma_dir / 'g1000_eur.bim', magma_dir / 'g1000_eur.fam']:
        if not required.exists():
            raise FileNotFoundError(required)
    annot_file = prepare_magma_annotation(magma_bin, magma_dir, outdir, args.window_kb, args.force_annotate)
    gene_loc_map = load_gene_symbol_map(magma_dir / 'NCBI37.3.gene.loc')
    g1000_prefix = magma_dir / 'g1000_eur'
    g1000_bim = magma_dir / 'g1000_eur.bim'

    merged_inputs: List[Tuple[str, Path]] = []
    summary_rows: List[Dict[str, str]] = []

    for row in manifest:
        trait_name = row['trait_name']
        trait_dir = outdir / 'traits' / trait_name
        trait_dir.mkdir(parents=True, exist_ok=True)
        summary_path = data_root / row['input_relpath']
        if not summary_path.exists():
            raise FileNotFoundError(summary_path)
        print(f'=== Processing {trait_name} ===')

        genes_out = trait_dir / f'{trait_name}.genes.out'
        gene_pval = trait_dir / f'{trait_name}.gene.pval.tsv'
        gene_z = trait_dir / f'{trait_name}.gene.zscore.tsv'
        magma_pval = trait_dir / f'{trait_name}.magma.pval.tsv'
        magma_prefix = trait_dir / trait_name

        if genes_out.exists() and gene_pval.exists():
            merged_inputs.append((trait_name, gene_pval))
            summary_rows.append({
                'trait_name': trait_name,
                'summary_path': str(summary_path),
                'n_total_used': 'NA',
                'n_snp_in_magma_pval': str(count_data_rows(magma_pval)),
                'n_gene_pval': str(count_data_rows(gene_pval)),
                'n_gene_zscore': str(count_data_rows(gene_z)),
                'gene_pval_file': str(gene_pval),
                'snp_source': 'reused',
                'n_snp_mapped_to_rsid': str(count_data_rows(magma_pval)),
            })
            continue

        df = load_summary(summary_path)
        n_snp, n_total, snp_source, n_mapped = write_magma_pval(df, row, magma_pval, g1000_bim)
        run([
            magma_bin,
            '--bfile', str(g1000_prefix),
            '--pval', str(magma_pval), 'use=SNP,P', 'ncol=N',
            '--gene-annot', str(annot_file),
            '--out', str(magma_prefix),
        ])
        n_gene_p, n_gene_z = write_gene_tables(genes_out, gene_loc_map, trait_name, gene_pval, gene_z)
        merged_inputs.append((trait_name, gene_pval))
        summary_rows.append({
            'trait_name': trait_name,
            'summary_path': str(summary_path),
            'n_total_used': str(n_total),
            'n_snp_in_magma_pval': str(n_snp),
            'n_gene_pval': str(n_gene_p),
            'n_gene_zscore': str(n_gene_z),
            'gene_pval_file': str(gene_pval),
            'snp_source': snp_source,
            'n_snp_mapped_to_rsid': str(n_mapped),
        })

    merged_dir = outdir / 'merged'
    merged_file = merged_dir / f'{Path(args.manifest).stem}.gene.pval.tsv'
    n_merged = merge_gene_tables(merged_inputs, merged_file, args.merge_mode)
    summary_file = outdir / 'magma_text_batch_summary.tsv'
    with summary_file.open('w', encoding='utf-8', newline='') as fh:
        writer = csv.DictWriter(fh, delimiter='	', fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print('Done')
    print(merged_file)
    print(f'merged_genes={n_merged}')
    print(summary_file)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
