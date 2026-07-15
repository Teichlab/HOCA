import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")

from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt

BASE_DIR = Path(f"{HOCA_DATA}/scDRS")
MANIFEST = BASE_DIR / 'oral_traits_manifest.tsv'
SELECTED_MANIFEST = BASE_DIR / 'oral_traits_selected.tsv'
DOWNLOAD_ROOT = BASE_DIR / 'gwas_vcf'
MAGMA_DIR = Path(HOCA_DATA) / "resources" / "magma_grch37"
MAGMA_OUT = BASE_DIR / 'magma_run_oral_traits_selected'
SELECTED_GENE_PVAL = MAGMA_OUT / 'merged' / f'{SELECTED_MANIFEST.stem}.gene.pval.tsv'
MICROBE_GENE_PVAL = BASE_DIR / 'oral_microbiome_composition' / 'oral_microbiome_composition.gene.pval.tsv'
FINAL_GENE_PVAL = BASE_DIR / 'oral_traits_selected_plus_microbiome.gene.pval.tsv'
GS_FILE = BASE_DIR / 'oral_traits_selected_plus_microbiome.gs'
H5AD_SCORE = BASE_DIR / 'HOCA_healthy_core_merge.scdrs_counts.ds10.h5ad'
H5AD_PLOT = BASE_DIR / 'HOCA_healthy_core_merge.scdrs_counts.ds10.scvi_neighbors.h5ad'
H5AD_PLOT_WITH_UMAP = BASE_DIR / 'HOCA_healthy_core_merge.scdrs_counts.ds10.scvi_neighbors.umap.h5ad'
COV_FILE = BASE_DIR / 'cov.ds10.tsv'
SCORE_OUT = BASE_DIR / 'scdrs_out_oral_traits_selected_plus_microbiome_ds10'
DOWNSTREAM_OUT = BASE_DIR / 'scdrs_out_oral_traits_selected_plus_microbiome_ds10_downstream'
FIG_DIR = BASE_DIR / 'figures_oral_traits_selected_plus_microbiome_scdrs'

RUN_MAGMA = False
RUN_MERGE_MICROBE = True
RUN_MUNGE_GS = True
RUN_SCORE = False
RUN_DOWNSTREAM = False
RECOMPUTE_UMAP = True

TRAIT_FOR_PLOT = 'oral_microbiome_composition'
SCORE_COLUMN_FOR_PLOT = 'norm_score'

FIG_DIR.mkdir(parents=True, exist_ok=True)
SCORE_OUT.mkdir(parents=True, exist_ok=True)
DOWNSTREAM_OUT.mkdir(parents=True, exist_ok=True)

def run_cmd(cmd, cwd=BASE_DIR, env=None):
    print('+', ' '.join(str(x) for x in cmd))
    subprocess.run([str(x) for x in cmd], cwd=cwd, env=env, check=True)

def check_path(p):
    print(f'{p}:', 'OK' if Path(p).exists() else 'MISSING')

for p in [MANIFEST, MICROBE_GENE_PVAL, H5AD_SCORE, H5AD_PLOT, COV_FILE]:
    check_path(p)

print('python =', sys.executable)
print('scdrs =', shutil.which('scdrs'))
print('bcftools =', shutil.which('bcftools'))
print('magma =', MAGMA_DIR / 'magma')

manifest = pd.read_csv(MANIFEST, sep='\t')
manifest_selected = manifest.sort_values(['priority', 'trait_group', 'trait_name']).reset_index(drop=True)
manifest_selected.to_csv(SELECTED_MANIFEST, sep='\t', index=False)
print('selected oral traits =', len(manifest_selected))
print('selected trait manifest saved to:', SELECTED_MANIFEST)

# The GWAS-VCF files (one subdir per trait_name) are expected in DOWNLOAD_ROOT,
# obtained from OpenGWAS (https://api.opengwas.io) beforehand.

if RUN_MAGMA:
    run_cmd([
        sys.executable,
        'run_magma_batch.py',
        '--manifest', str(SELECTED_MANIFEST),
        '--vcf-root', str(DOWNLOAD_ROOT),
        '--magma-dir', str(MAGMA_DIR),
        '--outdir', str(MAGMA_OUT),
    ])
else:
    print('Skip MAGMA.')

check_path(SELECTED_GENE_PVAL)
if SELECTED_GENE_PVAL.exists():
    merged_selected = pd.read_csv(SELECTED_GENE_PVAL, sep='\t')
    print('merged gene pval shape =', merged_selected.shape)

if RUN_MERGE_MICROBE:
    merged_selected = pd.read_csv(SELECTED_GENE_PVAL, sep='\t')
    microbe = pd.read_csv(MICROBE_GENE_PVAL, sep='\t')
    if 'GENE' not in merged_selected.columns or 'GENE' not in microbe.columns:
        raise ValueError('GENE column missing in one of the inputs')
    final_gene_pval = merged_selected.merge(microbe, on='GENE', how='inner')
    final_gene_pval.to_csv(FINAL_GENE_PVAL, sep='\t', index=False)
    print('final merged gene pval shape =', final_gene_pval.shape)
    print('saved:', FINAL_GENE_PVAL)
else:
    print('Skip merge_microbe.')

if RUN_MUNGE_GS:
    run_cmd([
        'scdrs',
        'munge-gs',
        '--pval-file', str(FINAL_GENE_PVAL),
        '--out-file', str(GS_FILE),
        '--weight', 'uniform',
        '--n-max', '1000',
    ])
else:
    print('Skip munge-gs.')

check_path(GS_FILE)
if GS_FILE.exists():
    gs_preview = pd.read_csv(GS_FILE, sep='\t')
    print('n traits in gs =', gs_preview.shape[0])

if RUN_SCORE:
    run_cmd([
        'scdrs',
        'compute-score',
        '--h5ad-file', str(H5AD_SCORE),
        '--h5ad-species', 'human',
        '--gs-file', str(GS_FILE),
        '--gs-species', 'human',
        '--cov-file', str(COV_FILE),
        '--flag-filter-data', 'True',
        '--flag-raw-count', 'True',
        '--n-ctrl', '1000',
        '--flag-return-ctrl-norm-score', 'True',
        '--out-folder', str(SCORE_OUT),
    ])
else:
    print('Skip compute-score.')

score_files = sorted(SCORE_OUT.glob('*.full_score.gz'))
print('full_score files =', len(score_files))
for p in score_files[:25]:
    print(p.name)

if RUN_DOWNSTREAM:
    run_cmd([
        'scdrs',
        'perform-downstream',
        '--h5ad-file', str(H5AD_SCORE),
        '--score-file', str(SCORE_OUT / '@.full_score.gz'),
        '--out-folder', str(DOWNSTREAM_OUT),
        '--group-analysis', 'celltype_level3',
        '--gene-analysis',
        '--flag-filter-data', 'True',
        '--flag-raw-count', 'True',
    ])
else:
    print('Skip perform-downstream.')

group_files = sorted(DOWNSTREAM_OUT.glob('*.scdrs_group.celltype_level3'))
print('group result files =', len(group_files))

group_tables = []
for f in group_files:
    trait = f.name.replace('.scdrs_group.celltype_level3', '')
    df = pd.read_csv(f, sep='\t')
    df['trait'] = trait
    group_tables.append(df)

if group_tables:
    lineage_assoc = pd.concat(group_tables, ignore_index=True)
    lineage_assoc.to_csv(DOWNSTREAM_OUT / 'celltype_level3_assoc_summary.tsv', sep='\t', index=False)
    print('saved:', DOWNSTREAM_OUT / 'celltype_level3_assoc_summary.tsv')
else:
    print('No celltype_level3 group files found yet.')

adata_plot = sc.read_h5ad(H5AD_PLOT)
print('has celltype_level3 =', 'celltype_level3' in adata_plot.obs.columns)

if RECOMPUTE_UMAP or ('X_umap' not in adata_plot.obsm):
    if ('neighbors' not in adata_plot.uns) or ('connectivities' not in adata_plot.obsp):
        sc.pp.neighbors(adata_plot, use_rep='X_scVI', n_neighbors=15)
    sc.tl.umap(adata_plot, min_dist=0.3)
    adata_plot.write(H5AD_PLOT_WITH_UMAP)
    print('saved UMAP h5ad to:', H5AD_PLOT_WITH_UMAP)

def load_trait_score(trait_name, score_dir=SCORE_OUT, score_col=SCORE_COLUMN_FOR_PLOT):
    score_file = score_dir / f'{trait_name}.full_score.gz'
    if not score_file.exists():
        raise FileNotFoundError(score_file)
    df = pd.read_csv(score_file, sep='\t', index_col=0)
    if score_col not in df.columns:
        raise KeyError(f'{score_col} not in {score_file.name}')
    return df[score_col]

def plot_trait_umap(trait_name, score_col=SCORE_COLUMN_FOR_PLOT, cmap='viridis'):
    score = load_trait_score(trait_name, score_col=score_col)
    obs_col = f'scdrs_{trait_name}_{score_col}'
    adata_plot.obs[obs_col] = score.reindex(adata_plot.obs_names)
    fig = sc.pl.umap(
        adata_plot,
        color=['celltype_level3', obs_col],
        cmap=cmap,
        wspace=0.35,
        return_fig=True,
    )
    out_png = FIG_DIR / f'{trait_name}.{score_col}.umap.png'
    fig.savefig(out_png, dpi=200, bbox_inches='tight')
    print('saved:', out_png)
    return out_png

plot_trait_umap(TRAIT_FOR_PLOT)
