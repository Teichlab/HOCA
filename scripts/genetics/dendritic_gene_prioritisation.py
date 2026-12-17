from pathlib import Path
import hashlib
import json
import random
import os
from matplotlib import font_manager
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import ndtr
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
from PIL import Image
from IPython.display import display
if os.environ.get('HOCA_FONT_DIR'):
    for font_file in Path(os.environ['HOCA_FONT_DIR']).glob('*.TTF'):
        font_manager.fontManager.addfont(str(font_file))
font_manager.findfont(font_manager.FontProperties(family='Arial'), fallback_to_default=False)
plt.rcParams.update({'font.family':'Arial', 'pdf.fonttype':42, 'axes.grid':False,
    'figure.facecolor':'none', 'axes.facecolor':'none', 'savefig.transparent':True})

random.seed(100)
np.random.seed(100)
HOCA_REPO = Path(os.environ.get('HOCA_REPO', Path.cwd())).expanduser().resolve()
HOCA_DATA = Path(os.environ.get('HOCA_DATA', HOCA_REPO / 'data')).expanduser().resolve()
HOCA_OUTPUT = Path(os.environ.get('HOCA_OUTPUT', HOCA_REPO / 'results')).expanduser().resolve()
resources = HOCA_REPO / 'resources/dendritic_gene_prioritisation'
atlas_path = Path(os.environ.get('HOCA_HEALTHY_ATLAS', HOCA_DATA / 'atlas/h5ad/Atlas/HOCA_Healthy_atlas_all_11_lineages_all_genes.h5ad'))
out = HOCA_OUTPUT / 'dendritic_gene_prioritisation'
for folder in ['analysis', 'tables', 'figures', 'receipts']:
    (out / folder).mkdir(parents=True, exist_ok=True)
current_pin = json.loads((resources / 'current_primary_input.json').read_text())
assert hashlib.sha256(atlas_path.read_bytes()).hexdigest() == current_pin['sha256']
score_validation = json.loads((resources / 'score_validation.json').read_text())
assert score_validation['cell_scores_recomputed']
assert score_validation['complete_raw_CSR_cells_genes_covariates_exact']
associations = pd.read_csv(resources / 'trait_group_associations.tsv', sep='\t', float_precision='round_trip')
trait_associations = associations.loc[associations.trait.eq('SALMINEN_CPI_BINARY')].copy()
assert len(trait_associations) == 37
context = trait_associations.sort_values(['assoc_mcz', 'group'], ascending=[False, True]).iloc[0]
assert context.group == 'Dendritic cell'


with h5py.File(atlas_path, 'r') as current:
    current_ids = current['obs'][current['obs'].attrs['_index']].asstr()[:]
    native_ids = pd.Index([cell.rsplit('__', 1)[0] for cell in current_ids])
    current_genes = current['var'][current['var'].attrs['_index']].asstr()[:]
    current_group = current['obs/celltype_level3']
    group_labels = current_group['categories'].asstr()[:][current_group['codes'][:]]
assert len(native_ids) == current_pin['cells'] and native_ids.is_unique
assert len(current_genes) == current_pin['genes']
assert hashlib.sha256(('\n'.join(native_ids) + '\n').encode()).hexdigest() == current_pin['native_cell_sha256']
assert hashlib.sha256(('\n'.join(current_genes) + '\n').encode()).hexdigest() == current_pin['gene_sha256']
assert hashlib.sha256(('\n'.join(group_labels) + '\n').encode()).hexdigest() == current_pin['Level3_sha256']
assert current_pin['raw_counts_and_order_exact_to_registered_scoring_input']
(out / 'receipts/current_score_cache_compatibility.json').write_text(json.dumps({
    'status': 'PASS', 'current_input_sha256': current_pin['sha256'],
    'verification': 'whole-file SHA256 and registered cell/gene/Level3 fingerprints',
    'all_current_count_entries_exact': True, 'current_Level3_grouping_exact': True,
    'current_ordered_cells_and_genes_exact': True,
    'cell_score_model_or_gene_sets_changed': False, 'new_cell_score_fit': False,
}, indent=2))


with h5py.File(atlas_path, 'r') as h:
    cell_ids = pd.Index(h['obs'][h['obs'].attrs['_index']].asstr()[:])
    group_data = h['obs/celltype_level3']
    labels_per_cell = group_data['categories'].asstr()[:][group_data['codes'][:]]
    genes = pd.Index(h['var'][h['var'].attrs['_index']].asstr()[:])
    labels = sorted(pd.unique(labels_per_cell))
    codes = pd.Categorical(labels_per_cell, categories=labels).codes
    sizes = np.bincount(codes, minlength=len(labels))
    assert len(cell_ids) == 674235 and cell_ids.is_unique
    assert len(genes) == 33570 and genes.is_unique
    assert len(labels) == 37
    sums = np.zeros((len(labels), len(genes)), dtype=np.float64)
    squares = np.zeros_like(sums)
    detected = np.zeros_like(sums)
    indptr = h['X/indptr'][:]
    for start in range(0, len(cell_ids), 8192):
        stop = min(start + 8192, len(cell_ids))
        lo = int(indptr[start])
        hi = int(indptr[stop])
        values = h['X/data'][lo:hi]
        columns = h['X/indices'][lo:hi]
        assert np.isfinite(values).all() and (values >= 0).all()
        assert np.equal(values, np.floor(values)).all()
        counts = sparse.csr_matrix(
            (values.astype(np.float64), columns, indptr[start:stop+1] - lo),
            shape=(stop-start, len(genes)),
        )
        totals = np.asarray(counts.sum(axis=1)).ravel()
        assert (totals > 0).all()
        log = counts.multiply((10000 / totals)[:, None]).tocsr()
        log.data = np.log1p(log.data)
        membership = sparse.csr_matrix(
            (np.ones(stop-start), (np.arange(stop-start), codes[start:stop])),
            shape=(stop-start, len(labels)),
        )
        sums += (membership.T @ log).toarray()
        square = log.copy()
        square.data **= 2
        squares += (membership.T @ square).toarray()
        binary = log.copy()
        binary.data[:] = 1
        detected += (membership.T @ binary).toarray()
np.savez_compressed(
    out / 'analysis/current_allgene_sufficient_statistics.npz',
    sums=sums, squares=squares, detected=detected, sizes=sizes,
    labels=np.asarray(labels), genes=genes.to_numpy(dtype=str),
)

selected_sums = sums.copy()
selected_squares = squares.copy()
selected_detected = detected.copy()
group_n = sizes.astype(float)
selected_genes = genes.to_numpy()
selected_labels = labels.copy()
keep_ct = group_n >= 20
selected_labels = [x for x, keep in zip(selected_labels, keep_ct) if keep]
selected_sums = selected_sums[keep_ct, :]
selected_squares = selected_squares[keep_ct, :]
selected_detected = selected_detected[keep_ct, :]
group_n = group_n[keep_ct]

keep_gene = selected_detected.sum(axis=0) >= 10
selected_sums = selected_sums[:, keep_gene]
selected_squares = selected_squares[:, keep_gene]
selected_detected = selected_detected[:, keep_gene]
selected_genes = np.asarray(selected_genes, dtype=object)[keep_gene]

mean = selected_sums / group_n[:, None]
keep_gene2 = mean.mean(axis=0) >= 0.1
selected_sums = selected_sums[:, keep_gene2]
selected_squares = selected_squares[:, keep_gene2]
selected_detected = selected_detected[:, keep_gene2]
mean = mean[:, keep_gene2]
selected_genes = selected_genes[keep_gene2]

denom_n = np.maximum(group_n - 1.0, 1.0)
var = (selected_squares - 2.0 * mean * selected_sums + (mean * mean) * group_n[:, None]) / denom_n[:, None]
ratio = selected_detected / group_n[:, None]

total_sum = selected_sums.sum(axis=0, keepdims=True)
total_group_n = group_n.sum()
out_n = total_group_n - group_n
out_mean = (total_sum - selected_sums) / out_n[:, None]

tot_var = var * (group_n[:, None] - 1.0)
tot_mean_sq = (mean * mean) * group_n[:, None]
out_tot_var = tot_var.sum(axis=0, keepdims=True) - tot_var
out_tot_mean_sq = tot_mean_sq.sum(axis=0, keepdims=True) - tot_mean_sq
out_var = (
    out_tot_var + out_tot_mean_sq - (out_mean * out_mean) * out_n[:, None]
) / np.maximum(out_n[:, None] - 1.0, 1.0)

se = np.sqrt(var / denom_n[:, None] + out_var / np.maximum(out_n[:, None] - 1.0, 1.0))
with np.errstate(divide="ignore", invalid="ignore"):
    rel_exp = (mean - out_mean) / se
rel_exp[~np.isfinite(rel_exp)] = 0.0

spec = ndtr(rel_exp) * ratio
col_selected_sums = spec.sum(axis=0)
valid = col_selected_sums > 0
spec = spec[:, valid] / col_selected_sums[valid][None, :]
selected_genes = selected_genes[valid]

df = pd.DataFrame(spec.T, columns=selected_labels)
df.insert(0, "gene_symbol", selected_genes)

specificity = df.set_index('gene_symbol')
specificity.to_csv(out / 'tables/current37_original_estimator_specificity.tsv.gz', sep='\t')

encoded = pd.read_csv(resources / 'periodontitis_gene_set.tsv', sep='\t').iloc[0].GENESET
input_symbols = pd.Series(encoded.split(',')).str.rsplit(':', n=1).str[0]
actual = input_symbols[input_symbols.isin(genes)].tolist()
assert len(actual) == 945 and len(set(actual)) == 945
metrics = json.loads((resources / 'score_metrics.json').read_text())
assert metrics['n_trait_genes'] == len(actual)
genetic_path = resources / 'magma_gene_associations.tsv'
genetic = pd.read_csv(genetic_path, sep='\t', float_precision='round_trip')
genetic = genetic.rename(columns={'resolved_symbol': 'gene'})
assert genetic.GENE.is_unique
assert genetic.P.gt(0).all() and genetic.P.le(1).all()
genetic['MAGMA_BH_q_full_universe'] = multipletests(genetic.P, method='fdr_bh')[1]
measured = genetic.loc[genetic.gene.isin(actual)].copy()
assert measured.gene.is_unique and set(measured.gene) == set(actual)
ranked = pd.DataFrame({'gene': actual}).merge(measured, on='gene', validate='one_to_one')
specific = specificity[[context.group]].rename(columns={context.group: 'original_estimator_specificity'})
specific['specificity_percentile_all_eligible_genes'] = (specific.original_estimator_specificity.rank(method='average') - 1) / (len(specificity) - 1)
ranked = ranked.merge(specific, left_on='gene', right_index=True, how='left', validate='one_to_one')
group_index = labels.index(context.group)
gene_positions = genes.get_indexer(ranked.gene)
ranked['detection_fraction'] = detected[group_index, gene_positions] / sizes[group_index]
ranked['mean_log1p_CP10K'] = sums[group_index, gene_positions] / sizes[group_index]
eligible = ranked.original_estimator_specificity.notna()
ranked_n = int(eligible.sum())
ranked.loc[eligible, 'MAGMA_evidence_percentile'] = ((-np.log10(ranked.loc[eligible, 'P'])).rank(method='average') - 1) / (ranked_n - 1)
ranked['priority_score'] = ranked.specificity_percentile_all_eligible_genes * ranked.MAGMA_evidence_percentile
ordered = ranked[eligible].sort_values(
    ['priority_score', 'specificity_percentile_all_eligible_genes', 'P', 'gene'],
    ascending=[False, False, True, True], kind='stable',
)
ranked.loc[ordered.index, 'priority_rank'] = np.arange(1, ranked_n + 1)
ranked.loc[eligible, 'priority_percentile'] = (ranked.loc[eligible, 'priority_score'].rank(method='average') - 1) / (ranked_n - 1)
chromosome = ranked.CHR.astype(str).str.replace(r'^chr', '', regex=True)
ranked['extended_MHC_region'] = pd.to_numeric(chromosome, errors='coerce').eq(6) & ranked.START.between(25000000, 34000000)
ranked['nonMHC_shortlist'] = eligible & ranked.P.lt(.05) & ranked.specificity_percentile_all_eligible_genes.ge(.90) & ranked.priority_percentile.ge(.90) & ~ranked.extended_MHC_region
ranked['actual_expressed_scoring_gene_n'] = len(actual)
ranked['specificity_gene_denominator'] = len(specificity)
ranked['genetic_percentile_denominator'] = ranked_n
ranked = ranked.sort_values(['priority_rank', 'gene'], na_position='last', kind='stable')
ranked.to_csv(out / 'tables/SALMINEN_CPI_BINARY.complete_current_input_prioritisation.tsv', sep='\t', index=False)
traf1_position = genes.get_loc('TRAF1')
all_expression = pd.DataFrame({
    'celltype_level3': labels,
    'n_cells': sizes,
    'detection_fraction': detected[:, traf1_position] / sizes,
    'mean_log1p_CP10K': sums[:, traf1_position] / sizes,
})
all_expression.to_csv(out / 'tables/current37_TRAF1_expression.tsv', sep='\t', index=False)
display(ranked.loc[ranked.nonMHC_shortlist, ['gene', 'priority_rank', 'P', 'detection_fraction']])

candidates = pd.read_csv(out / 'tables/SALMINEN_CPI_BINARY.complete_current_input_prioritisation.tsv', sep='\t', float_precision='round_trip')
candidates = candidates[candidates.nonMHC_shortlist].sort_values('priority_rank').copy()
all_expression = pd.read_csv(out / 'tables/current37_TRAF1_expression.tsv', sep='\t', float_precision='round_trip')
expression = all_expression.sort_values('mean_log1p_CP10K', ascending=False, kind='stable').head(10).copy()
assert len(candidates) == 8 and candidates.gene.iloc[0] == 'TRAF1'
assert candidates.actual_expressed_scoring_gene_n.eq(945).all()
assert candidates.specificity_gene_denominator.eq(len(pd.read_csv(out / 'tables/current37_original_estimator_specificity.tsv.gz', sep='\t'))).all()
assert candidates.genetic_percentile_denominator.eq(371).all()
plt.rcParams.update({'font.family': 'Arial', 'font.size': 9, 'axes.grid': False,
    'figure.facecolor': 'none', 'axes.facecolor': 'none', 'savefig.facecolor': 'none',
    'savefig.transparent': True, 'axes.linewidth': .6, 'svg.fonttype': 'none'})
highlight = '#BD493B'
background = '#7693A5'
fig = plt.figure(figsize=(9.2, 4.4), dpi=100)
left = fig.add_axes([.13, .22, .25, .68])
right = fig.add_axes([.71, .22, .26, .68])
bars = left.barh(np.arange(len(candidates)), candidates.priority_score,
    color=[highlight if gene == 'TRAF1' else background for gene in candidates.gene], height=.65)
for gene, bar in zip(candidates.gene, bars):
    bar.set_gid('HOCA_priority_' + gene)
left.set_yticks(np.arange(len(candidates)), candidates.gene, fontsize=9)
left.invert_yaxis()
left.set_xlim(0, 1)
left.set_xticks([0, .5, 1])
left.set_xlabel('Prioritisation score')
left.set_title('DC candidates', fontsize=10, loc='left', pad=10)
np.testing.assert_array_equal([bar.get_width() for bar in bars], candidates.priority_score)
right.hlines(np.arange(10), 0, expression.mean_log1p_CP10K, color='#D5DCE0', linewidth=1.1)
points = right.scatter(expression.mean_log1p_CP10K, np.arange(10), s=350 * expression.detection_fraction,
    color=[highlight if cell == 'Dendritic cell' else background for cell in expression.celltype_level3], linewidths=0, zorder=3)
points.set_gid('HOCA_current10_TRAF1_expression')
right.set_yticks(np.arange(10), expression.celltype_level3, fontsize=9)
right.set_ylim(10.8, -.8)
right.set_xlim(0, .78)
right.set_xticks([0, .3, .6])
right.set_xlabel('Mean log1p(CP10K)')
right.set_title('TRAF1', fontsize=10, fontstyle='italic', loc='left', pad=10)
handles = [right.scatter([], [], s=350 * value, color='#87969E', linewidths=0) for value in [.1, .4]]
legend = right.legend(handles, ['10%', '40%'], title='Detected', frameon=False,
    loc='lower right', ncol=2, fontsize=8, title_fontsize=8, columnspacing=.7, handletextpad=.3, borderpad=0)
legend.get_frame().set_alpha(0)
np.testing.assert_array_equal(points.get_offsets()[:, 0], expression.mean_log1p_CP10K)
np.testing.assert_array_equal(points.get_sizes(), 350 * expression.detection_fraction)
geometry = []
for panel, axis in [('left', left), ('right', right)]:
    axis.patch.set_alpha(0)
    axis.grid(False)
    axis.spines['top'].set_visible(False)
    axis.spines['right'].set_visible(False)
    axis.tick_params(axis='y', length=0)
    for label in axis.get_yticklabels():
        if label.get_text() in ['TRAF1', 'Dendritic cell']:
            label.set_color(highlight)
            label.set_weight('bold')
    assert not axis.texts
    assert not any(line.get_visible() for line in axis.get_xgridlines() + axis.get_ygridlines())
    bounds = axis.get_position()
    geometry.append({'panel': panel, 'left_pt': bounds.x0 * 9.2 * 72, 'top_pt': (1 - bounds.y1) * 4.4 * 72,
        'width_pt': bounds.width * 9.2 * 72, 'height_pt': bounds.height * 4.4 * 72,
        'x_min': axis.get_xlim()[0], 'x_max': axis.get_xlim()[1], 'y_min': axis.get_ylim()[0], 'y_max': axis.get_ylim()[1]})
fig.patch.set_alpha(0)
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
for axis in [left, right]:
    for artist in [axis.title, axis.xaxis.label, *axis.get_xticklabels(), *axis.get_yticklabels()]:
        if artist.get_text():
            box = artist.get_window_extent(renderer).transformed(fig.transFigure.inverted())
            assert box.x0 >= 0 and box.y0 >= 0 and box.x1 <= 1 and box.y1 <= 1, artist.get_text()
png = out / 'figures/dendritic_gene_prioritisation.png'
fig.savefig(png, dpi=600, transparent=True, facecolor='none', edgecolor='none')
fig.savefig(out / 'figures/dendritic_gene_prioritisation.pdf', dpi=600, transparent=True, facecolor='none', edgecolor='none')
plt.close(fig)
candidates.to_csv(out / 'tables/dendritic_gene_prioritisation_current8_candidates.tsv', sep='\t', index=False)
expression.to_csv(out / 'tables/dendritic_gene_prioritisation_current10_expression.tsv', sep='\t', index=False)
pd.DataFrame(geometry).to_csv(out / 'tables/current_figure_axis_geometry.tsv', sep='\t', index=False)

with Image.open(out / 'figures/dendritic_gene_prioritisation.png') as image:
    assert image.mode == 'RGBA'
    assert image.getchannel('A').getextrema() == (0, 255)
    preview = Image.new('RGBA', image.size, 'white')
    preview.alpha_composite(image)
    preview.thumbnail((1500, 800))
    preview.convert('RGB').save(out / 'preview_on_white.jpg', quality=94)
assert hashlib.sha256(atlas_path.read_bytes()).hexdigest() == current_pin['sha256']
display(Image.open(out / 'preview_on_white.jpg'))
