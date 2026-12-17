from pathlib import Path
import argparse
import hashlib
import json

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from anndata.io import read_elem

parser = argparse.ArgumentParser()
parser.add_argument('--atlas', type=Path, required=True)
parser.add_argument('--reference', type=Path, required=True)
parser.add_argument('--identity', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--expected-cells', type=int, default=2235254)
parser.add_argument('--expected-genes', type=int, default=33570)
parser.add_argument('--expected-target-genes', type=int, default=104)
args = parser.parse_args()
atlas = args.atlas.expanduser().resolve()
reference = args.reference.expanduser().resolve()
output = args.output.expanduser().resolve()
assert output != reference and not output.is_relative_to(reference)
assert not atlas.is_relative_to(output)
identity = json.loads(args.identity.read_text())
with atlas.open('rb') as stream:
    atlas_sha256 = hashlib.file_digest(stream, 'sha256').hexdigest()
assert atlas_sha256 == identity['atlas_sha256']
before = atlas.stat()
analysis = output / 'analysis'
analysis.mkdir(parents=True, exist_ok=True)
resources = [
    ('input_Figure4j_original38_gene_axis.tsv', 'target_gene'),
    ('input_Figure4j_frozen_drug_target_links.tsv', 'target_gene'),
    ('input_ED9c_frozen_selected_drug_target_rows.tsv', 'target_gene'),
    ('input_ED9d_frozen170_drug_target_pairs.tsv', 'target_gene'),
]
gene_sets = []
for filename, column in resources:
    table = pd.read_csv(reference / filename, sep='\t')
    gene_sets.append(table[column].astype(str))
assert set(gene_sets[0]) == set(gene_sets[1])
requested_genes = pd.Index(pd.concat(gene_sets).unique()).sort_values()
assert len(requested_genes) == args.expected_target_genes
with h5py.File(atlas, 'r') as handle:
    cells = read_elem(handle['obs'])
    variables = read_elem(handle['var'])
    raw = handle['X']
    assert raw.attrs['encoding-type'] == 'csr_matrix'
    assert tuple(raw.attrs['shape']) == (args.expected_cells, args.expected_genes)
    assert cells.index.is_unique and variables.index.is_unique
    assert len(cells) == args.expected_cells and len(variables) == args.expected_genes
    cell_hash = hashlib.sha256(('\n'.join(cells.index.astype(str)) + '\n').encode()).hexdigest()
    assert cell_hash == identity['ordered_cell_sha256']
    labels = cells.celltype_level4.astype(str)
    label_hash = hashlib.sha256(('\n'.join(labels) + '\n').encode()).hexdigest()
    if 'label_hashes' in identity:
        assert label_hash == identity['label_hashes']['celltype_level4']
    elif 'celltype_level4_sha256' in identity:
        assert label_hash == identity['celltype_level4_sha256']
    positions = variables.index.astype(str).get_indexer(requested_genes)
    assert (positions >= 0).all()
    raw_targets = np.zeros((len(cells), len(requested_genes)), dtype=np.uint32)
    libraries = np.zeros(len(cells), dtype=np.uint64)
    pointers = raw['indptr'][:]
    assert len(pointers) == len(cells) + 1 and pointers[0] == 0
    assert pointers[-1] == len(raw['data']) == len(raw['indices'])
    data_hash = hashlib.sha256()
    index_hash = hashlib.sha256()
    for start in range(0, len(cells), 10000):
        end = min(start + 10000, len(cells))
        first = int(pointers[start])
        last = int(pointers[end])
        values = raw['data'][first:last]
        indices = raw['indices'][first:last]
        assert np.isfinite(values).all() and (values >= 0).all()
        np.testing.assert_array_equal(values, np.rint(values))
        assert values.max(initial=0) <= np.iinfo(np.uint32).max
        block = sparse.csr_matrix(
            (values, indices, pointers[start:end + 1] - first),
            shape=(end - start, len(variables)),
        )
        assert block.has_canonical_format
        raw_targets[start:end] = block[:, positions].toarray().astype(np.uint32)
        libraries[start:end] = np.asarray(block.sum(axis=1, dtype=np.uint64)).ravel()
        data_hash.update(values.tobytes())
        index_hash.update(indices.tobytes())
assert (libraries > 0).all()
assert np.all(raw_targets.sum(axis=1, dtype=np.uint64) <= libraries)
after = atlas.stat()
cells.index.name = 'cell_id'
cells['current_matrix_library_counts'] = libraries
cell_path = analysis / 'target_cells.tsv.gz'
cells.to_csv(cell_path, sep='\t', compression={'method': 'gzip', 'mtime': 0})
count_path = analysis / 'target_counts.npz'
np.savez_compressed(
    count_path,
    raw_counts=raw_targets,
    all_gene_library_counts=libraries,
    genes=requested_genes.to_numpy(dtype=str),
    ordered_cell_sha256=np.asarray(cell_hash),
)
with count_path.open('rb') as stream:
    count_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
with cell_path.open('rb') as stream:
    cell_table_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
receipt = {
    'project': 'HOCA', 'seed': 100,
    'atlas_resolved': str(atlas), 'atlas_bytes': before.st_size,
    'atlas_sha256': atlas_sha256,
    'atlas_cells': len(cells), 'atlas_genes': len(variables),
    'ordered_cell_sha256': cell_hash,
    'target_counts_sha256': count_hash, 'target_cells_sha256': cell_table_hash,
    'current_raw_CSR_data_sha256': data_hash.hexdigest(),
    'current_raw_CSR_indices_sha256': index_hash.hexdigest(),
    'target_genes': len(requested_genes),
    'normalization_denominator': 'Raw row sum over all measured genes',
    'all_cells_retained': True, 'upstream_writes': False,
}
(analysis / 'input_provenance.json').write_text(json.dumps(receipt, indent=2) + '\n')
