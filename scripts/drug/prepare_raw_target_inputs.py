"""Extract raw drug-target counts and all-gene library totals in bounded memory."""
from pathlib import Path
import argparse
import json
import hashlib
import os

import h5py
import numpy as np
import pandas as pd
from anndata._io.specs import read_elem
from scipy import sparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--atlas', type=Path, required=True)
parser.add_argument('--genes', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
count_path = args.output / 'all_cell_target_counts.npy'
total_path = args.output / 'all_gene_UMI_totals.npy'
if any(path.exists() for path in [count_path, total_path, Path(str(count_path) + '.tmp'), Path(str(total_path) + '.tmp')]):
    raise FileExistsError('Choose an empty cache output directory.')

genes = pd.Index(pd.read_csv(args.genes, sep='\t').gene.astype(str))
assert genes.is_unique and len(genes) > 0
with h5py.File(args.atlas, 'r') as handle:
    cell_ids = pd.Index(read_elem(handle['obs/_index']).astype(str))
    variables = read_elem(handle['var'])
    assert cell_ids.is_unique and variables.index.is_unique
    pointers = handle['X/indptr'][:]
    assert len(pointers) == len(cell_ids) + 1
    assert pointers[0] == 0 and pointers[-1] == len(handle['X/data'])
    assert len(handle['X/data']) == len(handle['X/indices'])
    assert (np.diff(pointers) >= 0).all()
    target_positions = variables.index.get_indexer(genes)
    assert (target_positions >= 0).all()
    counts = np.lib.format.open_memmap(
        str(count_path) + '.tmp', mode='w+', dtype=np.uint32,
        shape=(len(cell_ids), len(genes)),
    )
    totals = np.lib.format.open_memmap(
        str(total_path) + '.tmp', mode='w+', dtype=np.uint64,
        shape=(len(cell_ids),),
    )
    for start in range(0, len(cell_ids), 50000):
        stop = min(start + 50000, len(cell_ids))
        left = int(pointers[start])
        right = int(pointers[stop])
        values = handle['X/data'][left:right]
        indices = handle['X/indices'][left:right]
        assert np.isfinite(values).all() and (values >= 0).all()
        assert np.equal(values, np.floor(values)).all()
        assert values.max(initial=0) <= np.iinfo(np.uint32).max
        assert indices.min(initial=0) >= 0 and indices.max(initial=0) < len(variables)
        block = sparse.csr_matrix(
            (values, indices, pointers[start:stop + 1] - left),
            shape=(stop - start, len(variables)),
        )
        assert block.has_canonical_format
        counts[start:stop] = block[:, target_positions].toarray().astype(np.uint32)
        totals[start:stop] = np.asarray(block.astype(np.float64).sum(axis=1)).ravel().astype(np.uint64)
    counts.flush()
    totals.flush()
    del counts, totals
    os.replace(str(count_path) + '.tmp', count_path)
    os.replace(str(total_path) + '.tmp', total_path)
    record = {
        'cells': len(cell_ids), 'all_genes': len(variables), 'target_genes': len(genes),
        'ordered_cell_sha256': hashlib.sha256(('\n'.join(cell_ids) + '\n').encode()).hexdigest(),
        'ordered_gene_sha256': hashlib.sha256(('\n'.join(variables.index.astype(str)) + '\n').encode()).hexdigest(),
        'target_gene_order_sha256': hashlib.sha256(('\n'.join(genes) + '\n').encode()).hexdigest(),
        'counts_are_raw_nonnegative_integers': True,
        'library_total_includes_all_genes': True,
    }
    (args.output / 'input_summary.json').write_text(json.dumps(record, indent=2) + '\n')
