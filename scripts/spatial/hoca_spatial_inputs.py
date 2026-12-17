from pathlib import Path
import hashlib
from functools import lru_cache
import json
import numpy as np
import pandas as pd


@lru_cache(maxsize=128)
def _stable_file_sha256(path, size, mtime_ns, ctime_ns):
    with Path(path).open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    after = Path(path).stat()
    return digest


def file_sha256(path):
    path = Path(path).resolve()
    before = path.stat()
    return _stable_file_sha256(str(path), before.st_size, before.st_mtime_ns, before.st_ctime_ns)


def reference_fingerprints(reference):
    counts = reference.X.tocsr().astype(np.float32, copy=False)
    labels = reference.obs.cell_type.astype(str).to_numpy()
    return {
        'ordered_cell_sha256': hashlib.sha256(('\n'.join(reference.obs_names) + '\n').encode()).hexdigest(),
        'ordered_gene_sha256': hashlib.sha256(('\n'.join(reference.var_names) + '\n').encode()).hexdigest(),
        'ordered_labels_sha256': hashlib.sha256(('\n'.join(labels) + '\n').encode()).hexdigest(),
        'counts_indptr_sha256': hashlib.sha256(counts.indptr.tobytes()).hexdigest(),
        'counts_indices_sha256': hashlib.sha256(counts.indices.tobytes()).hexdigest(),
        'counts_data_sha256': hashlib.sha256(counts.data.tobytes()).hexdigest(),
    }


def validate_reference(reference, reference_key, contracts):
    expected = contracts[reference_key]
    assert reference.shape == (expected['reference_cells'], expected['reference_genes'])
    assert reference.obs_names.is_unique and reference.var_names.is_unique
    assert reference.obs.cell_type.nunique() == expected['reference_labels']
    fingerprints = reference_fingerprints(reference)
    assert fingerprints == expected['matrix_fingerprints'], 'Reference cell, gene, label or count fingerprints differ.'
    return fingerprints


def resolve_reference(reference_key, directory, output_root, contracts):
    manifest = Path(output_root) / 'spatial/reference_preparation/reference_manifest.tsv'
    if manifest.is_file():
        outputs = pd.read_csv(manifest, sep='\t').set_index('reference_key')
        assert outputs.index.is_unique
        producer_key = reference_key
        if producer_key not in outputs.index:
            expected = contracts[reference_key]['matrix_fingerprints']
            equivalent_keys = [key for key in outputs.index
                               if contracts[key]['matrix_fingerprints'] == expected]
            producer_key = equivalent_keys[0] if equivalent_keys else None
        if producer_key is not None:
            row = outputs.loc[producer_key]
            path = Path(row.reference_path)
            identity = json.loads(Path(row.identity_path).read_text())
            assert identity['reference_key'] == producer_key
            assert file_sha256(path) == identity['reference_artifact_sha256']
            identity['prepared_reference_key'] = producer_key
            identity['reference_key'] = reference_key
            return path, identity
    directory = Path(directory)
    path = directory / 'inputs/ref.h5ad'
    identity = json.loads((directory / 'receipts/reference_identity.json').read_text())
    assert identity['reference_sha256'] == reference_key
    assert file_sha256(path) == reference_key
    identity['reference_key'] = reference_key
    identity['reference_artifact_sha256'] = reference_key
    return path, identity


def mapping_directory(entry, data_root, output_root):
    prepared = Path(output_root) / 'spatial/tacco_mapping' / entry.name
    if (prepared / 'receipts/mapping.json').is_file():
        return prepared
    return data_root / entry.directory


def verify_mapping_identity(mapped, receipt, reference_key, contracts):
    key = receipt.get('reference_key', receipt['reference_sha256'])
    artifact = receipt.get('reference_artifact_sha256', receipt['reference_sha256'])
    assert key == reference_key
    assert receipt['reference_sha256'] == artifact
    stored = mapped.uns if hasattr(mapped, 'uns') else mapped
    assert stored.get('reference_key', stored['reference_sha256']) == reference_key
    assert stored['reference_sha256'] == artifact
    if artifact != reference_key:
        assert receipt['reference_semantic_fingerprints'] == contracts[reference_key]['matrix_fingerprints']
    assert receipt['reference_cells'] == contracts[reference_key]['reference_cells']
    assert receipt['reference_native_labels'] == contracts[reference_key]['reference_labels']
