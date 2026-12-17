from pathlib import Path
import argparse
import datetime
import gc
import hashlib
import json
import os
import random
import sys
import time
import traceback
import warnings

parser = argparse.ArgumentParser()
parser.add_argument('--input', required=True)
parser.add_argument('--output', required=True)
args = parser.parse_args()

input_directory = Path(args.input).resolve()
P = Path(args.output).resolve()
assert P != input_directory and not P.is_relative_to(input_directory)
for name in ['figures', 'tables', 'receipts', 'metrics', 'arrays', 'runtime_cache']:
    (P / name).mkdir(parents=True, exist_ok=True)

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['JAX_PLATFORM_NAME'] = 'cpu'
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['MKL_NUM_THREADS'] = '4'
os.environ['OPENBLAS_NUM_THREADS'] = '4'
os.environ['NUMBA_NUM_THREADS'] = '4'
os.environ['MPLCONFIGDIR'] = str(P / 'runtime_cache/matplotlib')
os.environ['NUMBA_CACHE_DIR'] = str(P / 'runtime_cache/numba')
os.environ['JAX_COMPILATION_CACHE_DIR'] = str(P / 'runtime_cache/jax')

code_directory = Path(__file__).resolve().parent
sys.path.insert(0, str(code_directory))
sys.path.insert(0, str(code_directory.parent))
import cohort_io
from cohort_io import input_path
cohort_io.register_backend_directory(P, input_directory)

import numpy as np
import pandas as pd
import scib_metrics
from scib_metrics.nearest_neighbors import NeighborsResults, pynndescent
from kbet_diffusion_seed100_adapter import kbet_diffusion_seed100

random.seed(100)
np.random.seed(100)

protocol_path = input_path(P / 'reference/PROTOCOL.json')
protocol = json.loads(protocol_path.read_text())
assert protocol['seed'] == 100
assert protocol['recompute_all_ten_components'] is True

manifest = pd.read_csv(
    Path(os.environ['HOCA_REPO']) / 'metadata/cohort_inputs/benchmark_fit_inputs.tsv',
    sep='\t',
)
for item in manifest.itertuples(index=False):
    path = input_path(P / item.path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == item.sha256, item.path

cohort = pd.read_csv(input_path(P / 'tables/current_fixed_evaluation_metadata.tsv.gz'), sep='\t')
assert len(cohort) == 20000 and cohort.cell_id.is_unique
nested_rows = np.flatnonzero(cohort.in_asw_bras_sample.to_numpy(dtype=bool))
assert len(nested_rows) == 10000
labels = cohort.celltype_level3.to_numpy(dtype=str)
label_sha256 = hashlib.sha256(('\n'.join(labels) + '\n').encode()).hexdigest()
pca_baseline = np.load(input_path(P / 'representations/pca_fixed20000.npy'), allow_pickle=False)

method_labels = {
    'scvi': 'scVI',
    'harmony': 'Harmony',
    'scanorama': 'Scanorama',
    'liger': 'LIGER',
    'seurat_rpca': 'Seurat RPCA',
    'scalex': 'SCALEX',
    'combat': 'ComBat',
    'pca': 'Unintegrated PCA',
}
source_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
start_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
progress = {
    'project': 'HOCA',
    'pid': os.getpid(),
    'started_utc': start_utc,
    'backend_sha256': source_hash,
    'protocol_sha256': hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
    'status': 'running',
    'stage': 'initialization',
    'completed_methods': [],
}
(P / 'receipts/RUN_STATUS.json').write_text(json.dumps(progress, indent=2) + '\n')
print(json.dumps(progress), flush=True)

all_rows = []
all_resolution = []
all_warnings = []
all_calls = []

for method in protocol['methods']:
    method_dir = P / 'metrics' / method
    method_dir.mkdir(exist_ok=True)
    completed = input_path(method_dir / 'COMPLETE.json')
    if completed.is_file() and json.loads(completed.read_text()).get('label_sha256') == label_sha256:
        receipt = json.loads(completed.read_text())
        assert receipt['protocol_sha256'] == progress['protocol_sha256']
        for item in receipt['outputs']:
            out_file = input_path(method_dir / item['name'])
            assert hashlib.sha256(out_file.read_bytes()).hexdigest() == item['sha256']
        all_rows.extend(pd.read_csv(input_path(method_dir / 'raw_components.tsv'), sep='\t').to_dict('records'))
        all_resolution.extend(pd.read_csv(input_path(method_dir / 'leiden_resolution_grid.tsv'), sep='\t').to_dict('records'))
        all_calls.extend(pd.read_csv(input_path(method_dir / 'official_calls.tsv'), sep='\t').to_dict('records'))
        warnings_path = input_path(method_dir / 'official_warnings.tsv')
        if warnings_path.stat().st_size > 50:
            all_warnings.extend(pd.read_csv(warnings_path, sep='\t').to_dict('records'))
        progress['completed_methods'].append(method)
        print(method + ': verified completed metric checkpoint', flush=True)
        continue

    embedding = np.load(input_path(P / 'representations' / f'{method}_fixed20000.npy'), allow_pickle=False)
    assert embedding.shape[0] == 20000 and np.isfinite(embedding).all()
    progress.update({
        'method': method,
        'stage': 'pynndescent90',
        'updated_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    })
    (P / 'receipts/RUN_STATUS.json').write_text(json.dumps(progress, indent=2) + '\n')
    neighbor_start = time.monotonic()
    raw = pynndescent(embedding, n_neighbors=90, random_state=100, n_jobs=4)
    neighbors90 = NeighborsResults(
        indices=np.asarray(raw.indices, dtype=np.int32),
        distances=np.asarray(raw.distances, dtype=np.float32),
    )
    neighbors15 = NeighborsResults(indices=neighbors90.indices[:, :15], distances=neighbors90.distances[:, :15])
    neighbors50 = NeighborsResults(indices=neighbors90.indices[:, :50], distances=neighbors90.distances[:, :50])
    np.savez_compressed(method_dir / 'neighbors90.npz', indices=neighbors90.indices, distances=neighbors90.distances)
    method_calls = [{
        'method': method,
        'batch_key': 'shared',
        'metric': 'Neighbors90',
        'official_function': 'pynndescent',
        'seconds': time.monotonic() - neighbor_start,
        'status': 'computed',
        'error': '',
    }]
    method_warnings = []
    resolution_rows = []
    for resolution in np.round(np.arange(0.2, 2.01, 0.2), 1):
        progress.update({
            'stage': 'Leiden_NMI_ARI',
            'resolution': float(resolution),
            'updated_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        })
        (P / 'receipts/RUN_STATUS.json').write_text(json.dumps(progress, indent=2) + '\n')
        call_start = time.monotonic()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            concordance = scib_metrics.nmi_ari_cluster_labels_leiden(
                neighbors15, labels, optimize_resolution=False,
                resolution=float(resolution), n_jobs=1, seed=100,
            )
        resolution_rows.append({
            'method': method,
            'resolution': float(resolution),
            'nmi': float(concordance['nmi']),
            'ari': float(concordance['ari']),
        })
        method_calls.append({
            'method': method,
            'batch_key': 'shared',
            'metric': f'Leiden_{resolution:.1f}',
            'official_function': 'nmi_ari_cluster_labels_leiden',
            'seconds': time.monotonic() - call_start,
            'status': 'computed',
            'error': '',
        })
        method_warnings.extend(
            {
                'method': method,
                'batch_key': 'shared',
                'metric': f'Leiden_{resolution:.1f}',
                'category': w.category.__name__,
                'message': str(w.message),
            }
            for w in caught
        )
    selected = pd.DataFrame(resolution_rows).sort_values(
        ['nmi', 'ari', 'resolution'], ascending=[False, False, True]
    ).iloc[0]
    method_rows = []
    shared_values = {'Leiden NMI': float(selected.nmi), 'Leiden ARI': float(selected.ari)}
    for batch_key in ['study', 'sample_id']:
        batches = cohort[batch_key].to_numpy(dtype=str)
        metric_plan = [
            ('Isolated labels', 'isolated_labels', 'Bio conservation'),
            ('Leiden NMI', None, 'Bio conservation'),
            ('Leiden ARI', None, 'Bio conservation'),
            ('Silhouette label', 'silhouette_label', 'Bio conservation'),
            ('cLISI', 'clisi_knn', 'Bio conservation'),
            ('BRAS', 'bras', 'Batch correction'),
            ('iLISI', 'ilisi_knn', 'Batch correction'),
            ('KBET', 'kbet_per_label', 'Batch correction'),
            ('Graph connectivity', 'graph_connectivity', 'Batch correction'),
            ('PCR comparison', 'pcr_comparison', 'Batch correction'),
        ]
        for metric, function_name, category in metric_plan:
            progress.update({
                'stage': metric,
                'batch_key': batch_key,
                'updated_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            })
            (P / 'receipts/RUN_STATUS.json').write_text(json.dumps(progress, indent=2) + '\n')
            if metric in shared_values:
                value = shared_values[metric]
                status = 'computed_shared_between_batch_definitions'
                error = ''
            else:
                call_start = time.monotonic()
                error = ''
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    try:
                        if metric == 'Isolated labels':
                            value = float(scib_metrics.isolated_labels(embedding[nested_rows], labels[nested_rows], batches[nested_rows]))
                        elif metric == 'Silhouette label':
                            value = float(scib_metrics.silhouette_label(embedding[nested_rows], labels[nested_rows]))
                        elif metric == 'cLISI':
                            value = float(scib_metrics.clisi_knn(neighbors90, labels))
                        elif metric == 'BRAS':
                            value = float(scib_metrics.bras(embedding[nested_rows], labels[nested_rows], batches[nested_rows]))
                        elif metric == 'iLISI':
                            value = float(scib_metrics.ilisi_knn(neighbors90, batches))
                        elif metric == 'KBET':
                            with kbet_diffusion_seed100(method_dir / f'{batch_key}_diffusion_seed100_calls.json'):
                                value, kbet_details = scib_metrics.kbet_per_label(neighbors50, batches, labels, return_df=True)
                            value = float(value)
                            kbet_details.to_csv(method_dir / f'{batch_key}_kbet_per_label.tsv', sep='\t', index=False)
                        elif metric == 'Graph connectivity':
                            value = float(scib_metrics.graph_connectivity(neighbors15, labels))
                        elif metric == 'PCR comparison':
                            value = float(scib_metrics.pcr_comparison(pca_baseline, embedding, batches, categorical=True))
                        else:
                            raise AssertionError(metric)
                        status = 'computed' if np.isfinite(value) else 'official_returned_NA'
                    except Exception as exc:
                        value = np.nan
                        status = 'official_call_failed'
                        error = repr(exc)
                        (method_dir / f'{batch_key}_{function_name}_error.txt').write_text(traceback.format_exc())
                method_warnings.extend(
                    {
                        'method': method,
                        'batch_key': batch_key,
                        'metric': metric,
                        'category': w.category.__name__,
                        'message': str(w.message),
                    }
                    for w in caught
                )
                method_calls.append({
                    'method': method,
                    'batch_key': batch_key,
                    'metric': metric,
                    'official_function': function_name,
                    'seconds': time.monotonic() - call_start,
                    'status': status,
                    'error': error,
                })
                print(f'{method} | {batch_key} | {metric}: {value} [{status}]', flush=True)
                if metric in ['Silhouette label', 'cLISI', 'Graph connectivity']:
                    shared_values[metric] = value
            method_rows.append({
                'method': method,
                'method_label': method_labels[method],
                'batch_key': batch_key,
                'category': category,
                'metric': metric,
                'value': value,
                'selected_leiden_resolution': float(selected.resolution),
                'status': status,
                'error': error,
                'n_evaluation': 10000 if metric in protocol['nested_metrics'] else 20000,
            })
            pd.DataFrame(method_rows).to_csv(method_dir / 'partial_components.tsv', sep='\t', index=False)
    pd.DataFrame(method_rows).to_csv(method_dir / 'raw_components.tsv', sep='\t', index=False)
    pd.DataFrame(resolution_rows).to_csv(method_dir / 'leiden_resolution_grid.tsv', sep='\t', index=False)
    pd.DataFrame(method_calls).to_csv(method_dir / 'official_calls.tsv', sep='\t', index=False)
    pd.DataFrame(method_warnings, columns=['method', 'batch_key', 'metric', 'category', 'message']).to_csv(
        method_dir / 'official_warnings.tsv', sep='\t', index=False
    )
    outputs = []
    for path in sorted(method_dir.glob('*')):
        if path.name != 'COMPLETE.json':
            outputs.append({
                'name': path.name,
                'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'bytes': path.stat().st_size,
            })
    (method_dir / 'COMPLETE.json').write_text(
        json.dumps(
            {
                'method': method,
                'label_sha256': label_sha256,
                'backend_sha256': source_hash,
                'protocol_sha256': progress['protocol_sha256'],
                'completed_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                'outputs': outputs,
            },
            indent=2,
        )
        + '\n'
    )
    all_rows.extend(method_rows)
    all_resolution.extend(resolution_rows)
    all_calls.extend(method_calls)
    all_warnings.extend(method_warnings)
    progress['completed_methods'].append(method)
    print(method + ': all official components finished', flush=True)
    del embedding, neighbors90, neighbors15, neighbors50, raw
    gc.collect()

metrics = pd.DataFrame(all_rows)
assert len(metrics) == 160
metrics.to_csv(P / 'tables/current_classic_scib_metrics_long.tsv', sep='\t', index=False)
pd.DataFrame(all_resolution).to_csv(P / 'tables/current_leiden_resolution_grid.tsv', sep='\t', index=False)
pd.DataFrame(all_calls).to_csv(P / 'tables/official_calls.tsv', sep='\t', index=False)
pd.DataFrame(all_warnings, columns=['method', 'batch_key', 'metric', 'category', 'message']).to_csv(
    P / 'tables/official_warnings.tsv', sep='\t', index=False
)
progress.update({
    'status': 'completed' if metrics.value.notna().all() else 'completed_with_NA',
    'stage': 'all_components_saved',
    'completed_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'raw_component_rows': len(metrics),
    'failed_calls': int(metrics.status.eq('official_call_failed').sum()),
})
(P / 'receipts/RUN_STATUS.json').write_text(json.dumps(progress, indent=2) + '\n')
print(json.dumps(progress), flush=True)
