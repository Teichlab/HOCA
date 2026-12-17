from pathlib import Path
from datetime import datetime, timezone
import dataclasses
import hashlib
import json
import logging
import os
import random
import sys
import time


import anndata as ad
import numpy as np
import pandas as pd
import torch
import gsMap
import gsMap.find_latent_representation as latent_module
from gsMap.config import FindLatentRepresentationsConfig, LatentToGeneConfig, GenerateLDScoreConfig, SpatialLDSCConfig
from gsMap.GNN.train import ModelTrainer
from gsMap.latent_to_gene import run_latent_to_gene
from gsMap.generate_ldscore import run_generate_ldscore
from gsMap.spatial_ldsc_multiple_sumstats import run_spatial_ldsc

directory = Path(os.environ['HOCA_GSMAP_WORKDIR']).expanduser().resolve()
input_directory = Path(os.environ['HOCA_GSMAP_INPUTS']).expanduser().resolve()
unit = sys.argv[1]
stage = sys.argv[2] if len(sys.argv) > 2 else 'all'
input_path = directory / 'inputs' / (unit + '.h5ad')
workdir = directory / 'results'
unit_dir = workdir / unit
unit_dir.mkdir(parents=True, exist_ok=True)
receipt_path = directory / 'receipts' / (unit + '.json')
resource = Path(os.environ['HOCA_DATA']) / 'analyses/scdrs/analyses/gsmap_gingiva_periodontitis/resources/gsMap_resource'
sumstats = input_directory / 'glide_dfss_eur_exact_LD_overlap.sumstats.gz'
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(message)s')
torch.set_num_threads(1)
random.seed(100)
np.random.seed(100)
torch.manual_seed(100)
torch.cuda.manual_seed_all(100)

original_seed_setter = latent_module.set_seed

def set_hoca_seed(ignored_seed):
    original_seed_setter(100)

latent_module.set_seed = set_hoca_seed
original_get_latent = ModelTrainer.get_latent

def preserve_gnn_checkpoint(trainer):
    torch.save({'state_dict': trainer.model.state_dict(), 'seed': 100, 'parameters': dataclasses.asdict(trainer.params), 'annotation': None}, unit_dir / 'GAT_AE_seed100.pt')
    return original_get_latent(trainer)

ModelTrainer.get_latent = preserve_gnn_checkpoint
fingerprint = hashlib.sha256(input_path.read_bytes()).hexdigest()
input_data = ad.read_h5ad(input_path)
assert input_data.n_obs >= 100
assert input_data.obs['donor_id'].nunique() == 1
assert input_data.obs_names.is_unique and input_data.var_names.is_unique
spot_order = input_data.obs_names.tolist()
input_spot_hash = hashlib.sha256('\n'.join(spot_order).encode()).hexdigest()
receipt = {'unit': unit, 'status': 'RUNNING', 'stage': 'starting', 'started_utc': datetime.now(timezone.utc).isoformat(), 'input_sha256': fingerprint, 'spot_order_sha256': input_spot_hash, 'n_input_spots': input_data.n_obs, 'n_input_genes': input_data.n_vars, 'gsMAP_version': gsMap.__version__, 'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__, 'pandas': pd.__version__, 'seed': 100, 'annotation': None, 'GPU_visible': os.environ.get('CUDA_VISIBLE_DEVICES'), 'GPU_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, 'GPU_physical_uuid': str(torch.cuda.get_device_properties(0).uuid) if torch.cuda.is_available() else None, 'core_recomputed': True, 'resource': str(resource), 'stages_complete': [], 'stages_executed_this_invocation': []}
if receipt_path.exists():
    previous = json.loads(receipt_path.read_text())
    assert previous['input_sha256'] == fingerprint
    receipt['stages_complete'] = previous.get('stages_complete', [])
    for field in ['latent_parameters','n_GSS_genes','n_score_spots','n_missing_score_spots','score_path']:
        if field in previous:
            receipt[field] = previous[field]
receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
started = time.monotonic()
try:
    latent_config = FindLatentRepresentationsConfig(workdir=str(workdir), sample_name=unit, input_hdf5_path=str(input_path), annotation=None, data_layer='counts', epochs=300, feat_cell=3000, n_comps=50, n_neighbors=10, convergence_threshold=1e-4)
    if 'latent' not in receipt['stages_complete']:
        if not torch.cuda.is_available():
            raise RuntimeError('GAT-AE training requires an available GPU.')
        receipt['stage'] = 'GAT_AE_latent'
        receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
        latent_module.run_find_latent_representation(latent_config)
        latent = ad.read_h5ad(latent_config.hdf5_with_latent_path)
        assert latent.obs_names.tolist() == spot_order
        assert np.isfinite(latent.obsm['latent_GVAE']).all()
        receipt['latent_parameters'] = dataclasses.asdict(latent_config)
        receipt['stages_complete'].append('latent')
        receipt['stages_executed_this_invocation'].append('latent')
        receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
    gene_config = LatentToGeneConfig(workdir=str(workdir), sample_name=unit, annotation=None, latent_representation='latent_GVAE', num_neighbour=10, num_neighbour_spatial=21)
    if 'GSS' not in receipt['stages_complete']:
        receipt['stage'] = 'native_GSS'
        receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
        run_latent_to_gene(gene_config)
        scores = pd.read_feather(gene_config.mkscore_feather_path)
        assert scores.columns[1:].tolist() == spot_order
        assert np.isfinite(scores.iloc[:, 1:].to_numpy()).all()
        receipt['n_GSS_genes'] = len(scores)
        receipt['stages_complete'].append('GSS')
        receipt['stages_executed_this_invocation'].append('GSS')
        receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
    if stage != 'representation':
        ld_config = GenerateLDScoreConfig(workdir=str(workdir), sample_name=unit, chrom='all', bfile_root=str(resource / 'LD_Reference_Panel/1000G_EUR_Phase3_plink/1000G.EUR.QC'), keep_snp_root=str(resource / 'LDSC_resource/hapmap3_snps/hm'), gtf_annotation_file=str(resource / 'genome_annotation/gtf/gencode.v46lift37.basic.annotation.gtf'), baseline_annotation_dir=str(resource / 'quick_mode/baseline'), SNP_gene_pair_dir=str(resource / 'quick_mode/SNP_gene_pair'), ldscore_save_format='quick_mode', spots_per_chunk=100)
        if 'LD_resource_setup' not in receipt['stages_complete']:
            run_generate_ldscore(ld_config)
            receipt['stages_complete'].append('LD_resource_setup')
            receipt['stages_executed_this_invocation'].append('LD_resource_setup')
        if 'spatial_LDSC' not in receipt['stages_complete']:
            receipt['stage'] = 'fresh_spatial_LDSC'
            receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
            ldsc_config = SpatialLDSCConfig(workdir=str(workdir), sample_name=unit, trait_name='glide_dfss_eur', sumstats_file=str(sumstats), w_file=str(resource / 'LDSC_resource/weights_hm3_no_hla/weights.'), num_processes=2, n_blocks=200, use_additional_baseline_annotation=False, ldscore_save_format='quick_mode', spots_per_chunk_quick_mode=100, snp_gene_weight_adata_path=str(resource / 'quick_mode/snp_gene_weight_matrix.h5ad'))
            run_spatial_ldsc(ldsc_config)
            result = pd.read_csv(ldsc_config.get_ldsc_result_file('glide_dfss_eur'))
            assert set(result['spot']).issubset(set(spot_order))
            assert not result['spot'].duplicated().any()
            assert np.isfinite(result[['beta', 'se', 'z', 'p']].to_numpy()).all()
            receipt['n_score_spots'] = len(result)
            receipt['n_missing_score_spots'] = len(spot_order) - len(result)
            receipt['score_path'] = str(ldsc_config.get_ldsc_result_file('glide_dfss_eur'))
            receipt['stages_complete'].append('spatial_LDSC')
            receipt['stages_executed_this_invocation'].append('spatial_LDSC')
        receipt['status'] = 'COMPLETE_CORE'
    else:
        receipt['status'] = 'COMPLETE_REPRESENTATION'
    receipt['elapsed_seconds_this_invocation'] = time.monotonic() - started
    receipt['completed_utc'] = datetime.now(timezone.utc).isoformat()
    receipt['stage'] = 'finished'
except Exception as error:
    receipt['status'] = 'FAILED'
    receipt['error'] = repr(error)
    raise
finally:
    receipt_path.write_text(json.dumps(receipt, indent=2, default=str) + '\n')
