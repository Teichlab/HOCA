import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")

import argparse
parser = argparse.ArgumentParser(description='Prepare the HVG-subset h5ad used as input for PCR benchmarking')
parser.add_argument('--input_h5ad_path','-i',type=str,required=True,help="input_h5ad_path")
parser.add_argument('--output_dir','-o',type=str,required=True,help="output_dir")
parser.add_argument('--batch_key','-b',type=str,required=True,help="obs key(s), comma-separated, used to build batch_use")
parser.add_argument('--hvgnum','-hvg',type=int,required=True,help="hvg number")

args = parser.parse_args()
input_h5ad_path=args.input_h5ad_path
output_dir=args.output_dir
batch_key=args.batch_key
hvgnum=args.hvgnum

import scanpy as sc
import gc

### set up dir
output_path=os.path.join(output_dir,'2_Processed')
os.makedirs(output_path, exist_ok=True)

adata=sc.read(input_h5ad_path,backed='r')

## build the batch key used for filtering
if ',' in batch_key:
    # multiple keys
    keys = batch_key.split(',')
    missing_keys = [k for k in keys if k not in adata.obs.columns]
    if missing_keys:
        raise ValueError(f"Missing keys in adata.obs: {missing_keys}")
    adata.obs['batch_use'] = adata.obs[keys].astype(str).agg('_'.join, axis=1)
else:
    # one key
    if batch_key not in adata.obs.columns:
        raise ValueError(f"'{batch_key}' not found in adata.obs")
    adata.obs['batch_use'] = adata.obs[batch_key].astype(str)

## remove batches below 10 cells
value_counts = adata.obs['batch_use'].value_counts()
valid_categories = value_counts[value_counts >= 10].index
print(f'The number of batches: {str(len(valid_categories))}')
mask=adata.obs['batch_use'].isin(valid_categories)

adata=adata[mask].to_memory()
max_value = adata.X.data.max()
print(max_value)

adata.X = adata.layers["counts"]
adata.var["mt"] = adata.var_names.str.startswith("MT-")
adata.var["ribo"] = adata.var_names.str.startswith(("RPS", "RPL"))
adata.var["hb"] = adata.var_names.str.contains("^HB[^(P)]")
sc.pp.calculate_qc_metrics(
    adata, qc_vars=["mt", "ribo", "hb"], inplace=True, log1p=True
)
sc.pp.filter_cells(adata, min_genes=100)
sc.pp.filter_genes(adata, min_cells=3)
adata.raw=adata.copy()
sc.pp.normalize_total(adata,target_sum=10000)
sc.pp.log1p(adata)

### hvg
import sys
sys.path.append(f"{HOCA_DATA}/HOCA/HOCA/Marker")
from TCRBCR_genes import IG_genes

# remove IG, mito, ribo and haemoglobin genes
mask1 = ~adata.var_names.isin(IG_genes)
mask2 =~((adata.var['mt']==True) | (adata.var['ribo']==True)  | (adata.var['hb']==True) )
adata_sub = sc.AnnData.concatenate(adata[:, mask1&mask2])
if "log1p" in adata_sub.uns.keys():
    del adata_sub.uns["log1p"]

## drop batches that fell below 10 cells after cell filtering
value_counts = adata_sub.obs['batch_use'].value_counts()
valid_categories = value_counts[value_counts >= 10].index
print(f'The number of batches: {str(len(valid_categories))}')
mask=adata_sub.obs['batch_use'].isin(valid_categories)
adata_sub=sc.AnnData.concatenate(adata_sub[mask])

sc.pp.filter_genes(adata_sub, min_cells=3)

# compute HVGs
sc.pp.highly_variable_genes(
    adata_sub,
    batch_key='study_id_raw',
    n_top_genes=hvgnum,
    flavor='seurat_v3',
    layer='counts',
    subset=True,
)

# extract HVG list
hvgs = adata_sub.var_names.tolist()

# free memory
del adata_sub
gc.collect()
# subset original adata
adata = sc.AnnData.concatenate(adata[:, hvgs])
print(adata.shape)

## keep raw counts for the HVGs only
tmp=adata.raw.to_adata()
gc.collect()
adata.raw=tmp[:,adata.var.index].copy()
adata.write(os.path.join(output_path, f'processed_hvg{str(hvgnum)}.h5ad'),compression='gzip')
