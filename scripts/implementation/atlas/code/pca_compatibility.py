from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,time
import h5py,numpy as np,pandas as pd
from anndata.io import read_elem
P=Path(__file__).resolve().parents[1]
pin=json.loads((P/'reference/HEALTHY_ATLAS_INPUT.json').read_text())
source=Path(pin['path']);stat=source.stat()
previous=json.loads((P/'reference/CURRENT_RAW_CSR_DIGEST.json').read_text())
results={};start=time.monotonic()
with h5py.File(source,'r') as h:
 obs=h['obs'];cells=obs[obs.attrs['_index']].asstr()[:]
 cell_sha=hashlib.sha256(('\n'.join(cells)+'\n').encode()).hexdigest()
 assert cell_sha==pin['ordered_cell_sha256']
 features=read_elem(h['var'])
 old_genes=pd.read_csv(P/'inputs/PCA_source_gene_axis.tsv',sep='\t',dtype=str).set_index('ensembl_id')
 assert features.ensembl_id.is_unique
 np.testing.assert_array_equal(features.ensembl_id.astype(str),old_genes.index.astype(str))
 np.testing.assert_array_equal(features.index.astype(str),old_genes.gene_symbol.astype(str))
 gene_sha=hashlib.sha256(('\n'.join(features.index.astype(str))+'\n').encode()).hexdigest()
 for name in ['data','indices','indptr']:
  ds=h['X'][name];digest=hashlib.sha256()
  assert list(ds.shape)==previous[name]['shape'] and str(ds.dtype)==previous[name]['dtype']
  for first in range(0,len(ds),10000000):
   values=np.ascontiguousarray(ds[first:first+10000000])
   if name=='data':assert np.isfinite(values).all() and (values>=0).all() and np.array_equal(values,np.rint(values))
   digest.update(memoryview(values).cast('B'))
  results[name]={'shape':list(ds.shape),'dtype':str(ds.dtype),'sha256':digest.hexdigest()}
  assert results[name]==previous[name],name
  print(json.dumps({'verified_array':name,'elapsed_seconds':round(time.monotonic()-start,1)}),flush=True)
features.to_csv(P/'tables/current_all33570_gene_axis.tsv',sep='\t')
npz=P/'arrays/compatible_full_PCA100.npz'
with npz.open('rb') as f:pca_sha=hashlib.file_digest(f,'sha256').hexdigest()
checkpoint_identity=json.loads((P/'reference/PCA_CHECKPOINT_IDENTITY.json').read_text())
assert pca_sha==checkpoint_identity['sha256']

component=np.load(npz,allow_pickle=False)
assert component['X_pca'].shape==(674235,100) and component['loadings'].shape==(7500,100)
assert np.isfinite(component['X_pca']).all()
hvg=pd.read_csv(P/'inputs/PCA_source_HVG7500.tsv',sep='\t',dtype=str,index_col=0)
np.testing.assert_array_equal(component['ordered_gene_ids'],hvg.index)
assert len(set(hvg.index))==7500 and set(hvg.index)<=set(features.ensembl_id)
scope=json.loads((P/'reference/EXECUTED_GENE_SCOPE.json').read_text())
hvg_sha=hashlib.sha256(('\n'.join(component['ordered_gene_ids'])+'\n').encode()).hexdigest()
assert hvg_sha==scope['ordered_HVG_SHA256']
assert source.stat().st_mtime_ns==stat.st_mtime_ns
receipt={'project':'HOCA','status':'PASS_EXACT_RAW_CSR_CELLS_GENES_AND_SELECTED_PCA_COMPATIBILITY','current_atlas':str(source),'source_stat':{'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns,'inode':stat.st_ino},'current_ordered_cell_sha256':cell_sha,'current_ordered_gene_symbol_sha256':gene_sha,'current_ordered_Ensembl_id_sha256':hashlib.sha256(('\n'.join(features.ensembl_id.astype(str))+'\n').encode()).hexdigest(),'current_raw_CSR':results,'raw_CSR_exactly_equal_to_registered_PCA_input':True,'native_gene_symbols_exactly_equal_to_PCA_source':True,'native_index_is_gene_symbol_Ensembl_identity_checked':True,'compatible_PCA_path':str(npz.resolve()),'compatible_PCA_SHA256':pca_sha,'compatible_PCA_matches_pinned_checkpoint':True,'ordered_HVG_SHA256':hvg_sha,'PCA_cells':674235,'components':100,'HVGs':7500,'PCA_preprocessing_protocol':'reference/PCA_PROTOCOL.json','PCA_original_execution':'reference/PCA_SOURCE_EXECUTION.json','PCA_freshly_refit':False,'current_metadata_not_reused':True,'checked_UTC':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.monotonic()-start}
(P/'receipts/PCA_COMPATIBILITY.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps({'status':receipt['status'],'elapsed_seconds':receipt['elapsed_seconds']}),flush=True)
