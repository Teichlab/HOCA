source(file.path(Sys.getenv("HOCA_REPO"), "scripts", "hoca_current_io.R"))

suppressPackageStartupMessages({library(miloR);library(SingleCellExperiment);library(data.table);library(BiocParallel);library(jsonlite)})
set.seed(100)
out <- '${HOCA_DATA}/analyses/HOCA_all_affected_refresh/fib_immune/milo'
source <- '${HOCA_DATA}/atlas/figure_sources/ED5_ASIP_node45_update/producers/ExtendedData5e/analysis/current_milo_object.rds'
milo <- readRDS(source)
meta <- fread(file.path(out,'current_cohort_cells.tsv.gz'),data.table=FALSE)
design <- fread(file.path(out,'current_eligible_design.tsv'),data.table=FALSE)
stopifnot(setequal(colnames(milo),meta$cell_id))
meta <- meta[match(colnames(milo),meta$cell_id),]
stopifnot(identical(meta$cell_id,colnames(milo)))
meta$condition<-factor(meta$condition,levels=c('Normal','Periodontitis'))
colData(milo)$fib_state<-meta$celltype_level4
colData(milo)$condition<-meta$condition
milo<-countCells(milo,samples='sample_id',meta.data=as.data.frame(colData(milo)))
design$condition<-factor(design$condition,levels=c('Normal','Periodontitis'))
design$study_display<-design$study
design$study<-factor(paste0('S',match(design$study,sort(unique(design$study)))))
rownames(design)<-design$sample_id
matched_studies<-names(which(tapply(design$condition,design$study_display,function(x)length(unique(x)))==2))
matched<-design[design$study_display %in% matched_studies,,drop=FALSE];matched$study<-droplevels(matched$study)
stopifnot(nrow(design)==29,nrow(matched)==25)
stopifnot(qr(model.matrix(~study+condition,design))$rank==ncol(model.matrix(~study+condition,design)))
write.csv(design,file.path(out,'tables/current29_design.csv'),row.names=FALSE)
write.csv(matched,file.path(out,'tables/current25_matched_design.csv'),row.names=FALSE)
results<-list()
for(name in c('primary_current29','source_adjusted_current29','matched_source25')) {
 message('FIT ',name)
 set.seed(100)
 dd<-if(name=='matched_source25')matched else design
 formula<-if(name=='primary_current29')~condition else ~study+condition
 results[[name]]<-miloR::testNhoods(milo,design=formula,design.df=dd,model.contrasts='conditionPeriodontitis',min.mean=0,norm.method='TMM',fdr.weighting='graph-overlap',robust=TRUE,reduced.dim='X_scVI',BPPARAM=SerialParam(RNGseed=100))
}
nh<-nhoods(milo);coord<-reducedDim(milo,'UMAP')
labs<-sort(unique(meta$celltype_level4))
A<-Matrix::sparseMatrix(i=seq_len(nrow(meta)),j=match(meta$celltype_level4,labs),x=1,dims=c(nrow(meta),length(labs)))
Y<-as.matrix(Matrix::t(nh)%*%A);colnames(Y)<-labs
write.csv(Y,file.path(out,'tables/current_neighbourhood_state_counts.csv'),row.names=FALSE)

annot<-lapply(seq_len(ncol(nh)),function(i) {
 cells<-which(nh[,i]>0);st<-sort(table(meta$celltype_level4[cells]),decreasing=TRUE)
 data.frame(Nhood=i,n_cells_nhood=length(cells),dominant_fib_state=names(st)[1],dominant_fib_state_fraction=as.numeric(st[1])/length(cells),UMAP1=mean(coord[cells,1]),UMAP2=mean(coord[cells,2]))
})
annot<-do.call(rbind,annot)
write.csv(annot,file.path(out,'tables/current_neighbourhood_annotation.csv'),row.names=FALSE)
summaries<-list()
for(name in names(results)) {
 r<-merge(annot,results[[name]],by='Nhood',all.x=TRUE,sort=FALSE);r<-r[match(seq_len(ncol(nh)),r$Nhood),]
 r$tested<-!is.na(r$PValue);r$DA_direction<-'not_significant'
 r$DA_direction[!r$tested]<-'not_tested'
 r$DA_direction[which(r$SpatialFDR<=.1 & r$logFC>0)]<-'Periodontitis_enriched'
 r$DA_direction[which(r$SpatialFDR<=.1 & r$logFC<0)]<-'Normal_enriched'
 write.csv(r,file.path(out,'tables',paste0(name,'_all_neighbourhoods.csv')),row.names=FALSE)
 summaries[[name]]<-data.frame(model=name,libraries=if(name=='matched_source25')25 else 29,neighbourhoods=nrow(r),tested=sum(r$tested),Normal_enriched=sum(r$DA_direction=='Normal_enriched'),Periodontitis_enriched=sum(r$DA_direction=='Periodontitis_enriched'))
}
write.csv(do.call(rbind,summaries),file.path(out,'tables/current_model_summary.csv'),row.names=FALSE)
saveRDS(list(milo=milo,results=results,design=design),file.path(out,'analysis/current_models.rds'))
write_json(list(status='COMPLETE_CURRENT_METADATA_MILO_MODELS',seed=100,registered_graph_and_neighbourhoods_retained=TRUE,current_sample_id_counts_recomputed=TRUE,annotation_from_current_J01=TRUE,model_libraries=29,matched_libraries=25,graph_cells=ncol(milo),fixed_neighbourhoods=ncol(nh),models_fit_in_this_process=3),file.path(out,'receipts/COMPLETE.json'),pretty=TRUE,auto_unbox=TRUE)

