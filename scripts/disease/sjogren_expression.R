args <- commandArgs(trailingOnly=TRUE)
input_dir <- normalizePath(args[1])
output_dir <- normalizePath(args[2])
stopifnot(file.exists(file.path(input_dir,'READY_INPUTS.json')))
suppressPackageStartupMessages({
  library(Matrix)
  library(DESeq2)
  library(clusterProfiler)
  library(jsonlite)
  library(digest)
})
set.seed(100)
ready <- read_json(file.path(input_dir,'READY_INPUTS.json'),simplifyVector=TRUE)
paths <- ready$expression_inputs
stopifnot(all(c('counts','metadata','genes') %in% names(paths)))
metadata <- read.delim(file.path(input_dir,'current_pseudobulk_metadata.tsv'),row.names=1,check.names=FALSE)
gene_table <- read.delim(file.path(input_dir,'current_pseudobulk_genes.tsv'),check.names=FALSE)
genes <- if ('gene' %in% names(gene_table)) gene_table$gene else gene_table$gene_symbol
counts <- as.matrix(readMM(file.path(input_dir,'current_pseudobulk_counts.mtx')))
stopifnot(nrow(counts)==length(genes),ncol(counts)==nrow(metadata),!anyDuplicated(genes),!anyDuplicated(rownames(metadata)))
stopifnot(all(is.finite(counts)),all(counts>=0),all(counts==round(counts)),max(counts)<.Machine$integer.max)
rownames(counts) <- genes
colnames(counts) <- rownames(metadata)
stopifnot(all(metadata$condition %in% c('control','case')))
metadata$condition <- factor(metadata$condition,levels=c('control','case'))
stopifnot(any(c('study_current','study') %in% names(metadata)))
options(mc.cores=1)
BiocParallel::register(BiocParallel::SerialParam())
stopifnot('donor_key_current' %in% names(metadata),'celltype_level3' %in% names(metadata),'psbulk_n_cells' %in% names(metadata))
metadata$log10_n_cells <- log10(metadata$psbulk_n_cells)
if ('study_current' %in% names(metadata)) stopifnot(length(unique(metadata$study_current))==1,grepl('Nayar',metadata$study_current[1],fixed=TRUE))
if ('study' %in% names(metadata)) stopifnot(length(unique(metadata$study))==1,grepl('Nayar',metadata$study[1],fixed=TRUE))
hallmark <- read.delim(file.path(output_dir,'reference/MSigDB_2025.1.Hs_Hallmark.tsv'),check.names=FALSE)
hallmark <- unique(hallmark[,c('gs_name','gene_symbol')])
stopifnot(length(unique(hallmark$gs_name))==50)
all_terms <- sort(unique(hallmark$gs_name))
dir.create(file.path(output_dir,'tables'),showWarnings=FALSE)
dir.create(file.path(output_dir,'tables/per_celltype'),showWarnings=FALSE)
run_info <- list()
de_results <- list()
gsea_results <- list()
gene_eligibility <- list()
gene_set_eligibility <- list()
for (celltype in sort(unique(metadata$celltype_level3))) {
 set.seed(100)
 all_m <- metadata[metadata$celltype_level3==celltype,,drop=FALSE]
 m <- droplevels(all_m[all_m$psbulk_n_cells>=10,,drop=FALSE])
 n0 <- sum(m$condition=='control')
 n1 <- sum(m$condition=='case')
 d0 <- length(unique(m$donor_key_current[m$condition=='control']))
 d1 <- length(unique(m$donor_key_current[m$condition=='case']))
 info <- data.frame(celltype=celltype,scope='Nayar_unsorted',n_control=n0,n_case=n1,n_donors_control=d0,n_donors_case=d1,pseudobulks_below_10cells=nrow(all_m)-nrow(m),input_genes=nrow(counts),filtered_genes=NA_integer_,finite_pvalues=NA_integer_,finite_adjusted_pvalues=NA_integer_,DEG_FDR05=NA_integer_,up_FDR05=NA_integer_,down_FDR05=NA_integer_,design=NA_character_,size_factor_method=NA_character_,dispersion_fit_type=NA_character_,status='insufficient_donors',error=NA_character_)
 if (min(d0,d1)<2) {
  run_info[[length(run_info)+1]] <- info
  next
 }
 if (anyDuplicated(m$donor_key_current)) {
  info$status <- 'duplicate_donor_pseudobulks'
  run_info[[length(run_info)+1]] <- info
  next
 }
 x <- counts[,rownames(m),drop=FALSE]
 keep_gene <- rowSums(x>=5)>=2
 gene_eligibility[[length(gene_eligibility)+1]] <- data.frame(celltype=celltype,gene=rownames(x),passed_expression_filter=keep_gene)
 x <- x[keep_gene,,drop=FALSE]
 info$filtered_genes <- nrow(x)
 if (nrow(x)==0) {
  info$status <- 'no_genes_after_expression_filter'
  run_info[[length(run_info)+1]] <- info
  next
 }
 terms <- character()
 if (all(is.finite(m$log10_n_cells)) && length(unique(m$log10_n_cells))>1) {
  candidate <- model.matrix(~log10_n_cells+condition,m)
  if (qr(candidate)$rank==ncol(candidate) && nrow(candidate)>ncol(candidate)) terms <- 'log10_n_cells'
 }
 design <- reformulate(c(terms,'condition'))
 mm <- model.matrix(design,m)
 stopifnot(qr(mm)$rank==ncol(mm),nrow(mm)>ncol(mm))
 info$design <- paste(deparse(design),collapse='')
 storage.mode(x) <- 'integer'
 dds <- DESeqDataSetFromMatrix(x,m,design=design)
 size_factor_method <- 'ratio'
 first_error <- NULL
 fit <- tryCatch(DESeq(dds,quiet=TRUE),error=function(e) {first_error <<- conditionMessage(e);NULL})
 if (is.null(fit)) {
  size_factor_method <- 'poscounts'
  fit <- tryCatch(DESeq(dds,quiet=TRUE,sfType='poscounts'),error=function(e) {info$error <<- paste(first_error,conditionMessage(e),sep=' | ');NULL})
 }
 if (is.null(fit)) {info$status <- 'DESeq2_error';run_info[[length(run_info)+1]] <- info;next}
 info$size_factor_method <- size_factor_method
 dispersion_fit_type <- attr(dispersionFunction(fit),'fitType')
 info$dispersion_fit_type <- if (is.null(dispersion_fit_type)) NA_character_ else as.character(dispersion_fit_type)
 result <- as.data.frame(results(fit,name='condition_case_vs_control'))
 result$gene <- rownames(result);result$celltype <- celltype;result$scope <- 'Nayar_unsorted'
 result$n_control <- n0;result$n_case <- n1
 info$finite_pvalues <- sum(is.finite(result$pvalue))
 info$finite_adjusted_pvalues <- sum(is.finite(result$padj))
 info$DEG_FDR05 <- sum(result$padj<.05,na.rm=TRUE)
 info$up_FDR05 <- sum(result$padj<.05 & result$log2FoldChange>0,na.rm=TRUE)
 info$down_FDR05 <- sum(result$padj<.05 & result$log2FoldChange<0,na.rm=TRUE)
 info$status <- 'ok'
 de_results[[length(de_results)+1]] <- result
 slug <- gsub('[^A-Za-z0-9]+','_',celltype)
 write.table(result,gzfile(file.path(output_dir,'tables/per_celltype',paste0(slug,'_DESeq2.tsv.gz')),'wt'),sep='\t',row.names=FALSE,quote=FALSE)
 ranks <- sort(setNames(result$stat,result$gene)[is.finite(result$stat)],decreasing=TRUE)
 sizes <- vapply(all_terms,function(term) sum(hallmark$gs_name==term & hallmark$gene_symbol %in% names(ranks)),integer(1))
 eligibility <- data.frame(celltype=celltype,ID=all_terms,genes_in_ranked_universe=sizes,eligible=sizes>=10 & sizes<=500,status=ifelse(sizes<10,'fewer_than_10_genes',ifelse(sizes>500,'more_than_500_genes','eligible')))
 set.seed(100)
 gsea <- tryCatch(as.data.frame(GSEA(geneList=ranks,TERM2GENE=hallmark,minGSSize=10,maxGSSize=500,pvalueCutoff=1,pAdjustMethod='BH',verbose=FALSE,seed=FALSE,by='fgsea')),error=function(e) {info$error <<- conditionMessage(e);NULL})
 if (is.null(gsea)) info$status <- 'DESeq2_ok_GSEA_error'
 else if (nrow(gsea)>0) {gsea$celltype <- celltype;gsea$scope <- 'Nayar_unsorted';gsea_results[[length(gsea_results)+1]] <- gsea}
 gene_set_eligibility[[length(gene_set_eligibility)+1]] <- eligibility
 run_info[[length(run_info)+1]] <- info
 write.table(do.call(rbind,run_info),file.path(output_dir,'tables/model_run_info.tsv'),sep='\t',row.names=FALSE,quote=FALSE)
 message(celltype,' | ',n0,'/',n1,' donors | ',nrow(result),' genes | DEGs ',info$DEG_FDR05)
}
write.table(do.call(rbind,run_info),file.path(output_dir,'tables/model_run_info.tsv'),sep='\t',row.names=FALSE,quote=FALSE)
if (length(de_results)) write.table(do.call(rbind,de_results),gzfile(file.path(output_dir,'tables/Nayar_DESeq2.tsv.gz'),'wt'),sep='\t',row.names=FALSE,quote=FALSE)
if (length(gsea_results)) write.table(do.call(rbind,gsea_results),file.path(output_dir,'tables/Nayar_Hallmark_GSEA.tsv'),sep='\t',row.names=FALSE,quote=FALSE)
if (length(gene_eligibility)) write.table(do.call(rbind,gene_eligibility),gzfile(file.path(output_dir,'tables/gene_eligibility.tsv.gz'),'wt'),sep='\t',row.names=FALSE,quote=FALSE)
if (length(gene_set_eligibility)) {
 eligibility <- do.call(rbind,gene_set_eligibility)
 gs <- if (length(gsea_results)) do.call(rbind,gsea_results) else data.frame()
 if (nrow(gs)) {
  gs <- merge(eligibility,gs,by=c('celltype','ID'),all.x=TRUE,sort=FALSE)
  gs$status <- ifelse(!gs$eligible,gs$status,ifelse(is.finite(gs$p.adjust),'tested','not_returned'))
 } else {
  gs <- eligibility
  gs$NES <- NA_real_
  gs$pvalue <- NA_real_
  gs$p.adjust <- NA_real_
 }
 write.table(gs,file.path(output_dir,'tables/Nayar_all50_Hallmarks.tsv'),sep='\t',row.names=FALSE,quote=FALSE)
}
writeLines(capture.output(sessionInfo()),file.path(output_dir,'provenance/R_session.txt'))
write_json(list(status='COMPLETE',seed=100,primary_study='Nayar',clinical_case='Sjogrens disease',clinical_control='Sicca syndrome',input_genes=nrow(counts),input_pseudobulks=ncol(counts),celltypes=length(unique(metadata$celltype_level3)),Hallmark_sets=50,min_cells=10,min_independent_donors_per_arm=2,expression_gene_filter='at least 5 counts in at least 2 pseudobulks',ranking='DESeq2 Wald statistic',GSEA_method='fgsea',GSEA_minGSSize=10,GSEA_maxGSSize=500,GSEA_BH_within_celltype=TRUE,DESeq2=as.character(packageVersion('DESeq2')),clusterProfiler=as.character(packageVersion('clusterProfiler')),fgsea=as.character(packageVersion('fgsea'))),file.path(output_dir,'provenance/analysis_complete.json'),auto_unbox=TRUE,pretty=TRUE)
