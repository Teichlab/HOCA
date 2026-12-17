source(file.path(Sys.getenv("HOCA_REPO"), "scripts", "hoca_current_io.R"))


args <- commandArgs(trailingOnly=TRUE)
root <- normalizePath(args[1])
model_id <- args[2]
library(jsonlite)
base <- '${HOCA_DATA}/analyses/workflows/cell_communication/revision'
.libPaths(c(file.path(base,'cellchat_final081026_v1/R_library'),.libPaths(),'${HOCA_DATA}/software/envs/dreamlet_1.8.0/lib/R/library'))
Sys.setenv(R_LIBS_USER=paste(.libPaths(),collapse=.Platform$path.sep))
suppressPackageStartupMessages(library(CellChat))
suppressPackageStartupMessages(library(Matrix))
suppressPackageStartupMessages(library(digest))
suppressPackageStartupMessages(library(future))
stopifnot(as.character(packageVersion('CellChat'))=='2.1.2')
set.seed(100)
specifications <- read.delim(file.path(root,'inputs/model_specifications.tsv'),check.names=FALSE)
spec <- specifications[specifications$model_id==model_id,,drop=FALSE]
stopifnot(nrow(spec)==1)
stopifnot(digest(file=spec$metadata_path,algo='sha256')==spec$metadata_sha256)
stopifnot(digest(file=spec$expression_path,algo='sha256')==spec$expression_sha256)
metadata <- read.delim(gzfile(spec$metadata_path),check.names=FALSE)
rownames(metadata) <- metadata$cell_id
metadata$samples <- factor(metadata$sample_id)
genes <- read.delim(spec$genes_path)$gene_symbol
connection <- gzfile(spec$expression_path,'rt')
expression <- as(readMM(connection),'dgCMatrix')
close(connection)
rownames(expression) <- genes
colnames(expression) <- metadata$cell_id
database <- readRDS(spec$database_path)
directory <- file.path(root,'models',model_id)
dir.create(directory,showWarnings=FALSE,recursive=TRUE)
completion <- file.path(directory,'completion.json')
refit <- identical(args[3],'--refit')
model <- NULL
new_fit <- FALSE
if(!refit && file.exists(completion)) {
    saved <- read_json(completion,simplifyVector=TRUE)
    stopifnot(saved$metadata_sha256==spec$metadata_sha256)
    stopifnot(saved$expression_sha256==spec$expression_sha256)
    stopifnot(digest(file=saved$model_path,algo='sha256')==saved$model_sha256)
    model <- readRDS(saved$model_path)
} else {
    stopifnot(digest(file=spec$model_path,algo='sha256')==spec$model_sha256)
    model <- readRDS(spec$model_path)
}
stopifnot(identical(colnames(model@data),metadata$cell_id))
stopifnot(isTRUE(all.equal(model@data,expression,tolerance=0,check.attributes=TRUE)))
key <- match(database$interaction$interaction_name,model@DB$interaction$interaction_name)
stopifnot(!anyNA(key),length(key)==nrow(model@DB$interaction))
interaction <- model@DB$interaction[key,names(database$interaction),drop=FALSE]
rownames(interaction) <- rownames(database$interaction)
stopifnot(identical(interaction,database$interaction),identical(model@DB$complex,database$complex),identical(model@DB$cofactor,database$cofactor))
changed <- sum(as.character(model@idents)!=metadata$group_id)
write.table(data.frame(model_id=model_id,cell_id=metadata$cell_id,saved_group=as.character(model@idents),current_group=metadata$group_id),gzfile(file.path(directory,'group_assignment_check.tsv.gz'),'wt'),sep='\t',row.names=FALSE,quote=FALSE)
stopifnot(changed==0 || refit)
if(refit || changed>0) {
    cat('REFIT_CURRENT_PARTITION',model_id,changed,'changed cells\n');flush.console()
    future::plan(future::sequential)
    model <- createCellChat(expression,meta=metadata,group.by='group_id')
    model@DB <- database
    model <- subsetData(model)
    model <- identifyOverExpressedGenes(model)
    model <- identifyOverExpressedInteractions(model)
    options(future.globals.maxSize=30*1024^3)
    statements <- as.list(body(CellChat::computeCommunProb))
    checkpoint <- which(vapply(statements,function(x) grepl('data.use.avg.boot <-',paste(deparse(x),collapse=' '),fixed=TRUE),logical(1)))
    stopifnot(length(checkpoint)==1)
    trace('computeCommunProb',where=asNamespace('CellChat'),at=checkpoint+1,
        tracer=quote({future::plan(future::sequential)}),print=FALSE)
    future::plan(future::multicore,workers=2)
    model <- CellChat::computeCommunProb(model,
        type='triMean',raw.use=TRUE,population.size=FALSE,nboot=100,seed.use=100)
    untrace('computeCommunProb',where=asNamespace('CellChat'))
    model <- filterCommunication(model,min.cells=10,nonFilter.keep=TRUE)
    model <- computeCommunProbPathway(model)
    model <- aggregateNet(model)
    target <- file.path(directory,'CellChat_object.rds')
    saveRDS(model,target,compress='gzip')
    new_fit <- TRUE
} else if(file.exists(completion)) {
    target <- saved$model_path
} else {
    target <- spec$model_path
}
stopifnot(identical(colnames(model@data),metadata$cell_id))
stopifnot(identical(as.character(model@idents),metadata$group_id))
stopifnot(isTRUE(all.equal(model@data,expression,tolerance=0,check.attributes=TRUE)))
probability <- model@net$prob
probability[model@net$pval>=.05] <- 0
counts <- apply(probability>0,c(1,2),sum)
weights <- apply(probability,c(1,2),sum)
stopifnot(isTRUE(all.equal(unname(counts),unname(model@net$count))))
stopifnot(isTRUE(all.equal(unname(weights),unname(model@net$weight))))
frame <- as.data.frame(as.table(counts),stringsAsFactors=FALSE)
names(frame) <- c('sender_group','receiver_group','candidate_count')
frame$sum_probability <- as.vector(weights)
frame$model_id <- model_id
frame$condition <- spec$condition
write.table(frame,file.path(directory,'aggregate_edges.tsv'),sep='\t',row.names=FALSE,quote=FALSE)
records <- list()
for(pair in c('CXCL13_CXCR5','CXCL2_CXCR2')) {
    if(pair %in% dimnames(model@net$prob)[[3]]) {
        own <- as.data.frame(as.table(model@net$prob[,,pair]),stringsAsFactors=FALSE)
        names(own) <- c('sender_group','receiver_group','native_probability')
        own$native_permutation_P <- as.vector(model@net$pval[,,pair])
        own$interaction_in_fitted_model <- TRUE
    } else {
        own <- expand.grid(sender_group=dimnames(model@net$prob)[[1]],receiver_group=dimnames(model@net$prob)[[2]],stringsAsFactors=FALSE)
        own$native_probability <- NA_real_
        own$native_permutation_P <- NA_real_
        own$interaction_in_fitted_model <- FALSE
    }
    own$pair <- pair
    own$model_id <- model_id
    own$condition <- spec$condition
    records[[length(records)+1]] <- own
}
write.table(do.call(rbind,records),file.path(directory,'ligand_receptor_records.tsv'),sep='\t',row.names=FALSE,quote=FALSE)
write_json(list(status='COMPLETE',model_id=model_id,model_path=target,model_sha256=digest(file=target,algo='sha256'),
    metadata_sha256=spec$metadata_sha256,expression_sha256=spec$expression_sha256,
    changed_current_group_cells=changed,new_fit_this_execution=new_fit,cells=nrow(metadata),
    seed=100,CellChat=as.character(packageVersion('CellChat'))),completion,auto_unbox=TRUE,pretty=TRUE)
writeLines(capture.output(sessionInfo()),file.path(directory,'R_SESSION.txt'))
cat('COMPLETE',model_id,'new_fit',new_fit,'\n');flush.console()

