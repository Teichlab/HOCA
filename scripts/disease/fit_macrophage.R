
suppressPackageStartupMessages({
  library(data.table)
  library(edgeR)
  library(limma)
})
set.seed(100)
args <- commandArgs(trailingOnly=TRUE)
out <- args[1]
raw <- fread(cmd=paste("gzip -dc", shQuote(file.path(out, "analysis/macrophage_sample_counts.tsv.gz"))))
counts_all <- as.matrix(raw[, -1, with=FALSE])
rownames(counts_all) <- raw$ensembl_id
storage.mode(counts_all) <- "double"
membership <- fread(file.path(out, "tables/macrophage_model_membership.tsv"))
flags <- fread(file.path(out, "tables/macrophage_gene_flags.tsv"))
results <- list()
audit <- list()
for (contrast in unique(membership$contrast_id)) {
  meta <- membership[contrast_id == contrast]
  setorder(meta, condition, sample_id)
  meta[, condition := factor(condition, levels=c("Healthy", "Disease"))]
  counts <- counts_all[, meta$sample_endpoint_id, drop=FALSE]
  stopifnot(all(colSums(counts) == meta$library_size))
  design <- model.matrix(~condition, data=meta)
  stopifnot(qr(design)$rank == 2L, min(table(meta$condition)) >= 2L)
  y <- DGEList(counts=counts)
  keep <- filterByExpr(y, design=design, min.count=10, min.total.count=15, large.n=10, min.prop=.7)
  y <- y[keep, , keep.lib.sizes=FALSE]
  y <- calcNormFactors(y, method="TMM")
  v <- voom(y, design, normalize.method="none", span=.5, adaptive.span=TRUE, plot=FALSE)
  fit <- lmFit(v, design, method="ls")
  fit <- eBayes(fit, robust=TRUE, trend=FALSE, proportion=.01, stdev.coef.lim=c(.1,4), winsor.tail.p=c(.05,.1))
  tab <- as.data.table(topTable(fit, coef="conditionDisease", number=Inf, sort.by="none"), keep.rownames="ensembl_id")
  setnames(tab, "adj.P.Val", "FDR")
  stopifnot(max(abs(tab$FDR - p.adjust(tab$P.Value, "BH"))) < 1e-12)
  tab <- merge(tab, flags, by="ensembl_id", sort=FALSE)
  tab[, contrast_id := contrast]
  tab[, disease := unique(meta$disease)]
  tab[, significant_interpretable := FDR < .05 & abs(logFC) >= .5 & gene_flags == "pass"]
  results[[length(results)+1L]] <- tab
  audit[[length(audit)+1L]] <- data.table(contrast_id=contrast, disease=unique(meta$disease),
    n_case_samples=sum(meta$condition=="Disease"), n_healthy_samples=sum(meta$condition=="Healthy"), tested_genes=nrow(tab))
}
fwrite(rbindlist(results), file.path(out, "tables/macrophage_all_gene_effects.tsv.gz"), sep="\t", compress="gzip")
fwrite(rbindlist(audit), file.path(out, "tables/macrophage_model_audit.tsv"), sep="\t")
