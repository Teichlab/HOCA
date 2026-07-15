#!/usr/bin/env Rscript
suppressPackageStartupMessages({
  library(AnnotationDbi)
  library(org.Hs.eg.db)
  library(data.table)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) {
  stop("Usage: export_hs_entrez_symbol_map.R <out.tsv>")
}

out <- args[[1]]
keys <- keys(org.Hs.eg.db, keytype = "ENTREZID")
dt <- as.data.table(
  AnnotationDbi::select(
    org.Hs.eg.db,
    keys = keys,
    keytype = "ENTREZID",
    columns = c("SYMBOL", "GENENAME")
  )
)
setnames(dt, c("ENTREZID", "SYMBOL", "GENENAME"), c("entrez_id", "gene_symbol", "gene_name"))
dt <- dt[!is.na(entrez_id) & !is.na(gene_symbol)]
dt <- unique(dt, by = c("entrez_id", "gene_symbol"))
dir.create(dirname(out), recursive = TRUE, showWarnings = FALSE)
fwrite(dt, out, sep = "\t")
message("Wrote ", out, " with ", nrow(dt), " rows")
