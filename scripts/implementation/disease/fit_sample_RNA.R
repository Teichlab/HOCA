source(file.path(Sys.getenv("HOCA_REPO"), "scripts", "hoca_current_io.R"))
suppressPackageStartupMessages({
    library(data.table)
    library(edgeR)
    library(limma)
})
set.seed(100)
base <- commandArgs(trailingOnly = TRUE)[1]
member <- fread(file.path(base, "tables/current_RNA_model_membership.tsv"))
stopifnot(all(member$n_cells > 50))
genes <- fread(file.path(base, "tables/gene_registry.tsv"))
flags <- fread("${HOCA_DATA}/analyses/figures/atlas_panels/ExtendedData8b/tables/current_all_gene_interpretability_flags.tsv.gz")
stopifnot(all(genes$ensembl_id %in% flags$ensembl_id))
all_audit <- list()
sig_all <- list()
curated_all <- list()
mac_map <- fread(file.path(base, "Macrophage/tables/functional_gene_membership.tsv"))
treg_map <- fread(file.path(base, "Treg/tables/functional_gene_membership.tsv"))
cd8_map <- fread("${HOCA_DATA}/analyses/figures/atlas_panels/ExtendedData8a/reference/fixed_original58_programme_genes.tsv")
selected_group <- commandArgs(trailingOnly = TRUE)[2]
for (matrix_id in selected_group) {
    group <- unique(member[matrix_group == matrix_id, celltype_level3])
    stopifnot(length(group) == 1)
    raw <- fread(file.path(base, "data", matrix_id, "counts.tsv.gz"))
    counts_all <- as.matrix(raw[, -1, with = FALSE])
    rownames(counts_all) <- raw$gene_symbol
    storage.mode(counts_all) <- "double"
    current_flags <- unique(flags[celltype_level3 == group, .(ensembl_id, gene_flags)])
    stopifnot(nrow(current_flags) == nrow(genes))
    results <- list()
    for (disease_name in unique(member$disease)) {
        meta <- member[matrix_group == matrix_id & disease == disease_name]
        setorder(meta, condition, sample_id)
        meta[, `:=`(condition, factor(condition, levels = c("Healthy", "Disease")))]
        meta[, `:=`(case_rule, droplevels(factor(case_rule)))]
        if (nrow(meta) == 0 || min(table(meta$condition)) < 2) {
            all_audit[[length(all_audit) + 1L]] <- data.table(celltype_level3 = group, matrix_group = matrix_id, 
                disease = disease_name, status = "not_estimable_sample_counts", n_case_samples = sum(meta$condition == 
                  "Disease"), n_healthy_samples = sum(meta$condition == "Healthy"), tested_genes = 0, 
                clean_DEGs = 0)
            next
        }
        counts <- counts_all[, meta$endpoint_id, drop = FALSE]
        stopifnot(all(colSums(counts) == meta$library_size))
        design <- if (nlevels(meta$case_rule) > 1L) 
            model.matrix(~case_rule + condition, data = meta)
        else model.matrix(~condition, data = meta)
        if (qr(design)$rank < ncol(design) || nrow(meta) <= ncol(design)) 
            next
        y <- DGEList(counts = counts)
        keep <- filterByExpr(y, design = design, min.count = 10, min.total.count = 15, large.n = 10, 
            min.prop = 0.7)
        if (sum(keep) < 20) {
            all_audit[[length(all_audit) + 1L]] <- data.table(celltype_level3 = group, matrix_group = matrix_id, 
                disease = disease_name, status = "not_estimable_expression", n_case_samples = sum(meta$condition == 
                  "Disease"), n_healthy_samples = sum(meta$condition == "Healthy"), tested_genes = sum(keep), 
                clean_DEGs = NA_integer_)
            next
        }
        y <- y[keep, , keep.lib.sizes = FALSE]
        y <- calcNormFactors(y, method = "TMM")
        v <- voom(y, design, normalize.method = "none", span = 0.5, adaptive.span = TRUE, plot = FALSE)
        fit <- lmFit(v, design, method = "ls")
        fit <- eBayes(fit, robust = TRUE, trend = FALSE, proportion = 0.01, stdev.coef.lim = c(0.1, 4), 
            winsor.tail.p = c(0.05, 0.1))
        tab <- as.data.table(topTable(fit, coef = "conditionDisease", number = Inf, sort.by = "none"), 
            keep.rownames = "gene_symbol")
        setnames(tab, "adj.P.Val", "FDR")
        tab <- merge(tab, genes, by = "gene_symbol", sort = FALSE)
        tab <- merge(tab, current_flags, by = "ensembl_id", sort = FALSE)
        tab[, `:=`(disease = disease_name, celltype_level3 = group, matrix_group = matrix_id)]
        tab[, `:=`(significant_interpretable, FDR < 0.05 & abs(logFC) >= 0.5 & gene_flags == "pass")]
        results[[length(results) + 1L]] <- tab
        sig_all[[length(sig_all) + 1L]] <- tab[significant_interpretable == TRUE]
        all_audit[[length(all_audit) + 1L]] <- data.table(celltype_level3 = group, matrix_group = matrix_id, 
            disease = disease_name, status = "tested", n_case_samples = sum(meta$condition == "Disease"), 
            n_healthy_samples = sum(meta$condition == "Healthy"), tested_genes = nrow(tab), clean_DEGs = sum(tab$significant_interpretable))
        cat(group, disease_name, nrow(tab), sum(tab$significant_interpretable), "\n")
        flush.console()
    }
    if (length(results) > 0) {
        result <- rbindlist(results)
        fwrite(result, file.path(base, "tables", paste0(matrix_id, "_all_gene_effects.tsv.gz")), sep = "\t", 
            compress = "gzip")
        if (group %in% c("Macrophage", "Regulatory T cell", "CD8 T cell")) 
            curated_all[[group]] <- result
    }
    fwrite(rbindlist(all_audit), file.path(base, paste0("tables/", matrix_id, "_model_audit.tsv")), sep = "\t")
}
empty_result <- data.table(gene_symbol = character(), logFC = numeric(), AveExpr = numeric(), t = numeric(), 
    P.Value = numeric(), FDR = numeric(), B = numeric(), ensembl_id = character(), gene_flags = character(), 
    disease = character(), celltype_level3 = character(), matrix_group = character(), significant_interpretable = logical())
if (!length(results)) fwrite(empty_result, file.path(base, "tables", paste0(selected_group, "_all_gene_effects.tsv.gz")), 
    sep = "\t", compress = "gzip")
fwrite(if (length(sig_all)) rbindlist(sig_all) else empty_result, file.path(base, paste0("tables/", selected_group, 
    "_significant_interpretable.tsv.gz")), sep = "\t", compress = "gzip")
for (g in names(curated_all)) {
    target <- if (g == "Macrophage") 
        "Macrophage"
    else if (g == "Regulatory T cell") 
        "Treg"
    else "CD8"
    dir.create(file.path(base, target, "tables"), recursive = TRUE, showWarnings = FALSE)
    fwrite(curated_all[[g]], file.path(base, target, "tables", "all_gene_effects.tsv.gz"), sep = "\t", 
        compress = "gzip")
    wanted <- if (g == "Macrophage") 
        mac_map$gene_symbol
    else if (g == "Regulatory T cell") 
        treg_map$gene_symbol
    else cd8_map$gene
    fwrite(curated_all[[g]][gene_symbol %in% wanted], file.path(base, target, "tables", "functional_gene_effects.tsv"), 
        sep = "\t")
}
cat("CURRENT_RNA_MODELS_COMPLETE\n")
