#!/usr/bin/env Rscript
# Problem 3 — consolidated limma pipeline (core labels + DMSO pseudo-drug null).
#
# Usage:
#   Rscript problem3_limma.R core --counts <bin> --meta <csv> --genes <csv> --out <prefix>
#     [--design global|percell] [--covariates "plate_name"] [--contrasts <csv>]
#     [--fake-meta <csv>] [--threads 4] [--cell "B cells"] [--one-by-one]
#     [--no-robust] [--save-stats]
#
#   Rscript problem3_limma.R null --cell-dir <dir> --draws 100 --out <prefix>
#     [--seed 1] [--ncores 1]
#
# The two modes match the former run_limma_core.R and run_dmso_null.R.

suppressPackageStartupMessages({
  library(limma)
  library(edgeR)
})

args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(name, default = NULL) {
  i <- match(name, args)
  if (is.na(i)) return(default)
  if (i == length(args)) stop(paste("missing value for", name))
  args[[i + 1]]
}
limma_trafo <- function(value) gsub("[^[:alnum:]]", "_", value)

mode <- "core"
if (length(args) > 0 && !startsWith(args[[1]], "--")) {
  mode <- args[[1]]
  args <- args[-1]
} else {
  mode <- get_arg("--mode", "core")
}

run_core <- function() {
  counts_file <- get_arg("--counts")
  meta_file <- get_arg("--meta")
  genes_file <- get_arg("--genes")
  out_prefix <- get_arg("--out")
  design_mode <- get_arg("--design", "global")
  covariates <- get_arg("--covariates", "plate_name")
  contrasts_file <- get_arg("--contrasts", NULL)
  fake_meta_file <- get_arg("--fake-meta", NULL)
  nthreads <- as.integer(get_arg("--threads", "4"))
  cell_filter <- get_arg("--cell", NULL)
  one_by_one <- "--one-by-one" %in% args
  no_robust <- "--no-robust" %in% args
  save_stats <- "--save-stats" %in% args

  meta_all <- read.csv(meta_file, stringsAsFactors = FALSE, check.names = FALSE)
  meta <- meta_all
  if (!is.null(fake_meta_file)) {
    meta_all <- read.csv(fake_meta_file, stringsAsFactors = FALSE, check.names = FALSE)
    meta <- meta_all
  }
  genes <- read.csv(genes_file, stringsAsFactors = FALSE)$gene
  n_genes <- length(genes)

  con <- file(counts_file, "rb")
  counts_vec <- readBin(con, what = "double", n = n_genes * nrow(meta_all),
                        size = 8, endian = "little")
  close(con)
  counts <- matrix(counts_vec, nrow = n_genes, ncol = nrow(meta_all))
  storage.mode(counts) <- "double"

  keep <- rep(TRUE, nrow(meta))
  if (!is.null(cell_filter)) {
    keep <- meta$cell_type == cell_filter
    meta <- meta[keep, , drop = FALSE]
    counts <- counts[, keep, drop = FALSE]
  }
  n_samples <- nrow(meta)
  cat("samples used:", n_samples, "\n")

  meta_raw <- meta
  meta$sm_name <- limma_trafo(meta$sm_name)
  meta$sm_cell_type <- limma_trafo(paste0(meta$sm_name, "_", meta$cell_type))
  meta$plate_name <- limma_trafo(meta$plate_name)
  meta$donor_id <- limma_trafo(meta$donor_id)
  meta$row <- limma_trafo(meta$row)

  if (design_mode == "percell") {
    cell <- unique(meta$cell_type)
    if (length(cell) != 1) stop("percell design needs a single cell_type")
    design_formula <- as.formula(paste("~ 0 + sm_name +", covariates))
  } else {
    design_formula <- as.formula(paste("~ 0 + sm_cell_type +", covariates))
  }

  d0 <- DGEList(counts = counts)
  d0 <- calcNormFactors(d0)
  design <- model.matrix(design_formula, data = meta)
  cat("design:", deparse(design_formula), " dim:", paste(dim(design), collapse = " x "), "\n")
  v <- voom(d0, design = design, plot = FALSE)
  fit <- lmFit(v, design)

  if (!is.null(contrasts_file)) {
    rows <- read.csv(contrasts_file, stringsAsFactors = FALSE, check.names = FALSE)
  } else {
    rows <- unique(meta_raw[, c("cell_type", "sm_name")])
    rows <- rows[rows$sm_name != "Dimethyl Sulfoxide", , drop = FALSE]
  }
  rows$drug_term <- limma_trafo(rows$sm_name)
  rows$sm_cell_type <- limma_trafo(paste0(rows$sm_name, "_", rows$cell_type))
  if (design_mode == "percell") {
    rows$control_cell <- limma_trafo("Dimethyl Sulfoxide")
    rows$contrast <- paste0("sm_name", rows$drug_term, " - sm_name", rows$control_cell)
    rows <- rows[paste0("sm_name", rows$drug_term) %in% colnames(design) &
                 paste0("sm_name", rows$control_cell) %in% colnames(design), , drop = FALSE]
  } else {
    rows$control_cell <- limma_trafo(paste0("Dimethyl Sulfoxide_", rows$cell_type))
    rows$contrast <- paste0("sm_cell_type", rows$sm_cell_type, " - sm_cell_type",
                            rows$control_cell)
    rows <- rows[rows$sm_cell_type %in% colnames(design) &
                 rows$control_cell %in% colnames(design), , drop = FALSE]
  }
  cat("contrasts:", nrow(rows), "\n")

  contr <- makeContrasts(contrasts = rows$contrast, levels = colnames(design))
  if (one_by_one) {
    lab <- matrix(0, nrow = n_genes, ncol = nrow(rows))
    for (j in seq_len(nrow(rows))) {
      fitj <- contrasts.fit(fit, contr[, j, drop = FALSE])
      fitj <- eBayes(fitj, robust = !no_robust)
      lab[, j] <- sign(fitj$coefficients[, 1]) *
        -log10(pmax(fitj$p.value[, 1], .Machine$double.eps))
    }
  } else {
    fit2 <- contrasts.fit(fit, contr)
    fit2 <- eBayes(fit2, robust = !no_robust)
    logfc <- fit2$coefficients
    pval <- fit2$p.value
    lab <- sign(logfc) * -log10(pmax(pval, .Machine$double.eps))
  }
  lab[!is.finite(lab)] <- 0
  storage.mode(lab) <- "double"
  writeBin(as.double(lab), paste0(out_prefix, ".bin"), size = 8, endian = "little")

  if (save_stats) {
    if (one_by_one) {
      fit2 <- contrasts.fit(fit, contr)
      fit2 <- eBayes(fit2, robust = !no_robust)
    }
    writeBin(as.double(fit2$t), paste0(out_prefix, "_t.bin"), size = 8, endian = "little")
    writeBin(as.double(fit2$coefficients), paste0(out_prefix, "_logfc.bin"), size = 8, endian = "little")
    writeBin(as.double(fit2$p.value), paste0(out_prefix, "_p.bin"), size = 8, endian = "little")
    write.csv(data.frame(gene = genes, df_total = fit2$df.total),
              paste0(out_prefix, "_df.csv"), row.names = FALSE)
  }
  rows$row_index <- seq_len(nrow(rows)) - 1L
  write.csv(rows, paste0(out_prefix, "_rows.csv"), row.names = FALSE)
  write.csv(data.frame(gene = genes), paste0(out_prefix, "_genes.csv"), row.names = FALSE)
  cat("saved", out_prefix, "\n")
}

run_null <- function() {
  cell_dir <- get_arg("--cell-dir")
  out_prefix <- get_arg("--out")
  draws <- as.integer(get_arg("--draws", "200"))
  seed <- as.integer(get_arg("--seed", "1"))
  ncores <- as.integer(get_arg("--ncores", "1"))

  meta <- read.csv(file.path(cell_dir, "meta.csv"), stringsAsFactors = FALSE,
                   check.names = FALSE)
  genes <- read.csv(file.path(cell_dir, "genes.csv"), stringsAsFactors = FALSE)$gene
  n_genes <- length(genes)
  n_samples <- nrow(meta)
  con <- file(file.path(cell_dir, "counts.bin"), "rb")
  counts_vec <- readBin(con, "double", n = n_genes * n_samples, size = 8,
                        endian = "little")
  close(con)
  counts <- matrix(counts_vec, nrow = n_genes, ncol = n_samples)
  storage.mode(counts) <- "double"

  meta$sm_name <- limma_trafo(meta$sm_name)
  meta$plate_name <- limma_trafo(meta$plate_name)
  meta$donor_id <- limma_trafo(meta$donor_id)
  meta$row <- limma_trafo(meta$row)

  dmso <- which(meta$sm_name == "Dimethyl_Sulfoxide")
  donors <- unique(meta$donor_id[dmso])
  if (length(donors) < 2) stop("need at least 2 donors with DMSO")
  cat("DMSO wells:", length(dmso), " donors:", length(donors), "\n")

  d0 <- DGEList(counts = counts)
  d0 <- calcNormFactors(d0)
  design_formula <- ~ 0 + sm_name + plate_name + row

  one_draw <- function(b) {
    set.seed(seed + b)
    sel <- integer(0)
    for (dn in donors) {
      cand <- dmso[meta$donor_id[dmso] == dn]
      if (length(cand) == 0) next
      sel <- c(sel, sample(cand, 1))
    }
    fake <- sprintf("FAKE_%04d", b)
    m <- meta
    m$sm_name[sel] <- fake
    design <- model.matrix(design_formula, data = m)
    fake_col <- paste0("sm_name", fake)
    dmso_col <- "sm_nameDimethyl_Sulfoxide"
    if (!(fake_col %in% colnames(design)) || !(dmso_col %in% colnames(design))) return(NULL)
    v <- voom(d0, design = design, plot = FALSE)
    fit <- lmFit(v, design)
    contr <- makeContrasts(contrasts = paste0(fake_col, " - ", dmso_col),
                           levels = colnames(design))
    fit2 <- contrasts.fit(fit, contr)
    fit2 <- eBayes(fit2, robust = TRUE)
    lab <- sign(fit2$coefficients[, 1]) * -log10(pmax(fit2$p.value[, 1], .Machine$double.eps))
    lab[!is.finite(lab)] <- 0
    list(label = lab, sel = sel, fake = fake, rmse = sqrt(mean(lab^2)))
  }

  if (ncores > 1) {
    suppressPackageStartupMessages(library(parallel))
    cl <- makeCluster(ncores)
    on.exit(stopCluster(cl))
    clusterExport(cl, c("d0", "meta", "design_formula", "dmso", "donors", "seed",
                        "n_genes", "one_draw", "limma_trafo"), envir = environment())
    clusterEvalQ(cl, suppressPackageStartupMessages({library(limma); library(edgeR)}))
    res <- parLapply(cl, seq_len(draws), one_draw)
  } else {
    res <- lapply(seq_len(draws), one_draw)
  }
  ok <- !vapply(res, is.null, logical(1))
  res <- res[ok]
  cat("successful draws:", length(res), "\n")
  lab_mat <- t(vapply(res, function(x) x$label, numeric(n_genes)))
  draw_df <- data.frame(
    draw = seq_along(res) - 1L,
    fake_name = vapply(res, `[[`, character(1), "fake"),
    rmse_to_zero = vapply(res, `[[`, numeric(1), "rmse"),
    n_selected = vapply(res, function(x) length(x$sel), integer(1)),
    selected = vapply(res, function(x) paste(x$sel, collapse = ";"), character(1)))
  writeBin(as.double(lab_mat), paste0(out_prefix, "_null_labels.bin"), size = 8, endian = "little")
  write.csv(draw_df, paste0(out_prefix, "_draws.csv"), row.names = FALSE)
  write.csv(data.frame(gene = genes), paste0(out_prefix, "_genes.csv"), row.names = FALSE)
  cat("null rmse: mean", mean(draw_df$rmse_to_zero), "sd", sd(draw_df$rmse_to_zero), "\n")
  cat("saved", out_prefix, "\n")
}

if (mode == "core") run_core() else if (mode == "null") run_null() else stop("mode must be core or null")
