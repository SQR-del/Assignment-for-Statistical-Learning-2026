# 15_resample.R  阶段 1 第 1 步：对每一行（细胞类型 c、药 d）做细胞级重抽样，得到"只由 c 类细胞抽样造成"的标签波动。
# 做法（阶段 0 定下的）：药 d 的每个孔内，有放回抽 N-1 个 c 类细胞，求和后乘 N/(N-1)（规则 nm1）；其余样本、协变量系数、
#   voom 趋势、eBayes 先验、TMM 参考样本都固定为官方拟合时的值；用 fast_update（12_fastlib.R）算出新标签。每行重复 B 次。
# 范围：除两种阳性对照外的全部药；某个孔只有 1 个细胞的行无法重抽，跳过并记录。
#   in_scope = 3 个孔都在、每孔细胞数 >= 6（主结果只用这些行）。
# 注意：阶段 0 的完整重跑验证只覆盖了细胞较多、效应弱到中等的行；细胞少（6-9 个）的行、NK/CD4+/调节性 T 的强效药、
#   B/髓系没有验证过（见 README 阶段 0 的复核）。这些行的结果按"快速更新未验证"标出。
# 用法: Rscript 15_resample.R "<细胞类型>" <核数> <B> [伪药，如 A_C]
# 输出: q3_noise/resample/<tag>[__pseudo_<伪药>]/
#   rows.csv           每行一条：ci（列号）、sm_name、孔数、各孔细胞数、in_scope、validated_class、是否跳过
#   r<ci>_t.f32        B x 基因 的 t（float32，每次重复的全部基因连续存放）
#   r<ci>_logfc.f32    同上，logFC
#   obs_t.f32          行数(全部药) x 基因 的官方 t；df_total.f64；amean.f64（基因的平均 log-CPM）；genes.txt
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
source(file.path(dirname(normalizePath(script)), "../02_resampling/12_fastlib.R"))
suppressMessages(library(parallel))
a <- commandArgs(trailingOnly = TRUE); ct <- a[1]; nc <- as.integer(a[2]); B <- as.integer(a[3]); ps <- a[4]
t0 <- Sys.time()
nm <- paste0(tag(ct), if (is.na(ps)) "" else if (ps == "TRAINSUB") "__trainsub" else if (substr(ps, 1, 4) %in% c("BEL_", "DAB_")) paste0("__pcsplit_", ps) else paste0("__pseudo_", ps))
st <- readRDS(file.path(Q3, "fit_store", paste0(nm, ".rds"))); cl <- load_cells(ct)
# 训练子集：st$S 是全部样本的子集，把"样本行号 -> 细胞"的索引改成子集的行号
if (!is.na(ps) && ps == "TRAINSUB") { Sf <- load_ct(ct)$S; ix <- match(st$S$sample, Sf$sample); stopifnot(!anyNA(ix))
  cl$by_sample <- setNames(cl$by_sample[as.character(ix)], as.character(seq_along(ix))) }
out <- file.path(Q3, "resample", nm); dir.create(out, recursive = TRUE, showWarnings = FALSE)
G <- length(st$genes); comps <- st$compounds

writeBin(as.vector(st$t), file.path(out, "obs_t.f32"), size = 4)     # 基因 x 药，列优先 = 每种药的全部基因连续
writeBin(as.numeric(st$df_total), file.path(out, "df_total.f64"))
writeBin(as.numeric(rowMeans(st$E)), file.path(out, "amean.f64"))
writeLines(st$genes, file.path(out, "genes.txt"))
writeLines(comps, file.path(out, "compounds.txt"))

rows <- if (!is.na(ps) && ps != "TRAINSUB") which(comps %in% paste0(c("PSEUDO_DMSO_", "PCSPLIT_"), ps)) else which(!(comps %in% PC))
info <- do.call(rbind, lapply(rows, function(ci) {
  n <- st$S$n_cells[st$S$sm_name == comps[ci]]
  data.frame(ci = ci, sm_name = comps[ci], n_wells = length(n), cells = paste(n, collapse = ";"), min_cells = min(n),
             in_scope = length(n) == 3 && min(n) >= 6, skipped = min(n) < 2)
}))
# 快速更新在哪类行上被完整重跑验证过（阶段 0）：只有细胞数 >= 73 的 NK/CD4+ 弱、中等药，CD8+ 的 8-392 个细胞，调节性 T 的 14-16 个细胞
info$fast_validated <- FALSE
vf <- file.path(Q3, "02_resampling/results", paste0("fast_validation_", tag(ct), ".csv"))
if (file.exists(vf)) { v <- read.csv(vf); v <- v[v$in_scope, ]; info$fast_validated <- info$sm_name %in% v$sm_name }

# 恒等检查：原始细胞 -> 官方标签
ci0 <- rows[1]; J0 <- which(st$S$sm_name == comps[ci0])
M0 <- sapply(J0, function(s) as.vector(rowSums(cl$C[, cl$by_sample[[as.character(s)]], drop = FALSE])))
idm <- max(abs(fast_update(st, comps[ci0], M0)$t - st$t[, ci0])); stopifnot(idm < 1e-8)

todo <- info$ci[!info$skipped]
res <- mclapply(todo, function(ci) {
  set.seed(20261130 + ci); tt <- matrix(0, G, B); lf <- matrix(0, G, B); t1 <- Sys.time()
  for (b in seq_len(B)) { u <- fast_update(st, comps[ci], resample_drug(st, cl, comps[ci], "nm1")); tt[, b] <- u$t; lf[, b] <- u$logfc }
  writeBin(as.vector(tt), file.path(out, sprintf("r%d_t.f32", ci)), size = 4)
  writeBin(as.vector(lf), file.path(out, sprintf("r%d_logfc.f32", ci)), size = 4)
  as.numeric(difftime(Sys.time(), t1, units = "secs"))
}, mc.cores = nc, mc.preschedule = FALSE)
bad <- !sapply(res, is.numeric); if (any(bad)) { print(res[bad]); stop("some rows failed") }
info$B <- ifelse(info$skipped, 0L, B); info$seconds <- NA; info$seconds[!info$skipped] <- unlist(res)
write.csv(info, file.path(out, "rows.csv"), row.names = FALSE)
cat(sprintf("%s: rows %d (in scope %d, skipped %d), B %d, identity %.1e  [%.0fs]\n", nm, nrow(info), sum(info$in_scope),
            sum(info$skipped), B, idm, as.numeric(difftime(Sys.time(), t0, units = "secs"))))
