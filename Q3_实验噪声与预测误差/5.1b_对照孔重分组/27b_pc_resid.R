# 27b_pc_resid.R  阶段 2 第 5 步的替代检验（2026-11-30，按外部复核建议）：毒性对照孔的孔一级噪声是否比 DMSO 孔大。
# 原 27_pcsplit.py 的 near0_ratio（"毒性孔多 10-20%"）有三处偏差：预期值漏掉了 DMSO 孔对行/板估计的贡献；
#   16 组从同一批 48 孔拆出，组间不独立；预期值用的是全部基因的伪药 E t^2，而不是同一批近零基因。所以不再使用。
# 新做法（不经过对比、不需要选近零基因）：
#   对 48 个 Belinostat 孔、48 个 Dabrafenib 孔、48 个 DMSO 孔分别做 log-CPM ~ 板 + 行 的最小二乘（板嵌套于供体，
#   所以 对照 x 供体、对照 x 行 都被吸收），残差方差 resvar = 每孔噪声的平均（约 35 个残差自由度）。
#   每孔的细胞抽样方差 cellvar：孔内 nm1 重抽 30 次，log-CPM 的方差（TMM x 文库大小固定）。
#   excess = resvar - cellvar = 孔一级技术噪声（细胞抽样以外）。比较对照与 DMSO 的 resvar、excess。
#   注意：细胞级重抽样会低估 cellvar（阶段 1b：低表达基因只有真值的 0.65-0.8），所以 excess 偏高，对两组的影响方向相同。
#   只用每孔细胞数 >= 6 的孔；可用孔 < 30 的组跳过。基因按 log-CPM 均值分五档。
# 用法: Rscript 27b_pc_resid.R "<细胞类型>"   输出: Q3_实验噪声与预测误差/5.1b_对照孔重分组/results/stage2_pc_resid_<tag>.csv
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
source(file.path(dirname(normalizePath(script)), "../5.1a_孔内重抽样/12_fastlib.R"))
ct <- commandArgs(trailingOnly = TRUE)[1]; B <- 30; set.seed(272727)
st <- readRDS(file.path(Q3, "fit_store", paste0(tag(ct), ".rds"))); cl <- load_cells(ct); S <- st$S
le <- st$lib_size * st$norm_factors
eb <- ceiling(rank(rowMeans(st$E), ties.method = "first") * 5 / nrow(st$E))
grp <- c(DMSO = DMSO, BEL = "Belinostat", DAB = "Dabrafenib"); out <- NULL
for (gn in names(grp)) {
  j <- which(S$sm_name == grp[[gn]] & S$n_cells >= 6); if (length(j) < 30) { cat(ct, gn, "可用孔", length(j), "跳过\n"); next }
  X <- model.matrix(~ factor(S$plate_name[j]) + factor(S$row[j])); fit <- lm.fit(X, t(st$E[, j])); df <- length(j) - fit$rank
  rv <- colSums(fit$residuals^2) / df
  cv <- sapply(j, function(s) { Y <- sapply(seq_len(B), function(b) log2((resample_sample(cl, s, "nm1") + 0.5) / (le[s] + 1) * 1e6)); apply(Y, 1, var) })
  mcv <- rowMeans(cv)
  for (q in 1:5) { g <- eb == q
    out <- rbind(out, data.frame(cell_type = ct, group = gn, wells = length(j), df = df, med_cells = median(S$n_cells[j]), expr_q = q,
                                 resvar = mean(rv[g]), cellvar = mean(mcv[g]), excess = mean(rv[g] - mcv[g]))) }
}
write.csv(out, file.path(Q3, "5.1b_对照孔重分组/results", paste0("stage2_pc_resid_", tag(ct), ".csv")), row.names = FALSE)
cat(ct, "done\n")
