# q3r_null.R  修订版 E3.1：DMSO 伪药零标签，改用官方流程（审计第三节第 4 条、第六条）。
# 与原 problem3_limma.R null 的区别：
#   计数   = Q2_锚点药的标签幅度变化与校准/4.1_标签的计算与复现/cache_official（已逐数值复现 de_train，最大差 2e-10），不再用自建伪 bulk；
#   设计   = ~0 + 药 + donor + plate + row（官方；donor 被 plate 包含，结果与原设计相同）；
#   eBayes = 普通（robust = FALSE，官方设置）；
#   标签   = sign(logFC) * (-log10 p)，p 用对数尾概率计算（与官方相同，不截断到 .Machine$double.eps）；
#   次数   = 每种细胞类型 100 次（原 T/NK 只有 10 次）。
# 伪药选孔与原版相同：每个供体随机取 1 个 DMSO 孔（行、板任意），其余 DMSO 孔作参照。种子 = 1000 + 次序号。
# 用法: Rscript q3r_null.R "<细胞类型>" <次数> <核数>
# 输出: outputs/dmso_null_revised/null_<tag>_draws.csv（每次的 rmse_to_zero）与 null_<tag>_gene_ms.csv（每个基因的 mean L^2）
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
source(file.path(dirname(normalizePath(script)), "../../Q2_锚点药的标签幅度变化与校准/4.1_标签的计算与复现/fitlib.R"))
suppressMessages(library(parallel))
a <- commandArgs(trailingOnly = TRUE); ct <- a[1]; nd <- as.integer(a[2]); nc <- as.integer(a[3])
OUTD <- file.path(P, "Q3_实验噪声与预测误差", "5.1b_对照孔重分组", "results"); dir.create(OUTD, recursive = TRUE, showWarnings = FALSE)
dat <- load_ct(ct); S <- dat$S; M <- dat$M; storage.mode(M) <- "double"
d0 <- calcNormFactors(DGEList(M)); dm <- which(S$sm_name == DMSO); donors <- sort(unique(S$donor_id[dm]))
one <- function(b) {
  set.seed(1000 + b); sel <- sapply(donors, function(dn) { cc <- dm[S$donor_id[dm] == dn]; cc[sample.int(length(cc), 1)] })
  sm <- S$sm_name; sm[sel] <- "FAKE"; f <- relevel(factor(tag(sm)), ref = tag(DMSO))
  X <- model.matrix(~ 0 + f + factor(S$donor_id) + factor(S$plate_name) + factor(S$row)); colnames(X) <- make.names(colnames(X))
  X <- X[, colSums(abs(X)) > 0, drop = FALSE]; q <- qr(X); X <- X[, sort(q$pivot[seq_len(q$rank)]), drop = FALSE]
  v <- voom(d0, X); fit <- lmFit(v, X)
  f2 <- eBayes(contrasts.fit(fit, makeContrasts(contrasts = "fFAKE - fDimethyl_Sulfoxide", levels = colnames(X))))
  lp <- pt(abs(f2$t[, 1]), f2$df.total, lower.tail = FALSE, log.p = TRUE) + log(2); lab <- sign(f2$coefficients[, 1]) * (-lp / log(10))
  list(b = b, sel = paste(sel, collapse = ";"), rms = sqrt(mean(lab^2)), l2 = lab^2)
}
res <- mclapply(seq_len(nd), one, mc.cores = nc)
ok <- !vapply(res, inherits, logical(1), "try-error"); res <- res[ok]
write.csv(data.frame(draw = sapply(res, `[[`, "b"), selected = sapply(res, `[[`, "sel"), rmse_to_zero = sapply(res, `[[`, "rms")),
          file.path(OUTD, paste0("null_", tag(ct), "_draws.csv")), row.names = FALSE)
write.csv(data.frame(gene = rownames(M), mean_l2 = rowMeans(sapply(res, `[[`, "l2"))), file.path(OUTD, paste0("null_", tag(ct), "_gene_ms.csv")), row.names = FALSE)
r <- sapply(res, `[[`, "rms"); cat(sprintf("%s: draws %d, null floor %.4f (sd %.4f)\n", ct, length(r), mean(r), sd(r)))
