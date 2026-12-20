# 12_fastlib.R  阶段 0 的公共函数：单细胞矩阵读取、孔内细胞重抽样、"只替换一种药的孔"的快速标签更新。
#
# 快速更新（fast_update）的做法：药 d 的孔换成新计数，其余一切保持官方拟合时的值不变：
#   1. 新样本的 TMM 因子：与官方相同的参考样本比较（edgeR:::.calcFactorTMM），再除以官方的归一化常数；
#   2. voom：新样本的 log-CPM；未加权拟合中药 d 的系数 = 各孔 (y - 协变量部分) 的平均（协变量系数固定），
#      由它得到拟合计数，再用官方的均值-方差趋势线得到权重；
#   3. 加权拟合：药 d 的系数 = 各孔 (y - 协变量部分) 的加权平均（这是正规方程的精确解，只是协变量系数固定）；
#      残差平方和中只替换药 d 那几个孔的部分；stdev.unscaled 中只替换 1/Σw 那一项；
#   4. 对比、eBayes（先验固定）、t、p、标签，与 contrasts.fit / eBayes 的公式相同。
# 被固定的量（协变量系数、趋势线、eBayes 先验、其他孔的残差）在真实重跑中会有微小变化，由 13_validate_fast.R 检查影响。
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
source(file.path(dirname(normalizePath(script)), "../../Q2_锚点药的标签幅度变化与校准/4.1_标签的计算与复现/fitlib.R"))
suppressMessages(library(Matrix))
Q3 <- file.path(P, "Q3_实验噪声与预测误差")

load_store <- function(ct) readRDS(file.path(Q3, "fit_store", paste0(tag(ct), ".rds")))

# 单细胞矩阵：基因 x 细胞（dgCMatrix），基因顺序 = cache_official/genes.txt；cells$sample_idx 为 1 起的样本行号
load_cells <- function(ct) {
  b <- file.path(Q3, "cache_cells", tag(ct))
  cells <- read.csv(paste0(b, "_cells.csv"), stringsAsFactors = FALSE); n <- nrow(cells)
  p <- readBin(paste0(b, "_p.i64"), "integer", n = 2 * (n + 1), size = 4)[c(TRUE, FALSE)]   # int64 低 32 位（值 < 2^31）
  nnz <- p[n + 1]
  i <- readBin(paste0(b, "_i.i32"), "integer", n = nnz, size = 4)
  x <- readBin(paste0(b, "_x.i32"), "integer", n = nnz, size = 4)
  C <- new("dgCMatrix", i = i, p = p, x = as.numeric(x), Dim = c(length(GEN_OFF), n))
  cells$sample_idx <- cells$sample_idx + 1L
  list(C = C, cells = cells, by_sample = split(seq_len(n), cells$sample_idx))
}

# 孔内重抽样。rule = "nm1"：有放回抽 N-1 个细胞，求和后乘 N/(N-1)（线性尺度上方差无偏）；"plain"：普通有放回抽 N 个。
# N = 1 的孔无法重抽，返回原计数（调用方据 n_cells 标记）。
resample_sample <- function(cl, s, rule = "nm1") {
  cols <- cl$by_sample[[as.character(s)]]; N <- length(cols)
  if (N <= 1) return(as.vector(rowSums(cl$C[, cols, drop = FALSE])))
  m <- if (rule == "nm1") N - 1 else N
  k <- tabulate(sample.int(N, m, replace = TRUE), N)
  out <- as.vector(cl$C[, cols, drop = FALSE] %*% k)
  if (rule == "nm1") out * N / (N - 1) else out
}

fast_update <- function(st, comp, Cnew) {
  ci <- match(comp, st$compounds); J <- which(st$S$sm_name == comp); col <- st$comp_col[ci]; G <- nrow(Cnew)
  stopifnot(ncol(Cnew) == length(J))
  lib <- colSums(Cnew)
  raw <- sapply(seq_along(J), function(k) edgeR:::.calcFactorTMM(obs = Cnew[, k], ref = st$Mref, libsize.obs = lib[k],
                                                                  libsize.ref = st$lib_size[st$ref]))
  le <- lib * raw / st$gm
  y <- t(log2(t(Cnew + 0.5) / (le + 1) * 1e6))
  cu <- st$cov_u[, J, drop = FALSE]; cw <- st$cov_w[, J, drop = FALSE]
  bu <- rowMeans(y - cu)
  ftrend <- approxfun(st$voom_line, rule = 2, ties = list("ordered", mean))
  w <- matrix(1 / ftrend(bu + cu + matrix(log2(le + 1) - log2(1e6), G, length(J), byrow = TRUE))^4, G, length(J))
  yc <- y - cw; bw <- rowSums(w * yc) / rowSums(w)
  rss_new <- rowSums(w * (yc - bw)^2)
  w0 <- st$weights[, J, drop = FALSE]; yc0 <- st$E[, J, drop = FALSE] - cw
  rss_old <- rowSums(w0 * (yc0 - st$coef_w[, col])^2)
  sig2 <- pmax(st$sigma^2 * st$df_resid - rss_old + rss_new, 0) / st$df_resid
  sud2 <- st$su[, col]^2 - 1 / rowSums(w0) + 1 / rowSums(w)
  su0 <- st$su[, st$dmso_col]; suc <- sqrt(sud2 + su0^2 - 2 * st$rho[ci] * sqrt(sud2) * su0)
  cf <- bw - st$coef_w[, st$dmso_col]
  s2post <- (st$df_prior * st$s2_prior + st$df_resid * sig2) / (st$df_prior + st$df_resid)
  tt <- cf / (suc * sqrt(s2post))
  lp <- pt(abs(tt), st$df_total, lower.tail = FALSE, log.p = TRUE) + log(2)
  list(slp = sign(cf) * (-lp / log(10)), t = tt, logfc = cf, n_cells = st$S$n_cells[J])
}

# 药 d 的孔的新计数（基因 x 孔），每个孔独立重抽
resample_drug <- function(st, cl, comp, rule = "nm1") {
  J <- which(st$S$sm_name == comp)
  sapply(J, function(s) resample_sample(cl, s, rule))
}

# 与 fitlib.R 的 fit_one 完全相同，只是 TMM 的参考样本固定为 refColumn（官方拟合时自动选出的那个样本，见 fit_store 的 ref）。
# 原因：自动选参考样本时取"上四分位比最接近平均值"的样本，重抽几个孔就可能换成另一个样本，使所有样本的归一化因子改变；
# 这是算法的不连续，不是细胞抽样噪声。原始数据上，固定参考样本与自动选择给出完全相同的结果。
fit_one_ref <- function(dat, refColumn) {
  S <- dat$S; M <- dat$M
  d0 <- calcNormFactors(DGEList(M), refColumn = refColumn)
  sm <- relevel(factor(tag(S$sm_name)), ref = tag(DMSO))
  design <- model.matrix(~ 0 + sm + factor(S$donor_id) + factor(S$plate_name) + factor(S$row))
  colnames(design) <- make.names(colnames(design))
  design <- design[, colSums(abs(design)) > 0, drop = FALSE]
  q <- qr(design); design <- design[, sort(q$pivot[seq_len(q$rank)]), drop = FALSE]
  v <- voom(d0, design); fit <- lmFit(v, design)
  lv <- setdiff(levels(sm), tag(DMSO)); lv <- lv[paste0("sm", lv) %in% colnames(design)]
  cm <- makeContrasts(contrasts = paste0("sm", lv, " - sm", tag(DMSO)), levels = colnames(design))
  f2 <- eBayes(contrasts.fit(fit, cm))
  lp <- pt(abs(f2$t), f2$df.total, lower.tail = FALSE, log.p = TRUE) + log(2)
  nm <- setNames(unique(S$sm_name), tag(unique(S$sm_name)))
  list(slp = sign(f2$coefficients) * (-lp / log(10)), t = f2$t, compounds = unname(nm[lv]))
}

# 自动选择时会选哪个参考样本（与 edgeR 相同的规则）
auto_ref <- function(M) {
  x <- M[rowSums(M > 0) > 0, , drop = FALSE]
  f75 <- suppressWarnings(edgeR:::.calcFactorQuantile(data = x, lib.size = colSums(M), p = 0.75))
  if (median(f75) < 1e-20) which.max(colSums(sqrt(x))) else which.min(abs(f75 - mean(f75)))
}
