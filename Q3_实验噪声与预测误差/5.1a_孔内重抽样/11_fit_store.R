# 11_fit_store.R  阶段 0 第 2 步：按官方流程拟合一次，保存"只替换一种药的孔"时需要的中间量。
# 与 Q2_锚点药的标签幅度变化与校准/4.1_标签的计算与复现/fitlib.R 的 fit_one 完全相同（TMM -> voom -> lmFit -> 对 DMSO 的对比 -> eBayes），只是把中间结果留下：
#   TMM 的参考样本与归一化常数、voom 的均值-方差趋势线、未加权拟合与加权拟合中"协变量部分"的拟合值、权重、
#   残差方差、各药系数的 stdev.unscaled、药与 DMSO 系数之间的相关（contrasts.fit 用的那个）、eBayes 的先验。
# 用法: Rscript 11_fit_store.R "<细胞类型>" [伪药]   输出: Q3_实验噪声与预测误差/fit_store/<tag>.rds 或 <tag>__pseudo_<伪药>.rds
# 伪药（阶段 1 的检验用）：如 A_C = 板组 A（plate_0/4/5）第 C 行的 3 个 DMSO 孔（每个供体一个）改标为一种假药，其余 45 个 DMSO 孔仍为参照。
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
source(file.path(dirname(normalizePath(script)), "../../Q2_锚点药的标签幅度变化与校准/4.1_标签的计算与复现/fitlib.R"))
Q3 <- file.path(P, "Q3_实验噪声与预测误差")
ct <- commandArgs(trailingOnly = TRUE)[1]; ps <- commandArgs(trailingOnly = TRUE)[2]; t0 <- Sys.time()
dat <- load_ct(ct); S <- dat$S; M <- dat$M
# 阳性对照拆组（阶段 2）：如 BEL_A_C = Belinostat 在板组 A 第 C 行的 3 个孔改标为一种新药 PCSPLIT_BEL_A_C，其余 45 孔仍为 Belinostat；DAB_ 同理。
is_pc <- !is.na(ps) && substr(ps, 1, 4) %in% c("BEL_", "DAB_")
# 训练子集（阶段 4）：ps = TRAINSUB 时只保留 B/髓系训练集里出现的药（锚点、两种对照、DMSO）的孔，模拟官方 B/髓系的训练拟合。
is_ts <- !is.na(ps) && ps == "TRAINSUB"
if (is_ts) { keep <- S$sm_name %in% unique(read.csv(file.path(Q2, "cache_official", "B_cells_samples.csv"))$sm_name)
  S <- S[keep, ]; M <- M[, keep, drop = FALSE]; dat$S <- S; dat$M <- M }
sfx <- if (is.na(ps)) "" else if (is_ts) "__trainsub" else if (is_pc) paste0("__pcsplit_", ps) else paste0("__pseudo_", ps)
if (!is.na(ps) && !is_ts) {
  key <- if (is_pc) substr(ps, 5, 7) else ps
  src <- if (!is_pc) DMSO else if (substr(ps, 1, 3) == "BEL") "Belinostat" else "Dabrafenib"
  plates <- if (substr(key, 1, 1) == "A") c("plate_0", "plate_4", "plate_5") else c("plate_1", "plate_2", "plate_3")
  j <- which(S$sm_name == src & S$plate_name %in% plates & S$row == substr(key, 3, 3)); stopifnot(length(j) == 3, length(unique(S$donor_id[j])) == 3)
  S$sm_name[j] <- paste0(if (is_pc) "PCSPLIT_" else "PSEUDO_DMSO_", ps); dat$S <- S
}
storage.mode(M) <- "double"

# ---- 与 fit_one 相同的步骤 ----
d0 <- calcNormFactors(DGEList(M))
sm <- relevel(factor(tag(S$sm_name)), ref = tag(DMSO))
design <- model.matrix(~ 0 + sm + factor(S$donor_id) + factor(S$plate_name) + factor(S$row))
colnames(design) <- make.names(colnames(design))
design <- design[, colSums(abs(design)) > 0, drop = FALSE]
q <- qr(design); design <- design[, sort(q$pivot[seq_len(q$rank)]), drop = FALSE]
v <- voom(d0, design, save.plot = TRUE); fit <- lmFit(v, design)
lv <- setdiff(levels(sm), tag(DMSO)); lv <- lv[paste0("sm", lv) %in% colnames(design)]
cm <- makeContrasts(contrasts = paste0("sm", lv, " - sm", tag(DMSO)), levels = colnames(design))
f2 <- eBayes(contrasts.fit(fit, cm))
lp <- pt(abs(f2$t), f2$df.total, lower.tail = FALSE, log.p = TRUE) + log(2)
slp <- sign(f2$coefficients) * (-lp / log(10))

# ---- TMM：参考样本与归一化常数 ----
x <- M; ls <- colSums(x); x <- x[rowSums(x > 0) > 0, , drop = FALSE]
f75 <- suppressWarnings(edgeR:::.calcFactorQuantile(data = x, lib.size = ls, p = 0.75))
ref <- if (median(f75) < 1e-20) which.max(colSums(sqrt(x))) else which.min(abs(f75 - mean(f75)))
raw <- sapply(seq_len(ncol(x)), function(i) edgeR:::.calcFactorTMM(obs = x[, i], ref = x[, ref], libsize.obs = ls[i], libsize.ref = ls[ref]))
gm <- exp(mean(log(raw)))
stopifnot(max(abs(raw / gm - d0$samples$norm.factors)) < 1e-12)

# ---- voom 的未加权拟合（权重由它的拟合值决定）----
lib.eff <- d0$samples$lib.size * d0$samples$norm.factors
y <- t(log2(t(M + 0.5) / (lib.eff + 1) * 1e6))
fu <- lmFit(y, design)
stopifnot(max(abs(y - v$E)) < 1e-10)
dcol <- match(paste0("sm", tag(S$sm_name)), colnames(design))                 # 每个样本所属药的列
fitted_u <- fu$coefficients %*% t(design); fitted_w <- fit$coefficients %*% t(design)
idx <- cbind(rep(seq_len(nrow(M)), ncol(M)), rep(dcol, each = nrow(M)))
cov_u <- fitted_u - matrix(fu$coefficients[idx], nrow(M))                       # 协变量（供体、板、行）部分
cov_w <- fitted_w - matrix(fit$coefficients[idx], nrow(M))
# 重新算一遍权重，确认与 voom 一致
ftrend <- approxfun(v$voom.line, rule = 2, ties = list("ordered", mean))
w_chk <- 1 / ftrend(fitted_u + matrix(log2(lib.eff + 1) - log2(1e6), nrow(M), ncol(M), byrow = TRUE))^4
stopifnot(max(abs(w_chk / v$weights - 1)) < 1e-8)

cor_all <- cov2cor(fit$cov.coefficients); jd <- match(paste0("sm", tag(DMSO)), colnames(design))
comp <- unname(setNames(unique(S$sm_name), tag(unique(S$sm_name)))[lv])
st <- list(cell_type = ct, pseudo = ps, S = S, genes = rownames(M), design = design, dcol = dcol, dmso_col = jd,
           compounds = comp, comp_col = match(paste0("sm", lv), colnames(design)),
           lib_size = d0$samples$lib.size, norm_factors = d0$samples$norm.factors, ref = ref, gm = gm, Mref = M[, ref],
           voom_line = v$voom.line, cov_u = cov_u, cov_w = cov_w, weights = v$weights, E = v$E,
           coef_u = fu$coefficients, coef_w = fit$coefficients, sigma = fit$sigma, df_resid = fit$df.residual,
           su = fit$stdev.unscaled, rho = cor_all[match(paste0("sm", lv), colnames(design)), jd],
           s2_prior = f2$s2.prior, df_prior = f2$df.prior, df_total = f2$df.total, slp = slp, t = f2$t)
dir.create(file.path(Q3, "fit_store"), showWarnings = FALSE)
saveRDS(st, file.path(Q3, "fit_store", paste0(tag(ct), sfx, ".rds")), compress = FALSE)
cat(sprintf("%s: samples %d, design cols %d, ref sample %s, df_prior %.2f, s2_prior %.4f, df_total %.1f  [%.0fs]\n",
            ct, ncol(M), ncol(design), S$sample[ref], f2$df.prior, f2$s2.prior, median(f2$df.total),
            as.numeric(difftime(Sys.time(), t0, units = "secs"))))
