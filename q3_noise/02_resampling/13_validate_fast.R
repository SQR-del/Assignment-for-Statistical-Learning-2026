# 13_validate_fast.R  阶段 0 第 3 步：快速更新 vs 完整重跑官方流程。
# 对同一批重抽的细胞，分别用 fast_update（12_fastlib.R）和"把这种药的孔换掉、完整重跑 fit_one"算出这种药的标签，逐基因比较。
# 事先定好的通过标准：
#   (1) 恒等：用原始细胞（不重抽）时，快速更新必须复现官方标签，最大绝对差 < 1e-8；
#   (2) 一致：RMS(快速 - 完整重跑) 不超过 重抽造成的标签变化 RMS(完整重跑 - 原标签) 的 5%。
#       完整重跑固定 TMM 参考样本为官方的那个（fit_one_ref）；这一点是第一次验证后加上的（见 README 阶段 0），
#       同时也用自动选择参考样本的官方流程（fit_one）重跑，记录参考样本改变的频率和影响。
#       标准只对"主结果范围内"的行（各孔细胞数都 >= 6、且确实被重抽）判定；其余行照常报告。
# 药的选取（按规则，不看结果）：最弱 2 种（行 RMS 最低、各孔细胞数 >= 10）、最强 2 种、细胞最少 2 种（最小孔细胞数 >= 2）、
# 中等 2 种（行 RMS 居中）。每种药 2 次重抽。
# 用法: Rscript 13_validate_fast.R "<细胞类型>" <核数>      输出: q3_noise/02_resampling/results/fast_validation_<tag>.csv
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
source(file.path(dirname(normalizePath(script)), "../02_resampling/12_fastlib.R"))
suppressMessages(library(parallel))
a <- commandArgs(trailingOnly = TRUE); ct <- a[1]; nc <- as.integer(a[2]); t0 <- Sys.time()
st <- load_store(ct); cl <- load_cells(ct); dat <- load_ct(ct)
stopifnot(identical(rownames(dat$M), st$genes))
# 单细胞矩阵按样本求和 = 官方伪 bulk（再查一次）
chk <- sapply(c(1, 50, ncol(dat$M)), function(s) all(rowSums(cl$C[, cl$by_sample[[as.character(s)]], drop = FALSE]) == dat$M[, s]))
stopifnot(all(chk))

comps <- st$compounds; ord <- !(comps %in% PC)
rms <- sqrt(colMeans(st$slp^2)); minN <- sapply(comps, function(d) min(st$S$n_cells[st$S$sm_name == d]))
pick <- function(score, ok, k, dec = FALSE) { o <- order(score * ifelse(dec, -1, 1)); o <- o[ok[o]]; comps[head(o, k)] }
sel <- unique(c(weak = pick(rms, ord & minN >= 10, 2), strong = pick(rms, ord, 2, TRUE),
                lowN = pick(minN, ord & minN >= 2, 2), mid = pick(abs(rms - median(rms[ord])), ord, 2)))
cls <- setNames(rep(c("weak", "strong", "lowN", "mid"), each = 2), c(pick(rms, ord & minN >= 10, 2), pick(rms, ord, 2, TRUE),
                pick(minN, ord & minN >= 2, 2), pick(abs(rms - median(rms[ord])), ord, 2)))
cat(ct, "selected:", paste(sprintf("%s(%s, minN %d, rms %.2f)", sel, cls[sel], minN[sel], rms[match(sel, comps)]), collapse = "; "), "\n")

# (1) 恒等检查
id <- sapply(sel, function(d) { J <- which(st$S$sm_name == d); max(abs(fast_update(st, d, dat$M[, J, drop = FALSE])$slp - st$slp[, match(d, comps)])) })
cat("identity max |fast(original) - official|:", sprintf("%.2e", id), "\n")

# (2) 重抽后比较
tasks <- expand.grid(d = sel, r = 1:2, stringsAsFactors = FALSE)
res <- mclapply(seq_len(nrow(tasks)), function(k) {
  d <- tasks$d[k]; r <- tasks$r[k]; ci <- match(d, comps); J <- which(st$S$sm_name == d)
  set.seed(1000 * ci + r); Cnew <- resample_drug(st, cl, d, "nm1")
  fu <- fast_update(st, d, Cnew)
  dat2 <- dat; storage.mode(dat2$M) <- "double"; dat2$M[, J] <- Cnew
  f <- suppressWarnings(fit_one_ref(dat2, st$ref)); j <- match(d, f$compounds)
  fa <- suppressWarnings(fit_one(dat2)); ja <- match(d, fa$compounds)
  full <- f$slp[, j]; orig <- st$slp[, ci]; auto <- fa$slp[, ja]
  data.frame(cell_type = ct, sm_name = d, class = cls[d], rep = r, min_cells = minN[d], row_rms = rms[ci],
             pert_rms = sqrt(mean((full - orig)^2)), diff_rms = sqrt(mean((fu$slp - full)^2)), diff_max = max(abs(fu$slp - full)),
             ratio = sqrt(mean((fu$slp - full)^2)) / sqrt(mean((full - orig)^2)),
             cor_change = cor(fu$slp - orig, full - orig),
             t_ratio = sqrt(mean((fu$t - f$t[, j])^2)) / sqrt(mean((f$t[, j] - st$t[, ci])^2)),
             identity_max = id[d], ref_flip = auto_ref(dat2$M) != st$ref,
             flip_effect = sqrt(mean((auto - full)^2)) / sqrt(mean((full - orig)^2)),
             in_scope = minN[d] >= 6)
}, mc.cores = nc, mc.preschedule = FALSE)
bad <- !sapply(res, is.data.frame); if (any(bad)) { print(res[bad]); stop("some tasks failed") }
R <- do.call(rbind, res); rownames(R) <- NULL
write.csv(R, file.path(Q3, "02_resampling/results", paste0("fast_validation_", tag(ct), ".csv")), row.names = FALSE)
print(R[, c("sm_name", "class", "rep", "min_cells", "in_scope", "pert_rms", "diff_rms", "diff_max", "ratio", "cor_change", "t_ratio", "ref_flip", "flip_effect")], digits = 3)
idf <- max(abs(fit_one_ref(dat, st$ref)$slp - st$slp))
S2 <- R[R$in_scope & R$pert_rms > 1e-8, ]
cat(sprintf("fixed-ref pipeline on original data vs official: max |diff| %.2e\n", idf))
cat(sprintf("PASS identity: %s | PASS agreement (in-scope rows, ratio <= 0.05): %s | in-scope max ratio %.4f | all-rows max ratio %.4f | ref flips %d of %d  [%.0fs]\n",
            all(id < 1e-8) && idf < 1e-8, all(S2$ratio <= 0.05), max(S2$ratio), max(R$ratio[R$pert_rms > 1e-8]), sum(R$ref_flip), nrow(R),
            as.numeric(difftime(Sys.time(), t0, units = "secs"))))
