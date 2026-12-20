# 23_var_split.R  阶段 2 第 1 步：把一种（伪）药对 DMSO 的对比的方差，按样本来源拆开（逐基因，用官方的设计矩阵与 voom 权重）。
# lmFit 的加权系数 b = (X'WX)^-1 X'W y，对比 c'b = sum_i a_i y_i，a_i = w_i x_i' (X'WX)^-1 c。
# 若各孔噪声独立、方差 sigma^2 / w_i（voom 的模型），则 Var(c'b) = sigma^2 sum_i a_i^2 / w_i = sigma^2 c'(X'WX)^-1 c。
# 拆成：own（这种药自己的 3 孔）、dmso（DMSO 参照孔）、pc（阳性对照孔）、other（其他药的孔，通过供体/板/行系数进入）。
# 同时给出同方差（w = 1）时的拆分，作为核对：普通药对 48 孔 DMSO 时，own 份额 = 48/59（README 第 4 节）。
# 用法: Rscript 23_var_split.R <fit_store 名> <核数>     输出: Q3_实验噪声与预测误差/split/<名>.csv（每隔 3 个基因取 1 个）
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
source(file.path(dirname(normalizePath(script)), "../5.1a_孔内重抽样/12_fastlib.R"))
suppressMessages(library(parallel))
a <- commandArgs(trailingOnly = TRUE); nm <- a[1]; nc <- as.integer(a[2])
st <- readRDS(file.path(Q3, "fit_store", paste0(nm, ".rds")))
comp <- st$compounds[grepl("^(PSEUDO_DMSO_|PCSPLIT_)", st$compounds)]
if (length(comp) != 1) comp <- st$compounds[1]                   # 普通拟合：仅作核对，取第一种药
ci <- match(comp, st$compounds); X <- st$design; cc <- numeric(ncol(X)); cc[st$comp_col[ci]] <- 1; cc[st$dmso_col] <- -1
grp <- ifelse(st$S$sm_name == comp, "own", ifelse(st$S$sm_name == "Dimethyl Sulfoxide", "dmso",
              ifelse(st$S$sm_name %in% c("Belinostat", "Dabrafenib"), "pc", "other")))
parts <- function(w) {   # 用 QR 求 (X'WX)^-1 c（与 lmFit 的 lm.wfit 相同的数值方法）；加权后秩亏的基因返回 NA
  qx <- qr(X * sqrt(w)); if (qx$rank < ncol(X)) return(rep(NA_real_, 5))
  Rm <- qr.R(qx); pv <- qx$pivot; v <- numeric(ncol(X)); v[pv] <- backsolve(Rm, forwardsolve(t(Rm), cc[pv]))
  ai <- w * as.vector(X %*% v); q <- ai^2 / w
  c(tapply(q, factor(grp, levels = c("own", "dmso", "pc", "other")), sum), total = sum(cc * v))
}
gs <- seq(1, length(st$genes), by = 3)
R <- do.call(rbind, mclapply(gs, function(g) parts(st$weights[g, ]), mc.cores = nc))
u <- parts(rep(1, nrow(X)))
dir.create(file.path(Q3, "split"), showWarnings = FALSE)
out <- data.frame(gene_idx = gs, R, su_chk = st$su[gs, st$comp_col[ci]])
write.csv(out, file.path(Q3, "split", paste0(nm, ".csv")), row.names = FALSE)
cat(sprintf("%s [%s]: own share weighted median %.3f (unit weights %.3f; sum check %.1e); dmso %.3f pc %.3f other %.3f\n", nm, comp,
            median(R[, "own"] / R[, "total"], na.rm = TRUE), u["own"] / u["total"], max(abs(rowSums(R[, 1:4]) / R[, "total"] - 1), na.rm = TRUE),
            median(R[, "dmso"] / R[, "total"], na.rm = TRUE), median(R[, "pc"] / R[, "total"], na.rm = TRUE),
            median(R[, "other"] / R[, "total"], na.rm = TRUE)))
cat(sprintf("  rank-deficient genes: %d
", sum(is.na(R[, "total"]))))
