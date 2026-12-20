# 18_double_boot.R  阶段 1 第 4 步：双重自助法检验"重抽样 + 去偏"能否找回已知真值（不依赖任何分布假设）。
#
# 背景：伪药检验（16_debias.py）未通过，但 oracle 本身假设 c 服从正态，而伪药的观测 t 有超额峰度，分不清是谁错了。
# 做法（自助法世界）：
#   总体 P0 = 药 d 各孔中原始的 c 类细胞（每孔 N_k 个）。"一次实验" = 每孔从 P0 有放回抽 N_k 个细胞（plain）。
#   真值   V_true = Var[ f(t(一次实验)) ]，逐基因；用 Btruth 次 plain 抽样直接算出（其余一切固定，与阶段 1 相同）。
#   检验   做 L 次"假观测" X*_l（plain 抽样），把它当作观测数据，原样走阶段 1 的流程：
#          在 X*_l 的细胞（多重集）内做 B2 次 nm1 重抽样 -> k^2 与以 t(X*_l) 为中心的 t* -> 16_debias.py 的 estimate()。
#          nm1 在 X*_l 上估计的正是"从 P0 抽 N_k 个"的方差，所以估计目标与 V_true 一致。
# 事先定好的通过标准（在运行前写定）：
#   每种细胞类型，分别在伪药行与真实药行上：npmle 的行平均下限 / V_true 的行平均 - 1，对全部行和 l 取平均，落在 ±5% 以内。
#   同时报告 naive、scale、oracle 在自助法世界中的偏差；若 npmle 通过而 oracle 明显偏离，说明伪药检验的失败来自 oracle 的正态假设。
# 真实药行的选取（按规则，不看阶段 1 的下限）：每种 T/NK 细胞类型的 in_scope 行中，按"其他 T/NK 细胞类型中的强度"最弱 3 行、
#   最强 3 行，以及每孔最少细胞数最少的 3 行；B、髓系各取最弱 2 行、最强 2 行。
# 用法: Rscript 18_double_boot.R <resample 下的目录名> <核数> <ci 列表，逗号分隔> [L=4] [Btruth=200] [B2=100]
# 输出: Q3_实验噪声与预测误差/dbl/<目录名>/r<ci>_truth_t.f32 (Btruth x G)、r<ci>_l<l>_obs.f32 (G)、r<ci>_l<l>_t.f32 (B2 x G)
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
source(file.path(dirname(normalizePath(script)), "../5.1a_孔内重抽样/12_fastlib.R"))
suppressMessages(library(parallel))
a <- commandArgs(trailingOnly = TRUE); nm <- a[1]; nc <- as.integer(a[2]); cis <- as.integer(strsplit(a[3], ",")[[1]])
L <- if (length(a) >= 4) as.integer(a[4]) else 4L; Bt <- if (length(a) >= 5) as.integer(a[5]) else 200L
B2 <- if (length(a) >= 6) as.integer(a[6]) else 100L
t0 <- Sys.time()
st <- readRDS(file.path(Q3, "fit_store", paste0(nm, ".rds"))); cl <- load_cells(st$cell_type)
out <- file.path(Q3, "dbl", nm); dir.create(out, recursive = TRUE, showWarnings = FALSE)
G <- length(st$genes)

wsum <- function(cols, k) as.vector(cl$C[, cols, drop = FALSE] %*% k)
res <- mclapply(cis, function(ci) {
  d <- st$compounds[ci]; J <- which(st$S$sm_name == d)
  cols <- lapply(J, function(s) cl$by_sample[[as.character(s)]]); N <- lengths(cols); stopifnot(all(N >= 2))
  set.seed(777000 + ci)
  plain <- function() lapply(N, function(n) tabulate(sample.int(n, n, replace = TRUE), n))
  counts <- function(K, scale = rep(1, length(N))) sapply(seq_along(N), function(k) wsum(cols[[k]], K[[k]]) * scale[k])
  # 真值：从 P0 直接做 plain 抽样
  Tt <- matrix(0, G, Bt)
  for (b in seq_len(Bt)) Tt[, b] <- fast_update(st, d, counts(plain()))$t
  writeBin(as.vector(Tt), file.path(out, sprintf("r%d_truth_t.f32", ci)), size = 4)
  for (l in seq_len(L)) {
    K1 <- plain()                                               # 假观测 X*_l 中每个原始细胞出现的次数
    writeBin(fast_update(st, d, counts(K1))$t, file.path(out, sprintf("r%d_l%d_obs.f32", ci, l)), size = 4)
    T2 <- matrix(0, G, B2)
    for (b in seq_len(B2)) {                                    # 在 X*_l 的多重集内做 nm1：抽 N-1 个，乘 N/(N-1)
      K2 <- lapply(seq_along(N), function(k) tabulate(sample(rep(seq_len(N[k]), K1[[k]]), N[k] - 1, replace = TRUE), N[k]))
      T2[, b] <- fast_update(st, d, counts(K2, N / (N - 1)))$t
    }
    writeBin(as.vector(T2), file.path(out, sprintf("r%d_l%d_t.f32", ci, l)), size = 4)
  }
  data.frame(ci = ci, sm_name = d, min_cells = min(N), L = L, Btruth = Bt, B2 = B2)
}, mc.cores = nc, mc.preschedule = FALSE)
bad <- !sapply(res, is.data.frame); if (any(bad)) { print(res[bad]); stop("some rows failed") }
R <- do.call(rbind, res); R$run <- nm
f <- file.path(out, "rows.csv"); if (file.exists(f)) R <- rbind(read.csv(f), R)
write.csv(R, f, row.names = FALSE)
cat(sprintf("%s: rows %s  [%.0fs]\n", nm, paste(cis, collapse = ","), as.numeric(difftime(Sys.time(), t0, units = "secs"))))
