# 21_calib.R  阶段 1b：k^2 的迭代自助法校正。
# 背景（20_diagnose.py，开发集）：npmle 偏低 7-22% 中，绝大部分来自 k^2 被低估（低表达基因只有真值的 0.65-0.80 倍，
#   高表达基因约为 1；与每孔细胞数无关）；k 用真值时反卷积只偏低 0-5%，t 的正态近似偏低 0-7%。
# 校正（迭代自助法，Hall 1992 的思路；没有可调参数）：
#   在"基底"多重集 X 上：truth = Bt 次从 X 有放回抽 N 个（plain）得到的 t 的方差 k2P；
#   L 个假观测 X*_m（从 X plain 抽 N 个），每个内做 B 次 nm1 -> k2hat_m。
#   校正比 rho_b = sum_{g in b} mean_m k2hat_m / sum_{g in b} k2P，b = 表达量五分位 x k 五分位（25 档，k 取基底上 nm1 的 k）；
#   校正后 k2_bc = k2hat(X) / rho_b。
# 两种模式：
#   calib   基底 = 原始数据（用于真实的阶段 1 下限）            输出 cal/<目录名>/r<ci>_k2P.f64、r<ci>_m<m>_k2hat.f64
#   triple  基底 = 18_double_boot.R 中的假观测 X*_l（重放其随机数复现），用于检验校正：校正 X*_l 上的 k2hat 后再与 V_true 比
#           输出 tri/<目录名>/r<ci>_l<l>_k2P.f64、r<ci>_l<l>_m<m>_k2hat.f64
# 参数事先定好：Bt = 100，L = 2，B = 100；triple 只用 l = 1, 2。
# 用法: Rscript 21_calib.R <calib|triple> <目录名> <核数> <ci 列表>
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
source(file.path(dirname(normalizePath(script)), "../02_resampling/12_fastlib.R"))
suppressMessages(library(parallel))
a <- commandArgs(trailingOnly = TRUE); mode <- a[1]; nm <- a[2]; nc <- as.integer(a[3]); cis <- as.integer(strsplit(a[4], ",")[[1]])
Bt <- 100L; L <- 2L; B <- 100L; LSEL <- 1:2
t0 <- Sys.time()
st <- readRDS(file.path(Q3, "fit_store", paste0(nm, ".rds"))); cl <- load_cells(st$cell_type)
out <- file.path(Q3, if (mode == "calib") "cal" else "tri", nm); dir.create(out, recursive = TRUE, showWarnings = FALSE)
G <- length(st$genes)
wsum <- function(cols, k) as.vector(cl$C[, cols, drop = FALSE] %*% k)
wr <- function(x, f) writeBin(as.double(x), file.path(out, f))

res <- mclapply(cis, function(ci) {
  d <- st$compounds[ci]; J <- which(st$S$sm_name == d)
  cols <- lapply(J, function(s) cl$by_sample[[as.character(s)]]); N <- lengths(cols); stopifnot(all(N >= 2))
  counts <- function(K, scale = rep(1, length(N))) sapply(seq_along(N), function(k) wsum(cols[[k]], K[[k]]) * scale[k])
  draw <- function(base, m) lapply(seq_along(N), function(k) tabulate(sample(rep(seq_len(N[k]), base[[k]]), m[k], replace = TRUE), N[k]))
  tvar <- function(Ks, sc = rep(1, length(N))) { T <- sapply(Ks, function(K) fast_update(st, d, counts(K, sc))$t); apply(T, 1, var) }
  calib <- function(base, pre) {
    wr(tvar(lapply(seq_len(Bt), function(b) draw(base, N))), paste0(pre, "_k2P.f64"))
    for (m in seq_len(L)) {
      Xs <- draw(base, N)
      wr(tvar(lapply(seq_len(B), function(b) draw(Xs, N - 1)), N / (N - 1)), sprintf("%s_m%d_k2hat.f64", pre, m))
    }
  }
  chk <- NA
  if (mode == "calib") {
    set.seed(555000 + ci); calib(lapply(N, function(n) rep(1L, n)), sprintf("r%d", ci))
  } else {
    # 重放 18_double_boot.R 的随机数，复现假观测 X*_l 的计数 K1
    set.seed(777000 + ci)
    plain <- function() lapply(N, function(n) tabulate(sample.int(n, n, replace = TRUE), n))
    Bt18 <- 200L; B218 <- 100L; K1s <- list()
    for (b in seq_len(Bt18)) plain()
    for (l in seq_len(max(LSEL))) {
      K1 <- plain(); K1s[[l]] <- K1
      for (b in seq_len(B218)) lapply(seq_along(N), function(k) tabulate(sample(rep(seq_len(N[k]), K1[[k]]), N[k] - 1, replace = TRUE), N[k]))
    }
    chk <- 0
    for (l in LSEL) {
      obs <- readBin(file.path(Q3, "dbl", nm, sprintf("r%d_l%d_obs.f32", ci, l)), "numeric", n = G, size = 4)
      chk <- max(chk, max(abs(fast_update(st, d, counts(K1s[[l]]))$t - obs)))
      set.seed(888000 + 10 * ci + l); calib(K1s[[l]], sprintf("r%d_l%d", ci, l))
    }
  }
  data.frame(ci = ci, sm_name = d, min_cells = min(N), replay_maxdiff = chk)
}, mc.cores = nc, mc.preschedule = FALSE)
bad <- !sapply(res, is.data.frame); if (any(bad)) { print(res[bad]); stop("some rows failed") }
R <- do.call(rbind, res); R$run <- nm
f <- file.path(out, "rows.csv"); if (file.exists(f)) R <- rbind(read.csv(f), R)
write.csv(R, f, row.names = FALSE)
cat(sprintf("%s %s: rows %s  replay max diff %.2g  [%.0fs]\n", mode, nm, paste(cis, collapse = ","), max(R$replay_maxdiff),
            as.numeric(difftime(Sys.time(), t0, units = "secs"))))
