# 26_library.R  阶段 2 第 4 步：library（板 x 行）随机效应的方差分量 lambda。
# 模型：孔噪声 = 独立部分（方差 1）+ library 共享部分（方差 lambda），Sigma = I + lambda Z Z'（Z = library 指示矩阵）。
# 设计推算（同方差、OLS，与 04_design_corr.py 相同的简化）：对比 L = C'(X'X)^-1 X'，Cov = L L' + lambda (LZ)(LZ)'。
# 实测：弱药（按其他 T/NK 细胞类型中的强度，取较弱的一半）两两之间官方 t 的跨基因相关；先去掉每列 t 随表达量的趋势
#   （50 个表达量分档的档内均值；阶段 2 发现零信号 t 含有随孔深度变化的表达量趋势，会污染跨基因相关）。
# 四类位置关系：other / same_set（同组板不同行）/ same_row（同一行另一组板）/ same_row_set（同一行同组板）。
# lambda 取使四类平均相关的残差平方和最小的值（格点 0-1，步长 0.005）；同时给出 lambda = 0 的推算以便比较。
# 用法: Rscript 26_library.R     输出: q3_noise/03_sources/results/stage2_library.txt, q3_noise/03_sources/results/stage2_library_pairs.csv
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
source(file.path(dirname(normalizePath(script)), "../02_resampling/12_fastlib.R"))
R1 <- read.csv(file.path(Q3, "02_resampling/results", "stage1_rows.csv"))
SETS <- c(plate_0 = "A", plate_4 = "A", plate_5 = "A", plate_1 = "B", plate_2 = "B", plate_3 = "B")
lines <- c(); say <- function(...) { s <- sprintf(...); cat(s, "\n"); lines <<- c(lines, s) }
allp <- NULL
for (tg in c("NK_cells", "T_cells_CD4_", "T_cells_CD8_", "T_regulatory_cells")) {
  st <- readRDS(file.path(Q3, "fit_store", paste0(tg, ".rds"))); S <- st$S; X <- st$design
  r <- R1[R1$tag == tg & !is.na(R1$strength_other), ]; weak <- r$sm_name[r$strength_other <= median(r$strength_other)]
  ci <- which(st$compounds %in% weak); comps <- st$compounds[ci]
  pos <- t(sapply(comps, function(d) { j <- S$sm_name == d; c(set = unname(SETS[S$plate_name[j][1]]), row = S$row[j][1]) }))
  C <- matrix(0, ncol(X), length(ci)); C[cbind(st$comp_col[ci], seq_along(ci))] <- 1; C[st$dmso_col, ] <- -1
  L <- t(C) %*% solve(crossprod(X), t(X)); Z <- model.matrix(~ 0 + factor(S$library_id)); LZ <- L %*% Z
  V0 <- tcrossprod(L); V1 <- tcrossprod(LZ)
  am <- rowMeans(st$E); q <- pmin(floor((rank(am) - 1) * 50 / length(am)), 49)
  Tt <- st$t[, ci]; Tt <- Tt - apply(Tt, 2, function(x) ave(x, q))
  O <- cor(Tt)
  pr <- which(upper.tri(O), arr.ind = TRUE)
  cls <- ifelse(pos[pr[, 1], "row"] == pos[pr[, 2], "row"], ifelse(pos[pr[, 1], "set"] == pos[pr[, 2], "set"], "same_row_set", "same_row"),
                ifelse(pos[pr[, 1], "set"] == pos[pr[, 2], "set"], "same_set", "other"))
  pred <- function(lam) { V <- V0 + lam * V1; R <- cov2cor(V); tapply(R[pr], cls, mean) }
  obs <- tapply(O[pr], cls, mean); grid <- seq(0, 1, by = 0.005)
  sse <- sapply(grid, function(l) sum((pred(l) - obs)^2)); lam <- grid[which.min(sse)]
  say("%s  弱药 %d 种、%d 对  lambda = %.3f", tg, length(ci), nrow(pr), lam)
  tab <- rbind(observed = obs, pred_lambda0 = pred(0), pred_lambda_hat = pred(lam), n_pairs = table(cls)[names(obs)])
  lines <- c(lines, capture.output(print(round(tab, 3)))); print(round(tab, 3))
  allp <- rbind(allp, data.frame(tag = tg, d1 = comps[pr[, 1]], d2 = comps[pr[, 2]], cls = cls, r = O[pr]))
}
writeLines(lines, file.path(Q3, "03_sources/results", "stage2_library.txt"))
write.csv(allp, file.path(Q3, "03_sources/results", "stage2_library_pairs.csv"), row.names = FALSE)
