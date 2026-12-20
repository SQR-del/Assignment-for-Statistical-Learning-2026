# 25a_pseudo_depth.R  阶段 2 第 2 步的输入：每个 DMSO 伪药的 3 孔相对其余 DMSO 孔的有效文库大小与细胞数（对数差的平均）。
# （2026-11-30 补：原先在命令行里临时算，现落盘以便复现。）
# 输出: Q3_实验噪声与预测误差/5.1b_对照孔重分组/results/stage2_pseudo_depth.csv（tag, ps, dlib, dcells），供 25_cross_ct.py 使用
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
source(file.path(dirname(normalizePath(script)), "../5.1a_孔内重抽样/12_fastlib.R"))
fs <- list.files(file.path(Q3, "fit_store"), pattern = "__pseudo_"); out <- NULL
for (f in fs) {
  st <- readRDS(file.path(Q3, "fit_store", f)); nm <- sub(".rds$", "", f); tg <- sub("__pseudo_.*", "", nm); ps <- sub(".*__pseudo_", "", nm)
  S <- st$S; le <- st$lib_size * st$norm_factors; j <- S$sm_name == paste0("PSEUDO_DMSO_", ps); r <- S$sm_name == DMSO
  out <- rbind(out, data.frame(tag = tg, ps = ps, dlib = mean(log(le[j])) - mean(log(le[r])),
                               dcells = mean(log(S$n_cells[j])) - mean(log(S$n_cells[r]))))
}
write.csv(out, file.path(Q3, "5.1b_对照孔重分组/results", "stage2_pseudo_depth.csv"), row.names = FALSE)
