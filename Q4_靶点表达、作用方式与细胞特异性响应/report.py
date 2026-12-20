"""Report section 6: association, pair similarity and residual transfer."""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
association = HERE / "6.1_靶点相对表达与响应特异性/outputs"
data = pd.read_csv(association / "assoc_table_max.csv")
assert len(data) == 480 and data.sm_name.nunique() == 120
print("Spearman:", data["Z"].corr(data["spec"], method="spearman"))
permutations = pd.read_csv(association / "permutation_results.csv")
print(permutations.query("stat == 'rho_spec' and null == 'N1_target_perm'")[["obs", "p_two"]])
pairs = pd.read_csv(HERE / "6.2_作用方式与跨细胞响应模式/out/pairs_all.csv")
print(pairs.groupby("group")["cos"].agg(["size", "mean"]).round(4))
out = HERE / "6.3_共享靶点与预测修正/out"
tune = pd.read_csv(out / "e2_rows.csv")
grid = tune.filter(regex=r"^w[0-9]").mean()
assert len(tune) == 53
selected = float(grid.idxmin()[1:])
print("53 个选权组合的平均行误差")
print(grid.round(7).to_string())
print("选定权重", selected)
transfer = pd.read_csv(out / "e1_rows.csv").query("model == 'blend'").copy()
assert len(transfer) == 16 and transfer.selected_w.eq(selected).all()
transfer["wins"] = transfer.corrected < transfer.base
transfer["all"] = "全部"
for group in ["cell", "all"]:
    print(transfer.groupby(group).agg(
        base=("base", "mean"), selected=("corrected", "mean"),
        original_w03=("corrected_w03", "mean"), w05=("corrected_w05", "mean"),
        wins=("wins", "sum"), n=("wins", "size")).round(3))
