# 修订记录：队友问题三、问题四（2026-12-01）

> 目录已重组：`limma/` → `6_noise_floor/teammate/`，`target_expression/` → `7_target_expression/`；原版在 `teammate_Q3Q4/original/`。

- 依据：`../../6_noise_floor/审计_队友问题三四.md`。
- 原版：`../../original/data_analysis/`，不修改。
- 本目录：在原版代码与结果的基础上修补。原有文件除下表所列外都没有改动；原脚本的输出被重跑结果覆盖的地方，下表已注明。

## 一、改动总表

| # | 审计意见 | 处理 | 新文件 / 改动 | 结果 |
|---|---|---|---|---|
| Q3-1 | 零信号 floor 被称为"精确 / 绝对下界"，但 33.7% 的行（弱行 50.7%）标签均方根已经低于它 | 改名为"零信号噪声水平（情景估计）"；另外并列报告逐行有效的严格下限 | `limma/q3r_decomp.py` | 严格下限在 451 行上 0% 被突破；零信号水平 34–52% 被突破，确认不是下界 |
| Q3-2 | 泄漏检查的 below-floor 论证是循环的；共享份额只算了 DMSO 参照（6.25%） | 删去该论证；共享份额改为设计推算 18.6%、加权伪药 23–28%；"无泄漏"改以代码隔离为依据 | `limma/q3r_decomp.py`（报告末节） | 若共享部分被完全学到，floor 最多下降 10–15%（原说法 3.2%） |
| Q3-3 | 强度分层用插入估计 + 非中心 t（含 λ²/2df 项），偏高 | 信号部分改用分档 NPMLE 反卷积（问题三阶段 1/1b 的验证方法），去掉 σ̂ 项；原公式按同样输入并列重算 | `limma/q3r_floor.py` | 弱锚点：B 0.716 → 0.672，髓系 0.718 → 0.670；官方测试上端 0.706 → 0.661 |
| Q3-4 | 自建管线不是逐值复现（相关 0.97–0.98，最大差 74–165），且用了 robust eBayes | null 改用官方计数与官方设置（逐值复现 de_train），普通 eBayes，对数尾概率 | `limma/q3r_null.R` | B 0.633、髓系 0.597、NK 0.599、CD4+ 0.553、CD8+ 0.553、调节性 T 0.544（原 0.647 / 0.612 / 0.633 / 0.551 / 0.561 / 0.510） |
| Q3-5 | 误差分解的噪声份额基于偏高的 floor | 三种噪声定义并列（原常数 / 修订零信号 / 严格下限），给出份额的区间 | `limma/q3r_decomp.py` | equal-row 噪声份额：至少 52–54%（严格），情景 75–81% |
| Q3-6 | T/NK 的 null 只有 10 次 | 每种细胞类型 100 次 | `limma/q3r_null.R` | 置信区间收窄（例如 NK 的标准误约 0.006） |
| Q3-7（新） | 报告里的模型数字（ensemble 0.909 等）来自未入库的 `results/predictions/P1__*.npz`，无法复现；而 `methods/12_ensemble` 自己的基准分数是 A 3.81（CD8+ 10.5），说明那个实现是坏的 | 修订版的分解改用可复现的模型：项目的 blend v1 / v2（`6_noise_floor/out/stage4_protoA_preds*.csv`）与全零 | 报告注明 | 原报告中模型行的数字只作为队友机器上的记录保留 |
| Q4-1 | 特异性 spec 中细胞抽样噪声占比中位数约 56%，阴性结果可能是被噪声稀释 | 用问题三逐行下限从 spec² 中扣除噪声（严格版与加孔一级噪声版），重跑主统计量与三种置换 | `target_expression/q4r_run.py`，`outputs/variants/` | 扣除噪声后仍无关联：ρ = −0.048（严格）/ +0.021（加孔一级噪声），所有 p > 0.15。阴性结论成立 |
| Q4-2 | AXL 的 p = 0.026 是事后检验 | 改为描述性个例 | 报告措辞 | — |
| Q4-3 | "约 185 个样本的小模型"说法错误 | 更正：T/NK 标签来自全部样本拟合（约 570 个样本） | `target_expression/PROBLEM4_REPORT.md` 第 227 行 | — |
| Q4-4（复现） | 原基线文件未入库，生成依赖 duckdb 与自建 normpseudobulk | 用官方计数按原定义重建基线（DMSO 孔按供体求和 → log2(CPM+1) → 供体平均），原分析全部重跑 | `target_expression/q4r_run.py`，`outputs/`（覆盖） | 主统计量复现（ρ +0.001 → +0.001）；进入分析的药 111 → 120；specrel 的 −0.216 变为 −0.037；6 细胞池化 ρ +0.299 → −0.013（说明这个数不稳）；同靶点药对、AXL 富集比与原版相同 |

## 二、环境说明（服务器）

- 服务器没有 duckdb 和 statsmodels，matplotlib 与 numpy 2 不兼容。因此：
  - 问题三：原 `problem3.py` 不能直接运行，修订计算放在新脚本里；
  - 问题四：`problem4.py` 只改了一处，statsmodels 不可用时跳过 OLS 附表（不属于主统计量）；figures 没有重跑，`outputs/figures/` 仍是原版的图。
- 运行顺序：
  1. `limma/q3r_null.R`（每种细胞类型一次，100 次抽样）；
  2. `limma/q3r_floor.py`；
  3. `limma/q3r_decomp.py`；
  4. `target_expression/q4r_run.py`。

## 三、新输出

- `limma/outputs/dmso_null_revised/`：`null_<细胞>_draws.csv`、`null_<细胞>_gene_ms.csv`、`floor_by_row.csv`、`floor_by_strength_summary.json`、`decomp_rows.csv`、`decomp_summary.csv`、`below_floor.csv`、`decomp_report.txt`。
- `target_expression/outputs/`：原分析重跑结果（覆盖）、`baseline_logcpm.parquet`（重建）、`variants/{raw_same,dn_strict,dn_ext}/`、`variants/summary.csv`、`q4r_summary.txt`。
