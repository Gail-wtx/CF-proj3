# Project 3 要求与交付矩阵（方案三：CogAlpha 强基准微观结构正交增量）

本文件逐条对照 Project 3 课程要求（PDF 第 2–10 页）与仓库中的实际证据，供复查与验收。研究细节见
`evidence/project3/project3_report.md`，复现步骤见第 5 节。

## 1. 要求对照

| 课程要求 | 交付位置 | 状态与说明 |
| --- | --- | --- |
| 假设卡：机制、方向、新增、否定条件、预定对照，实验前写定（第 2 页） | `evidence/project3/hypothesis_and_factor_card.md` §一 | 已交付：研究对象（1000 只主板 A 股静态快照，10 日标签）、机制与方向（量价背离衰减，分数越高预期收益越高）、相对 P2 新增（6 因子冻结基准 A + 9 个受控微观结构候选）、否定条件（反例反超 / 残差 IC 不显著 / 合成 C 不改善）、预定对照（A/B/C + 变体 + 反例）。筛选期的变体降级过程在因子卡中如实披露。 |
| 因子卡：名称、公式、字段、回看窗口、预期方向、信息可用时间；池、去极值、标准化、并列、缺失、零方差规则；接入 P1 的 `date, asset, factor, value` 输出；小样本核验（第 4 页） | 同文件 §二；`configs/project3.yaml`；`evidence/project3/preprocessing_audit.json`；`evidence/project3/manual_check_audit.json` | 已交付：`p3_pv_divergence` 公式 `-corr_w(r_t, diff(log(volume_t)))`、窗口 20、仅用形成日及以前数据、次日开盘成交；逐日截面 MAD(5.0) 缩尾 + Z-score；Rank IC 用 `rank(method='average')`；窗口不足/零方差的日期显式置 NaN 并计数（A：9 天、B：20 天，零方差 0 天）；4 只样本股手算最大误差 2.2e-16；因果检查（前缀不变性 + 未来扰动）通过；标准 4 列长表已导出（`factors_long_eval.csv`，242 万行，超 GitHub 单文件上限，重跑再生）。 |
| 公平对照：同样本、同标签、同调仓与成本下比较 A（基准）/ B（新因子）/ C（合成），共同有效样本直接比较并单独报告原始覆盖率（第 5 页） | `evidence/project3/abc_comparison.csv`；`project3_report.md` §2 | 已交付：A/B/C 使用共同有效样本（覆盖率 97.21%），原始覆盖率单独列示（A 97.41% / B 97.21%）；成本买 5bp、卖 15bp，10 日调仓，标签 10 日；IC/Rank IC、NW t、区块重采样 p、分组收益、净收益、夏普、回撤、换手、成本齐全。 |
| 增量检验：先相关性诊断，再从加入/移除、残差化、截面回归中至少选一种（第 6 页） | `evidence/project3/incremental_tests.json`；`daily/correlation_daily.csv`、`daily/residual_ic_daily.csv`、`daily/fama_macbeth_daily.csv` | 已交付四种：逐日截面相关（Spearman 均值 0.0946）、加入/移除 C−A（净收益差 −47.4pp、夏普差 −0.140）、残差化（NW t = 2.10，p = 0.036；区块重采样 p = 0.028）、Fama-MacBeth（β_B p = 0.453 不显著，如实披露）。 |
| 稳健性：至少两个不同维度，提前选定检验维度并说明排查的解释（第 7 页） | `evidence/project3/robustness_summary.csv`；第 3 节 | 已交付四个维度：时间子区间、成本情景、流动性分层、窗口敏感性；`configs/project3.yaml` 中 `sensitivity_windows` 等参数在实验前固定。 |
| 搜索纪律：先定边界、保留全部尝试、按时间评估、冻结后评价、不显著也报告（第 8 页） | `evidence/project3/candidate_ledger.csv` / `candidate_ledger.md`；`summary.json` 的 `multiple_testing` | 已交付：9 个受控候选全量登记（含 1 主假设、1 变体、1 方向反例、5 个同域淘汰候选）；开发期评估后冻结，评估期与 P5 保留期不复用；White's Reality Check 校正 p = 0.005、BH-FDR q 值逐项列示；未通过项（Fama-MacBeth β_B、合成 C 未超基准 A）完整报告。 |
| 自主扩展：有证据支撑的方向（第 9 页） | `project3/factors.py`（9 个受控候选）；`project3/stats.py`（NW-HAC、区块重采样、BH、WRC）；`docs/PROJECT3_AI_ASSIST_RECORD.md` | 已交付：受约束的候选生成（搜索预算 9 个、淘汰记录、独立评估）+ 统计严谨性扩展（重叠 10 日标签依赖，用 HAC 与区块重采样修正）；AI 帮助与知识污染披露见专门文档。 |
| 提交材料：假设卡/因子卡、代码与数据说明、候选与实验清单、结果报告与失败分析（第 10 页） | 第 4 节自查清单；`README.md`「Project 3」节；`evidence/project3/`；`reports/project3/` | 代码已并入平台（`src/cfquant/project3/`、`ui_project3.py`、「因子创新 · P3」页面、`scripts/run_project3.py`、`tests/test_project3.py`）；真实快照为私有数据不入库，证据含其 SHA-256；失败分析与边界见报告 §5。 |

## 2. 关键数字（真实快照 `mainboard1000_20260918`，证据冻结）

- 评估期（2023-01-01–2024-12-31）：A Rank IC 0.0667 / B 0.0384 / C 0.0695（NW t = 3.89）；残差化 Rank IC 0.0259（p = 0.036，boot p = 0.028）；Fama-MacBeth β_B p = 0.453。
- P5 保留期（2025-01-01–2026-09-18，一次性、不调参）：A Rank IC 0.0270（NW t = 1.06）；B Rank IC 0.0306（NW t = 2.49，boot p = 0.0067）；C 0.0407（NW t = 2.04）。
- 否定条件审计：反例未反超主因子（False）；残差 IC 显著为正（True）；合成 C 扣费净夏普未超基准 A（False，如实披露）。

## 3. 稳健性四维度与排查目标（第 7 页要求“说明每项检验要排查的解释”）

| 维度 | 情景 | 要排查的解释 |
| --- | --- | --- |
| 时间子区间 | 评估期前半段 vs 后半段 | 改善是否集中在某一年或单一行情；方向与幅度是否随时间稳定 |
| 成本情景 | 1× / 2× / 3× 教学费率 | 净收益改善是否只是低换手/低成本假设的产物 |
| 资产与状态 | 高/低流动性分组（前 50% / 后 50%） | 主导因子是否只对局部样本（小盘、高换手）成立 |
| 定义与参数 | 主因子窗口 15 / 20 / 30 日 | 结论是否只在单一窄设定（窗口 20）下成立 |

## 4. 提交自查清单（第 10 页四类材料）

| 提交材料 | 交付位置 | 自查 |
| --- | --- | --- |
| 假设卡与因子卡（机制、公式、方向、否定条件；相对 P2 新增工作） | `evidence/project3/hypothesis_and_factor_card.md` | ✓ |
| 代码与数据说明（P1 运行入口、依赖、配置、数据快照或可分享小样本、实际检查输出） | `README.md`（打开平台/Project 3 节）、`pyproject.toml`、`requirements-research-lock.txt`、`configs/project3.yaml`、`scripts/run_project3.py`、`data/sample/`（可分享小样本，真实快照为私有数据并以 SHA-256 记录）、`evidence/project3/`（检查输出） | ✓ |
| 候选与实验清单（全部尝试、筛选规则、时间划分、冻结版本；AI 帮助与人工核验记录） | `evidence/project3/candidate_ledger.csv/.md`、`docs/PROJECT3_AI_ASSIST_RECORD.md` | ✓ |
| 结果与研究报告（A/B/C、相关性与至少一种增量检验、两个维度稳健性、失败分析与局限） | `evidence/project3/project3_report.md`（与 `reports/project3/` 同内容） | ✓ |

## 5. 复现命令

```powershell
py -3.12 -m venv .venv                              # Python ≥3.11；依赖见 pyproject.toml
.venv\Scripts\python.exe -m pip install -r requirements-research-lock.txt
.venv\Scripts\python.exe -m pip install -e ".[dev,research]"

# 有真实快照 data/private/mainboard1000_20260918/data/processed/{market.csv,calendar.csv} 时：
.venv\Scripts\python.exe scripts\run_project3.py --mode real
# 无快照时（样本冒烟，仅验证工程与统计路径，非实证结论）：
.venv\Scripts\python.exe scripts\run_project3.py --mode sample

.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/test_project3.py
.venv\Scripts\python.exe -m streamlit run app.py    # 左侧「因子创新 · P3」
```

## 6. 边界与已知限制

- 真实快照为私有授权数据，公开仓库不含原始行情与密钥；`evidence/project3/summary.json` 记录数据 SHA-256 与行数。
- `factors_long_eval.csv`（约 153MB）超 GitHub 单文件上限，未入库，`--mode real` 重跑再生。
- 回测为连续可分复权单位，未完整模拟整手、结算、分红现金、历史税费与盘口；固定静态股票池与厂商数据修订限制泛化。
- 重叠 10 日标签存在时间依赖，显著性以 Newey-West HAC 与区块重采样为准；9 个候选的 WRC 只覆盖本轮受控预算。
