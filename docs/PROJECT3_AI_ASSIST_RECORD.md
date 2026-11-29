# Project 3 · AI 辅助与人工核验记录

本记录对应课程要求「自主扩展：AI 辅助发现」与「提交材料：附代表性 AI 帮助与人工核验记录」（PPT 第 9、10 页）。本方案由 AI 辅助完成部分工作，所有输出均经人工核验并保留可复跑证据。

## 1. 代表性 AI 帮助

- 候选微观结构表达式与 DSL 等价式审查：9 个受控候选（1 主假设、1 变体、1 方向反例、5 个同域淘汰候选）的公式与实现见 `project3/factors.py` 与 `evidence/project3/candidate_ledger.csv`；候选数量在开发期预算内固定，未向模型喂入评估期或 P5 保留期数据。
- 统计严谨性实现：Newey-West HAC、循环区块重采样、Benjamini-Hochberg FDR、White's Reality Check（`project3/stats.py`），含单元测试 `tests/test_project3.py::test_statistical_rigor_functions`。
- P1 接口接入与界面改造：`python scripts/run_project3.py` 单入口复跑；「因子创新 · P3」页面、因子研发页的 P3 因子卡与「因子诊断」接入共享因子注册表。

## 2. 人工核验记录（可复跑）

| 核验项 | 证据 | 结果 |
| --- | --- | --- |
| 小样本手算公式（4 只样本股，窗口 3） | `evidence/project3/manual_check_audit.json` | 通过，最大绝对误差 2.22e-16 |
| 防未来函数因果检查（前缀不变性 + 全 OHLCV 未来扰动） | `summary.json → audits.causal_check` | 通过 |
| 预处理审计（覆盖率、不足窗口、零方差日期） | `evidence/project3/preprocessing_audit.json` | A 覆盖 97.63%、B 96.46%，零方差 0 天 |
| 时间纪律（P5 保留期一次性评估，不调参） | `summary.json → splits` | `p5_holdout_touched=False`、`p5_holdout_tuned=False` |
| 单元与界面测试 | `python -m pytest -q tests/test_project3.py` | 因子/因果/手算/预处理/统计/端到端/Streamlit 页面 |
| 报告与证据一致性 | `reports/project3/` 与 `evidence/project3/` | 同内容，均由同一次运行生成 |

## 3. 知识污染披露

若使用大模型参与历史因子构思或表达式生成，模型预训练语料可能包含历史 A 股市场风格常识。因此本方案的所有结论均以“开发期筛选、冻结定义后、在未参与筛选的区间（评估期 2023–2024 与 P5 保留期 2025-01-01~2026-09-18）检验”为准；不把模型的先验风格知识当作独立证据。

## 4. 提交前人工复核清单（学生勾选）

- [ ] 核对 `manual_check_audit.json` 中 4 只样本股的手算 `p3_pv_divergence` 数值与代码输出一致。
- [ ] 核对 `preprocessing_audit.json` 中窗口不足天数、零方差天数与缺失率。
- [ ] 确认 `summary.json` 中 `p5_holdout_tuning_performed == false`（开发筛选与验证期均未触碰 P5 保留期）。
- [ ] 确认「因子创新 · P3」页面数字与 `evidence/project3/` 一致（报告副本已同步）。
- [ ] 确认候选台账包含全部 9 个候选编号、公式、参数、试验区间（开发期 2020–2022）、指标与淘汰原因。
