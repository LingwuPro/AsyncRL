# PEAR × π0.5 历史记录

以下分数均为历史工程快照。分子为成功回合数，分母为快照中已有结果的回合数。Fast-RUA 和 SPAR 的新评测从 [脚本总表](../scripts/README.md) 跟踪。

## LIBERO-Spatial

[原工程代码](../pear_pi05/libero/) · [修复后评测](pear_pi05/libero/repaired.json) · [完整看板数据](pear_pi05/libero/dashboard/data.json) · [历史看板](pear_pi05/libero/dashboard/index.html) · [运行日志](pear_pi05/libero/logs/) · [训练记录](pear_pi05/libero/runs/)

按原工程看板 `repaired.runs` 中 2026-12-03 20:59:35 UTC 的最后一次成功采集统计。五组均完成 10 个任务 × 50 局 × 2 个种子的评测。使用第 200 步 EMA，不能据此判定 30000 步训练完成。A 是训练过的无条件动作专家。

| 组 | seed 0 | seed 1 | 总计 | 成功率 |
|---|---:|---:|---:|---:|
| D 实时前缀 | 493/500 | 489/500 | 982/1000 | 98.2% |
| A 无条件基线 | 493/500 | 493/500 | 986/1000 | 98.6% |
| B Prefill | 491/500 | 494/500 | 985/1000 | 98.5% |
| C 完整推理 | 495/500 | 489/500 | 984/1000 | 98.4% |
| E D 权重仅完整推理 | 494/500 | 488/500 | 982/1000 | 98.2% |

D 比 A 低 0.4 个百分点。D/E 的 1000 对初态相同，970 对都成功，D 独赢 12 对，E 独赢 12 对，6 对均失败。两者总成功率持平。

看板后续刷新失败时保留了最后一次成功采集的数据。状态栏的项目总进度更新早于这些回合。保留 [原始 ZIP](pear_pi05/libero/AsyncRL-results-final.zip) 和 [ZIP 中的 results.json](pear_pi05/libero/results.json) 供追溯，它们记录的是当天 06:51 UTC 的中途进度。修复前 RTX 和历史 H100 回合没有并入上表。

## RoboDojo

[原工程代码](../pear_pi05/robodojo/) · [部署记录](pear_pi05/robodojo/train/deployment.json)

[原始结果](pear_pi05/robodojo/results.json) · [分层统计](pear_pi05/robodojo/summary.json) · [逐局归档](pear_pi05/robodojo/episodes.zip) · [训练日志](pear_pi05/robodojo/train_D.log) · [交接说明](pear_pi05/robodojo/handover.md)

| 组 | 成功 / 已评测 | 状态 |
|---|---:|---|
| D | 496/6300 | 已完成 |
| A | 268/3500 | 部分完成 |
| B | — | TODO |
| C | — | TODO |
| E | 156/2100 | 按原 seed 0 计划完成 |

PEAR 训练清单外的任务按相同布局取交集。D 与 A 有 3196 对，分别成功 251 和 248 次，差 +0.094 个百分点，按任务聚类的 95% 区间为 [−0.407, +0.667]，包含零。D 与 E 有 1996 对，分别成功 171 和 150 次，差 +1.052 个百分点，区间为 [+0.350, +1.741]。对应 [D/A 明细](pear_pi05/robodojo/task_outside_recipe_D_vs_A.csv) 和 [D/E 明细](pear_pi05/robodojo/task_outside_recipe_D_vs_E.csv)。

工作区的部分大文件通过链接指回原工程。工程压缩包保留上述结果、原始 ZIP、日志与 CSV，跳过指回原工程的链接。
