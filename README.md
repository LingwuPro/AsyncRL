# AsyncRL

AsyncRL 研究一个问题：慢速推理还在生成时，独立的动作策略能否利用已经生成的推理前缀？这里收录两套仿真实验，分别保留原始评测范围和方法定义。

**查看交互报告**　[下载完整仓库 ZIP](https://github.com/LingwuPro/AsyncRL/archive/refs/heads/main.zip)，解压后双击根目录的 [`index.html`](index.html)。浏览器可直接读取本地数据、图片和视频，无需启动服务。GitHub 文件页仅显示 HTML 源码。

| 实验 | 评测范围 | 入口 |
| --- | --- | --- |
| **RoboDojo · D6300** | 异步前缀 D 完成 6,300 回合，覆盖 42 个任务变体。基线 A 和结束发布 E 分别完成 1,875、325 回合。 | [交互报告](robodojo/d6300/report/) · [代码与复核步骤](robodojo/d6300/code/README.md) · [运行记录](robodojo/d6300/code/STATUS.md) |
| **LIBERO-Spatial · v2** | 2026-12-03 历史快照。第 200 步检查点，H100 已完成 3,101 / 5,000 回合，涵盖 A–E 五种条件和两个种子。 | [观测台与使用说明](libero-spatial/v2/) · [同一回合的关键帧](libero-spatial/v2/media/) |

## RoboDojo

[汇总 JSON](robodojo/d6300/code/reports/robodojo/results.json) 将回合按 PEAR 第三阶段公开训练清单分成三层。下表列出实际完成的回合数。A、D、E 的评测覆盖不同，方法间的差异请查阅[同布局配对表](robodojo/d6300/code/reports/robodojo/)。

| 评测范围 | A · 原始 π0.5 | D · 持续前缀 | E · 仅结束发布 |
| --- | ---: | ---: | ---: |
| 清单外任务 | 1,575 | 6,000 | 225 |
| 清单内任务、已列布局 | 299 | 299 | 99 |
| 清单内任务、其他布局 | 1 | 1 | 1 |
| **合计** | **1,875** | **6,300** | **325** |

- [网页数据](robodojo/d6300/report/raw/)含逐局 CSV 和[回放索引](robodojo/d6300/report/raw/video_manifest.json)。21 段回放各有头部、左腕和右腕三个视角。
- [实验包](robodojo/d6300/code/)含脚本、配置、[逐组评测记录](robodojo/d6300/code/recorded/)和[适配器权重](robodojo/d6300/code/checkpoints/pi05_D/)。D 训练了 30,000 步，[部署记录](robodojo/d6300/code/checkpoints/pi05_D/deployment.json)选用第 1,000 步的 EMA。
- 基础模型、上游仿真资产、完整训练集和全量录像均未包含在导出包中。离线复核无需下载这些文件。

## LIBERO-Spatial

[历史观测台](libero-spatial/v2/index.html)默认展示 H100 中止前的部分结果，可按来源和种子筛选、查看训练曲线并导出 CSV。RTX 首次部署出现推理异常，仅供排查。两张关键帧来自同一成功回合。

归档版停用了实时接口，移除了 RTX 服务地址和服务器目录。页面的进度和设备状态均为采集时的记录。两个基准的任务、检查点和评测协议不同，分别统计。

## 离线复核

在仓库根目录运行以下命令。建议使用 Python 3.12 和 NumPy 1.26.4。其他 NumPy 版本可能使浮点均值的末位发生变化，触发汇总文件的严格相等检查。

```bash
python3 robodojo/d6300/report/verify_report.py --require-D
(cd libero-spatial/v2 && shasum -a 256 -c --quiet SHA256SUMS)
cd robodojo/d6300/code
shasum -a 256 -c --quiet SHA256SUMS
python3 scripts/report_metrics.py --recorded --require-D
python3 scripts/select_ema.py
python3 scripts/probe_sensitivity.py
python3 scripts/run_history.py --recorded
```

复算结果写入 `robodojo/d6300/code/reports/recount/`，保留原汇总。Linux 环境也可将 `shasum -a 256` 换成 `sha256sum`。
