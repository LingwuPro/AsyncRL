# PEAR × π0.5 · RoboDojo

[启动脚本](../../scripts/pear_pi05_robodojo.sh) · [原说明](README.original.md) · [原交接文档](README_HANDOVER.md) · [原配置](config/dojo.json) · [历史结果](../../log/pear_pi05/robodojo/results.json) · [新结果](results/)

| 组 | 当前记录 | 运行方式 |
|---|---|---|
| D | 496/6300，已完成 | 在线发布前缀 |
| A | 268/3500，部分完成 | 原生 60k π0.5，无 PEAR |
| B | TODO，新扩展 | 独立训练，仅读 prefill |
| C | TODO，新扩展 | 独立训练，仅读自然结束的推理 |
| E | 156/2100，原计划完成 | seed 0，复用 D 的选定 EMA，仅读自然结束的推理 |

原 D 训练了 30000 次更新，部署选中第 1000 步 EMA。保留原生 X5 双臂 14 维关节、每次 50 步、10 通道、25 Hz、相机、PEAR xhigh、布局、批次恢复与配对逻辑。A 与 D 的有效对比按同布局交集统计。

## 原环境评测

以下从 code 目录启动。PROJECT_ROOT 默认指向 code 的父目录。继续使用原工程的 RoboDojo、XPolicyLab、OpenPI、AsyncRL/.venv-s2、AsyncRL/assets/pear、work_dirs/robodojo_pi05 和 Isaac 扩展。主控环境见 [host_deps.txt](config/host_deps.txt)。原 8 卡 RTX 6000D 的 GPU/Vulkan 映射要求仍保留。每个工程副本独占 DOJO_TMP 和 DOJO_RAM。bootstrap 会安装原依赖并将源码和本地模型暂存到这两个目录，更新源码后需要重新暂存。

```bash
job=scripts/pear_pi05_robodojo.sh
bash "$job" bootstrap
bash "$job" --groups DA --keys s0_stack_bowls
bash "$job" --group D
bash "$job" --group A
bash "$job" --group E
```

默认优先 DA，组间串行。D、E 沿用原交接卡位，A 默认 GPU 2。可传 `--gpus`、`--pear`、`--slot-start`、`--keys`。布局种子在任务键的 s0/s1/s2 中，训练种子固定为 0。D/E 优先读取新训练目录 checkpoints/pi05_D，未创建时只读原工程 AsyncRL-RoboDojo/checkpoints/pi05_D，亦可指定 PEAR_DOJO_D。该目录应含 complete.json、deployment.json、validation.jsonl 及其引用的两份 EMA。各组新日志在 logs，结果在 results，不与历史回合混算。

## 训练和补跑

复用原机已生成的示范和推理缓存时，设置 PEAR_DEMO_ROOT 指向原 AsyncRL-RoboDojo。pair 只读该目录中的数据、索引和校验记录。新配对清单、检查点、部署记录写入本工程。

```bash
job=scripts/pear_pi05_robodojo.sh
export PEAR_DEMO_ROOT="$(realpath ../AsyncRL-RoboDojo)"
bash "$job" pair --group B
bash "$job" train --group B
bash "$job" select --group B
bash "$job" --group B
```

D、C 替换上述组名分别执行。四卡默认 0、1、4、5，每卡 8 个样本，累积 8 次，全局 256。训练中断后 `train --group B --resume` 继续。D 的清单仍为 config/pairs.json。B/C 各自使用 pairs_B.json、pairs_C.json 和 checkpoints/pi05_B、checkpoints/pi05_C。原 A、D、E 历史结果中不存在 B/C 成绩。

B/C 使用原缓存里的 prefill 或 natural 事件。仅在动作之前的实测时间点已覆盖该事件时才允许读取，不外推更长的解码时间，截断不算完成。训练或留出划分缺少可用事件时保持 TODO，需补充真实缓存和时序。原 D 的快照筛选规则不变。

要重建示范和缓存，先取消 PEAR_DEMO_ROOT。fetch 只获取公开训练示范。prepare 生成原配对器要求的样本及逐轨迹记录。cache 运行原队列，支持按 GPU 分进程。需要提前保存进度时在另一终端执行 drain，续跑前移走本工程 cache/DRAIN 文件。

```bash
unset PEAR_DEMO_ROOT
bash scripts/pear_pi05_robodojo.sh fetch
bash scripts/pear_pi05_robodojo.sh prepare
CUDA_VISIBLE_DEVICES=4 bash scripts/pear_pi05_robodojo.sh cache
```

每组评测后可用 `bash scripts/pear_pi05_robodojo.sh evidence --group D` 汇集逐局记录，替换为其他已运行的组名后再执行 `bash scripts/pear_pi05_robodojo.sh report`，结果在 reports/robodojo/。
