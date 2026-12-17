# AsyncRL

冻结 PEAR，训练独立 π0.5 动作专家与 hidden 适配器，执行 LIBERO-Spatial 的 A/B/C/D × seeds 0/1 八路实验。八路均已完成正常配置的 200 次优化器更新和至少 200 个实际策略控制步；两个 E 配对条件也已达到控制步门槛。冻结的验收记录见 `work_dirs/runtime_acceptance_audit.json`，实时汇总运行 `python summarize.py`。完整训练、完整评测与机制有效性均不等同于这次运行验收。

用户已明确要求所有预实验使用正常配方。先前的 `low`、batch 1、总预算 200 步和低分辨率运行不作为正常实验结果；相关缓存和训练产物隔离在 `work_dirs/invalidated_low_batch1`。旧接口检查仍可用于定位实现问题，不能作为正常评测成绩。

## 正常参考配置

完整清单见 `configs/pilot.json` 和 `work_dirs/normal_reference_audit.json`。参考代码固定为 OpenPI `215abfb217dbac7d5f1273282331b9b1866c0479` 与 PEAR `b8dbee647068c3e5bfec389e7236d0b29174e6ef`。

| 项目 | 配置 |
| --- | --- |
| System 2 | 固定 revision 的 PEAR，冻结 BF16，默认 xhigh |
| 推理采样 | temperature 1、top-p 0.95、top-k -1；取消 512 token 调试截断 |
| 响应预算 | 官方 LIBERO 配方的 256000 token 上限；自然结束与截断分别记录 |
| System 1 | 已有 π0.5 LIBERO checkpoint；训练动作专家、proprio 投影和 hidden 适配器 |
| 训练 batch | 每卡 microbatch 8，数据并行 1，累积 32；每实验有效 batch 256 |
| 总训练预算 | 30000 次优化器更新；200 是运行验收门槛 |
| 优化 | 官方 pi05_libero warmup 10000、peak LR 5e-5、AdamW 参数及 EMA 0.999 |
| 图像 | S1 环境视图 256、策略输入 224；S2 独立渲染 512 |
| 评测 | Spatial 10 任务，每任务 50 回合；回合上限 220 控制步，先稳定 10 步 |
| 动作 | chunk 10，执行最多 5 步后重规划；原生 7 维 OSC 动作 |

新架构自身的差异单独记录：视觉/语言编码器冻结，动作专家独立训练；使用示范动作标签；各条件均只获得当前锚点，无额外历史；采用非阻塞服务和按实测时延执行的 20 Hz 控制调度。此调度是异步实验设计，不能冒充官方阻塞式策略调用的完全相同计时协议。原始 π0.5 与 PEAR 均可能已经接触 LIBERO，不能据此声称系统未见任务。

## 环境

### RTX 推理回归与修复（2026-12-03）

首次 RTX 部署虽然能执行动作，普通条件却全部零成功；同期历史 H100 A0 在中止前为 381/385 成功。对相同观察、EMA checkpoint 和随机种子的诊断证明：输入、加载后参数、初始噪声以及模型源码一致，动作却最大相差约 1.9703。关闭 `--xla_gpu_enable_triton_gemm` 后，A/B/D 的最大动作差值分别约 0.00498 / 0.00420 / 0.00465，真实 RTX 闭环重新出现成功。当前修复通过禁用发生问题的编译路径实现，没有改变 BF16、batch、动作块或推理强度；未进一步归因到某个具体 Triton 内核。

`env.rtx.sh` 固定该开关并使用独立编译缓存。修复前全部 RTX 回合保留在远端 `work_dirs/evaluation_rtx_triton_invalid`，不计作模型机制证据；当前 `work_dirs/evaluation` 是重新开始的完整配置评测，不能与历史回合合并。A0 的 launcher 为 `work_dirs/rtx_repaired_A0.log`，其余七路为 `work_dirs/rtx_repaired_remaining.log`；新的 PEAR 服务目录为本机 `work_dirs/h100_remote_reasoners_fixed`。

同时修复了远程服务和本地快照读取的 FileNotFoundError 竞态：快照替换期间按“暂不可用”处理，下一次轮询恢复，故障注入检查已通过。D/E 每对从相同的稳定后模拟状态恢复并重新生成观察，仍严格断言状态和图像哈希；之前失败的任务 5 / trial 32 重置检查通过，完整 500 对验证仍在进行。

证据：`work_dirs/rtx_backend_fix_validation.json`、`work_dirs/compare_h100_hashes.json`、`work_dirs/compare_rtx_hashes.json`、`work_dirs/compare_no_triton.json`、`work_dirs/remote_transport_check.json`。网页区分历史 H100、修复前异常 RTX、修复后重新评测；ZIP 内视频来自修复后的真实控制观察，标明条件与回合，不能替代统计评测。


### RTX 远程部署（当前运行）

`33.229.204.241:8080` 已接入，实例实际为 8 张 RTX 5090 D v2（每张 24455 MiB），远端目录为 `/cfs/mlp/training/docker/user/hadoop-aipnlp/zhaochen42/AsyncRL`。RTX 0–7 分别运行 A0/B0/C0/D0/A1/B1/C1/D1，策略与仿真位于同一物理 GPU。H100 1/2/3/5/6/7 分别提供六个冻结 BF16 PEAR 服务，H100 0/4 续训 A0/A1。其余六路训练仍停在 200 步，等待推理服务释放 GPU，尚未启动自动续训调度。

评测使用八个固定的第 200 步 EMA 导出，不随后台续训变化。训练仍为 microbatch 8 × 单卡 × 累积 32，有效 batch 256，总预算 30000 次优化器更新；评测仍为 10 任务 × 50 回合，D/E 各 50 回合。没有降低推理强度、分辨率或评测步数。

本机启动冻结推理服务（已经运行，勿重复启动）：

```bash
source env.sh
python -u remote_reasoner.py server --directory work_dirs/h100_remote_reasoners_fixed --slots work_dirs/remote_slots.json --token-file work_dirs/reasoner.token
```

通过用户提供的 `/execute` 接口，在远端项目目录启动评测（已经运行；已有输出目录时 launcher 会拒绝覆盖）：

```bash
source env.rtx.sh
python -u run_rtx.py
```

本机读取远端实时状态和因果审计：

```bash
source env.sh
python work_dirs/rtx_execute.py work_dirs/rtx_status.py --output work_dirs/rtx_status_latest.json
```

远端 `work_dirs/rtx_all_launcher.log` 每 60 秒记录八路状态；`work_dirs/evaluation_gpu*.log` 与各条件目录保存真实控制、推理和结果。`work_dirs/rtx_runtime_audit.json` 是最近一次读取的审计快照，不会自行更新。本机 `python summarize.py` 仍读取历史 H100 评测目录，不能当作 RTX 实时结果。远端依赖清单已回传至 `work_dirs/requirements_rtx.lock.txt`，文件传输 SHA256 验证记录为 `work_dirs/rtx_download_complete.json`。

RTX 容器原先缺少 NVIDIA EGL 用户态库，使用与现有驱动相同的 580.105.08 官方包提取所需库，未安装或替换宿主机驱动。来源与校验值见 `work_dirs/nvidia_driver_download.json`，组件说明见 [NVIDIA 官方文档](https://download.nvidia.com/XFree86/Linux-x86_64/580.105.08/README/installedcomponents.html)。EGL 枚举与 CUDA 编号相反，launcher 根据驱动查询结果显式映射；渲染进程与 actor 分别设置 EGL/CUDA 可见设备，已通过实际 GPU 进程表核对。每卡当前占用约 19 GiB，属于观测值而非容量承诺。

跨机器快照以 RTX 接收时的 monotonic 时间作为可用时刻；远端事件通过请求往返中点映射并保留半 RTT 不确定性，不直接相减两台机器的时钟。前缀使用的因果判断采用接收端时间，推理完成前动作计数采用保守的时钟误差边界。接口传输、恢复后下一次编译优化器更新、环境重建一致性检查分别见 `work_dirs/remote_transport_check.json`、`work_dirs/resume_update_check.json`、`work_dirs/pair_reset_fresh.json`。

此前 H100 长评测在任务 4 的 D/E 初始图像一致性断言失败后终止，原结果留存 `work_dirs/evaluation`，原 launcher 没有完成自动续训。当前每回合重新构造环境并在构造前设种子，保留严格哈希断言。恢复训练还修复了 Flax 优化器状态包装丢失问题，实际 A0/A1 已越过第 200 步。远端首次设备分配探针和 EGL 编号冲突失败记录分别隔离在 `work_dirs/evaluation_allocation_probe`、`work_dirs/evaluation_egl_guard_failure`，不计入当前评测。

### H100 本地环境

```bash
source env.sh
```

该入口激活 `.venv`，设置 OpenPI/LIBERO 路径和 `DEBUG_MODE=1`，清除代理。System 1 使用本机 Python 3.11、Torch/JAX 环境；System 2 使用 `.venv-s2` 的 Python 3.12、Torch 2.8.0、Transformers 5.10.4、FLA 0.4.2、causal-conv1d 1.7.0。精确包清单保存在 `work_dirs/requirements_*.lock.txt`。

`configs/models.json` 固定六个候选 System 2 revision，并区分已下载与未运行模型。`work_dirs/checkpoint_manifest.json` 另保存现有 π0.5 基础 checkpoint 全部 16 个文件的 SHA256，以及 PEAR 分片验证记录，避免仅凭本机目录名称识别权重。

CUDA 编译临时文件经 `work_dirs/compiler_tmp` 链接到本机临时盘，编译并发限制为 4，避免 BeeGFS/FUSE 元数据锁竞争；这些设置不改变 batch、模型精度或优化器更新。正式训练进程在该本机目录启动，项目输入输出仍解析到 AsyncRL。没有修改外部仓库源码。

## 运行

```bash
source env.sh
python prepare_anchors.py
python run_pilots.py --phase cache
python run_pilots.py --phase pilot
```

`pilot` 按正常训练配方运行到第 200 个 checkpoint 边界，在同卡执行完整配置的闭环评测和 D/E 对照，然后从 checkpoint 自动续训到 30000 步。阶段边界不等于训练完成。评测在达到 200 个实际策略控制步时写 `runtime_acceptance.json`，继续执行预定回合；保持动作不计入该门槛。

D 的两个 worker 在同卡、同一 checkpoint 上交替运行 D/E 配对初始状态；每个条件分别保持 50 回合/任务。每次 reset 使用由任务和 trial 确定的相同种子，并逐对断言初始模拟器状态、主视角和腕部图像哈希一致。仅使用相同初始状态文件并不能消除 reset 随机化；这一问题的旧评测已隔离在 `work_dirs/evaluation_unpaired_reset`，不计入当前结果。两者的有效控制步、成功次数与时延分别统计。推理服务故障时控制继续走空条件，但该运行不会通过“正常运行”验收。

首轮 System 2 固定读取第 0 步观察，避免 reset 后的 worker 调度抖动改变观察锚点；控制不会等待该推理完成。后续轮次仍在推理结束后读取最新观察。未固定首轮锚点的旧评测隔离在 `work_dirs/evaluation_seeded_unfixed_schedule`。当前已验收配对各自只有一轮推理，且图像哈希、观察步数与采样种子一致；若后续出现多轮推理，汇总会要求单独核对观察调度，不自动将它计入已验证的配对范围。

也可分别启动正常完整预算训练、完整评测或恢复训练：

```bash
python run_pilots.py --phase train
python run_pilots.py --phase evaluate
python run_pilots.py --phase resume
python summarize.py
```

八卡映射为 GPU 0–7：A0、B0、C0、D0、A1、B1、C1、D1。launcher 每 60 秒输出状态，失败时终止自己启动的进程组。未使用 HOPE。

## 数据与因果性

原始 Spatial 数据固定 revision，500 条轨迹已下载。每任务 demo 0–39 训练、40–49 验证，所有条件均从相同 400 条训练轨迹采样；第一阶段使用 100 个稀疏 hidden 锚点。原始数据保存的是执行 action[j] 之后的 obs[j]，因此样本使用 obs[t-1] 预测 actions[t:t+10]。末尾 padding 带有 mask。S2 的高分辨率锚点仅由当时模拟状态渲染，不输入未来图像、动作或物体答案。

缓存保存原始 BF16 hidden 的无损 float32 展开，适配器在线训练。保存 prefill、16/64/256 token 和自然结束；不存在的前缀不会伪造。可用性由实测生成耗时与当前观察年龄共同决定。预算截断不会当作自然结束，C/E 无完整条件时走空条件路径。缓存和部署均先预热，启动编译耗时单独记录。

NPZ 读写通过文件锁和原子替换避免共享文件系统上的半读；快照按 episode/round/snapshot 隔离。动作块按当前控制步与观测步之差对齐，已提交的动作不被静默覆盖。本地部署使用单机 monotonic clock，远端部署使用上述接收端可用时刻及带误差界的事件映射。迟到、无条件、保持动作和推理期间的环境推进均记录，不以低吞吐运行冒充硬实时达标。

## 已验证与尚未验证

正常配置已验证：冻结 BF16 模型加载；默认 xhigh 的自然结束；逐 token 与重放 hidden 的一致性；未来 token 不影响已有前缀；八路各 200 次有效 batch 256 的完整更新、EMA 与 checkpoint 保存。第一条快速路径探针的重放相对误差约 1.57%，未来不变性误差为 0。100 个缓存均自然完成，8 个因果探针通过。每个训练 seed 的 A/B/C/D 使用相同顺序的 51200 个样本；B/D 的适配器 200 次更新均有非零梯度。详见 `work_dirs/training_200_audit.json`。

正常缓存中，首个 16-token 前缀耗时 P50/P95 为 0.923/0.976 秒，完整推理为 151.475/331.210 秒，计时均在独立单卡 reasoner 预热后。100 个完整推理均未在对应示范结束前可用，所以 C 的有效完整条件数为 0，训练退化为空条件；C 的运行通过不能作为完整推理机制对照通过。该问题保留在 `conditioning_gate_passed=false`，没有改低推理强度或提前泄露最终 hidden。

在线控制在 System 2 推理期间持续推进，D 实际消费了未结束推理的前缀；历史 H100 评测未达到 20 Hz 墙钟期限，当前 RTX 审计也仍有期限超时。`control.jsonl` 记录每一步实际时刻与迟到量，审计单列 `realtime_20hz_met`。当前结果只支持非阻塞控制管线可运行，不能声称完成了 M3 的真实实时验证。完整 10 任务 RTX 评测仍在执行；H100 上 A0/A1 已恢复正常训练预算，其余六路等待资源。

通用 Qwen、P1、RoboTwin、RoboDojo、跨模型适配器迁移尚未执行。没有完成或宣称任何推理收益、泛化收益或完整 benchmark 成绩。
