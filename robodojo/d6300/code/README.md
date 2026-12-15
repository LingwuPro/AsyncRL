# AsyncRL 在 RoboDojo 上的异步前缀实验

网页包完整解压后直接打开 `index.html`。代码与实验包用于离线复核、重跑评测和恢复训练。`STATUS.md` 记录失败、修复和完成进度。所有对外统计按 PEAR 的公开训练暴露分开。报告只包含审核通过的原生分组。

## 1. 先看证据

| 要核对的内容 | 文件 |
| --- | --- |
| 官方范围、任务变体、评测种子和容量 | `config/source_protocol.json` 与 `config/benchmark.json` |
| PEAR 训练记录与 8,070 个候选布局的索引 | `config/exposure/{pickup_align_all.json,protocol.json,public_layout_sha256.json}` |
| 三个分层的整局成功率、阶段分、延迟和配对差值 | `reports/robodojo/results.json` 的 `strata` |
| 同布局逐局对比 | `reports/robodojo/*_D_vs_*.csv` |
| 导出包中各组的原生输出、审核收据与轨迹 | `recorded/<方法目录>/<组名>/{native,verified}.json` 和 `recorded/<方法目录>/evidence` |
| 本机完整视频、控制、动作和发布日志 | `results/<方法目录>/<组名>/runtime` 与 `logs/<方法目录>/<组名>/trial*` |
| 训练记录和部署权重散列 | `checkpoints/pi05_D/{metrics.jsonl,validation.jsonl,complete.json,deployment.json}` |
| 选权规则和实际配对 | `config/selection_rule.json`、`config/evaluation_plan.json`、`config/pairs.json` |
| 离线干预检查 | `logs/validation_probes.json` 与 `logs/deployment_action_check.json` |

A、D、E 的方法目录依次是 `pi05_A_60k`、`asyncrl_D_30k`、`asyncrl_E_30k`。30k 表示适配器的优化预算，使用的具体 EMA 见部署锁。原始输出自带评测器的任务小计，可能跨越两种 PEAR 暴露类别。审计只把它用作文件完整性检查。所有比较从逐局 `details` 重新分层。

### 在代码与实验包中离线复算

在新的解压目录运行。只需 Python 3.11 及以上与 NumPy，记录环境为控制端 Python 3.12.11、NumPy 1.26.4。这一步无需下载完整模型。

```bash
sha256sum --check --quiet SHA256SUMS
python scripts/report_metrics.py --recorded
python scripts/select_ema.py
python scripts/probe_sensitivity.py
python scripts/run_history.py --recorded
```

第一项核验归档内容。第二项重读每个原生 JSON、逐局遥测、配置与散列，独立生成 `reports/recount` 并与原汇总逐项对照。第三项复算全部候选 EMA 的选权规则并检查最终步和部署权重。第四项从逐行干预数据核对五个条件的误差，按示范任务重采样，输出 95% 描述性区间和每次剔除一个任务的变化范围。每个任务仅一条留出轨迹，重采样固定原异任务替换关系。第五项检查 `reports/robodojo/run_history.json` 中的日志散列是否与每组审核收据相符。记录保留显卡分配、关键执行脚本散列及未计分的尝试。错误签名仅表示日志中发现的异常，无法据此判断根因。网页包另有无需 NumPy 的 `python verify_report.py`。原始 27B、π0.5 大权重、上游仿真资产、训练数据、全部 MP4、生成中的混合注意力状态与 optimizer 恢复文件留在服务器。

## 2. 评测问题与实现

- A 使用 Myungkyu 提供的 RoboDojo π0.5 JAX 60k 检查点。头部、双腕图像、14 维当前状态和指令始终由动作专家读取。X5 输出为每臂 6 个关节和 1 个夹爪目标，模型内部使用原本的关节差分、夹爪绝对量和分位归一化，10 次流积分，每次生成并执行最多 50 步。终止通道即刻移出队列。
- D 增加独立的冻结 BF16 PEAR 进程。每轮读取一个观察锚点。P0 使用 xhigh，生成采样温度 1.0、top-p 0.95。每完整消费 16 个推理 token 发布一次最后一层最近 32 个 token 的 hidden、掩码和时间，同一轮自然结束时额外发布，下一轮读取最新可用观察。上限 256,000 token。截断与自然结束分开。动作 JSON 不进入控制、历史或训练标签。
- 输入适配器的原始张量为 `[batch,32,5120]`。层归一化与 512 维投影后用四个学习查询聚合，再加上可学习的对数年龄映射。1,024 维输出加到 π0.5 的时间条件，经 AdaRMS 影响动作专家的每次速度计算。π0.5 主体和 PEAR 都冻结，3,160,576 个适配器参数用示范的 50 步流匹配损失更新。无快照时条件增量严格为零。
- `scripts/deploy.py` 每个仿真步发布最新合法观察，在每个动作块边界调用 System 1。`scripts/serve_pear.py` 和 `scripts/serve_pi05.py` 分别执行两个系统。进程间用同机共享内存、原子元数据、回合版本、轮次和快照号隔离。条件只读已完成的 token，旧轮次在新轮次第一次发布前仍可带年龄使用。回合重置会清空活动状态和执行队列。
- E 仅允许自然结束的推理条件进入动作专家。使用相同 D 权重、推理代码、触发规则、种子与仿真配置。各自闭环会改变后续观测和真实运行时延，需同时查看 `paired.E.schedule`。B 和 C 没有分别训练。用 D 的适配器接 prefill 是离线诊断，不能替代 B。
- 当前使用单个锚点，没有额外长历史。PEAR 提示中的夹爪开合值由可观测的上一条目标近似，物体接触时存在偏差。过去的 PEAR 建议没有记入真实历史。
- 仿真采用 RoboDojo 和 XPolicyLab 的原始终止规则、步数上限与成功判定。每组常规任务最多 10 个通道，随机版上限 5，三个 640 × 480 视角以 25 fps 录制。25 Hz 是仿真时间。系统按计算吞吐推进，首步时延、排队、观察年龄使用同机单调时钟记录。禁止将结果解读为墙钟 25 Hz 的实机表现。

## 3. 训练暴露和统计

任务与布局的公开依据见 [PEAR 训练配方](https://github.com/mit-han-lab/pear/blob/b8dbee647068c3e5bfec389e7236d0b29174e6ef/examples/models/qwen3_8_27b_pear/train/README.md) 和 [第三阶段布局表](https://github.com/mit-han-lab/pear/blob/b8dbee647068c3e5bfec389e7236d0b29174e6ef/pear/envs/robodojo/configs/pickup_align_all.json)。检查 `config_name`、任务、`layout_set` 和实际 `layout_id`。配置中的 `random_seed` 与布局集分别保存。328 个训练清单条目涵盖 general_pickup 与 align_blocks，不能据此还原训练中的每张渲染图或每个梯度更新。

| 统计键 | 含义 | 初始计划 |
| --- | --- | ---: |
| `task_outside_recipe` | 第三阶段清单外任务 | 6,000 |
| `listed_layout` | 同一任务且布局编号列在清单中 | 298 |
| `listed_task_other_layout` | 同一任务的其他布局编号 | 2 |

替换不稳定布局会改变后两项实际分母。以正式结果和 `coverage.added/removed` 为准。无法据此声称通用预训练或整个系统此前未见。适配器公开示范覆盖单独标记为同一任务、同族随机版和无对应示范。只有一个适配器训练种子，三个评测布局种子不能用于声称多训练种子上的稳定性。

每个布局一票。成功取官方完整任务标志，阶段分为原始 0–1 得分乘 100。仅在相同分层、机器人、任务变体、评测种子、布局 ID 和布局文件 SHA-256 上配对。按任务族引导抽样 10,000 次描述配对成功率百分点差和阶段分差的 95% 区间，少于五个任务族时不报告区间。主结果保留官方计分的所有回合。敏感性分析将任何方法触发 PhysX 或 PhysicsSchema 错误的整个任务族从各方法共同排除，含随机化版。

### 干预前的起点核对

评测途中补充以下描述性诊断，均不改变部署检查点、调度与原生计分。

1. `strata.<分层>.paired.<对照>.by_public_demo_match` 先在同一 PEAR 分层内按适配器示范类别划分，再在每一类内计算同布局配对差异。某一分层中没有对应样本的组合保持缺失。
2. `paired.<对照>.opening` 只取双方首步均无条件、首个噪声键有记录且相同、环境编号和模型批内索引都匹配的回合。物理模拟器剔除异常通道时，环境编号与模型内索引可能不同。对三路 H.264 解码首帧分别计算 RGB SHA-256，再按头部、左腕、右腕顺序对三段二进制散列拼接求 SHA-256。每路首帧按 32 × 32 像素求均值并四舍五入，得到 20 × 15 个 RGB 色块。每对回合对三路色块逐通道求平均绝对差，数值范围 0 至 255。录像有损压缩，差异不能直接分解成渲染、物理或编码的贡献。
3. 策略日志只保存每批第一条输入对应的首步 14 维原生目标。只对该子集，分别计算 12 个关节和 2 个夹爪目标的均方根差，按布局报告分布。此时尚未引入推理条件，不能把已有波动计作前缀的贡献。固定图像、状态、指令和噪声的空条件等价性另看 `logs/deployment_action_check.json`。

代码包的逐局 `frame0_cells` 为上述色块按相机、高、宽、RGB 排列的无符号字节，采用 Base64 保存。网页包只带首帧散列、逐对差异和首步目标。其 `verify_report.py` 独立核对配对资格、首步误差、中位数与各示范类的配对指标。

## 4. 从固定权重运行仿真

下面的命令面向有同一批工作区资产的 Linux 服务器。原始工作区使用 8 张 NVIDIA RTX 6000D，每张报告 85,651 MiB，主机容器内存上限 390,840,975,360 字节。容量是本机实测配置。确认 Vulkan 可见 8 张卡，`/dev/shm`、本地临时目录和长期存储有足够余量。不要让两个实验共用同一临时目录或端口。先检查 `config/host_deps.txt` 的控制端环境，GPU Python 3.11 环境与 PEAR 依赖另行分开。

复用现有服务器目录时，保留以下同级输入。新机器需要重建这些依赖，不能只靠 ZIP 启动 Isaac Sim。

- `RoboDojo` 及其 `XPolicyLab` 子模块、`Assets`、IsaacLab、cuRobo、`XPolicyLab/policy/Pi_05/openpi/.venv`。代码和资产 revision 见 `config/benchmark.json`。原生动作端使用 JAX 0.5.3、Flax 0.10.2、Optax 0.2.4。
- `AsyncRL/assets/pear` 与 `AsyncRL/.venv-s2`，后者提供 Transformers 5.10.4 和混合注意力依赖。`work_dirs/robodojo_pi05/pi05_jax_60k` 与 `work_dirs/robodojo_pi05/openpi_cache/big_vision/paligemma_tokenizer.model`。文件散列见 `config/models.json`。
- `work_dirs/robodojo_ttg_h100_20261019/isaac_extensions_92.tar.gz` 的所需扩展和 `robodojo_cache/ov/texturecache`。使用主机 Vulkan ICD、`vulkaninfo`、`nvidia-smi` 和系统 FFmpeg。相同资产的读取不修改上游仓库。
- [PEAR](https://huggingface.co/mit-han-lab/Qwen3.8-27B-PEAR/tree/65176e435e5fa80a059ebfafaf8215e6ad00a83e)、[π0.5](https://huggingface.co/Myungkyu/pi0_5_jax_robodojo_vanilla_b128_60k/tree/6ed774815dc7effaea8deb73db06302a22d16620)、[示范数据](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/7289160159f99f9a65d3dc56921b053e14676326/data/RoboDojo_lerobot_v30_video) 都有固定 revision。首次准备需要联网下载依赖和 PEAR 的控制器与提示，已有固定版仓库可先运行 `python scripts/fetch_pear_protocol.py --source "$PEAR_REPO"`。相同目标文件通过散列验证后跳过下载。

### 准备一个干净副本

从解压后的实验包目录启动。临时目录和物理 GPU 映射会按本机生成。当前服务器原始实验已在 `/tmp/asyncrl_dojo` 和 `/dev/shm/asyncrl_dojo` 准备完成，原目录可直接进入临时工作目录运行后续命令，避免覆盖使用中的进程和已验收产物。

```bash
export PROJECT_ROOT="$(dirname "$PWD")"
export ASYNC_DOJO_PROJECT="$PWD"
export DOJO_TMP=/tmp/asyncrl_dojo_copy
export DOJO_RAM=/dev/shm/asyncrl_dojo_copy
bash scripts/bootstrap_runtime.sh
cd "$DOJO_TMP"
python exposure.py
python suite_prefix.py --mode D --gpus 0,1,2,3,2,7,1,7,0 --pear 4,5,6 --slot-start 10 --plan
```

`--plan` 只打印布局与配额。使用导出的权重运行评测无需重做训练缓存。若需要代理读取仿真资产，单独在仿真入口通过 `ROBODOJO_ASSET_PROXY` 传递。策略和训练进程都不需要外网。当前用的单机方案中，三张卡承载 PEAR，每个 PEAR 进程服务三个策略实例，另外五张卡同时放 π0.5 和仿真。每张策略卡最多两个实例。端口为 25100 加槽位号，仅监听本机。

### 运行和复核

先完成同一协议的 A 基线。调度时可以限定 `--keys`，省略时 A 覆盖全套。下面的命令分开运行，等待上一个同槽位实验结束。

```bash
python suite_prefix.py --mode A --gpus 2 --slot-start 25 --keys s0_stack_bowls
python select_ema.py
python -u suite_prefix.py --mode D --gpus 0,1,2,3,2,7,1,7,0 --pear 4,5,6 --slot-start 10
python recheck.py --mode D --require-complete
PYTHONPATH="$PWD/demosdeps" python episode_trace.py --mode D --refresh
python -u suite_prefix.py --mode E --gpus 0,1,2,3,2,7,1,7,0 --pear 4,5,6 --slot-start 10
python recheck.py --mode E
PYTHONPATH="$PWD/demosdeps" python episode_trace.py --mode E --refresh
python recheck.py --mode A
PYTHONPATH="$PWD/demosdeps" python episode_trace.py --mode A --refresh
python report_metrics.py --require-D
```

脚本默认 D 运行所有 162 组，E 默认布局种子 0 的 54 组并按预先指定的优先级运行。`--keys` 接受空格分隔的完整组名。服务就绪且每个 `reasoner_*.log` 已出现 `READY reasoner` 后，在另一终端进入相同工作目录运行 `python prepare_local.py --share-weights` 可将临时 RAM 权重替换为已核验的只读同内容源文件链接，释放内存。只有在源文件与临时文件的大小、时间戳、已验证散列均吻合时才替换。运行状态写到 `results/<方法目录>/status.json`。创建同目录 `PAUSE` 标志后，调度器在正在执行的完整任务组结束时退出，移除该标志后用原命令继续。失败保留原始日志，已验收分组按权重散列和原生结果散列跳过。未通过审核的组不补零。

不同推理队列之间，可在上一轮只剩少数进程且主机有足够余量时运行 `python prepare_local.py --cache-weights`，将同一份 PEAR 权重临时复制回共享内存以加快下一批加载。每个分片写入独立临时文件，验证字节数、时间戳与 SHA-256 后再原子替换本地链接。看到 `defer weight staging` 表示当前内存紧张，此时该分片仍通过原始只读链接访问。新队列的推理服务全部就绪后可再用 `--share-weights` 释放临时副本。

E 的三个任务优先级在首次 D 评测前已确定。在 D 的种子 0 里，`pour_by_language` 的 50 局运行约两小时。可在启动 E 时指定 `--early-long-liquid`，只让它在第三梯队内优先领取空槽位。该选项不改任何组的步数、通道、观察、生成和重规划规则。实际跨进程竞争和每局的起止时刻仍会不同，配对的首个候选快照与轮次请核对 `paired.E.schedule`。

### 主机内存与纹理

高并行随机场景会增加 `/dev/shm` 下的渲染缓存。原始评测在首次 D 队列期间用 `python cache_storage.py --hours 4 --gb 25` 和 `python cache_storage.py --hours 4 --gb 10.5` 分两批转存临时文件。脚本只针对当前工作目录的临时副本，检查修改和访问时间、进程使用记录、单一硬链接与属主。每次保留文件原字节及时间戳，核实 SHA-256 后把原缓存入口原子替换为指向项目私有副本的链接。清单位于服务器的 `cache/texture_copy_*/links.jsonl`。保留这些目录直至仿真退出。新一轮实验仅在共享内存面临压力时考虑使用此选项。冷读取的时间可能变化，实际服务等候时间见逐局遥测。

### 仿真进程恢复

首次 D 全量运行使用默认两次尝试。RoboDojo 的 `scripts/eval_policy.sh` 在发生 CUDA 700 后允许新进程续跑。针对多次出错的组，可在新一轮 `suite_prefix.py` 命令中指定 `--resume-physx --attempts 10`。保持相同实验名、模型、相机、批量、控制周期、种子与原生成功条件。既有 `verified.json` 会按散列核对并跳过，已被隔离的目录不会自动放回。

`committed_batches.py` 检查原生评测器保留的清单与逐局结果是否完全一致，核对动作日志的完整批次数、实际布局以及故障发生位置。要求最后一批提交在首个致命信号之前。下一进程由原生评测器读取清单，策略端按原批次偏移恢复噪声种子。收尾时逐项检查原有结果没有被改写，并复核录像。未结束的批次不续接，无法验证的尝试整组隔离。`restart_proof.json` 保留在服务器的原始尝试目录。导出包的 `retained_before_abort` 只指向通过检查的完整批次，原始中断日志保持原样。

部分 Isaac Sim 进程报告 CUDA 700 后仍以状态码 0 退出。没有完整结果时必须拒绝整组计分。后续启用断点选项的调度允许在这种情况下保留报错前官方已经提交的完整批次。只有 PhysX 插件明确报错、批次记录先于首次致命错误、任务配置和随机种子对得上、动作日志批次偏移正确、原生成绩及布局保存完整时才可用。进程退出码本身不能作为恢复证据。服务器的 `python verify_restart.py` 使用三份已隔离尝试的临时副本回归测试，原始文件不动。便携包仅附该测试输出 `logs/check_resume_physx_v2.log`，不含这些故障尝试的原始录像。

### 首轮队列中断后的恢复

首轮 D 队列在允许恢复前就已启动。对所有重试耗尽仍未完成的组，`restore_committed.py` 只检查该组的第一次运行。仅接受 CUDA 700 之前已经完整写入的原生批次，要求没有不稳定或放弃布局。不能改用第二次尝试，不能按成功率挑选批次，也不能将两次故障的局拼成一组。只要其中一项检查失败，就重新运行整组。原始隔离目录保留。

```bash
python restore_committed.py --mode D --keys s0_make_toast_random s0_store_laptop_and_headphones
python restore_committed.py --mode D --install --keys s0_make_toast_random s0_store_laptop_and_headphones
```

第一行只核对。第二行要求该方法的队列已退出、原生目录尚不存在，按原字节复制结果、清单与三路 MP4，仍不计分。下一次使用 `suite_prefix.py` 的同一方法及 `--resume-physx` 读取原生断点。整组通过原生配额、前缀逐项一致性、录像散列及动作审计后才纳入报告。若已完成该组，不执行恢复命令。

## 5. 重新生成前缀缓存与训练

在新的同级实验副本中保留 `scripts`、`config`、`data/selection.json`，采用新的临时工作目录。不要将新训练写入已锁定的部署目录。首次重建先执行第 4 节的环境准备。以下均在相应临时目录运行。示范以任务和分片局部性选择，每任务在单一分片组合最多 12 条，实际共 390 条，其中训练 355、留出 35。逐轨迹隔离，按观测时刻对齐后取完整 50 步示范动作。适配器不读取评测画面、布局、分数或评测标签。训练配对复用 `config/timing_traces.json` 中实测的六条纯时序轨迹。

```bash
python fetch_data.py
PYTHONPATH="$PWD/demosdeps" python dojo_data.py --per-task 12
PYTHONPATH="$PWD/demosdeps" python audit_data.py --per-task 12
( source env_pear.sh && export CUDA_VISIBLE_DEVICES=4 DEBUG_MODE=1 && python pear_batch.py )
( source train_env.sh && export CUDA_VISIBLE_DEVICES=0 DEBUG_MODE=1 && ./py dojo_pi.py )
( source train_env.sh && export CUDA_VISIBLE_DEVICES=0 DEBUG_MODE=1 && ./py check_clean_actor.py )
```

用相同的 BF16 配方起独立缓存队列。新目录中不应有上一次留下的 `cache/DRAIN`。每个队列用文件锁领取不同批次，先覆盖早期可用前缀，再继续生成长推理。使用实测时间重建时，可用长度和运行速度有关，缓存散列可能不同。

```bash
mkdir -p project/logs
for card in 4 5 6
do
  ( source env_pear.sh && export CUDA_VISIBLE_DEVICES="$card" && python -u cache_queue.py --per-task 12 ) >"project/logs/cache_$card.log" 2>&1 &
done
python prefix_status.py
```

按需重复 `python prefix_status.py`。等全部 728 个锚点达到所需最大前缀或已经自然结束后，用以下命令保存未结束状态并核验。暂停状态不当作推理完成。首轮实际保留 70 组可恢复状态，占 183,965,115,742 字节，另有原始前缀缓存。训练只用匹配部署时间、满足因果条件的前缀及空条件。

```bash
touch project/cache/DRAIN
wait
python prefix_status.py --save
python pairing.py --per-task 12
python verify_cache.py --full-hash
DEBUG_MODE=1 python verify_ipc.py
( source train_env.sh && export DEBUG_MODE=1 && ./py train_adapter.py --check-resume )
( source train_env.sh && ./py -u train_adapter.py ) >project/logs/train_D.log 2>&1
python select_ema.py
( source train_env.sh && export CUDA_VISIBLE_DEVICES=0 && ./py -u validate_adapter.py )
( source train_env.sh && export CUDA_VISIBLE_DEVICES=1 && ./py -u probe_adapter.py )
```

训练计算采用单机四卡 0、1、4、5，每卡微批 8，各累积 8 次，等效全局批量 256。训练使用 `NCCL_NET=Socket` 和回环接口，避免本机跨 PCIe 域的 RDMA 初始化故障。恢复时只使用本次训练本地生成、可信的 `resume.pkl`，在同一目录执行 `( source train_env.sh && ./py -u train_adapter.py --resume )`。部署只需要 NPZ 与哈希记录。检查点候选为 1k 到 30k 的全部 30 次 EMA 验证，使用同一批留出示范、同一噪声及流时间，最小化真实 14 个通道上的条件速度均方误差。离线条件探针另用固定的噪声序列。

## 6. 构建离线报告

在已核验的原始仿真实验工作目录运行。每次选择新视频都用一个新输出目录。外发包不带服务地址、用户令牌或机器人训练数据。

```bash
PYTHONPATH="$PWD/demosdeps" python site_pack.py --media --site work_dirs/final_site --zip project/reports/RoboDojo-web.zip
python work_dirs/final_site/verify_report.py --require-D
python package_experiment.py project/reports/RoboDojo-code.zip
```

原始三视角 MP4 按 SHA-256 逐个复制，另提供 WebM 作为浏览器解码备用。两种格式都保留完整回合时间轴。`check_dashboard.py` 可选用 Playwright 与 Chromium 在禁网条件下检查页面、帧解码、方法和相机切换。录屏示例按成败和可配对性选择，不能推断成功概率。
