# 让动作策略使用正在生成的推理前缀 · AsyncRL

[总交接](../research_handover/README.md) ｜ [本次配对计数与文件哈希](../research_handover/05_AsyncRL/paired_counts.json)

## 一、先选一条复现路径

机器人需要持续执行动作，长推理的完成时间随场景变化。系统把控制与推理拆成两个独立进程。快速策略 System 1 按控制节奏预测动作块，慢速模型 System 2 对一个观测锚点生成推理文本，并把已经消费过的推理 token 转成连续隐状态。策略在下一次重规划时取当时已经可用的最新快照。空闲时走原生控制，有条件时让适配器把推理前缀注入动作专家。

接手当天推荐先做三件事。第一，用 RoboDojo 的离线包校验数据和部署权重。第二，读同布局比较表，定位前缀实际参与决策的时刻。第三，在有 GPU 和仿真环境的实验副本中运行一次 LIBERO D/E 或一个 RoboDojo 任务组。

```bash
export Z=/mnt/dolphinfs/ssd_pool/docker/user/hadoop-mlm-hlsc/hadoop-mlm/zhaochen
export L="$Z/AsyncRL"
export D="$Z/AsyncRL-RoboDojo"
export H="$Z/research_handover"
export DEBUG_MODE=1 PYTHONDONTWRITEBYTECODE=1
ls "$L"/configs "$D"/config
cat "$H/05_AsyncRL/paired_counts.json"
```

| 想要做的事 | 选择哪条路线 | 使用入口 |
|---|---|---|
| 观察不同推理条件的作用 | LIBERO-Spatial，A/B/C/D 各两个种子 | `$L/run_pilots.py` |
| 只改变前缀发布时间 | 用同一 D 模型做 D/E 配对 | `$L/evaluate.py --paired-publication` |
| 复查双臂任务与真实时序 | RoboDojo，A/D/E、固定原生环境 | `$D/scripts/suite_prefix.py` |
| 重新选择适配器 | 用留出流速度误差核对全部 EMA | `$D/scripts/select_ema.py` |
| 复算已归档结果 | 独立解压后做离线审计 | `$D/reports/AsyncRL-RoboDojo-code.zip` |

## 二、把研究变量和执行时序分开

| 条件 | 动作专家看到的内容 | 实验作用 |
|---|---|---|
| A | 当前图像、状态、任务指令，空推理条件 | 参照动作能力 |
| B | 提示词预填充结束的隐藏表征 | 测量输入理解表征的增益 |
| C | 一轮推理自然结束后的表征 | 比较完整推理条件下的训练 |
| D | 最近可用的推理前缀 | 衡量边推理边控制的效果 |
| E | 加载 D 权重，仅放行自然结束的快照 | 与 D 固定参数、改变发布时间 |

LIBERO 的 A/B/C/D 分别训练。E 从 D 复用权重。RoboDojo 的 A 为原生 π0.5，D 与 E 使用同一个适配器。各平台训练范围和原生控制器分别固定。

**一次动作请求的生命周期。** 环境先发布当前观测、回合身份与控制步。PEAR 读取锚点并开始生成，快照带 episode、round、snapshot、前缀长度、发布时间、结束和截断状态。策略在每块开始时按当时可见的快照筛选条件，记录年龄和命中信息。执行时用当前步减去观测步确定动作偏移，随后发布新观测。回合重置会切换身份，动作和推理各自带回合标记。

**快照内容。** PEAR 固定 BF16、P0、xhigh，temperature 1、top-p 0.95。每消费 16 个推理 token 发布一次最近 32 个 token 的末层 hidden，形状 `[B,32,5120]`。短窗口配合 mask。适配器用 512 维投影与 4 个学习查询压缩信息，条件进入动作专家。自然结束与预算截断分别记录，C/E 选自然结束。提示文本、未来动作标签和最终动作 JSON 分开处理。

**时间基准。** 同机使用 monotonic 时间。跨机使用接收端实际收到数据的时刻判断可用性，远端事件用往返中点估算并保存半个 RTT 的误差范围。控制周期、仿真时间、推理耗时、快照年龄和迟到次数分别统计。核查一条条件时，应满足锚点产生、快照发布、接收端可用、策略读取的时间顺序。

```bash
cd "$L"
sed -n '119,135p' protocol.py
rg -n 'snapshot|reasoner_failed|poll|condition' actor.py | head -30
rg -n 'publish|reasoning_finished|truncated|prefill' system2.py | head -35
rg -n 'paired_publication|policy_steps|lateness|fallback' evaluate.py | head -30
```

## 三、离线复核 RoboDojo，先拿到可信的部署版本

离线包保存脚本、配置、选权记录、原生输出与逐局轨迹证据。使用独立目录解压，Python 3.11 以上加 NumPy 即可。以下命令已在交接环境的 Python 3.12 和 NumPy 1.26.4 上执行通过。先检查所有文件哈希，再从 native 计数重建报告，然后复算 EMA、干预探针和接受日志。

```bash
unset ASYNC_DOJO_PROJECT DOJO_TMP DOJO_RAM
export REVIEW="$(mktemp -d "$H/work_dirs/dojo_review.XXXXXX")"
unzip -q "$D/reports/AsyncRL-RoboDojo-code.zip" -d "$REVIEW"
cd "$REVIEW"
sha256sum --check --quiet SHA256SUMS
/usr/bin/python3.12 scripts/report_metrics.py --recorded
/usr/bin/python3.12 scripts/select_ema.py
/usr/bin/python3.12 scripts/probe_sensitivity.py
/usr/bin/python3.12 scripts/run_history.py --recorded
```

日志中 `PASS native results and independent aggregate replay` 对应逐局回算通过。`Locked EMA 1000` 对应部署锁。交接版 `AsyncRL-RoboDojo-code.zip` 包含 D 6300 局、A 3500 局、E 2100 局。归档中的结果文件与第 4 节的配对统计使用同一快照。交接版 ZIP 的 SHA-256 为 `472130b29fdf6ed659e81053f5cd64c8c63e6d26d83ff422d71185deda5747e7`。如需回溯 D 首次跑满时的统计，在新目录复用上面的流程，将文件名换为 `AsyncRL-RoboDojo-D6300-code.zip`。首轮档案包含 D 6300 局、A 1875 局、E 325 局。

**训练步数与选权。** D 的预算为 30000 次优化器更新，每 1000 步产生一个候选，共 30 次验证。用同一批留出轨迹、固定噪声、流时间和六条时序，统计非空上下文下 14 个实际动作通道、完整 50 步目标的速度均方误差。取最小值，相同时取较晚一步。选中第 1000 步，空条件误差 0.002574013，带条件误差 0.002555646。D 与 E 共同使用这一版本。

```bash
cd "$D"
cat config/selection_rule.json
cat checkpoints/pi05_D/deployment.json
python - <<'PY'
import hashlib, json
from pathlib import Path
root = Path("checkpoints/pi05_D")
d = json.loads((root / "deployment.json").read_text())
p = root / d["ema_file"]
assert hashlib.sha256(p.read_bytes()).hexdigest() == d["sha256"]
print(d["training_steps"], d["step"], p, d["sha256"])
PY
```

## 四、如何汇报双臂结果与配对提升

一共 42 个基础任务、54 个配置。12 组任务各有常规和随机两个版本，每版 25 局，另外 30 个任务各 50 局，每个种子 2100 局。种子 0、1、2 共 6300 局。D 完成 162 组，三路视频对应 18900 个相机记录。下表使用交接时 `reports/robodojo/results.json` 的已审核覆盖范围。

| 方法 | 已审核组数 | 局数 | 模型与条件 |
|---|---:|---:|---|
| D | 162 | 6300 | 冻结原生策略和 PEAR，按前缀发布 |
| A | 90 | 3500 | 原生 π0.5 60k |
| E | 54 | 2100 | D 的同一 EMA，等自然结束 |

**配对方法。** 使用实际任务、种子、布局编号和布局哈希取交集。先按 PEAR 公开训练清单划分任务及布局，再逐行统计同一布局上两种方法各自的成功。成功率差为 `100 × (D 成功数−对照成功数)/配对数`，单位为百分点。公开训练清单是 PEAR 的暴露分层依据，适配器采用独立的示范留出划分。

| 交接快照的任务分层 | 对照 | 同布局局数 | D 成功 | 对照成功 | 差值（百分点） |
|---|---|---:|---:|---:|---:|
| 训练清单覆盖的布局 | A | 299 | 23 | 20 | +1.003 |
| 训练清单覆盖的布局 | E | 99 | 7 | 6 | +1.010 |
| 同任务的其他布局 | A | 1 | 0 | 0 | 0 |
| 同任务的其他布局 | E | 1 | 0 | 0 | 0 |
| 清单外任务 | A | 3196 | 251 | 248 | +0.094 |
| 清单外任务 | E | 1996 | 171 | 150 | +1.052 |

清单外任务的 D 全量记录为 473/6000。配对表只统计同布局交集，所以 D 的分母随对照变化。论文或汇报中建议同时列出整局成功、原生阶段分、首次可用前缀时间、条件命中比例、操作步数及按任务聚类区间。比较 D/E 时还要看 `paired.E.schedule`，因为两条闭环的观测与耗时会随动作变化。

以下命令随时可对更新后的六份 CSV 重新计数，交接时的文件哈希保存在 `paired_counts.json`。

```bash
cd "$D"
python - <<'PY'
from pathlib import Path
import csv
for path in sorted(Path("reports/robodojo").glob("*_D_vs_*.csv")):
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    d = sum(r["D_success"].lower() in ("1", "true") for r in rows)
    ref = sum(r["ref_success"].lower() in ("1", "true") for r in rows)
    if rows:
        print(path.name, len(rows), d, ref, round(100*(d-ref)/len(rows), 3))
PY
```

## 五、复用 LIBERO-Spatial 的训练和评测

### 5.1 环境与数据

动作进程使用 `.venv` 的 OpenPI/JAX 环境，推理进程使用 `.venv-s2` 的 PEAR 环境。`env.sh` 会设置 OpenPI、LIBERO、离线模型和本机编译缓存目录。按当前目录读取配置，建议在可写实验副本中启动新作业，挂接相同的模型与数据目录。

每任务 50 条轨迹，示范编号 0 至 39 用于训练、40 至 49 用于验证，合计 400 条训练轨迹与 100 条验证轨迹。第一阶段缓存 100 个稀疏锚点。源数据在执行动作之后记录观测，因此训练用 `obs[t−1]` 预测 `actions[t:t+10]`。末尾填充随掩码参与批处理。策略环境视图为 256，策略输入为 224，慢推理独立渲染 512。

```bash
cd "$L"
source env.sh
cat configs/pilot.json
ls -lh assets/pear/*.verified.json
ls "$OPENPI_ROOT" "$LIBERO_ROOT"
python - <<'PY'
from pathlib import Path
import json
print("anchors", len(json.loads(Path("work_dirs/anchors/index.json").read_text())))
print("cached", len(list(Path("work_dirs/cache").glob("*/index.json"))))
PY
```

### 5.2 单任务对照和 D/E 配对

先启动一个任务检查 IPC、原生动作和条件传输。`--task 0` 选择一个任务，配置仍按每个任务 50 回合运行。`--acceptance-steps 200` 用于写出运行验收快照。`--paired-publication` 将同一 D 权重用于 D 和 E 两次执行，并记录同一初始条件。每次评测指定全新的输出子目录。

```bash
cd "$L"
source env.sh
export EVAL_ROOT="$Z/research_handover/work_dirs/libero_$(date +%Y%m%d_%H%M%S)"
CUDA_VISIBLE_DEVICES=0 python -u evaluate.py --condition A --native --seed 0 --task 0 \
  --output "$EVAL_ROOT/native_A"
CUDA_VISIBLE_DEVICES=0 python -u evaluate.py --condition D --seed 0 --task 0 \
  --checkpoint "$L/work_dirs/runs/D_seed0/checkpoint-000200.pkl" \
  --paired-publication --output "$EVAL_ROOT/D_E"
```

判断顺序为先看 `ipc` 中系统进程是否就绪，再看 `control.jsonl` 的控制步、快照年龄、回退与迟到，随后看 `runtime_acceptance.json`，按 `progress.json` 跟踪逐回合成功。完整评测以 `result.json` 中 `evaluation_complete` 为准。控制器以 0.05 秒为调度周期，预测 10 步，执行至多 5 步后重新规划。环境先稳定 10 步，每回合上限 220 个控制步。

### 5.3 八路运行与继续训练

A0、B0、C0、D0、A1、B1、C1、D1 分别绑定卡 0 到 7。每条实验单卡 microbatch 8、累积 32 次、有效批量 256。训练动作专家、状态投影及条件适配器，视觉语言编码与 PEAR 冻结。学习率峰值 5e-5，预热 10000 步，EMA 衰减 0.999。总预算 30000 次优化器更新。200 步边界用于检查训练到执行再到续训的整条路径。

新实验的顺序为生成锚点、生成缓存、到达验收边界、评测、接续训练。`pilot` 已串联后三步。八路共享输入资产，各自保留训练状态。原始运行路径已有指标时，新实验在单独副本中使用全新 `work_dirs/runs` 和 `work_dirs/evaluation`。

```bash
cd "$L"
source env.sh
python prepare_anchors.py
python run_pilots.py --phase cache
python run_pilots.py --phase pilot
python summarize.py
```

按单阶段运行时根据目标选择命令。`all` 从构建缓存开始串联整条流程。缓存保留 prefill、16、64、256 token 及实际自然结束的快照，按实测生成耗时筛可用条件。每条运行的状态参考同名目录里的 `training_result.json`、`checkpoint.pkl` 与 `metrics.jsonl`。

| 需要完成的操作 | 命令 | 产物 |
|---|---|---|
| 从头走训练预算 | `python run_pilots.py --phase train` | `work_dirs/runs/D_seed0/checkpoint.pkl` 等八路文件 |
| 从当前权重评测 | `python run_pilots.py --phase evaluate` | `work_dirs/evaluation/<条件>_seed<编号>/` |
| 从断点继续 | `python run_pilots.py --phase resume` | `work_dirs/logs/resume_gpu*.log` |
| 汇总控制、训练和配对 | `python summarize.py` | `work_dirs/summary.json` |

### 5.4 分机部署和数值回归

远端部署将模型推理和前端仿真分离。启动前核对槽位表和访问令牌文件权限，令牌仅由服务端与接收端进程读取。部署同一 checkpoint 到 RTX 时先固定观测、初始噪声与权重哈希，比较首块动作。历史 RTX 配方使用 `--xla_gpu_enable_triton_gemm=false` 并隔离编译缓存。回归记录见 `work_dirs/rtx_backend_fix_validation.json` 和 `work_dirs/remote_transport_check.json`。

```bash
# 推理节点
cd "$L"
source env.sh
python -u remote_reasoner.py server --directory work_dirs/h100_remote_reasoners_fixed \
  --slots work_dirs/remote_slots.json --token-file work_dirs/reasoner.token
```

```bash
# RTX 策略与仿真节点，进入部署副本的 AsyncRL 目录
source env.rtx.sh
python -u run_rtx.py
```

## 六、把 RoboDojo 从离线复核切换到在线执行

### 6.1 先确认动作空间和进程职责

X5 双臂每侧有六个关节和一个夹爪，共 14 维。策略读取头部图、左右腕图、关节状态和指令。内部用关节差分、夹爪绝对量和分位数归一化，还原到控制器时交付双臂目标。每块做 10 次流积分，最多执行 50 步。通道结束时退出本轮队列。常规任务最多十个并行通道，随机版最多五个。三个相机按 640 × 480、25 fps 录制。仿真时间用 25 Hz，推理吞吐用单调时钟。

D 训练 3,160,576 个适配器参数。四个查询聚合时使用有效 token 的掩码，再融合对数年龄。1024 维增量加入流时间条件，通过 AdaRMS 影响每步速度场。空快照对应零增量。一个新锚点开始推理时，前一轮最后的快照持续生效，直到新轮次首次发布。分析跨轮次样本时同时保留观察步和发布时刻。

| 运行职责 | 文件 | 一条请求需要核对的字段 |
|---|---|---|
| 领取任务、准备环境、调度槽位 | `scripts/suite_prefix.py` | 方法、任务组、卡号、端口、种子 |
| 发布观察和调用策略 | `scripts/deploy.py` | 回合、通道、步号、动作块边界 |
| 发布已消费的推理前缀 | `scripts/serve_pear.py` | 轮次、快照、token 总数、自然结束时间 |
| 取条件并产生动作 | `scripts/serve_pi05.py` | 可见快照、年龄、掩码、动作队列 |
| 逐组复查 | `scripts/recheck.py`、`scripts/episode_trace.py` | 原生布局、分数、视频、实际条件与终止事件 |

### 6.2 建立独立运行目录

保留第 3 节的解压副本作为离线记录。仿真在独立目录运行。新目录复用同一级工作区的 RoboDojo、XPolicyLab、机器人资产、IsaacLab、cuRobo、OpenPI 虚拟环境、PEAR、π0.5 参数、分词器与扩展包。`config/benchmark.json`、`config/models.json`、`config/host_deps.txt` 给出版本、文件哈希和主控依赖。准备时先核对 Vulkan 设备编号与物理 GPU。原实验使用八张 RTX 6000D。

下方第一个代码块准备评测副本，第二个代码块用于评测和重新训练两条路线各自的环境初始化。使用明确的 `ASYNC_DOJO_PROJECT` 保持长期输出与临时目录对应。切换终端后重新导出这四个变量。

```bash
export PROJECT_ROOT="$Z"
export ASYNC_DOJO_PROJECT="$(mktemp -d "$H/work_dirs/dojo_eval.XXXXXX")"
cp -a "$REVIEW"/{scripts,config,data,checkpoints} "$ASYNC_DOJO_PROJECT/"
cd "$ASYNC_DOJO_PROJECT"
cat config/host_deps.txt
nvidia-smi -L
vulkaninfo --summary
df -h /tmp /dev/shm "$ASYNC_DOJO_PROJECT"
```

```bash
export DOJO_TMP="$(mktemp -d /tmp/asyncrl_eval.XXXXXX)"
export DOJO_RAM="$(mktemp -d /dev/shm/asyncrl_eval.XXXXXX)"
printf '%s\n' "$PROJECT_ROOT" "$ASYNC_DOJO_PROJECT" "$DOJO_TMP" "$DOJO_RAM"
cd "$ASYNC_DOJO_PROJECT"
bash scripts/bootstrap_runtime.sh
cd "$DOJO_TMP"
python exposure.py
python suite_prefix.py --mode D --gpus 0,1,2,3,2,7,1,7,0 --pear 4,5,6 --slot-start 10 --plan
```

`--plan` 输出任务布局与配额。这里五张卡放策略和仿真，最多每卡两份，另外三张卡各跑一份 PEAR，每份服务三个策略实例。端口取 25100 加槽位号。先预留 10 至 18 及 25 号槽位。`project` 链接到本次实验的长期目录，`py` 对应准备后的 Python 3.11 运行时。

### 6.3 单组、全量和同布局对照

先在单卡上完成种子 0 的叠碗组，再复核部署锁。在三次运行中均传入相同 `--keys` 可以快速构建一个任务组的对照。每一行等待前一条命令结束。逐组检查工作目录下的状态、三路录像、动作长度与任务成功。单组执行使用以下命令。

```bash
cd "$DOJO_TMP"
python suite_prefix.py --mode A --gpus 2 --slot-start 25 --keys s0_stack_bowls
python select_ema.py
for method in D E; do
  python -u suite_prefix.py --mode "$method" --gpus 2 --pear 4 --slot-start 10 --keys s0_stack_bowls
  python recheck.py --mode "$method"
done
python recheck.py --mode A
```

完整对照按 A、D、E 顺序逐个执行。D 默认 162 组，E 默认种子 0 的 54 组。`--require-complete` 用于 D 全套审核。每个方法都重新导出逐局条件和操作记录，最后从配对行重建报告。

```bash
cd "$DOJO_TMP"
python -u suite_prefix.py --mode A --gpus 2 --slot-start 25
python recheck.py --mode A
PYTHONPATH="$PWD/demosdeps" python episode_trace.py --mode A --refresh
python -u suite_prefix.py --mode D --gpus 0,1,2,3,2,7,1,7,0 --pear 4,5,6 --slot-start 10
python recheck.py --mode D --require-complete
PYTHONPATH="$PWD/demosdeps" python episode_trace.py --mode D --refresh
python -u suite_prefix.py --mode E --gpus 0,1,2,3,2,7,1,7,0 --pear 4,5,6 --slot-start 10
python recheck.py --mode E
PYTHONPATH="$PWD/demosdeps" python episode_trace.py --mode E --refresh
python report_metrics.py --require-D
```

## 七、重建推理缓存和训练 D 适配器

### 7.1 从示范到完整动作目标

新开训练目录，复用脚本、配置和示范选择表。接着执行 6.2 的第二个代码块中从创建临时目录到 `cd "$DOJO_TMP"` 的部分。训练用 35 个任务的 390 条公开示范，355 条训练、35 条留出。先按轨迹隔离，再按观测时刻切出完整的 50 步动作窗口。抽样上限为每任务 12 条。核对数据时检查视频帧、状态、关节顺序和夹爪方向。

```bash
export PROJECT_ROOT="$Z"
export ASYNC_DOJO_PROJECT="$(mktemp -d "$H/work_dirs/dojo_train.XXXXXX")"
cp -a "$D"/{config,scripts} "$ASYNC_DOJO_PROJECT/"
mkdir -p "$ASYNC_DOJO_PROJECT/data"
cp "$D/data/selection.json" "$ASYNC_DOJO_PROJECT/data/"
```

```bash
cd "$DOJO_TMP"
test "$(realpath project)" = "$(realpath "$ASYNC_DOJO_PROJECT")" || exit 1
python fetch_data.py
PYTHONPATH="$PWD/demosdeps" python dojo_data.py --per-task 12
PYTHONPATH="$PWD/demosdeps" python audit_data.py --per-task 12
( source env_pear.sh && export CUDA_VISIBLE_DEVICES=4 DEBUG_MODE=1 && python pear_batch.py )
( source train_env.sh && export CUDA_VISIBLE_DEVICES=0 DEBUG_MODE=1 && ./py dojo_pi.py )
( source train_env.sh && export CUDA_VISIBLE_DEVICES=0 DEBUG_MODE=1 && ./py check_clean_actor.py )
```

### 7.2 三路缓存队列

卡 4、5、6 通过锁领取不同批次。先生成尽早可用的前缀，再延长推理。运行时检查每张卡的日志和锚点完成度。首轮档案包含 728 个锚点、2742 个快照和 6991 个完整窗口，配对时复用六条实测时序。每次只从策略读取时刻之前发布的快照中选择，保留空条件。

```bash
cd "$DOJO_TMP"
mkdir -p project/logs
for card in 4 5 6; do
  ( source env_pear.sh && export CUDA_VISIBLE_DEVICES="$card" && python -u cache_queue.py --per-task 12 ) \
    >"project/logs/cache_$card.log" 2>&1 &
done
python prefix_status.py
```

在同一终端重复查询进度。每个锚点达到规定的最大前缀或自然结束后，写入排空标志，等工作进程保存恢复状态。随后核对所有哈希和进程通信。重新开启队列时移走该实验自己的 `DRAIN` 标志。

```bash
touch project/cache/DRAIN
wait
python prefix_status.py --save
python pairing.py --per-task 12
python verify_cache.py --full-hash
DEBUG_MODE=1 python verify_ipc.py
```

### 7.3 四卡训练、恢复和选权

动作主体固定 3,353,433,872 个参数，PEAR 在缓存阶段提供表征。训练阶段用卡 0、1、4、5，每卡每次 8 个样本，累积 8 次，全局批量 256。沿用 `train_env.sh` 的本机通信配置。先做恢复一致性检查，再开始正式训练。完成后按第 3 节规则选择权重，做动作和条件敏感性检查。

```bash
cd "$DOJO_TMP"
( source train_env.sh && export DEBUG_MODE=1 && ./py train_adapter.py --check-resume )
( source train_env.sh && ./py -u train_adapter.py ) >project/logs/train_D.log 2>&1
python select_ema.py
( source train_env.sh && export CUDA_VISIBLE_DEVICES=0 && ./py -u validate_adapter.py )
( source train_env.sh && export CUDA_VISIBLE_DEVICES=1 && ./py -u probe_adapter.py )
```

训练中断后，从同一实验自己的 `resume.pkl` 接续。训练日志用追加方式保留。部署使用 `deployment.json` 中指定的 NPZ 和 SHA-256。

```bash
cd "$DOJO_TMP"
( source train_env.sh && ./py -u train_adapter.py --resume ) >>project/logs/train_D.log 2>&1
```

## 八、遇到中断时如何保留可复核的结果

| 现场 | 操作顺序 | 复核入口 |
|---|---|---|
| 交班时还有任务在执行 | 在本次方法目录创建 `PAUSE`，让当前任务组执行完。恢复时移走标志并复用原命令 | `status.json`、各组 `verified.json` |
| 共享内存紧张 | 所有推理服务打印 `READY reasoner` 后，将同内容权重切换成已校验的只读源文件链接 | `python prepare_local.py --share-weights` |
| 准备下一批队列 | 内存充足时重新暂存，核对大小、时间与哈希 | `python prepare_local.py --cache-weights` |
| PhysX 进程中断 | 原任务组沿用同一模型、布局、批量和种子，给调度命令追加 `--resume-physx --attempts 10` | `committed_batches.py`、`restart_proof.json` |
| 某一组计数异常 | 查看原生清单、实际布局、三路录像、完整动作批次及最早异常时刻。只接续已提交的完整批次 | `scripts/restore_committed.py`、`scripts/recheck.py` |
| D/E 结果发生变化 | 先核对 EMA 和布局哈希，再对齐首个可用快照、重规划与观察时间 | `reports/robodojo/results.json` 中的 `paired.E.schedule` |

用下列只读命令定位一次历史任务。`runtime` 关联实际执行，`trial` 对应各次尝试。结合第 4 节的 CSV 找到具体布局后，先看最早出现差异的动作块，再比较当时的条件与三路摄像头中的接触状态。

```bash
cd "$D"
for method in pi05_A_60k asyncrl_D_30k asyncrl_E_30k; do
  head -c 500 "results/$method/status.json"
  ls -lah "results/$method/s0_stack_bowls/"
  ls -d "logs/$method/s0_stack_bowls"/trial* | head
done
ls -lh reports/robodojo/{results.json,*_D_vs_*.csv}
```

## 九、下一轮实验需要带走的文件

交接一组 D/E 对照时，把基础权重版本、适配器文件与哈希、示范选择表、六条时序、选权规则、布局哈希、两条运行命令和对应录像放进同一份实验记录。训练结果以完整预算和留出误差描述，部署结果以实际参与决策的快照和同布局成功率描述。这样每个统计数字都能回到具体任务、种子、布局和动作块。

```bash
cd "$D"
ls -lh config/{models,benchmark,timing_traces,selection_rule}.json data/selection.json
ls -lh checkpoints/pi05_D/{complete.json,validation.jsonl,deployment.json,ema_001000.npz}
ls -lh reports/AsyncRL-RoboDojo-code.zip
```
