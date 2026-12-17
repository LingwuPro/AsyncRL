# AsyncRL · PEAR、Fast-RUA 和 SPAR-9B

**[按 VLM、VLA 和 bench 选启动脚本](scripts/README.md)**　|　[PEAR 历史成绩](log/README.md)　|　[权重和仿真路径](paths.json)　|　[示范数据](tools/README.md)

共 4 套模型搭配，30 个独立启动脚本。先做 D 实时前缀和 A 基线。

## PEAR 原实验

[PEAR 工程入口](pear_pi05/README.md) · [原生 LIBERO-Spatial](pear_pi05/libero/README.md) · [原生 RoboDojo](pear_pi05/robodojo/README.md) · [历史结果与配对统计](log/README.md)

PEAR 保留原来的 JAX、OpenPI、PEAR 推理和仿真入口。LIBERO-Spatial 第 200 步 EMA 已完成五组评测，D 为 982/1000，A 为 986/1000。RoboDojo 的 D 为 496/6300，A 为 268/3500，E 为 156/2100，B/C 为新增 TODO。原始目录不写入新结果。

```bash
bash scripts/pear_pi05_libero.sh --groups DA --seed 0 --task 0
bash scripts/pear_pi05_robodojo.sh bootstrap
bash scripts/pear_pi05_robodojo.sh --group D --keys s0_stack_bowls
```

## Fast-RUA 和 SPAR-9B

以下 28 个评测目录各有五组，140 个条件全部 TODO。下文的 paths.json、训练参数和目录规范适用于这三个新增组合。

| Backbone 目录 | 推理模型 S2 | 动作模型 S1 | bench 数 |
|---|---|---|---:|
| [fast_rua_pi05](fast_rua_pi05/) | Fast-RUA-27B-RL | π0.5 | 8 |
| [spar9b_pi05](spar9b_pi05/) | SPAR-9B Think | π0.5 | 10 |
| [spar9b_fast](spar9b_fast/) | SPAR-9B Think | SPAR-9B Fast，关闭思考 | 10 |

每个 backbone 用自己的 `backbone.json`。下面每个 bench 都有 `config.json`、`prepare.py`、`train.py`、`eval.py`、`README.md` 和 `results/`。启动脚本集中在 `scripts/`。模型、异步推理、训练和仿真接口在 [asyncrl](asyncrl/)，外部实现与版本记录在 [third_party](third_party/sources.json)。

## 先跑一个组合

从 code 根目录运行。下面以 Fast-RUA × π0.5 × LIBERO-Pro 为例。修改 [paths.json](paths.json) 后，环境变量仅用于临时覆盖。已有仿真资产、Python 环境和适配器时可直接选组评测。

```bash
export S1_DEVICE=cuda:0 S2_DEVICE=cuda:1
job=scripts/fast_rua_pi05_libero_pro.sh

# 已有适配器时，目录内放 D0.pt、D1.pt，以此类推
ADAPTER_DIR=/models/adapters/rua_pro bash "$job" --groups DA --seed 0

# 只跑 A 可省去推理模型和适配器
bash "$job" --group A --seed 0
```

只有基础权重时，按下列顺序训练适配器。训练数据只用原版训练示范。A 直接使用原生动作模型，E 复用同一训练种子的 D 权重。

```bash
job=scripts/fast_rua_pi05_libero_pro.sh
bash "$job" prepare /datasets/libero_train
bash "$job" train both --group D
bash "$job" --groups DA
bash "$job" train both --group B
bash "$job" train both --group C
bash "$job" --groups BCE
```

RMBench 分任务指定权重和示范。下例只跑 battery_try，省略评测的 `--task` 会依次运行该 bench 配置中的任务。

```bash
job=scripts/fast_rua_pi05_rmbench.sh
export S1='/models/rmbench/{task}'
bash "$job" prepare /datasets/battery_try/demo_clean --task battery_try
bash "$job" train both --task battery_try --group D --seed 0
bash "$job" --task battery_try --groups DA --seed 0
```

## 权重与环境

- [Fast-RUA-27B-RL](https://huggingface.co/Haodong082399/Fast-RUA-27B-RL)、[SPAR Think](https://huggingface.co/manyuan97/SPAR-9B-RL-LIBERO-Think) 和 [SPAR Fast](https://huggingface.co/manyuan97/SPAR-9B-RL-LIBERO-Fast) 使用本地 Hugging Face 目录，含处理器、聊天模板和 tokenizer。S2 用前两者之一。SPAR Fast 作 S1 时关闭思考，输出动作 JSON。SPAR 默认权重为 LIBERO 版，跨环境成绩单列为迁移实验。
- π0.5 的 S1 指向含 `model.safetensors` 或 Orbax `params/` 及 `assets/<asset_id>/norm_stats.json` 的目录。首次加载 Orbax 时用本地 OpenPI 转换器写入 `work_dirs/converted/`，原权重只读。多份归一化文件用 ASSET_ID 指定。LIBERO 默认指向本机原实验权重。OPENPI_DATA_HOME 对应含 `big_vision/paligemma_tokenizer.model` 的目录。
- 其余 π0.5 权重须与该机器人的相机顺序、动作维度、控制模式和归一化匹配。RMBench 默认每任务一个双臂权重，尚未确认专用公开检查点。RoboDojo 对应 [X5 60k](https://huggingface.co/Myungkyu/pi0_5_jax_robodojo_vanilla_b128_60k) 的 59999 步，ASSET_ID 为 arx_x5_sim。RoboTwin 可参考 [π0.5 RoboTwin2](https://huggingface.co/motus-robotics/pi0.5_robotwin2)。这些路径均可在 paths.json 改写。
- 脚本用 Python 3.10+ 启动，分进程调用 SIM_PYTHON、S1_PYTHON、S2_PYTHON。路径相对 code 解析，命令行传入的示范、输出和权重文件相对当前目录解析。仿真环境可用 BENCH_ROOT、SIM_EXTRA_PATH 覆盖。默认使用本机已有的 LIBERO、RMBench、RoboTwin、RoboDojo 和 conda 目录，任何模型权重都不随包分发。
- 新机器可按需用下面的命令安装。π0.5 单独使用 OpenPI 锁定的 Transformers 4.53.2 和上游补丁。VLM 使用支持 Qwen 多模态模型的独立 Transformers 环境。LIBERO-Plus 需要系统提供 ImageMagick 的 MagickWand。

```bash
bash tools/setup.sh vlm
bash tools/setup.sh pi05
bash tools/setup.sh libero
```

第三方目录包含筛选后的源码、配置和许可，未打包大型仿真资产或训练集。已有完整 LIBERO 仓库可直接设置 BENCH_ROOT。缺少资源时分别执行下列命令，取固定版本的仿真仓库和任务资产，不取模型权重。工具写到 `work_dirs/simulators/`，优先于 paths.json，显式 BENCH_ROOT 仍可覆盖。Pro、Plus 可通过 `--local` 传入已下载的数据目录。

```bash
.envs/libero/bin/python tools/libero_assets.py libero
.envs/libero/bin/python tools/libero_assets.py libero_pro
.envs/libero/bin/python tools/libero_assets.py libero_plus
```

## 组别和记录

| 组 | S1 可读的 S2 状态 | 适配器 |
|---|---|---|
| D | 已发布的实时前缀，推理结束后可读完整状态 | D |
| A | 不启动 S2 | 无 |
| B | 仅 prefill | B |
| C | 仅自然结束的推理 | C |
| E | 仅自然结束的推理 | D |

采用原 RoboDojo 的冻结主体方案，统一训练适配器，区别于旧 LIBERO 的专家联合微调。四个查询聚合最近 32 个已消费 token 的末层状态，并加入观察年龄。π0.5 在时间投影处注入，SPAR Fast 在提示末四个 token 上注入。S2 使用当前锚点，不启用 Fast-RUA 的整套工具调用。D 在 Fast-RUA 上每 16 token 发布，SPAR 每 4 token 发布，默认预算分别为 4096、512。预算截断不算自然结束。未收到状态时 S1 走原始策略。trace 的延时为本机实测墙钟时间，未对模拟时钟做实时限速。

`train cache` 和 `train fit` 可拆开运行。默认每种子 30000 次更新，每次累积 256 个样本，EMA 0.999。条件缓存、示范和适配器位于 `work_dirs/<组合>/<bench>/<task 或 all>/`。每次评测只写本 bench 的 `results/<task 或 all>/s<seed>/<组>/`，RoboLab 再按场景种子细分。配置、逐局结果、调用轨迹和汇总分别保存在 config.json、episodes.jsonl、trace.jsonl 和 summary.json。D 从未读到实时前缀时 conditioning_gate 为 false。

```bash
r=fast_rua_pi05/libero_pro/results/all/s0
python3 -m asyncrl.compare "$r/D" "$r/A"
python3 -m asyncrl.compare "$r/D" "$r/E"
```

配对统计要求回合、初始观察、种子与 S1 相同，D/E 要求适配器散列一致。Pro 按四类扰动宏平均，Plus 另列七类，CALVIN 记录连续成功长度，RMBench 另存阶段奖励。

## 评测边界

- LIBERO-Pro 默认遍历四类扰动的可用初态。Plus 默认每个变体一局。要使用指定子集，可传 `--episodes file.json`，文件是形如 `[["libero_goal_swap",0,0]]` 的数组。SPAR 论文的 Pro 1510、Plus 1400 精确清单仍待对齐。
- RoboDojo 使用单通道 Isaac Sim 和 XPolicyLab。Fast-RUA 使用原工程的 6300 个布局。SPAR 的 robodojo2 按 pickup_align_all 配置，dojo432 和 dojo2100 用本机布局选择，未确认与论文隐藏划分一致。
- RoboTwin 和 RMBench 调用本机原生评测器，RoboTwin 使用 robotwin_legacy 对应接口。Fast-RUA 的 RoboCasa 使用 365 版，SPAR 用 v0.2 的 24 个原子任务。SPAR Fast 控制手臂和夹爪，移动底盘保持零。CALVIN 需要含 validation 的数据目录和 calvin_env。RoboLab 需要 Isaac Lab 和场景资产，使用 DROID 七维关节速度与夹爪接口。
- 本次没有下载模型、执行训练或启动仿真。真实 checkpoint 兼容性和闭环成绩待跑。脚本不安装环境也不自动拉取模型。
