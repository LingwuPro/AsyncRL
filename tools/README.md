# 训练示范输入

每条命令在 code 根目录执行。prepare 只读取训练集，写入 `work_dirs/<组合>/<bench>/<task 或 all>/data/`。用 `--out` 改目录时，训练命令用 `--data <目录>/train.jsonl`。时间戳按示范采样率计算，必要时传 `--hz`。默认每 5 帧取样，每 100 帧更新一次推理锚点，用 `--stride`、`--interval` 调整。锚点和标签始终在同一段示范内，S2 只看锚点观察。

## 原始 HDF5

```bash
bash scripts/fast_rua_pi05_libero_pro.sh prepare /datasets/libero_train
bash scripts/fast_rua_pi05_rmbench.sh prepare /datasets/battery_try/demo_clean --task battery_try
```

LIBERO 及其变种接受套件目录或其父目录。每个套件含 `*_demo.hdf5`，按原任务的 BDDL 还原坐标，默认每任务前 40 段。π0.5 按原实验的下一帧动作对齐，SPAR Fast 使用未来末端位姿相对当前的变化。Pro 和 Plus 的评测任务不参与训练。原版 LIBERO 仿真仓库用 TRAIN_BENCH_ROOT 指定。

RMBench 源目录含 `data/episode*.hdf5` 及对应 `instructions/episode*.json`。训练用 seen，评测用 unseen。动作依次是左臂、左夹爪、右臂、右夹爪。每个任务单独生成。

## 其他仿真器

每个任务的训练目录下放逐回合 `.npz`，每个文件含标量字符串 `split="train"`、`instruction`、浮点数组 `state[T,D]` 和下表同名的 RGB 数组 `[T,H,W,3]`，类型 uint8，方向与评测观察相同。π0.5 用与当前观察对齐的 `actions[T,A]`。SPAR Fast 支持每帧的 `json_action[T]` 字符串或用未来位姿生成增量。双臂 SPAR、RoboSuite 和 RoboDojo 还需 `pose[T]`，每项是控制器状态的 JSON 字符串，长度单位 cm，角度 rad。请用 NumPy 字符串数组，避免 object 数组。

| 环境 | RGB 字段 | state |
|---|---|---|
| RoboTwin、RoboDojo | head、left_wrist、right_wrist | 双臂 14 维关节与夹爪 |
| RoboSuite | agentview、wrist | 末端位置、旋转向量、夹爪关节 |
| RoboCasa | agentview_left、agentview_right、eye_in_hand | xyz、xyzw 四元数、夹爪关节 |
| CALVIN | rgb_static、rgb_gripper | 原生 robot_obs |
| RoboLab | over_shoulder、wrist | 7 关节和夹爪 |

```bash
bash scripts/spar9b_fast_calvin.sh prepare /datasets/calvin_train_npz --demos 200
bash scripts/spar9b_fast_calvin.sh train both --group D --seed 0
```

已有适配器可跳过 prepare 和 train。已有逐样本数据也可用 [save_sample](../asyncrl/samples.py) 写入，清单每行格式如下。

```json
{"split":"train","anchor":"demo0_0.npz","sample":"demo0_5.npz","age":0.25}
```
