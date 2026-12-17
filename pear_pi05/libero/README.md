# PEAR × π0.5 · LIBERO-Spatial

[启动脚本](../../scripts/pear_pi05_libero.sh) · [原说明](README.original.md) · [配置](configs/pilot.json) · [历史结果](../../log/pear_pi05/libero/repaired.json) · [新结果](results/)

第 200 步 EMA 在 10 个任务、每任务 50 局、种子 0 和 1 上已完成评测。D 982/1000，A 986/1000，B 985/1000，C 984/1000，E 982/1000。30000 步完整训练与对应评测仍为 TODO。

## 直接复用原机器资源

从 code 目录运行。默认在同级 AsyncRL 中读取 .venv、.venv-s2、assets/pear 和 assets/libero，首次启动会在当前副本中链接这些资源。设置 ASYNC_WORKSPACE 可更换包含 AsyncRL 和 mr-starvla 的工作区。首次运行前也可以用 PEAR_LIBERO_SOURCE、PEAR_POLICY_ENV、PEAR_REASONER_ENV、PEAR_MODEL、PEAR_LIBERO_DATA 指定绝对路径。基础 π0.5 权重用 ASYNC_BASE_CHECKPOINT 指定。依赖清单见 [requirements](requirements/)。

```bash
job=scripts/pear_pi05_libero.sh
CUDA_VISIBLE_DEVICES=0 bash "$job" --groups DA --seed 0 --task 0
CUDA_VISIBLE_DEVICES=0 bash "$job" --groups DE --seed 1
CUDA_VISIBLE_DEVICES=0 bash "$job" --groups DABCE --seed 0
CUDA_VISIBLE_DEVICES=0 bash "$job" --group A --native --seed 0 --task 0
```

默认 DA、seed 0。A 加载无条件动作专家，只有 `--group A --native` 直接评原生预训练策略。D 和 E 同选时，走原 evaluate.py 的 paired-publication，交替复用同一稳定后初态，D 目录内的 publication_results 分列 D/E。单选 E 时读取 D 权重。

默认先读本目录 work_dirs/runs 下的 checkpoint-000200.pkl，若没有则读取原工程同名权重。单组选 `--checkpoint /path/to/checkpoint.pkl` 可覆盖。使用 `--step latest` 读取本目录训练产生的 checkpoint.pkl。新评测默认写入 results/时间戳_进程号/条件_seed编号/，留存 control.jsonl、progress.json、result.json 和 IPC。可指定绝对路径 `--out`，原评测器拒绝覆盖同名目录。

## 训练与原生八路调度

保留原有数据对齐、动作专家和 proprio 投影训练、缓存发布时序、梯度累积及 EMA。A/B/C/D 分别训练，E 共用 D。默认训练预算 30000 次更新，200 是中途评测点。

```bash
job=scripts/pear_pi05_libero.sh
# Reuse the original manifest and read the original cache without writing to it.
bash "$job" reuse
PEAR_REUSE_CACHE=1 bash "$job" train --group D --seed 0 --checkpoint-boundary 200
```

要独立重建，使用另一个干净副本，执行下列命令。cache 默认单进程，支持原有 `--shard`、`--shards`。pilots 由原 run_pilots.py 调度，仅在显式指定时启动八路。完整的 `--phase pilot` 会在中途评测后继续训练。

```bash
bash scripts/pear_pi05_libero.sh prepare
bash scripts/pear_pi05_libero.sh pilots --phase cache
bash scripts/pear_pi05_libero.sh pilots --phase pilot
bash scripts/pear_pi05_libero.sh summarize
```

## 分机评测

保留 [remote_reasoner.py](remote_reasoner.py)、[run_rtx.py](run_rtx.py)、[env.rtx.sh](env.rtx.sh) 和 [dashboard.py](dashboard.py)。单机不需要启动这些服务。H100 的槽位表按原说明重建，见 [slots.json](configs/slots.json)。原令牌和远端部署资产不在工程包内。两端使用相同的非空令牌文件，RTX 端须按原机器准备 deps、assets/checkpoints、图形驱动和 .venv。

```bash
bash scripts/pear_pi05_libero.sh server --host "$H100_HOST" --token-file "$TOKEN_PATH"
# On the RTX deployment host
bash scripts/pear_pi05_libero.sh rtx --reasoner-url "http://$H100_HOST:18082" --token-file "$TOKEN_PATH"
```

看板使用 `bash scripts/pear_pi05_libero.sh dashboard`。只有显式设置 PEAR_DASHBOARD_URL 才会启用历史远端读取。历史看板已单独[归档](../../log/pear_pi05/libero/dashboard/index.html)。
