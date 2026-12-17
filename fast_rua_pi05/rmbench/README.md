# Fast-RUA-27B × π0.5 · rmbench

10 个记忆操作任务，原生 demo_clean 和 unseen 指令，默认分任务读取权重。

[启动脚本](../../scripts/fast_rua_pi05_rmbench.sh) · [配置](config.json) · [结果](results/)

| 优先级 | 组 | 条件 | 状态 |
|---|---|---|---|
| P0 | D | 实时前缀 | TODO |
| P0 | A | 原生动作基线 | TODO |
| P1 | B | Prefill | TODO |
| P1 | C | 完整推理 | TODO |
| P1 | E | D 权重，仅完整推理 | TODO |

从本目录执行。权重在根目录 paths.json 中配置，S1 对应 pi05_rmbench，S2 对应 fast_rua。

```bash
python eval.py --group A --seed 0 --task battery_try
python train.py both --group D --seed 0 --task battery_try
python eval.py --groups DA --seed 0 --task battery_try
python eval.py --groups BCE --seed 0 --task battery_try
```

B、C 分别训练。E 自动读取同一种子 D 权重。训练数据、缓存和适配器位于根目录 work_dirs/fast_rua_pi05/rmbench/，评测产物只写入本目录 results/。

使用 python prepare.py /data/battery_try/demo_clean --task battery_try 生成训练对。
