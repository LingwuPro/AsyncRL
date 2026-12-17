# SPAR-9B Think × SPAR-9B Fast · robocasa

RoboCasa v0.2 的 24 个原子任务，每任务 50 局。

[启动脚本](../../scripts/spar9b_fast_robocasa.sh) · [配置](config.json) · [结果](results/)

| 优先级 | 组 | 条件 | 状态 |
|---|---|---|---|
| P0 | D | 实时前缀 | TODO |
| P0 | A | 原生动作基线 | TODO |
| P1 | B | Prefill | TODO |
| P1 | C | 完整推理 | TODO |
| P1 | E | D 权重，仅完整推理 | TODO |

从本目录执行。权重在根目录 paths.json 中配置，S1 对应 spar_fast，S2 对应 spar_think。

```bash
python eval.py --group A --seed 0 --task PnPCounterToCab
python train.py both --group D --seed 0 --task PnPCounterToCab
python eval.py --groups DA --seed 0 --task PnPCounterToCab
python eval.py --groups BCE --seed 0 --task PnPCounterToCab
```

B、C 分别训练。E 自动读取同一种子 D 权重。训练数据、缓存和适配器位于根目录 work_dirs/spar9b_fast/robocasa/，评测产物只写入本目录 results/。

示范转换用 `python prepare.py /data/train --task PnPCounterToCab`。字段见[训练数据](../../tools/README.md)。
