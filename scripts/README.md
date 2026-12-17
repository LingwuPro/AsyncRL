# 实验进度和独立启动脚本

[环境和权重](../README.md) · [PEAR 历史分组结果](../log/README.md) · [训练示范](../tools/README.md)

## PEAR × π0.5

| bench | 启动脚本 | D · P0 | A · P0 | B | C | E |
|---|---|---|---|---|---|---|
| [LIBERO-Spatial](../pear_pi05/libero/README.md) | [pear_pi05_libero.sh](pear_pi05_libero.sh) | 982/1000 | 986/1000 | 985/1000 | 984/1000 | 982/1000 |
| [RoboDojo](../pear_pi05/robodojo/README.md) | [pear_pi05_robodojo.sh](pear_pi05_robodojo.sh) | 496/6300 | 268/3500，部分 | TODO | TODO | 156/2100 |

表中为成功数 / 已评测局数。[LIBERO](../log/pear_pi05/libero/repaired.json) 使用第 200 步 EMA，五组评测完成。A 是经过训练的无条件动作专家。[RoboDojo](../log/pear_pi05/robodojo/results.json) 使用原 60k 原生 A 和同一份 D/E 适配器。E 按原计划只跑布局种子 0。详情见[历史成绩](../log/README.md)。

```bash
bash scripts/pear_pi05_libero.sh --groups DA --seed 0 --task 0
bash scripts/pear_pi05_libero.sh --groups DE --seed 1
bash scripts/pear_pi05_robodojo.sh bootstrap
bash scripts/pear_pi05_robodojo.sh --groups DA --keys s0_stack_bowls
```

## Fast-RUA 和 SPAR-9B

**待跑**　以下 28 个组合各 5 组，共 140 个待评测条件。每格还包含该配置下的种子、任务和回合。先做 D 实时前缀与 A 原生基线，再做 B、C、E。每个脚本只绑定一行，默认组为 DA，默认种子为 0 和 1。

从 code 目录执行。A 直接加载动作模型。D 可使用已有适配器或先用 train 生成。

```bash
bash scripts/fast_rua_pi05_libero_pro.sh --group A --seed 0
bash scripts/fast_rua_pi05_libero_pro.sh --groups DA --seed 0
bash scripts/fast_rua_pi05_rmbench.sh --task battery_try --groups DA --seed 0
bash scripts/spar9b_pi05_libero.sh --groups DA --seed 0
bash scripts/spar9b_fast_libero.sh --groups DA --seed 0
```

已有完整结果的目录会跳过。中断目录会保留，重跑可指定新的 `--out`。小样本请单独写 `--out work_dirs/pilot/组合名`。以下表格为交付时快照。记录成绩时写入成功数/回合数和结果目录，注明种子，未跑满的部分标记进度。

| VLM × VLA | bench | 独立脚本 | D · P0 | A · P0 | B | C | E |
|---|---|---|---|---|---|---|---|
| Fast-RUA-27B × π0.5 | [libero_pro](../fast_rua_pi05/libero_pro/README.md) | [fast_rua_pi05_libero_pro.sh](fast_rua_pi05_libero_pro.sh) | TODO | TODO | TODO | TODO | TODO |
| Fast-RUA-27B × π0.5 | [rmbench](../fast_rua_pi05/rmbench/README.md) | [fast_rua_pi05_rmbench.sh](fast_rua_pi05_rmbench.sh) | TODO | TODO | TODO | TODO | TODO |
| Fast-RUA-27B × π0.5 | [libero](../fast_rua_pi05/libero/README.md) | [fast_rua_pi05_libero.sh](fast_rua_pi05_libero.sh) | TODO | TODO | TODO | TODO | TODO |
| Fast-RUA-27B × π0.5 | [libero_plus](../fast_rua_pi05/libero_plus/README.md) | [fast_rua_pi05_libero_plus.sh](fast_rua_pi05_libero_plus.sh) | TODO | TODO | TODO | TODO | TODO |
| Fast-RUA-27B × π0.5 | [robodojo](../fast_rua_pi05/robodojo/README.md) | [fast_rua_pi05_robodojo.sh](fast_rua_pi05_robodojo.sh) | TODO | TODO | TODO | TODO | TODO |
| Fast-RUA-27B × π0.5 | [robotwin](../fast_rua_pi05/robotwin/README.md) | [fast_rua_pi05_robotwin.sh](fast_rua_pi05_robotwin.sh) | TODO | TODO | TODO | TODO | TODO |
| Fast-RUA-27B × π0.5 | [robocasa](../fast_rua_pi05/robocasa/README.md) | [fast_rua_pi05_robocasa.sh](fast_rua_pi05_robocasa.sh) | TODO | TODO | TODO | TODO | TODO |
| Fast-RUA-27B × π0.5 | [robolab](../fast_rua_pi05/robolab/README.md) | [fast_rua_pi05_robolab.sh](fast_rua_pi05_robolab.sh) | TODO | TODO | TODO | TODO | TODO |
| SPAR-9B Think × π0.5 | [libero](../spar9b_pi05/libero/README.md) | [spar9b_pi05_libero.sh](spar9b_pi05_libero.sh) | TODO | TODO | TODO | TODO | TODO |
| SPAR-9B Think × π0.5 | [libero_pro](../spar9b_pi05/libero_pro/README.md) | [spar9b_pi05_libero_pro.sh](spar9b_pi05_libero_pro.sh) | TODO | TODO | TODO | TODO | TODO |
| SPAR-9B Think × π0.5 | [libero_plus](../spar9b_pi05/libero_plus/README.md) | [spar9b_pi05_libero_plus.sh](spar9b_pi05_libero_plus.sh) | TODO | TODO | TODO | TODO | TODO |
| SPAR-9B Think × π0.5 | [robodojo2](../spar9b_pi05/robodojo2/README.md) | [spar9b_pi05_robodojo2.sh](spar9b_pi05_robodojo2.sh) | TODO | TODO | TODO | TODO | TODO |
| SPAR-9B Think × π0.5 | [dojo432](../spar9b_pi05/dojo432/README.md) | [spar9b_pi05_dojo432.sh](spar9b_pi05_dojo432.sh) | TODO | TODO | TODO | TODO | TODO |
| SPAR-9B Think × π0.5 | [dojo2100](../spar9b_pi05/dojo2100/README.md) | [spar9b_pi05_dojo2100.sh](spar9b_pi05_dojo2100.sh) | TODO | TODO | TODO | TODO | TODO |
| SPAR-9B Think × π0.5 | [robotwin](../spar9b_pi05/robotwin/README.md) | [spar9b_pi05_robotwin.sh](spar9b_pi05_robotwin.sh) | TODO | TODO | TODO | TODO | TODO |
| SPAR-9B Think × π0.5 | [robocasa](../spar9b_pi05/robocasa/README.md) | [spar9b_pi05_robocasa.sh](spar9b_pi05_robocasa.sh) | TODO | TODO | TODO | TODO | TODO |
| SPAR-9B Think × π0.5 | [calvin](../spar9b_pi05/calvin/README.md) | [spar9b_pi05_calvin.sh](spar9b_pi05_calvin.sh) | TODO | TODO | TODO | TODO | TODO |
| SPAR-9B Think × π0.5 | [robosuite](../spar9b_pi05/robosuite/README.md) | [spar9b_pi05_robosuite.sh](spar9b_pi05_robosuite.sh) | TODO | TODO | TODO | TODO | TODO |
| SPAR-9B Think × SPAR-9B Fast | [libero](../spar9b_fast/libero/README.md) | [spar9b_fast_libero.sh](spar9b_fast_libero.sh) | TODO | TODO | TODO | TODO | TODO |
| SPAR-9B Think × SPAR-9B Fast | [libero_pro](../spar9b_fast/libero_pro/README.md) | [spar9b_fast_libero_pro.sh](spar9b_fast_libero_pro.sh) | TODO | TODO | TODO | TODO | TODO |
| SPAR-9B Think × SPAR-9B Fast | [libero_plus](../spar9b_fast/libero_plus/README.md) | [spar9b_fast_libero_plus.sh](spar9b_fast_libero_plus.sh) | TODO | TODO | TODO | TODO | TODO |
| SPAR-9B Think × SPAR-9B Fast | [robodojo2](../spar9b_fast/robodojo2/README.md) | [spar9b_fast_robodojo2.sh](spar9b_fast_robodojo2.sh) | TODO | TODO | TODO | TODO | TODO |
| SPAR-9B Think × SPAR-9B Fast | [dojo432](../spar9b_fast/dojo432/README.md) | [spar9b_fast_dojo432.sh](spar9b_fast_dojo432.sh) | TODO | TODO | TODO | TODO | TODO |
| SPAR-9B Think × SPAR-9B Fast | [dojo2100](../spar9b_fast/dojo2100/README.md) | [spar9b_fast_dojo2100.sh](spar9b_fast_dojo2100.sh) | TODO | TODO | TODO | TODO | TODO |
| SPAR-9B Think × SPAR-9B Fast | [robotwin](../spar9b_fast/robotwin/README.md) | [spar9b_fast_robotwin.sh](spar9b_fast_robotwin.sh) | TODO | TODO | TODO | TODO | TODO |
| SPAR-9B Think × SPAR-9B Fast | [robocasa](../spar9b_fast/robocasa/README.md) | [spar9b_fast_robocasa.sh](spar9b_fast_robocasa.sh) | TODO | TODO | TODO | TODO | TODO |
| SPAR-9B Think × SPAR-9B Fast | [calvin](../spar9b_fast/calvin/README.md) | [spar9b_fast_calvin.sh](spar9b_fast_calvin.sh) | TODO | TODO | TODO | TODO | TODO |
| SPAR-9B Think × SPAR-9B Fast | [robosuite](../spar9b_fast/robosuite/README.md) | [spar9b_fast_robosuite.sh](spar9b_fast_robosuite.sh) | TODO | TODO | TODO | TODO | TODO |
