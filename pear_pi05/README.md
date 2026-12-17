# PEAR × π0.5

| 原工程 | 整合目录 | 启动脚本 | 权重与测量 |
|---|---|---|---|
| AsyncRL | [libero](libero/README.md) | [pear_pi05_libero.sh](../scripts/pear_pi05_libero.sh) | LIBERO-Spatial，动作专家联合训练，固定 200 步 EMA |
| AsyncRL-RoboDojo | [robodojo](robodojo/README.md) | [pear_pi05_robodojo.sh](../scripts/pear_pi05_robodojo.sh) | 双臂 X5，冻结 π0.5，D/E 共享部署 EMA |

[五组进度](../scripts/README.md) · [历史成绩](../log/README.md) · [原文件改动](integration.patch)

两套实验继续使用各自原有的模型、协议、训练循环、调度器和结果格式。主目录脚本只负责选组、环境、路径和阶段。原始的 README、交接说明及 STATUS 是历史文档，里面的路径、服务地址和运行状态仅供追溯，以本目录的说明和原始结果时间戳为准。

- LIBERO 的 S1、S2 和仿真使用原环境。单机默认沿用修复后 RTX 的 XLA 设置，独立写编译缓存。远程服务地址由调用者传入。原运行说明中的 GPU 分配写入 configs/slots.json。
- RoboDojo 使用原来的本机部署和 Isaac 环境。benchmark.json 取自原工程的便携源码包，第一次 bootstrap 在副本中记录本机 GPU。模型和数据配置维持原结构。原 D、A、E 的评测方式不变，B、C 的扩展见 [control_groups.py](robodojo/scripts/control_groups.py)。
- [integration.patch](integration.patch) 按本目录相对路径记录对原有脚本的修改，新增文件、便携配置、历史日志和权重不在补丁内。没有修改原始 AsyncRL 或 AsyncRL-RoboDojo，也没有将 PEAR 转成其他组合的 PyTorch 适配器格式。
- 不随包分发权重、虚拟环境、训练数据、仿真资产、远程令牌和大型推理缓存。当前机器默认读取原项目的资源。训练及评测写在各自目录，旧结果在 [log/pear_pi05](../log/pear_pi05/)。
