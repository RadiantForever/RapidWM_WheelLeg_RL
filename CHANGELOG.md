# 更新日志 / Changelog

## v0.2 — 3.05× 训练提速、纯盲直跳 40 cm 台阶、默认扩展域随机化与地形特技模块

> **说明**：本项目当前所有结果与结论均在 MuJoCo / MuJoCo-Warp 仿真环境中测得，**暂未部署到实体真机**；框架对 9 款异构轮腿的泛用性已在 v0.1 验证，v0.2 各项加速、40 cm 直跳、默认扩展域随机化与特技测试均仅在**华南虎开源轮腿（SCUT `wheelbipe_v14_2`）**上完成，其他 8 款轮腿暂未在 v0.2 中重新训练。

### 1. 训练速度优化（3.05× 提速）
- **单卡双 CUDA Stream 仿真/训练重叠**：在单张 RTX 4090 上并行执行 `sim_stream`（MuJoCo-Warp 采集 + 掩码重置）与默认训练流（世界模型滚动 + 16 步 BPTT + Critic 更新）。
- **`torch.compile` + BPTT 外侧批量目标预编码**：对策略前向/解码与单步世界模型启用 `torch.compile`，并在 16 步 BPTT 循环外侧一次性执行 `Policy.encode_batch(G[:H])`，减少 `16×` 编码器调度开销。
- **全参扁平单核 `FlatAdam` 与后期 WM 退火**：将 Critic 优化器替换为零主机同步单张量 `FlatAdam`（原生支持 `ok` 门控与 CUDA Graph），并引入 `--wm_batches_anneal_iter 350 --wm_batches_late 2`。
- **仿真表现（RTX 4090 · 512 环境 · 全量 DR）**：单轮均摊耗时从 `74.1 ms/iter` 降至 **`24.3 ms/iter`（3.05×）**，1000 轮从 `1.50 分钟（90 s）` 缩短至 **`~34 s`**，完整 1500 轮从 `111.1 s` 缩短至 **`46.5–46.6 s`**；约 **18 秒（300 轮）** 解锁 `21–22/26` 项核心能力。

### 2. 训练稳定性与 40 cm 垂直台阶直跳
- **4 通道 51-bin HL-Gauss 双 Critic + 多尺度远期前瞻**：将价值函数分解为 `loco / att / air / reg` 4 通道 51-bin 分布估计，并接入 `+10/+20/+40` 帧（`0.2/0.4/0.8 s`）远期目标前瞻（`--critic_ahead`）。
- **解耦权重衰减 + 5× EMA 尖峰守卫**：新增 `MuonAdam(weight_decay=0.1)` 与 `LossSpikeGuard`（`--wm_guard 5.0 --v_guard 5.0`），异常接触冲击引起的损失尖峰自动跳过更新且不污染 EMA。
- **后程稳定性改进**：引入动态滑窗 EMA（`--ema_window 0.077`）、提前收尾余弦学习率（`--lr_end_early 120`）、末期 `pi_ema → pi` 回拷（`--ema_copyback_iter 1100`）与错峰回合重置（`--stagger_reset`）。3/3 种子峰值达到 **`25/26`**，末期 `last.pt` 稳定保持 **`24/26`**。
- **纯盲单策略一次性直跳 40 cm 垂直台阶**：将 `jump_step_40cm` 纳入统一 26 项基准；12 组起跳距离/速度组合仿真测试均值 **`8.00/12`（峰值 `9/12`）**。

### 3. 默认开启扩展域随机化（仿真测试）
- 将扩展域随机化设为默认配置（`--deploy_dr` 默认开启，`DEPLOY_DR=0` 或 `--no_deploy_dr` 可回退至基础 DR）：扩展 `XiLayout`（8 → 12 维），覆盖扭转摩擦、软接触时间常数 `solref[0]`、转子惯量 `armature`、关节阻尼及 `0–16 ms` 回合基准 + 逐控制步 `±2 ms` 延迟抖动。
- 训练耗时仅增加 `+0.3%`（`46.6 s`），在延迟 + 低扭转 + 软接触扰动仿真测试下，存活率从 **`45.8% → 70.8%`（`+25.0%`）**，动作差分降低 **`32.1%`**。

### 4. 自包含地形特技模块与无云台模型
- 新增 `tools/train_terrain_stunt.py`、`assets/robots/wheelbipe_v14_2/wheelbipe_v14_2_nogimbal.xml` 与 `configs/robots/wheelbipe_v14_2_nogimbal.toml`，支持以下仿真特技场景：
  - `gimbal_step40_yaw180`：有云台华南虎（23.30 kg）直跳 40 cm 台阶 + 空中水平转体 180° 稳站台面（`--hold_smooth 1.5` 抑制落地抖动）；
  - `nogimbal_gap_flyramp_front360`：无云台华南虎（19.28 kg）冲 17° 飞坡跨 60 cm 凹坑 + 空中前空翻 360° 稳落对岸高台；
  - `nogimbal_flyramp_front360` / `gimbal_step40_yaw360`。

---

## v0.1 — 初始开源版本
- 发布面向 9 款异构轮腿机器人的通用世界模型 BPTT 训练框架、25 项确定性 CPU 评测体系、单模型能力解锁时间线提取与 PyTorch / ONNX / C99 多端部署导出，以及在线交互展示网页。
