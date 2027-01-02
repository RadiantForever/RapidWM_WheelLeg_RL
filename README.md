# RapidWM_WheelLeg_RL

**简体中文** | [English](README_EN.md) | [更新日志 (v0.2)](CHANGELOG.md)

### 一个通用轮腿世界模型强化学习框架：零改代码适配多种异构轮腿，单卡 RTX 4090 在 1 分钟内训练 26 项多能力单策略模型（含纯盲直跳 40 cm 垂直台阶）。

[![License](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](LICENSE)
[![Physics](https://img.shields.io/badge/Physics-MuJoCo%20%2F%20MuJoCo--Warp-0071e3.svg)](https://github.com/google-deepmind/mujoco_warp)
[![Version](https://img.shields.io/badge/Release-v0.2-10b981.svg)](CHANGELOG.md)

- **在线交互仿真网页（Web Demo）**：https://radiantforever.github.io/RapidWM_WheelLeg_RL/
- **作者**：[邱海宏 (Haihong Qiu)](https://github.com/RadiantForever)

> **仿真验证声明**：本项目当前所有训练数据、评测指标、对比结论与演示视频均在 MuJoCo / MuJoCo-Warp 仿真环境中测得，**暂未部署到实体真机**。

---

## v0.2 更新对比（RTX 4090 单卡 · 华南虎轮腿仿真测试）

> **测试范围说明**：框架对 9 款异构轮腿的跨构型泛用性已在 v0.1 全部跑通验证（见下方 9 机型汇总表）；本次 **v0.2 的所有训练速度、40 cm 垂直台阶直跳、默认扩展域随机化与地形特技测试仅在华南虎轮腿（SCUT `wheelbipe_v14_2`）上完成**，其余 8 款机型未在 v0.2 中重新训练。

| 指标（仿真环境测得） | v0.1 基线 | **v0.2 主干（华南虎仿真）** | 对比变化 |
| :--- | :---: | :---: | :---: |
| 单轮训练耗时（1500 轮均摊） | `74.1 ms/iter` | **`24.3 ms/iter`** | **提速 3.05×** |
| 1000 轮 / 1500 轮训练耗时（热缓存） | `90 s (1.50 分钟)` / `111.1 s` | **`~34 s`** / **`46.5–46.6 s`** | 耗时减少 58%+ |
| 早期能力解锁 | ~60 s | **~18 s（300 轮）解锁 `21–22/26`** | 迭代周期缩短 |
| 确定性 CPU 评测峰值（3 种子） | `23/25`（不含 40 cm 直跳） | **3/3 种子 `25/26`**（含 40 cm 直跳） | 覆盖任务增加 |
| 末期 `last.pt` 通过率（3 种子） | `20/25`（存在末期回落） | **3/3 种子 `24/26`** | 后程表现更稳 |
| 纯盲一次性直跳 40 cm 台阶（12 组位置/速度测试） | 未包含 | **均值 `8.00/12`（峰值 `9/12`）** | 新增越障项目 |
| 默认扩展域随机化（扰动仿真测试） | 仅基础 DR | 扰动仿真存活率 **`45.8% → 70.8%`（+25.0%）**，动作差分 **`-32.1%`** | 耗时仅增 `+0.3%` |
| 自包含地形特技模块（`tools/train_terrain_stunt.py`） | 未包含 | 参考 AnyMotion 轨迹跟踪思路单独训练（单卡约 3–7 分钟）：有云台 **40 cm 台阶 + 空中 180° 转体**、无云台 **跨坑飞坡 360° 前空翻** | 新增可选扩展 |

---

## 项目特点

- **单卡 1 分钟内完成训练**：单张 RTX 4090、仅占 **~3.6 GB 显存**、全程开启域随机化；结合单卡双 CUDA Stream 仿真/训练重叠、`torch.compile`、全参扁平化 `FlatAdam`、BPTT 外侧批量目标预编码、4 通道 51-bin HL-Gauss 双 Critic 与多尺度前瞻，1500 轮耗时约 **46.6 秒**（约 18 秒可解锁 21–22 项能力）。
- **单策略覆盖 26 项任务（含纯盲 40 cm 垂直台阶直跳）**：同一轻量本体策略覆盖平地急停、小陀螺与变腿高、原地/助跑/双跳、高台盲下、24° 陡坡、飞坡跨坑、连续阶梯、两级台阶连跳、横板跨越，并在 v0.2 新增**一次性纯盲直跳 40 cm 垂直台阶**。
- **默认开启扩展域随机化**：v0.2 默认将扩展域随机化作为标准训练配置（在基础摩擦、质量、质心、PD 与外力推搡之上，新增扭转摩擦、软接触时间常数 `solref[0]`、转子惯量 `armature`、关节阻尼，并将控制延迟升级为 `0–16 ms` 回合基准 + 逐控制步 `±2 ms` 随机抖动），训练耗时仅增加约 `+0.3%`（`46.6 s`），在扰动仿真测试中提升抗延迟与抗打滑存活率（如需回退至 v0.1 基础 DR 可传 `DEPLOY_DR=0` 或 `--no_deploy_dr`）。
- **跨构型零改代码 + 地形特技扩展**：v0.1 已验证覆盖 1.68–34.91 kg 的 9 款串联开链 / 四闭环 / 五连杆 / 六闭环线性气弹簧机型，新增机型仅需编写一份 TOML 文件；v0.2 同步内置 `tools/train_terrain_stunt.py` 与无云台华南虎模型，支持高难地形空翻与转体复现。
- **开箱复现与多端导出**：自包含华南虎轮腿资产，支持一键训练、26 项确定性 CPU 评测、解锁时间线提取及 **PyTorch / FP32 ONNX / 纯 C99 头文件**导出。

---

## 核心架构与技术原理

```text
  configs/robots/*.toml (URDF / MJCF)
         │  声明式接入 · 自动闭环注入 · 重力沉降标定
         ▼
  MuJoCo-Warp 并行仿真（512 环境 · 双流 CUDA Graph 重叠 · 默认扩展 DR / 12 维环境参数 ξ）
         │  实机本体观测历史 + 速度 / 高度 / 跳跃指令（--stagger_reset 错峰截断）
         ▼
  半隐式世界模型（512×3 MLP · SO(3) 姿态积分 · DiffFK 轮心几何损失）
         │  16 步可微 BPTT · 4 通道 51-bin HL-Gauss 双 Critic · +10/+20/+40 帧前瞻
         │  MuonAdam(wd=0.1) + FlatAdam + 5× EMA 尖峰守卫 + 滑窗 EMA / 末期回拷
         ▼
  26 项确定性 CPU 评测  ──▶  导出 PyTorch / ONNX / C99 头文件
```

> **纯本体底层运动策略（Proprioceptive Locomotion）**：本框架训练的是无需相机、雷达或高程图的纯本体底层控制策略，仅依赖 IMU、关节状态与外部速度/腿高/起跳指令。机器人可纯盲通过陡坡、连续阶梯与 40 cm 高台盲下；面对 40 cm 垂直台阶、两级台阶、横板或凹坑时，只需由操作手遥控或上层规划模块给出起跳时机指令，策略即可自主完成起跳蓄力、滞空姿态控制与盲落地缓冲，可直接作为实机遥控或上层视觉导航的执行底座。

- **声明式 TOML + 通用可微正运动学（DiffFK）**：自动解析 URDF/MJCF 开链与闭链拓扑（含关节锁定、分关节 PD 与线性气弹簧），启动前自动重力沉降标定站立基准与静平衡腿角；纯 PyTorch 运动树正运动学实时提供无量纲化防劈叉、轮底离地间隙与底盘安全势垒梯度。
- **半隐式世界模型 + 双流并行加速（WorldModel-BPTT）**：512 并行环境配合 512×3 轻量世界模型预测广义加速度残差，经 SO(3) 指数映射积分与 DiffFK 轮心几何约束在 16 步（0.32 s）想象轨迹中反传解析梯度；v0.2 通过单卡双流重叠、编译加速、批量目标预编码与扁平化 `FlatAdam`，在保持 3.6 GB 显存下将单轮耗时压至 **24.3 ms/iter**。
- **分布式双 Critic、梯度稳控与精确镜像对称**：集成 **MuonAdam**、按腿/轮分组梯度限幅（`ActionLayout`）、伴随梯度裁剪、尖峰门控与矢状面精确左右镜像对称；v0.2 升级为 4 通道 51-bin HL-Gauss 分布式双 Critic 与多尺度远期前瞻，配合损失尖峰跳过、滑窗 EMA 与错峰回合重置，提升越障稳定性并减轻训练后期回落。
- **电机外特性、跨尺度地形与默认扩展域随机化**：内置四象限 PMSM 外特性裁剪与按体型自动缩放的程序化越障地形（v0.2 新增纯指令 40 cm 垂直台阶直跳）；在原有基础域随机化之上，v0.2 默认开启扩展域随机化（新增扭转摩擦、软接触时间常数 `solref[0]`、转子惯量、关节阻尼，并将控制延迟升级为 `0–16 ms` 回合基准 + 逐控制步 `±2 ms` 随机抖动，华南虎世界模型环境参数向量 ξ 由 8 维扩展至 12 维；可用 `--no_deploy_dr` 关闭）。策略输入严格限定为本体观测历史，零特权泄漏。

---

## 目录结构

```text
RapidWM_WheelLeg_RL/
├── rapidwm_wheelleg/        # 核心包（MuJoCo-Warp 双流仿真 / DiffFK / 世界模型 BPTT / MuonAdam & FlatAdam / 评测 / 导出）
├── configs/
│   ├── robots/              # 9 款开源轮腿 + 无云台华南虎声明式 TOML 配置
│   └── tasks/               # 平地（flat）、跳跃下台（jump_step）及标准/紧凑多能力越障任务（all_in_one_blind*）
├── assets/robots/           # 自包含华南虎轮腿（含无云台版）MJCF/网格资产（clone 即一键复现）
├── docs/                    # 中英文标准 26 项评测规范（EVALUATION.md / EVALUATION_EN.md）
├── scripts/                 # 一键复现与 RTX 4090 训练脚本（默认开启扩展域随机化）
├── tools/                   # 单模型能力解锁时间线提取（extract_unlock_timeline.py）与自包含地形特技训练（train_terrain_stunt.py）
├── tests/                   # 运动学、仿真一致性、优化器、v0.2 核心组件与端到端单元测试（44 项）
└── CHANGELOG.md             # 版本更新日志（v0.1 → v0.2）
```

> 在线交互仿真网页托管于本仓库独立分支 `gh-pages`，直接访问：https://radiantforever.github.io/RapidWM_WheelLeg_RL/

---

## 快速开始

### 1. 训练环境要求

| 项目 | 最低 / 推荐要求 | 实测验证环境（v0.2 华南虎基准） |
| :--- | :--- | :--- |
| **操作系统** | Linux x86_64（推荐 Ubuntu 22.04 / 24.04）<br>*(CPU 评测与导出支持 Linux / macOS / Windows)* | Ubuntu Linux x86_64 |
| **GPU（训练）** | 支持 CUDA 的 NVIDIA 显卡，显存 ≥ 8 GB（默认 512 环境仅占 **~3.6 GB**）<br>*默认开启 `--amp bf16`（需 Ampere RTX 30 系列及以上）；旧卡可传 `EXTRA_ARGS="--amp none"`* | 单卡 **NVIDIA GeForce RTX 4090 (24 GB)**<br>（默认 512 环境约 3.6 GB） |
| **驱动与 CUDA** | NVIDIA 驱动匹配 PyTorch CUDA 版本（推荐 CUDA 12.x） | Driver `580.126` / CUDA `12.8` |
| **CPU 与内存** | 8 核及以上 CPU，16 GB+ 内存（用于快速 26 项确定性 CPU 评测） | 16+ 核 x86_64 CPU |
| **Python** | Python `3.11+`（强烈建议全新虚拟环境） | Python `3.11.14` |
| **核心依赖** | `torch>=2.5`（CUDA 版）、`mujoco>=4.1`、`mujoco-warp`、`warp-lang`、`numpy>=1.26`、`onnx>=1.16` | `torch 2.9.1+cu128` · `mujoco 4.2.0`<br>`mujoco-warp 4.2.0` · `warp-lang 1.20.1` · `onnx 1.20.0` |

> **首次运行提示**：全新环境首次启动 MuJoCo-Warp 与 `torch.compile` 时，会自动编译并缓存 CUDA/Triton 内核至 `~/.cache/warp/` 与 TorchInductor 缓存目录（约需 1–2 分钟）；后续训练直接复用缓存，完整 1500 轮训练耗时约 **46.6 秒**。

### 2. 环境安装

```bash
# 1. 创建全新 Python 3.11+ 虚拟环境（以 conda 为例，也可用 venv）
conda create -n rapidwm python=3.11 -y
conda activate rapidwm

# 2. 安装对应本机 CUDA 版本的 PyTorch（若环境已装 CUDA 版 PyTorch 可跳过此步）
pip install torch --index-url https://download.pytorch.org/whl/cu128

# 3. 克隆仓库并安装本项目与 GPU / 导出依赖
git clone https://github.com/RadiantForever/RapidWM_WheelLeg_RL.git
cd RapidWM_WheelLeg_RL
pip install -e ".[gpu,export]"
```

> 若在预装旧版 `mujoco 3.x` 的已有环境中安装后出现 `libmujoco.so` 或 `mujoco._specs` 报错，执行以下命令修复即可：
> ```bash
> pip install --force-reinstall --no-deps mujoco mujoco-core mujoco-studio
> ```

### 3. 一键从零训练（华南虎轮腿 · 约 46.6 秒完成 1500 轮 · 含 40 cm 直跳）

```bash
# 默认运行 v0.2 主干 1500 轮（默认开启扩展域随机化，约 46.6s）+ 26 项确定性 CPU 评测 + PT/ONNX/C99 导出
./scripts/reproduce_sub1min.sh

# 如需关闭扩展 DR 仅使用 v0.1 基础域随机化：
DEPLOY_DR=0 ./scripts/reproduce_sub1min.sh
```

或指定任意 9 款轮腿之一训练（仓库仅自包含华南虎轮腿网格资产；其余 8 款需先从下方开源机械结构仓库下载 URDF/MJCF 并对应修改 `configs/robots/<id>.toml` 中的 `asset` 路径，或放于同级 `../多轮腿模型/` 目录）：

```bash
# 使用 v0.2 默认 512 环境配置训练指定机型
ROBOT=wheelbipe_v14_2 TASK=all_in_one_blind ITERS=1500 ./scripts/train_4090.sh

# 紧凑型桌面双轮足（妙动 BENI，需先按上述说明放置外部模型文件）
ROBOT=mondo_beni TASK=all_in_one_blind_compact ITERS=1000 ./scripts/train_4090.sh

# 直接调用 Python 模块自定义超参（v0.2 默认参数，扩展域随机化默认开启）
python -m rapidwm_wheelleg.train \
  --robot wheelbipe_v14_2 \
  --task all_in_one_blind \
  --backend warp \
  --num_envs 512 \
  --wm_hidden 512,512,512 \
  --wm_batch 1536 --pi_batch 512 \
  --wm_only_iters 50 --warmup_steps 32 --buffer_steps 300 \
  --wm_batches 3 --wm_batches_anneal_iter 350 --wm_batches_late 2 \
  --critic_epochs 2 --critic_minibatches 1 \
  --lr 0.0007 --pi_lr_mult 1.35 --boost_factor 1.6 --boost_hold 200 \
  --pi_ema 0.99 --ema_window 0.077 --muon_wd 0.1 \
  --wm_guard 5.0 --v_guard 5.0 \
  --lr_end_early 120 --ema_copyback_iter 1100 --stagger_reset \
  --horizon 16 --iterations 1500 \
  --symmetric --compile_policy --twin_critic \
  --critic_channels 4 --critic_bins 51 --critic_ahead 10,20,40 \
  --adjoint_clip 3.0 --spike_scale 2.0 \
  --wm_body_loss 1.0 --clearance_barrier 0.4 \
  --amp bf16 --ckpt_every 150 --save_snapshots \
  --log_dir logs/run_wheelbipe
```

### 4. 26 项评测、时间线提取、手柄交互、模型导出与地形特技

```bash
# 确定性 CPU MuJoCo 标准 26 项核心评测（含 40 cm 垂直台阶一次性直跳）
python -m rapidwm_wheelleg.eval --ckpt logs/run_wheelbipe/best.pt --seconds 5.0

# 提取单次训练中 10 大能力的精确墙钟解锁时间线
python tools/extract_unlock_timeline.py --log_dir logs/run_wheelbipe

# 一键导出 policy_infer.pt / policy.onnx / policy_weights.h（纯 C99 头文件）
python -m rapidwm_wheelleg.export --ckpt logs/run_wheelbipe/best.pt --out_dir logs/run_wheelbipe/exported

# 本地 MuJoCo 键盘/手柄实时交互测试
python -m rapidwm_wheelleg.play_gamepad --ckpt logs/run_wheelbipe/best.pt

# 运行全部单元测试（44 项）
pytest tests/
```

**自包含地形特技训练（可选扩展，参考 AnyMotion 轨迹跟踪思路，单卡 RTX 4090 约 3–7 分钟）**：

```bash
# 1. 有云台华南虎（23.30 kg）直跳 40 cm 台阶 + 空中水平转体 180° 稳站台面
python tools/train_terrain_stunt.py \
  --stunt gimbal_step40_yaw180 \
  --iterations 1200 --hold_smooth 1.5 \
  --log_dir logs/stunt_step40_yaw180 \
  --render_mp4 logs/stunt_step40_yaw180/eval.mp4

# 2. 无云台华南虎（19.28 kg）冲 17° 飞坡跨 60 cm 凹坑 + 空中前空翻 360° 稳落右台
python tools/train_terrain_stunt.py \
  --stunt nogimbal_gap_flyramp_front360 \
  --iterations 1500 --hold_smooth 1.5 \
  --log_dir logs/stunt_gap_front360 \
  --render_mp4 logs/stunt_gap_front360/eval.mp4
```

---

## 如何接入你自己的轮腿机器人

新增轮腿**无需修改 Python 源码**，仅需 3 步：

1. 放入机器人的 MuJoCo `.xml` 或 `.urdf` 文件（URDF 会自动编译为 MJCF）。
2. 参考 `configs/robots/` 下相近构型新建 `configs/robots/<your_robot>.toml`，配置模型路径 `asset`、轮子半径 `wheel_radius`、前进方向偏置 `root_yaw_deg`、主动/锁定关节、左右对称映射、分关节 PD/力矩/转速上限及速度与高度包络。
3. 执行 `ROBOT=<your_robot> TASK=all_in_one_blind ./scripts/train_4090.sh` 启动训练。

---

## 标准 26 项核心评测体系

完整评测规则、跌倒判定、跨体型缩放公式、40 cm 垂直台阶 12 场景测试与扩展域随机化仿真测试协议见独立文档：**[标准 26 项核心评测规范（docs/EVALUATION.md）](docs/EVALUATION.md)**。

`python -m rapidwm_wheelleg.eval` 与 `tools/extract_unlock_timeline.py` 共享完全一致的 **26 项确定性 CPU MuJoCo 评测**（每项连续运行 5.0 秒，要求全程零摔倒并达到对应爬升/推进指标；小机型自动按物理尺度等比例缩放）：

| 能力类别 | 评测数 | 涵盖场景（以全尺寸基准标注，其余机型按物理尺度等比例缩放） |
| :--- | :---: | :--- |
| 1. 平地速度与急停 | 4 项 | 原地静立、中速前进、最高速前进、高速倒车 |
| 2. 小陀螺与变腿高 | 5 项 | 低姿行进、高姿行进、中速小陀螺、高速小陀螺、陀螺平移 |
| 3. 跳跃能力 | 4 项 | 小幅原地跳、大幅原地跳、行进助跑跳、连续双跳 |
| 4. 高台盲下缓冲 | 4 项 | 15 / 24 / 32 / 40 cm 四级高台下落稳落 |
| 5. 坡道通行 | 4 项 | 10° 缓坡直上、24° 陡坡直上、24° 陡坡坡上起跳、24° 陡坡下行 |
| 6. 飞坡跨坑 | 1 项 | 17° 飞坡冲刺越过 60 cm 凹坑 |
| 7. 连续上台阶 | 1 项 | 连续 8 级缓阶梯平稳上行（基准 2.5 cm × 8 级） |
| 8. 跳两级等高台阶 | 1 项 | 两级等高台阶连跳（20+20 cm · 间隔 80 cm） |
| 9. 跳通道横板 | 1 项 | 行进跃过通道横板障碍（基准 27×35 cm） |
| 10. 单级 40 cm 台阶直跳（v0.2） | 1 项 | **新增纯指令一次性直跳 40 cm 垂直台阶** |

---

## 九款验证轮腿与开源机械结构来源

> 注：下表 9 款机型均在 v0.1 验证跑通（25/25 项）；v0.2 仅对 1 号机型（华南虎轮腿 `wheelbipe_v14_2`）进行了重新训练与 26 项基准测试。

| 序号 | 机型名称 | 机械构型 | 整机质量 | v0.1 25/25 耗时 | 机械结构上游仓库 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | 华南虎轮腿（SCUT） | 6 闭环并联 + 线性气弹簧 | 23.30 kg | 1.50 分钟（v0.2 完整 1500 轮 **46.5–46.6 秒**） | https://github.com/scutrobotlab/wheeled-legged_RL |
| 2 | RMInfantry 四闭环并联轮腿 | 四闭环平行连杆 | 14.05 kg | 1.42 分钟 | https://github.com/chen-jiangnan/RMInfantry_wheelLegged_ws |
| 3 | 复旦大学星云EGA轮腿 | 6 自由度串联步兵 | 18.35 kg | 1.30 分钟 | https://github.com/yly-true/fudan_rl_wheel_leg |
| 4 | 本末刑天双轮足（TITA） | 串联 8 自由度 | 27.69 kg | 1.85 分钟 | https://github.com/DDTRobot/tita_rl |
| 5 | 辽科大平衡轮腿（COD） | 四闭环连杆 | 19.00 kg | 1.39 分钟 | https://github.com/GrassFanWang/COD-2026RoboMaster-Balance-Simulation_File |
| 6 | 妙动跟拍双轮足（BENI） | 串联 6+2 自由度 | 1.68 kg | 1.20 分钟 | https://github.com/Mondo-Robotics/Open-Beni |
| 7 | 逐际动力 TRON 1 | 串联 8 自由度 | 22.27 kg | 1.41 分钟 | https://github.com/limxdynamics/tron1-robot-description |
| 8 | 逐际动力 TRON 2 | 串联 10 自由度 | 34.91 kg | 2.01 分钟 | https://github.com/limxdynamics/tron2-robot-description |
| 9 | RMInfantry 五连杆并联云台轮腿 | 五连杆并联 + 云台 | 24.75 kg | 1.96 分钟 | https://github.com/chen-jiangnan/RMInfantry_wheelLegged_ws |

---

## 站在优秀开源生态的肩膀上

- **MuJoCo**：https://github.com/google-deepmind/mujoco
- **MuJoCo Warp**：https://github.com/google-deepmind/mujoco_warp
- **BlinkMimic**：https://github.com/fuyichen0725/blinkmimic
- **SuperMimic**：https://github.com/HybridRobotics/supermimic
- **SuperMimic-wheelbipe**：https://github.com/RadiantForever/supermimic_wheelbipe
- **MimicNow**：https://github.com/wangyenjen/MimicNow
- **FlashMimic**：https://github.com/caozx1110/FlashMimic
- **QMimic**：https://github.com/thomasbi1/qmimic
- **PartyMimic**：https://github.com/Roboparty/PartyMimic
- **XMimic**：https://github.com/nico-bohlinger/xmimic
- **XSoma**：https://github.com/nico-bohlinger/xsoma
- **MimicDuo**：https://mimicduo.github.io
- **AnyMotion**：https://fan-ziqi.github.io/anymotion/
- **Muon**：https://github.com/KellerJordan/Muon

---

## 开源许可

本项目代码采用 [BSD-3-Clause License](LICENSE) 开源许可协议。
