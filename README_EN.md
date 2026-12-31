# RapidWM_WheelLeg_RL

[简体中文](README.md) | **English**

### A universal world-model reinforcement learning framework for wheel-legged robots: zero-code onboarding across heterogeneous morphologies, training a single multi-skill policy in minutes on a single RTX 4090.

[![License](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](LICENSE)
[![Physics](https://img.shields.io/badge/Physics-MuJoCo%20%2F%20MuJoCo--Warp-0071e3.svg)](https://github.com/google-deepmind/mujoco_warp)

- **Interactive Browser Simulation (Web Demo)**: https://radiantforever.github.io/RapidWM_WheelLeg_RL/?lang=en
- **Author**: [Haihong Qiu (邱海宏)](https://github.com/RadiantForever)

---

## Highlights

- **Minute-Scale Convergence on a Single GPU**: On a single RTX 4090 using only **3.6 GB VRAM** with full domain randomization enabled, all 9 wheel-legged robots converge from scratch in **1.20–2.01 minutes** to pass all 25 core evaluation scenarios (**1.50 minutes** on the SCUT wheel-legged robot).
- **One Policy, Full Skill Suite**: A single compact policy handles flat-ground sprint & sudden braking, high-speed yaw spin with variable leg height, standing/running/double jumps, blind drop-offs, steep slopes, ramp-gap flights, continuous stairs, two-step equal-height climbs, and transverse-beam leaps.
- **Zero-Code Cross-Morphology Adaptation**: Spans 1.68–34.91 kg across open-chain serial, 4-loop closed-chain, 5-bar linkage, and 6-loop linear gas-spring architectures—onboarding a new robot requires only one declarative TOML file.
- **Out-of-the-Box Reproduction & Multi-Target Export**: Bundles the SCUT wheel-legged robot assets for one-command training, deterministic 25-task CPU evaluation, unlock-timeline extraction, and deployment export to **PyTorch / FP32 ONNX / standalone C99 headers**.

---

## Architecture & Technical Overview

```text
  configs/robots/*.toml (URDF / MJCF)
         │  Declarative onboarding · Auto loop-closure injection · Gravity-settle calibration
         ▼
  MuJoCo-Warp Parallel Simulation (512 envs · Full 6D Domain Randomization)
         │  Proprioceptive observation history + velocity / height / jump commands
         ▼
  Semi-Implicit World Model (512×3 MLP · SO(3) Attitude Integration)
         │  16-step Differentiable Imagination BPTT · Twin Critic · MuonAdam
         ▼
  25-Task Deterministic CPU Eval  ──▶  Export PyTorch / ONNX / C99 Header
```

> **Proprioceptive Low-Level Locomotion**: This framework trains a purely proprioceptive low-level locomotion policy without cameras, LiDAR, or elevation maps, relying solely on IMU, joint states, and external velocity/height/jump commands. The robot traverses steep slopes, continuous stairs, and 40 cm blind drop-offs completely blind; when approaching two-step ledges, transverse beams, or gaps, a human operator or high-level planner only supplies the jump trigger, while the policy autonomously handles aerial attitude stabilization and blind landing compliance—ready to serve as a teleoperation controller or low-level execution backbone for vision-based navigation.

- **Declarative TOML + Differentiable Forward Kinematics (`DiffFK`)**: Automatically parses open- and closed-chain URDF/MJCF topologies (including joint locking, per-joint PD gains, and linear gas springs) and runs gravity-settle calibration at startup to determine nominal standing height and equilibrium leg angles. Pure-PyTorch kinematic tree FK provides real-time dimensionless anti-splay, wheel-clearance, and chassis-safety barrier gradients.
- **Semi-Implicit World Model + 16-Step Imagination BPTT**: 512 parallel environments paired with a compact 512×3 world model predict generalized acceleration residuals, integrating base attitude via SO(3) exponential maps to preserve orthogonality while enforcing `DiffFK` wheel-position consistency. Analytic policy gradients backpropagate directly through 16-step (0.32 s) imagined rollouts inside CUDA Graphs, consuming only 3.6 GB VRAM.
- **High-Stability Optimization & Exact Mirror Symmetry**: Combines the **MuonAdam** hybrid optimizer, separate leg-position vs. wheel-velocity gradient-norm clipping (`ActionLayout`), Twin Critic lower-bound `min(V1, V2)` with input-gradient smoothness, per-step median adjoint clipping, gradient-spike gating, and exact sagittal-plane left-right mirror augmentation to eliminate gradient spikes and leg jitter during obstacle traversal.
- **PMSM Envelope, Cross-Scale Procedural Terrain & 6D Domain Randomization**: Enforces 4-quadrant PMSM torque-speed limits on procedurally scaled obstacle arenas under full 6D domain randomization (friction `0.55–1.35`, mass `0.88–1.12×`, CoM `±1.5 cm`, PD `0.85–1.15×`, control delay `0–8 ms`, periodic external pushes). Actor inputs are strictly restricted to proprioceptive history with zero privileged leakage.

---

## Repository Structure

```text
RapidWM_WheelLeg_RL/
├── rapidwm_wheelleg/        # Core package (MuJoCo-Warp env / DiffFK / WorldModel-BPTT / MuonAdam / eval / export)
├── configs/
│   ├── robots/              # Declarative TOML configs for 9 open-source wheel-legged robots
│   └── tasks/               # Flat, jump_step, and standard/compact all-in-one obstacle tasks (all_in_one_blind*)
├── assets/robots/           # Self-contained SCUT wheel-legged robot MJCF/mesh assets (clone & reproduce)
├── docs/                    # Evaluation benchmark specs (EVALUATION.md / EVALUATION_EN.md)
├── scripts/                 # One-command reproduction and RTX 4090 training scripts
├── tools/                   # Single-run capability unlock-timeline extractor (extract_unlock_timeline.py)
└── tests/                   # Kinematics, sim-parity, optimizer, and end-to-end smoke tests (38/38 passing)
```

> The interactive web demo is hosted on the dedicated `gh-pages` branch of this repository: https://radiantforever.github.io/RapidWM_WheelLeg_RL/?lang=en

---

## Quick Start

### 1. System & Training Environment

| Component | Minimum / Recommended | Verified Benchmark Setup (1.20–2.01 min) |
| :--- | :--- | :--- |
| **OS** | Linux x86_64 (Ubuntu 22.04 / 24.04 recommended)<br>*(CPU eval & export work on Linux / macOS / Windows)* | Ubuntu Linux x86_64 |
| **GPU (Training)** | CUDA-capable NVIDIA GPU, VRAM ≥ 8 GB (default 512 envs uses **~3.6 GB**)<br>*Default enables `--amp bf16` (Ampere RTX 30 series+); on older GPUs pass `EXTRA_ARGS="--amp none"`* | Single **NVIDIA GeForce RTX 4090 (24 GB)**<br>(~3.6 GB VRAM / 148 W with 512 envs) |
| **Driver & CUDA** | NVIDIA driver matching PyTorch CUDA build (CUDA 12.x recommended) | Driver `580.126` / CUDA `12.8` |
| **CPU & RAM** | 8+ CPU cores, 16 GB+ RAM (for fast 25-task deterministic CPU eval) | 16+ core x86_64 CPU |
| **Python** | Python `3.11+` (fresh virtual environment strongly recommended) | Python `3.11.14` |
| **Core Packages** | `torch>=2.5` (CUDA), `mujoco>=4.1`, `mujoco-warp`, `warp-lang`, `numpy>=1.26`, `onnx>=1.16` | `torch 2.9.1+cu128` · `mujoco 4.2.0`<br>`mujoco-warp 4.2.0` · `warp-lang 1.20.1` · `onnx 1.20.0` |

> **First-Run Note**: On a fresh environment, MuJoCo-Warp compiles and caches CUDA kernels to `~/.cache/warp/` on the very first launch (~1–2 min). All subsequent runs reuse the cache directly and achieve the 1.20–2.01 min pure training times.

### 2. Installation

```bash
# 1. Create a fresh Python 3.11+ virtual environment (conda or venv)
conda create -n rapidwm python=3.11 -y
conda activate rapidwm

# 2. Install CUDA-enabled PyTorch matching your system (skip if already installed)
pip install torch --index-url https://download.pytorch.org/whl/cu128

# 3. Clone the repository and install with GPU & export extras
git clone https://github.com/RadiantForever/RapidWM_WheelLeg_RL.git
cd RapidWM_WheelLeg_RL
pip install -e ".[gpu,export]"
```

> If you install into an existing environment containing legacy `mujoco 3.x` and encounter `libmujoco.so` or `mujoco._specs` errors, run:
> ```bash
> pip install --force-reinstall --no-deps mujoco mujoco-core mujoco-studio
> ```

### 3. One-Command Training from Scratch (SCUT Wheel-Leg · 25/25 in ~1.50 min)

```bash
# Runs 1500 iters + deterministic 25-task CPU eval + deployment export
# (on RTX 4090, reaches 25/25 core pass around iter 1000 / 1.50 min)
./scripts/reproduce_1p6min.sh
```

To train any of the other 8 robots, download its URDF/MJCF from the upstream mechanical repository listed below and update the `asset` path in `configs/robots/<id>.toml` (or place it under the sibling `../多轮腿模型/` folder):

```bash
# Train a specific robot with the default 512-env config
ROBOT=wheelbipe_v14_2 TASK=all_in_one_blind ITERS=1500 ./scripts/train_4090.sh

# Compact tabletop wheel-legged robot (Mondo Open-Beni; requires external mesh files)
ROBOT=mondo_beni TASK=all_in_one_blind_compact ITERS=1000 ./scripts/train_4090.sh

# Launch the Python module directly with custom hyperparameters (default fast 512-env setup)
python -m rapidwm_wheelleg.train \
  --robot wheelbipe_v14_2 \
  --task all_in_one_blind \
  --backend warp \
  --num_envs 512 \
  --wm_hidden 512,512,512 \
  --wm_batch 1536 --pi_batch 512 \
  --wm_only_iters 50 --warmup_steps 32 --buffer_steps 300 \
  --wm_batches 3 --critic_epochs 3 --critic_minibatches 2 \
  --lr 0.0007 --pi_lr_mult 1.35 --boost_factor 1.6 --boost_hold 200 \
  --pi_ema 0.99 --horizon 16 --iterations 1500 \
  --symmetric --twin_critic \
  --critic_smoothness 0.001 \
  --adjoint_clip 3.0 --spike_scale 2.0 \
  --wm_body_loss 1.0 --clearance_barrier 0.4 \
  --amp bf16 --no_compile --ckpt_every 150 --save_snapshots \
  --log_dir logs/run_wheelbipe
```

### 4. 25-Task Evaluation, Unlock Timeline, Interactive Play & Export

```bash
# Standard 25-task deterministic CPU MuJoCo evaluation
python -m rapidwm_wheelleg.eval --ckpt logs/run_wheelbipe/best.pt --seconds 5.0

# Extract exact wall-clock unlock timeline across all 9 skill groups from a single run
python tools/extract_unlock_timeline.py --log_dir logs/run_wheelbipe

# Export policy_infer.pt / policy.onnx / policy_weights.h (standalone C99 header)
python -m rapidwm_wheelleg.export --ckpt logs/run_wheelbipe/best.pt --out_dir logs/run_wheelbipe/exported

# Local real-time keyboard/gamepad play in MuJoCo
python -m rapidwm_wheelleg.play_gamepad --ckpt logs/run_wheelbipe/best.pt

# Run unit tests (38/38 passing)
pytest tests/
```

---

## Onboarding Your Own Wheel-Legged Robot

Adding a new robot requires **zero Python code changes**—only 3 steps:

1. Add the robot's MuJoCo `.xml` or `.urdf` model (URDF files are automatically compiled to MJCF).
2. Create `configs/robots/<your_robot>.toml` based on a similar morphology in `configs/robots/`, specifying `asset`, `wheel_radius`, `root_yaw_deg`, actuated/locked joints, left-right mirror pairs, per-joint PD/torque/speed limits, and command envelopes.
3. Launch training with `ROBOT=<your_robot> TASK=all_in_one_blind ./scripts/train_4090.sh`.

---

## Standard 25-Task Core Evaluation Suite

For full evaluation rules, fall detection criteria, cross-scale formulas, and scenario details, see the dedicated specification: **[Standard 25-Task Core Evaluation Protocol (`docs/EVALUATION_EN.md`)](docs/EVALUATION_EN.md)**.

`python -m rapidwm_wheelleg.eval` and `tools/extract_unlock_timeline.py` share the exact same **25 deterministic CPU MuJoCo scenarios** (5.0 s rollout per scenario, zero falls required plus climb/distance gates on obstacle tasks).

To fairly benchmark morphologies ranging from 1.68 kg tabletop bots to 34.91 kg full-size bipeds, all commands and procedural obstacles **automatically scale proportionally to each robot's physical dimensions** (full-size robots with `z_stand ≥ 0.27 m`, such as the SCUT wheel-legged robot, use 1:1 full-scale dimensions):
- **Velocity, Yaw-Rate & Height Commands**: Sampled proportionally to each robot's TOML `vx_range`, `wz_range`, `height_range`, and `peak_range`.
- **Drop-Offs & Ramps**: Unless explicitly set in `step_heights`, 4-level drop heights default to `(0.45, 0.70, 0.95, 1.20) × z_stand`; 10° gentle and 24° steep ramps preserve slope angles while scaling apex heights to `1.5 × z_stand` and `2.0 × z_stand`.
- **Fly-Ramp Gap, Two-Step Ledges & Transverse Beam**: For `z_stand < 0.27 m`, fly-ramp rise/length scale by `sc = clip(z_stand / 0.27, 0.52, 1.0)` and pit width by `sc²`; two-step height and beam height/width scale by `sc = clip(z_stand / 0.27, 0.36, 1.0)` (tread spacing remains 80 cm).
- **Continuous Gentle Stairs**: Step rise is capped by wheel radius: `min(2.5 cm, 0.42 × wheel_radius)`.

| Skill Group | Count | Covered Scenarios (Full-Scale Reference; Smaller Robots Auto-Scaled) |
| :--- | :---: | :--- |
| 1. Flat Speed & Braking | 4 | Standing still, mid-speed forward, max-speed forward, high-speed reverse |
| 2. Yaw Spin & Variable Height | 5 | Low-stance cruise, tall-stance cruise, mid-speed spin, ultra-speed spin, spin-translation |
| 3. Jumping | 4 | Small standing jump, high standing jump, running jump, consecutive double jump |
| 4. Blind Drop-Offs | 4 | 15 / 24 / 32 / 40 cm blind drop landings |
| 5. Slope Traversal | 4 | 10° gentle ascent, 24° steep ascent, 24° steep mid-slope jump, 24° steep descent |
| 6. Fly-Ramp Gap Jump | 1 | 17° kicker ramp launching over a 60 cm pit |
| 7. Continuous Stairs | 1 | Smooth rolling climb over 8 continuous steps (2.5 cm × 8) |
| 8. Two-Step Equal Ledges | 1 | Consecutive double jump up two equal steps (20+20 cm · 80 cm tread) |
| 9. Transverse Beam Jump | 1 | Running leap over a curbed transverse beam (27×35 cm) |

---

## Verified Wheel-Legged Robots & Upstream Mechanical Sources

| # | Robot | Mechanical Topology | Mass | 25/25 Time | Upstream Mechanical Repository |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | SCUT Wheel-Legged Robot (South China Tiger) | 6-loop parallel + linear gas spring | 23.30 kg | 1.50 min | https://github.com/scutrobotlab/wheeled-legged_RL |
| 2 | RMInfantry 4-Loop Parallel (`seriBot`) | 4-loop parallel linkage | 14.05 kg | 1.42 min | https://github.com/chen-jiangnan/RMInfantry_wheelLegged_ws |
| 3 | Fudan Nebula EGA (`infantry_V4`) | 6-DoF serial infantry | 18.35 kg | 1.30 min | https://github.com/yly-true/fudan_rl_wheel_leg |
| 4 | Direct Drive Tech TITA | 8-DoF serial wheel-biped | 27.69 kg | 1.85 min | https://github.com/DDTRobot/tita_rl |
| 5 | USTL COD Balance Infantry | 4-loop closed linkage | 19.00 kg | 1.39 min | https://github.com/GrassFanWang/COD-2026RoboMaster-Balance-Simulation_File |
| 6 | Mondo Robotics Open-Beni | 6+2-DoF serial tabletop bot | 1.68 kg | 1.20 min | https://github.com/Mondo-Robotics/Open-Beni |
| 7 | LimX Dynamics TRON 1 | 8-DoF serial wheel-biped | 22.27 kg | 1.41 min | https://github.com/limxdynamics/tron1-robot-description |
| 8 | LimX Dynamics TRON 2 | 10-DoF serial wheel-biped | 34.91 kg | 2.01 min | https://github.com/limxdynamics/tron2-robot-description |
| 9 | RMInfantry 5-Bar Gimbal (`cyclBot`) | 5-bar parallel + gimbal | 24.75 kg | 1.96 min | https://github.com/chen-jiangnan/RMInfantry_wheelLegged_ws |

---

## Acknowledgements

Standing on the shoulders of the open-source robotics community:

- **MuJoCo**: https://github.com/google-deepmind/mujoco
- **MuJoCo Warp**: https://github.com/google-deepmind/mujoco_warp
- **BlinkMimic**: https://github.com/fuyichen0725/blinkmimic
- **SuperMimic**: https://github.com/HybridRobotics/supermimic
- **SuperMimic-wheelbipe**: https://github.com/RadiantForever/supermimic_wheelbipe
- **MimicNow**: https://github.com/wangyenjen/MimicNow
- **AnyMotion**: https://fan-ziqi.github.io/anymotion/
- **Muon**: https://github.com/KellerJordan/Muon

---

## License

Released under the [BSD-3-Clause License](LICENSE).
