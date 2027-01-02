# RapidWM_WheelLeg_RL

[简体中文](README.md) | **English** | [Changelog (v0.2)](CHANGELOG.md)

### A universal world-model reinforcement learning framework for wheel-legged robots: zero-code onboarding across heterogeneous morphologies, training a 26-task multi-skill single policy in under a minute on a single RTX 4090 (including pure-blind 40 cm vertical step jumping).

[![License](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](LICENSE)
[![Physics](https://img.shields.io/badge/Physics-MuJoCo%20%2F%20MuJoCo--Warp-0071e3.svg)](https://github.com/google-deepmind/mujoco_warp)
[![Version](https://img.shields.io/badge/Release-v0.2-10b981.svg)](CHANGELOG.md)

- **Interactive Browser Simulation (Web Demo)**: https://radiantforever.github.io/RapidWM_WheelLeg_RL/?lang=en
- **Author**: [Haihong Qiu (邱海宏)](https://github.com/RadiantForever)

> **Simulation-Only Notice**: All training metrics, evaluation results, comparisons, and demonstration videos in this repository were obtained in MuJoCo / MuJoCo-Warp simulation and **have not yet been deployed on physical hardware**.

---

## What's New in v0.2 (Single RTX 4090 · SCUT Wheel-Leg Simulation)

> **Evaluation Scope Note**: Cross-morphology generality across all 9 heterogeneous wheel-legged robots was already validated in v0.1 (see the 9-robot table below). All **v0.2 training speed, 40 cm vertical step jump, default extended domain randomization, and terrain stunt benchmarks were evaluated exclusively on the SCUT wheel-legged robot (`wheelbipe_v14_2`)**; the other 8 robots were not re-trained in v0.2.

| Metric (Measured in Simulation) | v0.1 Baseline | **v0.2 Mainline (SCUT Sim)** | Delta |
| :--- | :---: | :---: | :---: |
| Per-Iteration Wall Time (1500 iters avg) | `74.1 ms/iter` | **`24.3 ms/iter`** | **3.05× faster** |
| 1000-Iter / 1500-Iter Wall Time (warm cache) | `90 s (1.50 min)` / `111.1 s` | **`~34 s`** / **`46.5–46.6 s`** | 58%+ shorter |
| Early Multi-Skill Unlock | ~60 s | **~18 s (300 iters) unlocks `21–22/26`** | Faster iteration |
| Deterministic CPU Eval Peak (3 seeds) | `23/25` (no 40 cm step) | **3/3 seeds `25/26`** (incl. 40 cm step) | Expanded suite |
| Late-Stage `last.pt` Pass Rate (3 seeds) | `20/25` (late regression) | **3/3 seeds `24/26`** | Stable late stage |
| Pure-Blind Direct 40 cm Step Jump (12-scene sweep) | Not included | **Avg `8.00/12` (peak `9/12`)** | New obstacle task |
| Default Extended DR (perturbed sim test) | Base DR only | Perturbed simulation survival **`45.8% → 70.8%` (+25.0%)**, action delta **`-32.1%`** | Only `+0.3%` time |
| Self-Contained Terrain Stunts (`tools/train_terrain_stunt.py`) | Not included | AnyMotion-inspired dedicated trajectory tracking (~3–7 min on RTX 4090): gimbal **40 cm step + 180° spin**, no-gimbal **gap fly-ramp 360° frontflip** | Optional extension |

---

## Highlights

- **Sub-Minute Convergence on a Single GPU**: On a single RTX 4090 using **~3.6 GB VRAM** with full domain randomization enabled, combining dual-stream CUDA Graph sim/train overlap, `torch.compile`, flat fused `FlatAdam`, pre-loop batched goal encoding, and a 4-channel 51-bin HL-Gauss Twin Critic completes 1500 iterations in **~46.6 s** (unlocking 21–22/26 skills in ~18 s).
- **Single Policy Across 26 Core Tasks (Including Pure-Blind 40 cm Step Jump)**: One compact proprioceptive policy covers flat-ground sprint & braking, yaw spin with variable leg height, standing/running/double jumps, blind drop-offs, 24° steep slopes, ramp-gap flights, continuous stairs, two-step climbs, transverse-beam leaps, and—new in v0.2—**single-leap pure-blind 40 cm vertical step jumping**.
- **Extended Domain Randomization Enabled by Default**: v0.2 enables extended domain randomization by default (adding torsional friction, soft-contact time constant `solref[0]`, rotor `armature`, joint damping, and upgrading control delay to `0–16 ms` per-episode base + `±2 ms` per-step jitter) at only `+0.3%` wall-time overhead (`46.6 s`), improving perturbed simulation survival by `+25.0%` and reducing action jitter by `32.1%` (pass `DEPLOY_DR=0` or `--no_deploy_dr` to fall back to v0.1 base DR).
- **Zero-Code Cross-Morphology Adaptation + Terrain Stunt Extension**: v0.1 verified 9 morphologies spanning 1.68–34.91 kg across serial, 4-loop, 5-bar, and 6-loop linear gas-spring designs with a single TOML file; v0.2 adds `tools/train_terrain_stunt.py` and the no-gimbal SCUT model for aerial flips and spins.
- **Out-of-the-Box Reproduction & Multi-Target Export**: Self-contained SCUT wheel-legged robot assets for one-command training, deterministic 26-task CPU evaluation, unlock-timeline extraction, and export to **PyTorch / FP32 ONNX / standalone C99 headers**.

---

## Architecture & Technical Overview

```text
  configs/robots/*.toml (URDF / MJCF)
         │  Declarative onboarding · Auto loop-closure injection · Gravity-settle calibration
         ▼
  MuJoCo-Warp Parallel Simulation (512 envs · Dual-Stream CUDA Graph Overlap · Default Extended DR / 12D ξ)
         │  Proprioceptive observation history + velocity / height / jump commands (--stagger_reset)
         ▼
  Semi-Implicit World Model (512×3 MLP · SO(3) Attitude Integration · DiffFK Wheel Loss)
         │  16-step Differentiable BPTT · 4-Ch 51-Bin HL-Gauss Twin Critic · +10/+20/+40 Lookahead
         │  MuonAdam(wd=0.1) + FlatAdam + 5× EMA Spike Guard + Sliding-Window EMA & Copyback
         ▼
  26-Task Deterministic CPU Eval  ──▶  Export PyTorch / ONNX / C99 Header
```

> **Proprioceptive Low-Level Locomotion**: This framework trains a purely proprioceptive low-level locomotion policy without cameras, LiDAR, or elevation maps, relying solely on IMU, joint states, and external velocity/height/jump commands. The robot traverses steep slopes, continuous stairs, and 40 cm blind drop-offs completely blind; when approaching a 40 cm vertical step, two-step ledges, transverse beams, or gaps, a human operator or high-level planner only supplies the jump trigger, while the policy autonomously executes takeoff loading, aerial attitude stabilization, and blind landing compliance—ready to serve as a teleoperation controller or low-level execution backbone for vision-based navigation.

- **Declarative TOML + Differentiable Forward Kinematics (`DiffFK`)**: Automatically parses open- and closed-chain URDF/MJCF topologies (including joint locking, per-joint PD gains, and linear gas springs) and runs gravity-settle calibration at startup to determine nominal standing height and equilibrium leg angles. Pure-PyTorch kinematic tree FK provides real-time dimensionless anti-splay, wheel-clearance, and chassis-safety barrier gradients.
- **Semi-Implicit World Model + Dual-Stream Acceleration (`WorldModel-BPTT`)**: 512 parallel environments paired with a compact 512×3 world model predict generalized acceleration residuals via SO(3) integration and `DiffFK` wheel-position consistency, backpropagating analytic gradients through 16-step (0.32 s) imagined rollouts. v0.2 adds single-GPU dual-stream overlap, `torch.compile`, batched goal encoding, and fused `FlatAdam`—cutting step time to **24.3 ms/iter** at 3.6 GB VRAM.
- **Distributional Twin Critic, Gradient Stabilization & Exact Mirror Symmetry**: Integrates **MuonAdam**, leg/wheel-grouped gradient clipping (`ActionLayout`), median adjoint clipping, spike gating, and exact sagittal mirror symmetry. v0.2 upgrades Twin Critic to a 4-channel 51-bin HL-Gauss distributional estimator with multi-horizon lookahead, paired with loss-spike skipping, sliding-window EMA, and staggered episode resets to improve obstacle stability and prevent late-stage regression.
- **PMSM Envelope, Cross-Scale Terrain & Default Extended DR**: Enforces 4-quadrant PMSM torque-speed limits on procedurally scaled obstacle arenas (adding command-driven 40 cm vertical step jumping in v0.2). Building on base DR, v0.2 enables extended DR by default (adding torsional friction, soft-contact time constant `solref[0]`, rotor armature, joint damping, and `0–16 ms` base + `±2 ms` per-step delay jitter, expanding the SCUT world-model context vector ξ from 8D to 12D; disable with `--no_deploy_dr`). Actor inputs remain strictly proprioceptive history with zero privileged leakage.

---

## Repository Structure

```text
RapidWM_WheelLeg_RL/
├── rapidwm_wheelleg/        # Core package (dual-stream MuJoCo-Warp env / DiffFK / WorldModel-BPTT / MuonAdam & FlatAdam / eval / export)
├── configs/
│   ├── robots/              # Declarative TOML configs for 9 open-source robots + no-gimbal SCUT variant
│   └── tasks/               # Flat, jump_step, and standard/compact all-in-one obstacle tasks (all_in_one_blind*)
├── assets/robots/           # Self-contained SCUT wheel-legged robot (gimbal & no-gimbal) MJCF/mesh assets
├── docs/                    # Bilingual 26-task evaluation specs (EVALUATION.md / EVALUATION_EN.md)
├── scripts/                 # One-command reproduction and RTX 4090 training scripts (extended DR on by default)
├── tools/                   # Single-run unlock timeline (extract_unlock_timeline.py) & terrain stunt trainer (train_terrain_stunt.py)
├── tests/                   # Kinematics, sim-parity, optimizer, v0.2 core components, and end-to-end tests (44 tests)
└── CHANGELOG.md             # Release notes (v0.1 → v0.2)
```

> The interactive web demo is hosted on the dedicated `gh-pages` branch of this repository: https://radiantforever.github.io/RapidWM_WheelLeg_RL/?lang=en

---

## Quick Start

### 1. System & Training Environment

| Component | Minimum / Recommended | Verified Benchmark Setup (v0.2 SCUT) |
| :--- | :--- | :--- |
| **OS** | Linux x86_64 (Ubuntu 22.04 / 24.04 recommended)<br>*(CPU eval & export work on Linux / macOS / Windows)* | Ubuntu Linux x86_64 |
| **GPU (Training)** | CUDA-capable NVIDIA GPU, VRAM ≥ 8 GB (default 512 envs uses **~3.6 GB**)<br>*Default enables `--amp bf16` (Ampere RTX 30 series+); on older GPUs pass `EXTRA_ARGS="--amp none"`* | Single **NVIDIA GeForce RTX 4090 (24 GB)**<br>(~3.6 GB VRAM with 512 envs) |
| **Driver & CUDA** | NVIDIA driver matching PyTorch CUDA build (CUDA 12.x recommended) | Driver `580.126` / CUDA `12.8` |
| **CPU & RAM** | 8+ CPU cores, 16 GB+ RAM (for fast 26-task deterministic CPU eval) | 16+ core x86_64 CPU |
| **Python** | Python `3.11+` (fresh virtual environment strongly recommended) | Python `3.11.14` |
| **Core Packages** | `torch>=2.5` (CUDA), `mujoco>=4.1`, `mujoco-warp`, `warp-lang`, `numpy>=1.26`, `onnx>=1.16` | `torch 2.9.1+cu128` · `mujoco 4.2.0`<br>`mujoco-warp 4.2.0` · `warp-lang 1.20.1` · `onnx 1.20.0` |

> **First-Run Note**: On a fresh environment, MuJoCo-Warp and `torch.compile` compile and cache CUDA/Triton kernels on the very first run (~1–2 min). All subsequent runs reuse the cache directly and complete 1500 iterations in **~46.6 s**.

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

### 3. One-Command Training from Scratch (SCUT Wheel-Leg · ~46.6 s Full 1500 Iters · 26 Tasks)

```bash
# Runs v0.2 mainline 1500 iters (extended DR enabled by default, ~46.6 s) + 26-task CPU eval + PT/ONNX/C99 export
./scripts/reproduce_sub1min.sh

# Disable extended DR and fall back to v0.1 base DR:
DEPLOY_DR=0 ./scripts/reproduce_sub1min.sh
```

To train any of the other 8 robots, download its URDF/MJCF from the upstream mechanical repository listed below and update `asset` in `configs/robots/<id>.toml` (or place it under the sibling `../多轮腿模型/` folder):

```bash
# Train a specific robot with the v0.2 default 512-env config
ROBOT=wheelbipe_v14_2 TASK=all_in_one_blind ITERS=1500 ./scripts/train_4090.sh

# Compact tabletop wheel-legged robot (Mondo Open-Beni; requires external mesh files)
ROBOT=mondo_beni TASK=all_in_one_blind_compact ITERS=1000 ./scripts/train_4090.sh

# Launch the Python module directly with v0.2 default hyperparameters (extended DR is on by default)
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

### 4. 26-Task Evaluation, Unlock Timeline, Interactive Play, Export & Terrain Stunts

```bash
# Standard 26-task deterministic CPU MuJoCo evaluation (including direct 40 cm vertical step jump)
python -m rapidwm_wheelleg.eval --ckpt logs/run_wheelbipe/best.pt --seconds 5.0

# Extract exact wall-clock unlock timeline across all 10 skill groups from a single run
python tools/extract_unlock_timeline.py --log_dir logs/run_wheelbipe

# Export policy_infer.pt / policy.onnx / policy_weights.h (standalone C99 header)
python -m rapidwm_wheelleg.export --ckpt logs/run_wheelbipe/best.pt --out_dir logs/run_wheelbipe/exported

# Local real-time keyboard/gamepad play in MuJoCo
python -m rapidwm_wheelleg.play_gamepad --ckpt logs/run_wheelbipe/best.pt

# Run unit tests (44 tests)
pytest tests/
```

**Self-Contained Terrain Stunt Training (Optional Extension · AnyMotion-inspired trajectory tracking, ~3–7 min on RTX 4090)**:

```bash
# 1. Gimbal SCUT (23.30 kg) direct 40 cm step jump + 180° airborne yaw spin
python tools/train_terrain_stunt.py \
  --stunt gimbal_step40_yaw180 \
  --iterations 1200 --hold_smooth 1.5 \
  --log_dir logs/stunt_step40_yaw180 \
  --render_mp4 logs/stunt_step40_yaw180/eval.mp4

# 2. No-gimbal SCUT (19.28 kg) 17° gap fly-ramp + 360° airborne frontflip landing
python tools/train_terrain_stunt.py \
  --stunt nogimbal_gap_flyramp_front360 \
  --iterations 1500 --hold_smooth 1.5 \
  --log_dir logs/stunt_gap_front360 \
  --render_mp4 logs/stunt_gap_front360/eval.mp4
```

---

## Onboarding Your Own Wheel-Legged Robot

Adding a new robot requires **zero Python code changes**—only 3 steps:

1. Add the robot's MuJoCo `.xml` or `.urdf` model (URDF files are automatically compiled to MJCF).
2. Create `configs/robots/<your_robot>.toml` based on a similar morphology in `configs/robots/`, specifying `asset`, `wheel_radius`, `root_yaw_deg`, actuated/locked joints, left-right mirror pairs, per-joint PD/torque/speed limits, and command envelopes.
3. Launch training with `ROBOT=<your_robot> TASK=all_in_one_blind ./scripts/train_4090.sh`.

---

## Standard 26-Task Core Evaluation Suite

For full evaluation rules, fall detection criteria, cross-scale formulas, the 12-scenario 40 cm step sweep, and extended DR perturbed simulation tests, see: **[Standard 26-Task Core Evaluation Protocol (`docs/EVALUATION_EN.md`)](docs/EVALUATION_EN.md)**.

`python -m rapidwm_wheelleg.eval` and `tools/extract_unlock_timeline.py` share the exact same **26 deterministic CPU MuJoCo scenarios** (5.0 s rollout per scenario, zero falls required plus climb/distance gates; smaller robots scale automatically):

| Skill Group | Count | Covered Scenarios (Full-Scale Reference; Smaller Robots Auto-Scaled) |
| :--- | :---: | :--- |
| 1. Flat Speed & Braking | 4 | Standing still, mid-speed forward, max-speed forward, high-speed reverse |
| 2. Yaw Spin & Variable Height | 5 | Low-stance cruise, tall-stance cruise, mid-speed spin, high-speed spin, spin-translation |
| 3. Jumping | 4 | Small standing jump, high standing jump, running jump, consecutive double jump |
| 4. Blind Drop-Offs | 4 | 15 / 24 / 32 / 40 cm blind drop landings |
| 5. Slope Traversal | 4 | 10° gentle ascent, 24° steep ascent, 24° steep mid-slope jump, 24° steep descent |
| 6. Fly-Ramp Gap Jump | 1 | 17° kicker ramp launching over a 60 cm pit |
| 7. Continuous Stairs | 1 | Smooth rolling climb over 8 continuous steps (2.5 cm × 8) |
| 8. Two-Step Climb | 1 | Consecutive two-step climb (20+20 cm · 80 cm tread) |
| 9. Transverse Beam Jump | 1 | Running leap over a curbed transverse beam (27×35 cm) |
| 10. Direct 40 cm Step Jump (v0.2) | 1 | **NEW command-driven single-leap 40 cm vertical step jump** |

---

## Verified Wheel-Legged Robots & Upstream Mechanical Sources

> Note: All 9 robots below were validated in v0.1 (25/25 tasks); v0.2 re-training and 26-task evaluation were performed on robot #1 (SCUT `wheelbipe_v14_2`) only.

| # | Robot | Mechanical Topology | Mass | v0.1 25/25 Time | Upstream Mechanical Repository |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | SCUT Wheel-Legged Robot (South China Tiger) | 6-loop parallel + linear gas spring | 23.30 kg | 1.50 min (v0.2 1500 iters **46.5–46.6 s**) | https://github.com/scutrobotlab/wheeled-legged_RL |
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
- **FlashMimic**: https://github.com/caozx1110/FlashMimic
- **QMimic**: https://github.com/thomasbi1/qmimic
- **PartyMimic**: https://github.com/Roboparty/PartyMimic
- **XMimic**: https://github.com/nico-bohlinger/xmimic
- **XSoma**: https://github.com/nico-bohlinger/xsoma
- **MimicDuo**: https://mimicduo.github.io
- **AnyMotion**: https://fan-ziqi.github.io/anymotion/
- **Muon**: https://github.com/KellerJordan/Muon

---

## License

Released under the [BSD-3-Clause License](LICENSE).
