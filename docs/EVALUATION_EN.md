# RapidWM_WheelLeg_RL Standard 26-Task Core Evaluation Protocol (v0.2)

[简体中文](EVALUATION.md) | **English**

This document specifies the unified closed-loop simulation evaluation benchmark for `RapidWM_WheelLeg_RL` v0.2 (all metrics and conclusions are measured in MuJoCo simulation and **have not yet been deployed on physical hardware**), strictly aligned with the deterministic CPU MuJoCo evaluator ([`rapidwm_wheelleg/eval.py`](../rapidwm_wheelleg/eval.py)), procedural arena generator ([`rapidwm_wheelleg/terrain.py`](../rapidwm_wheelleg/terrain.py)), and single-run unlock-timeline script ([`tools/extract_unlock_timeline.py`](../tools/extract_unlock_timeline.py)).

---

## 1. General Evaluation Principles

- **Physics Engine & Control Rate**: All scenarios execute in deterministic CPU MuJoCo (`CpuWheelEnv`, `eval_mode=True`, `randomize=False`) at **50 Hz** control frequency (`control_dt = 0.02 s`), with per-robot physics substeps defined in each TOML (`physics_dt = 0.002 s` / 10 substeps for standard robots; `physics_dt = 0.005 s` / 4 substeps for compact `mondo_beni`).
- **Rollout Duration**: Each scenario runs continuously for **5.0 seconds** (250 control steps).
- **Policy Weights & Observation Purity**: Evaluates the EMA policy weights (`pi_ema`) directly with observation noise and random pushes disabled, injecting zero external elevation maps or privileged ground truth. Actions are clipped to `action_clip` and passed through 4-quadrant PMSM torque-speed limiting before actuator execution.
- **One-Command Reproduction**:

```bash
# Run standard 26-task core evaluation and export JSON report
python -m rapidwm_wheelleg.eval --ckpt logs/run_wheelbipe/best.pt --seconds 5.0 --out_json logs/run_wheelbipe/eval_best.json

# Extract 10-group capability unlock timeline from training snapshots
python tools/extract_unlock_timeline.py --log_dir logs/run_wheelbipe --seconds 5.0
```

---

## 2. Fall Detection & Pass Criteria

Evaluation enforces a strict **zero-fall** requirement across the full rollout. Triggering `UniversalMDP.fall_condition` or `termination` at any step marks the scenario as failed (`fell = True`):

| Check | Trigger Condition | Default Reference Threshold |
| :--- | :--- | :--- |
| **Attitude Tip-Over** | `R_zz < tilt_cos` (chassis uprightness cosine below threshold) | Flat `0.65–0.707`, Jump/Obstacle `0.55–0.60` |
| **Chassis Ground Strike / Too Low** | `h_rel < term_height` or `chassis_clearance <= chassis_clear_m` | Default `chassis_clear_m = 5 mm` (`4 mm` for compact BENI) |
| **Divergence / Instability** | `‖v‖ > term_speed`, `z < -0.20 m`, or `NaN` / `Inf` in state | Per-robot `term_speed` in TOML |

Obstacle scenarios additionally require meeting **forward distance (`dist_m`) and vertical climb (`dz_m`)** gates (Section 4).

---

## 3. Cross-Morphology Physical Auto-Scaling Rules

To fairly evaluate heterogeneous wheel-legged robots spanning **1.68 kg (Mondo BENI)** to **34.91 kg (LimX TRON 2)**, all commands and procedural terrains are derived automatically from each robot's physical scale (full-size robots with `z_stand ≥ 0.27 m` use 1:1 baseline dimensions):

| Dimension | Auto-Scaling Rule (Matching Source Implementation) | Full-Scale Reference (SCUT Wheel-Leg) |
| :--- | :--- | :--- |
| **Velocity / Yaw / Height Commands** | Sampled proportionally to TOML `vx_range`, `wz_range` (ultra-spin eval uses `0.90 × wz_max`), and `height_range` | `±3.0 m/s`, `11.7 rad/s`, `20–40 cm` |
| **Jump Target Peak `peak_range`** | Defaults to `[h_hi + 0.8 × stroke, h_hi + 2.0 × stroke]` (`stroke = h_hi - h_lo`) unless overridden in TOML | `46–62 cm` (extended to `76 cm` for high-step jumps) |
| **4-Level Blind Drop Heights** | Defaults to `(0.45, 0.70, 0.95, 1.20) × z_stand` unless `step_heights` is set in TOML | `15 / 24 / 32 / 40 cm` |
| **Gentle & Steep Ramp Heights** | Fixed angles `10°` / `24°`; apex heights scale to `1.5 × z_stand` and `2.0 × z_stand` | `44.3 cm` (10°), `59.1 cm` (24°) |
| **Fly-Ramp Pit (17° Kicker)** | Full scale for `z_stand ≥ 0.27 m`; smaller robots scale rise & length by `s = clip(z_stand / 0.27, 0.52, 1.0)` and pit width by `s²` | Ramp length `1.15 m`, rise `35 cm`, pit `60 cm` |
| **Two-Step Equal Ledges** | Full scale for `z_stand ≥ 0.27 m`; smaller robots scale step height by `s = clip(z_stand / 0.27, 0.36, 1.0)` while keeping `80 cm` tread | `20 cm × 2` steps (`40 cm` total), `80 cm` tread |
| **40 cm Direct Vertical Step (New in v0.2)** | Full `40 cm` for `z_stand ≥ 0.20 m`; compact tabletop robots scale step height by `s = clip(z_stand / 0.27, 0.36, 1.0)` | Single `40 cm` vertical step |
| **Transverse Beam Jump** | Full scale for `z_stand ≥ 0.27 m`; smaller robots scale beam height, curb height & beam width (floor `14 cm`) by `s = clip(z_stand / 0.27, 0.36, 1.0)` | Beam `27 cm H × 35 cm W`, `16 cm` side curbs |
| **8-Step Continuous Gentle Stairs** | Capped by wheel radius: step rise `min(2.5 cm, 0.42 × wheel_radius)`, tread `18 cm` | `2.5 cm × 8` steps (`20 cm` total) |

---

## 4. Detailed Breakdown of All 26 Core Scenarios

Listed by the **10 capability groups** in `tools/extract_unlock_timeline.py` (`vx_max`, `wz_max`, `h_lo`, `h_hi`, `z_stand`, `p_lo`, `p_mid`, `p_hi` come from each robot's TOML and calibration table; `wz_eval = 0.90 × wz_max`):

| Capability Group | # | Scenario | Command & Trigger Specification | Additional Pass Gate (Beyond Zero Falls) |
| :--- | :---: | :--- | :--- | :--- |
| **1. Flat Speed & Braking (4)** | 1 | Standing Still | `vx = 0`, `wz = 0`, `h = z_stand` | Zero falls |
| | 2 | Mid-Speed Forward | `vx = 0.65 × vx_max`, `h = z_stand` | Zero falls |
| | 3 | Max-Speed Forward | `vx = 1.00 × vx_max`, `h = z_stand` | Zero falls |
| | 4 | High-Speed Reverse | `vx = -0.90 × vx_max`, `h = z_stand` | Zero falls |
| **2. Yaw Spin & Leg Height (5)** | 5 | Low-Stance Cruise | `vx = 0.50 × vx_max`, `h = h_lo + 0.05 × (h_hi - h_lo)` | Zero falls |
| | 6 | Tall-Stance Cruise | `vx = 0.50 × vx_max`, `h = h_hi - 0.05 × (h_hi - h_lo)` | Zero falls |
| | 7 | Mid-Speed Spin | `wz = 0.55 × wz_eval`, `h = z_stand` | Zero falls |
| | 8 | Ultra-Speed Spin | `wz = 1.00 × wz_eval` (`0.90 × wz_max`), `h = z_stand` | Zero falls |
| | 9 | Spin-Translation | Rotating-frame translation `v_world = 0.45 × vx_max`, `wz = 0.65 × wz_eval` | Zero falls |
| **3. Jumping (4)** | 10 | Small Standing Jump | `vx = 0`, jump pulse at step 40 (`p_lo`) | Zero falls |
| | 11 | High Standing Jump | `vx = 0`, jump pulse at step 40 (`p_hi`) | Zero falls |
| | 12 | Running Jump | `vx = 0.55 × vx_max`, jump pulse at step 45 (`p_mid`) | Zero falls |
| | 13 | Consecutive Double Jump | `vx = 0`, jump pulses at step 35 (`p_mid`) & step 135 (`p_hi`) | Zero falls |
| **4. Blind Drop-Offs (4)** | 14–17 | 4-Level Blind Drops | Drive off each of the 4 elevated decks at `vx = 0.55 × vx_max` | Zero falls across all 4 heights |
| **5. Slope Traversal (4)** | 18 | 10° Gentle Ascent | Approach ramp at `vx = 0.55 × vx_max` to summit | Zero falls |
| | 19 | 24° Steep Ascent | Approach steep ramp at `vx = 0.55 × vx_max` to summit | Zero falls |
| | 20 | 24° Steep Mid-Slope Jump | Ascend at `vx = 0.55 × vx_max`, jump pulse at step 55 (`p_mid`) | Zero falls |
| | 21 | 24° Steep Descent | Start at crest, descend steadily at `vx = 0.45 × vx_max` | Zero falls |
| **6. Fly-Ramp Gap (1)** | 22 | 17° Ramp Gap Launch | Run-up at `vx = 0.90 × vx_max`, clear pit onto landing deck | Zero falls; full-scale `dz ≥ 0.30 m` & `dist ≥ 5.0 m` |
| **7. Continuous Stairs (1)** | 23 | 8-Step Gentle Stairs | Tall-stance smooth climb at `vx = 0.45 × vx_max` | Zero falls |
| **8. Two-Step Climb (1)** | 24 | Two-Step Equal Climb | Approach at `vx = 0.55 × vx_max`, jump pulses at steps 15 & 50 (`p_hi`) | Zero falls; full-scale `dz ≥ 0.32 m` & `dist ≥ 3.0 m` |
| **9. Transverse Beam (1)** | 25 | Curbed Beam Leap | Approach at `vx = 0.60 × vx_max`, jump pulse at step 26 (`p_hi`) | Zero falls; full-scale `dist ≥ 1.60 m` |
| **10. Direct 40 cm Step (1, v0.2)** | 26 | **Direct 40 cm Step Jump** | Approach at `vx = min(1.45, 0.65 × vx_max)`, jump pulse at step 16 (`pk_40`), stop at step 68 | Zero falls; full-scale `dz ≥ 0.38 m` & `dist ≥ 1.15 m` |

---

## 5. Additional v0.2 Stress-Test Protocols

### 5.1 12-Scenario Zero-Scrape 40 cm Vertical Step Sweep
To evaluate generalization across trigger conditions, we sweep **12 combinations of approach distance, speed, and jump timing** on the SCUT wheel-legged robot (23.30 kg) in simulation, requiring **zero non-wheel contact frames (`nw == 0`)** and stable landing atop the `40 cm` deck. v0.2 mainline averages **`8.00/12` (peak `9/12`)** and **`6.67/12`** on `last.pt` across 3 seeds.

### 5.2 Default Extended Domain Randomization (`--deploy_dr`, On by Default) Perturbed Simulation Test
> Note: v0.2 benchmarks were evaluated on the SCUT wheel-legged robot (`wheelbipe_v14_2`) in simulation only and have not yet been deployed on physical hardware.

Under out-of-distribution perturbations in deterministic CPU MuJoCo (`14–18 ms` per-step random control delay jitter, low torsional friction, soft contact `solref`, and ±20% rotor armature/joint damping mismatch):
- **Base DR Model (`--no_deploy_dr`)**: `45.8%` survival, mean action delta `0.252`;
- **Default Extended DR Model (`--deploy_dr`, default)**: **`70.8%` survival (`+25.0%`)**, mean action delta **`0.171` (`-32.1%`)**, at only `+0.3%` training wall-time overhead (`46.6 s`).

---

## 6. Evaluation Envelopes Across All 9 Verified Robots

| # | Robot ID | Mass | Nominal `z_stand` | Wheel Radius | Linear Velocity | Yaw Rate | Leg Height Range | v0.1 25/25 Time |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `wheelbipe_v14_2` | 23.30 kg | 29.5 cm | 6.0 cm | `±3.0 m/s` | `±13.0 rad/s` | `20.0–40.0 cm` | 1.50 min (v0.2 **46.5 s**) |
| 2 | `rm_seribot` | 14.05 kg | 21.4 cm | 6.0 cm | `±2.4 m/s` | `±7.0 rad/s` | `16.0–27.0 cm` | 1.42 min |
| 3 | `fudan_infantry_v4` | 18.35 kg | 22.8 cm | 6.0 cm | `±2.5 m/s` | `±8.0 rad/s` | `16.0–30.0 cm` | 1.30 min |
| 4 | `ddt_tita` | 27.69 kg | 36.6 cm | 9.3 cm | `±2.5 m/s` | `±7.0 rad/s` | `28.0–44.0 cm` | 1.85 min |
| 5 | `cod_rm2026_balance` | 19.00 kg | 41.8 cm | 5.8 cm | `±2.2 m/s` | `±7.0 rad/s` | `35.5–47.5 cm` | 1.39 min |
| 6 | `mondo_beni` | 1.68 kg | 11.8 cm | 3.8 cm | `±1.6 m/s` | `±6.5 rad/s` | `8.8–14.8 cm` | 1.20 min |
| 7 | `limx_tron1_wf` | 22.27 kg | 65.4 cm | 12.7 cm | `±2.8 m/s` | `±7.0 rad/s` | `56.0–80.0 cm` | 1.41 min |
| 8 | `limx_tron2_wf` | 34.91 kg | 64.3 cm | 10.0 cm | `±2.5 m/s` | `±6.5 rad/s` | `56.0–73.0 cm` | 2.01 min |
| 9 | `rm_cyclbot` | 24.75 kg | 16.2 cm | 6.75 cm | `±2.5 m/s` | `±7.0 rad/s` | `12.5–19.5 cm` | 1.96 min |
