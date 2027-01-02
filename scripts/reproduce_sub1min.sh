#!/usr/bin/env bash
set -euo pipefail

# RapidWM_WheelLeg_RL：面向华南理工大学 wheelbipe_v14_2 轮腿机器人（https://github.com/scutrobotlab/wheeled-legged_RL）
# 的一键从零 WorldModel-BPTT 复现脚本。
#
# 单卡 RTX 4090（24 GB）v0.2 仿真表现（华南虎轮腿 wheelbipe_v14_2，仅仿真验证）：
#   - 约 3.6 GB VRAM，默认开启扩展域随机化
#   - 约 18 秒（300 轮）解锁 21–22/26 项能力；完整 1500 轮约 46.5–46.6 秒（24.3 ms/iter，较 v0.1 提速 3.05×）
#   - 确定性 CPU 26 项评测：3/3 种子峰值 25/26、末期 last.pt 稳定 24/26，含纯盲一次性直跳 40 cm 垂直台阶
#
# 用法示例：
#   ./scripts/reproduce_sub1min.sh                                                             # v0.2 默认参数一键复现（默认开启扩展域随机化，~46.6s）
#   DEPLOY_DR=0 ./scripts/reproduce_sub1min.sh                                                 # 关闭扩展 DR，仅使用 v0.1 基础域随机化
#   PYTHON=/path/to/python ITERS=1500 LOG_DIR=logs/repro_wheelbipe ./scripts/reproduce_sub1min.sh  # 自定义解释器、迭代次数与日志目录

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

PYTHON="${PYTHON:-python3}"
ITERS="${ITERS:-1500}"
SEED="${SEED:-1}"
LOG_DIR="${LOG_DIR:-logs/repro_wheelbipe_v14_2}"
DEPLOY_DR="${DEPLOY_DR:-1}"
DEPLOY_ARGS=()
if [ "${DEPLOY_DR}" = "1" ]; then
  DEPLOY_ARGS+=(--deploy_dr)
else
  DEPLOY_ARGS+=(--no_deploy_dr)
fi

export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export TORCHINDUCTOR_FX_GRAPH_CACHE="${TORCHINDUCTOR_FX_GRAPH_CACHE:-1}"

echo "=== [1/3] RapidWM_WheelLeg_RL from-scratch WorldModel-BPTT training (SCUT wheelbipe_v14_2) ==="
"${PYTHON}" -u -m rapidwm_wheelleg.train \
  --robot wheelbipe_v14_2 \
  --task all_in_one_blind \
  --backend warp \
  --device cuda:0 \
  --num_envs 512 \
  --iterations "${ITERS}" \
  --horizon 16 \
  --arch standard \
  --hist 8 \
  --goal_frames 5 \
  --lr 0.0007 \
  --pi_lr_mult 1.35 \
  --boost_factor 1.6 \
  --boost_hold 200 \
  --wm_only_iters 50 \
  --warmup_steps 32 \
  --buffer_steps 300 \
  --wm_batches 3 \
  --wm_batches_anneal_iter 350 \
  --wm_batches_late 2 \
  --wm_batch "${WM_BATCH:-1536}" \
  --pi_batch "${PI_BATCH:-512}" \
  --wm_hidden 512,512,512 \
  --pi_ema 0.99 \
  --ema_window 0.077 \
  --muon_wd 0.1 \
  --wm_guard 5.0 \
  --v_guard 5.0 \
  --lr_end_early 120 \
  --ema_copyback_iter 1100 \
  --stagger_reset \
  --critic_epochs 2 \
  --critic_minibatches 1 \
  --wstream_frac 0.0 \
  --symmetric \
  --compile_policy \
  --twin_critic \
  --critic_channels 4 \
  --critic_bins 51 \
  --critic_ahead 10,20,40 \
  --critic_smoothness 0.0 \
  --adjoint_clip 3.0 \
  --spike_scale 2.0 \
  --wm_body_loss 1.0 \
  --clearance_barrier 0.4 \
  --amp bf16 \
  --ckpt_every 150 \
  --save_snapshots \
  --seed "${SEED}" \
  --log_dir "${LOG_DIR}" \
  "${DEPLOY_ARGS[@]}"

CKPT="${LOG_DIR}/best.pt"
[ -f "${CKPT}" ] || CKPT="${LOG_DIR}/last.pt"

echo "=== [2/3] Deterministic CPU MuJoCo evaluation ==="
"${PYTHON}" -m rapidwm_wheelleg.eval \
  --ckpt "${CKPT}" \
  --seconds 5.0 \
  --out_json "${LOG_DIR}/eval_best.json"

echo "=== [3/3] Deployment export (policy_infer.pt / policy.onnx / policy_weights.h) ==="
"${PYTHON}" -m rapidwm_wheelleg.export \
  --ckpt "${CKPT}" \
  --out_dir "${LOG_DIR}/exported"

echo "=== Done! To extract the single-model unlock timeline: ==="
echo "${PYTHON} tools/extract_unlock_timeline.py --log_dir ${LOG_DIR}"
