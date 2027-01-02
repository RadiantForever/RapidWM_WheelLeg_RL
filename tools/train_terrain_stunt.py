#!/usr/bin/env python3
"""地形感知闭环 WorldModel-BPTT 地形特技训练与 CPU MuJoCo 仿真验证脚本。

支持以下基于华南虎轮腿（有云台/无云台）的仿真地形特技场景：
  1. `nogimbal_gap_flyramp_front360`：无云台华南虎（19.28 kg）冲 17° 飞坡跨 60 cm 凹坑 + 空中前空翻 360° 稳落右台；
  2. `nogimbal_flyramp_front360`：无云台华南虎（19.28 kg）冲 18.4° 飞坡腾空后前空翻 360° 落地站住；
  3. `gimbal_step40_yaw180`：有云台华南虎（23.30 kg）直跳 40 cm 台阶 + 空中水平转体 180° 稳站台面；
  4. `gimbal_step40_yaw360`：有云台华南虎（23.30 kg）预旋直跳 40 cm 台阶 + 空中水平转体 360° 稳站台面。

技术栈集成：
  - 精确弹道物理 + 闭环静平衡位姿表生成 50 Hz 闭链参考轨迹；
  - 地形感知半隐式世界模型（9 点局部高度探针）+ 16 步 BPTT + SO(3) 无万向节锁姿态误差 + 底盘离地势垒；
  - 动态滑窗 EMA（ema_window=0.077）+ Critic 多尺度远期前瞻（+10/+20/+40 帧 = 0.2/0.4/0.8 s）+ 51-bin HL-Gauss TwinCritic；
  - 确定性 CPU MuJoCo 从 t=0 静止出发仿真验证 + MP4 录制。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import replace

import mujoco
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rapidwm_wheelleg.assets import compile_robot_xml
from rapidwm_wheelleg.command import CommandLib
from rapidwm_wheelleg.config import load_robot_config, load_task_config
from rapidwm_wheelleg.diff_fk import DiffFK
from rapidwm_wheelleg.env_cpu import CpuWheelEnv
from rapidwm_wheelleg.mdp import UniversalMDP, XiLayout, flatten_state, invariant_features, unflatten_state
from rapidwm_wheelleg.networks import POLICY_ARCHS, Policy, TwinCritic, WorldModel
from rapidwm_wheelleg.optim import MuonAdam
from rapidwm_wheelleg.robot import ResetPoseTable, RobotTopology, calibrate_reset_table
from rapidwm_wheelleg.rotations import mat_to_6d, mv3, quat_to_mat
from rapidwm_wheelleg.terrain import ArenaTerrain, RampSlope, StepPlateau, plateaus_to_xml_snippet

GRAVITY = 9.81
_STUNT_PROBES_9 = (
    (-0.35, 0.0), (-0.15, 0.0), (0.0, 0.0), (0.15, 0.0),
    (0.35, 0.0), (0.55, 0.0), (0.80, 0.0), (0.20, 0.18), (0.20, -0.18),
)


def _rot_angle_sq(R1: torch.Tensor, R2: torch.Tensor) -> torch.Tensor:
    tr = (R1 * R2).sum(dim=(-1, -2)).clamp(-1.0 + 1e-6, 3.0)
    cos_a = ((tr - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    return torch.acos(cos_a).pow(2)


def _euler_zyx_to_quat_np(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dtype=np.float32)


def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, float(u)))
    return u * u * (3.0 - 2.0 * u)


def _interp_q_from_table(table: ResetPoseTable, target_h: float) -> np.ndarray:
    hs = np.asarray(table.heights, dtype=np.float64)
    h = float(np.clip(target_h, hs[0], hs[-1]))
    idx = int(np.searchsorted(hs, h))
    if idx <= 0:
        return table.q_table[0].astype(np.float32).copy()
    if idx >= len(hs):
        return table.q_table[-1].astype(np.float32).copy()
    f = (h - hs[idx - 1]) / max(hs[idx] - hs[idx - 1], 1e-6)
    return ((1.0 - f) * table.q_table[idx - 1] + f * table.q_table[idx]).astype(np.float32)


def build_stunt_scene(stunt_name: str, device: torch.device) -> tuple[str, tuple[StepPlateau, ...], tuple[RampSlope, ...], ArenaTerrain]:
    """返回 (默认机器人ID, plateaus, ramps, ArenaTerrain)。"""
    if stunt_name == "nogimbal_gap_flyramp_front360":
        # 17° 跨坑飞坡场景（与主 arena y=40.0 完全一致）：
        # 左侧蓝色高台 h=0.20m -> 橙色飞坡 0.20->0.55m（双侧灰色护栏）-> 60cm 深坑 -> 右侧蓝色高台 h=0.20m
        deck_h = 0.20
        ramp_rise = 0.35
        ramp_l = 1.15
        rail_h = deck_h + ramp_rise + 0.01
        pit_w = 0.60
        x_land0 = ramp_l + pit_w  # 1.75 m
        plateaus = (
            StepPlateau("fly_a_approach", -1.50, 0.0, 1.50, 1.20, deck_h, "0.28 0.52 0.74 1"),
            StepPlateau("fly_a_land", x_land0 + 2.00, 0.0, 2.00, 1.20, deck_h, "0.28 0.52 0.74 1"),
            StepPlateau("fly_a_rail_L", 0.5 * ramp_l, 0.49, 0.5 * ramp_l, 0.06, rail_h, "0.52 0.56 0.62 1"),
            StepPlateau("fly_a_rail_R", 0.5 * ramp_l, -0.49, 0.5 * ramp_l, 0.06, rail_h, "0.52 0.56 0.62 1"),
        )
        ramps = (
            RampSlope("fly_a_ramp", 0.00, ramp_l, 0.0, 0.43, deck_h, deck_h + ramp_rise, "0.86 0.50 0.18 1"),
        )
        terr = ArenaTerrain(plateaus, device=device, ramps=ramps, probe_offsets=_STUNT_PROBES_9, terrain_mode="stunt_gap_ramp")
        return "wheelbipe_v14_2_nogimbal", plateaus, ramps, terr

    if stunt_name == "nogimbal_flyramp_front360":
        # 18.4° 飞坡：x ∈ [-1.50, 0.00], z: 0.00 -> 0.50 m，坡后开阔平地着陆区
        ramps = (
            RampSlope("stunt_fly_ramp", -1.50, 0.00, 0.0, 1.40, 0.0, 0.50, "0.86 0.50 0.18 1", thickness=0.08),
        )
        # 坡底支撑方体避免从侧后方穿模（x ∈ [-0.30, 0.00] 处坡面高 0.40~0.50 m，支撑顶面 0.34 m 严格低于斜面 >=6 cm）
        plateaus = (
            StepPlateau("stunt_ramp_base", -0.15, 0.0, 0.15, 1.40, 0.34, "0.35 0.42 0.52 1"),
        )
        terr = ArenaTerrain(plateaus, device=device, ramps=ramps, probe_offsets=_STUNT_PROBES_9, terrain_mode="stunt_ramp")
        return "wheelbipe_v14_2_nogimbal", plateaus, ramps, terr

    if stunt_name in ("gimbal_step40_yaw180", "gimbal_step40_yaw360"):
        # 单级 40 cm 垂直高台：x ∈ [0.00, 4.00], y ∈ [-2.2, 2.2], h = 0.40 m
        plateaus = (
            StepPlateau("stunt_step40", 2.00, 0.0, 2.00, 2.20, 0.40, "0.22 0.48 0.78 1"),
        )
        ramps: tuple[RampSlope, ...] = ()
        terr = ArenaTerrain(plateaus, device=device, ramps=ramps, probe_offsets=_STUNT_PROBES_9, terrain_mode="stunt_step40")
        return "wheelbipe_v14_2", plateaus, ramps, terr

    raise ValueError(f"Unknown stunt_name: {stunt_name}")


def generate_ballistic_ref(
    stunt_name: str,
    robot_cfg,
    topo: RobotTopology,
    table: ResetPoseTable,
    base_mj: mujoco.MjModel,
    dt: float = 0.02,
) -> dict[str, np.ndarray]:
    """生成严格满足真实重力抛物线、地形净空与 6 闭环静平衡位姿的 50 Hz 参考轨迹。"""
    z_s = float(table.z_stand)
    h_crouch = float(table.heights[1])      # 深蹲蓄力高度 (~0.21 m)
    h_ext = float(table.heights[-2])        # 起跳伸展高度 (~0.39 m)
    h_tuck = float(table.heights[0])        # 空中极限收腿 (~0.20 m)
    wr = float(robot_cfg.wheel_radius)

    rp_list: list[np.ndarray] = []
    rq_list: list[np.ndarray] = []
    q_list: list[np.ndarray] = []

    if stunt_name == "nogimbal_gap_flyramp_front360":
        # 17° 跨坑飞坡 360° 前空翻：
        # 阶段 0: 左侧蓝色高台 (h=0.20m) 静立准备 (10 帧 = 0.20 s)
        # 阶段 1: 左侧高台加速至坡脚 x: -1.65 -> 0.00 (30 帧 = 0.60 s)
        # 阶段 2: 沿 16.93° 橙色飞坡冲刺上坡 x: 0.00 -> 1.15, hg: 0.20 -> 0.55 m (26 帧 = 0.52 s)，末段下蹲蹬伸离坡
        # 阶段 3: 跨越 60 cm 深坑（x: 1.15 -> 1.75）腾空抛物线 + 完整前空翻 360° -> 落于右侧蓝色高台 (h=0.20m, x≈2.55m)
        # 阶段 4: 右侧蓝色高台落地缓冲减速稳站 (55 帧 = 1.10 s)
        deck_h = 0.20
        ramp_rise = 0.35
        ramp_l = 1.15
        ramp_ang = math.atan2(ramp_rise, ramp_l)

        x_start = -1.65
        for _ in range(10):
            rp_list.append(np.array([x_start, 0.0, deck_h + z_s], dtype=np.float32))
            rq_list.append(_euler_zyx_to_quat_np(0.0, 0.0, 0.0))
            q_list.append(_interp_q_from_table(table, z_s))

        n1 = 30
        for k in range(1, n1 + 1):
            u = k / n1
            x = x_start + (0.00 - x_start) * (u ** 1.45)
            rp_list.append(np.array([x, 0.0, deck_h + z_s], dtype=np.float32))
            pit = -ramp_ang * _smoothstep((u - 0.78) / 0.22)
            rq_list.append(_euler_zyx_to_quat_np(0.0, pit, 0.0))
            q_list.append(_interp_q_from_table(table, z_s))

        n2 = 26
        for k in range(1, n2 + 1):
            u = k / n2
            x = ramp_l * u
            hg = deck_h + ramp_rise * u
            if u < 0.50:
                h_leg = z_s
            elif u < 0.80:
                h_leg = z_s + (h_crouch - z_s) * _smoothstep((u - 0.50) / 0.30)
            else:
                h_leg = h_crouch + (h_ext - h_crouch) * _smoothstep((u - 0.80) / 0.20)
            pit = -ramp_ang + (ramp_ang + 0.25) * _smoothstep((u - 0.82) / 0.18)
            rp_list.append(np.array([x, 0.0, hg + h_leg], dtype=np.float32))
            rq_list.append(_euler_zyx_to_quat_np(0.0, pit, 0.0))
            q_list.append(_interp_q_from_table(table, h_leg))

        x0_air = ramp_l
        z0_air = deck_h + ramp_rise + h_ext
        z_land = deck_h + z_s - 0.015
        vx_air = 2.20
        vz_air = 2.75
        t_air = (vz_air + math.sqrt(vz_air * vz_air + 2.0 * GRAVITY * (z0_air - z_land))) / GRAVITY
        n3 = max(26, int(round(t_air / dt)))
        pit_start = 0.35
        pit_end = 2.0 * math.pi
        for k in range(1, n3 + 1):
            t = k * dt
            u = k / n3
            x = x0_air + vx_air * t
            z = max(z_land, z0_air + vz_air * t - 0.5 * GRAVITY * t * t)
            # 在空中前 82% 滞空段即转完 360° 回正，留出最后 ~0.12 s 伸腿双轮垂直稳落（避免 270° 前倾翻转）
            u_flip = min(1.0, u / 0.82)
            pit = pit_start + (pit_end - pit_start) * (0.25 * u_flip + 0.75 * _smoothstep(u_flip))
            if u < 0.16:
                h_leg = h_ext + (h_tuck - h_ext) * _smoothstep(u / 0.16)
            elif u < 0.65:
                h_leg = h_tuck
            else:
                h_leg = h_tuck + (z_s + 0.05 - h_tuck) * _smoothstep((u - 0.65) / 0.35)
            rp_list.append(np.array([x, 0.0, z], dtype=np.float32))
            rq_list.append(_euler_zyx_to_quat_np(0.0, pit, 0.0))
            q_list.append(_interp_q_from_table(table, h_leg))

        x_land = rp_list[-1][0]
        h_land_min = max(h_crouch + 0.07, 0.275)
        n4 = 55
        for k in range(1, n4 + 1):
            u = k / n4
            x = x_land + 0.55 * (1.0 - math.exp(-5.0 * u))
            if u < 0.18:
                h_leg = (z_land - deck_h) + (h_land_min - (z_land - deck_h)) * _smoothstep(u / 0.18)
            elif u < 0.42:
                h_leg = h_land_min + (z_s - h_land_min) * _smoothstep((u - 0.18) / 0.24)
            else:
                h_leg = z_s
            rp_list.append(np.array([x, 0.0, deck_h + h_leg], dtype=np.float32))
            rq_list.append(_euler_zyx_to_quat_np(0.0, 0.0, 0.0))
            q_list.append(_interp_q_from_table(table, h_leg))

    elif stunt_name == "nogimbal_flyramp_front360":
        # 阶段 0: 平地静立准备 (10 帧 = 0.20 s)
        # 阶段 1: 平地加速至坡脚 x: -2.75 -> -1.50 (32 帧 = 0.64 s, vx: 0 -> 2.65 m/s)
        # 阶段 2: 沿 18.43° 飞坡冲刺上坡 x: -1.50 -> -0.04 (29 帧 = 0.58 s)，末段下蹲蓄力后猛蹬起跳
        # 阶段 3: 腾空抛物线 + 前空翻 360° (34 帧 = 0.68 s): z0=0.50+z_s, vz=2.45 m/s, vx=2.30 m/s -> 落于 z=z_s
        # 阶段 4: 落地缓冲减速稳站 (55 帧 = 1.10 s)
        ramp_ang = math.atan2(0.50, 1.50)  # +0.3218 rad; 上坡车头抬起 pitch = -ramp_ang

        # 阶段 0
        x_start = -2.75
        for _ in range(10):
            rp_list.append(np.array([x_start, 0.0, z_s], dtype=np.float32))
            rq_list.append(_euler_zyx_to_quat_np(0.0, 0.0, 0.0))
            q_list.append(_interp_q_from_table(table, z_s))

        # 阶段 1: 平地匀加速到 2.65 m/s
        n1 = 32
        for k in range(1, n1 + 1):
            u = k / n1
            s = u * u * (2.0 - u) if u < 0.5 else u  # 平滑加速
            x = x_start + (-1.50 - x_start) * (u ** 1.45)
            rp_list.append(np.array([x, 0.0, z_s], dtype=np.float32))
            pit = -ramp_ang * _smoothstep((u - 0.80) / 0.20)
            rq_list.append(_euler_zyx_to_quat_np(0.0, pit, 0.0))
            q_list.append(_interp_q_from_table(table, z_s))

        # 阶段 2: 沿坡上冲 x: -1.50 -> 0.00，末段下蹲蓄力再快速蹬伸起跳
        n2 = 29
        for k in range(1, n2 + 1):
            u = k / n2
            x = -1.50 + 1.50 * u
            hg = 0.50 * u
            if u < 0.55:
                h_leg = z_s
            elif u < 0.82:
                h_leg = z_s + (h_crouch - z_s) * _smoothstep((u - 0.55) / 0.27)
            else:
                h_leg = h_crouch + (h_ext - h_crouch) * _smoothstep((u - 0.82) / 0.18)
            # 离坡前 0.08s 开始前倾产生正向俯仰角动量
            pit = -ramp_ang + (ramp_ang + 0.25) * _smoothstep((u - 0.84) / 0.16)
            rp_list.append(np.array([x, 0.0, hg + h_leg], dtype=np.float32))
            rq_list.append(_euler_zyx_to_quat_np(0.0, pit, 0.0))
            q_list.append(_interp_q_from_table(table, h_leg))

        # 阶段 3: 严格重力抛物线 + 前空翻 360° (pitch: +0.25 -> +2π)
        x0_air = 0.0
        z0_air = 0.50 + h_ext
        z_land = z_s - 0.02
        vx_air = 2.25
        vz_air = 2.40
        # 精确求解落回 z_land 所需空中时长
        t_air = (vz_air + math.sqrt(vz_air * vz_air + 2.0 * GRAVITY * (z0_air - z_land))) / GRAVITY
        n3 = max(24, int(round(t_air / dt)))
        pit_start = 0.25
        pit_end = 2.0 * math.pi  # 完整前空翻 360° 回正 (0 rad mod 2π)
        for k in range(1, n3 + 1):
            t = k * dt
            u = k / n3
            x = x0_air + vx_air * t
            z = z0_air + vz_air * t - 0.5 * GRAVITY * t * t
            z = max(z, z_land)
            # 空中匀速+平滑起止前空翻，中段紧收腿降低 Iyy，落地前提前伸腿接震（防后连杆触地）
            pit = pit_start + (pit_end - pit_start) * (0.20 * u + 0.80 * _smoothstep(u))
            if u < 0.22:
                h_leg = h_ext + (h_tuck - h_ext) * _smoothstep(u / 0.22)
            elif u < 0.70:
                h_leg = h_tuck
            else:
                h_leg = h_tuck + (z_s + 0.03 - h_tuck) * _smoothstep((u - 0.70) / 0.30)
            rp_list.append(np.array([x, 0.0, z], dtype=np.float32))
            rq_list.append(_euler_zyx_to_quat_np(0.0, pit, 0.0))
            q_list.append(_interp_q_from_table(table, h_leg))

        # 阶段 4: 落地稳健缓冲（保持 >=0.27 m 净空防连杆触地）刹车并稳站 1.10 s
        x_land = rp_list[-1][0]
        h_land_min = max(h_crouch + 0.06, 0.270)
        n4 = 55
        for k in range(1, n4 + 1):
            u = k / n4
            # 前 0.40s 指数减速滑行停稳
            x = x_land + 0.55 * (1.0 - math.exp(-5.0 * u))
            if u < 0.18:
                h_leg = z_land + (h_land_min - z_land) * _smoothstep(u / 0.18)
            elif u < 0.42:
                h_leg = h_land_min + (z_s - h_land_min) * _smoothstep((u - 0.18) / 0.24)
            else:
                h_leg = z_s
            rp_list.append(np.array([x, 0.0, h_leg], dtype=np.float32))
            rq_list.append(_euler_zyx_to_quat_np(0.0, 0.0, 0.0))
            q_list.append(_interp_q_from_table(table, h_leg))

    elif stunt_name in ("gimbal_step40_yaw180", "gimbal_step40_yaw360"):
        is_360 = stunt_name == "gimbal_step40_yaw360"
        target_yaw = 2.0 * math.pi if is_360 else math.pi

        # 阶段 0: 平地静立 (10 帧 = 0.20 s)
        x_start = -1.55 if is_360 else -1.25
        for _ in range(10):
            rp_list.append(np.array([x_start, 0.0, z_s], dtype=np.float32))
            rq_list.append(_euler_zyx_to_quat_np(0.0, 0.0, 0.0))
            q_list.append(_interp_q_from_table(table, z_s))

        # 阶段 1: 直线加速助跑（轮子沿 +X 无侧滑建起前向速度）+ 在 x=-0.42 m 处深蹲蓄力并甩尾起跳
        # 几何关键：从 x=-0.42 m 以 vx=1.85 m/s、vz=2.80 m/s 起跳，过 x=0 棱边时 (t=0.227s) z=0.773 m（收腿轮底净空 ~0.55 m，
        # 高出 0.40 m 台面 15 cm），落地时抵达 x=+0.38 m 深入台面 38 cm，避免刮棱或滑落
        x_launch = -0.42
        n1 = 40 if is_360 else 36
        yaw_launch = math.radians(45.0) if is_360 else math.radians(22.0)
        for k in range(1, n1 + 1):
            u = k / n1
            x = x_start + (x_launch - x_start) * (u ** 1.30)
            # 前 72% 直线助跑避免非完整轮侧滑，最后 28%（~0.20 s）随蓄力蹬伸顺势甩起偏航角动量
            yaw = yaw_launch * (_smoothstep((u - 0.72) / 0.28) ** 1.4)
            if u < 0.52:
                h_leg = z_s
            elif u < 0.82:
                h_leg = z_s + (h_tuck - z_s) * _smoothstep((u - 0.52) / 0.30)
            else:
                h_leg = h_tuck + (h_ext - h_tuck) * _smoothstep((u - 0.82) / 0.18)
            rp_list.append(np.array([x, 0.0, h_leg], dtype=np.float32))
            rq_list.append(_euler_zyx_to_quat_np(0.0, 0.0, yaw))
            q_list.append(_interp_q_from_table(table, h_leg))

        # 阶段 2: 腾空抛物线跃上 40 cm 台阶 + 空中完成剩余水平转体
        z0_air = h_ext
        z_land = 0.40 + z_s - 0.01
        vz_air = 2.80
        disc = max(0.01, vz_air * vz_air - 2.0 * GRAVITY * (z_land - z0_air))
        t_air = (vz_air + math.sqrt(disc)) / GRAVITY  # ~0.43 s
        n2 = max(21, int(round(t_air / dt)))
        vx_air = 1.85
        yaw_land = math.radians(335.0) if is_360 else math.radians(172.0)
        for k in range(1, n2 + 1):
            t = k * dt
            u = k / n2
            x = x_launch + vx_air * t
            z = z0_air + vz_air * t - 0.5 * GRAVITY * t * t
            z = max(z, z_land if x > 0.05 else z0_air)
            yaw = yaw_launch + (yaw_land - yaw_launch) * u
            # 离地立刻紧收腿确保过 x=0 棱边时轮底高出 0.40 m 台面 15+ cm，过棱后提前伸腿稳接
            if u < 0.24:
                h_leg = h_ext + (h_tuck - h_ext) * _smoothstep(u / 0.24)
            elif u < 0.68:
                h_leg = h_tuck
            else:
                h_leg = h_tuck + (z_s + 0.02 - h_tuck) * _smoothstep((u - 0.68) / 0.32)
            rp_list.append(np.array([x, 0.0, z], dtype=np.float32))
            rq_list.append(_euler_zyx_to_quat_np(0.0, 0.0, yaw))
            q_list.append(_interp_q_from_table(table, h_leg))

        # 阶段 3: 40 cm 台面稳落、刹停水平速度和偏航角速度并稳站 1.10 s
        x_land = rp_list[-1][0]
        h_land_min = max(h_crouch + 0.06, 0.265)
        n3 = 55
        for k in range(1, n3 + 1):
            u = k / n3
            x = x_land + 0.30 * (1.0 - math.exp(-6.0 * u))
            yaw = yaw_land + (target_yaw - yaw_land) * _smoothstep(u / 0.28)
            if u < 0.16:
                h_leg = (z_s - 0.02) + (h_land_min - (z_s - 0.02)) * _smoothstep(u / 0.16)
            elif u < 0.40:
                h_leg = h_land_min + (z_s - h_land_min) * _smoothstep((u - 0.16) / 0.24)
            else:
                h_leg = z_s
            rp_list.append(np.array([x, 0.0, 0.40 + h_leg], dtype=np.float32))
            rq_list.append(_euler_zyx_to_quat_np(0.0, 0.0, yaw))
            q_list.append(_interp_q_from_table(table, h_leg))

    rp = np.stack(rp_list, axis=0)
    rq = np.stack(rq_list, axis=0)
    # 保持四元数连续性，防止数值差分跳号
    for t in range(1, len(rq)):
        if float(np.dot(rq[t - 1], rq[t])) < 0.0:
            rq[t] = -rq[t]
    q_ref = np.stack(q_list, axis=0)
    T = rp.shape[0]

    # 数值差分计算线速度 rv、世界角速度 rw 与关节速度 qd_ref
    rv = np.zeros_like(rp)
    rv[1:-1] = (rp[2:] - rp[:-2]) / (2.0 * dt)
    rv[-1] = 0.0

    R_all = quat_to_mat(torch.tensor(rq)).numpy()
    rw = np.zeros((T, 3), dtype=np.float32)
    for t in range(T - 1):
        dR = R_all[t + 1] @ R_all[t].T
        tr = float(np.clip(np.trace(dR), -1.0, 3.0))
        ang = math.acos(max(-1.0, min(1.0, 0.5 * (tr - 1.0))))
        if ang > 1e-6:
            s = ang / (2.0 * math.sin(ang))
            rw[t] = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]], dtype=np.float32) * (s / dt)
    rw[-1] = 0.0

    qd_ref = np.zeros_like(q_ref)
    qd_ref[1:-1] = (q_ref[2:] - q_ref[:-2]) / (2.0 * dt)
    i_lw = topo.joint_names.index("left_wheel_joint")
    i_rw = topo.joint_names.index("right_wheel_joint")
    q_ref[:, i_lw] = 0.0
    q_ref[:, i_rw] = 0.0
    # 地面行驶段用 v_fwd / wheel_radius 填充参考轮速
    for t in range(T):
        v_fwd = float(np.dot(R_all[t, :, 0], rv[t]))
        qd_ref[t, i_lw] = np.clip(v_fwd / max(wr, 1e-3), -55.0, 55.0)
        qd_ref[t, i_rw] = np.clip(v_fwd / max(wr, 1e-3), -55.0, 55.0)

    # 通过真实 MjModel 计算每帧参考车轮相对机身坐标 w_body_ref
    d_fk = mujoco.MjData(base_mj)
    lw_b = base_mj.body("left_wheel_link").id
    rw_b = base_mj.body("right_wheel_link").id
    w_body_ref = np.zeros((T, 2, 3), dtype=np.float32)
    for t in range(T):
        d_fk.qpos[0:3] = [0.0, 0.0, 1.5]
        d_fk.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        for ji, qa in enumerate(topo.qpos_adr):
            d_fk.qpos[qa] = float(q_ref[t, ji])
        mujoco.mj_forward(base_mj, d_fk)
        w_body_ref[t, 0] = (d_fk.xpos[lw_b] - d_fk.xpos[1]).astype(np.float32)
        w_body_ref[t, 1] = (d_fk.xpos[rw_b] - d_fk.xpos[1]).astype(np.float32)

    return {"rp": rp, "rq": rq, "rv": rv, "rw": rw, "q": q_ref, "qd": qd_ref, "w_body": w_body_ref}


class TerrainStuntLib:
    def __init__(self, ref: dict[str, np.ndarray], act_leg_idx: tuple[int, ...], device: torch.device):
        self.device = device
        self.T = int(ref["rp"].shape[0])
        self.rp = torch.tensor(ref["rp"], dtype=torch.float32, device=device)
        self.rq = torch.tensor(ref["rq"], dtype=torch.float32, device=device)
        self.rR = quat_to_mat(self.rq)
        self.rv = torch.tensor(ref["rv"], dtype=torch.float32, device=device)
        self.rw = torch.tensor(ref["rw"], dtype=torch.float32, device=device)
        self.q = torch.tensor(ref["q"], dtype=torch.float32, device=device)
        self.qd = torch.tensor(ref["qd"], dtype=torch.float32, device=device)
        self.q_leg = self.q[:, list(act_leg_idx)]
        self.w_body = torch.tensor(ref["w_body"], dtype=torch.float32, device=device)
        self.phase = torch.linspace(0.0, 1.0, self.T, dtype=torch.float32, device=device)

        Rt = self.rR.transpose(-1, -2)
        self.rv_b = mv3(Rt, self.rv)
        self.rw_b = mv3(Rt, self.rw)
        # 目标特征含世界 x/z 位置、6D 姿态、机体系线/角速度、腿角与相位
        self.frame_feat = torch.cat(
            (self.rp[:, 0:1], self.rp[:, 2:3], mat_to_6d(self.rR), self.rv_b, self.rw_b, self.q_leg, self.phase.unsqueeze(-1)),
            dim=-1,
        )
        self.feat_dim = int(self.frame_feat.shape[-1])

    def goal(self, f: torch.Tensor, K: int = 5) -> torch.Tensor:
        fut = (f.unsqueeze(-1) + torch.arange(1, K + 1, device=self.device)).clamp(0, self.T - 1)
        return self.frame_feat[fut].reshape(f.shape[0], -1)

    def critic_ahead_goal(self, f: torch.Tensor, offsets: tuple[int, ...] = (10, 20, 40)) -> torch.Tensor:
        fut = torch.stack([(f + off).clamp(0, self.T - 1) for off in offsets], dim=-1)
        return self.frame_feat[fut].reshape(f.shape[0], -1)


class TerrainStuntBuffer:
    def __init__(self, cap: int, num_envs: int, state_dim: int, obs_dim: int, act_dim: int, xi_dim: int, hist: int, dev: torch.device):
        self.cap, self.N, self.dev = int(cap), int(num_envs), dev
        self.s = torch.zeros(cap, num_envs, state_dim, device=dev)
        self.s1 = torch.zeros(cap, num_envs, state_dim, device=dev)
        self.ring = torch.zeros(cap, num_envs, hist, obs_dim, device=dev)
        self.a = torch.zeros(cap, num_envs, act_dim, device=dev)
        self.a_prev = torch.zeros(cap, num_envs, act_dim, device=dev)
        self.xi = torch.zeros(cap, num_envs, xi_dim, device=dev)
        self.f = torch.zeros(cap, num_envs, dtype=torch.long, device=dev)
        self.done = torch.zeros(cap, num_envs, dtype=torch.bool, device=dev)
        self.ptr = 0
        self.size = 0

    def add(self, s, s1, ring, a, a_prev, xi, f, done) -> None:
        i = self.ptr
        self.s[i].copy_(s)
        self.s1[i].copy_(s1)
        self.ring[i].copy_(ring)
        self.a[i].copy_(a)
        self.a_prev[i].copy_(a_prev)
        self.xi[i].copy_(xi)
        self.f[i].copy_(f)
        self.done[i].copy_(done)
        self.ptr = (i + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample_windows(self, batch: int, win: int) -> dict[str, torch.Tensor]:
        valid = self.size - win
        off = torch.randint(0, max(1, valid), (batch,), device=self.dev)
        oldest = (self.ptr - self.size) % self.cap
        t0 = (oldest + off) % self.cap
        ts = (t0.unsqueeze(-1) + torch.arange(win, device=self.dev).unsqueeze(0)) % self.cap
        env = torch.randint(0, self.N, (batch,), device=self.dev).unsqueeze(-1).expand_as(ts)
        d = self.done[ts, env]
        prev_d = torch.cat((torch.zeros(batch, 1, dtype=torch.bool, device=self.dev), d[:, :-1]), dim=1)
        mask = (prev_d.cumsum(dim=1) == 0).float()
        return {
            "s": self.s[ts, env], "s1": self.s1[ts, env], "a": self.a[ts, env],
            "a_prev": self.a_prev[ts, env], "xi": self.xi[ts, env], "mask": mask,
        }

    def sample_states(self, batch: int) -> dict[str, torch.Tensor]:
        t = torch.randint(0, self.size, (batch,), device=self.dev)
        e = torch.randint(0, self.N, (batch,), device=self.dev)
        return {
            "s": self.s[t, e], "ring": self.ring[t, e], "a_prev": self.a_prev[t, e],
            "xi": self.xi[t, e], "f": self.f[t, e],
        }


class TerrainStuntMDP:
    def __init__(
        self,
        robot_cfg,
        topo: RobotTopology,
        diff_fk: DiffFK,
        motion: TerrainStuntLib,
        terrain: ArenaTerrain,
        q_default_leg: np.ndarray,
        device: torch.device,
        critic_ahead: tuple[int, ...] = (10, 20, 40),
        hold_smooth: float = 1.0,
    ):
        self.robot_cfg = robot_cfg
        self.topo = topo
        self.diff_fk = diff_fk.to(device)
        self.motion = motion
        self.terrain = terrain
        self.dev = device
        self.hold_smooth = float(hold_smooth)
        self.nj = topo.nj
        self.na = topo.na
        self.control_dt = float(robot_cfg.sim.control_dt)
        self.critic_ahead = critic_ahead
        self.act_leg_idx = torch.tensor(topo.act_leg_idx, dtype=torch.long, device=device)
        self.act_wheel_idx = torch.tensor(topo.act_wheel_idx, dtype=torch.long, device=device)
        self.q_default_leg = torch.tensor(q_default_leg, dtype=torch.float32, device=device)
        leg_ps = [robot_cfg.leg_act.for_joint(topo.joint_names[ji]) for ji in topo.act_leg_idx]
        self.leg_act_scale = torch.tensor([max(float(p["action_scale"]), 1e-4) for p in leg_ps], dtype=torch.float32, device=device)
        self.n_leg = topo.n_leg
        self.q_lo = torch.tensor(topo.q_lo, dtype=torch.float32, device=device)
        self.q_hi = torch.tensor(topo.q_hi, dtype=torch.float32, device=device)
        self.pos_mask = torch.tensor([0.0 if w else 1.0 for w in topo.is_wheel], dtype=torch.float32, device=device)
        self.qd_max = torch.full((self.nj,), 90.0, dtype=torch.float32, device=device)
        self.chassis_pts = torch.tensor(topo.chassis_bottom_pts, dtype=torch.float32, device=device)

        # Actor 观测（本体 + 相对参考姿态 6D + 相对参考位移 3D，零特权地面高程泄露）
        self.obs_dim = 2 * topo.n_leg + topo.n_wheel + 6 + topo.na + 6 + 3
        self.inv_dim = 13 + 2 * topo.nj + terrain.feat_dim
        self.xi_dim = 8 if robot_cfg.spring.kind != "none" else 7
        self.critic_extra_dim = 3 + 6 + 3 + 3 + self.xi_dim + 1 + len(critic_ahead) * motion.feat_dim
        self.max_step_reward = 7.0 * self.control_dt

        n_l, n_w = topo.n_leg, topo.n_wheel
        self.obs_noise = torch.cat([
            torch.full((n_l,), 0.010, device=device),
            torch.full((n_l,), 0.20, device=device),
            torch.full((n_w,), 0.35, device=device),
            torch.full((3,), 0.10, device=device),
            torch.full((3,), 0.025, device=device),
            torch.zeros(self.na + 9, device=device),
        ])

    def ref_action_skip(self, f: torch.Tensor) -> torch.Tensor:
        """参考动作残差跳连（仅作用于腿部位置通道，车轮速度通道保持 0 基线）。"""
        f_next = (f + 1).clamp(0, self.motion.T - 1)
        a_leg = (self.motion.q_leg[f_next] - self.q_default_leg) / self.leg_act_scale
        out = torch.zeros(f.shape[0], self.na, dtype=torch.float32, device=self.dev)
        out[:, : self.n_leg] = a_leg
        return out

    def sanitize(self, S):
        p, R, v, w, q, qd = S
        p = torch.stack((p[..., 0], p[..., 1], p[..., 2].clamp(0.03, 2.80)), dim=-1)
        v = v.clamp(-14.0, 14.0)
        w = w.clamp(-28.0, 28.0)
        q = torch.clamp(q, self.q_lo, self.q_hi) * self.pos_mask
        qd = torch.clamp(qd, -self.qd_max, self.qd_max)
        return (p, R, v, w, q, qd)

    def chassis_clearance(self, p: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
        pts_w = p.unsqueeze(-2) + torch.einsum("...ij,kj->...ki", R, self.chassis_pts)
        h_pt = self.terrain.ground_height(pts_w[..., 0], pts_w[..., 1])
        return (pts_w[..., 2] - h_pt).min(dim=-1).values

    def obs(self, S, a_prev: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        p, R, _, w, q, qd = S
        Rt = R.transpose(-1, -2)
        q_leg = q[..., self.act_leg_idx] - self.q_default_leg
        qd_leg = qd[..., self.act_leg_idx]
        qd_wheel = qd[..., self.act_wheel_idx]
        w_b = mv3(Rt, w)
        g_b = -R[..., 2, :]
        fi = f.clamp(0, self.motion.T - 1)
        R_ref = self.motion.rR[fi]
        p_ref = self.motion.rp[fi]
        rel_R6 = mat_to_6d(Rt @ R_ref)
        rel_p_b = mv3(Rt, p_ref - p).clamp(-2.0, 2.0)
        return torch.cat((q_leg, qd_leg, qd_wheel, w_b, g_b, a_prev, rel_R6, rel_p_b), dim=-1)

    def add_noise(self, o: torch.Tensor) -> torch.Tensor:
        return o + (2.0 * torch.rand_like(o) - 1.0) * self.obs_noise

    def critic_features(self, S, f: torch.Tensor, xi_n: torch.Tensor) -> torch.Tensor:
        p, R, v, w, _, _ = S
        fi = f.clamp(0, self.motion.T - 1)
        rp, rR, rv, rw = self.motion.rp[fi], self.motion.rR[fi], self.motion.rv[fi], self.motion.rw[fi]
        c_ahead = self.motion.critic_ahead_goal(fi, self.critic_ahead)
        return torch.cat(
            (
                invariant_features(S, self.terrain),
                p - rp,
                mat_to_6d(R.transpose(-1, -2) @ rR),
                v - rv,
                w - rw,
                xi_n,
                self.motion.phase[fi].unsqueeze(-1),
                c_ahead,
            ),
            dim=-1,
        )

    def termination(self, S, f: torch.Tensor) -> torch.Tensor:
        p, R, v, _, q, qd = S
        fi = f.clamp(0, self.motion.T - 1)
        rp, rR = self.motion.rp[fi], self.motion.rR[fi]
        pos_err = (p - rp).norm(dim=-1)
        ori_err = _rot_angle_sq(R, rR).sqrt()
        h_rel = p[..., 2] - self.terrain.ground_height(p[..., 0], p[..., 1])
        ch_low = h_rel < 0.125
        far = (pos_err > 0.70) | (ori_err > 1.45)
        bad = ~torch.isfinite(q).all(dim=-1) | ~torch.isfinite(qd).all(dim=-1) | (v.norm(dim=-1) > 13.0)
        return ch_low | far | bad

    def soft_termination(self, S, f: torch.Tensor) -> torch.Tensor:
        p, R = S[0], S[1]
        fi = f.clamp(0, self.motion.T - 1)
        rp, rR = self.motion.rp[fi], self.motion.rR[fi]
        pos_err = (p - rp).norm(dim=-1)
        ori_err = _rot_angle_sq(R, rR).sqrt()
        h_rel = p[..., 2] - self.terrain.ground_height(p[..., 0], p[..., 1])
        s_low = torch.sigmoid((0.140 - h_rel) / 0.015)
        s_pos = torch.sigmoid((pos_err - 0.58) / 0.06)
        s_ori = torch.sigmoid((ori_err - 1.25) / 0.14)
        return 1.0 - (1.0 - s_low) * (1.0 - s_pos) * (1.0 - s_ori)

    def reward(self, S, f: torch.Tensor, a: torch.Tensor, a_prev: torch.Tensor, include_term: bool = True) -> torch.Tensor:
        p, R, v, w, q, qd = S
        fi = f.clamp(0, self.motion.T - 1)
        rp, rR, rv, rw = self.motion.rp[fi], self.motion.rR[fi], self.motion.rv[fi], self.motion.rw[fi]
        q_leg_ref = self.motion.q_leg[fi]
        wb_ref = self.motion.w_body[fi]

        e_p = (p - rp).pow(2).sum(dim=-1)
        e_z = (p[..., 2] - rp[..., 2]).pow(2)
        e_o = _rot_angle_sq(R, rR)
        e_v = (v - rv).pow(2).sum(dim=-1)
        e_w = (w - rw).pow(2).sum(dim=-1)

        Rt = R.transpose(-1, -2)
        w_xpos, _ = self.diff_fk(p, R, q)
        w_body = mv3(Rt.unsqueeze(-3), w_xpos - p.unsqueeze(-2))
        e_wb = (w_body - wb_ref).pow(2).sum(dim=-1).mean(dim=-1)
        e_ql = (q[..., self.act_leg_idx] - q_leg_ref).pow(2).mean(dim=-1)

        r_track = (
            1.6 * torch.exp(-e_p / (0.18 ** 2))
            + 0.8 * torch.exp(-e_z / (0.10 ** 2))
            + 1.8 * torch.exp(-e_o / (0.42 ** 2))
            + 1.0 * torch.exp(-e_o / (0.16 ** 2))
            + 0.8 * torch.exp(-e_v / (1.5 ** 2))
            + 1.0 * torch.exp(-e_w / (3.0 ** 2))
            + 0.9 * torch.exp(-e_wb / (0.10 ** 2))
            + 0.5 * torch.exp(-e_ql / (0.38 ** 2))
        )
        # 底盘离地势垒（防止磕 40 cm 台阶棱边或空翻擦地）
        ch_clr = self.chassis_clearance(p, R)
        r_ch = -1.8 * torch.nn.functional.softplus(0.045 - ch_clr, beta=60.0).clamp(max=0.35)
        da = (a - a_prev).pow(2).mean(dim=-1)
        r_reg = -0.025 * da + r_ch
        if self.hold_smooth > 0.0:
            # 起跳前静站与落地稳停段（参考线/角速度趋零）：强力抑制高频腿部抖动与轮速蠕动，不影响空中爆发
            is_hold = ((rv.norm(dim=-1) < 0.08) & (rw.norm(dim=-1) < 0.15)).to(da.dtype)
            da_leg = (a[..., : self.n_leg] - a_prev[..., : self.n_leg]).pow(2).mean(dim=-1)
            qd_leg = qd[..., self.act_leg_idx].clamp(-20.0, 20.0)
            qd_whl = qd[..., self.act_wheel_idx].clamp(-65.0, 65.0)
            r_reg = r_reg - self.hold_smooth * is_hold * (
                3.50 * da_leg + 0.16 * qd_leg.pow(2).mean(dim=-1) + 0.012 * qd_whl.pow(2).mean(dim=-1)
            )
        tot = r_track + r_reg
        if include_term:
            tot = tot - 12.0 * self.termination(S, f).to(tot.dtype)
        return tot * self.control_dt


def _train_and_eval(args: argparse.Namespace) -> dict:
    dev = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    amp_dtype = torch.bfloat16 if dev.type == "cuda" else None

    default_robot, plateaus, ramps, terrain = build_stunt_scene(args.stunt, dev)
    robot_id = args.robot or default_robot
    robot_cfg = load_robot_config(robot_id)
    task_cfg = load_task_config("flat")

    flat_xml = compile_robot_xml(robot_cfg)
    base_mj = mujoco.MjModel.from_xml_path(flat_xml)
    topo = RobotTopology.from_mj_model(base_mj, robot_cfg)
    table = calibrate_reset_table(base_mj, robot_cfg, topo)

    terr_snippet = plateaus_to_xml_snippet(plateaus, ramps)
    arena_xml = compile_robot_xml(robot_cfg, extra_worldbody_xml=terr_snippet, extra_tag=f"stunt_{args.stunt}")

    print(f"[TerrainStunt] stunt={args.stunt} robot={robot_cfg.id} (mass={base_mj.body_mass[1:].sum():.2f} kg, z_stand={table.z_stand:.3f} m)", flush=True)
    ref_np = generate_ballistic_ref(args.stunt, robot_cfg, topo, table, base_mj, dt=robot_cfg.sim.control_dt)
    motion = TerrainStuntLib(ref_np, topo.act_leg_idx, dev)
    diff_fk = DiffFK.from_mj_model(base_mj, topo, device=dev)
    s_mdp = TerrainStuntMDP(robot_cfg, topo, diff_fk, motion, terrain, table.q_default_leg, dev, hold_smooth=float(getattr(args, "hold_smooth", 1.0)))

    dummy_cmd = CommandLib.fixed([[0.0, 0.0, 0.0, table.z_stand]], device=dev, frames=motion.T + 10)
    dummy_mdp = UniversalMDP(robot_cfg, task_cfg, topo, diff_fk, dummy_cmd, table.q_default_leg, table.z_stand, device=dev, terrain=terrain)

    from rapidwm_wheelleg.env_warp import WarpWheelEnv

    dr_stunt = replace(robot_cfg.dr, push_vel_xy=0.0, push_ang_xy=0.0, delay_substeps=(0, 1)) if not args.full_dr else robot_cfg.dr
    cfg_stunt = replace(robot_cfg, dr=dr_stunt)
    env = WarpWheelEnv(
        num_envs=args.num_envs,
        robot_cfg=cfg_stunt,
        xml_path=arena_xml,
        topo=topo,
        reset_table=table,
        cmd=dummy_cmd,
        mdp=dummy_mdp,
        device=dev,
        randomize=not args.no_dr,
        use_cuda_graph=True,
        terrain=terrain,
        step_spawn_prob=0.0,
    )
    xi_lay = XiLayout(cfg_stunt.dr, has_spring=(robot_cfg.spring.kind != "none"), spring_bias_range=robot_cfg.spring.bias_range, device=dev)

    hist, K = 6, 5
    goal_dim = K * motion.feat_dim
    wm = WorldModel(
        nj=topo.nj, na=topo.na, xi_dim=s_mdp.xi_dim, hidden=(512, 512, 512),
        dt=robot_cfg.sim.control_dt, pos_mask=s_mdp.pos_mask, terrain_feat_dim=terrain.feat_dim,
    ).to(dev)
    pi = Policy(s_mdp.obs_dim, goal_dim, s_mdp.na, hist=hist, **POLICY_ARCHS["standard"]).to(dev)
    pi_ema = Policy(s_mdp.obs_dim, goal_dim, s_mdp.na, hist=hist, **POLICY_ARCHS["standard"]).to(dev)
    pi_ema.load_state_dict(pi.state_dict())
    cri = TwinCritic(
        s_mdp.inv_dim + s_mdp.critic_extra_dim,
        hidden=(512, 256),
        smoothness=0.0,
        num_channels=1,
        dist_bins=51,
        channel_bounds=((-2.0, 14.0),),
    ).to(dev)

    os.makedirs(args.log_dir, exist_ok=True)
    if args.eval_only:
        ck = torch.load(args.eval_only, map_location="cpu", weights_only=False)
        pi_ema.load_state_dict(ck.get("pi_ema", ck["pi"]))
        eval_res = _eval_cpu_terrain_stunt(
            pi_ema.to("cpu").eval(), args.stunt, robot_cfg, arena_xml, plateaus, ramps, base_mj, topo, table, ref_np,
            hist=hist, K=K, render_mp4=args.render_mp4, pi_ref_skip=bool(ck.get("pi_ref_skip", args.pi_ref_skip)),
        )
        print(json.dumps(eval_res, indent=2, ensure_ascii=False), flush=True)
        return eval_res

    if args.resume:
        ck_r = torch.load(args.resume, map_location=dev, weights_only=False)
        sd_pi = ck_r["pi"] if "pi" in ck_r else ck_r["pi_ema"]
        sd_ema = ck_r["pi_ema"] if "pi_ema" in ck_r else ck_r["pi"]
        pi.load_state_dict(sd_pi)
        pi_ema.load_state_dict(sd_ema)
        if "wm" in ck_r:
            wm.load_state_dict(ck_r["wm"])
        if "cri" in ck_r:
            cri.load_state_dict(ck_r["cri"])
        print(f"[TerrainStunt] resumed from {args.resume} (wm={'wm' in ck_r}, cri={'cri' in ck_r})", flush=True)

    # 仅对纯张量 Policy 启用 torch.compile，避免 tuple 状态 S + ArenaTerrain 在 wm.step 中触发 Dynamo 反复图断裂
    wm_step_fn = lambda S, a, ap, xn: wm.step(S, a, ap, xn, amp_dtype=amp_dtype, terrain=terrain)
    pi_fn = torch.compile(pi) if (not args.no_compile and hasattr(torch, "compile")) else pi
    cri_val_fn = cri.actor_value
    cri_loss_fn = cri.loss

    opt_wm = MuonAdam(wm, [wm.net], lr=args.lr, weight_decay=0.1)
    opt_pi = MuonAdam(pi, [pi.enc, pi.dec], lr=args.lr * 1.30, weight_decay=0.1)
    opt_cr = MuonAdam(cri, [cri.net, cri.net2], lr=args.lr, weight_decay=0.0)
    use_ref_skip = bool(args.pi_ref_skip)

    buf = TerrainStuntBuffer(240, args.num_envs, 13 + 2 * topo.nj, s_mdp.obs_dim, s_mdp.na, s_mdp.xi_dim, hist, dev)

    N = args.num_envs
    f_cur = torch.zeros(N, dtype=torch.long, device=dev)
    a_prev = torch.zeros(N, s_mdp.na, device=dev)
    obs_ring = torch.zeros(N, hist, s_mdp.obs_dim, device=dev)

    def _reset_mask(mask: torch.Tensor) -> None:
        if not mask.any():
            return
        idx = mask.nonzero(as_tuple=False).squeeze(-1)
        n_idx = idx.shape[0]
        from_zero = torch.rand(n_idx, device=dev) < 0.35
        max_f0 = max(1, motion.T - 30)
        f0 = torch.where(from_zero, torch.zeros(n_idx, dtype=torch.long, device=dev), torch.randint(0, max_f0, (n_idx,), device=dev))
        f_cur[idx] = f0
        a_prev[idx] = 0.0
        # 机体系角速度传给 qvel[3:6]
        rR_f = motion.rR[f_cur]
        rw_body = mv3(rR_f.transpose(-1, -2), motion.rw[f_cur])
        env._apply_masked_reset_to_sim(
            mask, motion.rp[f_cur], motion.rq[f_cur], motion.rv[f_cur], rw_body, motion.q[f_cur], motion.qd[f_cur]
        )
        env.a_prev[idx] = 0.0
        env.a_prev2[idx] = 0.0
        if env.max_delay > 0:
            env._act_ring[idx] = 0.0
        S_r = env.state()
        o_r = s_mdp.obs(S_r, a_prev, f_cur)
        obs_ring[idx] = o_r[idx].unsqueeze(1).expand(-1, hist, -1)

    _reset_mask(torch.ones(N, dtype=torch.bool, device=dev))

    # 预热回放缓冲并初始化 RunningNorm（热启动 --resume 时用已收敛策略采样，避免随机探索动作干扰已学世界模型）
    with torch.no_grad():
        for _ in range(36):
            S0 = env.state()
            xi_n = xi_lay.normalize(env.xi)
            if args.resume:
                g_w = motion.goal(f_cur, K)
                with torch.autocast("cuda", dtype=amp_dtype):
                    act_w = pi_ema(obs_ring, g_w).float()
                if use_ref_skip:
                    act_w = act_w + s_mdp.ref_action_skip(f_cur)
                act = torch.clamp(act_w + 0.03 * torch.randn_like(act_w), -robot_cfg.commands.action_clip, robot_cfg.commands.action_clip)
            else:
                act = 0.12 * torch.randn(N, s_mdp.na, device=dev)
            step_out = env.step_core(act)
            f_next = (f_cur + 1).clamp(max=motion.T - 1)
            S1 = env.state()
            if not args.resume:
                wm.in_norm.update(wm.inputs(S0, act, a_prev, xi_n, terrain=terrain))
                wm.out_norm.update(wm.targets(S0, S1))
                wm.inc_norm.update(wm.increments(S0, S1))
                cri.norm.update(s_mdp.critic_features(S1, f_next, xi_n))
            done = s_mdp.termination(S1, f_next) | step_out["contact_hit"] | (f_next >= motion.T - 1)
            buf.add(flatten_state(S0), flatten_state(S1), obs_ring, act, a_prev, xi_n, f_cur, done)
            a_prev = act
            f_cur = f_next
            o1 = s_mdp.obs(S1, a_prev, f_cur)
            obs_ring = torch.cat((obs_ring[:, 1:], o1.unsqueeze(1)), dim=1)
            _reset_mask(done)

    H = 16
    t_start = time.perf_counter()
    best_eval = None
    best_ckpt = os.path.join(args.log_dir, "stunt_best.pt")

    for it in range(1, args.iterations + 1):
        with torch.no_grad():
            for _ in range(args.env_steps):
                S0 = env.state()
                xi_n = xi_lay.normalize(env.xi)
                g = motion.goal(f_cur, K)
                with torch.autocast("cuda", dtype=amp_dtype):
                    act_mu = pi(obs_ring, g).float()
                if use_ref_skip:
                    act_mu = act_mu + s_mdp.ref_action_skip(f_cur)
                noise_std = 0.08 * max(0.18, 1.0 - it / float(args.iterations))
                act = torch.clamp(act_mu + noise_std * torch.randn_like(act_mu), -robot_cfg.commands.action_clip, robot_cfg.commands.action_clip)
                step_out = env.step_core(act)
                f_next = (f_cur + 1).clamp(max=motion.T - 1)
                S1 = env.state()
                wm.in_norm.update(wm.inputs(S0, act, a_prev, xi_n, terrain=terrain))
                wm.out_norm.update(wm.targets(S0, S1))
                wm.inc_norm.update(wm.increments(S0, S1))
                cri.norm.update(s_mdp.critic_features(S1, f_next, xi_n))
                done = s_mdp.termination(S1, f_next) | step_out["contact_hit"] | (f_next >= motion.T - 1)
                buf.add(flatten_state(S0), flatten_state(S1), obs_ring, act, a_prev, xi_n, f_cur, done)
                a_prev = act
                f_cur = f_next
                o1 = s_mdp.add_noise(s_mdp.obs(S1, a_prev, f_cur))
                obs_ring = torch.cat((obs_ring[:, 1:], o1.unsqueeze(1)), dim=1)
                _reset_mask(done)

        wm_loss_val = 0.0
        for _ in range(args.wm_updates):
            sl = buf.sample_windows(args.wm_batch, args.wm_win)
            S_hat = unflatten_state(sl["s"][:, 0], topo.nj)
            loss_wm = torch.zeros((), device=dev)
            inv_std = 1.0 / wm.inc_norm.std().clamp(min=1e-4)
            for k in range(args.wm_win):
                S_hat = wm_step_fn(S_hat, sl["a"][:, k], sl["a_prev"][:, k], sl["xi"][:, k])
                S_gt = unflatten_state(sl["s1"][:, k], topo.nj)
                err = wm.state_error(S_hat, S_gt) * inv_std
                m_v = sl["mask"][:, k]
                loss_wm = loss_wm + (err.pow(2).mean(dim=-1) * m_v).sum() / m_v.sum().clamp(min=1.0)
            loss_wm = loss_wm / float(args.wm_win)
            opt_wm.zero_grad(set_to_none=True)
            loss_wm.backward()
            torch.nn.utils.clip_grad_norm_(wm.parameters(), 2.0)
            opt_wm.step()
            wm_loss_val = float(loss_wm.item())

        if it <= (10 if args.resume else 40):
            continue

        st0 = buf.sample_states(512)
        S_im = unflatten_state(st0["s"], topo.nj)
        ring_im = st0["ring"]
        a_im_prev = st0["a_prev"]
        xi_im = st0["xi"]
        f_im = st0["f"]

        for p_m in wm.parameters():
            p_m.requires_grad_(False)
        for p_m in cri.parameters():
            p_m.requires_grad_(False)

        rew_seq, surv_seq, v_seq, cf_seq = [], [], [], []
        surv = torch.ones(512, device=dev)
        for k in range(H):
            g_im = motion.goal(f_im, K)
            with torch.autocast("cuda", dtype=amp_dtype):
                act_raw = pi_fn(ring_im, g_im).float()
            if use_ref_skip:
                act_raw = act_raw + s_mdp.ref_action_skip(f_im)
            act_im = torch.clamp(act_raw, -robot_cfg.commands.action_clip, robot_cfg.commands.action_clip)
            S_im = s_mdp.sanitize(wm_step_fn(S_im, act_im, a_im_prev, xi_im))
            f_im = (f_im + 1).clamp(max=motion.T - 1)
            r_k = s_mdp.reward(S_im, f_im, act_im, a_im_prev, include_term=False)
            sterm = s_mdp.soft_termination(S_im, f_im)
            surv = surv * (1.0 - sterm)
            rew_seq.append(r_k - 1.5 * sterm * s_mdp.max_step_reward)
            surv_seq.append(surv)
            cf_k = s_mdp.critic_features(S_im, f_im, xi_im)
            cf_seq.append(cf_k.detach())
            v_seq.append(cri_val_fn(cf_k, amp_dtype=amp_dtype))
            a_im_prev = act_im
            o_next = s_mdp.obs(S_im, a_im_prev, f_im)
            ring_im = torch.cat((ring_im[:, 1:], o_next.unsqueeze(1)), dim=1)

        ret = v_seq[-1]
        gamma, lam = 0.99, 0.95
        for k in range(H - 1, -1, -1):
            nxt_v = v_seq[k] if k == H - 1 else (1.0 - lam) * v_seq[k] + lam * ret
            ret = rew_seq[k] + gamma * surv_seq[k] * nxt_v
        loss_pi = -ret.mean()

        opt_pi.zero_grad(set_to_none=True)
        loss_pi.backward()
        torch.nn.utils.clip_grad_norm_(pi.parameters(), 2.0)
        opt_pi.step()

        for p_m in wm.parameters():
            p_m.requires_grad_(True)
        for p_m in cri.parameters():
            p_m.requires_grad_(True)

        # 动态滑窗 EMA (ema_window=0.077)
        t_pi = max(1, it - 40)
        step_rate = min(1.0 / (0.077 * float(t_pi)), 1.0)
        decay = max(0.0, min(0.992, 1.0 - step_rate))
        with torch.no_grad():
            for pe, p_src in zip(pi_ema.parameters(), pi.parameters()):
                pe.mul_(decay).add_(p_src, alpha=1.0 - decay)
            for be, b_src in zip(pi_ema.buffers(), pi.buffers()):
                be.copy_(b_src)

        with torch.no_grad():
            rews_t = torch.stack([r.detach().float() for r in rew_seq], dim=0)
            surv_t = torch.stack([s.detach().float() for s in surv_seq], dim=0)
            cfs_t = torch.stack(cf_seq, dim=0)
            vs_t = torch.stack([v.detach().float() for v in v_seq], dim=0)
            targets = torch.zeros_like(vs_t)
            G_t = vs_t[-1]
            for k in range(H - 1, -1, -1):
                G_t = rews_t[k] + gamma * surv_t[k] * ((1.0 - lam) * vs_t[k] + lam * G_t)
                targets[k] = G_t
            flat_cf = cfs_t.reshape(-1, cfs_t.shape[-1])
            flat_tg = targets.reshape(-1)

        for _ in range(1):
            loss_cr = cri_loss_fn(flat_cf, flat_tg, amp_dtype=amp_dtype)
            opt_cr.zero_grad(set_to_none=True)
            loss_cr.backward()
            torch.nn.utils.clip_grad_norm_(cri.parameters(), 2.0)
            opt_cr.step()

        if it % 150 == 0 or it == args.iterations:
            el = time.perf_counter() - t_start
            print(
                f"  [{args.stunt}] iter={it:4d}/{args.iterations} t={el:5.1f}s wm={wm_loss_val:.4f} "
                f"imag_ret={float(ret.mean().item()):+.3f} surv={float(surv_seq[-1].mean().item()):.3f}",
                flush=True,
            )
            # 周期性确定性 CPU 仿真评测，保留最优检查点
            if it >= (150 if args.resume else 450):
                pi_cpu = Policy(s_mdp.obs_dim, goal_dim, s_mdp.na, hist=hist, **POLICY_ARCHS["standard"])
                pi_cpu.load_state_dict({k: v.detach().cpu() for k, v in pi_ema.state_dict().items()})
                pi_cpu.eval()
                ev = _eval_cpu_terrain_stunt(
                    pi_cpu, args.stunt, robot_cfg, arena_xml, plateaus, ramps, base_mj, topo, table, ref_np,
                    hist=hist, K=K, render_mp4=None, pi_ref_skip=use_ref_skip,
                )
                print(
                    f"    [CPU CHECK @{it}] pass={ev['stunt_passed']} nw={ev['non_wheel_contact_frames']} "
                    f"pitch={ev['cum_pitch_deg']}° yaw={ev['cum_yaw_deg']}° max_z={ev['max_z_m']}m "
                    f"end_hg={ev['end_hg_m']}m end_tilt={ev['end_tilt_deg']}° ori_err={ev['mean_ori_err_deg']}°",
                    flush=True,
                )
                # 优先选择真正完成目标特技（上台/空翻达标）且非轮触地最少的检查点
                task_bonus = 0.0
                if args.stunt == "nogimbal_flyramp_front360" and ev["cum_pitch_deg"] >= 325.0 and ev["end_tilt_deg"] < 23.0:
                    task_bonus = 300.0
                elif "step40" in args.stunt and ev["end_hg_m"] >= 0.39 and ev["end_tilt_deg"] < 28.0:
                    task_bonus = 300.0
                score = (1000.0 if ev["stunt_passed"] else 0.0) + task_bonus - 4.0 * ev["non_wheel_contact_frames"] - ev["mean_ori_err_deg"] - 40.0 * ev["mean_pos_err_m"]
                if best_eval is None or score > best_eval[0]:
                    best_eval = (score, it, ev)
                    torch.save({
                        "pi_ema": pi_cpu.state_dict(), "pi": {k: v.detach().cpu() for k, v in pi.state_dict().items()},
                        "wm": {k: v.detach().cpu() for k, v in wm.state_dict().items()},
                        "cri": {k: v.detach().cpu() for k, v in cri.state_dict().items()},
                        "iter": it, "stunt": args.stunt, "robot": robot_cfg.id, "pi_ref_skip": use_ref_skip,
                    }, best_ckpt)

    ckpt_last = os.path.join(args.log_dir, "stunt_last.pt")
    torch.save({
        "pi_ema": pi_ema.state_dict(), "pi": pi.state_dict(), "wm": wm.state_dict(), "cri": cri.state_dict(),
        "stunt": args.stunt, "robot": robot_cfg.id, "pi_ref_skip": use_ref_skip,
    }, ckpt_last)

    # 用最佳快照跑最终验证并录制验证视频
    use_ck = best_ckpt if os.path.exists(best_ckpt) else ckpt_last
    ck_load = torch.load(use_ck, map_location="cpu", weights_only=False)
    pi_final = Policy(s_mdp.obs_dim, goal_dim, s_mdp.na, hist=hist, **POLICY_ARCHS["standard"])
    pi_final.load_state_dict(ck_load["pi_ema"])
    pi_final.eval()

    eval_res = _eval_cpu_terrain_stunt(
        pi_final, args.stunt, robot_cfg, arena_xml, plateaus, ramps, base_mj, topo, table, ref_np,
        hist=hist, K=K, render_mp4=args.render_mp4, pi_ref_skip=use_ref_skip,
    )
    eval_res["train_s"] = round(time.perf_counter() - t_start, 2)
    eval_res["best_iter"] = int(ck_load.get("iter", args.iterations))
    eval_res["ckpt"] = use_ck
    with open(os.path.join(args.log_dir, "stunt_eval.json"), "w", encoding="utf-8") as fh:
        json.dump(eval_res, fh, indent=2, ensure_ascii=False)
    print(f"\n=== 华南虎全闭环 CPU MuJoCo 地形特技最终验证 ({args.stunt}) ===", flush=True)
    print(json.dumps(eval_res, indent=2, ensure_ascii=False), flush=True)
    return eval_res


@torch.no_grad()
def _eval_cpu_terrain_stunt(
    pi: Policy,
    stunt_name: str,
    robot_cfg,
    arena_xml: str,
    plateaus: tuple[StepPlateau, ...],
    ramps: tuple[RampSlope, ...],
    base_mj: mujoco.MjModel,
    topo: RobotTopology,
    table: ResetPoseTable,
    ref_np: dict[str, np.ndarray],
    hist: int = 6,
    K: int = 5,
    render_mp4: str | None = None,
    pi_ref_skip: bool = False,
) -> dict:
    dev = torch.device("cpu")
    terrain_cpu = ArenaTerrain(plateaus, device=dev, ramps=ramps, probe_offsets=_STUNT_PROBES_9, terrain_mode="stunt_eval")
    motion = TerrainStuntLib(ref_np, topo.act_leg_idx, dev)
    diff_fk = DiffFK.from_mj_model(base_mj, topo, device=dev)
    s_mdp = TerrainStuntMDP(robot_cfg, topo, diff_fk, motion, terrain_cpu, table.q_default_leg, dev)
    dummy_cmd = CommandLib.fixed([[0.0, 0.0, 0.0, table.z_stand]], device=dev, frames=motion.T + 10)
    dummy_mdp = UniversalMDP(robot_cfg, load_task_config("flat"), topo, diff_fk, dummy_cmd, table.q_default_leg, table.z_stand, device=dev, terrain=terrain_cpu)
    env = CpuWheelEnv(
        num_envs=1, robot_cfg=robot_cfg, xml_path=arena_xml, topo=topo, reset_table=table,
        cmd=dummy_cmd, mdp=dummy_mdp, device=dev, eval_mode=True, randomize=False, terrain=terrain_cpu,
    )
    env._apply_masked_reset_to_sim(
        torch.ones(1, dtype=torch.bool),
        motion.rp[0:1], motion.rq[0:1], torch.zeros(1, 3), torch.zeros(1, 3),
        motion.q[0:1], torch.zeros(1, topo.nj),
    )
    f_cur = torch.zeros(1, dtype=torch.long)
    a_prev = torch.zeros(1, topo.na)
    o0 = s_mdp.obs(env.state(), a_prev, f_cur)
    obs_ring = o0.unsqueeze(1).repeat(1, hist, 1)

    leg_aids = list(topo.leg_act_ids)
    whl_aids = list(topo.wheel_act_ids)
    leg_dofs = [int(topo.qvel_adr[ji]) for ji in topo.act_leg_idx]
    whl_dofs = [int(topo.qvel_adr[ji]) for ji in topo.act_wheel_idx]

    max_z, max_clr = 0.0, 0.0
    cum_pitch_rad, cum_yaw_rad, cum_roll_rad = 0.0, 0.0, 0.0
    nw_hits = 0
    peak_leg_tau = peak_whl_tau = peak_leg_vel = peak_whl_vel = 0.0
    ori_errs, pos_errs = [], []

    frames = []
    renderer = None
    cam = None
    if render_mp4:
        terr_snippet = plateaus_to_xml_snippet(plateaus, ramps)
        lights = (
            '<light name="key_light" pos="2.5 -3.5 4.5" dir="-0.4 0.6 -1" diffuse="0.98 0.98 0.98" specular="0.3 0.3 0.3" castshadow="true"/>'
            '<light name="fill_light" pos="-2.5 3.5 3.8" dir="0.4 -0.6 -1" diffuse="0.65 0.68 0.74" specular="0.1 0.1 0.1" castshadow="false"/>'
        )
        render_xml = compile_robot_xml(robot_cfg, extra_worldbody_xml=lights + "\n" + terr_snippet, extra_tag=f"stunt_lit_{stunt_name}")
        m_vis = mujoco.MjModel.from_xml_path(render_xml)
        m_vis.vis.headlight.ambient[:] = [0.50, 0.50, 0.54]
        m_vis.vis.headlight.diffuse[:] = [0.72, 0.72, 0.72]
        m_vis.vis.rgba.fog[:] = [0.85, 0.89, 0.95, 1.0]
        d_vis = mujoco.MjData(m_vis)
        renderer = mujoco.Renderer(m_vis, height=480, width=854)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = topo.root_body_id
        cam.distance = 2.55 if "flyramp" in stunt_name else 2.15
        cam.elevation = -13.0
        cam.azimuth = 108.0 if "flyramp" in stunt_name else 124.0

    for _ in range(motion.T - 1):
        g = motion.goal(f_cur, K)
        act_raw = pi(obs_ring, g)
        if pi_ref_skip:
            act_raw = act_raw + s_mdp.ref_action_skip(f_cur)
        act = torch.clamp(act_raw, -robot_cfg.commands.action_clip, robot_cfg.commands.action_clip)
        env.step_core(act)
        f_cur = (f_cur + 1).clamp(max=motion.T - 1)
        a_prev = act
        S = env.state()
        p, R, _, w, q, _ = S
        o1 = s_mdp.obs(S, a_prev, f_cur)
        obs_ring = torch.cat((obs_ring[:, 1:], o1.unsqueeze(1)), dim=1)

        d = env.datas[0]
        peak_leg_tau = max(peak_leg_tau, float(np.max(np.abs(d.actuator_force[leg_aids]))))
        peak_whl_tau = max(peak_whl_tau, float(np.max(np.abs(d.actuator_force[whl_aids]))))
        peak_leg_vel = max(peak_leg_vel, float(np.max(np.abs(d.qvel[leg_dofs]))))
        peak_whl_vel = max(peak_whl_vel, float(np.max(np.abs(d.qvel[whl_dofs]))))

        w_b = mv3(R.transpose(-1, -2), w)[0]
        cum_roll_rad += float(w_b[0].item()) * robot_cfg.sim.control_dt
        cum_pitch_rad += float(w_b[1].item()) * robot_cfg.sim.control_dt
        cum_yaw_rad += float(w_b[2].item()) * robot_cfg.sim.control_dt

        w_xpos, _ = diff_fk(p, R, q)
        w_hg = terrain_cpu.ground_height(w_xpos[..., 0], w_xpos[..., 1])
        clr = max(0.0, float((w_xpos[0, :, 2] - w_hg[0]).min().item()) - robot_cfg.wheel_radius)
        max_clr = max(max_clr, clr)
        max_z = max(max_z, float(p[0, 2].item()))

        ori_errs.append(float(_rot_angle_sq(R, motion.rR[f_cur]).sqrt().item()))
        pos_errs.append(float((p - motion.rp[f_cur]).norm().item()))

        for ci in range(d.ncon):
            c = d.contact[ci]
            b1 = mujoco.mj_id2name(env.base_m, mujoco.mjtObj.mjOBJ_BODY, env.base_m.geom_bodyid[c.geom1]) or ""
            b2 = mujoco.mj_id2name(env.base_m, mujoco.mjtObj.mjOBJ_BODY, env.base_m.geom_bodyid[c.geom2]) or ""
            if "wheel" not in b1.lower() and "wheel" not in b2.lower():
                nw_hits += 1
                break

        if renderer is not None:
            d_vis.qpos[:] = d.qpos[:]
            mujoco.mj_forward(m_vis, d_vis)
            renderer.update_scene(d_vis, camera=cam)
            frames.append(renderer.render().copy())

    S_end = env.state()
    end_p = S_end[0][0]
    end_hg = float(terrain_cpu.ground_height(end_p[0:1], end_p[1:2]).item())
    end_up_z = float(S_end[1][0, 2, 2].item())
    end_z = float(end_p[2].item())
    end_tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, end_up_z))))
    cum_pitch_deg = math.degrees(cum_pitch_rad)
    cum_yaw_deg = math.degrees(cum_yaw_rad)

    upright_ok = (end_up_z >= 0.92) and ((end_z - end_hg) >= 0.21) and (nw_hits == 0)
    if stunt_name == "nogimbal_gap_flyramp_front360":
        stunt_passed = upright_ok and (cum_pitch_deg >= 325.0) and (end_hg >= 0.19) and (float(end_p[0].item()) >= 1.85)
    elif stunt_name == "nogimbal_flyramp_front360":
        stunt_passed = upright_ok and (cum_pitch_deg >= 325.0) and (float(end_p[0].item()) >= 0.60)
    elif stunt_name == "gimbal_step40_yaw180":
        stunt_passed = upright_ok and (end_hg >= 0.39) and (abs(cum_yaw_deg) >= 155.0)
    else:  # 40 cm 台阶跳 + 空中水平转体 360°（gimbal_step40_yaw360）
        stunt_passed = upright_ok and (end_hg >= 0.39) and (abs(cum_yaw_deg) >= 325.0)

    if renderer is not None and frames:
        os.makedirs(os.path.dirname(os.path.abspath(render_mp4)), exist_ok=True)
        h_f, w_f = frames[0].shape[:2]
        proc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{w_f}x{h_f}", "-r", "50", "-i", "-",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-movflags", "+faststart",
                render_mp4,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        assert proc.stdin is not None
        for fr in frames:
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
        proc.wait()
        renderer.close()

    return {
        "stunt": stunt_name,
        "robot": robot_cfg.id,
        "frames": motion.T,
        "stunt_passed": bool(stunt_passed),
        "landed_upright_zero_scrape": bool(upright_ok),
        "non_wheel_contact_frames": int(nw_hits),
        "cum_pitch_deg": round(cum_pitch_deg, 1),
        "cum_yaw_deg": round(cum_yaw_deg, 1),
        "cum_roll_deg": round(math.degrees(cum_roll_rad), 1),
        "max_z_m": round(max_z, 3),
        "max_wheel_clear_m": round(max_clr, 3),
        "end_x_m": round(float(end_p[0].item()), 3),
        "end_hg_m": round(end_hg, 3),
        "end_z_m": round(end_z, 3),
        "end_tilt_deg": round(end_tilt_deg, 1),
        "mean_pos_err_m": round(float(np.mean(pos_errs)), 3),
        "mean_ori_err_deg": round(math.degrees(float(np.mean(ori_errs))), 1),
        "peak_leg_tau_nm": round(peak_leg_tau, 2),
        "limit_leg_tau_nm": float(robot_cfg.leg_act.tau_max),
        "peak_leg_vel_rads": round(peak_leg_vel, 2),
        "limit_leg_vel_rads": float(robot_cfg.leg_act.vel_max),
        "peak_whl_tau_nm": round(peak_whl_tau, 2),
        "limit_whl_tau_nm": float(robot_cfg.wheel_act.tau_max),
        "peak_whl_vel_rads": round(peak_whl_vel, 2),
        "limit_whl_vel_rads": float(robot_cfg.wheel_act.vel_max),
        "video": render_mp4,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stunt", required=True, choices=["nogimbal_flyramp_front360", "nogimbal_gap_flyramp_front360", "gimbal_step40_yaw180", "gimbal_step40_yaw360"])
    ap.add_argument("--robot", default=None)
    ap.add_argument("--num_envs", type=int, default=512)
    ap.add_argument("--iterations", type=int, default=1200)
    ap.add_argument("--lr", type=float, default=7e-4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no_dr", action="store_true")
    ap.add_argument("--full_dr", action="store_true")
    ap.add_argument("--no_compile", action="store_true")
    ap.add_argument("--pi_ref_skip", action="store_true", help="Enable leg reference residual skip connection")
    ap.add_argument("--hold_smooth", type=float, default=1.0, help="Post-landing & pre-jump hold smoothness/damping scale")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--env_steps", type=int, default=1)
    ap.add_argument("--wm_updates", type=int, default=1)
    ap.add_argument("--wm_batch", type=int, default=768)
    ap.add_argument("--wm_win", type=int, default=6)
    ap.add_argument("--eval_only", default=None)
    ap.add_argument("--log_dir", required=True)
    ap.add_argument("--render_mp4", default=None)
    args = ap.parse_args()
    _train_and_eval(args)


if __name__ == "__main__":
    main()
