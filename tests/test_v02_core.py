"""v0.2 核心加速与稳定性组件单元测试（FlatAdam / LossSpikeGuard / BoostCosine / Policy 批量编码 / 4 通道 HL-Gauss TwinCritic / --deploy_dr / 26 项评测含 40 cm 直跳）。"""

from __future__ import annotations

import os

import mujoco
import torch
import torch.nn as nn

from rapidwm_wheelleg.assets import compile_robot_xml
from rapidwm_wheelleg.command import CommandLib
from rapidwm_wheelleg.config import load_robot_config, load_task_config
from rapidwm_wheelleg.diff_fk import DiffFK
from rapidwm_wheelleg.env_cpu import CpuWheelEnv
from rapidwm_wheelleg.eval import build_all_in_one_eval_suite
from rapidwm_wheelleg.mdp import UniversalMDP, XiLayout
from rapidwm_wheelleg.networks import Policy, TwinCritic
from rapidwm_wheelleg.optim import BoostCosineSchedule, FlatAdam, LossSpikeGuard, MuonAdam
from rapidwm_wheelleg.robot import RobotTopology, calibrate_reset_table
from rapidwm_wheelleg.symmetry import WheelLegMirror
from rapidwm_wheelleg.terrain import ArenaTerrain


def test_flat_adam_ok_gate_and_state_dict():
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 4))
    opt = FlatAdam(m.parameters(), lr=1e-2)
    x = torch.randn(16, 8)
    w0 = m[0].weight.detach().clone()

    # ok=False 时权重必须纹丝不动
    m(x).pow(2).mean().backward()
    opt.step(ok=torch.tensor(False))
    assert torch.allclose(m[0].weight, w0)

    # ok=True 时正常更新，且支持 state_dict 往返
    opt.zero_grad()
    m(x).pow(2).mean().backward()
    opt.step(ok=torch.tensor(True))
    assert not torch.allclose(m[0].weight, w0)

    sd = opt.state_dict()
    opt2 = FlatAdam(m.parameters(), lr=5e-3)
    opt2.load_state_dict(sd)
    assert torch.allclose(opt2.lr_t, opt.lr_t)
    assert int(opt2.step_t.item()) == int(opt.step_t.item())


def test_loss_spike_guard_and_end_early_schedule():
    guard = LossSpikeGuard(mult=5.0, warmup=5, device="cpu")
    for _ in range(8):
        ok = guard.check_and_update(torch.tensor(1.0), torch.tensor(0.5))
        assert bool(ok.item())
    # 超过 5× EMA 必须拦截，但正常值放行
    assert not bool(guard.check_and_update(torch.tensor(10.0), torch.tensor(0.5)).item())
    assert not bool(guard.check_and_update(torch.tensor(float("nan")), torch.tensor(0.5)).item())
    assert bool(guard.check_and_update(torch.tensor(1.2), torch.tensor(0.5)).item())

    sched = BoostCosineSchedule(base_lr=1e-3, total_iters=1500, boost_factor=1.6, boost_hold=200, lr_floor=0.05, end_early=120)
    lr_at_1380 = sched.lr_at(1380)
    lr_at_1500 = sched.lr_at(1500)
    assert abs(lr_at_1380 - 1e-3 * 0.05) < 1e-8
    assert abs(lr_at_1500 - 1e-3 * 0.05) < 1e-8


def test_policy_encode_batch_matches_forward_symmetric():
    torch.manual_seed(1)
    cfg = load_robot_config("wheelbipe_v14_2")
    xml = compile_robot_xml(cfg)
    mj = mujoco.MjModel.from_xml_path(xml)
    topo = RobotTopology.from_mj_model(mj, cfg)
    rt = calibrate_reset_table(mj, cfg, topo)
    cmd = CommandLib.random_flat(device="cpu", lin_vel_x=(-2.0, 2.0), ang_vel_z=(-3.0, 3.0), height=(0.22, 0.34), seed=0)
    mdp = UniversalMDP(cfg, load_task_config("flat"), topo, DiffFK.from_mj_model(mj, topo, device="cpu"), cmd, rt.q_default_leg, rt.z_stand, device="cpu")
    mirror = WheelLegMirror.from_model(mj, topo, mdp, goal_frames=5, cmd_dim=cmd.cmd_dim, device="cpu", mirror_pairs=cfg.joints.mirror_pairs)

    pi = Policy(mdp.obs_dim, 5 * cmd.cmd_dim, topo.na, hist=8, enc_hidden=(128, 128), dec_hidden=(128, 128), z_dim=64)
    pi.set_symmetric(mirror)

    H, B = 6, 8
    o_hist = torch.randn(B, 8, mdp.obs_dim)
    g_seq = torch.randn(H, B, 5 * cmd.cmd_dim)
    Z_all = pi.encode_batch(g_seq)
    for t in range(H):
        a_ref = pi(o_hist, g_seq[t])
        a_bat = pi.decode_from_z(o_hist, Z_all[t])
        assert torch.allclose(a_ref, a_bat, atol=1e-5, rtol=1e-5)

    # MuonAdam 带 decoupled weight_decay=0.1 能正常执行一步
    opt = MuonAdam(pi, [pi.enc, pi.dec], lr=1e-3, use_muon=True, weight_decay=0.1)
    pi(o_hist, g_seq[0]).pow(2).mean().backward()
    opt.step(ok=torch.tensor(True))


def test_twin_critic_4ch_hl_gauss():
    torch.manual_seed(2)
    tc = TwinCritic(
        in_dim=32,
        num_channels=4,
        dist_bins=51,
        channel_bounds=((-10.0, 20.0), (-10.0, 10.0), (-5.0, 30.0), (-15.0, 5.0)),
    )
    x = torch.randn(12, 32)
    y = torch.randn(12, 4) * 3.0
    v_ch = tc(x)
    v_act = tc.actor_value(x)
    assert v_ch.shape == (12, 4)
    assert v_act.shape == (12,)
    loss = tc.loss(x, y)
    assert torch.isfinite(loss) and loss.item() > 0.0
    loss.backward()


def test_deploy_dr_xi_layout_and_stagger_reset():
    cfg = load_robot_config("wheelbipe_v14_2")
    assert not cfg.dr.has_deploy_extras
    cfg_dep = cfg.dr.with_deploy_dr()
    assert cfg_dep.has_deploy_extras
    # 延迟下界必须包含 0 子步（0 ms），避免标称无延迟仿真出现相位超前自激抖动
    assert cfg_dep.delay_substeps[0] == 0 and cfg_dep.delay_substeps[1] >= 8
    layout_std = XiLayout(cfg.dr, has_spring=True)
    layout_dep = XiLayout(cfg_dep, has_spring=True)
    assert layout_std.dim == 8
    assert layout_dep.dim == 12
    nom = layout_dep.nominal(4, "cpu")
    assert nom.shape == (4, 12)
    assert torch.isfinite(layout_dep.normalize(nom)).all()

    # CpuWheelEnv 在 --deploy_dr + --stagger_reset 下可正常 reset 与 step
    from dataclasses import replace

    cfg_full = replace(cfg, dr=cfg_dep)
    xml = compile_robot_xml(cfg_full)
    mj = mujoco.MjModel.from_xml_path(xml)
    topo = RobotTopology.from_mj_model(mj, cfg_full)
    rt = calibrate_reset_table(mj, cfg_full, topo)
    cmd = CommandLib.random_flat(device="cpu", lin_vel_x=(-1.5, 1.5), ang_vel_z=(-2.0, 2.0), height=(0.24, 0.32), seed=3)
    mdp = UniversalMDP(cfg_full, load_task_config("flat"), topo, DiffFK.from_mj_model(mj, topo, device="cpu"), cmd, rt.q_default_leg, rt.z_stand, device="cpu")
    env = CpuWheelEnv(
        num_envs=4, robot_cfg=cfg_full, xml_path=xml, topo=topo, reset_table=rt, cmd=cmd, mdp=mdp,
        device="cpu", randomize=True, seed=3, stagger_reset=True,
    )
    assert env.xi_layout.dim == 12
    assert env.env_max_steps.min().item() < env.max_episode_steps
    out = env.step(torch.zeros(4, topo.na))
    assert out["xi"].shape == (4, 12)
    assert torch.isfinite(out["s1"]).all()
    # 第 2 步起逐控制步抖动严格限制在回合基准延迟 ±1 子步（±2 ms）内
    out2 = env.step(torch.zeros(4, topo.na))
    assert (out2["xi"][:, 3] - env.delay_substeps.float()).abs().max().item() <= 1.0


def test_26_eval_scenarios_and_nogimbal_config_present():
    cfg = load_robot_config("wheelbipe_v14_2")
    xml = compile_robot_xml(cfg)
    mj = mujoco.MjModel.from_xml_path(xml)
    topo = RobotTopology.from_mj_model(mj, cfg)
    rt = calibrate_reset_table(mj, cfg, topo)
    jcfg = cfg.resolved_jump(rt.z_stand, topo.chassis_bottom_offset)
    terr = ArenaTerrain.from_step_heights(jcfg["step_heights"], device="cpu", terrain_mode="all", z_stand=rt.z_stand, wheel_radius=cfg.wheel_radius)
    _, _, names, _, _ = build_all_in_one_eval_suite(cfg, rt.z_stand, terr, jcfg, steps=250)
    assert len(names) == 26
    assert "jump_step_40cm" in names

    # 无云台华南虎配置可正常加载且 XML 可正常编译
    cfg_ng = load_robot_config("wheelbipe_v14_2_nogimbal")
    assert cfg_ng.id == "wheelbipe_v14_2_nogimbal"
    xml_ng = compile_robot_xml(cfg_ng)
    assert os.path.isfile(xml_ng)

    # 扩展域随机化默认开启，并可通过 --no_deploy_dr 关闭
    from rapidwm_wheelleg.train import parse_args

    assert parse_args([]).deploy_dr is True
    assert parse_args(["--deploy_dr"]).deploy_dr is True
    assert parse_args(["--no_deploy_dr"]).deploy_dr is False
