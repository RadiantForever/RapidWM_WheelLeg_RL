"""FlatAdam、MuonAdam 优化器、LossSpikeGuard 尖峰守卫、ActionLayout 分组梯度裁剪钩子与 BoostCosineSchedule。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass(frozen=True)
class ActionLayout:
    """将策略输出按物理量纲划分为位置组（腿部关节）与速度组（车轮驱动）。"""

    pos_idx: tuple[int, ...]
    vel_idx: tuple[int, ...]
    cap_pos: float = 1.0
    cap_vel: float = 1.0
    outlier_sigma: float = 3.0


def _clip_group_grad(g: torch.Tensor, cap: torch.Tensor | float, outlier_sigma: float, eps: float = 1e-8) -> torch.Tensor:
    # 1) 基于批中位数行范数的无分支逐样本离群梯度裁剪（抵御接触导致的极端梯度尖峰）
    row_norm = torch.sqrt(g.pow(2).sum(dim=-1, keepdim=True) + eps)
    batch_med_norm = row_norm.median() + eps
    g1 = g * torch.clamp((outlier_sigma * batch_med_norm) / row_norm, max=1.0)
    # 2) 逐组 RMS 信赖域上限裁剪（低于上限时保留 BPTT 时间衰减结构）
    grp_rms = torch.sqrt(g1.pow(2).mean() + eps)
    return g1 * torch.clamp(cap / grp_rms, max=1.0)


class _ClipAdjoint(torch.autograd.Function):
    """在世界模型推演步边界按批中位数相对阈值执行逐样本伴随梯度裁剪。"""

    @staticmethod
    def forward(ctx, k: float, *xs: torch.Tensor):
        ctx.k = float(k)
        return tuple(x.view_as(x) for x in xs)

    @staticmethod
    def backward(ctx, *grads: torch.Tensor | None):
        first = next((g for g in grads if g is not None), None)
        if first is None:
            return (None, *grads)
        bsz = first.shape[0]
        sq = sum(g.reshape(bsz, -1).pow(2).sum(dim=-1) for g in grads if g is not None)
        norm = sq.sqrt()
        limit = ctx.k * norm.median()
        scale = torch.where(norm > limit, limit / norm.clamp_min(1e-30), torch.ones_like(norm))
        out = tuple(
            None if g is None else g * scale.view((bsz,) + (1,) * (g.dim() - 1))
            for g in grads
        )
        return (None, *out)


def clip_adjoint(k: float, *xs: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """前向恒等映射；反向按 ``k * batch_median`` 裁剪各样本联合伴随梯度范数（兼容 CUDA Graph）。"""
    return _ClipAdjoint.apply(float(k), *xs)


class GradSpikeGuard:
    """驻留设备端的滑动窗口中位数梯度尖峰抑制器。"""

    def __init__(self, window: int = 32, scale: float = 2.0, device: str | torch.device = "cpu"):
        self.window = max(1, int(window))
        self.scale = float(scale)
        self.device = torch.device(device)
        self.ring = torch.full((self.window,), float("nan"), dtype=torch.float32, device=self.device)
        self.pos = 0

    @torch.no_grad()
    def apply(self, params, grad_norm: torch.Tensor, finite: torch.Tensor) -> torch.Tensor:
        """当 ``grad_norm > scale * nanmedian(ring)`` 时按比例缩放参数梯度，全程无主机同步。"""
        gn = grad_norm.float()
        med = torch.nanmedian(self.ring)
        bound = self.scale * med
        ready = torch.isfinite(bound) & (~torch.isnan(self.ring).any())
        shrink = torch.where(ready & finite & (gn > bound), bound / gn.clamp_min(1e-12), torch.ones_like(gn))
        grads = [p.grad for p in params if p.grad is not None]
        if grads:
            torch._foreach_mul_(grads, shrink)
        self.ring[self.pos] = torch.where(finite, gn, torch.where(torch.isfinite(med), med, gn))
        self.pos = (self.pos + 1) % self.window
        return shrink


def _as_slice_or_tensor(idx: tuple[int, ...], device: torch.device) -> slice | torch.Tensor | None:
    if not idx:
        return None
    if idx == tuple(range(idx[0], idx[0] + len(idx))):
        return slice(idx[0], idx[0] + len(idx))
    return torch.tensor(idx, dtype=torch.long, device=device)


class _GroupedGradClipFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        a: torch.Tensor,
        trust_scale: torch.Tensor,
        pos_sel: slice | torch.Tensor | None,
        vel_sel: slice | torch.Tensor | None,
        cap_pos: float,
        cap_vel: float,
        outlier_sigma: float,
    ):
        ctx.pos_is_slice = isinstance(pos_sel, slice) or pos_sel is None
        ctx.vel_is_slice = isinstance(vel_sel, slice) or vel_sel is None
        ctx.pos_slice = pos_sel if ctx.pos_is_slice else None
        ctx.vel_slice = vel_sel if ctx.vel_is_slice else None
        ctx.save_for_backward(
            trust_scale,
            None if ctx.pos_is_slice else pos_sel,
            None if ctx.vel_is_slice else vel_sel,
        )
        ctx.cap_pos = cap_pos
        ctx.cap_vel = cap_vel
        ctx.outlier_sigma = outlier_sigma
        return a

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        trust_scale, pos_t, vel_t = ctx.saved_tensors
        ts = trust_scale.clamp(min=1e-3)
        out = grad_out.clone()
        pos_sel = ctx.pos_slice if ctx.pos_is_slice else pos_t
        vel_sel = ctx.vel_slice if ctx.vel_is_slice else vel_t
        if pos_sel is not None:
            out[..., pos_sel] = _clip_group_grad(grad_out[..., pos_sel], ctx.cap_pos * ts, ctx.outlier_sigma)
        if vel_sel is not None:
            out[..., vel_sel] = _clip_group_grad(grad_out[..., vel_sel], ctx.cap_vel * ts, ctx.outlier_sigma)
        return out, None, None, None, None, None, None


_LAYOUT_SEL_CACHE: dict[tuple[tuple[int, ...], str], slice | torch.Tensor | None] = {}


def apply_grouped_grad_hook(
    a: torch.Tensor,
    layout: ActionLayout,
    trust_scale: torch.Tensor | float = 1.0,
) -> torch.Tensor:
    """前向恒等映射；反向按物理分组独立执行梯度裁剪（兼容 CUDA Graph）。"""
    if not isinstance(trust_scale, torch.Tensor):
        trust_scale = torch.tensor(float(trust_scale), dtype=a.dtype, device=a.device)
    dev_key = str(a.device)
    kp = (layout.pos_idx, dev_key)
    kv = (layout.vel_idx, dev_key)
    if kp not in _LAYOUT_SEL_CACHE:
        _LAYOUT_SEL_CACHE[kp] = _as_slice_or_tensor(layout.pos_idx, a.device)
    if kv not in _LAYOUT_SEL_CACHE:
        _LAYOUT_SEL_CACHE[kv] = _as_slice_or_tensor(layout.vel_idx, a.device)
    return _GroupedGradClipFn.apply(
        a,
        trust_scale,
        _LAYOUT_SEL_CACHE[kp],
        _LAYOUT_SEL_CACHE[kv],
        layout.cap_pos,
        layout.cap_vel,
        layout.outlier_sigma,
    )


@dataclass(frozen=True)
class BoostCosineSchedule:
    """预热 -> 前期加速保持 -> 余弦衰减学习率调度器（支持提前落底收尾），同时提供信赖域下限缩放曲线。"""

    base_lr: float
    total_iters: int
    warmup_iters: int = 100
    boost_factor: float = 1.5
    boost_hold: int = 300
    lr_floor: float = 0.05
    trust_step_floor: float = 0.30
    end_early: int = 0

    def lr_at(self, it: int) -> float:
        i = max(0, int(it))
        w = max(1, self.warmup_iters)
        if i < w:
            return self.base_lr * self.boost_factor * (i / w)
        hold_end = w + max(0, self.boost_hold)
        if i <= hold_end:
            return self.base_lr * self.boost_factor
        eff_total = max(hold_end + 1, self.total_iters - max(0, int(self.end_early)))
        decay_span = max(1, eff_total - hold_end)
        frac = min(max((i - hold_end) / decay_span, 0.0), 1.0)
        peak = self.boost_factor
        return self.base_lr * (self.lr_floor + (peak - self.lr_floor) * 0.5 * (1.0 + math.cos(math.pi * frac)))

    def trust_scale(self, it: int) -> float:
        frac = min(max(it / max(self.total_iters, 1), 0.0), 1.0)
        return self.trust_step_floor + (1.0 - self.trust_step_floor) * 0.5 * (1.0 + math.cos(math.pi * frac))


class LossSpikeGuard:
    """驻留设备端的零同步 5× EMA Loss 尖峰跳过守卫（完全兼容 CUDA Graph）。"""

    def __init__(
        self,
        mult: float = 5.0,
        beta: float = 0.98,
        warmup: int = 20,
        device: str | torch.device = "cpu",
    ):
        self.mult = float(mult)
        self.beta = float(beta)
        self.warmup = max(1, int(warmup))
        self.device = torch.device(device)
        self.ema = torch.zeros((), dtype=torch.float32, device=self.device)
        self.count = torch.zeros((), dtype=torch.int64, device=self.device)
        self.skips = torch.zeros((), dtype=torch.int64, device=self.device)

    @torch.no_grad()
    def check_and_update(self, loss: torch.Tensor, grad_norm: torch.Tensor) -> torch.Tensor:
        """若 loss 与 grad_norm 有限且未超 ``mult * ema`` 返回 True 并更新 EMA，否则返回 False 跳过本步更新。"""
        lv = loss.detach().float()
        gn = grad_norm.detach().float()
        fin = torch.isfinite(lv) & torch.isfinite(gn)
        if self.mult <= 0.0:
            ok = fin
        else:
            ready = (self.count >= self.warmup) & (self.ema > 1e-8)
            not_spike = (~ready) | (lv <= self.mult * self.ema)
            ok = fin & not_spike
        first = self.count == 0
        next_ema = torch.where(first, lv, self.beta * self.ema + (1.0 - self.beta) * lv)
        self.ema.copy_(torch.where(ok, next_ema, self.ema))
        self.count.add_(ok.to(torch.int64))
        self.skips.add_((~ok).to(torch.int64))
        return ok

    def state_dict(self) -> dict:
        return {"ema": self.ema.clone(), "count": self.count.clone(), "skips": self.skips.clone()}

    def load_state_dict(self, sd: dict) -> None:
        if "ema" in sd:
            self.ema.copy_(sd["ema"].to(self.device))
        if "count" in sd:
            self.count.copy_(sd["count"].to(self.device))
        if "skips" in sd:
            self.skips.copy_(sd["skips"].to(self.device))


class FlatAdam:
    """单一连续显存块扁平 Adam（零同步 ok 门控、低核启动开销、原生兼容 CUDA Graph）。"""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        plist = [p for p in params if p.requires_grad]
        if not plist:
            raise ValueError("FlatAdam requires at least one trainable parameter")
        self.params = plist
        self.beta1 = float(betas[0])
        self.beta2 = float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)

        dev = plist[0].device
        dtype = plist[0].dtype
        self.device = dev
        total = sum(p.numel() for p in plist)
        self.flat = torch.empty(total, dtype=dtype, device=dev)
        self.gflat = torch.zeros(total, dtype=dtype, device=dev)
        self.m = torch.zeros(total, dtype=dtype, device=dev)
        self.v = torch.zeros(total, dtype=dtype, device=dev)
        self.step_t = torch.zeros((), dtype=torch.float32, device=dev)
        self.lr_t = torch.tensor(float(lr), dtype=torch.float32, device=dev)
        self.beta1_t = torch.tensor(self.beta1, dtype=torch.float32, device=dev)
        self.beta2_t = torch.tensor(self.beta2, dtype=torch.float32, device=dev)

        self._slices: list[tuple[int, int]] = []
        off = 0
        with torch.no_grad():
            for p in plist:
                n = p.numel()
                self.flat[off : off + n].copy_(p.detach().reshape(-1))
                p.data = self.flat[off : off + n].view_as(p)
                self._slices.append((off, off + n))
                off += n
        # 兼容外部通过 opt.param_groups 读写 lr 的接口
        self.param_groups = [{"params": self.params, "lr": self.lr_t}]

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def set_lr(self, lr: float) -> None:
        self.lr_t.fill_(float(lr))

    @torch.no_grad()
    def step(self, ok: torch.Tensor | None = None) -> None:
        self.gflat.zero_()
        for p, (s, e) in zip(self.params, self._slices):
            if p.grad is not None:
                self.gflat[s:e].copy_(p.grad.reshape(-1))

        g = self.gflat
        next_step = self.step_t + 1.0
        next_m = self.m * self.beta1 + g * (1.0 - self.beta1)
        next_v = self.v * self.beta2 + g.pow(2) * (1.0 - self.beta2)
        bc1 = 1.0 - torch.pow(self.beta1_t, next_step)
        bc2 = 1.0 - torch.pow(self.beta2_t, next_step)
        step_size = self.lr_t / bc1
        denom = (next_v / bc2).sqrt() + self.eps
        upd = -step_size * (next_m / denom)
        if self.weight_decay > 0.0:
            next_flat = self.flat * (1.0 - self.lr_t * self.weight_decay) + upd
        else:
            next_flat = self.flat + upd

        if ok is None:
            self.step_t.copy_(next_step)
            self.m.copy_(next_m)
            self.v.copy_(next_v)
            self.flat.copy_(next_flat)
        else:
            ok_b = ok.to(dtype=torch.bool, device=self.device)
            self.step_t.copy_(torch.where(ok_b, next_step, self.step_t))
            self.m.copy_(torch.where(ok_b, next_m, self.m))
            self.v.copy_(torch.where(ok_b, next_v, self.v))
            self.flat.copy_(torch.where(ok_b, next_flat, self.flat))

    def state_dict(self) -> dict:
        return {
            "kind": "FlatAdam",
            "m": self.m.clone(),
            "v": self.v.clone(),
            "step_t": self.step_t.clone(),
            "lr": float(self.lr_t.item()),
        }

    def load_state_dict(self, sd: dict) -> None:
        if sd.get("kind") != "FlatAdam":
            # 兼容从旧 torch.optim.Adam 检查点恢复：平滑跳过优化器动量但不报错
            return
        self.m.copy_(sd["m"].to(device=self.device, dtype=self.m.dtype))
        self.v.copy_(sd["v"].to(device=self.device, dtype=self.v.dtype))
        self.step_t.copy_(sd["step_t"].to(device=self.device, dtype=self.step_t.dtype))
        if "lr" in sd:
            self.lr_t.fill_(float(sd["lr"]))


class MuonAdam:
    """隐藏层二维 MLP 矩阵使用 Muon，其余参数使用融合可捕获 Adam，不支持时自动回退至 AdamW。"""

    def __init__(
        self,
        model: nn.Module,
        mlps: list[nn.Module],
        lr: float,
        betas: tuple[float, float] = (0.9, 0.95),
        fused: bool = True,
        capturable: bool = False,
        use_muon: bool = True,
        weight_decay: float = 0.0,
    ):
        hidden_ids: set[int] = set()
        for mlp in mlps:
            lin_layers = [m for m in mlp.modules() if isinstance(m, nn.Linear)]
            for layer in lin_layers[1:-1]:
                hidden_ids.add(id(layer.weight))
        muon_params = [p for p in model.parameters() if id(p) in hidden_ids and p.requires_grad and p.ndim == 2]
        adam_params = [p for p in model.parameters() if id(p) not in hidden_ids and p.requires_grad]

        dev = next(model.parameters()).device
        can_fused = bool(fused and dev.type == "cuda")
        self.capturable = bool(capturable and dev.type == "cuda")
        has_muon = bool(use_muon and muon_params and hasattr(torch.optim, "Muon"))
        self.using_muon = has_muon
        self.muon_wd = float(weight_decay)

        lr_val = torch.tensor(float(lr), device=dev) if self.capturable else float(lr)
        if has_muon:
            self.muon = torch.optim.Muon(
                muon_params,
                lr=lr_val.clone() if isinstance(lr_val, torch.Tensor) else lr_val,
                weight_decay=self.muon_wd,
                adjust_lr_fn="match_rms_adamw",
            )
            self.adam = torch.optim.Adam(
                adam_params,
                lr=lr_val.clone() if isinstance(lr_val, torch.Tensor) else lr_val,
                betas=betas,
                fused=can_fused,
                capturable=self.capturable,
            )
        else:
            self.muon = None
            all_p = muon_params + adam_params
            self.adam = torch.optim.AdamW(
                all_p,
                lr=lr_val,
                betas=betas,
                weight_decay=max(self.muon_wd, 1e-4),
                fused=can_fused,
                capturable=self.capturable,
            )

    @property
    def param_groups(self):
        return (self.muon.param_groups if self.muon is not None else []) + self.adam.param_groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.muon is not None:
            self.muon.zero_grad(set_to_none=set_to_none)
        self.adam.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def set_lr(self, lr: float) -> None:
        for g in self.param_groups:
            if isinstance(g["lr"], torch.Tensor):
                g["lr"].fill_(float(lr))
            else:
                g["lr"] = float(lr)

    @torch.no_grad()
    def _muon_step_capturable(self, ok: torch.Tensor | None = None) -> None:
        from torch.optim._muon import _adjust_lr, _zeropower_via_newtonschulz

        assert self.muon is not None
        for g in self.muon.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                buf = self.muon.state[p].setdefault(
                    "momentum_buffer", torch.zeros_like(p.grad, memory_format=torch.preserve_format)
                )
                if ok is None:
                    buf.lerp_(p.grad, 1.0 - g["momentum"])
                else:
                    buf.copy_(torch.where(ok, buf.lerp(p.grad, 1.0 - g["momentum"]), buf))
                upd = _zeropower_via_newtonschulz(
                    p.grad.lerp(buf, g["momentum"]) if g["nesterov"] else buf,
                    g["ns_coefficients"],
                    g["ns_steps"],
                    g["eps"],
                )
                wd = float(g.get("weight_decay", 0.0))
                if wd > 0.0:
                    decay_f = 1.0 - g["lr"] * wd
                    p.mul_(decay_f if ok is None else torch.where(ok, decay_f, 1.0))
                d = upd.to(p.dtype) * (g["lr"] * -_adjust_lr(1.0, g["adjust_lr_fn"], p.shape))
                p.add_(d if ok is None else torch.where(ok, d, 0.0))

    @torch.no_grad()
    def step(self, ok: torch.Tensor | None = None) -> None:
        if self.muon is not None:
            if self.capturable or ok is not None:
                self._muon_step_capturable(ok)
            else:
                self.muon.step()
        if ok is not None and self.adam.defaults.get("fused", False):
            self.adam.found_inf = (~ok).float()
            try:
                self.adam.step()
            finally:
                self.adam.found_inf = None
        else:
            if ok is None or bool(ok.item()):
                self.adam.step()

    def state_dict(self) -> dict:
        return {
            "using_muon": self.using_muon,
            "muon": self.muon.state_dict() if self.muon is not None else None,
            "adam": self.adam.state_dict(),
        }

    def load_state_dict(self, sd: dict) -> None:
        lrs = [g["lr"] for g in self.param_groups]
        if self.muon is not None and sd.get("muon") is not None:
            self.muon.load_state_dict(sd["muon"])
        self.adam.load_state_dict(sd["adam"])
        if self.capturable:
            for g, lr_t in zip(self.param_groups, lrs):
                lr_t.fill_(float(g["lr"]))
                g["lr"] = lr_t
