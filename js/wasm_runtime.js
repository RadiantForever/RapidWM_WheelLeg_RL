// 核心运行层：MuJoCo WASM + ONNX Runtime Web 浏览器实时仿真桥接器
// 加载 models/<robot_id>/{model.xml, policy_fast.onnx, meta.json} 后启动 50 Hz 物理闭环仿真；
// 未加载 3D 引擎时提供轻量交互式包线与实时高度跟踪预览画布。

class WheelLegBrowserRuntime {
  constructor(simCanvas, telCanvas, onTelemetry, sim3dCanvas = null, onEngineStatus = null) {
    this.simCanvas = simCanvas;
    this.sim3dCanvas = sim3dCanvas;
    this.telCanvas = telCanvas;
    this.simCtx = simCanvas.getContext("2d");
    this.telCtx = telCanvas.getContext("2d");
    this.onTelemetry = onTelemetry;
    this.onEngineStatus = onEngineStatus || (() => {});

    this.robot = null;
    this.skill = "jump";
    this.weightTier = "fast";
    this.playing = true;
    this.mode = "preview"; // "preview" | "wasm_live"
    this.liveCtrl = null;
    this._liveTickTimer = null;
    this._liveSkillT = 0;
    this._laneFiredIdx = new Set();

    // 实时控制指令状态
    this.cmd = { vx: 0.0, wz: 0.0, hCm: 30.0, friction: 1.0 };
    this.state = {
      t: 0.0,
      x: 0.0,
      yaw: 0.0,
      vx: 0.0,
      wz: 0.0,
      hCm: 30.0,
      vzCm: 0.0,
      pitchRad: 0.0,
      pushVel: 0.0,
      jumpTimer: -1.0,
      falls: 0,
      peakHCm: 30.0,
    };

    this.historyTarget = [];
    this.historyActual = [];
    this.thumbImg = new Image();
    this.thumbLoaded = false;

    this._lastTs = 0;
    this._raf = null;
    this._keys = new Set();
    this._kbDriving = false;
    this._stepBusy = false;
    this.onAutoManual = null;
    this._bindKeyboard();

    // 当 ES Module mujoco_live.js 就绪后激活真物理 3D 引擎：
    // 移动端首屏优先保证首页视频零竞争秒开，等用户滚近 #playground（700px 内）再自动装载 3D WASM/STL
    const activateIfReady = () => {
      if (this.robot && this.liveCtrl && this.mode !== "wasm_live") {
        this.tryActivateLiveWasm();
      }
    };
    const initLive = () => {
      if (this.sim3dCanvas && window.MuJoCoLiveController && !this.liveCtrl) {
        this.liveCtrl = new window.MuJoCoLiveController(this.sim3dCanvas, (st, msg) => {
          this.onEngineStatus(st, msg);
        });
        window.addEventListener("resize", () => this.liveCtrl?.resize());
        const isMobile = (window.innerWidth || 1200) <= 900;
        const pgEl = document.getElementById("playground");
        if (isMobile && pgEl && "IntersectionObserver" in window && pgEl.getBoundingClientRect().top > window.innerHeight + 600) {
          this.onEngineStatus("loading", { key: "st_scroll_wait", args: [] });
          const io = new IntersectionObserver((entries) => {
            if (entries.some((e) => e.isIntersecting)) {
              io.disconnect();
              activateIfReady();
            }
          }, { rootMargin: "700px 0px" });
          io.observe(pgEl);
        } else {
          activateIfReady();
        }
      }
    };
    if (window.MuJoCoLiveController) initLive();
    else window.addEventListener("mujoco-live-ready", initLive, { once: true });
  }

  _bindKeyboard() {
    const DRIVE_KEYS = new Set(["w", "a", "s", "d", "q", "e", "arrowup", "arrowdown", "arrowleft", "arrowright"]);
    window.addEventListener("keydown", (e) => {
      if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
      const k = e.key.toLowerCase();
      if (k === " " || DRIVE_KEYS.has(k)) {
        e.preventDefault();
        if (document.activeElement?.tagName === "BUTTON") {
          document.activeElement.blur();
        }
        if (k === " ") {
          this.triggerJump();
          return;
        }
        this._keys.add(k);
        this._kbDriving = true;
        if (this.skill !== "manual") {
          if (this.onAutoManual) this.onAutoManual({ keepKeys: true });
          else this.setSkill("manual", { keepKeys: true });
        }
      }
    });
    window.addEventListener("keyup", (e) => {
      this._keys.delete(e.key.toLowerCase());
    });
    const clearKeys = () => { this._keys.clear(); };
    window.addEventListener("blur", clearKeys);
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) clearKeys();
    });
  }

  _applyManualKeyboard(dt) {
    const r = this.robot;
    let vx = this.cmd.vx;
    let wz = this.cmd.wz;
    let hCm = this.cmd.hCm;

    const fwd = this._keys.has("w") || this._keys.has("arrowup");
    const back = this._keys.has("s") || this._keys.has("arrowdown");
    const left = this._keys.has("a") || this._keys.has("arrowleft");
    const right = this._keys.has("d") || this._keys.has("arrowright");
    const up = this._keys.has("e");
    const down = this._keys.has("q");

    const vxCap = r.vxMax * 0.78;
    const wzCap = Math.min(r.wzMax * 0.55, 5.2);

    if (fwd && !back) {
      vx = Math.min(vxCap, vx + 4.8 * dt);
    } else if (back && !fwd) {
      vx = Math.max(-vxCap, vx - 4.8 * dt);
    } else if (this._kbDriving) {
      const dec = 6.5 * dt;
      vx = Math.abs(vx) <= dec ? 0.0 : vx - Math.sign(vx) * dec;
    }

    if (left && !right) {
      wz = Math.min(wzCap, wz + 14.0 * dt);
    } else if (right && !left) {
      wz = Math.max(-wzCap, wz - 14.0 * dt);
    } else if (this._kbDriving) {
      const dec = 22.0 * dt;
      wz = Math.abs(wz) <= dec ? 0.0 : wz - Math.sign(wz) * dec;
    }

    if (up && !down) hCm = Math.min(r.hMaxCm, hCm + 22.0 * dt);
    else if (down && !up) hCm = Math.max(r.hMinCm, hCm - 22.0 * dt);

    this.cmd.vx = vx;
    this.cmd.wz = wz;
    this.cmd.hCm = hCm;
    return { vx, wz, hCm };
  }

  setRobot(robot) {
    this.robot = robot;
    this.thumbLoaded = false;
    this.thumbImg = new Image();
    this.thumbImg.onload = () => { this.thumbLoaded = true; };
    this.thumbImg.src = robot.thumb;
    this.reset();
    if (this.liveCtrl) {
      this.tryActivateLiveWasm();
    }
  }

  setSkill(skill, opts = {}) {
    const keepKeys = Boolean(opts?.keepKeys);
    this.skill = skill;
    this.state.t = 0.0;
    this.state.jumpTimer = -1.0;
    this._liveSkillT = 0.0;
    this._laneFiredIdx = new Set();
    if (!keepKeys) {
      this._kbDriving = false;
      if (this._keys) this._keys.clear();
    }
    if (skill === "manual" && this.robot) {
      const zCm = this.liveCtrl?.meta?.z_stand ? (this.liveCtrl.meta.z_stand * 100.0) : this.robot.zStandCm;
      this.cmd.vx = 0.0;
      this.cmd.wz = 0.0;
      this.cmd.hCm = zCm;
      this.state.vx = 0.0;
      this.state.wz = 0.0;
      this.state.hCm = zCm;
      this.state.peakHCm = zCm;
      if (this.onResetUI) {
        this.onResetUI({ vx: 0.0, wz: 0.0, hCm: zCm, friction: this.cmd.friction });
      }
      if (this.onTelemetry) {
        this.onTelemetry({
          t: 0.0,
          x: 0.0,
          vx: 0.0,
          wz: 0.0,
          hCm: zCm,
          peakHCm: zCm,
          falls: 0,
          targetVx: 0.0,
          targetWz: 0.0,
          targetH: zCm,
        });
      }
    }
    if (this.liveCtrl) {
      this.liveCtrl.setSkillLane(skill);
    }
  }

  async setWeightTier(tier) {
    this.weightTier = tier;
    this._liveSkillT = 0.0;
    this._laneFiredIdx = new Set();
    if (this.liveCtrl && this.mode === "wasm_live") {
      return await this.liveCtrl.setWeightTier(tier);
    }
    return false;
  }

  setCommand(partial) {
    this._kbDriving = false;
    Object.assign(this.cmd, partial);
  }

  setPlaying(p) {
    this.playing = p;
  }

  triggerJump() {
    this.state.jumpTimer = 0.0;
    if (this.mode === "wasm_live" && this.liveCtrl) {
      this.liveCtrl.triggerJump();
    }
  }

  triggerPush() {
    const dir = Math.random() > 0.5 ? 1 : -1;
    this.state.pushVel = dir * 1.15;
    this.state.pitchRad += dir * 0.22;
    if (this.mode === "wasm_live" && this.liveCtrl) {
      this.liveCtrl.triggerPush();
    }
  }

  reset() {
    if (!this.robot) return;
    const zCm = this.liveCtrl?.meta?.z_stand ? (this.liveCtrl.meta.z_stand * 100.0) : this.robot.zStandCm;
    this.cmd.vx = 0.0;
    this.cmd.wz = 0.0;
    this.cmd.hCm = zCm;
    this.cmd.friction = 1.0;
    this._kbDriving = false;
    if (this._keys) this._keys.clear();
    this._liveSkillT = 0.0;
    this._laneFiredIdx = new Set();
    this.state = {
      t: 0.0,
      x: 0.0,
      yaw: 0.0,
      vx: 0.0,
      wz: 0.0,
      hCm: zCm,
      vzCm: 0.0,
      pitchRad: 0.0,
      pushVel: 0.0,
      jumpTimer: -1.0,
      falls: 0,
      peakHCm: zCm,
    };
    this.historyTarget = [];
    this.historyActual = [];
    if (this.mode === "wasm_live" && this.liveCtrl && this.liveCtrl.ready) {
      this.liveCtrl.setFriction(1.0);
      this.liveCtrl.reset(this.liveCtrl.activeSpawn);
    }
    this._renderTelemetry();
    if (this.onResetUI) this.onResetUI({ vx: 0.0, wz: 0.0, hCm: zCm, friction: 1.0 });
    if (this.onTelemetry) {
      this.onTelemetry({
        t: 0.0,
        x: 0.0,
        vx: 0.0,
        wz: 0.0,
        hCm: zCm,
        peakHCm: zCm,
        falls: 0,
        targetVx: 0.0,
        targetWz: 0.0,
        targetH: zCm,
      });
    }
  }

  /**
   * 浏览器真物理引擎激活器：加载 models/<rid>/{meta.json, model.xml, meshes/*.stl, policy_fast.onnx}
   * 并启动 50Hz 官方 MuJoCo WASM + ONNX Runtime Web 3D 实时物理仿真。
   */
  async tryActivateLiveWasm() {
    const _t = (k, ...a) => (window.RAPIDWM_I18N ? window.RAPIDWM_I18N.t(k, ...a) : k);
    const _pick = (o, f) => (window.RAPIDWM_I18N ? window.RAPIDWM_I18N.pick(o, f) : o?.[f]);
    if (!this.robot) return { ok: false, reason: _t("st_no_robot") };
    const base = `models/${this.robot.id}`;
    try {
      if (!this.liveCtrl && this.sim3dCanvas && window.MuJoCoLiveController) {
        this.liveCtrl = new window.MuJoCoLiveController(this.sim3dCanvas, (st, msg) => {
          this.onEngineStatus(st, msg);
        });
      }
      if (!this.liveCtrl) {
        this._showCanvasMode("preview");
        return { ok: false, reason: _t("st_3d_init") };
      }
      const loaded = await this.liveCtrl.loadRobot(this.robot, base, this.weightTier);
      if (!loaded) return { ok: false, reason: _t("st_switched") };
      const zCm = this.liveCtrl?.meta?.z_stand ? (this.liveCtrl.meta.z_stand * 100.0) : this.robot.zStandCm;
      this.mode = "wasm_live";
      this.cmd.vx = 0.0;
      this.cmd.wz = 0.0;
      this.cmd.hCm = zCm;
      this.cmd.friction = 1.0;
      this._kbDriving = false;
      if (this._keys) this._keys.clear();
      this._liveSkillT = 0.0;
      this._laneFiredIdx = new Set();
      this.liveCtrl.setFriction(1.0);
      this.liveCtrl.setSkillLane(this.skill);
      this.historyTarget = [];
      this.historyActual = [];
      this._showCanvasMode("wasm_live");
      this._ensureLiveLoop();
      this._renderTelemetry();
      if (this.onMetaLoaded) this.onMetaLoaded(this.robot, this.liveCtrl.meta);
      if (this.onResetUI) this.onResetUI({ vx: 0.0, wz: 0.0, hCm: zCm, friction: 1.0 });
      if (this.onTelemetry) {
        this.onTelemetry({
          t: 0.0,
          x: 0.0,
          vx: 0.0,
          wz: 0.0,
          hCm: zCm,
          peakHCm: zCm,
          falls: 0,
          targetVx: 0.0,
          targetWz: 0.0,
          targetH: zCm,
        });
      }
      return { ok: true, reason: _t("st_live", _pick(this.robot, "shortName"), _pick(this.robot, "trainTime")) };
    } catch (err) {
      console.warn("[wasm_runtime] 3D WASM fallback to 2D preview:", err);
      this.mode = "preview";
      this._showCanvasMode("preview");
      const errDetail = err?.message || "";
      this.onEngineStatus("fallback", { key: "st_fallback", args: [errDetail] });
      return { ok: false, reason: _t("st_fallback", errDetail) };
    }
  }

  _showCanvasMode(m) {
    if (!this.sim3dCanvas) return;
    if (m === "wasm_live") {
      this.sim3dCanvas.style.display = "block";
      this.simCanvas.style.display = "none";
      this.liveCtrl?.resize();
    } else {
      this.sim3dCanvas.style.display = "none";
      this.simCanvas.style.display = "block";
    }
  }

  getSkillParams(robot = this.robot, meta = this.liveCtrl?.meta) {
    const vxMax = meta?.commands?.vx_range?.[1] || robot?.vxMax || 2.0;
    const wzMax = meta?.commands?.wz_range?.[1] || robot?.wzMax || 8.0;
    const hMinCm = meta?.commands?.height_range?.[0] ? (meta.commands.height_range[0] * 100.0) : (robot?.hMinCm || 20.0);
    const hMaxCm = meta?.commands?.height_range?.[1] ? (meta.commands.height_range[1] * 100.0) : (robot?.hMaxCm || 40.0);
    const spawns = meta?.skill_spawns || {};
    return {
      sprintVx: vxMax * 0.60,
      flyVx: vxMax * (spawns.fly?.vx_frac || 0.96),
      rampVx: vxMax * (spawns.ramp?.vx_frac || 0.68),
      spinWz: wzMax * 0.72,
      hMinCm,
      hMaxCm,
    };
  }

  _computeSkillCommand(dt) {
    const r = this.robot;
    const meta = this.liveCtrl?.meta;
    const vxMax = meta?.commands?.vx_range?.[1] || r.vxMax;
    const wzMax = meta?.commands?.wz_range?.[1] || r.wzMax;
    const zStandCm = meta?.z_stand ? (meta.z_stand * 100.0) : r.zStandCm;
    const hMinCm = meta?.commands?.height_range?.[0] ? (meta.commands.height_range[0] * 100.0) : r.hMinCm;
    const hMaxCm = meta?.commands?.height_range?.[1] ? (meta.commands.height_range[1] * 100.0) : r.hMaxCm;
    const t = this._liveSkillT;
    let vx = this.cmd.vx;
    let wz = this.cmd.wz;
    let hCm = this.cmd.hCm;
    let fireJump = false;

    const checkLaneJump = (sp) => {
      const curX = this.liveCtrl?.data ? this.liveCtrl.data.qpos[0] : -9.0;
      const jx = sp?.jump_x;
      if (Array.isArray(jx)) {
        jx.forEach((tx, idx) => {
          if (!this._laneFiredIdx.has(idx) && curX >= tx) {
            this._laneFiredIdx.add(idx);
            fireJump = true;
          }
        });
      }
    };

    if (this.skill === "manual") {
      ({ vx, wz, hCm } = this._applyManualKeyboard(dt));
    } else if (this.skill === "jump") {
      vx = 0.0; wz = 0.0; hCm = zStandCm;
      if (Math.floor(t / 2.2) !== Math.floor((t - dt) / 2.2)) fireJump = true;
    } else if (this.skill === "sprint") {
      vx = vxMax * 0.60; wz = 0.0; hCm = zStandCm;
      if (Math.floor(t / 2.8) !== Math.floor((t - dt) / 2.8)) fireJump = true;
    } else if (this.skill === "fly") {
      const sp = this.liveCtrl?.activeSpawn;
      vx = vxMax * (sp?.vx_frac || 0.96); wz = 0.0; hCm = zStandCm + (sp?.h_add || 0) * 100.0;
      checkLaneJump(sp);
    } else if (this.skill === "ramp") {
      const sp = this.liveCtrl?.activeSpawn;
      vx = vxMax * (sp?.vx_frac || 0.68); wz = 0.0; hCm = zStandCm + (sp?.h_add || 0) * 100.0;
    } else if (this.skill === "stairs") {
      const sp = this.liveCtrl?.activeSpawn;
      vx = vxMax * (sp?.vx_frac || 0.62); wz = 0.0; hCm = zStandCm + (sp?.h_add || 0) * 100.0;
      checkLaneJump(sp);
    } else if (this.skill === "step2") {
      const sp = this.liveCtrl?.activeSpawn;
      vx = vxMax * (sp?.vx_frac || 0.62); wz = 0.0; hCm = zStandCm + (sp?.h_add || 0) * 100.0;
      checkLaneJump(sp);
    } else if (this.skill === "gap") {
      const sp = this.liveCtrl?.activeSpawn;
      vx = vxMax * (sp?.vx_frac || 0.65); wz = 0.0; hCm = zStandCm + (sp?.h_add || 0) * 100.0;
      checkLaneJump(sp);
    } else if (this.skill === "spin") {
      const cyc = t % 5.2;
      if (cyc < 2.2) { vx = -vxMax * 0.55; wz = 0.0; }
      else if (cyc < 2.7) { vx = 0.0; wz = 0.0; }
      else { vx = 0.0; wz = wzMax * 0.72; }
      hCm = zStandCm;
    } else if (this.skill === "height") {
      vx = vxMax * 0.45; wz = 0.0;
      const mid = 0.5 * (hMinCm + hMaxCm);
      const amp = 0.42 * (hMaxCm - hMinCm);
      hCm = mid + amp * Math.sin(t * 2.2);
    }
    return { vx, wz, hCm, fireJump };
  }

  _ensureLiveLoop() {
    if (this._liveTickTimer) return;
    let nextStepTs = performance.now() + 20.0;
    const tick = async () => {
      const now = performance.now();
      if (now - nextStepTs > 120.0) {
        // 页面切后台或短时卡顿恢复后对齐时钟，避免连续追赶引发跳帧
        nextStepTs = now;
      }
      if (!this._stepBusy && this.mode === "wasm_live" && this.playing && this.robot && this.liveCtrl?.ready &&
          (!this.sim3dCanvas || this.sim3dCanvas.style.display !== "none")) {
        this._stepBusy = true;
        try {
          const dt = 0.02;
          this._liveSkillT += dt;
          const { vx, wz, hCm, fireJump } = this._computeSkillCommand(dt);
          if (fireJump) this.liveCtrl.triggerJump(this.skill === "step2" || this.skill === "gap" || this.skill === "fly" || this.skill === "stairs");
          const tel = await this.liveCtrl.stepControl(vx, wz, hCm, this.cmd.friction);
          if (tel) {
            if (tel.t === 0 && this._liveSkillT > 0.1) {
              this._liveSkillT = 0.0;
              this._laneFiredIdx = new Set();
            }
            // 跑完 3D 障碍物跑道后自动平滑回到起点循环演示（手动遥控不重置）
            const xLim = this.skill === "manual" ? null : this.liveCtrl.activeSpawn?.x_reset;
            if (typeof xLim === "number" && (tel.x > xLim || this._liveSkillT > 6.5)) {
              this._liveSkillT = 0.0;
              this._laneFiredIdx = new Set();
              this.liveCtrl.reset(this.liveCtrl.activeSpawn);
            }
            this.historyTarget.push(tel.targetH);
            this.historyActual.push(tel.hCm);
            if (this.historyTarget.length > 140) {
              this.historyTarget.shift();
              this.historyActual.shift();
            }
            this._renderTelemetry();
            if (this.onTelemetry) this.onTelemetry(tel);
          }
        } finally {
          this._stepBusy = false;
        }
      }
      nextStepTs += 20.0;
      const delay = Math.max(1.0, nextStepTs - performance.now());
      this._liveTickTimer = window.setTimeout(tick, delay);
    };
    this._liveTickTimer = window.setTimeout(tick, 20);
  }

  start() {
    if (this._raf) return;
    const loop = (ts) => {
      const dt = this._lastTs ? Math.min(0.05, (ts - this._lastTs) / 1000) : 0.016;
      this._lastTs = ts;
      if (this.mode === "wasm_live") {
        if (this.liveCtrl?.ready) this.liveCtrl.renderFrame(ts, this.playing);
      } else {
        if (this.playing && this.robot) {
          this._stepPreview(dt);
        }
        if (this.robot) {
          this._renderStage();
          this._renderTelemetry();
        }
      }
      this._raf = requestAnimationFrame(loop);
    };
    this._raf = requestAnimationFrame(loop);
  }

  _stepPreview(dt) {
    const r = this.robot;
    const s = this.state;
    s.t += dt;

    // 预设动作自动编排或键盘手动控制
    let targetVx = this.cmd.vx;
    let targetWz = this.cmd.wz;
    let targetH = this.cmd.hCm;

    if (this.skill === "manual") {
      const m = this._applyManualKeyboard(dt);
      targetVx = m.vx;
      targetWz = m.wz;
      targetH = m.hCm;
    } else if (this.skill === "jump") {
      targetVx = 0.0;
      targetWz = 0.0;
      targetH = r.zStandCm;
      if (s.jumpTimer < 0 && Math.floor(s.t / 1.9) !== Math.floor((s.t - dt) / 1.9)) {
        s.jumpTimer = 0.0;
      }
    } else if (this.skill === "sprint") {
      targetVx = r.vxMax * 0.78;
      targetWz = 0.0;
      targetH = r.zStandCm;
      if (s.jumpTimer < 0 && Math.floor(s.t / 2.5) !== Math.floor((s.t - dt) / 2.5)) {
        s.jumpTimer = 0.0;
      }
    } else if (this.skill === "fly") {
      targetVx = r.vxMax * 0.90;
      targetWz = 0.0;
      targetH = r.zStandCm;
      if (s.jumpTimer < 0 && Math.floor(s.t / 2.2) !== Math.floor((s.t - dt) / 2.2)) {
        s.jumpTimer = 0.0;
      }
    } else if (this.skill === "stairs") {
      targetVx = r.vxMax * 0.45;
      targetWz = 0.0;
      targetH = Math.min(r.hMaxCm, r.zStandCm * 1.18) + 1.5 * Math.sin(s.t * 8.0);
    } else if (this.skill === "step2") {
      // 两级等高台阶（每级 20 cm、踏面间隔 80 cm）双连跳节奏
      targetVx = r.vxMax * 0.42;
      targetWz = 0.0;
      const cyc = s.t % 2.8;
      targetH = r.zStandCm;
      if (s.jumpTimer < 0 && ((cyc > 0.35 && cyc < 0.42) || (cyc > 1.35 && cyc < 1.42))) {
        s.jumpTimer = 0.0;
      }
    } else if (this.skill === "gap") {
      // 40 cm 窄洞/横板行进起跳跨越
      targetVx = r.vxMax * 0.65;
      targetWz = 0.0;
      targetH = r.zStandCm;
      if (s.jumpTimer < 0 && Math.floor(s.t / 2.1) !== Math.floor((s.t - dt) / 2.1)) {
        s.jumpTimer = 0.0;
      }
    } else if (this.skill === "spin") {
      const cyc = s.t % 4.8;
      if (cyc < 2.2) {
        targetVx = -r.vxMax * 0.65;
        targetWz = 0.0;
      } else {
        targetVx = 0.0;
        targetWz = r.wzMax * 0.88;
      }
      targetH = r.zStandCm;
    } else if (this.skill === "height") {
      targetVx = r.vxMax * 0.55;
      targetWz = 0.0;
      const mid = 0.5 * (r.hMinCm + r.hMaxCm);
      const amp = 0.46 * (r.hMaxCm - r.hMinCm);
      targetH = mid + amp * Math.sin(s.t * 2.4);
    }

    // 跳跃三段脉冲突变（下蹲蓄力 -> 腾空抛物线 -> 缓冲回位）
    let cmdHNow = targetH;
    if (s.jumpTimer >= 0) {
      s.jumpTimer += dt;
      const crouchH = Math.max(r.hMinCm * 0.92, r.zStandCm * 0.72);
      if (s.jumpTimer < 0.22) {
        const u = s.jumpTimer / 0.22;
        cmdHNow = targetH + (crouchH - targetH) * u;
      } else if (s.jumpTimer < 0.62) {
        const u = (s.jumpTimer - 0.22) / 0.40;
        cmdHNow = crouchH + (r.jumpPeakCm - crouchH) * Math.sin(u * Math.PI);
      } else if (s.jumpTimer < 0.90) {
        const u = (s.jumpTimer - 0.62) / 0.28;
        cmdHNow = crouchH + (targetH - crouchH) * u;
      } else {
        s.jumpTimer = -1.0;
      }
    }

    // 一阶/二阶平滑动力学近似响应（仅用于架构预览与遥测联动）
    const grip = Math.min(1.0, Math.max(0.45, this.cmd.friction));
    s.vx += (targetVx + s.pushVel - s.vx) * Math.min(1.0, 7.5 * grip * dt);
    s.wz += (targetWz - s.wz) * Math.min(1.0, 9.0 * dt);
    s.pushVel *= Math.exp(-5.0 * dt);
    s.x += s.vx * dt;
    s.yaw += s.wz * dt;

    const kSpring = 180.0;
    const kDamp = 22.0;
    const accH = kSpring * (cmdHNow - s.hCm) - kDamp * s.vzCm;
    s.vzCm += accH * dt;
    s.hCm = Math.max(r.hMinCm * 0.75, s.hCm + s.vzCm * dt);
    s.peakHCm = Math.max(s.peakHCm, s.hCm);

    const targetPitch = (targetVx - s.vx) * 0.08;
    s.pitchRad += (targetPitch - s.pitchRad) * Math.min(1.0, 8.0 * dt);

    this.historyTarget.push(cmdHNow);
    this.historyActual.push(s.hCm);
    if (this.historyTarget.length > 140) {
      this.historyTarget.shift();
      this.historyActual.shift();
    }

    if (this.onTelemetry) {
      this.onTelemetry({
        t: s.t,
        vx: s.vx,
        wz: s.wz,
        hCm: s.hCm,
        targetVx,
        targetWz,
        targetH: cmdHNow,
        peakHCm: s.peakHCm,
        falls: s.falls,
      });
    }
  }

  _renderStage() {
    const ctx = this.simCtx;
    const W = this.simCanvas.width;
    const H = this.simCanvas.height;
    const r = this.robot;
    const s = this.state;

    ctx.clearRect(0, 0, W, H);

    // 摄影棚渐变背景
    const bg = ctx.createLinearGradient(0, 0, 0, H);
    bg.addColorStop(0, "#f8fafc");
    bg.addColorStop(0.62, "#eef3f9");
    bg.addColorStop(1, "#dde7f3");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, W, H);

    // 透视棋盘格地面（随机器人水平位移滚动）
    const groundY = H * 0.74;
    ctx.save();
    ctx.strokeStyle = "rgba(100, 116, 139, 0.22)";
    ctx.lineWidth = 1;
    const shift = ((s.x * 75) % 64 + 64) % 64;
    for (let gx = -W; gx < W * 2; gx += 64) {
      const xTop = W * 0.5 + (gx - shift - W * 0.5) * 0.35;
      ctx.beginPath();
      ctx.moveTo(xTop, groundY - 40);
      ctx.lineTo(gx - shift, H);
      ctx.stroke();
    }
    for (let i = 0; i <= 6; i++) {
      const y = groundY - 40 + (H - (groundY - 40)) * Math.pow(i / 6, 1.45);
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(W, y);
      ctx.stroke();
    }
    ctx.restore();

    // 针对程序化地形动作绘制对应障碍示意图（飞坡 / 上台阶 / 两级等高台阶 80cm / 跳横板）
    this._renderProceduralTerrainOverlay(ctx, W, groundY);

    // 计算腾空离地视觉高度与投影缩放
    const liftPx = Math.max(0, (s.hCm - r.zStandCm) * 4.2);
    const crouchPx = Math.min(0, (s.hCm - r.zStandCm) * 2.2);
    const cx = W * 0.5;
    const cy = groundY - 92 - liftPx - crouchPx;

    // 地面动态投影（离地越高投影越淡、越散）
    const shadowScale = Math.max(0.45, 1.0 - liftPx / 260);
    ctx.save();
    ctx.fillStyle = `rgba(15, 23, 42, ${(0.20 * shadowScale).toFixed(3)})`;
    ctx.beginPath();
    ctx.ellipse(cx, groundY + 12, 92 * shadowScale, 20 * shadowScale, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    // 高度标尺参考线
    if (liftPx > 8) {
      ctx.save();
      ctx.setLineDash([5, 5]);
      ctx.strokeStyle = "#0071e3";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(cx + 122, groundY + 10);
      ctx.lineTo(cx + 122, cy + 56);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#0071e3";
      ctx.font = "700 13px sans-serif";
      const airText = window.RAPIDWM_I18N ? window.RAPIDWM_I18N.t("st_2d_air", (s.hCm - r.zStandCm).toFixed(1)) : `腾空 +${(s.hCm - r.zStandCm).toFixed(1)} 厘米`;
      ctx.fillText(airText, cx + 132, (groundY + cy + 66) * 0.5);
      ctx.restore();
    }

    // 绘制选中机型的预览卡片（带俯仰、自转视觉反馈与毛玻璃边框）
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(s.pitchRad);
    const spinScaleX = 1.0 - 0.14 * Math.abs(Math.sin(s.yaw * 0.7));
    ctx.scale(spinScaleX, 1.0);

    const cardW = 240;
    const cardH = 176;
    ctx.shadowColor = "rgba(15, 23, 42, 0.16)";
    ctx.shadowBlur = 24;
    ctx.shadowOffsetY = 10;
    ctx.fillStyle = "rgba(255, 255, 255, 0.94)";
    this._roundRect(ctx, -cardW / 2, -cardH / 2, cardW, cardH, 16);
    ctx.fill();
    ctx.shadowColor = "transparent";

    if (this.thumbLoaded) {
      ctx.save();
      this._roundRect(ctx, -cardW / 2 + 6, -cardH / 2 + 6, cardW - 12, cardH - 12, 12);
      ctx.clip();
      ctx.drawImage(this.thumbImg, -cardW / 2 + 6, -cardH / 2 + 6, cardW - 12, cardH - 12);
      ctx.restore();
    }
    ctx.strokeStyle = liftPx > 10 ? "#0071e3" : "rgba(255, 255, 255, 0.95)";
    ctx.lineWidth = liftPx > 10 ? 2.5 : 1.5;
    this._roundRect(ctx, -cardW / 2, -cardH / 2, cardW, cardH, 16);
    ctx.stroke();
    ctx.restore();

    // 底部架构提示浮条（动态测量文字宽度，彻底杜绝溢出）
    ctx.save();
    ctx.font = "600 12px sans-serif";
    const rName = window.RAPIDWM_I18N ? window.RAPIDWM_I18N.pick(r, "name") : r.name;
    const statusMsg = window.RAPIDWM_I18N ? window.RAPIDWM_I18N.t("st_2d_banner", rName) : `当前：${r.name} · 2D 回退预览（点击「重载 3D 引擎」恢复 MuJoCo WASM 实时物理）`;
    const pillW = Math.min(W - 32, ctx.measureText(statusMsg).width + 26);
    ctx.fillStyle = "rgba(15, 23, 42, 0.76)";
    this._roundRect(ctx, 16, H - 40, pillW, 28, 14);
    ctx.fill();
    ctx.fillStyle = "#f8fafc";
    ctx.fillText(statusMsg, 29, H - 22);
    ctx.restore();
  }

  _renderTelemetry() {
    const ctx = this.telCtx;
    const W = this.telCanvas.width;
    const H = this.telCanvas.height;
    const r = this.robot;
    ctx.clearRect(0, 0, W, H);

    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, W, H);

    // 网格线
    ctx.strokeStyle = "rgba(148, 163, 184, 0.25)";
    ctx.lineWidth = 1;
    for (let i = 1; i <= 3; i++) {
      const y = (H * i) / 4;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(W, y);
      ctx.stroke();
    }

    const lo = Math.max(5, r.hMinCm * 0.75);
    const hi = Math.max(r.jumpPeakCm * 1.12, r.hMaxCm * 1.25);
    const mapY = (v) => H - 8 - ((v - lo) / Math.max(1, hi - lo)) * (H - 16);

    const drawLine = (arr, color, dashed = false) => {
      if (arr.length < 2) return;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = dashed ? 1.5 : 2.2;
      if (dashed) ctx.setLineDash([4, 4]);
      ctx.beginPath();
      for (let i = 0; i < arr.length; i++) {
        const x = (i / 139) * W;
        const y = mapY(arr[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();
    };

    drawLine(this.historyTarget, "#94a3b8", true);
    drawLine(this.historyActual, "#0071e3", false);
  }

  _renderProceduralTerrainOverlay(ctx, W, groundY) {
    const _t = (k) => (window.RAPIDWM_I18N ? window.RAPIDWM_I18N.t(k) : k);
    ctx.save();
    if (this.skill === "fly") {
      // 17° 飞坡 + 60cm 凹坑 + 对面高台
      ctx.fillStyle = "rgba(217, 119, 6, 0.25)";
      ctx.beginPath();
      ctx.moveTo(W * 0.22, groundY + 14);
      ctx.lineTo(W * 0.44, groundY - 46);
      ctx.lineTo(W * 0.44, groundY + 14);
      ctx.closePath();
      ctx.fill();
      ctx.fillStyle = "rgba(15, 23, 42, 0.16)";
      ctx.fillRect(W * 0.44, groundY + 4, W * 0.16, 26);
      ctx.fillStyle = "rgba(37, 99, 235, 0.20)";
      ctx.fillRect(W * 0.60, groundY - 20, W * 0.22, 34);
      ctx.fillStyle = "#334155";
      ctx.font = "600 12px sans-serif";
      ctx.fillText(_t("st_2d_fly"), W * 0.22, groundY + 46);
    } else if (this.skill === "stairs") {
      ctx.fillStyle = "rgba(22, 163, 74, 0.22)";
      for (let i = 0; i < 6; i++) {
        ctx.fillRect(W * 0.28 + i * 56, groundY + 14 - (i + 1) * 10, 56, (i + 1) * 10);
      }
      ctx.fillStyle = "#334155";
      ctx.font = "600 12px sans-serif";
      ctx.fillText(_t("st_2d_stairs"), W * 0.28, groundY + 46);
    } else if (this.skill === "step2") {
      // 两级等高台阶（20 cm + 20 cm，80 cm 踏面）
      ctx.fillStyle = "rgba(2, 132, 199, 0.24)";
      ctx.fillRect(W * 0.28, groundY - 22, 180, 36);
      ctx.fillStyle = "rgba(29, 78, 216, 0.26)";
      ctx.fillRect(W * 0.28 + 180, groundY - 58, 220, 72);
      ctx.fillStyle = "#1e3a8a";
      ctx.font = "700 12px sans-serif";
      ctx.fillText(_t("st_2d_step2"), W * 0.20, groundY + 46);
    } else if (this.skill === "gap") {
      // 16 cm 护沿通道 + 中间 27 cm 高 × 35 cm 宽横板
      ctx.fillStyle = "rgba(180, 155, 110, 0.26)";
      ctx.fillRect(W * 0.16, groundY - 20, W * 0.68, 34);
      ctx.fillStyle = "rgba(71, 85, 105, 0.42)";
      ctx.fillRect(W * 0.45, groundY - 46, 92, 60);
      ctx.strokeStyle = "#1e293b";
      ctx.lineWidth = 1.6;
      ctx.strokeRect(W * 0.45, groundY - 46, 92, 60);
      ctx.fillStyle = "#0f172a";
      ctx.font = "700 12px sans-serif";
      ctx.fillText(_t("st_2d_gap"), W * 0.24, groundY + 46);
    }
    ctx.restore();
  }

  _roundRect(ctx, x, y, w, h, rad) {
    const r = Math.min(rad, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }
}

window.WheelLegBrowserRuntime = WheelLegBrowserRuntime;
