// 全中文项目主页主控脚本：导航栏联动、滚动动效、9 机型切换、9 大能力解锁时间线与开源来源表

(function () {
  const DATA = window.WHEELLEG_DATA;
  const $ = (id) => document.getElementById(id);

  // 1. 悬浮导航栏自动隐藏 + 滚动高亮
  const navbar = $("navbar");
  const navLinks = Array.from(document.querySelectorAll("#navLinks a"));
  let lastY = window.scrollY;
  window.addEventListener("scroll", () => {
    const y = window.scrollY;
    if (y > 140 && y > lastY + 8) navbar.classList.add("away");
    else if (y < lastY - 6 || y < 80) navbar.classList.remove("away");
    lastY = y;

    const secs = ["speed", "showcase", "playground", "method", "sources"];
    let cur = "";
    for (const id of secs) {
      const el = $(id);
      if (el && el.getBoundingClientRect().top <= 160) cur = id;
    }
    navLinks.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === `#${cur}`));
  }, { passive: true });

  // 2. 滚动淡入与耗时条动画
  const io = new IntersectionObserver((entries) => {
    entries.forEach((en) => {
      if (!en.isIntersecting) return;
      en.target.classList.add("in");
      if (en.target.id === "speedBars") {
        en.target.querySelectorAll(".bar-fill").forEach((bar) => {
          bar.style.width = bar.dataset.width || "0%";
        });
      }
      io.unobserve(en.target);
    });
  }, { threshold: 0.14 });
  document.querySelectorAll(".rv").forEach((el) => io.observe(el));

  // 3. 初始化 9 款轮腿交互式在线仿真舞台（MuJoCo WASM + ONNX 3D 真物理 + 仿真视频双切）
  const slVx = $("slVx"), slWz = $("slWz"), slH = $("slH"), slFric = $("slFric");
  const valVx = $("valVx"), valWz = $("valWz"), valH = $("valH"), valFric = $("valFric");
  const sim3dCanvas = $("sim3dCanvas");
  const sim2dCanvas = $("simCanvas");
  const robotDemoVideo = $("robotDemoVideo");
  const btnToggleVideo = $("btnToggleVideo");
  let showingRobotVideo = false;

  const setEngineStatus = (st, msg) => {
    $("engineStatusPill").className = `hud-pill ${st === "live" ? "status-ready" : "status-slot"}`;
    $("engineStatusText").textContent = msg;
  };

  const runtime = new window.WheelLegBrowserRuntime(
    sim2dCanvas,
    $("telCanvas"),
    (tel) => {
      $("simClock").textContent = `${tel.t.toFixed(2)} 秒`;
      $("telPeak").textContent = `峰值 ${tel.peakHCm.toFixed(1)} 厘米`;
      $("roVx").textContent = `${tel.vx >= 0 ? "+" : ""}${tel.vx.toFixed(2)} 米/秒`;
      $("roHeight").textContent = `${tel.hCm.toFixed(1)} 厘米`;
      if (runtime.skill !== "manual" || runtime._kbDriving) {
        slVx.value = tel.targetVx.toFixed(2);
        slWz.value = tel.targetWz.toFixed(1);
        slH.value = tel.targetH.toFixed(1);
        valVx.textContent = `${tel.targetVx >= 0 ? "+" : ""}${tel.targetVx.toFixed(2)} 米/秒`;
        valWz.textContent = `${tel.targetWz >= 0 ? "+" : ""}${tel.targetWz.toFixed(1)} 弧度/秒`;
        valH.textContent = `${tel.targetH.toFixed(1)} 厘米`;
      }
    },
    sim3dCanvas,
    setEngineStatus
  );

  function applyViewportMode() {
    if (showingRobotVideo) {
      sim3dCanvas.style.display = "none";
      sim2dCanvas.style.display = "none";
      robotDemoVideo.style.display = "block";
      if (activeRobot?.video && robotDemoVideo.getAttribute("src") !== activeRobot.video) {
        robotDemoVideo.src = activeRobot.video;
        robotDemoVideo.poster = activeRobot.thumb;
        robotDemoVideo.load();
        robotDemoVideo.play().catch(() => {});
      }
      btnToggleVideo.textContent = "切回 3D 真物理";
    } else {
      robotDemoVideo.pause();
      robotDemoVideo.style.display = "none";
      if (runtime.mode === "wasm_live") {
        sim3dCanvas.style.display = "block";
        sim2dCanvas.style.display = "none";
        runtime.liveCtrl?.resize();
      } else {
        sim3dCanvas.style.display = "none";
        sim2dCanvas.style.display = "block";
      }
      btnToggleVideo.textContent = "切换仿真视频";
    }
  }

  const robotGrid = $("robotGrid");
  let activeRobot = DATA.robots[0];

  function updateSkillLabels(robot, meta = null) {
    const p = runtime.getSkillParams(robot, meta);
    const skLabels = {
      jump: "原地跳跃",
      sprint: `前进与助跑跳（${p.sprintVx.toFixed(2)} m/s）`,
      fly: `飞坡跨坑（${robot.id === "wheelbipe_v14_2" ? "17° / 60 cm" : `${p.flyVx.toFixed(2)} m/s`}）`,
      ramp: `24° 陡坡直上（${p.rampVx.toFixed(2)} m/s）`,
      stairs: robot.id === "wheelbipe_v14_2" ? "连续上台阶（2.5 cm × 8）" : "连续上台阶（8 级缓阶梯）",
      step2: robot.id === "wheelbipe_v14_2" ? "跳两级台阶（20+20 cm · 间隔 80 cm）" : "跳两级台阶（双级连续跳）",
      gap: robot.id === "wheelbipe_v14_2" ? "跳横板（27×35 cm）" : "跳横板",
      spin: `倒车与小陀螺（±${p.spinWz.toFixed(1)} rad/s）`,
      height: `连续变腿（${p.hMinCm.toFixed(0)}–${p.hMaxCm.toFixed(0)} cm）`,
      manual: "手动键盘遥控",
    };
    $("skillTabs").querySelectorAll("button[data-skill]").forEach((b) => {
      if (skLabels[b.dataset.skill]) b.textContent = skLabels[b.dataset.skill];
    });
  }

  runtime.onMetaLoaded = (robot, meta) => {
    if (robot && activeRobot && robot.id === activeRobot.id) {
      updateSkillLabels(robot, meta);
    }
  };

  function selectRobot(robot) {
    activeRobot = robot;
    robotGrid.querySelectorAll(".robot-card").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.rid === robot.id);
    });
    slVx.min = (-robot.vxMax).toFixed(1);
    slVx.max = robot.vxMax.toFixed(1);
    slWz.min = (-robot.wzMax).toFixed(1);
    slWz.max = robot.wzMax.toFixed(1);
    slH.min = robot.hMinCm.toFixed(1);
    slH.max = robot.hMaxCm.toFixed(1);
    slH.value = robot.zStandCm.toFixed(1);

    const statusForSim = String(robot.status || "").replace(/\s*·\s*离地\s*[\d.]+\s*cm/g, "");
    $("robotMetaChips").innerHTML = `
      <span class="chip">${robot.trainTime}</span>
      <span class="chip muted">${robot.dof}</span>
      <span class="chip ${robot.ready ? "good" : "amber"}">${statusForSim}</span>
    `;
    $("roTime").textContent = robot.trainTime;
    $("roTimeSub").textContent = "单卡 RTX 4090 世界模型";
    $("roSpec").textContent = `${robot.massKg} 千克`;
    $("roSpecSub").textContent = robot.topology;
    $("roVxSub").textContent = `速度包线 ±${robot.vxMax.toFixed(1)} 米/秒 · 自转 ±${robot.wzMax.toFixed(1)} 弧度/秒`;
    $("roHeightSub").textContent = `站立 ${robot.zStandCm.toFixed(1)} 厘米 · 腿高范围 ${robot.hMinCm.toFixed(0)}–${robot.hMaxCm.toFixed(0)} 厘米`;
    $("modelDropPath").textContent = `models/${robot.id}/ (model.xml · policy_fast.onnx · meta.json)`;

    updateSkillLabels(robot, null);

    setEngineStatus("loading", `正在装载 ${robot.shortName} 的 MuJoCo WASM + ONNX 模型...`);
    runtime.setRobot(robot);
    if (showingRobotVideo && robot.video) {
      robotDemoVideo.src = robot.video;
      robotDemoVideo.poster = robot.thumb;
      robotDemoVideo.load();
      robotDemoVideo.play().catch(() => {});
    }
  }

  DATA.robots.forEach((r) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "robot-card";
    btn.dataset.rid = r.id;
    btn.innerHTML = `
      <div class="robot-thumb"><img src="${r.thumb}" alt="${r.name}" loading="lazy" /></div>
      <div class="robot-name">${r.shortName}</div>
      <div class="robot-sub num">${r.trainTime}</div>
    `;
    btn.addEventListener("click", () => selectRobot(r));
    robotGrid.appendChild(btn);
  });

  // 技能切换、双权重热切换与滑块绑定
  $("skillTabs").addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-skill]");
    if (!btn) return;
    $("skillTabs").querySelectorAll("button").forEach((b) => b.classList.toggle("active", b === btn));
    runtime.setSkill(btn.dataset.skill);
  });

  const weightTabs = $("weightTabs");
  if (weightTabs) {
    weightTabs.addEventListener("click", async (e) => {
      const btn = e.target.closest("button[data-weight]");
      if (!btn) return;
      weightTabs.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b === btn));
      await runtime.setWeightTier(btn.dataset.weight);
    });
  }

  const switchToManual = (opts = {}) => {
    if (runtime.skill === "manual") return;
    $("skillTabs").querySelectorAll("button").forEach((b) => {
      b.classList.toggle("active", b.dataset.skill === "manual");
    });
    runtime.setSkill("manual", opts);
  };
  runtime.onAutoManual = switchToManual;
  runtime.onResetUI = ({ vx = 0, wz = 0, hCm, friction = 1.0 }) => {
    const hVal = typeof hCm === "number" ? hCm : (activeRobot?.zStandCm || 29.5);
    slVx.value = vx.toFixed(2);
    slWz.value = wz.toFixed(1);
    slH.value = hVal.toFixed(1);
    slFric.value = friction.toFixed(2);
    valVx.textContent = `${vx >= 0 ? "+" : ""}${vx.toFixed(2)} 米/秒`;
    valWz.textContent = `${wz >= 0 ? "+" : ""}${wz.toFixed(1)} 弧度/秒`;
    valH.textContent = `${hVal.toFixed(1)} 厘米`;
    valFric.textContent = friction.toFixed(2);
  };

  slVx.addEventListener("input", () => {
    const v = parseFloat(slVx.value);
    switchToManual();
    slVx.value = v.toFixed(2);
    valVx.textContent = `${v >= 0 ? "+" : ""}${v.toFixed(2)} 米/秒`;
    runtime.setCommand({ vx: v });
  });
  slWz.addEventListener("input", () => {
    const v = parseFloat(slWz.value);
    switchToManual();
    slWz.value = v.toFixed(1);
    valWz.textContent = `${v >= 0 ? "+" : ""}${v.toFixed(1)} 弧度/秒`;
    runtime.setCommand({ wz: v });
  });
  slH.addEventListener("input", () => {
    const v = parseFloat(slH.value);
    switchToManual();
    slH.value = v.toFixed(1);
    valH.textContent = `${v.toFixed(1)} 厘米`;
    runtime.setCommand({ hCm: v });
  });
  slFric.addEventListener("input", () => {
    const v = parseFloat(slFric.value);
    valFric.textContent = v.toFixed(2);
    runtime.setCommand({ friction: v });
  });

  $("btnPlayPause").addEventListener("click", (e) => {
    const next = !runtime.playing;
    runtime.setPlaying(next);
    e.target.textContent = next ? "暂停" : "继续";
    e.target.classList.toggle("active", next);
  });
  $("btnJumpTrigger").addEventListener("click", () => runtime.triggerJump());
  $("btnPushTrigger").addEventListener("click", () => runtime.triggerPush());
  $("btnResetSim").addEventListener("click", () => runtime.reset());
  btnToggleVideo.addEventListener("click", () => {
    showingRobotVideo = !showingRobotVideo;
    applyViewportMode();
  });
  $("btnTryLoadWasm").addEventListener("click", async () => {
    showingRobotVideo = false;
    applyViewportMode();
    const res = await runtime.tryActivateLiveWasm();
    setEngineStatus(res.ok ? "live" : "fallback", res.reason);
  });

  selectRobot(DATA.robots[0]);
  runtime.start();

  // 4. 华南虎开源轮腿（SCUT）9 大分项演示 / 完整连播 / 九款 3×3 同框合集切换
  let curVer = "ch";
  let curCh = 0;
  function renderShowcase() {
    const v = DATA.showcaseVersions[curVer] || DATA.showcaseVersions.ch;
    $("verSummary").textContent = v.summary;
    $("showcaseBadge").textContent = v.badge;
    const pills = $("chapterPills");
    pills.innerHTML = "";
    if (curCh >= v.chapters.length) curCh = 0;
    v.chapters.forEach((c, i) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = `chapter-pill ${i === curCh ? "active" : ""}`;
      b.textContent = c.title;
      b.addEventListener("click", () => { curCh = i; renderShowcase(); });
      pills.appendChild(b);
    });
    const ch = v.chapters[curCh];
    const vid = $("showcaseVideo");
    if (vid) {
      if (vid.getAttribute("src") !== ch.video) {
        vid.src = ch.video;
        vid.poster = ch.poster;
        vid.load();
        vid.play().catch(() => {});
      }
    }
    const capTitle = $("showcaseCapTitle");
    if (capTitle) capTitle.textContent = ch.title;
    const capMetric = $("showcaseCapMetric");
    if (capMetric) capMetric.textContent = ch.metric;
  }
  $("verTabs").addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-ver]");
    if (!btn) return;
    $("verTabs").querySelectorAll("button").forEach((b) => b.classList.toggle("active", b === btn));
    curVer = btn.dataset.ver;
    curCh = 0;
    renderShowcase();
  });
  renderShowcase();

  // 5. 三项评测数据表（从上到下全部直接展示）
  const robotsBox = $("tableRobots");
  if (robotsBox) {
    const rows = DATA.robots.map((r, i) => `
      <tr>
        <td class="num">${i + 1}</td>
        <td><strong>${r.name}</strong></td>
        <td class="num">${r.massKg} 千克</td>
        <td>${r.topology} · ${r.dof}</td>
        <td class="num">${r.trainTime}</td>
        <td><span class="chip ${r.ready ? "good" : "amber"}">${r.status}</span></td>
      </tr>
    `).join("");
    robotsBox.innerHTML = `
      <table>
        <thead><tr><th>序号</th><th>机型名称</th><th>质量</th><th>构型与自由度</th><th>训练耗时</th><th>实测指标</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>`;
  }

  const ablationBox = $("tableAblation");
  if (ablationBox) {
    const rows = DATA.ablationRows.map((row) => `
      <tr><td><strong>${row[0]}</strong></td><td>${row[1]}</td><td class="num">${row[2]}</td><td class="num"><strong>${row[3]}</strong></td><td><span class="chip good">${row[4]}</span></td></tr>
    `).join("");
    ablationBox.innerHTML = `
      <table>
        <thead><tr><th>配置方案</th><th>环境与世界模型规模</th><th>显存与功耗</th><th>从零收敛耗时</th><th>25 项核心评测</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>`;
  }

  const drBox = $("tableDr");
  if (drBox) {
    const rows = DATA.drRows.map((row) => `
      <tr><td><strong>${row[0]}</strong></td><td class="num">${row[1]}</td></tr>
    `).join("");
    drBox.innerHTML = `
      <table>
        <thead><tr><th>域随机化维度</th><th>训练随机范围</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>`;
  }

  // 5b. 渲染同一模型 9 大能力解锁时间线（点击卡片联动切换对应能力展示）
  const tlGrid = $("timelineGrid");
  if (tlGrid && DATA.unlockTimeline) {
    tlGrid.innerHTML = DATA.unlockTimeline.map((item, idx) => `
      <button type="button" class="tl-node ${item.pending ? "pending" : ""}" data-tl-idx="${idx}">
        <span class="tl-step">${item.step}</span>
        <div class="tl-title">${item.title}</div>
        <div class="tl-time num">${item.time}</div>
        <div class="tl-desc">${item.desc}</div>
      </button>
    `).join("");
    tlGrid.addEventListener("click", (e) => {
      const card = e.target.closest("button[data-tl-idx]");
      if (!card) return;
      const item = DATA.unlockTimeline[Number(card.dataset.tlIdx)];
      if (!item) return;
      if (typeof item.chapterIdx === "number") {
        curVer = "ch";
        $("verTabs").querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.ver === "ch"));
        curCh = item.chapterIdx;
        renderShowcase();
      }
      if (item.skill) {
        $("skillTabs").querySelectorAll("button").forEach((b) => {
          b.classList.toggle("active", b.dataset.skill === item.skill);
        });
        runtime.setSkill(item.skill);
      }
      $("showcase").scrollIntoView({ behavior: "smooth", block: "start" });
    });
  }

  // 5c. 渲染参考论文/开源代码卡片（极简：仅标题与网址）与 9 款轮腿机械结构来源表（无质量列、构型去括号）
  const refGrid = $("refGrid");
  if (refGrid && DATA.paperAndCodeRefs) {
    refGrid.innerHTML = DATA.paperAndCodeRefs.map((ref) => `
      <a class="glass-card ref-card ref-card-min" href="${ref.url}" target="_blank" rel="noopener">
        <h4>${ref.name}</h4>
        <span class="ref-link">${ref.url} ↗</span>
      </a>
    `).join("");
  }
  const mechTable = $("mechSourceTable");
  if (mechTable) {
    const cleanTopo = (s) => String(s || "").replace(/[（(][^）)]*[）)]/g, "").trim();
    const rows = DATA.robots.map((r, i) => `
      <tr>
        <td class="num">${i + 1}</td>
        <td><strong>${r.name}</strong></td>
        <td>${cleanTopo(r.topology)}</td>
        <td><a class="ref-link" href="${r.upstream}" target="_blank" rel="noopener">查看上游仓库 ↗</a></td>
      </tr>
    `).join("");
    mechTable.innerHTML = `
      <table>
        <thead><tr><th>序号</th><th>机型名称</th><th>机械构型</th><th>机械结构上游仓库</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>`;
  }

  // 5d. AnyMotion 风格：闭环严格通过率 vs 训练时长交互曲线图
  (function initPassRateCurves() {
    const svg = $("curveSvg");
    const tip = $("curveTooltip");
    const legend = $("curveLegend");
    const filterTabs = $("curveFilterTabs");
    if (!svg || !tip || !legend) return;

    const COLORS = {
      wheelbipe_v14_2: "#0071e3",
      limx_tron1_wf: "#0284c7",
      limx_tron2_wf: "#38bdf8",
      ddt_tita: "#2563eb",
      mondo_beni: "#0ea5e9",
      rm_cyclbot: "#334155",
      rm_seribot: "#475569",
      cod_rm2026_balance: "#1e293b",
      fudan_infantry_v4: "#64748b",
    };

    let curveData = null;
    let activeFamily = "all";
    let hoveredRid = null;

    function renderCurves() {
      if (!curveData) return;
      const items = Object.values(curveData).filter((d) => activeFamily === "all" || d.family === activeFamily);
      const W = 1120, H = 340, padL = 56, padR = 26, padT = 22, padB = 42;
      const plotW = W - padL - padR, plotH = H - padT - padB;
      const maxMin = Math.max(2.0, ...items.flatMap((d) => d.points.map((p) => p.min)));
      const xMax = Math.ceil(maxMin * 5) / 5;
      const sx = (m) => padL + (m / xMax) * plotW;
      const sy = (pct) => padT + (1 - pct / 100) * plotH;

      const parts = [];
      // 水平网格与 Y 轴刻度 (0%..100%)
      for (const yv of [0, 25, 50, 75, 100]) {
        const yy = sy(yv);
        parts.push(`<line x1="${padL}" y1="${yy.toFixed(1)}" x2="${W - padR}" y2="${yy.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`);
        parts.push(`<text x="${padL - 10}" y="${(yy + 4).toFixed(1)}" text-anchor="end" fill="#64748b" font-size="11.5" font-family="var(--font-mono)">${yv}%</text>`);
      }
      // 垂直 X 轴刻度
      const xStep = xMax <= 2.4 ? 0.4 : 0.5;
      for (let xm = 0; xm <= xMax + 1e-6; xm += xStep) {
        const xx = sx(xm);
        parts.push(`<line x1="${xx.toFixed(1)}" y1="${padT}" x2="${xx.toFixed(1)}" y2="${H - padB}" stroke="#f1f5f9" stroke-width="1"/>`);
        parts.push(`<text x="${xx.toFixed(1)}" y="${H - 16}" text-anchor="middle" fill="#64748b" font-size="11.5" font-family="var(--font-mono)">${xm.toFixed(1)} min</text>`);
      }

      // 首次达到最高通过率的虚线标记
      items.forEach((d) => {
        const col = COLORS[d.id] || "#0071e3";
        const bestPt = d.points.find((p) => p.passed === d.best_passed && p.iter > 0);
        if (bestPt) {
          const bx = sx(bestPt.min), by = sy(bestPt.pct);
          parts.push(`<line x1="${bx.toFixed(1)}" y1="${by.toFixed(1)}" x2="${bx.toFixed(1)}" y2="${H - padB}" stroke="${col}" stroke-width="1" stroke-dasharray="3 4" opacity="0.45"/>`);
        }
      });

      // 折线与交互圆点
      items.forEach((d) => {
        const col = COLORS[d.id] || "#0071e3";
        const isHi = !hoveredRid || hoveredRid === d.id;
        const ptsAttr = d.points.map((p) => `${sx(p.min).toFixed(1)},${sy(p.pct).toFixed(1)}`).join(" ");
        parts.push(`<polyline fill="none" stroke="${col}" stroke-width="${hoveredRid === d.id ? 3.2 : 2.1}" stroke-linecap="round" stroke-linejoin="round" opacity="${isHi ? 0.95 : 0.22}" points="${ptsAttr}"/>`);
        d.points.forEach((p, pi) => {
          if (p.iter === 0) return;
          const cx = sx(p.min), cy = sy(p.pct);
          parts.push(`<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${hoveredRid === d.id ? 4.5 : 3.2}" fill="${col}" stroke="#fff" stroke-width="1.5" opacity="${isHi ? 1 : 0.25}" data-rid="${d.id}" data-pi="${pi}" style="cursor:pointer;"/>`);
          parts.push(`<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="10" fill="transparent" data-rid="${d.id}" data-pi="${pi}" style="cursor:pointer;"/>`);
        });
      });

      svg.innerHTML = parts.join("");
      legend.innerHTML = items.map((d) => {
        const col = COLORS[d.id] || "#0071e3";
        return `<span class="curve-leg-item" data-rid="${d.id}"><i style="background:${col}"></i><strong>${d.name}</strong><em class="num">${d.best_passed}/25 · ${d.pick_min.toFixed(2)}m</em></span>`;
      }).join("");
    }

    svg.addEventListener("mousemove", (e) => {
      const c = e.target.closest("circle[data-rid]");
      if (!c || !curveData) {
        if (hoveredRid) { hoveredRid = null; tip.style.display = "none"; renderCurves(); }
        return;
      }
      const d = curveData[c.dataset.rid];
      const p = d?.points[Number(c.dataset.pi)];
      if (!d || !p) return;
      if (hoveredRid !== d.id) { hoveredRid = d.id; renderCurves(); }
      const stageRect = $("curveStage").getBoundingClientRect();
      const left = Math.min(stageRect.width - 230, Math.max(12, e.clientX - stageRect.left + 14));
      const top = Math.max(10, e.clientY - stageRect.top - 78);
      tip.style.left = `${left}px`;
      tip.style.top = `${top}px`;
      tip.style.display = "block";
      tip.innerHTML = `
        <div class="ct-head">${d.name} · iter ${p.iter}</div>
        <div class="ct-val num">${p.passed}/${p.total} 严格通过（${p.pct.toFixed(0)}%）</div>
        <div class="ct-sub num">${p.min.toFixed(2)} 分钟 · 最佳 ${d.best_passed}/25${p.jump_clr_cm != null ? ` · 离地 ${p.jump_clr_cm} cm` : ""}</div>
      `;
    });
    svg.addEventListener("mouseleave", () => {
      hoveredRid = null;
      tip.style.display = "none";
      renderCurves();
    });
    filterTabs?.addEventListener("click", (e) => {
      const b = e.target.closest("button[data-family]");
      if (!b) return;
      filterTabs.querySelectorAll("button").forEach((el) => el.classList.toggle("active", el === b));
      activeFamily = b.dataset.family;
      hoveredRid = null;
      tip.style.display = "none";
      renderCurves();
    });

    fetch("assets/pass_rate_curves.json?v=20261228u", { cache: "no-store" })
      .then((r) => (r.ok ? r.json() : null))
      .then((j) => {
        if (j && Object.keys(j).length > 0) {
          curveData = j;
          renderCurves();
        }
      })
      .catch(() => {});
  })();

  // 移动端（iOS Safari / 微信内置浏览器 / 安卓浏览器）视口精准播停 + 自动播放守护器
  // 仅播放当前视口内可见视频、离开视口自动暂停，彻底避免手机同时硬解多路 1080p 视频抢爆解码器槽位
  (function initMobileAutoplay() {
    const autoVideos = Array.from(document.querySelectorAll("video[autoplay]"));
    if (!autoVideos.length) return;
    const visibleSet = new Set();

    const prep = (v) => {
      v.muted = true;
      v.defaultMuted = true;
      v.playsInline = true;
      v.setAttribute("muted", "");
      v.setAttribute("playsinline", "");
      v.setAttribute("webkit-playsinline", "true");
      v.setAttribute("x5-playsinline", "true");
    };

    const isInView = (v) => {
      if (!v || v.offsetParent === null || v.style.display === "none") return false;
      const r = v.getBoundingClientRect();
      const vh = window.innerHeight || document.documentElement.clientHeight || 800;
      return r.bottom > -120 && r.top < vh + 120;
    };

    const tryPlay = (v) => {
      if (!v || v.style.display === "none" || v.offsetParent === null) return;
      prep(v);
      if (v.readyState === 0 && v.preload === "metadata") {
        v.preload = "auto";
      }
      if (!v.paused && v.readyState >= 2) return;
      const p = v.play();
      if (p && typeof p.catch === "function") {
        p.catch(() => {});
      }
    };

    const playVisible = () => {
      autoVideos.forEach((v) => {
        if (visibleSet.has(v) || isInView(v)) {
          visibleSet.add(v);
          tryPlay(v);
        }
      });
    };

    autoVideos.forEach((v) => {
      prep(v);
      if (isInView(v)) visibleSet.add(v);
      v.addEventListener("loadeddata", () => { if (visibleSet.has(v) || isInView(v)) tryPlay(v); });
      v.addEventListener("canplay", () => { if (visibleSet.has(v) || isInView(v)) tryPlay(v); });
      v.addEventListener("click", () => { if (v.paused) tryPlay(v); });
    });

    // 1) 首屏加载优先播当前视口可见视频（不再一次性唤醒屏幕外全部视频）
    playVisible();
    window.addEventListener("load", playVisible, { once: true });

    // 2) 微信内置浏览器自动播事件
    document.addEventListener("WeixinJSBridgeReady", playVisible, false);

    // 3) 视口观察：滚入即播、滚出即停，确保手机端硬解槽位始终充裕
    if ("IntersectionObserver" in window) {
      const vio = new IntersectionObserver(
        (entries) => {
          entries.forEach((e) => {
            const v = e.target;
            if (e.isIntersecting) {
              visibleSet.add(v);
              tryPlay(v);
            } else {
              visibleSet.delete(v);
              if (!v.paused && v.id !== "robotDemoVideo") v.pause();
            }
          });
        },
        { rootMargin: "120px 0px", threshold: 0.01 }
      );
      autoVideos.forEach((v) => vio.observe(v));
    }

    // 4) 任意轻触/滑动结束瞬间解锁当前可见视频（兼容 iOS 低电量模式与严控自动播放的国产手机浏览器）
    const unlockGesture = () => { playVisible(); };
    ["touchstart", "touchend", "pointerdown", "click"].forEach((ev) =>
      window.addEventListener(ev, unlockGesture, { passive: true, capture: true })
    );

    // 5) 切回前台恢复可见视频播放
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) playVisible();
    });
  })();
})();
