// 中英双语国际化模块（Single Source of Truth）：支持 ?lang=en|zh、localStorage 记忆与无刷新实时切换

(function () {
  const STORAGE_KEY = "rapidwm_lang";

  const EVAL_URL = {
    zh: "https://github.com/RadiantForever/RapidWM_WheelLeg_RL/blob/main/docs/EVALUATION.md",
    en: "https://github.com/RadiantForever/RapidWM_WheelLeg_RL/blob/main/docs/EVALUATION_EN.md",
  };
  const REPO_URL = {
    zh: "https://github.com/RadiantForever/RapidWM_WheelLeg_RL",
    en: "https://github.com/RadiantForever/RapidWM_WheelLeg_RL",
  };

  const DICT = {
    zh: {
      page_title: "RapidWM_WheelLeg_RL · 世界模型轮腿训练框架",
      page_desc: "世界模型高速强化学习框架：单卡 RTX 4090 从零训练 1.5 分钟收敛，支持九款开源轮腿机器人浏览器在线实时物理仿真。",
      brand_sub: "世界模型轮腿训练框架",
      nav_01: "<em>01</em> 速度与时间线",
      nav_02: "<em>02</em> 能力实测",
      nav_03: "<em>03</em> 在线仿真",
      nav_04: "<em>04</em> 方法与数据",
      nav_05: "<em>05</em> 开源来源",
      nav_github: "GitHub 代码仓库",
      nav_try: "在线体验",

      hero_h1: '一个世界模型。<br /><span class="accent">九款轮腿机器人,2分钟训练多能力单策略模型</span>',
      hero_lede: '单卡 RTX 4090 从零训练 <span class="hl">1.50 分钟解锁多能力</span> · 显存占用 <span class="hl">3.6 GB</span> · <strong>九款开链与闭环轮腿</strong>零改代码通用跑通。',
      hero_author: "邱海宏 (Haihong Qiu)",
      hero_btn_repo: "GitHub 代码仓库 ↗",
      hero_btn_sim: "▶ 体验九款轮腿在线仿真",
      hero_btn_showcase: "查看分项演示与时间线",
      hero_btn_sources: "开源来源",
      hero_cap_1: "华南虎开源轮腿（SCUT）· 1.50 分钟解锁两级 80 cm 等高台阶连跳",
      hero_cap_2: "九款开源轮腿 3×3 同框实测 · 世界模型分钟级收敛",

      p1_top: "01 · 极速想象梯度训练",
      p1_badge: "单卡 4090",
      p1_h3: "1.50 分钟从零收敛",
      p1_p: "用紧凑神经网络世界模型在想象轨迹中直接反传策略梯度，打破传统强化学习小时级等待。",
      p2_top: "02 · 九大能力演示",
      p2_badge: "仿真评测",
      p2_h3: "1.50 分钟解锁多能力越障",
      p2_p: "同一策略覆盖 ±3.0 m/s 行进、跳跃、40 cm 盲下、24° 陡坡、60 cm 飞坡、两级台阶与横板跨越。",
      p3_top: "03 · 跨构型在线引擎",
      p3_badge: "浏览器实时仿真",
      p3_h3: "九款异构轮腿零改代码",
      p3_p: "统一声明式参数文件 + 通用可微正运动学自动标定，分钟级训练权重直接在网页运行真物理仿真。",
      link_detail: "查看详情 ↓",
      link_eval: "评测标准 ↗",
      link_repo: "代码仓库 ↗",

      sec1_eyebrow: "01 · 训练速度突破",
      sec1_h2: "不再需要堆叠算力，也不用干等几小时。",
      sec1_p: "下方<strong>世界模型</strong>的收敛速度与能力解锁时间线数据，均基于<strong>华南虎轮腿模型（SCUT wheeled-legged_RL）</strong>在单卡 RTX 4090 上实测测得（传统无模型 PPO 仅标注常见训练耗时量级，非华南虎模型 PPO 实测数据）：在全量域随机化（地面摩擦、质量缩放、质心偏移、电机延迟与周期外力推搡）全程开启的前提下，缩小并行环境与世界模型规模反而大幅提升梯度更新效率，单张消费级显卡即可在两分钟内跑出完整多能力策略。",

      bar1_title: "传统无模型强化学习（PPO · 常见量级参考）",
      bar1_sub: "数千并发环境 · 依赖海量采样（非华南虎实测）",
      bar1_val: "数小时 ~ 1 天",
      bar2_title: "SuperMimic-wheelbipe（早期世界模型开源版 · 2 万轮）",
      bar2_sub: "4096 环境 · 20,000 次迭代 · 仅含平地移动与小陀螺，不含跳跃与越障",
      bar2_val: "3.0 小时",
      bar3_title: "本框架 · 1024 环境中规模配置",
      bar3_sub: "768×3 世界模型 · 步长 16 · 6.2 GB / 230 W · 核心 25/25 全通",
      bar3_val: "4.6 分钟",
      bar4_title: "本框架 · 512 环境配置（默认）",
      bar4_sub: "512×3 世界模型 · 步长 16 · 3.6 GB / 148 W · 核心 25/25 全通",
      bar4_val: "1.50 分钟",

      kpi1_val: "1.50 分钟",
      kpi1_desc: "华南虎轮腿从零随机初始化到 25 项核心全通（90.2 秒）",
      kpi2_val: "3.6 GB",
      kpi2_desc: "RTX 4090 实测显存占用",
      kpi3_val: "9 款轮腿",
      kpi3_desc: "横跨 1.68 至 34.91 千克，新增机型仅配参数文件",
      kpi4_val: "0 摔倒",
      kpi4_desc: "跳跃、40 cm 高台盲下、24° 陡坡、60 cm 飞坡、20+20 cm 两级台阶与 27×35 cm 横板全覆盖",

      tl_eyebrow: "同一模型 · 单次从零训练 9 大能力解锁时间线",
      tl_p: "记录同一个网络从零训练过程中依次解锁 <strong>小陀螺/变腿 → 跳跃 → 上台阶 → 速度 → 高台盲下 → 陡坡 → 飞坡 → 跳横板（1.05 分钟）→ 跳两级台阶（1.50 分钟）</strong> 的精确时刻（点击任意卡片直达对应展示）。",
      tl_chip: "点击卡片直达展示",

      sec2_eyebrow: "02 · 华南虎开源轮腿（SCUT）分项实测",
      sec2_h2: "覆盖 ±3.0 m/s 速度、跳跃、60 cm 飞坡、20+20 cm 两级台阶与 27×35 cm 横板跨越。",
      ver_ch: "华南虎 9 大分项演示",
      ver_full: "完整 9 项连播",
      ver_all9: "九款轮腿 3×3 同框合集",

      sec3_eyebrow: "03 · 九款异构轮腿在线交互仿真",
      sec3_h2: "点击任意机型，实时下发速度、腿高、起跳与推搡。",
      sec3_p: "装载 <strong>1.20–2.01 分钟快速训练权重</strong>，点击机型即可启动 <strong>50 Hz 真物理 3D 实时闭环控制</strong>（支持鼠标拖拽旋转视角、滚轮缩放、WASD/QE/空格遥控、推搡与摩擦调节），也可一键切换观看仿真视频。",
      skill_picker_head: "点击选择仿真演示具体功能",
      btn_toggle_video_to_video: "切换仿真视频",
      btn_toggle_video_to_3d: "切回 3D 真物理",
      btn_reload_wasm: "重载 3D 引擎",
      btn_reset_sim: "重置姿态",
      btn_pause: "暂停",
      btn_resume: "继续",
      btn_jump: "立即起跳（空格）",
      btn_push: "施加外力推搡",
      hint_keys: "鼠标左键拖拽旋转 · 滚轮缩放 · 键盘 W/S/A/D/Q/E/空格 遥控",
      ctrl_head: "实时指令与环境扰动",
      sl_vx_label: "目标前进速度",
      sl_wz_label: "目标自转角速",
      sl_h_label: "目标机身腿高",
      sl_fric_label: "地面摩擦系数",
      tel_title: "实时高度跟踪（目标/实际）",
      model_pkg_title: "已装载真物理模型包",
      ro_time_k: "世界模型训练耗时",
      ro_time_sub: "单卡 RTX 4090 世界模型",
      ro_spec_k: "整机质量与机械构型",
      ro_vx_k: "实时跟踪速度",
      ro_height_k: "实时机身高度",

      sec4_eyebrow: "04 · 核心方法与多机型评测数据",
      sec4_h2: "四项核心设计，让任意轮腿几分钟跑出多能力的策略。",
      sec4_p: "不依赖特定机型解析动力学，从跨构型自动标定、半隐式世界模型反传、梯度稳控到全量域随机化端到端打通。",
      callout_tag: "无外置视觉 / 雷达 · 纯本体底层控制",
      callout_p: "<strong>纯本体底层运动策略（Proprioceptive Locomotion）</strong>：本框架训练的是无需相机、雷达或高程图的纯本体底层控制策略，仅依赖 IMU、关节状态与外部速度/腿高/起跳指令。机器人可纯盲通过陡坡、连续阶梯与 40 cm 高台盲下；面对两级台阶、横板或凹坑时，只需由操作手遥控或上层规划模块给出起跳时机指令，策略即可自主完成滞空姿态控制与盲落地缓冲，可直接作为实机遥控或上层视觉导航的执行底座。",

      m1_h3: "声明式参数配置 + 通用可微正运动学（DiffFK）",
      m1_p: "新增开链、四闭环、五连杆或线性气弹簧轮腿仅需填写一份 TOML 配置，框架自动完成闭环约束注入、无用自由度焊接与多高度重力沉降标定；纯 PyTorch 运动树正运动学实时提供防劈叉与轮底离地间隙梯度，彻底告别手写闭链逆解。",
      pipe1_t: "01 声明", pipe1_s: "填写关节与电机参数",
      pipe2_t: "02 编译", pipe2_s: "自动注入闭环与碰撞体",
      pipe3_t: "03 标定", pipe3_s: "重力沉降生成复位表",
      pipe4_t: "04 训练", pipe4_s: "零改代码直接开跑",

      m2_h3: "半隐式世界模型 + 16 步想象梯度反传",
      m2_p: "512 并行环境配合 512×3 轻量世界模型预测广义加速度残差，通过 SO(3) 指数映射积分保证姿态正交性并叠加 DiffFK 轮心几何一致性约束；策略在 16 步（0.32 s）想象轨迹直接反传解析梯度，结合 CUDA Graph 采集更新，单卡仅占 3.6 GB 显存。",
      m2_c1: "512 环境 · 512×3 WM",
      m2_c2: "SO(3) 半隐式积分",
      m2_c3: "16 步 BPTT",
      m2_c4: "DiffFK 几何一致损失",
      m2_c5: "CUDA Graph 零同步",

      m3_h3: "高稳定性梯度优化与精确镜像对称",
      m3_p: "融合 MuonAdam 混合优化器、按腿部位置与轮速分组的梯度幅值裁剪（ActionLayout）、双 Critic 下界与输入梯度平滑、步间中位数伴随梯度裁剪及梯度尖峰门控，并引入矢状面精确左右镜像对称增强，有效抑制大跳与越障时的梯度爆炸和腿部抖动。",
      m3_c1: "MuonAdam 混合优化",
      m3_c2: "双 Critic + 梯度平滑",
      m3_c3: "伴随裁剪 & 尖峰门控",
      m3_c4: "ActionLayout 分组限幅",
      m3_c5: "矢状面精确镜像对称",

      m4_h3: "电机外特性建模、跨尺度地形与六维域随机化",
      m4_p: "全流程集成四象限 PMSM 电机力矩-转速外特性限幅与按体型自动缩放的程序化越障地形（高台、坡道、飞坡、阶梯、两级台阶与横板），并在训练全程开启六维域随机化；策略仅依赖本体观测历史，训练完成即可一键导出 ONNX 与纯 C99 头文件。",
      m4_c1: "地面摩擦 0.55–1.35",
      m4_c2: "质量缩放 ±12%",
      m4_c3: "质心偏移 ±1.5 厘米",
      m4_c4: "电机 PD ±15%",
      m4_c5: "控制延迟 0–8 毫秒",
      m4_c6: "周期外力推搡",
      m4_c7: "PMSM 四象限限幅",

      curve_h3: "闭环严格通过率随训练时长变化曲线",
      curve_p: "每 200 轮实测检查点 · 单卡 RTX 4090 · 25 项多能力闭环严格评测 · 虚线标记首次达到 25/25 时刻，图例标注上线权重耗时",
      curve_all9: "全部 9 款",

      t1_title: "九款轮腿参数与训练状态",
      t1_chip: "测试平台：单卡 RTX 4090 (24 GB) · MuJoCo-Warp",
      t2_title: "收敛速度消融对比",
      t2_chip: "华南虎轮腿 · 单卡 RTX 4090",
      t3_title: "域随机化配置",
      t3_chip: "训练全程开启 · 六维域随机化",

      sec5_eyebrow: "05 · 参考论文、开源代码与机械结构来源",
      sec5_h2: "站在优秀开源生态的肩膀上",
      mech_table_title: "九款测试轮腿机械结构上游仓库",

      foot_title: "RapidWM_WheelLeg_RL（世界模型开源框架）",
      foot_repo: "GitHub 开源主仓",
      foot_thanks: "特别致谢：MuJoCo · MuJoCo Warp · BlinkMimic · SuperMimic · SuperMimic-wheelbipe · MimicNow · AnyMotion · Muon · 华南理工大学华南虎战队（wheeled-legged_RL）· RMInfantry · 复旦大学星云EGA战队（fudan_rl_wheel_leg）· 本末 TITA · 辽科大 COD · 妙动 Open-Beni · 逐际动力 TRON 1/2。",

      // 动态文案（单位、表头、状态、提示、技能按钮）
      unit_sec: "秒",
      unit_ms: "米/秒",
      unit_rads: "弧度/秒",
      unit_cm: "厘米",
      unit_kg: "千克",
      peak_prefix: "峰值",
      ro_vx_sub: (vx, wz) => `速度包线 ±${vx} 米/秒 · 自转 ±${wz} 弧度/秒`,
      ro_h_sub: (zs, lo, hi) => `站立 ${zs} 厘米 · 腿高范围 ${lo}–${hi} 厘米`,

      sk_jump: "原地跳跃",
      sk_sprint: (v) => `前进与助跑跳（${v} m/s）`,
      sk_fly: (isScut, v) => `飞坡跨坑（${isScut ? "17° / 60 cm" : `${v} m/s`}）`,
      sk_ramp: (v) => `24° 陡坡直上（${v} m/s）`,
      sk_stairs: (isScut) => (isScut ? "连续上台阶（2.5 cm × 8）" : "连续上台阶（8 级缓阶梯）"),
      sk_step2: (isScut) => (isScut ? "跳两级台阶（20+20 cm · 间隔 80 cm）" : "跳两级台阶（双级连续跳）"),
      sk_gap: (isScut) => (isScut ? "跳横板（27×35 cm）" : "跳横板"),
      sk_spin: (w) => `倒车与小陀螺（±${w} rad/s）`,
      sk_height: (lo, hi) => `连续变腿（${lo}–${hi} cm）`,
      sk_manual: "手动键盘遥控",

      th_robots: ["序号", "机型名称", "质量", "构型与自由度", "训练耗时", "实测指标"],
      th_ablation: ["配置方案", "环境与世界模型规模", "显存与功耗", "从零收敛耗时", "25 项核心评测"],
      th_dr: ["域随机化维度", "训练随机范围"],
      th_mech: ["序号", "机型名称", "机械构型", "机械结构上游仓库"],
      view_upstream: "查看上游仓库 ↗",

      curve_pass_fmt: (passed, total, pct) => `${passed}/${total} 严格通过（${pct}%）`,
      curve_sub_fmt: (min, best, clr) => `${min} 分钟 · 最佳 ${best}/25${clr != null ? ` · 离地 ${clr} cm` : ""}`,

      st_init: "正在初始化 MuJoCo WASM + ONNX 3D 真物理引擎...",
      st_scroll_wait: "滑至此处自动启动 MuJoCo 3D 真物理引擎...",
      st_loading_robot: (name) => `正在装载 ${name} 的 MuJoCo WASM + ONNX 模型...`,
      st_loading_policy: (name) => `正在装载 ${name} 的 MuJoCo WASM 与 ONNX 策略...`,
      st_switching_weight: (name) => `正在切换 ${name} 权重...`,
      st_live: (name, time) => `MuJoCo WASM + ONNX 实时运行（${name} · ${time} · 50Hz）`,
      st_fallback: (err) => `3D 真物理回退至 2D 预览（${err || "请检查网络/WebGL"}）`,
      st_no_robot: "未选中机型",
      st_3d_init: "3D 模块仍在初始化，暂以 2D 画布预览",
      st_switched: "已切换至更新机型",
      st_2d_banner: (name) => `当前：${name} · 2D 回退预览（点击「重载 3D 引擎」恢复 MuJoCo WASM 实时物理）`,
      st_2d_air: (cm) => `腾空 +${cm} 厘米`,
      st_2d_fly: "17° 飞坡 → 60 cm 凹坑 → 对面高台（纯程序化盒体）",
      st_2d_stairs: "连续缓阶梯滚动通行（纯程序化阶梯，不加载大地图）",
      st_2d_step2: "两级等高台阶：一级 +20 cm（踏面 80 cm）→ 二级 +20 cm（高 40 cm）",
      st_2d_gap: "跳横板：两侧 16 cm 护沿 + 中间 27 cm 高 × 35 cm 宽横板",
      err_ort_load: "onnxruntime-web 加载失败",
      err_ort_cdn: "onnxruntime-web CDN 不可达",
      err_meta: (p) => `未找到 ${p}/meta.json`,
      err_weight: (f) => `缺失权重 ${f}`,
      err_mesh: (f) => `缺失网格 ${f}`,
    },

    en: {
      page_title: "RapidWM_WheelLeg_RL · World-Model RL for Wheel-Legged Robots",
      page_desc: "Universal world-model RL framework: train a multi-skill policy from scratch in 1.5 minutes on a single RTX 4090, with real-time browser MuJoCo WASM simulation across 9 wheel-legged robots.",
      brand_sub: "World-Model Wheel-Leg RL Framework",
      nav_01: "<em>01</em> Speed & Timeline",
      nav_02: "<em>02</em> Skill Demos",
      nav_03: "<em>03</em> Live Sim",
      nav_04: "<em>04</em> Method & Data",
      nav_05: "<em>05</em> Open Sources",
      nav_github: "GitHub Repo",
      nav_try: "Live Demo",

      hero_h1: 'One World Model.<br /><span class="accent">9 Wheel-Legged Robots, Multi-Skill Policy in 2 Minutes</span>',
      hero_lede: 'Single RTX 4090 from scratch: <span class="hl">1.50 min to unlock all skills</span> · <span class="hl">3.6 GB VRAM</span> · <strong>9 open- &amp; closed-chain robots</strong> with zero code changes.',
      hero_author: "Haihong Qiu (邱海宏)",
      hero_btn_repo: "GitHub Repository ↗",
      hero_btn_sim: "▶ Try 9-Robot Live Browser Sim",
      hero_btn_showcase: "Skill Demos & Timeline",
      hero_btn_sources: "Open Sources",
      hero_cap_1: "SCUT Wheel-Legged Robot · Two-Step 80 cm Equal-Ledge Jump Unlocked in 1.50 min",
      hero_cap_2: "9 Open-Source Wheel-Legged Robots in 3×3 Sync · Minute-Scale World-Model Convergence",

      p1_top: "01 · Ultra-Fast Imagination BPTT",
      p1_badge: "Single RTX 4090",
      p1_h3: "1.50 min From Scratch",
      p1_p: "Backpropagate analytic policy gradients directly through a compact neural world model, eliminating hours-long model-free RL waits.",
      p2_top: "02 · 9 Skill Categories",
      p2_badge: "25-Task Eval",
      p2_h3: "One Policy, Full Agility",
      p2_p: "A single network masters ±3.0 m/s sprints, jumps, 40 cm blind drops, 24° slopes, 60 cm fly-ramps, two-step climbs, and beam leaps.",
      p3_top: "03 · Cross-Morphology Engine",
      p3_badge: "Live Browser Physics",
      p3_h3: "9 Robots, Zero Code Changes",
      p3_p: "Declarative TOML onboarding + universal differentiable FK auto-calibration; trained weights run live 50 Hz physics right in your browser.",
      link_detail: "Explore ↓",
      link_eval: "Eval Spec ↗",
      link_repo: "GitHub ↗",

      sec1_eyebrow: "01 · Training Speed Breakthrough",
      sec1_h2: "No GPU clusters. No hours of waiting.",
      sec1_p: "The <strong>world-model</strong> convergence speed and unlock timeline below are measured on a single RTX 4090 using the <strong>SCUT wheel-legged robot (wheeled-legged_RL)</strong> (traditional model-free PPO is listed only as a typical order-of-magnitude reference, not a SCUT PPO benchmark). With full domain randomization (friction, mass, CoM, delay, and periodic pushes) enabled throughout, compacting parallel environments and world-model width sharply boosts gradient efficiency—delivering a full multi-skill policy in under two minutes on one consumer GPU.",

      bar1_title: "Model-Free RL (PPO · Typical Reference Scale)",
      bar1_sub: "Thousands of parallel envs · Massive sample budgets (not SCUT PPO benchmark)",
      bar1_val: "Hours ~ 1 Day",
      bar2_title: "SuperMimic-wheelbipe (Early Open-Source World Model · 20k iters)",
      bar2_sub: "4096 envs · 20,000 iters · Flat locomotion & yaw spin only (no jumping/obstacles)",
      bar2_val: "3.0 hours",
      bar3_title: "Ours · 1024-Env Medium Config",
      bar3_sub: "768×3 World Model · H=16 · 6.2 GB / 230 W · 25/25 Core Pass",
      bar3_val: "4.6 min",
      bar4_title: "Ours · 512-Env Default Config",
      bar4_sub: "512×3 World Model · H=16 · 3.6 GB / 148 W · 25/25 Core Pass",
      bar4_val: "1.50 min",

      kpi1_val: "1.50 min",
      kpi1_desc: "SCUT wheel-leg from random init to 25/25 core pass (90.2 s)",
      kpi2_val: "3.6 GB",
      kpi2_desc: "Measured RTX 4090 VRAM footprint",
      kpi3_val: "9 Robots",
      kpi3_desc: "1.68–34.91 kg across morphologies; TOML-only onboarding",
      kpi4_val: "0 Falls",
      kpi4_desc: "Jumps, 40 cm blind drops, 24° slopes, 60 cm fly-ramps, 20+20 cm ledges & 27×35 cm beams",

      tl_eyebrow: "Single Run · 9-Skill Unlock Timeline From Scratch",
      tl_p: "Exact wall-clock milestones as a single network unlocks <strong>Spin/Height → Jump → Stairs → Sprint → Blind Drops → Steep Ramps → Fly-Ramp → Beam Leap (1.05 min) → Two-Step Climb (1.50 min)</strong> (click any card to jump to its demo).",
      tl_chip: "Click card to preview",

      sec2_eyebrow: "02 · SCUT Wheel-Legged Robot Skill Benchmarks",
      sec2_h2: "Mastering ±3.0 m/s sprints, high jumps, 60 cm fly-ramps, 20+20 cm ledges & 27×35 cm beams.",
      ver_ch: "SCUT 9 Skill Chapters",
      ver_full: "Full 9-Skill Reel",
      ver_all9: "9 Robots 3×3 Showcase",

      sec3_eyebrow: "03 · Interactive 9-Robot Browser Physics Playground",
      sec3_h2: "Pick any robot and command velocity, height, jumps & pushes live.",
      sec3_p: "Loaded with <strong>1.20–2.01 min trained policies</strong>, click any robot to launch <strong>50 Hz real-time 3D MuJoCo WASM closed-loop control</strong> (drag to orbit, scroll to zoom, WASD/QE/Space to drive, push & friction controls), or toggle to recorded simulation video.",
      skill_picker_head: "Click to select a simulation skill preset",
      btn_toggle_video_to_video: "Watch Sim Video",
      btn_toggle_video_to_3d: "Back to 3D Physics",
      btn_reload_wasm: "Reload 3D Engine",
      btn_reset_sim: "Reset Pose",
      btn_pause: "Pause",
      btn_resume: "Resume",
      btn_jump: "Jump (Space)",
      btn_push: "Apply Push",
      hint_keys: "Left-drag to orbit · Scroll to zoom · Keys W/S/A/D/Q/E/Space to drive",
      ctrl_head: "Live Commands & Disturbances",
      sl_vx_label: "Target Linear Vel",
      sl_wz_label: "Target Yaw Rate",
      sl_h_label: "Target Base Height",
      sl_fric_label: "Ground Friction",
      tel_title: "Height (Target / Actual)",
      model_pkg_title: "Loaded Physics Bundle",
      ro_time_k: "World-Model Train Time",
      ro_time_sub: "Single RTX 4090 World Model",
      ro_spec_k: "Mass & Topology",
      ro_vx_k: "Tracked Velocity",
      ro_height_k: "Live Base Height",

      sec4_eyebrow: "04 · Core Method & Multi-Robot Benchmarks",
      sec4_h2: "Four core designs enabling multi-skill convergence in minutes for any wheel-legged robot.",
      sec4_p: "Zero hand-crafted robot dynamics—end-to-end declarative calibration, semi-implicit world-model BPTT, stabilized gradients, and full domain randomization.",
      callout_tag: "No External Vision / LiDAR · Pure Proprioception",
      callout_p: "<strong>Proprioceptive Low-Level Locomotion</strong>: This framework trains a purely proprioceptive low-level controller without cameras, LiDAR, or elevation maps, relying solely on IMU, joint states, and external velocity/height/jump commands. The robot blindly traverses steep slopes, continuous stairs, and 40 cm drop-offs; for two-step ledges, beams, or gaps, an operator or high-level planner simply triggers the jump timing while the policy autonomously stabilizes mid-air attitude and absorbs blind landings—ready as a teleoperation controller or execution backbone for vision navigation.",

      m1_h3: "Declarative TOML + Differentiable FK (DiffFK)",
      m1_p: "Onboarding open-chain, 4-loop, 5-bar, or linear gas-spring robots takes only one TOML config. The framework auto-injects loop closures, welds unused DoFs, and calibrates multi-height gravity-settled poses. Pure-PyTorch DiffFK supplies real-time anti-splay and wheel-clearance gradients with zero hand-derived closed-loop IK.",
      pipe1_t: "01 Declare", pipe1_s: "Joint & motor specs",
      pipe2_t: "02 Compile", pipe2_s: "Auto loops & colliders",
      pipe3_t: "03 Calibrate", pipe3_s: "Gravity-settle reset table",
      pipe4_t: "04 Train", pipe4_s: "Zero-code launch",

      m2_h3: "Semi-Implicit World Model + 16-Step Imagination BPTT",
      m2_p: "512 parallel environments paired with a compact 512×3 world model predict generalized acceleration residuals, preserving attitude orthogonality via SO(3) exponential integration with DiffFK wheel-position consistency. Policy gradients backprop directly through 16-step (0.32 s) imagined rollouts inside CUDA Graphs using only 3.6 GB VRAM.",
      m2_c1: "512 Envs · 512×3 WM",
      m2_c2: "SO(3) Semi-Implicit",
      m2_c3: "16-Step BPTT",
      m2_c4: "DiffFK Body Loss",
      m2_c5: "Zero-Sync CUDA Graph",

      m3_h3: "High-Stability Gradient Control & Exact Mirror Symmetry",
      m3_p: "Combines the MuonAdam optimizer, separate leg-position vs. wheel-velocity gradient caps (ActionLayout), Twin Critic lower-bound with input-gradient smoothing, per-step median adjoint clipping, spike gating, and exact sagittal mirror symmetry—eliminating gradient explosions and leg jitter during high jumps and obstacle climbs.",
      m3_c1: "MuonAdam Optimizer",
      m3_c2: "Twin Critic + Smoothness",
      m3_c3: "Adjoint Clip & Spike Gate",
      m3_c4: "ActionLayout Group Caps",
      m3_c5: "Exact Sagittal Symmetry",

      m4_h3: "PMSM Envelope, Auto-Scaled Terrain & 6D Domain Randomization",
      m4_p: "Integrates 4-quadrant PMSM torque-speed clipping and procedurally scaled obstacle arenas (drops, ramps, fly-ramps, stairs, ledges, beams) under full 6D domain randomization. Policies consume strictly proprioceptive history and export directly to FP32 ONNX and standalone C99 headers.",
      m4_c1: "Friction 0.55–1.35",
      m4_c2: "Mass Scale ±12%",
      m4_c3: "CoM Offset ±1.5 cm",
      m4_c4: "Motor PD ±15%",
      m4_c5: "Control Delay 0–8 ms",
      m4_c6: "Periodic External Push",
      m4_c7: "4-Quadrant PMSM Clip",

      curve_h3: "Closed-Loop Strict Pass Rate vs. Training Time",
      curve_p: "Evaluated every 200 iters · Single RTX 4090 · 25-task strict closed-loop benchmark · Dashed line marks first 25/25 pass; legend shows deployed checkpoint time",
      curve_all9: "All 9 Robots",

      t1_title: "9 Wheel-Legged Robots Specs & Training Results",
      t1_chip: "Platform: Single RTX 4090 (24 GB) · MuJoCo-Warp",
      t2_title: "Convergence Speed Ablation",
      t2_chip: "SCUT Wheel-Leg · Single RTX 4090",
      t3_title: "Domain Randomization Configuration",
      t3_chip: "Active Throughout Training · 6D DR",

      sec5_eyebrow: "05 · Papers, Open-Source Code & Mechanical Origins",
      sec5_h2: "Standing on the Shoulders of Open-Source Robotics",
      mech_table_title: "Upstream Mechanical Repositories for All 9 Robots",

      foot_title: "RapidWM_WheelLeg_RL (Open-Source World-Model RL Framework)",
      foot_repo: "GitHub Repository",
      foot_thanks: "Special thanks to: MuJoCo · MuJoCo Warp · BlinkMimic · SuperMimic · SuperMimic-wheelbipe · MimicNow · AnyMotion · Muon · SCUT South China Tiger (wheeled-legged_RL) · RMInfantry · Fudan Nebula EGA (fudan_rl_wheel_leg) · DDT TITA · USTL COD · Mondo Open-Beni · LimX TRON 1/2.",

      unit_sec: "s",
      unit_ms: "m/s",
      unit_rads: "rad/s",
      unit_cm: "cm",
      unit_kg: "kg",
      peak_prefix: "Peak",
      ro_vx_sub: (vx, wz) => `Vel envelope ±${vx} m/s · Spin ±${wz} rad/s`,
      ro_h_sub: (zs, lo, hi) => `Nominal ${zs} cm · Range ${lo}–${hi} cm`,

      sk_jump: "Standing Jump",
      sk_sprint: (v) => `Sprint & Running Jump (${v} m/s)`,
      sk_fly: (isScut, v) => `Fly-Ramp Pit (${isScut ? "17° / 60 cm" : `${v} m/s`})`,
      sk_ramp: (v) => `24° Steep Ramp (${v} m/s)`,
      sk_stairs: (isScut) => (isScut ? "Continuous Stairs (2.5 cm × 8)" : "Continuous Stairs (8 Steps)"),
      sk_step2: (isScut) => (isScut ? "Two-Step Climb (20+20 cm · 80 cm)" : "Two-Step Climb (Double Jump)"),
      sk_gap: (isScut) => (isScut ? "Beam Leap (27×35 cm)" : "Beam Leap"),
      sk_spin: (w) => `Reverse & Yaw Spin (±${w} rad/s)`,
      sk_height: (lo, hi) => `Variable Height (${lo}–${hi} cm)`,
      sk_manual: "Manual Keyboard Control",

      th_robots: ["#", "Robot", "Mass", "Topology & DoFs", "Train Time", "Benchmark Metrics"],
      th_ablation: ["Configuration", "Envs & World Model", "VRAM & Power", "From-Scratch Time", "25-Task Core Eval"],
      th_dr: ["Domain Randomization Axis", "Training Range"],
      th_mech: ["#", "Robot", "Topology", "Upstream Mechanical Repo"],
      view_upstream: "Upstream Repo ↗",

      curve_pass_fmt: (passed, total, pct) => `${passed}/${total} Strict Pass (${pct}%)`,
      curve_sub_fmt: (min, best, clr) => `${min} min · Best ${best}/25${clr != null ? ` · Clearance ${clr} cm` : ""}`,

      st_init: "Initializing MuJoCo WASM + ONNX 3D physics engine...",
      st_scroll_wait: "Scroll here to auto-start 3D MuJoCo physics engine...",
      st_loading_robot: (name) => `Loading MuJoCo WASM + ONNX bundle for ${name}...`,
      st_loading_policy: (name) => `Loading MuJoCo WASM & ONNX policy for ${name}...`,
      st_switching_weight: (name) => `Switching policy weights for ${name}...`,
      st_live: (name, time) => `MuJoCo WASM + ONNX Live (${name} · ${time} · 50 Hz)`,
      st_fallback: (err) => `3D physics fell back to 2D preview (${err || "check network/WebGL"})`,
      st_no_robot: "No robot selected",
      st_3d_init: "3D engine still initializing; showing 2D preview",
      st_switched: "Switched to another robot",
      st_2d_banner: (name) => `Active: ${name} · 2D Fallback Preview (click "Reload 3D Engine" to restore MuJoCo WASM)`,
      st_2d_air: (cm) => `Air +${cm} cm`,
      st_2d_fly: "17° Fly-Ramp → 60 cm Pit → Landing Deck (procedural boxes)",
      st_2d_stairs: "Continuous Gentle Stairs Rolling Climb (procedural steps)",
      st_2d_step2: "Two-Step Equal Ledges: +20 cm (80 cm tread) → +20 cm (40 cm total)",
      st_2d_gap: "Beam Leap: 16 cm side curbs + 27 cm H × 35 cm W transverse beam",
      err_ort_load: "Failed to load onnxruntime-web",
      err_ort_cdn: "onnxruntime-web CDN unreachable",
      err_meta: (p) => `Missing ${p}/meta.json`,
      err_weight: (f) => `Missing weights ${f}`,
      err_mesh: (f) => `Missing mesh ${f}`,
    },
  };

  function detectInitialLang() {
    try {
      const qs = new URLSearchParams(window.location.search).get("lang");
      if (qs === "en" || qs === "zh") return qs;
      const saved = window.localStorage.getItem(STORAGE_KEY);
      if (saved === "en" || saved === "zh") return saved;
    } catch (_) {}
    return "en";
  }

  let currentLang = detectInitialLang();

  function t(key, ...args) {
    const table = DICT[currentLang] || DICT.zh;
    const val = table[key] !== undefined ? table[key] : DICT.zh[key];
    return typeof val === "function" ? val(...args) : val;
  }

  function pick(obj, field) {
    if (!obj) return "";
    if (currentLang === "en" && obj[`${field}_en`] !== undefined) return obj[`${field}_en`];
    return obj[field];
  }

  function applyDomTranslations() {
    document.documentElement.lang = currentLang === "en" ? "en" : "zh-CN";
    document.title = t("page_title");
    const descMeta = document.querySelector('meta[name="description"]');
    if (descMeta) descMeta.setAttribute("content", t("page_desc"));

    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const k = el.getAttribute("data-i18n");
      const v = t(k);
      if (v !== undefined) el.textContent = v;
    });
    document.querySelectorAll("[data-i18n-html]").forEach((el) => {
      const k = el.getAttribute("data-i18n-html");
      const v = t(k);
      if (v !== undefined) el.innerHTML = v;
    });
    document.querySelectorAll("[data-i18n-eval-link]").forEach((el) => {
      el.setAttribute("href", EVAL_URL[currentLang]);
    });
    document.querySelectorAll("[data-i18n-repo-link]").forEach((el) => {
      el.setAttribute("href", REPO_URL[currentLang]);
    });

    const sw = document.getElementById("langSwitch");
    if (sw) {
      sw.querySelectorAll("button[data-lang]").forEach((b) => {
        b.classList.toggle("active", b.dataset.lang === currentLang);
      });
    }
  }

  function setLang(nextLang, { updateUrl = true } = {}) {
    if (nextLang !== "zh" && nextLang !== "en") return;
    currentLang = nextLang;
    try {
      window.localStorage.setItem(STORAGE_KEY, currentLang);
      if (updateUrl && window.history && window.history.replaceState) {
        const url = new URL(window.location.href);
        url.searchParams.set("lang", currentLang);
        window.history.replaceState(null, "", url.toString());
      }
    } catch (_) {}
    applyDomTranslations();
    window.dispatchEvent(new CustomEvent("rapidwm:langchange", { detail: { lang: currentLang } }));
  }

  window.RAPIDWM_I18N = {
    get lang() {
      return currentLang;
    },
    t,
    pick,
    setLang,
    applyDomTranslations,
  };

  document.addEventListener("DOMContentLoaded", () => {
    applyDomTranslations();
    const sw = document.getElementById("langSwitch");
    if (sw) {
      sw.addEventListener("click", (e) => {
        const btn = e.target.closest("button[data-lang]");
        if (!btn) return;
        setLang(btn.dataset.lang);
      });
    }
  });
})();
