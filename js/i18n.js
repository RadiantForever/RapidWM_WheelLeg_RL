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
      page_desc: "世界模型高速强化学习框架：v0.2 单卡 RTX 4090 从零训练约 18 秒解锁多能力，1000 轮 34 秒 / 1500 轮 46.5 秒（仿真测得），支持九款开源轮腿机器人浏览器在线实时物理仿真。",
      brand_sub: "世界模型轮腿训练框架",
      nav_01: "<em>01</em> 速度与时间线",
      nav_02: "<em>02</em> 能力实测",
      nav_03: "<em>03</em> 在线仿真",
      nav_04: "<em>04</em> 方法与数据",
      nav_05: "<em>05</em> 开源来源",
      nav_github: "GitHub 代码仓库",
      nav_try: "在线体验",

      hero_h1: '一个世界模型。<br /><span class="accent">九款轮腿机器人,1 分钟内训练多能力单策略模型</span>',
      hero_lede: 'v0.2 单卡 RTX 4090 从零训练（华南虎轮腿仿真）：<span class="hl">~18 秒解锁多能力</span> · <span class="hl">1000 轮 34 秒 / 1500 轮 46.5 秒</span> · 显存 <span class="hl">3.6 GB</span>（v0.1 已在 9 款轮腿验证；所有数据均在仿真环境测得，暂未实机部署）。',
      hero_author: "邱海宏 (Haihong Qiu)",
      hero_btn_repo: "GitHub 代码仓库 ↗",
      hero_btn_sim: "▶ 体验九款轮腿在线仿真",
      hero_btn_showcase: "查看分项演示与时间线",
      hero_btn_sources: "开源来源",
      hero_cap_1: "华南虎开源轮腿（SCUT）· 两级 80 cm 等高台阶连跳（仿真演示）",
      hero_cap_2: "v0.1 九款开源轮腿 3×3 同框仿真（1.20–2.01 分钟）",

      p1_top: "01 · 世界模型想象梯度训练",
      p1_badge: "单卡 RTX 4090 · v0.2",
      p1_h3: "~18 秒解锁 · 46.5 秒 1500 轮",
      p1_p: "v0.2 双流并行与编译加速将单轮耗时压至 24.3 ms（较 v0.1 提速 3.05×）：300 轮约 18 秒解锁多能力，1000 轮 34 秒、1500 轮 46.5 秒完成仿真训练。",
      p2_top: "02 · 多能力越障与特技仿真",
      p2_badge: "26 项仿真评测",
      p2_h3: "纯盲 40 cm 直跳 + 地形特技",
      p2_p: "纯指令单策略新增一次直跳 40 cm 垂直台阶，覆盖陡坡、阶梯、飞坡、两级台阶与横板；另提供参考轨迹跟踪脚本，支持飞坡 360° 前空翻与 40 cm 台阶转体 180°。",
      p3_top: "03 · 跨构型在线引擎",
      p3_badge: "浏览器实时仿真",
      p3_h3: "九款异构轮腿零改代码",
      p3_p: "统一声明式参数文件 + 通用可微正运动学自动标定；v0.1 已在 9 款轮腿跑通，训练权重可直接导出并在网页运行实时物理仿真。",
      link_detail: "查看详情 ↓",
      link_eval: "评测标准 ↗",
      link_repo: "代码仓库 ↗",

      sec1_eyebrow: "01 · 训练速度突破",
      sec1_h2: "单轮提速 3.05×：约 18 秒解锁多能力，46.5 秒完成 1500 轮。",
      sec1_p: "下方<strong>世界模型</strong>的收敛速度与能力解锁时间线数据，均基于<strong>华南虎轮腿模型（SCUT wheeled-legged_RL）</strong>在单卡 RTX 4090 的 MuJoCo / MuJoCo-Warp 仿真环境中测得（传统无模型 PPO 仅标注常见耗时量级，非华南虎实测；暂未部署到实体真机）。v0.1 已在 9 款异构轮腿验证通用性，v0.2 在华南虎轮腿上进一步引入双流并行、编译加速与默认扩展域随机化，单轮耗时由 74.1 ms 降至 24.3 ms。",

      bar1_title: "传统无模型强化学习（PPO · 常见量级参考）",
      bar1_sub: "数千并发环境 · 依赖海量采样（非华南虎实测）",
      bar1_val: "数小时 ~ 1 天",
      bar2_title: "SuperMimic-wheelbipe（早期世界模型开源版 · 2 万轮）",
      bar2_sub: "4096 环境 · 20,000 次迭代 · 仅含平地移动与小陀螺，不含跳跃与越障",
      bar2_val: "3.0 小时",
      bar3_title: "本框架 v0.1 · 1024 环境中规模配置",
      bar3_sub: "768×3 世界模型 · 步长 16 · 6.2 GB / 230 W · 核心 25/25 全通",
      bar3_val: "4.6 分钟",
      bar4_title: "本框架 v0.1 · 512 环境配置（开源初版）",
      bar4_sub: "512×3 世界模型 · 步长 16 · 3.6 GB / 148 W · 1000 轮达成 25/25",
      bar4_val: "1000 轮 1.50 分钟",
      bar5_title: "本框架 v0.2 · 512 环境配置（当前默认）",
      bar5_sub: "512×3 世界模型 · 单轮 24.3 ms · 3.6 GB · 26 项含 40 cm 直跳（华南虎仿真实测）",
      bar5_val: "1000 轮 34 秒<br />1500 轮 46.5 秒",

      kpi1_val: "~18 秒",
      kpi1_desc: "v0.2 华南虎轮腿 300 轮从零解锁 21–22 / 26 项核心能力（仿真测得）",
      kpi2_val: "46.5 秒",
      kpi2_desc: "1500 轮完整收敛（1000 轮 34 秒），最高通过 25 / 26 含 40 cm 垂直台阶直跳",
      kpi3_val: "3.6 GB",
      kpi3_desc: "单卡 RTX 4090 显存占用 · 单轮耗时 24.3 ms（较 v0.1 提速 3.05×）",
      kpi4_val: "9 款轮腿",
      kpi4_desc: "v0.1 已在 1.68–34.91 kg 九款异构轮腿验证；v0.2 测试基于华南虎仿真",

      tl_eyebrow: "同一模型 · v0.1 单次从零训练 9 大能力解锁时间线（v0.2 在 300 轮约 18 秒即达 21–22 / 26）",
      tl_p: "记录 v0.1 同一个网络从零训练过程中依次解锁 <strong>小陀螺/变腿 → 跳跃 → 上台阶 → 速度 → 高台盲下 → 陡坡 → 飞坡 → 跳横板（1.05 分钟）→ 跳两级台阶（1.50 分钟）</strong> 的精确时刻（点击任意卡片直达对应演示）。",
      tl_chip: "点击卡片直达展示",

      sec2_eyebrow: "02 · 华南虎开源轮腿（SCUT）分项仿真演示",
      sec2_h2: "覆盖纯指令 40 cm 垂直台阶直跳、全套越障能力，以及两项独立轨迹跟踪地形特技。",
      ver_v02: "v0.2 新增能力与特技",
      ver_ch: "华南虎 v0.1 九大分项",
      ver_full: "v0.1 完整 9 项连播",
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
      sec4_h2: "四项核心设计，让轮腿机器人 1 分钟内跑出多能力策略。",
      sec4_p: "不依赖特定机型解析动力学，从跨构型自动标定、半隐式世界模型反传、梯度稳控到扩展域随机化端到端打通。",
      callout_tag: "无外置视觉 / 雷达 · 纯本体底层控制",
      callout_p: "<strong>纯本体底层运动策略（Proprioceptive Locomotion）</strong>：本框架训练的是无需相机、雷达或高程图的纯本体底层控制策略，仅依赖 IMU、关节状态与外部速度/腿高/起跳指令。机器人可纯盲通过陡坡、连续阶梯与 40 cm 高台盲下；面对 40 cm 垂直台阶、两级台阶、横板或凹坑时，只需由操作手遥控或上层规划模块给出起跳时机指令，策略即可自主完成起跳蓄力、滞空姿态控制与盲落地缓冲，可直接作为实机遥控或上层视觉导航的执行底座。",

      m1_h3: "声明式参数配置 + 通用可微正运动学（DiffFK）",
      m1_p: "新增开链、四闭环、五连杆或线性气弹簧轮腿仅需填写一份 TOML 配置，框架自动完成闭环约束注入、无用自由度焊接与多高度重力沉降标定；纯 PyTorch 运动树正运动学实时提供防劈叉与轮底离地间隙梯度，无需手写闭链逆解。",
      pipe1_t: "01 声明", pipe1_s: "填写关节与电机参数",
      pipe2_t: "02 编译", pipe2_s: "自动注入闭环与碰撞体",
      pipe3_t: "03 标定", pipe3_s: "重力沉降生成复位表",
      pipe4_t: "04 训练", pipe4_s: "零改代码直接开跑",

      m2_h3: "双流并行世界模型 + 编译与 16 步想象反传",
      m2_p: "512 并行环境配合 512×3 轻量世界模型预测广义加速度残差，通过 SO(3) 指数映射积分与 DiffFK 轮心几何约束保持精度；v0.2 引入单卡双 CUDA 流重叠、torch.compile、BPTT 外侧批量目标预编码与扁平化 FlatAdam，单轮由 74.1 ms 提速至 24.3 ms（3.05×），显存保持 3.6 GB。",
      m2_c1: "512 环境 · 512×3 WM",
      m2_c2: "双流并行 + CUDA Graph",
      m2_c3: "torch.compile 加速",
      m2_c4: "16 步想象 BPTT",
      m2_c5: "单轮 24.3 ms · 3.6 GB",

      m3_h3: "4 通道 HL-Gauss Critic 与训练稳态优化",
      m3_p: "v0.2 升级为 4 通道 51-bin HL-Gauss 分布式 TwinCritic 与多尺度远期前瞻，结合扁平化 FlatAdam、MuonAdam（wd=0.1）权重衰减、5× 损失尖峰守卫、滑动窗口 EMA 权重平滑与矢状面镜像对称，减少训练后期波动并提升跳跃与越障稳定性。",
      m3_c1: "4 通道 HL-Gauss Critic",
      m3_c2: "FlatAdam + MuonAdam",
      m3_c3: "5× 损失尖峰守卫",
      m3_c4: "滑窗 EMA 防退化",
      m3_c5: "矢状面精确镜像对称",

      m4_h3: "默认扩展域随机化、40 cm 台阶与特技跟踪",
      m4_p: "集成四象限 PMSM 外特性与按体型缩放的越障地形，v0.2 新增纯指令直跳 40 cm 垂直台阶，并默认开启扩展仿真域随机化（新增扭转摩擦、软接触时间常数 solref[0]、转子惯量、关节阻尼与 0–16 ms 回合基准 + ±2 ms 逐控制步延迟抖动，环境参数向量 ξ 扩展至 12 维）；同时附带独立地形特技参考轨迹跟踪脚本，所有结果均在仿真中测得，暂未实机部署。",
      m4_c1: "滑动 + 扭转摩擦 DR",
      m4_c2: "软接触 solref[0] DR",
      m4_c3: "惯量/阻尼/PD 随机化",
      m4_c4: "0–16 ms ±2 ms 延迟抖动",
      m4_c5: "40 cm 垂直台阶直跳",
      m4_c6: "独立地形特技跟踪脚本",
      m4_c7: "ONNX + C99 一键导出",

      curve_h3: "闭环严格通过率随训练时长变化曲线（v0.1 九款机型验证）",
      curve_p: "每 200 轮实测检查点 · 单卡 RTX 4090 · v0.1 25 项多能力闭环评测 · 虚线标记首次达到 25/25 时刻，图例标注上线权重耗时（v0.2 提速测试基于华南虎单机型仿真）",
      curve_all9: "全部 9 款",

      t1_title: "九款轮腿参数与训练状态（v0.1 跨机型验证）",
      t1_chip: "测试平台：单卡 RTX 4090 (24 GB) · MuJoCo-Warp 仿真",
      t2_title: "收敛速度消融对比（v0.1 vs v0.2）",
      t2_chip: "华南虎轮腿 · 单卡 RTX 4090 仿真",
      t3_title: "域随机化配置",
      t3_chip: "v0.2 默认开启 · 扩展仿真域随机化（华南虎 12 维 ξ · 可用 --no_deploy_dr 关闭扩展项）",

      sec5_eyebrow: "05 · 参考论文、开源代码与机械结构来源",
      sec5_h2: "站在优秀开源生态的肩膀上",
      mech_table_title: "九款测试轮腿机械结构上游仓库",

      foot_title: "RapidWM_WheelLeg_RL（世界模型开源框架 · v0.2）",
      foot_repo: "GitHub 开源主仓",
      foot_thanks: "特别致谢：MuJoCo · MuJoCo Warp · BlinkMimic · SuperMimic · SuperMimic-wheelbipe · MimicNow · AnyMotion · Muon · FlashMimic · QMimic · PartyMimic · XMimic · XSoma · MimicDuo · 华南理工大学华南虎战队（wheeled-legged_RL）· RMInfantry · 复旦大学星云EGA战队（fudan_rl_wheel_leg）· 本末 TITA · 辽科大 COD · 妙动 Open-Beni · 逐际动力 TRON 1/2。所有指标与演示均在仿真环境测得，暂未部署到实体真机。",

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
      th_ablation: ["配置方案", "环境与世界模型规模", "显存与耗时/功耗", "从零训练耗时", "仿真核心评测"],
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
      page_desc: "Universal world-model RL framework for wheel-legged robots: v0.2 unlocks multi-skill locomotion in ~18 s and completes 1500 iters in 46.5 s (1000 iters in 34 s) on a single RTX 4090 in simulation, with 9-robot browser MuJoCo WASM demo.",
      brand_sub: "World-Model Wheel-Leg RL Framework",
      nav_01: "<em>01</em> Speed & Timeline",
      nav_02: "<em>02</em> Skill Demos",
      nav_03: "<em>03</em> Live Sim",
      nav_04: "<em>04</em> Method & Data",
      nav_05: "<em>05</em> Open Sources",
      nav_github: "GitHub Repo",
      nav_try: "Live Demo",

      hero_h1: 'One World Model.<br /><span class="accent">9 Wheel-Legged Robots, Multi-Skill Policy Under 1 Minute</span>',
      hero_lede: 'v0.2 single RTX 4090 from scratch (SCUT sim): <span class="hl">~18 s skill unlock</span> · <span class="hl">34 s @ 1000 iters / 46.5 s @ 1500 iters</span> · <span class="hl">3.6 GB VRAM</span> (v0.1 validated across 9 robots; all results measured in simulation, not yet hardware-deployed).',
      hero_author: "Haihong Qiu (邱海宏)",
      hero_btn_repo: "GitHub Repository ↗",
      hero_btn_sim: "▶ Try 9-Robot Live Browser Sim",
      hero_btn_showcase: "Skill Demos & Timeline",
      hero_btn_sources: "Open Sources",
      hero_cap_1: "SCUT Wheel-Legged Robot · Two-Step 80 cm Equal-Ledge Jump (Simulation)",
      hero_cap_2: "v0.1 9 Open-Source Wheel-Legged Robots in 3×3 Sync (1.20–2.01 min)",

      p1_top: "01 · Imagination-Gradient Training",
      p1_badge: "Single RTX 4090 · v0.2",
      p1_h3: "~18 s Unlock · 46.5 s / 1500 Iters",
      p1_p: "v0.2 dual-stream overlap + torch.compile cuts step time 3.05× to 24.3 ms/iter: ~18 s (300 iters) unlocks multi-skill locomotion, 34 s for 1000 iters, 46.5 s for 1500 iters in simulation.",
      p2_top: "02 · Agility & Terrain Stunts",
      p2_badge: "26-Task Sim Eval",
      p2_h3: "Blind 40 cm Step + Terrain Stunts",
      p2_p: "Command-driven single policy adds direct 40 cm vertical step jumps alongside slopes, stairs, fly-ramps, two-step climbs & beams; a separate trajectory-tracking script adds fly-ramp 360° frontflip & 40 cm step 180° spin.",
      p3_top: "03 · Cross-Morphology Engine",
      p3_badge: "Live Browser Physics",
      p3_h3: "9 Robots, Zero Code Changes",
      p3_p: "Declarative TOML onboarding + universal differentiable FK auto-calibration; v0.1 validated all 9 robots, with exported policies running live 50 Hz physics in your browser.",
      link_detail: "Explore ↓",
      link_eval: "Eval Spec ↗",
      link_repo: "GitHub ↗",

      sec1_eyebrow: "01 · Training Speed Breakthrough",
      sec1_h2: "3.05× faster per iteration: ~18 s skill unlock, 46.5 s for 1500 iters.",
      sec1_p: "The <strong>world-model</strong> convergence speed and unlock timeline below are measured on a single RTX 4090 in MuJoCo / MuJoCo-Warp simulation using the <strong>SCUT wheel-legged robot (wheeled-legged_RL)</strong> (traditional model-free PPO is listed only as a typical order-of-magnitude reference; not yet deployed on physical hardware). v0.1 validated generality across all 9 robots, while v0.2 adds dual-stream overlap, compilation, and default extended domain randomization on SCUT—cutting step time from 74.1 ms to 24.3 ms.",

      bar1_title: "Model-Free RL (PPO · Typical Reference Scale)",
      bar1_sub: "Thousands of parallel envs · Massive sample budgets (not SCUT PPO benchmark)",
      bar1_val: "Hours ~ 1 Day",
      bar2_title: "SuperMimic-wheelbipe (Early Open-Source World Model · 20k iters)",
      bar2_sub: "4096 envs · 20,000 iters · Flat locomotion & yaw spin only (no jumping/obstacles)",
      bar2_val: "3.0 hours",
      bar3_title: "Ours v0.1 · 1024-Env Medium Config",
      bar3_sub: "768×3 World Model · H=16 · 6.2 GB / 230 W · 25/25 Core Pass",
      bar3_val: "4.6 min",
      bar4_title: "Ours v0.1 · 512-Env Config (Initial Release)",
      bar4_sub: "512×3 World Model · H=16 · 3.6 GB / 148 W · 25/25 Pass @ 1000 iters",
      bar4_val: "1000 iters · 1.50 min",
      bar5_title: "Ours v0.2 · 512-Env Config (Current Default)",
      bar5_sub: "512×3 World Model · 24.3 ms/iter · 3.6 GB · 26 tasks incl. 40 cm step (SCUT sim)",
      bar5_val: "1000 iters · 34 s<br />1500 iters · 46.5 s",

      kpi1_val: "~18 s",
      kpi1_desc: "v0.2 SCUT unlocks 21–22 / 26 core skills from scratch at iter 300 (in simulation)",
      kpi2_val: "46.5 s",
      kpi2_desc: "Full 1500-iter convergence (34 s @ 1000 iters), peak 25 / 26 incl. 40 cm vertical step",
      kpi3_val: "3.6 GB",
      kpi3_desc: "RTX 4090 VRAM footprint · 24.3 ms/iter (3.05× faster than v0.1)",
      kpi4_val: "9 Robots",
      kpi4_desc: "v0.1 validated 1.68–34.91 kg across 9 morphologies; v0.2 benchmarked on SCUT in sim",

      tl_eyebrow: "Single Run · v0.1 9-Skill Unlock Timeline (v0.2 hits 21–22 / 26 in ~18 s at iter 300)",
      tl_p: "Exact wall-clock milestones in a single v0.1 run as one network unlocks <strong>Spin/Height → Jump → Stairs → Sprint → Blind Drops → Steep Ramps → Fly-Ramp → Beam Leap (1.05 min) → Two-Step Climb (1.50 min)</strong> (click any card to preview).",
      tl_chip: "Click card to preview",

      sec2_eyebrow: "02 · SCUT Wheel-Legged Robot Simulation Demos",
      sec2_h2: "Command-driven 40 cm vertical step jump, full obstacle suite, and two dedicated terrain stunts.",
      ver_v02: "v0.2 New Skills & Stunts",
      ver_ch: "SCUT v0.1 9 Chapters",
      ver_full: "v0.1 Full 9-Skill Reel",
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
      sec4_h2: "Four core designs enabling sub-minute multi-skill convergence for wheel-legged robots.",
      sec4_p: "Zero hand-crafted robot dynamics—end-to-end declarative calibration, semi-implicit world-model BPTT, stabilized gradients, and extended domain randomization.",
      callout_tag: "No External Vision / LiDAR · Pure Proprioception",
      callout_p: "<strong>Proprioceptive Low-Level Locomotion</strong>: This framework trains a purely proprioceptive low-level controller without cameras, LiDAR, or elevation maps, relying solely on IMU, joint states, and external velocity/height/jump commands. The robot blindly traverses steep slopes, continuous stairs, and 40 cm drop-offs; for 40 cm vertical steps, two-step ledges, beams, or gaps, an operator or high-level planner simply triggers the jump timing while the policy autonomously executes takeoff loading, mid-air attitude stabilization, and blind landing compliance—ready as a teleoperation controller or execution backbone for vision navigation.",

      m1_h3: "Declarative TOML + Differentiable FK (DiffFK)",
      m1_p: "Onboarding open-chain, 4-loop, 5-bar, or linear gas-spring robots takes only one TOML config. The framework auto-injects loop closures, welds unused DoFs, and calibrates multi-height gravity-settled poses. Pure-PyTorch DiffFK supplies real-time anti-splay and wheel-clearance gradients with zero hand-derived closed-loop IK.",
      pipe1_t: "01 Declare", pipe1_s: "Joint & motor specs",
      pipe2_t: "02 Compile", pipe2_s: "Auto loops & colliders",
      pipe3_t: "03 Calibrate", pipe3_s: "Gravity-settle reset table",
      pipe4_t: "04 Train", pipe4_s: "Zero-code launch",

      m2_h3: "Dual-Stream World Model + Compiled 16-Step BPTT",
      m2_p: "512 parallel environments paired with a compact 512×3 world model predict generalized acceleration residuals via SO(3) integration and DiffFK wheel-position consistency. v0.2 adds dual CUDA stream overlap and torch.compile, reducing step time from 74.1 ms to 24.3 ms (3.05×) at 3.6 GB VRAM.",
      m2_c1: "512 Envs · 512×3 WM",
      m2_c2: "Dual-Stream + CUDA Graph",
      m2_c3: "torch.compile Speedup",
      m2_c4: "16-Step Imagination BPTT",
      m2_c5: "24.3 ms/iter · 3.6 GB",

      m3_h3: "4-Channel HL-Gauss Critic & Training Stabilization",
      m3_p: "v0.2 upgrades to a 4-channel 51-bin HL-Gauss distributional Twin Critic with multi-horizon lookahead, paired with FlatAdam, MuonAdam (wd=0.1), 5× EMA loss spike guard, sliding-window EMA averaging, and exact sagittal mirror symmetry—stabilizing late-stage updates and obstacle landings.",
      m3_c1: "4-Ch HL-Gauss Critic",
      m3_c2: "FlatAdam + MuonAdam",
      m3_c3: "5× Loss Spike Guard",
      m3_c4: "Sliding-Window EMA",
      m3_c5: "Exact Sagittal Symmetry",

      m4_h3: "Default Extended DR, 40 cm Step & Terrain Stunts",
      m4_p: "Integrates 4-quadrant PMSM clipping and scaled procedural obstacles, adding blind 40 cm vertical step jumps and default extended simulation DR (torsional friction, soft-contact time constant solref[0], rotor armature, joint damping, 0–16 ms base + ±2 ms per-step delay jitter; 12D context vector ξ on SCUT), plus a standalone terrain-stunt tracking script. All results are measured in simulation (not yet hardware-deployed).",
      m4_c1: "Sliding + Torsional Friction",
      m4_c2: "Soft Contact solref[0] DR",
      m4_c3: "Armature / Damping / PD",
      m4_c4: "0–16 ms ±2 ms Jitter",
      m4_c5: "40 cm Vertical Step Jump",
      m4_c6: "Standalone Stunt Tracker",
      m4_c7: "ONNX + C99 Export",

      curve_h3: "Closed-Loop Strict Pass Rate vs. Training Time (v0.1 9-Robot Validation)",
      curve_p: "Evaluated every 200 iters · Single RTX 4090 · v0.1 25-task closed-loop benchmark · Dashed line marks first 25/25 pass; legend shows checkpoint time (v0.2 speedup tested on SCUT in sim)",
      curve_all9: "All 9 Robots",

      t1_title: "9 Wheel-Legged Robots Specs & Training Results (v0.1 Multi-Robot Validation)",
      t1_chip: "Platform: Single RTX 4090 (24 GB) · MuJoCo-Warp Simulation",
      t2_title: "Convergence Speed Ablation (v0.1 vs. v0.2)",
      t2_chip: "SCUT Wheel-Leg · Single RTX 4090 Simulation",
      t3_title: "Domain Randomization Configuration",
      t3_chip: "v0.2 Default · Extended Sim DR (12D ξ on SCUT · disable extended axes via --no_deploy_dr)",

      sec5_eyebrow: "05 · Papers, Open-Source Code & Mechanical Origins",
      sec5_h2: "Standing on the Shoulders of Open-Source Robotics",
      mech_table_title: "Upstream Mechanical Repositories for All 9 Robots",

      foot_title: "RapidWM_WheelLeg_RL (Open-Source World-Model RL Framework · v0.2)",
      foot_repo: "GitHub Repository",
      foot_thanks: "Special thanks to: MuJoCo · MuJoCo Warp · BlinkMimic · SuperMimic · SuperMimic-wheelbipe · MimicNow · AnyMotion · Muon · FlashMimic · QMimic · PartyMimic · XMimic · XSoma · MimicDuo · SCUT South China Tiger (wheeled-legged_RL) · RMInfantry · Fudan Nebula EGA (fudan_rl_wheel_leg) · DDT TITA · USTL COD · Mondo Open-Beni · LimX TRON 1/2. All metrics and demos are measured in simulation; not yet deployed on physical hardware.",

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
      th_ablation: ["Configuration", "Envs & World Model", "VRAM & Speed/Power", "From-Scratch Time", "Core Sim Eval"],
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
