// 浏览器端真物理引擎：Official MuJoCo WASM (mujoco-js@0.0.7) + ONNX Runtime Web (1.20.1) + Three.js (0.170.0)
// 100% 复现 rapidwm_wheelleg Python (sim_base.py / mdp.py / springs.py) 的观测、PMSM 限幅、气弹簧与 50Hz 策略闭环

import * as THREE from "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js";
import loadMujoco from "https://cdn.jsdelivr.net/npm/mujoco-js@0.0.7/dist/mujoco_wasm.js";

// 零外部依赖：基于 36° 折痕角为索引网格生成锐边+曲面平滑法线（保留 CNC 倒角/平面棱角，同时让轮毂顺滑）
function buildCreasedGeometry(verts, idx, creaseAngleRad = Math.PI / 5) {
  const nTri = (idx.length / 3) | 0;
  const nVert = (verts.length / 3) | 0;
  const fNx = new Float32Array(nTri);
  const fNy = new Float32Array(nTri);
  const fNz = new Float32Array(nTri);
  // 统计每个顶点关联的三角面（CSR 压缩邻接表，避免对象分配）
  const counts = new Int32Array(nVert);
  for (let t = 0; t < nTri; t++) {
    const i0 = idx[3 * t], i1 = idx[3 * t + 1], i2 = idx[3 * t + 2];
    counts[i0]++; counts[i1]++; counts[i2]++;
    const ax = verts[3 * i0], ay = verts[3 * i0 + 1], az = verts[3 * i0 + 2];
    const ex1 = verts[3 * i1] - ax, ey1 = verts[3 * i1 + 1] - ay, ez1 = verts[3 * i1 + 2] - az;
    const ex2 = verts[3 * i2] - ax, ey2 = verts[3 * i2 + 1] - ay, ez2 = verts[3 * i2 + 2] - az;
    let nx = ey1 * ez2 - ez1 * ey2;
    let ny = ez1 * ex2 - ex1 * ez2;
    let nz = ex1 * ey2 - ey1 * ex2;
    const len = Math.hypot(nx, ny, nz);
    if (len > 1e-12) { nx /= len; ny /= len; nz /= len; }
    fNx[t] = nx; fNy[t] = ny; fNz[t] = nz;
  }
  const offsets = new Int32Array(nVert + 1);
  for (let v = 0; v < nVert; v++) offsets[v + 1] = offsets[v] + counts[v];
  const adj = new Int32Array(offsets[nVert]);
  const cursor = new Int32Array(offsets.subarray(0, nVert));
  for (let t = 0; t < nTri; t++) {
    adj[cursor[idx[3 * t]]++] = t;
    adj[cursor[idx[3 * t + 1]]++] = t;
    adj[cursor[idx[3 * t + 2]]++] = t;
  }

  const cosThr = Math.cos(creaseAngleRad);
  const outPos = new Float32Array(nTri * 9);
  const outNrm = new Float32Array(nTri * 9);
  for (let t = 0; t < nTri; t++) {
    const nx0 = fNx[t], ny0 = fNy[t], nz0 = fNz[t];
    for (let c = 0; c < 3; c++) {
      const vi = idx[3 * t + c];
      const o = 9 * t + 3 * c;
      outPos[o] = verts[3 * vi];
      outPos[o + 1] = verts[3 * vi + 1];
      outPos[o + 2] = verts[3 * vi + 2];
      let sx = 0, sy = 0, sz = 0;
      const start = offsets[vi], end = offsets[vi + 1];
      for (let p = start; p < end; p++) {
        const nt = adj[p];
        const dot = nx0 * fNx[nt] + ny0 * fNy[nt] + nz0 * fNz[nt];
        if (dot >= cosThr) {
          sx += fNx[nt]; sy += fNy[nt]; sz += fNz[nt];
        }
      }
      const slen = Math.hypot(sx, sy, sz);
      if (slen > 1e-12) {
        outNrm[o] = sx / slen; outNrm[o + 1] = sy / slen; outNrm[o + 2] = sz / slen;
      } else {
        outNrm[o] = nx0; outNrm[o + 1] = ny0; outNrm[o + 2] = nz0;
      }
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(outPos, 3));
  geo.setAttribute("normal", new THREE.BufferAttribute(outNrm, 3));
  return geo;
}

// 生成与 MuJoCo 渲染视频一致的高对比蓝灰棋盘格地板纹理
function createCheckerFloorTexture() {
  const c = document.createElement("canvas");
  c.width = 256;
  c.height = 256;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#cfd9e8";
  ctx.fillRect(0, 0, 256, 256);
  ctx.fillStyle = "#a8b8cf";
  ctx.fillRect(0, 0, 128, 128);
  ctx.fillRect(128, 128, 128, 128);
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(50, 50);
  tex.anisotropy = 8;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

let _mujocoPromise = null;
let _ortPromise = null;

function getMujoco() {
  if (!_mujocoPromise) {
    _mujocoPromise = loadMujoco();
  }
  return _mujocoPromise;
}

function getOrt() {
  if (window.ort) return Promise.resolve(window.ort);
  if (!_ortPromise) {
    _ortPromise = new Promise((resolve, reject) => {
      const sc = document.createElement("script");
      sc.src = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.js";
      sc.onload = () => {
        if (window.ort) {
          window.ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
          window.ort.env.wasm.numThreads = 1;
          window.ort.env.wasm.simd = true;
          resolve(window.ort);
        } else {
          reject(new Error(window.RAPIDWM_I18N?.t("err_ort_load") || "onnxruntime-web 加载失败"));
        }
      };
      sc.onerror = () => reject(new Error(window.RAPIDWM_I18N?.t("err_ort_cdn") || "onnxruntime-web CDN 不可达"));
      document.head.appendChild(sc);
    });
  }
  return _ortPromise;
}

// 3×3 行主序旋转矩阵 R (来自 MuJoCo 四元数 [w, x, y, z])
function quatToMat3(qw, qx, qy, qz) {
  const xx = qx * qx, yy = qy * qy, zz = qz * qz;
  const xy = qx * qy, xz = qx * qz, yz = qy * qz;
  const wx = qw * qx, wy = qw * qy, wz = qw * qz;
  return [
    1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy),
    2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx),
    2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy),
  ];
}

// 精确复现 rapidwm_wheelleg/command.py::inject_jump_pulse (crouch=10, air=air_steps, land=19)
function evalJumpPulse(ageSteps, hBase, jcfg) {
  const n1 = 10, n2 = jcfg.air_steps ?? 16, n3 = 19;
  const hCrouch = jcfg.h_crouch;
  const hLand = jcfg.h_land;
  const hPeak = jcfg.peak_range[1];
  if (ageSteps < 0 || ageSteps >= n1 + n2 + n3) return [hBase, 0.0];
  if (ageSteps < n1) {
    const f = n1 > 1 ? ageSteps / (n1 - 1) : 1.0;
    return [hBase + (hCrouch - hBase) * f, 0.5];
  }
  if (ageSteps < n1 + n2) {
    const k = ageSteps - n1;
    const f = n2 > 1 ? k / (n2 - 1) : 0.5;
    const sRaw = Math.sin((0.15 + 0.70 * f) * Math.PI);
    const sMin = Math.sin(0.15 * Math.PI);
    const sNorm = Math.max(0, Math.min(1, (sRaw - sMin) / Math.max(1 - sMin, 1e-6)));
    return [hCrouch + (hPeak - hCrouch) * (0.35 + 0.65 * sNorm), 1.0];
  }
  const k = ageSteps - n1 - n2;
  const f = n3 > 1 ? k / (n3 - 1) : 1.0;
  return [hLand + (hBase - hLand) * f, 0.0];
}

export class MuJoCoLiveController {
  constructor(canvas3d, onStatus) {
    this.canvas = canvas3d;
    this.onStatus = onStatus || (() => {});
    this.mujoco = null;
    this.ort = null;
    this.model = null;
    this.data = null;
    this.session = null;
    this.sessionsByTier = {};
    this.weightTier = "fast";
    this.basePath = "";
    this.meta = null;
    this.robot = null;
    this.activeSpawn = { x: 0, y: 0, z_add: 0 };
    this.loadToken = 0;
    this.ready = false;
    this.stepping = false;

    // 控制状态
    this.obsRing = null;
    this.aPrev = null;
    this.stepIdx = 0;
    this.simTime = 0;
    this.falls = 0;
    this.peakHCm = 30.0;
    this.jumpAge = -1; // -1 表示未起跳；>=0 表示 50Hz 脉冲步数
    this.jumpCooldown = 0; // 落地防误触缓冲步数
    this.queuedJump = false; // 空中连按空格自动排队，落地稳住后平滑接第二次跳
    this.fallCooldown = 0;
    this.baseFriction = null;
    this.curFriction = 1.0;

    // 相机轨道参数
    this.camAzim = 2.35;
    this.camElev = 0.30;
    this.camDist = 1.65;
    this.camTarget = new THREE.Vector3(0, 0.3, 0);
    this._dragging = false;
    this._lastPt = { x: 0, y: 0 };

    this._initThree();
    this._bindCameraPointer();
  }

  _initThree() {
    this.renderer = new THREE.WebGLRenderer({ canvas: this.canvas, antialias: true, alpha: false, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2.0));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.02;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0xdbe4f0);
    this.scene.fog = new THREE.Fog(0xdbe4f0, 20, 56);

    this.camera = new THREE.PerspectiveCamera(40, 16 / 9, 0.03, 95);

    // 高对比清晰布光（无泛白柔光箱，呈现与 MuJoCo 仿真视频一致的清晰棱角与色彩层次）
    const hemi = new THREE.HemisphereLight(0xf0f6ff, 0x5c6b80, 0.72);
    this.scene.add(hemi);

    this.sunLight = new THREE.DirectionalLight(0xffffff, 1.95);
    this.sunLight.position.set(4.8, 8.8, 5.2);
    this.sunLight.castShadow = true;
    this.sunLight.shadow.mapSize.set(2048, 2048);
    this.sunLight.shadow.camera.near = 0.5;
    this.sunLight.shadow.camera.far = 28;
    const d = 4.6;
    this.sunLight.shadow.camera.left = -d;
    this.sunLight.shadow.camera.right = d;
    this.sunLight.shadow.camera.top = d;
    this.sunLight.shadow.camera.bottom = -d;
    this.sunLight.shadow.bias = -0.0003;
    this.scene.add(this.sunLight);
    this.scene.add(this.sunLight.target);

    const fill = new THREE.DirectionalLight(0xc7ddff, 0.48);
    fill.position.set(-5, 3.5, -4);
    this.scene.add(fill);

    // 经典 MuJoCo 高对比棋盘格地面 + 清晰接影
    const floorGeo = new THREE.PlaneGeometry(100, 100);
    floorGeo.rotateX(-Math.PI / 2);
    const floorMat = new THREE.MeshStandardMaterial({
      map: createCheckerFloorTexture(),
      roughness: 0.86,
      metalness: 0.02,
    });
    this.floorMesh = new THREE.Mesh(floorGeo, floorMat);
    this.floorMesh.receiveShadow = true;
    this.scene.add(this.floorMesh);

    // MuJoCo Z-up 根容器：整体绕 X 轴旋转 -90°，内部直接使用原生 MuJoCo 坐标与矩阵
    this.mjWorld = new THREE.Group();
    this.mjWorld.rotation.x = -Math.PI / 2;
    this.scene.add(this.mjWorld);

    this.geomMeshes = [];
    this._tmpMat4 = new THREE.Matrix4();
    this._tmpPos = new THREE.Vector3();
    this._tmpQuat = new THREE.Quaternion();
    this._tmpScale = new THREE.Vector3(1, 1, 1);
    this._tmpDesired = new THREE.Vector3();
    this._prevRoot = new THREE.Vector3();
    this._currRoot = new THREE.Vector3();
    this._interpRoot = new THREE.Vector3();
    this._lastStepTs = performance.now();
    this._stepDtMs = 20.0;
    this._lastRenderTs = 0;
    this._hasPose = false;
    this.resize();
  }

  resize() {
    const w = this.canvas.clientWidth || 960;
    const h = this.canvas.clientHeight || 540;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  _bindCameraPointer() {
    this.canvas.addEventListener("pointerdown", (e) => {
      this._dragging = true;
      this._lastPt = { x: e.clientX, y: e.clientY };
      this.canvas.setPointerCapture(e.pointerId);
    });
    this.canvas.addEventListener("pointermove", (e) => {
      if (!this._dragging) return;
      const dx = e.clientX - this._lastPt.x;
      const dy = e.clientY - this._lastPt.y;
      this._lastPt = { x: e.clientX, y: e.clientY };
      this.camAzim -= dx * 0.007;
      this.camElev = Math.max(0.06, Math.min(1.25, this.camElev + dy * 0.006));
    });
    const endDrag = () => { this._dragging = false; };
    this.canvas.addEventListener("pointerup", endDrag);
    this.canvas.addEventListener("pointercancel", endDrag);
    this.canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.camDist = Math.max(0.45, Math.min(6.0, this.camDist * (1 + Math.sign(e.deltaY) * 0.08)));
    }, { passive: false });
  }

  _disposeSceneGeoms() {
    for (const item of this.geomMeshes) {
      this.mjWorld.remove(item.mesh);
      item.mesh.geometry?.dispose?.();
      item.mesh.material?.dispose?.();
    }
    this.geomMeshes = [];
  }

  _disposePhysics() {
    if (this.data) {
      try { this.data.delete(); } catch {}
      this.data = null;
    }
    if (this.model) {
      try { this.model.delete(); } catch {}
      this.model = null;
    }
  }

  async loadRobot(robot, basePath, weightTier = "fast") {
    const tok = ++this.loadToken;
    this.ready = false;
    this.robot = robot;
    this.basePath = basePath;
    this.sessionsByTier = {};
    this.onStatus("loading", { key: "st_loading_policy", args: [{ __robotField: "shortName" }] });

    const [mujoco, ort, metaRes] = await Promise.all([
      getMujoco(),
      getOrt(),
      fetch(`${basePath}/meta.json`, { cache: "no-store" }),
    ]);
    if (tok !== this.loadToken) return false;
    if (!metaRes.ok) throw new Error(window.RAPIDWM_I18N?.t("err_meta", basePath) || `未找到 ${basePath}/meta.json`);
    const meta = await metaRes.json();
    this.mujoco = mujoco;
    this.ort = ort;
    this.meta = meta;

    const weights = meta.weights || { fast: "policy_fast.onnx" };
    const useTier = weights[weightTier] ? weightTier : (weights.fast ? "fast" : Object.keys(weights)[0]);
    this.weightTier = useTier;
    const onnxFile = weights[useTier] || "policy_fast.onnx";

    // 写入虚拟文件系统 /working/<rid>/model.xml 与所有 meshes/*.stl
    const vdir = `/working/${robot.id}`;
    try { mujoco.FS.mkdirTree(`${vdir}/meshes`); } catch {}

    const [xmlRes, onnxBuf, ...meshBufs] = await Promise.all([
      fetch(`${basePath}/model.xml`, { cache: "no-store" }),
      fetch(`${basePath}/${onnxFile}`, { cache: "no-store" }).then((r) => {
        if (!r.ok) throw new Error(window.RAPIDWM_I18N?.t("err_weight", onnxFile) || `缺失权重 ${onnxFile}`);
        return r.arrayBuffer();
      }),
      ...meta.meshes.map(async (rel) => {
        const r = await fetch(`${basePath}/${rel}`, { cache: "no-store" });
        if (!r.ok) throw new Error(window.RAPIDWM_I18N?.t("err_mesh", rel) || `缺失网格 ${rel}`);
        return [rel, new Uint8Array(await r.arrayBuffer())];
      }),
    ]);
    if (tok !== this.loadToken) return false;
    const onnxSession = await ort.InferenceSession.create(new Uint8Array(onnxBuf), { executionProviders: ["wasm"] });
    const xmlBytes = new Uint8Array(await xmlRes.arrayBuffer());
    mujoco.FS.writeFile(`${vdir}/model.xml`, xmlBytes);
    for (const [rel, buf] of meshBufs) {
      mujoco.FS.writeFile(`${vdir}/${rel}`, buf);
    }

    this._disposePhysics();
    this._disposeSceneGeoms();

    this.model = mujoco.MjModel.loadFromXML(`${vdir}/model.xml`);
    this.data = new mujoco.MjData(this.model);
    this.session = onnxSession;
    this.sessionsByTier[useTier] = onnxSession;

    // 备份基础地面/轮子摩擦系数用于滑块实时缩放
    this.baseFriction = new Float64Array(this.model.geom_friction.length);
    for (let i = 0; i < this.model.geom_friction.length; i++) {
      this.baseFriction[i] = this.model.geom_friction[i];
    }

    this._buildThreeGeomsFromModel();
    this.camDist = Math.max(0.85, Math.min(3.2, meta.z_stand * 4.4));
    this.reset(this.activeSpawn);
    this.ready = true;
    this.onStatus("live", { key: "st_live", args: [{ __robotField: "shortName" }, { __robotField: "trainTime" }] });
    return true;
  }

  async setWeightTier(tier) {
    if (!this.meta || !this.ort || !this.robot) return false;
    const weights = this.meta.weights || {};
    if (!weights[tier]) return false;
    if (this.weightTier === tier && this.sessionsByTier[tier]) return true;
    this.onStatus("loading", { key: "st_switching_weight", args: [{ __robotField: "shortName" }] });
    if (!this.sessionsByTier[tier]) {
      const r = await fetch(`${this.basePath}/${weights[tier]}`, { cache: "no-store" });
      if (!r.ok) throw new Error(window.RAPIDWM_I18N?.t("err_weight", weights[tier]) || `缺失权重 ${weights[tier]}`);
      this.sessionsByTier[tier] = await this.ort.InferenceSession.create(
        new Uint8Array(await r.arrayBuffer()),
        { executionProviders: ["wasm"] }
      );
    }
    this.session = this.sessionsByTier[tier];
    this.weightTier = tier;
    this.reset(this.activeSpawn);
    this.onStatus("live", { key: "st_live", args: [{ __robotField: "shortName" }, { __robotField: "trainTime" }] });
    return true;
  }

  setSkillLane(skillName) {
    const spMap = this.meta?.skill_spawns || {};
    const sp = spMap[skillName] || spMap.flat || { x: 0, y: 0, z_add: 0 };
    this.activeSpawn = sp;
    if (this.ready) this.reset(sp);
    return sp;
  }

  _buildThreeGeomsFromModel() {
    const m = this.model;
    const ngeom = m.ngeom;
    const gtypeArr = m.geom_type;
    const gsizeArr = m.geom_size;
    const grgbaArr = m.geom_rgba;
    const gdataArr = m.geom_dataid;
    const gcontArr = m.geom_contype;
    const gaffArr = m.geom_conaffinity;
    const ggroupArr = m.geom_group;
    const gbodyArr = m.geom_bodyid;
    const wheelBodySet = new Set(this.meta?.wheel_body_ids || []);

    // 若该机器人模型存在 group=1 的高精度 <visual> 网格，则仅渲染 group=1（彻底消除 group=0 碰撞副本重影）
    let hasGroup1Visual = false;
    for (let g = 0; g < ngeom; g++) {
      const bid = gbodyArr ? gbodyArr[g] : 0;
      if (bid > 0 && gtypeArr[g] === 7 && gcontArr[g] === 0 && ggroupArr && ggroupArr[g] === 1 && grgbaArr[4 * g + 3] >= 0.5) {
        hasGroup1Visual = true;
        break;
      }
    }

    // MuJoCo mjtGeom 常量: 0=PLANE, 2=SPHERE, 3=CAPSULE, 5=CYLINDER, 6=BOX, 7=MESH
    for (let g = 0; g < ngeom; g++) {
      const gt = gtypeArr[g];
      if (gt === 0) continue; // 地面用 Three.js 棋盘格接影平面
      const a = grgbaArr[4 * g + 3];
      if (a <= 0.02) continue;

      const bid = gbodyArr ? gbodyArr[g] : 0;
      const isWorld = bid === 0;
      if (!isWorld) {
        // 严格对齐 MuJoCo 视频渲染：隐藏所有碰撞代理盒/圆柱（contype!=0 或 group>=3）及半透明碰撞副本
        if (gcontArr[g] !== 0 || (gaffArr && gaffArr[g] !== 0)) continue;
        if (ggroupArr && ggroupArr[g] >= 3) continue;
        if (a < 0.5) continue;
        if (hasGroup1Visual && ggroupArr && ggroupArr[g] !== 1) continue;
      }

      const sx = gsizeArr[3 * g], sy = gsizeArr[3 * g + 1], sz = gsizeArr[3 * g + 2];
      let geo = null;

      if (gt === 7) {
        const mid = gdataArr[g];
        if (mid < 0) continue;
        const vadr = m.mesh_vertadr[mid];
        const vnum = m.mesh_vertnum[mid];
        const fadr = m.mesh_faceadr[mid];
        const fnum = m.mesh_facenum[mid];
        const verts = new Float32Array(vnum * 3);
        for (let k = 0; k < vnum * 3; k++) verts[k] = m.mesh_vert[vadr * 3 + k];
        const idx = new Uint32Array(fnum * 3);
        for (let k = 0; k < fnum * 3; k++) idx[k] = m.mesh_face[fadr * 3 + k];
        // 36° 锐边折痕法线：保留 CNC 倒角/平面棱角，同时保持轮毂与曲面顺滑
        geo = buildCreasedGeometry(verts, idx, Math.PI / 5);
      } else if (gt === 6) {
        geo = new THREE.BoxGeometry(sx * 2, sy * 2, sz * 2);
      } else if (gt === 2) {
        geo = new THREE.SphereGeometry(sx, 24, 18);
      } else if (gt === 5) {
        geo = new THREE.CylinderGeometry(sx, sx, sy * 2, 28);
        geo.rotateX(Math.PI / 2); // MuJoCo 圆柱轴向为 Z
      } else if (gt === 3) {
        geo = new THREE.CapsuleGeometry(sx, sy * 2, 10, 20);
        geo.rotateX(Math.PI / 2);
      } else {
        continue;
      }

      const isWheel = !isWorld && wheelBodySet.has(bid);

      let r = grgbaArr[4 * g], gg = grgbaArr[4 * g + 1], b = grgbaArr[4 * g + 2];
      const isDefaultGrey = Math.abs(r - 0.5) < 0.04 && Math.abs(gg - 0.5) < 0.04 && Math.abs(b - 0.5) < 0.04;
      let roughness = 0.50;
      let metalness = 0.14;

      if (isWorld) {
        roughness = 0.68;
        metalness = 0.04;
      } else if (isWheel) {
        if (isDefaultGrey || (r > 0.78 && gg > 0.78 && b > 0.78)) {
          r = 0.09; gg = 0.10; b = 0.12;
        }
        roughness = 0.80;
        metalness = 0.06;
      } else {
        if (isDefaultGrey) {
          r = 0.72; gg = 0.76; b = 0.82;
        } else if (r < 0.06 && gg < 0.06 && b < 0.06) {
          r = 0.12; gg = 0.14; b = 0.18;
        }
        roughness = 0.46;
        metalness = 0.18;
      }

      const mat = new THREE.MeshStandardMaterial({
        color: new THREE.Color(r, gg, b),
        roughness,
        metalness,
        transparent: a < 0.99,
        opacity: a,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      this.mjWorld.add(mesh);
      this.geomMeshes.push({
        gid: g,
        mesh,
        isWorld,
        prevPos: new THREE.Vector3(),
        currPos: new THREE.Vector3(),
        prevQuat: new THREE.Quaternion(),
        currQuat: new THREE.Quaternion(),
      });
    }
  }

  reset(spawnOverride = null) {
    if (!this.model || !this.data || !this.meta) return;
    const meta = this.meta;
    const sp = spawnOverride || this.activeSpawn || { x: 0, y: 0, z_add: 0 };
    this.mujoco.mj_resetData(this.model, this.data);
    this.data.qpos[0] = sp.x || 0;
    this.data.qpos[1] = sp.y || 0;
    this.data.qpos[2] = meta.z_stand + (sp.z_add || 0);
    this.data.qpos[3] = 1;
    this.data.qpos[4] = 0;
    this.data.qpos[5] = 0;
    this.data.qpos[6] = 0;
    for (let i = 0; i < meta.q_stand.length; i++) {
      this.data.qpos[meta.qpos_adr[i]] = meta.q_stand[i];
    }
    this.mujoco.mj_forward(this.model, this.data);

    this.aPrev = new Float32Array(meta.act_dim);
    this.obsRing = new Float32Array(meta.hist * meta.obs_dim);
    const o0 = this._buildObs();
    for (let h = 0; h < meta.hist; h++) {
      this.obsRing.set(o0, h * meta.obs_dim);
    }
    this.stepIdx = 0;
    this.simTime = 0;
    this.peakHCm = meta.z_stand * 100.0;
    this.jumpAge = -1;
    this.jumpCooldown = 0;
    this.queuedJump = false;
    this.fallCooldown = 0;
    this._stepDtMs = (meta.control_dt || 0.02) * 1000.0;
    this._capturePhysicsPose(true);
  }

  triggerJump(force = false) {
    if (force) {
      this.jumpAge = 0;
      this.jumpCooldown = 0;
      this.queuedJump = false;
      return;
    }
    if (this.jumpAge < 0 && this.jumpCooldown <= 0) {
      this.jumpAge = 0;
      this.queuedJump = false;
    } else if (this.jumpAge >= 12 || this.jumpCooldown > 0) {
      this.queuedJump = true;
    }
  }

  triggerPush() {
    if (!this.data) return;
    const sgn = Math.random() > 0.5 ? 1 : -1;
    this.data.qvel[0] += sgn * 0.75;
    this.data.qvel[1] += (Math.random() - 0.5) * 0.45;
    this.data.qvel[4] += sgn * 0.85;
  }

  setFriction(scale) {
    if (!this.model || !this.baseFriction) return;
    if (Math.abs(scale - this.curFriction) < 1e-3) return;
    this.curFriction = scale;
    const fr = this.model.geom_friction;
    for (let g = 0; g < this.model.ngeom; g++) {
      fr[3 * g] = this.baseFriction[3 * g] * scale;
    }
  }

  _buildObs() {
    const meta = this.meta;
    const qp = this.data.qpos;
    const qv = this.data.qvel;
    const R = quatToMat3(qp[3], qp[4], qp[5], qp[6]);
    const obs = new Float32Array(meta.obs_dim);
    let k = 0;
    // 1) q_leg - q_default_leg
    for (let i = 0; i < meta.n_leg; i++) {
      const ji = meta.act_leg_idx[i];
      obs[k++] = qp[meta.qpos_adr[ji]] - meta.q_default_leg[i];
    }
    // 2) qd_leg
    for (let i = 0; i < meta.n_leg; i++) {
      const ji = meta.act_leg_idx[i];
      obs[k++] = qv[meta.qvel_adr[ji]];
    }
    // 3) qd_wheel
    for (let i = 0; i < meta.n_wheel; i++) {
      const ji = meta.act_wheel_idx[i];
      obs[k++] = qv[meta.qvel_adr[ji]];
    }
    // 4) optional wheel sin/cos
    if (meta.commands.wheel_sincos) {
      for (let i = 0; i < meta.n_wheel; i++) {
        const qw = qp[meta.qpos_adr[meta.act_wheel_idx[i]]];
        obs[k++] = Math.sin(qw);
      }
      for (let i = 0; i < meta.n_wheel; i++) {
        const qw = qp[meta.qpos_adr[meta.act_wheel_idx[i]]];
        obs[k++] = Math.cos(qw);
      }
    }
    // 5) w_b (MuJoCo freejoint qvel[3:6] 已为机体系角速度)
    obs[k++] = qv[3];
    obs[k++] = qv[4];
    obs[k++] = qv[5];
    // 6) g_b = -R[2, :] (重力单位向量投影至机体系)
    obs[k++] = -R[6];
    obs[k++] = -R[7];
    obs[k++] = -R[8];
    // 7) a_prev
    for (let i = 0; i < meta.act_dim; i++) {
      obs[k++] = this.aPrev[i];
    }
    return obs;
  }

  _buildGoal(vxCmd, wzCmd, hBaseM) {
    const meta = this.meta;
    const goal = new Float32Array(meta.goal_frames * meta.cmd_dim);
    let jcfg = meta.jump;
    if (this.jumpAge >= 0 && jcfg && (jcfg.flat_peak || jcfg.run_peak)) {
      const onFlat = !this.activeSpawn || (Math.abs(this.activeSpawn.y || 0) < 0.5);
      if (onFlat) {
        const pk = Math.abs(vxCmd) > 0.25
          ? (jcfg.run_peak ?? jcfg.peak_range[1])
          : (jcfg.flat_peak ?? jcfg.peak_range[1]);
        jcfg = { ...jcfg, peak_range: [jcfg.peak_range[0], pk] };
      }
    }
    for (let f = 0; f < meta.goal_frames; f++) {
      const off = f * meta.cmd_dim;
      goal[off + 0] = vxCmd;
      goal[off + 1] = 0.0;
      goal[off + 2] = wzCmd;
      if (this.jumpAge >= 0) {
        const [hj, jflag] = evalJumpPulse(this.jumpAge + f, hBaseM, jcfg);
        goal[off + 3] = hj;
        if (meta.cmd_dim >= 5) goal[off + 4] = jflag;
      } else {
        goal[off + 3] = hBaseM;
        if (meta.cmd_dim >= 5) goal[off + 4] = 0.0;
      }
    }
    return goal;
  }

  _applyControlsAndStepSubsteps(act) {
    const meta = this.meta;
    const la = meta.leg_act;
    const wa = meta.wheel_act;
    const sp = meta.spring;
    const qp = this.data.qpos;
    const qv = this.data.qvel;
    const ctrl = this.data.ctrl;
    const kmL = Math.max(1.0 - la.motor_knee, 1e-3);
    const kmW = Math.max(1.0 - wa.motor_knee, 1e-3);

    for (let sub = 0; sub < meta.decimation; sub++) {
      // 腿关节位置伺服 + 4 象限 PMSM 外特性限幅（支持分关节 kp/kd/tau_max/vel_max/action_scale）
      for (let i = 0; i < meta.n_leg; i++) {
        const ji = meta.act_leg_idx[i];
        const q = qp[meta.qpos_adr[ji]];
        const qd = qv[meta.qvel_adr[ji]];
        const kp = la.kp_arr ? la.kp_arr[i] : la.kp;
        const kd = la.kd_arr ? la.kd_arr[i] : la.kd;
        const tMax = la.tau_max_arr ? la.tau_max_arr[i] : la.tau_max;
        const vMax = la.vel_max_arr ? la.vel_max_arr[i] : la.vel_max;
        const aScale = la.action_scale_arr ? la.action_scale_arr[i] : la.action_scale;
        let uPos = meta.q_default_leg[i] + aScale * act[i];
        if (la.pmsm_clip) {
          const wr = qd / Math.max(vMax, 1e-6);
          const tLo = tMax * Math.max(-1, Math.min(1, (-1 - wr) / kmL));
          const tHi = tMax * Math.max(-1, Math.min(1, (1 - wr) / kmL));
          const pLo = q + (tLo + kd * qd) / Math.max(kp, 1e-6);
          const pHi = q + (tHi + kd * qd) / Math.max(kp, 1e-6);
          uPos = Math.min(Math.max(uPos, pLo), pHi);
        }
        ctrl[meta.leg_act_ids[i]] = uPos;
      }
      // 轮关节速度伺服 + PMSM 限幅
      for (let i = 0; i < meta.n_wheel; i++) {
        const ji = meta.act_wheel_idx[i];
        const qd = qv[meta.qvel_adr[ji]];
        let uVel = Math.max(-wa.vel_max, Math.min(wa.vel_max, wa.action_scale * act[meta.n_leg + i]));
        if (wa.pmsm_clip) {
          const wr = qd / Math.max(wa.vel_max, 1e-6);
          const tLo = wa.tau_max * Math.max(-1, Math.min(1, (-1 - wr) / kmW));
          const tHi = wa.tau_max * Math.max(-1, Math.min(1, (1 - wr) / kmW));
          const vLo = qd + tLo / Math.max(wa.kv, 1e-6);
          const vHi = qd + tHi / Math.max(wa.kv, 1e-6);
          uVel = Math.min(Math.max(uVel, vLo), vHi);
        }
        ctrl[meta.wheel_act_ids[i]] = uVel;
      }
      // 线性气弹簧辅助力（如华南虎轮腿 wheelbipe_v14_2）
      if (sp.kind === "linear" && meta.n_spring > 0) {
        const slope = (sp.force_up - sp.force_down) / Math.max(sp.length, 1e-6);
        for (let i = 0; i < meta.n_spring; i++) {
          const qsp = qp[meta.qpos_adr[meta.spring_idx[i]]];
          const len = Math.max(0, sp.offset - qsp);
          ctrl[meta.spring_act_ids[i]] = sp.force_down + slope * len;
        }
      }
      this.mujoco.mj_step(this.model, this.data);
    }
  }

  async stepControl(vxCmd, wzCmd, hCmCmd, frictionScale) {
    if (!this.ready || this.stepping) return null;
    this.stepping = true;
    try {
      const meta = this.meta;
      this.setFriction(frictionScale);

      // 倒地自动扶正保护
      const R = quatToMat3(this.data.qpos[3], this.data.qpos[4], this.data.qpos[5], this.data.qpos[6]);
      if (R[8] < 0.35 || this.data.qpos[2] < 0.04 || !Number.isFinite(this.data.qpos[2])) {
        if (this.fallCooldown === 0) this.falls += 1;
        this.fallCooldown += 1;
        if (this.fallCooldown > 25) this.reset();
        else this._capturePhysicsPose(false);
        return this._readTelemetry(vxCmd, wzCmd, hCmCmd);
      }
      this.fallCooldown = 0;

      const obs = this._buildObs();
      this.obsRing.copyWithin(0, meta.obs_dim);
      this.obsRing.set(obs, (meta.hist - 1) * meta.obs_dim);

      const hBaseM = Math.max(meta.commands.height_range[0], Math.min(meta.commands.height_range[1], hCmCmd / 100.0));
      const goal = this._buildGoal(vxCmd, wzCmd, hBaseM);
      const feeds = {
        obs_hist_flat: new this.ort.Tensor("float32", this.obsRing, [1, meta.hist * meta.obs_dim]),
        goal: new this.ort.Tensor("float32", goal, [1, meta.goal_frames * meta.cmd_dim]),
      };
      const results = await this.session.run(feeds);
      const rawAct = results.action.data;
      const clip = meta.commands.action_clip;
      const act = new Float32Array(meta.act_dim);
      for (let i = 0; i < meta.act_dim; i++) {
        act[i] = Math.max(-clip, Math.min(clip, rawAct[i]));
      }
      this.aPrev.set(act);

      this._applyControlsAndStepSubsteps(act);
      this.stepIdx += 1;
      this.simTime += meta.control_dt;
      const jumpTotalSteps = 10 + (meta.jump?.air_steps ?? 16) + 19;
      if (this.jumpAge >= 0) {
        this.jumpAge += 1;
        if (this.jumpAge >= jumpTotalSteps) {
          this.jumpAge = -1;
          this.jumpCooldown = 10;
        }
      } else if (this.jumpCooldown > 0) {
        this.jumpCooldown -= 1;
      }
      if (this.queuedJump && this.jumpAge < 0 && this.jumpCooldown <= 0) {
        const Rnow = quatToMat3(this.data.qpos[3], this.data.qpos[4], this.data.qpos[5], this.data.qpos[6]);
        if (Rnow[8] > 0.85 && Math.abs(this.data.qvel[2]) < 0.35) {
          this.jumpAge = 0;
          this.queuedJump = false;
        }
      }

      const hNowCm = this.data.qpos[2] * 100.0;
      if (hNowCm > this.peakHCm) this.peakHCm = hNowCm;
      this._capturePhysicsPose(false);
      return this._readTelemetry(vxCmd, wzCmd, hCmCmd);
    } finally {
      this.stepping = false;
    }
  }

  _readTelemetry(vxCmd, wzCmd, hCmCmd) {
    const qp = this.data.qpos;
    const qv = this.data.qvel;
    const R = quatToMat3(qp[3], qp[4], qp[5], qp[6]);
    const yaw = Math.atan2(R[3], R[0]);
    const vxHeading = Math.cos(yaw) * qv[0] + Math.sin(yaw) * qv[1];
    let targetHCm = hCmCmd;
    if (this.jumpAge >= 0) {
      const [hj] = evalJumpPulse(this.jumpAge, hCmCmd / 100.0, this.meta.jump);
      targetHCm = hj * 100.0;
    }
    return {
      t: this.simTime,
      x: qp[0],
      vx: vxHeading,
      wz: qv[5],
      hCm: qp[2] * 100.0,
      targetVx: vxCmd,
      targetWz: wzCmd,
      targetH: targetHCm,
      peakHCm: this.peakHCm,
      falls: this.falls,
    };
  }

  _capturePhysicsPose(snap) {
    // 仅在 50Hz 物理步进或重置时采样双缓冲位姿，不在物理线程直接触发 WebGL render，
    // 彻底消除与 60/120/144/240Hz 显示器 rAF 失步导致的拍频双影/残影与抖动。
    if (!this.data) return;
    const gpos = this.data.geom_xpos;
    const gmat = this.data.geom_xmat;
    const M = this._tmpMat4;
    const doSnap = snap || !this._hasPose;

    for (let i = 0; i < this.geomMeshes.length; i++) {
      const item = this.geomMeshes[i];
      if (item.isWorld && !doSnap) continue;
      if (!doSnap) {
        item.prevPos.copy(item.currPos);
        item.prevQuat.copy(item.currQuat);
      }
      const p3 = 3 * item.gid;
      const m9 = 9 * item.gid;
      M.set(
        gmat[m9 + 0], gmat[m9 + 1], gmat[m9 + 2], gpos[p3 + 0],
        gmat[m9 + 3], gmat[m9 + 4], gmat[m9 + 5], gpos[p3 + 1],
        gmat[m9 + 6], gmat[m9 + 7], gmat[m9 + 8], gpos[p3 + 2],
        0, 0, 0, 1
      );
      M.decompose(item.currPos, item.currQuat, this._tmpScale);
      if (doSnap) {
        item.prevPos.copy(item.currPos);
        item.prevQuat.copy(item.currQuat);
        item.mesh.position.copy(item.currPos);
        item.mesh.quaternion.copy(item.currQuat);
      }
    }

    const rx = this.data.qpos[0];
    const ry = this.data.qpos[1];
    const rz = this.data.qpos[2];
    if (doSnap) {
      this._prevRoot.set(rx, ry, rz);
      this._currRoot.set(rx, ry, rz);
      this.camTarget.set(rx, Math.max(0.10, rz * 0.85), -ry);
    } else {
      this._prevRoot.copy(this._currRoot);
      this._currRoot.set(rx, ry, rz);
    }
    const now = performance.now();
    if (doSnap) {
      this._stepDtMs = (this.meta?.control_dt || 0.02) * 1000.0;
    } else if (this._lastStepTs > 0) {
      const measured = now - this._lastStepTs;
      if (measured >= 10.0 && measured <= 80.0) {
        this._stepDtMs = 0.75 * this._stepDtMs + 0.25 * measured;
      }
    }
    this._lastStepTs = now;
    this._hasPose = true;
  }

  renderFrame(_rafTs = 0, playing = true) {
    // 全局唯一 WebGL 渲染入口（由浏览器 rAF 按显示器 VSync 节拍调用），
    // 对 50Hz 物理双缓冲位姿执行时间插值（LERP + SLERP）与帧率无关相机平滑，确保 60–240Hz 屏均无残影。
    if (!this.ready || !this.data || !this._hasPose) return;

    const nowTs = performance.now();
    const dtSec = this._lastRenderTs > 0
      ? Math.max(0.001, Math.min(0.05, (nowTs - this._lastRenderTs) / 1000.0))
      : 0.016;
    this._lastRenderTs = nowTs;

    const alpha = playing
      ? Math.max(0.0, Math.min(1.0, (nowTs - this._lastStepTs) / Math.max(this._stepDtMs, 1.0)))
      : 1.0;

    for (let i = 0; i < this.geomMeshes.length; i++) {
      const item = this.geomMeshes[i];
      if (item.isWorld) continue;
      item.mesh.position.lerpVectors(item.prevPos, item.currPos, alpha);
      item.mesh.quaternion.slerpQuaternions(item.prevQuat, item.currQuat, alpha);
    }

    this._interpRoot.lerpVectors(this._prevRoot, this._currRoot, alpha);
    const rx = this._interpRoot.x;
    const ry = this._interpRoot.y;
    const rz = this._interpRoot.z;
    this._tmpDesired.set(rx, Math.max(0.10, rz * 0.85), -ry);

    // 帧率无关指数平滑（约 0.10s 时间常数），避免高刷屏相机过度追赶造成物体反向抖动
    const camSmooth = 1.0 - Math.exp(-dtSec / 0.10);
    this.camTarget.lerp(this._tmpDesired, camSmooth);

    // 棋盘格地板按 2 m 纹理周期对齐世界坐标
    this.floorMesh.position.x = Math.round(rx * 0.5) * 2.0;
    this.floorMesh.position.z = Math.round(-ry * 0.5) * 2.0;
    this.sunLight.position.set(rx + 4.5, 8.0, -ry + 5.0);
    this.sunLight.target.position.set(rx, 0, -ry);

    const cx = this.camTarget.x + this.camDist * Math.cos(this.camElev) * Math.cos(this.camAzim);
    const cy = this.camTarget.y + this.camDist * Math.sin(this.camElev);
    const cz = this.camTarget.z + this.camDist * Math.cos(this.camElev) * Math.sin(this.camAzim);
    this.camera.position.set(cx, Math.max(0.12, cy), cz);
    this.camera.lookAt(this.camTarget);
    this.renderer.render(this.scene, this.camera);
  }
}

window.MuJoCoLiveController = MuJoCoLiveController;
window.dispatchEvent(new CustomEvent("mujoco-live-ready"));
