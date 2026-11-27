/**
 * Main entry point for Gensong Omni Browser MuJoCo WASM + ONNX Runtime Web simulator.
 */

import loadMujoco from "https://cdn.jsdelivr.net/npm/mujoco-js@0.0.7/dist/mujoco_wasm.js";
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.min.mjs";

import { InputManager } from "./gamepad.js?v=13";
import { MODE_1W_L, MODE_1W_R, MODE_2W, MODE_4W, OmniController } from "./omni_controller.js?v=13";
import { MujocoRenderer } from "./renderer.js?v=13";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
ort.env.wasm.numThreads = 1; // Single-thread WASM works everywhere without COOP/COEP headers!

const $ = (id) => document.getElementById(id);

const SHORT_SCENE_LABELS = {
  scene_park: "综合测试场",
  scene_flat: "平地",
  scene_stairs: "双楼梯",
  scene_slopes: "斜坡",
};

function setLoading(pct, msg) {
  $("loading-progress").style.width = `${Math.round(pct)}%`;
  $("loading-status").textContent = msg;
}

async function fetchUint8Array(url) {
  const resp = await fetch(url, { cache: "no-store" });
  if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${url}`);
  return new Uint8Array(await resp.arrayBuffer());
}

async function main() {
  try {
    setLoading(5, "加载机器人与策略配置 (web_config.json)...");
    const cfgResp = await fetch("./assets/web_config.json", { cache: "no-store" });
    if (!cfgResp.ok) throw new Error(`Failed to load web_config.json (${cfgResp.status})`);
    const cfg = await cfgResp.json();

    // Populate inline terrain segmented switcher
    const sceneTabs = $("scene-tabs");
    const sceneBtns = new Map();
    for (const s of cfg.scenes) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "seg-btn";
      btn.dataset.scene = s.id;
      btn.textContent = SHORT_SCENE_LABELS[s.id] || s.label;
      btn.title = s.label;
      sceneTabs.appendChild(btn);
      sceneBtns.set(s.id, btn);
    }

    setLoading(15, "初始化 MuJoCo WebAssembly 物理引擎...");
    const mujoco = await loadMujoco();
    mujoco.FS.mkdir("/working");
    mujoco.FS.mount(mujoco.MEMFS, { root: "." }, "/working");
    mujoco.FS.mkdir("/working/meshes");

    // Preload all 28 STL meshes in parallel into Emscripten MEMFS
    setLoading(25, `加载机器人 3D 网格资源 (0 / ${cfg.meshes.length})...`);
    let loadedMeshes = 0;
    await Promise.all(
      cfg.meshes.map(async (fname) => {
        const bytes = await fetchUint8Array(`./assets/meshes/${fname}`);
        mujoco.FS.writeFile(`/working/meshes/${fname}`, bytes);
        loadedMeshes++;
        const pct = 25 + (45 * loadedMeshes) / cfg.meshes.length;
        setLoading(pct, `加载机器人 3D 网格资源 (${loadedMeshes} / ${cfg.meshes.length})...`);
      })
    );

    setLoading(75, "加载 Stage 3 v13 统一全身 3m/s RL 策略 (ONNX 2.8 MB)...");
    const policyBytes = await fetchUint8Array("./assets/policy.onnx");
    const session = await ort.InferenceSession.create(policyBytes, {
      executionProviders: ["wasm"],
    });
    const inputName = session.inputNames[0];
    const outputName = session.outputNames[0];

    setLoading(88, "初始化 Three.js 3D 仿真视口...");
    const renderer = new MujocoRenderer($("canvas-container"));
    const controller = new OmniController(cfg);

    let model = null;
    let data = null;
    let currentSceneId = cfg.scenes[0].id;
    let pushStepsRemaining = 0;
    let pushForceVec = [0, 0, 0];

    function setActiveSceneTab(sceneId) {
      for (const [id, btn] of sceneBtns.entries()) {
        btn.classList.toggle("active", id === sceneId);
      }
    }

    async function loadScene(sceneId) {
      currentSceneId = sceneId;
      setActiveSceneTab(sceneId);
      const xmlResp = await fetch(`./assets/scenes/${sceneId}.xml`);
      if (!xmlResp.ok) throw new Error(`Failed to load scene ${sceneId}.xml`);
      const xmlText = await xmlResp.text();
      const vfsPath = `/working/${sceneId}.xml`;
      mujoco.FS.writeFile(vfsPath, xmlText);

      if (data) data.delete();
      if (model) model.delete();
      model = mujoco.MjModel.loadFromXML(vfsPath);
      data = new mujoco.MjData(model);

      controller.resetRobot(mujoco, model, data, input.state.mode);
      renderer.buildFromModel(model);
      renderer.snapCameraToRobot(data);
    }

    const CAMERA_MODES = [
      { id: "chase", label: "追尾跟随", tip: "视角跟随位置与车头转向 (按 V 切换，按 C 回正)" },
      { id: "position", label: "位置跟随", tip: "仅跟随机器人位移，不自动旋转视角 (按 V 切换)" },
      { id: "free", label: "自由视角", tip: "关闭自动跟随，完全手动轨道视角 (按 V 切换)" },
    ];
    let camModeIdx = 0;

    function applyCameraMode(idx) {
      camModeIdx = ((idx % CAMERA_MODES.length) + CAMERA_MODES.length) % CAMERA_MODES.length;
      const cm = CAMERA_MODES[camModeIdx];
      renderer.setCameraMode(cm.id);
      const chk = $("chk-follow-cam");
      chk.checked = cm.id !== "free";
      const btn = $("btn-toggle-cam");
      btn.classList.toggle("is-on", cm.id !== "free");
      btn.setAttribute("aria-pressed", String(cm.id !== "free"));
      btn.title = cm.tip;
      const lbl = $("cam-mode-label");
      if (lbl) lbl.textContent = cm.label;
    }

    const input = new InputManager(cfg, {
      onReset: () => {
        if (model && data) {
          controller.resetRobot(mujoco, model, data, input.state.mode);
          renderer.snapCameraToRobot(data);
        }
      },
      onRecenter: () => {
        if (data) renderer.snapCameraToRobot(data);
      },
      onCycleCamera: () => {
        applyCameraMode(camModeIdx + 1);
      },
      onStateChange: (st) => syncHudFromState(st),
    });

    function syncHudFromState(st) {
      document.querySelectorAll(".mode-key").forEach((btn) => {
        btn.classList.toggle("active", Number(btn.dataset.mode) === st.mode);
      });
      const slider = $("height-slider");
      const key = st.mode === MODE_4W ? "4w" : st.mode === MODE_2W ? "2w" : "1w";
      const [lo, hi] = cfg.height_ranges[key];
      slider.min = String(lo);
      slider.max = String(hi);
      slider.disabled = st.mode === MODE_1W_L || st.mode === MODE_1W_R;
      slider.value = st.targetHeight.toFixed(3);
      $("height-readout").textContent = `${st.targetHeight.toFixed(3)} m`;
      $("height-min-label").textContent = lo.toFixed(2);
      $("height-max-label").textContent = `${hi.toFixed(2)} m`;
      $("chk-stair-override").checked = st.stairOverride;
      $("btn-stair-override").setAttribute("aria-pressed", String(st.stairOverride));
      syncBoostChip(st);
    }

    function syncBoostChip(st) {
      const chip = $("btn-boost");
      const text = $("boost-chip-text");
      if (!chip || !text) return;
      const g = st.effectiveGear ?? (st.boost ? 2 : 0);
      chip.setAttribute("aria-pressed", String(g > 0));
      chip.classList.toggle("state-active", g === 1);
      chip.classList.toggle("state-manual", g === 2);
      text.textContent = g === 2 ? "极速 3.0" : g === 1 ? "高速 1.6" : "常规 0.7";
    }

    // Bind Terrain Tabs
    for (const [id, btn] of sceneBtns.entries()) {
      btn.addEventListener("click", async () => {
        if (id !== currentSceneId) await loadScene(id);
      });
    }

    // Bind Top-Right Utility Controls
    $("btn-push").addEventListener("click", () => {
      const angle = Math.random() * Math.PI * 2;
      const mag = input.state.mode === MODE_1W_L || input.state.mode === MODE_1W_R ? 55 : 160;
      pushForceVec = [Math.cos(angle) * mag, Math.sin(angle) * mag, 0];
      pushStepsRemaining = 12; // 0.24s pulse
    });

    $("btn-reset").addEventListener("click", () => {
      if (model && data) {
        controller.resetRobot(mujoco, model, data, input.state.mode);
        renderer.snapCameraToRobot(data);
      }
    });

    $("btn-toggle-rays").addEventListener("click", () => {
      const chk = $("chk-show-rays");
      chk.checked = !chk.checked;
      const btn = $("btn-toggle-rays");
      btn.classList.toggle("is-on", chk.checked);
      btn.setAttribute("aria-pressed", String(chk.checked));
    });

    $("btn-toggle-cam").addEventListener("click", (e) => {
      e.currentTarget.blur();
      applyCameraMode(camModeIdx + 1);
    });
    applyCameraMode(0);

    const helpPop = $("help-popover");
    $("btn-help").addEventListener("click", () => {
      const open = helpPop.hidden;
      helpPop.hidden = !open;
      $("btn-help").setAttribute("aria-expanded", String(open));
    });
    $("btn-close-help").addEventListener("click", () => {
      helpPop.hidden = true;
      $("btn-help").setAttribute("aria-expanded", "false");
    });

    $("btn-toggle-deck").addEventListener("click", () => {
      const deck = $("control-deck");
      const collapsed = deck.classList.toggle("collapsed");
      const btn = $("btn-toggle-deck");
      btn.classList.toggle("rotated", collapsed);
      btn.setAttribute("aria-expanded", String(!collapsed));
    });

    // Bind Bottom Control Deck
    document.querySelectorAll(".mode-key").forEach((btn) => {
      btn.addEventListener("click", () => input.setMode(Number(btn.dataset.mode)));
    });

    $("btn-stair-override").addEventListener("click", () => {
      input.toggleStairOverride();
    });

    $("btn-boost").addEventListener("click", (e) => {
      e.currentTarget.blur();
      input.toggleBoost();
    });

    $("height-slider").addEventListener("input", (e) => {
      input.setHeight(parseFloat(e.target.value));
    });

    $("btn-stop").addEventListener("click", () => input.zeroVelocity());

    $("btn-recenter").addEventListener("click", () => {
      if (data) renderer.snapCameraToRobot(data);
    });

    // Virtual drive buttons (mouse + touch)
    document.querySelectorAll(".pad-key[data-drive]").forEach((btn) => {
      const dir = btn.dataset.drive;
      const on = (e) => {
        e.preventDefault();
        btn.classList.add("pressed");
        input.setVirtualDrive(dir, true);
      };
      const off = (e) => {
        e.preventDefault();
        btn.classList.remove("pressed");
        input.setVirtualDrive(dir, false);
      };
      btn.addEventListener("pointerdown", on);
      btn.addEventListener("pointerup", off);
      btn.addEventListener("pointerleave", off);
      btn.addEventListener("pointercancel", off);
    });

    await loadScene(currentSceneId);
    syncHudFromState(input.state);

    setLoading(100, "就绪");
    $("loading-overlay").classList.add("hidden");

    // Main 50 Hz RL + 200 Hz MuJoCo Physics + 60 FPS Render Loop
    let lastFrameMs = performance.now();
    let simAccum = 0.0;
    let stepping = false;
    let lastInferMs = 0.0;
    let fpsSmooth = 60.0;
    let uiCounter = 0;

    async function stepPolicyOnce() {
      const st = input.poll(controller.dt);
      const { obs577, gStair, phi, cmdVx } = controller.buildObservation(mujoco, model, data, st);

      const t0 = performance.now();
      const tensor = new ort.Tensor("float32", obs577, [1, 577]);
      const outputs = await session.run({ [inputName]: tensor });
      lastInferMs = performance.now() - t0;

      const rawActions = outputs[outputName].data;
      controller.applyAction(data, rawActions, st, gStair, phi, cmdVx);

      // Apply external push disturbance pulse if active
      const bodyBase = cfg.root_body_id * 6;
      if (pushStepsRemaining > 0 && data.xfrc_applied) {
        data.xfrc_applied[bodyBase + 0] = pushForceVec[0];
        data.xfrc_applied[bodyBase + 1] = pushForceVec[1];
        data.xfrc_applied[bodyBase + 2] = pushForceVec[2];
        pushStepsRemaining--;
      } else if (data.xfrc_applied) {
        data.xfrc_applied[bodyBase + 0] = 0;
        data.xfrc_applied[bodyBase + 1] = 0;
        data.xfrc_applied[bodyBase + 2] = 0;
      }

      // 4 x 0.005s = 0.02s physics substeps
      for (let sub = 0; sub < cfg.decimation; sub++) {
        mujoco.mj_step(model, data);
      }

      // Auto-recover if robot fell over badly (z < 0.42 m or NaN)
      if (!Number.isFinite(data.qpos[2]) || data.qpos[2] < 0.42) {
        controller.resetRobot(mujoco, model, data, st.mode);
        renderer.snapCameraToRobot(data);
      }
    }

    function updateTelemetry() {
      const st = input.state;
      const gpEl = $("gamepad-status");
      const gpText = $("gamepad-text");
      if (st.gamepadConnected) {
        gpEl.classList.add("connected");
        gpText.textContent = st.gamepadName.replace(/\s*\(.*?\)\s*/g, "").slice(0, 22) || "手柄已连接";
        gpEl.title = st.gamepadName;
      } else {
        gpEl.classList.remove("connected");
        gpText.textContent = "未连接手柄";
        gpEl.title = "插入 Xbox / PS / 通用手柄并按任意键激活";
      }

      const stairChip = $("btn-stair-override");
      const stairText = $("stair-chip-text");
      stairChip.classList.remove("state-active", "state-manual");
      if (st.stairOverride) {
        stairChip.classList.add("state-manual");
        stairText.textContent = "爬楼手动";
      } else if (controller.lastStairRegime > 0.35) {
        stairChip.classList.add("state-active");
        stairText.textContent = "爬楼已触发";
      } else {
        stairText.textContent = "爬楼自动";
      }

      // Live velocity command vector scope (-wz -> X right, +vx -> Y up)
      syncBoostChip(st);
      const normX = Math.max(-1, Math.min(1, -st.wz / 0.8));
      const normY = Math.max(-1, Math.min(1, -st.vx / 3.0));
      $("scope-dot").style.transform = `translate(${(normX * 18).toFixed(1)}px, ${(normY * 18).toFixed(1)}px)`;

      $("tel-cmd").textContent = `${st.vx.toFixed(2)} / ${st.wz.toFixed(2)}`;
      $("tel-vx").textContent = `${controller.lastVxActual.toFixed(2)} m/s`;
      $("tel-h").textContent = `${controller.lastRelHeight.toFixed(2)} m`;
      $("tel-leg5").textContent = `${controller.lastLeg5Deg.toFixed(1)}°`;
      $("tel-perf").textContent = `${lastInferMs.toFixed(1)} ms / ${fpsSmooth.toFixed(0)} FPS`;

      if (st.gamepadConnected) {
        $("height-slider").value = st.targetHeight.toFixed(3);
        $("height-readout").textContent = `${st.targetHeight.toFixed(3)} m`;
      }
    }

    async function animate(nowMs) {
      requestAnimationFrame(animate);
      const dtReal = Math.min((nowMs - lastFrameMs) / 1000, 0.06);
      lastFrameMs = nowMs;
      if (dtReal > 1e-4) fpsSmooth = 0.9 * fpsSmooth + 0.1 * (1.0 / dtReal);

      simAccum += dtReal;
      if (!stepping && simAccum >= controller.dt) {
        stepping = true;
        try {
          let steps = 0;
          while (simAccum >= controller.dt && steps < 2) {
            await stepPolicyOnce();
            simAccum -= controller.dt;
            steps++;
          }
          if (simAccum > controller.dt * 2) simAccum = 0;
        } finally {
          stepping = false;
        }
      }

      if (data) {
        renderer.syncFromData(data, controller.lastHitWorld, $("chk-show-rays").checked);
      }

      uiCounter++;
      if (uiCounter % 4 === 0) updateTelemetry();
    }

    requestAnimationFrame(animate);

    // Expose handle for debugging / automated verification
    window.__GENSONG_OMNI__ = {
      cfg,
      input,
      controller,
      loadScene,
      stepOnce: async () => {
        await stepPolicyOnce();
        if (data) renderer.syncFromData(data, controller.lastHitWorld, $("chk-show-rays").checked);
      },
      getTelemetry: () => ({
        stepCount: controller.stepCount,
        mode: input.state.mode,
        rootX: data ? data.qpos[0] : 0,
        rootY: data ? data.qpos[1] : 0,
        rootZ: data ? data.qpos[2] : 0,
        relHeight: controller.lastRelHeight,
        leg5Deg: controller.lastLeg5Deg,
        stairRegime: controller.lastStairRegime,
        vxActual: controller.lastVxActual,
        inferMs: lastInferMs,
      }),
    };
  } catch (err) {
    console.error("[Gensong Omni Web] Fatal init error:", err);
    $("loading-status").textContent = `初始化失败: ${err.message}`;
    $("loading-status").style.color = "#dc2626";
  }
}

main();
