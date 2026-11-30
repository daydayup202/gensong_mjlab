/**
 * Main entry point for Gensong Studio Browser MuJoCo WASM + ONNX Runtime Web simulator.
 * Supports two first-class RL policies in one seamless interface:
 *   1. "omni"  - Stage 3 v13 unified 4W/2W/1W all-terrain locomotion (577D -> 25D)
 *   2. "skate" - Unified multi-motion 2W figure skating & dance imitation (492D -> 23D, Sim2Real)
 */

import loadMujoco from "https://cdn.jsdelivr.net/npm/mujoco-js@0.0.7/dist/mujoco_wasm.js";
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.min.mjs";

import { InputManager } from "./gamepad.js?v=14";
import { MODE_1W_L, MODE_1W_R, MODE_2W, MODE_4W, OmniController } from "./omni_controller.js?v=14";
import { MujocoRenderer } from "./renderer.js?v=14";
import { SkateController } from "./skate_controller.js?v=14";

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

function getInitialAppMode() {
  const params = new URLSearchParams(window.location.search);
  const q = (params.get("mode") || "").toLowerCase();
  const h = (window.location.hash || "").replace(/^#/, "").toLowerCase();
  if (q === "skate" || h === "skate") return "skate";
  return "omni";
}

async function main() {
  try {
    setLoading(5, "加载机器人与策略配置 (web_config.json)...");
    const cfgResp = await fetch("./assets/web_config.json", { cache: "no-store" });
    if (!cfgResp.ok) throw new Error(`Failed to load web_config.json (${cfgResp.status})`);
    const cfg = await cfgResp.json();

    // Populate inline terrain segmented switcher (Omni mode)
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
    const omniSession = await ort.InferenceSession.create(policyBytes, {
      executionProviders: ["wasm"],
    });
    const omniInputName = omniSession.inputNames[0];
    const omniOutputName = omniSession.outputNames[0];

    setLoading(88, "初始化 Three.js 3D 仿真视口...");
    const renderer = new MujocoRenderer($("canvas-container"));
    const omniController = new OmniController(cfg);

    // Lazy-initialized 2W Skate Imitation state
    let skateCfg = null;
    let skateSession = null;
    let skateInputName = null;
    let skateOutputName = null;
    let skateController = null;
    const skateClipBtns = new Map();
    let skateScrubbing = false;

    let appMode = "omni"; // "omni" | "skate"
    let switchingMode = false;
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

    async function loadMujocoXml(sceneId) {
      const xmlResp = await fetch(`./assets/scenes/${sceneId}.xml`, { cache: "no-store" });
      if (!xmlResp.ok) throw new Error(`Failed to load scene ${sceneId}.xml`);
      const xmlText = await xmlResp.text();
      const vfsPath = `/working/${sceneId}.xml`;
      mujoco.FS.writeFile(vfsPath, xmlText);

      if (data) data.delete();
      if (model) model.delete();
      model = mujoco.MjModel.loadFromXML(vfsPath);
      data = new mujoco.MjData(model);
      renderer.buildFromModel(model);
    }

    async function loadOmniScene(sceneId) {
      currentSceneId = sceneId;
      setActiveSceneTab(sceneId);
      await loadMujocoXml(sceneId);
      omniController.resetRobot(mujoco, model, data, input.state.mode);
      renderer.snapCameraToRobot(data);
    }

    async function ensureSkateReady() {
      if (skateController && skateSession) return;
      const overlay = $("loading-overlay");
      const wasHidden = overlay.classList.contains("hidden");
      if (wasHidden) {
        setLoading(20, "加载 2W 花滑模仿统一策略 (ONNX 2.6 MB)...");
        overlay.classList.remove("hidden");
      } else {
        setLoading(90, "加载 2W 花滑模仿统一策略 (ONNX 2.6 MB)...");
      }
      try {
        const sResp = await fetch("./assets/skate_config.json", { cache: "no-store" });
        if (!sResp.ok) throw new Error(`HTTP ${sResp.status} loading skate_config.json`);
        skateCfg = await sResp.json();
        skateController = new SkateController(skateCfg);

        setLoading(60, "编译 2W 花滑模仿 ONNX 推理会话...");
        const sBytes = await fetchUint8Array(`./assets/${skateCfg.policy_file}`);
        skateSession = await ort.InferenceSession.create(sBytes, {
          executionProviders: ["wasm"],
        });
        skateInputName = skateSession.inputNames[0];
        skateOutputName = skateSession.outputNames[0];

        // Build clip buttons once
        const clipBank = $("skate-clip-bank");
        clipBank.innerHTML = "";
        skateClipBtns.clear();
        skateCfg.clips.forEach((clip, idx) => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "clip-key";
          btn.dataset.clipIdx = String(idx);
          btn.title = `${clip.subtitle} (${clip.duration_s}s)`;
          const tagHtml =
            clip.split === "unseen"
              ? `<span class="clip-tag-zs">零样本</span>`
              : `<span>${clip.eval_completion_pct.toFixed(0)}%</span>`;
          btn.innerHTML = `
            <span class="clip-name">${clip.short_label}</span>
            <span class="clip-meta">${tagHtml}<span>${clip.duration_s.toFixed(1)}s</span></span>
            <kbd>${idx + 1}</kbd>
          `;
          btn.addEventListener("click", () => {
            selectSkateClip(idx);
          });
          clipBank.appendChild(btn);
          skateClipBtns.set(idx, btn);
        });
        setLoading(95, "加载默认花滑动作轨迹...");
      } finally {
        if (wasHidden) {
          overlay.classList.add("hidden");
        }
      }
    }

    function syncSkateHud() {
      if (!skateController || !skateCfg) return;
      const clip = skateController.activeClip;
      for (const [idx, btn] of skateClipBtns.entries()) {
        btn.classList.toggle("active", idx === skateController.activeClipIdx);
      }
      $("skate-bar-title").textContent = `${clip.label} · 2W Sim2Real`;
      $("skate-clip-subtitle").textContent = clip.subtitle;

      const playBtn = $("btn-skate-play");
      const playing = !skateController.paused;
      playBtn.classList.toggle("state-active", playing);
      playBtn.classList.toggle("state-manual", !playing);
      playBtn.setAttribute("aria-pressed", String(playing));
      $("skate-play-text").textContent = playing ? "播放中" : "已暂停";

      const loopBtn = $("btn-skate-loop");
      loopBtn.classList.toggle("state-active", skateController.loop);
      loopBtn.setAttribute("aria-pressed", String(skateController.loop));

      const maxF = Math.max(1, skateController.numFrames - 1);
      const scrubber = $("skate-scrubber");
      scrubber.max = String(maxF);
      if (!skateScrubbing) {
        scrubber.value = String(Math.min(skateController.stepIdx, maxF));
      }
      const curSec = skateController.stepIdx / clip.fps;
      const totSec = maxF / clip.fps;
      $("skate-time-readout").textContent = `${curSec.toFixed(2)} / ${totSec.toFixed(2)} s`;
      $("skate-dur-label").textContent = `${totSec.toFixed(2)}s`;
    }

    async function selectSkateClip(clipIdx, startFrame = 0) {
      if (!skateController || !model || !data || appMode !== "skate") return;
      switchingMode = true;
      try {
        skateController.paused = false;
        await skateController.resetToClip(mujoco, model, data, clipIdx, startFrame);
        renderer.snapCameraToRobot(data);
        syncSkateHud();
      } finally {
        switchingMode = false;
      }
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

    async function setAppMode(nextMode, clipIdx = 0) {
      if (nextMode !== "omni" && nextMode !== "skate") return;
      switchingMode = true;
      pushStepsRemaining = 0;
      try {
        document.querySelectorAll("#app-mode-tabs .seg-btn").forEach((b) => {
          b.classList.toggle("active", b.dataset.appMode === nextMode);
        });

        const isSkate = nextMode === "skate";
        $("brand-version-tag").textContent = isSkate ? "2W Skate" : "Omni v13";
        $("scene-tabs").hidden = isSkate;
        $("skate-bar-badge").hidden = !isSkate;
        $("gp-divider").hidden = isSkate;
        $("gamepad-status").hidden = isSkate;
        $("btn-toggle-rays").hidden = isSkate;
        $("control-deck").hidden = isSkate;
        $("skate-deck").hidden = !isSkate;

        if (isSkate) {
          await ensureSkateReady();
          appMode = "skate";
          await loadMujocoXml(skateCfg.scene_id);
          skateController.paused = false;
          await skateController.resetToClip(mujoco, model, data, clipIdx, 0);
          // Position-follow avoids dizzying camera spin during 360° figure-skating turns
          applyCameraMode(1);
          renderer.snapCameraToRobot(data);
          syncSkateHud();
        } else {
          appMode = "omni";
          await loadOmniScene(currentSceneId);
          applyCameraMode(0);
          syncHudFromState(input.state);
        }
      } finally {
        switchingMode = false;
      }
    }

    const input = new InputManager(cfg, {
      onReset: () => {
        if (!model || !data) return;
        if (appMode === "skate" && skateController) {
          selectSkateClip(skateController.activeClipIdx, 0);
        } else {
          omniController.resetRobot(mujoco, model, data, input.state.mode);
          renderer.snapCameraToRobot(data);
        }
      },
      onRecenter: () => {
        if (data) renderer.snapCameraToRobot(data);
      },
      onCycleCamera: () => {
        applyCameraMode(camModeIdx + 1);
      },
      onStateChange: (st) => {
        if (appMode === "omni") syncHudFromState(st);
      },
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

    // Bind App Mode Tabs
    document.querySelectorAll("#app-mode-tabs .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextMode = btn.dataset.appMode;
        if (nextMode !== appMode && !switchingMode) {
          setAppMode(nextMode);
        }
      });
    });

    // Bind Terrain Tabs (Omni)
    for (const [id, btn] of sceneBtns.entries()) {
      btn.addEventListener("click", async () => {
        if (appMode === "omni" && id !== currentSceneId && !switchingMode) {
          await loadOmniScene(id);
        }
      });
    }

    // Bind Skate Transport Controls
    $("btn-skate-play").addEventListener("click", () => {
      if (!skateController) return;
      skateController.paused = !skateController.paused;
      syncSkateHud();
    });
    $("btn-skate-loop").addEventListener("click", () => {
      if (!skateController) return;
      skateController.loop = !skateController.loop;
      syncSkateHud();
    });
    const scrubber = $("skate-scrubber");
    scrubber.addEventListener("pointerdown", () => {
      skateScrubbing = true;
    });
    scrubber.addEventListener("input", (e) => {
      if (!skateController) return;
      const f = Number(e.target.value);
      const clip = skateController.activeClip;
      const maxF = Math.max(1, skateController.numFrames - 1);
      $("skate-time-readout").textContent = `${(f / clip.fps).toFixed(2)} / ${(maxF / clip.fps).toFixed(2)} s`;
    });
    scrubber.addEventListener("change", (e) => {
      skateScrubbing = false;
      if (!skateController || appMode !== "skate") return;
      selectSkateClip(skateController.activeClipIdx, Number(e.target.value));
    });

    // Skate keyboard shortcuts (P = pause/play, 1-5 = clip select)
    window.addEventListener("keydown", (e) => {
      if (appMode !== "skate" || !skateController || switchingMode) return;
      if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
      if (e.code === "KeyP") {
        e.preventDefault();
        skateController.paused = !skateController.paused;
        syncSkateHud();
      } else if (e.key >= "1" && e.key <= "5") {
        const idx = Number(e.key) - 1;
        if (idx < skateCfg.clips.length) {
          e.preventDefault();
          selectSkateClip(idx, 0);
        }
      }
    });

    // Bind Top-Right Utility Controls
    $("btn-push").addEventListener("click", () => {
      const angle = Math.random() * Math.PI * 2;
      const mag =
        appMode === "skate"
          ? 105
          : input.state.mode === MODE_1W_L || input.state.mode === MODE_1W_R
          ? 55
          : 160;
      pushForceVec = [Math.cos(angle) * mag, Math.sin(angle) * mag, 0];
      pushStepsRemaining = 12; // 0.24s pulse
    });

    $("btn-reset").addEventListener("click", () => {
      if (!model || !data) return;
      if (appMode === "skate" && skateController) {
        selectSkateClip(skateController.activeClipIdx, 0);
      } else {
        omniController.resetRobot(mujoco, model, data, input.state.mode);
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
      const activeDeck = appMode === "skate" ? $("skate-deck") : $("control-deck");
      const collapsed = activeDeck.classList.toggle("collapsed");
      const btn = $("btn-toggle-deck");
      btn.classList.toggle("rotated", collapsed);
      btn.setAttribute("aria-expanded", String(!collapsed));
    });

    // Bind Bottom Control Deck (Omni)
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

    // Boot into requested mode (?mode=skate or default omni)
    const initMode = getInitialAppMode();
    await setAppMode(initMode);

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
      if (switchingMode || !model || !data) return;

      if (appMode === "skate") {
        if (!skateController || !skateSession || skateController.paused) return;
        const obs492 = skateController.buildObservation(data);
        const t0 = performance.now();
        const tensor = new ort.Tensor("float32", obs492, [1, 492]);
        const outputs = await skateSession.run({ [skateInputName]: tensor });
        lastInferMs = performance.now() - t0;

        skateController.applyAction(data, outputs[skateOutputName].data);

        const bodyBase = skateCfg.root_body_id * 6;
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

        for (let sub = 0; sub < skateCfg.decimation; sub++) {
          mujoco.mj_step(model, data);
        }

        const restarted = await skateController.advanceAfterStep(mujoco, model, data);
        if (restarted) {
          renderer.snapCameraToRobot(data);
        }
        return;
      }

      // Omni mode
      const st = input.poll(omniController.dt);
      const { obs577, gStair, phi, cmdVx } = omniController.buildObservation(mujoco, model, data, st);

      const t0 = performance.now();
      const tensor = new ort.Tensor("float32", obs577, [1, 577]);
      const outputs = await omniSession.run({ [omniInputName]: tensor });
      lastInferMs = performance.now() - t0;

      const rawActions = outputs[omniOutputName].data;
      omniController.applyAction(data, rawActions, st, gStair, phi, cmdVx);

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

      for (let sub = 0; sub < cfg.decimation; sub++) {
        mujoco.mj_step(model, data);
      }

      if (!Number.isFinite(data.qpos[2]) || data.qpos[2] < 0.42) {
        omniController.resetRobot(mujoco, model, data, st.mode);
        renderer.snapCameraToRobot(data);
      }
    }

    function updateTelemetry() {
      if (appMode === "skate" && skateController) {
        syncSkateHud();
        $("skate-tel-ori").textContent = `${skateController.lastOriErrDeg.toFixed(1)}°`;
        $("skate-tel-spd").textContent = `${skateController.lastSpeed.toFixed(2)} m/s`;
        $("skate-tel-h").textContent = `${skateController.lastHeight.toFixed(2)} m`;
        $("skate-tel-perf").textContent = `${lastInferMs.toFixed(1)} ms / ${fpsSmooth.toFixed(0)} FPS`;
        return;
      }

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
      } else if (omniController.lastStairRegime > 0.35) {
        stairChip.classList.add("state-active");
        stairText.textContent = "爬楼已触发";
      } else {
        stairText.textContent = "爬楼自动";
      }

      syncBoostChip(st);
      const normX = Math.max(-1, Math.min(1, -st.wz / 0.8));
      const normY = Math.max(-1, Math.min(1, -st.vx / 3.0));
      $("scope-dot").style.transform = `translate(${(normX * 18).toFixed(1)}px, ${(normY * 18).toFixed(1)}px)`;

      $("tel-cmd").textContent = `${st.vx.toFixed(2)} / ${st.wz.toFixed(2)}`;
      $("tel-vx").textContent = `${omniController.lastVxActual.toFixed(2)} m/s`;
      $("tel-h").textContent = `${omniController.lastRelHeight.toFixed(2)} m`;
      $("tel-leg5").textContent = `${omniController.lastLeg5Deg.toFixed(1)}°`;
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

      const stepDt = appMode === "skate" && skateController ? skateController.dt : omniController.dt;
      simAccum += dtReal;
      if (!stepping && !switchingMode && simAccum >= stepDt) {
        stepping = true;
        try {
          let steps = 0;
          while (simAccum >= stepDt && steps < 2) {
            await stepPolicyOnce();
            simAccum -= stepDt;
            steps++;
          }
          if (simAccum > stepDt * 2) simAccum = 0;
        } finally {
          stepping = false;
        }
      }

      if (data && !switchingMode) {
        const showRays = appMode === "omni" && $("chk-show-rays").checked;
        renderer.syncFromData(data, showRays ? omniController.lastHitWorld : null, showRays);
      }

      uiCounter++;
      if (uiCounter % 4 === 0) updateTelemetry();
    }

    requestAnimationFrame(animate);

    // Expose handle for debugging / automated verification
    window.__GENSONG_OMNI__ = {
      cfg,
      input,
      controller: omniController,
      getAppMode: () => appMode,
      setAppMode,
      selectSkateClip,
      loadScene: loadOmniScene,
      stepOnce: async () => {
        await stepPolicyOnce();
        if (data) {
          const showRays = appMode === "omni" && $("chk-show-rays").checked;
          renderer.syncFromData(data, showRays ? omniController.lastHitWorld : null, showRays);
        }
      },
      getTelemetry: () => {
        if (appMode === "skate" && skateController) {
          return {
            appMode: "skate",
            clipId: skateController.activeClip?.id,
            stepIdx: skateController.stepIdx,
            numFrames: skateController.numFrames,
            stepCount: skateController.stepCount,
            completedCycles: skateController.completedCycles,
            rootX: data ? data.qpos[0] : 0,
            rootY: data ? data.qpos[1] : 0,
            rootZ: data ? data.qpos[2] : 0,
            oriErrDeg: skateController.lastOriErrDeg,
            speed: skateController.lastSpeed,
            inferMs: lastInferMs,
          };
        }
        return {
          appMode: "omni",
          stepCount: omniController.stepCount,
          mode: input.state.mode,
          rootX: data ? data.qpos[0] : 0,
          rootY: data ? data.qpos[1] : 0,
          rootZ: data ? data.qpos[2] : 0,
          relHeight: omniController.lastRelHeight,
          leg5Deg: omniController.lastLeg5Deg,
          stairRegime: omniController.lastStairRegime,
          vxActual: omniController.lastVxActual,
          inferMs: lastInferMs,
        };
      },
    };
  } catch (err) {
    console.error("[Gensong Studio Web] Fatal init error:", err);
    $("loading-status").textContent = `初始化失败: ${err.message}`;
    $("loading-status").style.color = "#dc2626";
  }
}

main();
