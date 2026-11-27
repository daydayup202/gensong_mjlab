/**
 * Three.js Z-up PBR renderer driven directly by MuJoCo WASM MjModel & MjData buffers.
 * Daylight architectural robotics studio aesthetic with crisp edge shading and 3/4 hero chase framing.
 * Zero coordinate swizzling: camera.up = (0, 0, 1) matches MuJoCo native world frame.
 */

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

// MuJoCo mjtGeom enum constants
const MJ_GEOM_PLANE = 0;
const MJ_GEOM_SPHERE = 2;
const MJ_GEOM_CAPSULE = 3;
const MJ_GEOM_CYLINDER = 5;
const MJ_GEOM_BOX = 6;
const MJ_GEOM_MESH = 7;

function makeStudioFloorTexture() {
  const canvas = document.createElement("canvas");
  canvas.width = 512;
  canvas.height = 512;
  const ctx = canvas.getContext("2d");

  // Crisp architectural studio concrete tiles (1 m x 1 m repeat)
  ctx.fillStyle = "#dfe4ec";
  ctx.fillRect(0, 0, 512, 512);
  ctx.fillStyle = "#d8dee7";
  ctx.fillRect(0, 0, 256, 256);
  ctx.fillRect(256, 256, 256, 256);

  // Subtle subdivision lines
  ctx.strokeStyle = "rgba(20, 25, 35, 0.07)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(256, 0);
  ctx.lineTo(256, 512);
  ctx.moveTo(0, 256);
  ctx.lineTo(512, 256);
  ctx.stroke();

  // Primary meter-grid hairline
  ctx.strokeStyle = "rgba(20, 25, 35, 0.14)";
  ctx.lineWidth = 3;
  ctx.strokeRect(1.5, 1.5, 509, 509);

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(60, 60);
  tex.anisotropy = 8;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export class MujocoRenderer {
  constructor(container) {
    this.container = container;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0xe8ecf1);
    this.scene.fog = new THREE.Fog(0xe8ecf1, 22, 68);

    this.camera = new THREE.PerspectiveCamera(
      44,
      container.clientWidth / Math.max(container.clientHeight, 1),
      0.05,
      120
    );
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(-2.35, -3.45, 2.3);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(container.clientWidth, container.clientHeight);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.04;
    container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.target.set(0.85, 0.1, 0.95);
    this.controls.maxPolarAngle = Math.PI * 0.485;
    this.controls.minDistance = 1.1;
    this.controls.maxDistance = 18.0;

    this._setupLights();
    this.geomGroup = new THREE.Group();
    this.scene.add(this.geomGroup);
    this.geomMeshes = [];

    // 91-ray elevation scan point cloud (signal orange for high contrast on daylight floor)
    const rayGeo = new THREE.BufferGeometry();
    this._rayPositions = new Float32Array(91 * 3);
    rayGeo.setAttribute("position", new THREE.BufferAttribute(this._rayPositions, 3));
    const rayMat = new THREE.PointsMaterial({
      color: 0xdf4f1a,
      size: 0.052,
      sizeAttenuation: true,
    });
    this.rayPoints = new THREE.Points(rayGeo, rayMat);
    this.rayPoints.frustumCulled = false;
    this.scene.add(this.rayPoints);

    this.followCamera = true;
    // Camera follow modes: "chase" (position + heading yaw), "position" (XYZ only), "free" (manual orbit)
    this.cameraMode = "chase";
    this._followAnchor = new THREE.Vector3(0, 0, 1.0);
    this._followYaw = 0.0;
    this._followInitialized = false;
    this._tmpMat4 = new THREE.Matrix4();
    this._floorTex = makeStudioFloorTexture();

    window.addEventListener("resize", () => this.resize());
  }

  _setupLights() {
    // Bright neutral studio skylight + soft concrete ground bounce
    const hemi = new THREE.HemisphereLight(0xffffff, 0xbec7d6, 1.08);
    hemi.position.set(0, 0, 24);
    this.scene.add(hemi);

    // Primary soft-shadow key light
    const dir = new THREE.DirectionalLight(0xfffdf8, 1.72);
    dir.position.set(7, -9, 16);
    dir.castShadow = true;
    dir.shadow.mapSize.width = 2048;
    dir.shadow.mapSize.height = 2048;
    dir.shadow.camera.near = 1;
    dir.shadow.camera.far = 48;
    const d = 15;
    dir.shadow.camera.left = -d;
    dir.shadow.camera.right = d;
    dir.shadow.camera.top = d;
    dir.shadow.camera.bottom = -d;
    dir.shadow.bias = -0.0004;
    dir.shadow.normalBias = 0.02;
    this.scene.add(dir);
    this.sunLight = dir;

    // Cool architectural rim light to separate metallic robot contours
    const rim = new THREE.DirectionalLight(0xcbdfff, 0.55);
    rim.position.set(-10, 9, 9);
    this.scene.add(rim);
  }

  resize() {
    const w = this.container.clientWidth;
    const h = Math.max(this.container.clientHeight, 1);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  /** Build Three.js meshes directly from MuJoCo MjModel geometry & compiled STL buffers. */
  buildFromModel(model) {
    while (this.geomGroup.children.length > 0) {
      const child = this.geomGroup.children[0];
      this.geomGroup.remove(child);
      child.traverse?.((obj) => {
        obj.geometry?.dispose?.();
        obj.material?.dispose?.();
      });
    }
    this.geomMeshes = [];

    const meshGeoCache = new Map();
    const edgeMat = new THREE.LineBasicMaterial({
      color: 0x141923,
      transparent: true,
      opacity: 0.22,
    });
    const ngeom = model.ngeom;

    for (let g = 0; g < ngeom; g++) {
      const group = model.geom_group[g];
      // Show terrain (group 0) and visual robot meshes / markers (group 2); hide collision geoms (1, 3)
      if (group !== 0 && group !== 2) continue;

      const type = model.geom_type[g];
      const sx = model.geom_size[3 * g];
      const sy = model.geom_size[3 * g + 1];
      const sz = model.geom_size[3 * g + 2];

      let geometry = null;
      let isPlane = false;

      if (type === MJ_GEOM_PLANE) {
        isPlane = true;
        geometry = new THREE.PlaneGeometry(120, 120);
      } else if (type === MJ_GEOM_BOX) {
        geometry = new THREE.BoxGeometry(sx * 2, sy * 2, sz * 2);
      } else if (type === MJ_GEOM_SPHERE) {
        geometry = new THREE.SphereGeometry(sx, 20, 16);
      } else if (type === MJ_GEOM_CYLINDER) {
        geometry = new THREE.CylinderGeometry(sx, sx, sy * 2, 24);
        geometry.rotateX(Math.PI / 2);
      } else if (type === MJ_GEOM_CAPSULE) {
        geometry = new THREE.CapsuleGeometry(sx, sy * 2, 10, 18);
        geometry.rotateX(Math.PI / 2);
      } else if (type === MJ_GEOM_MESH) {
        const meshId = model.geom_dataid[g];
        if (meshGeoCache.has(meshId)) {
          geometry = meshGeoCache.get(meshId);
        } else {
          const vAdr = model.mesh_vertadr[meshId];
          const vNum = model.mesh_vertnum[meshId];
          const fAdr = model.mesh_faceadr[meshId];
          const fNum = model.mesh_facenum[meshId];

          const verts = new Float32Array(vNum * 3);
          for (let i = 0; i < vNum * 3; i++) verts[i] = model.mesh_vert[vAdr * 3 + i];

          const indices = new Uint32Array(fNum * 3);
          for (let i = 0; i < fNum * 3; i++) indices[i] = model.mesh_face[fAdr * 3 + i];

          const geo = new THREE.BufferGeometry();
          geo.setAttribute("position", new THREE.BufferAttribute(verts, 3));
          geo.setIndex(new THREE.BufferAttribute(indices, 1));
          geo.computeVertexNormals();
          meshGeoCache.set(meshId, geo);
          geometry = geo;
        }
      }

      if (!geometry) continue;

      const r = model.geom_rgba[4 * g];
      const gr = model.geom_rgba[4 * g + 1];
      const b = model.geom_rgba[4 * g + 2];
      const a = model.geom_rgba[4 * g + 3];

      let material;
      if (isPlane) {
        material = new THREE.MeshStandardMaterial({
          map: this._floorTex,
          roughness: 0.90,
          metalness: 0.02,
        });
      } else if (type === MJ_GEOM_MESH) {
        // Satin anodized aluminum/titanium + deep matte graphite joints & wheels
        const isDark = r + gr + b < 0.85;
        material = new THREE.MeshStandardMaterial({
          color: new THREE.Color(isDark ? 0.14 : 0.78, isDark ? 0.16 : 0.81, isDark ? 0.21 : 0.85),
          roughness: isDark ? 0.58 : 0.30,
          metalness: isDark ? 0.20 : 0.52,
        });
      } else {
        // Harmonize terrain blocks into crisp matte architectural studio finishes
        const col = new THREE.Color(r, gr, b);
        if (group === 0) {
          col.lerp(new THREE.Color(0xdbe1ea), 0.18);
        }
        material = new THREE.MeshStandardMaterial({
          color: col,
          roughness: 0.78,
          metalness: 0.04,
          transparent: a < 0.99,
          opacity: a,
        });
      }

      const mesh = new THREE.Mesh(geometry, material);
      mesh.castShadow = !isPlane;
      mesh.receiveShadow = true;

      // Subtle architectural edge hairlines on terrain steps & ramps for clear step definition
      if (group === 0 && type === MJ_GEOM_BOX) {
        const edges = new THREE.LineSegments(new THREE.EdgesGeometry(geometry), edgeMat);
        mesh.add(edges);
      }

      this.geomGroup.add(mesh);
      this.geomMeshes.push({ geomId: g, mesh });
    }
  }

  /** Sync all Three.js geom transforms from MuJoCo MjData and update follow camera. */
  syncFromData(data, hitWorld = null, showRays = true) {
    const xpos = data.geom_xpos;
    const xmat = data.geom_xmat;

    for (let i = 0; i < this.geomMeshes.length; i++) {
      const { geomId, mesh } = this.geomMeshes[i];
      const p3 = 3 * geomId;
      const m9 = 9 * geomId;
      mesh.position.set(xpos[p3], xpos[p3 + 1], xpos[p3 + 2]);
      this._tmpMat4.set(
        xmat[m9],     xmat[m9 + 1], xmat[m9 + 2], 0,
        xmat[m9 + 3], xmat[m9 + 4], xmat[m9 + 5], 0,
        xmat[m9 + 6], xmat[m9 + 7], xmat[m9 + 8], 0,
        0,            0,            0,            1
      );
      mesh.quaternion.setFromRotationMatrix(this._tmpMat4);
    }

    // Update 91-ray height scan dots
    this.rayPoints.visible = showRays && hitWorld !== null;
    if (this.rayPoints.visible) {
      const attr = this.rayPoints.geometry.getAttribute("position");
      for (let i = 0; i < 91 * 3; i += 3) {
        this._rayPositions[i] = hitWorld[i];
        this._rayPositions[i + 1] = hitWorld[i + 1];
        this._rayPositions[i + 2] = hitWorld[i + 2] + 0.018;
      }
      attr.needsUpdate = true;
    }

    // True 100%-displacement smooth camera follow + optional heading-yaw chase rotation
    const rx = data.qpos[0], ry = data.qpos[1], rz = Math.max(data.qpos[2], 0.4);
    const qw = data.qpos[3], qx = data.qpos[4], qy = data.qpos[5], qz = data.qpos[6];
    const yaw = Math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz));
    const desiredZ = rz - 0.30;

    if (!this._followInitialized) {
      this._followAnchor.set(rx, ry, desiredZ);
      this._followYaw = yaw;
      this._followInitialized = true;
    }

    if (this.cameraMode !== "free") {
      // Smoothly move anchor toward robot and apply the exact delta to both camera & orbit target
      // so 100% of robot motion is tracked (zero drift-off-screen) while preserving user mouse orbit!
      const prevX = this._followAnchor.x;
      const prevY = this._followAnchor.y;
      const prevZ = this._followAnchor.z;
      const alphaPos = 0.18;
      const alphaZ = 0.12;
      this._followAnchor.x += (rx - prevX) * alphaPos;
      this._followAnchor.y += (ry - prevY) * alphaPos;
      this._followAnchor.z += (desiredZ - prevZ) * alphaZ;

      const stepX = this._followAnchor.x - prevX;
      const stepY = this._followAnchor.y - prevY;
      const stepZ = this._followAnchor.z - prevZ;
      this.camera.position.x += stepX;
      this.camera.position.y += stepY;
      this.camera.position.z += stepZ;
      this.controls.target.x += stepX;
      this.controls.target.y += stepY;
      this.controls.target.z += stepZ;

      if (this.cameraMode === "chase") {
        // Rotate camera & look-ahead smoothly around the robot's vertical axis as the robot turns
        let dYaw = yaw - this._followYaw;
        while (dYaw > Math.PI) dYaw -= Math.PI * 2;
        while (dYaw < -Math.PI) dYaw += Math.PI * 2;
        const stepYaw = dYaw * 0.10;
        this._followYaw += stepYaw;
        if (Math.abs(stepYaw) > 1e-6) {
          const c = Math.cos(stepYaw);
          const s = Math.sin(stepYaw);
          const ax = this._followAnchor.x;
          const ay = this._followAnchor.y;

          const cx = this.camera.position.x - ax;
          const cy = this.camera.position.y - ay;
          this.camera.position.x = ax + c * cx - s * cy;
          this.camera.position.y = ay + s * cx + c * cy;

          const tx = this.controls.target.x - ax;
          const ty = this.controls.target.y - ay;
          this.controls.target.x = ax + c * tx - s * ty;
          this.controls.target.y = ay + s * tx + c * ty;
        }
      } else {
        this._followYaw = yaw;
      }
    } else {
      this._followAnchor.set(rx, ry, desiredZ);
      this._followYaw = yaw;
    }

    this.sunLight.position.set(rx + 7, ry - 9, rz + 15);
    this.sunLight.target.position.set(rx, ry, rz);
    this.sunLight.target.updateMatrixWorld();

    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  setCameraMode(mode) {
    this.cameraMode = mode;
    this.followCamera = mode !== "free";
  }

  /**
   * Align chase camera behind the robot's current heading yaw (3rd-person slight 3/4 view)
   * revealing upcoming stairs, slopes, and 91-ray elevation scan grid directly ahead.
   */
  snapCameraToRobot(data) {
    const rx = data.qpos[0], ry = data.qpos[1], rz = Math.max(data.qpos[2], 0.4);
    const qw = data.qpos[3], qx = data.qpos[4], qy = data.qpos[5], qz = data.qpos[6];
    const yaw = Math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz));
    const c = Math.cos(yaw);
    const s = Math.sin(yaw);

    this._followAnchor.set(rx, ry, rz - 0.30);
    this._followYaw = yaw;
    this._followInitialized = true;

    // Slight 3/4 rear chase framing in robot heading frame: behind -3.2m, right -1.55m, up +0.85m
    const camLocalX = -3.20;
    const camLocalY = -1.55;
    const tgtLocalX = 0.85;
    const tgtLocalY = 0.0;

    this.controls.target.set(
      rx + c * tgtLocalX - s * tgtLocalY,
      ry + s * tgtLocalX + c * tgtLocalY,
      rz - 0.30
    );
    this.camera.position.set(
      rx + c * camLocalX - s * camLocalY,
      ry + s * camLocalX + c * camLocalY,
      rz + 0.85
    );
    this.controls.update();
  }
}
