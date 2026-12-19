// Presenter3D Standalone Three.js r187 Transparent Overlay Viewer
// Consumes ONLY the public Presenter3D contract: avatar.glb + rig.json + performance.json / PoseFrame.
// Zero CDN requests, zero Office dependency, exact glTF bone rest * delta composition.

import * as THREE from 'three';
import { GLTFLoader } from './vendor/loaders/GLTFLoader.js';

const canvas = document.getElementById('viewport');
const hud = document.getElementById('hud');

const renderer = new THREE.WebGLRenderer({
  canvas,
  alpha: true,
  antialias: true,
  premultipliedAlpha: true,
  powerPreference: 'high-performance',
});
renderer.setClearColor(0x000000, 0);
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.NoToneMapping;

const scene = new THREE.Scene();
let camera = new THREE.OrthographicCamera(-0.4318, 0.4318, 0.4318, -0.4318, 0.1, 100);
camera.position.set(-0.1675, 0.408, 3.2364);
camera.quaternion.set(0, -0.026177, 0, 0.999657);

// Studio lights (rebuilt dynamically from rig.json when loaded)
const lightGroup = new THREE.Group();
scene.add(lightGroup);

let avatarRoot = null;
let rigSpec = null;
let activeCameraName = 'half';
const boneNodes = new Map();       // boneName -> THREE.Object3D
const boneRestQuats = new Map();   // boneName -> THREE.Quaternion
const morphBindings = new Map();   // channelName -> Array<{ mesh: THREE.Mesh, index: number }>

// Offline performance playback state
let loadedPerformance = null;
let playingOffline = false;
let offlineStartMs = 0;
let offlinePausedAtS = 0;

// Telemetry (FPS + live frame response latency)
let showHud = false;
let frameCount = 0;
let lastFpsCheck = performance.now();
let measuredFps = 0;
let lastPoseArrivalMs = 0;
let lastPoseRenderLatencyMs = 0;

const _tmpDelta = new THREE.Quaternion();
const _tmpRest = new THREE.Quaternion();

function setHud(text) {
  if (!showHud) {
    hud.classList.remove('visible');
    return;
  }
  hud.textContent = text;
  hud.classList.add('visible');
}

function resize() {
  const w = Math.max(1, window.innerWidth);
  const h = Math.max(1, window.innerHeight);
  renderer.setSize(w, h, false);
  applyCameraPreset(activeCameraName);
}
window.addEventListener('resize', resize);

function buildStudioLights(rig) {
  while (lightGroup.children.length > 0) {
    lightGroup.remove(lightGroup.children[0]);
  }
  const bgCol = rig?.render_defaults?.world_bg_color || [0.82, 0.87, 1.0];
  const amb = new THREE.HemisphereLight(
    new THREE.Color(bgCol[0], bgCol[1], bgCol[2]),
    new THREE.Color(0.35, 0.32, 0.34),
    1.15
  );
  lightGroup.add(amb);

  const lights = rig?.lights || {};
  const names = Object.keys(lights);
  if (names.length > 0) {
    for (const lname of names) {
      const l = lights[lname];
      const col = new THREE.Color(l.color_rgb[0], l.color_rgb[1], l.color_rgb[2]);
      // Convert Blender area light energy (~9..56 W) to calibrated Three.js directional/point studio fill
      const intensity = Math.min(2.6, Math.max(0.25, (l.energy || 20) / 26.0));
      const dl = new THREE.DirectionalLight(col, intensity);
      dl.position.set(l.position_gltf[0], l.position_gltf[1], l.position_gltf[2]);
      dl.target.position.set(0, 0.42, 0);
      lightGroup.add(dl);
      lightGroup.add(dl.target);
    }
  } else {
    const key = new THREE.DirectionalLight(0xfff1e8, 2.0);
    key.position.set(0.73, 1.15, 0.87);
    const fill = new THREE.DirectionalLight(0xdfeaff, 1.0);
    fill.position.set(-0.78, 0.72, 0.71);
    const rim = new THREE.DirectionalLight(0xffdcbe, 1.2);
    rim.position.set(-0.38, 0.95, -0.75);
    lightGroup.add(key, fill, rim);
  }
}

function applyCameraPreset(cameraName) {
  activeCameraName = cameraName || 'half';
  const preset = rigSpec?.cameras?.[activeCameraName] || {
    projection: 'ORTHO',
    ortho_scale: activeCameraName === 'close' ? 0.578 : 0.8636,
    position_gltf: activeCameraName === 'close' ? [-0.1675, 0.5399, 3.2391] : [-0.1675, 0.408, 3.2364],
    rotation_gltf_xyzw: [0, -0.026177, 0, 0.999657],
    fov_y_deg: 39.5978,
    near: 0.1,
    far: 100.0,
  };
  const aspect = Math.max(0.1, window.innerWidth / Math.max(1, window.innerHeight));
  if ((preset.projection || 'ORTHO').toUpperCase() === 'ORTHO') {
    const scale = preset.ortho_scale || 0.8636;
    const halfH = aspect >= 1.0 ? scale * 0.5 : (scale * 0.5) / aspect;
    const halfW = halfH * aspect;
    camera = new THREE.OrthographicCamera(-halfW, halfW, halfH, -halfH, preset.near || 0.1, preset.far || 100.0);
  } else {
    camera = new THREE.PerspectiveCamera(preset.fov_y_deg || 39.6, aspect, preset.near || 0.1, preset.far || 100.0);
  }
  const p = preset.position_gltf;
  const q = preset.rotation_gltf_xyzw;
  camera.position.set(p[0], p[1], p[2]);
  camera.quaternion.set(q[0], q[1], q[2], q[3]).normalize();
  camera.updateProjectionMatrix();
}

function bindAvatarFromRig(root, rig) {
  boneNodes.clear();
  boneRestQuats.clear();
  morphBindings.clear();

  const meshesByName = new Map();
  root.traverse((obj) => {
    if (rig.bones && Object.prototype.hasOwnProperty.call(rig.bones, obj.name)) {
      boneNodes.set(obj.name, obj);
      const r = rig.bones[obj.name].rest_rotation_gltf_xyzw || [0, 0, 0, 1];
      boneRestQuats.set(obj.name, new THREE.Quaternion(r[0], r[1], r[2], r[3]).normalize());
    }
    if (obj.isMesh && obj.morphTargetDictionary && obj.morphTargetInfluences) {
      meshesByName.set(obj.name, obj);
    }
  });

  // Bind every morph channel in rig.json (including all 10 eye meshes for lookLeft/Right/Up/Down!)
  for (const [chName, chSpec] of Object.entries(rig.morph_channels || {})) {
    const targets = [];
    for (const b of chSpec.targets || []) {
      const m = meshesByName.get(b.mesh);
      if (m && Object.prototype.hasOwnProperty.call(m.morphTargetDictionary, b.target)) {
        targets.push({ mesh: m, index: m.morphTargetDictionary[b.target] });
      }
    }
    morphBindings.set(chName, targets);
  }
}

export function applyPoseFrame(frame) {
  if (!frame || !rigSpec) return;
  lastPoseArrivalMs = performance.now();

  const morphs = frame.morphs || {};
  for (const [chName, targets] of morphBindings.entries()) {
    const v = Math.max(0, Math.min(1, Number(morphs[chName] ?? 0)));
    for (let i = 0; i < targets.length; i++) {
      targets[i].mesh.morphTargetInfluences[targets[i].index] = v;
    }
  }

  // Prefer precomputed bone_gltf_xyzw when present, else compose q_gltf = q_rest * q_delta
  const gltfBones = frame.bone_gltf_xyzw || {};
  const deltaBones = frame.bone_deltas_xyzw || {};
  for (const [bName, node] of boneNodes.entries()) {
    if (gltfBones[bName]) {
      const q = gltfBones[bName];
      node.quaternion.set(q[0], q[1], q[2], q[3]).normalize();
    } else if (deltaBones[bName]) {
      const d = deltaBones[bName];
      const rest = boneRestQuats.get(bName);
      _tmpRest.copy(rest);
      _tmpDelta.set(d[0], d[1], d[2], d[3]).normalize();
      node.quaternion.copy(_tmpRest).multiply(_tmpDelta).normalize();
    }
  }
}

function applyClosedIdle() {
  if (!rigSpec) return;
  const morphs = {};
  for (const ch of Object.keys(rigSpec.morph_channels || {})) {
    morphs[ch] = ch === 'mouthClose' ? 0.68 : 0.0;
  }
  const deltas = {};
  const fold = rigSpec.poses?.[rigSpec.default_pose || 'fold'] || {};
  for (const b of Object.keys(rigSpec.bones || {})) {
    deltas[b] = fold[b]?.delta_rotation_xyzw || [0, 0, 0, 1];
  }
  applyPoseFrame({ morphs, bone_deltas_xyzw: deltas });
}

function evalScalarTrack(track, sample) {
  const kfs = track?.keyframes;
  if (!kfs || kfs.length === 0) return 0;
  if (sample <= kfs[0][0]) return kfs[0][1];
  if (sample >= kfs[kfs.length - 1][0]) return kfs[kfs.length - 1][1];
  let lo = 0, hi = kfs.length - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (kfs[mid][0] <= sample) lo = mid; else hi = mid;
  }
  const [s0, v0] = kfs[lo];
  const [s1, v1] = kfs[hi];
  if (track.interpolation === 'step' || s1 <= s0) return v0;
  return v0 + ((sample - s0) / (s1 - s0)) * (v1 - v0);
}

const _q0 = new THREE.Quaternion();
const _q1 = new THREE.Quaternion();
function evalQuatTrack(track, sample) {
  const kfs = track?.keyframes;
  if (!kfs || kfs.length === 0) return [0, 0, 0, 1];
  if (sample <= kfs[0][0]) return kfs[0][1];
  if (sample >= kfs[kfs.length - 1][0]) return kfs[kfs.length - 1][1];
  let lo = 0, hi = kfs.length - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (kfs[mid][0] <= sample) lo = mid; else hi = mid;
  }
  const [s0, a] = kfs[lo];
  const [s1, b] = kfs[hi];
  if (track.interpolation === 'step' || s1 <= s0) return a;
  _q0.set(a[0], a[1], a[2], a[3]).normalize();
  _q1.set(b[0], b[1], b[2], b[3]).normalize();
  _q0.slerp(_q1, (sample - s0) / (s1 - s0));
  return [_q0.x, _q0.y, _q0.z, _q0.w];
}

function evaluatePerformanceAtTime(perf, seconds) {
  const sr = perf.clock.sample_rate;
  const total = perf.clock.total_samples;
  const sample = Math.max(0, Math.min(total, seconds * sr));
  const morphs = {};
  for (const [k, tr] of Object.entries(perf.tracks.morphs || {})) {
    morphs[k] = evalScalarTrack(tr, sample);
  }
  const deltas = {};
  for (const [k, tr] of Object.entries(perf.tracks.bones || {})) {
    deltas[k] = evalQuatTrack(tr, sample);
  }
  return { sample: Math.round(sample), sample_rate: sr, morphs, bone_deltas_xyzw: deltas };
}

async function loadAvatarPack(rigUrl, glbUrl) {
  const resp = await fetch(rigUrl);
  if (!resp.ok) throw new Error(`Failed loading rig.json (${resp.status})`);
  rigSpec = await resp.json();

  if (avatarRoot) {
    scene.remove(avatarRoot);
    avatarRoot = null;
  }
  const loader = new GLTFLoader();
  const gltf = await loader.loadAsync(glbUrl);
  avatarRoot = gltf.scene;
  scene.add(avatarRoot);

  buildStudioLights(rigSpec);
  bindAvatarFromRig(avatarRoot, rigSpec);
  applyCameraPreset(activeCameraName);
  applyClosedIdle();
  postToHost({ event: 'avatar_loaded', avatar_id: rigSpec.avatar_id, avatar_version: rigSpec.avatar_version, bones: boneNodes.size, morphs: morphBindings.size });
}

function postToHost(payload) {
  if (window.chrome?.webview?.postMessage) {
    window.chrome.webview.postMessage(payload);
  }
}

function handleHostMessage(msg) {
  if (!msg || typeof msg !== 'object') return;
  switch (msg.type) {
    case 'load_avatar':
      loadAvatarPack(msg.rigUrl, msg.glbUrl).catch((err) => {
        postToHost({ event: 'error', message: String(err) });
      });
      break;
    case 'pose':
      playingOffline = false;
      applyPoseFrame(msg.frame);
      break;
    case 'close_mouth':
      playingOffline = false;
      applyClosedIdle();
      break;
    case 'set_camera':
      applyCameraPreset(msg.camera || 'half');
      break;
    case 'set_hud':
      showHud = Boolean(msg.visible);
      if (!showHud) hud.classList.remove('visible');
      break;
    case 'load_performance':
      loadedPerformance = msg.performance;
      offlinePausedAtS = 0;
      playingOffline = false;
      if (loadedPerformance) {
        applyPoseFrame(evaluatePerformanceAtTime(loadedPerformance, 0));
      }
      break;
    case 'play_performance':
      if (loadedPerformance) {
        offlineStartMs = performance.now() - offlinePausedAtS * 1000;
        playingOffline = true;
      }
      break;
    case 'pause_performance':
      if (playingOffline) {
        offlinePausedAtS = (performance.now() - offlineStartMs) / 1000;
        playingOffline = false;
      }
      break;
    case 'stop_performance':
      playingOffline = false;
      offlinePausedAtS = 0;
      if (loadedPerformance) {
        applyPoseFrame(evaluatePerformanceAtTime(loadedPerformance, 0));
      } else {
        applyClosedIdle();
      }
      break;
  }
}

if (window.chrome?.webview) {
  window.chrome.webview.addEventListener('message', (e) => handleHostMessage(e.data));
}
window.__presenterOverlay = { handleHostMessage, applyPoseFrame, loadAvatarPack };

function animate() {
  requestAnimationFrame(animate);
  const now = performance.now();

  if (playingOffline && loadedPerformance) {
    const elapsedS = (now - offlineStartMs) / 1000;
    const durS = loadedPerformance.clock.total_samples / loadedPerformance.clock.sample_rate;
    if (elapsedS >= durS) {
      applyPoseFrame(evaluatePerformanceAtTime(loadedPerformance, durS));
      playingOffline = false;
      offlinePausedAtS = 0;
      postToHost({ event: 'playback_finished' });
    } else {
      applyPoseFrame(evaluatePerformanceAtTime(loadedPerformance, elapsedS));
    }
  }

  renderer.render(scene, camera);

  if (lastPoseArrivalMs > 0) {
    lastPoseRenderLatencyMs = now - lastPoseArrivalMs;
    lastPoseArrivalMs = 0;
  }

  frameCount++;
  if (now - lastFpsCheck >= 1000) {
    measuredFps = Math.round((frameCount * 1000) / (now - lastFpsCheck));
    frameCount = 0;
    lastFpsCheck = now;
    setHud(`FPS: ${measuredFps} | Cam: ${activeCameraName} | Pose->Render: ${lastPoseRenderLatencyMs.toFixed(1)} ms`);
    postToHost({ event: 'telemetry', fps: measuredFps, render_latency_ms: Number(lastPoseRenderLatencyMs.toFixed(2)) });
  }
}

resize();
postToHost({ event: 'viewer_ready' });
animate();
