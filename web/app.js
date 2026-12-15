import {
  FilesetResolver,
  HandLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/vision_bundle.mjs";
import { OneEuroFilter } from "./oneEuroFilter.js";

// --- Constants & Calibration ---
const FINGERTIPS = [
  { name: "thumb", idx: 4, color: [135, 215, 235] },   // Soft Aqua
  { name: "index", idx: 8, color: [145, 230, 185] },   // Sage Mint
  { name: "middle", idx: 12, color: [190, 175, 245] }, // Lavender
  { name: "ring", idx: 16, color: [248, 195, 165] },   // Warm Peach
  { name: "pinky", idx: 20, color: [245, 225, 145] },  // Soft Gold
];

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

const WRIST_IDX = 0;
const INDEX_PIP_IDX = 6;
const INDEX_TIP_IDX = 8;
const PALM_CENTER_IDX = 9;
const OPEN_RATIO_MIN = 1.05;
const OPEN_RATIO_MAX = 1.85;
const EMA_ALPHA_POS = 0.35;
const EMA_ALPHA_OPEN = 0.22;
const ONE_EURO_MIN_CUTOFF = 1.0;
const ONE_EURO_BETA = 0.05;

const DRAW_COLORS = [
  { name: "Aqua", rgb: "135, 215, 235" },
  { name: "Mint", rgb: "145, 230, 185" },
  { name: "Lavender", rgb: "190, 175, 245" },
  { name: "Peach", rgb: "248, 195, 165" },
  { name: "Gold", rgb: "245, 225, 145" },
  { name: "Putih", rgb: "240, 246, 255" },
];

const MODE_LABELS = {
  fluid: "Mode: Fluid Partikel",
  nature: "Mode: Taman Cahaya",
  draw: "Mode: Menggambar (Telunjuk)",
};

// Pentatonic frequencies (C4, D4, E4, G4, A4, C5, D5, E5) — always harmonious
const PENTATONIC_HZ = [261.63, 293.66, 329.63, 392.0, 440.0, 523.25, 587.33, 659.25];

// --- DOM Elements ---
const video = document.getElementById("webcam");
const canvas = document.getElementById("sensoryCanvas");
const ctx = canvas.getContext("2d");
const debugCanvas = document.getElementById("debugCanvas");
const debugCtx = debugCanvas.getContext("2d");

// Offscreen canvas for reliable MediaPipe frame input
const procCanvas = document.createElement("canvas");
procCanvas.width = 640;
procCanvas.height = 360;
const procCtx = procCanvas.getContext("2d", { willReadFrequently: true });

// Persistent offscreen canvas for Drawing Mode strokes
const drawCanvas = document.createElement("canvas");
const drawCtx = drawCanvas.getContext("2d");

const btnStart = document.getElementById("btnStart");
const btnMode = document.getElementById("btnMode");
const btnAudio = document.getElementById("btnAudio");
const btnDebug = document.getElementById("btnDebug");
const btnClear = document.getElementById("btnClear");
const drawToolbar = document.getElementById("drawToolbar");
const colorSwatches = document.getElementById("colorSwatches");

const statusDot = document.getElementById("statusDot");
const statusText = document.getElementById("statusText");
const fpsVal = document.getElementById("fpsVal");
const stateVal = document.getElementById("stateVal");
const opennessBar = document.getElementById("opennessBar");
const opennessVal = document.getElementById("opennessVal");
const smoothingVal = document.getElementById("smoothingVal");

// --- App State ---
let handLandmarker = null;
let isRunning = false;
let visualMode = "fluid"; // "fluid" | "nature" | "draw"
let audioEnabled = true;
let debugVisible = false;
let useOneEuro = false;
let activeDrawColor = DRAW_COLORS[0].rgb;
let prevDrawPoint = null;

let smoothedOpenness = 0.5;
let globalBrightness = 1.0;
const fingerState = FINGERTIPS.map((f) => ({
  ...f,
  x: 0.5,
  y: 0.5,
  z: 0,
  prevX: 0.5,
  prevY: 0.5,
  euroX: new OneEuroFilter(ONE_EURO_MIN_CUTOFF, ONE_EURO_BETA),
  euroY: new OneEuroFilter(ONE_EURO_MIN_CUTOFF, ONE_EURO_BETA),
  euroZ: new OneEuroFilter(ONE_EURO_MIN_CUTOFF, ONE_EURO_BETA),
}));

const particles = [];
const MAX_PARTICLES = 650;

// --- Soothing Web Audio Engine ---
class SensoryAudio {
  constructor() {
    this.ctx = null;
    this.masterGain = null;
    this.lastNoteTime = 0;
  }

  init() {
    if (this.ctx) return;
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    this.ctx = new AudioCtx();
    this.masterGain = this.ctx.createGain();
    this.masterGain.gain.value = 0.25;
    this.masterGain.connect(this.ctx.destination);
  }

  resume() {
    if (this.ctx && this.ctx.state === "suspended") {
      this.ctx.resume();
    }
  }

  playChime(openness, fingerIndex, yNorm) {
    if (!audioEnabled || !this.ctx || openness < 0.62) return;
    const now = this.ctx.currentTime;
    if (now - this.lastNoteTime < 0.24) return; // Gentle spacing
    this.lastNoteTime = now;

    const noteIdx = Math.min(
      PENTATONIC_HZ.length - 1,
      Math.max(0, Math.floor((1 - yNorm) * (PENTATONIC_HZ.length - 1)) + (fingerIndex % 2))
    );
    const freq = PENTATONIC_HZ[noteIdx];

    const osc = this.ctx.createOscillator();
    const filter = this.ctx.createBiquadFilter();
    const gain = this.ctx.createGain();

    osc.type = "sine";
    osc.frequency.setValueAtTime(freq, now);

    filter.type = "lowpass";
    filter.frequency.setValueAtTime(1200, now);

    const peak = 0.08 * ((openness - 0.55) / 0.45);
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(Math.max(0.01, peak), now + 0.08);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 1.8);

    osc.connect(filter);
    filter.connect(gain);
    gain.connect(this.masterGain);

    osc.start(now);
    osc.stop(now + 1.85);
  }
}

const sensoryAudio = new SensoryAudio();

// --- Resize Handling ---
function resizeCanvas() {
  canvas.width = window.innerWidth;
  canvas.height = window.innerHeight;
  drawCanvas.width = window.innerWidth;
  drawCanvas.height = window.innerHeight;
  debugCanvas.width = 320;
  debugCanvas.height = 180;
}
window.addEventListener("resize", resizeCanvas);
resizeCanvas();

function initColorSwatches() {
  colorSwatches.innerHTML = "";
  DRAW_COLORS.forEach((c, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = idx === 0 ? "swatch active" : "swatch";
    btn.title = c.name;
    btn.style.background = `rgb(${c.rgb})`;
    btn.addEventListener("click", () => {
      activeDrawColor = c.rgb;
      colorSwatches.querySelectorAll(".swatch").forEach((el) => el.classList.remove("active"));
      btn.classList.add("active");
    });
    colorSwatches.appendChild(btn);
  });
}
initColorSwatches();

// --- Math & Hand Helpers ---
function ema(prev, curr, alpha) {
  return alpha * curr + (1 - alpha) * prev;
}

function resetEuroFilters() {
  fingerState.forEach((f) => {
    f.euroX.reset();
    f.euroY.reset();
    f.euroZ.reset();
  });
}

function resetAllPositionFilters() {
  fingerState.forEach((f) => {
    f.x = 0.5;
    f.y = 0.5;
    f.z = 0;
    f.prevX = 0.5;
    f.prevY = 0.5;
    f.euroX.reset();
    f.euroY.reset();
    f.euroZ.reset();
  });
}

function updateFingerPosition(f, lm, tSec) {
  // Mirror X so movement matches user naturally
  const targetX = 1.0 - lm.x;
  const targetY = lm.y;

  f.prevX = f.x;
  f.prevY = f.y;
  if (useOneEuro) {
    f.x = f.euroX.filter(targetX, tSec);
    f.y = f.euroY.filter(targetY, tSec);
    f.z = f.euroZ.filter(lm.z, tSec);
  } else {
    f.x = ema(f.x, targetX, EMA_ALPHA_POS);
    f.y = ema(f.y, targetY, EMA_ALPHA_POS);
    f.z = ema(f.z, lm.z, EMA_ALPHA_POS);
  }
}

function dist3(a, b) {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  const dz = (a.z || 0) - (b.z || 0);
  return Math.hypot(dx, dy, dz);
}

function computeHandOpenness(lms) {
  const palmSize = dist3(lms[PALM_CENTER_IDX], lms[WRIST_IDX]);
  if (palmSize < 1e-5) return 0.5;

  let sum = 0;
  for (const f of FINGERTIPS) {
    sum += dist3(lms[f.idx], lms[WRIST_IDX]);
  }
  const avgRatio = (sum / FINGERTIPS.length) / palmSize;
  const norm = (avgRatio - OPEN_RATIO_MIN) / (OPEN_RATIO_MAX - OPEN_RATIO_MIN);
  return Math.max(0, Math.min(1, norm));
}

function classifyState(openness) {
  if (openness >= 0.65) return { code: 2, label: "OPEN PALM (Melebar + Audio)" };
  if (openness <= 0.30) return { code: -1, label: "FIST (Meredup)" };
  return { code: 1, label: "NEUTRAL (Melukis)" };
}

function isIndexExtended(lms) {
  const tipDist = dist3(lms[INDEX_TIP_IDX], lms[WRIST_IDX]);
  const pipDist = dist3(lms[INDEX_PIP_IDX], lms[WRIST_IDX]);
  return tipDist > pipDist * 1.12;
}

function getCameraCoverRect() {
  const vw = video.videoWidth || 1280;
  const vh = video.videoHeight || 720;
  const cw = canvas.width;
  const ch = canvas.height;
  const scale = Math.max(cw / vw, ch / vh);
  const dw = vw * scale;
  const dh = vh * scale;
  const dx = (cw - dw) * 0.5;
  const dy = (ch - dh) * 0.5;
  return { dx, dy, dw, dh };
}

function renderFullCamBackground(coverRect) {
  if (video.readyState < 2 || video.videoWidth <= 0) {
    ctx.fillStyle = "#090e17";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    return;
  }
  const { dx, dy, dw, dh } = coverRect;
  ctx.save();
  ctx.translate(canvas.width, 0);
  ctx.scale(-1, 1);
  // Mirror horizontally to match natural user movement
  ctx.drawImage(video, canvas.width - dx - dw, dy, dw, dh);
  ctx.restore();
}

function drawSkeletonOnFullCam(lms, coverRect) {
  const { dx, dy, dw, dh } = coverRect;
  ctx.save();
  ctx.strokeStyle = "rgba(140, 210, 235, 0.75)";
  ctx.lineWidth = 2;
  for (const [a, b] of HAND_CONNECTIONS) {
    const ax = dx + (1 - lms[a].x) * dw;
    const ay = dy + lms[a].y * dh;
    const bx = dx + (1 - lms[b].x) * dw;
    const by = dy + lms[b].y * dh;
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
    ctx.stroke();
  }
  ctx.restore();
}

// --- Particle System ---
function spawnParticles(xPx, yPx, vx, vy, color, openness, zVal) {
  const count = openness >= 0.65 ? 3 : 2;
  const depthScale = Math.max(0.7, Math.min(1.6, 1.0 - zVal * 3.0));
  const spread = 0.6 + openness * 2.4;

  for (let i = 0; i < count; i++) {
    if (particles.length >= MAX_PARTICLES) particles.shift();

    const angle = Math.random() * Math.PI * 2;
    const speed = (0.3 + Math.random() * 1.4) * spread;
    particles.push({
      x: xPx + (Math.random() - 0.5) * 8,
      y: yPx + (Math.random() - 0.5) * 8,
      vx: vx * 0.25 + Math.cos(angle) * speed,
      vy: vy * 0.25 + Math.sin(angle) * speed - (visualMode === "nature" ? 0.35 : 0),
      size: (visualMode === "nature" ? 5 + Math.random() * 7 : 3 + Math.random() * 6) * depthScale * (0.8 + openness * 0.6),
      alpha: 0.75,
      decay: visualMode === "nature" ? 0.008 + Math.random() * 0.008 : 0.012 + Math.random() * 0.012,
      color,
      rot: Math.random() * Math.PI * 2,
      rotSpeed: (Math.random() - 0.5) * 0.05,
      mode: visualMode,
    });
  }
}

function updateAndDrawParticles(timeSec) {
  for (let i = particles.length - 1; i >= 0; i--) {
    const p = particles[i];
    // Gentle organic flow field
    const swirl = Math.sin(p.y * 0.008 + timeSec * 1.2) * 0.18;
    p.vx += swirl * 0.08;
    p.vy += Math.cos(p.x * 0.008 + timeSec) * 0.02;
    p.vx *= 0.985;
    p.vy *= 0.985;

    p.x += p.vx;
    p.y += p.vy;
    p.rot += p.rotSpeed;
    p.alpha -= p.decay;

    if (p.alpha <= 0.01) {
      particles.splice(i, 1);
      continue;
    }

    const [r, g, b] = p.color;
    const a = p.alpha * globalBrightness;

    ctx.save();
    ctx.translate(p.x, p.y);
    ctx.rotate(p.rot);

    if (p.mode === "nature") {
      // Soft glowing leaf / petal shape
      ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${a})`;
      ctx.beginPath();
      ctx.ellipse(0, 0, p.size * 1.3, p.size * 0.55, 0, 0, Math.PI * 2);
      ctx.fill();
    } else {
      // Soft glowing fluid orb
      const grad = ctx.createRadialGradient(0, 0, 0, 0, 0, p.size * 1.8);
      grad.addColorStop(0, `rgba(${r}, ${g}, ${b}, ${a})`);
      grad.addColorStop(1, `rgba(${r}, ${g}, ${b}, 0)`);
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(0, 0, p.size * 1.8, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }
}

// --- Debug PIP Renderer ---
function drawDebugPreview(lms) {
  if (!debugVisible) return;
  const dw = debugCanvas.width;
  const dh = debugCanvas.height;

  debugCtx.save();
  debugCtx.translate(dw, 0);
  debugCtx.scale(-1, 1);
  debugCtx.drawImage(video, 0, 0, dw, dh);
  debugCtx.restore();

  if (!lms) return;
  debugCtx.strokeStyle = "rgba(140, 210, 235, 0.8)";
  debugCtx.lineWidth = 1.5;
  for (const [a, b] of HAND_CONNECTIONS) {
    const ax = (1 - lms[a].x) * dw;
    const ay = lms[a].y * dh;
    const bx = (1 - lms[b].x) * dw;
    const by = lms[b].y * dh;
    debugCtx.beginPath();
    debugCtx.moveTo(ax, ay);
    debugCtx.lineTo(bx, by);
    debugCtx.stroke();
  }

  for (const f of FINGERTIPS) {
    const x = (1 - lms[f.idx].x) * dw;
    const y = lms[f.idx].y * dh;
    debugCtx.fillStyle = `rgb(${f.color.join(",")})`;
    debugCtx.beginPath();
    debugCtx.arc(x, y, 4.5, 0, Math.PI * 2);
    debugCtx.fill();
  }
}

// --- Main Render & AI Loop ---
let lastVideoTime = -1;
let lastDetectTs = -1;
let detectCount = 0;
let lastFramePerf = performance.now();

function loop(nowMs) {
  if (!isRunning) return;

  const dt = Math.max(1, nowMs - lastFramePerf);
  lastFramePerf = nowMs;
  fpsVal.textContent = (1000 / dt).toFixed(0);

  const isDrawMode = visualMode === "draw";
  const coverRect = isDrawMode ? getCameraCoverRect() : null;

  if (isDrawMode) {
    renderFullCamBackground(coverRect);
  } else {
    // Soft trail fade instead of hard clear
    ctx.fillStyle = "rgba(9, 14, 23, 0.12)";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }

  let detectedLms = null;
  if (video.readyState >= 2 && video.videoWidth > 0 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    let ts = Math.round(nowMs);
    if (ts <= lastDetectTs) ts = lastDetectTs + 1;
    lastDetectTs = ts;

    try {
      procCtx.drawImage(video, 0, 0, procCanvas.width, procCanvas.height);
      const result = handLandmarker.detectForVideo(procCanvas, ts);
      detectCount++;
      if (result.landmarks && result.landmarks.length > 0) {
        detectedLms = result.landmarks[0];
      }
    } catch (e) {
      console.error("detectForVideo error:", e);
      statusText.textContent = `Error deteksi: ${e.message}`;
    }
  }

  if (detectedLms) {
    const rawOpen = computeHandOpenness(detectedLms);
    smoothedOpenness = ema(smoothedOpenness, rawOpen, EMA_ALPHA_OPEN);
    const st = classifyState(smoothedOpenness);
    const tSec = performance.now() / 1000;

    opennessVal.textContent = smoothedOpenness.toFixed(2);
    opennessBar.style.width = `${Math.round(smoothedOpenness * 100)}%`;

    if (isDrawMode) {
      const indexFinger = fingerState[1];
      const lm = detectedLms[indexFinger.idx];
      updateFingerPosition(indexFinger, lm, tSec);

      const px = coverRect.dx + indexFinger.x * coverRect.dw;
      const py = coverRect.dy + indexFinger.y * coverRect.dh;
      const drawingActive = isIndexExtended(detectedLms);

      stateVal.textContent = drawingActive ? "TELUNJUK (Menggambar)" : "JARI TEKUK (Jeda)";

      if (drawingActive) {
        if (prevDrawPoint) {
          drawCtx.save();
          drawCtx.strokeStyle = `rgb(${activeDrawColor})`;
          drawCtx.lineWidth = Math.max(4, Math.min(14, 7 - indexFinger.z * 18));
          drawCtx.lineCap = "round";
          drawCtx.lineJoin = "round";
          drawCtx.shadowColor = `rgba(${activeDrawColor}, 0.7)`;
          drawCtx.shadowBlur = 10;
          drawCtx.beginPath();
          drawCtx.moveTo(prevDrawPoint.x, prevDrawPoint.y);
          drawCtx.lineTo(px, py);
          drawCtx.stroke();
          drawCtx.restore();
        }
        prevDrawPoint = { x: px, y: py };
      } else {
        prevDrawPoint = null;
      }

      // Composite persistent strokes on top of live full cam
      ctx.drawImage(drawCanvas, 0, 0);

      if (debugVisible) {
        drawSkeletonOnFullCam(detectedLms, coverRect);
      }

      // Fingertip pen cursor on top
      ctx.save();
      ctx.beginPath();
      ctx.arc(px, py, drawingActive ? 9 : 11, 0, Math.PI * 2);
      if (drawingActive) {
        ctx.fillStyle = `rgb(${activeDrawColor})`;
        ctx.shadowColor = `rgba(${activeDrawColor}, 0.9)`;
        ctx.shadowBlur = 14;
        ctx.fill();
      } else {
        ctx.strokeStyle = `rgba(${activeDrawColor}, 0.85)`;
        ctx.lineWidth = 2.5;
        ctx.stroke();
      }
      ctx.restore();
    } else {
      stateVal.textContent = st.label;

      // Smoothly dim when fist, brighten when open
      const targetBright = st.code === -1 ? 0.18 : 0.65 + smoothedOpenness * 0.35;
      globalBrightness = ema(globalBrightness, targetBright, 0.08);

      fingerState.forEach((f, idx) => {
        const lm = detectedLms[f.idx];
        updateFingerPosition(f, lm, tSec);

        const px = f.x * canvas.width;
        const py = f.y * canvas.height;
        const vx = (f.x - f.prevX) * canvas.width;
        const vy = (f.y - f.prevY) * canvas.height;

        spawnParticles(px, py, vx, vy, f.color, smoothedOpenness, f.z);

        // Draw gentle fingertip brush core
        const coreRadius = (10 + smoothedOpenness * 14) * globalBrightness;
        const grad = ctx.createRadialGradient(px, py, 0, px, py, coreRadius * 2.2);
        grad.addColorStop(0, `rgba(255, 255, 255, ${0.85 * globalBrightness})`);
        grad.addColorStop(0.4, `rgba(${f.color.join(",")}, ${0.55 * globalBrightness})`);
        grad.addColorStop(1, `rgba(${f.color.join(",")}, 0)`);
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(px, py, coreRadius * 2.2, 0, Math.PI * 2);
        ctx.fill();

        // Trigger soothing chime when palm is wide open and hand moves gently
        if (Math.hypot(vx, vy) > 2.5 && idx === 1) {
          sensoryAudio.playChime(smoothedOpenness, idx, f.y);
        }
      });
    }
  } else {
    prevDrawPoint = null;
    resetEuroFilters();
    if (isDrawMode) {
      ctx.drawImage(drawCanvas, 0, 0);
    }
    stateVal.textContent = `NO HAND (${detectCount}f)`;
    globalBrightness = ema(globalBrightness, 0.75, 0.04);
  }

  if (!isDrawMode) {
    updateAndDrawParticles(nowMs * 0.001);
    drawDebugPreview(detectedLms);
  }

  requestAnimationFrame(loop);
}

// --- Initialization & UI Events ---
async function startApp() {
  btnStart.disabled = true;
  statusText.textContent = "Memuat model AI HandLandmarker...";

  try {
    sensoryAudio.init();
    sensoryAudio.resume();

    if (!handLandmarker) {
      const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
      );
      handLandmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: "../models/hand_landmarker.task",
          delegate: "CPU",
        },
        runningMode: "VIDEO",
        numHands: 1,
        minHandDetectionConfidence: 0.5,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
    }

    statusText.textContent = "Membuka webcam...";
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();

    isRunning = true;
    statusDot.classList.add("active");
    statusText.textContent = "Aktif — Gerakkan jari di udara untuk melukis";
    btnStart.textContent = "Kamera Aktif";

    requestAnimationFrame(loop);
  } catch (err) {
    console.error(err);
    statusText.textContent = `Gagal memulai: ${err.message}`;
    btnStart.disabled = false;
  }
}

btnStart.addEventListener("click", startApp);

btnMode.addEventListener("click", () => {
  const modes = ["fluid", "nature", "draw"];
  const nextIdx = (modes.indexOf(visualMode) + 1) % modes.length;
  visualMode = modes[nextIdx];
  btnMode.textContent = MODE_LABELS[visualMode];
  prevDrawPoint = null;

  const isDrawMode = visualMode === "draw";
  drawToolbar.classList.toggle("hidden", !isDrawMode);
  if (isDrawMode) {
    debugCanvas.classList.add("hidden");
    if (isRunning) {
      statusText.textContent = "Mode Menggambar — Arahkan telunjuk untuk menggambar, tekuk jari untuk jeda";
    }
  } else {
    debugCanvas.classList.toggle("hidden", !debugVisible);
    if (isRunning) {
      statusText.textContent = "Aktif — Gerakkan jari di udara untuk melukis";
    }
  }
});

btnAudio.addEventListener("click", () => {
  audioEnabled = !audioEnabled;
  btnAudio.textContent = audioEnabled ? "Audio: ON" : "Audio: OFF";
});

btnDebug.addEventListener("click", () => {
  debugVisible = !debugVisible;
  if (visualMode !== "draw") {
    debugCanvas.classList.toggle("hidden", !debugVisible);
  }
  btnDebug.textContent = debugVisible ? "Debug AI: ON" : "Debug AI: OFF";
});

btnClear.addEventListener("click", () => {
  particles.length = 0;
  prevDrawPoint = null;
  drawCtx.clearRect(0, 0, drawCanvas.width, drawCanvas.height);
  if (visualMode !== "draw") {
    ctx.fillStyle = "#090e17";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }
});

window.addEventListener("keydown", (event) => {
  if (event.repeat || event.ctrlKey || event.metaKey || event.altKey) return;
  if (event.key.toLowerCase() === "o") {
    useOneEuro = !useOneEuro;
    resetAllPositionFilters();
    smoothingVal.textContent = useOneEuro ? "One Euro" : "EMA";
  }
});
