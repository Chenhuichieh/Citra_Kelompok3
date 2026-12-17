import {
  FilesetResolver,
  HandLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/vision_bundle.mjs";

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

const CAMERA_FILTERS = [
  { name: "Normal", css: "none" },
  { name: "Hitam Putih", css: "grayscale(1)" },
  { name: "Sepia", css: "sepia(1)" },
  { name: "Dingin", css: "hue-rotate(190deg) saturate(1.25)" },
  { name: "Hangat", css: "sepia(0.35) saturate(1.25)" },
];

const SKETCH_GUIDES = {
  cat: {
    name: "kucing",
    regions: [
      "M190 310 Q300 350 410 310 Q450 350 435 420 Q420 470 300 470 Q180 470 165 420 Q150 350 190 310 Z",
      "M165 215 L145 85 L252 150 Q300 128 348 150 L455 85 L435 215 Q465 270 430 320 Q390 370 300 370 Q210 370 170 320 Q135 270 165 215 Z",
      "M210 245 Q235 220 260 245 Q235 270 210 245 Z",
      "M340 245 Q365 220 390 245 Q365 270 340 245 Z",
      "M287 285 L300 275 L313 285 L300 296 Z",
    ],
    details: "M215 245q20-16 40 0m90 0q20-16 40 0M300 296q-15 20-30 4m30-4q15 20 30 4M192 300l-72-10m74 28-68 13m282-31 72-10m-74 28 68 13M210 356q90 48 180 0M230 385q70 28 140 0M230 398l-30 36m170-36 30 36",
  },
  fish: {
    name: "ikan",
    regions: [
      "M125 250 Q205 125 360 145 Q430 155 478 250 Q430 345 360 355 Q205 375 125 250 Z",
      "M125 250 L53 172 L53 328 Z",
      "M275 155 Q320 72 375 66 L360 170 Z",
      "M275 345 Q320 428 375 434 L360 330 Z",
      "M395 213 Q407 225 395 237 Q383 225 395 213 Z",
    ],
    details: "M205 205q40 45 0 90m45-118q42 73 0 146m50-153q42 80 0 160m50-150q42 70 0 140m-43-124q60 65 0 130",
  },
  butterfly: {
    name: "kupu-kupu",
    regions: [
      "M286 235 Q235 128 132 95 Q60 72 58 145 Q56 220 190 250 Q105 270 108 345 Q112 418 185 398 Q255 380 286 270 Z",
      "M314 235 Q365 128 468 95 Q540 72 542 145 Q544 220 410 250 Q495 270 492 345 Q488 418 415 398 Q345 380 314 270 Z",
      "M286 275 Q235 345 185 398 Q230 430 286 365 Z",
      "M314 275 Q365 345 415 398 Q370 430 314 365 Z",
      "M288 195 Q300 175 312 195 L312 335 Q300 355 288 335 Z",
    ],
    details: "M292 190q-45-65-78-62m94 62q45-65 78-62M210 190q32 38 60 49m120-49q-32 38-60 49m-120 36q35 28 60 30m120-30q-35 28-60 30m-105 15q32 34 58 36m62-36q-32 34-58 36",
  },
};

const SKETCH_PATHS = Object.fromEntries(
  Object.entries(SKETCH_GUIDES).map(([key, guide]) => [
    key,
    {
      regions: guide.regions.map((path) => new Path2D(path)),
      details: new Path2D(guide.details),
    },
  ])
);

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
const btnCameraFilter = document.getElementById("btnCameraFilter");
const btnAudio = document.getElementById("btnAudio");
const btnDebug = document.getElementById("btnDebug");
const btnClear = document.getElementById("btnClear");
const btnSave = document.getElementById("btnSave");
const drawToolbar = document.getElementById("drawToolbar");
const sketchSelect = document.getElementById("sketchSelect");
const btnFillMode = document.getElementById("btnFillMode");
const colorSwatches = document.getElementById("colorSwatches");
const brushSizeInput = document.getElementById("brushSize");
const brushSizeValue = document.getElementById("brushSizeValue");
const btnDrawingBackground = document.getElementById("btnDrawingBackground");
const btnUndo = document.getElementById("btnUndo");
const btnEraser = document.getElementById("btnEraser");

const statusDot = document.getElementById("statusDot");
const statusText = document.getElementById("statusText");
const fpsVal = document.getElementById("fpsVal");
const stateVal = document.getElementById("stateVal");
const opennessBar = document.getElementById("opennessBar");
const opennessVal = document.getElementById("opennessVal");

// --- App State ---
let handLandmarker = null;
let isRunning = false;
let visualMode = "fluid"; // "fluid" | "nature" | "draw"
let cameraFilterIndex = 0;
let audioEnabled = true;
let debugVisible = false;
let activeDrawColor = DRAW_COLORS[0].rgb;
let brushSize = Number(brushSizeInput.value);
let useWhiteDrawingBackground = true;
let isErasing = false;
let isFillMode = false;
let wasPinching = false;
let prevDrawPoint = null;
let drawHistory = [];
let currentDrawStroke = null;
const sketchFills = Object.fromEntries(
  Object.entries(SKETCH_GUIDES).map(([key, guide]) => [key, Array(guide.regions.length).fill(null)])
);

let smoothedOpenness = 0.5;
let globalBrightness = 1.0;
const fingerState = FINGERTIPS.map((f) => ({
  ...f,
  x: 0.5,
  y: 0.5,
  z: 0,
  prevX: 0.5,
  prevY: 0.5,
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
  drawHistory = [];
  currentDrawStroke = null;
  prevDrawPoint = null;
  updateUndoButton();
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
      finishDrawStroke();
      activeDrawColor = c.rgb;
      isErasing = false;
      prevDrawPoint = null;
      btnEraser.classList.remove("active");
      btnEraser.setAttribute("aria-pressed", "false");
      colorSwatches.querySelectorAll(".swatch").forEach((el) => el.classList.remove("active"));
      btn.classList.add("active");
    });
    colorSwatches.appendChild(btn);
  });
}
initColorSwatches();

function updateUndoButton() {
  btnUndo.disabled = drawHistory.length === 0;
}

function finishDrawStroke() {
  currentDrawStroke = null;
}

function renderDrawSegment(stroke, segment) {
  drawCtx.save();
  drawCtx.globalCompositeOperation = stroke.isErasing ? "destination-out" : "source-over";
  drawCtx.strokeStyle = stroke.isErasing ? "rgba(0, 0, 0, 1)" : `rgb(${stroke.color})`;
  drawCtx.lineWidth = segment.width;
  drawCtx.lineCap = "round";
  drawCtx.lineJoin = "round";
  drawCtx.shadowColor = stroke.isErasing ? "transparent" : `rgba(${stroke.color}, 0.7)`;
  drawCtx.shadowBlur = stroke.isErasing ? 0 : 10;
  drawCtx.beginPath();
  drawCtx.moveTo(segment.from.x, segment.from.y);
  drawCtx.lineTo(segment.to.x, segment.to.y);
  drawCtx.stroke();
  drawCtx.restore();
}

function redrawDrawHistory() {
  drawCtx.clearRect(0, 0, drawCanvas.width, drawCanvas.height);
  for (const stroke of drawHistory) {
    if (stroke.type === "fill") continue;
    for (const segment of stroke.segments) {
      renderDrawSegment(stroke, segment);
    }
  }
}

function undoLastStroke() {
  if (drawHistory.length === 0) return;
  currentDrawStroke = null;
  prevDrawPoint = null;
  const action = drawHistory.pop();
  if (action.type === "fill") {
    sketchFills[action.guideKey][action.regionIndex] = action.previousColor;
    updateSketchGuide();
  } else {
    redrawDrawHistory();
  }
  updateUndoButton();
}

function updateSketchGuide() {
  const guideKey = sketchSelect.value;
  const guide = SKETCH_GUIDES[guideKey];
  if (!guide) {
    setFillMode(false);
    btnFillMode.disabled = true;
    return;
  }

  btnFillMode.disabled = false;
}

function setFillMode(enabled) {
  isFillMode = enabled && sketchSelect.value !== "none";
  if (isFillMode) {
    isErasing = false;
    btnEraser.classList.remove("active");
    btnEraser.setAttribute("aria-pressed", "false");
  }
  finishDrawStroke();
  prevDrawPoint = null;
  wasPinching = false;
  btnFillMode.textContent = isFillMode ? "Isi Area: ON" : "Isi Area: OFF";
  btnFillMode.classList.toggle("active", isFillMode);
  btnFillMode.setAttribute("aria-pressed", String(isFillMode));
}

function getSketchGuideRect() {
  const boundsWidth = Math.min(window.innerWidth * 0.52, 560);
  const boundsHeight = Math.min(window.innerHeight * 0.62, 500);
  const scale = Math.min(boundsWidth / 600, boundsHeight / 500);
  const width = 600 * scale;
  const height = 500 * scale;
  const scaleX = canvas.width / window.innerWidth;
  const scaleY = canvas.height / window.innerHeight;
  return {
    x: ((window.innerWidth - width) / 2) * scaleX,
    y: ((window.innerHeight - height) / 2) * scaleY,
    width: width * scaleX,
    height: height * scaleY,
  };
}

function drawSketchGuide() {
  const guideKey = sketchSelect.value;
  const guide = SKETCH_GUIDES[guideKey];
  if (!guide) return;

  const rect = getSketchGuideRect();
  ctx.save();
  ctx.translate(rect.x, rect.y);
  ctx.scale(rect.width / 600, rect.height / 500);
  ctx.lineWidth = 8;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  const paths = SKETCH_PATHS[guideKey];
  guide.regions.forEach((_, index) => {
    const fillColor = sketchFills[guideKey][index];
    ctx.fillStyle = fillColor ? `rgb(${fillColor})` : "#ffffff";
    ctx.strokeStyle = "#526174";
    ctx.fill(paths.regions[index]);
    ctx.stroke(paths.regions[index]);
  });
  ctx.lineWidth = 7;
  ctx.strokeStyle = "#526174";
  ctx.stroke(paths.details);
  ctx.restore();
}

function fillSketchAt(x, y) {
  const guideKey = sketchSelect.value;
  const guide = SKETCH_GUIDES[guideKey];
  if (!guide || visualMode !== "draw") return;

  const rect = getSketchGuideRect();
  const localX = ((x - rect.x) / rect.width) * 600;
  const localY = ((y - rect.y) / rect.height) * 500;
  let regionIndex = -1;
  for (let index = guide.regions.length - 1; index >= 0; index--) {
    if (ctx.isPointInPath(SKETCH_PATHS[guideKey].regions[index], localX, localY)) {
      regionIndex = index;
      break;
    }
  }

  if (regionIndex < 0) {
    stateVal.textContent = "ARAHKAN KE AREA GAMBAR";
    return;
  }

  const previousColor = sketchFills[guideKey][regionIndex];
  if (previousColor === activeDrawColor) return;
  drawHistory.push({ type: "fill", guideKey, regionIndex, previousColor });
  sketchFills[guideKey][regionIndex] = activeDrawColor;
  updateSketchGuide();
  updateUndoButton();
}

function isPinchGesture(landmarks) {
  const palmSize = dist3(landmarks[PALM_CENTER_IDX], landmarks[WRIST_IDX]);
  return palmSize > 1e-5 && dist3(landmarks[4], landmarks[INDEX_TIP_IDX]) < palmSize * 0.45;
}

updateSketchGuide();

// --- Math & Hand Helpers ---
function ema(prev, curr, alpha) {
  return alpha * curr + (1 - alpha) * prev;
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
  if (useWhiteDrawingBackground) {
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    return;
  }
  if (video.readyState < 2 || video.videoWidth <= 0) {
    ctx.fillStyle = "#090e17";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    return;
  }
  const { dx, dy, dw, dh } = coverRect;
  ctx.save();
  ctx.translate(canvas.width, 0);
  ctx.scale(-1, 1);
  ctx.filter = CAMERA_FILTERS[cameraFilterIndex].css;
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
  debugCtx.filter = CAMERA_FILTERS[cameraFilterIndex].css;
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
    drawSketchGuide();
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

    opennessVal.textContent = smoothedOpenness.toFixed(2);
    opennessBar.style.width = `${Math.round(smoothedOpenness * 100)}%`;

    if (isDrawMode) {
      const indexFinger = fingerState[1];
      const lm = detectedLms[indexFinger.idx];
      const targetX = 1.0 - lm.x;
      const targetY = lm.y;

      indexFinger.prevX = indexFinger.x;
      indexFinger.prevY = indexFinger.y;
      indexFinger.x = ema(indexFinger.x, targetX, EMA_ALPHA_POS);
      indexFinger.y = ema(indexFinger.y, targetY, EMA_ALPHA_POS);
      indexFinger.z = ema(indexFinger.z, lm.z, EMA_ALPHA_POS);

      const px = coverRect.dx + indexFinger.x * coverRect.dw;
      const py = coverRect.dy + indexFinger.y * coverRect.dh;
      const drawingActive = isIndexExtended(detectedLms);

      if (isFillMode) {
        const pinching = isPinchGesture(detectedLms);
        stateVal.textContent = pinching ? "MENGISI AREA" : "ARAHKAN JARI & CUBIT";
        if (pinching && !wasPinching) {
          fillSketchAt(px, py);
        }
        wasPinching = pinching;
        prevDrawPoint = null;
        finishDrawStroke();
      } else {
        wasPinching = false;
        stateVal.textContent = drawingActive
          ? `TELUNJUK (${isErasing ? "Menghapus" : "Menggambar"})`
          : "JARI TEKUK (Jeda)";

        if (drawingActive) {
          if (!prevDrawPoint) {
            currentDrawStroke = {
              color: activeDrawColor,
              isErasing,
              segments: [],
            };
          }
          if (prevDrawPoint) {
            if (drawHistory[drawHistory.length - 1] !== currentDrawStroke) {
              drawHistory.push(currentDrawStroke);
              updateUndoButton();
            }
            const segment = {
              from: prevDrawPoint,
              to: { x: px, y: py },
              width: isErasing ? 30 : brushSize,
            };
            currentDrawStroke.segments.push(segment);
            renderDrawSegment(currentDrawStroke, segment);
          }
          prevDrawPoint = { x: px, y: py };
        } else {
          prevDrawPoint = null;
          finishDrawStroke();
        }
      }

      // Composite persistent strokes on top of live full cam
      ctx.drawImage(drawCanvas, 0, 0);

      if (debugVisible) {
        drawSkeletonOnFullCam(detectedLms, coverRect);
      }

      // Fingertip pen cursor on top
      ctx.save();
      ctx.beginPath();
      ctx.arc(
        px,
        py,
        isFillMode ? 14 : isErasing ? 18 : drawingActive ? Math.max(5, brushSize / 2) : 11,
        0,
        Math.PI * 2
      );
      if (isFillMode) {
        ctx.strokeStyle = `rgba(${activeDrawColor}, 0.95)`;
        ctx.lineWidth = 3;
        ctx.stroke();
      } else if (isErasing) {
        ctx.strokeStyle = "rgba(255, 255, 255, 0.9)";
        ctx.lineWidth = 3;
        ctx.stroke();
      } else if (drawingActive) {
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
        // Mirror X so movement matches user naturally
        const targetX = 1.0 - lm.x;
        const targetY = lm.y;

        f.prevX = f.x;
        f.prevY = f.y;
        f.x = ema(f.x, targetX, EMA_ALPHA_POS);
        f.y = ema(f.y, targetY, EMA_ALPHA_POS);
        f.z = ema(f.z, lm.z, EMA_ALPHA_POS);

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
    wasPinching = false;
    finishDrawStroke();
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
    if (window.location.protocol === "file:") {
      throw new Error(
        "Jangan buka dengan file://. Jalankan lewat server lokal (misalnya Live Server atau start-web.bat)."
      );
    }
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      throw new Error(
        "Akses kamera memerlukan localhost/HTTPS dan izin kamera browser."
      );
    }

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

btnCameraFilter.addEventListener("click", () => {
  cameraFilterIndex = (cameraFilterIndex + 1) % CAMERA_FILTERS.length;
  btnCameraFilter.textContent = `Filter Kamera: ${CAMERA_FILTERS[cameraFilterIndex].name}`;
});

btnEraser.addEventListener("click", () => {
  setFillMode(false);
  finishDrawStroke();
  isErasing = !isErasing;
  prevDrawPoint = null;
  btnEraser.classList.toggle("active", isErasing);
  btnEraser.setAttribute("aria-pressed", String(isErasing));
});

btnFillMode.addEventListener("click", () => {
  setFillMode(!isFillMode);
  if (isRunning) {
    statusText.textContent = isFillMode
      ? "Isi Area aktif — pilih warna, arahkan jari, lalu cubit untuk mewarnai"
      : "Mode Menggambar — telunjuk untuk menggambar, tekuk jari untuk jeda";
  }
});

brushSizeInput.addEventListener("input", () => {
  brushSize = Number(brushSizeInput.value);
  brushSizeValue.textContent = `${brushSize} px`;
});

btnDrawingBackground.addEventListener("click", () => {
  useWhiteDrawingBackground = !useWhiteDrawingBackground;
  btnDrawingBackground.textContent = useWhiteDrawingBackground ? "Latar: Putih" : "Latar: Kamera";
  btnDrawingBackground.classList.toggle("active", useWhiteDrawingBackground);
  btnDrawingBackground.setAttribute("aria-pressed", String(useWhiteDrawingBackground));
});

sketchSelect.addEventListener("change", updateSketchGuide);

btnUndo.addEventListener("click", undoLastStroke);

btnMode.addEventListener("click", () => {
  const modes = ["fluid", "nature", "draw"];
  const nextIdx = (modes.indexOf(visualMode) + 1) % modes.length;
  visualMode = modes[nextIdx];
  btnMode.textContent = MODE_LABELS[visualMode];
  setFillMode(false);

  const isDrawMode = visualMode === "draw";
  drawToolbar.classList.toggle("hidden", !isDrawMode);
  updateSketchGuide();
  if (isDrawMode) {
    debugCanvas.classList.add("hidden");
    if (isRunning) {
      statusText.textContent = "Mode Menggambar — pilih sketsa dan warna; cubit untuk mengisi area";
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
  drawHistory = [];
  currentDrawStroke = null;
  prevDrawPoint = null;
  wasPinching = false;
  drawCtx.clearRect(0, 0, drawCanvas.width, drawCanvas.height);
  Object.values(sketchFills).forEach((fills) => fills.fill(null));
  updateSketchGuide();
  updateUndoButton();
  if (visualMode !== "draw") {
    ctx.fillStyle = "#090e17";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }
});

btnSave.addEventListener("click", () => {
  try {
    canvas.toBlob((blob) => {
      if (!blob) {
        statusText.textContent = "Gagal membuat gambar PNG.";
        return;
      }

      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      const timestamp = new Date().toISOString().replace(/[:.]/g, "-");
      link.href = url;
      link.download = `sensory-airbrush-${timestamp}.png`;
      link.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      statusText.textContent = "Gambar PNG berhasil disimpan.";
    }, "image/png");
  } catch (error) {
    console.error("Gagal menyimpan gambar PNG:", error);
    statusText.textContent = `Gagal menyimpan PNG: ${error.message}`;
  }
});
