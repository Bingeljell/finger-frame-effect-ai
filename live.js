import {
  HandLandmarker,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const DECART_SDK_URL = "https://esm.sh/@decartai/sdk@0.1.17";

// Demo mode (?demo): synthetic video + fake landmarks, for testing without a camera.
const DEMO = new URLSearchParams(location.search).has("demo");

const WRIST = 0;
const THUMB_TIP = 4;
const INDEX_TIP = 8;
const MIDDLE_MCP = 9;
const INDEX_MCP = 5;

const video = document.getElementById("video");
const lucyVid = document.getElementById("lucy");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const statusEl = document.getElementById("status");
const statusText = document.getElementById("status-text");
const hintEl = document.getElementById("hint");
const toolbar = document.getElementById("toolbar");
const livePill = document.getElementById("live-pill");
const liveText = document.getElementById("live-text");

// Each effect is a live style prompt for Lucy 2.5, phrased per Decart's
// prompt templates ("Change the style of the video to <description>." with
// concrete visual specifics — vague or non-template phrasing degrades output).
const EFFECTS = [
  {
    id: "movie3d",
    label: "3D Movie",
    prompt:
      "Change the style of the video to a 3D animated movie: stylized CGI " +
      "animation, the person as an animated character with expressive big " +
      "eyes and smooth skin, soft cinematic lighting.",
  },
  {
    id: "anime",
    label: "Anime",
    prompt:
      "Change the style of the video to hand-drawn anime: clean black line " +
      "art, flat cel shading, vibrant colors, large expressive eyes.",
  },
  {
    id: "cyberpunk",
    label: "Cyberpunk",
    prompt:
      "Change the style of the video to neon cyberpunk: glowing pink and " +
      "cyan neon light on the person and walls, rain-slick reflective " +
      "surfaces, holographic signs in the background.",
  },
  {
    id: "watercolor",
    label: "Watercolor",
    prompt:
      "Change the style of the video to a watercolor painting: soft loose " +
      "brushstrokes, gentle color bleeds, visible paper texture, muted " +
      "pastel palette.",
  },
  {
    id: "lego",
    label: "LEGO",
    prompt:
      "Change the style of the video to a LEGO stop-motion animation: the " +
      "person is a yellow LEGO minifigure with a cylindrical head, painted " +
      "face, and claw hands, and the room is built entirely from glossy " +
      "plastic LEGO bricks with visible round studs on every surface.",
  },
  { id: "custom", label: "Rainbow ✨", prompt: null },
];
let effect = "movie3d";

const EFFECT_PALETTES = {
  movie3d: ["#ffb36b", "#ff6f91"],
  anime: ["#78d9ff", "#ff8bd8"],
  cyberpunk: ["#00f5ff", "#ff2bd6"],
  watercolor: ["#a5d8ff", "#d8b4fe"],
  lego: ["#ffe14d", "#ff5f57"],
  custom: ["#ff6b9d", "#7cddff"],
};

// Small reusable buffers keep the keyless effects fast enough for live video.
const pixelCanvas = document.createElement("canvas");
const pixelCtx = pixelCanvas.getContext("2d");

function createPattern(size, paint) {
  const tile = document.createElement("canvas");
  tile.width = tile.height = size;
  paint(tile.getContext("2d"), size);
  return ctx.createPattern(tile, "repeat");
}

const halftonePattern = createPattern(22, (c, size) => {
  c.fillStyle = "rgba(14, 20, 38, 0.32)";
  c.beginPath();
  c.arc(size / 2, size / 2, 2.1, 0, Math.PI * 2);
  c.fill();
});
const scanlinePattern = createPattern(8, (c, size) => {
  c.fillStyle = "rgba(0, 0, 0, 0.28)";
  c.fillRect(0, size - 2, size, 2);
});
const paperPattern = createPattern(18, (c, size) => {
  c.fillStyle = "rgba(255, 255, 255, 0.16)";
  c.fillRect(0, 0, size, size);
  c.strokeStyle = "rgba(92, 74, 120, 0.08)";
  c.lineWidth = 0.7;
  c.beginPath();
  c.moveTo(0, size * 0.3);
  c.lineTo(size, size * 0.7);
  c.stroke();
});
const brickPattern = createPattern(18, (c, size) => {
  c.strokeStyle = "rgba(20, 10, 5, 0.26)";
  c.lineWidth = 1.2;
  c.strokeRect(0.6, 0.6, size - 1.2, size - 1.2);
  c.fillStyle = "rgba(255, 255, 255, 0.16)";
  c.beginPath();
  c.arc(size / 2, size / 2, 3.2, 0, Math.PI * 2);
  c.fill();
});

const LOCAL_PARTICLES = Array.from({ length: 18 }, (_, i) => ({
  u: ((i * 47) % 101) / 100,
  v: ((i * 71 + 13) % 97) / 96,
  size: 5 + (i % 5) * 2.2,
  phase: i * 0.73,
  speed: 0.35 + (i % 4) * 0.08,
}));

let apiKey =
  localStorage.getItem("decart-key") || sessionStorage.getItem("decart-key") || "";
let customPrompt = localStorage.getItem("lucy-custom") || "";
let realtimeClient = null;
let lucyLive = false;
let cameraStream = null;

// Smoothed quad corners + presence fade (0..1).
let corners = null;
let presence = 0;
// True while a frame is being shown — relaxes the gesture gate (hysteresis).
let frameActive = false;
// Frames since the quad was last seen; short dropouts hold the last quad.
let lostFrames = 0;
// Crossing/overlapping hands often occlude each other and break detection
// for a while — hold the last quad through a moderate dropout window.
const MAX_LOST_FRAMES = 25;
// Frames in a row a far-jumped quad must persist before we accept it as a
// real reposition rather than a mis-detection during hand overlap.
const JUMP_CONFIRM_FRAMES = 2;
let jumpFrames = 0;

let landmarker = null;
let lastVideoTime = -1;
let lastResults = null;

function currentPrompt() {
  const e = EFFECTS.find((x) => x.id === effect);
  if (e?.prompt) return e.prompt;
  return (
    customPrompt.trim() ||
    "Transform the person into a 3D animated movie character."
  );
}

function buildToolbar() {
  EFFECTS.forEach((e, i) => {
    const btn = document.createElement("button");
    btn.innerHTML = `<span class="key">${i + 1}</span>${e.label}`;
    btn.dataset.id = e.id;
    if (e.id === effect) btn.classList.add("active");
    btn.addEventListener("click", () => setEffect(e.id));
    toolbar.appendChild(btn);
  });
  window.addEventListener("keydown", (ev) => {
    const idx = parseInt(ev.key, 10) - 1;
    if (idx >= 0 && idx < EFFECTS.length) setEffect(EFFECTS[idx].id);
  });
}

function setEffect(id) {
  effect = id;
  toolbar.querySelectorAll("button").forEach((b) => {
    b.classList.toggle("active", b.dataset.id === id);
  });
  if (id === "custom" && apiKey && !customPrompt.trim()) {
    document.getElementById("key-panel").classList.remove("hidden");
  }
  pushPrompt();
}

// Send the active style to the live Lucy session (no reconnect needed).
async function pushPrompt() {
  if (!realtimeClient || !lucyLive) return;
  const text = currentPrompt();
  try {
    // SDK versions differ on the exact shape — try the documented forms.
    try {
      await realtimeClient.set({ prompt: text, enhance: true });
    } catch {
      await realtimeClient.set({ prompt: { text }, enhance: true });
    }
  } catch (err) {
    console.error("prompt update failed:", err);
  }
}

function setPill(state, text) {
  livePill.className = state ? `on ${state}` : "";
  if (state) livePill.classList.add("on");
  liveText.textContent = text;
}

// ---- Decart Lucy 2.5 (realtime video-to-video over WebRTC) ----
async function connectLucy() {
  if (!apiKey || !cameraStream || DEMO) return;
  try {
    setPill("connecting", "CONNECTING…");
    const { createDecartClient, models } = await import(DECART_SDK_URL);
    const model = models.realtime("lucy-2.5");
    const client = createDecartClient({ apiKey });
    realtimeClient = await client.realtime.connect(cameraStream, {
      model,
      initialState: { prompt: { text: currentPrompt(), enhance: true } },
      onRemoteStream: (stream) => {
        lucyVid.srcObject = stream;
        lucyVid.play().catch(() => {});
        lucyLive = true;
        setPill("live", "LIVE");
      },
    });
    console.log("Lucy connected", realtimeClient);
  } catch (err) {
    console.error("Lucy connect failed:", err);
    lucyLive = false;
    setPill("error", "AI OFFLINE — " + (err.message || "connect failed").slice(0, 60));
  }
}

async function disconnectLucy() {
  lucyLive = false;
  setPill("local", "LOCAL FX");
  try {
    await realtimeClient?.disconnect?.();
    realtimeClient?.close?.();
  } catch {}
  realtimeClient = null;
  lucyVid.srcObject = null;
}

function setupKeyPanel() {
  const btn = document.getElementById("key-btn");
  const panel = document.getElementById("key-panel");
  const input = document.getElementById("key-input");
  const remember = document.getElementById("key-remember");
  const custom = document.getElementById("style-custom");

  input.value = apiKey;
  remember.checked = !!localStorage.getItem("decart-key");
  custom.value = customPrompt;

  btn.addEventListener("click", () => panel.classList.toggle("hidden"));
  document.getElementById("key-save").addEventListener("click", async () => {
    apiKey = input.value.trim();
    localStorage.removeItem("decart-key");
    sessionStorage.removeItem("decart-key");
    if (apiKey) {
      (remember.checked ? localStorage : sessionStorage).setItem("decart-key", apiKey);
    }
    customPrompt = custom.value;
    localStorage.setItem("lucy-custom", customPrompt);
    panel.classList.add("hidden");
    await disconnectLucy();
    if (apiKey) connectLucy();
    else pushPrompt();
  });
  document.getElementById("key-clear").addEventListener("click", async () => {
    apiKey = "";
    input.value = "";
    localStorage.removeItem("decart-key");
    sessionStorage.removeItem("decart-key");
    await disconnectLucy();
  });
}

async function init() {
  buildToolbar();
  setupKeyPanel();

  let stream;
  if (DEMO) {
    stream = makeDemoStream();
  } else {
    statusText.textContent = "Loading hand tracker…";
    const fileset = await FilesetResolver.forVisionTasks(WASM_URL);
    landmarker = await HandLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
      runningMode: "VIDEO",
      numHands: 2,
      minHandDetectionConfidence: 0.3,
      minHandPresenceConfidence: 0.3,
      minTrackingConfidence: 0.3,
    });

    statusText.textContent = "Requesting camera…";
    // Lucy 2.5 expects 1280x720 @ 30fps landscape input.
    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        frameRate: { ideal: 30 },
        facingMode: "user",
      },
      audio: false,
    });
    cameraStream = stream;
  }
  video.srcObject = stream;
  await new Promise((res) => (video.onloadedmetadata = res));
  await video.play();

  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;

  statusEl.classList.add("hidden");
  if (apiKey && !DEMO) connectLucy();
  else setPill("local", "LOCAL FX");
  requestAnimationFrame(loop);
}

// Draw a (mirrored) source onto any 2d context, filling w x h.
function drawMirrored(c, w, h, src = video) {
  c.save();
  c.translate(w, 0);
  c.scale(-1, 1);
  c.drawImage(src, 0, 0, w, h);
  c.restore();
}

function toPixel(lm) {
  // Mirror x so coordinates match the mirrored canvas.
  return { x: (1 - lm.x) * canvas.width, y: lm.y * canvas.height };
}

function dist(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function lerpPt(a, b, t) {
  return { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t };
}

// Given landmark sets for exactly two hands, return the 4 frame corners in
// ANATOMICAL order: [left.index, right.index, right.thumb, left.thumb]
// ("left"/"right" = on-screen wrist position). Each corner belongs to a
// specific finger, so the edge cycle is honest geometry: two upright "L"s
// trace a rectangle, and flipping one hand's fingers makes the edges cross
// into a bowtie of two triangles — and uncrossing recovers by itself, since
// nothing about the ordering is stateful.
function computeQuad(hands) {
  const info = hands.map((lm) => ({
    index: toPixel(lm[INDEX_TIP]),
    thumb: toPixel(lm[THUMB_TIP]),
    wristX: toPixel(lm[WRIST]).x,
    // Hand size from wrist -> middle knuckle: stable regardless of which way
    // the fingers point (unlike finger-based measures, which foreshorten).
    scale: dist(toPixel(lm[WRIST]), toPixel(lm[MIDDLE_MCP])) + 1,
  }));
  // Require thumb and index spread apart (an open "L"). Hysteresis: easy to
  // keep once active, so rotating/foreshortening fingers doesn't drop it.
  const needed = frameActive ? 0.2 : 0.75;
  for (const hd of info) {
    if (dist(hd.thumb, hd.index) < hd.scale * needed) return null;
  }
  info.sort((a, b) => a.wristX - b.wristX);
  const [A, B] = info;
  // Standard gesture holds both index fingers up and thumbs down, so this
  // cycle traces a rectangle; flipping one hand crosses it into a bowtie.
  const pts = [A.index, B.index, B.thumb, A.thumb];
  // Degenerate-frame gate on the spanned extent (angle-sorted area) — the
  // traced area is near zero for a legitimate crossed (bowtie) frame.
  const cx = pts.reduce((s, p) => s + p.x, 0) / 4;
  const cy = pts.reduce((s, p) => s + p.y, 0) / 4;
  const hull = [...pts].sort(
    (a, b) => Math.atan2(a.y - cy, a.x - cx) - Math.atan2(b.y - cy, b.x - cx)
  );
  const minArea = frameActive ? 0.0005 : 0.005;
  if (polygonArea(hull) < canvas.width * canvas.height * minArea) return null;
  return pts;
}

function polygonArea(pts) {
  let a = 0;
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i];
    const q = pts[(i + 1) % pts.length];
    a += p.x * q.y - q.x * p.y;
  }
  return Math.abs(a / 2);
}

function quadPath(c, q) {
  c.beginPath();
  c.moveTo(q[0].x, q[0].y);
  for (let i = 1; i < 4; i++) c.lineTo(q[i].x, q[i].y);
  c.closePath();
}

function quadBounds(q) {
  const xs = q.map((p) => p.x);
  const ys = q.map((p) => p.y);
  return {
    x: Math.min(...xs),
    y: Math.min(...ys),
    width: Math.max(...xs) - Math.min(...xs),
    height: Math.max(...ys) - Math.min(...ys),
  };
}

function fillEffectWash(w, h, colors, alpha = 0.2) {
  const gradient = ctx.createLinearGradient(0, 0, w, h);
  gradient.addColorStop(0, colors[0]);
  gradient.addColorStop(1, colors[1]);
  ctx.save();
  ctx.globalAlpha *= alpha;
  ctx.globalCompositeOperation = "screen";
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, w, h);
  ctx.restore();
}

function drawSparkle(x, y, radius, rotation, color) {
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(rotation);
  ctx.beginPath();
  for (let i = 0; i < 8; i++) {
    const r = i % 2 === 0 ? radius : radius * 0.2;
    const a = (Math.PI * i) / 4;
    ctx.lineTo(Math.cos(a) * r, Math.sin(a) * r);
  }
  ctx.closePath();
  ctx.fillStyle = color;
  ctx.shadowColor = color;
  ctx.shadowBlur = radius;
  ctx.fill();
  ctx.restore();
}

function drawHeart(x, y, size, color) {
  ctx.save();
  ctx.translate(x, y);
  ctx.scale(size, size);
  ctx.beginPath();
  ctx.moveTo(0, 0.32);
  ctx.bezierCurveTo(-0.62, -0.08, -0.5, -0.66, 0, -0.3);
  ctx.bezierCurveTo(0.5, -0.66, 0.62, -0.08, 0, 0.32);
  ctx.fillStyle = color;
  ctx.shadowColor = color;
  ctx.shadowBlur = 0.5;
  ctx.fill();
  ctx.restore();
}

function drawCuteParticles(q, t, hearts = false) {
  const b = quadBounds(q);
  const palette = EFFECT_PALETTES[effect];
  ctx.save();
  ctx.globalCompositeOperation = "screen";
  LOCAL_PARTICLES.forEach((p, i) => {
    const drift = ((p.v - t * p.speed) % 1 + 1) % 1;
    const x = b.x + p.u * b.width + Math.sin(t + p.phase) * 9;
    const y = b.y + drift * b.height;
    const pulse = 0.65 + Math.sin(t * 3 + p.phase) * 0.25;
    ctx.globalAlpha = presence * pulse;
    if (hearts && i % 3 === 0) {
      drawHeart(x, y, p.size * 0.8, palette[i % 2]);
    } else {
      drawSparkle(x, y, p.size, t + p.phase, i % 2 ? "#fff5c2" : palette[0]);
    }
  });
  ctx.restore();
}

function drawPixelated(w, h) {
  const scale = Math.max(7, Math.round(w / 110));
  const pw = Math.max(80, Math.round(w / scale));
  const ph = Math.max(45, Math.round(h / scale));
  if (pixelCanvas.width !== pw || pixelCanvas.height !== ph) {
    pixelCanvas.width = pw;
    pixelCanvas.height = ph;
  }
  pixelCtx.imageSmoothingEnabled = true;
  pixelCtx.clearRect(0, 0, pw, ph);
  drawMirrored(pixelCtx, pw, ph);
  ctx.save();
  ctx.imageSmoothingEnabled = false;
  ctx.filter = "saturate(1.45) contrast(1.15)";
  ctx.drawImage(pixelCanvas, 0, 0, w, h);
  ctx.restore();
}

function preparePixelFrame(w, h, targetWidth = 256, filter = "none") {
  const pw = Math.min(targetWidth, w);
  const ph = Math.max(1, Math.round((pw * h) / w));
  if (pixelCanvas.width !== pw || pixelCanvas.height !== ph) {
    pixelCanvas.width = pw;
    pixelCanvas.height = ph;
  }
  pixelCtx.save();
  pixelCtx.clearRect(0, 0, pw, ph);
  pixelCtx.filter = filter;
  drawMirrored(pixelCtx, pw, ph);
  pixelCtx.restore();
  return { pw, ph };
}

function drawPixelStyle(style, w, h) {
  const inputFilter =
    style === "watercolor" ? "blur(1.4px) saturate(0.82) brightness(1.08)" : "none";
  const { pw, ph } = preparePixelFrame(w, h, 256, inputFilter);
  const image = pixelCtx.getImageData(0, 0, pw, ph);
  const data = image.data;
  const source = new Uint8ClampedArray(data);
  const luma = (index) =>
    source[index] * 0.299 + source[index + 1] * 0.587 + source[index + 2] * 0.114;

  for (let y = 0; y < ph; y++) {
    for (let x = 0; x < pw; x++) {
      const i = (y * pw + x) * 4;
      const right = (y * pw + Math.min(pw - 1, x + 1)) * 4;
      const down = (Math.min(ph - 1, y + 1) * pw + x) * 4;
      const here = luma(i);
      const gx = Math.abs(here - luma(right));
      const gy = Math.abs(here - luma(down));
      const edge = gx + gy;

      if (style === "anime") {
        if (edge > 42) {
          data[i] = 20;
          data[i + 1] = 24;
          data[i + 2] = 38;
        } else {
          const average = (source[i] + source[i + 1] + source[i + 2]) / 3;
          const step = 48;
          data[i] = Math.round((average + (source[i] - average) * 1.45) / step) * step;
          data[i + 1] =
            Math.round((average + (source[i + 1] - average) * 1.45) / step) * step;
          data[i + 2] =
            Math.round((average + (source[i + 2] - average) * 1.45) / step) * step;
        }
      } else if (style === "cyberpunk") {
        const glow = Math.min(255, edge * 4.2);
        const base = Math.min(30, here * 0.1);
        data[i] = base + glow * (gy >= gx ? 1 : 0.28);
        data[i + 1] = base + glow * 0.82;
        data[i + 2] = base + glow * (gx > gy ? 1 : 0.52);
      } else {
        const grain = ((x * 17 + y * 29) % 13) - 6;
        const step = 26;
        data[i] = Math.round((source[i] * 0.72 + 255 * 0.28 + grain) / step) * step;
        data[i + 1] =
          Math.round((source[i + 1] * 0.72 + 255 * 0.28 + grain) / step) * step;
        data[i + 2] =
          Math.round((source[i + 2] * 0.72 + 255 * 0.28 + grain) / step) * step;
      }
    }
  }

  pixelCtx.putImageData(image, 0, 0);
  ctx.save();
  ctx.imageSmoothingEnabled = true;
  if (style === "cyberpunk") {
    ctx.globalCompositeOperation = "screen";
    ctx.globalAlpha *= 0.62;
    ctx.filter = "blur(5px) saturate(1.6)";
    ctx.drawImage(pixelCanvas, 0, 0, w, h);
    ctx.globalAlpha = presence;
    ctx.filter = "none";
  }
  ctx.drawImage(pixelCanvas, 0, 0, w, h);
  ctx.restore();
}

function drawPrismSlices(w, h, t) {
  const { pw, ph } = preparePixelFrame(w, h, 384, "saturate(1.55) contrast(1.06)");
  const slices = 22;
  const sourceSlice = ph / slices;
  const destinationSlice = h / slices;
  ctx.save();
  for (let i = 0; i < slices; i++) {
    const offset = Math.sin(t * 2.4 + i * 0.72) * 13;
    ctx.drawImage(
      pixelCanvas,
      0,
      i * sourceSlice,
      pw,
      sourceSlice + 1,
      offset,
      i * destinationSlice,
      w,
      destinationSlice + 2
    );
  }
  ctx.globalCompositeOperation = "screen";
  ctx.globalAlpha *= 0.22;
  ctx.filter = `hue-rotate(${Math.round((t * 65) % 360)}deg)`;
  ctx.drawImage(pixelCanvas, -8, 0, w, h);
  ctx.drawImage(pixelCanvas, 8, 0, w, h);
  ctx.restore();
}

function drawLocalEffect(q, w, h) {
  const t = performance.now() / 1000;
  const palette = EFFECT_PALETTES[effect];

  switch (effect) {
    case "anime":
      drawPixelStyle("anime", w, h);
      ctx.save();
      ctx.globalAlpha *= 0.18;
      ctx.globalCompositeOperation = "multiply";
      ctx.fillStyle = halftonePattern;
      ctx.fillRect(0, 0, w, h);
      ctx.restore();
      fillEffectWash(w, h, palette, 0.1);
      drawCuteParticles(q, t);
      break;
    case "cyberpunk":
      drawPixelStyle("cyberpunk", w, h);
      fillEffectWash(w, h, palette, 0.16);
      ctx.save();
      ctx.globalAlpha *= 0.42;
      ctx.fillStyle = scanlinePattern;
      ctx.fillRect(0, 0, w, h);
      ctx.restore();
      drawCuteParticles(q, t);
      break;
    case "watercolor":
      drawPixelStyle("watercolor", w, h);
      fillEffectWash(w, h, palette, 0.12);
      ctx.save();
      ctx.globalAlpha *= 0.58;
      ctx.globalCompositeOperation = "multiply";
      ctx.fillStyle = paperPattern;
      ctx.fillRect(0, 0, w, h);
      ctx.restore();
      drawCuteParticles(q, t);
      break;
    case "lego":
      drawPixelated(w, h);
      fillEffectWash(w, h, palette, 0.12);
      ctx.save();
      ctx.globalAlpha *= 0.4;
      ctx.globalCompositeOperation = "multiply";
      ctx.fillStyle = brickPattern;
      ctx.fillRect(0, 0, w, h);
      ctx.restore();
      break;
    case "custom":
      drawPrismSlices(w, h, t);
      fillEffectWash(w, h, palette, 0.2);
      drawCuteParticles(q, t, true);
      break;
    case "movie3d":
    default:
      ctx.filter = "saturate(1.45) contrast(1.08) brightness(1.08)";
      drawMirrored(ctx, w, h);
      ctx.filter = "none";
      fillEffectWash(w, h, palette, 0.2);
      drawCuteParticles(q, t, true);
      break;
  }
}

function applyEffect(q) {
  const w = canvas.width;
  const h = canvas.height;
  ctx.save();
  quadPath(ctx, q);
  ctx.clip();
  ctx.globalAlpha = presence;

  if (lucyLive && lucyVid.readyState >= 2) {
    // The live AI stream is a full-frame transform of the same camera feed —
    // draw it mirrored and screen-aligned so the finger frame is a window
    // into the AI world, staying registered as hands move.
    drawMirrored(ctx, w, h, lucyVid);
  } else {
    // Keyless mode: animated Canvas effects, with no remote inference or cost.
    drawLocalEffect(q, w, h);
  }

  ctx.restore();
  ctx.globalAlpha = 1;
}

function drawFrameOutline(q) {
  const t = performance.now() / 1000;
  const palette = EFFECT_PALETTES[effect];
  const outline = ctx.createLinearGradient(q[0].x, q[0].y, q[2].x, q[2].y);
  outline.addColorStop(0, palette[0]);
  outline.addColorStop(0.5, "#ffffff");
  outline.addColorStop(1, palette[1]);
  ctx.save();
  ctx.globalAlpha = presence;

  quadPath(ctx, q);
  ctx.setLineDash([10, 8]);
  // Marching ants: slide the dash pattern along the outline.
  ctx.lineDashOffset = -t * 40;
  ctx.lineWidth = 2;
  ctx.strokeStyle = outline;
  ctx.shadowColor = palette[0];
  ctx.shadowBlur = 9;
  ctx.stroke();

  ctx.setLineDash([]);
  ctx.lineDashOffset = 0;
  ctx.shadowBlur = 0;
  q.forEach((p, i) => {
    const r = 7 + Math.sin(t * 3 + i * 1.5) * 1.5;
    // Soft expanding halo behind each corner dot.
    const halo = (t * 0.8 + i * 0.25) % 1;
    ctx.beginPath();
    ctx.arc(p.x, p.y, r + halo * 14, 0, Math.PI * 2);
    ctx.strokeStyle = `rgba(255,255,255,${0.5 * (1 - halo) * presence})`;
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
    ctx.fillStyle = i % 2 ? palette[1] : palette[0];
    ctx.fill();
    ctx.beginPath();
    ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(0,0,0,0.25)";
    ctx.lineWidth = 1.5;
    ctx.stroke();
  });
  ctx.restore();
}

function loop() {
  const w = canvas.width;
  const h = canvas.height;

  // Base layer: mirrored camera feed.
  drawMirrored(ctx, w, h);

  // Run detection once per new video frame.
  if (DEMO) {
    lastResults = { landmarks: fakeHands(performance.now() / 1000) };
  } else if (video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    lastResults = landmarker.detectForVideo(video, performance.now());
  }

  let targetQuad = null;
  if (lastResults && lastResults.landmarks && lastResults.landmarks.length === 2) {
    targetQuad = computeQuad(lastResults.landmarks);
  }

  if (targetQuad) {
    if (!corners) {
      lostFrames = 0;
      frameActive = true;
      jumpFrames = 0;
      corners = targetQuad;
      presence = Math.min(1, presence + 0.12);
    } else {
      const moved =
        targetQuad.reduce((s, p, i) => s + dist(p, corners[i]), 0) / 4;
      // Only quads that genuinely teleport (≥30% of the screen in one frame,
      // beyond any real hand motion) are treated as suspect mis-detections.
      if (moved > canvas.width * 0.3 && ++jumpFrames < JUMP_CONFIRM_FRAMES) {
        if (++lostFrames > MAX_LOST_FRAMES) {
          presence = Math.max(0, presence - 0.05);
        }
      } else {
        lostFrames = 0;
        frameActive = true;
        jumpFrames = 0;
        // Velocity-adaptive smoothing: damp pixel jitter when nearly still,
        // follow at high gain the moment the hands genuinely move.
        const alpha = Math.min(
          0.85,
          Math.max(0.35, moved / (canvas.width * 0.05))
        );
        corners = corners.map((c, i) => lerpPt(c, targetQuad[i], alpha));
        presence = Math.min(1, presence + 0.12);
      }
    }
  } else if (corners && ++lostFrames <= MAX_LOST_FRAMES) {
    // Brief tracking dropout: hold the last quad instead of fading.
    presence = Math.min(1, presence + 0.12);
  } else {
    presence = Math.max(0, presence - 0.05);
    if (presence === 0) {
      corners = null;
      frameActive = false;
      jumpFrames = 0;
    }
  }

  if (corners && presence > 0.01) {
    applyEffect(corners);
    drawFrameOutline(corners);
  }

  hintEl.classList.toggle("hidden", presence > 0.5);

  requestAnimationFrame(loop);
}

// ---- Demo mode helpers ----

function makeDemoStream() {
  const demo = document.createElement("canvas");
  demo.width = 1280;
  demo.height = 720;
  const d = demo.getContext("2d");
  function paint() {
    const t = performance.now() / 1000;
    const g = d.createLinearGradient(0, 0, demo.width, demo.height);
    g.addColorStop(0, "#1c2a4a");
    g.addColorStop(1, "#3a1c4a");
    d.fillStyle = g;
    d.fillRect(0, 0, demo.width, demo.height);
    for (let i = 0; i < 6; i++) {
      const x = demo.width * (0.15 + 0.14 * i) + Math.sin(t * 0.8 + i) * 60;
      const y = demo.height * 0.5 + Math.cos(t * 0.6 + i * 1.7) * 160;
      d.beginPath();
      d.arc(x, y, 50 + 18 * Math.sin(t + i), 0, Math.PI * 2);
      d.fillStyle = `hsl(${(i * 60 + t * 30) % 360}, 75%, 62%)`;
      d.fill();
    }
    d.fillStyle = "rgba(255,255,255,0.9)";
    d.font = "bold 56px sans-serif";
    d.textAlign = "center";
    // Draw mirrored so it reads correctly after the canvas flips it back.
    d.save();
    d.translate(demo.width, 0);
    d.scale(-1, 1);
    d.fillText("DEMO FEED", demo.width / 2, demo.height / 2);
    d.restore();
    requestAnimationFrame(paint);
  }
  paint();
  return demo.captureStream(30);
}

function fakeHand(indexTip, thumbTip, indexMcp) {
  const lm = Array.from({ length: 21 }, () => ({ ...indexMcp, z: 0 }));
  lm[INDEX_TIP] = { ...indexTip, z: 0 };
  lm[THUMB_TIP] = { ...thumbTip, z: 0 };
  lm[INDEX_MCP] = { ...indexMcp, z: 0 };
  return lm;
}

function fakeHands(t) {
  const ox = Math.sin(t * 0.9) * 0.02;
  const oy = Math.cos(t * 0.7) * 0.02;
  return [
    fakeHand(
      { x: 0.74 + ox, y: 0.26 + oy },
      { x: 0.8 + ox, y: 0.56 + oy },
      { x: 0.75 + ox, y: 0.4 + oy }
    ),
    fakeHand(
      { x: 0.26 - ox, y: 0.28 - oy },
      { x: 0.2 - ox, y: 0.58 - oy },
      { x: 0.25 - ox, y: 0.44 - oy }
    ),
  ];
}

init().catch((err) => {
  console.error(err);
  statusEl.classList.remove("hidden");
  statusEl.querySelector(".spinner")?.remove();
  statusText.textContent =
    err.name === "NotAllowedError"
      ? "Camera permission was denied. Allow camera access and reload."
      : `Failed to start: ${err.message}`;
});
