function probeWebGL2() {
  const canvas = document.createElement("canvas");
  const gl = canvas.getContext("webgl2", {
    alpha: false,
    antialias: false,
    depth: false,
    stencil: false,
  });
  if (!gl) return { available: false, maxTextureSize: 0 };

  const result = {
    available: true,
    maxTextureSize: gl.getParameter(gl.MAX_TEXTURE_SIZE),
  };
  gl.getExtension("WEBGL_lose_context")?.loseContext();
  return result;
}

function percentile(values, ratio) {
  if (!values.length) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * ratio))];
}

export function createRendererDiagnostics(element, options = {}) {
  const capability = probeWebGL2();
  const frameTimes = [];
  let visible = !!options.visible;
  let previousTimestamp = null;
  let lastPaint = 0;

  function setVisible(next) {
    visible = next;
    element.classList.toggle("visible", visible);
    element.setAttribute("aria-hidden", String(!visible));
  }

  function toggle() {
    setVisible(!visible);
  }

  window.addEventListener("keydown", (event) => {
    const target = event.target;
    if (target instanceof Element && target.matches("input, textarea, [contenteditable]")) {
      return;
    }
    if (event.key.toLowerCase() === "d") toggle();
  });

  function sample(timestamp, state) {
    if (previousTimestamp !== null) {
      const elapsed = timestamp - previousTimestamp;
      if (elapsed > 0 && elapsed < 1000) {
        frameTimes.push(elapsed);
        if (frameTimes.length > 120) frameTimes.shift();
      }
    }
    previousTimestamp = timestamp;

    if (!visible || timestamp - lastPaint < 400) return;
    lastPaint = timestamp;

    const average = frameTimes.length
      ? frameTimes.reduce((sum, value) => sum + value, 0) / frameTimes.length
      : 0;
    const fps = average ? 1000 / average : 0;
    const p95 = percentile(frameTimes, 0.95);
    const input = state.inputWidth && state.inputHeight
      ? `${state.inputWidth}x${state.inputHeight}`
      : "waiting";
    const output = state.renderWidth && state.renderHeight
      ? `${state.renderWidth}x${state.renderHeight}`
      : "waiting";

    element.textContent = [
      `SOURCE    ${state.source}`,
      `EFFECT    ${state.effect}`,
      `PATH      ${state.renderer}`,
      `WEBGL2    ${capability.available ? "YES" : "NO"}`,
      `INPUT     ${input}`,
      `CAMERA    ${state.inputFps ? `${state.inputFps.toFixed(1)} fps` : "unknown"}`,
      `OUTPUT    ${output}`,
      `PRESENT   ${fps.toFixed(1)} fps`,
      `PACING    ${average.toFixed(1)} ms avg / ${p95.toFixed(1)} ms p95`,
      capability.available ? `MAX TEX   ${capability.maxTextureSize}` : "MAX TEX   n/a",
      "",
      "D TO HIDE",
    ].join("\n");
  }

  setVisible(visible);
  return { capability, sample, setVisible, toggle };
}
