# Local WebGL Effects Roadmap

## Product claim

Finger Frame should demonstrate what a browser can render locally in real time:

> No generation model, API, or cloud GPU. Camera pixels stay on the device;
> WebGL shaders and local gesture tracking create the experience.

Lucy remains available as an optional visual comparison. The local renderer is
not intended to reproduce arbitrary prompt-based editing. It should win on
response time, exact geometry, determinism, interactivity, privacy, and cost.

## Quality bar

A hero effect must satisfy all of the following:

- It cannot be mistaken for a CSS filter or simple color grade.
- The gesture changes the simulated world, not only the clipping mask.
- Motion remains temporally stable instead of crawling or flickering.
- The result is pixel-locked to the camera whenever the design calls for it.
- It runs without a remote inference call.
- It records consistently and degrades gracefully on weaker GPUs.

## Target architecture

```text
camera video
    |
    v
direct GPU texture upload
    |
    v
analysis passes -----> temporal history
    |                       |
    v                       v
material / simulation passes (ping-pong framebuffers)
    |
    v
finger-frame portal mask + outlines
    |
    v
visible WebGL2 canvas
```

The existing Canvas/WebGL1 renderer remains the compatibility fallback until
the WebGL2 path has equivalent camera, tracking, demo, Lucy, and recording
behavior.

## Delivery slices

Each slice should land as its own verified commit.

### 1. Renderer diagnostics

Add a toggleable local HUD showing:

- WebGL2 availability and selected renderer path
- Camera and render resolution
- rolling frames per second and frame time
- active local effect
- local versus Lucy source

Acceptance:

- Works in camera and `?demo` modes.
- Adds no renderer behavior changes.
- Reports WebGL2 honestly and remains usable when it is unavailable.
- Can be toggled with the `D` key and a query parameter.

### 2. WebGL2 core

Introduce small modules for:

- context and capability management
- shader compilation with actionable errors
- fullscreen geometry
- textures and framebuffer render targets
- render-pass execution
- resize and context-loss recovery

Acceptance:

- A two-pass test composition renders in `?demo` mode.
- Render targets resize without leaking GPU resources.
- A failed WebGL2 initialization falls back to the current renderer.

### 3. GPU compositor

Move the camera, portal mask, selected effect, and outline composition onto one
visible WebGL2 canvas. Keep MediaPipe tracking and Lucy session management
outside the renderer.

Acceptance:

- Remove the camera -> full-size 2D canvas -> WebGL upload from the fast path.
- Camera, local effects, Lucy, crossed-hand bowties, dropout hold, and demo mode
  remain functional.
- The output remains registered to the original camera frame.

### 4. Temporal render state

Add ping-pong history textures and standardized gesture inputs:

- frame velocity and acceleration
- direction and rotation
- portal area and aspect ratio
- gesture presence and dropout state
- previous color/material state

Acceptance:

- History resets safely on resize, source change, and effect change.
- Effects can accumulate state without smearing indefinitely.
- Stationary scenes converge rather than shimmer.

### 5. Paper Theater

Build the first flagship multipass effect:

1. edge-aware abstraction
2. temporally stable cardstock regions
3. boundary distance field
4. paper thickness, edge light, and contact shadows
5. several inferred depth planes
6. gesture-driven parallax
7. edge curl, lift, and fragment response to acceleration

Acceptance:

- Reads as a physical layered diorama at a glance.
- Broad regions remain stable during normal camera motion.
- Hand movement produces visible depth and material response.
- No checkerboard texture, edge crawling, or full-frame flicker.

### 6. Liquid Portal

Use the same renderer for a true simulation effect:

- velocity and pressure buffers
- hand-motion force injection
- camera refraction through the flow field
- glass, chrome, ink, and lava material variants
- settling motion after the hands stop

This validates that the engine is broader than one authored aesthetic.

### 7. Temporal Shatter

Add persistent fragments carrying previous camera frames, crystalline fracture,
datamosh feedback, and gesture-driven destruction/reassembly.

### 8. Launch surface

- Make local mode the default story.
- Add live recording and download.
- Present Lucy as an optional generative comparison.
- Document that rendering is local and no camera frames leave the browser in
  local mode.
- Publish representative recordings and GPU/browser compatibility notes.

## Performance targets

These are targets, not claims, until measured on named hardware:

- Desktop: 1920x1080 display with 60 FPS presentation where practical.
- Mobile/weak GPU: adaptive internal resolution with at least 30 FPS.
- No synchronous GPU readback in the render loop.
- No unbounded texture, framebuffer, canvas, or event-listener growth.
- Effect switches settle within two presented frames.

Use GPU timer queries where supported and CPU frame timing everywhere. Record
the browser, OS, GPU, input size, internal render size, average FPS, p95 frame
time, and active effect for any published benchmark.

## Commit discipline

- One architectural capability or hero-effect stage per commit.
- Preserve a working demo at every commit.
- Run JavaScript syntax checks and `git diff --check` for every slice.
- Visually inspect `live.html?demo` and the real camera path for renderer work.
- Commit only after the fallback path and WebGL error log are clean.
