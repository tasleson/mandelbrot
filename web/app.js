import { GPURenderer, COLOR_MODE_LINEAR, COLOR_MODE_LOG, LOG_SCALE_PER_PAL_SCALE } from './gpu.js';
import { PALETTES, buildPaletteLUT } from './palettes.js';

// Feigenbaum constant: required iterations double every DELTA of zoom.
const FEIGENBAUM_DELTA = 4.669201609102990671853203820466;
const LOG2_FEIGENBAUM_DELTA = Math.log2(FEIGENBAUM_DELTA);

const PRESETS = [
  { name: 'Overview', re: '-0.5', im: '0.0', zoom10: 0, maxIter: 300 },
  { name: 'Seahorse Valley', re: '-0.7436438870371587', im: '0.13182590420531197', zoom10: 4, maxIter: 800 },
  { name: 'Spiral Galaxy', re: '-0.743643887037158704752191506114774', im: '0.131825904205311970493132056385139', zoom10: 14, maxIter: 10000 },
  { name: 'Deep Minibrot', re: '-0.7435325866678088161953952520898631303211', im: '0.1318751009180560726655536276089450019993', zoom10: 30, maxIter: 2500 },
  { name: 'Ultra-Deep Dendrite', re: '-0.743532586667808816195395252089949288386751957237179427730076004251253409153', im: '0.131875100918056072665553627608858351569363909786560930104248702548369210661', zoom10: 65, maxIter: 4200 },
  { name: 'Extreme Perturbation (10^160)', re: '-0.74353258666780881619539525208994928838675195723717942773007600425313840503535702514444399306971609419786738964627652275142349530986181639389368395691314178587696464790753', im: '0.13187510091805607266555362760885835156936390978656093010424870254810803799721605356247641529599252164800393053461388422261493787489197080898426529628378693615810173546951', zoom10: 160, maxIter: 8500 },
  {
    name: 'Feigenbaum Self-Similarity',
    re: '-1.4002',
    im: '0.0',
    zoom10: Math.log10(875),
    maxIter: 800,
    autoZoom: {
      cInf: '-1.40115518909205060045071248315727298556665490935601387898617420874936',
      d0: 0.0009551890920506,
      baseZoomLog2: Math.log2(875),
      zoomRateLog2: 0.85,
      loopPeriods: 2,
      baseMaxIter: 600,
    },
  },
];

const gpuCanvas = document.getElementById('gpu-canvas');
const cpuCanvas = document.getElementById('cpu-canvas');
const cpuCtx = cpuCanvas.getContext('2d', { willReadFrequently: false });
const viewport = document.getElementById('viewport');

const statBackend = document.getElementById('stat-backend');
const statRenderer = document.getElementById('stat-renderer');
const statHw = document.getElementById('stat-hw');
const statZoom = document.getElementById('stat-zoom');
const statPrec = document.getElementById('stat-prec');
const statTime = document.getElementById('stat-time');
const progressWrap = document.getElementById('progress-wrap');
const progressFill = document.getElementById('progress-fill');

const backendSelect = document.getElementById('backend-select');
const paletteSelect = document.getElementById('palette-select');
const iterSlider = document.getElementById('iter-slider');
const iterVal = document.getElementById('iter-val');
const autoIterCheck = document.getElementById('auto-iter');
const palScaleSlider = document.getElementById('pal-scale');
const presetSelect = document.getElementById('preset-select');
const coordBox = document.getElementById('coord-box');

let wasmModule = null;
let mainWasm = null;
let gpuRenderer = null;
let gpuBackend = 'none';
let workers = [];
let simdSupported = false;
const numWorkers = Math.max(1, navigator.hardwareConcurrency || 4);
const useSAB = typeof SharedArrayBuffer !== 'undefined' && crossOriginIsolated;

// View state
let width = window.innerWidth;
let height = window.innerHeight;
let dpr = Math.min(window.devicePixelRatio || 1, 2);
let zoomLog2 = 0; // zoom = 2^zoomLog2
let maxIter = 500;
let paletteId = 0;
let palScale = 0.02;
let palOffset = 0.0;
let colorMode = COLOR_MODE_LINEAR;
let palLUT = buildPaletteLUT(0);

// Job / render tracking
let currentJobId = 0;
let renderTimer = null;
let lastCpuFloatBuf = null;
let sabOut = null;
let sabCtrl = null;
let autoZoomRaf = null;
let autoZoomActive = false;
// Bumped on every start/stop so a frame still awaiting startRender() can't revive an old loop.
let autoZoomGen = 0;

// Switching modes resets the palette offset (log mode re-derives it per frame).
function setColorMode(mode) {
  colorMode = mode;
  palOffset = 0.0;
}

function stopAutoZoom() {
  autoZoomActive = false;
  autoZoomGen++;
  if (autoZoomRaf !== null) {
    cancelAnimationFrame(autoZoomRaf);
    autoZoomRaf = null;
  }
}

function startFeigenbaumAutoZoom(cfg) {
  stopAutoZoom();
  autoZoomActive = true;
  const gen = ++autoZoomGen;
  const d0Log2 = Math.log2(cfg.d0);
  const loopLog2 = cfg.loopPeriods * LOG2_FEIGENBAUM_DELTA;
  let lastNow = null;
  let rendering = false;

  const stepFrame = async (now) => {
    if (!autoZoomActive || gen !== autoZoomGen) return;
    if (lastNow === null) lastNow = now;
    const dt = Math.min(0.05, Math.max(0, (now - lastNow) / 1000));
    lastNow = now;

    if (!rendering) {
      rendering = true;
      zoomLog2 += dt * cfg.zoomRateLog2;
      // Asymptotic self-similarity: wrap by whole periods so the view loops.
      if (zoomLog2 - cfg.baseZoomLog2 >= loopLog2) zoomLog2 -= loopLog2;
      const phase = zoomLog2 - cfg.baseZoomLog2;
      const deltaLog2 = d0Log2 - phase;
      const dE = Math.floor(deltaLog2) + 1;
      const dM = Math.pow(2, deltaLog2 - dE);

      const limbs = getLimbs();
      writeCenterDecimal(cfg.cInf, '0.0', limbs);
      mainWasm.pan_center(dM, dE, 0, 0, limbs);

      updateCoordDisplay();
      if (colorMode === COLOR_MODE_LOG) {
        // Cancel the per-period doubling of iteration counts so colors stay put.
        palOffset = -palScale * LOG_SCALE_PER_PAL_SCALE * (phase / LOG2_FEIGENBAUM_DELTA);
      }
      if (autoIterCheck.checked) {
        maxIter = Math.round(cfg.baseMaxIter * Math.pow(2, phase / LOG2_FEIGENBAUM_DELTA));
        iterSlider.value = Math.min(Number(iterSlider.max), maxIter);
        iterVal.textContent = maxIter;
      }
      await startRender();
      rendering = false;
    }

    if (autoZoomActive && gen === autoZoomGen) {
      autoZoomRaf = requestAnimationFrame(stepFrame);
    }
  };

  autoZoomRaf = requestAnimationFrame(stepFrame);
}

function getLimbs() {
  return Math.max(4, Math.ceil((zoomLog2 + 128) / 64) + 1);
}

function getZoom10() {
  return zoomLog2 * Math.LOG10E * Math.LN2;
}

function getStepFloatexp(w = width) {
  // Base span at zoomLog2=0 is 3.5 across `w` pixels
  const log2Step = Math.log2(3.5 / w) - zoomLog2;
  const e = Math.floor(log2Step) + 1;
  const m = Math.pow(2, log2Step - e); // in [0.5, 1.0)
  return { m, e, f64: m * Math.pow(2, e) };
}

// Rust owns the string scratch buffer (io_reserve/io_ptr). Views over
// wasm.memory.buffer are built right after each call, never cached, because any
// call may grow memory and detach the old buffer.
const TEXT_ENCODER = new TextEncoder();
const TEXT_DECODER = new TextDecoder();

// Low-level: set the wasm center without touching the display.
function writeCenterDecimal(reStr, imStr, limbs = getLimbs()) {
  const reB = TEXT_ENCODER.encode(reStr);
  const imB = TEXT_ENCODER.encode(imStr);
  const ptr = mainWasm.io_reserve(reB.length + imB.length);
  const mem = new Uint8Array(mainWasm.memory.buffer, ptr, reB.length + imB.length);
  mem.set(reB, 0);
  mem.set(imB, reB.length);
  if (mainWasm.set_center_decimal(reB.length, imB.length, limbs) !== 1) {
    throw new Error(`set_center_decimal rejected input (re ${reB.length} bytes, im ${imB.length} bytes): invalid UTF-8 or length out of range`);
  }
}

function setCenterDecimal(reStr, imStr) {
  try {
    writeCenterDecimal(reStr, imStr);
  } catch (err) {
    console.error('Failed to set center:', err);
    return;
  }
  updateCoordDisplay();
}

function getCenterDecimal(isIm, digits) {
  const len = mainWasm.get_center_decimal(isIm ? 1 : 0, digits);
  const ptr = mainWasm.io_ptr();
  return TEXT_DECODER.decode(new Uint8Array(mainWasm.memory.buffer, ptr, len));
}

function updateCoordDisplay() {
  if (!mainWasm) return;
  const digits = Math.min(200, Math.max(18, Math.ceil(getZoom10()) + 8));
  const re = getCenterDecimal(false, digits);
  const im = getCenterDecimal(true, digits);
  coordBox.value = `${re}\n${im}`;
}

function updateAutoIter() {
  if (!autoIterCheck.checked) return;
  const z10 = Math.max(0, getZoom10());
  maxIter = Math.min(20000, Math.round(350 + z10 * 55));
  iterSlider.value = maxIter;
  iterVal.textContent = maxIter;
}

function formatZoom(z10) {
  if (z10 < 4) return Math.pow(10, z10).toFixed(2) + '×';
  const exp = Math.floor(z10);
  const mant = Math.pow(10, z10 - exp).toFixed(2);
  return `${mant}e${exp}`;
}

function resizeCanvases() {
  dpr = Math.min(window.devicePixelRatio || 1, 2);
  width = Math.max(64, Math.floor(window.innerWidth * dpr));
  height = Math.max(64, Math.floor(window.innerHeight * dpr));
  gpuCanvas.width = width;
  gpuCanvas.height = height;
  cpuCanvas.width = width;
  cpuCanvas.height = height;
  scheduleRender(16);
}

function choosePipeline() {
  const pref = backendSelect.value;
  const z10 = getZoom10();

  if (pref === 'gpu' && gpuBackend !== 'none') {
    if (z10 < 3.5) {
      return {
        target: 'gpu',
        mode: 0,
        label: `${gpuBackend.toUpperCase()} (f32/df64)`,
        renderer: `GPU (${gpuBackend.toUpperCase()})`,
      };
    }
    if (z10 < 33) {
      return {
        target: 'gpu',
        mode: 1,
        label: `${gpuBackend.toUpperCase()} + WASM Ref`,
        renderer: `GPU Perturbation (${gpuBackend.toUpperCase()})`,
      };
    }
  }

  if (pref === 'auto' && gpuBackend !== 'none') {
    if (z10 < 3.5) {
      return {
        target: 'gpu',
        mode: 0,
        label: `${gpuBackend.toUpperCase()} (f32/df64)`,
        renderer: `GPU (${gpuBackend.toUpperCase()})`,
      };
    }
    if (z10 < 18) {
      return {
        target: 'gpu',
        mode: 1,
        label: `${gpuBackend.toUpperCase()} + WASM Ref`,
        renderer: `GPU Perturbation (${gpuBackend.toUpperCase()})`,
      };
    }
  }

  if (z10 < 11) {
    return {
      target: 'cpu',
      kernel: 'direct',
      label: `WASM${simdSupported ? ' SIMD128' : ''} (${numWorkers}×)`,
      renderer: `Multi-Core CPU WASM${simdSupported ? ' SIMD128 f64x2' : ' f64'} (${numWorkers}×)`,
    };
  }
  if (z10 < 140) {
    return {
      target: 'cpu',
      kernel: 'perturb_f64',
      label: `WASM${simdSupported ? ' SIMD128' : ''} Perturb (${numWorkers}×)`,
      renderer: `Multi-Core CPU WASM${simdSupported ? ' SIMD128 f64x2' : ' f64'} Perturbation (${numWorkers}×)`,
    };
  }
  return {
    target: 'cpu',
    kernel: 'perturb_fe',
    label: `WASM Floatexp (${numWorkers}×)`,
    renderer: `Multi-Core CPU Floatexp Perturbation (${numWorkers}×)`,
  };
}

function scheduleRender(delayMs = 0) {
  if (renderTimer) clearTimeout(renderTimer);
  renderTimer = setTimeout(() => {
    renderTimer = null;
    startRender();
  }, delayMs);
}

// Map a smooth-iteration value to a palette position in [0, 1).
function paletteT(v) {
  const x = colorMode === COLOR_MODE_LOG
    ? Math.log2(v + 1) * palScale * LOG_SCALE_PER_PAL_SCALE
    : v * palScale;
  const t = (x + palOffset) % 1.0;
  return t < 0 ? t + 1 : t;
}

// Colorize a w*h float buffer (negative = interior) onto the CPU canvas at (x0, y0).
function colorizeRegion(floatBuf, w, h, x0, y0) {
  const imgData = cpuCtx.createImageData(w, h);
  const data = imgData.data;
  const lutSize = palLUT.length >> 2;
  for (let i = 0, n = w * h; i < n; i++) {
    const v = floatBuf[i];
    const p = i * 4;
    if (v >= 0) {
      const lp = (Math.floor(paletteT(v) * lutSize) & (lutSize - 1)) * 4;
      data[p] = palLUT[lp];
      data[p + 1] = palLUT[lp + 1];
      data[p + 2] = palLUT[lp + 2];
    }
    data[p + 3] = 255;
  }
  cpuCtx.putImageData(imgData, x0, y0);
}

function colorizeFloatBuffer(floatBuf, w, h) {
  colorizeRegion(floatBuf, w, h, 0, 0);
}

function colorizeTile(tileData, tx, ty, tw, th) {
  colorizeRegion(tileData, tw, th, tx, ty);
}

function buildSortedTiles(w, h, tileSize = 64) {
  const list = [];
  const cx = w * 0.5;
  const cy = h * 0.5;
  for (let ty = 0; ty < h; ty += tileSize) {
    const th = Math.min(tileSize, h - ty);
    for (let tx = 0; tx < w; tx += tileSize) {
      const tw = Math.min(tileSize, w - tx);
      const dx = tx + tw * 0.5 - cx;
      const dy = ty + th * 0.5 - cy;
      list.push({ tx, ty, tw, th, dist: dx * dx + dy * dy });
    }
  }
  list.sort((a, b) => a.dist - b.dist);
  const flat = new Int32Array(list.length * 4);
  for (let i = 0; i < list.length; i++) {
    flat[i * 4] = list[i].tx;
    flat[i * 4 + 1] = list[i].ty;
    flat[i * 4 + 2] = list[i].tw;
    flat[i * 4 + 3] = list[i].th;
  }
  return flat;
}

async function startRender() {
  if (!mainWasm) return;
  const jobId = ++currentJobId;
  const t0 = performance.now();

  // Clear CSS transform preview
  gpuCanvas.style.transform = '';
  cpuCanvas.style.transform = '';

  const z10 = getZoom10();
  statZoom.textContent = formatZoom(z10);
  const pipe = choosePipeline();
  statBackend.textContent = pipe.label;
  statRenderer.textContent = pipe.renderer;

  if (pipe.target === 'gpu' && pipe.mode === 0) statPrec.textContent = 'GPU Direct (f32/df64)';
  else if (pipe.target === 'gpu' && pipe.mode === 1) statPrec.textContent = `${getLimbs() * 64}-bit Ref + GPU Perturb`;
  else if (z10 < 140) statPrec.textContent = `${getLimbs() * 64}-bit Ref + f64 Perturb`;
  else statPrec.textContent = `${getLimbs() * 64}-bit Ref + Floatexp`;

  const step = getStepFloatexp();

  if (pipe.target === 'gpu') {
    gpuCanvas.style.display = 'block';
    cpuCanvas.style.display = 'none';
    progressWrap.style.display = 'none';

    let refLen = 0;
    let refF32 = null;
    if (pipe.mode === 1) {
      refLen = mainWasm.compute_reference(maxIter);
      const ptr = mainWasm.get_ref_f32_ptr();
      refF32 = new Float32Array(mainWasm.memory.buffer, ptr, refLen * 2);
    }

    gpuRenderer.render({
      width,
      height,
      centerReF64: mainWasm.get_center_f64(0),
      centerImF64: mainWasm.get_center_f64(1),
      pixelStep: step.f64,
      maxIter,
      mode: pipe.mode,
      refF32,
      refLen,
      paletteId,
      palScale,
      palOffset,
      colorMode,
    });

    const dt = performance.now() - t0;
    const mpix = ((width * height) / 1e6) / (dt / 1000);
    statTime.textContent = `${dt.toFixed(1)} ms (${mpix.toFixed(1)} MP/s)`;
    return;
  }

  // CPU Multi-Core WASM SIMD128 path
  gpuCanvas.style.display = 'none';
  cpuCanvas.style.display = 'block';
  progressWrap.style.display = 'block';
  progressFill.style.width = '2%';

  // Compute reference orbit if needed
  let refLen = 0;
  if (pipe.kernel !== 'direct') {
    refLen = mainWasm.compute_reference(maxIter);
    const kind = pipe.kernel === 'perturb_f64' ? 'f64' : 'fe';
    const ptr = kind === 'f64' ? mainWasm.get_ref_f64_ptr() : mainWasm.get_ref_fe_ptr();
    const byteLen = kind === 'f64' ? refLen * 2 * 8 : refLen * 2 * mainWasm.get_ref_fe_stride();
    const raw = new Uint8Array(mainWasm.memory.buffer, ptr, byteLen);
    await Promise.all(workers.map((w) => new Promise((resolve) => {
      const copy = raw.slice();
      const handler = (e) => {
        if (e.data.type === 'ref_ack' && e.data.jobId === jobId) {
          w.removeEventListener('message', handler);
          resolve();
        }
      };
      w.addEventListener('message', handler);
      w.postMessage({ type: 'set_ref', jobId, kind, buffer: copy.buffer, lenPairs: refLen }, [copy.buffer]);
    })));
    if (jobId !== currentJobId) return;
  }

  const job = {
    jobId,
    kernel: pipe.kernel,
    imgW: width,
    imgH: height,
    centerRe: mainWasm.get_center_f64(0),
    centerIm: mainWasm.get_center_f64(1),
    pixelStep: step.f64,
    stepM: step.m,
    stepE: step.e,
    maxIter,
  };

  const tiles = buildSortedTiles(width, height, 64);
  const totalTiles = tiles.length / 4;

  if (useSAB) {
    const neededBytes = width * height * 4;
    if (!sabOut || sabOut.byteLength < neededBytes) {
      sabOut = new SharedArrayBuffer(neededBytes);
    }
    if (!sabCtrl) {
      sabCtrl = new SharedArrayBuffer(16);
    }
    const ctrl = new Int32Array(sabCtrl);
    Atomics.store(ctrl, 0, 0); // next tile
    Atomics.store(ctrl, 1, 0); // completed tiles
    Atomics.store(ctrl, 2, jobId);

    const sharedFloat = new Float32Array(sabOut, 0, width * height);
    lastCpuFloatBuf = sharedFloat;

    let doneWorkers = 0;
    const poll = () => {
      if (jobId !== currentJobId) return;
      const completed = Atomics.load(ctrl, 1);
      progressFill.style.width = `${Math.min(100, Math.round((completed / totalTiles) * 100))}%`;
      colorizeFloatBuffer(sharedFloat, width, height);
      if (completed < totalTiles && doneWorkers < workers.length) {
        requestAnimationFrame(poll);
      }
    };
    requestAnimationFrame(poll);

    await Promise.all(workers.map((w) => new Promise((resolve) => {
      const handler = (e) => {
        if (e.data.type === 'sab_done' && e.data.jobId === jobId) {
          w.removeEventListener('message', handler);
          doneWorkers++;
          resolve();
        }
      };
      w.addEventListener('message', handler);
      w.postMessage({ type: 'render_sab', job, tiles, ctrlSab: sabCtrl, outSab: sabOut });
    })));

    if (jobId !== currentJobId) return;
    colorizeFloatBuffer(sharedFloat, width, height);
    progressFill.style.width = '100%';
    setTimeout(() => { if (jobId === currentJobId) progressWrap.style.display = 'none'; }, 250);
  } else {
    // Transferable fallback
    const fullBuf = new Float32Array(width * height);
    lastCpuFloatBuf = fullBuf;
    let nextIdx = 0;
    let doneCount = 0;

    await new Promise((resolve) => {
      const dispatch = (w) => {
        if (jobId !== currentJobId || nextIdx >= totalTiles) return;
        const base = nextIdx * 4;
        nextIdx++;
        w.postMessage({
          type: 'render_tile',
          job,
          tx: tiles[base],
          ty: tiles[base + 1],
          tw: tiles[base + 2],
          th: tiles[base + 3],
        });
      };

      const handlers = new Map();
      for (const w of workers) {
        const handler = (e) => {
          if (e.data.type !== 'tile_done' || e.data.jobId !== jobId) return;
          const { tx, ty, tw, th, data } = e.data;
          for (let r = 0; r < th; r++) {
            fullBuf.set(data.subarray(r * tw, r * tw + tw), (ty + r) * width + tx);
          }
          colorizeTile(data, tx, ty, tw, th);
          doneCount++;
          progressFill.style.width = `${Math.round((doneCount / totalTiles) * 100)}%`;
          if (doneCount >= totalTiles) {
            for (const [wk, fn] of handlers) wk.removeEventListener('message', fn);
            resolve();
          } else {
            dispatch(w);
          }
        };
        handlers.set(w, handler);
        w.addEventListener('message', handler);
        dispatch(w);
      }
    });
    if (jobId !== currentJobId) return;
    progressWrap.style.display = 'none';
  }

  const dt = performance.now() - t0;
  const mpix = ((width * height) / 1e6) / (dt / 1000);
  statTime.textContent = `${dt.toFixed(1)} ms (${mpix.toFixed(1)} MP/s)`;
}

// Pan & Zoom Interaction
let dragging = false;
let dragStartX = 0;
let dragStartY = 0;
let dragDx = 0;
let dragDy = 0;

viewport.addEventListener('pointerdown', (e) => {
  if (e.button !== 0) return;
  stopAutoZoom();
  dragging = true;
  dragStartX = e.clientX;
  dragStartY = e.clientY;
  dragDx = 0;
  dragDy = 0;
  viewport.setPointerCapture(e.pointerId);
});

viewport.addEventListener('pointermove', (e) => {
  if (!dragging) return;
  dragDx = e.clientX - dragStartX;
  dragDy = e.clientY - dragStartY;
  const t = `translate(${dragDx}px, ${dragDy}px)`;
  gpuCanvas.style.transform = t;
  cpuCanvas.style.transform = t;
});

viewport.addEventListener('pointerup', (e) => {
  if (!dragging) return;
  dragging = false;
  if (Math.abs(dragDx) > 1 || Math.abs(dragDy) > 1) {
    const step = getStepFloatexp();
    const px = -dragDx * dpr;
    const py = -dragDy * dpr;
    mainWasm.pan_center(px * step.m, step.e, py * step.m, step.e, getLimbs());
    updateCoordDisplay();
    scheduleRender(0);
  }
});

function zoomAt(clientX, clientY, factorLog2) {
  const step = getStepFloatexp();
  const mx = clientX * dpr - width * 0.5;
  const my = clientY * dpr - height * 0.5;
  const k = 1.0 - Math.pow(2, -factorLog2);
  mainWasm.pan_center(mx * step.m * k, step.e, my * step.m * k, step.e, getLimbs());
  zoomLog2 = Math.max(MIN_ZOOM_LOG2, zoomLog2 + factorLog2);
  updateAutoIter();
  updateCoordDisplay();
  scheduleRender(16);
}

viewport.addEventListener('wheel', (e) => {
  e.preventDefault();
  stopAutoZoom();
  const delta = -Math.sign(e.deltaY) * 0.35;
  zoomAt(e.clientX, e.clientY, delta);
}, { passive: false });

viewport.addEventListener('dblclick', (e) => {
  zoomAt(e.clientX, e.clientY, 2.0);
});

// UI Controls
for (const p of PALETTES) {
  const opt = document.createElement('option');
  opt.value = p.id;
  opt.textContent = p.name;
  paletteSelect.appendChild(opt);
}

backendSelect.addEventListener('change', () => scheduleRender(0));
paletteSelect.addEventListener('change', () => {
  paletteId = parseInt(paletteSelect.value, 10);
  palLUT = buildPaletteLUT(paletteId);
  if (cpuCanvas.style.display !== 'none' && lastCpuFloatBuf) {
    colorizeFloatBuffer(lastCpuFloatBuf, width, height);
  } else {
    scheduleRender(0);
  }
});

iterSlider.addEventListener('input', () => {
  autoIterCheck.checked = false;
  maxIter = parseInt(iterSlider.value, 10);
  iterVal.textContent = maxIter;
  scheduleRender(60);
});

autoIterCheck.addEventListener('change', () => {
  updateAutoIter();
  scheduleRender(0);
});

palScaleSlider.addEventListener('input', () => {
  palScale = parseFloat(palScaleSlider.value);
  if (cpuCanvas.style.display !== 'none' && lastCpuFloatBuf) {
    colorizeFloatBuffer(lastCpuFloatBuf, width, height);
  } else {
    scheduleRender(0);
  }
});

presetSelect.addEventListener('change', () => {
  const idx = presetSelect.value;
  if (idx === '') return;
  stopAutoZoom();
  const p = PRESETS[parseInt(idx, 10)];
  setColorMode(p.autoZoom ? COLOR_MODE_LOG : COLOR_MODE_LINEAR);
  zoomLog2 = p.zoom10 / (Math.LOG10E * Math.LN2);
  setCenterDecimal(p.re, p.im);
  if (autoIterCheck.checked) {
    maxIter = p.maxIter;
    iterSlider.value = maxIter;
    iterVal.textContent = maxIter;
  }
  if (p.autoZoom) {
    startFeigenbaumAutoZoom(p.autoZoom);
  } else {
    scheduleRender(0);
  }
});

document.getElementById('btn-zoom-in').addEventListener('click', () => { stopAutoZoom(); zoomAt(window.innerWidth / 2, window.innerHeight / 2, 2.0); });
document.getElementById('btn-zoom-out').addEventListener('click', () => { stopAutoZoom(); zoomAt(window.innerWidth / 2, window.innerHeight / 2, -2.0); });
document.getElementById('btn-reset').addEventListener('click', () => {
  stopAutoZoom();
  setColorMode(COLOR_MODE_LINEAR);
  zoomLog2 = 0;
  setCenterDecimal('-0.5', '0.0');
  updateAutoIter();
  scheduleRender(0);
});

document.getElementById('btn-export').addEventListener('click', () => {
  const activeCanvas = gpuCanvas.style.display !== 'none' ? gpuCanvas : cpuCanvas;
  const link = document.createElement('a');
  link.download = `mandelbrot_1e${Math.floor(getZoom10())}.png`;
  link.href = activeCanvas.toDataURL('image/png');
  link.click();
});

// Share links: view state lives in the URL hash so no server is involved.
const SHARE_DIGIT_MARGIN = 12;
const SHARE_ASPECT_DECIMALS = 4;
const SHARE_COPIED_MS = 1500;
const MAX_ITER_LIMIT = Number(iterSlider.max);
const MIN_ZOOM_LOG2 = -2;
// ~10^3000: far past any preset, but keeps a hostile link from demanding millions of limbs.
const SHARE_MAX_ZOOM_LOG2 = 10000;
const SHARE_MAX_DECIMAL_LEN = 4000;
// The sent aspect is rounded, so ignore differences that small when fitting.
const SHARE_ASPECT_TOLERANCE = 1e-3;
const DECIMAL_RE = /^[+-]?\d+(\.\d+)?$/;
const SHARE_PARAM = {
  re: 're', im: 'im', zoom: 'z', aspect: 'a', iter: 'it', autoIter: 'ai',
  palette: 'pal', palScale: 'ps', colorMode: 'cm', palOffset: 'po',
};

function captureViewState() {
  const digits = Math.ceil(Math.max(0, getZoom10())) + SHARE_DIGIT_MARGIN;
  return {
    re: getCenterDecimal(false, digits),
    im: getCenterDecimal(true, digits),
    zoomLog2,
    aspect: height / width,
    maxIter,
    autoIter: autoIterCheck.checked,
    paletteId,
    palScale,
    colorMode,
    palOffset,
  };
}

function buildShareUrl() {
  const s = captureViewState();
  const q = new URLSearchParams();
  q.set(SHARE_PARAM.re, s.re);
  q.set(SHARE_PARAM.im, s.im);
  q.set(SHARE_PARAM.zoom, String(s.zoomLog2));
  q.set(SHARE_PARAM.aspect, s.aspect.toFixed(SHARE_ASPECT_DECIMALS));
  q.set(SHARE_PARAM.iter, String(s.maxIter));
  q.set(SHARE_PARAM.autoIter, s.autoIter ? '1' : '0');
  q.set(SHARE_PARAM.palette, String(s.paletteId));
  q.set(SHARE_PARAM.palScale, String(s.palScale));
  if (s.colorMode === COLOR_MODE_LOG) {
    q.set(SHARE_PARAM.colorMode, 'log');
    q.set(SHARE_PARAM.palOffset, String(s.palOffset));
  }
  return `${location.origin}${location.pathname}${location.search}#${q}`;
}

// Returns a view state, or null if the hash has no valid share link.
// Invalid optional params are skipped with a warning.
function parseShareHash(hash) {
  const q = new URLSearchParams(hash.replace(/^#/, ''));
  if (!q.has(SHARE_PARAM.re) && !q.has(SHARE_PARAM.im) && !q.has(SHARE_PARAM.zoom)) return null;
  const re = q.get(SHARE_PARAM.re);
  const im = q.get(SHARE_PARAM.im);
  const zoom = q.has(SHARE_PARAM.zoom) ? Number(q.get(SHARE_PARAM.zoom)) : NaN;
  const validDecimal = (v) => v !== null && v.length <= SHARE_MAX_DECIMAL_LEN && DECIMAL_RE.test(v);
  if (!validDecimal(re) || !validDecimal(im) || !(zoom >= MIN_ZOOM_LOG2 && zoom <= SHARE_MAX_ZOOM_LOG2)) {
    console.warn(`Ignoring share link: need decimal "re" and "im" (at most ${SHARE_MAX_DECIMAL_LEN} chars) `
      + `and "z" in [${MIN_ZOOM_LOG2}, ${SHARE_MAX_ZOOM_LOG2}].`);
    return null;
  }
  const state = { re, im, zoomLog2: zoom };
  const optNumber = (key, ok) => {
    if (!q.has(key)) return undefined;
    const v = Number(q.get(key));
    if (q.get(key).trim() !== '' && Number.isFinite(v) && ok(v)) return v;
    console.warn(`Ignoring invalid share parameter "${key}": ${q.get(key)}`);
    return undefined;
  };
  state.aspect = optNumber(SHARE_PARAM.aspect, (v) => v > 0);
  const it = optNumber(SHARE_PARAM.iter, (v) => v >= 1);
  if (it !== undefined) state.maxIter = Math.min(MAX_ITER_LIMIT, Math.round(it));
  if (q.has(SHARE_PARAM.autoIter)) state.autoIter = q.get(SHARE_PARAM.autoIter) !== '0';
  const pal = optNumber(SHARE_PARAM.palette, (v) => PALETTES.some((p) => p.id === v));
  if (pal !== undefined) state.paletteId = pal;
  state.palScale = optNumber(SHARE_PARAM.palScale, (v) => v > 0);
  if (q.get(SHARE_PARAM.colorMode) === 'log') {
    state.colorMode = COLOR_MODE_LOG;
    state.palOffset = optNumber(SHARE_PARAM.palOffset, () => true);
  }
  return state;
}

function applyViewState(s) {
  // Show at least what the sender saw if our canvas is relatively wider.
  const myAspect = height / width;
  let z = s.zoomLog2;
  if (s.aspect !== undefined && myAspect < s.aspect * (1 - SHARE_ASPECT_TOLERANCE)) {
    z -= Math.log2(s.aspect / myAspect);
  }
  // Zoom first: setCenterDecimal sizes its limbs from zoomLog2.
  zoomLog2 = Math.max(MIN_ZOOM_LOG2, z);
  presetSelect.value = '';
  setCenterDecimal(s.re, s.im);

  if (s.maxIter !== undefined) {
    maxIter = s.maxIter;
    iterSlider.value = Math.min(Number(iterSlider.max), maxIter);
    iterVal.textContent = maxIter;
  }
  if (s.autoIter !== undefined) autoIterCheck.checked = s.autoIter;
  if (s.paletteId !== undefined) {
    paletteId = s.paletteId;
    paletteSelect.value = paletteId;
    palLUT = buildPaletteLUT(paletteId);
  }
  if (s.palScale !== undefined) {
    palScale = Math.min(Number(palScaleSlider.max), Math.max(Number(palScaleSlider.min), s.palScale));
    palScaleSlider.value = palScale;
  }
  setColorMode(s.colorMode ?? COLOR_MODE_LINEAR);
  if (s.palOffset !== undefined) palOffset = s.palOffset;
  scheduleRender(0);
}

window.addEventListener('hashchange', () => {
  const state = parseShareHash(location.hash);
  if (!state) return;
  stopAutoZoom();
  applyViewState(state);
});

const btnShare = document.getElementById('btn-share');
let shareResetTimer = null;
btnShare.addEventListener('click', async () => {
  const url = buildShareUrl();
  // replaceState never fires hashchange, so our own URL update is not re-applied.
  history.replaceState(null, '', url);
  try {
    await navigator.clipboard.writeText(url);
    btnShare.textContent = 'Copied!';
    clearTimeout(shareResetTimer);
    shareResetTimer = setTimeout(() => { btnShare.textContent = 'Share'; }, SHARE_COPIED_MS);
  } catch (err) {
    // Clipboard API missing or denied (e.g. insecure context).
    window.prompt('Copy this link to share the current view:', url);
  }
});

const btnFullscreen = document.getElementById('btn-fullscreen');
function toggleFullscreen() {
  if (!document.fullscreenElement) {
    document.documentElement.requestFullscreen?.().catch((err) => {
      console.warn('Fullscreen failed:', err);
    });
  } else {
    document.exitFullscreen?.();
  }
}

btnFullscreen.addEventListener('click', toggleFullscreen);
document.addEventListener('fullscreenchange', () => {
  btnFullscreen.textContent = document.fullscreenElement ? 'Exit' : 'Full';
});
window.addEventListener('keydown', (e) => {
  if (e.key === 'f' || e.key === 'F') {
    if (document.activeElement?.tagName === 'TEXTAREA' || document.activeElement?.tagName === 'INPUT') return;
    toggleFullscreen();
  }
});

document.getElementById('toggle-hud').addEventListener('click', (e) => {
  const body = document.getElementById('hud-body');
  const hidden = body.style.display === 'none';
  body.style.display = hidden ? 'block' : 'none';
  e.target.textContent = hidden ? '−' : '+';
});

window.addEventListener('resize', resizeCanvases);

// BUILD_INFO is "<version> <git> <unix seconds>"; static string in wasm memory.
function showBuildInfo() {
  const el = document.getElementById('build-info');
  if (!el) return;
  const ptr = mainWasm.build_info_ptr();
  const len = mainWasm.build_info_len();
  const raw = TEXT_DECODER.decode(new Uint8Array(mainWasm.memory.buffer, ptr, len));
  const [version, git, epoch] = raw.split(' ');
  const secs = Number(epoch);
  const date = new Date(secs * 1000);
  if (raw.split(' ').length !== 3 || !Number.isFinite(date.getTime())) {
    el.textContent = raw;
    return;
  }
  const p2 = (n) => String(n).padStart(2, '0');
  const stamp = `${date.getFullYear()}-${p2(date.getMonth() + 1)}-${p2(date.getDate())} ` +
    `${p2(date.getHours())}:${p2(date.getMinutes())}`;
  el.textContent = `v${version} · ${git} · built ${stamp}`;
  el.title = date.toISOString();
}

async function init() {
  const resp = await fetch(new URL('./mandelbrot_wasm.wasm', import.meta.url));
  const bytes = await resp.arrayBuffer();
  wasmModule = await WebAssembly.compile(bytes);
  const inst = await WebAssembly.instantiate(wasmModule, {});
  mainWasm = inst.exports;
  simdSupported = mainWasm.has_simd128() === 1;
  showBuildInfo();

  gpuRenderer = new GPURenderer(gpuCanvas);
  gpuBackend = await gpuRenderer.init();

  // Spawn Web Workers
  const readyPromises = [];
  for (let i = 0; i < numWorkers; i++) {
    const w = new Worker('./worker.js', { type: 'module' });
    workers.push(w);
    readyPromises.push(new Promise((resolve) => {
      const h = (e) => {
        if (e.data.type === 'ready') {
          w.removeEventListener('message', h);
          resolve();
        }
      };
      w.addEventListener('message', h);
      w.postMessage({ type: 'init', wasmModule });
    }));
  }
  await Promise.all(readyPromises);

  const gpuLabel = gpuBackend !== 'none' ? gpuBackend.toUpperCase() : 'No GPU';
  const sabLabel = useSAB ? 'SAB' : 'Msg';
  statHw.textContent = `${gpuLabel} · ${numWorkers} Cores · ${simdSupported ? 'SIMD128' : 'Scalar'} · ${sabLabel}`;

  resizeCanvases();
  const shared = parseShareHash(location.hash);
  if (shared) {
    applyViewState(shared);
  } else {
    setCenterDecimal('-0.5', '0.0');
  }
}

init().catch((err) => {
  console.error(err);
  statBackend.textContent = 'Error: ' + err.message;
});
