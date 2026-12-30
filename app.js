import { sobelJS, loadSobelWasm } from './sobel.js';
import { createGpuBackend } from './gpu.js';
import { CODECS, ACCEL, codecSupport, clipFrames, benchEncoder, createLiveEncoder } from './codec.js';

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const video = $('video'), out2d = $('out2d'), outGpu = $('outGpu');
const ctx2d = out2d.getContext('2d');
const srcCanvas = new OffscreenCanvas(1, 1);
const srcCtx = srcCanvas.getContext('2d', { willReadFrequently: true });

let W = 0, H = 0;
const results = { env: {}, capabilities: {}, codecs: [], processing: [], encoding: [] };

// ---------- Processing backends ----------

// CPU path: VideoFrame -> 2D canvas -> RGBA pixels -> kernel (JS/WASM) -> output canvas.
// process() returns the kernel duration, to show how much of the time is computation and how much is moving data.
function cpuBackend(kernel) {
  let out = null;
  return {
    canvas: out2d,
    async process(frame) {
      srcCtx.drawImage(frame, 0, 0, W, H);
      const img = srcCtx.getImageData(0, 0, W, H);
      if (out?.width !== W || out?.height !== H) out = new ImageData(W, H);
      const t0 = performance.now();
      kernel(img.data, out.data, W, H);
      const kernelMs = performance.now() - t0;
      ctx2d.putImageData(out, 0, 0);
      return kernelMs;
    },
  };
}

// AI: segmentation mask -> sharp person over the blurred background (as in video calls)
async function aiBackend(device) {
  const { loadSegmenter, wasmThreads } = await import('./ai.js');
  results.env.wasmThreads = wasmThreads;
  const segment = await loadSegmenter(device);
  const person = new OffscreenCanvas(1, 1), pctx = person.getContext('2d');
  return {
    canvas: out2d,
    async process(frame) {
      srcCtx.drawImage(frame, 0, 0, W, H);
      const img = srcCtx.getImageData(0, 0, W, H);
      const t0 = performance.now();
      const mask = await segment(img);
      const inferenceMs = performance.now() - t0;
      for (let i = 0; i < mask.length; i++) img.data[i * 4 + 3] = mask[i];
      if (person.width !== W || person.height !== H) { person.width = W; person.height = H; }
      pctx.putImageData(img, 0, 0);
      ctx2d.filter = 'blur(12px)';
      ctx2d.drawImage(frame, 0, 0, W, H);
      ctx2d.filter = 'none';
      ctx2d.drawImage(person, 0, 0);
      return inferenceMs;
    },
  };
}

const BACKENDS = {
  js: { label: 'JavaScript (CPU)', init: async () => { let gray = new Uint8Array(0); return cpuBackend((s, d, w, h) => sobelJS(s, gray.length === w * h ? gray : (gray = new Uint8Array(w * h)), d, w, h)); } },
  wasm: { label: 'WebAssembly scalar (CPU)', init: async () => cpuBackend(await loadSobelWasm('wasm/sobel-scalar.wasm')) },
  'wasm-simd': { label: 'WebAssembly SIMD (CPU)', init: async () => cpuBackend(await loadSobelWasm('wasm/sobel-simd.wasm')) },
  webgpu: { label: 'WebGPU compute shader (GPU)', init: async () => Object.assign(await createGpuBackend(outGpu), { canvas: outGpu }) },
  'webgpu-copy': { label: 'WebGPU + copiere în textură (GPU)', init: async () => Object.assign(await createGpuBackend(outGpu, false), { canvas: outGpu }) },
  'ai-wasm': { label: 'AI MODNet: WASM (CPU)', init: () => aiBackend('wasm') },
  'ai-webgpu': { label: 'AI MODNet: WebGPU (GPU)', init: () => aiBackend('webgpu') },
};
const ready = {};
const getBackend = (key) => (ready[key] ??= BACKENDS[key].init().catch((e) => { delete ready[key]; throw e; }));

// ---------- Processing loop ----------

let current = null, busy = false, running = false, switchId = 0;
let samples = [], benchSamples = null, live = null;

let useRaf = !('requestVideoFrameCallback' in video), lastTick = 0, lastMediaTime = -1;

function scheduleNext() {
  if (useRaf) requestAnimationFrame(tick);
  else video.requestVideoFrameCallback(tick);
}

// rVFC passes (now, metadata), rAF only (timestamp)
async function tick(now, meta) {
  if (useRaf && meta) return; // after switching to rAF, the leftover rVFC chain stops
  lastTick = performance.now();
  scheduleNext();
  if (busy || !current || video.readyState < 2) return; // the frame is dropped if the previous one is still being processed
  if (useRaf) {
    // shortcut: currentTime can update on every rAF even without a new frame, so the achieved frames/s figure can exceed the clip rate; ms/frame stays correct
    if (video.currentTime === lastMediaTime) return;
    lastMediaTime = video.currentTime;
  }
  busy = true;
  const backend = current;
  // without WebCodecs, the CPU/GPU paths accept the video element directly
  const frame = 'VideoFrame' in window ? new VideoFrame(video) : video;
  try {
    const t0 = performance.now();
    const kernelMs = await backend.process(frame);
    const s = [performance.now() - t0, kernelMs ?? NaN]; // [total, kernel]; on WebGPU the kernel cannot be timed separately
    samples.push(s);
    benchSamples?.push(s);
    live?.encode(backend.canvas);
  } catch (e) {
    if (current === backend) { current = null; setStatus(`Eroare: ${e.message}`); }
  } finally {
    frame.close?.();
    busy = false;
  }
}

// If rVFC stops firing while the video is playing (seen in Safari after the clip loops), switch to rAF.
let lastCheck = 0;
setInterval(() => {
  const now = performance.now(), blocked = now - lastCheck > 400;
  lastCheck = now;
  if (blocked) { lastTick = now; return; } // the main thread was busy (WASM inference); rVFC could not have fired
  if (running && !useRaf && !video.paused && now - lastTick > 500) {
    useRaf = true;
    scheduleNext();
  }
}, 250);

async function selectBackend(key) {
  const id = ++switchId;
  current = null;
  setStatus(`Se inițializează ${BACKENDS[key].label}…`);
  try {
    const b = await getBackend(key);
    if (id !== switchId) return false;
    out2d.hidden = b.canvas !== out2d;
    outGpu.hidden = b.canvas !== outGpu;
    current = b;
    restartLive();
    setStatus('');
    return true;
  } catch (e) {
    if (id === switchId) setStatus(`Eroare: ${e.message}`);
    return e.message;
  }
}

function setResolution(value) {
  [W, H] = value.split('x').map(Number);
  for (const c of [srcCanvas, out2d, outGpu]) { c.width = W; c.height = H; }
  restartLive();
}

function restartLive() {
  live?.close();
  live = null;
  if ($('encOn').checked && current && 'VideoEncoder' in window) {
    const [, codec] = CODECS.find(([name]) => name === $('encCodec').value);
    live = createLiveEncoder(codec, $('encHw').value, W, H);
  }
}

const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;

// samples: [total, kernel][]
function summarize(samples) {
  if (!samples.length) return { avgMs: NaN, p95Ms: NaN, kernelMs: NaN };
  const s = samples.map(([t]) => t).sort((a, b) => a - b);
  return { avgMs: mean(s), p95Ms: s[Math.floor(0.95 * (s.length - 1))], kernelMs: mean(samples.map(([, k]) => k)) };
}

let lastStats = performance.now();
setInterval(() => {
  // real elapsed time: AI inference on WASM blocks the main thread and delays the interval
  const now = performance.now(), fps = (samples.length * 1000) / (now - lastStats);
  const { avgMs, p95Ms, kernelMs } = summarize(samples);
  samples = [];
  lastStats = now;
  const enc = live?.stats();
  $('stats').innerHTML = !current ? '' : [
    `<b>${fmt(avgMs)} ms</b>/cadru (p95 ${fmt(p95Ms)} ms)`,
    Number.isFinite(kernelMs) && `din care nucleu/inferență ${fmt(kernelMs)} ms`,
    `<b>${fmt(fps, 1)}</b> cadre/s procesate`,
    `max. teoretic ${fmt(1000 / avgMs, 0)} cadre/s`,
    `sursă ${video.videoWidth}x${video.videoHeight} → ${W}x${H}`,
    enc && (enc.error ? `codare: eroare ${enc.error}` : `codare: ${fmt(enc.kbps, 0)} kbps, latență ${fmt(enc.latencyMs)} ms`),
  ].filter(Boolean).map((s) => `<span>${s}</span>`).join('');
}, 500);

// ---------- Video sources ----------

async function startSource(setup) {
  try {
    await setup();
    await video.play();
    if (!running) { running = true; lastTick = performance.now(); scheduleNext(); }
    if (!current) await selectBackend($('backend').value);
  } catch (e) {
    setStatus(`Eroare sursă: ${e.message}`);
  }
}

function stopCamera() {
  video.srcObject?.getTracks().forEach((t) => t.stop());
  video.srcObject = null;
}
$('btnCam').onclick = () => startSource(async () => {
  stopCamera();
  video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1920 }, height: { ideal: 1080 } } });
});
function useFile(src) {
  return startSource(async () => {
    stopCamera();
    video.src = src;
  });
}
$('file').onchange = (e) => e.target.files[0] && useFile(URL.createObjectURL(e.target.files[0]));
// the same clip on every device, for comparable benchmarks
$('btnClip').onclick = () => useFile('media/test-clip.mp4');

// ---------- Benchmarks ----------

// Collects samples for at least minMs and at least minFrames frames, so AI inference (seconds per frame) also gets enough.
// Stops after 45 s, or after 20 s without any frame.
async function collect(minMs, minFrames) {
  benchSamples = [];
  const t0 = performance.now();
  let dt = 0;
  while ((dt < minMs || benchSamples.length < minFrames) && dt < 45000 && (benchSamples.length || dt < 20000)) {
    await sleep(100);
    dt = performance.now() - t0;
  }
  const got = benchSamples;
  benchSamples = null;
  return [got, dt];
}

let run = 0; // run number within the full test; 0 = benchmark started by hand

async function runProcessingBench() {
  if (!running) return setStatus('Pornește întâi camera sau un fișier video.');
  const keys = Object.keys(BACKENDS).filter((k) => !k.startsWith('ai') || $('benchAi').checked);
  for (const key of keys) {
    $('backend').value = key;
    const ok = await selectBackend(key);
    const row = { run, backend: BACKENDS[key].label, resolution: `${W}x${H}` };
    if (ok === true) {
      await collect(1000, 3); // warm-up: JIT/shader compilation, allocations, first inference
      const [got, ms] = await collect(4000, 10);
      const s = summarize(got);
      if (!got.length) row.error = 'niciun cadru procesat';
      else Object.assign(row, s, { samples: got.length, fps: got.length / (ms / 1000), fpsMax: 1000 / s.avgMs, note: current?.note });
      if (got.length && current?.calibrate) {
        const b = current;
        current = null; // the live loop must not send frames to the same GPU during calibration
        while (busy) await sleep(20);
        const frame = 'VideoFrame' in window ? new VideoFrame(video) : video;
        try { Object.assign(row, await b.calibrate(frame)); } catch {} finally { frame.close?.(); current ??= b; }
      }
    } else row.error = ok;
    results.processing.push(row);
    renderProcessing();
  }
}

async function runEncodingBench() {
  if (!('VideoEncoder' in window)) return setStatus('WebCodecs indisponibil în acest browser.');
  results.codecs = await codecSupport(W, H);
  renderCodecs();
  setStatus('Se pregătesc cadrele din clipul de test…');
  let frames = [];
  // live processing (especially AI inference left active after the processing benchmark) would compete with the encoder for CPU and GPU
  const was = current;
  current = null;
  while (busy) await sleep(20);
  try {
    frames = await clipFrames(W, H);
    for (const { name, codec, hw, supported } of results.codecs) {
      if (!supported) continue;
      setStatus(`Codare ${name} (${hw})…`);
      const row = { run, codec: name, hw, resolution: `${W}x${H}` };
      try { Object.assign(row, await benchEncoder(codec, hw, W, H, frames)); } catch (e) { row.error = e.message; }
      results.encoding.push(row);
      renderEncoding();
    }
    setStatus('');
  } catch (e) {
    setStatus(`Eroare: ${e.message}`);
  } finally {
    frames.forEach((f) => f.close());
    current ??= was;
  }
}

// Both benchmarks, n times in a row, on the test clip; rows carry the run number and a single file is exported at the end.
async function runFullTest() {
  const n = Math.min(10, Math.max(1, Math.round(+$('runs').value) || 1));
  const manual = [$('btnBench'), $('btnEnc')];
  const hidden = () => { if (document.hidden) results.env.hidden = true; }; // a hidden tab is throttled by the browser: the run can no longer be trusted
  const lock = await navigator.wakeLock?.request('screen').catch(() => null); // the phone must not turn the screen off halfway through
  manual.forEach((b) => { b.disabled = true; });
  document.addEventListener('visibilitychange', hidden);
  try {
    await useFile('media/test-clip.mp4');
    if (!running || video.paused) return;
    $('benchAi').checked = true;
    results.processing = [];
    results.encoding = [];
    results.env.runs = n;
    for (run = 1; run <= n; run++) {
      prefix = `Rularea ${run} din ${n}`;
      setStatus('');
      await runProcessingBench();
      await runEncodingBench();
    }
    prefix = '';
    exportResults();
    setStatus(`Test complet încheiat${results.env.hidden ? ' (atenție: tabul a fost ascuns pe parcurs, repetă testul)' : ''}. Dacă fișierul nu s-a descărcat singur, apasă „Descarcă rezultatele”.`);
  } finally {
    run = 0;
    prefix = '';
    document.removeEventListener('visibilitychange', hidden);
    manual.forEach((b) => { b.disabled = false; });
    lock?.release();
  }
}

$('btnBench').onclick = withButton($('btnBench'), runProcessingBench);
$('btnEnc').onclick = withButton($('btnEnc'), runEncodingBench);
$('btnFull').onclick = withButton($('btnFull'), runFullTest);
$('label').value = localStorage.label ?? '';
$('btnExport').onclick = exportResults;
function exportResults() {
  const label = localStorage.label = $('label').value.trim().replace(/[^\w-]/g, '');
  results.env.label = label;
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(results, null, 2)], { type: 'application/json' }));
  a.download = `rezultate-${label || 'dispozitiv'}-${new Date().toISOString().slice(0, 19).replace(/:/g, '-')}.json`;
  a.click();
}

function withButton(btn, fn) {
  return async () => {
    btn.disabled = true;
    try { await fn(); } finally { btn.disabled = false; }
  };
}

// ---------- Capabilities ----------

async function detectCapabilities() {
  const adapter = await navigator.gpu?.requestAdapter().catch(() => null);
  const simdBytes = await (await fetch('wasm/sobel-simd.wasm')).arrayBuffer();
  results.env = {
    bench: 3, // 2 = encoding real frames with warm-up, minimum samples, WASM threads; 3 = live processing paused during encoding
    date: new Date().toISOString(),
    userAgent: navigator.userAgent,
    cpuThreads: navigator.hardwareConcurrency,
    gpu: adapter ? { vendor: adapter.info?.vendor, architecture: adapter.info?.architecture, description: adapter.info?.description } : null,
  };
  results.capabilities = {
    'WebCodecs (VideoFrame, VideoEncoder)': 'VideoFrame' in window && 'VideoEncoder' in window,
    'WebGPU': !!adapter,
    'WebAssembly SIMD': WebAssembly.validate(simdBytes),
    'WebNN (navigator.ml)': 'ml' in navigator,
    'MediaStreamTrackProcessor (fereastră)': 'MediaStreamTrackProcessor' in window,
    'requestVideoFrameCallback': 'requestVideoFrameCallback' in HTMLVideoElement.prototype,
    'Izolare cross-origin (fire WASM)': window.crossOriginIsolated,
  };
  $('caps').innerHTML = Object.entries(results.capabilities)
    .map(([k, v]) => `<tr><td>${k}</td><td class="${v ? 'yes' : 'no'}">${v ? 'da' : 'nu'}</td></tr>`).join('')
    + `<tr><td>GPU</td><td>${adapter ? [adapter.info?.vendor, adapter.info?.architecture].filter(Boolean).join(' / ') || 'necunoscut' : '—'}</td></tr>`
    + `<tr><td>Fire CPU</td><td>${navigator.hardwareConcurrency}</td></tr>`;
  if ('VideoEncoder' in window) { results.codecs = await codecSupport(W, H); renderCodecs(); }
}

// ---------- Display ----------

const fmt = (v, d = 1) => (Number.isFinite(v) ? v.toFixed(d) : '—');
let prefix = ''; // status prefix during the full test, e.g. "Rularea 2 din 3"
const setStatus = (s) => { $('status').textContent = [prefix, s].filter(Boolean).join(' · '); };

// error rows keep the first two columns (what was tested) and show the error across the rest
function table(el, rows, cols) {
  el.innerHTML = `<tr>${cols.map(([, h]) => `<th>${h}</th>`).join('')}</tr>` + rows.map((r) => {
    const cells = r.error
      ? cols.slice(0, 2).map(([k]) => `<td>${r[k]}</td>`).join('') + `<td colspan="${cols.length - 2}" class="no">eroare: ${r.error}</td>`
      : cols.map(([k, , f = String]) => `<td>${f(r[k])}</td>`).join('');
    return `<tr>${cells}</tr>`;
  }).join('');
}
const renderProcessing = () => table($('benchTable'), results.processing, [
  ['backend', 'Backend'], ['resolution', 'Rezoluție'], ['avgMs', 'Total mediu (ms)', fmt], ['p95Ms', 'p95 (ms)', fmt],
  ['kernelMs', 'Nucleu/inferență (ms)', fmt], ['batchMs', 'Fără așteptare pe cadru (ms)', (v) => fmt(v, 2)], ['samples', 'Cadre măsurate'],
  ['fps', 'Cadre/s realizate', (v) => fmt(v, 0)], ['fpsMax', 'Cadre/s max. teoretic', (v) => fmt(v, 0)],
]);
const renderEncoding = () => table($('encTable'), results.encoding, [
  ['codec', 'Codec'], ['hw', 'Accelerare'], ['resolution', 'Rezoluție'], ['fps', 'Debit (cadre/s)', (v) => fmt(v, 0)],
  ['latencyMs', 'Latență medie (ms)', fmt], ['kbps', 'Bitrate (kbps)', (v) => fmt(v, 0)], ['outFrames', 'Cadre codate'],
]);
function renderCodecs() {
  $('codecs').innerHTML = `<tr><th>Codec</th>${ACCEL.map((a) => `<th>${a}</th>`).join('')}</tr>`
    + CODECS.map(([name, codec]) => `<tr><td>${name} <code>${codec}</code></td>${ACCEL.map((hw) => {
      const ok = results.codecs.find((r) => r.codec === codec && r.hw === hw)?.supported;
      return `<td class="${ok ? 'yes' : 'no'}">${ok ? 'da' : 'nu'}</td>`;
    }).join('')}</tr>`).join('');
}

// ---------- Initialisation ----------

$('backend').innerHTML = Object.entries(BACKENDS).map(([k, b]) => `<option value="${k}">${b.label}</option>`).join('');
$('encCodec').innerHTML = CODECS.map(([name]) => `<option>${name}</option>`).join('');
$('encHw').innerHTML = ACCEL.map((a) => `<option>${a}</option>`).join('');
$('backend').onchange = (e) => running && selectBackend(e.target.value);
$('res').onchange = (e) => setResolution(e.target.value);
for (const id of ['encOn', 'encCodec', 'encHw']) $(id).onchange = restartLive;
setResolution($('res').value);
detectCapabilities();
