// WebCodecs: suport codecuri, test de performanță codare (hardware vs software) și codare live.
export const CODECS = [
  ['H.264', 'avc1.640028'], // High, nivel 4.0
  ['HEVC', 'hvc1.1.6.L120.B0'], // Main, nivel 4.0
  ['VP8', 'vp8'],
  ['VP9', 'vp09.00.40.08'], // profil 0, nivel 4.0, 8 biți
  ['AV1', 'av01.0.08M.08'], // Main, nivel 4.0, 8 biți
];
export const ACCEL = ['prefer-hardware', 'prefer-software'];

const config = (codec, hardwareAcceleration, width, height) => ({
  codec, width, height, hardwareAcceleration, bitrate: 4_000_000, framerate: 30, latencyMode: 'realtime',
});

export async function codecSupport(width, height) {
  const rows = [];
  for (const [name, codec] of CODECS)
    for (const hw of ACCEL) {
      let supported = false;
      try { supported = (await VideoEncoder.isConfigSupported(config(codec, hw, width, height))).supported; } catch {}
      rows.push({ name, codec, hw, supported });
    }
  return rows;
}

// Imagine de test care se schimbă la fiecare cadru, ca encoderul să nu primească cadre identice.
function drawTestPattern(g, w, h, i) {
  const grad = g.createLinearGradient(0, 0, w, h);
  grad.addColorStop(0, `hsl(${i * 3} 70% 40%)`);
  grad.addColorStop(1, `hsl(${i * 3 + 120} 70% 60%)`);
  g.fillStyle = grad;
  g.fillRect(0, 0, w, h);
  g.fillStyle = '#fff';
  g.fillRect((i * 13) % w, h / 3, w / 8, h / 3);
  g.font = `${h / 8}px sans-serif`;
  g.fillText(`cadru ${i}`, w / 20, h / 6);
}

// Codează n cadre cât de repede permite encoderul; întoarce debitul (cadre/s), latența medie și bitrate-ul.
export async function benchEncoder(codec, hw, width, height, n = 120) {
  const canvas = new OffscreenCanvas(width, height);
  const g = canvas.getContext('2d');
  const sent = new Map(), lat = [];
  let bytes = 0, error = null;
  const enc = new VideoEncoder({
    output: (chunk) => { lat.push(performance.now() - sent.get(chunk.timestamp)); bytes += chunk.byteLength; },
    error: (e) => { error = e; },
  });
  enc.configure(config(codec, hw, width, height));
  const t0 = performance.now();
  for (let i = 0; i < n && !error; i++) {
    drawTestPattern(g, width, height, i);
    const ts = Math.round(i * 1e6 / 30);
    const frame = new VideoFrame(canvas, { timestamp: ts });
    sent.set(ts, performance.now());
    enc.encode(frame, { keyFrame: i % 60 === 0 });
    frame.close();
    while (enc.encodeQueueSize > 4) await new Promise((r) => enc.addEventListener('dequeue', r, { once: true }));
  }
  if (!error) await enc.flush().catch((e) => { error = e; });
  const total = performance.now() - t0;
  if (enc.state !== 'closed') enc.close();
  if (error) throw error;
  return {
    fps: (n / total) * 1000,
    latencyMs: lat.reduce((a, b) => a + b, 0) / lat.length,
    kbps: (bytes * 8) / (n / 30) / 1000,
  };
}

// Encoder pentru fluxul procesat live (cameră -> procesare -> codare), ca într-o videoconferință.
export function createLiveEncoder(codec, hw, width, height) {
  const sent = new Map(), lat = [];
  const start = performance.now();
  let bytes = 0, frames = 0, error = null, t0 = start;
  const enc = new VideoEncoder({
    output: (chunk) => { lat.push(performance.now() - sent.get(chunk.timestamp)); sent.delete(chunk.timestamp); bytes += chunk.byteLength; },
    error: (e) => { error = e; },
  });
  enc.configure(config(codec, hw, width, height));
  return {
    encode(source) {
      if (error || enc.state !== 'configured') return;
      if (enc.encodeQueueSize > 2) return; // mod realtime: aruncăm cadre în loc să acumulăm întârziere
      const ts = Math.round((performance.now() - start) * 1000);
      const frame = new VideoFrame(source, { timestamp: ts });
      sent.set(ts, performance.now());
      enc.encode(frame, { keyFrame: frames++ % 60 === 0 });
      frame.close();
    },
    // statistici de la ultimul apel, apoi resetare
    stats() {
      const dt = (performance.now() - t0) / 1000;
      const s = {
        error: error?.message,
        kbps: (bytes * 8) / dt / 1000,
        latencyMs: lat.length ? lat.reduce((a, b) => a + b, 0) / lat.length : NaN,
      };
      bytes = 0; lat.length = 0; t0 = performance.now();
      return s;
    },
    close() { if (enc.state !== 'closed') enc.close(); },
  };
}
