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

// Cadre reale din clipul de test, identice pe orice dispozitiv: căutare (seek) într-un <video> separat, nu captură live.
export async function clipFrames(width, height, count = 48, fps = 24, start = 2) {
  const v = document.createElement('video');
  v.muted = true; v.playsInline = true; v.preload = 'auto';
  await new Promise((ok, fail) => {
    v.onloadeddata = ok;
    v.onerror = () => fail(new Error('clipul de test nu s-a încărcat'));
    v.src = 'media/test-clip.mp4';
  });
  await v.play().then(() => v.pause(), () => {}); // Safari nu decodează cadre pentru un <video> care n-a rulat niciodată
  const canvas = new OffscreenCanvas(width, height), g = canvas.getContext('2d');
  const frames = [];
  for (let i = 0; i < count; i++) {
    const seeked = new Promise((r) => v.addEventListener('seeked', r, { once: true }));
    v.currentTime = start + (i + 0.5) / fps; // mijlocul cadrului, ca rotunjirea să nu aleagă vecinul
    await seeked;
    g.drawImage(v, 0, 0, width, height);
    // un video nedesenat lasă canvasul transparent; fără verificare am coda cadre goale și am raporta cifre false
    if (!i && !g.getImageData(width >> 1, height >> 1, 1, 1).data[3]) throw new Error('cadrele clipului nu pot fi citite');
    frames.push(new VideoFrame(canvas, { timestamp: i }));
  }
  v.removeAttribute('src');
  v.load();
  return frames;
}

// Codează cadrele în buclă cât de repede permite encoderul; întoarce debitul (cadre/s), latența medie și bitrate-ul.
// Primele `warm` cadre (inițializarea encoderului, primele alocări) nu se cronometrează.
export async function benchEncoder(codec, hw, width, height, frames, n = 480, warm = 30) {
  const sent = new Map(), lat = [];
  let bytes = 0, error = null, wake = null, t0 = 0;
  const enc = new VideoEncoder({
    output: (chunk) => {
      // Safari întoarce uneori marcajul de timp cu 1 µs mai mic (conversie prin virgulă mobilă)
      const ts = chunk.timestamp, t = sent.get(ts) ?? sent.get(ts + 1) ?? sent.get(ts - 1);
      if (t === undefined) return; // cadru de încălzire
      lat.push(performance.now() - t);
      bytes += chunk.byteLength;
    },
    error: (e) => { error = e; wake?.(); },
  });
  enc.configure(config(codec, hw, width, height));
  for (let i = 0; i < warm + n && !error; i++) {
    // shortcut: cel mult ~5 cadre de încălzire aflate încă în coadă intră în timpul măsurat (~1% din 480); flush() între faze ar reporni unele encodere hardware
    if (i === warm) t0 = performance.now();
    const ts = Math.round(i * 1e6 / 30);
    const frame = new VideoFrame(frames[i % frames.length], { timestamp: ts }); // aceiași pixeli, alt marcaj de timp
    if (i >= warm) sent.set(ts, performance.now());
    enc.encode(frame, { keyFrame: i % 60 === 0 });
    frame.close();
    while (enc.encodeQueueSize > 4 && !error)
      await new Promise((r) => { wake = r; enc.addEventListener('dequeue', r, { once: true }); });
  }
  if (!error) await enc.flush().catch((e) => { error = e; });
  const total = performance.now() - t0;
  if (enc.state !== 'closed') enc.close();
  if (error) throw error;
  return {
    fps: (n / total) * 1000,
    latencyMs: lat.reduce((a, b) => a + b, 0) / lat.length,
    kbps: (bytes * 8) / (n / 30) / 1000,
    frames: n,
    outFrames: lat.length, // mai mic decât `frames` dacă encoderul a aruncat cadre în modul realtime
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
