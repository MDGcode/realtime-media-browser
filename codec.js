// WebCodecs: codec support, encoding performance test (hardware vs software) and live encoding.
export const CODECS = [
  ['H.264', 'avc1.640028'], // High, level 4.0
  ['HEVC', 'hvc1.1.6.L120.B0'], // Main, level 4.0
  ['VP8', 'vp8'],
  ['VP9', 'vp09.00.40.08'], // profile 0, level 4.0, 8-bit
  ['AV1', 'av01.0.08M.08'], // Main, level 4.0, 8-bit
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

// Real frames from the test clip, identical on every device: seeking in a separate <video>, not live capture.
export async function clipFrames(width, height, count = 48, fps = 24, start = 2) {
  const v = document.createElement('video');
  v.muted = true; v.playsInline = true; v.preload = 'auto';
  await new Promise((ok, fail) => {
    v.onloadeddata = ok;
    v.onerror = () => fail(new Error('clipul de test nu s-a încărcat'));
    v.src = 'media/test-clip.mp4';
  });
  await v.play().then(() => v.pause(), () => {}); // Safari does not decode frames for a <video> that has never played
  const canvas = new OffscreenCanvas(width, height), g = canvas.getContext('2d');
  const frames = [];
  for (let i = 0; i < count; i++) {
    const seeked = new Promise((r) => v.addEventListener('seeked', r, { once: true }));
    v.currentTime = start + (i + 0.5) / fps; // middle of the frame, so rounding does not pick the neighbour
    await seeked;
    g.drawImage(v, 0, 0, width, height);
    // an undrawn video leaves the canvas transparent; without this check we would encode empty frames and report bogus numbers
    if (!i && !g.getImageData(width >> 1, height >> 1, 1, 1).data[3]) throw new Error('cadrele clipului nu pot fi citite');
    frames.push(new VideoFrame(canvas, { timestamp: i }));
  }
  v.removeAttribute('src');
  v.load();
  return frames;
}

// Encodes the frames in a loop as fast as the encoder allows; returns throughput (frames/s), mean latency and bitrate.
// The first `warm` frames (encoder initialisation, first allocations) are not timed.
export async function benchEncoder(codec, hw, width, height, frames, n = 480, warm = 30) {
  const sent = new Map(), lat = [];
  let bytes = 0, error = null, wake = null, t0 = 0;
  const enc = new VideoEncoder({
    output: (chunk) => {
      // Safari sometimes returns the timestamp 1 µs lower (floating-point conversion)
      const ts = chunk.timestamp, t = sent.get(ts) ?? sent.get(ts + 1) ?? sent.get(ts - 1);
      if (t === undefined) return; // warm-up frame
      lat.push(performance.now() - t);
      bytes += chunk.byteLength;
    },
    error: (e) => { error = e; wake?.(); },
  });
  enc.configure(config(codec, hw, width, height));
  for (let i = 0; i < warm + n && !error; i++) {
    // shortcut: at most ~5 warm-up frames still in the queue fall inside the measured time (~1% of 480); a flush() between phases would restart some hardware encoders
    if (i === warm) t0 = performance.now();
    const ts = Math.round(i * 1e6 / 30);
    const frame = new VideoFrame(frames[i % frames.length], { timestamp: ts }); // same pixels, different timestamp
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
    outFrames: lat.length, // lower than `frames` if the encoder dropped frames in realtime mode
  };
}

// Encoder for the live processed stream (camera -> processing -> encoding), as in a video call.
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
      if (enc.encodeQueueSize > 2) return; // realtime mode: drop frames instead of building up delay
      const ts = Math.round((performance.now() - start) * 1000);
      const frame = new VideoFrame(source, { timestamp: ts });
      sent.set(ts, performance.now());
      enc.encode(frame, { keyFrame: frames++ % 60 === 0 });
      frame.close();
    },
    // stats since the last call, then reset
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
