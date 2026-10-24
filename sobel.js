// Implementarea de referință în JavaScript; aceeași formulă ca wasm/sobel.c.
export function sobelJS(src, gray, dst, w, h) {
  const n = w * h;
  for (let i = 0; i < n; i++)
    gray[i] = (src[i * 4] * 77 + src[i * 4 + 1] * 150 + src[i * 4 + 2] * 29) >> 8;
  const out = new Uint32Array(dst.buffer, dst.byteOffset, n);
  const BLACK = 0xff000000;
  for (let x = 0; x < w; x++) out[x] = out[(h - 1) * w + x] = BLACK;
  for (let y = 0; y < h; y++) out[y * w] = out[y * w + w - 1] = BLACK;
  for (let y = 1; y < h - 1; y++) {
    const r0 = (y - 1) * w, r1 = y * w, r2 = (y + 1) * w;
    for (let x = 1; x < w - 1; x++) {
      const gx = (gray[r0 + x + 1] + 2 * gray[r1 + x + 1] + gray[r2 + x + 1]) - (gray[r0 + x - 1] + 2 * gray[r1 + x - 1] + gray[r2 + x - 1]);
      const gy = (gray[r2 + x - 1] + 2 * gray[r2 + x] + gray[r2 + x + 1]) - (gray[r0 + x - 1] + 2 * gray[r0 + x] + gray[r0 + x + 1]);
      const m = Math.min(255, Math.abs(gx) + Math.abs(gy));
      out[r1 + x] = (BLACK | (m * 0x010101)) >>> 0;
    }
  }
}

// Încarcă un modul sobel-*.wasm și întoarce o funcție cu aceeași semnătură ca sobelJS (fără gray).
export async function loadSobelWasm(url) {
  const { instance } = await WebAssembly.instantiate(await fetchBytes(url));
  const { memory, process, __heap_base } = instance.exports;
  const base = (__heap_base.value + 15) & ~15;
  return (src, dst, w, h) => {
    const n = w * h, srcPtr = base, grayPtr = srcPtr + n * 4, dstPtr = (grayPtr + n + 15) & ~15;
    const need = dstPtr + n * 4 - memory.buffer.byteLength;
    if (need > 0) memory.grow(Math.ceil(need / 65536));
    new Uint8Array(memory.buffer, srcPtr, n * 4).set(src);
    process(srcPtr, grayPtr, dstPtr, w, h);
    dst.set(new Uint8Array(memory.buffer, dstPtr, n * 4));
  };
}

async function fetchBytes(url) {
  if (typeof window === 'undefined') return (await import('node:fs/promises')).readFile(url); // testele rulează în Node
  return (await fetch(url)).arrayBuffer();
}
