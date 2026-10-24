// Verifică că JS, WASM scalar și WASM SIMD dau rezultate identice bit cu bit. Rulare: node demo/test/kernels.test.mjs
import assert from 'node:assert/strict';
import { sobelJS, loadSobelWasm } from '../sobel.js';

const dir = new URL('../wasm/', import.meta.url).pathname;
const scalar = await loadSobelWasm(dir + 'sobel-scalar.wasm');
const simd = await loadSobelWasm(dir + 'sobel-simd.wasm');

// dimensiuni care nu sunt multiplu de 8, ca să testăm și coada scalară a buclelor SIMD
for (const [w, h] of [[67, 37], [3, 3], [640, 360]]) {
  const src = Uint8Array.from({ length: w * h * 4 }, () => Math.random() * 256);
  const ref = new Uint8Array(w * h * 4), a = new Uint8Array(w * h * 4), b = new Uint8Array(w * h * 4);
  sobelJS(src, new Uint8Array(w * h), ref, w, h);
  scalar(src, a, w, h);
  simd(src, b, w, h);
  assert.deepEqual(a, ref, `scalar ≠ JS la ${w}x${h}`);
  assert.deepEqual(b, ref, `SIMD ≠ JS la ${w}x${h}`);
}
console.log('OK: JS, WASM scalar și WASM SIMD identice');
