// Nucleu de procesare: RGBA -> luminanță -> detecție de muchii Sobel -> RGBA.
// Compilat de două ori (vezi build.sh): fără SIMD (sobel-scalar.wasm) și cu SIMD 128 biți (sobel-simd.wasm).
// Aceeași formulă ca în sobel.js și în shaderul WebGPU, ca rezultatele să fie comparabile.
#include <stdint.h>
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

#define EXPORT(name) __attribute__((export_name(name)))
#define BLACK 0xFF000000u // RGBA little-endian: A=255, R=G=B=0

// Y = (77R + 150G + 29B) / 256 (aproximare întreagă BT.601)
static void to_gray(const uint8_t *src, uint8_t *gray, int n) {
  int i = 0;
#ifdef __wasm_simd128__
  const v128_t wr = wasm_i16x8_splat(77), wg = wasm_i16x8_splat(150), wb = wasm_i16x8_splat(29);
  for (; i + 8 <= n; i += 8) { // 8 pixeli (32 octeți) pe iterație
    v128_t a = wasm_v128_load(src + i * 4), b = wasm_v128_load(src + i * 4 + 16);
    // deinterleave RGBA -> canale separate, extinse la 16 biți
    v128_t r = wasm_u16x8_extend_low_u8x16(wasm_i8x16_shuffle(a, b, 0, 4, 8, 12, 16, 20, 24, 28, 0, 0, 0, 0, 0, 0, 0, 0));
    v128_t g = wasm_u16x8_extend_low_u8x16(wasm_i8x16_shuffle(a, b, 1, 5, 9, 13, 17, 21, 25, 29, 0, 0, 0, 0, 0, 0, 0, 0));
    v128_t bl = wasm_u16x8_extend_low_u8x16(wasm_i8x16_shuffle(a, b, 2, 6, 10, 14, 18, 22, 26, 30, 0, 0, 0, 0, 0, 0, 0, 0));
    // suma maximă 255*256 = 65280 încape în u16
    v128_t y = wasm_i16x8_add(wasm_i16x8_add(wasm_i16x8_mul(r, wr), wasm_i16x8_mul(g, wg)), wasm_i16x8_mul(bl, wb));
    y = wasm_u16x8_shr(y, 8);
    wasm_v128_store64_lane(gray + i, wasm_u8x16_narrow_i16x8(y, y), 0);
  }
#endif
  for (; i < n; i++)
    gray[i] = (src[i * 4] * 77 + src[i * 4 + 1] * 150 + src[i * 4 + 2] * 29) >> 8;
}

// |Gx| + |Gy| (normă L1), saturat la 255
static void sobel(const uint8_t *g, uint32_t *out, int w, int h) {
  for (int y = 1; y < h - 1; y++) {
    const uint8_t *r0 = g + (y - 1) * w, *r1 = g + y * w, *r2 = g + (y + 1) * w;
    uint32_t *o = out + y * w;
    int x = 1;
#ifdef __wasm_simd128__
    const v128_t alpha = wasm_i8x16_splat(-1);
    for (; x + 8 <= w - 1; x += 8) { // 8 pixeli de ieșire pe iterație
      v128_t a0 = wasm_u16x8_load8x8(r0 + x - 1), a1 = wasm_u16x8_load8x8(r0 + x), a2 = wasm_u16x8_load8x8(r0 + x + 1);
      v128_t b0 = wasm_u16x8_load8x8(r1 + x - 1), b2 = wasm_u16x8_load8x8(r1 + x + 1);
      v128_t c0 = wasm_u16x8_load8x8(r2 + x - 1), c1 = wasm_u16x8_load8x8(r2 + x), c2 = wasm_u16x8_load8x8(r2 + x + 1);
      v128_t gx = wasm_i16x8_sub(wasm_i16x8_add(wasm_i16x8_add(a2, c2), wasm_i16x8_shl(b2, 1)),
                                 wasm_i16x8_add(wasm_i16x8_add(a0, c0), wasm_i16x8_shl(b0, 1)));
      v128_t gy = wasm_i16x8_sub(wasm_i16x8_add(wasm_i16x8_add(c0, c2), wasm_i16x8_shl(c1, 1)),
                                 wasm_i16x8_add(wasm_i16x8_add(a0, a2), wasm_i16x8_shl(a1, 1)));
      v128_t m = wasm_i16x8_add(wasm_i16x8_abs(gx), wasm_i16x8_abs(gy)); // max 2040, încape în i16
      v128_t m8 = wasm_u8x16_narrow_i16x8(m, m); // saturare la 255
      // gri -> RGBA opac
      wasm_v128_store(o + x, wasm_i8x16_shuffle(m8, alpha, 0, 0, 0, 16, 1, 1, 1, 16, 2, 2, 2, 16, 3, 3, 3, 16));
      wasm_v128_store(o + x + 4, wasm_i8x16_shuffle(m8, alpha, 4, 4, 4, 16, 5, 5, 5, 16, 6, 6, 6, 16, 7, 7, 7, 16));
    }
#endif
    for (; x < w - 1; x++) {
      int gx = (r0[x + 1] + 2 * r1[x + 1] + r2[x + 1]) - (r0[x - 1] + 2 * r1[x - 1] + r2[x - 1]);
      int gy = (r2[x - 1] + 2 * r2[x] + r2[x + 1]) - (r0[x - 1] + 2 * r0[x] + r0[x + 1]);
      int m = __builtin_abs(gx) + __builtin_abs(gy);
      if (m > 255) m = 255;
      o[x] = BLACK | (uint32_t)m * 0x010101u;
    }
  }
}

// src, dst: RGBA w*h*4 octeți; gray: tampon de lucru w*h octeți. Toate în memoria liniară a modulului.
EXPORT("process") void process(const uint8_t *src, uint8_t *gray, uint32_t *dst, int w, int h) {
  to_gray(src, gray, w * h);
  for (int x = 0; x < w; x++) dst[x] = dst[(h - 1) * w + x] = BLACK;
  for (int y = 0; y < h; y++) dst[y * w] = dst[y * w + w - 1] = BLACK;
  sobel(gray, dst, w, h);
}
