# Real-time media processing in the browser

A benchmark and demo app for WebCodecs, WebAssembly (scalar and SIMD), WebGPU, and in-browser AI.

**Live demo:** https://mdgcode.github.io/realtime-media-browser/

The app runs one operation, Sobel edge detection, on four paths: plain JavaScript, scalar WebAssembly,
WebAssembly SIMD, and a WebGPU compute shader. It also runs person segmentation (MODNet) on WASM and on
WebGPU. The processed output can be encoded live with WebCodecs, using hardware or software encoding.

The app was built for a university project on real-time multimedia in browsers (*Tehnologii și Echipamente
Multimedia*, UPB). The UI and the code comments are in Romanian.

## Running locally

```sh
python3 -m http.server 8000
```

Open http://localhost:8000. The page must be served from `localhost` or over HTTPS, or the browser will
block the camera and WebGPU. A recent Chrome or Edge supports everything. Safari and Firefox support parts
of it, and the capability table shows which parts.

On first load, and after a hard reload, the page registers a service worker (`sw.js`) and reloads once. The worker adds the COOP and
COEP headers that GitHub Pages cannot send, so the page is cross-origin isolated and the WASM inference
backend can use threads. Add `?noiso` to the URL to load the page without isolation.

## Pipeline

```
camera / file ──► <video> ──► new VideoFrame(video)                       (WebCodecs)
                                   │
          ┌────────────────────────┼──────────────────────────┐
          ▼                        ▼                          ▼
   Canvas 2D → RGBA          importExternalTexture       Canvas 2D → RGBA
   JS / WASM / WASM SIMD     (zero-copy)                 MODNet via Transformers.js
   kernel (CPU)              WGSL compute shader (GPU)   + ONNX Runtime Web (WASM / WebGPU)
          │                        │                          │
          └──────────► output canvas ◄───────────────────────┘
                                   │
                                   ▼
                    new VideoFrame(canvas) → VideoEncoder              (WebCodecs, hw / sw)
```

## Files

| File | Purpose |
|---|---|
| `index.html`, `app.js` | UI, processing loop, benchmarks, JSON export |
| `sobel.js` | JavaScript reference kernel and the WASM loader |
| `wasm/sobel.c` | C kernel: one source with an explicit SIMD path (`wasm_simd128.h`) |
| `wasm/build.sh` | builds `sobel-scalar.wasm` and `sobel-simd.wasm` (clang + `wasm-ld`) |
| `gpu.js` | WebGPU backend: WGSL shader that writes straight into the canvas texture; a second variant copies the frame into a regular texture first, for comparison |
| `codec.js` | codec support probing, encoder benchmark, live encoder |
| `ai.js` | MODNet segmentation, loaded on demand (~25 MB model) |
| `sw.js` | service worker that makes the page cross-origin isolated |
| `test/kernels.test.mjs` | checks that the JS, WASM and WASM SIMD outputs match bit for bit |
| `media/test-clip.mp4` | 10 s 1080p test clip, so benchmarks match across devices |

```sh
./wasm/build.sh                 # rebuild the WASM modules (macOS: brew install lld)
node test/kernels.test.mjs      # correctness test
```

## What it measures

- **Processing benchmark:** per-frame time (mean and p95), kernel or inference time on its own, achieved
  fps and the theoretical maximum. The gap between total and kernel time is the cost of moving pixels
  (`drawImage`, `getImageData`, `putImageData`). Each backend warms up for at least 1 s and 3 frames, then
  is measured for at least 4 s and 10 frames. The WebGPU rows wait for `onSubmittedWorkDone` after every
  frame, so they include the time the browser takes to report completion. Two calibration values go with
  them: `syncMs`, the wait after an empty submit (about 100 ms in Firefox, well under 1 ms in Chrome), and
  `batchMs`, the per-frame time when 100 passes are submitted back to back with a single wait.
- **Encoding benchmark:** throughput (fps), mean latency and bitrate for H.264, HEVC, VP8, VP9 and AV1, in
  `prefer-hardware` and `prefer-software` modes, where the browser supports them. It encodes 480 frames
  taken from the test clip, after 30 untimed warm-up frames. Live processing is paused while it runs.
- **Capabilities:** WebCodecs, WebGPU (with GPU info), WASM SIMD, WebNN, and encoder support.
- **Full test:** one button starts the test clip, runs both benchmarks (AI included) as many times as you
  choose, and downloads one JSON file. Every row carries its run number.
- **Export:** all results, plus the test environment (browser, GPU, CPU threads, WASM threads), as one
  JSON file. The device label you type goes into the file name.

## Credits and license

The code is released under the [MIT license](LICENSE).

`media/test-clip.mp4` is a 10-second excerpt (00:24–00:34, letterboxed to 16:9) from
*Tears of Steel*, © Blender Foundation | [mango.blender.org](https://mango.blender.org), licensed under
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
