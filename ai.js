// Person segmentation (MODNet, ONNX) with Transformers.js; the same fp32 model on WASM and WebGPU, for a fair comparison.
import { AutoModel, AutoProcessor, RawImage, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.1';

// ONNX Runtime uses WASM threads only in a cross-origin isolated page (see sw.js); we set them explicitly so they get reported.
export const wasmThreads = globalThis.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
if (env.backends?.onnx?.wasm) env.backends.onnx.wasm.numThreads = wasmThreads;

const MODEL = 'Xenova/modnet';
const loaded = {};

// device: 'wasm' | 'webgpu'. Returns a function ImageData -> Uint8Array mask (0..255, one byte per pixel).
export function loadSegmenter(device) {
  return (loaded[device] ??= (async () => {
    const [model, processor] = await Promise.all([
      AutoModel.from_pretrained(MODEL, { device, dtype: 'fp32' }),
      AutoProcessor.from_pretrained(MODEL),
    ]);
    return async ({ data, width, height }) => {
      const { pixel_values } = await processor(new RawImage(data, width, height, 4));
      const { output } = await model({ input: pixel_values });
      const mask = await RawImage.fromTensor(output[0].mul(255).to('uint8')).resize(width, height);
      return mask.data;
    };
  })());
}
