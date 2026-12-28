// Segmentare persoană (MODNet, ONNX) cu Transformers.js; același model fp32 pe WASM și pe WebGPU, pentru o comparație corectă.
import { AutoModel, AutoProcessor, RawImage, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.1';

// ONNX Runtime folosește fire WASM doar într-o pagină izolată cross-origin (vezi sw.js); le fixăm explicit ca să fie raportate.
export const wasmThreads = globalThis.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
if (env.backends?.onnx?.wasm) env.backends.onnx.wasm.numThreads = wasmThreads;

const MODEL = 'Xenova/modnet';
const loaded = {};

// device: 'wasm' | 'webgpu'. Întoarce o funcție ImageData -> mască Uint8Array (0..255, un octet/pixel).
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
