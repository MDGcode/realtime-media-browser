// Backend WebGPU: VideoFrame -> texture_external (fără copiere) -> compute shader Sobel -> textura canvasului.
// Varianta external = false copiază întâi cadrul într-o textură obișnuită (copyExternalImageToTexture);
// diferența dintre cele două arată cât costă sau cât economisește importul ca textură externă în fiecare browser.
const shader = (format, external) => /* wgsl */ `
@group(0) @binding(0) var src: ${external ? 'texture_external' : 'texture_2d<f32>'};
@group(0) @binding(1) var dst: texture_storage_2d<${format}, write>;

// aceleași ponderi ca varianta CPU: 77/256, 150/256, 29/256
const W = vec3f(0.30078125, 0.5859375, 0.11328125);

fn L(p: vec2i) -> f32 {
  let s = vec2f(textureDimensions(src)) / vec2f(textureDimensions(dst));
  let q = min(vec2i(vec2f(p) * s), vec2i(textureDimensions(src)) - 1);
  return dot(textureLoad(src, q${external ? '' : ', 0'}).rgb, W);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = vec2i(textureDimensions(dst));
  let p = vec2i(id.xy);
  if (p.x >= size.x || p.y >= size.y) { return; }
  if (p.x == 0 || p.y == 0 || p.x == size.x - 1 || p.y == size.y - 1) {
    textureStore(dst, p, vec4f(0, 0, 0, 1));
    return;
  }
  let a0 = L(p + vec2i(-1, -1)); let a1 = L(p + vec2i(0, -1)); let a2 = L(p + vec2i(1, -1));
  let b0 = L(p + vec2i(-1,  0));                               let b2 = L(p + vec2i(1,  0));
  let c0 = L(p + vec2i(-1,  1)); let c1 = L(p + vec2i(0,  1)); let c2 = L(p + vec2i(1,  1));
  let gx = (a2 + 2 * b2 + c2) - (a0 + 2 * b0 + c0);
  let gy = (c0 + 2 * c1 + c2) - (a0 + 2 * a1 + a2);
  let m = min(1.0, abs(gx) + abs(gy));
  textureStore(dst, p, vec4f(m, m, m, 1));
}`;

// un singur dispozitiv și un singur context de canvas, partajate de cele două variante
let gpu;
const init = (canvas) => (gpu ??= initGpu(canvas).catch((e) => { gpu = null; throw e; }));

async function initGpu(canvas) {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error('WebGPU indisponibil');
  // Formatul preferat al ecranului (bgra8unorm pe Apple/Windows) evită o copiere la afișare,
  // dar poate fi scris dintr-un shader doar cu extensia bgra8unorm-storage.
  const preferred = navigator.gpu.getPreferredCanvasFormat();
  const format = preferred === 'bgra8unorm' && adapter.features.has('bgra8unorm-storage') ? preferred : 'rgba8unorm';
  const device = await adapter.requestDevice({ requiredFeatures: format === 'bgra8unorm' ? ['bgra8unorm-storage'] : [] });
  const ctx = canvas.getContext('webgpu');
  // shaderul scrie direct în textura canvasului: nicio copiere suplimentară la afișare
  ctx.configure({ device, format, usage: GPUTextureUsage.STORAGE_BINDING, alphaMode: 'opaque' });
  return { device, format, ctx };
}

export async function createGpuBackend(canvas, external = true) {
  const { device, format, ctx } = await init(canvas);
  const pipeline = device.createComputePipeline({
    layout: 'auto',
    compute: { module: device.createShaderModule({ code: shader(format, external) }), entryPoint: 'main' },
  });
  let tex = null, viaBitmap = false;
  // copiere la rezoluția sursei, ca shaderul să eșantioneze exact ca din textura externă
  async function copied(frame) {
    const w = frame.displayWidth ?? frame.videoWidth, h = frame.displayHeight ?? frame.videoHeight;
    if (tex?.width !== w || tex.height !== h) {
      tex?.destroy();
      tex = device.createTexture({
        size: [w, h], format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
      });
    }
    // Firefox nu acceptă încă VideoFrame sau <video> ca sursă de copiere; acolo cadrul trece printr-un ImageBitmap
    if (!viaBitmap) try {
      device.queue.copyExternalImageToTexture({ source: frame }, { texture: tex }, [w, h]);
      return tex.createView();
    } catch (e) {
      if (!(e instanceof TypeError)) throw e;
      viaBitmap = true;
    }
    const bitmap = await createImageBitmap(frame);
    device.queue.copyExternalImageToTexture({ source: bitmap }, { texture: tex }, [w, h]);
    bitmap.close();
    return tex.createView();
  }
  async function submit(frame) {
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: external ? device.importExternalTexture({ source: frame }) : await copied(frame) },
        { binding: 1, resource: ctx.getCurrentTexture().createView() },
      ],
    });
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(canvas.width / 8), Math.ceil(canvas.height / 8));
    pass.end();
    device.queue.submit([enc.finish()]);
  }
  const done = () => device.queue.onSubmittedWorkDone();
  return {
    format,
    get note() { return viaBitmap ? 'copiere prin ImageBitmap' : undefined; },
    async process(frame) {
      await submit(frame);
      await done(); // așteptăm GPU-ul ca timpul măsurat să fie real
    },
    // Calibrarea măsurătorii de mai sus. syncMs: cât durează confirmarea unui submit gol; Firefox o livrează la ~100 ms,
    // deci acolo timpul pe cadru măsoară confirmarea, nu calculul. batchMs: timpul pe cadru când n treceri pleacă la rând
    // și se așteaptă o singură dată, adică fără costul confirmării.
    async calibrate(frame, n = 100) {
      const t = [];
      for (let i = 0; i < 15; i++) {
        const t0 = performance.now();
        device.queue.submit([]);
        await done();
        t.push(performance.now() - t0);
      }
      const t0 = performance.now();
      for (let i = 0; i < n; i++) await submit(frame);
      await done();
      return { syncMs: t.sort((a, b) => a - b)[7], batchMs: (performance.now() - t0) / n };
    },
  };
}
