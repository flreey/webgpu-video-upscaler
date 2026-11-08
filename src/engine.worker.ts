/// <reference lib="webworker" />
// The upscaling engine, in a Web Worker so the page stays responsive.
// mediabunny reads the file (MP4, MOV, WebM), decodes it with WebCodecs, calls `process` for every frame,
// re-encodes H.264 into MP4 and copies the audio track. Each frame runs Real-ESRGAN general-x4v3 with
// ONNX Runtime Web on WebGPU (fp16 when the GPU supports shader-f16, else fp32), on the whole frame,
// then the 4x result is scaled down to the target size.
import * as ort from 'onnxruntime-web/webgpu';
// onnxruntime-web does not export its dist files, so the WASM runtime is imported as a hashed asset.
import wasmUrl from '../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.jsep.wasm?url';
import { ALL_FORMATS, BlobSource, BufferTarget, Conversion, Input, Mp4OutputFormat, Output, QUALITY_HIGH, StreamTarget, type VideoSample } from 'mediabunny';
import { targetSize, type Backend, type FromWorker, type RunRequest, type ToWorker } from './protocol.ts';

declare const self: DedicatedWorkerGlobalScope;

// The runtime is downloaded here rather than by ONNX Runtime, so its bytes count toward the progress bar
// (ORT then takes them from env.wasm.wasmBinary).
const WASM_BYTES = 21_664_000;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

const MODELS = {
  fp16: { file: 'general-x4v3.fp16.onnx', bytes: 2_444_914 },
  fp32: { file: 'general-x4v3.fp32.onnx', bytes: 4_866_396 },
};
const CACHE = 'browser-upscaler-models-v1';
const OPFS_PREFIX = 'browser-upscaler-out-';

const post = (m: FromWorker, transfer: Transferable[] = []) => self.postMessage(m, transfer);

// ---------------------------------------------------------------- model
let loaded: { key: keyof typeof MODELS; base: string; session: ort.InferenceSession; backend: Backend } | null = null;

async function gpuHasF16(): Promise<boolean | null> {
  const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<{ features: Set<string> } | null> } }).gpu;
  try {
    const ad = gpu ? await gpu.requestAdapter() : null;
    return ad ? ad.features.has('shader-f16') : null;
  } catch {
    return null;
  }
}

/** Streams a file and reports each chunk, so one progress bar can cover several downloads. */
async function download(url: string, what: string, onBytes: (n: number) => void): Promise<Uint8Array> {
  const res = await fetch(url);
  if (!res.ok || !res.body) throw new Error(`The ${what} could not be downloaded (${res.status}).`);
  const chunks: Uint8Array[] = [];
  let size = 0;
  const reader = res.body.getReader();
  for (let r = await reader.read(); !r.done; r = await reader.read()) {
    chunks.push(r.value);
    size += r.value.length;
    onBytes(r.value.length);
  }
  const all = new Uint8Array(size);
  let at = 0;
  for (const c of chunks) { all.set(c, at); at += c.length; }
  return all;
}

/** The model is kept in Cache Storage, so it downloads once. */
async function modelBytes(url: string, onBytes: (n: number) => void): Promise<Uint8Array> {
  const cache = typeof caches !== 'undefined' ? await caches.open(CACHE).catch(() => undefined) : undefined;
  const hit = await cache?.match(url).catch(() => undefined);
  if (hit) return new Uint8Array(await hit.arrayBuffer());
  const all = await download(url, 'model', onBytes);
  await cache?.put(url, new Response(all.slice())).catch(() => undefined);
  return all;
}

async function session(id: number, base: string) {
  const f16 = await gpuHasF16();
  if (f16 === null) throw new Error('WebGPU is not available in this browser. Try a recent Chrome or Edge on a computer.');
  const key: keyof typeof MODELS = f16 ? 'fp16' : 'fp32';
  if (loaded?.key === key && loaded.base === base) return loaded;
  // Model and runtime download together; progress is throttled to about ten messages a second.
  const wasmNeeded = !ort.env.wasm.wasmBinary;
  const total = MODELS[key].bytes + (wasmNeeded ? WASM_BYTES : 0);
  let got = 0, last = 0;
  const onBytes = (n: number) => {
    got += n;
    const now = performance.now();
    if (now - last > 100) { last = now; post({ type: 'progress', id, stage: 'model', loaded: Math.min(got, total), bytes: total }); }
  };
  post({ type: 'progress', id, stage: 'model', loaded: 0, bytes: total });
  const [bytes, wasm] = await Promise.all([
    modelBytes(new URL(MODELS[key].file, base).href, onBytes),
    wasmNeeded ? download(new URL(wasmUrl, self.location.href).href, 'ONNX Runtime WASM', onBytes) : Promise.resolve(null),
  ]);
  if (wasm) ort.env.wasm.wasmBinary = wasm;
  post({ type: 'progress', id, stage: 'prepare' });
  await loaded?.session.release();
  const s = await ort.InferenceSession.create(bytes, { executionProviders: ['webgpu'], graphOptimizationLevel: 'all' });
  loaded = { key, base, session: s, backend: `webgpu-${key}` };
  return loaded;
}

// ---------------------------------------------------------------- per frame
type Frame = { inCanvas: OffscreenCanvas; inCtx: OffscreenCanvasRenderingContext2D; outCanvas: OffscreenCanvas; outCtx: OffscreenCanvasRenderingContext2D; big?: OffscreenCanvas; bigCtx?: OffscreenCanvasRenderingContext2D; chw?: Float32Array };
let frame: Frame | null = null;

function surfaces(w: number, h: number, tw: number, th: number): Frame {
  if (frame && frame.inCanvas.width === w && frame.inCanvas.height === h && frame.outCanvas.width === tw && frame.outCanvas.height === th) return frame;
  const inCanvas = new OffscreenCanvas(w, h);
  const outCanvas = new OffscreenCanvas(tw, th);
  const inCtx = inCanvas.getContext('2d', { willReadFrequently: true })!;
  const outCtx = outCanvas.getContext('2d')!;
  outCtx.imageSmoothingEnabled = true;
  outCtx.imageSmoothingQuality = 'high';
  frame = { inCanvas, inCtx, outCanvas, outCtx };
  return frame;
}

const clamp255 = (v: number) => (v <= 0 ? 0 : v >= 1 ? 255 : v * 255 + 0.5);

async function upscaleFrame(s: ort.InferenceSession, sample: VideoSample, tw: number, th: number): Promise<OffscreenCanvas> {
  const w = sample.displayWidth, h = sample.displayHeight;
  const f = surfaces(w, h, tw, th);
  sample.draw(f.inCtx, 0, 0); // also applies the track's rotation
  const rgba = f.inCtx.getImageData(0, 0, w, h).data;
  // RGBA bytes → planar RGB floats in [0, 1], shape [1, 3, h, w].
  const plane = w * h;
  if (!f.chw || f.chw.length !== 3 * plane) f.chw = new Float32Array(3 * plane);
  const chw = f.chw;
  for (let i = 0, p = 0; i < plane; i++, p += 4) {
    chw[i] = rgba[p]! / 255; chw[plane + i] = rgba[p + 1]! / 255; chw[2 * plane + i] = rgba[p + 2]! / 255;
  }
  const input = new ort.Tensor('float32', chw, [1, 3, h, w]);
  const result = await s.run({ input });
  const out = result.output!;
  const data = out.data as Float32Array;
  const W = w * 4, H = h * 4, P = W * H;
  if (tw === w * 2 && th === h * 2) {
    // Exact 2x: average each 2x2 block of the 4x result straight into the output frame.
    const img = f.outCtx.createImageData(tw, th);
    const d = img.data;
    for (let y = 0; y < th; y++) {
      const r0 = 2 * y * W, r1 = r0 + W;
      for (let x = 0; x < tw; x++) {
        const a = r0 + 2 * x, b = r1 + 2 * x, o = (y * tw + x) * 4;
        for (let c = 0; c < 3; c++) {
          const base = c * P;
          d[o + c] = clamp255((data[base + a]! + data[base + a + 1]! + data[base + b]! + data[base + b + 1]!) / 4);
        }
        d[o + 3] = 255;
      }
    }
    f.outCtx.putImageData(img, 0, 0);
  } else {
    // Other sizes: build the 4x frame, then let the canvas scale it with high-quality smoothing.
    if (!f.big || f.big.width !== W || f.big.height !== H) {
      f.big = new OffscreenCanvas(W, H);
      f.bigCtx = f.big.getContext('2d')!;
    }
    const img = f.bigCtx!.createImageData(W, H);
    const d = img.data;
    for (let i = 0, o = 0; i < P; i++, o += 4) {
      d[o] = clamp255(data[i]!); d[o + 1] = clamp255(data[P + i]!); d[o + 2] = clamp255(data[2 * P + i]!); d[o + 3] = 255;
    }
    f.bigCtx!.putImageData(img, 0, 0);
    f.outCtx.drawImage(f.big, 0, 0, tw, th);
  }
  input.dispose();
  out.dispose();
  return f.outCanvas;
}

// ---------------------------------------------------------------- run
let current: { id: number; conversion: Conversion | null; canceled: boolean } | null = null;

/** Whole videos stream to the origin-private file system (OPFS), so a long result does not sit in memory. */
async function outputTarget(id: number): Promise<{ target: StreamTarget | BufferTarget; finish: (name: string) => Promise<File> }> {
  try {
    const root = await navigator.storage.getDirectory();
    for await (const [name] of (root as unknown as { entries(): AsyncIterable<[string, FileSystemHandle]> }).entries()) {
      if (name.startsWith(OPFS_PREFIX)) await root.removeEntry(name).catch(() => undefined);
    }
    const handle = await root.getFileHandle(`${OPFS_PREFIX}${id}.mp4`, { create: true });
    const writable = await handle.createWritable();
    return { target: new StreamTarget(writable as unknown as WritableStream, { chunked: true }), finish: async (name) => new File([await handle.getFile()], name, { type: 'video/mp4' }) };
  } catch {
    const target = new BufferTarget();
    return { target, finish: async (name) => new File([target.buffer!], name, { type: 'video/mp4' }) };
  }
}

async function run(req: RunRequest) {
  const { id, file, output: preset, seconds, modelBase } = req;
  current = { id, conversion: null, canceled: false };
  const ai = await session(id, modelBase);

  const input = new Input({ source: new BlobSource(file), formats: ALL_FORMATS });
  const track = await input.getPrimaryVideoTrack();
  if (!track) throw new Error('This file has no video track that can be read.');
  const w = await track.getDisplayWidth(), h = await track.getDisplayHeight();
  const { width: tw, height: th } = targetSize(w, h, preset);
  if (tw === w && th === h) throw new Error('This video is already 1080p or larger; the output is capped at 1080p.');

  const short = seconds !== null;
  const dest = short ? (() => { const target = new BufferTarget(); return { target, finish: async (name: string) => new File([target.buffer!], name, { type: 'video/mp4' }) }; })() : await outputTarget(id);
  const output = new Output({ format: new Mp4OutputFormat({ fastStart: short ? 'in-memory' : false }), target: dest.target });

  const times: number[] = [];
  let frames = 0;
  const conversion = await Conversion.init({
    input,
    output,
    trim: short ? { start: 0, end: seconds } : undefined,
    video: {
      codec: 'avc',
      quality: QUALITY_HIGH,
      forceTranscode: true,
      processedWidth: tw,
      processedHeight: th,
      process: async (sample: VideoSample) => {
        const t0 = performance.now();
        const canvas = await upscaleFrame(ai.session, sample, tw, th);
        if (frames > 0) times.push(performance.now() - t0); // the first frame includes shader compilation
        frames++;
        if (frames % 5 === 0) post({ type: 'progress', id, stage: 'frames', done: frames, msPerFrame: avg(times) });
        return canvas;
      },
    },
  });
  if (!conversion.isValid) {
    throw new Error(`This file can't be converted in this browser (${conversion.discardedTracks.map((d) => d.reason).join(', ') || 'unsupported codec'}).`);
  }
  current.conversion = conversion;
  conversion.onProgress = (p: number) => post({ type: 'progress', id, stage: 'frames', done: frames, total: p > 0 ? Math.round(frames / p) : undefined, msPerFrame: avg(times) });
  await conversion.execute();
  post({ type: 'progress', id, stage: 'finish' });
  const base = file.name.replace(/\.[^.]+$/, '');
  const result = await dest.finish(`${base}-${Math.min(tw, th)}p${short ? `-first-${seconds}s` : ''}.mp4`);
  post({ type: 'done', id, file: result, msPerFrame: avg(times), frames, backend: ai.backend, width: tw, height: th });
}

function avg(a: number[]): number {
  return a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0;
}

self.onmessage = async (e: MessageEvent<ToWorker>) => {
  const msg = e.data;
  if (msg.type === 'cancel') {
    if (current?.id === msg.id) {
      current.canceled = true;
      await current.conversion?.cancel().catch(() => undefined);
    }
    return;
  }
  try {
    await run(msg);
  } catch (err) {
    const canceled = current?.id === msg.id && current.canceled;
    post({ type: 'error', id: msg.id, message: canceled ? 'Canceled.' : err instanceof Error ? err.message : String(err), canceled });
  }
};
