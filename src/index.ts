// Main-thread API. All the work happens in engine.worker.ts; this file only starts the worker and
// turns its messages into a promise.
import type { FromWorker, OutputPreset, Progress, Result, ToWorker } from './protocol.js';

export { targetSize } from './protocol.js';
export type { Backend, OutputPreset, Progress, Result, Stage } from './protocol.js';

export type UpscaleOptions = {
  /** '2x' (default) or '1080p'. The output is never larger than 1080 on the short side. */
  output?: OutputPreset;
  /** Process only the first N seconds, e.g. 3 for a quick preview that measures this computer's speed. */
  seconds?: number;
  /** Folder URL that holds general-x4v3.fp16.onnx and general-x4v3.fp32.onnx. Default: ./models/ next to the page. */
  modelBase?: string;
  /** Optional URL of ort-wasm-simd-threaded.jsep.wasm. Defaults to jsDelivr CDN for onnxruntime-web@1.20.1. */
  wasmUrl?: string;
  onProgress?: (p: Progress) => void;
  signal?: AbortSignal;
};

/**
 * What the browser can do: 'fp16' (fast path), 'fp32' (WebGPU without shader-f16, about 5x slower),
 * or 'none' (no WebGPU; the upscaler can't run).
 */
export async function checkWebGPU(): Promise<'fp16' | 'fp32' | 'none'> {
  try {
    const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<{ features: Set<string> } | null> } }).gpu;
    const ad = gpu ? await gpu.requestAdapter() : null;
    return !ad ? 'none' : ad.features.has('shader-f16') ? 'fp16' : 'fp32';
  } catch {
    return 'none';
  }
}

export class Upscaler {
  private worker: Worker | null = null;
  private nextId = 0;
  private pending = new Map<number, { resolve: (r: Result) => void; reject: (e: Error) => void; onProgress?: (p: Progress) => void }>();

  private engine(): Worker {
    if (this.worker) return this.worker;
    const w = new Worker(new URL('./engine.worker.ts', import.meta.url), { type: 'module' });
    w.onmessage = (e: MessageEvent<FromWorker>) => {
      const m = e.data;
      const job = this.pending.get(m.id);
      if (!job) return;
      if (m.type === 'progress') {
        const { type: _t, id: _i, ...p } = m;
        job.onProgress?.(p);
      } else if (m.type === 'done') {
        this.pending.delete(m.id);
        const { type: _t, id: _i, ...r } = m;
        job.resolve(r);
      } else {
        this.pending.delete(m.id);
        job.reject(Object.assign(new Error(m.message), { name: m.canceled ? 'AbortError' : 'Error' }));
      }
    };
    w.onerror = (e) => {
      for (const job of this.pending.values()) job.reject(new Error(`The upscaler worker stopped (${e.message || 'worker error'}).`));
      this.pending.clear();
      this.worker = null;
    };
    this.worker = w;
    return w;
  }

  /** Upscales a video file (MP4, MOV or WebM) and resolves with an H.264 MP4 that keeps the audio track. */
  upscale(file: File, opts: UpscaleOptions = {}): Promise<Result> {
    const id = ++this.nextId;
    const modelBase = new URL(opts.modelBase ?? 'models/', document.baseURI).href;
    return new Promise<Result>((resolve, reject) => {
      if (opts.signal?.aborted) return reject(new DOMException('Canceled.', 'AbortError'));
      this.pending.set(id, { resolve, reject, onProgress: opts.onProgress });
      opts.signal?.addEventListener('abort', () => this.engine().postMessage({ type: 'cancel', id } satisfies ToWorker), { once: true });
      const wasmUrl = opts.wasmUrl ? new URL(opts.wasmUrl, document.baseURI).href : undefined;
      const msg: ToWorker = { type: 'run', id, file, output: opts.output ?? '2x', seconds: opts.seconds ?? null, modelBase, wasmUrl };
      this.engine().postMessage(msg);
    });
  }

  /** Stops the worker and frees the GPU session. */
  dispose() {
    this.worker?.terminate();
    this.worker = null;
    for (const job of this.pending.values()) job.reject(new DOMException('Disposed.', 'AbortError'));
    this.pending.clear();
  }
}
