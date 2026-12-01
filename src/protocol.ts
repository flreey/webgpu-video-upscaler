// Messages between the main thread (index.ts) and the Web Worker (engine.worker.ts).

/** '2x' doubles width and height; '1080p' scales the short side to 1080. Output never goes above 1080 on the short side. */
export type OutputPreset = '2x' | '1080p';

export type RunRequest = {
  type: 'run';
  id: number;
  file: File;
  output: OutputPreset;
  /** Process only the first N seconds (kept in memory), or null for the whole video (streamed to OPFS when available). */
  seconds: number | null;
  /** Absolute URL of the folder that holds general-x4v3.fp16.onnx and general-x4v3.fp32.onnx. */
  modelBase: string;
  /** Optional URL of ort-wasm-simd-threaded.jsep.wasm (defaults to jsDelivr CDN for onnxruntime-web@1.20.1). */
  wasmUrl?: string;
};
export type CancelRequest = { type: 'cancel'; id: number };
export type ToWorker = RunRequest | CancelRequest;

export type Stage = 'model' | 'prepare' | 'frames' | 'finish';
export type Progress = {
  stage: Stage;
  /** Frames processed so far. */
  done?: number;
  /** Estimated total frames (from mediabunny's progress). */
  total?: number;
  /** Bytes downloaded / total bytes while the model and the WASM runtime load. */
  loaded?: number;
  bytes?: number;
  /** Average milliseconds per frame, the first frame (shader compilation) excluded. */
  msPerFrame?: number;
};

export type Backend = 'webgpu-fp16' | 'webgpu-fp32';
export type Result = { file: File; msPerFrame: number; frames: number; backend: Backend; width: number; height: number };

export type FromWorker =
  | ({ type: 'progress'; id: number } & Progress)
  | ({ type: 'done'; id: number } & Result)
  | { type: 'error'; id: number; message: string; canceled?: boolean };

/** Output size for a preset: even numbers, never above 1080 on the short side. */
export function targetSize(w: number, h: number, out: OutputPreset): { width: number; height: number; capped: boolean } {
  const short = Math.min(w, h);
  const even = (n: number) => Math.max(2, Math.round(n / 2) * 2);
  if (short >= 1080) return { width: even(w), height: even(h), capped: out === '2x' };
  const scale = out === '1080p' ? 1080 / short : Math.min(2, 1080 / short);
  let width = even(w * scale), height = even(h * scale);
  // Near 16:9 sources such as 854 × 480 land on 1922 × 1080; snap to the standard 1920 × 1080 (or 1080 × 1920).
  if (height === 1080 && Math.abs(width - 1920) <= 4) width = 1920;
  if (width === 1080 && Math.abs(height - 1920) <= 4) height = 1920;
  return { width, height, capped: out === '2x' && scale < 2 };
}
