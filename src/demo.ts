// Demo page: choose a file → upscale the first 3 seconds (measures this computer's speed) → upscale the whole video.
import wasmUrl from '../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.jsep.wasm?url';
import { Upscaler, checkWebGPU, targetSize, type OutputPreset, type Progress } from './index.ts';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const fileInput = $<HTMLInputElement>('file');
const outputSel = $<HTMLSelectElement>('output');
const previewBtn = $<HTMLButtonElement>('preview');
const fullBtn = $<HTMLButtonElement>('full');
const cancelBtn = $<HTMLButtonElement>('cancel');
const bar = $<HTMLProgressElement>('bar');
const status = $('status');
const error = $('error');
const info = $('info');
const before = $<HTMLVideoElement>('before');
const after = $<HTMLVideoElement>('after');

const upscaler = new Upscaler();
let file: File | null = null;
let meta: { w: number; h: number; d: number } | null = null;
let gpuOk = false;
let controller: AbortController | null = null;
let msPerFrame: number | null = null; // measured by the last run on this computer
const urls: string[] = [];

const fmtTime = (s: number) => (s < 60 ? `${Math.max(1, Math.round(s))} s` : `${Math.floor(s / 60)} min ${String(Math.round(s % 60)).padStart(2, '0')} s`);

checkWebGPU().then((g) => {
  gpuOk = g !== 'none';
  $('gpu').textContent =
    g === 'fp16' ? 'WebGPU with shader-f16: the fast fp16 model will be used.'
    : g === 'fp32' ? 'WebGPU without shader-f16: falls back to the fp32 model, about 5 times slower.'
    : 'WebGPU is not available in this browser. Try a recent Chrome or Edge on a computer.';
  refresh();
});

function refresh() {
  const busy = controller !== null;
  const can = !!file && !!meta && gpuOk && !busy;
  let same = false;
  if (meta) {
    const t = targetSize(meta.w, meta.h, outputSel.value as OutputPreset);
    same = t.width === meta.w && t.height === meta.h;
    const est = msPerFrame ? ` · about ${fmtTime((meta.d * 30 * msPerFrame) / 1000)} for the whole video at the speed just measured (assuming 30 fps)` : '';
    info.textContent = same
      ? `${meta.w} × ${meta.h}: already 1080p or larger, nothing to upscale.`
      : `${meta.w} × ${meta.h} → ${t.width} × ${t.height}${t.capped ? ' (capped at 1080p)' : ''} · ${fmtTime(meta.d)}${est}`;
  }
  previewBtn.disabled = !can || same;
  fullBtn.disabled = !can || same;
  outputSel.disabled = busy;
  fileInput.disabled = busy;
  cancelBtn.hidden = !busy;
  bar.hidden = !busy;
}

function keep(blob: Blob) {
  const u = URL.createObjectURL(blob);
  urls.push(u);
  return u;
}

fileInput.addEventListener('change', () => {
  const f = fileInput.files?.[0];
  file = null; meta = null; msPerFrame = null; error.textContent = ''; status.textContent = ''; info.textContent = '';
  $('videos').hidden = true; $('download').hidden = true;
  urls.splice(0).forEach((u) => URL.revokeObjectURL(u));
  refresh();
  if (!f) return;
  const url = keep(f);
  const v = document.createElement('video');
  v.preload = 'metadata'; v.muted = true; v.src = url;
  v.onloadedmetadata = () => {
    file = f;
    meta = { w: v.videoWidth, h: v.videoHeight, d: v.duration };
    before.src = url;
    refresh();
  };
  v.onerror = () => { error.textContent = `This browser can't read ${f.name}. Try an MP4 (H.264) file.`; };
});
outputSel.addEventListener('change', refresh);

function showProgress(p: Progress, totalGuess: number) {
  if (p.stage === 'model') {
    bar.value = p.bytes ? (p.loaded ?? 0) / p.bytes : 0;
    status.textContent = `Downloading the model and runtime: ${((p.loaded ?? 0) / 1e6).toFixed(1)} of ${((p.bytes ?? 0) / 1e6).toFixed(1)} MB (first time only).`;
  } else if (p.stage === 'prepare') {
    bar.removeAttribute('value');
    status.textContent = 'Preparing the GPU…';
  } else if (p.stage === 'frames') {
    const total = p.total ?? totalGuess;
    bar.value = Math.min(1, (p.done ?? 0) / Math.max(1, total));
    const left = p.msPerFrame ? ` · about ${fmtTime(((total - (p.done ?? 0)) * p.msPerFrame) / 1000)} left` : '';
    status.textContent = `Frame ${p.done ?? 0} of about ${Math.round(total)}${p.msPerFrame ? ` · ${(p.msPerFrame / 1000).toFixed(2)} s per frame` : ''}${left}`;
  } else {
    bar.removeAttribute('value');
    status.textContent = 'Finishing the MP4…';
  }
}

async function start(seconds: number | undefined) {
  if (!file || !meta) return;
  error.textContent = '';
  controller = new AbortController();
  refresh();
  const t0 = performance.now();
  const totalGuess = (seconds ?? meta.d) * 30;
  try {
    const r = await upscaler.upscale(file, {
      output: outputSel.value as OutputPreset,
      seconds,
      wasmUrl,
      signal: controller.signal,
      onProgress: (p) => showProgress(p, totalGuess),
    });
    if (r.msPerFrame > 0) msPerFrame = r.msPerFrame;
    after.src = keep(r.file);
    $('afterCap').textContent = `Upscaled ${r.width} × ${r.height} · ${r.backend}`;
    $('videos').hidden = false;
    const link = $<HTMLAnchorElement>('link');
    link.href = after.src;
    link.download = r.file.name;
    link.textContent = `Download ${r.file.name} (${(r.file.size / 1e6).toFixed(1)} MB)`;
    $('download').hidden = false;
    status.textContent = `Done: ${r.frames} frames in ${fmtTime((performance.now() - t0) / 1000)}, ${(r.msPerFrame / 1000).toFixed(2)} s per frame (${r.backend}).`;
  } catch (e) {
    const err = e as Error;
    status.textContent = '';
    if (err.name !== 'AbortError') error.textContent = err.message;
  } finally {
    controller = null;
    refresh();
  }
}

previewBtn.addEventListener('click', () => start(3));
fullBtn.addEventListener('click', () => start(undefined));
cancelBtn.addEventListener('click', () => controller?.abort());
