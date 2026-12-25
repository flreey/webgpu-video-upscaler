# WebGPU video upscaler

Upscale a video entirely in the browser, on the user's own GPU. Nothing is uploaded.

**Live demo:** [tohd.video](https://tohd.video) runs this engine as its "AI enhance" mode ([architecture & full benchmark notes](https://tohd.video/open-source-video-upscaler)).  
**npm package:** [webgpu-video-upscaler](https://www.npmjs.com/package/webgpu-video-upscaler) · **AI 4K benchmarks:** [flreey/ai-video-upscaler-notes](https://github.com/flreey/ai-video-upscaler-notes) · **iPhone app:** [Offline 4K iPhone Upscaler](https://tohd.video/offline-4k-video-upscaler-iphone)

```
video file ──► mediabunny (demux + WebCodecs decode)
           ──► ONNX Runtime Web on WebGPU: Real-ESRGAN general-x4v3, whole frame, fp16 (fp32 fallback)
           ──► scale the 4x result to 2x or 1080p
           ──► mediabunny (WebCodecs H.264 encode + MP4 mux), original audio track kept
```

This is the "AI enhance" engine of the free in-browser tool at [ToHD](https://tohd.video), stripped down to the minimum: one Web Worker, a small promise API and a demo page. It is MIT licensed.

## Quick start

```bash
npm install
npm run dev
```

Open the printed URL in a recent Chrome or Edge on a computer, choose a short MP4, MOV or WebM, and click **Upscale first 3 seconds**. The first run downloads the model (2.4 MB, or 4.9 MB for fp32) and the ONNX Runtime WASM file (21.7 MB); the model is cached in Cache Storage after that.

No video at hand? This makes a 4-second 360p test clip with audio:

```bash
ffmpeg -f lavfi -i testsrc2=size=640x360:rate=30 -f lavfi -i sine=frequency=440 -t 4 -c:v libx264 -pix_fmt yuv420p -c:a aac -shortest test-360p.mp4
```

`npm run build` writes the demo as a static site to `dist/` with relative paths, so it can be served from any folder. It needs to be served over HTTPS or from `localhost` (WebGPU and OPFS require a secure context).

## Use it in your own page

Install from npm:

```bash
npm install webgpu-video-upscaler
```

Copy the two ONNX model files from `node_modules/webgpu-video-upscaler/models/` to a static folder your app serves (for example `public/models/`), then call `Upscaler`:

```ts
import { Upscaler, checkWebGPU } from 'webgpu-video-upscaler';

if ((await checkWebGPU()) === 'none') throw new Error('No WebGPU');

const upscaler = new Upscaler();
const controller = new AbortController();
const result = await upscaler.upscale(file, {
  output: '2x',          // or '1080p'
  seconds: 3,            // optional: only the first N seconds, e.g. as a speed test
  modelBase: '/models/', // folder with general-x4v3.fp16.onnx and general-x4v3.fp32.onnx (default: ./models/)
  // wasmUrl: '/ort/ort-wasm-simd-threaded.jsep.wasm', // optional; defaults to jsDelivr CDN for onnxruntime-web@1.20.1
  signal: controller.signal,
  onProgress: (p) => console.log(p.stage, p.done, p.total, p.msPerFrame),
});
// result.file is an H.264 MP4 File with the original audio; also msPerFrame, frames, backend, width, height.
```

The source is three files in `src/`: `engine.worker.ts` (the whole pipeline), `protocol.ts` (messages and output sizes) and `index.ts` (the main-thread API); `demo.ts` drives `index.html`. It depends only on `mediabunny` and `onnxruntime-web`. By default the worker loads `ort-wasm-simd-threaded.jsep.wasm` from jsDelivr, or you can pass your own self-hosted `wasmUrl`.

If you use Vite, exclude this package from dependency pre-bundling so Vite serves `engine.worker.js` cleanly in dev mode:

```ts
// vite.config.ts
export default {
  optimizeDeps: { exclude: ['webgpu-video-upscaler'] },
};
```

### How a frame is processed

1. mediabunny decodes the frame; it is drawn to an `OffscreenCanvas` (this applies the track's rotation).
2. RGBA bytes become a planar float tensor `[1, 3, h, w]` in `[0, 1]`.
3. ONNX Runtime runs general-x4v3 on the whole frame (no tiling) with the WebGPU execution provider. The fp16 model is used when the GPU adapter has `shader-f16`, otherwise the fp32 model.
4. For exactly 2x, each 2x2 block of the 4x result is averaged into the output. For other sizes the 4x frame is drawn to a canvas and scaled with `imageSmoothingQuality = 'high'`.
5. mediabunny encodes H.264 (`QUALITY_HIGH`) into MP4. Whole videos stream to the origin-private file system (OPFS), so the result is not held in memory; `seconds` runs stay in memory.

## Measured results

### Before and after (480p degraded source to 1080p, Real-ESRGAN `general-x4v3` fp16)

| Original (480p degraded) | WebGPU upscaled (1080p) |
| --- | --- |
| ![480p degraded frame before upscaling](https://tohd.video/img/cat-lowres-before.jpg) | ![1080p frame after WebGPU Real-ESRGAN upscaling](https://tohd.video/img/cat-lowres-after.jpg) |

All numbers come from tests on one machine: an Apple M2 Max (38-core GPU) in a Chromium-based browser with WebGPU, on 8 Nov 2026. No other devices have been measured yet.

**Model speed** (per frame, whole-frame inference plus pixel packing, no video decode or encode; the 1080p rows include the scale from 4x down to 1080p):

| Input | Output | general-x4v3 fp16 | general-x4v3 fp32 |
|---|---|---|---|
| 360p | 720p | 206 ms | 1,067–1,765 ms |
| 360p | 1080p | 200 ms | — |
| 480p | 1080p | 360 ms | — |
| 720p | 1080p | 830–870 ms | — |

fp16 gives the same output as fp32 (same PSNR in the test); the `Resize` node stays fp32, maximum difference 0.002.

**End to end** (this pipeline, decode + upscale + encode + mux), a 6-second 480p H.264 + AAC clip:

| Output | First 3 seconds | Whole clip | Per frame | File |
|---|---|---|---|---|
| 2x → 1708 × 960 | about 30 s | about 60 s | about 0.33 s | 10.1 MB, H.264 + AAC |
| 1080p → 1920 × 1080 | about 30 s | about 66 s | about 0.36 s | 12.5 MB, H.264 + AAC |

Decode, encode and muxing add almost nothing on top of the model, so the speed measured on the first 3 seconds predicts the whole video well. At 360p input that is roughly 3 minutes for a 30-second, 30 fps clip on this machine.

**What it improves**, from tests on four 1440p Pexels clips (face close-up, neon signs, cat, party) degraded and then upscaled, compared with a Lanczos resize:

| Input | Result |
|---|---|
| Low resolution (360p → 720p, 480p → 1080p) | Visibly sharper: text strokes, whiskers and eyelashes come back as clean lines. PSNR is lower than Lanczos, as usual for models that add detail |
| Slight defocus | Better on all four clips, by both PSNR and SSIM |
| 720p → 1080p | Small gain: slightly crisper edges, skin and fur slightly smoother |
| Heavy compression | Slightly better: blocks are smoothed, with a mild "smeared" look; lost detail does not come back |
| Motion blur | **Not fixed.** Numbers move a little, but the streaks stay |

Fine skin texture such as freckles can be smoothed out. Flicker matches the source in most tests; it rose slightly on high-contrast, detailed scenes (neon signs, a busy party).

## Limits

- **Needs WebGPU.** Recent Chrome or Edge on a computer. Without `shader-f16` it falls back to fp32, which was 5 to 8 times slower in the 360p test above (1,067–1,765 ms against 206 ms per frame). Phones and integrated laptop GPUs have not been measured and are expected to be much slower.
- **Output is capped at 1080p on the short side.** Inference always produces a 4x frame first, and larger outputs were not tested.
- **Inputs:** whatever mediabunny and the browser's WebCodecs can decode (MP4, MOV, WebM; H.264 is the safe choice). Tested with H.264 video and AAC audio.
- **Output:** H.264 in MP4. The audio track is carried over; only AAC has been tested.
- **The tab must stay open.** Background tabs run slower.
- The high-quality Real-ESRGAN x4plus model is not included: in the browser it only works tiled and takes 7–8 s per 360p frame.

## Model files

`public/models/` (published as `models/` in the npm package) holds two ONNX exports of Real-ESRGAN **realesr-general-x4v3** (SRVGGNetCompact, 32 conv layers, 4x):

| File | Size | SHA-256 |
|---|---|---|
| `general-x4v3.fp16.onnx` | 2,444,914 bytes | `e70106c2fee88ea7c22b4379c1f22a9ae8427d282e59b76aeefe031b59defe82` |
| `general-x4v3.fp32.onnx` | 4,866,396 bytes | `3439a9e4cd26c4cdfff28f82f00411a7a4f06e7f72a1efdc664479f1e2bf0690` |

- **Source weights:** `realesr-general-x4v3.pth` from the [Real-ESRGAN v0.2.5.0 release](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0) by Xintao Wang et al., SHA-256 `8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292`.
- **License:** BSD 3-Clause, from the Real-ESRGAN project. The full text is in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **Export:** `tools/export.py`, opset 17, dynamic height and width. The fp16 file computes in fp16 but keeps fp32 input and output, and keeps the `Resize` node in fp32. To rebuild:

  ```bash
  uv run --no-project --python 3.11 --with torch --with onnx --with onnxconverter-common --with onnxruntime --with onnxscript python -I tools/export.py <folder with the .pth> public/models
  ```

## License

The code in this repository is [MIT](LICENSE). Third-party components keep their own licenses, listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md):

| Component | Used for | License |
|---|---|---|
| [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) 1.20.1 | Runs the model on WebGPU | MIT |
| [mediabunny](https://github.com/Vanilagy/mediabunny) 1.65.2 | Demux, decode, encode, mux | MPL-2.0 (used unmodified) |
| [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) general-x4v3 weights | The model | BSD 3-Clause |

## Contributing

Issues and pull requests are welcome, but this is a small reference implementation with no support guarantee. Device speed reports (GPU, browser, input size, the `msPerFrame` the demo prints) are especially useful, since only one machine has been measured.

## Related browser tools built on this stack

Beyond the minimal MIT upscaler in this repo, the [ToHD](https://tohd.video) web suite packages additional local WebGPU/WebCodecs workflows and optional NVIDIA L40S cloud pipelines:

| Workflow | Local Browser (No Upload) | Cloud GPU / Batch Option | Page |
|---|---|---|---|
| **Open-source WebGPU architecture** | Full pipeline breakdown & M2 Max timings | Browser-only reference | [open-source-video-upscaler](https://tohd.video/open-source-video-upscaler) |
| **4K Video Upscaling** | Free browser 1080p & 4K (WebGPU) | NVIDIA L40S 4K (~3 min/min), 8K HEVC, 200-clip queue | [upscale-video-to-4k](https://tohd.video/upscale-video-to-4k) |
| **AI Video 4K (Veo, Wan, Kling, Seedance)** | Free local 4K preview & export | Standard 4K (`3 cr/s`) & FlashVSR+ Rebuild (`5 cr/s`) | [upscale-ai-video](https://tohd.video/upscale-ai-video) |
| **Topaz Video AI browser alternative** | Zero install, zero subscription | One-time credit packs from $6.99 | [topaz-video-ai-alternative](https://tohd.video/topaz-video-ai-alternative) |
| **HDR to SDR (iPhone Dolby Vision / HLG)** | Chrome GPU & Safari WebGL2 BT.1886 | 10-bit float FFmpeg `zscale + tonemap` | [hdr-to-sdr-video](https://tohd.video/hdr-to-sdr-video) |
| **Lossless Video Frame Extractor** | Exact original pixels, +/-1f stepping | One-tap handoff to AI Image Upscaler | [video-to-png](https://tohd.video/video-to-png) |
| **Target-Size Video Compression** | 1-pass WebCodecs + OPFS (8/10/25/50 MB) | Cloud 2-pass H.264 (+6 to +60 VMAF) | [compress-video](https://tohd.video/compress-video) |
| **Native Offline iPhone App (iOS 17+)** | 100% on-device Apple Neural Engine | Optional Cloud AI credit packs | [offline-4k-video-upscaler-iphone](https://tohd.video/offline-4k-video-upscaler-iphone) |

## Credits

Built by [ToHD](https://tohd.video). ToHD's free tool builds on it with a fast mode, a before/after preview, an Anime setting and free 4K output on a computer, plus optional cloud GPUs for phones and batches; this repository is only the browser AI pipeline.
