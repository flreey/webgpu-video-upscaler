"""Export Real-ESRGAN realesr-general-x4v3 to ONNX for the browser: fp32, and fp16 compute with fp32 input/output.

  uv run --no-project --python 3.11 --with torch --with onnx --with onnxconverter-common --with onnxruntime --with onnxscript python -I export.py <weights_dir> <out_dir>

<weights_dir> must contain realesr-general-x4v3.pth from https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0
(SHA-256 8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292). The weights are BSD 3-Clause (Real-ESRGAN).
"""
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxconverter_common import float16


class SRVGGNetCompact(nn.Module):
    def __init__(self, num_feat=64, num_conv=32, upscale=4):
        super().__init__()
        self.upscale = upscale
        body = [nn.Conv2d(3, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
        for _ in range(num_conv):
            body += [nn.Conv2d(num_feat, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
        body.append(nn.Conv2d(num_feat, 3 * upscale * upscale, 3, 1, 1))
        self.body = nn.ModuleList(body)
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x):
        out = x
        for layer in self.body:
            out = layer(out)
        return self.upsampler(out) + F.interpolate(x, scale_factor=self.upscale, mode="nearest")


MODELS = {"general-x4v3": 32}  # name -> number of conv layers

w_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)
for name, convs in MODELS.items():
    state = torch.load(w_dir / f"realesr-{name}.pth", map_location="cpu", weights_only=True)
    state = state.get("params_ema", state.get("params", state))
    m = SRVGGNetCompact(num_conv=convs).eval()
    m.load_state_dict(state)
    fp32 = out_dir / f"{name}.fp32.onnx"
    x = torch.rand(1, 3, 64, 64)
    torch.onnx.export(m, x, str(fp32), input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {2: "h", 3: "w"}, "output": {2: "h4", 3: "w4"}}, opset_version=17, dynamo=False)
    model = onnx.load(str(fp32))
    half = float16.convert_float_to_float16(model, keep_io_types=True, op_block_list=["Resize"])
    fp16 = out_dir / f"{name}.fp16.onnx"
    onnx.save(half, str(fp16))
    ref = m(x).detach().numpy()
    for p in (fp32, fp16):
        got = ort.InferenceSession(str(p)).run(None, {"input": x.numpy()})[0]
        print(f"{p.name}: {p.stat().st_size / 1e6:.2f} MB, max abs err vs torch {np.abs(got - ref).max():.4f}")
