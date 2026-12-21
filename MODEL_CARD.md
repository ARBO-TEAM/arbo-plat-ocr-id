---
license: apache-2.0
language:
- id
tags:
- ocr
- anpr
- license-plate
- indonesia
- pp-ocrv6
- onnx
- edge-ai
- arbo-team
---

# plat-id-ppocrv6-small

Ultra-lightweight Indonesian License Plate (ANPR) recognition model fine-tuned from **PP-OCRv6 Small (`rec`)** and exported to **FP32 ONNX (~10–12 MB)** for fast, offline edge inference on CPU, Raspberry Pi, Jetson, and Browser (WASM).

## Highlights
- **Automatically ignores the bottom expiry date (`MM · YY`)** and outputs only the clean license plate string (e.g., `B 1234 XYZ`).
- **Supports all Indonesian plate variants:** White (new private), Black (old private), Yellow (public), Red (government), and EV blue-strip plates.
- **FP32 ONNX Precision:** Kept in FP32 (~10–12 MB) to avoid CTC accuracy degradation from INT8 quantization.
- **Built-in Position-Aware Post-Processor:** Includes `postprocess_plat.py` to fix common `0/O`, `1/I`, `5/S`, `8/B` confusions based on Indonesian plate grammar.

## Quick Usage (Python + ONNX Runtime)

```python
import cv2, numpy as np, onnxruntime as ort
from pathlib import Path
from postprocess_plat import normalize_plate

charset = ["<blank>"] + Path("plat_id_dict.txt").read_text().splitlines() + [" "]
sess = ort.InferenceSession("plat_id_ppocrv6_small.onnx", providers=["CPUExecutionProvider"])

img = cv2.imread("plate.jpg")
res = (cv2.resize(img, (256, 48)).astype(np.float32) / 255.0 - 0.5) / 0.5
x = np.transpose(res, (2, 0, 1))[None, ...]

preds = sess.run(None, {sess.get_inputs()[0].name: x})[0].argmax(axis=2)[0]
raw = "".join(charset[i] for j, i in enumerate(preds) if i != 0 and (j == 0 or i != preds[j-1]) and i < len(charset)).strip()
print("Raw :", raw)
print("Clean:", normalize_plate(raw))
```

## Model Specs
| Property | Value |
|---|---|
| Architecture | PP-OCRv6 Small (`PPLCNetV4` + `lightsvtr` + `CTC`) |
| Input Shape | `[1, 3, 48, 256]` (BGR, direct resize, normalized `[-1, 1]`) |
| Dictionary | 36 characters (`0-9`, `A-Z`) + space |
| Format | FP32 ONNX (`12.11 MB`, no INT8 quantization) |
| CPU Latency | `4.71 ms/plate` avg (ONNX Runtime CPU) |
| Training Dataset | [arbo-team/plat-id-ocr-synth-30k](https://huggingface.co/datasets/arbo-team/plat-id-ocr-synth-30k) (2-stage curriculum + v3 domain randomization) |

## Measured Validation Results (v3 FP32 ONNX CPU)

Evaluated on 500 disjoint v3 domain-randomized Indonesian plates (embossed metal, frames, loose YOLO crop jitter, glare, night lighting, motion blur, low-res CCTV downscaling):

| Plate Category | Samples | Exact Match |
|---|---:|---:|
| White (New Private) | 151 | 98.7% (149/151) |
| Black (Old Private) | 269 | 98.5% (265/269) |
| Yellow (Public / Commercial) | 46 | 100.0% (46/46) |
| Red (Government) | 17 | 100.0% (17/17) |
| White + Blue Strip (EV) | 10 | 100.0% (10/10) |
| Black + Blue Strip (EV) | 7 | 85.7% (6/7) |
| **Total** | **500** | **98.6% (493/500)** |

### Zero-Shot Real Indonesian Camera Photos (Wikimedia Commons)
- **6/7 exact match** on real camera crops across all plate types: Yellow (`B 1481 TUB`), White EV Vertical Blue Strip (`F 800 CLA`), Black Yogyakarta (`AB 2067 XB`, `AB 1895 KA`), Black Bandung (`D 6112 AJ`), and Black Jakarta (`B 6703 WJF`), ignoring the bottom expiry date (`MM · YY`).
- **Hard 200-plate CCTV/Night/Loose-Crop Stress Benchmark:** `88.5%` exact match (`90.0%` White, `90.0%` Yellow, `92.5%` EV Blue Strip).
