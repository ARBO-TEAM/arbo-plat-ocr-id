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
| CPU Latency | `5.09 ms/plate` avg (`5.80 ms` P95, ONNX Runtime CPU) |

## Measured Validation Results (FP32 ONNX CPU)

Evaluated on 500 disjoint synthetic Indonesian plates across all 6 plate styles (trained on 14,500 synthetic plates, 12 epochs, AMP FP16):

| Plate Category | Samples | Exact Match |
|---|---:|---:|
| White (New Private) | 230 | 97.4% (224/230) |
| Black (Old Private) | 172 | 96.5% (166/172) |
| Yellow (Public / Commercial) | 48 | 89.6% (43/48) |
| Red (Government) | 28 | 96.4% (27/28) |
| White + Blue Strip (EV) | 18 | 100.0% (18/18) |
| Black + Blue Strip (EV) | 4 | 100.0% (4/4) |
| **Total** | **500** | **96.4% (482/500)** |

Zero-shot real-plate checks on Wikimedia Commons Indonesian plate crops verified exact matches across all 5 color types: Red (`XX 1234 ABC`), Yellow (`B 1481 TUB`), White (`XX 1234 ABC`), White EV Blue Strip (`F 800 CLA`), and Black (`D 6112 AJ`, `AB 1895 KA`).
