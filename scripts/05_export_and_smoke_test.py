import shutil
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from postprocess_plat import normalize_plate

FP32_ONNX = ROOT / "output" / "onnx" / "plat_id_ppocrv6_small.onnx"
DICT_PATH = ROOT / "data" / "dict" / "plat_id_dict.txt"
VAL_LIST = ROOT / "data" / "val_list.txt"
DEMO_DIR = ROOT / "demo"


def preprocess(img_path: Path, target_h=48, target_w=256):
    img = cv2.imread(str(img_path))
    resized = (cv2.resize(img, (target_w, target_h)).astype(np.float32) / 255.0 - 0.5) / 0.5
    return np.transpose(resized, (2, 0, 1))[None, ...]


def ctc_decode(preds, charset):
    idxs = preds.argmax(axis=2)[0]
    chars, prev = [], -1
    for i in idxs:
        if i != 0 and i != prev and i < len(charset):
            chars.append(charset[i])
        prev = i
    return "".join(chars).strip()


def main():
    assert FP32_ONNX.exists(), f"Missing {FP32_ONNX}"
    size_mb = FP32_ONNX.stat().st_size / 1e6
    print(f"[OK] FP32 ONNX ready: {size_mb:.2f} MB (INT8 skipped by design)")

    # Auto-copy model & dict to demo/ for instant Browser WASM testing
    if DEMO_DIR.exists():
        shutil.copy2(FP32_ONNX, DEMO_DIR / FP32_ONNX.name)
        shutil.copy2(DICT_PATH, DEMO_DIR / DICT_PATH.name)
        print(f"[OK] Copied model & dict to {DEMO_DIR}/ for Browser WASM demo.")

    charset = ["<blank>"] + DICT_PATH.read_text(encoding="utf-8").splitlines() + [" "]
    sess = ort.InferenceSession(str(FP32_ONNX), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    lines = [l.split("\t") for l in VAL_LIST.read_text(encoding="utf-8").splitlines()[:20]]
    latencies, raw_ok, post_ok = [], 0, 0
    print("\n--- Smoke Test (20 Validation Plates, FP32 CPU) ---")
    for rel_path, gt in lines:
        x = preprocess(ROOT / rel_path)
        t0 = time.perf_counter()
        out = sess.run(None, {in_name: x})[0]
        latencies.append((time.perf_counter() - t0) * 1000)
        raw = ctc_decode(out, charset)
        fixed = normalize_plate(raw)
        raw_ok += int(raw == gt)
        post_ok += int(fixed == gt)
        tag = "OK" if fixed == gt else "XX"
        print(f"[{tag}] GT: {gt:<12} | RAW: {raw:<12} | POST: {fixed}")

    n = max(1, len(lines))
    print(f"\n[SUMMARY] Raw Exact: {raw_ok}/{n} ({raw_ok/n*100:.1f}%) | Post-Processed Exact: {post_ok}/{n} ({post_ok/n*100:.1f}%)")
    print(f"[SUMMARY] Model Size: {size_mb:.2f} MB | Avg CPU Latency: {np.mean(latencies):.2f} ms/plate")


if __name__ == "__main__":
    main()
