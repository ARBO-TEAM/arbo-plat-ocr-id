# Plat-ID-PP-OCRv6-Small (Fast Local Starter v2 — FP32 ONNX)

Ultra-lightweight Indonesian license plate recognition model (`PP-OCRv6 Small rec`) for edge devices (Jetson, Raspberry Pi, CPU, Browser/WASM).
- **Output:** **FP32 ONNX only** (`plat_id_ppocrv6_small.onnx`, ~10–12 MB — no INT8 quantization so accuracy stays sharp).
- **Includes:** Position-aware Indonesian plate post-processor (Python & JS), standalone Browser WASM demo (`demo/index.html`), Hugging Face auto-publisher (`06_publish_hf.py` + `MODEL_CARD.md`), and Colab/Kaggle notebook.

---

## Fast Local Execution (Reuse Shared `.venv` & `PaddleOCR`)

If you already have a `.venv` (e.g. from `jawa-ppocrv6-small`) and `PaddleOCR`, reuse them to skip setup in < 10 seconds:
```bash
python run.py all --python /path/to/shared/.venv/bin/python --paddleocr-dir /path/to/PaddleOCR --skip-install
```

Or run completely standalone (auto-creates `.venv` + shallow-clones `PaddleOCR`):
```bash
python run.py all
```

### Quick Commands
- **5-minute dry run:** `python run.py all --num-samples 3000 --epochs 3`
- **Publish to Hugging Face:** `python run.py publish --repo-id arbo-team/plat-id-ppocrv6-small`
- **Test in Browser (WASM):** After `export`, run `python -m http.server 8080 -d demo` and open `http://localhost:8080`.
