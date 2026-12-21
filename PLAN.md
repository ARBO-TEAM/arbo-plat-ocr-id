# PLAN.md — Plat-ID-PP-OCRv6-Small (Fast & Concise v2)

- **Format:** FP32 ONNX only (`~10–12 MB`, NO INT8 quantization).
- **Budget:** 15,000 synthetic Indonesian plates + 3x real data (if in `data/kaggle_raw/`) | 12 epochs | AMP FP16 | `[3, 48, 192]`.
- **Time:** ~30–40 min on RTX 5060 Ti (~5 min with `--num-samples 3000 --epochs 3`).

## Checklist (`run.py`)
1. `python run.py setup` — Preflight, plate fonts + `output/plate_check.png`, real data split (optional).
2. `python run.py prep` — CTC weight surgery (auto-fetch HF `.pdparams` if missing) + 15k parallel synthetic plates (ignores bottom expiry row).
3. `python run.py train` — 12 epochs AMP FP16 (`batch_size: 64`, `num_workers: 4`, `use_shared_memory: false`).
4. `python run.py export` — Paddle -> **FP32 ONNX** -> 20-plate CPU smoke test (Raw vs Post-Processed Exact Match) + auto-copies model into `demo/`.
5. `python run.py publish --repo-id arbo-team/plat-id-ppocrv6-small` — Uploads FP32 ONNX, dict, post-processor & `MODEL_CARD.md` to Hugging Face.
