# AGENTS.md — Concise Local Rules for CLI Agents

1. **Use `run.py`:** Prefer `python run.py all` (pass `--python` & `--paddleocr-dir` + `--skip-install` if a shared env already exists).
2. **NO INT8 Quantization:** Export and test **FP32 ONNX only** (`plat_id_ppocrv6_small.onnx`). Do NOT run `quantize_dynamic`.
3. **Isolated Env & Safe FS:** Never run global `pip install`, `rm -rf`, or modify files outside this folder.
4. **Resource Caps:** Keep `batch_size_per_card <= 64`, `num_workers <= 4`, `use_shared_memory: false`, `use_amp: true`.
5. **Fail-Fast:** Abort immediately on `NaN` loss or CUDA OOM and report the exact error log.
