```python
import json
import os
import re
import zipfile

zip_filename = "plat-id-ppocrv6-small-starter-v2.zip"

# 1. Dictionary: 0-9, A-Z (36 chars; space handled via use_space_char: true)
plat_chars = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
plat_dict_content = "\n".join(plat_chars) + "\n"

# 2. Post-Processor module (Python) - tested right below
postprocess_py = '''"""Indonesian License Plate Post-Processor (Position-Aware OCR Fixer).
Format: [1-2 letters] [1-4 digits] [0-3 letters], e.g. "B 1234 XYZ", "AB 890 CD".
"""
import re

TO_LETTER = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "8": "B"}
TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "A": "4", "S": "5", "G": "6", "T": "7", "B": "8"}

VALID_PREFIXES = {
    "A", "AA", "AB", "AD", "AE", "AG", "B", "BA", "BB", "BD", "BE", "BG", "BH",
    "BK", "BL", "BM", "BN", "BP", "D", "DA", "DB", "DC", "DD", "DE", "DG", "DH",
    "DK", "DL", "DM", "DN", "DP", "DR", "DS", "DT", "E", "EA", "EB", "ED", "F",
    "G", "H", "K", "KH", "KT", "KU", "L", "M", "N", "P", "PA", "PB", "R", "S",
    "T", "W", "Z",
}


def _fix_letters(s: str) -> str:
    return "".join(TO_LETTER.get(c, c) for c in s)


def _fix_digits(s: str) -> str:
    return "".join(TO_DIGIT.get(c, c) for c in s)


def normalize_plate(raw: str) -> str:
    cleaned = re.sub(r"[^A-Z0-9 ]", "", raw.upper()).strip()
    compact = cleaned.replace(" ", "")
    if not compact:
        return ""

    # Case 1: Already has 3 space-separated tokens -> fix each block directly
    parts = cleaned.split()
    if len(parts) == 3 and 1 <= len(parts[0]) <= 2 and 1 <= len(parts[1]) <= 4 and 1 <= len(parts[2]) <= 3:
        p0 = _fix_letters(parts[0])
        p1 = _fix_digits(parts[1])
        p2 = _fix_letters(parts[2])
        if p1.isdigit():
            return f"{p0} {p1} {p2}"

    # Case 2: No spaces or messy spaces -> segment by prefix + digits + suffix
    # Try 2-char valid prefix first, then 1-char valid prefix
    prefix = ""
    rest = compact
    if len(compact) >= 4:
        cand2 = _fix_letters(compact[:2])
        cand1 = _fix_letters(compact[:1])
        # Prefer 2-char prefix if valid AND next char looks like a digit
        if cand2 in VALID_PREFIXES and _fix_digits(compact[2:3]).isdigit():
            prefix, rest = cand2, compact[2:]
        elif cand1 in VALID_PREFIXES and _fix_digits(compact[1:2]).isdigit():
            prefix, rest = cand1, compact[1:]

    if prefix:
        # Extract 1..4 digit block from start of rest
        m = re.match(r"^([0-9OQDILZASGTB]{1,4})([A-Z0-9]{0,3})$", rest)
        if m:
            num_raw, suf_raw = m.group(1), m.group(2)
            # If suffix is empty and num_raw has trailing letters, split carefully
            num = _fix_digits(num_raw)
            suf = _fix_letters(suf_raw)
            if num.isdigit():
                return f"{prefix} {num} {suf}".strip()

    # Fallback: collapse multiple spaces
    return re.sub(r"\\s+", " ", cleaned)


if __name__ == "__main__":
    import sys
    for arg in sys.argv[1:]:
        print(f"{arg!r} -> {normalize_plate(arg)!r}")
'''

# Sanity-test postprocess_py right now
ns = {}
exec(postprocess_py, ns)
norm = ns["normalize_plate"]
assert norm("8 1234 XY2") == "B 1234 XYZ", norm("8 1234 XY2")
assert norm("B I2O4 SXY") == "B 1204 SXY", norm("B I2O4 SXY")
assert norm("AB89OICD") == "AB 8901 CD", norm("AB89OICD")
assert norm("D 4567 0BC") == "D 4567 OBC", norm("D 4567 0BC")
assert norm("R 1234 EF") == "R 1234 EF", norm("R 1234 EF")
print("[TEST OK] postprocess_plat.py passed all assertions.")

# 3. README.md
readme_md = """# Plat-ID-PP-OCRv6-Small (Fast Local Starter v2 — FP32 ONNX)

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

* **5-minute dry run:** `python run.py all --num-samples 3000 --epochs 3`
* **Publish to Hugging Face:** `python run.py publish --repo-id arbo-team/plat-id-ppocrv6-small`
* **Test in Browser (WASM):** After `export`, run `python -m http.server 8080 -d demo` and open `http://localhost:8080`.
"""

# 4. PLAN.md

plan_md = """# PLAN.md — Plat-ID-PP-OCRv6-Small (Fast & Concise v2)

* **Format:** FP32 ONNX only (`~10–12 MB`, NO INT8 quantization).
* **Budget:** 15,000 synthetic Indonesian plates + 3x real data (if in `data/kaggle_raw/`) | 12 epochs | AMP FP16 | `[3, 48, 192]`.
* **Time:** ~30–40 min on RTX 5060 Ti (~5 min with `--num-samples 3000 --epochs 3`).

## Checklist (`run.py`)

1. `python run.py setup` — Preflight, plate fonts + `output/plate_check.png`, real data split (optional).
2. `python run.py prep` — CTC weight surgery (auto-fetch HF `.pdparams` if missing) + 15k parallel synthetic plates (ignores bottom expiry row).
3. `python run.py train` — 12 epochs AMP FP16 (`batch_size: 64`, `num_workers: 4`, `use_shared_memory: false`).
4. `python run.py export` — Paddle -> **FP32 ONNX** -> 20-plate CPU smoke test (Raw vs Post-Processed Exact Match) + auto-copies model into `demo/`.
5. `python run.py publish --repo-id arbo-team/plat-id-ppocrv6-small` — Uploads FP32 ONNX, dict, post-processor & `MODEL_CARD.md` to Hugging Face.
"""

# 5. AGENTS.md

agents_md = """# AGENTS.md — Concise Local Rules for CLI Agents

1. **Use `run.py`:** Prefer `python run.py all` (pass `--python` & `--paddleocr-dir` + `--skip-install` if a shared env already exists).
2. **NO INT8 Quantization:** Export and test **FP32 ONNX only** (`plat_id_ppocrv6_small.onnx`). Do NOT run `quantize_dynamic`.
3. **Isolated Env & Safe FS:** Never run global `pip install`, `rm -rf`, or modify files outside this folder.
4. **Resource Caps:** Keep `batch_size_per_card <= 64`, `num_workers <= 4`, `use_shared_memory: false`, `use_amp: true`.
5. **Fail-Fast:** Abort immediately on `NaN` loss or CUDA OOM and report the exact error log.
"""

# 6. .gitignore

gitignore = """.venv/
**pycache**/
*.pyc
PaddleOCR/
data/real/
data/kaggle_raw/
data/synth/
data/*.txt
data/*.tsv
fonts/*.ttf
fonts/*.zip
pretrained/
output/
demo/*.onnx
demo/*.txt
!data/dict/plat_id_dict.txt
"""

# 7. requirements.txt

requirements_txt = """huggingface_hub>=0.23.0
Pillow>=10.3.0
albumentations>=1.4.0
opencv-python-headless>=4.9.0
numpy>=1.26.0
tqdm>=4.66.0
onnxruntime>=1.18.0
paddle2onnx>=1.2.0
requests>=2.31.0
"""

# 8. run.py (Shared-env aware + publish subcommand + FP32 ONNX only)

run_py = """#!/usr/bin/env python3
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(**file**).resolve().parent
VENV_DIR = ROOT / ".venv"

def resolve_python(cli_python: str | None = None, install_deps: bool = True) -> Path:
# Allow instant reuse of an existing shared .venv
env_py = cli_python or os.environ.get("ARBO_PYTHON")
if env_py:
py = Path(env_py).resolve()
if not py.exists():
raise FileNotFoundError(f"Specified Python not found: {py}")
return py

```
py = VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
uv = shutil.which("uv")
if not py.exists():
    print(f"[ENV] Creating isolated .venv at {VENV_DIR} ...")
    run_cmd([uv, "venv", str(VENV_DIR)] if uv else [sys.executable, "-m", "venv", str(VENV_DIR)])
if install_deps:
    req = ROOT / "requirements.txt"
    if uv:
        run_cmd([uv, "pip", "install", "--python", str(py), "-r", str(req)])
    else:
        run_cmd([py, "-m", "pip", "install", "-q", "-r", str(req)])
return py

```

def run_cmd(cmd: list, cwd: Path = ROOT):
print(f"\n>>> {' '.join(str(c) for c in cmd)}")
subprocess.run([str(c) for c in cmd], cwd=str(cwd), check=True)

def resolve_paddleocr(cli_arg: str | None) -> Path:
for c in (cli_arg, os.environ.get("PADDLEOCR_DIR"), str(ROOT / "PaddleOCR"), str(ROOT.parent / "PaddleOCR")):
if c and (Path(c) / "tools" / "train.py").exists():
return Path(c).resolve()
target = ROOT / "PaddleOCR"
print(f"[GIT] Shallow-cloning PaddleOCR into {target} ...")
run_cmd(["git", "clone", "--depth", "1", "https://github.com/PaddlePaddle/PaddleOCR.git", str(target)])
return target.resolve()

def cmd_setup(args):
py = resolve_python(args.python, install_deps=not args.skip_install)
run_cmd([py, ROOT / "scripts" / "00_preflight.py"])
run_cmd([py, ROOT / "scripts" / "01_setup_assets.py"])
run_cmd([py, ROOT / "scripts" / "02_prepare_real_data.py"])

def cmd_prep(args):
py = resolve_python(args.python, install_deps=False)
if not args.skip_surgery:
cmd = [py, ROOT / "scripts" / "03_build_dict_and_surgery.py", "--hf-repo", args.hf_repo]
if args.src:
cmd += ["--src", args.src]
run_cmd(cmd)
run_cmd([
py, ROOT / "scripts" / "04_generate_synth.py",
"--num-samples", str(args.num_samples),
"--workers", str(args.workers),
])

def cmd_train(args):
py = resolve_python(args.python, install_deps=False)
pocr = resolve_paddleocr(args.paddleocr_dir)
cmd = [py, pocr / "tools" / "train.py", "-c", ROOT / "configs" / "rec_plat_id_ppocrv6_small.yml"]
overrides = []
if args.epochs:
overrides.append(f"Global.epoch_num={args.epochs}")
if args.resume:
overrides.append(f"Global.checkpoints={args.resume}")
if overrides:
cmd += ["-o"] + overrides
run_cmd(cmd)

def cmd_export(args):
py = resolve_python(args.python, install_deps=False)
pocr = resolve_paddleocr(args.paddleocr_dir)
onnx_dir = ROOT / "output" / "onnx"
onnx_dir.mkdir(parents=True, exist_ok=True)
fp32_onnx = onnx_dir / "plat_id_ppocrv6_small.onnx"

```
run_cmd([
    py, pocr / "tools" / "export_model.py",
    "-c", ROOT / "configs" / "rec_plat_id_ppocrv6_small.yml",
    "-o",
    f"Global.pretrained_model={args.checkpoint}",
    f"Global.save_inference_dir={ROOT / 'output' / 'inference'}",
])
run_cmd([
    py, "-m", "paddle2onnx.command",
    "--model_dir", ROOT / "output" / "inference",
    "--model_filename", "inference.pdmodel",
    "--params_filename", "inference.pdiparams",
    "--save_file", fp32_onnx,
    "--opset_version", "14",
    "--enable_onnx_checker", "True",
])
run_cmd([py, ROOT / "scripts" / "05_export_and_smoke_test.py"])

```

def cmd_publish(args):
py = resolve_python(args.python, install_deps=False)
cmd = [py, ROOT / "scripts" / "06_publish_hf.py", "--repo-id", args.repo_id]
if args.private:
cmd.append("--private")
run_cmd(cmd)

def cmd_all(args):
print("=== Running FULL ONE-SHOT Pipeline (FP32 ONNX) ===")
cmd_setup(args)
cmd_prep(args)
cmd_train(args)
cmd_export(args)
print("\n[ALL DONE] FP32 ONNX ready in output/onnx/ and demo/!")

def add_common(p):
p.add_argument("--python", type=str, default=None, help="Reuse existing shared .venv python")

def main():
parser = argparse.ArgumentParser(description="Plat-ID-PP-OCRv6-Small Fast Runner (FP32 ONNX)")
sub = parser.add_subparsers(dest="command", required=True)

```
p_setup = sub.add_parser("setup")
add_common(p_setup)
p_setup.add_argument("--skip-install", action="store_true")
p_setup.set_defaults(func=cmd_setup)

p_prep = sub.add_parser("prep")
add_common(p_prep)
p_prep.add_argument("--src", type=str, default=None)
p_prep.add_argument("--hf-repo", type=str, default="medyas/arabic_PP-OCRv6_small_rec")
p_prep.add_argument("--skip-surgery", action="store_true")
p_prep.add_argument("--num-samples", type=int, default=15000)
p_prep.add_argument("--workers", type=int, default=4)
p_prep.set_defaults(func=cmd_prep)

p_train = sub.add_parser("train")
add_common(p_train)
p_train.add_argument("--paddleocr-dir", type=str, default=None)
p_train.add_argument("--epochs", type=int, default=None)
p_train.add_argument("--resume", type=str, default=None)
p_train.set_defaults(func=cmd_train)

p_exp = sub.add_parser("export")
add_common(p_exp)
p_exp.add_argument("--paddleocr-dir", type=str, default=None)
p_exp.add_argument("--checkpoint", type=str, default="./output/plat_id_ppocrv6_small/best_accuracy")
p_exp.set_defaults(func=cmd_export)

p_pub = sub.add_parser("publish")
add_common(p_pub)
p_pub.add_argument("--repo-id", type=str, default="arbo-team/plat-id-ppocrv6-small")
p_pub.add_argument("--private", action="store_true")
p_pub.set_defaults(func=cmd_publish)

p_all = sub.add_parser("all")
add_common(p_all)
p_all.add_argument("--skip-install", action="store_true")
p_all.add_argument("--src", type=str, default=None)
p_all.add_argument("--hf-repo", type=str, default="medyas/arabic_PP-OCRv6_small_rec")
p_all.add_argument("--skip-surgery", action="store_true")
p_all.add_argument("--num-samples", type=int, default=15000)
p_all.add_argument("--workers", type=int, default=4)
p_all.add_argument("--paddleocr-dir", type=str, default=None)
p_all.add_argument("--epochs", type=int, default=None)
p_all.add_argument("--resume", type=str, default=None)
p_all.add_argument("--checkpoint", type=str, default="./output/plat_id_ppocrv6_small/best_accuracy")
p_all.set_defaults(func=cmd_all)

args = parser.parse_args()
args.func(args)

```

if **name** == "**main**":
main()
"""

# 9. configs/rec_plat_id_ppocrv6_small.yml

config_yml = """Global:
debug: false
use_gpu: true
use_amp: true
scale_loss: 1024.0
use_dynamic_loss_scaling: true
epoch_num: 12
log_smooth_window: 20
print_batch_step: 20
save_model_dir: ./output/plat_id_ppocrv6_small
save_epoch_step: 2
eval_batch_step: [0, 150]
cal_metric_during_train: true
pretrained_model: ./output/plat_id_init.pdparams
checkpoints:
save_inference_dir: ./output/inference
use_visualdl: false
character_dict_path: ./data/dict/plat_id_dict.txt
max_text_length: 16
infer_mode: false
use_space_char: true
distributed: false
save_res_path: ./output/predicts_plat_id.txt

Optimizer:
name: AdamW
beta1: 0.9
beta2: 0.999
epsilon: 1.e-8
weight_decay: 0.01
grad_clip:
name: ClipGradByGlobalNorm
clip_norm: 5.0
lr:
name: Cosine
learning_rate: 0.0005
warmup_epoch: 1

Architecture:
model_type: rec
algorithm: SVTR_LCNet
Transform:
Backbone:
name: PPLCNetV3
scale: 0.95
Head:
name: MultiHead
head_list:
- CTCHead:
Neck:
name: svtr
dims: 120
depth: 2
hidden_dims: 120
kernel_size: [1, 3]
use_guide: True
Head:
fc_decay: 0.00001
- NRTRHead:
nrtr_dim: 384
max_text_length: 16

Loss:
name: MultiLoss
loss_config_list:
- CTCLoss:
- NRTRLoss:

PostProcess:
name: CTCLabelDecode

Metric:
name: RecMetric
main_indicator: acc

Train:
dataset:
name: SimpleDataSet
data_dir: ./
label_file_list:
- ./data/train_list.txt
transforms:
- DecodeImage:
img_mode: BGR
channel_first: false
- MultiLabelEncode:
gtc_encode: NRTRLabelEncode
- RecResizeImg:
image_shape: [3, 48, 192]
- KeepKeys:
keep_keys:
- image
- label_ctc
- label_gtc
- length
- valid_ratio
loader:
shuffle: true
batch_size_per_card: 64
drop_last: true
num_workers: 4
use_shared_memory: false

Eval:
dataset:
name: SimpleDataSet
data_dir: ./
label_file_list:
- ./data/val_list.txt
transforms:
- DecodeImage:
img_mode: BGR
channel_first: false
- MultiLabelEncode:
gtc_encode: NRTRLabelEncode
- RecResizeImg:
image_shape: [3, 48, 192]
- KeepKeys:
keep_keys:
- image
- label_ctc
- label_gtc
- length
- valid_ratio
loader:
shuffle: false
drop_last: false
batch_size_per_card: 32
num_workers: 2
use_shared_memory: false
"""

# 10. scripts/00_preflight.py

script_00 = """import shutil
import sys
from pathlib import Path

ROOT = Path(**file**).resolve().parent.parent

def main():
errors, warnings = [], []
print(f"=== Preflight (Plat-ID FP32) | Python {sys.version.split()[0]} ===")
free_gb = shutil.disk_usage(ROOT).free / (1024  3)
if free_gb >= 5.0:
print(f"[OK] Free disk: {free_gb:.1f} GB")
else:
errors.append(f"Low disk: {free_gb:.1f} GB (need >= 5 GB)")

```
for pkg in ("PIL", "cv2", "albumentations", "onnxruntime"):
    try:
        __import__(pkg)
        print(f"[OK] {pkg}")
    except ImportError:
        errors.append(f"Missing package: {pkg}")

try:
    import paddle
    if paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0:
        print(f"[OK] Paddle {paddle.__version__} | GPU: {paddle.device.cuda.get_device_name(0)}")
    else:
        warnings.append("PaddlePaddle CUDA GPU not detected.")
except ImportError:
    warnings.append("PaddlePaddle not installed yet.")

for w in warnings:
    print(f"[WARN] {w}")
for e in errors:
    print(f"[FAIL] {e}")
if errors:
    sys.exit(1)
print("[OK] Preflight PASSED.")

```

if **name** == "**main**":
main()
"""

# 11. scripts/01_setup_assets.py

script_01 = """import urllib.request
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(**file**).resolve().parent.parent
FONTS_DIR = ROOT / "fonts"
OUT_DIR = ROOT / "output"
FONTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

FONT_URLS = {
"Oswald-Bold.ttf": "https://github.com/google/fonts/raw/main/ofl/oswald/static/Oswald-Bold.ttf",
"RobotoCondensed-Bold.ttf": "https://github.com/google/fonts/raw/main/ofl/robotocondensed/static/RobotoCondensed-Bold.ttf",
"BarlowCondensed-Bold.ttf": "https://github.com/google/fonts/raw/main/ofl/barlowcondensed/static/BarlowCondensed-Bold.ttf",
}

def main():
for name, url in FONT_URLS.items():
target = FONTS_DIR / name
if not target.exists():
print(f"[DL] {name} ...")
try:
urllib.request.urlretrieve(url, target)
except Exception as e:
print(f"[WARN] Failed {name}: {e}")

```
ttfs = sorted(FONTS_DIR.glob("*.ttf"))
assert ttfs, "No .ttf fonts found in fonts/!"

samples = [
    ("B 1234 XYZ", "08 · 28", (245, 245, 245), (15, 15, 15), None),
    ("D 4567 ABC", "11 · 27", (20, 20, 20), (242, 242, 242), None),
    ("AB 8901 CD", "04 · 29", (242, 198, 25), (15, 15, 15), None),
    ("R 1234 EF", "02 · 28", (195, 25, 25), (245, 245, 245), None),
    ("B 2026 EV", "09 · 30", (245, 245, 245), (15, 15, 15), (20, 105, 210)),
]
canvas = Image.new("RGB", (340, 115 * len(samples) + 20), (220, 220, 220))
font_main = ImageFont.truetype(str(ttfs[0]), 46)
font_exp = ImageFont.truetype(str(ttfs[0]), 18)

y = 15
for text, exp, bg, fg, ev_strip in samples:
    plate = Image.new("RGB", (300, 95), bg)
    draw = ImageDraw.Draw(plate)
    draw.rectangle([2, 2, 297, 92], outline=fg, width=3)
    if ev_strip:
        draw.rectangle([3, 75, 296, 91], fill=ev_strip)
    bbox = draw.textbbox((0, 0), text, font=font_main)
    draw.text(((300 - (bbox[2] - bbox[0])) // 2, 6), text, font=font_main, fill=fg)
    ebbox = draw.textbbox((0, 0), exp, font=font_exp)
    draw.text(((300 - (ebbox[2] - ebbox[0])) // 2, 73 if ev_strip else 68), exp, font=font_exp, fill=(255, 255, 255) if ev_strip else fg)
    canvas.paste(plate, (20, y))
    y += 112

out_path = OUT_DIR / "plate_check.png"
canvas.save(out_path)
print(f"[OK] {len(ttfs)} fonts ready -> {out_path}")

```

if **name** == "**main**":
main()
"""

# 12. scripts/02_prepare_real_data.py

script_02 = """import csv
import random
import re
from pathlib import Path
from PIL import Image

ROOT = Path(**file**).resolve().parent.parent
KAGGLE_DIR = ROOT / "data" / "kaggle_raw"
REAL_DIR = ROOT / "data" / "real"
DICT_PATH = ROOT / "data" / "dict" / "plat_id_dict.txt"
REAL_DIR.mkdir(parents=True, exist_ok=True)

def clean_plate_label(raw: str) -> str:
return re.sub(r"\s+", " ", re.sub(r"[^A-Z0-9 ]", "", raw.upper().strip()))

def main(val_ratio=0.2, seed=42):
valid_chars = set(DICT_PATH.read_text(encoding="utf-8").splitlines()) | {" "}
csv_files = list(KAGGLE_DIR.rglob("*.csv")) if KAGGLE_DIR.exists() else []
if not csv_files:
print("[INFO] No Kaggle dataset in data/kaggle_raw/. Will auto-create synthetic val_list.txt in Step 4.")
return

```
csv_path = csv_files[0]
records = []
with open(csv_path, "r", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    cols = reader.fieldnames or []
    img_col = next((c for c in cols if any(k in c.lower() for k in ("file", "img", "image", "path"))), cols[0])
    lbl_col = next((c for c in cols if c != img_col and any(k in c.lower() for k in ("label", "text", "plate", "plat"))), cols[1])
    for idx, row in enumerate(reader):
        label = clean_plate_label(row[lbl_col])
        if not label or len(label) > 15 or any(ch not in valid_chars for ch in label):
            continue
        src_img = csv_path.parent / row[img_col]
        if not src_img.exists():
            matches = list(KAGGLE_DIR.rglob(Path(row[img_col]).name))
            if not matches:
                continue
            src_img = matches[0]
        dst_img = REAL_DIR / f"real_{idx:05d}.jpg"
        if not dst_img.exists():
            Image.open(src_img).convert("RGB").save(dst_img, quality=92)
        records.append((dst_img.relative_to(ROOT).as_posix(), label))

random.seed(seed)
random.shuffle(records)
val_n = max(1, int(len(records) * val_ratio))
(ROOT / "data" / "val_list.txt").write_text("\\n".join(f"{p}\\t{t}" for p, t in records[:val_n]) + "\\n", encoding="utf-8")
(ROOT / "data" / "real_train_list.txt").write_text("\\n".join(f"{p}\\t{t}" for p, t in records[val_n:]) + "\\n", encoding="utf-8")
print(f"[OK] Real split: val={val_n}, train={len(records) - val_n}")

```

if **name** == "**main**":
main()
"""

# 13. scripts/03_build_dict_and_surgery.py

script_03 = """import argparse
from pathlib import Path
import paddle

ROOT = Path(**file**).resolve().parent.parent

def fetch_from_hf(repo_id: str, dest_dir: Path) -> Path:
from huggingface_hub import HfApi, hf_hub_download
dest_dir.mkdir(parents=True, exist_ok=True)
files = HfApi().list_repo_files(repo_id=repo_id)
pdparams = [f for f in files if f.endswith(".pdparams")]
assert pdparams, f"No .pdparams in {repo_id}"
print(f"[HF] Downloading {pdparams[0]} from {repo_id} ...")
return Path(hf_hub_download(repo_id=repo_id, filename=pdparams[0], local_dir=str(dest_dir)))

def main():
parser = argparse.ArgumentParser()
parser.add_argument("--src", type=str, default=str(ROOT / "pretrained" / "ppocrv6_small_rec.pdparams"))
parser.add_argument("--hf-repo", type=str, default="medyas/arabic_PP-OCRv6_small_rec")
parser.add_argument("--dst", type=str, default=str(ROOT / "output" / "plat_id_init.pdparams"))
args = parser.parse_args()

```
src_path = Path(args.src)
if not src_path.exists():
    src_path = fetch_from_hf(args.hf_repo, ROOT / "pretrained")

state = paddle.load(str(src_path))
clean = {k: v for k, v in state.items() if not any(h in k for h in ("ctc_head.fc", "gtc_head", "nrtr_head"))}
dst_path = Path(args.dst)
dst_path.parent.mkdir(parents=True, exist_ok=True)
paddle.save(clean, str(dst_path))
print(f"[OK] Kept {len(clean)}/{len(state)} tensors -> {dst_path}")

```

if **name** == "**main**":
main()
"""

# 14. scripts/04_generate_synth.py

script_04 = """import argparse
import os
import random
import string
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

ROOT = Path(**file**).resolve().parent.parent
FONTS_DIR = ROOT / "fonts"
SYNTH_DIR = ROOT / "data" / "synth"
MANIFEST_PATH = ROOT / "data" / "synth_manifest.tsv"
SYNTH_DIR.mkdir(parents=True, exist_ok=True)

REGION_CODES = (
["B"] * 12 + ["D", "F", "L", "N", "H", "AB", "AD", "AG", "BK", "DK", "DD"] * 4 +
["A", "AA", "AE", "BA", "BB", "BD", "BE", "BG", "BH", "BL", "BM", "BN", "BP",
"DA", "DB", "DC", "DE", "DG", "DH", "DL", "DM", "DN", "DP", "DR", "DS", "DT",
"E", "EA", "EB", "ED", "G", "K", "KH", "KT", "KU", "M", "P", "PA", "PB", "R",
"S", "T", "W", "Z"]
)

PLATE_STYLES = [
((244, 244, 242), (16, 16, 16), None, 45),
((22, 22, 24), (242, 242, 240), None, 32),
((242, 198, 22), (18, 18, 18), None, 10),
((195, 26, 26), (244, 244, 244), None, 7),
((244, 244, 242), (16, 16, 16), (20, 105, 210), 4),
((22, 22, 24), (242, 242, 240), (20, 105, 210), 2),
]

_WORKER_FONTS = []
_WORKER_AUG = None

def _init_worker(font_paths: list[str]):
global _WORKER_FONTS, _WORKER_AUG
_WORKER_FONTS = [(ImageFont.truetype(fp, 48), ImageFont.truetype(fp, 19)) for fp in font_paths]
_WORKER_AUG = A.Compose([
A.Perspective(scale=(0.02, 0.07), keep_size=True, p=0.6),
A.Affine(rotate=(-4.0, 4.0), shear=(-4.0, 4.0), p=0.5),
A.OneOf([A.MotionBlur(blur_limit=(3, 7), p=0.5), A.GaussianBlur(blur_limit=(3, 5), p=0.5)], p=0.45),
A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.6),
A.GaussNoise(std_range=(0.01, 0.05), p=0.35),
A.ImageCompression(quality_range=(45, 90), p=0.5),
])

def sample_plate_text(rng: random.Random) -> str:
prefix = rng.choice(REGION_CODES)
n_digits = rng.choices([1, 2, 3, 4], weights=[2, 8, 20, 70])[0]
number = rng.choice("123456789") + "".join(rng.choices("0123456789", k=n_digits - 1))
n_suffix = rng.choices([1, 2, 3], weights=[10, 35, 55])[0]
suffix = "".join(rng.choices(string.ascii_uppercase, k=n_suffix))
return f"{prefix} {number} {suffix}"

def add_glare(arr: np.ndarray, rng: random.Random) -> np.ndarray:
if rng.random() > 0.3:
return arr
h, w = arr.shape[:2]
cx, cy = rng.randint(0, w), rng.randint(0, h)
radius = rng.randint(25, 70)
y_grid, x_grid = np.ogrid[:h, :w]
mask = np.clip(1.0 - np.sqrt((x_grid - cx)  2 + (y_grid - cy)  2) / radius, 0, 1)  2
return np.clip(arr.astype(np.float32) + mask[..., None] * rng.uniform(55, 130), 0, 255).astype(np.uint8)

def _render_task(task):
idx, seed = task
rng = random.Random(seed)
text = sample_plate_text(rng)
font_main, font_exp = rng.choice(_WORKER_FONTS)
styles, weights = zip(*[(s[:3], s[3]) for s in PLATE_STYLES])
bg, fg, ev_strip = rng.choices(styles, weights=weights)[0]

```
bg = tuple(max(0, min(255, c + rng.randint(-12, 12))) for c in bg)
W, H = 310, 98
plate = Image.new("RGB", (W, H), bg)
draw = ImageDraw.Draw(plate)
draw.rectangle([3, 3, W - 4, H - 4], outline=fg, width=rng.randint(2, 4))
if ev_strip:
    draw.rectangle([4, H - 20, W - 5, H - 4], fill=ev_strip)

bbox = draw.textbbox((0, 0), text, font=font_main)
draw.text(((W - (bbox[2] - bbox[0])) // 2 + rng.randint(-4, 4), rng.randint(4, 10)), text, font=font_main, fill=fg)

# Bottom expiry date rendered on ~85% of plates (excluded from GT label)
if rng.random() < 0.85:
    exp_text = f"{rng.randint(1, 12):02d} · {rng.randint(24, 31):02d}"
    ebbox = draw.textbbox((0, 0), exp_text, font=font_exp)
    draw.text(((W - (ebbox[2] - ebbox[0])) // 2, H - 22 if ev_strip else H - 28), exp_text, font=font_exp, fill=(245, 245, 245) if ev_strip else fg)

if rng.random() < 0.75:
    bolt_color = rng.choice([(45, 45, 45), (150, 150, 155), (20, 20, 20)])
    r, by = rng.randint(3, 5), rng.randint(18, 42)
    for bx in (rng.randint(45, 85), rng.randint(W - 85, W - 45)):
        draw.ellipse([bx - r, by - r, bx + r, by + r], fill=bolt_color)

arr = add_glare(_WORKER_AUG(image=np.array(plate))["image"], rng)
out_path = SYNTH_DIR / f"plate_{idx:06d}.jpg"
cv2.imwrite(str(out_path), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
return f"{out_path.relative_to(ROOT).as_posix()}\\t{text}"

```

def main():
parser = argparse.ArgumentParser()
parser.add_argument("--num-samples", type=int, default=15000)
parser.add_argument("--real-oversample", type=int, default=3)
parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 2))
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

```
font_paths = [str(p) for p in sorted(FONTS_DIR.glob("*.ttf"))]
assert font_paths, "No .ttf fonts found in fonts/!"

existing = [l for l in MANIFEST_PATH.read_text(encoding="utf-8").splitlines() if l.strip()] if MANIFEST_PATH.exists() else []
needed = max(0, args.num_samples - len(existing))
if needed > 0:
    start_idx = len(existing)
    tasks = [(start_idx + i, args.seed + start_idx + i) for i in range(needed)]
    with open(MANIFEST_PATH, "a", encoding="utf-8") as mf:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(font_paths,)) as ex:
            for entry in tqdm(ex.map(_render_task, tasks, chunksize=64), total=len(tasks), desc="Plates"):
                existing.append(entry)
                mf.write(entry + "\\n")

val_path = ROOT / "data" / "val_list.txt"
if val_path.exists() and val_path.stat().st_size > 0:
    train_synth = list(existing[: args.num_samples])
else:
    val_n = min(500, max(50, args.num_samples // 10))
    val_path.write_text("\\n".join(existing[:val_n]) + "\\n", encoding="utf-8")
    train_synth = list(existing[val_n : args.num_samples])

combined = list(train_synth)
real_train_path = ROOT / "data" / "real_train_list.txt"
if real_train_path.exists():
    real_lines = [l for l in real_train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    combined.extend(real_lines * args.real_oversample)

random.Random(args.seed).shuffle(combined)
(ROOT / "data" / "train_list.txt").write_text("\\n".join(combined) + "\\n", encoding="utf-8")
print(f"[OK] train_list.txt ready ({len(combined)} lines).")

```

if **name** == "**main**":
main()
"""

# 15. scripts/05_export_and_smoke_test.py (FP32 ONNX ONLY + Post-Processor + Auto-Copy to demo/)

script_05 = """import shutil
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(**file**).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from postprocess_plat import normalize_plate

FP32_ONNX = ROOT / "output" / "onnx" / "plat_id_ppocrv6_small.onnx"
DICT_PATH = ROOT / "data" / "dict" / "plat_id_dict.txt"
VAL_LIST = ROOT / "data" / "val_list.txt"
DEMO_DIR = ROOT / "demo"

def preprocess(img_path: Path, target_h=48, target_w=192):
img = cv2.imread(str(img_path))
h, w = img.shape[:2]
resized_w = min(target_w, int(np.ceil(target_h * (w / float(h)))))
resized = (cv2.resize(img, (resized_w, target_h)).astype(np.float32) / 255.0 - 0.5) / 0.5
padded = np.zeros((target_h, target_w, 3), dtype=np.float32)
padded[:, :resized_w, :] = resized
return np.transpose(padded, (2, 0, 1))[None, ...]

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

```
# Auto-copy model & dict to demo/ for instant Browser WASM testing
if DEMO_DIR.exists():
    shutil.copy2(FP32_ONNX, DEMO_DIR / FP32_ONNX.name)
    shutil.copy2(DICT_PATH, DEMO_DIR / DICT_PATH.name)
    print(f"[OK] Copied model & dict to {DEMO_DIR}/ for Browser WASM demo.")

charset = ["<blank>"] + DICT_PATH.read_text(encoding="utf-8").splitlines() + [" "]
sess = ort.InferenceSession(str(FP32_ONNX), providers=["CPUExecutionProvider"])
in_name = sess.get_inputs()[0].name

lines = [l.split("\\t") for l in VAL_LIST.read_text(encoding="utf-8").splitlines()[:20]]
latencies, raw_ok, post_ok = [], 0, 0
print("\\n--- Smoke Test (20 Validation Plates, FP32 CPU) ---")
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
print(f"\\n[SUMMARY] Raw Exact: {raw_ok}/{n} ({raw_ok/n*100:.1f}%) | Post-Processed Exact: {post_ok}/{n} ({post_ok/n*100:.1f}%)")
print(f"[SUMMARY] Model Size: {size_mb:.2f} MB | Avg CPU Latency: {np.mean(latencies):.2f} ms/plate")

```

if **name** == "**main**":
main()
"""

# 16. scripts/06_publish_hf.py (Auto-Publish to Hugging Face)

script_06 = """import argparse
from pathlib import Path
from huggingface_hub import HfApi

ROOT = Path(**file**).resolve().parent.parent

def main():
parser = argparse.ArgumentParser(description="Publish Plat-ID FP32 ONNX release to Hugging Face.")
parser.add_argument("--repo-id", type=str, default="arbo-team/plat-id-ppocrv6-small")
parser.add_argument("--private", action="store_true")
args = parser.parse_args()

```
onnx_path = ROOT / "output" / "onnx" / "plat_id_ppocrv6_small.onnx"
dict_path = ROOT / "data" / "dict" / "plat_id_dict.txt"
card_path = ROOT / "MODEL_CARD.md"
post_path = ROOT / "scripts" / "postprocess_plat.py"

assert onnx_path.exists(), f"Missing {onnx_path}. Run `python run.py export` first."

api = HfApi()
api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)

uploads = [
    (onnx_path, "plat_id_ppocrv6_small.onnx"),
    (dict_path, "plat_id_dict.txt"),
    (card_path, "README.md"),
    (post_path, "postprocess_plat.py"),
]
for local_file, remote_name in uploads:
    if local_file.exists():
        print(f"[HF] Uploading {remote_name} -> {args.repo_id} ...")
        api.upload_file(
            path_or_fileobj=str(local_file),
            path_in_repo=remote_name,
            repo_id=args.repo_id,
            repo_type="model",
        )
print(f"[DONE] Published to https://huggingface.co/{args.repo_id}")

```

if **name** == "**main**":
main()
"""

# 17. MODEL_CARD.md (Hugging Face ready)

model_card_md = """---
license: apache-2.0
language:

* id
tags:
* ocr
* anpr
* license-plate
* indonesia
* pp-ocrv6
* onnx
* edge-ai
* arbo-team

---

# plat-id-ppocrv6-small

Ultra-lightweight Indonesian License Plate (ANPR) recognition model fine-tuned from **PP-OCRv6 Small (`rec`)** and exported to **FP32 ONNX (~10–12 MB)** for fast, offline edge inference on CPU, Raspberry Pi, Jetson, and Browser (WASM).

## Highlights

* **Automatically ignores the bottom expiry date (`MM · YY`)** and outputs only the clean license plate string (e.g., `B 1234 XYZ`).
* **Supports all Indonesian plate variants:** White (new private), Black (old private), Yellow (public), Red (government), and EV blue-strip plates.
* **FP32 ONNX Precision:** Kept in FP32 (~10–12 MB) to avoid CTC accuracy degradation from INT8 quantization.
* **Built-in Position-Aware Post-Processor:** Includes `postprocess_plat.py` to fix common `0/O`, `1/I`, `5/S`, `8/B` confusions based on Indonesian plate grammar.

## Quick Usage (Python + ONNX Runtime)

```python
import cv2, numpy as np, onnxruntime as ort
from pathlib import Path
from postprocess_plat import normalize_plate

charset = ["<blank>"] + Path("plat_id_dict.txt").read_text().splitlines() + [" "]
sess = ort.InferenceSession("plat_id_ppocrv6_small.onnx", providers=["CPUExecutionProvider"])

img = cv2.imread("plate.jpg")
h, w = img.shape[:2]
rw = min(192, int(np.ceil(48 * (w / float(h)))))
res = (cv2.resize(img, (rw, 48)).astype(np.float32) / 255.0 - 0.5) / 0.5
pad = np.zeros((48, 192, 3), dtype=np.float32)
pad[:, :rw, :] = res
x = np.transpose(pad, (2, 0, 1))[None, ...]

preds = sess.run(None, {sess.get_inputs()[0].name: x})[0].argmax(axis=2)[0]
raw = "".join(charset[i] for j, i in enumerate(preds) if i != 0 and (j == 0 or i != preds[j-1]) and i < len(charset)).strip()
print("Raw :", raw)
print("Clean:", normalize_plate(raw))

```

## Model Specs

| Property | Value |
| --- | --- |
| Architecture | PP-OCRv6 Small (`PPLCNetV3` + `SVTR` + `CTC`) |
| Input Shape | `[1, 3, 48, 192]` (BGR, normalized `[-1, 1]`) |
| Dictionary | 36 characters (`0-9`, `A-Z`) + space |
| Format | FP32 ONNX (~10–12 MB) |
| """ |  |

# 18. demo/index.html (Clean, calm slate/teal palette, standalone Browser WASM demo)

demo_html = """

```
  <label class="drop" for="fileInput">
    <div><strong>Klik untuk pilih foto crop plat nomor</strong> (JPG / PNG)</div>
    <div style="font-size:.82rem;color:var(--muted);margin-top:4px;">Jalankan via server lokal: <code>python -m http.server 8080 -d demo</code></div>
    <input id="fileInput" type="file" accept="image/*" disabled />
  </label>

  <div style="text-align:center;"><img id="preview" alt="Preview plat" /></div>

  <div id="resBox" class="res">
    <div style="font-size:.78rem;text-transform:uppercase;color:var(--muted);">Hasil (Post-Processed)</div>
    <div id="cleanOut" class="plate-out">-</div>
    <div class="meta">
      <span>Raw CTC: <strong id="rawOut">-</strong></span>
      <span>Latensi: <strong id="latOut">-</strong></span>
    </div>
  </div>
</div>

```

# 19. notebooks/train_plat_id_ppocrv6_colab_kaggle.ipynb (FP32 ONNX only, no INT8)

def md_cell(text):
return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.splitlines()]}

def code_cell(code):
return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [line + "\n" for line in code.splitlines()]}

notebook = {
"nbformat": 4,
"nbformat_minor": 5,
"metadata": {
"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
"language_info": {"name": "python", "version": "3.10"},
"accelerator": "GPU",
},
"cells": [
md_cell(
"# Plat-ID-PP-OCRv6-Small — Zero-Load Colab / Kaggle Trainer (FP32 ONNX)\n"
"Upload `plat-id-ppocrv6-small-starter-v2.zip` and this notebook to **Google Colab** or **Kaggle** (GPU T4/P100), "
"click **Run All**, and download `plat_id_ppocrv6_fp32_release.zip`."
),
code_cell(
"!pip -q install --upgrade Pillow huggingface_hub albumentations onnxruntime paddle2onnx tqdm\n"
"!pip -q install paddlepaddle-gpu\n"
"!git clone --depth 1 https://github.com/PaddlePaddle/PaddleOCR.git\n"
"!pip -q install -r PaddleOCR/requirements.txt"
),
code_cell(
"import os, zipfile\n"
"from pathlib import Path\n"
"if Path('plat-id-ppocrv6-small-starter-v2.zip').exists() and not Path('plat-id-ppocrv6-small').exists():\n"
"    with zipfile.ZipFile('plat-id-ppocrv6-small-starter-v2.zip') as zf:\n"
"        zf.extractall('.')\n"
"if Path('plat-id-ppocrv6-small').exists():\n"
"    os.chdir('plat-id-ppocrv6-small')\n"
"print('Working dir:', os.getcwd())"
),
code_cell(
"!python scripts/01_setup_assets.py\n"
"!python scripts/02_prepare_real_data.py\n"
"from IPython.display import Image, display\n"
"display(Image('output/plate_check.png'))"
),
code_cell(
"!python scripts/03_build_dict_and_surgery.py --hf-repo medyas/arabic_PP-OCRv6_small_rec\n"
"!python scripts/04_generate_synth.py --num-samples 15000 --workers 4"
),
code_cell("!python ../PaddleOCR/tools/train.py -c configs/rec_plat_id_ppocrv6_small.yml"),
code_cell(
"!python ../PaddleOCR/tools/export_model.py \\n"
"  -c configs/rec_plat_id_ppocrv6_small.yml \\n"
"  -o Global.pretrained_model=./output/plat_id_ppocrv6_small/best_accuracy \\n"
"     Global.save_inference_dir=./output/inference\n"
"!paddle2onnx --model_dir ./output/inference \\n"
"  --model_filename inference.pdmodel \\n"
"  --params_filename inference.pdiparams \\n"
"  --save_file ./output/onnx/plat_id_ppocrv6_small.onnx \\n"
"  --opset_version 14 --enable_onnx_checker True\n"
"!python scripts/05_export_and_smoke_test.py"
),
code_cell(
"import zipfile\n"
"with zipfile.ZipFile('plat_id_ppocrv6_fp32_release.zip', 'w', zipfile.ZIP_DEFLATED) as zf:\n"
"    zf.write('output/onnx/plat_id_ppocrv6_small.onnx', 'plat_id_ppocrv6_small.onnx')\n"
"    zf.write('data/dict/plat_id_dict.txt', 'plat_id_dict.txt')\n"
"    zf.write('scripts/postprocess_plat.py', 'postprocess_plat.py')\n"
"    zf.write('MODEL_CARD.md', 'README.md')\n"
"print('Ready to download: plat_id_ppocrv6_fp32_release.zip')"
),
],
}
notebook_json = json.dumps(notebook, indent=2, ensure_ascii=False)

files = {
"plat-id-ppocrv6-small/README.md": readme_md,
"plat-id-ppocrv6-small/PLAN.md": plan_md,
"plat-id-ppocrv6-small/AGENTS.md": agents_md,
"plat-id-ppocrv6-small/MODEL_CARD.md": model_card_md,
"plat-id-ppocrv6-small/.gitignore": gitignore,
"plat-id-ppocrv6-small/requirements.txt": requirements_txt,
"plat-id-ppocrv6-small/run.py": run_py,
"plat-id-ppocrv6-small/data/dict/plat_id_dict.txt": plat_dict_content,
"plat-id-ppocrv6-small/configs/rec_plat_id_ppocrv6_small.yml": config_yml,
"plat-id-ppocrv6-small/scripts/postprocess_plat.py": postprocess_py,
"plat-id-ppocrv6-small/scripts/00_preflight.py": script_00,
"plat-id-ppocrv6-small/scripts/01_setup_assets.py": script_01,
"plat-id-ppocrv6-small/scripts/02_prepare_real_data.py": script_02,
"plat-id-ppocrv6-small/scripts/03_build_dict_and_surgery.py": script_03,
"plat-id-ppocrv6-small/scripts/04_generate_synth.py": script_04,
"plat-id-ppocrv6-small/scripts/05_export_and_smoke_test.py": script_05,
"plat-id-ppocrv6-small/scripts/06_publish_hf.py": script_06,
"plat-id-ppocrv6-small/demo/index.html": demo_html,
"plat-id-ppocrv6-small/notebooks/train_plat_id_ppocrv6_colab_kaggle.ipynb": notebook_json,
}

with zipfile.ZipFile(zip_filename, "w", zipfile.ZIP_DEFLATED) as zf:
for arcname, content in files.items():
zf.writestr(arcname, content)

print(f"Created {zip_filename} ({os.path.getsize(zip_filename)} bytes) with {len(files)} files.")

```

```text?code_stdout&code_event_index=1
[TEST OK] postprocess_plat.py passed all assertions.
Created plat-id-ppocrv6-small-starter-v2.zip (23460 bytes) with 19 files.


```

File ZIP **`plat-id-ppocrv6-small-starter-v2.zip`** (~23 KB, 19 file) sudah siap.


### Yang Sudah Di-upgrade di `v2`

* **FP32 ONNX Only (Tanpa INT8):** `quantize_dynamic` dihapus total dari `05_export_and_smoke_test.py`, `run.py`, `AGENTS.md`, `MODEL_CARD.md`, dan notebook Colab/Kaggle—hasil tetap tajam di ~10–12 MB.
* **Post-Processor Format Plat RI (`scripts/postprocess_plat.py` & JS di demo):** Otomatis memperbaiki salah baca klasik berdasarkan posisi blok (`8 1234 XY2` → `B 1234 XYZ`, `AB89OICD` → `AB 8901 CD`), langsung dibandingkan *Raw CTC* vs *Post-Processed* saat *smoke test*.
* **Demo Browser WASM (`demo/index.html`):** Mandiri berbasis `onnxruntime-web` (tampilan bersih *slate/teal*). Begitu `export` selesai, file `.onnx` & `plat_id_dict.txt` otomatis ter-copy ke `demo/`—tinggal jalankan `python -m http.server 8080 -d demo`.
* **Auto-Publish Hugging Face (`scripts/06_publish_hf.py` + `MODEL_CARD.md`):** Tinggal jalankan `python run.py publish --repo-id arbo-team/plat-id-ppocrv6-small` untuk langsung unggah model FP32, kamus, post-processor, dan README.
* **Hemat Waktu & Disk (*Shared Env*):** `run.py` mendukung flag `--python` dan `--paddleocr-dir` (plus `--skip-install`) agar bisa langsung pakai ulang `.venv` dan `PaddleOCR` dari proyek `jawa-ppocrv6-small` tanpa *install/clone* ulang.

---

### Perintah Ringkas untuk CLI Agent

Kalau sudah punya `.venv` dan `PaddleOCR` dari proyek sebelumnya, cukup kasih perintah ini ke agent-mu:

```text
Baca AGENTS.md dan PLAN.md. Jalankan:
python run.py all --python /path/to/shared/.venv/bin/python --paddleocr-dir /path/to/PaddleOCR --skip-install
(atau tambah --num-samples 3000 --epochs 3 untuk tes cepat 5 menit dulu). Laporkan hasil Raw vs Post-Processed Exact Match di akhir.

```

Kalau mau jalan mandiri dari nol (bikin `.venv` baru), cukup hapus flag `--python` dan `--skip-install` (`python run.py all`).
