#!/usr/bin/env python3
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / ".venv"


def resolve_python(cli_python: str | None = None, install_deps: bool = True) -> Path:
    # Allow instant reuse of an existing shared .venv
    env_py = cli_python or os.environ.get("ARBO_PYTHON")
    if env_py:
        py = Path(env_py).resolve()
        if not py.exists():
            raise FileNotFoundError(f"Specified Python not found: {py}")
        return py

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


def run_cmd(cmd: list, cwd: Path = ROOT, env: dict | None = None):
    print(f"\n>>> {' '.join(str(c) for c in cmd)}")
    subprocess.run([str(c) for c in cmd], cwd=str(cwd), env=env, check=True)


def _can_import_paddle2onnx(py: Path) -> bool:
    res = subprocess.run(
        [str(py), "-c", "import paddle2onnx.command"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return res.returncode == 0


def resolve_onnx_python(main_py: Path, cli_onnx_python: str | None) -> tuple[Path, bool]:
    env_onnx_py = cli_onnx_python or os.environ.get("ARBO_ONNX_PYTHON")
    if env_onnx_py:
        py = Path(env_onnx_py).resolve()
        if not py.exists():
            raise FileNotFoundError(f"Specified ONNX Python not found: {py}")
        return py, False

    if _can_import_paddle2onnx(main_py):
        return main_py, True

    rel_py = Path("Scripts/python.exe") if os.name == "nt" else Path("bin/python")
    candidates = [
        main_py.parent.parent.parent / ".venv-onnx" / rel_py,
        ROOT / ".venv-onnx" / rel_py,
    ]
    for cand in candidates:
        if cand.exists() and _can_import_paddle2onnx(cand):
            return cand.resolve(), False

    raise RuntimeError(
        "paddle2onnx is not available in the main Python environment and no working .venv-onnx was found. "
        "Pass --onnx-python <path-to-python> or set ARBO_ONNX_PYTHON."
    )


def _resolve_checkpoint(ckpt: str) -> str:
    resolved = ckpt[:-len(".pdparams")] if ckpt.endswith(".pdparams") else ckpt
    if (ROOT / f"{resolved}.pdparams").exists():
        return resolved
    fallback = "./output/plat_id_ppocrv6_small/latest"
    if Path(resolved).name == "best_accuracy" and (ROOT / f"{fallback}.pdparams").exists():
        print(f"[WARN] Checkpoint {resolved}.pdparams not found; falling back to {fallback}")
        return fallback
    return resolved


def _detect_exported_model_filename(inference_dir: Path) -> str:
    for name in ("inference.json", "inference.pdmodel"):
        if (inference_dir / name).exists():
            return name
    raise FileNotFoundError(f"Neither inference.json nor inference.pdmodel found in {inference_dir}")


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
    synth_cmd = [
        py, ROOT / "scripts" / "04_generate_synth.py",
        "--num-samples", str(args.num_samples),
        "--workers", str(args.workers),
    ]
    if getattr(args, "fresh", False):
        synth_cmd.append("--fresh")
    run_cmd(synth_cmd)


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
    env = os.environ.copy()
    env.setdefault("FLAGS_enable_pir_api", "1")
    run_cmd(cmd, env=env)


def cmd_export(args):
    py = resolve_python(args.python, install_deps=False)
    export_py, export_uses_gpu = resolve_onnx_python(py, args.onnx_python)
    pocr = resolve_paddleocr(args.paddleocr_dir)
    inference_dir = ROOT / "output" / "inference"
    onnx_dir = ROOT / "output" / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    fp32_onnx = onnx_dir / "plat_id_ppocrv6_small.onnx"
    checkpoint = _resolve_checkpoint(args.checkpoint)

    env = os.environ.copy()
    env.setdefault("FLAGS_enable_pir_api", "1")

    overrides = [
        f"Global.pretrained_model={checkpoint}",
        f"Global.save_inference_dir={inference_dir}",
    ]
    if not export_uses_gpu:
        overrides.append("Global.use_gpu=false")

    run_cmd([
        export_py, pocr / "tools" / "export_model.py",
        "-c", ROOT / "configs" / "rec_plat_id_ppocrv6_small.yml",
        "-o", *overrides,
    ], env=env)

    model_filename = _detect_exported_model_filename(inference_dir)
    run_cmd([
        export_py, "-m", "paddle2onnx.command",
        "--model_dir", inference_dir,
        "--model_filename", model_filename,
        "--params_filename", "inference.pdiparams",
        "--save_file", fp32_onnx,
        "--opset_version", "14",
        "--enable_auto_update_opset", "True",
        "--optimize_tool", "None",
        "--enable_onnx_checker", "True",
    ], env=env)
    run_cmd([py, ROOT / "scripts" / "05_export_and_smoke_test.py"])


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
    p_prep.add_argument("--fresh", action="store_true")
    p_prep.set_defaults(func=cmd_prep)

    p_train = sub.add_parser("train")
    add_common(p_train)
    p_train.add_argument("--paddleocr-dir", type=str, default=None)
    p_train.add_argument("--epochs", type=int, default=None)
    p_train.add_argument("--resume", type=str, default=None)
    p_train.set_defaults(func=cmd_train)

    p_exp = sub.add_parser("export")
    add_common(p_exp)
    p_exp.add_argument("--onnx-python", type=str, default=None, help="Python executable with paddle2onnx installed")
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
    p_all.add_argument("--onnx-python", type=str, default=None, help="Python executable with paddle2onnx installed")
    p_all.add_argument("--skip-install", action="store_true")
    p_all.add_argument("--src", type=str, default=None)
    p_all.add_argument("--hf-repo", type=str, default="medyas/arabic_PP-OCRv6_small_rec")
    p_all.add_argument("--skip-surgery", action="store_true")
    p_all.add_argument("--num-samples", type=int, default=15000)
    p_all.add_argument("--workers", type=int, default=4)
    p_all.add_argument("--fresh", action="store_true")
    p_all.add_argument("--paddleocr-dir", type=str, default=None)
    p_all.add_argument("--epochs", type=int, default=None)
    p_all.add_argument("--resume", type=str, default=None)
    p_all.add_argument("--checkpoint", type=str, default="./output/plat_id_ppocrv6_small/best_accuracy")
    p_all.set_defaults(func=cmd_all)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
