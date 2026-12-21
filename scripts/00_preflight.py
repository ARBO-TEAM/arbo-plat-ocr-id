import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def main():
    errors, warnings = [], []
    print(f"=== Preflight (Plat-ID FP32) | Python {sys.version.split()[0]} ===")
    free_gb = shutil.disk_usage(ROOT).free / (1024 ** 3)
    if free_gb >= 5.0:
        print(f"[OK] Free disk: {free_gb:.1f} GB")
    else:
        errors.append(f"Low disk: {free_gb:.1f} GB (need >= 5 GB)")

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

if __name__ == "__main__":
    main()
