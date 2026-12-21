import argparse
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

ROOT = Path(__file__).resolve().parent.parent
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
    mask = np.clip(1.0 - np.sqrt((x_grid - cx) ** 2 + (y_grid - cy) ** 2) / radius, 0, 1) ** 2
    return np.clip(arr.astype(np.float32) + mask[..., None] * rng.uniform(55, 130), 0, 255).astype(np.uint8)


def _render_task(task):
    idx, seed = task
    rng = random.Random(seed)
    text = sample_plate_text(rng)
    font_main, font_exp = rng.choice(_WORKER_FONTS)
    styles, weights = zip(*[(s[:3], s[3]) for s in PLATE_STYLES])
    bg, fg, ev_strip = rng.choices(styles, weights=weights)[0]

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
    return f"{out_path.relative_to(ROOT).as_posix()}\t{text}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-samples", type=int, default=15000)
    parser.add_argument("--real-oversample", type=int, default=3)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 2))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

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
                    mf.write(entry + "\n")

    val_path = ROOT / "data" / "val_list.txt"
    if val_path.exists() and val_path.stat().st_size > 0:
        train_synth = list(existing[: args.num_samples])
    else:
        val_n = min(500, max(50, args.num_samples // 10))
        val_path.write_text("\n".join(existing[:val_n]) + "\n", encoding="utf-8")
        train_synth = list(existing[val_n : args.num_samples])

    combined = list(train_synth)
    real_train_path = ROOT / "data" / "real_train_list.txt"
    if real_train_path.exists():
        real_lines = [l for l in real_train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        combined.extend(real_lines * args.real_oversample)

    random.Random(args.seed).shuffle(combined)
    (ROOT / "data" / "train_list.txt").write_text("\n".join(combined) + "\n", encoding="utf-8")
    print(f"[OK] train_list.txt ready ({len(combined)} lines).")


if __name__ == "__main__":
    main()
