import argparse
import os
import random
import string
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import NamedTuple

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


class PlateStyle(NamedTuple):
    bg: tuple[int, int, int]
    fg: tuple[int, int, int]
    ev_strip: tuple[int, int, int] | None
    weight: int


PLATE_STYLES = [
    PlateStyle((244, 244, 242), (16, 16, 16), None, 32),
    PlateStyle((22, 22, 24), (242, 242, 240), None, 28),
    PlateStyle((242, 198, 22), (18, 18, 18), None, 18),
    PlateStyle((195, 26, 26), (244, 244, 244), None, 10),
    PlateStyle((244, 244, 242), (16, 16, 16), (20, 105, 210), 8),
    PlateStyle((22, 22, 24), (242, 242, 240), (20, 105, 210), 4),
]
_PLATE_WEIGHTS = [s.weight for s in PLATE_STYLES]

_BORDER_COLORS = [
    (18, 18, 22), (35, 36, 40), (78, 82, 88), (135, 138, 142),
    (185, 188, 192), (32, 42, 62), (90, 28, 28), (34, 58, 44), (150, 142, 128),
]

_WORKER_FONTS = []
_WORKER_AUG = None


def _init_worker(font_paths: list[str]):
    global _WORKER_FONTS, _WORKER_AUG
    _WORKER_FONTS = [(ImageFont.truetype(fp, 48), ImageFont.truetype(fp, 19)) for fp in font_paths]
    _WORKER_AUG = A.Compose([
        A.Perspective(scale=(0.02, 0.065), keep_size=True, p=0.6),
        A.Affine(rotate=(-8.0, 8.0), shear=(-5.0, 5.0), p=0.6),
        A.OneOf([
            A.MotionBlur(blur_limit=(3, 7), p=0.5),
            A.GaussianBlur(blur_limit=(3, 5), p=0.5),
        ], p=0.5),
        A.Downscale(scale_range=(0.40, 0.78), p=0.35),
        A.RandomBrightnessContrast(brightness_limit=(-0.38, 0.22), contrast_limit=0.25, p=0.7),
        A.GaussNoise(std_range=(0.01, 0.05), p=0.35),
        A.ImageCompression(quality_range=(35, 90), p=0.5),
    ])


def sample_plate_text(rng: random.Random) -> str:
    prefix = rng.choice(REGION_CODES)
    n_digits = rng.choices([1, 2, 3, 4], weights=[2, 8, 20, 70])[0]
    number = rng.choice("123456789") + "".join(rng.choices("0123456789", k=n_digits - 1))
    n_suffix = rng.choices([1, 2, 3], weights=[10, 35, 55])[0]
    suffix = "".join(rng.choices(string.ascii_uppercase, k=n_suffix))
    return f"{prefix} {number} {suffix}"


def _jitter_rgb(color: tuple[int, int, int], delta: int, rng: random.Random) -> tuple[int, int, int]:
    return tuple(max(0, min(255, c + rng.randint(-delta, delta))) for c in color)


def _apply_dirt_smudges(arr: np.ndarray, rng: random.Random) -> np.ndarray:
    if rng.random() >= 0.30:
        return arr
    h, w = arr.shape[:2]
    out = arr.astype(np.float32)
    for _ in range(rng.randint(1, 3)):
        cx, cy = rng.randint(0, w - 1), rng.randint(0, h - 1)
        rx, ry = rng.randint(8, 28), rng.randint(6, 18)
        x0, x1 = max(0, cx - rx), min(w, cx + rx + 1)
        y0, y1 = max(0, cy - ry), min(h, cy + ry + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        dist = ((xx - cx) / float(rx)) ** 2 + ((yy - cy) / float(ry)) ** 2
        alpha = np.clip(1.0 - dist, 0.0, 1.0) * rng.uniform(0.18, 0.45)
        dirt = np.array(_jitter_rgb((72, 64, 52), 20, rng), dtype=np.float32)
        out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1.0 - alpha[..., None]) + dirt * alpha[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _apply_crop_jitter(arr: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = arr.shape[:2]
    roll = rng.random()
    if roll < 0.45:
        sides = [rng.random() < 0.7 for _ in range(4)]
        if not any(sides):
            sides[rng.randrange(4)] = True
        top = rng.randint(max(1, int(h * 0.03)), max(2, int(h * 0.15))) if sides[0] else 0
        bottom = rng.randint(max(1, int(h * 0.03)), max(2, int(h * 0.15))) if sides[1] else 0
        left = rng.randint(max(1, int(w * 0.03)), max(2, int(w * 0.15))) if sides[2] else 0
        right = rng.randint(max(1, int(w * 0.03)), max(2, int(w * 0.15))) if sides[3] else 0
        border = _jitter_rgb(rng.choice(_BORDER_COLORS), 12, rng)
        return cv2.copyMakeBorder(arr, top, bottom, left, right, cv2.BORDER_CONSTANT, value=border)
    if roll < 0.60:
        t = rng.randint(2, 5)
        b = rng.randint(2, 5)
        l = rng.randint(2, 5)
        r = rng.randint(2, 5)
        return arr[t : h - b, l : w - r]
    return arr


def _apply_shadow_gradient(arr: np.ndarray, rng: random.Random) -> np.ndarray:
    if rng.random() >= 0.35:
        return arr
    h, w = arr.shape[:2]
    side = rng.choice(("left", "right", "top", "bottom"))
    low = rng.uniform(0.38, 0.72)
    high = rng.uniform(0.95, 1.08)
    if side in ("left", "right"):
        ramp = np.linspace(low, high, w, dtype=np.float32) if side == "left" else np.linspace(high, low, w, dtype=np.float32)
        gain = ramp[None, :, None]
    else:
        ramp = np.linspace(low, high, h, dtype=np.float32) if side == "top" else np.linspace(high, low, h, dtype=np.float32)
        gain = ramp[:, None, None]
    return np.clip(arr.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def add_glare(arr: np.ndarray, rng: random.Random) -> np.ndarray:
    if rng.random() >= 0.35:
        return arr
    h, w = arr.shape[:2]
    cx, cy = rng.randint(0, w), rng.randint(0, h)
    radius = rng.randint(25, 70)
    y_grid, x_grid = np.ogrid[:h, :w]
    mask = np.clip(1.0 - np.sqrt((x_grid - cx) ** 2 + (y_grid - cy) ** 2) / radius, 0, 1) ** 2
    return np.clip(arr.astype(np.float32) + mask[..., None] * rng.uniform(55, 130), 0, 255).astype(np.uint8)


def _render_plate_array(text: str, rng: random.Random) -> np.ndarray:
    font_main, font_exp = rng.choice(_WORKER_FONTS)
    style = rng.choices(PLATE_STYLES, weights=_PLATE_WEIGHTS)[0]
    bg = _jitter_rgb(style.bg, 12, rng)
    fg = style.fg
    ev_strip = style.ev_strip

    W, H = 310, 98
    plate = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(plate)
    draw.rectangle([3, 3, W - 4, H - 4], outline=fg, width=rng.randint(2, 6))

    ev_mode = None
    usable_w = W
    if ev_strip:
        ev_mode = "bottom" if rng.random() < 0.5 else "right"
        if ev_mode == "bottom":
            draw.rectangle([4, H - 20, W - 5, H - 4], fill=ev_strip)
        else:
            strip_w = rng.randint(24, 34)
            usable_w = W - strip_w
            draw.rectangle([W - 4 - strip_w, 4, W - 5, H - 5], fill=ev_strip)

    bbox = draw.textbbox((0, 0), text, font=font_main)
    tx = (usable_w - (bbox[2] - bbox[0])) // 2 + rng.randint(-4, 4)
    ty = rng.randint(4, 10)
    if rng.random() < 0.40:
        hi = tuple(min(255, c + 45) for c in bg)
        lo = tuple(max(0, c - 45) for c in bg)
        draw.text((tx - 1, ty - 1), text, font=font_main, fill=hi)
        draw.text((tx + 1, ty + 1), text, font=font_main, fill=lo)
    draw.text((tx, ty), text, font=font_main, fill=fg)

    # Bottom expiry date rendered on ~85% of plates (excluded from GT label)
    if rng.random() < 0.85:
        sep = " · " if rng.random() < 0.5 else "."
        exp_text = f"{rng.randint(1, 12):02d}{sep}{rng.randint(24, 31):02d}"
        ebbox = draw.textbbox((0, 0), exp_text, font=font_exp)
        ey = H - 22 if ev_mode == "bottom" else H - 28
        efill = (245, 245, 245) if ev_mode == "bottom" else fg
        draw.text(((usable_w - (ebbox[2] - ebbox[0])) // 2, ey), exp_text, font=font_exp, fill=efill)

    if rng.random() < 0.75:
        bolt_color = rng.choice([(45, 45, 45), (150, 150, 155), (20, 20, 20)])
        r, by = rng.randint(3, 5), rng.randint(18, 42)
        for bx in (rng.randint(45, 85), rng.randint(usable_w - 85, usable_w - 45)):
            draw.ellipse([bx - r, by - r, bx + r, by + r], fill=bolt_color)

    if rng.random() < 0.35:
        for _ in range(rng.randint(1, 4)):
            scuff_color = rng.choice([(175, 175, 175), (95, 95, 95), (215, 215, 210), (40, 40, 40)])
            x0, y0 = rng.randint(4, W - 5), rng.randint(4, H - 5)
            x1 = max(4, min(W - 5, x0 + rng.randint(-55, 55)))
            y1 = max(4, min(H - 5, y0 + rng.randint(-20, 20)))
            draw.line([(x0, y0), (x1, y1)], fill=scuff_color, width=rng.randint(1, 2))

    if rng.random() < 0.40:
        pad = rng.randint(5, 11)
        holder_color = _jitter_rgb(rng.choice([(18, 18, 22), (38, 40, 44), (175, 180, 186)]), 8, rng)
        holder = Image.new("RGB", (W + 2 * pad, H + 2 * pad), holder_color)
        holder.paste(plate, (pad, pad))
        plate = holder

    arr = np.array(plate)
    if rng.random() >= 0.25:
        arr = _apply_dirt_smudges(arr, rng)
        arr = _apply_crop_jitter(arr, rng)
        arr = _WORKER_AUG(image=arr)["image"]
        arr = _apply_shadow_gradient(arr, rng)
        return add_glare(arr, rng)
    return _apply_crop_jitter(arr, rng)


def _render_task(task):
    idx, seed = task
    rng = random.Random(seed)
    text = sample_plate_text(rng)
    arr = _render_plate_array(text, rng)
    out_path = SYNTH_DIR / f"plate_{idx:06d}.jpg"
    cv2.imwrite(str(out_path), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return f"{out_path.relative_to(ROOT).as_posix()}\t{text}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-samples", type=int, default=15000)
    parser.add_argument("--real-oversample", type=int, default=3)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 2))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()

    font_paths = [str(p) for p in sorted(FONTS_DIR.glob("*.ttf"))]
    assert font_paths, "No .ttf fonts found in fonts/!"

    val_path = ROOT / "data" / "val_list.txt"
    if args.fresh:
        MANIFEST_PATH.unlink(missing_ok=True)
        val_path.unlink(missing_ok=True)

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
