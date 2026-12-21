import urllib.request
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
FONTS_DIR = ROOT / "fonts"
OUT_DIR = ROOT / "output"
FONTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

FONT_URLS = {
    "BarlowCondensed-Bold.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/barlowcondensed/BarlowCondensed-Bold.ttf",
    "SairaCondensed-Bold.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/sairacondensed/SairaCondensed-Bold.ttf",
    "Anton-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/anton/Anton-Regular.ttf",
    "BebasNeue-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/bebasneue/BebasNeue-Regular.ttf",
    "ChakraPetch-Bold.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/chakrapetch/ChakraPetch-Bold.ttf",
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

if __name__ == "__main__":
    main()
