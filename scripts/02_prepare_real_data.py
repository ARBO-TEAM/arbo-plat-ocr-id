import csv
import random
import re
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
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
    (ROOT / "data" / "val_list.txt").write_text("\n".join(f"{p}\t{t}" for p, t in records[:val_n]) + "\n", encoding="utf-8")
    (ROOT / "data" / "real_train_list.txt").write_text("\n".join(f"{p}\t{t}" for p, t in records[val_n:]) + "\n", encoding="utf-8")
    print(f"[OK] Real split: val={val_n}, train={len(records) - val_n}")


if __name__ == "__main__":
    main()
