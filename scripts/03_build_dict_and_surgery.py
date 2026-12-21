import argparse
from pathlib import Path
import paddle

ROOT = Path(__file__).resolve().parent.parent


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

    src_path = Path(args.src)
    if not src_path.exists():
        src_path = fetch_from_hf(args.hf_repo, ROOT / "pretrained")

    state = paddle.load(str(src_path))
    clean = {k: v for k, v in state.items() if not any(h in k for h in ("ctc_head.fc", "gtc_head", "nrtr_head"))}
    dst_path = Path(args.dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    paddle.save(clean, str(dst_path))
    print(f"[OK] Kept {len(clean)}/{len(state)} tensors -> {dst_path}")


if __name__ == "__main__":
    main()
