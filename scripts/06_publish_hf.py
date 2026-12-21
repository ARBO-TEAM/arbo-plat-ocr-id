import argparse
from pathlib import Path
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description="Publish Plat-ID FP32 ONNX release to Hugging Face.")
    parser.add_argument("--repo-id", type=str, default="arbo-team/plat-id-ppocrv6-small")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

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


if __name__ == "__main__":
    main()
