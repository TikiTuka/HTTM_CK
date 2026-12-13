"""Materialize the exact original Qwen checkpoint into this demo folder."""
import argparse
import json
import shutil
from pathlib import Path

from engine import file_hash

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Recover from the Hugging Face cache without network access.")
    args = parser.parse_args()
    manifest = json.loads((HERE / "bundle_manifest.json").read_text(encoding="utf-8"))
    files = [item for item in manifest["files"] if item["path"].startswith("models/base/")]
    if not files:
        raise ValueError("bundle_manifest.json does not list the base checkpoint.")

    def matches(item):
        path = HERE / item["path"]
        return path.is_file() and path.stat().st_size == item["bytes"] and file_hash(path) == item["sha256"]

    missing = [item for item in files if not matches(item)]
    if not missing:
        print("Base model is already complete and matches the pinned SHA-256 hashes.")
        return
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit("Install requirements-live.txt before downloading the base model.") from exc
    source = manifest["base_model"]
    snapshot = Path(snapshot_download(
        source["repo_id"], revision=source["revision"],
        allow_patterns=[Path(item["path"]).name for item in missing],
        local_files_only=args.offline,
    ))
    for item in missing:
        src = snapshot / Path(item["path"]).name
        if not src.is_file():
            raise FileNotFoundError(f"Missing {src.name} in the pinned snapshot. Retry without --offline.")
        dst = HERE / item["path"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        if not matches(item):
            raise ValueError(f"Downloaded {dst.name} does not match the pinned SHA-256.")
        print("Prepared", item["path"])
    print("Base model is ready in models/base. It no longer depends on the external cache.")


if __name__ == "__main__":
    main()
