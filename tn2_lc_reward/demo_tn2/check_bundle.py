"""Verify the portable demo's recorded data, adapters and original base weights."""
import argparse
import json
from pathlib import Path

from engine import file_hash, verify_artifacts

HERE = Path(__file__).resolve().parent


def check_bundle(skip_base=False):
    manifest = json.loads((HERE / "bundle_manifest.json").read_text(encoding="utf-8"))
    checked = 0
    errors = []
    for item in manifest["files"]:
        if skip_base and item["path"].startswith("models/base/"):
            continue
        path = (HERE / item["path"]).resolve()
        if not path.is_relative_to(HERE):
            errors.append("Invalid bundled path: " + item["path"])
            continue
        if not path.is_file():
            errors.append("Missing: " + item["path"])
            continue
        with path.open("rb") as stream:
            pointer = stream.read(80).startswith(b"version https://git-lfs.github.com/spec/v1")
        if pointer:
            errors.append("Git LFS pointer, run git lfs pull or python prepare_model.py: " + item["path"])
        elif path.stat().st_size != item["bytes"] or file_hash(path) != item["sha256"]:
            errors.append("SHA-256/size mismatch: " + item["path"])
        else:
            checked += 1
    if errors:
        raise ValueError("\n".join(errors))
    verify_artifacts(HERE / "artifacts" / "tn2")
    return checked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-base", action="store_true", help="Validate adapters/data only; useful in CI without Git LFS weights.")
    args = parser.parse_args()
    try:
        count = check_bundle(args.skip_base)
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc))
    print(f"OK: {count} bundled files match SHA-256; all three adapters match their experiment manifests.")
    if args.skip_base:
        print("Base model validation was explicitly skipped.")
