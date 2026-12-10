"""Download the pinned face parser used to build editability maps."""

import argparse
from pathlib import Path


REPO = "jonathandinu/face-parsing"
REVISION = "758b82e15a0178c9db39c1ff666a8b56e3a550c8"
FILES = ("config.json", "preprocessor_config.json", "model.safetensors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--plan", action="store_true", help="print the download revision and path")
    args = parser.parse_args()
    root = args.assets.resolve() / "models/parser/jonathandinu_face_parsing"
    destination = root / "snapshots" / REVISION
    print(f"{REPO}@{REVISION} -> {destination}", flush=True)
    if args.plan:
        return

    from huggingface_hub import snapshot_download

    ref = root / "refs/main"
    if ref.exists() and ref.read_text().strip() != REVISION:
        parser.error(f"another model revision is registered at {ref}")
    snapshot_download(repo_id=REPO, revision=REVISION, local_dir=destination, allow_patterns=list(FILES))
    for name in FILES:
        file = destination / name
        if not file.is_file() or file.stat().st_size == 0:
            parser.error(f"download incomplete: {file}")
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text(REVISION + "\n")


if __name__ == "__main__":
    main()
