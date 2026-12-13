"""Download the pinned face parser used to build editability maps."""

import argparse
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from emma.inputs.face_parser import FILES, PARSER_DIR, REVISION, verify_parser

REPO = "jonathandinu/face-parsing"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--plan", action="store_true", help="print the download revision and path")
    args = parser.parse_args()
    root = args.assets.resolve() / PARSER_DIR
    destination = root / "snapshots" / REVISION
    print(f"{REPO}@{REVISION} -> {destination}", flush=True)
    if args.plan:
        return

    from huggingface_hub import snapshot_download

    ref = root / "refs/main"
    if ref.exists() and ref.read_text().strip() != REVISION:
        parser.error(f"another model revision is registered at {ref}")
    snapshot_download(repo_id=REPO, revision=REVISION, local_dir=destination, allow_patterns=list(FILES))
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text(REVISION + "\n")
    try:
        verify_parser(root)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
