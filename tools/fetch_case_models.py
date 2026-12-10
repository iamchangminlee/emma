"""Fetch the three public Hugging Face models used for maps and evaluation."""

import argparse
from pathlib import Path

PARSER_FILES = ("config.json", "preprocessor_config.json", "model.safetensors")
CLIP_FILES = (*PARSER_FILES, "merges.txt", "vocab.json", "tokenizer.json",
              "tokenizer_config.json", "special_tokens_map.json")

# Local layout follows the paths read by the released parser and metric code.
MODELS = (
    ("jonathandinu/face-parsing", "758b82e15a0178c9db39c1ff666a8b56e3a550c8",
     "parser/jonathandinu_face_parsing", PARSER_FILES, True),
    ("openai/clip-vit-large-patch14", "32bd64288804d66eefd0ccbe215aa642df71cc41",
     "metrics/openai_clip_vit_l_14", CLIP_FILES, False),
    ("kwanY/styleid", "1967c354f339a636e5b3e16ecab3d0075aa27ab1",
     "metrics/kwanY_styleid", CLIP_FILES, True),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--plan", action="store_true", help="print pinned revisions and paths")
    parser.add_argument("--parser-only", action="store_true", help="fetch just the model needed by emma edit")
    args = parser.parse_args()
    for repo, revision, path, files, use_refs in (MODELS[:1] if args.parser_only else MODELS):
        root = args.assets.resolve() / "models" / path
        dest = root / "snapshots" / revision if use_refs else root
        print(f"{repo}@{revision} -> {dest}", flush=True)
        if args.plan:
            continue
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=repo, revision=revision, local_dir=dest, allow_patterns=list(files))
        for name in files:
            file = dest / name
            if not file.is_file() or file.stat().st_size == 0:
                parser.error(f"download incomplete: {file}")
        if use_refs:
            ref = root / "refs/main"
            ref.parent.mkdir(parents=True, exist_ok=True)
            if ref.exists() and ref.read_text().strip() != revision:
                parser.error(f"another model revision is registered at {ref}")
            ref.write_text(revision + "\n")


if __name__ == "__main__":
    main()
