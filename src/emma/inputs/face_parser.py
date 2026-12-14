"""The exact hair parser used for editability maps, independent of the download cache."""

from pathlib import Path

from emma.runtime.integrity import sha256_file

PARSER_DIR = "models/parser/jonathandinu_face_parsing"
REVISION = "758b82e15a0178c9db39c1ff666a8b56e3a550c8"
FILES = {
    "config.json": "01d82e818569beda6aec804642e34ce187bed43326337d52ce370ff015964d68",
    "preprocessor_config.json": "e5a25d8fc054bf780be930e161b47d188bec1b0bf0a44fd5fdfb3f3312c0be0b",
    "model.safetensors": "c2bec795a8c243db71bd95be538fd62559003566466c71237e45c99b920f4b62",
}

# Only these files are inputs. Hugging Face also writes locks and download metadata.
PARSER_FILES = (Path("refs/main"), *(Path("snapshots") / REVISION / name for name in FILES))


def verify_parser(root: Path, *, digests: dict[str, str] | None = None) -> Path:
    """Verify the pinned revision and all files before fitting or loading the model."""
    ref = root / "refs/main"
    snapshot = root / "snapshots" / REVISION
    if not ref.is_file() or ref.resolve() != ref or ref.read_text().strip() != REVISION:
        raise ValueError(f"expected face parser {REVISION} at {root}. Run tools/fetch_face_parser.py --assets <root>.")
    for name, digest in FILES.items():
        path = snapshot / name
        if not path.is_file() or path.resolve() != path:
            raise ValueError(f"missing or redirected face parser file: {path}")
        actual = sha256_file(path) if digests is None else digests.get(path.relative_to(root).as_posix())
        if actual != digest:
            raise ValueError(f"missing or modified face parser file: {path}")
    return snapshot
