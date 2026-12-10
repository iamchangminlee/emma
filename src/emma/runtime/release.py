"""Check the public optimizer sources against the pinned paper recipe."""


from emma.optimization.paper_recipe import PAPER_SETTINGS
from emma.paths import EMMS_SOURCE_ROOT
from emma.runtime.integrity import sha256_file, verified_document

RELEASE_SEAL = EMMS_SOURCE_ROOT / "configs/releases/source_lock.json"
OPTIMIZER = EMMS_SOURCE_ROOT / "src/emma/algorithms/morphing/optimizer"


def verify_release() -> None:
    release = verified_document(RELEASE_SEAL, "seal_sha256")
    if release.get("recipe") != {
        "recipe_id": PAPER_SETTINGS.recipe_id,
        "fingerprint": PAPER_SETTINGS.fingerprint,
    }:
        raise ValueError("EMMA source release does not match the paper settings")
    for name in ("backend.py", "loop.py"):
        path = OPTIMIZER / name
        if path.is_symlink() or sha256_file(path) != release["optimizer_sha256"].get(name):
            raise ValueError(f"optimizer source does not match the release: {path}")
