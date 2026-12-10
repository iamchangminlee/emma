"""Register a locally trained GaussianAvatar and a frontal PNG for one run."""

from __future__ import annotations

import argparse
import errno
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from emma.inputs.detached import InputContractError, describe_detached_artifact
from emma.paths import EMMS_DATA_ROOT
from emma.pipeline.candidate_case import (
    CandidateCaseError, RUN_INPUT_BINDINGS, _RUN_ID, case_input_paths, load_case,
)
from emma.runtime.integrity import sha256_file
from emma.runtime.profile import fingerprint


def encode(document):
    return (json.dumps(document, indent=2, sort_keys=True) + "\n").encode()


def prepare(case_key: str, run_id: str, assets: Path, checkpoint: Path, target: Path, *,
            scene: Path | None = None, animation: Path | None = None,
            cameras: Path | None = None, front_camera: Path | None = None) -> Path:
    from PIL import Image

    if not _RUN_ID.fullmatch(run_id):
        raise ValueError(f"invalid run ID: {run_id!r}")
    case = load_case(case_key)
    case_key = case.legacy_case_key
    with Image.open(target) as image:
        if image.format != "PNG" or image.width <= 0 or image.height <= 0:
            raise ValueError("--target must be a PNG image")
        image.verify()
    if not checkpoint.is_file() or not checkpoint.stat().st_size:
        raise ValueError("--checkpoint must be a nonempty GaussianAvatars checkpoint")

    files = {"selected_target", "source_checkpoint", "training_camera", "neutral_motion"}
    sources = {"selected_target": target, "source_checkpoint": checkpoint, "source_scene": scene,
               "animation_motion": animation, "evaluation_camera_set": cameras,
               "training_camera": front_camera}
    if cameras is not None:
        sources["neutral_motion"] = cameras / "neutral_motion_override.npz"
    inputs = EMMS_DATA_ROOT / "inputs"
    entries = []
    for role, key in case_input_paths(case).items():
        path = (sources.get(role) or assets / key).resolve(strict=True)
        is_file = role in files
        if not (path.is_file() if is_file else path.is_dir()):
            raise ValueError(f"unexpected input type for {role}: {path}")
        if inputs.resolve().is_relative_to(path):
            raise ValueError(f"input contains the destination: {path}")
        entries.append((key, role, path, is_file))

    inputs.mkdir(parents=True, exist_ok=True)
    RUN_INPUT_BINDINGS.mkdir(parents=True, exist_ok=True)
    binding = RUN_INPUT_BINDINGS / f"{run_id}.json"
    with TemporaryDirectory(dir=inputs, prefix=".prepare-") as tmp:
        stage = Path(tmp) / "bundle"
        payload = stage / "payload"
        payload.mkdir(parents=True)
        records = []
        for key, role, path, is_file in entries:
            dest = payload / key
            dest.parent.mkdir(parents=True, exist_ok=True)
            if is_file:
                shutil.copyfile(path, dest)
            elif role == "animation_motion":
                params = sorted((path / "flame_param").glob("*.npz"))
                if not params or [f.name for f in params] != [f"{i:05d}.npz" for i in range(len(params))]:
                    raise ValueError(f"missing or nonconsecutive animation parameters: {path}")
                (dest / "flame_param").mkdir(parents=True)
                for file in [path / "transforms.json", *params]:
                    if file.is_symlink():
                        raise ValueError(f"materialize linked motion file before capture: {file}")
                    shutil.copyfile(file, dest / file.relative_to(path))
            else:
                for child in path.rglob("*"):
                    if child.is_symlink() and (child.readlink().is_absolute() or
                                               not child.resolve(strict=True).is_relative_to(path)):
                        raise ValueError(f"input link escapes the asset directory: {child}")
                shutil.copytree(path, dest, symlinks=True)
            kind = "regular_file" if is_file else "directory_tree"
            record = describe_detached_artifact(dest, kind)
            records.append(dict(record, logical_path=key, logical_role=role))
        records.sort(key=lambda record: record["logical_path"])
        digest = fingerprint(records)
        root = inputs / f"case-{digest}"
        payload_name = f"payload-{digest[:20]}"
        payload.rename(stage / payload_name)
        manifest = stage / "detached_bundle_manifest.json"
        manifest.write_bytes(encode({
            "schema_version": 1, "kind": "emms.detached-input-bundle",
            "input_bundle_id": root.name, "qualification_case_set": [case_key],
            "payload_identity_sha256": digest, "payload_directory": payload_name, "records": records,
        }))
        manifest_hash = sha256_file(manifest)
        document = {
            "schema_version": 1, "kind": "emms.run-input-bundle-binding",
            "case_key": case_key, "run_id": run_id,
            "input_bundle": {"root": str(root), "manifest_sha256": manifest_hash,
                             "payload_identity_sha256": digest},
        }
        document["binding_payload_sha256"] = fingerprint(document)
        data = encode(document)
        if os.path.lexists(binding) and (binding.is_symlink() or binding.read_bytes() != data):
            raise ValueError(f"run ID already binds different inputs: {run_id}")
        try:
            stage.rename(root)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            if root.is_symlink() or sha256_file(root / manifest.name) != manifest_hash:
                raise ValueError(f"conflicting input bundle at {root}") from error

        # Publish a complete file exclusively. Stage beside the binding for cross-mount installs.
        with TemporaryDirectory(dir=RUN_INPUT_BINDINGS) as scratch:
            prepared = Path(scratch) / "binding.json"
            prepared.write_bytes(data)
            try:
                os.link(prepared, binding)
            except FileExistsError:
                if binding.is_symlink() or binding.read_bytes() != data:
                    raise ValueError(f"run ID already binds different inputs: {run_id}")
    return binding


def main(argv=None):
    parser = argparse.ArgumentParser(prog="emma prepare", description=__doc__)
    parser.add_argument("--case", required=True, dest="case_key")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--assets", required=True, type=Path, help="scene, camera, motion and model tree")
    parser.add_argument("--checkpoint", required=True, type=Path, help="locally trained source .pth")
    parser.add_argument("--target", required=True, type=Path, help="stylized frontal PNG")
    parser.add_argument("--scene", type=Path, help="GA source sequence (overrides the assets tree)")
    parser.add_argument("--animation", type=Path, help="held-out sequence with transforms and FLAME parameters")
    parser.add_argument("--cameras", type=Path, help="directory created by tools/export_cameras.py")
    parser.add_argument("--front-camera", type=Path, help="calibrated synthetic frontal camera JSON")
    args = parser.parse_args(argv)
    try:
        print(prepare(**vars(args)))
    except (CandidateCaseError, InputContractError, ValueError, OSError) as error:
        parser.exit(2, f"emma prepare: {error}\n")
    return 0
