"""Register a locally trained GaussianAvatar and a frontal PNG for one run."""

from __future__ import annotations

import errno
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from emma.inputs.face_parser import PARSER_DIR, PARSER_FILES, verify_parser
from emma.inputs.files import describe_detached_artifact, verify_inputs
from emma.paths import EMMS_DATA_ROOT
from emma.pipeline.inputs import (
    _RUN_ID,
    RUN_INPUT_BINDINGS,
    case_input_paths,
    read_binding,
    load_case,
)
from emma.runtime.integrity import fingerprint, sha256_bytes, write_exclusive


def encode(document):
    return (json.dumps(document, indent=2, sort_keys=True) + "\n").encode()


def prepare(case_key: str, run_id: str, assets: Path, checkpoint: Path, target: Path, *,
            scene: Path, front_camera: Path, reuse_from: str | None = None,
            reuse_target: str | None = None) -> Path:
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

    sources = {"selected_target": target, "source_checkpoint": checkpoint, "source_scene": scene,
               "training_camera": front_camera}
    inputs = EMMS_DATA_ROOT / "inputs"
    binding = RUN_INPUT_BINDINGS / f"{run_id}.json"
    parent = reuse_target if reuse_target is not None else reuse_from
    saved = read_binding(run_id, case_key) if os.path.lexists(binding) else None
    previous = read_binding(parent, case_key) if parent is not None else None
    existing = saved or previous

    verify_parser(assets.resolve() / PARSER_DIR)
    if existing:
        # Old bundles included downloader metadata. Preserve their exact inventory for re-export.
        parser = existing.bundle.payload_root / PARSER_DIR
        verify_parser(parser)
        sources["face_parser_model"] = parser

    records = []
    paths = {}
    for role, key in case_input_paths(case).items():
        path = (sources.get(role) or assets / key).resolve(strict=True)
        is_file = role not in {"source_scene", "face_parser_model"}
        if not (path.is_file() if is_file else path.is_dir()):
            raise ValueError(f"unexpected input type for {role}: {path}")
        if inputs.resolve().is_relative_to(path):
            raise ValueError(f"input contains the destination: {path}")
        kind = "regular_file" if is_file else "directory_tree"
        files = PARSER_FILES if role == "face_parser_model" and not existing else None
        record = describe_detached_artifact(path, kind, borrowed=True, files=files)
        records.append(dict(record, logical_path=key, logical_role=role))
        paths[key] = path

    records.sort(key=lambda record: record["logical_path"])
    digest = fingerprint(records)
    target_id = map_id = run_id
    if previous:
        if previous.bundle.payload_identity_sha256 != digest or run_id in (parent, previous.target_id, previous.map_id):
            raise ValueError(f"reuse requires matching inputs and a separate run: {parent}")
        target_id = previous.target_id
        if reuse_from is not None:
            map_id = previous.map_id
    if saved:
        if digest != saved.bundle.payload_identity_sha256 or (
            parent is not None and (target_id, map_id) != (saved.target_id, saved.map_id)
        ):
            raise ValueError(f"run ID already binds different inputs, target or maps: {run_id}")
        return binding

    # Identical inputs share one immutable bundle. plan_edit verifies its contents before use.
    root = inputs / f"case-{digest}"
    payload_name = f"payload-{digest[:20]}"
    manifest = encode({
        "schema_version": 1, "kind": "emms.detached-input-bundle",
        "input_bundle_id": root.name, "qualification_case_set": [case_key],
        "payload_identity_sha256": digest, "payload_directory": payload_name, "records": records,
    })
    if root.resolve() != root:
        raise ValueError(f"unsafe input bundle: {root}")
    if not os.path.lexists(root):
        inputs.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=inputs, prefix=".prepare-") as tmp:
            stage = Path(tmp) / "bundle"
            payload = stage / payload_name
            for key, path in paths.items():
                dest = payload / key
                dest.parent.mkdir(parents=True, exist_ok=True)
                if key == PARSER_DIR:
                    for filename in PARSER_FILES:
                        (dest / filename).parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(path / filename, dest / filename)
                    verify_parser(dest)
                elif path.is_file():
                    shutil.copyfile(path, dest)
                else:
                    shutil.copytree(path, dest, symlinks=True)
            verify_inputs(payload, records, case_input_paths(case))
            (stage / "detached_bundle_manifest.json").write_bytes(manifest)
            try:
                stage.rename(root)
            except OSError as error:
                if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                    raise

    saved = root / "detached_bundle_manifest.json"
    if saved.resolve() != saved or not saved.is_file() or saved.read_bytes() != manifest:
        raise ValueError(f"conflicting input bundle at {root}")
    document = {
        "schema_version": 1, "kind": "emms.run-input-bundle-binding",
        "case_key": case_key, "run_id": run_id, "supervision_id": target_id, "map_id": map_id,
        "input_bundle": {"root": str(root), "manifest_sha256": sha256_bytes(manifest),
                         "payload_identity_sha256": digest},
    }
    document["binding_payload_sha256"] = fingerprint(document)
    data = encode(document)
    try:
        write_exclusive(binding, data)
    except FileExistsError:
        if binding.is_symlink() or binding.read_bytes() != data:
            raise ValueError(f"run ID already binds different inputs: {run_id}")
    return binding
