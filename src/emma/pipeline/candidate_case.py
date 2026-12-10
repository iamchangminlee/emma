"""Resolve the authenticated inputs and outputs for one avatar edit."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from emma.case import IMAGE_ONLY_STYLE, Case
from emma.config.paths import StoragePaths
from emma.paths import EMMS_DATA_ROOT
from emma.runtime.integrity import fingerprint

RECIPE_ID = "emms_gpt_full_v11"
_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
RUN_INPUT_BINDINGS = EMMS_DATA_ROOT / "runtime" / "input-bindings"


@dataclass(frozen=True)
class InputBundle:
    """One content-addressed raw-input bundle accepted by EMMS."""

    root: Path
    manifest_sha256: str
    payload_identity_sha256: str

    @property
    def manifest(self) -> Path:
        return self.root / "detached_bundle_manifest.json"

    @property
    def payload_root(self) -> Path:
        return self.root / f"payload-{self.payload_identity_sha256[:20]}"


class CandidateCaseError(RuntimeError):
    """Raised before a candidate stage when its sealed inputs are invalid."""


@dataclass(frozen=True)
class CandidateCasePlan:
    case: Case
    run_id: str
    recipe_id: str
    case_root: Path
    preprocess_manifest: Path
    map_root: Path
    optimization_root: Path
    records: tuple[dict[str, Any], ...]
    input_bundle: InputBundle

    def to_dict(self) -> dict[str, Any]:
        document = {
            "schema_version": 1,
            "kind": "emms.candidate-case-plan",
            "case": self.case.to_dict(),
            "run_id": self.run_id,
            "paths": {
                "case_root": str(self.case_root),
                "preprocess_manifest": str(self.preprocess_manifest),
                "map_root": str(self.map_root),
                "optimization_root": str(self.optimization_root),
            },
            "input_records": list(self.records),
        }
        if self.recipe_id != RECIPE_ID:
            document["recipe_id"] = self.recipe_id
        return document


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path, expected_sha256: str) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise CandidateCaseError(f"missing or unsafe JSON input: {path}")
    actual = _sha256(path)
    if actual != expected_sha256:
        raise CandidateCaseError(
            f"JSON SHA-256 mismatch: {path}: expected {expected_sha256}, got {actual}"
        )
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise CandidateCaseError(f"invalid JSON input: {path}") from error
    if not isinstance(value, dict):
        raise CandidateCaseError(f"JSON input is not an object: {path}")
    return value


def load_case(case_key: str) -> Case:
    if case_key == f"custom/{IMAGE_ONLY_STYLE}/1":
        return Case(identity="custom", style=IMAGE_ONLY_STYLE, variant=1)
    custom = re.fullmatch(r"custom/([a-z0-9][a-z0-9_-]{0,47})/1", case_key)
    if custom:
        return Case(identity="custom", style=custom.group(1), variant=1)
    raise CandidateCaseError(f"invalid avatar case: {case_key}")


def case_input_paths(case: Case) -> dict[str, str]:
    return {
        "selected_target": f"targets/{case.identity}/{case.style}/{case.variant}.png",
        "source_checkpoint": f"sources/{case.identity}/chkpnt600000.pth",
        "source_scene": f"sources/{case.identity}/scene",
        "training_camera": f"cameras/training/{case.identity}.json",
        "face_parser_model": "models/parser/jonathandinu_face_parsing",
    }


def _load_bundle(descriptor: InputBundle) -> dict[str, Any]:
    bundle = _load_json(descriptor.manifest, descriptor.manifest_sha256)
    if (
        bundle.get("payload_identity_sha256")
        != descriptor.payload_identity_sha256
        or bundle.get("payload_directory") != descriptor.payload_root.name
    ):
        raise CandidateCaseError(
            f"detached payload identity mismatch: {descriptor.manifest}"
        )
    return bundle


def input_bundle_for_run(run_id: str, case_key: str) -> InputBundle:
    """Read the run binding created when the input avatar was registered."""
    if not _RUN_ID.fullmatch(run_id):
        raise CandidateCaseError(f"invalid run_id: {run_id!r}")
    path = RUN_INPUT_BINDINGS / f"{run_id}.json"
    if not path.exists() and not path.is_symlink():
        raise CandidateCaseError(
            f"no inputs registered for {case_key}, run {run_id!r}; run python emma.py edit first"
        )
    if path.is_symlink() or not path.is_file():
        raise CandidateCaseError(f"unsafe run input binding: {path}")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        claimed = document.pop("binding_payload_sha256")
        if (claimed != fingerprint(document) or document.get("schema_version") != 1
                or document.get("kind") != "emms.run-input-bundle-binding"
                or document.get("run_id") != run_id or document.get("case_key") != case_key):
            raise ValueError("binding identity mismatch")
        raw = document["input_bundle"]
        root = Path(raw["root"])
        if (root.is_symlink() or not root.is_absolute()
                or root.resolve(strict=True) != root
                or not root.is_relative_to(EMMS_DATA_ROOT / "inputs")):
            raise ValueError("bundle must be a detached EMMS input directory")
        for key in ("manifest_sha256", "payload_identity_sha256"):
            value = raw[key]
            if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
                raise ValueError("invalid bundle SHA-256")
        descriptor = InputBundle(root, raw["manifest_sha256"], raw["payload_identity_sha256"])
        bundle = _load_bundle(descriptor)
        if (bundle.get("schema_version") != 1 or bundle.get("kind") != "emms.detached-input-bundle"
                or bundle.get("input_bundle_id") != root.name
                or fingerprint(bundle["records"]) != descriptor.payload_identity_sha256
                or case_key not in bundle["qualification_case_set"]):
            raise ValueError("bundle inventory identity mismatch")
        return descriptor
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise CandidateCaseError(f"invalid run input binding: {path}: {error}") from error


def _verify_record(
    record: dict[str, Any], *, payload_root: Path
) -> dict[str, Any]:
    logical_path = record["logical_path"]
    path = payload_root / logical_path
    artifact_type = record["artifact_type"]
    if artifact_type == "regular_file":
        if not path.is_file() or path.is_symlink():
            raise CandidateCaseError(f"missing detached input file: {path}")
        size = path.stat().st_size
        digest = _sha256(path)
        if size != record["size_bytes"] or digest != record["sha256"]:
            raise CandidateCaseError(f"detached input identity mismatch: {logical_path}")
    elif artifact_type == "directory_tree":
        if not path.is_dir() or path.is_symlink():
            raise CandidateCaseError(f"missing detached input tree: {path}")
    else:
        raise CandidateCaseError(
            f"unsupported detached artifact type for candidate: {artifact_type}"
        )
    return {
        "logical_path": logical_path,
        "logical_role": record["logical_role"],
        "artifact_type": artifact_type,
        "path": str(path),
        "sha256": record["sha256"],
        "size_bytes": record["size_bytes"],
    }


def plan_candidate_case(
    *, case_key: str, run_id: str, recipe_id: str = RECIPE_ID
) -> CandidateCasePlan:
    if not _RUN_ID.fullmatch(run_id):
        raise CandidateCaseError(f"invalid run_id: {run_id!r}")
    case = load_case(case_key)
    if not _RUN_ID.fullmatch(recipe_id):
        raise CandidateCaseError(f"invalid recipe_id: {recipe_id!r}")
    descriptor = input_bundle_for_run(run_id, case.legacy_case_key)
    bundle = _load_bundle(descriptor)
    records_by_path = {record["logical_path"]: record for record in bundle["records"]}
    required = tuple(case_input_paths(case).values())
    missing = [logical_path for logical_path in required if logical_path not in records_by_path]
    if missing:
        raise CandidateCaseError(f"detached bundle is missing required records: {missing}")
    verified = tuple(_verify_record(records_by_path[path], payload_root=descriptor.payload_root)
                     for path in required)

    storage = StoragePaths.production().for_run(run_id)
    case_root = (
        storage.results_root
        / recipe_id
        / case.identity
        / case.style_slug
        / str(case.variant)
    )
    return CandidateCasePlan(
        case=case,
        run_id=run_id,
        recipe_id=recipe_id,
        case_root=case_root,
        preprocess_manifest=case_root / "preprocess" / "case_inputs.json",
        map_root=case_root / "map",
        optimization_root=case_root / "optimization",
        records=verified,
        input_bundle=descriptor,
    )


def verify_prepared_candidate_case(plan: CandidateCasePlan) -> Path:
    """Validate the target-supervision artifacts and their recorded inputs."""

    path = plan.preprocess_manifest
    if not path.is_file() or path.is_symlink():
        raise CandidateCaseError(f"missing or unsafe preprocess manifest: {path}")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CandidateCaseError(f"invalid preprocess manifest: {path}") from error
    if not isinstance(document, dict):
        raise CandidateCaseError(f"preprocess manifest is not an object: {path}")
    claimed = document.pop("manifest_payload_sha256", None)
    if claimed != fingerprint(document):
        raise CandidateCaseError(f"preprocess manifest fingerprint mismatch: {path}")

    kind = document.get("kind")
    expected_recipe = None if plan.recipe_id == RECIPE_ID else plan.recipe_id
    observed_recipe = document.get("recipe_id")
    expected_paths = plan.to_dict()["paths"]
    bundle = plan.input_bundle
    if document.get("input_bundle") != {
        "manifest": str(bundle.manifest),
        "manifest_sha256": bundle.manifest_sha256,
        "payload_root": str(bundle.payload_root),
    }:
        raise CandidateCaseError(f"preprocess input-bundle binding mismatch: {path}")
    bundle_document = _load_bundle(bundle)
    bundle_records = {
        record["logical_path"]: record for record in bundle_document["records"]
    }
    input_records = document.get("input_records")
    if not isinstance(input_records, list):
        raise CandidateCaseError(f"preprocess input records are missing: {path}")
    expected_raw: dict[str, dict[str, Any]] = {}
    for logical_path in case_input_paths(plan.case).values():
        try:
            record = bundle_records[logical_path]
        except KeyError as error:
            raise CandidateCaseError(
                f"receipt bundle is missing raw input: {logical_path}"
            ) from error
        expected_raw[logical_path] = _verify_record(
            record, payload_root=bundle.payload_root
        )
    observed_records = {
        record.get("logical_path"): record
        for record in input_records
        if isinstance(record, dict)
    }
    if len(observed_records) != len(input_records):
        raise CandidateCaseError(f"duplicate or invalid preprocess input records: {path}")
    if observed_records != expected_raw or len(input_records) != len(expected_raw):
        raise CandidateCaseError(f"raw preprocess input binding mismatch: {path}")

    observed_paths = document.get("paths")
    # Older public edits also recorded the unused paper-evaluation directory.
    if observed_paths == {**expected_paths, "evaluation_root": str(plan.case_root / "evaluation")}:
        observed_paths = expected_paths
    if (
        kind != "emms.target-preprocess-handoff"
        or document.get("status") != "completed"
        or document.get("case") != plan.case.to_dict()
        or document.get("run_id") != plan.run_id
        or observed_recipe != expected_recipe
        or observed_paths != expected_paths
    ):
        raise CandidateCaseError(
            f"preprocess manifest does not match the requested case/run: {path}"
        )

    integrity = document.get("input_integrity")
    if (
        not isinstance(integrity, dict)
        or integrity.get("valid") is not True
        or integrity.get("errors") != []
        or integrity.get("checked_records") != len(input_records)
    ):
        raise CandidateCaseError(f"preprocess input-integrity receipt is invalid: {path}")
    observations = integrity.get("observations")
    if not isinstance(observations, list):
        raise CandidateCaseError(f"preprocess observations are missing: {path}")
    expected_by_path = {record["logical_path"]: record for record in input_records}
    observed_by_path = {
        observation.get("logical_path"): observation
        for observation in observations
        if isinstance(observation, dict)
    }
    if set(observed_by_path) != set(expected_by_path):
        raise CandidateCaseError(f"preprocess observation inventory mismatch: {path}")
    for logical_path, expected in expected_by_path.items():
        observed = observed_by_path[logical_path]
        if (
            observed.get("artifact_type") != expected["artifact_type"]
            or observed.get("sha256") != expected["sha256"]
            or observed.get("size_bytes") != expected["size_bytes"]
        ):
            raise CandidateCaseError(
                f"preprocess observation identity mismatch: {logical_path}"
            )
    _verify_generated_preprocess_records(plan, document)
    return path


def _verify_generated_preprocess_records(
    plan: CandidateCasePlan, document: dict[str, Any]
) -> None:
    from emma.preprocessing.context import TARGET_PREPROCESS_RECIPE
    from emma.preprocessing.landmark_alignment import (
        HISTORICAL_AFFINE_POLICY,
        HISTORICAL_AFFINE_POLICY_SHA256,
        POLICY,
        POLICY_SHA256,
    )

    if (
        document.get("preprocess_recipe_id") != TARGET_PREPROCESS_RECIPE.recipe_id
        or document.get("recipe_fingerprint") != TARGET_PREPROCESS_RECIPE.fingerprint
        or document.get("network_fallback") is not False
        or document.get("legacy_paths_opened") != 0
    ):
        raise CandidateCaseError("native target-preprocess recipe binding mismatch")
    preprocess_assets = document.get("preprocess_assets")
    if (
        isinstance(preprocess_assets, dict)
        and "landmark_fallback_policy" in preprocess_assets
        and preprocess_assets["landmark_fallback_policy"]
        != {"path": str(POLICY), "sha256": POLICY_SHA256}
    ):
        raise CandidateCaseError("landmark fallback policy binding mismatch")
    if (
        isinstance(preprocess_assets, dict)
        and "historical_landmark_affine_policy" in preprocess_assets
        and preprocess_assets["historical_landmark_affine_policy"]
        != {
            "path": str(HISTORICAL_AFFINE_POLICY),
            "sha256": HISTORICAL_AFFINE_POLICY_SHA256,
        }
    ):
        raise CandidateCaseError("historical landmark affine binding mismatch")
    case = plan.case
    prefix = f"{case.identity}/{case.style}/{case.variant}"
    required_logical = {
        f"handoff/{prefix}/adopted_target.env",
        f"handoff/{prefix}/consensus_blended_texture.png",
        f"handoff/{prefix}/consensus_texture_mesh.mtl",
        f"handoff/{prefix}/consensus_texture_mesh.obj",
        f"handoff/{prefix}/front_lmk_aligned_to_ga_mesh.png",
        f"handoff/{prefix}/ga_front_refit_shape_static.npz",
        f"map_prerequisites/{prefix}/source_neutral_motion.npz",
        f"map_prerequisites/{prefix}/source_side_motion.npz",
        f"map_prerequisites/{prefix}/target_template.obj",
    }
    protect_mask_logical = (
        f"handoff/{prefix}/front_reliable_protect_mask.png"
    )
    records = document.get("generated_records")
    observed_logical = (
        frozenset(
            record.get("logical_path")
            for record in records
            if isinstance(record, dict)
        )
        if isinstance(records, list)
        else frozenset()
    )
    if not isinstance(records, list) or observed_logical not in {
        frozenset(required_logical),
        frozenset(required_logical | {protect_mask_logical}),
    }:
        raise CandidateCaseError("native target-preprocess output inventory mismatch")
    preprocess_root = (plan.case_root / "preprocess").resolve(strict=True)
    for record in records:
        if record.get("artifact_type") != "regular_file":
            raise CandidateCaseError(f"unsupported generated preprocess record: {record}")
        try:
            declared = Path(str(record["path"]))
            if declared.is_symlink():
                raise CandidateCaseError(f"symlinked preprocess output: {declared}")
            output = declared.resolve(strict=True)
            output.relative_to(preprocess_root)
        except (KeyError, OSError, ValueError) as error:
            raise CandidateCaseError(f"unsafe generated preprocess record: {record}") from error
        if (
            not output.is_file()
            or output.stat().st_size != record.get("size_bytes")
            or _sha256(output) != record.get("sha256")
        ):
            raise CandidateCaseError(f"generated preprocess identity mismatch: {output}")
    receipts = document.get("stage_receipts")
    # Older manifests always included the two diagnostic panels.
    review = document.get("review_panels", True)
    stages = range(1, 32) if review else (*range(1, 29), 31)
    if not isinstance(review, bool) or not isinstance(receipts, list) or len(receipts) != len(stages):
        raise CandidateCaseError("native target-preprocess stage inventory mismatch")
    for number, record in zip(stages, receipts):
        try:
            receipt = Path(str(record["path"]))
            if not receipt.name.startswith(f"{number:02d}-"):
                raise ValueError("unexpected preprocess stage")
            if receipt.is_symlink():
                raise CandidateCaseError(f"symlinked preprocess receipt: {receipt}")
            resolved = receipt.resolve(strict=True)
            resolved.relative_to(preprocess_root / "_stage_receipts")
        except (KeyError, OSError, ValueError) as error:
            raise CandidateCaseError(f"unsafe preprocess stage receipt: {record}") from error
        if (
            resolved.stat().st_size != record.get("size_bytes")
            or _sha256(resolved) != record.get("sha256")
        ):
            raise CandidateCaseError(f"preprocess stage receipt changed: {resolved}")


def _stage_generated_protect_mask(
    plan: CandidateCasePlan, document: dict[str, Any]
) -> Path:
    """Authenticate the native mask for receipts created before it was exported."""

    preprocess_root = plan.case_root / "preprocess"
    receipt = preprocess_root / "_stage_receipts" / "19-inward-release-masks.json"
    mask = (
        preprocess_root
        / "target"
        / "headonly_final_densefront_clean_inward32_noeareye_v1"
        / "05_inward32_noeareye_masks"
        / "core_clean_front_protect_mask.png"
    )
    receipt_artifacts = document.get("stage_receipts")
    if not isinstance(receipt_artifacts, list):
        raise CandidateCaseError("native preprocess stage inventory is missing")
    expected_receipt = next(
        (
            record
            for record in receipt_artifacts
            if isinstance(record, dict) and record.get("path") == str(receipt)
        ),
        None,
    )
    if (
        expected_receipt is None
        or not receipt.is_file()
        or receipt.is_symlink()
        or receipt.stat().st_size != expected_receipt.get("size_bytes")
        or _sha256(receipt) != expected_receipt.get("sha256")
    ):
        raise CandidateCaseError("protect-mask stage receipt identity mismatch")
    try:
        stage = json.loads(receipt.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CandidateCaseError("invalid protect-mask stage receipt") from error
    claimed = stage.pop("receipt_payload_sha256", None)
    if (
        claimed != fingerprint(stage)
        or stage.get("kind") != "emms.target-preprocess-stage"
        or stage.get("status") != "completed"
        or stage.get("stage_id") != "19-inward-release-masks"
    ):
        raise CandidateCaseError("protect-mask stage receipt contract mismatch")
    output = next(
        (
            record
            for record in stage.get("outputs", [])
            if isinstance(record, dict) and record.get("path") == str(mask)
        ),
        None,
    )
    try:
        resolved = mask.resolve(strict=True)
        resolved.relative_to(preprocess_root.resolve(strict=True))
    except (OSError, ValueError) as error:
        raise CandidateCaseError("unsafe generated protect mask") from error
    if (
        output is None
        or mask.is_symlink()
        or not mask.is_file()
        or mask.stat().st_size != output.get("size_bytes")
        or _sha256(mask) != output.get("sha256")
    ):
        raise CandidateCaseError("generated protect-mask identity mismatch")
    return mask


def prepared_record_paths(plan: CandidateCasePlan) -> dict[str, Path]:
    """Return authenticated raw plus generated logical paths for downstream use."""

    verify_prepared_candidate_case(plan)
    document = json.loads(plan.preprocess_manifest.read_text(encoding="utf-8"))
    records = document.get("input_records", [])
    generated = document.get("generated_records", [])
    result: dict[str, Path] = {}
    for record in records:
        logical_path = str(record["logical_path"])
        path = Path(str(record["path"]))
        if logical_path in result:
            raise CandidateCaseError(f"duplicate preprocess input: {logical_path}")
        result[logical_path] = path
    for record in generated:
        result[str(record["logical_path"])] = Path(str(record["path"]))
    case = plan.case
    logical_path = (
        f"handoff/{case.identity}/{case.style}/{case.variant}/"
        "front_reliable_protect_mask.png"
    )
    if logical_path not in result:
        result[logical_path] = _stage_generated_protect_mask(plan, document)
    return result


__all__ = [
    "CandidateCaseError",
    "CandidateCasePlan",
    "InputBundle",
    "load_case",
    "plan_candidate_case",
    "prepared_record_paths",
    "verify_prepared_candidate_case",
]
