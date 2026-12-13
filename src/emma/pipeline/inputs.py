"""Resolve the authenticated inputs and outputs for one avatar edit."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

from emma.case import Case
from emma.inputs.face_parser import PARSER_DIR
from emma.inputs.files import load_manifest, verify_inputs
from emma.paths import EMMS_DATA_ROOT
from emma.runtime.integrity import IntegrityError, fingerprint, verified_document
from emma.runtime.integrity import sha256_file as _sha256

RECIPE_ID = "emms_gpt_full_v11"
_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
RUN_INPUT_BINDINGS = EMMS_DATA_ROOT / "runtime" / "input-bindings"


@dataclass(frozen=True)
class InputBundle:
    """The saved input copy shared by runs with identical inputs."""

    root: Path
    manifest_sha256: str
    payload_identity_sha256: str

    @property
    def manifest(self) -> Path:
        return self.root / "detached_bundle_manifest.json"

    @property
    def payload_root(self) -> Path:
        return self.root / f"payload-{self.payload_identity_sha256[:20]}"


class InputError(RuntimeError):
    """An edit cannot safely use these inputs or saved results."""


@dataclass(frozen=True)
class EditInputs:
    selected_target: Path
    source_checkpoint: Path
    source_scene: Path
    training_camera: Path
    face_parser_model: Path


@dataclass(frozen=True)
class Supervision:
    """Verified target assets and the neutral poses used by maps and fitting."""

    front: Path
    mesh: Path
    flame: Path
    protect_mask: Path
    neutral_motion: Path
    side_motion: Path


@dataclass(frozen=True)
class EditPlan:
    case: Case
    run_id: str
    supervision_id: str
    map_id: str
    recipe_id: str
    case_root: Path
    preprocess_manifest: Path
    map_root: Path
    optimization_root: Path
    inputs: EditInputs
    records: list[dict]
    input_integrity: dict
    input_bundle: InputBundle

    def handoff_fields(self) -> dict[str, Any]:
        """The input and run identity shared by handoff publication and reload."""
        return {
            "schema_version": 1,
            "kind": "emms.target-preprocess-handoff",
            "status": "completed",
            "case": self.case.to_dict(),
            "run_id": self.supervision_id,
            "paths": {
                "case_root": str(self.case_root),
                "preprocess_manifest": str(self.preprocess_manifest),
                "map_root": str(self.case_root / "map"),
                "optimization_root": str(self.case_root / "optimization"),
            },
            "input_records": self.records,
            "input_integrity": self.input_integrity,
            "input_bundle": {
                "manifest": str(self.input_bundle.manifest),
                "manifest_sha256": self.input_bundle.manifest_sha256,
                "payload_root": str(self.input_bundle.payload_root),
            },
        }


def load_case(case_key: str) -> Case:
    match = re.fullmatch(r"custom/([^/]+)/1", case_key)
    if match is None:
        raise InputError(f"invalid avatar case: {case_key}")
    try:
        return Case(match[1])
    except ValueError as error:
        raise InputError(f"invalid avatar case: {case_key}") from error


def case_input_paths(case: Case) -> dict[str, str]:
    return {
        "selected_target": f"targets/{case.identity}/{case.style}/{case.variant}.png",
        "source_checkpoint": f"sources/{case.identity}/chkpnt600000.pth",
        "source_scene": f"sources/{case.identity}/scene",
        "training_camera": f"cameras/training/{case.identity}.json",
        "face_parser_model": PARSER_DIR,
    }


class RunBinding(NamedTuple):
    bundle: InputBundle
    target_id: str
    map_id: str


def read_binding(run_id: str, case_key: str) -> RunBinding:
    """Resolve immutable inputs and the independent owners of the target and maps."""
    if not _RUN_ID.fullmatch(run_id):
        raise InputError(f"invalid run_id: {run_id!r}")
    path = RUN_INPUT_BINDINGS / f"{run_id}.json"
    if not path.exists() and not path.is_symlink():
        raise InputError(
            f"no inputs registered for {case_key}, run {run_id!r}; run python emma.py edit first"
        )
    try:
        document = verified_document(path, "binding_payload_sha256")
        if (document.get("schema_version") != 1 or document.get("kind") != "emms.run-input-bundle-binding"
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
        owner = document.get("supervision_id", run_id)
        map_id = document.get("map_id", owner)
        if not _RUN_ID.fullmatch(owner) or not _RUN_ID.fullmatch(map_id):
            raise ValueError("invalid supervision run ID")
        bundle = InputBundle(root, raw["manifest_sha256"], raw["payload_identity_sha256"])
        return RunBinding(bundle, owner, map_id)
    except (IntegrityError, OSError, KeyError, TypeError, ValueError) as error:
        raise InputError(f"invalid run input binding: {path}: {error}") from error


def plan_edit(*, case_key: str, run_id: str) -> EditPlan:
    case = load_case(case_key)
    recipe_id = RECIPE_ID
    descriptor, owner, map_id = read_binding(run_id, case_key)
    try:
        bundle = load_manifest(descriptor.manifest, descriptor.manifest_sha256)
        if (bundle["payload_identity_sha256"] != descriptor.payload_identity_sha256
                or not isinstance(bundle["records"], list)
                or fingerprint(bundle["records"]) != descriptor.payload_identity_sha256
                or case_key not in bundle["qualification_case_set"]):
            raise InputError(f"input inventory mismatch: {descriptor.manifest}")
        records, integrity = verify_inputs(descriptor.payload_root, bundle["records"], case_input_paths(case))
    except (KeyError, TypeError, ValueError) as error:
        raise InputError(f"invalid input manifest: {descriptor.manifest}") from error

    def run_root(name):
        root = EMMS_DATA_ROOT / "results" / name / recipe_id / case.identity / case.style_slug / str(case.variant)
        if root.resolve() != root:
            raise InputError(f"unsafe run directory: {root}")
        return root

    # Paths in the target handoff always describe its original run, even if we build fresh maps.
    case_root = run_root(owner)
    return EditPlan(
        case=case,
        run_id=run_id,
        supervision_id=owner,
        map_id=map_id,
        recipe_id=recipe_id,
        case_root=case_root,
        preprocess_manifest=case_root / "preprocess" / "case_inputs.json",
        map_root=run_root(map_id) / "map",
        optimization_root=run_root(run_id) / "optimization",
        inputs=EditInputs(**{r["logical_role"]: Path(r["path"]) for r in records}),
        records=records,
        input_integrity=integrity,
        input_bundle=descriptor,
    )


def verify_prepared_inputs(plan: EditPlan) -> dict[str, Any]:
    """Validate and return the target-supervision handoff."""
    path = plan.preprocess_manifest
    try:
        document = verified_document(path, "manifest_payload_sha256")
    except IntegrityError as error:
        raise InputError(str(error)) from error

    expected = plan.handoff_fields()
    # Older releases always wrote EMO-1, regardless of the actual scene.
    legacy_case = dict(expected["case"], source_binding={"sequence": "EMO-1"})
    if document.get("case") == legacy_case:
        expected["case"] = legacy_case
    if document.get("preprocess_stage_layout", 1) in (1, 2, 3, 4):
        expected.update(network_fallback=False, legacy_paths_opened=0)
        expected["input_integrity"] = dict(plan.input_integrity, provenance_source_uris_opened=0)
    # Early releases serialized inputs in a different order and included an evaluation path.
    records = document.get("input_records")
    if (not isinstance(records, list) or len(records) != len(plan.records)
            or any(record not in records for record in plan.records)):
        raise InputError(f"raw input binding mismatch: {path}")
    expected["input_records"] = records
    old_paths = {**expected["paths"], "evaluation_root": str(plan.case_root / "evaluation")}
    if document.get("paths") == old_paths:
        expected["paths"] = old_paths
    if document.get("recipe_id") is not None:
        raise InputError(f"unexpected preprocessing recipe: {path}")
    for key, value in expected.items():
        if document.get(key) != value:
            raise InputError(f"preprocessing {key} mismatch: {path}")
    return document


def _verify_artifact(record: dict, root: Path) -> Path:
    path = Path(record["path"])
    if (not path.is_absolute() or path.resolve() != path or not path.is_relative_to(root)
            or not path.is_file() or path.stat().st_size != record.get("size_bytes")
            or _sha256(path) != record.get("sha256")):
        raise InputError(f"missing, redirected or modified preprocessing output: {path}")
    return path


class SupervisionFile(NamedTuple):
    key: str
    role: str
    path: Path | None


def supervision_files(case: Case, paths, template: Path | None = None) -> dict[str, SupervisionFile]:
    """Map saved logical names to their physical outputs. Only the VHAP track varies."""
    handoff = f"handoff/{case.legacy_case_key}"
    poses = f"map_prerequisites/{case.legacy_case_key}"
    return {
        "texture": SupervisionFile(f"{handoff}/{paths.final_texture_image.name}",
                                   "generated_target_texture", paths.final_texture_image),
        "material": SupervisionFile(f"{handoff}/{paths.final_mtl.name}", "generated_target_material", paths.final_mtl),
        "mesh": SupervisionFile(f"{handoff}/{paths.final_obj.name}", "generated_target_mesh", paths.final_obj),
        "front": SupervisionFile(f"{handoff}/{paths.final_front.name}", "generated_target_front", paths.final_front),
        "flame": SupervisionFile(f"{handoff}/{paths.final_param.name}", "generated_target_flame", paths.final_param),
        "protect_mask": SupervisionFile(f"{handoff}/front_reliable_protect_mask.png",
                                        "generated_front_reliable_protect_mask", paths.protect_mask),
        "neutral_motion": SupervisionFile(f"{poses}/source_neutral_motion.npz",
                                          "generated_source_neutral_motion", paths.source_neutral_motion),
        "side_motion": SupervisionFile(f"{poses}/source_side_motion.npz",
                                       "generated_source_side_motion", paths.source_side_motion),
        "template": SupervisionFile(f"{poses}/target_template.obj", "generated_target_template", template),
    }


def load_supervision(plan: EditPlan, *, for_export: bool = False) -> Supervision:
    """Authenticate the handoff and translate its saved names into fitting inputs."""
    from emma.preprocessing.context import TARGET_PREPROCESS_RECIPE as recipe, TargetPreprocessPaths

    document = verify_prepared_inputs(plan)
    if not for_export and document.get("producer_sha256") != recipe.producer(plan.case):
        raise InputError(
            "Preprocessing code or prompt differs from this run or was not recorded. "
            "Use a fresh --run-id for a new edit or --reexport for a completed avatar."
        )
    if (document.get("preprocess_recipe_id") != recipe.recipe_id
            or (not for_export and document.get("recipe_fingerprint") != recipe.fingerprint)):
        raise InputError("preprocessing settings do not match the saved run")

    paths = TargetPreprocessPaths.build(plan)
    inventory = supervision_files(plan.case, paths)
    required = {item.key for item in inventory.values()}
    layout = document.get("preprocess_stage_layout", 1)
    if layout in (2, 3, 4, 5):
        skipped = {2, 17, 20, 24}
        if layout >= 3:
            skipped.add(8)
        if layout >= 4:
            skipped.update((19, 21))
        stages = [n for n in range(1, 28) if n not in skipped]
    elif layout == 1:
        required.add(f"handoff/{plan.case.legacy_case_key}/adopted_target.env")
        review = document.get("review_panels", True)
        if not isinstance(review, bool):
            raise InputError("invalid preprocess review flag")
        stages = range(1, 32) if review else (*range(1, 29), 31)
    else:
        raise InputError("unsupported preprocessing layout")

    try:
        receipts = document["stage_receipts"]
        if not isinstance(receipts, list) or len(receipts) != len(stages):
            raise InputError("incomplete preprocessing stage history")
        for number, record in zip(stages, receipts):
            receipt = _verify_artifact(record, paths.receipts)
            if not receipt.name.startswith(f"{number:02d}-"):
                raise InputError(f"unexpected preprocessing stage: {receipt}")

        files = {}
        for record in document["generated_records"]:
            key = record["logical_path"]
            if record["artifact_type"] != "regular_file" or key in files:
                raise InputError(f"invalid preprocessing record: {key}")
            files[key] = _verify_artifact(record, paths.root)
        if layout == 1 and inventory["protect_mask"].key not in files:
            files[inventory["protect_mask"].key] = _legacy_protect_mask(paths, receipts)
        if set(files) != required:
            raise InputError("preprocessing output inventory mismatch")
        if layout >= 4:
            for item in inventory.values():
                if item.path is not None and files[item.key] != item.path:
                    raise InputError(f"unexpected location for {item.key}: {files[item.key]}")
            if not paths.is_track_mesh(files[inventory["template"].key]):
                raise InputError("unexpected VHAP template location")
        verified = {name: files[item.key] for name, item in inventory.items()}
        return Supervision(
            front=verified["front"], mesh=verified["mesh"], flame=verified["flame"],
            protect_mask=verified["protect_mask"], neutral_motion=verified["neutral_motion"],
            side_motion=verified["side_motion"],
        )
    except (KeyError, TypeError, ValueError, IntegrityError) as error:
        raise InputError(f"invalid preprocessing record in {plan.preprocess_manifest}: {error}") from error


def _legacy_protect_mask(paths, receipts) -> Path:
    """The earliest handoffs recorded this mask only in the stage receipt."""
    stage_id = "19-inward-release-masks"
    path = paths.receipts / f"{stage_id}.json"
    if not any(record["path"] == str(path) for record in receipts):
        raise InputError("missing protect-mask stage")
    stage = verified_document(path, "receipt_payload_sha256")
    if (stage.get("kind") != "emms.target-preprocess-stage"
            or stage.get("status") != "completed" or stage.get("stage_id") != stage_id):
        raise InputError("protect-mask stage receipt mismatch")
    for record in stage["outputs"]:
        if record["path"] == str(paths.protect_mask):
            return _verify_artifact(record, paths.root)
    raise InputError("missing protection mask")
