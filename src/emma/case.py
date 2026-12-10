"""Versioned, path-independent scientific case identity."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Mapping

from emma.contracts.serialization import (
    ContractValidationError,
    FrozenDict,
    freeze_json,
    strict_object,
    thaw_json,
    validate_identifier,
    validate_relative_path,
    validate_schema_version,
    validate_sha256,
)


CASE_SCHEMA_VERSION = "emms.case.v1"
# Reserved outside the public style syntax so explicit style names keep their prompts.
IMAGE_ONLY_STYLE = "_reference"
CASE_ID_PREFIX = "emms-case-v1"
_SUBJECT_RE = re.compile(r"^[0-9]{3}$")


def canonical_style_slug(style: str) -> str:
    if not isinstance(style, str) or not style.strip():
        raise ContractValidationError("style must be a non-empty string")
    normalized = unicodedata.normalize("NFKD", style).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "_", normalized.lower()).strip("_")
    if not slug:
        raise ContractValidationError(f"style has no canonical ASCII representation: {style!r}")
    return slug


@dataclass(frozen=True)
class ArtifactReference:
    """A logical reference into the immutable EMMS input bundle."""

    logical_id: str
    relative_path: str
    sha256: str
    size_bytes: int

    def __post_init__(self) -> None:
        validate_identifier(self.logical_id, field="logical_id")
        object.__setattr__(
            self,
            "relative_path",
            validate_relative_path(self.relative_path, field="relative_path"),
        )
        validate_sha256(self.sha256, field="sha256")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise ContractValidationError("size_bytes must be an integer")
        if self.size_bytes < 0:
            raise ContractValidationError("size_bytes must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "logical_id": self.logical_id,
            "relative_path": self.relative_path,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ArtifactReference":
        strict_object(
            value,
            required={"logical_id", "relative_path", "sha256", "size_bytes"},
            context="artifact reference",
        )
        return cls(**dict(value))


@dataclass(frozen=True)
class ProtocolReference:
    protocol_id: str
    sha256: str

    def __post_init__(self) -> None:
        validate_identifier(self.protocol_id, field="protocol_id")
        validate_sha256(self.sha256, field="sha256")

    def to_dict(self) -> dict[str, str]:
        return {"protocol_id": self.protocol_id, "sha256": self.sha256}

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ProtocolReference":
        strict_object(
            value,
            required={"protocol_id", "sha256"},
            context="protocol reference",
        )
        return cls(protocol_id=value["protocol_id"], sha256=value["sha256"])


@dataclass(frozen=True)
class Case:
    """One scientific EMMS sample.

    The canonical ID is derived, never supplied by filesystem discovery:
    ``emms-case-v1/<three-digit-identity>/<exact-style>/<variant>``. Exact
    style spelling is intentional: it matches the frozen 280-case universe;
    ``style_slug`` is only a portable display/path helper. The canonical ID is
    a logical identifier and must never be joined directly to a filesystem root.
    """

    identity: str
    style: str
    variant: int
    selected_target_group: str = "canonical"
    selected_target_seed: int | None = None
    source_sequence: str = "EMO-1"
    camera_protocol: str = "legacy_headonly_camera_set_v1"
    motion_protocol: str = "legacy_headonly_motion_set_v1"
    metadata: FrozenDict = field(default_factory=FrozenDict)
    schema_version: str = CASE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        validate_schema_version(self.schema_version)
        if self.schema_version != CASE_SCHEMA_VERSION:
            raise ContractValidationError(
                f"unsupported Case schema {self.schema_version!r}; expected {CASE_SCHEMA_VERSION!r}"
            )
        if not isinstance(self.identity, str) or (self.identity != "custom" and not _SUBJECT_RE.fullmatch(self.identity)):
            raise ContractValidationError("identity must be a three-digit paper subject or custom")
        if "/" in self.style or "\\" in self.style:
            raise ContractValidationError("style must be one canonical logical-ID segment")
        canonical_style_slug(self.style)
        if isinstance(self.variant, bool) or self.variant not in {1, 2}:
            raise ContractValidationError("variant must be exactly 1 or 2")
        validate_identifier(self.selected_target_group, field="selected_target_group")
        if self.selected_target_seed is not None and (
            isinstance(self.selected_target_seed, bool)
            or not isinstance(self.selected_target_seed, int)
            or self.selected_target_seed < 0
        ):
            raise ContractValidationError("selected_target_seed must be a non-negative integer or null")
        for field_name in ("source_sequence", "camera_protocol", "motion_protocol"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value:
                raise ContractValidationError(f"{field_name} must be a non-empty string")
        object.__setattr__(self, "metadata", freeze_json(self.metadata))

    @property
    def style_slug(self) -> str:
        return canonical_style_slug(self.style)

    @property
    def case_id(self) -> str:
        return f"{CASE_ID_PREFIX}/{self.identity}/{self.style}/{self.variant}"

    @property
    def legacy_case_key(self) -> str:
        return f"{self.identity}/{self.style}/{self.variant}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "case_id": self.case_id,
            "identity": self.identity,
            "style": self.style,
            "variant": self.variant,
            "selected_target": {
                "group": self.selected_target_group,
                "seed": self.selected_target_seed,
            },
            "source_binding": {"sequence": self.source_sequence},
            "protocol_binding": {
                "camera": self.camera_protocol,
                "motion": self.motion_protocol,
            },
            "legacy_case_key": self.legacy_case_key,
            "metadata": thaw_json(self.metadata),
        }

    def to_record(self) -> dict[str, Any]:
        """Return the exact per-case record shape used by the frozen universe."""

        record = self.to_dict()
        record.pop("schema_version")
        record.pop("metadata")
        return record

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "Case":
        strict_object(
            value,
            required={
                "case_id",
                "identity",
                "style",
                "variant",
                "selected_target",
                "source_binding",
                "protocol_binding",
                "legacy_case_key",
            },
            optional={"schema_version", "metadata"},
            context="Case",
        )
        selected_target = strict_object(
            value["selected_target"],
            required={"group", "seed"},
            context="Case.selected_target",
        )
        source_binding = strict_object(
            value["source_binding"], required={"sequence"}, context="Case.source_binding"
        )
        protocol_binding = strict_object(
            value["protocol_binding"],
            required={"camera", "motion"},
            context="Case.protocol_binding",
        )
        case = cls(
            schema_version=value.get("schema_version", CASE_SCHEMA_VERSION),
            identity=value["identity"],
            style=value["style"],
            variant=value["variant"],
            selected_target_group=selected_target["group"],
            selected_target_seed=selected_target["seed"],
            source_sequence=source_binding["sequence"],
            camera_protocol=protocol_binding["camera"],
            motion_protocol=protocol_binding["motion"],
            metadata=freeze_json(value.get("metadata", {})),
        )
        if value["case_id"] != case.case_id:
            raise ContractValidationError(
                f"case_id {value['case_id']!r} does not match canonical {case.case_id!r}"
            )
        if value["legacy_case_key"] != case.legacy_case_key:
            raise ContractValidationError("legacy_case_key does not match the Case fields")
        return case
