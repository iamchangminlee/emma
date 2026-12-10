"""Versioned, path-independent scientific case identity."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from emma.contracts.serialization import (
    ContractValidationError,
    FrozenDict,
    freeze_json,
    thaw_json,
    validate_identifier,
    validate_schema_version,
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
class Case:
    """Identify an edit consistently in the input bundle and saved manifests."""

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
