"""Style selection and the case identity used by existing runs."""

import re
from dataclasses import dataclass
from typing import ClassVar

IMAGE_ONLY_STYLE = "_reference"


@dataclass(frozen=True)
class Case:
    style: str
    identity: ClassVar[str] = "custom"
    variant: ClassVar[int] = 1

    def __post_init__(self):
        if self.style != IMAGE_ONLY_STYLE and not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", self.style):
            raise ValueError(f"invalid texture hint: {self.style!r}")

    @property
    def style_slug(self) -> str:
        return re.sub(r"[^a-z0-9]+", "_", self.style).strip("_")

    @property
    def legacy_case_key(self) -> str:
        return f"{self.identity}/{self.style}/{self.variant}"

    def to_dict(self) -> dict:
        # Preserve the identity stored in input bundles and completed stage manifests.
        return {
            "schema_version": "emms.case.v1",
            "case_id": f"emms-case-v1/{self.legacy_case_key}",
            "identity": self.identity,
            "style": self.style,
            "variant": self.variant,
            "selected_target": {"group": "canonical", "seed": None},
            "source_binding": {"sequence": "EMO-1"},
            "protocol_binding": {
                "camera": "legacy_headonly_camera_set_v1",
                "motion": "legacy_headonly_motion_set_v1",
            },
            "legacy_case_key": self.legacy_case_key,
            "metadata": {},
        }
