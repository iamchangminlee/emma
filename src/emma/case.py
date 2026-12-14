"""Style selection and the case identity used by existing runs."""

import re
from dataclasses import dataclass

IMAGE_ONLY_STYLE = "_reference"
TEXTURE_HINT = re.compile(r"[a-z0-9][a-z0-9_-]{0,47}")


@dataclass(frozen=True)
class Case:
    style: str

    def __post_init__(self):
        if self.style != IMAGE_ONLY_STYLE and not TEXTURE_HINT.fullmatch(self.style):
            raise ValueError(f"invalid texture hint: {self.style!r}")

    @property
    def style_slug(self) -> str:
        return re.sub(r"[^a-z0-9]+", "_", self.style).strip("_")

    @property
    def key(self) -> str:
        return f"custom/{self.style}/1"
