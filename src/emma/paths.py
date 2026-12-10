"""Canonical EMMS source, data, and environment paths.

This module is intentionally standard-library only so bootstrap planners and
typed contracts share one path authority before the scientific environment
exists.
"""

from __future__ import annotations

import os
from pathlib import Path


EMMS_SOURCE_ROOT = Path(__file__).resolve().parents[2]
EMMS_DATA_ROOT = Path(os.environ.get("EMMA_DATA_ROOT", EMMS_SOURCE_ROOT / "work")).expanduser().resolve()
EMMA_RESOURCE_ROOT = Path(os.environ.get("EMMA_RESOURCE_ROOT", EMMS_DATA_ROOT)).expanduser().resolve()
EMMS_RUNTIME_ROOT = EMMA_RESOURCE_ROOT / "runtime"
EMMS_STAGING_ROOT = EMMA_RESOURCE_ROOT / "staging"
EMMS_CACHE_ROOT = EMMS_DATA_ROOT / "caches"

EMMS_ENV_ROOT = EMMS_RUNTIME_ROOT / "envs"
EMMS_UNIFIED_V5_CANDIDATE_PREFIX = EMMS_ENV_ROOT / "emms-unified-v5-candidate"
EMMS_FINAL_PREFIX = EMMS_ENV_ROOT / "emms"
EMMS_DEPENDENCY_SOURCE_ROOT = EMMS_STAGING_ROOT / "dependencies"
NETWORK_PREFIX = ("/usr/bin/unshare", "--net", "--map-root-user", "--")


def captured_path(value: str) -> Path:
    """Locate a file described by an authenticated paper runtime receipt."""
    return EMMA_RESOURCE_ROOT / Path(value).relative_to("/data2/changmin/EMMS")
