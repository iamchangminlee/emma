"""Run EMMA's optimization loop with GaussianAvatar-Editor.

Load the renderer first to preserve the original initialization order, then
verify the release before importing the optimization loop and its adapters.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import ModuleType
from typing import Sequence


class RouteCoreBackendError(RuntimeError):
    """Raised when the detached/native composition is ambiguous."""


def _arguments(values: Sequence[str]) -> tuple[Path, list[str]]:
    argv = list(values)
    if len(argv) < 3 or argv[0] != "--optimizer-script":
        raise RouteCoreBackendError("expected --optimizer-script OPTIMIZER -- optimizer arguments")
    optimizer = Path(argv[1]).resolve()
    if argv[2] != "--":
        raise RouteCoreBackendError("missing optimizer argument separator")
    if optimizer.name != "optimize_character.py" or not optimizer.is_file() or optimizer.is_symlink():
        raise RouteCoreBackendError(f"unsafe detached optimizer: {optimizer}")
    return optimizer, argv[3:]


def _load_detached_optimizer(path: Path) -> ModuleType:
    parent = str(path.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    spec = importlib.util.spec_from_file_location("emms_detached_routecore", path)
    if spec is None or spec.loader is None:
        raise RouteCoreBackendError(f"cannot import detached optimizer: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _parser(detached: ModuleType):
    # The external module supplies its argument-group classes while EMMS owns
    # the final parser composition.
    from emma.algorithms.routecore_parser import build_optimizer_parser

    return build_optimizer_parser(detached)


def main(argv: Sequence[str] | None = None) -> int:
    optimizer_path, optimizer_argv = _arguments(sys.argv[1:] if argv is None else argv)
    detached = _load_detached_optimizer(optimizer_path)
    from emma.runtime.release import verify_release

    release = verify_release()
    from emma.algorithms.routecore_loop_runtime_phase import main_opt
    from emma.algorithms.routecore_runtime_installation import (
        install_runtime_overrides,
    )

    install_runtime_overrides(detached)
    parser, model, optimization, pipeline = _parser(detached)
    arguments = parser.parse_args(optimizer_argv)
    from emma.algorithms.routecore_override_report import report_native_overrides

    report_native_overrides(loop_source_sha256=release["loop_sha256"])
    main_opt(
        detached,
        arguments,
        model.extract(arguments),
        optimization.extract(arguments),
        pipeline.extract(arguments),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["RouteCoreBackendError", "main"]
