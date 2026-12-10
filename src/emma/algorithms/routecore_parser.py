"""Build the RouteCore optimizer parser from pinned framework schemas.

The GaussianAvatar-Editor parameter classes remain external dependencies.  This
module owns only EMMS's small parser composition boundary and the five
performance-only flags added by the historical fast launcher.
"""

from __future__ import annotations

from types import ModuleType
from typing import Any


def build_optimizer_parser(detached: ModuleType) -> tuple[Any, Any, Any, Any]:
    """Return the parser and parameter groups without changing their order."""

    parser = detached.ArgumentParser(
        description="Joint optimization: multi-view confidence + animation"
    )
    model = detached.ModelParams(parser)
    optimization = detached.OptimizationParams(parser)
    pipeline = detached.PipelineParams(parser)
    detached.add_optimizer_args(parser)
    parser.add_argument(
        "--fast-skip-unused-render-outputs",
        action="store_true",
        default=detached.SUPPRESS,
        help="Skip renderer outputs that this optimizer never consumes.",
    )
    parser.add_argument(
        "--fast-defer-monitor-stats",
        action="store_true",
        default=detached.SUPPRESS,
        help="Batch metric-only canonical MVC scalar transfers at iteration end.",
    )
    parser.add_argument(
        "--fast-skip-zero-weight-prep",
        action="store_true",
        default=detached.SUPPRESS,
        help="Skip side-photo/depth preparation when weights are exactly zero.",
    )
    parser.add_argument(
        "--fast-skip-routecore-diagnostics",
        action="store_true",
        default=detached.SUPPRESS,
        help="Skip routecore visualization renders and diagnostic PNGs.",
    )
    parser.add_argument(
        "--fast-preserve-pose-cache-restore",
        action="store_true",
        default=detached.SUPPRESS,
        help="Restore the iteration-start FLAME mesh state after every MV view.",
    )
    return parser, model, optimization, pipeline


__all__ = ["build_optimizer_parser"]
