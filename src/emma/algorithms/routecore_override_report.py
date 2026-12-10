"""Stable, non-scientific RouteCore native-override reporting."""

from __future__ import annotations


OVERRIDE_LABELS = (
    "apply_per_gaussian_route_gradients",
    "weighted photometric losses",
    "source anchor objective",
    "human distribution prior",
    "canonical MVC masks",
    "canonical MVC tensor ops",
    "canonical MVC monitor primitives",
    "RouteCore image losses",
    "RouteCore Gaussian RGB/depth rendering",
    "RouteCore canonical geometry dispatch",
    "RouteCore Gaussian model creation dispatch",
    "RouteCore source-alpha reference builder",
    "RouteCore MV source-guidance reference builder",
    "RouteCore reference-camera selector",
    "RouteCore camera geometry",
    "RouteCore target center",
    "RouteCore canonical-target precomputation",
    "RouteCore bound-mesh alpha renderer reuse",
    "RouteCore optimizer LR schedule",
    "RouteCore SH-rest smooth regularizer",
    "RouteCore canonical-MVC front-focus mask",
    "RouteCore front-flow score loader",
    "RouteCore external-teacher target loader",
    "RouteCore per-view VHAP fit helpers",
    "RouteCore camera and target path helpers",
    "RouteCore GA-scene multiview assembly",
    "RouteCore GA-scene camera inventory",
    "RouteCore RGB tensor loader",
    "RouteCore grayscale tensor loader",
    "RouteCore static Gaussian map loaders",
    "RouteCore FLAME identity reuse",
    "RouteCore FLAME motion reuse",
    "canonical MVC monitor loss",
    "runtime mesh outside actuation",
    "runtime mesh responsibility",
    "canonical MVC view selection",
    "RouteCore index-set parser reuse",
    "canonical MVC mask loader",
    "canonical MVC textured mesh loader",
    "canonical MVC textured mesh rendering",
    "canonical MVC target cache",
    "canonical MVC Gaussian-score projection",
    "canonical MVC Gaussian alpha rendering",
    "RouteCore spherical-harmonic control",
    "RouteCore optimizer-group freeze primitive",
    "RouteCore Gaussian freeze-flag dispatch",
    "RouteCore checkpoint restore closure",
    "RouteCore saved front camera loader",
    "RouteCore GA-scene motion pose loader",
    "RouteCore cached FLAME mesh state apply",
    "RouteCore FLAME pose application and restore",
    "RouteCore FLAME pose snapshot",
    "RouteCore FLAME mesh-state capture",
    "RouteCore FLAME pose-cache installation",
    "RouteCore FLAME face orientation",
    "RouteCore FLAME static offset composition",
    "RouteCore FLAME mesh property update",
    "RouteCore FLAME timestep mesh selection",
    "RouteCore FLAME blend shapes",
    "RouteCore FLAME vertices to joints",
)


def report_native_overrides(*, loop_source_sha256: str) -> None:
    """Emit the historical ordered marker inventory with immediate flushes."""

    print(
        "[EMMS-NATIVE-OVERRIDE] readable RouteCore main loop "
        f"source_sha256={loop_source_sha256}",
        flush=True,
    )
    for label in OVERRIDE_LABELS:
        print(f"[EMMS-NATIVE-OVERRIDE] {label}", flush=True)


__all__ = ["OVERRIDE_LABELS", "report_native_overrides"]
