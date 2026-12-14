"""Export the stylized avatar with its FLAME motion and frontal preview."""

import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


def read_camera(front_camera):
    camera = json.loads(front_camera.read_text())
    if not isinstance(camera, dict) or any(
        type(camera.get(k)) is not int or camera[k] <= 0 for k in ("width", "height")
    ):
        raise ValueError("front camera requires positive integer dimensions")
    for field in ("world_view_transform", "full_proj_transform"):
        rows = camera.get(field, [])
        if not isinstance(rows, list) or len(rows) != 4 or any(
            not isinstance(row, list) or len(row) != 4
            or not all(type(x) in (int, float) and math.isfinite(x) for x in row) for row in rows
        ):
            raise ValueError(f"front camera requires a finite 4x4 {field}")
    if any(type(camera.get(k)) not in (int, float) or not 0 < camera[k] < math.pi for k in ("fovx", "fovy")):
        raise ValueError("front camera requires positive horizontal and vertical fields of view in radians")
    near, far = camera.get("znear", 0.01), camera.get("zfar", 100.0)
    if not all(type(x) in (int, float) and math.isfinite(x) for x in (near, far)) or not 0 < near < far:
        raise ValueError("front camera requires 0 < znear < zfar")
    return camera


def front_view(data):
    import torch

    from emma.rendering.camera_geometry import MiniCam

    return MiniCam(width=data["width"], height=data["height"], fovy=data["fovy"], fovx=data["fovx"],
                   znear=data.get("znear", 0.01), zfar=data.get("zfar", 100.0),
                   world_view_transform=torch.tensor(data["world_view_transform"], dtype=torch.float32, device="cuda"),
                   full_proj_transform=torch.tensor(data["full_proj_transform"], dtype=torch.float32, device="cuda"), timestep=0)


def render_frame(avatar, camera):
    """Render the current FLAME pose from one camera."""
    import torch

    from emma.rendering.model import render

    return render(camera, avatar, torch.ones(3, device="cuda"))["render"].detach().clamp(0, 1)


def export(case_key: str, run_id: str, output: Path, animation: Path | None = None) -> None:
    import torch
    from torchvision.utils import save_image

    from emma.inputs.animation import (
        load_motion,
        is_demo_portrait,
        validate_animation,
    )
    from emma.optimization.context import OptimizationPaths, export_identity, verify_final_checkpoint
    from emma.optimization.settings import PAPER_SETTINGS
    from emma.pipeline.inputs import plan_edit
    from emma.rendering.flame import apply_fitted_flame
    from emma.rendering.model import load_gaussian_model

    plan = plan_edit(case_key=case_key, run_id=run_id, for_export=True)
    paths = OptimizationPaths.build(plan, PAPER_SETTINGS)
    document = verify_final_checkpoint(plan, paths)
    identity = export_identity(plan, document)
    target = plan.inputs.selected_target
    demo = is_demo_portrait(target)
    motion = None
    if animation is not None:
        motion = validate_animation(animation, plan.inputs.source_scene, require_exp2_306=demo)
    elif demo:
        raise ValueError("the demo portraits require the held-out 306 EXP-2 scene")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp, torch.no_grad():
        stage = Path(tmp) / "avatar"
        stage.mkdir()
        model, _ = load_gaussian_model(
            source_path=str(plan.inputs.source_scene),
            checkpoint=str(paths.final_checkpoint),
        )
        if motion is None:
            motion = load_motion(plan.inputs.source_scene / "flame_param", model.flame_param["expr"].shape[1])
        apply_fitted_flame(model, identity, motion)
        camera = front_view(read_camera(plan.inputs.training_camera))
        save_image(render_frame(model, camera), stage / "preview.png")
        # PLY readers enable every stored SH degree. Preserve the checkpoint's active appearance.
        active_rest = (model.active_sh_degree + 1) ** 2 - 1
        model._features_rest[:, active_rest:, :].zero_()
        # The upstream viewer reads the complete rest-shape offset from one field.
        if "delta_static_offset" in model.flame_param:
            model.flame_param["static_offset"] = model.flame_param["static_offset"] + model.flame_param.pop("delta_static_offset")
        cloud = stage / "point_cloud.ply"
        model.save_ply(str(cloud))
        for path in (cloud, stage / "flame_param.npz"):
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(f"missing or empty avatar export: {path}")
        shutil.copyfile(plan.inputs.training_camera, stage / "front_camera.json")
        stage.rename(output)
    print(output / "point_cloud.ply", flush=True)


def run_renderer(module, arguments, *, gpu, run_id):
    from emma.optimization.process import GA_ROOT, PYTHON, build_environment
    from emma.paths import NETWORK_PREFIX

    environment = build_environment(run_id=run_id, gpu=gpu)
    command = [*NETWORK_PREFIX, str(PYTHON), "-m", module, *arguments]
    return subprocess.run(command, cwd=GA_ROOT, env=environment).returncode


def export_run(case_key: str, run_id: str, output: Path, *, gpu: int, animation: Path | None) -> int:
    command = ["--case", case_key, "--run-id", run_id, "--output", str(output.absolute())]
    if animation is not None:
        command.extend(["--animation", str(animation.resolve())])
    return run_renderer("emma.commands.export", command, gpu=gpu, run_id=run_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", dest="case_key", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--animation", type=Path)
    export(**vars(parser.parse_args()))
