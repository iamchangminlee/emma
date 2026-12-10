"""Export a finished run's rigged avatar for the GaussianAvatars viewer."""

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from emma.pipeline.candidate_case import plan_candidate_case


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
    from emma.evaluation.minicam import MiniCam

    return MiniCam(width=data["width"], height=data["height"], fovy=data["fovy"], fovx=data["fovx"],
                   znear=data.get("znear", 0.01), zfar=data.get("zfar", 100.0),
                   world_view_transform=torch.tensor(data["world_view_transform"], dtype=torch.float32, device="cuda"),
                   full_proj_transform=torch.tensor(data["full_proj_transform"], dtype=torch.float32, device="cuda"), timestep=0)


def render_frame(avatar, camera, timestep):
    import torch
    from emma.evaluation.gaussian_rgb_render import render

    pipe = SimpleNamespace(debug=False, compute_cov3D_python=False, convert_SHs_python=False)
    avatar.select_mesh_by_timestep(timestep)
    return render(camera, avatar, pipe, torch.ones(3, device="cuda"))["render"].detach().clamp(0, 1)


def export(case_key: str, run_id: str, output: Path, animation: Path | None = None) -> None:
    import torch
    from emma.evaluation.camera_geometry import build_minicam_from_transforms_frame, install_minicam, pick_reference_scene_camera
    from emma.evaluation.minicam import MiniCam
    from emma.evaluation.protocol import EXACT_MOTION_FIELDS, is_demo_portrait, load_evaluation_case, validate_animation
    from emma.evaluation.render import _verified_optimization_manifest, _zero_dynamic_offsets, load_edited_model

    from emma.pipeline.candidate_case import case_input_paths, load_case
    custom = load_case(case_key).identity == "custom"
    if custom:
        from emma.optimization.context import load_optimization_context
        optimization = load_optimization_context(case_key=case_key, run_id=run_id)
        plan = optimization.plan
        target = plan.input_bundle.payload_root / case_input_paths(plan.case)["selected_target"]
        demo = is_demo_portrait(target)
        if animation is not None:
            motion, frame_count = validate_animation(animation, require_exp2_306=demo)
        elif demo:
            raise ValueError("the demo portraits require --animation with the held-out 306 EXP-2 scene")
        else:
            motion = optimization.inputs.flame_motion_source
            frame_count = len(list(motion.glob("*.npz")))
            if not frame_count:
                raise ValueError(f"source scene has no FLAME motion: {motion}")
        # The shared checkpoint loader needs the optimization and motion, independent of evaluation views.
        case = SimpleNamespace(optimization=optimization, animation_motion_dir=motion,
                               animation_frame_count=frame_count)
    else:
        case = load_evaluation_case(case_key=case_key, run_id=run_id)
    _verified_optimization_manifest(case)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp, torch.no_grad():
        stage = Path(tmp) / "avatar"
        stage.mkdir()
        model, scene = load_edited_model(case, Path(tmp), "animation")
        _zero_dynamic_offsets(model, case.animation_frame_count)
        for field in (*EXACT_MOTION_FIELDS, "dynamic_offset"):
            if field in model.flame_param:
                model.flame_param[field] = model.flame_param[field][:case.animation_frame_count]
        install_minicam(MiniCam)
        if custom:
            camera = front_view(read_camera(case.optimization.inputs.front_camera))
        else:
            camera = build_minicam_from_transforms_frame(case.animation_cameras[0].frame, pick_reference_scene_camera(scene, 0))
        reference = {t: render_frame(model, camera, t) for t in {0, case.animation_frame_count - 1}}
        # PLY readers enable every stored SH degree. Preserve the checkpoint's active appearance.
        active_rest = (model.active_sh_degree + 1) ** 2 - 1
        model._features_rest[:, active_rest:, :].zero_()
        # The upstream viewer reads the complete rest-shape offset from one field.
        if "delta_static_offset" in model.flame_param:
            model.flame_param["static_offset"] = model.flame_param["static_offset"] + model.flame_param.pop("delta_static_offset")
        cloud = stage / "point_cloud.ply"
        model.save_ply(str(cloud))
        viewer = type(model)(model.max_sh_degree, n_shape=300)
        viewer.load_ply(str(cloud), has_target=False)
        attributes = ("_xyz", "_features_dc", "_features_rest", "_opacity", "_rotation", "_scaling", "binding")
        if (any(not torch.equal(getattr(viewer, name), getattr(model, name)) for name in attributes)
                or viewer.num_timesteps != case.animation_frame_count
                or any(not torch.equal(viewer.flame_param[k], v) for k, v in model.flame_param.items())):
            raise ValueError("exported avatar failed the viewer reload check")
        for t, expected in reference.items():
            actual = render_frame(viewer, camera, t)
            torch.testing.assert_close(actual, expected, rtol=0, atol=1 / 255)
            print(f"Verified viewer frame {t}, max RGB error {(actual - expected).abs().max().item():.6g}", flush=True)
        if custom:
            from torchvision.utils import save_image
            save_image(reference[0], stage / "preview.png")
            shutil.copyfile(case.optimization.inputs.front_camera, stage / "front_camera.json")
        stage.rename(output)
    print(output / "point_cloud.ply", flush=True)


def arguments(argv):
    parser = argparse.ArgumentParser(prog="emma export", description=__doc__)
    parser.add_argument("--case", required=True, dest="case_key")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", required=True, type=Path, help="new directory for the viewer files")
    parser.add_argument("--gpu", default=0, type=int)
    parser.add_argument("--animation", type=Path, help="tracked motion scene for a custom edit")
    args = parser.parse_args(argv)
    if args.animation is not None and not args.case_key.startswith("custom/"):
        parser.error("paper cases already specify a held-out sequence")
    return args


def run_renderer(module, arguments, *, gpu, run_id, output_root):
    from emma.optimization.process import GA_ROOT, PYTHON, build_environment
    from emma.paths import NETWORK_PREFIX

    environment = build_environment(run_id=run_id, gpu=gpu, output_root=output_root, bindings={})
    command = [*NETWORK_PREFIX, str(PYTHON), "-m", module, *arguments]
    return subprocess.run(command, cwd=GA_ROOT, env=environment).returncode


def main(argv=None):
    args = arguments(argv)
    if args.gpu < 0:
        raise ValueError("gpu must be non-negative")
    plan = plan_candidate_case(case_key=args.case_key, run_id=args.run_id)
    command = ["--case", args.case_key, "--run-id", args.run_id, "--output", str(args.output.absolute())]
    if args.animation is not None:
        command.extend(["--animation", str(args.animation.resolve())])
    return run_renderer("emma.commands.export", command, gpu=args.gpu, run_id=args.run_id,
                        output_root=plan.case_root)


if __name__ == "__main__":
    args = arguments(None)
    export(args.case_key, args.run_id, args.output, args.animation)
