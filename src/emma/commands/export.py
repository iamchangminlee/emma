"""Save the edited rig and verify that it reloads with its original motion."""

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from emma.pipeline.candidate_case import plan_candidate_case
from emma.runtime.integrity import sha256_file
from emma.runtime.profile import fingerprint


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
    from emma.rendering.minicam import MiniCam

    return MiniCam(width=data["width"], height=data["height"], fovy=data["fovy"], fovx=data["fovx"],
                   znear=data.get("znear", 0.01), zfar=data.get("zfar", 100.0),
                   world_view_transform=torch.tensor(data["world_view_transform"], dtype=torch.float32, device="cuda"),
                   full_proj_transform=torch.tensor(data["full_proj_transform"], dtype=torch.float32, device="cuda"), timestep=0)


def render_frame(avatar, camera, timestep):
    import torch
    from emma.rendering.gaussian_rgb_render import render

    pipe = SimpleNamespace(debug=False, compute_cov3D_python=False, convert_SHs_python=False)
    avatar.select_mesh_by_timestep(timestep)
    return render(camera, avatar, pipe, torch.ones(3, device="cuda"))["render"].detach().clamp(0, 1)


def _verify_checkpoint(optimization):
    path = optimization.paths.final_manifest
    document = json.loads(path.read_text(encoding="utf-8"))
    claimed = document.pop("manifest_payload_sha256", None)
    if claimed != fingerprint(document):
        raise ValueError(f"optimization manifest fingerprint mismatch: {path}")
    if document.get("status") != "completed":
        raise ValueError(f"optimization manifest is incomplete: {path}")
    final = document["artifacts"]["final_checkpoint"]
    checkpoint = optimization.paths.final_checkpoint
    if Path(final["path"]) != checkpoint or final["sha256"] != sha256_file(checkpoint):
        raise ValueError("final checkpoint does not match its optimization manifest")


def export(case_key: str, run_id: str, output: Path, animation: Path | None = None) -> None:
    import torch
    from torchvision.utils import save_image

    from emma.inputs.animation import EXACT_MOTION_FIELDS, is_demo_portrait, validate_animation
    from emma.optimization.context import load_optimization_context
    from emma.pipeline.candidate_case import case_input_paths
    from emma.rendering.model_loader import load_gaussian_model, zero_dynamic_offsets

    optimization = load_optimization_context(case_key=case_key, run_id=run_id)
    plan = optimization.plan
    target = plan.input_bundle.payload_root / case_input_paths(plan.case)["selected_target"]
    demo = is_demo_portrait(target)
    if animation is not None:
        motion, frame_count = validate_animation(animation, require_exp2_306=demo)
    elif demo:
        raise ValueError("the demo portraits require the held-out 306 EXP-2 scene")
    else:
        motion = optimization.inputs.flame_motion_source
        frame_count = len(list(motion.glob("*.npz")))
        if not frame_count:
            raise ValueError(f"source scene has no FLAME motion: {motion}")
    _verify_checkpoint(optimization)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp, torch.no_grad():
        stage = Path(tmp) / "avatar"
        stage.mkdir()
        model, _ = load_gaussian_model(SimpleNamespace(
            source_path=str(optimization.inputs.source_scene),
            out_dir=tmp,
            checkpoint=str(optimization.paths.final_checkpoint),
            vhap_param=str(optimization.inputs.target_param),
            vhap_template_mesh="",
            flame_motion_source_dir=str(motion),
            flame_motion_fields=",".join(EXACT_MOTION_FIELDS),
        ))
        zero_dynamic_offsets(model, frame_count)
        for field in (*EXACT_MOTION_FIELDS, "dynamic_offset"):
            if field in model.flame_param:
                model.flame_param[field] = model.flame_param[field][:frame_count]
        camera = front_view(read_camera(optimization.inputs.front_camera))
        reference = {t: render_frame(model, camera, t) for t in {0, frame_count - 1}}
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
                or viewer.num_timesteps != frame_count
                or any(not torch.equal(viewer.flame_param[k], v) for k, v in model.flame_param.items())):
            raise ValueError("exported avatar failed the viewer reload check")
        for t, expected in reference.items():
            actual = render_frame(viewer, camera, t)
            torch.testing.assert_close(actual, expected, rtol=0, atol=1 / 255)
            print(f"Verified viewer frame {t}, max RGB error {(actual - expected).abs().max().item():.6g}", flush=True)
        save_image(reference[0], stage / "preview.png")
        shutil.copyfile(optimization.inputs.front_camera, stage / "front_camera.json")
        stage.rename(output)
    print(output / "point_cloud.ply", flush=True)


def run_renderer(module, arguments, *, gpu, run_id, output_root):
    from emma.optimization.process import GA_ROOT, PYTHON, build_environment
    from emma.paths import NETWORK_PREFIX

    environment = build_environment(run_id=run_id, gpu=gpu, output_root=output_root, bindings={})
    command = [*NETWORK_PREFIX, str(PYTHON), "-m", module, *arguments]
    return subprocess.run(command, cwd=GA_ROOT, env=environment).returncode


def export_run(case_key: str, run_id: str, output: Path, *, gpu: int, animation: Path | None) -> int:
    plan = plan_candidate_case(case_key=case_key, run_id=run_id)
    command = ["--case", case_key, "--run-id", run_id, "--output", str(output.absolute())]
    if animation is not None:
        command.extend(["--animation", str(animation.resolve())])
    return run_renderer("emma.commands.export", command, gpu=gpu, run_id=run_id, output_root=plan.case_root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", dest="case_key", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--animation", type=Path)
    export(**vars(parser.parse_args()))
