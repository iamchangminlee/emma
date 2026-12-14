"""Stylize a rigged GaussianAvatar and save the animated avatar and an MP4."""

import argparse
import json
import os
import re
import shlex
import sys
from pathlib import Path

from emma.case import IMAGE_ONLY_STYLE, TEXTURE_HINT, Case
from emma.commands import export, render
from emma.commands.prepare import prepare
from emma.paths import EMMA_RESOURCE_ROOT, EMMS_DATA_ROOT, EMMS_SOURCE_ROOT
from emma.pipeline.inputs import _RUN_ID, plan_edit
from emma.rendering.multiview import scene_images


def source_checkpoint(avatar):
    checkpoints = [path for path in avatar.glob("*.pth") if path.is_file()]
    if len(checkpoints) != 1:
        raise ValueError(f"expected one .pth in {avatar}, found {len(checkpoints)}")
    return checkpoints[0]


def validate_scene(scene, timestep=0):
    if not (scene / "canonical_flame_param.npz").is_file():
        raise ValueError(f"tracked GA scene is missing canonical_flame_param.npz: {scene}")
    motion = sorted((scene / "flame_param").glob("*.npz"))
    if not motion or any(p.name != f"{i:05d}.npz" for i, p in enumerate(motion)):
        raise ValueError(f"expected consecutive source FLAME files starting at 00000.npz: {scene}")
    return scene_images(scene, timestep, check_files=True)


def validate_view(scene, target, front_camera):
    from PIL import Image

    from emma.optimization.settings import PAPER_SETTINGS

    rig = PAPER_SETTINGS.camera
    available = validate_scene(scene, rig.ga_timestep)
    missing = sorted(set(range(rig.view_count - 1)) - available.keys())
    if missing:
        raise ValueError(f"missing scene camera IDs {missing} at timestep {rig.ga_timestep}. "
                         "Export all 16 calibrated cameras before editing.")
    camera = export.read_camera(front_camera)
    with Image.open(target) as image:
        if image.format != "PNG" or image.size != (camera["width"], camera["height"]):
            raise ValueError(f"target must be a {camera['width']} × {camera['height']} PNG matching the front camera")


def animation_scene(avatar, scene, target, animation):
    from emma.inputs.animation import is_demo_portrait, validate_animation

    if animation is None and avatar is not None and os.path.lexists(avatar / "animation"):
        animation = avatar / "animation"
    demo = is_demo_portrait(target)
    if animation is None:
        if demo:
            raise ValueError("the bundled portraits require the held-out EXP-2 scene. See docs/input-avatar.md or use --animation.")
        return None
    animation = animation.resolve(strict=True)
    if animation == scene.resolve():
        raise ValueError("the animation must be separate from the fitting scene")
    validate_animation(animation, scene, require_exp2_306=demo)
    return animation


def main(argv=None):
    p = argparse.ArgumentParser(prog="emma edit", description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--avatar", type=Path, help="input folder (default: work/avatar, or work/avatar-306 with --demo)")
    source.add_argument("--checkpoint", type=Path, help="explicit .pth, requires --scene and --front-camera")
    p.add_argument("--animation", type=Path, help="held-out motion scene (default: avatar/animation if present)")
    images = p.add_mutually_exclusive_group()
    images.add_argument("--target", type=Path, help="stylized frontal PNG (default: work/target.png)")
    images.add_argument("--demo", choices=("clown", "mr-incredible"), help="use an included subject 306 portrait")
    texture = p.add_mutually_exclusive_group()
    texture.add_argument("--texture-hint", help="optional hint for missing texture, e.g. watercolor (default: follow the PNG)")
    texture.add_argument("--style", dest="texture_hint", help=argparse.SUPPRESS)
    p.add_argument("--run-id", help="name to create or resume (default: result, demo name, or avatar folder and texture hint)")
    p.add_argument("--output", type=Path, help="new avatar and MP4 directory (default: work/avatars/<run-id>)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--reuse-target", metavar="RUN", help="reuse verified target preprocessing and build new maps for --run-id")
    mode.add_argument("--reuse-from", metavar="RUN", help="fit a new --run-id with verified supervision and maps from RUN")
    mode.add_argument("--reexport", action="store_true", help="export an existing completed run without fitting")
    p.add_argument("--gpu", default=0, type=int)
    paths = p.add_argument_group("explicit paths")
    paths.add_argument("--scene", type=Path, help="self-contained tracked GA sequence")
    paths.add_argument("--front-camera", type=Path, help="calibration JSON for the target view")
    paths.add_argument("--assets", type=Path, default=EMMA_RESOURCE_ROOT, help="root containing models/parser/")
    args = p.parse_args(argv)
    for option, source_id in (("--reuse-target", args.reuse_target), ("--reuse-from", args.reuse_from)):
        if source_id is not None and (not args.run_id or args.run_id == source_id):
            p.error(f"{option} requires a different --run-id")
    if args.texture_hint is not None and not TEXTURE_HINT.fullmatch(args.texture_hint):
        p.error("--texture-hint takes one name of up to 48 characters, e.g. painted-clown. "
                "Use lowercase letters, digits, - or _ and start with a letter or digit.")
    if args.gpu < 0:
        p.error("provide a non-negative GPU index")
    if args.avatar is None and args.checkpoint is None:
        args.avatar = EMMS_DATA_ROOT / ("avatar-306" if args.demo else "avatar")
    if args.demo:
        args.target = EMMS_SOURCE_ROOT / "examples" / "306" / f"{args.demo}.png"
    elif args.target is None:
        args.target = EMMS_DATA_ROOT / "target.png"
    if args.avatar is not None:
        if args.scene is not None or args.front_camera is not None:
            p.error("use --checkpoint instead of --avatar when specifying separate paths")
        try:
            args.checkpoint = source_checkpoint(args.avatar)
        except ValueError as error:
            p.error(f"{error}. Use --checkpoint, --scene and --front-camera to select files explicitly.")
        args.scene = args.avatar / "scene"
        args.front_camera = args.avatar / "front_camera.json"
        if not args.front_camera.is_file():
            p.error(f"missing {args.front_camera}. Run python emma.py render-front --avatar {args.avatar} first.")
    elif args.scene is None or args.front_camera is None:
        p.error("--checkpoint requires --scene and --front-camera")
    if args.run_id is None:
        args.run_id = args.demo or "result"
        if args.texture_hint:
            name = (args.avatar or args.checkpoint.parent).absolute().name
            slug = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("._-") or "avatar"
            args.run_id = f"{slug[:127 - len(args.texture_hint)]}-{args.texture_hint}"
    if not _RUN_ID.fullmatch(args.run_id):
        p.error("invalid run ID; use letters, digits, underscores or hyphens")
    output = args.output or EMMS_DATA_ROOT / "avatars" / args.run_id
    if output.exists() or output.is_symlink():
        p.error(f"avatar directory already exists: {output}. Use a new --run-id for a new edit "
                "or another --output to re-export.")
    case = Case(args.texture_hint or IMAGE_ONLY_STYLE).key
    from emma.pipeline.edit import edit_avatar

    try:
        validate_view(args.scene, args.target, args.front_camera)
        animation = animation_scene(args.avatar, args.scene, args.target, args.animation)
        prepare(case, args.run_id, args.assets, args.checkpoint, args.target,
                scene=args.scene, front_camera=args.front_camera,
                reuse_from=args.reuse_from, reuse_target=args.reuse_target, reexport=args.reexport)
        if not args.reexport:
            plan = plan_edit(case_key=case, run_id=args.run_id)
            manifest = edit_avatar(plan, gpu=args.gpu)
            print("Optimized checkpoint:", json.loads(manifest.read_text())["artifacts"]["final_checkpoint"]["path"], flush=True)
        status = export.export_run(case, args.run_id, output, gpu=args.gpu, animation=animation)
        if status:
            return status
        video_args = ["--avatar", str(output), "--gpu", str(args.gpu)]
        status = render.render_video(video_args)
        if status:
            print("Retry MP4 export:", shlex.join(["python", "emma.py", "render-video", *video_args]), file=sys.stderr)
        return status
    except (OSError, TypeError, ValueError, RuntimeError) as error:
        print(f"emma edit: {error}", file=sys.stderr)
        return 2
