"""Run EMMA fitting with the pinned GaussianAvatar-Editor runtime."""

import argparse
from pathlib import Path

from emma.external.gaussian_avatar import gaussian_avatar_module
from emma.runtime.integrity import verified_document
from emma.runtime.release import verify_release


def main(argv=None):
    launcher = argparse.ArgumentParser(description=__doc__)
    launcher.add_argument("recipe", type=Path)
    recipe = launcher.parse_args(argv).recipe
    document = verified_document(recipe, "manifest_payload_sha256")
    settings = document["optimizer"]["settings"]
    if document["schema_version"] != 64 or settings["skip_animation"] is not True:
        raise ValueError(f"invalid neutral-state optimization settings: {recipe}")
    if Path(settings["model_path"]) != recipe.parent:
        raise ValueError(f"optimizer output directory does not match stage: {recipe}")

    verify_release()
    framework = gaussian_avatar_module("optimize_character")
    from emma.algorithms.morphing.optimizer.loop import main_opt

    defaults = argparse.ArgumentParser(description="Neutral-state Gaussian optimization")
    model = framework.ModelParams(defaults)
    optimization = framework.OptimizationParams(defaults)
    pipeline = framework.PipelineParams(defaults)
    framework.add_optimizer_args(defaults)
    arguments = defaults.parse_args([
        "--checkpoint", settings["checkpoint"],
        "--soap_animation_dir", settings["soap_animation_dir"],
    ])
    vars(arguments).update(settings)
    main_opt(
        framework,
        arguments,
        model.extract(arguments),
        optimization.extract(arguments),
        pipeline.extract(arguments),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
