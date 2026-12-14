"""Run EMMA fitting with the pinned GaussianAvatar-Editor runtime."""

import argparse
from pathlib import Path

from emma.external.gaussian_avatar import gaussian_avatar_module
from emma.runtime.integrity import verified_document


def main(argv=None):
    launcher = argparse.ArgumentParser(description=__doc__)
    launcher.add_argument("recipe", type=Path)
    recipe = launcher.parse_args(argv).recipe
    document = verified_document(recipe, "manifest_payload_sha256")
    settings = document["settings"]
    if document["schema_version"] != 1:
        raise ValueError(f"invalid neutral-state optimization settings: {recipe}")
    if Path(settings["model_path"]) != recipe.parent:
        raise ValueError(f"optimizer output directory does not match stage: {recipe}")

    checkpoint = Path(settings["checkpoint"])
    if not checkpoint.is_file() or checkpoint.resolve() != checkpoint:
        raise ValueError(f"missing or redirected fitting checkpoint: {checkpoint}")

    framework = gaussian_avatar_module("optimize_character")
    from arguments import ModelParams, OptimizationParams
    from emma.algorithms.morphing.optimizer.loop import main_opt

    defaults = argparse.ArgumentParser(description="Neutral-state Gaussian optimization")
    model = ModelParams(defaults)
    optimization = OptimizationParams(defaults)
    arguments = defaults.parse_args([])
    vars(arguments).update(settings)
    main_opt(
        framework,
        arguments,
        model.extract(arguments),
        optimization.extract(arguments),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
