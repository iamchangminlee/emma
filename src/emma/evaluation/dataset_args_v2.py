"""Detached-arguments-free evaluation dataset/optimization argument builder."""

from __future__ import annotations

import argparse

from emma.evaluation.argument_schemas import ModelParams, OptimizationParams


def build_dummy_args_for_extract(source_path: str, model_path: str):
    parser = argparse.ArgumentParser(add_help=False)
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    args = parser.parse_args([])

    args.source_path = source_path
    args.model_path = model_path
    args.images = "images"
    args.eval = False
    args.resolution = -1
    args.data_device = "cuda"
    args.white_background = True

    dataset = lp.extract(args)
    opt = op.extract(args)
    return dataset, opt


__all__ = ["build_dummy_args_for_extract"]
