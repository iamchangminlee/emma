"""Aggregate the paper metrics from local evaluation outputs."""

from math import isfinite
from pathlib import Path
from statistics import mean

from emma.case import canonical_style_slug
from emma.paths import EMMS_DATA_ROOT
from emma.pipeline.candidate_case import RECIPE_ID
from emma.pipeline.paper224 import PROTOCOL, _SAFE_ID, _json


def _weighted_mean(values):
    if not values or any(count <= 0 or not isfinite(value) for value, count in values):
        raise ValueError("expected finite metrics with positive sample counts")
    return sum(value * count for value, count in values) / sum(count for _, count in values)


def summarize_manifest(manifest: Path) -> dict:
    document = _json(manifest)
    benchmark = _json(PROTOCOL)["benchmark"]
    expected = {
        f"{identity}/{style}/{variant}"
        for identity in benchmark["identity_ids"]
        for style in benchmark["styles"]
        for variant in benchmark["variants"]
    }
    cases = document["cases"]
    if len(cases) != len(expected) or {item["case"] for item in cases} != expected:
        raise ValueError("manifest must contain the 224 distinct paper cases")
    paper_metrics = {f"{scope}_{metric}": []
                     for scope in ("neutral", "animation") for metric in ("clip_s", "clip_c", "styleid")}
    gcd_values = []
    coverage_values = []
    for item in cases:
        identity, style, variant = item["case"].split("/")
        if not _SAFE_ID.fullmatch(item["run_id"]):
            raise ValueError("invalid run ID")
        evaluation = (EMMS_DATA_ROOT / "results" / item["run_id"] / RECIPE_ID
                      / identity / canonical_style_slug(style) / variant / "evaluation")
        for scope in ("neutral", "animation"):
            metric_document = _json(
                evaluation / "metrics" / "image" / scope / "metrics.json"
            )
            for metric in ("clip_s", "clip_c", "styleid"):
                record = metric_document["summary"][metric]
                value = float(record["mean"])
                count = int(record["count"])
                paper_metrics[f"{scope}_{metric}"].append((value, count))
        gcd = float(_json(evaluation / "metrics" / "gcd" / "gcd.json")["row"]["gcd"])
        coverage_record = _json(
            evaluation / "metrics" / "coverage" / "animation" / "full" / "coverage.json"
        )["summary"]["coverage"]
        coverage = float(coverage_record["mean"])
        coverage_values.append((coverage, int(coverage_record["count"])))
        gcd_values.append(gcd)
    if not all(isfinite(value) for value in gcd_values):
        raise ValueError("expected finite GCD measurements")
    metrics = {key: _weighted_mean(values) for key, values in paper_metrics.items()}
    metrics.update(gcd_raw=mean(gcd_values), gcd_x100=100 * mean(gcd_values),
                   coverage=_weighted_mean(coverage_values))
    return {"case_count": len(cases), "paper_metrics": metrics}
