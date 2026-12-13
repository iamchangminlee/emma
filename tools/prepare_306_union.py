"""Assemble the source-training splits for a NeRSemble UNION10 subject."""

import argparse
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


SEQUENCES = ("EMO-1", "EMO-2", "EMO-3", "EMO-4", "EXP-3", "EXP-4", "EXP-5", "EXP-8", "EXP-9", "EXP-2")
# Supplementary Table 2. No camera from a held-out sequence enters train or validation.
TEST_SEQUENCE = {
    "074": "EMO-4", "104": "EXP-2", "140": "EMO-1", "165": "EMO-4", "175": "EXP-5",
    "210": "EXP-5", "218": "EXP-9", "238": "EMO-4", "253": "EMO-4", "264": "EXP-9",
    "302": "EMO-2", "304": "EXP-2", "306": "EXP-2", "460": "EMO-3",
}
PATH_FIELDS = ("file_path", "fg_mask_path", "flame_param_path")


def sequences(tracked: Path, subject="306", *, held_out=None):
    if len(subject) != 3 or not subject.isascii() or not subject.isdigit():
        raise ValueError("provide a three-digit subject ID, e.g. 306 or 074")
    # Keep the fitting sequences first so frame zero and the canonical identity are from training.
    for sequence in sorted(SEQUENCES, key=lambda name: name == held_out):
        matches = sorted(tracked.glob(f"{subject}_{sequence}_*/transforms.json"))
        if len(matches) != 1:
            raise ValueError(f"expected one calibrated {subject} {sequence} sequence under {tracked}, found {len(matches)}")
        metadata = matches[0]
        document = json.loads(metadata.read_text())
        ordered = document["frames"]
        ordered.sort(key=lambda f: (f["timestep_index"], f["camera_index"]))
        timesteps = sorted({f["timestep_index"] for f in ordered})
        camera_times = {(f["timestep_index"], f["camera_index"]) for f in ordered}
        if not timesteps or len(camera_times) != len(ordered) or camera_times != {
            (t, c) for t in timesteps for c in range(16)
        }:
            raise ValueError(f"expected 16 distinct cameras at every timestep: {metadata}")
        for frame in ordered:
            for key in PATH_FIELDS:
                path = Path(frame[key])
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"expected a sequence-relative {key} in {metadata}: {path}")
        yield sequence, metadata, document, timesteps


def build(tracked: Path, masked: Path, output: Path, subject="306", test_sequence=None) -> None:
    held_out = TEST_SEQUENCE.get(subject) if test_sequence is None else test_sequence
    if held_out not in SEQUENCES:
        raise ValueError(f"choose --test-sequence for subject {subject} from {', '.join(SEQUENCES)}")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"choose a new UNION directory: {output}")
    frames = {"train": [], "val": [], "test": []}
    next_timestep = 0
    for index, (sequence, metadata, document, timesteps) in enumerate(sequences(tracked, subject, held_out=held_out)):
        if index == 0:
            canonical = metadata.parent / "canonical_flame_param.npz"
            intrinsics = {k: document[k] for k in ("cx", "cy", "fl_x", "fl_y", "h", "w", "camera_angle_x", "camera_angle_y")}
        image_root = masked / metadata.parent.name
        if not image_root.is_dir():
            raise FileNotFoundError(f"missing processed sequence: {image_root}")
        prefix = Path(os.path.relpath(image_root, output))
        new_ids = {old: next_timestep + i for i, old in enumerate(timesteps)}
        for frame in document["frames"]:
            split = "test" if sequence == held_out else ("val" if frame["camera_index"] == 8 else "train")
            row = {k: v for k, v in frame.items() if k not in ("timestep_id", "timestep_index_original")}
            row["timestep_index"] = new_ids[frame["timestep_index"]]
            for key in PATH_FIELDS:
                row[key] = (prefix / frame[key]).as_posix()
            frames[split].append(row)
        next_timestep += len(timesteps)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "union"
        stage.mkdir()
        shutil.copyfile(canonical, stage / canonical.name)
        for split, rows in frames.items():
            document = dict(intrinsics, timestep_indices=sorted({r["timestep_index"] for r in rows}),
                            camera_indices=sorted({r["camera_index"] for r in rows}), frames=rows)
            (stage / f"transforms_{split}.json").write_text(json.dumps(document) + "\n")
        stage.rename(output)
    print(f"{output} ({len(frames['train'])} train, {len(frames['val'])} validation, {len(frames['test'])} test)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", default="306", help="three-digit subject ID (default: 306)")
    parser.add_argument("--test-sequence", choices=SEQUENCES, help="override the paper split or select a sequence for a new subject")
    parser.add_argument("--tracked", required=True, type=Path, help="parent of the ten calibrated sequence directories")
    parser.add_argument("--masked", required=True, type=Path, help="parent of the matching head-only image, mask and FLAME directories")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    build(args.tracked.resolve(), args.masked.resolve(), args.output.absolute(), args.subject, args.test_sequence)
