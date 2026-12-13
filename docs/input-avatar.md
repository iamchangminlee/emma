# Build the input avatar

Train subject 306 once to use both [demo portraits](../README.md#a-demo-image). You need access to the tracked NeRSemble sequences and a CUDA GPU. The two PNGs provide the style only. If you already have a trained 306 checkpoint and both tracked scenes (EMO-1 and EXP-2), set the paths in [step 1](#1-get-the-tracked-sequences), then go to [step 5](#5-prepare-the-avatar-for-emma).

Run the commands in one Bash session from the EMMA repository root after [installation](../README.md#1-install). Keep the licensed data, models and checkpoints local. See [third-party terms](../LICENSES/README.md).

## 1. Get the tracked sequences

Follow the [NeRSemble access instructions](https://github.com/tobias-kirschstein/nersemble-data#2-data-access--setup) and obtain subject 306 from the [GaussianAvatars preprocessed dataset](https://github.com/ShenhanQian/GaussianAvatars/blob/29b0021308d45c6dce0b522044a4893e189c7a23/doc/download.md). Raw videos alone lack the camera calibration and FLAME tracking required here.

```bash
export EMMA_RESOURCE_ROOT="${EMMA_RESOURCE_ROOT:-$PWD/runtime-install}"
export EMMA_DATA_ROOT="${EMMA_DATA_ROOT:-$PWD/work}"
EMMA_PY="$EMMA_RESOURCE_ROOT/runtime/envs/emms/bin/python"
TRACKED_SEQUENCES="$EMMA_DATA_ROOT/tracked-306"
```

Extract the ten sequence folders directly under `TRACKED_SEQUENCES`, or set it to the absolute path of their existing parent. If the archive has nested folders, use the directory containing `306_EMO-1_*` and its siblings.

| Sequences | How EMMA uses them |
| --- | --- |
| EMO-1, EMO-2, EMO-3, EMO-4, EXP-3, EXP-4, EXP-5, EXP-8, EXP-9 | Train the avatar and reserve camera 8 for validation. Use the original EMO-1 scene for fitting. |
| EXP-2 | Hold out all 16 views. Use all 116 timesteps for animation after fitting. |

Each folder needs `transforms.json` with 16 cameras per timestep and relative paths to the RGB images, foreground masks and FLAME parameters. Keep the original [EMO-1 scene files](install.md#avatar-inputs), including its split files and `canonical_flame_param.npz`.

## 2. Install the training tools

The EMMA installer provides the editing environment. Source training also needs the [GaussianAvatars trainer](https://github.com/ShenhanQian/GaussianAvatars) and [Graphonomy](https://github.com/Gaoyiminggithub/Graphonomy). Download these once.

```bash
GA_REPO="$EMMA_DATA_ROOT/GaussianAvatars"
GRAPHONOMY="$EMMA_DATA_ROOT/Graphonomy"
git clone https://github.com/ShenhanQian/GaussianAvatars.git "$GA_REPO"
git -C "$GA_REPO" checkout 29b0021308d45c6dce0b522044a4893e189c7a23
git -C "$GA_REPO" submodule update --init --recursive
git clone https://github.com/Gaoyiminggithub/Graphonomy.git "$GRAPHONOMY"
git -C "$GRAPHONOMY" checkout 09e5dd4f1bc5252e19243c7106289128a9b8f062
"$EMMA_PY" -m gdown 1O9YD4kHgs3w2DUcWxtHiEFyWjCBeS_Vc -O "$GRAPHONOMY/inference.pth"
```

If the download fails, save the [CIHP weights](https://drive.google.com/file/d/1O9YD4kHgs3w2DUcWxtHiEFyWjCBeS_Vc/view?usp=sharing) as `inference.pth` in the Graphonomy checkout. Follow the [GaussianAvatars installation instructions](https://github.com/ShenhanQian/GaussianAvatars/blob/29b0021308d45c6dce0b522044a4893e189c7a23/doc/installation.md) inside `$GA_REPO` to create its separate conda environment. Return to the EMMA root and reuse the two FLAME files from installation.

```bash
GA_PYTHON="$(conda run -n gaussian-avatars python -c 'import sys; print(sys.executable)')"
cp -n "${EMMA_MODELS:-$EMMA_DATA_ROOT/models-to-install}"/{flame2023.pkl,FLAME_masks.pkl} \
    "$GA_REPO/flame_model/assets/flame/"
```

## 3. Remove clothing

If you already have the matching masked sequences, set `MASKED_SEQUENCES` to their parent and skip to step 4.

```bash
MASKED_SEQUENCES="$EMMA_DATA_ROOT/masked-306"
"$EMMA_PY" tools/mask_clothing_graphonomy.py --tracked "$TRACKED_SEQUENCES" \
    --masked "$MASKED_SEQUENCES" --graphonomy "$GRAPHONOMY" \
    --weights "$GRAPHONOMY/inference.pth" --resume
```

[The masking script](../tools/mask_clothing_graphonomy.py) verifies the weights and writes masked RGB images, binary foreground masks and the corresponding FLAME motion separately. Inspect the hair and neck boundaries before training. To resume, repeat the command with the same inputs. Completed sequences are reused and the interrupted sequence restarts. We [reconstructed the masking settings](#mask-reconstruction), so boundaries can differ slightly from the paper.

## 4. Train GaussianAvatars

Build the combined scene once in a new directory. Keep the masked folders in place because the split files reference them.

```bash
HEAD_ONLY_UNION="$EMMA_DATA_ROOT/union-306"
"$EMMA_PY" tools/prepare_306_union.py --tracked "$TRACKED_SEQUENCES" \
    --masked "$MASKED_SEQUENCES" --output "$HEAD_ONLY_UNION"
python emma.py train-source --ga "$GA_REPO" --python "$GA_PYTHON" \
    --scene "$HEAD_ONLY_UNION" --output "$EMMA_DATA_ROOT/source-306" --plan
```

The reference split contains 15,045 training, 1,003 validation and 1,856 test images. The plan checks all 17,904 source images and their associated files without starting training. Once the check passes, start the 600,000-iteration run in a new output directory. It uses mesh binding, degree-3 spherical harmonics and a white background.

```bash
python emma.py train-source --ga "$GA_REPO" --python "$GA_PYTHON" \
    --scene "$HEAD_ONLY_UNION" --output "$EMMA_DATA_ROOT/source-306"
```

## 5. Prepare the avatar for EMMA

Use the final checkpoint, **EMO-1 for fitting** and **EXP-2 for animation**. Keep EXP-2 separate from the source scene so its expressions stay unseen during fitting. Before fitting either demo, EMMA checks all six FLAME motion fields against the original 116 EXP-2 frames. Keep the motion values unchanged. The combined scene from step 4 is for training only. If you skipped training, set the paths in step 1 and point `CHECKPOINT` below to your trusted 306 checkpoint.

```bash
CHECKPOINT="$EMMA_DATA_ROOT/source-306/chkpnt600000.pth"
AVATAR="$EMMA_DATA_ROOT/avatar-306"
mkdir -p "$AVATAR"
ln -sT "$(realpath -e "$CHECKPOINT")" "$AVATAR/chkpnt600000.pth"
ln -sT "$TRACKED_SEQUENCES"/306_EMO-1_*/ "$AVATAR/scene"
ln -sT "$TRACKED_SEQUENCES"/306_EXP-2_*/ "$AVATAR/animation"
cp -n examples/306/front_camera.json "$AVATAR/front_camera.json"
python emma.py render-front --avatar "$AVATAR"
```

This links only the final `.pth` because EMMA expects one checkpoint per avatar folder. Keep all three link targets in place. If you prepared the avatar with an earlier version, add only the `animation` link. You can [export the new motion](install.md#change-the-animation) without repeating the optimization. Check that `front.png` shows a centered face on white at 550 × 802 pixels. The supplied camera matches both portraits.

Choose Clown or Mr. Incredible in [step 3A](../README.md#a-demo-image), then [run the edit](../README.md#4-stylize-the-avatar).

## Other subjects

For another UNION10 identity, use fresh directories and pass the same three-digit ID (e.g. `--subject 074`) to both the masking and split scripts. The [split builder](../tools/prepare_306_union.py) uses [Supplementary Table 2](supplementary.pdf#page=3) and holds out **all** cameras in the test sequence. Camera 8 of each remaining sequence goes to validation.

| Test sequence | Subjects |
| --- | --- |
| EMO-1 | 140 |
| EMO-2 | 302 |
| EMO-3 | 460 |
| EMO-4 | 074, 165, 238, 253 |
| EXP-2 | 104, 304, 306 |
| EXP-5 | 175, 210 |
| EXP-9 | 218, 264 |

Choose `--test-sequence` explicitly for an unlisted subject or to override a paper split. Before training, check the split if you have an existing UNION directory. In particular, a model trained with EXP-2 held out may already have seen EMO-4.

Put the checkpoint in `work/avatar/`. Link a **training** sequence as `scene/` (e.g. EMO-1 for 074 or EMO-2 for 140) and the test sequence as `animation/`. Render the neutral portrait and prepare your stylized PNG in [step 3B](../README.md#b-your-own-image).

## Mask reconstruction

The original masking script was unavailable. The recorded 306 run covered 17,904 images in 1,119 groups. We restored scale 1.0, smoothing radius 1, minimum island area 3,500 pixels and lower margin 12 pixels. The script removes coat, dress, gloves, shoes, pants, scarf, skirt and upper-clothing labels while protecting face, hair, hat and sunglasses. It processes one view and its mirror at a time. We inferred the foreground threshold, smoothing operation and disconnected-region rules from saved masks. Edges and the resulting trained avatar may differ from the paper.

We compared the reconstructed foreground masks with saved training masks across all ten sequences and 16 views per timestep. The largest differences occurred along the lower clothing boundary.

| Subject | Sampled timesteps per sequence | Images | Mean IoU | Minimum IoU |
| --- | --- | ---: | ---: | ---: |
| 306 | Quarter and midpoint | 320 | 99.80% | 99.49% |
| 074 | Midpoint | 160 | 99.59% | 95.48% |
