# Reproduce the paper experiments

Run these commands from the root of the checkout after [installing EMMA](install.md). Three exceptional benchmark cases used local [landmark alignment records](../configs/preprocessing/README.md). The example uses licensed NeRSemble data and the tracked GA sequences.

For a single stylization and MP4, start with [the input avatar](../README.md#2-build-the-input-avatar). The paper protocol also saves preprocessing review panels and evaluates held-out motion and views.

## Train and evaluate from scratch

1. [Build the subject 306 avatar](input-avatar.md) through step 5. Keep the same Bash session for the paths to EMMA, GaussianAvatars and the tracked sequences. See the [mask reconstruction notes](input-avatar.md#mask-reconstruction) for differences from the original training run.

2. Use the original EMO-1 calibration for style fitting and EXP-2 for held-out animation.

   ```bash
   SOURCE_SCENE="$EMMA_DATA_ROOT/avatar-306/scene"
   MOTION_SCENE="$EMMA_DATA_ROOT/avatar-306/animation"
   ```

3. Generate the cameras. The camera tool rebuilds the 14 held-out views, 31-view combined set and neutral motion locally. The supplied synthetic frontal camera is specific to subject 306.

   ```bash
   "$EMMA_PY" tools/export_cameras.py --subject-id 306 \
       --source-transforms "$SOURCE_SCENE/transforms.json" \
       --front-camera-json examples/306/front_camera.json \
       --output-dir "$EMMA_DATA_ROOT/cameras-306"
   ```

4. Select the original GPT Image 2 target and matching case below. Both images are 550 × 802 RGB PNGs with the same frontal camera. No API key is needed. Generating a new image with the [prompt template](../examples/306/prompt.txt) can change the result.

   | Portrait | Target | Case |
   | --- | --- | --- |
   | Clown | [clown.png](../examples/306/clown.png) | `306/clown/1` |
   | Mr. Incredible | [mr-incredible.png](../examples/306/mr-incredible.png) | `306/incredible/2` |

   Choose a matching pair of `CASE` and `TARGET_PNG` assignments below.

   Set `ASSETS` to a local asset directory. Fetch the face parser, CLIP and StyleID at the paper revisions. Place the licensed FLAME 2023 files and matching VHAP support files under `models/vhap/flame/`.

   ```bash
   "$EMMA_PY" tools/fetch_case_models.py --assets "$ASSETS"
   ```

   ```text
   models/parser/jonathandinu_face_parsing/
   models/vhap/flame/
   models/metrics/openai_clip_vit_l_14/
   models/metrics/kwanY_styleid/
   ```

   ```bash
   CASE=306/clown/1
   TARGET_PNG=examples/306/clown.png
   # For Mr. Incredible use these two assignments instead
   # CASE=306/incredible/2
   # TARGET_PNG=examples/306/mr-incredible.png
   RUN="demo-306-$(basename "$TARGET_PNG" .png)"
   python emma.py prepare --case "$CASE" --run-id "$RUN" \
       --assets "$ASSETS" --scene "$SOURCE_SCENE" --animation "$MOTION_SCENE" \
       --cameras "$EMMA_DATA_ROOT/cameras-306" --front-camera examples/306/front_camera.json \
       --checkpoint "$EMMA_DATA_ROOT/source-306/chkpnt600000.pth" --target "$TARGET_PNG"
   python emma.py preflight --case "$CASE" --run-id "$RUN" --gpu 0
   python emma.py run --case "$CASE" --run-id "$RUN" --gpu 0 --save-video
   ```

5. Read the saved avatar path from the final console output or from `artifacts.final_checkpoint.path` in `$EMMA_DATA_ROOT/results/$RUN/emms_gpt_full_v11/$CASE/optimization/optimization_manifest.json`. To load the result in the GaussianAvatars viewer, export the bound Gaussians and edited FLAME parameters together:

   ```bash
   python emma.py export --case "$CASE" --run-id "$RUN" \
       --output "$EMMA_DATA_ROOT/viewer-$RUN" --gpu 0
   (cd "$GA_REPO" && "$GA_PYTHON" local_viewer.py --point_path "$EMMA_DATA_ROOT/viewer-$RUN/point_cloud.ply")
   ```

   The evaluation directory next to `optimization/` contains edited and source renders and metrics. Reuse the same run ID for the same inputs. Choose a new run ID for a different target or source checkpoint.

   Fresh VHAP fits can produce different tracking parameters even with the same checkpoint, camera and PNG. For exact comparisons of rendering or video export, reuse the same saved avatar. Keep the preprocessing outputs with the run if you need to resume it.

The code was staged from the Full-v11 reference tag `emms-v228-final-cleanup` (commit `e9c260eec3d463157f75753aefe9308dbf1bcf9a`). The public entry points register user inputs and preserve the paper recipe fingerprint. Each paper ablation can be run with `python emma.py ablation --help`.

The [evaluation protocol](../configs/protocols/emms_paper_evaluation_v1.json) fixes 14 identities, eight styles and two variants. After the 224 evaluations have completed under one batch ID, aggregate image metrics and coverage by their sample counts and GCD by case:

```bash
python emma.py paper224 --batch-id "$BATCH_ID" --summarize
```

## Read the method

The [implementation guide](../src/emma/algorithms/README.md) links each paper component to its code and [traces one optimization step](../src/emma/algorithms/README.md#trace-one-iteration). After `prepare`, inspect the recipe, workflow stages, implementation functions and losses without running the case.

```bash
python emma.py run --case "$CASE" --run-id "$RUN" --plan
```

Preprocessing, editability maps and optimization use [seed 0](../src/emma/optimization/paper_recipe.py#L171) for Python, NumPy and PyTorch. FLUX.2 uses the [texture completion seed](../src/emma/preprocessing/recipe.py#L110) selected for each paper case. New VHAP fits and GPU operations can still produce small differences between runs.
