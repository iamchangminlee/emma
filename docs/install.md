# Install EMMA on Linux

Follow the [quick start](../README.md#1-install) and run `bash install.sh` once the three files below are ready. The installer fetches the models, sets up the runtime, downloads the face parser and checks the GPU. Rerun the same command to continue an interrupted install. After installation, `python emma.py` selects the installed environment automatically.

The installer creates four Python 3.10 environments under the prefix you choose. It shares a verified package cache across environments, installs the bundled native components and compiles simple-knn locally for both PyTorch versions that use it. Review the [third-party terms](../LICENSES/README.md) before obtaining the required software and models, including permission to apply the local STAR and FLAME changes.

The tested installation occupied about 73 GiB including the face parser. The input model directory occupied another 34 GiB. Allow additional space for the package cache, input scenes and run outputs.

## Host requirements

Use Linux x86-64 with glibc 2.31 or later, an NVIDIA GPU and driver compatible with the CUDA 12.8 PyTorch build, and a CUDA 11.8 toolkit at `/usr/local/cuda-11.8`. The reference hardware is an RTX A5000 (24 GB, compute capability 8.6). Other GPU architectures need compatible builds of the rasterizer and the other native extensions. Install Python 3.10, conda, a CUDA 11.8-compatible C++ compiler and system OpenGL/EGL libraries. The job runner also uses Linux network namespaces. Check the host with

```bash
nvidia-smi
/usr/local/cuda-11.8/bin/nvcc --version
unshare --net --map-root-user -- true
```

If VHAP reports a socket path error, set `TMPDIR` to a short, writable directory before restarting the same command. The PyTorch worker needs a temporary directory path of at most 73 bytes on Linux.

## Model inputs

1. From the checkout root, create the local model folder and display the download links. This command works without conda and makes no network requests. Set `EMMA_MODELS` first if you want to use another location.

   ```bash
   export EMMA_MODELS="${EMMA_MODELS:-$PWD/work/models-to-install}"
   bash install.sh --links
   ```

   Sign in to FLAME, follow the access instructions and extract the two listed files. Choose the 2023 model with jaw rotation. The Open variant has a different checksum. For STAR, save the checkpoint from the authors' Google Drive or use the 300W row in their [download table](https://github.com/ZhenglinZhou/STAR#usage).

   | Model | What to prepare |
   | --- | --- |
   | [FLAME 2023 with jaw rotation and vertex masks](https://flame.is.tue.mpg.de/download.php) | Save `flame2023.pkl` and `FLAME_masks.pkl` in `$EMMA_MODELS`. |
   | [STAR 300W checkpoint](https://drive.google.com/file/d/1NFcZ9jzql_jnn3ulaSzUlyhS05HWB9n_/view?usp=sharing) | Save `300W_STARLoss_NME_2_87.pkl` in `$EMMA_MODELS`. |
   | [FLUX.2 Klein Base 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) | Obtain access and set `HF_TOKEN` if required. The installer downloads the weights. |

   Existing files in the older `flame/` and `preprocessing/star/weights/` subdirectories take precedence. There is no need to move them.

   The helper checks these files before starting large downloads. To supply the source code yourself as well, save the [STAR and FLAME source files](#star-and-flame-source-files) before step 2.

2. From the checkout root, fetch the remaining model files. Existing valid files are reused.

   ```bash
   python tools/fetch_runtime_models.py --models "$EMMA_MODELS"
   ```

   The helper obtains the pinned DSINE, VHAP, GaussianAvatar-Editor, FLAME and simple-knn sources. It also acquires the FLUX and Depth Anything checkpoints, DSINE encoder, dlib landmarks, U2Net and GA/VHAP templates. It verifies each modified source before applying the local edits and verifies all final inputs. See the [input list and SHA-256 digests](../environment/linux/resources.json). Use `--check` to validate an offline directory. For an upgrade, rerun the fetch command with your existing model directory to obtain any newly required sources.

## Install and verify

3. Create the installation and run its GPU check. Choose an empty prefix the first time. Reuse the prefix and download cache to resume an interrupted installation.

   ```bash
   export EMMA_RESOURCE_ROOT="$PWD/runtime-install"
   export EMMA_DATA_ROOT="$PWD/work"
   python tools/install_runtime.py --prefix "$EMMA_RESOURCE_ROOT" --models "$EMMA_MODELS"
   EMMA_PY="$EMMA_RESOURCE_ROOT/runtime/envs/emms/bin/python"
   "$EMMA_PY" tools/fetch_face_parser.py --assets "$EMMA_RESOURCE_ROOT"
   python emma.py doctor --gpu 0
   ```

   The installer and `doctor` verify the face parser revision and the SHA-256 of both configuration files and the model weights. EMMA excludes download caches and locks when it saves new inputs.

   Pass `--conda /path/to/conda` if conda is outside your shell path. `--cache DIRECTORY` places verified package downloads on another disk. `--offline` uses a populated cache. `--plan` shows the requirements before installation. When GPU memory is limited, set `export EMMA_FLUX_OFFLOAD=sequential` before editing. This setting was used for the 24 GB GPU demo.

4. [Build the input avatar](../README.md#2-build-the-input-avatar).

## Avatar inputs

The quick start uses `runtime-install/` for the installation and `work/` for the workspace. If you set `EMMA_RESOURCE_ROOT` or `EMMA_DATA_ROOT` to custom locations, keep them set for both installation and editing. Select a different GPU with `EMMA_GPU=1 bash install.sh` and `python emma.py edit --gpu 1 ...`.

Use one trusted GaussianAvatars checkpoint and its matching tracked scene. The loader reads `transforms_train.json`, `transforms_val.json`, `transforms_test.json`, `canonical_flame_param.npz`, consecutive `flame_param/00000.npz` files and the images referenced by the splits. The source checkpoint and camera must use the same coordinate system. Editing requires camera indices 0–15 at timestep 0 across the three splits, plus the calibrated portrait camera. The portrait is an extra view even if it was chosen from the rig. EMMA checks the following before starting VHAP.

- In each split, use relative `file_path` and `flame_param_path` values inside the tracked scene. The `scene/` directory itself can be a symlink. Use the original tracked sequence for fitting and keep the combined training scene for avatar training.
- At timestep 0, each camera needs a unique integer `camera_index` and a distinct image path. Filenames such as `00000_01.png` and `cam01_00000.png` both work. EMMA reads camera IDs from the split metadata.

### Render the source portrait

```bash
python emma.py render-front
```

EMMA uses the frame-zero camera and renders the trained Gaussians on white with zero translation, global and neck rotation, jaw and eye pose, expression and dynamic offsets. This matches the neutral optimization portrait. Keep the identity shape and static offsets unchanged when creating your own reference. A pre-existing `front_camera.json` in the output folder takes precedence. For the paper's subject 306 framing, copy the [synthetic camera](../examples/306/front_camera.json) there before rendering.

Without a camera file, EMMA chooses the calibrated camera whose local +Z axis aligns most closely with world +Z in the GaussianAvatars coordinate system. It looks in `scene/transforms.json` and falls back to the split transforms if that file is absent. Check `front.png` for an unobstructed frontal view. For another rig orientation or a different view, choose the correct camera index explicitly. Save a second pair in a new folder to keep the first pair intact.

```bash
python emma.py render-front --avatar work/avatar --camera-index 8 --output-dir work/view-8
```

Use the [image selection guide](../README.md#3-choose-a-frontal-image) for a first edit. For the alternate camera above, run the optional API command on the folder containing the new image and camera. The command uses the installed EMMA environment. It sends one paid request with the style inserted into the [prompt template](../examples/306/prompt.txt). Only upload images you have permission to share with OpenAI.

```bash
python emma.py stylize-front --avatar work/view-8 --style "painted clown" --output work/portrait-01.png
```

[GPT Image 2](https://developers.openai.com/api/docs/guides/image-generation#earlier-gpt-image-models) requires output dimensions in multiples of 16. EMMA requests the nearest aspect ratio with a 1,536-pixel long edge and resizes the result to the exact camera dimensions. Check the pose and framing before editing. Choose a fresh `--output` for a new generation. Existing files are preserved.

You can also supply a PNG edited locally. Use the matching calibration when supplying files separately. This form also selects a specific checkpoint from several.

```bash
python emma.py edit --checkpoint work/avatar/chkpnt600000.pth --scene work/avatar/scene \
    --front-camera work/view-8/front_camera.json --target work/portrait-01.png --run-id portrait-01
```

If you already have a stylized PNG and its matching camera, skip rendering. For a PNG made from a calibrated frame, the [camera-only tool](../tools/front_camera.py) can export its calibration without rendering the avatar.

## Outputs and repeated runs

By default, `python emma.py edit` reads `work/avatar/` and `work/target.png`. Pass `--avatar` and `--target` to use other paths. With `--demo`, EMMA reads the included portrait and defaults to `work/avatar-306/`. All `work/` paths follow `EMMA_DATA_ROOT` if set.

FLUX.2 uses the portrait to complete missing texture. To guide this optional step, use `edit --texture-hint` with a short name made of lowercase letters, digits, hyphens or underscores, starting with a letter or digit. The aligned front image is restored after completion. The separate `stylize-front --style` option accepts a free-form prompt to generate the PNG.

| Edit options | Default output for `work/avatar/` |
| --- | --- |
| No texture hint | `work/avatars/result/` |
| `--texture-hint watercolor` | `work/avatars/avatar-watercolor/` |
| `--run-id portrait-01` | `work/avatars/portrait-01/` |

Repeat an interrupted edit with the same code, settings and inputs to reuse verified stages. Choose a new `--run-id` for changes to preprocessing, map construction, fitting or inputs, or for incomplete stage outputs. To export a previously finished edit, keep its inputs and run ID and pass `--reexport --output NEW_DIRECTORY`. This also works for finished runs from earlier releases. Existing avatar directories are preserved.

Choose how much of a completed edit to keep. These commands assume the original demo was run as `clown`.

| What changed | Command | What runs again |
| --- | --- | --- |
| Map formula | `python emma.py edit --demo clown --run-id clown-maps --reuse-target clown` | Maps, fitting and export |
| Fitting loss | `python emma.py edit --demo clown --run-id clown-loss --reuse-from clown` | Fitting and export |
| Portrait or preprocessing | `python emma.py edit --demo clown --run-id clown-new` | All stages, using the selected portrait |

Both reuse options verify the original input bundle and target files, including camera, parser, texture hint, settings and preprocessing code. `--reuse-from` also verifies the map generator and its outputs. To test a loss on your new maps, use `--reuse-from clown-maps`. Keep both earlier runs available. To resume, repeat the command with the same run ID.

### Change the animation

For subject 306, link the held-out EXP-2 scene as `$AVATAR/animation` in the [avatar guide](input-avatar.md#5-prepare-the-avatar-for-emma). EMMA validates the sequence before fitting and applies it only at export. For other subjects, you can use the same layout or pass `--animation` with the tracked scene directory. Without a separate animation, other avatars use the source motion.

Each animation frame in `flame_param/00000.npz`, `00001.npz`, … must have finite values in `translation`, `rotation`, `neck_pose`, `jaw_pose` (3 each), `eyes_pose` (6) and `expr` (the source avatar’s expression size). Both `(D,)` and `(1, D)` are supported.

To export an existing README edit with EXP-2, keep the original run ID and use a new output folder. The example uses the default image-only style and the original checkout.

```bash
RUN=clown  # or mr-incredible
AVATAR="${EMMA_DATA_ROOT:-work}/avatar-306"
OUT="${EMMA_DATA_ROOT:-work}/avatars/$RUN-exp2"
python emma.py edit --demo "$RUN" --avatar "$AVATAR" --run-id "$RUN" --reexport --output "$OUT"
```

### Render another MP4

Each edit saves `animation.mp4` at 25 fps. The three panels show the head at −30°, straight on and at +30°. You can play the H.264 file in a video player or copy it from a server.

To change the frame rate or retry a failed video export, render from the saved avatar on the GPU. This skips stylization. The first command creates `animation.mp4` if it is missing. Use the second for a new file at a different frame rate.

```bash
python emma.py render-video --avatar work/avatars/result
python emma.py render-video --avatar work/avatars/result --output work/animation-30fps.mp4 --fps 30
```

Existing videos are preserved. For an older export without a saved camera, add `--front-camera` with the original camera JSON.

For free camera movement you can also load the PLY and NPZ together in GaussianAvatars.

```bash
PLY="$PWD/work/avatars/result/point_cloud.ply"
(cd "$GA_REPO" && "$GA_PYTHON" local_viewer.py --point_path "$PLY")
```

## STAR and FLAME source files

The helpers download these sources from the pinned upstream revisions by default. To download them in a browser instead, save the unmodified files at the paths below. Keep the two implementations in separate directories. Leave the STAR archive compressed.

| Download | Save under `$EMMA_MODELS` |
| --- | --- |
| [STAR source archive](https://codeload.github.com/ShenhanQian/STAR/tar.gz/be3c8605efb03849c23093f12b9bb87908a7a4d6) | `originals/star-source.tar.gz` |
| GaussianAvatars [flame.py](https://raw.githubusercontent.com/ShenhanQian/GaussianAvatars/29b0021308d45c6dce0b522044a4893e189c7a23/flame_model/flame.py) and [lbs.py](https://raw.githubusercontent.com/ShenhanQian/GaussianAvatars/29b0021308d45c6dce0b522044a4893e189c7a23/flame_model/lbs.py) | `originals/ga/flame_model/` |
| VHAP [flame.py](https://raw.githubusercontent.com/ShenhanQian/VHAP/6e1e770e221d3c3d24498719308d21bd9e6e4c27/vhap/model/flame.py) and [lbs.py](https://raw.githubusercontent.com/ShenhanQian/VHAP/6e1e770e221d3c3d24498719308d21bd9e6e4c27/vhap/model/lbs.py) | `originals/vhap/vhap/model/` |

Step 2 prepares the FLAME implementations. Step 3 checks and extracts STAR. Both helpers verify the files and apply [local changes](../environment/linux/source-edits.json) to working copies, leaving your originals intact. Make sure the [provider terms](../LICENSES/README.md#components-obtained-by-the-installer) cover these changes.

## Software in the native archive

Read and modify the [EMMA preprocessing workers](../src/emma/preprocessing/tools) directly in the checkout. The Linux archive contains [GaussianAvatar-Editor helpers](../environment/linux/editor-helpers.json), third-party packages, native extensions and notices. Keep the checkout, installer and archive from the same release. [Component inventory and terms](../LICENSES/README.md)

For an offline installation, prepare both the model directory and the package cache on a connected machine.

The platform package lists and archive parts live in [environment/linux](../environment/linux). The installer joins the parts and verifies the archive checksum. To inspect the archive, run `cat environment/linux/software/*.part | tar -tzf -`.

Maintainers can regenerate `emma-linux-x86_64.tar.gz` from the pinned third-party dependencies in a reference installation using [build_runtime_software.py](../tools/build_runtime_software.py). Write the release parts to an empty `environment/linux/software/` directory with `split -b 8388606 -d --additional-suffix=.part emma-linux-x86_64.tar.gz environment/linux/software/part-`. The installer also accepts the complete archive via `--software`.
