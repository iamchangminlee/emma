# Editability Map-Guided Morphing for 4D Gaussian Head Avatar Stylization

**AAAI 2027**

[Changmin Lee](https://iamchangminlee.github.io/), Hyeonho Na, Kwan Yun, Junyong Noh

KAIST, Visual Media Lab

[![arXiv](https://img.shields.io/badge/arXiv-2612.14733-b31b1b.svg)](https://arxiv.org/abs/2612.14733)
[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://iamchangminlee.github.io/emma/)
[![Supplementary Material](https://img.shields.io/badge/Supplementary-PDF-287a3d)](docs/supplementary.pdf)

Our method, **EMMA** for short, transfers the shape and appearance of a stylized frontal image to a rigged Gaussian head avatar while preserving facial animation.

[![Paper teaser showing how a Gaussian head avatar becomes several stylized characters animated in unseen poses and expressions.](docs/media/teaser.png)](docs/media/teaser.png)

## 1. Install

Linux x86-64 · Python 3.10 · conda · CUDA Toolkit 11.8 · NVIDIA GPU

We tested on a 24 GB RTX A5000. Allow 107 GiB for software and models, plus space for caches and outputs. [Full requirements](docs/install.md#host-requirements)

```bash
git clone https://github.com/iamchangminlee/emma.git
cd emma
bash install.sh --links
```

Save the three `.pkl` files in the model folder created by `--links`. The installer downloads FLUX.2 and the remaining dependencies.

| Model | What to prepare |
| --- | --- |
| [FLAME 2023](https://flame.is.tue.mpg.de/download.php) | Download the model with jaw rotation and the vertex masks. Extract `flame2023.pkl` and `FLAME_masks.pkl`. |
| [STAR 300W](https://drive.google.com/file/d/1NFcZ9jzql_jnn3ulaSzUlyhS05HWB9n_/view?usp=sharing) | Download `300W_STARLoss_NME_2_87.pkl`. |
| [FLUX.2 Klein Base 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) | Request access on Hugging Face and set `HF_TOKEN` if required. No manual download is needed. |

```bash
bash install.sh
```

Run the remaining commands from the repository root. `python emma.py` selects the installed environment automatically.

[Manual and offline installation](docs/install.md)

## 2. Build the input avatar

- **Subject 306.** [Build the avatar in `work/avatar-306/`](docs/input-avatar.md) to use the included portraits. We are awaiting permission to distribute the pretrained checkpoint.
- **Your own avatar.** Put one GaussianAvatars `.pth` checkpoint in `work/avatar/` and its [tracked scene](docs/install.md#avatar-inputs) in `work/avatar/scene/`. [Train a checkpoint for another subject](docs/input-avatar.md#other-subjects).

## 3. Choose a frontal image

### A. Demo image

For subject 306, choose [Clown](examples/306/clown.png) or [Mr. Incredible](examples/306/mr-incredible.png). Both portraits are included. Continue to [step 4](#4-stylize-the-avatar).

### B. Your own image

Save your stylized portrait as `work/target.png` and keep its matching `front_camera.json` in the avatar folder. To create a portrait from scratch, render a neutral frontal view with its camera. The [scene requirements](docs/install.md#avatar-inputs) include 16 calibrated views at timestep 0.

```bash
python emma.py render-front
```

Stylize `work/avatar/front.png` in an image editor or with GPT Image 2. Preserve the original pose, framing, dimensions and white background.

<details>
<summary>Optional · Generate the stylized PNG with GPT Image 2</summary>

This paid step sends `front.png` and the [prompt](examples/306/prompt.txt) to OpenAI. Only upload images you have permission to share. Enter your API key when prompted or set `OPENAI_API_KEY`.

```bash
python emma.py stylize-front --style "painted clown"
```

Review the generated `work/target.png` before step 4.

</details>

## 4. Stylize the avatar

Run `edit` with the image you chose above. On our 24 GB RTX A5000, we used `export EMMA_FLUX_OFFLOAD=sequential` to reduce GPU memory use.

```bash
python emma.py edit --demo clown  # or --demo mr-incredible
```

For your own image, run `python emma.py edit`.

Find `point_cloud.ply`, `flame_param.npz`, `front_camera.json`, `preview.png`, and `animation.mp4` in `work/avatars/clown/`, `work/avatars/mr-incredible/` or `work/avatars/result/`. The MP4 shows three views. Subject 306 uses all 116 frames of the held-out EXP-2 motion. [Custom paths, repeated edits and MP4 options](docs/install.md#outputs-and-repeated-runs)

## Implementation

The [implementation guide](src/emma/algorithms/README.md) follows the portrait into target supervision, traces one Gaussian from its editability maps to its gradient, and shows [where to add a loss](src/emma/algorithms/README.md#add-a-loss).

## Citation

[Download BibTeX](citation.bib)

```bibtex
@inproceedings{lee2027emma,
  title     = {{Editability Map-Guided Morphing for 4D Gaussian Head Avatar Stylization}},
  author    = {Lee, Changmin and Na, Hyeonho and Yun, Kwan and Noh, Junyong},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License and acknowledgments

The authors’ contributions are licensed under [CC BY-NC-SA 4.0](LICENSE). The grant excludes the demo checkpoint, portraits and NeRSemble-derived media. [Third-party licenses and notices](LICENSES/README.md)

**Figure and video credits.** The teaser and video show results from our paper. We used GPT Image 2 to create both demo portraits from a frontal render of subject 306. Source data from Tobias Kirschstein, Shenhan Qian, Simon Giebenhain, Tim Walter and Matthias Nießner, [NeRSemble: Multi-View Radiance Field Reconstruction of Human Heads](https://doi.org/10.1145/3592455), ACM Transactions on Graphics 42(4), 2023. [NeRSemble access and citation](https://github.com/tobias-kirschstein/nersemble-data)
