# EMMA implementation

[The edit workflow](../pipeline/edit.py) runs the stages below. It verifies the saved stage outputs before resuming and checks the fitting code and settings before reusing an optimized avatar.

| Paper stage | Implementation |
| --- | --- |
| Target Supervision Construction | [Fit target geometry and construct the target texture](../preprocessing/workflow.py) from a stylized frontal image, then [complete the side views with FLUX.2](../preprocessing/texture_completion.py). |
| Per-Gaussian Editability Maps | [Build source priors](editability/source/materials.py) and find hair on the [source avatar](editability/source/hair.py) and [target frontal view](editability/target/hair.py). [Compute the initial weights](editability/routes/build.py) and [refine them with those cues](editability/routes/refine.py). |
| Editability Map-Guided Morphing | [Follow the optimization stages](../pipeline/morphing.py), [GPU stage inputs](../optimization/stages.py) and [per-pass settings](morphing/optimizer/schedule.py). |

## Follow a Gaussian's geometry weight

1. Compare the neutral source and target FLAME meshes. Assign each Gaussian the displacement score of its bound face. [Initial editability](editability/routes/build.py#L156)
2. Adjust geometry editability using the source and target hair evidence. Keep the initial geometry score separately for subdivision. [`refine_maps`](editability/routes/refine.py#L14)
3. Convert geometry, appearance and preservation into optimizer controls. Keep those controls in source Gaussian order and append editable defaults for new children. [`build_route_controls`](editability/routes/controls.py#L92) · [`materialize_routes`](editability/routes/materialize.py#L105)
4. Apply the geometry gate to gradients after backpropagation and before the optimizer step. Appearance and preservation are read alongside it. [`apply_per_gaussian_route_gradients`](morphing/objectives/route_gradients.py#L218)

## Add a loss

Implement the loss under [`morphing/objectives/`](morphing/objectives), then import it in the optimizer. For a Gaussian-level term, add its weighted value in [`regularize()`](morphing/optimizer/loop.py#L325) before the iteration calls [`update_gaussians()`](morphing/optimizer/loop.py#L348). For an image-space term, use [`multiview_loss()`](morphing/optimizer/loop.py#L250) and the calibrated view targets it receives. Add the weight to the relevant pass. [Pass settings](morphing/optimizer/schedule.py#L298)

Start a separate run with `python emma.py edit --demo clown --run-id clown-my-loss`. `python emma.py doctor` reports local changes to the Python source. To export an existing run, use `--reexport` and a new `--output`.

## Optimization passes

| Neutral-state pass | What it fits |
| --- | --- |
| Warmup | Geometry and appearance on the source Gaussian topology. The local anchor and distribution priors guide the fit. |
| Joint | Geometry and appearance after adaptive subdivision. The same priors guide the fit on the expanded topology. |
| Hair appearance | Color and opacity where source hair recedes. Spatial parameters are frozen. |
| Hair surface | Color, opacity, scale and rotation in those regions. Gaussian centers stay fixed. |

[Morphing initializes Gaussian geometry](morphing/preblend.py) from the fitted mesh. The [optimizer](morphing/optimizer/loop.py) computes the neutral-state losses and applies [per-Gaussian gradient weights](morphing/objectives/route_gradients.py) before updating the model. [Adaptive subdivision](morphing/subdivision/select_parents.py) adds capacity where the target requires detail. [Surface refinement](morphing/surface/optimization.py) uses [visible Gaussian contributions](morphing/surface/visibility.py) to improve appearance and coverage.

[Export](../commands/export.py) saves the Gaussian point cloud, FLAME parameters and front camera, then verifies the saved rig by rendering it. [Video rendering](../commands/render.py) uses the saved rig with a held-out motion sequence.

FLUX.2 consumes the checkerboard views built from the front-refitted mesh, its reference renders, and the UV mask for incomplete material. The aligned frontal image is restored before the completed side views are projected into the final texture. [FLUX input paths](../preprocessing/commands.py#L524) · [Texture completion order](../preprocessing/workflow.py#L451)
