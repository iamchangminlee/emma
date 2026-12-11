# EMMA implementation

[The edit workflow](../pipeline/edit.py) runs the stages below. It reuses validated target supervision, maps and optimization results when you resume an edit with the same inputs.

| Paper stage | Implementation |
| --- | --- |
| Target Supervision Construction | [Fit target geometry and construct the target texture](../preprocessing/workflow.py) from a stylized frontal image, then [complete the side views with FLUX.2](../preprocessing/texture_completion.py). |
| Per-Gaussian Editability Maps | [Build source priors](editability/source/materials.py) and find hair on the [source avatar](editability/source/hair.py) and [target frontal view](editability/target/hair.py). [Compute the initial weights](editability/routes/build.py) and [refine them with those cues](editability/routes/refine.py). |
| Editability Map-Guided Morphing | [Follow the optimization stages](../pipeline/morphing.py), [GPU stage inputs](../optimization/stages.py) and [per-pass settings](morphing/optimizer/schedule.py). |

| Neutral-state pass | What it fits |
| --- | --- |
| Warmup | Geometry and appearance on the source Gaussian topology. The local anchor and distribution priors guide the fit. |
| Joint | Geometry and appearance after adaptive subdivision. The same priors guide the fit on the expanded topology. |
| Hair appearance | Color and opacity where source hair recedes. Spatial parameters are frozen. |
| Hair surface | Color, opacity, scale and rotation in those regions. Gaussian centers stay fixed. |

[Morphing initializes Gaussian geometry](morphing/preblend.py) from the fitted mesh. The [optimizer](morphing/optimizer/loop.py) computes the neutral-state losses and applies [per-Gaussian gradient weights](morphing/objectives/route_gradients.py) before updating the model. [Adaptive subdivision](morphing/subdivision/select_parents.py) adds capacity where the target requires detail. [Surface refinement](morphing/surface/optimization.py) uses [visible Gaussian contributions](morphing/surface/visibility.py) to improve appearance and coverage.

[Export](../commands/export.py) saves the Gaussian point cloud, FLAME parameters and front camera, then verifies the saved rig by rendering it. [Video rendering](../commands/render.py) uses the saved rig with a held-out motion sequence.
