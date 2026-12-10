# EMMA implementation

[The edit workflow](../pipeline/full_workflow.py) runs the stages below. It reuses validated target supervision, maps and optimization results when you resume an edit.

| Paper stage | Implementation |
| --- | --- |
| Target Supervision Construction | [Fit target geometry and construct the target texture](../preprocessing/workflow.py) from a stylized frontal image, then [complete the side views with FLUX.2](../preprocessing/texture_completion.py). |
| Per-Gaussian Editability Maps | [Build the source and target inputs](../pipeline/native_map.py), [compute geometry, appearance and preservation weights](editability/routes/build.py), and [refine the weights with visibility and hair cues](editability/routes/refine.py). |
| Editability Map-Guided Morphing | [Run morphing](../pipeline/native_optimization.py) with the [paper settings](../optimization/paper_recipe.py). |

[Morphing initializes Gaussian geometry](morphing/preblend.py) from the fitted mesh. The [optimizer](morphing/optimizer/loop.py) computes the neutral-state losses and applies [per-Gaussian gradient weights](morphing/objectives/route_gradients.py) before updating the model. [Adaptive subdivision](morphing/subdivision/select_parents.py) adds capacity where the target requires detail. [Surface refinement](morphing/surface/optimization.py) improves the appearance and coverage of the visible surface.

[Export](../commands/export.py) saves the Gaussian checkpoint, FLAME parameters and front camera, then verifies the saved rig by rendering it. [Video rendering](../commands/render.py) uses the saved rig with a held-out motion sequence.
