# EMMA implementation

The [edit workflow](../pipeline/full_workflow.py#L79) builds the target supervision, computes editability maps, and optimizes the source avatar. The command then [exports the rig](../commands/export.py#L72) and [renders its animation](../commands/render.py#L138).

| Paper stage | Start here |
| --- | --- |
| Target Supervision Construction | [Fit the target mesh and complete its texture](../preprocessing/workflow.py#L573). |
| Per-Gaussian Editability Maps | [Run the map stages](../pipeline/native_map.py#L432), then follow how the [geometry, appearance, and preservation maps are built](editability/routes/build.py#L186) and [refined](editability/routes/refine.py#L210). |
| Editability Map-Guided Morphing | [Run neutral-state optimization](../pipeline/native_optimization.py#L776) with the [paper settings](../optimization/paper_recipe.py). |

The [optimizer loop](morphing/optimizer/loop.py#L695) samples views, computes image and preservation losses, and [applies the per-Gaussian gradient gates](morphing/objectives/route_gradients.py#L262) before each update. The surrounding stages [initialize the Gaussians from the fitted surface](morphing/preblend.py#L68), [select Gaussians to subdivide](morphing/subdivision/select_parents.py#L199), and [refine first-surface coverage and appearance](morphing/surface/optimization.py#L81).

The [map adapters](editability/adapters) and [optimizer bindings](morphing/optimizer/backend_bindings.py#L32) connect these stages to GaussianAvatar-Editor.
