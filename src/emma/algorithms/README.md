# EMMA implementation

[Follow one edit](../pipeline/full_workflow.py#L79) from the target portrait to the optimized avatar. The [edit command](../commands/edit.py) then [exports the rig](../commands/export.py#L71) and [renders an MP4](../commands/render_video.py).

## Follow the paper

1. [Target Supervision Construction](../preprocessing/workflow.py#L569) fits a head mesh to the stylized frontal image and completes its texture for supervision across views.
2. [Per-Gaussian Editability Maps](../pipeline/native_map.py#L434) use evidence from the [source avatar](editability/source) and [target mesh](editability/target) to [make geometry, appearance, and preservation maps](editability/routes).
3. [Editability Map-Guided Morphing](../pipeline/native_optimization.py#L757) uses those maps to optimize the avatar in a single neutral state. The code follows the [paper settings](../optimization/paper_recipe.py).

## Read the morphing code

| Component | Entry point |
| --- | --- |
| Mesh-guided initialization | [Preblend the source Gaussians toward the fitted surface](morphing/preblend.py#L68). |
| Gradient modulation | [Apply the per-Gaussian gates](morphing/objectives/route_gradients.py#L262). |
| Adaptive subdivision | [Select parents](morphing/subdivision/select_parents.py#L199) and [place their children on the surface](morphing/subdivision/surface.py#L28). |
| Source and animation preservation | [Constrain source details](morphing/objectives/source_anchor.py#L88) and [preserve the Gaussian distribution and motion](morphing/objectives/human_distribution.py#L86). |
| Final surface refinement | [Refine appearance and first-surface coverage](morphing/surface/optimization.py#L76). |

The [optimizer loop](morphing/optimizer/loop.py#L695) uses the same update in warmup and joint refinement. It [samples views](morphing/optimizer/loop.py#L346), [renders and accumulates image losses](morphing/optimizer/loop.py#L356), [adds preservation terms](morphing/optimizer/loop.py#L454), and [gates gradients before the update](morphing/optimizer/loop.py#L518).

The [map adapters](editability/adapters) and [optimizer bindings](morphing/optimizer/backend_bindings.py#L614) connect the method to GaussianAvatar-Editor. [Rendering](../rendering) loads the final rig and motion and builds the output cameras.
