# EMMA implementation guide

Start with [`edit_avatar`](../pipeline/full_workflow.py#L152) for a single edit. [`run_native_optimization`](../pipeline/native_optimization.py#L999) runs the fitting stages with the [paper settings](../optimization/recipe.py).

| Paper component | Code to follow |
| --- | --- |
| Target mesh | [Fit the target](../preprocessing/workflow.py#L577), then [move editable Gaussians toward the fitted surface](preblend.py#L68). |
| Editability maps | [Combine evidence](route_materializer.py#L160), [refine the maps](map_route_refinement_stage.py#L205) and [compute per-Gaussian controls](route_controls.py#L94). |
| Gradient modulation | [Build attribute gates](route_gradients.py#L105) and [apply them to gradients](route_gradients.py#L184). |
| Adaptive subdivision | [Select parents](parent_selector.py#L199), [allocate children](child_birth.py#L130) and [place them on the surface](surface_subdivision.py#L28). |
| Source preservation | [Penalize deviations from the source](source_anchor.py#L88) in protected regions. |
| Animation preservation | [Constrain the Gaussian distribution and motion](human_distribution.py#L86) during fitting. [Export the avatar](../commands/export.py#L55) with held-out motion. |
| Appearance and coverage | [Compute multi-view image losses](routecore_loop_runtime_phase.py#L356) and [refine first-surface coverage](first_surface_optimization.py#L76). |
| Evaluation | [Render held-out views](../pipeline/native_evaluation.py#L66) and measure [image quality](../pipeline/native_evaluation.py#L266), [GCD](../pipeline/native_evaluation.py#L375) and [coverage](../pipeline/native_evaluation.py#L464). |

## Trace one iteration

The [optimizer loop](routecore_loop_runtime_phase.py#L695) uses the same update during warmup and joint fitting.

1. [Sample fitting views](routecore_loop_runtime_phase.py#L346) after updating the learning rate.
2. [Render views and average image losses](routecore_loop_runtime_phase.py#L356). Mesh RGB terms can have a separate feature gradient.
3. [Add the source and distribution penalties](routecore_loop_runtime_phase.py#L454).
4. [Backpropagate, gate gradients and update the Gaussians](routecore_loop_runtime_phase.py#L518).

## Where external functions come from

The [map backend](map_source_avatar_backend.py#L179) supplies functions such as `load_checkpoint_arrays` to the [material labeling stage](map_material_labels.py#L24) at startup. Start at the backend when tracing a stage that uses renderer functions.

The [optimizer backend](routecore_backend.py) loads GaussianAvatar-Editor and verifies the [source release](../../../configs/releases/README.md). The [adapter](routecore_runtime_installation.py#L614) connects EMMA to its renderer.
