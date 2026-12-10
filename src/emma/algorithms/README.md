# EMMA implementation guide

Start with [`edit_avatar`](../pipeline/full_workflow.py#L152) to follow one edit from preprocessing through optimization. The [CLI command](../commands/edit.py) exports the rigged avatar and [renders the MP4](../commands/render_video.py).

## Follow the paper

1. [Target Supervision Construction](../preprocessing/workflow.py#L577) fits a target head mesh from the stylized frontal image and completes its texture for supervision across views.
2. [Per-Gaussian Editability Maps](../pipeline/native_map.py#L434) compute separate geometry, appearance, and source-preservation weights.
3. [Editability Map-Guided Morphing](../pipeline/native_optimization.py#L1000) uses those weights and the animatability-preserving objective to optimize the avatar in a single neutral state.

## Source directories

| Directory | What to look for |
| --- | --- |
| [`preprocessing`](../preprocessing) | Target mesh fitting and texture completion. [`workflow.py`](../preprocessing/workflow.py) orders the stages and [`commands.py`](../preprocessing/commands.py) builds their arguments. |
| [`pipeline`](../pipeline) and [`optimization`](../optimization) | The pipeline runs editability-map computation, Gaussian optimization and evaluation. [`paper_recipe.py`](../optimization/paper_recipe.py) holds the paper settings, [`recipes.py`](../optimization/recipes.py) selects the full method or an ablation, and [`commands.py`](../optimization/commands.py) builds optimizer-stage arguments. |
| [`algorithms`](.) | The implementations below. [`map_adapters`](map_adapters) connects the editability-map stages to the external Gaussian and mesh code. |
| [`evaluation`](../evaluation) and [`results`](../results) | Rendering, metrics, and summaries for the paper experiments. |
| [`runtime`](../runtime) and [`environment`](../../../environment) | Dependency locks, installed environment checks, and model locations. |

## Paper components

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
