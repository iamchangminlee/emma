# EMMA implementation

[`edit_avatar`](../pipeline/edit.py#L19) takes a rigged Gaussian head avatar and a stylized frontal image. EMMA optimizes the avatar in a single neutral state while preserving its FLAME animation controls.

## 1. Target Supervision Construction

[`fit_and_texture`](../preprocessing/workflow.py#L121) initializes VHAP from the source avatar and aligns the portrait, depth and normals to the frontal camera. EMMA [fits the FLAME shape and static offsets](../preprocessing/tools/refit_front.py#L133), projects the portrait into UV space and [refines the visible texture](../preprocessing/tools/refit_front.py#L178).

[`complete_texture`](../preprocessing/texture_completion.py#L140) passes the aligned portrait and 16 masked side views to FLUX.2. EMMA [fuses the completed side views with the unchanged aligned portrait](../preprocessing/tools/fuse_texture.py#L185) to build the texture atlas. The portrait supplies fine frontal detail. [Renders of the textured mesh](morphing/optimizer/views/canonical_targets.py#L79) provide consistent color and silhouette targets for the other views.

The [released schedule](../preprocessing/context.py#L33) uses 300 geometry iterations and 100 texture iterations. It omits the additional 300-iteration texture pass described in the [supplement](../../../docs/supplementary.pdf#page=1).

## 2. Per-Gaussian Editability Maps

[`compute_editability_maps`](../pipeline/editability.py#L116) compares the source and target meshes in a common neutral pose. Each Gaussian inherits a [normalized displacement score](editability/routes/build.py#L102) from its bound FLAME triangle. EMMA combines this score with [source material labels](editability/materials.py) and [hair visibility](editability/hair.py) in both avatars to [compute three maps](editability/routes/refine.py#L15).

| Map | Role |
| --- | --- |
| Geometry (`tgt_geo`) | Measures local shape change relative to the source. |
| Appearance (`tgt_app`) | Allows color transfer even where the target shape changes little. |
| Source preservation (`src_pres`) | Protects retained hair, inner lips and teeth. |

## 3. Editability Map-Guided Morphing

**Initialization.** [Fitting weights](morphing/routes/controls.py#L19) account for preservation, uncertainty and regions where hair gives way to skin. [Mesh-guided initialization](morphing/preblend.py#L49) moves Gaussian centers halfway toward their face-local destinations when `geo_edit ≥ 0.5` and `src_pres ≤ 0.25`.

**Optimization.** During [warmup and joint fitting](morphing/optimizer/schedule.py#L50), the [training loop](morphing/optimizer/loop.py#L103) combines multiview supervision with a [source distribution prior](morphing/objectives/human_distribution.py). A [source anchor](morphing/objectives/source_anchor.py) penalizes deviations from the positions and rotations at the start of each pass. [Side-view color](morphing/objectives/multiview/loss.py#L11) affects only the zeroth-order spherical harmonic coefficients (SH0).

**Gradient modulation.** Before each Adam step, EMMA [scales gradients](morphing/objectives/route_gradients.py#L47) for position and rotation by geometry editability and for color by appearance editability. [Source preservation](morphing/objectives/route_gradients.py#L29) attenuates both and blocks them at `src_pres ≥ 0.5`.

**Adaptive subdivision.** The [schedule](../pipeline/morphing.py#L28) places subdivision between warmup and joint fitting. Persistent image errors determine [which Gaussians to split](morphing/subdivision/select_parents.py#L129). Deformation, radius and opacity determine [how many children to create](morphing/subdivision/create_children.py#L26). The [expanded maps](morphing/routes/materialize.py#L100) retain the parent’s weights at its original index. New entries start with full geometry and appearance editability and zero preservation.

**Refinement.** Joint fitting is followed by [SH0 refinement](morphing/surface/sh0_finish.py#L54) and, where source hair recedes, two [masked passes](morphing/optimizer/schedule.py#L98) for appearance and surface fitting. [Final surface refinement](morphing/surface/refine.py#L29) optimizes visible color, then color and opacity, with geometry and FLAME bindings fixed.
