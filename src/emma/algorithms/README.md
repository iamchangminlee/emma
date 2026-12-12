# EMMA implementation

Start at [`edit_avatar`](../pipeline/edit.py#L19). It prepares supervision, builds the [editability maps](../pipeline/editability.py#L194) and runs [`morph_avatar`](../pipeline/morphing.py#L28). GPU workers release their memory between passes. Parent selection and subdivision share one worker and one set of warmup renders.

## From a frontal image to supervision

1. [Fit and align the target](../preprocessing/workflow.py#L154) with VHAP and FLAME. [Project the aligned portrait](../preprocessing/workflow.py#L214) onto the mesh, [fill the frontal texture](../preprocessing/tools/prepare_dense_front_texture.py#L53), then [build the hard protect mask, feathered weights and checker texture](../preprocessing/tools/uv_protection.py#L78).
2. The [checker compositor](../preprocessing/tools/checker_views.py#L43) uses the checker texture renders to mark incomplete regions in the side views. [`complete_texture`](../preprocessing/texture_completion.py#L185) puts the frontal reference first in the FLUX.2 grid, followed by the masked side renders in camera order. It saves the completed sides. [Restore the original front and project the views](../preprocessing/workflow.py#L254) into one texture atlas.
3. [`calibrated_views`](../rendering/multiview.py#L25) puts the portrait at index 0 and the 16 side cameras at indices 1–16. [`build_side_targets`](morphing/optimizer/views/canonical_targets.py#L82) renders the textured mesh for the side cameras. [`side_target`](morphing/optimizer/views/canonical_targets.py#L59) caches the mesh silhouette, edges and source coverage. [`side_view_loss`](morphing/objectives/multiview/loss.py#L11) compares them with the current render. The [image losses](morphing/optimizer/loop.py#L48) compare the avatar to the portrait in front and to mesh color and silhouette on the sides.

[Worker setup](../preprocessing/process.py#L38) selects the verified Python and CUDA libraries for GaussianAvatar-Editor, VHAP and FLUX. [`fit_and_texture`](../preprocessing/workflow.py#L154) uses GaussianAvatar-Editor by default. The CPU steps run locally. On restart, [each step](../preprocessing/workflow.py#L86) checks its inputs, settings, previous receipt and output hashes. [`load_supervision`](../pipeline/inputs.py#L258) verifies the files used for map construction and fitting.

## Follow one Gaussian

1. [`compute_editability_maps`](../pipeline/editability.py#L157) shares one avatar and parser between the two hair estimates. [`source_hair`](editability/hair.py#L84) uses the training pose at frame zero. [`neutral_meshes`](editability/routes/build.py#L84) then compares the source and fitted identities in the same neutral pose. [`initial_maps`](editability/routes/build.py#L102) assigns each Gaussian a geometry score from its bound FLAME face. [`refine_maps`](editability/routes/refine.py#L15) adjusts the scores using source and [target hair](editability/hair.py#L140). Parent selection uses the refined appearance and preservation scores. Child allocation uses the initial geometry score. Keep new map modules under `algorithms/editability/` so edits to them invalidate saved maps.
2. [`build_route_controls`](morphing/routes/controls.py#L19) combines the refined maps with uncertainty and hair-to-skin evidence. The geometry control is `geo_edit`. Appearance uses `app_edit`, and `src_pres` protects source details.
3. **Initialization.** [`build_preblend`](morphing/preblend.py#L51) moves a Gaussian halfway toward its [face-local target](morphing/preblend.py#L39) when `geo_edit >= 0.5` and `src_pres <= 0.25`. The motion is in the coordinates of its bound triangle.
4. **Subdivision.** [Parent selection](morphing/subdivision/select_parents.py#L129) measures persistent errors across views. [Subdivision](morphing/subdivision/create_children.py#L124) uses deformation, projected radius and opacity on the face to allocate children, then uses the same visible target pixels to initialize their color. [`extend_routes`](morphing/routes/materialize.py#L100) preserves the original row and sets appended children to geometry and appearance weights of 1 and preservation of 0.
5. **Training.** [`build_route_gradient_gates`](morphing/objectives/route_gradients.py#L29) computes weights once per pass. [`apply_route_gradient_gates`](morphing/objectives/route_gradients.py#L47) scales position and rotation gradients with the geometry gate and color gradients with the appearance gate before Adam updates the avatar.

## Fitting passes

| Pass | Trainable attributes and supervision |
| --- | --- |
| Warmup | Fit geometry and color on the original topology. [Anchor positions and rotations](morphing/objectives/source_anchor.py) to the start of the pass and match the [source distribution](morphing/objectives/human_distribution.py). Side RGB updates only SH0. |
| Joint | Repeat after subdivision. Source priors apply to the original rows. Side RGB gradients update only the zeroth-order spherical harmonic coefficients (SH0). |
| Color refinement | [Refine SH0](morphing/surface/sh0_finish.py) with geometry and opacity fixed. |
| Hair appearance and surface | Where source hair recedes, fit color and opacity, then also scale and rotation. Before the surface pass, [project the selected Gaussians onto their bound faces](morphing/optimizer/parameters.py#L32). Both passes use the same mask. |
| Final surface | [Refine visible color, then color and opacity](morphing/surface/refine.py#L32) with fixed geometry and FLAME binding. Here the 16 side views precede the portrait (ID 16). |

## Add a loss

1. Add the function under [`morphing/objectives/`](morphing/objectives) and import it in [the training loop](morphing/optimizer/loop.py#L107). Add a Gaussian penalty in [`regularize`](morphing/optimizer/loop.py#L75) or a view-dependent term in [`multiview_loss`](morphing/optimizer/loop.py#L48). [`update_gaussians`](morphing/optimizer/loop.py#L88) handles backpropagation and gradient modulation. During warmup and joint fitting, the second return value of [`side_view_loss`](morphing/objectives/multiview/loss.py#L11) sends side color gradients only to SH0.
2. Set a weight in [`fitting_settings`](morphing/optimizer/schedule.py#L6) for all passes, [`morphing_settings`](morphing/optimizer/schedule.py#L51) for warmup and joint, or [`hair_settings`](morphing/optimizer/schedule.py#L105) for the hair passes. For a joint-only term, for example, set `my_weight` in `morphing_settings` and add these lines before `regularize` returns.

   ```python
   if args.stage == "joint":
       total = total + args.my_weight * my_loss(gaussians)
   ```

3. After the first Clown run, fit the modified loss on the same inputs.

   ```bash
   python emma.py edit --demo clown --run-id clown-my-loss --reuse-from clown
   ```

   Check the stage and weight in the new pass’s `settings.json`. The progress bar reports `main_loss` and `side_rgb_sh0` separately when side color updates only SH0. Otherwise `loss` includes both. `python emma.py doctor` reports local source changes. Changing the CLI or video packaging alone leaves fitting results reusable. A loss change requires a new run ID. No release lock update is required.

[`--reuse-from`](../../../docs/install.md#outputs-and-repeated-runs) reads verified supervision and maps from the original run. Keep that run available. If you changed the portrait, preprocessing or map generation, use a new `--run-id` without `--reuse-from`. To [export an existing checkpoint](../commands/export.py) with its [held-out animation](../commands/render.py), use `--reexport` and a new `--output`.
