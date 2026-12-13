# EMMA implementation

Start with [`edit_avatar`](../pipeline/edit.py#L19). It prepares the target, builds editability maps and calls [`morph_avatar`](../pipeline/morphing.py#L79). Read [`run_schedule`](../pipeline/morphing.py#L28) for the order of optimization passes. Each GPU worker exits after its pass to release memory.

## From a frontal image to supervision

1. **Fit the head.** [`fit_and_texture`](../preprocessing/workflow.py#L154) initializes VHAP from the source avatar, aligns the portrait using its silhouette and [landmarks](../preprocessing/tools/align_landmarks.py) and warps depth and normals with it. [`fit_geometry`](../preprocessing/tools/refit_front.py#L134) fits FLAME shape and static offsets for 300 iterations with texture fixed.
2. **Build the front texture.** [Project the aligned portrait](../preprocessing/workflow.py#L214) into UV space, [fill the frontal texture](../preprocessing/tools/prepare_dense_front_texture.py#L53) and run [`fit_texture`](../preprocessing/tools/refit_front.py#L177) for 100 iterations on the observed texels. This follows the mesh-first path used for the released demos. The separate 300-iteration texture-only pass described on [supplementary page 1](../../../docs/supplementary.pdf#page=1) is absent from this path.
3. **Complete the sides.** [Protect the reliable frontal region](../preprocessing/tools/uv_protection.py#L78) and [mark missing regions](../preprocessing/tools/checker_views.py#L43) on the [side renders](../preprocessing/tools/render_mesh_views.py). [`complete_texture`](../preprocessing/texture_completion.py#L185) packs the portrait first, then cameras 0–15 in order. [Restore the original front](../preprocessing/workflow.py#L252) before [`fuse_texture`](../preprocessing/tools/fuse_texture.py#L187) combines the views. Side renders retain the capture translation and head and neck rotations. UV voting projects the same neutral vertices into every camera.
4. **Build training targets.** [`load_supervision`](../pipeline/inputs.py#L273) verifies the portrait, mesh, FLAME parameters, protection mask and motions. [`calibrated_views`](../rendering/multiview.py#L62) puts the portrait at index 0. [Scene cameras](../rendering/multiview.py) follow the split files’ `camera_index` values, even when the loader shuffles the views. [`build_side_targets`](morphing/optimizer/views/canonical_targets.py#L82) renders the textured mesh for views 1–16. [`side_target`](morphing/optimizer/views/canonical_targets.py#L59) caches the silhouette, edges and source coverage for [`side_view_loss`](morphing/objectives/multiview/loss.py#L11).

The [preprocessing settings](../preprocessing/context.py) determine the fitting weights and FLUX parameters. [Worker setup](../preprocessing/process.py#L38) selects the installed environments. On restart, [each step](../preprocessing/workflow.py#L86) checks its inputs, settings, previous receipt and outputs.

## Follow one Gaussian

[`compute_editability_maps`](../pipeline/editability.py#L148) starts from [FLAME regions and color](editability/materials.py) and [`source_hair`](editability/hair.py#L83) at frame zero. The parser contributes hair evidence. The implementation combines visible Gaussian IDs, an 8% face-pixel threshold, projection and dark scalp evidence in place of a general multiclass majority vote. [`neutral_meshes`](editability/routes/build.py#L84) compares the two identities in the same neutral pose.

| Step | What to follow |
| --- | --- |
| [`initial_maps`](editability/routes/build.py#L102) | Project displacement of the bound FLAME face to each Gaussian. The initial geometry score also drives child allocation. Initial RGB confidence feeds uncertainty, including the 0.95 teeth score. |
| [`refine_maps`](editability/routes/refine.py#L15) | Combine source and [target hair](editability/hair.py#L139) to obtain `tgt_geo`, `tgt_app` and `src_pres`. Preservation comes from coverage. Both demos use 0, 0.92 for inner lips and teeth, and 0.98 for retained hair. |
| [`build_route_controls`](morphing/routes/controls.py#L19) | Hair-to-skin evidence can reopen geometry and appearance. Reduce these scores according to preservation and uncertainty to obtain `geo_edit` and `app_edit`. |
| [`build_preblend`](morphing/preblend.py#L51) | If `geo_edit >= 0.5` and `src_pres <= 0.25`, move halfway toward the [face-local destination](morphing/preblend.py#L39). The local normal coordinate goes to zero at the destination and the tangent radius is capped at 0.16. |
| [Parent selection](morphing/subdivision/select_parents.py#L129) and [subdivision](morphing/subdivision/create_children.py#L124) | Use persistent image errors to select parents. Deformation, radius and opacity determine child counts. [`extend_routes`](morphing/routes/materialize.py#L100) keeps the parent row’s weights. Appended children start at geometry and appearance 1, preservation 0. |
| [`build_route_gradient_gates`](morphing/objectives/route_gradients.py#L29) and [`apply_route_gradient_gates`](morphing/objectives/route_gradients.py#L47) | In warmup and joint, geometry weights position and rotation gradients. Appearance weights SH0. At a preservation score of 0.5 or higher, those gradients are zero. [Scale expansion and shrinkage](morphing/routes/scale.py) have separate weights multiplied by `1 − preservation`, so scale can still change. The [source anchor](morphing/objectives/source_anchor.py) also uses geometry to weight deviations from the start of each pass. |

**Example.** In the reference runs, Clown row 9950 and Mr. Incredible row 118 have `tgt_geo = 0.03`, `hair2skin = 1`, `src_pres = 0` and uncertainty 0.60. The effective geometry weight is `max(0.03, 1) × 1 × (1 − 0.35 × 0.60) = 0.79`. This selects the row for the fixed halfway move. In warmup and joint, 0.79 multiplies the gradient before Adam. Row indices depend on the source checkpoint.

To change the map formula, edit [`algorithms/editability/`](editability) and use `python emma.py edit --demo clown --run-id clown-maps --reuse-target clown` to keep the verified VHAP and FLUX results fixed.

## Fitting passes

| Pass | Trainable attributes and supervision |
| --- | --- |
| Warmup | Fit position, rotation, scale and color on the original topology. Opacity is frozen except for the [disconnected-component cap](morphing/objectives/mesh_constraints.py). [Anchor positions and rotations](morphing/objectives/source_anchor.py) to the start of the pass and match the [source distribution](morphing/objectives/human_distribution.py). Side RGB updates only SH0. |
| Joint | Repeat after subdivision. Appended children have zero direct prior weight but contribute to the face means used by the prior. Side RGB gradients update only the zeroth-order spherical harmonic coefficients (SH0). |
| Color refinement | [Refine SH0](morphing/surface/sh0_finish.py) with geometry and opacity fixed. |
| Hair appearance and surface | Where source hair recedes, fit color and opacity, then also scale and rotation. Before the surface pass, [project the selected Gaussians onto their bound faces](morphing/optimizer/parameters.py#L32). Both passes use the same mask. |
| Final surface | [Refine visible color, then color and opacity](morphing/surface/refine.py#L32) with fixed geometry and FLAME binding. Here the 16 side views precede the portrait (ID 16). |

## Add a loss

Choose the gradient path before adding an objective.

| Objective | Insertion point | Where the gradient goes |
| --- | --- | --- |
| Gaussian penalty | [`regularize`](morphing/optimizer/loop.py#L75) | All trainable parameters used by the term, once per iteration |
| Image or silhouette term | [`multiview_loss`](morphing/optimizer/loop.py#L48) | Add to `loss` inside the relevant view branch, before averaging over all views |
| Side color only | [`side_view_loss`](morphing/objectives/multiview/loss.py#L11) | Add to `appearance` before the SH0 split. Warmup and joint send this term only to SH0. Hair passes include it in the main loss. |
| Final color or surface correction | [`finish_sh0`](morphing/surface/sh0_finish.py#L55) or [`run_phase`](morphing/surface/optimization.py#L18) | These use separate optimization loops and their own weights. |

For a joint-only penalty, add `my_weight=0.01` to [`morphing_settings`](morphing/optimizer/schedule.py#L51). Define the loss in [`morphing/objectives/`](morphing/objectives), import it in [the training loop](morphing/optimizer/loop.py#L104) and insert the following before `regularize` returns.

```python
if args.stage == "joint":
    total = total + args.my_weight * my_loss(gaussians)
```

Use [`fitting_settings`](morphing/optimizer/schedule.py#L6) for all four passes or [`hair_settings`](morphing/optimizer/schedule.py#L99) for hair only. [`update_gaussians`](morphing/optimizer/loop.py#L88) accumulates the SH0-only and general contributions before gating. A side render can supply both terms. Leave backpropagation to this function.

After an initial Clown run, test your loss with the same verified target and maps.

```bash
python emma.py edit --demo clown --run-id clown-my-loss --reuse-from clown
```

Check the joint pass’s `settings.json` for the weight. The progress bar separates `main_loss` and `side_rgb_sh0` when side RGB updates only SH0. Inspect gradients before and after gating if the new term appears inactive. `python emma.py doctor` reports local source changes. A changed loss requires a separate run ID and no release lock update. See [reuse and export options](../../../docs/install.md#outputs-and-repeated-runs).
