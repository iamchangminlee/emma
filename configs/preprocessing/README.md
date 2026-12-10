# Landmark alignment

Stage 09 runs STAR on the aligned frontal image and the target mesh render. If the detector fails, EMMA can use the source landmarks produced by VHAP and run STAR on the target. Both steps use the current input.

The paper used three additional alignment records. Their face coordinates are excluded from Git. A researcher with access to the original records can place these files next to this README:

| Optional file | Case that used it |
| --- | --- |
| `landmark_reference_targets_v1/302_clown_v1.json` | `302/clown/2` used five anchors from its first variant. |
| `landmark_reference_targets_v1/460_clown_v1.json` | `460/clown/2` used five anchors from its first variant. |
| `historical_landmark_affines_v1.json` | `210/thanos/2` used the archived STAR affine when VHAP returned invalid source landmarks. |

The loader verifies each supplied record against its recorded SHA-256. With the public checkout, these cases use the current detector and saved-source recovery. If both fail, exact reproduction of the corresponding historical alignment requires the local record.
