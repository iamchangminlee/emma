"""Check imports and CUDA operations inside the installed EMMA environment."""

from __future__ import annotations

import json


def main() -> int:
    import torch
    import diff_gaussian_rasterization  # noqa: F401
    import chumpy
    import nvdiffrast.torch  # noqa: F401
    import simple_knn._C  # noqa: F401
    import pytorch3d  # noqa: F401
    from pytorch3d.ops import knn_points
    import tokenizers
    import transformers
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation  # noqa: F401

    source = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]],
        dtype=torch.float32,
        device="cuda",
    )
    target = torch.tensor(
        [[[0.0, 0.0, 0.0]]],
        dtype=torch.float32,
        device="cuda",
    )
    distances = knn_points(source, target, K=1).dists.cpu().tolist()

    import vhap.model.flame  # noqa: F401
    import vhap.model.tracker  # noqa: F401
    import ems4d.analysis.build_front_hair_overlap  # noqa: F401
    import ems4d.analysis.render_route_maps  # noqa: F401
    import ems4d.gpt.style_frontal_flux2  # noqa: F401
    import ems4d.optimization.run  # noqa: F401

    print(
        json.dumps(
            {
                "cuda_available": torch.cuda.is_available(),
                "cuda_device_count": torch.cuda.device_count(),
                "chumpy": chumpy.__version__,
                "device_name": torch.cuda.get_device_name(0),
                "imports": "ok",
                "knn_distances": distances,
                "torch": torch.__version__,
                "torch_cuda": torch.version.cuda,
                "tokenizers": tokenizers.__version__,
                "transformers": transformers.__version__,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
