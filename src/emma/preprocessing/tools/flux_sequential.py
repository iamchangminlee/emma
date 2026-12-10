"""Use Diffusers' sequential offload for the paper's single FLUX.2 inference."""

from importlib.util import module_from_spec, spec_from_file_location


def main():
    from emma.runtime.dependency_lock import resolve_scientific_dependencies
    from diffusers import Flux2KleinPipeline

    source = resolve_scientific_dependencies().scientific_runtime / "ems4d/tools/flux2_refine_views.py"
    spec = spec_from_file_location("emma_flux_backend", source)
    backend = module_from_spec(spec)
    spec.loader.exec_module(backend)

    def make_pipeline(model_id, device, precision, enable_model_cpu_offload, disable_mmap):
        pipe = Flux2KleinPipeline.from_pretrained(
            model_id, torch_dtype=backend.torch_dtype_from_name(precision), disable_mmap=disable_mmap
        )
        pipe.enable_sequential_cpu_offload(device=device)
        return pipe

    backend.create_flux2_pipeline = make_pipeline
    backend.main()


if __name__ == "__main__":
    main()
