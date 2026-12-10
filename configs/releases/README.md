# Scientific release verification

The [paper record](emms_gpt_full_v11_v1.json) preserves the original Full-v11 recipe, dependency tree, source identities and historical qualification summary. Its original source files are available in [the archived revision](https://github.com/iamchangminlee/emma/tree/14b5b5c2223779c3b0b30d23de81212d7f4507d7).

The [EMMA source release](emma_full_v11_v2.json) pins the paper record, the unchanged recipe fingerprint, and the current backend, explicit optimization loop and runtime adapter. The paper qualification summary describes the original revision.

Preflight and every optimization process [verify these records](../../src/emma/runtime/release.py). A change to a pinned file causes verification to fail. Keep the paper record immutable and review new source versions separately. Compare the same inputs and motion before publishing a new source release.
