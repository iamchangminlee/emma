# Source verification

The [paper record](paper_record.json) captures the published optimizer settings, dependency identity and historical validation. The [source lock](source_lock.json) identifies the current optimizer backend, loop and bindings. The installer check and optimizer use these files to [verify the release](../../src/emma/runtime/release.py).
