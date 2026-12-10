"""Run EMMA from a checkout using its installed Python environment."""

import os
from pathlib import Path
import sys


root = Path(__file__).resolve().parent

if __name__ != "__main__":
    # The checkout launcher also exposes the package to `python -m emma.*`.
    __path__ = [str(root / "src" / "emma")]
else:
    prefix = os.environ.setdefault("EMMA_RESOURCE_ROOT", str(root / "runtime-install"))
    python = Path(prefix).expanduser().resolve() / "runtime/envs/emms/bin/python"
    if python.is_file():
        if Path(sys.executable).resolve() != python.resolve():
            os.execv(python, [str(python), str(root / "emma.py"), *sys.argv[1:]])
    elif sys.argv[1:] and not {"--help", "-h", "--help-all", "--version"}.intersection(sys.argv):
        sys.exit("EMMA is not installed. Run bash install.sh or set EMMA_RESOURCE_ROOT.")

    sys.path.insert(0, str(root / "src"))
    from emma.cli import main

    raise SystemExit(main())
