"""Import GaussianAvatar-Editor modules only from the verified installation."""

from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType

from emma.runtime.dependency_lock import verify_scientific_dependencies


_dependencies = verify_scientific_dependencies()


def gaussian_avatar_module(name: str) -> ModuleType:
    """Check the module origin before executing code from the worker's Python path."""
    root = _dependencies.gaussian_avatar_editor
    parts = name.split(".")
    if not all(part.isidentifier() for part in parts):
        raise ValueError(f"invalid GaussianAvatar module name: {name}")
    base = root.joinpath(*parts)
    candidates = (base.with_suffix(".py"), base / "__init__.py")
    pinned = [
        path for path in candidates
        if path.relative_to(_dependencies.scientific_runtime).as_posix() in _dependencies.required_entrypoints
    ]
    spec = find_spec(name)
    if len(pinned) != 1 or not spec or not spec.origin or Path(spec.origin).resolve() != pinned[0]:
        raise ImportError(f"expected the installed GaussianAvatar module {name} under {root}")
    module = import_module(name)
    if Path(module.__file__).resolve() != pinned[0]:
        raise ImportError(f"unexpected GaussianAvatar module origin: {module.__file__}")
    return module
