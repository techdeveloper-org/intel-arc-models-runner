"""Every third-party module imported by the package must be declared in pyproject.toml.

CI on a clean runner failed with `ModuleNotFoundError: No module named 'psutil'` while the same
suite passed on the maintainer's machine, where psutil happened to be installed. An undeclared
import is invisible locally and fatal in the wheel, so it is checked here instead of found in CI.
"""

import ast
from pathlib import Path
import sys

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 has no tomllib; the dev extra installs tomli.
    import tomli as tomllib

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src" / "arc_runner"

MODULE_ALIASES = {
    "pil": "pillow",
    "cv2": "opencv-python-headless",
    "yaml": "pyyaml",
    "typing_extensions": "typing-extensions",
    "huggingface_hub": "huggingface-hub",
    "openvino_genai": "openvino-genai",
    "openvino_tokenizers": "openvino-tokenizers",
}


def _normalise(name: str) -> str:
    """Normalise a distribution or module name for comparison.

    Args:
        name: Module or distribution name.

    Returns:
        str: Lower-case name without separators, with known aliases resolved.
    """
    lowered = name.lower().replace("_", "-")
    lowered = MODULE_ALIASES.get(lowered, lowered)
    return lowered.replace("-", "").replace("_", "")


def _declared_names() -> set:
    """Read every distribution the project declares, runtime and optional.

    Returns:
        set: Normalised distribution names from pyproject.toml.
    """
    config = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    specs = list(config["project"]["dependencies"])
    for extra in config["project"].get("optional-dependencies", {}).values():
        specs.extend(extra)
    names = set()
    for spec in specs:
        root = spec.split(";")[0]
        for separator in (">=", "<=", "==", "~=", "!=", ">", "<", "["):
            root = root.split(separator)[0]
        names.add(_normalise(root.strip()))
    return names


def _module_level_imports() -> dict:
    """Collect third-party modules imported at module scope (not inside a function).

    Imports inside functions are deliberately allowed: they are optional paths that raise a
    documented error, and the package must not require their distribution to import at all.

    Returns:
        dict: Module root name to the set of files that import it at module scope.
    """
    found = {}
    for path in SRC_ROOT.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module.split(".")[0]]
            for name in names:
                if name in sys.stdlib_module_names or name == "arc_runner":
                    continue
                found.setdefault(name, set()).add(str(path.relative_to(REPO_ROOT)))
    return found


def test_every_module_level_import_is_a_declared_dependency() -> None:
    """A clean install must be able to import the package without extra manual installs."""
    declared = _declared_names()
    missing = {
        module: sorted(files)
        for module, files in _module_level_imports().items()
        if _normalise(module) not in declared
    }
    assert not missing, (
        "these module-level imports are not declared in pyproject.toml "
        f"(runtime or optional): {missing}"
    )


def test_psutil_is_declared_because_telemetry_imports_it_at_module_scope() -> None:
    """The concrete regression: monitoring.telemetry imports psutil while building the module."""
    declared = _declared_names()
    assert "psutil" in declared
    assert _normalise("psutil") in declared
