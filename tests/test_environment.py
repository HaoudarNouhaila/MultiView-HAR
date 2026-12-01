"""Environment checks.

- The project package is importable (editable install done correctly).
- The installed versions of the core libraries match the pins in requirements.txt.

Run locally and at the start of every Colab session to detect version drift.
"""

from importlib.metadata import version
from pathlib import Path

import pytest

REQUIREMENTS_FILE = Path(__file__).resolve().parents[1] / "requirements.txt"


def read_pinned_requirements(path: Path) -> dict[str, str]:
    """Return {distribution_name: pinned_version} for every 'name==version' line of a requirements file."""
    pins = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()  # drop comments
        if "==" in line:
            name, pinned = line.split("==", 1)
            pins[name.strip()] = pinned.strip()
    return pins


PINNED = read_pinned_requirements(REQUIREMENTS_FILE)


def test_package_is_importable():
    import multiview_har

    assert multiview_har.__version__


def test_requirements_file_has_pins():
    # Guards against an empty or malformed file, which would silently produce zero version tests.
    assert PINNED, f"no 'name==version' line found in {REQUIREMENTS_FILE}"


@pytest.mark.parametrize("name, pinned", sorted(PINNED.items()))
def test_installed_version_matches_pin(name, pinned):
    installed = version(name).split("+", 1)[0]  # drop local build tags such as '+cpu' or '+cu130'
    assert installed == pinned, f"{name}: installed {installed}, pinned {pinned}"
