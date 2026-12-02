"""Run directories and metadata (protocol, section 11: traceability of every run).

The root of the run directories is results/runs/ (not versioned) unless the environment variable
MULTIVIEW_HAR_RUNS points elsewhere (for example a Google Drive folder on Colab). Metadata never contain
host names, user names or absolute paths.
"""

import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn
import torch

from multiview_har.data import PROJECT_ROOT

RUNS_ENV_VARIABLE = "MULTIVIEW_HAR_RUNS"


def runs_root() -> Path:
    """Root folder of the run directories."""
    return Path(os.environ[RUNS_ENV_VARIABLE]) if os.environ.get(RUNS_ENV_VARIABLE) else PROJECT_ROOT / "results" / "runs"


def git_state() -> dict:
    """Commit of the code used for the run, and whether uncommitted changes were present."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    try:
        return {"commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "uncommitted_changes": None}


def environment_info(device: torch.device) -> dict:
    """Library versions and hardware description (no personal information)."""
    info = {
        "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
        "scikit_learn": sklearn.__version__, "system": platform.system(), "device": device.type,
        "cpu_threads": torch.get_num_threads(),
    }
    if device.type == "cuda":
        info.update({"gpu": torch.cuda.get_device_name(device), "cuda": torch.version.cuda,
                     "cudnn": torch.backends.cudnn.version()})
    return info


def create_run_directory(experiment_id: str, input_name: str, seed: int, root: Path | None = None) -> Path:
    """New directory <root>/<experiment_id>/<experiment_id>_<input>_seed<seed>_<UTC time>[_<k>].

    A suffix _1, _2, ... is added when a directory with the same name already exists (two runs started within
    the resolution of the system clock); an existing run is never overwritten.
    """
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    base = Path(root or runs_root()) / experiment_id / f"{experiment_id}_{input_name}_seed{seed}_{stamp}"
    base.parent.mkdir(parents=True, exist_ok=True)
    path, k = base, 0
    while True:
        try:
            path.mkdir(exist_ok=False)
            return path
        except FileExistsError:
            k += 1
            path = base.with_name(f"{base.name}_{k}")


def write_json(path: Path, content) -> None:
    Path(path).write_text(json.dumps(content, indent=2, default=str) + "\n", encoding="utf-8")
