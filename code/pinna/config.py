"""Paths, device and the constants shared by every module.

The SOFA files are not in the repository. Tell the code where they are, either
  - in code/local_paths.json (untracked; copy local_paths.example.json), keys "sofa" (the pinna) and
    "sofa_nopinna" (optional: the same microphone measured without the pinna, the control), or
  - with the environment variables PINNA_SOFA and PINNA_SOFA_NOPINNA.
"""
import json
import os
from pathlib import Path

import torch

CODE_DIR = Path(__file__).resolve().parents[1]
RUNS_DIR = CODE_DIR / "runs"  # notebook outputs: checkpoints, metrics, figures (untracked)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SR = 48_000  # sample rate of the measured responses (checked when the SOFA file is loaded)
WINDOW = 65_536  # analysis window: 1.37 s at 48 kHz (the previous team's window)
SOURCE_TYPES = ("white", "pink", "band", "harmonic", "bursts", "clicktrain")


def _path(key, env, required):
    if os.environ.get(env):
        return Path(os.environ[env])
    cfg = CODE_DIR / "local_paths.json"
    if cfg.exists() and json.loads(cfg.read_text()).get(key):
        return Path(json.loads(cfg.read_text())[key])
    if required:
        raise FileNotFoundError(f"SOFA path not set: copy local_paths.example.json to local_paths.json and set "
                                f"'{key}', or set {env}")
    return None


def sofa_path():
    """The measured pinna responses (required)."""
    return _path("sofa", "PINNA_SOFA", True)


def nopinna_sofa_path():
    """The same microphone measured without the pinna: the control every result is compared with (None if unset)."""
    return _path("sofa_nopinna", "PINNA_SOFA_NOPINNA", False)
