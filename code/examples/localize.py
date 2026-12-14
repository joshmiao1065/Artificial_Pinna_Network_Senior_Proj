"""Localize WAV files with the released models (no SOFA file needed).

    cd code
    python examples/localize.py examples/audio/*.wav              # both pinna models
    python examples/localize.py clip.wav --models mlp_room

Each file must be mono, 48 kHz and at least 65,536 samples (1.37 s); the first 1.37 s are decoded. Prints the
predicted azimuth / elevation (degrees, the SOFA convention of the training file: azimuth counter-clockwise from
the front, elevation up) and the model's confidence (its peak class probability).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pinna import checkpoints  # noqa: E402
from pinna.config import SR, WINDOW  # noqa: E402

MODELS = ("mlp_room", "tfnet_room")


def read(path):
    """-> float32 waveform (WINDOW,) of the first 1.37 s."""
    sr, x = wavfile.read(path)
    if sr != SR:
        raise ValueError(f"{path}: {sr} Hz, expected {SR}")
    if x.ndim != 1:
        raise ValueError(f"{path}: expected mono")
    x = x.astype(np.float32) / (32768.0 if x.dtype == np.int16 else 1.0)
    if len(x) < WINDOW:
        raise ValueError(f"{path}: {len(x)} samples, need {WINDOW}")
    return x[:WINDOW]


def localize(paths, models=MODELS):
    """-> {model: (az (N,), el (N,), confidence (N,))} for the files in paths."""
    w = torch.as_tensor(np.stack([read(p) for p in paths]))
    out = {}
    for name in models:
        predict, _ = checkpoints.predictor(name)
        v, conf = predict(w)
        az, el = checkpoints.to_az_el(v)
        out[name] = (az, el, conf.float().cpu().numpy())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wav", nargs="+")
    ap.add_argument("--models", nargs="+", default=list(MODELS), help=f"any of {checkpoints.available()}")
    a = ap.parse_args()
    res = localize(a.wav, a.models)
    for i, p in enumerate(a.wav):
        cols = [f"{m}: az {res[m][0][i]:5.1f} el {res[m][1][i]:+5.1f} (conf {res[m][2][i]:.2f})" for m in a.models]
        print(f"{Path(p).name:32s} " + "   ".join(cols))


if __name__ == "__main__":
    main()
