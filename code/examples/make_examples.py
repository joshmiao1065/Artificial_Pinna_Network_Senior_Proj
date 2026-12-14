"""Render the example clips in examples/audio/ and write examples/README.md (needs the pinna SOFA file).

    cd code
    python examples/make_examples.py

Every clip is 1.37 s (65,536 samples), mono, 48 kHz, 16-bit, rendered with this package's forward model
(source -> measured pinna response of one direction -> RMS -20 dBFS, as in training) and decoded by the released
pinna models with examples/localize.py. Random numbers come from a CPU generator: the clips are the same on
every machine. The dry sperm-whale click (examples/audio/sperm_whale_dry.wav) is an input, committed with the
clips (source in examples/README.md).
"""
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from pinna import data, simulate  # noqa: E402
from pinna.config import DEVICE, SR, WINDOW  # noqa: E402
from localize import MODELS, localize  # noqa: E402

AUDIO = HERE / "audio"
CLICK = AUDIO / "sperm_whale_dry.wav"
PREROLL = 4096
# (file stem, source, azimuth, elevation, white sensor noise SNR in dB or None); az / el None = no pinna (dry)
CLIPS = [
    ("pink_dry", "pink", None, None, None),
    ("pink_az000_el+00", "pink", 0, 0, None),
    ("pink_az080_el+00", "pink", 80, 0, None),
    ("pink_az180_el+00", "pink", 180, 0, None),
    ("pink_az000_el+45", "pink", 0, 45, None),
    ("pink_az000_el+00_snr0dB", "pink", 0, 0, 0.0),
    ("sperm_whale_dry", "click", None, None, None),
    ("sperm_whale_az220_el+15", "click", 220, 15, None),
]


def write(path, y):
    wavfile.write(path, SR, np.round(np.clip(y, -1, 1) * 32767).astype(np.int16))


def angle(az1, el1, az2, el2):
    u, v = data.unit_vec(np.array([az1]), np.array([el1])), data.unit_vec(np.array([az2]), np.array([el2]))
    return float(np.degrees(np.arccos(np.clip((u * v).sum(), -1, 1))))


@torch.no_grad()
def render():
    ir, az, el, _ = data.load_sofa()
    gen = torch.Generator().manual_seed(0)
    pink = simulate.source("pink", 1, WINDOW + PREROLL, SR, gen).to(DEVICE)
    sr, c = wavfile.read(CLICK)
    assert sr == SR and len(c) >= WINDOW, CLICK
    click = torch.as_tensor(c[:WINDOW].astype(np.float32) / 32768.0, device=DEVICE)[None]
    for stem, src, a, e, snr in CLIPS:
        x = pink if src == "pink" else click
        if a is None:
            y = x[:, -WINDOW:]
        else:
            i = int(np.where((np.round(az) % 360 == a) & (np.round(el) == e))[0][0])
            y = simulate.convolve(x, torch.as_tensor(ir[i:i + 1], device=DEVICE))[:, -WINDOW:]
        y = simulate.normalize(y)
        if snr is not None:
            y = simulate.add_noise(y, simulate.randn(gen, 1, WINDOW).to(DEVICE), snr)
        if stem != CLICK.stem:  # the dry click is the committed input: never overwrite it
            write(AUDIO / f"{stem}.wav", y[0].cpu().numpy())


def readme():
    paths = [AUDIO / f"{c[0]}.wav" for c in CLIPS]
    res = localize(paths)
    rows = []
    for k, (stem, src, a, e, snr) in enumerate(CLIPS):
        what = {"pink": "pink noise", "click": "sperm-whale click"}[src]
        what += " through the pinna" if a is not None else ", no pinna"
        what += f", white sensor noise at {snr:g} dB SNR" if snr is not None else ""
        true = f"az {a}, el {e:+d}" if a is not None else "none (no pinna)"
        cells = []
        for m in MODELS:
            pa, pe, pc = (r[k] for r in res[m])
            err = f", {angle(a, e, pa, pe):.1f} deg off" if a is not None else ""
            cells.append(f"az {pa:.0f}, el {pe:+.0f} (conf {pc:.2f}{err})")
        rows.append(f"| `audio/{stem}.wav` | {what} | {true} | " + " | ".join(cells) + " |")
    text = (HERE / "README.md").read_text()
    start, end = "<!-- table:start -->", "<!-- table:end -->"
    head, rest = text.split(start)
    _, tail = rest.split(end)
    table = ["| file | what | true direction | `mlp_room` | `tfnet_room` |", "|---|---|---|---|---|", *rows]
    (HERE / "README.md").write_text(head + start + "\n" + "\n".join(table) + "\n" + end + tail)


if __name__ == "__main__":
    AUDIO.mkdir(exist_ok=True)
    render()
    readme()
    print((HERE / "README.md").read_text())
