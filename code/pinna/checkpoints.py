"""Released models (`code/checkpoints/*.pt`): load one and localize sound with it, without the SOFA file.

    from pinna import checkpoints
    predict, meta = checkpoints.predictor("tfnet_room")   # or "mlp_room", "mlp_room_nopinna", "tfnet_room_nopinna"
    v, conf = predict(waves)          # waves: (B, n) torch tensor at 48 kHz, n = 65,536 (1.37 s)
    az, el = checkpoints.to_az_el(v)  # degrees, the SOFA convention of the training file

Every file holds the weights and what is needed to use and judge them: the architecture ("family", "config"), the
model's classes (the training directions as azimuth / elevation in degrees), the training recipe and history, the
test results of the study run it comes from (and of its no-pinna control), and where it came from. Files load with
`torch.load(..., weights_only=True)` (tensors, numbers, strings, lists and dicts only).
"""
from pathlib import Path

import numpy as np
import torch

from . import model as M
from . import tfnet as TF
from .config import CODE_DIR, DEVICE
from .data import unit_vec, vec_to_az_el

CHECKPOINT_DIR = CODE_DIR / "checkpoints"
FORMAT = 1


def path(name):
    p = Path(name)
    return p if p.suffix == ".pt" else CHECKPOINT_DIR / f"{name}.pt"


def available():
    return sorted(p.stem for p in CHECKPOINT_DIR.glob("*.pt"))


def build(family, config):
    if family == "mlp":
        return M.DirectionMLP(**config)
    if family == "tfnet":
        return TF.TFNet(**config)
    raise ValueError(family)


def load(name, device=None):
    """-> (model in eval mode on device, class unit vectors V_cls (D, 3) on device, metadata dict)."""
    device = device or DEVICE
    ck = torch.load(path(name), map_location="cpu", weights_only=True)
    if ck.get("format") != FORMAT:
        raise ValueError(f"{path(name)}: unknown checkpoint format {ck.get('format')}")
    net = build(ck["family"], ck["config"])
    net.load_state_dict(ck["state_dict"])
    V_cls = torch.as_tensor(unit_vec(np.asarray(ck["classes_az_deg"]), np.asarray(ck["classes_el_deg"])),
                            dtype=torch.float32, device=device)
    meta = {k: v for k, v in ck.items() if k != "state_dict"}
    return net.to(device).eval(), V_cls, meta


def predictor(name, device=None, bf16=True):
    """-> (predict(waves (B, n)) -> (unit vectors (B, 3), confidence (B,)), metadata). The MLP's input is
    pinna.features (FFT 512); the tfnet's is pinna.tfnet.logspec (FFT 256), computed inside."""
    from .features import features
    net, V_cls, meta = load(name, device)
    if meta["family"] == "tfnet":
        return TF.predictor(net, V_cls, bf16), meta

    @torch.no_grad()
    def predict(w):
        return M.decode(net(features(w.to(V_cls.device).float())), V_cls)
    return predict, meta


def to_az_el(v):
    """Unit vectors (B, 3) -> azimuth (0-360) and elevation (-90-90) in degrees (inverse of data.unit_vec)."""
    return vec_to_az_el(v.float().cpu().numpy() if torch.is_tensor(v) else v)


def export(dst, net, family, az, el, train_idx, **meta):
    """Write a release file: fp32 weights + metadata (only weights_only-safe types: no numpy)."""
    def plain(x):
        if isinstance(x, dict):
            return {str(k): plain(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [plain(v) for v in x]
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
        return x
    train_idx = np.asarray(train_idx)
    ck = {"format": FORMAT, "family": family, "config": plain(net.config),
          "state_dict": {k: v.detach().float().cpu().clone() if v.is_floating_point() else v.detach().cpu().clone()
                         for k, v in net.state_dict().items()},
          "classes_az_deg": [float(a) for a in np.asarray(az)[train_idx]],
          "classes_el_deg": [float(e) for e in np.asarray(el)[train_idx]],
          "train_idx": [int(i) for i in train_idx], **plain(meta)}
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, dst)
    torch.load(dst, map_location="cpu", weights_only=True)  # fails here if anything unsafe slipped in
    return dst
