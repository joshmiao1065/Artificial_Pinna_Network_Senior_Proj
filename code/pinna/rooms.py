"""Pinna-aware shoebox rooms: image-source early reflections plus a decaying diffuse tail.

Why: a decoder trained anechoically fails in rooms (the default recipe: diffuse reverb at DRR 0 dB, 34 deg). In a
room each reflection reaches the pinna from its own direction, so it is filtered by the pinna response OF THAT
DIRECTION (as in Francl & McDermott 2022 with KEMAR responses). With 12,000 steps, training half of the examples in
such rooms (`TrainConfig.room_fraction = 0.5`) took the MLP from 30 to 16 deg at DRR 0 dB and from 62 to 25 deg in
these rooms, at a cost on anechoic sound (core test 1.9 -> 2.9 deg). The battery's two room conditions
(evaluate.py: a diffuse tail filtered by random responses;
one floor reflection) use a different generator, so a gain there is not a test on the training generator;
`room_test` scores a model in rooms from this generator (other seed, test directions).

One example:
  room          L x W x H uniform in [3, 10] x [3, 10] x [2.4, 4] m; RT60 log-uniform 0.15-1.2 s, from which one
                uniform wall absorption alpha follows by Eyring's formula (clipped to 0.02-0.95)
  microphone    uniform in the room, >= 0.5 m from every wall; random yaw about the vertical axis (upright mount)
  source        at the example's direction (in the microphone frame), distance uniform 0.5-4 m, shortened to stay
                0.2 m inside the room
  early part    image sources up to order 3 (63 paths incl. the direct one); each path: integer-sample delay
                relative to the direct sound, amplitude beta^order * r_direct / r_path (beta = sqrt(1 - alpha)),
                filtered by the response of the allowed direction nearest to its arrival direction
  late part     16 exponentially decaying noises (RT60), each filtered by a random allowed direction's response,
                starting at the mean arrival time of the order-3 paths with a 5 ms fade-in; total energy from
                diffuse-field theory: E_rev / E_direct = 16 pi r^2 / R, R = S alpha / (1 - alpha), times the
                fraction of it that arrives after the tail's start, exp(-13.8 t_start / RT60)
Allowed directions: the training directions, so a held-out protocol's test responses never leak into training (and
in `room_test` only the direct path uses a test response).
Not modelled: frequency-dependent absorption and air absorption (real rooms lose the 8-20 kHz cue band faster),
fractional delays, source directivity, diffraction. The label is the direct-path direction.
"""
import itertools
import math
from dataclasses import dataclass

import numpy as np
import torch

from . import simulate as sim
from .config import DEVICE, SOURCE_TYPES, SR, WINDOW

C_SOUND = 343.0
MAX_ORDER = 3
TAIL_K = 16
TEST_SEED = 20261104  # CPU seed of room_test (training and validation use other generators)
TEST_PREROLL = 4096


def _image_table(max_order=MAX_ORDER):
    """(K, 3) q in {0, 1}, (K, 3) r in Z and the order of every image with order <= max_order (direct first)."""
    rows = []
    for q in itertools.product((0, 1), repeat=3):
        for r in itertools.product(range(-max_order, max_order + 1), repeat=3):
            order = sum(abs(ri - qi) + abs(ri) for qi, ri in zip(q, r))
            if order <= max_order:
                rows.append((order, q, r))
    rows.sort(key=lambda t: t[0])
    o = torch.tensor([t[0] for t in rows], dtype=torch.float32)
    q = torch.tensor([t[1] for t in rows], dtype=torch.float32)
    r = torch.tensor([t[2] for t in rows], dtype=torch.float32)
    return q, r, o


_Q, _R, _O = (t.to(DEVICE) for t in _image_table())


def _rot_z(yaw):
    c, s = torch.cos(yaw), torch.sin(yaw)
    z, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack([torch.stack([c, -s, z], -1), torch.stack([s, c, z], -1), torch.stack([z, z, one], -1)], -2)


@dataclass
class Bank:
    """The responses a room may use: ir (D, taps) and unit vectors V (D, 3) of every grid direction on DEVICE, and
    refl, the positions that reflections and the tail may use (the training directions)."""
    ir: torch.Tensor
    V: torch.Tensor
    refl: torch.Tensor


def bank(ir, V, allowed_idx):
    """Bank from numpy or torch responses, unit vectors of every direction and the allowed (training) indices."""
    return Bank(torch.as_tensor(ir, device=DEVICE), torch.as_tensor(V, dtype=torch.float32, device=DEVICE),
                torch.as_tensor(np.asarray(allowed_idx), device=DEVICE))


@torch.no_grad()
def room_irs(ir_tr, V_tr, dir_pos, gen, sr=SR, rt60_range=(0.15, 1.2), refl=None):
    """Room impulse responses through the pinna.
    ir_tr (D, taps) tensor: a bank of responses; V_tr (D, 3) their unit vectors (mic frame); dir_pos (B,)
    positions in the bank of each example's direct-path direction; refl: bank positions that reflections and the
    tail may use (None = all).
    -> h (B, L) tensor (direct sound at sample 0), info dict of (B,) arrays: rt60, drr_db, dist, alpha."""
    B, taps = len(dir_pos), ir_tr.shape[-1]
    dp = torch.as_tensor(dir_pos, device=DEVICE)
    dims = torch.cat([sim.uniform(gen, 3, 10, B), sim.uniform(gen, 3, 10, B), sim.uniform(gen, 2.4, 4.0, B)], 1)
    V, S = dims.prod(1), 2 * (dims[:, 0] * dims[:, 1] + dims[:, 0] * dims[:, 2] + dims[:, 1] * dims[:, 2])
    rt60 = torch.exp(sim.uniform(gen, math.log(rt60_range[0]), math.log(rt60_range[1]), B))[:, 0]
    alpha = (1 - torch.exp(-0.161 * V / (S * rt60))).clamp(0.02, 0.95)
    rt60 = 0.161 * V / (-S * torch.log1p(-alpha))  # consistent with the clipped alpha
    beta = torch.sqrt(1 - alpha)
    mic = 0.5 + sim.rand(gen, B, 3) * (dims - 1.0)
    yaw = sim.uniform(gen, 0, 2 * math.pi, B)[:, 0]
    R = _rot_z(yaw)  # mic frame -> world
    u_w = (R @ V_tr[dp][..., None])[..., 0]
    lim_hi = (dims - 0.2 - mic) / u_w.clamp(min=1e-6)  # distance to the wall along the ray, minus 0.2 m
    lim_lo = (0.2 - mic) / u_w.clamp(max=-1e-6)
    rmax = torch.where(u_w > 1e-6, lim_hi, torch.where(u_w < -1e-6, lim_lo, torch.full_like(u_w, 1e9))).amin(1)
    dist = torch.minimum(sim.uniform(gen, 0.5, 4.0, B)[:, 0], rmax).clamp(min=0.25)
    src = mic + dist[:, None] * u_w
    img = (1 - 2 * _Q)[None] * src[:, None] + 2 * _R[None] * dims[:, None]  # (B, K, 3)
    vec = img - mic[:, None]
    d_img = vec.norm(dim=-1)  # (B, K); index 0 = direct
    u_mic = (R.transpose(1, 2)[:, None] @ (vec / d_img[..., None])[..., None])[..., 0]  # world -> mic frame
    rb = torch.arange(len(V_tr), device=DEVICE) if refl is None else refl
    near = rb[(u_mic @ V_tr[rb].T).argmax(-1)]  # nearest allowed direction per path
    near[:, 0] = dp  # the direct path uses its own measured response exactly
    amp = beta[:, None] ** _O[None] * dist[:, None] / d_img
    delay = torch.round((d_img - dist[:, None]) / C_SOUND * sr).long().clamp(min=0)
    L_early = int(delay.max()) + taps
    t_start = ((d_img[:, _O == MAX_ORDER] - dist[:, None]).mean(1) / C_SOUND)  # s after the direct sound
    L_tail = int(math.ceil((float(t_start.max()) + float(rt60.max())) * sr)) + taps
    L = max(L_early, L_tail)
    h = torch.zeros(B, L, device=DEVICE)
    pos = delay[..., None] + torch.arange(taps, device=DEVICE)[None, None]
    h.scatter_add_(1, pos.flatten(1), (ir_tr[near] * amp[..., None]).flatten(1))
    e_dir = (ir_tr[dp] ** 2).sum(-1)
    e_early = (h ** 2).sum(-1) - e_dir  # approximately (paths may overlap)
    # late tail
    Rc = S * alpha / (1 - alpha)
    e_tail = e_dir * 16 * math.pi * dist ** 2 / Rc * torch.exp(-13.8 * t_start / rt60)
    Lt = L - taps + 1
    t = torch.arange(Lt, device=DEVICE)[None] / sr
    tau = t - t_start[:, None]
    env = torch.exp(-6.91 * tau.clamp(min=0) / rt60[:, None]) * (0.5 - 0.5 * torch.cos(
        math.pi * (tau / 0.005).clamp(0, 1)))
    N = sim.rfft_len(L + taps)
    Ht = 0
    for _ in range(TAIL_K):
        j = rb[sim.randint(gen, 0, len(rb), B)]
        Ht = Ht + torch.fft.rfft(sim.randn(gen, B, Lt) * env, n=N) * torch.fft.rfft(ir_tr[j], n=N)
    tail = torch.fft.irfft(Ht, n=N)[:, :L]
    tail = tail * torch.sqrt(e_tail / ((tail ** 2).sum(-1) + 1e-12))[:, None]
    h = h + tail
    drr = 10 * torch.log10(e_dir / (e_early.clamp(min=0) + e_tail + 1e-12))
    info = {"rt60": rt60.cpu().numpy(), "drr_db": drr.cpu().numpy(), "dist": dist.cpu().numpy(),
            "alpha": alpha.cpu().numpy()}
    return h, info


@torch.no_grad()
def room_batch(ir_tr, V_tr, dir_pos, kinds, gen, snr_db, n, preroll, sr=SR, refl=None):
    """Microphone signals (B, n) in random rooms; same level, gain and sensor-noise steps as simulate.make_batch.
    The source plays for preroll + (room response length) samples before the window, so the window is in the
    reverberant steady state. -> waves, info (room_irs)."""
    B = len(dir_pos)
    h, info = room_irs(ir_tr, V_tr, dir_pos, gen, sr, refl=refl)
    pre = preroll + h.shape[-1]
    kinds = np.asarray(kinds)
    x = torch.empty(B, n + pre, device=DEVICE)
    for k in np.unique(kinds):
        m = np.where(kinds == k)[0]
        x[torch.as_tensor(m, device=DEVICE)] = sim.source(k, len(m), n + pre, sr, gen)
    y = sim.normalize(sim.convolve(x, h)[:, pre:])
    y = y * 10 ** (sim.uniform(gen, -3, 3, B) / 20)
    snr = torch.full((B, 1), float(snr_db), device=DEVICE) if np.isscalar(snr_db) else sim.uniform(gen, *snr_db, B)
    return sim.add_noise(y, sim.randn(gen, B, n), snr), info


@torch.no_grad()
def room_test(predict, ir, az, el, train_idx, test_idx, draws=1, n=WINDOW, snr_db=30.0, chunk=128):
    """Every test direction x source type x draws in random rooms of this generator (fixed CPU seed; reflections
    and tail use the training directions' responses) -> summary: mean, median, % < 5 deg, % > 45 deg, by DRR band
    and by source type. predict(waves) -> (unit vectors, confidence), as for evaluate.run_battery."""
    from .data import unit_vec
    from .evaluate import errors
    g = torch.Generator().manual_seed(TEST_SEED)
    b = bank(ir, unit_vec(az, el), train_idx)
    e, src, drr = [], [], []
    for kind in SOURCE_TYPES:
        for _ in range(draws):
            for ch in np.array_split(np.asarray(test_idx), max(1, len(test_idx) // chunk)):
                w, info = room_batch(b.ir, b.V, ch, [kind] * len(ch), g, snr_db, n, TEST_PREROLL, refl=b.refl)
                v, _ = predict(w)
                e.append(errors(v.float().cpu().numpy(), ch, az, el))
                src.append(np.full(len(ch), kind))
                drr.append(info["drr_db"])
    e, src, drr = np.concatenate(e), np.concatenate(src), np.concatenate(drr)
    out = {"gc_mean": float(e.mean()), "gc_median": float(np.median(e)), "pct_lt5": float(100 * (e < 5).mean()),
           "pct_gt45": float(100 * (e > 45).mean()), "n": len(e)}
    for lo, hi in ((-99, -5), (-5, 0), (0, 5), (5, 10), (10, 99)):
        s = (drr >= lo) & (drr < hi)
        out[f"drr[{lo},{hi})"] = {"n": int(s.sum()), "gc_mean": float(e[s].mean()) if s.any() else float("nan"),
                                  "gc_median": float(np.median(e[s])) if s.any() else float("nan")}
    out["by_source"] = {k: float(e[src == k].mean()) for k in SOURCE_TYPES}
    return out
