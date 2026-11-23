"""The transformer decoder (tfnet): a dual-path time-frequency transformer on the log spectrogram.

Input: log-power STFT, FFT 256 / hop 128 at 48 kHz (128 bins of 187.5 Hz, 0.19-24 kHz, DC dropped), in dB minus its
mean over all bins and frames (removes loudness), divided by 20. A 1.37 s window gives 513 frames.

Network: a conv-BatchNorm stem (time stride 4) -> 4 blocks of [attention across the 128 frequency bins of each frame
(learned frequency position embedding), attention across the frames of each bin] -> attention pooling over time per
bin -> LayerNorm -> the frequency axis kept into the head: Linear(128 x 64, 512) -> GELU -> Linear(512, D). 5.0 M
parameters, about 8.4 GMAC per 1.37 s window. Same output, soft-label loss and decoder as the MLP (pinna.model).

Training (`TFNetConfig`, `fit`): AdamW, 5 % warm-up then cosine decay, bfloat16 autocast, 32 new examples per step,
20,000 steps; half the examples in random pinna-aware rooms (pinna.rooms); every window starts 85 ms after the source
switched on. The checkpoint with the lowest loss on a fixed validation set (CPU seed 90004; alternate examples in
rooms) is kept; no early stopping. Resumable from `last.pt` in `ckpt_dir`.

Strengths and limits (architecture study, 3 seeds): best on broadband sound (core 1.4 deg vs the room MLP's 2.9;
image-source rooms 14 vs 25 deg) but it fails on sound confined to one octave below 8 kHz (MLP 4-5 deg there), and
it costs about 30,000 times the MLP's compute.

Ported unchanged from the architecture study (TFNet, logspec, training loop with the 'room' and 'ane' recipes), so
the study's checkpoints load and the same seed draws the same training examples.
"""
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import model as M
from . import rooms, simulate
from .config import DEVICE, SOURCE_TYPES, WINDOW

NFFT, HOP = 256, 128
SPEC_SCALE = 20.0  # dB -> network units (the mean-removed log spectrum has a std of roughly 10-20 dB)
PREROLL = 4096  # samples the source plays before every training and validation window (85 ms)


def logspec(w, nfft=NFFT, hop=HOP, frames=None):
    """Log-power STFT (dB) without the DC bin -> (B, nfft/2 bins, T); minus the mean over all bins and frames
    (level invariance). frames: crop or zero-pad (after the mean removal) to this many frames."""
    win = torch.hann_window(nfft, device=w.device)
    S = torch.stft(w.float(), nfft, hop, nfft, win, center=True, pad_mode="reflect", return_complex=True)
    P = 10 * torch.log10(S[:, 1:].abs() ** 2 + 1e-10)
    P = P - P.mean((1, 2), keepdim=True)
    if frames is not None:
        P = P[..., :frames] if P.shape[-1] >= frames else F.pad(P, (0, frames - P.shape[-1]))
    return P


class Attn(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.qkv, self.o = h, nn.Linear(d, 3 * d), nn.Linear(d, d)

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        return self.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D))


class Layer(nn.Module):
    """Pre-norm transformer layer."""
    def __init__(self, d, h, ff=4):
        super().__init__()
        self.n1, self.att, self.n2 = nn.LayerNorm(d), Attn(d, h), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff * d), nn.GELU(), nn.Linear(ff * d, d))

    def forward(self, x):
        x = x + self.att(self.n1(x))
        return x + self.ff(self.n2(x))


class TFNet(nn.Module):
    NFFT, HOP = NFFT, HOP

    def __init__(self, n_classes, c=64, heads=4, blocks=4, n_freq=128):
        super().__init__()
        self.config = dict(n_classes=n_classes, c=c, heads=heads, blocks=blocks, n_freq=n_freq)
        # Conv-BN stem: without normalization the stem's output was tiny and dominated by its biases, and the
        # network collapsed to a constant output (loss = ln D) at any learning rate
        self.stem = nn.Sequential(nn.Conv2d(1, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.GELU(),
                                  nn.Conv2d(c, c, 3, stride=(1, 2), padding=1, bias=False), nn.BatchNorm2d(c), nn.GELU(),
                                  nn.Conv2d(c, c, 3, stride=(1, 2), padding=1, bias=False), nn.BatchNorm2d(c))
        self.fpos = nn.Parameter(torch.zeros(1, n_freq, 1, c))
        self.freq_layers = nn.ModuleList([Layer(c, heads) for _ in range(blocks)])
        self.time_layers = nn.ModuleList([Layer(c, heads) for _ in range(blocks)])
        self.pool = nn.Linear(c, 1)
        self.norm = nn.LayerNorm(c)
        self.head = nn.Sequential(nn.Linear(n_freq * c, 512), nn.GELU(), nn.Linear(512, n_classes))

    @classmethod
    def inputs(cls, w):
        """Waves (B, n) -> network input (B, 128, frames)."""
        return logspec(w, cls.NFFT, cls.HOP) / SPEC_SCALE

    def forward(self, x):  # x (B, F, T)
        z = self.stem(x[:, None])  # (B, c, F, T')
        z = z.permute(0, 2, 3, 1) + self.fpos  # (B, F, T, c)
        B, Fq, T, c = z.shape
        for fl, tl in zip(self.freq_layers, self.time_layers):
            z = fl(z.transpose(1, 2).reshape(B * T, Fq, c)).view(B, T, Fq, c).transpose(1, 2)  # across frequency
            z = tl(z.reshape(B * Fq, T, c)).view(B, Fq, T, c)  # across time, per bin
        a = torch.softmax(self.pool(z).float(), 2).to(z.dtype)  # (B, F, T, 1) attention over time
        z = self.norm((a * z).sum(2))  # (B, F, c)
        return self.head(z.flatten(1))


@torch.no_grad()
def logits(net, w, bf16=True, chunk=64):
    """Logits for waves (B, n), in chunks, on the model's device (bfloat16 autocast on CUDA)."""
    dev = next(net.parameters()).device
    out = []
    for i in range(0, len(w), chunk):
        x = net.inputs(w[i:i + chunk].to(dev).float())
        with torch.autocast(dev.type, torch.bfloat16, enabled=bf16 and dev.type == "cuda"):
            out.append(net(x).float())
    return torch.cat(out)


def predictor(net, V_cls, bf16=True, chunk=64):
    """predict(waves (B, n)) -> (unit vectors (B, 3), confidence (B,)), as train.predictor for the MLP."""
    def predict(w):
        return M.decode(logits(net, w, bf16, chunk), V_cls)
    return predict


def count_macs(net, n=WINDOW):
    """Multiply-accumulates for one window of n samples (torch's FLOP counter / 2: convolutions, matmuls,
    attention; the method of the architecture study, 8.36 GMAC at 1.37 s)."""
    from torch.utils.flop_counter import FlopCounterMode
    dev = next(net.parameters()).device
    with torch.inference_mode(), FlopCounterMode(display=False) as fc:
        net(net.inputs(torch.randn(1, n, device=dev)))
    return fc.get_total_flops() // 2


# ---------------------------------------------------------------- training
@dataclass
class TFNetConfig:
    seed: int = 0
    steps: int = 20000
    batch: int = 32
    lr: float = 5e-4  # peak; linear warm-up over `warmup` of the steps, then cosine decay to 0
    weight_decay: float = 0.05
    warmup: float = 0.05
    grad_clip: float = 1.0
    eval_every: int = 1000
    bf16: bool = True
    room_fraction: float = 0.5  # 0.5 = the room recipe; 0 = anechoic
    snr_db: tuple = (10.0, 40.0)
    sources: tuple = SOURCE_TYPES
    preroll: int = PREROLL
    val_seed: int = 90004
    c: int = 64
    heads: int = 4
    blocks: int = 4


def waves(cfg, ir, bank, idx, kinds, gen, n=WINDOW, room_mask=None):
    """Training-distribution waves (B, n) for grid indices idx. room_mask (B,) bool: which examples are in a room
    (None: drawn from gen with probability cfg.room_fraction; anechoic configs draw nothing)."""
    idx, kinds = np.asarray(idx), np.asarray(kinds)
    if not cfg.room_fraction:
        return simulate.make_batch(ir, idx, kinds, gen, cfg.snr_db, n=n, preroll=cfg.preroll)
    if room_mask is None:
        room_mask = simulate.rand(gen, len(idx)).cpu().numpy() < cfg.room_fraction
    y = torch.empty(len(idx), n, device=DEVICE)
    a, r = np.where(~room_mask)[0], np.where(room_mask)[0]
    if len(a):
        y[torch.as_tensor(a, device=DEVICE)] = simulate.make_batch(ir, idx[a], kinds[a], gen, cfg.snr_db, n=n,
                                                                   preroll=cfg.preroll)
    if len(r):
        y[torch.as_tensor(r, device=DEVICE)] = rooms.room_batch(bank.ir, bank.V, idx[r], kinds[r], gen, cfg.snr_db,
                                                                n, cfg.preroll, refl=bank.refl)[0]
    return y


@torch.no_grad()
def make_validation_set(cfg, ir, bank, train_idx):
    """Fixed validation waves (CPU generator cfg.val_seed): every training direction x source type; with rooms,
    alternate examples in a room. Stored on the CPU in float16 -> (waves, grid indices)."""
    g = torch.Generator().manual_seed(cfg.val_seed)
    W, P = [], []
    for kind in cfg.sources:
        for ch in np.array_split(np.arange(len(train_idx)), max(1, len(train_idx) // 128)):
            mask = (np.arange(len(ch)) % 2 == 1) if cfg.room_fraction else None
            W.append(waves(cfg, ir, bank, train_idx[ch], [kind] * len(ch), g, room_mask=mask).half().cpu())
            P.append(train_idx[ch])
    return torch.cat(W), np.concatenate(P)


def _evaluate(net, val, V, V_cls, bf16):
    net.eval()
    W, P = val
    lg = logits(net, W, bf16)
    vt = V[torch.as_tensor(P, device=DEVICE)]
    loss = float(M.loss_fn(lg, V_cls, vt))
    err = M.gc_error_deg(M.decode(lg, V_cls)[0], vt).cpu().numpy()
    net.train()
    return loss, err


def fit(ir, V, train_idx, cfg, ckpt_dir=None, val=None, log=print):
    """Train a TFNet. ir: every grid response (numpy); V: unit vectors of every grid direction on DEVICE;
    train_idx: the training directions (the classes). ckpt_dir: resume from / write last.pt every evaluation
    (None: no resume file). Returns (model with the best validation weights, history, info)."""
    train_idx = np.asarray(train_idx)
    V_cls = V[torch.as_tensor(train_idx, device=DEVICE)]
    bank = rooms.bank(ir, V, train_idx)
    torch.manual_seed(cfg.seed)
    net = TFNet(len(train_idx), cfg.c, cfg.heads, cfg.blocks).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), cfg.lr, weight_decay=cfg.weight_decay)
    w = max(1, int(cfg.warmup * cfg.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / w if s < w else 0.5 * (
        1 + math.cos(math.pi * min(1.0, (s - w) / max(1, cfg.steps - w)))))
    gen = torch.Generator(device=DEVICE).manual_seed(1000 + cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    history, best, best_state, step0, t_prev = [], float("inf"), None, 0, 0.0
    last = Path(ckpt_dir) / "last.pt" if ckpt_dir else None
    if last is not None and last.exists():
        ck = torch.load(last, map_location=DEVICE, weights_only=False)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        gen.set_state(ck["gen"].cpu() if hasattr(ck["gen"], "cpu") else ck["gen"])
        rng.bit_generator.state = ck["rng"]
        history, best, best_state, step0, t_prev = ck["history"], ck["best"], ck["best_state"], ck["step"], ck["seconds"]
        log(f"resumed at step {step0}")
    if val is None:
        val = make_validation_set(cfg, ir, bank, train_idx)
    t0 = time.time() - t_prev
    run_loss, n_run = 0.0, 0
    net.train()
    for step in range(step0 + 1, cfg.steps + 1):
        pos = rng.choice(len(train_idx), cfg.batch)
        kinds = rng.choice(list(cfg.sources), cfg.batch)
        with torch.no_grad():
            x = net.inputs(waves(cfg, ir, bank, train_idx[pos], kinds, gen))
        with torch.autocast(DEVICE.type, torch.bfloat16, enabled=cfg.bf16 and DEVICE.type == "cuda"):
            out = net(x)
        loss = M.loss_fn(out, V_cls, V_cls[torch.as_tensor(pos, device=DEVICE)])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip)
        opt.step()
        sched.step()
        run_loss, n_run = run_loss + float(loss.detach()), n_run + 1
        if step % cfg.eval_every == 0 or step == cfg.steps:
            v_loss, v_err = _evaluate(net, val, V, V_cls, cfg.bf16)
            rec = {"step": step, "train_loss": run_loss / n_run, "val_loss": v_loss,
                   "val_err_mean": float(v_err.mean()), "val_err_median": float(np.median(v_err)),
                   "lr": sched.get_last_lr()[0], "seconds": round(time.time() - t0, 1)}
            history.append(rec)
            run_loss, n_run = 0.0, 0
            improved = v_loss < best - 1e-4
            if improved:
                best, best_state = v_loss, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            log(f"step {step:6d}  train loss {rec['train_loss']:.4f}  val loss {v_loss:.4f}  "
                f"val error {rec['val_err_mean']:5.2f} deg (median {rec['val_err_median']:.2f})"
                f"{'  *best' if improved else ''}  {rec['seconds']:.0f} s")
            if last is not None:
                last.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "gen": gen.get_state(), "rng": rng.bit_generator.state, "history": history,
                            "best": best, "best_state": best_state, "step": step, "seconds": rec["seconds"]},
                           last.with_suffix(".tmp"))
                os.replace(last.with_suffix(".tmp"), last)
    net.load_state_dict(best_state)
    net.eval()
    b = min(history, key=lambda r: r["val_loss"])
    info = {"best_step": b["step"], "best_val_loss": b["val_loss"], "best_val_err_mean": b["val_err_mean"],
            "train_seconds": history[-1]["seconds"], "n_params": sum(p.numel() for p in net.parameters()),
            "config": asdict(cfg)}
    return net, history, info


def save(path, net, **meta):
    torch.save({"family": "tfnet", "config": net.config, "state_dict": net.state_dict(), **meta}, path)


def load(path, device=None):
    """-> (model in eval mode, checkpoint dict)."""
    ck = torch.load(path, map_location=device or "cpu", weights_only=False)
    net = TFNet(**ck["config"])
    net.load_state_dict(ck["state_dict"])
    return net.to(device or "cpu").eval(), ck
