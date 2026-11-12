"""Training with separate training, validation and test data.

  training    new examples drawn every step (default), or a fixed set of train_pool examples drawn once
  validation  a fixed set drawn once with a CPU generator at the training directions, from the training
              distribution; used for the training curves, early stopping and choosing the checkpoint
  test        evaluate.py; never used here

Early stopping: the validation loss is computed every eval_every steps; the weights with the lowest validation
loss are kept, and training stops after `patience` evaluations without improvement. With new examples every
step the model cannot memorize examples, so the validation loss usually keeps falling until the learning-rate
schedule ends; with a fixed train_pool it overfits, and early stopping matters.

Window length: `window` samples (default 1.37 s). `windows` trains one model on several lengths (one length per
step, drawn uniformly; the validation set holds every length). `stream` cuts every window from the end of a sound
of that many samples (pre-roll = stream - window), so all window lengths see the same kind of sound and no
switch-on click; `min_active_db` redraws windows that fall in a gap of the sound (simulate.make_batch).

Rooms: `room_fraction` of the training and validation examples are rendered in a random pinna-aware room
(rooms.py: image sources whose reflections use the training directions' responses, plus a diffuse tail); the
label stays the direct-path direction. 0 (default) is anechoic and leaves every draw unchanged. 0.5 with 12,000
steps is the room recipe that fixed reverberation in the architecture study; `rooms.room_test` scores rooms.
"""
import copy
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from . import model as M
from . import rooms, simulate
from .config import DEVICE, SOURCE_TYPES, WINDOW
from .features import NFFT, features, n_features


@dataclass
class TrainConfig:
    seed: int = 0
    steps: int = 3000  # maximum number of optimizer steps
    batch: int = 256
    lr: float = 2e-3  # peak of the one-cycle schedule (10 % warm-up, then cosine decay)
    weight_decay: float = 1e-4
    grad_clip: float = 5.0
    sources: tuple = SOURCE_TYPES  # training source types
    snr_db: tuple = (10.0, 40.0)  # sensor-noise SNR, uniform per example
    train_pool: int | None = None  # None: new examples every step; N: a fixed set of N examples
    eval_every: int = 250  # steps between validation evaluations
    patience: int = 4  # evaluations without a lower validation loss before stopping
    val_seed: int = 90004  # CPU seed of the validation set (the test conditions use other seeds)
    val_draws: int = 1  # validation examples per training direction and source type
    hidden: int = 256
    depth: int = 2
    window: int = WINDOW  # samples per analysis window
    windows: tuple | None = None  # several window lengths for one model (overrides window)
    stream: int | None = None  # None: pre-roll = preroll; N: every window is the end of an N-sample sound
    preroll: int = 0  # samples the source plays before the window (0 = switch-on at the first sample)
    min_active_db: float | None = None  # redraw windows this far below the sound's mean power (None: keep all)
    nfft: int = NFFT  # STFT size of the features (hop nfft / 2)
    room_fraction: float = 0.0  # share of examples in a random pinna-aware room (rooms.py); 0 = anechoic

    def lengths(self):
        return tuple(self.windows) if self.windows else (self.window,)

    def waves(self, ir, idx, kinds, gen, n, room_bank=None):
        """Training-distribution waves (B, n). With room_fraction > 0, room_bank (rooms.bank of the training
        directions) is required; min_active_db applies to the anechoic examples only."""
        pre = self.stream - n if self.stream else self.preroll
        if not self.room_fraction:
            return simulate.make_batch(ir, idx, kinds, gen, self.snr_db, n=n, preroll=pre,
                                       min_active_db=self.min_active_db)
        if room_bank is None:
            raise ValueError("room_fraction > 0 needs room_bank (pass V to make_validation_set / fit)")
        idx, kinds = np.asarray(idx), np.asarray(kinds)
        in_room = simulate.rand(gen, len(idx)).cpu().numpy() < self.room_fraction
        y = torch.empty(len(idx), n, device=DEVICE)
        a, r = np.where(~in_room)[0], np.where(in_room)[0]
        if len(a):
            y[torch.as_tensor(a, device=DEVICE)] = simulate.make_batch(
                ir, idx[a], kinds[a], gen, self.snr_db, n=n, preroll=pre, min_active_db=self.min_active_db)
        if len(r):
            y[torch.as_tensor(r, device=DEVICE)] = rooms.room_batch(
                room_bank.ir, room_bank.V, idx[r], kinds[r], gen, self.snr_db, n, pre, refl=room_bank.refl)[0]
        return y

    def room_bank(self, ir, V, train_idx):
        """rooms.bank of the training directions if the recipe uses rooms, else None."""
        return rooms.bank(ir, V, train_idx) if self.room_fraction else None


def _feature_set(ir, dir_idx, cfg, gen, chunk=256, room_bank=None):
    """Features, true direction index, source label and window length for every (window length, source type,
    draw, direction)."""
    X, T, K, L = [], [], [], []
    for n in cfg.lengths():
        for kind in cfg.sources:
            for _ in range(cfg.val_draws):
                for ch in np.array_split(dir_idx, max(1, len(dir_idx) // chunk)):
                    X.append(features(cfg.waves(ir, ch, [kind] * len(ch), gen, n, room_bank), cfg.nfft))
                    T.append(ch)
                    K.append(np.full(len(ch), kind))
                    L.append(np.full(len(ch), n))
    return torch.cat(X), np.concatenate(T), np.concatenate(K), np.concatenate(L)


@torch.no_grad()
def make_validation_set(ir, train_idx, cfg, V=None):
    """Fixed validation features at the training directions: every training source type, val_draws each.
    V (unit vectors of every grid direction) is needed only when cfg.room_fraction > 0."""
    gen = torch.Generator().manual_seed(cfg.val_seed)
    X, T, K, L = _feature_set(ir, train_idx, cfg, gen, room_bank=None if V is None else cfg.room_bank(ir, V, train_idx))
    return {"x": X, "dir": T, "source": K, "window": L}


@torch.no_grad()
def _make_pool(ir, train_idx, cfg, gen, rng, chunk=256, room_bank=None):
    """A fixed training set of cfg.train_pool examples: random training directions and source types."""
    pick = rng.choice(len(train_idx), cfg.train_pool)
    kinds = rng.choice(list(cfg.sources), cfg.train_pool)
    X = torch.cat([features(cfg.waves(ir, train_idx[pick[i:i + chunk]], kinds[i:i + chunk], gen, cfg.lengths()[0], room_bank),
                            cfg.nfft) for i in range(0, cfg.train_pool, chunk)])
    return X, pick


@torch.no_grad()
def evaluate_set(model, X, dir_idx, V, V_cls, batch=4096):
    """Mean loss and great-circle errors of a model on precomputed features."""
    model.eval()
    losses, errs = [], []
    for i in range(0, len(X), batch):
        vt = V[torch.as_tensor(dir_idx[i:i + batch], device=DEVICE)]
        out = model(X[i:i + batch])
        losses.append(float(M.loss_fn(out, V_cls, vt)) * len(vt))
        errs.append(M.gc_error_deg(M.decode(out, V_cls)[0], vt).cpu().numpy())
    model.train()
    e = np.concatenate(errs)
    return sum(losses) / len(X), e


def fit(ir, V, train_idx, cfg, val=None, log=print):
    """Train a DirectionMLP. V: unit vectors of every grid direction (D_all, 3) on DEVICE; train_idx: the
    training directions (the model's classes). Returns (model with the best validation weights, history, info)."""
    t0 = time.time()
    torch.manual_seed(cfg.seed)
    gen = torch.Generator(device=DEVICE).manual_seed(1000 + cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    V_cls = V[torch.as_tensor(train_idx, device=DEVICE)]
    room_bank = cfg.room_bank(ir, V, train_idx)
    if val is None:
        val = make_validation_set(ir, train_idx, cfg, V)
    pool = _make_pool(ir, train_idx, cfg, gen, rng, room_bank=room_bank) if cfg.train_pool else None

    model = M.DirectionMLP(n_features(cfg.nfft), len(train_idx), cfg.hidden, cfg.depth).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.lr, total_steps=cfg.steps, pct_start=0.1)
    history, best, best_state, bad, run_loss, n_run = [], float("inf"), None, 0, 0.0, 0
    order, pos = None, 0
    for step in range(1, cfg.steps + 1):
        if pool is None:  # new examples
            b = rng.choice(len(train_idx), cfg.batch)
            n = int(rng.choice(cfg.windows)) if cfg.windows else cfg.window
            x = features(cfg.waves(ir, train_idx[b], rng.choice(list(cfg.sources), cfg.batch), gen, n, room_bank),
                         cfg.nfft)
        else:  # the fixed set, reshuffled every pass
            if order is None or pos + cfg.batch > len(order):
                order, pos = rng.permutation(cfg.train_pool), 0
            j = order[pos:pos + cfg.batch]
            pos += cfg.batch
            x, b = pool[0][torch.as_tensor(j, device=DEVICE)], pool[1][j]
        loss = M.loss_fn(model(x), V_cls, V_cls[torch.as_tensor(b, device=DEVICE)])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        sched.step()
        run_loss, n_run = run_loss + float(loss.detach()), n_run + 1

        if step % cfg.eval_every == 0 or step == cfg.steps:
            v_loss, v_err = evaluate_set(model, val["x"], val["dir"], V, V_cls)
            rec = {"step": step, "train_loss": run_loss / n_run, "val_loss": v_loss,
                   "val_err_mean": float(v_err.mean()), "val_err_median": float(np.median(v_err)),
                   "lr": sched.get_last_lr()[0], "seconds": round(time.time() - t0, 1)}
            if pool is not None:  # error on (part of) the training set itself, to show memorization
                k = min(cfg.train_pool, len(val["x"]))
                rec["train_err_mean"] = float(evaluate_set(model, pool[0][:k], pool[1][:k], V_cls, V_cls)[1].mean())
            history.append(rec)
            run_loss, n_run = 0.0, 0
            improved = v_loss < best - 1e-4
            if improved:
                best, best_state, bad = v_loss, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
            log(f"step {step:5d}  train loss {rec['train_loss']:.4f}  val loss {v_loss:.4f}  "
                f"val error {rec['val_err_mean']:5.2f} deg (median {rec['val_err_median']:.2f})"
                f"{'  *best' if improved else ''}  {rec['seconds']:.0f} s")
            if bad >= cfg.patience:
                log(f"early stop: no lower validation loss for {cfg.patience} evaluations")
                break
    model.load_state_dict(best_state)
    model.eval()
    best_rec = min(history, key=lambda r: r["val_loss"])
    info = {"best_step": best_rec["step"], "best_val_loss": best_rec["val_loss"],
            "best_val_err_mean": best_rec["val_err_mean"], "stopped_early": history[-1]["step"] < cfg.steps,
            "train_seconds": round(time.time() - t0, 1), "n_params": sum(p.numel() for p in model.parameters()),
            "n_val": len(val["x"]), "config": asdict(cfg)}
    return model, history, info


def predictor(model, V_cls, nfft=NFFT):
    """Wrap a trained model as predict(waves (B, n)) -> (unit vectors (B, 3), confidence (B,))."""
    @torch.no_grad()
    def predict(w):
        return M.decode(model(features(w, nfft)), V_cls)
    return predict

