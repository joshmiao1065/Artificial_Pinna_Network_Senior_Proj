"""Compare pinna designs by their responses alone (no training), and convert Mesh2HRTF output for training.

Measures (all direction-dependent, so a response common to every direction cancels: a simulated PRTF and a
measured raw response compare on them, absolute levels do not):
  lsd            log-spectral distance between every pair of directions (RMS dB difference of the levels; the
                 paper's measure, 300-24,000 Hz and 2-20 kHz): how different the directions are overall
  spread, onset  across-direction std of the 1/3-octave level per band; the cue onset is the lowest band from which
                 it stays above 1 dB (the previous pinna: 2.5 kHz; a new design simulated 2026-11: 10 kHz)
  neighbours     median shape distance (2-20 kHz, level removed) between directions <= 6 deg apart vs random pairs
  far twin       for each direction, the most similar direction at least 30 deg away (a decoder confuses these)
  mirrors        median shape distance between a direction and its mirror image (left-right, front-back, up-down)
Reference values: the previous pinna (measured) LSD 8.0 dB, onset 2.5 kHz, mirrors 5.7-6.1 dB; the no-pinna file
LSD 4.7 dB. In the decoder trials, a design with 3x weaker cues than the previous pinna was 8-12x worse.

Use (from code/):
  python -m pinna.responses design.sofa [other.sofa ...]       # table of the measures
  python -m pinna.responses --mesh2hrtf HRTF_x.sofa out.sofa   # Mesh2HRTF HRTF file -> 480-tap training file
Mesh2HRTF's own HRIR file is wrong when the simulated frequencies do not start at the frequency step (its
compute_hrirs assumes they do): every value lands too low (-9 % at 2 kHz for a run starting at 300 Hz). Convert the
HRTF file instead, or start simulations at the step (e.g. 100 Hz in 100 Hz steps).
"""
import argparse
import json

import h5py
import numpy as np

from . import data

SHAPE_BAND = (2000, 20000)
BANDS = [(300, 2000), (2000, 8000), (8000, 16000), (16000, 24000)]
NEAR, FAR = 6.0, 30.0  # deg: "neighbour" pairs and the minimum separation of a "far twin"


def load(path, f_min=300.0):
    """FIR SOFA file -> dict(ir, az, el, f, L (level in dB per direction and bin, f >= f_min), V unit vectors).
    f_min = 300 Hz: a simulation may start there, and a measured file's 0 Hz bin is a notch (DC removed)."""
    ir, az, el, sr = data.load_sofa(path)
    f = np.fft.rfftfreq(ir.shape[1], 1 / sr)
    L = 20 * np.log10(np.abs(np.fft.rfft(ir.astype(np.float64), axis=1)) + 1e-12)
    keep = f >= f_min
    return dict(ir=ir, az=az, el=el, f=f[keep], L=L[:, keep], V=data.unit_vec(az, el))


def shape(d, band=SHAPE_BAND):
    """Level in the band with each direction's mean removed (the directional pattern)."""
    m = (d["f"] >= band[0]) & (d["f"] <= band[1])
    S = d["L"][:, m]
    return S - S.mean(1, keepdims=True)


def rms_dist(A, B=None):
    """RMS dB difference between every row of A and every row of B."""
    B = A if B is None else B
    a2, b2 = (A ** 2).sum(1)[:, None], (B ** 2).sum(1)[None]
    return np.sqrt(np.maximum(a2 + b2 - 2 * A @ B.T, 0) / A.shape[1])


def angles(V, W=None):
    W = V if W is None else W
    return np.degrees(np.arccos(np.clip(V @ W.T, -1, 1)))


def third_octave_std(d):
    """Across-direction std of the 1/3-octave band level (energy mean in the band), per band centre."""
    fc = 1000 * 2 ** (np.arange(-10, 14) / 3)
    fc = fc[(fc / 2 ** (1 / 6) >= 300) & (fc * 2 ** (1 / 6) <= 24000)]
    P = 10 ** (d["L"] / 10)
    out = []
    for c in fc:
        m = (d["f"] >= c / 2 ** (1 / 6)) & (d["f"] < c * 2 ** (1 / 6))
        out.append(np.std(10 * np.log10(P[:, m].mean(1))) if m.sum() else np.nan)
    return fc, np.array(out)


def onset(fc, s, thr=1.0):
    """Lowest band centre from which the spread stays above thr dB."""
    above = s > thr
    for i in range(len(s)):
        if above[i:].all():
            return float(fc[i])
    return None


def mirror_dist(d, S, which):
    """Shape distance from each direction to the grid direction nearest its mirror image, and that mismatch."""
    M = d["V"].copy()
    M[:, {"left_right": 1, "front_back": 0, "up_down": 2}[which]] *= -1
    A = angles(M, d["V"])
    j = A.argmin(1)
    D = np.sqrt(((S - S[j]) ** 2).mean(1))
    self_map = j == np.arange(len(j))  # on the mirror plane: maps to itself
    return D[~self_map], A[np.arange(len(j)), j][~self_map]


def analyze(d):
    """Every measure of one file (dict from load) -> dict."""
    S = shape(d)
    D, A = rms_dist(S), angles(d["V"])
    iu = np.triu_indices(len(S), 1)
    r = {"directions": len(S)}
    sd_L = d["L"].std(0)
    r["spread_db_by_band"] = {f"{lo}-{hi}": float(sd_L[(d["f"] >= lo) & (d["f"] < hi)].mean()) for lo, hi in BANDS}
    fc, s3 = third_octave_std(d)
    r["third_octave_std_db"] = {f"{c:.0f}": float(v) for c, v in zip(fc, s3)}
    r["cue_onset_hz_1db"] = onset(fc, s3)
    for lo, hi in ((300, 24000), (2000, 20000)):
        m = (d["f"] >= lo) & (d["f"] <= hi)
        lsd = rms_dist(d["L"][:, m])[iu]
        r[f"lsd_all_pairs_{lo}_{hi}"] = [float(lsd.mean()), float(lsd.std())]
    edges = np.arange(0, 181, 5.0)
    cen, med, q1, q3 = [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (A[iu] > lo) & (A[iu] <= hi)
        if m.sum() >= 20:
            v = D[iu][m]
            cen.append((lo + hi) / 2)
            med.append(np.median(v))
            q1.append(np.percentile(v, 25))
            q3.append(np.percentile(v, 75))
    r["dist_vs_angle"] = {"deg": cen, "median": [float(x) for x in med], "q1": [float(x) for x in q1],
                          "q3": [float(x) for x in q3]}
    near = (A > 0.5) & (A <= NEAR)
    r["shape_dist_neighbours_le6deg_median"] = float(np.median(D[near])) if near.any() else None
    r["shape_dist_random_median"] = float(np.median(D[iu]))
    Df = np.where(A >= FAR, D, np.inf)
    twin = Df.argmin(1)
    tw = Df[np.arange(len(S)), twin]
    r["far_twin_db"] = {"median": float(np.median(tw)), "p5": float(np.percentile(tw, 5)), "min": float(tw.min())}
    r["far_twin_lt_1db_frac"] = float(np.mean(tw < 1.0))
    r["far_twin_angle_median_deg"] = float(np.median(A[np.arange(len(S)), twin]))
    for w in ("left_right", "front_back", "up_down"):
        Dm, Am = mirror_dist(d, S, w)
        r[f"mirror_{w}"] = {"median_db": float(np.median(Dm)), "grid_mismatch_deg_median": float(np.median(Am))}
    r["broadband_level_range_db"] = float(np.ptp(10 * np.log10((d["ir"].astype(np.float64) ** 2).sum(1))))
    # isolated spikes along frequency (a numerical-failure signature of a simulation): per bin, the median over
    # directions of |L(f) - mean of its two neighbours|, flagged where it exceeds 4x the file's 2-20 kHz median
    sp = np.median(np.abs(d["L"][:, 1:-1] - (d["L"][:, :-2] + d["L"][:, 2:]) / 2), axis=0)
    fb = d["f"][1:-1]
    ref = np.median(sp[(fb >= 2000) & (fb <= 20000)])
    r["spike_ref_db"] = float(ref)
    r["spike_bins_hz"] = [float(x) for x in fb[sp > 4 * ref]]
    return r


def table(results):
    """Markdown table of the headline measures; results: {name: analyze(...)}."""
    rows = [("directions", lambda r: f"{r['directions']}"),
            ("LSD 0.3-24 kHz, dB (mean +- sd)", lambda r: "{:.1f} +- {:.1f}".format(*r["lsd_all_pairs_300_24000"])),
            ("LSD 2-20 kHz, dB", lambda r: "{:.1f} +- {:.1f}".format(*r["lsd_all_pairs_2000_20000"])),
            ("cue onset (1/3-oct spread > 1 dB), Hz", lambda r: f"{r['cue_onset_hz_1db'] or float('nan'):.0f}"),
            *[(f"spread {b} Hz, dB", (lambda b: lambda r: f"{r['spread_db_by_band'][b]:.1f}")(b))
              for b in (f"{lo}-{hi}" for lo, hi in BANDS)],
            ("shape distance, neighbours <= 6 deg, dB", lambda r: f"{r['shape_dist_neighbours_le6deg_median'] or float('nan'):.2f}"),
            ("shape distance, random pairs, dB", lambda r: f"{r['shape_dist_random_median']:.2f}"),
            ("far twin (>= 30 deg away), median dB", lambda r: f"{r['far_twin_db']['median']:.2f}"),
            *[(f"mirror {w.replace('_', '-')}, median dB", (lambda w: lambda r: f"{r['mirror_' + w]['median_db']:.2f}")(w))
              for w in ("left_right", "front_back", "up_down")]]
    names = list(results)
    out = ["| measure | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    out += [f"| {lab} | " + " | ".join(fn(results[n]) for n in names) + " |" for lab, fn in rows]
    return "\n".join(out)


def mesh2hrtf_to_fir(hrtf_path, out_path, ntaps=480, sr=48_000, shift=42):
    """Mesh2HRTF HRTF file (GeneralTF: referenced complex pressure on an equidistant grid up to Nyquist) -> FIR
    SOFA file for training, readable by data.load_sofa. conj() for NumCalc's sign convention; 0 Hz = 1 (the
    referenced pressure); missing bins below the first simulated frequency interpolated from 1 (linear in dB and in
    phase); Nyquist made real with abs() and the result rolled by `shift` samples, as Mesh2HRTF does. Returns the
    largest round-trip error (re-FFT vs the simulated values below Nyquist)."""
    import netCDF4  # writing only
    with h5py.File(hrtf_path, "r") as fh:
        f, H, pos = fh["N"][:], fh["Data.Real"][:, 0, :] + 1j * fh["Data.Imag"][:, 0, :], fh["SourcePosition"][:]
    df = f[1] - f[0]
    grid = np.arange(0, sr / 2 + df / 2, df)
    k0 = int(round(f[0] / df))
    if not np.allclose(grid[k0:], f):
        raise ValueError("frequencies are not an equidistant grid ending at Nyquist")
    X = np.empty((len(H), len(grid)), complex)
    X[:, k0:] = np.conj(H)
    X[:, 0] = 1.0
    a = np.arange(1, k0) / k0
    X[:, 1:k0] = 10 ** (20 * np.log10(np.abs(X[:, k0]))[:, None] * a / 20) * np.exp(1j * np.angle(X[:, k0])[:, None] * a)
    X[:, -1] = np.abs(X[:, -1])
    ir = np.roll(np.fft.irfft(X, n=ntaps, axis=1), shift, axis=1)
    back = np.conj(np.fft.rfft(np.roll(ir, -shift, axis=1), axis=1))
    err = float(np.abs(back[:, k0:-1] - H[:, :-1]).max()) if 2 * (len(grid) - 1) == ntaps else float("nan")
    pos = pos.copy()
    pos[:, :2] = np.round(pos[:, :2], 4)  # stored angles carry rounding noise (e.g. -70.0000001)
    pos[:, 0] = np.mod(pos[:, 0], 360)
    D = len(ir)
    with netCDF4.Dataset(out_path, "w", format="NETCDF4") as nc:
        for k, v in {"Conventions": "SOFA", "Version": "2.1", "SOFAConventions": "SimpleFreeFieldHRIR",
                     "SOFAConventionsVersion": "1.0", "DataType": "FIR", "RoomType": "free field",
                     "Comment": f"converted from {hrtf_path.name if hasattr(hrtf_path, 'name') else hrtf_path} by "
                                "pinna.responses.mesh2hrtf_to_fir", "APIName": "netCDF4 (python)"}.items():
            nc.setncattr(k, v)
        for name, n in (("M", D), ("R", 1), ("N", ntaps), ("E", 1), ("I", 1), ("C", 3)):
            nc.createDimension(name, n)
        for name, dims, value, attrs in (
                ("ListenerPosition", ("I", "C"), [[0, 0, 0]], {"Type": "cartesian", "Units": "metre"}),
                ("ListenerUp", ("I", "C"), [[0, 0, 1]], {}),
                ("ListenerView", ("I", "C"), [[1, 0, 0]], {"Type": "cartesian", "Units": "metre"}),
                ("ReceiverPosition", ("R", "C", "I"), [[[0], [0], [0]]], {"Type": "cartesian", "Units": "metre"}),
                ("SourcePosition", ("M", "C"), pos, {"Type": "spherical", "Units": "degree, degree, metre"}),
                ("EmitterPosition", ("E", "C", "I"), [[[0], [0], [0]]], {"Type": "cartesian", "Units": "metre"}),
                ("Data.IR", ("M", "R", "N"), ir[:, None, :], {}),
                ("Data.SamplingRate", ("I",), [sr], {"Units": "hertz"}),
                ("Data.Delay", ("I", "R"), [[0]], {})):
            v = nc.createVariable(name, "f8", dims)
            v[:] = value
            for k, x in attrs.items():
                v.setncattr(k, x)
    return err


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="*", help="FIR SOFA files to compare")
    ap.add_argument("--mesh2hrtf", nargs=2, metavar=("HRTF_SOFA", "OUT_SOFA"), help="convert a Mesh2HRTF HRTF file")
    ap.add_argument("--json", help="also write every measure to this JSON file")
    a = ap.parse_args()
    if a.mesh2hrtf:
        print(f"wrote {a.mesh2hrtf[1]} (round-trip error {mesh2hrtf_to_fir(*a.mesh2hrtf):.1e})")
    if a.files:
        res = {p: analyze(load(p)) for p in a.files}
        print(table(res))
        if a.json:
            with open(a.json, "w") as fh:
                json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
