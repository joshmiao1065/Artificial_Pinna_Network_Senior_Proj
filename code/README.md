# Direction decoder for the artificial pinna

A single microphone inside a 3D-printed asymmetric pinna: the pinna filters each sound differently depending on its
direction, and a small neural network reads the direction back from the spectrum at the microphone. Everything (data,
preprocessing, training, evaluation) runs from one notebook, **`pinna_decoder.ipynb`**, which calls the modules in
`pinna/`. The committed notebook includes its outputs, so the results can be read on GitHub without running anything.

## Quick start
1. Python 3.12 environment: `python -m venv .venv`, activate it, then install as described in `requirements.txt`
   (torch first, matching your GPU or CPU).
2. Get the measured pinna responses (the SOFA file `ArtificialPinnaB2_v2`; it is not in the repository, ask Josh)
   and, for the control, the same microphone measured without the pinna (`NoPinna.sofa`). Copy
   `local_paths.example.json` to `local_paths.json` (untracked) and put the paths in it (`sofa`, `sofa_nopinna`), or
   set the environment variables `PINNA_SOFA` and `PINNA_SOFA_NOPINNA`. Without `sofa_nopinna` the control is
   skipped.
3. Open `pinna_decoder.ipynb` from this folder and run all cells. With a GPU it takes about 8 minutes (measured on one
   slice of an RTX PRO 6000); on a CPU, training is much slower. Set `QUICK = True` to run only the core test. Outputs go to `runs/<protocol>_s<seed>/`
   (untracked).

## Layout
| Path | What |
|---|---|
| `pinna_decoder.ipynb` | The pipeline: parameters, data, preprocessing, model, training, evaluation, the no-pinna control, summary |
| `pinna/config.py` | Paths (SOFA file, `runs/`), device, constants (48 kHz, 1.37 s window, source types) |
| `pinna/data.py` | Load a SOFA file; unit vectors; direction splits (`seen`, `unseen_el`, `unseen_az`); groups of identical responses |
| `pinna/simulate.py` | The 6 source types and the forward model (source * pinna response, level, gain, sensor noise) |
| `pinna/rooms.py` | Pinna-aware rooms for training (image-source reflections, each filtered by the pinna response of its arrival direction, plus a diffuse tail) and a room test |
| `pinna/features.py` | Input features: frequency-differenced Welch spectrum, 2-20 kHz (191 numbers) |
| `pinna/model.py` | The MLP classifier, soft-label loss, decoder, save and load |
| `pinna/train.py` | Training with a fixed validation set, early stopping and best-checkpoint selection |
| `pinna/evaluate.py` | The test battery (73 conditions on `seen`), its metrics, and the anchors (identification floor, chance) |
| `pinna/plots.py`, `pinna/report.py` | Figures; tables and saved run outputs |
| `pinna/responses.py` | Compare pinna designs from their responses alone (no training) and convert Mesh2HRTF output into a training file |
| `reference_results.json` | Earlier results of the same test battery (this design over 3 seeds; the previous team's CNN) |

## The pipeline
- **Data.** 632 measured directions (18 azimuths every 20 deg x 35 elevations every 5 deg, plus the poles).
  Microphone signals are simulated: a source (white, pink or band noise, harmonic, noise bursts, click trains) is
  convolved with the response of its direction, normalized, given a random gain of ±3 dB, and sensor noise is added
  (SNR 10-40 dB).
- **Features.** Welch power spectrum over the 1.37 s window, 2-20 kHz, log, mean removed, differenced along
  frequency. Loudness and smooth source slopes drop out; the pinna's peaks and notches remain.
- **Model.** LayerNorm -> 256 -> 256 (GELU) -> one output per training direction, trained with soft labels
  (neighbouring directions share the target) and decoded as a probability-weighted mean near the peak, so it can
  answer between grid points. 278 k parameters, 0.28 M multiply-accumulates per window.
- **Training, validation, test.** Training draws new examples every step (or a fixed set: `TrainConfig.train_pool`).
  A fixed validation set (own seed) gives the curves, early stopping and the kept checkpoint. The test battery uses
  other seeds and is never used for a choice.
- **Window length (for real time).** The default analysis window is 1.37 s (65,536 samples). `TrainConfig` can train
  for shorter windows (powers of 2): `window=n` (one length) or `windows=(...)` (one model for several lengths, one
  length per step); `stream=69632` cuts every window from the end of an ongoing sound instead of switching the source
  on at the first sample; `min_active_db=-20` redraws windows that fall in a gap between bursts or clicks; `nfft`
  sets the STFT size of the features (512 default; 256 halves the features to 95). Score a model at its window with
  `evaluate.run_battery(..., window=n)` and `train.predictor(model, V_cls, nfft)`.
- **Rooms.** `TrainConfig(room_fraction=0.5)` renders half of the training and validation examples in a random
  shoebox room (3-10 m, RT60 0.15-1.2 s, source 0.5-4 m away): every reflection up to third order reaches the pinna
  from its own direction and is filtered by that direction's response, so the model learns what a room does to the
  cue. Reflections use only the training directions' responses. The label stays the direct-path direction. Pass the
  unit vectors to `make_validation_set(..., V)` (the notebook does). `rooms.room_test(predict, ir, az, el, train_idx,
  test_idx)` scores a model in rooms from this generator (other seed); the battery's own room conditions use a
  different generator. Not modelled: frequency-dependent absorption, air absorption, moving sources.
- **Comparing pinna designs.** `python -m pinna.responses a.sofa b.sofa` (from `code/`) prints how different the
  directions of each design are, without training: log-spectral distance between directions, the frequency where the
  directional cue starts, neighbour and "far twin" distances (directions a decoder will confuse) and mirror
  symmetries. `python -m pinna.responses --mesh2hrtf HRTF_x.sofa out.sofa` turns a Mesh2HRTF HRTF file into a 480-tap
  training file (Mesh2HRTF's own HRIR file is wrong when the simulation does not start at the frequency step).
- **Control without the pinna.** Every result is compared with the same recipe trained on the microphone measured
  without the pinna; the gap is what the pinna adds. That file holds only 72 distinct responses (per elevation one
  for azimuths 20-180 and one for 0 and 200-340), so even a perfect decoder errs by 28.2 deg on average
  (`evaluate.identification_floor`); held-out azimuth columns are not meaningful on it.
- **Test battery.** Every condition has a fixed CPU seed, so test waves are identical on any machine and for every
  model. Groups: core (6 source types), octave bands, low/high-pass, brick-wall cut-off, SNR, level, window length,
  spectral tilt, random EQ, diffuse reverb, a floor reflection, a perturbed pinna response, a frequency-shifted pinna.
  Metrics: great-circle error (mean, median, P95, % within 5 / 10 deg, gross errors), the previous paper's metrics
  (Az-MAE, El-MAE, bucket accuracies), mirror confusions, error by elevation, confidence.

## Results so far (reference runs, `reference_results.json`; mean ± sd over seeds)
| Test | This MLP (3 seeds) | Previous team's CNN |
|---|---|---|
| Core, seen directions, 30 dB | 2.80 ± 0.05 deg | 25.1 ± 0.7 deg (3 seeds) |
| Held-out elevations (5 deg from training) | 5.38 ± 0.09 deg | 31.4 deg (1 seed) |
| Held-out azimuth columns (20 deg from training) | 42.6 ± 1.4 deg | 49.2 deg (1 seed) |
| Core, seen directions, **without the pinna** (control) | 36.1 ± 0.8 deg (best possible: 28.2) | 50.8 ± 2.6 deg (3 seeds) |
| Held-out elevations, **without the pinna** | 35.1 ± 0.5 deg (elevation error 3.6 deg) | 53.6 deg (1 seed) |
| Compute per window, one CPU thread | 0.9 ms, 0.28 MMAC | 52 ms, 1,559 MMAC |
| Diffuse reverb, DRR 0 dB: default recipe / room training (`room_fraction=0.5`, 12,000 steps, 1 seed) | 34.5 / 15.8 deg (core 2.8 / 3.0) | 62 deg (default) |

The CNN was retrained with the previous team's own recipe, which used white, pink and band noise only. On white and
pink noise it scores 3.2 deg (MLP 0.8) and on band noise 21 deg (MLP 8.2), so much of the gap comes from the source
types it never saw (harmonic 59 deg, click trains 53 deg). Open problems: rooms (reverb and
reflections degrade every anechoically trained model sharply; room training removes about half of it at a small
cost on anechoic sound, see the table) and directions between the 20 deg azimuth columns (the grid is too coarse
to learn them). All sources are synthetic so far. **The control shows that elevation is learnable without the pinna in
this data** (the MLP's elevation error without the pinna is 2.6 deg on seen and 3.6 deg on held-out elevations, vs 2.0
and 3.5 with it): the bare microphone's responses change with elevation through fine spectral structure that a 2 %
frequency shift destroys, most likely from the measurement setup. What the pinna demonstrably adds here is azimuth
(error 58 -> 2 deg) and a confidence that flags errors.

## Working on it
- Compare designs over 3 or more seeds, on the same test battery, and make choices on the validation set, never on
  the tests.
- Keep reusable code in `pinna/` and the notebook thin. Do not commit `runs/`, data, SOFA files or weights.
