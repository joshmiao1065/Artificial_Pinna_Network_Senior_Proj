# Direction decoder for the artificial pinna

A single microphone inside a 3D-printed asymmetric pinna: the pinna filters each sound differently depending on its
direction, and a neural network reads the direction back from the spectrum at the microphone. Everything (data,
preprocessing, training, evaluation) runs from one notebook, **`pinna_decoder.ipynb`**, which calls the modules in
`pinna/`. The committed notebook includes its outputs, so the results can be read on GitHub without running anything.
Two trained decoders, a small MLP and a time-frequency transformer, are in **`checkpoints/`** and can be used
without training (see [Released models](#released-models)).

## Quick start
1. Python 3.12 environment: `python -m venv .venv`, activate it, then install as described in `requirements.txt`
   (torch first, matching your GPU or CPU).
2. Get the measured pinna responses (the SOFA file `ArtificialPinnaB2_v2`; it is not in the repository, ask Josh)
   and, for the control, the same microphone measured without the pinna (`NoPinna.sofa`). Copy
   `local_paths.example.json` to `local_paths.json` (untracked) and put the paths in it (`sofa`, `sofa_nopinna`), or
   set the environment variables `PINNA_SOFA` and `PINNA_SOFA_NOPINNA`. Without `sofa_nopinna` the control is
   skipped.
3. Open `pinna_decoder.ipynb` from this folder and run all cells. With a GPU it takes about 30 minutes
   (measured on one 1g.24gb slice of an RTX PRO 6000); on a CPU, training is much slower. Set `QUICK = True` to run
   only the core test. Outputs go to `runs/<protocol>_s<seed>/` (untracked).
4. To localize with a released model (no SOFA file needed), from this folder:
   ```python
   from pinna import checkpoints
   predict, meta = checkpoints.predictor("mlp_room")   # or "tfnet_room"
   v, conf = predict(waves)          # waves: (B, 65536) torch tensor at 48 kHz (1.37 s windows)
   az, el = checkpoints.to_az_el(v)  # degrees
   ```
   Or from the command line: `python examples/localize.py my_clip.wav` (mono, 48 kHz, at least 1.37 s). Example
   clips with their true directions and the models' answers: [`examples/`](examples/).

## Layout
| Path | What |
|---|---|
| `pinna_decoder.ipynb` | The pipeline: parameters, data, preprocessing, model, training, evaluation, the no-pinna control, the released models, summary |
| `pinna/config.py` | Paths (SOFA file, `runs/`), device, constants (48 kHz, 1.37 s window, source types) |
| `pinna/data.py` | Load a SOFA file; unit vectors; direction splits (`seen`, `unseen_el`, `unseen_az`); groups of identical responses |
| `pinna/simulate.py` | The 6 source types and the forward model (source * pinna response, level, gain, sensor noise) |
| `pinna/rooms.py` | Pinna-aware rooms for training (image-source reflections, each filtered by the pinna response of its arrival direction, plus a diffuse tail) and a room test |
| `pinna/features.py` | The MLP's input: frequency-differenced Welch spectrum, 2-20 kHz (191 numbers) |
| `pinna/model.py` | The MLP classifier, soft-label loss, decoder, save and load |
| `pinna/train.py` | Training the MLP with a fixed validation set, early stopping and best-checkpoint selection |
| `pinna/tfnet.py` | The transformer decoder: its log-spectrogram input, the network, its training loop and predictor |
| `pinna/checkpoints.py` | Load a released model from `checkpoints/` and localize with it; export a model as a release file |
| `pinna/evaluate.py` | The test battery (73 conditions on `seen`), its metrics, and the anchors (identification floor, chance) |
| `pinna/plots.py`, `pinna/report.py` | Figures; tables and saved run outputs |
| `pinna/responses.py` | Compare pinna designs from their responses alone (no training) and convert Mesh2HRTF output into a training file |
| `checkpoints/` | Released models: room-trained MLP and transformer, each with its no-pinna control |
| `examples/` | Example clips (`audio/`: pink noise and a real sperm-whale click, dry and through the pinna) with the released models' predictions; `localize.py` decodes any 48 kHz WAV, `make_examples.py` re-renders the clips |
| `reference_results.json` | Earlier results of the same tests (3 seeds each): the MLP with the anechoic and the room recipe, the transformer, the previous team's CNN |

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
- **Rooms (the notebook's default recipe).** `TrainConfig(steps=12000, room_fraction=0.5, preroll=4096)` renders
  half of the training and validation examples in a random shoebox room (3-10 m, RT60 0.15-1.2 s, source 0.5-4 m
  away): every reflection up to third order reaches the pinna from its own direction and is filtered by that
  direction's response, so the model learns what a room does to the cue. Reflections use only the training
  directions' responses. The label stays the direct-path direction. `TrainConfig()` alone is the anechoic recipe
  (3,000 steps). `rooms.room_test(predict, ir, az, el, train_idx, test_idx)` scores a model in rooms from this
  generator (other seed); the battery's own reverb and reflection conditions use a different generator. Not
  modelled: frequency-dependent absorption, air absorption, moving sources.
- **Window length (for real time).** The default analysis window is 1.37 s (65,536 samples). `TrainConfig` can train
  for shorter windows (powers of 2): `window=n` (one length) or `windows=(...)` (one model for several lengths, one
  length per step); `stream=69632` cuts every window from the end of an ongoing sound instead of switching the source
  on at the first sample; `min_active_db=-20` redraws windows that fall in a gap between bursts or clicks; `nfft`
  sets the STFT size of the features (512 default; 256 halves the features to 95). Score a model at its window with
  `evaluate.run_battery(..., window=n)` and `train.predictor(model, V_cls, nfft)`.
- **The transformer (`pinna.tfnet`).** A dual-path time-frequency transformer on the log spectrogram (FFT 256 / hop
  128, 128 bins 0.19-24 kHz): a convolutional stem, 4 blocks of attention across the frequency bins of each frame and
  across the frames of each bin, attention pooling over time, and the frequency axis kept into the output layer.
  Same output, loss and decoder as the MLP; 5.0 M parameters, 8.4 G multiply-accumulates per window.
  `tfnet.fit(ir, V, train_idx, tfnet.TFNetConfig())` trains it with the room recipe (20,000 steps of 32 examples,
  about 4 h on one GPU slice); `tfnet.predictor(net, V_cls)` wraps it like `train.predictor`.
- **Comparing pinna designs.** `python -m pinna.responses a.sofa b.sofa` (from `code/`) prints how different the
  directions of each design are, without training: log-spectral distance between directions, the frequency where the
  directional cue starts, neighbour and "far twin" distances (directions a decoder will confuse) and mirror
  symmetries. `python -m pinna.responses --mesh2hrtf HRTF_x.sofa out.sofa` turns a Mesh2HRTF HRTF file into a 480-tap
  training file (Mesh2HRTF's own HRIR file is wrong when the simulation does not start at the frequency step).
- **Control without the pinna.** Every result is compared with the same recipe trained on the microphone measured
  without the pinna; the gap is what the pinna adds. The control only has to show whether a model can use cues other
  than the pinna, so it gets the same data and inputs with a short budget (3,000 steps in the notebook). That file
  holds only 72 distinct responses (per elevation one for azimuths 20-180 and one for 0 and 200-340), so even a
  perfect decoder errs by 28.2 deg on average (`evaluate.identification_floor`); held-out azimuth columns are not
  meaningful on it.
- **Test battery.** Every condition has a fixed CPU seed, so test waves are identical on any machine and for every
  model. Groups: core (6 source types), octave bands, low/high-pass, brick-wall cut-off, SNR, level, window length,
  spectral tilt, random EQ, diffuse reverb, a floor reflection, a perturbed pinna response, a frequency-shifted pinna.
  Metrics: great-circle error (mean, median, P95, % within 5 / 10 deg, gross errors), the previous paper's metrics
  (Az-MAE, El-MAE, bucket accuracies), mirror confusions, error by elevation, confidence.

## Released models
`checkpoints/*.pt` (load with `pinna.checkpoints`; each file also holds its classes, recipe, training history, test
results and cost). All were trained on every measured direction (`seen`, seed 0) with the room recipe. The
`_nopinna` files are the controls: the same recipe on the microphone without the pinna. Numbers: mean great-circle
error in degrees on the tests of this repository (seed 0, as stored in the files; the notebook re-scores them).

| Model | Core test | Rooms (`room_test`) | Diffuse reverb, DRR 0 dB | Octave of noise at 2 / 4 kHz | Parameters | Compute per window | One CPU thread |
|---|---|---|---|---|---|---|---|
| `mlp_room` | 2.91 | 25.2 | 15.8 | 4.7 / 5.2 | 0.28 M | 0.28 MMAC | 0.8 ms |
| `mlp_room_nopinna` (control) | 35.2 | 49.4 | 51.5 | 39.2 / 35.3 | | | |
| `tfnet_room` | 1.38 | 14.3 | 6.6 | 58.6 / 44.6 | 5.0 M | 8.4 GMAC | 1.1 s |
| `tfnet_room_nopinna` (control) | 36.2 | 45.9 | 42.5 | 36.3 / 35.0 | | | |

Without the pinna a perfect decoder errs by 28.2 deg (the control file's floor); chance is 90 deg. The transformer is
the better decoder on broadband sound and in rooms, but it fails on sound confined to one octave below 8 kHz, where
the MLP does not, and it costs about 30,000 times the MLP's compute (latency measured on the training server, not on
the target hardware).

## Results so far (`reference_results.json`; mean ± sd over 3 seeds unless noted)
| Test | MLP, room recipe | MLP, anechoic recipe | tfnet, room recipe | Previous team's CNN |
|---|---|---|---|---|
| Core, seen directions, 30 dB | 2.88 ± 0.03 deg | 2.80 ± 0.05 deg | 1.36 ± 0.04 deg | 25.1 ± 0.7 deg |
| Held-out elevations (5 deg from training) | 5.53 deg (1 seed) | 5.38 ± 0.09 deg | 3.01 deg (1 seed) | 31.4 deg (1 seed) |
| Held-out azimuth columns (20 deg from training) | | 42.6 ± 1.4 deg | | 49.2 deg (1 seed) |
| Image-source rooms (`rooms.room_test`) | 25.1 ± 0.1 deg | 62 deg (1 seed) | 14.1 ± 0.4 deg | |
| Diffuse reverb, DRR 0 dB | 15.7 ± 0.1 deg | 34.4 ± 0.3 deg | 6.6 ± 0.1 deg | 61.7 ± 0.5 deg |
| Octave of noise at 2 kHz | 5.4 ± 0.6 deg | 2.3 ± 0.2 deg | 58.7 ± 5.9 deg | 79 ± 11 deg |
| Core, seen directions, **without the pinna** (control; best possible 28.2) | 35.2 deg (1 seed) | 36.1 ± 0.8 deg | 36.2 deg (1 seed) | 50.8 ± 2.6 deg |
| Compute per window, one CPU thread | 0.9 ms, 0.28 MMAC | 0.9 ms, 0.28 MMAC | 1.1 s, 8.4 GMAC | 52 ms, 1,559 MMAC |

The CNN was retrained with the previous team's own recipe, which used white, pink and band noise only. On white and
pink noise it scores 3.2 deg (MLP 0.8) and on band noise 21 deg (MLP 8.2), so much of the gap comes from the source
types it never saw (harmonic 59 deg, click trains 53 deg). Open problems: real rooms and real sources (everything
here is simulated from anechoic measurements), sound confined to low frequencies for the transformer, and
directions between the 20 deg azimuth columns (the grid is too coarse to learn them). **The control shows that
elevation is learnable without the pinna in this data** (the anechoic MLP's elevation error without the pinna is
2.6 deg on seen and 3.6 deg on held-out elevations, vs 2.0 and 3.5 with it): the bare microphone's responses change
with elevation through fine spectral structure that a 2 % frequency shift destroys, most likely from the measurement
setup. What the pinna demonstrably adds here is azimuth (error 58 -> 2 deg) and a confidence that flags errors.

## Working on it
- Compare designs over 3 or more seeds, on the same test battery, and make choices on the validation set, never on
  the tests.
- Keep reusable code in `pinna/` and the notebook thin. Do not commit `runs/`, data or SOFA files; weights only as
  release files in `checkpoints/` (`checkpoints.export`), each with its no-pinna control. Audio only as the
  example clips in `examples/audio/` (written by `examples/make_examples.py`).
