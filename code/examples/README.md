# Example clips

Short recordings of what the decoder hears, and what the released models (`../checkpoints/`) say about them.
Every clip is 1.37 s (65,536 samples), mono, 48 kHz, 16-bit.

- **Pinna clips** are rendered with this package's forward model, as in training: the source convolved with the
  measured pinna response of one direction (the previous team's anechoic measurement, `ArtificialPinnaB2_v2`),
  RMS -20 dBFS. Listen to the dry clip and then the pinna clips: the pinna's direction cue is the change of
  coloration between them (mostly above 4 kHz).
- **The sperm-whale click** is a real underwater recording, played here through the *in-air* pinna response at
  its native sample rate (a demonstration of a real transient sound, not an underwater simulation). Source: NOAA
  DCLDE 2015 workshop data (public domain), deployment DCPP01C, file `DCPP01C_DL67_121212_041115.x.flac`
  (`https://storage.googleapis.com/noaa-passive-bioacoustic/dclde/2015/audio/dclde_2015_dcpp-c_01_1_hf/audio/DCPP01C_DL67_121212_041115.x.flac`),
  2 s from 678.2 s, resampled to 48 kHz, high-passed at 1 kHz, a 1.37 s window around the loudest click,
  peak-normalized (`audio/sperm_whale_dry.wav`).
- **Dry clips** (no pinna) have no direction to find: they show what the models answer without the cue. A low
  confidence (peak class probability) is the model saying so.

```
cd code
python examples/localize.py examples/audio/*.wav     # decode any 48 kHz mono WAV of >= 1.37 s
python examples/make_examples.py                     # re-render the clips and this table (needs the SOFA file)
```

Predictions of the released room-trained models (seed 0), computed from the WAV files below:

<!-- table:start -->
| file | what | true direction | `mlp_room` | `tfnet_room` |
|---|---|---|---|---|
| `audio/pink_dry.wav` | pink noise, no pinna | none (no pinna) | az 200, el -20 (conf 0.09) | az 200, el -79 (conf 0.01) |
| `audio/pink_az000_el+00.wav` | pink noise through the pinna | az 0, el +0 | az 0, el +0 (conf 0.33, 0.0 deg off) | az 0, el +0 (conf 0.34, 0.3 deg off) |
| `audio/pink_az080_el+00.wav` | pink noise through the pinna | az 80, el +0 | az 80, el +0 (conf 0.35, 0.3 deg off) | az 80, el +1 (conf 0.33, 0.6 deg off) |
| `audio/pink_az180_el+00.wav` | pink noise through the pinna | az 180, el +0 | az 180, el -0 (conf 0.31, 0.4 deg off) | az 180, el +0 (conf 0.34, 0.3 deg off) |
| `audio/pink_az000_el+45.wav` | pink noise through the pinna | az 0, el +45 | az 0, el +46 (conf 0.29, 1.0 deg off) | az 0, el +45 (conf 0.27, 0.5 deg off) |
| `audio/pink_az000_el+00_snr0dB.wav` | pink noise through the pinna, white sensor noise at 0 dB SNR | az 0, el +0 | az 0, el -1 (conf 0.33, 0.8 deg off) | az 0, el -2 (conf 0.29, 2.3 deg off) |
| `audio/sperm_whale_dry.wav` | sperm-whale click, no pinna | none (no pinna) | az 138, el -80 (conf 0.04) | az 171, el -74 (conf 0.08) |
| `audio/sperm_whale_az220_el+15.wav` | sperm-whale click through the pinna | az 220, el +15 | az 359, el -56 (conf 0.18, 128.4 deg off) | az 240, el +7 (conf 0.04, 21.2 deg off) |
<!-- table:end -->

The pinna clips of pink noise decode to within about 2 deg, also at 0 dB SNR. The sperm-whale click does not:
the released models are trained in air on six synthetic source types, and in this window one short click sits in
1.37 s of ocean background, which carries the window's spectrum. Both models signal it with a low confidence.
Real underwater sounds need training on such sounds (and decoders that weight the event over its background);
that work is not in this release.

Error is the great-circle angle between the true and the predicted direction. The released models' test results
and their no-pinna controls are in `../README.md` (Released models).
