# Artificial Pinna Network (Senior Project)

Neural decoding and real-time deployment for monaural sound source localization with an artificial pinna: a single microphone inside a passive structure whose direction-dependent filtering lets a neural network estimate the direction of arrival.

Cooper Union ECE Senior Project, 2026-2027.

**Start here:** [`code/`](code/) holds the direction decoder: one notebook (`code/pinna_decoder.ipynb`) for data, preprocessing, training and evaluation, the `pinna` modules it calls, and the results so far.

| What | Where |
|---|---|
| The pipeline, with its outputs | [`code/pinna_decoder.ipynb`](code/pinna_decoder.ipynb) |
| Two trained decoders (a small MLP and a time-frequency transformer), each with its no-pinna control | [`code/checkpoints/`](code/checkpoints/), usage in [`code/README.md`](code/README.md#released-models) |
| Listen: example clips through the pinna, and what the models say about them | [`code/examples/`](code/examples/) |
| Results, open problems | [`code/README.md`](code/README.md) |

**Results in one line** (simulated from anechoic measurements of the pinna, 632 directions; mean great-circle error over 3 seeds): the MLP decoder reaches 2.9 deg and the transformer 1.4 deg on new sounds at the measured directions, against 35-36 deg for the same recipes trained on the microphone without the pinna (1-3 seeds) (best possible without it: 28.2 deg; chance: 90 deg). What the pinna adds is mostly azimuth and a confidence that flags errors. Real rooms, real sources and real recordings through the pinna remain to be tested.
