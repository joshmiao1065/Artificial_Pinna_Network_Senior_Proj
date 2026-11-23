"""Monaural direction-of-arrival decoder for the artificial pinna.

Modules, in pipeline order:
  config     paths, device, constants
  data       measured pinna responses (SOFA), direction grid, train/test direction splits
  simulate   source signals and the forward model (source -> pinna -> microphone)
  rooms      pinna-aware image-source rooms for training (TrainConfig.room_fraction) and a room test
  features   input features (frequency-differenced Welch spectrum, 2-20 kHz)
  model      the MLP classifier; the soft-label loss and decoder both decoders use
  train      training with a fixed validation set, early stopping and best-checkpoint selection
  tfnet      the transformer decoder (dual-path time-frequency attention): input, network, training, predictor
  checkpoints  released models in code/checkpoints/: load and localize without the SOFA file; export
  evaluate   the test battery (conditions) and metrics
  plots      figures used by the notebook
  report     tables and saved run outputs
  responses  compare pinna designs by their responses (no training); convert Mesh2HRTF output
"""
