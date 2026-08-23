# External EEG encoder

The task-specific EEG encoder implementation is not included in this public release.

Training and evaluation require a compatible external implementation at `shared/model/EEGEncoder.py`. The module must export an `EEGEncoder` class that accepts the parameters stored in each task manifest and implements `forward_features(eeg)`, returning sequential EEG tokens and a global EEG feature.

The released checkpoint files contain parameters only and do not contain the Python model definition.
