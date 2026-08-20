# Model Card: synthetic-health-v1

## Purpose

Validate feature extraction, TensorFlow training, LiteRT conversion, edge inference, messaging, and storage as one reproducible software path.

## Inputs and outputs

The model accepts eight normalized window features in the exact order recorded in `models/model_metadata.json`. Sensor channels use the recorded EWMA preprocessing configuration before feature extraction. The model outputs probabilities for `healthy`, `warning`, and `critical`.

## Training data

The training script generates 500 windows per class from deterministic Gaussian operating regimes. Each window contains 32 simulated readings. The seed is 2026; 80% of each class is used for training and 20% for testing.

## Recorded evaluation

The committed LiteRT artifact correctly classified all 300 held-out synthetic windows. Each class had 100 test examples and 100% recall. The result is expected because the synthetic regimes are deliberately separated.

## Limitations

The dataset contains no physical sensor noise, mounting variation, load transients, environmental changes, sensor drift, machine-to-machine variation, or true failure progression. The evaluation cannot support claims about predictive lead time, false-alarm rate, real equipment accuracy, or production readiness.

## Reproducibility

`training/train_model.py` regenerates the model, metadata, evaluation, and SHA-256 digest. Framework version changes may produce a byte-different model even with the same seed; review the new evaluation before committing it.
