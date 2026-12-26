# BeanMask inference-contract review — Dec 25, 2026

Historical AI-assisted inference follow-on for Jietesh Chhabra, originally prepared privately; included for reproducibility.

## Reproduced before changes

Only synthetic inputs and the existing training means were used. On the original inference API:

| Input | Original behavior |
|---|---|
| 16 JSON null values | Predicted SEKER; maximum softmax 0.2792347170 |
| Training means converted to text strings | Predicted SIRA; maximum softmax 0.97055743995 |
| 16 Python booleans, all True | Predicted DERMASON; maximum softmax 1.0 |
| First training-mean feature replaced by literal string "nan" | Predicted SIRA; maximum softmax 0.99689809160 |

These are observed software-contract defects, **not** accuracy, calibration, or validity evidence. In particular, a softmax of 1 is not proof of a correct class.

## Change

- Strictly accept real numbers and explicit missing markers only; preserve mixed Python-list element types before conversion. Reject booleans, strings, complex values, infinity, ragged/incorrect shapes.
- Reject an all-missing row by default, with row index in the error. Reject an entire batch rather than silently returning a label for a row without observations. No arbitrary missingness or confidence threshold was selected.
- Preserve the original benchmark's mathematical preprocessing and validation parity on seeded masks through the explicit benchmark-only `allow_all_missing=True` flag in train.py. Do not use it in application-facing inference. No training or holdout re-evaluation was performed.
- Verify the trusted local NPZ artifact's expected keys, feature and class order, layer count and dimensions, numeric finite arrays and positive scale. The schema supports both original benchmark model architectures (logistic and MLP). It does not verify artifact provenance or defend against a maliciously constructed archive; do not load untrusted external NPZ files.
- Predict labels and probabilities from a single artifact snapshot; prevent disagreement when a model file changes between reads. CLI rejects malformed input with exit code 2, no partial prediction/traced stack, and preserves the previous output on the provided synthetic example.
- Nonfinite intermediate activations produce a clean error instead of a plausible class.

## Verification

`python -W error -m unittest -v test_model.py test_inference_contract.py`: 14 tests passed, 6 original plus 8 new contract test methods. Tests include malformed model fixtures (13 variants), actual subprocess CLI (valid example plus 3 invalid cases), mixed batch all-missing, synthetic forward parity (exact), rejection of nonnumerical features, overflow and single-model-read checks. See INFERENCE_TEST_RESULTS.txt (actual output). Original model, metrics, benchmark SVG, example files, protocol, historical training logs and original test file are byte-for-byte unchanged.

This is a narrow inference improvement, not a new ML benchmark. No new accuracy/field-safety claims, calibrated probabilities, robustness to real deployment, validation data, or external holdout.
