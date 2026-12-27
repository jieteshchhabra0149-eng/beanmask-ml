# BeanMask: agricultural classification with unavailable measurements

**AI-assisted educational portfolio project for Jietesh Chhabra.** Substantial AI assistance was used for implementation, benchmarking, tests and documentation. Neither independent personal authorship nor upstream contribution is claimed.

## What this project investigates

A classifier may have to handle incomplete sensor-derived features. BeanMask learns to classify seven dry-bean varieties from the 16 numerical morphometric features supplied by UCI. It uses training-only standardization, mean imputation, and a missing-feature indicator for each input. A small two-layer ReLU MLP learns from clean and artificially incomplete rows; compare it with a baseline logistic regression and identical MLP trained on clean features.

This classifies precomputed shape measurements, **not photographs**; no computer vision segmentation or field deployment is claimed.

![Measured benchmark](benchmark.svg)

## Measured held-out results

After removing 68 exact duplicate-feature rows (no conflicting labels), 13,543 rows remain. Split: 9,480 train, 2,031 validation, and 2,032 held-out test. A predeclared procedure selects the model by mean validation macro-F1 across clean, three random missingness rates, and a four-feature shape-factor block. The masked MLP wins with **92.28%** validation macro-F1 across those conditions (clean MLP 77.65%, logistic 76.01%). Selection and weights frozen before scoring test.

| Condition | Logistic accuracy / macro-F1 | Clean MLP accuracy / macro-F1 | Masked MLP accuracy / macro-F1 |
|---|---:|---:|---:|
| Clean | 92.03 / 93.18% | 92.77 / 93.99% | 92.42 / 93.57% |
| 10% random missing | 87.60 / 88.74% | 88.52 / 89.36% | 91.78 / 92.97% |
| 30% random missing | 75.23 / 77.12% | 76.12 / 77.58% | 90.34 / 91.57% |
| 50% random missing | 60.09 / 62.80% | 61.01 / 63.38% | 88.37 / 89.32% |
| Four shape factors missing | 55.12 / 56.40% | 60.93 / 60.85% | 92.13 / 93.25% |

Values are percentages; random missingness scores average over the three predeclared seeds (11, 23, 37). A 50% missingness rate means independently masking each feature with probability 0.5, not exactly eight missing features in every row. All models see the exact same test masks. The block removes the final four shape-factor fields. Because shape features are derived and correlated, remaining measurements may contain overlapping information; the measured robustness is specific to these scenarios.

The strongest result is 27.36 percentage-point accuracy improvement over the clean MLP under 50% masking, with a 0.35-point decrease on clean inputs. Both MLPs reached the fixed 90-iteration limit with convergence warnings; this is a fixed-budget benchmark, not a claim of convergence. The masked model uses five copies of the training set (clean + four corruptions) and more optimization steps; performance differences cannot be attributed solely to data augmentation at equal compute.

Export: **4,423 trainable weights/biases, 36,598 bytes**, compressed NumPy NPZ. NumPy vs scikit-learn probability parity on validation clean and missingness conditions: **0.0 maximum absolute error** in this run. Six original unit tests passed (duplicate handling, masking, scaling, invalid inputs, export probabilities and release metrics). The subsequent inference-contract review added eight tests and reran all fourteen with Python warnings treated as errors. Model weights and benchmark outputs were not changed. See INFERENCE_REVIEW.md.

## Reproduce

Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0 tested.

```bash
python -m pip install -r requirements.txt
python train.py --output-dir runs/replication-01
python -W error -m unittest -v test_model.py test_inference_contract.py test_named_features.py
python inference.py example_synthetic_input.json
```

Training requires a fresh output directory (the bundled metrics and checkpoint are never overwritten). Use a new run name for each repetition. Run the included synthetic inference and offline unit tests first; the training command is only for reproducing the fixed protocol, not tuning the held-out split. The training script downloads only the official dataset archive, checks SHA-256, reads its ARFF file, and fits locally on CPU. The data are not included in this ZIP. The example JSON is a **synthetic input generated from training means** with the four shape factors unavailable, not a real labeled example and not a performance demonstration.

Local inference uses only NumPy plus the bundled `model.npz`; no pickle, network, or executable model code from outside the package. Features can be specified as a length-16 JSON list, a batch of lists, a named JSON object (recommended), or a batch of named objects. Use JSON `null` (Python/NumPy NaN) to denote unavailable measurements. Named objects must contain each of the 16 exact feature keys once; explicit `null` marks unavailable measurements, while omitted or unknown keys and duplicate JSON keys are errors. Key order is irrelevant. Never mix named and positional rows in a batch. The API also accepts Python mappings. Positional lists remain supported, but their order cannot be verified automatically. Values must be numerical and in the original source feature units and ordering. Output is a probability vector in alphabetical class order and predicted class. By default the CLI and prediction API reject all-missing rows (including within batches), text, booleans, infinities, and incompatible model artifacts. Python/NumPy NaN or JSON null denotes missingness; nonstandard JSON NaN is rejected. This is an input-availability check, not a confidence-based abstention or a full physical validity check. Numerically finite but physically impossible or wrong-unit measurements can still yield meaningless guesses. The benchmark retains an explicitly opted-in all-missing preprocessing path to preserve its original frozen measurement protocol.

**Feature order** (exact source spelling): Area, Perimeter, MajorAxisLength, MinorAxisLength, AspectRation, Eccentricity, ConvexArea, EquivDiameter, Extent, Solidity, roundness, Compactness, ShapeFactor1–4.

To convert the bundled synthetic example into named form, without modifying the example file:

```bash
python -c 'import json; from inference import FEATURES; print(json.dumps(dict(zip(FEATURES, json.load(open("example_synthetic_input.json"))))))' > named_input.json
python inference.py named_input.json
```

The name-based input guard checks structure, not units or physical validity; remember the exact source spelling `AspectRation`.

Frozen example output remains byte-for-byte unchanged. Cross-runtime probability comparisons use `rtol=5e-15, atol=5e-16` (hosted CI previously observed maximum absolute error `2.22e-16` and maximum relative error `1.74e-15`). Labels and same-runtime named/positional predictions must still match exactly. The tight numerical tolerance allows only floating-point rounding differences; it does not revise benchmark results.

**Label order:** BARBUNYA, BOMBAY, CALI, DERMASON, HOROZ, SEKER, SIRA.

## Source and data license

Dry Bean [Dataset] (2020), UCI Machine Learning Repository. https://doi.org/10.24432/C50S4B. Dataset overview: https://archive.ics.uci.edu/dataset/602/dry+bean+dataset. Associated original paper: M. Koklu and I. A. Özkan, Multiclass classification of dry beans using computer vision and machine learning techniques (Computers and Electronics in Agriculture, 2020). UCI identifies the dataset as CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. Derived processing in this benchmark: exact duplicate filtering, training-only standardization, imputation, missingness-mask concatenation, and synthetic masking. The MIT license applies to the original project source code, tests, and project-authored documentation only; it does not relicense the source dataset or third-party dependencies. The included numeric checkpoint is derived from the cited dataset and is provided as a frozen educational benchmark artifact; no separate model license is asserted. No raw records or source archive distributed.

## Limitations

- Sample-level random holdout from a single historical dataset; no field, farm, lot, cultivar-source, camera or time metadata to guarantee independent external groups. Exact duplicates removed, but near duplicates and correlated acquisition conditions may remain.
- Artificial independent masks and one deterministic feature-family block do not reproduce every real sensor fault, nonrandom missingness mechanism, or different measurement pipeline. No camera-domain or cultivar-out-of-distribution evaluation.
- Softmax outputs are not calibrated probabilities of correctness. No confidence guarantee, drift detector, calibrated abstention or deployment safety gate. The zero-observation check does not determine whether a partial observation is adequate. Never use as crop certification, food safety, sorting-control, regulatory or high-stakes decision system.
- More data and optimizer steps under augmentation confound the comparison. A later controlled compute-matched experiment and external batch-level holdout would improve the evidence.
- All results are from this fixed split. Test results must not be used to tune this model.

See `PROTOCOL.md`, `metrics.json` (including per-seed scores and confusion matrices), `RUN_RESULTS.txt`, `TEST_RESULTS.txt`, and `EXAMPLE_OUTPUT.json` for complete evidence.
