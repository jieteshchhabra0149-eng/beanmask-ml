"""Offline inference using precomputed UCI Dry Bean measurements (16 features)."""
from pathlib import Path
from collections.abc import Mapping
from numbers import Real
from zipfile import BadZipFile
import numpy as np

DEFAULT_MODEL = Path(__file__).with_name("model.npz")
FEATURES = (
    "Area", "Perimeter", "MajorAxisLength", "MinorAxisLength", "AspectRation",
    "Eccentricity", "ConvexArea", "EquivDiameter", "Extent", "Solidity",
    "roundness", "Compactness", "ShapeFactor1", "ShapeFactor2", "ShapeFactor3",
    "ShapeFactor4",
)
CLASSES = ("BARBUNYA", "BOMBAY", "CALI", "DERMASON", "HOROZ", "SEKER", "SIRA")


def _named_row(record, index):
    """Require all canonical keys; use explicit null/NaN to mark missing values."""
    missing = [name for name in FEATURES if name not in record]
    unknown = sorted(repr(name) for name in record if name not in FEATURES)
    if missing or unknown:
        raise ValueError(f"Invalid named feature schema at row {index}; missing keys: {missing}; unknown keys: {unknown}")
    return [record[name] for name in FEATURES]


def _as_features(features):
    # Named inputs prevent accidental feature-order errors in tabular integrations.
    # Positional arrays remain supported for benchmark and backwards compatibility.
    if isinstance(features, Mapping):
        features = [_named_row(features, 0)]
    elif isinstance(features, (list, tuple)) and any(isinstance(row, Mapping) for row in features):
        if not all(isinstance(row, Mapping) for row in features):
            raise ValueError("Named and positional rows cannot be mixed")
        features = [_named_row(row, i) for i, row in enumerate(features)]
    # Preserve Python element types; NumPy's default mixed-list coercion can
    # silently turn booleans into integers or numbers into strings.
    raw = np.asarray(features) if isinstance(features, np.ndarray) else np.asarray(features, dtype=object)
    if raw.ndim == 1:
        raw = raw[None, :]
    if raw.ndim != 2 or raw.shape[1] != 16 or not len(raw):
        raise ValueError("Expected (16,) or nonempty (N,16) features")
    if raw.dtype.kind in "fiu":
        with np.errstate(over="ignore", invalid="ignore"):
            x = raw.astype(float)
    elif raw.dtype.kind == "O":
        for element in raw.flat:
            if element is not None and (isinstance(element, (bool, np.bool_)) or not isinstance(element, Real)):
                raise ValueError("Features must be real numbers or null/NaN; text and booleans are invalid")
        try:
            x = raw.astype(float)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("Invalid numerical input") from exc
    else:
        raise ValueError("Features must be real numbers or null/NaN; text and booleans are invalid")
    if np.isinf(x).any():
        raise ValueError("Infinity is invalid; use NaN/null for missing features")
    return x


def preprocess(features, mean, scale):
    """Benchmark-level preprocessing. Includes all-missing rows for fixed-mask protocol."""
    x = _as_features(features)
    mask = np.isnan(x)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        z = (np.where(mask, mean, x) - mean) / scale
    if not np.isfinite(z).all():
        raise ValueError("Invalid numerical input")
    return np.concatenate((z, mask.astype(float)), axis=1)


def _load_model(model_path):
    """Read one coherent model snapshot and validate its expected artifact contract."""
    try:
        with np.load(model_path, allow_pickle=False) as m:
            layers = m["layers"]
            if layers.shape != () or layers.dtype.kind not in "iu" or int(layers) not in (1, 3):
                raise ValueError("Invalid layer count")
            n = int(layers)
            if set(m.files) != {"mean", "scale", "classes", "features", "layers"} | {
                f"{kind}{i}" for i in range(n) for kind in ("w", "b")
            } or len(m.files) != 5 + 2*n:
                raise ValueError("Unexpected model fields")
            if m["features"].shape != (16,) or m["features"].dtype.kind != "U" or tuple(m["features"]) != FEATURES:
                raise ValueError("Invalid feature schema")
            if m["classes"].shape != (7,) or m["classes"].dtype.kind != "U" or tuple(m["classes"]) != CLASSES:
                raise ValueError("Invalid class order")
            def numeric(key, shape):
                a = m[key]
                if a.shape != shape or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
                    raise ValueError(f"Invalid shape or numerical values: {key}")
                return a
            mean, scale = numeric("mean", (16,)), numeric("scale", (16,))
            if not (scale > 0).all():
                raise ValueError("Scale must be positive")
            dims = (32, 7) if n == 1 else (32, 64, 32, 7)
            weights = [numeric(f"w{i}", (dims[i], dims[i+1])) for i in range(n)]
            biases = [numeric(f"b{i}", (dims[i+1],)) for i in range(n)]
            return mean, scale, np.array(CLASSES), weights, biases
    except (ValueError, KeyError, TypeError, OSError, BadZipFile, EOFError) as exc:
        raise ValueError(f"Invalid BeanMask model artifact: {exc}") from exc


def _predict_snapshot(features, model_path, *, allow_all_missing=False):
    x = _as_features(features)
    missing = np.isnan(x).all(axis=1)
    if missing.any() and not allow_all_missing:
        rows = np.flatnonzero(missing).tolist()
        raise ValueError(f"No measurements available at row(s) {rows}; prediction unavailable")
    mean, scale, classes, weights, biases = _load_model(model_path)
    x = preprocess(x, mean, scale)
    for i, (w, b) in enumerate(zip(weights, biases)):
        with np.errstate(over="ignore", invalid="ignore"):
            x = x @ w + b
        if not np.isfinite(x).all():
            raise ValueError("Inputs outside numerical model range")
        if i < len(weights) - 1:
            x = np.maximum(x, 0)
    # Subtracting the max may produce -inf for extreme finite logits. Its
    # exponential is zero, and the largest logit still contributes exp(0)=1.
    with np.errstate(over="ignore", under="ignore"):
        x -= x.max(axis=1, keepdims=True)
        z = np.exp(x)
    probs = z / z.sum(axis=1, keepdims=True)
    return classes[probs.argmax(axis=1)], probs


def predict_proba(features, model_path=DEFAULT_MODEL, *, allow_all_missing=False):
    """By default reject rows without observations; benchmark parity may explicitly opt out."""
    return _predict_snapshot(features, model_path, allow_all_missing=allow_all_missing)[1]


def predict(features, model_path=DEFAULT_MODEL, *, allow_all_missing=False):
    return _predict_snapshot(features, model_path, allow_all_missing=allow_all_missing)[0]


if __name__ == "__main__":
    import argparse
    import json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    a = p.parse_args()
    def unique_object(pairs):
        record = {}
        for name, value in pairs:
            if name in record:
                raise ValueError(f"Duplicate JSON key {name!r}")
            record[name] = value
        return record
    def invalid_constant(name):
        raise ValueError(f"Nonstandard JSON constant {name}; use null for missing")
    try:
        x = json.loads(a.input.read_text(), parse_constant=invalid_constant, object_pairs_hook=unique_object)
        labels, probabilities = _predict_snapshot(x, DEFAULT_MODEL)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    print(json.dumps({"classes": labels.tolist(), "probabilities": probabilities.tolist()}, indent=2))
