"""Synthetic/contract-only checks; no hold-out samples or dataset downloads."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import inference

ROOT = Path(__file__).resolve().parent


class InferenceContractTests(unittest.TestCase):
    def setUp(self):
        with np.load(inference.DEFAULT_MODEL, allow_pickle=False) as m:
            self.artifact = {k: m[k] for k in m.files}
        self.mean = self.artifact["mean"]

    def test_strings_bools_and_complex_are_not_measurements(self):
        cases = [
            [str(v) for v in self.mean],
            [True] * 16,
            [False, *self.mean[1:]],
            ["nan", *self.mean[1:]],
            np.ones(16, dtype=bool),
            np.ones(16, dtype=complex),
            np.full(16, "12.3"),
            [np.bool_(False), *self.mean[1:]],
        ]
        for x in cases:
            with self.subTest(kind=type(x)):
                with self.assertRaisesRegex(ValueError, "real numbers"):
                    inference.predict_proba(x)

    def test_all_missing_rejected_in_batch_with_row_index(self):
        for x, rows in [([None]*16, r"\[0\]"), ([self.mean.tolist(), [None]*16], r"\[1\]")]:
            with self.assertRaisesRegex(ValueError, rows):
                inference.predict(x)
        # Explicit benchmark-only escape hatch preserves prior mathematical protocol.
        p = inference.predict_proba([None]*16, allow_all_missing=True)
        self.assertEqual(inference.CLASSES[p.argmax()], "SEKER")
        self.assertAlmostEqual(float(p.max()), 0.2792347170309242, places=12)

    def test_null_nan_and_numeric_ndarray_are_equivalent(self):
        a = self.mean.copy()
        a[:3] = np.nan
        b = a.tolist()
        b[:3] = [None]*3
        np.testing.assert_array_equal(inference.predict_proba(a), inference.predict_proba(b))
        np.testing.assert_array_equal(inference.predict_proba(a), inference.predict_proba(a[None,:]))

    def test_synthetic_forward_parity(self):
        x = np.stack([self.mean, self.mean + .2*self.artifact["scale"], self.mean])
        x[1,3] = np.nan
        x[2,12:] = np.nan
        mask = np.isnan(x)
        y = np.concatenate(((np.where(mask,self.mean,x)-self.mean)/self.artifact["scale"],mask),axis=1)
        for i in range(int(self.artifact["layers"])):
            y = y @ self.artifact[f"w{i}"] + self.artifact[f"b{i}"]
            if i < int(self.artifact["layers"])-1:
                y = np.maximum(y,0)
        probs = np.exp(y - y.max(axis=1,keepdims=True))
        probs /= probs.sum(axis=1,keepdims=True)
        np.testing.assert_array_equal(inference.predict_proba(x), probs)

    def test_artifact_shape_schema_and_numerics(self):
        changes = {
            "zero_scale": ("scale", np.zeros(16)),
            "negative_scale": ("scale", -np.ones(16)),
            "invalid_mean": ("mean", np.full(16,np.nan)),
            "wrong_features": ("features", self.artifact["features"][::-1]),
            "wrong_classes": ("classes", self.artifact["classes"][::-1]),
            "wrong_layers": ("layers", np.array(999)),
            "fractional_layers": ("layers", np.array(3.0)),
            "wrong_weight_shape": ("w0", np.zeros((31,64))),
            "nonfinite_bias": ("b0", np.full(64,np.inf)),
            "object_weight": ("w0", np.ones((32,64), dtype=object)),
        }
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"bad.npz"
            for tag,(key,val) in changes.items():
                with self.subTest(tag=tag):
                    altered = dict(self.artifact)
                    altered[key] = val
                    np.savez(path, **altered)
                    with self.assertRaisesRegex(ValueError,"Invalid BeanMask model artifact"):
                        inference.predict(self.mean,path)
            for fields in ({"mean":self.mean},{**self.artifact,"unrecognized":np.zeros(1)}):
                np.savez(path, **fields)
                with self.assertRaisesRegex(ValueError,"Invalid BeanMask model artifact"):
                    inference.predict(self.mean,path)
            path.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError,"Invalid BeanMask model artifact"):
                inference.predict(self.mean,path)

    def test_finite_input_out_of_numerical_range_is_clean_error(self):
        with np.errstate(all="raise"):
            with self.assertRaisesRegex(ValueError,"Invalid numerical input|outside numerical model range"):
                inference.predict(np.full(16,np.finfo(float).max))

    def test_prediction_reads_model_once(self):
        original = np.load
        with patch("inference.np.load", wraps=original) as load:
            inference.predict(self.mean)
            self.assertEqual(load.call_count,1)

    def test_cli_actual_entrypoint(self):
        def cli(x):
            with tempfile.TemporaryDirectory() as d:
                path = Path(d)/"input.json"
                path.write_text(x)
                return subprocess.run([sys.executable,str(ROOT/"inference.py"),str(path)],capture_output=True,text=True)
        original = json.loads((ROOT/"EXAMPLE_OUTPUT.json").read_text())
        good = cli((ROOT/"example_synthetic_input.json").read_text())
        self.assertEqual(good.returncode,0,good.stderr)
        # Frozen JSON came from a different runtime: hosted CI observed only
        # 2.22e-16 absolute / 1.74e-15 relative variation from FP arithmetic.
        np.testing.assert_allclose(json.loads(good.stdout)["probabilities"],
                                   original["probabilities"], rtol=5e-15, atol=5e-16)
        self.assertEqual(json.loads(good.stdout)["classes"], original["classes"])
        for x,msg in [(json.dumps([True]*16),"real numbers"),
                      (json.dumps([None]*16),"prediction unavailable"),
                      ("[NaN," + ",".join("0" for _ in range(15)) + "]","Nonstandard JSON constant")]:
            with self.subTest(msg=msg):
                result = cli(x)
                self.assertEqual(result.returncode,2)
                self.assertIn(msg,result.stderr)
                self.assertEqual(result.stdout,"")
                self.assertNotIn("Traceback",result.stderr)


if __name__ == "__main__":
    unittest.main()
