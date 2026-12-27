"""Synthetic named-input checks; no new dataset, scoring, or model fitting."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from inference import DEFAULT_MODEL, FEATURES, predict, predict_proba

ROOT = Path(__file__).resolve().parent


class NamedFeaturesTests(unittest.TestCase):
    def setUp(self):
        with np.load(DEFAULT_MODEL, allow_pickle=False) as model:
            self.values = model["mean"].tolist()
        self.record = dict(zip(FEATURES, self.values))

    def test_mapping_order_independent_exact_parity(self):
        reversed_record = dict(reversed(list(self.record.items())))
        np.testing.assert_array_equal(predict_proba(reversed_record), predict_proba(self.values))
        np.testing.assert_array_equal(predict(reversed_record), predict(self.values))

    def test_batch_explicit_missingness(self):
        partial = dict(reversed(list(self.record.items())))
        partial[FEATURES[0]] = None
        missing = self.values.copy()
        missing[0] = np.nan
        np.testing.assert_array_equal(predict_proba([partial, self.record]), predict_proba([missing, self.values]))

    def test_typo_missing_and_extra_rejected(self):
        for record, message in (
            ({k: v for k, v in self.record.items() if k != "AspectRation"}, "missing keys.*AspectRation"),
            ({**self.record, "AspectRatio": 1.0}, "unknown keys.*AspectRatio"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                predict([self.record, record])
        incomplete = self.record.copy()
        del incomplete[FEATURES[0]]
        with self.assertRaisesRegex(ValueError, "row 1"):
            predict([self.record, incomplete])

    def test_named_invalid_values_and_all_missing_rejected(self):
        for value in (True, "2", float("inf"), complex(1, 0)):
            record = {**self.record, FEATURES[0]: value}
            with self.subTest(value=value), self.assertRaises(ValueError):
                predict(record)
        with self.assertRaisesRegex(ValueError, "prediction unavailable"):
            predict({name: None for name in FEATURES})

    def test_mixed_named_and_positional_rows_rejected(self):
        for x in ([self.record, self.values], [self.values, self.record]):
            with self.assertRaisesRegex(ValueError, "cannot be mixed"):
                predict(x)

    def test_cli_named_and_duplicate_key(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "input.json"
            def run(value):
                p.write_text(value)
                return subprocess.run([sys.executable, str(ROOT / "inference.py"), str(p)], capture_output=True, text=True)
            example = json.loads((ROOT / "example_synthetic_input.json").read_text())
            named = dict(zip(FEATURES, example))
            good = run(json.dumps(dict(reversed(list(named.items())))))
            self.assertEqual(good.returncode, 0, good.stderr)
            positional = run(json.dumps(example))
            self.assertEqual(positional.returncode, 0, positional.stderr)
            # Same-runtime paths are identical, but the frozen file can vary by
            # a few floating-point rounding units across BLAS/runtime builds.
            self.assertEqual(json.loads(good.stdout), json.loads(positional.stdout))
            actual = json.loads(good.stdout)
            frozen = json.loads((ROOT / "EXAMPLE_OUTPUT.json").read_text())
            self.assertEqual(actual["classes"], frozen["classes"])
            np.testing.assert_allclose(actual["probabilities"], frozen["probabilities"],
                                       rtol=5e-15, atol=5e-16)
            duplicate = json.dumps(named)[:-1] + ', "Area": 123}'
            bad = run(duplicate)
            self.assertEqual(bad.returncode, 2)
            self.assertIn("Duplicate JSON key 'Area'", bad.stderr)
            self.assertEqual(bad.stdout, "")
            self.assertNotIn("Traceback", bad.stderr)


if __name__ == "__main__":
    unittest.main()
