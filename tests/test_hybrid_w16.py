"""Numerical and recorded-result checks, without GPU or neural dependencies."""

import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from mkl import apply, cov_corr
from methods.hybrid_w16 import groups
from methods.variance import groups as variance_groups

RESULTS = ROOT / "analysis/results/hybrid_w16"
SNAPSHOT = ROOT / "analysis/experiments/hybrid_w16_snapshot"
spec = importlib.util.spec_from_file_location("recorded_pairing_ot", SNAPSHOT / "pairing_ot.py")
recorded = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recorded)


class HybridMethodTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.source = (rng.normal(size=(300, 32)) * np.geomspace(10, .1, 32)).astype("float32")
        self.reference = (rng.normal(size=(240, 32)) + 2).astype("float32")
        _, self.corr, self.std = cov_corr(self.source.astype("float64"))

    def test_partition_and_transport_match_recorded_implementation(self):
        actual = groups(self.corr, self.std)
        expected = recorded.make_pairings(self.source)["hybrid_w16"]
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_allclose(apply(self.source, self.reference, actual),
                                   recorded.convert_features(self.source, self.reference, expected),
                                   rtol=2e-6, atol=2e-6)

    def test_window_two_is_variance_and_full_window_is_global(self):
        self.assertEqual(groups(self.corr, self.std, 2), variance_groups(self.std))
        np.testing.assert_array_equal(groups(self.corr, self.std, 32),
                                      recorded.make_pairings(self.source)["corr_source"])

    def test_negative_correlations_used_and_cross_window_edges_excluded(self):
        corr = np.eye(8)
        corr[0, 7] = corr[7, 0] = .999
        corr[0, 3] = corr[3, 0] = -.9
        corr[1, 2] = corr[2, 1] = .8
        actual = groups(corr, np.arange(8, 0, -1), 4)
        self.assertEqual(actual[:2], [[0, 3], [1, 2]])
        self.assertNotIn([0, 7], actual)
        np.testing.assert_array_equal(np.sort(np.asarray(actual).ravel()), np.arange(8))

    def test_tail_window_constants_and_validation(self):
        actual = groups(np.eye(18), np.zeros(18), 16)
        np.testing.assert_array_equal(actual, np.arange(18).reshape(-1, 2))
        for size in (0, 3, 1.5):
            with self.assertRaises(ValueError):
                groups(self.corr, self.std, size)
        with self.assertRaises(ValueError):
            groups(self.corr[:, :-1], self.std)
        with self.assertRaises(ValueError):
            groups(np.eye(3), np.ones(3))

    def test_portable_cli_uses_existing_transport(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            np.save(directory / "source.npy", self.source)
            np.save(directory / "reference.npy", self.reference)
            output = directory / "converted.npy"
            result = subprocess.run([
                sys.executable, str(ROOT / "analysis/experiments/apply_hybrid_w16.py"),
                "--source", str(directory / "source.npy"),
                "--reference", str(directory / "reference.npy"), "--output", str(output),
            ], cwd=directory, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            expected_pairs = recorded.make_pairings(self.source)["hybrid_w16"]
            np.testing.assert_array_equal(np.load(output.with_suffix(".pairs.npy")), expected_pairs)
            np.testing.assert_allclose(np.load(output),
                                       recorded.convert_features(self.source, self.reference, expected_pairs),
                                       rtol=2e-6, atol=2e-6)


class RecordedResultTests(unittest.TestCase):
    def read_rows(self, name):
        with (RESULTS / name).open() as stream:
            return list(csv.DictReader(stream))

    def test_checksums_and_both_pipeline_versions(self):
        manifest = json.loads((RESULTS / "provenance.json").read_text())
        for name, digest in manifest["files"].items():
            self.assertEqual(hashlib.sha256((RESULTS / name).read_bytes()).hexdigest(), digest, name)
        self.assertEqual(hashlib.sha256((RESULTS / "raw/pairing_results.zip").read_bytes()).hexdigest(),
                         manifest["source_archive"]["sha256"])
        notebook = ROOT / "analysis/notebooks/hybrid_pairing_experiment.ipynb"
        self.assertEqual(hashlib.sha256(notebook.read_bytes()).hexdigest(), manifest["source_notebook"]["sha256"])
        conversion = json.loads((RESULTS / "conversion_protocol.json").read_text())
        evaluation = json.loads((RESULTS / "evaluation_protocol.json").read_text())
        for path, digest in [
            ("pairing_ot.py", conversion["code"]["pairing_ot.py"]),
            ("conversion_pairing_experiment.py", conversion["code"]["pairing_experiment.py"]),
            ("pairing_experiment.py", evaluation["code_sha256"]),
        ]:
            self.assertEqual(hashlib.sha256((SNAPSHOT / path).read_bytes()).hexdigest(), digest)

    def test_summary_and_bootstrap_match_per_pair_metrics(self):
        rows = self.read_rows("metrics.csv")
        for row in rows:
            for key in ("wer", "cer", "speaker_sim"):
                row[key] = float(row[key])
        self.assertEqual(len(rows), 400)
        self.assertEqual(len({(r["method"], r["pair_id"]) for r in rows}), 400)
        baseline_ids = {r["pair_id"] for r in rows if r["method"] == "variance"}
        for summary in self.read_rows("summary.csv"):
            sub = [r for r in rows if r["method"] == summary["method"]]
            self.assertEqual({r["pair_id"] for r in sub}, baseline_ids)
            self.assertEqual(len(sub), 100)
            for column, metric in [("mean_wer", "wer"), ("mean_cer", "cer"), ("speaker_sim", "speaker_sim")]:
                self.assertAlmostEqual(np.mean([r[metric] for r in sub]), float(summary[column]), places=12)
            self.assertEqual(sum(int(r["word_errors"]) for r in sub), int(summary["word_errors"]))
        for summary in self.read_rows("paired_comparisons.csv"):
            actual = recorded.paired_comparison(rows, summary["method"], summary["baseline"])
            for key in actual:
                if key not in ("method", "baseline"):
                    self.assertAlmostEqual(actual[key], float(summary[key]), places=12, msg=key)

    def test_all_recorded_hybrid_pairs_stay_within_std_windows(self):
        with zipfile.ZipFile(RESULTS / "raw/pairing_results.zip") as archive:
            files = [n for n in archive.namelist() if n.endswith("_pairs.npz")]
            self.assertEqual(len(files), 100)
            for name in files:
                with np.load(io.BytesIO(archive.read(name)), allow_pickle=False) as arrays:
                    order = arrays["variance"].ravel()
                    inverse = np.argsort(order)
                    hybrid = arrays["hybrid_w16"]
                    self.assertEqual(hybrid.shape, (512, 2))
                    np.testing.assert_array_equal(np.sort(hybrid.ravel()), np.arange(1024))
                    np.testing.assert_array_equal(inverse[hybrid[:, 0]] // 16,
                                                  inverse[hybrid[:, 1]] // 16)


if __name__ == "__main__":
    unittest.main()
