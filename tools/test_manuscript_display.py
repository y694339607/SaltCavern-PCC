# -*- coding: utf-8 -*-
"""Unit tests for exact manuscript display checks and registered exceptions."""
import csv
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.manuscript_display import evaluate_display

EXCEPTIONS = {
    "table3_id1024_vfield": (1.75758278469357, "1.757", "1.758"),
    "table5_g3_1000x144_max_masked": (1.342486836159395, "1.343", "1.342"),
}


class ManuscriptDisplayTests(unittest.TestCase):
    def test_normal_value_with_correct_rounding_passes(self):
        result = evaluate_display("ordinary_value", 1.16504, "1.165")
        self.assertTrue(result.ok)
        self.assertTrue(result.rounded_match)
        self.assertFalse(result.display_exception)

    def test_sub_tolerance_rounding_mismatch_fails(self):
        result = evaluate_display("G1_500x72_mean E_bm_common", 1.1659, "1.165")
        self.assertFalse(result.ok)
        self.assertFalse(result.rounded_match)
        self.assertFalse(result.display_exception)
        self.assertEqual(result.formatted, "1.166")

    def test_registered_exceptions_pass_with_separate_flags(self):
        for check_id, (raw, paper, conventional) in EXCEPTIONS.items():
            with self.subTest(check_id=check_id):
                result = evaluate_display(check_id, raw, paper)
                self.assertTrue(result.ok)
                self.assertFalse(result.rounded_match)
                self.assertTrue(result.display_exception)
                self.assertEqual(result.formatted, conventional)
                self.assertIn("documented display exception", result.note)

    def test_exception_raw_value_change_fails(self):
        for check_id, (raw, paper, _) in EXCEPTIONS.items():
            with self.subTest(check_id=check_id):
                self.assertFalse(evaluate_display(check_id, raw + 1e-6, paper).ok)

    def test_exception_paper_value_change_fails(self):
        for check_id, (raw, _, conventional) in EXCEPTIONS.items():
            with self.subTest(check_id=check_id):
                self.assertFalse(evaluate_display(check_id, raw, conventional).ok)

    def test_unregistered_exception_fails(self):
        result = evaluate_display(
            "unregistered_value", 1.342486836159395, "1.343")
        self.assertFalse(result.ok)
        self.assertFalse(result.display_exception)

    def test_integration_perturbation_fails_in_temporary_copy(self):
        relative_files = [
            "tools/check_manuscript_sync.py",
            "tools/check_sampling_reproducibility.py",
            "tools/manuscript_display.py",
            "data/splits/samples.csv",
            "code/stats/common_support_test.py",
            "code/baselines/identity_sampling.py",
            "examples/partial/cav_021_L0.npy",
            "results/table4_per_sample.csv",
            "results/test_2x2_summary_bootstrap.csv",
            "results/test_id1024_masked_common_per_sample.csv",
            "results/nine_config_summary.csv",
            "results/three_run_endpoint.csv",
            "results/test_2x2_per_sample.csv",
        ]
        with tempfile.TemporaryDirectory(prefix=".display-perturb-", dir=ROOT) as tmp:
            repo = Path(tmp) / "repo"
            for relative in relative_files:
                destination = repo / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / relative, destination)

            target = repo / "results" / "nine_config_summary.csv"
            nine = pd.read_csv(target, encoding="utf-8-sig")
            nine.loc[nine["cfg"] == "G1_500x72_mean", "E_bm_common"] = 1.1659
            nine.to_csv(target, index=False, encoding="utf-8-sig")
            proc = subprocess.run(
                [sys.executable, str(repo / "tools" / "check_manuscript_sync.py")],
                cwd=str(repo), capture_output=True, text=True,
                encoding="utf-8", errors="replace", check=False)

        output = proc.stdout + proc.stderr
        self.assertNotEqual(proc.returncode, 0, output)
        self.assertIn("G1_500x72_mean E_bm_common", output)
        self.assertIn("got 1.166 expected 1.165", output)
        print("integration command: python tools/check_manuscript_sync.py (temporary copy)")
        print("integration exit code: %d" % proc.returncode)
        for line in output.splitlines():
            if "G1_500x72_mean E_bm_common" in line:
                print("integration diagnostic:" + line)

    def test_replication_csv_marks_only_the_two_registered_exceptions(self):
        with (ROOT / "results" / "replication_check.csv").open(
                encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        marked = [row for row in rows if row.get("display_exception") == "True"]
        self.assertEqual({row["check_id"] for row in marked}, set(EXCEPTIONS))
        for row in marked:
            self.assertEqual(row["rounded_match"], "False")
            self.assertIn("documented display exception", row["note"])


if __name__ == "__main__":
    unittest.main()
