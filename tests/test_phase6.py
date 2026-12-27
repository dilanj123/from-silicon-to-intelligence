import json
import shutil
import tempfile
import unittest
from pathlib import Path

from src.rtl_telemetry import DATA, analyse, check_hashes


class Phase6Tests(unittest.TestCase):
    def test_hashes_match_pinned_source(self):
        self.assertTrue(all(check_hashes().values()))

    def test_verdict_reproduces_rejection(self):
        result = analyse()
        self.assertEqual(result["architecture_verdict"], "REJECT B")
        self.assertTrue(any("69" in f for f in result["findings"]))

    def test_w07_w08_duplicate_detected(self):
        self.assertIn(["W07", "W08"], analyse()["duplicate_workload_pairs"])

    def test_criteria_recomputed_not_trusted(self):
        result = analyse()
        sources = [c["source"] for c in result["recomputed_criteria"]]
        self.assertEqual(sources.count("recomputed_from_csv"), 4)
        self.assertEqual(
            sources.count("archived_replay_not_in_csvs"), 1)

    def test_tampered_evaluation_cannot_flip_verdict(self):
        # Audit probe: flipping archived FAILs to PASS used to flip
        # the verdict to ACCEPT B. Hash + recomputation must reject.
        with tempfile.TemporaryDirectory() as folder:
            for name in ("matched_median_of_five.csv",
                         "manager_aggregate_throughput_median.csv",
                         "d045_evaluation.json"):
                shutil.copy(DATA / name, Path(folder) / name)
            records = json.loads(
                (Path(folder) / "d045_evaluation.json").read_text())
            for record in records:
                record["result"] = "PASS"
            (Path(folder) / "d045_evaluation.json").write_text(
                json.dumps(records))
            with self.assertRaises(ValueError):
                analyse(folder=Path(folder))

    def test_ml_blocked_not_claimed(self):
        self.assertIn("BLOCKED", analyse()["ml_status"])


if __name__ == "__main__":
    unittest.main()
