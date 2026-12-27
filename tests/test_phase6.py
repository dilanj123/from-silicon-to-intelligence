import unittest

from src.rtl_telemetry import analyse, check_hashes


class Phase6Tests(unittest.TestCase):
    def test_hashes_match_pinned_source(self):
        self.assertTrue(all(check_hashes().values()))

    def test_verdict_reproduces_rejection(self):
        result = analyse()
        self.assertEqual(result["architecture_verdict"], "REJECT B")
        self.assertTrue(any("69" in f for f in result["findings"]))

    def test_w07_w08_duplicate_detected(self):
        self.assertIn(["W07", "W08"], analyse()["duplicate_workload_pairs"])

    def test_ml_blocked_not_claimed(self):
        self.assertIn("BLOCKED", analyse()["ml_status"])


if __name__ == "__main__":
    unittest.main()
