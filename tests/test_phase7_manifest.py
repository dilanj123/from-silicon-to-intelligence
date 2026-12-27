import unittest

from src.phase7_manifest import (group_key, validate_completed,
                                 validate_manifest, validate_planned)


def good_record():
    return {
        "schema_version": 1,
        "experiment_id": "phase7a-pilot",
        "source_repo": "dilanj123/fabric-under-pressure",
        "source_commit": "7bf79db",
        "architecture": "A",
        "workload_family": "F2_bursty_critical",
        "condition": "C1_backpressure",
        "condition_params": {"mean_ready_delay_cycles": 4, "cap_cycles": 32},
        "seed": 0xFABC1001,
        "warmup_completions": 500,
        "retained_completions": 5000,
        "toolchain": "oss-cad-suite 20260920",
        "artifacts": {"events.jsonl": "a" * 64},
        "runtime_seconds": 12.5,
        "storage_bytes": 4096,
        "functional_pass": True,
    }


class Phase7ManifestTests(unittest.TestCase):
    def test_good_record_is_valid(self):
        self.assertEqual(validate_manifest(good_record()), [])

    def test_missing_field_rejected(self):
        record = good_record()
        del record["seed"]
        self.assertTrue(validate_manifest(record))

    def test_c1_without_delay_params_rejected(self):
        record = good_record()
        record["condition_params"] = {}
        self.assertTrue(any("C1" in p for p in validate_manifest(record)))

    def test_failed_functional_run_is_not_data(self):
        record = good_record()
        record["functional_pass"] = False
        self.assertTrue(validate_manifest(record))

    def test_bad_hash_rejected(self):
        record = good_record()
        record["artifacts"] = {"events.jsonl": "not-a-hash"}
        self.assertTrue(validate_manifest(record))

    def test_planned_vs_completed_separated(self):
        planned = good_record()
        planned.update(status="planned", artifacts={},
                       runtime_seconds=None, storage_bytes=None,
                       functional_pass=None)
        self.assertEqual(validate_planned(planned), [])
        self.assertTrue(validate_completed(planned))
        # A placeholder hash does not make a planned record completed.
        planned["artifacts"] = {"events.jsonl": "a" * 64}
        self.assertTrue(validate_planned(planned))
        self.assertEqual(validate_completed(good_record()), [])

    def test_completed_needs_measured_runtime_and_storage(self):
        # Audit probe: null runtime / negative storage used to pass.
        for field, value in (("runtime_seconds", None),
                             ("runtime_seconds", float("inf")),
                             ("storage_bytes", -1),
                             ("storage_bytes", None)):
            record = good_record()
            record[field] = value
            self.assertTrue(validate_completed(record), (field, value))

    def test_completed_artifact_bytes_checked_when_root_given(self):
        import hashlib
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "events.jsonl").write_text("real bytes\n")
            record = good_record()
            record["artifacts"] = {"events.jsonl": hashlib.sha256(
                b"real bytes\n").hexdigest()}
            self.assertEqual(validate_completed(record, folder), [])
            record["artifacts"] = {"events.jsonl": "a" * 64}
            self.assertTrue(validate_completed(record, folder))

    def test_group_key_ignores_seed(self):
        first, second = good_record(), good_record()
        second["seed"] = 0xFABC1002
        self.assertEqual(group_key(first), group_key(second))


if __name__ == "__main__":
    unittest.main()
