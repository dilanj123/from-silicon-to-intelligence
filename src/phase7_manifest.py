"""Phase 7A pilot manifest validation. Design only: no runs exist yet.

One manifest record per simulation run, written when the run is
configured. The validator checks the record is complete and internally
consistent before any telemetry from that run is treated as data.
See docs/PHASE7_EXPERIMENT_DESIGN.md.
"""

import hashlib
import math
from pathlib import Path

SCHEMA_VERSION = 1
FAMILIES = ("F1_sparse_control", "F2_bursty_critical", "F3_saturated_dma")
CONDITIONS = ("C0_nominal", "C1_backpressure", "C2_contention")

REQUIRED_FIELDS = (
    "schema_version", "experiment_id", "source_repo", "source_commit",
    "architecture", "workload_family", "condition", "condition_params",
    "seed", "warmup_completions", "retained_completions", "toolchain",
    "artifacts", "runtime_seconds", "storage_bytes", "functional_pass",
)


def validate_manifest(record, expect="completed", artifact_root=None):
    """Return a list of problems; an empty list means valid.

    Planned and completed records are validated separately: a planned
    record has no artifacts/runtime yet (a placeholder hash is not
    verification), a completed record must have real artifact hashes,
    measured runtime/storage and functional_pass True.
    """
    problems = []
    for field in REQUIRED_FIELDS:
        if field not in record:
            problems.append(f"missing field: {field}")
    if problems:
        return problems

    if record["schema_version"] != SCHEMA_VERSION:
        problems.append("unknown schema_version")
    if record["architecture"] != "A":
        problems.append("pilot is Architecture A only")
    if record["workload_family"] not in FAMILIES:
        problems.append(f"unknown workload_family: {record['workload_family']}")
    if record["condition"] not in CONDITIONS:
        problems.append(f"unknown condition: {record['condition']}")
    if record["condition"] == "C1_backpressure":
        params = record["condition_params"]
        if not isinstance(params, dict) or "mean_ready_delay_cycles" not in params:
            problems.append("C1 needs mean_ready_delay_cycles in condition_params")
    if not isinstance(record["seed"], int) or record["seed"] <= 0:
        problems.append("seed must be a positive integer")
    if record["warmup_completions"] < 0 or record["retained_completions"] <= 0:
        problems.append("quota must be warmup >= 0 and retained > 0")
    status = record.get("status", "completed")
    if status not in ("planned", "completed"):
        problems.append(f"unknown status: {status}")
    elif status != expect:
        problems.append(f"record status {status} != expected {expect}")
    if expect == "planned":
        if record["artifacts"]:
            problems.append("planned record must not claim artifact hashes")
        if record["runtime_seconds"] is not None or record["storage_bytes"] is not None:
            problems.append("planned record runtime/storage must be null")
        if record["functional_pass"] is not None:
            problems.append("planned record functional_pass must be null")
    else:
        if not isinstance(record["artifacts"], dict) or not record["artifacts"]:
            problems.append("completed record needs artifact hashes")
        runtime = record["runtime_seconds"]
        if (not isinstance(runtime, (int, float))
                or isinstance(runtime, bool)
                or not math.isfinite(runtime) or runtime <= 0):
            problems.append("completed record needs positive finite "
                            "runtime_seconds")
        storage = record["storage_bytes"]
        if (not isinstance(storage, int) or isinstance(storage, bool)
                or storage <= 0):
            problems.append("completed record needs storage_bytes > 0")
    artifacts = record["artifacts"] if isinstance(record["artifacts"], dict) else {}
    for name, digest in artifacts.items():
        if (not isinstance(digest, str) or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)):
            problems.append(f"artifact {name} hash is not a SHA256 hex digest")
        elif artifact_root is not None:
            # A hash-shaped string is not verification: check bytes.
            path = Path(artifact_root) / name
            if not path.is_file():
                problems.append(f"artifact {name} missing under artifact_root")
            elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                problems.append(f"artifact {name} bytes do not match hash")
    if expect == "planned" and record["runtime_seconds"] is not None:
        pass  # already reported above
    if expect == "completed" and record["functional_pass"] is not True:
        problems.append("run is not data unless functional checks passed")
    return problems


def group_key(record):
    """Independence group: seeds replicate inside it, never split across it."""
    return (record["workload_family"], record["condition"])


def validate_planned(record):
    return validate_manifest(record, expect="planned")


def validate_completed(record, artifact_root=None):
    return validate_manifest(record, expect="completed",
                             artifact_root=artifact_root)
