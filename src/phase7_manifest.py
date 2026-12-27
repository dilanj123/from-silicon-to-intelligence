"""Phase 7A pilot manifest validation. Design only: no runs exist yet.

One manifest record per simulation run, written when the run is
configured. The validator checks the record is complete and internally
consistent before any telemetry from that run is treated as data.
See docs/PHASE7_EXPERIMENT_DESIGN.md.
"""

SCHEMA_VERSION = 1
FAMILIES = ("F1_sparse_control", "F2_bursty_critical", "F3_saturated_dma")
CONDITIONS = ("C0_nominal", "C1_backpressure", "C2_contention")

REQUIRED_FIELDS = (
    "schema_version", "experiment_id", "source_repo", "source_commit",
    "architecture", "workload_family", "condition", "condition_params",
    "seed", "warmup_completions", "retained_completions", "toolchain",
    "artifacts", "runtime_seconds", "storage_bytes", "functional_pass",
)


def validate_manifest(record):
    """Return a list of problems; an empty list means valid."""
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
    for name, digest in record["artifacts"].items():
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            problems.append(f"artifact {name} hash is not a SHA256 hex digest")
    if record["runtime_seconds"] is not None and record["runtime_seconds"] <= 0:
        problems.append("runtime_seconds must be positive or null before execution")
    if record["functional_pass"] is not True:
        problems.append("run is not data unless functional checks passed")
    return problems


def group_key(record):
    """Independence group: seeds replicate inside it, never split across it."""
    return (record["workload_family"], record["condition"])
