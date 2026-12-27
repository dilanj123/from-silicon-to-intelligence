"""Phase 6: reproducible analysis of Fabric RTL simulation artifacts.

These are aggregated benchmark CSVs (median of five seeds), not raw
time-series telemetry and not fault labels. Architecture A and B are
competing designs; B is not a faulty version of A. No ML is trained
here: the feasibility gate (docs/PHASE6_FEASIBILITY.md) found too few
independent workload groups and no fault ground truth, so the honest
deliverable is reproducing the engineering conclusions from the
artifacts, with hashes so anyone can check the inputs.
"""
import csv
import hashlib
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data" / "fabric"

# Pinned source: dilanj123/fabric-under-pressure at this commit.
SOURCE_COMMIT = "7bf79db"
EXPECTED_HASHES = {
    "matched_median_of_five.csv":
        "428b76fc87169d6b83232595ffa198487f48df3125e2407b7890da6761ec5bca",
    "manager_aggregate_throughput_median.csv":
        "0dcf7a25e5d335286390ed0438c8eda21b3c8c30b75f472293cd7729013a5b5f",
    # The archived verdict record is hashed too: tampering with a
    # recorded PASS/FAIL must not change the reproduced verdict.
    "d045_evaluation.json":
        "ac696a9d265df8778653494632e8cee80a868938d2b2dae4db0a97c8f93d6c10",
}


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_hashes(folder=DATA):
    """Return {filename: True/False} against the pinned source hashes."""
    results = {}
    for name, expected in EXPECTED_HASHES.items():
        results[name] = file_hash(Path(folder) / name) == expected
    return results


def read_rows(name, folder=DATA):
    with open(Path(folder) / name, newline="") as handle:
        return list(csv.DictReader(handle))


def admission_p99(rows, workload, manager, direction):
    """Median admission P99 in cycles for A and B, or raise if absent."""
    for row in rows:
        if (row["workload"] == workload and int(row["manager"]) == manager
                and row["direction"] == direction
                and row["metric"] == "admission_p99"):
            return float(row["A_median"]), float(row["B_median"])
    raise ValueError(f"no admission_p99 for {workload} M{manager} {direction}")


def duplicate_workloads(rows):
    """Workload pairs whose every median metric cell is identical."""
    by_workload = {}
    for row in rows:
        key = (row["manager"], row["direction"], row["metric"])
        by_workload.setdefault(row["workload"], {})[key] = (
            row["A_median"], row["B_median"])
    names = sorted(by_workload)
    pairs = []
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            if by_workload[first] == by_workload[second]:
                pairs.append([first, second])
    return pairs


def recompute_criteria(rows, throughput, archived):
    """Recompute the frozen D045 criteria from the CSV numbers.

    Four criteria can be checked from the pinned CSVs. The W12 Jain
    fairness index is not in either CSV, so that one is replayed from
    the archived record and labelled as such -- it is not presented
    as independently recomputed. Any mismatch between a recomputed
    value/result and the archived record raises, so a tampered
    evaluation file cannot flip the verdict.
    """
    def admission(workload, manager, direction):
        return admission_p99(rows, workload, manager, direction)[1]

    w08_m1 = [r for r in throughput
              if r["workload"] == "W08" and int(r["manager"]) == 1][0]
    checks = [
        ("W08 M2 read admission P99 <= 16 cycles",
         admission("W08", 2, "read"), lambda v: v <= 16),
        ("W08 M1 read+write throughput >= 10.07665 bytes/cycle",
         float(w08_m1["B_median_bytes_per_cycle"]),
         lambda v: v >= 10.07665),
        ("W08 M0 read admission P99 <= 23 cycles",
         admission("W08", 0, "read"), lambda v: v <= 23),
        ("W08 M0 write admission P99 <= 29 cycles",
         admission("W08", 0, "write"), lambda v: v <= 29),
    ]
    names = [c["criterion"] for c in archived]
    if len(names) != len(set(names)):
        raise ValueError("duplicate archived criteria")
    if len(archived) != 5:
        raise ValueError(f"expected 5 frozen criteria, got {len(archived)}")
    archived_by_name = {c["criterion"]: c for c in archived}
    recomputed = []
    for name, value, passes in checks:
        result = "PASS" if passes(value) else "FAIL"
        record = archived_by_name.get(name)
        if record is None:
            raise ValueError(f"archived criterion missing: {name}")
        if abs(float(record["value"]) - value) > 1e-9:
            raise ValueError(
                f"archived value for {name!r} does not match CSVs")
        if record["result"] != result:
            raise ValueError(
                f"archived result for {name!r} does not match CSVs")
        recomputed.append({"criterion": name, "value": value,
                           "result": result, "source": "recomputed_from_csv"})
    for record in archived:
        if record["criterion"] not in {c[0] for c in checks}:
            recomputed.append({
                "criterion": record["criterion"],
                "value": record["value"], "result": record["result"],
                "source": "archived_replay_not_in_csvs"})
    return recomputed


def analyse(folder=DATA):
    hashes = check_hashes(folder)
    if not all(hashes.values()):
        raise ValueError(f"artifact hash mismatch: {hashes}")
    rows = read_rows("matched_median_of_five.csv", folder)
    throughput = read_rows("manager_aggregate_throughput_median.csv", folder)
    criteria = json.loads((Path(folder) / "d045_evaluation.json").read_text())

    # Headline cells behind the frozen D045 verdict (W08).
    m2_read = admission_p99(rows, "W08", 2, "read")
    m0_write = admission_p99(rows, "W08", 0, "write")
    w08_m1 = [r for r in throughput
              if r["workload"] == "W08" and int(r["manager"]) == 1][0]

    findings = []
    findings.append(
        f"W08 M2 read admission P99: A {m2_read[0]:.0f} -> B {m2_read[1]:.0f} "
        "cycles (B improves the critical manager).")
    findings.append(
        f"W08 M0 write admission P99: A {m0_write[0]:.0f} -> B {m0_write[1]:.0f} "
        "cycles (B badly regresses M0 writes).")
    a_tp = float(w08_m1["A_median_bytes_per_cycle"])
    b_tp = float(w08_m1["B_median_bytes_per_cycle"])
    derived_delta = (b_tp - a_tp) / a_tp * 100.0
    findings.append(
        "W08 M1 throughput: A "
        f"{a_tp:.2f} -> B {b_tp:.2f} bytes/cycle "
        f"({derived_delta:.1f} percent, derived from the A/B values; "
        f"CSV percent column says "
        f"{float(w08_m1['percent_delta_vs_A']):.1f}, percent units).")

    recomputed = recompute_criteria(rows, throughput, criteria)
    verdict = ("REJECT B" if any(c["result"] == "FAIL" for c in recomputed)
               else "ACCEPT B")
    return {
        "source_repo": "dilanj123/fabric-under-pressure",
        "source_commit": SOURCE_COMMIT,
        "artifact_hashes_ok": hashes,
        "data_kind": "aggregated median-of-five simulation artifacts, "
                     "not raw telemetry, no fault labels",
        "median_rows": len(rows),
        "duplicate_workload_pairs": duplicate_workloads(rows),
        "findings": findings,
        "frozen_criteria": criteria,
        "recomputed_criteria": recomputed,
        "architecture_verdict": verdict,
        "ml_status": "BLOCKED pending prospectively designed RTL telemetry "
                     "with independent ground truth; see PHASE6_FEASIBILITY.md",
    }


if __name__ == "__main__":
    print(json.dumps(analyse(), indent=2))
