# Phase 7A — prospective RTL telemetry pilot: design

Status: design + reduced-quota smoke only. Full 27-run execution is
BLOCKED (section 8); no ML was trained. The Fabric ready-delay knob
now exists (fabric-under-pressure be92f77, default 0 = frozen). This design
exists so the experiment is defined before any results are inspected.

## 1. Objective

Establish whether independently controlled RTL simulation conditions
produce time-windowed telemetry that could support a future
hardware-aware ML experiment (Phase 7B, not authorised). The pilot
answers a feasibility question — is there a distinguishable,
reproducible signal, at what runtime/storage cost? It must not produce
a headline ML accuracy.

Backpressure and contention are controlled operating conditions, not
hardware faults, and must not be labelled as faults.

## 2. What the existing Fabric testbench can and cannot do

Checked against dilanj123/fabric-under-pressure at commit 7bf79db:

- The canonical benchmark (`tb/cocotb/test_axi_fabric_a_benchmark.py`,
  `bench/workloads.yaml`) drives Architecture A/B with 14 frozen
  workloads, xorshift32 intent generation, 500 warmup + 5,000 retained
  completions per active manager, and writes per-transaction event
  records (JSONL) plus run summaries. Seeds genuinely change the
  stimulus (intent hashes differ per seed), although the deterministic
  endpoint makes aggregate outcomes near-identical across seeds.
- The benchmark endpoint is deterministic by design: queue depth 8 per
  target, 2-cycle read-start and B-response latency, one read beat per
  cycle, AW/AR accepted whenever the target queue has capacity. There
  is **no ready-delay / backpressure knob** in the benchmark path.
  (Historical, as first written: the knob was later added in Fabric
  be92f77, default 0 = frozen behaviour; see section 4 C1.)
  Randomised endpoint delays exist only in functional verification,
  which uses a different generator and seed family and must not be
  mixed into a performance dataset.
- The benchmark runner is qualified for a macOS Apple-Silicon host:
  `scripts/oss_cad_env.sh` pins OSS CAD Suite 20260920 with exact tool
  versions and the runner uses `.dylib`/`DYLD_LIBRARY_PATH`. It fails
  rather than selecting another toolchain. This VM's suite is a
  different release on Linux, so pilot runs cannot be executed or
  claimed from here.

Consequence: the pilot needs one small, separately authorised
testbench change in the Fabric repo (section 8) — an endpoint
ready-delay parameter in the benchmark path, defaulting to today's
deterministic behaviour so frozen results are untouched — plus runs on
the qualified host. Designing around the missing knob by relabelling
existing workloads as "conditions" would confound workload with
condition and is explicitly not the plan.

## 3. Pilot design (27 runs)

Architecture A only. Three workload families x three operating
conditions x three seeds.

Workload families (traffic shape, from the frozen definitions):

| Family | Shape | Frozen analogue |
|---|---|---|
| F1 sparse control | M0 only, sparse gaps, burst 1, QoS 8 | W01 |
| F2 bursty critical | M2 only, bursty gaps, burst 1-2, QoS 15 | W03 |
| F3 saturated DMA | M1 only, saturated gaps, burst 16, QoS 0 | W02 |

Operating conditions (applied orthogonally to each family):

| Condition | Definition |
|---|---|
| C0 nominal | Deterministic endpoint exactly as frozen (queue 8, 2-cycle latencies, ready whenever legal) |
| C1 sustained backpressure | Target AW/AR ready deasserted for a seeded geometric pause (mean 4 cycles, cap 32) after each accepted AW/AR beat, as implemented in Fabric be92f77; W ready unchanged (W may precede AW). This is address-channel admission backpressure, not R/B response delay |
| C2 contention pressure | Focal manager schedule unchanged; other two managers added as saturated competing traffic to same target S0, endpoint nominal. NOT YET IMPLEMENTED. Before any run, define competing burst sizes, gaps, read/write ratios and QoS explicitly, use independent deterministic streams for focal vs competing traffic, record configuration + intent hashes, keep measurement windows identical across C0/C1/C2, and compare the focal manager separately |

C2 changes the active-manager set, so per-manager telemetry for the
family's own manager is the primary comparison; the added managers are
recorded but are part of the condition definition, not extra samples.

Seeds: three new seeds outside the frozen benchmark family
(e.g. 0xFABC1001..0xFABC1003), recorded in the manifest. Seed is a
replicate axis, never a feature and never a split boundary on its own.

Quota: keep the frozen policy (500 warmup + 5,000 retained completions
per active manager) for the first run of each family/condition to
measure runtime and storage; only then decide whether the remaining
runs keep that quota. Do not promise a larger dataset before that
measurement exists.

## 4. Telemetry schema (derived from per-transaction events)

The benchmark already records per-transaction events. Phase 7 telemetry
is fixed-window aggregates derived from those events in this repo —
no RTL counters are proposed, so counter width/overflow/reset
semantics do not apply. If internal RTL probes are ever added, their
width, reset and overflow behaviour must be specified then, before use.

Window: 1,000 cycles, aligned to measurement start (after warmup),
per run. One row per window x manager x direction.

| Field | Unit | Definition |
|---|---|---|
| window_start_cycle | cycles | Offset from measurement start |
| requests_accepted | count | AW/AR handshakes in window |
| completions | count | B/R-last handshakes in window |
| acceptance_rate | per cycle | requests_accepted / 1000 |
| completion_rate | per cycle | completions / 1000 |
| admission_latency_p50/p95 | cycles | Presentation to AW/AR handshake, transactions accepted in window |
| completion_latency_p50/p95 | cycles | Acceptance to completion, transactions completing in window |
| stall_cycles | cycles | Cycles with valid asserted and ready deasserted on that channel |
| outstanding_mean/max | transactions | Accepted-not-completed count sampled per cycle, summarised |
| read_fraction | ratio | Read completions / all completions (manager level) |

Not available from external events, and not to be invented: internal
queue occupancy, arbiter state, per-target queue depth. Outstanding
transactions is the honest external proxy for queue pressure.
Global stall counters + retained transaction events cannot reconstruct
every exact window stall statistic (W stalls can precede AW
ownership, so are not always per-transaction). Exact cycle-window
stalls would need a small opt-in telemetry accumulator inside the
cycle engine -- not built, not claimed.

Percentiles use the frozen convention (numpy nearest-rank) and the
method is recorded in the manifest. Windows with zero samples for a
percentile record null, never 0.

## 5. Ground truth, leakage and independence

- Label = operating condition (C0/C1/C2) from the experiment manifest,
  recorded when the run is configured, before results exist. Labels
  are never derived from the telemetry they would later predict.
- Excluded from any future feature set: condition, workload family,
  seed, run ID, filenames, endpoint delay parameters, active-manager
  list (it defines C2), and any aggregate computed over the whole run
  if the claim is window-level detection.
- Independence boundary for any future evaluation: whole runs grouped
  by workload family x condition. Windows from one run are correlated
  replicates, not independent samples. Future splits must be
  leave-one-family-out and/or leave-one-condition-out; random window
  splits are leakage.
- Effective sample size is stated as runs and groups (27 runs, 9
  groups), never as window rows.

## 6. Manifest

Every run gets one manifest record validated by
`src/phase7_manifest.py`, with planned and completed records
validated separately (planned: no artifact hashes/runtime yet;
completed: real hashes, measured runtime/storage, functional pass): experiment ID,
source repo/commit, architecture, workload family, condition and its
parameters, seed, quota, toolchain versions, artifact paths and
SHA256 hashes, runtime seconds, storage bytes, functional-check
result, and the telemetry schema version. A run without a valid
manifest is not data.

## 7. Acceptance gates

| Gate | Requirement | Status |
|---|---|---|
| P7A-01 | Qualified simulator/toolchain identified | PASS/B design: OSS CAD Suite 20260920, macOS host (Fabric scripts); execution BLOCKED here |
| P7A-02 | Source revision and configuration pinned | PASS/B design: Fabric 7bf79db, this document |
| P7A-03 | Experiment defined before inspecting results | PASS/B: this document, no runs yet |
| P7A-04 | Independent conditions and workload families | PARTIAL/B: defined; C1 needs TB knob |
| P7A-05 | Seed variation changes stimulus | PASS/B by construction (xorshift intents); to re-verify per run via intent hash |
| P7A-06 | Telemetry semantics documented | PASS/B: section 4 |
| P7A-07 | Functional verification remains valid | NOT RUN: benchmark assertions must pass on every pilot run |
| P7A-08 | Labels excluded from predictive inputs | PASS/B design: section 5 |
| P7A-09 | Runtime and storage measured | NOT RUN: measure on first run per family/condition |
| P7A-10 | Dataset feasibility report | NOT RUN: after pilot execution |

## 8. Prerequisites and stop rules

Execution needs, separately authorised:

1. [Done, Fabric be92f77] A Fabric-repo testbench change adding the
   C1 endpoint ready-delay parameter (default = frozen deterministic
   behaviour). Still outstanding: C2 contention change, opt-in
   window telemetry, and validated planned manifests generated from
   the schedule (`data/phase7_pilot_plan.json` is an experiment
   schedule, not a collection of validated manifests).
2. Runs on the qualified macOS host with OSS CAD Suite 20260920, or a
   newly qualified toolchain recorded as such — not silent substitution.

Stop and request a decision if: seed replicates remain near-identical
under C1 (no signal to learn), runtime/storage per run makes 27 runs
impractical, functional assertions fail under backpressure (that is a
Fabric bug report, not dataset material), or conditions cannot be
applied orthogonally to families.

Phase 7B (any ML) requires a separate decision after the P7A-10
feasibility report, with deterministic rules as the first baseline.

## 9. Current blockers (27 Dec 2026 audit)

Execution remains BLOCKED: (1) qualified macOS host runs outstanding
(Linux smoke was unqualified, reduced quota); (2) C2 contention TB
change not implemented; (3) explicit go-ahead required before
executing freshly cloned Fabric code in Muse's VM; (4) exact
window-level stall telemetry not yet justified by current collection
(section 4). Do not run the full pilot or train ML until Dilan
authorises each. Virtu HackerRank Tue 29 Dec 14:00-15:30 first.
