# Phase 6 feasibility gate — Fabric artifacts for from-silicon-to-intelligence

Date inspected: 2026-12-27. Scope: inventory/feasibility only. No ML was run and
neither `~/workspace/from-silicon-to-intelligence` nor any Fabric clone was edited.
No Phase 6 specification was found in the from-silicon-to-intelligence repo
(README covers Phases 1–5, synthetic telemetry; Fabric is linked as a sibling
project with "no code dependency"), so this gate assumes Phase 6 means
"replace/augment synthetic telemetry with real Fabric-under-pressure simulation
artifacts" and tests whether that is honestly supportable.

## Verdict

**CONDITIONAL GO for a narrow, honestly-scoped study; NO-GO for a
generalisable ML claim on the artifacts as they stand.**

- Feasible now, with no new simulation: a *configuration → outcome* regression
  on the frozen A/B benchmark, e.g. predict Δ admission P99 (B − A) or B
  admission P99 per workload×manager×direction from pre-run workload
  configuration only, evaluated leave-one-workload-out, reported as
  interpolation over 12 effectively distinct frozen workloads on one
  deterministic endpoint model — explicitly not a predictor for unseen
  fabrics, workloads, or hardware.
- Not feasible now: fault/scenario classification like Phases 1–2 (no fault
  labels; functional runs are all PASS), per-transaction modelling of the
  canonical benchmark (raw canonical run directories are absent from this
  clone), timing-closure classification (deterministic threshold, see below),
  or any claim of generalisation beyond the frozen workload set. Those need
  new simulation runs (more workloads/seeds, randomised endpoint delays,
  injected faults) on a host with the pinned OSS CAD Suite — the Fabric
  README records reproduction on a qualified macOS Apple-Silicon host, and
  the runners fail rather than select another toolchain.

## 1. Clone inventory (workspace)

Six `fabric-under-pressure` directories exist under
`~/workspace/goals/hardware-portfolio-master-plan/`; only one is a full repo:

| Path | Files | CSVs | Size | Git HEAD | Nature |
|---|---:|---:|---:|---|---|
| `clones/fabric-under-pressure` | 1,281 | 26 | ~166 MB | `7bf79db` (2026-12-22, "Add MIT license"), `README.md` modified in worktree | **Canonical clone** — full RTL/tb/bench/results tree, origin `dilanj123/fabric-under-pressure` |
| `repo-archive/fabric-under-pressure` | 49 | 12 | ~2 MB | not a git repo | Portfolio-audit archive only (audit CSVs/MD, no results/) |
| `audit-stage/fabric-under-pressure` | 3 | 0 | ~0 | not a git repo | Staging (README/docs/results stubs) |
| `fabric-stage` | 2 | 0 | ~0 | not a git repo | Staging |
| `fabric-under-pressure-trim-stage` | 1 | 0 | ~0 | not a git repo | README only |
| `fabric-under-pressure-diagram-stage` | 1 | 0 | ~0 | not a git repo | README only |

All numbers below are from the canonical clone. Its `AGENTS.md` requires
tool evidence for any performance claim and a frozen A/B comparison — Phase 6
must not re-tune or re-label the frozen D045 experiment (B rejected: M1
throughput −40.2%, M0 write admission P99 27→69 cycles on W08).

## 2. CSV inventory (canonical clone, 26 CSVs)

### 2a. Benchmark / measurement CSVs (the only ML-relevant ones)

| File (under `results/processed/`) | Rows | Cols | Unit of a row |
|---|---:|---:|---|
| `ab_comparison/matched_per_seed.csv` | 5,890 | 11 | long format: workload×seed×manager×direction×metric (19 metrics), columns `A`, `B`, deltas, sample counts |
| `ab_comparison/matched_median_of_five.csv` | 1,178 | 9 | same, median over 5 seeds (derived — do not pool with per-seed) |
| `ab_comparison/manager_aggregate_throughput_per_seed.csv` | 155 | 7 | workload×seed×manager, A/B bytes/cycle (`percent_delta_vs_A` is in **percent units**, e.g. −40.5 means −40.5%) |
| `ab_comparison/manager_aggregate_throughput_median.csv` | 31 | 7 | median-of-five version (derived) |
| `ab_comparison/run_matrix.csv` | 140 | 10 | architecture×workload×seed run record: intent SHA-256, active managers, warmup 500, measured 5,000/manager, measurement cycles, XML PASS |
| `ab_comparison/ppa_route_comparison.csv` | 110 | 16 | architecture×frequency (50–200 MHz, 11 points)×route seed 1–5: achieved MHz, critical-path delay, WNS, timing_clean, resources, critical endpoints |
| `arch_a_measurement/latency_throughput.csv` | 310 | 42 | **Architecture A only**, wide format: workload×seed×manager×direction with admission/first-response/accepted/end-to-end percentiles, stall counters, payload |
| `arch_a_measurement/route_summary.csv` | 55 | 15 | A-only route sweep (subset of PPA comparison) |
| `architecture_b_functional/seed_results.csv` | 10 | 22 | B functional random: operations {512, 2048}×seed, all PASS, stall/response counters |
| `oracle_edge_repair/functional_matrix.csv` | 20 | 21 | A/B×operations×seed functional, all pass (1 testcase, 0 failures) |
| `gate5_reproduction/ab_comparison/{matched_per_seed,matched_median_of_five,run_matrix,ppa_route_comparison}.csv` | same as above | — | Reproduction copies: `matched_per_seed` and `run_matrix` are **byte-identical** (SHA-256 match) to `ab_comparison/`; PPA differs. Pooling them would double-count identical runs. |

### 2b. Non-measurement CSVs (exclude from any dataset)

12 `portfolio_audit/` CSVs (claim/evidence matrix, semantic review, generated
provenance/tracked-file/raw-artifact audits, duplicate groups, etc.) — audit
metadata about files, not telemetry. The archive clone contains only these.

### 2c. Non-CSV artifacts worth noting

- `bench/workloads.yaml` — frozen workload definitions (the legitimate
  pre-run feature source, §4).
- `results/processed/ab_comparison/matched_run_details.json` (70 workload×seed
  pairs), `d045_evaluation.json` (5 frozen criteria), `key_event_traces.json`
  (representative W08 P99 transactions — anecdotes, not a dataset).
- Raw canonical benchmark directories (`results/raw/arch_a_matched_v2`,
  `arch_b_full_v1`, PPA roots) are **absent** from this clone — README/summary
  state raw logs remain on the measurement host. So no per-transaction
  canonical data, no re-windowing, no new metrics can be derived here.
- `results/raw/portfolio_audit_pr2_{A,B}/` — qualification-only transaction
  JSONL: 6 workloads (W01, W02, W07, W08, W12, W13) × 1 seed (`0xFABC0001`)
  × 2 architectures, reduced quota (warmup 25, samples 75 vs canonical
  500/5,000), explicitly "not mixed into canonical results". ~1,864 (A) /
  ~2,702 (B) transaction records total. Usable at most as a schema example;
  a single seed and reduced quota cannot support a per-transaction model.
- Gate-3 functional `events.jsonl` (5 seeds × {512, 2048} ops, ~7.7k–31.6k
  events each) — randomised functional verification with stalls/resets, a
  different generator and seed family (`0xA3F30001`–`05`); no performance
  labels and no fault labels (all PASS). Mixing these with benchmark rows
  would conflate two experiments.

## 3. Workloads and seeds

- 14 frozen workloads W00–W13 (`bench/workloads.yaml`, frozen before the A/B
  comparison): W00 idle (no metrics), W01–W03 single-manager (M0 control
  sparse / M1 DMA saturated / M2 critical bursty), W04 balanced mixed
  (25% secondary target), W05/W06 two-manager mixes, W07 all-saturated,
  W08 adversarial starvation (QoS override M0=12, M1=0, M2=15), W09 read-heavy
  80/20, W10 write-heavy 20/80, W11 mixed 50/50, W12 equal-demand fairness
  (burst 1, QoS 8/8/8), W13 parallel-target split. Manager classes: M0 burst
  1/QoS 8, M1 burst 16/QoS 0, M2 burst 1–2/QoS 15. Endpoint is a
  deterministic model (queue depth 8, 2-cycle read-start/B latency, 1 R
  beat/cycle); randomised delays exist only in functional verification.
- Benchmark seeds: exactly 5, `0xFABC0001`–`0xFABC0005`, xorshift32, one state
  per seed, never reseeded within a scenario; 500 warmup + 5,000 retained
  completions per active manager. The same 5 seeds are reused for every
  workload and both architectures (intent SHA-256 identical A/B for all 70
  workload×seed pairs — a properly paired design, but not independent draws).
- PPA route seeds 1–5 are a different seed family (place-and-route), and
  functional seeds `0xA3F30001`–`05` a third. None should be pooled as if one
  sample.

## 4. Independence — effective sample size is far smaller than row counts

- 5,890 long rows = 310 cells (workload×seed×manager×direction) × 19 metrics.
  The 310 cells come from 65 non-idle workload×seed pairs (13 workloads × 5
  seeds), each cell sharing its run with up to 5 sibling cells. There are
  only **62 workload×manager×direction combinations**, each with 5 seed
  replicates.
- Seed replicates are near-duplicates: for A admission P99, the across-seed
  range is 0 cycles in 57/62 combinations, ≤2 in 61/62 (worst 6, W04 M2
  read). The deterministic endpoint makes outcomes almost a pure function of
  workload configuration. Treating 310 (or 5,890) rows as independent would
  fabricate precision; honest n ≈ 62 combinations (56 after de-duplication,
  next point), clustered in 12–13 workloads.
- **W07 and W08 are exact duplicates**: all 570 A/B metric cells identical
  (the W08 QoS override preserves the priority ordering M2 > M0 > M1, so
  behaviour is unchanged). Effective distinct workloads = 12, distinct
  combinations = 56. Any split that puts W07 in train and W08 in test leaks
  the answer verbatim.
- Single-manager and equal-QoS workloads have A = B exactly (W01, W02, W03,
  W12: all admission-P99 cells identical; 115/310 cells overall have Δ=0).
  Architecture is unidentifiable there by construction.
- Median-of-five files and the gate5 reproduction copies are deterministic
  re-expressions of the same runs — including them alongside per-seed rows
  is duplication, not more data.
- A-only wide CSV vs A/B long CSV asymmetry: stall counters, write-phase and
  payload-bytes columns exist only for A in processed form; B has only the
  19 matched metrics. Feature sets must be built from the matched metrics or
  from `workloads.yaml`, not from A-only columns when predicting B outcomes.

## 5. Leakage risks (must be designed out)

1. **Same-run aggregate leakage**: predicting admission P99 from admission
   P50/P95/max, end-to-end/response percentiles, payload bytes/cycle,
   measurement cycles, sample counts, or stall counters of the same run —
   these are computed from the same 5,000 completions and mechanically
   determine/constrain the target. Only pre-run configuration features are
   legitimate: active managers, per-manager gap mode, read %, burst beats,
   QoS values, target policy, manager, direction, architecture.
2. **Workload-label leakage**: workload ID (or any one-hot of it) encodes the
   full configuration; with 5 near-identical seed replicates, random
   row-wise CV would memorise workload means and report spurious accuracy.
   Splits must be grouped: leave-one-workload-out (with W07/W08 grouped
   together) for workload generalisation, or leave-one-seed-out if the claim
   is only seed robustness — and the claim must match the split.
3. **Delta-column leakage**: `absolute_delta_B_minus_A` / `percent_delta_vs_A`
   and the B column itself must never be features when the target is a B
   outcome or a delta (and vice versa). Note percent deltas are in percent
   units, not fractions — a silent 100× error if assumed otherwise.
4. **PPA determinism**: in `ppa_route_comparison.csv`, achieved MHz takes
   only 10 distinct values (2 architectures × 5 route seeds) repeated across
   all 11 frequency targets; `timing_clean` is a deterministic threshold of
   target vs achieved. Including achieved MHz, critical-path delay or WNS as
   features makes timing_clean trivially leaked; excluding them leaves a
   2×5 threshold lookup. Either way it is not an ML problem.
5. **Functional all-PASS**: `seed_results` (10/10 PASS) and
   `functional_matrix` (20/20 pass) have no negative class; any
   pass/fail classifier is infeasible and any "anomaly" label would be
   invented.
6. **Scaler/feature fitting** must be train-fold only (as Phases 1–2 already
   do), and seed identity must not be a feature (5 fixed seeds, reused
   everywhere; seed-as-feature memorises replicates).

## 6. Target feasibility

| Candidate target | Unit / n | Feasible? | Notes |
|---|---|---|---|
| Δ admission P99 (B−A), regression from config | 62 combos (56 dedup), 5 seed replicates | **Yes, narrow** | Real signal: Δ≠0 in 195/310 cells; B worse by ≥5 cycles in 104, better by ≥5 in 25. Report LOWO error vs workload-mean and Δ=0 baselines. |
| B admission P99, regression from config (+A P99 as feature only if framed as "given A measured") | 62 combos | Yes, narrow | A P99 is a legitimate paired measurement, but then the claim is "predict B from A + config", not from config alone. Choose one framing and state it. |
| Tail-risk class, e.g. B admission P99 > 27 cycles | 105/310 cells positive | Borderline | Positives concentrate in W04/W07/W08/W09/W11 (and M2 never: 0/100) — a rule on manager+QoS ordering likely matches any model; only worth it as a baseline-comparison exercise, threshold must be predeclared (27 = A W08 M0-write P99 / D045-adjacent, not tuned). |
| Throughput Δ% per manager | 155 rows = 31 combos × 5 seeds | Yes, narrow | Range −46.9% (W10 M0) to +162.6% (W07/W08 M2); 43/155 exactly 0. Same grouping rules; percent-unit caveat. |
| Workload classification from metrics | 13 classes | **No (circular)** | Metrics are near-deterministic functions of the workload definition; high accuracy would prove nothing. |
| Architecture (A vs B) classification from metrics | 310 cells | **No** | Identical distributions on W01–W03/W12 by construction; elsewhere it re-derives the QoS policy. |
| Fault/scenario classification (Phase 1–2 analogue) | — | **No** | No fault injection or fault labels exist in Fabric artifacts. |
| Timing-clean classification | 110 rows | **No** | Deterministic threshold (§5.4). |
| Per-transaction latency model | 12 qualification runs, 1 seed | **No** | Reduced quota, single seed, explicitly non-canonical; canonical raw data absent. |
| Pass/fail prediction | 10–20 rows, all pass | **No** | No negative class. |

## 7. Conditions for a defensible Phase 6 (if it proceeds)

1. Predeclare target, features (config-only, from `bench/workloads.yaml`),
   baselines (Δ=0, workload-mean, simple rule), and grouped split
   (leave-one-workload-out, W07+W08 as one group; de-duplicate or keep both
   in the same fold) before fitting anything.
2. Aggregate seed replicates (median) or model them as replicates — never
   count 310/5,890 rows as independent samples; state effective n = 56
   distinct combinations across 12 distinct workloads.
3. Copy (not move/edit) the needed CSVs into from-silicon-to-intelligence
   with source commit `7bf79db`, file hashes, and the frozen-D045 caveat;
   exclude audit CSVs, median/reproduction duplicates, and A-only columns
   from B-target features.
4. Frame results as interpolation over the frozen workload set on a
   deterministic endpoint model. No claims about unseen workloads, other
   fabrics, production memory, or silicon.
5. Anything stronger (generalisable model, fault classification,
   per-transaction) requires new runs: additional workloads spanning the
   config space, more seeds, randomised endpoint delays, and/or fault
   injection — on the qualified host with the pinned toolchain, as a new
   predeclared experiment, not a re-analysis of D045.

## 8. What was not checked

- Whether the canonical raw benchmark directories exist on the measurement
  host (they are absent in this workspace clone; README says they remain
  local to that host).
- GitHub remote state vs local clone `7bf79db` (no fetch performed; worktree
  `README.md` modification left untouched).
- Contents of the 166 MB clone beyond CSVs/JSON/workload definitions and
  top-level docs (RTL/formal/logs inventoried by directory only).
