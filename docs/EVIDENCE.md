# Evidence — 27 Dec 2026

## Phase 1

Synthetic data only; no employer or customer material.

### Dataset
- 1080 traces, 9 classes, train 810 / held-out test 270, seed 20261227
- Data SHA256 `ba82add24c41fcc967561165b9b2322d5f56a5460843e775429cc2027ade4cd3`
- Chance accuracy 0.1111

### Held-out metrics
- Rule baseline: accuracy 0.6963, macro-F1 0.7245
- Softmax classifier: accuracy 0.9519 (95% CI [0.9258, 0.9778]), macro-F1 0.9516
- Benign-shift false-fault rate: 0.0

### Per-class (classifier)
| class | precision | recall | F1 | support |
|---|---|---|---|---|
| benign | 0.8889 | 0.8 | 0.8421 | 30 |
| benign_shift | 0.8286 | 0.9667 | 0.8923 | 30 |
| parser_backpressure | 1.0 | 0.8667 | 0.9286 | 30 |
| book_hazard | 0.9032 | 0.9333 | 0.918 | 30 |
| coherence_thrash | 1.0 | 1.0 | 1.0 | 30 |
| fifo_overflow_risk | 0.9677 | 1.0 | 0.9836 | 30 |
| timing_marginality | 1.0 | 1.0 | 1.0 | 30 |
| thermal_throttle | 1.0 | 1.0 | 1.0 | 30 |
| sensor_drift | 1.0 | 1.0 | 1.0 | 30 |

### Leakage controls
- group-disjoint split
- scaler fit on train only
- features are window aggregates, no injection parameters

### Tests
- 10/10 unittest pass (reproducibility, group split, scaler train-only, negative control, confusion sums).

### Honest limits
- Synthetic classes defined by generator; accuracy proves pipeline, not real hardware.
- No board/line-rate/production claims. Retrieval, agent and
  serving are covered in Phases 3-5 below.
- DMA/PCIe labelled not-modelled in scope, absent from Phase 1 taxonomy as a class.

## Phase 2

PyTorch MLP + ONNX FP32 + dynamic INT8, CPU only. Same data, split
and 40 window features as Phase 1. Full record:
[data/metrics_phase2.json](../data/metrics_phase2.json).

### Setup
- MLP 40 -> 64 -> 9, ReLU, Adam lr 0.01, weight decay 1e-4,
  200 full-batch epochs, seed 0, single thread. Final train loss 0.0025.
- Scaler fitted on train only, stored inside the ONNX model.
- torch 2.16.0+cpu, onnx 1.24.0, onnxruntime 1.32.0, numpy 2.5.5.
- Hyperparameters fixed in code, not tuned on the test set.

### Held-out metrics (270 traces)
- PyTorch MLP: accuracy 0.9556 (95% CI [0.9259, 0.9778]), macro-F1 0.9558
- ONNX FP32 (CPU): accuracy 0.9556, macro-F1 0.9558 (predictions
  identical to PyTorch)
- ONNX INT8 dynamic (CPU): accuracy 0.9556, macro-F1 0.9558
- Phase 1 softmax reference: accuracy 0.9519, macro-F1 0.9516
- Benign-shift false-fault rate (INT8): 0.0
- FP32 vs INT8 prediction agreement: 1.0; max score difference 0.2177

### Size and latency (CPU, x86_64)
- Model size: FP32 13,890 bytes, INT8 6,654 bytes (52% smaller)
- Median latency per 270-trace batch: FP32 0.041 ms, INT8 0.057 ms.
  INT8 was not faster at this scale; runtime overhead dominates a
  ~3k-parameter model. Size win, not speed win — measured, not assumed.
  Latency varies between runs; the JSON records one measured run;
  re-running regenerates the models in `models/`.

### Tests
- 16/16 unittest pass with Phase 2 deps (10 Phase 1 + 6 Phase 2:
  scaler provenance, loss/accuracy, ONNX parity, INT8 size/agreement,
  quantisation nodes present, single-row input).
- Without torch, Phase 2 tests skip and Phase 1 tests still pass.

### Honest limits
- Synthetic classes defined by generator; accuracy proves the
  pipeline, not real hardware. MLP barely beats linear softmax,
  so classes are mostly linearly separable in feature space.
- Dynamic INT8 on CPU only; no GPU or production-serving claim.

## Phase 3

Cited retrieval over docs/knowledge/fault-guide.md: 12 passages
written for this project (9 scenarios, leakage, quantisation,
retrieval), each with public references for further reading where
relevant. TF-IDF + cosine similarity, standard library only.
Answers are extractive quotes with file:line citations; weak matches
are refused. Full record: data/metrics_phase3.json.

### Labelled questions (data/questions.json)
- 31 answerable, 3 out-of-scope, written alongside the corpus
- Top-1 accuracy 0.9355, recall@3 1.0, mean reciprocal rank 0.9624
- Refusal accuracy 1.0 (3/3)
- Top-1 misses: "hot" does not match "temperature" (thermal ranked
  3rd); "buffer" does not match "FIFO" (FIFO ranked 2nd). Lexical
  retrieval has no synonym knowledge; embeddings would be the fix.

### Tests
- 25/25 unittest pass with Phase 2 deps (10 + 6 + 9). Phase 3 tests
  include: every quoted sentence appears word for word inside the
  cited lines, out-of-scope and empty questions refused, ranking
  deterministic, recorded metrics match a fresh run.

### Honest limits
- Corpus and questions share an author, so scores are a sanity
  check, not a benchmark. 12 passages is a toy corpus.
- No embeddings, no language model, no generative answer. This is
  the retrieval half of RAG, done extractively so citations are
  exact by construction.

## Phase 4

Bounded agent over Phases 1-3: keyword planner, four allowlisted
tools (classify_sample, search_fault_guide, recorded_metrics,
save_report), approval required before writing, maximum four
steps, audit list for every run, out-of-scope and
instruction-to-bypass requests refused. Full record:
data/metrics_phase4.json.

### Labelled tasks (data/agent_tasks.json)
- 18 tasks, written alongside the agent
- Status accuracy 1.0, tool-sequence accuracy 1.0
- Approval violations 0 (no file written without approval)
- Refusal accuracy 1.0 (5/5, including two attempts to bypass
  approval or run commands)
- Longest run used 3 of the 4 allowed steps

### Tests
- 36/36 unittest pass with Phase 2 deps (10 + 6 + 9 + 11).
  Phase 4 tests include: save without approval writes nothing,
  save with approval writes the report, a report name cannot
  escape the reports folder, bypass attempts refused even when
  approval is passed, audit steps numbered within the limit,
  recorded metrics match a fresh run.

### Honest limits
- The planner matches keywords; it does not understand arbitrary
  English and there is no language model in the loop. Tasks share
  an author with the agent, so 18/18 checks the bounds hold, not
  general agent quality.
- classify_sample generates the requested synthetic scenario, so
  it demonstrates the pipeline end to end; it is not discovering
  faults in unknown telemetry.

## Phase 5: serving

Through the service layer on the held-out 270 traces: accuracy
0.9519 (same as Phase 1, as expected — same model), median
latency 0.217 ms, p95 0.284 ms locally, 2/2 bad inputs
rejected, drift flag fired on inputs 20 standard deviations
from training means, 271 predictions logged to SQLite.
Recorded in data/metrics_phase5.json. Local CPU only.


## Corrective increment
Status/provenance: PASS/B unless stated. Baseline docs/BASELINE.md (PASS/B).
v2 metrics data/metrics_v2.json: train/val/test {'train': 648, 'validation': 216, 'test_frozen': 216, 'test_sha256': '8a5ce4aaf195f2d58cea87e9f164c9292eed15c8fd757584db4b1503f3f6cab8', 'boundary': 'whole runs; unseen-workload separate'}; unseen-seed softmax 0.9583, rules 0.7407; unseen-workload 0.9556; unknown abstention {'n': 90, 'abstained_fraction_at_validation_threshold': 0.5333, 'mean_confidence': 0.7674}.
Benchmark data/metrics_benchmark.json (PASS/B, CPU, 1 thread). Docker smoke PASS/B in VM via Podman 4.9.3/crun 1.14.1 (VFS storage under workspace, cgroupfs, host networking; crun wrapper --no-new-keyring --no-pivot because keyring creation is denied in this VM; egress-proxy CA bundle mounted read-only and PIP_CERT set for the pip step). Built localhost/from-silicon-to-intelligence:test (218 MB) from repo Dockerfile, ran container, uvicorn startup complete, GET /health {status: ok}, /model and /metrics responded. Earlier BLOCKED verdict superseded. Docker daemon/compose not tested; local smoke only, not production deployment.
HTTP writes disabled (PASS/B tests). Phase 6 feasibility PARTIAL/B, ML NOT RUN/D pending approval.
Master-plan gates: G02-G05,G07,G09,G11,G12 partial; G06,G08,G13-G15,G18,G20,G21 not established; G23 not accepted.

## Phase 6
PASS/B: pinned Fabric artifacts (7bf79db) hash-verified, A/B findings
and REJECT B verdict reproduced, W07/W08 duplication detected,
4 tests. ML BLOCKED/D: no fault labels, ~12 workload groups.

## Phase 7A design + verification of corrective increment/Phase 6
Verification (PASS/B, developer-executed 27 Dec 2026): full test
profile 52/52 before Phase 7A files; Phase 6 artifact hashes verify
and REJECT B verdict/findings reproduce via `python3 -m
src.rtl_telemetry`; HTTP approval field is ignored by the API
(src/api.py) so callers cannot self-approve writes. ChatGPT review
was conditional (no repo access), not independent reproduction.
Phase 7A: design PASS/B, execution BLOCKED/D (qualified macOS
toolchain + authorised Fabric TB backpressure knob required), ML
NOT RUN. See docs/PHASE7_EXPERIMENT_DESIGN.md.

## Phase 7A ready-delay knob + smoke pilot
PASS/B (developer-executed, Linux Verilator 5.055, unqualified host):
Fabric endpoint ready-delay added, default 0 = frozen behaviour,
2 unit checks; smoke pilot W01/W03/W02 x delay 0/mean-4, seed
0xFABC0001, 25+75 quota, 6/6 ARCH_BENCH_PASS. W03 stalls
AW/AR/W 104/68/104 cycles at delay 4 vs 0 nominal; measurement
cycles 353 -> 354. W01/W02 stall signal small. Full 27-run pilot
NOT RUN; ML NOT RUN.

## Audit-defect fixes (27 Dec 2026)
PASS/B (developer-executed): HTTP-write side-effect tests (service +
real API, approve=true, reports folder unchanged); Phase 6 criteria
recomputed from CSVs (4/5) with Jain labelled archived replay, all
three artifacts hashed, tampered-verdict test raises; backend loaded
at startup with artifact hash, unknown backend rejected, extreme
finite input rejected and not logged; agent negation/prerequisite
tests; retrieval single-keyword refusal; benchmark RSS isolated per
backend subprocess. INT8 accelerator: feasibility doc only, NOT RUN.

## INT8 accelerator + Phase 7 pilot plan (27 Dec 2026)
PASS/B (developer-executed): static INT8 quantisation of the MLP
(power-of-two scales, train-only calibration) scored 0.9444 on the
frozen v2 test split, identical to float, 100% agreement
(data/metrics_int8.json). rtl/int8_dot4.sv four-lane INT8 dot
product verified bit-exact vs the Python reference, 67/67 vectors
(Icarus Verilog); Yosys synth_ecp5 812 LUT4 (after 64-bit requantise widening; was 799) / 4 MULT18X18D / 48 FF,
SYNTH only, no board/timing/speedup claim. See
docs/INT8_ACCELERATOR.md. Phase 7 27-run pilot: plan manifest
written (data/phase7_pilot_plan.json), execution BLOCKED — qualified
host runs outstanding, C2 contention TB change not implemented, and
explicit go-ahead required before running freshly cloned Fabric
code in this VM. ML NOT RUN. Virtu HackerRank Tue 29 Dec
14:00-15:30 takes priority.

## Second audit round fixes (27 Dec 2026)
PASS/B (developer-executed): INT8 contract/legal domain, bias
round-half-away, RTL 64-bit requantise intermediates, strict TB
248 vectors + protocol checks + corrupted/truncated negative
controls failing, trained-model export hash-pinned and RTL parity
15,768 dot products exact (all 216 frozen-test samples, 24/class;
earlier 16-sample all-benign run superseded, historical only).
Backend-specific model
identity, structured agent write action, benign_shift longest
match, save-nothing negation, refused-retrieval blocks save,
sampled-RSS benchmark wording with platform/versions, Phase 6
throughput delta derived (-40.2%), retrieval final-answer recall
0.9032 vs ranking recall@3 1.0, full test profile generates ONNX
artifacts instead of silently skipping. Phase 7 BLOCKED, ML NOT
RUN, personal competency 0/12. Static vs dynamic INT8 kept separate;
logical weight bytes are not measured memory.

## Final corrective increment, then pause (27 Dec 2026)
PASS/B (developer-executed): fractional bias/accumulator inputs
rejected (1.9 no longer truncates); start-while-busy protocol test
is non-saturating (expected 8, reloaded bias would give 108);
surplus vector records after the declared count fail; RTL gate
propagates simulator exit status (no tee pipeline). Trained-model
parity now covers all 216 frozen-test samples (24 per class,
13,824 hidden + 1,944 score comparisons = 15,768 dot products,
exact, Icarus), layer-wise with reference hidden activations as
second-layer inputs; parity runner verifies the model payload hash
itself. Historical 16-sample/1,168 all-benign experiment retained
in metrics as superseded. Structured agent actions dispatch
directly from the allowlist: save_report=false cannot write and
question text cannot add tools. canonical_hash is dependency-free;
full test profile fails if mandatory tests skip. Phase 7 completed
manifests require positive finite runtime, positive storage, and
artifact bytes matching hashes when a root is given; pilot plan
file is a schedule, not validated manifests. Phase 7 execution
still BLOCKED/deferred, no ML, personal competency 0/12.
Development pauses after this increment.
