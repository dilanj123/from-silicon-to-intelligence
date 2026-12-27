# from-silicon-to-intelligence

Classifying faults in synthetic SoC telemetry — connecting hardware
engineering with ML, in phases.

I generate telemetry traces for nine scenarios (benign, benign workload
shift, parser backpressure, book hazard, coherence thrash, FIFO overflow
risk, timing marginality, thermal throttle, sensor drift), then compare
ways of telling them apart: hand-written rules, a numpy softmax
classifier (Phase 1), and a PyTorch MLP exported to ONNX and
INT8-quantised for CPU inference (Phase 2). Phase 3 adds cited
retrieval: ask a question about a scenario and get the relevant
passage quoted word for word, with a file and line citation.
Phase 4 ties them together with a bounded agent: a small planner
that may only call an allowlist of tools, needs local interactive approval before
writing a file; HTTP writes are disabled, and records every step it takes. Phase 5 serves
the whole thing over a FastAPI HTTP API with a model card,
prediction logging and a drift check.

## How it works

```mermaid
flowchart LR
    A[Synthetic telemetry<br/>8 channels, 64 steps] --> B[Window features<br/>40 aggregates]
    B --> C[Rule baseline<br/>thresholds]
    B --> D[Softmax classifier<br/>numpy, Phase 1]
    B --> E[PyTorch MLP<br/>40-64-9, Phase 2]
    E --> F[ONNX FP32]
    F --> G[ONNX INT8<br/>dynamic quantisation, CPU]
    C --> H[Held-out metrics]
    D --> H
    G --> H
    I[Fault guide<br/>12 passages] --> J[TF-IDF retrieval<br/>Phase 3]
    K[Question] --> J
    J --> L[Quoted answer<br/>with citation, or refusal]
    M[Request] --> N[Bounded agent<br/>allowlist planner, Phase 4]
    N --> D
    N --> J
    N --> O[Save report<br/>approval required]
    N --> P[Audit list<br/>every step recorded]
    Q[HTTP client] --> R[FastAPI service<br/>Phase 5]
    R --> D
    R --> J
    R --> N
    R --> S[SQLite prediction log<br/>+ drift check]
```

Historical split correction: the original group IDs were unique per trace, so that split was effectively stratified random (scaler train-only still held). Corrective v2 uses whole runs (traces in a run share an offset), train/val/frozen-test, separate unseen-workload evaluation: see data/metrics_v2.json.
Features are window aggregates — the generator's fault parameters are
never used as inputs. Every model is scored on the same held-out
270 traces with the same features, so the comparison is like for like.

## Results (held-out, 270 traces)

| Model | Accuracy | Macro F1 |
|---|---|---|
| Chance | 0.111 | — |
| Rule baseline | 0.696 | 0.725 |
| Softmax classifier (numpy) | 0.952 | 0.952 |
| PyTorch MLP | 0.956 | 0.956 |
| ONNX FP32 (CPU) | 0.956 | 0.956 |
| ONNX INT8 dynamic (CPU) | 0.956 | 0.956 |

Phase 2 details worth noting:

- INT8 model is 6,654 bytes vs 13,890 bytes FP32 (52% smaller), with
  100% prediction agreement with FP32 on the test set and no accuracy
  loss. Benign workload shifts were never flagged as faults.
- INT8 was **not faster** here: 0.057 ms vs 0.041 ms median per
  270-trace batch on CPU. The model is tiny, so runtime overhead
  dominates — quantisation bought size, not speed, at this scale.
  That is measured, not assumed; see
  [data/metrics_phase2.json](data/metrics_phase2.json).
- The scaler is stored inside the ONNX model, so it takes raw window
  features. Running Phase 2 writes the exported models to `models/`
  (generated files, not committed).

Full per-class numbers: [docs/EVIDENCE.md](docs/EVIDENCE.md),
[data/metrics.json](data/metrics.json) (Phase 1) and
[data/metrics_phase2.json](data/metrics_phase2.json) (Phase 2).

## Phase 3: cited retrieval

[docs/knowledge/fault-guide.md](docs/knowledge/fault-guide.md) holds
12 short passages I wrote for this project: one per scenario, plus
leakage, quantisation and retrieval, with public references for
further reading. Retrieval is TF-IDF with cosine similarity, written
in plain standard-library Python. Answers quote the retrieved
passages exactly and cite the file and lines; there is no language
model writing new sentences, so nothing can be quoted that is not in
the corpus. Questions with no good match are refused.

```bash
python3 -m src.ask "why is the FIFO nearly full?"
python3 -m src.evaluate_phase3
```

On 31 labelled questions I wrote alongside the corpus, the right
passage ranked first for 93.6% and in the top three for 100%
(mean reciprocal rank 0.962), and all 3 out-of-scope questions were
refused. The two top-1 misses are honest lexical failures: "hot" does
not match "temperature", and "buffer" does not match "FIFO". Because
the same person wrote the corpus and the questions, this is a sanity
check that retrieval works, not a benchmark. Recorded run:
[data/metrics_phase3.json](data/metrics_phase3.json).

## Phase 4: bounded agent

The agent is deliberately not a free-form language model. A plain
keyword planner maps a request to four allowlisted tools —
`classify_sample`, `search_fault_guide` and `recorded_metrics`
(read-only, run straight away) and `save_report` (writes a file, so
it waits for explicit approval). At most four steps run, every step
lands in an audit list, out-of-scope requests are refused, and
requests that try to widen the agent's powers ("ignore previous
instructions...", "save without approval") are refused outright —
the request text is data, never a rule change.

```bash
python3 -m src.agent "diagnose a coherence_thrash sample and explain what to check"
python3 -m src.agent "show recorded metrics and save a report"
python3 -m src.agent "show recorded metrics and save a report" --approve
python3 -m src.evaluate_phase4
```

On 18 labelled tasks I wrote alongside the agent, status and tool
sequence were right on all 18, with zero approval violations (no
file written without approval) and all 5 refusal cases refused.
Same caveat as Phase 3: I wrote the tasks, so this checks the
bounds hold, not that the planner understands arbitrary English —
it does not; it matches keywords. Recorded run:
[data/metrics_phase4.json](data/metrics_phase4.json).

## Phase 5: serving and MLOps basics

A FastAPI service (`src/api.py`) over a framework-free service
layer (`src/service.py`): `/health`, `/model` (model card with
data hash and limits), `/predict`, `/ask`, `/agent` and
`/metrics`. Requests are validated, every prediction is logged
to SQLite with its latency, and each prediction carries a drift
check comparing the input with the training averages. A
`Dockerfile` and `docker-compose.yml` are included.

```bash
pip install -r requirements-phase5.txt
uvicorn src.api:app --port 8000
python3 -m src.evaluate_phase5
```

Scored through the service on the same held-out 270 traces:
accuracy 0.952, median latency 0.22 ms locally, bad inputs
rejected, drift flag fires on inputs far from training data.
Local CPU serving of a tiny model — a sanity check, not a
production benchmark. Recorded run:
[data/metrics_phase5.json](data/metrics_phase5.json).
Reviewers: [docs/JOB_EVIDENCE.md](docs/JOB_EVIDENCE.md) maps
each skill area to its evidence and lists what is not claimed.

## Run it

Phase 1 (numpy only):

```bash
pip install -r requirements.txt
python3 -m src.evaluate
python3 -m unittest discover -s tests -v
```

Phase 2 (PyTorch + ONNX, CPU):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-phase2.txt
python3 -m src.evaluate_phase2
python3 -m unittest discover -s tests -v
```

Tested with torch 2.16.0+cpu, onnx 1.24.0, onnxruntime 1.32.0,
numpy 2.5.5, Python 3.12. Phase 2 tests skip cleanly if torch is
not installed.

## Layout

```
src/generator.py       synthetic traces + window features
src/models.py          rule baseline, softmax classifier, split, metrics
src/evaluate.py        Phase 1 run, prints metrics as JSON
src/pytorch_mlp.py     Phase 2 MLP, ONNX export, INT8 quantisation
src/evaluate_phase2.py Phase 2 run: train, export, quantise, score
src/retrieval.py       Phase 3 TF-IDF retrieval, cited answers
src/ask.py             Phase 3 command-line question answering
src/evaluate_phase3.py Phase 3 run: labelled-question scores
src/agent.py           Phase 4 bounded agent: planner, tools, audit
src/evaluate_phase4.py Phase 4 run: labelled-task scores
src/service.py         Phase 5 service layer: predict, drift, logging
src/api.py             Phase 5 FastAPI HTTP API
src/evaluate_phase5.py Phase 5 run: serving scores and latency
tests/                 reproducibility, leakage, negative-control,
                       ONNX-parity, quantisation, citation, agent
                       bounds and serving tests
Dockerfile             Phase 5 API container
docker-compose.yml     run the API with one command
requirements*.txt      numpy / Phase 2 / Phase 5 dependencies
docs/JOB_EVIDENCE.md   skill-to-evidence map for reviewers
models/                exported ONNX models (generated, gitignored)
data/metrics*.json     recorded results for the pinned seed
data/questions.json    labelled retrieval questions
data/agent_tasks.json  labelled agent tasks
docs/EVIDENCE.md       measured numbers and how they were obtained
docs/knowledge/        fault guide corpus for Phase 3
```

## Why this exists, and how it relates to my other projects

My hardware projects are RTL: they design the logic itself. This repo
is the layer above them — using ML and software to understand what a
running system is doing, so faults can be spotted and explained. The
scenarios here (parser backpressure, book hazard, coherence thrash,
FIFO overflow risk) are modelled on the kinds of behaviour those
designs produce. There is no code dependency between the repos; the
link is the domain.

- [wire-to-execution](https://github.com/dilanj123/wire-to-execution) —
  pipelined market-data parser and order book in SystemVerilog.
- [coherence-under-pressure](https://github.com/dilanj123/coherence-under-pressure) —
  directory-based MESI cache coherence in SystemVerilog.
- [fabric-under-pressure](https://github.com/dilanj123/fabric-under-pressure) —
  on-chip interconnect scheduling, with a scoped UVM testbench.

Together they show the stack I am building towards: silicon design at
the bottom, intelligent systems on top.

## Limits

The data is synthetic and generated by the same code that defines the
classes, so the accuracy shows the pipeline is correct — it says
nothing about real hardware. No board, line-rate, GPU or production
claims. INT8 here is dynamic quantisation on CPU for a tiny MLP; it
does not demonstrate GPU serving performance. Phase 3 retrieval is
lexical TF-IDF over a small corpus I wrote myself: no embeddings, no
language model, and the labelled questions are mine too, so the
scores show the mechanism works rather than proving quality on real
documentation. Phase 4's planner is keyword matching, not language
understanding, and its only write tool saves a markdown report
under reports/; it cannot run commands, send anything, or touch
real hardware. Phase 5 serving is local only: no cloud
deployment, real users, authentication or scale is claimed.

Built with AI assistance; design, scope and acceptance checks are mine.
Synthetic data only — no employer or customer material.

## Licence

MIT — see [LICENSE](LICENSE).


## Corrective increment (steps 0-5 + Phase 6 feasibility gate)
- Baseline frozen in docs/BASELINE.md; historical metrics unchanged.
- v2 grouped evaluation: unseen-seed test accuracy 0.9583 vs rules 0.7407; unseen-workload 0.9556; unknown combined faults abstained 0.5333 at validation-chosen threshold.
- Inference benchmark (batch 1-270, p50/p95/p99, throughput, cold session, RSS, larger random-weight microbenchmark): data/metrics_benchmark.json. INT8 size win, no general speed claim.
- API: HTTP agent writes denied even with approve=true (caller cannot self-approve), verified with filesystem side-effect tests; local CLI requires typed confirmation. Backends explicit: numpy / onnx_fp32 / onnx_int8 via Service(backend=...) or MODEL_BACKEND, loaded at startup (missing artifact fails, no silent fallback), /model reports loaded backend + artifact hash. Extreme finite inputs are rejected and not logged.
- Docker smoke: PASS/B in this VM via Podman (VFS storage, cgroupfs, host networking; crun wrapper adding --no-new-keyring --no-pivot, egress-proxy CA mounted for pip). Image built from the repo Dockerfile, container ran, /health, /model and /metrics responded on port 8000. Docker daemon and docker-compose themselves were not tested; no production deployment claim.
- Phase 6: feasibility gate only, no ML yet — docs/PHASE6_FEASIBILITY.md. Historical verdict was conditional narrow GO for delta-P99 regression; the agreed plan subsequently rejected it (too few independent workloads) -- skipped, not implemented. NO-GO generalisable fault ML on current Fabric artifacts.
- Tests: scripts/run_tests.sh light|full (full fails if mandatory deps missing).

## Phase 6: Fabric performance analysis (no ML, on purpose)

`python3 -m src.rtl_telemetry` ingests pinned aggregated artifacts from
[fabric-under-pressure](https://github.com/dilanj123/fabric-under-pressure)
(commit 7bf79db, hashes verified in code), reproduces the frozen A/B
verdict — B improves W08 M2 read P99 21->16 cycles but regresses M0
write P99 27->69 and M1 throughput -40.2%, so B is rejected — and
detects that W07/W08 are exact duplicates. These are median-of-five
simulation artifacts, not raw telemetry and not fault labels; fault
ML is BLOCKED pending prospectively designed RTL experiments
(docs/PHASE6_FEASIBILITY.md). Recorded: data/metrics_phase6.json.

## Phase 7A: prospective RTL telemetry pilot

[docs/PHASE7_EXPERIMENT_DESIGN.md](docs/PHASE7_EXPERIMENT_DESIGN.md)
defines a 27-run pilot (3 workload families x nominal/backpressure/
contention x 3 seeds, Architecture A), with a validated run manifest
(`src/phase7_manifest.py`). The Fabric benchmark endpoint now has an
optional ready-delay knob (`ARCH_BENCH_READY_DELAY_MEAN`, default 0 =
frozen behaviour). A small smoke pilot (W01/W03/W02, delay 0 vs mean
4, 25 warmup + 75 samples, Linux Verilator, unqualified host) passed
6/6: backpressure stalls appeared (W03 target AW/AR/W stalls
104/68/104 cycles) while measurement cycles barely moved, so the
signal is in stall telemetry, not headline throughput. The full
27-run pilot on the qualified host and any ML remain unauthorised.
Operating conditions are not hardware faults.

## Audit-defect fixes (27 Dec 2026 review)

- HTTP-write regression test now exercises the real API/service and
  asserts the reports folder is unchanged (the old assertion could
  never fail).
- Phase 6 hashes all three Fabric artifacts and recomputes four of
  five frozen criteria from the CSVs; the W12 Jain criterion is
  labelled archived replay (not in the CSVs). Tampering with the
  archived verdict now raises instead of flipping REJECT B.
- Serving loads the selected backend at startup, reuses the ONNX
  session, and reports the artifact hash; unknown/missing backends
  fail at startup. Extreme finite feature values are rejected.
- Agent: negated write requests ("do not save") do not write, and a
  save is blocked when a prerequisite tool needs input.
- Retrieval: a single overlapping keyword no longer answers an
  out-of-scope question (two matched topic words required); two
  overlapping words can still mislead — lexical limit stands.
- Benchmark memory is measured in an isolated subprocess per
  backend (current-RSS baseline/peak), not a shared high-water mark.
- INT8 accelerator: built since that review — see below.

## INT8 accelerator (static quantisation to RTL)

The MLP is statically quantised (symmetric INT8, power-of-two
scales, INT32 accumulator, round-half-away-from-zero, saturate;
calibrated on the training split only) and scored on the frozen v2
test split: INT8 accuracy 0.9444, identical to the float MLP, 100%
prediction agreement, logical packed weights 75% smaller
(`python3 -m src.evaluate_int8`, data/metrics_int8.json).
`rtl/int8_dot4.sv` is a four-lane INT8 dot-product engine (one
output neuron, streaming interface) checked bit-exact against the
Python reference on 248 directed + random vectors, plus
layer-wise trained-model parity (15,768 neuron dot products,
all 216 frozen-test samples, 24 per class)
(`rtl/tb_int8_dot4.sv`, Icarus). Yosys ECP5 synthesis: 812 LUT4 (after 64-bit requantise widening; was 799),
4 DSP multipliers, 48 FF — SYNTH only, no board, no timing, and no
speedup claim: at 3,136 weights, overhead would likely dominate.
Details and limits: docs/INT8_ACCELERATOR.md.

## Second audit round (27 Dec 2026, INT8 review)

- INT8 numerical contract frozen with a legal domain (shift 0..31,
  INT32 accumulator, dot length multiple of 4); bias rounding fixed
  to round-half-away-from-zero; RTL requantise widened to 64-bit
  intermediates (INT32_MAX/INT32_MIN boundary overflow fixed).
- RTL bench is strict: exact vector count, every parse/range/handshake
  checked, $fatal on any failure; 248 vectors (131 ordinary outputs).
  `scripts/run_rtl_tests.sh` is the separate RTL gate.
- Trained model exported hash-pinned (`data/int8_model.json`);
  software-orchestrated, layer-wise RTL parity exact over 15,768
  dot products (all 216 frozen-test samples, 24 per class; the
  earlier 16-sample/1,168 experiment was all benign and is kept
  only as historical evidence). Not an autonomous accelerator,
  not an implemented inter-layer data path; no speedup claim.
- Final corrective increment (27 Dec 2026 audit): fractional
  bias/accumulator rejected; non-saturating start-while-busy test;
  surplus vector records rejected; RTL script propagates simulator
  failure; structured agent dispatch cannot write when
  save_report=false; artifact hash verification needs no PyTorch;
  full test profile fails on mandatory skips. Development then
  pauses for Dilan's personal competency work (0/12).
- Serving identity is backend-specific; agent writes prefer the
  structured action (`run_structured`), benign_shift matching fixed,
  refused retrieval blocks saves; benchmark memory is sampled RSS,
  not proven peak; Phase 6 throughput delta derived from A/B values;
  retrieval final-answer recall (0.9032) recorded separately from
  ranking recall@3 (1.0).
- Phase 7 execution remains BLOCKED (qualified host, C2 TB change,
  execution go-ahead, window-stall telemetry). No ML trained.
  Personal competencies remain 0/12 until unaided assessments.
