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
```

The split is group-disjoint and the feature scaler is fitted on the
training set only, so nothing from the test traces leaks into training.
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
tests/                 reproducibility, leakage, negative-control,
                       ONNX-parity, quantisation and citation
                       tests (25 total)
models/                exported ONNX models (generated, gitignored)
data/metrics*.json     recorded results for the pinned seed
data/questions.json    labelled retrieval questions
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
documentation. Later phases (bounded agent, serving) are planned but
not in this repo yet.

Built with AI assistance; design, scope and acceptance checks are mine.
Synthetic data only — no employer or customer material.

## Licence

MIT — see [LICENSE](LICENSE).
