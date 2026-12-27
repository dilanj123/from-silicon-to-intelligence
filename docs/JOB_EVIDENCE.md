# Evidence map: what this repo shows, and what it does not

For reviewers matching this project against job descriptions.
Every claim below links to code or a recorded run in this repo.
Anything not listed here is not claimed.

## Shown, with evidence

| Skill area | Evidence in this repo |
|---|---|
| Python | All phases; plain, tested code in `src/` |
| ML pipeline | Synthetic generator; v2 run-grouped train/val/frozen-test split (648/216/216), train-only scaler, rule baseline vs classifier ([metrics_v2.json](../data/metrics_v2.json)); Phase 1 historical split was unique-group-per-trace and is labelled as such |
| PyTorch | MLP training, held-out scoring (`src/pytorch_mlp.py`) |
| Inference optimisation | ONNX export, INT8 dynamic quantisation, size/latency measured honestly — smaller, not faster at this scale ([metrics_phase2.json](../data/metrics_phase2.json)) |
| Retrieval / RAG half | TF-IDF, extractive quoted answers with file:line citations, refusals ([metrics_phase3.json](../data/metrics_phase3.json)) |
| Agents with guardrails | Allowlisted tools, approval gate, step cap, audit, injection refusal ([metrics_phase4.json](../data/metrics_phase4.json)) |
| Serving / APIs | FastAPI endpoints, request validation, explicit numpy/ONNX FP32/INT8 backends loaded at startup with artifact hash in `/model`, HTTP writes disabled (`src/api.py`, `src/service.py`) |
| MLOps basics | Model version + data hash, prediction logging to SQLite, drift flag, recorded metrics per phase ([metrics_phase5.json](../data/metrics_phase5.json)) |
| Docker | Image built from `Dockerfile`, smoke-tested under Podman in a VM (PASS/B); Docker daemon/compose not tested, no production claim |
| Testing | Full-profile suite (see README for current count), including leakage, negative-control, citation-verbatim, HTTP-write side-effect, tampered-artifact and validation tests |
| RTL artifact analysis | Phase 6 pinned Fabric artifacts, hash-verified A/B reproduction, duplicate detection (`src/rtl_telemetry.py`) |
| Experiment design | Phase 7A prospective RTL pilot design, leakage/independence boundaries, manifest validation (`docs/PHASE7_EXPERIMENT_DESIGN.md`); smoke pilot 6/6 on unqualified host, full pilot unauthorised, no ML claim |
| Static INT8 to RTL | Static quantisation (train-only calibration), four-lane SystemVerilog dot product, 248-vector strict bench, layer-wise trained-model RTL parity 15,768 dot products exact (216 samples, 24/class) ([INT8_ACCELERATOR.md](INT8_ACCELERATOR.md)); synthesis only, no board/timing/speedup, not an autonomous accelerator |
| Hardware domain | Scenarios modelled on parser/coherence/FIFO behaviour; links to RTL repos in the README |

## Not shown — do not read these into the project

- Real telemetry or real hardware: all data is synthetic.
- Production deployment, real users, scale, or cloud hosting.
- GPU inference, CUDA, vLLM or LLM serving.
- Embeddings or a language model in the loop; retrieval is lexical
  and the agent planner is keyword matching.
- Board validation, line rate, PCIe or Vivado results — the RTL
  repos state their own limits separately.
- PostgreSQL, Kubernetes or Terraform.
- End-to-end hardware-accelerated MLP inference, GPU/CUDA, or a
  measured INT8 speedup. The historical 3.16-10.7x SIMD claim is
  unverified and is not evidence here.

## How to verify in five minutes

```bash
pip install -r requirements.txt
python3 -m src.evaluate
python3 -m unittest discover -s tests -v
pip install -r requirements-phase5.txt
uvicorn src.api:app --port 8000   # then open /docs
```
