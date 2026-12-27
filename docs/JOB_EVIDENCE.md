# Evidence map: what this repo shows, and what it does not

For reviewers matching this project against job descriptions.
Every claim below links to code or a recorded run in this repo.
Anything not listed here is not claimed.

## Shown, with evidence

| Skill area | Evidence in this repo |
|---|---|
| Python | All phases; plain, tested code in `src/` |
| ML pipeline | Synthetic generator, group-disjoint split, train-only scaler, rule baseline vs classifier ([metrics.json](../data/metrics.json)) |
| PyTorch | MLP training, held-out scoring (`src/pytorch_mlp.py`) |
| Inference optimisation | ONNX export, INT8 dynamic quantisation, size/latency measured honestly — smaller, not faster at this scale ([metrics_phase2.json](../data/metrics_phase2.json)) |
| Retrieval / RAG half | TF-IDF, extractive quoted answers with file:line citations, refusals ([metrics_phase3.json](../data/metrics_phase3.json)) |
| Agents with guardrails | Allowlisted tools, approval gate, step cap, audit, injection refusal ([metrics_phase4.json](../data/metrics_phase4.json)) |
| Serving / APIs | FastAPI endpoints, request validation, health and model-card endpoints (`src/api.py`) |
| MLOps basics | Model version + data hash, prediction logging to SQLite, drift flag, recorded metrics per phase ([metrics_phase5.json](../data/metrics_phase5.json)) |
| Docker | `Dockerfile` and `docker-compose.yml` |
| Testing | 45 tests across phases, including leakage, negative-control, citation-verbatim, approval and validation tests |
| RTL artifact analysis | Phase 6 pinned Fabric artifacts, hash-verified A/B reproduction, duplicate detection (`src/rtl_telemetry.py`) |
| Experiment design | Phase 7A prospective RTL pilot design, leakage/independence boundaries, manifest validation (`docs/PHASE7_EXPERIMENT_DESIGN.md`); execution blocked, no ML claim |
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

## How to verify in five minutes

```bash
pip install -r requirements.txt
python3 -m src.evaluate
python3 -m unittest discover -s tests -v
pip install -r requirements-phase5.txt
uvicorn src.api:app --port 8000   # then open /docs
```
