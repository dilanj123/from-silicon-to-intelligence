# Phase 1 Evidence — 27 Dec 2026

Synthetic data only; no employer or customer material.

## Dataset
- 1080 traces, 9 classes, train 810 / held-out test 270, seed 20261227
- Data SHA256 `ba82add24c41fcc967561165b9b2322d5f56a5460843e775429cc2027ade4cd3`
- Chance accuracy 0.1111

## Held-out metrics
- Rule baseline: accuracy 0.6963, macro-F1 0.7245
- Softmax classifier: accuracy 0.9519 (95% CI [0.9258, 0.9778]), macro-F1 0.9516
- Benign-shift false-fault rate: 0.0

## Per-class (classifier)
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

## Leakage controls
- group-disjoint split
- scaler fit on train only
- features are window aggregates, no injection parameters

## Tests
- 10/10 unittest pass (reproducibility, group split, scaler train-only, negative control, confusion sums).

## Honest limits
- Synthetic classes defined by generator; accuracy proves pipeline, not real hardware.
- No RAG/agent/serving yet (later phases). No board/line-rate/production claims.
- DMA/PCIe labelled not-modelled in scope, absent from Phase 1 taxonomy as a class.

# Phase 2 Evidence — 27 Dec 2026

PyTorch MLP + ONNX FP32 + dynamic INT8, CPU only. Same data, split
and 40 window features as Phase 1. Full record:
[data/metrics_phase2.json](../data/metrics_phase2.json).

## Setup
- MLP 40 -> 64 -> 9, ReLU, Adam lr 0.01, weight decay 1e-4,
  200 full-batch epochs, seed 0, single thread. Final train loss 0.0025.
- Scaler fitted on train only, stored inside the ONNX model.
- torch 2.16.0+cpu, onnx 1.24.0, onnxruntime 1.32.0, numpy 2.5.5.
- Hyperparameters fixed in code, not tuned on the test set.

## Held-out metrics (270 traces)
- PyTorch MLP: accuracy 0.9556 (95% CI [0.9259, 0.9778]), macro-F1 0.9558
- ONNX FP32 (CPU): accuracy 0.9556, macro-F1 0.9558 (predictions
  identical to PyTorch)
- ONNX INT8 dynamic (CPU): accuracy 0.9556, macro-F1 0.9558
- Phase 1 softmax reference: accuracy 0.9519, macro-F1 0.9516
- Benign-shift false-fault rate (INT8): 0.0
- FP32 vs INT8 prediction agreement: 1.0; max score difference 0.2177

## Size and latency (CPU, x86_64)
- Model size: FP32 13,890 bytes, INT8 6,654 bytes (52% smaller)
- Median latency per 270-trace batch: FP32 0.041 ms, INT8 0.057 ms.
  INT8 was not faster at this scale; runtime overhead dominates a
  ~3k-parameter model. Size win, not speed win — measured, not assumed.
  Latency varies between runs; the JSON records one measured run;
  re-running regenerates the models in `models/`.

## Tests
- 16/16 unittest pass with Phase 2 deps (10 Phase 1 + 6 Phase 2:
  scaler provenance, loss/accuracy, ONNX parity, INT8 size/agreement,
  quantisation nodes present, single-row input).
- Without torch, Phase 2 tests skip and Phase 1 tests still pass.

## Honest limits
- Synthetic classes defined by generator; accuracy proves the
  pipeline, not real hardware. MLP barely beats linear softmax,
  so classes are mostly linearly separable in feature space.
- Dynamic INT8 on CPU only; no GPU or production-serving claim.
