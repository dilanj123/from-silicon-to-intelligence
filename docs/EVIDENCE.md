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
- No PyTorch/RAG/agent/serving yet (later phases). No board/line-rate/production claims.
- DMA/PCIe labelled not-modelled in scope, absent from Phase 1 taxonomy as a class.
