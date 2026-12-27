# INT8 accelerator integration — feasibility only (no RTL modified)

> Historical design note (pre-build). The accelerator has since
> been built; current evidence is docs/INT8_ACCELERATOR.md.


Status: **design/feasibility only.** No RTL repository was modified
for this document, no accelerator was built or measured, and no
speedup is claimed. A previously reported "INT8 four-lane SIMD
accelerator" (simulated 3.16-10.7x cycle speedup) is **unverified**:
no repository, commit, oracle or test log for it is in this repo's
evidence, so it must be located and reproduced before any reuse or
CV claim.

## Why this bridge, if it is built

It connects the existing pieces in one defensible chain:
PyTorch MLP (40->64->9) -> ONNX -> quantised integer arithmetic ->
C++/CPU reference -> RTL accelerator -> bit-exact verification and
measured throughput/latency/memory trade-offs. That is hardware-aware
inference evidence, unlike another generic AI application.

## Feasibility findings

- The diagnostic MLP is tiny (40x64 + 64x9 = 3,136 weights). At this
  size, host transfer and control overhead will likely dominate, as
  dynamic INT8 on CPU already showed (52% smaller, not faster).
  An accelerator demo must therefore report end-to-end latency
  including transfer, not kernel cycles alone, and may honestly
  conclude "not worth accelerating at this size" — a valid result.
- Current Phase 2 quantisation is **dynamic** (weights INT8,
  activations quantised at runtime, float scales). RTL needs a
  **static, fully specified** scheme first: per-tensor or
  per-channel weight scales, activation scales from calibration on
  the training split only, rounding mode, saturation, accumulator
  width (INT32), requantisation shift, and bias handling. Until
  that spec is frozen, "bit-exact" has no meaning.
- The scaler is folded into the ONNX graph; the RTL contract must
  state whether inputs are raw features, scaled floats, or
  pre-quantised INT8, and who owns that conversion.
- Fair baselines: NumPy softmax, ONNX FP32 and INT8 on CPU (already
  measured), plus a plain C++ INT8 implementation. Comparing RTL
  cycles only against an unoptimised Python loop would not be
  credible.

## Proposed acceptance gates (before any claim)

1. Locate/reproduce any existing INT8 RTL, or record it as absent.
2. Freeze the static quantisation spec; Python integer reference
   model; accuracy on the frozen v2 test split vs FP32.
3. RTL (separate authorised change): bit-exact vs the integer
   reference on directed + randomised vectors, including saturation
   and rounding corners.
4. Synthesis/routing results labelled SIM/SYNTH/ROUTED honestly;
   no board claim without a board.
5. End-to-end benchmark vs CPU baselines at batch 1/8/32/128/270,
   transfer included; negative results preserved.
6. Evidence doc with hashes, seeds, tool versions, reproduction
   commands; tracker gate updated only if criteria are met.

## Decision needed from Dilan

Authorise (a) locating/verifying the reported accelerator, and
(b) any RTL repository modification, before implementation. Until
then this remains a design note, not evidence.
