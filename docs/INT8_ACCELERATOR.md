# INT8 accelerator — built, bit-exact, honestly scoped

Status: **built and simulation-verified (PASS/B, developer-executed).**
Synthesis checked for ECP5. No board, no timing closure, no speedup
claim. The previously reported "INT8 four-lane SIMD accelerator"
(3.16–10.7×) remains unverified and is not this design; this one was
built from scratch so every number below can be reproduced.

## The chain

PyTorch MLP (40→64→9, trained on the v2 train split) → static INT8
quantisation → Python integer reference → SystemVerilog dot-product
engine → bit-exact testbench.

## Frozen quantisation spec (v1)

- Signed INT8 weights and activations, symmetric, zero point 0.
- Every scale is a power of two, so requantising is a shift.
- INT32 accumulator; bias quantised onto the accumulator scale.
- Round half away from zero everywhere (weights, activations,
  biases), then saturate to [-128, 127].
- Legal domain: shift 0..31 right-shift only; bias and final
  accumulator inside signed INT32 (caller-guaranteed; Python raises
  outside, RTL would wrap); dot length multiple of 4, 4..4096.
- ReLU after requantisation. Activation scales calibrated on the
  training split only; the frozen test split never chooses a scale.

Code: `src/int8_reference.py`. Evaluation: `src/evaluate_int8.py`,
results in `data/metrics_int8.json`:

- Float MLP accuracy on frozen v2 test (216): **0.9444**
- Static INT8 accuracy: **0.9444**, prediction agreement **1.0000**
- Logical packed weight payload: 3,136 bytes INT8 vs 12,544 bytes
  FP32 (75% smaller; excludes biases/scales/metadata, and is not
  measured process memory -- the Python reference stores int64)
- Shifts: layer 1 = 8, layer 2 = 9

## RTL

`rtl/int8_dot4.sv` — one output neuron: four signed INT8 pairs per
cycle into an INT32 accumulator, bias loaded at start, shift/round/
saturate/ReLU at the end. A 40-input neuron takes 10 cycles, a
64-input neuron 16 cycles, plus start/done overhead. Simple
streaming interface (start / in_valid / in_last / done), no bus
wrapper — that is deliberate; a bus would be integration theatre
until there is a host to integrate with.

Verification: `rtl/tb_int8_dot4.sv` streams 248 vectors generated
from the Python reference (`scripts/make_int8_vectors.py`) —
directed INT32-boundary/tie/saturation/ReLU corners plus random
cases at the trained shifts (131 ordinary non-saturating outputs).
Any malformed/truncated/corrupted vector file, wrong result or
broken handshake is $fatal (negative controls checked). Protocol
checks: valid bubbles, start-while-busy ignored, reset mid-run.
Result: **248 passed, protocol checks passed** (Icarus, PASS/B).
Separate RTL gate: `scripts/run_rtl_tests.sh` (fails if no simulator).

Trained-model parity: `data/int8_model.json` exports the trained
integer model (hash-pinned); `scripts/check_int8_rtl_parity.py`
runs every neuron of all 216 frozen-test samples (24 per class)
through the RTL in simulation — 15,768 dot products (13,824 hidden
+ 1,944 score comparisons), hidden/score/prediction parity exact
(`data/metrics_int8_rtl_parity.json`). The runner verifies the
model payload hash itself. This is software-orchestrated,
layer-wise arithmetic verification: second-layer inputs are the
reference hidden activations, asserted identical to the RTL hidden
outputs, so there is no implemented inter-layer data path and it
is not an autonomous full-MLP accelerator. (The earlier
16-sample/1,168-dot-product run was all benign-class samples due
to split ordering; it is retained in the metrics file as
superseded historical evidence only.)

```sh
python3 -m scripts.make_int8_vectors
scripts/run_rtl_tests.sh   # prints INT8_DOT4_PASS
python3 -m scripts.check_int8_rtl_parity
```

Synthesis (Yosys `synth_ecp5`, SYNTH only — no place-and-route, no
timing, no board): 812 LUT4 (after 64-bit requantise widening; was 799), 4× MULT18X18D, 48 flip-flops. The LUT
count is mostly the 32-bit barrel shifter and rounding logic; a
fixed shift per layer would shrink it, at the cost of flexibility.

## Honest limits

- The model is tiny. At 3,136 weights, host transfer and control
  overhead would likely dominate; CPU dynamic INT8 already showed
  "smaller, not faster". No end-to-end latency is claimed.
- One neuron at a time, weights streamed in by the caller. No
  weight memory, no layer sequencer, no DMA/PCIe.
- Synthetic data; accuracy proves the quantisation chain, not
  hardware fault diagnosis.
- Static INT8 here is distinct from Phase 2 dynamic ONNX INT8
  (different dataset, runtime activation scaling, 52% artifact
  reduction, no RTL). Do not combine their numbers.
- Synthesis report/tool version/command/source hash are not yet in
  the evidence package; the barrel-shifter LUT explanation is a
  hypothesis until a fixed-shift variant is synthesised.
- Next honest step, if wanted: fixed-shift variant + routed timing,
  then a C++ INT8 baseline (Dilan's personal exercise first, no
  solution provided) for a fair cycle comparison.
