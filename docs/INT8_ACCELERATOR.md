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
- Round half away from zero, then saturate to [-128, 127].
- ReLU after requantisation. Activation scales calibrated on the
  training split only; the frozen test split never chooses a scale.

Code: `src/int8_reference.py`. Evaluation: `src/evaluate_int8.py`,
results in `data/metrics_int8.json`:

- Float MLP accuracy on frozen v2 test (216): **0.9444**
- Static INT8 accuracy: **0.9444**, prediction agreement **1.0000**
- Weights: 3,136 bytes INT8 vs 12,544 bytes FP32 (4× smaller)
- Shifts: layer 1 = 8, layer 2 = 9

## RTL

`rtl/int8_dot4.sv` — one output neuron: four signed INT8 pairs per
cycle into an INT32 accumulator, bias loaded at start, shift/round/
saturate/ReLU at the end. A 40-input neuron takes 10 cycles, a
64-input neuron 16 cycles, plus start/done overhead. Simple
streaming interface (start / in_valid / in_last / done), no bus
wrapper — that is deliberate; a bus would be integration theatre
until there is a host to integrate with.

Verification: `rtl/tb_int8_dot4.sv` streams 67 vectors generated
from the Python reference (`scripts/make_int8_vectors.py`) —
directed saturation/rounding/ReLU corners plus random cases at
widths 4/8/40/64. Result: **67 passed, 0 failed** (Icarus Verilog).

```sh
python3 -m scripts.make_int8_vectors
iverilog -g2012 -o /tmp/tb_int8 rtl/int8_dot4.sv rtl/tb_int8_dot4.sv
vvp /tmp/tb_int8        # run from repo root; prints INT8_DOT4_PASS
```

Synthesis (Yosys `synth_ecp5`, SYNTH only — no place-and-route, no
timing, no board): 799 LUT4, 4× MULT18X18D, 48 flip-flops. The LUT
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
- Next honest step, if wanted: fixed-shift variant + routed timing,
  then a C++ INT8 baseline for a fair cycle comparison. Personal
  exercise versions of these are prepared privately, no solutions.
