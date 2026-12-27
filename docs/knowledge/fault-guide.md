# Fault guide

Original notes for this project, written to explain the nine synthetic
telemetry scenarios and the methods used in Phases 1-3. They are not
copied from any vendor manual and they describe no real chip. Where a
public reference is listed, it is further reading for the general
concept, not the source of the wording here.

## Benign operation

Signs: throughput, latency, stall rate, FIFO occupancy, coherence
misses, timing slack, temperature and sensor noise all stay near their
normal averages, with no sustained drift across the window. What to
check: compare against a known-good baseline for the same workload
before calling anything a fault. Do not conclude the system is healthy
in every respect; this only says these eight channels look normal.

## Benign workload shift

Signs: throughput rises and latency falls a little, FIFO occupancy is
slightly higher, but stall rate and fault channels stay calm. This is
the negative control: a harmless change in workload that must not be
reported as a fault. What to check: whether the workload, input rate
or configuration changed at the same time. Crying wolf on benign
shifts is the failure mode that gets a monitoring tool switched off.

## Parser backpressure

Signs: throughput falls, latency and stall rate rise together, and
FIFO occupancy climbs because the parser cannot accept new work as
fast as it arrives. Backpressure means a downstream stage is telling
an upstream stage to slow down. What to check: which stage stops
accepting first, whether credits or ready signals are being returned,
and whether the blockage clears when the input rate drops. Related
project: [wire-to-execution](https://github.com/dilanj123/wire-to-execution).

## Book hazard

Signs: stall rate and latency rise with only a modest FIFO increase,
because operations wait on an earlier operation touching the same
entry rather than on queue space. A hazard is a dependency: a later
update must wait for an earlier one to finish so ordering is kept.
What to check: whether stalls cluster on one symbol, address or entry,
and whether independent entries still make progress. Related project:
[wire-to-execution](https://github.com/dilanj123/wire-to-execution).

## Coherence thrash

Signs: coherence misses rise sharply, throughput falls and latency
rises, because cache lines keep moving between cores instead of being
reused. In MESI terms, lines bounce between Modified, Exclusive,
Shared and Invalid as cores read and write the same data. What to
check: whether two cores write the same line or neighbouring fields
in one line (false sharing), and whether the working set fits the
cache. Related project:
[coherence-under-pressure](https://github.com/dilanj123/coherence-under-pressure).
Public reference: [RISC-V, memory and cache coherency](https://riscv.org/blog/unleash-memory-and-storage-to-enable-next-generation-architectures/).

## FIFO overflow risk

Signs: FIFO occupancy rises towards full while throughput only falls
a little at first. A first-in first-out queue overflows when the
producer writes faster than the consumer reads for long enough to use
every entry. What to check: producer and consumer rates over the
whole window, the high-water mark, and whether backpressure reaches
the producer before entries are dropped. Related project:
[fabric-under-pressure](https://github.com/dilanj123/fabric-under-pressure).

## Timing marginality

Signs: timing slack falls towards zero, with small rises in latency
and temperature. Slack is the spare time left on a path before it
misses its clock deadline, so near-zero slack means a small change in
voltage, temperature or workload could cause failures. What to check:
which paths have the least slack, whether the clock or voltage
changed, and whether errors appear only at the highest frequency.
Do not conclude the design is broken; marginal means at risk, not
already failing.

## Thermal throttle

Signs: temperature rises strongly, throughput falls, and latency and
stalls rise because the system deliberately slows itself to limit
heat. Throttling trades performance for a safe temperature. What to
check: whether the slowdown follows the temperature rise, whether
cooling or airflow changed, and whether performance recovers as the
device cools. A throttle that never releases points at cooling, not
at the workload.

## Sensor drift

Signs: sensor noise rises far more than any real channel, with only
small movements elsewhere. Drift means a sensor reading slowly moves
away from the true value, so the measurement is wrong rather than the
system. What to check: a second sensor or a known reference value,
whether the offset grows steadily, and whether recalibration removes
it. Never tune the system to match a drifting sensor.

## Leakage controls

Leakage is information from the test set influencing training, which
makes held-out scores look better than they are. This project uses a
group-disjoint split so no scenario group appears on both sides, fits
the feature scaler on training rows only, and uses window aggregates
as features, never the generator settings that created each fault.
Tests assert each of these. If a score looks too good, check leakage
before believing it.

## INT8 quantisation

Quantisation stores model weights in 8-bit integers instead of 32-bit
floats, so the model file shrinks. Dynamic quantisation works out
activation scales during inference, so no calibration data is needed,
but that extra work can make a tiny model slower, not faster. In
Phase 2 the INT8 model was 52 percent smaller with identical
predictions and slightly worse CPU latency, so size was the win and
speed was not. Public reference:
[ONNX Runtime, quantize ONNX models](https://onnxruntime.ai/docs/performance/quantization.html).

## Cited retrieval

Retrieval-augmented generation answers from documents instead of from
model memory alone. Phase 3 is the retrieval half, done extractively:
TF-IDF ranks passages by how distinctive the shared words are, cosine
similarity compares the query and passage vectors, and the answer
quotes the retrieved passages with file and line citations. There is
no language model writing new sentences, so nothing can be quoted
that is not in the corpus, and weak matches are refused instead of
answered. Public reference:
[scikit-learn, TfidfVectorizer](https://scikit-learn.org/1.6/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html).
