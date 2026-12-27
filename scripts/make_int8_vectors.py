"""Generate test vectors for rtl/tb_int8_dot4.sv from the Python
reference, so RTL and reference are checked against each other.

Run: python3 -m scripts.make_int8_vectors
Writes rtl/int8_vectors.txt. First line is the vector count (the
testbench requires exactly that many); each following line is one
dot product:
  n bias shift relu expected a0 b0 a1 b1 ... (n pairs, n multiple of 4)

Vector mix, deliberately: directed signed-INT32 boundaries, rounding
ties both signs, zero and maximum shift, saturation both ways, ReLU,
plus many random cases at the trained layer shifts (8 and 9) with
operand ranges like the real model, so most outputs are ordinary
non-saturating numbers rather than 127/-128/0 (which can hide
arithmetic errors).
"""

import random
from pathlib import Path

from src.int8_reference import INT32_MAX, INT32_MIN, dot4_reference


def make_cases():
    rng = random.Random(20261227)
    cases = []
    cases.append(([127] * 4, [127] * 4, 0, 0, 0))
    cases.append(([-128] * 4, [127] * 4, 0, 0, 0))
    cases.append(([1, 0, 0, 0], [3, 0, 0, 0], 0, 1, 0))    # 1.5 -> 2
    cases.append(([-1, 0, 0, 0], [3, 0, 0, 0], 0, 1, 0))   # -1.5 -> -2
    cases.append(([1, 0, 0, 0], [1, 0, 0, 0], 0, 1, 0))    # 0.5 -> 1
    cases.append(([-1, 0, 0, 0], [1, 0, 0, 0], 0, 1, 0))   # -0.5 -> -1
    cases.append(([-5, 0, 0, 0], [10, 0, 0, 0], 0, 0, 1))  # ReLU -> 0
    cases.append(([-128] * 4, [-128] * 4, -1000, 8, 0))
    cases.append(([0] * 8, [127] * 8, 12345, 8, 0))        # bias only
    # Signed INT32 accumulator boundaries (zero products, so the
    # accumulator is exactly the bias). These caught the old RTL
    # requantise overflow: INT32_MAX with shift 1 must saturate to
    # 127, and INT32_MIN must not break on negation.
    for bias in (INT32_MAX, INT32_MIN, INT32_MAX - 1, INT32_MIN + 1):
        for shift in (0, 1, 8, 31):
            cases.append(([0] * 4, [0] * 4, bias, shift, 0))
    cases.append(([0] * 4, [0] * 4, INT32_MIN, 1, 1))
    cases.append(([0] * 4, [0] * 4, 1 << 30, 31, 0))       # tie, max shift
    cases.append(([0] * 4, [0] * 4, -(1 << 30), 31, 0))
    # Random at the trained layer widths/shifts, realistic ranges.
    for n, shift in ((40, 8), (64, 9)):
        for _ in range(60):
            a = [rng.randint(-128, 127) for _ in range(n)]
            b = [rng.randint(-48, 48) for _ in range(n)]
            bias = rng.randint(-30000, 30000)
            relu = 1 if shift == 8 else 0
            cases.append((a, b, bias, shift, relu))
    for n in (4, 8, 40, 64):
        for _ in range(25):
            a = [rng.randint(-32, 31) for _ in range(n)]
            b = [rng.randint(-32, 31) for _ in range(n)]
            bias = rng.randint(-5000, 5000)
            shift = rng.choice([0, 2, 4, 8, 9, 12])
            relu = rng.randint(0, 1)
            cases.append((a, b, bias, shift, relu))
    return cases


def main():
    lines = []
    saturated = zero = 0
    cases = make_cases()
    for a, b, bias, shift, relu in cases:
        expected, _acc = dot4_reference(a, b, bias, shift, relu=bool(relu))
        saturated += expected in (127, -128)
        zero += expected == 0
        pairs = " ".join(f"{x} {y}" for x, y in zip(a, b))
        lines.append(f"{len(a)} {bias} {shift} {relu} {expected} {pairs}")
    out = Path(__file__).resolve().parent.parent / "rtl" / "int8_vectors.txt"
    out.write_text(f"{len(lines)}\n" + "\n".join(lines) + "\n")
    print(f"wrote {len(lines)} vectors to {out} "
          f"({saturated} saturating, {zero} zero, "
          f"{len(lines) - saturated - zero} ordinary)")


if __name__ == "__main__":
    main()
