"""Generate test vectors for rtl/tb_int8_dot4.sv from the Python
reference, so RTL and reference are checked against each other.

Run: python3 -m scripts.make_int8_vectors
Writes rtl/int8_vectors.txt, one dot product per line:
  n bias shift relu expected a0 b0 a1 b1 ... (n pairs, n multiple of 4)
"""

import random
from pathlib import Path

from src.int8_reference import dot4_reference


def make_cases():
    rng = random.Random(20261227)
    cases = []
    # Directed corners: saturation both ways, rounding halves,
    # ReLU on a negative, zero shift, widest products.
    cases.append(([127] * 4, [127] * 4, 0, 0, 0))
    cases.append(([-128] * 4, [127] * 4, 0, 0, 0))
    cases.append(([1, 0, 0, 0], [3, 0, 0, 0], 0, 1, 0))    # 1.5 -> 2
    cases.append(([-1, 0, 0, 0], [3, 0, 0, 0], 0, 1, 0))   # -1.5 -> -2
    cases.append(([-5, 0, 0, 0], [10, 0, 0, 0], 0, 0, 1))  # ReLU -> 0
    cases.append(([-128] * 4, [-128] * 4, -1000, 8, 0))
    cases.append(([0] * 8, [127] * 8, 12345, 8, 0))        # bias only
    # Random cases at the two real layer widths and smaller.
    for n in (4, 8, 40, 64, 40, 64):
        for _ in range(10):
            a = [rng.randint(-128, 127) for _ in range(n)]
            b = [rng.randint(-128, 127) for _ in range(n)]
            bias = rng.randint(-200000, 200000)
            shift = rng.choice([0, 4, 8, 9, 12])
            relu = rng.randint(0, 1)
            cases.append((a, b, bias, shift, relu))
    return cases


def main():
    lines = []
    for a, b, bias, shift, relu in make_cases():
        expected, _acc = dot4_reference(a, b, bias, shift, relu=bool(relu))
        pairs = " ".join(f"{x} {y}" for x, y in zip(a, b))
        lines.append(f"{len(a)} {bias} {shift} {relu} {expected} {pairs}")
    out = Path(__file__).resolve().parent.parent / "rtl" / "int8_vectors.txt"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} vectors to {out}")


if __name__ == "__main__":
    main()
