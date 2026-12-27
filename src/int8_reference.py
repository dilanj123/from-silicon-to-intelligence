"""Static INT8 quantisation: the frozen spec the RTL must match.

Spec (v1, deliberately simple so a human can check it by hand):
- Weights and activations are signed INT8, symmetric, zero point 0.
- Every scale is a power of two, so requantising is a shift, not a
  floating-point multiply. That is what the RTL implements.
- The accumulator is INT32. Bias is quantised onto the accumulator
  scale and added before the shift.
- Rounding is round-half-away-from-zero everywhere (weights,
  activations and biases), then saturate to [-128, 127].
- Legal domain (the bit-exact contract): shift in [0, 31] (the RTL
  shift port is 5 bits, right shift only -- no left shifts); bias and
  final accumulator in signed INT32 range; dot-product length a
  multiple of 4 in [4, 4096] for the RTL streaming interface.
  Callers must keep bias + sum(products) inside INT32: the Python
  reference raises outside it. The RTL accumulator is a fixed-width
  wrapping INT32 with no overflow detection, so staying inside the
  domain (bias, length and operands) is the caller's guarantee.
  Worst case check: 4096 products of at most 16384 sum to 67,108,864,
  so any bias with |bias| <= 2^31-1-67,108,864 is safe at max length;
  the trained MLP (lengths 40/64, small biases) is far inside.
- ReLU, where used, is applied after requantisation (so negatives
  become 0, which is exact in INT8).
- Activation scales are calibrated on the training split only.
  The frozen test split is never used to choose a scale.

This is a reference model, not a speed claim. The MLP is tiny
(40x64 + 64x9), so transfer/control overhead would likely dominate
any accelerator; the point here is bit-exact integer arithmetic.
"""

import math

import numpy as np

INT32_MIN = -(2 ** 31)
INT32_MAX = 2 ** 31 - 1
MAX_SHIFT = 31
MAX_DOT_LENGTH = 4096


def round_half_away(values):
    """Round to nearest integer, halves away from zero (not banker's)."""
    values = np.asarray(values, dtype=np.float64)
    return np.sign(values) * np.floor(np.abs(values) + 0.5)


def _integer_array(values, name):
    """Values as int64, rejecting fractional/non-finite/bool input.

    The contract says integer bias/accumulator: 1.9 must raise, not
    silently truncate to 1. Integer-valued floats (2.0) are accepted.
    """
    raw = np.asarray(values)
    if raw.dtype == bool:
        raise ValueError(f"{name} must be integer, got bool")
    if raw.dtype.kind == "f":
        if not np.all(np.isfinite(raw)) or not np.all(raw == np.floor(raw)):
            raise ValueError(f"{name} must be integer-valued, got {values!r}")
    elif raw.dtype.kind not in "iu":
        # Objects/strings/None: try elementwise, reject anything odd.
        flat = []
        for value in raw.ravel():
            if isinstance(value, bool) or int(value) != value:
                raise ValueError(f"{name} must be integer, got {value!r}")
            flat.append(int(value))
        raw = np.array(flat, dtype=np.int64).reshape(raw.shape)
    return raw.astype(np.int64)


def check_shift(shift):
    if isinstance(shift, bool):
        raise ValueError(f"shift must be an integer in [0, {MAX_SHIFT}], "
                         f"got {shift!r}")
    try:
        whole = int(shift) == shift
    except (TypeError, ValueError):
        whole = False
    if not whole or not 0 <= int(shift) <= MAX_SHIFT:
        raise ValueError(f"shift must be an integer in [0, {MAX_SHIFT}], "
                         f"got {shift!r}")
    return int(shift)


def check_int32(values, name):
    values = _integer_array(values, name)
    if values.size and (values.min() < INT32_MIN
                        or values.max() > INT32_MAX):
        raise ValueError(f"{name} outside signed INT32 range")
    return values


def power_of_two_scale(max_abs_value):
    """Largest power-of-two scale whose INT8 range covers the value.

    Returns (scale, shift) with scale == 2**-shift. A value v is
    stored as round(v / scale), so shift is how many bits the
    accumulator must move right to get back to activation scale.
    """
    if max_abs_value <= 0:
        return 1.0, 0
    # We need max_abs / scale <= 127, scale a power of two.
    shift = math.ceil(math.log2(max_abs_value / 127.0))
    shift = max(shift, -30)
    return 2.0 ** shift, shift


def quantise(values, scale):
    """Float array -> INT8 array, round-half-away-from-zero, saturate."""
    scaled = np.asarray(values, dtype=np.float64) / scale
    rounded = round_half_away(scaled)
    return np.clip(rounded, -128, 127).astype(np.int64)


def requantise(accumulator, shift, relu=False):
    """INT32 accumulator -> INT8, exactly as rtl/int8_dot4.sv does it.

    shift is a right shift in [0, 31]. Intermediates are widened
    (int64 here, 64-bit in RTL) so adding the rounding half at
    INT32_MAX, or negating INT32_MIN, cannot overflow.
    """
    shift = check_shift(shift)
    acc = check_int32(accumulator, "accumulator")
    if shift > 0:
        half = 1 << (shift - 1)
        magnitude = (np.abs(acc) + half) >> shift
        result = np.sign(acc) * magnitude
    else:
        result = acc
    result = np.clip(result, -128, 127)
    if relu:
        result = np.maximum(result, 0)
    return result.astype(np.int64)


def dot4_reference(a_values, b_values, bias, shift, relu=False):
    """One output neuron: sum of INT8 products + bias, requantised.

    The RTL takes four pairs per cycle; the maths is the same sum.
    Length must match the RTL contract: multiple of 4, 4..4096.
    """
    a_values = list(a_values)
    b_values = list(b_values)
    if len(a_values) != len(b_values):
        raise ValueError("a and b must have the same length")
    if len(a_values) % 4 or not 4 <= len(a_values) <= MAX_DOT_LENGTH:
        raise ValueError("dot length must be a multiple of 4 in "
                         f"[4, {MAX_DOT_LENGTH}]")
    for value in a_values + b_values:
        if isinstance(value, bool):
            raise ValueError(f"operand {value!r} is not signed INT8")
        try:
            whole = int(value) == value
        except (TypeError, ValueError):
            whole = False
        if not whole or not -128 <= int(value) <= 127:
            raise ValueError(f"operand {value!r} is not signed INT8")
    total = int(check_int32([bias], "bias")[0])
    for a, b in zip(a_values, b_values):
        total += int(a) * int(b)
    check_int32([total], "accumulator (bias + products)")
    return int(requantise(np.array([total]), shift, relu=relu)[0]), total


class Int8Mlp:
    """The 40->64->9 MLP in pure integer arithmetic."""

    def __init__(self, weights1, bias1, weights2, bias2,
                 input_scale, hidden_scale, output_scale,
                 weight1_scale, weight2_scale):
        self.weights1 = weights1      # INT8, shape (64, 40)
        self.bias1 = bias1            # INT32 accumulator scale
        self.weights2 = weights2      # INT8, shape (9, 64)
        self.bias2 = bias2
        self.input_scale = input_scale
        self.hidden_scale = hidden_scale
        self.output_scale = output_scale
        # Accumulator scale = input_scale * weight_scale. The shift
        # back to the next activation scale must be a whole number
        # of bits because every scale is a power of two.
        self.shift1 = round(math.log2(hidden_scale
                                      / (input_scale * weight1_scale)))
        self.shift2 = round(math.log2(output_scale
                                      / (hidden_scale * weight2_scale)))
        check_shift(self.shift1)
        check_shift(self.shift2)
        check_int32(self.bias1, "bias1")
        check_int32(self.bias2, "bias2")

    def predict(self, scaled_feature_rows):
        """Rows already scaled by the feature scaler -> class numbers."""
        inputs = quantise(scaled_feature_rows, self.input_scale)
        hidden_acc = check_int32(inputs @ self.weights1.T + self.bias1,
                                 "hidden accumulator")
        hidden = requantise(hidden_acc, self.shift1, relu=True)
        scores_acc = check_int32(hidden @ self.weights2.T + self.bias2,
                                 "output accumulator")
        scores = requantise(scores_acc, self.shift2, relu=False)
        return scores.argmax(axis=1), scores


def build_int8_mlp(torch_model, train_scaled_rows):
    """Quantise a trained FaultMlp, calibrating on training rows only."""
    weights1 = torch_model.first_layer.weight.detach().numpy()
    bias1 = torch_model.first_layer.bias.detach().numpy()
    weights2 = torch_model.second_layer.weight.detach().numpy()
    bias2 = torch_model.second_layer.bias.detach().numpy()

    # Calibration pass in float, training rows only.
    hidden_float = np.maximum(train_scaled_rows @ weights1.T + bias1, 0)
    scores_float = hidden_float @ weights2.T + bias2

    input_scale, _ = power_of_two_scale(np.abs(train_scaled_rows).max())
    weight1_scale, _ = power_of_two_scale(np.abs(weights1).max())
    hidden_scale, _ = power_of_two_scale(hidden_float.max())
    weight2_scale, _ = power_of_two_scale(np.abs(weights2).max())
    output_scale, _ = power_of_two_scale(np.abs(scores_float).max())

    model = Int8Mlp(
        weights1=quantise(weights1, weight1_scale),
        bias1=round_half_away(bias1 / (input_scale * weight1_scale)).astype(np.int64),
        weights2=quantise(weights2, weight2_scale),
        bias2=round_half_away(bias2 / (hidden_scale * weight2_scale)).astype(np.int64),
        input_scale=input_scale,
        hidden_scale=hidden_scale,
        output_scale=output_scale,
        weight1_scale=weight1_scale,
        weight2_scale=weight2_scale,
    )
    scales = {
        "input": input_scale, "weight1": weight1_scale,
        "hidden": hidden_scale, "weight2": weight2_scale,
        "output": output_scale,
        "shift1": model.shift1, "shift2": model.shift2,
    }
    return model, scales
