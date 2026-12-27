"""Static INT8 quantisation: the frozen spec the RTL must match.

Spec (v1, deliberately simple so a human can check it by hand):
- Weights and activations are signed INT8, symmetric, zero point 0.
- Every scale is a power of two, so requantising is a shift, not a
  floating-point multiply. That is what the RTL implements.
- The accumulator is INT32. Bias is quantised onto the accumulator
  scale and added before the shift.
- Rounding is round-half-away-from-zero, then saturate to [-128, 127].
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
    rounded = np.sign(scaled) * np.floor(np.abs(scaled) + 0.5)
    return np.clip(rounded, -128, 127).astype(np.int64)


def requantise(accumulator, shift, relu=False):
    """INT32 accumulator -> INT8, exactly as rtl/int8_dot4.sv does it.

    shift > 0 moves right with rounding; shift <= 0 moves left.
    """
    acc = np.asarray(accumulator, dtype=np.int64)
    if shift > 0:
        half = 1 << (shift - 1)
        magnitude = (np.abs(acc) + half) >> shift
        result = np.sign(acc) * magnitude
    elif shift < 0:
        result = acc << (-shift)
    else:
        result = acc
    result = np.clip(result, -128, 127)
    if relu:
        result = np.maximum(result, 0)
    return result.astype(np.int64)


def dot4_reference(a_values, b_values, bias, shift, relu=False):
    """One output neuron: sum of INT8 products + bias, requantised.

    The RTL takes four pairs per cycle; the maths is the same sum.
    """
    total = int(bias)
    for a, b in zip(a_values, b_values):
        total += int(a) * int(b)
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

    def predict(self, scaled_feature_rows):
        """Rows already scaled by the feature scaler -> class numbers."""
        inputs = quantise(scaled_feature_rows, self.input_scale)
        hidden_acc = inputs @ self.weights1.T + self.bias1
        hidden = requantise(hidden_acc, self.shift1, relu=True)
        scores_acc = hidden @ self.weights2.T + self.bias2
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
        bias1=np.round(bias1 / (input_scale * weight1_scale)).astype(np.int64),
        weights2=quantise(weights2, weight2_scale),
        bias2=np.round(bias2 / (hidden_scale * weight2_scale)).astype(np.int64),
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
