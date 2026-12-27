"""Phase 2: a small PyTorch MLP, exported to ONNX and INT8-quantised.

The MLP uses the same 40 window features and the same train/test split
as the Phase 1 softmax classifier, so the comparison is like for like.
Everything runs on CPU. The data is synthetic (see generator.py).
"""

import torch
from torch import nn


class FaultMlp(nn.Module):
    """40 features -> 64 hidden units -> 9 class scores.

    The feature scaler is stored inside the model, so the exported
    ONNX file takes raw window features as its input. The scaler
    values come from the training rows only.
    """

    def __init__(self, n_features, n_classes, feature_mean, feature_std,
                 hidden_units=64):
        super().__init__()
        self.register_buffer("feature_mean", torch.tensor(feature_mean))
        self.register_buffer("feature_std", torch.tensor(feature_std))
        self.first_layer = nn.Linear(n_features, hidden_units)
        self.second_layer = nn.Linear(hidden_units, n_classes)

    def forward(self, feature_rows):
        scaled = (feature_rows - self.feature_mean) / self.feature_std
        hidden = torch.relu(self.first_layer(scaled))
        scores = self.second_layer(hidden)
        return scores


def train_mlp(feature_rows, labels, epochs=200, learning_rate=0.01,
              weight_decay=0.0001, seed=0):
    """Train the MLP on the training rows and return it.

    Full-batch Adam: the dataset is small (810 rows), so there is no
    need for minibatches or a data loader. The seed and single thread
    make the run reproducible on CPU.
    """
    torch.manual_seed(seed)
    torch.set_num_threads(1)

    feature_mean = feature_rows.mean(axis=0)
    feature_std = feature_rows.std(axis=0) + 1e-9
    n_classes = int(labels.max()) + 1

    model = FaultMlp(feature_rows.shape[1], n_classes,
                      feature_mean, feature_std)
    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate,
                                 weight_decay=weight_decay)
    loss_function = nn.CrossEntropyLoss()

    inputs = torch.tensor(feature_rows, dtype=torch.float32)
    targets = torch.tensor(labels, dtype=torch.long)

    final_loss = None
    for _ in range(epochs):
        model.train()
        optimiser.zero_grad()
        scores = model(inputs)
        loss = loss_function(scores, targets)
        loss.backward()
        optimiser.step()
        final_loss = float(loss.detach())

    model.eval()
    return model, final_loss


def predict_with_torch(model, feature_rows):
    """Return the most likely class number for each row."""
    model.eval()
    with torch.no_grad():
        inputs = torch.tensor(feature_rows, dtype=torch.float32)
        scores = model(inputs)
    return scores.argmax(dim=1).numpy()


def export_onnx(model, n_features, path):
    """Export the trained model to an ONNX file (FP32 weights)."""
    model.eval()
    example_input = torch.zeros(1, n_features, dtype=torch.float32)
    torch.onnx.export(
        model,
        example_input,
        path,
        input_names=["features"],
        output_names=["scores"],
        dynamic_axes={"features": {0: "batch"}, "scores": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )


def quantise_int8(fp32_path, int8_path):
    """Make a dynamically quantised INT8 copy of an ONNX model.

    Dynamic quantisation stores the weights as INT8 and quantises the
    activations at run time. It needs no calibration data. This is a
    CPU deployment technique; it says nothing about GPU performance.
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QInt8)
