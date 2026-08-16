"""
NEXORA AI - Model Builder
Dynamically constructs ANN (MLP) and CNN architectures in PyTorch from a
simple declarative configuration (as produced by the Streamlit UI), and
exposes hooks so the trainer/visualizer can capture live activations.
"""
import torch
import torch.nn as nn

ACTIVATIONS = {
    "relu": nn.ReLU,
    "leaky_relu": nn.LeakyReLU,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid,
    "gelu": nn.GELU,
    "none": nn.Identity,
}


class DynamicANN(nn.Module):
    """A fully-connected network built from a list of layer configs, e.g.:
    layers = [
        {"units": 64, "activation": "relu", "dropout": 0.2},
        {"units": 32, "activation": "relu", "dropout": 0.0},
    ]
    """

    def __init__(self, input_dim: int, output_dim: int, layers: list,
                 task_type: str = "classification"):
        super().__init__()
        self.task_type = task_type
        self.layer_sizes = [input_dim] + [l["units"] for l in layers] + [output_dim]
        self.blocks = nn.ModuleList()

        prev = input_dim
        for l in layers:
            block = nn.ModuleDict({
                "linear": nn.Linear(prev, l["units"]),
                "act": ACTIVATIONS.get(l.get("activation", "relu"), nn.ReLU)(),
                "drop": nn.Dropout(l.get("dropout", 0.0)),
            })
            self.blocks.append(block)
            prev = l["units"]

        self.output_layer = nn.Linear(prev, output_dim)
        # storage for live visualization (populated during forward when capture=True)
        self.activation_cache = {}

    def forward(self, x, capture=False):
        if capture:
            self.activation_cache = {"input": x.detach().cpu().numpy()}
        for i, block in enumerate(self.blocks):
            x = block["linear"](x)
            if capture:
                self.activation_cache[f"layer_{i}_pre_act"] = x.detach().cpu().numpy()
            x = block["act"](x)
            x = block["drop"](x)
            if capture:
                self.activation_cache[f"layer_{i}_out"] = x.detach().cpu().numpy()
        out = self.output_layer(x)
        if capture:
            self.activation_cache["output"] = out.detach().cpu().numpy()
        return out

    def get_weight_matrices(self):
        """Returns list of weight matrices (numpy) for structural visualization."""
        mats = [b["linear"].weight.detach().cpu().numpy() for b in self.blocks]
        mats.append(self.output_layer.weight.detach().cpu().numpy())
        return mats


class DynamicCNN(nn.Module):
    """A convolutional network built from a list of conv-block configs, e.g.:
    conv_layers = [
        {"filters": 16, "kernel": 3, "activation": "relu", "pool": True},
        {"filters": 32, "kernel": 3, "activation": "relu", "pool": True},
    ]
    followed by dense_layers (same schema as DynamicANN layers).
    """

    def __init__(self, in_channels: int, input_size: int, output_dim: int,
                 conv_layers: list, dense_layers: list, task_type: str = "classification"):
        super().__init__()
        self.task_type = task_type
        self.conv_blocks = nn.ModuleList()
        prev_c = in_channels
        size = input_size
        for c in conv_layers:
            pad = c.get("kernel", 3) // 2
            block = nn.ModuleDict({
                "conv": nn.Conv2d(prev_c, c["filters"], kernel_size=c.get("kernel", 3), padding=pad),
                "act": ACTIVATIONS.get(c.get("activation", "relu"), nn.ReLU)(),
                "pool": nn.MaxPool2d(2) if c.get("pool", True) else nn.Identity(),
            })
            self.conv_blocks.append(block)
            prev_c = c["filters"]
            if c.get("pool", True):
                size = size // 2

        flat_dim = prev_c * size * size
        self.flat_dim = flat_dim
        self.last_conv_channels = prev_c

        self.fc_blocks = nn.ModuleList()
        prev = flat_dim
        for l in dense_layers:
            block = nn.ModuleDict({
                "linear": nn.Linear(prev, l["units"]),
                "act": ACTIVATIONS.get(l.get("activation", "relu"), nn.ReLU)(),
                "drop": nn.Dropout(l.get("dropout", 0.0)),
            })
            self.fc_blocks.append(block)
            prev = l["units"]
        self.output_layer = nn.Linear(prev, output_dim)

        self.activation_cache = {}
        self._last_conv_features = None  # for Grad-CAM

    def forward(self, x, capture=False):
        if capture:
            self.activation_cache = {}
        for i, block in enumerate(self.conv_blocks):
            x = block["conv"](x)
            x = block["act"](x)
            x = block["pool"](x)
            if capture:
                self.activation_cache[f"conv_{i}"] = x.detach().cpu().numpy()
            if i == len(self.conv_blocks) - 1:
                self._last_conv_features = x  # keep graph for Grad-CAM
        x = torch.flatten(x, 1)
        for i, block in enumerate(self.fc_blocks):
            x = block["linear"](x)
            x = block["act"](x)
            x = block["drop"](x)
            if capture:
                self.activation_cache[f"dense_{i}"] = x.detach().cpu().numpy()
        out = self.output_layer(x)
        if capture:
            self.activation_cache["output"] = out.detach().cpu().numpy()
        return out


def build_model(task_config: dict) -> nn.Module:
    """Factory: task_config['model_type'] in {'ann', 'cnn'}."""
    if task_config["model_type"] == "ann":
        return DynamicANN(
            input_dim=task_config["input_dim"],
            output_dim=task_config["output_dim"],
            layers=task_config["layers"],
            task_type=task_config["task_type"],
        )
    elif task_config["model_type"] == "cnn":
        return DynamicCNN(
            in_channels=task_config["in_channels"],
            input_size=task_config["input_size"],
            output_dim=task_config["output_dim"],
            conv_layers=task_config["conv_layers"],
            dense_layers=task_config["dense_layers"],
            task_type=task_config["task_type"],
        )
    raise ValueError(f"Unknown model_type: {task_config['model_type']}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)