"""Single DeepXDE network that predicts (T*, u*, v*) together.

Fourier features at sigma = 1, 5, 10 feed a 4 x 96 tanh MLP with 10% dropout.
The hard initial condition multiplies every output by t*.
"""

import torch
import torch.nn as nn

import deepxde as dde

from config import DROPOUT_RATE, FF_FEATURES, FF_SIGMA, HIDDEN_LAYERS, HIDDEN_NEURONS


class MultiscaleFourierEmbedding(nn.Module):
    def __init__(self, input_dim=3, n_features=FF_FEATURES, sigmas=None):
        super().__init__()
        self.sigmas = list(sigmas or FF_SIGMA)
        for i, sigma in enumerate(self.sigmas):
            self.register_buffer(f"B_{i}", torch.randn(input_dim, n_features) * sigma)
        self.output_dim = 2 * n_features * len(self.sigmas)

    def forward(self, inputs):
        features = []
        for i in range(len(self.sigmas)):
            projection = inputs @ getattr(self, f"B_{i}")
            features.append(torch.cos(projection))
            features.append(torch.sin(projection))
        return torch.cat(features, dim=1)


def hard_initial_condition(inputs, outputs):
    """T* = u* = v* = 0 at t* = 0."""
    return inputs[:, 2:3] * outputs


class MonoblockNet(dde.nn.pytorch.nn.NN):
    def __init__(self):
        super().__init__()
        self.embedding = MultiscaleFourierEmbedding()
        width = HIDDEN_NEURONS
        layers = [nn.Linear(self.embedding.output_dim, width)]
        layers += [nn.Linear(width, width) for _ in range(HIDDEN_LAYERS - 1)]
        self.hidden = nn.ModuleList(layers)
        self.dropout = nn.Dropout(p=DROPOUT_RATE)
        self.output_layer = nn.Linear(width, 3)
        self._init_weights()
        self.apply_output_transform(hard_initial_condition)

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, inputs):
        hidden = inputs
        if self._input_transform is not None:
            hidden = self._input_transform(hidden)
        hidden = self.embedding(hidden)
        for layer in self.hidden:
            hidden = self.dropout(torch.tanh(layer(hidden)))
        outputs = self.output_layer(hidden)
        if self._output_transform is not None:
            outputs = self._output_transform(inputs, outputs)
        return outputs


class SoftAttentionWeights(nn.Module):
    """Softmax weights for ic, thermal/elastic BC, PDEs, and interfaces."""

    NAMES = ["ic", "thermal_bc", "elastic_bc", "thermal_pde", "elastic_pde", "interface"]

    def __init__(self):
        super().__init__()
        self.log_weights = nn.Parameter(torch.zeros(len(self.NAMES)))
        self.active = {name: True for name in self.NAMES}

    def weight(self, name):
        if not self.active.get(name, True):
            return self.log_weights.new_zeros(())
        weights = torch.softmax(self.log_weights, dim=0)
        return weights[self.NAMES.index(name)]

    def set_active(self, names):
        active = set(names)
        for name in self.NAMES:
            self.active[name] = name in active

    def reset(self):
        with torch.no_grad():
            self.log_weights.zero_()


def build_network():
    net = MonoblockNet()
    print(f"Network parameters: {net.num_trainable_parameters():,}")
    return net


def save_checkpoint(path, net, extra=None):
    payload = {"model_state_dict": net.state_dict()}
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(path, net=None):
    checkpoint = torch.load(path, map_location=torch.get_default_device(), weights_only=False)
    if net is None:
        net = MonoblockNet()
    net.load_state_dict(checkpoint["model_state_dict"])
    return net, checkpoint
