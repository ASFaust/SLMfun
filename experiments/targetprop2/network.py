import torch
from activations import TanhActivation, CubicActivation, CbrtActivation
from bias import TargetPropBias
from linear import TargetPropLinear

class TargetPropNetwork:
    def __init__(self, layer_sizes, use_bias=True):
        self.layers = []
        self.biases = None

        if use_bias:
            self.biases = TargetPropBias()

        self.activations = []
        self.use_bias = use_bias

        self.last_activation = None
        for i in range(len(layer_sizes) - 1):
            input_dim = layer_sizes[i]
            if use_bias:
                input_dim += 1
            output_dim = layer_sizes[i + 1]

            # If using bias, increase input dimension by 1
            # Add linear layer
            self.layers.append(TargetPropLinear(input_dim, output_dim, pre_activation=self.last_activation, use_bias=use_bias))
            # Add Activation function
            self.activations.append(CbrtActivation())

            self.last_activation = self.activations[-1]

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            if self.use_bias:
                x = self.biases.forward(x)
            x = layer.forward(x)
            x = self.activations[i].forward(x)
        return x

    def backward(self, y_prime):
        targets = self.last_activation.inverse(y_prime.unsqueeze(1)).squeeze(1)
        for layer in reversed(self.layers):
            targets = layer.backward(targets)
