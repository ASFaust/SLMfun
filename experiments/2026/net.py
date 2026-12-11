import math

import torch

class EMARNNLayer(torch.nn.Module):
    def __init__(self, input_size, output_size, device, init_gamma, learnable_gamma = False):
        #ema rnn layer triples its input size, keeping track of the input with an EMA
        #of the mean and an EMA of the squares, from which a moving std is derived
        super(EMARNNLayer, self).__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.device = device
        #make self.gamma learnable. it is sigmoid(something) so that it has naturally 0-1 range.
        #store the logit so that gamma = sigmoid(gamma_logit) starts out at init_gamma
        init_gamma = min(max(float(init_gamma), 1e-6), 1.0 - 1e-6)
        init_logit = math.log(init_gamma / (1.0 - init_gamma))
        self.gamma_logit = torch.nn.Parameter(torch.full((), init_logit, device=device), requires_grad = learnable_gamma)
        self.sig = torch.nn.Sigmoid()
        self.dense = torch.nn.Linear(input_size * 3, output_size).to(device)
        self.eps = 1e-6

    def forward(self, x, state):
        #x is of shape [batch_size, input_size]
        #state is of shape [batch_size, input_size * 2]: [ema of x, ema of x^2]
        #output is of shape [batch_size, output_size]
        #new_state is of shape [batch_size, input_size * 2]
        #
        gamma = self.sig(self.gamma_logit)
        mean, sq = state.chunk(2, dim=-1)
        new_mean = gamma * mean + (1.0 - gamma) * x
        new_sq = gamma * sq + (1.0 - gamma) * (x * x)
        #variance of the ema, clamped since it can go slightly negative numerically
        var = (new_sq - new_mean * new_mean).clamp(min=0.0)
        std = torch.sqrt(var + self.eps)
        combined = torch.cat((x, new_mean, std), dim=-1)
        output = self.dense(combined)
        new_state = torch.cat((new_mean, new_sq), dim=-1)
        return output, new_state.detach()

    def init_state(self, batch_size):
        #initialize the state to zeros
        return torch.zeros((batch_size, self.input_size * 2), device=self.device)


class EMARNN(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size, n_layers, device, gamma):
        super(EMARNN, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.n_layers = n_layers
        self.device = device
        self.gamma = gamma
        self.act = torch.nn.SiLU()
        self.layers = torch.nn.ModuleList()
        for i in range(n_layers):
            layer_input_size = input_size if i == 0 else hidden_size
            layer_output_size = hidden_size if i < n_layers - 1 else output_size
            self.layers.append(EMARNNLayer(layer_input_size, layer_output_size, device, gamma))
        self.summary()

    def forward(self, x, state):
        #x is of shape [batch_size, input_size]
        #state is a list of length n_layers, each element is of shape [batch_size, hidden_size]
        #output is of shape [batch_size, output_size]
        #new_state is a list of length n_layers, each element is of shape [batch_size, hidden_size]
        new_states = []
        for i, layer in enumerate(self.layers):
            x, new_state = layer(x, state[i])
            if i < self.n_layers - 1:
                #last layer stays purely linear
                x = self.act(x)
            new_states.append(new_state)
        return x, new_states

    def init_state(self, batch_size):
        #initialize the state for all layers
        return [layer.init_state(batch_size) for layer in self.layers]
    
    def summary(self):
        print(f"EMARNN Summary:")
        print(f"Input size: {self.input_size}")
        print(f"Hidden size: {self.hidden_size}")
        print(f"Output size: {self.output_size}")
        print(f"Number of layers: {self.n_layers}")
        print(f"Device: {self.device}")
        print(f"Gamma: {self.gamma}")
        total_params = sum(p.numel() for p in self.parameters())
        print(f"Total parameters: {total_params}")

    def gammas(self):
        ret = []
        for layer in self.layers:
            ret.append(layer.sig(layer.gamma_logit).item())
        return ret