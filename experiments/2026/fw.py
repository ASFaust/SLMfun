import torch


class FastWeightRNNLayer(torch.nn.Module):
    def __init__(self, input_size, output_size):
        super(FastWeightRNNLayer, self).__init__()
        self.input_size = input_size
        self.output_size = output_size

        #init w1 correctly with normal dist and such that the variance of the output is 1.0    
        self.w1 = torch.nn.Parameter(torch.randn(input_size, output_size) / (input_size ** 0.5))
   
    def reset_state(self, batch_size):
        #state consists of the fast weights, as well as the previous output of the layer
        #fast weights are of shape [batch_size, output_size, input_size]
        #previous output is of shape [batch_size, output_size]
        self.fast_weights = torch.zeros((batch_size, self.output_size, self.input_size), device=self.w1.device)
        #self.prev_output = torch.zeros((batch_size, self.output_size), device=self.w1.device)
    
        return self.fast_weights #, self.prev_output

    def forward(self, x, state=None):
        if state is None:
            state = self.reset_state(x.size(0))
        #fast_weights, prev_output = state
        fast_weights = state
        #x is of shape [batch_size, input_size]
        #fast_weights is of shape [batch_size, output_size, input_size]
        #output is of shape [batch_size, output_size]
        #first, broadcast self.w1 to the batch size, then add w1 and fast weights together, then multiply by x
        w = self.w1.unsqueeze(0) + fast_weights #shape: [batch_size, output_size, input_size]
        output = torch.bmm(w, x.unsqueeze(-1)).squeeze(-1) #shape: [batch_size, output_size]

        #now the innovative part: fast weights are updated per neuron: a*old_fast_weights + b*x, where a and b are dynamic parameters controlled
        #by different inputs. the inputs are, per neuron: 
        # * the current output of the neuron (output)
        # * the previous output of the neuron (prev_output)
        # * last a
        # * last b
        # * recurrent channel c of the controller net
        # -> that gives a tiny 5x3 + 3(bias) = 18 param linear layer (to be decided wether per neuron or shared in the layer), 
        # which outputs a, b and c. (sigmoid for all outputs). 
        # also to be decided: wether we add recurrent weights to w1 and fast weights, or just feedforward. 