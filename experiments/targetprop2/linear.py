import torch


class TargetPropLinear:
    def __init__(self, in_dim, out_dim, pre_activation=None, use_bias=True):
        self.weight = torch.randn((out_dim, in_dim), requires_grad=False) * 0.001#* 0.1
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.last_x = None
        self.last_y = None
        self.w_acc = torch.zeros_like(self.weight, requires_grad=False)
        self.pre_activation = pre_activation  # Reference to previous activation function
        self.use_bias = use_bias

    def forward(self, x):
        with torch.no_grad():
            self.last_x = x
            self.last_y = torch.matmul(x, self.weight.T)
        return self.last_y

    def backward(self, y_prime):
        with torch.no_grad():
            dy = y_prime - self.last_y
            x_norm = (self.last_x * self.last_x).sum(dim=1, keepdim=True)
            factor = dy / (x_norm + 1e-8)
            dw = torch.matmul(factor.T, self.last_x) / self.last_x.shape[0]

            #self.w_acc = self.w_acc * 0.99 + dw
            #self.weight += self.w_acc * 0.01
            self.weight += dw

            # If there's no activation function before this layer, we stop here
            if self.pre_activation is None:
                return None  # No need to compute dx

            # Compute dx
            w_norm = (self.weight * self.weight).sum(dim=1, keepdim=True).T
            factor = dy / (w_norm + 1e-8) #has shape (batch_size, out_dim)
            dx = factor.unsqueeze(2) * self.weight.unsqueeze(0) #has shape (batch_size, out_dim, in_dim)
            target_x = self.last_x.unsqueeze(1) + dx
            if self.use_bias:
                target_x = target_x[:,:,:-1] #remove bias
            pre_activation_x = self.pre_activation.inverse(target_x).mean(dim=1) #mean over neurons, resulting in shape (batch_size, in_dim)
            return pre_activation_x #has shape (batch_size, in_dim), target for the next linear layer
