import torch

def cbrt(x):
    return torch.sign(x) * torch.abs(x) ** (1 / 3)

class CubicActivation:
    def __init__(self):
        self.last_x = None
        self.last_y = None
        self.eps = 1e-4

    def forward(self, x):
        with torch.no_grad():
            self.last_x = x
            self.last_y = x ** 3
        return self.last_y

    def inverse(self, y_prime):
        #y_prime now has shape (batch_size, out_dim, in_dim)
        with torch.no_grad():
            self.last_y = self.last_y.unsqueeze(1).expand_as(y_prime)
            self.last_x = self.last_x.unsqueeze(1).expand_as(y_prime)
            pre_x = cbrt(y_prime)

            abs_diff = torch.abs(y_prime - self.last_y)
            update_mask = abs_diff > self.eps
            result = self.last_x.clone()
            result[update_mask] = pre_x[update_mask]

            self.last_y = None
            self.last_x = None #free up memory

            return result


class TanhActivation:
    def __init__(self):
        self.last_x = None
        self.last_y = None
        self.eps = 1e-4

    def forward(self, x):
        with torch.no_grad():
            self.last_x = x
            self.last_y = torch.tanh(x)
        return self.last_y

    def inverse(self, y_prime):
        with torch.no_grad():
            self.last_y = self.last_y.unsqueeze(1).expand_as(y_prime)
            self.last_x = self.last_x.unsqueeze(1).expand_as(y_prime)

            y_prime = torch.clamp(y_prime, -1.0 + self.eps, 1.0 - self.eps)  # Prevent instability

            # Compute approximate inverse
            pre_x = torch.atanh(y_prime)

            # Blend with the last input for stability
            abs_diff = torch.abs(y_prime - self.last_y)
            update_mask = abs_diff > self.eps
            result = self.last_x.clone()
            result[update_mask] = pre_x[update_mask]

            self.last_y = None
            self.last_x = None

            return result


class CbrtActivation:
    def __init__(self):
        self.last_x = None
        self.last_y = None
        self.eps = 1e-4

    def forward(self, x):
        with torch.no_grad():
            self.last_x = x
            self.last_y = cbrt(x)
        return self.last_y

    def inverse(self, y_prime):
        with torch.no_grad():
            self.last_y = self.last_y.unsqueeze(1).expand_as(y_prime)
            self.last_x = self.last_x.unsqueeze(1).expand_as(y_prime)
            pre_x = y_prime ** 3

            abs_diff = torch.abs(y_prime - self.last_y)
            update_mask = abs_diff > self.eps
            result = self.last_x.clone()
            result[update_mask] = pre_x[update_mask]

            self.last_y = None
            self.last_x = None

            return result