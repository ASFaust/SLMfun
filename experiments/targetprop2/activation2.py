import torch

class TanhTransformLayer:
    def __init__(self):
        self.running_mean = None
        self.last_x = None
        self.last_y = None
        self.eps = 1e-4

    def forward(self, x):
        with torch.no_grad():
            self.last_x = x
            y = torch.tanh(x)
            self.last_y = y
        return y

    def backward(self, y_prime):
        with torch.no_grad():
            y_prime = torch.clamp(y_prime, -1.0+self.eps, 1.0-self.eps)
            abs_diff = torch.abs(y_prime - self.last_y)
            update_mask = abs_diff > self.eps
            target = self.last_x.clone()
            target[update_mask] = torch.atanh(y_prime[update_mask])
            return target

    def backward_norm(self, y_prime):
        with torch.no_grad():
            max_abs = 1.0 - self.eps  # Safe upper bound

            # Compute the scaling factor for the whole vector
            max_value = torch.max(torch.abs(y_prime), dim=1, keepdim=True)[0]  # Max per sample
            scale_factor = torch.clamp(max_abs / max_value, max=1.0)  # Only scale down, not up

            # Apply scaling only if necessary
            y_prime = y_prime * scale_factor  # Ensures no element exceeds (-1,1)

            # Compute target
            target = self.last_x.clone()
            update_mask = torch.abs(y_prime - self.last_y) > self.eps
            target[update_mask] = torch.atanh(y_prime[update_mask])

            return target


def cbrt(x):
    return torch.sign(x) * torch.abs(x) ** (1 / 3)

class CubicTransformLayer:
    def forward(self, x):
        with torch.no_grad():
            y = x ** 3
        return y

    def backward(self, y_prime):
        x_prime = cbrt(y_prime)
        return x_prime


class ReluTransformLayer:
    def __init__(self):
        self.last_x = None
        self.last_y = None
        self.eps = 1e-7
    def forward(self, x):
        with torch.no_grad():
            self.last_x = x
            y = torch.relu(x)
            self.last_y = y
        return y

    def backward(self, y_prime):
        with torch.no_grad():
            #first clamp y_prime to 0
            y_prime = torch.relu(y_prime)
            ret = self.last_x.clone()
            diff = torch.abs(self.last_y - y_prime)
            mask = diff > self.eps
            ret[mask] = y_prime[mask]
            return ret
