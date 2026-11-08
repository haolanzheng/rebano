import torch
import torch.nn as nn
import torch.autograd as autograd


class LSNet(nn.Module):
    def __init__(self, n_basis=48, width=280, layers=6):
        super().__init__()
        self.n_basis = n_basis
        sizes = [2] + [width] * layers + [n_basis]
        self.linears = nn.ModuleList([
            nn.Linear(sizes[i], sizes[i + 1], dtype=torch.float32)
            for i in range(len(sizes) - 1)
        ])
        for layer in self.linears:
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, xy):
        a = xy
        for layer in self.linears[:-1]:
            a = torch.sin(layer(a))
        return self.linears[-1](a)

    def basis_derivatives(self, xy):
        # Spatial derivatives of all basis functions.
        dx = torch.zeros_like(xy)
        dy = torch.zeros_like(xy)
        dx[:, 0] = 1.0
        dy[:, 1] = 1.0
        P, Px = autograd.functional.jvp(self, xy, dx, create_graph=True)
        _, Py = autograd.functional.jvp(self, xy, dy, create_graph=True)
        return P, Px, Py
