import torch
import torch.nn as nn
import torch.autograd as autograd


class LSNet(nn.Module):
    def __init__(self, n_basis=8, width=60, layers=3):
        super().__init__()
        self.n_basis = n_basis
        sizes = [1] + [width] * layers + [n_basis]
        self.linears = nn.ModuleList([
            nn.Linear(sizes[i], sizes[i + 1], dtype=torch.float32)
            for i in range(len(sizes) - 1)
        ])

        for layer in self.linears:
            nn.init.normal_(layer.weight, mean=0.0, std=0.3)
            nn.init.normal_(layer.bias, mean=0.0, std=0.2)

    def forward(self, x):
        a = x - 0.5
        for layer in self.linears[:-1]:
            a = torch.tanh(layer(a))
        return self.linears[-1](a)

    def basis_derivatives(self, x):
        x = x.detach().clone().requires_grad_(True)
        P = self(x)
        Px, Pxx = [], []
        # Differentiate each basis separately.
        for i in range(self.n_basis):
            p = P[:, i:i + 1]
            px = autograd.grad(p, x, torch.ones_like(p), create_graph=True)[0]
            pxx = autograd.grad(px, x, torch.ones_like(px), create_graph=True)[0]
            Px.append(px)
            Pxx.append(pxx)
        return P, torch.cat(Px, dim=1), torch.cat(Pxx, dim=1)
