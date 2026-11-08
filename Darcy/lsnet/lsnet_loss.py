import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[1] / "ReBaNO"))
from GaussJacobiQuadRule_V3 import GaussLobattoJacobiWeights
from D_data import create_BC_data


class DarcyLoss:
    def __init__(self, Nex=8, Ney=8, N_quad=20, N_BC=100, device="cpu"):
        self.Nex = Nex
        self.Ney = Ney
        self.Nq = N_quad ** 2
        self.n_test = (Nex - 1) * (Ney - 1)
        self.N_BC = N_BC

        nodes, weights = GaussLobattoJacobiWeights(N_quad, 0, 0)
        qx, qy = np.meshgrid(nodes, nodes)
        wx, wy = np.meshgrid(weights, weights)
        self.XY_quad = torch.tensor(np.column_stack((qx.ravel(), qy.ravel())),
                                    dtype=torch.float32, device=device)
        self.WXY_quad = torch.tensor(np.column_stack((wx.ravel(), wy.ravel())),
                                     dtype=torch.float32, device=device)
        self.grid_x = torch.linspace(0, 1, Nex + 1, dtype=torch.float32, device=device)[:, None]
        self.grid_y = torch.linspace(0, 1, Ney + 1, dtype=torch.float32, device=device)[:, None]
        qx, qy = self.XY_quad[:, 0], self.XY_quad[:, 1]
        weight = self.WXY_quad[:, 0] * self.WXY_quad[:, 1]

        # Map quadrature points to each hat support.
        jac_x = (self.grid_x[2:] - self.grid_x[:-2]) / 2
        jac_y = (self.grid_y[2:] - self.grid_y[:-2]) / 2
        xq = self.grid_x[:-2] + jac_x * (qx + 1)
        yq = self.grid_y[:-2] + jac_y * (qy + 1)
        XQ = xq[:, None, :].expand(Nex - 1, Ney - 1, self.Nq)
        YQ = yq[None, :, :].expand(Nex - 1, Ney - 1, self.Nq)
        self.xy_quad = torch.stack((XQ.reshape(-1), YQ.reshape(-1)), dim=1)

        phi_x, phi_y = 1 - qx.abs(), 1 - qy.abs()
        dphi_x = torch.where(qx > 0, -torch.ones_like(qx), torch.ones_like(qx))
        dphi_y = torch.where(qy > 0, -torch.ones_like(qy), torch.ones_like(qy))
        jac = jac_x * jac_y.T
        self.weight_x = (jac / jac_x)[:, :, None] * (weight * dphi_x * phi_y)
        self.weight_y = (jac / jac_y.T)[:, :, None] * (weight * phi_x * dphi_y)
        load = (jac[:, :, None] * (weight * phi_x * phi_y)).sum(dim=-1).reshape(-1, 1)

        # H1 Gram matrix: mass + stiffness.
        hx, hy = 1.0 / Nex, 1.0 / Ney
        ix = torch.eye(Nex - 1, dtype=torch.float32, device=device)
        iy = torch.eye(Ney - 1, dtype=torch.float32, device=device)
        ox = torch.diag(torch.ones(Nex - 2, dtype=torch.float32, device=device), diagonal=1)
        oy = torch.diag(torch.ones(Ney - 2, dtype=torch.float32, device=device), diagonal=1)
        mx = 2 * hx / 3 * ix + hx / 6 * (ox + ox.T)
        my = 2 * hy / 3 * iy + hy / 6 * (oy + oy.T)
        kx = 2 / hx * ix - (ox + ox.T) / hx
        ky = 2 / hy * iy - (oy + oy.T) / hy
        self.gram = torch.kron(mx, my) + torch.kron(kx, my) + torch.kron(mx, ky)
        self.chol = torch.linalg.cholesky(self.gram)
        # ||L^-1 r||^2 = r^T G^-1 r.
        load = torch.linalg.solve_triangular(self.chol, load, upper=False).flatten()
        self.BC_xy = tuple(points.to(device=device, dtype=torch.float32)
                           for points in create_BC_data(0, 1, 0, 1, N_BC))
        self.rhs = torch.cat((load, load.new_zeros(4 * (N_BC + 1))))

    def basis_terms(self, model):
        _, Px, Py = model.basis_derivatives(self.xy_quad)
        shape = (self.Nex - 1, self.Ney - 1, self.Nq, model.n_basis)
        weighted = (self.weight_x[..., None] * Px.reshape(shape)
                    + self.weight_y[..., None] * Py.reshape(shape))
        weighted = weighted.reshape(self.n_test, self.Nq, model.n_basis)
        # Boundary weight: 100 on each side.
        boundary = torch.cat([model(points) for points in self.BC_xy], dim=0)
        boundary = boundary * math.sqrt(100.0 / (self.N_BC + 1))
        return weighted, boundary

    def matrix(self, terms, a):
        weighted, boundary = terms
        a = a.reshape(len(a), self.n_test, self.Nq)
        interior = torch.einsum("beq,eqr->ber", a, weighted)
        interior = torch.linalg.solve_triangular(self.chol, interior, upper=False)
        return torch.cat((interior, boundary.expand(len(a), -1, -1)), dim=1)


def solve_coefficients(A, b, ridge=1e-6):
    # Hold c fixed during the basis update.
    with torch.no_grad():
        eye = torch.eye(A.shape[-1], dtype=A.dtype, device=A.device)
        regularization = math.sqrt(ridge) * eye.expand(len(A), -1, -1)
        A_ls = torch.cat((A.detach(), regularization), dim=1)
        b_ls = torch.cat((b.detach(), b.new_zeros(len(b), A.shape[-1])), dim=1)
        return torch.linalg.lstsq(A_ls, b_ls[:, :, None], driver="gels").solution[:, :, 0]
