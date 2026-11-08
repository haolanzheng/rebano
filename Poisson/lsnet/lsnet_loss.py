import math
import torch


def residual_matrix(model, x_resid, BC_x):
    _, _, Pxx = model.basis_derivatives(x_resid)
    P_BC = model(BC_x)
    # mean(residual^2) + mean(boundary^2).
    return torch.cat((Pxx / math.sqrt(len(x_resid)),
                      P_BC / math.sqrt(len(BC_x))), dim=0)


def residual_rhs(f):
    return torch.cat((-f / math.sqrt(f.shape[1]), f.new_zeros(len(f), 2)), dim=1)


def solve_coefficients(A, b, ridge=1e-6):
    # Hold c fixed during the basis update.
    with torch.no_grad():
        eye = torch.eye(A.shape[1], dtype=A.dtype, device=A.device)
        A_ls = torch.cat((A.detach(), math.sqrt(ridge) * eye), dim=0)
        b_ls = torch.cat((b.detach().T, b.new_zeros(A.shape[1], len(b))), dim=0)
        return torch.linalg.lstsq(A_ls, b_ls, driver="gels").solution.T.contiguous()
