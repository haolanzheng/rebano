import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from lsnet import LSNet
from lsnet_loss import residual_matrix, residual_rhs, solve_coefficients


n_train = 1000
n_basis = 8
width = 60
layers = 3
Nx = 128
K = 10

batch_size = 16
epochs = 500
learning_rate = 0.001
final_learning_rate = 0.0001
ridge = 1e-6
save_every = 50
seed = 0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
prefix = Path(__file__).resolve().parents[1] / "data"
model_dir = Path("/work/pi_ychen5_umassd_edu/hzheng1_umassd_edu/rebano_lsnet/Poisson/lsnet/model")
model_name = f"LSNet_width_{width}_Nd_{n_train}_l_{layers}_basis_{n_basis}_K_{K}"


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run training inside a Slurm allocation.")

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    print(f"current device : {device}")
    print("LS ridge :", ridge)

    fx = np.load(prefix / f"poisson1d_input_f_K_{K}_s{Nx}.npy")
    f_train = torch.from_numpy(fx[:, :n_train].T.astype(np.float32))
    train_loader = torch.utils.data.DataLoader(f_train, batch_size=batch_size, shuffle=True)

    x_resid = torch.linspace(0, 1, Nx + 1, device=device)[:-1, None]
    BC_x = torch.tensor([[0.0], [1.0]], device=device)

    model = LSNet(n_basis, width, layers).to(device)
    print("LS-Net parameters :", sum(p.numel() for p in model.parameters()))
    print("ReBaNO PINN total parameters :", n_basis * 901)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, eps=1e-7)
    gamma = (final_learning_rate / learning_rate) ** (1 / (epochs * len(train_loader)))
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)

    model_dir.mkdir(parents=True, exist_ok=True)
    losses = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = perf_counter()
        for f in train_loader:
            f = f.to(device)
            optimizer.zero_grad()
            A = residual_matrix(model, x_resid, BC_x)
            b = residual_rhs(f)
            c = solve_coefficients(A, b, ridge)
            loss = torch.mean(torch.sum((c @ A.T - b) ** 2, dim=1))
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite LS-Net loss")
            loss.backward()
            optimizer.step()
            scheduler.step()
            train_loss += loss.item() * len(f)

        train_loss /= n_train
        losses.append(train_loss)
        if device.type == "cuda":
            torch.cuda.synchronize()
        epoch_time = perf_counter() - t1
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(f"Epoch : {ep}, Epoch time : {epoch_time:.3f} seconds, "
                  f"Train Loss : {train_loss:.8e}", flush=True)
        if ep % save_every == 0 or ep == epochs:
            torch.save(model.state_dict(), model_dir / f"{model_name}_epoch_{ep}.pt")
            np.save(model_dir / f"{model_name}_loss.npy", np.asarray(losses, dtype=np.float32))

    if device.type == "cuda":
        torch.cuda.synchronize()
    print("Total training time is :", perf_counter() - t0, "seconds")
    print("Total epoch is :", epochs)
    print("Final loss is :", losses[-1])


if __name__ == "__main__":
    main()
