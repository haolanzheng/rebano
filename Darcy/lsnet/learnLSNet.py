import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from lsnet import LSNet
from lsnet_data import stage_input, load_coefficients
from lsnet_loss import DarcyLoss, solve_coefficients


n_train = 1000
n_basis = 48
width = 280
layers = 6
Nx = 100
K = 8
Nex, Ney = 8, 8
N_quad = 20
N_BC = 100

batch_size = 16
epochs = 100
learning_rate = 0.001
step_size = 100
gamma = 0.5
weight_decay = 1e-4
ridge = 1e-6
save_every = 50
seed = 0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
output_dir = Path("/work/pi_ychen5_umassd_edu/hzheng1_umassd_edu/rebano_lsnet/Darcy/lsnet")
prefix = Path(__file__).resolve().parents[1] / "data"
model_dir = output_dir / "model"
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

    objective = DarcyLoss(Nex, Ney, N_quad, N_BC, device)
    points = objective.xy_quad.detach().cpu().numpy()
    cache_name = f"a_train_K_{K}_s{Nx}_q{N_quad}_e{Nex}_{Ney}_start0_n{n_train}.npy"
    input_file = stage_input(prefix / f"darcy_input_a_K_{K}_s{Nx}.npy", output_dir / "input")
    a_train = load_coefficients(input_file, points, 0, n_train, output_dir / "cache" / cache_name)
    train_loader = torch.utils.data.DataLoader(
        torch.from_numpy(a_train), batch_size=batch_size, shuffle=True)

    model = LSNet(n_basis, width, layers).to(device)
    pinn_layers = [2, 40, 40, 40, 40, 40, 40, 1]
    pinn_params = sum((a + 1) * b for a, b in zip(pinn_layers, pinn_layers[1:]))
    print("LS-Net parameters :", sum(p.numel() for p in model.parameters()))
    print("ReBaNO PINN total parameters :", n_basis * pinn_params)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate,
                                 weight_decay=weight_decay, eps=1e-8)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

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
        for a in train_loader:
            a = a.to(device)
            optimizer.zero_grad()
            terms = objective.basis_terms(model)
            A = objective.matrix(terms, a)
            b = objective.rhs.expand(len(a), -1)
            c = solve_coefficients(A, b, ridge)
            residual = (A @ c[:, :, None])[:, :, 0] - b
            loss = torch.mean(torch.sum(residual ** 2, dim=1))
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite LS-Net loss")
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(a)

        scheduler.step()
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
