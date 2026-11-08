import os
import shutil
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from lsnet import LSNet
from lsnet_loss import residual_matrix, residual_rhs, solve_coefficients


n_train = 1000
n_test = 1000
n_basis = 8
width = 60
layers = 3
K = 10
Nx_test = 128
resolutions = [32, 50, 64, 100, 128, 200, 256, 400, 512, 800, 1024]
ridge = 1e-6
checkpoint_epoch = 100

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
prefix = Path(__file__).resolve().parents[1] / "data"
output_dir = Path("/work/pi_ychen5_umassd_edu/hzheng1_umassd_edu/rebano_lsnet/Poisson/lsnet")
model_name = f"LSNet_width_{width}_Nd_{n_train}_l_{layers}_basis_{n_basis}_K_{K}"
model_path = output_dir / "model" / f"{model_name}_epoch_{checkpoint_epoch}.pt"
result_dir = output_dir / f"data_epoch_{checkpoint_epoch}" / "discretization"
plot_result_dir = prefix / f"lsnet_epoch_{checkpoint_epoch}" / "discretization"


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run evaluation inside a Slurm allocation.")

    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    print(f"current device : {device}")
    print("Checkpoint :", model_path)
    print("Input data :", prefix)
    print("LS ridge :", ridge)
    print("Error grid :", Nx_test)
    print("Results :", result_dir)
    evaluation_start = perf_counter()

    # Original ID data on a fixed error grid.
    ux = np.load(prefix / f"poisson1d_output_u_K_{K}_s{Nx_test}.npy", mmap_mode="r")
    u_test = ux[:, n_train:n_train + n_test].T.astype(np.float32)
    if u_test.shape != (n_test, Nx_test):
        raise ValueError("Reference data do not contain the requested ID samples and error grid")

    model = LSNet(n_basis, width, layers).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    x_test = torch.linspace(0, 1, Nx_test + 1, device=device)[:-1, None]
    BC_x = torch.tensor([[0.0], [1.0]], device=device)
    with torch.no_grad():
        P = model(x_test)

    result_dir.mkdir(parents=True, exist_ok=True)
    plot_result_dir.mkdir(parents=True, exist_ok=True)
    for Nx in resolutions:
        fx = np.load(prefix / f"poisson1d_input_f_K_{K}_s{Nx}.npy", mmap_mode="r")
        f_test = fx[:, n_train:n_train + n_test].T.astype(np.float32)
        if f_test.shape != (n_test, Nx):
            raise ValueError(f"Input data at Nx={Nx} do not contain the requested ID samples")
        f = torch.from_numpy(f_test).to(device)
        b = residual_rhs(f)
        x_resid = torch.linspace(0, 1, Nx + 1, device=device)[:-1, None]
        # Basis derivatives require autograd.
        A = residual_matrix(model, x_resid, BC_x).detach()

        with torch.no_grad():
            for _ in range(10):
                c = solve_coefficients(A, b[:1], ridge)
                _ = c @ P.T

            u_pred = torch.zeros(n_test, Nx_test, device=device)
            total_time = 0.0
            for i in range(n_test):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = perf_counter()
                c = solve_coefficients(A, b[i:i + 1], ridge)
                u_pred[i] = (c @ P.T).flatten()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                total_time += perf_counter() - t0

        u_pred = u_pred.cpu().numpy()
        rel_err = np.linalg.norm(u_pred - u_test, axis=1) / np.linalg.norm(u_test, axis=1)
        filename = f"LSNet_rel_err_test_K_{K}_n_{n_test}_s{Nx}.npy"
        np.save(result_dir / filename, rel_err)
        shutil.copyfile(result_dir / filename, plot_result_dir / filename)
        print(f"Nx : {Nx}, mean rel ID err : {rel_err.mean()}", flush=True)
        print(f"total evaluation time : {total_time} seconds")
        print(f"avg evaluation time : {total_time / n_test} seconds")

    provenance = (
        f"Checkpoint: {model_path}\nInput data: {prefix}/poisson1d_input_f_K_{K}_s{{Nx}}.npy\n"
        f"Reference: {prefix}/poisson1d_output_u_K_{K}_s{Nx_test}.npy\n"
        f"ID samples: {n_train}:{n_train + n_test}\nResidual grids: {resolutions}\n"
        f"Error grid: {Nx_test}\nRidge: {ridge}\nResults: {result_dir}\n")
    (result_dir / "EVAL_SOURCE.txt").write_text(provenance)
    (plot_result_dir / "EVAL_SOURCE.txt").write_text(provenance)
    print("Plotting results :", plot_result_dir)
    if device.type == "cuda":
        torch.cuda.synchronize()
    print("Total evaluation time (including setup and output) :",
          perf_counter() - evaluation_start, "seconds")


if __name__ == "__main__":
    main()
