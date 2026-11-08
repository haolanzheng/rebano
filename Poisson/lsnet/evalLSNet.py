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
Nx = 128
K = 10
ridge = 1e-6
checkpoint_epoch = 500

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
prefix = Path(__file__).resolve().parents[1] / "data"
output_dir = Path("/work/pi_ychen5_umassd_edu/hzheng1_umassd_edu/rebano_lsnet/Poisson/lsnet")
model_name = f"LSNet_width_{width}_Nd_{n_train}_l_{layers}_basis_{n_basis}_K_{K}"
model_path = output_dir / "model" / f"{model_name}_epoch_{checkpoint_epoch}.pt"
result_dir = output_dir / f"data_epoch_{checkpoint_epoch}"
plot_result_dir = prefix / f"lsnet_epoch_{checkpoint_epoch}"


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run evaluation inside a Slurm allocation.")

    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    print(f"current device : {device}")
    print("LS ridge :", ridge)
    print("Checkpoint :", model_path)
    print("Input data :", prefix)
    print("Results :", result_dir)
    evaluation_start = perf_counter()

    datasets = (
        ("train", "", 0, n_train, "train", result_dir),
        ("ID", "", n_train, n_test, "test", result_dir),
        ("OOD", "_ood", 0, n_test, "test", result_dir / "ood"),
    )

    model = LSNet(n_basis, width, layers).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    x_resid = torch.linspace(0, 1, Nx + 1, device=device)[:-1, None]
    BC_x = torch.tensor([[0.0], [1.0]], device=device)
    # Shared residual matrix for all samples.
    A = residual_matrix(model, x_resid, BC_x).detach()

    with torch.no_grad():
        P = model(x_resid)
        for label, suffix, start, count, split, save_dir in datasets:
            fx = np.load(prefix / f"Random_Poisson1d_trunc_input_f_{K}_{Nx}{suffix}.npy")
            ux = np.load(prefix / f"Random_Poisson1d_trunc_output_u_{K}_{Nx}{suffix}.npy")
            f = torch.from_numpy(fx[:, start:start + count].T.astype(np.float32)).to(device)
            u_data = ux[:, start:start + count].T.astype(np.float32)
            b = residual_rhs(f)
            for _ in range(10):
                c = solve_coefficients(A, b[:1], ridge)
                _ = c @ P.T

            u_pred = torch.zeros(len(f), Nx, device=device)
            total_time = 0.0
            for i in range(len(f)):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = perf_counter()
                c = solve_coefficients(A, b[i:i + 1], ridge)
                u_pred[i] = (c @ P.T).flatten()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                total_time += perf_counter() - t0

            u_pred = u_pred.cpu().numpy()
            rel_err = np.linalg.norm(u_pred - u_data, axis=1) / np.linalg.norm(u_data, axis=1)
            save_dir.mkdir(parents=True, exist_ok=True)
            name = f"{split}_K_{K}_n_{len(f)}_{Nx}"
            np.save(save_dir / f"LSNet_solutions_{name}.npy", u_pred.T)
            np.save(save_dir / f"LSNet_rel_err_{name}.npy", rel_err)
            destination = plot_result_dir / "ood" if label == "OOD" else plot_result_dir
            destination.mkdir(parents=True, exist_ok=True)
            for quantity in ("solutions", "rel_err"):
                filename = f"LSNet_{quantity}_{name}.npy"
                shutil.copyfile(save_dir / filename, destination / filename)
            print(f"mean rel {label} err : {rel_err.mean()}, largest rel {label} err : {rel_err.max()}")
            print(f"total evaluation time on {label} dataset : {total_time} seconds")
            print(f"avg evaluation time on {label} dataset : {total_time / len(f)} seconds")

    provenance = f"Checkpoint: {model_path}\nInput data: {prefix}\nResults: {result_dir}\n"
    (result_dir / "EVAL_SOURCE.txt").write_text(provenance)
    (plot_result_dir / "EVAL_SOURCE.txt").write_text(provenance)
    print("Plotting results :", plot_result_dir)

    if device.type == "cuda":
        torch.cuda.synchronize()
    print("Total evaluation time (including setup and output) :",
          perf_counter() - evaluation_start, "seconds")


if __name__ == "__main__":
    main()
