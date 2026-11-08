import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from lsnet import LSNet
from lsnet_data import stage_input, load_coefficients
from lsnet_loss import DarcyLoss, solve_coefficients


n_train = 1000
n_test = 200
n_basis = 48
width = 280
layers = 6
Nx = 100
K = 8
Nex, Ney = 8, 8
N_quad = 16
N_BC = 100
ridge = 1e-6
checkpoint_epoch = 100

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
output_dir = Path("/work/pi_ychen5_umassd_edu/hzheng1_umassd_edu/rebano_lsnet/Darcy/lsnet")
prefix = Path(__file__).resolve().parents[1] / "data"
model_name = f"LSNet_width_{width}_Nd_{n_train}_l_{layers}_basis_{n_basis}_K_{K}"
model_path = output_dir / "model" / f"{model_name}_epoch_{checkpoint_epoch}.pt"
result_dir = output_dir / f"data_epoch_{checkpoint_epoch}"
plot_result_dir = prefix / f"lsnet_epoch_{checkpoint_epoch}"
input_dir = output_dir / "input_plot_data"
cache_dir = output_dir / "cache_plot_data"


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

    model = LSNet(n_basis, width, layers).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    objective = DarcyLoss(Nex, Ney, N_quad, N_BC, device)
    points = objective.xy_quad.detach().cpu().numpy()
    # Reuse basis derivatives across samples.
    terms = tuple(term.detach() for term in objective.basis_terms(model))
    grid = torch.linspace(0, 1, Nx + 1, device=device)[:-1]
    X, Y = torch.meshgrid(grid, grid, indexing="ij")
    xy_test = torch.stack((X.flatten(), Y.flatten()), dim=1)
    datasets = (
        ("train", "", 0, n_train, "train", result_dir),
        ("ID", "", n_train, n_test, "test", result_dir),
        ("OOD", "_ood", 0, n_test, "test", result_dir / "ood"),
    )

    with torch.no_grad():
        P = model(xy_test)
        for label, suffix, start, count, split, save_dir in datasets:
            cache_name = f"a_{label}_K_{K}_s{Nx}_q{N_quad}_e{Nex}_{Ney}_start{start}_n{count}.npy"
            input_file = stage_input(prefix / f"Random_Darcy_trunc_input_a_{K}_{Nx}{suffix}.npy", input_dir)
            solution_file = stage_input(prefix / f"Random_Darcy_trunc_output_u_{K}_{Nx}{suffix}.npy", input_dir)
            values = load_coefficients(input_file,
                                       points, start, count, cache_dir / cache_name)
            fields = np.load(solution_file, mmap_mode="r")
            if start + count > fields.shape[-1]:
                raise ValueError("Requested samples exceed the available Darcy solutions")
            reference = fields[:-1, :-1, start:start + count].transpose(2, 1, 0)
            reference = reference.reshape(count, -1).astype(np.float32)
            a = torch.from_numpy(values).to(device)
            b = objective.rhs.expand(1, -1)
            for _ in range(10):
                A = objective.matrix(terms, a[:1])
                c = solve_coefficients(A, b, ridge)
                _ = c @ P.T

            u_pred = torch.zeros(count, Nx ** 2, device=device)
            total_time = 0.0
            for i in range(count):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = perf_counter()
                # Include matrix assembly in online timing.
                A = objective.matrix(terms, a[i:i + 1])
                c = solve_coefficients(A, b, ridge)
                u_pred[i] = (c @ P.T).flatten()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                total_time += perf_counter() - t0

            u_pred = u_pred.cpu().numpy()
            rel_err = np.linalg.norm(u_pred - reference, axis=1) / np.linalg.norm(reference, axis=1)
            save_dir.mkdir(parents=True, exist_ok=True)
            name = f"{split}_K_{K}_n_{count}"
            # Save as (Nx, Nx, n_samples).
            solutions = u_pred.reshape(count, Nx, Nx).transpose(2, 1, 0)
            np.save(save_dir / f"LSNet_solutions_{name}.npy", solutions)
            np.save(save_dir / f"LSNet_rel_err_{name}.npy", rel_err)
            print(f"mean rel {label} err : {rel_err.mean()}, largest rel {label} err : {rel_err.max()}")
            print(f"total evaluation time on {label} dataset : {total_time} seconds")
            print(f"avg evaluation time on {label} dataset : {total_time / count} seconds")

    (result_dir / "EVAL_SOURCE.txt").write_text(
        f"Checkpoint: {model_path}\nInput data: {prefix}\nResults: {result_dir}\n")

    # Link results without copying arrays.
    if not plot_result_dir.exists():
        plot_result_dir.symlink_to(result_dir, target_is_directory=True)
    print("Plotting results :", plot_result_dir)

    if device.type == "cuda":
        torch.cuda.synchronize()
    print("Total evaluation time (including setup and output) :",
          perf_counter() - evaluation_start, "seconds")


if __name__ == "__main__":
    main()
