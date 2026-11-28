# ReBaNO: Reduced Basis Neural Operator Mitigating Generalization Gaps and Achieving Discretization Invariance

### Haolan Zheng<sup>1</sup>, Yanlai Chen<sup>1</sup>, Jiequn Han<sup>2</sup>, Yue Yu<sup>3</sup>

<sup>1</sup> Department of Mathematics, University of Massachusetts Dartmouth, North Dartmouth, MA  
<sup>2</sup> Flatiron Institute, New York, NY  
<sup>3</sup> Department of Mathematics, Lehigh University, Bethlehem, PA

**Paper:** [arXiv:2509.09611](https://arxiv.org/abs/2509.09611)

ReBaNO is a label-free, reduced basis-driven neural operator for PDEs. It combines an adaptively constructed basis of full-order PINN solutions with a nonlinear physics-based coefficient map and a linear synthesis map.

<p align="center">
<img src="figs/rebano_arch.png" alt="ReBaNO architecture: nonlinear physics-based coefficient map and linear synthesis map" width="90%"/><br>
<em>ReBaNO architecture</em>
</p>

## Abstract

We propose a novel label-free operator learning algorithm, the Reduced Basis Neural Operator (ReBaNO), to solve a group of PDEs with multiple distinct inputs. Inspired by the Reduced Basis Method and the recently introduced Generative Pre-Trained Physics-Informed Neural Networks, ReBaNO relies on a mathematically rigorous greedy algorithm to build its network structure offline adaptively from the ground up. Knowledge distillation via task-specific activation function allows ReBaNO to have a compact architecture requiring low computational cost online while embedding physics. In comparison to state-of-the-art operator learning algorithms such as PCA-Net, DeepONet, FNO, and CNO, numerical results demonstrate that ReBaNO significantly outperforms them in terms of eliminating/shrinking the generalization gap for both in- and out-of-distribution tests and achieving strict discretization invariance.

## Key Features

- **Physics-based generalization.** For each new input, ReBaNO determines the reduced coefficients by minimizing the governing-equation residual. The benchmarks evaluate both absolute errors and test-to-training error ratios on in-distribution (ID) and out-of-distribution (OOD) inputs.
- **Discretization invariance.** Continuous neural basis functions and residual-based coefficient determination allow evaluation on new input grids without retraining the basis. In the Poisson resolution study, ReBaNO maintains nearly constant errors from 32 to 1024 input points.
- **Label-free, adaptive basis construction.** No external paired solution labels are needed for training. A residual-driven greedy algorithm selects representative inputs and trains full-order PINNs offline; only the reduced coefficients are optimized online. The experiments use 8, 48, and 20 basis functions for Poisson, Darcy flow, and Navier–Stokes, respectively.

## Experiments

We study 1D Poisson, 2D Darcy flow, and 2D Navier–Stokes equations, comparing ReBaNO with PCA-Net, DeepONet, FNO, and CNO. The revised manuscript also includes PINO for Poisson and **LS-Net for Poisson and Darcy flow**. LS-Net uses the same training inputs and basis sizes as ReBaNO, with comparable total network parameter counts.

ReBaNO greedily adds basis functions for inputs with the largest residual indicators; LS-Net jointly trains a fixed number of basis functions by minimizing the average residual loss. ReBaNO has lower mean and maximum ID/OOD errors than LS-Net in both linear benchmarks. LS-Net has a smaller OOD-to-training error ratio for Poisson, while their ratios are similar for Darcy (1.091 for LS-Net and 1.085 for ReBaNO). LS-Net has shorter inference times in both problems. ReBaNO also applies to nonlinear PDEs, as demonstrated by Navier–Stokes.

<p align="center">
<img src="figs/rebano_benchmarks.png" alt="Accuracy and generalization benchmarks for Poisson, Darcy flow, and Navier–Stokes, including LS-Net on the two linear problems" width="100%"/><br>
<em>Mean and maximum relative L<sup>2</sup> errors, test-to-training error ratios, and label requirements.</em>
</p>

### Discretization Invariance

Both ReBaNO and LS-Net maintain nearly constant errors across the tested Poisson input resolutions, with ReBaNO consistently more accurate. Both use continuous neural basis functions and determine coefficients from residuals on the new grid without retraining the basis. FNO and CNO show larger errors below the training resolution. All four models are trained at 128 input points; predictions are compared on a fixed output grid.

<p align="center">
<img src="figs/discretization_invar_test.png" alt="Poisson discretization test comparing FNO, CNO, LS-Net, and ReBaNO" width="65%"/><br>
<em>Mean relative L<sup>2</sup> errors across input resolutions; red circles indicate the training resolution.</em>
</p>

### Out-of-Distribution Generalization

The OOD inputs have smaller correlation lengths than the training inputs. ReBaNO achieves test-to-training error ratios close to one for ID tests and reduces OOD generalization gaps, particularly for Darcy flow and Navier–Stokes. A smaller ratio does not necessarily imply a smaller absolute error: CNO is most accurate for Darcy flow, while FNO is most accurate for Navier–Stokes in these benchmarks.

<p align="center">
<img src="figs/Poisson_box_plot_relative_error.png" alt="Poisson training and OOD error distributions, including LS-Net" width="80%"/><br>
<em>Poisson: training and OOD relative L<sup>2</sup> errors.</em>
</p>

<p align="center">
<img src="figs/Darcy_box_plot_relative_error.png" alt="Darcy flow training and OOD error distributions, including LS-Net" width="80%"/><br>
<em>Darcy flow: training and OOD relative L<sup>2</sup> errors. Numbers above the boxes indicate mean OOD-to-training error ratios.</em>
</p>

## Requirements

```text
Python     = 3.10.14
NumPy      = 1.26.4
PyTorch    = 2.4.0+cu124
Matplotlib = 3.8.4
```

Julia is used for the reference solvers and data-generation scripts.

## Codebase Structure

| Directory | Contents |
| --- | --- |
| `Poisson/ReBaNO/`, `Darcy/ReBaNO/`, `NS/ReBaNO/` | PINN basis construction, reduced coefficient optimization, and evaluation |
| `Poisson/NO/`, `Darcy/NO/`, `NS/NO/` | PCA-Net, DeepONet, and FNO baselines |
| `CNO/` | CNO baseline |
| `Poisson/lsnet/`, `Darcy/lsnet/` | LS-Net training and evaluation |
| `figs/` | Figures used in this README |

The `*_data_gen.jl` scripts generate input fields and reference solutions for supervised baselines and error evaluation. ReBaNO and LS-Net training use input fields and physics residuals rather than paired solution labels.

## Usage

Run the scripts from their respective directories after preparing the data and configuring local data/output paths. For example, to train and evaluate ReBaNO for Darcy flow:

```bash
cd Darcy/ReBaNO
python D_main.py
python D_test.py
```

The corresponding entry points are `Poisson_main.py` / `Poisson_test.py` for Poisson and `NS_main.py` / `NS_test.py` for Navier–Stokes.

For LS-Net, `learnLSNet.py` trains the basis and `evalLSNet.py` evaluates ID/OOD errors in each `lsnet/` directory. `Poisson/lsnet/evalLSNet_discretization.py` runs the resolution study. The supplied LS-Net launch scripts target Slurm; update their cluster paths and environment settings, along with the checkpoint/output paths in the Python scripts, before use.

## Citation

```bibtex
@misc{zheng2025rebano,
  title         = {ReBaNO: Reduced Basis Neural Operator Mitigating Generalization Gaps and Achieving Discretization Invariance},
  author        = {Haolan Zheng and Yanlai Chen and Jiequn Han and Yue Yu},
  year          = {2025},
  eprint        = {2509.09611},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2509.09611}
}
```
