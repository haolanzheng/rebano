# ReBaNO: Reduced Basis Neural Operator Mitigating Generalization Gaps and Achieving Discretization Invariance

### Haolan Zheng<sup>1</sup>, Yanlai Chen<sup>1</sup>, Jiequn Han<sup>2</sup>, Yue Yu<sup>3</sup>

<sup>1</sup> Department of Mathematics, University of Massachusetts Dartmouth, North Dartmouth, MA<br>
<sup>2</sup> Flatiron Institute, New York, NY<br>
<sup>3</sup> Department of Mathematics, Lehigh University, Bethlehem, PA

**Paper:** [arXiv:2509.09611](https://arxiv.org/abs/2509.09611)

ReBaNO is a label-free and self-supervised operator learning algorithm that combines a reduced basis approach with physics-informed neural networks to mitigate generalization gaps and achieve discretization invariance. It adaptively constructs a reduced space from representative full-order PINN solutions offline and determines the coefficients for each new input by minimizing a physics-informed loss online.

<p align="center">
<img src="figs/rebano_arch.png" alt="ReBaNO architecture: nonlinear physics-based coefficient map and linear synthesis map" width="90%"/><br>
<em>ReBaNO architecture</em>
</p>

## Abstract

We propose a novel label-free operator learning algorithm, the Reduced Basis Neural Operator (ReBaNO), to solve a group of PDEs with multiple distinct inputs. Inspired by the Reduced Basis Method and the recently introduced Generative Pre-Trained Physics-Informed Neural Networks, ReBaNO relies on a mathematically rigorous greedy algorithm to build its network structure offline adaptively from the ground up. Knowledge distillation via task-specific activation function allows ReBaNO to have a compact architecture requiring low computational cost online while embedding physics. In comparison to state-of-the-art operator learning algorithms such as PCA-Net, DeepONet, FNO, and CNO, numerical results demonstrate that ReBaNO significantly outperforms them in terms of eliminating/shrinking the generalization gap for both in- and out-of-distribution tests and achieving strict discretization invariance.

## Key Features

- **Reduced basis approach.** ReBaNO adaptively constructs a low-dimensional surrogate space from full-order PINN solutions. Its adaptive architecture and knowledge distillation enable automatic learning of the latent low-dimensional structure of the to-be-learned map.
- **Offline-online decomposition.** ReBaNO requires no labels based on input-output paired solution data for training. It trains full PINNs offline and optimizes coefficients online, enabling physics-informed inference through a minimal network structure.
- **Generalization and discretization invariance.** Numerical results demonstrate reduced generalization gaps in ID and OOD tests and nearly constant errors across the tested input resolutions. Continuous neural basis functions and residual-based coefficient determination allow evaluation on new grids without retraining the basis functions.

## Algorithm Overview

ReBaNO adopts a nonlinear physics-based coefficient map followed by a linear synthesis map. For an input function $f$, the approximation takes the form

$$
\Psi_N(f)(\mathbf{x},t)=\sum_{i=1}^{N} c_i(f)\,u_i^{\mathrm{PINN}}(\mathbf{x},t),
$$

where the full-order PINN solutions serve as customized activation functions and the coefficients are the trainable weights of a single-layer network.

### Offline: Knowledge Distillation via Customized Activations

1. Randomly select an input from the training set and train a full-order PINN to obtain the first basis function.
2. For each input in the training set, optimize the coefficients of the current reduced operator and record the terminal physics-informed loss as an error indicator.
3. Select the input with the largest error indicator, train a full-order PINN for this input, and add its solution as a new basis function. Repeat until the stopping criterion is met. In the reported experiments, the process stops at a prescribed basis size.

This procedure constructs the reduced space adaptively, with the outer network distilling knowledge from the full-order PINNs. No external input-output paired solution data are required for supervision.

### Online: Physics-Driven Coefficient Optimization

For each new input, keep the PINN basis functions fixed and determine only the coefficients by minimizing the physics-informed loss, including the PDE residual and boundary/initial-condition residuals. The resulting coefficients are combined with the basis functions through the linear synthesis map above.

Relevant basis derivatives can be computed and stored in advance for loss evaluation. For linear PDEs, coefficient determination reduces to a small least-squares problem; the reported ReBaNO experiments use gradient-based residual minimization for implementation consistency across applications.

## Experiments

We compare ReBaNO with PCA-Net, DeepONet, FNO, and CNO on three benchmark problems: 1D Poisson, 2D Darcy flow, and 2D Navier–Stokes. We also contrast ReBaNO with PINO in the Poisson example, and with LS-Net in the Poisson and Darcy examples. Both in-distribution (ID) and out-of-distribution (OOD) tests are performed. LS-Net uses the same training inputs and basis sizes as ReBaNO, with comparable total network parameter counts.

ReBaNO adds basis functions for inputs with the largest residual indicators, while LS-Net jointly trains a fixed number of basis functions by minimizing the average residual loss over the training inputs.

<p align="center">
<img src="figs/rebano_benchmarks.png" alt="Accuracy and generalization benchmarks for Poisson, Darcy flow, and Navier–Stokes, including LS-Net on the two linear problems" width="100%"/><br>
<em>Mean and maximum relative L<sup>2</sup> errors, test-to-training error ratios, and label requirements.</em>
</p>

### Discretization Invariance

We compare the mean relative L<sup>2</sup> test errors of FNO, CNO, LS-Net, and ReBaNO at input resolutions from 32 to 1024. All models are trained at 128, and the test inputs follow the training distribution. Both ReBaNO and LS-Net maintain nearly constant errors across the tested resolutions, with ReBaNO consistently more accurate. Their discretization invariance relies on the same mechanism: continuous neural basis functions and residual-based coefficient determination on the new grid, without retraining the basis functions.

<p align="center">
<img src="figs/discretization_invar_test.png" alt="Poisson discretization test comparing FNO, CNO, LS-Net, and ReBaNO" width="65%"/><br>
<em>Mean relative L<sup>2</sup> errors across input resolutions; red circles indicate the training resolution.</em>
</p>

### Out-of-Distribution Generalization

The OOD datasets are generated from a similar measure from which the training data are sampled but with smaller correlation lengths. We use relative L<sup>2</sup> errors to measure prediction accuracy and the ratio of mean test error to mean training error to measure generalizability.

For Poisson, ReBaNO has the smallest mean ID error and the smallest maximum errors on both test sets. LS-Net has a smaller OOD-to-training error ratio than ReBaNO, but larger mean and maximum errors on both ID and OOD data. For Darcy flow, ReBaNO has larger errors than CNO and FNO, but smaller errors than LS-Net on both test sets. ReBaNO and LS-Net have similar OOD-to-training error ratios of 1.085 and 1.091, respectively, compared with 1.876–3.899 for the data-driven models.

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
