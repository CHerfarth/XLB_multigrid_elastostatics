# Multigrid Lattice Boltzmann for Linear Elastostatics

This repository is a fork of [XLB](https://github.com/Autodesk/XLB), a GPU-accelerated lattice Boltzmann library for Python. It adds two solvers for 2D linear elastostatics:

- **Standard LB**: standard lattice Boltzmann scheme for linear elastic solids by Boolakee, Geier and De Lorenzis.
- **Multigrid LB**: the same scheme used as a smoother inside a multigrid cycle, giving gridsize-independent convergence 

Both solvers support periodic boundary conditions, and Dirichlet boundary conditions on arbitrary domains. Von Neumann BC would be feasible, but have not been implemented (yet).

The code was written for the Bachelor thesis *A multigrid lattice Boltzmann scheme for linear elastostatics* in 2025.

## Repository layout

| Path | Contents |
|---|---|
| `xlb/experimental/multigrid_elastostatics/` | The new solver code. Files starting with `solid_` belong to the standard LB scheme, files starting with `multigrid_` to the multigrid scheme. |
| `examples/multigrid_elastostatics/` | Two small example scripts, one per solver|
| `numerical_experiments/` | Scripts that reproduce the studies in the thesis. |
| `outdated/`, `numerical_experiments/outdated_experiments/` | Old scripts kept for reference.|
| Everything else | The original XLB library (fluid dynamics) that the new code builds on. |

There is no separate documentation yet, but most classes and functions have docstrings.

## Setup

The repository is not an installable package. To make it importable, add it to your `PYTHONPATH`:

```bash
git clone https://github.com/CHerfarth/XLB_multigrid_elastostatics.git
cd XLB_multigrid_elastostatics
export PYTHONPATH=$PWD:$PYTHONPATH
```


## Numerical Experiments

Each folder in `numerical_experiments/` holds one study and has its own README that explains how to run it and what to adjust. In most folders you start the shell script from inside the folder. Results are written to that folder, and `clean.sh` removes them.

| Folder | Experiment | 
|---|---|---|
| `convergence_epsilon_standard/` | Convergence of standard LB as the grid is refined |
| `LUPs_test/` | Performance in lattice updates per second |
| `error_modes/` | Smoothing and two-grid behaviour (local mode analysis) |
| `convergence_epsilon_multigrid/` | Convergence of multigrid LB as the grid is refined |
| `rigorous/` | Stability of multigrid LB across parameters |
| `speed_of_convergence/` | Predicted vs. measured multigrid convergence rates |
| `timing/` | Iterations, work units and runtime until convergence, standard vs. multigrid |
| `multigrid/` | Side-by-side comparison of both solvers for one parameter set |

## Known limitations

- Von Neumann  boundary conditions don't work yet.
- The multigrid solver only works on n × n grids where n is a power of 2.
- Only 2D problems and only the Warp backend are supported.

## License

Apache License 2.0, inherited from XLB. See `LICENSE`.
