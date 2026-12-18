# Distributionally Fair Allocation of Power Curtailment

Replication package for the manuscript by Estibalitz Ruiz Irusta and Juan Miguel Morales.

## Organization

- `inputs/Main/`: baseline case (75% smart inverters, legacy power factor 0.90).
- `inputs/Appendix/Sensitivity/`: technical sensitivity configurations and archived realizations.
- `src/`: optimization models, shared functions, evaluation and appendix scripts.
- `outputs/`: generated results, organized into `Main/` and `Appendix/`.
- `Paths.jl`: input and output directories, relative to the package by default.

Each input set contains five CSV files: nodal baseline injections, smart and legacy PV profiles, and smart and legacy export tariffs. The simulations use fixed inputs rather than regenerating randomized data.

The Appendix C inputs are organized by smart-inverter share, legacy power factor and realization, for example:

```text
inputs/Appendix/Sensitivity/Smart0.20_PF0.90/seed1234/Inputs/
```

Each `Inputs/` directory contains the five CSVs for that realization. The five smart shares (0.20–1.00), five power factors (0.80–1.00) and 20 realization identifiers (1234–1253) define the experiment. CSVs directly inside a configuration directory represent a single illustrative input set; the Monte Carlo experiment reads the per-realization directories.

## Software

The original experiments used Julia 1.11.5 and Gurobi 12.0.2. A valid Gurobi license is required. From the package directory, install the Julia dependencies once:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

## Running the experiments

**Section 4 — Main results**

```sh
julia --project=. Run_main.jl
```

Runs the utilitarian, equality, individual, mean-based and Wasserstein-based models, followed by evaluation and numerical tables. Results are saved in `outputs/Main/`.

**Appendix B — Direct global nonconvex optimization benchmark**

```sh
julia --project=. Run_exact.jl
```

Run after the main analysis. Compares 12 instances with the alternating algorithm, with a 3,600-second limit per instance. Results are saved in `outputs/Appendix/Exact/`, including `batch_results.csv`, `selected_intervals.csv` and `summary_by_epsilon.csv`. Completed cases are skipped on subsequent runs.

**Appendix C — Technical sensitivity analysis**

```sh
julia --project=. Run_sensitivity.jl
```

Runs the utilitarian and equality models for each archived realization and produces the appendix figures. Results are saved in `outputs/Appendix/Sensitivity/`.

Appendix A contains analytical proofs and requires no computation. Solver runtimes and time-limited solutions may vary with hardware and solver versions.
