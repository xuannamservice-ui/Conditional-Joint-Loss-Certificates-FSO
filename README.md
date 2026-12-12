# Conditional Joint-Loss Certificates and Certified Allocation for Crosstalk-Limited FSO Links

Companion code, preregistered protocols and result summaries for the manuscript of the same title by
Pham Vu Minh Tu and Nguyen Xuan Nam (Creative Technologies and Simulation Lab, Posts and Telecommunications Institute of Technology, Vietnam).

The paper studies orbital-angular-momentum (OAM) mode-multiplexed free-space optical links with intensity modulation and direct detection. It gives
(i) a cross-mode diversity law: the joint-loss diversity order of any code across up to eight modes is at most ½·min{α, N_r − M + 1} for zero-forcing and MMSE receivers, under a regularity condition verified by interval arithmetic (equality under a small-ball assumption), so spare sorter ports, not codes, raise the order;
(ii) a per-slot conditional PAC loss certificate from delayed observations, with calibrated geometry tables; and
(iii) a certified allocator: a theorem bounds the loss probability after selection when the candidates share one joint geometry statistic (selection-closed allocator, E3-5), and the unrestricted 66-candidate allocator is verified at the state level against an oracle.

## Repository layout

| Path | Content |
|---|---|
| `code/` | Channel models (Zernike mode model, wave-optics law, split-step wave optics with frozen flow), certificate engine (PAC tables, directed-rounding C engine), experiments E1/E2, analysis and figure scripts |
| `code/aux/tproof/` | Interval-arithmetic (Krawczyk) verification of condition (T) for the computed coupling map |
| `code/aux/hardware/` | Beat-penalty and carrier-spacing sensitivity computations (125 GHz design) |
| `code/aux/e212/` | Slope analysis of the subset-simulation runs (mean-curve estimator) |
| `preregistration/` | Preregistered protocols for the E1 to E4 programmes, including every amendment and the full deviation log (E1/E2 written in Vietnamese, E3/E4 in English) |
| `results/server/` | JSON summaries of all E1/E2 runs; `results/server/e3/` holds the E3 runs (budget-matched baselines, joint operating point, NACK in closed loop, decision boundary, selection-closed allocator). `results/server/e4/` holds the E4 runs (two-dimensional geometry statistic, diversity law with a common pointing error). Raw `.npz` traces are not included because of their size |
| `results/local/` | Early E1 certificate and split-step summaries |
| `figdata/` | Cached data used to draw the figures of the paper |

## Requirements

Python ≥ 3.10 with NumPy, SciPy, mpmath and PyTorch (CUDA strongly recommended; the experiments were run on one NVIDIA L40S). `code/cert_core.c` is compiled with OpenMP for the real-time timing study. The (T) verification needs `python-flint` (Arb ball arithmetic).

## Reproducing

* Each experiment script prints its full configuration and seed and writes a JSON summary next to its `.npz` trace; the command line of every confirmatory run is recorded in the preregistration and its deviation log.
* Figures: `code/fig_*.py` read `figdata/` by default (override with `FIGDATA=...`) and write PNG files to `figures/` (override with `FIGOUT=...`).
* Server-side paths in the scripts default to `~/jsac_paper1`; set `JSAC_RESULTS` or edit the paths for another layout.

## Related repository

The link model, the temporal model (Model B) and the simulator follow
[Semantic-Aware](https://github.com/xuannamservice-ui/Semantic-Aware) (reproducible pipeline and simulation data for semantic-aware generative error concealment over turbulent FSO backhaul).

## License

The code in this repository is released under the MIT License (see `LICENSE`).
