# A sensor-driven shallow recurrent decoder for the Doyle-Fuller-Newman model

Code, trained networks and microcontroller firmware of the paper

> A.G. Harej, M. Giglio, F. Cadini. *A sensor-driven shallow recurrent decoder for the Doyle-Fuller-Newman model.*
> Submitted to Energy and AI.

The method reconstructs the lithium concentration in the electrodes and in the electrolyte of a lithium-ion cell, as described by
the Doyle-Fuller-Newman (DFN) model, from the current, the voltage and the temperature measured at the terminals. A recurrent network reads a
window of these signals and a shallow decoder returns the coefficients of a proper orthogonal decomposition (POD) of the fields,
following [SHRED-ROM](https://doi.org/10.1038/s41467-025-65126-y). The cell is an LG M50T, simulated with PyBaMM.

## Reproduce the paper

Open **[`paper.ipynb`](paper.ipynb)**: it goes through Section 3 of the paper, table by table and figure by figure.

```
pip install -r requirements.txt
jupyter lab paper.ipynb
```

As it is, the notebook loads the trained networks and tests them again (CPU, about twenty minutes). Three switches at its top
run the rest again:

| | |
|---|---|
| `TRAIN = True` | simulates the training set and trains all the networks (GPU) |
| `HPO = True` | repeats the hyper-parameter search (about 11 h on an RTX 4070 SUPER) |
| `KALMAN = True` | repeats the tests of the Kalman filters (minutes for the extended one, hours for the unscented one, on many cores) |

`TRAIN` overwrites the networks of the repository; `git checkout results` brings them back.

## Contents

| | |
|---|---|
| `paper.ipynb` | the results of the paper |
| `scripts/` | the steps that the notebook calls: simulation, search, training, tests, figures and tables |
| `srcs/` | the library: DFN simulations, POD, network, algebraic solve of the potentials, Kalman filters |
| `data/` | the test and calibration trajectories, and the drive cycles they are built from |
| `results/OKane2022/` | the three networks of the paper (`rom_*`), those of the window study (`window_*`) and the Optuna study of the search (`search.db`) |
| `results/measured/` | times measured on the PC and on the microcontroller, and errors of the Kalman filters |
| `hil/` | the network and the POD-EKF on the microcontroller, a Seeed Studio XIAO ESP32-S3 |

The versions in `requirements.txt` (Python 3.12) are those of the paper. The figures use the Latin Modern fonts of a TeX distribution when
there is one.

## License

MIT, see [`LICENSE`](LICENSE). If you use this code, please cite the paper.
