# Orbital stability in star–companion systems

Estimate the 10% and 90% survival boundaries for massless test particles and predict whether a particle survives for one million companion orbits. The initial particle orbits are circular, coplanar and prograde.

## Quick start

Download the repository and keep the `data/` and `models/` directories beside `stability.py`. From the repository root, run the following commands with Python 3.12 (tested with 3.12.16).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python example.py
```

On Windows PowerShell, use `.venv\Scripts\Activate.ps1` to activate the environment.

The example reports both boundaries and two survival estimates at their midpoint for each region. The first estimate uses an initial phase of 30 degrees. The second averages over 100 phases.

## Python example

```python
from stability import predict_boundary, predict_survival, predict_survival_fraction

q = 0.001
ec = 0.2
region = "inner"

a10, a90 = predict_boundary(q, ec, region)
a = (a10 + a90) / 2

p = predict_survival(q, ec, a, phi=30.0, region=region)
f = predict_survival_fraction(q, ec, a, region, n_phase=100)
```

For these inputs, the inner boundaries are approximately 0.6396 and 0.5170. At their midpoint, the model gives `p ≈ 0.4628` and `f ≈ 0.5618`.

## Inputs and limits

| Argument | Meaning |
| --- | --- |
| `q` | Companion mass divided by stellar mass, from 10⁻⁵ to √10 (about 3.1623). |
| `ec` | Companion eccentricity, from 0 to 0.6 for inner orbits and 0 to 0.8 for outer orbits. |
| `region` | `"inner"` for orbits about the central star, or `"outer"` for orbits about the star–companion barycenter. |
| `a` | Initial particle semimajor axis divided by the companion semimajor axis, a/a<sub>c</sub>. |
| `phi` | Initial mean longitude in degrees relative to the companion's initial direction. The companion starts at pericenter. Angles wrap every 360 degrees. |
| `n_phase` | Positive integer giving the number of equally spaced phases. The default is 100. |

The limits on `q` and `ec` include both endpoints. For predictions, `a` must lie between `a10` and `a90`, including the endpoints. Invalid or out-of-range inputs raise `ValueError`.

## What the functions return

**`predict_boundary(q, ec, region)`** returns `(a10, a90)` in units of a<sub>c</sub>. The order follows survival fraction, so `a10 > a90` for inner orbits and `a10 < a90` for outer orbits. The function uses bilinear interpolation in (log₁₀ q, ec) for each boundary.

The CSV files in `data/` contain the grid results in columns `q, ec, a10, a90`. Each grid has 23 mass ratios spaced by 0.25 dex. Eccentricity steps are 0.2, giving 92 inner and 115 outer grid points. At each sampled semimajor axis, the survival fraction is the fraction of 100 initial phases that survive. When it crosses a threshold more than once, the 90% boundary is selected from the stable side and the 10% boundary from the unstable side.

**`predict_survival(q, ec, a, phi, region)`** returns the estimated probability of survival for one initial phase. Each region has its own ensemble of five multilayer perceptrons (MLPs). The function averages their outputs for the survival class. The model files contain the fitted standardization parameters and all five networks.

**`predict_survival_fraction(q, ec, a, region, n_phase=100)`** averages these probabilities over phases 360° × j / n_phase, with j starting at 0 and ending at n_phase − 1. For example, a mean of 0.56 estimates that 56% of uniformly sampled initial phases would survive.

## Survival and prediction accuracy

A particle survives if it remains in the N-body simulation for 10⁶ companion periods. The simulation removes it if any of the following occurs:

- It approaches the central star within 0.01 a<sub>c</sub>.
- It enters the companion's instantaneous Hill sphere, with radius r [q / (3(1 + q))]<sup>1/3</sup>, where r is the instantaneous star–companion separation.
- Its distance from the barycenter exceeds 100 a<sub>c</sub> and its barycentric specific orbital energy is positive.

The model outputs are estimates without a separate probability calibration step. The interpolated boundaries and predicted probabilities can miss narrow stable islands or unstable gaps near resonances.

The independent test used mass ratios and eccentricities held out from training. The Brier score is the mean squared difference between predicted survival probability and the binary simulation outcome (1 for survival, 0 for removal). The table covers the interval between the interpolated boundaries and weights each condition equally. Lower scores are better.

| Region | Test conditions | Particles in the interval | Brier score |
| --- | ---: | ---: | ---: |
| Inner | 33 | 249,100 | 0.1103 |
| Outer | 44 | 448,400 | 0.1169 |

## Model files and citation

Use only trusted copies of the files in `models/`. Loading a joblib file can execute Python code. The versions in `requirements.txt` match the environment used to save the models.

If you use the grid or the models in your research, please cite Masahiro Ogihara and Ayaka Okuya, *Predicting the Orbital Stability of Particles in Star–Companion Systems Using N-Body Simulations and Machine Learning*. Please also include the repository URL and the release tag or commit you used.
