# Orbital stability in star–companion systems

Estimate the 10% and 90% survival boundaries for massless test particles and predict whether a particle survives for one million companion orbits. The initial particle orbits are circular, coplanar and prograde.

## Quick start

Download the repository and keep the `data/` and `models/` directories beside `stability.py`. From the repository root, run the following commands with Python.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python example.py
```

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
| `q` | Companion mass divided by stellar mass, from 10⁻⁵ to 10<sup>0.5</sup>. |
| `ec` | Companion eccentricity, from 0 to 0.6 for inner orbits and 0 to 0.8 for outer orbits. |
| `region` | `"inner"` for orbits about the central star, or `"outer"` for orbits about the star–companion barycenter. |
| `a` | Initial particle semimajor axis divided by the companion semimajor axis, a/a<sub>c</sub>. |
| `phi` | Initial mean longitude in degrees relative to the companion's initial direction. The companion starts at pericenter. |
| `n_phase` | Positive integer giving the number of equally spaced phases. The default is 100. |

For survival predictions, `a` must lie between `a10` and `a90`. Invalid or out-of-range inputs raise `ValueError`.

## What the functions return

- `predict_boundary(q, ec, region)` returns `(a10, a90)` in units of a<sub>c</sub> by bilinear interpolation in (log₁₀ q, ec).
- `predict_survival(q, ec, a, phi, region)` returns the estimated survival probability at the specified initial phase.
- `predict_survival_fraction(q, ec, a, region, n_phase=100)` averages the predicted survival probabilities over equally spaced initial phases.

Loading a joblib file can execute Python code.

## Citation

If you use the grid or the models in your research, please cite Masahiro Ogihara and Ayaka Okuya, *Predicting the Orbital Stability of Particles in Star–Companion Systems Using N-Body Simulations and Machine Learning*.
