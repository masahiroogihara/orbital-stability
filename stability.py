"""Orbital survival predictions for initially circular, coplanar, prograde particles.

q is the companion-to-star mass ratio, ec is the companion eccentricity,
and all semimajor axes are in units of the companion's semimajor axis.
The phase is in degrees, measured from the companion's initial pericenter.
"""

import csv
import math
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

_ROOT = Path(__file__).resolve().parent


def predict_boundary(q, ec, region):
    """Return the 10% and 90% survival boundaries as (a10, a90).

    The order follows survival fraction, so a10 > a90 for inner orbits.
    """
    if region not in ("inner", "outer"):
        raise ValueError("region must be 'inner' or 'outer'")

    q = _number(q, "q")
    ec = _number(ec, "ec")
    mass_ratios, eccentricities, grid = _grid(region)
    q0, q1 = _bracket(mass_ratios, q, "q")
    ec0, ec1 = _bracket(eccentricities, ec, "ec")

    # The grid is uniform in log10(q) and ec. Apply the same bilinear
    # interpolation to the two survival boundaries independently.
    u = (math.log10(q) - math.log10(q0)) / (math.log10(q1) - math.log10(q0))
    v = (ec - ec0) / (ec1 - ec0)

    lower_q_lower_ec = grid[q0, ec0]
    lower_q_upper_ec = grid[q0, ec1]
    upper_q_lower_ec = grid[q1, ec0]
    upper_q_upper_ec = grid[q1, ec1]

    def interpolate(index):
        return math.fsum([
            (1 - u) * (1 - v) * lower_q_lower_ec[index],
            (1 - u) * v * lower_q_upper_ec[index],
            u * (1 - v) * upper_q_lower_ec[index],
            u * v * upper_q_upper_ec[index],
        ])

    return interpolate(0), interpolate(1)


def predict_survival(q, ec, a, phi, region):
    """Return the survival probability at phase phi in degrees.

    The initial semimajor axis a must lie between the two boundaries, inclusive.
    """
    phase_deg = _number(phi, "phi") % 360.0
    probabilities = _predict(q, ec, a, np.deg2rad(phase_deg), region)
    return float(probabilities[0])


def predict_survival_fraction(q, ec, a, region, n_phase=100):
    """Return the mean survival probability over uniformly spaced initial phases."""
    if isinstance(n_phase, (bool, np.bool_)) or not isinstance(n_phase, (int, np.integer)) or n_phase < 1:
        raise ValueError("n_phase must be a positive integer")

    # Use the same phase grid as the simulations, omitting the duplicate at 2 pi.
    phases = 2 * math.pi * np.arange(n_phase) / n_phase
    probabilities = _predict(q, ec, a, phases, region)
    return float(probabilities.mean())


def _number(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


@lru_cache(maxsize=2)
def _grid(region):
    with (_ROOT / "data" / f"boundary_{region}.csv").open(encoding="utf-8", newline="") as source:
        values = {
            (float(row["q"]), float(row["ec"])): (float(row["a10"]), float(row["a90"]))
            for row in csv.DictReader(source)
        }
    qs = sorted({q for q, _ in values})
    ecs = sorted({ec for _, ec in values})
    return qs, ecs, values


def _bracket(axis, value, name):
    if not axis[0] <= value <= axis[-1]:
        raise ValueError(f"{name} must be between {axis[0]} and {axis[-1]} inclusive")
    i = min(bisect_right(axis, value) - 1, len(axis) - 2)
    return axis[i], axis[i + 1]


@lru_cache(maxsize=2)
def _model(region):
    # Only load the trusted model files distributed with this module.
    return joblib.load(_ROOT / "models" / f"mlp_{region}.joblib")


def _features(q, ec, a_over_ac, radians, region, boundaries):
    # Use the longer period divided by the shorter one. Inner orbits are
    # star-centered, while outer orbits use the total mass at the barycenter.
    if region == "inner":
        period_ratio = a_over_ac**(-1.5) / math.sqrt(1 + q)
    else:
        period_ratio = a_over_ac**1.5

    # The nearest j:1 resonance has j >= 2. Keep the sign of the offset.
    nearest_j = np.maximum(2, np.floor(period_ratio + 0.5))
    resonance_offset = period_ratio - nearest_j

    # This coordinate runs from 0 at the 10% boundary to 1 at the 90%
    # boundary in both regions, even though their radial order reverses.
    a10, a90 = boundaries
    boundary_distance = (a_over_ac - a10) / (a90 - a10)

    columns = {
        "log10_q": math.log10(q),
        "e_c": ec,
        "alpha": a_over_ac,
        "boundary_distance": boundary_distance,
        "mmr_n": nearest_j,
        "mmr_period_offset": resonance_offset,
        "sin_phi0": np.sin(radians),
        "cos_phi0": np.cos(radians),
    }
    for k in (2, 3, 4):
        columns[f"sin_{k}phi0"] = np.sin(k * radians)
        columns[f"cos_{k}phi0"] = np.cos(k * radians)

    # Repeat the orbital features for each phase and use the training order.
    feature_names = _model(region)["features"]
    ordered = [columns[name] for name in feature_names]
    rows = np.column_stack(np.broadcast_arrays(*ordered))
    return np.ascontiguousarray(rows, dtype=np.float32)


def _probabilities(q, ec, a, radians, region, boundaries):
    bundle = _model(region)
    features = _features(q, ec, a, radians, region, boundaries)
    scaled = bundle["scaler"].transform(features)

    # Class 1 is survival. Average the probabilities of the five trained MLPs.
    probabilities = [model.predict_proba(scaled)[:, 1] for model in bundle["models"]]
    return np.mean(probabilities, axis=0, dtype=np.float64)


def _predict(q, ec, a, radians, region):
    boundaries = predict_boundary(q, ec, region)
    a = _number(a, "a")
    lower, upper = sorted(boundaries)
    if not lower <= a <= upper:
        raise ValueError(f"a must be between the interpolated boundaries {lower} and {upper}")
    return _probabilities(float(q), float(ec), a, radians, region, boundaries)
