"""Predict survival halfway between the two boundaries in each region."""

from stability import predict_boundary, predict_survival, predict_survival_fraction


def main():
    q = 0.001
    ec = 0.2
    phi = 30.0  # degrees from the companion's initial direction

    for region in ("inner", "outer"):
        a10, a90 = predict_boundary(q, ec, region)
        a = (a10 + a90) / 2

        probability = predict_survival(q, ec, a, phi, region)
        fraction = predict_survival_fraction(q, ec, a, region)

        print(f"{region.capitalize()} (q = {q}, ec = {ec})")
        print(f"  10% boundary: a/ac = {a10:.4f}")
        print(f"  90% boundary: a/ac = {a90:.4f}")
        print(f"  Midpoint:     a/ac = {a:.4f}")
        print(f"  Survival probability at {phi:g} degrees: {probability:.4f}")
        print(f"  Mean survival probability over 100 phases: {fraction:.4f}")


if __name__ == "__main__":
    main()
