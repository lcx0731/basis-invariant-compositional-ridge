"""Reproducible synthetic experiment; no private or external data is used."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import clr, fit_alr, fit_ilr, helmert_basis, multiplicative_replace
from .reference import kkt_reference


def experiment():
    seed, alpha, d = 20261214, .4, 5
    rng = np.random.default_rng(seed)
    concentrations = [.4, .7, 1.2, .5, 2.0]
    train = rng.dirichlet(concentrations, size=64)
    test = rng.dirichlet(concentrations, size=512)
    truth = np.array([1.2, -.6, .8, -1.4, 0.0])
    y = .7 + clr(train) @ truth + rng.normal(0, .6, len(train))
    test_mean = .7 + clr(test) @ truth
    base = fit_ilr(train, y, alpha=alpha)
    predictions = base.predict(test)
    reference_beta, reference_intercept = kkt_reference(train, y, alpha=alpha)
    kkt_error = float(np.max(np.abs(reference_beta - base.beta)))
    np.testing.assert_allclose(reference_beta, base.beta, atol=1e-11, rtol=0)
    np.testing.assert_allclose(reference_intercept, base.intercept, atol=1e-11, rtol=0)
    rmse = lambda prediction: float(np.sqrt(np.mean((prediction - test_mean) ** 2)))
    alr = []
    for r in range(d):
        naive = fit_alr(train, y, reference=r, alpha=alpha, induced_metric=False)
        corrected = fit_alr(train, y, reference=r, alpha=alpha)
        error = float(np.max(np.abs(corrected.predict(test) - predictions)))
        np.testing.assert_allclose(corrected.predict(test), predictions, atol=1e-10, rtol=0)
        alr.append({"reference": r, "naive_beta": list(naive.beta),
                    "naive_latent_rmse": rmse(naive.predict(test)),
                    "induced_metric_latent_rmse": rmse(corrected.predict(test)),
                    "induced_metric_max_prediction_difference": error})
    standardized = fit_ilr(train, y, alpha=alpha, standardize_coordinates=True)
    rotations = []
    for i in range(32):
        q, _ = np.linalg.qr(rng.normal(size=(d - 1, d - 1)))
        basis = helmert_basis(d) @ q
        rotated = fit_ilr(train, y, alpha=alpha, basis=basis)
        rotated_scaled = fit_ilr(train, y, alpha=alpha, basis=basis, standardize_coordinates=True)
        error = float(np.max(np.abs(rotated.predict(test) - predictions)))
        np.testing.assert_allclose(rotated.predict(test), predictions, atol=1e-10, rtol=0)
        rotations.append({"rotation": i,
                          "invariant_max_prediction_difference": error,
                          "standardized_max_prediction_difference": float(np.max(np.abs(
                              rotated_scaled.predict(test) - standardized.predict(test))))})
    zero_row = np.array([[0, .2, .3, .1, .4]])
    deltas = np.geomspace(1e-6, .05, 41)
    delta_predictions = [float(base.predict(multiplicative_replace(zero_row, delta))[0]) for delta in deltas]
    scales = np.geomspace(1, 1e6, 25)
    additive = [float(base.predict(zero_row * scale + 1)[0]) for scale in scales]
    multiplicative = [float(base.predict(multiplicative_replace(zero_row * scale, .001))[0]) for scale in scales]
    np.testing.assert_allclose(multiplicative, multiplicative[0], atol=1e-11, rtol=0)
    logs = np.vstack([np.eye(3), -np.eye(3)])
    hand_x, hand_y = np.exp(logs), logs @ [1, -1, 0]
    hand = {"invariant_beta": list(fit_ilr(hand_x, hand_y, alpha=1/3).beta),
            "naive_reference_0_beta": list(fit_alr(hand_x, hand_y, reference=0, alpha=1/3, induced_metric=False).beta)}
    np.testing.assert_allclose(hand["invariant_beta"], [.5, -.5, 0], atol=1e-14)
    np.testing.assert_allclose(hand["naive_reference_0_beta"], [.75, -.625, -.125], atol=1e-14)
    return {
        "data": "Seeded synthetic Dirichlet compositions with a logcontrast response; no real observations",
        "seed": seed, "train_n": 64, "test_n": 512, "concentrations": concentrations,
        "training_noise_sd": .6, "true_intercept": .7, "alpha_fixed_in_advance": alpha,
        "true_beta": truth.tolist(), "fitted_beta": list(base.beta), "fitted_intercept": base.intercept,
        "centered_coordinate_rank": base.rank,
        "test_target": "latent noiseless regression mean, not a noisy held-out observation",
        "invariant_latent_rmse": rmse(predictions), "kkt_max_beta_difference": kkt_error,
        "alr_references": alr, "rotations": rotations, "analytic_counterexample": hand,
        "zero_sensitivity": {"row": zero_row[0].tolist(), "deltas": deltas.tolist(),
                             "predictions": delta_predictions,
                             "caveat": "No true target is defined at zero; these are assumption-dependent predictions"},
        "unit_sensitivity": {"row_scales": scales.tolist(), "additive_pseudocount_1": additive,
                             "multiplicative_delta_0_001": multiplicative},
    }


def plot_report(report, output):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4), layout="constrained")
    fig.suptitle("Compositional ridge: which changes should leave predictions unchanged?", fontsize=15)
    ax = axes[0, 0]
    parts = np.arange(5)
    ax.bar(parts - .18, report["true_beta"], .36, label="Synthetic truth", color="#94a3b8")
    ax.bar(parts + .18, report["fitted_beta"], .36, label="Invariant ridge", color="#0f766e")
    ax.axhline(0, color="#64748b", linewidth=.6)
    ax.set(xticks=parts, xlabel="Component index", ylabel="Logcontrast coefficient",
           title="Positive compositions; 64 training rows")
    ax.legend(frameon=False)
    ax = axes[0, 1]
    rows = report["alr_references"]
    ax.plot(parts, [r["naive_latent_rmse"] for r in rows], "o-", label="Naive ALR coefficient penalty", color="#c2410c")
    ax.axhline(report["invariant_latent_rmse"], label="Induced metric / invariant ILR", color="#0f766e", linestyle="--")
    ax.set(xticks=parts, xlabel="ALR denominator component", ylabel="Held-out latent-mean RMSE",
           title="Changing the denominator can change the penalty")
    ax.legend(frameon=False, fontsize=9)
    ax = axes[1, 0]
    rows = report["rotations"]
    ax.semilogy(range(1, 33), [max(r["invariant_max_prediction_difference"], 1e-16) for r in rows],
                "o", markersize=3, label="Isotropic logcontrast penalty", color="#0f766e")
    ax.semilogy(range(1, 33), [max(r["standardized_max_prediction_difference"], 1e-16) for r in rows],
                "s", markersize=3, label="Standardize each ILR coordinate", color="#c2410c")
    ax.set(xlabel="Random orthogonal basis rotation", ylabel="Max change in held-out predictions",
           title="Compare each fit with its own unrotated version")
    ax.legend(frameon=False, fontsize=9)
    ax.text(.02, .43, "Display floor: 1e−16", transform=ax.transAxes, fontsize=8, color="#64748b")
    ax = axes[1, 1]
    zero = report["zero_sensitivity"]
    ax.semilogx(zero["deltas"], zero["predictions"], color="#7c3aed", linewidth=2)
    ax.set(xlabel="Mass assigned to the zero component (delta)", ylabel="Prediction for [0, .2, .3, .1, .4]",
           title="Zero replacement is a modeling assumption")
    ax.text(.04, .88, "No true target is defined at zero", transform=ax.transAxes, fontsize=9)
    fig.savefig(output / "audit.png", dpi=160, metadata={"Software": "compositional ridge demo"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    report = experiment()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    plot_report(report, args.output)
    print(json.dumps({"output": str(args.output), "invariant_latent_rmse": report["invariant_latent_rmse"],
                      "kkt_max_beta_difference": report["kkt_max_beta_difference"],
                      "max_rotation_difference": max(r["invariant_max_prediction_difference"] for r in report["rotations"])}, indent=2))


if __name__ == "__main__":
    main()
