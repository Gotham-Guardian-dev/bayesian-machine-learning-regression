"""Compare OLS, ridge and Bayesian linear regression as training data grows.

The headline Bayesian model estimates alpha and beta from the training
data by evidence maximization. Fixed-hyperparameter variants
(alpha=0.01 and alpha=0.0001, beta=25) are comparison columns for the
coverage/prior-sensitivity analysis. Mean AND median RMSE are reported:
the mean is inflated by rare catastrophic OLS fits at small n. The ridge
column uses a fixed lambda = 0.0004 derived from the true noise level
(alpha=0.01, beta=25); ridge equals the Bayesian posterior mean exactly
only when lambda matches that model's alpha/beta. Bayes adds the
predictive distribution.

For each training-set size we report, on a large held-out test set:
  * RMSE of both models (point-prediction quality)
  * Bayesian 95% credible-interval coverage (should be close to 0.95)
  * mean interval width (how much uncertainty remains)
  * mean log predictive density (accuracy + calibrated uncertainty)

Plots show the predictive distribution tightening as data arrives, and
posterior weight samples ("plausible functions") at small n.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.bayesian_linear_regression import (
    BayesianLinearRegression,
    OrdinaryLeastSquares,
    RidgeRegression,
    polynomial_features,
)
from src.data import NOISE_STD, make_data, true_function

RESULTS = Path(__file__).parent / "results"
DEGREE = 5
SIZES = [5, 10, 20, 50, 200]


def rmse(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - y) ** 2)))


def plot_predictive(n: int, seed: int = 7) -> None:
    x_train, y_train = make_data(n, seed=seed)
    model = BayesianLinearRegression(degree=DEGREE, estimate_hyperparameters=True).fit(x_train, y_train)
    grid = np.linspace(-0.2, 1.2, 300)
    mean, lower, upper = model.predict_interval(grid, level=0.95)
    plt.figure(figsize=(7, 4.5))
    plt.fill_between(grid, lower, upper, alpha=0.25, label="95% credible interval")
    plt.plot(grid, true_function(grid), "--", color="grey", label="true function sin(2πx)")
    plt.plot(grid, mean, label="predictive mean")
    plt.scatter(x_train, y_train, s=25, color="black", zorder=5, label="training data")
    plt.xlabel("x"); plt.ylabel("y")
    plt.title(f"Bayesian predictive distribution, n = {n}")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(RESULTS / f"predictive_n{n}.png", dpi=150)
    plt.savefig(RESULTS / f"predictive_n{n}.svg")
    plt.close()


def plot_posterior_samples(n: int = 10, seed: int = 7) -> None:
    rng = np.random.default_rng(0)
    x_train, y_train = make_data(n, seed=seed)
    model = BayesianLinearRegression(degree=DEGREE, estimate_hyperparameters=True).fit(x_train, y_train)
    grid = np.linspace(0, 1, 200)
    phi = polynomial_features(grid, DEGREE)
    plt.figure(figsize=(7, 4.5))
    for w in model.sample_weights(30, rng):
        plt.plot(grid, phi @ w, color="steelblue", alpha=0.25)
    plt.plot(grid, true_function(grid), "--", color="grey", label="true function")
    plt.scatter(x_train, y_train, s=25, color="black", zorder=5, label="training data")
    plt.xlabel("x"); plt.ylabel("y")
    plt.title(f"30 functions sampled from the posterior, n = {n}")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(RESULTS / "posterior_samples.png", dpi=150)
    plt.savefig(RESULTS / "posterior_samples.svg")
    plt.close()


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    x_test, y_test = make_data(2000, seed=123)
    rows = []
    for n in SIZES:
        # Average over several training draws so small-n results are stable.
        stats = []
        for seed in range(20):
            x_train, y_train = make_data(n, seed=1000 + seed)
            bayes = BayesianLinearRegression(degree=DEGREE, estimate_hyperparameters=True).fit(x_train, y_train)
            fixed = BayesianLinearRegression(degree=DEGREE, alpha=0.01, beta=1 / NOISE_STD**2).fit(x_train, y_train)
            weak = BayesianLinearRegression(degree=DEGREE, alpha=0.0001, beta=1 / NOISE_STD**2).fit(x_train, y_train)
            ols = OrdinaryLeastSquares(degree=DEGREE).fit(x_train, y_train)
            # Fixed lambda from the TRUE noise level: lambda = alpha/beta with
            # alpha=0.01, beta=1/sigma^2. Labelled as such in the results;
            # it differs from the estimated-hyperparameter Bayesian column.
            ridge = RidgeRegression(degree=DEGREE, lambda_=0.01 * NOISE_STD**2).fit(x_train, y_train)
            mean, lower, upper = bayes.predict_interval(x_test, level=0.95)
            _, lo_f, up_f = fixed.predict_interval(x_test, level=0.95)
            _, lo_w, up_w = weak.predict_interval(x_test, level=0.95)
            stats.append({
                "ols_rmse": rmse(ols.predict(x_test), y_test),
                "ridge_fixed_lambda_rmse": rmse(ridge.predict(x_test), y_test),
                "bayes_rmse": rmse(mean, y_test),
                "estimated_sigma": 1 / np.sqrt(bayes.beta),
                "estimated_alpha": bayes.alpha,
                "coverage_95": float(np.mean((y_test >= lower) & (y_test <= upper))),
                "coverage_95_fixed_alpha_0.01": float(np.mean((y_test >= lo_f) & (y_test <= up_f))),
                "coverage_95_fixed_alpha_0.0001": float(np.mean((y_test >= lo_w) & (y_test <= up_w))),
                "mean_interval_width": float(np.mean(upper - lower)),
                "log_predictive_density": bayes.log_predictive_density(x_test, y_test),
            })
        row = {"n_train": n, "true_sigma": NOISE_STD,
               "ols_rmse_worst": round(float(np.max([s["ols_rmse"] for s in stats])), 4)}
        for k in stats[0]:
            vals = [s[k] for s in stats]
            row[f"{k}_mean"] = round(float(np.mean(vals)), 4)
            row[f"{k}_median"] = round(float(np.median(vals)), 4)
        rows.append(row)
        print(row)

    for n in [5, 20, 200]:
        plot_predictive(n)
    plot_posterior_samples()

    (RESULTS / "results.json").write_text(json.dumps(rows, indent=2))
    with open(RESULTS / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved results and plots to {RESULTS}")


if __name__ == "__main__":
    main()
