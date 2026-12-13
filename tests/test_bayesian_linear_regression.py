import numpy as np
import pytest

from src.bayesian_linear_regression import (
    BayesianLinearRegression,
    OrdinaryLeastSquares,
    polynomial_features,
)
from src.data import NOISE_STD, make_data, true_function


def test_polynomial_features_shape_and_values():
    phi = polynomial_features(np.array([2.0]), degree=3)
    assert phi.shape == (1, 4)
    assert phi[0] == pytest.approx([1, 2, 4, 8])


def test_posterior_concentrates_with_more_data():
    x_small, y_small = make_data(5, seed=1)
    x_large, y_large = make_data(500, seed=1)
    small = BayesianLinearRegression(degree=5, beta=1 / NOISE_STD**2).fit(x_small, y_small)
    large = BayesianLinearRegression(degree=5, beta=1 / NOISE_STD**2).fit(x_large, y_large)
    assert np.trace(large.posterior_cov) < np.trace(small.posterior_cov)


def test_predictive_uncertainty_grows_away_from_data():
    x, y = make_data(50, seed=2)
    model = BayesianLinearRegression(degree=5, beta=1 / NOISE_STD**2).fit(x, y)
    _, std_inside = model.predict_distribution(np.array([0.5]))
    _, std_outside = model.predict_distribution(np.array([2.0]))
    assert std_outside[0] > std_inside[0]


def test_credible_interval_coverage_is_approximately_nominal():
    x_train, y_train = make_data(100, seed=3)
    x_test, y_test = make_data(2000, seed=4)
    model = BayesianLinearRegression(degree=5, beta=1 / NOISE_STD**2).fit(x_train, y_train)
    _, lower, upper = model.predict_interval(x_test, level=0.95)
    coverage = np.mean((y_test >= lower) & (y_test <= upper))
    assert 0.90 < coverage < 0.99


def test_bayesian_mean_close_to_ols_with_plenty_of_data():
    x, y = make_data(1000, seed=5)
    grid = np.linspace(0, 1, 50)
    bayes_mean, _ = BayesianLinearRegression(degree=5, beta=1 / NOISE_STD**2).fit(x, y).predict_distribution(grid)
    ols_pred = OrdinaryLeastSquares(degree=5).fit(x, y).predict(grid)
    assert np.mean(np.abs(bayes_mean - ols_pred)) < 0.05
    assert np.sqrt(np.mean((bayes_mean - true_function(grid)) ** 2)) < 0.1


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        BayesianLinearRegression().predict_distribution(np.array([0.5]))


from src.bayesian_linear_regression import RidgeRegression


def test_ridge_with_lambda_alpha_over_beta_equals_bayesian_mean():
    """Ridge (lambda = alpha/beta) and the Bayesian posterior mean coincide.

    What Bayesian regression adds is the predictive uncertainty, not a
    different point prediction.
    """
    x, y = make_data(30, seed=11)
    alpha, beta = 0.01, 25.0
    bayes = BayesianLinearRegression(degree=5, alpha=alpha, beta=beta).fit(x, y)
    ridge = RidgeRegression(degree=5, lambda_=alpha / beta).fit(x, y)
    grid = np.linspace(0, 1, 50)
    bayes_mean, bayes_std = bayes.predict_distribution(grid)
    assert ridge.predict(grid) == pytest.approx(bayes_mean, abs=1e-10)
    assert np.all(bayes_std > 0)  # the part ridge cannot give you


def test_evidence_estimation_recovers_noise_level():
    """With enough data, estimated sigma should be close to the true 0.2,
    without ever being told it."""
    x, y = make_data(500, seed=12)
    model = BayesianLinearRegression(
        degree=5, estimate_hyperparameters=True
    ).fit(x, y)
    estimated_sigma = 1 / np.sqrt(model.beta)
    assert estimated_sigma == pytest.approx(NOISE_STD, rel=0.25)
    assert model.alpha > 0


def test_evidence_estimation_improves_or_matches_coverage_at_large_n():
    x_train, y_train = make_data(200, seed=13)
    x_test, y_test = make_data(2000, seed=14)
    model = BayesianLinearRegression(
        degree=5, estimate_hyperparameters=True
    ).fit(x_train, y_train)
    _, lower, upper = model.predict_interval(x_test, level=0.95)
    coverage = np.mean((y_test >= lower) & (y_test <= upper))
    assert 0.90 < coverage < 0.99
