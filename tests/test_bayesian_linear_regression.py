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
