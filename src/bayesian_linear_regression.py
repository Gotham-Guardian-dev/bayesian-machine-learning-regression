"""Bayesian linear regression with a Gaussian prior and Gaussian noise.

Model
-----
    y = phi(x)^T w + eps,   eps ~ N(0, sigma^2)
    w ~ N(m0, S0)                       (prior)

Because prior and likelihood are both Gaussian, the posterior is Gaussian
in closed form (Bishop, *Pattern Recognition and Machine Learning*, §3.3):

    S_N^{-1} = S_0^{-1} + (1/sigma^2) Phi^T Phi
    m_N      = S_N (S_0^{-1} m_0 + (1/sigma^2) Phi^T y)

and the predictive distribution for a new input x* is also Gaussian:

    p(y* | x*, data) = N(m_N^T phi(x*),  sigma^2 + phi(x*)^T S_N phi(x*))

The predictive variance has two interpretable parts:
  * sigma^2                      - aleatoric uncertainty (noise in the data)
  * phi(x*)^T S_N phi(x*)        - epistemic uncertainty (what we don't know
                                   about w; shrinks as data arrives, and
                                   grows away from the training inputs)

Ordinary least squares is included for comparison: it returns a single
weight vector and therefore a single predicted value, with no notion of
confidence.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def polynomial_features(x: np.ndarray, degree: int) -> np.ndarray:
    """Design matrix Phi with columns [1, x, x^2, ..., x^degree]."""
    x = np.asarray(x, dtype=float).ravel()
    return np.vander(x, N=degree + 1, increasing=True)


class BayesianLinearRegression:
    def __init__(
        self,
        degree: int = 3,
        alpha: float = 0.01,   # prior precision: w ~ N(0, alpha^-1 I)
        beta: float = 25.0,   # noise precision: sigma^2 = 1/beta
    ) -> None:
        self.degree = degree
        self.alpha = alpha
        self.beta = beta
        self.posterior_mean: np.ndarray | None = None
        self.posterior_cov: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "BayesianLinearRegression":
        phi = polynomial_features(x, self.degree)
        y = np.asarray(y, dtype=float).ravel()
        d = phi.shape[1]
        precision = self.alpha * np.eye(d) + self.beta * phi.T @ phi
        self.posterior_cov = np.linalg.inv(precision)
        self.posterior_mean = self.beta * self.posterior_cov @ phi.T @ y
        return self

    def predict_distribution(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (predictive mean, predictive std) for each input."""
        if self.posterior_mean is None:
            raise RuntimeError("call fit() before predicting")
        phi = polynomial_features(x, self.degree)
        mean = phi @ self.posterior_mean
        epistemic_var = np.einsum("ij,jk,ik->i", phi, self.posterior_cov, phi)
        total_var = 1.0 / self.beta + epistemic_var
        return mean, np.sqrt(total_var)

    def predict_interval(
        self, x: np.ndarray, level: float = 0.95
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Central credible interval: (mean, lower, upper)."""
        mean, std = self.predict_distribution(x)
        z = stats.norm.ppf(0.5 + level / 2)
        return mean, mean - z * std, mean + z * std

    def log_predictive_density(self, x: np.ndarray, y: np.ndarray) -> float:
        """Mean log p(y | x, data) — rewards accuracy *and* honest uncertainty."""
        mean, std = self.predict_distribution(x)
        return float(stats.norm.logpdf(y, loc=mean, scale=std).mean())

    def sample_weights(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw weight vectors from the posterior, shape (n, degree + 1)."""
        if self.posterior_mean is None:
            raise RuntimeError("call fit() before sampling")
        return rng.multivariate_normal(self.posterior_mean, self.posterior_cov, size=n)


class OrdinaryLeastSquares:
    """Classical linear regression baseline: a point estimate, no uncertainty."""

    def __init__(self, degree: int = 3) -> None:
        self.degree = degree
        self.weights: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "OrdinaryLeastSquares":
        phi = polynomial_features(x, self.degree)
        self.weights, *_ = np.linalg.lstsq(phi, np.asarray(y, float).ravel(), rcond=None)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("call fit() before predicting")
        return polynomial_features(x, self.degree) @ self.weights
