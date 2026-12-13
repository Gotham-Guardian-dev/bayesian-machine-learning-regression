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
        estimate_hyperparameters: bool = False,
    ) -> None:
        self.degree = degree
        self.alpha = alpha
        self.beta = beta
        # When True, alpha and beta are estimated from the training data by
        # evidence maximization in fit() instead of using the values above
        # (which then only serve as starting points). This is the honest
        # setting: in real problems nobody hands you the true noise level.
        self.estimate_hyperparameters = estimate_hyperparameters
        self.posterior_mean: np.ndarray | None = None
        self.posterior_cov: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "BayesianLinearRegression":
        phi = polynomial_features(x, self.degree)
        y = np.asarray(y, dtype=float).ravel()
        if self.estimate_hyperparameters:
            self.alpha, self.beta = estimate_hyperparameters(
                phi, y, alpha_init=self.alpha
            )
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


def log_marginal_likelihood(phi: np.ndarray, y: np.ndarray, alpha: float, beta: float) -> float:
    """Log evidence log p(y | alpha, beta) (Bishop eq. 3.86).

    The evidence is what lets us *estimate* the prior precision alpha and
    noise precision beta from data instead of being handed the true noise
    level: hyperparameters that make the observed y most probable win.
    """
    n, d = phi.shape
    precision = alpha * np.eye(d) + beta * phi.T @ phi
    cov = np.linalg.inv(precision)
    mean = beta * cov @ phi.T @ y
    sign_a, logdet_a = np.linalg.slogdet(precision)
    if sign_a <= 0:
        return -np.inf
    return float(
        0.5 * d * np.log(alpha)
        + 0.5 * n * np.log(beta)
        - 0.5 * beta * np.sum((y - phi @ mean) ** 2)
        - 0.5 * alpha * mean @ mean
        - 0.5 * logdet_a
        - 0.5 * n * np.log(2 * np.pi)
    )


def estimate_hyperparameters(
    phi: np.ndarray,
    y: np.ndarray,
    alpha_init: float = 0.01,
    beta_init: float | None = None,
    max_iter: int = 200,
    tol: float = 1e-8,
) -> tuple[float, float]:
    """Estimate (alpha, beta) by evidence maximization (MacKay's updates).

    Iterates the fixed-point equations (Bishop eqs. 3.91-3.95):
        gamma = sum_i beta*lambda_i / (alpha + beta*lambda_i)
        alpha <- gamma / (m_N^T m_N)
        beta  <- (n - gamma) / ||y - Phi m_N||^2
    where lambda_i are eigenvalues of Phi^T Phi and gamma is the effective
    number of well-determined parameters. Bounds keep the iteration sane at
    very small n, where the evidence surface is flat and estimates are
    genuinely uncertain (we report that rather than hide it).
    """
    y = np.asarray(y, dtype=float).ravel()
    n, d = phi.shape
    alpha = float(alpha_init)
    beta = float(beta_init) if beta_init else 1.0 / max(np.var(y), 1e-6)
    eigenvalues = np.linalg.eigvalsh(phi.T @ phi)
    for _ in range(max_iter):
        precision = alpha * np.eye(d) + beta * phi.T @ phi
        cov = np.linalg.inv(precision)
        mean = beta * cov @ phi.T @ y
        gamma = float(np.sum(beta * eigenvalues / (alpha + beta * eigenvalues)))
        residuals = y - phi @ mean
        alpha_new = gamma / max(mean @ mean, 1e-12)
        beta_new = max(n - gamma, 0.5) / max(residuals @ residuals, 1e-12)
        alpha_new = float(np.clip(alpha_new, 1e-8, 1e6))
        beta_new = float(np.clip(beta_new, 1e-4, 1e6))
        if abs(np.log(alpha_new / alpha)) < tol and abs(np.log(beta_new / beta)) < tol:
            alpha, beta = alpha_new, beta_new
            break
        alpha, beta = alpha_new, beta_new
    return alpha, beta


class RidgeRegression:
    """Ridge regression: minimize ||y - Phi w||^2 + lambda * ||w||^2.

    With lambda = alpha / beta, the ridge solution is *exactly* the Bayesian
    posterior mean. So the Bayesian model's point predictions are not magic:
    what Bayesian regression adds over ridge is the predictive distribution
    (credible intervals, coverage, log predictive density), not a better
    mean. A unit test asserts the equality.
    """

    def __init__(self, degree: int = 3, lambda_: float = 0.0004) -> None:
        self.degree = degree
        self.lambda_ = lambda_
        self.weights: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "RidgeRegression":
        phi = polynomial_features(x, self.degree)
        d = phi.shape[1]
        self.weights = np.linalg.solve(
            phi.T @ phi + self.lambda_ * np.eye(d), phi.T @ np.asarray(y, float).ravel()
        )
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("call fit() before predicting")
        return polynomial_features(x, self.degree) @ self.weights
