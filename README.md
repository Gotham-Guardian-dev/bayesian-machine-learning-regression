# Bayesian Machine Learning: Regression and Uncertainty Prediction

Classical regression gives one predicted value. Bayesian regression gives a
**probability distribution over predictions** — so we know not just what the
model expects, but how confident it is, and how that confidence should grow
as more data arrives.

This project implements, from first principles with NumPy and SciPy:

- **Ordinary least squares** — the classical point-estimate baseline.
- **Bayesian linear regression** with a Gaussian prior and Gaussian noise,
  where the posterior over weights and the predictive distribution are both
  available in closed form.

## The mathematics

With basis functions φ(x), prior w ~ N(0, α⁻¹I) and noise precision β:

```
S_N⁻¹ = αI + β ΦᵀΦ                  (posterior precision)
m_N   = β S_N Φᵀ y                  (posterior mean)
p(y* | x*, data) = N(m_Nᵀφ(x*),  β⁻¹ + φ(x*)ᵀ S_N φ(x*))
```

The predictive variance splits into **aleatoric** uncertainty (β⁻¹, noise in
the data itself) and **epistemic** uncertainty (φ(x*)ᵀ S_N φ(x*), what we
don't yet know about w — it shrinks with more data and grows away from the
training inputs). The derivation is documented in
[`src/bayesian_linear_regression.py`](src/bayesian_linear_regression.py).

## Experiment

Data: y = sin(2πx) + ε, ε ~ N(0, 0.2²), fitted with degree-5 polynomial
features. Training size varies over n = 5, 10, 20, 50, 200 (averaged over 20
draws each) and we measure on 2,000 held-out points:

- RMSE of OLS vs the Bayesian predictive mean
- **95% credible-interval coverage** — should be ≈ 0.95 if uncertainty is honest
- Mean interval width — how much uncertainty remains
- Log predictive density — one number rewarding accuracy *and* calibrated uncertainty

## Run it

```bash
pip install -r requirements.txt
python run_experiment.py   # writes results/ table + predictive plots
python -m pytest tests/
```

## Results

Full numbers in [`results/results.csv`](results/results.csv); interpretation
in [`results/RESULTS.md`](results/RESULTS.md). The plots generated in `results/` show
the predictive distribution tightening around the true function as n grows,
and 30 functions sampled from the posterior at small n — a picture of what
"uncertainty about the model" actually means.

## References

- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*, §3.3.
- Murphy, K. P. (2022). *Probabilistic Machine Learning: An Introduction*, ch. 11.

## Companion project

[Uncertainty Estimation in Deep Learning](https://github.com/Gotham-Guardian-dev/uncertainty-estimation-deep-learning) — Monte Carlo Dropout, deep ensembles and calibration under distribution shift in PyTorch.
