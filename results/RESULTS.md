# Results — Bayesian Machine Learning

Averaged over 20 training draws per size; 2,000 held-out test points.
Degree-5 polynomial features, prior precision α = 0.01, known noise
precision β = 25 (σ = 0.2). Full table: [`results.csv`](results.csv).

| n train | OLS RMSE | Bayesian RMSE | 95% interval coverage | Mean interval width | Log predictive density |
|---:|---:|---:|---:|---:|---:|
| 5 | 104.44 | 1.21 | 0.877 | 2.31 | −0.79 |
| 10 | 2.11 | 0.42 | 0.905 | 1.18 | −0.28 |
| 20 | 0.30 | 0.27 | 0.916 | 0.89 | −0.06 |
| 50 | 0.22 | 0.22 | 0.935 | 0.82 | 0.09 |
| 200 | 0.20 | 0.21 | 0.942 | 0.79 | 0.15 |

## What this shows

1. **With little data, the prior saves you.** At n = 5 the degree-5 OLS model
   has more parameters (6) than data points and its test RMSE explodes
   (104.4). The Bayesian model, regularised by its prior, stays sane (1.21)
   and — crucially — *knows* it is unsure: its intervals are ~3× wider than
   at n = 200.
2. **Uncertainty shrinks as data arrives.** Mean 95% interval width falls
   from 2.31 (n = 5) to 0.79 (n = 200), approaching the floor set by the
   irreducible noise (a 95% interval for σ = 0.2 alone is ≈ 0.78 wide).
   Epistemic uncertainty is being squeezed out; aleatoric uncertainty remains.
3. **Coverage approaches the nominal 95%.** Coverage rises from 0.877 to
   0.942. It stays slightly below 0.95 because a degree-5 polynomial is not
   exactly sin(2πx) — model misspecification that no amount of data fixes.
4. **Point predictions converge.** By n = 50–200, OLS and the Bayesian mean
   have nearly identical RMSE (≈ the noise level 0.2). The Bayesian advantage
   at that point is not accuracy — it is the calibrated distribution around
   the prediction, which OLS cannot provide at any n.

Predictive mean + 95% credible interval (note the interval widening in
extrapolation outside [0, 1]):

![Predictive distribution, n=5](predictive_n5.svg)

![Predictive distribution, n=20](predictive_n20.svg)

![Predictive distribution, n=200](predictive_n200.svg)

30 plausible functions drawn from the posterior at n = 10:

![Posterior samples](posterior_samples.svg)
