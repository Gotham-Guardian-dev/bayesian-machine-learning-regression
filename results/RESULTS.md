# Results — Bayesian Machine Learning

Averaged over 20 training draws per size; 2,000 held-out test points.
Degree-5 polynomial features. The headline Bayesian model **estimates**
its hyperparameters (prior precision α, noise precision β) from the
training data by evidence maximization. The true noise level σ = 0.2 is
used only to generate data and to check the estimates. The ridge column
uses a fixed λ = 0.0004 derived from the true noise level (α = 0.01,
β = 1/σ² = 25, λ = α/β); fixed-hyperparameter coverage columns are
comparisons only.
Full table: [`results.csv`](results.csv).

| n train | OLS RMSE mean / median | Ridge (fixed λ from true σ) RMSE mean / median | Bayesian (estimated α, β) RMSE mean / median | Estimated σ (true 0.2) | 95% coverage, estimated | 95% coverage, fixed α=0.01 | 95% coverage, fixed α=0.0001 | Mean interval width | Log predictive density |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 104.44 / 12.40 | 1.21 / 0.56 | 1.03 / 0.72 | 0.34 | 0.700 | 0.877 | 0.964 | 1.85 | −3.14 |
| 10 | 2.11 / 0.60 | 0.42 / 0.36 | 0.61 / 0.54 | 0.30 | 0.846 | 0.905 | 0.955 | 1.45 | −0.96 |
| 20 | 0.30 / 0.26 | 0.27 / 0.25 | 0.29 / 0.26 | 0.22 | 0.912 | 0.916 | 0.950 | 0.98 | −0.20 |
| 50 | 0.22 / 0.21 | 0.22 / 0.22 | 0.22 / 0.22 | 0.20 | 0.926 | 0.935 | 0.951 | 0.81 | 0.07 |
| 200 | 0.20 / 0.20 | 0.21 / 0.21 | 0.20 / 0.21 | 0.21 | 0.954 | 0.942 | 0.952 | 0.82 | 0.17 |

## What this shows

1. **Report medians, not just means.** The headline OLS number at n = 5
   (mean RMSE 104.44) is inflated by rare catastrophic fits — the worst
   single draw had RMSE 1334. The median OLS RMSE is 12.40, still ~17× the
   Bayesian median (0.72), so the conclusion survives, but the mean alone
   misleads.
2. **Ridge = Bayesian mean at matching λ; Bayes adds the distribution.**
   Ridge with λ = α/β gives *exactly* the Bayesian posterior mean as its
   predictions (unit-tested). The ridge column above uses a fixed
   λ = 0.0004 from the true noise level, while the Bayesian column
   estimates α and β from each training draw, so their numbers differ.
   The small-n rescue is regularisation, available to both. What only
   the Bayesian model provides is the predictive distribution: credible
   intervals, coverage, log predictive density.
3. **Estimating the noise level works — eventually.** Estimated σ starts
   at 0.34 (n = 5, median 0.28) and converges to ≈ 0.20–0.21 by n = 50–200,
   close to the true 0.2. At n = 5 the evidence surface is flat, α
   estimates are unstable across draws, and coverage suffers (0.700):
   hyperparameter estimation from 5 points is genuinely hard.
4. **Under-coverage is mostly a prior effect.** At n = 200, weakening
   the prior from α = 0.01 to α = 0.0001 moves coverage from 0.942 to
   0.952, and the evidence-estimated α (≈ 0.0017) gives 0.954. A stronger
   prior shrinks the intervals slightly too much; polynomial
   misspecification is a minor contributor by comparison.
5. **Point predictions converge.** By n = 50–200 all methods have RMSE
   ≈ 0.20–0.22, near the noise floor. The Bayesian advantage there is not
   accuracy — it is calibrated uncertainty around the prediction.

Predictive mean + 95% credible interval (hyperparameters estimated;
note the interval widening in extrapolation outside [0, 1]):

![Predictive distribution, n=5](predictive_n5.svg)

![Predictive distribution, n=20](predictive_n20.svg)

![Predictive distribution, n=200](predictive_n200.svg)

30 plausible functions drawn from the posterior at n = 10:

![Posterior samples](posterior_samples.svg)
