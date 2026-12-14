# R²: Interpretation and Statistical Foundations

## 1. What does R² measure?

The coefficient of determination measures the relative reduction in squared prediction error compared with predicting the mean of the target.

$$
R^2 = 1-\frac{\sum_{i=1}^n(y_i-\hat y_i)^2}{\sum_{i=1}^n(y_i-\bar y)^2}
=1-\frac{\mathrm{MSE}_{model}}{\mathrm{MSE}_{baseline}}
$$

The denominator measures total variability: the sum of squared deviations from the target mean. Assume a nonconstant target throughout.

| R² | Interpretation |
|---:|---|
| 1 | Perfect predictions |
| 0.8 | 80% reduction in squared error |
| 0 | Same squared error as the mean baseline |
| -0.5 | 50% more squared error than the baseline |

R² is dimensionless. It is not a percentage of accurate predictions, nor a percentage reduction in MAE or RMSE.

On a test set, standard R² uses the test target mean as its reference. This is a retrospective benchmark, not necessarily a deployable baseline; for operational comparisons, also evaluate a baseline fitted only on training data.

## 2. Why maximizing R² is mathematically justified

For a fixed evaluation dataset, the denominator is constant with respect to the model parameters.

$$
\arg\max_\theta R^2(\theta)=\arg\min_\theta \mathrm{MSE}(\theta)
$$

Under independent Gaussian errors with common variance, conditional on the inputs,

$$
Y_i=f_\theta(X_i)+\epsilon_i,\qquad \epsilon_i\sim\mathcal N(0,\sigma^2)
$$

the log-likelihood is

$$
\ell(\theta,\sigma^2)=-\frac n2\log(2\pi\sigma^2)-\frac{1}{2\sigma^2}\sum_i(y_i-f_\theta(x_i))^2.
$$

For fixed positive variance, maximizing likelihood over the mean-model parameters is equivalent to minimizing squared error. The same mean-parameter optimum holds when a common variance is estimated jointly, provided a finite maximum exists. Gaussian assumptions are not required for the equivalence between MSE and R² itself.

## 3. Bayes-optimal predictor and theoretical maximum R²

Assume a joint distribution of features X and target Y with finite second moments and positive target variance. Define population R² as

$$
R^2(f)=1-\frac{\mathbb E[(Y-f(X))^2]}{\operatorname{Var}(Y)}.
$$

The optimal predictor under squared loss is the conditional expectation:

$$
m(X)=\mathbb E[Y\mid X].
$$

### Proof

Write the prediction error as

$$
Y-f(X)=(Y-m(X))+(m(X)-f(X)).
$$

The cross term vanishes by the tower property:

$$
\mathbb E[(Y-m(X))(m(X)-f(X))]
=\mathbb E[(m(X)-f(X))\mathbb E[Y-m(X)\mid X]]=0.
$$

Consequently,

$$
\mathbb E[(Y-f(X))^2]
=\underbrace{\mathbb E[\operatorname{Var}(Y\mid X)]}_{\text{irreducible error}}
+\underbrace{\mathbb E[(m(X)-f(X))^2]}_{\text{excess prediction error}}.
$$

The second term is nonnegative and vanishes when the predictor equals the conditional mean almost surely. Therefore the maximum achievable population R² is

$$
R^2_{\max}=1-\frac{\mathbb E[\operatorname{Var}(Y\mid X)]}{\operatorname{Var}(Y)}.
$$

By the law of total variance,

$$
\operatorname{Var}(Y)=\operatorname{Var}(\mathbb E[Y\mid X])+\mathbb E[\operatorname{Var}(Y\mid X)].
$$

Hence,

$$
\boxed{R^2_{\max}=\frac{\operatorname{Var}(\mathbb E[Y\mid X])}{\operatorname{Var}(Y)}}
$$

This is the fraction of target variance theoretically predictable under squared loss using the available features.

An especially useful identity is

$$
R^2_{\max}-R^2(f)=\frac{\mathbb E[(m(X)-f(X))^2]}{\operatorname{Var}(Y)}.
$$

The gap to the optimal population R² is exactly the normalized excess prediction risk.

## 4. Signal-to-noise ratio: why low R² can indicate an excellent model

Suppose

$$
Y=g(X)+\epsilon,\qquad \mathbb E[\epsilon\mid X]=0.
$$

Then the conditional mean is g(X), and

$$
R^2_{\max}=\frac{\sigma^2_{\mathrm{signal}}}{\sigma^2_{\mathrm{signal}}+\sigma^2_{\mathrm{noise}}}.
$$

For positive noise variance, defining SNR as signal variance divided by noise variance gives

$$
R^2_{\max}=\frac{\mathrm{SNR}}{1+\mathrm{SNR}}.
$$

| Property | Problem A | Problem B |
|---|---:|---:|
| Signal variance | 95 | 30 |
| Noise variance | 5 | 70 |
| Optimal population R² | 0.95 | 0.30 |
| Model population R² | 0.80 | 0.29 |
| Fraction of predictable variance captured | 84.2% | 96.7% |
| Gap to optimal R² | 0.15 | 0.01 |

Model B is closer to its theoretical optimum despite having a lower R².

There is no universal threshold for a good R². The ceiling depends on the available information and the data-generating process. Adding informative features can reduce what was previously irreducible error.

The theoretical ceiling concerns population performance; finite-sample R² may exceed it due to sampling variability or overfitting. In practice, the ceiling is generally unknown.

## 5. Statistical significance: the classical regression F-test

For ordinary least squares with an intercept, n observations and p linearly independent predictors (excluding the intercept), with n > p + 1:

$$
F=\frac{R^2/p}{(1-R^2)/(n-p-1)}.
$$

This follows by comparing the intercept-only model against the full regression:

$$
F=\frac{(SS_{\mathrm{tot}}-SS_{\mathrm{res}})/p}{SS_{\mathrm{res}}/(n-p-1)}.
$$

Under the null hypothesis that all slope coefficients are zero, and conditional on a full-rank design with independent homoscedastic Gaussian errors,

$$
F\sim F_{p,n-p-1}.
$$

For five predictors and training R² = 0.10:

| Sample size | F-statistic | Significant at 5%? |
|---:|---:|---|
| 20 | 0.31 | No |
| 1,000 | 22.09 | Yes |
| 100,000 | 2,222.09 | Yes |

Statistical significance is not practical usefulness. This classical test is not a general significance test for arbitrary ML models or test-set R².

## 6. Overfitting and generalization

Training R² cannot decrease when adding predictors to a nested, unregularized OLS model on the same observations. The larger model can always reproduce the smaller model.

Adjusted R² penalizes the number of predictors:

$$
R^2_{\mathrm{adj}}=1-(1-R^2)\frac{n-1}{n-p-1}.
$$

It is useful in classical regression but is not a substitute for held-out evaluation.

A flexible model may achieve training R² = 1 by memorizing noise. Conversely, a model with a modest test R² can be close to the Bayes-optimal predictor.

## 7. Python example

```python
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score

y_true = np.array([3, 5, 7, 9])
y_pred = np.array([2, 5, 8, 9])
y_baseline = np.full(y_true.shape, y_true.mean(), dtype=float)

mse_model = mean_squared_error(y_true, y_pred)
mse_baseline = mean_squared_error(y_true, y_baseline)

r2 = r2_score(y_true, y_pred)
assert np.isclose(r2, 1 - mse_model / mse_baseline)
print(r2)  # 0.9
```

## 8. Practical evaluation checklist

- Evaluate R² on unseen data using a split appropriate to the problem (time, groups, or IID observations).
- Report MAE and RMSE to quantify errors in target units.
- Compare against meaningful domain-specific baselines.
- Check the train-validation gap, leakage, and residual patterns.
- Quantify uncertainty in held-out metrics when possible.
- Estimate the noise floor when repeated measurements or domain knowledge permit it.
- Remember that predictive performance does not establish causality.

## Conclusion

R² is a mathematically justified measure of relative squared-error performance. A high held-out R² indicates substantial improvement over the mean benchmark, but does not by itself establish that a model is optimal, correctly specified, causal, or useful in production.

The more meaningful question is: **How close is the model to the best achievable predictive performance given the available information?**

## Further reading

- [Scikit-learn: R² score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.r2_score.html)
- [An Introduction to Statistical Learning](https://www.statlearning.com/) — regression and statistical learning.
- [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/) — statistical decision theory and squared-error loss.
