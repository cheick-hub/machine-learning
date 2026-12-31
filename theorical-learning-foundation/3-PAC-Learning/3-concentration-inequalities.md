# 3. Concentration Inequalities

## Key Takeaways

**Fundamental question: How can we mathematically bound the probability that an empirical estimate deviates from its true population value?**

- The **Law of Large Numbers** guarantees convergence but does not directly quantify finite-sample probabilities of deviation.
- **Markov's inequality** bounds probabilities using the expectation of a nonnegative variable.
- **Chebyshev's inequality** uses variance to control deviations from the expectation.
- **Chernoff's method** uses exponential transformations to derive tail bounds.
- **Hoeffding's inequality** provides exponential concentration guarantees for independent, bounded random variables.
- These inequalities allow us to derive **sample complexity guarantees**, particularly for estimating the true risk of a hypothesis.

---

## 1. Motivation

Consider independent and identically distributed (i.i.d.) random variables $X_1,\ldots,X_n$ with finite expectation $\mu=\mathbb E[X_i]$. Their empirical mean is:

```math
\bar X_n=\frac1n\sum_{i=1}^{n}X_i
```

The strong Law of Large Numbers guarantees:

```math
\bar X_n\xrightarrow[n\to\infty]{a.s.}\mu
```

However, we also want to know how likely a significant deviation is for a finite sample:

```math
\boxed{\mathbb P(|\bar X_n-\mu|\geq\epsilon)=?}
```

Concentration inequalities provide upper bounds on this probability, without necessarily knowing the underlying distribution.

## 2. Markov's Inequality

### 2.1 Definition

For a nonnegative random variable $X$ with finite expectation and any $a>0$:

```math
\boxed{\mathbb P(X\geq a)\leq\frac{\mathbb E[X]}{a}}
```

Markov's inequality bounds the probability of a large value using only the expectation.

### 2.2 Demonstration

Since $X\geq0$:

```math
X\geq a\mathbf 1_{\{X\geq a\}}
```

Taking expectations on both sides:

```math
\mathbb E[X]\geq a\,\mathbb P(X\geq a)
```

Dividing by $a$ gives Markov's inequality.

### 2.3 Example

If $\mathbb E[X]=10$:

```math
\mathbb P(X\geq50)\leq\frac{10}{50}=0.2
```

The probability of observing a value of at least 50 is at most 20%. The bound may be loose because it does not account for the dispersion of the distribution.

## 3. Chebyshev's Inequality

### 3.1 Definition

For a random variable $X$ with finite mean $\mu$ and variance $\sigma^2$, and any $\epsilon>0$:

```math
\boxed{
\mathbb P(|X-\mu|\geq\epsilon)
\leq\frac{\sigma^2}{\epsilon^2}
}
```

Chebyshev's inequality directly bounds deviations from the expectation using variance.

### 3.2 Demonstration from Markov's Inequality

Introduce the nonnegative random variable:

```math
Z=(X-\mu)^2
```

The event $|X-\mu|\geq\epsilon$ is equivalent to $Z\geq\epsilon^2$. Applying Markov's inequality to $Z$:

```math
\begin{aligned}
\mathbb P(|X-\mu|\geq\epsilon)
&=\mathbb P(Z\geq\epsilon^2)\\
&\leq\frac{\mathbb E[Z]}{\epsilon^2}\\
&=\frac{\sigma^2}{\epsilon^2}
\end{aligned}
```

Chebyshev's inequality is therefore a direct consequence of Markov's inequality.

### 3.3 Application to the Empirical Mean

For i.i.d. observations with variance $\sigma^2$, independence implies:

```math
\begin{aligned}
\operatorname{Var}(\bar X_n)
&= \operatorname{Var}\left(\frac{1}{n}\sum_{i=1}^{n}X_i\right) \\
&= \frac{1}{n^2}\sum_{i=1}^{n}\operatorname{Var}(X_i) \\
&= \frac{\sigma^2}{n}
\end{aligned}
```

Since $\mathbb E[\bar X_n]=\mu$, applying Chebyshev's inequality gives:

```math
\boxed{
\mathbb P(|\bar X_n-\mu|\geq\epsilon)
\leq\frac{\sigma^2}{n\epsilon^2}
}
```

To guarantee a failure probability of at most $\delta\in(0,1)$, it is sufficient to impose:

```math
\begin{aligned}
\frac{\sigma^2}{n\epsilon^2} &\leq \delta \\
n &\geq \frac{\sigma^2}{\delta\epsilon^2}
\end{aligned}
```

This is a first **sample complexity bound**: it quantifies the number of observations sufficient to achieve the desired accuracy and confidence.

## 4. Chernoff Bounds

### 4.1 Fundamental Idea

Whereas Chebyshev applies Markov's inequality to a squared transformation, Chernoff's method applies it to an exponential transformation:

```math
Z=e^{tX},\qquad t>0
```

Since the exponential is strictly increasing:

```math
X\geq a\iff e^{tX}\geq e^{ta}
```

### 4.2 Derivation

Applying Markov's inequality:

```math
\begin{aligned}
\mathbb P(X\geq a)
&=\mathbb P(e^{tX}\geq e^{ta})\\
&\leq\frac{\mathbb E[e^{tX}]}{e^{ta}}\\
&=e^{-ta}\mathbb E[e^{tX}]
\end{aligned}
```

The **Moment Generating Function (MGF)** is defined as:

```math
M_X(t)=\mathbb E[e^{tX}]
```

The inequality holds for every $t>0$ for which the MGF is finite. We can therefore optimize the bound:

```math
\boxed{
\mathbb P(X\geq a)
\leq\inf_{t>0}\left[e^{-ta}M_X(t)\right]
}
```

The infimum selects the tightest upper bound within this family of bounds. The lower tail can be treated similarly by applying the method to $-X$.

### 4.3 Why Independence Matters

For a sum $S_n=\sum_{i=1}^{n}X_i$ of independent random variables, the MGF factorizes:

```math
\begin{aligned}
M_{S_n}(t)
&=\mathbb E\left[e^{t\sum_i X_i}\right]\\
&=\mathbb E\left[\prod_i e^{tX_i}\right]\\
&=\prod_i M_{X_i}(t)
\end{aligned}
```

This makes Chernoff's method particularly useful for studying sums and empirical averages.

Chernoff's method is a general technique for deriving exponential probability bounds when the relevant exponential moments are controlled.

## 5. Hoeffding's Inequality

### 5.1 Definition

Consider independent random variables bounded within known intervals:

```math
a_i\leq X_i\leq b_i
```

For $\epsilon>0$, assuming at least one interval has positive width, Hoeffding's inequality states:

```math
\boxed{
\mathbb P
\left(
|\bar X_n-\mathbb E[\bar X_n]|\geq\epsilon
\right)
\leq
2\exp\left(
-\frac{2n^2\epsilon^2}{\sum_{i=1}^{n}(b_i-a_i)^2}
\right)
}
```

Hoeffding's inequality can be derived using Chernoff's method together with an exponential moment bound known as **Hoeffding's lemma**.

### 5.2 Simplified Case

If all independent observations belong to $[0,1]$ and have the same expectation $\mu$:

```math
\boxed{
\mathbb P(|\bar X_n-\mu|\geq\epsilon)
\leq2e^{-2n\epsilon^2}
}
```

This is the form commonly used in PAC learning. For a fixed $\epsilon$, Chebyshev's bound decreases polynomially with $n$, whereas Hoeffding's decreases exponentially.

### 5.3 Application to Machine Learning

For a fixed binary classifier $h$ and i.i.d. training observations, define:

```math
Z_i=\mathbf 1_{\{h(X_i)\neq Y_i\}}
```

Each $Z_i$ is a Bernoulli random variable belonging to $[0,1]$. Its expectation is the true risk, and its empirical mean is the empirical risk:

```math
\mathbb E[Z_i]=R(h),
\qquad
\frac1n\sum_{i=1}^{n}Z_i=\hat R_S(h)
```

Applying Hoeffding's inequality directly gives:

```math
\boxed{
\mathbb P_{S\sim\mathcal D^n}
\left(
|\hat R_S(h)-R(h)|\geq\epsilon
\right)
\leq2e^{-2n\epsilon^2}
}
```

This provides a finite-sample bound on the absolute generalization gap of a fixed hypothesis. It also applies to any fixed hypothesis with a loss bounded in $[0,1]$.

### 5.4 Visual Comparison of Bounds

For independent observations in $[0,1]$, the variance is at most $1/4$. Fixing $\epsilon=0.1$, the deviation-probability bounds become:

```math
\begin{aligned}
\text{Chebyshev:}\quad &\min\left(1,\frac{25}{n}\right) \\
\text{Hoeffding:}\quad &\min\left(1,2e^{-0.02n}\right)
\end{aligned}
```

![Chebyshev and Hoeffding deviation probability bounds as the sample size increases](images/concentration-bounds-comparison.svg)

*Both curves are upper bounds, not actual deviation probabilities. Hoeffding decreases exponentially in $n$, whereas Chebyshev decreases as $1/n$. Neither bound is uniformly tighter for every sample size.*

## 6. Deriving Sample Complexity Using Hoeffding

We want the probability of a deviation of at least $\epsilon$ to be at most $\delta$. It is sufficient to require:

```math
2e^{-2n\epsilon^2}\leq\delta
```

Taking the natural logarithm:

```math
-2n\epsilon^2\leq\ln\left(\frac{\delta}{2}\right)
```

Rearranging:

```math
\boxed{
n\geq\frac{\ln(2/\delta)}{2\epsilon^2}
}
```

The sufficient integer sample size is obtained by rounding the right-hand side up.

For a desired accuracy $\epsilon=0.05$ and confidence $1-\delta=0.95$:

```math
n\geq\frac{\ln(40)}{2(0.05)^2}
\approx737.78
```

Therefore, 738 observations suffice according to Hoeffding's bound. Under the same bounded-loss assumptions, using Chebyshev with the worst-case variance $\sigma^2=0.25$ gives a sufficient sample size of 2,000.

The dependence on confidence is particularly important:

- **Chebyshev:** proportional to $1/\delta$.
- **Hoeffding:** proportional to $\ln(2/\delta)$.

Higher confidence therefore increases Hoeffding's sufficient sample size logarithmically rather than inversely with the failure probability.

## 7. Summary

| Inequality | Main requirement | Mathematical approach | Nature of bound |
|---|---|---|---|
| Markov | Nonnegative variable, finite expectation | Expectation | Inverse threshold |
| Chebyshev | Finite variance | Squared deviation + Markov | Polynomial |
| Chernoff | Finite MGF for relevant values of $t$ | Exponential transformation + Markov | Exponential method |
| Hoeffding | Independent, bounded variables | Chernoff + Hoeffding's lemma | Exponential in sample size |

```mermaid
flowchart TD
    M["Markov inequality"] -->|Squared transformation| C["Chebyshev inequality"]
    M -->|Exponential transformation| E["Chernoff method"]
    E -->|Hoeffding's lemma| H["Hoeffding inequality"]
    H --> S["Sample complexity bounds"]
```

**Important distinction:** The application of Hoeffding's inequality above controls the generalization gap for a fixed hypothesis. A hypothesis selected using the training data is not fixed independently of that data. To extend the guarantee to ERM, we need to control the entire hypothesis class, for example through a union bound for finite classes.

---

**Next topic:** Realizable PAC Learning.

**Fundamental question:** How many observations are sufficient to learn an approximately correct hypothesis with high probability, assuming a perfect hypothesis exists within our hypothesis class?
