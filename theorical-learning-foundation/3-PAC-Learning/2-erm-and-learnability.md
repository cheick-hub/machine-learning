# 2. Empirical Risk Minimization and Learnability

## Key Takeaways

**Fundamental question: Under which conditions does minimizing empirical risk allow us to find a hypothesis with low true risk?**

- **Empirical Risk Minimization (ERM)** selects the hypothesis minimizing the training loss, but does not inherently guarantee good generalization.
- **Uniform convergence** controls the difference between empirical and true risk simultaneously across the hypothesis class.
- If this difference is bounded by $\epsilon$ for every hypothesis, the ERM solution has an excess risk of at most $2\epsilon$.
- Hypothesis class complexity influences the number of observations needed to guarantee generalization.
- **Learnability** formalizes the existence of an algorithm capable of providing statistical guarantees from a finite sample.

---

## 1. Empirical Risk Minimization (ERM)

Ideally, we want to select the hypothesis minimizing the true risk:

```math
h^*\in\arg\min_{h\in\mathcal H}R(h)
```

However, the underlying distribution $\mathcal D$ is unknown. ERM replaces true risk with its empirical approximation:

```math
\boxed{
\hat h_S\in\arg\min_{h\in\mathcal H}\hat R_S(h)
}
```

where:

```math
\hat R_S(h)=\frac1n\sum_{i=1}^{n}\ell(h(x_i),y_i)
```

ERM is a **learning principle**, not an optimization algorithm. Gradient descent and other optimization methods can be used to find an exact or approximate empirical minimizer.

## 2. Why ERM Can Fail

Minimizing empirical risk does not necessarily minimize true risk.

| Hypothesis | Empirical risk | True risk |
|---|---:|---:|
| $h_1$ | 5% | 7% |
| $h_2$ | 0% | 35% |

ERM selects $h_2$ even though $h_1$ generalizes better. The problem is not necessarily the optimization algorithm: the empirical objective may not accurately represent the population objective.

## 3. Generalization Gap

The **generalization gap** measures the difference between true and empirical risk:

```math
\boxed{G_S(h)=R(h)-\hat R_S(h)}
```

In the previous example, $G_S(h_1)=2\%$ and $G_S(h_2)=35\%$ (percentage points).

A large positive gap indicates that the hypothesis performs better on the training data than on the underlying distribution. However, a small gap alone is insufficient: the empirical risk must also be low.

## 4. Pointwise vs. Uniform Convergence

### 4.1 Pointwise Convergence

For a fixed hypothesis $h$, the strong Law of Large Numbers gives, assuming an integrable loss and i.i.d. observations:

```math
\hat R_S(h)\xrightarrow[n\to\infty]{a.s.}R(h)
```

However, ERM selects a hypothesis depending on the training sample. Convergence for each fixed hypothesis separately does not automatically guarantee convergence for the selected hypothesis.

### 4.2 Uniform Convergence

We instead want to control the discrepancy simultaneously for every hypothesis in $\mathcal H$:

```math
\sup_{h\in\mathcal H}|R(h)-\hat R_S(h)|
```

The supremum represents the worst-case discrepancy across the hypothesis class. A finite-sample uniform convergence guarantee takes the form:

```math
\boxed{
\mathbb P_{S\sim\mathcal D^n}
\left(
\sup_{h\in\mathcal H}
|R(h)-\hat R_S(h)|\leq\epsilon
\right)
\geq1-\delta
}
```

With probability at least $1-\delta$, the empirical risk of every hypothesis is within $\epsilon$ of its true risk, including the hypothesis selected by ERM on that same sample.

## 5. Why Uniform Convergence Guarantees the Success of ERM

We want to **bound the true risk $R(\hat h_S)$ of the learned hypothesis** to show that it exceeds the optimal true risk $R(h^*)$ by at most $2\epsilon$.

Let $h^*$ be a true risk minimizer and $\hat h_S$ an empirical risk minimizer, assuming both exist. Under the uniform convergence event:

```math
\forall h\in\mathcal H,\qquad
|R(h)-\hat R_S(h)|\leq\epsilon
```

we want to demonstrate:

```math
\boxed{
R(h^*)\leq R(\hat h_S)\leq R(h^*)+2\epsilon
}
```

The lower bound follows directly from the definition of $h^*$: no hypothesis in $\mathcal H$ has a smaller true risk. It remains to establish the upper bound.

### Step 1 — Apply uniform convergence to the learned hypothesis

```math
R(\hat h_S)\leq\hat R_S(\hat h_S)+\epsilon
```

### Step 2 — Use the definition of ERM

Since $\hat h_S$ minimizes empirical risk:

```math
\hat R_S(\hat h_S)\leq\hat R_S(h^*)
```

### Step 3 — Apply uniform convergence to the optimal hypothesis

```math
\hat R_S(h^*)\leq R(h^*)+\epsilon
```

### Step 4 — Combine the inequalities

```math
\begin{aligned}
R(\hat h_S)
&\leq\hat R_S(\hat h_S)+\epsilon\\
&\leq\hat R_S(h^*)+\epsilon\\
&\leq R(h^*)+2\epsilon
\end{aligned}
```

Together with the lower bound, this gives:

```math
\boxed{0\leq R(\hat h_S)-R(h^*)\leq2\epsilon}
```

If the uniform convergence event holds with probability at least $1-\delta$, so does this excess risk bound.

**Intuition:** one $\epsilon$ accounts for the discrepancy at the learned hypothesis, and the other accounts for the discrepancy at the optimal hypothesis. To guarantee an excess risk of at most $\epsilon$, it is sufficient to establish uniform convergence with tolerance $\epsilon/2$.

## 6. Hypothesis Class Complexity

Uniform convergence generally becomes harder to guarantee as the hypothesis class becomes more expressive.

- **Too simple:** the class may not represent the underlying relationship (underfitting).
- **Too complex:** ERM may capture noise or sample-specific patterns (overfitting).
- **Appropriate complexity:** the class can represent meaningful relationships while controlling estimation error.

This motivates mathematical measures of complexity such as **VC dimension** and **Rademacher complexity**, rather than relying solely on the number of model parameters.

## 7. Learnability

A hypothesis class is **PAC learnable** if there exists a learning algorithm and a finite sample size sufficient to achieve any prescribed accuracy $\epsilon\in(0,1)$ and failure probability $\delta\in(0,1)$, uniformly over admissible data distributions.

In the agnostic setting, the desired guarantee is:

```math
\boxed{
\mathbb P_{S\sim\mathcal D^n}
\left(
R(\mathcal A(S))\leq
\inf_{h\in\mathcal H}R(h)+\epsilon
\right)
\geq1-\delta
}
```

| Parameter | Meaning |
|---|---|
| $\epsilon$ | Maximum tolerated excess risk |
| $\delta$ | Maximum allowed failure probability |
| $1-\delta$ | Confidence level |
| $n$ | Number of training observations |

The required number of observations as a function of accuracy, confidence and the hypothesis class is called **sample complexity**.

---

**Next topic:** Concentration Inequalities.

**Fundamental question:** How can we mathematically bound the probability that an empirical estimate deviates from its true population value?
