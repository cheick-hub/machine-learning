# 5. Linear Algebra — Singular Value Decomposition

## Key Takeaways

- **Singular Value Decomposition (SVD)** exists for every real matrix, including rectangular and rank-deficient matrices.
- SVD factorizes a matrix as $A=U\Sigma V^\top$, separating orthogonal transformations from scaling.
- **Singular values** measure stretching along special input directions and are always nonnegative.
- Right singular vectors are eigenvectors of $A^\top A$; nonzero singular values are square roots of its eigenvalues.
- The number of nonzero singular values equals the **rank** of the matrix.
- **Truncated SVD** provides an optimal low-rank approximation in the Frobenius and spectral norms.
- SVD yields the **Moore–Penrose pseudoinverse**, useful when a matrix is rectangular or singular.

---

## 1. Introduction and Definition

In Chapter 4, we studied eigendecomposition:

```math
A=V\Lambda V^{-1}
```

It requires a **square and diagonalizable matrix** (a square $n\times n$ matrix is diagonalizable exactly when it has $n$ linearly independent eigenvectors).

SVD removes these restrictions: **every real matrix** $A\in\mathbb{R}^{m\times n}$ admits a decomposition

```math
\boxed{A=U\Sigma V^\top}
```

where:

| Matrix | Shape (full SVD) | Meaning |
|---|---|---|
| $U$ | $m\times m$ | Orthogonal matrix of **left singular vectors** |
| $\Sigma$ | $m\times n$ | Rectangular diagonal matrix of **singular values** |
| $V$ | $n\times n$ | Orthogonal matrix of **right singular vectors** |

Because $U$ and $V$ are orthogonal:

```math
U^\top U=UU^\top=I_m,
\qquad
V^\top V=VV^\top=I_n
```

The singular values are conventionally ordered:

```math
\sigma_1\geq\sigma_2\geq\cdots\geq\sigma_p\geq0,
\qquad p=\min(m,n)
```

---

## 2. Geometric Interpretation

For a vector $x$, the transformation is applied from right to left:

```math
Ax=U\big(\Sigma(V^\top x)\big)
```

It comprises three steps:

1. **$V^\top$:** expresses the input in an orthonormal basis of right singular vectors (a rotation/reflection).
2. **$\Sigma$:** stretches or compresses these coordinates independently, and may change the output dimension.
3. **$U$:** reorients the result in the output space (a rotation/reflection).

<p align="center">
  <img src="assets/svd-three-transformations.svg" width="95%" alt="SVD illustrated as input basis change, independent scaling, and output reorientation">
</p>

The diagram follows a **square** through the three transformations: $V^\top$ reorients it, $\Sigma$ scales it along coordinate axes, and $U$ reorients the result. The output is generally a parallelogram. For comparison, applying the same transformation to a **unit circle** produces an ellipse in 2D, with principal semiaxis lengths given by the singular values.

**Illustration:** Large singular values indicate strong stretching; a zero singular value means an input direction is completely collapsed.

---

## 3. Singular Vectors and Eigenvalues

For each singular value $\sigma_i>0$, the corresponding right and left singular vectors satisfy:

```math
\boxed{Av_i=\sigma_i u_i}
```

An eigenvector $v$ is mapped to a scalar multiple of itself ($Av=\lambda v$): it stays on the same line, although its orientation may reverse. In SVD, a right singular vector $v_i$ is mapped to $\sigma_i u_i$: its length is scaled by $\sigma_i$, and its direction may change from $v_i$ to a different unit vector $u_i$.

Starting with SVD:

```math
A^\top A
=V\Sigma^\top U^\top U\Sigma V^\top
=V(\Sigma^\top\Sigma)V^\top
```

Therefore:

```math
\boxed{A^\top Av_i=\sigma_i^2v_i}
```

Likewise:

```math
AA^\top u_i=\sigma_i^2u_i
```

Consequently, the singular values are square roots of the eigenvalues of $A^\top A$:

```math
\boxed{\sigma_i=\sqrt{\lambda_i(A^\top A)}}
```

Both $A^\top A$ and $AA^\top$ are symmetric positive semidefinite. For example:

```math
x^\top A^\top Ax=\|Ax\|_2^2\geq0
```

**Note:** Singular vectors are not always unique, particularly when singular values repeat or equal zero.

---

## 4. Example: Transforming an Arbitrary Vector

SVD describes how a matrix transforms any vector, not just the singular vectors themselves.

Consider a vector expressed in the orthonormal basis of right singular vectors:

```math
x=2v_1+v_2
```

Let the singular values be $\sigma_1=1.5$ and $\sigma_2=0.6$.

<p align="center">
  <img src="assets/svd-arbitrary-vector.svg" width="95%" alt="Input vector x = 2v1 + v2 and output vector Ax = 3u1 + 0.6u2, with principal directions and dashed vector addition lines">
</p>

The orange vector is an arbitrary linear combination of the two principal input directions. The dashed lines illustrate vector addition in both spaces.

### Mathematical Explanation

By linearity of $A$:

```math
\begin{aligned}
Ax&=A(2v_1+v_2)\\
&=2Av_1+Av_2
\end{aligned}
```

By definition of SVD:

```math
Av_1=\sigma_1u_1,\qquad Av_2=\sigma_2u_2
```

Therefore:

```math
\boxed{Ax=2\sigma_1u_1+\sigma_2u_2=3u_1+0.6u_2}
```

### What Do the Three Matrices Actually Do?

```math
\underbrace{x}_{\text{Input space}}
\xrightarrow{V^\top}
\begin{pmatrix}2\\1\end{pmatrix}
\xrightarrow{\Sigma}
\begin{pmatrix}2\sigma_1\\\sigma_2\end{pmatrix}
=
\begin{pmatrix}3\\0.6\end{pmatrix}
\xrightarrow{U}
\underbrace{Ax}_{\text{Output space}}
```

- **$V^\top$:** extracts the coordinates of $x$ in the basis of right singular vectors.
- **$\Sigma$:** multiplies each coordinate by its corresponding singular value.
- **$U$:** reconstructs the transformed vector in the basis of left singular vectors.

More generally, for any input vector $x=av_1+bv_2$:

```math
\boxed{Ax=a\sigma_1u_1+b\sigma_2u_2}
```

**Key insight:** SVD turns a potentially complex linear transformation into independent scaling of coordinates between two orthonormal bases. The right singular vectors determine the principal input directions, and the left singular vectors determine the corresponding output directions.

---

## 5. Rank and the Null Space

The rank of a matrix equals the number of its **nonzero singular values**:

```math
\boxed{\mathrm{rank}(A)=\#\{i:\sigma_i>0\}}
```

For example:

```math
A=
\begin{bmatrix}
2&0\\
0&0
\end{bmatrix},
\qquad
\sigma_1=2,\quad\sigma_2=0
```

Thus $\mathrm{rank}(A)=1$, and the direction $(0,1)^\top$ lies in its null space:

```math
A\begin{bmatrix}0\\1\end{bmatrix}=0
```

In general, the right singular vectors corresponding to zero singular values span $\mathrm{Null}(A)$.

**Illustration:** Zero singular values identify lost input directions, linking SVD directly to rank deficiency and the null-space concepts of Chapter 3.

---

## 6. Reduced, Compact and Truncated SVD

With $p=\min(m,n)$, a **reduced (thin) SVD** is the exact decomposition:

```math
A=U_p\Sigma_pV_p^\top
```

with $U_p\in\mathbb{R}^{m\times p}$, $\Sigma_p\in\mathbb{R}^{p\times p}$ and $V_p\in\mathbb{R}^{n\times p}$.

Keeping only the $r=\mathrm{rank}(A)$ positive singular values gives the **compact SVD**, which is also exact.

A **truncated SVD** keeps only the largest $k<r$ singular values:

```math
\boxed{A_k=U_k\Sigma_kV_k^\top
=\sum_{i=1}^{k}\sigma_i u_iv_i^\top}
```

Each term $\sigma_i u_iv_i^\top$ has rank one, so SVD decomposes a matrix into a sum of rank-one components.

<p align="center">
  <img src="assets/svd-low-rank.svg" width="90%" alt="Truncated SVD keeps leading rank-one components and discards weaker components">
</p>

### Best Low-Rank Approximation

The **Eckart–Young–Mirsky theorem** states that $A_k$ minimizes the approximation error among all matrices of rank at most $k$:

```math
\boxed{
A_k\in
\arg\min_{\mathrm{rank}(B)\leq k}
\|A-B\|_F
}
```

Here the **Frobenius norm** measures the total magnitude of matrix entries:

```math
\|A\|_F=
\sqrt{\sum_{i,j}A_{ij}^2}
```

The squared approximation error is:

```math
\boxed{\|A-A_k\|_F^2=\sum_{i=k+1}^{p}\sigma_i^2}
```

**Example:** For singular values $10$, $4$ and $1$, keeping the two largest gives squared approximation error $1^2=1$.

The truncated SVD is also optimal under the spectral norm.

---

## 7. Pseudoinverse and Least Squares

In Chapter 3, least squares was defined by:

```math
\hat x=\arg\min_x\|Ax-b\|_2^2
```

The familiar formula $(A^\top A)^{-1}A^\top b$ requires full column rank. SVD provides a solution even for rectangular or rank-deficient matrices.

The **Moore–Penrose pseudoinverse** is:

```math
\boxed{A^+=V\Sigma^+U^\top}
```

where $\Sigma^+$ transposes the rectangular diagonal structure and replaces each **nonzero** singular value $\sigma_i$ by $1/\sigma_i$, leaving zeros unchanged.

Then:

```math
\boxed{\hat x=A^+b}
```

is the least-squares solution with **minimum Euclidean norm**. This remains well-defined when the original system has many solutions.

**Brief ML connection:** SVD is used for least-squares computation, PCA, dimensionality reduction and matrix compression. Small singular values can also signal poor numerical conditioning.

---

## 8. Conceptual Hierarchy

```text
Matrix A (square or rectangular)
              ↓
SVD: A = UΣVᵀ
              ↓
Right singular vectors → input directions
Singular values        → scaling strengths
Left singular vectors  → output directions
              ↓
Nonzero singular values → rank
Top k components        → low-rank approximation
Pseudoinverse           → least-squares solution
```

The key insight is that **every real matrix can be understood as orthogonal changes of coordinates combined with independent scaling along singular directions**.
