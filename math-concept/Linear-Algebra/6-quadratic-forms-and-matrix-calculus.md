# 6. Linear Algebra — Quadratic Forms and Matrix Calculus

## Key Takeaways

- A **quadratic form** $q(x)=x^\top Ax$ maps a vector to a scalar and describes the geometry of a quadratic surface.
- Only the **symmetric part** of $A$ contributes to its quadratic form.
- **Positive definiteness** describes the sign of a quadratic form and, for symmetric matrices, is characterized by eigenvalues.
- The identity $\|Ax\|_2^2=x^\top A^\top Ax$ explains why $A^\top A$ is positive semidefinite.
- **Gradients** describe first-order variation, while **Hessians** describe second-order curvature.
- Matrix calculus connects quadratic forms to least squares, normal equations and convexity.

---

## 1. Quadratic Forms

A **quadratic form** is a scalar-valued function:

```math
\boxed{q(x)=x^\top Ax},
\qquad
x\in\mathbb{R}^n,\quad A\in\mathbb{R}^{n\times n}
```

For example, with:

```math
A=\begin{bmatrix}2&1\\1&3\end{bmatrix},
\qquad x=\begin{bmatrix}x_1\\x_2\end{bmatrix}
```

we obtain:

```math
q(x)=2x_1^2+2x_1x_2+3x_2^2
```

Diagonal entries generate squared terms; off-diagonal entries generate **cross terms**.

### Why Symmetry Matters

Any square matrix can be split into symmetric and skew-symmetric parts:

```math
A=\underbrace{\frac{A+A^\top}{2}}_{S}
+\underbrace{\frac{A-A^\top}{2}}_{K}
```

Because $x^\top Kx=0$ for every $x$:

```math
\boxed{x^\top Ax=x^\top Sx}
```

Therefore, quadratic forms can always be studied using a **symmetric matrix**.

---

## 2. Positive Definiteness and Geometry

For a real symmetric matrix \(A\), the sign of the quadratic form \(q(x)=x^\top Ax\) determines its definiteness:

| Matrix type | Condition |
|---|---|
| **Positive definite (PD)** | \(x^\top Ax>0\) for every \(x\neq0\) |
| **Positive semidefinite (PSD)** | \(x^\top Ax\geq0\) for all \(x\) |
| **Negative definite** | \(x^\top Ax<0\) for every \(x\neq0\) |
| **Negative semidefinite** | \(x^\top Ax\leq0\) for all \(x\) |
| **Indefinite** | \(x^\top Ax\) takes both positive and negative values |

### Three-dimensional examples

Let \(x=(x_1,x_2,x_3)^\top\in\mathbb R^3\). Compare these three diagonal matrices and their quadratic forms:

```math
\begin{aligned}
A_1&=\begin{bmatrix}2&0&0\\0&3&0\\0&0&1\end{bmatrix},
& q_1(x)&=2x_1^2+3x_2^2+x_3^2
&&\text{(PD)}\\[6pt]
A_2&=\begin{bmatrix}2&0&0\\0&3&0\\0&0&0\end{bmatrix},
& q_2(x)&=2x_1^2+3x_2^2
&&\text{(PSD, not PD)}\\[6pt]
A_3&=\begin{bmatrix}2&0&0\\0&3&0\\0&0&-1\end{bmatrix},
& q_3(x)&=2x_1^2+3x_2^2-x_3^2
&&\text{(indefinite)}
\end{aligned}
```

**How to read the geometry:** With three input coordinates, the graph \(w=q(x_1,x_2,x_3)\) lives in **four dimensions**. Instead of drawing that graph, draw its **level sets** \(q(x)=c\): all points in ordinary 3D space that produce the same scalar \(c\).

- **PD — ellipsoids:** For \(c=1\), \(2x_1^2+3x_2^2+x_3^2=1\) is a closed ellipsoid around the origin. Every nonzero vector has \(q_1(x)>0\); the only point with \(q_1(x)=0\) is the origin. The full graph is the higher-dimensional analogue of an upward bowl.
- **PSD — elliptical cylinders:** For \(c=1\), \(2x_1^2+3x_2^2=1\) is a cylinder extending indefinitely along the \(x_3\) axis. Changing \(x_3\) does not change \(q_2\). In particular, \(q_2(0,0,t)=0\) even when \(t\neq0\): this is a **flat direction**, explaining why the form is PSD but not PD.
- **Indefinite — hyperboloids/cone:** \(q_3(0,0,1)=-1\), but \(q_3(1,0,0)=2\). So the same form takes negative and positive values depending on direction. Its \(c=1\) level set is a one-sheet hyperboloid, its \(c=-1\) level set is a two-sheet hyperboloid, and \(c=0\) gives a cone. These are 3D traces of saddle-like behavior.

**Mental model:** The positive coefficients penalize movement along their coordinate axes. A zero coefficient leaves a flat direction; a negative coefficient makes the value decrease along that direction. This axis-by-axis view is particularly simple for diagonal matrices; Section 3 generalizes it to symmetric matrices using eigenvectors and eigenvalues.


---

## 3. Eigenvalues Determine Definiteness

For a real symmetric matrix, the spectral theorem gives:

```math
A=Q\Lambda Q^\top
```

Setting $z=Q^\top x$:

```math
x^\top Ax=z^\top\Lambda z
=\boxed{\sum_{i=1}^{n}\lambda_i z_i^2}
```

The **signs of the eigenvalues** determine definiteness:

- All $\lambda_i>0$: positive definite.
- All $\lambda_i\geq0$: positive semidefinite.
- All $\lambda_i<0$: negative definite.
- Both positive and negative eigenvalues: indefinite.

The eigenvectors give the principal directions of the quadratic form, and the eigenvalues control its curvature along those directions:

```math
q(tv_i)=t^2 v_i^\top Av_i
=\lambda_i t^2
\qquad(\|v_i\|_2=1)
```

<p align="center">
  <img src="assets/eigenvalue-curvature.svg" width="92%" alt="Eigenvector axes and differing curvature determined by eigenvalues">
</p>

**Illustration:** Larger positive eigenvalues create steeper upward curvature along the corresponding eigenvector direction.

---

## 4. Norm Identity and Positive Semidefiniteness

The squared Euclidean norm of a transformed vector is itself a quadratic form:

```math
\boxed{
\|Ax\|_2^2=(Ax)^\top(Ax)=x^\top A^\top Ax
}
```

Because a squared norm cannot be negative:

```math
x^\top A^\top Ax=\|Ax\|_2^2\geq0
```

Therefore, **$A^\top A$ is always symmetric positive semidefinite**.

Furthermore:

```math
A^\top A\text{ is PD}
\iff \mathrm{Null}(A)=\{0\}
\iff A\text{ has full column rank}
```

This connects rank, null spaces, SVD, and positive definiteness.

---

## 5. Gradients and Essential Matrix Derivatives

For a scalar-valued function $f:\mathbb{R}^n\rightarrow\mathbb{R}$, its **gradient** is:

```math
\nabla_x f=
\begin{bmatrix}
\frac{\partial f}{\partial x_1}\\
\vdots\\
\frac{\partial f}{\partial x_n}
\end{bmatrix}
```

It gives the direction of steepest local increase under the Euclidean metric.

Useful identities include:

| Function | Gradient |
|---|---|
| $a^\top x$ | $a$ |
| $x^\top x=\|x\|_2^2$ | $2x$ |
| $x^\top Ax$ | $(A+A^\top)x$ |
| $x^\top Ax$ with $A=A^\top$ | $2Ax$ |
| $\frac12x^\top Ax+b^\top x+c$ with $A=A^\top$ | $Ax+b$ |

**Example:** For $f(x)=x^\top Ax$ with symmetric $A$, expanding the quadratic form and differentiating each coordinate gives $\nabla_x f=2Ax$.

### Gradients with Respect to a Matrix

For a scalar-valued function of a matrix $W$, the gradient contains entry-wise partial derivatives:

```math
(\nabla_Wf)_{ij}=\frac{\partial f}{\partial W_{ij}}
```

For the **Frobenius norm**:

```math
\|W\|_F^2=\sum_{i,j}W_{ij}^2
\qquad\Longrightarrow\qquad
\boxed{\nabla_W\|W\|_F^2=2W}
```

**Brief ML connection:** This identity appears in L2 regularization of weight matrices.

---

## 6. Hessian Matrices and Convexity

The **Hessian** of a twice-differentiable scalar function is the matrix of second derivatives:

```math
H_f(x)=\nabla_x^2f(x),
\qquad
(H_f)_{ij}=
\frac{\partial^2f}{\partial x_i\partial x_j}
```

For a quadratic function with symmetric $A$:

```math
f(x)=\frac12x^\top Ax+b^\top x+c
```

its gradient and Hessian are:

```math
\boxed{\nabla_xf=Ax+b},
\qquad
\boxed{H_f=A}
```

Therefore, the matrix $A$ directly describes the curvature of this quadratic function.

For a twice continuously differentiable function on an open convex domain, a PSD Hessian everywhere is equivalent to **convexity**. A PD Hessian everywhere guarantees **strict convexity** (but is not necessary for it).

For the quadratic function above:

- $A$ PSD: the function is convex.
- $A$ PD: the function is strictly convex and has a unique minimizer.
- $A$ indefinite: the function is nonconvex.

---

## 7. Least Squares Through Matrix Calculus

Recall the least-squares objective from Chapter 3:

```math
J(x)=\|Ax-b\|_2^2
```

Expanding the squared norm:

```math
J(x)=x^\top A^\top Ax-2b^\top Ax+b^\top b
```

Using the derivative identities:

```math
\boxed{\nabla_xJ(x)=2A^\top(Ax-b)}
```

At a minimum, the gradient vanishes:

```math
A^\top(Ax-b)=0
\quad\Longrightarrow\quad
\boxed{A^\top Ax=A^\top b}
```

These are the **normal equations**, previously derived geometrically through orthogonal projection.

The Hessian is:

```math
\boxed{H_J=2A^\top A}
```

Since $A^\top A$ is PSD, least squares is convex. If $A$ has full column rank, the Hessian is PD and the least-squares minimizer is unique.

**Illustration:** This shows how the same problem can be understood geometrically through projections and analytically through gradients and Hessians.

---

## 8. Conceptual Hierarchy

```text
Quadratic form: xᵀAx
          ↓
Symmetric matrix / eigenvalues
          ↓
Positive definiteness and curvature
          ↓
Gradients (first derivatives)
          ↓
Hessians (second derivatives)
          ↓
Convex quadratic objectives
          ↓
Least squares and normal equations
```

The fundamental connection is:

```math
\boxed{
x^\top Ax
\;\longrightarrow\;
\nabla_x f
\;\longrightarrow\;
\nabla_x^2 f
\;\longrightarrow\;
\text{curvature and convexity}
}
```

Together with rank, projections, eigenvalues and SVD, quadratic forms and matrix calculus complete the essential linear-algebra foundations for Machine Learning.
