# 4. Linear Algebra — Eigenvalues, Eigenvectors and Eigendecomposition

## Key Takeaways

- An **eigenvector** is a nonzero vector whose line of direction is preserved by a square-matrix transformation: $Av=\lambda v$.
- The **eigenvalue** $\lambda$ describes stretching, shrinking, reversal or collapse along that direction.
- The **determinant** measures signed area/volume scaling for square matrices; determinant zero means the transformation collapses dimension.
- A **singular matrix** is a square matrix without an inverse, equivalently one with a nontrivial null space.
- Eigenvalues solve $\det(A-\lambda I)=0$; eigenvectors are nonzero solutions of $(A-\lambda I)v=0$.
- When sufficiently many independent eigenvectors exist, **eigendecomposition** expresses a transformation as scaling in a different basis.
- Real symmetric matrices admit orthogonal eigendecomposition, a property used by covariance matrices and PCA.

---

## 1. Eigenvectors and Eigenvalues

For a square matrix $A\in\mathbb{R}^{n\times n}$, a **nonzero** vector $v$ is an eigenvector if:

```math
Av=\lambda v
```

where $\lambda$ is the corresponding **eigenvalue**.

Geometrically, $A$ maps an eigenvector onto the same line through the origin:

- $\lambda>1$: stretch; $0<\lambda<1$: shrink.
- $\lambda=1$: unchanged; $\lambda=0$: collapsed to zero.
- $\lambda<0$: reverse direction and scale by $|\lambda|$.

**Example:**

```math
A=\begin{bmatrix}3&0\\0&2\end{bmatrix},
\quad
Ae_1=3e_1,
\quad
Ae_2=2e_2
```

The coordinate axes are eigenvector directions, associated with eigenvalues $3$ and $2$.

<p align="center">
  <img src="assets/eigenvector_direction.svg" width="90%" alt="An eigenvector preserves its line while a general vector can change direction under a transformation">
</p>

---

## 2. Determinants, Singularity and the Characteristic Equation

The **determinant** is a scalar associated with a square matrix that measures the **signed factor by which the transformation scales area (in 2D) or volume (in higher dimensions)**.

For a $2\times2$ matrix:

```math
A=\begin{bmatrix}a&b\\c&d\end{bmatrix},
\qquad
\det(A)=ad-bc
```

- $|\det(A)|$ gives the area/volume scaling factor.
- The sign describes whether orientation is preserved or reversed.
- $\det(A)=0$ means some dimension is collapsed: the transformation cannot be reversed.

### Geometric visualization of the determinant

The dashed unit square has area $1$. After applying a matrix $A$, its edges become the column vectors of $A$, and its image is a parallelogram (possibly collapsed). The transformed area is $|\det(A)|$:

<p align="center">
  <img src="assets/determinant_geometric_meaning.svg" width="95%" alt="Three panels show determinant +2 doubling area without reversing orientation, determinant -2 doubling area with reflection, and determinant 0 collapsing the unit square onto a line">
</p>

- **$\det(A)=+2$:** area doubles and orientation is preserved.
- **$\det(A)=-2$:** area doubles but orientation is reversed (here, by reflecting across the vertical axis).
- **$\det(A)=0$:** the square collapses into a line segment; the transformation loses information and cannot be inverted.

The **magnitude** determines area scaling, whereas the **sign** determines orientation—not whether the area is positive or negative.

A **singular matrix** is a square matrix that has **no inverse**. The following conditions are equivalent for a square matrix $A$:

```math
\boxed{
\begin{aligned}
\det(A)=0
&\iff A\text{ is singular}\\
&\iff \mathrm{rank}(A)\lt n\\
&\iff \mathrm{Null}(A)\neq\{0\}\\
&\iff \mathrm{nullity}(A)\gt 0
\end{aligned}
}
```

**Example:**

```math
A=\begin{bmatrix}1&2\\2&4\end{bmatrix},
\qquad
\det(A)=4-4=0
```

Indeed, $A(2,-1)^\top=0$: a nonzero input is collapsed to zero.

To compute eigenvalues, rearrange $Av=\lambda v$:

```math
(A-\lambda I)v=0
```

Because $v\neq0$, the matrix $A-\lambda I$ must be **singular**. Therefore:

```math
\boxed{\det(A-\lambda I)=0}
```

This is the **characteristic equation**.

**Important:** A real matrix can have complex eigenvalues; a rotation by $90^\circ$ in the plane has no real eigenvector.

---

## 3. Computing Eigenvalues and Eigenvectors

Consider:

```math
A=\begin{bmatrix}3&1\\0&2\end{bmatrix}
```

Its characteristic equation is:

```math
\det(A-\lambda I)
=
\begin{vmatrix}
3-\lambda&1\\
0&2-\lambda
\end{vmatrix}
=(3-\lambda)(2-\lambda)=0
```

Thus:

```math
\lambda_1=3,
\qquad
\lambda_2=2
```

### Eigenvector for $\lambda_1=3$

We solve:

```math
(A-3I)v=
\begin{bmatrix}0&1\\0&-1\end{bmatrix}
\begin{bmatrix}v_1\\v_2\end{bmatrix}
=
\begin{bmatrix}v_2\\-v_2\end{bmatrix}
=0
```

The only restriction is $v_2=0$. **There is no equation restricting $v_1$**, so it is a *free variable*:

```math
v=\begin{bmatrix}t\\0\end{bmatrix},
\qquad t\neq0
```

We choose $t=1$ because eigenvectors are defined only up to nonzero scaling:

```math
\boxed{v^{(1)}=\begin{bmatrix}1\\0\end{bmatrix}}
```

Vectors such as $(2,0)^\top$ and $(-5,0)^\top$ are also valid eigenvectors for the same eigenvalue; they lie on the same line.

### Eigenvector for $\lambda_2=2$

Similarly:

```math
(A-2I)v=
\begin{bmatrix}1&1\\0&0\end{bmatrix}v=0
```

This gives $v_1+v_2=0$, so one choice is:

```math
\boxed{v^{(2)}=\begin{bmatrix}1\\-1\end{bmatrix}}
```

**Illustration:** Computing eigenvectors is a null-space problem, exactly as studied in Chapter 3.

---

## 4. Eigenspaces and Multiplicity

For an eigenvalue $\lambda$, its **eigenspace** is:

```math
E_\lambda=\mathrm{Null}(A-\lambda I)
```

It contains all eigenvectors for $\lambda$ **and the zero vector**; only its nonzero members are eigenvectors.

Two multiplicities are useful:

- **Algebraic multiplicity:** the number of times $\lambda$ occurs as a root of the characteristic polynomial.
- **Geometric multiplicity:** $\dim(E_\lambda)$, the number of independent eigenvector directions associated with $\lambda$.

For example, $A=\mathrm{diag}(2,2,5)$ has a two-dimensional eigenspace for $\lambda=2$.

Geometric multiplicity never exceeds algebraic multiplicity. A matrix is diagonalizable precisely when it has enough independent eigenvectors to form a basis.

---

## 5. Eigendecomposition and Diagonalization

Suppose $A$ has $n$ linearly independent eigenvectors, assembled as columns of:

```math
V=[v_1\ \cdots\ v_n],
\qquad
\Lambda=\mathrm{diag}(\lambda_1,\ldots,\lambda_n)
```

Then $AV=V\Lambda$.

Since the $n$ columns of $V$ are linearly independent eigenvectors, $V$ has full rank ($\mathrm{rank}(V)=n$) and is therefore invertible.

Multiplying both sides on the right by $V^{-1}$ gives:

```math
\boxed{A=V\Lambda V^{-1}}
```

Geometrically, the transformation consists of three steps:

1. $V^{-1}$ expresses the input in the **eigenvector basis**.
2. $\Lambda$ scales the independent eigenvector coordinates.
3. $V$ converts back to the original coordinates.

<p align="center">
  <img src="assets/eigendecomposition_change_of_basis.svg" width="95%" alt="Eigendecomposition as change to eigenbasis, diagonal scaling, and return to original coordinates">
</p>

A useful consequence for repeated transformations is:

```math
A^k=V\Lambda^kV^{-1}
```

Since $\Lambda$ is diagonal, computing $\Lambda^k$ only requires raising each eigenvalue to the power $k$.

**Important:** Not every square matrix is diagonalizable.

**The distinction between diagonalization and the spectral theorem is:**

- **Diagonalization asks:** "Can we find enough linearly independent eigenvectors to form a basis of the whole space?"
- **The spectral theorem guarantees (for real symmetric matrices):** "Not only do enough eigenvectors exist, but they can be chosen to form an orthonormal basis of the whole space."

In other words, **diagonalization is a possibility to verify, while the spectral theorem provides a guarantee under symmetry.**

---

## 6. Symmetric and Positive Semidefinite Matrices

### 6.1. Symmetric matrices and the spectral theorem

A real matrix is **symmetric** when $A=A^\top$, meaning that $a_{ij}=a_{ji}$. For example:

```math
A=\begin{bmatrix}3&1\\1&3\end{bmatrix}
```

The **spectral theorem** guarantees that every real symmetric matrix has real eigenvalues and an orthonormal eigenvector basis. Orthonormal means that the eigenvectors have unit length and are mutually perpendicular.

Let $Q=[q_1\ \cdots\ q_n]$ contain these eigenvectors. The entries of $Q^\top Q$ are their pairwise dot products: diagonal entries equal $1$, and off-diagonal entries equal $0$. Therefore:

```math
Q^\top Q=I,\qquad Q^{-1}=Q^\top
```

The general eigendecomposition thus simplifies to:

```math
\boxed{A=Q\Lambda Q^\top}
```

Instead of computing a matrix inverse, we simply transpose $Q$. The eigenbasis coordinates $c=Q^\top x$ are the dot products $c_i=q_i^\top x$, i.e. the orthogonal projections of $x$ onto the eigenvectors.

### 6.2. The quadratic form and positive semidefiniteness

The expression $x^\top Ax$ is called a **quadratic form**. It is a scalar: the dot product between the original vector $x$ and its transformed version $Ax$.

A real symmetric matrix is **positive semidefinite (PSD)** if:

```math
x^\top Ax\geq0\qquad\text{for all }x
```

It is **positive definite (PD)** if the quadratic form is strictly positive for every nonzero vector.

Why does this depend on the eigenvalues? Substitute the spectral decomposition and write $c=Q^\top x$:

```math
\begin{aligned}
x^\top Ax &= x^\top Q\Lambda Q^\top x\\
&=c^\top\Lambda c\\
&=\sum_{i=1}^{n}\lambda_i c_i^2
\end{aligned}
```

Each squared coefficient is nonnegative. If all eigenvalues are nonnegative, the sum is never negative. Conversely, if an eigenvalue is negative, choosing its unit eigenvector as $x$ gives $x^\top Ax=\lambda_i$, which is negative.

Thus, PSD is equivalent to all eigenvalues being nonnegative, while PD is equivalent to all eigenvalues being strictly positive.

### 6.3. Concrete examples

| Matrix | Eigenvalues | Quadratic form | Property |
|---|---|---|---|
| $\mathrm{diag}(3,2)$ | $3,2$ | $3x_1^2+2x_2^2$ | Positive definite |
| $\mathrm{diag}(3,0)$ | $3,0$ | $3x_1^2$ | PSD, not PD |
| $\mathrm{diag}(3,-2)$ | $3,-2$ | $3x_1^2-2x_2^2$ | Indefinite |

In the second example, the nonzero vector $(0,1)^\top$ is mapped to zero. A PSD matrix may therefore be singular, whereas a PD matrix is always invertible. Every PD matrix is PSD, but not every PSD matrix is PD.

### 6.4. ML connection: covariance matrices and PCA

For a centered dataset $X$ with $N$ observations ($N$ greater than $1$), its covariance matrix is:

```math
\Sigma=\frac{1}{N-1}X^\top X
```

It is symmetric because $(X^\top X)^\top=X^\top X$. It is also PSD because:

```math
\begin{aligned}
x^\top\Sigma x
&=\frac{1}{N-1}(Xx)^\top(Xx)\\
&=\frac{1}{N-1}\|Xx\|^2\\
&\geq0
\end{aligned}
```

Consequently, PCA can use an orthonormal eigenvector basis of the covariance matrix. Each eigenvector represents a principal direction, and its eigenvalue measures the variance along that direction. These eigenvalues cannot be negative because variance is nonnegative.

---

## 7. Conceptual Hierarchy

```text
Matrix transformation: Av
          ↓
Special directions: Av = λv
          ↓
Characteristic equation: det(A − λI) = 0
          ↓
Eigenvectors: Null(A − λI)
          ↓
Independent eigenvector basis?
          ↓
Eigendecomposition: A = VΛV⁻¹
          ↓
Symmetric case: A = QΛQᵀ
```

The key insight is that **eigenvectors reveal directions along which a linear transformation acts as simple scalar multiplication**.
