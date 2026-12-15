# 7. Linear Algebra — Mental Map

## Key Takeaways

- **Vectors and bases** describe directions and dimensions.
- **Matrices, rank and null spaces** describe transformations and lost directions.
- **Eigenvalues and SVD** reveal how matrices scale special directions.
- **Quadratic forms and the symmetric part** determine definiteness through eigenvalue signs.
- **Gradients and Hessians** connect these properties to convexity and minimizers.

---

## The Mental Map — From Vectors to Optimization

### 1. Scalar and vector

A scalar is one number; a vector is an ordered collection of numbers representing a point or direction.

For example, the vector below belongs to a two-dimensional space.

```math
x=
\begin{bmatrix}
2\\
-1
\end{bmatrix}
\in\mathbb{R}^{2}
```

### 2. Linear combination

A linear combination creates a vector by scaling and adding other vectors.

The coefficients control how much each direction contributes.

```math
x=\alpha v_1+\beta v_2
```

### 3. Span

The span is the set of all vectors reachable through linear combinations.

For example, every multiple of (1, 0) lies on the horizontal axis.

```math
\mathrm{span}\{(1,0)\}=\{(t,0)\;|\;t\in\mathbb{R}\}
```

### 4. Linear independence

Vectors are independent when none can be constructed from the others.

The only linear combination equal to zero must have all coefficients equal to zero.

```math
\alpha_1v_1+\cdots+\alpha_kv_k=0\implies\alpha_1=\cdots=\alpha_k=0
```

### 5. Basis and dimension

A basis is a collection of independent vectors spanning a space. The number of basis vectors is its dimension.

The two standard coordinate vectors form a basis for the plane.

```math
e_1=
\begin{bmatrix}
1\\
0
\end{bmatrix},
\qquad
e_2=
\begin{bmatrix}
0\\
1
\end{bmatrix}
```

### 6. Matrix

A matrix is a rectangular array of numbers representing a linear transformation.

Matrix-vector multiplication produces a linear combination of the matrix's columns.

```math
Ax=x_1a_1+\cdots+x_na_n
```

### 7. Linear and affine transformations

A linear transformation preserves addition and scalar multiplication. Adding a nonzero bias makes it affine.

Linearity holds for every pair of vectors and scalars.

```math
A(\alpha x+\beta y)=\alpha Ax+\beta Ay
```

### 8. Column space and rank

The column space contains all possible outputs of a matrix. Rank counts its independent output directions.

Dependent columns do not increase the rank.

```math
\mathrm{rank}(A)=\dim(\mathrm{Col}(A))
```

### 9. Null space and rank-nullity

The null space contains inputs mapped to zero. Rank-nullity splits the input dimension into surviving and lost directions.

Here, $n$ is the number of input coordinates; nullity is the dimension of the null space.

```math
\mathrm{rank}(A)+\mathrm{nullity}(A)=n
```

### 10. Singular matrices and determinants

A singular square matrix cannot be inverted because it collapses at least one independent direction.

Its determinant, which measures signed area or volume scaling, is zero.

```math
\det(A)=0\iff A\text{ is singular}\iff\ker(A)\ne\{0\}
```

### 11. Linear systems

Solving a linear system means finding an input that produces the required output.

An exact solution exists precisely when the target belongs to the column space.

```math
\exists\,x:\ Ax=b
\quad\Longleftrightarrow\quad
b\in\mathrm{Col}(A)
```

### 12. Projection and least squares

If a target lies outside the column space, least squares finds its closest representable output.

At the optimum, the residual is orthogonal to every column.

```math
A^\top(b-A\hat x)=0
```

### 13. Eigenvectors and eigenvalues

An eigenvector is a nonzero direction that a square matrix preserves up to scaling or reversal.

The eigenvalue gives the scaling factor; a negative value reverses direction.

```math
Av=\lambda v,\qquad v\ne0
```

### 14. Diagonalization

A matrix is diagonalizable if it has enough independent eigenvectors to form a basis.

The transformation becomes independent scaling in that basis.

```math
A=V\Lambda V^{-1}
```

### 15. Symmetric matrices

Every real symmetric matrix has real eigenvalues and an orthonormal eigenvector basis.

This is the spectral theorem; Q is orthogonal.

```math
A=Q\Lambda Q^\top,\qquad Q^\top Q=I
```

### 16. Singular Value Decomposition

SVD works for every real matrix, even rectangular ones.

It separates the transformation into a change of input basis, scaling, and output reorientation.

```math
A=U\Sigma V^\top
```

### 17. Singular values and low-rank approximation

Nonzero singular values count the matrix's rank. The largest singular values capture the strongest stretching directions.

If exactly $r$ singular values are nonzero, the matrix has rank $r$. Keeping the largest $k$ gives a best rank-$k$ approximation in Frobenius or spectral norm.

```math
\mathrm{rank}(A)=r
\quad\Longleftrightarrow\quad
\sigma_1,\ldots,\sigma_r>0,\quad
\sigma_{r+1}=\cdots=\sigma_p=0
```

### 18. Quadratic forms

A quadratic form assigns a scalar to a vector. It depends only on the symmetric part of its matrix.

The skew-symmetric part contributes nothing to the quadratic form.

```math
q(x)=x^\top Ax=x^\top Sx,\qquad S=\frac{A+A^\top}{2}
```

### 19. Eigenvalue signs and definiteness

The eigenvalues of the symmetric part determine whether a quadratic form is positive, negative, or indefinite.

In an orthonormal eigenvector basis, the quadratic form becomes a sum of squared coordinates weighted by eigenvalues.

```math
x^\top Sx=\sum_{i=1}^{n}\lambda_i z_i^2,\qquad z=Q^\top x
```

### 20. Positive definite and semidefinite

For a symmetric matrix, strictly positive eigenvalues mean positive definite (PD); nonnegative eigenvalues mean positive semidefinite (PSD). Mixed positive and negative eigenvalues mean indefinite.

For example, $A_1$ is PSD but not PD (its eigenvalues are $2$ and $0$); $A_2$ is indefinite (its eigenvalues are $2$ and $-1$).

```math
A_1=
\begin{bmatrix}
2&0\\
0&0
\end{bmatrix},
\qquad
A_2=
\begin{bmatrix}
2&0\\
0&-1
\end{bmatrix}
```

### 21. Quadratic minimizers

For a symmetric positive definite $A$, the homogeneous quadratic has a unique minimizer at zero. For PSD but not PD, it has infinitely many minimizers.

Zero eigenvalues yield nonzero null-space directions that attain the same minimum.

```math
\{x:q(x)=0\}=\mathrm{Null}(A)
\qquad\text{when }A\succeq 0
```

### 22. Gradient and Hessian

The gradient describes first-order change; the Hessian describes second-order curvature.

For a quadratic with symmetric $A$, its Hessian equals $A$.  A PD Hessian makes this quadratic strongly convex.

```math
\begin{aligned}
f(x)&=\tfrac12 x^\top Ax+b^\top x+c\\
\nabla f(x)&=Ax+b\\
\nabla^2f(x)&=A
\end{aligned}
```

### 23. General quadratic: existence and uniqueness

For a quadratic with PSD $A$, a minimizer exists exactly when the linear term is compatible with the column space.

If one minimizer exists, adding any null-space vector produces another; otherwise the objective is unbounded below.

```math
Ax^*=-b

\text{All minimizers}=
x^*+\ker(A)
```

### 24. The final connection

Rank and null spaces describe directions that survive or disappear; eigenvalues and singular values describe scaling; Hessians use these directions to explain curvature and convexity.

The key special case is that a zero singular value signals a lost direction, while a zero eigenvalue of a symmetric quadratic matrix signals a flat quadratic direction.

---

## One Sentence to Remember

**Vectors describe directions → matrices transform them → rank measures surviving directions → eigenvalues and SVD reveal scaling → quadratic forms and Hessians reveal curvature → curvature determines convexity and minimizers.**
