# 7. Linear Algebra — Mental Map

## Key Takeaways

- **Vectors** describe directions; **bases** describe spaces using independent directions.
- **Matrices** transform vectors, while **rank and null spaces** tell us which directions survive or disappear.
- **Linear systems and projections** explain how to find exact or closest possible outputs.
- **Eigenvalues and SVD** reveal how matrices scale special directions.
- **Quadratic forms, gradients and Hessians** connect those matrix properties to curvature, convexity and minimizers.

---

## From Vectors to Transformations

**1. We start with a vector.** A vector is an ordered collection of numbers representing a point or direction. A scalar is simply one number.

**2. We combine vectors to construct new ones.** A **linear combination** scales and adds vectors. The collection of all combinations is their **span**: the space of directions they can reach.

**3. To describe a space efficiently, we remove redundancy.** Vectors are **linearly independent** when none can be constructed from the others. A **basis** is a set of independent vectors spanning the space, and the number of basis vectors is its **dimension**.

**4. Once we have vectors, we can transform them with a matrix.** A matrix represents a **linear transformation**: multiplying $Ax$ produces a linear combination of the columns of $A$. A linear transformation preserves addition and scalar multiplication; adding a bias, $Ax+b$, makes it **affine**.

**5. A matrix may preserve some directions and collapse others.** The **column space** contains every possible output $Ax$, and its **rank** counts independent output directions. The **null space** contains input vectors sent to zero. Together, rank and nullity account for all input dimensions.

**6. If a square matrix collapses a nonzero direction, it cannot be reversed.** Such a matrix is **singular**: it has no inverse and its **determinant** is zero. The determinant measures signed area or volume scaling, so zero means that the transformation has collapsed dimension.


<p align="center">
  <img src="assets/column_null_spaces.svg" width="88%" alt="Column and null spaces: surviving and lost directions">
</p>

## From Transformations to Solutions

**7. We can now ask whether a matrix can produce a specific target.** Solving $Ax=b$ means finding an input that transforms into $b$. An exact solution exists if and only if $b$ belongs to the column space. If the null space is nontrivial, an existing solution is not unique.

**8. If the target cannot be reached, we look for the closest one.** **Orthogonal projection** finds the nearest output inside the column space. This leads to **least squares**, where the optimal residual is perpendicular to that space:

```math
A^\top(b-A\hat x)=0
```

These are the **normal equations** in geometric form.


<p align="center">
  <img src="assets/orthogonal_projection.svg" width="88%" alt="Orthogonal projection onto a matrix column space">
</p>

## From Special Directions to Decompositions

**9. Instead of studying every input direction, we look for special ones.** An **eigenvector** is a nonzero vector that a square matrix maps onto the same line. Its **eigenvalue** indicates the scaling or reversal:

```math
Av=\lambda v
```

**10. These special directions can simplify a transformation.** If the matrix has enough independent eigenvectors to form a basis, it is **diagonalizable**: in that basis, it acts as independent scaling. Every real **symmetric matrix** has an orthonormal eigenvector basis, by the spectral theorem.


<p align="center">
  <img src="assets/eigenvector_direction.svg" width="88%" alt="Eigenvector and its scaled image under a transformation">
</p>

**11. But matrices are not always square or diagonalizable.** **Singular Value Decomposition (SVD)** works for every real matrix. It describes a transformation as a change of input coordinates, scaling along perpendicular directions, and reorientation of the output:

```math
A=U\Sigma V^\top
```


<p align="center">
  <img src="assets/svd-three-transformations.svg" width="88%" alt="SVD as coordinate change, independent scaling and output reorientation">
</p>

**12. Singular values bring us back to rank.** Each singular value measures stretching along a special direction; zero indicates a collapsed direction. The number of nonzero singular values equals the rank. Keeping only the largest gives an optimal **low-rank approximation** in the Frobenius or spectral norm.

## From Matrices to Curvature

**13. We can also use a matrix to define a scalar-valued function.** A **quadratic form** assigns a number to a vector:

```math
q(x)=x^\top Ax
```

Only the **symmetric part** of $A$ matters:

```math
S=\frac{A+A^\top}{2},
\qquad x^\top Ax=x^\top Sx
```

**14. The eigenvalues now tell us about the *shape* of the function.** In an orthonormal eigenvector basis, the quadratic form is a sum of squared coordinates weighted by the eigenvalues of $S$. Their **signs** determine definiteness:

- **All positive:** positive definite (PD), with upward curvature in every direction.
- **All nonnegative, with at least one zero:** positive semidefinite (PSD) but not PD, with flat directions.
- **Both positive and negative:** indefinite, with saddle-shaped geometry.


<p align="center">
  <img src="assets/quadratic-form-level-sets.svg" width="88%" alt="Contour plots of positive definite, indefinite and semidefinite quadratic forms">
</p>

**15. Curvature explains the minimizers of a homogeneous quadratic.** For $q(x)=x^\top Ax$ with symmetric $A$, **PD** means the function is strongly convex and has a **unique global minimum at zero**. **PSD but not PD** means it is convex but not strongly convex: every vector in the null space minimizes it, so there are infinitely many minimizers.


<p align="center">
  <img src="assets/eigenvalue-curvature.svg" width="88%" alt="Eigenvalues determine curvature along principal directions">
</p>

**16. To study more general quadratic functions, we introduce derivatives.** The **gradient** describes first-order change; the **Hessian** describes curvature. For a symmetric $A$:

```math
f(x)=\tfrac12x^\top Ax+b^\top x+c,
\qquad
\nabla f(x)=Ax+b,
\qquad
\nabla^2f(x)=A
```

The eigenvalues of the Hessian therefore determine whether this quadratic is strongly convex, merely convex, or nonconvex.

**17. Finally, flat directions explain why minimizers may not be unique.** If $A$ is **PD**, the general quadratic has exactly one minimizer. If $A$ is **PSD but not PD**, a minimizer exists only when $b$ belongs to the column space of $A$. In that case, every minimizer has the form $x^*+z$ for $z$ in the null space; otherwise, the objective is unbounded below.

---

## One Continuous Idea

**Vectors give us directions → independent vectors give us bases → matrices transform those directions → rank and null spaces reveal what is preserved or lost → projections solve approximation problems → eigenvalues and SVD reveal scaling → quadratic forms turn matrices into surfaces → Hessians and eigenvalue signs determine curvature, convexity and minimizers.**

The whole progression is about understanding **which directions exist, what a matrix does to them, and what those effects imply when the matrix defines a function**.
