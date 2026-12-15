# 7. Linear Algebra — Mental Map

## Key Takeaways

- Linear algebra studies **vectors, spaces, and transformations** between them.
- **Span, independence, basis and rank** describe how many independent directions exist.
- **Null spaces and singular values** reveal directions lost by a transformation.
- **Eigenvalues** explain how a transformation acts along special directions.
- For quadratic forms, **the eigenvalues of the symmetric part of the matrix determine definiteness**.
- **Definiteness and Hessians** connect matrix properties to convexity and uniqueness of minimizers.

---

## The Mental Map — From Vectors to Optimization

1. **A scalar** is a single number; **a vector** is an ordered collection of numbers representing a point or direction in a space.

2. **A linear combination** creates a vector by scaling and adding other vectors.

3. **The span** of vectors is the set of all directions and points that their linear combinations can reach.

4. **Linear independence** means that none of the vectors can be reconstructed from the others. Dependent vectors introduce redundancy.

5. **A basis** is a minimal set of independent vectors spanning a space. **Dimension** is the number of vectors in a basis.

6. **A matrix** is a rectangular array of numbers that represents a linear transformation. Multiplying $Ax$ combines the columns of $A$ using the coordinates of $x$.

7. **A linear transformation** preserves vector addition and scalar multiplication. Adding a bias, as in $Ax+b$, makes the transformation **affine**.

8. **The column space** contains every output $Ax$ the matrix can generate. **Rank** is the number of independent directions in that output space.

9. **The null space** contains the input directions that the matrix maps to zero. The **rank-nullity theorem** states that the number of surviving independent directions plus lost input directions equals the input dimension.

10. **A singular square matrix** is not invertible: it has dependent columns and a nontrivial null space. Its **determinant** is zero. The determinant measures signed area/volume scaling; zero means that some dimension is collapsed.

11. **Solving a linear system** $Ax=b$ means finding an input that produces $b$. An exact solution exists only when $b$ belongs to the column space of $A$.

12. **Orthogonal projection** finds the closest point in a subspace to a target outside it. In **least squares**, the optimal residual is perpendicular to the column space, producing the normal equations.

13. **An eigenvector** is a nonzero direction preserved up to scaling or reversal by a square matrix. Its **eigenvalue** describes that scaling.

14. **Eigendecomposition** expresses a transformation as independent scaling in an eigenvector basis. A square matrix is diagonalizable if and only if it has enough independent eigenvectors to form a basis.

15. **A real symmetric matrix** always has real eigenvalues and an orthonormal eigenvector basis. This is the **spectral theorem**.

16. **SVD** works for every real matrix, even rectangular ones. It separates a transformation into orthogonal changes of coordinates and scaling; its **singular values** measure stretching.

17. **The number of nonzero singular values equals the rank**. Keeping the largest singular values gives the best low-rank approximation in the Frobenius or spectral norm.

18. **A quadratic form** is a scalar function $q(x)=x^\top Ax$. It depends only on the **symmetric part** $S=(A+A^\top)/2$; the skew-symmetric part contributes nothing.

19. **The signs of the eigenvalues of the symmetric part determine the definiteness of the quadratic form.**

    > **C'est le signe des valeurs propres de la partie symétrique de la matrice qui détermine le caractère défini ou semi-défini de la forme quadratique.**

    Positive eigenvalues give positive curvature; negative eigenvalues give negative curvature; zero eigenvalues give flat directions.

20. **For a symmetric matrix**, all strictly positive eigenvalues mean **positive definite (PD)**; all nonnegative eigenvalues mean **positive semidefinite (PSD)**; both positive and negative eigenvalues mean **indefinite**.

21. **For $q(x)=x^\top Ax$ with symmetric $A$**, PD means a strongly convex function with a unique minimizer at zero. PSD but not PD means a convex, non-strongly-convex function with infinitely many minimizers: all vectors in $\ker(A)$.

22. **The gradient** describes first-order change; **the Hessian** describes second-order curvature. For a quadratic function $f(x)=\frac12 x^\top Ax+b^\top x+c$ with symmetric $A$, its Hessian is precisely $A$.

23. **For a general quadratic with symmetric PSD $A$**, a minimum exists if and only if $-b$ belongs to the column space of $A$. When a minimizer $x^*$ exists, all minimizers are $x^*+\ker(A)$. Otherwise, the function is unbounded below.

24. **The final connection:** Rank and null spaces describe directions that survive or disappear; eigenvalues and singular values describe how transformations act; quadratic forms and Hessians use those directions to explain **curvature, convexity, and uniqueness**.

---

## One Sentence to Remember

**Vectors describe directions → matrices transform them → rank measures surviving directions → eigenvalues and SVD reveal scaling → quadratic forms and Hessians reveal curvature → curvature determines convexity and minimizers.**
