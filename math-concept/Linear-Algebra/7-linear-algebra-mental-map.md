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

    **Example:** $x=(2,-1)$ is a vector in $\mathbb{R}^2$; the number $3$ is a scalar.

2. **A linear combination** creates a vector by scaling and adding other vectors.

    **Formula:** $x=\alpha v_1+\beta v_2$. The coefficients tell us how much of each vector contributes.

3. **The span** of vectors is the set of all directions and points that their linear combinations can reach.

    **Example:** All multiples of $(1,0)$ span the horizontal axis; two independent vectors in $\mathbb{R}^2$ span the entire plane.

4. **Linear independence** means that none of the vectors can be reconstructed from the others. Dependent vectors introduce redundancy.

    **Test:** The vectors are independent if $\alpha_1v_1+\cdots+\alpha_kv_k=0$ forces every coefficient to be zero.

5. **A basis** is a minimal set of independent vectors spanning a space. **Dimension** is the number of vectors in a basis.

    **Example:** $(1,0)$ and $(0,1)$ form a basis for $\mathbb{R}^2$, which has dimension 2.

6. **A matrix** is a rectangular array of numbers that represents a linear transformation. Multiplying $Ax$ combines the columns of $A$ using the coordinates of $x$.

    **Formula:** $Ax=x_1a_1+\cdots+x_na_n$, where $a_i$ are the columns of $A$.

7. **A linear transformation** preserves vector addition and scalar multiplication. Adding a bias, as in $Ax+b$, makes the transformation **affine**.

    **Property:** $A(\alpha x+\beta y)=\alpha Ax+\beta Ay$. The bias in $Ax+b$ breaks this property unless $b=0$.

8. **The column space** contains every output $Ax$ the matrix can generate. **Rank** is the number of independent directions in that output space.

    **Formula:** $\operatorname{rank}(A)=\dim(\operatorname{Col}(A))$. Dependent columns do not add new output directions.

9. **The null space** contains the input directions that the matrix maps to zero. The **rank-nullity theorem** states that the number of surviving independent directions plus lost input directions equals the input dimension.

    **Formula:** $\operatorname{rank}(A)+\dim(\ker A)=n$ for $A\in\mathbb{R}^{m\times n}$.

10. **A singular square matrix** is not invertible: it has dependent columns and a nontrivial null space. Its **determinant** is zero. The determinant measures signed area/volume scaling; zero means that some dimension is collapsed.

    **Example:** $\begin{bmatrix}1&2\\2&4\end{bmatrix}$ has determinant zero: its second column is twice its first.

11. **Solving a linear system** $Ax=b$ means finding an input that produces $b$. An exact solution exists only when $b$ belongs to the column space of $A$.

    **Useful distinction:** If an exact solution exists, a trivial null space makes it unique; otherwise, adding a null-space vector produces another solution.

12. **Orthogonal projection** finds the closest point in a subspace to a target outside it. In **least squares**, the optimal residual is perpendicular to the column space, producing the normal equations.

    **Formula:** The residual $r=b-A\hat x$ satisfies $A^\top r=0$, giving $A^\top A\hat x=A^\top b$.

13. **An eigenvector** is a nonzero direction preserved up to scaling or reversal by a square matrix. Its **eigenvalue** describes that scaling.

    **Formula:** $Av=\lambda v$ for $v\ne0$. For $\lambda<0$, the transformed vector points in the opposite direction.

14. **Eigendecomposition** expresses a transformation as independent scaling in an eigenvector basis. A square matrix is diagonalizable if and only if it has enough independent eigenvectors to form a basis.

    **Formula:** $A=V\Lambda V^{-1}$. Diagonalization requires $n$ linearly independent eigenvectors for an $n\times n$ matrix.

15. **A real symmetric matrix** always has real eigenvalues and an orthonormal eigenvector basis. This is the **spectral theorem**.

    **Formula:** $A=Q\Lambda Q^\top$ with $Q^\top Q=I$. Symmetry guarantees orthogonal eigenvector directions.

16. **SVD** works for every real matrix, even rectangular ones. It separates a transformation into orthogonal changes of coordinates and scaling; its **singular values** measure stretching.

    **Formula:** $A=U\Sigma V^\top$. $V^\top$ changes input coordinates, $\Sigma$ scales, and $U$ sets output directions.

17. **The number of nonzero singular values equals the rank**. Keeping the largest singular values gives the best low-rank approximation in the Frobenius or spectral norm.

    **Formula:** $\operatorname{rank}(A)=\#\{i:\sigma_i>0\}$. A truncated SVD keeps only the largest $k$ singular values.

18. **A quadratic form** is a scalar function $q(x)=x^\top Ax$. It depends only on the **symmetric part** $S=(A+A^\top)/2$; the skew-symmetric part contributes nothing.

    **Why:** For $K=(A-A^\top)/2$, we have $x^\top Kx=0$, hence $x^\top Ax=x^\top Sx$.

19. **The signs of the eigenvalues of the symmetric part determine the definiteness of the quadratic form.**

    **Reason:** With $S=Q\Lambda Q^\top$ and $z=Q^\top x$, the form becomes $x^\top Sx=\sum_i\lambda_i z_i^2$.

    Positive eigenvalues give positive curvature; negative eigenvalues give negative curvature; zero eigenvalues give flat directions.

20. **For a symmetric matrix**, all strictly positive eigenvalues mean **positive definite (PD)**; all nonnegative eigenvalues mean **positive semidefinite (PSD)**; both positive and negative eigenvalues mean **indefinite**.

    **Example:** $\operatorname{diag}(2,0)$ is PSD but not PD; $\operatorname{diag}(2,-1)$ is indefinite.

21. **For $q(x)=x^\top Ax$ with symmetric $A$**, PD means a strongly convex function with a unique minimizer at zero. PSD but not PD means a convex, non-strongly-convex function with infinitely many minimizers: all vectors in $\ker(A)$.

    **Why:** Zero eigenvalues produce nonzero vectors in $\ker(A)$ for which $q(x)=0$. PD has no such directions.

22. **The gradient** describes first-order change; **the Hessian** describes second-order curvature. For a quadratic function $f(x)=\frac12 x^\top Ax+b^\top x+c$ with symmetric $A$, its Hessian is precisely $A$.

    **Formulas:** $\nabla f(x)=Ax+b$ and $\nabla^2f(x)=A$. A PSD Hessian gives a convex quadratic; a PD Hessian gives strong convexity.

23. **For a general quadratic with symmetric PSD $A$**, a minimum exists if and only if $-b$ belongs to the column space of $A$. When a minimizer $x^*$ exists, all minimizers are $x^*+\ker(A)$. Otherwise, the function is unbounded below.

    **Condition:** A minimizer must solve $Ax^*=-b$. If $A$ is PSD and this is solvable, every $x^*+z$ with $z\in\ker(A)$ is also optimal.

24. **The final connection:** Rank and null spaces describe directions that survive or disappear; eigenvalues and singular values describe how transformations act; quadratic forms and Hessians use those directions to explain **curvature, convexity, and uniqueness**.

    **Recall:** The same lost directions that appear in a null space become zero singular values—and, for symmetric quadratic forms, zero eigenvalues create flat curvature.

---

## One Sentence to Remember

**Vectors describe directions → matrices transform them → rank measures surviving directions → eigenvalues and SVD reveal scaling → quadratic forms and Hessians reveal curvature → curvature determines convexity and minimizers.**
