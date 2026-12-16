# 13. Optimization — Mental Map

## Key Takeaways

- **Loss functions and regularization** define what a model should minimize.
- **Gradients and Taylor approximations** explain how to choose a local descent direction and update the parameters.
- **Stochastic gradients** make optimization scalable by trading exact gradient information for computational efficiency.
- **Convexity, strong convexity and smoothness** characterize the objective and explain when optimization converges and how fast.
- **Subgradients and proximal methods** extend optimization to non-differentiable objectives.
- **Momentum, adaptive optimizers and second-order methods** improve how optimization steps are constructed.
- **Lagrange multipliers and KKT conditions** extend optimality conditions to constrained problems.

---

## From Learning Problems to Objectives

**1. We start by defining what the model should learn.** A **loss function** measures the error of a prediction on an individual example. Averaging the losses over the dataset gives the **empirical risk**, which we seek to minimize:

```math
\hat R_n(\theta)=\frac{1}{n}\sum_{i=1}^{n}\ell(f_\theta(x_i),y_i)
```

**2. Different learning problems require different notions of error.** MSE penalizes large regression errors quadratically, MAE penalizes them linearly, and cross-entropy penalizes low predicted probability assigned to the correct class. The choice of loss also determines the geometry of the resulting objective.

**3. Minimizing prediction error alone is not always enough.** We introduce **regularization** to discourage undesirable model complexity or encourage specific parameter structures:

```math
J(\theta)=\hat R_n(\theta)+\lambda\Omega(\theta)
```

**L1** encourages sparsity, **L2** shrinks parameters, and **Elastic Net** combines both. Regularization changes the objective and consequently the location and sometimes the geometry of its minimizer.

## From Objectives to Descent Directions

**4. Once the objective is defined, we need to understand how it changes.** Partial derivatives describe changes along individual coordinates. The **gradient** collects them into a vector. The chain rule and Jacobian allow us to propagate derivatives through composed and vector-valued functions.

**5. We can now determine the best local direction in which to move.** For any unit vector $u$, the **directional derivative** is:

```math
D_uJ(\theta)=\nabla J(\theta)^\top u
=\|\nabla J(\theta)\|_2\cos\phi
```

When the gradient is nonzero, this expression is maximized when $u$ points in the gradient direction and minimized when it points in the opposite direction. Therefore, under the Euclidean norm, the negative gradient gives the direction of steepest local decrease.

**6. To turn this direction into a parameter update, we approximate the objective locally.** The **first-order Taylor approximation** describes the objective near the current point:

```math
J(\theta+\Delta)\approx J(\theta)+\nabla J(\theta)^\top\Delta
```

Since the negative gradient is the direction of steepest local decrease, choosing $\Delta=-\eta\nabla J(\theta)$ leads to **gradient descent**:

```math
\theta_{t+1}=\theta_t-\eta\nabla J(\theta_t)
```

The learning rate $\eta$ controls how far we move in that direction.

## From Exact Gradients to Stochastic Optimization

**7. Computing the exact gradient becomes expensive when the dataset is large.** Full-batch gradient descent computes the gradient from all training examples at every iteration.

**8. Instead, we can estimate the gradient using a randomly sampled example.** **Stochastic Gradient Descent (SGD)** replaces the full gradient with a stochastic estimate $g_t$:

```math
\theta_{t+1}=\theta_t-\eta_t g_t,
\qquad
\mathbb E[g_t\mid\theta_t]=\nabla J(\theta_t)
```

Under uniform independent sampling, the estimate is **unbiased**: its conditional expected value equals the full gradient. Individual estimates can nevertheless deviate from it, introducing variance into the updates.

**9. To reduce this variance while maintaining computational efficiency, we average several examples.** **Mini-batch SGD** provides a compromise between the cost of computing the full gradient and the noise of using a single example. Increasing batch size generally reduces gradient-estimation variance.

## From Local Descent to Optimization Guarantees

**10. Finding a point with zero gradient does not necessarily mean finding a minimum.** At a differentiable unconstrained interior minimum, $\nabla J(\theta^*)=0$. However, a stationary point can also be a maximum or a saddle point. The **Hessian** reveals local curvature:

- Positive definite Hessian at a stationary point: strict local minimum.
- Negative definite Hessian: strict local maximum.
- Indefinite Hessian: saddle point.
- Singular semidefinite Hessian: the second-order test may be inconclusive.

**11. To know when local optimality implies global optimality, we introduce convexity.** A **convex function** lies below or on every chord connecting two points on its graph (the convexity inequality, also expressed through Jensen's inequality):

```math
J((1-\alpha)x+\alpha y)
\leq (1-\alpha)J(x)+\alpha J(y),
\qquad \alpha\in[0,1]
```

Every local minimum of a convex function is global; for a differentiable convex function, a zero gradient is sufficient for global optimality.

**12. To guarantee more than convexity, we introduce strong convexity.** A differentiable $\mu$-strongly convex objective lies above its first-order approximation by at least a quadratic term:

```math
J(y)\geq J(x)+\nabla J(x)^\top(y-x)
+\frac{\mu}{2}\|y-x\|_2^2,\qquad \mu>0
```

Strong convexity imposes a minimum amount of curvature, guarantees uniqueness of the minimizer if it exists, and enables stronger convergence guarantees.

## From Curvature to Convergence

**13. Knowing the direction of descent is not enough: we must also control the step size.** An objective has an **$L$-Lipschitz gradient** (or is $L$-smooth) when its gradient cannot change arbitrarily fast:

```math
\|\nabla J(y)-\nabla J(x)\|_2\leq L\|y-x\|_2
```

For a twice continuously differentiable objective on a convex domain, a uniform bound $\|\nabla^2J(\theta)\|_2\leq L$ provides such a smoothness constant. Smoothness controls the local error of first-order approximations.

**14. Smoothness allows us to guarantee that a sufficiently small gradient step decreases the objective.** The **descent lemma** gives an upper bound on the next objective value:

```math
J(y)\leq J(x)+\nabla J(x)^\top(y-x)
+\frac{L}{2}\|y-x\|_2^2
```

Applying a gradient descent update with $0<\eta\leq 1/L$ yields:

```math
J(\theta_{t+1})\leq J(\theta_t)
-\frac{\eta}{2}\|\nabla J(\theta_t)\|_2^2
```

Smoothness is not necessary for optimization to work, but it provides a theoretical basis for choosing stable learning rates and proving convergence.

**15. Convexity and smoothness together explain how fast gradient descent converges.** For deterministic gradient descent with $\eta=1/L$, an existing minimizer and a convex $L$-smooth objective, the objective gap decreases at a rate of $O(1/t)$. If the objective is also $\mu$-strongly convex, the gap decreases geometrically:

```math
J(\theta_t)-J(\theta^*)
\leq \left(1-\frac{\mu}{L}\right)^t
\bigl(J(\theta_0)-J(\theta^*)\bigr)
```

The **condition number** $\kappa=L/\mu$ describes the imbalance in curvature. Large condition numbers can cause slow progress and zigzagging in narrow valleys.

## From Smooth to Non-Smooth Optimization

**16. Not every useful objective has a gradient everywhere.** The L1 penalty is a common example. For a convex function, a **subgradient** generalizes the gradient through a supporting hyperplane:

```math
s\in\partial J(x)
\iff J(y)\geq J(x)+s^\top(y-x)
\quad\text{for all }y
```

A convex objective is minimized at $x^*$ if and only if $0\in\partial J(x^*)$. Subgradient methods use these generalized directions, although an individual subgradient step need not decrease the objective.

**17. When only part of the objective is non-smooth, we can exploit its structure.** For a composite objective $J=f+g$, with $f$ smooth and $g$ convex and potentially non-differentiable, **proximal gradient descent** combines a gradient step on $f$ with the proximal operator of $g$:

```math
v_t=\theta_t-\eta\nabla f(\theta_t),
\qquad
\theta_{t+1}=\operatorname{prox}_{\eta g}(v_t)
```

```math
\operatorname{prox}_{\eta g}(v)
=\arg\min_w\left(g(w)+\frac{1}{2\eta}\|w-v\|_2^2\right)
```

For L1 regularization, the proximal operator becomes **soft-thresholding**, shrinking coordinates towards zero and setting sufficiently small ones exactly to zero.

## From Basic Gradient Descent to Better Steps

**18. Ordinary gradient descent uses only the current gradient, but previous gradients can also provide information.** **Momentum** accumulates directions over successive iterations, helping maintain progress along consistent directions and reducing oscillations:

```math
v_t=\beta v_{t-1}+\nabla J(\theta_t),
\qquad
\theta_{t+1}=\theta_t-\eta v_t
```

**19. Different parameter directions may also require different step sizes.** **Adaptive optimizers** rescale updates coordinate by coordinate using gradient statistics. AdaGrad accumulates squared gradients, RMSProp uses an exponential moving average of squared gradients, and Adam combines first- and second-moment estimates of the gradients, with bias correction.

These methods modify the optimization dynamics without necessarily changing the objective itself.

## From First-Order to Second-Order Optimization

**20. Instead of approximating the objective with a plane, we can approximate it with a quadratic surface.** The **second-order Taylor approximation** introduces the Hessian $H(\theta)=\nabla^2J(\theta)$:

```math
J(\theta+\Delta)\approx J(\theta)
+\nabla J(\theta)^\top\Delta
+\frac12\Delta^\top H(\theta)\Delta
```

Minimizing this quadratic approximation when the Hessian is positive definite leads to **Newton's method**:

```math
\theta_{t+1}=\theta_t-H(\theta_t)^{-1}\nabla J(\theta_t)
```

The inverse Hessian rescales the gradient according to curvature: directions with high positive curvature receive smaller steps in the Hessian's eigenbasis. Newton's method can converge very rapidly near a nondegenerate minimum, but computing and solving systems with the Hessian is expensive. Damping, line search and quasi-Newton methods such as BFGS and L-BFGS help address these limitations.

## From Unconstrained to Constrained Optimization

**21. Sometimes, the parameters cannot move freely throughout the optimization space.** We introduce a **feasible set** defined by equality and inequality constraints:

```math
\min_\theta J(\theta)
\quad\text{subject to}\quad
g_i(\theta)\leq 0,\qquad h_j(\theta)=0
```

The unconstrained minimizer may lie outside this set, so we must find the best feasible point instead.

**22. To account for these constraints, we construct the Lagrangian.** Each constraint is associated with a multiplier:

```math
\mathcal L(\theta,\lambda,\nu)
=J(\theta)+\sum_i\lambda_i g_i(\theta)
+\sum_j\nu_j h_j(\theta)
```

Geometrically, at a regular constrained optimum, the objective gradient can be balanced by the gradients of the constraints. Multipliers also describe the local sensitivity of the optimal objective value to constraint bounds, under suitable regularity assumptions.

**23. Finally, the KKT conditions tell us what optimality looks like when constraints are present.**

```math
\begin{aligned}
\nabla_\theta\mathcal L(\theta^*,\lambda^*,\nu^*)&=0
&&\text{(stationarity)}\\
g_i(\theta^*)&\leq 0,\quad h_j(\theta^*)=0
&&\text{(primal feasibility)}\\
\lambda_i^*&\geq 0
&&\text{(dual feasibility)}\\
\lambda_i^*g_i(\theta^*)&=0
&&\text{(complementary slackness)}
\end{aligned}
```

An inactive inequality constraint has a zero multiplier; an active one may have a positive multiplier. At the optimum, the objective and constraint gradients balance.

KKT conditions are necessary under appropriate constraint qualifications and sufficient for global optimality in convex problems with affine equality constraints. They are not an optimization algorithm themselves: SQP, interior-point, active-set and primal-dual methods are among the algorithms that search for points satisfying these conditions.

---

## One Continuous Idea

**Loss functions define prediction errors → empirical risk and regularization define the objective → gradients identify local descent directions → Taylor approximations justify parameter updates → stochastic gradients make updates scalable → convexity and smoothness explain optimality and convergence → subgradients and proximal operators handle non-smooth objectives → momentum and adaptive optimizers improve first-order steps → Hessians incorporate curvature → Lagrange multipliers and KKT conditions extend optimality to constrained spaces.**

The whole progression is about understanding **what we optimize, which direction to move, how far to move, what guarantees we have of reaching a solution, and how the structure of the objective changes the optimization method.**

Optimization explains how to minimize the chosen training objective. Statistical Learning Theory addresses the next question: **when does minimizing that objective lead to good predictions on unseen data?**
