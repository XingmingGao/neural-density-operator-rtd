# Theory proof audit

Date: 2026-07-30

Status: **PASS**

## Scope

The audit covers every formal theoretical result in
`paper/manuscript_density_operator_english_method_tmm_revised_p0_p1_updated.tex`
and checks its correspondence with the archived MATLAB implementation.

## 1. Discrete Poisson-Newton sensitivity lemma

- Code mapping: `D1 = A*u - q^2*NX + q^2*n + Dwx`,
  `D2 = A - diag(q^2/(K_B*T)*n)`, followed by
  `u_next = u - alpha*D2^{-1}*D1`.
- The sign of the matrix perturbation was checked explicitly:
  `B(n)-B(n_hat) = beta*Diag(n_hat-n)`.
- Subtracting the two Newton systems gives the exact resolvent identity in
  the manuscript. No linearization or omitted higher-order term is used.
- The induced-norm bound follows from submultiplicativity and
  `||Diag(d)||_p = ||d||_inf` for `p = 1, 2, inf`.
- Boundary entries cancel because both branches retain identical Dirichlet
  values.
- Negative definiteness of the Poisson matrix follows from its weighted
  discrete Dirichlet energy. Nonnegative density guarantees invertibility of
  `B(n)`; otherwise invertibility is stated as an assumption.
- Archived-data check: 300 state-model pairs, maximum resolvent-identity
  relative residual `6.303e-12`, maximum stored-potential reconstruction
  residual `4.426e-12`, and maximum observed-error/bound ratio `0.652359`.

Verdict: the identity and bound are algebraically correct and match the code.

## 2. Conditional learned-map perturbation proposition

- The exact fixed point, contraction set, contraction constant, uniform
  perturbation bound, and trajectory-retention condition are stated.
- The recurrence `e_(j+1) <= rho*e_j + epsilon` follows directly from the
  triangle inequality.
- The base case uses the empty geometric sum, defined as zero.
- The induction step and finite geometric-series evaluation are correct for
  every integer `k >= 0`.
- The fixed-point bias proof uses the learned fixed-point identity separately;
  it does not assume that a small residual creates a fixed point.
- Division by `1-rho` is valid because `0 <= rho < 1`.

Verdict: both finite-step and fixed-point-bias bounds are correct under the
stated local assumptions.

## 3. Residual-to-physical-error corollary

- The proof inserts both `T_tilde(U)` and `T(U)` into `U-U_star`.
- The three resulting terms are respectively the learned residual, the local
  learned-map perturbation, and the exact-map contraction term.
- Rearrangement is valid only because `rho < 1`, which is inherited explicitly.
- The first inequality is state-dependent; the second uses the uniform
  perturbation bound.
- The implementation divides the infinity norm by the positive constant
  `q_e`. This norm scaling does not change the proof.

Verdict: the a posteriori estimate is correct, but it is not numerically
certified until a valid local contraction margin is available.

## 4. Jacobian sufficient condition

- The state set is required to be convex and the exact map continuously
  differentiable on an open containing set.
- Convexity keeps the line segment between two states inside the set.
- Componentwise fundamental calculus gives the integral representation of the
  map difference.
- The induced Jacobian norm bound passes through the integral and yields the
  Lipschitz/contraction inequality.
- Archived secant ratios sample only trajectory directions and are not upper
  bounds on the full Jacobian norm.
- Among 1582 same-damping pairs from 143 converged trajectories, 1581 ratios
  are below one, but one early-transient ratio is `1.109972`. This rules out a
  contraction constant below one on a set containing that pair.

Verdict: the sufficient condition is correct; the current data do not establish
that its hypothesis holds uniformly.

## 5. Learned-burst and exact-correction proposition

- The burst map and validation map are distinct, allowing their damping factors
  to differ.
- The exact fixed point and all burst states are required to remain in the
  stated set.
- Repeated application of the inexact recurrence gives the burst endpoint
  bound.
- The exact validation-map inequality multiplies both accumulated terms by
  `kappa`.
- For the defect-corrected strategy, the learned map and its error bound are
  explicitly anchor-conditioned.
- For the continuation strategy, burst damping is `0.5` and validation damping
  is `1.0`; the two-map formulation matches this code.
- A physical fixed point is common to every damping because its Newton
  correction is zero.
- The theorem covers an accepted candidate. Rejected candidates follow the
  conventional base branch and are not silently included in the bound.

Verdict: the hybrid-cycle bound is correct under its stated state-retention,
perturbation, and Lipschitz assumptions.

## Claim safeguards

- No global contraction is claimed.
- No Jacobian spectral radius is inferred from directional secants.
- A small learned residual is not described as proof of sequence convergence
  or physical endpoint accuracy.
- Conventional residual improvement is not described as proof of physical
  error reduction without the contraction assumptions.
- Numerical checks validate implementation consistency; they are not presented
  as substitutes for proofs.

## Overall conclusion

All five formal results have complete proofs. No sign error, missing
higher-order term, invalid division, unstated global claim, or mismatch with the
archived damping/update order was found after revision. The remaining
uncertainty is empirical rather than algebraic: a uniform contraction margin
has not been certified for the sampled state region.
