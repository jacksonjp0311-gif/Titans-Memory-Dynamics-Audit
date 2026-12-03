# Diagnostic verification protocol v1.0.0

Frozen before local numerical evaluation, 2026-12-03. User-provided examples are known in advance; this is not preregistered discovery or a sealed benchmark.

Acceptance requires: exact rational reset and chunk examples; a reset positive control; central-difference agreement with the augmented Jacobian; sequential and frozen unrolls agree with their own direct loops including zero decay; column matrix sum agrees with outer-product sum for rectangular dimensions; a square-dimension control rejects misplaced left weights; endpoint index is preceding chunk at every token; quadratic roots match trace and determinant; full Jury conditions agree with eigenvalues away from the unit boundary on a deterministic grid; half-loss positive control is stable; a general switched pair has stable factors and unstable product. Numerical tolerances are declared in tests, not adjusted after measuring.

Failure stops delivery until either the claim or code is corrected. Tests verify the audit's toy mathematics, not original model performance. No stochastic training or external model calls occur during evaluation.
