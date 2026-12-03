# Independent Mathematical Audit of Google's Titans

**James Paul Jackson**  
**v1.1.0 | 3 December 2026**  
Constructive stability of sequential and chunk-frozen memory updates. Independent, AI-assisted research; no institutional affiliation or peer-review claim.

## Abstract

The final NeurIPS 2025 Titans paper is canonical for this update. We derive exact scalar quadratic chunk-end maps with and without momentum, distinguish stability from contraction in a specified norm, and give conservative multidimensional safeguards. Frozen gradients are intentional, explicitly recognized by the final paper and newer author work. An incorrect printed sequential equality does not invalidate that approximation. We provide exact rational tests, numerical simulations and a common-norm certificate for a synthetic family. No instability or inefficiency of trained Titans models is established, and no novelty in general stability theory is claimed. The original v1.0.0 archive is preserved byte-for-byte; its preprint expressivity criticism is classified as historical.

## 1. Canonical source and successor research

The canonical source is the final NeurIPS paper [1], Section 2.2. Its prose explicitly replaces sequential gradients with gradients evaluated at the preceding chunk endpoint. The displayed equality and endpoint index nevertheless need correction. Equation 4's matrix dimensions and differentiation conventions also need repair. Preprint [2] remains a historical comparison; its Theorem 4.1 has no counterpart found in the final proceedings. Removal is an observed version difference, not evidence of its authors' reason.

MIRAS [3], Section 5.4, explicitly describes evaluating gradients at the previous chunk's state. Toaster [4], Section 2 and Appendices G.4/G.8, calls the Titans gradients stale and discusses their chunk-size tradeoff. Its schematic chunk equation is not the exact Titans update: it notes Titans' additional momentum and per-token decay. Titans Revisited [5] is independent reimplementation research discussing reproducibility ambiguities, not an author erratum. Newer author work therefore recognizes stale gradients; staleness itself is not an undisclosed algebraic error.

Our analysis concerns stated recurrences with exogenous inputs/gates and synthetic losses. Stability, boundedness, loss descent, memory retention, approximation error and throughput are distinct properties. A memory meant to retain information need not contract every direction. No original training, end-to-end benchmark reproduction, author correspondence or external peer review occurred.

## 2. Independent recheck of v1.0.0

### 2.1 State reset

Vectorize weights m and momentum s. For a=1-alpha, gradient g, Hessian H and scalar input-only gates, differentiating both updates gives

```text
s+ = eta s - theta g(m);  m+ = a m + s+
J = [[a I-theta H, eta I],[-theta H, eta I]].          (1)
```

A C1 map on a connected open domain is independent of every old state exactly when it is constant, equivalently its Jacobian vanishes everywhere. Necessity follows by differentiation; sufficiency by integrating along paths. Equation 1 vanishes precisely when eta=0, a=0 and theta H=0 everywhere: the right and bottom-left blocks vanish first, then subtracting the bottom-left from the upper-left forces a=0. Visible-weight cancellation alone need not reset momentum. Restricted reachable-state subsets are a separate question.

For loss m^2, alpha=1, eta=0, theta=1/4 gives m+=s+=-m/2, preserving distinctions between old weights. Direct retention disappears, but whole-state erasure does not follow. A valid functional reset sets a history-independent baseline m_ref and s=0, discards pending stale gradients and caches within scope, then computes fresh gradients at that baseline. This is not forensic secure deletion.

For state-dependent gates and z=(m,s), additional derivatives are

```text
Ds+ = eta[0,I]-theta H[I,0]
      +s(grad_z eta)^T-g(grad_z theta)^T
Dm+ = a[I,0]-m(grad_z alpha)^T+Ds+.                   (2)
```

State-dependent keys, values and inputs add their own chain-rule terms. Equation 1 is conditional, not a full-network Jacobian.

### 2.2 Sequential and frozen unrolls

Let P(u,v) be the product of a_j for j=u,...,v, with empty product one. Without momentum, induction yields

```text
m_t = P(1,t)m_0
      -sum_{i=1}^t theta_i P(i+1,t) grad ell_i(m_{i-1}). (3)
```

Multiply the preceding expansion by a_t and append the last gradient to prove it. The separate frozen trajectory n uses grad ell_i(n_{c(i)}), where c(i)=b floor((i-1)/b) for one-based tokens. Every summand requires its own c(i), not one final endpoint for the whole history. Products remain defined with a_j=0; beta_t/beta_i is undefined if beta_i=0. The printed t-mod(t,b) yields b at t=b despite the stated first-chunk endpoint zero.

With momentum, direct substitution gives

```text
s_t = (product_{j=1}^t eta_j)s_0
      -sum_{i=1}^t theta_i(product_{j=i+1}^t eta_j)g_i
m_t = P(1,t)m_0+sum_{k=1}^t P(k+1,t)s_k.              (4)
```

Use sequential g_i or frozen g_i consistently. Parallel scanning of frozen innovations is exact for that algorithm, not a proof of equivalence to sequential gradients. The known loss (m-1)^2, m_0=0, theta=1/4, a=1 gives sequential endpoint 3/4 after two updates and frozen endpoint 1.

For column-oriented K in R^(d_k by b), V in R^(d_v by b), W in R^(d_v by d_k), loss norm(Wk_i-v_i)^2 and weights w_i=theta_i P(i+1,b), differentiation gives

```text
grad ell_i(W)=2(Wk_i-v_i)k_i^T
sum_i w_i grad ell_i(W_0)
   =2(W_0 K-V)diag(w)K^T.                            (5)
```

Expanding the product columnwise proves Equation 5. Example weights belong on the right of the residual; left multiplication is generally invalid, and is wrong even when dimensions coincide. The derivative uses k_i^T, not x_i^T unless equal. Half squared loss removes factor two, mean squared loss over d_v outputs uses 2/d_v, and theta must be rescaled consistently. Nonlinear MLPs require parameter Jacobians rather than this same linear formula.

### 2.3 Sequential quadratic stability

Set ell(m)=h m^2/2, q=theta h. For constant a,eta,q the full state transition is

```text
A=[[a-q,eta],[-q,eta]]
T=a-q+eta; D=a eta
p(lambda)=lambda^2-T lambda+D.                       (6)
```

Its roots lie strictly inside the unit disk exactly when

```text
1-T+D>0; 1+T+D>0; 1-D>0.                            (7)
```

Proof: substitute lambda=(1+z)/(1-z), mapping the disk to the left half-plane. The resulting polynomial is (1+T+D)z^2+2(1-D)z+(1-T+D). A real quadratic with positive leading coefficient is left-half-plane stable exactly when the remaining coefficients are positive, by root sum/product. Necessity follows also from p(1)>0, p(-1)>0 and D<1 for disk roots. Thus the strict boundaries are excluded. Substitution gives

```text
(1-a)(1-eta)+q>0
(1+a)(1+eta)-q>0
1-a eta>0.                                          (8)
```

For positive interior gates only the middle condition is nonautomatic. At alpha=.9, eta=.5, theta=.9, h=2 the eigenvalues are approximately -1.1567764363 and -0.0432235637. At h=1 with the same theta the subsystem is stable. This independently confirms the old derivation and its normalization caveat. The original tests remain included.

### 2.4 Historical expressivity scope

The old expressivity discussion is historical. A fixed-depth, log-precision single-pass Transformer upper bound is not a bound on arbitrary autoregressive computation with intermediate tokens. A strict TC^0 versus NC^1 comparison requires its separation hypothesis and a matched resource/precision model. Finite-precision parity restrictions in selected recurrent families cannot prove a TC^0 separation, since parity is in TC^0. We neither construct the complete requisite Titans simulation nor disprove one. The original v1.0.0 archive retains the detailed comparison; it is not promoted to a current final-paper defect.

## 3. Exact scalar chunk dynamics without momentum

### 3.1 Assumptions and exact maps

Assume integer b>=1, fixed scalar retention 0<=a<=1, nonnegative theta, and a fixed loss ell(m)=h(m-r)^2/2 with h>=0. Inputs, target r and gates are independent of the entering state. Set q=theta h and first eta=0. Differences of two trajectories with identical forcing remove the affine target term. Stability of those differences need not mean convergence to the unregularized minimizer r.

Sequential gradients give m_j=(a-q)m_{j-1}+qr. Frozen gradients give n_j=a n_{j-1}-q(n_0-r) throughout the chunk. Define the division-free sum L_b(a)=sum_{k=0}^{b-1}a^k. Iteration gives

```text
sequential: delta m_b=(a-q)^b delta m_0
frozen: delta n_b=R_b delta n_0
R_b=a^b-q L_b(a).                                   (9)
```

Proof: sequential substitution multiplies the difference by a-q at each step. In the frozen recurrence, the constant gradient contributes -q a^(b-j)delta n_0 at step j; summing gives L_b. The full affine maps add qr sum_{k=0}^{b-1}(a-q)^k and qr L_b(a), respectively. When defined, both repeated maps have fixed weight m*=qr/(1-a+q), but different transients and stability regions.

### 3.2 Exact contraction condition

Because L_b(a)>0 on [0,1], the scalar frozen map is strictly contractive exactly when

```text
abs(a^b-q L_b(a))<1
(a^b-1)/L_b(a)<q<(a^b+1)/L_b(a).                    (10)
```

Proof: solve -1<R_b<1. For repeated identical chunks this is also necessary and sufficient asymptotic stability of differences. Sequential stability is abs(a-q)<1, or a-1<q<a+1, independent of b. Raising a scalar to a positive integer power does not change this criterion.

For 0<=a<1 and q>=0 the lower inequality in Equation 10 is automatic; the upper threshold is (1-a)(1+a^b)/(1-a^b). For a=1 the exact condition is 0<q<2/b. Thus squared loss, h=2, requires theta<1/b at a=1; half squared loss, h=1, requires theta<2/b. At b=1 both algorithms coincide and the upper threshold is 1+a.

### 3.3 Boundaries, zero retention and chunk length

At the upper threshold R_b=-1, differences alternate without decay. At the lower threshold R_b=1, differences persist. If a=1,q=0 the map is identity; if a<1,q=0 decay contracts without learning. At a=0, L_b=1 and R_b=-q for all b: full per-token weight decay does not eliminate the stored chunk-baseline gradient path. These finite sums avoid all zero-product division issues.

For 0<a<1 the upper threshold decreases with b toward 1-a. Indeed a^b decreases, and (1+x)/(1-x) increases in x. At a=0 the threshold is constantly one; at a=1 it is 2/b. This is a statement about this mathematical setting, not a general law of perplexity or runtime.

For a=1,q=3/4,b=4, the sequential multiplier is 1/256 while frozen is -2. Changing q to 1/4 makes the frozen multiplier zero. More generally choose q=(a^b-R_target)/L_b(a) when nonnegative and abs(R_target)<1. This is a constructive step safeguard, not a trained-model patch.

At a=1, frozen 1-bq is the first-order Taylor approximation to sequential (1-q)^b. For 0<=q<=1 the difference is at most b(b-1)q^2/2 by Taylor's theorem; for b=1 it is zero. Two stable algorithms can still have different transients.

## 4. Exact scalar chunk dynamics with momentum

### 4.1 Finite-sum map

Retain momentum at chunk boundaries. Assume constant a,eta,q inside a chunk, with 0<=a,eta<=1 and q>=0. For homogeneous differences frozen gradients use entering m_0 throughout:

```text
s_j=eta s_{j-1}-q m_0; m_j=a m_{j-1}+s_j
G_j=sum_{k=0}^{j-1}eta^k
C_b=sum_{j=1}^b a^(b-j)eta^j
D_b=sum_{j=1}^b a^(b-j)G_j.                          (11)
```

Repeated substitution gives s_j=eta^j s_0-q G_j m_0. Inserting this into the weight expansion proves

```text
[m_b;s_b]=B_b[m_0;s_0]
B_b=[[a^b-q D_b,C_b],[-q G_b,eta^b]].                 (12)
```

For nonzero target add qr[D_b;G_b]. The difference map is unchanged. Sequential gradients instead give A^b. At b=1, C_1=eta and D_1=G_1=1, recovering A. Finite sums cover a=eta, a=0, eta=0 and eta=1 without singular geometric quotients.

### 4.2 Stability versus contraction in a norm

Let E_b=C_b G_b-D_b eta^b. Expanding trace and determinant gives

```text
T_b=a^b+eta^b-q D_b
Delta_b=a^b eta^b+q E_b.                             (13)
```

Equation 7 applied to T_b,Delta_b is necessary and sufficient for Schur stability of repeated identical frozen chunks. It is generally different from Equation 8. A Schur matrix can expand Euclidean norm transiently: immediate Euclidean contraction requires norm(B_b,2)<1. A specified quadratic norm contracts exactly when B_b^T P B_b<P for positive definite P. Some such P exists for every Schur matrix.

For 0<=a,eta<=1 one also has

```text
E_b=sum_{j=1}^b a^(b-j)sum_{k=j}^{b-1}eta^k>=0.       (14)
```

Proof: eta^j G_b-eta^b G_j leaves powers eta^j through eta^(b-1) after cancellation. Thus momentum can add a q-dependent determinant constraint. We retain the full three Jury inequalities, rather than assert a simple universal threshold in b.

If eta=0 the roots are R_b and zero, reproducing Section 3. If a=0 both rows coincide and roots are zero and eta^b-qG_b; stability is abs(eta^b-qG_b)<1. At a=eta=1 and q>0, Delta_b=1+q b(b-1)/2 for b>1, excluding strict stability; at b=1 determinant one also excludes it. For q=0 the roots are a^b,eta^b, requiring both below one. Zero curvature means q=0 regardless of theta.

For a constant Schur B and Q>0, P=sum_{k=0}^infinity (B^k)^T Q B^k converges and solves B^T P B-P=-Q, proving contraction in its quadratic norm. Convergence follows from geometric decay of powers of a Schur matrix. This is classical discrete Lyapunov theory.

## 5. Multidimensional and time-varying sufficient conditions

### 5.1 Fixed symmetric curvature

For ell(m)=m^T Hm/2-f^T m and fixed symmetric H, an orthogonal eigenbasis separates scalar-gate dynamics into A(q_j) or B_b(q_j), where q_j=theta lambda_j(H). Check the respective Jury conditions in every mode. For a fixed quadratic this is exact linear stability; a Hessian at one point of a nonlinear loss gives only local linearization. Channel-wise retention matrices generally do not commute with H, so these scalar-mode formulas cannot be applied unchanged; form and certify the full matrix instead.

For a constant stable affine system the unique equilibrium satisfies s*=(1-a)m* and [(1-a)(1-eta)I+theta H]m*=theta f. Stability of differences does not identify a loss minimizer, and decay can bias this equilibrium.

### 5.2 Noncommuting token Hessians without momentum

Let symmetric H_i satisfy mu_i I<=H_i<=L_i I, with exogenous 0<=a_i<=1, theta_i>=0 and eta_i=0. A frozen chunk has boundary difference map

```text
F=A0 I-sum_i w_i H_i
A0=product_i a_i; w_i=theta_i product_{j=i+1}^b a_j
l=sum_i w_i mu_i; u=sum_i w_i L_i
norm(F,2)<=max(abs(A0-u),abs(A0-l))=r.                (15)
```

Proof: unrolling gives F. Nonnegative weighted Hessians sum to a symmetric matrix between lI and uI, proving the spectral bound. The H_i need not commute. If every chunk has uniform r<=r_bar<1, arbitrary products contract by submultiplicativity despite rotating Hessians. Pointwise r_k<1 without a uniform margin is insufficient for uniform exponential decay and may fail even asymptotic contraction.

If H_i=H with spectrum in [mu,L] and theta_i=theta, write S=sum_i product_{j=i+1}^b a_j. The constructive conditions theta L S<1+A0 and theta mu S>A0-1 enforce contraction. Choose a uniform margin. At A0=1, positive curvature/learning is required; null directions otherwise retain gain one. For sequential gradients a sufficient per-token norm bound is max(abs(a_i-theta_i mu_i),abs(a_i-theta_i L_i))<=r_bar<1. The product guarantee follows from norms, not simultaneous diagonalization.

### 5.3 Lifted frozen dynamics with varying momentum

Retain the entering weight r=m_0 as a fixed auxiliary coordinate during the chunk, with Z=0 and I the d-dimensional identity:

```text
L_i=[[a_i I,eta_i I,-theta_i H_i],
     [Z,    eta_i I,-theta_i H_i],
     [Z,    Z,       I]]
R=[[I,Z],[Z,I],[I,Z]]; S=[[I,Z,Z],[Z,I,Z]]
F_chunk=S L_b ... L_1 R.                             (16)
```

Direct substitution proves this exact boundary map for differences. Do not demand contraction of L_i itself: its frozen-baseline coordinate has an identity transition. Sequential dynamics instead multiply the varying two-block matrices in Equation 1.

A conservative sufficient condition is a common P>0 and 0<rho<1 satisfying F^T P F<=rho^2 P for every allowed boundary map. Iteration proves norm(z_K,P)<=rho^K norm(z_0,P). For bounded additive forcing norm(d_K,P)<=d_bar, add d_bar/(1-rho) by the geometric series. A changing metric needs F_k^T P_{k+1}F_k<=rho^2 P_k and uniform positive lower/upper bounds on P_k. Unrelated per-step metrics are not sufficient.

For fixed a,eta,b, B_b(q) is affine in q. One P,rho verified at interval endpoints q_min,q_max covers the entire interval. With B=t B_min+(1-t)B_max,

```text
t B_min^T P B_min+(1-t)B_max^T P B_max-B^T P B
=t(1-t)(B_min-B_max)^T P(B_min-B_max)>=0.              (17)
```

This endpoint certificate does not automatically cover simultaneous variation of a,eta,b. Such families require a proved containing matrix polytope or a separate bound, not a finite grid substituted for continuum verification.

### 5.4 Exact constructive certificate

Take a=4/5, eta=1/5, b=4, theta=1/20, with a symmetric Hessian constant within each chunk and spectrum in [1,2]. Then q is in [1/20,1/10]. Rational arithmetic verifies

```text
P=I_2; rho^2=1/4
(1/4)I_2-B_4(q)^T B_4(q)>0
at q=1/20 and q=1/10.                                (18)
```

The exact leading principal minors are exported in `results/common_certificate.json`. Positive minors prove the two symmetric residuals positive definite. Equation 17 covers every intermediate q. Orthogonal diagonalization of each chunk's H lifts P to I_(2d), proving norm(F_chunk,2)<=1/2. Arbitrary changes in eigenvalues/eigenvectors between chunks retain exponential contraction. This is an exact certificate for a restricted synthetic family, not a learned-network guarantee; it fixes a,eta,b,theta and assumes H constant within a chunk.

### 5.5 Products, boundedness and nonlinear limits

Let U=[[1/2,2],[0,1/2]] and V=U^T. Both have spectral radius 1/2, but VU has a root above one. Thus stable factors do not guarantee stable products. Even scalar factors k/(k+1) give product 1/(K+1), not uniform exponential decay; factors 1-1/(k+1)^2 for k>=1 have nonzero limiting product. These are general examples, not alleged Titans configurations.

If stored gradients have norm at most G, theta_t<=theta_bar, eta_t<=eta_bar<1 and a_t<=a_bar<1, then triangle inequalities and geometric sums give

```text
norm(s_t)<=eta_bar^t norm(s_0)+theta_bar G/(1-eta_bar)
Smax=norm(s_0)+theta_bar G/(1-eta_bar)
norm(m_t)<=a_bar^t norm(m_0)+Smax/(1-a_bar).            (19)
```

This ensures bounded state for either timing, not convergence, accuracy or incremental contraction. Projection onto a bounded set also enforces boundedness but changes the algorithm. Explicit resets bound history scope at a retention cost.

For C2 nonlinear losses, Hessian bounds along every line segment between states let the mean-value integral replace H with a symmetric average. Equation 15 or the fixed-gate common certificate can then establish incremental contraction on a convex invariant domain where the bounds hold. Local samples, normalization and gradient clipping alone do not certify that domain. State-dependent gates need Equation 2. For variable b, contraction is per chunk; exponential decay per token additionally needs bounded chunk lengths and bounded intra-chunk prefix maps. Endpoint contraction alone permits intra-chunk transient growth.

## 6. Safeguards and prior theory

Constructive safeguards are to state loss normalization, bound curvature, select learning rates using the correct boundary map, shorten chunks or reduce aggregate updates when necessary, and verify a common norm for allowed variations. Bounded innovations protect boundedness; atomic full-state reset provides the intended functional reset. These are conditional designs, not patches validated in Titans training.

Quadratic spectral analysis, Schur/Jury tests, lifted recurrences, common Lyapunov functions and robust certificates are established theory. Lessard, Recht and Packard [6], Sections 2.2-3, analyze optimization as a dynamical system and present quadratic/IQC certificates. We specialize classical tools and do not implement the full IQC machinery. No novelty claim or exhaustive priority survey is made.

## 7. What is established

| Finding | Classification | Current scope | Severity | Limit |
|---|---|---|---|---|
| Reset | Missing reset conditions | Literal whole-state erasure | Moderate local | Learned forgetting remains valid |
| Chunk equations | Printed identity/dimension/index errors | Final Section 2.2 | Moderate local | Deliberate staleness is valid |
| Stability | Proved synthetic maps and sufficient conditions | Specified recurrences | Conditional | Trained-model stability unverified |
| Expressivity | Historical scope criticism | Preprint; removed in final | Historical | No theorem disproof |

**Proved:** division-free unrolls; the conditional full-state Jacobian; exact scalar frozen chunk maps; necessary/sufficient constant-map stability; correct loss scaling; spectral-interval and common-Lyapunov sufficient conditions; and Equation 18's exact rational certificate. Numerical grids corroborate proofs but do not establish universal claims.

**Conditional:** multidimensional and nonlinear guarantees depend on exogenous gates, curvature/domain bounds or a certified map family. Constant-map Schur stability gives some contracting quadratic norm, not necessarily Euclidean one-step contraction. Bounded forcing and intra-chunk behavior require separate bounds.

**Unverified:** original Titans implementation dynamics, realized trained Hessians/gates, end-to-end efficiency gains, benchmark reproduction, exhaustive priority, or a general claim that Titans is unstable. Successor papers' empirical observations are context and are not independently replicated here.

## 8. Reproducibility and preservation

The original tests and new deterministic tests run offline. Raw results include exact certificates, scalar sweeps, trajectories, lifted-map checks and a time-varying certified trajectory. Figures distinguish stability, error and common-norm decay. Protocols, actual test logs, environment and validation receipt are supplied. Exact rational boundary checks avoid floating-point ambiguity; numerical classification sweeps exclude unit-root tolerance neighborhoods.

The original v1.0.0 ZIP is included unchanged. New source/version notes supersede its primary-source choice and historical severity framing without rewriting old evidence. No third-party paper/code copies are redistributed. Source PDFs were read through web tools; we do not invent byte hashes for unmaterialized sources. Artifact checksums establish integrity, not truth or priority. Numerical results are deterministic; generated PDF/image bytes can depend on dependencies.

Author: James Paul Jackson. AI assisted mathematics, source review, code and typesetting. The package is prepared for publication; remote publication is claimed only when separately verified.

## References

1. Behrouz, A., Zhong, P., Mirrokni, V. *Titans: Learning to Memorize at Test Time*. NeurIPS 2025. Canonical final paper, Section 2.2, printed pp. 4-5. https://proceedings.neurips.cc/paper_files/paper/2025/file/a4ca07aa108036f80cbb5b82285fd4b1-Paper-Conference.pdf
2. Behrouz, A., Zhong, P., Mirrokni, V. *Titans*. arXiv:2501.00663v1; historical comparison. https://arxiv.org/html/2501.00663v1
3. Behrouz, A., Razaviyayn, M., Zhong, P., Mirrokni, V. *It's All Connected: A Journey Through Test-Time Memorization, Attentional Bias, Retention, and Online Optimization*. arXiv:2504.13173v1, Section 5.4. https://arxiv.org/html/2504.13173v1
4. Li, Z., Behrouz, A., Deng, Y., Kacham, P., Al-Rfou, R., Razaviyayn, M., Mirrokni, V. *Toaster: Nonlinear Memory from Cascaded Linear Memories and Target Propagation*. arXiv:2611.23648v1, Section 2 and Appendices G.4/G.8. https://arxiv.org/html/2611.23648v1
5. Di Nepi, G., Siciliano, F., Silvestri, F. *Titans Revisited: A Lightweight Reimplementation and Critical Analysis of a Test-Time Memory Model*. arXiv:2510.09551v1, Section 2.2. https://arxiv.org/html/2510.09551v1
6. Lessard, L., Recht, B., Packard, A. *Analysis and Design of Optimization Algorithms via Integral Quadratic Constraints*. SIAM Journal on Optimization 26(1), 57-95 (2016); arXiv:1408.3595v7, Sections 2.2-3. https://arxiv.org/html/1408.3595v7
7. Merrill, W., Petty, J., Sabharwal, A. *The Illusion of State in State-Space Models*. arXiv:2404.08819v3. Log-precision bounds and conditional TC^0/NC^1 separation, historical context. https://arxiv.org/html/2404.08819v3
8. Grazzi, R. et al. *Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues*. arXiv:2411.12537v5. Corrected prior expressivity work; finite-precision parity restrictions are not TC^0 separation. https://arxiv.org/html/2411.12537v5
