# Source and version review v1.1.0

Review date: 2026-12-03. Sources were read through the web reader; no full copyrighted papers or implementation copies are redistributed. Source-PDF byte hashes are not claimed. Original v1.0.0 source notes remain inside its unchanged archive.

## Canonical final paper

Behrouz, Zhong and Mirrokni, NeurIPS 2025 proceedings, Section 2.2, printed page 5:

https://proceedings.neurips.cc/paper_files/paper/2025/file/a4ca07aa108036f80cbb5b82285fd4b1-Paper-Conference.pdf

The preceding prose explicitly substitutes the previous chunk's state for sequential gradient evaluation. The displayed equality still mixes evaluation states; t-mod(t,b) conflicts with the claimed t'=0 at t=b. Equation 4 retains example-weight diagonals on the left and X transpose despite projected K,V. Loss normalization is unhalved squared error. These are printed-formula issues, not evidence that the intended chunk algorithm is illegitimate. The relevant PDF page was visually inspected in the original audit and rechecked in this update. Full searchable text has no “Theorem” match. The original Theorem 4.1 has no counterpart found in this final source.

## Historical comparison

https://arxiv.org/html/2501.00663v1 — Sections 3.1/3.2 and historical Theorem 4.1. The old reset and algebra calculations remain locally valid; expressivity criticism is historical. No causal account of theorem removal is inferred.

## Successor and independent research

| Source | Exact locator | Observation | Evidentiary scope |
|---|---|---|---|
| Toaster, arXiv:2611.23648v1 | Section 2, Eq. 3 and following paragraph | Every chunk gradient is evaluated at chunk-initial weights; schematic distinguishes Titans momentum/per-token decay | Explicit recognition of intended staleness |
| Same | Appendix G.4, Titans paragraph | Reconstruction gradients described as stale; implementation builds on public TTT JAX code | Source report; code not executed here |
| Same | Appendix G.8 | Discusses smaller/larger chunk tradeoff and timing protocol | Their measured results, not independently reproduced |
| MIRAS, arXiv:2504.13173v1 | Section 5.4, before Eq. 28 | Explicit substitution of chunk-start for sequential gradients | Deliberate approximation recognized by overlapping authors |
| Titans Revisited, arXiv:2510.09551v1 | Section 2.2 and abstract | Missing architectural detail and independent reimplementation evaluation | Context, not original-author erratum |

Toaster: https://arxiv.org/html/2611.23648v1 (initial direct retrieval failed; following HTML/PDF links from its arXiv abstract record succeeded). Author list: Zeman Li, Ali Behrouz, Yuan Deng, Praneeth Kacham, Rami Al-Rfou, Meisam Razaviyayn, Vahab Mirrokni. Submission record: 18 November 2026, v1. No performance figures are reproduced or revalidated in this audit.

MIRAS: https://arxiv.org/html/2504.13173v1 — 17 April 2025. Its retention regularization framework is context, not proof of exact erasure. Its displayed expansion still needs the sequential/frozen distinction; no blanket invalidity claim follows.

Titans Revisited: https://arxiv.org/html/2510.09551v1 — 10 October 2025. Authors are independent of the original Titans team. Its outcomes cannot adjudicate original benchmarks without a matched reproduction.

## Established stability theory

Lessard, Recht and Packard, arXiv:1408.3595v7, Sections 2.2 and 3, read in full relevant sections through HTML/PDF:
https://arxiv.org/html/1408.3595v7

Quadratic optimization as a linear dynamical system, spectral stability analysis and quadratic/IQC certificates are prior art. We give elementary proofs and a specialization; we do not claim invention of Jury, Lyapunov, lifted-state or robust common-norm methods. Attempts to retrieve Stanford Lyapunov notes directly failed, so the primary theoretical comparison relies on the accessible Lessard paper, not uninspected notes. No exhaustive priority search completed.

## Publication capability and limitations

The previous session authenticated GitHub as jacksonjp0311-gif. The tool registry has existing-repository writes but no repository-create operation. Local gh availability is rechecked during final validation. Any 404 lookup is only absence/inaccessibility through that connection. No push is claimed without remote verification. No authors were contacted or external issues posted.
