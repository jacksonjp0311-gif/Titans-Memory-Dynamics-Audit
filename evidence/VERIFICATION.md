# Verification receipt v1.1.0

Date: 2026-12-03. Synthetic, offline tests only. Environment and actual execution logs are in `results/`.

## Executed

- Original 13 deterministic tests retained without modification; 24 added tests verify chunk maps, boundaries, loss scaling, exact determinants, lifted variable-Hessian dynamics, common-norm certificates, bounded innovations and original derivations.
- `python -m unittest discover -s tests -v`: all 37 passed, no failures/errors.
- `python scripts/reproduce.py`: reproduced the original mathematical examples in this release's results. Historical bytes inside the original ZIP were not regenerated.
- `python scripts/reproduce_v110.py`: completed; wrote 2,916 grid rows, scalar trajectories, step thresholds, exact rational endpoint certificates, a rotating-Hessian certified trajectory and new figures.
- `python scripts/build_pdf.py`: complete updated paper typeset. The final page count and PDF checksum are recorded in `results/validation.json`.
- `python scripts/validate_artifacts.py`: reran all tests, checked all PDF pages for required sections and text geometry, basic secret patterns, original archive SHA256, all internal legacy artifact hashes and byte equality of the original tests/source.
- All PDF pages rendered and inspected as a contact sheet; enlarged inspection covered equations, lifted maps, certificates and figures. The final constructive figures start on their own page to keep captions with their plots.
- The original working directory's own `scripts/manifest.py --check` passed unchanged: original artifacts and archive preserved.
- Final delivery runs `scripts/manifest.py --check`, ZIP CRC/inventory and internal-payload checks. The archive's checksum file is external; the internal manifest does not hash itself.

## Exact versus numerical evidence

The scalar chunk formula is compared to exact Fraction loops on the fixed grid, including a=eta, zero retention, zero momentum and full persistence. The common certificate uses exact rational Sylvester minors at both endpoints. Matrix convexity gives continuum coverage; a grid is only a supplemental numerical control. Numerical eigenvalue/Jury comparisons exclude tolerance neighborhoods of unit roots. Tolerances were fixed in the protocol before execution.

The PDF geometry scan supplements visual inspection; secret-pattern checks are not exhaustive. No trained Titans implementation, original benchmark or efficiency patch was run. Source locators are verified, but third-party source PDFs were not byte-hashed or bundled.

## Development notes

An attempted patch replacing the same path twice was rejected before changing any file; the update was staged under a separate filename and then placed in its canonical path. No scientific criterion was changed. All new numerical tests passed on their first execution; later test additions cover original formulas and the validator's history checks.

## Publication

The proposed repository lookup returned 404 through the connection (nonexistent or inaccessible). The connector lacks repository creation and local `gh` was absent on recheck. No new public repository, push, tag or remote commit is claimed. `CODEX_HANDOFF.md` contains precise publication and remote-verification instructions.
