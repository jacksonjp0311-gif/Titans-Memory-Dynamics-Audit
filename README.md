# Titans Memory Dynamics Audit

**James Paul Jackson · v1.1.0 · Independent mathematical research**

Constructive stability analysis of sequential and intentionally chunk-frozen memory updates, using the **final NeurIPS 2025 Titans paper** as canonical.

![Synthetic stability and step safeguards](figures/chunk_stability.png)

**What is established:** exact scalar quadratic chunk-end maps, strict constant-map stability criteria, squared/half-squared scaling, and conservative multidimensional safeguards. An exact rational common-norm certificate covers a specified family of changing symmetric Hessians.

**What is not established:** instability, inefficiency or invalidity of trained Titans. The final paper, MIRAS and Toaster explicitly recognize chunk-start gradients. The printed sequential equality needs correction; deliberate gradient freezing is a valid approximation. The preprint expressivity theorem is historical and absent from the final proceedings. No new general stability theory is claimed.

## Evidence directory

| Path | Purpose |
|---|---|
| [White paper](WHITE_PAPER.md) / [PDF](WHITE_PAPER.pdf) | Proofs, assumptions, safeguards, severity and limits |
| [Source review](evidence/SOURCE_REVIEW.md) | Final/preprint comparison; Toaster G.4/G.8; MIRAS; prior stability theory |
| [Protocol](evidence/PROTOCOL_v1.1.0.md) | Criteria fixed before new tests |
| [Verification](evidence/VERIFICATION.md) | Actual checks and remaining limitations |
| [Exact certificate](results/common_certificate.json) | Rational endpoint matrices and positive minors |
| [Raw results](results/) | CSV sweeps/trajectories, test log and environment |
| [Code](src/) / [Tests](tests/) | Independent synthetic implementations; original tests retained |
| [History](history/) | Byte-identical v1.0.0 archive and original checksum |
| [Publishing handoff](CODEX_HANDOFF.md) | Safe GitHub publication and remote verification |

## Offline verification

Use Python 3.12 with dependencies from `requirements.txt`; actual versions are recorded in `results/environment.json`.

```sh
python scripts/manifest.py --check
python -m unittest discover -s tests -v
python scripts/reproduce.py
python scripts/reproduce_v110.py
python scripts/build_pdf.py
python scripts/validate_artifacts.py
```

Check delivered hashes before regenerating. Rendering can change bytes across dependency versions. After reviewed changes, rebuild `SHA256SUMS.txt` with `python scripts/manifest.py`, then use `python scripts/package.py`. No model weights, datasets, external paper copies, credentials or network calls are needed for these checks. Original historical bytes are never regenerated.

MIT-licensed original audit work. AI-assisted preparation; no affiliation with Google or peer-review claim. Publication is not claimed without a verified public repository and remote commit.
