# Codex publishing handoff for v1.1.0

Use this exact prompt in Codex with authenticated GitHub CLI access and the extracted package:

```text
Publish the completed v1.1.0 independent audit by James Paul Jackson in
jacksonjp0311-gif/Titans-Memory-Dynamics-Audit. Preserve v1.0.0 evidence and
all existing remote history. Do not force push, overwrite conflicts, inflate
severity, imply novelty, or claim trained Titans instability.

Read README.md, WHITE_PAPER.md, evidence/SOURCE_REVIEW.md,
evidence/VERIFICATION.md, and LICENSE_REVIEW.md. Run:
python scripts/manifest.py --check
python -m unittest discover -s tests -v
Verify the included historical archive hash equals
e1c4f1205fd2dfe00af4e6af5f8c2784a43d96247f92a47249fabf544d6301bd.
Check for credentials and prohibited third-party paper/code copies.

Check gh auth status without printing tokens and confirm account ownership.
Inspect the target repository. If it exists, clone it separately, inspect its
history and reconcile the release as a normal reviewed commit; preserve prior
releases/tags and never replace conflicting work blindly. If absent, create a
new PUBLIC repository using gh repo create with --public, --source, --remote
origin and --push after committing the verified package on main. The original
v1.0.0 archive belongs in history/; do not represent it as a previously
published Git commit if that did not happen. Exclude caches and local previews.

Suggested description:
Independent, reproducible audit of Titans memory dynamics: exact chunk-end
stability, constructive safeguards, proofs, synthetic tests and source history.

Use a release tag v1.1.0 only after checking it does not conflict. Attach the
verified release ZIP and checksum if publishing a release. Verify visibility
is public; compare local HEAD with git ls-remote origin refs/heads/main;
retrieve remote README.md and WHITE_PAPER.md at that exact commit. Download
any published release ZIP and compare SHA256. Report exact repository/release
URLs and full commit SHA only after these checks pass. No author messaging,
other-repository issues, or benchmark claims are authorized by this handoff.
```
