# Validation and limits

## Local packaging verification (2026-12-18)

- 17 installer/setup/package tests passed, including a CP1252-default regression check.
- 16 existing reconstruction/benchmark contract tests passed.
- The real interactive installer selected `.config/ai-skills` and created working
  discovery links in a disposable project; the copied skill's doctor ran without
  needing the source checkout.
- The setup controller passed MLX/Metal and Hunyuan/MPS import/matrix probes using
  already installed runtimes on Apple Silicon.
- Auth status and the gated DINOv3 check succeeded without printing identity or
  credentials. The new controller verified all 18 downloaded TRELLIS/DINO tensor
  files against the pinned revisions' official LFS SHA256 values and sizes.
- The local Codex skill validator accepted the packaged SKILL.md.

These checks did not reinstall every backend on a fresh machine, run a new full
3D reconstruction, test every agent UI, or qualify CUDA on this Mac.

## This repository's checks

The dependency-free packaging check validates skill metadata, Python syntax,
local Markdown references and absence of unexpected binary/credential payloads.
Installer tests exercise all three requested storage layouts, host discovery,
noninteractive use, collision preflight, idempotency, backups and Windows-style
symlink failure fallback. Setup-controller tests check read-only inventory,
platform rejection and generated runtime programs without downloading models.

The existing pipeline contract suite exercises benchmark input hashes, settings,
attention semantics, mesh metrics, timeout/crash reports and exported report
structure. It needs an environment containing torch, numpy, Pillow, scipy and
trimesh. These tests are separate from GPU or learned-model inference.

CI is configured for packaging checks on Linux, macOS and Windows and CPU
pipeline contracts on Linux. A CI workflow being present is not evidence that a
particular remote run has completed; inspect the repository's Actions results.

## What the status does not mean

- Successful skill registration does not prove a client invoked the skill.
  Reload each actual host and confirm it appears in the skill menu.
- An import/device matrix probe does not establish full model inference.
- Presence of weights does not prove integrity; the explicit online verification
  checks official pinned-revision LFS metadata, not local cache blob names.
- Topology statistics and watertightness do not establish likeness, good hands,
  texture quality, animation deformation or usable open surfaces.
- A source-scene render does not validate the actual GLB in the destination engine.
- CPU tests do not qualify CUDA extensions, MPS precision or Metal texture baking.
- Native Windows can install skill files; model inference uses Linux/WSL2.

The portable package includes prior MPS precision corrections and an optional
Apple Paint adapter from the local development workflow. Existing empirical
notes in their references describe that development context, not a reproducible
cross-hardware benchmark result for this release. Keep model assets and machine-
specific acceptance evidence in the destination project, outside this repo.

## Reproducing setup checks

From the repository root:

```sh
python3 scripts/check_repository.py
python3 -m unittest discover -s tests -v
# Use an installed Hunyuan environment's Python for the next command:
python -m unittest discover -s skills/game-character-workflow/tests -v
```

Then use `setup_environment.py doctor`, `probe` and `verify-weights` with explicit
tool roots on the target machine. Follow `references/setup.md` for interactive
login and approval. For any measured model comparison preserve the suite, input
hashes, source/model pins, package freezes, logs, raw meshes, reviewed renders
and real engine validation.
