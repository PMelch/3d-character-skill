# Agent instructions

This repository distributes one portable Agent Skill. Its canonical source is
`skills/game-character-workflow/`; client installations are copies or links,
not separate implementations.

## Set up another machine

Read `skills/game-character-workflow/references/setup.md` and run the doctor
before installing runtimes. `python3 scripts/install_skill.py` asks where to
store the skill: `.agent/skills`, `.claude/skills`, or `.config/ai-skills`.
The default scope is the user's home; `--scope project --project PATH` changes
that base. Discovery links register the chosen storage with actual clients.
For a noninteractive agent use explicit `--layout` or `--target` arguments.
Never answer an interactive login prompt for the user or ask for a token in chat.
Explain the exact local command/browser step, preserve completed work, and
continue independent setup while model approval is pending.

## Language

Write all repository documentation, instructions, examples, code comments,
installer prompts, and UI metadata in English.

## Work on the skill

Read `SKILL.md` before changing production behavior. Preserve model/source pins,
separate backend environments and actual mesh/animation/export review. Include
all supporting files in the skill so an installed copy works without this repo.
Avoid host-specific tool names, personal absolute paths, generated models,
accounts, tokens and virtualenvs in tracked content. Optional OpenAI metadata
stays in `agents/openai.yaml`; the skill body must work without it.

Do not change model pins just to package or install the skill. GPU imports,
weight integrity, visual acceptance and engine performance are different checks.
Native Windows inference is not qualified; use WSL2/Linux. Do not silently run
CUDA installers on an Apple machine or replace a selected model/runtime.

## Validate

- `python3 scripts/check_repository.py`
- `python3 -m unittest discover -s tests -v`
- With a Hunyuan runtime Python (torch/Pillow/numpy/trimesh available):
  `python -m unittest discover -s skills/game-character-workflow/tests -v`

The first two checks need no model downloads or credentials. CI runs them on
Linux, macOS and Windows; separate CPU contract tests do not validate inference.
Keep README/setup/research compatibility statements consistent with tests.
Never overwrite an existing client skill silently. Installer updates require an
explicit flag and retain backups. Do not publish private keys or local reports
containing account information. Use MIT for repository-authored code and docs;
model/upstream licenses remain separate (see THIRD_PARTY.md).
