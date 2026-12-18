# 3D Character Skill

A portable Agent Skill for creating 3D game characters: reference images,
reconstruction, textures, rigging, animation, and validation of the exported
asset. Supports **Codex, Claude Code, Gemini CLI, and Cursor/Grok Build**.

This repository includes the workflow and custom tools. Model weights, Python
environments, Blender, accounts, and private project assets are installed or
provided separately.

## Get started on another computer

```sh
git clone https://github.com/PMelch/3d-character-skill.git
cd 3d-character-skill
python3 scripts/install_skill.py
```

The installer asks where to store the skill:

1. `.agent/skills`
2. `.claude/skills`
3. `.config/ai-skills`

By default, these paths are relative to your home directory. For a project, use
`python3 scripts/install_skill.py --scope project --project /path/to/your/game`.
Discovery links register the chosen location with the supported clients.
`.agent/skills` is intentionally distinct from the official `.agents/skills`.
When symlinks are unavailable, the installer uses copies. Existing skills with
different contents are preserved; `--update` creates backups before replacing them.

Reload your agent and find `game-character-workflow` in its skill menu. Suggested
first request:

> Use game-character-workflow. Read references/setup.md first, inspect this
> computer, and install the appropriate tools. Ask me when a local login or model
> access approval is required. Do not create a character yet.

For noninteractive installation, for example:

```sh
python3 scripts/install_skill.py --layout ai-skills --register codex claude gemini cursor grok
```

With optional `--mode symlink`, keep the checkout at the same location.
The default copy works independently of the checkout.

Other options: `--target /custom/skills-directory`, `--register none`,
`--register grok-cli`, and `--mode symlink`. `--target` names the parent skills
directory; the installer appends `game-character-workflow`.

## Included tools

| Tool / backend | Purpose | Runtime |
| --- | --- | --- |
| Hunyuan3D-2mv | Reconstruction from four views | PyTorch, MPS / CUDA / CPU |
| Hunyuan3D 2.1 Shape | Geometry from a single image | PyTorch, MPS / CUDA / CPU |
| TRELLIS.2 MLX | Native Apple reconstruction and PBR export | Apple Silicon, MLX/Metal |
| TRELLIS.2 CUDA | Official Microsoft pipeline | Linux, NVIDIA CUDA |
| Paint 2.1 adapter | Separate texturing of a static mesh | Apple Silicon, MPS; experimental |
| Blender scripts | Retopology, projection, atlases, and budgeted export | Native Blender installation |
| Benchmark runner | Repeatable object/model comparisons | Separate processes and model environments |

The skill covers rigging, facial performance, animation, and engine acceptance.
The reconstruction scripts produce **static starting models**; they do not
automatically deliver a fully rigged, game-ready character.

## Set up the tools

Start with Python 3.10+, Git, and
[uv](https://docs.astral.sh/uv/getting-started/installation/). The installers create
separate Python environments for each backend. Use WSL2/Linux for reconstruction
on Windows. Installing the skill files does not install model runtimes or weights.

```sh
SKILL="$PWD/skills/game-character-workflow"
python3 "$SKILL/scripts/setup_environment.py" doctor

# Apple Silicon: install the runtime first, without large model downloads
python3 "$SKILL/scripts/setup_environment.py" install --backend trellis2mlx --runtime-only

# Log in from your own terminal; enter the token only there
python3 "$SKILL/scripts/setup_environment.py" auth --backend trellis2mlx --interactive
python3 "$SKILL/scripts/setup_environment.py" auth --backend trellis2mlx

# After model access is approved, download and verify the weights
python3 "$SKILL/scripts/setup_environment.py" install --backend trellis2mlx
python3 "$SKILL/scripts/setup_environment.py" verify-weights --backend trellis2mlx --online-checksums
python3 "$SKILL/scripts/setup_environment.py" probe --backend trellis2mlx
```

These examples use a POSIX shell. `SKILL` may instead point to the installed
copy. Runtimes default to `~/.local/share/3d-character-skill`; change that with
`CHARACTER_TOOL_ROOT` or `--tool-root`. Each backend environment stays separate.

TRELLIS requires approval for exactly
[facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m).
A Read token is sufficient for downloads, but does not replace model access
approval. Requests may remain pending. Accounts and tokens are not transferred
between computers. Linux, Blender, other backends, and Paint are covered in the
[setup guide for agents and humans](skills/game-character-workflow/references/setup.md).

## Benchmarks and asset acceptance

The [suite template](skills/game-character-workflow/assets/benchmark-suite.example.json)
contains no images. Supply your own masked references and actual tool paths.
A preflight plan runs no inference:

```sh
python3 "$SKILL/scripts/benchmark_reconstruction.py" \
  --suite my-suite.json --output results/plan --preflight
# With real inputs and a fresh output directory:
python3 "$SKILL/scripts/benchmark_reconstruction.py" \
  --suite my-suite.json --output results/comparison-01 --execute
```

Single-image and multiview comparisons, and shape-only and PBR timings, remain
separate. Reports record settings, hashes, geometry, and failures. Visual quality
and engine behavior require actual rendering and import checks.
[Benchmark details](skills/game-character-workflow/references/model-benchmarks.md).

## Contributors and other agents

- [AGENTS.md](AGENTS.md): maintain the repository and set up another computer.
- [Portable skills research, as of December 18, 2026](docs/research/2026-12-18-portable-agent-skills.md): primary sources and compatibility decisions.
- [Validation](docs/VALIDATION.md): completed checks and remaining limits.
- [Third-party components](THIRD_PARTY.md): tool/model sources and separate licenses.

```sh
python3 scripts/check_repository.py
python3 -m unittest discover -s tests -v
```

Repository-authored code and documentation use MIT. Downloaded tools and models
retain their own licenses. Keep private deploy keys and tokens outside this
repository. Cloning the public repository requires no GitHub login.
