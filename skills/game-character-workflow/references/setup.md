# Set up this skill on another machine

Read this before installation, account setup or a missing-tool repair. Commands
assume a POSIX shell and that `SKILL` is the absolute folder containing this
skill's `SKILL.md`. An installed copy is self-contained; do not assume the source
repository, another chat's tools or the author's directory layout exists.

## 1. Inventory, then select only applicable stages

Run `python3 "$SKILL/scripts/setup_environment.py" doctor`. This is read-only
inventory, not an inference test. Read destination-project instructions and ask
which missing decisions affect the next stage. Skill setup does not require the
new-character design interview; ask that before creating a character.

Check OS/architecture, free disk space, available RAM/VRAM, Git, uv and Blender.
Use `BLENDER=/absolute/path/to/blender` or the explicit `--blender` flag for build
commands when Blender is not on PATH. Do not copy virtualenvs, compiled libraries,
model caches, machine reports or credentials from another computer.

Set `CHARACTER_TOOL_ROOT` to a user-writable directory outside production assets
if desired. Its default is `~/.local/share/3d-character-skill`. The controller
accepts `--tool-root PATH` **before** its subcommand; each backend gets its own
subdirectory. Existing installations at other paths can be used via explicit
project settings or a benchmark suite; do not reinstall over them blindly.

## 2. System tools

Use the user's installed package manager when available. Run only the commands
needed on the actual OS; system package installation may require their normal
privilege approval. Do not install a second package manager just to follow an
example. If the command is unavailable or needs interaction, state the precise
missing tool and continue independent work.

macOS with existing Homebrew:

```sh
brew install git uv
brew install --cask blender
```

Ubuntu/Debian or WSL2 with user-authorized sudo:

```sh
sudo apt-get update
sudo apt-get install -y git python3 python3-pip python3-venv build-essential pkg-config libjpeg-dev blender
```

Install uv using an existing distribution package, pipx (`pipx install uv`),
or an isolated environment as shown below. Official installation alternatives: https://docs.astral.sh/uv/getting-started/installation/ .
A safer isolated fallback requiring no system Python package mutation is:

```sh
python3 -m venv "$HOME/.local/share/3d-character-bootstrap"
"$HOME/.local/share/3d-character-bootstrap/bin/python" -m pip install uv
export PATH="$HOME/.local/share/3d-character-bootstrap/bin:$PATH"
```

For native Windows, the skill-file installer works with `py -3
scripts/install_skill.py`; use WSL2/Linux for the reconstruction tools and launch
the agent in that environment. Keep tool/data paths in the same environment.
Windows discovery files do not automatically register a separate WSL home.

For CUDA TRELLIS the upstream target is Linux + NVIDIA with at least 24 GB VRAM.
Install the NVIDIA driver and CUDA Toolkit 12.4 through the OS/vendor-supported
route; check `nvidia-smi` and `nvcc --version`. CUDA extensions require native
build tools. Do not run these installers on macOS. The bundled native MLX
implementation is the Apple route. CPU Hunyuan is possible but slow; record that
choice rather than silently falling back from an unavailable GPU.

## 3. Install runtimes without downloading models

Choose the requested backend supported by the machine:

```sh
python3 "$SKILL/scripts/setup_environment.py" install --backend hunyuan21 --runtime-only
# or, on Apple Silicon:
python3 "$SKILL/scripts/setup_environment.py" install --backend trellis2mlx --runtime-only
# or, on Linux with CUDA:
python3 "$SKILL/scripts/setup_environment.py" install --backend trellis2 --runtime-only
# Existing four-view method:
python3 "$SKILL/scripts/setup_environment.py" install --backend hunyuan2mv --runtime-only
```

No automatic choice changes a user's selected model. Preserve pinned revisions,
installation manifests and package freezes. Install only the backends needed on
this machine. Source code is downloaded from official/pinned repositories; large
models are not part of this skill package. Rerunning setup reuses caches.

## 4. Human login and gated-model approval

No GitHub account is needed to clone this public skill. GitHub write credentials
are needed only when maintaining/pushing the repo. Use each machine's own account
or repository-specific key; never include private keys in the skill.

For TRELLIS, use the backend's installed Hugging Face CLI:

```sh
python3 "$SKILL/scripts/setup_environment.py" auth --backend trellis2mlx --interactive
```

This command must be run by the human in a local terminal if the agent has no
interactive terminal. Enter a Read token into the CLI prompt only, not into chat,
a command argument, a tracked file or a log. The controller does not manufacture
accounts or accept license/contact-sharing forms. A fine-grained token also needs
the applicable read permission for approved gated repositories.

Ask the user to open **https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m**,
review the terms/contact-sharing form and request access. ViT-B/16 is a different
model; check the required ViT-L/16 explicitly. Browser approval can take time.
A login success does not prove access; recheck with:

```sh
python3 "$SKILL/scripts/setup_environment.py" auth --backend trellis2mlx
```

`approval_pending` means stop dependent downloads/inference and continue unrelated
setup. `access_denied` may mean missing account approval or token scope. Ask for
the exact local action, without asking the user to paste a secret. The ordinary
Hunyuan shape model download does not require the gated DINOv3 encoder. Auth uses
the existing HF token path while isolating backend caches.

## 5. Download and verify weights

Run the selected install command again without `--runtime-only`, then verify:

```sh
python3 "$SKILL/scripts/setup_environment.py" install --backend trellis2mlx
python3 "$SKILL/scripts/setup_environment.py" verify-weights --backend trellis2mlx --online-checksums
python3 "$SKILL/scripts/setup_environment.py" probe --backend trellis2mlx
```

The full pinned MLX model set is about 21 GB; allow additional space for runtimes,
download cache and generated assets. Hunyuan 2.1 Shape weights are about 7.4 GB.
The optional Paint set adds roughly 11.4 GB. These are storage sizes, not memory
requirements or completion-time promises.

`verify-weights` without `--online-checksums` only checks local files. The explicit
online mode fetches official LFS metadata and checks SHA256/size; **do not infer
content hashes from local cache filenames**. Probe verifies imports and a small
device computation; it does not generate or visually validate a 3D model.

For optional Hunyuan 2.1 Paint on Apple Silicon:

```sh
python3 "$SKILL/scripts/setup_environment.py" install --backend hunyuan21 --paint
```

This adds the separate Paint dependency directory and pinned weights without
mixing Paint into the geometry benchmark. Read
[the Paint instructions](../scripts/hunyuan_paint/README.md) before running it.
The adapter creates a new UV atlas for an unrigged static mesh; it does not
preserve rigs, morphs, clips or existing UVs. Other Paint platforms are not
qualified by this helper.

## 6. Handoff and first real run

Record OS/device, tool homes, versions, model pins and separately: runtime probe,
weight integrity, reconstruction, visual/export inspection and engine acceptance.
Do not mark later stages passed after a successful install. Use the same
inference lock directory across every heavy backend on this machine; set
`--lock-home` consistently if any existing worker uses another location.

For benchmarks copy [the suite template](../assets/benchmark-suite.example.json)
to the working project, set its tool homes and real masked input paths, and read
[model benchmarks](model-benchmarks.md). For an actual new character return to
`SKILL.md` and establish geometry method, assembly and facial scope before spending
inference time. Image generation is an optional host/provider capability; if it
is unavailable, use supplied references or agree on a provider instead of
pretending a ChatGPT-specific image tool exists in every agent.

No tokens, model weights, downloaded upstream source, virtualenvs or generated
assets belong in this skill repository. Keep source work and accepted game
resources in the destination project's agreed folders.
