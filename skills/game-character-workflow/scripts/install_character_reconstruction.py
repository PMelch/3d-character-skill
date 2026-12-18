#!/usr/bin/env python3
"""Install the shape-only toolchain in the ignored .toolchains directory."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

UPSTREAM = "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git"
REVISION = "f8db63096c8282cb27354314d896feba5ba6ff8a"
MODEL_REVISION = "3a761b539b29fe4ff64714813aa9560fd66f5de0"
MODEL_FILES = ("hunyuan3d-dit-v2-mv/config.yaml",
               "hunyuan3d-dit-v2-mv/model.fp16.safetensors")
PACKAGES = (
    "torch==2.8.0", "torchvision==0.23.0", "transformers==4.48.3",
    "diffusers==0.32.2", "huggingface-hub==0.34.4", "numpy==1.26.4",
    "Pillow==10.4.0", "scipy==1.17.0", "scikit-image==0.25.2",
    "opencv-python-headless==4.11.0.86", "einops==0.8.1", "omegaconf==2.3.0",
    "trimesh==4.7.4", "pymeshlab==2023.12.post3", "accelerate==1.4.0",
    "safetensors==0.6.2", "rembg==2.0.61", "onnxruntime==1.20.1",
    "tqdm==4.67.1",
)


def tool_environment(home: Path) -> dict[str, str]:
    env = dict(os.environ)
    env.update(HF_HOME=str(home / "cache/huggingface"),
               U2NET_HOME=str(home / "cache/rembg"),
               UV_CACHE_DIR=str(home / "cache/uv"),
               XDG_CACHE_HOME=str(home / "cache"),
               TMPDIR=str(home / "tmp"), PYTHONDONTWRITEBYTECODE="1",
               PYTORCH_ENABLE_MPS_FALLBACK="1", HY3DGEN_DEBUG="0")
    return env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool-home", type=Path, required=True)
    parser.add_argument("--skip-weights", action="store_true")
    args = parser.parse_args()
    home = args.tool_home.expanduser().resolve()
    for folder in (home, home / "tmp", home / "cache", home / "runs"):
        folder.mkdir(parents=True, exist_ok=True)
    env = tool_environment(home)
    uv = shutil.which("uv")
    if not uv:
        raise SystemExit("Install uv first: https://docs.astral.sh/uv/")
    source = home / "Hunyuan3D-2"
    if not source.exists():
        subprocess.run(["git", "clone", UPSTREAM, str(source)], check=True, env=env)
    # Refuse to discard local upstream modifications on a repeated install.
    if subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"], text=True).strip():
        raise SystemExit(f"Upstream checkout is modified: {source}")
    subprocess.run(["git", "-C", str(source), "checkout", "--detach", REVISION], check=True, env=env)
    venv = home / "venv"
    if not (venv / "bin/python").exists():
        subprocess.run([uv, "venv", "--python", "3.11", str(venv)], check=True, env=env)
    python = venv / "bin/python"
    subprocess.run([uv, "pip", "install", "--python", str(python), *PACKAGES], check=True, env=env)
    probe = "import torch; from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline; print({'torch': torch.__version__, 'mps': torch.backends.mps.is_available(), 'cuda': torch.cuda.is_available()})"
    env["PYTHONPATH"] = str(source)
    subprocess.run([str(python), "-c", probe], check=True, env=env)
    if not args.skip_weights:
        download = (
            "from huggingface_hub import hf_hub_download; "
            f"files={MODEL_FILES!r}; "
            f"[print(hf_hub_download('tencent/Hunyuan3D-2mv', f, revision={MODEL_REVISION!r}), flush=True) for f in files]"
        )
        subprocess.run([str(python), "-c", download], check=True, env=env)
    (home / "installation.json").write_text(json.dumps({
        "upstream_revision": REVISION, "model_revision": MODEL_REVISION,
        "model_files": MODEL_FILES, "packages": PACKAGES,
        "weights_requested": not args.skip_weights,
    }, indent=2) + "\n")
    print(f"Toolchain ready: {home}", flush=True)


if __name__ == "__main__":
    main()
