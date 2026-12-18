#!/usr/bin/env python3
"""Install an isolated shape/PBR backend; never modify the existing 2mv environment."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from install_character_reconstruction import PACKAGES, tool_environment
from reconstruction_backends import BACKENDS, platform_blocker, write_json, backend_environment


def run(command, **kwargs):
    subprocess.run([str(x) for x in command], check=True, **kwargs)


def checkout(url, path, revision, env):
    if not path.exists():
        run(['git', 'clone', url, path], env=env)
    if subprocess.check_output(['git', '-C', str(path), 'status', '--porcelain'], text=True).strip():
        raise RuntimeError(f'Refusing to overwrite modified checkout: {path}')
    run(['git', '-C', path, 'checkout', '--detach', revision], env=env)
    run(['git', '-C', path, 'submodule', 'update', '--init', '--recursive'], env=env)
    return subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', required=True, choices=('hunyuan21', 'trellis2', 'trellis2mlx'))
    p.add_argument('--tool-home', required=True, type=Path)
    p.add_argument('--skip-weights', action='store_true')
    p.add_argument('--check', action='store_true', help='Read-only platform/environment inventory; no downloads')
    args = p.parse_args()
    home = args.tool_home.expanduser().resolve()
    spec = BACKENDS[args.backend]
    blocker = platform_blocker(args.backend)
    if args.check:
        print(json.dumps({'backend': args.backend, 'platform_blocker': blocker,
                          'python_exists': (home / 'venv/bin/python').exists(),
                          'manifest_exists': (home / 'installation.json').exists()}, indent=2))
        return
    if blocker:
        p.error(blocker)
    uv = shutil.which('uv')
    if not uv:
        p.error('uv is required')
    if args.backend == 'trellis2' and not shutil.which('nvcc'):
        p.error('TRELLIS.2 requires CUDA Toolkit (nvcc; upstream recommends 12.4) to build extensions')
    # Prevent accidentally replacing the installed Hunyuan2mv environment.
    if (home / 'Hunyuan3D-2').exists():
        p.error('Use a separate --tool-home, not the existing Hunyuan3D-2mv tool home')
    old = json.loads((home / 'installation.json').read_text()) if (home / 'installation.json').exists() else {}
    if old and old.get('backend') != args.backend:
        p.error('Tool home belongs to a different backend')
    for folder in (home, home / 'tmp', home / 'cache'):
        folder.mkdir(parents=True, exist_ok=True)
    env = backend_environment(home)
    source = home / 'source'
    source_sha = checkout(spec['source'], source, spec['source_revision'], env)
    python = home / 'venv/bin/python'
    if not python.exists():
        run([uv, 'venv', '--python', '3.10' if args.backend == 'trellis2' else '3.11', home / 'venv'], env=env)
    pip = [uv, 'pip', 'install', '--python', python]
    extensions = {}
    if args.backend == 'hunyuan21':
        # Shape only: omit Paint's CUDA rasterizers, web UI and training dependencies.
        run([*pip, *PACKAGES, 'timm==1.0.15'], env=env)
        env['PYTHONPATH'] = str(source / 'hy3dshape')
        probe = 'from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline; from hy3dshape.models.denoisers.hunyuandit import HunYuanDiTPlain'
    elif args.backend == 'trellis2mlx':
        run([*pip, '--editable', source], env=env)
        env['PYTHONPATH'] = str(source)
        probe = 'import mlx.core as mx; from trellmlx.models.dinov3 import extract_features; print(mx.metal.is_available())'
    else:
        run([*pip, 'torch==2.6.0', 'torchvision==0.21.0', '--index-url', 'https://download.pytorch.org/whl/cu124'], env=env)
        run([*pip, 'numpy<3', 'pillow', 'imageio', 'imageio-ffmpeg', 'tqdm', 'easydict',
             'opencv-python-headless', 'ninja', 'trimesh', 'transformers', 'huggingface-hub',
             'safetensors', 'kornia', 'timm', 'scipy', 'setuptools', 'wheel', 'packaging',
             'git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8'], env=env)
        env['PATH'] = str(home / 'venv/bin') + os.pathsep + env['PATH']
        run([*pip, 'flash-attn==2.7.3', '--no-build-isolation'], env=env)
        for name, url, revision in (
            ('nvdiffrast', 'https://github.com/NVlabs/nvdiffrast.git', 'v0.4.0'),
            ('nvdiffrec', 'https://github.com/JeffreyXiang/nvdiffrec.git', 'renderutils'),
            ('CuMesh', 'https://github.com/JeffreyXiang/CuMesh.git', 'main'),
            ('FlexGEMM', 'https://github.com/JeffreyXiang/FlexGEMM.git', 'main'),
        ):
            ext = home / 'extensions' / name
            ext.parent.mkdir(exist_ok=True)
            # First setup resolves upstream extension heads; subsequent installs reuse the recorded commits.
            extensions[name] = checkout(url, ext, old.get('extensions', {}).get(name, revision), env)
            run([*pip, ext, '--no-build-isolation'], env=env)
        run([*pip, source / 'o-voxel', '--no-build-isolation'], env=env)
        env['PYTHONPATH'] = str(source)
        probe = 'from trellis2.pipelines import Trellis2ImageTo3DPipeline; import o_voxel, cumesh, flex_gemm, nvdiffrast'
    run([python, '-c', probe], env=env)
    model_path = old.get('model_path')
    if not args.skip_weights:
        download = """
import json, sys
from pathlib import Path
from huggingface_hub import snapshot_download, hf_hub_download, model_info
spec, home = json.loads(sys.argv[1]), Path(sys.argv[2])
if 'files' in spec:
    for name in spec['files']:
        hf_hub_download(spec['model'], name, revision=spec['model_revision'])
elif 'dependencies' in spec:
    # Check gated encoder first, before downloading the much larger public model.
    from huggingface_hub import get_hf_file_metadata, hf_hub_url
    repo = 'facebook/dinov3-vitl16-pretrain-lvd1689m'
    get_hf_file_metadata(hf_hub_url(repo, 'model.safetensors', revision=spec['dependencies'][repo]))
    for repo, sha in spec['dependencies'].items():
        snapshot_download(repo, revision=sha)
    snapshot_download(spec['model'], revision=spec['model_revision'])
else:
    root = Path(snapshot_download(spec['model'], revision=spec['model_revision']))
    config = json.loads((root / 'pipeline.json').read_text())
    provenance = {}
    for key, value in config['args']['models'].items():
        if value.startswith('ckpts/'):
            config['args']['models'][key] = str(root / value)
        else:
            repo, stem = value.rsplit('/', 1)
            repo, subdir = repo.rsplit('/', 1)
            sha = model_info(repo).sha
            local = snapshot_download(repo, revision=sha, allow_patterns=[subdir+'/'+stem+'.json', subdir+'/'+stem+'.safetensors'])
            config['args']['models'][key] = str(Path(local) / subdir / stem)
            provenance[repo] = sha
    for key in ('image_cond_model', 'rembg_model'):
        repo = config['args'][key]['args']['model_name']
        sha = model_info(repo).sha
        config['args'][key]['args']['model_name'] = snapshot_download(repo, revision=sha)
        provenance[repo] = sha
    target = home / 'model'; target.mkdir(exist_ok=True)
    (target / 'pipeline.json').write_text(json.dumps(config, indent=2)+'\\n')
    (target / 'dependencies.json').write_text(json.dumps(provenance, indent=2)+'\\n')
"""
        run([python, '-c', download, json.dumps(spec), home], env=env)
        if args.backend == 'trellis2':
            model_path = str(home / 'model')
    freeze = subprocess.check_output([uv, 'pip', 'freeze', '--python', str(python)], text=True, env=env)
    (home / 'packages.txt').write_text(freeze)
    write_json(home / 'installation.json', {
        'backend': args.backend, 'source_revision': source_sha,
        'model_revision': spec['model_revision'], 'model': spec['model'],
        'model_path': model_path, 'weights_requested': not args.skip_weights,
        'extensions': extensions, 'capabilities': spec['tracks'],
    })
    print(f'Backend installed: {args.backend}: {home}')


if __name__ == '__main__':
    main()
