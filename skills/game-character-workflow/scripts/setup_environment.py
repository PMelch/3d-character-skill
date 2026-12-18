#!/usr/bin/env python3
"""Portable setup controller. No ML imports, downloads or account changes during doctor."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from reconstruction_backends import BACKENDS, backend_environment, platform_blocker

SCRIPTS = Path(__file__).resolve().parent
DEFAULT_ROOT = Path(os.environ.get('CHARACTER_TOOL_ROOT', str(Path.home()/'.local/share/3d-character-skill')))


def blender_path(explicit=None):
    requested = explicit or os.environ.get('BLENDER')
    if requested:
        path = shutil.which(requested) or requested
        return str(Path(path).expanduser().resolve()) if Path(path).expanduser().is_file() else None
    path = shutil.which('blender')
    if path:
        return path
    candidate = Path('/Applications/Blender.app/Contents/MacOS/Blender')
    return str(candidate) if platform.system() == 'Darwin' and candidate.is_file() else None


def interpreter(home):
    return home / ('venv/Scripts/python.exe' if os.name == 'nt' else 'venv/bin/python')


def doctor(root, blender=None):
    return {'platform':platform.system(),'architecture':platform.machine(),'python':sys.version.split()[0],
            'native_inference_supported':os.name != 'nt',
            'tool_root':str(root), 'tools':{name:shutil.which(name) for name in ('git','uv','nvcc','nvidia-smi')},
            'blender':blender_path(blender),
            'backends':{name:{'platform_blocker':('Use WSL2/Linux for inference; native Windows is not qualified.' if os.name == 'nt' else platform_blocker(name)),
                               'python_exists':interpreter(root/name).is_file(),
                               'manifest_exists':(root/name/'installation.json').is_file()}
                        for name in BACKENDS},
            'scope':'Inventory only; not a GPU, account, weights or reconstruction test.'}


def command_for(backend, root, runtime_only=False):
    if os.name == 'nt':
        raise ValueError('Inference installers use POSIX/locking. Run this command inside WSL2/Linux; native Windows is not qualified.')
    blocker = platform_blocker(backend)
    if blocker:
        raise ValueError(blocker)
    file = 'install_character_reconstruction.py' if backend == 'hunyuan2mv' else 'install_reconstruction_backend.py'
    cmd = [sys.executable,str(SCRIPTS/file),'--tool-home',str(root/backend)]
    if backend != 'hunyuan2mv':
        cmd += ['--backend',backend]
    if runtime_only:
        cmd.append('--skip-weights')
    return cmd


def runtime_command(backend, root, code, arguments=()):
    home = root/backend
    python = interpreter(home)
    if not python.is_file():
        raise ValueError(f'Install the runtime first: {python}')
    env = backend_environment(home)
    source = home/('Hunyuan3D-2' if backend=='hunyuan2mv' else 'source/hy3dshape' if backend=='hunyuan21' else 'source')
    env['PYTHONPATH'] = str(source)
    env['HF_HUB_ETAG_TIMEOUT'] = '15'
    return subprocess.run([str(python),'-c',code,*map(str,arguments)],env=env,check=False).returncode


AUTH_CODE = r'''
import json
from huggingface_hub import get_token, HfApi, get_hf_file_metadata, hf_hub_url
from huggingface_hub.errors import HfHubHTTPError
report={'authenticated':False,'dinov3':'not_checked'}
try:
    if not get_token():
        report['action']='Run auth --interactive in a local terminal, then request the exact ViT-L/16 model.'
    else:
        HfApi().whoami();report['authenticated']=True
        try:
            get_hf_file_metadata(hf_hub_url('facebook/dinov3-vitl16-pretrain-lvd1689m','model.safetensors'))
            report['dinov3']='accessible'
        except HfHubHTTPError as exc:
            reason=exc.response.headers.get('x-error-message','').lower()
            report['dinov3']='approval_pending' if 'awaiting' in reason else 'access_denied'
            report['http_status']=exc.response.status_code
except HfHubHTTPError as exc:
    report['http_status']=exc.response.status_code
except Exception as exc:
    report['error_type']=type(exc).__name__
print(json.dumps(report,indent=2))
raise SystemExit(0 if report['authenticated'] and report['dinov3']=='accessible' else 2)
'''

VERIFY_CODE = r'''
import json,sys
from pathlib import Path
from huggingface_hub import snapshot_download, HfApi
sys.path.insert(0,sys.argv[1])
from reconstruction_backends import BACKENDS,digest
name,home,online=sys.argv[2],Path(sys.argv[3]),sys.argv[4]=='1'
spec=BACKENDS[name]
repos={spec['model']:spec['model_revision'],**spec.get('dependencies',{})}
if name=='trellis2':
    path=home/'model/dependencies.json'
    if path.exists():repos.update(json.loads(path.read_text()))
files=[]
for repo,revision in repos.items():
    root=Path(snapshot_download(repo,revision=revision,local_files_only=True))
    metadata={s.rfilename:s for s in HfApi().model_info(repo,revision=revision,files_metadata=True).siblings} if online else {}
    required=spec['files'] if repo==spec['model'] and 'files' in spec else [str(p.relative_to(root)) for p in root.rglob('*.safetensors') if p.is_file()]
    if not required:raise RuntimeError('No downloaded tensor files for '+repo)
    for relative in required:
        p=root/relative
        if not p.is_file():raise RuntimeError('Missing model file: '+relative)
        entry={'repo':repo,'revision':revision,'file':relative,'bytes':p.stat().st_size}
        if online:
            meta=metadata[relative]
            if meta.size!=p.stat().st_size:raise RuntimeError('Size mismatch: '+relative)
            if meta.lfs:
                sha=digest(p)
                if sha!=meta.lfs.sha256:raise RuntimeError('SHA256 mismatch: '+relative)
                entry['sha256']=sha
        files.append(entry)
print(json.dumps({'status':'verified','method':'official LFS SHA256 and size' if online else 'local file presence only','files':files,'reconstruction_tested':False},indent=2))
'''

PROBE_CODE = r'''
import sys,json
name=sys.argv[1]
if name=='trellis2mlx':
    import mlx.core as mx
    from trellmlx.models.dinov3 import extract_features
    if not mx.metal.is_available():raise RuntimeError('Metal unavailable in this execution context')
    a=mx.ones((2,2));result=(a@a).tolist();device='mlx'
else:
    import torch
    if name=='hunyuan21':
        from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
        from hy3dshape.models.denoisers.hunyuandit import HunYuanDiTPlain
    elif name=='hunyuan2mv':
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    else:
        from trellis2.pipelines import Trellis2ImageTo3DPipeline
        import o_voxel,cumesh,flex_gemm,nvdiffrast
    if sys.platform=='darwin':
        if not torch.backends.mps.is_available():raise RuntimeError('MPS unavailable in this execution context')
        device='mps'
    elif torch.cuda.is_available():device='cuda'
    else:device='cpu'
    if name=='trellis2' and device!='cuda':raise RuntimeError('CUDA required')
    a=torch.ones((2,2),device=device);result=(a@a).cpu().tolist()
assert result==[[2.,2.],[2.,2.]]
print(json.dumps({'status':'passed','device':device,'scope':'Runtime import and matrix computation only; no reconstruction.'},indent=2))
'''


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tool-root',type=Path,default=DEFAULT_ROOT)
    sub=parser.add_subparsers(dest='action',required=True)
    check=sub.add_parser('doctor');check.add_argument('--blender')
    install=sub.add_parser('install');install.add_argument('--backend',choices=BACKENDS,required=True)
    install.add_argument('--runtime-only',action='store_true');install.add_argument('--paint',action='store_true')
    auth=sub.add_parser('auth');auth.add_argument('--backend',choices=BACKENDS,default='trellis2mlx')
    auth.add_argument('--interactive',action='store_true')
    for name in ('probe','verify-weights'):
        child=sub.add_parser(name);child.add_argument('--backend',choices=BACKENDS,required=True)
        if name=='verify-weights':child.add_argument('--online-checksums',action='store_true')
    args=parser.parse_args(argv);root=args.tool_root.expanduser().resolve()
    try:
        if args.action=='doctor':print(json.dumps(doctor(root,args.blender),indent=2));return 0
        backend=args.backend
        if args.action=='install':
            if not shutil.which('uv') or not shutil.which('git'):
                raise ValueError('Install Git and uv first; see references/setup.md for OS-specific commands.')
            if args.paint and (backend!='hunyuan21' or platform.system()!='Darwin' or platform.machine()!='arm64'):
                raise ValueError('Bundled Paint adapter is qualified only for Hunyuan21 on Apple Silicon.')
            subprocess.run(command_for(backend,root,args.runtime_only),check=True)
            if args.paint:
                home=root/backend
                subprocess.run(['uv','pip','install','--python',str(interpreter(home)), '--target',str(home/'paint/deps'),'--no-deps','xatlas==0.0.11'],check=True)
                if not args.runtime_only:
                    subprocess.run([str(interpreter(home)),str(SCRIPTS/'hunyuan_paint/install.py'),str(home)],check=True)
            return 0
        if args.action=='auth' and args.interactive:
            if not sys.stdin.isatty():
                raise ValueError('Run auth --interactive yourself in a local terminal. Never paste the token into chat.')
            home=root/backend;python=interpreter(home)
            executable=python.parent/('hf.exe' if os.name=='nt' else 'hf')
            if not executable.is_file():raise ValueError('Install the runtime first (--runtime-only).')
            return subprocess.run([str(executable),'auth','login'],env=backend_environment(home),check=False).returncode
        if args.action=='auth':return runtime_command(backend,root,AUTH_CODE)
        if args.action=='probe':return runtime_command(backend,root,PROBE_CODE,[backend])
        return runtime_command(backend,root,VERIFY_CODE,[SCRIPTS,backend,root/backend,'1' if args.online_checksums else '0'])
    except (ValueError,OSError,subprocess.CalledProcessError) as exc:
        print(json.dumps({'status':'blocked','reason':str(exc)},indent=2),file=sys.stderr)
        return 2


if __name__=='__main__':
    raise SystemExit(main())
