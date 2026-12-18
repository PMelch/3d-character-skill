"""Fetch pinned inference weights only. No project assets are transmitted."""
import os,sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from reconstruction_backends import BACKENDS,backend_environment,digest
home=Path(sys.argv[1]).resolve()
dest=home/'paint'
dest.mkdir(exist_ok=True)
os.environ.update(backend_environment(home))
os.environ['HF_HUB_DOWNLOAD_TIMEOUT']='120'
from huggingface_hub import hf_hub_download,model_info
spec=BACKENDS['hunyuan21']
repo=spec['model']
prefix='hunyuan3d-paintpbr-v2-1/'
manifest={'source_revision':spec['source_revision'],'weights':{}}
for tag,repo_id,rev in [('paint',repo,spec['model_revision']),('dino','facebook/dinov2-giant','611a9d42f2335e0f921f1e313ad3c1b7178d206d')]:
    meta=model_info(repo_id,revision=rev,files_metadata=True,token=False)
    assert meta.sha==rev
    files={}
    for f in meta.siblings:
        name=f.rfilename
        if tag=='paint':
            if not name.startswith(prefix) or name.endswith(('.md','.py')): continue
        elif name not in ('config.json','preprocessor_config.json','model.safetensors'): continue
        print('Fetching',repo_id,name,f.size,flush=True)
        p=Path(hf_hub_download(repo_id,name,revision=rev,token=False))
        sha=digest(p)
        if p.stat().st_size!=f.size or (f.lfs and sha!=f.lfs.sha256):
            raise RuntimeError(f'Checksum failed for {name}')
        files[name]=dict(bytes=f.size,sha256=sha)
        folder=p.parents[len(Path(name).parts)-1]
    manifest['weights'][tag]=dict(repo=repo_id,revision=rev,folder=str(folder/(prefix if tag=='paint' else '')),files=files)
    print(tag,'verified',len(files),'files',flush=True)
(dest/'models.json').write_text(json.dumps(manifest,indent=2)+'\n')
