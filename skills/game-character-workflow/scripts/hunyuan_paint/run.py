"""Standalone Hunyuan3D Paint 2.1 stage for an existing untextured mesh."""
import argparse,json,os,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from reconstruction_backends import backend_environment,digest
from build_character_reconstruction import reconstruction_device_slot

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('home','mesh','reference','output'):
        parser.add_argument('--'+name,required=True,type=Path)
    parser.add_argument('--lock-home',type=Path,default=Path.home()/'.toolchains/character-reconstruction')
    parser.add_argument('--size',type=int,choices=[256,320,384,512],default=512)
    parser.add_argument('--steps',type=int,default=15)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--texture',type=int,choices=[1024,2048,4096],default=2048)
    parser.add_argument('--bake-only',action='store_true',help='Reuse verified Paint outputs if the UV stage failed')
    a=parser.parse_args()
    home=a.home.resolve()
    out=a.output.resolve()
    if not 1<=a.steps<=100: parser.error('Invalid number of steps')
    out.mkdir(parents=True,exist_ok=True)
    if (out/'painted.glb').exists(): parser.error('Choose a new directory to preserve the exported mesh')
    os.environ.update(backend_environment(home))
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    sys.path.insert(0,str(home/'paint/deps'))
    import surface
    import xatlas
    settings=dict(mesh=str(a.mesh.resolve()),mesh_sha256=digest(a.mesh),reference=str(a.reference.resolve()),
        reference_sha256=digest(a.reference),seed=a.seed,steps=a.steps,size=a.size,
        model_manifest_sha256=digest(home/'paint/models.json'))
    checkpoint=out/'inference.json'
    report=dict(settings=settings,texture_size=a.texture,status='started',xatlas=xatlas.__version__,
                scripts={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')})
    start=time.monotonic()
    try:
        if a.bake_only:
            cached=json.loads(checkpoint.read_text())
            if settings!=cached['settings'] or any(digest(out/k)!=v for k,v in cached['views'].items()):
                raise RuntimeError('Cached views do not match input/settings')
        else:
            if checkpoint.exists(): parser.error('Use --bake-only or specify a new directory')
            from inference import generate
            surface.prepare(a.mesh,a.reference,out,a.size)
            with reconstruction_device_slot(a.lock_home):
                metrics=generate(home,out,a.size,a.steps,a.seed)
            surface.montage(out,'paint-views',['albedo','mr'])
            views={p.name:digest(p) for k in ('albedo','mr') for p in out.glob(k+'-?.png')}
            cached=dict(settings=settings,views=views,model=metrics)
            checkpoint.write_text(json.dumps(cached,indent=2)+'\n')
        report['model']=cached['model']
        surface.bake(a.mesh,out,a.texture)
        report.update(status='complete',mesh_sha256=digest(out/'painted.glb'),
                      export=json.loads((out/'export.json').read_text()))
    except Exception as exc:
        report.update(status='failed',error=repr(exc))
        raise
    finally:
        report['seconds']=time.monotonic()-start
        (out/'run.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__': main()
