"""Run Tencent's released 2.1 Paint UNet and VAE with local weights on Apple MPS."""
import gc,json,os,sys,subprocess,tempfile,time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from diffusers import AutoencoderKL,DDIMScheduler,UniPCMultistepScheduler
from transformers import CLIPTokenizer,CLIPImageProcessor,CLIPTextModel
from reconstruction_backends import BACKENDS,digest
from run_reconstruction_backend import chunked_sdpa

def load_classes(home):
    # Import the inference modules from the pinned checkout only. Omit training
    # imports (Lightning) and adapt hardcoded CUDA transfers in a private copy.
    source=home/'source'
    sha=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
    if sha!=BACKENDS['hunyuan21']['source_revision'] or subprocess.check_output(
        ['git','-C',str(source),'status','--porcelain','--','hy3dpaint']):
        raise RuntimeError('Expected the clean pinned Tencent paint source')
    with tempfile.TemporaryDirectory(dir=home/'tmp') as tmp:
        pkg=Path(tmp)/'paint21_local'
        (pkg/'unet').mkdir(parents=True)
        for folder in (pkg,pkg/'unet'):
            (folder/'__init__.py').touch()
        changes={
            'pipeline.py': [('.half().to("cuda")','.to(device=self.vae.device, dtype=self.unet.dtype)'),
                            ('return latents\n','return latents.to(self.unet.dtype)\n'),
                            ('self.vae.decode(latents /','self.vae.decode(latents.to(self.vae.dtype) /')],
            'unet/attn_processor.py':[('.to("cuda:0")','.to(hidden_states.device)')],
            'unet/modules.py':[('UNet2DConditionModel(**config)','UNet2DConditionModel.from_config(config)'),
                               ('position = position.half()', 'position = position.float().clone()')]
        }
        for file,replacements in changes.items():
            code=(source/'hy3dpaint/hunyuanpaintpbr'/file).read_text()
            for before,after in replacements:
                if before not in code: raise RuntimeError('Source mismatch: '+before)
                code=code.replace(before,after)
            (pkg/file).write_text(code)
        sys.path.insert(0,tmp)
        try:
            from paint21_local.pipeline import HunyuanPaintPipeline
            from paint21_local.unet.modules import UNet2p5DConditionModel,Dino_v2
            from paint21_local.unet import attn_processor
        finally:
            sys.path.remove(tmp)
    # Scope the numerical workaround to the custom Paint attention processors.
    functional=attn_processor.F
    class Functions:
        @staticmethod
        def scaled_dot_product_attention(q,k,v,**kwargs):
            # Bound the score matrix, keeping all keys and values for every query.
            chunk=max(32,min(2048,96*1024*1024//(q.shape[0]*q.shape[1]*k.shape[-2])))
            apply=chunked_sdpa(functional.scaled_dot_product_attention,torch,chunk,
                               force_math=True,upcast=True)
            # The MPS kernel can truncate a double-width value tensor to the
            # query width. The two halves share the exact same attention matrix.
            if v.size(-1)==2*q.size(-1):
                return torch.cat([apply(q,k,s.contiguous(),**kwargs)
                                  for s in v.chunk(2,dim=-1)],dim=-1)
            return apply(q,k,v,**kwargs)
        def __getattr__(self,name): return getattr(functional,name)
    attn_processor.F=Functions()
    return HunyuanPaintPipeline,UNet2p5DConditionModel,Dino_v2

def weights(home):
    data=json.loads((home/'paint/models.json').read_text())
    for name,model in data['weights'].items():
        folder=Path(model['folder'])
        root=folder.parent if name=='paint' else folder
        for path,info in model['files'].items():
            if digest(root/path)!=info['sha256']: raise RuntimeError('Weights changed: '+path)
    return data['weights']

@torch.inference_mode()
def generate(home,out,size,steps,seed):
    if not torch.backends.mps.is_available(): raise RuntimeError('Apple MPS unavailable')
    device='mps'
    dtype=torch.float32
    torch.manual_seed(seed)
    np.random.seed(seed)
    models=weights(home)
    pipeline_cls,unet_cls,dino_cls=load_classes(home)
    root=Path(models['paint']['folder'])
    ref=Image.open(out/'reference.png').convert('RGB')
    print('Encoding reference with DINOv2 giant',flush=True)
    encoder=dino_cls(models['dino']['folder']).eval().float().to(device)
    hidden=encoder(ref).to(dtype)
    if not torch.isfinite(hidden).all(): raise ValueError('Invalid reference conditioning')
    print('DINOv2',tuple(hidden.shape),flush=True)
    del encoder
    gc.collect()
    torch.mps.empty_cache()
    print('Loading Tencent Paint 2.1 with strict UNet weights',flush=True)
    unet=unet_cls.from_pretrained(str(root/'unet'),torch_dtype=dtype).eval().to(device)
    vae=AutoencoderKL.from_pretrained(str(root/'vae'),local_files_only=True,torch_dtype=torch.float32).eval().to(device)
    vae.enable_slicing()
    scheduler=DDIMScheduler.from_pretrained(str(root/'scheduler'),local_files_only=True)
    scheduler=UniPCMultistepScheduler.from_config(scheduler.config,timestep_spacing='trailing')
    pipe=pipeline_cls(vae=vae,unet=unet,scheduler=scheduler,
        text_encoder=CLIPTextModel.from_pretrained(str(root/'text_encoder'),local_files_only=True,torch_dtype=dtype).eval().to(device),
        tokenizer=CLIPTokenizer.from_pretrained(str(root/'tokenizer'),local_files_only=True),
        feature_extractor=CLIPImageProcessor.from_pretrained(str(root/'feature_extractor'),local_files_only=True))
    pipe.eval()
    pipe.set_progress_bar_config(disable=True)
    assert pipe.unet.pbr_setting==['albedo','mr'] and pipe.unet.use_dino
    def views(key):
        return [[Image.open(out/f'{key}-{i}.png').convert('RGB') for i in range(6)]]
    start=time.monotonic()
    def step(pipeline,index,timestep,params):
        z=params['latents'].detach().float().cpu()
        if not torch.isfinite(z).all(): raise ValueError(f'Invalid Paint latents at {index}')
        print(f'Paint step {index+1}/{steps} std={z.std().item():.4f} elapsed={time.monotonic()-start:.1f}s',flush=True)
        if index+1==steps: torch.save(z,out/'paint-latents.pt')
        return {}
    print('Starting six-view Paint diffusion',flush=True)
    result=pipe([ref],num_inference_steps=steps,prompt='high quality',guidance_scale=3.,
                width=size,height=size,num_in_batch=6,images_normal=views('normal'),
                images_position=views('position'),dino_hidden_states=hidden,
                generator=torch.Generator('cpu').manual_seed(seed),callback_on_step_end=step).images
    if len(result)!=12: raise RuntimeError('Expected six albedo and six MR views')
    for i,img in enumerate(result):
        key='albedo' if i<6 else 'mr'
        if img.size!=(size,size) or np.asarray(img).std()<.2: raise ValueError(f'Invalid view {i}')
        img.convert('RGB').save(out/f'{key}-{i%6}.png')
    return dict(revisions={k:m['revision'] for k,m in models.items()},torch=torch.__version__,
                device=device,unet='fp32',custom_attention='fp32',vae='fp32',views=6)
