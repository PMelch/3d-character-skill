"""Exercise tensor layouts, CFG, VAE and scheduler with tiny random weights, no asset output."""
import sys,os,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from reconstruction_backends import backend_environment
from build_character_reconstruction import reconstruction_device_slot
home=Path(sys.argv[1]).resolve()
os.environ.update(backend_environment(home))
os.environ['HF_HUB_OFFLINE']='1'
from inference import load_classes
from PIL import Image
from diffusers import UNet2DConditionModel,AutoencoderKL,UniPCMultistepScheduler,DDIMScheduler

with reconstruction_device_slot(Path.home()/'.toolchains/character-reconstruction'),torch.inference_mode():
    cls,wrapper,_=load_classes(home)
    torch.manual_seed(0)
    net=UNet2DConditionModel(sample_size=8,block_out_channels=(64,64,64,64),
        layers_per_block=1,attention_head_dim=(1,1,1,1),cross_attention_dim=1024)
    unet=wrapper(net)
    unet.unet.conv_in=torch.nn.Conv2d(12,64,3,padding=1)
    dtype=getattr(torch,sys.argv[2] if len(sys.argv)>2 else 'float32')
    unet=unet.eval().to(dtype=dtype,device='mps')
    vae=AutoencoderKL(block_out_channels=(32,32,32,32),down_block_types=('DownEncoderBlock2D',)*4,
                  up_block_types=('UpDecoderBlock2D',)*4,sample_size=64).eval().to('mps')
    vae.enable_slicing()
    sched=next((home/'cache/huggingface/hub').glob('models--tencent--Hunyuan3D-2.1/snapshots/*/hunyuan3d-paintpbr-v2-1/scheduler'))
    scheduler=UniPCMultistepScheduler.from_config(DDIMScheduler.from_pretrained(str(sched)).config,timestep_spacing='trailing')
    def check(module,args,out):
        x=out[0] if isinstance(out,tuple) else out
        if torch.is_tensor(x) and not torch.isfinite(x.cpu()).all():
            raise RuntimeError(f'nonfinite values from {module.__class__.__name__}')
    if 'debug' in sys.argv:
        for name,module in unet.named_modules():
            def trace(m,args,output,path=name):
                try: check(m,args,output)
                except RuntimeError:
                    print('Failed module',path,'input',[(tuple(x.shape),x.dtype,torch.isfinite(x.cpu()).all().item()) for x in args if torch.is_tensor(x)],flush=True)
                    raise
            module.register_forward_hook(trace)
    else:
        unet.register_forward_hook(check)
    def check_step(p,i,t,kw):
        assert torch.isfinite(kw['latents'].cpu()).all(),i
        return {}
    pipe=cls(vae,None,None,unet,scheduler,None)
    pipe.eval()
    example=Image.new('RGB',(64,64),(128,96,44))
    output=pipe([example],num_inference_steps=2,guidance_scale=3.,width=64,height=64,num_in_batch=6,
        images_normal=[[example]*6],images_position=[[example]*6],
        dino_hidden_states=torch.zeros((1,257,1536),device='mps',dtype=dtype),
        generator=torch.Generator('cpu').manual_seed(0),callback_on_step_end=check_step,output_type='pt').images
    assert torch.isfinite(output.cpu()).all()
    assert tuple(output.shape)==(12,3,64,64)
    print('MPS layout test passed, 12 views using random miniature weights')
