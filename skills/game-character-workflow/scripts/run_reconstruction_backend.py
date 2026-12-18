#!/usr/bin/env python3
"""One isolated inference job. Used by benchmark_reconstruction.py with a pinned job JSON."""
from __future__ import annotations
import argparse
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
import traceback
from contextlib import nullcontext
from functools import wraps

from reconstruction_backends import BACKENDS, backend_environment, digest, effective_settings, platform_blocker, write_json
from build_character_reconstruction import reconstruction_device_slot


def synchronize(torch, device):
    if device == 'cuda':
        torch.cuda.synchronize()
    elif device == 'mps':
        torch.mps.synchronize()


def finite_mesh(mesh):
    import numpy as np
    if mesh is None or not len(mesh.faces) or not len(mesh.vertices) or not np.isfinite(mesh.vertices).all():
        raise RuntimeError('No finite nonempty mesh generated')
    return mesh


def mesh_metrics(mesh):
    finite_mesh(mesh)
    import numpy as np
    return {'vertices': len(mesh.vertices), 'triangles': len(mesh.faces),
            'watertight': bool(mesh.is_watertight), 'winding_consistent': bool(mesh.is_winding_consistent),
            'degenerate_triangles': int((mesh.area_faces < 1e-14).sum()),
            'connected_components': len(mesh.split(only_watertight=False)),
            'bounds': mesh.bounds.tolist(),
            'finite_vertices': bool(np.isfinite(mesh.vertices).all())}


def export_raw(mesh, output):
    finite_mesh(mesh)
    mesh.export(output / 'raw_geometry.glb')
    mesh.export(output / 'raw_geometry.obj')


def choose_device(torch, requested):
    if requested == 'auto':
        if sys.platform == 'darwin' and platform.machine() == 'arm64':
            requested = 'mps'  # Do not silently fall back from an unavailable Apple GPU.
        else:
            requested = 'cuda' if torch.cuda.is_available() else 'cpu'
    if requested == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable; run in a GPU-enabled execution context')
    if requested == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    if requested not in ('mps', 'cuda', 'cpu'):
        raise ValueError(f'Unsupported PyTorch device: {requested}')
    return requested


def chunked_sdpa(native, torch, chunk, force_math=False, upcast=False):
    def attention(q, k, v, **kwargs):
        # MPS on torch 2.8 produces large errors for the 4097-token 2.1
        # attention layout in FP16/BF16. Promote once before chunking.
        original_dtype = q.dtype
        if upcast and original_dtype in (torch.float16, torch.bfloat16):
            q, k, v = q.float(), k.float(), v.float()
            mask = kwargs.get('attn_mask')
            if mask is not None and mask.is_floating_point():
                kwargs['attn_mask'] = mask.float()
        context = torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]) if force_math else nullcontext()
        with context:
            # Nontrivial masks/causality need a corresponding offset per query chunk.
            # Leave them native rather than silently changing attention semantics.
            if not chunk or q.shape[-2] <= chunk or kwargs.get('is_causal') or kwargs.get('attn_mask') is not None:
                result = native(q, k, v, **kwargs)
            else:
                result = torch.cat([native(q[..., i:i+chunk, :], k, v, **kwargs)
                                    for i in range(0, q.shape[-2], chunk)], dim=-2)
            return result.to(original_dtype) if upcast else result
    return attention


def configure_hunyuan_attention(backend, torch, device, chunk):
    if backend == 'hunyuan2mv':
        module = importlib.import_module('hy3dgen.shapegen.models.denoisers.hunyuan3ddit')
        module.scaled_dot_product_attention = chunked_sdpa(module.scaled_dot_product_attention, torch, chunk)
    else:
        module = importlib.import_module('hy3dshape.models.denoisers.hunyuandit')
        original = module.F
        # 2.1's actual denoiser is hunyuandit (not the older hunyuan3ddit).
        # Its CUDA context disables math attention. Override only this module's F
        # reference so MPS/CPU calls get an available kernel, without globally patching torch.
        class FunctionalProxy:
            scaled_dot_product_attention = staticmethod(chunked_sdpa(
                original.scaled_dot_product_attention, torch, chunk, force_math=device != 'cuda',
                upcast=device == 'mps'))
            def __getattr__(self, name):
                return getattr(original, name)
        module.F = FunctionalProxy()


def configure_hunyuan_full_schedule(scheduler):
    """Full 2.1 text/image generation must start at sigma index zero.

    Pin the known start explicitly instead of using a device-side floating point
    equality/nonzero lookup. This adapter is for full generation, not img2img.
    Keep the upstream checkout unchanged.
    """
    original = scheduler.set_timesteps

    @wraps(original)
    def set_timesteps(*args, **kwargs):
        result = original(*args, **kwargs)
        if scheduler.timesteps[0].item() != 0:
            raise RuntimeError('Expected a full Hunyuan 2.1 schedule starting at zero')
        scheduler.set_begin_index(0)
        return result

    scheduler.set_timesteps = set_timesteps


def hunyuan(job, home, output, report):
    import torch
    from PIL import Image
    from huggingface_hub import hf_hub_download
    backend = job['backend']
    spec = BACKENDS[backend]
    source = home / ('Hunyuan3D-2' if backend == 'hunyuan2mv' else 'source/hy3dshape')
    sys.path.insert(0, str(source))
    prefix = 'hy3dgen.shapegen' if backend == 'hunyuan2mv' else 'hy3dshape'
    Pipeline = importlib.import_module(prefix + '.pipelines').Hunyuan3DDiTFlowMatchingPipeline
    settings = job['settings']
    device = choose_device(torch, job['device'])
    configure_hunyuan_attention(backend, torch, device, settings['attention_query_chunk'])
    report.update(device=device, torch_version=torch.__version__)
    if device == 'cuda':
        report['gpu_name'] = torch.cuda.get_device_name()
        report['gpu_total_memory_bytes'] = torch.cuda.get_device_properties(0).total_memory
    paths = [hf_hub_download(spec['model'], name, revision=spec['model_revision'], local_files_only=True)
             for name in spec['files']]
    report['weights'] = [{'path': path, 'sha256': digest(path)} for path in paths]
    start = time.monotonic()
    precision = settings.get('precision', 'fp16')
    dtype = {'fp16': torch.float16, 'bf16': torch.bfloat16, 'fp32': torch.float32}[precision]
    pipeline = Pipeline.from_single_file(paths[1], paths[0], device=device,
                                         dtype=torch.float32 if device == 'cpu' else dtype,
                                         use_safetensors=backend == 'hunyuan2mv')
    if backend == 'hunyuan21':
        configure_hunyuan_full_schedule(pipeline.scheduler)
        if device == 'mps':
            report['denoiser_sdpa_precision'] = 'fp32'
        report['scheduler_adapter'] = 'explicit_zero_begin_index_for_full_generation'
    synchronize(torch, device)
    report['load_seconds'] = time.monotonic() - start
    images = {name: Image.open(path).convert('RGBA') for name, path in job['inputs'].items()}
    image = images if backend == 'hunyuan2mv' else images['front']
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    synchronize(torch, device)
    start = time.monotonic()
    def check_latents(index, timestep, result):
        value = result.prev_sample.detach().float().cpu()
        if not torch.isfinite(value).all():
            torch.save(value, output / 'nonfinite_latents.pt')
            raise RuntimeError(f'Nonfinite Hunyuan latents after sampling step {index + 1}')

    options = dict(image=image, num_inference_steps=settings['steps'],
                   guidance_scale=settings['guidance_scale'],
                   octree_resolution=settings['resolution'], num_chunks=settings['chunks'],
                   mc_algo='mc', generator=torch.Generator(device='cpu').manual_seed(job['seed']))
    if backend == 'hunyuan21':
        latents = pipeline(**options, output_type='latent', callback=check_latents, callback_steps=1)
        torch.save(latents.detach().cpu(), output / 'shape_latents.pt')
        report['latent_checkpoint_sha256'] = digest(output / 'shape_latents.pt')
        # Preserve sampling output before extraction, and decode the VAE in FP32
        # to avoid half-precision field overflow. No new diffusion run is needed
        # if a later extraction stage needs correction.
        pipeline.vae.to(dtype=torch.float32)
        report['vae_decode_precision'] = 'fp32'
        with torch.no_grad():
            mesh = pipeline._export(latents.float(), output_type='trimesh',
                                    octree_resolution=settings['resolution'],
                                    num_chunks=settings['chunks'], mc_algo='mc')[0]
    else:
        mesh = pipeline(**options)[0]
    synchronize(torch, device)
    report['generation_seconds'] = time.monotonic() - start
    if device == 'cuda':
        report['peak_cuda_allocated_bytes'] = torch.cuda.max_memory_allocated()
    report['measurement_scope'] = 'shape_inference_and_surface_extraction'
    export_raw(mesh, output)
    return mesh


def trellis_cuda(job, home, output, report):
    import torch
    import trimesh
    from PIL import Image
    sys.path.insert(0, str(home / 'source'))
    from trellis2.pipelines import Trellis2ImageTo3DPipeline
    device = choose_device(torch, 'cuda')
    report.update(device=device, torch_version=torch.__version__)
    if device == 'cuda':
        report['gpu_name'] = torch.cuda.get_device_name()
        report['gpu_total_memory_bytes'] = torch.cuda.get_device_properties(0).total_memory
    model = home / 'model'
    if not (model / 'pipeline.json').is_file():
        raise RuntimeError('Pinned TRELLIS.2 model configuration missing; run the backend installer with weights')
    report['model_config_sha256'] = digest(model / 'pipeline.json')
    report['dependency_revisions'] = json.loads((model / 'dependencies.json').read_text())
    start = time.monotonic()
    pipeline = Trellis2ImageTo3DPipeline.from_pretrained(str(model))
    pipeline.cuda()
    torch.cuda.synchronize()
    report['load_seconds'] = time.monotonic() - start
    settings = job['settings']
    params = {'steps': settings['steps']}
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    result = pipeline.run(Image.open(job['inputs']['front']), seed=job['seed'],
                          sparse_structure_sampler_params=params, shape_slat_sampler_params=params,
                          tex_slat_sampler_params=params, pipeline_type=settings['pipeline_type'],
                          max_num_tokens=settings['max_num_tokens'])[0]
    torch.cuda.synchronize()
    report['generation_seconds'] = time.monotonic() - start
    report['measurement_scope'] = 'shape_and_texture_inference_and_decode'  # Upstream run always generates both.
    raw = trimesh.Trimesh(result.vertices.detach().cpu().numpy(), result.faces.detach().cpu().numpy(), process=False)
    export_raw(raw, output)
    # Preserve attributes and coordinates before any simplification or baking.
    torch.save({'vertices': result.vertices.cpu(), 'faces': result.faces.cpu(), 'attrs': result.attrs.cpu(),
                'coords': result.coords.cpu(), 'layout': result.layout, 'voxel_size': result.voxel_size},
               output / 'raw_voxel.pt')
    if job['track'] == 'native-pbr':
        import o_voxel
        start = time.monotonic()
        glb = o_voxel.postprocess.to_glb(
            vertices=result.vertices, faces=result.faces, attr_volume=result.attrs,
            coords=result.coords, attr_layout=result.layout, voxel_size=result.voxel_size,
            aabb=[[-0.5]*3, [0.5]*3], decimation_target=settings['decimation_target'],
            texture_size=settings['texture_size'], remesh=True, remesh_band=1, remesh_project=0,
            verbose=True)
        glb.export(str(output / 'asset.glb'))
        torch.cuda.synchronize()
        report['finishing_seconds'] = time.monotonic() - start
    report['peak_cuda_allocated_bytes'] = torch.cuda.max_memory_allocated()
    return raw


def mlx_arguments(job, output):
    settings = job['settings']
    args = ['generate.py', '--image', job['inputs']['front'], '--output', str(output / 'asset.glb'),
            '--seed', str(job['seed']), '--steps', str(settings['steps']),
            '--resolution', str(settings['resolution']), '--max-tokens', str(settings['max_tokens']),
            '--target-faces', str(settings['target_faces']), '--texture-size', str(settings['texture_size']),
            '--no-rembg', '--simplify-first', '--no-hole-fill', '--repair-exterior-surface',
            '--save-checkpoints', str(output / 'checkpoints')]
    if settings['resolution'] == 512:
        args.append('--no-cascade')
    if job['track'] == 'geometry':
        args += ['--stop-after-stage', 'mesh_raw']
    return args


def trellis_mlx(job, home, output, report):
    import mlx.core as mx
    import numpy as np
    import trimesh
    source = home / 'source'
    sys.path.insert(0, str(source))
    from trellmlx.models.dinov3 import extract_features
    if not mx.metal.is_available():
        raise RuntimeError('MLX Metal unavailable; run in a GPU-enabled execution context')
    spec = BACKENDS['trellis2mlx']
    from huggingface_hub import snapshot_download
    # Verify all required snapshots locally before allocating model memory.
    roots = {repo: snapshot_download(repo, revision=sha, local_files_only=True)
             for repo, sha in {spec['model']: spec['model_revision'], **spec['dependencies']}.items()}
    dino_root = roots['facebook/dinov3-vitl16-pretrain-lvd1689m']
    # The pinned upstream CLI hardcodes its HF cache root. Redirect that literal in memory;
    # keep the checkout clean and record exactly which adapter was used. No HOME modification.
    entry = source / 'generate.py'
    original = entry.read_text()
    if original.count('~/.cache/huggingface/hub/') != 2:
        raise RuntimeError('Upstream cache locations changed; review the adapter before running')
    code = original.replace('~/.cache/huggingface/hub/', str(home / 'cache/huggingface/hub') + '/')
    namespace = {'__name__': '_character_trellis2mlx', '__file__': str(entry)}
    exec(compile(code, str(entry), 'exec'), namespace)
    # Force native MLX DINO with the pinned encoder; no silent PyTorch or random-conditioning fallback.
    def native_features(image_path, resolution=512):
        from PIL import Image
        image = Image.open(image_path).convert('RGBA')
        background = Image.new('RGBA', image.size, (0, 0, 0, 255))
        background.alpha_composite(image)
        prepared = output / 'conditioning-front.png'
        background.convert('RGB').save(prepared)
        report['conditioning_sha256'] = digest(prepared)
        return extract_features(str(prepared), image_size=resolution, weights_path=dino_root)
    namespace['_extract_image_features'] = native_features
    report['metal_device'] = mx.metal.device_info()
    report.update(device='mlx', mlx_version=importlib.import_module('mlx.core').__version__
                  if hasattr(mx, '__version__') else importlib.metadata.version('mlx'),
                  dependency_revisions=spec['dependencies'], upstream_cli_sha256=digest(entry),
                  cli_arguments=mlx_arguments(job, output),
                  measurement_scope='cli_load_shape_inference_and_extraction' if job['track'] == 'geometry'
                  else 'cli_load_shape_texture_inference_cleanup_bake_export')
    previous_argv = sys.argv
    start = time.monotonic()
    try:
        sys.argv = report['cli_arguments']
        namespace['main']()
    finally:
        sys.argv = previous_argv
    mx.synchronize()
    report['generation_seconds'] = time.monotonic() - start
    report['peak_mlx_memory_bytes'] = mx.get_peak_memory()
    with np.load(output / 'checkpoints/mesh_raw.npz', allow_pickle=False) as arrays:
        mesh = trimesh.Trimesh(arrays['vertices'], arrays['faces'], process=False)
    export_raw(mesh, output)
    return mesh


def check_installation(job, home):
    backend = job['backend']
    spec = BACKENDS[backend]
    source = home / ('Hunyuan3D-2' if backend == 'hunyuan2mv' else 'source')
    sha = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    if sha != spec['source_revision']:
        raise RuntimeError(f'Source revision differs from pinned backend: {sha}')
    dirty = subprocess.check_output(['git', '-C', str(source), 'status', '--porcelain'], text=True).strip()
    if dirty:
        raise RuntimeError('Upstream checkout has local modifications; cannot claim pinned provenance')
    manifest_path = home / 'installation.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('model_revision') != spec['model_revision']:
        raise RuntimeError('Installed model revision differs from backend specification')
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job', type=Path, required=True)
    args = p.parse_args()
    job = json.loads(args.job.read_text())
    backend = job['backend']
    spec = BACKENDS[backend]
    output = Path(job['output']).resolve()
    home = Path(job['tool_home']).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'run.json').exists():
        p.error('Refusing to overwrite an existing run')
    report = {'schema_version': 1, 'status': 'started', 'job': job,
              'source_revision': spec['source_revision'], 'model_revision': spec['model_revision'],
              'worker_sha256': digest(__file__), 'host': {'system': platform.system(),
              'machine': platform.machine(), 'processor': platform.processor(), 'python': sys.version},
              'visual_review': 'pending', 'engine_validation': 'not_run'}
    start = time.monotonic()
    try:
        job['settings'] = effective_settings(backend, job['settings'])
        blocker = platform_blocker(backend, job['device'])
        if blocker:
            raise RuntimeError(blocker)
        if job['track'] not in spec['tracks']:
            raise ValueError(f"Unsupported track: {job['track']}")
        from PIL import Image
        for name, path in job['inputs'].items():
            with Image.open(path) as image:
                if 'A' not in image.getbands():
                    raise ValueError(f'Provide an already masked RGBA image: {name}')
                low, high = image.getchannel('A').getextrema()
                if low == 255 or high <= 127:
                    raise ValueError(f'Image has no usable foreground/background mask: {name}')
            if digest(path) != job['input_sha256'][name]:
                raise RuntimeError(f'Input changed: {name}')
        os.environ.update(backend_environment(home))
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
        report['installation'] = check_installation(job, home)
        # Shared lock across ALL backends, including separately launched suites.
        with reconstruction_device_slot(Path(job['lock_home'])):
            generation_start = time.monotonic()
            report['queue_seconds'] = generation_start - start
            mesh = {'hunyuan2mv': hunyuan, 'hunyuan21': hunyuan,
                    'trellis2': trellis_cuda, 'trellis2mlx': trellis_mlx}[backend](job, home, output, report)
            report['active_seconds'] = time.monotonic() - generation_start
        report['raw_mesh'] = mesh_metrics(mesh)
        import trimesh
        exported = output / ('asset.glb' if job['track'] == 'native-pbr' else 'raw_geometry.glb')
        scene = trimesh.load(exported, force='scene', process=False)
        geometry = list(scene.geometry.values())
        if not geometry:
            raise RuntimeError('Exported GLB contains no geometry')
        for part in geometry:
            finite_mesh(part)
        report['export'] = {'path': str(exported), 'triangles': sum(len(m.faces) for m in geometry),
                            'geometries': len(geometry), 'bytes': exported.stat().st_size}
        report['artifacts'] = {path.name: {'sha256': digest(path), 'bytes': path.stat().st_size}
                               for path in output.iterdir() if path.suffix in ('.glb', '.obj', '.pt')}
        report['status'] = 'complete'
    except BaseException as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        traceback.print_exc()
    finally:
        report['wall_seconds'] = time.monotonic() - start
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report['peak_process_rss_bytes'] = rss if sys.platform == 'darwin' else rss * 1024
        write_json(output / 'run.json', report)
    if report['status'] != 'complete':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
