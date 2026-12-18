"""Backend identities and settings, importable without ML dependencies."""
from pathlib import Path
import hashlib
import json
import os
import platform
import re

BACKENDS = {
    'hunyuan2mv': {
        'source': 'https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git',
        'source_revision': 'f8db63096c8282cb27354314d896feba5ba6ff8a',
        'model': 'tencent/Hunyuan3D-2mv',
        'model_revision': '3a761b539b29fe4ff64714813aa9560fd66f5de0',
        'files': ['hunyuan3d-dit-v2-mv/config.yaml', 'hunyuan3d-dit-v2-mv/model.fp16.safetensors'],
        'settings': {'steps': 30, 'resolution': 192, 'chunks': 2000, 'guidance_scale': 5.0,
                     'attention_query_chunk': 1024},
        'tracks': ['geometry'], 'input_mode': 'multiview',
    },
    'hunyuan21': {
        'source': 'https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git',
        'source_revision': '82920d643c0dc2f7bfd7255f45f62d386edfe60c',
        'model': 'tencent/Hunyuan3D-2.1',
        'model_revision': '0b94677654c57bb9a6b6845cd7b704ccf551d327',
        'files': ['hunyuan3d-dit-v2-1/config.yaml', 'hunyuan3d-dit-v2-1/model.fp16.ckpt'],
        'settings': {'steps': 30, 'resolution': 192, 'chunks': 2000, 'guidance_scale': 5.0,
                     'attention_query_chunk': 1024, 'precision': 'fp16'},
        'tracks': ['geometry'], 'input_mode': 'single',
    },
    'trellis2': {
        'source': 'https://github.com/microsoft/TRELLIS.2.git',
        'source_revision': '75fbf0183001ed9876c8dbb35de6b68552ee08bd',
        'model': 'microsoft/TRELLIS.2-4B',
        'model_revision': 'af44b45f2e35a493886929c6d786e563ec68364d',
        'settings': {'pipeline_type': '512', 'steps': 12, 'max_num_tokens': 49152,
                     'texture_size': 2048, 'decimation_target': 1000000},
        'tracks': ['geometry', 'native-pbr'], 'input_mode': 'single',
    },
}

BACKENDS['trellis2mlx'] = {
    'source': 'https://github.com/lyonsno/trellis2mlx.git',
    'source_revision': '449bfbc011401fe03d684a01f0b1068bfe8f6ceb',
    'model': BACKENDS['trellis2']['model'],
    'model_revision': BACKENDS['trellis2']['model_revision'],
    'dependencies': {
        'microsoft/TRELLIS-image-large': '25e0d31ffbebe4b5a97464dd851910efc3002d96',
        'facebook/dinov3-vitl16-pretrain-lvd1689m': 'ea8dc2863c51be0a264bab82070e3e8836b02d51',
    },
    'settings': {'resolution': 512, 'steps': 12, 'max_tokens': 49152,
                 'target_faces': 100000, 'texture_size': 2048},
    'tracks': ['geometry', 'native-pbr'], 'input_mode': 'single',
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def safe_id(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', value):
        raise ValueError(f'Invalid identifier: {value!r}')
    return value


def effective_settings(backend, overrides):
    defaults = BACKENDS[backend]['settings']
    unknown = set(overrides) - defaults.keys()
    if unknown:
        raise ValueError(f'Unsupported {backend} settings: {sorted(unknown)}')
    values = {**defaults, **overrides}
    for key, value in values.items():
        if key == 'precision':
            if value not in ('fp16', 'bf16', 'fp32'):
                raise ValueError(f'Invalid precision: {value}')
        elif key == 'pipeline_type':
            if value not in ('512', '1024', '1024_cascade', '1536_cascade'):
                raise ValueError(f'Invalid pipeline_type: {value}')
        elif key == 'guidance_scale':
            if not isinstance(value, (int, float)) or not 0 <= value <= 100:
                raise ValueError('guidance_scale must be between 0 and 100')
        elif type(value) is not int or value < (0 if key == 'attention_query_chunk' else 1):
            raise ValueError(f'{key} must be a positive integer (attention_query_chunk may be zero)')
    return values


def platform_blocker(backend, device='auto'):
    if backend == 'trellis2mlx' and (platform.system() != 'Darwin' or platform.machine() != 'arm64' or device not in ('auto', 'mlx')):
        return 'trellis2mlx requires Apple Silicon macOS and the MLX device.'
    if backend == 'trellis2' and (platform.system() != 'Linux' or device not in ('auto', 'cuda')):
        return 'TRELLIS.2 requires Linux and NVIDIA CUDA (upstream: at least 24 GB VRAM); no MPS backend.'
    return None


def backend_environment(home):
    from install_character_reconstruction import tool_environment
    # Keep the user's existing login while isolating large backend caches.
    original_hf = os.environ.get('HF_HOME', str(Path(os.environ.get('XDG_CACHE_HOME', str(Path.home() / '.cache'))) / 'huggingface'))
    env = tool_environment(home)
    env['HF_TOKEN_PATH'] = os.environ.get('HF_TOKEN_PATH', str(Path(original_hf) / 'token'))
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    return env
