# Third-party tools and model rights

MIT in LICENSE applies to this repository's own skill, adapters and documentation.
It does not relicense tools, model weights, training code or model outputs that
are governed by their upstream terms. Review the pinned upstream license before
your intended use, especially redistribution or commercial use.

| Downloaded component | Source / model terms |
| --- | --- |
| Hunyuan3D-2mv | https://github.com/Tencent-Hunyuan/Hunyuan3D-2 and https://huggingface.co/tencent/Hunyuan3D-2mv |
| Hunyuan3D 2.1 Shape / Paint | https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1 and https://huggingface.co/tencent/Hunyuan3D-2.1 |
| TRELLIS.2 | https://github.com/microsoft/TRELLIS.2 and https://huggingface.co/microsoft/TRELLIS.2-4B |
| Native MLX port | https://github.com/lyonsno/trellis2mlx |
| Auxiliary TRELLIS decoder | https://huggingface.co/microsoft/TRELLIS-image-large |
| DINOv3 encoder | https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m |
| DINOv2 encoder (Paint) | https://huggingface.co/facebook/dinov2-giant |
| CUDA extensions | NVlabs/nvdiffrast; JeffreyXiang/nvdiffrec, CuMesh, FlexGEMM; source commits recorded by installer |
| Blender | https://www.blender.org/about/license/ |
| Python packages | Their installed metadata/licenses and the per-backend packages.txt freeze |

No third-party source checkout, weights or compiled wheel is vendored here.
The Paint wrapper prepares a temporary copy of pinned upstream inference modules
at runtime; the upstream source's own notices and terms still apply to that copy.
The optional originating-game profile was deliberately omitted: game-specific
budgets, unpublished assets and local research do not belong in this distribution.
