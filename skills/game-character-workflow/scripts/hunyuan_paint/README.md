# Hunyuan3D Paint 2.1 on Apple Silicon

This stage takes an existing static Shape mesh and one RGB or RGBA reference. It runs Tencent's Paint 2.1 network on MPS. It leaves the source GLB and the Shape installation intact. Use an unrigged single mesh in Hunyuan coordinates. This tool creates a new UV atlas. It does not carry over existing UVs, rigging, morphs, clips or other scene objects.

## Install

Start with the pinned Hunyuan 2.1 Shape environment from [the backend instructions](../../references/model-benchmarks.md). Set `SKILL` to this installed skill folder and choose a tool home outside the repository. Run these commands once. The weights require about 11.4 GB in addition to the Shape environment.

```sh
HOME21="$CHARACTER_TOOL_ROOT/hunyuan21"
PAINT="$SKILL/scripts/hunyuan_paint"
uv pip install --python "$HOME21/venv/bin/python" --target "$HOME21/paint/deps" --no-deps xatlas==0.0.11
"$HOME21/venv/bin/python" "$PAINT/install.py" "$HOME21"
```

The installer pins Tencent and DINOv2 revisions and checks large file SHA-256 digests against the upstream LFS metadata. The Paint manifest is stored separately at `paint/models.json`. The Shape benchmark remains a geometry-only test. Runtime uses the local model cache offline and checks file hashes before loading weights.

## Run

```sh
HOME21="$CHARACTER_TOOL_ROOT/hunyuan21"
PAINT="$SKILL/scripts/hunyuan_paint"
ASSET_DIR=/absolute/path/to/your/character
"$HOME21/venv/bin/python" "$PAINT/run.py" --home "$HOME21" \
  --mesh "$ASSET_DIR/raw_geometry.glb" \
  --reference "$ASSET_DIR/reference.png" \
  --output "$ASSET_DIR/paint-next"
```

Use a fresh output directory. Default settings use a 512-pixel view size, six cameras, 15 UniPC steps, seed 0 and a 2048-pixel atlas. For a memory-constrained preview specify `--size 320`. If only baking failed, repeat the same command with `--bake-only` to validate and reuse the generated views. Import `painted.glb` in Blender and check all sides and recesses. Check `export.json` for direct coverage, triangle preservation and embedded texture verification. Coverage measures geometric visibility in UV space. It cannot certify image quality or consistency between views.

## Implementation and checks

The adapter loads the pinned inference modules from a temporary copy. It replaces CUDA-only transfers, uses FP32 and splits the double-width attention value tensor into two projections with identical queries and keys. Attention is computed in bounded query blocks with full key/value context. A CPU rasterizer produces the position maps and absolute face normals. The original albedo and metallic/roughness views are saved separately. The local baker uses a new xatlas UV mapping, depth-tested projections and nearest surface colors in occluded regions. It maps roughness to glTF green and metallic to blue. There is no remeshing, Real-ESRGAN upscaling or CUDA rasterizer in this path.

```sh
"$HOME21/venv/bin/python" "$PAINT/test_surface.py" "$HOME21" "$ASSET_DIR/raw_geometry.glb"
"$HOME21/venv/bin/python" "$PAINT/test_mps.py" "$HOME21"
```

The tests use constant swatches and a miniature random network respectively. Only a complete inference with the downloaded weights and a review of its actual GLB verifies an asset.
