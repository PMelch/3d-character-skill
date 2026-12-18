# Reconstruction backends and object benchmarks

Use this reference when adding a reconstruction backend, comparing models or planning a benchmark. These are adapters for static reconstruction, not rigging or animation. Preserve the existing four-view `build_character_reconstruction.py` workflow for character production.

## Backends

| Backend ID | Implementation | Input | Runtime | Implemented output |
| --- | --- | --- | --- | --- |
| `hunyuan2mv` | Tencent Hunyuan3D-2mv | front, left, right, back | PyTorch MPS / CUDA / CPU | Raw geometry |
| `hunyuan21` | Tencent Hunyuan3D 2.1 Shape | front | PyTorch MPS / CUDA / CPU | Raw geometry |
| `trellis2mlx` | lyonsno/trellis2mlx port of TRELLIS.2 | front | Native MLX / Apple Silicon | Raw geometry; native PBR GLB |
| `trellis2` | Microsoft TRELLIS.2 | front | Linux / NVIDIA CUDA | Raw geometry; native PBR GLB |

The Hunyuan 2.1 benchmark measures Shape only. To texture its resulting static mesh on Apple Silicon, use the separate [Paint 2.1 stage](../scripts/hunyuan_paint/README.md). Geometry is the common comparison track. Do not describe a projected reference texture as native Paint output. TRELLIS ports are separate implementations of the same model, not additional model families. The official CUDA `pipeline.run` generates shape and texture together even on the geometry track; its recorded timing scope explicitly differs from a shape-only run. MLX geometry stops at the raw-mesh checkpoint before texture generation. Never infer a speed ranking by comparing those scopes.

The new adapters are pinned in `scripts/reconstruction_backends.py`. Main upstream code and primary model revisions are immutable. CUDA extensions are resolved and recorded on initial setup and reused on reinstall; the package freeze and installation manifest belong with the run evidence. `trellis2mlx` also pins the sparse decoder and DINOv3 encoder. For Hunyuan 2.1 the adapter targets the actual `hunyuandit` denoiser, bounds query attention while retaining full key/value context, and enables math SDPA on MPS/CPU inside its CUDA-specific attention context. This changes only that module's functional reference, not global PyTorch functions. The MLX adapter redirects two upstream hardcoded HF cache literals in memory and injects the pinned native DINOv3 feature extractor; it does not change `HOME`, modify the upstream checkout, silently switch to PyTorch or use random conditioning.

On Apple MPS the Hunyuan 2.1 adapter computes denoiser attention in FP32, then returns the requested model dtype. PyTorch 2.8.0 on the test Mac produced large errors in FP16 and BF16 at the model's attention sizes. The bundled penguin from `assets/demo.png` yielded 15 fragments before this change and one recognizable closed mesh afterward. Check `denoiser_sdpa_precision` in `run.json` when comparing runs. Keep the visual check even when a mesh is watertight.

Official CUDA TRELLIS.2 documents Linux, >=24 GB NVIDIA VRAM and CUDA Toolkit 12.4. This requirement does **not** apply to the native MLX port. The other Apple candidates, `pedronaugusto/trellis2-apple`, `shivampkumar/trellis-mac` and Microsoft PR #175, are not interchangeable with the selected MLX adapter. PR #175 was still open when inspected on 2026-12-16. Recheck upstream before choosing another port.

Sources:
- https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1
- https://github.com/microsoft/TRELLIS.2
- https://github.com/lyonsno/trellis2mlx
- https://github.com/pedronaugusto/trellis2-apple
- https://github.com/microsoft/TRELLIS.2/pull/175

## Setup

Select a separate `TOOL_HOME` per new backend. Never install into the existing 2mv virtualenv. Python, Git and uv are required. The installer uses Python 3.11 for Hunyuan/MLX, 3.10 for CUDA TRELLIS. The existing 2mv installer is unchanged.

```sh
python3 "$SKILL/scripts/install_reconstruction_backend.py" --backend hunyuan21 --tool-home "$HY21_HOME"
python3 "$SKILL/scripts/install_reconstruction_backend.py" --backend trellis2mlx --tool-home "$MLX_HOME"
```

`--skip-weights` installs and imports the runtime only. `--check` prints a read-only platform and installation-file inventory; it is not an inference test or weight validation. Inference is offline: weights must be downloaded by installation before benchmarking. Missing weights fail with a preserved report instead of downloading during timed runs. A shared inference lock serializes all backends; give the runner the same `--lock-home` as any existing reconstruction work on this machine.

Hugging Face authentication stays at the user's existing token path while model caches are isolated. A Read token is sufficient for downloading. DINOv3 also needs account approval at https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m . Submit that request in the browser; CLI login alone does not grant model access. Fine-grained tokens need the appropriate gated-repository read permission. Never put tokens in suites, logs, scripts or chat. Installation checks the gated DINO file before downloading larger TRELLIS weights. If approval is pending, complete independent runtime setup and record that inference is blocked.

For CUDA TRELLIS use `--backend trellis2` on the intended Linux GPU host. Its installer builds native extensions in a dedicated environment. System build tools, CUDA Toolkit and extension prerequisites must already be present. The CUDA route has not been validated by a Mac import test; retain that distinction in reporting.

## Suite format

Paths inside a suite resolve relative to the suite JSON file, not the current directory. Each backend declares its tool home, device (`mps`, `mlx`, `cuda`, `cpu`, `auto`) and backend-specific settings. The registry supplies explicit preview defaults. Equal numeric resolution or step values across different architectures are not equal quality or compute budgets. Use settings appropriate to each backend and retain them in reports.

```json
{
  "version": 1,
  "track": "geometry",
  "seeds": [42, 123, 2026],
  "repetitions": 1,
  "timeout_seconds": 3600,
  "backends": [
    {"id": "hunyuan21", "tool_home": "../.toolchains/hunyuan21", "device": "mps", "settings": {}},
    {"id": "trellis2mlx", "tool_home": "../.toolchains/trellis2mlx", "device": "mlx", "settings": {"resolution": 512, "steps": 12}}
  ],
  "cases": [
    {
      "id": "mechanical-prop",
      "category": "hard_surface",
      "reference_provenance": "Observed front photo; reverse side unknown and inferred by each model.",
      "inputs": {"front": "inputs/mechanical-prop/front.png"}
    }
  ]
}
```

`hunyuan2mv` cases additionally require left/right/back. Single-image backends use only `front`, even when other views are available. Each job lists the actual input hashes and input mode. Keep the 2mv comparison in a separately labeled multiview cohort; do not imply that it had the same evidence as single-image backends.

Use the **same already masked RGBA source** for all backends. Remove the background once, inspect the mask and preserve this preparation outside the timed run. Do not generate missing views during a benchmark. Record inferred views explicitly. Backend-native scaling/centering remains part of each implementation. Hashes prove which supplied images were used, not equivalence of internal conditioning.

Plan without inference (normal planning verifies input files):

```sh
python3 "$SKILL/scripts/benchmark_reconstruction.py" --suite "$SUITE" --output "$PLAN"
```

For an inventory plan before case images exist, add `--preflight`; it labels inputs unverified. To actually run, use a fresh output directory and add `--execute`. Execution is serial, one process per case/backend/seed/repetition. Each process loads the model again; these are cold-process trials with filesystem caches potentially warm, not steady-state service latency. Seeds aid repeatability within a backend; identical seed integers do not imply equivalent random noise across PyTorch and MLX.

```sh
python3 "$SKILL/scripts/benchmark_reconstruction.py" --suite "$SUITE" --output "$RUN" --execute --lock-home "$LOCK_HOME"
```

Outputs: immutable `plan.json`, per-job `job.json`, `worker.log`, `run.json`, preserved raw mesh/checkpoints, `results.json`, `results.csv` and category/backend `summary.json`. A run is `complete`, `failed`, `blocked`, `timeout` or `interrupted`. Blocked/failed jobs receive no fabricated zero performance scores. No automatic retry or completed-run overwrite. Restarting a suite requires a new output directory; do not rerun expensive completed jobs unchanged merely to repair a later export.

## Evaluation and choosing a model

Choose representative categories from the intended project: stylized/realistic organic forms, humanoids with hands, layered clothing/armor, hard-surface props, thin/open structures and foliage. Use multiple distinct objects per category and multiple seeds before recommending a model by category. Fix camera distance and platform budget before judging usefulness.

Reports measure raw triangles, connected components, degenerate faces, finite bounds, watertightness, winding, artifact hashes, package/source/model versions, device, timing scope and peak process RSS. CUDA allocated-memory peaks and MLX allocator peaks are labeled separately; they are not interchangeable with each other or with total unified-memory pressure. A watertight mesh is not automatically preferable: legitimate open sheets and leaves must not be penalized as defects. Neither triangle counts nor topology checks establish visual quality.

Render the actual exported meshes with identical cameras/framing/lighting before visual scoring; first verify each backend's axes and front direction. Compare raw shape separately from cleanup, decimation and texture baking. Use a project-relevant export budget for the finishing comparison. Never feed native TRELLIS PBR output through the old four-view reference-projection pass by default.

Record visual judgments and evidence for silhouette/likeness, missing or merged parts, thin structures, sharp edges, hidden surfaces, texture seams/materials, retopology effort and game-budget fit. Structural completion leaves `visual_review: pending` and `engine_validation: not_run`; category recommendations remain unset. Only recommend a model after visual review of actual files, with failure rates, settings and hardware alongside quality. A GPU import/probe is not a successful reconstruction benchmark.
