# Local tools
Resolve scripts relative to SKILL.md. Obtain working paths and triangle limits from the current project's configuration or asset brief. Each command accepts explicit paths. Run from the project directory for project-relative arguments. Use a fresh output directory per reconstruction and separate output files per export. Create parent directories first.

The bundled Hunyuan3D-2mv setup pins upstream source, checkpoint revision and Python packages. The installer downloads them into the chosen tool home. It expects Git, uv, Python 3.11 support and a POSIX host with compatible binary wheels. Blender is a separate native installation. Inference supports CPU, Apple MPS or CUDA where PyTorch and the device support the backend. The scripts use POSIX locking and virtualenv layout. On Apple Silicon the reconstruction defaults to MPS. If GPU access is unavailable, run in a GPU-enabled context. Keep MPS selected unless the user requests a different backend. Other hosts default to auto-selection. Native Windows execution has not been qualified.

Shell examples assume SKILL points to the installed skill directory and TOOL_HOME, VIEWS, RUN, BLENDER and BUDGET come from the project's settings.

```sh
python3 "$SKILL/scripts/install_character_reconstruction.py" --tool-home "$TOOL_HOME"
"$TOOL_HOME/venv/bin/python" "$SKILL/scripts/build_character_reconstruction.py" --tool-home "$TOOL_HOME" --views "$VIEWS" --output "$RUN" --blender "$BLENDER"
```

Supply front.png, left.png, right.png and back.png. The full reconstruction produces a static prototype. Its --faces option targets QuadriFlow faces during authoring. Measure the final triangulated game export separately. character_projection_repair.py provides mask-constrained sampling for custom texture passes.

For an animated, opaque GLB with indexed triangle meshes, a shared skin, identity mesh transforms, simple supported materials and fixed equipment already assembled, use the following commands. Use the optional reduction pass only if necessary. Supply its .npz via --reduced on the atlas command. Always pair reduced data with the exact source that produced it. Preserve source assets and visually verify all animations and material channels after export.

```sh
"$BLENDER" -b --python-exit-code 1 --python "$SKILL/scripts/character_atlas_decimate.py" -- --input "$SOURCE" --output "$REDUCED" --max-triangles "$BUDGET"
"$TOOL_HOME/venv/bin/python" "$SKILL/scripts/character_atlas.py" --input "$SOURCE" --output "$FINAL" --max-triangles "$BUDGET" --reduced "$REDUCED"
```

For assets already within budget omit both the first command and the --reduced argument. Use ordinary Python execution with assertions enabled for these tools.

On another machine, start with [machine setup](setup.md). The portable controller uses CHARACTER_TOOL_ROOT (default ~/.local/share/3d-character-skill), with one tool home per backend. Existing project tool homes may be supplied explicitly; do not copy virtualenvs or caches between computers.


For additional backends use [backend selection and benchmarks](model-benchmarks.md):
`install_reconstruction_backend.py` installs isolated Hunyuan3D 2.1 Shape, native TRELLIS.2 MLX or official CUDA TRELLIS.2 environments; `benchmark_reconstruction.py` plans and runs comparable cases with pinned identities, input hashes, raw outputs and failure reports. These adapters do not replace the four-view retopology/projection workflow above. In particular, preserve native TRELLIS materials rather than applying reference projection automatically.

For Hunyuan3D 2.1 material generation on Apple Silicon, see [Paint 2.1 setup and offline inference](../scripts/hunyuan_paint/README.md). The separate stage accepts a static mesh and reference, with model weights recorded in the tool home under `paint/models.json`.
