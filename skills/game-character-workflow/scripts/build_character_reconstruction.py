#!/usr/bin/env python3
"""Prepare four views, reconstruct with Hunyuan, and run Blender QuadriFlow.

Run with the ignored toolchain's Python. Generated files stay in .toolchains.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
import subprocess
import sys
import time
from contextlib import contextmanager

from install_character_reconstruction import (
    MODEL_FILES, MODEL_REVISION, REVISION, tool_environment,
)

def sheet_boxes(width: int, height: int) -> dict[str, tuple[int, int, int, int]]:
    """Panel boundaries of the supplied reference sheet, scaled to its dimensions.

    Labels follow upstream MVImageProcessorV2's clockwise view indices.
    For other sheets use --views with explicitly named front/left/right/back PNGs.
    """
    edges = [round(width * i / 4) for i in range(5)]
    if height < 1 or any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("Sheet is too small for four views")
    return {name: (edges[i], 0, edges[i + 1], height)
            for i, name in enumerate(("front", "left", "right", "back"))}


def clean_alpha(image):
    """Drop near-transparent segmentation noise before upstream bbox recentering."""
    image = image.copy()
    image.putalpha(image.getchannel("A").point(lambda value: 0 if value < 64 else value))
    return image


def silhouette_overlap(reference, rendered) -> float:
    """IoU after equal-height framing; preserves width-to-height proportions."""
    import numpy as np
    from PIL import Image
    def normalize(image):
        alpha = image.convert("RGBA").getchannel("A").point(lambda v: 255 if v > 127 else 0)
        bounds = alpha.getbbox()
        if bounds is None:
            raise ValueError("Empty silhouette")
        crop = alpha.crop(bounds)
        scale = min(460 / crop.height, 500 / crop.width)
        crop = crop.resize((round(crop.width * scale), round(crop.height * scale)), Image.Resampling.NEAREST)
        canvas = Image.new("L", (512, 512))
        canvas.paste(crop, ((512 - crop.width) // 2, (512 - crop.height) // 2))
        return np.asarray(canvas) > 127
    a, b = normalize(reference), normalize(rendered)
    return float((a & b).sum() / (a | b).sum())


def compare_silhouettes(output: Path) -> dict:
    from PIL import Image
    scores = {name: silhouette_overlap(Image.open(output / "views" / f"{name}.png"),
                                      Image.open(output / f"review-{name}.png"))
              for name in ("front", "left", "back", "right")}
    report = {"iou_by_view": scores, "mean_iou": sum(scores.values()) / 4,
              "method": "Centered equal-height foreground masks; no perspective/pose compensation"}
    (output / "silhouette-report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def prepare_views(sheet: Path, views: Path | None, output: Path) -> dict:
    from PIL import Image, ImageOps
    import numpy as np
    from rembg import new_session, remove
    output.mkdir(parents=True, exist_ok=True)
    session = new_session("isnet-general-use", providers=["CPUExecutionProvider"])
    if views:
        sources = {name: Image.open(views / f"{name}.png").convert("RGBA")
                   for name in ("front", "left", "right", "back")}
    else:
        original = Image.open(sheet).convert("RGBA")
        sources = {name: original.crop(box) for name, box in sheet_boxes(*original.size).items()}
    result = {}
    for name, image in sources.items():
        image.save(output / f"{name}-source.png")
        alpha = np.asarray(image.getchannel("A"))
        masked = clean_alpha(image if alpha.min() < 255 else remove(image, session=session))
        mask = np.asarray(masked.getchannel("A"))
        area = float((mask > 127).mean())
        if not 0.03 < area < 0.95:
            raise RuntimeError(f"Implausible foreground mask for {name}: {area:.3f}")
        # Shared frame keeps the source ground/head alignment and aspect ratio.
        canvas = ImageOps.pad(masked, (1024, 1024), method=Image.Resampling.LANCZOS,
                              color=(255, 255, 255, 0), centering=(0.5, 0.5))
        canvas = clean_alpha(canvas)
        canvas.save(output / f"{name}.png")
        result[name] = {"foreground_fraction": area, "source_size": image.size,
                        "alpha_bbox": canvas.getchannel("A").getbbox()}
    tiles = []
    for name in sources:
        tile = Image.open(output / f"{name}.png")
        background = Image.new("RGBA", tile.size, "white")
        background.alpha_composite(tile)
        tiles.append(background.convert("RGB").resize((256, 256)))
    contact = Image.new("RGB", (1024, 256), "white")
    for i, tile in enumerate(tiles):
        contact.paste(tile, (i * 256, 0))
    contact.save(output / "contact.png")
    (output / "preparation.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


@contextmanager
def reconstruction_device_slot(home: Path, predecessor_pid: int = 0):
    """Serialize large local shape models across concurrent character tasks.

    The advisory lock is automatically released even after interruption. A known
    worker started before this locking protocol may be allowed to finish first.
    Waiting happens before importing or allocating any of the shape model.
    """
    import fcntl
    home.mkdir(parents=True, exist_ok=True)
    with (home / 'inference.lock').open('a+') as slot:
        print('Waiting for local reconstruction device slot', flush=True)
        fcntl.flock(slot, fcntl.LOCK_EX)
        try:
            if predecessor_pid and predecessor_pid != os.getpid():
                print(f'Waiting for existing worker {predecessor_pid} to release memory', flush=True)
                while True:
                    try:
                        os.kill(predecessor_pid, 0)
                    except ProcessLookupError:
                        break
                    time.sleep(5)
            slot.seek(0); slot.truncate(); slot.write(str(os.getpid())); slot.flush()
            print('Acquired local reconstruction device slot', flush=True)
            yield
        finally:
            fcntl.flock(slot, fcntl.LOCK_UN)


def reconstruct(args, home: Path, output: Path) -> dict:
    with reconstruction_device_slot(home, getattr(args, 'predecessor_pid', 0)):
        return _reconstruct_unlocked(args, home, output)


def _reconstruct_unlocked(args, home: Path, output: Path) -> dict:
    import numpy as np
    import torch
    from PIL import Image
    from huggingface_hub import hf_hub_download
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    query_chunk = int(getattr(args, 'attention_query_chunk', 1024 if sys.platform == 'darwin' else 0))
    if query_chunk:
        # Each query attends to the complete original key/value sequence. This
        # only bounds the temporary attention matrix on small unified-memory
        # machines; it does not change conditioning, steps or output resolution.
        from hy3dgen.shapegen.models.denoisers import hunyuan3ddit
        native_attention = hunyuan3ddit.scaled_dot_product_attention

        def bounded_attention(q, k, v, **kwargs):
            if q.shape[-2] <= query_chunk:
                return native_attention(q, k, v, **kwargs)
            return torch.cat([native_attention(q[..., i:i + query_chunk, :], k, v, **kwargs)
                              for i in range(0, q.shape[-2], query_chunk)], dim=-2)

        hunyuan3ddit.scaled_dot_product_attention = bounded_attention
        print(f'Attention query chunks: {query_chunk}; full key/value context retained', flush=True)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable")
    config, checkpoint = [hf_hub_download("tencent/Hunyuan3D-2mv", f, revision=MODEL_REVISION)
                          for f in MODEL_FILES]
    print(f"Loading shape model on {device}", flush=True)
    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_single_file(
        checkpoint, config, use_safetensors=True, device=device,
        dtype=torch.float32 if device == "cpu" else torch.float16,
    )
    # No CUDA-only surface extractor or FlashVDM kernels.
    images = {name: Image.open(output / "views" / f"{name}.png")
              for name in ("front", "left", "back", "right")}
    start = time.monotonic()
    mesh = pipeline(image=images, num_inference_steps=args.steps,
                    octree_resolution=args.resolution, num_chunks=args.chunks,
                    mc_algo="mc", generator=torch.Generator(device="cpu").manual_seed(args.seed))[0]
    if mesh is None or len(mesh.faces) == 0 or not np.isfinite(mesh.vertices).all():
        raise RuntimeError("Reconstruction produced no finite mesh")
    mesh.export(output / "raw_geometry.glb")
    mesh.export(output / "raw_geometry.obj")
    return {"device": device, "seconds": time.monotonic() - start,
            "vertices": len(mesh.vertices), "triangles": len(mesh.faces),
            "watertight": bool(mesh.is_watertight), "bounds": mesh.bounds.tolist()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool-home", type=Path, required=True)
    parser.add_argument("--sheet", type=Path, help="Four equal-width panels: front, left, right, back")
    parser.add_argument("--views", type=Path, help="Directory of four already split PNGs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--shape-only", action="store_true",
                        help="Stop after raw geometry, before retopology and texture baking")
    parser.add_argument("--reuse-views", action="store_true")
    parser.add_argument("--reuse-mesh", action="store_true")
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"),
                        default="mps" if sys.platform == "darwin" and platform.machine() == "arm64" else "auto")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--resolution", type=int, default=192)
    parser.add_argument("--chunks", type=int, default=2000)
    parser.add_argument("--faces", type=int, default=10000)
    parser.add_argument("--blender", default="/Applications/Blender.app/Contents/MacOS/Blender"
                        if sys.platform == "darwin" else "blender")
    args = parser.parse_args()
    if min(args.steps, args.resolution, args.chunks, args.faces) < 1:
        parser.error("steps, resolution, chunks and faces must be positive")
    if bool(args.sheet) == bool(args.views):
        parser.error("Supply either --views or --sheet")
    home = args.tool_home.expanduser().resolve()
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    (home / "tmp").mkdir(parents=True, exist_ok=True)
    os.environ.update(tool_environment(home))
    sys.path.insert(0, str(home / "Hunyuan3D-2"))
    previous = {}
    if (args.reuse_views or args.reuse_mesh) and (output / "run.json").exists():
        previous = json.loads((output / "run.json").read_text())
    report = {"upstream_revision": REVISION, "model_revision": MODEL_REVISION,
              "settings": {key: str(value) if isinstance(value, Path) else value
                           for key, value in vars(args).items()}, "status": "started"}
    for key, reuse in (("preparation", args.reuse_views), ("reconstruction", args.reuse_mesh)):
        if reuse and key in previous:
            report[key] = previous[key]
    if not args.views:
        report["source_sha256"] = hashlib.sha256(args.sheet.read_bytes()).hexdigest()
    (output / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    try:
        if not args.reuse_views:
            report["preparation"] = prepare_views(args.sheet, args.views, output / "views")
        if args.prepare_only:
            report["status"] = "prepared"
        else:
            if not args.reuse_mesh:
                report["reconstruction"] = reconstruct(args, home, output)
            if args.shape_only:
                report["status"] = "shape_complete"
            else:
                subprocess.run([args.blender, "--background", "--factory-startup",
                                "--python-exit-code", "1", "--python",
                                str(Path(__file__).with_name("retopologize_character.py")), "--",
                                "--input", str(output / "raw_geometry.glb"),
                                "--output", str(output), "--faces", str(args.faces)], check=True)
                report["silhouettes"] = compare_silhouettes(output)
                report["status"] = "geometry_complete"
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        (output / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Result: {output}", flush=True)


if __name__ == "__main__":
    main()
