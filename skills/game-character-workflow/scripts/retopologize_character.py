"""Blender headless: QuadriFlow, four-view color projection, UV bake and review.

Output is a static prototype. Projection seams and hidden surfaces need review.
"""
import argparse
import json
from pathlib import Path
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))



def prepare_quadriflow_mesh(body):
    """Remove near-zero MC edges rejected by Blender's per-axis 1e-4 check.

    2e-4 covers that three-axis tolerance with a margin. This is in local mesh
    units; the Hunyuan mesh is normalized to approximately two units in height.
    """
    bpy.context.view_layer.objects.active = body
    body.select_set(True)
    before = len(body.data.polygons)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=0.000001)
    bpy.ops.mesh.dissolve_degenerate(threshold=0.0002)
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    return {"faces_before": before, "faces_after": len(body.data.polygons),
            "degenerate_edge_threshold": 0.0002}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--faces", type=int, default=10000)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    output = args.output.expanduser().resolve()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.input))
    meshes = [ob for ob in bpy.context.scene.objects if ob.type == "MESH"]
    if not meshes:
        raise RuntimeError("No mesh imported")
    bpy.ops.object.select_all(action="DESELECT")
    for ob in meshes:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.join()
    body = bpy.context.object
    body.name = "Character_QuadriFlow_Prototype"
    # Hunyuan: Y up, +Z front. Project/game convention: Z up, -Y front.
    import math
    body.rotation_euler.x = math.pi / 2
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    raw = body.copy()
    raw.data = body.data.copy()
    bpy.context.scene.collection.objects.link(raw)
    raw.name = "SOURCE_Hunyuan_HighPoly"
    raw.hide_render = True
    raw.hide_set(True)
    cleanup = prepare_quadriflow_mesh(body)
    before = len(body.data.polygons)
    bpy.ops.object.quadriflow_remesh(target_faces=args.faces, use_mesh_symmetry=False,
                                   use_preserve_sharp=True, use_preserve_boundary=True, seed=12345)
    if not body.data.polygons:
        raise RuntimeError("QuadriFlow produced empty geometry")
    if body.data == raw.data or len(body.data.polygons) == before:
        raise RuntimeError("QuadriFlow did not change the input; inspect geometry")
    for face in body.data.polygons:
        face.use_smooth = True
    body.data.materials.clear()
    coords = [v.co for v in body.data.vertices]
    low = Vector(tuple(min(v[i] for v in coords) for i in range(3)))
    high = Vector(tuple(max(v[i] for v in coords) for i in range(3)))
    size = high - low
    if min(size) <= 0:
        raise RuntimeError("Degenerate geometry bounds")
    projection = body.data.uv_layers.new(name="ReferenceProjection")
    views = [("front", Vector((0, -1, 0)), 0, False),
             ("left", Vector((-1, 0, 0)), 1, True),
             ("back", Vector((0, 1, 0)), 0, True),
             ("right", Vector((1, 0, 0)), 1, False)]
    preparation = json.loads((output / "views/preparation.json").read_text())
    for name, normal, axis, flip in views:
        material = bpy.data.materials.new("Projection_" + name)
        material.use_nodes = True
        nodes = material.node_tree.nodes
        nodes.clear()
        out = nodes.new("ShaderNodeOutputMaterial")
        emission = nodes.new("ShaderNodeEmission")
        texture = nodes.new("ShaderNodeTexImage")
        texture.image = bpy.data.images.load(str(output / "views" / f"{name}.png"))
        texture.extension = "EXTEND"
        uv = nodes.new("ShaderNodeUVMap")
        uv.uv_map = projection.name
        links = material.node_tree.links
        links.new(uv.outputs["UV"], texture.inputs["Vector"])
        links.new(texture.outputs["Color"], emission.inputs["Color"])
        links.new(emission.outputs[0], out.inputs["Surface"])
        body.data.materials.append(material)
    for face in body.data.polygons:
        best = max(range(4), key=lambda index: face.normal.dot(views[index][1]))
        name, _, axis, flip = views[best]
        face.material_index = best
        x0, y0, x1, y1 = preparation[name]["alpha_bbox"]
        for loop_index in face.loop_indices:
            co = body.data.vertices[body.data.loops[loop_index].vertex_index].co
            u = (co[axis] - low[axis]) / size[axis]
            if flip:
                u = 1 - u
            v = (co.z - low.z) / size.z
            projection.data[loop_index].uv = ((x0 + u * (x1 - x0)) / 1024,
                                             1 - y1 / 1024 + v * (y1 - y0) / 1024)
    atlas_uv = body.data.uv_layers.new(name="UVMap")
    body.data.uv_layers.active = atlas_uv
    atlas_uv.active_render = True
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(island_margin=0.02)
    bpy.ops.object.mode_set(mode="OBJECT")
    atlas = bpy.data.images.new("Character_BaseColor", width=2048, height=2048)
    for material in body.data.materials:
        node = material.node_tree.nodes.new("ShaderNodeTexImage")
        node.image = atlas
        material.node_tree.nodes.active = node
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 1
    scene.render.bake.margin = 16
    bpy.ops.object.bake(type="EMIT")
    atlas.filepath_raw = str(output / "character-basecolor.png")
    atlas.file_format = "PNG"
    atlas.save()
    final = bpy.data.materials.new("Character_BaseColor")
    final.use_nodes = True
    texture = final.node_tree.nodes.new("ShaderNodeTexImage")
    texture.image = atlas
    final.node_tree.links.new(texture.outputs["Color"],
                             final.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
    final.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.85
    body.data.materials.clear()
    body.data.materials.append(final)
    for face in body.data.polygons:
        face.material_index = 0
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(body.data)
    report = {"input_triangles": cleanup["faces_before"], "cleanup": cleanup,
              "faces": len(body.data.polygons),
              "quad_fraction": sum(len(p.vertices) == 4 for p in body.data.polygons) / len(body.data.polygons),
              "boundary_edges": sum(e.is_boundary for e in bm.edges),
              "non_manifold_edges": sum(not e.is_manifold for e in bm.edges),
              "vertices": len(body.data.vertices), "rigged": False,
              "texture_method": "Dominant-normal four-view projection and emission bake; no inpainting",
              "limitations": ["Projection seams and hidden surfaces require review",
                              "No semantic separation or animation retopology validation"]}
    bm.free()
    (output / "mesh-report.json").write_text(json.dumps(report, indent=2) + "\n")
    bpy.ops.object.select_all(action="DESELECT")
    body.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.export_scene.gltf(filepath=str(output / "character.glb"), use_selection=True)
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 16
    scene.render.resolution_x = 512
    scene.render.resolution_y = 768
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "Standard"
    scene.render.film_transparent = True
    scene.world = bpy.data.worlds.new("ReviewWorld")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs[0].default_value = (0.35, 0.35, 0.35, 1)
    center = (low + high) / 2
    bpy.ops.object.light_add(type="AREA", location=center + Vector((3, -4, 4)))
    bpy.context.object.data.energy = 450
    bpy.context.object.data.shape = "DISK"
    bpy.context.object.data.size = 4
    bpy.context.object.rotation_euler = (center - bpy.context.object.location).to_track_quat("-Z", "Y").to_euler()
    bpy.ops.object.camera_add()
    camera = bpy.context.object
    scene.camera = camera
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = max(size.z * 1.15, size.x * 1.6)
    for name, direction in [("front", (0, -1, 0)), ("left", (-1, 0, 0)),
                            ("back", (0, 1, 0)), ("right", (1, 0, 0)),
                            ("beauty", (0.5, -1, 0.15))]:
        direction = Vector(direction).normalized()
        camera.location = center + direction * 8
        camera.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(output / f"review-{name}.png")
        bpy.ops.render.render(write_still=True)
    for image in bpy.data.images:
        if image.source == "FILE":
            image.pack()
    bpy.ops.wm.save_as_mainfile(filepath=str(output / "character.blend"))
    print("CHARACTER_RECONSTRUCTION_COMPLETE", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
