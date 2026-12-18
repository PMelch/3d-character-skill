import argparse
import sys
from pathlib import Path
import types

import bpy
import numpy as np

# Blender has numpy but not Pillow. The geometry reader never uses Image.
sys.modules.setdefault("PIL", types.SimpleNamespace(Image=None))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from character_atlas import GLB, primitives, triangles


parser = argparse.ArgumentParser()
parser.add_argument("--input", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True, help="Reduced geometry .npz")
parser.add_argument("--max-triangles", type=int, required=True)
args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
if args.max_triangles < 1 or args.output.suffix != ".npz":
    parser.error("Supply a positive budget and .npz output")
source = args.input
glb = GLB(source)
bpy.ops.wm.read_factory_settings(use_empty=True)
positions, normals, uvs, joints, weights, faces, materials = [], [], [], [], [], [], []
offset = 0
for prim in primitives(glb):
    attrs = prim["attributes"]
    pos = glb.read(attrs["POSITION"])
    positions.extend(pos); normals.extend(glb.read(attrs["NORMAL"]))
    joints.extend(glb.read(attrs["JOINTS_0"])); weights.extend(glb.read(attrs["WEIGHTS_0"]))
    mat = glb.doc["materials"][prim["material"]]
    coord = mat.get("pbrMetallicRoughness", {}).get("baseColorTexture", {}).get("texCoord", 0)
    uvs.extend(glb.read(attrs[f"TEXCOORD_{coord}"]) if f"TEXCOORD_{coord}" in attrs else np.zeros((len(pos), 2)))
    tris = glb.read(prim["indices"]).reshape(-1, 3) + offset
    faces.extend(tris); materials.extend([prim["material"]] * len(tris)); offset += len(pos)
mesh = bpy.data.meshes.new("CharacterBudgetMesh")
mesh.from_pydata(positions, [], faces); mesh.update()
obj = bpy.data.objects.new("CharacterBudgetMesh", mesh); bpy.context.collection.objects.link(obj)
bpy.context.view_layer.objects.active = obj; obj.select_set(True)
for i in range(len(glb.doc["materials"])): mesh.materials.append(bpy.data.materials.new(f"original_{i}"))
for face, mat in zip(mesh.polygons, materials): face.material_index = mat; face.use_smooth = True
layer = mesh.uv_layers.new(name="SourceUV")
for loop in mesh.loops: layer.data[loop.index].uv = uvs[loop.vertex_index]
mesh.normals_split_custom_set([normals[loop.vertex_index] for loop in mesh.loops])
count = max(int(j) for group in joints for j in group) + 1
groups = [obj.vertex_groups.new(name=f"joint_{i}") for i in range(count)]
for i, (joint, weight) in enumerate(zip(joints, weights)):
    for j, w in zip(joint, weight):
        if w > 0: groups[int(j)].add([i], float(w), "REPLACE")
# Keep UV, normal and joint discontinuities. Decimate simplifies within the
# connected source patches; exact corner tuples are deduplicated below.
modifier = obj.modifiers.new("CharacterTotalBudget", "DECIMATE")
modifier.decimate_type = "COLLAPSE"
modifier.ratio = min(1.0, args.max_triangles / triangles(glb))
modifier.use_collapse_triangulate = True
ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
evaluated = ev.to_mesh(preserve_all_data_layers=True, depsgraph=bpy.context.evaluated_depsgraph_get())
evaluated.calc_loop_triangles()
if len(evaluated.loop_triangles) > args.max_triangles:
    raise RuntimeError(f"Cannot reach budget without a different simplifier: {source.name} {len(evaluated.loop_triangles)}")
output, part = {}, 0
for mat in sorted({p.material_index for p in evaluated.polygons}):
    pos, norm, uv, js, ws = [], [], [], [], []
    for tri in evaluated.loop_triangles:
        if tri.material_index != mat: continue
        for li in tri.loops:
            loop = evaluated.loops[li]; vertex = evaluated.vertices[loop.vertex_index]
            pos.append(vertex.co[:]); norm.append(evaluated.corner_normals[li].vector[:])
            uv.append(evaluated.uv_layers.active.data[li].uv[:])
            influences = sorted([(g.group, g.weight) for g in vertex.groups if g.weight > 0], key=lambda g: -g[1])[:4]
            if not influences: raise RuntimeError("Unweighted simplified vertex")
            total = sum(w for _, w in influences)
            js.append([j for j, _ in influences] + [0] * (4-len(influences)))
            ws.append([w/total for _, w in influences] + [0] * (4-len(influences)))
    attrs = dict(POSITION=np.array(pos), NORMAL=np.array(norm), TEXCOORD_0=np.array(uv),
                 JOINTS_0=np.array(js), WEIGHTS_0=np.array(ws))
    # Deduplicate exact corner tuples to retain indexed geometry and UV islands.
    combined = np.concatenate(list(attrs.values()), axis=1)
    _, unique, inverse = np.unique(combined, axis=0, return_index=True, return_inverse=True)
    for k, values in attrs.items(): output[f"{part}_{k}"] = values[unique]
    output[f"{part}_indices"] = inverse
    output[f"{part}_material"] = mat
    part += 1
output["count"] = part
np.savez_compressed(args.output, **output)
print("BUDGET", source.name, triangles(glb), "->", len(evaluated.loop_triangles), flush=True)
