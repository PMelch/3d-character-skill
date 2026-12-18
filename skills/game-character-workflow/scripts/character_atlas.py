import argparse
import copy
import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image

DTYPES = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


class GLB:
    def __init__(self, path):
        self.path = Path(path)
        data = self.path.read_bytes()
        assert data[:4] == b"glTF"
        size, kind = struct.unpack_from("<II", data, 12)
        assert kind == 0x4E4F534A
        self.doc = json.loads(data[20:20 + size])
        size2, kind2 = struct.unpack_from("<II", data, 20 + size)
        assert kind2 == 0x004E4942
        self.binary = bytearray(data[28 + size:28 + size + size2])

    def read(self, index):
        a = self.doc["accessors"][index]
        assert "sparse" not in a
        v = self.doc["bufferViews"][a["bufferView"]]
        dtype = np.dtype(DTYPES[a["componentType"]])
        width = WIDTHS[a["type"]]
        offset = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        result = np.ndarray((a["count"], width), dtype, self.binary, offset,
                            strides=(v.get("byteStride", dtype.itemsize * width), dtype.itemsize)).copy()
        if a.get("normalized"):
            result = result.astype(np.float32) / np.iinfo(dtype).max
        return result

    def blob(self, data):
        self.binary.extend(b"\0" * (-len(self.binary) % 4))
        views = self.doc.setdefault("bufferViews", [])
        views.append({"buffer": 0, "byteOffset": len(self.binary), "byteLength": len(data)})
        self.binary.extend(data)
        return len(views) - 1

    def accessor(self, array, component=5126):
        arr = np.asarray(array, dtype=DTYPES[component])
        if arr.ndim == 1: arr = arr[:, None]
        view = self.blob(arr.tobytes())
        item = {"bufferView": view, "componentType": component, "count": len(arr),
                "type": {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4", 16: "MAT4"}[arr.shape[1]]}
        if arr.shape[1] == 3:
            item.update(min=arr.min(axis=0).tolist(), max=arr.max(axis=0).tolist())
        self.doc["accessors"].append(item)
        return len(self.doc["accessors"]) - 1

    def image(self, index):
        image = self.doc["images"][index]
        if "uri" in image:
            return Image.open(self.path.parent / image["uri"]).convert("RGB")
        view = self.doc["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        return Image.open(io.BytesIO(self.binary[start:start + view["byteLength"]])).convert("RGB")

    def save(self, path):
        # Remove unused source geometry and images from the output buffer without
        # re-encoding any retained skeleton or animation accessors.
        used_accessors = set()
        for mesh in self.doc["meshes"]:
            for prim in mesh["primitives"]:
                used_accessors.update(prim["attributes"].values())
                used_accessors.add(prim["indices"])
        for skin in self.doc.get("skins", []):
            if "inverseBindMatrices" in skin: used_accessors.add(skin["inverseBindMatrices"])
        for anim in self.doc.get("animations", []):
            for sampler in anim["samplers"]:
                used_accessors.update((sampler["input"], sampler["output"]))
        used_views = {self.doc["accessors"][i]["bufferView"] for i in used_accessors}
        used_views.update(i["bufferView"] for i in self.doc.get("images", []))
        compact = bytearray()
        for index, view in enumerate(self.doc["bufferViews"]):
            if index not in used_views: continue
            compact.extend(b"\0" * (-len(compact) % 4))
            start = view.get("byteOffset", 0)
            payload = self.binary[start:start + view["byteLength"]]
            view["byteOffset"] = len(compact)
            compact.extend(payload)
        # Unused accessors/views retain their indices but reference a valid tiny
        # buffer range only after removal and remapping below.
        amap = {old: new for new, old in enumerate(sorted(used_accessors))}
        vmap = {old: new for new, old in enumerate(sorted(used_views))}
        self.doc["accessors"] = [self.doc["accessors"][i] for i in sorted(used_accessors)]
        self.doc["bufferViews"] = [self.doc["bufferViews"][i] for i in sorted(used_views)]
        for a in self.doc["accessors"]: a["bufferView"] = vmap[a["bufferView"]]
        for image in self.doc.get("images", []): image["bufferView"] = vmap[image["bufferView"]]
        for mesh in self.doc["meshes"]:
            for p in mesh["primitives"]:
                p["indices"] = amap[p["indices"]]
                p["attributes"] = {k: amap[v] for k, v in p["attributes"].items()}
        for skin in self.doc.get("skins", []):
            if "inverseBindMatrices" in skin: skin["inverseBindMatrices"] = amap[skin["inverseBindMatrices"]]
        for anim in self.doc.get("animations", []):
            for s in anim["samplers"]:
                for k in ("input", "output"): s[k] = amap[s[k]]
        self.doc["buffers"] = [{"byteLength": len(compact)}]
        encoded = json.dumps(self.doc, separators=(",", ":")).encode()
        encoded += b" " * (-len(encoded) % 4)
        compact.extend(b"\0" * (-len(compact) % 4))
        total = 12 + 8 + len(encoded) + 8 + len(compact)
        Path(path).write_bytes(struct.pack("<4sII", b"glTF", 2, total) +
                               struct.pack("<II", len(encoded), 0x4E4F534A) + encoded +
                               struct.pack("<II", len(compact), 0x004E4942) + compact)


def primitives(glb):
    return [p for n in glb.doc["nodes"] if "mesh" in n
            for p in glb.doc["meshes"][n["mesh"]]["primitives"]]


def triangles(glb):
    return sum(len(glb.read(p["indices"])) // 3 for p in primitives(glb))


def linear_rgb(value):
    x = np.asarray(value)
    return np.where(x <= .0031308, x * 12.92, 1.055 * np.maximum(x, 0) ** (1 / 2.4) - .055)


def pack(rectangles, width, height):
    free = [(0, 0, width, height)]
    placed = {}
    for key, w, h in sorted(rectangles, key=lambda r: (-max(r[1:]), -r[1] * r[2])):
        candidates = [(min(fw - w, fh - h), fw * fh - w * h, y, x)
                      for x, y, fw, fh in free if w <= fw and h <= fh]
        if not candidates: return None
        _, _, y, x = min(candidates)
        placed[key] = (x, y, w, h)
        # Disjoint guillotine free rectangles keep packing bounded even for
        # reconstructed meshes containing hundreds of tiny UV islands.
        chosen = next(f for f in free if f[0] == x and f[1] == y and f[2] >= w and f[3] >= h)
        free.remove(chosen)
        fx, fy, fw, fh = chosen
        if fw-w > fh-h:
            additions = [(x+w, y, fw-w, fh), (x, y+h, w, fh-h)]
        else:
            additions = [(x+w, y, fw-w, h), (x, y+h, fw, fh-h)]
        free.extend(r for r in additions if r[2] > 0 and r[3] > 0)
    return placed


def optimize(source, destination, budget, reduced=None):
    glb = GLB(source)
    before = len(primitives(glb))
    before_triangles = triangles(glb)
    # All current candidates have the same skin and identity mesh transforms.
    nodes = [n for n in glb.doc["nodes"] if "mesh" in n]
    assert len({n.get("skin") for n in nodes}) == 1
    for n in nodes:
        assert not any(k in n for k in ("matrix", "translation", "rotation", "scale")), n
    animated = {c["target"]["node"] for a in glb.doc["animations"] for c in a["channels"]}
    assert not any(i in animated and "mesh" in n for i, n in enumerate(glb.doc["nodes"]))
    if reduced:
        data = np.load(reduced)
        parts = []
        for i in range(int(data["count"])):
            parts.append({k: data[f"{i}_{k}"] for k in ("POSITION", "NORMAL", "JOINTS_0", "WEIGHTS_0", "TEXCOORD_0", "indices", "material")})
    else:
        parts = []
        for p in primitives(glb):
            assert p.get("mode", 4) == 4 and not p.get("targets")
            mat = glb.doc["materials"][p["material"]]
            coord = mat.get("pbrMetallicRoughness", {}).get("baseColorTexture", {}).get("texCoord", 0)
            values = {k: glb.read(v) for k, v in p["attributes"].items() if k in ("POSITION", "NORMAL", "JOINTS_0", "WEIGHTS_0")}
            values["TEXCOORD_0"] = glb.read(p["attributes"][f"TEXCOORD_{coord}"]) if f"TEXCOORD_{coord}" in p["attributes"] else np.zeros((len(values["POSITION"]), 2))
            values.update(indices=glb.read(p["indices"]).ravel(), material=p["material"])
            parts.append(values)
    tiles, records = {}, []
    for part in parts:
        material_index = int(part["material"])
        mat = glb.doc["materials"][material_index]
        assert mat.get("alphaMode", "OPAQUE") == "OPAQUE"
        assert not any(k in mat for k in ("normalTexture", "emissiveTexture", "occlusionTexture")), mat
        assert not any(k != "KHR_materials_emissive_strength" for k in mat.get("extensions", {})), mat
        emission = tuple(mat.get("emissiveFactor", [0,0,0]))
        pbr = mat.get("pbrMetallicRoughness", {})
        assert "metallicRoughnessTexture" not in pbr
        assert pbr.get("baseColorFactor", [1, 1, 1, 1])[3] == 1
        uv = part["TEXCOORD_0"]
        if "baseColorTexture" in pbr:
            texture = glb.doc["textures"][pbr["baseColorTexture"]["index"]]
            source_index = texture.get("source", texture.get("extensions", {}).get("EXT_texture_webp", {}).get("source"))
            assert source_index is not None, texture
            image = glb.image(source_index)
            # Connected UV components avoid reserving the unused full source map.
            parent = np.arange(len(uv))
            def find(a):
                while parent[a] != a:
                    parent[a] = parent[parent[a]]; a = parent[a]
                return a
            same_uv = {}
            for index, value in enumerate(uv):
                key_uv = tuple(np.round(value, 6))
                if key_uv in same_uv: parent[find(index)] = find(same_uv[key_uv])
                else: same_uv[key_uv] = index
            for tri in part["indices"].reshape(-1, 3):
                a = find(int(tri[0]))
                for b in tri[1:]: parent[find(int(b))] = a
            components = {}
            for tri in part["indices"].reshape(-1, 3): components.setdefault(find(int(tri[0])), []).append(tri)
            groups = list(components.values())
        else:
            image = None
            groups = [part["indices"].reshape(-1, 3)]
        for group in groups:
            indices = np.asarray(group).ravel()
            vertices, remap = np.unique(indices, return_inverse=True)
            piece = {k: part[k][vertices].copy() for k in ("POSITION", "NORMAL", "JOINTS_0", "WEIGHTS_0", "TEXCOORD_0")}
            piece["indices"] = remap
            if image:
                coords = uv[vertices]
                assert coords.min() >= -.001 and coords.max() <= 1.001, "Tiled UVs need baking"
                lo = np.floor(np.maximum(coords.min(axis=0), 0) * image.size).astype(int)
                hi = np.ceil(np.minimum(coords.max(axis=0), 1) * image.size).astype(int)
                hi = np.maximum(hi, lo + 1)
                box = tuple(lo) + tuple(hi)
                key = (source_index, tuple(pbr.get("baseColorFactor", [1, 1, 1, 1])), pbr.get("roughnessFactor", 1), pbr.get("metallicFactor", 1), emission, box)
                tile = image.crop(box)
                factor = np.array(pbr.get("baseColorFactor", [1, 1, 1, 1])[:3])
                if not np.allclose(factor, 1):
                    rgb = np.asarray(tile) / 255.0
                    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
                    tile = Image.fromarray(np.uint8(np.clip(linear_rgb(linear * factor), 0, 1) * 255 + .5))
                piece["TEXCOORD_0"] = (coords * image.size - lo) / (hi - lo)
            else:
                key = (tuple(pbr.get("baseColorFactor", [1, 1, 1, 1])), pbr.get("roughnessFactor", 1), pbr.get("metallicFactor", 1), emission)
                color = tuple(np.uint8(np.clip(linear_rgb(pbr.get("baseColorFactor", [1, 1, 1, 1])[:3]), 0, 1) * 255 + .5))
                tile = Image.new("RGB", (4, 4), color)
                piece["TEXCOORD_0"][:] = .5
            if key not in tiles:
                tiles[key] = (tile, (255, round(255 * pbr.get("roughnessFactor", 1)), round(255 * pbr.get("metallicFactor", 1))), tuple(np.uint8(np.clip(linear_rgb(emission),0,1)*255+.5)))
            records.append((key, piece))
    # Normal/mesh seams can split UV islands whose bounding rectangles overlap.
    # Share their source region when one encompassing crop uses fewer texels than
    # duplicating the overlapping rectangles in the atlas.
    texture_groups = {}
    for key in tiles:
        if len(key) == 6: texture_groups.setdefault(key[:-1], []).append(key)
    for group, keys in texture_groups.items():
        lo = np.min([k[-1][:2] for k in keys], axis=0)
        hi = np.max([k[-1][2:] for k in keys], axis=0)
        area_sum = sum(tiles[k][0].width * tiles[k][0].height for k in keys)
        if len(keys) < 2 or np.prod(hi-lo) >= area_sum: continue
        new_key = group + (tuple(lo) + tuple(hi),)
        tile = glb.image(group[0]).crop(new_key[-1])
        factor = np.array(group[1][:3])
        if not np.allclose(factor, 1):
            rgb = np.asarray(tile) / 255.0
            linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
            tile = Image.fromarray(np.uint8(np.clip(linear_rgb(linear * factor), 0, 1) * 255 + .5))
        values, emit = tiles[keys[0]][1:]
        for index, (key, piece) in enumerate(records):
            if key not in keys: continue
            box = np.array(key[-1])
            piece["TEXCOORD_0"] = (piece["TEXCOORD_0"] * (box[2:]-box[:2]) + box[:2]-lo) / (hi-lo)
            records[index] = (new_key, piece)
        for key in keys: del tiles[key]
        tiles[new_key] = (tile, values, emit)
    padding = 4
    print("PACK", Path(source).name, len(tiles), "tiles", flush=True)
    scale = 1.0
    while True:
        sizes = {k: (max(4, round(t.width * scale)), max(4, round(t.height * scale))) for k, (t, _, _) in tiles.items()}
        rectangles = [(k, w + 2 * padding, h + 2 * padding) for k, (w, h) in sizes.items()]
        area = sum(w * h for _, w, h in rectangles)
        dimensions = list(range(12, 65, 4)) + list(range(128, 2049, 64)) if area < 4096 else range(64, 2049, 64)
        candidates = sorted((w*h, w, h) for w in dimensions for h in dimensions
                            if w*h >= area and w >= max(r[1] for r in rectangles) and h >= max(r[2] for r in rectangles))
        placements = None
        for _, width, height in candidates:
            placements = pack(rectangles, width, height)
            if placements: break
        if placements: break
        scale *= .75
        assert scale > .1, "Atlas cannot fit"
    atlas = Image.new("RGB", (width, height))
    orm = Image.new("RGB", (width, height), (255, 255, 0))
    emissive = Image.new("RGB", (width, height))
    for key, (tile, values, emit) in tiles.items():
        x, y, w, h = placements[key]
        tile = tile.resize(sizes[key], Image.Resampling.LANCZOS)
        padded = np.pad(np.array(tile), ((padding, padding), (padding, padding), (0, 0)), mode="edge")
        atlas.paste(Image.fromarray(padded), (x, y)); orm.paste(values, (x, y, x+w, y+h))
        emissive.paste(emit, (x,y,x+w,y+h))
    merged = {k: [] for k in ("POSITION", "NORMAL", "JOINTS_0", "WEIGHTS_0", "TEXCOORD_0")}
    indices, offset = [], 0
    for key, piece in records:
        x, y, _, _ = placements[key]
        piece["TEXCOORD_0"] = (piece["TEXCOORD_0"] * sizes[key] + (x+padding, y+padding)) / (width, height)
        for k in merged: merged[k].append(piece[k])
        indices.append(piece["indices"] + offset); offset += len(piece["POSITION"])
    attrs = {k: glb.accessor(np.concatenate(v), 5123 if k == "JOINTS_0" else 5126) for k, v in merged.items()}
    index_accessor = glb.accessor(np.concatenate(indices), 5125)
    glb.doc["images"] = []

    exported_images = [(atlas, "basecolor"), (orm, "orm")]
    has_emission = any(any(emit) for _, _, emit in tiles.values())
    if has_emission: exported_images.append((emissive,"emission"))
    for image, suffix in exported_images:

        buf = io.BytesIO(); image.save(buf, format="PNG")
        glb.doc["images"].append({"name": "Character_" + suffix, "bufferView": glb.blob(buf.getvalue()), "mimeType": "image/png"})
    glb.doc["textures"] = [{"source": 0, "sampler": 0}, {"source": 1, "sampler": 0}]
    if has_emission: glb.doc["textures"].append({"source":2,"sampler":0})
    for extension_key in ("extensionsUsed", "extensionsRequired"):
        if extension_key in glb.doc:
            glb.doc[extension_key] = [x for x in glb.doc[extension_key] if x != "EXT_texture_webp"]
            if not glb.doc[extension_key]: del glb.doc[extension_key]
    glb.doc["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]
    glb.doc["materials"] = [{"name": "Character_RGB_Atlas", "alphaMode": "OPAQUE", "doubleSided": True,
        "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicRoughnessTexture": {"index": 1},
                                 "metallicFactor": 1, "roughnessFactor": 1}}]
    if has_emission: glb.doc["materials"][0].update(emissiveTexture={"index":2},emissiveFactor=[1,1,1])
    glb.doc["meshes"] = [{"name": "CharacterCombined", "primitives": [{"attributes": attrs, "indices": index_accessor, "material": 0}]}]
    for i, n in enumerate(nodes):
        if i == 0: n["mesh"] = 0
        else:
            del n["mesh"]; n.pop("skin", None)
    final_triangles = len(np.concatenate(indices)) // 3
    if final_triangles > budget:
        raise ValueError(f"Character exceeds budget: {final_triangles} > {budget}")
    glb.save(destination)

    result = {"file": str(destination), "model_surfaces_before": before,
              "surfaces_before": before, "surfaces_after": 1,
              "triangles_before": before_triangles,
              "triangles_after": final_triangles,
              "atlas_size": [width, height], "packed_tiles": len(tiles), "source_scale": scale,
              "packing_utilization": round(area / (width*height), 4),
              "content_utilization": round(sum(w*h for w, h in sizes.values()) / (width*height), 4),
              "animations": len(glb.doc["animations"])}

    print(json.dumps(result), flush=True)
    return result



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-triangles", type=int, required=True)
    parser.add_argument("--reduced", type=Path)
    args = parser.parse_args()
    if args.max_triangles < 1 or args.input.resolve() == args.output.resolve():
        parser.error("Use a positive budget and a separate output file")
    optimize(args.input, args.output, args.max_triangles, args.reduced)
