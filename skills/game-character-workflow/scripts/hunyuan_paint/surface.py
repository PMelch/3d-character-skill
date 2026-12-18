"""CPU rasterization for Tencent's six orthographic controls and UV projection."""
from pathlib import Path
import numpy as np
from numba import njit
import trimesh
from PIL import Image,ImageOps
from scipy import ndimage
import json
import cv2

CAMERAS=[(0,0),(0,90),(0,180),(0,270),(90,0),(-90,0)]
WEIGHTS=[1.,.1,.5,.1,.05,.05]

@njit
def raster(points, faces, size):
    """Orthographic z buffer, winner triangle and barycentric coordinates."""
    ids=np.full((size,size),-1,np.int32)
    depth=np.full((size,size),-10.,np.float32)
    bary=np.zeros((size,size,3),np.float32)
    for i in range(len(faces)):
        a,b,c=faces[i]
        x,y,z=points[a]
        u,v,w=points[b]
        p,q,r=points[c]
        det=(v-q)*(x-p)+(p-u)*(y-q)
        if abs(det)<1.e-10: continue
        for row in range(max(0,int(np.ceil(min(y,v,q)))),min(size,int(max(y,v,q))+1)):
            for col in range(max(0,int(np.ceil(min(x,u,p)))),min(size,int(max(x,u,p))+1)):
                f=((v-q)*(col-p)+(p-u)*(row-q))/det
                g=((q-y)*(col-p)+(x-p)*(row-q))/det
                h=1-f-g
                if min(f,g,h)<-1.e-6: continue
                d=f*z+g*w+h*r
                if d<=depth[row,col]: continue
                depth[row,col]=d
                ids[row,col]=i
                bary[row,col,0]=f
                bary[row,col,1]=g
                bary[row,col,2]=h
    return ids,depth,bary

def transform(mesh):
    # Same basis change and normalization as hy3dpaint MeshRender.set_mesh.
    xyz=np.array(mesh.vertices[:,[0,2,1]],dtype=np.float64)*[-1,1,-1]
    xyz-=(xyz.min(0)+xyz.max(0))/2
    xyz*=1.15/(2*np.linalg.norm(xyz,axis=1).max())
    return trimesh.Trimesh(xyz,mesh.faces,process=False)

def camera(elev,azim):
    e,a=np.radians([-elev,azim+90])
    front=np.array([np.cos(e)*np.cos(a),np.cos(e)*np.sin(a),np.sin(e)])
    right=np.array([-np.sin(a),np.cos(a),0])
    return np.array([right,np.cross(front,right),front])

def screen(vertices,basis,size):
    loc=vertices@basis.T
    loc[:,:2]=(loc[:,:2]/1.2+.5)*(size-1)
    return loc

def interpolate(array,faces,ids,bary):
    return np.einsum('ij,ijk->ik',bary,array[faces[ids]])

def read_mesh(path):
    mesh=trimesh.load(path,force='mesh',process=False)
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError('Invalid geometry')
    return mesh

def prepare(mesh_path,image_path,out,size):
    model=transform(read_mesh(mesh_path))
    # Preserve the reference aspect ratio (the worm is wide).
    ref=Image.open(image_path).convert('RGBA')
    ref=ImageOps.pad(ref,(size,size),method=Image.Resampling.LANCZOS,color=(255,255,255,0))
    bg=Image.new('RGB',(size,size),'white')
    bg.paste(ref,mask=ref.getchannel('A'))
    bg.save(out/'reference.png')
    for i,angles in enumerate(CAMERAS):
        res=2*size
        ids,_,bc=raster(screen(model.vertices,camera(*angles),res),np.asarray(model.faces),res)
        valid=ids>=0
        if not valid.any(): raise RuntimeError('Empty view')
        pos=interpolate(model.vertices,model.faces,ids[valid],bc[valid])
        for kind,values in [('normal',.5+.5*model.face_normals[ids[valid]]),('position',.5-pos/1.15)]:
            pixels=np.full((res,res,3),255,np.uint8)
            pixels[valid]=(values.clip(0,1)*255).astype('uint8')
            Image.fromarray(pixels).resize((size,size),Image.Resampling.BICUBIC).save(out/f'{kind}-{i}.png')
    montage(out,'controls',['normal','position'])

def montage(out,name,kinds):
    sheet=Image.new('RGB',(6*192,len(kinds)*192),'white')
    for row,kind in enumerate(kinds):
        for i in range(6):
            with Image.open(out/f'{kind}-{i}.png') as im:
                sheet.paste(im.resize((192,192)),(i*192,row*192))
    sheet.save(out/f'{name}.png')

def bake(mesh_path,out,size=2048):
    import xatlas
    original=read_mesh(mesh_path)
    mesh=transform(original)
    atlas=xatlas.Atlas()
    atlas.add_mesh(np.asarray(original.vertices,np.float32),np.asarray(original.faces,np.uint32))
    opts=xatlas.PackOptions()
    opts.resolution=size
    opts.padding=6
    atlas.generate(pack_options=opts)
    mapping,indices,uv=atlas[0]
    faces=mapping[indices]
    if not np.array_equal(faces,original.faces):
        raise RuntimeError('Unexpected face changes during UV mapping')
    uvpos=np.c_[uv[:,0]*size-.5,(1-uv[:,1])*size-.5,np.ones(len(uv))]
    ids,_,bc=raster(uvpos,indices,size)
    valid=ids>=0
    tris=ids[valid]
    pos=interpolate(mesh.vertices,faces,tris,bc[valid])
    # Interpolate for continuous view blending across edges. Keep the actual
    # face orientation for visibility so an occluded lip cannot bleed through.
    normal=interpolate(mesh.vertex_normals,faces,tris,bc[valid])
    normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1.e-8)
    acc=np.zeros((len(pos),5),np.float32)
    weights=np.zeros(len(pos),np.float32)
    res=1536
    for i,angles in enumerate(CAMERAS):
        rot=camera(*angles)
        _,depth,_=raster(screen(mesh.vertices,rot,res),faces,res)
        xy=screen(pos,rot,res)
        x,y=np.rint(xy[:,:2]).astype(int).T
        # MeshRender's reflected coordinates use the look direction (-Z).
        cosine=normal@(-rot[2])
        front=(mesh.face_normals@(-rot[2]))[tris]
        visible=(np.abs(depth[y,x]-xy[:,2])<.0028)&(cosine>.08)&(front>0.)
        values=np.concatenate([np.asarray(Image.open(out/f'albedo-{i}.png'))[:,:,:3],
                               np.asarray(Image.open(out/f'mr-{i}.png'))[:,:,:2]],axis=2)
        pix=xy[visible,:2].astype(np.float32)/(res-1)*(len(values)-1)
        col=ndimage.map_coordinates
        sample=np.stack([col(values[:,:,j],pix[:,::-1].T,order=1,mode='nearest') for j in range(5)],axis=1)
        # Suppress near-silhouette samples to reduce bleed from the background.
        dist=cv2.distanceTransform((depth>-2).astype('uint8'),cv2.DIST_L2,3)[y[visible],x[visible]]
        # Lateral, top and bottom maps are equally well sampled on long forms.
        w=(cosine[visible]**4*np.sqrt(WEIGHTS[i])*np.clip(dist/9.,.02,1)).astype('float32')
        acc[visible]+=sample*w[:,None]
        weights[visible]+=w
    known=weights>1.e-8
    coverage=float(known.mean())
    if coverage<.75: raise RuntimeError(f'Projection coverage {coverage:.1%} too low')
    colors=acc[known]/weights[known,None]
    # Nearest surface-space fill for occluded texels, then UV padding for mipmaps.
    from scipy.spatial import cKDTree
    acc[known]=colors
    if not np.all(known):
        tree=cKDTree(pos[known])
        acc[~known]=colors[tree.query(pos[~known])[1]]
    pixels=np.zeros((size,size,5),np.uint8)
    pixels[valid]=np.clip(np.rint(acc),0,255).astype(np.uint8)
    near=ndimage.distance_transform_edt(~valid,return_distances=False,return_indices=True)
    pixels=pixels[tuple(near)]
    base=Image.fromarray(pixels[:,:,:3])
    # Paint predicts R=metallic, G=roughness. glTF uses B=metallic, G=roughness.
    packed=Image.fromarray(np.stack([np.full_like(pixels[:,:,3],255),pixels[:,:,4],pixels[:,:,3]],axis=2))
    base.save(out/'basecolor.png')
    packed.save(out/'metallic-roughness.png')
    material=trimesh.visual.material.PBRMaterial(name='Hunyuan Paint 2.1',baseColorTexture=base,
            metallicRoughnessTexture=packed,metallicFactor=1.,roughnessFactor=1.)
    result=trimesh.Trimesh(vertices=original.vertices[mapping],faces=indices,vertex_normals=original.vertex_normals[mapping],
            visual=trimesh.visual.TextureVisuals(uv=uv,material=material),process=False)
    glb=out/'painted.glb'
    result.export(glb)
    check=read_mesh(glb)
    assert np.array_equal(check.triangles.astype('f4'),original.triangles.astype('f4'))
    assert np.allclose(check.visual.uv,uv,atol=1.e-6)
    mat=check.visual.material
    assert np.array_equal(np.asarray(mat.baseColorTexture.convert('RGB')),np.asarray(base))
    assert np.array_equal(np.asarray(mat.metallicRoughnessTexture.convert('RGB')),np.asarray(packed))
    audit=dict(coverage=coverage,triangles=len(check.faces),vertices_after_uv_split=len(check.vertices),
               unchanged_triangles=True,uv_verified=True,embedded_textures_verified=True,
               texture_size=size,channels_mean=acc.mean(0).tolist(),channels_std=acc.std(0).tolist())
    (out/'export.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(audit,flush=True)
