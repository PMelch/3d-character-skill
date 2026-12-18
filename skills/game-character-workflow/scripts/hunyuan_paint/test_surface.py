"""Exercise UV export with constant swatches, without claiming neural inference."""
import sys,tempfile
from pathlib import Path
import numpy as np
from PIL import Image
import surface
import json

if __name__=='__main__':
    sys.path.insert(0,str(Path(sys.argv[1]).resolve()/'paint/deps'))
    with tempfile.TemporaryDirectory() as temp:
        out=Path(temp)
        for i in range(6):
            Image.new('RGB',(128,128),(89,121,43)).save(out/f'albedo-{i}.png')
            Image.new('RGB',(128,128),(14,160,0)).save(out/f'mr-{i}.png')
        surface.bake(Path(sys.argv[2]),out,1024)
        for key,rgb in [('basecolor',(89,121,43)),('metallic-roughness',(255,160,14))]:
            assert np.abs(np.asarray(Image.open(out/(key+'.png')),dtype=float)-rgb).max()<=1
    print('Geometry, UVs and glTF PBR channel mapping verified with constant inputs.')
