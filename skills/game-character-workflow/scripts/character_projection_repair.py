"""Material-constrained reference sampling for local reconstruction texture repair.

UV projection uses upward v, whereas RegionSampler uses image-space downward v.
This module has no Blender dependency so the contamination rules can be tested.
"""
from __future__ import annotations

import numpy as np


def projection_pixel(u, v, bbox, flip=False):
    x0, y0, x1, y1 = bbox
    if flip: u = 1 - u
    return (round(x0 + u * (x1 - x0)), round(y1 - v * (y1 - y0)))


class RegionSampler:
    """Nearest reference texel inside an explicitly supplied semantic region.

    Invalid or occluded projections extend ONLY that material's valid colors.
    Never use transparent/background pixels or switch to another material.
    """
    def __init__(self, rgba, masks):
        from scipy.ndimage import distance_transform_edt
        self.rgba = np.asarray(rgba, dtype=np.float32)
        if self.rgba.ndim != 3 or self.rgba.shape[2] != 4:
            raise ValueError('Expected an RGBA reference array')
        self.height, self.width = self.rgba.shape[:2]
        self.nearest = {}
        for name, mask in masks.items():
            valid = np.asarray(mask, dtype=bool) & (self.rgba[:, :, 3] > .5)
            if valid.shape != (self.height, self.width) or not valid.any():
                raise ValueError(f'No opaque source pixels in material region {name}')
            self.nearest[name] = distance_transform_edt(~valid, return_distances=False,
                                                        return_indices=True)

    def sample_pixel(self, x, y, region):
        x = int(np.clip(round(x), 0, self.width - 1))
        y = int(np.clip(round(y), 0, self.height - 1))
        iy, ix = self.nearest[region][:, y, x]
        return self.rgba[iy, ix, :3].copy(), (int(ix), int(iy))

    def sample(self, u, v, region):
        return self.sample_pixel(u * (self.width - 1), v * (self.height - 1), region)

    def extended_image(self, region):
        """Image suitable for emission baking, with no unsafe pixels anywhere."""
        iy, ix = self.nearest[region]
        image = self.rgba[iy, ix].copy()
        image[:, :, 3] = 1
        return image
