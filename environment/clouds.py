"""Distant low-poly clouds that frame the diorama."""
from __future__ import annotations

import numpy as np

from core.geometry import MeshBuilder, MeshData


def build_cloud_mesh() -> MeshData:
    builder = MeshBuilder()
    rng = np.random.default_rng(303)
    clusters = [
        (-22.0, 14.5, -26.0, 1.2),
        (23.0, 17.0, -18.0, 1.0),
        (-27.0, 19.0, 6.0, 0.9),
        (15.0, 21.5, -31.0, 1.3),
        (2.0, 24.0, -40.0, 1.1),
    ]
    for cx, cy, cz, scale in clusters:
        puffs = 4
        for k in range(puffs):
            off = np.array([
                rng.uniform(-2.2, 2.2) * scale,
                rng.uniform(-0.35, 0.55) * scale,
                rng.uniform(-1.4, 1.4) * scale,
            ])
            radii = (rng.uniform(1.4, 2.6) * scale,
                     rng.uniform(0.8, 1.5) * scale,
                     rng.uniform(1.2, 2.2) * scale)
            color = (252, 253, 255) if k % 2 == 0 else (226, 236, 245)
            builder.add_ellipsoid((cx, cy, cz) + off, radii, color,
                                  segments=9, rings=5, color_jitter=0.03, rng=rng,
                                  shade=False)
    return builder.build()
