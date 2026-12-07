"""The CPU sphere fit recovers the center and diameter from a partial depth view."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import identity as ident


class SphereFitTest(unittest.TestCase):
    def test_partial_sphere_with_offset_initial_center(self):
        radius = 17.0
        center = np.array([23., 47., radius])
        x, y = np.meshgrid(np.linspace(1., 12., 8), np.linspace(-7., 7., 8))
        surface = np.column_stack((x.ravel(), y.ravel(), np.sqrt(radius**2 - x.ravel()**2 - y.ravel()**2)))
        points = surface + center
        camera = np.array([0., 30., 120.])
        depth = camera[2] - points[:, 2]
        rays = (points - camera) / depth[:, None]
        ev = SimpleNamespace(P=points, O=camera, D=rays, z=depth, len=np.linalg.norm(rays, axis=1),
                             own=np.ones(len(points), dtype=bool))

        fit, = ident.fit_block(ev, (center[0] + 6., center[1], 22., 24., 1.1, 32.),
                               kinds=("球",), device="cpu")
        np.testing.assert_allclose(fit["params"], [2 * radius], atol=0.1)
        np.testing.assert_allclose(fit["xyt"][:2], center[:2], atol=0.1)
