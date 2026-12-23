#! /usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests of the solver on curvilinear grids. Run them with::

    python -m unittest tests/test_curvi.py
"""

import os
import pathlib
import tempfile
import unittest

# CfgSetup writes in ~/.nsfds3 : keep user files safe
_HOME = tempfile.TemporaryDirectory()
os.environ['HOME'] = _HOME.name

import numpy as np
from scipy.interpolate import griddata

from nsfds3.cpgrid import CartesianGrid, CurvilinearGrid
from nsfds3.solver import CfgSetup, FDTD
from nsfds3.utils import Hdf5Wrapper


def mountain(x, y):
    """Mountain periodic following x."""
    xsine = np.linspace(-np.pi, np.pi, x.shape[0])
    sine = np.sin(xsine / 0.1)
    profile = np.zeros_like(x)
    for i in range(x.shape[1]):
        profile[:, i] = (2 / (i / 50 + 1)) * (sine - xsine**2)
    return x.copy(), y + profile


def wavy(x, y):
    """Distort the inside of the domain only : boundaries are those of the cartesian grid."""
    lx, ly = np.ptp(x), np.ptp(y)
    bump = np.sin(np.pi * (x - x.min()) / lx)**2 * np.sin(np.pi * (y - y.min()) / ly)**2
    return x + 2 * bump, y + 3 * bump


def run(shape, bc, grid, nt, S0, origin=None, **kwargs):
    """Run a simulation and return mesh and acoustic pressure at last iteration."""
    directory = pathlib.Path(tempfile.mkdtemp(dir=_HOME.name))
    (directory / 'test.conf').write_text(f'[general]\nquiet=True\n[geometry]\nshape={shape}\nsteps=(1., 1.)\nbc={bc}\n'
                                         f'[sources]\non={bool(S0)}\norigin={origin or (shape[0]//2, shape[1]//2)}\n'
                                         f'S0={S0}\nBx=6\nBy=6\n[solver]\nnt={nt}\nns={nt}\n')
    cfg = CfgSetup(directory / 'test.conf')
    args, kw = cfg.geo.args
    msh = grid(*args, **{**kw, **kwargs})
    FDTD(cfg, msh, quiet=True).run()
    with Hdf5Wrapper(cfg.files.data_path) as data:
        return msh, data.get(view='p', iteration=nt).T


class Curvilinear(unittest.TestCase):

    def test_fluid_at_rest(self):
        """Nothing must happen without source, whatever the grid."""
        _, p = run((128, 96), 'PPWW', CurvilinearGrid, 50, 0, curvfunc=mountain)
        self.assertLess(np.abs(p).max(), 1e-3)

    def test_periodic_mountain(self):
        """Pulse over a mountain with periodic boundaries."""
        _, p = run((128, 96), 'PPWW', CurvilinearGrid, 200, 10, curvfunc=mountain)
        self.assertTrue(np.isfinite(p).all())
        self.assertLess(np.abs(p).max(), 10)
        self.assertGreater(np.abs(p).max(), 0.1)

    def test_periodic_metrics(self):
        """Metrics must be computed periodically, as in the solver, and not depend on the position of the bounds."""
        def func(x, y, shift):
            return x.copy(), y + 3 * np.cos(2 * np.pi * (x + shift) / 64) * np.sin(np.pi * y / 47)**2

        for name in ('J', 'dx_du', 'dx_dv', 'dy_du', 'dy_dv'):
            with self.subTest(name=name):
                m1, m2 = [getattr(CurvilinearGrid((64, 48), (1., 1.), bc='PPWW', curvfunc=lambda x, y: func(x, y, s)), name)
                          for s in (0, 20)]
                np.testing.assert_allclose(np.roll(m1, -20, axis=0), m2, atol=1e-8)

    def test_same_solution_as_cartesian_grid(self):
        for bc in ('WWWW', 'PPWW'):
            with self.subTest(bc=bc):
                # The central point, where the source is, is moved by (2, 3) by the transformation
                crt, ref = run((121, 101), bc, CartesianGrid, 80, 10, origin=(62, 53))
                crv, p = run((121, 101), bc, CurvilinearGrid, 80, 10, origin=(60, 50), curvfunc=wavy)
                p = griddata(tuple(a.ravel() for a in crv.paxis), p.ravel(), tuple(crt.paxis), method='cubic')
                inner = slice(3, -3), slice(3, -3)
                self.assertLess(np.abs(p - ref)[inner].max(), 0.01 * np.abs(ref).max())


if __name__ == '__main__':
    unittest.main()
