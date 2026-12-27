#! /usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Non-regression tests of the solver. Run them with::

    python -m unittest tests/test_regressions.py
"""

import ast
import contextlib
import ctypes
import importlib
import io
import itertools
import os
import pathlib
import pickle
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
import warnings
from configparser import ConfigParser
from unittest import mock

# CfgSetup writes in ~/.nsfds3 : keep user files safe
_HOME = tempfile.TemporaryDirectory()
os.environ['HOME'] = _HOME.name

import h5py
import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from scipy.optimize import root
from scipy.special import eval_legendre, jv, jvp, spherical_jn, spherical_yn, yv, yvp

from libfds import cfdtd
from libfds.cfdtd import cFdtd
from libfds.filters import laplacian, sfilter
from nsfds3 import main
from nsfds3.cpgrid import CartesianGrid, CurvilinearGrid, Obstacle, ObstacleSet, TestCases, build_mesh
from nsfds3.cpgrid.utils import GridError, grid_from_size
from nsfds3.graphics import MPLViewer
from nsfds3.materials import Air
from nsfds3.graphics.graphics import PlyViewer
from nsfds3.solver import CfgSetup, CustomInitialConditions, Diverged, FDTD
from nsfds3.solver.atmosphere import interpolate
from nsfds3.solver.averages import Averages, weights
from nsfds3.solver.options import OPTIONS, SIDES
from nsfds3.solver.impedance import Material
from nsfds3.solver.relaxation import attenuation, relaxation_frequencies
from nsfds3.solver.sources import Source
from nsfds3.solver.walls import derivative, half_order
from nsfds3.graphics.preview import draw, preview
from nsfds3.solver.immersed import Placement, PlacementError, Shape, extrapolation
from nsfds3.solver.motion import Motion
from nsfds3.solver.solids import Solid
from nsfds3.solver.solids import extrapolation as extrapolation3d
from nsfds3.utils import Hdf5Wrapper, misc
from nsfds3.utils import files as misc_files
from nsfds3.utils.fdutils import fd_coefficients


class Fields:
    """Minimal initial conditions."""

    has_old_fields = False

    def __init__(self, p=None, vx=None, vy=None, vz=None):
        self.p, self.vx, self.vy, self.vz = p, vx, vy, vz


class OldFields:
    """Minimal initial conditions based on conservative variables."""

    has_old_fields = True

    def __init__(self, **fields):
        for name, value in fields.items():
            setattr(self, f'_{name}', np.ascontiguousarray(value))


def make_cfg(text, directory=None, name='test.conf'):
    directory = directory or tempfile.mkdtemp(dir=_HOME.name)
    file = pathlib.Path(directory) / name
    file.write_text('[general]\nquiet=True\n' + text)
    return CfgSetup(file)


def simple_cfg(shape, bc, solver='', geometry='', steps=None):
    steps = steps or (1., ) * len(shape)
    return make_cfg(f'[geometry]\nshape={shape}\nsteps={steps}\nbc={bc}\n{geometry}'
                    f'[solver]\nnt=1000\n{solver}[sources]\non=False\n')


def advance(solver, cfg, n):
    for cfg.sol.it in range(cfg.sol.it + 1, cfg.sol.it + n + 1):
        solver.efluxes_integrate()
        solver.vfluxes_integrate()
        solver.sf_apply()
        solver.sc_apply()
        solver.vrt_update()


def acoustic_pressure(solver):
    return np.array(solver.p) - solver.p0


class Periodic(unittest.TestCase):
    """Solution must not depend on the location of the periodic boundaries."""

    def check(self, shape, bc, shift, obstacle=None, n=25):
        axes = tuple(range(len(shape)))
        x = np.meshgrid(*[np.arange(s) - s // 2 for s in shape], indexing='ij')
        p = 100 * np.exp(-sum((xi - i) ** 2 * (1 + 0.3 * i) for i, xi in enumerate(x)) / 10)
        out = []
        for s in ((0, ) * len(shape), shift):
            cfg = simple_cfg(shape, bc)
            obs = []
            if obstacle:
                origin, size = obstacle
                obs = [Obstacle(tuple(o + i for o, i in zip(origin, s)), size, env=shape, bc='WW' * len(shape))]
            msh = CartesianGrid(shape, steps=(1., ) * len(shape), bc=bc, obstacles=obs)
            solver = cFdtd(cfg, msh, Fields(p=np.ascontiguousarray(np.roll(p, s, axes))))
            advance(solver, cfg, n)
            out.append(np.roll(acoustic_pressure(solver), [-i for i in s], axes))
        self.assertGreater(abs(out[0]).max(), 1)
        self.assertLess(abs(out[0] - out[1]).max(), 1e-7)

    def test_2d(self):
        self.check((48, 40), 'PPPP', (22, 17))
        self.check((48, 40), 'PPWW', (22, 0))
        self.check((48, 40), 'WWPP', (0, 17))

    def test_2d_obstacle(self):
        self.check((64, 48), 'PPPP', (0, 7), obstacle=((40, 15), (12, 12)))

    def test_obstacle_too_close(self):
        """Uncentered schemes are not able to cross periodic boundaries."""
        for y in (6, 31):
            obs = [Obstacle((40, y), (12, 12), env=(64, 48), bc='WWWW')]
            with self.assertRaises(GridError):
                CartesianGrid((64, 48), bc='PPPP', obstacles=obs)

    def test_3d(self):
        self.check((36, 32, 28), 'PPPPPP', (16, 14, 12))
        self.check((36, 32, 28), 'PPWWWW', (16, 0, 0))
        self.check((36, 32, 28), 'WWPPWW', (0, 14, 0))
        self.check((36, 32, 28), 'WWWWPP', (0, 0, 12))

    def test_3d_vs_2d(self):
        """Fields that are invariant along a periodic axis must be the solution of the 2d problem."""
        n = 40, 36
        x, y = np.meshgrid(*[np.arange(s) - s // 3 for s in n], indexing='ij')
        p = 2e4 * np.exp(-(x ** 2 + 1.3 * (y - 1) ** 2) / 10)
        for bc in ('PPPP', 'WWWW', 'PPWW', 'WWPP'):
            cfg = simple_cfg(n, bc)
            ref = cFdtd(cfg, CartesianGrid(n, steps=(1., 1.), bc=bc), Fields(p=p))
            advance(ref, cfg, 20)
            for axis in range(3):
                shape, bc3d = list(n), [bc[:2], bc[2:]]
                shape.insert(axis, 14)
                bc3d.insert(axis, 'PP')
                shape, bc3d = tuple(shape), ''.join(bc3d)
                cfg = simple_cfg(shape, bc3d)
                msh = CartesianGrid(shape, steps=(1., 1., 1.), bc=bc3d)
                p3d = np.ascontiguousarray(np.broadcast_to(np.expand_dims(p, axis), shape))
                solver = cFdtd(cfg, msh, Fields(p=p3d))
                advance(solver, cfg, 20)
                vrt = (solver.wx, solver.wy, solver.wz)[axis]
                sign = -1 if axis == 1 else 1
                with self.subTest(bc=bc, axis=axis):
                    for v3d, v2d, eps in ((solver.p, ref.p, 1e-6), (vrt, sign * np.array(ref.wz), 1e-8)):
                        diff = abs(np.array(v3d) - np.expand_dims(np.array(v2d), axis))
                        self.assertLess(diff.max(), eps)


class SlipWalls(unittest.TestCase):
    """Without viscous fluxes, fluid must slip along the walls."""

    def solve(self, msh, p, viscous=False, n=150):
        cfg = simple_cfg(msh.shape, msh.bc, solver=f'viscous fluxes={viscous}\n')
        solver = cFdtd(cfg, msh, Fields(p=np.ascontiguousarray(p)))
        advance(solver, cfg, n)
        return solver

    def test_plane_wave(self):
        """Walls parallel to the propagation must have no effect."""
        for ndim, axis in ((2, 0), (2, 1), (3, 0), (3, 1), (3, 2)):
            shape = tuple(50 if i == axis else 15 for i in range(ndim))
            x = np.arange(50).reshape([-1 if i == axis else 1 for i in range(ndim)])
            p0 = 10 * np.cos(2 * np.pi * x / 50) * np.ones(shape)
            out = {}
            for name, bc, viscous in (('ref', 'PP', False), ('slip', 'WW', False), ('stick', 'WW', True)):
                bc = ''.join('PP' if i == axis else bc for i in range(ndim))
                out[name] = acoustic_pressure(self.solve(CartesianGrid(shape, steps=(1., ) * ndim, bc=bc), p0, viscous))
            with self.subTest(ndim=ndim, axis=axis):
                self.assertGreater(abs(out['ref']).max(), 1)
                self.assertLess(abs(out['slip'] - out['ref']).max(), 1e-3)
                self.assertGreater(abs(out['stick'] - out['ref']).max(), 0.5)

    def test_obstacles(self):
        shape = 50, 45
        obs = [Obstacle((0, y), (50, 15), env=shape, bc='WWWW') for y in (0, 30)]
        msh = CartesianGrid(shape, steps=(1., 1.), bc='PPWW', obstacles=obs)
        p = acoustic_pressure(self.solve(msh, 10 * np.cos(2 * np.pi * np.arange(50) / 50)[:, None] * np.ones(shape)))
        self.assertGreater(abs(p[:, 14:31]).max(), 1)
        self.assertLess(np.ptp(p[:, 14:31], axis=1).max(), 1e-3)

    def test_curvilinear(self):
        """The same box, rotated, must give the same solution, without flow through the walls."""
        c, s = np.cos(0.5), np.sin(0.5)
        for shape in ((41, 35), (31, 27, 25)):
            ndim = len(shape)
            args = shape, (1., ) * ndim
            crt = CartesianGrid(*args, bc='WW' * ndim)
            crv = CurvilinearGrid(*args, bc='WW' * ndim, curvfunc=lambda x, y, *z: (c * x - s * y, s * x + c * y, *z))
            x = np.meshgrid(*[np.arange(n) - n // 3 for n in shape], indexing='ij')
            p0 = 100 * np.exp(-sum(xi ** 2 for xi in x) / 10)
            ref, rot = self.solve(crt, p0, n=80), self.solve(crv, p0, n=80)
            u, v = np.array(rot.ru), np.array(rot.rv)
            with self.subTest(ndim=ndim):
                self.assertLess(abs(acoustic_pressure(rot) - acoustic_pressure(ref)).max(), 1e-6 * 100)
                self.assertLess(abs(c * u + s * v - np.array(ref.ru)).max(), 1e-6)
                self.assertLess(abs(c * v - s * u - np.array(ref.rv)).max(), 1e-6)
                self.assertGreater(abs(np.array(ref.ru)[:, 0]).max(), 1e-3)
                ref.efluxes_integrate()     # Filters are applied after the walls
                self.assertEqual(abs(np.array(ref.rv)[:, 0]).max(), 0)

    def test_sheared_edges(self):
        """Walls that are not orthogonal : fluid can only flow along their common edge."""
        shape = 27, 25, 23
        msh = CurvilinearGrid(shape, (1., ) * 3, bc='WWWWWW', curvfunc=lambda x, y, z: (x + 0.4 * y, y + 0.2 * z, z))
        x = np.meshgrid(*[np.arange(n) - n // 3 for n in shape], indexing='ij')
        fld = self.solve(msh, 100 * np.exp(-sum(xi ** 2 for xi in x) / 10), n=60)
        self.assertLess(abs(acoustic_pressure(fld)).max(), 100)
        fld.efluxes_integrate()     # Filters are applied after the walls
        u = np.array([fld.ru, fld.rv, fld.rw])
        self.assertGreater(abs(u[:, 0, 0]).max(), 1e-4)
        for normal, face in (((msh.dx_du, msh.dx_dv, msh.dx_dw), np.s_[0]), ((msh.dy_du, msh.dy_dv, msh.dy_dw), np.s_[:, 0]),
                             ((msh.dz_du, msh.dz_dv, msh.dz_dw), np.s_[:, :, 0])):
            self.assertLess(abs(sum(n[face] * ui[face] for n, ui in zip(normal, u))).max(), 1e-12)


class ObstacleStability(unittest.TestCase):
    """With the default filter, nothing must grow from the corners of the obstacles."""

    options = 'shock capture=False\nvorticity=False\n'

    def check(self, shape, grid=CartesianGrid, n=600, options='', **kwargs):
        ndim = len(shape)
        bc = 'WW' * ndim
        # Uncentered schemes need 11 points between the obstacle and the bounds
        obs = [Obstacle((12, ) * ndim, tuple(s - 24 for s in shape), env=shape, bc=bc)]
        msh = grid(shape, steps=(1., ) * ndim, bc=bc, obstacles=obs, **kwargs)
        x = np.meshgrid(*[np.arange(s) - 6 for s in shape], indexing='ij')
        p0 = np.ascontiguousarray(np.exp(-sum(xi ** 2 for xi in x) / 20))
        for viscous in (True, False):
            cfg = simple_cfg(shape, bc, solver=f'viscous fluxes={viscous}\n{self.options}{options}')
            solver = cFdtd(cfg, msh, Fields(p=p0))
            advance(solver, cfg, n)
            with self.subTest(viscous=viscous):
                self.assertLess(abs(acoustic_pressure(solver)).max(), 1)

    def test_2d(self):
        self.check((60, 55))

    def test_2d_curvilinear(self):
        self.check((60, 55), CurvilinearGrid, curvfunc=lambda x, y: (x.copy(), y + 0.5 * x))

    def test_3d(self):
        self.check((34, 33, 32))

    def test_low_dissipation(self):
        options = 'selective filter low-dissipation=True\n'
        self.check((60, 55), options=options)
        self.check((60, 55), CurvilinearGrid, options=options, curvfunc=lambda x, y: (x.copy(), y + 0.5 * x))
        self.check((34, 33, 32), options=options)

    def test_warning(self):
        obs = [Obstacle((20, 20), (12, 12), env=(60, 60), bc='WWWW')]
        for nu, cfl, obstacles, expected in ((0.2, 0.5, obs, True), (0.2, 0.25, obs, False), (0.2, 0.5, [], False), (0.4, 0.5, obs, False)):
            cfg = simple_cfg((60, 60), 'WWWW', solver=f'selective filter n-strength={nu}\ncfl={cfl}\n')
            msh = CartesianGrid((60, 60), steps=(1., 1.), bc='WWWW', obstacles=obstacles)
            for quiet in (False, True):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    FDTD(cfg, msh, ics=Fields(), quiet=quiet, overwrite=True)
                with self.subTest(nu=nu, cfl=cfl, quiet=quiet):
                    self.assertEqual('too weak' in out.getvalue(), expected)


class LowDissipationFilter(unittest.TestCase):
    """Option `selective filter low-dissipation`."""

    def filtered(self, shape, axis, option):
        """Filter a parabola following axis, and return its variation."""
        bc = 'WW' * len(shape)
        cfg = simple_cfg(shape, bc, solver=f'viscous fluxes=False\nselective filter 0-strength=0.\n{option}')
        solver = cFdtd(cfg, CartesianGrid(shape, steps=(1., ) * len(shape), bc=bc), Fields())
        x = np.arange(shape[axis]).reshape([-1 if i == axis else 1 for i in range(len(shape))])
        field = np.broadcast_to(1 + 0.01 * x ** 2, shape)
        np.asarray(solver.re)[...] = field
        solver.sf_apply()
        return np.moveaxis(np.asarray(solver.re) - field, axis, 0)

    def test_parabola(self):
        """The published filter diffuses a parabola at the first point off a wall. The alternative must not."""
        for shape in ((24, 26), (24, 25, 26)):
            for axis in range(len(shape)):
                with self.subTest(shape=shape, axis=axis):
                    default = self.filtered(shape, axis, '')
                    np.testing.assert_allclose(default[[1, -2]], 0.4 * 0.0789 * 0.01, rtol=1e-2)
                    low = self.filtered(shape, axis, 'selective filter low-dissipation=True\n')
                    self.assertLess(abs(low[[1, -2]]).max(), 1e-12)
                    np.testing.assert_array_equal(low[2:-2], default[2:-2])

    def test_heat(self):
        """Heat must be conserved around an obstacle : the published filter creates 2.4 % in 3000 iterations."""
        n, h = 61, 1e-6
        x, y = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
        weights = np.ones((n, n))
        weights[[0, -1]] /= 2
        weights[:, [0, -1]] /= 2
        weights[20:41, 20:41] = 0
        weights[[20, 40], 21:40] = weights[21:40, [20, 40]] = 0.5
        weights[np.ix_([20, 40], [20, 40])] = 0.75
        cfg = simple_cfg((n, n), 'WWWW', steps=(h, h), solver='shock capture=False\nvorticity=False\nselective filter low-dissipation=True\n')
        obs = [Obstacle((20, 20), (21, 21), env=(n, n), bc='WWWW')]
        temp = cfg.tp.T0 + 5 * np.exp(-((x - 12) ** 2 + (y - 30) ** 2) / 40)
        z = np.zeros((n, n))
        solver = cFdtd(cfg, CartesianGrid((n, n), steps=(h, h), bc='WWWW', obstacles=obs),
                       OldFields(r=cfg.tp.p0 / cfg.tp.R / temp, ru=z, rv=z, re=np.full((n, n), cfg.tp.p0 / (cfg.tp.gamma - 1))))

        def heat():
            return (weights * (np.array(solver.p) / cfg.tp.R - np.array(solver.r) * cfg.tp.T0)).sum()

        initial = heat()
        advance(solver, cfg, 3000)
        self.assertAlmostEqual(heat() / initial, 1, delta=0.007)

    def test_configuration(self):
        for option, expected in (('', False), ('selective filter low-dissipation=True\n', True)):
            cfg = simple_cfg((64, 64), 'WWWW', solver=option)
            cfg.write(cfg.path / 'copy.conf')
            for c in (cfg, CfgSetup(cfg.path / 'copy.conf')):
                self.assertIs(c.sol.flt_ld, expected)


class NarrowGaps(unittest.TestCase):
    """Uncentered schemes need 11 points between two walls."""

    def grid(self, *obstacles, bc='WWWW', shape=(80, 70)):
        return CartesianGrid(shape, steps=(1., ) * len(shape), bc=bc,
                             obstacles=[Obstacle(o, s, env=shape, bc='WW' * len(shape)) for o, s in obstacles])

    def test_bounds(self):
        self.grid(((10, 10), (60, 50)))         # 11 points on each side
        for origin, size in (((9, 20), (20, 20)), ((20, 9), (20, 20)), ((30, 20), (41, 20)), ((20, 30), (20, 31))):
            with self.subTest(origin=origin, size=size), self.assertRaises(GridError), warnings.catch_warnings():
                warnings.simplefilter('ignore')
                self.grid((origin, size))

    def test_between_obstacles(self):
        self.grid(((12, 20), (20, 20)), ((41, 20), (20, 20)))
        self.grid(((12, 20), (20, 20)), ((31, 20), (20, 20)))   # Side by side
        with self.assertRaises(GridError), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            self.grid(((12, 20), (20, 20)), ((40, 20), (20, 20)))

    def test_3d(self):
        self.grid(((12, 12, 10), (12, 12, 12)), bc='WWWWWW', shape=(36, 36, 32))
        with self.assertRaises(GridError), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            self.grid(((12, 12, 9), (12, 12, 12)), bc='WWWWWW', shape=(36, 36, 32))

    def test_templates(self):
        for func in TestCases.all:
            if func.__name__ not in ('cells2d', 'circle', 'edges'):
                with self.subTest(name=func.__name__):
                    self.assertGreaterEqual(len(CartesianGrid((256, 256), bc='WWWW', obstacles=func((256, 256))).obstacles), 0)


class ObstaclesInConfiguration(unittest.TestCase):
    """Option `obstacles` of the section [geometry]."""

    def cfg(self, obstacles, shape=(80, 70), extra=''):
        return make_cfg(f'[geometry]\nshape={shape}\nsteps={(1., ) * len(shape)}\nbc={"WW" * len(shape)}\nobstacles = {obstacles}\n{extra}')

    def test_read_write(self):
        for shape, boxes in (((80, 70), [((20, 20), (12, 10)), ((50, 0), (10, 30), 'wwww')]),
                             ((60, 50, 40), [((20, 20, 0), (12, 10, 15))])):
            text = '[\n' + ''.join(f'    {box},\n' for box in boxes) + '    ]'
            cfg = self.cfg(text, shape)
            cfg.write(cfg.path / 'copy.conf')
            copy = CfgSetup(cfg.path / 'copy.conf')
            for c in (cfg, copy):
                self.assertEqual([(o.origin, o.size) for o in c.geo.obstacles], [box[:2] for box in boxes])
                self.assertEqual({o.bc for o in c.geo.obstacles}, {'WW' * len(shape)})
            self.assertEqual(cfg.geo.boxes, copy.geo.boxes)
            self.assertEqual(len(build_mesh(copy).obstacles), len(boxes))

    def test_single_none_and_flat(self):
        self.assertEqual(len(self.cfg('((20, 20), (12, 10))').geo.obstacles), 1)
        self.assertEqual(self.cfg('None').geo.obstacles, [])
        self.assertEqual(self.cfg('((20, 20, 5), (12, 10, 8))', (60, 50, 40), 'flat=(2, 10)\n').geo.obstacles[0].size, (12, 10))

    def test_added_to_function(self):
        directory = pathlib.Path(tempfile.mkdtemp(dir=_HOME.name))
        (directory / 'nsfds3_test_added.py').write_text(
            'from nsfds3.cpgrid import Obstacle\n'
            'def square(shape):\n    return [Obstacle((20, 20), (12, 12), env=shape, bc="WWWW")]\n')
        cfg = make_cfg('[geometry]\nshape=(90, 70)\nsteps=(1., 1.)\nbc=WWWW\nfile=nsfds3_test_added.py\nname=square\n'
                       'obstacles=((50, 20), (12, 12))\n', directory)
        self.assertEqual([o.origin for o in cfg.geo.obstacles], [(20, 20), (50, 20)])
        cfg.geo.boxes = [((55, 20), (12, 12))]
        self.assertEqual([o.origin for o in cfg.geo.obstacles], [(20, 20), (55, 20)])

    def test_errors(self):
        for boxes in ('12', '[((20, 20), )]', '[((20, 20), (12, 12, 12))]', '[((20., 20), (12, 12))]', '[((75, 20), (12, 12))]',
                      '[((-1, 20), (12, 12))]', '[((20, 20), (0, 12))]', "[((20, 20), (12, 12), 'WWWV')]"):
            with self.subTest(boxes=boxes), self.assertRaisesRegex(ValueError, 'obstacles: '):
                self.cfg(boxes)

    def test_error_location(self):
        for boxes, kind, axis, location in (('[((20, 20), (12, 12)), ((40, 20), (12, 12))]', 'gap', 0, ((31, 40), (20, 20))),
                                            ('[((20, 5), (12, 12))]', 'gap', 1, ((20, 20), (0, 5)))):
            with self.assertRaises(GridError) as error:
                build_mesh(self.cfg(boxes))
            self.assertEqual((error.exception.kind, error.exception.axis, error.exception.location), (kind, axis, location))


class InvalidGeometries(unittest.TestCase):
    """Domains that can't be computed properly must be refused, the others must be right."""

    def grid(self, *obstacles, bc='WWWW', shape=(60, 58)):
        return CartesianGrid(shape, steps=(1., ) * len(shape), bc=bc,
                             obstacles=[Obstacle(*obs, env=shape, bc='WW' * len(shape)) for obs in obstacles])

    def test_thin_obstacle_against_a_boundary(self):
        """All the points of the fluid must be computed along each axis."""
        for size in range(2, 8):
            for origin in ((20, 0), (20, 58 - size)):
                msh = self.grid((origin, (15, size)))
                count = np.zeros((2, *msh.shape), dtype=int)
                for i, domains in enumerate((msh.xdomains, msh.ydomains)):
                    for d in domains:
                        count[(i, *d.sn)] += 1
                np.testing.assert_array_equal(count[0], count[1])
                self.assertEqual(count.max(), 1)
                self.assertEqual((count[0] == 0).sum(), 13 * (size - 1))

    def test_periodic_boundary(self):
        for obs in (((0, 20), (12, 10)), ((48, 20), (12, 10)), ((20, 0), (12, 10))):
            with self.assertRaises(GridError):
                self.grid(obs, bc='PPPP')
        self.grid(((54, 20), (6, 10)), ((0, 20), (6, 10)), bc='PPPP')

    def test_overlapping_obstacles(self):
        for obs in ((((13, 13), (17, 10)), ((13, 13), (9, 24))),        # one contains a part of the faces of the other
                    (((13, 13), (17, 10)), ((13, 23), (9, 14)))):       # no common point
            with self.assertRaises(GridError):
                self.grid(*obs)

    def test_flush_obstacles(self):
        """Results must not depend on the way a shape is divided into obstacles."""
        p = np.meshgrid(np.arange(60) - 36, np.arange(58) - 38, indexing='ij')
        p = 100 * np.exp(-(p[0] ** 2 + p[1] ** 2) / 18)
        for viscous in (False, True):
            out = []
            for obs in ((((13, 13), (17, 10)), ((13, 22), (9, 15))), (((13, 13), (9, 24)), ((21, 13), (9, 10)))):
                cfg = simple_cfg((60, 58), 'WWWW', solver=f'viscous fluxes={viscous}\ncfl=0.4\n')
                solver = cFdtd(cfg, self.grid(*obs), Fields(p=p.copy()))
                advance(solver, cfg, 100)
                out.append(acoustic_pressure(solver))
            fluid = np.ones((60, 58), dtype=bool)
            fluid[14:29, 14:22] = fluid[14:21, 14:36] = False
            self.assertGreater(abs(out[0]).max(), 1)
            self.assertLess(abs(out[0] - out[1])[fluid].max(), 1e-8)

    def test_curvilinear_transformation(self):
        for bc, func in (('PPWW', lambda x, y: (0.9 * x, y.copy())),        # not periodic
                         ('WWPP', lambda x, y: (x + 0.1 * y, y.copy())),
                         ('WWWW', lambda x, y: (np.sin(x / 5), y.copy()))):   # folded
            with self.assertRaises(GridError):
                CurvilinearGrid((60, 58), steps=(1., 1.), bc=bc, curvfunc=func)


class CurvilinearObstacles(unittest.TestCase):

    @staticmethod
    def distorted(x, y):
        return x + 4 * np.sin(y / 9), y + 4 * np.sin(x / 9)

    def test_rest_2d(self):
        """Uncentered schemes are not those of the metrics: nothing must move at rest anyway."""
        shape = (80, 70)
        cfg = simple_cfg(shape, 'WWWW')
        msh = CurvilinearGrid(shape, steps=(1., 1.), bc='WWWW', curvfunc=self.distorted,
                              obstacles=[Obstacle((25, 25), (20, 20), env=shape, bc='WWWW')])
        solver = cFdtd(cfg, msh, Fields(p=None))
        advance(solver, cfg, 50)
        self.assertLess(abs(acoustic_pressure(solver)).max(), 1e-6)

    def test_rest_3d(self):
        shape = (36, 36, 34)
        cfg = simple_cfg(shape, 'WWWWWW')
        msh = CurvilinearGrid(shape, steps=(1., ) * 3, bc='WWWWWW',
                              curvfunc=lambda x, y, z: (x + 2 * np.sin(y / 9), y + 2 * np.sin(z / 9), z + 2 * np.sin(x / 9)),
                              obstacles=[Obstacle((12, 12, 11), (12, 12, 12), env=shape, bc='WWWWWW')])
        solver = cFdtd(cfg, msh, Fields(p=None))
        advance(solver, cfg, 20)
        self.assertLess(abs(acoustic_pressure(solver)).max(), 1e-6)

    def test_cfl_warning(self):
        for factor, cfl, expected in ((1, 0.5, False), (0.3, 0.5, True), (0.3, 0.3, False)):
            cfg = simple_cfg((40, 40), 'WWWW', solver=f'cfl={cfl}\n')
            msh = CurvilinearGrid((40, 40), steps=(1., 1.), bc='WWWW', curvfunc=lambda x, y: (x.copy(), factor * y))
            self.assertAlmostEqual(msh.distortion, np.sqrt((1 + factor ** -2) / 2))
            for quiet in (False, True):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    FDTD(cfg, msh, ics=Fields(), quiet=quiet, overwrite=True)
                with self.subTest(factor=factor, cfl=cfl, quiet=quiet):
                    self.assertEqual('time step may be too large' in out.getvalue(), expected)


class Configurations(unittest.TestCase):
    """Configuration files provided in the repository."""

    root = pathlib.Path(__file__).parent.parent

    def test_no_source(self):
        """An empty origin stands for no source, and can be written and read again."""
        for sources in ('on=()\norigin=((),)\n', 'on=False\norigin=()\nS0=()\n', 'on=True\norigin=()\n'):
            with self.subTest(sources=sources):
                cfg = make_cfg(f'[geometry]\nshape=(40, 40)\nsteps=(1., 1.)\nbc=WWWW\n[sources]\n{sources}')
                self.assertEqual(len(cfg.src), 0)
                cfg.write(cfg.path / 'again.conf')
                self.assertEqual(len(CfgSetup(cfg.path / 'again.conf').src), 0)

    def test_files(self):
        """Files must be loaded, and must not contain any option that would be silently ignored."""
        confs = [*self.root.glob('tests/configurations/*.conf'), *self.root.glob('docs/source/examples/*.conf')]
        if not confs:
            self.skipTest('configuration files are not distributed')
        reference = ConfigParser(allow_no_value=True)
        make_cfg('').write(pathlib.Path(_HOME.name) / 'reference.conf')
        reference.read(pathlib.Path(_HOME.name) / 'reference.conf')
        for conf in confs:
            with self.subTest(conf=conf.name):
                directory = pathlib.Path(tempfile.mkdtemp(dir=_HOME.name)) / 'conf'    # Data are created there
                directory.mkdir()
                shutil.copy(conf, directory)
                cfg = CfgSetup(directory / conf.name)
                args, kwargs = cfg.geo.args
                CartesianGrid(*args, **{k: v for k, v in kwargs.items() if k != 'curvfunc'})
                parser = ConfigParser(allow_no_value=True)
                parser.read(conf)
                unknown = [(s, k) for s in parser.sections() for k in parser[s]
                           if not reference.has_option(s, k)]
                self.assertEqual(unknown, [])


class SmallFixes(unittest.TestCase):

    def test_mp(self):
        """Only one thread must be used if mp is False, and results must be the same."""
        p = []
        for mp in (True, False):
            cfg = make_cfg('[geometry]\nshape=(400, 400)\nsteps=(1., 1.)\nbc=WWWW\n[solver]\nnt=1000\n[sources]\non=False\n')
            cfg.mp = mp
            x, y = np.meshgrid(np.arange(400) - 200, np.arange(400) - 200, indexing='ij')
            msh = CartesianGrid((400, 400), steps=(1., 1.), bc='WWWW',
                                obstacles=[Obstacle((100, 100), (50, 50), env=(400, 400), bc='WWWW')])
            solver = cFdtd(cfg, msh, Fields(p=np.ascontiguousarray(100 * np.exp(-(x ** 2 + y ** 2) / 20))))
            wall, cpu = time.perf_counter(), time.process_time()
            advance(solver, cfg, 60)
            wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
            p.append(np.array(solver.p))
        self.assertLess(cpu, 1.2 * wall)
        np.testing.assert_array_equal(*p)

    def test_secs_to_dhms(self):
        for secs, expected in ((1.005, '00:01:00'), (1.05, '00:01:05'), (61.5, '01:01:50')):
            self.assertEqual(misc.secs_to_dhms(secs), expected)

    def test_missing_configuration(self):
        with self.assertRaisesRegex(FileNotFoundError, 'nowhere.conf'):
            CfgSetup('nowhere.conf')

    def test_wrapper_accepts_str(self):
        cfg = simple_cfg((40, 40), 'WWWW')
        FDTD(cfg, CartesianGrid((40, 40), steps=(1., 1.), bc='WWWW'), ics=Fields(), quiet=True, overwrite=True)
        with Hdf5Wrapper(str(cfg.files.data_path)) as data:
            self.assertEqual(data.ns, cfg.sol.ns)


class Absorbing(unittest.TestCase):
    """Absorbing zones must be the same on both sides, and must absorb."""

    def check(self, shape, bz_n, stretch, n, limit):
        bc = 'AA' * len(shape)
        cfg = simple_cfg(shape, bc, solver='viscous fluxes=False\nshock capture=False\n',
                         geometry=f'bz grid points={bz_n}\nbz stretch factor={stretch}\n')
        msh = build_mesh(cfg)
        r2 = sum((x - x[tuple(s // 2 for s in shape)]) ** 2 for x in msh.paxis)
        solver = cFdtd(cfg, msh, Fields(p=100 * np.exp(-r2 / 20)))
        advance(solver, cfg, n)
        p = acoustic_pressure(solver)
        for axis in range(len(shape)):
            self.assertLess(abs(p - np.flip(p, axis)).max(), 1e-6)
        self.assertLess(abs(p).max(), limit)

    def test_2d(self):
        self.check((121, 101), 20, 2., 400, 0.1)

    def test_2d_without_stretching(self):
        self.check((121, 101), 20, 1., 400, 0.1)

    def test_3d(self):
        self.check((51, 61, 45), 12, 2., 120, 1.)

    def test_only_absorbing_directions_need_room(self):
        cfg = simple_cfg((61, 16), 'AAPP')
        cFdtd(cfg, build_mesh(cfg), Fields())

    def test_errors_are_raised(self):
        for shape in ((61, 16), (61, 61, 16)):
            bc = 'WW' * len(shape)
            cfg = simple_cfg(shape, bc)
            msh = CartesianGrid(shape, steps=(1., ) * len(shape), bc=bc)
            for face in msh.bounds.faces[-2:]:
                face.bc = 'A'
            with self.assertRaises(ValueError):
                cFdtd(cfg, msh, Fields())


class ObstaclesOnAbsorbingSides(unittest.TestCase):
    """Obstacles against an absorbing side: the zone also acts on their walls. The pressure grew without limit without it."""

    CASES = (((120, 90), 'AAAA', '((0, 0), (50, 35)), '), ((120, 90), 'AAWA', '((70, 0), (50, 35)), '),
             ((120, 90), 'AAAA', '((50, 0), (20, 35)), ((50, 55), (20, 35)), '), ((56, 50, 44), 'AAAAAA', '((0, 0, 0), (24, 22, 44)), '))

    def solver(self, shape, bc, obstacles, solver='', flow=''):
        n = len(shape)
        cfg = make_cfg(f'[geometry]\nshape={shape}\nsteps={(0.002, ) * n}\nbc={bc}\nbz grid points=12\nobstacles=[{obstacles}]\n{flow}'
                       f'[solver]\nnt=2000\nvorticity=False\nshock capture=False\n{solver}[sources]\non=False\n')
        return cfg, FDTD(cfg, build_mesh(cfg), quiet=True).csolver

    def test_stable(self):
        for shape, bc, obstacles in self.CASES:
            with self.subTest(shape=shape, bc=bc, obstacles=obstacles):
                cfg, csolver = self.solver(shape, bc, obstacles, 'viscous fluxes=False\n')
                fluid = np.zeros(shape, dtype=bool)
                for sub in build_mesh(cfg).cdomains:
                    fluid[sub.sn] = True
                noise = 10 * np.random.default_rng(1).standard_normal(shape) * fluid
                np.asarray(csolver.re)[...] += noise / (cfg.tp.gamma - 1)
                np.asarray(csolver.p)[...] += noise
                advance(csolver, cfg, 1200 if len(shape) == 2 else 500)
                self.assertLess(np.abs(np.asarray(csolver.p) - cfg.tp.p0)[fluid].max(), 1)

    def test_uniform_flow(self):
        """The fluid of the absorbing zone moves along the walls that it contains, but does not go through them."""
        for shape, obstacles, low, high, n in (((120, 90), '((0, 30), (50, 30)), ', 30, 59, 1000), ((56, 50, 44), '((0, 14, 0), (26, 20, 44)), ', 14, 33, 500)):
            with self.subTest(shape=shape):
                bc, velocity = 'AA' + 'WW' * (len(shape) - 1), (10, ) + (0, ) * (len(shape) - 1)
                cfg, csolver = self.solver(shape, bc, obstacles, 'viscous fluxes=False\n', f'[flow]\nvelocity={velocity}\n')
                advance(csolver, cfg, n)
                csolver.efluxes_integrate()
                self.assertEqual(np.abs(np.asarray(csolver.rv)[:20, [low, high]]).max(), 0)
                self.assertAlmostEqual(np.asarray(csolver.ru)[0, low].flat[0] / cfg.tp.rho0, 10, 1)
                self.assertLess(np.abs(acoustic_pressure(csolver)).max(), 3000)     # 4456 at the start

    def test_viscous_walls(self):
        """With viscosity, the fluid does not move on the walls, and its energy must not be that of the flow."""
        cfg, csolver = self.solver((120, 90), 'AAWW', '((0, 30), (50, 30)), ', 'viscous fluxes=True\n', '[flow]\nvelocity=(100, 0)\n')
        strength = csolver.absorb_to(np.zeros((4, 120, 90)))
        self.assertEqual(strength[:49, 30:60].max(), 0)
        self.assertGreater(strength[0, 29], 0.5)


class WallSource(unittest.TestCase):

    sides = ('left', 'right', 'front', 'back', 'bottom', 'top')

    def radiate(self, ndim, side, n, distance, amplitude, profile='sine'):
        margin = 25 if ndim == 2 else 14
        i = self.sides.index(side)
        size = [21, ] * ndim
        size[i // 2] = 11
        shape = tuple(s + 2 * margin for s in size)
        bc = ['W'] * (2 * ndim)
        bc[i] = 'V'
        obs = Obstacle((margin, ) * ndim, tuple(size), env=shape, bc=''.join(bc))
        getattr(obs, f'face_{side}').set_source(lambda t: amplitude * np.sin(2 * np.pi * 12 * t), profile=profile)
        cfg = simple_cfg(shape, 'WW' * ndim)
        msh = CartesianGrid(shape, steps=(1., ) * ndim, bc='WW' * ndim, obstacles=[obs])
        for face in msh.obstacles.faces:
            if face.bc == 'V':
                face.source_evolution = face.source_function(np.arange(200) * cfg.dt)
        solver = cFdtd(cfg, msh, Fields())
        probe = [s // 2 for s in shape]
        probe[i // 2] = margin - distance if i % 2 == 0 else shape[i // 2] - margin - 1 + distance
        level = 0
        for _ in range(n):
            advance(solver, cfg, 1)
            level = max(level, abs(solver.p[tuple(probe)] - solver.p0))
        return level, solver

    def test_2d(self):
        levels = [self.radiate(2, side, 40, 10, 100)[0] for side in self.sides[:4]]
        self.assertGreater(min(levels), 10)
        self.assertLess(max(levels) / min(levels) - 1, 1e-3)

    def test_3d(self):
        levels = []
        for side in self.sides:
            level, solver = self.radiate(3, side, 16, 5, 100)
            levels.append(level)
            # Other boundary conditions must still be applied (before filtering)
            solver.efluxes_integrate()
            ru = np.array(solver.ru)
            self.assertEqual(abs(ru[0]).max() + abs(ru[-1]).max(), 0)
        self.assertGreater(min(levels), 1)
        self.assertLess(max(levels) / min(levels) - 1, 0.05)

    def test_pressure(self):
        """Evolution is an acoustic pressure, positive for each face, in 2d and 3d."""
        for ndim in (2, 3):
            for side in self.sides[:2 * ndim]:
                solver = self.radiate(ndim, side, 1, 5, 0)[1]
                i, shape = self.sides.index(side), solver.p.shape
                margin = 25 if ndim == 2 else 14
                obs = Obstacle((margin, ) * ndim, tuple(s - 2 * margin for s in shape), env=shape,
                               bc=''.join('V' if n == i else 'W' for n in range(2 * ndim)))
                getattr(obs, f'face_{side}').set_source(lambda t: np.full_like(t, 100.))
                cfg = simple_cfg(shape, 'WW' * ndim)
                msh = CartesianGrid(shape, steps=(1., ) * ndim, bc='WW' * ndim, obstacles=[obs])
                for face in msh.obstacles.faces:
                    if face.bc == 'V':
                        face.source_evolution = face.source_function(np.arange(200) * cfg.dt)
                solver = cFdtd(cfg, msh, Fields())
                cfg.sol.it = 1
                solver.efluxes_integrate()
                center = [s // 2 for s in shape]
                center[i // 2] = margin if i % 2 == 0 else shape[i // 2] - margin - 1
                center = tuple(center)
                momentum = [solver.ru, solver.rv, getattr(solver, 'rw', None)][i // 2][center]
                p = (solver.re[center] - momentum ** 2 / solver.r[center] / 2) * (cfg.tp.gamma - 1) - cfg.tp.p0
                self.assertAlmostEqual(p, 100, 6)
                self.assertAlmostEqual(momentum * cfg.tp.c0 * (1 if i % 2 else -1), 100, delta=0.2)

    def test_3d_profile(self):
        """Tukey window is wider than the sine one."""
        sine, tukey = [self.radiate(3, 'right', 16, 5, 100, p)[0] for p in ('sine', 'tukey')]
        self.assertGreater(tukey, 1.05 * sine)


    def test_curvilinear_direction(self):
        """Velocity follows the normal of the face, not the axis of the grid."""
        c, s = np.cos(0.6), np.sin(0.6)
        cases = (((41, 41), lambda x, y: (x + 0.8 * y, y.copy()), (1, -0.8)),
                 # This face is along the physical x-axis
                 ((41, 41), lambda x, y: (-y, x.copy()), (0, 1)),
                 ((35, 35, 35), lambda x, y, z: (c * x - s * y, s * x + c * y, z + 0.5 * x), (c, s, 0)))
        for shape, func, normal in cases:
            ndim = len(shape)
            obs = Obstacle((12, ) * ndim, (11, ) * ndim, env=shape, bc='WV' + 'WW' * (ndim - 1))
            obs.face_right.set_source(lambda t: np.full_like(t, 100.), profile='tukey')
            cfg = simple_cfg(shape, 'WW' * ndim)
            msh = CurvilinearGrid(shape, steps=(1., ) * ndim, bc='WW' * ndim, obstacles=[obs], curvfunc=func)
            for face in msh.obstacles.faces:
                if face.bc == 'V':
                    face.source_evolution = face.source_function(np.arange(200) * cfg.dt)
            solver = cFdtd(cfg, msh, Fields())
            cfg.sol.it = 1
            solver.efluxes_integrate()
            i = (22, ) + (17, ) * (ndim - 1)
            momentum = np.array([getattr(solver, name)[i] for name in ('ru', 'rv', 'rw')[:ndim]])
            expected = np.array(normal) / np.linalg.norm(normal)
            with self.subTest(normal=normal):
                np.testing.assert_allclose(momentum * cfg.tp.c0 / 100, expected, atol=2e-3)


class HeatFlux(unittest.TestCase):
    """Heat fluxes on sheared grids."""

    n, h = 80, 1e-6

    def variation(self, func, axis=None):
        """Variation of energy after 1 step of viscous fluxes.
        If axis is given, use a 3d grid, invariant along axis."""
        n, h = self.n, self.h
        shape, bc = [n, n], ['WW', 'WW']
        if axis is not None:
            shape.insert(axis, 12)
            bc.insert(axis, 'PP')
        shape, bc = tuple(shape), ''.join(bc)
        kwargs = dict(shape=shape, steps=(h, ) * len(shape), bc=bc, origin=(0, ) * len(shape))
        cfg = simple_cfg(shape, bc, steps=kwargs['steps'])
        if func is None:
            msh = CartesianGrid(**kwargs)
        elif axis is None:
            msh = CurvilinearGrid(curvfunc=func, **kwargs)
        else:
            def func3d(*x):
                x = list(x)
                extra = x.pop(axis)
                x = list(func(*x))
                x.insert(axis, extra.copy())
                return tuple(x)
            msh = CurvilinearGrid(curvfunc=func3d, **kwargs)

        x, y = [ax for i, ax in enumerate(msh.paxis) if i != axis]
        c = n / 2 * h
        temp = 293.15 + 5 * np.exp(-((x - c) ** 2 + (y - c) ** 2) / (8 * h) ** 2)
        r = cfg.tp.p0 / (cfg.tp.R * temp)
        z = np.zeros_like(r)
        fields = dict(r=r, ru=z, rv=z, re=np.full_like(r, cfg.tp.p0 / (cfg.tp.gamma - 1)))
        if axis is not None:
            fields['rw'] = z
        solver = cFdtd(cfg, msh, OldFields(**fields))
        cfg.sol.it = 1
        solver.efluxes_integrate()
        ref = np.array(solver.re)
        solver.vfluxes_integrate()
        out = np.array(solver.re) - ref
        if axis is not None:
            x, y, out = [np.take(v, 6, axis) for v in (x, y, out)]
        return x, y, out

    def test_shear(self):
        from scipy.interpolate import RectBivariateSpline
        n, h = self.n, self.h
        k = 2 * np.pi / (n * h)
        x, y, ref = self.variation(None)
        ref = RectBivariateSpline(x[:, 0], y[0], ref)
        s = (slice(18, -18), ) * 2
        for func in (lambda x, y: (x + 6 * h * np.sin(k * y), y.copy()),
                     lambda x, y: (x.copy(), y + 6 * h * np.sin(k * x))):
            x, y, out2d = self.variation(func)
            expected = ref.ev(x, y)
            self.assertLess(abs(out2d - expected)[s].max(), 5e-3 * abs(expected[s]).max())
            for axis in range(3):
                *_, out = self.variation(func, axis)
                self.assertLess(abs(out - out2d)[s].max(), 1e-5 * abs(out2d[s]).max())


class AdiabaticWalls(unittest.TestCase):
    """With viscous fluxes, no heat flows through the walls."""

    def decay(self, axis, ndim=2, curvilinear=False, options='selective filter=False\n'):
        """Return the measured and expected amplitudes of a temperature mode between 2 walls."""
        n, h, nt = 41, 1e-6, 1000
        shape = tuple(n if i == axis else 13 for i in range(ndim))
        bc = ''.join('WW' if i == axis else 'PP' for i in range(ndim))
        cfg = simple_cfg(shape, bc, steps=(h, ) * ndim, solver='shock capture=False\n' + options)
        args = dict(steps=(h, ) * ndim, bc=bc)
        if curvilinear:         # Irregular grid
            msh = CurvilinearGrid(shape, origin=(0, 0), curvfunc=lambda x, y: (x + 2 * h * np.sin(np.pi * x / (n - 1) / h) ** 2, y.copy()), **args)
            pos = msh.xp / h
        else:
            msh = CartesianGrid(shape, **args)
            pos = np.meshgrid(*[np.arange(i) for i in shape], indexing='ij')[axis]
        k = np.pi / (n - 1)
        r = cfg.tp.p0 / cfg.tp.R / (cfg.tp.T0 + np.cos(k * pos))
        fields = {name: np.zeros(shape) for name in ('ru', 'rv', 'rw')[:ndim]}
        solver = cFdtd(cfg, msh, OldFields(r=r, re=np.full(shape, cfg.tp.p0 / (cfg.tp.gamma - 1)), **fields))
        advance(solver, cfg, nt)
        temp = np.array(solver.p) / np.array(solver.r) / cfg.tp.R - cfg.tp.T0
        line = tuple(slice(None) if i == axis else 6 for i in range(ndim))
        temp, pos = temp[line], pos[line]
        alpha = cfg.tp.k / cfg.tp.rho0 / cfg.tp.Cp
        amplitude = np.linalg.lstsq(np.vstack([np.cos(k * pos), np.ones(n)]).T, temp, rcond=None)[0][0]
        return amplitude, np.exp(-alpha * (k / h) ** 2 * nt * cfg.dt)

    def test_decay(self):
        for kwargs in (dict(axis=0), dict(axis=1), dict(axis=2, ndim=3)):
            with self.subTest(**kwargs):
                measured, expected = self.decay(**kwargs)
                self.assertAlmostEqual(measured, expected, delta=0.01)

    def test_decay_with_filter(self):
        for curvilinear in (False, True):
            measured, expected = self.decay(0, curvilinear=curvilinear, options='')
            self.assertAlmostEqual(measured, expected, delta=0.02)


class IsothermalWalls(unittest.TestCase):
    """With `isothermal walls = True`, the temperature of the walls is T0."""

    options = 'isothermal walls=True\nshock capture=False\n'

    def test_decay(self):
        """Temperature mode that is null on 2 walls. Its mean is also null: pressure does not change."""
        n, h, nt = 41, 1e-6, 1000
        for axis, ndim in ((0, 2), (1, 2), (2, 3)):
            shape = tuple(n if i == axis else 13 for i in range(ndim))
            bc = ''.join('WW' if i == axis else 'PP' for i in range(ndim))
            cfg = simple_cfg(shape, bc, steps=(h, ) * ndim, solver=self.options)
            mode = np.sin(2 * np.pi * np.meshgrid(*[np.arange(i) for i in shape], indexing='ij')[axis] / (n - 1))
            fields = {name: np.zeros(shape) for name in ('ru', 'rv', 'rw')[:ndim]}
            solver = cFdtd(cfg, CartesianGrid(shape, steps=(h, ) * ndim, bc=bc),
                           OldFields(r=cfg.tp.p0 / cfg.tp.R / (cfg.tp.T0 + mode), re=np.full(shape, cfg.tp.p0 / (cfg.tp.gamma - 1)), **fields))
            advance(solver, cfg, nt)
            temp = np.array(solver.p) / np.array(solver.r) / cfg.tp.R - cfg.tp.T0
            alpha = cfg.tp.k / cfg.tp.rho0 / cfg.tp.Cp
            with self.subTest(axis=axis, ndim=ndim):
                walls = np.moveaxis(temp, axis, 0)[[0, -1]]
                self.assertLess(abs(walls).max(), 1e-3)
                self.assertAlmostEqual((temp * mode).sum() / (mode**2).sum(), np.exp(-alpha * (2 * np.pi / (n - 1) / h)**2 * nt * cfg.dt), delta=0.02)

    def attenuation(self, isothermal):
        """Return the measured and theoretical (Kirchhoff) attenuations of a plane wave in a duct."""
        nx, ny, delta, dy = 40, 41, 2e-6, 1e-6
        nu = 1.5e-5
        wavelength = 2 * np.pi * 343 * delta**2 / 2 / nu
        steps = (wavelength / nx, dy)
        cfg = simple_cfg((nx, ny), 'PPWW', steps=steps, solver=f'isothermal walls={isothermal}\nshock capture=False\n')
        tp = cfg.tp
        wave = np.cos(2 * np.pi * np.arange(nx) / nx)[:, None] * np.ones((nx, ny))
        solver = cFdtd(cfg, CartesianGrid((nx, ny), steps=steps, bc='PPWW'), Fields(p=10 * wave, vx=10 * wave / tp.rho0 / tp.c0))
        period = int(wavelength / tp.c0 / cfg.dt)
        amplitudes = []
        for _ in range(2):
            advance(solver, cfg, period)
            amplitudes.append(abs(np.fft.fft(np.array(solver.p).mean(axis=1))[1]))
        measured = np.log(amplitudes[0] / amplitudes[1]) / (period * cfg.dt)

        k, nu, alpha = 2 * np.pi / wavelength, tp.mu / tp.rho0, tp.k / tp.rho0 / tp.Cp
        omega = k * tp.c0
        for _ in range(50):
            fv, ft = [np.tanh(q) / q for q in (np.sqrt(1j * omega / d) * (ny - 1) * dy / 2 for d in (nu, alpha))]
            omega = k * tp.c0 * np.sqrt((1 - fv) / (1 + (tp.gamma - 1) * ft * isothermal))
        return measured, omega.imag + k**2 / 2 * (4 / 3 * nu + (tp.gamma - 1) * alpha)

    def test_attenuation(self):
        for isothermal in (True, False):
            measured, expected = self.attenuation(isothermal)
            with self.subTest(isothermal=isothermal):
                self.assertAlmostEqual(measured / expected, 1, delta=0.05)

    def test_without_viscosity(self):
        """The option has no effect if fluid slips along the walls."""
        out = []
        for isothermal in (True, False):
            cfg = simple_cfg((40, 40), 'WWWW', solver=f'viscous fluxes=False\nisothermal walls={isothermal}\n')
            p = np.zeros((40, 40))
            p[5:9, 5:9] = 100
            solver = cFdtd(cfg, CartesianGrid((40, 40), steps=(1., 1.), bc='WWWW'), Fields(p=p))
            advance(solver, cfg, 20)
            out.append(np.array(solver.p))
        np.testing.assert_array_equal(*out)

    def test_configuration(self):
        for value in (True, False):
            cfg = simple_cfg((40, 40), 'WWWW', solver=f'isothermal walls={value}\n')
            path = pathlib.Path(tempfile.mkdtemp(dir=_HOME.name)) / 'copy.conf'
            cfg.write(path)
            self.assertIs(CfgSetup(path).sol.iso, value)


class ModelledWallLosses(unittest.TestCase):
    """With `wall losses = True`, boundary layers are modelled: the grid does not describe them."""

    options = 'viscous fluxes=False\nshock capture=False\nvorticity=False\n'

    def duct(self, ndim=2, axis=1, losses=True, fluid='', frequency=1000., height=0.02, points=40):
        """Return the measured complex angular frequency of a plane wave, without losses, and that of Kirchhoff."""
        height, amplitude = (height, 10.) if not fluid else (height / 5, 1e3)
        speed = simple_cfg((40, 40), 'PPPP', solver=self.options, geometry='').tp.c0 if not fluid else 1482.
        wavelength = speed / frequency
        shape = [points if i == 0 else 21 if i == 1 else 13 for i in range(ndim)]
        steps = [float(wavelength / points if i == 0 else height / 20) for i in range(ndim)]
        bc = ['PP', 'WW', 'PP'][:ndim]
        shape, steps, bc = ([v[(i - axis + 1) % ndim] for i in range(ndim)] for v in (shape, steps, bc))
        shape, steps, along = tuple(shape), tuple(steps), (axis - 1) % ndim
        cfg = simple_cfg(shape, ''.join(bc), steps=steps, solver=f'{self.options}wall losses={losses}\n{fluid}')
        tp = cfg.tp
        wave = amplitude * np.cos(2 * np.pi * np.indices(shape)[along] / points)
        velocity = {f'v{"xyz"[along]}': wave / tp.rho0 / tp.c0}
        msh = CartesianGrid(shape, steps=steps, bc=''.join(bc))
        fdtd = FDTD(cfg, msh, Fields(p=wave, **velocity), quiet=True, overwrite=True)
        period, values = int(round(wavelength / tp.c0 / cfg.dt)), []
        for n in (period, 2 * period):
            for cfg.sol.it in range(cfg.sol.it + 1, cfg.sol.it + n + 1):
                fdtd._eulerian_fluxes()
                fdtd._selective_filter()
            values.append(np.fft.fft(acoustic_pressure(fdtd.csolver).mean(axis=tuple(i for i in range(ndim) if i != along)))[1])
        time, k = 2 * period * cfg.dt, 2 * np.pi / wavelength
        measured = 1j * np.log(values[1] / values[0] * np.exp(1j * k * tp.c0 * time)) / time * -1
        nu, alpha, omega = tp.mu / tp.rho0, tp.k / tp.rho0 / tp.Cp, k * tp.c0
        for _ in range(50):
            fv, ft = [np.tanh(q) / q for q in (np.sqrt(1j * omega / d) * height / 2 for d in (nu, alpha))]
            omega = k * tp.c0 * np.sqrt((1 - fv) / (1 + (0 if fluid else tp.gamma - 1) * ft))
        return measured, omega - k * tp.c0

    def test_attenuation(self):
        for options in ({}, {'axis': 0}, {'frequency': 200.}, {'ndim': 3}, {'ndim': 3, 'axis': 2}, {'fluid': '[thermophysic]\nmedium=water\n'}):
            measured, expected = self.duct(**options)
            with self.subTest(**options):
                self.assertAlmostEqual(abs(measured.imag) / expected.imag, 1, delta=0.01)
                self.assertAlmostEqual(abs(measured.real) / abs(expected.real), 1, delta=0.01)
        self.assertLess(abs(self.duct(losses=False)[0]), 0.01 * abs(self.duct()[1]))

    def test_half_order(self):
        """The filters only take energy from the fluid, and are accurate up to 10 points per wavelength."""
        decay, *weights = half_order()
        omega = np.logspace(-7, np.log10(3.1), 2000)
        delay = np.exp(-1j * omega)
        basis = np.column_stack([1 / (1 - decay * delay[:, None]), np.ones(len(omega)), delay])
        for order, values, error in ((-0.5, weights[0], 0.002), (0.5, weights[1], 0.02)):
            response = basis @ values * np.exp(-0.5j * omega)
            self.assertGreater(response.real.min(), 0)
            used = (omega > 1e-5) & (omega < 0.32)
            self.assertLess(abs(response / (1j * omega)**order - 1)[used].max(), error)

    def test_derivative(self):
        """Order 4, and 2 near the ends, between the points of the wall only. It does not create energy at the ends."""
        points = np.ones((80, 2), dtype=bool)
        points[38:40, 0] = False
        error = []
        for step in (1., 0.5):
            x = step * np.cumsum(1 + 0.1 * np.sin(0.1 * step * np.arange(80))) / 10
            slope = (derivative(points, 0, x) @ np.where(points, np.sin(x)[:, None], 1e6).ravel()).reshape(points.shape)
            error.append(abs(slope - np.cos(x)[:, None]))
        self.assertLess(error[0][points].max(), 0.02)
        self.assertLess(error[0][5:-5, 1].max(), 1e-3)
        matrix = derivative(np.ones((30, 1), dtype=bool), 0, np.arange(30.)).toarray()
        weights = np.ones(30)
        weights[:4] = weights[:-5:-1] = 17 / 48, 59 / 48, 43 / 48, 49 / 48
        product = weights[:, None] * matrix
        ends = np.zeros((30, 30))
        ends[0, 0], ends[-1, -1] = -1, 1
        np.testing.assert_allclose(product + product.T, ends, atol=1e-12)
        x = np.arange(20.)
        slope = derivative(np.ones((1, 20), dtype=bool), 1, x, 20.) @ np.sin(2 * np.pi * x / 20)
        np.testing.assert_allclose(slope, 2 * np.pi / 20 * np.cos(2 * np.pi * x / 20), atol=2e-3)
        # Odd values on both sides of a mirror
        mirror = np.zeros((20, 1), dtype=bool)
        mirror[0] = mirror[-1] = True
        slope = derivative(np.ones((20, 1), dtype=bool), 0, x, None, mirror) @ np.sin(np.pi * x / 19)
        np.testing.assert_allclose(slope, np.pi / 19 * np.cos(np.pi * x / 19), atol=2e-3)

    def test_small_grids(self):
        """Stable in the corners, even if the thickness of the boundary layers is close to the step of the grid."""
        script = pathlib.Path(tempfile.mkdtemp(dir=_HOME.name)) / 'curved.py'
        script.write_text('import numpy as np\ndef curved(x, y):\n    r = 2.2 * y.max() - y\n    return r * np.sin(x / 1.7 / y.max()), r * np.cos(x / 1.7 / y.max())\n')
        for shape, curve, step in (((48, 32), '', 5e-6), ((48, 32), f'file={str(script)!r}\ncurvname=curved\n', 5e-5), ((20, 20, 20), '', 2e-5)):
            with self.subTest(shape=shape, curve=bool(curve)):
                cfg = make_cfg(f'[geometry]\n{curve}shape={shape}\nsteps={(step, ) * len(shape)}\nbc={"WW" * len(shape)}\n[solver]\n{self.options}'
                               'wall losses=True\ncfl=0.5\n[sources]\non=False\n')
                p = np.random.default_rng(1).normal(size=shape) * 10
                fdtd = FDTD(cfg, build_mesh(cfg), Fields(p=p), quiet=True, overwrite=True)
                for cfg.sol.it in range(1, 1501):
                    fdtd._eulerian_fluxes()
                    fdtd._selective_filter()
                self.assertLess(acoustic_pressure(fdtd.csolver).std(), 0.2 * p.std())
        # The grid can describe the boundary layers
        with self.assertRaises(ValueError):
            cfg = simple_cfg((40, 40), 'WWWW', steps=(1e-6, 1e-6), solver=f'{self.options}wall losses=True\n')
            FDTD(cfg, build_mesh(cfg), Fields(p=np.zeros((40, 40))), quiet=True, overwrite=True)

    def test_obstacles(self):
        """Stable near the corners, in a closed domain where nothing else takes energy, and without loss of mass."""
        geometry = 'obstacles=[((30, 20), (18, 18)), ((40, 20), (12, 12)), ((0, 50), (20, 14))]\n'
        level = {}
        for losses in (True, False):
            cfg = simple_cfg((64, 64), 'WWWW', steps=(0.002, 0.002), geometry=geometry, solver=f'{self.options}wall losses={losses}\n')
            p = np.zeros((64, 64))
            p[8:14, 8:14] = 100
            fdtd = FDTD(cfg, build_mesh(cfg), Fields(p=p), quiet=True, overwrite=True)
            mass = np.array(fdtd.csolver.r).mean()
            fdtd.run()
            level[losses] = acoustic_pressure(fdtd.csolver).std()
            self.assertAlmostEqual(np.array(fdtd.csolver.r).mean() / mass, 1, delta=1e-5)
        self.assertLess(level[True], 0.95 * level[False])

    def test_refused(self):
        with self.assertRaises(ValueError):
            simple_cfg((40, 40), 'WWWW', solver='viscous fluxes=True\nwall losses=True\n')

    def test_configuration(self):
        cfg = simple_cfg((40, 40), 'WWWW', solver=f'{self.options}wall losses=True\n')
        path = pathlib.Path(tempfile.mkdtemp(dir=_HOME.name)) / 'copy.conf'
        cfg.write(path)
        self.assertIs(CfgSetup(path).sol.losses, True)
        self.assertIs(simple_cfg((40, 40), 'WWWW').sol.losses, False)


class CurvedWalls(unittest.TestCase):
    """Wall losses and impedances on curvilinear grids."""

    options = 'viscous fluxes=False\nshock capture=False\nvorticity=False\ncfl=0.4\n'

    def iterate(self, fdtd, number):
        cfg = fdtd.cfg
        for cfg.sol.it in range(cfg.sol.it + 1, cfg.sol.it + number + 1):
            fdtd._eulerian_fluxes()
            fdtd._selective_filter()

    def duct(self, sign, axis):
        """Straight duct, whose grid is distorted, including along the walls."""
        length, height, shape = 0.3432, 0.02, (40, 21)
        def func(x, y):
            x, y = (x, y) if axis == 1 else (y, x)
            s, t = 2 * np.pi * x / length, np.pi * y / height
            x, y = x + 0.1 * height * np.sin(s) * np.cos(t), sign * (y + 0.05 * height * np.sin(2 * s) * np.sin(t))
            return (x, y) if axis == 1 else (y, x)
        steps, bc = (length / 40, height / 20), 'PPWW'
        if axis == 0:
            shape, steps, bc = shape[::-1], steps[::-1], 'WWPP'
        cfg = simple_cfg(shape, bc, steps=steps, solver=f'{self.options}wall losses=True\n')
        msh, tp, k = CurvilinearGrid(shape, steps=steps, bc=bc, origin=(0, 0), curvfunc=func), cfg.tp, 2 * np.pi / length
        along = msh.paxis[1 - axis]
        wave = 10 * np.cos(k * along)
        fdtd = FDTD(cfg, msh, Fields(p=wave, **{'vx' if axis == 1 else 'vy': wave / tp.rho0 / tp.c0}), quiet=True, overwrite=True)
        period, values = int(round(length / tp.c0 / cfg.dt)), []
        for _ in range(2):
            self.iterate(fdtd, 2 * period)
            values.append((acoustic_pressure(fdtd.csolver) * np.exp(-1j * k * along)).sum())
        omega = k * tp.c0
        for _ in range(50):
            fv, ft = [np.tanh(q) / q for q in (np.sqrt(1j * omega / d) * height / 2 for d in (tp.mu / tp.rho0, tp.k / tp.rho0 / tp.Cp))]
            omega = k * tp.c0 * np.sqrt((1 - fv) / (1 + (tp.gamma - 1) * ft))
        return -np.log(abs(values[1] / values[0])) / (2 * period * cfg.dt) / omega.imag

    def test_distorted_duct(self):
        for sign, axis in ((1, 1), (-1, 1), (1, 0)):
            with self.subTest(sign=sign, axis=axis):
                self.assertAlmostEqual(self.duct(sign, axis), 1, delta=0.01)

    def ring(self, losses=False, resistance=None, inside=True):
        """Wave that turns between two cylinders. Return the measured attenuation, and that of the exact mode."""
        shape, radii, m = (96, 21), (0.03, 0.05), 2
        steps = (2 * np.pi * radii[0] / 96, 0.001)
        def func(x, y):
            r = radii[0] + y if inside else radii[1] - y       # The jacobian changes sign
            return r * np.cos(x / radii[0]), r * np.sin(x / radii[0])
        section = f'[impedance]\n{"back" if inside else "front"}={{"resistance": {resistance}}}\n' if resistance else ''
        cfg = make_cfg(f'[geometry]\nshape={shape}\nsteps={steps}\nbc=PPWW\n[solver]\n{self.options}wall losses={losses}\n{section}[sources]\non=False\n')
        msh, tp = CurvilinearGrid(shape, steps=steps, bc='PPWW', origin=(0, 0), curvfunc=func), cfg.tp
        unit = m * tp.c0 / 0.04

        def velocity(omega, p, r):
            """Velocity that enters the fluid."""
            if resistance and r == radii[1]:
                return -p / resistance
            if not losses:
                return 0
            viscous = np.sqrt(tp.mu / tp.rho0 / (1j * omega)) * -1j * m**2 * p / (r**2 * omega * tp.rho0)
            return viscous - (tp.gamma - 1) / (tp.rho0 * tp.c0**2) * np.sqrt(1j * omega * tp.k / tp.rho0 / tp.Cp) * p

        def error(x):
            omega, ratio, out = unit * (x[0] + 1j * x[1]), x[2] + 1j * x[3], []
            k = omega / tp.c0
            for r, normal in zip(radii, (1, -1)):
                p, slope = jv(m, k * r) + ratio * yv(m, k * r), k * (jvp(m, k * r) + ratio * yvp(m, k * r))
                value = tp.rho0 * tp.c0 * (-slope / (1j * omega * tp.rho0) - normal * velocity(omega, p, r))
                out += [value.real, value.imag]
            return out

        found = root(error, [1, 0, -jvp(m, unit / tp.c0 * radii[0]) / yvp(m, unit / tp.c0 * radii[0]), 0], tol=1e-13).x
        self.assertLess(np.abs(error(found)).max(), 1e-8)
        omega, ratio = unit * (found[0] + 1j * found[1]), found[2] + 1j * found[3]
        r, angle, k = np.hypot(msh.xp, msh.yp), np.arctan2(msh.yp, msh.xp), omega / tp.c0
        radial, turn = jv(m, k * r) + ratio * yv(m, k * r), np.exp(-1j * m * angle)
        scale = 10 / abs(radial).max()
        across = -scale * turn * k * (jvp(m, k * r) + ratio * yvp(m, k * r)) / (1j * omega * tp.rho0)
        around = scale * turn * m * radial / (r * omega * tp.rho0)
        fields = {'p': scale * radial * turn, 'vx': across * np.cos(angle) - around * np.sin(angle), 'vy': across * np.sin(angle) + around * np.cos(angle)}
        fdtd = FDTD(cfg, msh, Fields(**{name: np.ascontiguousarray(value.real) for name, value in fields.items()}), quiet=True, overwrite=True)
        period, values = int(round(2 * np.pi / omega.real / cfg.dt)), []
        for _ in range(2):
            self.iterate(fdtd, 2 * period)
            values.append((acoustic_pressure(fdtd.csolver) * radial.conj() / turn / abs(np.asarray(msh.J))).sum())
        return -np.log(abs(values[1] / values[0])) / (2 * period * cfg.dt), omega.imag

    def test_ring(self):
        scheme = self.ring()[0]         # Attenuation due to the selective filter
        for inside in (True, False):
            measured, expected = self.ring(losses=True, inside=inside)
            self.assertAlmostEqual((measured - scheme) / expected, 1, delta=0.01)
            measured, expected = self.ring(resistance=2000., inside=inside)
            self.assertAlmostEqual(measured / expected, 1, delta=0.005)

    def test_obstacles(self):
        """Stable on a distorted grid. Materials that take almost no energy are refused."""
        shape, h, boxes = (64, 64), 0.005, [((30, 20), (18, 18)), ((0, 50), (20, 14))]
        def func(x, y):
            a, b = (np.pi * v / (63 * h) for v in (x, y))
            return x + 3.15 * h * np.sin(2 * b) * np.sin(a), y + 3.15 * h * np.sin(2 * a) * np.sin(b)
        p = np.zeros(shape)
        p[8:14, 8:14] = 100
        for material, accepted in ((None, True), ({'resistance': 400.}, True), ({'mass': 0.03}, False)):
            section = '[impedance]\n' + ''.join(f'{name}={material}\n' for name in (*SIDES[:4], 'obstacles'))
            cfg = make_cfg(f'[geometry]\nshape={shape}\nsteps={(h, h)}\nbc=WWWW\nobstacles={boxes}\n[solver]\nnt=1500\n{self.options}'
                           f'selective filter n-strength=0.6\nwall losses=True\n{section}[sources]\non=False\n')
            msh = CurvilinearGrid(shape, steps=(h, h), bc='WWWW', origin=(0, 0), curvfunc=func,
                                  obstacles=[Obstacle(*box, env=shape, bc='WWWW') for box in boxes])
            with self.subTest(material=material), contextlib.nullcontext() if accepted else self.assertRaises(ValueError):
                fdtd = FDTD(cfg, msh, Fields(p=p), quiet=True, overwrite=True)
                fdtd.run()
                self.assertLess(acoustic_pressure(fdtd.csolver).std(), p.std())


class MolecularRelaxation(unittest.TestCase):
    """Option `relaxation = True`: ISO 9613-1."""

    def ratio(self, frequency, humidity, norm=False, ndim=2):
        """Measured attenuation of a plane wave, divided by that of the standard."""
        speed, shape, values = Air().c0, (40, ) + (13, ) * (ndim - 1), []
        for relaxation in (True, False):
            cfg = make_cfg(f'[thermophysic]\nnorm={norm}\nrelaxation={relaxation}\nhumidity={humidity}\n[geometry]\nshape={shape}\n'
                           f'steps={(float(speed / frequency / 40), ) * ndim}\nbc={"PP" * ndim}\n'
                           '[solver]\nviscous fluxes=False\nshock capture=False\nvorticity=False\n[sources]\non=False\n')
            tp = cfg.tp
            wave = 1e-4 * tp.p0 * np.cos(2 * np.pi * np.indices(shape)[0] / 40)
            fdtd = FDTD(cfg, build_mesh(cfg), Fields(p=wave, vx=wave / tp.rho0 / tp.c0), quiet=True, overwrite=True)
            for number in (240, 400):
                for cfg.sol.it in range(cfg.sol.it + 1, cfg.sol.it + number + 1):
                    fdtd._eulerian_fluxes()
                    fdtd._selective_filter()
                    fdtd._relaxation()
                values.append(abs(np.fft.fft(acoustic_pressure(fdtd.csolver).mean(axis=tuple(range(1, ndim))))[1]))
        measured = -np.log(values[1] / values[0] * values[2] / values[3]) / (400 * cfg.seconds * speed)
        return measured / sum(attenuation(frequency, humidity, pressure=Air().p0))

    def test_attenuation(self):
        """Including when the relaxation of oxygen is faster than the time step."""
        for args in ((200., 50.), (1000., 50.), (10000., 10.), (30000., 50.), (1000., 50., True), (1000., 50., False, 3)):
            with self.subTest(args=args):
                self.assertAlmostEqual(self.ratio(*args), 1, delta=0.02)

    def test_standard(self):
        """Table of ISO 9613-1 at 20 degrees and 50 %: 4.66 dB/km at 1 kHz, with the classical absorption."""
        self.assertAlmostEqual(8686 * (sum(attenuation(1000., 50.)) + 1.84e-11 * 1000**2), 4.66, delta=0.03)
        oxygen, nitrogen = relaxation_frequencies(0., 293.15, 101325.)
        self.assertAlmostEqual(oxygen, 24)
        self.assertAlmostEqual(nitrogen, 9)

    def test_refused(self):
        geometry = '[geometry]\nshape=(64, 64)\nbc=PPPP\n'
        for text in ('[thermophysic]\nmedium=water\nrelaxation=True\n', '[thermophysic]\nhumidity=120\n',
                     '[thermophysic]\nrelaxation=True\n[flow]\nvelocity=(10., 0.)\n'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                make_cfg(geometry + text)

    def test_configuration(self):
        cfg = make_cfg('[thermophysic]\nrelaxation=True\nhumidity=30\n')
        path = pathlib.Path(tempfile.mkdtemp(dir=_HOME.name)) / 'copy.conf'
        cfg.write(path)
        self.assertEqual((CfgSetup(path).relaxation, CfgSetup(path).humidity), (True, 30.))
        self.assertFalse(simple_cfg((40, 40), 'WWWW').relaxation)


class TimeAverages(unittest.TestCase):
    """Section `[averages]`."""

    def test_weights(self):
        """Harmonics disappear whatever the phase, even if a period is not a whole number of iterations."""
        for period, periods in ((100.3, 1), (431.7, 3), (13.2, 2), (25.5, 1)):
            step, values = weights(period, periods)
            time = np.arange(len(values)) * step
            self.assertAlmostEqual(values.sum(), 1, places=12)
            self.assertAlmostEqual(len(values) * step / period / periods, 1, delta=0.05)
            for harmonic in range(1, 5):
                self.assertLess(abs((values * np.exp(2j * np.pi * harmonic * time / period)).sum()), 1e-12)

    def test_check(self):
        """A simulation is refused if, and only if, its last iteration comes before the first average."""
        for frequency, periods, start in ((101.3, 1, 0), (333., 3, 50), (77.7, 2, 11)):
            avg, dt = Averages(frequency=frequency, periods=periods, start=start), 1e-5
            step, values = weights(1 / (frequency * dt), periods)
            needed = start + step * len(values)
            avg.check(dt, needed)
            self.assertRaises(ValueError, avg.check, dt, needed - 1)
        self.assertRaises(ValueError, Averages(frequency=1e4).check, 1e-5, 10**6)

    def test_fields(self):
        """Same averages as with the fields of all the iterations, in 2d and 3d, and mean flow of a wave in a wind."""
        for ndim in (2, 3):
            shape, speed = (40, ) + (13, ) * (ndim - 1), Air().c0
            frequency, wind = float((speed + 5) / 40), (5., ) + (0., ) * (ndim - 1)
            cfg = make_cfg(f'[geometry]\nshape={shape}\nsteps={(1., ) * ndim}\nbc={"PP" * ndim}\n[flow]\nvelocity={wind}\n'
                           f'[averages]\nfrequency={frequency}\nperiods=2\nstart=7\n[solver]\nnt=340\nns=1\nviscous fluxes=False\n'
                           '[files]\noverwrite=True\n[sources]\non=False\n')
            wave = 100 * np.cos(2 * np.pi * np.indices(shape)[0] / 40)
            fdtd = FDTD(cfg, build_mesh(cfg), Fields(p=wave, vx=5 + wave / cfg.tp.rho0 / speed), quiet=True)
            fdtd.run()
            step, values = weights(1 / frequency / cfg.dt, 2)
            with Hdf5Wrapper(cfg.files.data_path) as data:
                iterations, velocity = data.averages('vx')
                self.assertEqual(iterations, [7 + step * len(values) * n for n in range(1, 333 // (step * len(values)) + 1)])
                used = [iterations[-1] - step * n for n in range(len(values))][::-1]
                expected = sum(w * data.get('vx', it) for w, it in zip(values, used))
                np.testing.assert_allclose(velocity, expected, atol=1e-10)
                self.assertAlmostEqual(velocity.mean(), 5, delta=1e-3)
                self.assertLess(np.ptp(velocity), 1e-3)         # 0.48 m/s for the wave
                self.assertAlmostEqual(data.averages('prms')[1].mean(), 100 / np.sqrt(2), delta=0.5)
                self.assertLess(abs(data.averages('p')[1]).max(), 0.5)
                with self.assertRaises(KeyError):
                    data.averages('unknown')

    def test_refused(self):
        for section in ('frequency=1e6', 'frequency=0.5', 'frequency=-1.', 'frequency=8.\nperiods=0', 'frequency=8.\nstart=990'):
            with self.subTest(section=section), self.assertRaises(ValueError):
                simple_cfg((40, 40), 'WWWW', geometry=f'[averages]\n{section}\n')

    def test_configuration(self):
        cfg = simple_cfg((40, 40), 'WWWW', geometry='[averages]\nfrequency=8.\nperiods=2\nstart=10\n')
        path = pathlib.Path(tempfile.mkdtemp(dir=_HOME.name)) / 'copy.conf'
        cfg.write(path)
        copy = CfgSetup(path).avg
        self.assertEqual((copy.frequency, copy.periods, copy.start), (8., 2, 10))
        self.assertFalse(simple_cfg((40, 40), 'WWWW').avg)


class LargeEddies(unittest.TestCase):
    """Option `les`, and section `[jet]`."""

    def test_budget(self):
        """Energy removed by the viscosity and the filter is that lost by a Taylor-Green vortex."""
        speed, size = 0.1 * Air().c0, 24
        length = 400 * Air().mu / Air().rho0 / speed
        step = float(2 * np.pi * length / size)
        cfg = make_cfg(f'[geometry]\nshape={(size, ) * 3}\nsteps={(step, ) * 3}\nbc=PPPPPP\n[solver]\nles=True\nnt=400\nns=10\n'
                       'shock capture=False\n[files]\noverwrite=True\n[sources]\non=False\n')
        self.assertEqual((cfg.sol.xnu_n, cfg.sol.flt_ld), (0.99, True))
        x, y, z = 2 * np.pi * np.indices((size, ) * 3) / size
        fields = Fields(vx=speed * np.sin(x) * np.cos(y) * np.cos(z), vy=-speed * np.cos(x) * np.sin(y) * np.cos(z), vz=0 * x,
                        p=1.2 * speed**2 / 16 * (np.cos(2 * x) + np.cos(2 * y)) * (np.cos(2 * z) + 2))
        FDTD(cfg, build_mesh(cfg), fields, quiet=True).run()
        with Hdf5Wrapper(cfg.files.data_path) as data:
            budget = data.dissipation()
        self.assertEqual(list(budget['iterations']), list(range(10, 401, 10)))
        self.assertTrue((budget['viscosity'] > 0).all() and (budget['filter'] >= 0).all() and not budget['capture'].any())
        total = budget['viscosity'] + budget['filter']
        lost = budget['energy'][0] - budget['energy'][-1]
        self.assertAlmostEqual((total[1:] + total[:-1]).sum() / 2 * 10 * cfg.dt / lost, 1, delta=0.03)

    def test_needs_filter(self):
        with self.assertRaises(ValueError):
            simple_cfg((40, 40), 'WWWW', solver='les=True\nselective filter=False\n')

    def jet(self, ndim=2, options='radius=8e-4\nthickness=1e-4', nt=60, ns=60, extra=''):
        """Mach 0.5 jet"""
        shape = (70, ) + (60, ) * (ndim - 1)
        return make_cfg(f'[geometry]\nshape={shape}\nsteps={(1e-4, ) * ndim}\nbc={"AA" * ndim}\nbz grid points=15\n[jet]\nvelocity=170.\n'
                        f'{options}\n[solver]\nnt={nt}\nns={ns}\ncfl=0.4\n{extra}\n[files]\noverwrite=True\n[sources]\non=False\n')

    def test_jet(self):
        """Velocity, temperature and pressure at the inlet, and vortices without divergence, in 2d and 3d."""
        for ndim in (2, 3):
            with self.subTest(ndim=ndim):
                cfg = self.jet(ndim, 'radius=8e-4\nthickness=1e-4\ntemperature=100.\npressure=1.2')
                fdtd = FDTD(cfg, build_mesh(cfg), quiet=True)
                fdtd.run()
                r, ru, p = (np.asarray(getattr(fdtd.csolver, name)) for name in ('r', 'ru', 'p'))
                axis, corner = (0, ) + (30, ) * (ndim - 1), (0, ) * ndim
                self.assertAlmostEqual(ru[axis] / r[axis], 170, delta=0.2)
                self.assertAlmostEqual(p[axis] / cfg.tp.p0, 1.2, delta=2e-3)
                self.assertAlmostEqual(p[axis] / r[axis] / cfg.tp.R, 373.15, delta=0.5)
                self.assertAlmostEqual(ru[corner], 0, delta=1e-3)
                self.assertTrue(np.isfinite(p).all())

                axes = [slice(4, -4)] * ndim
                modes = fdtd.jet.modes if ndim == 2 else fdtd.jet.modes[:1]
                for mode in modes:
                    velocity = [v * mode for v in fdtd.jet.vortex]
                    gradients = [np.gradient(v, 1e-4, axis=i)[tuple(axes)] for i, v in enumerate(velocity)]
                    self.assertLess(abs(sum(gradients)).max(), 0.12 * abs(gradients[0]).max())

    def test_plane_jet(self):
        """Plane jet in 3d: same fields as in 2d without excitation, and vortices that depend on z with it."""
        fields = []
        for ndim in (2, 3):
            shape, bc = (70, 60, 24)[:ndim], 'AAAAPP'[:2 * ndim]
            text = (f'[geometry]\nshape={shape}\nsteps={(1e-4, 1e-4, 3e-4)[:ndim]}\nbc={bc}\nbz grid points=15\n'
                    'obstacles=[(' + str((30, 40, 0)[:ndim]) + ', ' + str((12, 20, 24)[:ndim]) + ')]\n'
                    '[jet]\nvelocity=170.\nradius=8e-4\nthickness=1e-4\ncenter=22\nplane=True\nexcitation={}\n'
                    '[solver]\nnt=40\nns=40\ncfl=0.4\n[files]\noverwrite=True\n[sources]\non=False\n')
            cfg = make_cfg(text.format(0.))
            self.assertEqual(cfg.jet.center, (22, 12)[:ndim - 1])
            fdtd = FDTD(cfg, build_mesh(cfg), quiet=True)
            fdtd.run()
            fields.append([np.array(getattr(fdtd.csolver, name)) for name in ('r', 'ru', 'rv', 're')])
        for plane, extruded in zip(*fields):
            # Values inside the obstacle are not used
            plane[31:42, 41:60] = extruded[31:42, 41:60] = 0
            np.testing.assert_allclose(extruded, np.repeat(plane[..., None], 24, axis=2), rtol=1e-9, atol=1e-9 * abs(plane).max())
        self.assertLess(abs(np.asarray(fdtd.csolver.rw)).max(), 1e-9)

        cfg = make_cfg(text.format(0.02))
        fdtd = FDTD(cfg, build_mesh(cfg), quiet=True)
        fdtd.run()
        self.assertGreater(abs(np.asarray(fdtd.csolver.rw)).max(), 1e-3)
        self.assertTrue(np.isfinite(np.asarray(fdtd.csolver.p)).all())

    def test_jet_resume(self):
        """Same fields after a simulation in two parts."""
        fields = []
        for first in (60, 30):
            cfg = self.jet(nt=first, ns=30)
            FDTD(cfg, build_mesh(cfg), quiet=True).run()
            if first == 30:
                cfg = CfgSetup(cfg.cfgfile)
                cfg.sol.nt, cfg.sol.resume = 60, True
                FDTD(cfg, build_mesh(cfg), quiet=True, overwrite=True).run()
            with Hdf5Wrapper(cfg.files.data_path) as data:
                fields.append(data.get('p', 60))
        np.testing.assert_allclose(*fields, atol=1e-8)

    def test_jet_refused(self):
        for options in ('radius=0.', 'radius=8e-4\nthickness=1e-5', 'radius=1e-3\ncenter=(80, )', 'radius=1e-3\npressure=0.'):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.jet(options=options)
        with self.assertRaises(ValueError):
            simple_cfg((60, 60), 'WWAA', geometry='[jet]\nvelocity=10.\nradius=1.\n')

    def test_jet_configuration(self):
        cfg = self.jet(options='radius=8e-4\nthickness=1e-4\ncenter=(28, )\nexcitation=0.01')
        path = pathlib.Path(tempfile.mkdtemp(dir=_HOME.name)) / 'copy.conf'
        cfg.write(path)
        self.assertEqual(CfgSetup(path).jet, cfg.jet)
        self.assertFalse(simple_cfg((40, 40), 'WWWW').jet)


class EulerBands(unittest.TestCase):
    """Eulerian fluxes by bands: same results, whatever the number of threads."""

    def test_bands(self):
        obstacles = 'obstacles=[((30, 20), (18, 18)), ((0, 50), (20, 14))]\n'
        for shape, bc, more in (((64, 64), 'WWWW', obstacles), ((64, 64), 'PPWW', 'obstacles=[((30, 20), (12, 18))]\n'), ((90, 64), 'AAPP', ''),
                                ((28, 28, 28), 'WWWWWW', 'obstacles=[((0, 0, 0), (12, 12, 12))]\n'), ((40, 24, 16), 'PPWWPP', '')):
            with self.subTest(shape=shape, bc=bc):
                fields = []
                for bands in (0, 2):
                    with mock.patch.object(cfdtd, 'EULER_BANDS', bands):
                        cfg = simple_cfg(shape, bc, geometry=more)
                        fdtd = FDTD(cfg, build_mesh(cfg), Fields(p=np.random.default_rng(0).normal(size=shape)), quiet=True, overwrite=True)
                        for _ in range(20):
                            fdtd._eulerian_fluxes()
                            fdtd._selective_filter()
                        fields.append([np.array(getattr(fdtd.csolver, name)) for name in ('r', 'ru', 'rv', 're')])
                np.testing.assert_array_equal(*fields)


@unittest.skipUnless(hasattr(cfdtd, 'CONSTANT_TEAM'), 'libfds > 1.2.1 is needed')
class ConstantTeam(unittest.TestCase):
    """Same number of threads for all the loops, or one for each loop: same results, and the fastest is chosen."""

    code = """if True:
        import sys, hashlib, numpy as np
        sys.path.insert(0, {tests!r})
        from test_regressions import cfdtd, simple_cfg, build_mesh, Fields, FDTD
        shape, bc, more = {case!r}
        for team in (0, 1, 2):
            cfdtd.CONSTANT_TEAM = team
            cfg = simple_cfg(shape, bc, geometry=more)
            fdtd = FDTD(cfg, build_mesh(cfg), Fields(p=np.random.default_rng(0).normal(size=shape)), quiet=True, overwrite=True)
            tried = set()
            for _ in range(90):
                fdtd._eulerian_fluxes()
                fdtd._selective_filter()
                tried.add(fdtd.csolver.team.constant)
            fields = np.array([getattr(fdtd.csolver, name) for name in ('r', 'ru', 'rv', 're')])
            print('\\nTEAM', len(cfdtd.thread_counts()), np.isfinite(fields).all(), hashlib.md5(fields.tobytes()).hexdigest(), *sorted(tried))
        """

    def test_teams(self):
        for case in (((64, 64), 'WWAA', 'obstacles=[((30, 20), (18, 18)), ((0, 50), (20, 14))]\n'), ((28, 32, 64), 'WWPPAA', '')):
            with self.subTest(case=case):
                code = self.code.format(tests=str(pathlib.Path(__file__).parent), case=case)
                output = subprocess.run([sys.executable, '-W', 'ignore', '-c', code], env={**os.environ, 'OMP_NUM_THREADS': '4'},
                                        capture_output=True, text=True, check=True).stdout
                counts, finite, fields, *tried = zip(*(line.split(maxsplit=4)[1:] for line in output.splitlines() if line.startswith('TEAM')))
                self.assertEqual(finite, ('True', ) * 3)
                self.assertEqual(len(set(fields)), 1)
                if int(counts[0]) > 2:
                    self.assertEqual(tried, [('False', 'False True', 'True')])


class Impedances(unittest.TestCase):
    """Section `[impedance]`: materials on the walls."""

    options = 'viscous fluxes=False\nshock capture=False\nvorticity=False\n'

    def reflection(self, material, side='right', obstacle=False, ndim=2, fluid=''):
        """Largest error on the reflection coefficient, from 10 to 200 points per wavelength. The rigid wall is the reference."""
        side = SIDES.index(side)
        axis, last, size = side // 2, side % 2, 400
        shape = tuple(size if i == axis else 13 for i in range(ndim))
        bc = ''.join('WW' if i == axis else 'PP' for i in range(ndim))
        box = [((size - 40 if i == axis else 0), (30 if i == axis else 13)) for i in range(ndim)]
        geometry = f'obstacles=[{tuple(zip(*box))}]\n' if obstacle else ''
        start = size - 190 if obstacle else size - 150 if last else 149
        name, signals = 'obstacles' if obstacle else SIDES[side], []
        for value in (material, None):
            cfg = make_cfg(f'[geometry]\nshape={shape}\nsteps={(0.005, ) * ndim}\nbc={bc}\n{geometry}[solver]\n{self.options}'
                           f'[impedance]\n{name}={value}\n{fluid}[sources]\non=False\n')
            tp, direction = cfg.tp, 1 if last else -1
            wave = 1e-4 * tp.p0 * np.exp(-np.log(2) * ((np.indices(shape)[axis] - start) / 4)**2)
            fdtd = FDTD(cfg, build_mesh(cfg), Fields(p=wave, **{f'v{"xyz"[axis]}': direction * wave / tp.rho0 / tp.c0}), quiet=True, overwrite=True)
            probe, signal = tuple(start - 20 * direction if i == axis else 6 for i in range(ndim)), []
            for cfg.sol.it in range(1, int(600 * 0.005 / tp.c0 / cfg.dt)):
                fdtd._eulerian_fluxes()
                fdtd._selective_filter()
                signal.append(fdtd.csolver.p[probe] - tp.p0)
            signals.append(np.fft.rfft(signal, 8 * len(signal)))
        frequency = np.fft.rfftfreq(8 * len(signal), cfg.dt)
        used = (frequency > tp.c0 / 0.005 / 200) & (frequency < tp.c0 / 0.005 / 10)
        admittance = Material(material).admittance(2 * np.pi * frequency[used], tp) * tp.rho0 * tp.c0
        return abs(signals[0][used] / signals[1][used] - (1 - admittance) / (1 + admittance)).max()

    def test_reflection(self):
        for material, options in (({'resistance': 1236.}, {'side': 'left'}),
                                  ({'resistance': 412., 'mass': 0.5}, {'side': 'front'}),
                                  ({'resistance': 300., 'mass': 0.3, 'stiffness': 3e6}, {'side': 'back'}),
                                  ({'resistance': 500., 'stiffness': 1e6}, {'side': 'top', 'ndim': 3}),
                                  ({'resistivity': 1e4, 'thickness': 0.05}, {}),
                                  ({'resistivity': 2e4, 'thickness': 0.02}, {'obstacle': True}),
                                  ({'resistivity': 1e4, 'thickness': 0.05}, {'fluid': '[thermophysic]\nnorm=True\n'}),
                                  ({'resistance': 3e6, 'mass': 100.}, {'fluid': '[thermophysic]\nmedium=water\n'})):
            with self.subTest(material=material, **options):
                self.assertLess(self.reflection(material, **options), 0.02)

    def test_lined_duct(self):
        """Attenuation of an oblique mode between a rigid wall and a resistive wall: the whole field is the exact one."""
        shape, length, height, resistance = (40, 41), 0.4, 0.1, 800.
        cfg = make_cfg(f'[geometry]\nshape={shape}\nsteps={(length / 40, height / 40)}\nbc=PPWW\n[solver]\n{self.options}'
                       f'[impedance]\nback={{"resistance": {resistance}}}\n[sources]\non=False\n')
        tp, kx, ky = cfg.tp, 2 * np.pi / length, 5 + 5j
        def omega(ky):
            return tp.c0 * np.sqrt(kx**2 + ky**2)
        def error(ky):
            return ky * np.tan(ky * height) - 1j * omega(ky) * tp.rho0 / resistance
        for _ in range(100):
            ky -= error(ky) / (error(ky + 1e-6) - error(ky - 1e-6)) * 2e-6
        self.assertLess(abs(error(ky)), 1e-6)
        x, y = np.meshgrid(np.arange(40) * length / 40, np.arange(41) * height / 40, indexing='ij')
        w, along = omega(ky), 10 * np.exp(-1j * kx * x)
        p, fields = along * np.cos(ky * y), {}
        for name, value in (('p', p), ('vx', p * kx / w / tp.rho0), ('vy', along * ky * np.sin(ky * y) / (1j * w * tp.rho0))):
            fields[name] = np.ascontiguousarray(value.real)
        fdtd = FDTD(cfg, build_mesh(cfg), Fields(**fields), quiet=True, overwrite=True)
        number = int(6 * np.pi / w.real / cfg.dt)
        for cfg.sol.it in range(1, number + 1):
            fdtd._eulerian_fluxes()
            fdtd._selective_filter()
        exact = (p * np.exp(1j * w * number * cfg.dt)).real
        self.assertLess(abs(exact).max(), 1)        # 10 at the beginning
        self.assertLess(np.abs(acoustic_pressure(fdtd.csolver) - exact).max(), 0.01 * abs(exact).max())

    def test_porous(self):
        """The approximation is accurate, and never gives energy to the fluid."""
        tp, dt, omega = Air(), 1e-5, 2 * np.pi * np.logspace(1.5, 3.5, 300)
        for resistivity, thickness in ((2e3, 0.1), (5e3, 0.02), (1e4, 0.05), (1e5, 0.01)):
            material = Material({'resistivity': resistivity, 'thickness': thickness})
            poles, residues, direct = material.rational(tp, dt, 3200.)
            self.assertLess(poles.real.max(), 0)
            def admittance(omega):
                return tp.rho0 * tp.c0 * (direct + (residues / (1j * omega[:, None] - poles)).sum(axis=1))
            # The trapezoidal rule of the solver changes the frequencies
            exact, value = tp.rho0 * tp.c0 * material.admittance(omega, tp), admittance(2 / dt * np.tan(omega * dt / 2))
            self.assertLess(abs(2 * (value - exact) / (1 + value) / (1 + exact)).max(), 0.01)
            self.assertGreater(admittance(np.logspace(0, 8, 3000)).real.min(), -1e-6)

    def test_corners(self):
        """Stable with the most absorbing materials that are accepted, in a closed domain with obstacles."""
        geometry = 'obstacles=[((30, 20), (18, 18)), ((40, 20), (12, 12)), ((0, 50), (20, 14))]\n'
        for material in ({'resistance': 278.}, {'mass': 0.009}, {'resistivity': 1e4, 'thickness': 0.05}):
            cfg = make_cfg(f'[geometry]\nshape=(64, 64)\nsteps=(0.005, 0.005)\nbc=WWWW\n{geometry}[solver]\nnt=1500\n{self.options}'
                           '[impedance]\n' + ''.join(f'{name}={material}\n' for name in (*SIDES[:4], 'obstacles')) + '[sources]\non=False\n')
            p = np.zeros((64, 64))
            p[8:14, 8:14] = 100
            fdtd = FDTD(cfg, build_mesh(cfg), Fields(p=p), quiet=True, overwrite=True)
            fdtd.run()
            with self.subTest(material=material):
                self.assertLess(acoustic_pressure(fdtd.csolver).std(), p.std())

    def test_porous_corners(self):
        """Usual foams are accepted and stable with the default time step in 3d, thin and light layers are refused."""
        shape, faces = (24, 24, 24), (*SIDES, 'obstacles')
        def configuration(step, resistivity, thickness):
            material = {'resistivity': resistivity, 'thickness': thickness}
            return make_cfg(f'[geometry]\nshape={shape}\nsteps={(step, ) * 3}\nbc=WWWWWW\nobstacles=[((0, 0, 0), (11, 11, 11))]\n[solver]\n'
                            f'{self.options}cfl=0.5\n[impedance]\n' + ''.join(f'{name}={material}\n' for name in faces) + '[sources]\non=False\n')
        for step in (0.01, 0.05):
            with self.subTest(step=step):
                cfg = configuration(step, 1e4, 0.05)
                p = np.random.default_rng(1).normal(size=shape) * 10
                fdtd = FDTD(cfg, build_mesh(cfg), Fields(p=p), quiet=True, overwrite=True)
                for cfg.sol.it in range(1, 601):
                    fdtd._eulerian_fluxes()
                    fdtd._selective_filter()
                self.assertLess(acoustic_pressure(fdtd.csolver).std(), 0.1 * p.std())
        with self.assertRaisesRegex(ValueError, 'cfl = .* thicker or more resistive layer'):
            configuration(0.01, 1e3, 0.02)

    def test_refused(self):
        good = {'resistance': 400.}
        for section, solver, bc in (('left={"resistance": 50.}', '', 'WWWW'), ('left={"colour": 1.}', '', 'WWWW'), ('left={"stiffness": 1e5}', '', 'WWWW'),
                                    ('left={"resistivity": 1e4}', '', 'WWWW'), ('left={"resistance": -1.}', '', 'WWWW'), (f'left={good}', '', 'AWWW'),
                                    (f'top={good}', '', 'WWWW'), (f'obstacles=[{good}, {good}]', '', 'WWWW'), (f'left={good}', 'viscous fluxes=True\n', 'WWWW'),
                                    (f'obstacles={{"top": {good}}}', '', 'WWWW'), (f'obstacles={{"left": {good}, "resistance": 1.}}', '', 'WWWW'),
                                    ('obstacles={"left": {"resistance": 50.}}', '', 'WWWW'), (f'obstacles={{"left": 400.}}', '', 'WWWW')):
            with self.subTest(section=section, solver=solver, bc=bc), self.assertRaises(ValueError):
                make_cfg(f'[geometry]\nshape=(64, 64)\nsteps=(1., 1.)\nbc={bc}\nobstacles=[((20, 20), (15, 15))]\n[solver]\n{solver or self.options}[impedance]\n{section}\n')

    def test_configuration(self):
        section = 'left={"resistance": 400.}\nobstacles=[None, {"resistivity": 1e4, "thickness": 0.05}]\n'
        cfg = make_cfg('[geometry]\nshape=(64, 64)\nsteps=(0.01, 0.01)\nbc=WWWW\nobstacles=[((10, 10), (15, 15)), ((40, 40), (15, 15))]\n'
                       f'[solver]\n{self.options}[impedance]\n{section}')
        path = pathlib.Path(tempfile.mkdtemp(dir=_HOME.name)) / 'copy.conf'
        cfg.write(path)
        self.assertEqual(CfgSetup(path).impedance, cfg.impedance)
        self.assertTrue(cfg.impedance)
        self.assertFalse(simple_cfg((40, 40), 'WWWW').impedance)

    def test_faces(self):
        """Each face of an obstacle can have its own material: a plane wave is only absorbed by the face that it reaches."""
        def reflection(section, obstacles='((150, 0), (30, 40))', shape=(400, 40)):
            cfg = make_cfg(f'[geometry]\nshape={shape}\nsteps=(0.01, 0.01)\nbc=AAWW\nobstacles=[{obstacles}]\n'
                           f'[solver]\n{self.options}cfl=0.5\n[impedance]\nobstacles={section}\n[sources]\non=False\n')
            path = pathlib.Path(tempfile.mkdtemp(dir=_HOME.name)) / 'copy.conf'
            cfg.write(path)
            self.assertEqual(CfgSetup(path).impedance, cfg.impedance)
            fdtd = FDTD(cfg, build_mesh(cfg), quiet=True, overwrite=True)
            tp, x = cfg.tp, np.arange(shape[0])
            p = np.exp(-np.log(2) * ((x - 90) / 8)**2)[:, None] * np.ones(shape)
            fields, u = fdtd.csolver, p / (tp.rho0 * tp.c0)
            np.asarray(fields.r)[...] = tp.rho0 + p / tp.c0**2
            np.asarray(fields.ru)[...] = tp.rho0 * u
            np.asarray(fields.re)[...] = (tp.p0 + p) / (tp.gamma - 1) + 0.5 * tp.rho0 * u**2
            for cfg.sol.it in range(1, 201):
                fdtd._eulerian_fluxes()
                fdtd._selective_filter()
            return abs(acoustic_pressure(fields)[25:145]).max(), fdtd

        matched = {'resistance': 411.8}
        rigid, _ = reflection(None)
        self.assertGreater(rigid, 0.9)
        self.assertLess(reflection({'left': matched})[0], 0.02)
        self.assertLess(reflection(matched)[0], 0.02)
        for side in ('right', 'front', 'back'):
            with self.subTest(side=side):
                self.assertAlmostEqual(reflection({side: matched})[0], rigid, delta=0.02)

        # Walls of the solver, for an obstacle away from the others
        faces = {'left': {'resistance': 500.}, 'front': None, 'back': {'resistance': 600.}}
        _, fdtd = reflection([None, faces], '((150, 0), (30, 40)), ((250, 12), (20, 15))')
        found = {(index[0].start, index[0].stop - 1, index[1].start, index[1].stop - 1) for index, _ in fdtd.walls.walls}
        self.assertEqual(found, {(250, 250, 12, 26), (250, 269, 26, 26)})

    def test_faces_are_stable(self):
        """Different materials meet at the corners."""
        foam, panel = {'resistivity': 1e4, 'thickness': 0.05}, {'resistance': 800., 'mass': 0.3}
        for shape, step, faces in (((64, 64), 0.02, {'left': foam, 'back': panel}), ((64, 64), 0.02, {'left': foam, 'right': panel, 'front': panel, 'back': foam}),
                                   ((40, 40, 40), 0.02, {'left': foam, 'back': panel, 'top': foam})):
            with self.subTest(faces=faces, shape=shape):
                n = len(shape)
                cfg = make_cfg(f'[geometry]\nshape={shape}\nsteps={(step, ) * n}\nbc={"WW" * n}\nobstacles=[({(14, ) * n}, {(13, ) * n})]\n'
                               f'[solver]\n{self.options}cfl=0.3\n[impedance]\nobstacles={faces}\n[sources]\non=False\n')
                fdtd = FDTD(cfg, build_mesh(cfg), quiet=True, overwrite=True)
                p = np.random.default_rng(1).normal(size=shape)
                np.asarray(fdtd.csolver.re)[...] += p / (cfg.tp.gamma - 1)
                left = []
                for cfg.sol.it in range(1, 1201):
                    fdtd._eulerian_fluxes()
                    fdtd._selective_filter()
                    if cfg.sol.it % 300 == 0:
                        left.append(acoustic_pressure(fdtd.csolver).std() / p.std())
                self.assertLess(left[0], 0.4)
                self.assertEqual(left, sorted(left, reverse=True))


class BoundaryLayers(unittest.TestCase):
    """A warning is displayed if the grid can't describe the viscous boundary layers."""

    def test_warning(self):
        obs = [Obstacle((14, 14), (12, 12), env=(40, 40), bc='WWWW')]
        for step, bc, vsc, obstacles, expected in ((1e-2, 'WWWW', True, [], True), (1e-2, 'WWWW', False, [], False),
                                                   (1e-2, 'PPPP', True, [], False), (1e-2, 'PPPP', True, obs, True),
                                                   (1e-6, 'WWWW', True, obs, False)):
            cfg = simple_cfg((40, 40), bc, steps=(step, step), solver=f'viscous fluxes={vsc}\n')
            msh = CartesianGrid((40, 40), steps=(step, step), bc=bc, obstacles=obstacles)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                FDTD(cfg, msh, ics=Fields(), quiet=False, overwrite=True)
            with self.subTest(step=step, bc=bc, vsc=vsc):
                self.assertEqual('too coarse' in out.getvalue(), expected)

    def test_refined_walls(self):
        """The distance of the first point matters, not the steps."""
        cfg = simple_cfg((40, 40), 'PPWW', steps=(1e-2, 1e-2))
        out = io.StringIO()
        msh = CurvilinearGrid((40, 40), steps=(1e-2, 1e-2), bc='PPWW', curvfunc=lambda x, y: (x.copy(), 1e-4 * y))
        with contextlib.redirect_stdout(out):
            FDTD(cfg, msh, ics=Fields(), quiet=False, overwrite=True)
        self.assertNotIn('too coarse', out.getvalue())


class ClosedGrid(unittest.TestCase):
    """Grid closed on itself, around a cylinder."""

    @staticmethod
    def ring(x, y, n=96):
        theta = 2 * np.pi * x / n
        return (15 + y) * np.cos(theta), (15 + y) * np.sin(theta)

    def test_jacobian(self):
        for bc, curvfunc in (('PPWW', self.ring), ('WWPP', lambda x, y: self.ring(y, x))):
            shape = (96, 40) if bc == 'PPWW' else (40, 96)
            msh = CurvilinearGrid(shape, steps=(1., 1.), origin=(0, 0), bc=bc, curvfunc=curvfunc)
            with self.subTest(bc=bc):
                self.assertLess(np.ptp(np.abs(msh.J), axis=bc.index('P') // 2).max(), 1e-10)

    def test_rotation(self):
        """The location of the periodic boundary does not matter."""
        out = []
        for n in (0, 31):
            cfg = simple_cfg((96, 40), 'PPWW', solver='viscous fluxes=False\n')
            msh = CurvilinearGrid((96, 40), steps=(1., 1.), origin=(0, 0), bc='PPWW', curvfunc=self.ring)
            x, y = self.ring(np.array(float(n)), np.array(15.))
            solver = cFdtd(cfg, msh, Fields(p=np.ascontiguousarray(100 * np.exp(-((msh.xp - x)**2 + (msh.yp - y)**2) / 20))))
            advance(solver, cfg, 60)
            out.append(np.roll(acoustic_pressure(solver), -n, axis=0))
        self.assertGreater(abs(out[0]).max(), 1)
        self.assertLess(abs(out[0] - out[1]).max(), 1e-6)

    def test_repeated_points(self):
        with self.assertRaises(GridError):
            CurvilinearGrid((96, 40), steps=(1., 1.), origin=(0, 0), bc='PPWW', curvfunc=lambda x, y: self.ring(x, y, n=95))


class Water(unittest.TestCase):
    """Option `medium = water`."""

    def solver(self, n, step, options, fields):
        """Plane wave along x in a periodic domain. fields(tp, x) returns density, velocity and pressure."""
        cfg = make_cfg(f'[thermophysic]\nmedium=water\n[geometry]\nshape=({n}, 13)\nsteps=({step}, {step})\nbc=PPPP\n'
                       f'[solver]\nnt=1000\nshock capture=False\n{options}[sources]\non=False\n')
        r, u, p = [f[:, None] * np.ones((n, 13)) for f in fields(cfg.tp, np.arange(n) * step)]
        old = OldFields(r=r, ru=r * u, rv=0 * r, re=p / (cfg.tp.gamma - 1) + r * u**2 / 2)
        return cfg, cFdtd(cfg, CartesianGrid((n, 13), steps=(step, step), bc='PPPP'), old)

    def test_configuration(self):
        """Water is written and read back. Default values are those of water, and air remains the default."""
        cfg = make_cfg('[thermophysic]\nmedium=water\n')
        self.assertEqual((cfg.tp.rho0, cfg.tp.gamma), (998.2, 7.15))
        self.assertAlmostEqual(cfg.tp.c0, 1482.4, delta=0.1)
        self.assertAlmostEqual(cfg.tp.mu, 1.002e-3, delta=1e-6)
        self.assertAlmostEqual(cfg.tp.p0, 998.2 * cfg.tp.c0**2 / 7.15, delta=1)
        cfg.write(cfg.path / 'copy.conf')
        self.assertTrue(CfgSetup(cfg.path / 'copy.conf').tp == cfg.tp)
        air = make_cfg('')
        self.assertEqual(air.tp.medium, 'air')
        self.assertFalse(air.tp == cfg.tp)

    def test_errors(self):
        for text in ('medium=oil\n', 'medium=water\nT0=150\n', 'medium=water\n[solver]\nisothermal walls=True\n'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                make_cfg('[thermophysic]\n' + text)

    def test_tait(self):
        """Wave of 70 MPa: the solution is that of the equation of Tait, by the method of characteristics."""
        n, mach = 100, 0.03

        def state(tp, u):
            c = tp.c0 + (tp.gamma - 1) / 2 * u
            r = tp.rho0 * (c / tp.c0)**(2 / (tp.gamma - 1))
            return r, u, tp.rho0 * tp.c0**2 / tp.gamma * (r / tp.rho0)**tp.gamma, c

        def velocity(tp, x):
            return mach * tp.c0 * np.sin(2 * np.pi * x)

        cfg, solver = self.solver(n, 1 / n, 'viscous fluxes=False\n', lambda tp, x: state(tp, velocity(tp, x))[:3])
        tp, x = cfg.tp, np.arange(n) / n
        advance(solver, cfg, 156)       # 60 % of the time needed to form a shock
        start = x
        for _ in range(200):
            u = velocity(tp, start)
            start = x - (u + state(tp, u)[3]) * 156 * cfg.dt
        expected = state(tp, velocity(tp, start))[2] - tp.p0
        self.assertLess(abs(acoustic_pressure(solver)[:, 5] - expected).max() / expected.max(), 1e-3)

    def test_attenuation(self):
        """Attenuation of sound in water at 20 C: 25e-15 f^2 Np/m."""
        n, step, nt, amplitudes = 24, 1e-6, 1500, []
        k = 2 * np.pi / (n * step)
        for viscous in (False, True):
            cfg, solver = self.solver(n, step, f'selective filter=False\nviscous fluxes={viscous}\n', lambda tp, x: (
                tp.rho0 + 1e3 * np.sin(k * x) / tp.c0**2, 1e3 * np.sin(k * x) / tp.rho0 / tp.c0, tp.p0 + 1e3 * np.sin(k * x)))
            advance(solver, cfg, nt)
            amplitudes.append(abs(np.fft.fft(acoustic_pressure(solver)[:, 5])[1]))
        alpha = np.log(amplitudes[0] / amplitudes[1]) / (nt * cfg.dt * cfg.tp.c0)
        self.assertAlmostEqual(alpha / (k * cfg.tp.c0 / 2 / np.pi)**2 * 1e15, 25, delta=1)


class Flows(unittest.TestCase):
    """Section [flow]."""

    def fdtd(self, flow, geometry, solver='', nt=100, directory=None, sources='on=False\n'):
        cfg = make_cfg(f'[geometry]\n{geometry}[flow]\n{flow}[sources]\n{sources}[files]\noverwrite=True\n'
                       f'[solver]\nnt={nt}\nns=20\nresume=True\nshock capture=False\n{solver}', directory)
        fdtd = FDTD(cfg, build_mesh(cfg), quiet=True)
        fdtd.run()
        return fdtd

    def velocity(self, fdtd, name='ru'):
        return np.array(getattr(fdtd.csolver, name)) / np.array(fdtd.csolver.r)

    def test_configuration(self):
        geometry = '[geometry]\nshape=(48, 40)\nsteps=(1, 1)\nbc=PPWW\n'
        cfg = make_cfg(geometry + "[flow]\nvelocity=(3, 0)\nacceleration=(0, 2.5)\nacceleration frequency=10\n"
                                  "walls={'back': (4, 0), 'front': (0, 0)}\nwalls frequency=20\n")
        self.assertEqual((cfg.flow.velocity, cfg.flow.acceleration, cfg.flow.walls), ((3, 0), (0, 2.5), {'back': (4, 0)}))
        cfg.write(cfg.path / 'copy.conf')
        self.assertTrue(CfgSetup(cfg.path / 'copy.conf').flow == cfg.flow)
        self.assertFalse(make_cfg(geometry).flow)
        self.assertFalse(make_cfg(geometry).flow == cfg.flow)
        # Results of nsfds3 1.2.1 can still be resumed
        old, new = make_cfg(geometry, cfg.path), make_cfg(geometry, cfg.path)
        del old.flow
        self.assertTrue(new == old)

    def test_errors(self):
        geometry = '[geometry]\nshape=(48, 40)\nsteps=(1, 1)\nbc=PPWW\n'
        for text in ('velocity=3', 'velocity=(1, 2, 3)', "velocity=('a', 1)", "walls={'left': (0, 1)}", "walls={'top': (1, 0)}", "walls={'back': (0, 1)}",
                     "walls=(1, 0)", "walls={'back': (1, 0)}\n[solver]\nviscous fluxes=False", 'initial=unknown'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                make_cfg(f'{geometry}[flow]\n{text}\n')

    def test_uniform_flow(self):
        """A uniform flow goes through the absorbing zones without being disturbed, in all directions."""
        for shape, velocity in (((60, 56), (100, -50)), ((44, 48, 46), (60, -40, 30))):
            fdtd = self.fdtd(f'velocity={velocity}\n', f'shape={shape}\nsteps={(1, ) * len(shape)}\nbc={"AA" * len(shape)}\nbz grid points=12\n')
            with self.subTest(shape=shape):
                for name, v in zip(('ru', 'rv', 'rw'), velocity):
                    self.assertLess(abs(self.velocity(fdtd, name) - v).max(), 1e-8)
                self.assertLess(abs(acoustic_pressure(fdtd.csolver)).max(), 1e-5)

    def test_convection(self):
        """A pulse in a flow at Mach 0.5 is the same as in a fluid at rest, but shifted."""
        geometry = 'shape=(160, 130)\nsteps=(1, 1)\nbc=AAAA\n'
        c0, fields = make_cfg('').tp.c0, []
        for flow, x in ((f'velocity=({c0 / 2}, 0)\n', 60), ('', 80)):
            source = f'origin=({x}, 65)\nS0=1\nBx=5\nBy=5\n'
            fields.append(acoustic_pressure(self.fdtd(flow, geometry, 'viscous fluxes=False\n', nt=80, sources=source).csolver)[22:138, 22:108])
        self.assertLess(abs(fields[0] - fields[1]).max() / abs(fields[1]).max(), 0.01)

    def test_moving_wall(self):
        """Couette flow in 3d, for all the walls. Theory: diffusion of the velocity of the wall."""
        from scipy.special import erfc
        h, nt = 2e-6, 400
        for n, side in enumerate(('left', 'right', 'front', 'back', 'bottom', 'top')):
            axis, along = n // 2, (n // 2 + 1) % 3
            shape = tuple(31 if i == axis else 13 for i in range(3))
            bc = ''.join('WW' if i == axis else 'PP' for i in range(3))
            velocity = tuple(10. if i == along else 0. for i in range(3))
            fdtd = self.fdtd(f"walls={{'{side}': {velocity}}}\n", f'shape={shape}\nsteps=({h}, {h}, {h})\nbc={bc}\n[thermophysic]\nrho0=0.3\n', nt=nt)
            u = np.moveaxis(self.velocity(fdtd, ('ru', 'rv', 'rw')[along]), axis, 0)[:, 5, 5][::-1 if n % 2 else 1]
            nu = fdtd.cfg.tp.mu / fdtd.cfg.tp.rho0
            expected = 10 * erfc(np.arange(31) * h / np.sqrt(4 * nu * nt * fdtd.cfg.dt))
            with self.subTest(side=side):
                self.assertLess(abs(u - expected).max(), 0.3)
                self.assertAlmostEqual(u[0], 10, delta=0.01)     # Slightly modified by the selective filter

    def test_acceleration(self):
        """A fluid without wall accelerates like a free body. It remains at rest inside an obstacle."""
        fdtd = self.fdtd('acceleration=(1e3, -2e3)\n', 'shape=(24, 24)\nsteps=(1, 1)\nbc=PPPP\n')
        t = 100 * fdtd.cfg.dt
        self.assertLess(abs(self.velocity(fdtd) - 1e3 * t).max(), 1e-6 * 1e3 * t)
        self.assertLess(abs(self.velocity(fdtd, 'rv') + 2e3 * t).max(), 1e-6 * 2e3 * t)
        self.assertLess(abs(acoustic_pressure(fdtd.csolver)).max(), 1e-3)
        fdtd = self.fdtd('acceleration=(1e3, 0)\n', 'shape=(64, 64)\nsteps=(1, 1)\nbc=PPPP\nobstacles=[((25, 25), (14, 14)), ]\n')
        self.assertEqual(abs(self.velocity(fdtd)[26:38, 26:38]).max(), 0)

    def test_resume(self):
        """Oscillating wall and force: a resumed simulation is the same as a continuous one."""
        flow = "acceleration=(1e6, 0)\nacceleration frequency=2e6\nwalls={'back': (10, 0)}\nwalls frequency=3e6\n"
        geometry, directory = 'shape=(16, 31)\nsteps=(2e-6, 2e-6)\nbc=PPWW\n', tempfile.mkdtemp(dir=_HOME.name)
        self.fdtd(flow, geometry, nt=60, directory=directory)
        resumed = self.fdtd(flow, geometry, nt=120, directory=directory)
        self.assertEqual(resumed.ics.has_old_fields, True)
        self.assertLess(abs(self.velocity(resumed) - self.velocity(self.fdtd(flow, geometry, nt=120))).max(), 1e-10)

    def test_initial_function(self):
        """The .conf file of Taylor-Green vortices is enough: no script is needed."""
        source = pathlib.Path(__file__).parent.parent / 'docs' / 'source' / 'examples' / 'flows'
        path = pathlib.Path(tempfile.mkdtemp(dir=_HOME.name))
        for name in ('flows.py', 'taylor_green.conf'):
            shutil.copy(source / name, path)
        text = re.sub(r'(?m)^nt = .*$', 'nt = 500', (path / 'taylor_green.conf').read_text())
        (path / 'taylor_green.conf').write_text(text)
        cfg = CfgSetup(path / 'taylor_green.conf')
        msh = build_mesh(cfg)
        fdtd = FDTD(cfg, msh, quiet=True)
        fdtd.run()
        x, y = [2 * np.pi * np.arange(n) / n for n in msh.shape]
        k, nu = 2 * np.pi / (msh.dx * msh.shape[0]), cfg.tp.mu / cfg.tp.rho0
        expected = 0.1 * cfg.tp.c0 * np.exp(-2 * nu * k**2 * 500 * cfg.dt) * np.sin(x)[:, None] * np.cos(y)
        self.assertLess(abs(self.velocity(fdtd) - expected).max() / expected.max(), 0.005)


class ClassicalFlows(unittest.TestCase):
    """Examples of docs/source/examples/flows."""

    def simulate(self, name, nt=None, prepare=None, options=None):
        import runpy
        source = pathlib.Path(__file__).parent.parent / 'docs' / 'source' / 'examples' / 'flows'
        path = pathlib.Path(tempfile.mkdtemp(dir=_HOME.name))
        shutil.copy(source / 'flows.py', path)
        text = (source / f'{name}.conf').read_text()
        if nt:
            text = re.sub(r'(?m)^nt = .*$', f'nt = {nt}', text)
        for key, value in (options or {}).items():
            text = re.sub(rf'(?m)^{key} = .*\n', '', text).replace('[solver]\n', f'[solver]\n{key} = {value}\n')
        (path / f'{name}.conf').write_text(text)
        script = runpy.run_path(str(path / 'flows.py'))
        if prepare:
            prepare(script)
        return script['simulate'](path / f'{name}.conf', quiet=True)

    def test_theory(self):
        for name, nt, limit in (('poiseuille', 6000, 0.005), ('couette', 6000, 0.005), ('rayleigh', 2000, 0.005),
                                ('taylor_green', 2000, 0.002), ('lamb_oseen', 800, 0.02),
                                ('oscillating_plate', 2000, 0.003), ('womersley', 2000, 0.005), ('sod', None, 0.005),
                                ('kelvin_helmholtz', 1800, 0.04)):
            with self.subTest(name=name):
                self.assertLess(self.simulate(name, nt).error(), limit)

    def test_low_dissipation_filter(self):
        """With the default strength, boundary layers must be more accurate than with the published filter.
        The difference to the theory depends on the phase of the flow : compare its largest value over time."""
        errors = []

        def prepare(script):
            frame = script['Flow'].frame
            script['Flow'].frame = lambda flow: errors.append(flow.error()) or frame(flow)

        for name, limit in (('womersley', 0.003), ('oscillating_plate', 0.002)):
            largest = []
            for option in (False, True):
                errors.clear()
                self.simulate(name, 2000, prepare, {'selective filter n-strength': 0.4, 'selective filter low-dissipation': option})
                largest.append(max(errors))
            with self.subTest(name=name):
                self.assertGreater(len(errors), 10)
                self.assertLess(largest[1], limit)
                self.assertLess(largest[1], largest[0] / 3)

    def test_taylor_couette(self):
        """The steady flow is reached too late : start from it, and check that it remains."""
        def prepare(script):
            fields = script['TaylorCouette'].fields
            script['TaylorCouette'].fields = lambda flow, t: fields(flow, 1)

        self.assertLess(self.simulate('taylor_couette', 2000, prepare).error(), 0.003)

    def test_cavity(self):
        """The steady flow is reached too late : only check that the vortex appears, and that mass is conserved.
        The velocity of the lid is discontinuous at the corners : the flow rate is not null, but proportional to the step."""
        flow = self.simulate('cavity', 1500)
        vx, _ = flow.velocity()
        self.assertAlmostEqual(flow.reynolds, 100, delta=0.5)
        self.assertLess(vx.min(), -0.05 * flow.speed)
        self.assertAlmostEqual(np.asarray(flow.csolver.r).mean() / flow.density, 1, delta=1e-3)
        line = vx[len(vx) // 2]
        self.assertLess(abs(line.sum() - line[-1] / 2), 0.5 * flow.speed)

    def test_cylinder(self):
        """The simulation of the vortex street is too long : only check its beginning."""
        flow = self.simulate('cylinder', 400)
        self.assertAlmostEqual(flow.reynolds, 100, delta=1)
        self.assertLess(np.hypot(*flow.velocity()).max(), 2 * flow.speed)
        self.assertLess(abs(flow.velocity()[0][:, -1] / flow.speed - 1).max(), 0.01)


class Resume(unittest.TestCase):
    """A resumed simulation must give the same results as a continuous one."""

    def simulate(self, directory, nt, save, options='', solver=''):
        cfg = make_cfg('[geometry]\nshape=(96, 96)\nsteps=(1., 1.)\nbc=WWWW\n' + options +
                       f'[solver]\nnt={nt}\nns=10\nresume=True\nsave fields={save}\n{solver}'
                       '[files]\noverwrite=True\n[sources]\nS0=(100., )\nBx=(4., )\nBy=(4., )\n'
                       '[probes]\nlocations=((40, 40), )\n', directory)
        fdtd = FDTD(cfg, build_mesh(cfg), quiet=True)
        start = cfg.sol.it
        fdtd.run()
        return start, fdtd

    def probes(self, fdtd):
        import h5py
        with h5py.File(fdtd.cfg.files.data_path, 'r') as f:
            return np.array(f['probe_values'])

    def check(self, save, stop, start, options='', solver=''):
        dir1, dir2 = (tempfile.mkdtemp(dir=_HOME.name) for _ in range(2))
        self.simulate(dir1, stop, save, options, solver)
        it, resumed = self.simulate(dir1, 40, save, options, solver)
        _, ref = self.simulate(dir2, 40, save, options, solver)
        self.assertEqual(it, start)
        self.assertLess(abs(np.array(resumed.csolver.p) - np.array(ref.csolver.p)).max(), 1e-6)
        self.assertLess(abs(self.probes(resumed) - self.probes(ref)).max(), 1e-6)

    def test_resume(self):
        self.check(True, 20, 20)
        self.check(False, 20, 20)

    def test_resume_between_two_saves(self):
        self.check(True, 25, 25)
        self.check(False, 25, 25)

    def test_resume_with_wall_losses(self):
        for save, stop in ((True, 20), (False, 25)):
            self.check(save, stop, stop, solver='viscous fluxes=False\nwall losses=True\n')

    def test_resume_with_impedance(self):
        section = '[impedance]\nleft={"resistance": 412., "mass": 50., "stiffness": 1e4}\nback={"resistivity": 100., "thickness": 5.}\n'
        for save, stop in ((True, 20), (False, 25)):
            self.check(save, stop, stop, solver=f'viscous fluxes=False\nwall losses=True\n{section}')

    def test_resume_with_relaxation(self):
        for save, stop in ((True, 20), (False, 25)):
            self.check(save, stop, stop, solver='[thermophysic]\nrelaxation=True\n')

    def test_resume_with_averages(self):
        """The average goes on, and only the last memories are kept."""
        section = '[averages]\nfrequency=11.\nstart=2\n'
        for save, stop in ((True, 30), (False, 35)):
            results = []
            for numbers in ((stop, 80), (80, )):
                directory = tempfile.mkdtemp(dir=_HOME.name)
                for nt in numbers:
                    # The first part is too short for an average
                    with mock.patch('nsfds3.solver.config.Averages.check'):
                        _, fdtd = self.simulate(directory, nt, save, solver=section)
                with h5py.File(fdtd.cfg.files.data_path, 'r') as f:
                    results.append({name: f[name][...] for name in f if name.startswith('mean_')})
                    self.assertEqual([name for name in f if name.startswith('state_')], ['state_averages_it80'])
            self.assertTrue(results[0])
            self.assertEqual(list(results[0]), list(results[1]))
            for name, value in results[0].items():
                np.testing.assert_allclose(value, results[1][name], atol=1e-6)

    def test_resume_with_wall_source(self):
        self.check(True, 20, 20, options='name=single_source\n')

    def test_changes(self):
        """Options that change the results are found, and only them."""
        base = '[geometry]\nshape=(48, 40)\nsteps=(1., 1.)\nbc=WWWW\n'
        off = 'viscous fluxes=False\n'
        for old, new, expected in (
                ('', 'viscous fluxes=False', [('solver', 'viscous fluxes', True, False)]),
                ('', 'shock capture=False\nselective filter 0-strength=0.02', [('solver', 'shock capture', True, False),
                                                                               ('solver', 'selective filter 0-strength', 0.01, 0.02)]),
                ('selective filter=False', 'selective filter=False\nselective filter n-strength=0.2', []),
                ('', 'nt=200\nresume=True\ntimings=True\nsave fields=False\nvorticity=False\nnan_check=False', []),
                ('', '[thermophysic]\nhumidity=10', []),
                ('[thermophysic]\nrelaxation=True', '[thermophysic]\nrelaxation=True\nhumidity=10', [('thermophysic', 'humidity', 50., 10.)]),
                ('', '[averages]\nperiods=2', []),
                ('', '[averages]\nfrequency=11.', [('averages', 'frequency', 0., 11.)]),
                ('[sources]\nS0=1', '[sources]\nS0=(1., )', []),
                ('[sources]\nS0=1', '[sources]\nS0=(2., )', [('sources', 'S0', (1, ), (2., ))]),
                ('[sources]\nevolution=5', '[sources]\nevolution=(6., )', [('sources', 'evolution', (5., ), (6., ))]),
                ('[sources]\non=False', '[sources]\non=False\nS0=3', []),
                (off, off + '[impedance]\nleft={"resistance": 1000.}', [('impedance', 'left', None, {'resistance': 1000.})])):
            with self.subTest(new=new):
                old, new = make_cfg(f'{base}[solver]\nnt=100\n{old}\n'), make_cfg(f'{base}[solver]\nnt=100\n{new}\n'.replace('nt=100\nnt', 'nt'))
                self.assertEqual([(*c[:3], getattr(c[3], 'values', c[3])) for c in new.changes(old)], expected)
        # Results of nsfds3 1.2.1
        old, new = (make_cfg(f'{base}[solver]\nnt=100\n{text}') for text in ('', 'viscous fluxes=False\nwall losses=True\n'))
        for cfg, names in ((old, ('impedance', 'avg', 'relaxation', 'humidity')), (old.sol, ('losses', 'les', 'flt_ld'))):
            for name in names:
                delattr(cfg, name)
        self.assertEqual([c[1] for c in new.changes(old)], ['viscous fluxes', 'wall losses'])

    def test_warning_if_options_change(self):
        def run(directory, nt, solver=''):
            with contextlib.redirect_stdout(io.StringIO()) as out:
                it, _ = self.simulate(directory, nt, True, solver=solver)
            return it, ' '.join(out.getvalue().split())

        directory = tempfile.mkdtemp(dir=_HOME.name)
        self.assertNotIn('Warning', run(directory, 20)[1])
        self.assertEqual(run(directory, 30), (20, ''))
        it, out = run(directory, 40, 'shock capture=False\n')
        self.assertEqual(it, 30)
        self.assertIn('Warning : options have changed since the previous run (iteration 30). solver, shock capture: True -> False', out)
        # The options of the last part are the reference of the next one
        self.assertEqual(run(directory, 50, 'shock capture=False\n'), (40, ''))

    def test_refused_if_incompatible(self):
        """With `resume = True`, previous results are not replaced if they can not be continued, even with `overwrite = True`."""
        text = ('[general]\nquiet=True\n[files]\noverwrite=True\n[geometry]\nshape=(64, 48)\nsteps=(1., 1.)\nbc=WWWW\n'
                '[solver]\nns=10\nnt=20\nresume=True\n')
        directory = pathlib.Path(tempfile.mkdtemp(dir=_HOME.name))
        conf = directory / 'test.conf'

        def run(options=(), resume=True):
            cfg = ConfigParser()
            cfg.read_string(text)
            for section, name, value in options:
                if not cfg.has_section(section):
                    cfg.add_section(section)
                cfg.set(section, name, value)
            cfg.set('solver', 'resume', str(resume))
            with open(conf, 'w') as file:
                cfg.write(file)
            fdtd = FDTD(cfg := CfgSetup(conf), build_mesh(cfg), quiet=True)
            start = cfg.sol.it
            fdtd.run()
            return start

        run()
        results = {path: path.read_bytes() for path in (directory / 'data').iterdir()}
        self.assertEqual(len(results), 3)
        for section, name, value, expected in (
                ('solver', 'cfl', '0.4', 'solver, cfl: 0.5 -> 0.4'),
                ('solver', 'ns', '5', 'solver, ns: 10 -> 5'),
                ('geometry', 'shape', '(64, 50)', r'geometry, shape: \(64, 48\) -> \(64, 50\)'),
                ('geometry', 'bc', 'WWWA', 'geometry, bc: WWWW -> WWWA'),
                ('geometry', 'obstacles', '[((20, 20), (8, 8))]', 'geometry, obstacles: None -> '),
                ('geometry', 'immersed', '[{"circle": 5.2, "center": (30., 20.)}]', 'geometry, immersed: default -> '),
                ('thermophysic', 'T0', '30', 'thermophysic, T0: 20 -> 30'),
                ('thermophysic', 'medium', 'water', 'thermophysic, medium: air -> water'),
                ('probes', 'locations', '((5, 5), )', r'probes, locations: default -> \(\(5, 5\),\)'),
                ('flow', 'acceleration', '(1., 0.)', r'flow, acceleration: None -> \(1.0, 0.0\)')):
            with self.subTest(name=name):
                with self.assertRaisesRegex(RuntimeError, f'options have changed: .*{expected}'):
                    run([(section, name, value), ('solver', 'nt', '40')])
                self.assertEqual({path: path.read_bytes() for path in (directory / 'data').iterdir()}, results)

        # The results are still those of this simulation if their directory has moved
        shutil.move(directory, moved := pathlib.Path(tempfile.mkdtemp(dir=_HOME.name)) / 'moved')
        conf = moved / 'test.conf'
        self.assertEqual(run([('solver', 'nt', '40')]), 20)
        # A new simulation is started if it is asked for
        self.assertEqual(run([('solver', 'cfl', '0.4')], resume=False), 0)

    def test_question_if_options_change(self):
        """Without `resume = True`, changes are given with the question. Nothing is displayed if the simulation starts from scratch."""
        directory = tempfile.mkdtemp(dir=_HOME.name)
        self.simulate(directory, 20, True)
        text = ('[geometry]\nshape=(96, 96)\nsteps=(1., 1.)\nbc=WWWW\n[solver]\nnt=40\nns=10\n[files]\noverwrite=True\n[sources]\n'
                'S0=(100., )\nBx=(4., )\nBy=(4., )\nevolution=("explosion", 5.)\n[probes]\nlocations=((40, 40), )\n')
        cfg = make_cfg(text, directory)
        questions = []
        ics = CustomInitialConditions(cfg, build_mesh(cfg), ask=lambda kind, question, **kwargs: questions.append(question) or True)
        self.assertTrue(ics.has_old_fields)
        self.assertIn("sources, evolution: default -> (('explosion', 5.0),)", questions[0])
        cfg = make_cfg(text, directory)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertFalse(CustomInitialConditions(cfg, build_mesh(cfg), ask=None).has_old_fields)
        self.assertEqual(out.getvalue(), '')


class SeveralSolvers(unittest.TestCase):
    """Solvers living in the same process must not interact."""

    def solver(self, ndim, index):
        """Cartesian (index 0) or curvilinear (index 1) solver."""
        shape, bc = ((64, 48), 'WWWW') if ndim == 2 else ((28, 26, 24), 'WWWWWW')
        kwargs = dict(shape=shape, steps=(1., ) * ndim, bc=bc)

        def transform(*axes):
            bump = np.prod([np.sin(np.pi * n / (size - 1)) for n, size in zip(axes, shape)], axis=0)
            return (axes[0].copy(), axes[1] + 1.5 * bump, *[a.copy() for a in axes[2:]])

        r2 = sum((n - size // 3)**2 for n, size in zip(np.indices(shape), shape))
        cls, options = ((CartesianGrid, {}), (CurvilinearGrid, dict(curvfunc=transform)))[index]
        cfg = simple_cfg(shape, bc)
        return cFdtd(cfg, cls(**kwargs, **options), ics=Fields(p=100 * np.exp(-r2 / 16))), cfg

    def test_cartesian_and_curvilinear(self):
        for ndim in (2, 3):
            alone = []
            for index in range(2):
                solver, cfg = self.solver(ndim, index)
                advance(solver, cfg, 10)
                alone.append(acoustic_pressure(solver))

            for order in ((0, 1), (1, 0)):
                together = {index: self.solver(ndim, index) for index in order}
                for index, (solver, cfg) in together.items():
                    with self.subTest(ndim=ndim, order=order, index=index):
                        advance(solver, cfg, 10)
                        np.testing.assert_allclose(acoustic_pressure(solver), alone[index], atol=1e-8)


class SilentErrors(unittest.TestCase):
    """A mistake in the configuration must not give another simulation without any message."""

    GRID = '[geometry]\nshape=(48, 48)\nsteps=(0.01, 0.01)\nbc=WWWW\n'
    TWO = '[sources]\norigin=((12, 12), (36, 36))\nS0=(1., 2.)\n'

    def geometry(self, x, name='geo_silent.py'):
        directory = tempfile.mkdtemp(dir=_HOME.name)
        (pathlib.Path(directory) / name).write_text('import numpy as np\nfrom nsfds3.cpgrid import Obstacle\n'
            f'def boxes(shape): return [Obstacle(({x}, 18), (12, 12), env=shape)]\ndef signal(t): return {x} * np.sin(t)\n')
        return directory

    def test_evolutions_keep_their_source(self):
        src = make_cfg(self.GRID + self.TWO + 'evolution=(None, 2000.)\n').src
        self.assertEqual([[s.origin for s in x] for x in (src.ics, src.tes)], [[(12, 12)], [(36, 36)]])

    def test_evolution_given_alone(self):
        for value in ('2000.', "'signal'", "('explosion', 100.)"):
            cfg = make_cfg(f"{self.GRID}file='geo_silent.py'\n{self.TWO}evolution={value}\n", self.geometry(18))
            self.assertEqual((len(cfg.src.tes), len(cfg.src.ics)), (2, 0))

    def test_functions_not_found(self):
        for text in (self.GRID + "file='geo_silent.py'\n" + self.TWO + "evolution=('sgnal', 'signal')\n", self.GRID + "file='geo_silent.py'\nname='boxs'\n",
                     self.GRID + "file='geo_silent.py'\ncurvname='curv'\n", self.GRID + "file='absent.py'\nname='boxes'\n", self.GRID + 'name=boxs\n'):
            with self.subTest(text), self.assertRaisesRegex(ValueError, 'not found'):
                make_cfg(text, self.geometry(18))
        with self.assertRaisesRegex(ValueError, 'evolution'):
            make_cfg(self.GRID + self.TWO + 'evolution=({}, 2.)\n')

    def test_files_with_the_same_name(self):
        """The functions are those of the file of each configuration, also once saved."""
        text = self.GRID + "file='geo_silent.py'\nname='boxes'\n[files]\noverwrite=True\n[solver]\nnt=2\nns=1\n[sources]\norigin=((5, 5), )\nevolution=('signal', )\n"
        directories = [self.geometry(x) for x in (18, 20)]
        cfgs = [make_cfg(text, d) for d in directories]
        self.assertEqual([c.geo.obstacles[0].origin[0] for c in cfgs], [18, 20])
        for x, directory, cfg in zip((18, 20), directories, cfgs):
            FDTD(cfg, build_mesh(cfg), quiet=True).run()        # The first file is not the last one that has been loaded
            again = make_cfg(text, directory)
            self.assertTrue(again.has_grid_backup)
            saved, _ = misc_files.get_objects(again.files.directory, again.files.name)
            self.assertAlmostEqual(saved.src.evolution[0](np.pi / 2), x)

    def test_modified_file(self):
        directory = self.geometry(18)
        text = self.GRID + "file='geo_silent.py'\nname='boxes'\n"
        self.assertEqual(make_cfg(text, directory).geo.obstacles[0].origin[0], 18)
        path = pathlib.Path(directory) / 'geo_silent.py'
        path.write_text(path.read_text().replace('18, 18', '20, 18'))
        self.assertEqual(make_cfg(text, directory).geo.obstacles[0].origin[0], 20)

    def test_file_with_the_name_of_a_library(self):
        directory = self.geometry(18, 'json.py')
        self.assertEqual(len(make_cfg(self.GRID + "file='json.py'\nname='boxes'\n", directory).geo.obstacles), 1)
        self.assertTrue(hasattr(sys.modules.get('json', importlib.import_module('json')), 'loads'))

    def test_unknown_options(self):
        for text, message in (('[solver]\nviscous flux=False\n', 'viscous fluxes'), ('[solvers]\nnt=10\n', 'Did you mean `solver`'), ('[flow]\nabcd=1\n', 'one of')):
            with self.subTest(text), self.assertRaisesRegex(ValueError, message):
                make_cfg(self.GRID + text)
        # Options of the previous versions, or without value
        make_cfg(self.GRID + '[solver]\nmp=True\n[sources]\ntype=gaussian\n[flow]\ntype=None\n')

    def test_written_options_are_known(self):
        cfg = make_cfg(self.GRID + self.TWO + 'evolution=(None, 2000.)\n')
        path = pathlib.Path(tempfile.mkdtemp(dir=_HOME.name)) / 'written.conf'
        cfg.write(path)
        new = CfgSetup(path)
        self.assertEqual((new.src.evolution, new.src.on), ((None, 2000.), (True, True)))

    def test_load_another_file(self):
        cfg = make_cfg(self.GRID + '[solver]\ncfl=0.3\nviscous fluxes=False\n')
        other = make_cfg(self.GRID, name='other.conf')
        cfg.load(other.path / other.cfgfile)
        self.assertEqual((cfg.sol.cfl, cfg.sol.vsc), (0.5, True))

    def test_sources_off(self):
        self.assertEqual(len(make_cfg(self.GRID + self.TWO).src), 2)
        self.assertEqual(len(make_cfg(self.GRID + self.TWO + 'on=False\n').src), 0)
        with self.assertWarnsRegex(UserWarning, 'are off'):
            self.assertEqual(len(make_cfg(self.GRID + self.TWO + 'on=(True, )\n').src), 1)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            make_cfg(self.GRID + self.TWO + 'on=(True, False)\n')

    def test_source_in_an_obstacle(self):
        with self.assertWarnsRegex(UserWarning, 'in an obstacle'):
            make_cfg(self.GRID + 'obstacles=[((8, 8), (12, 12))]\n' + self.TWO)


class GridBackup(unittest.TestCase):
    """The grid of a previous run is only used if it is still the right one."""

    conf = ('[geometry]\nfile=transform_backup.py\ncurvname=transform\nshape=(64, 48)\nsteps=(1., 1.)\nbc={bc}\n'
            '[files]\noverwrite=True\n[solver]\nnt=10\nns=10\n{solver}')

    def make(self, directory, amplitude, bc='WWWW', solver=''):
        (pathlib.Path(directory) / 'transform_backup.py').write_text(
            'import numpy as np\n\ndef transform(x, y):\n'
            f'    return x.copy(), y + {amplitude} * np.sin(np.pi * x / 63)**2 * np.sin(np.pi * y / 47)\n')
        sys.modules.pop('transform_backup', None)
        sys.path[:] = [path for path in sys.path if path != str(directory)]
        sys.path.insert(0, str(directory))
        self.addCleanup(lambda: str(directory) in sys.path and sys.path.remove(str(directory)))
        importlib.invalidate_caches()
        with mock.patch.object(sys, 'dont_write_bytecode', True):
            return make_cfg(self.conf.format(bc=bc, solver=solver), directory)

    def displacement(self, msh):
        return abs(msh.yp - msh.y[None, :]).max()

    def test_transformation_changed(self):
        directory = tempfile.mkdtemp(dir=_HOME.name)
        cfg = self.make(directory, 1)
        msh = build_mesh(cfg)
        FDTD(cfg, msh, quiet=True).run()

        with mock.patch.object(CurvilinearGrid, 'from_cfg', side_effect=AssertionError('grid generated again')):
            self.assertAlmostEqual(self.displacement(build_mesh(self.make(directory, 1))), self.displacement(msh))

        cfg = self.make(directory, 3, solver='resume=True\n')
        new = build_mesh(cfg)
        self.assertAlmostEqual(self.displacement(new), 3 * self.displacement(msh))
        # Fields computed on another grid cannot be resumed
        with self.assertRaisesRegex(RuntimeError, 'options have changed: geometry, python file'):
            CustomInitialConditions(cfg, new)
        cfg.sol.resume = False
        self.assertFalse(CustomInitialConditions(cfg, new).has_old_fields)

    def test_wrong_periodic_metrics(self):
        directory = tempfile.mkdtemp(dir=_HOME.name)
        cfg = self.make(directory, 1, bc='PPWW')
        msh = build_mesh(cfg)
        del msh.periodic_metrics        # as in version 1.1.0
        FDTD(cfg, msh, quiet=True).run()
        self.assertTrue(build_mesh(self.make(directory, 1, bc='PPWW')).periodic_metrics)

    def test_wrong_domains(self):
        """Wrong grids of nsfds3 <= 1.2.0 are generated again, the others are still used."""
        directory = tempfile.mkdtemp(dir=_HOME.name)
        cfg = self.make(directory, 1)
        FDTD(cfg, build_mesh(cfg), quiet=True).run()
        for effect, calls in ((None, 0), (GridError, 1)):
            cfg = self.make(directory, 1)
            with (mock.patch.object(CurvilinearGrid, 'check_domains', side_effect=effect),
                  mock.patch.object(CurvilinearGrid, 'from_cfg', wraps=CurvilinearGrid.from_cfg) as new):
                build_mesh(cfg)
            self.assertEqual(new.call_count, calls)


class Interruptions(unittest.TestCase):
    """A simulation that has been interrupted gives the same results as a continuous one."""

    def fdtd(self, directory, nt=60, frequency=4500., extra='[averages]\nfrequency=4500.\nperiods=1\nstart=0\n', save=False):
        cfg = make_cfg('[geometry]\nshape=(64, 60)\nsteps=(0.01, 0.01)\nbc=WWWW\n'
                       f'[solver]\nnt={nt}\nns=10\nresume=True\nsave fields={save}\n'
                       f'[sources]\norigin=((20, 20), )\nS0=(1000., )\nBx=(0.04, )\nBy=(0.04, )\nevolution=({frequency}, )\n[probes]\nlocations=((30, 30), )\n{extra}', directory)
        return FDTD(cfg, build_mesh(cfg), quiet=True, overwrite=True)

    def results(self, fdtd):
        with h5py.File(fdtd.cfg.files.data_path) as file:
            return {name: file[name][()] for name in file if name.startswith(('p_it', 'mean_', 'probe_values'))} | {name: np.array(getattr(fdtd.csolver, name)) for name in ('r', 'ru', 'rv', 're')}

    def interrupt(self, fdtd, step, iteration, times=1):
        """Ctrl+C during a step of an iteration."""
        function = getattr(fdtd, step)

        def interrupted(*args, **kwargs):
            out = function(*args, **kwargs)
            if fdtd.cfg.sol.it == iteration:
                for _ in range(times):
                    os.kill(os.getpid(), signal.SIGINT)
            return out

        setattr(fdtd, step, interrupted)
        with self.assertRaises(KeyboardInterrupt), contextlib.redirect_stdout(io.StringIO()):
            fdtd.run()
        self.assertIs(signal.getsignal(signal.SIGINT), signal.default_int_handler)

    def compare(self, fdtd, expected):
        results = self.results(fdtd)
        self.assertEqual(set(results), set(expected))
        for name, value in expected.items():
            np.testing.assert_allclose(results[name], value, atol=1e-8, err_msg=name)

    def test_interruption(self):
        """Ctrl+C waits for the end of the iteration, whatever the solver is doing."""
        whole = self.fdtd(None)
        whole.run()
        expected = self.results(whole)
        self.assertTrue(any(name.startswith('mean_p_it') for name in expected))
        for iteration in (30, 33):
            for step in ('_eulerian_fluxes', '_selective_filter', '_vorticity', '_averages', '_p_update_probes'):
                with self.subTest(iteration=iteration, step=step), tempfile.TemporaryDirectory() as directory:
                    self.interrupt(self.fdtd(directory), step, iteration)
                    second = self.fdtd(directory)
                    self.assertEqual(second.cfg.sol.it, iteration)
                    second.run()
                    self.compare(second, expected)

    def test_second_interruption(self):
        """A second Ctrl+C stops the simulation at once. An incomplete iteration is never used."""
        for save, start in ((True, 20), (False, 0)):
            with self.subTest(save=save), tempfile.TemporaryDirectory() as directory:
                first = self.fdtd(directory, save=save)
                self.interrupt(first, '_eulerian_fluxes', 23, times=2)
                with h5py.File(first.cfg.files.data_path) as file:
                    self.assertEqual(file.attrs['itmax'], start)
                    self.assertNotIn('r_it23', file)

    def test_average_not_saved(self):
        """An average that could not be saved, since the disk was full, is saved when the simulation is resumed."""
        whole = self.fdtd(None)
        whole.run()
        with tempfile.TemporaryDirectory() as directory:
            first = self.fdtd(directory)
            with mock.patch.object(first, '_save_averages', side_effect=OSError(28, 'No space left on device')), self.assertRaises(OSError), contextlib.redirect_stdout(io.StringIO()):
                first.run()
            second = self.fdtd(directory)
            self.assertEqual(second.cfg.sol.it, 15)
            second.run()
            self.compare(second, self.results(whole))

    def test_source_level(self):
        """A source keeps its level if the simulation is extended before its first maximum."""
        with tempfile.TemporaryDirectory() as directory:
            first = self.fdtd(directory, nt=20, frequency=200., extra='')
            first.run()
            second = self.fdtd(directory, nt=60, frequency=200., extra='')
            alone = self.fdtd(None, nt=60, frequency=200., extra='')
            self.assertEqual(second.cfg.src.tes[0].I, first.cfg.src.tes[0].I)
            self.assertNotAlmostEqual(alone.cfg.src.tes[0].I / first.cfg.src.tes[0].I, 1, places=1)
            other = self.fdtd(directory, nt=60, frequency=300., extra='')        # This is another source
            self.assertNotEqual(other.cfg.src.tes[0].I, first.cfg.src.tes[0].I)


class LostOrBlocked(unittest.TestCase):
    """No result is lost, the configuration file is not modified, and a simulation can always be started again."""

    def cfg(self, directory=None, nt=20, ns=10, solver='', files='overwrite=True\n'):
        return make_cfg(f'# My comment\n[geometry]\nshape=(48, 40)\nsteps=(1., 1.)\nbc=WWWW\n[files]\n{files}[solver]\nnt={nt}\nns={ns}\n{solver}'
                        '[sources]\norigin=(20, 20)\nS0=100\nBx=4\nBy=4\n[probes]\nlocations=((30, 30), )\n', directory)

    def run_cfg(self, *args, **kwargs):
        cfg = self.cfg(*args, **kwargs)
        fdtd = FDTD(cfg, build_mesh(cfg), quiet=True)
        fdtd.run()
        return fdtd

    def directory(self):
        return tempfile.mkdtemp(dir=_HOME.name)

    def no_keyboard(self):
        return mock.patch('builtins.input', side_effect=EOFError), contextlib.redirect_stdout(io.StringIO())

    def test_last_iterations_are_saved(self):
        reference = self.run_cfg(nt=25, ns=5)
        for solver, views in (('', ('p', 'vx', 'wz')), ('save fields=False\n', ('p', 'vx')), ('save pressure=False\n', ('p', 'vx', 'wz'))):
            for nt, ns in ((25, 10), (25, 7), (25, 30)):
                with self.subTest(solver=solver, ns=ns):
                    fdtd = self.run_cfg(nt=nt, ns=ns, solver=solver)
                    with Hdf5Wrapper(fdtd.cfg.files.data_path) as data, Hdf5Wrapper(reference.cfg.files.data_path) as ref:
                        self.assertEqual(data.get_attr('itmax'), 25)
                        np.testing.assert_array_equal(data.get_dataset('probe_values'), ref.get_dataset('probe_values'))
                        for view in views:
                            np.testing.assert_allclose(data.get(view, 25), ref.get(view, 25), atol=1e-9)
                        self.assertTrue(list(data.get_iterator('p')))
                    with mock.patch.object(plt, 'show'):
                        MPLViewer(fdtd.cfg).show(iteration=25)
                        MPLViewer(fdtd.cfg).probes()
                    plt.close('all')

    def test_extended_simulation_has_no_other_iteration(self):
        directory = self.directory()
        self.run_cfg(directory, nt=25)
        names = []
        for fdtd in (self.run_cfg(directory, nt=40, solver='resume=True\n'), self.run_cfg(nt=40)):
            with h5py.File(fdtd.cfg.files.data_path) as file:
                names.append(set(file))
        self.assertEqual(*names)

    def test_configuration_file_is_not_modified(self):
        directory = self.directory()
        self.run_cfg(directory)
        cfg = self.cfg(directory, nt=40, solver='resume=True\n')
        path, before = cfg.path / cfg.cfgfile, (cfg.path / cfg.cfgfile).read_bytes()
        fdtd = FDTD(cfg, build_mesh(cfg), quiet=True)
        self.assertEqual(cfg.sol.it, 20)
        fdtd.run()
        self.assertEqual(path.read_bytes(), before)

    def test_damaged_files(self):
        for damage in (lambda p: p.write_bytes(p.read_bytes()[:3000]), lambda p: p.with_suffix('.cfg').unlink(), lambda p: p.with_suffix('.cfg').write_bytes(b'')):
            directory = self.directory()
            path = self.run_cfg(directory).cfg.files.data_path
            damage(path)
            before = path.read_bytes()
            with self.assertRaisesRegex(RuntimeError, 'cannot be resumed'):
                self.run_cfg(directory, solver='resume=True\n')
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(self.run_cfg(directory).cfg.sol.it, 20)

    def test_without_keyboard(self):
        keyboard, output = self.no_keyboard()
        with keyboard, output:
            directory = self.directory()
            self.run_cfg(directory)
            # Not complete
            self.assertEqual(self.run_cfg(directory, nt=40).cfg.sol.it, 40)
            self.run_cfg(directory)
            with self.assertRaisesRegex(RuntimeError, 'resume = True'):
                self.run_cfg(directory, nt=40, files='')
            with self.assertRaisesRegex(RuntimeError, 'overwrite = True'):
                self.run_cfg(directory, files='')
            # Complete: no more iterations
            self.assertEqual(self.run_cfg(directory, solver='resume=True\n').cfg.sol.it, 20)

    def test_with_keyboard(self):
        """The question is still asked if somebody can answer."""
        directory = self.directory()
        self.run_cfg(directory)
        with mock.patch('builtins.input', return_value='y'), contextlib.redirect_stdout(io.StringIO()):
            cfg = self.cfg(directory, nt=40)
            FDTD(cfg, build_mesh(cfg), quiet=True)
        self.assertEqual(cfg.sol.it, 20)

    def test_number_of_iterations(self):
        for nt, ns, message in ((20, 0, 'ns'), (20, -5, 'ns'), (-10, 10, 'nt')):
            with self.assertRaisesRegex(ValueError, message):
                self.cfg(nt=nt, ns=ns)
        cfg = self.cfg()
        for name, value in (('ns', 0), ('nt', -1)):
            with self.assertRaisesRegex(ValueError, name):
                setattr(cfg.sol, name, value)

    def test_nested_directory(self):
        self.assertTrue(self.cfg(files='directory=results/first/run\n').files.directory.is_dir())

    def test_probes_after_a_change_of_nt(self):
        directory = self.directory()
        self.run_cfg(directory)
        cfg = self.cfg(directory, nt=50)
        with mock.patch.object(plt, 'show'):
            MPLViewer(cfg).probes()
            self.assertEqual(len(plt.gca().lines[0].get_xdata()), 20)
        plt.close('all')


class OptionsAndQuestions(unittest.TestCase):

    TEXT = '[geometry]\nshape=(48, 40)\nsteps=(1., 1.)\nbc=WWWW\n[sources]\non=False\n[solver]\nnt=10\nns=10\n'

    def test_options_can_be_written_and_read(self):
        cfg = make_cfg(self.TEXT)
        path = pathlib.Path(tempfile.mkdtemp(dir=_HOME.name)) / 'written.conf'
        cfg.write(path)
        new = CfgSetup(path)
        read = new._cfg
        for section, options in OPTIONS.items():
            deduced = {name for name in options if not read.has_option(section, name)}
            self.assertLessEqual(deduced, {'size', 'frequency', 'points per wavelength', 'positions', 'duration'}, section)
        new.write(path.with_name('again.conf'))
        self.assertEqual(path.read_text(), path.with_name('again.conf').read_text())

    def test_old_version(self):
        with self.assertRaisesRegex(ValueError, 'version'):
            make_cfg('version=0.0.1\n' + self.TEXT)

    def test_questions(self):
        """Questions are asked by a function that can be replaced, or never asked. Existing results are kept."""
        cfg = make_cfg(self.TEXT)
        FDTD(cfg, build_mesh(cfg), quiet=True).run()
        content = cfg.files.data_path.read_bytes()
        asked = []

        def refuse(kind, question, **kwargs):
            asked.append(question)
            return False
        with mock.patch('builtins.input', side_effect=AssertionError):
            cfg = CfgSetup(cfg.cfgfile)
            with self.assertRaises(misc.Cancelled):
                FDTD(cfg, build_mesh(cfg), quiet=True, ask=refuse)
            self.assertEqual(len(asked), 1)
            with self.assertRaisesRegex(RuntimeError, 'overwrite = True'):
                FDTD(cfg, build_mesh(cfg), quiet=True, ask=None)
        self.assertEqual(cfg.files.data_path.read_bytes(), content)


class MinorErrors(unittest.TestCase):

    def test_view_of_a_curvilinear_grid(self):
        msh = CurvilinearGrid((48, 40), steps=(0.01, 0.01), bc='WAWW', curvfunc=lambda x, y: (2 * x + 1, y.copy()))
        with mock.patch.object(plt, 'show'):
            for buffer in (True, False):
                msh.show(buffer=buffer)
                limits = msh.domain_limits if buffer else msh.buffer_limits
                np.testing.assert_allclose(plt.gca().get_xlim(), limits[0])
                np.testing.assert_allclose(plt.gca().get_ylim(), limits[1])
        plt.close('all')

    def test_resample(self):
        from scipy.io import wavfile
        directory = pathlib.Path(tempfile.mkdtemp(dir=_HOME.name)) / 'sounds'
        directory.mkdir()
        wavfile.write(directory / 'a.b.wav', 8000, np.arange(800, dtype=np.int16))
        with contextlib.redirect_stdout(io.StringIO()):
            misc.resample(str(directory / 'a.b.wav'), 4000, write=True)
        self.assertEqual(wavfile.read(directory / 'a.b_r.wav')[0], 4000)

    def test_origin_out_of_the_grid(self):
        for origin in ((-5, 0), (0, 40)):
            with self.subTest(origin), self.assertRaisesRegex(ValueError, 'out of bounds'):
                CartesianGrid((48, 40), steps=(1., 1.), origin=origin, bc='WAWW')

    def test_silent_probe(self):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            self.assertFalse(misc_files.normalize(np.zeros(4)).any())
        self.assertEqual(misc_files.normalize(np.array([0.5, -1.]))[1], -32767)

    def test_sets_of_obstacles(self):
        boxes = [Obstacle((8, 8), (6, 6), env=(48, 48)), Obstacle((28, 28), (6, 6), env=(48, 48))]
        sets = [ObstacleSet((48, 48), 'WWWW', boxes[:n]) for n in (0, 1, 2, 2)]
        self.assertNotEqual(sets[0], sets[1])
        self.assertNotEqual(sets[2], sets[1])
        self.assertEqual(sets[2], sets[3])


class DiskFull(unittest.TestCase):

    def cfg(self, directory, save):
        return make_cfg('[geometry]\nshape=(64, 48)\nsteps=(1., 1.)\nbc=WWWW\n'
                        f'[solver]\nnt=40\nns=10\nresume=True\nsave fields={save}\n[files]\noverwrite=True\n'
                        '[sources]\norigin=(20, 20)\nS0=100\nBx=4\nBy=4\n[probes]\nlocations=((40, 30), )\n', directory)

    def run_until_full(self, cfg, *datasets, fdtd=None):
        """Raise OSError when one of the datasets is saved."""
        import h5py
        create = h5py.Group.create_dataset

        def create_dataset(group, name, *args, **kwargs):
            if name in datasets:
                raise OSError(28, 'No space left on device')
            return create(group, name, *args, **kwargs)

        fdtd = fdtd or FDTD(cfg, build_mesh(cfg), quiet=True)
        with mock.patch.object(h5py.Group, 'create_dataset', create_dataset):
            with self.assertRaises(OSError), contextlib.redirect_stdout(io.StringIO()):
                fdtd.run()

    def test_configuration_not_updated(self):
        """Files other than the data file may not be updated if the disk is full."""
        directory = tempfile.mkdtemp(dir=_HOME.name)
        cfg = self.cfg(directory, True)
        fdtd = FDTD(cfg, build_mesh(cfg), quiet=True)
        with mock.patch('nsfds3.solver.fdtd.pickle.dump', side_effect=OSError(28, 'No space left on device')):
            self.run_until_full(cfg, 'ru_it30', fdtd=fdtd)
        self.assertEqual(self.finish(directory, True)[0], 20)

    def test_saves_are_readable_during_the_simulation(self):
        """The file on the disk is complete after each save: this is what remains if the process is killed."""
        for save in (True, False):
            directory = tempfile.mkdtemp(dir=_HOME.name)
            cfg = self.cfg(directory, save)
            fdtd = FDTD(cfg, build_mesh(cfg), quiet=True)
            copy = os.path.join(directory, 'copy.hdf5')
            log, seen = fdtd._log, []

            def check():
                log()
                shutil.copy(cfg.files.data_path, copy)
                with h5py.File(copy, 'r') as file:
                    self.assertEqual({int(name[4:]) for name in file if name.startswith('p_it')},
                                     set(range(0, cfg.sol.it + 1, 10)))
                    np.testing.assert_array_equal(file[f'p_it{cfg.sol.it}'][()], fdtd.csolver.p)
                    self.assertTrue(file['probe_values'][0, cfg.sol.it - 1])
                seen.append(cfg.sol.it)
            fdtd._log = check
            fdtd.run()
            self.assertEqual(seen, [10, 20, 30, 40])

    def names(self, cfg):
        with Hdf5Wrapper(cfg.files.data_path) as data:
            return set(data.data)

    def finish(self, directory, save):
        cfg = self.cfg(directory, save)
        fdtd = FDTD(cfg, build_mesh(cfg), quiet=True)
        start = cfg.sol.it
        fdtd.run()
        return start, acoustic_pressure(fdtd.csolver), self.names(cfg)

    def test_previous_saves_are_kept(self):
        for save in (True, False):
            with self.subTest(save=save):
                directory, reference = (tempfile.mkdtemp(dir=_HOME.name) for _ in range(2))
                cfg = self.cfg(directory, save)
                self.run_until_full(cfg, 'ru_it30' if save else 'p_it30')
                names = self.names(cfg)
                for it in (0, 10, 20):
                    self.assertIn(f'p_it{it}', names)
                    self.assertEqual(f're_it{it}' in names, save)
                self.assertFalse([name for name in names if name.endswith('_it30') and name.startswith('p')])
                self.assertFalse(list(pathlib.Path(directory).rglob('*.tmp')))

                start, p, names = self.finish(directory, save)
                _, ref, ref_names = self.finish(reference, save)
                self.assertEqual(start, 20 if save else 30)
                np.testing.assert_allclose(p, ref, atol=1e-6)
                self.assertLessEqual(ref_names, names | {'p_it30'})


class FileNames(unittest.TestCase):

    def test_dots(self):
        directory = tempfile.mkdtemp(dir=_HOME.name)
        for name in ('run_0.5', 'run_0.6'):
            cfg = make_cfg('', directory, f'{name}.conf')
            self.assertEqual(cfg.files.data_path.name, f'{name}.hdf5')
            self.assertEqual(make_cfg(f'[files]\nname={name}\n', directory).files.data_path.name, f'{name}.hdf5')
            self.assertEqual(main.parse_datapath(f'{directory}/{name}').name, f'{name}.hdf5')
            cfg.files.name = f'{name}.hdf5'
            self.assertEqual(cfg.files.data_path.name, f'{name}.hdf5')
        for name in ('run', 'run.hdf5'):
            self.assertEqual(make_cfg(f'[files]\nname={name}\n', directory).files.data_path.name, 'run.hdf5')

    def test_backup(self):
        directory = tempfile.mkdtemp(dir=_HOME.name)
        cfgs = [make_cfg('[geometry]\nshape=(32, 32)\nsteps=(1., 1.)\nbc=WWWW\n[solver]\nnt=2\nns=1\n'
                         f'[files]\nname=run_0.{n}\n', directory) for n in (5, 6)]
        for cfg in cfgs:
            FDTD(cfg, build_mesh(cfg), quiet=True).run()
            self.assertTrue(cfg.has_grid_backup)
            self.assertTrue(main.has_cfg_backup(cfg.files.data_path))
        self.assertEqual(len(list(cfgs[0].files.directory.glob('*.hdf5'))), 2)


class Sources(unittest.TestCase):

    def test_time_evolution(self):
        cfg = make_cfg('[geometry]\nshape=(64, 64)\nsteps=(1., 1.)\nbc=WWWW\n[solver]\nnt=60\nns=20\n'
                       '[files]\noverwrite=True\n[sources]\norigin=((32, 32), )\nS0=(100., )\nBx=(4., )\nBy=(4., )\nevolution=(20., )\n')
        self.assertEqual(len(cfg.src.tes), 1)
        fdtd = FDTD(cfg, build_mesh(cfg), quiet=True)
        fdtd.run()
        p = acoustic_pressure(fdtd.csolver)
        self.assertTrue(np.isfinite(p).all())
        self.assertGreater(abs(p).max(), 1e-3)

    def field(self, ndim, scale=None, n=30):
        """Pressure radiated by a source with time evolution. The grid is contracted by scale."""
        shape, size = (31, ) * ndim, 'xyz'[:ndim]
        step = 0.5 if scale is None else 0.5 / scale
        cfl = 0.5 if scale is None else 0.5 * scale
        cfg = make_cfg(f'[geometry]\nshape={shape}\nsteps={(step, ) * ndim}\nbc={"WW" * ndim}\n'
                       f'[solver]\nnt=100\ncfl={cfl}\nviscous fluxes=False\n[sources]\non=True\norigin={(12, 15, 18)[:ndim]}\nS0=100.\n'
                       + ''.join(f'B{ax}=2.\n' for ax in size) + 'evolution=(100., )\n')
        args = dict(steps=(step, ) * ndim, bc='WW' * ndim)
        if scale is None:
            msh = CartesianGrid(shape, **args)
        else:
            msh = CurvilinearGrid(shape, curvfunc=lambda *x: tuple(scale * v for v in x), **args)
        solver = FDTD(cfg, msh, quiet=True).csolver
        advance(solver, cfg, n)
        return acoustic_pressure(solver)

    def test_curvilinear(self):
        """Level does not depend on the jacobian of the transformation."""
        for ndim in (2, 3):
            ref, p = self.field(ndim), self.field(ndim, scale=0.5)
            self.assertLess(abs(p - ref).max(), 1e-5 * abs(ref).max())

    def test_location(self):
        """The source must be where it is asked for, in 2d and 3d."""
        for ndim in (2, 3):
            p = self.field(ndim, n=3)
            self.assertEqual(np.unravel_index(abs(p).argmax(), p.shape), (12, 15, 18)[:ndim])
            self.assertGreater(abs(p).max(), 1)

    def test_normalization(self):
        """Level does not depend on the time step."""
        f = 50.
        for n, eps in ((10, 0.05), (20, 0.02), (33, 0.01), (50, 0.005), (200, 1e-3)):
            s = Source((0, 0), evolution=f)
            s.set_evolution(np.arange(5 * n) / f / n)
            self.assertAlmostEqual(s.I * 2 * np.pi * f, 1, delta=eps)
        # Evolutions that are maximum at t=0
        t = np.linspace(0, 1, 101)
        for func, expected in ((np.ones_like, 1), (lambda t: 1 - t, 0.5), (np.zeros_like, 1)):
            s = Source((0, 0), evolution=func)
            s.set_evolution(t)
            self.assertAlmostEqual(s.I, expected)

    def test_fd_coefficients(self):
        for value, expected in zip(fd_coefficients().values(), (1/12, -2/3, 2/3, -1/12)):
            self.assertAlmostEqual(value, expected)


class InitialConditions(unittest.TestCase):

    def test_super_gaussian(self):
        for shape, origin in (((40, 32), (12, 20)), ((24, 22, 20), (8, 12, 10))):
            for curvilinear in (False, True):
                with self.subTest(ndim=len(shape), curvilinear=curvilinear):
                    steps = (0.5, ) * len(shape)
                    func = (lambda *axes: tuple(a.copy() for a in axes)) if curvilinear else None
                    kwargs = dict(shape=shape, steps=steps, bc='WW' * len(shape))
                    msh = CurvilinearGrid(curvfunc=func, **kwargs) if curvilinear else CartesianGrid(**kwargs)
                    ics = CustomInitialConditions(simple_cfg(shape, 'WW' * len(shape), steps=steps), msh)

                    # Half of the amplitude at a distance B = 5 dx by default
                    B = 5 * 0.5
                    r2 = sum(((n - o) * 0.5)**2 for n, o in zip(np.indices(shape), origin))
                    ics.p = ics.super_gaussian(origin, S0=100)
                    ics.check()
                    np.testing.assert_allclose(ics.p, 100 * np.exp(-np.log(2) * r2 / B**2), atol=1e-9)
                    self.assertAlmostEqual(ics.super_gaussian(origin).max(), 1)

                    with self.assertRaises(ValueError):
                        ics.super_gaussian(origin[:-1])


class AnnularSource(unittest.TestCase):

    def test_radius(self):
        """The maximum of an annular source must be at a distance R of its center."""
        d, n, c, R = 0.01, 81, 40, 20
        for shape in ((n, n), (n, n, 24)):
            for curvilinear in (False, True):
                with self.subTest(ndim=len(shape), curvilinear=curvilinear):
                    origin = tuple(s // 2 for s in shape)
                    grid = CurvilinearGrid if curvilinear else CartesianGrid
                    msh = grid(shape, steps=(d, ) * len(shape), bc='WW' * len(shape))
                    ics = CustomInitialConditions(simple_cfg(shape, 'WW' * len(shape)), msh)
                    p = ics.super_gaussian(origin, k=2, Bx=5 * d, Rx=R * d)
                    p = p if p.ndim == 2 else p[:, :, origin[2]]
                    for line in (p[c:, c], p[c::-1, c], p[c, c:], p[c, c::-1]):
                        self.assertEqual(np.argmax(line), R)
                        self.assertAlmostEqual(line.max(), 1)


class NanAndResidual(unittest.TestCase):

    def test_nan_stops_simulation(self):
        for shape in ((48, 40), (24, 24, 24)):
            n = len(shape)
            cfg = make_cfg(f'[geometry]\nshape={shape}\nsteps={(1., ) * n}\nbc={"WW" * n}\n'
                           '[solver]\nnt=100\nns=25\n[files]\noverwrite=True\n[sources]\non=False\n')
            fdtd = FDTD(cfg, build_mesh(cfg), quiet=True)
            fdtd.csolver.re[(12, ) * n] = np.nan
            with self.assertRaisesRegex(Diverged, 'NaN encountered'):
                fdtd.run()
            self.assertEqual(cfg.sol.it, 10)

    def test_nan_are_not_saved(self):
        # The simulation can be resumed from the last valid fields, except without `save fields`
        for save, itmax in ((True, 25), (False, 0)):
            cfg = make_cfg('[geometry]\nshape=(48, 40)\nsteps=(1., 1.)\nbc=WWWW\n[files]\noverwrite=True\n[sources]\non=False\n'
                           f'[solver]\nnt=100\nns=25\nsave fields={save}\n')
            fdtd = FDTD(cfg, build_mesh(cfg), quiet=True)
            update = fdtd._p_update_probes

            def diverge():
                update()
                if cfg.sol.it == 42:
                    fdtd.csolver.re[12, 12] = np.nan
            fdtd._p_update_probes = diverge
            with self.assertRaises(Diverged):
                fdtd.run()
            self.assertEqual(cfg.sol.it, 50)
            with h5py.File(cfg.files.data_path, 'r') as file:
                self.assertEqual(file.attrs['itmax'], itmax)
                self.assertIn('p_it25', file)
                self.assertFalse([name for name in file if name.endswith('_it50')])
                self.assertTrue(all(np.isfinite(file[name][()]).all() for name in file if '_it' in name))

    def test_nan_check_can_be_disabled(self):
        cfg = make_cfg('[geometry]\nshape=(48, 40)\nsteps=(1., 1.)\nbc=WWWW\n[files]\noverwrite=True\n[sources]\non=False\n'
                       '[solver]\nnt=20\nns=10\nnan_check=False\n')
        fdtd = FDTD(cfg, build_mesh(cfg), quiet=True)
        fdtd.csolver.re[12, 12] = np.nan
        fdtd.run()
        self.assertEqual(cfg.sol.it, 20)

    def test_residual(self):
        for shape in ((48, 40), (24, 22, 20)):
            cfg = simple_cfg(shape, 'WW' * len(shape))
            p = np.random.default_rng(0).normal(size=shape)
            solver = cFdtd(cfg, CartesianGrid(shape, bc='WW' * len(shape)), Fields(p=p))
            for _ in range(3):
                self.assertAlmostEqual(solver.residual(), np.sqrt((acoustic_pressure(solver) ** 2).mean()), 10)


class Vorticity(unittest.TestCase):

    def test_analytical(self):
        for shape in ((60, 56), (40, 38, 36)):
            n = len(shape)
            x = np.meshgrid(*[np.arange(s) / 10 for s in shape], indexing='ij')
            fields = dict(r=np.ones(shape), ru=np.sin(x[1]), rv=np.cos(x[0]), re=np.full(shape, 2.5e5))
            expected = {'wz': -np.sin(x[0]) - np.cos(x[1])}
            if n == 3:
                fields['ru'] = fields['ru'] + x[2] ** 2
                fields['rw'] = np.sin(x[0]) * np.cos(x[1])
                expected['wx'] = -np.sin(x[0]) * np.sin(x[1])
                expected['wy'] = 2 * x[2] - np.cos(x[0]) * np.cos(x[1])
            cfg = simple_cfg(shape, 'WW' * n, steps=(0.1, ) * n)
            solver = cFdtd(cfg, CartesianGrid(shape, steps=(0.1, ) * n, bc='WW' * n), OldFields(**fields))
            solver.vrt_update()
            for name, value in expected.items():
                self.assertLess(abs(np.array(getattr(solver, name)) - value).max(), 1e-4)


    def test_curvilinear(self):
        c, s = np.cos(0.5), np.sin(0.5)
        funcs = {2: (lambda x, y: (0.5 * x, 0.5 * y), lambda x, y: (c * x - s * y, s * x + c * y)),
                 3: (lambda x, y, z: (0.5 * x, 0.7 * y, 0.9 * z),
                     lambda x, y, z: (x + 0.1 * np.sin(y), y + 0.1 * np.sin(z), z + 0.1 * np.sin(x)))}
        for shape in ((60, 56), (40, 38, 36)):
            n = len(shape)
            for func in funcs[n]:
                msh = CurvilinearGrid(shape, steps=(0.1, ) * n, bc='WW' * n, curvfunc=func)
                x = msh.paxis
                fields = dict(r=np.ones(shape), ru=np.sin(x[1]), rv=np.cos(x[0]), re=np.full(shape, 2.5e5))
                expected = {'wz': -np.sin(x[0]) - np.cos(x[1])}
                if n == 3:
                    fields['ru'] = fields['ru'] + x[2] ** 2
                    fields['rw'] = np.sin(x[0]) * np.cos(x[1])
                    expected['wx'] = -np.sin(x[0]) * np.sin(x[1])
                    expected['wy'] = 2 * x[2] - np.cos(x[0]) * np.cos(x[1])
                solver = cFdtd(simple_cfg(shape, 'WW' * n, steps=(0.1, ) * n), msh, OldFields(**fields))
                solver.vrt_update()
                for name, value in expected.items():
                    self.assertLess(abs(np.array(getattr(solver, name)) - value).max(), 1e-4)


class Filters(unittest.TestCase):

    def check(self, func):
        """Filtering a 2d/3d array must be the same as filtering each of its lines."""
        for shape in ((24, 40), (40, 24), (20, 24, 28)):
            u = np.random.default_rng(0).normal(size=shape)
            for axis in range(len(shape)):
                lines = np.moveaxis(u, axis, 0)
                ref = np.array(func(np.ascontiguousarray(lines.reshape(shape[axis], -1)), axis=0))
                for threads in (1, 2):
                    out = np.moveaxis(np.array(func(u.copy(), axis=axis, threads=threads)), axis, 0)
                    self.assertLess(abs(out - ref.reshape(lines.shape)).max(), 1e-12)
            with self.assertRaises(ValueError):
                func(u, axis=len(shape))

    def test_sfilter(self):
        self.check(lambda u, **kwargs: sfilter(u, copy=True, **kwargs))

    def test_laplacian(self):
        self.check(laplacian)

    def test_import(self):
        """libfds.filters must not depend on symbols of libfds.cfdtd."""
        subprocess.run([sys.executable, '-c', 'import libfds.filters'], check=True, capture_output=True)


class Kernels(unittest.TestCase):

    def test_threads(self):
        """Finite difference kernels must not depend on the number of threads."""
        lib, uint, pointer = ctypes.CDLL(cfdtd.__file__), ctypes.c_uint, ctypes.POINTER(ctypes.c_double)
        rng, odn = np.random.default_rng(0), np.full(30, 1.3)
        for ndim, kind, axis, scheme, step in itertools.product('23', ('', 'sub_', 'add_', 'cpy_'), 'xyz', 'cpm', 'sv'):
            name = f'd{ndim}{kind}{axis}{scheme}_{step}'
            if not hasattr(lib, name):
                continue
            shape = (24, 26, 28)[:int(ndim)]
            v, init = rng.normal(size=shape), rng.normal(size=shape)
            limits = []
            for ax, n in zip('xyz', shape):
                limits += {'c': [5, n - 6], 'p': [0, 4], 'm': [n - 5, n - 1]}[scheme] if ax == axis else [0, n - 1]
            out = []
            for threads in (1, 2):
                dv = init.copy()
                arrays = [dv, v] + ([init] if kind == 'cpy_' else [])
                getattr(lib, name)(*[a.ctypes.data_as(pointer) for a in arrays],
                                   ctypes.c_double(1.3) if step == 's' else odn.ctypes.data_as(pointer),
                                   *[uint(n) for n in shape[1:]], *[uint(n) for n in limits], uint(threads))
                out.append(dv)
            with self.subTest(name=name):
                self.assertGreater(abs(out[0] - init).max(), 0)
                self.assertLess(abs(out[0] - out[1]).max(), 1e-12)


class Pressure(unittest.TestCase):

    def test_pressure_not_saved(self):
        for shape in ((48, 40), (24, 22, 20)):
            n = len(shape)
            out = []
            for save in (True, False):
                cfg = make_cfg(f'[geometry]\nshape={shape}\nsteps={(1., ) * n}\nbc={"WW" * n}\n'
                               f'[solver]\nnt=20\nsave pressure={save}\n[files]\noverwrite=True\n'
                               '[sources]\nS0=(100., )\nBx=(3., )\nBy=(3., )\nBz=(3., )\n')
                FDTD(cfg, build_mesh(cfg), quiet=True).run()
                with Hdf5Wrapper(cfg.files.data_path) as data:
                    out.append(data.get('p', 20))
            self.assertGreater(abs(out[0]).max(), 1)
            self.assertLess(abs(out[0] - out[1]).max(), 1e-6)


class Configuration(unittest.TestCase):

    def test_write(self):
        """A configuration must be the same after having been written then read."""
        text = ('[geometry]\nshape=(64, 48)\nsteps=(1., 1.)\nbc=AAWW\nbz filter order=7\n'
                '[solver]\nsave pressure=False\n[thermophysic]\nnorm=True\nrho0=2.\n'
                "[sources]\norigin=((32, 24), (20, 24))\non=(True, True)\nS0=(1., 2.)\nevolution=(14., 'evolution_sine')\n")
        cfg = make_cfg(text)
        cfg.write(cfg.path / 'copy.conf')
        copy = CfgSetup(cfg.path / 'copy.conf')
        for c in (cfg, copy):
            self.assertEqual(c.geo.bz_filter_order, 7)
            self.assertFalse(c.sol.save_p)
            self.assertEqual(c.tp._rho0, 2)
            self.assertEqual(c.src.evolution[0], 14)
            self.assertEqual(c.src.evolution[1].__name__, 'evolution_sine')

    def test_geometry_file(self):
        """Geometry file is relative to the configuration file, not to the current directory."""
        directory = pathlib.Path(tempfile.mkdtemp(dir=_HOME.name))
        (directory / 'nsfds3_test_geometry.py').write_text(
            'from nsfds3.cpgrid import Obstacle\n'
            'def square(shape):\n    return [Obstacle((20, 20), (12, 12), env=shape, bc="WWWW")]\n')
        cfg = make_cfg("[geometry]\nshape=(64, 64)\nsteps=(1., 1.)\nbc=WWWW\n"
                       "file='nsfds3_test_geometry.py'\nname=square\n", directory)
        self.assertEqual(len(cfg.geo.obstacles), 1)

    def test_geometry_file_without_quotes(self):
        root = pathlib.Path(tempfile.mkdtemp(dir=_HOME.name))
        (root / 'conf').mkdir()
        (root / 'nsfds3_test_unquoted.py').write_text(
            'from nsfds3.cpgrid import Obstacle\n'
            'def square(shape):\n    return [Obstacle((20, 20), (12, 12), env=shape, bc="WWWW")]\n')
        for path in ('../nsfds3_test_unquoted.py', root / 'nsfds3_test_unquoted.py', "'../nsfds3_test_unquoted.py'"):
            with self.subTest(path=str(path)):
                cfg = make_cfg("[geometry]\nshape=(64, 64)\nsteps=(1., 1.)\nbc=WWWW\n"
                               f"file={path}\nname=square\n", root / 'conf')
                self.assertEqual(len(cfg.geo.obstacles), 1)
        with self.assertRaises(SyntaxError):       # Typing errors must not be hidden
            make_cfg('[geometry]\nshape=(64, 64\nsteps=(1., 1.)\nbc=WWWW\n')

    def test_examples(self):
        """Examples of the documentation must be up to date."""
        path = pathlib.Path(__file__).absolute().parent.parent / 'docs' / 'source' / 'examples'
        for name, sources, wall in (('base_2d', 1, 0), ('curvi_2d', 1, 0), ('base_3d', 1, 0), ('wall_source', 0, 1)):
            with self.subTest(name=name):
                directory = tempfile.mkdtemp(dir=_HOME.name)
                text = (path / f'{name}.conf').read_text()
                cfg = make_cfg(text.replace('[general]\n', '').replace('quiet = False', ''), directory)
                known = pathlib.Path(directory) / 'known.conf'
                cfg.write(known)
                keys = ConfigParser(allow_no_value=True)
                keys.read(known)
                example = ConfigParser(allow_no_value=True)
                example.read(path / f'{name}.conf')
                for section in example.sections():
                    self.assertLessEqual(set(example[section]), set(keys[section]))
                self.assertEqual(len(cfg.src.ics), sources)
                self.assertEqual(len(cfg.geo.obstacles), 1)
                self.assertEqual(sum(f.bc == 'V' for o in cfg.geo.obstacles for f in o.faces), wall)
                self.assertEqual(bool(cfg.geo.curvfunc), name == 'curvi_2d')

    def test_sources(self):
        self.assertEqual(Source((1, 2, 3), Bx=1, By=2, Bz=3).Bz, 3)


class Gas(unittest.TestCase):

    def test_comparison(self):
        self.assertNotEqual(Air(rho0=1.2), Air(rho0=1.3))
        self.assertEqual(Air(rho0=1.2), Air(rho0=1.2))

    def test_norm(self):
        """Normalized results must be the same as those given by the dimensional problem."""
        shape, h, out = (48, 40), 1e-6, []
        x, y = np.meshgrid(*[np.arange(n) - n // 2 for n in shape], indexing='ij')
        p = 1e3 * np.exp(-(x ** 2 + y ** 2) / 10)
        for norm in (False, True):
            cfg = make_cfg(f'[geometry]\nshape={shape}\nsteps=({h}, {h})\nbc=WWWW\n[thermophysic]\nnorm={norm}\n'
                           '[solver]\nnt=100\nshock capture=False\n[sources]\non=False\n')
            scale = cfg.tp._rho0 * cfg.tp._c0 ** 2 if norm else 1.
            self.assertAlmostEqual(cfg.tp.p0 / (cfg.tp.rho0 * cfg.tp.R), cfg.tp.T0)
            self.assertAlmostEqual(cfg.tp.prandtl, Air().prandtl)
            solver = cFdtd(cfg, CartesianGrid(shape, steps=(h, h), bc='WWWW'), Fields(p=p / scale))
            advance(solver, cfg, 60)
            out.append(acoustic_pressure(solver) * scale)
        self.assertLess(abs(out[0] - out[1]).max(), 1e-6 * abs(out[0]).max())


class CommandLine(unittest.TestCase):

    def run_main(self, *args):
        """Run command, and return the configuration used."""
        used = []
        with mock.patch('sys.argv', ['nsfds3', *args]), \
             mock.patch.object(main, 'build_mesh'), \
             mock.patch.object(main, 'solve', lambda args, cfg, msh: used.extend((args, cfg))), \
             mock.patch.object(main, 'show', lambda args, cfg, msh: used.extend((args, cfg))):
            main.main()
        return used

    def test_options(self):
        cfgfile = make_cfg('[geometry]\nforce=True\nshape=(48, 48)\nsteps=(1., 1.)\nbc=WWWW\n').cfgfile
        directory = tempfile.mkdtemp(dir=_HOME.name)
        _, cfg = self.run_main('solve', '-c', str(cfgfile))
        self.assertTrue(cfg.quiet and cfg.geo.force)
        self.assertFalse(cfg.sol.timings)
        _, cfg = self.run_main('solve', '-c', str(cfgfile), '-t', '-n', '70', '-d', f'{directory}/other.hdf5')
        self.assertTrue(cfg.sol.timings)
        self.assertEqual(cfg.sol.nt, 70)
        self.assertEqual(str(cfg.files.data_path), f'{directory}/other.hdf5')

    def test_last(self):
        cfgfile = make_cfg('[geometry]\nshape=(48, 48)\nsteps=(1., 1.)\nbc=WWWW\n').cfgfile
        self.assertEqual(self.run_main('solve')[1].cfgfile, cfgfile)
        current = os.getcwd()
        try:
            os.chdir(tempfile.mkdtemp(dir=_HOME.name))    # Default configuration creates ./data
            self.assertNotEqual(self.run_main('solve', '-l', '-q')[1].cfgfile, cfgfile)
        finally:
            os.chdir(current)

    def test_from_cfg(self):
        cfg = make_cfg('[geometry]\nshape=(48, 48)\nsteps=(1., 1.)\nbc=WWWW\n[solver]\nnt=10\n[files]\noverwrite=True\n')
        for arg in (cfg, cfg.cfgfile, str(cfg.cfgfile)):
            self.assertEqual(FDTD.from_cfg(arg).msh.shape, (48, 48))

    def test_show(self):
        cfg = make_cfg('[geometry]\nshape=(48, 48)\nsteps=(1., 1.)\nbc=WWWW\n[solver]\nnt=10\n[files]\noverwrite=True\n')
        FDTD(cfg, build_mesh(cfg), quiet=True).run()
        make_cfg('')
        args, used = self.run_main('show', 'frame', 'vy', '-d', str(cfg.files.data_path))
        self.assertEqual(args.view, 'vy')
        self.assertEqual(used.geo.shape, (48, 48))
        args, used = self.run_main('show', '-c', str(cfg.cfgfile), 'frame')
        self.assertEqual(used.cfgfile, cfg.cfgfile)
        with self.assertRaises(SystemExit):
            self.run_main('show', 'frame', '-d', str(cfg.files.directory / 'missing.hdf5'))


class Graphics(unittest.TestCase):
    """Views, probes and movies."""

    @classmethod
    def setUpClass(cls):
        cls.cases = []
        for shape, prb in (((60, 50), (12, 30)), ((40, 36, 32), (12, 30, 20))):
            cfg = make_cfg(f'[geometry]\nshape={shape}\nsteps={(1., ) * len(shape)}\nbc={"WW" * len(shape)}\n'
                           f'[solver]\nnt=20\nns=10\nvorticity=True\n[probes]\nlocations=({prb}, )\n'
                           f'[sources]\non=(True, )\norigin=({(20, ) * len(shape)}, )\nS0=(1e3, )\n')
            msh = build_mesh(cfg)
            FDTD(cfg, msh, quiet=True).run()
            cls.cases.append((cfg, msh))

    def tearDown(self):
        plt.close('all')

    def test_show_domains(self):
        with mock.patch.object(go.Figure, 'show') as show:
            for _, msh in self.cases:
                msh._computation_domains.show(domains=True)
        show.assert_called_once()
        self.cases[0][1].show(domains=True)

    def test_colors_of_fields_that_do_not_change_sign(self):
        for cfg, _ in self.cases:
            for view in ('p', 'rho', 'e'):
                with self.subTest(ndim=len(cfg.geo.shape), view=view), MPLViewer(cfg) as viewer:
                    viewer.show(view=view, iteration=20)
                    fig = plt.gcf()
                    image = [c for ax in fig.axes for c in (*ax.images, *ax.collections) if c.get_array() is not None][0]
                    colors = np.asarray(image.norm(image.get_array()))
                    self.assertGreater(np.ptp(colors), 0.2)
                    self.assertAlmostEqual(float(np.median(colors)), 0.5, delta=0.2)

    def test_nans_2d(self):
        cfg, msh = self.cases[0]
        nans = [(55, 10), (3, 45)]
        with MPLViewer(cfg) as viewer:
            var = viewer.data.get(view='p', iteration=20)
            for ix, iy in nans:
                var[iy, ix] = np.nan
            with mock.patch.object(viewer.data, 'get', return_value=var):
                for decimate in (None, (2, 1)):
                    viewer.show(nans=True, probes=False, decimate=decimate)
                    points = [line.get_xydata() for line in plt.gcf().axes[0].lines if line.get_marker() == '.']
                    self.assertEqual(len(points), 1)
                    self.assertEqual({tuple(p) for p in points[0]}, {(msh.x[ix], msh.y[iy]) for ix, iy in nans})

    def test_probe_labels(self):
        for (cfg, _), label in zip(self.cases, ('@(12, 30)', '@(12, 30, 20)')):
            with MPLViewer(cfg) as viewer:
                viewer.probes()
                self.assertEqual(plt.gca().get_legend().get_texts()[0].get_text(), label)
                viewer.spectrogram()

    @unittest.skipUnless(shutil.which('ffmpeg'), 'ffmpeg is needed')
    def test_movie(self):
        for cfg, _ in self.cases:
            for view in ('p', 'rho', 'wz'):
                with self.subTest(ndim=len(cfg.geo.shape), view=view), MPLViewer(cfg) as viewer:
                    viewer.movie(view=view, dpi=40)
                    self.assertGreater((cfg.files.directory / f'test_{view}.mkv').stat().st_size, 1000)

    @unittest.skipUnless(shutil.which('ffmpeg'), 'ffmpeg is needed')
    def test_movie_only_reads_its_planes(self):
        from nsfds3.graphics.graphics import _get_norm
        from nsfds3.utils.data import Planes
        cfg, _ = self.cases[1]
        where = [5, 0, 3]
        with MPLViewer(cfg) as viewer:
            data = viewer.data
            for view in ('p', 'rho', 'e', 'vx', 'vz', 'wx'):
                full = Planes.cut(data.get(view=view, iteration=20), where)
                for plane, expected in zip(data.get(view=view, iteration=20, planes=where), full):
                    np.testing.assert_array_equal(plane, expected)
                self.assertEqual(data.reference(view=view, ref=20, planes=where), (full.values.min(), full.values.max()))
            with mock.patch.object(data, '_get', wraps=data._get) as read:
                viewer.movie(view='p', dpi=40, slices=where)
            self.assertTrue(read.call_args_list)
            self.assertTrue(all(len(call.args) == 3 for call in read.call_args_list))
            # Complete fields are still accepted
            _, images = viewer._frame(data.get(view='p', iteration=20), _get_norm(data.get(view='p', iteration=20), -1, 1), slices=where)
            np.testing.assert_array_equal(np.asarray(images[2].get_array()).ravel(), data.get(view='p', iteration=20)[5, :-1, :-1].ravel())

    def test_slices_from_the_command_line(self):
        from nsfds3 import main
        cfg, msh = self.cases[1]
        for command, method in (('show', 'show'), ('make', 'movie')):
            for given, expected in ((['-s', '5', '0', '3'], [5, 0, 3]), ([], None)):
                with self.subTest(command=command, given=given), \
                        mock.patch('sys.argv', ['nsfds3', command, 'frame' if command == 'show' else 'movie', 'p', *given]):
                    args = main.parse_args()
                    with mock.patch.object(MPLViewer, method) as plot:
                        getattr(main, command)(args, cfg, msh)
                    self.assertEqual(plot.call_args.kwargs['slices'], expected)
        with MPLViewer(cfg) as viewer:
            viewer.show(view='p', iteration=20, slices=[5, 0, 3])
            self.assertEqual((viewer.i_zy, viewer.i_xz, viewer.i_xy), (5, 0, 3))



class StratifiedAtmosphere(unittest.TestCase):
    """Section `[atmosphere]`: gravity, profiles, propagation over long distances."""

    PROFILES = 'gravity=9.81\ncelerity=((0., 340.), (12000., 300.), (30000., 330.), (60000., 290.))\n'
    WIND = 'wind=((0., 0.), (15000., 20.), (30000., -10.), (60000., 40.))\n'

    def fdtd(self, shape=(60, 80), steps=None, bc=None, atmosphere=PROFILES, geometry='', solver='', sources='on=False\n',
             nt=100, ns=None, probes='', directory=None, run=True):
        ndim = len(shape)
        origin = tuple([s // 2 for s in shape[:-1]] + [0])
        cfg = make_cfg(f'[geometry]\nshape={shape}\nsteps={steps or (500., ) * ndim}\norigin={origin}\nbc={bc or "PP" * (ndim - 1) + "WA"}\n'
                       f'bz grid points=15\n{geometry}[atmosphere]\n{atmosphere}[solver]\nnt={nt}\nns={ns or nt}\nvorticity=False\n{solver}'
                       f'[sources]\n{sources}[probes]\n{probes}', directory)
        solver = FDTD(cfg, build_mesh(cfg), quiet=True, overwrite=True)
        if run:
            solver.run()
        return solver

    def pressure(self, solver):
        return np.asarray(solver.csolver.p) - solver.atmosphere.static

    def test_viscosity_warning_in_quiet_mode(self):
        for step, expected in ((500., False), (2500., True)):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.fdtd(steps=(step, step), run=False)
            with self.subTest(step=step):
                self.assertEqual('viscosity of the upper atmosphere' in out.getvalue(), expected)

    def test_hydrostatic(self):
        """Isothermal atmosphere: the pressure decreases exponentially with the scale height."""
        fdtd = self.fdtd(atmosphere='gravity=9.81\n', bc='PPWW', run=False)
        tp, z = fdtd.cfg.tp, fdtd.msh.axis[-1]
        expected = tp.p0 * np.exp(-tp.gamma * 9.81 * z / tp.c0**2)
        np.testing.assert_allclose(fdtd.atmosphere.base['p'], expected, rtol=1e-12)
        np.testing.assert_allclose(fdtd.atmosphere.static, expected, rtol=1e-12)

    def test_interpolation(self):
        """Cubic splines, with or without their second derivatives, on arrays of any shape."""
        z = np.linspace(0, 3, 24).reshape(4, 6)
        cubic = [(x, x**3 - 2 * x, 6 * x) for x in (0., 1., 2.5, 3.)]
        np.testing.assert_allclose(interpolate(cubic, z), z**3 - 2 * z, atol=1e-12)
        np.testing.assert_allclose(interpolate([(0, 1.), (1, 3.), (3, 7.)], z), 1 + 2 * z, atol=1e-12)
        np.testing.assert_allclose(interpolate([(0, 1.), (1, 3.)], [-5, 9]), [1, 3])

    def test_steady(self):
        """Nothing must happen without sources, in spite of gravity, wind, viscosity, and stretched grids."""
        for shape in ((40, 100), (24, 22, 80)):
            wind = self.WIND + ('crosswind=((0., 0.), (20000., 15.), (60000., -5.))\n' if len(shape) == 3 else '')
            for bc in ('PP' * (len(shape) - 1) + 'WA', 'AA' * (len(shape) - 1) + 'WA'):
                with self.subTest(shape=shape, bc=bc):
                    if 'AA' in bc:
                        shape = tuple(max(s, 60) for s in shape)
                    fdtd = self.fdtd(shape, bc=bc, atmosphere=self.PROFILES + wind, geometry=f'stretch={{"{"back" if len(shape) == 2 else "top"}": (30, 0.02)}}\n', nt=300)
                    self.assertEqual(fdtd.msh.axis[-1][30], 30 * 500)
                    relative = abs(self.pressure(fdtd) / fdtd.atmosphere.static).max()
                    self.assertLess(relative, 1e-10)
                    self.assertLess(abs(np.asarray(fdtd.csolver.rv if len(shape) == 2 else fdtd.csolver.rw)).max(), 1e-8)

    def test_uniform(self):
        """Without gravity and with a uniform celerity, the solution must be that of the usual solver."""
        for shape in ((70, 60), (45, 42, 40)):
            out = []
            for atmosphere in ('', 'celerity=((0., 340.), )\nshock strength=0.\n'):
                fdtd = self.fdtd(shape, atmosphere=atmosphere, bc='W' * (2 * len(shape)), nt=80, solver='shock capture=False\nviscous fluxes=False\n', run=False)
                if not atmosphere:
                    c0 = fdtd.cfg.tp.c0
                atmosphere = atmosphere.replace('340.', repr(float(c0)))
                source = f'on=True\ntype=pulse\norigin=({", ".join(str(s // 2) for s in shape)}, )\nS0=10.\nBx=1500.\nBy=1500.\nBz=1500.\n'
                fdtd = self.fdtd(shape, atmosphere=atmosphere, bc='W' * (2 * len(shape)), nt=80, sources=source,
                                 solver='shock capture=False\nviscous fluxes=False\n')
                out.append(self.pressure(fdtd) if fdtd.atmosphere else np.asarray(fdtd.csolver.p) - fdtd.cfg.tp.p0)
            with self.subTest(shape=shape):
                self.assertGreater(abs(out[0]).max(), 0.1)
                self.assertLess(abs(out[1] - out[0]).max(), 2e-3 * abs(out[0]).max())

    def test_vertical_wave(self):
        """Pulse that goes up in an isothermal atmosphere: w sqrt(rho) is the solution of the equation of Klein-Gordon."""
        for shape in ((24, 400), (16, 16, 400)):
            solver = self.fdtd(shape, steps=(100., ) * len(shape), nt=500, atmosphere='gravity=9.81\n',
                               solver='shock capture=False\nviscous fluxes=False\n', run=False)
            z, base, tp = solver.msh.axis[-1], solver.atmosphere.base, solver.cfg.tp
            r, c = base['r'], base['c'][0]
            p = 0.1 * np.exp(-((z - 8000) / 700)**2)
            w = p / (r * c)
            fields = solver.csolver
            momentum = np.asarray(fields.rv if len(shape) == 2 else fields.rw)
            np.asarray(fields.r)[...] += p / c**2
            momentum[...] = np.asarray(fields.r) * w
            np.asarray(fields.re)[...] = (solver.atmosphere.static + p) / (tp.gamma - 1) + np.asarray(fields.r) * w**2 / 2
            solver.run()

            # Modes of the exact solution: omega^2 = (c k)^2 + (gamma g / 2 c)^2
            k = 2 * np.pi * np.fft.fftfreq(4 * len(z), 100)
            omega = np.sqrt((c * k)**2 + (tp.gamma * 9.81 / (2 * c))**2)
            acceleration = -(p * -2 * (z - 8000) / 700**2 + p / c**2 * 9.81) / r
            f, df = (np.fft.fft(v * np.sqrt(r), 4 * len(z)) for v in (w, acceleration))
            t = solver.cfg.sol.nt * solver.cfg.dt
            expected = np.fft.ifft(f * np.cos(omega * t) + df * np.sin(omega * t) / omega).real[:len(z)]
            result = (momentum / np.asarray(fields.r))[(5, ) * (len(shape) - 1)] * np.sqrt(r)
            with self.subTest(shape=shape):
                self.assertGreater(z[expected.argmax()], 28000)
                above = np.s_[180:-20]      # Not reached by what is reflected by the ground
                self.assertLess(abs(result - expected)[above].max(), 2e-3 * expected.max())

    def test_sensor_amplitude(self):
        """Shock capture depends on the shape of the wave: the solution of a weak wave is proportional to its amplitude."""
        out = []
        for amplitude in (1e-3, 1e-1):
            source = f'on=True\ntype=pulse\norigin=(30, 20)\nS0={amplitude}\nBx=1500.\nBy=1500.\nBz=1500.\n'
            out.append(self.pressure(self.fdtd(sources=source, nt=60)) / amplitude)
        self.assertLess(abs(out[1] - out[0]).max(), 1e-3 * abs(out[0]).max())

    def test_explosion(self):
        """Pressure at the center of an explosion on the ground, against the solution of the linear wave equation in 2d."""
        b, w, h, strength = 600., 2 * np.pi * 0.1, 200., 0.1
        source = (f'on=True\ntype=gaussian\norigin=(60, 0)\nS0={strength * 0.4 * 4 / (3 * w)}\nBx={b}\nBy={b}\n'
                  'evolution=(("explosion", 0.1), )\n')
        out = []
        for option in ('True', 'False'):
            fdtd = self.fdtd((121, 61), steps=(h, h), bc='AAWA', atmosphere=f'celerity=((0., 340.), )\nmass source={option}\n', sources=source,
                             probes='locations=((60, 0), )\n', nt=22, solver='viscous fluxes=False\n')
            out.append(np.asarray(fdtd.probes[0]).max())

        # Hankel transform of the source, and response of each wavenumber
        t = np.linspace(0, 6, 600)
        k = np.linspace(1e-9, 14 / b, 1500)[:, None]
        rate = np.sin(w * t) * (1 - np.cos(2 * w * t)) * t[1]
        response = np.cos(340 * k * t) * np.cumsum(rate * np.cos(340 * k * t), axis=1) + np.sin(340 * k * t) * np.cumsum(rate * np.sin(340 * k * t), axis=1)
        gaussian = np.pi * b**2 / np.log(2) * np.exp(-(k * b)**2 / (4 * np.log(2)))
        expected = (0.4 * strength * response * gaussian * k / (2 * np.pi)).sum(axis=0).max() * k[1, 0]
        np.testing.assert_allclose(out, expected, rtol=0.02)

    def test_window(self):
        """A domain that follows the wave must give the solution of a fixed and wider domain."""
        source = 'on=True\ntype=gaussian\norigin=(40, 0)\nS0=100.\nBx=1500.\nBy=1500.\nBz=1500.\nevolution=(("explosion", 0.1), )\n'
        probes = 'locations=((90, 0), (110, 10))\n'
        text = self.PROFILES + self.WIND.replace('0., 0.', '0., 5.')
        wide = self.fdtd((260, 60), bc='AAWA', atmosphere=text, sources=source, probes=probes, nt=320)
        moving = self.fdtd((120, 60), bc='AAWA', atmosphere=text + 'window velocity=330.\nwindow start=30.\n', sources=source, probes=probes, nt=320)
        shift = moving.atmosphere.shift
        self.assertGreater(shift, 40)
        a, b = self.pressure(wide)[shift:shift + 120], self.pressure(moving)
        self.assertLess(abs(a - b)[72:-20, :40].max(), 1e-3 * abs(a).max())

    def test_resume(self):
        """A simulation in two parts must be the same as in one part."""
        source = 'on=True\ntype=gaussian\norigin=(30, 0)\nS0=100.\nBx=1500.\nBy=1500.\nBz=1500.\nevolution=(("explosion", 0.2), )\n'
        text = self.PROFILES + 'window velocity=330.\nwindow start=10.\n'
        args = dict(shape=(100, 60), bc='AAWA', atmosphere=text, sources=source)
        whole = self.fdtd(nt=120, ns=60, **args)
        directory = tempfile.mkdtemp(dir=_HOME.name)
        self.fdtd(nt=60, ns=60, directory=directory, solver='resume=True\n', **args)
        second = self.fdtd(nt=120, ns=60, directory=directory, solver='resume=True\n', **args)
        self.assertEqual(second.atmosphere.shift, whole.atmosphere.shift)
        np.testing.assert_allclose(self.pressure(second), self.pressure(whole), atol=1e-7)

    def test_saved(self):
        """Files contain the acoustic pressure, and what is needed to normalise it."""
        source = 'on=True\ntype=pulse\norigin=(30, 20)\nS0=10.\nBx=1500.\nBy=1500.\nBz=1500.\n'
        fdtd = self.fdtd(sources=source, nt=40, probes='locations=((30, 0), )\n')
        with Hdf5Wrapper(fdtd.cfg.files.data_path) as data:
            np.testing.assert_allclose(data.get(view='p', iteration=40).T, self.pressure(fdtd), atol=1e-7)
            np.testing.assert_allclose(data.get(view='phi', iteration=40).T, self.pressure(fdtd) / np.sqrt(fdtd.atmosphere.base['r']), atol=1e-6)

    def test_configuration(self):
        fdtd = self.fdtd(atmosphere=self.PROFILES + self.WIND, run=False)
        cfg = fdtd.cfg
        file = pathlib.Path(tempfile.mkdtemp(dir=_HOME.name)) / 'copy.conf'
        cfg.write(file)
        self.assertEqual(CfgSetup(file).atmosphere, cfg.atmosphere)
        for wrong in ('celerity=((0., 340.), (0., 300.))\n', 'celerity="missing.dat"\n', 'window velocity=300.\n', 'gravity=9.81\nshock strength=2.\n'):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                self.fdtd(atmosphere=wrong, run=False)


class ImmersedObstacles(unittest.TestCase):
    """Option `immersed`: rigid obstacles that do not coincide with the grid."""

    CIRCLE = "immersed=[{'circle': 0.1653, 'center': (0.0023, 0.0041)}]\n"

    def fdtd(self, immersed=CIRCLE, shape=(100, 90), bc='WWWW', geometry='', solver='', sources='on=False\n', nt=200, ns=None, directory=None, extra='', run=True, resume=False):
        cfg = make_cfg(f'[geometry]\nshape={shape}\nsteps=(0.01, 0.01)\norigin={tuple(s // 2 for s in shape)}\nbc={bc}\nbz grid points=30\nbz stretch factor=1\n{immersed}{geometry}'
                       f'[solver]\nnt={nt}\nns={ns or nt}\nviscous fluxes=False\nresume={resume}\n{solver}[sources]\n{sources}{extra}', directory)
        fdtd = FDTD(cfg, build_mesh(cfg), quiet=True, overwrite=True)
        if run:
            fdtd.run()
        return fdtd

    def test_exact_solution(self):
        """Harmonic source close to a cylinder, against the series of Bessel and Hankel functions."""
        steps, waves = 22, {}
        source = "origin=((68, 119), )\nS0=(1., )\nBx=(0.026, )\nBy=(0.026, )\nevolution=(1560.14, )\n"
        for immersed in ('', self.CIRCLE):
            fdtd = self.fdtd(immersed, (221, 221), 'AAAA', solver=f'vorticity=False\nshock capture=False\n', sources=source, nt=800, run=False)
            omega, total = 2 * np.pi * 1560.14, 0
            count = round(4 / 1560.14 / fdtd.cfg.dt)
            for it in range(1, 801):
                fdtd.cfg.sol.it = it
                fdtd._eulerian_fluxes()
                fdtd._selective_filter()
                if it > 800 - count:
                    total = total + (np.asarray(fdtd.csolver.p) - fdtd.cfg.tp.p0) * np.exp(-1j * omega * it * fdtd.cfg.dt) / count
            waves[bool(immersed)] = total

        def hankel(n, z):
            return jv(n, z) - 1j * yv(n, z)

        k, a = omega / fdtd.cfg.tp.c0, 0.1653
        x, y = np.meshgrid(fdtd.msh.x, fdtd.msh.y, indexing='ij')
        distance = np.hypot(x - x[68, 119], y - y[68, 119])
        r, theta = np.hypot(x - 0.0023, y - 0.0041), np.arctan2(y - 0.0041, x - 0.0023)
        zone = (r > a + 0.01) & (abs(x) < 0.65) & (abs(y) < 0.65) & (distance > 0.18)
        incident = hankel(0, k * distance[zone])
        amplitude = incident.conj() @ waves[False][zone] / (abs(incident)**2).sum()
        far, angle = r[68, 119], theta[68, 119]
        exact = -amplitude * sum((1 + (n > 0)) * jvp(n, k * a) / (jvp(n, k * a) - 1j * yvp(n, k * a)) * hankel(n, k * far) *
                                 hankel(n, k * r[zone]) * np.cos(n * (theta - angle))[zone] for n in range(30))
        error = np.linalg.norm((waves[True] - waves[False])[zone] - exact) / np.linalg.norm(exact)
        self.assertLess(error, 0.035)

    def test_nothing_happens(self):
        """Without sources, the fluid remains at rest around all the shapes."""
        shapes = ("{'ellipse': (0.2, 0.1), 'angle': 20.}", "{'polygon': ((-0.2, -0.2), (0.2, -0.2), (0.2, 0.0), (0.0, 0.0), (0.0, 0.2), (-0.2, 0.2))}",
                  "{'polygon': ((-0.2, -0.1), (-0.2, 0.1), (0.2, 0.1), (0.2, -0.1)), 'rounding': 0.03}")
        for shape in shapes:
            with self.subTest(shape=shape):
                fdtd = self.fdtd(f'immersed={shape}\n')
                self.assertLess(abs(np.asarray(fdtd.csolver.p) - fdtd.cfg.tp.p0).max(), 1e-5)
                self.assertLess(abs(np.asarray(fdtd.csolver.wz)).max(), 1e-5)

    def test_pulse_in_a_closed_box(self):
        """The noise does not grow, the mass is kept, there is no vorticity, and the shock capture ignores the obstacle."""
        source = 'origin=((20, 20), )\nS0=(100., )\nBx=(0.04, )\nBy=(0.04, )\n'
        fields = []
        for capture in (True, False):
            fdtd = self.fdtd(solver=f'shock capture={capture}\n', sources=source, nt=3000)
            p, r, fluid = np.asarray(fdtd.csolver.p) - fdtd.cfg.tp.p0, np.asarray(fdtd.csolver.r) - fdtd.cfg.tp.rho0, fdtd.immersed.fluid
            r[[0, -1]] /= 2             # Half cells on the sides
            r[:, [0, -1]] /= 2
            self.assertLess(abs(p[fluid]).max(), 60)
            self.assertLess(abs(np.asarray(fdtd.csolver.wz))[fluid].max(), 0.1 * abs(p[fluid]).max() / (fdtd.cfg.tp.rho0 * fdtd.cfg.tp.c0 * 0.01))
            start = 100 * np.pi * 0.04**2 / np.log(2) / fdtd.cfg.tp.c0**2
            self.assertLess(abs(r[fluid].sum() * 1e-4 / start - 1), 0.015)
            fields.append(p[fluid])
        self.assertLess(np.linalg.norm(fields[0] - fields[1]) / np.linalg.norm(fields[1]), 0.05)

    def test_weights(self):
        """Polynomials of order 2 that satisfy the conditions of the wall are extrapolated exactly."""
        rng = np.random.default_rng(0)
        x, y, position = rng.uniform(0.2, 4, 18), rng.uniform(-3, 3, 18), -1.3
        normal, tangential, wall, pressure, factor = extrapolation(x, y, position, False)
        self.assertAlmostEqual(normal @ (2 * x - y + 0.3 * x**2 + x * y - y**2), 2 * position + 0.3 * position**2)
        self.assertAlmostEqual(tangential @ (3 + x - y + x**2), 3 + position + position**2)
        self.assertAlmostEqual(wall @ (3 + x - y + x**2), 3)
        slope = 0.7
        self.assertAlmostEqual(pressure @ (5 + slope * x + 2 * y - x**2) + slope * factor, 5 + slope * position - position**2)

    def test_contours(self):
        square = ((0, 0), (0, 2), (2, 2), (2, 0))       # Clockwise
        for values, area, length in (({'circle': 2.}, 4 * np.pi, 4 * np.pi), ({'polygon': square}, 4, 8), ({'polygon': square, 'rounding': 0.5, 'angle': 30.}, 4 - 0.25 * (4 - np.pi), 4 + np.pi),
                                     ({'curve': [(np.cos(t), np.sin(t)) for t in np.arange(40) * np.pi / 20], 'center': (3., 1.)}, np.pi, 2 * np.pi)):
            with self.subTest(values=values):
                contour = Shape(values).contour(0.01)
                (x0, y0, x1, y1), normal = contour[:, :4].T, contour[:, 4:6]
                self.assertAlmostEqual((x0 * y1 - x1 * y0).sum() / 2, area, delta=2e-3)
                self.assertAlmostEqual(contour[:, 9].sum(), length, delta=2e-3)
                np.testing.assert_allclose(contour[:, 2:4], np.roll(contour[:, :2], -1, axis=0), atol=1e-12)
                self.assertAlmostEqual(((x0 + x1) / 2 * (y1 - y0)).sum(), area, delta=2e-3)
                self.assertLess(abs((np.column_stack([y1 - y0, x0 - x1]) / contour[:, 9:] - normal)).max(), 0.02)
        np.testing.assert_allclose(Shape({'circle': 2.}).contour(0.01)[:, 8], 0.5, rtol=1e-4)

    def test_file_and_resume(self):
        """The configuration can be written, and a simulation continues with the same results."""
        source = 'origin=((20, 20), )\nS0=(100., )\nBx=(0.04, )\nBy=(0.04, )\n'
        whole = self.fdtd(sources=source, nt=60)
        with tempfile.TemporaryDirectory() as directory:
            half = self.fdtd(sources=source, nt=30, directory=directory)
            path = pathlib.Path(directory) / 'copy.conf'
            half.cfg.write(path)
            copy = CfgSetup(path)
            self.assertEqual(copy.geo, half.cfg.geo)
            self.assertEqual(copy.geo.immersed.values, ({'circle': 0.1653, 'center': (0.0023, 0.0041)}, ))
            self.assertTrue(half.msh.outlines)
            second = self.fdtd(sources=source, nt=60, ns=30, directory=directory, resume=True)
        self.assertTrue(second.ics.has_old_fields)
        np.testing.assert_allclose(second.csolver.p, whole.csolver.p, rtol=1e-12)

    def test_views(self):
        fdtd = self.fdtd(nt=2)
        with MPLViewer(fdtd.cfg) as viewer, mock.patch.object(plt, 'show'):
            viewer.show(iteration=2)
            self.assertTrue([patch for patch in plt.gcf().axes[0].patches if len(patch.get_xy()) > 50])
        plt.close('all')
        with mock.patch.object(plt, 'show'):
            fdtd.msh.show()
            self.assertTrue([patch for patch in plt.gcf().axes[0].patches if len(patch.get_xy()) > 50])
        plt.close('all')
        with mock.patch.object(go.Figure, 'show', autospec=True) as show:
            PlyViewer(fdtd.msh).show()
        self.assertIn('immersed 1', [trace.name for trace in show.call_args.args[0].data])

    def test_errors(self):
        circle = "immersed={'circle': 0.1, 'center': (%s, 0.)}\n"
        for message, kwargs in (('right side of the domain', dict(immersed=circle % 0.35)), ('right side of the domain', dict(immersed=circle % 0.6)), ('absorbing', dict(immersed=circle % 0.2, bc='AAAA', geometry='bz stretch factor=2\n')),
                                ('of the grid', dict(immersed=circle % 0., geometry='obstacles=[((65, 40), (5, 5))]\n')),
                                ('thick', dict(immersed="immersed={'polygon': ((-0.2, 0), (0.2, 0), (0.2, 0.03), (-0.2, 0.03))}\n")),
                                ('two obstacles', dict(immersed="immersed=[{'circle': 0.05}, {'circle': 0.05, 'center': (0.15, 0.)}]\n")),
                                ('kind|one of', dict(immersed="immersed={'square': 1.}\n")), ('positive', dict(immersed="immersed={'circle': -1.}\n")),
                                ('rounding', dict(immersed="immersed={'polygon': ((0, 0), (0.2, 0), (0.2, 0.2)), 'rounding': 0.2}\n")),
                                ('probes', dict(extra='[probes]\nlocations=((50, 45), )\n')), ('flow', dict(extra='[flow]\nvelocity=(10., 0.)\n')), ('2d', dict(shape=(50, 50, 50), bc='WWWWWW'))):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                if 'geometry' in kwargs and 'stretch' in kwargs['geometry']:
                    cfg = make_cfg(f'[geometry]\nshape=(100, 90)\nsteps=(0.01, 0.01)\norigin=(50, 45)\nbc=AAAA\n{kwargs["immersed"]}[solver]\nviscous fluxes=False\n')
                    FDTD(cfg, build_mesh(cfg), quiet=True, overwrite=True)
                elif 'shape' in kwargs:
                    make_cfg(f'[geometry]\nshape=(50, 50, 50)\nsteps=(0.01, 0.01, 0.01)\nbc=WWWWWW\n{self.CIRCLE}[solver]\nviscous fluxes=False\n')
                else:
                    self.fdtd(run=False, **kwargs)


class ViscousImmersedObstacles(unittest.TestCase):
    """Option `immersed` with viscosity: no slip along the walls, which are adiabatic or isothermal."""

    CIRCLE = "{'circle': 12.3e-6, 'center': (0.23e-6, 0.41e-6)}"

    def fdtd(self, immersed=CIRCLE, shape=(90, 91), bc='WWWW', geometry='', solver='', extra='', nt=100, ns=None, directory=None, resume=False, run=False):
        cfg = make_cfg(f'[geometry]\nshape={shape}\nsteps=(1e-6, 1e-6)\norigin={tuple(s // 2 for s in shape)}\nbc={bc}\nbz grid points=20\nimmersed={immersed}\n{geometry}'
                       f'[solver]\nnt={nt}\nns={ns or nt}\nshock capture=False\nresume={resume}\n{solver}[sources]\non=False\n{extra}', directory)
        fdtd = FDTD(cfg, build_mesh(cfg), quiet=True, overwrite=True)
        if run:
            fdtd.run()
        return fdtd

    @staticmethod
    def diffusion(r, start, diffusivity, duration, rotation=False, slope=False):
        """Diffusion around a cylinder of radius r[0], where the field or its slope is zero (scheme of Crank and Nicolson)."""
        h, dt, n = r[1] - r[0], duration / 400, len(r)
        a = np.diag(-2 / h**2 - rotation / r**2) + np.diag(1 / h**2 + 0.5 / h / r[:-1], 1) + np.diag(1 / h**2 - 0.5 / h / r[1:], -1)
        a[0] = a[-1] = 0
        if slope:
            a[0, :2] = -2 / h**2, 2 / h**2
        else:
            start = np.append(0, start[1:])
        step = np.linalg.solve(np.eye(n) - diffusivity * dt / 2 * a, np.eye(n) + diffusivity * dt / 2 * a)
        return np.linalg.matrix_power(step, 400) @ start

    def polar(self, fdtd):
        x, y = np.meshgrid(fdtd.msh.x - 0.23e-6, fdtd.msh.y - 0.41e-6, indexing='ij')
        return x, y, np.maximum(np.hypot(x, y), 12.3e-6)

    def error(self, field, solution, r, radius, fluid):
        zone, exact = fluid & (r < 27e-6), np.interp(r, radius, solution)
        return np.linalg.norm((field - exact)[zone]) / np.linalg.norm(exact[zone])

    def advance(self, fdtd, nt):
        for it in range(1, nt + 1):
            fdtd.cfg.sol.it = it
            fdtd._eulerian_fluxes()
            fdtd._viscous_fluxes()
            fdtd._selective_filter()

    def test_rotation(self):
        """Fluid that turns around a cylinder, and is slowed by it. The low dissipation filter is more accurate."""
        errors, radius = [], np.linspace(12.3e-6, 42e-6, 400)
        for low in (False, True):
            fdtd = self.fdtd(solver=f'selective filter low-dissipation={low}\n')
            c, tp, (x, y, r) = fdtd.csolver, fdtd.cfg.tp, self.polar(fdtd)

            def start(r):
                return np.sin(np.pi * np.clip((r - 12.3e-6) / 10e-6, 0, 1))**2 * (r > 12.3e-6)

            c_r = np.asarray(c.r)
            np.asarray(c.ru)[:], np.asarray(c.rv)[:] = -c_r * start(r) * y / r, c_r * start(r) * x / r
            np.asarray(c.re)[:] += c_r * start(r)**2 / 2
            self.advance(fdtd, 1000)
            speed = (np.asarray(c.rv) * x - np.asarray(c.ru) * y) / r / np.asarray(c.r)
            solution = self.diffusion(radius, start(radius), tp.mu / tp.rho0, 1000 * fdtd.cfg.dt, rotation=True)
            errors.append(self.error(speed, solution, r, radius, fdtd.immersed.fluid))
        self.assertLess(errors[0], 0.02)
        self.assertLess(errors[1], errors[0])

    def test_heat(self):
        """Hot ring around a cylinder whose wall is adiabatic, or isothermal. The domain is open: the pressure is constant."""
        radius = np.linspace(12.3e-6, 42e-6, 400)
        for isothermal in (False, True):
            with self.subTest(isothermal=isothermal):
                fdtd = self.fdtd(shape=(116, 117), bc='AAAA', solver=f'isothermal walls={isothermal}\nselective filter low-dissipation=True\n')
                c, tp, (x, y, r) = fdtd.csolver, fdtd.cfg.tp, self.polar(fdtd)

                def start(r):
                    return 1e-3 * np.sin(np.pi * np.clip((r - 12.3e-6) / 12e-6, 0, 1))**2

                np.asarray(c.r)[:] = tp.rho0 / (1 + start(r))
                self.advance(fdtd, 1000)
                heat = np.asarray(c.p) / np.asarray(c.r) * tp.rho0 / tp.p0 - 1
                solution = self.diffusion(radius, start(radius), tp.mu / tp.rho0 / tp.prandtl, 1000 * fdtd.cfg.dt, slope=not isothermal)
                self.assertLess(self.error(heat, solution, r, radius, fdtd.immersed.fluid), 0.02)

    def test_nothing_happens(self):
        """Without sources, the fluid remains at rest around all the shapes."""
        for shape in ("{'ellipse': (16e-6, 8e-6), 'angle': 20.}", "{'polygon': ((-12e-6, -12e-6), (12e-6, -12e-6), (12e-6, 0.0), (0.0, 0.0), (0.0, 12e-6), (-12e-6, 12e-6))}"):
            for isothermal in (False, True):
                with self.subTest(shape=shape, isothermal=isothermal):
                    fdtd = self.fdtd(shape, solver=f'isothermal walls={isothermal}\n', nt=200, run=True)
                    self.assertLess(abs(np.asarray(fdtd.csolver.p) - fdtd.cfg.tp.p0).max(), 1e-5)

    def test_flow(self):
        """Uniform flow: it starts without divergence, at rest on the walls, and the drag has the right order of magnitude."""
        fdtd = self.fdtd("{'circle': 8e-6, 'center': (0.23e-6, 0.41e-6)}", (161, 141), 'AAAA', extra='[flow]\nvelocity=(34., 0.)\n')
        c, fluid = fdtd.csolver, fdtd.immersed.fluid
        u, v = np.asarray(c.ru) / np.asarray(c.r), np.asarray(c.rv) / np.asarray(c.r)
        x, y = np.meshgrid(fdtd.msh.x - 0.23e-6, fdtd.msh.y - 0.41e-6, indexing='ij')
        r = np.hypot(x, y)
        inside = np.zeros_like(fluid)
        inside[30:-30, 30:-30] = True
        self.assertLess(abs(np.hypot(u, v)[fluid & (r < 8.7e-6)]).max(), 12)
        np.testing.assert_allclose(u[[0, -1]], 34., rtol=0.02)
        divergence = np.gradient(u, axis=0) + np.gradient(v, axis=1)
        self.assertLess(abs(divergence[inside & (r > 11e-6)]).max(), 0.02 * 34)
        self.advance(fdtd, 4000)
        r_, u, v, p = np.asarray(c.r), np.asarray(c.ru) / np.asarray(c.r), np.asarray(c.rv) / np.asarray(c.r), np.asarray(c.p) - fdtd.cfg.tp.p0
        (ux, uy), (vx, vy), mu = np.gradient(u, 1e-6), np.gradient(v, 1e-6), fdtd.cfg.tp.mu
        fx, fy = r_ * u * u + p - mu * (2 * ux - (ux + vy) * 2 / 3), r_ * u * v - mu * (uy + vx)
        i, j = slice(64, 97), slice(54, 87)
        drag = -(fx[96, j].sum() - fx[64, j].sum() + fy[i, 86].sum() - fy[i, 54].sum()) * 1e-6
        # Reynolds number of 36: about 1.6 in an infinite domain, more in this small one
        self.assertTrue(1.5 < drag / (0.5 * fdtd.cfg.tp.rho0 * 34**2 * 16e-6) < 2.3)

    def test_almost_fixed(self):
        """An imperceptible motion does not change anything."""
        fields = []
        for motion in ('', ", 'motion': {'velocity': (1e-9, 0.), 'start': 1e-3}"):
            fdtd = self.fdtd(f"{{'ellipse': (16e-6, 8e-6), 'angle': 20., 'center': (0.23e-6, 0.41e-6){motion}}}")
            x, y = np.meshgrid(np.arange(90), np.arange(91), indexing='ij')
            np.asarray(fdtd.csolver.re)[:] += 100 * np.exp(-((x - 45)**2 + (y - 62)**2) / 9)
            np.asarray(fdtd.csolver.ru)[:] += 0.1 * np.exp(-((x - 45)**2 + (y - 28)**2) / 9)
            self.advance(fdtd, 200)
            fields.append((fdtd.immersed.fluid, np.asarray(fdtd.csolver.p) - fdtd.cfg.tp.p0, np.asarray(fdtd.csolver.ru)))
        fluid = fields[0][0]
        np.testing.assert_array_equal(fluid, fields[1][0])
        for a, b in zip(fields[0][1:], fields[1][1:]):
            self.assertLess(np.linalg.norm((a - b)[fluid]) / np.linalg.norm(a[fluid]), 5e-3)

    def test_turning_cylinder(self):
        """Cylinder that begins to turn, against the solution in one dimension. The fluid is driven by viscosity only."""
        body = self.CIRCLE[:-1] + ", 'motion': {'rotation': 5e6, 'start': 6e-7}}"
        fdtd = self.fdtd(body, solver='selective filter low-dissipation=True\n')
        c, tp, (x, y, r), nt = fdtd.csolver, fdtd.cfg.tp, self.polar(fdtd), 1000
        self.advance(fdtd, nt)
        dt, radius = nt * fdtd.cfg.dt / 400, np.linspace(12.3e-6, 42e-6, 400)
        speed = 12.3e-6 * fdtd.cfg.geo.immersed.shapes[0].pose(np.arange(401) * dt, fdtd.cfg.dt)[1, 2]
        h, u = radius[1] - radius[0], np.zeros(400)
        a = np.diag(-2 / h**2 - 1 / radius**2) + np.diag(1 / h**2 + 0.5 / h / radius[:-1], 1) + np.diag(1 / h**2 - 0.5 / h / radius[1:], -1)
        a[0] = a[-1] = 0
        a *= tp.mu / tp.rho0 * dt / 2
        inverse = np.linalg.inv(np.eye(400) - a)
        for v in speed[1:]:
            u = u + a @ u
            u[0] = v
            u = inverse @ u
        fluid = (np.asarray(c.rv) * x - np.asarray(c.ru) * y) / r / np.asarray(c.r)
        self.assertGreater(speed[-1], 0.9)
        self.assertLess(self.error(fluid, u, r, radius, fdtd.immersed.fluid), 0.03)

    def test_resume_motion(self):
        body = "{'ellipse': (16e-6, 8e-6), 'motion': {'amplitude': (1e-6, 0.), 'swing': 5., 'frequency': 2e6}}"
        whole = self.fdtd(body, nt=60, run=True)
        with tempfile.TemporaryDirectory() as directory:
            self.fdtd(body, nt=30, directory=directory, run=True)
            second = self.fdtd(body, nt=60, ns=30, directory=directory, resume=True, run=True)
        self.assertTrue(second.ics.has_old_fields)
        np.testing.assert_allclose(second.csolver.p, whole.csolver.p, rtol=1e-12)

    def test_resume(self):
        flow = '[flow]\nvelocity=(34., 0.)\n'
        whole = self.fdtd(shape=(120, 110), extra=flow, bc='AAAA', nt=60, run=True)
        with tempfile.TemporaryDirectory() as directory:
            self.fdtd(shape=(120, 110), extra=flow, bc='AAAA', nt=30, directory=directory, run=True)
            second = self.fdtd(shape=(120, 110), extra=flow, bc='AAAA', nt=60, ns=30, directory=directory, resume=True, run=True)
        self.assertTrue(second.ics.has_old_fields)
        np.testing.assert_allclose(second.csolver.p, whole.csolver.p, rtol=1e-12)

    def test_margin(self):
        """Viscous terms need more points between an obstacle and the sides."""
        close = "{'circle': 12e-6, 'center': (19e-6, 0.)}"
        self.fdtd(close, solver='viscous fluxes=False\n')
        with self.assertRaisesRegex(ValueError, '16 grid steps'):
            self.fdtd(close)


class SolidObstacles(unittest.TestCase):
    """Option `immersed` in 3d: rigid and fixed obstacles that do not coincide with the grid."""

    SPHERE = "{'sphere': 0.0712, 'center': (0.0023, 0.0041, -0.0017)}"
    SHAPES = ("{'sphere': 0.07}", "{'ellipsoid': (0.1, 0.06, 0.05), 'angle': 40., 'axis': (1., 2., 3.)}", "{'box': (0.12, 0.08, 0.1), 'angle': 30., 'axis': (1., 1., 0.)}",
              "{'box': (0.12, 0.08, 0.1), 'rounding': 0.02}", "{'torus': (0.09, 0.03), 'angle': 20., 'axis': (0., 1., 0.)}",
              "{'circle': 0.05, 'height': 0.12, 'rounding': 0.01, 'angle': 90., 'axis': (0., 1., 0.)}",
              "{'polygon': ((-0.08, -0.08), (0.08, -0.08), (0.08, 0.), (0., 0.), (0., 0.08), (-0.08, 0.08)), 'height': 0.1}")

    def fdtd(self, immersed=SPHERE, shape=(50, 48, 46), bc='WWWWWW', step=0.01, geometry='', solver='', viscous=False, extra='', nt=100, ns=None, directory=None, resume=False, run=False):
        cfg = make_cfg(f'[geometry]\nshape={shape}\nsteps=({step}, {step}, {step})\norigin={tuple(s // 2 for s in shape)}\nbc={bc}\nimmersed={immersed}\n{geometry}'
                       f'[solver]\nnt={nt}\nns={ns or nt}\nviscous fluxes={viscous}\nresume={resume}\n{solver}[sources]\n{"" if "origin" in extra else "on=False"}\n{extra}', directory)
        fdtd = FDTD(cfg, build_mesh(cfg), quiet=True, overwrite=True)
        if run:
            fdtd.run()
        return fdtd

    @staticmethod
    def noise(fdtd, nt, level=1e-6):
        """Pressure and density after a small initial noise."""
        rng, fluid, solver, tp = np.random.default_rng(1), fdtd.immersed.fluid, fdtd.csolver, fdtd.cfg.tp
        np.asarray(solver.re)[...] *= 1 + level * rng.normal(size=fluid.shape) * fluid
        np.asarray(solver.r)[...] *= 1 + level * rng.normal(size=fluid.shape) * fluid
        for it in range(1, nt + 1):
            fdtd.cfg.sol.it = it
            fdtd._eulerian_fluxes()
            fdtd._viscous_fluxes()
            fdtd._selective_filter()
            fdtd._shock_capture()
        fdtd._vorticity()
        return (np.asarray(solver.p) / tp.p0 - 1)[fluid], (np.asarray(solver.r) / tp.rho0 - 1)[fluid]

    def test_exact_solution(self):
        """Pulse scattered by a sphere, against the series of spherical functions. The peak of its spectrum has 16 points per wavelength."""
        width, radius, center, source = 16 / 2 / np.pi, 8., np.array([.23, .41, -.17]), np.array([-22., 0., 0.])
        sphere, waves = f"{{'sphere': {radius / 100}, 'center': {tuple((center / 100).tolist())}}}", []
        for immersed in ('None', sphere):           # The difference of the two removes the reflections of the sides
            fdtd = self.fdtd(immersed, (75, 57, 57), solver='vorticity=False\nshock capture=False\n')
            points = np.stack(np.meshgrid(*[axis * 100 for axis in (fdtd.msh.x, fdtd.msh.y, fdtd.msh.z)], indexing='ij'), -1)
            pulse = np.exp(-((points - source)**2).sum(-1) / 2 / width**2)
            if immersed != 'None':
                pulse *= fdtd.immersed.fluid
            np.asarray(fdtd.csolver.re)[...] += pulse / (fdtd.cfg.tp.gamma - 1)
            np.asarray(fdtd.csolver.p)[...] += pulse
            for it in range(1, 76):
                fdtd.cfg.sol.it = it
                fdtd._eulerian_fluxes()
                fdtd._selective_filter()
            waves.append(np.array(fdtd.csolver.p))
        time = 75 * fdtd.cfg.dt * fdtd.cfg.tp.c0 * 100

        points = points - center
        r = np.linalg.norm(points, axis=-1)
        zone = np.random.default_rng(0).permutation(np.argwhere((r > radius + 1.5) & (r < 2 * radius)))[:800]
        zone = tuple(zone.T)
        r, points = r[zone], points[zone]
        source = source - center
        distance = np.linalg.norm(source)
        cosine = points @ source / r / distance
        wave = lambda x: x * np.exp(-x**2 / 2 / width**2)
        k, x = np.linspace(0, 6 / width, 161)[1:], np.linspace(-8, 8, 1001) * width
        spectrum = -(np.exp(1j * k[:, None] * x) * wave(x)).sum(1) * (x[1] - x[0]) / 2
        hankel = lambda n, z, derivative=False: spherical_jn(n, z, derivative) + 1j * spherical_yn(n, z, derivative)
        exact = 0
        with np.errstate(all='ignore'):
            for n in range(25):
                factor = -1j * k * (2 * n + 1) * spherical_jn(n, k * radius, True) / hankel(n, k * radius, True) * hankel(n, k * distance) * spectrum * np.exp(-1j * k * time)
                exact = exact + np.nan_to_num(factor[:, None] * hankel(n, k[:, None] * r)).sum(0).real * eval_legendre(n, cosine) * (k[1] - k[0]) / np.pi
        scattered = (waves[1] - waves[0])[zone]
        self.assertLess(np.linalg.norm(scattered - exact) / np.linalg.norm(exact), 0.08)

    def test_noise(self):
        """A small noise vanishes around all the shapes, and the shock capture ignores them."""
        for shape in self.SHAPES:
            with self.subTest(shape=shape):
                p, r = self.noise(self.fdtd(shape), 150)
                self.assertLess(p.std(), 6e-7)
                self.assertLess(abs(r).max(), 1e-5)

    def test_viscosity(self):
        """With viscosity, the noise vanishes too, and the fluid does not slip along the walls."""
        for shape, options in ((self.SHAPES[2], ''), (self.SPHERE, 'isothermal walls=True\n')):
            with self.subTest(shape=shape):
                fdtd = self.fdtd(shape.replace('0.', '0.0000'), (54, 52, 52), step=1e-6, viscous=True, solver=f'shock capture=False\nselective filter low-dissipation=True\n{options}')
                p, r = self.noise(fdtd, 100)
                self.assertLess(p.std(), 3e-7)
                self.assertLess(abs(r).max(), 3e-6)
        arrays = fdtd.immersed.arrays
        np.testing.assert_array_equal(arrays['wn'], arrays['wt'])
        self.assertFalse(arrays['wb'].any())

    def test_viscous_terms(self):
        """Compact viscous terms are those of the usual kernels, away from the walls."""
        fields = []
        for near in (True, False):
            fdtd = self.fdtd("{'sphere': 6.1e-6}", (54, 54, 54), step=1e-6, viscous=True)
            solver, arrays = fdtd.csolver, dict(fdtd.immersed.arrays)
            chosen = (np.minimum.reduce([arrays[name] for name in ('vx', 'vy', 'vz')]) == 5) & (arrays['vc'] == 4)
            if not near:                # The farthest points only are given back to the usual kernels
                keep = arrays['viscous'] == arrays['viscous'][0]
                arrays |= {name: arrays[name][keep] for name in ('viscous', 'vx', 'vy', 'vz', 'vc')}
                solver.set_immersed(arrays)
            x, y, z = [2 * np.pi * axis / 40e-6 for axis in fdtd.msh.paxis]
            r, velocity = np.asarray(solver.r), [np.sin(x + 2 * y) * np.cos(z), np.cos(x) * np.sin(y - z), np.sin(2 * x) * np.sin(z + y)]
            energy = np.asarray(solver.re) * (1 + 0.01 * np.cos(x - y + z))
            for name, u in zip(('ru', 'rv', 'rw'), velocity):
                np.asarray(getattr(solver, name))[...] = r * u
            np.asarray(solver.re)[...] = energy + r * sum(u**2 for u in velocity) / 2
            before = [np.array(getattr(solver, name)) for name in ('ru', 'rv', 'rw', 're')]
            fdtd._eulerian_fluxes()     # It copies the fields for the usual kernels
            r[...] = fdtd.cfg.tp.rho0
            for name, old in zip(('ru', 'rv', 'rw', 're'), before):
                np.asarray(getattr(solver, name))[...] = old
            fdtd._viscous_fluxes()
            index = np.unravel_index(fdtd.immersed.arrays['viscous'][chosen], r.shape)
            far = np.linalg.norm([axis[index] for axis in fdtd.msh.paxis], axis=0) > 15.5e-6
            fields.append([(np.asarray(getattr(solver, name)) - old)[index][far] for name, old in zip(('ru', 'rv', 'rw', 're'), before)])
        for compact, usual in zip(*fields):
            self.assertGreater(np.abs(usual).max(), 0)
            self.assertLess(np.linalg.norm(compact - usual) / np.linalg.norm(usual), 2e-3)

    def test_surfaces(self):
        """Distances, normals and curvatures are consistent, and the points of the surfaces are on them."""
        rng = np.random.default_rng(0)
        for shape in self.SHAPES:
            with self.subTest(shape=shape):
                solid = Solid(ast.literal_eval(shape) | {'center': (0.1, 0.2, 0.3)})
                surface, triangles = solid.surface(0.01)
                self.assertLess(abs(solid.distance(surface, 0.01)).max(), 0.02)
                self.assertLess(triangles.max(), len(surface))
                low, high = solid.extent(0.01)
                np.testing.assert_allclose([surface.min(0), surface.max(0)], [low, high], atol=0.006)
                points = surface[rng.integers(len(surface), size=500)] + rng.uniform(-0.015, 0.005, (500, 3))
                distance, normal, curvature, _ = solid.wall(points, 0.01)
                slope = np.stack([(solid.distance(points + e, 0.01) - solid.distance(points - e, 0.01)) / 2e-3 for e in 1e-5 * np.eye(3)], 1)
                self.assertLess(np.quantile(np.linalg.norm(slope - normal, axis=1), 0.9), 0.05)
                foot = points - 0.01 * distance[:, None] * normal
                bend = np.stack([(solid.wall(foot + e, 0.01)[1] - solid.wall(foot - e, 0.01)[1]) / 2e-2 for e in 1e-4 * np.eye(3)], 2)
                self.assertLess(np.median(np.linalg.norm(bend - curvature, axis=(1, 2))), 0.01)

    def test_weights(self):
        """Polynomials of order 2 that satisfy the conditions of the wall are extrapolated exactly."""
        rng, normal = np.random.default_rng(0), np.array([[1., 2., -2.]]) / 3
        points = rng.uniform(-4, 4, (1, 45, 3))
        n = points[0] @ normal[0]
        t = points[0] @ np.cross(normal[0], (1., 0., 0.))
        wn, wt, wb, wp, factor = extrapolation3d(points, normal, np.array([-1.3]), np.array([False]))
        self.assertAlmostEqual(wn[0] @ (2 * n - t + 0.3 * n**2 + n * t - t**2), -2.6 + 0.3 * 1.69)
        self.assertAlmostEqual(wt[0] @ (3 + n - t + n**2), 3 - 1.3 + 1.69)
        self.assertAlmostEqual(wb[0] @ (3 + n - t + n**2), 3)
        self.assertAlmostEqual(wp[0] @ (5 + 0.7 * n + 2 * t - n**2) + 0.7 * factor[0], 5 - 0.7 * 1.3 - 1.69)

    def test_initial_flow(self):
        """The uniform flow goes around the obstacle: no divergence, and nothing on its walls."""
        fdtd = self.fdtd("{'sphere': 6.1e-6}", (60, 60, 60), step=1e-6, viscous=True, extra='[flow]\nvelocity=(30., 0., 10.)\n')
        velocity = [np.asarray(getattr(fdtd.csolver, name)) / np.asarray(fdtd.csolver.r) for name in ('ru', 'rv', 'rw')]
        r = np.linalg.norm(fdtd.msh.paxis, axis=0) / 1e-6
        speed = np.sqrt(sum(u**2 for u in velocity))
        self.assertLess(speed[(r > 6.5) & (r < 7.5)].max(), 12)
        self.assertAlmostEqual(velocity[0][-8, 30, 30], 30, delta=5)
        divergence = sum(np.gradient(u, axis=axis) for axis, u in enumerate(velocity))
        self.assertLess(abs(divergence[(r > 9) & (r < 25)]).max(), 0.05)

    def test_file_and_resume(self):
        """The configuration can be written, and a simulation continues with the same results."""
        source = 'origin=((8, 8, 8), )\nS0=(100., )\nBx=(0.04, )\nBy=(0.04, )\nBz=(0.04, )\n'
        whole = self.fdtd(extra=source, nt=20, run=True)
        with tempfile.TemporaryDirectory() as directory:
            half = self.fdtd(extra=source, nt=10, directory=directory, run=True)
            path = pathlib.Path(directory) / 'copy.conf'
            half.cfg.write(path)
            self.assertEqual(CfgSetup(path).geo, half.cfg.geo)
            second = self.fdtd(extra=source, nt=20, ns=10, directory=directory, resume=True, run=True)
        self.assertTrue(second.ics.has_old_fields)
        np.testing.assert_allclose(second.csolver.p, whole.csolver.p, rtol=1e-12)
        self.assertGreater(abs(np.asarray(whole.csolver.p) - whole.cfg.tp.p0).max(), 1)

    def test_views(self):
        """Obstacles are drawn in the planes that cut them, and in 3d."""
        fdtd = self.fdtd(nt=2, run=True)
        for slices, count in (((25, 24, 23), 3), ((25, 24, 3), 2)):
            with MPLViewer(fdtd.cfg) as viewer, mock.patch.object(plt, 'show'):
                viewer.show(iteration=2, slices=slices)
                self.assertEqual(sum(any(c.get_zorder() == 101 for c in ax.collections) for ax in plt.gcf().axes), count)
            plt.close('all')
        with mock.patch.object(go.Figure, 'show', autospec=True) as show:
            PlyViewer(fdtd.msh).show()
        self.assertIn('immersed 1', [trace.name for trace in show.call_args.args[0].data])
        with mock.patch.object(plt, 'show'), mock.patch('nsfds3.graphics.preview.print') as text:
            preview(fdtd.cfg, fdtd.msh)
        plt.close('all')
        self.assertIn('well placed', text.call_args.args[0])

    def test_errors(self):
        sphere = "{'sphere': 0.05, 'center': (%s, 0., 0.)}"
        for message, kwargs in (('right side of the domain', dict(immersed=sphere % 0.15)), ('top side of the domain', dict(immersed="{'box': (0.1, 0.1, 0.3)}")),
                                ('of the grid', dict(immersed=sphere % 0., geometry='obstacles=[((34, 20, 20), (5, 5, 5))]\n')), ('thick', dict(immersed="{'box': (0.1, 0.1, 0.04)}")),
                                ('two faces', dict(immersed="{'torus': (0.08, 0.03)}")), ('two obstacles', dict(immersed=f"[{sphere % -0.02}, {sphere % 0.02}]")),
                                ('one of', dict(immersed="{'cube': 1.}")), ('2d shape', dict(immersed="{'circle': 0.05}")), ('motion', dict(immersed="{'sphere': 0.05, 'motion': {'velocity': (1., 0.), 'start': 1.}}")),
                                ('positive', dict(immersed="{'sphere': -1.}")), ('rounding', dict(immersed="{'box': (0.1, 0.1, 0.1), 'rounding': 0.06}")), ('center', dict(immersed="{'sphere': 0.05, 'center': (0., 0.)}")),
                                ('can not be used', dict(immersed="{'sphere': 0.05, 'rounding': 0.01}")), ('16 grid steps', dict(viscous=True)), ('without viscous', dict(extra='[flow]\nvelocity=(10., 0., 0.)\n'))):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.fdtd(**kwargs)
        with self.assertRaisesRegex(ValueError, 'only available in 3d'):
            make_cfg(f'[geometry]\nshape=(50, 50)\nsteps=(0.01, 0.01)\nbc=WWWW\nimmersed={self.SPHERE}\n[solver]\nviscous fluxes=False\n')

    def test_solver_checks_its_arrays(self):
        fdtd = self.fdtd()
        arrays = fdtd.immersed.arrays
        for message, changes in (('out of the domain', {'near': arrays['near'] * 0}), ('out of the domain', {'support': arrays['support'] + 10**6}), ('inconsistent', {'hx': arrays['hx'][1:]}),
                                 ('inconsistent', {'hz': arrays['hz'] + 1}), ('inconsistent', {'wn': arrays['wn'][1:]})):
            with self.subTest(changes=list(changes)), self.assertRaisesRegex(ValueError, message):
                fdtd.csolver.set_immersed(arrays | changes)


class MovingObstacles(unittest.TestCase):
    """Key `motion` of the option `immersed`: obstacles with an imposed motion."""

    PULSE = 'origin=((20, 20), )\nS0=(100., )\nBx=(0.04, )\nBy=(0.04, )\n'
    SHAKE = "{'amplitude': (0.004, 0.002), 'swing': 2., 'frequency': 300.}"
    ROUNDED = "'polygon': ((-0.14, -0.1), (0.14, -0.1), (0.14, 0.1), (-0.14, 0.1)), 'rounding': 0.05, 'center': (0.0023, 0.0041), 'angle': 20."

    def fdtd(self, immersed, shape=(100, 90), geometry='', solver='', sources='on=False\n', nt=200, ns=None, directory=None, extra='', run=True, resume=False):
        cfg = make_cfg(f'[geometry]\nshape={shape}\nsteps=(0.01, 0.01)\norigin={tuple(s // 2 for s in shape)}\nbc=WWWW\nimmersed={immersed}\n{geometry}'
                       f'[solver]\nnt={nt}\nns={ns or nt}\nviscous fluxes=False\nresume={resume}\n{solver}[sources]\n{sources}{extra}', directory)
        fdtd = FDTD(cfg, build_mesh(cfg), quiet=True, overwrite=True)
        if run:
            fdtd.run()
        return fdtd

    def test_same_weights(self):
        """Points and weights computed by libfds are those of a fixed obstacle at the same position."""
        shapes = ("'ellipse': (0.2, 0.1), 'center': (0.0023, 0.0041), 'angle': 20.",
                  "'polygon': ((-0.15, -0.15), (0.15, -0.15), (0.15, 0.), (0., 0.), (0., 0.15), (-0.15, 0.15)), 'rounding': 0.04, 'center': (0.0023, 0.0041), 'angle': 20.")
        for shape in shapes:
            with self.subTest(shape=shape):
                fixed = self.fdtd(f'{{{shape}}}', run=False).immersed
                moving = self.fdtd(f"{{{shape}, 'motion': {{'velocity': (1., 0.), 'start': 1.}}}}", run=False)
                np.testing.assert_array_equal(moving.immersed.fluid, fixed.fluid)
                arrays, order = moving.csolver.moving_arrays(), np.argsort(moving.csolver.moving_arrays()['near'])
                for name in ('near', 'hx', 'hy'):
                    np.testing.assert_array_equal(arrays[name][order], fixed.arrays[name])
                rows = [list(arrays['ghosts']).index(ghost) for ghost in fixed.arrays['ghosts']]
                values = np.random.default_rng(0).random(9000)
                for name in ('wn', 'wt', 'wb', 'wp', 'ws'):
                    np.testing.assert_allclose((arrays[name] * values[arrays['support']]).sum(1)[rows], (fixed.arrays[name] * values[fixed.arrays['support']]).sum(1), atol=1e-10)
                np.testing.assert_allclose(arrays['geometry'][rows], fixed.arrays['geometry'], atol=1e-5)

    def test_almost_fixed(self):
        """An imperceptible motion does not change the sound scattered by an obstacle."""
        fields = [self.fdtd(f'{{{self.ROUNDED}{motion}}}', sources=self.PULSE, nt=300) for motion in ('', ", 'motion': {'velocity': (1e-9, 0.), 'start': 1e-3}")]
        p = [np.asarray(f.csolver.p) - f.cfg.tp.p0 for f in fields]
        fluid = fields[0].immersed.fluid
        self.assertLess(np.linalg.norm((p[0] - p[1])[fluid]) / np.linalg.norm(p[0][fluid]), 2e-3)

    def test_radiation(self):
        """Sound of an oscillating cylinder, against the exact solution for small oscillations."""
        points, a = 22, 0.0453
        frequency = 343.23 / (0.01 * points)
        motion = {'amplitude': (0.0005, 0.), 'frequency': frequency, 'start': 1.5 / frequency}
        nt = 14 * points
        fdtd = self.fdtd(f"{{'circle': {a}, 'center': (0.0023, 0.0041), 'motion': {motion}}}", (241, 241), solver='vorticity=False\nshock capture=False\n', nt=nt, run=False)
        cfg, omega, total = fdtd.cfg, 2 * np.pi * frequency, 0
        count = round(2 / frequency / cfg.dt)
        for it in range(1, nt + 1):
            cfg.sol.it = it
            fdtd._eulerian_fluxes()
            fdtd._selective_filter()
            if it > nt - count:
                total = total + 2 * (np.asarray(fdtd.csolver.p) - cfg.tp.p0) * np.exp(-1j * omega * it * cfg.dt) / count
        k = omega / cfg.tp.c0
        x, y = np.meshgrid(fdtd.msh.x - 0.0023, fdtd.msh.y - 0.0041, indexing='ij')
        r = np.hypot(x, y)
        zone = (r > a + 0.015) & (r < 0.35)
        exact = -1j * cfg.tp.rho0 * cfg.tp.c0 * 0.0005 * omega * (jv(1, k * r) - 1j * yv(1, k * r)) / (jvp(1, k * a) - 1j * yvp(1, k * a)) * x / r
        self.assertLess(np.linalg.norm((total - exact)[zone]) / np.linalg.norm(exact[zone]), 0.06)

    def test_mass(self):
        """The mass of a closed box is kept by the correction, whatever the motion, and the noise does not grow."""
        for motion in (self.SHAKE, "{'velocity': (8., 0.), 'rotation': 3000., 'start': 2e-3}"):
            with self.subTest(motion=motion):
                fdtd = self.fdtd(f"{{{self.ROUNDED}, 'motion': {motion}}}", nt=700, run=False)
                contour = fdtd.cfg.geo.immersed.shapes[0]
                rho0, weights = fdtd.cfg.tp.rho0, np.ones(fdtd.msh.shape)
                weights[[0, -1]] /= 2
                weights[:, [0, -1]] /= 2
                fdtd.run()
                r, fluid = np.asarray(fdtd.csolver.r) - rho0, fdtd.moving.fluid
                self.assertGreater(abs(r[fluid]).max(), 1e-4)
                self.assertLess(abs(r[fluid]).max(), 0.05)
                self.assertLess(abs((r * weights)[fluid].mean()), 0.02 * r[fluid].std())
                x, y = contour.pose(700 * fdtd.cfg.dt, fdtd.cfg.dt)[0, :2, 0]
                self.assertFalse(fluid[50 + round(x / 0.01), 45 + round(y / 0.01)])

    def test_motion(self):
        """Derivatives of the motion, python function, and pickle."""
        values = {'velocity': (3., -2.), 'rotation': 500., 'amplitude': (0.01, 0.02), 'swing': 4., 'frequency': 300., 'start': 2e-3}
        motion, t, h = Motion(values), np.linspace(1e-4, 6e-3, 50), 1e-6
        position, velocity, acceleration = motion(t)
        np.testing.assert_allclose((motion(t + h)[0] - motion(t - h)[0]) / (2 * h), velocity, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose((motion(t + h)[1] - motion(t - h)[1]) / (2 * h), acceleration, rtol=1e-4, atol=0.1)
        self.assertEqual(abs(motion(0.)).max(), 0)
        with tempfile.TemporaryDirectory() as directory:
            file = pathlib.Path(directory) / 'moving_test.py'
            file.write_text('import numpy as np\ndef wave(t):\n    s = np.sin(2000 * t)**3\n    return 0.01 * s, 0, 5 * s\n')
            other = pickle.loads(pickle.dumps(Motion('wave', file)))
            position, velocity, acceleration = other(t, 1e-5)
            s, c = np.sin(2000 * t), np.cos(2000 * t)
            np.testing.assert_allclose(position, [0.01 * s**3, 0 * s, np.radians(5) * s**3], atol=1e-12)
            np.testing.assert_allclose(velocity[0], 60 * s**2 * c, atol=1e-3)
            np.testing.assert_allclose(acceleration[0], 120000 * (2 * s * c**2 - s**3), atol=10)
            with self.assertRaisesRegex(ValueError, 'not found'):
                Motion('nothing', file)

    def test_resume(self):
        """A simulation continues with the same results, and the configuration can be written."""
        shape = f"{{{self.ROUNDED}, 'motion': {self.SHAKE}}}"
        whole = self.fdtd(shape, sources=self.PULSE, nt=120)
        with tempfile.TemporaryDirectory() as directory:
            half = self.fdtd(shape, sources=self.PULSE, nt=60, directory=directory)
            path = pathlib.Path(directory) / 'copy.conf'
            half.cfg.write(path)
            self.assertEqual(CfgSetup(path).geo, half.cfg.geo)
            second = self.fdtd(shape, sources=self.PULSE, nt=120, ns=60, directory=directory, resume=True)
        self.assertTrue(second.ics.has_old_fields)
        np.testing.assert_allclose(np.asarray(second.csolver.p) - 101325, np.asarray(whole.csolver.p) - 101325, atol=1e-8)

    def test_source_in_the_zone(self):
        """The energy of a source that is close to a moving obstacle is not taken back."""
        source = 'origin=((64, 45), )\nS0=(100., )\nBx=(0.02, )\nBy=(0.02, )\nevolution=(500., )\n'
        fields = [self.fdtd(f"{{'circle': 0.1, 'center': (0.0023, 0.0041){motion}}}", sources=source, nt=100) for motion in ('', ", 'motion': {'velocity': (1e-9, 0.), 'start': 1e-3}")]
        p = [np.asarray(f.csolver.p) - 101325 for f in fields]
        fluid = fields[0].immersed.fluid
        self.assertLess(np.linalg.norm((p[0] - p[1])[fluid]) / np.linalg.norm(p[0][fluid]), 0.01)

    def test_views_and_probes(self):
        """The outline follows the obstacle, and probes that are covered by it record the static pressure."""
        fdtd = self.fdtd("{'circle': 0.12, 'motion': {'velocity': (60., 0.), 'start': 1e-3}}", nt=200, extra='[probes]\nvariables=(\'p\', )\nlocations=((66, 45), )\n')
        with MPLViewer(fdtd.cfg) as viewer, mock.patch.object(plt, 'show'):
            viewer.show(iteration=200)
            x = viewer.outlines[0].get_xy()[:, 0]
        plt.close('all')
        distance = 60 * (200 * fdtd.cfg.dt - 5e-4)
        self.assertAlmostEqual((x.min() + x.max()) / 2, distance, delta=1e-3)
        self.assertFalse(fdtd.moving.fluid[66, 45])
        self.assertEqual(fdtd.probes[0, 0], fdtd.cfg.tp.p0)

    def test_errors(self):
        circle, square = "'circle': 0.1", "'polygon': ((-0.1, -0.1), (0.1, -0.1), (0.1, 0.1), (-0.1, 0.1))"
        for message, shape, motion in (('right side of the domain', circle, "{'velocity': (25., 0.), 'start': 1e-3}"), ('Mach', circle, "{'velocity': (300., 0.), 'start': 1e-3}"), ('smooth start', circle, "{'velocity': (3., 0.)}"),
                                       ('sharp', square, "{'rotation': 100., 'start': 1e-3}"), ('frequency', circle, "{'amplitude': (0.01, 0.)}"), ('needs', circle, "{'start': 1.}"),
                                       ('some of', circle, "{'speed': 1.}"), ('not valid', circle, "{'velocity': 1., 'start': 1.}"), ('not found', circle, "'nothing'")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.fdtd(f"{{{shape}, 'motion': {motion}}}", nt=1000, run=False)
        with self.assertRaisesRegex(ValueError, 'two obstacles'):
            self.fdtd("[{'circle': 0.05, 'center': (-0.12, 0.)}, {'circle': 0.05, 'center': (0.12, 0.), 'motion': {'velocity': (-30., 0.), 'start': 1e-3}}]", nt=300, run=False)
        with self.assertRaisesRegex(ValueError, 'of the grid'):
            self.fdtd("{'circle': 0.05, 'motion': {'velocity': (30., 0.), 'start': 1e-3}}", nt=300, geometry='obstacles=[((74, 40), (5, 5))]\n', run=False)


class MovingSolids(unittest.TestCase):
    """Key `motion` of the option `immersed` in 3d."""

    PULSE = 'origin=((9, 9, 9), )\nS0=(100., )\nBx=(0.04, )\nBy=(0.04, )\nBz=(0.04, )\n'
    CENTER = "'center': (0.0023, 0.0041, -0.0017)"
    SHAKE = "{'amplitude': (0.01, 0.005, -0.004), 'swing': 6., 'axis': (1., 2., 0.), 'frequency': 300.}"
    ROUNDED = f"'box': (0.12, 0.08, 0.1), 'rounding': 0.03, {CENTER}, 'angle': 20."

    def fdtd(self, immersed, shape=(52, 50, 48), geometry='', solver='', sources='on=False\n', nt=100, ns=None, directory=None, extra='', step=0.01, viscous=False, run=True, resume=False):
        cfg = make_cfg(f'[geometry]\nshape={shape}\nsteps=({step}, {step}, {step})\norigin={tuple(s // 2 for s in shape)}\nbc=WWWWWW\nimmersed={immersed}\n{geometry}'
                       f'[solver]\nnt={nt}\nns={ns or nt}\nviscous fluxes={viscous}\nresume={resume}\n{solver}[sources]\n{sources}{extra}', directory)
        fdtd = FDTD(cfg, build_mesh(cfg), quiet=True, overwrite=True)
        if run:
            fdtd.run()
        return fdtd

    def test_same_points(self):
        """Points, normals and curvatures computed by libfds are those of a fixed obstacle at the same position, for all the shapes."""
        for shape in SolidObstacles.SHAPES:
            with self.subTest(shape=shape):
                fixed = self.fdtd(f'{shape[:-1]}, {self.CENTER}}}', (62, 56, 54), run=False).immersed
                moving = self.fdtd(f"{shape[:-1]}, {self.CENTER}, 'motion': {{'velocity': (1., 0., 0.), 'start': 1.}}}}", (62, 56, 54), run=False)
                np.testing.assert_array_equal(moving.immersed.fluid, fixed.fluid)
                arrays = moving.csolver.moving_arrays()
                order = np.argsort(arrays['near'])
                for name in ('near', 'hx', 'hy', 'hz'):
                    np.testing.assert_array_equal(arrays[name][order], fixed.arrays[name])
                where = {ghost: n for n, ghost in enumerate(arrays['ghosts'])}
                rows = [where[ghost] for ghost in fixed.arrays['ghosts']]
                geometry, expected = arrays['geometry'][rows], fixed.arrays['geometry']
                same = np.linalg.norm(geometry[:, :3] - expected[:, :3], axis=1) < 1e-4       # Points that are as close to two faces can be given to any of them
                self.assertGreater(same.mean(), 0.97)
                np.testing.assert_allclose(geometry[same, 4:], expected[same, 4:], atol=1e-3)
                for name in ('wn', 'wt', 'wb', 'wp', 'ws'):
                    sums = arrays[name].sum(1)[rows], fixed.arrays[name].sum(1)
                    if name in ('wp', 'ws'):
                        np.testing.assert_allclose(sums[0], 1, atol=1e-9)
                    if name in ('wt', 'wb'):        # 1, or 0 in the inner corners
                        np.testing.assert_allclose(sums[0][same], sums[1][same] != 0, atol=1e-9)
                    self.assertLess(abs(arrays[name]).sum(1).max(), 30)

    def test_almost_fixed(self):
        """An imperceptible motion hardly changes the sound scattered by an obstacle: only the points used to extrapolate are not the same."""
        fields = [self.fdtd(immersed, sources=self.PULSE, nt=90) for immersed in ('None', f'{{{self.ROUNDED}}}', f"{{{self.ROUNDED}, 'motion': {{'velocity': (1e-9, 0., 0.), 'start': 1e-3}}}}")]
        fluid, p = fields[1].immersed.fluid, [np.asarray(f.csolver.p) for f in fields]
        self.assertLess(np.linalg.norm((p[1] - p[2])[fluid]) / np.linalg.norm((p[1] - p[0])[fluid]), 0.03)

    def test_radiation(self):
        """Sound of a sphere that moves and comes back, against the exact solution for small motions. The peak of its spectrum has 20 points per wavelength."""
        a, amplitude, width, center = 6., 0.3, 20 / 2 / np.pi, np.array([0.23, 0.41, -0.17])
        fields = []
        for sign in (1, -1):            # The half difference removes the even harmonics
            with tempfile.TemporaryDirectory() as directory:
                (pathlib.Path(directory) / f'pulse{sign + 1}.py').write_text(f'import numpy as np\ndef pulse(t):\n    x = {sign * amplitude / 100} * np.exp(-(t * 34320 / {width} - 4.5)**2 / 2)\n    return 0.8 * x, 0.6 * x, 0 * x\n')
                fdtd = self.fdtd(f"{{'sphere': {a / 100}, 'center': {tuple((center / 100).tolist())}, 'motion': 'pulse'}}", (67, 67, 67), geometry=f'file=pulse{sign + 1}.py\n', directory=directory,
                                 solver='vorticity=False\nshock capture=False\n', run=False)
                for it in range(1, 76):
                    fdtd.cfg.sol.it = it
                    fdtd._eulerian_fluxes()
                    fdtd._selective_filter()
                fields.append(np.array(fdtd.csolver.p))
        tp = fdtd.cfg.tp
        scale = tp.c0 / 343.2                                        # The motion is given in seconds
        width /= 1 / scale
        time = 75 * fdtd.cfg.dt * tp.c0 * 100 - 4.5 * width
        points = np.stack(fdtd.msh.paxis, -1) * 100 - center
        r = np.linalg.norm(points, axis=-1)
        zone = tuple(np.random.default_rng(0).permutation(np.argwhere((r > a + 1.8) & (r < 24)))[:800].T)
        cosine, r = points[zone] @ [0.8, 0.6, 0.] / r[zone], r[zone]
        k, x = np.linspace(0, 6 / width, 301)[1:], np.linspace(-8, 8, 1601) * width
        velocity = (np.exp(1j * k[:, None] * x) * -amplitude * x / width**2 * np.exp(-x**2 / 2 / width**2)).sum(1) * (x[1] - x[0])
        hankel = lambda z, derivative=False: spherical_jn(1, z, derivative) + 1j * spherical_yn(1, z, derivative)
        exact = (1j * velocity / hankel(k * a, True) * hankel(k * r[:, None]) * np.exp(-1j * k * time)).sum(1).real * (k[1] - k[0]) / np.pi * cosine * tp.gamma * tp.p0
        self.assertLess(np.linalg.norm((fields[0] - fields[1])[zone] / 2 - exact) / np.linalg.norm(exact), 0.06)

    def test_mass(self):
        """The mass of a closed box is kept by the correction, whatever the shape and the motion, and the noise does not grow."""
        spin = "{'velocity': (4., 0., 0.), 'rotation': 3000., 'axis': (0., 1., 1.), 'start': 2e-3}"
        shapes = (self.ROUNDED, self.SHAKE), ("'ellipsoid': (0.09, 0.06, 0.05), " + self.CENTER, spin), \
                 (f"'polygon': ((-0.08, -0.08), (0.08, -0.08), (0.08, 0.), (0., 0.), (0., 0.08), (-0.08, 0.08)), 'height': 0.1, 'rounding': 0.03, {self.CENTER}", self.SHAKE)
        for shape, motion in shapes:
            with self.subTest(shape=shape):
                fdtd = self.fdtd(f"{{{shape}, 'motion': {motion}}}", (56, 54, 52), nt=250)
                r, fluid, weights = np.asarray(fdtd.csolver.r) - fdtd.cfg.tp.rho0, fdtd.moving.fluid, 1
                for axis, size in enumerate(fluid.shape):
                    side = np.ones(size)
                    side[[0, -1]] = 0.5
                    weights = weights * side.reshape([-1 if i == axis else 1 for i in range(3)])
                self.assertGreater(abs(r[fluid]).max(), 1e-4)
                self.assertLess(abs(r[fluid]).max(), 0.05)
                self.assertLess(abs((r * weights)[fluid].mean()), 0.03 * r[fluid].std())
                solid = fdtd.cfg.geo.immersed.shapes[0]
                solid = solid.at(solid.pose(250 * fdtd.cfg.dt, fdtd.cfg.dt)[0, :, 0])
                points = np.stack(fdtd.msh.paxis, -1)
                distance = solid.distance(points, 0.01)
                self.assertTrue(fluid[distance > 0.8].all())
                self.assertFalse(fluid[distance < 0.1].any())

    def test_viscosity(self):
        """With viscosity, the fluid is driven by an obstacle that turns, and remains stable."""
        motion = "{'rotation': 2e7, 'axis': (0., 0., 1.), 'start': 5e-8}"
        fdtd = self.fdtd(f"{{'sphere': 8.1e-6, 'motion': {motion}}}", (52, 52, 52), step=1e-6, viscous=True, solver='shock capture=False\nvorticity=False\n', nt=150, run=False)
        for it in range(1, 151):
            fdtd.cfg.sol.it = it
            fdtd._eulerian_fluxes()
            fdtd._viscous_fluxes()
            fdtd._selective_filter()
        x, y, z = fdtd.msh.paxis
        r = np.sqrt(x**2 + y**2 + z**2) * 1e6
        around = (x * np.asarray(fdtd.csolver.rv) - y * np.asarray(fdtd.csolver.ru)) / np.asarray(fdtd.csolver.r)
        wall = np.radians(2e7) * (x**2 + y**2)
        close = (r > 8.2) & (r < 9.) & (abs(z) < 4e-6)
        ratio = (around[close] / wall[close])
        self.assertGreater(ratio.min(), 0.6)
        self.assertLess(ratio.max(), 1.02)
        self.assertLess(abs(np.asarray(fdtd.csolver.p)[fdtd.moving.fluid] / fdtd.cfg.tp.p0 - 1).max(), 0.02)

    def test_source_in_the_zone(self):
        """The energy of a source that is close to a moving obstacle is not taken back."""
        source = 'origin=((36, 25, 24), )\nS0=(100., )\nBx=(0.02, )\nBy=(0.02, )\nBz=(0.02, )\nevolution=(500., )\n'
        fields = [self.fdtd(f"{{'sphere': 0.06, {self.CENTER}{motion}}}", sources=source, nt=60) for motion in ('', ", 'motion': {'velocity': (1e-9, 0., 0.), 'start': 1e-3}")]
        p, fluid = [np.asarray(f.csolver.p) - f.cfg.tp.p0 for f in fields], fields[0].immersed.fluid
        self.assertLess(np.linalg.norm((p[0] - p[1])[fluid]) / np.linalg.norm(p[0][fluid]), 0.02)

    def test_motion(self):
        """Motion along 3 axes, python function, and solid at another position."""
        motion, t, h = Motion({'velocity': (3., -2., 1.), 'swing': 4., 'axis': (0., 2., 0.), 'frequency': 300., 'start': 2e-3}, ndim=3), np.linspace(1e-4, 6e-3, 50), 1e-6
        position, velocity, acceleration = motion(t)
        self.assertEqual(position.shape, (4, 50))
        np.testing.assert_allclose((motion(t + h)[0] - motion(t - h)[0]) / (2 * h), velocity, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose((motion(t + h)[1] - motion(t - h)[1]) / (2 * h), acceleration, rtol=1e-4, atol=0.1)
        solid = Solid({'box': (0.2, 0.1, 0.1), 'center': (1., 0., 0.), 'motion': {'rotation': 90., 'axis': (0, 0, 1), 'start': 2.}})
        turned = solid.at(solid.pose(2., 1e-3)[0, :, 0])         # Half of the final velocity in average: 90 degrees
        np.testing.assert_allclose(np.ptp(turned.extent(0.01), axis=0), (0.1, 0.2, 0.1), atol=1e-9)
        self.assertIsNone(pickle.loads(pickle.dumps(turned)).motion)

    def test_resume(self):
        """A simulation continues with the same results, and the configuration can be written."""
        shape = f"{{{self.ROUNDED}, 'motion': {self.SHAKE}}}"
        whole = self.fdtd(shape, sources=self.PULSE, nt=60)
        with tempfile.TemporaryDirectory() as directory:
            half = self.fdtd(shape, sources=self.PULSE, nt=30, directory=directory)
            path = pathlib.Path(directory) / 'copy.conf'
            half.cfg.write(path)
            self.assertEqual(CfgSetup(path).geo, half.cfg.geo)
            second = self.fdtd(shape, sources=self.PULSE, nt=60, ns=30, directory=directory, resume=True)
        self.assertTrue(second.ics.has_old_fields)
        np.testing.assert_allclose(np.asarray(second.csolver.p) - 101325, np.asarray(whole.csolver.p) - 101325, atol=1e-8)

    def test_views_and_probes(self):
        """The sections follow the obstacle, the trajectory is drawn, and probes that are covered record the static pressure."""
        fdtd = self.fdtd("{'sphere': 0.06, 'motion': {'velocity': (60., 0., 0.), 'start': 1e-3}}", (66, 48, 48), nt=150, extra='[probes]\nvariables=(\'p\', )\nlocations=((41, 24, 24), )\n')
        distance = 60 * (150 * fdtd.cfg.dt - 5e-4)
        with MPLViewer(fdtd.cfg) as viewer, mock.patch.object(plt, 'show'):
            viewer.show(iteration=150, slices=(33, 24, 24))
            x = np.concatenate([path.vertices[:, 0] for c in plt.gcf().axes[0].collections if c.get_zorder() == 101 for path in c.get_paths()])
        plt.close('all')
        self.assertAlmostEqual((x.min() + x.max()) / 2, distance, delta=1e-3)
        self.assertFalse(fdtd.moving.fluid[41, 24, 24])
        self.assertEqual(fdtd.probes[0, 0], fdtd.cfg.tp.p0)
        with mock.patch.object(plt, 'show'), mock.patch('nsfds3.graphics.preview.print') as text:
            preview(fdtd.cfg, fdtd.msh)
        self.assertIn('well placed', text.call_args.args[0])
        path, = [line.get_xdata() for line in plt.gcf().axes[0].lines if line.get_zorder() == 103]
        self.assertAlmostEqual(path[-1], distance, delta=1e-4)
        plt.close('all')
        with mock.patch.object(go.Figure, 'show', autospec=True) as show:
            PlyViewer(fdtd.msh).show()
        self.assertTrue({'path of 1', 'end of 1'} <= {trace.name for trace in show.call_args.args[0].data})

    def test_errors(self):
        sphere, box = "'sphere': 0.05", "'box': (0.1, 0.1, 0.1)"
        for message, shape, motion in (('top side of the domain', sphere, "{'velocity': (0., 0., 25.), 'start': 1e-3}"), ('Mach', sphere, "{'velocity': (0., 300., 0.), 'start': 1e-3}"),
                                       ('too sharp', box, "{'rotation': 100., 'start': 1e-3}"), ('too sharp', box, "{'velocity': (1., 0., 0.), 'start': 1e-3}"), ('not valid', sphere, "{'velocity': (1., 0.), 'start': 1.}"), ('axis', sphere, "{'rotation': 1., 'axis': (0., 0., 0.), 'start': 1.}"),
                                       ('some of', sphere, "{'speed': 1.}"), ('not found', sphere, "'nothing'")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.fdtd(f"{{{shape}, 'motion': {motion}}}", nt=1000, run=False)
        with self.assertRaisesRegex(ValueError, 'two obstacles'):
            self.fdtd("[{'sphere': 0.05, 'center': (-0.12, 0., 0.)}, {'sphere': 0.05, 'center': (0.12, 0., 0.), 'motion': {'velocity': (-30., 0., 0.), 'start': 1e-3}}]", (70, 50, 50), nt=300, run=False)
        with self.assertRaisesRegex(ValueError, 'of the grid'):
            self.fdtd("{'sphere': 0.05, 'center': (-0.1, 0., 0.), 'motion': {'velocity': (40., 0., 0.), 'start': 1e-3}}", (80, 50, 50), nt=300, geometry='obstacles=[((62, 20, 20), (5, 5, 5))]\n', run=False)
        # A circular cylinder can turn around its axis: its shape does not change
        self.fdtd("{'circle': 0.05, 'height': 0.1, 'motion': {'rotation': 100., 'start': 1e-3}}", nt=2)


class EasyGrid(unittest.TestCase):
    """Grid deduced from a size in meters and from a frequency, positions in meters, and drawing of the immersed obstacles."""

    CONF = "[geometry]\nsize=(1.5, 1.)\nfrequency=1000\nbc=AWWA\nbz grid points=30\n%s[solver]\nduration=5e-3\nns=20\nviscous fluxes=False\n[sources]\npositions=((0.3, 0.5), )\nS0=(1., )\nBx=(0.05, )\nBy=(0.05, )\nevolution=(1000., )\n[probes]\npositions=((1.2, 0.5), (1.5, 1.))\n"

    def test_grid(self):
        cfg = make_cfg(self.CONF % '')
        msh = build_mesh(cfg)
        step = 1.5 / 88          # 20 points per wavelength at least
        self.assertLessEqual(step, cfg.tp.c0 / 1000 / 20)
        self.assertEqual(cfg.geo.shape, (30 + 89, 60 - 1 + 1 + 30))
        np.testing.assert_allclose(cfg.geo.steps, step)
        np.testing.assert_allclose([msh.x[30], msh.x[-1], msh.y[0]], [0, 1.5, 0], atol=1e-12)
        self.assertLess(abs(msh.y[-31] - 1), step / 2)
        self.assertEqual(cfg.sol.nt % 20, 0)
        self.assertTrue(0 <= cfg.sol.nt * cfg.dt - 5e-3 < 20 * cfg.dt)
        self.assertLess(abs(msh.x[cfg.src.origin[0][0]] - 0.3), step / 2)
        self.assertEqual([tuple(p) for p in cfg.prb][1][0], cfg.geo.shape[0] - 1)
        with tempfile.TemporaryDirectory() as directory:        # The deduced values are written
            path = pathlib.Path(directory) / 'copy.conf'
            cfg.write(path)
            copy = CfgSetup(path)
            self.assertEqual((copy.geo, copy.sol.nt, copy.src.origin[0]), (cfg.geo, cfg.sol.nt, cfg.src.origin[0]))

    def test_other_steps(self):
        self.assertEqual(grid_from_size((1., 2.), (0.1, 0.05), 'WWAA', 12), ((11, 65), (0.1, 0.05), (0, 12)))
        self.assertEqual(grid_from_size((1., 1., 0.5), 0.1, 'WWWWWA', 15)[0], (11, 11, 21))

    def test_errors(self):
        for message, text in (('replaces', 'size=(1., 1.)\nsteps=(0.01, 0.01)\nshape=(100, 100)\n'), ('either', 'size=(1., 1.)\n'), ('either', 'size=(1., 1.)\nsteps=(0.01, 0.01)\nfrequency=100\n'),
                              ('lengths', 'size=(1., -1.)\nfrequency=1000\n'), ('only used', 'frequency=1000\n'), ('duration', 'size=(1., 1.)\nfrequency=1000\n[solver]\nnt=10\nduration=1.\n'),
                              ('out of', 'size=(1., 1.)\nfrequency=1000\n[probes]\npositions=((2., 0.), )\n'), ('sequence', 'size=(1., 1.)\nfrequency=1000\n[probes]\npositions=(1., 0.)\n')):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                make_cfg('[geometry]\n' + text)

    def test_preview(self):
        """All the problems are found at once, with their date, and drawn."""
        shapes = ("immersed=[{'circle': 0.1, 'center': (0.5, 0.5), 'motion': {'velocity': (0., 90.), 'start': 1e-3}}, {'circle': 0.1, 'center': (0.75, 0.5)}, "
                  "{'polygon': ((-0.1, -0.02), (0.1, -0.02), (0.1, 0.02), (-0.1, 0.02)), 'center': (1.2, 0.5)}]\n")
        cfg = make_cfg(self.CONF % shapes)
        placement = Placement(cfg, build_mesh(cfg))
        self.assertEqual([(p.kind, p.shapes) for p in placement.problems], [('side', (0, )), ('obstacles', (0, 1)), ('thickness', (2, ))])
        # Its top is at 14 grid steps from the absorbing zone after a course of 0.4 m - 14 dx
        self.assertAlmostEqual(placement.problems[0].time, 5e-4 + (0.4 - 14 * min(cfg.geo.steps)) / 90, delta=6e-4)
        figure = draw(cfg, build_mesh(cfg), placement)
        self.assertIn('overlap' if 'overlap' in placement.problems[1].message else 'from each other', figure.get_supxlabel())
        plt.close('all')
        with mock.patch.object(plt, 'show'), contextlib.redirect_stdout(io.StringIO()) as out:
            preview(cfg, build_mesh(cfg))
        plt.close('all')
        self.assertEqual(out.getvalue().count('Problem'), 3)
        with self.assertRaises(PlacementError):
            FDTD(cfg, build_mesh(cfg), quiet=True, overwrite=True)

    def test_well_placed(self):
        cfg = make_cfg(self.CONF % "immersed={'ellipse': (0.2, 0.1), 'center': (0.8, 0.5), 'motion': {'rotation': 3000., 'start': 1e-3}}\n")
        with mock.patch.object(plt, 'show'), contextlib.redirect_stdout(io.StringIO()) as out:
            preview(cfg, build_mesh(cfg))
        plt.close('all')
        self.assertIn('well placed', out.getvalue())
        self.assertIn('at least 40 points', out.getvalue())


class TestObstacleDefaults(unittest.TestCase):
    """An obstacle created without boundary conditions had no wall: the simulation diverged."""

    def test_faces_are_walls(self):
        for ndim in (2, 3):
            obs = Obstacle((20, ) * ndim, (11, ) * ndim, env=(60, ) * ndim)
            self.assertEqual(obs.bc, 'WW' * ndim)
            self.assertEqual({f.bc for f in obs.faces}, {'W'})
        self.assertEqual(Obstacle((20, 20), (11, 11), env=(60, 60), bc='wvww').bc, 'WVWW')

    def test_same_mesh_as_explicit_walls(self):
        shape = 64, 64
        meshes = [CartesianGrid(shape, steps=(1., 1.), bc='WWWW', obstacles=[Obstacle((24, 24), (15, 15), env=shape, **bc)])
                  for bc in ({}, {'bc': 'WWWW'})]
        faces = [[(f.side, f.bc, f.origin, f.size) for f in msh.obstacles.faces] for msh in meshes]
        self.assertEqual(*faces)


@unittest.skipUnless(hasattr(cfdtd, 'thread_counts'), 'libfds > 1.2.1 is needed')
class TestThreadLimits(unittest.TestCase):
    """OMP_NUM_THREADS and the affinity of the process were ignored: all the processors were tried."""

    def counts(self, limit=None, before='pass'):
        env = {k: v for k, v in os.environ.items() if not k.startswith('OMP_')} | ({'OMP_NUM_THREADS': str(limit)} if limit else {})
        code = f'import os; {before}; from libfds import cfdtd; print(*cfdtd.thread_counts())'
        output = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, check=True).stdout
        return [int(n) for n in output.split()]

    def test_omp_num_threads(self):
        count = os.cpu_count()
        for limit, expected in ((1, [1]), (2, [1, 2]), (3, [1, 2, 3]), (4, [1, 2, 4])):
            if limit < count:
                with self.subTest(limit=limit):
                    self.assertEqual(self.counts(limit), expected)

    def test_no_limit(self):
        self.assertEqual(self.counts(before='os.cpu_count = lambda: 1'), [1])
        if not hasattr(os, 'sched_getaffinity') or len(os.sched_getaffinity(0)) == os.cpu_count():
            counts = self.counts()
            self.assertEqual((counts[0], counts[-1]), (1, max((os.cpu_count() - 1) // 2 * 2, 1)))

    def test_few_trials(self):
        """All the even numbers were tried: the first 160 iterations of the filter, every 500 iterations, with 64 processors."""
        counts = self.counts(before='os.cpu_count = lambda: 64; os.environ["OMP_NUM_THREADS"] = "64"')
        self.assertEqual(counts, [1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 62])

    @unittest.skipUnless(hasattr(os, 'sched_setaffinity') and os.cpu_count() > 2, 'Linux only')
    def test_affinity(self):
        self.assertEqual(self.counts(before='os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])'), [1, 2])


if __name__ == '__main__':
    unittest.main()
