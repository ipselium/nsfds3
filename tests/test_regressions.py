#! /usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Non-regression tests of the solver. Run them with::

    python -m unittest tests/test_regressions.py
"""

import os
import pathlib
import tempfile
import unittest

# CfgSetup writes in ~/.nsfds3 : keep user files safe
_HOME = tempfile.TemporaryDirectory()
os.environ['HOME'] = _HOME.name

import numpy as np

from libfds.cfdtd import cFdtd
from nsfds3.cpgrid import CartesianGrid, CurvilinearGrid, Obstacle, build_mesh
from nsfds3.cpgrid.utils import GridError
from nsfds3.solver import CfgSetup, FDTD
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


class WallSource(unittest.TestCase):

    sides = ('left', 'right', 'front', 'back', 'bottom', 'top')

    def radiate(self, ndim, side, n, distance, amplitude):
        margin = 25 if ndim == 2 else 14
        i = self.sides.index(side)
        size = [21, ] * ndim
        size[i // 2] = 11
        shape = tuple(s + 2 * margin for s in size)
        bc = ['W'] * (2 * ndim)
        bc[i] = 'V'
        obs = Obstacle((margin, ) * ndim, tuple(size), env=shape, bc=''.join(bc))
        getattr(obs, f'face_{side}').set_source(lambda t: amplitude * np.sin(2 * np.pi * 12 * t), profile='sine')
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
            level, solver = self.radiate(3, side, 16, 5, 0.1)
            levels.append(level)
            # Other boundary conditions must still be applied (before filtering)
            solver.efluxes_integrate()
            ru = np.array(solver.ru)
            self.assertEqual(abs(ru[0]).max() + abs(ru[-1]).max(), 0)
        self.assertGreater(min(levels), 1)
        self.assertLess(max(levels) / min(levels) - 1, 0.05)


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


class Resume(unittest.TestCase):
    """A resumed simulation must give the same results as a continuous one."""

    def simulate(self, directory, nt, save, options=''):
        cfg = make_cfg('[geometry]\nshape=(96, 96)\nsteps=(1., 1.)\nbc=WWWW\n' + options +
                       f'[solver]\nnt={nt}\nns=10\nresume=True\nsave fields={save}\n'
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

    def check(self, save, stop, start, options=''):
        dir1, dir2 = (tempfile.mkdtemp(dir=_HOME.name) for _ in range(2))
        self.simulate(dir1, stop, save, options)
        it, resumed = self.simulate(dir1, 40, save, options)
        _, ref = self.simulate(dir2, 40, save, options)
        self.assertEqual(it, start)
        self.assertLess(abs(np.array(resumed.csolver.p) - np.array(ref.csolver.p)).max(), 1e-6)
        self.assertLess(abs(self.probes(resumed) - self.probes(ref)).max(), 1e-6)

    def test_resume(self):
        self.check(True, 20, 20)
        self.check(False, 20, 20)

    def test_resume_between_two_saves(self):
        self.check(True, 25, 20)
        self.check(False, 25, 25)

    def test_resume_with_wall_source(self):
        self.check(True, 20, 20, options='name=single_source\n')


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

    def test_fd_coefficients(self):
        for value, expected in zip(fd_coefficients().values(), (1/12, -2/3, 2/3, -1/12)):
            self.assertAlmostEqual(value, expected)


if __name__ == '__main__':
    unittest.main()
