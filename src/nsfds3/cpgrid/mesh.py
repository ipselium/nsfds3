#! /usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Copyright © 2016-2023 Cyril Desjouy <cyril.desjouy@univ-lemans.fr>
#
# This file is part of nsfds3
#
# nsfds3 is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# nsfds3 is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with nsfds3. If not, see <http://www.gnu.org/licenses/>.
#
# Creation Date : 2022-06-17 - 15:22:15
"""
The `mesh` module provides tools to build meshes:

    * :py:func:`build_mesh`: Factory function to build a mesh grid from a given configuration
    * :py:class:`CartesianGrid`: Build cartesian grid
    * :py:class:`CurvilinearGrid`: Build curvilinear grid
"""

import itertools
import re
import numpy as np
from rich import print
from nsfds3.cpgrid.cdomain import ComputationDomains
from nsfds3.cpgrid.geometry import ObstacleSet
from nsfds3.cpgrid import utils
from nsfds3.cpgrid.utils import GridError
import nsfds3.graphics as graphics

from libfds.cmaths import curvilinear2d_trans, curvilinear3d_trans
from libfds.cmaths import curvilinear2d_metrics, curvilinear3d_metrics


def _restore_wall_sources(msh, obstacles):
    """Set wall sources of a mesh loaded from a file (functions are dropped by pickle)."""
    for old, new in zip(msh.obstacles, obstacles):
        for f_old, f_new in zip(old.faces, new.faces):
            if hasattr(f_new, 'source_function'):
                f_old.set_source(f_new.source_function, f_new.source_profile, f_new.source_alpha)


def _is_up_to_date(msh, curvfunc):
    """Report whether a mesh loaded from a file is valid, and still corresponds to the curvilinear transformation.

    The configuration only refers to the transformation by its name: its code may have changed."""

    # Meshes made by nsfds3 <= 1.2.0 were not all checked
    try:
        msh.check_domains()
    except GridError:
        return False

    if curvfunc is None:
        return True

    # Meshes made by nsfds3 <= 1.1.0 have wrong metrics at periodic boundaries
    if 'P' in msh.bc and not getattr(msh, 'periodic_metrics', False):
        return False

    axes = (msh.x, msh.y) if msh.ndim == 2 else (msh.x, msh.y, msh.z)
    coords = curvfunc(*np.meshgrid(*axes, indexing='ij'))
    return all(np.array_equal(new, old) for new, old in zip(coords, msh.paxis))


def build_mesh(cfg):
    """Return Grid from :py:class:`nsfds3.solver.CfgSetup` configuration."""
    if not cfg.geo.force:
        if cfg.has_grid_backup:
            msh = cfg.get_grid_backup()
            if _is_up_to_date(msh, getattr(cfg.geo, 'curvfunc', None)):
                _restore_wall_sources(msh, cfg.geo.obstacles)
                if not cfg.quiet:
                    print(f'Got [bold bright_cyan]existing {type(msh).__name__}[/] for this configuration. Skip grid generation...')
                return msh
            if not cfg.quiet:
                print('[bold bright_magenta]Existing grid is wrong, or curvilinear transformation has changed. Grid is generated again...')

    if getattr(cfg.geo, 'curvfunc', None):
        return CurvilinearGrid.from_cfg(cfg)

    msh = CartesianGrid.from_cfg(cfg)
    if cfg.geo.immersed:
        msh.outlines, msh.solids = cfg.geo.outlines, cfg.geo.solids     # Only used to draw them
    return msh


class CartesianGrid:
    """Build cartesian grid

    Parameters
    ----------
    shape : tuple
        Size of the domain. Must be a tuple with 2 or 3 int objects.
    steps : tuple, optional
        Spatial steps. Must be a tuple with 2 or 3 float objects.
    origin : tuple, optional
        Origin of the grid. Must be a tuple with 2 or 3 int objects.
    bc : {'[APW][APW][APW][APW][[APW][APW]]'}, optional
        Boundary conditions. Must be a 4 or 6 characters string corresponding to
        left, right, front, back, bottom, and top boundaries, respectively.
        A stands for non reflecting boundary, W for non slip condition, and P for
        periodic boundary.
    obstacles : list of :py:class:`nsfds3.cpgrid.Obstacle`, optional
        List of :py:class:`nsfds3.cpgrid.Obstacle` objects in the computation domain.
    bz_n : int, optional
        Number of points of the absorbing area (only if 'A' in `bc`).
    bz_stretch_factor : float, optional
        Factor reach at the end of the stretching zone
    bz_stretch_order : float, optional
        Order of the streching function
    stencil : int, optional
        Size of the finite difference stencil [obsolete].
    stretch : dict, optional
        {side: (index, rate), ...}: from this index to this side (left, right, front, back, bottom, top), each step is
        larger than the previous one by this rate. It replaces the stretching of the absorbing zone of this side.

    Note
    ----
    One can override make_grid() method to customize (x, y, z)

    See also
    --------
    :py:func:`nsfds3.cpgrid.build_mesh`
    :py:class:`nsfds3.cpgrid.CurvilinearGrid`
    :py:class:`nsfds3.cpgrid.TestCases`
    """

    mesh_type = "Cartesian"

    def __init__(self, shape, steps=None, origin=None, bc=None, obstacles=None,
                 bz_n=20, bz_stretch_factor=2, bz_stretch_order=3, bz_filter_order=3.,
                 stencil=11, free=True, stretch=None):

        self.obstacles = [] if obstacles is None else obstacles
        self.bz_n = bz_n
        self.bz_stretch_factor = bz_stretch_factor
        self.bz_stretch_order = bz_stretch_order
        self.bz_filter_order = bz_filter_order
        self.stencil = stencil
        self.free = free
        self.shape, self.steps, self.origin, self.bc = utils.parse_geo(shape, steps, origin, bc, bz_n)
        self.stretch = utils.parse_stretch(stretch, self.shape)

        self.ndim = len(shape)
        self._set_attributes(('nx', 'ny', 'nz'), self.shape)
        self._set_attributes(('dx', 'dy', 'dz'), self.steps)

        self.obstacles = ObstacleSet(self.shape, self.bc, self.obstacles, stencil=self.stencil)

        self.make_grid()
        self._set_axis_flags()
        self.find_subdomains()

        def bounds(i, ax, bound):
            b1 = [bound[0] if i == s else slice(None) for s in range(len(ax.shape))]
            b2 = [bound[1] if i == s else slice(None) for s in range(len(ax.shape))]
            return ax[tuple(b1)].min(), ax[tuple(b2)].max()

        self.domain_limits = [(axe.min(), axe.max()) for axe in self.paxis]
        self.buffer_limits = [bounds(i, ax, bound) for i, (ax, bound) in
                              enumerate(zip(self.paxis, utils.buffer_bounds(self.bc, self.bz_n)))]


    @classmethod
    def from_cfg(cls, cfg):
        """Build grid from configuration."""
        args, kwargs = cfg.geo.args
        return cls(*args, **kwargs)

    def _set_attributes(self, names, values):
        """Helper method to set attributes."""
        _ = [setattr(self, attr, val) for attr, val in zip(names, values)]

    def _set_axis_flags(self):
        """Set flag to specify if axis has regular (s) or irregular (v) spacing."""
        self.flag_x = 's' if np.allclose(np.diff(self.x), self.dx) else 'v'
        self.flag_y = 's' if np.allclose(np.diff(self.y), self.dy) else 'v'
        if self.ndim == 3:
            self.flag_z = 's' if np.allclose(np.diff(self.z), self.dz) else 'v'

    def find_subdomains(self):
        """Divide the computation domain into subdomains."""

        self._computation_domains = ComputationDomains(self.shape, self.obstacles,
                                                       self.bc, self.bz_n, self.stencil,
                                                       free=self.free)

        self.bounds = self._computation_domains.bounds
        self.buffer = self._computation_domains.buffer
        self.cdomains = self._computation_domains.cdomains
        self.xdomains = self._computation_domains.xdomains
        self.ydomains = self._computation_domains.ydomains
        if self.ndim == 3:
            self.zdomains = self._computation_domains.zdomains

    def check_domains(self):
        """Raise GridError if the domain can't be computed with these subdomains."""
        self._computation_domains.check()

    @property
    def stretched_axis(self):
        """Return a string specifying the axis that are not regularly spaced."""
        s = ''
        if self.flag_x == 'v':
            s += 'x'
        if self.flag_y == 'v':
            s += 'y'
        if self.ndim == 3:
            if self.flag_z == 'v':
                s += 'z'
        return ' & '.join(list(s))

    @property
    def paxis(self):
        """Physical axis."""
        if self.ndim == 3:
            return self.xp, self.yp, self.zp
        return self.xp, self.yp

    @property
    def axis(self):
        """Numerical axis."""
        if self.ndim == 3:
            return self.x, self.y, self.z
        return self.x, self.y

    @property
    def distortion(self):
        """Ratio between the time step allowed by a regular grid (min(steps) for all axes), and by this one.

        Note
        ----
        `dt` is calculated with `steps`, which are not the distances between the points of a curvilinear grid.
        In terms of stability, the cfl is multiplied by this ratio.
        """
        names = 'xyz'[:self.ndim]
        if hasattr(self, 'dx_du'):
            rows = [[getattr(self, f'd{ax}_d{v}') for v in 'uvw'[:self.ndim]] for ax in names]
        else:
            rows = [[float(i == j) for j in range(self.ndim)] for i in range(self.ndim)]
        rows = [[v / d for v in row] for row, d in zip(rows, self.steps)]

        # Largest norm of (+-) grad(x)/dx (+-) grad(y)/dy (+-) grad(z)/dz
        worst = 0
        for signs in itertools.product((1, -1), repeat=self.ndim - 1):
            total = [sum(s * row[i] for s, row in zip((1, ) + signs, rows)) for i in range(self.ndim)]
            worst = max(worst, float(np.max(np.sqrt(sum(np.square(t) for t in total)))))

        return worst * min(self.steps) / np.sqrt(self.ndim)

    def get_obstacles(self):
        """Get obstacles coordinates."""
        return [o.cn for o in self.obstacles]

    def make_grid(self):
        """Build grid."""
        stretch = 1 + max(self.bz_stretch_factor - 1, 0)  * np.linspace(0, 1, self.bz_n) ** self.bz_stretch_order

        self.x = np.arange(self.nx, dtype=float) - int(self.nx/2)
        self.y = np.arange(self.ny, dtype=float) - int(self.ny/2)

        if self.bc[0] == 'A':
            self.x[:self.bz_n] *= stretch[::-1]
        if self.bc[1] == 'A':
            self.x[-self.bz_n:] *= stretch

        if self.bc[2] == 'A':
            self.y[:self.bz_n] *= stretch[::-1]
        if self.bc[3] == 'A':
            self.y[-self.bz_n:] *= stretch

        self.x *= self.dx
        self.y *= self.dy

        sides = getattr(self, 'stretch', None) or {}
        if sides:
            self.x = utils.stretch_axis(self.x, self.dx, sides.get('left'), sides.get('right'))
            self.y = utils.stretch_axis(self.y, self.dy, sides.get('front'), sides.get('back'))

        self.x -= self.x[self.origin[0]]
        self.y -= self.y[self.origin[1]]

        if self.ndim == 3:
            self.z = np.arange(self.nz, dtype=float) - int(self.nz/2)
            if self.bc[4] == 'A':
                self.z[:self.bz_n] *= stretch[::-1]
            if self.bc[5] == 'A':
                self.z[-self.bz_n:] *= stretch
            self.z *= self.dz
            if sides:
                self.z = utils.stretch_axis(self.z, self.dz, sides.get('bottom'), sides.get('top'))
            self.z -= self.z[self.origin[2]]

        if self.ndim == 3:
            self.xp, self.yp, self.zp = np.meshgrid(self.x, self.y, self.z, indexing='ij')
        else:
            self.xp, self.yp = np.meshgrid(self.x, self.y, indexing='ij')

    def show(self, **kwargs):
        """Plot grid.

        todo :
            - BC profiles
        """
        viewer = graphics.MeshViewer(self)
        viewer.show(**kwargs)

    def __str__(self):

        s = f"* {type(self).__name__} : \n"
        s += f"\t- Grid                : {'x'.join(str(n) for n in self.shape)} points grid\n"
        s += f'\t- boundary conditions : {self.bc}\n'
        s += f"\t- Spatial step        : ({', '.join(str(n) for n in self.steps)})\n"
        s += f"\t- Origin              : ({', '.join(str(n) for n in self.origin)})\n"
        if 'A' in self.bc:
            s += '\t* Buffer zone  :\n'
            s += f'\t\t* Number of points : {self.bz_n}\n'
            s += f'\t\t* Stretch factor   : {self.bz_stretch_factor}\n'
            s += f'\t\t* Stretch order    : {self.bz_stretch_order}\n'
            s += f'\t\t* Stretched axis   : {self.stretched_axis}\n\n'
        if self.obstacles:
            s += f"\t- Obstacles           : {self.obstacles}\n"
        if hasattr(self, 'curvfunc'):
            s += f"\t- Curvilinear         : {self.curvfunc}\n"
        return s

    def __repr__(self):
        return self.__str__()


class CurvilinearGrid(CartesianGrid):
    """Build curvilinear grid

    Parameters
    ----------
    shape: tuple
        Size of the domain. Must be a tuple with 2 or 3 int objects.
    steps: tuple, optional
        Spatial steps. Must be a tuple with 2 or 3 float objects.
    origin: tuple, optional
        Origin of the grid. Must be a tuple with 2 or 3 int objects.
    bc: {'[APW][APW][APW][APW][[APW][APW]]'}, optional
        Boundary conditions. Must be a 4 or 6 characters string corresponding to
        left, right, front, back, bottom, and top boundaries, respectively.
        A stands for non reflecting boundary, W for non slip condition, and P for
        periodic boundary.
    obstacles : list of :py:class:`nsfds3.cpgrid.Obstacle`, optional
        List of :py:class:`nsfds3.cpgrid.Obstacle` objects in the computation domain.
    curvfunc: func
        Function to operate curvilinear transformation
    bz_n: int, optional
        Number of points of the absorbing area (only if 'A' in `bc`).
    bz_stretch_factor: float, optional
        Factor reach at the end of the stretching zone
    bz_stretch_order: float, optional
        Order of the streching function
    stencil: int, optional
        Size of the finite difference stencil (used by :py:mod:`nsfds3`).

    See also
    --------
    :py:func:`nsfds3.cpgrid.build_mesh`
    :py:class:`nsfds3.cpgrid.CurvilinearGrid`
    :py:class:`nsfds3.cpgrid.TestCases`
    """

    mesh_type = "Curvilinear"

    def __init__(self, shape, steps=None, origin=None, bc=None, obstacles=None,
                 curvfunc=None, 
                 bz_n=20, bz_stretch_factor=2, bz_stretch_order=3, bz_filter_order=3.,
                 stencil=11, free=True):

        if curvfunc:
            self.curvfunc = curvfunc
        else:
            self.curvfunc = self._curvfunc

        super().__init__(shape, steps=steps, origin=origin, bc=bc, obstacles=obstacles,
                         bz_n=bz_n, bz_stretch_factor=bz_stretch_factor, bz_stretch_order=bz_stretch_order,
                         bz_filter_order=bz_filter_order, stencil=stencil, free=free)

        self.check_metrics()

    @staticmethod
    def _curvfunc(*args):
        return tuple([v.copy() for v in args])

    @property
    def _periodic_pad(self):
        """Number of points to add on each side of the axes to derive periodically."""
        return [(self.stencil // 2, ) * 2 if self.bc[2*i] == 'P' else (0, 0) for i in range(self.ndim)]

    def _curvilinear_trans(self, func, pcoords, ncoords):
        """Return Jacobian and metrics. Periodic axes are extended to use the same scheme as the solver."""
        if 'P' not in self.bc:
            return [np.array(v) for v in func(*pcoords, *ncoords)]

        pad = self._periodic_pad
        axes = [np.concatenate([ax[0] - d * np.arange(n, 0, -1), ax, ax[-1] + d * np.arange(1, n + 1)])
                for ax, d, (n, _) in zip((self.x, self.y, getattr(self, 'z', None)), self.steps, pad)]
        ncoords_ext = np.meshgrid(*axes, indexing='ij')
        # Only the displacement of the points is periodic, except if the grid is closed on itself
        pcoords_ext = [np.pad(p, pad, mode='wrap') if self._is_closed(ax, pcoords) else ne + np.pad(p - n, pad, mode='wrap')
                       for ax, (ne, p, n) in enumerate(zip(ncoords_ext, pcoords, ncoords))]
        inner = tuple(slice(n, n + size) for (n, _), size in zip(pad, self.shape))
        return [np.array(v)[inner].copy() for v in func(*pcoords_ext, *ncoords_ext)]

    def make_grid(self):
        """Make curvilinear grid.

        Note
        ----

        (x, y, z) define numerical grid
        (u, v, w) define physical grid
        """

        super().make_grid()
        self.periodic_metrics = True

        # Pysical coordinates & Jacobian
        if self.ndim == 3:
            x, y, z = np.meshgrid(self.x, self.y, self.z, indexing='ij')
            self.xp, self.yp, self.zp = self.curvfunc(x, y, z)
            self._check_periodicity((self.xp, self.yp, self.zp), (x, y, z))
            J = self._curvilinear_trans(curvilinear3d_trans, (self.xp, self.yp, self.zp), (x, y, z))
            self.J, self.dx_du, self.dx_dv, self.dx_dw, self.dy_du, self.dy_dv, self.dy_dw, self.dz_du, self.dz_dv, self.dz_dw = J
        else:
            x, y = np.meshgrid(self.x, self.y, indexing='ij')
            self.xp, self.yp = self.curvfunc(x, y)
            self._check_periodicity((self.xp, self.yp), (x, y))
            J = self._curvilinear_trans(curvilinear2d_trans, (self.xp, self.yp), (x, y))
            self.J, self.dx_du, self.dx_dv, self.dy_du, self.dy_dv = J

        if not (np.min(self.J) > 0 or np.max(self.J) < 0):
            raise GridError('Curvilinear transformation folds the grid: its jacobian must not change sign')

    def _is_closed(self, ax, pcoords, ratio=3):
        """Report whether the grid is closed on itself along a periodic axis (around a cylinder for example): the
        distance between the last points and the first ones is similar to that between two consecutive points."""
        if self.bc[2*ax] != 'P':
            return False
        gap = np.sqrt(sum((p.take(0, axis=ax) - p.take(-1, axis=ax))**2 for p in pcoords))
        dist = np.sqrt(sum(np.diff(p, axis=ax)**2 for p in pcoords))
        return bool(np.all(gap < ratio * dist.max(axis=ax)) and np.all(gap > dist.min(axis=ax) / ratio))

    def _check_periodicity(self, pcoords, ncoords, ratio=3):
        """The displacement of the points must be periodic along the periodic axes : it can't change more
        between the last point and the first one than between two consecutive points. The grid can also be closed."""
        for ax in (i for i in range(self.ndim) if self.bc[2*i] == 'P' and not self._is_closed(i, pcoords)):
            for p, n in zip(pcoords, ncoords):
                shift = p - n
                jump = np.abs(shift.take(0, axis=ax) - shift.take(-1, axis=ax)).max()
                if jump > ratio * np.abs(np.diff(shift, axis=ax)).max() + 1e-6 * min(self.steps):
                    raise GridError(f"Curvilinear transformation is not periodic along {'xyz'[ax]}: the displacement "
                                    "of the points must be the same on both sides of a periodic domain, or "
                                    "the grid must be closed (without repeating the first points)")

    def check_metrics(self, rtol=1e-8):
        """Check metrics."""
        msg = f'Warning : Metric invariants > {rtol}\n'

        s = tuple(slice(self.bz_n if self.bc[2*i] == 'A' else 0,
                        -self.bz_n if self.bc[2*i+1] == 'A' else None) for i in range(self.ndim))

        names = ['J', 'dx_du', 'dx_dv', 'dy_du', 'dy_dv']
        func = curvilinear2d_metrics
        if self.ndim == 3:
            names = ['J', 'dx_du', 'dx_dv', 'dx_dw', 'dy_du', 'dy_dv', 'dy_dw', 'dz_du', 'dz_dv', 'dz_dw']
            func = curvilinear3d_metrics

        pad = self._periodic_pad
        inner = tuple(slice(n, -n if n else None) for n, _ in pad)
        invariants = func(*[np.pad(getattr(self, name)[s], pad, mode='wrap').copy() for name in names])
        invariants = [np.asarray(inv)[inner] for inv in invariants]

        self.invariants = [np.max(np.abs(inv[self.buffer.sn])) for inv in invariants]
        self.invariants_error = [inv * 100 / dn for inv, dn in zip(self.invariants, self.steps)]
        if not np.allclose(np.array(self.invariants), 0., rtol=rtol):
            inv = [f'Max {ax}-invariant: {inv} [{e:.4f} % error]\n' 
                   for ax, inv, e in zip(('x', 'y', 'z'), self.invariants, self.invariants_error)]
            msg += ''.join(inv)
            print('[bold bright_magenta]' + msg)

    def __getstate__(self):
        attributes = self.__dict__.copy()
        if hasattr(self, 'curvfunc'):
            del attributes['curvfunc']
        # can't picke external function, so delete it from instance...
        return attributes


if __name__ == "__main__":

    from nsfds3.cpgrid import TestCases

    shape = 256, 128
    steps = 1e-4, 1e-4
    origin = 32, 32
    bc = 'WWWW'

    obstacles = TestCases.single(shape)
    mesh = CartesianGrid(shape, steps=steps, origin=origin, obstacles=obstacles, bc=bc)
    mesh.show(dpi=900)
