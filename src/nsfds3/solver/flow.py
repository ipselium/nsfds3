#! /usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Copyright © 2026 Cyril Desjouy <cyril.desjouy@univ-lemans.fr>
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
# Creation Date : 2026-12-23
"""
Flows described in the configuration file: uniform flow, driving force, moving walls, and initial fields.
"""

import numpy as np

from nsfds3.cpgrid import utils as cputils
from nsfds3.solver.immersed import flow_around
from nsfds3.utils import misc

SIDES = ('left', 'right', 'front', 'back', 'bottom', 'top')


class Flow:
    """Section `[flow]` of the configuration.

    Parameters
    ----------
    velocity: tuple, optional
        Velocity of the uniform flow [m/s]. It is the initial velocity, and that of the fluid that enters through the
        absorbing zones.
    acceleration: tuple, optional
        Driving force per unit of mass [m/s^2]. Equivalent to a pressure gradient -rho * acceleration.
    acceleration_frequency: float, optional
        Frequency of the driving force [Hz], which follows a cosine. Constant if 0.
    walls: dict, optional
        Velocity [m/s] of the moving walls: {'left'|'right'|'front'|'back'|'bottom'|'top': velocity, ...}
    walls_frequency: float, optional
        Frequency of the walls [Hz], whose velocity follows a cosine. Constant if 0.
    initial: str, optional
        Name of a python function that returns the initial velocities and acoustic pressure
    file: path, optional
        Python file that contains this function
    """

    def __init__(self, velocity=None, acceleration=None, acceleration_frequency=0., walls=None, walls_frequency=0.,
                 initial=None, file=None, geo=None, vsc=True):

        ndim = len(geo.shape)
        self.velocity = self._vector('velocity', velocity, ndim)
        self.acceleration = self._vector('acceleration', acceleration, ndim)
        self.acceleration_frequency = acceleration_frequency
        self.walls_frequency = walls_frequency
        self.initial = initial
        self.file = file

        if not isinstance(walls or {}, dict):
            raise ValueError("flow: walls must be given as {'back': (10, 0), ...}")
        self.walls = {side: self._vector(side, v, ndim) for side, v in (walls or {}).items()}
        for side, value in self.walls.items():
            if side not in SIDES[:2 * ndim]:
                raise ValueError(f'flow: {side} is not a side of the domain. Must be one of {", ".join(SIDES[:2 * ndim])}')
            if geo.bc[SIDES.index(side)] != 'W':
                raise ValueError(f'flow: {side} is not a wall, and can not move')
            if value and value[SIDES.index(side) // 2]:
                raise ValueError(f'flow: {side} wall can only move along itself')
        self.walls = {side: value for side, value in self.walls.items() if value}
        if self.walls and not vsc:
            raise ValueError('flow: moving walls have no effect without `viscous fluxes`')
        if self.walls and geo.curvname:
            raise ValueError('flow: moving walls are not available on curvilinear grids')
        if initial and self.function is None:
            raise ValueError(f'flow: function {initial} not found. Its python file must be given by `file` in [geometry]')

    @staticmethod
    def _vector(name, value, ndim):
        """Return a tuple of floats, or None if it is null."""
        if value is None:
            return None
        if not isinstance(value, (tuple, list)) or len(value) != ndim or not all(isinstance(v, (int, float)) for v in value):
            raise ValueError(f'flow: {name} must be a tuple of {ndim} numbers')
        return tuple(float(v) for v in value) if any(value) else None

    @property
    def function(self):
        """Function that returns the initial fields. Only its name is kept, so that the configuration can be saved."""
        return cputils.get_func(self.file, self.initial) if self.initial and self.file else None

    def __bool__(self):
        return bool(self.velocity or self.acceleration or self.walls or self.initial)

    def __eq__(self, other):
        """Report whether self and other are the same."""
        return misc.are_equals(self, other, attrs=['velocity', 'acceleration', 'acceleration_frequency', 'walls',
                                                   'walls_frequency', 'initial'])

    def __str__(self):
        s = '\n[Flow]'
        s += f'\n\t- Uniform velocity      : {self.velocity}'
        s += f'\n\t- Acceleration          : {self.acceleration} ({self.acceleration_frequency} Hz)'
        s += f'\n\t- Moving walls          : {self.walls} ({self.walls_frequency} Hz)'
        s += f'\n\t- Initial fields        : {self.initial}'
        return s

    __repr__ = __str__

    def fields(self, cfg, msh):
        """Return the initial fields, by name: vx, vy[, vz], and p."""
        names = ('vx', 'vy', 'vz')[:msh.ndim]
        if self.initial:
            names += ('p', )
            values = self.function(cfg, msh)
            if len(values) != len(names):
                raise ValueError(f'{self.initial} must return {", ".join(names)}')
        else:
            values = self.velocity or ()
            if self.velocity and cfg.geo.immersed:
                values = flow_around(cfg, msh, self.velocity)
        return {name: np.array(np.broadcast_to(np.asarray(value, dtype=float), msh.shape)) for name, value in zip(names, values)}


class Driver:
    """Act on the fields of the solver at each iteration.

    Parameters
    ----------
    flow: Flow
        Description of the flow
    msh: CartesianGrid, CurvilinearGrid
        Grid used for the simulation
    csolver: cFdtd
        Solver
    dt: float
        Time step
    immersed: ImmersedWalls, optional
        Obstacles that do not coincide with the grid
    """

    def __init__(self, flow, msh, csolver, dt, immersed=None):
        self.flow, self.dt = flow, dt
        names = ('r', 're', 'ru', 'rv', 'rw')[:2 + msh.ndim]
        self.r, self.re, *self.momentum = [np.asarray(getattr(csolver, name)) for name in names]

        # The fluid only: nothing must move inside the obstacles
        self.fluid, self.immersed = 1., immersed
        if flow.acceleration and len(msh.obstacles):
            self.fluid = np.ones(msh.shape)
            for obs in msh.obstacles:
                self.fluid[tuple(slice(c[0] + 1, c[1]) for c in obs.cn)] = 0

        self.walls = []
        for side, velocity in flow.walls.items():
            axis, last = divmod(SIDES.index(side), 2)
            index = []
            for i, n in enumerate(msh.shape):
                if i == axis:
                    index.append(slice(n - 1, n) if last else slice(0, 1))
                else:
                    # Edges shared with another wall do not move
                    index.append(slice(int(msh.bc[2 * i] == 'W'), n - int(msh.bc[2 * i + 1] == 'W')))
            index = tuple(index)
            free = np.ones(msh.shape, dtype=bool)
            for obs in msh.obstacles:
                free[tuple(slice(c[0], c[1] + 1) for c in obs.cn)] = False
            self.walls.append((index, free[index], velocity))

    def push(self, it):
        """Apply the driving force during one time step."""
        if not self.flow.acceleration:
            return
        phase = np.cos(2 * np.pi * self.flow.acceleration_frequency * (it - 0.5) * self.dt)
        fluid = self.fluid * self.immersed.fluid if self.immersed else self.fluid        # These obstacles can move
        mass = self.r * fluid
        for momentum, acceleration in zip(self.momentum, self.flow.acceleration):
            if acceleration:
                impulse = acceleration * phase * self.dt
                self.re += impulse * (momentum * fluid + impulse / 2 * mass)
                momentum += impulse * mass

    def move_walls(self, it):
        """Give their velocity to the walls, which are stopped by the solver."""
        phase = np.cos(2 * np.pi * self.flow.walls_frequency * it * self.dt)
        for index, free, velocity in self.walls:
            r, change = self.r[index], 0
            for momentum, v in zip(self.momentum, velocity):
                new = np.where(free, r * v * phase, momentum[index])
                change = change + (new**2 - momentum[index]**2) / r
                momentum[index] = new
            self.re[index] += change / 2
