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
# Creation Date : 2022-06-09 - 23:00:01
"""
-----------

Some tools for cpgrid.

-----------
"""

import math
import re
import os
import sys
import types
import pathlib
import importlib
import numpy as _np
from .templates import TestCases as _tc


_modules = {}


def _load_module(file):
    """Python file given by the user. Two files can have the same name: they are identified by their path, and are executed again
    if they have changed."""
    file = file.resolve()
    content = file.read_bytes()     # Its date is not enough: it can be the same after two close modifications
    version, module = _modules.get(file, (None, None))
    if version != content:
        module = None
    if str(file.parent) not in sys.path:
        sys.path.append(str(file.parent))

    # The saved configurations refer to this module by its name, which can already be that of another library
    known = sys.modules.get(file.stem)
    name = file.stem if known is None or hasattr(known, '_nsfds3_file') or getattr(known, '__file__', None) == str(file) else f'nsfds3_{file.stem}'
    if module is not None:
        sys.modules[name] = module
        return module

    module = types.ModuleType(name)
    module.__file__ = module._nsfds3_file = str(file)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        exec(compile(content, str(file), 'exec'), module.__dict__)
    except BaseException:
        del sys.modules[name]
        if previous is not None:
            sys.modules[name] = previous
        raise
    _modules[file] = content, module
    return module


def func_from_module(module, name):
    """Function of a saved configuration. See :py:class:`nsfds3.utils.files.Pickler`."""
    return getattr(importlib.import_module(module), name)


def find_func(file, name, option):
    """Same as `get_func`, but raise ValueError if the function `name`, given by `option`, is not found."""
    func = get_func(file, name)
    if not callable(func):
        path = pathlib.Path(file).with_suffix('.py')
        where = f'in {path}' if path.is_file() else 'among the examples of nsfds3 (no python file is given by `file`, or it does not exist)'
        raise ValueError(f'{option}: function {name} not found {where}')
    return func


def get_func(file, name):
    """Get function from python file. If not found, fallback to
    nsfds3.cpgrid.templates or None.
    """

    if not file:
        return None

    file = pathlib.Path(file)
    if os.path.isfile(file.with_suffix('.py')):
        custom = _load_module(file.with_suffix('.py'))
    else:
        custom = _tc

    return getattr(custom, name, None)


class GridError(Exception):
    """Exception raised when the grid can't be computed.

    Attributes
    ----------
    kind : str
        'gap' (not enough points between two walls), 'periodic', 'overlap', or '' for the other errors.
    axis : int or None
        Axis along which the problem has been found.
    location : tuple or None
        First and last points concerned along each axis: ((x0, x1), (y0, y1)[, (z0, z1)]).
    """

    def __init__(self, message='', kind='', axis=None, location=None):
        super().__init__(message)
        self.kind = kind
        self.axis = axis
        self.location = location


def sign(x):
    """Returns the sign of x."""
    return -1 if x < 0 else 1


def parse_shape(shape):
    """Parse shape."""
    max_int16 = _np.iinfo(_np.int16).max
    if len(shape) not in (2, 3):
        raise ValueError('shape: inconsistent dimension')
    if any(s > max_int16 for s in shape):
        raise GridError(f'shape: At least one dimension exceeds {max_int16}')
    return shape


def parse_bc(shape, bc):
    """Parse boundary condition."""
    regex = [
        r'[^P]P..', 
        r'P[^P]..', 
        r'[^P]P....', 
        r'P[^P]....',
        r'..[^P]P', 
        r'..P[^P]', 
        r'..[^P]P..', 
        r'..P[^P]..',
        r'....[^P]P', 
        r'....P[^P]',
        ]

    if bc is None:
        bc = 'W' * len(shape) * 2

    if not isinstance(bc, str):
        raise ValueError('bc: str expected')
    else:
        bc = bc.upper()

    if len(bc) != 2 * len(shape):
        raise ValueError(f'bc: dim {len(2*shape)} expected')

    if not re.match(r'^[APW]*$', bc):
        raise ValueError(f"bc: must be combination of {2 * len(shape)} chars among 'APW'!")

    if any(re.match(r, bc) for r in regex):
        msg = "bc: 'P' must be on both sides of the domain,"
        msg += " i.e. '(PP....)'|'(..PP..)'|'(....PP)'"
        raise ValueError(msg)

    return bc


def parse_steps(shape, steps):
    """Parse spacial steps."""
    if steps is None:
        steps = (1., ) * len(shape)

    if not isinstance(steps, tuple):
        raise ValueError('steps: tuple expected')

    if len(steps) != len(shape):
        raise ValueError(f'steps: length {len(shape)} expected')

    if any(dn < 1e-6 for dn in steps):
        raise ValueError(f'steps: must be >= 1e-6')
    return steps


def parse_origin(shape, origin, bc, bz_n):
    """Parse origin of the domain."""
    if origin is None:
        origin = tuple([bz_n if bc[2*i] == "A" else 0 for i in range(len(shape))])

    if not isinstance(origin, tuple):
        raise ValueError('origin: tuple expected')

    if len(origin) != len(shape):
        raise ValueError(f'origin: length {len(shape)} expected')

    if any(not 0 <= i0 < N for i0, N in zip(origin, shape)):
        raise ValueError(f'origin: {origin} is out of bounds, indices of a point of the grid expected')

    return origin


def parse_geo(shape, steps, origin, bc, bz_n):
    """Check shape, origin, bc, and buffer zone."""
    shape = parse_shape(shape)
    steps = parse_steps(shape, steps)
    bc = parse_bc(shape, bc)
    origin = parse_origin(shape, origin, bc, bz_n)
    check_bz(shape, bz_n, bc)
    return shape, steps, origin, bc


def grid_from_size(size, step, bc, bz_n):
    """Shape, steps and origin of a grid whose useful part, without the absorbing zones, goes from 0 to `size` (in meters).

    Parameters
    ----------
    size: tuple
        Useful size along each axis
    step: float or tuple
        Largest step. If it is a number, steps are the same along all axes, and the first size is exactly obtained
    bc: str
        Boundary conditions
    bz_n: int
        Number of points of the absorbing zones
    """
    if not isinstance(size, (tuple, list)) or len(size) not in (2, 3) or not all(isinstance(s, (int, float)) and s > 0 for s in size):
        raise ValueError('size: 2 or 3 lengths in meters expected')
    parse_bc(size, bc)
    if isinstance(step, (tuple, list)):
        if len(step) != len(size):
            raise ValueError('size and steps must have the same length')
        steps = tuple(map(float, step))
    else:
        steps = (size[0] / math.ceil(size[0] / step - 1e-9), ) * len(size)
    bc = bc.upper()
    zones = [(bz_n * (bc[2 * i] == 'A'), bz_n * (bc[2 * i + 1] == 'A')) for i in range(len(size))]
    shape = tuple(low + round(length / step) + 1 + high for length, step, (low, high) in zip(size, steps, zones))
    return shape, steps, tuple(low for low, _ in zones)


def parse_stretch(stretch, shape):
    """Check the stretching of the grid: {side: (index, rate), ...}. Steps grow by `rate` from this index to this side."""
    if not stretch:
        return None
    sides = ('left', 'right', 'front', 'back', 'bottom', 'top')[:2 * len(shape)]
    if not isinstance(stretch, dict) or not all(isinstance(v, (tuple, list)) and len(v) == 2 for v in stretch.values()):
        raise ValueError("stretch: {side: (index, rate), ...} expected, as {'top': (100, 0.02)}")
    for side, (index, rate) in stretch.items():
        if side not in sides:
            raise ValueError(f'stretch: {side} is not one of {", ".join(sides)}')
        if not isinstance(index, int) or not 0 <= index < shape[sides.index(side) // 2]:
            raise ValueError(f'stretch: index of {side} must be into the domain')
        if not 0 < rate <= 0.1:
            raise ValueError(f'stretch: rate of {side} must be between 0 and 0.1')
    return {side: (index, float(rate)) for side, (index, rate) in stretch.items()}


def stretch_axis(axis, step, low=None, high=None):
    """Replace the steps of this axis before the index `low[0]`, and after the index `high[0]`, by growing ones. The others do not move."""
    steps, anchor = _np.diff(axis), low[0] if low else 0
    if low:
        steps[:low[0]] = step * (1 + low[1]) ** _np.arange(low[0], 0, -1)
    if high:
        steps[high[0]:] = step * (1 + high[1]) ** _np.arange(1, len(steps) - high[0] + 1)
    stretched = _np.append(0, _np.cumsum(steps))
    return stretched - stretched[anchor] + axis[anchor]


def check_bz(shape, bz_n, bc):
    """Check that buffer zone size is consistent."""
    if not all([n - bz_n * (bc[2*i:2*i + 2].count('A')) > 11 for i, n in enumerate(shape)]):
        raise GridError('bz: 1 of the dimension is too small.')


def buffer_bounds(bc, bz_n):
    """From bc, returns a list of indices corresponding to the limits of the buffer zone."""
    return [[sign(0.5 - j) * bz_n if v == "A" else -j for j, v in enumerate(bc[i:i+2])]
             for i in range(0, len(bc), 2)]


def buffer_kwargs(bc, bz_n, shape):
    """Returns a dict containing origin, size and bc of the buffer zone.

    Parameters
    ----------
    bc : int
        Boundary conditions
    bz_n : int
        size of the buffer zone
    shape : tuple
        size of the domain
    """
    bounds = buffer_bounds(bc, bz_n)
    origin = [c[0] for c in bounds]
    size = [n + c[1] - o + 1 for n, c, o in zip(shape, bounds, origin)]
    return dict(origin=origin, size=size, env=shape, bc=bc)