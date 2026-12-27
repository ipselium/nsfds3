#! /usr/bin/env python3 -*- coding: utf-8 -*-
#
# Copyright © 2016-2020 Cyril Desjouy <cyril.desjouy@univ-lemans.fr>
#
# This file is part of nsfds3
#
# nsfds3 is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version.
#
# nsfds3 is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR
# A PARTICULAR PURPOSE. See the GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License along with
# nsfds3. If not, see <http://www.gnu.org/licenses/>.
#
# Creation Date : 2022-07-21 - 09:00:24
"""
The module `data` provides some helper class or function to retrieve data from
nsfds3 simulations.
"""


import pathlib
import h5py
import numpy as _np
from libfds import cfdtd


VIEWS = {'e': 're', 'vx': 'ru', 'vy': 'rv', 'vz': 'rw'}


def parse_decimate(d, ndim):
    if isinstance(d, (tuple, list)):
        return d[:ndim]
    else:
        return (1, ) * ndim


def closest_index(n, ns, nt):
    """Returns the index closest to `n`.

    Parameters
    ----------
    n: int
        Index to look for
    ns: int
        Subdivision of `nt`
    nt: int
        Total number of iterations

    Returns
    -------
    ns: int
        The index closest to n
    """
    if n == 0:
        return 0

    if n > nt:
        return nt

    if n % ns == n:
        return min(ns, nt)

    if n % ns > ns / 2 and (n // ns + 1) * ns <= nt:
        return (n // ns + 1) * ns

    return n // ns * ns


def get_pressure(r=None, ru=None, rv=None, rw=None, re=None, gamma=1.4):
    """Get pressure from conservative variables.

    Parameters
    ----------
    r, ru, rv, rw, re: numpy.array, optional
        Conservative variables
    gamma: float, optional
        Heat capacity ratio

    Returns
    -------
    p: numpy.array
        Pressure

    Example
    -------

    The pressure is not directly provided. To access acoustic pressure, one can
    use

    ::

        from nsfds3.utils import get_pressure

        p = get_pressure(r=r, ru=ru, rv=rv, rw=rw, re=re, gamma=gamma)

    """
    if any(item is None for item in [r, ru, rv, re]):
        raise ValueError('r, ru, rv[, rw], re must be provided')

    p = _np.empty_like(r)

    if p.ndim == 3 and rw is not None:
        cfdtd.p_update3d(p, r, ru, rv, rw, re, gamma)
    elif p.ndim == 2:
        cfdtd.p_update2d(p, r, ru, rv, re, gamma)
    else:
        raise ValueError('Variable must be 2 or 3d')

    return p


def probe_positions(cfg, msh, locs):
    """Positions of the probes [m]. If the domain follows the wave, they can be beyond its initial position."""
    out = []
    for loc in locs:
        loc = [int(i) for i in loc]
        if getattr(getattr(cfg, 'atmosphere', None), 'window_velocity', 0):
            position = [msh.x[msh.bz_n] + (loc[0] - msh.bz_n) * msh.dx, *(ax[i] for ax, i in zip(msh.axis[1:], loc[1:]))]
        else:
            position = [ax[tuple(loc)] for ax in msh.paxis]
        out.append(position)
    return _np.array(out)


def get_probes(cfg, save=False):
    """Get probe location and values from cfg file.

    Parameters
    ----------
    cfg: CfgSetup
        Configuration of the simulation. Must be a CfgSetup instance.
    save: bool, default to False
        Whether to save probe to npy files or not.

    Return
    ------
    (locations, values, time): tuple
        locations are the spacial positions of the probes.
        values are the values of the probes. Each line corresponds to the values of a probe
        time is the time axis.

    Example
    -------

    ::

        from nsfds3.solver import CfgSetup
        from nsfds3.utils import get_probes

        cfg = CfgSetup('config_file.conf')
        locations, values, time = get_probes(cfg)
    """

    msh = cfg.get_grid_backup()
    if not cfg.files.data_path.is_file():
        raise FileNotFoundError('Unable to load hdf5 file.')

    with h5py.File(cfg.files.data_path, 'r') as fn:
        locs = fn['probe_locations'][...].tolist()
        if not locs:
            return _np.array([]), _np.array([]), _np.array([])
        locs = probe_positions(cfg, msh, locs)
        values = fn['probe_values'][...] - fn.attrs['p0']
        dt = fn.attrs['dt']
    # Those of the simulation: the configuration may have changed since
    time = _np.arange(values.shape[1]) * dt

    if save:
        _np.save(cfg.files.directory / f'{cfg.files.name.stem}_probes.npy', values)
        _np.save(cfg.files.directory / f'{cfg.files.name.stem}_time.npy', time)
        _np.save(cfg.files.directory / f'{cfg.files.name.stem}_locations.npy', locs)

    return locs, values, time


def check_view(view, volumic=True, vorticity=True):
    """Validates the given view parameter and returns it if valid.

    Parameters
    ----------
    view : str
        The name of the variable to consider
    volumic : bool, optional
        Specifies whether the simulation is 3d or not
    vorticity : bool, optional
        Specifies whether vorticity is calculated or not

    Returns
    -------
    str
        The validated view parameter
    """

    views = ['r', 'ru', 'rv', 'rw', 're', 'wx', 'wy', 'wz',
             'p', 'rho', 'vx', 'vy', 'vz', 'e', 'phi']

    if view == 'rho':
        view = 'r'

    if not volumic and view in ['rw', 'vz', 'wx', 'wy']:
        raise ValueError('No z-component for velocity')

    elif not vorticity and view in ['wx', 'wy', 'wz']:
        raise ValueError('No data for vorticity')

    elif view not in views:
        vortis = '|wz' if volumic else '|wx|wy|wz'
        msg = 'view must be : {}' + (vortis if vorticity else '')
        var3d = 'p|r|rho|r|ru|rv|rw|re|vx|vy|vz|e'
        var2d = 'p|r|rho|r|ru|rv|re|vx|vy|e'
        raise ValueError(msg.format(var3d if volumic else var2d) )

    return view


class Planes(tuple):
    """Planes (xy, xz, zy) of a 3d field that go through the point (i, j, k)."""

    @classmethod
    def cut(cls, var, index):
        """Take the planes in a complete field."""
        i, j, k = index
        return cls((var[:, :, k], var[:, j, :], var[i, :, :]))

    @property
    def values(self):
        """Values of all planes, in a 1d array."""
        return _np.concatenate([plane.ravel() for plane in self])


class DataIterator:
    """Data Generator. This class is not intended for direct use.
    Use Hdf5Wrapper.get_iterator() method instead.

    Parameters
    ----------
    data: Hdf5Wrapper
        Hdf5Wrapper instance.
    view: tuple
        The variable(s) to display.
    nt: int
        Maximum number of time iterations to consider.
    step:
        Final iterator contains only 1 dataset over step.
    planes: tuple
        Only read the planes that go through this point (3d only).
    """

    def __init__(self, data, view=('p'), nt=None, step=1, planes=None):

        if not isinstance(data, Hdf5Wrapper):
            raise ValueError('Hdf5Wrapper instance expected')

        self.data = data
        self.step = max(1, step)
        self.planes = planes

        if not isinstance(view, (tuple, list)):
            view = (view, )

        self.view = view
        self.ns = self.data.get_attr('ns')
        self.icur = 0
        self.nt = self.data.get_attr('nt') if nt is None else nt
        self.nt = closest_index(self.nt, self.ns, self.nt)

    def __len__(self):
        return int((self.nt - self.icur) / (self.ns * self.step))

    def __iter__(self):
        """Iterator """
        return self

    def __next__(self):
        """Next element of iterator : (frame_number, variable) """
        if self.icur > self.nt:
            raise StopIteration

        try:
            tmp = [self.icur, ]
            for var in self.view:
                tmp.append(self.data.get(view=var, iteration=self.icur, **({'planes': self.planes} if self.planes else {})))

            self.icur += self.ns * self.step

            return tmp

        except KeyError:
            raise StopIteration


class Hdf5Wrapper:
    """Helper class to extract data from an h5py.File.

    Parameters
    ----------
    path: pathlib.Path or str
        Path to hdf5 file.

    Note
    ----
    Until the Hdf5Wrapper instance is not closed with the close method, it keeps the hdf5 file open.
    This can cause problems when opening it in another process.
    Encourage the use of the context manager :

    ::

        with Hdf5Wrapper(path_to_hdf5_file) as data:
            data.get(view='p', iteration=100)
    """

    def __init__(self, path):

        self.path = pathlib.Path(path)
        if not self.path.is_file():
            raise FileNotFoundError('Unable to find hdf5 file.')

        self.data = self.get_data(self.path)

        self.nt = self.data.attrs['nt']
        self.ns = self.data.attrs['ns']
        self.gamma = self.data.attrs['gamma']
        self.p0 = self.data.attrs['p0']
        self.volumic = self.data.attrs['ndim'] == 3
        self.vorticity = self.data.attrs['vorticity']

        self.T = (0, 1, 2) if self.volumic else (1, 0)

    def __enter__(self):
        return self

    def __exit__(self, mtype, value, traceback):
        self.close()

    def get_iterator(self, view=('p'), nt=None, step=1, planes=None):
        """Return a Iterator for view(s) until nt.

        Parameters
        ----------
        view: tuple or str
            view(s) to be setup for iteration.
        nt: int
            Maximum number of time iterations to consider.
        step:
            Take only 1 dataset over step.
        planes: tuple
            Only read the planes that go through this point (3d only).

        Return
        ------
        DataIterator
        """
        return DataIterator(self, view=view, nt=nt, step=step, planes=planes)

    @staticmethod
    def get_data(fname):
        """Get data from h5py.File (hdf5 file).

        Parameters
        ----------
        fname: str, pathlib.Path
            Path to hdf5.File.

        Returns
        -------
        data: h5py.File
            The buffer interface to the hdf5 file.

        Raises
        ------
        OSError
            If the hdf5 file is not valid or does not exist.
        """

        try:
            fname = pathlib.Path(fname).expanduser()
            data = h5py.File(fname, 'r')
            return data
        except OSError:
            raise OSError(f'You must provide a valid hdf5 file. {fname} can not be read, or is used by a running simulation') from None

    def reference(self, view='p', ref=None, nt=None, decimate=None, maxref=100, planes=None):
        """Generate the references for min/max colormap values.

        Parameters
        ----------
        view: str
            The quantity from which the reference is to be taken
        nt: int
            Maximum number of time iterations to consider.
        ref: int, tuple, None, or str
            Can be int (frame index), tuple (int_min, int_max), or 'auto'
        decimate: tuple
            Decimation factor for each direction, default to None.
        maxref: int
            Take maxref reference linearly spaced over all datasets'.
        planes: tuple
            Only consider the planes that go through this point (3d only).

        Returns
        -------
        tuple:
            The minimum and maximum values of the view

        Note
        ----
        Autoref can be very slow for large datasets.
        For instance for 1000 datasets of 6000x6000 array:
            - load array from hdf5 = 70ms x 1000 = 1min10sec
            - Search for min/max = 10ms x 1000 = 10sec
            - Total process = ~ 1min20sec
        Decimate by 2 the array leads to a gain of 5sec.
        Take one dataset over 2 leads to a gain of 35sec.
        """
        view = check_view(view, self.volumic, self.vorticity)

        nt = nt if nt is not None else self.nt

        if ref is None or ref == 'auto':
            ref = self._autoref(view=view, nt=nt, decimate=decimate, maxref=maxref, planes=planes)

        def get(iteration):
            return self.get(view=view, iteration=iteration, planes=planes).values if planes else self.get(view=view, iteration=iteration)

        if isinstance(ref, int):
            iteration = closest_index(ref, self.ns, nt)
            var = get(iteration)
            return _np.nanmin(var), _np.nanmax(var)

        if isinstance(ref, tuple):
            iteration_min = closest_index(ref[0], self.ns, nt)
            iteration_max = closest_index(ref[1], self.ns, nt)
            varmin = get(iteration_min)
            varmax = get(iteration_max)
            return _np.nanmin(varmin), _np.nanmax(varmax)

    def _autoref(self, view='p', nt=None, decimate=None, maxref=100, planes=None):
        """Search minimum and maximum value indices of the view.

        Parameter
        ---------
        view: str
            View from which to find reference.
        nt: int
            Maximum number of time iterations to consider.
        decimate: tuple
            Decimation factor for each direction, default to None.
        maxref: int
            Take maxref reference linearly spaced over all datasets'.
        planes: tuple
            Only consider the planes that go through this point (3d only).

        Returns
        -------
        tuple:
            References of the minimum and maximum value for the view.
        """
        view = check_view(view, self.volumic, self.vorticity)

        # Take only maxref references.
        nt = nt if nt is not None else self.nt
        step = max(1, int(nt / (maxref * self.ns)))

        # Decimate data
        if self.volumic:
            dx, dy, dz = parse_decimate(decimate, 3)
            slices = slice(None, None, dx), slice(None, None, dy), slice(None, None, dz)
        else:
            dx, dy = parse_decimate(decimate, 2)
            slices = slice(None, None, dx), slice(None, None, dy)

        var = self.get_iterator(view=(view, ), nt=nt, step=step, planes=planes)
        var = (v.values if planes else v[*slices] for _, v in var)
        mins, maxs = _np.array([(v.max(), v.min()) for v in var]).T

        refmax = abs(maxs - maxs.mean()).argmin() * self.ns * step
        refmin = abs(mins - mins.mean()).argmin() * self.ns * step

        return refmin, refmax

    def close(self):
        """Close hdf5 file."""
        self.data.close()

    def list(self):
        """List all datasets and attributes."""
        datasets = [i for i in self.data.keys() if '_it' not in i]
        print('datasets: ', *datasets)
        print('attrs: ', *list(self.data.attrs))

    def get(self, view='p', iteration=0, planes=None):
        """Get data of the specified view at the given iteration.

        In 3d, if a point `planes` is given, only read the :py:class:`Planes` that go through it.
        """
        if not planes:
            return self._get(view, iteration)

        # One dimension of length 1 remains: formulas are those of a 3d field
        out = []
        for axis in (2, 1, 0):
            where = [slice(None)] * 3
            where[axis] = slice(int(planes[axis]), int(planes[axis]) + 1)
            out.append(self._get(view, iteration, tuple(where)).squeeze(axis))
        return Planes(out)

    def _get(self, view, iteration, where=(Ellipsis, )):
        """Read a part of the field."""
        iteration = self.closest(iteration)
        view = check_view(view, self.volumic, self.vorticity)

        if view == 'phi':
            # Acoustic pressure divided by the square root of the static density
            if 'static_r' not in self.data:
                raise ValueError('phi is only available with a stratified atmosphere')
            p = self._get('p', iteration, where)
            density = self.data['static_r'][where[-1]]
            return p / _np.sqrt(density if self.volumic else density[:, None])

        if view == 'p' and self.data.get('p_it0'):
            return (self.data[f"p_it{iteration}"][where]).transpose(self.T) - self.p0

        elif view == 'p' and not self.data.get('p_it0'):
            r = self.data[f"r_it{iteration}"][where]
            ru = self.data[f"ru_it{iteration}"][where]
            rv = self.data[f"rv_it{iteration}"][where]
            re = self.data[f"re_it{iteration}"][where]
            if self.volumic:
                rw = self.data[f"rw_it{iteration}"][where]
            else:
                rw = None
            p = get_pressure(r=r, ru=ru, rv=rv, rw=rw, re=re, gamma=self.gamma)
            if 'static_p' in self.data:
                p -= self.data['static_p'][where[-1]]
            return p.transpose(self.T) - self.p0

        elif view in ['vx', 'vy', 'vz', 'e']:
            v = self.data[f"{VIEWS[view]}_it{iteration}"][where]
            r = self.data[f"r_it{iteration}"][where]
            return (v / r).transpose(self.T)

        elif view in ['r', 'ru', 'rv', 'rw', 're', 'wx', 'wy', 'wz']:
            return (self.data[f"{view}_it{iteration}"][where]).transpose(self.T)

    def closest(self, iteration):
        """Closest iteration that should be saved: a multiple of `ns`, or the last iteration of the simulation."""
        if any(f'{name}_it{iteration}' in self.data for name in ('p', 'r')):
            return iteration
        index = closest_index(iteration, self.ns, self.nt)
        return index if f'p_it{index}' in self.data or f'r_it{index}' in self.data else index // self.ns * self.ns

    def signals(self):
        """Acoustic pressure of the probes, until the last iteration that has been saved."""
        last = max([int(self.data.attrs.get('itmax', 0)), *(int(name[4:]) for name in self.data if name.startswith('p_it'))])
        return self.data['probe_values'][:, :max(last, 1)] - self.p0

    def offset(self, iteration=0):
        """Distance travelled along x by the domain, if it follows the wave [m]."""
        name = f'offset_it{self.closest(iteration)}'
        return float(self.data[name][()]) if name in self.data else 0.

    def averages(self, name='vx', iteration=None):
        """Get time averages (section `[averages]` of the configuration).

        Parameters
        ----------
        name: str
            p (acoustic pressure), prms (its effective value), r, ru, rv, rw, vx, vy or vz. The velocity of the
            mass transport is ru / r.
        iteration: int, optional
            Last iteration of the average. Default to the last average.

        Returns
        -------
        iterations, average
            Last iterations of all the averages, and the requested one
        """
        prefix = f'mean_{name}_it'
        iterations = sorted(int(key[len(prefix):]) for key in self.data.keys() if key.startswith(prefix))
        if not iterations:
            raise KeyError(f'No average of {name} in this file')
        iteration = iterations[-1] if iteration is None else iteration
        return iterations, self.data[f'{prefix}{iteration}'][...].transpose(self.T)

    def dissipation(self):
        """Get the dissipation of the kinetic energy (large eddy simulations: `les = True`).

        Returns
        -------
        dict
            iterations, energy [J/m^3], viscosity, filter and capture [W/m^3]: mean values in the domain, without the
            absorbing zones. The part of the filter is that of the small eddies that the grid does not describe.
        """
        iterations = sorted(int(key[6:]) for key in self.data.keys() if key.startswith('les_it'))
        if not iterations:
            raise KeyError('No large eddy simulation in this file')
        values = [self.data[f'les_it{it}'][...] for it in iterations]
        return dict(zip(('iterations', 'energy', 'viscosity', 'filter', 'capture'), (_np.array(iterations), *_np.transpose(values))))

    def get_attr(self, attr):
        """Get attribute from hdf5 file. attr must be string."""
        return self.data.attrs[attr]

    def get_dataset(self, dataset):
        """Get dataset from hdf5 file. attr must be string."""
        return (self.data[dataset][...])


class FieldWrapper:
    """Helper class to extract data from a lbfds.cfdtd.cFdtd2d or Fields3d.

    Parameters
    ----------
    fld: libfds.cfdtd.cFdtd2d or libfds.cfdtd.cFdtd3d
         The field to get data from.

    Raises
    ------
        ValueError: If fld is neither Fields2d nor Fields3d.
    """



    def __init__(self, fld):
        self.fld = fld
        self.p0 = fld.p0
        if isinstance(fld, cfdtd.cFdtd2d):
            self.volumic = False
            self.T = (1, 0)
        elif isinstance(fld, cfdtd.cFdtd3d):
            self.volumic = True
            self.T = (0, 1, 2)
        else:
            raise ValueError('fld must be Fields2d or Fields3d')

        self.vorticity = bool(fld.wz)

    def get(self, view='p', iteration=None):
        """
        Get the specified view.

        Parameters
        ----------
        view: str, optional
            The view to retrieve. Default is 'p'.
        iteration: int, optional
            The iteration number. Default is None.

        Returns
        -------
        numpy.ndarray: The field data corresponding to the specified view.
        """
        view = check_view(view, self.volumic, self.vorticity)

        if view == 'p':
            return (_np.array(self.fld.p) - self.p0).transpose(self.T)

        elif view in ['r', 'ru', 'rv', 'rw', 're', 'wx', 'wy', 'wz']:
            return _np.array(getattr(self.fld, view)).transpose(self.T)

        elif view in ['vx', 'vy', 'vz', 'e']:
            return _np.array(getattr(self.fld, VIEWS[view]) / self.fld.r).transpose(self.T)