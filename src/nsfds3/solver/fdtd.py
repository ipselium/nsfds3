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
# Creation Date : 2022-07-11 - 22:25:34
# pylint: disable=redefined-builtin
# pylint: disable=redefined-outer-name
# pylint: disable=protected-access
"""
The `fdtd` module provides the `FDTD` (Finite Difference Time Domain) class that
setup and run the simulation.
"""

import re
import pickle
import signal
import threading
import contextlib
import h5py
import numpy
from time import perf_counter as _pc
import pathlib as _pathlib

from libfds import cfdtd
from libfds.cfdtd import cFdtd

from rich import print
from rich.panel import Panel
from rich.progress import track

from nsfds3.cpgrid import build_mesh
from nsfds3.graphics import MPLViewer
from nsfds3.utils import files, misc
from nsfds3.solver import CfgSetup, CustomInitialConditions
from nsfds3.solver.atmosphere import AtmosphereDriver
from nsfds3.solver.averages import Recorder
from nsfds3.solver.flow import Driver
from nsfds3.solver.immersed import ImmersedWalls, MovingWalls
from nsfds3.solver.solids import MovingSolidWalls, SolidWalls
from nsfds3.solver.jet import JetDriver
from nsfds3.solver.les import Budget
from nsfds3.solver.relaxation import Relaxation
from nsfds3.solver.walls import Walls


class Diverged(RuntimeError):
    """The simulation has diverged."""


class FDTD:
    """Solve Navier-Stokes equations using Finite Difference Time Domain (FDTD) technique.

    Parameters
    ----------
    cfg: CfgSetup
        Configuration of the simulation
    msh: CartesianGrid, CurvilinearGrid
        Grid used for the simulation
    ics: CustomInitialConditions
        Custom Initial conditions
    quiet: bool
        If True, do not display informations on the standard output, except the warnings about stability
    timings: bool
        If True, display complete timings during the simulation
    overwrite: bool
        If True, automatically overwrite files
    nan_check: bool
        If True (default), raise :py:class:`Diverged` when nan are encountered. The fields that contain them are not saved.
    ask: callable, optional
        Function that asks whether existing results must be replaced or continued. See :py:func:`nsfds3.utils.misc.ask`.
        :py:class:`nsfds3.utils.misc.Cancelled` is raised if the answer is no.
        None to never ask: an error is raised if the configuration does not give the answer.

    Notes
    -----
    When the simulation is complete, one can use the `show` method to display the desired field
    at the last iteration, or inspect the `csolver` object that gathers all conservative variables
    at the last iteration.

    Finite differences schemes, Runge-Kutta algorithm and selective filter are applied using
    the technique described in [1]_. The shock capturing procedure is applied using the technique
    described in [2]_. Curvilinear viscous fluxes are calculated following [3]_.

    References
    ----------

    .. [1] C. Bogey, C. Bailly, "A family of low dispersive and low dissipative explicit schemes for
           flow and noise computations", Journal of Computational Physics, Volume 194, Issue 1, 2004,
           Pages 194-214.

    .. [2] C. Bogey, N. de Cacqueray, C. Bailly, "A shock-capturing methodology based on adaptative
           spatial filtering for high-order non-linear computations", Journal of Computational Physics,
           Volume 228, Issue 5, 2009, Pages 1447-1465.

    .. [3] Marsden, Olivier. « Calcul direct du rayonnement acoustique de profils par une 
           approche curviligne d’ordre élevé », 2005.
    """

    def __init__(self, cfg, msh, ics=None, quiet=None, timings=None, overwrite=None, nan_check=None, ask=misc.ask):

        # Initialize configuration & mesh (slow because of pickle loading)
        self.cfg = cfg
        self.msh = msh

        # ICS : Here CustomInitialCondition can take time because of loading pickles
        # Must be done before save_objects() that overwrites cfg/msh of the previous run
        self.ics = ics if ics is not None else CustomInitialConditions(cfg, msh, ask=ask)
        self._ask = ask or misc.unanswered

        # Arguments
        self.quiet = quiet if isinstance(quiet, bool) else self.cfg.quiet
        self.timings = timings if isinstance(timings, bool) else self.cfg.sol.timings
        self.overwrite = overwrite if isinstance(overwrite, bool) else self.cfg.files.overwrite
        self.nan_check = nan_check if isinstance(nan_check, bool) else self.cfg.sol.nan_check

        if cfg.flow.velocity and 'A' in msh.bc and not getattr(cfdtd, 'ABSORBS_FLOW', False):
            raise RuntimeError('flow: a more recent version of libfds is needed to have a flow through absorbing zones')
        if cfg.jet and not hasattr(cfdtd.cFdtd2d, 'absorb_to'):
            raise RuntimeError('jet: a more recent version of libfds is needed')

        if cfg.atmosphere and not hasattr(cfdtd.cFdtd2d, 'set_atmosphere'):
            raise RuntimeError('atmosphere: a more recent version of libfds is needed')

        if cfg.geo.immersed and not hasattr(cfdtd.cFdtd2d if msh.ndim == 2 else cfdtd.cFdtd3d, 'set_immersed'):
            raise RuntimeError('immersed: a more recent version of libfds is needed')

        if cfg.geo.immersed.moving and not hasattr(cfdtd.cFdtd2d if msh.ndim == 2 else cfdtd.cFdtd3d, 'set_moving'):
            raise RuntimeError('immersed (motion): a more recent version of libfds is needed')

        self._check_filter()
        self._check_cfl()
        self._check_boundary_layers()

        # Initialize timer
        self._timings = {}
        self._diverged = self._failed = False
        self._complete = True           # False during an iteration: fields can not be used to resume the simulation
        self._interrupted = self._closing = False

        # Initialize sources (boundaries and domain)
        time = numpy.linspace(0, cfg.sol.nt * cfg.dt, cfg.sol.nt + 1)
        for face in [f for f in msh.obstacles.faces if f.bc == "V"]:
            face.source_evolution = face.source_function(time)

        for source in self.cfg.src.tes:
            source.set_evolution(time)
            last = numpy.flatnonzero(source.evolution)
            if cfg.atmosphere.window_velocity and len(last) and time[last[-1]] > cfg.atmosphere.window_start:
                raise ValueError(f'atmosphere: sources are active until t = {time[last[-1]]:.4g} s. The domain can not move before (`window start`)')

        self._keep_levels()

        # Initialize solver ()
        self.csolver = cFdtd(self.cfg, self.msh, ics=self.ics)
        self.atmosphere = AtmosphereDriver(cfg, msh, self.csolver, self.ics.has_old_fields) if cfg.atmosphere else None
        self.immersed = self._init_immersed()
        self.moving = self.immersed if cfg.geo.immersed.moving else None
        self.driver = Driver(cfg.flow, msh, self.csolver, cfg.dt, self.immersed)
        self.walls = Walls(cfg, msh, self.csolver) if cfg.sol.losses or cfg.impedance else None
        self.jet = JetDriver(cfg, msh, self.csolver) if cfg.jet else None
        self.budget = Budget(cfg, msh, self.csolver) if cfg.sol.les else None
        self.relaxation = Relaxation(cfg, msh, self.csolver) if cfg.relaxation else None
        self.averages = Recorder(cfg.avg, self.csolver, msh.ndim, 1 / (cfg.avg.frequency * cfg.seconds)) if cfg.avg else None
        if self.averages and self.atmosphere:
            self.averages.p0 = self.atmosphere.static
        if not self.ics.has_old_fields:
            self.driver.move_walls(0)
            if self.jet:
                self.jet.start(cfg, msh, self.csolver)
        if self.cfg.prb:
            self.probes = numpy.zeros((len(cfg.prb), cfg.sol.ns))

        # Initialize save (user can still abort at this step)
        self._init_save()
        self.save_objects()

        # First values of the probes
        self._p_update_probes()

    def _evolutions(self):
        """Description of the time evolutions of the sources."""
        return str([getattr(s._f, 'description', getattr(s._f, '__name__', s._f)) for s in self.cfg.src.tes])

    def _keep_levels(self):
        """Sources of a simulation that is resumed keep their levels: they can depend on the duration of the first run."""
        if not self.ics.has_old_fields or not self.cfg.src.tes:
            return
        with h5py.File(self.cfg.files.data_path, 'r') as file:
            if file.attrs.get('evolutions') == self._evolutions():
                for source, value in zip(self.cfg.src.tes, file.attrs['integrals']):
                    source.I = float(value)

    def _init_immersed(self):
        """Obstacles that do not coincide with the grid."""
        if not self.cfg.geo.immersed:
            return None
        self.cfg.geo.immersed.check(self.cfg)
        self.msh.outlines, self.msh.solids = self.cfg.geo.outlines, self.cfg.geo.solids
        if self.cfg.geo.immersed.moving:
            return (MovingSolidWalls if self.msh.ndim == 3 else MovingWalls)(self.cfg, self.msh, self.csolver, self.cfg.sol.itmax if self.ics.has_old_fields else 0)
        walls = (SolidWalls if self.msh.ndim == 3 else ImmersedWalls)(self.cfg, self.msh)
        for probe in self.cfg.prb if self.cfg.prb else ():
            if not walls.fluid[tuple(probe)]:
                raise ValueError(f'probes: {tuple(probe)} is inside an immersed obstacle')
        self.csolver.set_immersed(walls.arrays)
        return walls

    @classmethod
    def from_cfg(cls, cfg):
        if isinstance(cfg, (str, _pathlib.Path)):
            cfg = CfgSetup(cfg)
        elif not isinstance(cfg, CfgSetup):
            raise ValueError('cfg must be str, pathlib.Path, or CfgSetup instance')
        msh = build_mesh(cfg)
        return cls(cfg, msh)

    def _check_filter(self, ratio=0.7):
        """Warn if the selective filter is too weak to be stable near the corners of the obstacles.

        Note
        ----
        Schemes change from centered to uncentered at the corners, which creates spurious oscillations.
        The filter is applied once per iteration: what matters is its strength divided by the CFL.
        The measured limit is about 0.4 on a regular 2d grid, 0.55 on distorted grids, and 0.6 in 3d.
        """
        strength = self.cfg.sol.xnu_n if self.cfg.sol.flt else 0
        if (len(self.msh.obstacles) or self.cfg.geo.immersed) and strength < ratio * self.cfg.sol.cfl:
            print('[bold bright_magenta]Warning : selective filter may be too weak to be stable near the obstacles.\n'
                  f'Set `selective filter n-strength` to at least {ratio * self.cfg.sol.cfl:.2f}, or reduce `cfl`.')

    def _check_cfl(self, limit=0.95):
        """Warn if the time step is too large for this grid.

        Note
        ----
        The time step only depends on `steps` and `cfl`, while the points of a curvilinear grid can be closer.
        The measured limit of `cfl * msh.distortion` is about 1. Waves are faster with a flow.
        """
        distortion = self.msh.distortion * (1 + max(numpy.linalg.norm(self.cfg.flow.velocity or 0), self.cfg.jet.velocity) / self.cfg.tp.c0)
        if self.cfg.atmosphere:
            base = self.cfg.atmosphere.base(self.cfg.tp, self.msh)
            distortion = self.msh.distortion * (base['c'] + numpy.hypot(base['wind'], base['crosswind'])).max() / self.cfg.tp.c0
            self._check_diffusion(base)
        if self.cfg.sol.cfl * distortion > limit:
            print('[bold bright_magenta]Warning : time step may be too large to be stable on this grid '
                  f'(effective cfl of {self.cfg.sol.cfl * distortion:.2f}).\n'
                  f'Set `cfl` to {int(100 * limit / distortion) / 100:.2f} or less.')

    def _check_diffusion(self, base, limit=0.25):
        """Warn if the time step is too large for the viscosity of the upper atmosphere.

        Note
        ----
        Viscous fluxes are integrated once per iteration. The thermal diffusion of a wave described by about 3 points per wavelength is
        stable if gamma / Pr * nu * dt * sum(1.9 / step)^2 < 2.
        """
        if not self.cfg.sol.vsc:
            return
        tp = self.cfg.tp
        temperature = base['c']**2 / (tp.gamma * tp.R)
        viscosity = tp.mu0 * (temperature / tp.Tref)**1.5 * (tp.Tref + tp.Ssu) / (temperature + tp.Ssu) / base['r'] * self.cfg.atmosphere.gravity_profile(self.msh)[1]
        vertical = numpy.gradient(self.msh.axis[-1])
        fourier = (viscosity * (1 / vertical**2 + sum(1 / step**2 for step in self.cfg.geo.steps[:-1]))).max() * self.cfg.dt
        if fourier > limit:
            print(f'[bold bright_magenta]Warning : time step may be too large for the viscosity of the upper atmosphere (Fourier number of {fourier:.2f}).\n'
                  f'Set `cfl` to {self.cfg.sol.cfl * limit / fourier:.2g} or less, or reduce the altitude of the domain.')

    def _wall_step(self):
        """Largest distance between a wall and the first points of the fluid (0 without wall)."""
        step = 0
        for face in [*self.msh.obstacles.faces, *self.msh.bounds.faces]:
            first = face.cn[face.axis][0] + face.normal
            if face.bc != 'W' or face.covered or not 0 <= first < self.msh.shape[face.axis]:
                continue
            wall = tuple(slice(c[0], c[1] + 1) for c in face.cn)
            fluid = tuple(slice(first, first + 1) if i == face.axis else s for i, s in enumerate(wall))
            step = max(step, float(numpy.sqrt(sum((ax[wall] - ax[fluid])**2 for ax in self.msh.paxis)).min()))
        return step

    def _check_boundary_layers(self):
        """Warn if the grid is too coarse to describe the viscous boundary layers.

        Note
        ----
        The thickness of an oscillating boundary layer is sqrt(nu / (pi * f)). The warning is only displayed if it is
        smaller than the grid step at the lowest frequency of the simulation, and thus at all frequencies.
        The attenuation in a duct is then up to 15 times too high.
        """
        if self.quiet or not self.cfg.sol.vsc or not self.cfg.sol.nt or self.cfg.atmosphere:
            return
        step = max(self._wall_step(), min(self.msh.steps) if self.cfg.geo.immersed else 0)
        delta = numpy.sqrt(self.cfg.tp.mu / self.cfg.tp.rho0 / (numpy.pi * self.cfg.frequencies[0]))
        if step > delta:
            print('[bold bright_magenta]Warning : grid is too coarse to describe the viscous boundary layers '
                  f'(at most {delta:.1e} m thick, for a step of {step:.1e} m near the walls).\n'
                  'Waves will be damped too much along the walls. Refine the grid, or set `viscous fluxes = False`,\n'
                  'with `wall losses = True` to describe the losses of the boundary layers.')

    def _log(self):
        """Display informations about the simulation."""

        if self.timings:
            desc, time_per_iteration = misc.unload_timings(self._timings)
            if not self.quiet:
                res = self.csolver.residual()
                txt = f"Iteration: [red]{self.cfg.sol.it:>6}\t[/]|\t"
                txt += f"Residuals: [green]{res:>.4f}\t[/]|\t"
                txt += f"Time: {time_per_iteration:>.4f}"
                print(Panel(txt))
                print(f"{desc}")

    def _check_nan(self, period=10):
        """Raise Diverged if the simulation has diverged. Must be called before saving: previous saves are kept, and the last fields are not saved."""
        it = self.cfg.sol.it
        if not self.nan_check or (it % period and it % self.cfg.sol.ns and it != self.cfg.sol.nt) or numpy.isfinite(self.csolver.residual()):
            return
        self._diverged = True
        loc = numpy.argwhere(~numpy.isfinite(self.csolver.p))
        loc = f' at {tuple(int(i) for i in loc[0])}' if len(loc) else ''
        raise Diverged(f'Simulation has diverged: NaN encountered{loc} (iteration {it}, t = {it * self.cfg.dt:.4g} s).\n'
                       'Results of the previous iterations are kept. The time step may be too large (`cfl`), or the filters too weak.')

    @contextlib.contextmanager
    def _whole_iterations(self):
        """Ctrl+C stops the simulation at the end of the current iteration: it can then be resumed. A second one stops it at once."""
        if threading.current_thread() is not threading.main_thread() or signal.getsignal(signal.SIGINT) is not signal.default_int_handler:
            yield
            return

        def handler(*_):
            if self._interrupted and not self._closing:
                raise KeyboardInterrupt
            self._interrupted = True

        signal.signal(signal.SIGINT, handler)
        try:
            yield
        finally:
            signal.signal(signal.SIGINT, signal.default_int_handler)

    def run(self):
        """Run simulation."""
        self._interrupted = self._closing = False
        with self._whole_iterations():
            self._run()

    def _run(self):
        ti = _pc()
        try:
            self.sfile = h5py.File(self.cfg.files.data_path, 'a')
            for self.cfg.sol.it in track(range(self.cfg.sol.it + 1, self.cfg.sol.nt + 1),
                                         disable=self.quiet):
                self._complete = False
                self._eulerian_fluxes()
                measure = self.budget and not self.cfg.sol.it % self.cfg.sol.ns
                if measure:
                    self.budget.start()
                self._viscous_fluxes()
                if measure:
                    self.budget.add('viscosity')
                self._selective_filter()
                if measure:
                    self.budget.add('filter')
                self._shock_capture()
                if measure:
                    self.budget.add('capture')
                self._relaxation()
                self._check_nan()
                self._vorticity()
                self._averages()
                if self.atmosphere:
                    self.atmosphere.update(self.cfg.sol.it)
                self._complete = True
                if not self.cfg.sol.it % self.cfg.sol.ns:
                    self._save()
                    self._log()
                self._p_update_probes()
                if self._interrupted:
                    raise KeyboardInterrupt

            if not self.quiet:
                msg = 'Simulation completed in [bold bright_cyan]{}[/].\n'
                msg += 'Final residuals of [bold bright_cyan]{:>.4f}[/].\n'
                msg += 'End at physical time [bold bright_cyan]t = {:.4f} sec.'
                print(Panel(msg.format(misc.secs_to_dhms(_pc() - ti),
                                       self.csolver.residual(),
                                       self.cfg.dt * self.cfg.sol.it)))
        except OSError as err:
            self._failed = True
            # Raised if no space left on hard drive : previous saves are kept
            print(f'[bold bright_magenta]Unable to save iteration {self.cfg.sol.it} : {err}\n'
                  'Results of the previous iterations are kept.')
            raise

        finally:
            # Save the last iteration, if it is not a multiple of ns, and at least its fields in case of resume
            self._closing = True
            try:
                if self._has_unsaved_fields():
                    if self._complete:
                        self._save_last_fields()
                    else:
                        print(f'[bold bright_magenta]Stopped during iteration {self.cfg.sol.it}: its fields are not saved, and the simulation can not be resumed from there.')
            finally:
                try:
                    self.save_objects()
                finally:
                    self.sfile.close()

    @misc.timer
    def _eulerian_fluxes(self):
        """Compute Eulerian fluxes. Boundary layers and materials let some fluid go through the walls."""
        if self.jet:
            self.jet.update(self.cfg.sol.it)
        if self.walls:
            self.walls.update()
        if self.moving:
            self.moving.update(self.cfg.sol.it)
        self.csolver.efluxes_integrate()

    @misc.timer
    def _viscous_fluxes(self):
        """Compute viscous fluxes. The flow is driven here: these fluxes depend on the velocity of the walls."""
        self.driver.push(self.cfg.sol.it)
        self.driver.move_walls(self.cfg.sol.it)
        self.csolver.vfluxes_integrate()
        self.driver.move_walls(self.cfg.sol.it)

    @misc.timer
    def _selective_filter(self):
        """Apply selective filter."""
        self.csolver.sf_apply()

    @misc.timer
    def _shock_capture(self):
        """Apply shock capture procedure."""
        self.csolver.sc_apply()

    @misc.timer
    def _relaxation(self):
        """Molecular relaxation."""
        if self.relaxation:
            self.relaxation.update()

    @misc.timer
    def _averages(self):
        """Update time averages, and save them once they are complete."""
        if self.averages and self.averages.update(self.cfg.sol.it):
            self._complete = not self.atmosphere        # Even if they can not be saved
            self._save_averages(self.cfg.sol.it)

    def _save_averages(self, it):
        """Save the averages completed at iteration `it`. If it fails, nothing remains of them."""
        results = self.averages.results()
        try:
            for name, value in results.items():
                self.sfile.create_dataset(f'mean_{name}_it{it}', data=value)
        except OSError:
            for name in results:
                if f'mean_{name}_it{it}' in self.sfile:
                    del self.sfile[f'mean_{name}_it{it}']
            raise

    @misc.timer
    def _vorticity(self):
        """Compute vorticity, only when it is saved and at the end of the simulation."""
        if not self.cfg.sol.it % self.cfg.sol.ns or self.cfg.sol.it == self.cfg.sol.nt:
            self.csolver.vrt_update()

    @misc.timer
    def _p_update_probes(self):
        """Update probes."""
        if self.cfg.prb:
            fluid = self.moving.fluid if self.moving else None
            for n, c in enumerate(self.cfg.prb):
                value = 0.
                if self.atmosphere:
                    # Acoustic pressure, null out of the domain that follows the wave
                    c = (c[0] - self.atmosphere.shift, *c[1:])
                    if 0 <= c[0] < self.msh.shape[0]:
                        value = self.csolver.p[tuple(c)] - self.atmosphere.static[c[-1]]
                elif fluid is not None and not fluid[tuple(c)]:
                    value = self.cfg.tp.p0          # The probe is in a moving obstacle
                else:
                    value = self.csolver.p[tuple(c)]
                self.probes[n, self.cfg.sol.it % self.cfg.sol.ns] = value

    @misc.timer
    def _save(self, force=False):
        """Save data. If it fails, nothing remains of the current iteration in the file."""
        try:
            self._save_iteration()
        except OSError:
            self._delete_iterations(self.cfg.sol.it)
            raise

    def _delete_iterations(self, first):
        """Delete datasets from iteration first."""
        for name in list(self.sfile):
            it = re.search(r'_it(\d+)$', name)
            if it and int(it[1]) >= first:
                del self.sfile[name]

    def _set_itmax(self):
        """Set the iteration from which simulation can be resumed."""
        self.sfile.flush()
        self.sfile.attrs['itmax'] = self.cfg.sol.it
        self.cfg.sol.itmax = self.cfg.sol.it
        # Only the last memories are useful, and the results where a previous run stopped between two saves are not needed anymore
        for name in list(self.sfile):
            it = re.fullmatch(r'(?!mean_)(state_)?.*_it(\d+)', name)
            if it and int(it[2]) < self.cfg.sol.it and (it[1] or int(it[2]) % self.cfg.sol.ns):
                del self.sfile[name]

    def _save_iteration(self):
        """Save fields, pressure and probes at the current iteration."""

        # Probe values (nothing yet at the initial save, when it < ns). They need no more space: they are saved even if the disk is full
        if self.cfg.prb and self.cfg.sol.it >= self.cfg.sol.ns:
            self.sfile['probe_values'][:, self.cfg.sol.it - self.cfg.sol.ns:self.cfg.sol.it] = self.probes

        # Save fields
        if self.cfg.sol.save:
            self._save_main_fields()
        self._save_other_fields()

        if self.budget and self.cfg.sol.it:
            self.sfile.create_dataset(f'les_it{self.cfg.sol.it}', data=self.budget.values)

        # Without the fields, simulation cannot be resumed from this iteration
        if self.cfg.sol.save or self.cfg.sol.it == 0:
            self._set_itmax()
        else:
            self.sfile.flush()          # Otherwise, this save is lost if the process is killed

    def _save_other_fields(self):
        """Save what is deduced from the main fields."""
        if self.cfg.sol.save and self.cfg.sol.vrt:
            for name in ('wz', 'wx', 'wy')[:1 if self.msh.ndim == 2 else 3]:
                self.sfile.create_dataset(f'{name}_it{self.cfg.sol.it}', data=getattr(self.csolver, name))

        if self.cfg.sol.save_p:
            pressure = self.csolver.p if not self.atmosphere else numpy.asarray(self.csolver.p) - self.atmosphere.static
            self.sfile.create_dataset(f'p_it{self.cfg.sol.it}', data=pressure)

        if self.atmosphere:
            self.sfile.create_dataset(f'offset_it{self.cfg.sol.it}', data=self.atmosphere.shift * self.cfg.geo.steps[0])

    def _has_unsaved_fields(self):
        """Report whether the fields of the last iteration must be saved at the end. NaN have not been searched after an interruption."""
        if self._diverged or self.nan_check and not numpy.isfinite(self.csolver.residual()):
            return False
        if not self.cfg.sol.save:
            return True
        return self._complete and not self._failed and self.cfg.sol.it % self.cfg.sol.ns and self.cfg.sol.it > self.cfg.sol.itmax

    def _save_last_fields(self):
        """Save fields and probes at the current iteration, from which simulation can be resumed."""
        it, ns = self.cfg.sol.it, self.cfg.sol.ns

        if f'r_it{it}' not in self.sfile:
            try:
                self._save_main_fields()
            except OSError:
                self._delete_iterations(it)
                raise

        # Probe values that have not been unloaded yet
        if self.cfg.prb and it % ns:
            self.sfile['probe_values'][:, it - it % ns:it] = self.probes[:, :it % ns]

        self._set_itmax()

        # Results between two saves: the simulation can be resumed even if there is no space left for them
        if it % ns and not self._failed and f'p_it{it}' not in self.sfile and f'wz_it{it}' not in self.sfile:
            self.csolver.vrt_update()
            try:
                self._save_other_fields()
            except OSError:
                for name in ('p', 'wx', 'wy', 'wz', 'offset'):
                    if f'{name}_it{it}' in self.sfile:
                        del self.sfile[f'{name}_it{it}']
                raise

    def _save_main_fields(self):
        self.sfile.create_dataset(f'r_it{self.cfg.sol.it}', data=self.csolver.r)
        self.sfile.create_dataset(f'ru_it{self.cfg.sol.it}', data=self.csolver.ru)
        self.sfile.create_dataset(f'rv_it{self.cfg.sol.it}', data=self.csolver.rv)
        self.sfile.create_dataset(f're_it{self.cfg.sol.it}', data=self.csolver.re)
        if self.msh.ndim == 3:
            self.sfile.create_dataset(f'rw_it{self.cfg.sol.it}', data=self.csolver.rw)
        if self.walls:
            self.sfile.create_dataset(f'walls_it{self.cfg.sol.it}', data=self.walls.state)
        for name in ('jet', 'relaxation', 'averages', 'atmosphere', 'moving'):
            if getattr(self, name):
                self.sfile.create_dataset(f'state_{name}_it{self.cfg.sol.it}', data=getattr(self, name).state)

    def save_objects(self):
        """Save cfg and msh objects."""

        for obj, ext in ((self.cfg, '.cfg'), (self.msh, '.msh')):
            path = self.cfg.files.data_path.with_suffix(ext)
            tmp = path.with_suffix(ext + '.tmp')
            # Previous file is only replaced by a complete one
            try:
                with open(tmp, 'wb') as pkl:
                    files.Pickler(pkl, protocol=pickle.HIGHEST_PROTOCOL).dump(obj)
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)

    def _init_save(self):
        """Init save file."""
        if self.ics.has_old_fields:
            self._init_save_old()
        else:
            self._init_save_new()

    def _init_save_old(self):
        """Init old save file."""
        if not self.overwrite:
            overwrite = self._ask(misc.Confirm, f'[blink]Confirm appending results to {self.cfg.files.data_path}[/] ?', needs='`overwrite = True`')
            if not overwrite:
                raise misc.Cancelled(f'{self.cfg.files.data_path} has not been modified')

        with h5py.File(self.cfg.files.data_path, 'r+') as self.sfile:
            self.sfile.attrs['nt'] = self.cfg.sol.nt
            self.cfg.sol.it = int(self.sfile.attrs['itmax'])
            self.cfg.sol.itmax = self.cfg.sol.it
            # Results saved after the last fields are computed again
            self._delete_iterations(self.cfg.sol.it + 1)
            if self.walls and f'walls_it{self.cfg.sol.it}' in self.sfile:
                self.walls.state = self.sfile[f'walls_it{self.cfg.sol.it}'][:]
            for name in ('jet', 'relaxation', 'averages', 'atmosphere', 'moving'):
                if getattr(self, name) and f'state_{name}_it{self.cfg.sol.it}' in self.sfile:
                    getattr(self, name).state = self.sfile[f'state_{name}_it{self.cfg.sol.it}'][:]
            # The last average was complete, but it could not be saved
            if self.averages and self.averages.count == len(self.averages.weights):
                last = self.cfg.sol.it - (self.cfg.sol.it - self.averages.start) % self.averages.step
                if f'mean_p_it{last}' not in self.sfile:
                    self._save_averages(last)
            probes = numpy.zeros((len(self.cfg.prb), self.cfg.sol.nt))
            probes[:, :self.cfg.sol.it] = self.sfile['probe_values'][:, :self.cfg.sol.it]
            del self.sfile['probe_values']
            self.sfile.create_dataset('probe_values', data=probes)

            # Buffer must contain the values obtained since the last multiple of ns
            offset = self.cfg.sol.it % self.cfg.sol.ns
            if self.cfg.prb and offset:
                self.probes[:, :offset] = probes[:, self.cfg.sol.it - offset:self.cfg.sol.it]

    def _init_save_new(self):
        """Init new save file."""
        if self.cfg.files.data_path.is_file() and not self.overwrite:
            msg1 = f'[bold red]{self.cfg.files.data_path}[/] already exists. \n'
            msg2 = f'[blink]Overwrite to start new simulation ?'
            overwrite = self._ask(misc.Confirm, msg1 + msg2, needs='`overwrite = True`')
            if not overwrite:
                raise misc.Cancelled(f'{self.cfg.files.data_path} has not been modified')

        with h5py.File(self.cfg.files.data_path, 'w') as self.sfile:
            self.sfile.attrs['vorticity'] = self.cfg.sol.vrt
            self.sfile.attrs['ndim'] = self.msh.ndim
            self.sfile.attrs['dt'] = self.cfg.dt
            self.sfile.attrs['nt'] = self.cfg.sol.nt
            self.sfile.attrs['ns'] = self.cfg.sol.ns
            # Pressure of a stratified atmosphere is saved without its static part
            self.sfile.attrs['p0'] = 0. if self.atmosphere else self.cfg.tp.p0
            if self.atmosphere:
                self.sfile.create_dataset('static_p', data=self.atmosphere.static)
                for name, value in self.atmosphere.base.items():
                    if name != 'p':
                        self.sfile.create_dataset(f'static_{name}', data=value)
                self.sfile.create_dataset('static_z', data=self.msh.axis[-1])
            self.sfile.attrs['gamma'] = self.cfg.tp.gamma
            self.sfile.attrs['evolutions'] = self._evolutions()
            self.sfile.attrs['integrals'] = [source.I for source in self.cfg.src.tes]

            probes = numpy.zeros((len(self.cfg.prb), self.cfg.sol.nt))
            self.sfile.create_dataset('probe_locations', data=self.cfg.prb.locs)
            self.sfile.create_dataset('probe_values', data=probes)

            # Save initial fields
            self._save()

    def show(self, view='p', vmin=None, vmax=None, **kwargs):
        """Show results."""
        viewer = MPLViewer(self.cfg, data=self.csolver)
        if self.atmosphere:
            viewer.data.p0 = self.atmosphere.static
        viewer.show(view=view, vmin=vmin, vmax=vmax, **kwargs)


if __name__ == '__main__':

    from nsfds3.cpgrid import build_mesh

    config = CfgSetup()
    mesh = build_mesh(config)
    fdtd = FDTD(config, mesh)
    fdtd.run()
    fdtd.show()
