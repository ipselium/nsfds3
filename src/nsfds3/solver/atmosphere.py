"""Stratified and moving atmosphere: gravity, vertical profiles of sound speed and wind, and long range propagation.

The model and the numerical method are those of [1]_. The altitude is the last axis of the grid (y in 2d, z in 3d).

* The base state is in hydrostatic equilibrium: dp/dz = -rho g. It is exactly steady: the derivative of its pressure is
  that given by the finite differences of the solver.
* Viscous fluxes, selective filter and shock capture only act on the perturbations of this base state.
* The shock sensor depends on the shape of the wave, and not on its amplitude.
* In the upper absorbing zone, gravity goes from g to -g, so that waves no longer grow with the altitude, and viscosity vanishes.
* The domain can follow the wave along x.

References
----------
.. [1] R. Sabatini, O. Marsden, C. Bailly, C. Bogey, "A numerical study of nonlinear infrasound propagation in a windy
       atmosphere", J. Acoust. Soc. Am., Volume 140, Issue 1, 2016, Pages 641-656. And the thesis of R. Sabatini, "Simulation
       directe de la propagation non lineaire d'ondes infrasonores", Ecole Centrale de Lyon, 2017.
"""

import pathlib

import numpy as np
from scipy.interpolate import CubicSpline

from nsfds3.utils import misc


def interpolate(knots, z):
    """Cubic spline through these knots, and constant beyond them.

    Parameters
    ----------
    knots: array
        One line for each altitude: (z, value), or (z, value, second derivative)
    z: array
        Altitudes [m]
    """
    knots = np.asarray(knots, dtype=float)
    z = np.clip(z, knots[0, 0], knots[-1, 0])
    if len(knots) == 1:
        return np.full(np.shape(z), knots[0, 1])
    if knots.shape[1] == 2:
        return CubicSpline(knots[:, 0], knots[:, 1], bc_type='natural')(z)
    i = np.clip(np.searchsorted(knots[:, 0], z, side='right') - 1, 0, len(knots) - 2)
    (z0, f0, s0), (z1, f1, s1) = (np.moveaxis(knots[j], -1, 0) for j in (i, i + 1))
    a = (z1 - z) / (z1 - z0)
    b = 1 - a
    return a * f0 + b * f1 + ((a**3 - a) * s0 + (b**3 - b) * s1) * (z1 - z0)**2 / 6


class Atmosphere:
    """Section `[atmosphere]` of the configuration.

    Parameters
    ----------
    gravity: float, optional
        Acceleration of gravity [m/s^2]
    celerity: tuple or str, optional
        Speed of sound: ((altitude [m], speed [m/s]), ...), or name of a text file with these columns. A third column can give
        the second derivative of the spline. Uniform by default (temperature `t0`).
    wind: tuple or str, optional
        Horizontal wind along x, as `celerity`
    crosswind: tuple or str, optional
        Horizontal wind along y (3d only), as `celerity`
    mass_source: bool, optional
        If True, sources with a time evolution also bring the mass that goes with an acoustic wave, instead of heating the air
    shock_strength: float, optional
        Largest strength of the shock capture
    window_velocity: float, optional
        Velocity of the domain, that follows the wave along x [m/s]
    window_start: float, optional
        Time from which the domain moves [s]
    path: pathlib.Path, optional
        Directory of the text files
    """

    ATTRS = ('gravity', 'celerity', 'wind', 'crosswind', 'mass_source', 'shock_strength', 'window_velocity', 'window_start')

    def __init__(self, gravity=0., celerity=None, wind=None, crosswind=None, mass_source=True, shock_strength=0.25,
                 window_velocity=0., window_start=0., path=None, geo=None):
        self.gravity = gravity
        self.path = path
        self.celerity, self.wind, self.crosswind = celerity, wind, crosswind
        self.knots = {name: self._read(name, getattr(self, name)) for name in ('celerity', 'wind', 'crosswind')}
        self.mass_source = mass_source
        self.shock_strength = shock_strength
        self.window_velocity, self.window_start = window_velocity, window_start
        if self:
            self._check(geo)
        elif window_velocity:
            raise ValueError('atmosphere: window velocity needs `gravity`, `celerity` or `wind`')

    def _read(self, name, value):
        """Return the knots of a profile, or None."""
        if value is None:
            return None
        if isinstance(value, str):
            file = pathlib.Path(self.path or '.') / value
            if not file.is_file():
                raise ValueError(f'atmosphere: {name}: file {file} not found')
            value = np.loadtxt(file, ndmin=2)
        try:
            knots = np.array(value, dtype=float, ndmin=2)
        except (TypeError, ValueError):
            knots = np.zeros((0, 0))
        if knots.ndim != 2 or knots.shape[1] not in (2, 3) or not np.isfinite(knots).all():
            raise ValueError(f'atmosphere: {name} must be given as ((altitude, value), ...)')
        if (np.diff(knots[:, 0]) <= 0).any():
            raise ValueError(f'atmosphere: {name}: altitudes must increase')
        if name == 'celerity' and (knots[:, 1] <= 0).any():
            raise ValueError('atmosphere: celerity must be positive')
        return knots

    def _check(self, geo):
        """Check that this atmosphere can be simulated."""
        if geo.curvname:
            raise ValueError('atmosphere: not available on curvilinear grids')
        if geo.obstacles:
            raise ValueError('atmosphere: not available with obstacles')
        if geo.bc[-2:] not in ('WA', 'WW', 'AA', 'AW'):
            raise ValueError('atmosphere: the last axis is the altitude, and can not be periodic')
        if len(geo.shape) == 2 and self.crosswind is not None:
            raise ValueError('atmosphere: crosswind only exists in 3d')
        for name, sides in (('wind', geo.bc[:2]), ('crosswind', geo.bc[2:4])):
            if getattr(self, name) is not None and 'W' in sides:
                raise ValueError(f'atmosphere: {name} can not go through walls')
        if not 0 <= self.shock_strength <= 1:
            raise ValueError('atmosphere: shock strength must be between 0 and 1')
        if self.window_velocity < 0 or self.window_start < 0:
            raise ValueError('atmosphere: window velocity and window start must be positive')
        if self.window_velocity and geo.bc[:2] != 'AA':
            raise ValueError('atmosphere: left and right sides must be absorbing zones (bc = AA..) to follow the wave')

    def __bool__(self):
        return bool(self.gravity) or any(knots is not None for knots in self.knots.values())

    def __eq__(self, other):
        return misc.are_equals(self, other, attrs=list(self.ATTRS))

    def __str__(self):
        return '\n[Atmosphere]' + ''.join(f'\n\t- {name.replace("_", " ").capitalize():<22}: {getattr(self, name)}' for name in self.ATTRS)

    __repr__ = __str__

    def shift(self, step, it, dt):
        """Number of steps of the grid travelled by the domain at iteration `it`."""
        return int(max(0., it * dt - self.window_start) * self.window_velocity / step) if self.window_velocity else 0

    def profile(self, name, z, default=0.):
        """Value of celerity, wind or crosswind at these altitudes."""
        knots = self.knots[name]
        return np.full(np.shape(z), float(default)) if knots is None else interpolate(knots, z)

    def gravity_profile(self, msh):
        """Acceleration of gravity, and factor applied to the viscosity: both decrease in the upper absorbing zone."""
        z, n = msh.axis[-1], msh.bz_n
        decrease = np.zeros(len(z))
        if msh.bc[-1] == 'A':
            x = (z[-n - 1:] - z[-n - 1]) / (z[-1] - z[-n - 1])
            decrease[-n - 1:] = x**2 * (3 - 2 * x)
        return self.gravity * (1 - 2 * decrease), 1 - decrease

    def base(self, tp, msh):
        """Base state: density, celerity, static pressure, and winds, for each altitude. The pressure is p0 at z = 0."""
        z = msh.axis[-1]
        celerity = self.profile('celerity', z, tp.c0)
        gravity, _ = self.gravity_profile(msh)

        # log(p) by the method of Gauss between two points of the grid
        nodes, weights = np.polynomial.legendre.leggauss(4)
        inside = z[:-1, None] + np.diff(z)[:, None] * (nodes + 1) / 2
        slope = tp.gamma * np.interp(inside, z, gravity) / self.profile('celerity', inside, tp.c0)**2
        log = -np.append(0, np.cumsum((slope * weights).sum(axis=1) * np.diff(z) / 2))
        pressure = tp.p0 * np.exp(log - np.interp(0., z, log))
        return {'r': tp.gamma * pressure / celerity**2, 'c': celerity, 'p': pressure,
                'wind': self.profile('wind', z), 'crosswind': self.profile('crosswind', z)}


class AtmosphereDriver:
    """Give the atmosphere to the solver, and follow the wave.

    Parameters
    ----------
    cfg: CfgSetup
        Configuration of the simulation
    msh: CartesianGrid
        Grid used for the simulation
    csolver: cFdtd
        Solver
    resumed: bool, optional
        If True, the fields of the solver are those of a previous simulation
    """

    BLOCK = 8       # The domain moves by this number of steps of the grid

    def __init__(self, cfg, msh, csolver, resumed=False):
        self.atmosphere, self.dt, self.step = cfg.atmosphere, cfg.dt, cfg.geo.steps[0]
        names = [name for name in ('r', 'ru', 'rv', 'rw', 're') if name != 'rw' or msh.ndim == 3]
        self.fields = [np.asarray(getattr(csolver, name)) for name in names]
        self.p = np.asarray(csolver.p)
        gm1 = cfg.tp.gamma - 1

        self.base = self.atmosphere.base(cfg.tp, msh)
        winds = [self.base['wind'], self.base['crosswind']][:msh.ndim - 1]
        r = self.base['r']
        energy = self.base['p'] / gm1 + r * sum(u**2 for u in winds) / 2
        profiles = np.array([r, *[r * u for u in winds], np.zeros(len(r)), energy])

        initial = [field.copy() for field in self.fields]
        velocity = [m / initial[0] for m in initial[1:-1]]
        pressure = self.p - cfg.tp.p0

        gravity, taper = self.atmosphere.gravity_profile(msh)
        mass = gm1 / self.base['c']**2 if self.atmosphere.mass_source else None
        self.static = csolver.set_atmosphere(profiles, gravity, taper, self.atmosphere.shock_strength, mass)
        self.profiles = profiles
        self.shift = 0

        if resumed:
            for field, value in zip(self.fields, initial):
                field[...] = value
        elif pressure.any() or any(v.any() for v in velocity):
            # Initial perturbations: acoustic pressure of the sources, and velocity
            self.fields[0] += pressure / self.base['c']**2
            total = [v + u for v, u in zip(velocity, [*winds, 0.])]
            for momentum, v in zip(self.fields[1:-1], total):
                momentum[...] = self.fields[0] * v
            self.fields[-1][...] = (self.static + pressure) / gm1 + self.fields[0] * sum(v**2 for v in total) / 2
        momentum = sum(m**2 for m in self.fields[1:-1])
        self.p[...] = gm1 * (self.fields[-1] - momentum / self.fields[0] / 2)

    def update(self, it):
        """Move the domain, if needed, at the end of an iteration."""
        steps = self.atmosphere.shift(self.step, it, self.dt) - self.shift
        if steps >= self.BLOCK:
            self.move(steps // self.BLOCK * self.BLOCK)

    def move(self, steps):
        """Move the domain by a number of steps: undisturbed air enters by its right side."""
        for field, value in zip((*self.fields, self.p), (*self.profiles, self.static)):
            for i in range(len(field) - steps):
                field[i] = field[i + steps]
            field[max(len(field) - steps, 0):] = value
        self.shift += steps

    @property
    def state(self):
        """What is needed to resume a simulation."""
        return np.array([self.shift])

    @state.setter
    def state(self, value):
        self.shift = int(value[0])
