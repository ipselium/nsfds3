"""Jet that enters by the left side of the domain, and leaves by its right side. Both must be absorbing zones.

The excitation of the jet, by random vortices without divergence, follows [1]_.

References
----------
.. [1] C. Bogey, C. Bailly, "Effects of inflow conditions and forcing on subsonic jet flows and noise", AIAA Journal,
       Volume 43, Issue 5, 2005, Pages 1000-1007.
"""

import numpy as np

from nsfds3.utils import misc


class Jet:
    """Section `[jet]` of the configuration.

    Parameters
    ----------
    velocity: float, optional
        Velocity of the jet on its axis [m/s]. No jet if 0.
    radius: float, optional
        Radius of the jet, or half of its height in 2d [m]
    center: tuple, optional
        Indices of the axis along y [and z]. Middle of the domain by default.
    thickness: float, optional
        Momentum thickness of the shear layers [m]. A twentieth of the radius by default.
    temperature: float, optional
        Temperature of the jet [°C]. That of the fluid at rest by default.
    pressure: float, optional
        Static pressure of the jet, divided by that of the fluid at rest
    excitation: float, optional
        Strength of the random vortices added to the shear layers, relative to the velocity of the jet
    plane: bool, optional
        If True, the jet of a 3d simulation is plane, and does not depend on z. Round by default. Always plane in 2d.
    """

    ATTRS = ('velocity', 'radius', 'center', 'thickness', 'temperature', 'pressure', 'excitation', 'plane')

    def __init__(self, velocity=0., radius=0., center=None, thickness=None, temperature=None, pressure=1., excitation=0.02, plane=False, geo=None):
        self.velocity, self.radius = velocity, radius
        self.thickness = radius / 20 if thickness is None else thickness
        self.temperature, self.pressure, self.excitation = temperature, pressure, excitation
        self.center = center
        self.plane = plane
        if velocity:
            self._check(geo)

    def _check(self, geo):
        """Check that this jet can be simulated."""
        ndim = len(geo.shape)
        if self.velocity < 0 or self.radius <= 0 or self.thickness <= 0 or self.pressure <= 0 or self.excitation < 0:
            raise ValueError('jet: velocity, radius, thickness and pressure must be positive')
        if geo.curvname:
            raise ValueError('jet: not available on curvilinear grids')
        if geo.bc[:2] != 'AA':
            raise ValueError('jet: left and right sides must be absorbing zones (bc = AA..)')
        if self.center is None:
            self.center = tuple(n // 2 for n in geo.shape[1:])
        if isinstance(self.center, int):
            self.center = (self.center, *(n // 2 for n in geo.shape[2:] if self.plane))
        if len(self.center) != ndim - 1 or not all(0 <= c < n for c, n in zip(self.center, geo.shape[1:])):
            raise ValueError(f'jet: center must be a tuple of {ndim - 1} indices of the grid')
        step = geo.steps[1] if self.plane else max(geo.steps[1:])
        if self.thickness < 0.5 * step:
            raise ValueError(f'jet: shear layers are too thin for this grid. Thickness must be at least {0.5 * step:.2e} m')

    def __bool__(self):
        return self.velocity > 0

    def __eq__(self, other):
        return misc.are_equals(self, other, attrs=list(self.ATTRS))

    def __str__(self):
        return '\n[Jet]' + ''.join(f'\n\t- {name.capitalize():<22}: {getattr(self, name)}' for name in self.ATTRS)

    __repr__ = __str__

    def distance(self, msh):
        """Distance to the axis, or to the middle plane of a plane jet."""
        axes = msh.paxis[1:2] if self.plane else msh.paxis[1:]
        return np.sqrt(sum((ax - ax[(0, *self.center)])**2 for ax in axes))

    def fields(self, cfg, msh):
        """Density, velocity along x, and pressure of the jet, that do not depend on x.

        Shear layers have a hyperbolic tangent profile. Temperature follows the law of Crocco-Busemann."""
        tp = cfg.tp
        flow = cfg.flow.velocity[0] if cfg.flow.velocity else 0.
        shape = 0.5 * (1 + np.tanh((self.radius - self.distance(msh)) / (2 * self.thickness)))
        hot = tp.T0 if self.temperature is None else self.temperature + tp.Tref
        difference = self.velocity - flow
        temperature = tp.T0 + (hot - tp.T0) * shape + difference**2 / (2 * tp.Cp) * shape * (1 - shape)
        ratio = 1 + (self.pressure - 1) * shape
        return tp.rho0 * ratio * tp.T0 / temperature, flow + difference * shape, tp.p0 * ratio


class JetDriver:
    """Bring the jet in, excite it, and let it go out.

    In the last absorbing zone, the fluid is brought back to the mean flow that enters this zone, and to the static pressure.

    Parameters
    ----------
    cfg: CfgSetup
        Configuration of the simulation
    msh: CartesianGrid
        Grid used for the simulation
    csolver: cFdtd
        Solver
    """

    MEMORY = 50     # Duration of the mean of the flow that goes out, in radius / velocity
    WIDTH = 3       # Half-width at half maximum of the vortices, in steps of the grid

    def __init__(self, cfg, msh, csolver):
        self.jet, self.ndim = cfg.jet, msh.ndim
        self.internal, self.gamma = cfg.tp.p0 / (cfg.tp.gamma - 1), cfg.tp.gamma
        self.arrays = [np.asarray(getattr(csolver, name)) for name in ('r', 'ru', 'rv', 'rw', 're') if name != 'rw' or msh.ndim == 3]

        r, u, p = self.jet.fields(cfg, msh)
        target = np.zeros((msh.ndim + 2, *msh.shape))
        target[0], target[1], target[-1] = r, r * u, p / (self.gamma - 1) + r * u**2 / 2
        self.target = target
        csolver.absorb_to(target)

        self.zone = slice(msh.shape[0] - cfg.geo.bz_n, msh.shape[0])
        self.entry = self.zone.start - 1
        self.mean = np.array([a[self.entry] for a in self.arrays[:-1]])
        self.rate = min(1, cfg.dt * self.jet.velocity / self.jet.radius / self.MEMORY)
        self._let_out()
        if self.jet.excitation:
            self._prepare(cfg, msh)

    def start(self, cfg, msh, csolver):
        """Initial fields: the jet goes through the whole domain, at the static pressure."""
        r, u, p = self.jet.fields(cfg, msh)
        fluid = np.ones(msh.shape, dtype=bool)
        for obs in msh.obstacles:
            fluid[tuple(slice(c[0], c[1] + 1) for c in obs.cn)] = False
        r = r * cfg.tp.p0 / p
        for array, value in zip(self.arrays, (r, r * u)):
            array[...] = np.where(fluid, value, array)
        self.arrays[-1][...] = np.where(fluid, self.internal + r * u**2 / 2, self.arrays[-1])
        # The jet already goes out
        self.mean[...] = [array[self.entry] for array in self.arrays[:-1]]
        self._let_out()

    def _let_out(self):
        """Mean flow that goes out."""
        self.target[:-1, self.zone] = self.mean[:, None]
        self.target[-1, self.zone] = self.internal + (self.mean[1:]**2).sum(axis=0) / self.mean[0] / 2

    def _prepare(self, cfg, msh):
        """Vortices centered on the shear layers, one radius after the beginning of the domain."""
        x, step = msh.paxis[0], cfg.geo.steps[0]
        width = self.WIDTH * step
        profile = msh.x if msh.x.ndim == 1 else x[(slice(None), *(0, ) * (msh.ndim - 1))]
        center = profile[cfg.geo.bz_n] + max(self.jet.radius, 4 * width)
        box = np.flatnonzero(abs(profile - center) < 4 * width)
        self.box = slice(box[0], box[-1] + 1)
        dx = x[self.box] - center
        distance = self.jet.distance(msh)[self.box]
        dr = distance - self.jet.radius
        vortex = 2 / width * np.exp(-np.log(2) * (dx**2 + dr**2) / width**2) * self.jet.excitation * self.jet.velocity
        axes = [ax[self.box] - ax[(0, *self.jet.center)] for ax in msh.paxis[1:]]
        if msh.ndim == 2 or self.jet.plane:
            # One vortex on each side of the axis
            self.modes = [side(axes[0], 0) for side in (np.greater, np.less)]
            self.vortex = [vortex * dr, -vortex * dx * np.sign(axes[0])]
        else:
            # Vortex ring, with the first azimuthal modes. Its stream function is proportional to the square of the distance
            # to the axis: velocity is regular on the axis
            angle = np.arctan2(axes[1], axes[0])
            self.modes = [np.cos(n * angle) for n in range(4)] + [np.sin(n * angle) for n in range(1, 4)]
            vortex = vortex / self.jet.radius
            self.vortex = [vortex * (distance * dr - width**2 / np.log(2)), *[-vortex * dx * a for a in axes]]

    def update(self, it):
        """Called at the beginning of each iteration. Vortices only depend on it: a simulation can be resumed."""
        for mean, field in zip(self.mean, self.arrays):
            mean += self.rate * (field[self.entry] - mean)
        self._let_out()
        if self.jet.excitation:
            # The strength of the vortices of a plane jet is random along z: they become three-dimensional
            shape = (len(self.modes), self.arrays[0].shape[2]) if self.ndim == 3 and self.jet.plane else len(self.modes)
            strength = np.random.default_rng(it).uniform(-1, 1, shape)
            strength = sum(s * mode for s, mode in zip(strength, self.modes))
            r, *momentum, re = [field[self.box] for field in self.arrays]
            for m, velocity in zip(momentum, self.vortex):
                change = r * strength * velocity
                re += change * (m + change / 2) / r
                m += change

    @property
    def state(self):
        """What is needed to resume a simulation."""
        return self.mean

    @state.setter
    def state(self, value):
        self.mean[...] = value
        self._let_out()
