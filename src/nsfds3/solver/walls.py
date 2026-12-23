"""Visco-thermal losses along the walls, for grids that are too coarse to describe the boundary layers.

Fluid slips along the walls (`viscous fluxes = False`). Seen from the outside, a thin boundary layer only pushes or pulls a
little fluid through the wall. For small disturbances, its velocity, along the normal that enters the fluid, is::

    v = sqrt(nu) I[div u] - (gamma - 1) / (rho0 c0**2) sqrt(kappa) D[p]

where div u is the divergence of the velocity along the wall, p the acoustic pressure, nu and kappa the viscous and thermal
diffusivities, and I and D the integral and the derivative of order 1/2 in time: 1 / sqrt(i omega) and sqrt(i omega).
The temperature of the walls does not change. This gives the losses of Kirchhoff for ducts wider than the boundary layers.
"""

import numpy as np
from scipy.sparse import csr_matrix, diags

from nsfds3.solver.impedance import gains


def half_order(number=16, low=1e-5, high=0.65):
    """Coefficients of the recursive filters equivalent to the integral and the derivative of order 1/2.

    Each memory follows m[n] = decay * m[n-1] + input[n]. Outputs are given half a time step later, at the middle of the
    next step: they also use the current and the previous inputs. Time unit is the time step. From `low` to half of `high`
    (angular frequencies), errors are 0.1 % and 1.4 %. The fluid can only lose energy, at all frequencies.

    Returns
    -------
    decay, integral, derivative
        Decays of the memories, and weights of both outputs: those of the memories, then of the current and previous inputs
    """
    decay = np.exp(-np.logspace(np.log10(low / 10), np.log10(2), number))
    omega = np.logspace(np.log10(low), np.log10(high), 800)
    delay = np.exp(-1j * omega)
    basis = np.column_stack([1 / (1 - decay * delay[:, None]), np.ones(len(omega)), delay])
    weights = []
    for order in (-0.5, 0.5):
        matrix = basis / ((1j * omega)**order * np.exp(0.5j * omega))[:, None]
        scale = abs(matrix).max(axis=0)
        solution, *_ = np.linalg.lstsq(np.vstack([matrix.real, matrix.imag]) / scale,
                                       np.concatenate([np.ones(len(omega)), np.zeros(len(omega))]), rcond=1e-12)
        weights.append(solution / scale)
    return decay, *weights


def derivative(points, axis, x, period=None):
    """Matrix of the derivative along an axis, between the points of a wall only (up to 5 points, 4th order).

    Parameters
    ----------
    points: array of bool
        Points that belong to the wall
    axis: int
        Axis of this array
    x: array
        Coordinates along this axis
    period: float, optional
        Length of the domain if the wall goes through a periodic boundary
    """
    n = points.shape[axis]
    number = np.moveaxis(np.arange(points.size).reshape(points.shape), axis, 0).reshape(n, -1)
    lines = np.moveaxis(points, axis, 0).reshape(n, -1)
    rows, columns, values = [], [], []
    known = {}
    for line in range(lines.shape[1]):
        inside = lines[:, line]
        key = inside.tobytes()
        if key not in known:
            known[key] = _stencils(inside, x, period)
        for i, js, weights in known[key]:
            rows += [number[i, line]] * len(js)
            columns += list(number[js, line])
            values += list(weights)
    return csr_matrix((values, (rows, columns)), shape=(points.size, points.size))


def _stencils(inside, x, period):
    """Points and weights of the derivative at each point of a line."""
    n, out = len(inside), []
    whole = period is not None and inside.all()
    limits = np.flatnonzero(np.diff(np.concatenate([[False], inside, [False]])))
    for first, stop in zip(limits[::2], limits[1::2]):
        size = min(5, stop - first)
        if size < 2:
            continue
        for i in range(first, stop):
            start = i - size // 2
            if not whole:
                start = min(max(start, first), stop - size)
            js = np.arange(start, start + size)
            distance = x[js % n] - x[i] + (js // n * period if whole else 0)
            scale = abs(distance).max()
            target = np.zeros(size)
            target[1] = 1
            weights = np.linalg.solve(np.vander(distance / scale, increasing=True).T, target) / scale
            out.append((i, js % n, weights))
    return out


def divergence(msh, axis, index, points):
    """Matrices of the divergence along a wall: one for each component of the velocity, whose results must be added."""
    axes = [np.asarray(ax) for ax in msh.axis]
    slopes = {}
    for i, x in enumerate(axes):
        if i != axis:
            whole = msh.bc[2 * i] == 'P' and points.shape[i] == msh.shape[i]
            slopes[i] = derivative(points, i, x[index[i]], x[-1] - x[0] + msh.steps[i] if whole else None)
    if msh.mesh_type.lower() != 'curvilinear':
        return slopes

    # Vectors tangent to the wall: derivatives of the position. Only the displacement of the points is periodic, unless the grid is closed
    numerical = np.meshgrid(*axes, indexing='ij')
    tangents = {}
    for i, slope in slopes.items():
        closed = msh._is_closed(i, msh.paxis)
        tangents[i] = [slope @ (p if closed else p - n)[index].ravel() + (0 if closed else float(c == i))
                       for c, (p, n) in enumerate(zip(msh.paxis, numerical))]
    metric = np.array([[sum(a * b for a, b in zip(tangents[i], tangents[j])) for j in tangents] for i in tangents])
    metric = np.moveaxis(metric, -1, 0)
    metric[~points.ravel()] = np.eye(len(tangents))
    inverse = np.linalg.pinv(metric)
    return {c: sum(diags(sum(inverse[:, m, n] * tangents[j][c] for n, j in enumerate(tangents))) @ slope
                   for m, slope in enumerate(slopes.values())).tocsr() for c in range(msh.ndim)}


class Walls:
    """Response of the slip walls of a simulation: boundary layers (`wall losses`) and materials (`[impedance]`).

    Parameters
    ----------
    cfg: CfgSetup
        Configuration of the simulation
    msh: CartesianGrid, CurvilinearGrid
        Grid used for the simulation
    csolver: cFdtd
        Solver
    """

    def __init__(self, cfg, msh, csolver):
        if not hasattr(csolver, 'slip_walls'):
            raise RuntimeError('wall losses and impedance: a more recent version of libfds is needed')

        self.p0 = cfg.tp.p0
        self.p, self.r = np.asarray(csolver.p), np.asarray(csolver.r)
        self.momentum = [np.asarray(getattr(csolver, name)) for name in ('ru', 'rv', 'rw')[:msh.ndim]]
        self.walls, known, refinement = [], {}, 1.
        for axis, normal, location, points, flux, admittance in csolver.slip_walls():
            index = tuple(slice(first, last + 1) for first, last in location)
            material = cfg.impedance.material(msh, axis, normal, location)
            if material:
                key = str(material)
                if key not in known:
                    known[key] = material.rational(cfg.tp, cfg.dt, cfg.frequencies[1])
                if msh.mesh_type.lower() == 'curvilinear':
                    if not material.porous and material.values.get('resistance', 0) < 0.1 * cfg.tp._rho0 * cfg.tp._c0:
                        raise ValueError(f'impedance: {material} is not absorbing enough to be stable on a curvilinear grid. Its '
                                         f'resistance must be at least {np.ceil(0.1 * cfg.tp._rho0 * cfg.tp._c0):.0f} Pa.s/m')
                    gradient = [getattr(msh, f'd{"xyz"[axis]}_d{name}')[index] for name in 'uvw'[:msh.ndim]]
                    refinement = max(refinement, float(np.sqrt(sum(g**2 for g in gradient)).max() * min(msh.steps) / msh.steps[axis]))
                wall = MaterialWall(cfg, normal, points, flux, admittance, *known[key])
            elif cfg.sol.losses:
                wall = LayerWall(cfg, normal, points, flux, divergence(msh, axis, index, points))
            else:
                continue
            self.walls.append((index, wall))

        if refinement > 1:
            cfg.impedance.check(cfg.tp, cfg.dt, cfg.sol.cfl, cfg.frequencies[1], refinement)

    def update(self):
        """Fluid that goes through the walls during the next time step."""
        for index, wall in self.walls:
            wall.update(self.p[index] - self.p0, self.r[index], [m[index] for m in self.momentum])

    @property
    def state(self):
        """Memories of the walls, needed to resume a simulation."""
        return np.concatenate([wall.memory.ravel().view(float) for _, wall in self.walls] or [np.zeros(0)])

    @state.setter
    def state(self, value):
        first = 0
        for _, wall in self.walls:
            memory = wall.memory.reshape(-1).view(float)
            memory[...] = value[first:first + memory.size]
            first += memory.size


class LayerWall:
    """Rigid wall, with its boundary layers."""

    def __init__(self, cfg, normal, points, flux, slopes):
        tp = cfg.tp
        self.points, self.flux, self.slopes = points, flux, slopes
        self.factor = normal * tp.rho0      # With rho0 rather than rho, the mean of the flow through the wall is null

        # Water: heat has almost no effect, and the exponent of Tait is not a ratio of specific heats
        viscous = np.sqrt(tp.mu / tp.rho0)
        thermal = 0. if tp.medium == 'water' else (tp.gamma - 1) / (tp.rho0 * tp.c0**2) * np.sqrt(tp.k / (tp.rho0 * tp.Cp))
        decay, integral, derived = half_order()
        self.decay = decay[:, None]
        self.of_divergence = viscous * np.sqrt(cfg.dt) * integral[:, None]
        self.of_pressure = -thermal / np.sqrt(cfg.dt) * derived[:, None]
        self.memory = np.zeros((len(decay) + 1, points.size))

    def update(self, p, r, momentum):
        inverse = 1 / r.ravel()
        spread = sum(slope @ (momentum[i].ravel() * inverse) for i, slope in self.slopes.items())
        change = self.of_divergence * spread + self.of_pressure * p.ravel()
        self.memory[:-1] *= self.decay
        self.memory[:-1] += change[:-2]
        velocity = self.memory.sum(axis=0) + change[-2]
        self.memory[-1] = change[-1]    # Part of the next output that depends on the current values
        self.flux[...] = np.where(self.points, self.factor * velocity.reshape(p.shape), 0)


class MaterialWall:
    """Wall with an impedance. The memories are known at the middle of the time steps, between two values of the pressure. The solver
    applies the direct part of the admittance itself, several times per time step: very absorbing walls would be unstable otherwise."""

    def __init__(self, cfg, normal, points, flux, admittance, poles, residues, direct):
        self.factor = -normal * cfg.tp.rho0
        self.points, self.flux = points, flux
        self.decay = np.exp(poles * cfg.dt)[:, None]
        self.gain = (residues * gains(poles, cfg.dt))[:, None]
        self.memory = np.zeros((len(poles), points.size), dtype=complex)
        admittance[...] = np.where(points, self.factor * direct, 0)

    def update(self, p, r, momentum):
        self.memory *= self.decay
        self.memory += self.gain * p.ravel()
        self.flux[...] = np.where(self.points, self.factor * self.memory.sum(axis=0).real.reshape(p.shape), 0)
