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

from nsfds3.solver.impedance import trapezoidal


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


def derivative(points, axis, x, period=None, mirror=None):
    """Matrix of the derivative along an axis, between the points of a wall only.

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
    mirror: array of bool, optional
        Points where the wall meets another one, that acts as a mirror: the values are null there, and odd on both sides
    """
    mirror = np.zeros_like(points) if mirror is None else mirror
    n = points.shape[axis]
    number = np.moveaxis(np.arange(points.size).reshape(points.shape), axis, 0).reshape(n, -1)
    lines, mirrors = [np.moveaxis(a, axis, 0).reshape(n, -1) for a in (points, mirror)]
    rows, columns, values = [], [], []
    known = {}
    for line in range(lines.shape[1]):
        inside, folded = lines[:, line], mirrors[:, line]
        key = inside.tobytes() + folded.tobytes()
        if key not in known:
            known[key] = _stencils(inside, x, period, folded)
        for i, js, weights in known[key]:
            rows += [number[i, line]] * len(js)
            columns += list(number[js, line])
            values += list(weights)
    return csr_matrix((values, (rows, columns)), shape=(points.size, points.size))


# Summation by parts (order 4, and 2 at the ends): the derivative does not create energy where a wall stops
CENTER = np.array([1 / 12, -2 / 3, 0, 2 / 3, -1 / 12])
ENDS = np.array([[-24 / 17, 59 / 34, -4 / 17, -3 / 34, 0, 0], [-1 / 2, 0, 1 / 2, 0, 0, 0],
                 [4 / 43, -59 / 86, 0, 59 / 86, -4 / 43, 0], [3 / 98, 0, -59 / 98, 0, 32 / 49, -4 / 49]])


def _stencils(inside, x, period, mirror):
    """Points and weights of the derivative at each point of a line."""
    n, out = len(inside), []
    whole = period is not None and inside.all()
    limits = np.flatnonzero(np.diff(np.concatenate([[False], inside, [False]])))
    for first, stop in zip(limits[::2], limits[1::2]):
        size = stop - first
        if size < 2:
            continue
        for i in range(first, stop):
            left, right = i - first, stop - 1 - i
            end = first if left < right else stop - 1
            if not whole and size > 4 and mirror[end] and min(left, right) < 4:
                # Values on the other side of the mirror
                js = np.arange(i - 2, i + 3)
                behind = (js < first) | (js >= stop)
                js = np.where(behind, 2 * end - js, js)
                position = np.where(behind, 2 * x[end] - x[js], x[js])
                out.append((i, js, CENTER * np.where(behind, -1, 1) * (js != end) / (CENTER @ position)))
                continue
            if whole or min(left, right) > 3:
                js, weights = np.arange(i - 2, i + 3), CENTER
            elif size > 7:
                js, weights = (first + np.arange(6), ENDS[left]) if left < 4 else (stop - 1 - np.arange(6), -ENDS[right])
            elif left and right:
                js, weights = np.array([i - 1, i + 1]), np.array([-0.5, 0.5])
            else:
                js, weights = np.array([i, i + 1] if right else [i - 1, i]), np.array([-1., 1.])
            position = x[js % n] + (js // n * period if whole else 0)
            out.append((i, js % n, weights / (weights @ position)))
    return out


def divergence(msh, axis, index, points, rigid):
    """Matrices of the divergence along a wall: one for each component of the velocity, whose results must be added.

    In the corners, the fluid does not go through the other rigid walls (`rigid`: their points, for each axis). The small velocity given
    there by their own boundary layers must not be used: both walls would amplify each other.
    """
    axes = [np.asarray(ax) for ax in msh.axis]
    slopes, folded = {}, {}
    for i, x in enumerate(axes):
        if i != axis:
            whole = msh.bc[2 * i] == 'P' and points.shape[i] == msh.shape[i]
            slopes[i], folded[i] = [derivative(points, i, x[index[i]], x[-1] - x[0] + msh.steps[i] if whole else None, mirror)
                                    for mirror in (None, rigid[i][index])]
    if msh.mesh_type.lower() != 'curvilinear':
        return folded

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
    result = {c: sum(diags(sum(inverse[:, m, n] * tangents[j][c] for n, j in enumerate(tangents))) @ slope
                     for m, slope in enumerate(folded.values())).tocsr() for c in range(msh.ndim)}
    for i in slopes:
        shared = rigid[i][index].ravel()
        vector = np.array([getattr(msh, f'd{"xyz"[i]}_d{name}')[index].ravel() for name in 'uvw'[:msh.ndim]])
        vector = vector / np.sqrt((vector**2).sum(axis=0)) * shared
        result = {c: slope - sum(result[d] @ diags(vector[d] * vector[c]) for d in result) for c, slope in result.items()}
    return result


def laplacian(msh, axis, index, points, rigid):
    """Matrix of the second derivatives along a wall. Nothing goes through its ends, where other walls are mirrors."""
    number = np.arange(points.size).reshape(points.shape)
    position = [np.asarray(p)[index] for p in np.meshgrid(*msh.axis, indexing='ij')]
    if msh.mesh_type.lower() == 'curvilinear':
        position = [np.asarray(p)[index] for p in msh.paxis]
    matrix = csr_matrix((points.size, points.size))
    for i in (i for i in range(msh.ndim) if i != axis):
        first, second = (tuple(part if j == i else slice(None) for j in range(msh.ndim)) for part in (slice(None, -1), slice(1, None)))
        pairs = [(number[first], number[second], sum((p[second] - p[first])**2 for p in position), points[first] & points[second])]
        if msh.bc[2 * i] == 'P' and points.shape[i] == msh.shape[i]:
            first, second = (tuple([part] if j == i else slice(None) for j in range(msh.ndim)) for part in (-1, 0))
            size = pairs[0][2][tuple([0] if j == i else slice(None) for j in range(msh.ndim))]
            pairs.append((number[first], number[second], size, points[first] & points[second]))
        twice = 1. + rigid[i][index].ravel()
        for a, b, square, both in pairs:
            a, b, weight = a[both], b[both], 1 / square[both]
            first, second = weight * twice[a], weight * twice[b]
            matrix += csr_matrix((np.concatenate([first, second, -first, -second]),
                                  (np.concatenate([a, b, a, b]), np.concatenate([b, a, a, b]))), shape=matrix.shape)
    return matrix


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
        walls = [(axis, normal, location, tuple(slice(first, last + 1) for first, last in location), *arrays, cfg.impedance.material(msh, axis, normal, location))
                 for axis, normal, location, *arrays in csolver.slip_walls()]
        rigid = [np.zeros(msh.shape, dtype=bool) for _ in range(msh.ndim)]
        for axis, _, _, index, points, _, _, material in walls:
            if not material:
                rigid[axis][index] |= points
        for axis, normal, location, index, points, flux, admittance, material in walls:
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
                wall = LayerWall(cfg, normal, points, flux, divergence(msh, axis, index, points, rigid), laplacian(msh, axis, index, points, rigid))
            else:
                continue
            self.walls.append((index, wall))

        self.edges = self._edges(msh, csolver, walls)
        # Measured limits, for grids that are as fine as the boundary layers
        fineness = np.sqrt(cfg.tp.mu / cfg.tp.rho0 * cfg.dt) / min(msh.steps)
        if cfg.sol.losses and fineness > (0.068 if msh.ndim == 2 else 0.048):
            raise ValueError('wall losses: the grid is too fine for this model, and the simulation would diverge. '
                             'It can describe the boundary layers: use viscous fluxes = True and wall losses = False')

        if refinement > 1:
            cfg.impedance.check(cfg.tp, cfg.dt, cfg.sol.cfl, cfg.frequencies[1], refinement)

    def _edges(self, msh, csolver, walls):
        """Matrices that give the momentum at the points shared by several walls of a curvilinear grid, from the flow through each wall."""
        if msh.mesh_type.lower() != 'curvilinear' or not any(isinstance(wall, LayerWall) for _, wall in self.walls):
            return []
        points, self.edges_momentum = csolver.slip_edges()
        shared = [[] for _ in points]
        for number, (axis, _, location, _, inside, flux, *_) in enumerate(walls):
            position = points - [first for first, _ in location]
            for n in np.flatnonzero(((position >= 0) & (position < inside.shape)).all(axis=1)):
                if inside[tuple(position[n])]:
                    vector = np.array([getattr(msh, f'd{"xyz"[axis]}_d{name}')[tuple(points[n])] for name in 'uvw'[:msh.ndim]])
                    shared[n].append((number, np.ravel_multi_index(tuple(position[n]), flux.shape), vector / np.linalg.norm(vector)))
        entries = {}
        for n, faces in enumerate(shared):
            if faces:
                for (number, point, _), column in zip(faces, np.linalg.pinv(np.array([vector for *_, vector in faces])).T):
                    entries.setdefault(number, []).extend((n * msh.ndim + c, point, value) for c, value in enumerate(column))
        matrices = []
        for number, values in entries.items():
            material, flux = walls[number][-1], walls[number][5]
            if not material:
                rows, columns, weights = zip(*values)
                matrices.append((csr_matrix((weights, (rows, columns)), shape=(self.edges_momentum.size, flux.size)), flux))
        return matrices

    def update(self):
        """Fluid that goes through the walls during the next time step."""
        for index, wall in self.walls:
            wall.update(self.p[index] - self.p0, self.r[index], [m[index] for m in self.momentum])
        if self.edges:
            self.edges_momentum[...] = sum(matrix @ flux.ravel() for matrix, flux in self.edges).reshape(self.edges_momentum.shape)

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
    """Rigid wall, with its boundary layers.

    The memories also diffuse along the wall, as the vorticity does: 1 / sqrt(i omega) becomes 1 / sqrt(i omega + DIFFUSION * nu * k**2).
    Nothing changes for the waves, but slow motions, whose size k is that of the layer, would grow as exp(nu * k**2 * t) without it.
    """

    # 1 in theory, which is the limit of stability along a plane wall. More is needed in the corners (measured)
    DIFFUSION = 6.

    def __init__(self, cfg, normal, points, flux, slopes, diffusion):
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

        # This diffusion is slow: it does not have to be computed at each iteration
        self.sol, strength = cfg.sol, self.DIFFUSION * tp.mu / tp.rho0 * cfg.dt
        largest = strength * abs(diffusion.diagonal()).max(initial=0)
        self.period = int(np.clip(0.1 / largest, 1, 100)) if largest else 0
        self.diffusion = (self.period * strength * diffusion).tocsr()

    def update(self, p, r, momentum):
        if self.period and self.sol.it % self.period == 0:
            self.memory[:-1] += (self.diffusion @ self.memory[:-1].T).T
        inverse = 1 / r.ravel()
        spread = sum(slope @ (momentum[i].ravel() * inverse) for i, slope in self.slopes.items())
        change = self.of_divergence * spread + self.of_pressure * p.ravel()
        self.memory[:-1] *= self.decay
        self.memory[:-1] += change[:-2]
        velocity = self.memory.sum(axis=0) + change[-2]
        self.memory[-1] = change[-1]    # Part of the next output that depends on the current values
        self.flux[...] = np.where(self.points, self.factor * velocity.reshape(p.shape), 0)


class MaterialWall:
    """Wall with an impedance. The memories follow the trapezoidal rule: like the material, the discrete wall can not give energy.

    During a time step, the mean value of a memory depends on its value at the beginning, and on the pressure during this time step.
    The solver applies this second part itself, with the direct part of the admittance, several times per time step."""

    def __init__(self, cfg, normal, points, flux, admittance, poles, residues, direct):
        self.factor = -normal * cfg.tp.rho0
        self.points, self.flux = points, flux
        decay, gain, mean = trapezoidal(poles, cfg.dt)
        self.decay, self.gain, self.mean = decay[:, None], (residues * gain)[:, None], mean[:, None]
        self.memory = np.zeros((len(poles) + 1, points.size), dtype=complex)     # The last one: previous pressure
        admittance[...] = np.where(points, self.factor * (direct + (residues * gain).sum().real), 0)

    def update(self, p, r, momentum):
        memory, previous, p = self.memory[:-1], self.memory[-1], p.ravel()
        memory *= self.decay
        memory += self.gain * (previous + p)
        previous[...] = p
        self.flux[...] = np.where(self.points, self.factor * (self.mean * memory).sum(axis=0).real.reshape(self.points.shape), 0)
