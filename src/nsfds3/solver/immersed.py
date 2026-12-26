"""Rigid walls that do not coincide with the grid (immersed walls), in 2d. See :py:mod:`nsfds3.solver.solids` in 3d.

The points beyond the wall that are used by the schemes (ghosts) are extrapolated from the fluid, with polynomials of order 2 that satisfy
the conditions of the wall: no flow through it, and a slope of the pressure given by its curvature. This is the ROD method
(reconstruction for off-site data) [1]_, studied for moving walls in [2]_. Only 2 ghosts are used along each axis: the centered
schemes and filters are narrower close to the wall. With viscosity, the fluid does not slip along the walls, and the viscous terms are
computed with compact schemes around them. See the page `immersed_walls` of the documentation.

References
----------
.. [1] J. Fernandez-Fidalgo, S. Clain, L. Ramirez, I. Colominas, X. Nogueira, "Very high-order method on immersed curved domains for
       finite difference schemes with regular Cartesian grids", Computer Methods in Applied Mechanics and Engineering, Volume 360,
       2020, 112782.
.. [2] C. Bocquet, "Resolution numerique des equations de l'acoustique dans un domaine contenant des frontieres mobiles", PhD thesis,
       Le Mans Universite, 2024.
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import binary_dilation, distance_transform_cdt
from scipy.spatial import cKDTree

from nsfds3.solver.motion import Motion


STEP = 0.4          # Length of the segments of the contours (in grid steps, as below)
CLOSE = 0.2         # Points of the fluid that are closer to the wall are extrapolated too
GHOSTS = 2          # Points beyond the wall used by the schemes
SUPPORT = 18        # Points of the fluid used to extrapolate
MARGIN = 11         # Smallest distance to the other walls, to the sides and to the absorbing zones
VISCOUS = 10        # Viscous terms are computed with compact schemes up to this distance: the other schemes derive twice, and would go through the wall
HOLLOW = 6          # Hollows of a smaller radius are treated as inner corners: there, small eddies would grow slowly
CORNER = 4          # Size of the zone around inner corners where the fluid is at rest beyond the wall
THICKNESS = 5       # Smallest thickness of an obstacle
FAR = 14            # Same as MARGIN between a moving obstacle and everything but the other immersed ones: mass is balanced up to 8 points from it
ADVISED = 20        # Points per wavelength, for an accurate reflection
ADVISED_TURNING = 40    # The sound of an obstacle that turns only comes from its ends
FASTEST = 0.5       # Largest Mach number of the walls
TABLE = 11          # Distance up to which the closest segment of a moving wall is tabulated
STAGES = np.array([0, 0.1179799016288171, 0.1846469664944847, 0.24662360430958788, 0.3318395427356208, 0.5, 1.])     # Runge-Kutta algorithm of libfds


def smooth_contour(points, step):
    """Segments of a smooth closed curve. For each of them: ends, normals at both ends, curvature and length."""
    points = np.asarray(points, dtype=float)
    s = np.concatenate([[0], np.cumsum(np.hypot(*(np.roll(points, -1, axis=0) - points).T))])
    curve = CubicSpline(s, np.concatenate([points, points[:1]]), bc_type='periodic')
    s = np.linspace(0, s[-1], max(int(s[-1] / step), 12) + 1)
    x, d1, d2 = curve(s), curve(s, 1), curve(s, 2)
    speed = np.hypot(*d1.T)
    normal = np.column_stack([d1[:, 1], -d1[:, 0]]) / speed[:, None]
    curvature = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / speed**3
    return np.column_stack([x[:-1], x[1:], normal[:-1], normal[1:], (curvature[:-1] + curvature[1:]) / 2, np.hypot(*np.diff(x, axis=0).T)])


def straight(a, b, step):
    """Segments between two points."""
    length = np.hypot(*(b - a))
    n = max(int(np.ceil(length / step)), 1)
    x = a + np.linspace(0, 1, n + 1)[:, None] * (b - a)
    normal = np.tile([(b - a)[1] / length, -(b - a)[0] / length], (n, 1))
    return np.column_stack([x[:-1], x[1:], normal, normal, np.zeros(n), np.full(n, length / n)])


def polygon_contour(points, rounding, step):
    """Segments of a polygon, whose corners can be replaced by arcs."""
    points = np.asarray(points, dtype=float)
    after = np.roll(points, -1, axis=0)
    if not rounding:
        return np.concatenate([straight(a, b, step) for a, b in zip(points, after)])
    arcs, lengths = [], np.hypot(*(after - points).T)
    for i, p in enumerate(points):
        u, v = points[i - 1] - p, after[i] - p
        u, v = u / np.hypot(*u), v / np.hypot(*v)
        turn = v[0] * u[1] - v[1] * u[0]
        if abs(turn) < 1e-9:
            arcs.append((0, p, p, None))
            continue
        half = np.arccos(np.clip(u @ v, -1, 1)) / 2
        cut = rounding / np.tan(half)
        center = p + (u + v) / np.hypot(*(u + v)) * rounding / np.sin(half)
        arcs.append((cut, p + cut * u, p + cut * v, (center, np.sign(turn))))
    if any(arcs[i][0] + arcs[(i + 1) % len(arcs)][0] > lengths[i] * (1 + 1e-9) for i in range(len(arcs))):
        raise ValueError('immersed: rounding is too large for this polygon')
    segments = []
    for i, (_, first, last, arc) in enumerate(arcs):
        if arc:
            center, sign = arc
            start, stop = [np.arctan2(*(x - center)[::-1]) for x in (first, last)]
            angle = (stop - start + np.pi) % (2 * np.pi) - np.pi
            n = max(int(np.ceil(abs(angle) * rounding / step)), 3)
            normal = np.column_stack([f(start + angle * np.arange(n + 1) / n) for f in (np.cos, np.sin)])
            x = center + rounding * normal
            normal = sign * normal
            segments.append(np.column_stack([x[:-1], x[1:], normal[:-1], normal[1:], np.full(n, sign / rounding), np.hypot(*np.diff(x, axis=0).T)]))
        following = arcs[(i + 1) % len(arcs)][1]
        if np.hypot(*(following - last)) > 1e-9 * lengths[i]:
            segments.append(straight(last, following, step))
    return np.concatenate(segments)


class Shape:
    """Closed contour, whose dimensions are in meters: {'circle': radius}, {'ellipse': (a, b)}, {'polygon': points} or {'curve': points}.

    - `center`: position of its origin (0, 0), in the coordinates of the grid
    - `angle`: rotation around this origin, in degrees
    - `rounding`: radius of the corners of a polygon. They are sharp by default
    - `motion`: imposed motion of its origin, and rotation around it. See :py:class:`nsfds3.solver.motion.Motion`
    """

    KINDS = ('circle', 'ellipse', 'polygon', 'curve')

    def __init__(self, values, file=None):
        kinds = [name for name in self.KINDS if name in values] if isinstance(values, dict) else []
        if len(kinds) != 1:
            raise ValueError("immersed: a shape must be given as {'circle': 0.1, 'center': (0., 0.)}, with one of: " + ', '.join(self.KINDS))
        self.values, self.kind = values, kinds[0]
        allowed = {self.kind, 'center', 'angle', 'motion'} | ({'rounding'} if self.kind == 'polygon' else set())
        if set(values) - allowed:
            raise ValueError(f'immersed: {", ".join(map(str, set(values) - allowed))} can not be used with {self.kind}')

        size = {'circle': (), 'ellipse': (2, )}.get(self.kind)
        self.size = self._numbers(self.kind, values[self.kind], size)
        self.center = self._numbers('center', values.get('center', (0., 0.)), (2, ))
        self.angle = float(self._numbers('angle', values.get('angle', 0.), ()))
        self.rounding = float(self._numbers('rounding', values.get('rounding', 0.), ()))
        self.motion = Motion(values['motion'], file) if values.get('motion') is not None else None
        if self.rounding < 0 or size is not None and np.any(self.size <= 0):
            raise ValueError(f'immersed: dimensions of a {self.kind} must be positive')
        if size is None:
            least = 3 if self.kind == 'polygon' else 8
            if self.size.ndim != 2 or self.size.shape[1] != 2 or len(self.size) < least:
                raise ValueError(f'immersed: a {self.kind} must have at least {least} points (x, y)')
            if np.hypot(*(np.roll(self.size, -1, axis=0) - self.size).T).min() == 0:
                raise ValueError(f'immersed: points of a {self.kind} must be different. The contour is closed automatically')
            x, y = self.size.T
            area = (x * np.roll(y, -1) - y * np.roll(x, -1)).sum() / 2
            if area == 0:
                raise ValueError(f'immersed: the {self.kind} has no area')
            if area < 0:
                self.size = self.size[::-1]

    @staticmethod
    def _numbers(name, value, shape):
        try:
            value = np.array(value, dtype=float)
        except (TypeError, ValueError):
            value = None
        if value is None or not np.isfinite(value).all() or shape is not None and value.shape != shape:
            raise ValueError(f'immersed: {name} is not valid')
        return value

    def pose(self, t, dt):
        """Position (x, y, angle) and its first and second derivatives, for each time: array of shape (3, 3, number of times). Angles are in radians."""
        t = np.atleast_1d(t)
        values = self.motion(t, dt) if self.motion else np.zeros((3, 3, len(t)))
        values[0] += np.append(self.center, np.radians(self.angle))[:, None]
        return values

    def local_contour(self, step):
        """Segments of the contour, counterclockwise, in meters, before its translation and its rotation. See `smooth_contour`."""
        if self.kind in ('circle', 'ellipse'):
            t = 2 * np.pi * np.arange(256) / 256
            contour = smooth_contour(np.column_stack([np.cos(t), np.sin(t)]) * self.size, step)
        elif self.kind == 'curve':
            contour = smooth_contour(self.size, step)
        else:
            contour = polygon_contour(self.size, self.rounding, step)
        return contour

    def contour(self, step, position=None):
        """Segments of the contour in the grid. Position: (x, y, angle in radians), initial one by default."""
        *center, angle = (*self.center, np.radians(self.angle)) if position is None else position
        contour, c, s = self.local_contour(step), np.cos(angle), np.sin(angle)
        for i in range(0, 8, 2):
            contour[:, i:i + 2] = contour[:, i:i + 2] @ np.array([[c, s], [-s, c]])
        contour[:, :4] += np.tile(center, 2)
        return contour


class Immersed:
    """Obstacles of the configuration that do not coincide with the grid (`immersed`, in section `[geometry]`).

    Parameters
    ----------
    values: dict, or sequence of dict
        Shapes. See :py:class:`Shape`
    file: pathlib.Path, optional
        Python file that contains the functions given by `motion`
    """

    def __init__(self, values=None, file=None):
        values = () if values is None else (values, ) if isinstance(values, dict) else values
        if not isinstance(values, (tuple, list)):
            raise ValueError('immersed: a sequence of shapes is expected')
        from nsfds3.solver.solids import Solid      # It needs this module
        self.values = tuple(values)
        solid = [isinstance(value, dict) and bool({*Solid.KINDS, 'height'} & set(value)) for value in self.values]
        self.shapes = [(Solid if s else Shape)(value, file) for value, s in zip(self.values, solid)]
        self.solid = any(solid)

    def __bool__(self):
        return bool(self.shapes)

    def __eq__(self, other):
        # Results of the previous versions have no immersed obstacles
        return self.values == (other.values if isinstance(other, Immersed) else ())

    def __repr__(self):
        return '[\n' + ''.join(f'{value},\n' for value in self.values) + ']' if self else 'None'

    @property
    def moving(self):
        """Report whether some obstacles move."""
        return any(shape.motion for shape in self.shapes)

    def outlines(self, step, t=0., dt=None):
        """Points of each contour, in meters, at the time t (s). In 2d only."""
        return [] if self.solid else [shape.contour(step, shape.pose(t, dt)[0, :, 0] if t and shape.motion else None)[:, :2] for shape in self.shapes]

    def check(self, cfg):
        """Check that the other options can be used with these obstacles."""
        if not self:
            return
        if cfg.geo.flat:
            raise ValueError('immersed: not available with flat')
        flat = [shape.kind for shape in self.shapes if isinstance(shape, Shape)]
        if cfg.ndim == 3 and flat:
            raise ValueError(f'immersed: {flat[0]} is a 2d shape. Give its `height` along z, or use sphere, ellipsoid, box or torus')
        if cfg.ndim == 2 and self.solid:
            raise ValueError('immersed: sphere, ellipsoid, box, torus and `height` are only available in 3d')
        for name, used in (('curvname', cfg.geo.curvname), ('wall losses', cfg.sol.losses), ('les', cfg.sol.les),
                           ('selective filter = False', not cfg.sol.flt), ('medium = water', cfg.tp.medium == 'water'), ('relaxation', cfg.relaxation),
                           ('[flow], without viscous fluxes', cfg.flow and not cfg.sol.vsc), ('[jet]', cfg.jet), ('[atmosphere]', cfg.atmosphere)):
            if used:
                raise ValueError(f'immersed: not available with {name}')


def nearest(contour, points):
    """Closest point of a contour for each point: distance (< 0 inside), position, normal, curvature, and whether it is an inner corner."""
    n = len(contour)
    middle = (contour[:, :2] + contour[:, 2:4]) / 2
    _, candidates = cKDTree(middle).query(points, k=min(8, n))
    a, edge = contour[candidates, :2], contour[candidates, 2:4] - contour[candidates, :2]
    t = np.clip(((points[:, None] - a) * edge).sum(-1) / (edge**2).sum(-1), 0, 1)
    distance = ((points[:, None] - a - t[..., None] * edge)**2).sum(-1)
    best, rows = distance.argmin(1), np.arange(len(points))
    index, t, distance = candidates[rows, best], t[rows, best][:, None], np.sqrt(distance[rows, best])
    foot = contour[index, :2] + t * (contour[index, 2:4] - contour[index, :2])
    normal = contour[index, 4:6] + t * (contour[index, 6:8] - contour[index, 4:6])

    # Between two segments: mean of both normals. If they are different, it is a corner
    other = np.where(t == 0, contour[(index - 1) % n, 6:8], np.where(t == 1, contour[(index + 1) % n, 4:6], normal))
    corner = abs(other - normal).sum(1) > 0.05
    out = points - foot
    sign = np.where((out * (normal + other)).sum(1) >= 0, 1., -1.)
    radial = corner & (distance > 1e-3)
    normal[radial] = (sign[:, None] * out / np.maximum(distance, 1e-30)[:, None])[radial]
    normal /= np.hypot(*normal.T)[:, None]
    return sign * distance, foot, normal, np.where(corner, 0., contour[index, 8]), corner & (sign < 0)


def faces(contour):
    """Smallest thickness of a contour, and smallest distance between two of its faces through the fluid, in grid steps. Infinite beyond MARGIN."""
    middle, normal = (contour[:, :2] + contour[:, 2:4]) / 2, contour[:, 4:6]
    pairs = cKDTree(middle).query_pairs(MARGIN, output_type='ndarray').reshape(-1, 2)
    pairs = pairs[(normal[pairs[:, 0]] * normal[pairs[:, 1]]).sum(1) < -0.7]
    gap = middle[pairs[:, 1]] - middle[pairs[:, 0]]
    way, size = (gap * normal[pairs[:, 0]]).sum(1), np.hypot(*gap.T)
    return size[way < 0].min(initial=np.inf), size[way > 0].min(initial=np.inf)


def hollows(contour):
    """Points of a contour, in grid steps, that are inner corners or too rounded hollows."""
    after = np.roll(contour, -1, axis=0)
    turn = contour[:, 6] * after[:, 5] - contour[:, 7] * after[:, 4]
    return np.vstack([contour[turn < -0.05, 2:4], contour[contour[:, 8] < -1 / HOLLOW, :2]])


def extrapolation(x, y, position, inner):
    """Weights of the points of the fluid that give the values at a ghost, on the normal of the wall.

    Parameters
    ----------
    x, y: array
        Position of the points of the fluid along the normal and along the wall, from the foot of the ghost
    position: float
        Position of the ghost along the normal
    inner: bool
        Inner corner: there is no velocity at all

    Returns
    -------
    normal, tangential, wall, pressure, factor
        Weights for the normal and tangential velocities, for the tangential velocity at the wall, and for the pressure, and factor of its slope
    """
    scale = np.hypot(x, y).max()
    x, y, position = x / scale, y / scale, position / scale
    ones = np.ones_like(x)
    odd = np.linalg.pinv(np.column_stack([x, y, x**2, x * y, y**2]))       # Null at the foot
    even = np.linalg.pinv(np.column_stack([ones, y, x**2, x * y, y**2]))   # No slope along the normal
    free = np.linalg.pinv(np.column_stack([ones, y, x**2, x * y, y**2, x]))
    normal = position * odd[0] + position**2 * odd[2]
    pressure = even[0] + position**2 * even[2]
    if inner:
        normal = tangential = wall = np.zeros_like(x)
    else:
        tangential, wall = free[0] + position**2 * free[2] + position * free[5], free[0]
    return normal, tangential, wall, pressure, scale * (position - pressure @ x)


def regular_part(axis, step, center):
    """First and last points of the part of an axis whose steps are constant, around `center`, or None."""
    axis = np.asarray(axis)
    regular = np.append(abs(np.diff(axis) - step) <= 1e-6 * step, False)
    n = int(np.clip(np.searchsorted(axis, center, side='right') - 1, 0, len(axis) - 2))
    if not regular[n]:                      # In an absorbing zone: closest regular part
        found = np.flatnonzero(regular)
        if not len(found):
            return None
        n = int(found[abs(found - n).argmin()])
    breaks = np.flatnonzero(~regular)
    before = breaks[breaks < n]
    return int(before[-1]) + 1 if len(before) else 0, int(breaks[breaks > n][0])


class PlacementError(ValueError):
    """Immersed obstacles are not where they should be."""


class Problem:
    """What prevents a simulation with immersed obstacles.

    Attributes
    ----------
    kind: str
        side, grid, obstacles, thickness, faces, speed, corners, or steps
    message: str
        What is wrong, and what to do
    shapes: tuple of int
        Numbers of the obstacles, from 0
    time: float or None
        First time at which it occurs, in s
    values: dict
        Numbers and names of the message, for the programs that write it in another way
    """

    def __init__(self, kind, message, shapes=(), time=None, values=None):
        self.kind, self.message, self.shapes, self.time, self.values = kind, message, tuple(shapes), time, values or {}

    def __str__(self):
        return self.message


class Placement:
    """Positions of the immersed obstacles during the whole simulation, and what is wrong with them.

    Parameters
    ----------
    cfg: CfgSetup
        Configuration of the simulation
    msh: CartesianGrid
        Grid

    Attributes
    ----------
    times: array
        Times at which positions are checked: obstacles move by one grid step at most between two of them
    points: list of array
        Points of each contour at these times, in meters: shape (number of times, number of points, 2)
    problems: list of Problem
        Everything that is wrong
    """

    SIDES = (('left', 'right'), ('bottom', 'top'))

    def __init__(self, cfg, msh):
        self.shapes, self.step, self.problems, self.viscous = cfg.geo.immersed.shapes, min(msh.steps), [], cfg.sol.vsc
        self.c0 = cfg.tp._c0 if cfg.tp.norm else cfg.tp.c0
        self._sample(np.arange(cfg.sol.nt + 1) * cfg.seconds, cfg.seconds)
        if abs(msh.steps[0] - msh.steps[1]) > 1e-6 * self.step:
            self._add('steps', 'steps must be the same along x and y')
            return
        for n, shape in enumerate(self.shapes):
            self._check_shape(n, shape)
            self._check_sides(n, shape, msh, cfg.geo.bc)
            self._check_boxes(n, shape, msh)
            for other in range(n):
                self._check_pair(other, n)

    def check(self):
        """Raise an error if something is wrong."""
        if self.problems:
            raise PlacementError('immersed: ' + '\n          '.join(map(str, self.problems)))

    def _add(self, kind, message, *shapes, time=None, **values):
        values = {k: v if isinstance(v, str) else float(v) for k, v in values.items()}
        self.problems.append(Problem(kind, message, shapes, None if time is None else float(time), values))

    def _name(self, n):
        return f'obstacle {n + 1} ({self.shapes[n].kind})' if len(self.shapes) > 1 else f'the {self.shapes[n].kind}'

    def _when(self, n):
        """Text that describes a time."""
        return f' at t = {1e3 * self.times[n]:.3g} ms' if n else ''

    def _sample(self, t, dt):
        """Positions to check."""
        paths, contours, distance, self.speeds = [], [], np.zeros(len(t)), []
        for shape in self.shapes:
            path, contour = shape.pose(t, dt), shape.local_contour(STEP * self.step)
            radius = np.hypot(*contour[:, :2].T).max()
            self.speeds.append((np.hypot(path[1, 0], path[1, 1]) + radius * abs(path[1, 2])).max())
            distance = np.maximum(distance, np.append(0, np.cumsum(np.hypot(*np.diff(path[0, :2])) + radius * abs(np.diff(path[0, 2])))))
            paths.append(path[0])
            contours.append(contour)
        chosen = self._chosen(distance)
        self.times, self.points, self.turns = t[chosen], [], [np.ptp(path[2]) > 1e-9 for path in paths]
        self.paths = [path[:, chosen] for path in paths]
        for contour, path in zip(contours, self.paths):
            x, y = contour[:, :2].T
            c, s = np.cos(path[2])[:, None], np.sin(path[2])[:, None]
            self.points.append(np.stack([path[0][:, None] + c * x - s * y, path[1][:, None] + s * x + c * y], -1))

    def _chosen(self, distance):
        """Times to check: obstacles move by one grid step between two of them. `distance`: largest distance covered at each time."""
        if not distance[-1]:
            return np.array([0])
        count = min(int(distance[-1] / self.step) + 1, 5000)
        return np.unique(np.append(np.searchsorted(distance, np.linspace(0, distance[-1], count + 1)[:-1]), len(distance) - 1))

    @property
    def advised(self):
        """Advised number of points per wavelength."""
        return ADVISED_TURNING if any(self.turns) else ADVISED

    def _margin(self, n):
        return max(FAR if self.shapes[n].motion else MARGIN, VISCOUS + 6 if self.viscous else 0)

    def _check_shape(self, n, shape):
        """Thickness, distance between the faces, velocity, and corners."""
        name = self._name(n)
        self._check_speed(n)
        if shape.kind == 'polygon' and not shape.rounding and self.turns[n]:
            self._add('corners', f'{name} turns, and its sharp corners are not accurate. Use `rounding`', n)
        contour = shape.local_contour(STEP * self.step)
        contour[:, :4] /= self.step
        self._check_faces(n, *[size * self.step for size in faces(contour)])

    def _check_speed(self, n):
        if self.speeds[n] > FASTEST * self.c0:
            self._add('speed', f'{self._name(n)} moves at Mach {self.speeds[n] / self.c0:.2f}. It must be lower than {FASTEST}', n, mach=self.speeds[n] / self.c0, needed=FASTEST)

    def _check_faces(self, n, thickness, hole):
        """Thickness, and distance between two faces, in meters."""
        name = self._name(n)
        if thickness < THICKNESS * self.step:
            self._add('thickness', f'{name} is {thickness:.3g} m thick: at least {THICKNESS} grid steps are needed. Refine the grid (steps of {thickness / THICKNESS:.2g} m), or make it thicker', n, found=thickness, needed=THICKNESS, step=thickness / THICKNESS)
        if hole < MARGIN * self.step:
            self._add('faces', f'two faces of {name} are {hole:.3g} m from each other: at least {MARGIN} grid steps are needed. Refine the grid (steps of {hole / MARGIN:.2g} m)', n, found=hole, needed=MARGIN, step=hole / MARGIN)

    def _check_sides(self, n, shape, msh, bc):
        """Distance to the sides of the domain and to the absorbing zones."""
        points, margin = self.points[n], self._margin(n)
        for i, axis in enumerate([np.asarray(getattr(msh, name)) for name in 'xyz'[:len(self.SIDES)]]):
            part = regular_part(axis, self.step, (points[0, :, i].min() + points[0, :, i].max()) / 2)
            if part is None:
                self._add('side', 'the grid must be regular around the obstacles', n, zone='irregular')
                return
            for k, (end, sign) in enumerate(zip(part, (1, -1))):
                missing = margin * self.step - ((points[..., i] - axis[end]) * sign).min(1)
                if missing.max() > 1e-6 * self.step:
                    first = int((missing > 1e-6 * self.step).argmax())
                    # Beyond the end of the regular part, steps grow: absorbing zone, or option `stretch`
                    zone = 'side' if end in (0, len(axis) - 1) else 'absorbing' if bc[2 * i + k] == 'A' else 'stretched'
                    side = {'side': 'the {} side of the domain', 'absorbing': 'the absorbing zone of the {} side',
                            'stretched': 'the stretched part of the grid on the {} side'}[zone].format(self.SIDES[i][k])
                    self._add('side', f'{self._name(n)} is too close to {side}{self._when(first)}: it lacks {missing.max():.2g} m '
                              f'({margin} grid steps are needed, {margin * self.step:.3g} m)', n, time=self.times[first],
                              zone=zone, side=self.SIDES[i][k], missing=missing.max(), needed=margin * self.step)

    def _check_boxes(self, n, shape, msh):
        """Distance to the obstacles that follow the grid."""
        points, margin, axes = self.points[n], self._margin(n) * self.step, (np.asarray(msh.x), np.asarray(msh.y))
        low, high = points.min(1), points.max(1)
        for m, obstacle in enumerate(msh.obstacles, 1):
            close = np.logical_and.reduce([(axes[i][first] <= high[:, i] + margin) & (axes[i][last] >= low[:, i] - margin) for i, (first, last) in enumerate(obstacle.cn)])
            if close.any():
                first = int(close.argmax())
                self._add('grid', f'{self._name(n)} is too close to the obstacle {m} of the grid{self._when(first)}: {margin:.3g} m are needed ({self._margin(n)} grid steps)', n, time=self.times[first], obstacle=m, needed=margin)

    def _check_pair(self, a, b):
        """Distance between two immersed obstacles."""
        needed = (MARGIN + bool(self.shapes[a].motion or self.shapes[b].motion)) * self.step
        # Contours are only compared when the circles around them are close enough
        moving = self.shapes[a].motion or self.shapes[b].motion
        circles = [(p := self.paths[n][:2, :None if moving else 1].T, np.sqrt(((self.points[n][0] - p[0])**2).sum(-1).max())) for n in (a, b)]
        gaps = np.hypot(*(circles[0][0] - circles[1][0]).T) - circles[0][1] - circles[1][1]
        for k in np.flatnonzero(gaps < needed):
            gaps[k] = cKDTree(self.points[a][k]).query(self.points[b][k])[0].min()
        inside = [self._inside(self.points[a][0], self.points[b][0, 0]) or self._inside(self.points[b][0], self.points[a][0, 0])]
        if gaps.min() < needed or inside[0]:
            first, closest = 0 if inside[0] else int((gaps < needed).argmax()), int(gaps.argmin())
            distance = 'overlap' if inside[0] else f'are only {gaps.min():.2g} m from each other{self._when(closest)}'
            self._add('obstacles', f'obstacles {a + 1} and {b + 1} {distance}: at least {round(needed / self.step)} grid steps are needed between two obstacles, {needed:.3g} m', a, b, time=self.times[first],
                      found=0 if inside[0] else gaps.min(), needed=needed)

    @staticmethod
    def _inside(contour, point):
        """Report whether a point is inside a contour."""
        (x, y), after = (contour - point).T, np.roll(contour - point, -1, axis=0)
        turn = np.arctan2(x * after[:, 1] - y * after[:, 0], x * after[:, 0] + y * after[:, 1])
        return abs(turn.sum()) > np.pi


def highest_frequency(cfg):
    """Highest frequency of the sources and of the motions, in Hz. 0 if there is none."""
    sources = [s._f for s in cfg.src if isinstance(s._f, (int, float))]
    motions = [float(s.motion.frequency) for s in cfg.geo.immersed.shapes if s.motion]
    return max(map(abs, sources + motions), default=0)


def flow_around(cfg, msh, velocity):
    """Uniform flow that goes around the immersed obstacles, and is at rest on their walls.

    A uniform flow stopped at once by the walls would make a strong wave. Here, the stream function is constant on each wall: the divergence is zero.
    """
    if msh.ndim == 3:
        from nsfds3.solver.solids import flow_around as around
        return around(cfg, msh, velocity)
    u, v = velocity
    axes = np.asarray(msh.x), np.asarray(msh.y)
    x, y = np.meshgrid(*axes, indexing='ij')
    uniform = u * y - v * x
    stream, inside = uniform.copy(), np.zeros(x.shape, dtype=bool)
    for shape in cfg.geo.immersed.shapes:
        contour = shape.contour(STEP * min(msh.steps))
        center = (contour[:, :2].min(0) + contour[:, :2].max(0)) / 2
        size = np.hypot(*(contour[:, :2] - center).T).max()
        around = np.flatnonzero(np.hypot(x - center[0], y - center[1]) < 5 * size)
        for part in np.array_split(around, len(around) // 100000 + 1):
            distance = nearest(contour, np.stack([x.ravel()[part], y.ravel()[part]], -1))[0]
            weight = np.exp(-(np.maximum(distance, 0) / size)**2)
            stream.ravel()[part] -= weight * (uniform.ravel()[part] - u * center[1] + v * center[0])
            inside.ravel()[part] |= distance <= 0
    fields = np.gradient(stream, axes[1], axis=1), -np.gradient(stream, axes[0], axis=0)
    return [np.where(inside, 0., field) for field in fields]


class ImmersedWalls:
    """Points of the grid that describe the immersed walls, and their coefficients.

    Parameters
    ----------
    cfg: CfgSetup
        Configuration of the simulation
    msh: CartesianGrid
        Grid used for the simulation

    Attributes
    ----------
    fluid: array of bool
        Points of the fluid
    arrays: dict
        Arguments of the solver. See `libfds.cfdtd.cFdtd2d.set_immersed`
    """

    def __init__(self, cfg, msh):
        self.shape = msh.shape
        self.step = min(msh.steps)
        Placement(cfg, msh).check()
        contours = [self._normalize(shape.contour(STEP * self.step), (msh.x, msh.y)) for shape in cfg.geo.immersed.shapes]

        points = np.stack(np.meshgrid(*[np.arange(n) for n in self.shape], indexing='ij'), -1).reshape(-1, 2)
        distance, foot, normal = np.full(len(points), np.inf), np.zeros((len(points), 2)), np.zeros((len(points), 2))
        curvature, inner = np.zeros(len(points)), np.zeros(len(points), dtype=bool)
        for contour in contours:
            low, high = contour[:, :2].min(0) - MARGIN, contour[:, :2].max(0) + MARGIN
            around = np.flatnonzero(((points >= low) & (points <= high)).all(1))
            d, *others = nearest(contour, points[around].astype(float))
            new = d < distance[around]
            for array, value in zip((distance, foot, normal, curvature, inner), (d, *others)):
                array[around[new]] = value[new]

        for contour in contours:
            hollow = hollows(contour)
            if len(hollow):
                inner |= cKDTree(hollow).query(foot)[0] < CORNER

        fluid = (distance >= CLOSE).reshape(self.shape)
        self.fluid = fluid
        widths = [self._widths(fluid, axis) for axis in range(2)]
        near = fluid & ((widths[0] < 5) | (widths[1] < 5))
        used = np.zeros(self.shape, dtype=bool)
        for axis, width in enumerate(widths):
            for step in range(1, 6):
                for sign in (-1, 1):
                    used |= np.roll(near & (width >= step), sign * step, axis=axis)
        if cfg.sol.vsc:                     # Cross derivatives
            used |= binary_dilation(fluid, np.ones((3, 3)))
        ghosts = np.flatnonzero(used & ~fluid)
        solid = np.flatnonzero(~used & ~fluid)

        around = np.flatnonzero(fluid.ravel() & (distance < 15))
        gap, support = cKDTree(points[around]).query(foot[ghosts], k=SUPPORT)
        if gap.max(initial=0) > 8:
            raise ValueError('immersed: not enough points of the fluid close to a wall')
        support = around[support]
        weights, geometry = np.zeros((4, len(ghosts), SUPPORT)), np.zeros((len(ghosts), 4))
        for i, ghost in enumerate(ghosts):
            nx, ny = normal[ghost]
            x, y = ((points[support[i]] - foot[ghost]) @ np.array([[nx, -ny], [ny, nx]])).T
            position = (points[ghost] - foot[ghost]) @ normal[ghost]
            *weights[:, i], factor = extrapolation(x, y, position, inner[ghost])
            geometry[i] = nx, ny, curvature[ghost], factor
        # Entropy: positive weights, that can not amplify anything
        entropy = 1 / np.maximum(((points[support] - points[ghosts][:, None])**2).sum(-1), 1.)
        entropy /= entropy.sum(1)[:, None]
        self.arrays = {'near': np.flatnonzero(near), 'hx': widths[0][near], 'hy': widths[1][near], 'ghosts': ghosts, 'support': support, 'solid': solid,
                       'wn': weights[0], 'wt': weights[1], 'wb': weights[2], 'wp': weights[3], 'ws': entropy, 'geometry': geometry}
        if cfg.sol.vsc:
            gap = distance_transform_cdt(fluid, 'chessboard')
            around = fluid & (gap <= VISCOUS)
            # No slip: the tangential velocity is zero at the wall too
            self.arrays |= {'wt': weights[0].copy(), 'wb': np.zeros_like(entropy), 'viscous': np.flatnonzero(around),
                            'vx': widths[0][around], 'vy': widths[1][around], 'vc': np.minimum(gap, 4)[around]}

    def _normalize(self, contour, axes):
        """Contour in grid steps: the point (i, j) of the grid is at (i, j)."""
        contour = self._grid_units(contour)
        contour[:, :4] += np.tile(self._origin((contour[:, :2].min(0) + contour[:, :2].max(0)) / 2 * self.step, axes), 2)
        return contour

    def _origin(self, center, axes):
        """Index of x = 0 and y = 0, if the grid was as regular everywhere as it is around this center."""
        firsts = [regular_part(axis, self.step, c)[0] for axis, c in zip(axes, center)]
        return np.array([first - axis[first] / self.step for axis, first in zip(axes, firsts)])

    def _grid_units(self, contour):
        """Contour in grid steps, without translation."""
        contour = contour.copy()
        contour[:, [0, 1, 2, 3, 9]] /= self.step
        contour[:, 8] *= self.step
        return contour

    @staticmethod
    def _widths(fluid, axis):
        """Half width of the centered schemes: they only use GHOSTS points beyond the wall."""
        width = np.full(fluid.shape, 5)
        for step in range(5, 0, -1):
            wall = ~np.roll(fluid, step, axis=axis) | ~np.roll(fluid, -step, axis=axis)
            width[wall] = min(step - 1 + GHOSTS, 5)
        return width


class MovingWalls(ImmersedWalls):
    """Immersed walls, some of which move. Points and coefficients are computed by libfds for each position.

    Parameters
    ----------
    cfg: CfgSetup
        Configuration of the simulation
    msh: CartesianGrid
        Grid used for the simulation
    csolver: cFdtd2d, or cFdtd3d
        Solver
    it: int
        Iteration from which the simulation begins
    """

    PLACEMENT = Placement

    def __init__(self, cfg, msh, csolver, it=0):
        self.csolver = csolver
        self.shape = msh.shape
        self.step = min(msh.steps)
        self.shapes = cfg.geo.immersed.shapes
        self.seconds, self.scale = cfg.seconds, cfg.seconds / cfg.dt      # Scale of the velocities, 1 if they are not normalized
        placement = self.PLACEMENT(cfg, msh)
        placement.check()
        self.origins = self._origins(placement, msh)
        fields = [np.asarray(getattr(csolver, name)) for name in ('r', 'ru', 'rv', 're', *(('rw', ) if msh.ndim == 3 else ()))]
        saved = [field.copy() for field in fields] if it else []
        csolver.set_moving([self._body(shape) for shape in self.shapes], self.poses(it))
        # The solver has filled the points beyond the walls. For a simulation that is resumed, it must be done at the beginning of the next iteration,
        # after the first part of the balance of mass and energy: otherwise, the correction is not the same
        for field, values in zip(fields, saved):
            field[...] = values

    def _origins(self, placement, msh):
        """Position in the grid of the origin of the coordinates, for each obstacle."""
        return [self._origin(points.mean((0, 1)), (msh.x, msh.y)) for points in placement.points]

    def _body(self, shape):
        """Description of an obstacle for the solver."""
        return self._section(self._grid_units(shape.local_contour(STEP * self.step))) | {'moving': bool(shape.motion)}

    @staticmethod
    def _section(contour, reach=TABLE):
        """Contour in grid steps, and table of its closest segments up to the distance `reach`."""
        half = int(np.ceil(np.hypot(*contour[:, :2].T).max())) + reach + 1
        axis = np.arange(4 * half + 1) / 2 - half
        points = np.stack(np.meshgrid(axis, axis, indexing='ij'), -1).reshape(-1, 2)
        gap, table = cKDTree((contour[:, :2] + contour[:, 2:4]) / 2).query(points)
        for part in np.array_split(np.flatnonzero(gap > reach), max(len(points) // 100000, 1)):
            if len(part):
                table[part] = np.where(nearest(contour, points[part])[0] > 0, -1, -2)
        table = table.reshape(len(axis), -1)
        return {'segments': contour, 'hollow': hollows(contour), 'corner': CORNER, 'table': table}

    def poses(self, it):
        """Positions of the obstacles during the iteration that follows `it`, for the solver."""
        t, out = (it + STAGES) * self.seconds, np.zeros((len(STAGES), len(self.shapes), 9))
        for i, shape in enumerate(self.shapes):
            position, velocity, acceleration = shape.pose(t, self.seconds)
            out[:, i, :2] = (position[:2] / self.step + self.origins[i][:, None]).T
            out[:, i, 2:4] = velocity[:2].T * self.scale
            out[:, i, 4:6] = acceleration[:2].T * self.scale**2 * self.step
            out[:, i, 6] = position[2]
            out[:, i, 7] = velocity[2] * self.scale * self.step
            out[:, i, 8] = acceleration[2] * (self.scale * self.step)**2
        return out

    def update(self, it):
        """Move the obstacles during the iteration `it`."""
        self.csolver.move(self.poses(it - 1))

    @property
    def fluid(self):
        """Points of the fluid."""
        return self.csolver.moving_fluid

    @property
    def state(self):
        """What is needed to resume a simulation: errors of mass and energy that are not given back yet."""
        return self.csolver.moving_errors

    @state.setter
    def state(self, value):
        self.csolver.moving_errors = value
