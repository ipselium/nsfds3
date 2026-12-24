"""Rigid walls that do not coincide with the grid (immersed walls), in 2d and without viscosity.

The points beyond the wall that are used by the schemes (ghosts) are extrapolated from the fluid, with polynomials of order 2 that satisfy
the conditions of the wall: no flow through it, and a slope of the pressure given by its curvature. This is the ROD method
(reconstruction for off-site data) [1]_, studied for moving walls in [2]_. Only 2 ghosts are used along each axis: the centered
schemes and filters are narrower close to the wall. See the page `immersed_walls` of the documentation.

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
from scipy.spatial import cKDTree


STEP = 0.4          # Length of the segments of the contours (in grid steps, as below)
CLOSE = 0.2         # Points of the fluid that are closer to the wall are extrapolated too
GHOSTS = 2          # Points beyond the wall used by the schemes
SUPPORT = 18        # Points of the fluid used to extrapolate
MARGIN = 11         # Smallest distance to the other walls, to the sides and to the absorbing zones
HOLLOW = 6          # Hollows of a smaller radius are treated as inner corners: there, small eddies would grow slowly
CORNER = 4          # Size of the zone around inner corners where the fluid is at rest beyond the wall
THICKNESS = 5       # Smallest thickness of an obstacle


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
    """

    KINDS = ('circle', 'ellipse', 'polygon', 'curve')

    def __init__(self, values):
        kinds = [name for name in self.KINDS if name in values] if isinstance(values, dict) else []
        if len(kinds) != 1:
            raise ValueError("immersed: a shape must be given as {'circle': 0.1, 'center': (0., 0.)}, with one of: " + ', '.join(self.KINDS))
        self.values, self.kind = values, kinds[0]
        allowed = {self.kind, 'center', 'angle'} | ({'rounding'} if self.kind == 'polygon' else set())
        if set(values) - allowed:
            raise ValueError(f'immersed: {", ".join(map(str, set(values) - allowed))} can not be used with {self.kind}')

        size = {'circle': (), 'ellipse': (2, )}.get(self.kind)
        self.size = self._numbers(self.kind, values[self.kind], size)
        self.center = self._numbers('center', values.get('center', (0., 0.)), (2, ))
        self.angle = float(self._numbers('angle', values.get('angle', 0.), ()))
        self.rounding = float(self._numbers('rounding', values.get('rounding', 0.), ()))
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

    def contour(self, step):
        """Segments of the contour, counterclockwise, in meters. See `smooth_contour`."""
        if self.kind in ('circle', 'ellipse'):
            t = 2 * np.pi * np.arange(256) / 256
            contour = smooth_contour(np.column_stack([np.cos(t), np.sin(t)]) * self.size, step)
        elif self.kind == 'curve':
            contour = smooth_contour(self.size, step)
        else:
            contour = polygon_contour(self.size, self.rounding, step)
        c, s = np.cos(np.radians(self.angle)), np.sin(np.radians(self.angle))
        for i in range(0, 8, 2):
            contour[:, i:i + 2] = contour[:, i:i + 2] @ np.array([[c, s], [-s, c]])
        contour[:, :4] += np.tile(self.center, 2)
        return contour


class Immersed:
    """Obstacles of the configuration that do not coincide with the grid (`immersed`, in section `[geometry]`).

    Parameters
    ----------
    values: dict, or sequence of dict
        Shapes. See :py:class:`Shape`
    """

    def __init__(self, values=None):
        values = () if values is None else (values, ) if isinstance(values, dict) else values
        if not isinstance(values, (tuple, list)):
            raise ValueError('immersed: a sequence of shapes is expected')
        self.values = tuple(values)
        self.shapes = [Shape(value) for value in self.values]

    def __bool__(self):
        return bool(self.shapes)

    def __eq__(self, other):
        # Results of the previous versions have no immersed obstacles
        return self.values == (other.values if isinstance(other, Immersed) else ())

    def __repr__(self):
        return '[\n' + ''.join(f'{value},\n' for value in self.values) + ']' if self else 'None'

    def outlines(self, step):
        """Points of each contour, in meters."""
        return [shape.contour(step)[:, :2] for shape in self.shapes]

    def check(self, cfg):
        """Check that the other options can be used with these obstacles."""
        if not self:
            return
        if cfg.ndim != 2 or cfg.geo.flat:
            raise ValueError('immersed: only available in 2d')
        for name, used in (('curvname', cfg.geo.curvname), ('viscous fluxes = True', cfg.sol.vsc), ('wall losses', cfg.sol.losses), ('les', cfg.sol.les),
                           ('selective filter = False', not cfg.sol.flt), ('medium = water', cfg.tp.medium == 'water'), ('relaxation', cfg.relaxation),
                           ('[flow]', cfg.flow), ('[jet]', cfg.jet), ('[atmosphere]', cfg.atmosphere)):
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
        if abs(msh.steps[0] - msh.steps[1]) > 1e-6 * self.step:
            raise ValueError('immersed: steps must be the same along x and y')
        contours = [self._normalize(shape.contour(STEP * self.step), msh) for shape in cfg.geo.immersed.shapes]
        self._check_shapes(contours)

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
            after = np.roll(contour, -1, axis=0)
            turn = contour[:, 6] * after[:, 5] - contour[:, 7] * after[:, 4]
            hollow = np.vstack([contour[turn < -0.05, 2:4], contour[contour[:, 8] < -1 / HOLLOW, :2]])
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

    def _normalize(self, contour, msh):
        """Contour in grid steps: the point (i, j) of the grid is at (i, j)."""
        contour = contour.copy()
        for i, axis in enumerate((msh.x, msh.y)):
            axis = np.asarray(axis)
            values = contour[:, [i, i + 2]]
            if values.min() < axis[0] or values.max() > axis[-1]:
                raise ValueError(f'immersed: obstacles must be into the domain, which goes from {axis[0]:.4g} to {axis[-1]:.4g} m along {"xy"[i]}')
            first, last = np.searchsorted(axis, values.min()) - 1 - MARGIN, np.searchsorted(axis, values.max()) + MARGIN
            if first < 0 or last > len(axis) - 1:
                raise ValueError(f'immersed: at least {MARGIN} points are needed between an obstacle and the sides of the domain')
            steps = np.diff(axis[first:last + 1])
            if abs(steps - self.step).max() > 1e-6 * self.step:
                raise ValueError(f'immersed: the grid must be regular around the obstacles, up to {MARGIN} points. They are too close to an absorbing zone, or `stretch` is used')
            contour[:, [i, i + 2]] = first + (values - axis[first]) / self.step
        for obstacle in msh.obstacles:
            if all(first <= contour[:, [i, i + 2]].max() + MARGIN and last >= contour[:, [i, i + 2]].min() - MARGIN for i, (first, last) in enumerate(obstacle.cn)):
                raise ValueError(f'immersed: at least {MARGIN} points are needed between an immersed obstacle and the other ones')
        contour[:, 8] *= self.step
        contour[:, 9] /= self.step
        return contour

    @staticmethod
    def _check_shapes(contours):
        """Check the thickness of the obstacles, and the distance between them and between their own faces."""
        for i, contour in enumerate(contours):
            middle, normal = (contour[:, :2] + contour[:, 2:4]) / 2, contour[:, 4:6]
            tree = cKDTree(middle)
            for a, b in tree.query_pairs(MARGIN, output_type='ndarray').reshape(-1, 2):
                if normal[a] @ normal[b] < -0.7:
                    way = (middle[b] - middle[a]) @ normal[a]
                    if way < 0 and np.hypot(*(middle[b] - middle[a])) < THICKNESS:
                        raise ValueError(f'immersed: obstacles must be at least {THICKNESS} grid steps thick. Refine the grid')
                    if way > 0:
                        raise ValueError(f'immersed: at least {MARGIN} grid steps are needed between two faces of an obstacle. Refine the grid')
            for other in contours[:i]:
                distance, *_ = nearest(other, middle)
                if distance.min() < MARGIN or nearest(contour, other[:, :2])[0].min() < MARGIN:
                    raise ValueError(f'immersed: at least {MARGIN} points are needed between two obstacles')

    @staticmethod
    def _widths(fluid, axis):
        """Half width of the centered schemes: they only use GHOSTS points beyond the wall."""
        width = np.full(fluid.shape, 5)
        for step in range(5, 0, -1):
            wall = ~np.roll(fluid, step, axis=axis) | ~np.roll(fluid, -step, axis=axis)
            width[wall] = min(step - 1 + GHOSTS, 5)
        return width
