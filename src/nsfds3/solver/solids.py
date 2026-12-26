"""Rigid walls that do not coincide with the grid (immersed walls), in 3d.

The method is the same as in 2d: see :py:mod:`nsfds3.solver.immersed`. Here, obstacles are described by the distance to their surface: no mesh
of the surface is needed. See the page `immersed_walls` of the documentation.
"""

import copy

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_cdt
from scipy.spatial import Delaunay, cKDTree

from nsfds3.solver.immersed import (CLOSE, CORNER, MARGIN, STEP, TABLE, VISCOUS, ImmersedWalls, MovingWalls, Placement, Shape, faces, hollows, nearest)
from nsfds3.solver.motion import Motion


SUPPORT = 45        # Points of the fluid used to extrapolate
EDGES = 1.5         # Smallest radius of the edges of moving obstacles: calculations diverge after about 6,000 time steps if they are sharp
CHUNK = 100_000     # Points treated at once


def rotation(axis, angle):
    """Matrix of a rotation around an axis, in degrees."""
    x, y, z = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    cross, angle = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]), np.radians(angle)
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


def outer(a, b):
    """Tensor products of two arrays of vectors."""
    return a[:, :, None] * b[:, None, :]


class Solid:
    """Closed surface, whose dimensions are in meters: {'sphere': radius}, {'ellipsoid': (a, b, c)}, {'box': (length, width, height)},
    {'torus': (radius of the ring, radius of its section)}, or a 2d contour of the plane xy with a height, as {'circle': radius, 'height': height}.

    - `center`: position of its center, in the coordinates of the grid
    - `angle`, `axis`: rotation around an axis that goes through this center, in degrees. The axis is z by default
    - `rounding`: radius of the edges of a box, or of a contour with a height. They are sharp by default
    - `motion`: imposed motion of its center, and rotation around it. See :py:class:`nsfds3.solver.motion.Motion`
    """

    KINDS = ('sphere', 'ellipsoid', 'box', 'torus')

    def __init__(self, values, file=None):
        self.values = values
        kinds = [name for name in (*self.KINDS, *(Shape.KINDS if 'height' in values else ())) if name in values]
        if len(kinds) != 1:
            raise ValueError("immersed: a shape must be given as {'sphere': 0.1, 'center': (0., 0., 0.)}, with one of: " + ', '.join(self.KINDS)
                             + ', or with `height` and one of: ' + ', '.join(Shape.KINDS))
        self.kind = kinds[0]
        self.extruded = self.kind in Shape.KINDS
        allowed = {self.kind, 'center', 'angle', 'axis', 'motion'} | ({'height'} if self.extruded else set()) | ({'rounding'} if self.extruded or self.kind == 'box' else set())
        if set(values) - allowed:
            raise ValueError(f'immersed: {", ".join(map(str, set(values) - allowed))} can not be used with {self.kind}')

        number = Shape._numbers
        self.center = number('center', values.get('center', (0., 0., 0.)), (3, ))
        self.angle = float(number('angle', values.get('angle', 0.), ()))
        axis = number('axis', values.get('axis', (0., 0., 1.)), (3, ))
        if not axis.any():
            raise ValueError('immersed: axis is not valid')
        self.matrix = rotation(axis, self.angle)        # Its columns are the axes of the obstacle
        self.rounding = float(number('rounding', values.get('rounding', 0.), ()))
        if self.extruded:
            self.height = float(number('height', values['height'], ()))
            self.contour = Shape({key: values[key] for key in (self.kind, *(('rounding', ) if self.kind == 'polygon' and 'rounding' in values else ()))})
            self.size, self._contours = self.contour.size, {}
            limit = self.height / 2
            if self.kind != 'polygon' and self.rounding > 0:
                limit = min(limit, 1.001 / max(self.contour.local_contour(abs(self.size).max() / 100)[:, 8].max(), 1e-30))
        else:
            self.size = number(self.kind, values[self.kind], {'sphere': (), 'torus': (2, )}.get(self.kind, (3, )))
            limit = self.size.min() / 2
        if self.rounding < 0 or (self.height <= 0 if self.extruded else np.any(self.size <= 0)):
            raise ValueError(f'immersed: dimensions of a {self.kind} must be positive')
        if self.rounding > limit:
            raise ValueError(f'immersed: rounding is too large for this {self.kind}')
        if self.kind == 'torus' and self.size[1] >= self.size[0]:
            raise ValueError('immersed: the ring of a torus must be larger than its section')
        self.motion = Motion(values['motion'], file, 3) if values.get('motion') is not None else None

    @property
    def revolves(self):
        """Report whether its rotation does not change its shape."""
        if self.kind == 'sphere':
            return True
        axis = self.matrix.T @ self.motion.axis / np.linalg.norm(self.motion.axis)
        return self.kind in ('circle', 'torus') and abs(axis[2]) > 1 - 1e-9

    def pose(self, t, dt):
        """Position (x, y, z, angle of `motion`) and its first and second derivatives, for each time: array of shape (3, 4, number of times). Angles are in radians."""
        t = np.atleast_1d(t)
        values = self.motion(t, dt) if self.motion else np.zeros((3, 4, len(t)))
        values[0, :3] += self.center[:, None]
        return values

    def turned(self, angle):
        """Axes of the obstacle after a rotation of `motion`, in radians: columns of a matrix."""
        return rotation(self.motion.axis, np.degrees(angle)) @ self.matrix if self.motion and angle else self.matrix

    def at(self, position):
        """The same obstacle, fixed at another position (x, y, z, angle of `motion`)."""
        other = copy.copy(self)
        other.center, other.matrix, other.motion = np.array(position[:3]), self.turned(position[3]), None
        return other

    def __getstate__(self):
        return self.__dict__ | ({'_contours': {}} if self.extruded else {})

    def _contour(self, step):
        """2d contour of an extruded obstacle, in grid steps."""
        if step not in self._contours:
            contour = self.contour.local_contour(STEP * step)
            contour[:, [0, 1, 2, 3, 9]] /= step
            contour[:, 8] *= step
            self._contours = {step: contour}        # The last one only
        return self._contours[step]

    # Surfaces around the origin. Return the distance (< 0 inside), the normal, the curvature of the wall (tensor), and whether it is an inner corner

    def _sphere(self, p, step):
        radius, distance = self.size / step, np.linalg.norm(p, axis=1)
        normal = p / np.maximum(distance, 1e-30)[:, None]
        return distance - radius, normal, (np.eye(3) - outer(normal, normal)) / radius, None

    def _ellipsoid(self, p, step):
        axes = self.size / step
        # The closest point is axes**2 * y / (t + axes**2), where t is the root of a decreasing function
        y, least = np.maximum(abs(p), 1e-9 * axes.max()), axes.min()**2
        low, high = np.maximum((axes * y - axes**2).max(1), -least * (1 - 1e-12)), np.linalg.norm(axes * y, axis=1) - least
        for _ in range(60):
            t = (low + high) / 2
            above = ((axes * y / (t[:, None] + axes**2))**2).sum(1) > 1
            low, high = np.where(above, t, low), np.where(above, high, t)
        foot = np.where(p < 0, -1, 1) * axes**2 * y / (high[:, None] + axes**2)
        gradient = foot / axes**2
        size = np.linalg.norm(gradient, axis=1)
        normal = gradient / size[:, None]
        along = np.eye(3) - outer(normal, normal)
        sign = np.where(((p / axes)**2).sum(1) < 1, -1, 1)
        return sign * np.linalg.norm(p - foot, axis=1), normal, along @ (np.diag(1 / axes**2) @ along) / size[:, None, None], None

    def _box(self, p, step):
        r = self.rounding / step
        beyond, sign = abs(p) - (self.size / 2 / step - r), np.where(p < 0, -1., 1.)
        side, rows = beyond.argmax(1), np.arange(len(p))
        distance, normal, curvature = beyond[rows, side] - r, np.zeros(p.shape), np.zeros((len(p), 3, 3))
        normal[rows, side] = sign[rows, side]
        out = (beyond > 0).any(1)
        gap = np.maximum(beyond[out], 0)
        size = np.linalg.norm(gap, axis=1)
        distance[out], normal[out] = size - r, sign[out] * gap / size[:, None]
        if r:
            curvature[out] = (np.eye(3) * (gap > 0)[:, None, :] - outer(normal[out], normal[out])) / r
        return distance, normal, curvature, None

    def _torus(self, p, step):
        ring, r = self.size / step
        radius = np.maximum(np.hypot(p[:, 0], p[:, 1]), 1e-30)
        x, y = p[:, 0] / radius, p[:, 1] / radius
        size = np.maximum(np.hypot(radius - ring, p[:, 2]), 1e-30)
        cos, sin, zero = (radius - ring) / size, p[:, 2] / size, np.zeros(len(p))
        normal, section, around = np.stack([cos * x, cos * y, sin], 1), np.stack([-sin * x, -sin * y, cos], 1), np.stack([-y, x, zero], 1)
        return size - r, normal, outer(section, section) / r + (cos / (ring + r * cos))[:, None, None] * outer(around, around), None

    def _extruded(self, p, step):
        contour, r = self._contour(step), self.rounding / step
        d, foot, plane, bend, inner = nearest(contour, p[:, :2])
        hollow = hollows(contour)
        if len(hollow):
            inner = inner | (cKDTree(hollow).query(foot)[0] < CORNER)
        n, up = np.column_stack([plane, np.zeros(len(p))]), np.zeros(p.shape)
        up[:, 2] = np.where(p[:, 2] < 0, -1., 1.)
        a, b = d + r, abs(p[:, 2]) - self.height / 2 / step + r
        around = np.stack([-n[:, 1], n[:, 0], np.zeros(len(p))], 1)

        side = a >= b
        distance, normal = np.where(side, a, b) - r, np.where(side[:, None], n, up)
        curvature = np.where(side, bend, 0.)[:, None, None] * outer(around, around)
        edge = (a > 0) & (b > 0)
        size = np.hypot(a[edge], b[edge])
        distance[edge] = size - r
        cos, sin = (a[edge] / size)[:, None], (b[edge] / size)[:, None]
        normal[edge] = cos * n[edge] + sin * up[edge]
        if r:
            across, k = cos * up[edge] - sin * n[edge], bend[edge, None]
            k = cos * k / (1 - r * (1 - cos) * k)
            curvature[edge] = outer(across, across) / r + k[..., None] * outer(around[edge], around[edge])
        else:
            curvature[edge] = 0
        return distance, normal, curvature, inner & (side | edge)

    def _local(self, points, step):
        """Coordinates along the axes of the obstacle, in grid steps."""
        return (np.asarray(points, dtype=float).reshape(-1, 3) - self.center) @ self.matrix / step

    def wall(self, points, step):
        """Closest point of the surface for each point (x, y, z), given in meters.

        Return the distance (< 0 inside), the outward normal, the curvature of the wall (tensors), and whether it is an inner corner. Lengths are in grid steps.
        """
        # Points that are as close to two faces are given to one of them
        local = self._local(points, step) + np.array([1.1e-7, 2.3e-7, 3.7e-7])
        distance, normal, curvature, inner = getattr(self, '_extruded' if self.extruded else f'_{self.kind}')(local, step)
        return (distance, normal @ self.matrix.T, self.matrix @ curvature @ self.matrix.T, np.zeros(len(local), dtype=bool) if inner is None else inner)

    def distance(self, points, step):
        """Distance to the surface (< 0 inside), in grid steps, for an array of points (x, y, z) in meters."""
        points = np.asarray(points, dtype=float)
        flat = points.reshape(-1, 3)
        return np.concatenate([self.wall(part, step)[0] for part in np.array_split(flat, len(flat) // CHUNK + 1)]).reshape(points.shape[:-1])

    def extent(self, step):
        """Smallest and largest coordinates (x, y, z), in meters."""
        along = self.matrix             # Each line holds the components of an axis of the grid along those of the obstacle
        if self.extruded:
            points = self._contour(step)[:, :2] * step
            half = abs(along[:, 2]) * self.height / 2
            return self.center + (points @ along[:, :2].T).min(0) - half, self.center + (points @ along[:, :2].T).max(0) + half
        if self.kind == 'sphere':
            half = np.full(3, float(self.size))
        elif self.kind == 'ellipsoid':
            half = np.linalg.norm(along * self.size, axis=1)
        elif self.kind == 'box':
            half = abs(along) @ (self.size / 2 - self.rounding) + self.rounding
        else:
            half = self.size[0] * np.hypot(along[:, 0], along[:, 1]) + self.size[1]
        return self.center - half, self.center + half

    def radius(self, step):
        """Largest distance between its center and its surface, in meters."""
        if self.extruded:
            return float(np.hypot(np.hypot(*self._contour(step)[:, :2].T).max() * step, self.height / 2))
        return float(self.size.sum() if self.kind == 'torus' else np.linalg.norm(self.size) / 2 if self.kind == 'box' else self.size.max())

    def thickness(self, step):
        """Smallest thickness, and smallest distance between two faces of the surface through the fluid, in meters."""
        if self.extruded:
            thickness, hole = faces(self._contour(step))
            return min(thickness * step, self.height), hole * step
        if self.kind == 'torus':
            return 2 * self.size[1], 2 * (self.size[0] - self.size[1])
        return (2 if self.kind != 'box' else 1) * self.size.min(), np.inf

    def surface(self, spacing):
        """Points (x, y, z) of the surface in meters, about `spacing` from each other, and triangles that link them (indices of points)."""
        count = lambda length, least=2: int(np.clip(np.ceil(length / spacing), least, 200))
        patches = []

        def patch(u, v, position):
            """Surface described by two parameters."""
            u, v = [w.ravel() for w in np.meshgrid(u, v, indexing='ij')]
            patches.append((np.stack(np.broadcast_arrays(*position(u, v)), 1), None))

        def triangles(nu, nv):
            i = (np.arange(nu - 1)[:, None] * nv + np.arange(nv - 1)).ravel()
            return np.concatenate([np.stack([i, i + 1, i + nv], 1), np.stack([i + 1, i + nv + 1, i + nv], 1)])

        if self.kind in ('sphere', 'ellipsoid', 'torus'):
            if self.kind == 'torus':
                ring, r = self.size
                nu, nv = count(2 * np.pi * (ring + r), 24) + 1, count(2 * np.pi * r, 16) + 1
                patch(np.linspace(0, 2 * np.pi, nu), np.linspace(0, 2 * np.pi, nv), lambda u, v: ((ring + r * np.cos(v)) * np.cos(u), (ring + r * np.cos(v)) * np.sin(u), r * np.sin(v)))
            else:
                a, b, c = np.broadcast_to(self.size, 3)
                nu, nv = count(2 * np.pi * max(a, b), 24) + 1, count(np.pi * max(a, b, c), 12) + 1
                patch(np.linspace(0, 2 * np.pi, nu), np.linspace(0, np.pi, nv), lambda u, v: (a * np.cos(u) * np.sin(v), b * np.sin(u) * np.sin(v), c * np.cos(v)))
            patches[-1] = patches[-1][0], triangles(nu, nv)
        elif self.kind == 'box':
            for axis in range(3):
                i, j = [k for k in range(3) if k != axis]
                nu, nv = count(self.size[i], 8) + 1, count(self.size[j], 8) + 1
                for sign in (-1, 1):
                    def position(u, v):
                        out = [None] * 3
                        out[axis], out[i], out[j] = sign * self.size[axis] / 2, u, v
                        return out
                    patch(np.linspace(-.5, .5, nu) * self.size[i], np.linspace(-.5, .5, nv) * self.size[j], position)
                    patches[-1] = patches[-1][0], triangles(nu, nv)
        else:
            line = self.contour.local_contour(max(spacing, self.contour.local_contour(spacing)[:, 9].sum() / 400))[:, :2]
            closed, nv = np.vstack([line, line[:1]]), count(self.height, 4) + 1
            z = np.linspace(-.5, .5, nv) * self.height
            patches.append((np.column_stack([np.repeat(closed, nv, axis=0), np.tile(z, len(closed))]), triangles(len(closed), nv)))
            low, high = line.min(0), line.max(0)
            contour = self.contour.local_contour(max(high - low) / 400)
            grid = np.stack(np.meshgrid(*[np.linspace(a, b, count(b - a, 8) + 1) for a, b in zip(low, high)], indexing='ij'), -1).reshape(-1, 2)
            plane = np.vstack([line, grid[nearest(contour, grid)[0] < -0.3 * max(high - low) / 100]])
            cells = Delaunay(plane).simplices
            cells = cells[nearest(contour, plane[cells].mean(1))[0] < 0]
            for sign in (-1, 1):
                patches.append((np.column_stack([plane, np.full(len(plane), sign * self.height / 2)]), cells))

        points, links, first = [], [], 0
        for values, cells in patches:
            points.append(values)
            links.append(cells + first)
            first += len(values)
        points = np.concatenate(points)
        if self.rounding:
            points = points @ self.matrix.T + self.center
            distance, normal, *_ = self.wall(points, spacing)
            return points - spacing * distance[:, None] * normal, np.concatenate(links)
        return points @ self.matrix.T + self.center, np.concatenate(links)


class SolidPlacement(Placement):
    """Positions of the immersed obstacles in 3d, and what is wrong with them. See :py:class:`nsfds3.solver.immersed.Placement`."""

    SIDES = (('left', 'right'), ('front', 'back'), ('bottom', 'top'))

    def __init__(self, cfg, msh):
        self.shapes, self.step, self.problems, self.viscous = cfg.geo.immersed.shapes, min(msh.steps), [], cfg.sol.vsc
        self.c0 = cfg.tp._c0 if cfg.tp.norm else cfg.tp.c0
        if max(msh.steps) - self.step > 1e-6 * self.step:
            self.times, self.turns = np.zeros(1), [False] * len(self.shapes)
            self._add('steps', 'steps must be the same along x, y and z')
            return
        self._sample(np.arange(cfg.sol.nt + 1) * cfg.seconds, cfg.seconds)
        self.surfaces = [shape.surface(2 * self.step)[0] for shape in self.shapes]
        self._surfaces = [(surface - shape.center) @ shape.matrix for surface, shape in zip(self.surfaces, self.shapes)]
        for n, shape in enumerate(self.shapes):
            self._check_shape(n, shape)
            self._check_sides(n, shape, msh, cfg.geo.bc)
            self._check_boxes(n, shape, msh)
            for other in range(n):
                self._check_pair(other, n)

    def _sample(self, t, dt):
        """Positions to check. Here, `points` holds the smallest and the largest coordinates."""
        self.radii = [shape.radius(self.step) for shape in self.shapes]
        paths, distance = [shape.pose(t, dt) for shape in self.shapes], np.zeros(len(t))
        self.speeds = [(np.linalg.norm(path[1, :3], axis=0) + radius * abs(path[1, 3])).max() for path, radius in zip(paths, self.radii)]
        for path, radius in zip(paths, self.radii):
            distance = np.maximum(distance, np.append(0, np.cumsum(np.linalg.norm(np.diff(path[0, :3]), axis=0) + radius * abs(np.diff(path[0, 3])))))
        chosen = self._chosen(distance)
        self.times, self.turns = t[chosen], [np.ptp(path[0, 3]) > 1e-9 and not shape.revolves for shape, path in zip(self.shapes, paths)]
        self.paths, self.points = [path[0][:, chosen] for path in paths], []
        for shape, path in zip(self.shapes, self.paths):
            # Without rotation, the first position is only translated
            if np.ptp(path[3]) > 1e-9:
                self.points.append(np.array([shape.at(position).extent(self.step) for position in path.T]))
            else:
                self.points.append(np.stack(shape.extent(self.step)) + (path[:3] - shape.center[:, None]).T[:, None])

    def _surface(self, n, k):
        """Points of the surface of an obstacle at the k-th position."""
        position = self.paths[n][:, k]
        return self._surfaces[n] @ self.shapes[n].turned(position[3]).T + position[:3]

    def _check_shape(self, n, shape):
        self._check_speed(n)
        needed = EDGES * self.step
        if (shape.extruded or shape.kind == 'box') and shape.rounding < needed * (1 - 1e-9) and (self.turns[n] or np.ptp(self.paths[n][:3], axis=1).max() > 1e-9):
            self._add('corners', f'{self._name(n)} moves, and its edges are too sharp: `rounding` must be at least {needed:.3g} m ({EDGES} grid steps)', n, needed=needed)
        self._check_faces(n, *shape.thickness(self.step))

    def _check_boxes(self, n, shape, msh):
        margin = self._margin(n) * self.step
        for m, obstacle in enumerate(msh.obstacles, 1):
            low, high = np.array([(axis[a], axis[b]) for axis, (a, b) in zip((msh.x, msh.y, msh.z), obstacle.cn)]).T
            apart = np.linalg.norm(np.maximum(np.maximum(low - self.points[n][:, 1], self.points[n][:, 0] - high), 0), axis=1)
            for k in np.flatnonzero(apart < margin):
                surface = self._surface(n, k)
                gap = np.linalg.norm(np.maximum(np.maximum(low - surface, surface - high), 0), axis=1).min()
                if gap < margin or shape.at(self.paths[n][:, k]).distance((low + high) / 2, self.step) < 0:
                    self._add('grid', f'{self._name(n)} is too close to the obstacle {m} of the grid{self._when(k)}: {margin:.3g} m are needed ({self._margin(n)} grid steps)', n,
                              time=self.times[k], obstacle=m, needed=margin)
                    break

    def _check_pair(self, a, b):
        needed = (MARGIN + bool(self.shapes[a].motion or self.shapes[b].motion)) * self.step
        gaps = np.linalg.norm(self.paths[a][:3] - self.paths[b][:3], axis=0) - self.radii[a] - self.radii[b]
        close = np.flatnonzero(gaps < needed)
        if not (self.shapes[a].motion or self.shapes[b].motion):
            close = close[:1]
        for k in close:
            gaps[k] = min(self.shapes[i].at(self.paths[i][:, k]).distance(self._surface(j, k), self.step).min() for i, j in ((a, b), (b, a))) * self.step
        close = close[gaps[close] < needed]
        if len(close):
            closest = close[gaps[close].argmin()]
            overlap = gaps[close] <= 0
            distance = f'overlap{self._when(close[overlap.argmax()])}' if overlap.any() else f'are only {gaps[closest]:.2g} m from each other{self._when(closest)}'
            self._add('obstacles', f'obstacles {a + 1} and {b + 1} {distance}: at least {round(needed / self.step)} grid steps are needed between two obstacles, {needed:.3g} m', a, b,
                      time=self.times[close[0]], found=max(gaps[closest], 0), needed=needed)


def extrapolation(points, normal, position, inner):
    """Weights of the points of the fluid that give the values at the ghosts, as :py:func:`nsfds3.solver.immersed.extrapolation` in 2d.

    Parameters
    ----------
    points: array of shape (ghosts, support, 3)
        Position of the points of the fluid, from the foot of each ghost
    normal, position, inner: array
        Normal of the wall, position of the ghost along it, and inner corners, where there is no velocity at all
    """
    across = np.cross(normal, np.eye(3)[abs(normal).argmin(1)])
    across /= np.linalg.norm(across, axis=1)[:, None]
    scale = np.linalg.norm(points, axis=2).max(1)
    x, y, z = [np.einsum('ijk,ik->ij', points, e) / scale[:, None] for e in (normal, across, np.cross(normal, across))]
    s = (position / scale)[:, None]
    ones, squares = np.ones_like(x), (x**2, x * y, x * z, y**2, y * z, z**2)

    def fit(*columns):
        return np.linalg.pinv(np.stack(columns, -1))
    odd = fit(x, y, z, *squares)                # Null at the foot
    even = fit(ones, y, z, *squares)            # No slope along the normal
    free = fit(ones, y, z, *squares, x)
    pressure = even[:, 0] + s**2 * even[:, 3]
    moving = ~np.asarray(inner)[:, None]
    return (moving * (s * odd[:, 0] + s**2 * odd[:, 3]), moving * (free[:, 0] + s**2 * free[:, 3] + s * free[:, 9]), moving * free[:, 0],
            pressure, scale * (s[:, 0] - (pressure * x).sum(1)))


class SolidWalls(ImmersedWalls):
    """Points of the grid that describe the immersed walls in 3d, and their coefficients. See :py:class:`nsfds3.solver.immersed.ImmersedWalls`.

    Attributes
    ----------
    fluid: array of bool
        Points of the fluid
    arrays: dict
        Arguments of the solver. See `libfds.cfdtd.cFdtd3d.set_immersed`
    """

    def __init__(self, cfg, msh):
        self.shape, self.step = msh.shape, min(msh.steps)
        SolidPlacement(cfg, msh).check()
        shapes, axes = cfg.geo.immersed.shapes, [np.asarray(axis) for axis in (msh.x, msh.y, msh.z)]

        # Only the part of the grid that is close to the obstacles is needed
        blocks = [[(max(np.searchsorted(axis, low) - MARGIN, 0), min(np.searchsorted(axis, high) + MARGIN, len(axis))) for axis, low, high in zip(axes, *shape.extent(self.step))]
                  for shape in shapes]
        first = np.array([[a for a, _ in block] for block in blocks]).min(0)
        last = np.array([[b for _, b in block] for block in blocks]).max(0)
        size, axes = tuple(last - first), [axis[a:b] for axis, a, b in zip(axes, first, last)]
        distance, owner = np.full(size, np.inf), np.zeros(size, dtype=int)
        for n, (shape, block) in enumerate(zip(shapes, blocks)):
            block = tuple(slice(a - f, b - f) for (a, b), f in zip(block, first))
            new = shape.distance(np.stack(np.meshgrid(*[axis[part] for axis, part in zip(axes, block)], indexing='ij'), -1), self.step)
            closer = new < distance[block]
            distance[block][closer], owner[block][closer] = new[closer], n

        fluid = distance >= CLOSE
        widths = [self._widths(fluid, axis) for axis in range(3)]
        near = fluid & (np.minimum.reduce(widths) < 5)
        used = np.zeros(size, dtype=bool)
        for axis, width in enumerate(widths):
            for step in range(1, 6):
                for sign in (-1, 1):
                    used |= np.roll(near & (width >= step), sign * step, axis=axis)
        if cfg.sol.vsc:                     # Cross derivatives
            used |= binary_dilation(fluid, np.ones((3, 3, 3)))
        ghosts, solid = np.flatnonzero(used & ~fluid), np.flatnonzero(~used & ~fluid)

        # Closest points of the walls, in grid steps
        points = np.stack(np.unravel_index(ghosts, size), 1)
        meters = np.stack([axis[i] for axis, i in zip(axes, points.T)], 1)
        normal, curvature, inner = np.zeros((len(ghosts), 3)), np.zeros((len(ghosts), 3, 3)), np.zeros(len(ghosts), dtype=bool)
        for n, shape in enumerate(shapes):
            mine = np.flatnonzero(owner.ravel()[ghosts] == n)
            for part in np.array_split(mine, len(mine) // CHUNK + 1):
                _, normal[part], curvature[part], inner[part] = shape.wall(meters[part], self.step)
        position = distance.ravel()[ghosts]
        foot = points - position[:, None] * normal

        around = np.flatnonzero(fluid.ravel() & (distance.ravel() < 10))
        candidates = np.stack(np.unravel_index(around, size), 1)
        gap, support = cKDTree(candidates).query(foot, k=SUPPORT)
        if gap.max(initial=0) > 8:
            raise ValueError('immersed: not enough points of the fluid close to a wall')
        weights, geometry, entropy = np.zeros((4, len(ghosts), SUPPORT)), np.zeros((len(ghosts), 10)), np.zeros((len(ghosts), SUPPORT))
        geometry[:, :3] = normal
        geometry[:, 4:] = curvature[:, [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
        for part in np.array_split(np.arange(len(ghosts)), len(ghosts) // 5000 + 1):
            fluids = candidates[support[part]]
            *weights[:, part], geometry[part, 3] = extrapolation(fluids - foot[part][:, None], normal[part], position[part], inner[part])
            # Entropy: positive weights, that can not amplify anything
            entropy[part] = 1 / np.maximum(((fluids - points[part][:, None])**2).sum(-1), 1.)
        entropy /= entropy.sum(1)[:, None]

        def index(flat):
            """Position in the whole grid of points of this part."""
            return np.ravel_multi_index([i + f for i, f in zip(np.unravel_index(flat, size), first)], self.shape)

        self.fluid = np.ones(self.shape, dtype=bool)
        self.fluid[tuple(slice(a, b) for a, b in zip(first, last))] = fluid
        self.arrays = {'near': index(np.flatnonzero(near)), 'ghosts': index(ghosts), 'support': index(around[support]), 'solid': index(solid),
                       **{f'h{name}': width[near] for name, width in zip('xyz', widths)},
                       'wn': weights[0], 'wt': weights[1], 'wb': weights[2], 'wp': weights[3], 'ws': entropy, 'geometry': geometry}
        if cfg.sol.vsc:
            gap = distance_transform_cdt(fluid, 'chessboard')
            close = fluid & (gap <= VISCOUS)
            # No slip: the tangential velocity is zero at the wall too
            self.arrays |= {'wt': weights[0].copy(), 'wb': np.zeros_like(entropy), 'viscous': index(np.flatnonzero(close)), 'vc': np.minimum(gap, 4)[close],
                            **{f'v{name}': width[close] for name, width in zip('xyz', widths)}}


class MovingSolidWalls(MovingWalls):
    """Immersed walls in 3d, some of which move. See :py:class:`nsfds3.solver.immersed.MovingWalls`."""

    PLACEMENT = SolidPlacement
    KINDS = {'sphere': 0, 'ellipsoid': 0, 'box': 1, 'torus': 2}

    def _origins(self, placement, msh):
        axes = [np.asarray(axis) for axis in (msh.x, msh.y, msh.z)]
        return [self._origin(points[0].mean(0), axes) for points in placement.points]

    def _body(self, shape):
        size = np.zeros(3)
        size[:] = (shape.height, 0, 0) if shape.extruded else (*shape.size, 0) if shape.kind == 'torus' else shape.size
        body = {'kind': self.KINDS.get(shape.kind, 3), 'size': size / self.step, 'rounding': 0 if shape.kind in ('sphere', 'ellipsoid', 'torus') else shape.rounding / self.step,
                'radius': shape.radius(self.step) / self.step, 'moving': bool(shape.motion)}
        return body | ({'section': self._section(shape._contour(self.step), TABLE + 2)} if shape.extruded else {})

    def poses(self, it):
        """Positions of the obstacles at the beginning and at the end of the iteration that follows `it`, for the solver."""
        t, out = (it + np.arange(2)) * self.seconds, np.zeros((2, len(self.shapes), 24))
        for i, shape in enumerate(self.shapes):
            position, velocity, acceleration = shape.pose(t, self.seconds)
            axis = shape.motion.axis / np.linalg.norm(shape.motion.axis) if shape.motion else np.zeros(3)
            out[:, i, :3] = (position[:3] / self.step + np.array(self.origins[i])[:, None]).T
            out[:, i, 3:12] = [shape.turned(angle).ravel() for angle in position[3]]
            out[:, i, 12:15] = velocity[:3].T * self.scale
            out[:, i, 15:18] = acceleration[:3].T * self.scale**2 * self.step
            out[:, i, 18:21] = velocity[3][:, None] * self.scale * self.step * axis
            out[:, i, 21:] = acceleration[3][:, None] * (self.scale * self.step)**2 * axis
        return out


def flow_around(cfg, msh, velocity):
    """Uniform flow that goes around the immersed obstacles, and is at rest on their walls: see :py:func:`nsfds3.solver.immersed.flow_around`.

    Here, the velocity is the curl of a vector potential, that is constant on each wall.
    """
    axes, step, velocity = [np.asarray(axis) for axis in (msh.x, msh.y, msh.z)], min(msh.steps), np.asarray(velocity, dtype=float)
    points = np.stack(np.meshgrid(*axes, indexing='ij'), -1)
    uniform = np.cross(velocity, points) / 2
    potential, inside = uniform.copy(), np.zeros(msh.shape, dtype=bool)
    for shape in cfg.geo.immersed.shapes:
        low, high = shape.extent(step)
        center, size = (low + high) / 2, np.linalg.norm(high - low) / 2
        around = np.linalg.norm(points - center, axis=-1) < 5 * size
        distance = shape.distance(points[around], step) * step
        weight = np.exp(-(np.maximum(distance, 0) / size)**2)
        potential[around] -= weight[:, None] * (uniform[around] - np.cross(velocity, center) / 2)
        inside[around] |= distance <= 0
    slope = lambda component, axis: np.gradient(potential[..., component], axes[axis], axis=axis)
    return [np.where(inside, 0., slope((i + 2) % 3, (i + 1) % 3) - slope((i + 1) % 3, (i + 2) % 3)) for i in range(3)]
