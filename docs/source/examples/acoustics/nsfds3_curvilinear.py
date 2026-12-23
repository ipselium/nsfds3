"""Curvilinear grids, for the options `curvname` and `name` of the configuration files of nsfds3.

A transformation takes the coordinates of a regular grid [m], and returns those of the points of the real grid. It must be
smooth, and must not fold the grid. It can be modified, or copied to describe another shape.
This file must stay in the directory of the .conf files that use it.
"""

import numpy as np
from nsfds3.cpgrid import Obstacle


def hills(x, y):
    """Ground with 2 hills. The grid is gradually flat again above them."""
    ground = 0.8 * np.exp(-((x - 3.8) / 0.9)**2) + 0.5 * np.exp(-((x - 6.2) / 0.7)**2)
    return x.copy(), y + ground * np.exp(-(y / 2.5)**2)


def horn(x, y):
    """Lines that follow a horn: they are close together in the throat, and move apart up to the mouth."""
    axis = (y.min() + y.max()) / 2
    r = y - axis

    def smooth(start, end):
        v = np.clip((x - start) / (end - start), 0, 1)
        return v**3 * (10 - 15 * v + 6 * v**2)

    # Real height of the horn / its height on the regular grid: 0.7 in the throat, 1.9 at the mouth, then slowly 1
    scale = 0.7 + 1.2 * smooth(0.1, 1.) - 0.9 * smooth(1., 2.05)
    # Far from the axis, the grid is regular
    return x.copy(), axis + r * (1 + (scale - 1) * np.exp(-(r / 0.55)**2))


def horn_walls(shape):
    """Both walls of the horn, straight on the regular grid. The mouth is at x = 1 m."""
    # Without bc, nothing is imposed on the faces and the simulation diverges
    return [Obstacle((30, j), (190, 7), env=shape, bc='WWWW') for j in (174, 220)]


def spiral(x, y):
    """Duct rolled up like a snail, from the inside to the outside. x: distance along the duct, y: distance across it."""
    # Archimedean spiral: radius = inner + b * angle. Its turns are 1.3 widths apart
    width = y.max() - y.min()
    b, inner = 1.3 * width / (2 * np.pi), 1.2 * width
    angle = np.linspace(0, 40, 40001)
    r = inner + b * angle
    length = np.concatenate([[0], np.cumsum(np.hypot(b, (r[1:] + r[:-1]) / 2) * np.diff(angle))])
    t = np.interp(x, length, angle)
    r = inner + b * t
    # Normal to the spiral, towards the inside
    dx, dy = b * np.cos(t) - r * np.sin(t), b * np.sin(t) + r * np.cos(t)
    norm, n = np.hypot(dx, dy), y - y.mean()
    return r * np.cos(t) - n * dy / norm, r * np.sin(t) + n * dx / norm


def around_cylinder(x, y):
    """Grid closed around a cylinder. x: angle, y: distance to the cylinder."""
    radius = (x[-1, 0] - x[0, 0] + x[1, 0] - x[0, 0]) / (2 * np.pi)
    r = radius + y
    return r * np.sin(x / radius), r * np.cos(x / radius)
