"""Obstacles with oscillating faces, for the option `name` of the configuration files of nsfds3.

Each function returns the obstacles of a grid. A face whose boundary condition is V imposes an acoustic pressure [Pa],
and the velocity of a wave that leaves the face. It can be modified, or copied to describe other obstacles.
This file must stay in the directory of the .conf files that use it.
"""

import numpy as np
from nsfds3.cpgrid import Obstacle

C0 = 343.2      # Celerity of sound [m/s] in air at 20 degrees


class Sine:
    """Sine that starts smoothly, after a delay [s]."""

    def __init__(self, amplitude, frequency, delay=0.):
        self.amplitude, self.frequency, self.delay = amplitude, frequency, delay
        self.__name__ = 'sine'      # Needed by nsfds3

    def __call__(self, t):
        periods = self.frequency * (t - self.delay)
        start = np.where(periods < 0, 0, np.where(periods < 2, np.sin(np.pi * periods / 4)**2, 1))
        return self.amplitude * start * np.sin(2 * np.pi * periods)


def piston(shape):
    """Box whose right face oscillates. The face is 3 wavelengths wide: sound goes straight ahead."""
    box = Obstacle((40, 90), (30, 61), env=shape, bc='WVWW')
    box.face_right.set_source(Sine(100., 3432.), profile='tukey')
    return [box]


def phased_array(shape):
    """10 small sources in a row, 0.55 wavelength apart. Their delays steer the beam 30 degrees upwards."""
    step, angle, boxes = 0.005, np.radians(30), []
    for n in range(10):
        box = Obstacle((40, 50 + 22 * n), (11, 11), env=shape, bc='WVWW')
        box.face_right.set_source(Sine(100., 1716., delay=22 * n * step * np.sin(angle) / C0), profile='tukey')
        boxes.append(box)
    return boxes


def standing_wave(shape):
    """2 faces that oscillate in front of each other, at a distance of 4 wavelengths: the pressure nodes don't move."""
    left = Obstacle((30, 50), (20, 101), env=shape, bc='WVWW')
    right = Obstacle((209, 50), (20, 101), env=shape, bc='VWWW')
    left.face_right.set_source(Sine(100., 1716.), profile='tukey')
    right.face_left.set_source(Sine(100., 1716.), profile='tukey')
    return [left, right]


def loudspeaker(shape):
    """Loudspeaker on the floor of a room: its right face oscillates."""
    box = Obstacle((14, 36, 0), (16, 24, 30), env=shape, bc='WVWWWW')
    box.face_right.set_source(Sine(20., 600.), profile='sine')
    return [box]
