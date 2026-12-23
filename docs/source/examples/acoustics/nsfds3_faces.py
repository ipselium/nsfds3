"""Obstacles with oscillating faces, for the option `name` of the configuration files of nsfds3.

Each function returns the obstacles of a grid. A face whose boundary condition is V imposes an acoustic pressure [Pa],
and the velocity of a wave that leaves the face. Their arguments, except the first one, are given by the option `kwargs`.
They can be modified, or copied to describe other obstacles.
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


def piston(shape, amplitude=100., frequency=3432.):
    """Box whose right face oscillates. At 3432 Hz, the face is 3 wavelengths wide: sound goes straight ahead."""
    box = Obstacle((40, 90), (30, 61), env=shape, bc='WVWW')
    box.face_right.set_source(Sine(amplitude, frequency), profile='tukey')
    return [box]


def phased_array(shape, amplitude=100., frequency=1716., angle=30., step=0.005):
    """10 small sources in a row, 0.55 wavelength apart at 1716 Hz. Their delays steer the beam upwards.

    angle: direction of the beam [degrees]. step: spatial step [m], that of the configuration."""
    boxes = []
    for n in range(10):
        box = Obstacle((40, 50 + 22 * n), (11, 11), env=shape, bc='WVWW')
        # The first sources are the last ones to start if the beam goes downwards
        rank = n if angle >= 0 else n - 9
        delay = 22 * rank * step * np.sin(np.radians(angle)) / C0
        box.face_right.set_source(Sine(amplitude, frequency, delay), profile='tukey')
        boxes.append(box)
    return boxes


def standing_wave(shape, amplitude=100., frequency=1716., phase=0.):
    """2 faces that oscillate in front of each other, at a distance of 4 wavelengths at 1716 Hz: the pressure nodes don't move.

    phase: phase lag of the right face [degrees]."""
    left = Obstacle((30, 50), (20, 101), env=shape, bc='WVWW')
    right = Obstacle((209, 50), (20, 101), env=shape, bc='VWWW')
    left.face_right.set_source(Sine(amplitude, frequency), profile='tukey')
    right.face_left.set_source(Sine(amplitude, frequency, phase % 360 / 360 / frequency), profile='tukey')
    return [left, right]


def loudspeaker(shape, amplitude=20., frequency=600.):
    """Loudspeaker on the floor of a room: its right face oscillates."""
    box = Obstacle((14, 36, 0), (16, 24, 30), env=shape, bc='WVWWWW')
    box.face_right.set_source(Sine(amplitude, frequency), profile='sine')
    return [box]
