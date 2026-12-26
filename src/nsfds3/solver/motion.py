"""Imposed motion of the immersed obstacles (option `motion` of a shape). See the page `immersed_walls` of the documentation."""

import numpy as np

from nsfds3.cpgrid import utils as cputils


class Motion:
    """Displacement and rotation of an obstacle, relative to its initial position.

    Parameters
    ----------
    values: dict, or str
        - `velocity`: velocity (u, v), or (u, v, w) in 3d, in m/s
        - `rotation`: angular velocity, in degrees/s
        - `amplitude`: amplitude (x, y), or (x, y, z) in 3d, of a harmonic displacement, in m
        - `swing`: amplitude of a harmonic rotation, in degrees
        - `frequency`: frequency of `amplitude` and `swing`, in Hz
        - `axis`: axis of `rotation` and `swing`, in 3d only. It goes through the center of the obstacle. z by default
        - `start`: duration of the start, in s. The motion is smoothly established. One period of `frequency` by default

        Or name of a function of the file given by the option `file`, which returns the displacement (x, y) in m, or (x, y, angle) with an angle in
        degrees, for an array of times in s. In 3d: (x, y, z), or (x, y, z, angle), whose axis is z.
    file: pathlib.Path, optional
        Python file
    ndim: int
        Number of dimensions
    """

    NAMES = {'velocity': (2, ), 'rotation': (), 'amplitude': (2, ), 'swing': (), 'frequency': (), 'start': ()}
    ndim = 2            # Results of the previous versions do not have it

    def __init__(self, values, file=None, ndim=2):
        self.values, self.file, self.ndim = values, file, ndim
        self._function = None
        names = {name: (ndim, ) if shape else () for name, shape in self.NAMES.items()} | ({'axis': (3, )} if ndim == 3 else {})
        for name, shape in names.items():
            setattr(self, name, np.zeros(shape))
        if ndim == 3:
            self.axis = np.array([0., 0., 1.])
        if isinstance(values, str):
            if self.function is None:
                raise ValueError(f'immersed: function {values} (motion) not found in the file given by `file`')
            return
        if not isinstance(values, dict) or not values or set(values) - set(names):
            raise ValueError('immersed: motion must be the name of a function, or a dictionary with some of: ' + ', '.join(names))
        for name, value in values.items():
            try:
                value = np.array(value, dtype=float)
            except (TypeError, ValueError):
                value = None
            if value is None or value.shape != names[name] or not np.isfinite(value).all():
                raise ValueError(f'immersed: {name} (motion) is not valid')
            setattr(self, name, value)
        if ndim == 3 and not self.axis.any():
            raise ValueError('immersed: axis (motion) is not valid')
        steady, harmonic = np.any(self.velocity) or self.rotation, np.any(self.amplitude) or self.swing
        if not steady and not harmonic:
            raise ValueError('immersed: motion needs `velocity`, `rotation`, `amplitude`, or `swing`')
        if self.frequency < 0 or self.start < 0 or bool(harmonic) != bool(self.frequency):
            raise ValueError('immersed: `amplitude` and `swing` (motion) need a positive `frequency`')
        if not self.start:
            if steady:
                raise ValueError('immersed: `velocity` and `rotation` (motion) need the duration `start` of a smooth start')
            self.start = 1 / self.frequency

    def __getstate__(self):
        # The file of the function can not always be imported when results are loaded
        return self.__dict__ | {'_function': None}

    @property
    def function(self):
        """Function of the python file, if any."""
        if self._function is None and isinstance(self.values, str) and self.file:
            self._function = cputils.get_func(self.file, self.values)
        return self._function

    def _call(self, t):
        """Values of the python function: x, y[, z] in m, and angle in radians."""
        out = np.zeros((self.ndim + 1, len(t)))
        values = self.function(np.maximum(t, 0))
        if not isinstance(values, (tuple, list, np.ndarray)) or len(values) not in (self.ndim, self.ndim + 1):
            names = 'xyz'[:self.ndim]
            raise ValueError(f'immersed: {self.values}(t) must return ({", ".join(names)}) or ({", ".join(names)}, angle)')
        for i, value in enumerate(values):
            out[i] = value
        if not np.isfinite(out).all():
            raise ValueError(f'immersed: {self.values}(t) must return finite values')
        out[-1] = np.radians(out[-1])
        return out

    def __call__(self, t, step=None):
        """Displacement (x, y[, z], angle), and its first and second derivatives: array of shape (3, ndim + 1, number of times). Angles are in radians.

        Parameters
        ----------
        t: array
            Times, in s
        step: float
            Step of the finite differences used to derivate a python function
        """
        t = np.atleast_1d(np.asarray(t, dtype=float))
        if self.function:
            values = [self._call(t + i * step) for i in (-2, -1, 0, 1, 2)]
            first = (8 * (values[3] - values[1]) - (values[4] - values[0])) / (12 * step)
            second = (16 * (values[3] + values[1]) - (values[4] + values[0]) - 30 * values[2]) / (12 * step**2)
            return np.array([values[2], first, second])

        x, duration = np.clip(t / self.start, 0, 1), self.start
        s0, s1, s2 = x**3 * (10 - 15 * x + 6 * x**2), 30 * (x * (1 - x))**2 / duration, 60 * x * (1 - 3 * x + 2 * x**2) / duration**2
        total = duration * x**4 * (2.5 - 3 * x + x**2) + np.maximum(t - duration, 0)
        w = 2 * np.pi * self.frequency
        c, s = np.cos(w * t), np.sin(w * t)
        steady = np.append(self.velocity, np.radians(self.rotation))[:, None]
        harmonic = np.append(self.amplitude, np.radians(self.swing))[:, None]
        return np.array([steady * total + harmonic * s0 * s,
                         steady * s0 + harmonic * (s1 * s + s0 * w * c),
                         steady * s1 + harmonic * (s2 * s + 2 * s1 * w * c - s0 * w**2 * s)])
