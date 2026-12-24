"""Time averages computed during the simulation, over a whole number of acoustic periods: acoustic streaming, mean flows, levels...

The fields do not have to be saved to get them.
"""

import numpy as np


class Averages:
    """Section `[averages]` of the configuration.

    Parameters
    ----------
    frequency: float, optional
        Frequency of the waves [Hz]. No average if 0.
    periods: int, optional
        Number of periods of each average. Averages follow one another until the end of the simulation.
    start: int, optional
        Iteration from which averages are computed
    """

    def __init__(self, frequency=0., periods=1, start=0):
        if not 0 <= frequency < np.inf:
            raise ValueError('averages: frequency must be positive')
        if periods < 1:
            raise ValueError('averages: at least one period is needed')
        if start < 0:
            raise ValueError('averages: start must be a positive iteration')
        self.frequency, self.periods, self.start = frequency, periods, start

    def __bool__(self):
        return self.frequency > 0

    def __str__(self):
        return (f'\n[Averages]\n\t- Frequency        : {self.frequency} Hz\n\t- Periods          : {self.periods}'
                f'\n\t- From iteration   : {self.start}')

    def check(self, dt, nt):
        """Check that there are enough iterations. Frequency is given in Hz, and dt in s."""
        period = 1 / (self.frequency * dt)
        if period < 12:
            raise ValueError('averages: frequency is too high for this time step (at least 12 iterations per period are needed)')
        step, values = weights(period, self.periods)    # The last value can be a few iterations after the last period
        if self.start + step * len(values) > nt:
            raise ValueError(f'averages: {self.start + step * len(values)} iterations are needed '
                             f'to get the first average, and there are only {nt} of them')


def weights(period, periods, samples=40, harmonics=4):
    """Weights of an average that removes a signal and its harmonics, even if a period is not a whole number of iterations.

    Parameters
    ----------
    period: float
        Number of iterations of a period
    periods: int
        Number of periods of the average
    samples: int
        Number of values used in each period, if there are enough iterations
    harmonics: int
        Number of frequencies that are exactly removed, the fundamental one included

    Returns
    -------
    step, weights
        Number of iterations between the values, and weights of these values
    """
    step = max(1, int(period / samples))
    number = int(round(periods * period / step))
    harmonics = min(harmonics, int(period / step / 3))
    phases = 2 * np.pi * step / period * np.outer(np.arange(1, harmonics + 1), np.arange(number) - (number - 1) / 2)
    conditions = np.vstack([np.ones(number), np.cos(phases), np.sin(phases)])
    target = np.eye(len(conditions))[0]
    # Smallest change of uniform weights that satisfies these conditions
    uniform = np.full(number, 1 / number)
    return step, uniform + np.linalg.lstsq(conditions, target - conditions @ uniform, rcond=None)[0]


class Recorder:
    """Compute the averages.

    The mean velocity is that of Euler: the velocity of the mass transport is ru / r, with the averages of ru and r.

    Parameters
    ----------
    averages: Averages
        Configuration
    csolver: cFdtd
        Solver
    ndim: int
        Dimension of the grid
    period: float
        Number of iterations of a period
    """

    def __init__(self, averages, csolver, ndim, period):
        self.start = averages.start
        self.step, self.weights = weights(period, averages.periods)
        self.p0 = csolver.p0
        self.p, self.r = np.asarray(csolver.p), np.asarray(csolver.r)
        self.momentum = [np.asarray(getattr(csolver, name)) for name in ('ru', 'rv', 'rw')[:ndim]]
        self.names = ['p', 'p2', 'r', *('ru', 'rv', 'rw')[:ndim], *('vx', 'vy', 'vz')[:ndim]]
        self.sums = np.zeros((len(self.names), *self.p.shape))
        self.count = 0

    def update(self, it):
        """Add the current fields. Return True if an average is complete: it must be read before the next update."""
        if it <= self.start or (it - self.start) % self.step:
            return False
        if self.count == len(self.weights):
            self.sums[...], self.count = 0, 0
        weight = self.weights[self.count]
        # Slices along the first axis: they remain in the cache of the processor
        for i, (p, r) in enumerate(zip(self.p, self.r)):
            momentum = [m[i] for m in self.momentum]
            p, inverse = p - self.p0, 1 / r
            for total, value in zip(self.sums, [p, p**2, r, *momentum, *[m * inverse for m in momentum]]):
                total[i] += weight * value
        self.count += 1
        return self.count == len(self.weights)

    def results(self):
        """Averages: acoustic pressure, its effective value, density, momentum, and velocity."""
        out = dict(zip(self.names, self.sums))
        out['prms'] = np.sqrt(np.maximum(out.pop('p2'), 0))
        return out

    @property
    def state(self):
        """What is needed to resume a simulation during an average."""
        return np.append(self.sums.ravel(), self.count)

    @state.setter
    def state(self, value):
        if value.size == self.sums.size + 1:
            self.sums[...], self.count = value[:-1].reshape(self.sums.shape), int(value[-1])
