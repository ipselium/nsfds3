"""Molecular relaxation of oxygen and nitrogen, the main cause of the attenuation of sound in air over long distances.

A part of the heat goes to the vibration of the molecules, with a delay. For each gas, the energy of vibration e of a unit of mass follows::

    de/dt = (c (T - T0) - e) / tau

where c is the heat capacity of the vibration, and tau = 1 / (2 pi f) the relaxation time. This energy is taken from the
fluid. Relaxation frequencies f depend on humidity, and are those of the standard ISO 9613-1 [1]_.

References
----------
.. [1] ISO 9613-1:1993, "Acoustics - Attenuation of sound during propagation outdoors - Part 1: Calculation of the
       absorption of sound by the atmosphere".
"""

import numpy as np


GASES = (('oxygen', 0.209, 2239.1), ('nitrogen', 0.781, 3352.0))    # Molar fractions, and temperatures of vibration [K]


def humidity_ratio(humidity, temperature, pressure):
    """Molar concentration of water vapour [%], from the relative humidity [%], the temperature [K] and the static pressure [Pa]."""
    return humidity * 10**(4.6151 - 6.8346 * (273.16 / temperature)**1.261) * 101325 / pressure


def relaxation_frequencies(humidity, temperature, pressure):
    """Relaxation frequencies of oxygen and nitrogen [Hz]."""
    h, ratio = humidity_ratio(humidity, temperature, pressure), temperature / 293.15
    return (pressure / 101325 * (24 + 4.04e4 * h * (0.02 + h) / (0.391 + h)),
            pressure / 101325 * ratio**-0.5 * (9 + 280 * h * np.exp(-4.170 * (ratio**(-1 / 3) - 1))))


def capacities(temperature):
    """Heat capacities of the vibration of oxygen and nitrogen, divided by the gas constant of air."""
    return tuple(fraction * (theta / temperature)**2 * np.exp(-theta / temperature) for _, fraction, theta in GASES)


def attenuation(frequency, humidity, temperature=293.15, pressure=101325.):
    """Attenuation due to the relaxation of each gas, in Np/m (ISO 9613-1, without the classical absorption)."""
    out = []
    for relaxation, (_, _, theta), factor in zip(relaxation_frequencies(humidity, temperature, pressure), GASES, (0.01275, 0.1068)):
        out.append(np.asarray(frequency)**2 * (temperature / 293.15)**-2.5 * factor * np.exp(-theta / temperature)
                   / (relaxation + np.asarray(frequency)**2 / relaxation))
    return tuple(out)


class Relaxation:
    """Exchange energy between the fluid and the vibration of its molecules, once per time step.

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
        tp = cfg.tp
        second = tp._c0 if tp.norm else 1.      # Unit of time
        pressure = tp._rho0 * tp._c0**2 / tp.gamma
        self.p0, self.gm1 = tp.p0, tp.gamma - 1
        self.r0 = tp.rho0
        self.p, self.r, self.re = (np.asarray(getattr(csolver, name)) for name in ('p', 'r', 're'))
        frequencies = relaxation_frequencies(cfg.humidity, tp.T0, pressure)
        # r * e is proportional to r * R * (T - T0) = p - p0 * r / rho0
        # Bilinear scheme: accurate even if relaxation is faster than the time step, which is usual for oxygen, and always passive
        self.exchange = [(2 / (1 + second / (np.pi * f * cfg.dt)), c) for f, c in zip(frequencies, capacities(tp.T0))]
        self.energy = np.zeros((len(self.exchange), *self.p.shape))

    def update(self):
        """Exchange energy during a time step."""
        for i, (p, r, re) in enumerate(zip(self.p, self.r, self.re)):
            heat = p / r - self.p0 / self.r0        # R (T - T0)
            total = 0
            for (rate, capacity), energy in zip(self.exchange, self.energy):
                change = rate * (capacity * heat - energy[i])
                energy[i] += change
                total = total + change
            total *= r
            re -= total
            p -= self.gm1 * total

    @property
    def state(self):
        """Energies of vibration, needed to resume a simulation."""
        return self.energy

    @state.setter
    def state(self, value):
        self.energy[...] = value
