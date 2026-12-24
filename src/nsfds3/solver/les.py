"""Large eddy simulations, by relaxation filtering [1]_.

The selective filter is the model of the small eddies: at each iteration, it removes the energy that reaches the smallest
scales of the grid, without effect on the larger ones. There is no turbulent viscosity.

References
----------
.. [1] C. Bogey, C. Bailly, "Large eddy simulations of transitional round jets: influence of the Reynolds number on flow
       development and energy dissipation", Physics of Fluids, Volume 18, 065101, 2006.
"""

import numpy as np


class Budget:
    """Kinetic energy removed by the viscosity, the selective filter and the shock capture, during one iteration.

    Parameters
    ----------
    cfg: CfgSetup
        Configuration of the simulation
    msh: CartesianGrid, CurvilinearGrid
        Grid used for the simulation
    csolver: cFdtd
        Solver
    """

    NAMES = ('viscosity', 'filter', 'capture')

    def __init__(self, cfg, msh, csolver):
        n = cfg.geo.bz_n
        # Absorbing zones are not a part of the flow
        inside = tuple(slice(n if msh.bc[2 * i] == 'A' else 0, size - n if msh.bc[2 * i + 1] == 'A' else size) for i, size in enumerate(msh.shape))
        self.r, *self.momentum = [np.asarray(getattr(csolver, name))[inside] for name in ('r', 'ru', 'rv', 'rw')[:msh.ndim + 1]]
        self.volume = 1 / abs(np.asarray(msh.J)[inside]) if cfg.geo.curvname else np.ones(self.r.shape)
        self.volume = self.volume / self.volume.sum()
        self.dt = cfg.dt
        self.values = np.zeros(1 + len(self.NAMES))

    def energy(self):
        """Mean kinetic energy of a unit of volume. Slices remain in the cache of the processor."""
        return sum(float(((sum(m[i]**2 for m in self.momentum)) / r * v).sum()) for i, (r, v) in enumerate(zip(self.r, self.volume))) / 2

    def start(self):
        """Before the first of these steps."""
        self.values[0] = self.energy()
        self.last = self.values[0]

    def add(self, name):
        """After one of these steps."""
        energy = self.energy()
        self.values[1 + self.NAMES.index(name)] = (self.last - energy) / self.dt
        self.last = energy
