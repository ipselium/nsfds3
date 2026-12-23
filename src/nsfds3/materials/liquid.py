#! /usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Copyright © 2026 Cyril Desjouy <cyril.desjouy@univ-lemans.fr>
#
# This file is part of nsfds3
#
# nsfds3 is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# nsfds3 is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with nsfds3. If not, see <http://www.gnu.org/licenses/>.
#
# Creation Date : 2026-12-23
"""
Thermophysical parameters of liquids.
"""

import numpy as np
from nsfds3.materials.gas import Air


class Water(Air):
    """Thermophysical parameters of water.

    Parameters
    ----------
    rho0: float, optional
        Density in kg.m^{-3}
    T0: float, optional
        Temperature in C, between 0 and 100. The celerity of sound and the viscosity depend on it.
    gamma: float, optional
        Exponent of the equation of Tait
    norm: bool, optional
        If True, normalize the thermophysical parameters

    Note
    ----
    The equation of Tait gives the pressure of water without heat exchange:

    .. math:: p - p_{atm} = B \\left[(\\rho / \\rho_0)^\\gamma - 1\\right], \\quad B = \\rho_0 c_0^2 / \\gamma

    It is also that of a perfect gas of static pressure :math:`B`, whose Euler equations are the same ("stiffened
    gas"): the solver does not change. The static pressure `p0` is then :math:`B` (3067 bar), and not that of the
    atmosphere. Only differences of pressure have a meaning, as well as velocities and densities.

    Temperature differences computed by the solver are not those of water. The conductivity `k` is not that of water
    either: it is chosen so that thermal losses are equal to those of the bulk viscosity, which the solver does not
    have. The attenuation of sound is then that of water (25e-15 f^2 Np/m at 20°C).
    """

    medium = 'water'
    bulk = 2.81         # Bulk viscosity / dynamic viscosity

    def __init__(self, rho0=998.2, T0=20, gamma=7.15, norm=False):
        if not 0 <= T0 <= 100:
            raise ValueError('Water: temperature must be between 0 and 100°C')
        super().__init__(rho0=rho0, T0=T0, gamma=gamma, norm=norm)

    @property
    def _c0(self):
        """Celerity of sound [m.s^{-1}] in pure water at 1 atm (Marczak, 1997)."""
        return np.polyval([2.787860e-9, -1.398845e-6, 3.287156e-4, -5.799136e-2, 5.038813, 1402.385], self.T0 - self.Tref)

    @property
    def R(self):
        """Constant that gives the temperature T0 at rest [J.kg^{-1}.K^{-1}]."""
        return self.c0**2 / self.gamma / self.T0

    @property
    def _mu0(self):
        """Viscosity at T = 0 deg [Pa.s] such that the law of Sutherland, used by the solver, gives that of water at T0."""
        mu = 2.414e-5 * 10**(247.8 / (self.T0 - 140))
        return mu * (self.Tref / self.T0)**1.5 * (self.T0 + self.Ssu) / (self.Tref + self.Ssu)

    @property
    def _k(self):
        """Conductivity equivalent to the bulk viscosity [W.m^{-1}.K^{-1}]."""
        mu = 2.414e-5 * 10**(247.8 / (self.T0 - 140))
        return self.bulk * mu * self._c0**2 / self.T0 / (self.gamma - 1)**2
