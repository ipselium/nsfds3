===============
Physical models
===============

This page gives the equations solved by **nsfds3**, then what each option adds to them. The options themselves are described in :doc:`tuto_config_file`.

Overview
========

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Option
     - What it adds
   * - None
     - `Euler equations`_: propagation, convection, nonlinear effects
   * - `viscous fluxes`
     - `Viscosity and heat conduction`_, in the whole fluid. No slip on the walls
   * - `isothermal walls`
     - Walls at the temperature :math:`T_0`: `Boundary conditions`_
   * - `wall losses`
     - Effect of the boundary layers, without a grid that describes them: `Wall losses`_
   * - `[impedance]`
     - Absorbing materials: `Impedance of the walls`_
   * - `relaxation`
     - Vibration of the molecules of air: `Molecular relaxation`_
   * - `medium = water`
     - Another equation of state: `Water`_
   * - `[flow]`
     - Uniform flow, driving force, moving walls: `Flows`_
   * - `[jet]`
     - Jet that enters the domain: `Jets`_
   * - `les`
     - Dissipation by the eddies smaller than the grid: `Large eddy simulations`_
   * - `[sources]`, faces `V`
     - Energy or pressure given to the fluid: `Sources`_

What is not described is given in each section. The selective filter, the shock capture and the absorbing zones are not physical models. Their effects are given in `Numerical terms`_.

Notations: :math:`\rho` density, :math:`\mathbf{u} = (u, v, w)` velocity, :math:`p` pressure, :math:`T` temperature, :math:`E` total energy per unit of
mass, :math:`\gamma` ratio of the heat capacities :math:`c_p` and :math:`c_v`, :math:`R` gas constant. The index 0 is the fluid at rest, and
:math:`p' = p - p_0` the acoustic pressure. Repeated indices are summed.

Euler equations
===============

Without any option, the conservation of mass, momentum and energy is that of a fluid without viscosity:

.. math::

   \frac{\partial \rho}{\partial t} + \frac{\partial \rho u_j}{\partial x_j} &= 0 \\
   \frac{\partial \rho u_i}{\partial t} + \frac{\partial}{\partial x_j} \left( \rho u_i u_j + p\, \delta_{ij} \right) &= 0 \\
   \frac{\partial \rho E}{\partial t} + \frac{\partial}{\partial x_j} \left[ (\rho E + p)\, u_j \right] &= 0

The unknowns are :math:`\rho, \rho u, \rho v, \rho w, \rho E` (`r`, `ru`, `rv`, `rw`, `re` in the results). The fluid is a perfect gas:

.. math::

   p = (\gamma - 1) \left( \rho E - \tfrac{1}{2} \rho\, u_i u_i \right), \qquad p = \rho R T, \qquad c_0 = \sqrt{\gamma R T_0}, \qquad p_0 = \rho_0 c_0^2 / \gamma

These equations are not linearized: convection, distortion of strong waves, and their interactions are described. In 2d, everything is
constant along z. Gravity is not taken into account.

With `norm = True`, the unit of density is :math:`\rho_0`, that of velocity :math:`c_0`, and that of pressure :math:`\rho_0 c_0^2`. The equations are the same.

Curvilinear grids
-----------------

The derivatives are computed on a regular grid of coordinates :math:`\xi_k`, related to the physical coordinates by the function `curvname`. If :math:`U` is one
of the unknowns, and :math:`F_j` its fluxes:

.. math::

   \frac{\partial}{\partial t} \left( \frac{U}{J} \right) + \frac{\partial}{\partial \xi_k} \left( \frac{1}{J} \frac{\partial \xi_k}{\partial x_j} F_j \right) = 0,
   \qquad J = \det \left( \frac{\partial \xi_k}{\partial x_j} \right)

The physical model does not change. Velocities remain the components along the physical axes.

Viscosity and heat conduction
=============================

`viscous fluxes = True` (default) adds the viscous stresses :math:`\tau_{ij}` and the heat flux :math:`q_j` (Navier-Stokes equations):

.. math::

   \frac{\partial \rho u_i}{\partial t} + \dots &= \frac{\partial \tau_{ij}}{\partial x_j} \\
   \frac{\partial \rho E}{\partial t} + \dots &= \frac{\partial}{\partial x_j} \left( u_i \tau_{ij} - q_j \right)

with

.. math::

   \tau_{ij} = \mu \left( \frac{\partial u_i}{\partial x_j} + \frac{\partial u_j}{\partial x_i} - \frac{2}{3} \frac{\partial u_k}{\partial x_k} \delta_{ij} \right), \qquad
   q_j = - \frac{\mu c_p}{Pr} \frac{\partial T}{\partial x_j}

The viscosity follows the law of Sutherland, and the Prandtl number :math:`Pr` is constant:

.. math::

   \mu(T) = \mu_{ref} \left( \frac{T}{T_{ref}} \right)^{3/2} \frac{T_{ref} + S}{T + S}

with :math:`T_{ref}` = 273.15 K, :math:`S` = 110.4 K and :math:`\mu_{ref}` = 17.16e-6 Pa.s.

The fluid no longer slips along the walls. Boundary layers appear, whose thickness is :math:`\delta = \sqrt{\nu / (\pi f)}` for a wave of frequency :math:`f`, where
:math:`\nu = \mu / \rho`: 0.07 mm at 1 kHz in air.

- The grid must describe these layers. If it is too coarse, the losses along the walls are wrong, and a warning is displayed.
- The bulk viscosity is null: the absorption due to the rotation of the molecules is missing. It is about one quarter of the classical absorption in air.
- There is no turbulence model.

Boundary conditions
===================

Walls (`W`)
-----------

:math:`\mathbf{n}` is the normal of the wall that enters the fluid.

.. list-table::
   :header-rows: 1

   * - Options
     - Condition on the wall
   * - `viscous fluxes = False`
     - :math:`\mathbf{u} \cdot \mathbf{n} = 0`: the fluid slips
   * - `viscous fluxes = True`
     - :math:`\mathbf{u} = 0` and :math:`\mathbf{q} \cdot \mathbf{n} = 0`: no slip, no heat through the wall (adiabatic)
   * - `viscous fluxes = True`, `isothermal walls = True`
     - :math:`\mathbf{u} = 0` and :math:`T = T_0`
   * - `viscous fluxes = False`, `wall losses = True`
     - :math:`\mathbf{u} \cdot \mathbf{n} = v`, given by the model of the boundary layers
   * - `viscous fluxes = False`, `[impedance]`
     - :math:`\mathbf{u} \cdot \mathbf{n} = -v`, given by the impedance

A solid wall conducts heat much better than air: `isothermal walls = True` is generally closer to reality for sound.

Periodic boundaries (`P`)
-------------------------

The fluid that leaves on one side enters on the other one.

Wall losses
===========

`wall losses = True` replaces the boundary layers by their effect on the fluid around them. Inside a thin boundary layer, the fluid is slowed down and exchanges heat with
the wall. Seen from the outside, a small flow goes through the wall. For a wave :math:`e^{i \omega t}`:

.. math::

   \hat{v} = \sqrt{\frac{\nu}{i \omega}}\; \nabla_t \cdot \hat{\mathbf{u}} \;-\; \frac{\gamma - 1}{\rho_0 c_0^2} \sqrt{i \omega \kappa}\; \hat{p}

- The first term is due to viscosity. :math:`\nabla_t \cdot \mathbf{u}` is the divergence of the velocity along the wall.
- The second one is due to heat conduction, at a wall that remains at :math:`T_0`. :math:`\kappa = k / (\rho_0 c_p)` is the thermal diffusivity. It is ignored in water.

In time, :math:`1 / \sqrt{i \omega}` and :math:`\sqrt{i \omega}` are an integral and a derivative of order 1/2: they depend on the whole past of the wave. They are
replaced by 16 variables :math:`m_k` at each point of the wall, which only need the previous iteration:

.. math::

   m_k^{n} = a_k\, m_k^{n-1} + s^{n}, \qquad v^{n + 1/2} = \sum_k b_k\, m_k^{n} + d_0\, s^n + d_1\, s^{n-1}

where :math:`s` is the divergence or the pressure. The coefficients are chosen so that the wall never gives energy to the fluid.

This formula is that of a layer much thinner than the size of the motion along the wall. For slow motions of wavenumber :math:`k` along the wall, whose layer is
as thick as :math:`1 / k`, it would give disturbances that grow like :math:`e^{\nu k^2 t}`. The vorticity also diffuses along the wall, which prevents it:
:math:`i \omega` becomes :math:`i \omega + \beta \nu k^2`, with :math:`\beta = 1` in theory. In the solver, the variables :math:`m_k` diffuse along the wall
with :math:`\beta = 6`, a value that is also stable in the corners. The effect on the waves is negligible: :math:`\nu k^2 / \omega` is about :math:`10^{-6}` at 1 kHz in air.

**Assumptions:** the boundary layer is much thinner than the duct, the obstacles, the radius of the walls and the wavelength. The disturbances are small. There is no
flow along the wall.

**Not described:** acoustic streaming, separation, turbulence, and the losses far from the walls.

**Checked:** within 1 % of Kirchhoff's theory in 2d and 3d ducts, on straight and distorted grids, and of the exact modes between two cylinders.

**Limit:** the step of the grid must be larger than :math:`15 \sqrt{\nu\, \Delta t}` in 2d, and :math:`21 \sqrt{\nu\, \Delta t}` in 3d (about 4 and 8 µm in air). With smaller
steps, the simulation is refused: the grid can describe the boundary layers, with `viscous fluxes = True`.

Impedance of the walls
======================

The section `[impedance]` gives the ratio of the acoustic pressure to the velocity :math:`v` that enters the material:

.. math::

   Z(\omega) = \frac{\hat{p}}{\hat{v}}

A rigid wall has an infinite impedance. A plane wave perpendicular to the wall is reflected with the coefficient :math:`(Z - \rho_0 c_0) / (Z + \rho_0 c_0)`. Two kinds of
materials are available.

Resistance, mass and stiffness (perforated plates, panels, resonators):

.. math::

   Z = R + i \omega M + \frac{K}{i \omega}

Layer of porous material of thickness :math:`d` on a rigid wall, with the model of Miki. :math:`\sigma` is its resistivity, and :math:`X = f / \sigma`:

.. math::

   Z &= - i Z_c \cot(k_c d) \\
   \frac{Z_c}{\rho_0 c_0} &= 1 + 0.0699\, X^{-0.632} - 0.107\, i\, X^{-0.632} \\
   \frac{k_c\, c_0}{\omega} &= 1 + 0.109\, X^{-0.618} - 0.160\, i\, X^{-0.618}

In time, the admittance is a sum of a direct part and of simple poles. Each pole is a variable :math:`\phi_k` at each point of the wall:

.. math::

   \frac{1}{Z} = D + \sum_k \frac{r_k}{i \omega - s_k} \quad \Rightarrow \quad v = D\, p' + \sum_k r_k\, \phi_k, \qquad \frac{d \phi_k}{dt} = s_k\, \phi_k + p'

This is exact for the first kind of materials. For porous layers, the poles are fitted on the frequencies described by the grid. A warning is displayed if the error on the
reflection is above 2 %.

The variables :math:`\phi_k` follow the trapezoidal rule: like the material, the discrete wall can not give energy to the fluid. A part of their response is
immediate, and is applied with :math:`D` at each stage of the time integration. If the immediate response is too strong for the time step, the simulation would
diverge: it is refused, and the largest `cfl` is given.

**Assumptions:** the reaction is local: the velocity only depends on the pressure at the same point. There is no flow along the wall. A material replaces the
boundary layers of `wall losses`.

**Checked:** reflection coefficient within 0.02 from 10 to 200 points per wavelength, and exact modes of lined ducts, straight or curved.

Molecular relaxation
====================

With `relaxation = True`, a part of the heat goes to the vibration of the molecules of oxygen and nitrogen, with a delay. For each gas :math:`g`, the
energy of vibration :math:`e_g` per unit of mass follows:

.. math::

   \frac{\partial e_g}{\partial t} = \frac{c_g (T - T_0) - e_g}{\tau_g}, \qquad
   \frac{\partial \rho E}{\partial t} + \dots = - \sum_g \rho\, \frac{\partial e_g}{\partial t}

:math:`\rho E` does not contain the energy of vibration: this is why it decreases when the vibration increases. The heat capacity of the vibration is

.. math::

   c_g = R\, X_g \left( \frac{\theta_g}{T_0} \right)^2 e^{-\theta_g / T_0}

.. list-table::
   :header-rows: 1

   * - Gas
     - Molar fraction :math:`X_g`
     - Temperature of vibration :math:`\theta_g`
   * - Oxygen
     - 0.209
     - 2239.1 K
   * - Nitrogen
     - 0.781
     - 3352.0 K

The delay :math:`\tau_g = 1 / (2 \pi f_g)` depends on humidity, temperature and static pressure (ISO 9613-1):

.. math::

   f_{O} &= \frac{p_0}{p_r} \left( 24 + 4.04 \times 10^4\, h\, \frac{0.02 + h}{0.391 + h} \right) \\
   f_{N} &= \frac{p_0}{p_r} \left( \frac{T_0}{T_r} \right)^{-1/2} \left( 9 + 280\, h\, \exp \left\{ -4.170 \left[ \left( \frac{T_0}{T_r} \right)^{-1/3} - 1 \right] \right\} \right)

where :math:`p_r` = 101325 Pa, :math:`T_r` = 293.15 K, and :math:`h` is the molar concentration of water vapour in %. It is deduced from `humidity`. Each gas adds the attenuation

.. math::

   \alpha_g = \frac{\pi f}{c_0}\, \frac{(\gamma - 1)^2}{\gamma}\, \frac{c_g}{R}\, \frac{f / f_g}{1 + (f / f_g)^2} \quad \mathrm{[Np/m]}

**Assumptions:** small disturbances. The vibration is not carried by the flow: the option is refused with a uniform flow.

**Not described:** the classical absorption, which is added by `viscous fluxes = True`, and the rotation of the molecules.

**Checked:** within 1 % of ISO 9613-1, from 200 Hz to 200 kHz and from 0 to 40 °C.

Water
=====

With `medium = water`, the perfect gas is replaced by the equation of Tait, for changes without heat exchange:

.. math::

   p - p_{atm} = B \left[ \left( \frac{\rho}{\rho_0} \right)^\gamma - 1 \right], \qquad B = \frac{\rho_0 c_0^2}{\gamma}, \qquad \gamma = 7.15

This is the same relation as that of a perfect gas of static pressure :math:`B`: the equations above do not change, but their static pressure is
:math:`B` (about 3000 bar). Only differences of pressure have a meaning. :math:`c_0` and :math:`\mu` are those of pure water at `t0`. The conductivity is not that of
water: it is chosen to give the same attenuation as the bulk viscosity :math:`\mu_B = 2.81\, \mu`, which the solver does not have.

**Not described:** cavitation, temperature of water, salt.

Flows
=====

The section `[flow]` changes the initial fields, the walls and the momentum:

- `velocity`: initial uniform velocity :math:`\mathbf{U}`, which is also that of the absorbing zones.
- `acceleration`: force per unit of mass :math:`\mathbf{a}`, constant or :math:`\mathbf{a} \cos(2 \pi f t)`:

  .. math::

     \frac{\partial \rho u_i}{\partial t} + \dots = \rho\, a_i, \qquad \frac{\partial \rho E}{\partial t} + \dots = \rho\, u_i a_i

- `walls`: :math:`\mathbf{u} = \mathbf{U}_w` on the wall instead of 0, constant or :math:`\mathbf{U}_w \cos(2 \pi f t)`. Needs viscous fluxes.
- `initial`: initial velocity and pressure given by a Python function.

Jets
====

The section `[jet]` brings the fields of the left absorbing zone back to those of a jet of axis :math:`x`, instead of the fluid at rest. With :math:`d` the
distance to the axis (:math:`|y|` in 2d, or with `plane = True`: the jet is then plane), :math:`r_0` the radius, and :math:`\delta_\theta` the momentum thickness of the shear layers:

.. math::

   \phi(d) &= \frac{1}{2} \left[ 1 + \tanh \left( \frac{r_0 - d}{2 \delta_\theta} \right) \right], \qquad u = U + (U_j - U)\, \phi, \qquad p = p_0 + (p_j - p_0)\, \phi \\
   T &= T_0 + (T_j - T_0)\, \phi + \frac{(U_j - U)^2}{2 c_p}\, \phi\, (1 - \phi), \qquad \rho = \frac{p}{R T}

The temperature is that of the law of Crocco and Busemann. :math:`U` is the velocity of the uniform flow (`[flow]`), and 0 by default.

Without disturbance, the shear layers would remain laminar for a long time. At each iteration, vortices without divergence and of random strength
:math:`\epsilon_n` between -1 and 1 are added to the velocity, one radius after the absorbing zone [3]_. In 2d, there is one on each side of the axis:

.. math::

   u' = \alpha U_j\, \epsilon_n\, \frac{2 (d - r_0)}{b}\, G, \qquad v'_d = - \alpha U_j\, \epsilon_n\, \frac{2 (x - x_e)}{b}\, G, \qquad
   G = \exp \left[ - \ln 2\, \frac{(x - x_e)^2 + (d - r_0)^2}{b^2} \right]

where :math:`\alpha` is `excitation`, and :math:`b` is 3 steps of the grid. In 3d, these are vortex rings, with the first 4 azimuthal modes.
For a plane jet in 3d (`plane = True`), :math:`\epsilon_n` is also random along :math:`z`.

In the right absorbing zone, the fluid is brought back to the mean flow that enters it, computed during the simulation over the last :math:`50\, r_0 / U_j`,
and to the pressure :math:`p_0`.

- The nozzle is not described: the profile is imposed in the absorbing zone. The lips of a plane nozzle can be added with obstacles.
- In 2d, the vortices pair without breaking into turbulence. They are larger and louder than those of a round jet: this is not a prediction of the noise.

Stratified atmosphere
=====================

The section `[atmosphere]` gives a base state that only depends on the altitude :math:`z`, in hydrostatic balance [5]_ [6]_:

.. math::

   \frac{d \bar p}{dz} = - \bar \rho g, \qquad \bar \rho = \frac{\gamma \bar p}{\bar c^2}, \qquad \bar{\mathbf{u}} = (\bar u(z), \bar v(z), 0)

where :math:`\bar c`, :math:`\bar u` and :math:`\bar v` are given. This balance is subtracted from the equations. With :math:`p' = p - \bar p` and :math:`\rho' = \rho - \bar \rho`:

.. math::

   \frac{\partial \rho \mathbf{u}}{\partial t} + \nabla \cdot (\rho \mathbf{u} \otimes \mathbf{u}) + \nabla p' = - \rho' g\, \mathbf{e}_z + \nabla \cdot \boldsymbol{\tau}(\mathbf{u}'), \qquad
   \frac{\partial \rho E}{\partial t} + \nabla \cdot \left[ (\rho E + p)\, \mathbf{u} \right] = - \rho g w + \dots

- The derivative of :math:`\bar p` is computed with the finite differences of the solver: the base state is steady, to the rounding errors.
- The viscous stresses and the heat flux are those of the perturbations :math:`\mathbf{u}'` and :math:`T'`. The wind and the temperature would otherwise diffuse.
- The selective filter and the shock capture are applied to the perturbations of the conservative variables.
- In the upper absorbing zone, gravity goes from :math:`g` to :math:`-g`, and the viscosity decreases to 0.

With `mass source = True`, the sources bring the mass of a sound wave with the energy :math:`\Lambda`, and no hot air stays at the source:

.. math::

   \left. \frac{\partial \rho}{\partial t} \right|_{source} = \frac{\gamma - 1}{\bar c^2}\, \Lambda

A strong source also leaves dense air on the ground, that spreads under its own weight. This flow must be resolved: with a source of 300 kPa and 0.2 Hz, its mass is conserved with 4 steps of the grid or more
in the half width `Bx`, and it grows without limit with 2 or less, with a pressure of several kPa close to the source. On such a grid, use `mass source = False`: the sound wave is the same (12 % on
its peak in this case, 6 % on its spectrum at 0.1 Hz) and this flow is about ten times weaker.

**Shock capture.** The amplitude of the waves relative to :math:`\bar p` changes by orders of magnitude with the altitude. The usual sensor is then replaced by another one [5]_, which only depends on the shape
of the wave: it compares the smoothness of the pressure on the sub-stencils of a WENO scheme. The largest strength of the filter is `shock strength`.

- The molecular relaxation is not taken into account: it matters above about 1 Hz.
- Waves that are short relative to the mean free path, in the upper thermosphere, are out of the scope of these equations.

Large eddy simulations
======================

With `les = True`, the dissipation by the eddies smaller than the grid is left to the selective filter, without turbulent viscosity [4]_. The equations
are the same, and the filter becomes stronger (:math:`\chi = 0.99`, see `Numerical terms`_), so that energy does not accumulate at the smallest scales. Viscous
fluxes must remain enabled if the Reynolds number matters.

The kinetic energy :math:`E_k` per unit of volume, removed by each step, is computed every `ns` iterations in the domain without its absorbing zones:

.. math::

   \varepsilon = - \frac{E_k^{after} - E_k^{before}}{\Delta t}

It is given by :py:meth:`nsfds3.utils.Hdf5Wrapper.dissipation`. If the part of the filter is small, the simulation is almost direct. If it dominates, the
flow is less viscous than the grid allows to describe, and the smallest vortices depend on the grid.

Validation: Taylor-Green vortex at a Reynolds number of 1600, in 3d. With :math:`64^3` points, the largest dissipation is 0.0130 at :math:`t = 9.1`. The direct simulations
of the literature give about 0.0128 at 9.0. The filter then does about two thirds of it.

Sources
=======

Section `[sources]`. Without time evolution, a source is an initial overpressure, with the density of a sound wave:

.. math::

   p'(\mathbf{x}, 0) &= S_0\, g(\mathbf{x}), \qquad \rho'(\mathbf{x}, 0) = \frac{p'(\mathbf{x}, 0)}{c_0^2} \\
   g(\mathbf{x}) &= \exp \left[ - \ln 2 \left( \frac{(x - x_0)^2}{B_x^2} + \frac{(y - y_0)^2}{B_y^2} \right) \right]

for the default orders and without radius: :math:`B_x` is the half width at half height. With a time evolution :math:`f(t)`, it gives energy to the fluid, without
mass nor momentum:

.. math::

   \frac{\partial \rho E}{\partial t} + \dots = \frac{S_0}{(\gamma - 1)\, I}\, f(t)\, g(\mathbf{x})

where :math:`I` is the integral of :math:`|f|` up to its first maximum. :math:`S_0` is then the pressure given to the fluid until this maximum, if the wave had no time to leave.

A face `V` of an obstacle imposes the pressure :math:`p_s(t)`, and the density and the normal velocity of a wave that leaves it:

.. math::

   p = p_0 + p_s, \qquad \rho = \rho_0 \left( \frac{p}{p_0} \right)^{1 / \gamma}, \qquad \mathbf{u} = \frac{p_s}{\rho c}\, \mathbf{n}, \qquad c = \sqrt{\gamma p / \rho}

These values are multiplied by the spatial profile of the face. A wave that comes back to this face is reflected.

Numerical terms
===============

The spatial derivatives use 11 points, and the Euler fluxes are integrated by a Runge-Kutta algorithm with 6 steps [1]_. At each iteration, the
following steps are done one after the other: Euler fluxes with sources, viscous fluxes, selective filter, shock capture, relaxation. Boundary conditions
are applied at each step of the Runge-Kutta algorithm.

**Absorbing zones** (`A`). The fields are brought back to the fluid at rest, or to the uniform flow, on the last `bz grid points` points of the domain, where the grid is stretched.
Each time the boundary conditions are applied:

.. math::

   U \leftarrow U - \sigma\, (U - U_0), \qquad \sigma = \left( \frac{d}{D} \right)^{n}

where :math:`d` is the distance from the beginning of the zone, :math:`D` its thickness, and :math:`n` is `bz filter order`. The fields inside these zones have no physical meaning.

**Selective filter.** It removes the oscillations that the grid does not describe. In each direction, at each iteration:

.. math::

   U_i \leftarrow U_i - \chi \sum_{j} d_j\, U_{i+j}

where :math:`\chi` is `selective filter n-strength` in the fluid, and `selective filter 0-strength` at the points of the boundaries. It has almost no effect on the waves
described by at least 10 points per wavelength.

**Shock capture.** A stronger filter is applied only where the pressure has sharp oscillations. Its strength depends on :math:`r`, the square of the relative
short-wavelength part of the pressure [2]_:

.. math::

   \sigma_{sc} = \max \left( 0,\, 1 - \frac{r_{th}}{r} \right), \qquad r_{th} = 10^{-6}

It is needed for shocks, and may slightly damp strong waves that are not shocks. It can be disabled for linear acoustics.

Quantities computed from the fields
===================================

**Vorticity** (`vorticity = True`): :math:`\boldsymbol{\omega} = \nabla \times \mathbf{u}`. It has no effect on the simulation.

**Averages** (section `[averages]`), over a number :math:`N` of periods :math:`1 / f`:

.. math::

   \overline{q} = \sum_n w_n\, q(t_n) \simeq \frac{f}{N} \int q\, dt, \qquad p_{rms} = \sqrt{\overline{p'^2}}

The weights :math:`w_n` are almost equal. Their small differences exactly remove the frequencies :math:`f, 2f, 3f` and :math:`4f` (at least 12 values per period), even if a
period is not a whole number of iterations. This matters for acoustic streaming, which is much slower than the oscillations.

- :math:`\overline{\mathbf{u}}` (`vx`, `vy`, `vz`) is the mean velocity at a given point.
- :math:`\overline{\rho \mathbf{u}} / \overline{\rho}` (`ru / r`...) is the velocity of the mean transport of mass.

References
==========

.. [1] C. Bogey, C. Bailly, "A family of low dispersive and low dissipative explicit schemes for flow and noise computations", Journal of
       Computational Physics, Volume 194, Issue 1, 2004, Pages 194-214.

.. [2] C. Bogey, N. de Cacqueray, C. Bailly, "A shock-capturing methodology based on adaptative spatial filtering for high-order non-linear
       computations", Journal of Computational Physics, Volume 228, Issue 5, 2009, Pages 1447-1465.

.. [3] C. Bogey, C. Bailly, "Effects of inflow conditions and forcing on subsonic jet flows and noise", AIAA Journal, Volume 43, Issue 5, 2005,
       Pages 1000-1007.

.. [4] C. Bogey, C. Bailly, "Large eddy simulations of transitional round jets: influence of the Reynolds number on flow development and energy
       dissipation", Physics of Fluids, Volume 18, 065101, 2006.

.. [5] R. Sabatini, O. Marsden, C. Bailly, C. Bogey, "A numerical study of nonlinear infrasound propagation in a windy atmosphere", Journal of
       the Acoustical Society of America, Volume 140, Issue 1, 2016, Pages 641-656.

.. [6] R. Sabatini, O. Marsden, C. Bailly, O. Gainville, "Three-dimensional direct numerical simulation of infrasound propagation in the Earth's
       atmosphere", Journal of Fluid Mechanics, Volume 859, 2019, Pages 754-789.
