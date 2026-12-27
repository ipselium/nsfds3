==============
Immersed walls
==============

.. note::

   Fixed and moving obstacles are available in nsfds3 in two and three dimensions, with or without viscosity: see `Use in nsfds3`_,
   `Three dimensions`_, `Viscosity`_ and `Moving obstacles`_. The study that follows was made with a separate program, without viscosity.

The aim is to place in a cartesian grid an object whose surface does not coincide with the grid points, then to let it move. In such *immersed boundary*
methods, the grid ignores the object, and the equations are modified in its neighbourhood instead [1]_ [2]_.


Use in nsfds3
=============

Three steps are enough: give the size of the domain in meters and the highest frequency, describe the obstacles, and look at them before the calculation::

   [geometry]
   size = (4.6, 2.6)                 # Useful size in meters, without the absorbing zones
   frequency = 1000                  # Highest frequency of the waves
   bc = AAAA
   immersed = [
       {'circle': 0.25, 'center': (1.75, 0.55), 'motion': {'velocity': (0., 30.), 'start': 0.01}},
       ]

   [sources]
   positions = ((0.7, 1.3), )        # In meters too

   [solver]
   duration = 0.05                   # In seconds

::

   nsfds3 show grid -c my_file.conf

The grid is deduced from the size and the frequency (see :doc:`tuto_config_file`). The second command draws the obstacles, their trajectories, the sources and the probes.
Everything that is wrong is listed at once, and drawn in red, with the time at which it occurs, the distance that is lacking, or the step that is needed.

.. image:: images/immersed_preview.png
   :width: 100%
   :alt: Two obstacles in red: the first one goes into the absorbing zone, and is too close to the second one


Obstacles are described in the section `[geometry]`, in degrees, and in meters from the bottom left corner of the domain if `size` is given, or from the point `origin` of the grid::

   [geometry]
   immersed = [
       {'circle': 0.3, 'center': (1.45, 1.95)},
       {'ellipse': (0.55, 0.13), 'center': (1.65, 0.65), 'angle': -25},
       {'polygon': ((-0.25, -0.25), (0.25, -0.25), (0.25, 0.25), (-0.25, 0.25)), 'rounding': 0.06, 'center': (2.6, 1.32), 'angle': 28},
       ]

- `circle`: radius;
- `ellipse`: both half axes;
- `polygon`: corners, relative to `center`. `rounding` is the radius of the corners (0 by default: sharp corners);
- `curve`: at least 8 points of a smooth closed curve, relative to `center`.

`center` is (0, 0) and `angle` is 0 by default. The example *Curved and inclined obstacles* of the page :doc:`acoustics_examples` uses all of them.

**Resolution.** At least 20 points per wavelength are advised, and round corners rather than sharp ones: see `Accuracy and cost`_.

**Conditions**, checked before the calculation:

- cartesian grid, with the same constant step along all the axes around the obstacles;
- the selective filter;
- 11 points at least between two obstacles, and between an obstacle and the sides of the domain or the absorbing zones (16 with viscosity);
- obstacles at least 5 points thick;
- no `wall losses`, `les`, `relaxation`, `medium = water`, `[jet]` nor `[atmosphere]`, and `[flow]` with viscosity only.

**What the solver does.** The kernels are the same as without obstacle. Points close to the walls are then computed again with narrower schemes, and the points
beyond the walls are filled. As the obstacles do not move, the coefficients are computed only once. The shock capture ignores the points close to the walls.

**Differences with the study below**, found necessary for long calculations:

- *Density*. It is the sum of a part given by the pressure and of a part due to the entropy, which nothing damps in a fluid at rest but the filter. The second one is
  extrapolated with positive weights, that cannot amplify it: with those of the pressure, it grows slowly around some corners (6 obstacles out of 84).
- *Hollows*. Small steady eddies, without pressure, grew in the inner corners, sharp or rounded: 3 rounded L out of 16 in 16,000 time steps. There, the velocity
  is zero beyond the wall, up to 4 points from the corner. It applies to hollows whose radius is less than 6 points.


Accuracy and cost
=================

Harmonic source close to an obstacle whose size is about 1.5 wavelengths. The field scattered in nsfds3 is compared to an independent calculation by boundary
elements; the error is a quadratic mean. Without obstacle, it is 0.09 % with 11 points per wavelength, and 0.02 % or less with 22 and 44.

.. list-table::
   :header-rows: 1

   * - Points per wavelength
     - 11
     - 22
     - 44
   * - Circle
     - 12.0 %
     - 1.9 %
     - 0.21 %
   * - Ellipse at 25°
     - 13.0 %
     - 2.1 %
     - 0.35 %
   * - Square at 25°, corners rounded (0.14 wavelength)
     - 14.0 %
     - 3.5 %
     - 0.59 %
   * - Square at 25°, sharp corners
     - 15.6 %
     - 8.1 %
     - 3.4 %
   * - L at 25°, sharp corners
     - 12.6 %
     - 8.0 %
     - 3.7 %
   * - Circle and ellipse, close to each other
     - not allowed: too close
     - 3.0 %
     - 0.49 %

The error is divided by 6 to 9 when the step is halved from 22 to 44 points for smooth shapes, but only by 2 with sharp corners.

**Cost.** The additional time depends on the length of the walls, not on the size of the grid. For the five obstacles of the example (520 x 320 points), an
iteration takes about 15 % longer on one core, 25 % on 4 cores, and 40 % on 8 cores.


.. _solid_walls:

Three dimensions
================

The same option describes obstacles in a 3d grid. `center` has 3 values::

   [geometry]
   immersed = [
       {'torus': (0.24, 0.07), 'angle': 75, 'axis': (0, 1, 0)},
       {'sphere': 0.09, 'center': (0.33, 0.16, 0.0)},
       {'box': (0.12, 0.2, 0.22), 'rounding': 0.03, 'center': (0.36, -0.19, 0.0), 'angle': 30},
       {'circle': 0.1, 'height': 0.4, 'center': (-0.3, 0.0, 0.0)},
       ]

- `sphere`: radius;
- `ellipsoid`: three half axes;
- `box`: length, width and height. `rounding` is the radius of its edges and corners (0 by default: sharp edges);
- `torus`: radius of the ring, and radius of its section;
- `circle`, `ellipse`, `polygon` or `curve`, with `height`: cylinder whose section is this contour of the plane xy, and whose axis is z. `rounding` is the radius of all its edges.

`angle` is the rotation in degrees around `axis`, which goes through `center` and is z by default. `nsfds3 show grid` checks the positions and draws the obstacles in 3d. In results and
movies, they are drawn in the three planes that are shown; choose these planes with `-s` (`-s 80 68 68` for instance). The example *Solid obstacles in 3d* of the page :doc:`acoustics_examples` uses three shapes.

The conditions are those of the two-dimensional case: 11 points around the obstacles (16 with viscosity), 5 points of thickness. Obstacles can move too: see
:ref:`Moving obstacles in 3d <moving_solids>`.

**What changes.** The surface is described by the distance to it, whose slope is the normal. The tangential velocity is a vector and the curvature of the wall a tensor
:math:`\mathbf{K}`: the slope of the pressure is :math:`\rho\, \mathbf{u} \cdot \mathbf{K} \cdot \mathbf{u}`. The polynomials of order 2 have 10 coefficients, fitted to 45 points of the fluid.

**Accuracy without viscosity.** Pulse scattered by an obstacle whose size is one wavelength at the peak of its spectrum. The sphere is compared to the exact solution, a series of spherical functions, and
the other shapes, which are inclined, to a calculation with 40 points per wavelength:

.. list-table::
   :header-rows: 1

   * - Points per wavelength
     - 10
     - 20
     - 40
   * - Sphere
     - 18 %
     - 3.0 %
     - 0.43 %
   * - Ellipsoid
     - 34 %
     - 5.5 %
     - reference
   * - Box, rounded edges
     - 26 %
     - 4.5 %
     - reference
   * - Box, sharp edges
     - 26 %
     - 5.8 %
     - reference
   * - Cylinder
     - 23 %
     - 5.7 %
     - reference

These errors were measured with a prototype, whose method is the same.

**Accuracy with viscosity.** Drag coefficient of a sphere in a uniform flow, at a Mach number of 0.25, with `selective filter low-dissipation`:

.. list-table::
   :header-rows: 1

   * - Points per diameter
     - 8
     - 12
     - Usual value
   * - Reynolds number of 40
     - 1.93
     - 1.87
     - 1.79
   * - Reynolds number of 100
     -
     - 1.13
     - 1.09

The value with 8 points was obtained with nsfds3, the others with the prototype.

**Stability.** A small noise decreases around all the shapes, with sharp edges, inner corners and holes: during 3,000 time steps without viscosity, and 1,000 with it.

**Cost.** An iteration takes 10 to 13 % longer for a sphere or a rounded box in 100 x 100 x 100 points without viscosity, and 17 to 28 % with it, on 1 or 4 cores. The share of the walls is larger in small grids: 45 % in 52 x 52 x 52 points.


.. _viscous_walls:

Viscosity
=========

With `viscous fluxes = True`, the fluid sticks to the obstacles, and is driven by those that move. Their walls are adiabatic, or at the temperature of the fluid at rest with `isothermal walls = True`::

   [solver]
   viscous fluxes = True
   selective filter low-dissipation = True      # Advised for thin boundary layers

**What the solver does.** Beyond the walls, all the components of the velocity are extrapolated so that they are zero at the wall, and the density follows from the
temperature, whose slope or difference with the temperature at rest is zero. The usual kernels derive twice to obtain the viscous terms, and would go through the obstacle:
up to 10 points from the walls, these terms are computed with compact second derivatives instead, whose half width goes from 2 to 5 points.

**The selective filter limits the accuracy.** Close to the walls its schemes are narrower, thus more dissipative, and it smooths thin boundary layers. With
`selective filter low-dissipation = True`, its strength is divided by 10 there. It must not be removed: a calculation without any filter close to the walls diverged. The strength
is not reduced if the time step is too large for the viscosity, which only occurs for very viscous fluids (:math:`c_0 \Delta x / \nu` below about 15).

**Accuracy.** The thickness of the boundary layer is :math:`\delta = \sqrt{\nu / \pi f}`, and :math:`\lambda` is the wavelength. In air, :math:`\lambda / \delta` is about
5,000 at 1 kHz.

- Cylinder that vibrates, with :math:`\lambda / \delta = 60` and 3 points per :math:`\delta`, against the exact solution of the linear equations. The error is 1.8 % on the
  velocity in the boundary layer, 1.8 % (adiabatic) and 1.4 % (isothermal) on the temperature, and 0.5 % on the radiated sound.
- Wall that slides, with :math:`\lambda / \delta = 5000` and 10 points per :math:`\delta`. The immersed wall is that of a cylinder that turns, and the usual one follows the grid:

.. list-table::
   :header-rows: 1

   * - Selective filter
     - Immersed wall
     - Usual wall of nsfds3
   * - Default
     - 6.2 %
     - 19.4 %
   * - `low-dissipation`
     - 2.9 %
     - 2.3 %

- Flow around a cylinder, at a Reynolds number of 100 and a Mach number of 0.2, with `low-dissipation`:

.. list-table::
   :header-rows: 1

   * - Points per diameter
     - 12
     - 20
     - Usual values
   * - Strouhal number
     - 0.163
     - 0.167
     - 0.164 to 0.165
   * - Drag coefficient
     - 1.44
     - 1.40
     - about 1.33
   * - Lift coefficient
     - ± 0.39
     - ± 0.35
     - about ± 0.33

The drag decreases when the grid is refined, and when the domain is larger: 1.42 instead of 1.44 for a domain that is 40 diameters wide instead of 20.

The last two tests were made with a prototype, whose method is the same. The noise decreased in 14 calculations around various shapes, with sharp corners too, from very viscous to
almost inviscid fluids.

**Uniform flow.** The option `velocity` of the section `[flow]` can be used with viscosity. The initial flow goes around the obstacles, and is at rest on their walls: a uniform flow that is
suddenly stopped would make a strong wave. The example *Wake of an inclined ellipse* of the page :doc:`classical_flows` uses it.

**Cost.** For 5 circles of 40 points of diameter in 512 x 512 points, an iteration takes about 10 % longer on one core, and up to 25 % on 4 or 8 cores.
If they move, it is about 40 % on one or 4 cores, and 75 % on 8 cores, mostly because the points close to the walls and their coefficients are computed again at each iteration.

**Moving obstacles.** Both can be combined. The energy that is conducted, or given by the viscous stresses, is left out of the balance described in
`Conservation of mass and energy`_. The accuracy is that of the fixed obstacles:

- cylinder that vibrates by 0.02 grid step, as above with `low-dissipation`: 1.9 % on the velocity, 1.5 % on the temperature, 0.4 % on the radiated sound;
- cylinder that turns back and forth, with :math:`\lambda / \delta = 1000` and 5 points per :math:`\delta`: 1.4 % on the velocity, 3.5 % with the default filter;
- cylinder that crosses a fluid at rest, at a Reynolds number of 40 and with 12 points per diameter: its drag coefficient is 1.80 after 5 diameters, instead of 1.81 for the same
  cylinder, fixed in a flow. The instantaneous force fluctuates by 9 % when the walls pass from one point to the next, partly because of the way it is measured.

The example *Flapping wing* of the page :doc:`classical_flows` combines motion, viscosity and flow.

**Sharp corners that move.** If the grid is too coarse for the viscosity, a hot spot grows slowly at the sharp corners of moving obstacles: 2.5 % of the temperature at rest after
11,000 iterations and 17 % after 22,500, for :math:`c_0 \Delta x / \nu = 50000`. It is stable at 290, and with rounded corners: use `rounding`. For the same reason, the density
beyond adiabatic walls is given by the temperature only if :math:`c_0 \Delta x / \nu < 300`, that is for steps smaller than about 10 µm in air. The error on the temperature is
larger otherwise: 2.7 % instead of 0.3 % for a hot ring that diffuses around a cylinder.


.. _moving_walls:

Moving obstacles
================

The key `motion` imposes the motion of an obstacle: that of its `center`, and its rotation around it::

   [geometry]
   immersed = [
       {'circle': 0.08, 'center': (0.7, 1.3), 'motion': {'amplitude': (0.002, 0.), 'frequency': 1372.5}},
       {'circle': 0.25, 'center': (1.75, 0.55), 'motion': {'velocity': (0., 30.), 'start': 0.01}},
       {'ellipse': (0.4, 0.1), 'center': (3.3, 1.3), 'motion': {'rotation': 2500., 'start': 0.01}},
       ]

- `velocity`: velocity (u, v) in m/s;
- `rotation`: angular velocity in degrees/s, counterclockwise;
- `amplitude`: amplitude (x, y) of a harmonic displacement, in m;
- `swing`: amplitude of a harmonic rotation, in degrees;
- `frequency`: frequency of `amplitude` and `swing`, in Hz;
- `start`: duration in s of the smooth start, because a sudden one would make a shock. By default, it is one period of `frequency`. It is required with `velocity` and
  `rotation` alone.

These motions can be combined. For any other one, `motion` is the name of a function of the python file given by the option `file`. It returns the displacement in m, and
optionally the angle in degrees, for an array of times in s. It must be smooth, and start at rest::

   # [geometry]
   # file = 'motions.py'
   # immersed = {'circle': 0.1, 'center': (1., 1.), 'motion': 'figure_eight'}

   import numpy as np

   def figure_eight(t):
       phase = 300 * t**2 / (t + 0.01)
       return 0.1 * np.sin(phase)**2, 0.05 * np.sin(2 * phase)**2

**Conditions**, checked for the whole trajectory before the calculation, in addition to those of the fixed obstacles:

- 14 points at least between a moving obstacle and the sides of the domain, the absorbing zones or an obstacle that follows the grid, and 12 between two immersed obstacles;
- velocity of the walls lower than half of that of sound. The accuracy is only checked up to Mach 0.16;
- no sharp corner on an obstacle that turns: use `rounding`.

**What the solver does.** The points close to the walls are chosen again at each iteration. Their coefficients are computed at its beginning and at its end, and are linear in between. Mass and energy are balanced
around each moving obstacle, as explained in `Conservation of mass and energy`_, with a gain of 0.1. A probe that is covered by an obstacle records the static pressure.
Results are drawn with the obstacles at their position.

**Accuracy.** Sound of obstacles that oscillate by 0.5 grid step (0.1 for the circle with 40 points or more), compared to an independent calculation by boundary elements for
small motions. The size of the obstacles is 0.4 to 0.6 wavelength:

.. list-table::
   :header-rows: 1

   * - Points per wavelength
     - 20
     - 40
     - 80
   * - Circle, translation
     - 4.1 %
     - 0.7 %
     - 0.12 %
   * - Square, corners rounded, translation
     - 6.5 %
     - 1.6 %
     - 0.4 %
   * - Square, sharp corners, translation
     - 10.9 %
     - 4.2 %
     - 1.9 %
   * - L, corners rounded, translation
     -
     - 3.4 %
     - 0.5 %
   * - Ellipse, rotation
     - not allowed: too thin
     - 4.5 %
     - 1.1 %
   * - Square, corners rounded, rotation
     - 48 %
     - 11 %
     - 4.1 %

An obstacle that turns makes a weak sound, which comes from its ends or its corners only: it needs more points than the others.

**Conservation.** Closed box, obstacle that oscillates by 2.3 grid steps during 6,000 time steps. The mean density is compared to the
amplitude :math:`10^{-3}` of an initial wave: its change stays below 1 % of it for a circle and an L with rounded corners, and reaches 6 % for a square with sharp corners
(24 % for an L with sharp corners after 4,000 time steps). Without correction, it is 21 % for the circle, and 5 times the wave for the square.

**Cost.** For the example *Moving obstacles* (521 x 321 points, 3 obstacles), an iteration takes about 45 % longer than without obstacle on one or 4 cores,
and 95 % on 8 cores. The same obstacles, fixed, take about 5 % on one core and 15 % on several cores. The cost increases with the length of the walls: with the five obstacles of the example *Curved and inclined obstacles*, all moving,
an iteration takes 2 to 3 times as long.


.. _moving_solids:

Moving obstacles in 3d
======================

The key `motion` is the same, with 3 values for `velocity` and `amplitude`, and an `axis` for `rotation` and `swing`::

   [geometry]
   immersed = [
       {'sphere': 0.06, 'center': (-0.4, 0., 0.), 'motion': {'amplitude': (0.002, 0., 0.), 'frequency': 2145.}},
       {'sphere': 0.08, 'center': (-0.1, -0.25, 0.), 'motion': {'velocity': (0., 30., 0.), 'start': 0.003}},
       {'torus': (0.16, 0.055), 'center': (0.34, 0., 0.), 'angle': 90, 'axis': (0, 1, 0),
        'motion': {'rotation': 8000., 'axis': (0, 1, 0), 'start': 0.003}},
       ]

- the `axis` of the motion goes through the `center` of the obstacle, and is z by default. It is fixed, and it is not the `axis` of the initial `angle`;
- a python function returns (x, y, z), or (x, y, z, angle) for a rotation around z.

The conditions are those of the two-dimensional case, and the edges of a box or of a contour that moves must have a `rounding` of at least 1.5 grid steps. A cylinder that only turns around its own axis
can have sharp edges, because its shape does not change.
`nsfds3 show grid` draws in blue the paths of the centers, and the last positions with dashed lines. The example *Moving obstacles in 3d* of the page :doc:`acoustics_examples` uses these three motions.

**What changes.** There are many more points close to the walls than in 2d. The points used by the schemes are chosen once by time step, and their coefficients are computed at its beginning and
at its end only: they are linear in between. The balance of mass and energy uses the part of each cell of the grid that is in the fluid.

**Accuracy without viscosity.** Sound of a sphere that moves by 0.3 grid step and comes back, compared to the exact solution for small motions: 16.5 % with 10 points per wavelength at the peak of
its spectrum, and 3.7 % with 20. With 1.5 grid steps, it is 23 % and 9 %. The sound scattered by an obstacle whose motion is imperceptible differs by 1 to 2 % from that of the same fixed
obstacle: a few points used to extrapolate are not the same. These errors were measured with a prototype, whose method is the same.

**Accuracy with viscosity.** Drag coefficient of a sphere that moves in a fluid at rest, at a Reynolds number of 40 and a Mach number of 0.25, with 8 points per diameter: 1.96 after 8 diameters, still
decreasing slowly. It is 1.93 for the fixed sphere in a uniform flow with the same resolution, and the usual value is 1.79.

**Stability.** Closed box, obstacle that oscillates by 3 grid steps during 8,000 time steps without viscosity: calculations are stable for a sphere and for boxes whose edges have a radius of 1.5 and
3 grid steps. With sharp edges, they diverge after more than 4,000 time steps. This is why `rounding` is required. The change of the mean density is less than 2 % of the amplitude :math:`10^{-3}` of
an initial wave, and 5 % for a thin plate that turns. The mean pressure increases slowly: after 8,000 time steps, by 18 % of
the pressure amplitude of this wave with edges of 1.5 grid steps, 10 % for the sphere and 7 % with edges of 3 grid steps. Longer calculations in a closed box were not tested.

This increase comes from the motion of the obstacle: it is the same for the sphere without the initial wave. Over 6 periods of oscillation or a little less, the energy of the fluid follows the work of
the pressure on the moving wall, to about 2 % of the wave amplitude at most on the 3 obstacles, but the correction of the solver imposes this balance. With a pressure extrapolated from the fluid, the
work is 1.7 to 2.8 times larger at the end. This gap decreases when the grid is 1.5 times finer. The increase itself is then smaller by about one third for the sphere, so a part of it is
numerical, and does not decrease for the two boxes.

**Cost.** For a sphere or a rounded box of about 30 points in 100 x 100 x 100 points, an iteration takes about 30 % longer than without obstacle without viscosity (26 to 34 %), and about 40 % longer
with it (31 to 44 %), on 1 or 4 cores. The same obstacles, fixed, take 10 to 13 % and 17 to 28 %.


Choice of the method
====================

- **Forcing**: the wall is replaced by a force spread over a few cells [1]_. Simple and robust, but the wall is blurred, whereas its position sets the
  phase of the reflected wave. Not tested here.
- **Image points**: a ghost point inside the object receives the value found at its mirror image in the fluid [2]_ [3]_.
- **Reconstruction from the fluid (ROD)**: a polynomial fitted to the neighbouring fluid points, and constrained by the wall condition, is evaluated at the
  ghost points [4]_. High order ghost points obtained from polynomials have also been used for the scattering of sound by fixed objects [5]_ [14]_.
- **ROD with weights, characteristics**: the thesis of C. Bocquet [6]_ adapts ROD to moving walls, with weights which make the change of status of a
  point progressive, and combines it with characteristic boundary conditions. It is validated with a 7-point scheme [7]_, in one dimension, then in two dimensions for a flat
  wall parallel to the grid. Part of this work is published in [13]_; the thesis is the reference where they differ.

The method retained is **ROD of order 2 in two dimensions**, with two layers of ghost points.


Description
===========

Let :math:`\mathbf{g}` be a ghost point, :math:`\mathbf{b}` its projection on the wall, :math:`\mathbf{n}` the normal at :math:`\mathbf{b}` and
:math:`\boldsymbol{\tau}` the tangent. With :math:`\xi = (\mathbf{x} - \mathbf{b}) \cdot \mathbf{n}` and
:math:`\eta = (\mathbf{x} - \mathbf{b}) \cdot \boldsymbol{\tau}`, each variable is represented by

.. math::

   \phi(\xi, \eta) = \sum_{k + l \le 2} a_{kl}\, \xi^k \eta^l

whose 6 coefficients minimize the squared distance to the values of the 14 fluid points closest to :math:`\mathbf{b}`, under one constraint per variable, as
in [4]_:

.. math::

   u_n = 0 \;\Rightarrow\; a_{00} = 0, \qquad
   \frac{\partial p}{\partial n} = \frac{\partial \rho}{\partial n} = 0 \;\Rightarrow\; a_{10} = 0, \qquad
   u_\tau \; \text{free}

The slope of the pressure results from the momentum equation at a fixed rigid wall. It is exact for small amplitudes; a flow along a curved wall would add
:math:`\rho u_\tau^2 \kappa`, :math:`\kappa` being the curvature. That of the density assumes that no heat is exchanged with the wall.

The value at :math:`\mathbf{g}` is a fixed combination of the values of the fluid points: the weights are computed once if the wall does not move. The ghost
points are filled after each stage of the Runge-Kutta algorithm, and after the filter.

Three details are essential for the stability, which depends on the scheme and on the boundary condition together [8]_ [9]_:

- **Narrower schemes close to the wall.** The 11-point scheme [10]_ and filter [11]_ of nsfds3 need 5 ghost points. Close to the wall, they are replaced by
  narrower centered ones, so that 2 are enough. With 5 ghost points, all the variants tested diverge around a cylinder.
- **Enough fluid points.** With 9 points most cases diverge, and one out of 16 with 10 points. From 12 to 18 points, none does. The one-dimensional
  reconstruction of order 4 has no stable equivalent among the two-dimensional variants tested.
- **Points almost on the wall.** A fluid point closer than 0.2 cell to the wall is also filled by the polynomial. The change is abrupt: in one dimension, the
  progressive weights tested instead were less stable with the schemes of nsfds3. The same distance appears in [6]_: without weights, the error grows when
  the wall is at less than 20 % of a cell from a point.


Results in one dimension
========================

Reflection of a pulse by a wall, for the worst position of the wall between two points, and wall crossing 14 cells, compared to the exact non linear solution
of a piston. Order 4 is used here, with 5 ghost points and the schemes and filter of nsfds3.

.. list-table::
   :header-rows: 1

   * - Method
     - Reflection, pulse of half width 8 points
     - Half width 4 points
     - Moving wall, largest error
   * - Image points
     - 3.6 %
     - 12 %
     - 1.7 to 2.8 %
   * - ROD, order 4
     - 0.08 %
     - 2.8 %
     - 0.01 %
   * - Wall midway between two points (exact symmetry)
     - 0.017 %
     - 0.08 %
     -

The selective filter is necessary: without it, ROD is unstable for about half of the positions. With it, a very slow growth remains (at most 7.5e-5 per time
step) when the wall is at 0.1 to 0.2 cell from a point.


Fixed cylinder in two dimensions
================================

Harmonic source close to a rigid cylinder of radius :math:`0.75\,\lambda`, compared to the exact solution, a series of Bessel and Hankel functions [12]_. The
error is that of the scattered field, in quadratic mean. The last column is the error of the calculation without cylinder, relative to the direct field: it
gives the level reached by the scheme and the absorbing zones alone.

.. list-table::
   :header-rows: 1

   * - Points per wavelength
     - Image points, order 2
     - ROD, order 2
     - Without cylinder
   * - 11
     - 20.9 %
     - 8.7 %
     - 0.96 %
   * - 22
     - 6.1 %
     - 1.4 %
     - 0.08 %
   * - 33
     - 2.3 %
     - 0.36 %
     - 0.09 %
   * - 44
     - 1.9 %
     - 0.17 %
     - 0.14 %

The image points are used with a single layer, the only configuration found stable around a cylinder. Their values come from two close settings (at 33 points
per wavelength, points almost on the wall are kept). The error of ROD is divided by 8 when the step of the grid is halved, from 22 to 44 points.

**Stability**: a small noise around 24 cylinders of random position and radius (8 to 13 points), during 16,000 time steps, shows no divergence with 14, 16 or
18 fluid points. Neither does a flat wall parallel to the grid, at 45° or at 27°.


Moving cylinder in two dimensions
=================================

The velocity :math:`\mathbf{V}` and the acceleration :math:`\mathbf{A}` of the object are imposed, and the weights are computed again at each stage of the
Runge-Kutta algorithm, for the position at this instant (**nsfds3** now computes them at the beginning and at the end of the time step only: errors are the same). The conditions at the wall become

.. math::

   u_n = \mathbf{V} \cdot \mathbf{n}, \qquad
   \frac{\partial p}{\partial n} = \rho \left( \frac{(u_\tau - V_\tau)^2}{R} - \mathbf{A} \cdot \mathbf{n} \right), \qquad
   \frac{\partial \rho}{\partial n} = \frac{1}{c^2} \frac{\partial p}{\partial n}

:math:`R` being the radius of the cylinder. A point uncovered by the object is filled by the polynomial until the end of the time step, then joins the fluid.

- **Object and fluid moving together**, up to 30 cells: a uniform flow is kept to rounding error (2e-15). A pulse scattered by the cylinder differs by 1.6 to
  1.7 % from the calculation at rest, of which 1.3 % already exist without cylinder.
- **Oscillating cylinder**, radius of 0.2 wavelength, compared to the sound radiated in the linear approximation [12]_: 0.3 % of difference for very small
  oscillations.
- **Large oscillations** (Mach number 0.19): the difference at the frequency of the motion rises to 2.2 to 2.4 %, the same with 50 and 100 points per
  wavelength, and is proportional to the square of the amplitude. It comes from the non linear effects, absent from the exact solution. The instantaneous
  pressure, second harmonic included (17 % of the first), differs by 0.8 % with 40 points per wavelength and 0.14 % with 80 from a calculation with 160.
- **Duration**: 40 periods (4,000 time steps) with a wall crossing 3 cells back and forth, without divergence.


Conservation of mass and energy
===============================

Ghost points do not cancel exactly the flux through the wall. In a closed domain, the mean density and pressure then drift, mostly when the wall moves. Errors
of mass conservation at moving immersed walls are also a known source of spurious pressure [15]_.

The leak is measured at each time step in a box around the object, 8 cells larger than its radius, then given back to the fluid. For the mass:

.. math::

   \varepsilon^{n+1} = \varepsilon^n + \left[ \sum_{i} w_i (\rho_i - \rho_0) \right]_n^{n+1} + \Phi

:math:`w_i` is the part of the cell :math:`i` occupied by the fluid, and :math:`\Phi` the mass which leaves the box, known exactly: the centered scheme and the
filter are sums of differences, of which only the terms close to the faces remain. The same balance is written for the energy, with in addition the work of the
moving wall, :math:`\oint p\, \mathbf{V} \cdot \mathbf{n}\, dl`. At each time step, the fraction :math:`g` of :math:`\varepsilon` is removed from
:math:`\rho` and :math:`\rho E`, with a smooth weight, up to 8 cells from the wall. This correction was designed for this study.

Closed domain, wave of amplitude :math:`10^{-3}` and cylinder oscillating by 2.3 cells (Mach number 0.09), whose sound is about 10 times stronger than the wave.
Change of the mean density after 8,000 time steps, relative to the amplitude of the wave, for two positions of the cylinder:

.. list-table::
   :header-rows: 1

   * - Without correction
     - :math:`g` = 0.002
     - :math:`g` = 0.02
   * - 0.67 to 1.1, regular growth
     - 0.04 to 0.09
     - 0.006 to 0.01

After 24,000 time steps, the drift reaches 2.1 to 3.9 without correction. With :math:`g` = 0.1, the value recommended, it stays below 0.003 and does not
grow. The mean energy then increases slowly, by 0.4 at the end: this is the work of the wall, turned into heat in a closed domain. This increase has not been
compared to an independent calculation.

With a fixed cylinder and a regular wave, the drift is only :math:`10^{-4}`, with or without correction. The accuracy is not degraded: the errors given above for
the fixed cylinder change by 0.01 % at most, and those of the pressure around the moving cylinder too.


Other shapes and corners
========================

The contour is a closed curve or a polygon, with sharp or rounded corners. It can move and turn: the velocity and the acceleration of the wall are those of a
rigid body, and the slope of the pressure receives the Coriolis term :math:`2 \rho\, \omega\, (u_\tau - V_\tau)`. At a sharp inner corner, the whole velocity is
zero.

The fit uses **18 fluid points** here instead of 14. With 14, a noise grows in 2 positions out of 8 for a triangle with sharp corners and in 3 out of 8 for an L
whose corners are rounded. With 18, it grows in none of the 40 other cases tested (5 shapes, 4,000 time steps).

**Fixed shapes**, with the separate program of the study (see `Accuracy and cost`_ for nsfds3). Scattered field compared to an independent calculation by boundary elements, itself checked on the circle (0.05 % or less). The size is
that of the cylinder above.

.. list-table::
   :header-rows: 1

   * - Points per wavelength
     - 11
     - 22
     - 44
   * - Circle
     - 12.0 %
     - 1.9 %
     - 0.22 %
   * - Ellipse at 25°
     - 10.4 %
     - 2.1 %
     - 0.42 %
   * - Smooth shape with 3 lobes
     - 10.0 %
     - 1.8 %
     - 0.33 %
   * - Square at 25°, corners rounded (0.14 wavelength)
     - 13.8 %
     - 3.2 %
     - 0.56 %
   * - Square at 25°, sharp corners
     - 15.6 %
     - 8.0 %
     - 3.1 %
   * - Triangle, sharp corners
     - 24.0 %
     - 8.5 %
     - 3.6 %
   * - L at 25°, sharp corners
     - 18.2 %
     - 6.9 %
     - 5.8 %

Sharp corners are stable but reduce the accuracy: the velocity is infinite there without viscosity, which a polynomial cannot represent.

**Turning shapes.** Sound radiated by small oscillations around the centre, compared to the boundary elements:

- ellipse: 4.0 % with 40 points per wavelength, 1.3 % with 80;
- square with rounded corners (radius of 0.075 to 0.125 wavelength): 9 to 12 % with 40 points, 2.4 to 3.2 % with 80;
- square with sharp corners: 88 % with 40 points, 38 % with 80. **Sharp corners must not be used on an object which turns**: round them.

A disc on a circular path gives the same field, to 0.06 %, whether described by a translation or by a rotation around a remote centre. Weak short waves remain
around a turning object with flat faces, probably when a whole row of points changes status at once, as a face becomes parallel to the grid.


Limits
======

- **The motion is imposed**: the forces of the fluid do not move the object.
- **Mass and energy are conserved on average only**: a small error remains at each instant. No condition is imposed on the momentum given to the object.
- The box of the balance must not contain a source, an absorbing zone or another object.
- **Three dimensions**: obstacles are fixed.
- **Not tested yet**: thin objects, strong waves around a curved wall.
- **Thickness**: two layers of ghost points are needed inside the object along each direction of the grid.


References
==========

.. [1] C. S. Peskin, "The immersed boundary method", Acta Numerica, Volume 11, 2002, Pages 479-517.
   `doi:10.1017/S0962492902000077 <https://doi.org/10.1017/S0962492902000077>`__

.. [2] R. Mittal, G. Iaccarino, "Immersed boundary methods", Annual Review of Fluid Mechanics, Volume 37, 2005, Pages 239-261.
   `doi:10.1146/annurev.fluid.37.061903.175743 <https://doi.org/10.1146/annurev.fluid.37.061903.175743>`__

.. [3] R. Ghias, R. Mittal, H. Dong, "A sharp interface immersed boundary method for compressible viscous flows", Journal of Computational Physics,
   Volume 225, 2007, Pages 528-553. `doi:10.1016/j.jcp.2006.12.007 <https://doi.org/10.1016/j.jcp.2006.12.007>`__

.. [4] J. Fernández-Fidalgo, S. Clain, L. Ramírez, I. Colominas, X. Nogueira, "Very high-order method on immersed curved domains for finite difference
   schemes with regular Cartesian grids", Computer Methods in Applied Mechanics and Engineering, Volume 360, 2020, 112782.
   `doi:10.1016/j.cma.2019.112782 <https://doi.org/10.1016/j.cma.2019.112782>`__

.. [5] J. H. Seo, R. Mittal, "A high-order immersed boundary method for acoustic wave scattering and low-Mach number flow-induced sound in complex
   geometries", Journal of Computational Physics, Volume 230, Issue 4, 2011, Pages 1000-1019.
   `doi:10.1016/j.jcp.2010.10.017 <https://doi.org/10.1016/j.jcp.2010.10.017>`__

.. [6] C. Bocquet, "Résolution numérique des équations de l'acoustique dans un domaine contenant des frontières mobiles", PhD thesis,
   Le Mans Université, 2024.

.. [7] C. K. W. Tam, J. C. Webb, "Dispersion-relation-preserving finite difference schemes for computational acoustics", Journal of Computational Physics,
   Volume 107, 1993, Pages 262-281. `doi:10.1006/jcph.1993.1142 <https://doi.org/10.1006/jcph.1993.1142>`__

.. [8] H.-O. Kreiss, "Initial boundary value problems for hyperbolic systems", Communications on Pure and Applied Mathematics, Volume 23, Issue 3, 1970.
   `doi:10.1002/cpa.3160230304 <https://doi.org/10.1002/cpa.3160230304>`__

.. [9] B. Gustafsson, H.-O. Kreiss, A. Sundström, "Stability theory of difference approximations for mixed initial boundary value problems. II",
   Mathematics of Computation, Volume 26, 1972, Pages 649-686.
   `doi:10.1090/S0025-5718-1972-0341888-3 <https://doi.org/10.1090/S0025-5718-1972-0341888-3>`__

.. [10] C. Bogey, C. Bailly, "A family of low dispersive and low dissipative explicit schemes for flow and noise computations", Journal of Computational
   Physics, Volume 194, Issue 1, 2004, Pages 194-214. `doi:10.1016/j.jcp.2003.09.003 <https://doi.org/10.1016/j.jcp.2003.09.003>`__

.. [11] C. Bogey, N. de Cacqueray, C. Bailly, "A shock-capturing methodology based on adaptative spatial filtering for high-order non-linear
   computations", Journal of Computational Physics, Volume 228, Issue 5, 2009, Pages 1447-1465.
   `doi:10.1016/j.jcp.2008.10.042 <https://doi.org/10.1016/j.jcp.2008.10.042>`__

.. [12] P. M. Morse, K. U. Ingard, "Theoretical acoustics", McGraw-Hill, 1968.

.. [13] C. Bocquet, C. Desjouy, G. Gabard, "A high-order immersed moving boundary method using ghost points and characteristics for acoustics", Journal of
   Theoretical and Computational Acoustics, Volume 32, Issue 2, 2024, 2330001.
   `doi:10.1142/S2591728523300015 <https://doi.org/10.1142/S2591728523300015>`__

.. [14] A. Ouattara, D. Marx, C. Prax, V. Fortuné, M. Diaz, P. Jordan, "High-order immersed boundary method for subsonic aeroacoustics and compressible
   Navier-Stokes equations", preprint, 2026. `arXiv:2609.24729 <https://arxiv.org/abs/2609.24729>`__

.. [15] J. H. Seo, R. Mittal, "A sharp-interface immersed boundary method with improved mass conservation and reduced spurious pressure oscillations",
   Journal of Computational Physics, Volume 230, 2011, Pages 7347-7363. `PMC3156558 <https://pmc.ncbi.nlm.nih.gov/articles/PMC3156558>`__
