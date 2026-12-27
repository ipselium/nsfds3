==================
Configuration file
==================

Introduction
============

**nsfds3** usually uses a configuration file to setup all simulation parameters. 
This file can contain the following entries.

::

   [general]
   version = 0.1.0
   quiet = True|False                # Quiet mode (warnings about stability are still displayed)
   mp = True|False                   # Use several threads (True by default)

   [files]
   directory = data/                 # Path to data file (relative to the configuration file). Created if needed
   name = tmp                        # Data filename
   overwrite = True|False            # Overwrite existing data without asking (see also `resume`)

   [thermophysic]
   medium = air|water                # Fluid. See below for water
   norm = True|False                 # Normalize density by rho0 and velocities by c0
   relaxation = True|False           # Molecular relaxation of oxygen and nitrogen (False by default). See below
   humidity = 50                     # Relative humidity [%], only used by the relaxation
   rho0 = 1.2                        # Density of fluid (kg/m3)
   t0 = 20.0                         # Ambiant temperature (°C)
   gamma = 1.4                       # Heat capacity ratio

   [geometry]
   free = True|False                 # Free memory (ComputationDomain intermediate vars)
   file = None|path                  # Path to .py file (for name/curvname and other functions)
   name = None|func_name             # Function name for geometry
   kwargs = None|{}                  # Keyword arguments of the geometry function
   obstacles = None|[...]            # Obstacles: (origin, size), ...
   immersed = None|[...]             # Obstacles that do not follow the grid : {'circle': 0.3, 'center': (1, 1)}, ...
   force = True|False                # Force grid building
   curvname = None|func_name         # Function name for curvilinear coordinates
   bc = AWPP                         # Boundary conditions. Must be a mix of AWP
   shape = (100, 80)                 # Grid points. Can be 2 or 3 elements tuple
   origin = None|(10, 10)            # Origin of the grid. Can be 2 or 3 elements tuple
   steps = None|(1, 1)               # spatial steps. Can be 2 or 3 elements tuple
   flat = None|(ax, idx)             # Make flat a 3d geometry along ax at idx location
   bz grid points = 20               # Number of points of the buffer zone (BZ)
   bz filter order = 3               # Order of the filtering in the BZ
   bz stretch order = 3              # Order of the grid stretching in the BZ
   bz stretch factor = 2             # Factor of the grid stretching in the BZ
   stretch = None|{'top': (100, 0.02)}  # Steps that grow by 2 % from this index to this side (cartesian grids)

   [probes]
   variables = ()                    # Not used yet: probes record the pressure
   locations = ()                    # Probe locations. Must be tuple of tuples

   [averages]
   frequency = 0                     # Frequency of the waves [Hz]: compute time averages (0: no average)
   periods = 1                       # Number of periods of each average
   start = 0                         # Iteration from which averages are computed

   [sources]
   on = True                         # Whether or not to setup the sources. One value for all, or one for each: (True, False)
   origin = ((50, 40), )             # Origins of the sources (tuple of tuples)
   S0 = (1e4, )                      # Amplitudes of the sources
   Bx = (5, )                        # Widths [m] of the sources following x (also By and Bz: 0.1 m if they are not given)
   kx = (2, )                        # Orders of the sources following x (also ky, kz, and k)
   R = (0, )                         # Radius [m] of the sources (annular sources)
   evolution = ()                    # Time evolution of the sources (initial pulses if not provided). None for an initial pulse: (None, 1000)

   [flow]
   velocity = None|(10, 0)           # Uniform flow (m/s): initial velocity, and incoming flow
   acceleration = None|(10, 0)       # Driving force per unit of mass (m/s2)
   acceleration frequency = 0        # Frequency of the driving force (Hz). Constant if 0
   walls = None|{'back': (10, 0)}    # Velocity of the moving walls (m/s)
   walls frequency = 0               # Frequency of the moving walls (Hz). Constant if 0
   initial = None|func_name          # Function that returns the initial velocities and pressure

   [jet]
   velocity = 0                      # Velocity of the jet on its axis (m/s). No jet if 0
   radius = 0                        # Radius, or half of its height in 2d (m)
   center = None|(50, )              # Indices of its axis along y (and z). Middle of the domain by default
   thickness = None                  # Momentum thickness of the shear layers (m). A twentieth of the radius by default
   temperature = None                # Temperature (degree Celsius). t0 by default
   pressure = 1                      # Static pressure, divided by p0
   excitation = 0.02                 # Strength of the vortices added to the shear layers

   [atmosphere]
   gravity = 0                       # Acceleration of gravity (m/s2)
   celerity = None|'file.dat'|((0, 340), (10000, 300))  # Speed of sound (m/s) for each altitude (m)
   wind = None|'file.dat'|((0, 0), (10000, 20))  # Wind along x (m/s) for each altitude (m)
   crosswind = None|'file.dat'|((0, 0), (10000, 5))  # Wind along y, only in 3d
   mass source = True|False          # Sources with a time evolution bring mass and energy (True), or only heat (False)
   shock strength = 0.25             # Largest strength of the shock capture
   window velocity = 0               # Velocity of the domain, that follows the wave along x (m/s)
   window start = 0                  # Time from which the domain moves (s)

   [impedance]
   left = None|{'resistance': 400.}  # Material of the left side (also right, front, back, bottom, top)
   obstacles = None|{'resistivity': 1e4, 'thickness': 0.05}  # Material of the obstacles, or one material for each: [None, {...}]
                                     # Or one for each face: {'left': {...}, 'back': {...}}

   [solver]
   resume = True|False               # Whether or not to resume a computation
   timings = True|False              # Display timing detail
   nan_check = True|False            # Stop the simulation if it diverges (True by default)
   nt = 500                          # Number of time iterations
   ns = 10                           # Field saving frequency. The last iteration is always saved
   cfl = 0.5                         # Courant–Friedrichs–Lewy number
   save fields = True|False          # Whether or not to save fields
   save pressure = True|False        # Whether or not to save pressure
   viscous fluxes = True|False       # Compute viscous fluxes (without them, fluid slips along the walls)
   isothermal walls = True|False     # Walls at temperature t0 (adiabatic by default). Needs viscous fluxes
   wall losses = True|False          # Model of the boundary layers (False by default). Needs viscous fluxes = False
   vorticity = True|False            # Compute vorticity
   shock capture = True|False        # Shock capture procedure
   les = True|False                  # Large eddy simulation, by the selective filter (False by default)
   selective filter = True|False     # Selective filter
   selective filter n-strength = 0.4 # Strength of the filter
   selective filter 0-strength = 0.1 # Strength on the nearest point from a wall
   selective filter low-dissipation = True|False # Alternative filter close to the walls (False by default)

   [graphics]
   figures = True|False               # Activate figures
   probes = True|False                # Show probes in maps
   bz = True|False                    # Show PML in maps
   bc = True|False                    # Show bc profiles
   fps = 24                           # Framerate for movies

Sections and options that do not exist are refused, so that a typing error does not give another simulation.

About *[thermophysic]* section
==============================

Water
^^^^^

By default, the fluid is air. With `medium = water`, it is pure water, which follows the equation of Tait::

   [thermophysic]
   medium = water
   t0 = 20

The default values of `rho0` and `gamma` are then 998.2 kg/m3 and 7.15 (exponent of the equation of Tait). The celerity
of sound (1482 m/s at 20°C), the viscosity and the attenuation of sound are those of water at the temperature `t0`,
between 0 and 100°C.

- The static pressure of the simulation is about 3000 bar, and not that of the atmosphere: it is a constant of the
  equation of Tait. Only the acoustic pressure, which is displayed by **nsfds3**, has a meaning.
- Because of this static pressure, rounding errors are about 0.01 Pa. Use sources of at least 100 Pa: results are
  proportional to the amplitude as long as it remains well below 1e7 Pa.
- Temperature is not that of water: `isothermal walls` is not available.
- Cavitation is not described. Real water may cavitate if the acoustic pressure is below -1 bar.
- Walls and obstacles are perfectly rigid. In water, this is far from true for most materials.

With `relaxation = True`, a part of the energy goes to the vibration of the molecules of oxygen and nitrogen, with a delay that depends on
humidity. This is the main cause of the attenuation of sound outdoors, over long distances. The attenuation is that of the
standard ISO 9613-1 within 1 %, from 0 to 40 degrees::

   [thermophysic]
   relaxation = True
   humidity = 30

- The static pressure of the standard is that of the simulation, which depends on `rho0` and `t0`.
- The classical absorption is not included: it is computed by `viscous fluxes = True`, without the part due to the rotation of the molecules.
- Below the relaxation frequencies, sound is slower than `c0` by about 0.1 m/s.
- The vibration does not follow the flow: the option is refused with a uniform flow, and is not suited to fast ones. It is not available in water.

About *[averages]* section
==========================

Averages over a whole number of periods are computed during the simulation, without saving all the fields: acoustic streaming, mean flow, or sound level::

   [averages]
   frequency = 1000.
   periods = 5
   start = 20000

Each average follows the previous one, until the end of the simulation. The wave and its first harmonics are exactly removed, even if a period is not a whole
number of iterations. Averages are saved with the last iteration `n` they use: `mean_p_it<n>`, `mean_prms_it<n>` (effective value of the
pressure), `mean_vx_it<n>`, `mean_r_it<n>`, `mean_ru_it<n>`... To read them:

.. code-block:: python

    from nsfds3.utils import Hdf5Wrapper

    with Hdf5Wrapper('results.hdf5') as data:
        iterations, vx = data.averages('vx')     # Last average. Or: data.averages('vx', iterations[0])

`vx` is the mean velocity at a given point (Euler). The velocity of the mass transport is `ru / r`. On curvilinear grids, these are the
components along the physical axes.

About *[jet]* section
=====================

A jet enters by the left side of the domain and leaves by the right one, which must both be absorbing zones (`bc = AAAA` for example)::

   [jet]
   velocity = 170.
   radius = 5e-4

   [solver]
   les = True
   cfl = 0.4

- The momentum thickness of the shear layers must be at least half a step of the grid.
- In 3d, the jet is round. With `plane = True`, it is plane and does not depend on :math:`z`: use periodic boundaries along :math:`z` (`bc = AAAAPP`).
- `pressure` different from 1 gives the shock cells of a jet that is not perfectly expanded. Keep `shock capture = True` for supersonic jets, and disable it for
  subsonic ones: it would damp the vortices.
- The jet crosses the whole domain from the first iteration. The first vortices must leave before the flow is studied.
- It is available in air, on cartesian grids, without molecular relaxation. It requires a version of **libfds** more recent than 1.2.1.

About *les*
===========

`les = True` changes the default values of `selective filter n-strength` (0.99 instead of 0.4) and `selective filter low-dissipation` (True). If they are written in the
file, these values are used. The dissipation by the viscosity and by the filter, saved every `ns` iterations, tells whether the grid is fine enough:

.. code-block:: python

    from nsfds3.utils import Hdf5Wrapper

    with Hdf5Wrapper('results.hdf5') as data:
        budget = data.dissipation()
    part = budget['filter'] / (budget['viscosity'] + budget['filter'] + budget['capture'])

See :doc:`physical_models`.

About *[atmosphere]* section
============================

Propagation over long distances in a stratified and moving atmosphere, at rest or not, up to the thermosphere. The altitude is the last axis of the grid (:math:`y` in 2d,
:math:`z` in 3d), and the ground is at the altitude 0::

   [geometry]
   shape = (476, 99, 283)
   steps = (600., 600., 600.)
   origin = (80, 0, 0)
   bc = AAWAWA
   stretch = {'back': (5, 0.024), 'top': (208, 0.02)}

   [atmosphere]
   gravity = 9.81
   celerity = 'celerity.dat'
   wind = 'wind.dat'
   window velocity = 340.
   window start = 560.

- `celerity`, `wind` and `crosswind` are given for some altitudes: a cubic spline goes through them, and they are constant beyond. They are written in the configuration file, or in a
  text file with one line for each altitude. A third column can give the second derivative of the spline.
- The density and the pressure come from the hydrostatic balance. The pressure at the ground is that of `rho0` and `t0`: `rho0 * R * t0` (in Kelvin).
- The upper side must be an absorbing zone (`A`). Gravity goes from `g` to `-g` in this zone, and the waves no longer grow with the altitude.
- The ground is a wall `W`. The fluid slips along it: the boundary layers, much thinner than the grid, are not described.
- A side wall is a plane of symmetry: without crosswind, half of the domain is enough in 3d (`W` on the `front` side above).
- With `window velocity`, the domain moves along x, by blocks of 8 points. The sources must have stopped before `window start`. The locations of the probes are given in the initial
  grid, and can be beyond it. They record 0 while they are out of the domain.
- `cfl` is defined with the celerity at `t0`. The waves are faster in the thermosphere, and its viscosity is very large: `cfl = 0.35` is fine up to 140 km. A warning is given otherwise.
- The files contain the acoustic pressure, and its static part (`static_p`, `static_r`, `static_c`, `static_wind`, `static_z`). The view `phi` is the pressure divided by the square root of
  the density. It compensates for the growth of the waves with the altitude::

   nsfds3 make movie phi -c atmosphere.conf

- It is available in air, on cartesian grids without obstacles: there is no topography. It can't be used with `norm`, `relaxation`, `[flow]`, `[jet]`, `[impedance]`, nor `wall losses`.
  It requires a version of **libfds** more recent than 1.2.1.

The equations are given in :doc:`physical_models`, and there is an example in :doc:`acoustics_examples`.

About *[flow]* section
======================

By default, the fluid is at rest. All velocities have 2 values in 2d, and 3 in 3d.

- `velocity` is the velocity of a uniform flow. It is the initial velocity everywhere, and the absorbing zones (`A`) keep
  it: the fluid enters on one side and leaves on the other. Obstacles stop the fluid suddenly at the first iteration,
  which creates an acoustic wave. It must leave the domain before the flow is studied. Needs **libfds** > 1.2.1.
- `acceleration` is a driving force, equivalent to a pressure gradient of `- rho0 * acceleration`. With
  `acceleration frequency`, it follows a cosine.
- `walls` gives the velocity of the walls (`W`) of the domain that move along themselves: `left` and `right` (x), `front` and
  `back` (y), `bottom` and `top` (z). With `walls frequency`, it follows a cosine. Viscous fluxes are needed. The edges
  shared with other walls do not move. Curvilinear grids are not supported.
- `initial` is the name of a python function of the `file` given in *[geometry]*. It takes the configuration and the
  grid, and returns the initial velocities and acoustic pressure. For example::

    import numpy as np

    def shear_layer(cfg, msh):
        x, y = msh.paxis
        return 30 * np.tanh((y - y.mean()) / 0.01), 0, 0      # vx, vy, p

Here is the flow between two plates, the upper one moving at 10 m/s::

   [geometry]
   bc = PPWW
   shape = (16, 41)
   steps = (2e-6, 2e-6)

   [flow]
   walls = {'back': (10, 0)}

See :doc:`classical_flows` for other examples.

About *[geometry]* section
==========================

Grid
^^^^

The geometrical parameters `shape`, `origin`, `steps` must have the 
same size if provided. The parameter `bc` represents the boundary conditions of 
the computational domain. Each boundary can be set to rigid wall (`W`), 
absorbing buffer zone (`A`), or periodic condition (`P`). 
They are declared in the following order:: 

	left right front back [bottom top]

and must therefore have a length that is twice the dimension of the geometry 
(4 boundary conditions in 2d and 6 in 3d). If a periodic condition is specified 
on a side, it **must also be specified** on the opposite side.

Instead of these parameters, one can give the size of the domain in meters and the highest frequency of the waves::

   [geometry]
   bc = AWWW
   size = 4., 2.                     # Useful size in meters, without the absorbing zones
   frequency = 1000                  # Highest frequency [Hz]
   points per wavelength = 20        # Default value

   [sources]
   positions = ((0.5, 1.), )         # Instead of `origin`, in meters

   [probes]
   positions = ((3., 1.), )          # Instead of `locations`

   [solver]
   duration = 0.02                   # Instead of `nt`, in seconds

The steps are the same along all axes. The absorbing zones are added around the domain, and the point (0, 0) is its bottom left corner. The first dimension is exactly that of
`size`, the other ones are rounded to one step. `steps` can be given instead of `frequency`. `positions` and `duration` are also available without `size`.

At least 11 points, walls included, are required between two obstacles, or between an obstacle
and a boundary. An error is raised otherwise.

For instance, for a 2d geometry, one can write::

   [geometry]
   bc = AWWW
   shape = 512, 256
   origin = 80, 80
   steps = 1e-2, 2e-2

and for a 3d geometry::

   [geometry]
   bc = AWWWPP
   shape = 512, 256, 96
   origin = 80, 80, 50
   steps = 1e-2, 2e-2, 3e-2

Buffer zones
^^^^^^^^^^^^

The buffer zone parameters, i.e.::

   bz grid points = 20
   bz filter order = 3
   bz stretch order = 3
   bz stretch factor = 2

are used only when an absorbing condition (`A`) is specified. The grid is then 
stretched over `bz grid points` points by a factor `bz stretch factor` on each 
side where an absorbing condition is specified. All buffer zones in a simulation 
have the same parameters.

.. note::
   The PMLs available under **nsfds2** are replaced by buffer zones (which seem 
   to be more efficient) under **nsfds3**. PMLs could potentially reappear in 
   future **nsfds3** releases.

Obstacles
^^^^^^^^^

Rigid obstacles can be described directly in the configuration file, by the location of their first point and their
size, both in grid points::

   [geometry]
   shape = 256, 128
   obstacles = [
       ((60, 40), (20, 30)),
       ((120, 0), (10, 50)),
       ]

In 3d, `origin` and `size` have 3 values. The lines following `obstacles` must be indented. These obstacles are added to those
of the function `name` described below, if any. Wall sources need a python function.

Curved or inclined obstacles
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Rigid obstacles do not have to follow the grid. They are described in meters, from the point `origin` of the grid::

   [geometry]
   immersed = [
       {'circle': 0.3, 'center': (1.45, 1.95)},
       {'ellipse': (0.55, 0.13), 'center': (1.65, 0.65), 'angle': -25},
       ]

`polygon` and `curve` are also available. In 3d, the shapes are `sphere`, `ellipsoid`, `box`, `torus`, and the previous ones with a `height`: `{'sphere': 0.1, 'center': (0.5, 0.5, 0.5)}`. Obstacles can move, with the key `motion`: `{'circle': 0.3, 'motion': {'velocity': (0., 30.), 'start': 0.01}}` in 2d. The page :doc:`immersed_walls` describes the options, the conditions to satisfy, the method, and its accuracy.

Custom obstacles and transformations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

To customize the geometry, one can provide a set of custom obstacles to the 
:py:class:`nsfds3.cpgrid.CartesianGrid` or 
:py:class:`nsfds3.cpgrid.CurvilinearGrid` constructors. This can 
be done directly in the configuration file by providing a `file` containing a 
python function called `name` that setup a custom geometry. In the same way, 
a curvilinear transformation can be provided to the solver by setting up a 
python function `curvname`::

   [geometry]
   file = path_to_my_file/my_file.py
   name = squares
   curvname = mountain

The parameter `file` specifies the path to a python file that can contain 
function (or class) definitions. The solver will then search this file for 
`name` and/or `curvname` attributes and use them for the simulation. If these 
attributes are not found in the specified `file`, **nsfds3** will search for 
them in :py:class:`nsfds3.cpgrid.TestCases`. If no attributes are found, they 
will be automatically set to `None`.

The `name` function must take the `shape` of the grid as input argument and 
return a list of :py:class:`nsfds3.cpgrid.Obstacle` objects. For example::
	
    from nsfds3.cpgrid import Obstacle

    def squares(shape):
        """Obstacle arrangement example."""
        obs1 = Obstacle(origin=(10, 10), size=(15, 15), env=shape, bc='WWWW')
        obs2 = Obstacle(origin=(80, 70), size=(20, 20), env=shape, bc='WWWW')
        return [obs1, obs2, ]


In the same way, a curvilinear transformation can be provided to the solver by 
providing a python function `curvname` that must takes as input arguments the 
numerical axes `(xn, yn[, zn])` and returns the transformed axes 
`(xp, yp[, zp])`. For example::

    import numpy as np

    def mountain(x, y):
        """Curvilinear function example."""
        xs = np.linspace(-np.pi, np.pi, x.shape[0])
        s = np.sin(xs / 0.1)
        profile = np.zeros_like(x)
        for i in range(x.shape[1]):
            profile[:, i] = (2 / (i / 50 + 1)) * (s - xs**2)
        return x.copy(), y + profile

About *walls*
=============

The behaviour of the fluid at the walls (`W`) depends on `viscous fluxes`:

- with `viscous fluxes = False`, the fluid slips along the walls: only the velocity normal to the
  wall is cancelled. A plane wave propagates in a duct without loss.
- with `viscous fluxes = True`, the fluid sticks to the walls: the whole velocity is cancelled.
  The walls are adiabatic by default: no heat flows through them. With `isothermal walls = True`, their
  temperature is `t0`.

With viscous fluxes, the grid must be fine enough to describe the boundary layers, whose thickness is
`sqrt(nu / (pi * f))` at the frequency `f`: 0.07 mm at 1 kHz in air. Otherwise, the waves are damped too much along
the walls. With 3 steps in this thickness, the attenuation in a duct is within 7 % of the theory. A warning is displayed
if the thickness is smaller than the first step near the walls at all the frequencies of the simulation. If
these losses don't matter, use `viscous fluxes = False`.

If they matter but the grid is too coarse, use `viscous fluxes = False` with `wall losses = True`. The fluid slips along the walls, and
the boundary layers are replaced by the small flow that they push through the wall, normal to it:

.. math::

   v = \sqrt{\nu}\, \partial_t^{-1/2} (\nabla_t \cdot \mathbf{u}) - \frac{\gamma - 1}{\rho_0 c_0^2} \sqrt{\kappa}\, \partial_t^{1/2} p

where :math:`\nabla_t \cdot \mathbf{u}` is the divergence of the velocity along the wall, and :math:`\nu` and :math:`\kappa` are the viscous and
thermal diffusivities. The derivatives of order 1/2 are computed by 16 variables at each point of the walls. In a duct, the attenuation and the velocity of
a plane wave are those of Kirchhoff's theory within 0.1 % with 40 points per wavelength, and 1 % with 20 points, even if
the grid step is 15 times larger than the boundary layers.

- Boundary layers must be thinner than the ducts, and than the obstacles.
- The temperature of the walls does not change. In water, only viscous losses are taken into account.
- The model is linear: it doesn't describe acoustic streaming, which is created inside the boundary layers, nor their separation or turbulence.
- Losses far from the walls, much smaller, are not taken into account.
- Walls can be curved (curvilinear grids), if their radius is much larger than the thickness of the boundary layers.
- Steps smaller than a few micrometers are refused: the grid can describe the boundary layers.

About *[impedance]* section
===========================

By default, the walls are rigid. A material can be given to each side of the domain that is a wall (`W`), and to the obstacles. Its
impedance `Z = p / v`, where `v` is the velocity that enters the material, is given in SI units, even with `norm = True`:

- `{'resistance': R, 'mass': M, 'stiffness': K}`: `Z = R + i omega M + K / (i omega)`, in Pa.s/m, kg/m\ :sup:`2` and Pa/m. A panel has a mass, a
  resistance, and the stiffness `rho0 c0**2 / d` of the air of thickness `d` behind it. Values that are not given are null.
- `{'resistivity': s, 'thickness': d}`: layer of porous material on a rigid wall, in Pa.s/m\ :sup:`2` and m, with the model of Miki. This empirical model is
  valid for `0.01 < f / s < 1`.

Here is a room whose ceiling is covered by 5 cm of mineral wool, with an absorbing obstacle and a rigid one::

   [geometry]
   bc = WWWW
   shape = (256, 128)
   steps = (0.02, 0.02)
   obstacles = [((60, 0), (20, 60)), ((160, 0), (20, 60))]

   [impedance]
   back = {'resistivity': 10000., 'thickness': 0.05}
   obstacles = [{'resistance': 800.}, None]

   [solver]
   viscous fluxes = False

The faces of an obstacle can have different materials. Those that are not given are rigid. Here, the first obstacle only absorbs on its left and on its top::

   obstacles = [{'left': {'resistance': 800.}, 'back': {'resistivity': 10000., 'thickness': 0.05}}, None]

- `viscous fluxes = False` is needed. With `wall losses = True`, boundary layers are only added along the rigid walls.
- The reflection coefficient is that of the theory within 0.02, from 10 to 200 points per wavelength.
- The reaction is local: sound does not propagate along the wall inside the material. The effect of a flow along the wall is not described.
- An impedance much lower than that of the fluid needs a small time step: the configuration is refused, and the largest `cfl` is given. Usual foams (5 cm,
  10000 Pa.s/m\ :sup:`2`) are accepted with `cfl = 0.5`, in 2D and in 3D. In 3D, thin or light layers need between 0.3 and 0.45.
- On curvilinear grids, a material that is not porous needs a resistance of at least 10 % of the impedance of the fluid (41 Pa.s/m in air), otherwise the
  simulation may diverge: it is refused. The largest `cfl` depends on the distance between the walls and the first points.

About the *selective filter*
============================

The filter removes the oscillations that the grid can't describe. With obstacles, it is also needed for
the stability of the simulation: oscillations grow from the corners of the obstacles if it is too weak.
As it is applied at each time iteration, what matters is the ratio of `selective filter n-strength`
to `cfl`, which should be at least 0.7. A warning is displayed otherwise. With the default
values (0.4 and 0.5), a wave described by 10 points per wavelength loses less than 0.01 % of its amplitude
per wavelength.

The filter also slightly smooths the viscous boundary layers. Without obstacles, a lower strength can be more accurate:
see the Womersley flow in :doc:`classical_flows`.

By default, the filter is the one published by Bogey, Berland and Bailly. At the first point off a boundary, its
uncentered version acts as a small additional viscosity, `0.039 n-strength dx² / dt`. This has no consequence if the boundary
layers are described by many points, or if they are not of interest. With `selective filter low-dissipation = True`,
other coefficients are used at this point only, without this viscosity. Largest differences to the theory with the
default strength of the filter (0.4):

.. list-table::
   :header-rows: 1

   * - Case
     - Published filter
     - Low-dissipation
   * - Womersley flow
     - 0.94 %
     - 0.24 %
   * - Oscillating plate
     - 0.74 %
     - 0.14 %
   * - Poiseuille flow
     - 0.23 %
     - 0.05 %
   * - Attenuation in a duct, 2 steps in the boundary layer
     - +24 %
     - -8 %
   * - Attenuation in a duct, 1 step in the boundary layer
     - +13 %
     - -31 %
   * - Heat created around an obstacle between adiabatic walls (3000 iterations)
     - +2.4 %
     - +0.5 %

This option is not better in all cases: with only one step in the boundary layers, the attenuation is less accurate.
The strength needed with obstacles is the same for both filters.

About the *time step*
=====================

The time step is `cfl * min(steps) / c0`. With a curvilinear grid, the points can be closer than `steps`,
and the simulation is then less stable. The attribute `distortion` of the grid is the ratio to apply
to `cfl` to take it into account. A warning is displayed, with the value of `cfl` to use, if
`cfl * distortion` is greater than 0.95. The time step is never modified automatically.

About *wall sources*
====================

As mentioned previously, obstacles can be defined with 
:py:class:`nsfds3.cpgrid.Obstacle`. It is possible to specify one or more faces 
on each obstacle, which will be treated as a source whose acoustic pressure can be set. 
To do this, the parameter `bc` of the obstacle have to be set to **V** for the 
desired side and the `set_source` method inherited by each obstacle face has to 
be called.

The `set_source` method takes as input argument a function describing the time 
evolution of the acoustic pressure [Pa] imposed on the face, both in 2d and 3d. 
The velocity is deduced from the local impedance and follows the outward normal 
of the face: a positive value creates an overpressure, whatever the face. 
This function must take the physical time 
`t` defined as::

   import numpy as np
   from nsfds3.solver import CfgSetup

   cfg = CfgSetup()
   time = np.linspace(0, cfg.nt * cfg.dt, cfg.nt + 1)

and must return a `1d numpy.array` of the same dimension as `time`.

The `set_source` method also takes the `profile` keyword argument that specifies 
the spatial profile of the boundary that can be a sine (`profile='sine'`) or a 
tapered cosine (`profile='tukey'`). For example::

    import numpy as np
    from nsfds3.cpgrid import Obstacle


    def sine(t):
        """Sinusoïdal time evolution."""
        f = 1 / (50 * t[1])
        amp = 100       # Pa
        return amp * np.sin(2 * np.pi * f * t)


    def single_source(shape):
        """Single obstacle with wall source on right face."""
        obs = Obstacle(origin=(20, 20), size=(30, 40), env=shape, bc='WVWW')
        obs.face_right.set_source(func=sine, profile='sine')
        return [obs, ]

About *[sources]* section
=========================

It is possible to declare sources as follows::

   [sources]
   on = (True, True)
   origin = ((50, 40), (120, 80))
   S0 = (1e4, 2e4)
   Bx = (5, 4)
   By = (5, 4)
   evolution = (14, 'sine')

In this example, two `sources` are specified for a 2d configuration:

	* the first one is located at `(50, 40)` with an amplitude of `1e4` Pa, a width of `5` m, and a sinusoïdal time evolution at `14` Hz,
	* the second one is located at `(120, 80)` with an amplitude of `2e4` Pa, a width of `4` m, and a time evolution specified by the `sine` function that must be defined in the file given by `file` (section *[geometry]*).

If `evolution` is not provided, sources are initial pressure pulses.

`evolution = (('explosion', 0.2), )` is an explosion: :math:`\sin(\omega t) (1 - \cos(2 \omega t))` during half a period, here at `0.2` Hz. The wave is an N wave far from the source.

With `evolution`, `S0` is the pressure that the source introduces at its center between `t = 0` and the first maximum
of the evolution, if nothing propagates in the meantime. The amplitude of the radiated wave is thus different from `S0`:
it depends on the frequency and on the width of the source.

An annular source is obtained with a radius `R` and a global order `k` of 2 (or any other
even number). With the default value `k = 1`, `R` only changes the amplitude of the source::

   [sources]
   on = (True, )
   origin = ((50, 40), )
   S0 = (1e4, )
   Bx = (5, )
   k = (2, )
   R = (20, )


Note on the use of *.wav files* as sources
==========================================

**Important:** When using a Monopole or a wall source whose time evolution is 
specified from a .wav file, you will have to resample it at the sampling 
frequency of the simulation, i.e. 1/dt. Then, pay attention to the spatial steps 
(*dx*, *dy*, *dz*) used for the simulation. 
To resolve frequencies until 20 kHz, *dx*, *dy*, *dz* must be < 0.017 m.

Examples
========

Here are some configuration examples.

- :download:`Base 2d case<examples/base_2d.conf>`
- :download:`Base 3d case <examples/base_3d.conf>`
- :download:`Curvilinear 2d case <examples/curvi_2d.conf>`
- :download:`Wall source <examples/wall_source.conf>`


To run the solver with one of these configuration::

   nsfds3 solve -c base_2d.conf
