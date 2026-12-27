==========
Custom Use
==========

Introduction
============

**nsfds3** can also be used as a classical Python package. It provides
several main objects to perform numerical simulations :

- `cpgrid` package provides objects related to the grid generation,
- `solver` package provides objects related to the solver itself,
- `graphics` module provides in particular :py:class:`nsfds3.graphics.MPLViewer` for result inspection,
- `utils` package provides various utilities.


 The following example gives the general philosophy to use **nsfds3**::

   from nsfds3.solver import CfgSetup, FDTD
   from nsfds3.cpgrid import build_mesh

   # Initialize simulation parameter
   cfg = CfgSetup()    # or cfg = CfgSetup('path_to_configfile.conf')

   # Define the mesh
   msh = build_mesh(cfg)

   # Create and run simulation
   fdtd = FDTD(cfg, msh)
   fdtd.run()

   # Figures
   fdtd.show(view='p', nans=True, buffer=True, grid=False, obstacles=True)


Once the simulation is complete, you can access the acoustic field at the last
iteration through the fdtd.csolver object using the following attributes.

+---------------------+--------------------------------------------------------------------------+
| fdtd.csolver        | description                                                              |
+=====================+==========================================================================+
| r                   | density                                                                  |
+---------------------+--------------------------------------------------------------------------+
| ru                  | product of density and x component of velocity                           |
+---------------------+--------------------------------------------------------------------------+
| rv                  | product of density and y component of velocity                           |
+---------------------+--------------------------------------------------------------------------+
| rw                  | product of density and z component of velocity (for 3d computations)     |
+---------------------+--------------------------------------------------------------------------+
| re                  | product of density and energy                                            |
+---------------------+--------------------------------------------------------------------------+
| wx                  | x component of vorticity (for 3d computations, if vorticity is computed) |
+---------------------+--------------------------------------------------------------------------+
| wy                  | y component of vorticity (for 3d computations, if vorticity is computed) |                              
+---------------------+--------------------------------------------------------------------------+
| wz                  | z component of vorticity (if vorticity is computed)                      |
+---------------------+--------------------------------------------------------------------------+
| Tk                  | Temperature (if viscous fluxes are computed)                             |
+---------------------+--------------------------------------------------------------------------+
| p                   | pressure (including the static pressure)                                 |
+---------------------+--------------------------------------------------------------------------+


nsfds3 files
============

As seen previously, each simulation can be configured using a .conf 
configuration file. nsfds3 creates also the additional following files: 

- a .cfg file containing the :py:class:`nsfds3.solver.CfgSetup` object used for the simulation,
- a .msh file containing the :py:class:`nsfds3.cpgrid.CartesianGrid` or :py:class:`nsfds3.cpgrid.CurvilinearGrid` object used for the simulation,
- a .hdf5 file containing, in particular, the fields computed during the simulation.

hdf5 files
----------

If `save fields` option is `True`, hdf5 are created. They contain the 
following variables.

+-------------------+---------------------------------------------------------------------------+
| var               | variable                                                                  |
+===================+===========================================================================+
| r_itX             | density                                                                   |
+-------------------+---------------------------------------------------------------------------+
| ru_itX            | product of density and x component of velocity                            |
+-------------------+---------------------------------------------------------------------------+
| rv_itX            | product of density and y component of velocity                            |
+-------------------+---------------------------------------------------------------------------+
| rw_itX            | product of density and z component of velocity (for 3d computations)      |
+-------------------+---------------------------------------------------------------------------+
| re_itX            | product of density and energy                                             |
+-------------------+---------------------------------------------------------------------------+
| wx_itX            | x component of vorticity (for 3d computations, if vorticity is computed)  |
+-------------------+---------------------------------------------------------------------------+
| wy_itX            | y component of vorticity (for 3d computations, if vorticity is computed)  |
+-------------------+---------------------------------------------------------------------------+
| wz_itX            | z component of vorticity (if vorticity is computed)                       |
+-------------------+---------------------------------------------------------------------------+
| p_itX             | pressure, including static pressure (if `save pressure` is `True`)        |
+-------------------+---------------------------------------------------------------------------+
| probe_locations   | indices of the probes in the grid                                         |
+-------------------+---------------------------------------------------------------------------+
| probe_values      | pressure at probe locations (including static pressure)                   |
+-------------------+---------------------------------------------------------------------------+

The `Y_itX` quantities provide the field `Y` at the `X`-th time step. The file also has
the attributes `dt`, `nt`, `ns`, `ndim`, `p0`, `gamma`, `vorticity` and `itmax` (last
iteration saved).

If `save fields` is `False`, only the last conservative variables are saved, so that the
simulation can be resumed.

If `save pressure` is `False`, the pressure can be calculated from the conservative
variables with the :py:func:`nsfds3.utils.get_pressure` function. The static pressure
`cfg.tp.p0` must be subtracted to get the acoustic pressure::

    from nsfds3.utils import get_pressure

    p = get_pressure(r=r, ru=ru, rv=rv, rw=rw, re=re, gamma=cfg.tp.gamma) - cfg.tp.p0

The :py:class:`nsfds3.utils.Hdf5Wrapper` class does this automatically, and
:py:func:`nsfds3.utils.get_probes` gives the acoustic pressure at the probe locations::

    from nsfds3.utils import Hdf5Wrapper, get_probes

    with Hdf5Wrapper(cfg.files.data_path) as data:
        p = data.get(view='p', iteration=100)

    locations, values, time = get_probes(cfg)


cfg and msh pickle files
------------------------

`.cfg` and `.msh` files are also automatically created for each simulation. 
They contain the configuration and grid objects relative to the simulation.
One can use the :py:func:`nsfds3.utils.get_objects` function to load both 
files:: 

    from nsfds3.utils import get_objects

    cfg, msh = get_objects('path_to_cfg_and_msh_files', 'basename_of_these_files')

These objects contain in particular :

- msh.obstacles : the collection of obstacles
- msh.x, msh.y[, msh.z] : numerical axes
- msh.xp, msh.yp[, msh.zp], msh.J : physical grid and Jacobian of the transformation (curvilinear grids only)
- msh.dx, msh.dy[, msh.dz], cfg.dt : spatial and time steps
- msh.nx, msh.ny[, msh.nz], cfg.sol.nt, cfg.sol.ns : Number of points (spatial and temporal)
- cfg.tp.p0, cfg.tp.rho0, cfg.tp.T0, cfg.tp.c0, cfg.tp.gamma, cfg.tp.prandtl, cfg.tp.mu : Thermophysical parameters
- ... and many other parameters.


Errors and questions
====================

A simulation that diverges raises :py:class:`nsfds3.solver.Diverged`: the results of the previous iterations are kept.

If results already exist, **nsfds3** asks whether they must be replaced or continued. If the answer is no,
:py:class:`nsfds3.utils.misc.Cancelled` is raised, and they are not modified. With `ask=None`, no question is asked: the options `overwrite` and
`resume` of the configuration file give the answer, and an error is raised if they do not::

   from nsfds3.solver import CfgSetup, FDTD, Diverged
   from nsfds3.cpgrid import build_mesh

   cfg = CfgSetup('path_to_configfile.conf')

   try:
       FDTD(cfg, build_mesh(cfg), ask=None).run()
   except Diverged as error:
       print(error)


Custom initial conditions
=========================

Initial conditions other than the pulses of the *[sources]* section can be set by
inheriting from :py:class:`nsfds3.solver.CustomInitialConditions`. The `__post_init__`
method can set the acoustic pressure `p` and the velocities `vx`, `vy` and `vz`, as
arrays of the same shape as the grid. The `super_gaussian` method is available for
convenience. For example, for a pulse of 100 Pa centered on the point (30, 20) of a 2d grid::

   from nsfds3.solver import CfgSetup, FDTD, CustomInitialConditions
   from nsfds3.cpgrid import build_mesh

   class Pulse(CustomInitialConditions):

       def __post_init__(self):
           self.p = self.super_gaussian(origin=(30, 20), S0=100)

   cfg = CfgSetup('path_to_configfile.conf')
   msh = build_mesh(cfg)

   fdtd = FDTD(cfg, msh, ics=Pulse(cfg, msh))
   fdtd.run()
