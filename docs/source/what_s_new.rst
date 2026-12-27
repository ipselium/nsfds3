===========
What's new?
===========

Next version
============

- A warning gives the options that have changed (sources, viscosity, filters, impedance...) when a simulation is resumed. They were accepted without
  any message.
- `resume = True` is refused if other options have changed (grid, fluid, `cfl`, `ns`, probes, flow...), and the error gives these options.
  Before that, a new simulation started without any message, and replaced the previous results with `overwrite = True`.
- Results whose directory has moved can be resumed.

Version 1.3.1
=============

**nsfds3** 1.3.1 requires **libfds** >= 1.3.1.

.. warning::
   Simulations **without viscosity** in which an obstacle of the option `obstacles`, or of a python file, reaches an absorbing side (`A`) should be run again:
   the pressure could grow without limit where the walls of the obstacle meet this side, in 2d and in 3d.
   The absorbing zone now also acts on these walls.

   Other simulations do not change: with viscosity, or without obstacle against an absorbing side.

Version 1.3.0
=============

**nsfds3** 1.3.0 requires **libfds** >= 1.3.0.

.. warning::
   These simulations should be run again:

   - with `None` in `evolution`: the evolutions were given to the wrong sources;
   - resumed after Ctrl+C with `save fields = False`: they could start again from an incomplete iteration;
   - extended with a larger `nt`, with a source that is constant or whose first maximum was not reached yet: its level changed;
   - with an `Obstacle` created in python without `bc`: nothing was imposed on its faces;
   - started by a python script that loads several geometries from files with the same name: the first one was used for all of them.

   Existing configuration files can also give another simulation, or be refused:

   - a single value of an option of the section `[sources]`, such as `S0 = 10`, is that of all the sources. It was that of the first one only;
   - all the sources are active if `on` is not given. It was the first one only;
   - sections and options that do not exist, and negative values of `origin`, are refused.

- New option `selective filter low-dissipation`: alternative coefficients of the selective filter at the first point off
  the boundaries. Viscous boundary layers are more accurate if they are described by at least 2 points. The published
  filter remains the default one, and existing simulations do not change. See :doc:`tuto_config_file`.
- New option `wall losses`: visco-thermal losses along the walls, for grids that are too coarse to describe the boundary layers.
  The attenuation in a duct is that of Kirchhoff's theory. See :doc:`tuto_config_file`.
- New section `[impedance]`: absorbing materials on the walls and on the obstacles (panels, resonators, porous layers). See :doc:`tuto_config_file`.
- New page about the equations that are solved, and what each option adds to them. See :doc:`physical_models`.
- `wall losses` and `[impedance]` are available on curvilinear grids.
- New section `[averages]`: time averages over a whole number of periods (acoustic streaming, mean flow, sound level), computed
  during the simulation. See :doc:`tuto_config_file`.
- New section `[jet]`: subsonic and supersonic jets, in 2d and 3d (round or plane). See :doc:`tuto_config_file`.
- New section `[atmosphere]`: propagation of infrasound over long distances, with gravity, profiles of celerity and wind, and a domain that follows the wave. See :doc:`tuto_config_file`.
- New option `stretch`: steps of the grid that grow towards a side of the domain.
- New time evolution `explosion` for the sources.
- New option `les`: large eddy simulations by the selective filter, with the dissipation done by the viscosity and by the filter.
- Eulerian fluxes are computed by bands that remain in the cache of the processor when it is faster: large grids mostly. Results are identical.
- The search for the best number of threads is shorter on computers with many processors: only a few numbers are tried.
- New options `relaxation` and `humidity`: molecular relaxation of oxygen and nitrogen (ISO 9613-1). See :doc:`tuto_config_file`.
- New section `[flow]`: uniform flow, driving force, moving walls, and initial velocity can be described in the
  configuration file. See :doc:`tuto_config_file`.
- New option `medium = water`: propagation in water, with the equation of Tait. See :doc:`tuto_config_file`.
- New option `immersed`: curved or inclined obstacles that do not follow the grid, with or without viscosity: fixed or with an imposed motion, in 2d and 3d. See :doc:`immersed_walls`.
- The grid can be deduced from the size of the domain in meters and from the highest frequency (`size`, `frequency`, `points per wavelength`), sources and probes can be given in
  meters (`positions`), and the duration in seconds (`duration`). See :doc:`tuto_config_file`.
- `nsfds3 show grid` draws the immersed obstacles, their trajectories, and everything that is wrong with their positions.
- A simulation that diverges now stops by itself, and NaN are no longer saved (`nan_check` is True by default).
- `nsfds3 make movie` only reads the planes that it shows in 3d. The scale of the colors is that of these planes, and no longer that of the whole domain.
- Results can be read during the simulation, and remain readable if it is killed, even with `save fields = False`.
- A simulation interrupted with Ctrl+C stops at the end of the current iteration. Before that, it could be resumed from an incomplete iteration, with wrong results,
  and values of the probes or averages could be missing.
- Sources with a constant time evolution, or whose first maximum was not reached yet, keep their levels when a simulation is extended with a larger `nt`.
- Quiet mode no longer hides the warnings about the stability of the simulation.
- New option `obstacles`: obstacles can be described in the configuration file, without python file.
- The faces of an `Obstacle` created without `bc` are now walls (`W`), as documented. Nothing was imposed on them, and the simulation diverged.
- The number of threads never exceeds `OMP_NUM_THREADS`, nor the number of processors given to the process (`taskset`, slurm...).
  These limits were ignored.
- New examples, with their configuration files and movies: oscillating faces, curvilinear grids, lined ducts, losses, acoustic streaming, and jets. See
  :doc:`acoustics_examples` and :doc:`classical_flows`.
- The path given to `file` in the configuration file can be written without quotes (`file = ../file.py`).
- Mistakes in the configuration file are now refused instead of being ignored: sections and options that do not exist, functions given by `name`, `curvname` and `evolution` that
  are not found. With `None` in `evolution`, the evolutions were given to the wrong sources. All the sources are active by default: it was the first one only.
- The last iterations are saved even if `nt` is not a multiple of `ns`. Fields and values of the probes after the last multiple were lost.
- The configuration file is no longer written again, without its comments, when a simulation is resumed.
- A new simulation can replace results that are damaged or incomplete, and no question is asked if there is no keyboard. See :doc:`tuto_command_line`.
- Probes can be displayed after a change of `nt`, and only until the last iteration that was computed.
- Simulations are faster with many cores on small grids, and moving obstacles are about 1.3 to 2 times as fast in 2d. The vorticity is only computed when it is saved.

Version 1.2.1
=============

**nsfds3** 1.2.1 requires **libfds** >= 1.2.1.

.. warning::
   These simulations should be run again:

   - with sources that have a time `evolution`: all of them in 3d (the source was at the wrong place), and
     on curvilinear grids in 2d. On 2d cartesian grids, only the level changes;
   - with wall sources (`V`) on the inclined faces of curvilinear grids;
   - with viscous fluxes and walls, if heat conduction near the walls matters;
   - with an obstacle against a periodic boundary on one side only, or a thin one (5 points or less) against
     another boundary.

   The `vorticity` saved on curvilinear grids was also wrong. The other fields were not affected.

- Fixed the location of the sources with time `evolution` in 3d: the energy was not introduced around `origin`, but
  along the edge of the domain. The radiated pressure is now that of the theory (0.2 % in 2d and 3d).
- Fixed the amplitude of these sources on curvilinear grids. It was multiplied by the jacobian of the
  transformation: 4 times too high for a grid contracted by 2 in 2d.
- The amplitude of these sources no longer depends on the time step. It was too high by 46 % with 20 time
  steps per period, 23 % with 50, and 3 % with 200. **The level of existing simulations changes accordingly.**
  Evolutions that are maximum at `t = 0`, such as a constant, are now accepted.
- Fixed the vorticity on curvilinear grids.
- The velocity of wall sources follows the normal of the face on curvilinear grids, and not the axis of the
  grid. Their profile follows the length of the face.
- With viscous fluxes, walls are now adiabatic: no heat flows through them. Nothing was imposed before, and
  temperature differences between walls decreased 1.5 to 2.5 times too slowly.
- New option `isothermal walls`: the temperature of the walls is `t0`. In a duct, the attenuation of a plane wave is
  within 3 % of Kirchhoff's theory with both kinds of walls, if boundary layers are described by the grid.
- With viscous fluxes, a warning is displayed if the grid is too coarse to describe the boundary layers.
- Curvilinear grids can be closed on themselves along a periodic axis, around a cylinder for example. The first points must
  not be repeated at the end of the axis.
- New examples: classical flows of fluid mechanics compared to the theory or to reference values (Poiseuille, Couette, Rayleigh,
  oscillating plate, Womersley, Taylor-Couette, Lamb-Oseen, Taylor-Green, lid-driven cavity, Kelvin-Helmholtz, Sod shock tube, and vortex
  street behind a cylinder).
- Without viscous fluxes, the fluid also slips where two obstacles are flush. Results no longer depend on the way
  a shape is divided into obstacles.
- Fixed the subdomains with an obstacle of 5 points or less against a boundary: some points were not computed.
- An error is raised for the geometries that can't be computed: obstacle against a periodic boundary that does not
  continue on the other side, obstacles that are side by side without a common line of points, or
  that contain each other in some cases. Only a message was displayed, or nothing at all. To build a
  shape with several obstacles, make them share a line of points (a plane in 3d).
- An error is raised if a curvilinear transformation folds the grid, or is not periodic along a periodic axis.

Version 1.2.0
=============

**nsfds3** 1.2.0 requires **libfds** >= 1.2.0.

.. warning::
   Results of simulations with walls or obstacles and `viscous fluxes = False` change: they should
   be run again. So should those made with obstacles and a `selective filter n-strength` of 0.2, which can be
   unstable. Results made with the default filter change slightly.

- Without viscous fluxes, the fluid now slips along the walls. It used to stick to them, which slowed
  down and damped the waves, especially in narrow ducts: a plane wave lost 3 % of its amplitude per
  period in a 2d duct of 31 points (wavelength of 100 points). Nothing changes with viscous fluxes.
- The default value of `selective filter n-strength` is now 0.4 instead of 0.2, which was too weak with obstacles:
  oscillations could grow from their corners, in 3d and on curvilinear grids in particular. A warning is
  displayed if the filter is too weak. Existing configuration files that contain 0.2 should be updated.
- An error is raised if there are less than 11 points between two obstacles, or between an obstacle and a
  boundary. This was only a warning, but the results were wrong.
- Nothing moves at rest anymore on curvilinear grids with obstacles (spurious pressure up to 0.3 Pa before).
- A warning is displayed if the time step is too large for a curvilinear grid.
- `mp = False` now limits the simulation to one thread. This option had no effect.
- An error is raised if the configuration file is not found.
- An empty `origin` in the `[sources]` section now stands for no source, instead of raising an error.
- The number of threads is chosen again every 500 iterations: a machine that is busy when the
  simulation starts no longer slows down the whole simulation.

Version 1.1.1
=============

**nsfds3** 1.1.1 requires **libfds** >= 1.1.1.

.. warning::
   Simulations on curvilinear grids with periodic boundaries should be run again. So should
   those made with cartesian and curvilinear solvers in the same Python process.

- Fixed the metrics of curvilinear grids at periodic boundaries, which created a spurious
  pressure. Grids saved by previous versions are generated again.
- Several solvers can be used in the same Python process.
- The grid is generated again if the code of the curvilinear transformation has changed. The
  previous simulation can then no longer be resumed.
- If the disk is full, the simulation stops with an error and the previous results are kept.
  It can be resumed from the last saved fields once space has been freed.
- A dot in the name of a configuration or data file is no longer taken for an extension: `run_0.5`
  is now saved in `run_0.5.hdf5`. Previous versions used `run_0.hdf5`: rename existing files
  (`.hdf5`, `.cfg` and `.msh`) to use them.
- **libfds** is about 1.2 to 2 times faster when compiled with gcc (measured with one thread).

Version 1.1.0
=============

**nsfds3** 1.1.0 requires **libfds** >= 1.1.0 and Python >= 3.11.

.. warning::
   Some results differ from those of the previous versions. In particular, simulations
   with wall sources, buffer zones, 3d periodic conditions or curvilinear viscous
   fluxes should be run again.

Changes to existing configurations
----------------------------------

- **Wall sources:** the time evolution given to `set_source` is now an acoustic pressure [Pa]
  in 3d too, and the velocity follows the outward normal of the face. The amplitudes
  of existing 3d wall sources (velocities) must be converted to pressures.
- An error is raised if an obstacle is too close to a periodic boundary, or if a buffer zone is
  larger than the domain.
- The data directory is saved relative to the configuration file: a project can be moved.

Solver
------

- Resuming a simulation no longer restarts from scratch, and works after a stop between two saves.
- `nan_check` stops the simulation and reports the iteration and position of the NaN.
- `norm = True` is now consistent for viscosity and thermal conduction.
- Fixed the radius `R` of annular sources in 2d: 2d simulations with a non-zero `R` should be run again.
- `bz filter order` is taken into account.
- Fixed buffer zones on the right, back and top sides, and in the z direction.
- Fixed periodic conditions and shock capture in 3d.
- Fixed heat flux in curvilinear coordinates.
- Fixed 2d vorticity near boundaries with multithreading.
- `CustomInitialConditions.super_gaussian` returns the expected field, and accepts the amplitude `S0`.

Command line and graphics
-------------------------

- `-t`, `-d`, `-l` and the `vy` view now work. `quiet` and `force` are read from the configuration file.
- `show` and `make` with `-d` use the configuration saved along with the data.
- `nsfds3 show domains` works again in 2d, and the window of `nsfds3 show grid` stays open.
- `show(nans=True)` shows the NaN at the right place in 2d.
- Fields of constant sign (density, energy) are displayed properly.
- The pressure is calculated from the other fields if `save pressure = False`.

Installation
------------

- Compatible with recent versions of numpy, scipy, h5py and setuptools.
- The compiler provided by Apple is supported (with *libomp*).
- **libfds** binaries are portable by default. Set `LIBFDS_NATIVE=1` to optimize them for the current machine.
