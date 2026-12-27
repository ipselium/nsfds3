Changelog
=========


Unreleased
----------

Changes
~~~~~~~
- Warning if options that change the results (sources, viscosity, filters, impedance...) are modified when a simulation is resumed.
- resume = True is refused if other options (grid, fluid, cfl, ns, probes, flow...) are modified. The error gives these options.

Fix
~~~
- With resume = True and overwrite = True, previous results were replaced without any message if they could not be resumed.
- Results whose directory has moved could not be resumed.


1.3.1 (2026-12-27)
------------------

Changes
~~~~~~~
- libfds >= 1.3.1 is required.

Fix
~~~
- Without viscosity, the pressure grew without limit where the wall of an obstacle reaches an absorbing side (libfds).
  The absorbing zone now also acts on these walls. Other simulations do not change.


1.3.0 (2026-12-27)
------------------

Changes
~~~~~~~
- libfds >= 1.3.0 is required.
- New option selective filter low-dissipation: alternative coefficients at the first point off the
  boundaries, more accurate in viscous boundary layers. The default filter does not change.
- New section flow: uniform flow, driving force, moving walls and initial fields.
- New section atmosphere: gravity, profiles of celerity and wind, domain that follows the wave.
- New section jet: subsonic and supersonic jets, in 2d and 3d (round or plane). New option les: large eddy simulations.
- New option wall losses, and new section impedance: visco-thermal losses along the walls, and absorbing materials.
- New options relaxation and humidity: molecular relaxation of oxygen and nitrogen.
- New section averages: time averages over a whole number of periods.
- New options size, frequency, points per wavelength, positions and duration: lengths in meters and times in seconds.
- New options stretch (geometry) and explosion (evolution of the sources). New view phi.
- New option medium = water: propagation in water, with the equation of Tait.
- New option obstacles: obstacles can be described in the configuration file, without python file.
- New option immersed: curved or inclined obstacles that do not follow the grid,
  with or without viscosity, fixed or moving, in 2d and 3d.
- New option -s (--slices) for show frame and make movie: planes to show in 3d.
- GridError gives the kind and the location of the problem.
- Threads are no longer destroyed and created again at each iteration if keeping all of them is faster (libfds). With 16
  processors, a grid of 256 x 256 points is 5 times faster, and a grid of 512 x 512 points 2 times.
- Eulerian fluxes are computed by bands that remain in the cache of the processor if it is faster (libfds).
- The number of threads never exceeds OMP_NUM_THREADS, nor the number of processors given to the process (libfds).
- A simulation that diverges stops by itself (nan_check is True by default), and NaN are no longer saved.
- Vorticity is only computed when it is saved, and at the end of the simulation.
- Unknown sections and options of the configuration file are now refused, with the closest known name.
- Functions given by name, curvname and evolution are now refused if they are not found. They were ignored.
- A single value of an option of the section sources (S0 = 10) is now that of all the sources, and on is True by default for
  all of them. It was that of the first source only.

Fix
~~~
- A simulation interrupted with Ctrl+C could be resumed from an incomplete iteration.
- The level of some sources changed when a simulation was extended with a larger nt.
- Nothing was imposed on the faces of an Obstacle created without bc: they are now walls.
- With None in evolution, the evolutions were given to the wrong sources.
- Python files with the same name in different directories were confused if they were loaded by the same process.
- CfgSetup.load kept the options of the previous file.
- Fields and probes of the last iterations were lost if nt was not a multiple of ns.
- The configuration file was written again, without its comments, when a simulation was resumed.
- Damaged hdf5 file, or missing .cfg file: a new simulation can be started. resume = True is refused.
- Without keyboard, questions are replaced by overwrite = True, or by an error that gives the option to use.
- ns lower than 1 and negative nt are refused. Missing parent directories of the results are created.
- Display of the probes after a change of nt.
- Views of curvilinear grids with their absorbing zones were cut.
- misc.resample wrote its file next to the directory of the original one. Wav files of silent probes no longer divide by zero.
- A geometry file modified twice in a few milliseconds was not read again.
- Negative values of origin are refused: they were counted from the end of the grid, and positions in meters were wrong.
- The library no longer exits by itself: a simulation that diverges raises Diverged, a refused question raises Cancelled, and wrong versions
  or viewers raise an error. The command line displays them. The questions are asked by the argument ask of FDTD, or never if it is None.
- solver.options is the only list of the options of the configuration file, with their types and default values.
- Two sets of obstacles were equal if one was the beginning of the other.
- Hdf5Wrapper raises OSError if the file can not be read. It stopped the program.
- A warning is displayed if a source is in an obstacle, or off because on is too short.
- The path given to file in the configuration file can be written without quotes (../file.py).


1.2.1 (2026-12-23)
------------------

Changes
~~~~~~~
- libfds >= 1.2.1 is required.
- Walls are adiabatic with viscous fluxes. New option isothermal walls (temperature t0).
- The level of the sources with a time evolution no longer depends on the time step.
- Curvilinear grids can be closed on themselves along a periodic axis.
- Warning if the grid is too coarse to describe the viscous boundary layers.
- Geometries and curvilinear transformations that can't be computed are now errors.
- Examples: twelve classical flows of fluid mechanics, with their movies.

Fix
~~~
- Location of the sources with a time evolution in 3d, and their amplitude on curvilinear grids (libfds).
- Vorticity on curvilinear grids (libfds).
- Direction and profile of the wall sources on curvilinear grids (libfds).
- Slip along flush obstacles (libfds).
- Points not computed near thin obstacles against a boundary.


1.2.0 (2026-12-23)
------------------

Changes
~~~~~~~
- libfds >= 1.2.0 is required.
- The fluid slips along the walls when viscous fluxes are disabled.
- Default value of selective filter n-strength is 0.4 instead of 0.2.
- Less than 11 points between two obstacles, or between an obstacle and a boundary, is now an error.
- Warnings if the filter is too weak with obstacles, or if the cfl is too large for a curvilinear grid.
- The number of threads is optimized again every 500 iterations (libfds).
- setuptools >= 77 is required to build the packages.

Fix
~~~
- Instability near the corners of the obstacles.
- Spurious pressure at rest on curvilinear grids with obstacles (libfds).
- mp = False had no effect.
- Memory of the solvers was not entirely released (libfds).
- Empty sources, missing configuration file, TestCases.all with Python 3.13, path given as str to Hdf5Wrapper.


1.1.1 (2026-12-23)
------------------

Changes
~~~~~~~
- libfds >= 1.1.1 is required. It is about 1.2 to 2 times faster with gcc (one thread).
- A dot in a name is no longer taken for an extension (run_0.5 is saved in run_0.5.hdf5).

Fix
~~~
- Metrics of curvilinear grids at periodic boundaries.
- Several solvers in the same process (libfds).
- Saved grid used although the curvilinear transformation has changed.
- Previous results are kept when the disk is full, and simulation can be resumed.


1.1.0 (2026-12-23)
------------------

Changes
~~~~~~~
- Wall sources are set in pressure in 3d, along the outward normal (libfds 1.1.0).
- Data directory is written relative to the configuration file.
- libfds >= 1.1.0 and Python >= 3.11 are required.
- Support Apple clang with libomp.
- Update documentation.

Fix
~~~
- Periodic domains, resumed simulations and wall sources with cached grids.
- NaN detection, ignored command line options and configuration keys.
- Normalization (norm=True).
- Pressure when save pressure is False.
- Display of domains, density, energy, probes and NaN (2d).
- CustomInitialConditions.super_gaussian.
- Radius of annular sources in 2d (libfds).
- Compatibility with recent numpy, h5py and setuptools.


1.0.0 and before
----------------

New
~~~
- Starting structuration. [ipselium]
- Mesher.templates.TestCases. [ipselium]
- Starting project with 3d mesher. [ipselium]

Changes
~~~~~~~
- Rename DataExtractor/FieldExtractor to Hdf5Wrapper/FieldWrapper new:
  calculate metric excluding buffer zone areas. [ipselium]
- Split data.py & graphics.py. [ipselium]
- Mesh/cdomains graphics harmonization. [ipselium]
- Work on fdtd. [ipselium]
- Repo Structuration. [ipselium]

Fix
~~~
- Cpgrid issues in 2d. [ipselium]

Other
~~~~~
- [fix] Typo in docstrings. [ipselium]
- [chg] Simplify MPLViewer input arguments [fix] Some typo in docstrings
  [new] nsfds3.utils.data.get_probes() added. [ipselium]
- [new] CustomInitialConditions now allow to resume an previous
  simulation [fix] hdf5 file can now be properly closed using MPLViewer
  context manager [fix] Numerous typos. [ipselium]
- [new] Add Custom Initial Condition capability. [ipselium]
- [fix] Fix issue with first iteration save. [ipselium]
- [chg] Sources. [ipselium]
- [chg] solver.sources rewritten. [ipselium]
- [chg] solver.sources rewritten. [ipselium]
- [chg] Improvement of graphical objects. [ipselium]
- [chg] Some improvements for graphics, save, and config. [ipselium]
- [chg] Update documentation_options [chg] CfgSetup refactor. [ipselium]
- [chg] Some changes with sources. [ipselium]
- [fix] cpgrid : obstacles located at the edges of the domain. [Cyril
  Desjouy]
- [chg] cpgrid optimization. [Cyril Desjouy]
- Bump version: 0.2.0 → 0.2.1. [ipselium]
- [fix] Circular import (template) [ipselium]
- [fix] probes. [ipselium]
- [fix] Version. [ipselium]
- Bump version: 0.1.0 → 0.2.0. [ipselium]
- [chg] First version of the documentation [chg] Command line is now
  functionam=l [chg] Various fixes. [ipselium]
- [new] nsfds3.utils.get_objects. [ipselium]
- [chg] Parser rewritten. [ipselium]
- [new] Multi pulse/sources capabilities ! [ipselium]
- [fix] Fix DataExtractor. [ipselium]
- [new] Wall velocity. [ipselium]
- [fix] Some bugfixes [new] 3d graphics adapted separated domains.
  [ipselium]
- [new] cpgrid alternative is now cpgrid [chg] Face objects now inherit
  from their parent. [ipselium]
- [test] Improve cuboid search. [ipselium]
- [new] cpgrid2 : New formulation - fill mask using blocks (array)
  [ipselium]
- [new] cpgrid2 : Periodic seems ok in 2d. [ipselium]
- [new] cpgrid2 : periodic boundary partially implemented. [ipselium]
- [new] cpgrid2 : work on cdomain. Seems ok in 2d. [ipselium]
- [new] Test of cpgrid2. [ipselium]
- [fix] 3d graphics. [ipselium]
- [fix] Some bugfixes (curvilinear) [ipselium]
- [chg] Some work on Curvilinear graphics. [ipselium]
- [new] Curvilinear graphics. [ipselium]
- [new] graphics.MeshViewer [mpl version of CDViewer] [ipselium]
- [new] main.py for command line nsfds3. [ipselium]
- [new] Spectrogram. [ipselium]
- [new] Vorticity [new] Probes. [ipselium]
- [fix] MPLViewer 3d has been improved. [ipselium]
- [chg] Some cleaning [new] graphics.MPLViewer.movie. [ipselium]
- [new] graphics : MPLViewer [new] mesh : Grid stretching for Buffer
  Zones. [ipselium]
- [new] Buffer zone and Periodic boundary. [ipselium]
- [new] fdtd.show() can now show 3d plots. [ipselium]
- [chg] Some cleaning in variable names [new] 3d graphics basics.
  [ipselium]
- [new] fdtd.save. [ipselium]
- [new] Starting FDTD [chg] Structuration now with private modules.
  [ipselium]
- Doc: some adds. [ipselium]


