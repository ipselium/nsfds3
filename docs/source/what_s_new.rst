===========
What's new?
===========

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
