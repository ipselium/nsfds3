============
Command line
============

Basics
======

**nsfds3** can be used from a terminal with::

   nsfds3 solve|make|show

* *solve* : solves Navier-Stokes equation using a default configuration
* *make* : makes movie or sound files from results obtained with *solve* subcommand
* *show* : set of commands to display simulations parameters, grid or to inspect simulation results

See `-h` option for further help::

   nsfds3 solve -h
   nsfds3 make -h 		# 'movie' and 'sound' subcommands
   nsfds3 show -h 		# 'parameters', 'grid', 'domains', 'frame', 'probes', 'spectrogram' subcommands

The solve subcommand
====================

The `solve` subcommand launch the solver. By default, the solver uses the 
last configuration used (or the default configuration from 
`nsfds3.solver.CfgSetup()` if it does not found any last configuration). 
To target a configuration file, use the `-c` argument as follows::

   nsfds3 solve -c my_config_file.conf

To see other options::

   nsfds3 solve -h

The main options are:

- ``-c``, ``--cfgfile``: Configuration file to use
- ``-l``, ``--notlast``: Do not use the last configuration
- ``-d``, ``--datapath``: hdf5 file in which to save the results
- ``-n``, ``--nt``: Number of time iterations
- ``-t``, ``--timings``: Display complete timings
- ``-f``, ``--force-build``: Force grid building
- ``-q``, ``--quiet``: Quiet mode. Only the warnings about the stability of the simulation, and errors, are displayed

These options take precedence over the values of the configuration file.

If the simulation diverges, it stops, even in quiet mode. NaN are searched every 10 iterations, and before
each save: they are never saved, and the previous results are kept. The iteration and the position of the
NaN are displayed, and the exit code is 1. `nan_check = False` in the configuration file disables this.

Resume a simulation
-------------------

If a simulation has been interrupted, launching it again with the same configuration
offers to continue it from the last saved iteration. With `resume = True`
(section *[solver]*), it continues without asking. If the simulation was already
complete, the number of additional iterations is requested. The configuration file is never modified: set `nt`
in this file to the new number of iterations to see all the results.

If nobody can answer (batch job on a cluster), a simulation that is not complete starts from scratch with `overwrite = True`, and
stops with an error otherwise. If the previous results can not be read, `resume = True` is refused, so that they are not replaced.

The last fields are saved when it ends, stops on an error or is interrupted with Ctrl+C, even if this iteration is not a multiple of `ns`, so that
nothing is lost and that it can be resumed even with `save fields = False`. Ctrl+C waits for the end of the current iteration. A second one stops the
simulation at once: with `save fields = False`, this last iteration can then not be resumed.
Results are those of a simulation that has not been interrupted, except rounding errors. Sources keep the
levels of the first run, even if `nt` is increased. If it is killed (`kill -9`, power cut), the results already saved remain
readable, but it can only be resumed with `save fields = True`.

Some options can be modified before a simulation is resumed: sources, impedance, averages, molecular relaxation, viscous fluxes, wall losses,
filters and shock capture. The first iterations keep the previous values, and the next ones use the new values: a warning, displayed even in quiet mode,
gives the options that have changed. Functions of `evolution` are only compared by their names: nothing is displayed if their content changes.

With other changes (grid, fluid, `cfl`, `ns`, probes, flow, jet or atmosphere), the simulation can not be continued. `resume = True` then stops with an error
that gives these options, and the previous results are not modified. Restore the options to continue the simulation, or set `resume = False` to start a new one:
it replaces the previous results, unless another `name` or `directory` is given in the section *[files]*.
The directory of the results can be moved or renamed: the simulation can still be resumed.

The make subcommand
===================

The `make` subcommand can either generate movie (.mkv file) or sound (.wav file)
from an hdf5 file::

   nsfds3 make sound
   nsfds3 make movie

Work with sounds
----------------

Sounds are generated from the probes (pressure) saved in the data file 
(hdf5 file). If no probe has been set in the computation domain, no sound 
will be generated from `nsfds3 make sound`. 

Work with movies
----------------

Movies can be created from an hdf5 file (or using the .conf file of the 
simulation) if the `save fields` option has been selected.
Then, the following variables are allowed as argument of the movie subcommand:

+------+--------------------------------------------+
| var  | variable                                   |
+======+============================================+
| p    | pressure                                   |
+------+--------------------------------------------+
| rho  | density                                    |
+------+--------------------------------------------+
| vx   | x component of the velocity                |
+------+--------------------------------------------+
| vy   | y component of the velocity                |
+------+--------------------------------------------+
| vz   | z component of the velocity (only for 3d)  |
+------+--------------------------------------------+
| e    | energy                                     |
+------+--------------------------------------------+
| wz   | z component of the vorticity               |
+------+--------------------------------------------+
| wy   | y component of the vorticity (only for 3d) |
+------+--------------------------------------------+
| wx   | x component of the vorticity (only for 3d) |
+------+--------------------------------------------+

For instance, to create a movie of the x-component of the velocity, one can use::

   nsfds3 make movie vx -c my_config_file.conf

or directly from a target data file::

   nsfds3 make movie rho -d my_data_file.hdf5

In 3d, the movie shows three planes that cross in the middle of the domain. `-s` gives the indices of other ones, and `-r` the iteration
from which the scale of the colors is taken. Only these planes are read, and the scale is that of their values::

   nsfds3 make movie phi -s 400 0 0 -r 1200 -c my_config_file.conf

With `-d`, the configuration saved along with the data file (.cfg and .msh files) is
used if it is available. This also applies to the `show` subcommand.


The show subcommand
===================

The `show` subcommand provides a set of commands to show simulation parameters,
results, or grid configuration. The main `show` subcommands are:

:frame:  Display an acoustic variable at a given iteration (works like `movie`)
:probes: Display pressure field(s) as a function of time at probe location(s)
:spectrogram: Display spectrogram(s) at probe location(s)
:parameters: Display some simulation parameters
:grid: Display the grid
:domains: Display the computation domains

For instance, to display the density at iteration 100::

   nsfds3 show frame rho -n 100 -d my_data_file.hdf5
