===============
Classical flows
===============

The directory `docs/source/examples/flows` contains classical flows of fluid mechanics. Each one has its
configuration file. Unless otherwise stated, the differences are given at the end of the simulation. To run them, `scipy` and, for the movies, `ffmpeg` are required::

   python flows.py poiseuille.conf --movie

The section `[flow]` of the configuration files describes the flow. The file :download:`flows.py <examples/flows/flows.py>`,
which must be in the same directory, gives the theory, the movies, and some initial fields. Except `sod`, `taylor_couette`
and `cylinder`, which need more than this section, the flows can also be computed with `nsfds3 solve -c poiseuille.conf`
(with `save fields = True` to keep the results). This script is also an example of how to act on the fluid during a
simulation, by inheriting from :py:class:`nsfds3.solver.FDTD`.

In the movies, the points are particles carried by the fluid. The flows between plates don't depend on `x`: their computed domain, which is
periodic, is repeated to obtain a wider image.

For the viscous flows, the dimensions are very small so that viscosity matters after a reasonable number of iterations.

Poiseuille flow
===============

The fluid is at rest between two plates, then driven by a constant force, equivalent to a pressure gradient. Largest difference with the theory: 0.1 % of the largest velocity.

Configuration: :download:`poiseuille.conf <examples/flows/poiseuille.conf>`

.. raw:: html

   <video src="_static/poiseuille.mp4" width="100%" controls loop muted></video>

Couette flow
============

The fluid is at rest between two plates, and the upper one suddenly moves. Largest difference with the theory: 0.01 % at the end,
and 1.1 % at the very beginning, because the initial velocity is discontinuous at the plate.

Configuration: :download:`couette.conf <examples/flows/couette.conf>`

.. raw:: html

   <video src="_static/couette.mp4" width="100%" controls loop muted></video>

Rayleigh problem
================

A plate suddenly moves under a fluid at rest (also known as the first problem of Stokes). Largest difference with the theory: 0.05 % at the
end, and 1.7 % at the very beginning, because the initial velocity is discontinuous at the plate.

Configuration: :download:`rayleigh.conf <examples/flows/rayleigh.conf>`

.. raw:: html

   <video src="_static/rayleigh.mp4" width="100%" controls loop muted></video>

Oscillating plate
=================

A plate oscillates under a fluid (second problem of Stokes). The velocity decreases exponentially with the distance to the plate, with a
thickness of `sqrt(2 nu / omega)`, here 7 steps. Largest difference with the theory: 0.2 % during 2 periods.

Configuration: :download:`oscillating_plate.conf <examples/flows/oscillating_plate.conf>`

.. raw:: html

   <video src="_static/oscillating_plate.mp4" width="100%" controls loop muted></video>

Womersley flow
==============

The fluid oscillates between two plates under the effect of an oscillating force, like blood in arteries. The Womersley number, `h sqrt(omega / nu)`
where `h` is half of the height, is 5. Largest difference with the theory: 0.3 % during 3 periods. It is
located near the walls, and comes from the selective filter: it is 0.9 % with the default strength of the filter (0.4 instead of 0.1), and 0.03 %
without filter.

Configuration: :download:`womersley.conf <examples/flows/womersley.conf>`

.. raw:: html

   <video src="_static/womersley.mp4" width="100%" controls loop muted></video>

Taylor-Couette flow
===================

The fluid is between two cylinders, and the inner one suddenly rotates. The curvilinear grid is closed. The theory describes the steady flow,
reached at the end of the simulation. Largest difference: 0.03 %.

Configuration: :download:`taylor_couette.conf <examples/flows/taylor_couette.conf>`

.. raw:: html

   <video src="_static/taylor_couette.mp4" width="100%" controls loop muted></video>

Lamb-Oseen vortex
=================

A vortex spreads under the effect of viscosity. Largest difference with the theory: 1.2 %, up to 5 initial radii (farther, the absorbing zones slow the fluid).

Configuration: :download:`lamb_oseen.conf <examples/flows/lamb_oseen.conf>`

.. raw:: html

   <video src="_static/lamb_oseen.mp4" width="100%" controls loop muted></video>

Taylor-Green vortices
=====================

Periodic vortices decrease under the effect of viscosity. Largest difference with the theory: 0.01 %.

Configuration: :download:`taylor_green.conf <examples/flows/taylor_green.conf>`

.. raw:: html

   <video src="_static/taylor_green.mp4" width="100%" controls loop muted></video>

Lid-driven cavity
=================

The lid of a square cavity moves, and drives a vortex. There is no exact solution: at a Reynolds number of 100, the velocities on both
axes are compared to the reference values of Ghia et al. [1]_. Largest difference: 1 % of the velocity of the lid.
The velocity is discontinuous at both upper corners, which creates a flow rate error proportional to the grid step.

Configuration: :download:`cavity.conf <examples/flows/cavity.conf>`

.. raw:: html

   <video src="_static/cavity.mp4" width="100%" controls loop muted></video>

Kelvin-Helmholtz instability
============================

Two flows in opposite directions (Mach number of 0.2), without viscosity. Their boundary rolls up into two vortices, which then merge.
While the disturbance is small, its growth rate is 0.178 times the velocity divided by the thickness of the boundary. The linear theory of stability
gives 0.181 at this Mach number (difference: 2 %), and 0.190 for an incompressible fluid [2]_.

Configuration: :download:`kelvin_helmholtz.conf <examples/flows/kelvin_helmholtz.conf>`

.. raw:: html

   <video src="_static/kelvin_helmholtz.mp4" width="100%" controls loop muted></video>

Sod shock tube
==============

A gas under pressure is suddenly released into a gas at a pressure 10 times lower and a density 8 times lower [3]_. An expansion wave, a contact
discontinuity, and a shock wave appear. The shock capture procedure is required. Mean difference of density with the theory: 0.35 % of the largest density.
The discontinuities are spread over a few steps.

Configuration: :download:`sod.conf <examples/flows/sod.conf>`

.. raw:: html

   <video src="_static/sod.mp4" width="100%" controls loop muted></video>

Flow around a cylinder
======================

A uniform flow (Mach number of 0.2) meets a cylinder. At a Reynolds number of 100, vortices are shed alternately on each
side. The curvilinear grid is closed around the cylinder, and extends up to 75 diameters.
The Strouhal number is 0.164, as given by the empirical law of Williamson (`0.1816 - 3.3265 / Re + 1.6e-4 Re`). The mean drag
coefficient is 1.34, and the lift coefficient oscillates between -0.34 and 0.34. With a smaller domain (20 diameters), the
Strouhal number and the drag are 4 % higher. The simulation lasts a few minutes.

Configuration: :download:`cylinder.conf <examples/flows/cylinder.conf>`

.. raw:: html

   <video src="_static/cylinder.mp4" width="100%" controls loop muted></video>

Vortex street behind a square bar
=================================

A uniform flow enters through the absorbing sides of the domain, and meets a square bar. At a Reynolds number of 100, vortices are shed alternately.
The Strouhal number is 0.149 (0.14 to 0.15 in the literature). The movie shows the vorticity. This flow is not in `flows.py`::

   nsfds3 solve -c vortex_street.conf
   nsfds3 make movie wz -c vortex_street.conf

Configuration: :download:`vortex_street.conf <examples/flows/vortex_street.conf>`, layout of the movie below: :download:`movie.py <examples/flows/movie.py>`

.. raw:: html

   <video src="_static/vortex_street.mp4" width="100%" controls loop muted></video>

Wake of an inclined ellipse
===========================

This ellipse does not follow the grid: it is described by the option `immersed` (see :doc:`immersed_walls`). Its length is 60 points, and the Reynolds number based on it is 380.
The flow separates from the upper side, and vortices are shed alternately. The movie shows the vorticity::

   nsfds3 solve -c inclined_ellipse.conf
   nsfds3 make movie wz -c inclined_ellipse.conf

Configuration: :download:`inclined_ellipse.conf <examples/flows/inclined_ellipse.conf>`

.. raw:: html

   <video src="_static/inclined_ellipse.mp4" width="100%" controls loop muted></video>

Flapping wing
=============

An elliptic wing moves up and down in a uniform flow (key `motion` of the option `immersed`, see :ref:`Moving obstacles <moving_walls>`). The Reynolds number based on its length is 220,
the Mach number 0.2, and the Strouhal number based on the total amplitude of the motion is 0.3. The vortices are reversed compared to those of a fixed body: the positive ones are above
the negative ones, as in the jet of a wing that pushes itself forward. The movie shows the vorticity::

   nsfds3 solve -c flapping_wing.conf
   nsfds3 make movie wz -c flapping_wing.conf

Configuration: :download:`flapping_wing.conf <examples/flows/flapping_wing.conf>`

.. raw:: html

   <video src="_static/flapping_wing.mp4" width="100%" controls loop muted></video>

References
==========

.. [1] U. Ghia, K. N. Ghia, C. T. Shin, "High-Re solutions for incompressible flow using the Navier-Stokes equations and a
       multigrid method", Journal of Computational Physics, Volume 48, Issue 3, 1982, Pages 387-411.

.. [2] A. Michalke, "On the inviscid instability of the hyperbolic-tangent velocity profile", Journal of Fluid Mechanics,
       Volume 19, Issue 4, 1964, Pages 543-556.

.. [3] G. A. Sod, "A survey of several finite difference methods for systems of nonlinear hyperbolic conservation laws",
       Journal of Computational Physics, Volume 27, Issue 1, 1978, Pages 1-31.

Jets
====

These plane jets are described by the section `[jet]` of their configuration file, and computed with `les = True` (see :doc:`physical_models`).
They only need **nsfds3** and `ffmpeg`::

   nsfds3 solve -c subsonic.conf
   nsfds3 make movie p -c subsonic.conf
   nsfds3 make movie wz -c subsonic.conf

In 2d, the vortices pair without breaking into turbulence: they are larger and louder than those of a round jet. These examples are not predictions of the noise.

Subsonic jet
------------

The Mach number is 0.5, with 25 points in the half height of the jet. The shear layers roll up, then the vortices pair. The selective filter does 1.5 % of the
dissipation: at this Reynolds number, the simulation is almost direct.

Configuration: :download:`subsonic.conf <examples/jets/subsonic.conf>`. Pressure, then vorticity:

.. raw:: html

   <video src="_static/jet_subsonic_p.mp4" width="100%" controls loop muted></video>

.. raw:: html

   <video src="_static/jet_subsonic_wz.mp4" width="100%" controls loop muted></video>

Supersonic jet
--------------

The Mach number is 1.4, and the pressure of the jet is 1.3 times that of the fluid at rest: the jet expands, and shock cells appear. The first ones are
5.1 half heights long on the mean pressure of the axis. For a jet with infinitely thin shear layers, the theory gives 5.4: here their thickness is not negligible. `shock capture`
is needed, and does most of the dissipation (78 %). It is not recommended for subsonic jets, because it also damps the vortices.

Configuration: :download:`supersonic.conf <examples/jets/supersonic.conf>`. Pressure, then vorticity:

.. raw:: html

   <video src="_static/jet_supersonic_p.mp4" width="100%" controls loop muted></video>

.. raw:: html

   <video src="_static/jet_supersonic_wz.mp4" width="100%" controls loop muted></video>

Jet along a plate
-----------------

A cold jet (-123 °C) leaves a nozzle at Mach 0.96, above a plate that is parallel to it. The nozzle and the plate are obstacles. The lower shear layer hits
the plate, and the vortices go down behind its trailing edge.

- `shock capture` is needed: without it, the simulation diverges when a strong vortex hits the plate. It does most of the dissipation (84 %).
  The small scales are damped by the numerical scheme more than by the viscosity.
- The boundary layers of the nozzle accelerate the jet, to Mach 0.98 at the exit. The pressure is up to 10 % above that of the fluid at rest in the nozzle, and
  equal to it at the exit, within 2 %.
- The simulation takes about two hours with 16 threads, and 6 GB on the disk. Reduce `nt` for a first try.

Configuration: :download:`wall.conf <examples/jets/wall.conf>`. Pressure, then vorticity:

.. raw:: html

   <video src="_static/jet_wall_p.mp4" width="100%" controls loop muted></video>

.. raw:: html

   <video src="_static/jet_wall_wz.mp4" width="100%" controls loop muted></video>

Jet along a plate in 3d
-----------------------

The same case in 3d, with `plane = True` and a periodic domain along :math:`z`. The grid is twice as coarse. The vortices are first two-dimensional, then they
break into small structures above the plate and behind it, while those of the 2d simulation remain large.

- Only 12 points describe the half height of the jet: the shock capture does 93 % of the dissipation, the selective filter 4 %, and the viscosity 3 %. This example
  shows the flow, and is not a validation of the large eddy simulation. A finer grid is needed to study the turbulence.
- The boundary layers are thicker than in 2d on this grid: the jet reaches Mach 1 at the exit of the nozzle.
- The simulation takes about six hours with 16 threads, and 69 GB on the disk. With `shape = (664, 330, 12)`, and obstacles of 12 points along :math:`z`, the domain
  is narrower, and the file four times smaller.

Configuration: :download:`wall_3d.conf <examples/jets/wall_3d.conf>`. Pressure, then vorticity along :math:`z`, in three planes that cross in the middle of the domain:

.. raw:: html

   <video src="_static/jet_wall_3d_p.mp4" width="100%" controls loop muted></video>

.. raw:: html

   <video src="_static/jet_wall_3d_wz.mp4" width="100%" controls loop muted></video>
