==================
Acoustics examples
==================

The directory `docs/source/examples/acoustics` contains simulations of sound propagation: oscillating faces, curvilinear grids and obstacles. Each one has its
configuration file. The Python functions they need are in :download:`nsfds3_faces.py <examples/acoustics/nsfds3_faces.py>` or
:download:`nsfds3_curvilinear.py <examples/acoustics/nsfds3_curvilinear.py>`, which must be in the same directory. To run them::

   nsfds3 solve -c piston.conf
   nsfds3 make movie -c piston.conf

The second line is optional. It makes a movie of the pressure in the directory of the results, and needs `ffmpeg` (see :doc:`tuto_command_line`).
The movies of this page have another layout, without the absorbing zones: they are made by :download:`movie.py <examples/acoustics/movie.py>`.

Oscillating faces
=================

The amplitude and the frequency of the faces, the direction of the beam and the phase lag between two faces are set by the option ``kwargs`` of the
configuration file.

An obstacle whose boundary condition is `V` has an oscillating face, drawn in orange in the movies. It imposes an acoustic pressure,
and the velocity of a wave that leaves the face.

Directional piston
------------------

The face is 3 wavelengths wide: most of the sound goes straight ahead. The first minimum of the directivity is close to 20 degrees
(19 degrees in theory).

Configuration: :download:`piston.conf <examples/acoustics/piston.conf>`

.. raw:: html

   <video src="_static/piston.mp4" width="100%" controls loop muted></video>

Phased array
------------

Ten small sources in a row, 0.55 wavelength apart. Each one is late compared to the previous one, which steers the beam 30 degrees upwards.
The measured angle is 31 degrees.

Configuration: :download:`phased_array.conf <examples/acoustics/phased_array.conf>`

.. raw:: html

   <video src="_static/phased_array.mp4" width="100%" controls loop muted></video>

Standing wave between two sources
---------------------------------

Two faces oscillate in front of each other, at a distance of 4 wavelengths. The pressure nodes don't move: they are 20.3 steps apart, for a half
wavelength of 20 steps.

Configuration: :download:`standing_wave.conf <examples/acoustics/standing_wave.conf>`

.. raw:: html

   <video src="_static/standing_wave.mp4" width="100%" controls loop muted></video>

Loudspeaker in a room
---------------------

A loudspeaker on the floor of a room with rigid walls, in 3d. The movie shows the vertical plane in the middle of the room. This example has not
been compared to a theory.

Configuration: :download:`loudspeaker.conf <examples/acoustics/loudspeaker.conf>`

.. raw:: html

   <video src="_static/loudspeaker.mp4" width="100%" controls loop muted></video>

Curvilinear grids
=================

Hills
-----

A sound source close to a ground with two hills. The second one is partly in the shadow of the first one.

Configuration: :download:`hills.conf <examples/acoustics/hills.conf>`

.. raw:: html

   <video src="_static/hills.mp4" width="100%" controls loop muted></video>

Horn
----

The lines of the grid follow the walls of a horn, which are straight obstacles on the regular grid.

Configuration: :download:`horn.conf <examples/acoustics/horn.conf>`

.. raw:: html

   <video src="_static/horn.mp4" width="100%" controls loop muted></video>

Spiral duct
-----------

A duct rolled up like a snail, with rigid walls. The frequency is below the first cut-off frequency: only plane waves propagate.

Configuration: :download:`spiral.conf <examples/acoustics/spiral.conf>`

.. raw:: html

   <video src="_static/spiral.mp4" width="100%" controls loop muted></video>

Scattering by a cylinder
------------------------

The grid is closed around a rigid cylinder. Out of the vicinity of the source, the difference with the exact solution (series of Bessel and Hankel functions) is 1.1 % of the pressure.

Configuration: :download:`cylinder_scattering.conf <examples/acoustics/cylinder_scattering.conf>`

.. raw:: html

   <video src="_static/cylinder_scattering.mp4" width="100%" controls loop muted></video>

Obstacles
=========

Letters
-------

A harmonic source in front of the name of the program. An obstacle is a rectangle, aligned with the grid: the letters are made of 27 of them. Those
that touch each other share a row of points. Each letter is about 3 wavelengths wide, and they leave a shadow behind them. No sound gets into the `D`,
which is closed. This is the picture of the home screen of the graphical interface.

Configuration: :download:`letters.conf <examples/acoustics/letters.conf>`

.. raw:: html

   <video src="_static/letters.mp4" width="100%" controls loop muted></video>

Curved and inclined obstacles
-----------------------------

A harmonic source in front of a circle, an inclined ellipse, a square with rounded corners, a free curve, and an L with sharp corners. The grid is cartesian and ignores
them: their walls pass between its points (option `immersed`). The wavelength is 25 points. The method and its accuracy are described in :doc:`immersed_walls`.

Configuration: :download:`immersed.conf <examples/acoustics/immersed.conf>`

.. raw:: html

   <video src="_static/immersed.mp4" width="100%" controls loop muted></video>

Solid obstacles in 3d
---------------------

A harmonic source on the axis of an inclined ring. The waves go through and around it, and meet a sphere and a rounded box. The grid ignores the obstacles (option
`immersed`). The wavelength is 16 points. See :ref:`Three dimensions <solid_walls>` for the shapes.

Configuration: :download:`solids.conf <examples/acoustics/solids.conf>`. The simulation took 13 minutes on 8 cores of a busy computer. The movie shows the planes that go through the center of the ring::

   nsfds3 make movie p -s 80 68 68 -c solids.conf

.. raw:: html

   <video src="_static/solids.mp4" width="100%" controls loop muted></video>

Moving obstacles
----------------

The sound comes from the small cylinder on the left, which oscillates by 2 mm at 1372 Hz. A larger one crosses the waves at 30 m/s, and a bar turns at 2500 degrees/s, which
sends its reflection in all directions (key `motion` of the option `immersed`). There is no other source. See :ref:`Moving obstacles <moving_walls>` for the options.

Configuration: :download:`moving.conf <examples/acoustics/moving.conf>`

.. raw:: html

   <video src="_static/moving.mp4" width="100%" controls loop muted></video>

Moving obstacles in 3d
----------------------

The sound comes from the small sphere on the left, which oscillates by 2 mm at 2145 Hz. A larger one crosses the waves at 30 m/s, and a ring turns at 8000 degrees/s. There is no other
source. See :ref:`Moving obstacles in 3d <moving_solids>` for the options.

Configuration: :download:`moving_solids.conf <examples/acoustics/moving_solids.conf>`. The simulation took 18 minutes on 8 cores of a busy computer. The movie shows the planes that go through the centers of the obstacles::

   nsfds3 make movie p -s 114 68 68 -c moving_solids.conf

.. raw:: html

   <video src="_static/moving_solids.mp4" width="100%" controls loop muted></video>

Infrasound in the atmosphere
============================

An explosion on the ground, heard up to 360 km away. The wave goes up, and the wind and the temperature bend it back to the ground from the stratosphere, then from the thermosphere.
The case is that of Sabatini et al. (Journal of Fluid Mechanics, Volume 859, 2019, their figure 12), with the same source and with the profiles of celerity and wind read on their figure 2.
The domain follows the wave (section `[atmosphere]`, see :doc:`tuto_config_file` and :doc:`physical_models`).

Configuration: :download:`infrasound.conf <examples/acoustics/infrasound.conf>`, with the profiles :download:`infrasound_celerity.dat <examples/acoustics/infrasound_celerity.dat>` and
:download:`infrasound_wind.dat <examples/acoustics/infrasound_wind.dat>`. The simulation took 19 hours with 16 threads on a busy computer, with 26 GB of memory and 113 GB on the disk.
The header of the file gives a lighter version, on a coarser grid. The movie shows the pressure divided by the square root of the density::

   nsfds3 make movie phi -s 660 0 0 -r 2520 -c infrasound.conf

.. raw:: html

   <video src="_static/infrasound.mp4" width="100%" controls loop muted></video>

The steps are 300 m, and 90 m in the article. The waves reach the stations on the ground at the right times, but this grid smooths the shocks, and the peaks are about one third too low:

.. list-table::
   :header-rows: 1

   * - Station
     - Arrival
     - nsfds3, steps of 300 m
     - Article
   * - 100 km
     - first wave
     - 21.2 Pa at 293 s
     - 30.8 Pa
   * - 230 km
     - from the stratosphere
     - 47.7 Pa at 798 s
     - 73 Pa
   * - 360 km
     - from the stratosphere
     - 21.2 Pa at 1167 s
     - about 33 Pa
   * - 360 km
     - from the thermosphere
     - 6.6 Pa at 1377 s
     - about 10 Pa

The source of the article also brings mass. This grid does not resolve the flow of dense air that it leaves on the ground, hence `mass source = False` here.

Losses and absorbing materials
==============================

The probes of these three examples give the attenuation, compared below to the theory. The models are described in :doc:`physical_models`.

Lined duct
----------

A duct whose upper wall is covered with 5 cm of mineral wool, at 1000 Hz. The wave leans towards the material and vanishes: 27.0 dB/m between the
probes, and 27.1 dB/m for the least attenuated mode of the theory.

Configuration: :download:`lined_duct.conf <examples/acoustics/lined_duct.conf>`

.. raw:: html

   <video src="_static/lined_duct.mp4" width="100%" controls loop muted></video>

Narrow spiral duct
------------------

The spiral duct above, 200 micrometers wide, with `wall losses`. The boundary layers are thinner than the steps of the grid, and
are not computed. The attenuation is 1.15 dB/mm, and 1.11 dB/mm in Kirchhoff's theory of a straight duct.

Configuration: :download:`narrow_spiral.conf <examples/acoustics/narrow_spiral.conf>`

.. raw:: html

   <video src="_static/narrow_spiral.mp4" width="100%" controls loop muted></video>

Absorption by air
-----------------

A pulse in a scale model of a room, 20 cm long, with rigid walls. High frequencies vanish first, because of the molecular relaxation of oxygen and
nitrogen. The decay of the pressure at the probes gives 0.44, 0.76, 1.04 and 1.25 dB/m in four frequency bands. ISO 9613-1, without the part of viscosity,
gives 0.45, 0.77, 1.05 and 1.25 dB/m.

Configuration: :download:`air_absorption.conf <examples/acoustics/air_absorption.conf>`

.. raw:: html

   <video src="_static/air_absorption.mp4" width="100%" controls loop muted></video>

Acoustic streaming in an annular resonator
==========================================

A strong sound wave drives a slow mean flow near the walls. The ring is a periodic channel, one wavelength long, without curvature, and
very small (2.2 mm) so that viscosity matters. Its half height is about 10 times the thickness of the viscous boundary layer.
Two sources with a phase shift of 90 degrees make a progressive wave, and only one of them makes a standing wave.

Configuration: :download:`ring.conf <examples/streaming/ring.conf>`. Its section `[averages]` gives the mean velocity. The sources are described in
:download:`streaming.py <examples/streaming/streaming.py>`, which also makes the movies::

   python streaming.py progressive
   python streaming.py standing

In the movies, the wave is slowed down, and the particles are carried by the mean velocity, sped up.

With a progressive wave, the mean flow goes in the opposite direction to the wave, and doesn't depend on the position along the ring. On the
axis, it is -3.5 `U^2/c0`, where `U` is the amplitude of the acoustic velocity. A second order theory of the boundary layers gives -3.3.

.. raw:: html

   <video src="_static/streaming_progressive.mp4" width="100%" controls loop muted></video>

With a standing wave, there are rolls without mean flow rate, close to those of Rayleigh, and smaller rolls in the boundary layers. The
largest velocity on the axis is 0.089 `U^2/c0`, and the theory gives 0.083.

.. raw:: html

   <video src="_static/streaming_standing.mp4" width="100%" controls loop muted></video>
