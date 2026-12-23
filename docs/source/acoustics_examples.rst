==================
Acoustics examples
==================

The directory `docs/source/examples/acoustics` contains simulations of sound propagation: oscillating faces and curvilinear grids. Each one has its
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

Acoustic streaming in an annular resonator
==========================================

A strong sound wave drives a slow mean flow near the walls. The ring is a periodic channel, one wavelength long, without curvature, and
very small (2.2 mm) so that viscosity matters. Its half height is about 10 times the thickness of the viscous boundary layer.
Two sources with a phase shift of 90 degrees make a progressive wave, and only one of them makes a standing wave.

Configuration: :download:`ring.conf <examples/streaming/ring.conf>`. The sources and the mean velocity are described in
:download:`streaming.py <examples/streaming/streaming.py>`, which also makes the movies::

   python streaming.py progressive
   python streaming.py standing

In the movies, the wave is slowed down, and the particles are carried by the mean velocity, sped up.

With a progressive wave, the mean flow goes in the opposite direction to the wave, and doesn't depend on the position along the ring. On the
axis, it is -3.5 `U^2/c0`, where `U` is the amplitude of the acoustic velocity. A second order theory of the boundary layers gives -3.3.

.. raw:: html

   <video src="_static/streaming_progressive.mp4" width="100%" controls loop muted></video>

With a standing wave, there are rolls without mean flow rate, close to those of Rayleigh, and smaller rolls in the boundary layers. The
largest velocity on the axis is 0.088 `U^2/c0`, and the theory gives 0.083.

.. raw:: html

   <video src="_static/streaming_standing.mp4" width="100%" controls loop muted></video>
