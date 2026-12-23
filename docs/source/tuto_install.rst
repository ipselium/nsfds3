Introducing **nsfds3**
======================

**nsfds3** is 3D Navier-Stokes Solver that uses Finite Difference Time Domain 
(FDTD) method. In particular, **nsfds3** is specialized in acoustic simulations.
It succeeds **nsfds2**, which only allowed 2d simulations. Note that **nsfds2** 
is now no longer maintened.

**nsfds3** is still in developpement. It is still full of bugs and comes with 
**ABSOLUTELY NO WARRANTY**.


Dependencies
------------

:python: >= 3.11
:libfds: >= 1.1.0
:numpy: >= 1.26
:scipy:
:matplotlib: >= 3.9
:plotly:
:h5py:
:rich:
:packaging:

**Important:** To create animations (using `nsfds3 make movie` for example), you
also need to have **ffmpeg** installed on your system.


Installation
------------

From the root of the *libfds* and *nsfds3* repositories, *libfds* first:

::

   pip install ./libfds
   pip install ./nsfds3

A C compiler supporting OpenMP is required. On macOS, the compiler provided by Apple needs
*libomp*:

::

   xcode-select --install
   brew install libomp
