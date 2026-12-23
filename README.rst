Introducing nsfds3
==================

|Pypi| |Licence| |DOI|


.. image:: https://github.com/ipselium/nsfds3/blob/master/docs/source/images/nsfds3.png


**nsfds3** is 3D Navier-Stokes Solver that uses Finite Difference Time Domain method.
**nsfds3** is specialized in acoustic simulations.

**nsfds3** is still in development. It is still full of bugs and comes with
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

**Important:** To create animations using **nsfds3 make movie**, you also need to
have **ffmpeg** installed on your system.


Installation
------------

From the root of the *libfds* and *nsfds3* repositories, *libfds* first:

.. code:: console

   $ pip install ./libfds
   $ pip install ./nsfds3

A C compiler supporting OpenMP is required. On macOS, the compiler provided by Apple needs
*libomp*:

.. code:: console

   $ xcode-select --install
   $ brew install libomp


Links
-----

- **Documentation:** http://perso.univ-lemans.fr/~cdesjouy/nsfds3/
- **Source code:** https://github.com/ipselium/nsfds3
- **Bug reports:** https://github.com/ipselium/nsfds3/issues


.. |Pypi| image:: https://badge.fury.io/py/nsfds3.svg
    :target: https://badge.fury.io/py/nsfds3
    :alt: Pypi Package

.. |Licence| image:: https://img.shields.io/github/license/ipselium/nsfds3.svg

.. |DOI| image:: https://zenodo.org/badge/505996277.svg
    :target: https://zenodo.org/badge/latestdoi/505996277

