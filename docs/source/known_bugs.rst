Known Bugs
==========

- Flows can't be described in the configuration file: there is no option for an initial velocity, a moving wall, an
  inflow or a driving force. They are possible with a few lines of Python: see :doc:`classical_flows`.
- With obstacles, oscillations grow from the corners if the selective filter is too weak: see *About the selective
  filter* in :doc:`tuto_config_file`.
- With viscous fluxes, the attenuation along the walls is overestimated if the grid is too coarse to describe the boundary
  layers. A warning is displayed in this case.
