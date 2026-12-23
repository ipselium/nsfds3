"""
Show the pressure of the last iteration of curvi_3d with plotly. Run curvi3d.py first to create the data.
"""

import pathlib

import numpy as np
import plotly.graph_objects as go

from nsfds3.utils import get_objects
from nsfds3.utils.data import Hdf5Wrapper

STEP = 3        # Take 1 point over STEP following each axis: plotly is slow with large volumes

cfg, msh = get_objects(pathlib.Path(__file__).parent / 'configurations/data', 'curvi_3d')
with Hdf5Wrapper(cfg.files.data_path) as file:
    p3d = file.get('p', iteration=cfg.sol.nt)

obstacles = np.zeros(msh.shape)
for o in msh.obstacles:
    obstacles[o.sn] = 1

s = (slice(None, None, STEP), ) * 3
coords = dict(x=msh.xp[s].flatten(), y=msh.yp[s].flatten(), z=msh.zp[s].flatten())
pmax = np.abs(p3d).max()

fig = go.Figure(data=[
    go.Volume(value=p3d[s].flatten(), isomin=-pmax, isomax=pmax, colorscale='RdBu_r',
              opacity=0.1,          # needs to be small to see through all surfaces
              surface_count=20,     # needs to be a large number for good volume rendering
              **coords),
    go.Isosurface(value=obstacles[s].flatten(), isomin=0.5, isomax=1, surface_count=1,
                  colorscale='Greys', showscale=False, **coords)])
fig.show()
