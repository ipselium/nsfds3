"""Movie of the results of a simulation, with the real shape of the grid: python movie.py horn.conf [field]

field: p (acoustic pressure, by default), wz (vorticity)... Simulations in 3d are shown in the vertical plane of the middle.
"""

import pathlib
import sys

import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from nsfds3.cpgrid import build_mesh
from nsfds3.solver import CfgSetup
from nsfds3.utils.data import Hdf5Wrapper


def main(path, view='p', target=None, images=150):
    cfg = CfgSetup(path)
    msh = build_mesh(cfg)
    flat, plane = msh.ndim == 2, (0, 1) if msh.ndim == 2 else (0, 2)
    axes = [np.arange(n) * s for n, s in zip(msh.shape, msh.steps)]
    x, y = np.meshgrid(axes[plane[0]], axes[plane[1]], indexing='ij')
    if msh.mesh_type.lower() == 'curvilinear':
        x, y = np.asarray(msh.xp), np.asarray(msh.yp)

    # The absorbing zones are hidden
    crop = tuple(slice(msh.bz_n if msh.bc[2 * i] == 'A' else 0, msh.shape[i] - (msh.bz_n if msh.bc[2 * i + 1] == 'A' else 0)) for i in plane)
    middle = None if flat else msh.shape[1] // 2
    closed = msh.bc[0] == 'P' and msh.mesh_type.lower() == 'curvilinear'

    def part(values):
        values = values[crop]
        return np.vstack([values, values[:1]]) if closed else values

    with Hdf5Wrapper(pathlib.Path(cfg.files.data_path)) as data:
        last, ns = int(data.get_attr('itmax')), cfg.sol.ns
        its = np.arange(0, last + 1, ns)
        its = its[::max(1, len(its) // images)]
        frames = []
        for it in its:
            values = np.asarray(data.get(view, it))
            values = values if values.shape == tuple(msh.shape) and not flat else values.T
            frames.append(part(values if flat else values[:, middle]))

    outside = np.ones(msh.shape, dtype=bool)
    for o in msh.obstacles:
        outside[tuple(slice(a, a + b) for a, b in zip(o.origin, o.size))] = False
    outside = part(outside if flat else outside[:, middle])
    # Without the peak close to the source
    limit = np.percentile(np.abs(np.array(frames[len(frames) // 3:]))[:, outside], 99.5)

    x, y = part(x), part(y)
    ratio = (y.max() - y.min()) / (x.max() - x.min())
    # H.264 needs an even number of pixels
    width = 16 if ratio < .2 else 8
    height = round(50 * min(max((width - 1) * ratio + .9, 3.4), 7.6)) / 50
    fig, ax = plt.subplots(figsize=(width, height), layout='constrained')
    ax.set_aspect('equal')
    ax.set(xlabel='x [m]', ylabel='y [m]' if flat else 'z [m]')
    image = ax.pcolormesh(x, y, frames[0], cmap='RdBu_r', vmin=-limit, vmax=limit, shading='gouraud', rasterized=True)
    fig.colorbar(image, ax=ax, label={'p': 'Acoustic pressure [Pa]', 'wz': 'Vorticity [1/s]'}.get(view, view), shrink=.8)
    for line in [(0, slice(None)), (-1, slice(None))] * (not closed) + [(slice(None), 0), (slice(None), -1)]:
        ax.plot(x[line], y[line], color='.6', lw=.8)

    X, Y = np.meshgrid(axes[plane[0]], axes[plane[1]], indexing='ij')
    if msh.mesh_type.lower() == 'curvilinear':
        X, Y = np.asarray(msh.xp), np.asarray(msh.yp)
    for o in msh.obstacles:
        if not flat and not o.origin[1] <= middle < o.origin[1] + o.size[1]:
            continue
        (a, c), (n, m) = [[v[i] for i in plane] for v in (o.origin, o.size)]
        box = X[a:a + n, c:c + m], Y[a:a + n, c:c + m]
        contour = [np.concatenate([v[:, 0], v[-1], v[::-1, -1], v[0, ::-1]]) for v in box]
        ax.fill(*contour, color='.45', zorder=3)
        # Oscillating faces
        for face in (f for f in o.faces if f.bc == 'V'):
            side = {'left': (0, slice(None)), 'right': (-1, slice(None))}.get(face.side, (slice(None), 0 if face.side in ('front', 'bottom') else -1))
            ax.plot(box[0][side], box[1][side], color='#f28e00', lw=3, zorder=4)

    unit, factor = ('us', 1e6) if last * cfg.dt < 1e-4 else ('ms', 1e3)
    target = target or pathlib.Path(path).with_suffix('.mp4')
    writer = FFMpegWriter(fps=25 if len(frames) > 60 else 12, codec='libx264', extra_args=['-pix_fmt', 'yuv420p', '-crf', '26', '-movflags', '+faststart'])
    with writer.saving(fig, str(target), dpi=100):
        for it, values in zip(its, frames):
            image.set_array(values)
            ax.set_title(f't = {it * cfg.dt * factor:.2f} {unit}')
            writer.grab_frame()


if __name__ == '__main__':
    main(*sys.argv[1:])
