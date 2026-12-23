"""Acoustic streaming in an annular resonator: python streaming.py progressive|standing [periods]

The ring is a periodic channel, one wavelength long, without curvature. Two sources with a phase shift of 90 degrees make a
progressive wave; only one of them makes a standing wave. They are spread along the ring as cosines, so that the wave is pure.
The mean velocity over each period is computed during the simulation. It gives progressive.npz, and progressive.mp4.
"""

import sys

import numpy as np
from nsfds3.cpgrid import build_mesh
from nsfds3.solver import FDTD, CfgSetup

SPEED = 0.8         # Strength of the sources [m/s]. The amplitude of the wave is about 11 times higher
PERIOD = 1712       # Iterations, multiple of 8 (see below). The wave is slower than in a free field, because of the walls


class Ring(FDTD):
    """Mass sources whose mean is zero, and mean values over each period."""

    wave = 'progressive'

    def _p_update_probes(self):
        """Called at the end of each iteration."""
        super()._p_update_probes()
        s, tp, it = self.csolver, self.cfg.tp, self.cfg.sol.it
        r, ru, rv, re = (np.asarray(getattr(s, name)) for name in ('r', 'ru', 'rv', 're'))
        if not hasattr(self, 'sums'):
            k = 2 * np.pi * np.arange(r.shape[0])[:, None] / r.shape[0]
            self.shapes = np.cos(k), np.sin(k)
            self.strength = tp.rho0 * SPEED * 2 * np.pi / (r.shape[0] * self.cfg.geo.steps[0]) * self.cfg.dt
            self.sums, self.count = {}, 0
        phase = 2 * np.pi * it / PERIOD
        second = np.sin(phase) if self.wave == 'progressive' else 0
        mass = self.strength * min(1, it / (3 * PERIOD)) * (self.shapes[0] * np.cos(phase) + self.shapes[1] * second)
        r += mass
        re += mass * tp.c0**2 / (tp.gamma - 1)

        if it % 8 == 0:      # Whole periods: otherwise, a part of the wave remains in the mean values
            u, v = ru / r, rv / r
            for name, value in {'u': u, 'v': v, 'u1': 2 * u * np.exp(1j * phase), 'flux': ru / tp.rho0}.items():
                self.sums[name] = self.sums.get(name, 0) + value
            self.count += 1
        if it % PERIOD == 0 and self.count:
            self.means = {name: value / self.count for name, value in self.sums.items()}
            self.sums, self.count = {}, 0
            if it // PERIOD % 5 == 0:
                axis = r.shape[1] // 2
                print(f"period {it // PERIOD}: amplitude {abs(self.means['u1'][:, axis]).max():.3f} m/s, "
                      f"mean velocity on the axis {self.means['u'][:, axis].min():.4f} to {self.means['u'][:, axis].max():.4f} m/s", flush=True)


def movie(wave, means, steps, target, images=200):
    """Acoustic velocity (slowed down), and particles carried by the mean velocity (sped up)."""
    import matplotlib
    matplotlib.use('agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from scipy.ndimage import map_coordinates

    n, m = means['u'].shape
    extent = 0, n * steps[0] * 1e3, 0, (m - 1) * steps[1] * 1e6
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.4), layout='constrained', sharex=True)
    names = 'Acoustic velocity [m/s]', 'Mean velocity [m/s]'
    pictures = []
    for ax, field, name in zip(axes, (np.abs(means['u1']), means['u']), names):
        limit = np.abs(field).max()
        pictures.append(ax.imshow(np.vstack([field.real, field.real[:1]]).T, origin='lower', extent=extent, aspect='auto', cmap='RdBu_r', vmin=-limit, vmax=limit, interpolation='bilinear'))
        fig.colorbar(pictures[-1], ax=ax)
        ax.set(title=name, ylabel='y [um]')
    axes[1].set_xlabel('x [mm]')
    rng = np.random.default_rng(1)
    points = np.array([rng.uniform(0, n, 500), rng.uniform(0, m - 1, 500)])
    dots, = axes[1].plot([], [], 'k.', ms=3)
    # A particle goes at most half of the ring (progressive wave), or a tenth (rolls), in 50 images
    pace = (.5 if wave == 'progressive' else .2) * n * steps[0] / np.abs(means['u']).max() / 50

    def velocity(p):
        return np.array([map_coordinates(means[c], p, order=1, mode='grid-wrap' if i == 0 else 'nearest') / steps[i] for i, c in enumerate('uv')])

    writer = FFMpegWriter(fps=25, codec='libx264', extra_args=['-pix_fmt', 'yuv420p', '-crf', '26', '-movflags', '+faststart'])
    with writer.saving(fig, target, dpi=100):
        for image in range(images):
            u = np.real(means['u1'] * np.exp(-2j * np.pi * image / 50))
            pictures[0].set_data(np.vstack([u, u[:1]]).T)
            middle = points + velocity(points) * pace / 2
            points = points + velocity(middle) * pace
            points[0] %= n
            points[1] = np.clip(points[1], 0, m - 1)
            dots.set_data(points[0] * steps[0] * 1e3, points[1] * steps[1] * 1e6)
            writer.grab_frame()


if __name__ == '__main__':
    wave = sys.argv[1]
    cfg = CfgSetup('ring.conf')
    cfg.sol.nt = cfg.sol.ns = PERIOD * int(sys.argv[2] if len(sys.argv) > 2 else 60)
    Ring.wave = wave
    ring = Ring(cfg, build_mesh(cfg), overwrite=True)
    ring.run()
    np.savez(wave, **ring.means)
    movie(wave, ring.means, cfg.geo.steps, wave + '.mp4')
