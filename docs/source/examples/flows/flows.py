"""Classical flows of fluid mechanics, compared to the theory.

Usage : python flows.py poiseuille.conf [--movie]

Each .conf file is associated to the class of the same name, which gives what a configuration file can't :
initial velocity, driving force, moving wall, or incoming flow.
"""

import argparse
import pathlib

import numpy as np
from scipy.optimize import brentq
from scipy.special import erfc

from nsfds3.cpgrid import build_mesh
from nsfds3.solver import CfgSetup, CustomInitialConditions, FDTD


def o_grid(x, y):
    """Closed grid around a cylinder. Cells are square : their size is proportional to the radius."""
    step = x[1, 0] - x[0, 0]
    dtheta = 2 * np.pi / x.shape[0]
    r = step / dtheta * np.exp(y / step * dtheta)
    return r * np.cos(x / step * dtheta), r * np.sin(x / step * dtheta)


def annulus(x, y):
    """Closed grid between 2 cylinders. The outer radius is twice the inner one."""
    theta = 2 * np.pi * x / (x[1, 0] - x[0, 0]) / x.shape[0]
    r = y[0, -1] + y
    return r * np.cos(theta), r * np.sin(theta)


class Flow(FDTD):
    """Base class : simulation that keeps some frames, and that can act on the fluid at each iteration."""

    mach = 0.1          # Largest velocity / celerity of sound
    tolerance = 0.02    # Largest difference with the theory / largest velocity

    def __init__(self, cfg, msh, **kwargs):
        self.cfg = cfg
        self.speed = self.mach * cfg.tp.c0
        self.density = cfg.tp.rho0
        self.nu = cfg.tp.mu / cfg.tp.rho0
        self.x, self.y = msh.paxis
        self.step = msh.dx
        self.frames = []

        flow = self

        class Initial(CustomInitialConditions):
            """Velocity and acoustic pressure at t=0."""

            def __post_init__(self):
                self.vx, self.vy, self.p = [np.ascontiguousarray(f + np.zeros(msh.shape)) for f in flow.fields(0)]

        super().__init__(cfg, msh, ics=Initial(cfg, msh), **kwargs)
        self.prepare()
        self.csolver.vrt_update()
        self.record()

    @property
    def time(self):
        """Physical time."""
        return self.cfg.sol.it * self.cfg.dt

    def fields(self, t):
        """Theoretical (vx, vy, p) at time t."""
        raise NotImplementedError

    def prepare(self):
        """Modify the initial fields, if velocity and pressure are not enough."""

    def force(self):
        """Act on the fluid. Called at each iteration."""

    def velocity(self):
        """Computed velocity."""
        r = np.asarray(self.csolver.r)
        return np.asarray(self.csolver.ru) / r, np.asarray(self.csolver.rv) / r

    def frame(self):
        """What must be kept to make the movie."""
        return self.velocity()[0].copy()

    def record(self):
        """Keep a frame every `ns` iterations."""
        if self.cfg.sol.it % self.cfg.sol.ns == 0:
            self.frames.append((self.time, self.frame()))

    def _viscous_fluxes(self):
        self.force()
        super()._viscous_fluxes()
        self.force_walls()

    def _vorticity(self):
        super()._vorticity()
        self.record()

    def force_walls(self):
        """Restore the velocity of the moving walls, cancelled by the solver."""

    def move_wall(self, index, vx=None, vy=0):
        """Give a velocity (`speed` along x by default) to the points `index` of a wall."""
        vx = self.speed if vx is None else vx
        r, ru, rv, re = [np.asarray(getattr(self.csolver, name)) for name in ('r', 'ru', 'rv', 're')]
        re[index] += 0.5 * (r[index] * (vx**2 + vy**2) - (ru[index]**2 + rv[index]**2) / r[index])
        ru[index] = r[index] * vx
        rv[index] = r[index] * vy

    def error(self):
        """Largest difference with the theory, relative to the largest velocity."""
        return max(abs(v - th).max() for v, th in zip(self.velocity(), self.fields(self.time)[:2])) / self.speed

    def report(self):
        """Comparison with the theory."""
        return f'difference with the theory: {100 * self.error():.2f} % of the largest velocity'

    # Movies

    title = ''
    xlim = (-0.05, 1.08)
    window = None       # Limits of the figure / step

    def draw(self, plt):
        """Draw the first frame. Return the figure and the function that updates it."""
        y = self.y[0] * 1e6
        fig, (plane, profile) = plt.subplots(1, 2, figsize=(9.6, 4.8), sharey=True, layout='constrained', width_ratios=(3, 2))

        # The domain is periodic along x : repeat it to obtain a wider image
        period = self.step * self.x.shape[0] * 1e6
        repeat = int(np.ceil(1.5 * y[-1] / period))
        width = repeat * period
        x = np.arange(repeat * self.x.shape[0] + 1) * self.step * 1e6
        both = self.xlim[0] < -0.5      # Velocity changes sign
        im = plane.pcolormesh(x, y, np.zeros((len(y), len(x))), cmap='RdBu_r' if both else 'viridis',
                              vmin=-1 if both else 0, vmax=1, shading='gouraud')
        fig.colorbar(im, label='velocity / largest velocity', location='top', shrink=0.8)

        # Particles carried by the fluid
        xp, yp = np.meshgrid((np.arange(4) + 0.5) * width / 4, np.linspace(y[0], y[-1], 13), indexing='ij')
        particles, = plane.plot([], [], 'o', ms=4, color='k' if both else 'w', mec='k', mew=0.5, clip_on=False)
        plane.set(aspect='equal', xlim=(0, width), ylim=(y[0], y[-1]), xlabel='x [µm]', ylabel='y [µm]')

        theory, = profile.plot([], [], 'k-', lw=1, label='theory')
        points, = profile.plot([], [], 'o', ms=4, color='tab:blue', label='nsfds3')
        profile.set(xlim=self.xlim, xlabel='velocity / largest velocity')
        profile.legend(loc='lower center', bbox_to_anchor=(0.5, 1), ncols=2, frameon=False)

        def update(i):
            t, u = self.frames[i]
            if i:
                # Mean velocity between the 2 frames
                last, before = self.frames[i - 1]
                xp[:] = (xp + np.interp(yp, y, (u[0] + before[0]) / 2) * (t - last) * 1e6) % width
            im.set_array(np.vstack([u] * repeat + [u[:1]]).T / self.speed)
            particles.set_data(xp.ravel(), yp.ravel())
            theory.set_data((self.fields(t)[0] + np.zeros(self.msh.shape))[0] / self.speed, y)
            points.set_data(u[0] / self.speed, y)
            fig.suptitle(f'{self.title}, t = {1e6 * t:.1f} µs')

        return fig, update

    def movie(self, path, fps=25):
        """Make a movie from the frames."""
        import matplotlib
        matplotlib.use('agg')
        import matplotlib.pyplot as plt
        from matplotlib.animation import FFMpegWriter

        fig, update = self.draw(plt)
        writer = FFMpegWriter(fps=fps, codec='libx264', extra_args=['-pix_fmt', 'yuv420p', '-crf', '26', '-movflags', '+faststart'])
        with writer.saving(fig, path, dpi=100):
            for i in range(len(self.frames)):
                update(i)
                writer.grab_frame()
        plt.close(fig)


class Poiseuille(Flow):
    """Fluid at rest between 2 plates, driven by a constant force equivalent to a pressure gradient."""

    title = 'Poiseuille flow'

    def fields(self, t):
        h = self.y[0, -1] / 2
        eta = self.y / h - 1
        u = 1 - eta**2
        for n in range(200):
            q = (n + 0.5) * np.pi
            u = u - 4 * (-1)**n / q**3 * np.cos(q * eta) * np.exp(-q**2 * self.nu * t / h**2)
        return self.speed * u * (t > 0), 0, 0

    def force(self):
        r, ru, re = [np.asarray(getattr(self.csolver, name)) for name in ('r', 'ru', 're')]
        impulse = 8 * self.nu * self.speed / self.y[0, -1]**2 * self.cfg.dt
        re += impulse * ru
        ru += impulse * r


class Couette(Flow):
    """Fluid at rest between 2 plates. The upper one moves."""

    title = 'Couette flow'

    def fields(self, t):
        eta = self.y / self.y[0, -1]
        if t == 0:
            return self.speed * (eta == 1), 0, 0
        u = eta
        for n in range(1, 400):
            u = u + 2 * (-1)**n / (n * np.pi) * np.sin(n * np.pi * eta) * np.exp(-(n * np.pi / self.y[0, -1])**2 * self.nu * t)
        return self.speed * u, 0, 0

    def force(self):
        self.move_wall(np.s_[:, -1])

    def force_walls(self):
        self.move_wall(np.s_[:, -1])


class Rayleigh(Flow):
    """Rayleigh problem (or first problem of Stokes) : a plate suddenly moves under a fluid at rest."""

    title = 'Rayleigh problem'

    def fields(self, t):
        if t == 0:
            return self.speed * (self.y == 0), 0, 0
        return self.speed * erfc(self.y / np.sqrt(4 * self.nu * t)), 0, 0

    def force(self):
        self.move_wall(np.s_[:, 0])

    def force_walls(self):
        self.move_wall(np.s_[:, 0])


class OscillatingPlate(Flow):
    """Second problem of Stokes : fluid above a plate that oscillates."""

    title = 'Oscillating plate'
    xlim = (-1.08, 1.08)
    thickness = 7       # Thickness of the boundary layer / step

    @property
    def omega(self):
        """Angular frequency of the plate."""
        return 2 * self.nu / (self.thickness * self.step)**2

    def fields(self, t):
        eta = self.y / self.thickness / self.step
        return self.speed * np.exp(-eta) * np.cos(self.omega * t - eta), 0, 0

    def force(self):
        self.move_wall(np.s_[:, 0], self.speed * np.cos(self.omega * self.time))

    def force_walls(self):
        self.force()


class Womersley(Flow):
    """Pulsatile flow : fluid between 2 plates, driven by an oscillating force."""

    title = 'Womersley flow'
    xlim = (-1.08, 1.08)
    womersley = 5       # Half height * sqrt(omega / nu)

    @property
    def omega(self):
        """Angular frequency of the force."""
        return self.nu * (2 * self.womersley / self.y[0, -1])**2

    def shape(self):
        """Complex velocity / (force / omega)."""
        q = np.sqrt(1j) * self.womersley
        return (1 - np.cosh(q * (2 * self.y / self.y[0, -1] - 1)) / np.cosh(q)) / 1j

    def fields(self, t):
        u = self.shape()
        return self.speed / abs(u).max() * (u * np.exp(1j * self.omega * t)).real, 0, 0

    def force(self):
        r, ru, re = [np.asarray(getattr(self.csolver, name)) for name in ('r', 'ru', 're')]
        amplitude = self.speed / abs(self.shape()).max() * self.omega
        impulse = amplitude * np.cos(self.omega * (self.time - self.cfg.dt / 2)) * self.cfg.dt
        re += impulse * ru + impulse**2 / 2 * r
        ru += impulse * r


class PlaneFlow(Flow):
    """Flows shown by their vorticity."""

    units = 1e6, 'µm', 'µs'

    def frame(self):
        return np.array(self.csolver.wz, dtype=np.float32)

    def draw(self, plt):
        fig, ax = plt.subplots(figsize=(6.4, 5.4))
        scale, length, duration = self.units
        vmax = abs(self.frames[0][1]).max()
        im = ax.pcolormesh(self.x * scale, self.y * scale, self.frames[0][1], cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='gouraud')
        fig.colorbar(im, label='vorticity [1/s]')
        ax.set(aspect='equal', xlabel=f'x [{length}]', ylabel=f'y [{length}]')
        if self.window:
            x, y, half = scale * self.x.mean(), scale * self.y.mean(), scale * self.window * self.step
            ax.set(xlim=(x - half, x + half), ylim=(y - half, y + half))

        def update(i):
            im.set_array(self.frames[i][1])
            ax.set_title(f'{self.title}, t = {scale * self.frames[i][0]:.1f} {duration}')

        return fig, update


class LambOseen(PlaneFlow):
    """Vortex that spreads under the effect of viscosity."""

    title = 'Lamb-Oseen vortex'
    window = 40
    radius = 8          # Initial radius of the core / step

    def fields(self, t):
        x, y = [ax - ax.mean() for ax in (self.x, self.y)]
        r2 = np.maximum(x**2 + y**2, 1e-30)
        rc0 = self.radius * self.step
        rc2 = rc0**2 + 4 * self.nu * t
        gamma = 2 * np.pi * rc0 * self.speed / 0.638
        omega = gamma / (2 * np.pi * r2) * -np.expm1(-r2 / rc2)

        # Pressure balances the centrifugal force
        r = np.linspace(0, np.sqrt(r2.max()), 5000)[1:]
        dp = (gamma / (2 * np.pi * r) * -np.expm1(-r**2 / rc2))**2 / r
        p = np.concatenate([[0], np.cumsum((dp[1:] + dp[:-1]) / 2 * np.diff(r))])
        self.core = r2 < (5 * rc0)**2
        return -omega * y, omega * x, self.density * np.interp(np.sqrt(r2), r, p - p[-1])


    def error(self):
        """The absorbing zones slow the fluid far from the vortex : only compare up to 5 initial radii."""
        differences = [abs(v - th) for v, th in zip(self.velocity(), self.fields(self.time)[:2])]
        return max(d[self.core].max() for d in differences) / self.speed


class TaylorGreen(PlaneFlow):
    """Periodic vortices that decrease under the effect of viscosity."""

    title = 'Taylor-Green vortices'

    def fields(self, t):
        k = 2 * np.pi / (self.step * self.x.shape[0])
        u = self.speed * np.exp(-2 * self.nu * k**2 * t)
        x, y = k * self.x, k * self.y
        return (u * np.sin(x) * np.cos(y), -u * np.cos(x) * np.sin(y),
                self.density * u**2 / 4 * (np.cos(2 * x) + np.cos(2 * y)))


class Cylinder(PlaneFlow):
    """Vortex street behind a cylinder in a uniform flow."""

    title = 'Flow around a cylinder'
    mach = 0.2
    sponge = 20         # Points of the outer zone where the uniform flow is imposed

    def __init__(self, cfg, msh, **kwargs):
        self.forces = []
        super().__init__(cfg, msh, **kwargs)

    def _check_boundary_layers(self):
        """No warning : the step is large near the outer boundary, where the uniform flow is imposed."""

    @property
    def diameter(self):
        """Diameter of the cylinder."""
        return 2 * np.hypot(self.x[0, 0], self.y[0, 0])

    @property
    def reynolds(self):
        """Reynolds number."""
        return self.speed * self.diameter / self.nu

    def fields(self, t):
        """Flow without viscosity, slowed near the wall, and slightly asymmetrical to trigger the vortices."""
        a, r, theta = self.diameter / 2, np.hypot(self.x, self.y), np.arctan2(self.y, self.x)
        wall = -np.expm1(-((r - a) / (0.2 * a))**2)
        ur = self.speed * (1 - (a / r)**2) * np.cos(theta)
        ut = -self.speed * (1 + (a / r)**2) * np.sin(theta) * wall
        swirl = 0.2 * self.speed * np.exp(-((self.x - 3 * a)**2 + self.y**2) / a**2) * wall
        vx, vy = ur * np.cos(theta) - ut * np.sin(theta), ur * np.sin(theta) + ut * np.cos(theta)
        return vx, vy + swirl, self.density / 2 * (self.speed**2 - vx**2 - vy**2) * wall

    def force(self):
        """Relax the fields toward the uniform flow far from the cylinder."""
        n, tp = self.sponge, self.cfg.tp
        rate = 0.05 * (np.arange(1, n + 1) / n)**2
        rate[-1] = 1
        target = dict(r=tp.rho0, ru=tp.rho0 * self.speed, rv=0, re=tp.p0 / (tp.gamma - 1) + tp.rho0 * self.speed**2 / 2)
        for name, value in target.items():
            field = np.asarray(getattr(self.csolver, name))[:, -n:]
            field -= rate * (field - value)

    def force_walls(self):
        self.force()

    def record(self):
        super().record()
        if self.cfg.sol.it % 20 == 0:
            theta = np.arctan2(self.y[:, 0], self.x[:, 0])
            p, w = np.asarray(self.csolver.p)[:, 0] - self.cfg.tp.p0, self.cfg.tp.mu * np.asarray(self.csolver.wz)[:, 0]
            scale = np.pi * self.diameter / len(p) / (self.density * self.speed**2 * self.diameter / 2)
            self.forces.append((self.time, scale * (-p * np.cos(theta) - w * np.sin(theta)).sum(),
                                scale * (-p * np.sin(theta) + w * np.cos(theta)).sum()))

    def coefficients(self):
        """Strouhal number, mean drag, and amplitude of the lift, over the last periods."""
        t, drag, lift = np.array(self.forces).T
        last = slice(len(t) * 2 // 3, None)
        t, drag, lift = t[last], drag[last], lift[last] - lift[last].mean()
        up = np.flatnonzero((lift[:-1] < 0) & (lift[1:] >= 0))
        if len(up) < 3:
            return np.nan, drag.mean(), abs(lift).max()
        zeros = t[up] - lift[up] * (t[up + 1] - t[up]) / (lift[up + 1] - lift[up])
        periods = slice(up[0], up[-1])
        frequency = (len(up) - 1) / (zeros[-1] - zeros[0])
        return frequency * self.diameter / self.speed, drag[periods].mean(), abs(lift[periods]).max()

    def report(self):
        strouhal, drag, lift = self.coefficients()
        return f'Re = {self.reynolds:.0f}: Strouhal number {strouhal:.3f}, drag coefficient {drag:.2f}, lift coefficient +/-{lift:.2f}'

    def draw(self, plt):
        # The grid is closed : repeat the first points
        x, y = [np.vstack([ax, ax[:1]]) / self.diameter for ax in (self.x, self.y)]
        vmax = 3 * self.speed / self.diameter
        fig, ax = plt.subplots(figsize=(8, 4))
        im = ax.pcolormesh(x, y, np.zeros_like(x), cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='gouraud')
        ax.fill(x[:, 0], y[:, 0], color='0.4')
        ax.set(aspect='equal', xlim=(-2, 10), ylim=(-3, 3), xlabel='x / D', ylabel='y / D')

        def update(i):
            t, w = self.frames[i]
            im.set_array(np.vstack([w, w[:1]]))
            ax.set_title(f'{self.title} (vorticity), Re = {self.reynolds:.0f}, t U / D = {t * self.speed / self.diameter:.0f}')

        return fig, update


class TaylorCouette(Flow):
    """Fluid between 2 cylinders. The inner one rotates."""

    title = 'Taylor-Couette flow'

    @property
    def radius(self):
        """Distance to the axis."""
        return np.hypot(self.x, self.y)

    def azimuthal(self):
        """Theoretical azimuthal velocity of the steady flow."""
        r, r1, r2 = self.radius, self.radius[0, 0], self.radius[0, -1]
        return self.speed * r1 / (r2**2 - r1**2) * (r2**2 / r - r)

    def fields(self, t):
        """Fluid at rest, then steady flow : the theory does not describe the transition."""
        u = self.azimuthal() * (t > 0)
        return -u * self.y / self.radius, u * self.x / self.radius, 0

    def force(self):
        x, y, r = self.x[:, 0], self.y[:, 0], self.radius[:, 0]
        self.move_wall(np.s_[:, 0], -self.speed * y / r, self.speed * x / r)

    def force_walls(self):
        self.force()

    def frame(self):
        vx, vy = self.velocity()
        return (vy * self.x - vx * self.y) / self.radius

    def draw(self, plt):
        r = self.radius[0] * 1e6
        x, y = [1e6 * np.vstack([ax, ax[:1]]) for ax in (self.x, self.y)]
        fig, (plane, profile) = plt.subplots(1, 2, figsize=(9.6, 4.8), layout='constrained')
        im = plane.pcolormesh(x, y, np.zeros_like(x), cmap='viridis', vmin=0, vmax=1, shading='gouraud')
        fig.colorbar(im, label='velocity / velocity of the inner cylinder', shrink=0.8)
        # Particles carried by the fluid
        rp = np.linspace(r[0], r[-1], 9)[1:-1]
        angles = np.array([np.zeros(7), np.full(7, np.pi)])
        particles, = plane.plot([], [], 'o', ms=4, color='w')
        mark, = plane.plot([], [], '-', lw=2, color='0.3')
        plane.set(aspect='equal', xlabel='x [µm]', ylabel='y [µm]')
        profile.plot(self.azimuthal()[0] / self.speed, r, 'k-', lw=1, label='theory (steady flow)')
        points, = profile.plot([], [], 'o', ms=4, color='tab:blue', label='nsfds3')
        profile.set(xlim=self.xlim, xlabel='velocity / velocity of the inner cylinder', ylabel='distance to the axis [µm]')
        profile.legend(loc='upper right')
        inner = [0]

        def update(i):
            t, u = self.frames[i]
            if i:
                dt = t - self.frames[i - 1][0]
                angles[:] += np.interp(rp, r, u[0]) / (rp * 1e-6) * dt
                inner[0] += self.speed / (r[0] * 1e-6) * dt
            im.set_array(np.vstack([u, u[:1]]) / self.speed)
            particles.set_data((rp * np.cos(angles)).ravel(), (rp * np.sin(angles)).ravel())
            mark.set_data([0, r[0] * np.cos(inner[0])], [0, r[0] * np.sin(inner[0])])
            points.set_data(u[0] / self.speed, r)
            fig.suptitle(f'{self.title}, t = {1e6 * t:.1f} µs')

        return fig, update


class Cavity(Flow):
    """Square cavity, whose lid moves. No exact solution : compared to the reference values of Ghia et al. (1982)."""

    title = 'Lid-driven cavity'
    tolerance = 0.03

    # Horizontal velocity on the vertical axis, and vertical velocity on the horizontal one (Reynolds number : 100)
    reference = (((0, 0.0547, 0.0625, 0.0703, 0.1016, 0.1719, 0.2813, 0.4531, 0.5,
                   0.6172, 0.7344, 0.8516, 0.9531, 0.9609, 0.9688, 0.9766, 1),
                  (0, -0.03717, -0.04192, -0.04775, -0.06434, -0.10150, -0.15662, -0.21090, -0.20581,
                   -0.13641, 0.00332, 0.23151, 0.68717, 0.73722, 0.78871, 0.84123, 1)),
                 ((0, 0.0625, 0.0703, 0.0781, 0.0938, 0.1563, 0.2266, 0.2344, 0.5,
                   0.8047, 0.8594, 0.9063, 0.9453, 0.9531, 0.9609, 0.9688, 1),
                  (0, 0.09233, 0.10091, 0.10890, 0.12317, 0.16077, 0.17507, 0.17527, 0.05454,
                   -0.24533, -0.22445, -0.16914, -0.10313, -0.08864, -0.07391, -0.05906, 0)))

    @property
    def reynolds(self):
        """Reynolds number."""
        return self.speed * self.y[0, -1] / self.nu

    def fields(self, t):
        return 0, 0, 0

    def force(self):
        self.move_wall(np.s_[1:-1, -1])

    def force_walls(self):
        self.force()

    def frame(self):
        return tuple(v.copy() for v in self.velocity())

    def profiles(self, vx, vy):
        """Velocities on the axes of the cavity / velocity of the lid."""
        n = len(vx) // 2
        return vx[n] / self.speed, vy[:, n] / self.speed

    def error(self):
        s = self.y[0] / self.y[0, -1]
        return max(abs(np.interp(pos, s, v) - ref).max() for (pos, ref), v in zip(self.reference, self.profiles(*self.velocity())))

    def report(self):
        return f'Re = {self.reynolds:.0f}: largest difference with Ghia et al.: {100 * self.error():.1f} % of the velocity of the lid'

    def draw(self, plt):
        s = self.y[0] / self.y[0, -1]
        fig, (plane, axis) = plt.subplots(1, 2, figsize=(9.6, 4.8), layout='constrained')
        im = plane.pcolormesh(s, s, np.zeros((len(s), len(s))), cmap='viridis', vmin=0, vmax=1, shading='gouraud')
        fig.colorbar(im, label='velocity / velocity of the lid', shrink=0.8)
        colors = 'tab:blue', 'tab:orange'
        lines = [axis.plot([], [], '-', color=c, label=label)[0] for c, label in zip(colors, ('vx on the vertical axis', 'vy on the horizontal axis'))]
        for (pos, ref), c in zip(self.reference, colors):
            axis.plot(pos, ref, 'o', ms=4, mfc='none', color=c)
        axis.plot([], [], 'o', ms=4, mfc='none', color='0.4', label='steady flow, Ghia et al.')
        axis.set(xlabel='position / width', ylabel='velocity / velocity of the lid', ylim=(-0.4, 1.05))
        axis.legend(loc='upper left')
        streams = []

        def update(i):
            t, (vx, vy) = self.frames[i]
            for artist in streams:
                artist.remove()
            streams.clear()
            im.set_array(np.hypot(vx, vy).T / self.speed)
            # Stream function : its contours are the streamlines
            psi = np.cumsum(vx, axis=1) / self.speed * (s[1] - s[0])
            levels = np.unique(np.concatenate([np.linspace(psi.min(), 0, 12)[1:-1], [psi.min() * 0.02]]))
            if psi.min() < -1e-4:
                streams.append(plane.contour(s, s, psi.T, levels=levels, colors='w', linewidths=0.7, linestyles='solid'))
            for line, v in zip(lines, self.profiles(vx, vy)):
                line.set_data(s, v)
            fig.suptitle(f'{self.title}, Re = {self.reynolds:.0f}, t U / L = {t * self.speed / self.y[0, -1]:.1f}')

        plane.set(aspect='equal', xlabel='x / L', ylabel='y / L')
        return fig, update


class KelvinHelmholtz(PlaneFlow):
    """Two opposite flows : their boundary is unstable, and rolls up into vortices that merge."""

    title = 'Kelvin-Helmholtz instability'
    mach = 0.2
    wavenumber = 0.4446     # Most unstable wavenumber * thickness of the shear layer
    growth = 0.1813         # Growth rate * thickness / speed at this Mach number (0.1897 without compressibility)
    units = 1e3, 'mm', 'ms'

    def __init__(self, cfg, msh, **kwargs):
        self.amplitudes = []
        super().__init__(cfg, msh, **kwargs)

    @property
    def k(self):
        """Wavenumber : there are 2 wavelengths in the domain."""
        return 4 * np.pi / (self.step * self.x.shape[0])

    def fields(self, t):
        """Shear layer slightly disturbed. The second wavelength makes the vortices merge."""
        thickness, y = self.wavenumber / self.k, self.y - self.y.mean()
        vx, vy = self.speed * np.tanh(y / thickness), 0
        for k, eps in ((self.k, 2e-3), (self.k / 2, 1e-3)):
            # Velocity deduced from a stream function : its divergence is null
            psi = eps * self.speed / k * np.exp(-(y / thickness)**2 / 4)
            vx = vx - y / thickness**2 / 2 * psi * np.cos(k * self.x)
            vy = vy + k * psi * np.sin(k * self.x)
        return vx, vy, 0

    def record(self):
        super().record()
        if self.cfg.sol.it % 10 == 0:
            vy = self.velocity()[1]
            line = vy[:, vy.shape[1] // 2]
            self.amplitudes.append((self.time, 2 * abs(np.fft.fft(line)[2]) / len(line) / self.speed))

    def measured_growth(self):
        """Growth rate of the disturbance * thickness / speed, while it is small."""
        t, a = np.array(self.amplitudes).T
        small = (a > 0.005) & (a < 0.03) & (np.arange(len(a)) < a.argmax())
        return np.polyfit(t[small], np.log(a[small]), 1)[0] * self.wavenumber / self.k / self.speed

    def error(self):
        return abs(self.measured_growth() / self.growth - 1)

    def report(self):
        return f'growth rate {self.measured_growth():.4f} (theory: {self.growth:.4f}, difference: {100 * self.error():.1f} %)'


class Sod(Flow):
    """Shock tube of Sod : gas under pressure suddenly released in a gas with a lower pressure."""

    title = 'Sod shock tube'
    ratios = 0.125, 0.1     # Density and pressure on the right / on the left

    def riemann(self, t):
        """Theoretical density, velocity, and pressure."""
        g, (r1, p1) = self.cfg.tp.gamma, (self.density, self.cfg.tp.p0)
        r5, p5 = r1 * self.ratios[0], p1 * self.ratios[1]
        c1 = np.sqrt(g * p1 / r1)
        a, b = 2 / (g + 1) / r5, (g - 1) / (g + 1) * p5

        def after_shock(p):
            return (p - p5) * np.sqrt(a / (p + b))

        def after_expansion(p):
            return 2 * c1 / (g - 1) * (1 - (p / p1)**((g - 1) / 2 / g))

        p3 = brentq(lambda p: after_shock(p) - after_expansion(p), p5, p1)
        u3, r3 = after_shock(p3), r1 * (p3 / p1)**(1 / g)
        m = (g - 1) / (g + 1)
        r4 = r5 * (p3 / p5 + m) / (m * p3 / p5 + 1)
        shock = r4 * u3 / (r4 - r5)
        s = (self.x - self.x.mean()) / t if t else np.where(self.x > self.x.mean(), np.inf, -np.inf)
        u = np.where(s < -c1, 0, 2 / (g + 1) * (c1 + np.where(np.isfinite(s), s, 0)))
        c = c1 - (g - 1) / 2 * u
        zones = [s < -c1, s < u3 - np.sqrt(g * p3 / r3), s < u3, s < shock]
        return (np.select(zones, [r1, r1 * (c / c1)**(2 / (g - 1)), r3, r4], r5),
                np.select(zones, [0, u, u3, u3], 0),
                np.select(zones, [p1, p1 * (c / c1)**(2 * g / (g - 1)), p3, p3], p5))

    def fields(self, t):
        _, u, p = self.riemann(t)
        return u, 0, p - self.cfg.tp.p0

    def prepare(self):
        """Density is not deduced from pressure."""
        np.asarray(self.csolver.r)[:] = self.riemann(0)[0]

    def state(self):
        """Computed density, velocity, and pressure."""
        return np.asarray(self.csolver.r), self.velocity()[0], np.asarray(self.csolver.p)

    def frame(self):
        return [v.copy() for v in self.state()]

    def error(self):
        """Mean difference of density / density on the left (there are always differences at the discontinuities)."""
        return abs(self.state()[0] - self.riemann(self.time)[0]).mean() / self.density

    def report(self):
        return f'mean difference of density with the theory: {100 * self.error():.2f} % of the largest density'

    def draw(self, plt):
        x, scales = self.x[:, 0] / self.x[-1, 0], (self.density, self.cfg.tp.c0, self.cfg.tp.p0)
        fig, (tube, *axes) = plt.subplots(4, 1, figsize=(6.4, 7.2), sharex=True, layout='constrained', height_ratios=(1, 2, 2, 2))
        im = tube.pcolormesh(x, self.y[0] / self.x[-1, 0], np.zeros(self.x.T.shape), cmap='viridis', vmin=0, vmax=1, shading='gouraud')
        fig.colorbar(im, ax=tube, label='density / left', location='top', aspect=40)
        tube.set(yticks=[], ylabel='tube')
        theory = [ax.plot([], [], 'k-', lw=1, label='theory')[0] for ax in axes]
        lines = [ax.plot([], [], '.', ms=3, color='tab:blue', label='nsfds3')[0] for ax in axes]
        for ax, label in zip(axes, ('density / left', 'velocity / c0', 'pressure / left')):
            ax.set(xlim=(0, 1), ylim=(-0.05, 1.1), ylabel=label)
        axes[0].legend(loc='upper right')
        axes[-1].set_xlabel('x / length')

        def update(i):
            t, values = self.frames[i]
            im.set_array(values[0].T / self.density)
            for line, exact, v, th, scale in zip(lines, theory, values, self.riemann(t), scales):
                line.set_data(x, v[:, 0] / scale)
                exact.set_data(x, th[:, 0] / scale)
            fig.suptitle(f'{self.title}, t = {1e3 * t:.2f} ms')

        return fig, update


FLOWS = dict(poiseuille=Poiseuille, couette=Couette, rayleigh=Rayleigh, lamb_oseen=LambOseen, taylor_green=TaylorGreen, cylinder=Cylinder,
             oscillating_plate=OscillatingPlate, womersley=Womersley, taylor_couette=TaylorCouette, cavity=Cavity,
             kelvin_helmholtz=KelvinHelmholtz, sod=Sod)


def simulate(path, **kwargs):
    """Run the simulation described by a .conf file."""
    cfg = CfgSetup(path)
    flow = FLOWS[pathlib.Path(path).stem](cfg, build_mesh(cfg), **kwargs)
    flow.run()
    return flow


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Classical flows of fluid mechanics')
    parser.add_argument('conf', help='path to one of the .conf files')
    parser.add_argument('--movie', action='store_true', help='make a movie next to the .conf file (requires ffmpeg)')
    args = parser.parse_args()

    result = simulate(args.conf)
    print(f'{result.title} : {result.report()}')
    if args.movie:
        result.movie(pathlib.Path(args.conf).with_suffix('.mp4'))
