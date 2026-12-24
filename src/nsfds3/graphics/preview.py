"""Drawing of the immersed obstacles, their trajectories, and what is wrong with them, before the simulation."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from rich import print
from rich.markup import escape

from nsfds3.solver.immersed import Placement

ADVISED = 20            # Points per wavelength
ADVISED_TURNING = 40    # The sound of an obstacle that turns only comes from its ends
COPIES = 8              # Positions drawn for each moving obstacle


def highest_frequency(cfg):
    """Highest frequency of the sources and of the motions, in Hz. 0 if there is none."""
    sources = [s._f for s in cfg.src if isinstance(s._f, (int, float))]
    motions = [float(s.motion.frequency) for s in cfg.geo.immersed.shapes if s.motion]
    return max(map(abs, sources + motions), default=0)


def describe(cfg, msh, placement):
    """Description of the simulation: list of sentences, and list of advices."""
    c0, step = placement.c0, min(msh.steps)
    size = [axis[last] - axis[first] for axis, (first, last) in zip((msh.x, msh.y), useful(msh))]
    unit = lambda value: f'{value:.4g} m'
    text = [f'Domain: {unit(size[0])} x {unit(size[1])}' + (', without the absorbing zones' if 'A' in msh.bc else ''),
            f'Grid: {msh.shape[0]} x {msh.shape[1]} points, steps of {unit(step)}',
            f'Duration: {cfg.sol.nt * cfg.seconds * 1e3:.4g} ms, {cfg.sol.nt} iterations']
    frequency, advices = highest_frequency(cfg), []
    if frequency:
        points = c0 / frequency / step
        text.insert(2, f'Highest frequency: {frequency:.5g} Hz, {points:.3g} points per wavelength')
        turning = any(placement.turns)
        advised = ADVISED_TURNING if turning else ADVISED
        if points < 0.98 * advised:
            advices.append(f'at least {advised} points per wavelength are advised' + (' to compute the sound made by an obstacle that turns' if turning and points >= 0.98 * ADVISED else '')
                           + f': steps of {c0 / frequency / advised:.2g} m')
    return text, advices


def useful(msh):
    """First and last points of each axis, without the absorbing zones."""
    return [(msh.bz_n * (msh.bc[2 * i] == 'A'), n - 1 - msh.bz_n * (msh.bc[2 * i + 1] == 'A')) for i, n in enumerate(msh.shape)]


def draw(cfg, msh, placement=None):
    """Figure of the obstacles and of their trajectories. The first position is gray, the next ones are only outlined, and what is wrong is red."""
    placement = placement or Placement(cfg, msh)
    text, advices = describe(cfg, msh, placement)
    fig, ax = plt.subplots(figsize=(11, 7.5), layout='constrained')
    x, y = np.asarray(msh.x), np.asarray(msh.y)
    (i0, i1), (j0, j1) = useful(msh)

    ax.set_facecolor('0.88' if 'A' in msh.bc else 'w')      # Absorbing zones
    ax.add_patch(Rectangle((x[i0], y[j0]), x[i1] - x[i0], y[j1] - y[j0], facecolor='w', edgecolor='0.5', linewidth=1, zorder=1))
    for obstacle in msh.obstacles:
        (a, b), (c, d) = obstacle.cn
        ax.add_patch(Rectangle((x[a], y[c]), x[b] - x[a], y[d] - y[c], facecolor='0.35', zorder=3))

    wrong = {n: [p for p in placement.problems if n in p.shapes] for n in range(len(placement.shapes))}
    for n, (points, path, shape) in enumerate(zip(placement.points, placement.paths, placement.shapes)):
        color = '#c62828' if wrong[n] else '#1565c0'
        if shape.motion:
            for k in np.unique(np.linspace(0, len(points) - 1, COPIES).astype(int))[1:]:
                ax.fill(*points[k].T, facecolor='none', edgecolor=color, linewidth=1, alpha=0.45, zorder=4)
            ax.plot(*path[:2], color=color, linewidth=1.2, linestyle='--', zorder=6)
            if np.hypot(*np.ptp(path[:2], axis=1)) > 3 * placement.step:
                k = max(len(points) // 2, 1)
                ax.annotate('', path[:2, k], path[:2, k - 1], arrowprops=dict(arrowstyle='-|>', color=color, mutation_scale=16), zorder=7)
        ax.fill(*points[0].T, facecolor='#ef9a9a' if wrong[n] else '0.8', edgecolor=color, linewidth=1.8, zorder=5)
        for time in {p.time for p in wrong[n] if p.time}:
            ax.plot(*np.vstack([points[k := int(np.argmin(abs(placement.times - time)))], points[k][:1]]).T, color=color, linewidth=1.8, zorder=6)
        ax.text(*points[0].mean(0), str(n + 1), ha='center', va='center', weight='bold', color=color, zorder=8)

    # Absorbing zones are stretched: only their beginning is drawn, more if an obstacle goes there
    around = 0.08 * max(x[i1] - x[i0], y[j1] - y[j0])
    ends = np.vstack([p.reshape(-1, 2) for p in placement.points])
    low = np.minimum(ends.min(0), (x[i0], y[j0])) - around
    high = np.maximum(ends.max(0), (x[i1], y[j1])) + around
    if 'A' in msh.bc:
        ax.text(x[i0], low[1] + 0.35 * around, 'gray: absorbing zone', va='center', color='0.35', fontsize=9, zorder=9)
    grid = [(np.array([s.origin for s in cfg.src if len(s.origin)]), '*', 'source', '#ef6c00', 13), (np.array([p for p in cfg.prb if len(p)]), 'o', 'probe', '#2e7d32', 6)]
    for indices, marker, label, color, width in grid:
        if len(indices):
            ax.plot(x[indices[:, 0]], y[indices[:, 1]], marker, color=color, markersize=width, label=label, zorder=9)
    frequency = highest_frequency(cfg)
    if frequency:
        length = placement.c0 / frequency
        ax.plot([x[i1] - length, x[i1]], [low[1] + 0.35 * around] * 2, color='k', linewidth=4, solid_capstyle='butt', zorder=9)
        ax.text(x[i1] - length - 0.2 * around, low[1] + 0.35 * around, f'wavelength: {length:.3g} m', ha='right', va='center', fontsize=9, zorder=9)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc='upper right', fontsize=9).set_zorder(10)
    ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), aspect=1, xlabel='$x$ [m]', ylabel='$y$ [m]')
    ax.set_title('\n'.join((' — '.join(text[:2]), ' — '.join(text[2:]))), fontsize=10)
    notes = [p.message for p in placement.problems] + advices
    if notes:
        fig.supxlabel('\n'.join(notes), color='#c62828' if placement.problems else '#ef6c00', fontsize=9, wrap=True)
    return fig


def preview(cfg, msh):
    """Describe the simulation in the terminal, and draw the obstacles."""
    placement = Placement(cfg, msh)
    text, advices = describe(cfg, msh, placement)
    print('\n'.join(text))
    for advice in advices:
        print(f'[bold yellow]Advice[/]: {escape(advice)}')
    for problem in placement.problems:
        print(f'[bold red]Problem[/]: {escape(problem.message)}')
    if not placement.problems:
        print('[bold green]The obstacles are well placed.[/]')
    draw(cfg, msh, placement)
    plt.show()
