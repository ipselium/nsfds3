"""Walls with an impedance: absorbing materials, liners, panels...

Z = p / v, where v is the velocity that enters the material (convention: exp(+i omega t)). The reaction is local: sound does not
propagate along the wall inside the material. Without flow along the wall.

The admittance 1 / Z is written as direct + sum(residues / (i omega - poles)): each pole is a memory of the wall.
"""

import numpy as np
from rich import print

from nsfds3.solver.options import SIDES


class Material:
    """Impedance of a wall. Two kinds of materials:

    - {'resistance': R, 'mass': M, 'stiffness': K}: Z = R + i omega M + K / (i omega), in Pa.s/m, kg/m2 and Pa/m.
      Each of them is optional, but there must be a resistance or a mass.
    - {'resistivity': s, 'thickness': d}: layer of porous material on a rigid wall, in Pa.s/m2 and m, with the model of Miki [1]_.

    References
    ----------
    .. [1] Y. Miki, "Acoustical properties of porous materials - Modifications of Delany-Bazley models",
           Journal of the Acoustical Society of Japan (E), Volume 11, Issue 1, 1990, Pages 19-24.
    """

    KINDS = (('resistance', 'mass', 'stiffness'), ('resistivity', 'thickness'))

    def __init__(self, values):
        if not isinstance(values, dict) or not values:
            raise ValueError("impedance: a material must be given as {'resistance': 400.}, or {'resistivity': 10000., 'thickness': 0.05}")
        self.values = values
        self.porous = 'resistivity' in values or 'thickness' in values
        names = self.KINDS[self.porous]
        for name, value in values.items():
            if name not in names:
                raise ValueError(f'impedance: {name} is unknown, or can not be used here. Expected: {", ".join(names)}')
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < np.inf:
                raise ValueError(f'impedance: {name} must be a positive number')
        if self.porous and not all(values.get(name) for name in names):
            raise ValueError('impedance: resistivity and thickness are both needed')
        if not self.porous and not (values.get('resistance') or values.get('mass')):
            raise ValueError('impedance: a resistance or a mass is needed')

    def __eq__(self, other):
        return isinstance(other, Material) and self.values == other.values

    def __repr__(self):
        return str(self.values)

    def admittance(self, omega, tp):
        """Exact admittance at the angular frequency omega. If the fluid is normalized, so are they: the material is always in SI units."""
        if tp.norm:
            return tp._rho0 * tp._c0 * self._admittance(np.asarray(omega) * tp._c0, tp)
        return self._admittance(omega, tp)

    def _admittance(self, omega, tp):
        s = 1j * np.asarray(omega)
        if not self.porous:
            r, m, k = [self.values.get(name, 0.) for name in self.KINDS[0]]
            return s / (m * s**2 + r * s + k)
        ratio = np.asarray(omega) / (2 * np.pi * self.values['resistivity'])
        impedance = tp._rho0 * tp._c0 * (1 + 0.0699 * ratio**-0.632 - 0.107j * ratio**-0.632)
        wavenumber = omega / tp._c0 * (1 + 0.109 * ratio**-0.618 - 0.160j * ratio**-0.618)
        return 1j * np.tan(wavenumber * self.values['thickness']) / impedance

    def rational(self, tp, dt, fmax):
        """Poles, residues, and direct part of the admittance, for the frequencies described by the grid."""
        if tp.norm:
            poles, residues, direct = self._rational(tp, dt / tp._c0, fmax * tp._c0)
            return poles / tp._c0, residues * tp._rho0, direct * tp._rho0 * tp._c0
        return self._rational(tp, dt, fmax)

    def _rational(self, tp, dt, fmax):
        if self.porous:
            band, scale = 2 * np.pi * fmax * np.array([1e-3, 2]), tp._rho0 * tp._c0
            omega = np.linspace(*band, 500)

            def target(w):
                # The trapezoidal rule gives at the frequency 2 / dt * atan(w * dt / 2) the value of the fit at w
                return self._admittance(2 / dt * np.arctan(w * dt / 2), tp)

            exact, best = target(omega), np.inf
            for number in range(8, 26, 4):
                found = fit(target, band, scale, number)
                value = found[2] + (found[1] / (1j * omega[:, None] - found[0])).sum(axis=1)
                # Error on the reflection coefficient
                error = abs(2 * scale * (value - exact) / (1 + scale * value) / (1 + scale * exact)).max()
                if error < best:
                    best, (poles, residues, direct) = error, found
                if best < 0.005:
                    break
            if best > 0.02:
                print(f'[bold bright_magenta]Warning : the reflection on {self} is approximated with an error of up to {best:.0%} '
                      f'below {2 * fmax:.0f} Hz.')
        else:
            r, m, k = [self.values.get(name, 0.) for name in self.KINDS[0]]
            if m == 0:
                poles, residues, direct = np.array([-k / r]), np.array([-k / r**2]), 1 / r
            elif r == k == 0:
                poles, residues, direct = np.array([0.]), np.array([1 / m]), 0.
            else:
                gap = np.sqrt(complex(r**2 - 4 * k * m))
                if abs(gap) < 1e-6 * (r + np.sqrt(k * m)):      # Double pole: slightly moved
                    gap = 1e-6 * (r + np.sqrt(k * m))
                poles = np.array([-r + gap, -r - gap]) / (2 * m)
                residues, direct = poles * np.array([1, -1]) / gap, 0.
        used = residues != 0
        return poles[used], residues[used], direct


def trapezoidal(poles, dt):
    """Trapezoidal rule for the memories of a wall: m[n+1] = decay * m[n] + gain * (p[n] + p[n+1]).

    The mean of m[n] and m[n+1] is mean * m[n] + gain * (p[n] + p[n+1]) / 2.

    Returns
    -------
    decay, gain, mean
        Coefficients, for each pole
    """
    half = poles * dt / 2
    return (1 + half) / (1 - half), dt / 2 / (1 - half), 1 / (1 - half)


def discrete_admittance(poles, residues, direct, dt, cfl):
    """Admittance of the wall computed by the solver: its immediate part, and its largest value below 20 points per wavelength."""
    decay, gain, _ = trapezoidal(poles, dt)
    shift = np.exp(1j * np.linspace(0.1 * np.pi * min(cfl, 1), np.pi, 2000))[:, None]
    values = direct + (residues * gain * (shift + 1) / (shift - decay)).sum(axis=1)
    return float(direct + (residues * gain).sum().real), float(abs(values).max())


def fit(function, band, scale, number=8, iterations=25):
    """Rational approximation of an admittance (vector fitting), whose real part is positive at all frequencies.

    Parameters
    ----------
    function: callable
        Admittance, function of the angular frequency
    band: tuple
        First and last angular frequencies
    scale: float
        Impedance of the fluid: the error on the reflection coefficient is minimized
    number: int
        Number of poles
    """
    omega = np.logspace(*np.log10(band), 400)
    s, target = 1j * omega, function(omega)
    weight = scale / abs(1 + scale * target)**2 + 0.02 / abs(target)

    def basis(poles):
        """Real unknowns: pairs of conjugate poles give 2 functions."""
        out, i = [], 0
        while i < len(poles):
            if abs(poles[i].imag) > 1e-9 * abs(poles[i]):
                a, b = 1 / (s - poles[i]), 1 / (s - poles[i].conjugate())
                out += [a + b, 1j * (a - b)]
                i += 2
            else:
                out.append(1 / (s - poles[i]))
                i += 1
        return np.array(out).T

    def solve(matrix, values):
        scales = np.linalg.norm(matrix, axis=0)
        solution, *_ = np.linalg.lstsq(np.vstack([matrix.real, matrix.imag]) / scales, np.concatenate([values.real, values.imag]), rcond=None)
        return solution / scales

    def ordered(poles):
        """Stable poles, each one with a negative imaginary part following its conjugate."""
        poles = -abs(poles.real) + 1j * poles.imag
        real = abs(poles.imag) <= 1e-9 * abs(poles)
        pairs = poles[~real & (poles.imag > 0)]
        return np.concatenate([poles[real].real + 0j, np.column_stack([pairs, pairs.conjugate()]).ravel()])

    centers = np.logspace(np.log10(band[1]) - 1.5, np.log10(band[1]), number // 2)
    poles = ordered(np.concatenate([-0.1 * centers + 1j * centers, -0.1 * centers - 1j * centers]))
    for _ in range(iterations):
        functions = basis(poles)
        matrix = np.column_stack([functions, np.ones(len(s)), -target[:, None] * functions]) * weight[:, None]
        change = solve(matrix, target * weight)[len(poles) + 1:]
        # New poles: zeros of the common denominator
        dynamic, ones, i = np.zeros((len(poles), ) * 2), np.zeros(len(poles)), 0
        while i < len(poles):
            if poles[i].imag:
                dynamic[i:i + 2, i:i + 2] = [[poles[i].real, poles[i].imag], [-poles[i].imag, poles[i].real]]
                ones[i] = 2
                i += 2
            else:
                dynamic[i, i], ones[i] = poles[i].real, 1
                i += 1
        poles = ordered(np.linalg.eigvals(dynamic - np.outer(ones, change)))

    solution = solve(np.column_stack([basis(poles), np.ones(len(s))]) * weight[:, None], target * weight)
    residues, i = solution[:-1].astype(complex), 0
    while i < len(poles):
        if poles[i].imag:
            residues[i:i + 2] = solution[i] + 1j * solution[i + 1], solution[i] - 1j * solution[i + 1]
            i += 2
        else:
            i += 1

    # The wall must not give energy, including at the frequencies that are not used
    every = np.concatenate([[0.], np.logspace(np.log10(band[0]) - 2, np.log10(band[1]) + 3, 4000)])
    lowest = (solution[-1] + (residues / (1j * every[:, None] - poles)).sum(axis=1)).real.min()
    return poles, residues, float(solution[-1] - min(lowest, 0))


def read_materials(value, sides):
    """Material of an obstacle, or dictionary of the materials of its faces: {'left': material, 'top': material...}."""
    if value is None:
        return None
    if not isinstance(value, dict) or not any(name in SIDES for name in value):
        return Material(value)
    if wrong := [name for name in value if name not in sides]:
        raise ValueError(f'impedance: {wrong[0]} is not a face of an obstacle. Expected: {", ".join(sides)}')
    return {side: Material(material) for side, material in value.items() if material is not None}


class Impedance:
    """Section `[impedance]` of the configuration.

    Parameters
    ----------
    sides: dict
        Materials of the sides of the domain: {'left'|'right'|'front'|'back'|'bottom'|'top': material, ...}
    obstacles: dict, list or tuple, optional
        Material of all the obstacles, or one material (or None: rigid) for each obstacle. Instead of a material, a dictionary
        gives those of the faces: {'left': material, 'top': material...}. The other faces are rigid
    geo: Geometry
        Geometry of the simulation
    vsc: bool
        Whether viscous fluxes are computed or not
    """

    # Largest reactions during a time step: admittances * rho0 * c0 * cfl, measured with random fields in rooms with obstacles.
    # RESONANT is used instead of INSTANT if the largest admittance at the frequencies that the grid can carry is higher than PEAK
    INSTANT, RESONANT, PEAK, LOSSLESS = 1.5, 1.05, 5., 0.18

    def __init__(self, sides=None, obstacles=None, geo=None, vsc=False):
        self.sides = {side: Material(value) for side, value in (sides or {}).items() if value is not None}
        for side in self.sides:
            if side not in SIDES[:2 * len(geo.shape)] or geo.bc[SIDES.index(side)] != 'W':
                raise ValueError(f'impedance: {side} is not a wall')
        self.ndim, number = len(geo.shape), len(geo.obstacles)
        if isinstance(obstacles, (tuple, list)):
            if len(obstacles) != number:
                raise ValueError(f'impedance: {number} materials expected, one for each obstacle')
        else:
            obstacles = [obstacles] * number
        self.obstacles = [read_materials(value, SIDES[:2 * self.ndim]) for value in obstacles]
        if self and vsc:
            raise ValueError('impedance: not available with `viscous fluxes = True`')

    def __bool__(self):
        return bool(self.sides) or any(self.obstacles)

    @property
    def materials(self):
        """All the materials, once each."""
        faces = [m for value in self.obstacles if value for m in (value.values() if isinstance(value, dict) else [value])]
        return list({str(m): m for m in (*self.sides.values(), *faces)}.values())

    def __eq__(self, other):
        return isinstance(other, Impedance) and (self.sides, self.obstacles) == (other.sides, other.obstacles)

    def __str__(self):
        s = '\n[Impedance]'
        for side, material in self.sides.items():
            s += f'\n\t- {side:<10}: {material}'
        for n, material in enumerate(self.obstacles):
            s += f'\n\t- obstacle {n + 1}: {material}' if material else ''
        return s

    def check(self, tp, dt, cfl, fmax, refinement=1.):
        """The solver diverges if a wall reacts too strongly during a time step. The effects of the walls add up at the corners.
        On curvilinear grids, `refinement` is the ratio between the smallest step and the distance of the first points to the walls."""
        number = self.ndim if any(self.obstacles) else len({SIDES.index(side) // 2 for side in self.sides})
        scale = number * refinement * tp.rho0 * tp.c0 * cfl
        for material in self.materials:
            instant, peak = discrete_admittance(*material.rational(tp, dt, fmax), dt, cfl)
            limit = self.RESONANT if peak * scale > self.PEAK else self.INSTANT
            if not material.porous and material.values.get('resistance', 0) < 0.05 * tp._rho0 * tp._c0:
                limit = self.LOSSLESS       # Almost nothing takes energy: more sensitive
            ratio = instant * scale / limit
            if ratio > 1:
                advice = 'a thicker or more resistive layer' if material.porous else 'a larger resistance or mass'
                raise ValueError(f'impedance: {material} is too low for this time step, and the simulation would diverge. '
                                 f'Use cfl = {np.floor(100 * cfl / ratio) / 100:.2f} or less, or {advice}')

    def material(self, msh, axis, normal, location):
        """Material of a wall of the solver, None if it is rigid."""
        for obstacle, material in zip(msh.obstacles, self.obstacles):
            for face in obstacle.faces:
                if (face.axis, face.normal) == (axis, normal) and tuple(tuple(c) for c in face.cn) == location:
                    return material.get(face.side) if isinstance(material, dict) else material
        return self.sides.get(SIDES[2 * axis + (normal == -1)])
