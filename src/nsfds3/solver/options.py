"""
Options of the configuration file: the only list of their names, types and default values. They are read, checked and written from it.
"""

from operator import attrgetter
from typing import Any, NamedTuple


class Option(NamedTuple):
    """Option of the configuration file.

    Parameters
    ----------
    kind: str
        'str', 'boolean', 'int', 'float', or 'lit' for any Python literal
    default:
        Value if the option is not given. Some of them depend on other options: see :py:class:`nsfds3.solver.CfgSetup`
    attribute: str, optional
        Attribute of the configuration that is written in the file. None if the option is written in another way, or deduced from others
    """

    kind: str
    default: Any = None
    attribute: str | None = None


class Section:
    """Values of a section of the configuration file. They are only converted when they are used."""

    def __init__(self, values, options):
        self._values = values
        self._options = options

    def get(self, name, default):
        """Value of an option whose default value depends on other ones."""
        kind = self._options[name].kind
        return getattr(self._values, 'get' if kind == 'str' else f'get{kind}')(name, default)

    def __getitem__(self, name):
        return self.get(name, self._options[name].default)

    def given(self, name):
        """Report whether an option is in the file, with a value."""
        return self._values.get(name, None) is not None


def written(cfg, option):
    """Value of an option of this configuration, as written in the file."""
    return str(attrgetter(option.attribute)(cfg))


SIDES = ('left', 'right', 'front', 'back', 'bottom', 'top')

# In the order of the written files
OPTIONS = {
    'general': {
        'version': Option('str', '0.1.0', 'version'),
        'quiet': Option('boolean', False, 'quiet'),
        'mp': Option('boolean', True, 'mp')},
    'files': {
        'directory': Option('str', 'data/'),
        'name': Option('str', None, 'files.name'),                      # Name of the configuration file
        'overwrite': Option('boolean', False, 'files.overwrite')},
    'thermophysic': {
        'medium': Option('str', 'air', 'tp.medium'),
        'norm': Option('boolean', False, 'tp.norm'),
        'relaxation': Option('boolean', False, 'relaxation'),
        'humidity': Option('float', 50., 'humidity'),
        'rho0': Option('float', 1.2, 'tp._rho0'),                       # 998.2 in water
        'T0': Option('float', 20.),
        'gamma': Option('float', 1.4, 'tp.gamma')},                     # 7.15 in water
    'geometry': {
        'free': Option('boolean', True, 'geo.free'),
        'force': Option('boolean', False, 'geo.force'),
        'file': Option('lit', None, 'geo.file'),
        'name': Option('lit', None, 'geo.name'),
        'kwargs': Option('lit', None, 'geo.kwargs'),
        'obstacles': Option('lit'),
        'immersed': Option('lit', None, 'geo.immersed'),
        'curvname': Option('lit', None, 'geo.curvname'),
        'bc': Option('str', 'WWWWWW', 'geo._bc'),
        'shape': Option('lit', (128, 96, 32), 'geo._shape'),
        'origin': Option('lit', None, 'geo._origin'),
        'steps': Option('lit', (1., 1., 1.), 'geo._steps'),
        'size': Option('lit'),                                          # With the 2 next ones, replaces shape, steps and origin
        'frequency': Option('float', 0.),
        'points per wavelength': Option('float', 20.),
        'flat': Option('lit', None, 'geo.flat'),
        'stretch': Option('lit', None, 'geo.stretch'),
        'bz grid points': Option('int', 20, 'geo.bz_n'),
        'bz filter order': Option('float', 3., 'geo.bz_filter_order'),
        'bz stretch order': Option('float', 3., 'geo.bz_stretch_order'),
        'bz stretch factor': Option('float', 2., 'geo.bz_stretch_factor')},
    'sources': {
        'on': Option('lit', True, 'src.on'),
        'origin': Option('lit', None, 'src._origin'),                   # Center of the grid
        'positions': Option('lit'),                                     # Replaces origin
        'S0': Option('lit', (), 'src.S0'),
        'Bx': Option('lit', (), 'src.Bx'),
        'By': Option('lit', (), 'src.By'),
        'Bz': Option('lit', (), 'src.Bz'),
        'kx': Option('lit', (), 'src.kx'),
        'ky': Option('lit', (), 'src.ky'),
        'kz': Option('lit', (), 'src.kz'),
        'k': Option('lit', (), 'src.k'),
        'R': Option('lit', (), 'src.Rx'),
        'evolution': Option('lit', ())},
    'flow': {
        'velocity': Option('lit', None, 'flow.velocity'),
        'acceleration': Option('lit', None, 'flow.acceleration'),
        'acceleration frequency': Option('float', 0., 'flow.acceleration_frequency'),
        'walls': Option('lit'),
        'walls frequency': Option('float', 0., 'flow.walls_frequency'),
        'initial': Option('lit', None, 'flow.initial')},
    'jet': {
        'velocity': Option('float', 0., 'jet.velocity'),
        'radius': Option('float', 0., 'jet.radius'),
        'center': Option('lit', None, 'jet.center'),
        'thickness': Option('lit', None, 'jet.thickness'),
        'temperature': Option('lit', None, 'jet.temperature'),
        'pressure': Option('float', 1., 'jet.pressure'),
        'excitation': Option('float', 0.02, 'jet.excitation'),
        'plane': Option('boolean', False, 'jet.plane')},
    'atmosphere': {
        'gravity': Option('float', 0., 'atmosphere.gravity'),
        'celerity': Option('lit', None, 'atmosphere.celerity'),
        'wind': Option('lit', None, 'atmosphere.wind'),
        'crosswind': Option('lit', None, 'atmosphere.crosswind'),
        'mass source': Option('boolean', True, 'atmosphere.mass_source'),
        'shock strength': Option('float', 0.25, 'atmosphere.shock_strength'),
        'window velocity': Option('float', 0., 'atmosphere.window_velocity'),
        'window start': Option('float', 0., 'atmosphere.window_start')},
    'impedance': {
        **{side: Option('lit') for side in SIDES},
        'obstacles': Option('lit')},
    'probes': {
        'variables': Option('lit', (), 'prb.vars'),
        'locations': Option('lit', (), 'prb._locs'),
        'positions': Option('lit')},                                    # Replaces locations
    'averages': {
        'frequency': Option('float', 0., 'avg.frequency'),
        'periods': Option('int', 1, 'avg.periods'),
        'start': Option('int', 0, 'avg.start')},
    'solver': {
        'resume': Option('boolean', False, 'sol.resume'),
        'timings': Option('boolean', False, 'sol.timings'),
        'nt': Option('int', 50, 'sol.nt'),
        'duration': Option('float', 0.),                                # Replaces nt
        'ns': Option('int', 10, 'sol.ns'),
        'cfl': Option('float', 0.5, 'sol.cfl'),
        'save fields': Option('boolean', True, 'sol.save'),
        'save pressure': Option('boolean', True, 'sol.save_p'),
        'viscous fluxes': Option('boolean', True, 'sol.vsc'),
        'isothermal walls': Option('boolean', False, 'sol.iso'),
        'wall losses': Option('boolean', False, 'sol.losses'),
        'selective filter low-dissipation': Option('boolean', False, 'sol.flt_ld'),    # True with les
        'vorticity': Option('boolean', True, 'sol.vrt'),
        'shock capture': Option('boolean', True, 'sol.cpt'),
        'les': Option('boolean', False, 'sol.les'),
        'selective filter': Option('boolean', True, 'sol.flt'),
        'selective filter n-strength': Option('float', 0.4, 'sol.xnu_n'),           # 0.99 with les
        'selective filter 0-strength': Option('float', 0.01, 'sol.xnu_0'),
        'nan_check': Option('boolean', True, 'sol.nan_check')},
    'graphics': {
        'figures': Option('boolean', True, 'gra.fig'),
        'probes': Option('boolean', True, 'gra.prb'),
        'bz': Option('boolean', True, 'gra.bz'),
        'bc': Option('boolean', True, 'gra.bc'),
        'fps': Option('int', 24, 'gra.fps')}}

# Options of the previous versions, without any effect
OBSOLETE = {('sources', 'type'), ('solver', 'mp')}


# Options that change the results, and that can be modified when a simulation is resumed
RESUMABLE = {
    'thermophysic': ('relaxation', 'humidity'),
    'sources': ('on', 'origin', 'S0', 'Bx', 'By', 'Bz', 'kx', 'ky', 'kz', 'k', 'R', 'evolution'),
    'impedance': (*SIDES, 'obstacles'),
    'averages': ('frequency', 'periods', 'start'),
    'solver': ('viscous fluxes', 'isothermal walls', 'wall losses', 'shock capture', 'les', 'selective filter', 'selective filter n-strength',
               'selective filter 0-strength', 'selective filter low-dissipation')}

# Options with which a simulation can not be resumed if they are modified. Results do not depend on the other ones
FIXED = {
    'geometry': tuple(name for name in OPTIONS['geometry'] if name not in ('free', 'force')),
    'thermophysic': ('medium', 'norm', 'rho0', 'T0', 'gamma'),
    'solver': ('ns', 'cfl'),
    **{section: tuple(OPTIONS[section]) for section in ('flow', 'jet', 'atmosphere', 'probes')}}


def read_section(cfg, name):
    """Values of a section of a `ConfigParser`."""
    return Section(cfg[name], OPTIONS[name])
