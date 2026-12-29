"""
FastSwarm.py - the same model, computed faster (CPU). Results are bit-identical.

    from library import FastSwarm
    FastSwarm.enable()      # from here on every swarm in this process uses the fast functions
    FastSwarm.disable()     # back to the original functions

No existing file is changed. enable() replaces six functions of the existing modules by the
versions below; the swarm classes, the order of the updates and the random draws stay the same.
Checked by SCRIPT_Fast_Check.py, which compares both versions exactly.

WHAT IS FASTER, AND WHY THE NUMBERS STAY THE SAME
-------------------------------------------------
* make_impulse_response: all pulses at once instead of a Python loop. bincount adds the
  amplitudes in the same order as the loop.
* pulses2cochlear: only the first part of the signal is filtered. The rest was set to 0
  afterwards, and the filters never look ahead. No pandas; both ears share the pulse times.
* 'perched' pulses are not computed in conditions that throw them away (they draw no random
  numbers). The perched bats themselves are still created, because that does.
* Relative positions of the bats: angles for all bats in one call.

TRAPS (each of these changed the numbers in a test)
---------------------------------------------------
* a * numpy.fft.fft(b): numpy reuses the unnamed result, which rounds differently. Name it first.
* Writing the rotation out as sums changes the sign of zeros. A bat's angle to itself
  ('echoes2' contains that pair) then jumps by 180 deg. Keep numpy.dot.
* The original rounds angles and distances to float32 (Misc.mat2array). Keep that.
* Masked pulses (-1000 dB) are clipped to 0 dB, not removed. They still count.
"""
import warnings

import numpy
import pandas

from library import PulseGeneration
from library import Swarm
from library import Tadarida
from library import VerticalSwarm

from pyBat import Acoustics
from pyBat import Bat
from pyBat import Geometry

ORIGINAL = {
    'make_impulse_response': Acoustics.make_impulse_response,
    'pulses2cochlear': Tadarida.pulses2cochlear,
    'get_pulses': PulseGeneration.get_pulses,
    'get_pulses_single_bat': Swarm.Swarm.get_pulses_single_bat,
    'add_vertical_columns': VerticalSwarm.VerticalSwarm.add_vertical_columns,
    'get_others_relative_positions': Bat.Bat.get_others_relative_positions,
}


# --------------------------------------------------------------------------
# From pulses to the cochlear signal
# --------------------------------------------------------------------------
def pulse_indices(delays, emission_duration, fs):
    """(sample index of every pulse, sample times): Acoustics.find_nearest for all pulses."""
    times = numpy.arange(0, numpy.max(delays) + emission_duration, 1 / fs)
    centres = delays + emission_duration / 2
    index = numpy.searchsorted(times, centres, side='left')
    before = times[numpy.maximum(index - 1, 0)]
    after = times[numpy.minimum(index, len(times) - 1)]
    step_back = (index > 0) & ((index == len(times)) | (numpy.abs(centres - before) < numpy.abs(centres - after)))
    return index - step_back, times


def make_impulse_response(delays, echoes_db, emission_duration, fs):
    index, times = pulse_indices(delays, emission_duration, fs)
    # The original loop zips levels and delays, so it stops at the shorter one ('no_others')
    n = min(len(index), len(echoes_db))
    response = numpy.bincount(index[:n], weights=Acoustics.db2pa(echoes_db)[:n], minlength=len(times))
    return {'impulse_time': times, 'ir_result': response, 'indices': index[:n]}


_call_spectra = {}    # signal length -> conj(fft(call)); the length is the same for both ears
_last_index = {}      # pulse indices of the last call; the same for both ears


def dechirp(echo):
    """Signal.dechirp(Tadarida.call, echo)"""
    n = echo.shape[0]
    a = _call_spectra.get(n)
    if a is None:
        if len(_call_spectra) >= 8:
            _call_spectra.clear()
        padded = numpy.pad(Tadarida.call, (0, n - Tadarida.length_call), 'constant')
        a = _call_spectra[n] = numpy.conj(numpy.fft.fft(padded))
    b = numpy.fft.fft(echo)      # keep the name, see TRAPS
    c = numpy.fft.ifft(a * b)
    return numpy.real(c)


def pulses2cochlear(pulses, side, condition, delays, max_delay):
    if condition == 'no_others' or not (pulses['maxed'].values > -110000).all():
        return ORIGINAL['pulses2cochlear'](pulses, side, condition, delays, max_delay)
    if not (_last_index and numpy.array_equal(_last_index['delays'], delays)):
        index, times = pulse_indices(delays, Tadarida.emission_duration, Tadarida.fs)
        _last_index.update(delays=delays.copy(), index=index, n=len(times))
    impulses = numpy.bincount(_last_index['index'], minlength=_last_index['n'],
                              weights=Acoustics.db2pa(Tadarida.get_decibels(pulses, side)))
    signal = dechirp(numpy.convolve(Tadarida.call, impulses, mode='full'))
    samples = int(max_delay * Tadarida.fs)
    # Same length as before: a window that runs past the end must still find zeros there
    result = numpy.zeros(len(signal))
    result[:samples] = Tadarida.model.run_model(signal[:samples])
    return result, {'impulses': impulses, 'convolved_signal': signal, 'model_result': result}


# --------------------------------------------------------------------------
# Pulses
# --------------------------------------------------------------------------
def get_others_relative_positions(self, bats, frame='a', spherical=False, remove_self=False):
    if not spherical or remove_self or not frame.startswith('a') or len(bats) < 2:
        return ORIGINAL['get_others_relative_positions'](self, bats, frame, spherical, remove_self)
    head = self.head_abs
    rotation = head.rotation_matrix_world2frame
    differences = numpy.array([bat.position for bat in bats], dtype=float) - numpy.asarray(head.position, dtype=float)
    local = numpy.array([numpy.dot(rotation, d.reshape(3, 1))[:, 0] for d in differences])
    angles = Geometry.cart2sph(local[:, 0], local[:, 1], local[:, 2])
    return numpy.column_stack(angles).astype('f'), [bat.id for bat in bats]


def get_pulses(focus_bat, other_bats, arena_reflectors, perched_bats, pulse_type, band="mid"):
    if pulse_type == 'perched' and not perched_bats:
        return None, {'min_distance': numpy.nan, 'pulse_type': 'perched'}
    return ORIGINAL['get_pulses'](focus_bat, other_bats, arena_reflectors, perched_bats, pulse_type, band)


def get_pulses_single_bat(self, index):
    if self.condition.startswith('perched'):
        return ORIGINAL['get_pulses_single_bat'](self, index)
    perched, self.perched_bats = self.perched_bats, []
    try:
        return ORIGINAL['get_pulses_single_bat'](self, index)
    finally:
        self.perched_bats = perched


def add_vertical_columns(self, index, pulses1):
    """VerticalSwarm.add_vertical_columns without the perched positions and without sorting the
    pulse types (they come in blocks)."""
    if self.condition.startswith('perched'):
        return ORIGINAL['add_vertical_columns'](self, index, pulses1)
    focus_bat = self.active_bats[index]
    others = [bat for i, bat in enumerate(self.active_bats) if i != index]
    n_others = len(others)

    relative_others, _ = focus_bat.get_others_relative_positions(others, spherical=True)
    el_others = numpy.atleast_2d(relative_others)[:, 1]
    el_walls = focus_bat.world2bat(self.edge_points, spherical=True)[:, 1]
    per_type = {'echoes': (el_others, 'bat'), 'calls': (el_others, 'bat'),
                'echoes2': (numpy.tile(el_others, n_others), 'bat'),
                'walls': (el_walls, 'wall'), 'walls2': (numpy.tile(el_walls, n_others), 'wall')}
    types = pulses1['pulse_type'].values
    elevation = numpy.full(len(types), numpy.nan)
    surface = numpy.full(len(types), '', dtype=object)
    start = 0
    while start < len(types):
        values, label = per_type[types[start]]
        stop = start + len(values)
        if stop > len(types) or types[stop - 1] != types[start] or (stop < len(types) and types[stop] == types[start]):
            raise RuntimeError("cannot match %s rows to elevations" % types[start])
        elevation[start:stop] = values
        surface[start:stop] = label
        start = stop
    pulses1 = pulses1.copy()
    pulses1['elevation'] = elevation
    pulses1['surface'] = surface

    parts = [pulses1]
    log = {'n_floor_echoes': 0, 'n_ceiling_echoes': 0, 'n_surface_rows': 0}
    if self.floor_ceiling_acoustics and self.surface_echoes == 'slices':
        self.add_slices(focus_bat, others, index, parts, log)
    elif self.floor_ceiling_acoustics:
        for name in ('floor', 'ceiling'):
            points, relative = self.surface_reflectors(focus_bat, name)
            if len(points) < 2:
                continue
            for pulse_type in ('walls', 'walls2'):
                pulses, _ = PulseGeneration.get_pulses(focus_bat, others, points, [], pulse_type)
                pulses['focus_bat'] = index
                pulses['elevation'] = (relative[:, 1] if pulse_type == 'walls'
                                       else numpy.tile(relative[:, 1], n_others))
                pulses['surface'] = name
                parts.append(pulses)
                log['n_surface_rows'] += len(pulses)
            log['n_%s_echoes' % name] = len(points)
    if len(parts) > 1:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=FutureWarning)
            pulses1 = pandas.concat(parts, ignore_index=True)
    return pulses1, pulses1, log      # the second table is only read in 'differential'


# --------------------------------------------------------------------------
def _install(functions):
    Acoustics.make_impulse_response = functions['make_impulse_response']
    Tadarida.pulses2cochlear = functions['pulses2cochlear']
    PulseGeneration.get_pulses = functions['get_pulses']
    Swarm.Swarm.get_pulses_single_bat = functions['get_pulses_single_bat']
    VerticalSwarm.VerticalSwarm.add_vertical_columns = functions['add_vertical_columns']
    Bat.Bat.get_others_relative_positions = functions['get_others_relative_positions']


def enable():
    _install({name: globals()[name] for name in ORIGINAL})


def disable():
    _install(ORIGINAL)


def is_enabled():
    return Tadarida.pulses2cochlear is pulses2cochlear
