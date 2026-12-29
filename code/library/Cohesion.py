"""
Cohesion controller driven only by the collective soundscape (cohesion extension, see COHESION.md).

The bat never separates the calls of others from wall echoes. It only knows the two numbers
the original model already computes per step:
    level = maxed1  (integrated level at the louder ear)
    ild   = diffed1 (right minus left)

Original rule (Swarm.py):  turn = turning_rate(speed) * sign(ild)   -> always away, always full turn.
This module returns a turn fraction u in [-1, 1]; Swarm.py then uses
    turn = turning_rate(speed) * u
u > 0 means "away from the louder side" (same direction as the original rule),
u < 0 means "toward the louder side", u = 0 means "fly straight".

Main rule (preset 'fuzzy_cohesion_noguard', edges from results/cohesion_calibration.json):
    zone         level            rule output g
    quiet        below quiet_full     -k_att   turn toward the louder side (pull closer)
    comfortable  comfort_low..high     0       fly straight
    loud         above loud_full      +1       turn away (push away), as the original rule
Between the edges the zones blend linearly (fuzzy memberships that always sum to 1), so the
turn changes gradually instead of jumping:  g = sum(w_i * g_i),  u = side * g.

Optional switches, all tested in the pilot (COHESION.md):
  guard   a fourth zone below the quiet zone that keeps the original repulsion. Tested and
          rejected: quiet levels mean "far from the group", not "near a wall", so the guard
          pushed lost bats further away. Off in the main rule (guard_full=None).
  graded  side = tanh(ild / ild_scale) instead of sign(ild): smaller turns when the ears differ little.
  adapt   attraction gain scaled by adapt_ref / running average of the level (Gorbonos et al.
          2016, 'adaptive gravity'): pull harder in quiet surroundings, less in loud ones.
  crisp   the authors' unpublished 'cohesion' condition (toward below 700, away above), as a
          reference. 'original' reproduces the original rule exactly.

No simulator imports, so this file can be checked on its own.
"""
import math
from dataclasses import dataclass, replace, asdict, fields
from typing import NamedTuple, Optional

RULES = ('original', 'crisp', 'fuzzy')
SIDES = ('sign', 'graded')
ZONES = ('guard', 'quiet', 'comfortable', 'loud')

# Conditions whose pulse selection is compatible with replacing the steering sign.
# 'differential', 'muted' and 'random' change the sign themselves; 'cohesion' is
# the authors' crisp rule (use the 'crisp_authors' preset instead).
ALLOWED_CONDITIONS = ('default', 'no_others', 'perched', 'perched2')


@dataclass(frozen=True)
class CohesionParams:
    # Which rule: 'original' (always away, = authors' default), 'crisp' (authors' 'cohesion'), 'fuzzy'
    rule: str = 'fuzzy'
    # Crisp rule only: turn toward the louder side at or below this level, away above it
    crisp_threshold: float = 700.0

    # Fuzzy zone edges on the level scale (maxed1). Must be increasing.
    # Defaults used without a calibration file. Runs with --calibration
    # results/cohesion_calibration.json use quiet_full 600, comfort 668-727, loud_full 912.
    guard_full: Optional[float] = 380.0  # guard (original repulsion) fully on at or below; None = no guard
    guard_end: float = 460.0             # guard gone, quiet fully on, at or above
    quiet_full: float = 650.0            # quiet fully on at or below
    comfort_low: float = 810.0           # comfortable fully on from here
    comfort_high: float = 980.0          # comfortable fully on up to here
    loud_full: float = 1340.0            # loud (full repulsion) fully on at or above

    # Rule output for the quiet zone: turn toward the louder side at k_att * max turn rate (0 = no attraction)
    k_att: float = 0.5

    # Which side to turn to: 'sign' = sign(ild) like the original; 'graded' = tanh(ild / ild_scale)
    side: str = 'sign'
    ild_scale: float = 150.0             # graded side only: ILD giving side factor tanh(1) = 0.76

    # Adaptive attraction (Gorbonos 2016): attraction gain = k_att * min(adapt_max, adapt_ref / level_avg)
    adapt: bool = False
    adapt_tau: float = 0.2               # s, time constant of the running level average (5 calls at 25 Hz)
    adapt_ref: float = 577.0             # level at which the gain equals k_att (baseline median level)
    adapt_max: float = 2.0               # cap on the gain factor when the bat hears very little

    # Memory (SOUNDSCAPE.md): 0 = off. With n > 0 the pull uses the average of the last n calls, the push
    # still uses the current call only, and the pull grows as the average gets quieter (up to memory_max * k_att)
    memory: int = 0
    memory_max: float = 2.0

    def __post_init__(self):
        if self.rule not in RULES:
            raise ValueError("rule must be one of %s, got %r" % (RULES, self.rule))
        if self.side not in SIDES:
            raise ValueError("side must be one of %s, got %r" % (SIDES, self.side))
        if not 0.0 <= self.k_att <= 1.0:
            raise ValueError("k_att must be in [0, 1], got %r" % self.k_att)
        if self.ild_scale <= 0 or self.adapt_tau <= 0 or self.adapt_ref <= 0 or self.adapt_max <= 0:
            raise ValueError("ild_scale, adapt_tau, adapt_ref and adapt_max must be > 0")
        if self.memory != int(self.memory) or self.memory < 0 or self.memory_max < 1:
            raise ValueError("memory must be a whole number of calls (0 = off) and memory_max >= 1")
        if self.memory and (self.rule != 'fuzzy' or self.adapt or self.guard_full is not None):
            raise ValueError("memory needs a fuzzy rule without guard and without adapt")
        if self.rule == 'fuzzy':
            ok = self.quiet_full < self.comfort_low <= self.comfort_high < self.loud_full
            if self.guard_full is not None:
                ok = ok and self.guard_full < self.guard_end <= self.quiet_full
            if not ok:
                raise ValueError("fuzzy edges must satisfy guard_full < guard_end <= quiet_full < "
                                 "comfort_low <= comfort_high < loud_full; got %s"
                                 % [self.guard_full, self.guard_end, self.quiet_full,
                                    self.comfort_low, self.comfort_high, self.loud_full])


PRESETS = {
    # MAIN RULE: quiet (pull) + comfortable (straight) + loud (push away), no guard.
    'fuzzy_cohesion_noguard': CohesionParams(rule='fuzzy', guard_full=None),
    # Comparisons:
    # the original rule (always full turn away); reproduces Swarm.py exactly
    'baseline': CohesionParams(rule='original'),
    # the authors' unpublished 'cohesion' condition: toward at or below 700, away above
    'crisp_authors': CohesionParams(rule='crisp', crisp_threshold=700.0),
    # four zones including the guard (tested and rejected)
    'fuzzy_cohesion': CohesionParams(rule='fuzzy'),
    # same zones, no attraction (quiet = straight on); add guard_full=None for the main-rule control
    'fuzzy_repulsion_only': CohesionParams(rule='fuzzy', k_att=0.0),
    # MEMORY RULE: pull on the average of the last calls, push on the current call
    'memory_cohesion': CohesionParams(rule='fuzzy', guard_full=None, memory=5),
    # guarded rule with adaptive attraction; for the main rule use 'fuzzy_cohesion_noguard:adapt=true'
    'fuzzy_cohesion_adaptive': CohesionParams(rule='fuzzy', adapt=True),
}


class Steering(NamedTuple):
    u: float              # turn fraction in [-1, 1]; multiply by turning_rate(speed)
    w_guard: float        # membership weights (sum to 1)
    w_quiet: float
    w_comfortable: float
    w_loud: float
    zone: str             # zone with the largest weight
    zone_code: int        # 0 guard, 1 quiet, 2 comfortable, 3 loud
    g: float              # rule output before the side is applied (+ = away, - = toward)
    side: float           # side factor in [-1, 1] (sign or tanh of ILD)
    k_eff: float          # attraction gain actually used (k_att unless adaptation is on)
    level_avg: float      # running level average used for adaptation (NaN when off)
    state: Optional[float]  # controller memory to pass to the next call for the same bat


def _ramp_up(x, lo, hi):
    """0 at or below lo, 1 at or above hi, linear in between."""
    if x <= lo:
        return 0.0
    if x >= hi:
        return 1.0
    return (x - lo) / (hi - lo)


def memberships(level, params):
    """Membership weights (guard, quiet, comfortable, loud) for the fuzzy rule.
    Built as differences of cumulative ramps, so each is a trapezoid, all are in
    [0, 1] and they sum to 1."""
    if params.guard_full is None:
        not_guard = 1.0
    else:
        not_guard = _ramp_up(level, params.guard_full, params.guard_end)
    at_least_comfortable = _ramp_up(level, params.quiet_full, params.comfort_low)
    loud = _ramp_up(level, params.comfort_high, params.loud_full)
    return (1.0 - not_guard,
            not_guard - at_least_comfortable,
            at_least_comfortable - loud,
            loud)


def side_factor(ild, params):
    """+1/-1 toward the right/left ear being louder (0 if equal)."""
    if ild != ild:  # NaN stays NaN, as numpy.sign would give
        return float('nan')
    if params.side == 'sign':
        return 1.0 if ild > 0 else (-1.0 if ild < 0 else 0.0)
    return math.tanh(ild / params.ild_scale)


def _update_level_average(level, state, params, dt):
    if not params.adapt:
        return float('nan'), state
    if state is None or state != state:
        avg = float(level)
    else:
        alpha = 1.0 - math.exp(-dt / params.adapt_tau)
        avg = state + alpha * (float(level) - state)
    return avg, avg


def turn_fraction(level, ild, params, state=None, dt=1 / 25):
    """Turn fraction u for one bat and one step.

    level  : maxed1, level at the louder ear
    ild    : diffed1, right minus left
    params : CohesionParams
    state  : value returned in Steering.state at this bat's previous step (None at the start)
    dt     : time between calls in seconds (Swarm.pulse_interval)
    Returns a Steering tuple; Steering.u is the turn fraction."""
    side = side_factor(ild, params)
    nan = float('nan')

    if params.rule == 'original':
        # Exactly the original: u = sign(ild)
        return Steering(side, 0.0, 0.0, 0.0, 1.0, 'loud', 3, 1.0, side, 0.0, nan, state)

    if params.rule == 'crisp':
        # Exactly Swarm.py's 'cohesion' condition: -sign(ild), but sign(ild) above the threshold
        if level > params.crisp_threshold:
            return Steering(side, 0.0, 0.0, 0.0, 1.0, 'loud', 3, 1.0, side, 1.0, nan, state)
        return Steering(-side, 0.0, 1.0, 0.0, 0.0, 'quiet', 1, -1.0, side, 1.0, nan, state)

    level_avg, new_state = _update_level_average(level, state, params, dt)
    k_eff = params.k_att
    if params.adapt:
        factor = min(params.adapt_max, params.adapt_ref / max(level_avg, 1e-9))
        k_eff = min(1.0, params.k_att * factor)

    w = memberships(level, params)
    outputs = (1.0, -k_eff, 0.0, 1.0)
    total = sum(w)
    g = sum(wi * oi for wi, oi in zip(w, outputs)) / total
    u = max(-1.0, min(1.0, side * g))
    zone_code = max(range(4), key=lambda i: w[i])
    return Steering(u, w[0], w[1], w[2], w[3], ZONES[zone_code], zone_code, g, side,
                    k_eff, level_avg, new_state)


def two_axis_steering(level, ild, relative, params, state=None, dt=1 / 25, threshold=0.1):
    """Steering for both axes: (Steering, v, new state).

    relative : (lower - upper) / louder of the two halves; > 0 when it is louder below
    v        : > 0 climb, < 0 dive, as a share of the largest vertical turn
    Without memory: v = vertical cue * g, u = side * g with the same g (as CombinedSwarm).
    With memory (params.memory = n):
        push   w_loud(current level), away from the side that is louder now
        pull   k_eff * w_quiet(average level of the last n calls), toward the side that is louder now,
               k_eff = k_att * quiet_full / average, between k_att and memory_max * k_att
        a push switches the pull off in proportion: pull * (1 - w_loud)
    Averages are taken over the calls heard so far while there are fewer than n."""
    def cue(x):
        return 1.0 if x > threshold else (-1.0 if x < -threshold else 0.0)
    if not params.memory:
        steering = turn_fraction(level, ild, params, state, dt=dt)
        return steering, cue(relative) * steering.g, steering.state
    heard = ((state or ()) + (float(level),))[-int(params.memory):]
    level_avg = sum(heard) / len(heard)
    w_loud = _ramp_up(level, params.comfort_high, params.loud_full)
    w_quiet = (1.0 - _ramp_up(level_avg, params.quiet_full, params.comfort_low)) * (1.0 - w_loud)
    k_eff = min(1.0, params.k_att * min(params.memory_max, max(1.0, params.quiet_full / max(level_avg, 1e-9))))
    side = side_factor(ild, params)
    g = w_loud - k_eff * w_quiet
    weights = (0.0, w_quiet, 1.0 - w_quiet - w_loud, w_loud)
    code = max(range(4), key=lambda i: weights[i])
    steering = Steering(side * g, *weights, ZONES[code], code, g, side, k_eff, level_avg, heard)
    return steering, cue(relative) * g, heard


def get_params(spec):
    """None -> None (controller off). A preset name, a CohesionParams, or a dict
    {'preset': name, field: value, ...} -> CohesionParams."""
    if spec is None:
        return None
    if isinstance(spec, CohesionParams):
        return spec
    if isinstance(spec, str):
        if spec not in PRESETS:
            raise ValueError("unknown cohesion preset %r; known: %s" % (spec, sorted(PRESETS)))
        return PRESETS[spec]
    if isinstance(spec, dict):
        spec = dict(spec)
        base = PRESETS[spec.pop('preset', 'fuzzy_cohesion_noguard')]
        return replace(base, **spec)
    raise TypeError("cohesion must be None, a preset name, a dict or CohesionParams")


def parse_overrides(text):
    """'k_att=0.3,side=graded,guard_full=None' -> dict with typed values."""
    out = {}
    if not text:
        return out
    types = {f.name: f.type for f in fields(CohesionParams)}
    for item in text.split(','):
        key, value = [s.strip() for s in item.split('=', 1)]
        if key not in types:
            raise ValueError("unknown cohesion parameter %r" % key)
        default = getattr(CohesionParams(), key)
        if value == 'None':
            out[key] = None
        elif isinstance(default, bool):
            out[key] = value.lower() in ('1', 'true', 'yes', 'on')
        elif isinstance(default, (int, float)) or default is None:
            out[key] = int(value) if key == 'memory' else float(value)
        else:
            out[key] = value
    return out


def check_condition(condition):
    if condition not in ALLOWED_CONDITIONS:
        raise ValueError("the cohesion controller can only be combined with conditions %s, not %r"
                         % (ALLOWED_CONDITIONS, condition))


def _n(x):
    return ('%g' % x).replace('.', 'p')


def tag(params):
    """Short readable tag for file names. '' when the controller is off."""
    if params is None:
        return ''
    if params.rule == 'original':
        return 'coh-base'
    if params.rule == 'crisp':
        return 'coh-crisp%s' % _n(params.crisp_threshold)
    parts = ['coh-fz', 'k%s' % _n(params.k_att),
             'e%s-%s-%s-%s' % tuple(_n(round(e)) for e in (params.quiet_full, params.comfort_low,
                                                            params.comfort_high, params.loud_full))]
    parts.append('g%s-%s' % (_n(round(params.guard_full)), _n(round(params.guard_end)))
                 if params.guard_full is not None else 'nog')
    parts.append('sg' if params.side == 'sign' else 'ild%s' % _n(params.ild_scale))
    if params.adapt:
        parts.append('ad%sms-r%s' % (_n(round(params.adapt_tau * 1000)), _n(round(params.adapt_ref))))
    if params.memory:
        parts.append('m%d%s' % (params.memory, '' if params.memory_max == 2 else 'x' + _n(params.memory_max)))
    return '_'.join(parts)


def log_fields(steering):
    """Per-step fields added to the bat log when the controller is on."""
    return {
        'coh_w_guard': steering.w_guard,
        'coh_w_quiet': steering.w_quiet,
        'coh_w_comfortable': steering.w_comfortable,
        'coh_w_loud': steering.w_loud,
        'coh_u': steering.u,
        'coh_g': steering.g,
        'coh_side': steering.side,
        'coh_zone': steering.zone,
        'coh_zone_code': steering.zone_code,
        'coh_k_eff': steering.k_eff,
        'coh_level_avg': steering.level_avg,
    }


def as_dict(params):
    return None if params is None else asdict(params)
