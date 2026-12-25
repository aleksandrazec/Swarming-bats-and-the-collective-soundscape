"""
CombinedSwarm.py - vertical movement (VerticalSwarm.py) and cohesion (Cohesion.py) in one model.
See COMBINED.md; driver: SCRIPT_Combined.py.

    from library import CombinedSwarm
    swarm = CombinedSwarm.CombinedSwarm(25, arena=arena, cohesion='fuzzy_cohesion_noguard')

No existing file is changed and simulation_step is not copied again: this subclass of
VerticalSwarm only overrides the method that receives the ear levels and the one that moves
the bat. With cohesion=None, or with the 'baseline' preset, it is VerticalSwarm step by step.

THE RULE (one loudness, two axes)
---------------------------------
L is the level at the louder ear (maxed1). Cohesion.turn_fraction turns it into the rule output
    g = w_loud(L) - k_att * w_quiet(L)        (+1 = fully away, -k_att = toward, 0 = straight)
exactly as in the cohesion-only model. The same g is applied to both axes:
    left/right   yaw rate = turning_rate(speed) * side * g      (as in Swarm.py with cohesion)
    up/down      v = vertical_sign * g
vertical_sign is VerticalSwarm's cue: +1 when the lower half is louder, -1 when the upper half
is, 0 without a clear difference. So a loud bat steers away from the louder half, as in
VerticalSwarm, and a quiet bat steers toward it at strength k_att.

The flight-path angle gamma changes by
    v * max_change + (1 - |v|) * relaxation toward the preferred angle
so |v| = 1 is VerticalSwarm's steering, v = 0 its "no cue" case (level out), and in between the
two blend linearly. Without the second term a bat in the comfortable zone could keep climbing.

The bat still uses only summed loudness: louder ear, louder half, and how loud it is overall.
"""
import math

import numpy

from library import Cohesion
from library import VerticalSwarm

from pyBat import Holderied


class CombinedSwarm(VerticalSwarm.VerticalSwarm):
    def __init__(self, nr_of_bats, arena, name='swarm', condition='default', replication=None,
                 cohesion=None, **vertical_options):
        if not vertical_options.get('vertical', True):
            raise ValueError("CombinedSwarm needs vertical movement; for cohesion at fixed "
                             "heights use Swarm.Swarm(..., cohesion=...)")
        super().__init__(nr_of_bats, arena, name=name, condition=condition,
                         replication=replication, **vertical_options)
        # VerticalSwarm does not pass cohesion on to Swarm.__init__, so it is set here
        self.cohesion = Cohesion.get_params(cohesion)
        self.cohesion_tag = Cohesion.tag(self.cohesion)
        if self.cohesion is not None:
            Cohesion.check_condition(condition)
        self.ear_levels = None  # (level, ild) of the bat being updated

    def vertical_levels(self, pulses1, delays, max_index, left_integrated, right_integrated):
        """Unchanged up/down cue; remembers the ear levels for vertical_motion."""
        self.ear_levels = (max(left_integrated, right_integrated), right_integrated - left_integrated)
        return super().vertical_levels(pulses1, delays, max_index, left_integrated, right_integrated)

    def vertical_motion(self, bat, speed_rot, speed, vertical_sign):
        """VerticalSwarm's motion with the cohesion rule applied to both axes. The returned
        dict is added to the bat log by VerticalSwarm.simulation_step."""
        if self.cohesion is None:
            return super().vertical_motion(bat, speed_rot, speed, vertical_sign)

        level, ild = self.ear_levels
        steering = Cohesion.turn_fraction(level, ild, self.cohesion, self.cohesion_state.get(bat.id),
                                          dt=self.pulse_interval)
        self.cohesion_state[bat.id] = steering.state
        speed_rot = Holderied.turning_rate(speed) * steering.u
        v = vertical_sign * steering.g

        log = super().vertical_motion(bat, speed_rot, speed, self.blend(bat, speed_rot, speed, v))
        log.update(Cohesion.log_fields(steering))
        log['coh_v'] = v
        return log

    def blend(self, bat, speed_rot, speed, v):
        """The share of the largest possible gamma change to use this step: v, plus the
        relaxation toward the preferred angle weighted by 1 - |v|. VerticalSwarm.vertical_motion
        multiplies its vertical_sign argument by that largest change, so the share can be
        passed there. The first lines repeat its acceleration budget."""
        if v == 0 or abs(v) >= 1:
            return v
        a_h = speed * math.cos(math.radians(bat.gamma)) * abs(math.radians(speed_rot))
        a_v = math.sqrt(max(self.a_total ** 2 - a_h ** 2, 0.0))
        max_change = math.degrees(a_v / speed * self.pulse_interval)
        if max_change <= 0:
            return v
        relax = (self.preferred_gamma(bat) - bat.gamma) * (1 - math.exp(-self.pulse_interval / self.tau_relax))
        return v + (1 - abs(v)) * float(numpy.clip(relax / max_change, -1, 1))
