"""
SoundscapeSwarm.py - the 3D swarm on the C sound engine (see SOUNDSCAPE.md; driver: SCRIPT_Soundscape.py).

    from library import SoundscapeSwarm
    swarm = SoundscapeSwarm.SoundscapeSwarm(25, arena, cohesion=params)       # 3D
    swarm = SoundscapeSwarm.SoundscapeSwarm(25, arena, vertical=False)        # the paper's 2D model
A subclass of VerticalSwarm: start positions, wall / floor / ceiling recovery, exits and all options are the same.
Only the hearing is replaced (SoundEngine.py), and simulation_step is written without pulse tables. The same model in
Python, about 100 times slower: CombinedSwarm(..., surface_echoes='slices', vertical_limit=2).
"""
import math
import random
import time

import numpy
import shapely

from library import Cohesion
from library import SoundEngine
from library import VerticalSwarm
from pyBat import Geometry
from pyBat import Holderied

# codes of the original log: 0 echoes, 1 walls, 2 calls, 3 echoes2, 4 walls2; floor and ceiling count as walls there
OLD_CODE = (0, 1, 2, 3, 4, 1, 4)
OLD_NAME = ("echoes", "walls", "calls", "echoes2", "walls2")


class SoundscapeSwarm(VerticalSwarm.VerticalSwarm):
    def __init__(self, nr_of_bats, arena, replication=None, cohesion=None, paper_changes=(), vertical=True, seed=None,
                 surface_echoes="slices", vertical_limit=2, **vertical_options):
        shapely.prepare(arena["edge_poly"])       # makes every inside / outside test much faster
        super().__init__(nr_of_bats, arena, condition="default", replication=replication, vertical=vertical,
                         surface_echoes=surface_echoes, vertical_limit=vertical_limit, **vertical_options)
        self.cohesion = Cohesion.get_params(cohesion)
        self.cohesion_tag = Cohesion.tag(self.cohesion)
        if seed is None:      # reads the state of the run's random numbers, draws nothing from them
            seed = int(numpy.random.get_state()[1][0]) * 1000003 + int(numpy.random.get_state()[1][1])
        self.ear = SoundEngine.Ear(arena, seed=seed, paper_changes=paper_changes, slices=surface_echoes == "slices",
                                   corridor_height=self.corridor_height, dead_zone=self.dead_zone, surfaces=self.floor_ceiling_acoustics,
                                   vertical=self.vertical)
        if not arena.get("walls", True):
            self.ear.walls = numpy.zeros((0, 3))
        self.state = {}      # what each bat remembers

    # ----------------------------------------------------------------------
    def in_arena(self, position):
        return bool(shapely.contains_xy(self.arena["edge_poly"], position[0], position[1]))

    def listen(self, index, positions, rotations):
        if self.grid is not None:      # surface_echoes='above'
            bat = self.active_bats[index]
            points = [self.surface_reflectors(bat, s)[0] for s in ("floor", "ceiling")]
            points = [p if len(p) >= 2 else None for p in points]
            return self.ear.hear(positions, rotations, index, *points)
        return self.ear.hear(positions, rotations, index)

    def steer(self, bat, level, ild, relative):
        """(u, v, log): share of the largest turn left/right (> 0: away from the louder ear) and up/down (> 0: climb)."""
        if self.cohesion is None:
            return float(numpy.sign(ild)), float(numpy.sign(relative)) if abs(relative) > self.vertical_threshold else 0.0, {}
        steering, v, self.state[bat.id] = Cohesion.two_axis_steering(
            level, ild, relative, self.cohesion, self.state.get(bat.id), self.pulse_interval, self.vertical_threshold)
        log = Cohesion.log_fields(steering)
        log["coh_v"] = v
        return steering.u, v, log

    def move(self, bat, speed, u, v):
        """One step of flight: turn first, then move (as VerticalSwarm.vertical_motion)."""
        dt = self.pulse_interval
        yaw_rate = math.radians(Holderied.turning_rate(speed, self.turn_g)) * u
        a_h = speed * math.cos(math.radians(bat.gamma)) * abs(yaw_rate)
        a_v = self.vertical_acceleration(a_h)
        gamma = bat.gamma
        if self.vertical:
            limit = math.degrees(a_v / speed * dt)
            relax = (self.preferred_gamma(bat) - gamma) * (1 - math.exp(-dt / self.tau_relax))
            relax = max(-limit, min(limit, relax))
            gamma = gamma + v * limit + (1 - abs(v)) * relax
            gamma = max(-self.gamma_down_max, min(self.gamma_up_max, gamma))
        change = abs(math.radians(gamma - bat.gamma)) * speed / dt      # up/down acceleration really used
        heading = float(Geometry.map2pi(bat.heading + math.degrees(yaw_rate) * dt))
        g, h, step = math.radians(gamma), math.radians(heading), speed * dt
        bat.goto(x=bat.x + step * math.cos(g) * math.cos(h), y=bat.y + step * math.cos(g) * math.sin(h),
                 z=bat.z + step * math.sin(g), yaw=heading, pitch=-gamma, roll=0, update_log=False)
        bat.clock += dt
        bat.gamma, bat.heading = gamma, heading
        return {"a_h": a_h, "a_v": a_v, "g_used": math.hypot(a_h, change) / VerticalSwarm.GRAVITY}

    def recover_from_wall(self, bat, index):
        """As VerticalSwarm: back to the wall point, facing the nearest centre point, at 1 m/s."""
        self.outside_positions.append([bat.id, self.simulation_step_nr, bat.x, bat.y])
        bat.speed = VerticalSwarm.RECOVERY_SPEED
        _, edge = self.closest_point_xy(index, type="edge")
        _, centre = self.closest_point_xy(index, type="center")
        bat.heading = math.degrees(math.atan2(centre[1] - edge[1], centre[0] - edge[0]))
        bat.goto(x=edge[0], y=edge[1], z=bat.z, yaw=bat.heading, pitch=-bat.gamma, roll=0, update_log=False)

    # ----------------------------------------------------------------------
    def simulation_step(self, bat_order=None):
        start = time.time()
        if bat_order is None:
            bat_order = list(range(self.nr_of_bats))
            random.shuffle(bat_order)
        bats = self.active_bats
        positions = numpy.array([bat.position for bat in bats], dtype=float)
        rotations = numpy.array([SoundEngine.rotation_world2bat(bat.heading, bat.gamma) for bat in bats])
        for index in bat_order:
            bat = bats[index]
            heard = self.listen(index, positions, rotations)
            level, ild = max(heard.left, heard.right), heard.right - heard.left
            louder_half = max(heard.upper, heard.lower)
            relative = (heard.lower - heard.upper) / louder_half if louder_half > 0 else 0.0
            u, v, log = self.steer(bat, level, ild, relative)

            bat.speed = max(1, min(self.max_speed, bat.speed + (8 / 33) * 0.5))
            speed = bat.speed
            log.update(self.move(bat, speed, u, v))

            corrected = self.arena_type != "open" and not self.in_arena(bat.position[0:2])
            if corrected:
                self.recover_from_wall(bat, index)
            floor_crossed = ceiling_crossed = False
            if self.extended:
                floor_crossed, ceiling_crossed = self.check_floor_ceiling(bat)
            positions[index] = bat.position
            rotations[index] = SoundEngine.rotation_world2bat(bat.heading, bat.gamma)

            low, high = self.bounds(bat.x, bat.y)
            middle = low + self.corridor_height / 2
            code = OLD_CODE[heard.strongest_type]
            log.update(
                focus_bat=index, simulation_step=self.simulation_step_nr, speed=speed, corrected=corrected,
                left_integrated=heard.left, right_integrated=heard.right, max_integrated=level, maxed=level,
                upper_integrated=heard.upper, lower_integrated=heard.lower, vertical_relative=relative,
                vertical_sign=int(numpy.sign(relative)) if abs(relative) > self.vertical_threshold else 0,
                closest_echo=heard.closest_bat, closest_wall=heard.closest_wall,
                closest=min(heard.closest_bat, heard.closest_wall),
                pulse_type=OLD_NAME[code], pulse_type_code=code,
                floor_mid=middle, z_rel=bat.z - middle, height_above_floor=bat.z - low, distance_to_ceiling=high - bat.z,
                floor_crossed=floor_crossed, ceiling_crossed=ceiling_crossed, gamma=bat.gamma, heading=bat.heading,
                n_floor_echoes=0, n_ceiling_echoes=0, n_surface_rows=0, window_type=heard.window_type)
            for name, share in zip(SoundEngine.TYPES, heard.shares):
                log["share_" + name] = share
            log.update(time=bat.clock, x=bat.x, y=bat.y, z=bat.z, rxb=0.0, ryb=-bat.gamma, rzb=bat.heading)
            data = bat.logger.data      # as Bat.update_log, without the three redundant sets of angles
            for name, value in log.items():
                data.setdefault(name, []).append(value)
        self.simulation_step_nr += 1
        self.step_seconds.append(time.time() - start)
