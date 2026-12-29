"""
VerticalSwarm.py - vertical movement extension of Swarm.Swarm (report section 2.3.1).

    from library import VerticalSwarm
    swarm = VerticalSwarm.VerticalSwarm(25, arena=arena)                    # vertical + floor/ceiling on
    swarm = VerticalSwarm.VerticalSwarm(25, arena=arena, vertical=False,
                                        floor_ceiling_acoustics=False)      # identical to Swarm.Swarm

Nothing in Swarm.py is changed. This subclass overrides __init__ (start heights
relative to the local floor) and simulation_step (copied from Swarm.simulation_step;
every change is marked with '# VERTICAL:'). New helper methods are below it.

WHAT IT ADDS
------------
* Floor and ceiling. Bounds per position: floor = floor_height(x, y) - H/2,
  ceiling = floor_height(x, y) + H/2 (floor_height is the corridor MID height:
  ExtraArenas puts wall reflectors at floor_height + U[-1, 1]). Original SVG
  arenas have no floor_height and get a flat profile at 0.
* Floor/ceiling acoustics. Grids of reflectors over the arena polygon (holes
  excluded). For every focus bat the points within SURFACE_RADIUS are passed to
  PulseGeneration.get_pulses as two SEPARATE reflector sets (floor, ceiling),
  each with its own 'walls' and 'walls2' call, so each surface gets its own
  closest-per-10-degree-azimuth selection and can never mask the wall echoes.
  Before the call the points are reduced to that same selection (the closest
  point per segment, computed exactly as get_pulses does); get_pulses would mask
  all other points at -1000 dB anyway, so the audible result is the same and the
  call is ~100x cheaper. Rows keep pulse_type 'walls'/'walls2' and get a
  'surface' column ('wall', 'floor', 'ceiling', 'bat', 'perched').
* Vertical steering. The pulses the focus bat hears (the same DataFrame used for
  the ILD) are split by arrival elevation in the bat's own frame (above / below
  its horizontal plane, dead zone +-DEAD_ZONE_DEG). Each half goes through
  Tadarida.pulses2cochlear and is integrated over the SAME window as the ILD
  (half_width samples around the ILD maximum); ears are combined like 'maxed'
  (max of left and right). Lower louder -> steer up, upper louder -> steer down,
  relative difference below VERTICAL_THRESHOLD -> no cue: the flight-path angle
  relaxes to its preferred value (0, or the corridor slope with route_prior).
* Motion. Heading psi (yaw) and flight-path angle gamma are set explicitly each
  step (move, then Bat.goto with Euler angles). The yaw rate is exactly the
  original Holderied.turning_rate(speed) (2 g), so horizontal steering is
  unchanged. The vertical turn rate is a_v / speed with
  a_v = sqrt(A_TOTAL^2 - a_h^2). |gamma| is limited by GAMMA_UP_MAX / GAMMA_DOWN_MAX.
* Floor/ceiling crossings work like wall crossings: counted (separately), z
  clamped back inside with CLAMP_MARGIN, speed set to 1 m/s, gamma set to 0.

SIGN CONVENTIONS (checked with a test in SCRIPT_Vertical.py --verify)
* pyBat pitch > 0 is NOSE DOWN (euler2quat 'sxyz', right-handed rotation about
  y). gamma (flight-path angle, > 0 = climbing) is therefore -pitch.
* Elevation from world2bat(spherical=True) is > 0 above the bat; azimuth > 0 is
  to the bat's left.
"""
import copy
import math
import random
import time
import warnings

import numpy
import pandas
import shapely
from scipy.spatial import cKDTree

from library import ExtraArenas
from library import PulseGeneration
from library import SurfaceEchoes
from library import Swarm
from library import Tadarida
from library.Swarm import half_width, process_pulses

from pyBat import Geometry
from pyBat import Holderied

# ==========================================================================
# VERTICAL PARAMETERS - every default with its source
# ==========================================================================
# Corridor (floor-to-ceiling) height H in m. 2.0 = the +-1 m band of the wall
# reflectors (ReadArena: Utils.symmetric_uniform(x, 1); ExtraArenas.WALL_Z_HALF_RANGE).
# Sensitivity: 1.6 m (Brasar 2026 cave chamber 5 x 3 x 1.6 m) and 4.0 m (assumption).
CORRIDOR_HEIGHT = 2.0
# Start heights: uniform [-0.5, 0.5] m around the local floor_height (original
# model: Swarm.__init__ draws z from U[-0.5, 0.5]).
START_Z_HALF_RANGE = 0.5
# Flight-path angle limits (deg). 40 deg ~ Kloepper et al. 2025 (iScience 28:114099)
# mean dive pitch -36.8 deg (per-bat means -9.0 to -58.4 deg). Neither source has
# climb data: symmetric up/down limit is an ASSUMPTION. Sensitivity: 20 and 58 deg
# (58 = Kloepper's steepest per-bat mean).
GAMMA_UP_MAX = 40.0
GAMMA_DOWN_MAX = 40.0
# Total acceleration budget (m/s^2): Brasar 2026 (Lund MSc, LUTFMA-3629-2026)
# tracker filter threshold 30 m/s^2 (an expert-judged FILTER limit, not a measured
# distribution). Conservative next to Kloepper's measured per-bat max 2.6-9.2 g.
A_TOTAL = 30.0
# Horizontal turning: unchanged, Holderied.turning_rate(speed) = 2 g (original model).
TURN_G = 2                   # g; that same number, so that it can be varied (the paper's value is 2)
# Limit of up/down turning (g). None = whatever A_TOTAL leaves after the left/right turn, as in all earlier runs.
VERTICAL_LIMIT = None
# Floor and ceiling echoes: 'above' = 36 slices seen from above, as in all earlier runs;
# 'slices' = sliced in the vertical plane, like the paper's walls (library/SurfaceEchoes.py explains why).
SURFACE_ECHOES = 'above'
# Relaxation time constant of gamma towards the preferred angle when there is no
# vertical cue (s). ASSUMPTION (motivated by Kloepper: bats did not re-adjust pitch
# echo by echo). 0.25 s = 6 calls.
TAU_RELAX = 0.25
# Relative up/down level difference |lower - upper| / max(lower, upper) below which
# there is no vertical cue. ASSUMPTION (see VERTICAL.md for the observed distribution).
VERTICAL_THRESHOLD = 0.1
# Dead zone around the bat's horizontal plane for the above/below split (deg).
# ASSUMPTION; rows within +-DEAD_ZONE_DEG count for neither half.
DEAD_ZONE_DEG = 5.0
# Floor/ceiling reflectors: only points within this horizontal radius of the focus
# bat are considered (m). ASSUMPTION for speed; the closest point per 10 deg azimuth
# segment of a surface below/above the bat is always much closer than this.
SURFACE_RADIUS = 6.0
# Grid spacing of the floor/ceiling reflector grids (m). 0.1 m = the wall reflector
# spacing (ExtraArenas.REFLECTOR_SPACING 0.1045 m, ReadArena 0.1 m pixels). Because the
# closest point per azimuth segment is selected before get_pulses, a fine grid is cheap.
# 0.2 m changed the selected echo levels by ~2 dB (median) and was rejected; see
# SCRIPT_Vertical.py --diagnostics (0.05 / 0.1 / 0.2 m compared).
SURFACE_SPACING = 0.1
# After a floor/ceiling crossing z is put this far inside the bound (m). ASSUMPTION.
CLAMP_MARGIN = 0.02
# Speed after any crossing (m/s): same as the original wall-crossing recovery.
RECOVERY_SPEED = 1
# Route prior (off by default): look-ahead distance along the heading used to get
# the local corridor slope (m). ASSUMPTION.
SLOPE_LOOKAHEAD = 1.0
# Up/down level computation: 'full' (both ears for both halves, 4 cochlear runs,
# default) or 'louder_ear' (only the ear that was louder in the ILD, 2 runs).
VERTICAL_MODE = 'full'
# Leave rows masked at -1000 dB by get_pulses (non-closest wall points) out of the
# two halves? They are clipped to 0 dB SPL (20 uPa) by Tadarida.get_decibels and are
# inaudible. Default False = exactly the ILD pipeline on each half. Dropping them saves
# only ~2% of runtime (most masked rows are distant walls inside the dead zone) and gave
# the same up/down decision in 100% of the bat-steps checked (--diagnostics).
DROP_MASKED_IN_HALVES = False
MASKED_LEVEL = -500.0        # rows with 'maxed' below this are the -1000 dB masked ones
GRAVITY = 9.81

SUPPORTED_CONDITIONS = ('default', 'no_others', 'cohesion', 'random', 'perched', 'perched2')


class FlatFloor:
    """Flat floor_height profile at 0 for arenas without one (picklable)."""
    is_flat = True
    height_difference = 0.0

    def __call__(self, x, y):
        result = numpy.zeros(numpy.broadcast(numpy.asarray(x, dtype=float),
                                             numpy.asarray(y, dtype=float)).shape)
        return float(result) if result.ndim == 0 else result


def gamma_of_pitch(pitch):
    """pyBat pitch (deg, > 0 nose down) -> flight-path angle (deg, > 0 climbing)."""
    return -pitch


def pitch_of_gamma(gamma):
    return -gamma


def split_above_below(elevation, dead_zone=DEAD_ZONE_DEG):
    """Boolean masks (upper, lower) for arrival elevations (deg, bat frame)."""
    elevation = numpy.asarray(elevation, dtype=float)
    return elevation > dead_zone, elevation < -dead_zone


def vertical_decision(upper, lower, threshold=VERTICAL_THRESHOLD):
    """+1 = steer up (lower half louder), -1 = steer down, 0 = no cue.
    Returns (sign, relative difference (lower - upper) / max(lower, upper))."""
    reference = max(upper, lower)
    if not numpy.isfinite(reference) or reference <= 0:
        return 0, 0.0
    relative = (lower - upper) / reference
    if relative > threshold:
        return 1, relative
    if relative < -threshold:
        return -1, relative
    return 0, relative


def steepest_climb_angle(arena):
    """atan of the steepest floor_height slope along the arena path (deg)."""
    samples = arena.get('floor_height_samples')
    if samples is None or len(samples) < 2 or not arena.get('height_difference', 0):
        return 0.0
    ds = numpy.linalg.norm(numpy.diff(samples[:, :2], axis=0), axis=1)
    dh = numpy.diff(samples[:, 2])
    ok = ds > 1e-9
    return float(numpy.degrees(numpy.arctan(numpy.max(numpy.abs(dh[ok] / ds[ok])))))


def surface_grid(arena, spacing=SURFACE_SPACING, corridor_height=CORRIDOR_HEIGHT, floor=None):
    """Floor and ceiling reflector grid over the arena polygon (holes excluded)."""
    poly = arena['edge_poly']
    floor = floor if floor is not None else (arena.get('floor_height') or FlatFloor())
    minx, miny, maxx, maxy = poly.bounds
    xs = numpy.arange(numpy.floor(minx / spacing), numpy.ceil(maxx / spacing) + 1) * spacing
    ys = numpy.arange(numpy.floor(miny / spacing), numpy.ceil(maxy / spacing) + 1) * spacing
    X, Y = numpy.meshgrid(xs, ys)
    inside = shapely.contains_xy(poly, X, Y)
    xy = numpy.column_stack((X[inside], Y[inside]))
    mid = numpy.asarray(floor(xy[:, 0], xy[:, 1]), dtype=float)
    return {'xy': xy, 'floor_z': mid - corridor_height / 2, 'ceiling_z': mid + corridor_height / 2,
            'tree': cKDTree(xy), 'spacing': spacing}


def select_surface_points(grid, radius, focus_bat, surface):
    """Floor or ceiling points within `radius`, reduced to the closest point per 10 deg
    azimuth segment exactly as PulseGeneration.get_pulses selects them ('walls' uses
    the emission azimuth, 'walls2' the hearing azimuth: both in the focus bat's frame).
    Returns (points N x 3, bat-frame az/el/dist N x 3)."""
    index = grid['tree'].query_ball_point([focus_bat.x, focus_bat.y], radius)
    if len(index) < 2:
        return numpy.zeros((0, 3)), numpy.zeros((0, 3))
    index = numpy.asarray(index)
    z = grid['floor_z'][index] if surface == 'floor' else grid['ceiling_z'][index]
    points = numpy.column_stack((grid['xy'][index], z))
    relative = focus_bat.world2bat(points, spherical=True)
    distance = relative[:, 2].copy()
    distance[distance < 0.1] = 0.1
    selected = PulseGeneration.closest_point_per_segment(relative[:, 0], distance) == 1
    return points[selected], relative[selected]


def corridor_bounds(floor, corridor_height, x, y):
    """(floor, ceiling) z at a horizontal position; floor(x, y) is the MID height."""
    mid = float(floor(x, y))
    return mid - corridor_height / 2, mid + corridor_height / 2


class VerticalSwarm(Swarm.Swarm):
    def __init__(self, nr_of_bats, arena, name='swarm', condition='default', replication=None,
                 vertical=True, floor_ceiling_acoustics=None,
                 corridor_height=CORRIDOR_HEIGHT, gamma_up_max=GAMMA_UP_MAX,
                 gamma_down_max=GAMMA_DOWN_MAX, a_total=A_TOTAL, tau_relax=TAU_RELAX,
                 vertical_threshold=VERTICAL_THRESHOLD, dead_zone=DEAD_ZONE_DEG,
                 surface_radius=SURFACE_RADIUS, surface_spacing=SURFACE_SPACING,
                 route_prior=False, vertical_mode=VERTICAL_MODE,
                 drop_masked=DROP_MASKED_IN_HALVES, diagnose_modes=False,
                 surface_echoes=SURFACE_ECHOES, vertical_limit=VERTICAL_LIMIT, turn_g=TURN_G):
        # Original constructor: identical random draws (start position, z, yaw)
        super().__init__(nr_of_bats, arena, name=name, condition=condition,
                         replication=replication)
        if floor_ceiling_acoustics is None:
            floor_ceiling_acoustics = vertical
        if vertical_mode not in ('full', 'louder_ear'):
            raise ValueError("vertical_mode must be 'full' or 'louder_ear'")
        if surface_echoes not in ('above', 'slices'):
            raise ValueError("surface_echoes must be 'above' or 'slices'")
        self.surface_echoes = surface_echoes
        self.vertical_limit = vertical_limit
        self.turn_g = turn_g
        self.vertical = bool(vertical)
        self.floor_ceiling_acoustics = bool(floor_ceiling_acoustics)
        self.extended = self.vertical or self.floor_ceiling_acoustics
        if self.extended and condition not in SUPPORTED_CONDITIONS:
            raise ValueError("VerticalSwarm supports conditions %s when vertical movement or "
                             "floor/ceiling acoustics are on" % (SUPPORTED_CONDITIONS,))
        self.corridor_height = float(corridor_height)
        self.gamma_up_max = float(gamma_up_max)
        self.gamma_down_max = float(gamma_down_max)
        self.a_total = float(a_total)
        self.tau_relax = float(tau_relax)
        self.vertical_threshold = float(vertical_threshold)
        self.dead_zone = float(dead_zone)
        self.surface_radius = float(surface_radius)
        self.surface_spacing = float(surface_spacing)
        self.route_prior = bool(route_prior)
        self.vertical_mode = vertical_mode
        self.drop_masked = bool(drop_masked)
        self.diagnose_modes = bool(diagnose_modes)
        self.floor = arena.get('floor_height') or FlatFloor()
        self.floor_positions = []      # [bat id, step, x, y, z] per floor crossing
        self.ceiling_positions = []    # [bat id, step, x, y, z] per ceiling crossing
        self.step_seconds = []         # wall-clock time per simulation_step

        # VERTICAL: start heights relative to the local floor_height (no extra RNG)
        for bat in self.active_bats:
            if self.vertical:
                offset = float(self.floor(bat.x, bat.y))
                bat.body_abs.position = numpy.array([bat.x, bat.y, bat.z + offset])
            bat.heading = float(bat.body_abs.yaw)
            bat.gamma = 0.0
        self.start_out_of_bounds = 0
        if self.vertical:
            for bat in self.active_bats:
                low, high = self.bounds(bat.x, bat.y)
                if not (low < bat.z < high):
                    self.start_out_of_bounds += 1
            if self.start_out_of_bounds:
                warnings.warn("%d bats start outside the floor/ceiling bounds (H = %.2f m)"
                              % (self.start_out_of_bounds, self.corridor_height))

        self.grid = None
        if self.floor_ceiling_acoustics and self.surface_echoes == 'above':
            self.grid = surface_grid(arena, self.surface_spacing, self.corridor_height, self.floor)

    # ----------------------------------------------------------------------
    # Copy of Swarm.simulation_step. Changes are marked '# VERTICAL:'.
    # ----------------------------------------------------------------------
    def simulation_step(self, bat_order=None, one_bat=False):
        step_start = time.time()  # VERTICAL: runtime per step (not logged per bat in off/off mode)
        if bat_order is None:
            bat_order = list(range(self.nr_of_bats))
            random.shuffle(bat_order)

        for bat_nr in bat_order:
            current_bat = self.__getitem__(bat_nr)
            pulses1, meta1, pulses2, meta2 = self.get_pulses_single_bat(bat_nr)
            # VERTICAL: floor/ceiling echoes as separate reflector sets, plus 'elevation'/'surface' columns
            if self.extended:
                pulses1, pulses2, surface_log = self.add_vertical_columns(bat_nr, pulses1)
            delays = Tadarida.get_delays(pulses1, max_delay=self.pulse_interval)
            delays1 = delays * 1.0

            left_cochlear1, _ = Tadarida.pulses2cochlear(pulses1, side='left', condition=self.condition, delays=delays, max_delay=self.processing_interval)
            right_cochlear1, _ = Tadarida.pulses2cochlear(pulses1, side='right', condition=self.condition, delays=delays, max_delay=self.processing_interval)

            max_across_ears1 = numpy.maximum(left_cochlear1, right_cochlear1)
            max_index = numpy.argmax(max_across_ears1)

            left_integrated1 = numpy.sum(left_cochlear1[max_index - half_width:max_index + half_width])
            right_integrated1 = numpy.sum(right_cochlear1[max_index - half_width:max_index + half_width])

            # in case of not differential
            left_integrated2 = left_integrated1 * 1.0
            right_integrated2 = right_integrated1 * 1.0

            if self.condition == 'differential':
                # in this case:
                # 1: walls, walls2,
                # 2: walls, walls2 + echoes, calls, echoes2
                delays = Tadarida.get_delays(pulses2, max_delay=self.pulse_interval)
                left_cochlear2, _ = Tadarida.pulses2cochlear(pulses2, side='left', condition=self.condition, delays=delays, max_delay=self.processing_interval)
                right_cochlear2, _ = Tadarida.pulses2cochlear(pulses2, side='right', condition=self.condition, delays=delays, max_delay=self.processing_interval)

                max_across_ears2 = numpy.maximum(left_cochlear2, right_cochlear2)
                max_index = numpy.argmax(max_across_ears2)

                left_integrated2 = numpy.sum(left_cochlear2[max_index - half_width:max_index + half_width])
                right_integrated2 = numpy.sum(right_cochlear2[max_index - half_width:max_index + half_width])

            # VERTICAL: upper/lower integrated levels over the same window as the ILD
            if self.vertical:
                vertical_log = self.vertical_levels(pulses1, delays1, max_index,
                                                    left_integrated1, right_integrated1)

            # subsample this for memory reasons
            # To save storage, pulses are only stored every 20 simulation steps.
            # At each stored step, the pulses from all bats are added to all_pulse_data.
            # This means the total number of stored pulses is greater than the number of simulation steps.
            if self.simulation_step_nr % 20 == 0: self.all_pulse_data.append(pulses1)

            maxed1 = max(left_integrated1, right_integrated1)
            maxed2 = max(left_integrated2, right_integrated2)

            diffed1 = right_integrated1 - left_integrated1
            diffed2 = right_integrated2 - left_integrated2

            # This is for all conditions except the differential condition and the insensitive condition
            sign = numpy.sign(diffed1)
            # This is for the differential condition
            if (maxed2 - maxed1) > 350: sign = numpy.sign(diffed2)  # 2: walls, walls2 + echoes, calls, echoes2
            # This is for the cohesion condition
            if self.condition == 'cohesion':
                sign = - numpy.sign(diffed1)
                if maxed1 > 700: sign = numpy.sign(diffed1)

            if self.condition == 'muted':
                focus_bat_calls = bat_nr % 2 == self.simulation_step_nr % 2
                if not focus_bat_calls: sign = -sign

            current_bat.speed = current_bat.speed + ((8 / 33) * 0.5)
            if current_bat.speed > self.max_speed: current_bat.speed = self.max_speed
            if current_bat.speed < 1: current_bat.speed = 1
            speed = current_bat.speed

            magnitude = Holderied.turning_rate(speed, self.turn_g)
            if self.condition == 'random': sign = random.choice([-1, 1])
            speed_rot = magnitude * sign

            step = str(self.simulation_step_nr)
            replication = str(self.replication)
            condition = str(self.condition)
            bat = str(bat_nr)
            output_str = f'Bat {bat}\tStep {step} of replication {replication}, condition {condition}. {maxed1}, {maxed2}'
            print(output_str)

            # VERTICAL: decoupled heading / flight-path angle update instead of Bat.motion
            if self.vertical:
                motion_log = self.vertical_motion(current_bat, speed_rot, speed, vertical_log['vertical_sign'])
            else:
                current_bat.motion(body_y=speed_rot, speed=speed, time=self.pulse_interval, steps=1, update_log=False)
            corrected = False
            current_position = current_bat.position.copy()
            in_arena = self.in_arena(current_position[0:2])

            if not in_arena and self.arena_type != 'open':
                outside_xy = list(current_position[0:2])
                outside_xy_entry = [current_bat.id, self.simulation_step_nr] + outside_xy
                self.outside_positions.append(outside_xy_entry)
                corrected = True
                current_bat.speed = 1
                current_bat_z = current_bat.z

                # get mean bat position
                bat_positions = self.bat_positions
                mean_bat_position = numpy.mean(bat_positions, axis=0)
                mean_bat_position[2] = current_bat_z
                # get edge point
                # VERTICAL: non-mutating helper when vertical (Swarm.get_closest_point writes z into the arena arrays)
                if self.vertical:
                    edge_distance, edge_point = self.closest_point_xy(bat_nr, type='edge')
                else:
                    edge_distance, edge_point = self.get_closest_point(bat_nr, type='edge')
                edge_point[2] = current_bat_z
                # get center point
                # VERTICAL: non-mutating helper when vertical
                if self.vertical:
                    center_distance, center_point = self.closest_point_xy(bat_nr, type='center')
                else:
                    center_distance, center_point = self.get_closest_point(bat_nr, type='center')
                temp_frame = Geometry.Frame(position=edge_point)

                # set target and face it
                target = center_point
                az, el, dist = temp_frame.world2frame(target, spherical=True)
                # VERTICAL: keep gamma, set heading explicitly
                if self.vertical:
                    current_bat.heading = float(az)
                    current_bat.goto(x=edge_point[0], y=edge_point[1], z=current_bat_z, yaw=az,
                                     pitch=pitch_of_gamma(current_bat.gamma), roll=0, update_log=False)
                else:
                    current_bat.goto(x=edge_point[0], y=edge_point[1], yaw=az, update_log=False)

            # VERTICAL: floor/ceiling crossing (corrected like a wall crossing when vertical)
            if self.extended:
                floor_crossed, ceiling_crossed = self.check_floor_ceiling(current_bat)

            closest_wall = meta1.loc['walls', 'min_distance']
            closest_echo = meta2.loc['echoes', 'min_distance']

            # VERTICAL: non-mutating helper when vertical
            if self.vertical:
                center_distance, _ = self.closest_point_xy(bat_nr, type='center')
            else:
                center_distance, _ = self.get_closest_point(bat_nr, type='center')

            # To get some properties of the pulses before turning them into cochlear signals
            if condition == 'differential':
                processed = process_pulses(pulses2, self.condition)
            else:
                processed = process_pulses(pulses1, self.condition)

            extra_log_items = copy.copy(processed)

            extra_log_items['corrected'] = corrected
            extra_log_items['left_integrated'] = left_integrated1
            extra_log_items['right_integrated'] = right_integrated1
            extra_log_items['max_integrated'] = maxed1
            extra_log_items['closest_echo'] = closest_echo
            extra_log_items['closest_wall'] = closest_wall
            extra_log_items['closest'] = min(closest_echo, closest_wall)
            extra_log_items['simulation_step'] = self.simulation_step_nr
            extra_log_items['speed'] = speed
            extra_log_items['maxed'] = max(maxed1, maxed2)
            extra_log_items['center_distance'] = center_distance
            # VERTICAL: extra log columns (only when the extension is on, so off/off logs stay identical)
            if self.extended:
                extra_log_items.update(surface_log)
                extra_log_items.update(self.height_log(current_bat))
                extra_log_items['floor_crossed'] = floor_crossed
                extra_log_items['ceiling_crossed'] = ceiling_crossed
                if not self.vertical:
                    vertical_log = self.empty_vertical_log()
                    motion_log = {'a_h': numpy.nan, 'a_v': numpy.nan}
                extra_log_items.update(vertical_log)
                extra_log_items.update(motion_log)
                extra_log_items['gamma'] = current_bat.gamma
                extra_log_items['heading'] = current_bat.heading
            current_bat.update_log(extra_log_entries=extra_log_items)
            if one_bat: break
        self.simulation_step_nr = self.simulation_step_nr + 1
        self.step_seconds.append(time.time() - step_start)  # VERTICAL: runtime

        selected_delays = delays1 < self.processing_interval
        # select those rows from pulse1 where selected_delays is True
        pulses1 = pulses1[selected_delays]

        return pulses1  # return the pulses for the last bat (which will be random)

    # ----------------------------------------------------------------------
    # Geometry helpers
    # ----------------------------------------------------------------------
    def bounds(self, x, y):
        """(floor, ceiling) z at a horizontal position."""
        low, high = corridor_bounds(self.floor, self.corridor_height, x, y)
        return low, high if x < self.arena.get('open_beyond', math.inf) else math.inf      # OpenArenas: no ceiling

    def closest_point_xy(self, bat_nr, type):
        """Like Swarm.get_closest_point(ignore_z=True) but returns a COPY of the
        point (with z = 0, as the original) and never writes into the arena arrays."""
        if type == 'edge': points = self.edge_points
        if type == 'end': points = self.end_region
        if type == 'center': points = self.center_points
        current = self.active_bats[bat_nr]
        distances = numpy.hypot(points[:, 0] - current.x, points[:, 1] - current.y)
        index = numpy.argmin(distances)
        point = numpy.array(points[index, :], dtype=float)
        point[2] = 0
        return distances[index], point

    def remove_bats_in_end_region_3d(self, threshold=0.15):
        """Exit test for sloped arenas with vertical movement: horizontal distance to
        the exit zone below `threshold` (as Swarm.remove_bats_in_end_region) AND z
        within the corridor bounds at the floor_height of the closest exit point."""
        result = []
        indices_to_remove = []
        end = self.end_region
        for i, current in enumerate(self.active_bats):
            distances = numpy.hypot(end[:, 0] - current.x, end[:, 1] - current.y)
            index = numpy.argmin(distances)
            low, high = self.bounds(end[index, 0], end[index, 1])
            in_region = distances[index] < threshold and low <= current.z <= high
            result.append(in_region)
            if in_region: indices_to_remove.append(i)
        for i in indices_to_remove:
            self.inactive_bats.append(copy.copy(self.active_bats[i]))
        self.active_bats = [b for i, b in enumerate(self.active_bats) if i not in indices_to_remove]
        return numpy.array(result)

    def height_log(self, bat):
        low, high = self.bounds(bat.x, bat.y)
        mid = (low + high) / 2
        return {'floor_mid': mid, 'z_rel': bat.z - mid, 'height_above_floor': bat.z - low,
                'distance_to_ceiling': high - bat.z}

    def check_floor_ceiling(self, bat):
        """Floor/ceiling crossing. With vertical movement: count, clamp z inside with
        CLAMP_MARGIN, slow to RECOVERY_SPEED, level flight (gamma = 0). Without
        vertical movement the bat keeps its fixed height (original model); a step
        outside the bounds is only counted (diagnostic for the sloped controls)."""
        low, high = self.bounds(bat.x, bat.y)
        floor_crossed = bat.z < low
        ceiling_crossed = bat.z > high
        if not (floor_crossed or ceiling_crossed):
            return False, False
        entry = [bat.id, self.simulation_step_nr, bat.x, bat.y, bat.z]
        if floor_crossed: self.floor_positions.append(entry)
        if ceiling_crossed: self.ceiling_positions.append(entry)
        if self.vertical:
            new_z = low + CLAMP_MARGIN if floor_crossed else high - CLAMP_MARGIN
            bat.speed = RECOVERY_SPEED
            bat.gamma = 0.0
            bat.goto(z=new_z, yaw=bat.heading, pitch=0, roll=0, update_log=False)
        return bool(floor_crossed), bool(ceiling_crossed)

    # ----------------------------------------------------------------------
    # Acoustics: floor/ceiling reflectors and the elevation of every pulse
    # ----------------------------------------------------------------------
    def surface_reflectors(self, focus_bat, surface):
        return select_surface_points(self.grid, self.surface_radius, focus_bat, surface)

    def add_vertical_columns(self, index, pulses1):
        """Adds 'surface' and 'elevation' (arrival elevation in the focus bat's frame,
        deg) to the pulses of Swarm.get_pulses_single_bat and appends the floor and
        ceiling echoes ('walls' and 'walls2' per surface, separate get_pulses calls)."""
        focus_bat = self.active_bats[index]
        others = copy.copy(self.active_bats)
        others.pop(index)
        n_others = len(others)
        pulses1 = pulses1.copy()

        relative_others, _ = focus_bat.get_others_relative_positions(others, spherical=True)
        relative_others = numpy.atleast_2d(relative_others)
        el_others = relative_others[:, 1]
        el_walls = focus_bat.world2bat(self.edge_points, spherical=True)[:, 1]
        per_type = {'echoes': (el_others, 'bat'), 'calls': (el_others, 'bat'),
                    'echoes2': (numpy.tile(el_others, n_others), 'bat'),
                    'walls': (el_walls, 'wall'), 'walls2': (numpy.tile(el_walls, n_others), 'wall')}
        if len(self.perched_bats):
            relative_perched, _ = focus_bat.get_others_relative_positions(self.perched_bats, spherical=True)
            per_type['perched'] = (numpy.atleast_2d(relative_perched)[:, 1], 'perched')
        elevation = numpy.full(len(pulses1), numpy.nan)
        surface = numpy.full(len(pulses1), '', dtype=object)
        types = pulses1['pulse_type'].values
        for pulse_type in numpy.unique(types):
            mask = types == pulse_type
            values, label = per_type[pulse_type]
            if mask.sum() != len(values):
                raise RuntimeError("cannot match %s rows to elevations (%d vs %d)"
                                   % (pulse_type, mask.sum(), len(values)))
            elevation[mask] = values
            surface[mask] = label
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
                    pulses, _ = PulseGeneration.get_pulses(focus_bat, others, points,
                                                           self.perched_bats, pulse_type)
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
        pulses2 = copy.copy(pulses1)
        return pulses1, pulses2, log

    def add_slices(self, focus_bat, others, index, parts, log):
        """surface_echoes='slices': appends the echoes of both surfaces to parts and counts them in log."""
        for name in ('floor', 'ceiling'):
            tables, log['n_%s_echoes' % name] = SurfaceEchoes.get_pulses(self, focus_bat, others, name)
            for table in tables:
                if len(table):
                    table['focus_bat'] = index
                    parts.append(table)
                    log['n_surface_rows'] += len(table)

    # ----------------------------------------------------------------------
    # Vertical steering
    # ----------------------------------------------------------------------
    def empty_vertical_log(self):
        return {'upper_integrated': numpy.nan, 'lower_integrated': numpy.nan,
                'vertical_relative': numpy.nan, 'vertical_sign': 0,
                'vertical_sign_louder_ear': numpy.nan, 'vertical_sign_other_masking': numpy.nan}

    def half_level(self, pulses, delays, mask, max_index, sides):
        """Integrated cochlear level of a subset of the pulses (max over `sides`)."""
        selected = pulses[mask]
        selected_delays = delays[mask]
        if self.condition == 'no_others':
            # pulses2cochlear drops these rows itself, which would misalign the delays
            keep = ~selected['pulse_type'].isin(['echoes', 'calls']).values
            selected, selected_delays = selected[keep], selected_delays[keep]
        if len(selected) == 0:
            return 0.0
        levels = []
        for side in sides:
            cochlear, _ = Tadarida.pulses2cochlear(selected, side=side, condition=self.condition,
                                                   delays=selected_delays,
                                                   max_delay=self.processing_interval)
            levels.append(numpy.sum(cochlear[max_index - half_width:max_index + half_width]))
        return float(max(levels))

    def vertical_levels(self, pulses1, delays, max_index, left_integrated, right_integrated):
        elevation = pulses1['elevation'].values
        upper, lower = split_above_below(elevation, self.dead_zone)
        audible = pulses1['maxed'].values > MASKED_LEVEL
        louder_ear = ['right'] if right_integrated > left_integrated else ['left']
        sides = ['left', 'right'] if self.vertical_mode == 'full' else louder_ear
        keep = audible if self.drop_masked else numpy.ones(len(pulses1), dtype=bool)
        upper_level = self.half_level(pulses1, delays, upper & keep, max_index, sides)
        lower_level = self.half_level(pulses1, delays, lower & keep, max_index, sides)
        sign, relative = vertical_decision(upper_level, lower_level, self.vertical_threshold)
        log = {'upper_integrated': upper_level, 'lower_integrated': lower_level,
               'vertical_relative': relative, 'vertical_sign': sign,
               'vertical_sign_louder_ear': numpy.nan, 'vertical_sign_other_masking': numpy.nan}
        if self.diagnose_modes:
            # alternative computations, logged only (they do not steer)
            u = self.half_level(pulses1, delays, upper & keep, max_index, louder_ear)
            l = self.half_level(pulses1, delays, lower & keep, max_index, louder_ear)
            log['vertical_sign_louder_ear'] = vertical_decision(u, l, self.vertical_threshold)[0]
            # the other choice of DROP_MASKED_IN_HALVES
            other = numpy.ones(len(pulses1), dtype=bool) if self.drop_masked else audible
            u = self.half_level(pulses1, delays, upper & other, max_index, sides)
            l = self.half_level(pulses1, delays, lower & other, max_index, sides)
            log['vertical_sign_other_masking'] = vertical_decision(u, l, self.vertical_threshold)[0]
        return log

    def vertical_cue(self, bat_nr):
        """The ILD and up/down computation of simulation_step for the current state,
        without moving anything (for tests and diagnostics; consumes RNG)."""
        pulses1, meta1, _, _ = self.get_pulses_single_bat(bat_nr)
        pulses1, _, surface_log = self.add_vertical_columns(bat_nr, pulses1)
        delays = Tadarida.get_delays(pulses1, max_delay=self.pulse_interval)
        left, _ = Tadarida.pulses2cochlear(pulses1, side='left', condition=self.condition, delays=delays, max_delay=self.processing_interval)
        right, _ = Tadarida.pulses2cochlear(pulses1, side='right', condition=self.condition, delays=delays, max_delay=self.processing_interval)
        max_index = numpy.argmax(numpy.maximum(left, right))
        left_integrated = numpy.sum(left[max_index - half_width:max_index + half_width])
        right_integrated = numpy.sum(right[max_index - half_width:max_index + half_width])
        log = self.vertical_levels(pulses1, delays, max_index, left_integrated, right_integrated)
        log.update(surface_log)
        log['max_integrated'] = max(left_integrated, right_integrated)
        log['pulses'] = pulses1
        return log

    def preferred_gamma(self, bat):
        """0 (level) by default; with route_prior the local corridor slope along the
        current heading (from floor_height)."""
        if not self.route_prior or getattr(self.floor, 'is_flat', True):
            return 0.0
        heading = math.radians(bat.heading)
        x2 = bat.x + SLOPE_LOOKAHEAD * math.cos(heading)
        y2 = bat.y + SLOPE_LOOKAHEAD * math.sin(heading)
        slope = (float(self.floor(x2, y2)) - float(self.floor(bat.x, bat.y))) / SLOPE_LOOKAHEAD
        return float(numpy.clip(math.degrees(math.atan(slope)), -self.gamma_down_max, self.gamma_up_max))

    def vertical_acceleration(self, a_h):
        """Largest up/down acceleration (m/s^2) next to the left/right one a_h of this step."""
        a_v = math.sqrt(max(self.a_total ** 2 - a_h ** 2, 0.0))
        return a_v if self.vertical_limit is None else min(a_v, self.vertical_limit * GRAVITY)

    def vertical_motion(self, bat, speed_rot, speed, vertical_sign):
        """Move one step with heading and flight-path angle set explicitly.

        Heading: psi += speed_rot * dt (speed_rot = original 2 g yaw rate, deg/s).
        Gamma: the vertical turn rate is a_v / speed with a_v = sqrt(A_TOTAL^2 - a_h^2),
        a_h = horizontal (lateral) acceleration of this step = v cos(gamma) |yaw rate|.
        As in Frame.move, the rotation is applied first and the bat then moves
        speed * dt along the new direction."""
        dt = self.pulse_interval
        gamma = bat.gamma
        yaw_rate = math.radians(speed_rot)
        a_h = speed * math.cos(math.radians(gamma)) * abs(yaw_rate)
        a_v = self.vertical_acceleration(a_h)
        max_change = math.degrees(a_v / speed * dt)
        if vertical_sign != 0:
            new_gamma = gamma + vertical_sign * max_change
        else:
            target = self.preferred_gamma(bat)
            change = (target - gamma) * (1 - math.exp(-dt / self.tau_relax))
            new_gamma = gamma + float(numpy.clip(change, -max_change, max_change))
        new_gamma = float(numpy.clip(new_gamma, -self.gamma_down_max, self.gamma_up_max))
        new_heading = Geometry.map2pi(bat.heading + speed_rot * dt)
        new_heading = float(new_heading)

        g, h = math.radians(new_gamma), math.radians(new_heading)
        step = speed * dt
        x = bat.x + step * math.cos(g) * math.cos(h)
        y = bat.y + step * math.cos(g) * math.sin(h)
        z = bat.z + step * math.sin(g)
        bat.goto(x=x, y=y, z=z, yaw=new_heading, pitch=pitch_of_gamma(new_gamma), roll=0,
                 update_log=False)
        bat.clock += dt   # Bat.motion advances the clock; goto does not
        bat.gamma = new_gamma
        bat.heading = new_heading
        return {'a_h': a_h, 'a_v': a_v}
