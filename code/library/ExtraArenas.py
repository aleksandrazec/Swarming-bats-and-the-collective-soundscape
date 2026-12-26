"""
ExtraArenas.py - additional arenas for the swarm simulation, built directly as
shapely geometry (metres) instead of SVG -> PNG -> edge detection.

    from library import ExtraArenas
    arena = ExtraArenas.build_arena('urban_pillars')            # registered arena
    arena = ExtraArenas.build_arena('sloped', height_difference=3.0)  # override a parameter
    swarm = Swarm.Swarm(25, arena=arena)                         # works unchanged

    python library/ExtraArenas.py          # build, check and plot every arena (PNGs in output/)
    python library/ExtraArenas.py --show   # same, and open the figures

build_arena() returns a dict with the same keys and array shapes (N x 3) as
ReadArena.read_arena(), so Swarm.Swarm, Utils.plot_swarm and the metrics code
work unchanged:

    edge_points          wall reflectors (outer walls AND every obstacle outline)
    sorted_edge_points   outer wall in order, closed (used only for plotting)
    edge_poly            Polygon(exterior, holes=[obstacles]); check_within() uses it
    start_region         0.1 m grid of start positions
    end_region           0.1 m grid of the exit zone
    center_points        recovery targets after a wall crossing
    start_image          boolean raster of the start region (0.1 m cells)
    start_surface        start area in m2 (number of grid points x 0.1^2, as in ReadArena)
    base_name            arena name (never 'open', which Swarm special-cases)

Extra keys (ignored by Swarm):

    floor_height         FloorProfile: callable floor_height(x, y) -> floor height in m
    height_difference    exit floor height minus entrance floor height (m)
    floor_height_samples N x 3 array [x, y, floor height] along the arena's path
    obstacle_rings       list of N x 3 arrays, one per obstacle outline (for plotting)
    edge_normals         N x 2 unit normals of edge_points, pointing into the free space
    family, params       which builder made the arena and with which parameters
    recovery_check       result of check_recovery() for the final centre points

GEOMETRY CHOICES (and why)
--------------------------
* Reflector spacing REFLECTOR_SPACING = 0.1045 m: the branched arena has 1968
  edge points on a 205.7 m outline (measured with ReadArena.read_arena('branched',
  scale=0.1)). The number and density of reflectors sets the loudness of the wall
  echoes, so it is kept the same. Run this file to see the comparison.
* Reflector z: uniform in [-1, 1] m like Utils.symmetric_uniform(..., 1), plus the
  local floor height (only non-zero in the sloped arenas).
* Start and exit zones: discs with the same area as the originals' start region
  (12.2 m2, radius 1.97 m), sampled on a 0.1 m grid like the original pixel grid,
  so 25 bats start at the same density.
* All arenas start at the west end and lead in +x, because Swarm draws the
  initial heading from [-10, 10] degrees (it always starts flying in +x).
* Centre points = skeleton of the rasterised free space (as in ReadArena) plus a
  ring 2.4 m inside every wall (the originals' median corridor half-width), plus
  "rescue" points added by check_recovery(). After a wall crossing Swarm snaps the
  bat onto the closest edge point and aims it at the centre point closest to its
  OUTSIDE position at speed 1 m/s; at that speed it turns about 45 degrees per
  step, so the aim has to point within ~40 degrees of the inward wall normal and
  the straight line to it must stay in free space, otherwise the bat crosses
  again and gets stuck snapping back and forth. check_recovery() simulates
  crossings at every edge point and the builder adds centre points until none fail.

KNOWN INTERACTIONS WITH THE EXISTING CODE (Swarm.py is not modified)
--------------------------------------------------------------------
* Swarm.get_closest_point() writes point[2] = 0 into a numpy view, so during a
  run it overwrites the z of end_region / center_points rows it looks up, and a
  wall crossing sets the z of the snapped reflector to the bat's height. Use
  arena['floor_height'] / arena['floor_height_samples'], not end_region[:, 2], to
  get the height profile after a run.
* Bats keep the fixed height drawn by Swarm (uniform -0.5 .. 0.5 m). The sloped
  arenas therefore only change where the wall reflectors are in z; the exit test
  stays 2D. They become fully meaningful only once vertical movement exists.
"""
import os
import sys

if __name__ == "__main__" and __package__ in (None, ""):
    # allow 'python library/ExtraArenas.py' from code/
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math

import numpy
import shapely
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
from shapely import geometry
from shapely.geometry.polygon import orient
from skimage.morphology import skeletonize

# --------------------------------------------------------------------------
# Constants matched to the original arenas (see module docstring)
# --------------------------------------------------------------------------
REFLECTOR_SPACING = 0.1045   # m between wall reflectors (branched: 205.7 m / 1968 points)
GRID = 0.1                   # m, grid of start/end/centre points (ReadArena: 0.1 m per pixel)
WALL_Z_HALF_RANGE = 1.0      # reflector z uniform in [-1, 1] m (Utils.symmetric_uniform(.., 1))
START_SURFACE = 12.2         # m2, start region area of branched/curved/widened
START_RADIUS = math.sqrt(START_SURFACE / math.pi)   # 1.97 m
CORRIDOR_WIDTH = 5.0         # m, corridor width of the original arenas
CENTRE_OFFSET = 2.4          # m, median corridor half-width of the originals
MIN_CENTRE_CLEARANCE = 0.3   # m, drop skeleton spurs that run into corners
RECOVERY_OFFSET = 0.5        # m, inner curve added where the skeleton gives bad recovery
                             # headings (must stay below the narrowest half-gap, 0.75 m)
CORNER_RADIUS_INSIDE = 0.6   # m, rounding of inside (room / dead-end) corners, >= RECOVERY_OFFSET
CORNER_RADIUS_BUILDING = 0.4 # m, rounding of building / obstacle corners
MAX_STEP = 9 * (1 / 25)      # m, max speed x pulse interval: deepest possible wall crossing
RECOVERY_DEPTHS = (0.05, 0.2, MAX_STEP)
MAX_RECOVERY_ANGLE = 40.0    # deg between recovery heading and inward wall normal
                             # (a bat at 1 m/s turns ~45 deg per step: Holderied.turning_rate)


# --------------------------------------------------------------------------
# Mazar & Yovel (2025, eLife 14:RP105571) roost layout.
# From their Methods: a corridor 14.5 m long x 2.5 m wide with a right-angle
# turn 5.5 m before the exit, an obstacle 1.25 m wide 2.25 m in front of the
# opening, and a 2 x 1.5 m start area at the far end of the corridor.
# Not given in their text (our choices, marked "ours"): turn direction,
# obstacle depth and position across the corridor, exit = whole corridor end.
# --------------------------------------------------------------------------
MY_CORRIDOR_LENGTH = 14.5     # m, along the centre line (theirs)
MY_CORRIDOR_WIDTH = 2.5       # m (theirs)
MY_TURN_BEFORE_EXIT = 5.5     # m, right-angle turn this far before the opening (theirs)
MY_TURN = 'left'              # ours: 'left' or 'right' (direction not stated)
MY_OBSTACLE_WIDTH = 1.25      # m, across the corridor (theirs)
MY_OBSTACLE_DISTANCE = 2.25   # m, in front of the opening (theirs)
MY_OBSTACLE_DEPTH = 0.25      # ours: m, along the corridor (not stated)
MY_OBSTACLE_SIDE = 'centre'   # ours: 'centre', 'left' or 'right' (check their Fig. 1A)
MY_START_LENGTH = 2.0         # m, start area along the corridor (theirs: 2 x 1.5 m)
MY_START_WIDTH = 1.5          # m, start area across the corridor (theirs)
MY_EXIT_DEPTH = 1.0           # ours: short passage behind the opening that holds the exit zone
MY_CORNER_INSIDE = 0.25       # ours: corner rounding, must stay below half the narrowest gap
MY_CORNER_BUILDING = 0.1      # ours: rounding of the obstacle corners


# --------------------------------------------------------------------------
# Floor height
# --------------------------------------------------------------------------
class FloorProfile:
    """Floor height (m) as a function of horizontal position.

    The height is a function of the distance s along a path (the corridor's
    centre line): flat at 0 up to ramp_start, rising to height_difference at
    ramp_end, flat after that. A plain class (not a lambda) so arena dicts can be
    pickled with the results and sent to worker processes.

        floor = arena['floor_height']
        floor(x, y)            # numpy arrays or scalars
        floor.at_distance(s)   # by distance along the path
    """

    def __init__(self, path_xy=None, height_difference=0.0, ramp_start=0.0,
                 ramp_end=None, shape='linear'):
        self.height_difference = float(height_difference)
        self.path_xy = None if path_xy is None else numpy.asarray(path_xy, dtype=float)
        self.length = 0.0 if self.path_xy is None else geometry.LineString(self.path_xy).length
        self.ramp_start = float(ramp_start)
        self.ramp_end = float(self.length if ramp_end is None else ramp_end)
        if shape not in ('linear', 'smooth'):
            raise ValueError("shape must be 'linear' or 'smooth'")
        self.shape = shape
        self._line = None

    @property
    def is_flat(self):
        return self.height_difference == 0 or self.path_xy is None

    def along(self, x, y):
        """Distance along the path of the closest path point to (x, y)."""
        if self._line is None:
            self._line = geometry.LineString(self.path_xy)
        return shapely.line_locate_point(self._line, shapely.points(x, y))

    def at_distance(self, s):
        s = numpy.asarray(s, dtype=float)
        if self.is_flat:
            return numpy.zeros_like(s)
        span = max(self.ramp_end - self.ramp_start, 1e-9)
        u = numpy.clip((s - self.ramp_start) / span, 0.0, 1.0)
        if self.shape == 'smooth':
            u = 0.5 - 0.5 * numpy.cos(numpy.pi * u)
        return self.height_difference * u

    def __call__(self, x, y):
        x = numpy.asarray(x, dtype=float)
        y = numpy.asarray(y, dtype=float)
        if self.is_flat:
            result = numpy.zeros(numpy.broadcast(x, y).shape)
        else:
            result = self.at_distance(self.along(x, y))
        return float(result) if numpy.ndim(result) == 0 else result

    def __repr__(self):
        return ("FloorProfile(height_difference=%g, ramp %.1f-%.1f m of %.1f m, %s)"
                % (self.height_difference, self.ramp_start, self.ramp_end, self.length, self.shape))


class BranchedFloorProfile:
    """Floor height (m) for a corridor that splits: one route per exit, sharing a trunk.

    Every route is flat at 0 up to ramp_start, then changes linearly to its own entry of
    height_differences, reached landing m before the end of the route. The height at
    (x, y) is the average over the routes' points, weighted with a Gaussian of their
    distance to (x, y). Taking the nearest route point instead (as FloorProfile does)
    would give a step where the nearest point switches from one branch to the other.

        floor(x, y)            # numpy arrays or scalars, like FloorProfile
    """
    is_flat = False
    SPACING = 0.5     # m between route points
    SMOOTHING = 0.75  # m, standard deviation of the weights

    def __init__(self, routes, height_differences, ramp_start=3.0, landing=3.0):
        self.routes = [numpy.asarray(route, dtype=float) for route in routes]
        self.height_differences = [float(h) for h in height_differences]
        # one number for the code that only asks "is there a height difference?"
        self.height_difference = max(self.height_differences, key=abs)
        lengths = [geometry.LineString(route).length for route in self.routes]
        self.length = min(lengths)
        self.ramp_start = float(ramp_start)
        # the same ramp on every route, so routes with equal heights agree at the split
        self.ramp_end = self.length - float(landing)
        self.route_samples = []    # per route: x, y, height at the centre line, distance
        for route, length, height in zip(self.routes, lengths, self.height_differences):
            s = numpy.linspace(0, length, int(round(length / self.SPACING)) + 1)
            xy = shapely.get_coordinates(shapely.line_interpolate_point(geometry.LineString(route), s))
            u = numpy.clip((s - self.ramp_start) / (self.ramp_end - self.ramp_start), 0.0, 1.0)
            self.route_samples.append(numpy.column_stack((xy, height * u, s)))
        self._points = numpy.vstack(self.route_samples)

    def _average(self, x, y, column):
        x, y = numpy.broadcast_arrays(numpy.asarray(x, dtype=float), numpy.asarray(y, dtype=float))
        d2 = ((x[..., None] - self._points[:, 0]) ** 2 + (y[..., None] - self._points[:, 1]) ** 2)
        weights = numpy.exp(-(d2 - d2.min(axis=-1, keepdims=True)) / (2 * self.SMOOTHING ** 2))
        result = (weights * self._points[:, column]).sum(axis=-1) / weights.sum(axis=-1)
        return float(result) if numpy.ndim(result) == 0 else result

    def __call__(self, x, y):
        return self._average(x, y, 2)

    def along(self, x, y):
        """Distance from the start along the route (used by plot_arena)."""
        return self._average(x, y, 3)

    def __repr__(self):
        return ("BranchedFloorProfile(height_differences=%s, ramp %.1f-%.1f m)"
                % (self.height_differences, self.ramp_start, self.ramp_end))


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------
def _rings(poly):
    return [poly.exterior] + list(poly.interiors)


def _sample_ring(ring, spacing):
    """Evenly spaced points along a closed ring, with unit tangents."""
    line = geometry.LineString(ring.coords)
    length = line.length
    n = max(int(round(length / spacing)), 8)
    d = numpy.arange(n) * (length / n)
    xy = shapely.get_coordinates(shapely.line_interpolate_point(line, d))
    eps = min(0.01, length / n / 4)
    a = shapely.get_coordinates(shapely.line_interpolate_point(line, (d - eps) % length))
    b = shapely.get_coordinates(shapely.line_interpolate_point(line, (d + eps) % length))
    tangent = b - a
    tangent /= numpy.linalg.norm(tangent, axis=1, keepdims=True)
    return xy, tangent


def _grid_points(geom, spacing=GRID):
    """Points of a global 0.1 m grid (like image pixels) that lie inside geom."""
    if geom.is_empty:
        return numpy.zeros((0, 2))
    minx, miny, maxx, maxy = geom.bounds
    xs = numpy.arange(numpy.floor(minx / spacing), numpy.ceil(maxx / spacing) + 1) * spacing
    ys = numpy.arange(numpy.floor(miny / spacing), numpy.ceil(maxy / spacing) + 1) * spacing
    X, Y = numpy.meshgrid(xs, ys)
    inside = shapely.contains_xy(geom, X, Y)
    return numpy.column_stack((X[inside], Y[inside]))


def _raster(poly, spacing=GRID, pad=3):
    minx, miny, maxx, maxy = poly.bounds
    xs = (numpy.arange(numpy.floor(minx / spacing) - pad, numpy.ceil(maxx / spacing) + pad + 1)) * spacing
    ys = (numpy.arange(numpy.floor(miny / spacing) - pad, numpy.ceil(maxy / spacing) + pad + 1)) * spacing
    X, Y = numpy.meshgrid(xs, ys)
    return X, Y, shapely.contains_xy(poly, X, Y)


def _ray_clearance(poly, origins, directions, max_distance=4.0, step=0.05):
    """Distance from each origin along its direction until the ray leaves poly."""
    ts = numpy.arange(step, max_distance + step, step)
    pts = origins[:, None, :] + directions[:, None, :] * ts[None, :, None]
    inside = shapely.contains_xy(poly, pts[..., 0], pts[..., 1])
    first_out = numpy.where(inside.all(axis=1), len(ts), numpy.argmin(inside, axis=1))
    return numpy.where(first_out == 0, 0.0, ts[numpy.maximum(first_out - 1, 0)])


def _skeleton_centres(poly, boundary_tree):
    X, Y, inside = _raster(poly)
    skeleton = skeletonize(inside)
    pts = numpy.column_stack((X[skeleton], Y[skeleton]))
    clearance, _ = boundary_tree.query(pts)
    return pts[clearance >= MIN_CENTRE_CLEARANCE]


def _offset_centres(poly, offset=CENTRE_OFFSET):
    inner = poly.buffer(-offset)
    if inner.is_empty:
        return numpy.zeros((0, 2))
    parts = list(inner.geoms) if hasattr(inner, 'geoms') else [inner]
    pts = [_sample_ring(ring, GRID)[0] for part in parts for ring in _rings(part)
           if ring.length > 4 * GRID]
    return numpy.vstack(pts) if pts else numpy.zeros((0, 2))


def check_recovery(poly, edge_xy, normals, centres, depths=RECOVERY_DEPTHS,
                   max_angle=MAX_RECOVERY_ANGLE):
    """Simulate Swarm's wall-crossing recovery at every edge point.

    For a bat that crossed the wall by `depth` metres at each edge point, find
    the edge point it is snapped to and the centre point it is aimed at (both the
    closest to its outside position, as in Swarm.simulation_step). A crossing
    fails if the heading is more than max_angle from the inward wall normal, or if
    the straight line to the centre point leaves the free space.
    """
    edge_tree = cKDTree(edge_xy)
    centre_tree = cKDTree(centres)
    cos_limit = math.cos(math.radians(max_angle))
    fractions = numpy.linspace(0, 1, 25)[1:]
    n_checked = 0
    fail_j, fail_room, fail_reason = [], [], []
    for depth in depths:
        outside = edge_xy - normals * depth
        really_outside = ~shapely.contains_xy(poly, outside[:, 0], outside[:, 1])
        outside = outside[really_outside]
        n_checked += len(outside)
        _, j = edge_tree.query(outside)
        dist_centre, k = centre_tree.query(outside)
        e, c = edge_xy[j], centres[k]
        v = c - e
        length = numpy.linalg.norm(v, axis=1)
        cos_angle = (v * normals[j]).sum(axis=1) / numpy.maximum(length, 1e-9)
        bad_angle = cos_angle < cos_limit
        line = e[:, None, :] + v[:, None, :] * fractions[None, :, None]
        bad_line = ~shapely.contains_xy(poly, line[..., 0], line[..., 1]).all(axis=1)
        bad = bad_angle | bad_line
        # how close a new centre point on e's normal must be to become the nearest one
        room = dist_centre - numpy.linalg.norm(outside - e, axis=1) - 0.02
        fail_j.append(j[bad])
        fail_room.append(room[bad])
        fail_reason.append(numpy.where(bad_line[bad], 'line', 'angle'))
    fail_j = numpy.concatenate(fail_j)
    fail_room = numpy.concatenate(fail_room)
    fail_reason = numpy.concatenate(fail_reason)
    return {'n_checked': int(n_checked), 'n_fail': int(len(fail_j)),
            'n_fail_angle': int((fail_reason == 'angle').sum()),
            'n_fail_line': int((fail_reason == 'line').sum()),
            'fail_edge_index': fail_j, 'fail_room': fail_room}


def _centre_points(poly, edge_xy, normals, boundary_tree, max_iterations=8):
    # 1. medial axis (skeleton) + a ring at the originals' corridor half-width
    centres = numpy.vstack((_skeleton_centres(poly, boundary_tree), _offset_centres(poly)))
    centres = numpy.unique(numpy.round(centres, 3), axis=0)
    check = check_recovery(poly, edge_xy, normals, centres)
    # 2. sharp corners / obstacles: the skeleton runs into corners along the bisector,
    #    which gives ~45 degree recovery headings. A smooth curve RECOVERY_OFFSET
    #    inside every wall makes the nearest target lie on the wall normal.
    if check['n_fail']:
        centres = numpy.vstack((centres, _offset_centres(poly, RECOVERY_OFFSET)))
        check = check_recovery(poly, edge_xy, normals, centres)
    # 3. last resort: single rescue points on the normal of edge points that still
    #    fail; an iteration is kept only if it reduces the number of failures
    for _ in range(max_iterations):
        if check['n_fail'] == 0:
            break
        # one rescue point on the inward normal of every failing edge point,
        # close enough to become the nearest centre point of that crossing
        j_all, room_all = check['fail_edge_index'], check['fail_room']
        j = numpy.unique(j_all)
        room = numpy.array([room_all[j_all == jj].min() for jj in j])
        clearance = _ray_clearance(poly, edge_xy[j], normals[j])
        distance = numpy.minimum.reduce([numpy.full(len(j), CENTRE_OFFSET), 0.5 * clearance, room])
        distance = numpy.maximum(distance, 0.08)
        rescue = edge_xy[j] + normals[j] * distance[:, None]
        keep = shapely.contains_xy(poly, rescue[:, 0], rescue[:, 1])
        candidate = numpy.vstack((centres, rescue[keep]))
        candidate_check = check_recovery(poly, edge_xy, normals, candidate)
        if candidate_check['n_fail'] >= check['n_fail']:
            break
        centres, check = candidate, candidate_check
    return centres, check


def round_corners(poly, inside=None, building=None):
    """Round the sharp corners of the free space: inside corners (room and
    dead-end corners) with radius `inside`, building/obstacle corners with radius
    `building`. The original corridors have round caps; with sharp 90 degree
    corners Swarm's wall-crossing recovery aims bats along the corner bisector
    (~45 degrees off the wall normal) and they can cross again. Passages narrower
    than 2 x inside would be removed, so keep inside below half the narrowest gap."""
    inside = CORNER_RADIUS_INSIDE if inside is None else inside
    building = CORNER_RADIUS_BUILDING if building is None else building
    if inside > 0:
        poly = poly.buffer(-inside, quad_segs=16).buffer(inside, quad_segs=16)
    if building > 0:
        poly = poly.buffer(building, quad_segs=16).buffer(-building, quad_segs=16)
    if not isinstance(poly, geometry.Polygon):
        raise ValueError("rounding corners split the arena; use smaller radii")
    return poly


# --------------------------------------------------------------------------
# Assembling the arena dict
# --------------------------------------------------------------------------
def _finalize(name, family, poly, start_geom, end_geom, params, floor=None, path_xy=None):
    poly = orient(poly, sign=1.0)   # exterior CCW, holes CW: free space is LEFT of every ring
    if not poly.is_valid:
        raise ValueError("arena %s: polygon is not valid" % name)
    floor = floor if floor is not None else FloorProfile()

    # Wall reflectors on every ring (outer wall and all obstacles)
    ring_xy, ring_normals, ring_index = [], [], []
    for index, ring in enumerate(_rings(poly)):
        xy, tangent = _sample_ring(ring, REFLECTOR_SPACING)
        ring_xy.append(xy)
        ring_normals.append(numpy.column_stack((-tangent[:, 1], tangent[:, 0])))  # left = inward
        ring_index.append(numpy.full(len(xy), index))
    edge_xy = numpy.vstack(ring_xy)
    normals = numpy.vstack(ring_normals)
    ring_index = numpy.concatenate(ring_index)
    # same draw as Utils.symmetric_uniform(x, 1) in ReadArena, shifted by the local floor
    edge_z = numpy.random.uniform(-WALL_Z_HALF_RANGE, WALL_Z_HALF_RANGE, len(edge_xy))
    edge_z = edge_z + floor(edge_xy[:, 0], edge_xy[:, 1])
    edge_points = numpy.column_stack((edge_xy, edge_z))

    sorted_edge_points = edge_points[ring_index == 0]
    sorted_edge_points = numpy.vstack((sorted_edge_points, sorted_edge_points[:1]))
    obstacle_rings = [edge_points[ring_index == i] for i in range(1, ring_index.max() + 1)]

    # Start and exit zones on the 0.1 m grid, clipped to the free space
    start_xy = _grid_points(start_geom.intersection(poly))
    end_xy = _grid_points(end_geom.intersection(poly))
    start_z = floor(start_xy[:, 0], start_xy[:, 1]) if len(start_xy) else numpy.zeros(0)
    end_z = floor(end_xy[:, 0], end_xy[:, 1]) if len(end_xy) else numpy.zeros(0)

    # Centre points (recovery targets)
    dense = numpy.vstack([_sample_ring(ring, 0.05)[0] for ring in _rings(poly)])
    centres_xy, recovery = _centre_points(poly, edge_xy, normals, cKDTree(dense))
    centre_z = floor(centres_xy[:, 0], centres_xy[:, 1])

    # Start image (boolean raster, as ReadArena's 'start_image')
    X, Y, _ = _raster(poly)
    start_image = shapely.contains_xy(start_geom.intersection(poly), X, Y)

    if path_xy is not None:
        line = geometry.LineString(path_xy)
        s = numpy.arange(0, line.length + 0.25, 0.5)
        pxy = shapely.get_coordinates(shapely.line_interpolate_point(line, s))
        floor_samples = numpy.column_stack((pxy, floor.at_distance(s)))
    else:
        floor_samples = numpy.zeros((0, 3))

    return {
        'edge_points': edge_points,
        'sorted_edge_points': sorted_edge_points,
        'edge_poly': poly,
        'start_region': numpy.column_stack((start_xy, start_z)),
        'end_region': numpy.column_stack((end_xy, end_z)),
        'center_points': numpy.column_stack((centres_xy, centre_z)),
        'start_image': start_image,
        'start_surface': len(start_xy) * GRID ** 2,
        'base_name': name,
        # extra keys
        'floor_height': floor,
        'height_difference': floor.height_difference,
        'floor_height_samples': floor_samples,
        'obstacle_rings': obstacle_rings,
        'edge_normals': normals,
        'family': family,
        'params': dict(params),
        'recovery_check': {k: v for k, v in recovery.items() if not isinstance(v, numpy.ndarray)},
    }


def _disc(x, y, radius=START_RADIUS):
    return geometry.Point(x, y).buffer(radius, quad_segs=32)


# --------------------------------------------------------------------------
# A1: sloped / height-difference corridors
# --------------------------------------------------------------------------
def sloped(name='sloped', height_difference=2.5, path='straight', length=45.0,
           width=CORRIDOR_WIDTH, bend_amplitude=10.0, landing=3.0, profile='linear'):
    """Corridor whose exit floor is `height_difference` m above the entrance.

    path            'straight' (along x) or 'curved' (a bump of bend_amplitude m in y;
                    zero slope at both ends so the start heading is +x)
    length          extent in x of the centre line (m)
    landing         flat floor (m along the centre line) at the start and at the exit
    profile         'linear' or 'smooth' (cosine) ramp between the landings
    The corridor has round end caps like the originals (stroke-linecap: round).
    """
    x = numpy.linspace(0, length, int(length / 0.2) + 1)
    if path == 'straight':
        y = numpy.zeros_like(x)
    elif path == 'curved':
        y = bend_amplitude * 0.5 * (1 - numpy.cos(2 * numpy.pi * x / length))
    else:
        raise ValueError("path must be 'straight' or 'curved'")
    path_xy = numpy.column_stack((x, y))
    centre_line = geometry.LineString(path_xy)
    poly = centre_line.buffer(width / 2, cap_style='round', quad_segs=32)
    floor = FloorProfile(path_xy, height_difference, ramp_start=landing,
                         ramp_end=centre_line.length - landing, shape=profile)
    params = dict(height_difference=height_difference, path=path, length=length, width=width,
                  bend_amplitude=bend_amplitude, landing=landing, profile=profile)
    return _finalize(name, 'sloped', poly, _disc(*path_xy[0]), _disc(*path_xy[-1]),
                     params, floor=floor, path_xy=path_xy)


# --------------------------------------------------------------------------
# A2: urban-like arenas
# --------------------------------------------------------------------------
def urban_canyon(name='urban_canyon', street_width=CORRIDOR_WIDTH, length=45.0,
                 building_length=6.0, gap_width=3.0, side_depth=5.0, sides='both',
                 clear_ends=8.0):
    """Street canyon: a main street between building rows, interrupted by side
    streets (dead-end openings of side_depth m). With sides='both' every side
    street crosses the main street, i.e. it is a four-way intersection.

    street_width     width of the main street (m)
    building_length  length of a building block along the street (m)
    gap_width        width of a side street, the gap between two buildings (m)
    side_depth       how far the side streets go into the building rows (m)
    sides            'both', 'north', 'south' or 'alternate'
    clear_ends       no side streets within this distance of the start and exit (m)
    """
    half = street_width / 2
    pieces = [geometry.box(0, -half, length, half)]
    x = clear_ends
    index = 0
    while x + gap_width <= length - clear_ends + 1e-9:
        north = sides in ('both', 'north') or (sides == 'alternate' and index % 2 == 0)
        south = sides in ('both', 'south') or (sides == 'alternate' and index % 2 == 1)
        if north:
            pieces.append(geometry.box(x, half - 0.01, x + gap_width, half + side_depth))
        if south:
            pieces.append(geometry.box(x, -half - side_depth, x + gap_width, -half + 0.01))
        x += gap_width + building_length
        index += 1
    poly = round_corners(shapely.union_all(pieces))
    params = dict(street_width=street_width, length=length, building_length=building_length,
                  gap_width=gap_width, side_depth=side_depth, sides=sides, clear_ends=clear_ends)
    path_xy = numpy.array([[half, 0.0], [length - half, 0.0]])
    return _finalize(name, 'urban', poly, _disc(half, 0), _disc(length - half, 0), params,
                     path_xy=path_xy)


def urban_obstacles(name='urban_pillars', street_width=7.0, length=45.0,
                    building_length=1.0, building_width=1.0, gap_width=3.0,
                    row_offsets=(1.25, -1.25), clear_ends=7.0):
    """Straight street with free-standing obstacles (pillars or building blocks)
    that the swarm has to pass around. The obstacles are holes in the polygon.

    street_width      wall-to-wall width (m)
    building_length   obstacle size along the street (m)
    building_width    obstacle size across the street (m)
    gap_width         free space between consecutive obstacles along the street (m)
    row_offsets       y of the obstacle centres, cycled (e.g. (1.25, -1.25) = staggered)
    clear_ends        no obstacles within this distance of the start and exit (m)
    """
    half = street_width / 2
    street = geometry.box(0, -half, length, half)
    holes = []
    x = clear_ends
    index = 0
    while x + building_length <= length - clear_ends + 1e-9:
        y = row_offsets[index % len(row_offsets)]
        block = geometry.box(x, y - building_width / 2, x + building_length, y + building_width / 2)
        if not street.buffer(-0.3).contains(block):
            raise ValueError("obstacle at x=%.1f touches the street walls" % x)
        holes.append(block)
        x += building_length + gap_width
        index += 1
    poly = round_corners(geometry.Polygon(street.exterior.coords, [h.exterior.coords for h in holes]))
    if len(poly.interiors) != len(holes):
        raise ValueError("an obstacle merged with a wall when rounding corners")
    start_x = min(half, clear_ends / 2)
    params = dict(street_width=street_width, length=length, building_length=building_length,
                  building_width=building_width, gap_width=gap_width,
                  row_offsets=tuple(row_offsets), clear_ends=clear_ends)
    path_xy = numpy.array([[start_x, 0.0], [length - start_x, 0.0]])
    return _finalize(name, 'urban', poly, _disc(start_x, 0), _disc(length - start_x, 0),
                     params, path_xy=path_xy)


# --------------------------------------------------------------------------
# A3: Mazar & Yovel (2025) style roost chamber with an exit opening
# --------------------------------------------------------------------------
def roost(name='roost', length=MY_CORRIDOR_LENGTH, width=MY_CORRIDOR_WIDTH,
          turn_before_exit=MY_TURN_BEFORE_EXIT, turn=MY_TURN,
          obstacle_width=MY_OBSTACLE_WIDTH, obstacle_depth=MY_OBSTACLE_DEPTH,
          obstacle_distance=MY_OBSTACLE_DISTANCE, obstacle_side=MY_OBSTACLE_SIDE,
          start_length=MY_START_LENGTH, start_width=MY_START_WIDTH, exit_depth=MY_EXIT_DEPTH,
          corner_inside=MY_CORNER_INSIDE, corner_building=MY_CORNER_BUILDING):
    """L-shaped corridor: first leg along +x (bats start heading +x), a 90 degree
    turn, then turn_before_exit m to the opening. `length` is measured along the
    centre line. Behind the opening a short passage (exit_depth m) holds the exit
    zone, which starts 0.2 m past the opening.

    obstacle_side   'centre' (two gaps of (width - obstacle_width) / 2) or
                    'left' / 'right' (one gap of width - obstacle_width), seen in
                    the direction of flight
    corner_inside   rounding radius; must stay below half the narrowest gap
    """
    if turn not in ('left', 'right'):
        raise ValueError("turn must be 'left' or 'right'")
    sign = 1.0 if turn == 'left' else -1.0
    half = width / 2
    leg1 = length - turn_before_exit            # centre line before the turn
    leg2 = turn_before_exit                     # centre line after the turn
    # corridor ends where the second leg's centre line reaches leg2
    y_open = sign * leg2
    first = geometry.box(0, -half, leg1 + half, half)
    y0, y1 = sorted((-sign * half, y_open))
    second = geometry.box(leg1 - half, y0, leg1 + half, y1)
    yp0, yp1 = sorted((y_open, y_open + sign * exit_depth))
    passage = geometry.box(leg1 - half, yp0, leg1 + half, yp1)
    free = shapely.union_all([first, second, passage])

    # obstacle across the second leg, obstacle_distance m before the opening
    yc = y_open - sign * obstacle_distance
    gap = width - obstacle_width
    if obstacle_side == 'centre':
        xc = leg1
    elif obstacle_side in ('left', 'right'):
        # flying along +y (turn left) the left side is -x; along -y it is +x
        to_left = -sign
        side = to_left if obstacle_side == 'left' else -to_left
        xc = leg1 + side * (half - obstacle_width / 2)
    else:
        raise ValueError("obstacle_side must be 'centre', 'left' or 'right'")
    obstacle = geometry.box(xc - obstacle_width / 2, yc - obstacle_depth / 2,
                            xc + obstacle_width / 2, yc + obstacle_depth / 2)
    narrowest = gap / 2 if obstacle_side == 'centre' else gap
    if corner_inside >= narrowest / 2:
        raise ValueError("corner_inside %.2f m must be below half the narrowest gap (%.2f m)"
                         % (corner_inside, narrowest))
    if obstacle_side == 'centre':
        # free-standing: a hole in the polygon
        poly = geometry.Polygon(free.exterior.coords, [obstacle.exterior.coords])
    else:
        # attached to a side wall: cut out of the free space
        poly = free.difference(obstacle)
    poly = round_corners(poly, inside=corner_inside, building=corner_building)
    if obstacle_side == 'centre' and len(poly.interiors) != 1:
        raise ValueError("the obstacle merged with a wall when rounding corners")

    start_geom = geometry.box(0, -start_width / 2, start_length, start_width / 2)
    ye0, ye1 = sorted((y_open + sign * 0.2, y_open + sign * exit_depth))
    end_geom = geometry.box(leg1 - half, ye0, leg1 + half, ye1)
    path_xy = numpy.array([[0.0, 0.0], [leg1, 0.0], [leg1, y_open]])
    params = dict(length=length, width=width, turn_before_exit=turn_before_exit, turn=turn,
                  obstacle_width=obstacle_width, obstacle_depth=obstacle_depth,
                  obstacle_distance=obstacle_distance, obstacle_side=obstacle_side,
                  start_length=start_length, start_width=start_width, exit_depth=exit_depth,
                  corner_inside=corner_inside, corner_building=corner_building)
    return _finalize(name, 'roost', poly, start_geom, end_geom, params, path_xy=path_xy)


# --------------------------------------------------------------------------
# A4: the original arenas with height added (same floor plan, exit higher or lower)
# --------------------------------------------------------------------------
# Middle line of the corridor from start to exit (m, coordinates of
# ReadArena.read_arena(.., scale=0.1)). curved and branched: smoothed skeleton.
WIDENED_PATH = [(-19, -7.5), (0, 0), (19, 7.5)]
CURVED_PATH = [
    (-20.9, -11.0), (-18.8, -10.9), (-16.8, -10.7), (-14.8, -10.4), (-12.9, -9.8), (-11.0, -9.1),
    (-9.2, -8.2), (-7.5, -7.0), (-6.0, -5.7), (-4.6, -4.2), (-3.5, -2.6), (-2.5, -0.8), (-1.7, 1.0),
    (-0.9, 2.9), (0.0, 4.7), (1.2, 6.3), (2.6, 7.8), (4.3, 8.9), (6.1, 9.6), (8.1, 10.0),
    (10.1, 10.1), (12.1, 9.8), (14.0, 9.1), (15.8, 8.1), (17.3, 6.7), (18.4, 5.1), (19.4, 3.3)]
BRANCHED_TRUNK = [
    (-18.7, -20.0), (-16.7, -19.9), (-14.7, -19.7), (-12.7, -19.5), (-10.7, -19.2), (-8.7, -18.7),
    (-6.8, -18.2), (-4.9, -17.7), (-3.0, -17.0), (-1.1, -16.1), (0.6, -15.1), (2.1, -13.7),
    (3.2, -12.0), (4.0, -10.2), (4.4, -8.2), (4.5, -6.2), (4.5, -4.2), (4.4, -2.2), (4.3, -0.2),
    (4.2, 1.9)]
BRANCHED_LEFT = BRANCHED_TRUNK + [
    (3.8, 3.8), (2.4, 5.2), (1.3, 6.9), (0.4, 8.7), (-0.6, 10.5), (-1.7, 12.2), (-2.8, 13.8),
    (-4.1, 15.4), (-5.4, 16.9), (-6.8, 18.4)]
BRANCHED_RIGHT = BRANCHED_TRUNK + [
    (4.3, 3.0), (5.3, 4.7), (6.3, 6.4), (6.8, 8.3), (7.4, 10.2), (8.2, 12.0), (9.7, 13.3),
    (11.4, 14.2), (13.2, 15.2), (14.9, 16.2), (16.6, 17.1)]
BRANCHES_APART = 46.5   # m from the start: the two branches no longer share free space


def _smooth_path(points, spacing=0.1):
    """Smooth curve through the points. With straight pieces the nearest path point jumps
    at every corner, which gives small steps in the floor on the inside of a bend."""
    points = numpy.asarray(points, dtype=float)
    s = numpy.concatenate(([0], numpy.cumsum(numpy.linalg.norm(numpy.diff(points, axis=0), axis=1))))
    return CubicSpline(s, points)(numpy.linspace(0, s[-1], int(round(s[-1] / spacing)) + 1))


def _raise_original(name, base, floor, samples, params):
    """An original SVG arena with every z shifted by the local floor height."""
    from library import ReadArena
    arena = ReadArena.read_arena(base, scale=0.1)
    for key in ('edge_points', 'sorted_edge_points', 'start_region', 'end_region', 'center_points'):
        points = arena[key]
        points[:, 2] = points[:, 2] + floor(points[:, 0], points[:, 1])
    arena.update(base_name=name, floor_height=floor, height_difference=floor.height_difference,
                 floor_height_samples=samples, original=base, family='with_height', params=params)
    return arena


def with_height(name, base, path_xy, height_difference):
    """Original arena `base` with its exit height_difference m above (or below) the start.
    path_xy is the middle line of the corridor; the first and last 3 m are flat."""
    line = geometry.LineString(path_xy)
    floor = FloorProfile(path_xy, height_difference, ramp_start=3.0, ramp_end=line.length - 3.0)
    s = numpy.arange(0, floor.length, 0.5)
    xy = shapely.get_coordinates(shapely.line_interpolate_point(line, s))
    return _raise_original(name, base, floor, numpy.column_stack((xy, floor.at_distance(s))),
                           dict(base=base, height_difference=height_difference))


def branched_with_height(name, left, right, ramp_start=3.0):
    """'branched' with its left exit `left` m and its right exit `right` m above the start.
    With different heights, ramp_start must lie behind the split (BRANCHES_APART)."""
    if left != right and ramp_start < BRANCHES_APART:
        raise ValueError("exits at different heights need ramp_start >= %.1f m" % BRANCHES_APART)
    floor = BranchedFloorProfile([BRANCHED_LEFT, BRANCHED_RIGHT], [left, right], ramp_start=ramp_start)
    return _raise_original(name, 'branched', floor, floor.route_samples[0][:, :3],
                           dict(base='branched', left=left, right=right, ramp_start=ramp_start))


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------
ARENAS = {
    # A1 height difference (exit 2.5 m above the entrance)
    'sloped': (sloped, dict(path='straight', height_difference=2.5)),
    'sloped_curved': (sloped, dict(path='curved', height_difference=2.5)),
    # A2 urban-like
    'urban_canyon': (urban_canyon, dict()),
    'urban_pillars': (urban_obstacles, dict(street_width=7.0, building_length=1.0,
                                            building_width=1.0, gap_width=3.0,
                                            row_offsets=(1.25, -1.25), clear_ends=7.0)),
    'urban_blocks': (urban_obstacles, dict(street_width=13.0, building_length=6.0,
                                           building_width=4.0, gap_width=3.0,
                                           row_offsets=(0.0,), clear_ends=7.0)),
    # A3 Mazar & Yovel (2025) style roost
    'roost': (roost, dict()),
    # A4 original floor plans with the exit 2.5 m higher or lower
    'widened_up': (with_height, dict(base='widened', path_xy=WIDENED_PATH, height_difference=2.5)),
    'widened_down': (with_height, dict(base='widened', path_xy=WIDENED_PATH, height_difference=-2.5)),
    'curved_up': (with_height, dict(base='curved', path_xy=_smooth_path(CURVED_PATH), height_difference=2.5)),
    'curved_down': (with_height, dict(base='curved', path_xy=_smooth_path(CURVED_PATH), height_difference=-2.5)),
    'branched_up': (branched_with_height, dict(left=2.5, right=2.5)),
    'branched_down': (branched_with_height, dict(left=-2.5, right=-2.5)),
    'branched_updown': (branched_with_height, dict(left=2.5, right=-2.5, ramp_start=BRANCHES_APART)),
}
# Controls that are not run by default (SCRIPT_Arenas.py --arenas sloped_flat)
CONTROL_ARENAS = {
    'sloped_flat': (sloped, dict(path='straight', height_difference=0.0)),
}
# Default set of SCRIPT_Arenas.py, whose bats keep a fixed height: without the A4 arenas
DEFAULT_ARENAS = [name for name, (builder, _) in ARENAS.items()
                  if builder not in (with_height, branched_with_height)]
ALL_ARENAS = {**ARENAS, **CONTROL_ARENAS}


def build_arena(name, **params):
    """Build a registered arena; keyword arguments override its parameters."""
    if name == 'open':
        raise ValueError("'open' is special-cased in Swarm.py; use another name")
    if name not in ALL_ARENAS:
        raise KeyError("unknown arena %r; choose from %s" % (name, sorted(ALL_ARENAS)))
    builder, defaults = ALL_ARENAS[name]
    return builder(name=name, **{**defaults, **params})


# --------------------------------------------------------------------------
# Statistics, checks and plotting
# --------------------------------------------------------------------------
def arena_stats(arena):
    """Geometry numbers to compare with the original arenas."""
    poly = arena['edge_poly']
    edge = arena['edge_points']
    start, end, centres = arena['start_region'], arena['end_region'], arena['center_points']
    perimeter = poly.length    # outer wall + all obstacle outlines
    nn, _ = cKDTree(edge[:, :2]).query(edge[:, :2], k=2)
    stats = {
        'edge_points': len(edge),
        'outline_m': perimeter,
        'points_per_m': len(edge) / perimeter,
        'spacing_m': perimeter / len(edge),
        'nn_spacing_m': float(numpy.median(nn[:, 1])),
        'area_m2': poly.area,
        'start_surface_m2': arena['start_surface'],
        'start_points': len(start),
        'end_points': len(end),
        'centre_points': len(centres),
        'extent_x': float(numpy.ptp(edge[:, 0])),
        'extent_y': float(numpy.ptp(edge[:, 1])),
        'obstacles': len(poly.interiors),
        'valid': bool(poly.is_valid),
        'height_difference': float(arena.get('height_difference', 0.0)),
        'wall_z_min': float(edge[:, 2].min()),
        'wall_z_max': float(edge[:, 2].max()),
        'start_inside': float(shapely.contains_xy(poly, start[:, 0], start[:, 1]).mean()),
        'end_inside': float(shapely.contains_xy(poly, end[:, 0], end[:, 1]).mean()),
    }
    free = _grid_points(poly, 0.2)
    distance, _ = cKDTree(centres[:, :2]).query(free)
    stats['centre_dist_max'] = float(distance.max())
    stats['centre_dist_p95'] = float(numpy.quantile(distance, 0.95))
    if 'recovery_check' in arena:
        stats['recovery_fail'] = arena['recovery_check']['n_fail']
        stats['recovery_checked'] = arena['recovery_check']['n_checked']
    return stats


def plot_arena(arena, axes=None, show=False, save=None):
    """Top view (free space, reflectors coloured by z, start, exit, centre points)
    and a side view of the floor and the wall reflectors' z along the path."""
    from matplotlib import pyplot
    if axes is None:
        fig, axes = pyplot.subplots(1, 2, figsize=(14, 5), gridspec_kw={'width_ratios': [3, 2]})
    else:
        fig = axes[0].figure
    top, side = axes
    poly = arena['edge_poly']
    edge = arena['edge_points']

    top.fill(*poly.exterior.xy, facecolor='#F7F6F2', edgecolor='none')
    for ring in poly.interiors:
        top.fill(*ring.xy, facecolor='#9A9A9A', edgecolor='none')
    sc = top.scatter(edge[:, 0], edge[:, 1], c=edge[:, 2], s=2, cmap='viridis')
    fig.colorbar(sc, ax=top, label='reflector z (m)', shrink=0.8)
    c = arena['center_points']
    top.scatter(c[:, 0], c[:, 1], s=0.5, color='#888888', label='centre points')
    s = arena['start_region']
    top.scatter(s[:, 0], s[:, 1], s=1, color='#117733', label='start')
    e = arena['end_region']
    top.scatter(e[:, 0], e[:, 1], s=1, color='#332288', label='exit')
    top.set_aspect(1)
    top.set_xlabel('x (m)')
    top.set_ylabel('y (m)')
    top.legend(loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8, markerscale=6)
    top.set_title('%s (top view)' % arena['base_name'])

    floor = arena.get('floor_height')
    samples = arena.get('floor_height_samples')
    if floor is not None and not floor.is_flat:
        s_edge = floor.along(edge[:, 0], edge[:, 1])
        side.scatter(s_edge, edge[:, 2], s=1, alpha=0.3, color='#4477AA', label='wall reflectors')
        side.plot(numpy.arange(len(samples)) * 0.5, samples[:, 2], color='k', label='floor height')
        side.set_xlabel('distance along corridor (m)')
    else:
        side.scatter(edge[:, 0], edge[:, 2], s=1, alpha=0.3, color='#4477AA', label='wall reflectors')
        side.axhline(0, color='k', label='floor height')
        side.set_xlabel('x (m)')
    side.axhspan(-0.5, 0.5, color='#EE6677', alpha=0.2, label='bat heights (fixed, Swarm)')
    side.set_ylabel('z (m)')
    side.legend(loc='upper left', fontsize=8, markerscale=6)
    side.set_title('side view, height difference %.1f m' % arena.get('height_difference', 0.0))
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=120)
    if show:
        pyplot.show()
    return fig


def _reference_stats(name='branched'):
    """Same numbers for an original arena, read with ReadArena."""
    from library import ReadArena
    arena = ReadArena.read_arena(name, scale=0.1, plot=False)
    poly, edge = arena['edge_poly'], arena['edge_points']
    nn, _ = cKDTree(edge[:, :2]).query(edge[:, :2], k=2)
    return {'edge_points': len(edge), 'outline_m': poly.length,
            'points_per_m': len(edge) / poly.length, 'spacing_m': poly.length / len(edge),
            'nn_spacing_m': float(numpy.median(nn[:, 1])), 'area_m2': poly.area,
            'start_surface_m2': arena['start_surface'], 'centre_points': len(arena['center_points']),
            'extent_x': float(numpy.ptp(edge[:, 0])), 'extent_y': float(numpy.ptp(edge[:, 1])),
            'obstacles': 0, 'valid': bool(poly.is_valid), 'height_difference': 0.0}


STATS_FORMAT = ("%-14s %6s %8s %6s %7s %7s %8s %7s %5s %10s %7s %8s %9s")
STATS_HEADER = STATS_FORMAT % ('arena', 'edges', 'outline', 'pts/m', 'spacing', 'area', 'start_m2',
                               'centre', 'obst', 'extent', 'dh_m', 'ctr_max', 'recov_fail')


def format_stats(name, st):
    return STATS_FORMAT % (
        name, st['edge_points'], '%.1f' % st['outline_m'], '%.2f' % st['points_per_m'],
        '%.4f' % st['spacing_m'], '%.1f' % st['area_m2'], '%.1f' % st['start_surface_m2'],
        st['centre_points'], st['obstacles'], '%.0fx%.0f' % (st['extent_x'], st['extent_y']),
        '%.1f' % st['height_difference'],
        '%.2f' % st['centre_dist_max'] if 'centre_dist_max' in st else '-',
        '%d/%d' % (st['recovery_fail'], st['recovery_checked']) if 'recovery_fail' in st else '-')


def check_height_arena(arena, max_slope=25.0):
    """Problems of an arena made from an original one: the floor plan must be exactly the
    original's, the start at 0, every exit at its height, and the floor without steps."""
    from library import ReadArena
    original = ReadArena.read_arena(arena['original'], scale=0.1)
    floor, params, problems = arena['floor_height'], arena['params'], []
    for key in ('edge_points', 'start_region', 'end_region', 'center_points'):
        if not numpy.array_equal(arena[key][:, :2], original[key][:, :2]):
            problems.append('%s differs from %s' % (key, arena['original']))
    if not numpy.array_equal(shapely.get_coordinates(arena['edge_poly']),
                             shapely.get_coordinates(original['edge_poly'])):
        problems.append('outline differs from %s' % arena['original'])
    if numpy.abs(arena['start_region'][:, 2]).max() > 0.05:
        problems.append('start is not at height 0')
    wanted = {params['height_difference']} if 'height_difference' in params else {params['left'], params['right']}
    error = numpy.abs(arena['end_region'][:, 2][:, None] - numpy.array(sorted(wanted)))
    if error.min(axis=1).max() > 0.05 or error.min(axis=0).max() > 0.05:
        problems.append('exit heights are not %s m' % sorted(wanted))
    # steepest floor between neighbouring grid points that are both in the free space
    X, Y, inside = _raster(arena['edge_poly'].buffer(0))
    z = numpy.full(X.shape, numpy.nan)
    z[inside] = floor(X[inside], Y[inside])
    step = max(numpy.nanmax(numpy.abs(numpy.diff(z, axis=axis))) for axis in (0, 1))
    slope = math.degrees(math.atan(step / GRID))
    if slope > max_slope:
        problems.append('floor slope of %.0f degrees' % slope)
    print('%-16s same floor plan as %s; exits at %s m; steepest floor %.1f degrees'
          % ('', arena['original'], sorted(wanted), slope))
    return problems


def main(show=False):
    import matplotlib
    if not show:
        matplotlib.use('Agg')
    for folder in ('results', 'output', 'tables'):   # PaperSettings needs results/
        os.makedirs(folder, exist_ok=True)

    numpy.random.seed(0)
    print(STATS_HEADER)
    reference = None
    try:
        reference = _reference_stats('branched')
        print(format_stats('branched (ref)', reference))
    except Exception as error:   # cairosvg/cairo missing, arenas/ not found, ...
        print("branched reference not available: %r" % error)

    problems = []
    for name in ALL_ARENAS:
        arena = build_arena(name)
        st = arena_stats(arena)
        print(format_stats(name, st))
        if 'original' in arena:
            # compared with the original instead of testing 'valid': the outline of
            # 'curved' touches itself at one point, and it must stay as it is
            problems += ['%s: %s' % (name, p) for p in check_height_arena(arena)]
        elif not st['valid']:
            problems.append('%s: polygon invalid' % name)
        if st['start_inside'] < 1 or st['end_inside'] < 1:
            problems.append('%s: start/end points outside the free space' % name)
        if st.get('recovery_fail', 0):
            problems.append('%s: %d wall-crossing recoveries fail' % (name, st['recovery_fail']))
        if reference is not None:
            # the roost has the start area of Mazar & Yovel (3 m2) on purpose
            for key in ('spacing_m',) if name == 'roost' else ('spacing_m', 'start_surface_m2'):
                ratio = st[key] / reference[key]
                if not 0.8 <= ratio <= 1.2:
                    problems.append('%s: %s differs from branched by %.0f%%'
                                    % (name, key, 100 * (ratio - 1)))
        out_file = os.path.join('output', 'arena_%s.png' % name)
        plot_arena(arena, save=out_file, show=show)
        if not show:
            from matplotlib import pyplot
            pyplot.close('all')

    print("\ncolumns: outline = wall + obstacle outline (m); spacing = outline / reflectors (m); "
          "start_m2 = start surface; centre = centre points; obst = obstacles (holes); "
          "dh_m = exit height - entrance height; ctr_max = largest distance from free space to a "
          "centre point (m); recov_fail = simulated wall crossings whose recovery heading fails")
    print("Plots saved as output/arena_<name>.png")
    print("Mazar & Yovel 'roost': corridor %.1f x %.1f m, turn %s %.1f m before the exit, "
          "obstacle %.2f m wide %.2f m before the opening (%s), start %.1f x %.1f m."
          % (MY_CORRIDOR_LENGTH, MY_CORRIDOR_WIDTH, MY_TURN, MY_TURN_BEFORE_EXIT,
             MY_OBSTACLE_WIDTH, MY_OBSTACLE_DISTANCE, MY_OBSTACLE_SIDE,
             MY_START_LENGTH, MY_START_WIDTH))
    if problems:
        print("\nPROBLEMS:\n  " + "\n  ".join(problems))
    else:
        print("\nAll checks passed.")
    return not problems


if __name__ == "__main__":
    ok = main(show='--show' in sys.argv)
    sys.exit(0 if ok else 1)
