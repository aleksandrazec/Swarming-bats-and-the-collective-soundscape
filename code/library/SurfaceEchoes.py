"""
SurfaceEchoes.py - floor and ceiling echoes that work like the paper's walls (see SOUNDSCAPE.md).

THE PROBLEM. The paper cuts the horizontal plane around the bat into 36 slices of 10 degrees and keeps the closest wall
point in each. VerticalSwarm used the same 36 slices for the floor. But seen from above, the closest floor point in every
slice is the one almost straight under the bat: 36 echoes from the same spot, much louder than a wall at that distance.

THE FIX. Turn the picture on its side: slice the vertical plane that holds the caller and the listener (for the bat's
own call: the plane of its flight direction). That gives up to 18 points per surface, spread out along it, as on a wall.

Everything else is the paper's wall model (PulseGeneration.get_pulses, 'walls' and 'walls2'): strength, spreading,
absorption and directions. Used by VerticalSwarm(surface_echoes='slices'); SoundEngine.c has the same in C.
"""
import numpy
import pandas
import shapely

from library import PulseGeneration

POINT_SPACING = 0.1                              # m between reflectors, as in the walls
SLOPE_STEP = 0.05                                # m, to measure the slope of the floor
SLICES = numpy.tan(numpy.radians(10.0 * numpy.arange(9)))      # near edges of the slices 0-10, 10-20 .. 80-90 degrees
WALL_STRENGTH, WALL_RANGE = -12.0, 3.0           # dB, as in PulseGeneration.get_pulses


def is_covered(arena, x, y, surface):
    """Is there a floor / ceiling at x, y? Inside the walls; arenas with open space bring their own map 'cover'."""
    if "cover" not in arena:
        return shapely.contains_xy(arena["edge_poly"], x, y)
    cells, x0, y0, step, outside = arena["cover"]
    i, j = numpy.floor((x - x0) / step + 0.5).astype(int), numpy.floor((y - y0) / step + 0.5).astype(int)
    value = numpy.full(numpy.shape(x), outside)
    known = (i >= 0) & (j >= 0) & (i < cells.shape[1]) & (j < cells.shape[0])
    value[known] = cells[j[known], i[known]]
    return (value & (1 if surface == "floor" else 2)) > 0


def reflecting_points(swarm, focus_bat, directions, surface):
    """Points (len(directions) x 18 x 3) on the surface: one per slice, on both sides of the spot closest to the bat."""
    side = -0.5 if surface == "floor" else 0.5
    height, x, y, z = swarm.floor, focus_bat.x, focus_bat.y, focus_bat.z
    dz = z - (float(height(x, y)) + side * swarm.corridor_height)
    slope = numpy.zeros(2)
    if not getattr(height, "is_flat", False):
        s = SLOPE_STEP
        slope[:] = ((float(height(x + s, y)) - float(height(x - s, y))) / (2 * s),
                    (float(height(x, y + s)) - float(height(x, y - s))) / (2 * s))
    n = 1 / (1 + slope @ slope)
    foot, distance = numpy.array([x, y]) + slope * dz * n, max(abs(dz) * numpy.sqrt(n), 1e-3)
    offsets = numpy.concatenate((SLICES, SLICES)) * distance + numpy.random.uniform(0, POINT_SPACING, (len(directions), 18))
    offsets[:, 9:] *= -1
    xy = foot + offsets[:, :, None] * directions[:, None, :]
    mid = numpy.asarray(height(xy[..., 0].ravel(), xy[..., 1].ravel()), dtype=float).reshape(offsets.shape)
    return numpy.dstack((xy, mid + side * swarm.corridor_height))


def _table(pulse_type, left, right, attenuation, distance, elevation, surface):
    """The columns of PulseGeneration.get_pulses plus the two of VerticalSwarm."""
    return pandas.DataFrame({
        "min_distance": numpy.nan, "pulse_type": pulse_type, "attenuation": attenuation, "left": left, "right": right,
        "summed": left + right, "diffed": right - left, "maxed": numpy.maximum(left, right), "distance": distance,
        "elevation": elevation, "surface": surface})


def get_pulses(swarm, focus_bat, others, surface):
    """[own call, calls of the others] echoed by the floor or the ceiling, as two pulse tables, and the number of points
    of the own call."""
    nose, left_ear, right_ear, alpha = PulseGeneration.stored_hrtfs["mid"]
    heading = numpy.radians(focus_bat.heading)
    directions = numpy.array([[numpy.cos(heading), numpy.sin(heading)]]
                             + [[bat.x - focus_bat.x, bat.y - focus_bat.y] for bat in others], dtype=float)
    length = numpy.hypot(*directions.T)
    directions[length < 1e-6], length[length < 1e-6] = (1.0, 0.0), 1.0
    directions /= length[:, None]
    points = reflecting_points(swarm, focus_bat, directions, surface)
    exists = is_covered(swarm.arena, points[..., 0].ravel(), points[..., 1].ravel(), surface).reshape(points.shape[:2])

    heard = focus_bat.world2bat(points.reshape(-1, 3), spherical=True).reshape(points.shape)
    azimuth, elevation, distance = heard[..., 0], heard[..., 1], numpy.maximum(heard[..., 2], 0.1)
    hear_left, hear_right = left_ear((azimuth, elevation)), right_ear((azimuth, elevation))
    strength = WALL_STRENGTH + numpy.random.uniform(-WALL_RANGE, WALL_RANGE, distance.shape)
    level, path = numpy.zeros(distance.shape), distance.copy()
    level[0] = nose((azimuth[0], elevation[0])) - numpy.random.uniform(20, 40, 18) * numpy.log10(distance[0])
    absorbed = -alpha * 2 * distance
    for k, bat in enumerate(others, start=1):
        sent = bat.world2bat(points[k], spherical=True)
        way = numpy.maximum(sent[:, 2], 0.1)
        path[k] = distance[k] + sent[:, 2]
        absorbed[k] = -alpha * path[k]
        level[k] = (nose((sent[:, 0], sent[:, 1])) - 20 * numpy.log10(way)
                    - numpy.random.uniform(0, 20, 18) * numpy.log10(distance[k]))
    level += absorbed + strength
    tables = []
    for rows, name in ((slice(0, 1), "walls"), (slice(1, None), "walls2")):
        keep = exists[rows]
        tables.append(_table(name, *[a[rows][keep] for a in (level + hear_left, level + hear_right, absorbed, path, elevation)],
                             surface))
    return tables, int(exists[0].sum())
