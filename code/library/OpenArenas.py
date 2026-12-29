"""
OpenArenas.py - 3D arenas with room to fly (see SOUNDSCAPE.md). Same dictionary as ReadArena.read_arena().

  open_3d     ground, no walls, no ceiling. The bats start 5 m above the ground on the usual start surface
              (12.2 m2) and fly for a fixed number of steps. The zone edges are tuned here: the bats
              themselves are the only thing close enough to be loud.
  emergence   a straight cave (30 x 5 m, --height high) that ends in open space: ground, but no walls and
              no ceiling. Shows whether the group stays together after it leaves the cave.
  big_cave    a cave three times as wide and five times as high as the usual corridor (45 x 15 x 10 m); its whole
              far end is the exit. Shows cohesion inside a cave that leaves room for it.
open_3d and emergence have no exit region: nobody is removed, runs end at --steps.
"""
import math

import numpy
import shapely
from shapely import geometry
from shapely.ops import unary_union

START_RADIUS = 1.971            # m, 12.2 m2 as the original arenas
FLIGHT_HEIGHT = 5.0             # m above the ground, open_3d
CAVE_LENGTH, CAVE_WIDTH = 30.0, 5.0
CLIFF = 75.0                    # m of rock face on each side of the cave mouth, farther than a bat gets in 300 steps
SPACING = 0.1045                # m between wall reflectors, as ExtraArenas
FAR = 1e4


def _start_disc(x, y):
    grid = numpy.arange(-START_RADIUS, START_RADIUS, 0.1)
    X, Y = numpy.meshgrid(grid, grid)
    keep = numpy.hypot(X, Y) <= START_RADIUS
    return numpy.column_stack((X[keep] + x, Y[keep] + y, numpy.zeros(keep.sum())))


def _arena(name, polygon, edge, centre, start, cover, **extra):
    result = {"base_name": name, "edge_points": edge, "sorted_edge_points": edge, "edge_poly": polygon,
              "start_region": start, "end_region": numpy.array([[FAR, FAR, 0.0]]), "center_points": centre,
              "start_surface": math.pi * START_RADIUS ** 2, "height_difference": 0.0, "cover": cover,
              "no_exit": True, "family": "open"}
    result.update(extra)
    return result


def open_3d():
    # the Python code needs two or more wall points: these are too far away to be heard
    nothing = numpy.zeros((0, 0), dtype=numpy.uint8)
    return _arena("open", geometry.box(-FAR, -FAR, FAR, FAR), numpy.array([[-200.0, -200.0, 0.0], [-200.0, -200.1, 0.0]]),
                  numpy.array([[0.0, 0.0, 0.0]]), _start_disc(0, 0), (nothing, 0.0, 0.0, 1.0, 1),
                  walls=False, open_beyond=-math.inf, corridor_height=2 * FLIGHT_HEIGHT)


def emergence():
    """The cave runs along x and ends at x = 0. Its front is a cliff on both sides of the mouth."""
    half = CAVE_WIDTH / 2
    cave = geometry.box(-CAVE_LENGTH, -half, 0.0, half)
    polygon = unary_union([cave, geometry.box(-1e-6, -FAR, FAR, FAR)])
    along = numpy.arange(-CAVE_LENGTH, 0, SPACING)
    across = numpy.arange(-half, half, SPACING)
    cliff = numpy.arange(half, half + CLIFF, SPACING)
    xy = numpy.concatenate([numpy.column_stack((along, numpy.full(len(along), s * half))) for s in (-1, 1)]
                           + [numpy.column_stack((numpy.full(len(across), -CAVE_LENGTH), across))]
                           + [numpy.column_stack((numpy.zeros(len(cliff)), s * cliff)) for s in (-1, 1)])
    edge = numpy.column_stack((xy, numpy.random.uniform(-1, 1, len(xy))))
    middle = numpy.arange(-CAVE_LENGTH + half, 0, 0.1)
    centre = numpy.column_stack((middle, 0 * middle, 0 * middle))
    step = 0.1
    ys = numpy.arange(-half, half + step / 2, step)
    xs = numpy.arange(-CAVE_LENGTH, step / 2, step)
    cells = numpy.full((len(ys), len(xs)), 3, dtype=numpy.uint8)
    # the ground continues outside; behind the cliff nothing can be heard anyway
    return _arena("emergence", polygon, edge, centre, _start_disc(-CAVE_LENGTH + half + 0.2, 0),
                  (cells, float(xs[0]), float(ys[0]), step, 1), open_beyond=0.0)


def big_cave(length=45.0, width=15.0, height=10.0):
    from library import ExtraArenas
    arena = ExtraArenas.sloped("big_cave", height_difference=0.0, length=length, width=width)
    X, Y = numpy.meshgrid(numpy.arange(length, length + width / 2, 0.1), numpy.arange(-width / 2, width / 2, 0.1))
    inside = shapely.contains_xy(arena["edge_poly"], X, Y)
    arena["end_region"] = numpy.column_stack((X[inside], Y[inside], numpy.zeros(inside.sum())))
    arena["corridor_height"] = height
    return arena


OPEN_ARENAS = {"open_3d": open_3d, "emergence": emergence, "big_cave": big_cave}
