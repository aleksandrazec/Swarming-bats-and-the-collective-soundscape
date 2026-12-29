"""
SCRIPT_Figures_3D.py - the cave with the flight paths in 3D, a side view with the heights, and an animation.

Run from code/. Choose the runs in one of two ways:

    python SCRIPT_Figures_3D.py --arena big_cave --replication 100               # by name; rules none and cohesion
    python SCRIPT_Figures_3D.py --arena curved --height 5 --rules cohesion old --animate

    python SCRIPT_Figures_3D.py --list                                           # all saved runs, with numbers
    python SCRIPT_Figures_3D.py --runs 3 7 --animate                             # by number ...
    python SCRIPT_Figures_3D.py --runs results/final/some_run.pck                # ... or by file

By name: a run without saved flight paths is made first (C engine, about 10 s) and saved as with --tracks.
By number or file: every run with flight paths works, .npz files of SCRIPT_Soundscape.py --tracks and .pck files of
SCRIPT_Final, SCRIPT_Combined and SCRIPT_Vertical. Several runs go below each other, with the same scale.

WHAT IS SHOWN
  left    the cave in 3D, true to scale (parallel projection: no perspective). Dots = bats at one moment, thin lines =
          their paths, grey dots = the spot on the floor below each bat, x = wall hits
  right   the same moment from the side: height against distance to the exit along the cave (open arenas: against x)
  The number of wall hits is counted per bat (hits less than 5 steps apart are one). 'wall_events' in the summaries also
  merges hits of different bats that are close in time, so it can be lower.
OPTIONS
  --animate [gif|mp4]   also an animation. gif works everywhere, mp4 is smaller and needs ffmpeg
  --speed 0.5           speed of the animation; 1 = real time (25 steps per second)
  --second 3.2          moment of the still picture (default: halfway until half of the bats are out)
  --color zone          colour by what the bat is doing (pull, straight, push) instead of by rule
  --view -65 28         direction of the camera and its height, in degrees
  --stretch 2           draws heights in the 3D view larger than they are; the title says so
Output: output/3d_<runs>.png and .gif / .mp4
"""
import SCRIPT_Soundscape as script      # first: sets the BLAS threads before numpy is loaded

import argparse
import glob
import os
import re
import shutil
import subprocess
from os import path

import matplotlib
matplotlib.use("Agg")
import numpy
import shapely
from matplotlib import pyplot
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from shapely import geometry
from skimage.graph import MCP_Geometric

from pyBat import SaveLoad

INK, INK2, FAINT = "#191919", "#666666", "#b9b9b9"
FLOOR, WALL, WALL_DARK, EDGE, EXIT = "#f1f0ec", "#dcdbd5", "#c4c3bc", "#a3a29b", "#bfe3cf"
COLOR = {"cohesion": "#257de0", "none": "#f47230"}
OTHER = "#7a5cc7"                                                     # any other rule
ZONE = {"pull": "#257de0", "straight": "#2fb38f", "push": "#f47230"}
PULL, STRAIGHT, PUSH = 0, 1, 2
STEPS_PER_SECOND = 25
FOLDERS = ("results/soundscape/*.npz", "results/final/*.pck", "results/combined/*.pck", "results/vertical/*.pck")
NAME = re.compile(r"_([\d.]+)_(\d+)_(.+)_(c|python)_(3d|2d)_(new|old)_(balanced|budget)_([\d.]+)_(?:(.+)_)?(\d+)_(\d+)\.npz$")
pyplot.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                        "figure.facecolor": "white"})


# --------------------------------------------------------------------------
# Reading runs
# --------------------------------------------------------------------------
def rule_name(tag):
    """Text and colour for the tag of a rule in a file name."""
    for name in ("none", "cohesion", "old", "memory"):
        if tag == (script.Cohesion.tag(script.rule_params(name)) or "none"):
            return {"none": "Without cohesion", "cohesion": "With cohesion", "old": "Earlier cohesion rule",
                    "memory": "Cohesion with memory"}[name], COLOR.get(name, OTHER)
    return ("Without cohesion", COLOR["none"]) if tag in ("", "coh-base") else ("Cohesion (%s)" % tag.replace("coh-", ""), OTHER)


def zones(level, tag):
    """What the rule does at this loudness; without cohesion always push."""
    edges = re.search(r"_e([\d.p]+)-([\d.p]+)-([\d.p]+)-([\d.p]+)", tag)
    if not edges:
        return numpy.full(len(level), PUSH)
    low, high = (float(edges.group(k).replace("p", ".")) for k in (2, 3))
    return numpy.where(level < low, PULL, numpy.where(level > high, PUSH, STRAIGHT))


class Run:
    """Flight paths and cave of one run, from either kind of file."""

    def __init__(self, file):
        if not path.exists(file):
            raise SystemExit("No file %s" % file)
        self.file = file
        (self.read_npz if file.endswith(".npz") else self.read_pck)()
        self.text, self.color = rule_name(self.tag)
        self.text += self.special
        self.floor = self.arena.get("floor_height") or (lambda x, y: numpy.zeros(numpy.shape(x)))
        self.zone = zones(self.level, self.tag)
        self.last = int(self.step.max())
        self.pixels = self.arena_name.startswith(("branched", "curved", "widened", "large"))      # walls drawn in an image
        self.open = bool(self.arena.get("no_exit")) or self.arena.get("base_name") == "open"
        ids = numpy.unique(self.bat)
        self.bats = len(ids)
        # tables step x bat; NaN = not flying (any more)
        shape, row, column = (self.last + 1, self.bats), self.step, numpy.searchsorted(ids, self.bat)
        self.path = numpy.full(shape + (3,), numpy.nan)
        self.path[row, column] = self.xyz
        self.zone_table, self.hit = numpy.full(shape, PUSH), numpy.zeros(shape, dtype=bool)
        self.zone_table[row, column], self.hit[row, column] = self.zone, self.corrected
        self.left = self.bats - (~numpy.isnan(self.path[..., 0])).sum(axis=1)       # bats that are out, per step
        self.hits = self.count_hits()
        x, y = self.path[0, :, 0].mean(), self.path[0, :, 1].mean()
        self.zero = float(self.bounds(x, y)[0])                       # heights are measured from the floor at the start

    def read_npz(self):
        name = path.basename(self.file)
        found = [a for a in script.known_arenas() if name.startswith(a + "_") and NAME.fullmatch(name[len(a):])]
        if not found:
            raise SystemExit("%s does not have a file name of SCRIPT_Soundscape.py --tracks." % self.file)
        arena = max(found, key=len)
        part = NAME.fullmatch(name[len(arena):]).groups()
        self.arena_name, self.height, self.tag, self.mode, self.replication = arena, float(part[0]), part[2], part[4], int(part[10])
        t = numpy.load(self.file)
        self.bat, self.step, self.corrected = t["bat"], t["simulation_step"].astype(int), t["corrected"].astype(bool)
        self.xyz, self.level = numpy.column_stack((t["x"], t["y"], t["z"])).astype(float), t["max_integrated"].astype(float)
        script.combined.seed_all(arena, 25, self.replication)
        self.arena = script.build_arena(arena, self.height)
        self.height = self.arena.get("corridor_height", self.height)
        special = [t for t, there in (("%g g" % float(part[7]), float(part[7]) != 2), ("old floor echoes", part[5] == "old"),
                                      ("budget turning", part[6] == "budget"), (part[8], part[8]), ("Python", part[3] == "python")) if there]
        self.special = " (%s)" % ", ".join(special) if special else ""

    def read_pck(self):
        result = SaveLoad.pickle_load(self.file)
        swarm, self.arena = result["swarm"], result["arena"]
        self.arena_name, self.replication = self.arena["base_name"], result.get("replication", 0)
        self.height = float(getattr(swarm, "corridor_height", 2.0))
        self.tag = getattr(swarm, "cohesion_tag", "") or "none"
        self.mode = "3d" if getattr(swarm, "vertical", False) else "2d"
        self.special = ""
        t = script.log_table(swarm)
        self.bat, self.step, self.corrected = t["bat"], t["simulation_step"].astype(int), t["corrected"].astype(bool)
        self.xyz, self.level = numpy.column_stack((t["x"], t["y"], t["z"])).astype(float), t["max_integrated"].astype(float)

    def count_hits(self):
        """Wall hits so far, per step. Hits of one bat less than 5 steps apart count as one."""
        new = self.hit.copy()
        for back in range(1, 5):
            new[back:] &= ~self.hit[:-back]
        return new.sum(axis=1).cumsum()

    def bounds(self, x, y):
        """Height of floor and ceiling; no ceiling (inf) where the arena is open."""
        middle = numpy.asarray(self.floor(x, y), dtype=float)
        beyond = self.arena.get("open_beyond", numpy.inf)
        return middle - self.height / 2, numpy.where(numpy.asarray(x) < beyond, middle + self.height / 2, numpy.inf)

    @property
    def title(self):
        high = "" if self.arena.get("walls") is False else ", %g m high" % self.height
        return "%s%s, replication %d" % (self.arena_name, high, self.replication)

    @property
    def half(self):
        """First step with more than half of the bats out, or None."""
        out = numpy.nonzero(self.left > self.bats / 2)[0]
        return int(out[0]) if len(out) else None


def saved_runs():
    return [f for pattern in FOLDERS for f in sorted(glob.glob(pattern))]


def chosen_files(args):
    if args.runs:
        saved = saved_runs()
        files = []
        for item in args.runs:
            if item.isdigit() and not path.exists(item):
                if not 1 <= int(item) <= len(saved):
                    raise SystemExit("There is no run %s; --list shows numbers 1 to %d." % (item, len(saved)))
                item = saved[int(item) - 1]
            files.append(item)
        return files
    if args.arena not in script.known_arenas():
        raise SystemExit("Unknown arena %r; choose from %s" % (args.arena, ", ".join(script.known_arenas())))
    files = []
    for rule in args.rules:
        settings = script.Settings(turn_g=args.turn_g)
        tag = script.Cohesion.tag(script.rule_params(rule)) or "none"
        height = 10.0 if args.arena == "big_cave" else args.height
        row = {"arena": args.arena, "height": height, "bats": args.bats, "rule": tag, **settings._asdict(),
               "steps_max": args.steps, "replication": args.replication}
        file = script.file_name(row)
        if not path.exists(file):
            print("Making the run %s, %s, replication %d ..." % (args.arena, rule, args.replication), flush=True)
            result = script.run_task((args.arena, rule, args.bats, args.replication, args.steps, args.height, settings, True))
            if result["error"]:
                raise SystemExit("The run failed: " + result["error"])
            script.store([result])
        files.append(file)
    return files


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------
class Camera:
    """Parallel projection: x, y, z in metres -> across, up in metres on the picture."""

    def __init__(self, direction, elevation, stretch):
        a, e = numpy.radians((direction, elevation))
        self.toward = numpy.array([numpy.cos(a), numpy.sin(a)])       # from the scene to the camera, seen from above
        self.across = numpy.array([-numpy.sin(a), numpy.cos(a), 0])
        self.up = numpy.array([-numpy.sin(e) * numpy.cos(a), -numpy.sin(e) * numpy.sin(a), numpy.cos(e)])
        self.stretch = stretch

    def __call__(self, points, zero):
        p = numpy.array(points, dtype=float)
        p[..., 2] = (p[..., 2] - zero) * self.stretch
        return numpy.stack((p @ self.across, p @ self.up), axis=-1)


def region(run, box):
    """The part of the cave to draw: all of it, or in open arenas the part where the bats fly."""
    polygon = run.arena["edge_poly"]
    if run.open:
        polygon = polygon.intersection(geometry.box(*box))
    parts = [polygon] if polygon.geom_type == "Polygon" else list(polygon.geoms)
    return [geometry.polygon.orient(p, 1.0) for p in parts]


def running_mean(values, half):
    around = numpy.arange(-half, half + 1)[:, None] + numpy.arange(len(values))
    return values[around % len(values)].mean(axis=0)


def rings(polygon, smooth):
    """Outlines as closed rows of points and the direction to the free space per piece. smooth: the outer walls of the
    original arenas come from pixels; a mean over 1 m removes the steps."""
    for k, ring in enumerate([polygon.exterior] + list(polygon.interiors)):
        if smooth and k == 0:
            n = int(ring.length / 0.25)
            xy = numpy.array([ring.interpolate(i / n, normalized=True).coords[0][:2] for i in range(n)])
            xy = running_mean(xy, 2)
            xy = numpy.concatenate((xy, xy[:1]))
        else:
            xy = numpy.array(shapely.segmentize(ring, 0.5).coords)[:, :2]
        along = numpy.diff(xy, axis=0)
        inward = numpy.column_stack((-along[:, 1], along[:, 0])) / numpy.maximum(numpy.hypot(*along.T), 1e-9)[:, None]
        yield xy, running_mean(inward, 2) if smooth and k == 0 else inward


def draw_cave(ax, run, camera, box, cliff):
    whole = run.arena["edge_poly"].boundary
    for polygon in region(run, box):
        points, codes, quads, faces = [], [], [], []
        for xy, inward in rings(polygon, run.pixels):
            low, high = run.bounds(xy[:, 0] + 0.01 * run.open, xy[:, 1])      # the cliff stands just outside the cave
            high = numpy.minimum(high, low + cliff)
            floor = camera(numpy.column_stack((xy, low)), run.zero)
            top = camera(numpy.column_stack((xy, high)), run.zero)
            points.append(floor)
            codes.append([Path.MOVETO] + [Path.LINETO] * (len(xy) - 2) + [Path.CLOSEPOLY])
            middle = (xy[:-1] + xy[1:]) / 2
            real = shapely.distance(shapely.points(middle), whole) < 0.1 if run.open else numpy.full(len(middle), True)      # not at cuts
            facing = inward @ camera.toward
            for k in numpy.nonzero(real & (facing > 0))[0]:           # walls behind the bats: filled
                corners = (floor[k], floor[k + 1], top[k + 1], top[k])
                if high[k:k + 2].max() - low[k:k + 2].min() > run.height + 1:
                    faces.append(corners)                             # cliff outside: see-through, it can be in front
                else:
                    quads.append((middle[k] @ camera.toward, facing[k], corners))
            for line, z, width in ((floor, 1.2, 0.8), (top, 1.3, 0.6)):
                ax.add_collection(LineCollection([line[k:k + 2] for k in numpy.nonzero(real)[0]], colors=EDGE, linewidths=width, zorder=z))
        ax.add_patch(PathPatch(Path(numpy.concatenate(points), numpy.concatenate(codes)), facecolor=FLOOR, edgecolor="none", zorder=0.5))
        if quads:
            quads.sort(key=lambda q: q[0])
            light, dark = (numpy.array(matplotlib.colors.to_rgb(c)) for c in (WALL, WALL_DARK))
            shades = [light + (dark - light) * (1 - q[1]) for q in quads]
            ax.add_collection(PolyCollection([q[2] for q in quads], facecolors=shades, edgecolors=shades, linewidths=0.3, zorder=1))
        ax.add_collection(PolyCollection(faces, facecolors=WALL, alpha=0.45, edgecolors="none", antialiased=False, zorder=1.1))
    if run.open:
        draw_ground_lines(ax, run, camera, box)
    else:
        e = run.arena["end_region"]
        ax.scatter(*camera(numpy.column_stack((e[:, :2], run.bounds(e[:, 0], e[:, 1])[0])), run.zero).T, s=2, color=EXIT, lw=0, zorder=0.7)


def draw_ground_lines(ax, run, camera, box):
    """Lines on the ground every 10 m, so that distances can be read in the open."""
    x0, y0, x1, y1 = box
    lines = [((x, y0), (x, y1)) for x in numpy.arange(numpy.ceil(x0 / 10) * 10, x1, 10)]
    lines += [((x0, y), (x1, y)) for y in numpy.arange(numpy.ceil(y0 / 10) * 10, y1, 10)]
    for polygon in region(run, box):
        for line in lines:
            cut = geometry.LineString(line).intersection(polygon)
            for part in getattr(cut, "geoms", [cut]):
                if part.geom_type == "LineString" and not part.is_empty:
                    xy = numpy.array(part.coords)
                    p = camera(numpy.column_stack((xy, run.bounds(xy[:, 0], xy[:, 1])[0])), run.zero)
                    ax.plot(*p.T, color="white", lw=1, zorder=0.6)


class Along:
    """Distance along the cave: to the nearest exit, around corners and obstacles. In open arenas simply x."""
    STEP = 0.2

    def __init__(self, run):
        self.run = run
        if run.open:
            return
        x0, y0, x1, y1 = run.arena["edge_poly"].bounds
        self.corner = numpy.array([x0, y0]) - self.STEP
        x = numpy.arange(self.corner[0], x1 + 2 * self.STEP, self.STEP)
        y = numpy.arange(self.corner[1], y1 + 2 * self.STEP, self.STEP)
        X, Y = numpy.meshgrid(x, y)
        inside = shapely.contains_xy(run.arena["edge_poly"], X, Y)
        cells = self.cells(run.arena["end_region"], inside.shape)
        cells = numpy.unique(cells[inside[cells[:, 0], cells[:, 1]]], axis=0)
        distance = MCP_Geometric(numpy.where(inside, 1.0, numpy.inf)).find_costs(cells.tolist())[0] * self.STEP
        self.known = numpy.isfinite(distance)
        self.free = distance[self.known], *run.bounds(X[self.known], Y[self.known])
        # a bat on the wall can be in a cell outside: use the closest cell inside
        nearest = distance_transform_edt(~self.known, return_distances=False, return_indices=True)
        self.distance = distance[tuple(nearest)]

    def cells(self, xy, shape):
        ji = numpy.rint((numpy.asarray(xy)[..., 1::-1] - self.corner[::-1]) / self.STEP).astype(int)
        return numpy.clip(ji, 0, numpy.array(shape) - 1)

    def __call__(self, xyz):
        if self.run.open:
            return xyz[..., 0]
        result = numpy.full(xyz.shape[:-1], numpy.nan)
        flying = ~numpy.isnan(xyz[..., 0])
        ji = (xyz[flying][:, 1::-1] - self.corner[::-1]) / self.STEP
        result[flying] = map_coordinates(self.distance, ji.T, order=1, mode="nearest")
        return result


def draw_side(ax, run, along, limits, cliff):
    """The free space seen from the side."""
    if run.open:
        beyond = run.arena.get("open_beyond", numpy.inf)
        left, right = limits
        ax.axhline(0, color=EDGE, lw=1, zorder=1)
        if numpy.isfinite(beyond):
            start = run.arena["edge_poly"].bounds[0] if run.arena["edge_poly"].bounds[0] > -1e3 else left
            start = max(start, float(run.arena["center_points"][:, 0].min()) - 2.5)
            ax.fill_between([start, beyond], 0, run.height, color=FLOOR, zorder=0)
            ax.plot([start, start, beyond, beyond], [0, run.height, run.height, cliff], color=EDGE, lw=1, zorder=1)
    else:
        distance, low, high = along.free
        low, high = low - run.zero, high - run.zero
        width = 0.4
        z = numpy.linspace(low.min() - 0.6, high.max() + 0.6, 600)
        edges = numpy.arange(0, distance.max() + width, width)
        free = numpy.zeros((len(z), len(edges) - 1), dtype=bool)
        column = numpy.minimum((distance / width).astype(int), len(edges) - 2)
        for k in range(len(edges) - 1):
            pairs = numpy.unique(numpy.round(numpy.column_stack((low, high))[column == k], 2), axis=0)
            for a, b in pairs:
                free[(z >= a) & (z <= b), k] = True
        free = gaussian_filter(free.astype(float), (0.15 / (z[1] - z[0]), 1.5), mode="nearest")      # slopes without steps
        middle = numpy.concatenate(([0], (edges[1:-2] + edges[2:-1]) / 2, edges[-1:]))
        ax.contourf(middle, z, free, levels=[0.5, 1.1], colors=[FLOOR], zorder=0)
        ax.contour(middle, z, free, levels=[0.5], colors=EDGE, linewidths=0.9, zorder=1)


class Panel:
    """One run: 3D view and side view. draw(step) moves the bats; everything else stays."""

    def __init__(self, ax, side, run, camera, box, args, limits, paths, cliff):
        self.ax, self.side, self.run, self.args = ax, side, run, args
        self.along = Along(run)
        low = run.bounds(run.path[..., 0], run.path[..., 1])[0]
        self.points = camera(run.path, run.zero)
        self.shadow = camera(numpy.dstack((run.path[..., :2], low)), run.zero)
        self.flat = numpy.dstack((self.along(run.path), run.path[..., 2] - run.zero))
        self.colors = numpy.array([ZONE[k] for k in ("pull", "straight", "push")]) if args.color == "zone" else None

        draw_cave(ax, run, camera, box, cliff)
        draw_side(side, run, self.along, limits["x"], cliff)
        if paths:
            for axes, table in ((ax, self.points), (side, self.flat)):
                self.paths(axes, table, 0, run.last, 0.6, 0.35)
            for axes, table in ((ax, self.points), (side, self.flat)):
                hits = table[run.hit]
                axes.scatter(*hits.T, marker="x", s=14, color=INK, lw=0.8, zorder=4)
        self.moving = []

    def color(self, step):
        now = ~numpy.isnan(self.run.path[step, :, 0])
        return self.run.color if self.colors is None else self.colors[self.run.zone_table[step, now]]

    def paths(self, axes, table, first, last, width, alpha):
        """Paths of all bats between two steps, one line per step if coloured by zone."""
        part = table[first:last + 1]
        if self.colors is None:
            lines, color = [part[:, b] for b in range(part.shape[1])], self.run.color
        else:
            pairs = numpy.stack((part[:-1], part[1:]), axis=2).reshape(-1, 2, 2)
            keep = ~numpy.isnan(pairs).any(axis=(1, 2))
            lines, color = pairs[keep], self.colors[self.run.zone_table[first + 1:last + 1].reshape(-1)[keep]]
        return axes.add_collection(LineCollection(lines, colors=color, linewidths=width, alpha=alpha, zorder=3))

    def draw(self, step, trail=0):
        """Returns the artists of this moment (a run that is over stays at its last step)."""
        for artist in self.moving[::-1]:
            artist.remove()
        run, step = self.run, min(step, self.run.last)
        now = ~numpy.isnan(run.path[step, :, 0])
        color, dot = self.color(step), dict(s=22, edgecolor="white", linewidth=0.6, zorder=6)
        m = []
        if trail:
            m += [self.paths(axes, table, max(0, step - trail), step, 1.1, 0.55) for axes, table in ((self.ax, self.points), (self.side, self.flat))]
        spots, bats = self.shadow[step, now], self.points[step, now]
        m.append(self.ax.add_collection(LineCollection(numpy.stack((spots, bats), axis=1), colors=INK2, linewidths=0.4, alpha=0.5, zorder=2.5)))
        m.append(self.ax.scatter(*spots.T, s=5, color=INK2, lw=0, alpha=0.6, zorder=2))
        m.append(self.ax.scatter(*bats.T, c=color, **dot))
        m.append(self.side.scatter(*self.flat[step, now].T, c=color, **dot))
        out = "" if run.open else ", %d of %d out" % (run.left[step], run.bats)
        hits = "" if run.arena.get("walls") is False else ", %d wall hit%s" % (run.hits[step], "" if run.hits[step] == 1 else "s")
        m.append(self.ax.annotate("%.1f s%s%s" % (step / STEPS_PER_SECOND, out, hits), (1, 0), xycoords=self.name, xytext=(10, 0),
                                  textcoords="offset points", color=INK2, ha="left", va="bottom", annotation_clip=False))
        self.moving = m
        return m


def nice_length(width):
    return max((n for n in (1, 2, 5, 10, 20, 50) if n <= width / 5), default=1)


class Figure:
    def __init__(self, runs, args, paths):
        n = len(runs)
        camera = Camera(*args.view, args.stretch)
        box = numpy.array([numpy.min([numpy.nanmin(r.path, axis=(0, 1)) for r in runs], axis=0)[:2] - 6,
                           numpy.max([numpy.nanmax(r.path, axis=(0, 1)) for r in runs], axis=0)[:2] + 6]).ravel()
        limits = {"x": (box[0], box[2])}
        # rock face outside a cave: up to the highest wall hit (it has no end); inside, walls end at the ceiling
        cliff = max(r.height * 1.6 if not r.hit.any() else max(r.height * 1.6, 1 + numpy.max(r.path[r.hit][:, 2]) - r.zero) for r in runs)
        corners = numpy.array([self.extent(r, camera, box, cliff) for r in runs])
        low, high = corners[:, 0].min(axis=0), corners[:, 1].max(axis=0)
        margin = 0.02 * (high - low).max()

        width, height = 12.8, 7.2 if n < 3 else 3.4 * n
        self.figure = pyplot.figure(figsize=(width, height))
        head, foot = 0.62 / height, 0.62 / height                      # room for the title and the x axis
        if n == 1:
            grid = self.figure.add_gridspec(2, 1, height_ratios=[2.6, 1], left=0.06, right=0.98, top=1 - 1.4 * head, bottom=foot, hspace=0.16)
            places = [(grid[0], grid[1])]
        else:
            row = height * (1 - 1.5 * head - foot) / n * 0.86          # the 3D view gets the width it needs, 32-68 % of the figure
            size = (high - low + 2 * margin)
            share = float(numpy.clip(row * size[0] / size[1] / width, 0.32, 0.68))
            grid = self.figure.add_gridspec(n, 2, width_ratios=[share, 0.93 - share], left=0.02, right=0.985, top=1 - 1.5 * head,
                                            bottom=foot, hspace=0.24, wspace=0.12)
            places = [(grid[k, 0], grid[k, 1]) for k in range(n)]
        self.panels = [Panel(self.figure.add_subplot(a), self.figure.add_subplot(b), run, camera, box, args, limits, paths, cliff)
                       for run, (a, b) in zip(runs, places)]
        same = len({(r.arena_name, r.height) for r in runs}) == 1
        for k, panel in enumerate(self.panels):
            run, ax, side = panel.run, panel.ax, panel.side
            a, b = (low, high) if same else corners[k]
            ax.set(xlim=(a[0] - margin, b[0] + margin), ylim=(a[1] - margin, b[1] + margin))
            ax.set_aspect("equal", adjustable="box", anchor="W" if n > 1 else "C")
            ax.axis("off")
            name = run.text if same else "%s: %s" % (run.title, run.text)
            panel.name = ax.text(0, 1.03, name, transform=ax.transAxes, color=INK, fontsize=12, va="bottom")
            size = nice_length(b[0] - a[0])
            x, y = b[0] - size, a[1] - margin * 0.2
            ax.plot([x, x + size], [y, y], color=INK2, lw=1.5, clip_on=False, zorder=9)
            ax.text(x + size / 2, y - margin * 0.4, "%g m" % size, color=INK2, ha="center", va="top", fontsize=8)
            heights = numpy.concatenate([p.flat[..., 1].ravel() for p in (self.panels if same else [panel])])
            top = numpy.nanmax(heights) if run.open else max(run.height, numpy.max(panel.along.free[2]) - run.zero)
            bottom = min(0, 0 if run.open else numpy.min(panel.along.free[1]) - run.zero)
            side.set_ylim(bottom - 0.06 * (top - bottom), top + 0.08 * (top - bottom))
            if run.open:
                side.set_xlim(limits["x"])
            else:
                side.set_xlim(panel.along.free[0].max() * 1.02, 0)
            side.set_ylabel("height (m)")
            if k == n - 1 or not same:
                side.set_xlabel("x (m)" if run.open else "distance to the exit along the cave (m)")
        title = runs[0].title if same else "%d runs" % n
        if any(r.mode == "2d" for r in runs):
            title += " (2D model: bats keep their height)"
        if args.stretch != 1:
            title += "; heights in the 3D view x %g" % args.stretch
        self.figure.text(0.02 if n > 1 else 0.06, 1 - 0.25 / height, title, color=INK2, fontsize=10, va="center")
        self.legend(args, paths)

    @staticmethod
    def extent(run, camera, box, cliff):
        """Corners of everything in the 3D view."""
        points = [camera(run.path, run.zero).reshape(-1, 2)]
        for polygon in region(run, box):
            for xy, _ in rings(polygon, run.pixels):
                low, high = run.bounds(xy[:, 0], xy[:, 1])
                if run.arena.get("walls") is False:
                    high = low
                points += [camera(numpy.column_stack((xy, z)), run.zero) for z in (low, numpy.minimum(high, low + run.height))]
        points = numpy.concatenate(points)
        return numpy.nanmin(points, axis=0), numpy.nanmax(points, axis=0)

    def legend(self, args, paths):
        def dot(color, size=6, marker="o"):
            return Line2D([], [], marker=marker, ls="", color=color, markeredgecolor="white" if marker == "o" else color, markersize=size)
        items = [(dot(ZONE["pull"]), "quiet: pull"), (dot(ZONE["straight"]), "comfortable: straight"), (dot(ZONE["push"]), "loud: push")] \
            if args.color == "zone" else [(dot(INK2), "bat")]
        items.append((dot(INK2, 3.5), "spot on the floor below it"))
        if paths and any(p.run.hit.any() for p in self.panels):
            items.append((dot(INK, 4.5, "x"), "wall hit (whole run)"))
        if not all(p.run.open for p in self.panels):
            items.append((Line2D([], [], marker="s", ls="", color=EXIT, markersize=7), "exit"))
        self.figure.legend(*zip(*items), loc="center right", bbox_to_anchor=(0.985, 1 - 0.25 / self.figure.get_figheight()), ncol=len(items), frameon=False, labelcolor=INK2,
                           handletextpad=0.3, columnspacing=1.4)

    def still(self, step, file):
        for panel in self.panels:
            panel.draw(step)
        self.figure.savefig(file, dpi=200)
        print("Saved %s" % file)

    def animate(self, file, last, speed, stride=2, trail=12):
        """Everything that does not move is drawn once; per frame only the bats, their trails and the text."""
        canvas = self.figure.canvas
        self.figure.set_dpi(100)
        canvas.draw()
        still = canvas.copy_from_bbox(self.figure.bbox)
        steps = list(range(0, last + 1, stride)) + [last] * 8
        fps = STEPS_PER_SECOND / stride * speed

        def frame(step):
            canvas.restore_region(still)
            for panel in self.panels:
                for artist in panel.draw(step, trail):
                    artist.axes.draw_artist(artist)
            return numpy.asarray(canvas.buffer_rgba())[..., :3].copy()
        (write_mp4 if file.endswith(".mp4") else write_gif)(file, (frame(s) for s in steps), fps, frame(steps[len(steps) // 2]))
        print("Saved %s (%.1f s, %.1f MB)" % (file, len(steps) / fps, path.getsize(file) / 1e6))


def write_gif(file, frames, fps, sample):
    from PIL import Image
    palette = Image.fromarray(sample).quantize(128)      # the same colours in every frame: no flicker
    images = [Image.fromarray(f).quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    images[0].save(file, save_all=True, append_images=images[1:], duration=int(round(1000 / fps / 10)) * 10, loop=0, optimize=False)


def write_mp4(file, frames, fps, sample):
    height, width = sample.shape[:2]
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (width, height), "-r", "%g" % fps,
               "-i", "-", "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-r", "25", file]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    for f in frames:
        process.stdin.write(f.tobytes())
    process.stdin.close()
    if process.wait():
        raise SystemExit("ffmpeg could not write %s" % file)


# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true", help="all saved runs with flight paths")
    p.add_argument("--runs", nargs="+", metavar="RUN", help="numbers of --list, or files")
    p.add_argument("--arena")
    p.add_argument("--rules", nargs="+", default=["none", "cohesion"])
    p.add_argument("--replication", type=int, default=0)
    p.add_argument("--height", type=float, default=2.0)
    p.add_argument("--bats", type=int, default=25)
    p.add_argument("--steps", type=int, default=script.STEPS)
    p.add_argument("--turn-g", type=float, default=2.0)
    p.add_argument("--animate", nargs="?", const="gif", choices=["gif", "mp4"])
    p.add_argument("--speed", type=float, default=0.5, help="1 = real time (default 0.5)")
    p.add_argument("--second", type=float, help="moment of the still picture")
    p.add_argument("--color", choices=["rule", "zone"], default="rule")
    p.add_argument("--view", nargs=2, type=float, default=[-65, 28], metavar=("DIRECTION", "ELEVATION"))
    p.add_argument("--stretch", type=float, default=1.0)
    p.add_argument("--name", help="name of the output files")
    args = p.parse_args()
    if args.list:
        files = saved_runs()
        if not files:
            raise SystemExit("No saved flight paths yet. Use --arena, or SCRIPT_Soundscape.py with --tracks.")
        return print("\n".join("%4d  %s" % (k, f) for k, f in enumerate(files, start=1)))
    if not args.runs and not args.arena:
        raise SystemExit("Choose runs with --arena or --runs (--list shows the saved ones).")
    if args.animate == "mp4" and not shutil.which("ffmpeg"):
        raise SystemExit("mp4 needs ffmpeg (sudo apt install ffmpeg). Or use --animate gif.")
    if args.speed <= 0 or args.stretch <= 0:
        raise SystemExit("--speed and --stretch must be more than 0.")

    runs = [Run(f) for f in chosen_files(args)]
    halves = [r.half or r.last for r in runs]
    step = int(args.second * STEPS_PER_SECOND) if args.second is not None else \
        (min(r.last for r in runs) * 3 // 4 if runs[0].open else min(halves) // 2)
    step = max(0, min(step, max(r.last for r in runs)))
    os.makedirs("output", exist_ok=True)
    name = args.name or ("%s_h%g_%s_%d" % (args.arena, runs[0].height, "-".join(re.sub(r"[^\w.]+", "-", r) for r in args.rules), args.replication)
                         if not args.runs else "_and_".join(path.splitext(path.basename(r.file))[0] for r in runs)[:150])
    target = path.join("output", "3d_" + name + ("_zones" if args.color == "zone" else ""))
    figure = Figure(runs, args, paths=True)
    figure.still(step, target + ".png")
    pyplot.close(figure.figure)
    if args.animate:
        figure = Figure(runs, args, paths=False)
        figure.animate(target + "." + args.animate, max(r.last for r in runs), args.speed)
        pyplot.close(figure.figure)


if __name__ == "__main__":
    main()
