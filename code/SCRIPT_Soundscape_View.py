"""
SCRIPT_Soundscape_View.py - turns runs into a 3D replay that opens in the browser.

Run from code/:
    python SCRIPT_Soundscape_View.py --arenas emergence big_cave --height 5      # replication 0, rules none and cohesion
    python SCRIPT_Soundscape_View.py --arenas curved --first 100 --typical 10    # 10 replications, keeps the typical one
    python SCRIPT_Soundscape_View.py --arenas branched_updown --rules none cohesion old

Writes output/view/replay.html, one file with all runs of this call inside: open it with a double click (the 3D library
and the font come from the internet). It also writes output/view/<run>.json, which the page can load with "Open runs".

The runs are those of SCRIPT_Soundscape.py: same model, seeds and rules. They go on until all bats are out, or --steps.
--typical N runs N replications and keeps the one closest to the median in nearest-bat distance and wall events, over all
rules together. Every rule of a replay has the same start.
"""
import SCRIPT_Soundscape as script      # first: sets the BLAS threads before numpy is loaded

import argparse
import base64
import json
import math
import os
import warnings
import zlib
from os import path

import numpy
import shapely
from shapely import geometry
from shapely.ops import triangulate

from library import SoundEngine
from library import VerticalSwarm

FOLDER = path.join("output", "view")
PAGE = path.join("library", "ReplayPage.html")
CELL = 1.0           # m, size of the floor pieces
MARK = "/*RUNS*/"
# one row per bat and step, 16-bit integers: name, column of the log, factor
COLUMNS = (("x", "x", 100), ("y", "y", 100), ("z", "z", 100), ("heading", "heading", 10), ("gamma", "gamma", 10),
           ("left", "left_integrated", 1), ("right", "right_integrated", 1),
           ("above", "upper_integrated", 1), ("below", "lower_integrated", 1))
HIT = {"corrected": 1, "floor_crossed": 2, "ceiling_crossed": 4}


# --------------------------------------------------------------------------
# Arena
# --------------------------------------------------------------------------
def rounded(points, digits=2):
    return numpy.round(numpy.asarray(points, dtype=float), digits).tolist()


def ring_points(ring, longest=CELL):
    """Points of a ring without the last (= first) one: simplified, then no gap longer than `longest`."""
    line = shapely.segmentize(geometry.LineString(ring.coords).simplify(0.02), longest)
    return shapely.get_coordinates(line)[:-1]


def floor_mesh(polygon):
    """Triangles of the floor plan, cut into 1 m cells so that slopes are followed."""
    x0, y0, x1, y1 = polygon.bounds
    corners, triangles, index = [], [], {}
    def number(point):
        key = (round(point[0], 3), round(point[1], 3))
        if key not in index:
            index[key] = len(corners)
            corners.append(key)
        return index[key]
    for x in numpy.arange(math.floor(x0), x1, CELL):
        for y in numpy.arange(math.floor(y0), y1, CELL):
            piece = polygon.intersection(geometry.box(x, y, x + CELL, y + CELL))
            for part in getattr(piece, "geoms", [piece]):
                if part.geom_type != "Polygon" or part.area < 1e-4:
                    continue
                for t in triangulate(part):
                    if part.contains(t.representative_point()):
                        ring = shapely.get_coordinates(geometry.polygon.orient(t))[:3]
                        triangles.append([number(p) for p in ring])
    return numpy.array(corners), triangles


def arena_view(arena, height):
    """The shape bats collide with: floor plan, height of the corridor's middle, floor-to-ceiling height."""
    height = arena.get("corridor_height", height)
    view = {"height": height, "open": None}
    if arena["base_name"] == "open":
        return dict(view, open="all", rings=[], corners=[], middle=[], triangles=[], ring_middle=[], exits=[])
    polygon = arena["edge_poly"]
    if not polygon.is_valid:
        polygon = max(getattr(polygon.buffer(0), "geoms", [polygon.buffer(0)]), key=lambda p: p.area)
    if arena["base_name"] == "emergence":      # only the cave; the open side starts at x = 0
        x0 = arena["edge_points"][:, 0].min()
        half = numpy.abs(arena["edge_points"][arena["edge_points"][:, 0] < -1, 1]).max()
        polygon, view["open"] = geometry.box(x0, -half, 0, half), "beyond x=0"
    floor = arena.get("floor_height") or VerticalSwarm.FlatFloor()
    rings = [ring_points(r) for r in [polygon.exterior, *polygon.interiors]]
    outline = geometry.Polygon(rings[0], rings[1:]).buffer(0)
    corners, triangles = floor_mesh(max(getattr(outline, "geoms", [outline]), key=lambda p: p.area))
    end = arena["end_region"]
    exits = [] if arena.get("no_exit") else [
        rounded(shapely.get_coordinates(part.convex_hull)) for part in
        getattr(shapely.union_all(shapely.buffer(shapely.points(end[:, :2]), 0.15)), "geoms",
                [shapely.union_all(shapely.buffer(shapely.points(end[:, :2]), 0.15))])]
    return dict(view, rings=[rounded(r) for r in rings], ring_middle=[rounded(floor(r[:, 0], r[:, 1])) for r in rings],
                corners=rounded(corners), middle=rounded(floor(corners[:, 0], corners[:, 1])), triangles=triangles, exits=exits)


# --------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------
def packed(array):
    return base64.b64encode(zlib.compress(array.tobytes(), 9)).decode()


def run_view(swarm, rule):
    """All bats after another, each with one row per step: COLUMNS, hits, and what the loudness is made of."""
    bats = sorted((b for b in swarm.all_bats if b.logger.data), key=lambda b: b.id)
    logs = [b.logger.data for b in bats]
    numbers = numpy.concatenate([numpy.column_stack([numpy.asarray(d[c], dtype=float) * f for _, c, f in COLUMNS]) for d in logs])
    bytes_ = numpy.concatenate([numpy.column_stack(
        [sum(code * numpy.asarray(d[c], dtype=int) for c, code in HIT.items())] +
        [255 * numpy.asarray(d["share_" + t], dtype=float) for t in SoundEngine.TYPES]) for d in logs])
    turn = numpy.concatenate([numpy.column_stack(steering(d, rule)) for d in logs]) * 100
    return {"rule": rule, "bats": [b.id for b in bats], "steps": [len(d["x"]) for d in logs],
            "left": [b.id for b in swarm.inactive_bats],
            "numbers": packed(numpy.clip(numpy.round(numbers), -32768, 32767).astype("<i2").T),
            "bytes": packed(numpy.clip(numpy.round(bytes_), 0, 255).astype("u1").T),
            "turn": packed(numpy.round(turn).astype("i1").T)}


def steering(log, rule):
    """Share of the largest turn: left (> 0) or right, up (> 0) or down."""
    if "coh_u" in log:
        return numpy.asarray(log["coh_u"], dtype=float), numpy.asarray(log["coh_v"], dtype=float)
    ild = numpy.asarray(log["right_integrated"]) - numpy.asarray(log["left_integrated"])
    return numpy.sign(ild), numpy.asarray(log["vertical_sign"], dtype=float)


def simulate(task):
    arena, rule, bats, replication, steps, height, settings = task
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        swarm, record = script.simulate(arena, script.rule_params(rule), bats, replication, steps, height, settings)
        return replication, rule, script.measure(swarm, record), run_view(swarm, rule), arena_view(record["arena"], height)


def typical(results, rules):
    """The replication closest to the medians of nearest-bat distance and wall events, over all rules."""
    replications = sorted({r[0] for r in results})
    distance = numpy.zeros(len(replications))
    for rule in rules:
        for name in ("nn_mean", "wall_events"):
            values = numpy.array([next(r[2].get(name, numpy.nan) for r in results if r[0] == k and r[1] == rule) for k in replications])
            values = numpy.log(values) if name == "nn_mean" else values
            distance += numpy.nan_to_num(numpy.abs(values - numpy.nanmedian(values)) / (numpy.nanstd(values) + 1e-9))
    return replications[int(numpy.argmin(distance))]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arenas", nargs="+", required=True)
    p.add_argument("--rules", nargs="+", default=["none", "cohesion"])
    p.add_argument("--bats", type=int, default=25)
    p.add_argument("--height", type=float, default=2.0, help="floor to ceiling in m (open_3d and big_cave have their own)")
    p.add_argument("--first", type=int, default=0, help="number of the (first) replication")
    p.add_argument("--typical", type=int, default=1, metavar="N", help="run N replications and keep the typical one")
    p.add_argument("--steps", type=int, default=script.STEPS)
    p.add_argument("--turn-g", type=float, default=2.0)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = p.parse_args()
    for arena in args.arenas:
        if arena not in script.known_arenas():
            raise SystemExit("Unknown arena %r; choose from %s" % (arena, ", ".join(script.known_arenas())))
    settings = script.Settings(turn_g=args.turn_g)
    params = script.rule_params("cohesion")
    os.makedirs(FOLDER, exist_ok=True)
    replays = []
    with script.pool(args.workers) as workers:
        for arena in args.arenas:
            tasks = [(arena, rule, args.bats, r, args.steps, args.height, settings)
                     for r in range(args.first, args.first + args.typical) for rule in args.rules]
            results = workers.map(simulate, tasks, chunksize=1)
            chosen = typical(results, args.rules)
            kept = [r for r in results if r[0] == chosen]
            view = kept[0][4]
            replay = {"arena": arena, "bats": args.bats, "replication": chosen, "of": args.typical, "dt": 1 / 25,
                      "edges": [getattr(params, k) for k in script.EDGE_NAMES], "shape": view,
                      "columns": [[n, f] for n, _, f in COLUMNS], "types": SoundEngine.TYPES, "runs": [r[3] for r in kept]}
            name = "%s_h%g_%dbats_%03d.json" % (arena, view["height"], args.bats, chosen)
            with open(path.join(FOLDER, name), "w") as f:
                json.dump(replay, f, separators=(",", ":"))
            replays.append(replay)
            print("%s, replication %d, %d kB" % (arena, chosen, path.getsize(path.join(FOLDER, name)) // 1000))
            for _, rule, m, _, _ in kept:
                print("   %-10s nearest bat %.2f m on average, %d wall events, %d of %d bats out" % (
                    rule, m.get("nn_mean", numpy.nan), m["wall_events"], round(m["exit_prob"] * args.bats), args.bats))
    if path.exists(PAGE):
        with open(PAGE, encoding="utf-8") as f:
            page = f.read()
        with open(path.join(FOLDER, "replay.html"), "w", encoding="utf-8") as f:
            f.write(page.replace(MARK, json.dumps(replays, separators=(",", ":")), 1))
        print("Open %s in a browser." % path.join(FOLDER, "replay.html"))


if __name__ == "__main__":
    main()
