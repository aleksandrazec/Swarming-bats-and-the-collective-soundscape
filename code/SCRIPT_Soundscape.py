"""
SCRIPT_Soundscape.py - runs of the 3D swarm with one loudness rule, in caves and in the open (see SOUNDSCAPE.md).

Run from code/:
    python SCRIPT_Soundscape.py --check                                        # is everything installed and correct? (4 min)
    python SCRIPT_Soundscape.py --arenas branched curved --replications 5      # rules none and cohesion, 25 bats
    python SCRIPT_Soundscape.py --arenas open_3d big_cave --bats 50 --workers 4
    python SCRIPT_Soundscape.py --summarize                                    # table of all runs so far
    python SCRIPT_Soundscape.py --list                                         # names of the arenas

The sound model is the authors' (as in Swarm.py). Two things differ from the earlier 3D runs, both only about floor,
ceiling and up/down flight, which the paper does not have. Each has a flag that brings back the earlier version:
    --floor new        floor and ceiling echo like the paper's walls          (old: 36 echoes from right under the bat)
    --turning balanced up/down turns at most as hard as left/right, 2 g        (budget: whatever 3 g leaves)
RULES (--rules)
    none       3D movement without cohesion: always away from the louder side
    cohesion   quiet = gently toward the louder side, comfortable = straight on, loud = away; both axes
    old        the same with the earlier numbers: pull 0.5, full push at 912
    memory     as cohesion, but the pull uses the average of the last 5 calls (only --engine c)
cohesion and memory read results/soundscape_calibration.json, old reads results/cohesion_calibration.json. Numbers can
be changed on the spot: "cohesion:k_att=0" (no pull), "cohesion:loud_full=850", "cohesion:scale=1.1" (all edges x 1.1).
OTHER FLAGS
    --engine c|python  c: fast (gcc needed). python: the team's CombinedSwarm + FastSwarm, about 100 times slower. Same
                       model, but other random numbers: single runs differ, averages agree.
    --mode 2d          the paper's model: fixed heights, no floor or ceiling
    --turn-g 3         a stronger turning limit for all axes (the paper: 2)
    --paper-changes    switches that CHANGE THE AUTHORS' MODEL (SoundEngine.py explains them); never on by default
    --tracks           saves the flight paths for figures (in output/soundscape_*.npz)
    --first N          start with replication N (default 0)

A run ends when all bats have left, or after --steps. All measures use the part up to the moment more than half have left
(as in every earlier script), so they can be compared with older results; 'exit_prob' and 'last_exit' use the whole run.
Same seeds as all other scripts: replication r has the same start positions with every rule and engine.
Results: results/soundscape/runs.csv, one row per run. --tracks also saves the flight paths (.npz) for figures.
"""
import SCRIPT_Final as final      # first: sets the BLAS threads before numpy is loaded

import argparse
import contextlib
import json
import multiprocessing
import os
import time
import traceback
import warnings
from collections import namedtuple
from dataclasses import replace
from os import path

import numpy
import pandas

from library import Cohesion
from library import CombinedSwarm
from library import CohesionMetrics
from library import FastSwarm
from library import OpenArenas
from library import PaperSettings
from library import SoundEngine
from library import SoundscapeSwarm
from library import Swarm
from library import VerticalSwarm

combined, base = final.combined, final.combined.base
FOLDER = path.join(PaperSettings.results_folder, "soundscape")
SUMMARY = path.join(FOLDER, "runs.csv")
OLD_EDGES = path.join(PaperSettings.results_folder, "cohesion_calibration.json")
NEW_EDGES = path.join(PaperSettings.results_folder, "soundscape_calibration.json")
EDGE_NAMES = ("quiet_full", "comfort_low", "comfort_high", "loud_full")
RULES = ("none", "cohesion", "memory", "old")
FLOORS = {"new": "slices", "old": "above"}                 # surface_echoes of VerticalSwarm
TURNING = ("balanced", "budget")
TRIM, STEPS = 50, 300
Settings = namedtuple("Settings", ["engine", "mode", "floor", "turning", "turn_g", "paper_changes"],
                      defaults=("c", "3d", "new", "balanced", 2.0, ""))
KEYS = ["arena", "height", "bats", "rule"] + list(Settings._fields) + ["steps_max", "replication"]
NAN = float("nan")


# --------------------------------------------------------------------------
def known_arenas():
    return sorted(set(final.known_arenas()) - {"open"} | set(OpenArenas.OPEN_ARENAS))


_arena_lock = contextlib.nullcontext()      # in a worker: one arena at a time, because ReadArena writes an image and reads it back


def use_lock(lock):
    global _arena_lock
    _arena_lock = lock


def build_arena(name, height):
    if name in OpenArenas.OPEN_ARENAS:
        arena = OpenArenas.OPEN_ARENAS[name]()
        return final.with_wall_height(arena, arena.get("corridor_height", height)) if arena.get("walls", True) else arena
    with _arena_lock:
        arena = final.build_arena(name)
    return final.with_wall_height(arena, height)


def rule_params(rule):
    """'none', 'cohesion', 'memory' or 'old', each optionally with ':name=value,...' -> CohesionParams or None."""
    name, _, changes = rule.partition(":")
    if name not in RULES:
        raise SystemExit("Unknown rule %r; choose from %s" % (name, ", ".join(RULES)))
    if name == "none":
        return None
    with open(OLD_EDGES if name == "old" else NEW_EDGES) as f:
        data = json.load(f)
    edges = data["proposed" if name == "old" else "edges"]
    params = replace(Cohesion.PRESETS["memory_cohesion" if name == "memory" else "fuzzy_cohesion_noguard"],
                     **{k: edges[k] for k in EDGE_NAMES}, **data.get(name, {}))
    items = [item for item in changes.split(",") if item]
    for item in items:
        if item.startswith("scale="):
            params = scaled(params, float(item[6:]))
    return replace(params, **Cohesion.parse_overrides(",".join(i for i in items if not i.startswith("scale="))))


def scaled(params, factor):
    """All zone edges times the same factor (> 1: bats settle closer together)."""
    return replace(params, **{k: getattr(params, k) * factor for k in EDGE_NAMES})


# --------------------------------------------------------------------------
def make_swarm(bats, arena, replication, rule, height, settings):
    """The swarm for these settings. Both engines draw the same start positions."""
    options = {"surface_echoes": FLOORS[settings.floor], "vertical_limit": settings.turn_g if settings.turning == "balanced" else None,
               "turn_g": settings.turn_g, "corridor_height": height,
               "a_total": max(VerticalSwarm.A_TOTAL, 1.5 * settings.turn_g * VerticalSwarm.GRAVITY)}      # 30 m/s2 at 2 g
    if settings.engine == "c":
        return SoundscapeSwarm.SoundscapeSwarm(bats, arena, replication=replication, cohesion=rule, vertical=settings.mode == "3d",
                                               paper_changes=[c for c in settings.paper_changes.split("+") if c], **options)
    if settings.paper_changes or (rule is not None and rule.memory):
        raise ValueError("--paper-changes and the rule 'memory' only exist in --engine c")
    FastSwarm.enable()
    if settings.mode == "2d":
        swarm = Swarm.Swarm(bats, arena, replication=replication, cohesion=rule)
    else:
        swarm = CombinedSwarm.CombinedSwarm(bats, arena, replication=replication, cohesion=rule, **options)
    swarm.set_perched_bats(proportion=0.25)      # not heard; draws random numbers, as in the other scripts
    swarm.all_pulse_data = final.NoPulseTables()
    return swarm


def simulate(arena_name, rule=None, bats=25, replication=0, steps=STEPS, height=2.0, settings=Settings()):
    """One run. rule: CohesionParams or None. Returns the swarm and the record the measures are made from."""
    combined.seed_all(arena_name, bats, replication)
    arena = build_arena(arena_name, height)
    swarm = make_swarm(bats, arena, replication, rule, arena.get("corridor_height", height), settings)
    exits, positions, half = {}, [], None
    sloped = settings.mode == "3d" and bool(arena.get("height_difference"))
    for step in range(steps):
        with combined.quiet():      # Swarm prints one line per bat
            swarm.simulation_step()
        if not arena.get("no_exit"):
            swarm.remove_bats_in_end_region_3d() if sloped else swarm.remove_bats_in_end_region()
        for bat in swarm.inactive_bats:
            exits.setdefault(bat.id, step + 1)
        if half is None:
            positions.append((step, [b.id for b in swarm.active_bats], swarm.bat_positions.reshape(-1, 3).copy()))
            if len(swarm.active_bats) < bats / 2:
                half = step + 1
        if len(swarm.active_bats) < 2:
            break
    return swarm, {"arena": arena, "exits": exits, "positions": positions, "half": half, "bats": bats}


def log_table(swarm):
    """Log of all bats, columns -> arrays, with the real bat id."""
    logs = [(b.id, b.logger.data) for b in swarm.all_bats if b.logger.data]
    table = {k: numpy.concatenate([numpy.asarray(d[k]) for _, d in logs]) for k in logs[0][1]}
    table["bat"] = numpy.concatenate([numpy.full(len(d["time"]), i) for i, d in logs])
    return table


def events(rows, last):
    return base.count_events([r[1] for r in rows if r[1] < last])


def measure(swarm, record):
    """All measures of one run; definitions as in SCRIPT_Replicate_Paper / CohesionMetrics."""
    bats, last = record["bats"], record["half"] or swarm.simulation_step_nr
    m = {"finished": record["half"] is not None, "steps_run": last, "exit_prob": len(record["exits"]) / bats,
         "last_exit": max(record["exits"].values()) if record["exits"] else NAN}
    walls = swarm.outside_positions
    m["wall_events"], m["wall_hits"] = events(walls, last), sum(r[1] < last for r in walls)
    for name in ("floor", "ceiling"):
        hits = getattr(swarm, name + "_positions", [])
        m[name + "_events"], m[name + "_hits"] = events(hits, last), sum(r[1] < last for r in hits)

    late = [p for s, _, p in record["positions"] if s >= TRIM and len(p) >= 2]
    nn = numpy.concatenate([base.nearest_neighbour(p) for p in late]) if late else numpy.zeros(0)
    if len(nn):
        m.update(nn_mode=base.kde_mode(nn), nn_mean=nn.mean(), nn_median=numpy.median(nn), pct_13cm=100 * (nn < 0.13).mean(),
                 pct_alone=100 * (nn > 2).mean())
    centred = [p - p.mean(axis=0) for p in late]
    if centred:
        third = max(1, len(centred) // 3)
        spread = [numpy.sqrt((c ** 2).sum(axis=1).mean()) for c in centred]
        m["spread"], m["spread_end"] = numpy.median(spread), numpy.median(spread[-third:])
        sizes = CohesionMetrics.group_sizes(late[-1])
        m["groups_end"], m["largest_group_end"] = len(sizes), max(sizes) / sum(sizes)

    t = log_table(swarm)
    keep = (t["simulation_step"] >= TRIM) & (t["simulation_step"] < last)
    if keep.any():
        t = {k: v[keep] for k, v in t.items()}
        level = t["max_integrated"].astype(float)
        for q in (5, 25, 50, 75, 95):
            m["level_q%02d" % q] = numpy.quantile(level, q / 100)
        m["speed"] = t["speed"].mean()
        m["pct_wall13"] = 100 * (t["closest_wall"] < 0.13).mean()
        m["wall_median"] = numpy.median(t["closest_wall"])
        if "z_rel" in t:
            m["h_mean"], m["h_sd"] = t["z_rel"].mean(), t["z_rel"].std()
        if "g_used" in t:      # only in the C engine
            m["g_median"], m["g_max"] = numpy.median(t["g_used"]), t["g_used"].max()
            for code, name in enumerate(SoundEngine.TYPES):
                m["win_" + name] = (t["window_type"] == code).mean()
        if "coh_zone_code" in t:
            for code, zone in enumerate(Cohesion.ZONES[1:], start=1):
                m["zone_" + zone] = (t["coh_zone_code"] == code).mean()
            m["pulling"] = (t["coh_g"] < -0.05).mean()
    return m


def polarisation(record):
    """How well the bats fly in the same direction, 0 .. 1 (from the positions, after the first 50 steps)."""
    values = []
    for (_, a, p), (s, b, q) in zip(record["positions"][:-1], record["positions"][1:]):
        if s < TRIM:
            continue
        where = {i: k for k, i in enumerate(a)}
        v = numpy.array([q[k] - p[where[i]] for k, i in enumerate(b) if i in where])
        n = numpy.linalg.norm(v, axis=1, keepdims=True)
        values.append(numpy.linalg.norm((v / numpy.maximum(n, 1e-9)).mean(axis=0)))
    return float(numpy.mean(values)) if values else NAN


def file_name(row):
    return path.join(FOLDER, "_".join(str(row[k]) for k in KEYS if row[k] != "") + ".npz")


def run_task(task):
    """Worker: one run -> one row of the summary. Never raises."""
    arena, rule, bats, replication, steps, height, settings, tracks = task
    params = rule_params(rule) if isinstance(rule, str) else rule
    row = {"arena": arena, "height": height, "bats": bats, "rule": Cohesion.tag(params) or "none",
           "label": rule if isinstance(rule, str) else "", **settings._asdict(), "steps_max": steps, "replication": replication, "error": ""}
    start = time.time()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            swarm, record = simulate(arena, params, bats, replication, steps, height, settings)
            row.update(measure(swarm, record))
            if arena == "big_cave":
                row["height"] = record["arena"]["corridor_height"]      # has its own height
            row["polarisation"] = polarisation(record)
        if tracks:
            os.makedirs(FOLDER, exist_ok=True)
            t = log_table(swarm)
            numpy.savez_compressed(file_name(row), **{k: t[k] for k in t.keys() & (
                "bat", "simulation_step", "x", "y", "z", "max_integrated", "closest_echo", "closest_wall", "corrected",
                "left_integrated", "right_integrated", "vertical_relative", "height_above_floor", "gamma", "heading", "g_used")})
    except Exception:
        traceback.print_exc()
        row["error"] = traceback.format_exc().strip().splitlines()[-1]
    row["seconds"] = round(time.time() - start, 1)
    return row


def pool(workers, engine="c"):
    if engine == "c":
        SoundEngine.library()      # compile once, before the workers start
    return multiprocessing.Pool(workers, initializer=use_lock, initargs=(multiprocessing.Lock(),))


def store(rows, summary=SUMMARY):
    """Adds rows to the summary; a rerun replaces the old row of the same run."""
    os.makedirs(path.dirname(summary), exist_ok=True)
    new = pandas.DataFrame(rows)
    if path.exists(summary):
        old = pandas.read_csv(summary, keep_default_na=False, na_values=[""])
        new = pandas.concat([old, new], ignore_index=True)
        new = new[~new.astype({k: str for k in KEYS}).duplicated(KEYS, keep="last")]
    new.to_csv(summary, index=False)


# --------------------------------------------------------------------------
SHOW = ["finished", "exit_prob", "steps_run", "wall_events", "floor_events", "ceiling_events", "nn_mode", "nn_mean", "nn_median",
        "pct_13cm", "spread_end", "largest_group_end", "speed", "polarisation"]


def table(data, columns=SHOW, by=("arena", "height", "bats", *Settings._fields, "rule")):
    """Median over the runs; finished = share of the runs."""
    columns = [c for c in columns if c in data]
    grouped = data.groupby(list(by), sort=False)
    result = grouped[columns].median(numeric_only=True)
    if "finished" in columns:
        result["finished"] = grouped["finished"].mean()
    result.insert(0, "runs", grouped.size())
    return result


def summarize(summary=SUMMARY):
    if not path.exists(summary):
        raise SystemExit("No runs yet (%s)." % summary)
    data = pandas.read_csv(summary, keep_default_na=False, na_values=[""])
    data = data[data["error"].isna()]
    data["finished"] = data["finished"].astype(str).eq("True").astype(float)
    data["paper_changes"] = data["paper_changes"].fillna("")
    different = [k for k in ("bats",) + Settings._fields if data[k].nunique() > 1]      # only settings that vary are shown
    with pandas.option_context("display.width", 250, "display.max_columns", None, "display.max_rows", None):
        for (arena, height), part in data.groupby(["arena", "height"], sort=False):
            print("\n%s, %g m high (medians; finished = share of runs in which more than half got out)" % (arena, height))
            print(table(part, by=different + ["rule"]).round(2).to_string())
    print("\nReal bats: nn_mode 0.47 m, nn_mean 0.69 m, pct_13cm 0.55 (Weesner et al. 2023)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arenas", nargs="+", default=[])
    p.add_argument("--rules", nargs="+", default=["none", "cohesion"])
    p.add_argument("--bats", type=int, default=25)
    p.add_argument("--height", type=float, default=2.0, help="floor to ceiling in m (open_3d and big_cave have their own)")
    p.add_argument("--replications", type=int, default=5)
    p.add_argument("--first", type=int, default=0, help="number of the first replication")
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--engine", choices=["c", "python"], default="c")
    p.add_argument("--mode", choices=["3d", "2d"], default="3d")
    p.add_argument("--floor", choices=list(FLOORS), default="new")
    p.add_argument("--turning", choices=TURNING, default="balanced")
    p.add_argument("--turn-g", type=float, default=2.0)
    p.add_argument("--paper-changes", nargs="*", choices=SoundEngine.PAPER_CHANGES, default=[], metavar="CHANGE",
                   help="changes the authors' model: " + ", ".join(SoundEngine.PAPER_CHANGES))
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("--tracks", action="store_true", help="save the flight paths")
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--list", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.list:
        return print("\n".join(known_arenas()))
    if args.check:
        import SCRIPT_Soundscape_Check
        raise SystemExit(0 if SCRIPT_Soundscape_Check.main(args.workers) else 1)
    if args.summarize:
        return summarize()
    if not args.arenas:
        raise SystemExit("Choose --arenas from %s" % ", ".join(known_arenas()))
    for arena in args.arenas:
        if arena not in known_arenas():
            raise SystemExit("Unknown arena %r; choose from %s" % (arena, ", ".join(known_arenas())))
    if args.height <= 1:
        raise SystemExit("--height must be more than 1 m: the bats start within 0.5 m of the middle.")
    settings = Settings(args.engine, args.mode, args.floor, args.turning, args.turn_g, "+".join(sorted(set(args.paper_changes))))
    if args.engine == "python" and (args.paper_changes or any(getattr(rule_params(r), "memory", 0) for r in args.rules)):
        raise SystemExit("--paper-changes and the rule 'memory' only exist in --engine c")
    if args.paper_changes:
        print("NOTE: %s changes the authors' model; do not compare these runs with the paper." % ", ".join(args.paper_changes))
    tasks = [(a, rule, args.bats, r, args.steps, args.height, settings, args.tracks)
             for a in args.arenas for r in range(args.first, args.first + args.replications) for rule in args.rules]
    start, failed = time.time(), 0
    with pool(args.workers, args.engine) as workers:
        for done, row in enumerate(workers.imap_unordered(run_task, tasks, chunksize=1), start=1):
            store([row])
            failed += bool(row["error"])
            print("[%d/%d] %s %s rep %d | %s | %.0f s" % (
                done, len(tasks), row["arena"], row["label"], row["replication"], "FAILED: " + row["error"] if row["error"] else
                "%s after %d steps, wall events %d, nn_mode %.2f m" % (
                    "half out" if row["finished"] else "stopped", row["steps_run"], row["wall_events"], row.get("nn_mode", NAN)),
                row["seconds"]), flush=True)
    print("Finished in %.1f min, %d failed. Next: python SCRIPT_Soundscape.py --summarize" % ((time.time() - start) / 60, failed))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
