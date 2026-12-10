"""
SCRIPT_Arenas.py  -  swarm runs in the additional arenas (library/ExtraArenas.py)

Run from code/, like SCRIPT_Replicate_Paper.py (which stays the driver for the
paper baselines):

    python SCRIPT_Arenas.py --dry-run          # plan + arena geometry next to 'branched', nothing simulated
    python SCRIPT_Arenas.py --smoke-test       # 5 bats, 5 steps per arena, nothing saved
    python SCRIPT_Arenas.py --workers 4        # full run (resumes if interrupted)
    python SCRIPT_Arenas.py --summarize        # new arenas next to branched/curved/widened baselines
    python SCRIPT_Arenas.py --arenas roost urban_pillars --replications 1
    python SCRIPT_Arenas.py --no-others        # also run the 'no_others' condition
    python SCRIPT_Arenas.py --run-until-all    # do not stop when half the bats exited (exit probability)

WHAT IS RUN
-----------
  Arenas from ExtraArenas.DEFAULT_ARENAS (sloped, sloped_curved, urban_canyon,
  urban_pillars, urban_blocks, roost); controls such as sloped_flat only with
  --arenas. Condition 'default' with 25 bats, 15 replications, max 300 steps, as
  the baselines; 'no_others' with --no-others.

  Seeds use SCRIPT_Replicate_Paper.make_seed (arena|condition|n_bats|replication),
  so every run is exactly repeatable. The arena is built after seeding, like the
  baselines read their arena after seeding.

STOP RULES
----------
  half (default)  the original rule: stop once more than half the bats exited.
                  Run-level measures are then directly comparable with the
                  baselines, but exit probability is capped near 0.5.
  all             --run-until-all: keep going until all bats exited or the step
                  cap. The swarm code needs at least two active bats
                  (PulseGeneration takes a minimum over the other bats), so the
                  run also ends when one bat is left; that bat counts as not
                  exited, i.e. exit probability is at most (n-1)/n = 0.96.
                  Same seeds: the trajectories are identical to the 'half' runs
                  up to the point where those stop.

MEASURES
--------
  From SCRIPT_Replicate_Paper.compute_metrics (identical definitions): steps
  until >50% exited, collision events *_all / *_after50 (crossings < 5 steps
  apart = one event), % of steps within 13 cm of a wall / another bat (after step
  50), nearest-neighbour distance modes, etc.
  Added (Mazar & Yovel 2025 style):
    exit_prob            fraction of the bats that reached the exit zone
    exit_steps_median / _q25 / _q75 / _iqr
                         per-agent steps to exit, over the bats that exited
    half_exit_step       step at which more than half had exited (any stop rule)
  Added (geometry checks):
    pct_wall13_xy, wall_dist_mode_xy
                         wall distance in the horizontal plane. In the sloped
                         arenas the reflectors are raised with the floor while the
                         bats keep their height, so the 3D 'closest_wall' of Swarm
                         grows with the slope; these show the 2D geometry.
    max_consecutive_crossings
                         longest run of consecutive steps in which one bat crossed
                         a wall; values >= 3 mean a bat was snapping back and forth.

OUTPUT
------
  results/arenas/arena_<condition>_<arena>[_untilall]_<rep>.pck   one file per run
  results/arenas/arenas_summary.csv                               one row per run
  tables/arenas_comparison.csv                                    written by --summarize
  Nothing is written to results/baseline_summary.csv.
"""
import os

# Importing SCRIPT_Replicate_Paper has no CLI side effects (its main() only runs
# under __main__). At import it sets OMP/BLAS thread defaults, creates results/,
# output/ and tables/ and selects the Agg backend - all needed here as well.
import SCRIPT_Replicate_Paper as base
from SCRIPT_Replicate_Paper import (BASE_BATS, MAX_STEPS, NAN, REPLICATIONS, STEP_SECONDS,
                                    TRIM, PROXIMITY, METRIC_KEYS, compute_metrics, kde_mode,
                                    make_seed, nearest_neighbour)

import argparse
import contextlib
import copy
import csv
import multiprocessing
import random
import time
import traceback
from os import path

import numpy
import pandas
import shapely

from library import ExtraArenas
from library import PaperSettings
from library import Swarm
from pyBat import SaveLoad

# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
ARENA_FOLDER = path.join(PaperSettings.results_folder, "arenas")
SUMMARY_FILE = path.join(ARENA_FOLDER, "arenas_summary.csv")
BASELINE_SUMMARY_CANDIDATES = [path.join(PaperSettings.results_folder, base.SUMMARY_FILE),
                               path.join("..", base.SUMMARY_FILE)]
BASELINE_ARENAS = ["branched", "curved", "widened"]
STOP_RULES = ("half", "all")

ID_KEYS = ["arena", "condition", "number_of_bats", "stop_rule", "max_steps", "replication",
           "seed", "seconds", "error"]
EXTRA_METRIC_KEYS = ["exit_prob", "exit_steps_median", "exit_steps_q25", "exit_steps_q75",
                     "exit_steps_iqr", "exit_time_median_s", "half_exit_step",
                     "first_exit_step", "last_exit_step",
                     "pct_wall13_xy", "wall_dist_mode_xy", "max_consecutive_crossings"]
ALL_METRIC_KEYS = METRIC_KEYS + EXTRA_METRIC_KEYS


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def result_filename(arena_name, condition, n_bats, replication, stop_rule="half"):
    """'arena_' prefix and a separate folder: never collides with baseline files."""
    tag = "" if n_bats == BASE_BATS else "_%dbats" % n_bats
    rule = "" if stop_rule == "half" else "_untilall"
    name = "arena_%s_%s%s%s_%0.3i.pck" % (condition, arena_name, tag, rule, replication)
    return path.join(ARENA_FOLDER, name)


def exit_metrics(exit_steps, n_bats):
    """Mazar & Yovel style measures from {bat id: step at which it exited}."""
    m = dict.fromkeys(["exit_prob", "exit_steps_median", "exit_steps_q25", "exit_steps_q75",
                       "exit_steps_iqr", "exit_time_median_s", "half_exit_step",
                       "first_exit_step", "last_exit_step"], NAN)
    steps = numpy.sort(numpy.array(list(exit_steps.values()), dtype=float))
    m["exit_prob"] = len(steps) / n_bats
    if len(steps):
        q25, q50, q75 = numpy.quantile(steps, [0.25, 0.5, 0.75])
        m.update(exit_steps_median=float(q50), exit_steps_q25=float(q25),
                 exit_steps_q75=float(q75), exit_steps_iqr=float(q75 - q25),
                 exit_time_median_s=float(q50 * STEP_SECONDS),
                 first_exit_step=float(steps[0]), last_exit_step=float(steps[-1]))
        more_than_half = n_bats // 2 + 1    # active < n/2  <=>  exited > n/2
        if len(steps) >= more_than_half:
            m["half_exit_step"] = float(steps[more_than_half - 1])
    return m


def geometry_metrics(swarm, arena):
    """Horizontal wall distance and repeated-crossing check."""
    m = {"pct_wall13_xy": NAN, "wall_dist_mode_xy": NAN, "max_consecutive_crossings": 0}
    try:
        data = swarm.export_bat_data()
        data = data[data["simulation_step"] >= TRIM]
        if len(data):
            boundary = arena["edge_poly"].boundary
            dist = shapely.distance(boundary, shapely.points(data["x"].values, data["y"].values))
            m["pct_wall13_xy"] = float((dist < PROXIMITY).mean() * 100)
            m["wall_dist_mode_xy"] = kde_mode(dist)
    except Exception as error:
        print("    WARNING: could not compute horizontal wall distances: %r" % error)
    outside = numpy.array(swarm.outside_positions, dtype=float).reshape(-1, 4)
    longest = 0
    for bat_id in numpy.unique(outside[:, 0]):
        steps = numpy.sort(outside[outside[:, 0] == bat_id, 1])
        run = 1
        for gap in numpy.diff(steps):
            run = run + 1 if gap == 1 else 1
            longest = max(longest, run)
        longest = max(longest, 1)
    m["max_consecutive_crossings"] = longest
    return m


def run_one(arena_name, condition, n_bats, replication, max_steps, stop_rule="half",
            save=True):
    """One run. The loop is SCRIPT_Replicate_Paper.run_one with the arena from
    ExtraArenas, per-bat exit steps, and the optional 'all' stop rule."""
    if stop_rule not in STOP_RULES:
        raise ValueError("stop_rule must be one of %s" % (STOP_RULES,))
    seed = make_seed(arena_name, condition, n_bats, replication)
    random.seed(seed)
    numpy.random.seed(seed)

    arena = ExtraArenas.build_arena(arena_name)
    perched_proportion = {"perched": 0.25, "perched2": 0.5}.get(condition)

    nn_records = []          # (step, nn distance 3D, nn distance horizontal)
    number_of_active_bats = []
    exit_steps = {}          # bat id -> number of steps flown when it exited
    # Swarm.simulation_step prints one line per bat per step; silence it
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        swarm = Swarm.Swarm(n_bats, arena=arena, condition=condition, replication=replication)
        if perched_proportion is None:
            swarm.set_perched_bats(proportion=0.25)
        for step in range(max_steps):
            number_of_active_bats.append(len(swarm.active_bats))
            if stop_rule == "half" and len(swarm.active_bats) < n_bats / 2:
                break
            if len(swarm.active_bats) < 2:   # the acoustics need at least one other bat
                break
            if perched_proportion is not None:
                swarm.set_perched_bats(proportion=perched_proportion)
            swarm.simulation_step()
            swarm.remove_bats_in_end_region()
            for bat in swarm.inactive_bats:
                exit_steps.setdefault(bat.id, swarm.simulation_step_nr)
            positions = swarm.bat_positions
            if len(positions) >= 2:
                nn_records.append((step, nearest_neighbour(positions),
                                   nearest_neighbour(positions[:, :2])))

    steps_run = swarm.simulation_step_nr
    reached_exit = len(swarm.active_bats) < n_bats / 2
    metrics = compute_metrics(swarm, nn_records, steps_run, n_bats)
    metrics["reached_exit"] = bool(reached_exit)
    metrics.update(exit_metrics(exit_steps, n_bats))
    metrics.update(geometry_metrics(swarm, arena))

    result = {
        "number_of_bats": n_bats,
        "steps": steps_run,
        "swarm": copy.copy(swarm),
        "arena_name": arena_name,
        "arena": arena,
        "replication": replication,
        "number_of_active_bats": number_of_active_bats,
        "condition": condition,
        "nn_records": nn_records,
        "reached_exit": reached_exit,
        "exit_steps": exit_steps,
        "stop_rule": stop_rule,
        "max_steps": max_steps,
        "seed": seed,
        "metrics": metrics,
    }
    if save:
        SaveLoad.pickle_save(result_filename(arena_name, condition, n_bats, replication,
                                             stop_rule), result)
    return result


def run_task(task):
    """Worker entry point. Returns one CSV row; never raises."""
    arena_name, condition, n_bats, replication, max_steps, stop_rule = task
    row = {"arena": arena_name, "condition": condition, "number_of_bats": n_bats,
           "stop_rule": stop_rule, "max_steps": max_steps, "replication": replication,
           "seed": make_seed(arena_name, condition, n_bats, replication),
           "seconds": NAN, "error": ""}
    row.update(dict.fromkeys(ALL_METRIC_KEYS, NAN))
    t0 = time.time()
    try:
        result = run_one(arena_name, condition, n_bats, replication, max_steps, stop_rule)
        row.update({k: v for k, v in result["metrics"].items() if k in ALL_METRIC_KEYS})
    except Exception:
        traceback.print_exc()
        row["error"] = traceback.format_exc().strip().splitlines()[-1]
    row["seconds"] = round(time.time() - t0, 1)
    return row


def append_summary(row):
    os.makedirs(ARENA_FOLDER, exist_ok=True)
    is_new = not path.exists(SUMMARY_FILE)
    with open(SUMMARY_FILE, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ID_KEYS + ALL_METRIC_KEYS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


# --------------------------------------------------------------------------
# Dry run: arena geometry
# --------------------------------------------------------------------------
def describe_arenas(arena_names, n_bats):
    print("\nArena geometry (reflector spacing and start surface should match 'branched'):")
    print(ExtraArenas.STATS_HEADER + "  bats/m2")
    try:
        ref = ExtraArenas._reference_stats("branched")
        print(ExtraArenas.format_stats("branched (ref)", ref)
              + "  %.2f" % (n_bats / ref["start_surface_m2"]))
    except Exception as error:
        print("  branched reference not available: %r" % error)
    for name in arena_names:
        arena = ExtraArenas.build_arena(name)
        st = ExtraArenas.arena_stats(arena)
        print(ExtraArenas.format_stats(name, st) + "  %.2f" % (n_bats / st["start_surface_m2"]))
        if name == "roost":
            p = arena["params"]
            print("    roost (Mazar & Yovel 2025): corridor %.1f x %.1f m, turn %s %.1f m before "
                  "the exit, obstacle %.2f m wide %.2f m before the opening (%s)"
                  % (p["length"], p["width"], p["turn"], p["turn_before_exit"],
                     p["obstacle_width"], p["obstacle_distance"], p["obstacle_side"]))
        if arena["height_difference"]:
            print("    floor: %r (bats keep their fixed height; exit test is horizontal)"
                  % arena["floor_height"])


# --------------------------------------------------------------------------
# Summary next to the baselines
# --------------------------------------------------------------------------
REPORT = [
    # (column, label)
    ("exit_prob", "exit probability (exited / bats)"),
    ("exit_steps_median", "per-agent steps to exit, median"),
    ("exit_steps_iqr", "per-agent steps to exit, IQR"),
    ("half_exit_step", "steps until >50% exited"),
    ("steps_run", "steps simulated"),
    ("collision_events_all", "collision events (all steps)"),
    ("collision_events_after50", "collision events (after step 50)"),
    ("wall_crossings_all", "wall crossings (all steps)"),
    ("pct_wall13", "% steps < 13 cm from wall (3D)"),
    ("pct_wall13_xy", "% steps < 13 cm from wall (horizontal)"),
    ("pct_agent13", "% steps < 13 cm from bat"),
    ("nn_mode_3d", "bat-bat distance mode, 3D (m)"),
    ("nn_mode_xy", "bat-bat distance mode, horizontal (m)"),
    ("wall_dist_mode", "wall distance mode, 3D (m)"),
    ("wall_dist_mode_xy", "wall distance mode, horizontal (m)"),
    ("max_consecutive_crossings", "longest crossing streak of one bat"),
]


def _fmt(values):
    values = pandas.to_numeric(values, errors="coerce").dropna()
    if values.empty:
        return "-"
    return "%.3g [%.3g, %.3g]" % (values.median(), values.min(), values.max())


def _load_csv(file_name):
    df = pandas.read_csv(file_name)
    if "error" in df.columns:
        failed = df["error"].notna() & (df["error"].astype(str) != "")
        if failed.any():
            print("NOTE: %d failed runs in %s are excluded." % (failed.sum(), file_name))
            df = df[~failed]
    return df


def load_baselines():
    for candidate in BASELINE_SUMMARY_CANDIDATES:
        if path.exists(candidate):
            df = _load_csv(candidate)
            # comparable columns that the baseline script does not write
            df["exit_prob"] = df["exited_bats"] / df["number_of_bats"]
            df["half_exit_step"] = df["steps_run"].where(df["reached_exit"].astype(bool))
            return df, candidate
    return None, None


def summarize():
    if not path.exists(SUMMARY_FILE):
        print("No %s yet. Run the simulations first." % SUMMARY_FILE)
        return
    df = _load_csv(SUMMARY_FILE)
    keys = ["arena", "condition", "number_of_bats", "stop_rule", "replication"]
    df = df.drop_duplicates(subset=keys, keep="last")   # --overwrite appends new rows
    baselines, baseline_file = load_baselines()
    if baselines is None:
        print("No baseline_summary.csv found (looked in %s); showing the new arenas only."
              % ", ".join(BASELINE_SUMMARY_CANDIDATES))
    else:
        print("Baselines from %s" % baseline_file)

    rows = []
    for (arena, condition, n_bats, stop_rule), group in df.groupby(
            ["arena", "condition", "number_of_bats", "stop_rule"]):
        capped = int((group["steps_run"] >= group["max_steps"]).sum())
        print("\n=== arena=%s condition=%s bats=%d stop=%s  (%d runs, %d reached >50%% exit, "
              "%d hit the step cap) ===" % (arena, condition, n_bats, stop_rule, len(group),
                                           int(group["reached_exit"].astype(bool).sum()), capped))
        columns = [arena] + BASELINE_ARENAS
        print("  %-40s" % "metric (median [min, max])" + "".join("%-24s" % c for c in columns))
        for column, label in REPORT:
            cells = [_fmt(group[column]) if column in group.columns else "-"]
            for base_arena in BASELINE_ARENAS:
                cell = "-"
                if baselines is not None and column in baselines.columns:
                    selected = baselines[(baselines["arena"] == base_arena)
                                         & (baselines["condition"] == condition)
                                         & (baselines["number_of_bats"] == n_bats)]
                    cell = _fmt(selected[column]) if len(selected) else "-"
                cells.append(cell)
            print("  %-40s" % label + "".join("%-24s" % c for c in cells))
            for name, cell in zip(columns, cells):
                rows.append({"arena": arena, "condition": condition, "number_of_bats": n_bats,
                             "stop_rule": stop_rule, "metric": column, "compared_arena": name,
                             "median [min, max]": cell})
        if stop_rule == "all":
            print("  NOTE: stop rule 'all' runs longer than the baselines; run-level measures "
                  "(collisions, proximity, distances) cover more steps and are not like-for-like.")
    print("\nBaseline runs stop once >50% exited, so their exit probability is capped near 0.5.")
    print("Exit probability with --run-until-all is at most (n-1)/n: the last bat cannot fly alone.")
    out_file = path.join("tables", "arenas_comparison.csv")
    pandas.DataFrame(rows).to_csv(out_file, index=False)
    print("Saved %s" % out_file)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Swarm runs in the additional arenas.")
    parser.add_argument("--arenas", nargs="+", default=ExtraArenas.DEFAULT_ARENAS,
                        choices=sorted(ExtraArenas.ALL_ARENAS),
                        help="arenas to run (default: %s)" % " ".join(ExtraArenas.DEFAULT_ARENAS))
    parser.add_argument("--no-others", action="store_true",
                        help="also run the 'no_others' condition")
    parser.add_argument("--run-until-all", action="store_true",
                        help="do not stop when half the bats exited; run until all exited "
                             "(or one is left) or --max-steps")
    parser.add_argument("--replications", type=int, default=REPLICATIONS)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--workers", type=int, default=1,
                        help="number of runs to simulate in parallel (default 1)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the run plan and arena geometry, then exit")
    parser.add_argument("--smoke-test", action="store_true",
                        help="5 bats, 5 steps per arena and condition, nothing saved")
    parser.add_argument("--overwrite", action="store_true",
                        help="rerun runs whose result file already exists")
    parser.add_argument("--summarize", action="store_true",
                        help="compare finished runs with the baselines and exit")
    args = parser.parse_args()

    if args.summarize:
        summarize()
        return

    conditions = ["default"] + (["no_others"] if args.no_others else [])
    stop_rule = "all" if args.run_until_all else "half"
    n_bats = BASE_BATS
    arena_names = list(dict.fromkeys(args.arenas))
    total = len(arena_names) * len(conditions) * args.replications
    print("Plan: %d arenas x %d conditions x %d replications = %d runs, %d bats, max %d steps, "
          "stop rule '%s', %d worker(s)" % (len(arena_names), len(conditions), args.replications,
                                            total, n_bats, args.max_steps, stop_rule, args.workers))
    for arena_name in arena_names:
        for condition in conditions:
            print("  arena=%-14s condition=%-10s seeds %s"
                  % (arena_name, condition,
                     ", ".join(str(make_seed(arena_name, condition, n_bats, r))
                               for r in range(min(args.replications, 3)))
                     + (", ..." if args.replications > 3 else "")))
    if args.dry_run:
        describe_arenas(arena_names, n_bats)
        return

    if args.smoke_test:
        for arena_name in arena_names:
            for condition in conditions:
                result = run_one(arena_name, condition, 5, 0, 5, stop_rule, save=False)
                m = result["metrics"]
                print("OK: %s / %s  steps=%d exited=%d crossings=%d"
                      % (arena_name, condition, m["steps_run"], m["exited_bats"],
                         m["wall_crossings_all"]))
        print("Smoke test finished.")
        return

    os.makedirs(ARENA_FOLDER, exist_ok=True)
    tasks = []
    for arena_name in arena_names:
        for condition in conditions:
            for replication in range(args.replications):
                out_file = result_filename(arena_name, condition, n_bats, replication, stop_rule)
                if path.exists(out_file) and not args.overwrite:
                    continue
                tasks.append((arena_name, condition, n_bats, replication, args.max_steps,
                              stop_rule))
    print("\n%d runs to do, %d already finished.\n" % (len(tasks), total - len(tasks)))
    if not tasks:
        print("Nothing to run. Use --summarize to compare with the baselines.")
        return

    start = time.time()

    def handle(row, done):
        append_summary(row)
        status = "FAILED: " + row["error"] if row["error"] else (
            "steps=%d exit_prob=%.2f events=%d longest_crossing_streak=%d"
            % (row["steps_run"], row["exit_prob"], row["collision_events_all"],
               row["max_consecutive_crossings"]))
        print("[%d/%d] %s/%s/%dbats rep %d | %s | %.0f s (elapsed %.0f min)"
              % (done, len(tasks), row["arena"], row["condition"], row["number_of_bats"],
                 row["replication"], status, row["seconds"], (time.time() - start) / 60))
        if not row["error"] and stop_rule == "half" and not row["reached_exit"]:
            print("    WARNING: hit the step cap before half the bats exited; "
                  "consider raising --max-steps")

    if args.workers > 1:
        with multiprocessing.Pool(args.workers) as pool:
            for done, row in enumerate(pool.imap_unordered(run_task, tasks), start=1):
                handle(row, done)
    else:
        for done, task in enumerate(tasks, start=1):
            handle(run_task(task), done)

    print("\nFinished. Run 'python SCRIPT_Arenas.py --summarize' to compare with the baselines.")


if __name__ == "__main__":
    main()
