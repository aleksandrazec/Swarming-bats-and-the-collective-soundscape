"""
SCRIPT_Combined.py  -  one driver for all four versions of the model (see COMBINED.md)

  mode       model                                                         steers
  original   Swarm.Swarm                                                   left/right, away
  vertical   VerticalSwarm.VerticalSwarm (floor/ceiling echoes on)         + up/down, away
  cohesion   Swarm.Swarm(cohesion=...)                                     left/right, toward or away
  combined   CombinedSwarm.CombinedSwarm (vertical + cohesion)             both axes, toward or away

Run from code/:
    python SCRIPT_Combined.py --dry-run                              # what would run, nothing simulated
    python SCRIPT_Combined.py --verify                               # quick checks with 5 bats
    python SCRIPT_Combined.py --modes combined --replications 1      # one mode, one run
    python SCRIPT_Combined.py --workers 4                            # all four, branched, 3 replications
    python SCRIPT_Combined.py --modes vertical combined --arenas sloped --workers 4
    python SCRIPT_Combined.py --summarize                            # medians + differences from original

Seeds: every mode uses SCRIPT_Replicate_Paper.make_seed(arena, condition, bats, replication), so
replication r starts from the same positions in all four modes and runs can be compared in pairs.

Original and cohesion runs go through SCRIPT_Replicate_Paper.run_one and keep its file names
(results/base_*.pck, results/coh-*.pck): runs you already have are reused. They exist only in the
original arenas. Vertical and combined runs are saved in results/combined/ and also work in the
arenas of library/ExtraArenas.py. (The runs in results/vertical/ used other seeds and are not used.)

Cohesion zone edges: 'cohesion' uses results/cohesion_calibration.json. 'combined' uses
results/combined_calibration.json: the same distances, converted to loudness in vertical runs,
because floor/ceiling echoes make everything louder. --edges frozen uses the first file for both.
"""
import os

import SCRIPT_Replicate_Paper as base     # sets thread env vars, creates folders, Agg backend
import SCRIPT_Cohesion as cohesion_script
import SCRIPT_Vertical as vertical_script

import argparse
import contextlib
import copy
import multiprocessing
import random
import time
import traceback
import warnings
from os import path

import numpy
import pandas

from library import Cohesion
from library import CohesionMetrics
from library import CombinedSwarm
from library import PaperSettings
from library import Swarm
from library import VerticalSwarm
from pyBat import SaveLoad

MODES = ("original", "vertical", "cohesion", "combined")
CONDITION = "default"
SETTING = "fuzzy_cohesion_noguard"        # main rule of COHESION.md
REPLICATIONS = 3
FOLDER = path.join(PaperSettings.results_folder, "combined")
SUMMARY_FILE = path.join(FOLDER, "combined_summary.csv")
FROZEN_EDGES = path.join(PaperSettings.results_folder, "cohesion_calibration.json")
REFIT_EDGES = path.join(PaperSettings.results_folder, "combined_calibration.json")
KEYS = ["arena", "mode", "cohesion", "number_of_bats", "max_steps", "replication"]

REPORT = ["steps_run", "reached_exit", "collision_events_all", "floor_events_all", "ceiling_events_all",
          "nn_mode_3d", "nn_mode_xy", "nn_median_3d", "pct_agent13", "pct_wall13", "speed_mean",
          "level_q50", "frac_zone_quiet", "frac_zone_comfortable", "frac_zone_loud", "h_mean", "h_sd"]


# --------------------------------------------------------------------------
# What to run
# --------------------------------------------------------------------------
def cohesion_params(mode, setting, edges):
    """CohesionParams for the modes with cohesion, None for the others."""
    if mode not in ("cohesion", "combined"):
        return None
    file_name = REFIT_EDGES if (mode == "combined" and edges == "refit") else FROZEN_EDGES
    if not path.exists(file_name):
        raise SystemExit("Missing %s; COMBINED.md shows the command that creates it." % file_name)
    params = cohesion_script.parse_setting(setting, cohesion_script.load_calibration(file_name))
    if params is None:
        raise SystemExit("--setting none switches cohesion off; use --modes original or vertical instead.")
    return params


def result_filename(mode, arena, n_bats, replication, params):
    if mode in ("original", "cohesion"):
        return base.result_filename(arena, CONDITION, n_bats, replication, Cohesion.tag(params))
    parts = [mode] + ([Cohesion.tag(params)] if params else []) + [arena]
    if n_bats != base.BASE_BATS:
        parts.append("%dbats" % n_bats)
    return path.join(FOLDER, "%s_%0.3i.pck" % ("_".join(parts), replication))


def make_swarm(mode, n_bats, arena, replication=None, params=None):
    options = dict(condition=CONDITION, replication=replication)
    if mode == "vertical":
        return VerticalSwarm.VerticalSwarm(n_bats, arena=arena, **options)
    if mode == "combined":
        return CombinedSwarm.CombinedSwarm(n_bats, arena=arena, cohesion=params, **options)
    return Swarm.Swarm(n_bats, arena=arena, cohesion=params, **options)


# --------------------------------------------------------------------------
# One run
# --------------------------------------------------------------------------
@contextlib.contextmanager
def quiet():
    """simulation_step prints one line per bat and step."""
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def seed_all(arena, n_bats, replication):
    seed = base.make_seed(arena, CONDITION, n_bats, replication)
    random.seed(seed)
    numpy.random.seed(seed)
    return seed


def run_vertical(mode, arena_name, n_bats, replication, max_steps, params, save):
    """Vertical and combined runs: the loop of SCRIPT_Vertical.run_one with the shared seed."""
    seed = seed_all(arena_name, n_bats, replication)
    arena = vertical_script.build_arena(arena_name)
    exit_3d = vertical_script.is_sloped(arena)
    nn_records, active, exit_steps = [], [], {}
    with quiet():
        swarm = make_swarm(mode, n_bats, arena, replication, params)
        swarm.set_perched_bats(proportion=0.25)
        for step in range(max_steps):
            active.append(len(swarm.active_bats))
            if len(swarm.active_bats) < max(n_bats / 2, 2):
                break
            swarm.simulation_step()
            if exit_3d:
                swarm.remove_bats_in_end_region_3d()
            else:
                swarm.remove_bats_in_end_region()
            for bat in swarm.inactive_bats:
                exit_steps.setdefault(bat.id, swarm.simulation_step_nr)
            positions = swarm.bat_positions
            if len(positions) >= 2:
                nn_records.append((step, base.nearest_neighbour(positions),
                                   base.nearest_neighbour(positions[:, :2])))
    config = vertical_script.make_config(arena_name, True, True)
    result = {
        "mode": mode, "number_of_bats": n_bats, "steps": swarm.simulation_step_nr,
        "swarm": copy.copy(swarm), "arena_name": arena_name, "arena": arena,
        "replication": replication, "number_of_active_bats": active, "condition": CONDITION,
        "nn_records": nn_records, "exit_steps": exit_steps, "max_steps": max_steps, "seed": seed,
        "reached_exit": len(swarm.active_bats) < n_bats / 2, "exit_test": "3d" if exit_3d else "2d",
        "config": config._asdict(), "cohesion": Cohesion.tag(params),
        "cohesion_params": Cohesion.as_dict(params),
        "parameters": {k: getattr(VerticalSwarm, k) for k in dir(VerticalSwarm) if k.isupper()},
    }
    with quiet():
        result["metrics"] = vertical_script.all_metrics(swarm, config, arena, nn_records, exit_steps,
                                                        active, n_bats)
    if save:
        os.makedirs(FOLDER, exist_ok=True)
        SaveLoad.pickle_save(result_filename(mode, arena_name, n_bats, replication, params), result)
    return result


def run_one(mode, arena, n_bats, replication, max_steps, params=None, save=True):
    if mode in ("original", "cohesion"):
        return base.run_one(arena, CONDITION, n_bats, base.BASE_SCALE, replication, max_steps,
                            save=save, cohesion=params)
    return run_vertical(mode, arena, n_bats, replication, max_steps, params, save)


def run_task(task):
    """Worker: run or load one run and return its CSV row. Never raises."""
    mode, arena, n_bats, replication, max_steps, params, overwrite = task
    row = {"arena": arena, "mode": mode, "cohesion": Cohesion.tag(params) or "none",
           "number_of_bats": n_bats, "max_steps": max_steps, "replication": replication,
           "seed": base.make_seed(arena, CONDITION, n_bats, replication), "reused": False,
           "seconds": numpy.nan, "error": ""}
    start = time.time()
    try:
        file_name = result_filename(mode, arena, n_bats, replication, params)
        result = None
        if path.exists(file_name) and not overwrite:
            result = SaveLoad.pickle_load(file_name)
            if result["max_steps"] != max_steps:
                raise RuntimeError("%s was run with --max-steps %s; use that value or --overwrite"
                                   % (file_name, result["max_steps"]))
            row["reused"] = True
        if result is None:
            result = run_one(mode, arena, n_bats, replication, max_steps, params)
        # the measures of both extensions; those that do not apply to a mode stay empty
        row.update(CohesionMetrics.run_metrics(result))
        row.update(result["metrics"])
    except Exception:
        traceback.print_exc()
        row["error"] = traceback.format_exc().strip().splitlines()[-1]
    row["seconds"] = round(time.time() - start, 1)
    return row


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------
def read_summary():
    if not path.exists(SUMMARY_FILE):
        return pandas.DataFrame(columns=KEYS)
    # keep_default_na would turn the text 'none' of newer pandas versions into NaN
    return pandas.read_csv(SUMMARY_FILE, keep_default_na=False, na_values=[""])


def store_row(row):
    """Adds the row; replaces an earlier row of the same run."""
    os.makedirs(FOLDER, exist_ok=True)
    old = read_summary()
    if len(old):
        same = numpy.logical_and.reduce([old[k].astype(str) == str(row[k]) for k in KEYS])
        old = old[~same]
    new = pandas.DataFrame([row])
    frame = pandas.concat([old, new], ignore_index=True) if len(old) else new
    frame.to_csv(SUMMARY_FILE, index=False)


def summarize():
    data = read_summary()
    if "error" in data:
        data = data[data["error"].isna()]
    if not len(data):
        print("No runs in %s yet." % SUMMARY_FILE)
        return
    columns = [c for c in REPORT if c in data]
    data[columns] = data[columns].replace({"True": 1, "False": 0}).astype(float)
    for (arena, bats, steps), group in data.groupby(["arena", "number_of_bats", "max_steps"]):
        print("\n%s, %d bats, at most %d steps" % (arena, bats, steps))
        versions = [(m, tag) for m in MODES for tag in sorted(group.loc[group["mode"] == m, "cohesion"].unique())]
        runs = {v: group[(group["mode"] == v[0]) & (group["cohesion"] == v[1])].set_index("replication")[columns]
                for v in versions}
        names = {v: "%s%s" % (v[0], "" if v[1] == "none" else " [%s]" % v[1]) for v in versions}
        with pandas.option_context("display.width", 250, "display.max_columns", None, "display.max_colwidth", None):
            table = pandas.DataFrame({i: runs[v].median() for i, v in enumerate(versions)})
            for i, v in enumerate(versions):
                print("  %d = %s, %d runs" % (i, names[v], len(runs[v])))
            print("Medians:\n%s" % table.round(3).to_string())
            for reference in versions:
                if reference[0] != "original":
                    continue
                paired = {}
                for i, v in enumerate(versions):
                    shared = runs[v].index.intersection(runs[reference].index)
                    if v != reference and len(shared):
                        paired["%d (n=%d)" % (i, len(shared))] = (
                            runs[v].loc[shared] - runs[reference].loc[shared]).median()
                if paired:
                    print("Median paired difference from original (same start positions):\n%s"
                          % pandas.DataFrame(paired).round(3).to_string())


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------
def positions_after(swarm_function, steps, n_bats=5):
    """Positions, flight-path angles and start positions of a short branched run."""
    seed_all("branched", n_bats, 0)
    arena = vertical_script.build_arena("branched")
    with quiet():
        swarm = swarm_function(arena, n_bats)
        start = swarm.bat_positions.copy()
        swarm.set_perched_bats(proportion=0.25)
        for _ in range(steps):
            swarm.simulation_step()
    return start, swarm.bat_positions.copy(), swarm


def track(cohesion):
    """Positions and flight-path angles after 12 steps; cohesion='VerticalSwarm' runs that class."""
    def build(arena, n):
        if cohesion == "VerticalSwarm":
            return VerticalSwarm.VerticalSwarm(n, arena=arena)
        return CombinedSwarm.CombinedSwarm(n, arena=arena, cohesion=cohesion)
    _, positions, swarm = positions_after(build, 12)
    return numpy.column_stack((positions, [bat.gamma for bat in swarm.active_bats]))


def compare_tracks(tracks):
    """Cohesion off, or the 'baseline' rule (always away), must give VerticalSwarm exactly."""
    results = []
    for cohesion in (None, "baseline"):
        a, b = tracks["VerticalSwarm"], tracks[cohesion]
        good = isinstance(a, numpy.ndarray) and isinstance(b, numpy.ndarray) and numpy.array_equal(a, b)
        detail = "identical positions and angles" if good else "%s\n%s" % (a, b)
        results.append(("cohesion=%r equals VerticalSwarm (12 steps)" % cohesion, good, detail))
    return results


def check_same_start():
    starts = {}
    for mode in MODES:
        params = cohesion_params(mode, SETTING, "refit")
        starts[mode] = positions_after(lambda ar, n: make_swarm(mode, n, ar, params=params), 0, n_bats=25)[0]
    same = all(numpy.array_equal(starts["original"], s) for s in starts.values())
    return [("all four modes start from the same 25 positions", same, "")]


def check_rule():
    """One bat, given loudness and cues: does it turn and climb the right way, by the right amount?"""
    params = cohesion_params("combined", SETTING, "refit")
    _, _, swarm = positions_after(lambda ar, n: CombinedSwarm.CombinedSwarm(n, arena=ar, cohesion=params), 0)
    plain = VerticalSwarm.VerticalSwarm.vertical_motion
    bat = swarm.active_bats[0]
    speed = 9.0
    position, heading = numpy.array(bat.position), bat.heading

    def move(level, ild, cue, gamma=0.0, rule=True):
        bat.goto(x=position[0], y=position[1], z=position[2], yaw=heading, pitch=-gamma, roll=0, update_log=False)
        bat.heading, bat.gamma = heading, gamma
        swarm.ear_levels = (level, ild)
        away = CombinedSwarm.Holderied.turning_rate(speed) * numpy.sign(ild)
        log = swarm.vertical_motion(bat, away, speed, cue) if rule else plain(swarm, bat, away, speed, cue)
        turn = (bat.heading - heading + 180) % 360 - 180
        return turn, bat.gamma - gamma, log

    quiet_level, loud_level = params.quiet_full - 100, params.loud_full + 100
    middle = (params.comfort_low + params.comfort_high) / 2
    full_turn, full_climb, _ = move(loud_level, 50, 1, rule=False)
    level_out = move(middle, 0, 0, gamma=20, rule=False)[1]
    checks = []

    turn, climb, _ = move(loud_level, 50, 1)
    checks.append(("loud: same turn and climb as VerticalSwarm", numpy.allclose([turn, climb], [full_turn, full_climb]),
                   "turn %.2f, climb %.2f deg" % (turn, climb)))
    turn, climb, log = move(quiet_level, 50, 1)
    checks.append(("quiet: turns toward the louder ear at strength k", numpy.isclose(turn, -params.k_att * full_turn),
                   "turn %.2f deg" % turn))
    checks.append(("quiet: dives toward a louder lower half", climb < 0 and log["coh_v"] == -params.k_att,
                   "gamma %.2f deg" % climb))
    checks.append(("quiet: climbs toward a louder upper half", move(quiet_level, 50, -1)[1] > 0, ""))
    turn, climb, _ = move(middle, 50, 1, gamma=20)
    checks.append(("comfortable: straight on and levelling out", numpy.allclose([turn, climb], [0, level_out]),
                   "turn %.2f, gamma %.2f deg from 20" % (turn, climb)))
    grid = numpy.arange(params.quiet_full - 20, params.loud_full + 20, 0.5)
    jumps = numpy.abs(numpy.diff([move(lv, 50, 1, gamma=20)[1] for lv in grid]))
    checks.append(("no jumps in the climb between zones", jumps.max() < 0.2, "largest step %.3f deg" % jumps.max()))
    return checks


def check_short_runs(mode):
    """Every mode runs through run_one; the logs contain the right columns."""
    params = cohesion_params(mode, SETTING, "refit")
    result = run_one(mode, "branched", 5, 0, 3, params, save=False)
    log = result["swarm"].export_bat_data()
    ok = ("coh_u" in log) == (params is not None) and ("gamma" in log) == (mode in ("vertical", "combined"))
    ok = ok and ("coh_v" in log) == (mode == "combined") and result["steps"] == 3
    return [("%s runs through run_one" % mode, ok, "")]


def _call(job):
    function, arguments = job
    try:
        return function(*arguments)
    except Exception:
        return [("%s%s" % (function.__name__, arguments), False, traceback.format_exc())]


def verify(workers):
    versions = ["VerticalSwarm", None, "baseline"]
    jobs = [(track, (v,)) for v in versions]      # the slow ones first
    jobs += [(check_short_runs, (m,)) for m in MODES] + [(check_same_start, ()), (check_rule, ())]
    with multiprocessing.Pool(workers) as pool:
        parts = pool.map(_call, jobs, chunksize=1)
    results = compare_tracks(dict(zip(versions, parts)))
    results += [r for part in parts[len(versions):] for r in part]
    for name, good, detail in results:
        print("%s  %s%s" % ("OK    " if good else "FAILED", name, "  (%s)" % detail if detail else ""))
    failed = sum(not good for _, good, _ in results)
    print("%d of %d checks passed." % (len(results) - failed, len(results)))
    return failed == 0


# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--arenas", nargs="+", default=["branched"])
    p.add_argument("--replications", type=int, default=REPLICATIONS, help="replications 0..N-1 (default 3)")
    p.add_argument("--bats", type=int, default=base.BASE_BATS)
    p.add_argument("--max-steps", type=int, default=base.MAX_STEPS)
    p.add_argument("--setting", default=SETTING, help="cohesion setting, PRESET or PRESET:param=value,... (COHESION.md)")
    p.add_argument("--edges", choices=["refit", "frozen"], default="refit", help="zone edges of the combined mode")
    p.add_argument("--workers", type=int, default=1, help="25-bat runs: at most 4 with 10 GB of memory")
    p.add_argument("--overwrite", action="store_true", help="rerun and replace saved runs of the chosen modes")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()

    if args.summarize:
        return summarize()
    if args.verify:
        raise SystemExit(0 if verify(max(args.workers, 4)) else 1)

    known = set(vertical_script.ORIGINAL_ARENAS) | set(vertical_script.ExtraArenas.ALL_ARENAS)
    tasks = []
    for arena in args.arenas:
        if arena not in known:
            raise SystemExit("Unknown arena %r; choose from %s" % (arena, ", ".join(sorted(known))))
        fixed_height = [m for m in args.modes if m in ("original", "cohesion")]
        if fixed_height and arena not in vertical_script.ORIGINAL_ARENAS:
            raise SystemExit("%s: only --modes vertical combined work in this arena here (original-rule runs "
                             "at fixed height: SCRIPT_Arenas.py)" % arena)
        for replication in range(args.replications):
            for mode in args.modes:
                tasks.append((mode, arena, args.bats, replication, args.max_steps,
                              cohesion_params(mode, args.setting, args.edges), args.overwrite))

    new = 0
    for mode, arena, bats, replication, _, params, overwrite in tasks:
        file_name = result_filename(mode, arena, bats, replication, params)
        reuse = path.exists(file_name) and not overwrite
        new += not reuse
        print("%-7s %-9s %-9s rep %d  %s" % ("reuse" if reuse else "run", mode, arena, replication, file_name))
    print("%d runs to simulate, %d to reuse (%d workers)" % (new, len(tasks) - new, args.workers))
    if args.dry_run:
        return

    start = time.time()
    failed = 0
    with multiprocessing.Pool(args.workers, maxtasksperchild=1) as pool:   # a fresh process frees the memory
        for done, row in enumerate(pool.imap_unordered(run_task, tasks, chunksize=1), start=1):
            store_row(row)
            failed += bool(row["error"])
            status = "FAILED: " + row["error"] if row["error"] else "steps=%s wall events=%s nn_mode=%.2f m" % (
                row["steps_run"], row["collision_events_all"], row["nn_mode_3d"])
            print("[%d/%d] %s %s rep %d | %s | %.0f s%s (elapsed %.0f min)" % (
                done, len(tasks), row["mode"], row["arena"], row["replication"], status, row["seconds"],
                ", reused" if row["reused"] else "", (time.time() - start) / 60), flush=True)
    print("Finished, %d failed. Next: python SCRIPT_Combined.py --summarize" % failed)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
