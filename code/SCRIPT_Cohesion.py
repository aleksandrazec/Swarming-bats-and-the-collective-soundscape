"""
SCRIPT_Cohesion.py  -  runs for the cohesion extension (library/Cohesion.py, see COHESION.md)

Run from code/. Every run goes through run_one() of SCRIPT_Replicate_Paper.py, so it uses the
same seed as the original-rule run with the same arena, condition, swarm size and replication:
same start positions, so each cohesion run has a paired original run.

    python SCRIPT_Cohesion.py --stage pilot --calibration results/cohesion_calibration.json --smoke-test
    python SCRIPT_Cohesion.py --stage pilot --workers 3 --calibration results/cohesion_calibration.json
    python SCRIPT_Cohesion.py --stage final --best fuzzy_cohesion_noguard --workers 3 \
                              --calibration results/cohesion_calibration.json
    python SCRIPT_Cohesion.py --stage open --best fuzzy_cohesion_noguard --workers 3 \
                              --calibration results/cohesion_calibration.json
    python SCRIPT_Cohesion.py --stage custom --arena branched --setting fuzzy_cohesion_noguard \
                              --replications 3 --workers 3 --calibration results/cohesion_calibration.json

Setting syntax: PRESET or PRESET:param=value,param=value (presets and parameters in
library/Cohesion.py), e.g. fuzzy_cohesion_noguard:adapt=true. 'none' = the original rule.
Without --calibration, fuzzy settings use the default edges in Cohesion.py (a warning is printed).

Stages
  pilot   widened arena, 3 seeds: the original rule, the main rule and one-switch variants
  final   branched arena, 15 seeds (the baseline seeds): the chosen rule, the authors' crisp rule
          and the chosen rule without attraction (repulsion only)
  open    open arena, 3 seeds, 200 steps: the original rule vs the chosen rule
  custom  the settings given with --setting (repeatable)
Results: results/<tag>_<condition>_<arena>_<rep>.pck and one row per run in results/cohesion_summary.csv.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
for _folder in ("results", "output", "tables"):
    os.makedirs(_folder, exist_ok=True)

import matplotlib as mpl
mpl.use("Agg")

import argparse
import json
import multiprocessing
import time
import traceback
from dataclasses import replace
from os import path

import pandas

import SCRIPT_Replicate_Paper as Replicate
from library import Cohesion
from library import CohesionMetrics
from library import PaperSettings

SUMMARY_FILE = "cohesion_summary.csv"
BASE_BATS = Replicate.BASE_BATS
BASE_SCALE = Replicate.BASE_SCALE

PILOT_SETTINGS = [
    "none",                                         # original steering: the paired baseline (same seeds)
    "fuzzy_cohesion_noguard",                       # main rule
    "fuzzy_repulsion_only:guard_full=None",         # switch: attraction off (same zones, no guard)
    "fuzzy_cohesion_noguard:k_att=0.25",            # switch: weaker attraction
    "fuzzy_cohesion_noguard:k_att=1.0",             # switch: stronger attraction
    "fuzzy_cohesion",                               # switch: wall guard on
    "fuzzy_cohesion_noguard:adapt=true",            # switch: adaptive attraction on
    "fuzzy_cohesion_noguard:side=graded",           # switch: graded side
    "crisp_authors",                                # reference: authors' crisp rule
]
PILOT_ARENA = "widened"
PILOT_REPLICATIONS = 3
OPEN_MAX_STEPS = 200

EDGE_KEYS = ("guard_full", "guard_end", "quiet_full", "comfort_low", "comfort_high", "loud_full",
             "ild_scale", "adapt_ref")


# --------------------------------------------------------------------------
# settings
# --------------------------------------------------------------------------
def load_calibration(file_name):
    """Edges proposed by SCRIPT_Cohesion_Calibrate.py (JSON). Empty dict if no file."""
    if not file_name:
        return {}
    with open(file_name) as f:
        data = json.load(f)
    return {k: v for k, v in data.get("proposed", data).items() if k in EDGE_KEYS}


def parse_setting(spec, calibration=None):
    """'none' -> None; 'preset' or 'preset:k=v,...' -> CohesionParams.
    Calibrated edges are applied to fuzzy rules first, explicit values win."""
    spec = spec.strip()
    if spec.lower() == "none":
        return None
    name, _, overrides = spec.partition(":")
    params = Cohesion.get_params(name)
    if params.rule == "fuzzy" and calibration:
        cal = dict(calibration)
        if params.guard_full is None:
            cal.pop("guard_full", None)
        params = replace(params, **cal)
    return replace(params, **Cohesion.parse_overrides(overrides))


def repulsion_only_of(params):
    """The control for a fuzzy setting: same zones and side, no attraction, no adaptation."""
    return replace(params, k_att=0.0, adapt=False)


def stage_plan(args, calibration):
    """List of (arena, setting label, CohesionParams or None, replications, max_steps)."""
    if args.stage == "pilot":
        reps = list(range(args.replications or PILOT_REPLICATIONS))
        return [(args.arena or PILOT_ARENA, s, parse_setting(s, calibration), reps, args.max_steps)
                for s in PILOT_SETTINGS]
    if args.stage in ("final", "open"):
        if not args.best:
            raise SystemExit("--stage %s needs --best SETTING (the winner of the pilot)" % args.stage)
        best = parse_setting(args.best, calibration)
    if args.stage == "final":
        reps = list(range(args.replications or Replicate.REPLICATIONS))
        arena = args.arena or "branched"
        plan = [(arena, args.best, best, reps, args.max_steps),
                (arena, "crisp_authors", Cohesion.PRESETS["crisp_authors"], reps, args.max_steps)]
        if best.rule == "fuzzy" and best.k_att > 0:
            plan.append((arena, "repulsion_only_of_best", repulsion_only_of(best), reps, args.max_steps))
        return plan
    if args.stage == "open":
        reps = list(range(args.replications or 3))
        steps = min(args.max_steps, OPEN_MAX_STEPS)
        plan = [("open", "none", None, reps, steps), ("open", args.best, best, reps, steps)]
        for extra in args.setting or []:  # optional further rules, e.g. the adaptive one
            plan.append(("open", extra, parse_setting(extra, calibration), reps, steps))
        return plan
    # custom
    reps = list(range(args.replications or 1))
    settings = args.setting or ["fuzzy_cohesion_noguard"]
    return [(args.arena or "widened", s, parse_setting(s, calibration), reps, args.max_steps) for s in settings]


# --------------------------------------------------------------------------
# running
# --------------------------------------------------------------------------
def run_task(task):
    """Worker: one run. Returns one CSV row and never raises."""
    arena, label, params, n_bats, replication, max_steps, condition = task
    row = {"arena": arena, "condition": condition, "number_of_bats": n_bats, "replication": replication,
           "setting": label, "cohesion": Cohesion.tag(params) or "none",
           "seed": Replicate.make_seed(arena, condition, n_bats, replication), "seconds": float("nan"),
           "error": ""}
    t0 = time.time()
    try:
        result = Replicate.run_one(arena, condition, n_bats, BASE_SCALE, replication, max_steps,
                                   save=True, cohesion=params)
        row.update(CohesionMetrics.run_metrics(result))
    except Exception:
        traceback.print_exc()
        row["error"] = traceback.format_exc().strip().splitlines()[-1]
    row["seconds"] = round(time.time() - t0, 1)
    return row


def append_summary(row):
    file_name = path.join(PaperSettings.results_folder, SUMMARY_FILE)
    frame = pandas.DataFrame([row])
    if path.exists(file_name):
        old = pandas.read_csv(file_name)
        frame = pandas.concat([old, frame], ignore_index=True)
    frame.to_csv(file_name, index=False)


# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=["pilot", "final", "open", "custom"], default="custom")
    parser.add_argument("--setting", action="append",
                        help="custom stage: a setting (repeatable); open stage: extra rules besides --best")
    parser.add_argument("--best", help="final/open stages: the chosen setting")
    parser.add_argument("--arena", help="override the stage's arena")
    parser.add_argument("--bats", type=int, default=BASE_BATS)
    parser.add_argument("--condition", default="default",
                        help="pulse condition (default, no_others, perched, perched2); the seed depends on it")
    parser.add_argument("--replications", type=int, help="number of seeds (replications 0..N-1)")
    parser.add_argument("--max-steps", type=int, default=Replicate.MAX_STEPS)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--calibration", help="JSON written by SCRIPT_Cohesion_Calibrate.py")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--smoke-test", action="store_true", help="5 bats, 3 steps per setting, nothing saved")
    args = parser.parse_args()

    calibration = load_calibration(args.calibration)
    if args.stage in ("pilot", "final", "open") and not calibration:
        print("WARNING: no --calibration file; fuzzy settings use the default edges in Cohesion.py")

    plan = stage_plan(args, calibration)
    if args.smoke_test:
        for arena, label, params, reps, steps in plan:
            result = Replicate.run_one(arena, args.condition, 5, BASE_SCALE, 0, 3, save=False, cohesion=params)
            log = result["swarm"].export_bat_data()
            fields = [c for c in log.columns if c.startswith("coh_")]
            print("OK %-9s %-34s %-60s %d coh_ fields" % (arena, label, result["cohesion"] or "none", len(fields)))
        print("Smoke test finished.")
        return

    tasks = []
    for arena, label, params, reps, steps in plan:
        for replication in reps:
            out = Replicate.result_filename(arena, args.condition, args.bats, replication, Cohesion.tag(params))
            if path.exists(out) and not args.overwrite:
                continue
            tasks.append((arena, label, params, args.bats, replication, steps, args.condition))
    print("%d runs to do (%d workers)" % (len(tasks), args.workers))
    start = time.time()

    def handle(row, done):
        append_summary(row)
        status = "FAILED: " + row["error"] if row["error"] else "steps=%s events=%s nn_mode=%.3f" % (
            row.get("steps_run"), row.get("collision_events_all"), row.get("nn_mode_3d", float("nan")))
        print("[%d/%d] %s %s rep %d | %s | %.0f s (elapsed %.0f min)" % (
            done, len(tasks), row["arena"], row["setting"], row["replication"], status, row["seconds"],
            (time.time() - start) / 60))

    if args.workers > 1:
        with multiprocessing.Pool(args.workers) as pool:
            for done, row in enumerate(pool.imap_unordered(run_task, tasks), start=1):
                handle(row, done)
    else:
        for done, task in enumerate(tasks, start=1):
            handle(run_task(task), done)
    print("Finished. Next: python SCRIPT_Cohesion_Analysis.py")


if __name__ == "__main__":
    main()
