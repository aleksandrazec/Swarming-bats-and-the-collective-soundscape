"""
SCRIPT_Fast_Check.py - is the fast version (library/FastSwarm.py) exactly the original?

Run from code/:
    python SCRIPT_Fast_Check.py                            # short runs, original against fast (about 2 minutes)
    python SCRIPT_Fast_Check.py --saved branched 0         # repeat a complete run of results/vertical/ (15-30 minutes)
    python SCRIPT_Fast_Check.py --saved branched 0 --steps 5   # only its first steps
    python SCRIPT_Fast_Check.py --record                   # write fast_reference.json on this machine
    python SCRIPT_Fast_Check.py --machine                  # compare this machine with fast_reference.json

The short runs put some bats just before a wall, the floor, the ceiling and the exit, so that all of
these happen. Compared exactly: every log column, positions, stored pulse tables, crossings, exits and
the state of both random generators. Nothing is written to results/.

CASES names some arenas; any that no longer exist are skipped. If an arena was changed, --machine and --saved
say so instead of reporting a false difference. After changing arenas: delete fast_reference.json, --record.
"""
import SCRIPT_Combined as combined      # first: sets the BLAS threads before numpy is loaded
import SCRIPT_Final as final

import argparse
import json
import multiprocessing
import random
import time
from os import path

import numpy

from library import FastSwarm
from pyBat import SaveLoad

vertical_script = combined.vertical_script
REFERENCE = "fast_reference.json"
CASES = [("combined", "branched"), ("combined", "sloped_curved"), ("combined", "widened"), ("combined", "urban_pillars"),
         ("vertical", "curved"), ("original", "branched"), ("cohesion", "curved")]
CASES = [(mode, arena) for mode, arena in CASES if arena in final.known_arenas()]
N_BATS = 10
STEPS = 3


def remove_exited(swarm, arena):
    if vertical_script.is_sloped(arena) and hasattr(swarm, "floor"):
        swarm.remove_bats_in_end_region_3d()
    else:
        swarm.remove_bats_in_end_region()


def place_bats(swarm, arena):
    """Bats 0-1 just inside a wall facing it, 2 at the floor, 3 at the ceiling, 4 at the exit."""
    bats = swarm.active_bats
    centre = arena["center_points"][:, :2]
    for bat, k in zip(bats[:2], (len(arena["edge_points"]) // 3, len(arena["edge_points"]) // 2)):
        wall = arena["edge_points"][k, :2]
        inward = centre[numpy.argmin(numpy.hypot(*(centre - wall).T))] - wall
        inward = inward / numpy.linalg.norm(inward)
        x, y = wall + 0.1 * inward
        bat.goto(x=x, y=y, yaw=float(numpy.degrees(numpy.arctan2(-inward[1], -inward[0]))), update_log=False)
    x, y = arena["end_region"][len(arena["end_region"]) // 2, :2]
    if hasattr(swarm, "floor"):
        for bat, side in ((bats[2], -1), (bats[3], 1)):
            low, high = swarm.bounds(bat.x, bat.y)
            bat.gamma = 40.0 * side
            bat.goto(z=low + 0.02 if side < 0 else high - 0.02, pitch=-bat.gamma, update_log=False)
        bats[4].goto(x=x, y=y, z=sum(swarm.bounds(x, y)) / 2, update_log=False)
        for bat in bats:
            bat.heading = float(bat.body_abs.yaw)
    else:
        bats[4].goto(x=x, y=y, update_log=False)


def short_run(mode, arena_name, fast):
    FastSwarm.enable() if fast else FastSwarm.disable()
    combined.seed_all(arena_name, N_BATS, 0)
    arena = final.build_arena(arena_name)
    params = combined.cohesion_params(mode, combined.SETTING, "refit")
    with combined.quiet():
        swarm = combined.make_swarm(mode, N_BATS, arena, 0, params)
        swarm.set_perched_bats(proportion=0.25)
        place_bats(swarm, arena)
        start = time.time()
        for _ in range(STEPS):
            swarm.simulation_step()
            remove_exited(swarm, arena)
        seconds = time.time() - start
    FastSwarm.disable()
    return swarm, seconds


def logs(swarm):
    return {str(b.id): {k: [numpy.asarray(v).item() for v in values] for k, values in b.logger.data.items()}
            for b in sorted(swarm.all_bats, key=lambda b: b.id)}


def everything(swarm):
    """All results as exact text: repr of a float is exact, and NaN equals NaN."""
    state = numpy.random.get_state()
    return {"logs": repr(logs(swarm)), "positions": repr(swarm.bat_positions.tolist()),
            "wall crossings": repr(swarm.outside_positions),
            "floor/ceiling": repr([getattr(swarm, "floor_positions", 0), getattr(swarm, "ceiling_positions", 0)]),
            "exited": repr([b.id for b in swarm.inactive_bats]),
            "random": repr((random.getstate(), state[1].tolist(), state[2:])),
            "arena": repr([swarm.edge_points.tolist(), swarm.center_points.tolist()]),
            "pulses": repr([[t.columns.tolist()] + [t[c].values.tolist() for c in t] for t in swarm.all_pulse_data])}


def compare_case(case):
    old, t_old = short_run(*case, fast=False)
    a = everything(old)
    new, t_new = short_run(*case, fast=True)
    b = everything(new)
    different = [k for k in a if a[k] != b[k]]
    events = "wall %d, floor %d, ceiling %d, exits %d" % (
        len(old.outside_positions), len(getattr(old, "floor_positions", [])),
        len(getattr(old, "ceiling_positions", [])), len(old.inactive_bats))
    return "%s %s" % case, different, events, t_old / t_new


def check_short(workers):
    failed = 0
    with multiprocessing.Pool(workers) as pool:
        for name, different, events, gain in pool.imap(compare_case, CASES, chunksize=1):
            failed += bool(different)
            print("%s  %-24s %s; %.1fx faster%s" % ("FAILED" if different else "OK    ", name, events, gain,
                  "; DIFFERENT: " + ", ".join(different) if different else ""), flush=True)
    print("%d of %d identical." % (len(CASES) - failed, len(CASES)))
    return not failed


def check_saved(arena_name, replication, steps):
    """Repeats a run made by SCRIPT_Vertical.py (v1_fc1) with its seed; compares its log."""
    file_name = path.join("results", "vertical", "vertical_%s_v1_fc1_%0.3i.pck" % (arena_name, replication))
    saved = SaveLoad.pickle_load(file_name)
    seed, bats, swarm = saved["seed"], saved["number_of_bats"], saved["swarm"]
    steps = min(steps or saved["steps"], saved["steps"])
    old = {"log": swarm.export_bat_data(), "wall": swarm.outside_positions, "floor": swarm.floor_positions,
           "ceiling": swarm.ceiling_positions, "exits": saved["exit_steps"]}
    old_version = final.arena_version(saved["arena"])
    del saved, swarm
    config = vertical_script.make_config(arena_name, True, True)
    FastSwarm.enable()
    random.seed(seed)
    numpy.random.seed(seed)
    arena = final.build_arena(arena_name)
    if final.arena_version(arena) != old_version:
        print("Cannot compare: arena %s was changed after this run was saved." % arena_name)
        return False
    exits = {}
    start = time.time()
    with combined.quiet():
        swarm = vertical_script.make_swarm(config, bats, arena, replication)
        swarm.set_perched_bats(proportion=0.25)
        for _ in range(steps):
            swarm.simulation_step()
            swarm.all_pulse_data = []
            remove_exited(swarm, arena)
            for bat in swarm.inactive_bats:
                exits.setdefault(bat.id, swarm.simulation_step_nr)
    seconds = time.time() - start
    new = {"log": swarm.export_bat_data(), "wall": swarm.outside_positions, "floor": swarm.floor_positions,
           "ceiling": swarm.ceiling_positions, "exits": exits}
    a = old["log"][old["log"].simulation_step < steps].reset_index(drop=True)
    b = new["log"].reset_index(drop=True)

    def values(column):     # a column of whole numbers may be int in a short run and float in a long one
        return column.astype(float) if column.dtype.kind in "ifb" else column
    different = ["rows %d/%d" % (len(a), len(b))] if len(a) != len(b) else [
        c for c in a if c not in b or not values(a[c]).equals(values(b[c]))]
    for key in ("wall", "floor", "ceiling"):
        if repr([[float(v) for v in e] for e in old[key] if e[1] < steps]) != repr([[float(v) for v in e] for e in new[key]]):
            different.append(key + " crossings")
    if {k: v for k, v in old["exits"].items() if v <= steps} != exits:
        different.append("exit steps")
    print("%s  %s rep %d: %d steps, %d rows, %d columns; wall %d, floor %d, ceiling %d, exits %d; %.1f s per step%s" % (
        "FAILED" if different else "OK    ", arena_name, replication, steps, len(a), len(a.columns), len(new["wall"]),
        len(new["floor"]), len(new["ceiling"]), len(exits), seconds / steps,
        "; DIFFERENT: " + ", ".join(different) if different else ""), flush=True)
    return not different


def machine_case(case):
    swarm, _ = short_run(*case, fast=True)
    return "%s %s" % case, logs(swarm)


def machine_data(workers):
    with multiprocessing.Pool(workers) as pool:
        runs = dict(pool.map(machine_case, [c for c in CASES if c[0] == "combined"], chunksize=1))
    return {"arena versions": final.current_versions(sorted({a for m, a in CASES if m == "combined"})), "runs": runs}


def check_machine(workers):
    with open(REFERENCE) as f:
        reference = json.load(f)
    # through json, so both sides have the same types; floats are stored exactly
    here = json.loads(json.dumps(machine_data(workers)))
    same = True
    for name in reference["runs"]:
        arena = name.split()[1]
        if reference["arena versions"][arena] != here["arena versions"].get(arena):
            print("SKIPPED %s: this arena was changed or removed since the reference was recorded" % name)
            continue
        a, b = reference["runs"][name], here["runs"][name]
        if repr(a) == repr(b):
            print("OK      %s: identical to the reference machine" % name)
            continue
        same = False
        largest = 0.0
        for bat in a:
            for axis in "xyz":
                p, q = a[bat][axis], b.get(bat, {}).get(axis, [])
                largest = max([largest] + [abs(i - j) for i, j in zip(p, q)])
        print("DIFFERS %s: largest position difference %.1e m after %d steps" % (name, largest, STEPS))
    if not same:
        print("Not an error in the fast version: machines or library versions differ in the last digits.\n"
              "Make all runs that are compared with each other on one machine.")
    return same


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--saved", nargs=2, metavar=("ARENA", "REPLICATION"))
    p.add_argument("--steps", type=int, default=0, help="with --saved: only the first steps")
    p.add_argument("--record", action="store_true")
    p.add_argument("--machine", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.record:
        if path.exists(REFERENCE):
            raise SystemExit("%s exists already; remove it first to record again." % REFERENCE)
        data = machine_data(args.workers)
        with open(REFERENCE, "w") as f:
            json.dump(data, f)
        print("Wrote %s" % REFERENCE)
        return
    if args.saved:
        good = check_saved(args.saved[0], int(args.saved[1]), args.steps)
    elif args.machine:
        good = check_machine(args.workers)
    else:
        good = check_short(args.workers)
    raise SystemExit(0 if good else 1)


if __name__ == "__main__":
    main()
