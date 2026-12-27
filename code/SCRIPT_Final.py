"""
SCRIPT_Final.py - runs of the combined model for the final report, with the fast version.

Run from code/:
    python SCRIPT_Final.py --speed-test                                # best number of workers here; saves nothing
    python SCRIPT_Final.py --arenas sloped_curved --dry-run            # what would run
    python SCRIPT_Final.py --arenas sloped_curved --workers 6          # 15 replications, 25 bats
    python SCRIPT_Final.py --arenas curved --height 5 --workers 6      # corridor 5 m high instead of 2 m
    python SCRIPT_Final.py --summarize
    python SCRIPT_Final.py --list-arenas

Arenas are looked up by name when the script starts: everything in library/ExtraArenas.py and every
arenas/<name>.svg. Nothing here depends on a particular arena. If an arena is changed later, its "version"
(a fingerprint of its geometry, part of the file name) changes too: its runs are made again under a new
name, the old files stay, and --summarize only uses runs of the arenas as they are now.

--height sets the distance from floor to ceiling (default 2 m, the model as it was). At any other height the wall
reflectors cover the full height too, with as many per square metre of wall as at 2 m, and the file name contains
the height ("h5"). The start positions are the same at every height, so runs can be compared in pairs.

The model, seeds, measures and file names are those of SCRIPT_Combined.py --modes combined. Different here:
  --backend cpu        library/FastSwarm.py (default); 'original' uses the unchanged functions. Same results.
  results/final/       own folder: no earlier run is touched or reused.
  no pulse tables      swarm.all_pulse_data stays empty (no script reads it): a few MB per run instead of
                       0.4-1.5 GB. The logs, and so all measures, are complete.
  can be interrupted   Ctrl+C or a shutdown loses only the runs in progress: a file gets its final name when
                       it is complete. Rerun the same command to continue.
"""
import SCRIPT_Combined as combined      # first: sets the BLAS threads before numpy is loaded

import argparse
import functools
import glob
import hashlib
import multiprocessing
import os
import time
from os import path

import numpy
import shapely

from library import CombinedSwarm
from library import ExtraArenas
from library import FastSwarm
from library import PaperSettings
from library import ReadArena
from library import VerticalSwarm
from pyBat import SaveLoad

vertical_script = combined.vertical_script
MODE = "combined"
FOLDER = path.join(PaperSettings.results_folder, "final")
REPLICATIONS = 15
BACKENDS = ("cpu", "original")
DEFAULT_HEIGHT = float(VerticalSwarm.CORRIDOR_HEIGHT)

_original_make_swarm = combined.make_swarm
_original_result_filename = combined.result_filename
_original_read_summary = combined.read_summary
_original_run_one = combined.run_one
_original_make_config = vertical_script.make_config
_backend = None
_height = DEFAULT_HEIGHT
_barrier = None         # speed test: lets all workers start measuring together


# --------------------------------------------------------------------------
# Arenas
# --------------------------------------------------------------------------
def known_arenas():
    drawn = [path.splitext(path.basename(f))[0] for f in glob.glob(path.join(ReadArena.arena_path, "*.svg"))]
    return sorted(set(drawn) | set(ExtraArenas.ALL_ARENAS))


def build_arena(name):
    if name in ExtraArenas.ALL_ARENAS:
        return ExtraArenas.build_arena(name)
    return ReadArena.read_arena(name, scale=vertical_script.ORIGINAL_SCALE, plot=False)


def arena_version(arena):
    """Fingerprint of the geometry, to 1 mm. The random heights of the wall points are left out."""
    edge = arena["edge_points"][:, :2]
    floor = arena.get("floor_height")
    parts = [shapely.get_coordinates(arena["edge_poly"]), edge, arena["start_region"][:, :2],
             arena["end_region"][:, :2], arena["center_points"][:, :2],
             numpy.zeros(len(edge)) if floor is None else floor(edge[:, 0], edge[:, 1])]
    digest = hashlib.sha1()
    for part in parts:
        part = numpy.round(numpy.asarray(part, dtype=float), 3) + 0.0      # + 0.0 turns -0 into 0
        digest.update(repr(part.shape).encode() + part.tobytes())
    return "v" + digest.hexdigest()[:8]


def current_versions(names):
    state = numpy.random.get_state()      # building an arena draws random numbers
    versions = {name: arena_version(build_arena(name)) for name in names}
    numpy.random.set_state(state)
    return versions


def with_wall_height(arena, height):
    """The arena with wall reflectors over the full corridor height; unchanged at the default height.
    There is one reflector per wall point, with a random height, so a higher wall needs more of them for the same
    density. Uses its own random numbers: those of the run, and so its start positions, are not touched."""
    if height == DEFAULT_HEIGHT:
        return arena
    edge = arena["edge_points"]
    n, wanted = len(edge), int(round(len(edge) * height / DEFAULT_HEIGHT))
    rounds, rest = divmod(wanted, n)
    index = numpy.concatenate([numpy.tile(numpy.arange(n), rounds), numpy.arange(rest) * n // max(rest, 1)])
    points = edge[index].copy()
    rng = numpy.random.default_rng(numpy.random.get_state()[1])      # reads the state, draws nothing from it
    floor = arena.get("floor_height") or VerticalSwarm.FlatFloor()
    points[:, 2] = floor(points[:, 0], points[:, 1]) + rng.uniform(-height / 2, height / 2, len(points))
    return dict(arena, edge_points=points)


# --------------------------------------------------------------------------
class NoPulseTables(list):
    """Stands in for swarm.all_pulse_data during a run: forgets what is appended."""
    def append(self, table):
        pass


def make_swarm(mode, n_bats, arena, replication=None, params=None):
    if _height == DEFAULT_HEIGHT:
        swarm = _original_make_swarm(mode, n_bats, arena, replication, params)
    else:      # as in SCRIPT_Combined.make_swarm, plus the height
        swarm = CombinedSwarm.CombinedSwarm(n_bats, arena=arena, cohesion=params, condition=combined.CONDITION,
                                            replication=replication, corridor_height=_height)
    swarm.all_pulse_data = NoPulseTables()
    return swarm


def run_and_save(mode, arena, n_bats, replication, max_steps, params=None, save=True):
    result = _original_run_one(mode, arena, n_bats, replication, max_steps, params, save=False)
    result["swarm"].all_pulse_data = []
    result["backend"] = _backend
    result["corridor_height"] = _height
    if save:
        os.makedirs(FOLDER, exist_ok=True)
        file_name = combined.result_filename(mode, arena, n_bats, replication, params)
        temporary = file_name[:-len(".pck")] + ".unfinished"
        SaveLoad.pickle_save(temporary, result)
        os.replace(temporary, file_name)
    return result


def read_summary():
    """The summary; runs from before the height option were made at the default height."""
    data = _original_read_summary()
    if "corridor_height" not in data:
        data["corridor_height"] = DEFAULT_HEIGHT
    data["corridor_height"] = data["corridor_height"].fillna(DEFAULT_HEIGHT).astype(float)
    return data


def use_final_folder(versions, height=DEFAULT_HEIGHT):
    """Points the functions of SCRIPT_Combined to results/final/ and to file names with the height (if not the
    default) and the arena version."""
    def result_filename(mode, arena, n_bats, replication, params):
        name = _original_result_filename(mode, arena, n_bats, replication, params)
        label = "" if height == DEFAULT_HEIGHT else "_h" + ("%g" % height).replace(".", "p")
        return "%s%s_%s_%0.3i.pck" % (name[:-len("_000.pck")], label, versions[arena], replication)
    combined.result_filename = result_filename
    combined.read_summary = read_summary
    combined.KEYS = combined.KEYS + [k for k in ("arena_version", "corridor_height") if k not in combined.KEYS]
    combined.FOLDER = FOLDER
    combined.SUMMARY_FILE = path.join(FOLDER, "final_summary.csv")


def start_worker(backend, versions, height, arena_lock, barrier):
    """Prepares a worker process: folder, fast functions, and one arena image at a time
    (ReadArena writes arenas/<name>.png and reads it back; two workers could collide)."""
    global _backend, _barrier, _height
    _backend, _barrier, _height = backend, barrier, height
    use_final_folder(versions, height)
    FastSwarm.enable() if backend == "cpu" else FastSwarm.disable()

    def build_checked(name):
        with arena_lock:
            arena = build_arena(name)
        if arena_version(arena) != versions[name]:
            raise RuntimeError("arena %s was changed after the batch started; start it again" % name)
        return with_wall_height(arena, height)
    vertical_script.build_arena = build_checked
    vertical_script.make_config = functools.partial(_original_make_config, H=height)      # height for the metrics
    combined.make_swarm = make_swarm
    combined.run_one = run_and_save


def pool_of(workers, backend, versions, height=DEFAULT_HEIGHT):
    return multiprocessing.Pool(workers, initializer=start_worker, maxtasksperchild=1,
                                initargs=(backend, versions, height, multiprocessing.Lock(),
                                          multiprocessing.Barrier(workers)))


# --------------------------------------------------------------------------
# Speed test
# --------------------------------------------------------------------------
def count_updates(task):
    """Bat updates per second in the first steps of a 25-bat run. All workers measure at the same time."""
    arena_name, params, seconds = task
    combined.seed_all(arena_name, 25, 0)
    with combined.quiet():
        arena = vertical_script.build_arena(arena_name)
        swarm = combined.make_swarm(MODE, 25, arena, 0, params)
        swarm.set_perched_bats(proportion=0.25)
        swarm.simulation_step(bat_order=[0])
        _barrier.wait(timeout=600)
        begin, n = time.time(), 0
        while time.time() - begin < seconds:
            swarm.simulation_step(bat_order=[n % 25])
            n += 1
        return n / (time.time() - begin)


def speed_test(worker_counts, backend, arena, params, seconds, height):
    print("Speed test, %s, %g m high, backend %s, %d logical processors" % (arena, height, backend, os.cpu_count()))
    rates = {}
    for workers in worker_counts:
        with pool_of(workers, backend, current_versions([arena]), height) as pool:
            rates[workers] = sum(pool.map(count_updates, [(arena, params, seconds)] * workers, chunksize=1))
        print("  %2d workers: %5.1f bat updates per second" % (workers, rates[workers]), flush=True)
    # the smallest number within 3% of the best: more only costs memory and heat
    best = min(w for w in rates if rates[w] >= 0.97 * max(rates.values()))
    print("Use --workers %d. Rough time for 15 runs in this arena: %.1f h (150 steps each) to %.1f h (300 steps)." % (
        best, 15 * 150 * 23 / rates[best] / 3600, 15 * 300 * 25 / rates[best] / 3600))
    print("Laptops slow down when they get warm: expect somewhat longer in a real batch.")


# --------------------------------------------------------------------------
def summarize():
    """combined.summarize() with only the runs of the arenas as they are now, one height at a time."""
    data = read_summary()
    if len(data):
        names = sorted(set(data["arena"]) & set(known_arenas()))
        now = current_versions(names)
        keep = numpy.array([now.get(a) == v for a, v in zip(data["arena"], data["arena_version"])])
        if not keep.all():
            print("Left out: %d runs of arenas that have since been changed or removed (%s)." % (
                (~keep).sum(), ", ".join(sorted(set(data["arena"][~keep])))))
        data = data[keep].reset_index(drop=True)
    for height in sorted(data["corridor_height"].unique()) or [DEFAULT_HEIGHT]:
        print("\n===== corridor %g m high =====" % height)
        part = data[data["corridor_height"] == height].reset_index(drop=True)
        combined.read_summary = lambda: part
        combined.summarize()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arenas", nargs="+", default=[])
    p.add_argument("--replications", type=int, default=REPLICATIONS)
    p.add_argument("--bats", type=int, default=combined.base.BASE_BATS)
    p.add_argument("--max-steps", type=int, default=combined.base.MAX_STEPS)
    p.add_argument("--setting", default=combined.SETTING)
    p.add_argument("--edges", choices=["refit", "frozen"], default="refit")
    p.add_argument("--height", type=float, default=DEFAULT_HEIGHT, help="floor to ceiling in m (default %(default)g)")
    p.add_argument("--backend", choices=BACKENDS, default="cpu")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--list-arenas", action="store_true")
    p.add_argument("--speed-test", nargs="*", type=int, metavar="WORKERS", help="worker counts to try (default 1 4 6 8 10)")
    p.add_argument("--seconds", type=float, default=8, help="duration of each speed test")
    args = p.parse_args()
    if not args.height > 2 * VerticalSwarm.START_Z_HALF_RANGE:
        raise SystemExit("--height must be more than %g m: the bats start within that range." % (
            2 * VerticalSwarm.START_Z_HALF_RANGE))
    known = known_arenas()
    if args.list_arenas:
        return print("\n".join(known))
    for arena in args.arenas:
        if arena not in known:
            raise SystemExit("Unknown arena %r; choose from %s" % (arena, ", ".join(known)))
    versions = current_versions(args.arenas)
    use_final_folder(versions, args.height)
    if args.summarize:
        return summarize()
    params = combined.cohesion_params(MODE, args.setting, args.edges)
    if args.speed_test is not None:
        return speed_test(args.speed_test or [1, 4, 6, 8, 10], args.backend,
                          (args.arenas or known)[0], params, args.seconds, args.height)
    if not args.arenas:
        raise SystemExit("Choose --arenas from %s" % ", ".join(known))

    tasks, reused = [], 0
    for arena in args.arenas:
        for replication in range(args.replications):
            file_name = combined.result_filename(MODE, arena, args.bats, replication, params)
            exists = path.exists(file_name)
            reused += exists
            print("%-5s %-14s rep %2d  %s" % ("reuse" if exists else "run", arena, replication, file_name))
            tasks.append((MODE, arena, args.bats, replication, args.max_steps, params, False))
    print("%d runs to simulate, %d to reuse (%d workers, backend %s)" % (len(tasks) - reused, reused, args.workers, args.backend))
    if args.dry_run:
        return

    start, failed = time.time(), 0
    with pool_of(args.workers, args.backend, versions, args.height) as pool:
        for done, row in enumerate(pool.imap_unordered(combined.run_task, tasks, chunksize=1), start=1):
            row["arena_version"] = versions[row["arena"]]
            row["corridor_height"] = args.height
            combined.store_row(row)
            failed += bool(row["error"])
            status = "FAILED: " + row["error"] if row["error"] else "steps=%s, exit reached: %s" % (
                row["steps_run"], row["reached_exit"])
            print("[%d/%d] %s rep %d | %s | %.0f s%s (elapsed %.0f min)" % (
                done, len(tasks), row["arena"], row["replication"], status, row["seconds"],
                ", reused" if row["reused"] else "", (time.time() - start) / 60), flush=True)
    print("Finished, %d failed. Next: python SCRIPT_Final.py --summarize" % failed)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
