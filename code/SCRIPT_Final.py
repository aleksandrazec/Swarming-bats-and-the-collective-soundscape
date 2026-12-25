"""
SCRIPT_Final.py - runs of the combined model for the final report, with the fast version.

Run from code/:
    python SCRIPT_Final.py --speed-test                                # best number of workers here; saves nothing
    python SCRIPT_Final.py --arenas sloped_curved --dry-run            # what would run
    python SCRIPT_Final.py --arenas sloped_curved --workers 6          # 15 replications, 25 bats
    python SCRIPT_Final.py --summarize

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
import multiprocessing
import os
import time
from os import path

from library import FastSwarm
from library import PaperSettings
from pyBat import SaveLoad

vertical_script = combined.vertical_script
MODE = "combined"
FOLDER = path.join(PaperSettings.results_folder, "final")
REPLICATIONS = 15
BACKENDS = ("cpu", "original")

_original_make_swarm = combined.make_swarm
_original_build_arena = vertical_script.build_arena
_original_run_one = combined.run_one
_backend = None
_barrier = None         # speed test: lets all workers start measuring together


class NoPulseTables(list):
    """Stands in for swarm.all_pulse_data during a run: forgets what is appended."""
    def append(self, table):
        pass


def make_swarm(*args, **kwargs):
    swarm = _original_make_swarm(*args, **kwargs)
    swarm.all_pulse_data = NoPulseTables()
    return swarm


def run_and_save(mode, arena, n_bats, replication, max_steps, params=None, save=True):
    result = _original_run_one(mode, arena, n_bats, replication, max_steps, params, save=False)
    result["swarm"].all_pulse_data = []
    result["backend"] = _backend
    if save:
        os.makedirs(FOLDER, exist_ok=True)
        file_name = combined.result_filename(mode, arena, n_bats, replication, params)
        temporary = file_name[:-len(".pck")] + ".unfinished"
        SaveLoad.pickle_save(temporary, result)
        os.replace(temporary, file_name)
    return result


def use_final_folder():
    combined.FOLDER = FOLDER
    combined.SUMMARY_FILE = path.join(FOLDER, "final_summary.csv")


def start_worker(backend, arena_lock, barrier):
    """Prepares a worker process: folder, fast functions, and one arena image at a time
    (ReadArena writes arenas/<name>.png and reads it back; two workers could collide)."""
    global _backend, _barrier
    _backend, _barrier = backend, barrier
    use_final_folder()
    FastSwarm.enable() if backend == "cpu" else FastSwarm.disable()

    def build_arena(name):
        with arena_lock:
            return _original_build_arena(name)
    vertical_script.build_arena = build_arena
    combined.make_swarm = make_swarm
    combined.run_one = run_and_save


def pool_of(workers, backend):
    return multiprocessing.Pool(workers, initializer=start_worker, maxtasksperchild=1,
                                initargs=(backend, multiprocessing.Lock(), multiprocessing.Barrier(workers)))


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


def speed_test(worker_counts, backend, arena, params, seconds):
    print("Speed test, %s, backend %s, %d logical processors" % (arena, backend, os.cpu_count()))
    rates = {}
    for workers in worker_counts:
        with pool_of(workers, backend) as pool:
            rates[workers] = sum(pool.map(count_updates, [(arena, params, seconds)] * workers, chunksize=1))
        print("  %2d workers: %5.1f bat updates per second" % (workers, rates[workers]), flush=True)
    # the smallest number within 3% of the best: more only costs memory and heat
    best = min(w for w in rates if rates[w] >= 0.97 * max(rates.values()))
    print("Use --workers %d. Rough time for 15 runs in this arena: %.1f h (150 steps each) to %.1f h (300 steps)." % (
        best, 15 * 150 * 23 / rates[best] / 3600, 15 * 300 * 25 / rates[best] / 3600))
    print("Laptops slow down when they get warm: expect somewhat longer in a real batch.")


# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arenas", nargs="+", default=[])
    p.add_argument("--replications", type=int, default=REPLICATIONS)
    p.add_argument("--bats", type=int, default=combined.base.BASE_BATS)
    p.add_argument("--max-steps", type=int, default=combined.base.MAX_STEPS)
    p.add_argument("--setting", default=combined.SETTING)
    p.add_argument("--edges", choices=["refit", "frozen"], default="refit")
    p.add_argument("--backend", choices=BACKENDS, default="cpu")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--speed-test", nargs="*", type=int, metavar="WORKERS", help="worker counts to try (default 1 4 6 8 10)")
    p.add_argument("--seconds", type=float, default=8, help="duration of each speed test")
    args = p.parse_args()
    use_final_folder()

    if args.summarize:
        return combined.summarize()
    params = combined.cohesion_params(MODE, args.setting, args.edges)
    known = set(vertical_script.ORIGINAL_ARENAS) | set(vertical_script.ExtraArenas.ALL_ARENAS)
    for arena in args.arenas:
        if arena not in known:
            raise SystemExit("Unknown arena %r; choose from %s" % (arena, ", ".join(sorted(known))))
    if args.speed_test is not None:
        return speed_test(args.speed_test or [1, 4, 6, 8, 10], args.backend,
                          (args.arenas or ["branched"])[0], params, args.seconds)
    if not args.arenas:
        raise SystemExit("Choose --arenas from %s" % ", ".join(sorted(known)))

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
    with pool_of(args.workers, args.backend) as pool:
        for done, row in enumerate(pool.imap_unordered(combined.run_task, tasks, chunksize=1), start=1):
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
