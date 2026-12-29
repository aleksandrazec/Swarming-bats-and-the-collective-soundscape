"""
SCRIPT_Soundscape_Check.py - checks behind SCRIPT_Soundscape.py (about 4 minutes).

    python SCRIPT_Soundscape.py --check       # from code/; every line must say OK

  same model   the C engine is the Python model: same sounds -> same loudness and same turns; same positions -> same
               loudness on average, with the old and the new floor; same flight. --engine python with the old floor and
               turning gives exactly the run of SCRIPT_Final. Nothing that changes the authors' model is on by default
  floor        a floor or ceiling is as loud as a wall at the same distance, also in Python
  steering     memory rule; turning: 0 g when comfortable, at most 2 g per axis
  runs         same start positions as the other scripts; every rule runs in 2D, 3D and the open arenas
"""
import SCRIPT_Soundscape as script      # first: sets the BLAS threads before numpy is loaded

import math
import sys
import traceback
import warnings
from dataclasses import replace

import numpy
from scipy.stats import ks_2samp

from library import Cohesion
from library import CombinedSwarm
from library import FastSwarm
from library import SoundEngine
from library import SoundscapeSwarm
from library import Tadarida
from library import VerticalSwarm

combined = script.combined
CODES = {"echoes": 0, "walls": 1, "calls": 2, "echoes2": 3, "walls2": 4}
BODY2, WALL2 = 3, 4      # places in SoundEngine.TYPES


def flat_arena(half=30.0):
    from shapely import geometry
    line = numpy.arange(-half, half, 0.1)
    edge = numpy.concatenate([numpy.column_stack((line, numpy.full(len(line), s * 2.5), 0 * line)) for s in (-1, 1)])
    return {"edge_points": edge, "edge_poly": geometry.box(-half, -2.5, half, 2.5)}


def ear_and_bats(positions, paper_changes=(), height=2.0, seed=1, yaw=None, half=30.0):
    positions = numpy.ascontiguousarray(positions, dtype=float)
    yaw = numpy.zeros(len(positions)) if yaw is None else yaw
    rotations = numpy.array([SoundEngine.rotation_world2bat(y, 0) for y in yaw])
    return SoundEngine.Ear(flat_arena(half), seed=seed, paper_changes=paper_changes, corridor_height=height), positions, rotations


def original_swarm(bats):
    combined.seed_all("branched", bats, 0)
    arena = combined.vertical_script.build_arena("branched")
    swarm = combined.make_swarm("vertical", bats, arena)
    swarm.set_perched_bats(proportion=0.25)
    return arena, swarm


def original_loudness(swarm, index):
    pulses, _, _, _ = swarm.get_pulses_single_bat(index)
    pulses, _, _ = swarm.add_vertical_columns(index, pulses)
    delays = Tadarida.get_delays(pulses, max_delay=swarm.pulse_interval)
    left, right = [Tadarida.pulses2cochlear(pulses, side, "default", delays, swarm.processing_interval)[0].copy()
                   for side in ("left", "right")]
    k, w = numpy.argmax(numpy.maximum(left, right)), SoundEngine.HALF_WIDTH
    left, right = left[k - w:k + w].sum(), right[k - w:k + w].sum()
    vertical = swarm.vertical_levels(pulses, delays, k, left, right)
    return pulses, delays, numpy.array([left, right, vertical["upper_integrated"], vertical["lower_integrated"]])


# --------------------------------------------------------------------------
def check_same_sounds():
    _, swarm = original_swarm(25)
    options, worst, turns, n = SoundEngine.make_options(slices=False), 0, 0, 10
    rule = script.rule_params("old")

    def steer(left, right, upper, lower):
        steering, v, _ = Cohesion.two_axis_steering(max(left, right), right - left, (lower - upper) / max(lower, upper), rule)
        return numpy.array([steering.u, v])
    for index in range(n):
        pulses, delays, expected = original_loudness(swarm, index)
        audible = (pulses["maxed"] > -500).values
        p = pulses[audible]
        heard = SoundEngine.levels(p["left"], p["right"], delays[audible], p["elevation"], p["pulse_type"].map(CODES), options)
        worst = max(worst, numpy.abs(numpy.array(heard[:4]) / expected - 1).max())
        turns = max(turns, numpy.abs(steer(*heard[:4]) - steer(*expected)).max())
    return [("same sounds: C hears the same loudness as Python", worst < 2e-4, "largest difference %.4f %%" % (100 * worst)),
            ("same sounds: C turns the same way as Python", turns < 1e-2, "largest difference %.4f of a full turn" % turns)]


def check_same_positions(draws=80):
    """Python and C from the same positions, for the old and the new floor."""
    results = []
    FastSwarm.enable()
    try:
        for name, echoes in script.FLOORS.items():
            combined.seed_all("branched", 10, 0)
            arena = combined.vertical_script.build_arena("branched")
            swarm = CombinedSwarm.CombinedSwarm(10, arena, surface_echoes=echoes)
            swarm.set_perched_bats(proportion=0.25)
            positions = numpy.ascontiguousarray(swarm.bat_positions, dtype=float)
            rotations = numpy.array([SoundEngine.rotation_world2bat(b.heading, 0) for b in swarm.active_bats])
            ear = SoundEngine.Ear(arena, seed=2, slices=echoes == "slices")
            for index in (0, 5):
                python = numpy.array([original_loudness(swarm, index)[2] for _ in range(draws)])
                points = [swarm.surface_reflectors(swarm.active_bats[index], s)[0] for s in ("floor", "ceiling")] if echoes == "above" else []
                c = numpy.array([ear.hear(positions, rotations, index, *points)[:4] for _ in range(1500)])
                p = min(ks_2samp(python[:, k], c[:, k]).pvalue for k in range(4))
                results.append(("same positions, %s floor: C = Python on average (bat %d)" % (name, index), p > 0.001,
                                "median loudness %.0f and %.0f, smallest p = %.2f" % (
                                    numpy.median(c.max(axis=1)), numpy.median(python.max(axis=1)), p)))
    finally:
        FastSwarm.disable()
    return results


def check_same_model():
    """--engine python is the team's model, C flies the same way, and the defaults leave the authors' model alone."""
    results, defaults = [], script.Settings()
    results.append(("nothing changes the authors' model by default", defaults.paper_changes == "" and defaults.turn_g == 2
                    and VerticalSwarm.SURFACE_ECHOES == "above" and VerticalSwarm.VERTICAL_LIMIT is None, ""))
    rule = script.rule_params("old")
    swarm, _ = script.simulate("branched", rule, 5, 0, 3, settings=script.Settings("python", floor="old", turning="budget"))
    combined.seed_all("branched", 5, 0)
    arena = combined.vertical_script.build_arena("branched")
    with combined.quiet():
        team = combined.make_swarm("combined", 5, arena, 0, rule)
        team.set_perched_bats(proportion=0.25)
        for _ in range(3):
            team.simulation_step()
            team.remove_bats_in_end_region()
    FastSwarm.disable()
    results.append(("--engine python --floor old --turning budget = SCRIPT_Final, exactly",
                    numpy.array_equal(swarm.bat_positions, team.bat_positions), ""))
    rng, worst = numpy.random.default_rng(0), 0.0
    for limit in (None, 2):
        c = SoundscapeSwarm.SoundscapeSwarm(2, arena, vertical_limit=limit)
        p = VerticalSwarm.VerticalSwarm(2, arena, vertical_limit=limit)
        a, b = c.active_bats[0], p.active_bats[0]
        for _ in range(200):
            speed, u, up, gamma, heading = rng.uniform(1, 9), rng.uniform(-1, 1), int(rng.integers(-1, 2)), rng.uniform(-40, 40), rng.uniform(-180, 180)
            for bat in (a, b):
                bat.gamma, bat.heading = gamma, heading
                bat.goto(x=0, y=0, z=0, update_log=False)
            c.move(a, speed, u, up)
            p.vertical_motion(b, SoundscapeSwarm.Holderied.turning_rate(speed) * u, speed, up)
            worst = max(worst, numpy.abs(numpy.array(a.position) - numpy.array(b.position)).max())
    results.append(("same turn: C flies the same way as Python", worst < 1e-9, "largest difference %.0e m" % worst))
    tiny = numpy.array([5e-324])      # an engine built carelessly switches these off for all of Python (old gcc)
    results.append(("the engine leaves Python's own arithmetic alone", (tiny * 1.0)[0] > 0, ""))
    return results


def check_floor():
    """A floor must sound like a wall at the same distance. (The beam points down a little: floor and ceiling differ.)"""
    from shapely import geometry
    results, line = [], numpy.arange(-30, 30, 0.1)
    one, facing = numpy.zeros((1, 3)), SoundEngine.rotation_world2bat(0, 0)[None, :]
    far = {"edge_points": numpy.array([[1e4, 0, 0.0]]), "edge_poly": geometry.box(-30, -30, 30, 30)}

    def loudness(ear):
        return numpy.median([max(ear.hear(one, facing, 0)[:2]) for _ in range(400)])
    for d in (0.5, 1.0, 1.5):
        z = numpy.random.default_rng(1).uniform(-1, 1, len(line))
        wall = {"edge_points": numpy.column_stack((line, 0 * line - d, z)), "edge_poly": geometry.box(-30, -d, 30, 30)}
        w = loudness(SoundEngine.Ear(wall, 1, surfaces=False))
        f, c = [loudness(SoundEngine.Ear(far, 1, corridor_height=2 * d, **{k: False})) for k in ("has_ceiling", "has_floor")]
        results.append(("floor as loud as a wall at %.1f m" % d, 0.75 < f / w < 1.25, "wall %.0f, floor %.0f, ceiling %.0f" % (w, f, c)))
    return results


def check_paper_changes():
    """The three switches do what they say, and only when they are on."""
    n = 10
    spots = numpy.random.default_rng(0).uniform([-2, -2, -0.5], [2, 2, 0.5], (n, 3))
    m, bodies, spread = n - 1, {}, {}
    for changes in ((), SoundEngine.PAPER_CHANGES):
        ear, p, r = ear_and_bats(spots, changes, half=3.0)
        ear.hear(p, r, 0)
        s = ear.last_sounds()
        bodies[len(changes)] = int((s[:, 4] == BODY2).sum())
        walls = s[s[:, 4] == WALL2]
        gaps = [numpy.diff(numpy.sort(walls[j::m][:, 2]), append=numpy.sort(walls[j::m][:, 2])[0] + 0.04).max() for j in range(m)]
        spread[len(changes)] = 1e3 * (0.04 - numpy.median(gaps))
    return [("authors' model by default: random times, echo off the caller too", bodies[0] == m * m and spread[0] > 25,
             "%d body echoes, wall echoes of one call within %.0f ms" % (bodies[0], spread[0])),
            ("--paper-changes work when asked for", bodies[3] == m * (m - 1) and spread[3] < 25,
             "%d body echoes, wall echoes of one call within %.0f ms" % (bodies[3], spread[3]))]


def check_memory():
    p = replace(Cohesion.PRESETS["memory_cohesion"], quiet_full=600, comfort_low=668, comfort_high=727, loud_full=912, k_att=0.5, memory=5, memory_max=2.0)
    steer = Cohesion.two_axis_steering
    results = []
    state = None
    for _ in range(5):
        s, v, state = steer(690, 20, 0.0, p, state)
    results.append(("memory: comfortable = straight", s.u == 0 and v == 0, ""))
    one, _, _ = steer(300, 20, 0.0, p, state)        # average (4 x 690 + 300) / 5 = 612
    five = state
    for _ in range(5):
        s, v, five = steer(300, 20, 0.5, p, five)
    results.append(("memory: one missed call pulls less than five", 0 > one.u > s.u, "turn %.2f, then %.2f" % (one.u, s.u)))
    results.append(("memory: pull grows to twice k_att, both axes", numpy.isclose(s.u, -2 * p.k_att) and numpy.isclose(v, -2 * p.k_att), "%.2f %.2f" % (s.u, v)))
    s, v, _ = steer(1000, 20, 0.5, p, five)
    results.append(("memory: loud call pushes at once, fully", s.u == 1 and v == 1, "turn %.2f, climb %.2f" % (s.u, v)))
    s, v, _ = steer(1000, -20, -0.5, p, five)
    results.append(("memory: push away from the side that is loud now", s.u == -1 and v == -1, ""))
    q = replace(p, memory=0)
    same = all(numpy.isclose(steer(lv, 10, 0.5, q)[0].u, Cohesion.turn_fraction(lv, 10, q).u) for lv in range(200, 1200, 7))
    results.append(("without memory: the rule of COHESION.md", same, ""))
    return results


def check_turning():
    combined.seed_all("branched", 5, 0)
    arena, results = script.build_arena("branched", 2.0), []
    swarm = SoundscapeSwarm.SoundscapeSwarm(5, arena)
    bat = swarm.active_bats[0]

    def g(u, v, limit=2):
        swarm.vertical_limit, bat.gamma = limit, 0.0
        return swarm.move(bat, 9.0, u, v)["g_used"]
    results.append(("comfortable: straight on, 0 g", g(0, 0) == 0, ""))
    results.append(("full push: 2 g per axis", numpy.isclose(g(1, 1), 2 * math.sqrt(2), atol=0.01), "%.2f g together" % g(1, 1)))
    results.append(("half strength: 1 g per axis", numpy.isclose(g(0.5, 0.5), math.sqrt(2), atol=0.01),
                    "%.2f g together (--turning budget: %.2f g)" % (g(0.5, 0.5), g(0.5, 0.5, None))))
    return results


def check_runs():
    results, starts = [], []
    for engine, rule in [("c", rule) for rule in script.RULES] + [("python", "cohesion")]:
        combined.seed_all("branched", 25, 3)
        arena = script.build_arena("branched", 2.0)
        starts.append(script.make_swarm(25, arena, 3, script.rule_params(rule), 2.0, script.Settings(engine)).bat_positions)
    combined.seed_all("branched", 25, 3)
    arena = combined.vertical_script.build_arena("branched")
    starts.append(combined.make_swarm("combined", 25, arena, params=combined.cohesion_params("combined", combined.SETTING, "frozen")).bat_positions)
    results.append(("same start positions as SCRIPT_Final, for every rule and engine", all(numpy.array_equal(starts[0], s) for s in starts), ""))
    for engine, arena, rule, mode, height, bats, steps in (
            ("c", "branched", "none", "2d", 2.0, 6, 60), ("c", "branched_updown", "memory", "3d", 2.0, 6, 60),
            ("c", "curved", "old", "3d", 5.0, 6, 60), ("c", "open_3d", "cohesion", "3d", 2.0, 6, 60),
            ("c", "emergence", "none", "3d", 3.0, 6, 60), ("c", "big_cave", "cohesion", "3d", 2.0, 6, 60),
            ("python", "branched", "cohesion", "2d", 2.0, 4, 3), ("python", "sloped", "none", "3d", 2.0, 4, 3),
            ("python", "open_3d", "cohesion", "3d", 2.0, 4, 3), ("python", "emergence", "cohesion", "3d", 3.0, 4, 3)):
        row = script.run_task((arena, rule, bats, 0, steps, height, script.Settings(engine, mode), False))
        results.append(("%s: %s, %s, %s runs" % (engine, arena, rule, mode), not row["error"], row["error"] or "%.1f s" % row["seconds"]))
    a, b = [script.simulate("branched", script.rule_params("cohesion"), 6, 0, 30)[0].bat_positions for _ in range(2)]
    results.append(("the same run twice gives the same result", numpy.array_equal(a, b), ""))
    FastSwarm.disable()
    return results


def main(workers=2):
    del workers
    results = []
    for check in (check_same_sounds, check_same_positions, check_same_model, check_floor, check_paper_changes, check_memory,
                  check_turning, check_runs):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                part = check()
        except Exception:
            part = [(check.__name__, False, traceback.format_exc())]
        for name, good, detail in part:
            print("%s  %s%s" % ("OK    " if good else "FAILED", name, "  (%s)" % detail if detail else ""), flush=True)
        results += part
    failed = sum(not good for _, good, _ in results)
    print("%d of %d checks passed." % (len(results) - failed, len(results)))
    return failed == 0


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
