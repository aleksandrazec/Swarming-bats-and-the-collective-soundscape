"""
SCRIPT_Vertical.py  -  swarm runs with vertical movement (library/VerticalSwarm.py)

Run from code/, like SCRIPT_Replicate_Paper.py and SCRIPT_Arenas.py:

    python SCRIPT_Vertical.py --dry-run          # plan, seeds, climb angles, bounds; nothing simulated
    python SCRIPT_Vertical.py --smoke-test       # 5 bats, 5 steps per configuration, nothing saved
    python SCRIPT_Vertical.py --workers 3        # full run (resumes if interrupted)
    python SCRIPT_Vertical.py --summarize        # next to the baselines + field plausibility table
    python SCRIPT_Vertical.py --recompute        # rebuild the summary CSV from saved .pck files
    python SCRIPT_Vertical.py --sensitivity      # also H in {1.6, 4.0} and GAMMA_MAX in {20, 58}
    python SCRIPT_Vertical.py --arenas branched --replications 1
    python SCRIPT_Vertical.py --arenas branched sloped --configs v1_fc1 v1_fc0 --replications 1
    python SCRIPT_Vertical.py --verify           # regression vs Swarm + unit checks (cheap, 5 bats)
    python SCRIPT_Vertical.py --diagnostics      # grid spacing, runtime, levels, mode agreement (25 bats, slow)

EXPERIMENT SET (25 bats, condition 'default', 15 replications, max 300 steps)
--------------------------------------------------------------------------
  branched                2 x 2: vertical {off, on} x floor/ceiling acoustics {off, on}.
                          v0_fc0 is the original model (a fresh replicate of B1);
                          v0_fc1 isolates the extra reflectors; v1_fc0 is the
                          diagnostic that shows whether bats drift without a
                          vertical centring cue.
  curved, widened, roost  v1_fc1, plus the v0_fc1 control (roost = Mazar & Yovel
                          L-corridor from ExtraArenas; flat, H = CORRIDOR_HEIGHT).
  urban_canyon,           v1_fc1, plus the v0_fc1 control (ExtraArenas A2a street
  urban_pillars,          canyon with side streets, A2b pillars and blocks; flat,
  urban_blocks            the obstacles are holes in the floor/ceiling grid).
  sloped, sloped_curved,  v1_fc1 and the v0_fc1 control; sloped and sloped_curved
  sloped_flat             also v1_fc1_rp (route prior, --route-prior hypothesis).
  --sensitivity           branched and sloped, v1_fc1 with H = 1.6 or 4.0 m, or
                          GAMMA_MAX = 20 or 58 deg (one change at a time).

  In vertical-off configurations bats keep their fixed height (original model);
  in sloped arenas the rising floor then passes above them. Steps outside the
  bounds are counted (floor_/ceiling_crossings) but not corrected there.

EXIT TEST
  Flat arenas: Swarm.remove_bats_in_end_region (2D, as the baselines). Sloped
  arenas with vertical on: VerticalSwarm.remove_bats_in_end_region_3d (horizontal
  distance < 0.15 m AND z inside the corridor bounds at the exit's floor_height).
  Stop rule: as the baselines, once more than half the bats exited.

SEEDS
  make_seed-style CRC32 of 'vertical|arena|condition|n_bats|replication|config',
  so runs are repeatable and never share seeds with the baseline or arena runs.

OUTPUT
  results/vertical/vertical_<arena>_<config>_<rep>.pck   one file per run
  results/vertical/vertical_summary.csv                  one row per run
  tables/vertical_comparison.csv                         written by --summarize
  baseline_summary.csv and arenas_summary.csv are only read.

MEASURES
  Everything SCRIPT_Replicate_Paper.compute_metrics reports (identical
  definitions), SCRIPT_Arenas exit/geometry measures, plus floor and ceiling
  crossings and events (separately, same 5-step event rule), surface bounces,
  the trajectory metrics of library/VerticalKinematics.py (Kloepper-style per
  bat, Brasar-style per step, heights), vertical-cue statistics and runtime.
"""
import os

import SCRIPT_Replicate_Paper as base     # sets thread env vars, creates folders, Agg backend
from SCRIPT_Replicate_Paper import (BASE_BATS, MAX_STEPS, NAN, REPLICATIONS, SEED_BASE, TRIM,
                                    METRIC_KEYS, compute_metrics, count_events, nearest_neighbour)
import SCRIPT_Arenas as arenas_script
from SCRIPT_Arenas import EXTRA_METRIC_KEYS, exit_metrics, geometry_metrics

import argparse
import contextlib
import copy
import csv
import math
import multiprocessing
import random
import sys
import time
import traceback
import warnings
import zlib
from collections import namedtuple
from os import path

import numpy
import pandas

from library import ExtraArenas
from library import PaperSettings
from library import PulseGeneration
from library import ReadArena
from library import Swarm
from library import VerticalKinematics as VK
from library import VerticalSwarm as VS
from pyBat import Bat
from pyBat import SaveLoad

# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
VERTICAL_FOLDER = path.join(PaperSettings.results_folder, "vertical")
SUMMARY_FILE = path.join(VERTICAL_FOLDER, "vertical_summary.csv")
ORIGINAL_ARENAS = ("branched", "curved", "widened")
# Flat ExtraArenas street layouts: A2a canyon (side streets) and A2b free-standing
# obstacles (pillars, blocks). Flat floor, so the 2D exit test applies.
URBAN_ARENAS = ("urban_canyon", "urban_pillars", "urban_blocks")
ORIGINAL_SCALE = base.BASE_SCALE
CONDITION = "default"

# Baseline reference values (SCRIPT_Replicate_Paper.py B6, fixed heights)
B6_REFERENCE = {"z_std": 0.28, "speed_mean": 8.8, "nn_mode_3d": 0.72, "nn_mode_xy": 0.57}

Config = namedtuple("Config", "arena vertical fc route_prior H gamma_max")


def config_tag(cfg):
    tag = "v%d_fc%d" % (int(cfg.vertical), int(cfg.fc))
    if cfg.route_prior:
        tag += "_rp"
    if cfg.H != VS.CORRIDOR_HEIGHT:
        tag += "_H%g" % cfg.H
    if cfg.gamma_max != VS.GAMMA_UP_MAX:
        tag += "_g%g" % cfg.gamma_max
    return tag


def make_config(arena, vertical, fc, route_prior=False, H=VS.CORRIDOR_HEIGHT,
                gamma_max=VS.GAMMA_UP_MAX):
    return Config(arena, bool(vertical), bool(fc), bool(route_prior), float(H), float(gamma_max))


def build_configs(arena_names=None, sensitivity=False, config_tags=None):
    configs = []
    for v in (False, True):
        for fc in (False, True):
            configs.append(make_config("branched", v, fc))
    for arena in ("curved", "widened", "roost") + URBAN_ARENAS:
        configs += [make_config(arena, True, True), make_config(arena, False, True)]
    for arena in ("sloped", "sloped_curved", "sloped_flat"):
        configs += [make_config(arena, True, True), make_config(arena, False, True)]
        if arena in ("sloped", "sloped_curved"):
            configs.append(make_config(arena, True, True, route_prior=True))
    if sensitivity:
        for arena in ("branched", "sloped"):
            for H in (1.6, 4.0):
                configs.append(make_config(arena, True, True, H=H))
            for g in (20.0, 58.0):
                configs.append(make_config(arena, True, True, gamma_max=g))
    if arena_names:
        configs = [c for c in configs if c.arena in arena_names]
    if config_tags:
        configs = [c for c in configs if config_tag(c) in config_tags]
    return configs


def make_vertical_seed(cfg, condition, n_bats, replication):
    key = "vertical|%s|%s|%d|%d|%s" % (cfg.arena, condition, n_bats, replication, config_tag(cfg))
    return (SEED_BASE + zlib.crc32(key.encode())) % (2 ** 32)


def result_filename(cfg, n_bats, replication):
    tag = "" if n_bats == BASE_BATS else "_%dbats" % n_bats
    name = "vertical_%s_%s%s_%0.3i.pck" % (cfg.arena, config_tag(cfg), tag, replication)
    return path.join(VERTICAL_FOLDER, name)


def build_arena(arena_name):
    if arena_name in ORIGINAL_ARENAS:
        return ReadArena.read_arena(arena_name, scale=ORIGINAL_SCALE, plot=False)
    return ExtraArenas.build_arena(arena_name)


def is_sloped(arena):
    return bool(arena.get("height_difference", 0.0))


def make_swarm(cfg, n_bats, arena, replication=None, **kwargs):
    return VS.VerticalSwarm(n_bats, arena=arena, condition=CONDITION, replication=replication,
                            vertical=cfg.vertical, floor_ceiling_acoustics=cfg.fc,
                            corridor_height=cfg.H, gamma_up_max=cfg.gamma_max,
                            gamma_down_max=cfg.gamma_max, route_prior=cfg.route_prior, **kwargs)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
KINEMATIC_KEYS = (["kl_%s_%s" % (k, s) for k in VK.KLOEPPER_KEYS for s in ("med", "min", "max")]
                  + ["br_frac_pass", "br_frac_acc_ok", "br_frac_turn_ok", "br_frac_disp_ok",
                     "br_frac_speed7_ok"]
                  + ["%s%s" % (p, s) for p in ("br_acc_", "br_turn25_", "vz_abs_", "gamma_abs_")
                     for s in ("median", "p95", "max")]
                  + ["gamma_median"]
                  + ["h_" + k for k in ("mean", "sd", "q05", "q25", "q50", "q75", "q95",
                                        "pct_near_surface", "pct_near_floor", "pct_near_ceiling")])
VERTICAL_KEYS = ["floor_crossings_all", "floor_crossings_after50", "floor_events_all",
                 "floor_events_after50", "ceiling_crossings_all", "ceiling_crossings_after50",
                 "ceiling_events_all", "ceiling_events_after50", "surface_bounces",
                 "start_out_of_bounds", "z_rel_std_all",
                 "frac_cue_up", "frac_cue_down", "frac_cue_none", "vertical_relative_abs_median",
                 "n_floor_echoes_mean", "n_ceiling_echoes_mean", "n_surface_rows_mean",
                 "seconds_per_step", "seconds_per_bat_step", "climb_angle_required"] + KINEMATIC_KEYS
ALL_METRIC_KEYS = METRIC_KEYS + EXTRA_METRIC_KEYS + VERTICAL_KEYS
ID_KEYS = ["arena", "config", "vertical", "floor_ceiling", "route_prior", "corridor_height",
           "gamma_max", "condition", "number_of_bats", "max_steps", "replication", "seed",
           "seconds", "error"]


def crossing_metrics(positions, prefix):
    rows = numpy.array(positions, dtype=float).reshape(-1, 5)
    steps = rows[:, 1]
    after = steps[steps >= TRIM]
    return {prefix + "_crossings_all": len(steps), prefix + "_crossings_after50": len(after),
            prefix + "_events_all": count_events(steps), prefix + "_events_after50": count_events(after)}


def surface_bounces(swarm, window=5):
    """Times a bat hit the floor and then the ceiling (or the reverse) within
    `window` steps: a bat bouncing between the two surfaces."""
    rows = [(r[0], r[1], "f") for r in swarm.floor_positions] + \
           [(r[0], r[1], "c") for r in swarm.ceiling_positions]
    bounces = 0
    for bat_id in set(r[0] for r in rows):
        events = sorted((r[1], r[2]) for r in rows if r[0] == bat_id)
        for (s1, k1), (s2, k2) in zip(events[:-1], events[1:]):
            if k1 != k2 and s2 - s1 <= window:
                bounces += 1
    return bounces


def vertical_metrics(swarm, cfg, arena, active_counts):
    m = dict.fromkeys(VERTICAL_KEYS, NAN)
    m.update(crossing_metrics(swarm.floor_positions, "floor"))
    m.update(crossing_metrics(swarm.ceiling_positions, "ceiling"))
    m["surface_bounces"] = surface_bounces(swarm)
    m["start_out_of_bounds"] = swarm.start_out_of_bounds
    m["climb_angle_required"] = VS.steepest_climb_angle(arena)
    seconds = numpy.array(swarm.step_seconds, dtype=float)
    if len(seconds):
        m["seconds_per_step"] = float(seconds.mean())
        bat_steps = numpy.array(active_counts[:len(seconds)], dtype=float)
        m["seconds_per_bat_step"] = float(seconds.sum() / max(bat_steps.sum(), 1))
    try:
        data = VK.bat_data(swarm)   # real bat ids ('focus_bat' is a shifting list index)
        if "z_rel" in data.columns:
            m["z_rel_std_all"] = float(data["z_rel"].std())
            trimmed = data[data["simulation_step"] >= TRIM]
            sign = trimmed["vertical_sign"].values if len(trimmed) else numpy.zeros(0)
            if len(sign) and cfg.vertical:
                m["frac_cue_up"] = float((sign > 0).mean())
                m["frac_cue_down"] = float((sign < 0).mean())
                m["frac_cue_none"] = float((sign == 0).mean())
                m["vertical_relative_abs_median"] = float(numpy.nanmedian(
                    numpy.abs(trimmed["vertical_relative"].values.astype(float))))
            for key in ("n_floor_echoes", "n_ceiling_echoes", "n_surface_rows"):
                m[key + "_mean"] = float(data[key].mean())
        else:   # original model: heights relative to a flat floor at 0
            data = data.assign(z_rel=data["z"] - 0.0)
        m.update(VK.run_metrics(data, cfg.H, trim=TRIM))
    except Exception as error:
        print("    WARNING: could not compute vertical metrics: %r" % error)
    return m


def all_metrics(swarm, cfg, arena, nn_records, exit_steps, number_of_active_bats, n_bats):
    steps_run = swarm.simulation_step_nr
    metrics = compute_metrics(swarm, nn_records, steps_run, n_bats)
    metrics["reached_exit"] = bool(len(swarm.active_bats) < n_bats / 2)
    metrics.update(exit_metrics(exit_steps, n_bats))
    metrics.update(geometry_metrics(swarm, arena))
    metrics.update(vertical_metrics(swarm, cfg, arena, number_of_active_bats))
    return metrics


def recompute():
    """Rebuild vertical_summary.csv from the saved .pck files with the current metric
    code (the old CSV is kept as vertical_summary.csv.bak). No simulation is rerun."""
    import glob
    files = sorted(glob.glob(path.join(VERTICAL_FOLDER, "vertical_*.pck")))
    if not files:
        print("No result files in %s" % VERTICAL_FOLDER)
        return
    rows = []
    for file_name in files:
        result = SaveLoad.pickle_load(file_name)
        cfg = Config(**result["config"])
        old = {}
        if path.exists(SUMMARY_FILE):
            df = pandas.read_csv(SUMMARY_FILE)
            match = df[(df["arena"] == cfg.arena) & (df["config"] == config_tag(cfg))
                       & (df["replication"] == result["replication"])]
            if len(match):
                old = match.iloc[-1].to_dict()
        row = id_row(cfg, result["number_of_bats"], result["replication"], result["max_steps"])
        row.update(dict.fromkeys(ALL_METRIC_KEYS, NAN))
        row["seconds"] = old.get("seconds", NAN)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            metrics = all_metrics(result["swarm"], cfg, result["arena"], result["nn_records"],
                                  result["exit_steps"], result["number_of_active_bats"],
                                  result["number_of_bats"])
        row.update({k: v for k, v in metrics.items() if k in ALL_METRIC_KEYS})
        rows.append(row)
        print("recomputed %s" % file_name)
        del result
    if path.exists(SUMMARY_FILE):
        os.replace(SUMMARY_FILE, SUMMARY_FILE + ".bak")
    for row in rows:
        append_summary(row)
    print("Rewrote %s (%d rows)" % (SUMMARY_FILE, len(rows)))


# --------------------------------------------------------------------------
# One run
# --------------------------------------------------------------------------
def run_one(cfg, n_bats, replication, max_steps, save=True, quiet=True):
    seed = make_vertical_seed(cfg, CONDITION, n_bats, replication)
    random.seed(seed)
    numpy.random.seed(seed)
    arena = build_arena(cfg.arena)       # after seeding, like the other drivers
    exit_3d = cfg.vertical and is_sloped(arena)

    nn_records = []
    number_of_active_bats = []
    exit_steps = {}
    sink = open(os.devnull, "w") if quiet else None
    with contextlib.ExitStack() as stack:
        if quiet:
            stack.enter_context(sink)
            stack.enter_context(contextlib.redirect_stdout(sink))
            stack.enter_context(warnings.catch_warnings())
            warnings.simplefilter("ignore")
        swarm = make_swarm(cfg, n_bats, arena, replication)
        swarm.set_perched_bats(proportion=0.25)
        for step in range(max_steps):
            number_of_active_bats.append(len(swarm.active_bats))
            if len(swarm.active_bats) < n_bats / 2:
                break
            if len(swarm.active_bats) < 2:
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
                nn_records.append((step, nearest_neighbour(positions),
                                   nearest_neighbour(positions[:, :2])))

    steps_run = swarm.simulation_step_nr
    reached_exit = len(swarm.active_bats) < n_bats / 2
    metrics = all_metrics(swarm, cfg, arena, nn_records, exit_steps, number_of_active_bats, n_bats)

    result = {
        "number_of_bats": n_bats, "steps": steps_run, "swarm": copy.copy(swarm),
        "arena_name": cfg.arena, "arena": arena, "config": cfg._asdict(),
        "config_tag": config_tag(cfg), "replication": replication,
        "number_of_active_bats": number_of_active_bats, "condition": CONDITION,
        "nn_records": nn_records, "reached_exit": reached_exit, "exit_steps": exit_steps,
        "exit_test": "3d" if exit_3d else "2d", "max_steps": max_steps, "seed": seed,
        "metrics": metrics,
        "parameters": {k: getattr(VS, k) for k in dir(VS) if k.isupper()},
    }
    if save:
        os.makedirs(VERTICAL_FOLDER, exist_ok=True)
        SaveLoad.pickle_save(result_filename(cfg, n_bats, replication), result)
    return result


def id_row(cfg, n_bats, replication, max_steps):
    return {"arena": cfg.arena, "config": config_tag(cfg), "vertical": cfg.vertical,
            "floor_ceiling": cfg.fc, "route_prior": cfg.route_prior, "corridor_height": cfg.H,
            "gamma_max": cfg.gamma_max, "condition": CONDITION, "number_of_bats": n_bats,
            "max_steps": max_steps, "replication": replication,
            "seed": make_vertical_seed(cfg, CONDITION, n_bats, replication),
            "seconds": NAN, "error": ""}


def run_task(task):
    cfg, n_bats, replication, max_steps = task
    row = id_row(cfg, n_bats, replication, max_steps)
    row.update(dict.fromkeys(ALL_METRIC_KEYS, NAN))
    t0 = time.time()
    try:
        result = run_one(cfg, n_bats, replication, max_steps)
        row.update({k: v for k, v in result["metrics"].items() if k in ALL_METRIC_KEYS})
    except Exception:
        traceback.print_exc()
        row["error"] = traceback.format_exc().strip().splitlines()[-1]
    row["seconds"] = round(time.time() - t0, 1)
    return row


def append_summary(row):
    os.makedirs(VERTICAL_FOLDER, exist_ok=True)
    is_new = not path.exists(SUMMARY_FILE)
    with open(SUMMARY_FILE, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ID_KEYS + ALL_METRIC_KEYS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


# --------------------------------------------------------------------------
# Dry run
# --------------------------------------------------------------------------
def describe(configs, n_bats):
    print("\nArena checks (climb angle vs GAMMA_MAX, start heights vs bounds, floor/ceiling grid):")
    seen = {}
    for cfg in configs:
        if cfg.arena not in seen:
            numpy.random.seed(0)
            seen[cfg.arena] = build_arena(cfg.arena)
        arena = seen[cfg.arena]
        climb = VS.steepest_climb_angle(arena)
        limit = cfg.gamma_max
        flag = ""
        if climb >= limit:
            flag = "  WARNING: required climb angle >= GAMMA_MAX"
        elif climb >= limit - 10:
            flag = "  WARNING: required climb angle within 10 deg of GAMMA_MAX"
        start = arena["start_region"]
        floor = arena.get("floor_height") or VS.FlatFloor()
        mid = numpy.asarray(floor(start[:, 0], start[:, 1]), dtype=float)
        # start z = mid + U[-0.5, 0.5]: inside if 0.5 < H/2
        inside = VS.START_Z_HALF_RANGE < cfg.H / 2
        print("  %-14s %-18s climb needed %5.2f deg (GAMMA_MAX %4.0f)  start z in mid +- %.1f m, "
              "bounds mid +- %.2f m -> %s; floor at start %.2f..%.2f m, exit %s m%s"
              % (cfg.arena, config_tag(cfg), climb, limit, VS.START_Z_HALF_RANGE, cfg.H / 2,
                 "inside" if inside else "OUTSIDE", mid.min(), mid.max(),
                 "%.2f" % arena.get("height_difference", 0.0), flag))
    for name, arena in seen.items():
        grid = VS.surface_grid(arena)
        print("  %-14s floor/ceiling grid: %d points per surface at %.2f m spacing, area %.0f m2"
              % (name, len(grid["xy"]), grid["spacing"], arena["edge_poly"].area))


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------
REPORT = [
    ("exit_prob", "exit probability"),
    ("half_exit_step", "steps until >50% exited"),
    ("steps_run", "steps simulated"),
    ("collision_events_all", "wall collision events (all)"),
    ("collision_events_after50", "wall collision events (after 50)"),
    ("floor_events_all", "floor collision events (all)"),
    ("ceiling_events_all", "ceiling collision events (all)"),
    ("floor_crossings_all", "floor crossings (all steps)"),
    ("ceiling_crossings_all", "ceiling crossings (all steps)"),
    ("surface_bounces", "floor<->ceiling bounces (<=5 steps)"),
    ("pct_wall13", "% steps < 13 cm from wall (3D)"),
    ("pct_wall13_xy", "% steps < 13 cm from wall (xy)"),
    ("pct_agent13", "% steps < 13 cm from bat"),
    ("nn_mode_3d", "NN distance mode 3D (m) [B6 0.72]"),
    ("nn_mode_xy", "NN distance mode xy (m) [B6 0.57]"),
    ("nn_median_3d", "NN distance median 3D (m)"),
    ("z_std", "z SD, absolute (m) [B6 0.28]"),
    ("h_sd", "z SD rel. to corridor mid (m)"),
    ("h_mean", "z mean rel. to corridor mid (m)"),
    ("h_q05", "z rel. 5% quantile (m)"),
    ("h_q95", "z rel. 95% quantile (m)"),
    ("h_pct_near_surface", "% time < 13 cm from floor/ceiling"),
    ("vz_abs_median", "|vertical speed| median (m/s)"),
    ("vz_abs_p95", "|vertical speed| 95% (m/s)"),
    ("gamma_abs_median", "|gamma| median (deg)"),
    ("gamma_abs_p95", "|gamma| 95% (deg)"),
    ("speed_mean", "mean speed (m/s) [B6 8.8]"),
    ("level_q50", "integrated level, median"),
    ("frac_cue_none", "share of steps without vertical cue"),
    ("seconds_per_bat_step", "runtime per bat-step (s)"),
]

FIELD = [
    # column, label, Kloepper key
    ("kl_max_speed", "max speed (m/s)", "max_speed"),
    ("kl_avg_speed", "average speed (m/s)", "avg_speed"),
    ("kl_max_g", "max g-force", "max_g"),
    ("kl_straightness", "straightness index", "straightness"),
    ("kl_avg_curvature", "average curvature (1/m)", "avg_curvature"),
    ("kl_max_curvature", "max curvature (1/m)", "max_curvature"),
    ("kl_mean_pitch", "mean flight-path angle (deg)", "mean_pitch"),
]


def _fmt(values):
    values = pandas.to_numeric(values, errors="coerce").dropna()
    if values.empty:
        return "-"
    return "%.3g [%.3g, %.3g]" % (values.median(), values.min(), values.max())


def load_arena_results():
    if path.exists(arenas_script.SUMMARY_FILE):
        df = arenas_script._load_csv(arenas_script.SUMMARY_FILE)
        return df[df["stop_rule"] == "half"]
    return None


def baseline_cells(arena, column, baselines, arena_results):
    if arena in ORIGINAL_ARENAS and baselines is not None:
        selected = baselines[(baselines["arena"] == arena) & (baselines["condition"] == CONDITION)
                             & (baselines["number_of_bats"] == BASE_BATS)]
        label = "B1/B6" if arena == "branched" else "B2"
        return label, (_fmt(selected[column]) if column in selected.columns and len(selected) else "-")
    if arena_results is not None:
        selected = arena_results[(arena_results["arena"] == arena)
                                 & (arena_results["condition"] == CONDITION)
                                 & (arena_results["number_of_bats"] == BASE_BATS)]
        return "arena run", (_fmt(selected[column]) if column in selected.columns and len(selected) else "-")
    return "baseline", "-"


def summarize():
    if not path.exists(SUMMARY_FILE):
        print("No %s yet. Run the simulations first." % SUMMARY_FILE)
        return
    df = arenas_script._load_csv(SUMMARY_FILE)
    df = df.drop_duplicates(subset=["arena", "config", "condition", "number_of_bats", "replication"],
                            keep="last")
    baselines, baseline_file = arenas_script.load_baselines()
    arena_results = load_arena_results()
    print("Baselines: %s; arena runs: %s" % (baseline_file or "not found",
                                             arenas_script.SUMMARY_FILE if arena_results is not None
                                             else "not found"))
    print("B6 reference (fixed heights): z SD %.2f m, mean speed %.1f m/s, NN mode 3D %.2f m vs "
          "xy %.2f m." % (B6_REFERENCE["z_std"], B6_REFERENCE["speed_mean"],
                          B6_REFERENCE["nn_mode_3d"], B6_REFERENCE["nn_mode_xy"]))
    rows = []
    for (arena, config), group in df.groupby(["arena", "config"]):
        off = df[(df["arena"] == arena) & (df["config"] == "v0_fc0")]
        print("\n=== arena=%s config=%s  (%d runs, %d reached >50%% exit) ==="
              % (arena, config, len(group), int(group["reached_exit"].astype(bool).sum())))
        label, _ = baseline_cells(arena, "steps_run", baselines, arena_results)
        header = [config, "v0_fc0 (this script)", label]
        print("  %-40s" % "metric (median [min, max])" + "".join("%-26s" % h for h in header))
        for column, text in REPORT:
            cells = [_fmt(group[column]) if column in group.columns else "-",
                     _fmt(off[column]) if len(off) and column in off.columns else "-",
                     baseline_cells(arena, column, baselines, arena_results)[1]]
            print("  %-40s" % text + "".join("%-26s" % c for c in cells))
            for name, cell in zip(header, cells):
                rows.append({"table": "baseline", "arena": arena, "config": config,
                             "metric": column, "compared": name, "median [min, max]": cell})

    print("\n=== FIELD PLAUSIBILITY (ranges, NOT targets) ===")
    print("Kloepper et al. 2025: single T. brasiliensis diving into a canyon roost in open air "
          "(per-bat range, mean).")
    print("Brasar 2026: Myotis in a 5 x 3 x 1.6 m chamber; his numbers are tracker FILTER "
          "thresholds, not measurements.")
    print("Simulated: per-bat values pooled over the runs of a configuration: median of per-run "
          "medians [lowest bat, highest bat].")
    for (arena, config), group in df.groupby(["arena", "config"]):
        print("\n  %s / %s" % (arena, config))
        for column, text, key in FIELD:
            lo, hi, mean = VK.KLOEPPER[key]
            med = pandas.to_numeric(group[column + "_med"], errors="coerce").median()
            low = pandas.to_numeric(group[column + "_min"], errors="coerce").min()
            high = pandas.to_numeric(group[column + "_max"], errors="coerce").max()
            sim = "%.3g [%.3g, %.3g]" % (med, low, high)
            field = ("%s-%s" % (lo, hi) if numpy.isfinite(lo) else "-") + \
                    (" (mean %s)" % mean if numpy.isfinite(mean) else "")
            print("    %-32s sim %-26s Kloepper %s" % (text, sim, field))
            rows.append({"table": "field", "arena": arena, "config": config, "metric": column,
                         "compared": "sim", "median [min, max]": sim})
        for column, text in (("br_frac_pass", "share of steps passing Brasar acc/turn/displacement"),
                             ("br_frac_speed7_ok", "share of steps <= 7 m/s (Brasar, by design low)"),
                             ("br_acc_p95", "acceleration 95% (m/s2), Brasar limit 30"),
                             ("br_turn25_p95", "turn per 25 ms 95% (deg), Brasar limit 50")):
            print("    %-52s %s" % (text, _fmt(group[column])))
            rows.append({"table": "field", "arena": arena, "config": config, "metric": column,
                         "compared": "sim", "median [min, max]": _fmt(group[column])})
    out_file = path.join("tables", "vertical_comparison.csv")
    pandas.DataFrame(rows).to_csv(out_file, index=False)
    print("\nSaved %s" % out_file)


# --------------------------------------------------------------------------
# --verify: regression and unit checks
# --------------------------------------------------------------------------
def _quiet():
    stack = contextlib.ExitStack()
    sink = stack.enter_context(open(os.devnull, "w"))
    stack.enter_context(contextlib.redirect_stdout(sink))
    stack.enter_context(warnings.catch_warnings())
    warnings.simplefilter("ignore")
    return stack


def _seeded_branched(seed):
    random.seed(seed)
    numpy.random.seed(seed)
    return ReadArena.read_arena("branched", scale=ORIGINAL_SCALE, plot=False)


def verify_regression(n_bats, steps, seeds=(101, 202)):
    ok = True
    for seed in seeds:
        logs = []
        for cls, kw in ((Swarm.Swarm, {}),
                        (VS.VerticalSwarm, {"vertical": False, "floor_ceiling_acoustics": False})):
            arena = _seeded_branched(seed)
            with _quiet():
                swarm = cls(n_bats, arena=arena, **kw)
                swarm.set_perched_bats(0.25)
                for _ in range(steps):
                    swarm.simulation_step()
                    swarm.remove_bats_in_end_region()
            logs.append((swarm.export_bat_data(), swarm.outside_positions,
                         arena["edge_points"].copy()))
        (a, oa, ea), (b, ob, eb) = logs
        diff = numpy.abs(a[["x", "y", "z"]].values - b[["x", "y", "z"]].values).max()
        same = a.equals(b) and oa == ob and numpy.array_equal(ea, eb)
        ok &= (diff == 0) and same
        print("  seed %d, %d bats x %d steps: max |position difference| = %g, logs/crossings/arena "
              "identical: %s" % (seed, n_bats, steps, diff, same))
    return ok


def verify_units():
    ok = True

    def report(name, good, detail=""):
        nonlocal ok
        ok &= bool(good)
        print("  %-62s %s %s" % (name, "ok" if good else "FAIL", detail))

    # 1. pitch sign convention
    bat = Bat.Bat(logger="simple")
    bat.goto(x=0, y=0, z=0, yaw=0, pitch=20, update_log=False)
    bat.motion(speed=1, time=1, steps=1, update_log=False)
    report("pyBat pitch +20 moves the bat DOWN (so gamma = -pitch)", bat.z < -0.3,
           "(z after 1 m: %.3f)" % bat.z)
    bat.goto(x=0, y=0, z=0, yaw=0, pitch=0, update_log=False)
    el = bat.world2bat(numpy.array([[0, 0, 1.0], [0, 0, -1.0]]), spherical=True)[:, 1]
    report("world2bat elevation > 0 above the bat", el[0] == 90 and el[1] == -90)

    # 2. heading / gamma decoupling: gamma held at 0 reproduces Bat.motion
    arena = _seeded_branched(5)
    with _quiet():
        swarm = VS.VerticalSwarm(2, arena=arena, vertical=True, floor_ceiling_acoustics=False)
    rng = numpy.random.RandomState(0)
    a = swarm.active_bats[0]
    b = copy.deepcopy(a)
    worst = 0.0
    for _ in range(50):
        speed = 9.0
        rot = Swarm.Holderied.turning_rate(speed) * rng.choice([-1, 1])
        swarm.vertical_motion(a, rot, speed, 0)
        b.motion(body_y=rot, speed=speed, time=swarm.pulse_interval, steps=1, update_log=False)
        worst = max(worst, float(numpy.abs(a.position - b.position).max()))
    report("gamma = 0: vertical_motion matches Bat.motion over 50 steps", worst < 1e-9,
           "(max diff %.2e m)" % worst)
    # with gamma fixed at 25 deg the heading change and ground track direction are unchanged
    swarm.tau_relax = 1e12
    a.gamma = 25.0
    heading0 = a.heading
    p0 = a.position.copy()
    rot = Swarm.Holderied.turning_rate(9.0)
    swarm.vertical_motion(a, rot, 9.0, 0)
    d = a.position - p0
    expected_heading = heading0 + rot * swarm.pulse_interval
    ground = math.degrees(math.atan2(d[1], d[0]))
    report("gamma = 25: yaw rate unchanged, ground track along heading",
           abs(VS.Geometry.map2pi(a.heading - expected_heading)) < 1e-9
           and abs(VS.Geometry.map2pi(ground - expected_heading)) < 1e-9
           and abs(math.degrees(math.atan2(d[2], math.hypot(d[0], d[1]))) - 25) < 1e-6,
           "(climb angle of step %.3f deg)" % math.degrees(math.atan2(d[2], math.hypot(d[0], d[1]))))
    report("body pitch equals -gamma", abs(a.body_abs.pitch + 25) < 1e-6,
           "(pitch %.3f)" % a.body_abs.pitch)
    # vertical turn rate respects A_TOTAL
    a.gamma = 0.0
    swarm.vertical_motion(a, rot, 9.0, +1)
    a_h = 9.0 * abs(math.radians(rot))
    expected = math.degrees(math.sqrt(VS.A_TOTAL ** 2 - a_h ** 2) / 9.0 * swarm.pulse_interval)
    report("steer up at 9 m/s, 2 g horizontal: dgamma = sqrt(30^2-a_h^2)/v*dt",
           abs(a.gamma - expected) < 1e-9, "(%.3f deg per step)" % a.gamma)
    a.gamma = 39.0
    swarm.vertical_motion(a, rot, 9.0, +1)
    report("gamma limited to GAMMA_UP_MAX", a.gamma == VS.GAMMA_UP_MAX, "(%.1f)" % a.gamma)

    # 3. floor / ceiling clamping and counting
    swarm.tau_relax = VS.TAU_RELAX
    low, high = swarm.bounds(a.x, a.y)
    a.goto(z=low + 0.05, update_log=False)
    a.gamma, a.speed = -40.0, 9.0
    swarm.vertical_motion(a, 0.0, 9.0, -1)
    crossed = swarm.check_floor_ceiling(a)
    report("floor crossing: counted, z clamped, 1 m/s, gamma 0",
           crossed == (True, False) and abs(a.z - (low + VS.CLAMP_MARGIN)) < 1e-9 and a.speed == 1
           and a.gamma == 0 and abs(a.body_abs.pitch) < 1e-9 and len(swarm.floor_positions) == 1,
           "(z = %.3f, floor %.3f)" % (a.z, low))
    a.goto(z=high - 0.05, update_log=False)
    a.gamma, a.speed = 40.0, 9.0
    swarm.vertical_motion(a, 0.0, 9.0, +1)
    crossed = swarm.check_floor_ceiling(a)
    report("ceiling crossing: counted separately, z clamped",
           crossed == (False, True) and abs(a.z - (high - VS.CLAMP_MARGIN)) < 1e-9
           and len(swarm.ceiling_positions) == 1 and len(swarm.floor_positions) == 1)
    a.goto(z=(low + high) / 2, update_log=False)
    report("inside the bounds: nothing counted", swarm.check_floor_ceiling(a) == (False, False))

    # 4. above/below split
    up, down = VS.split_above_below(numpy.array([-30, -5.1, -4, 0, 4, 5.1, 60]), 5.0)
    report("split: dead zone +-5 deg belongs to neither half",
           list(up) == [False, False, False, False, False, True, True]
           and list(down) == [True, True, False, False, False, False, False])
    report("decision: lower louder -> up, upper louder -> down, small -> none",
           VS.vertical_decision(100, 150)[0] == 1 and VS.vertical_decision(150, 100)[0] == -1
           and VS.vertical_decision(100, 105)[0] == 0)
    # elevation column matches pulse geometry: every floor echo below, every ceiling echo above
    arena = _seeded_branched(7)
    with _quiet():
        swarm = VS.VerticalSwarm(5, arena=arena, vertical=True)
        swarm.set_perched_bats(0.25)
        cue = swarm.vertical_cue(0)
    p = cue["pulses"]
    report("elevation column: all floor rows < 0, all ceiling rows > 0",
           (p.loc[p.surface == "floor", "elevation"] < 0).all()
           and (p.loc[p.surface == "ceiling", "elevation"] > 0).all()
           and not p["elevation"].isna().any())
    # end-to-end: a bat 0.15 m above the floor / below the ceiling, the other bats
    # moved to the centre points farthest away (so the surfaces dominate the cue)
    with _quiet():
        target = swarm.active_bats[0]
        centres = arena["center_points"]
        far = numpy.argsort(-numpy.hypot(centres[:, 0] - target.x, centres[:, 1] - target.y))
        for i, other in enumerate(swarm.active_bats[1:]):
            c = centres[far[3 * i]]
            other.goto(x=c[0], y=c[1], z=0.0, update_log=False)
        low, high = swarm.bounds(target.x, target.y)
        signs = {}
        for name, z in (("near floor", low + 0.15), ("mid", (low + high) / 2), ("near ceiling", high - 0.15)):
            target.goto(z=z, update_log=False)
            votes = [swarm.vertical_cue(0)["vertical_sign"] for _ in range(5)]
            signs[name] = votes
    report("0.15 m above floor -> steer up (5 random draws)", sum(v > 0 for v in signs["near floor"]) >= 4,
           str(signs["near floor"]))
    report("0.15 m below ceiling -> steer down (5 random draws)",
           sum(v < 0 for v in signs["near ceiling"]) >= 4, str(signs["near ceiling"]))
    print("  %-62s %s" % ("(info) at mid height the cue is", str(signs["mid"])))

    # 5. floor/ceiling never mask wall echoes
    def wall_rows(fc):
        arena = _seeded_branched(9)
        with _quiet():
            s = VS.VerticalSwarm(5, arena=arena, vertical=True, floor_ceiling_acoustics=fc)
            s.set_perched_bats(0.25)
            pulses, _, _, _ = s.get_pulses_single_bat(0)
            pulses, _, _ = s.add_vertical_columns(0, pulses)
        walls = pulses[pulses.surface == "wall"]
        return walls, pulses
    w_off, p_off = wall_rows(False)
    w_on, p_on = wall_rows(True)
    sel_off = w_off["maxed"].values > VS.MASKED_LEVEL
    sel_on = w_on["maxed"].values > VS.MASKED_LEVEL
    report("wall echoes selected with floor/ceiling on == off (same bat position)",
           len(w_off) == len(w_on) and numpy.array_equal(sel_off, sel_on)
           and numpy.allclose(w_off["distance"].values, w_on["distance"].values),
           "(%d selected wall rows of %d; %d floor/ceiling rows added)"
           % (sel_on.sum(), len(w_on), (p_on.surface.isin(["floor", "ceiling"])).sum()))

    # 6. kinematics
    print("  kinematics self-test:")
    ok &= VK.self_test(verbose=False)
    print("  %-62s %s" % ("VerticalKinematics.self_test()", "ok" if ok else "FAIL"))
    return ok


# --------------------------------------------------------------------------
# --diagnostics: grid spacing, runtime, levels, mode agreement
# --------------------------------------------------------------------------
def deterministic_surface_level(focus_bat, points):
    """Power sum (dB) of the selected surface echoes without the random target
    strength / spreading terms (mean values used): emission + hearing (max of the
    ears) - 30 log10(d) - 2 * attenuation * d - 12 dB."""
    nose, left, right, attenuation = PulseGeneration.stored_hrtfs["mid"]
    rel = numpy.atleast_2d(focus_bat.world2bat(points, spherical=True))
    az, el, d = rel[:, 0], rel[:, 1], numpy.maximum(rel[:, 2], 0.1)
    level = (nose((az, el)) + numpy.maximum(left((az, el)), right((az, el)))
             - 30 * numpy.log10(d) - 2 * attenuation * d - 12)
    return 10 * numpy.log10(numpy.sum(10 ** (level / 10)))


def diagnostics_spacing():
    print("\nFloor/ceiling grid spacing and radius (deterministic level of the selected echoes, "
          "bats at 10-90%% of the corridor height; reference spacing %.2f m):" % VS.SURFACE_SPACING)
    spacings = (0.05, 0.1, 0.2)
    for arena_name in ("branched", "sloped"):
        numpy.random.seed(3)
        arena = build_arena(arena_name)
        grids = {s: VS.surface_grid(arena, s) for s in spacings}
        rng = numpy.random.RandomState(4)
        start = arena["start_region"]
        centres = arena["center_points"]
        xy = numpy.vstack((start[rng.choice(len(start), 5)], centres[rng.choice(len(centres), 15)]))
        levels = {s: [] for s in spacings}
        n_sel = {s: [] for s in spacings}
        seconds = {s: [] for s in spacings}
        radius_diff = []
        floor = arena.get("floor_height") or VS.FlatFloor()
        for x, y, _ in xy:
            low, high = VS.corridor_bounds(floor, VS.CORRIDOR_HEIGHT, x, y)
            for frac in (0.1, 0.3, 0.5, 0.7, 0.9):
                bat = Bat.Bat(logger="simple")
                bat.goto(x=x, y=y, z=low + frac * (high - low), yaw=rng.uniform(-180, 180),
                         update_log=False)
                for spacing, grid in grids.items():
                    for surface in ("floor", "ceiling"):
                        t0 = time.time()
                        pts, _ = VS.select_surface_points(grid, VS.SURFACE_RADIUS, bat, surface)
                        seconds[spacing].append(time.time() - t0)
                        levels[spacing].append(deterministic_surface_level(bat, pts))
                        n_sel[spacing].append(len(pts))
                        if spacing == VS.SURFACE_SPACING:
                            pts_all, _ = VS.select_surface_points(grid, 50.0, bat, surface)
                            radius_diff.append(abs(deterministic_surface_level(bat, pts_all)
                                                   - levels[spacing][-1]))
        reference = numpy.array(levels[VS.SURFACE_SPACING])
        for spacing in spacings:
            d = numpy.abs(numpy.array(levels[spacing]) - reference)
            print("  %-9s spacing %.2f m: %4.1f selected points per surface, selection %.1f ms; "
                  "|level - level(%.2f m)| median %.2f dB, 95%% %.2f dB, max %.2f dB"
                  % (arena_name, spacing, numpy.mean(n_sel[spacing]), 1000 * numpy.mean(seconds[spacing]),
                     VS.SURFACE_SPACING, numpy.median(d), numpy.quantile(d, 0.95), d.max()))
        r = numpy.array(radius_diff)
        print("  %-9s radius %.0f m vs 50 m (spacing %.2f m): |level difference| max %.3f dB"
              % (arena_name, VS.SURFACE_RADIUS, VS.SURFACE_SPACING, r.max()))


def _diagnostic_variant(task):
    name, kwargs, use_swarm, n_bats, steps, seed = task
    arena = _seeded_branched(seed)
    with _quiet():
        if use_swarm:
            swarm = Swarm.Swarm(n_bats, arena=arena)
        else:
            swarm = VS.VerticalSwarm(n_bats, arena=arena, **kwargs)
        swarm.set_perched_bats(0.25)
        times = []
        for _ in range(steps):
            t0 = time.time()
            swarm.simulation_step()
            times.append(time.time() - t0)
            swarm.remove_bats_in_end_region()
    data = swarm.export_bat_data()
    step0 = data[data.simulation_step == 0]
    out = {"name": name, "time_per_step": float(numpy.mean(times)),
           "level_median_step0": float(step0["max_integrated"].median()),
           "level_median_all": float(data["max_integrated"].median()),
           "rows_per_bat_step": NAN, "surface_rows": NAN, "floor_echoes": NAN, "ceiling_echoes": NAN,
           "agree_louder_ear": NAN, "agree_other_masking": NAN, "n_agree": 0,
           "step0_levels": step0.sort_values("focus_bat")["max_integrated"].values}
    if "n_surface_rows" in data.columns:
        out.update(surface_rows=float(data["n_surface_rows"].mean()),
                   floor_echoes=float(data["n_floor_echoes"].mean()),
                   ceiling_echoes=float(data["n_ceiling_echoes"].mean()))
    if kwargs.get("diagnose_modes"):
        full = data["vertical_sign"].values
        out["agree_louder_ear"] = float((data["vertical_sign_louder_ear"].values == full).mean())
        out["agree_other_masking"] = float((data["vertical_sign_other_masking"].values == full).mean())
        out["n_agree"] = len(full)
    return out


def diagnostics_runtime(n_bats, steps, workers):
    print("\nRuntime and level comparison (branched, %d bats, %d steps, same seed: step 0 is "
          "the same swarm state in every variant):" % (n_bats, steps))
    variants = [
        ("Swarm (original)", {}, True),
        ("v0_fc0 (VerticalSwarm off)", {"vertical": False, "floor_ceiling_acoustics": False}, False),
        ("v0_fc1 (floor/ceiling only)", {"vertical": False, "floor_ceiling_acoustics": True}, False),
        ("v1_fc1 full (default)", {"vertical": True, "floor_ceiling_acoustics": True}, False),
        ("v1_fc1 louder_ear", {"vertical": True, "floor_ceiling_acoustics": True,
                               "vertical_mode": "louder_ear"}, False),
        ("v1_fc1 full, masked rows dropped", {"vertical": True, "floor_ceiling_acoustics": True,
                                           "drop_masked": True}, False),
        ("v1_fc1 full + alternative decisions", {"vertical": True, "floor_ceiling_acoustics": True,
                                                 "diagnose_modes": True}, False),
    ]
    tasks = [(name, kw, use, n_bats, steps, 555) for name, kw, use in variants]
    if workers > 1:
        with multiprocessing.Pool(workers) as pool:
            results = pool.map(_diagnostic_variant, tasks)
    else:
        results = [_diagnostic_variant(t) for t in tasks]
    reference = results[0]["time_per_step"]
    base_levels = results[1]["step0_levels"]
    print("  %-38s %10s %8s %13s %13s %12s %14s" % ("variant", "s/step", "x orig", "level med s0",
                                                    "level med all", "extra rows", "floor/ceil echo"))
    for r in results:
        print("  %-38s %10.1f %8.2f %13.1f %13.1f %12s %14s"
              % (r["name"], r["time_per_step"], r["time_per_step"] / reference,
                 r["level_median_step0"], r["level_median_all"],
                 "-" if not numpy.isfinite(r["surface_rows"]) else "%.0f" % r["surface_rows"],
                 "-" if not numpy.isfinite(r["floor_echoes"]) else
                 "%.1f / %.1f" % (r["floor_echoes"], r["ceiling_echoes"])))
    fc = results[2]["step0_levels"]
    if len(fc) == len(base_levels):
        change = (fc - base_levels) / base_levels * 100
        print("  step 0, paired per bat: max_integrated with floor/ceiling vs without: median change "
              "%+.1f%% (range %+.1f%% .. %+.1f%%)" % (numpy.median(change), change.min(), change.max()))
    for r in results:
        if r["n_agree"]:
            print("  decision agreement with the default full mode over %d bat-steps: louder-ear "
                  "mode %.1f%%, masked rows dropped %.1f%%"
                  % (r["n_agree"], 100 * r["agree_louder_ear"], 100 * r["agree_other_masking"]))


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Swarm runs with vertical movement.")
    parser.add_argument("--arenas", nargs="+", default=None,
                        help="only these arenas (default: all of the experiment set)")
    parser.add_argument("--configs", nargs="+", default=None,
                        help="only these configuration tags, e.g. v1_fc1 v1_fc0 (default: all)")
    parser.add_argument("--sensitivity", action="store_true",
                        help="also H in {1.6, 4.0} m and GAMMA_MAX in {20, 58} deg (branched, sloped)")
    parser.add_argument("--replications", type=int, default=REPLICATIONS)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--workers", type=int, default=1,
                        help="runs in parallel (default 1; each 25-bat run needs ~1 GB RAM)")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and checks, then exit")
    parser.add_argument("--smoke-test", action="store_true",
                        help="5 bats, 5 steps per configuration, nothing saved")
    parser.add_argument("--overwrite", action="store_true",
                        help="rerun runs whose result file already exists")
    parser.add_argument("--summarize", action="store_true",
                        help="compare finished runs with the baselines and the field ranges")
    parser.add_argument("--recompute", action="store_true",
                        help="rebuild vertical_summary.csv from the saved .pck files")
    parser.add_argument("--verify", action="store_true",
                        help="regression against Swarm.Swarm and unit checks")
    parser.add_argument("--verify-bats", type=int, default=5)
    parser.add_argument("--verify-steps", type=int, default=30)
    parser.add_argument("--diagnostics", action="store_true",
                        help="grid spacing check, runtime, levels and decision agreement")
    parser.add_argument("--diagnostic-bats", type=int, default=BASE_BATS)
    parser.add_argument("--diagnostic-steps", type=int, default=3)
    args = parser.parse_args()

    if args.summarize:
        summarize()
        return
    if args.recompute:
        recompute()
        return
    if args.verify:
        print("Regression: VerticalSwarm(vertical=False, floor_ceiling_acoustics=False) vs Swarm.Swarm")
        ok = verify_regression(args.verify_bats, args.verify_steps)
        print("Unit checks:")
        ok &= verify_units()
        print("\nVERIFY %s" % ("PASSED" if ok else "FAILED"))
        sys.exit(0 if ok else 1)
    if args.diagnostics:
        diagnostics_spacing()
        diagnostics_runtime(args.diagnostic_bats, args.diagnostic_steps, args.workers)
        return

    configs = build_configs(args.arenas, args.sensitivity, args.configs)
    if not configs:
        print("No configuration matches --arenas %s --configs %s" % (args.arenas, args.configs))
        return
    n_bats = BASE_BATS
    total = len(configs) * args.replications
    print("Plan: %d configurations x %d replications = %d runs, %d bats, condition '%s', max %d "
          "steps, %d worker(s)" % (len(configs), args.replications, total, n_bats, CONDITION,
                                   args.max_steps, args.workers))
    for cfg in configs:
        print("  arena=%-14s config=%-16s seeds %s"
              % (cfg.arena, config_tag(cfg),
                 ", ".join(str(make_vertical_seed(cfg, CONDITION, n_bats, r))
                           for r in range(min(args.replications, 3)))
                 + (", ..." if args.replications > 3 else "")))
    if args.dry_run:
        describe(configs, n_bats)
        return

    if args.smoke_test:
        for cfg in configs:
            result = run_one(cfg, 5, 0, 5, save=False)
            m = result["metrics"]
            print("OK: %-14s %-16s steps=%d exited=%d wall=%d floor=%d ceiling=%d z_rel SD (all steps)=%.3f "
                  "exit test %s" % (cfg.arena, config_tag(cfg), m["steps_run"], m["exited_bats"],
                                    m["wall_crossings_all"], m["floor_crossings_all"],
                                    m["ceiling_crossings_all"], m["z_rel_std_all"], result["exit_test"]))
        print("Smoke test finished.")
        return

    os.makedirs(VERTICAL_FOLDER, exist_ok=True)
    tasks = []
    for cfg in configs:
        for replication in range(args.replications):
            if path.exists(result_filename(cfg, n_bats, replication)) and not args.overwrite:
                continue
            tasks.append((cfg, n_bats, replication, args.max_steps))
    print("\n%d runs to do, %d already finished.\n" % (len(tasks), total - len(tasks)))
    if not tasks:
        print("Nothing to run. Use --summarize to compare with the baselines.")
        return

    start = time.time()

    def handle(row, done):
        append_summary(row)
        status = "FAILED: " + row["error"] if row["error"] else (
            "steps=%d exit_prob=%.2f wall/floor/ceiling events=%d/%d/%d z_rel SD=%.2f"
            % (row["steps_run"], row["exit_prob"], row["collision_events_all"],
               row["floor_events_all"], row["ceiling_events_all"], row["h_sd"]))
        print("[%d/%d] %s/%s rep %d | %s | %.0f s (elapsed %.0f min)"
              % (done, len(tasks), row["arena"], row["config"], row["replication"], status,
                 row["seconds"], (time.time() - start) / 60))
        if not row["error"] and not row["reached_exit"]:
            print("    WARNING: hit the step cap before half the bats exited")

    if args.workers > 1:
        with multiprocessing.Pool(args.workers) as pool:
            for done, row in enumerate(pool.imap_unordered(run_task, tasks), start=1):
                handle(row, done)
    else:
        for done, task in enumerate(tasks, start=1):
            handle(run_task(task), done)
    print("\nFinished. Run 'python SCRIPT_Vertical.py --summarize' to compare with the baselines.")


if __name__ == "__main__":
    main()
