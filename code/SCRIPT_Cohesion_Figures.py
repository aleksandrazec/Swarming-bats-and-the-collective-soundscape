"""
SCRIPT_Cohesion_Figures.py  -  figures for reports: original rule vs cohesion (main rule), see COHESION.md

    python SCRIPT_Cohesion_Figures.py rule                                    # figure 1, two versions
    python SCRIPT_Cohesion_Figures.py run --arena branched --replication 0    # figure 2
    python SCRIPT_Cohesion_Figures.py spacing --arena widened                 # figure 3 (+ small table)
    python SCRIPT_Cohesion_Figures.py open --replication 0                    # figure 4
    python SCRIPT_Cohesion_Figures.py gif --arena branched --replication 1    # animation, both rules

Colours: original rule gray, cohesion blue, real-bat value black dashed.

Figures (in output/)
  report_fig1a_rule_zones.png        zone memberships (trapezoids) + turn vs loudness
  report_fig1b_rule_bands.png        one panel: turn vs loudness on pull / straight / push bands
  report_fig2_<arena>_<rep>.png      (a) original, (b) cohesion: faint paths + positions at a few moments
  report_fig2_<arena>_<rep>_original.png, ..._cohesion.png   the same panels as separate files
  report_fig3_spacing_<arena>.png    distance to the nearest bat, original vs cohesion vs real bats
  report_anim_<arena>_<rep>.gif      both runs of one seed side by side, animated
  report_fig4_open_<rep>_original.png, ..._cohesion.png, ..._spread.png
                                     leaving the cave: each run alone (cropped to its bats), and the
                                     spread of the group over time

Runs are opened one at a time and only positions are kept (low memory).
The cohesion runs are the main rule with the frozen calibration (no guard, pull strength 0.5).
"""
import os

for _folder in ("results", "output", "tables"):
    os.makedirs(_folder, exist_ok=True)

import matplotlib as mpl
mpl.use("Agg")

import argparse
import gc
import json
from dataclasses import replace

import numpy
import pandas
from matplotlib import pyplot
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from scipy.stats import gaussian_kde

from library import Cohesion
from library import CohesionMetrics as CM
from pyBat import SaveLoad

# ---------------------------------------------------------------------------
# visual language
# ---------------------------------------------------------------------------
INK = "#1d1d1f"
INK2 = "#5f5f66"
GRID = "#e9e9ec"
ROCK = "#ececef"          # outside the cave
WALL = "#8a8a90"
ORIGINAL = "#8c8c8c"
COHESION = "#257de0"
ZONE = {"pull": "#5aa2ea", "straight": "#2fb38f", "push": "#f08a3c"}
RULE_COLOR = {"original": ORIGINAL, "cohesion": COHESION}
RULE_NAME = {"original": "Original rule", "cohesion": "With cohesion"}

MAIN_TAG = "fz_k0p5_e600-668-727-912_nog_sg"      # main rule, frozen calibration
CALIBRATION = "results/cohesion_calibration.json"

pyplot.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.edgecolor": "#c7c7cc", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})


# ---------------------------------------------------------------------------
# calibration: edges and the level -> typical distance conversion
# ---------------------------------------------------------------------------
def load_calibration(file_name=CALIBRATION):
    with open(file_name) as f:
        data = json.load(f)
    keys = ("quiet_full", "comfort_low", "comfort_high", "loud_full", "ild_scale", "adapt_ref")
    params = replace(Cohesion.PRESETS["fuzzy_cohesion_noguard"],
                     **{k: v for k, v in data["proposed"].items() if k in keys})
    return params, data["fit"]["a"], data["fit"]["b"]


def distance_to_level(distance, a, b):
    return a + b * numpy.log(numpy.asarray(distance, dtype=float))


def add_distance_axis(ax, a, b, distances=(1.5, 1.0, 0.75, 0.5, 0.35, 0.25, 0.17)):
    top = ax.twiny()
    top.set_xlim(ax.get_xlim())
    ticks = [distance_to_level(d, a, b) for d in distances]
    keep = [(t, d) for t, d in zip(ticks, distances) if ax.get_xlim()[0] <= t <= ax.get_xlim()[1]]
    top.set_xticks([t for t, _ in keep])
    top.set_xticklabels(["%g" % d for _, d in keep])
    top.set_xlabel("typical distance to the nearest bat at this loudness (m)", color=INK2)
    top.spines["top"].set_visible(True)
    top.spines["right"].set_visible(False)
    return top


# ---------------------------------------------------------------------------
# figure 1: the rule
# ---------------------------------------------------------------------------
def rule_curves(params, levels):
    w = numpy.array([Cohesion.memberships(L, params) for L in levels])
    g = numpy.array([Cohesion.turn_fraction(L, 1.0, params).g for L in levels])
    return w, g   # w columns: guard, quiet, comfortable, loud ; g > 0 away, < 0 toward


def figure_rule(cal_file):
    params, a, b = load_calibration(cal_file)
    lo, hi = 300.0, 1150.0
    levels = numpy.linspace(lo, hi, 1500)
    w, g = rule_curves(params, levels)

    # ---- version A: zone memberships (trapezoids) + turn ----------------------------
    fig, (a1, a2) = pyplot.subplots(2, 1, figsize=(6.8, 5.4), sharex=True,
                                    gridspec_kw={"height_ratios": [1, 1.15], "hspace": 0.12})
    for col, key, label in ((1, "pull", "too quiet:\npull closer"), (2, "straight", "comfortable:\nfly straight"),
                            (3, "push", "too loud:\npush away")):
        a1.fill_between(levels, 0, w[:, col], color=ZONE[key], alpha=0.25, lw=0)
        a1.plot(levels, w[:, col], color=ZONE[key], lw=2)
        peak = levels[numpy.argmax(w[:, col])] if key != "push" else hi - 110
        if key == "pull":
            peak = lo + 90
        a1.text(peak, 1.07, label, color=INK, ha="center", va="bottom", fontsize=8.5)
    a1.set_ylim(0, 1.42)
    a1.set_yticks([0, 0.5, 1])
    a1.set_ylabel("how much each zone\napplies (0 to 1)")
    a1.set_xlim(lo, hi)
    add_distance_axis(a1, a, b)

    turn_panel(a2, levels, g, params, bands=False)
    a2.set_xlabel("loudness the bat hears (louder ear, model units)")
    fig.savefig("output/report_fig1a_rule_zones.png")
    pyplot.close(fig)
    print("Saved output/report_fig1a_rule_zones.png")

    # ---- version B: one panel, zones as background bands ----------------------------
    fig, ax = pyplot.subplots(figsize=(6.8, 3.6))
    turn_panel(ax, levels, g, params, bands=True)
    ax.set_xlabel("loudness the bat hears (louder ear, model units)")
    ax.set_xlim(lo, hi)
    add_distance_axis(ax, a, b)
    fig.savefig("output/report_fig1b_rule_bands.png")
    pyplot.close(fig)
    print("Saved output/report_fig1b_rule_bands.png")


def turn_panel(ax, levels, g, params, bands):
    if bands:
        edges = [(levels[0], params.quiet_full, "pull", "pull closer"),
                 (params.comfort_low, params.comfort_high, "straight", "fly\nstraight"),
                 (params.loud_full, levels[-1], "push", "push away")]
        for x0, x1, key, text in edges:
            ax.axvspan(x0, x1, color=ZONE[key], alpha=0.18, lw=0)
            ax.text((x0 + x1) / 2, 1.18, text, color=INK, ha="center", va="top", fontsize=8.5)
        for x0, x1 in ((params.quiet_full, params.comfort_low), (params.comfort_high, params.loud_full)):
            ax.axvspan(x0, x1, color="#f4f4f6", lw=0)
            ax.text((x0 + x1) / 2, -1.2, "gradual\nchange", color=INK2, ha="center", va="bottom", fontsize=7)
    ax.axhline(0, color="#c7c7cc", lw=0.8)
    ax.plot(levels, -numpy.ones_like(levels), color=ORIGINAL, lw=1.6, ls="--", label="original rule: always full turn away")
    ax.plot(levels, -g, color=COHESION, lw=2.6, label="cohesion rule")
    ax.set_ylim(-1.25, 1.25)
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.set_yticklabels(["full turn\naway", "half turn\naway", "straight", "half turn\ntoward", "full turn\ntoward"])
    ax.set_ylabel("turn")
    if bands:
        ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.16), fontsize=8, facecolor="white", framealpha=0.85,
                  frameon=True, edgecolor="none")
    else:
        ax.legend(loc="upper right", fontsize=8)


# ---------------------------------------------------------------------------
# loading runs (one at a time, positions only)
# ---------------------------------------------------------------------------
def run_file(rule, arena, replication, bats=25):
    bats_tag = "" if bats == 25 else "_%dbats" % bats
    end = "default_%s%s_%03d.pck" % (arena, bats_tag, replication)
    name = "results/base_" + end if rule == "original" else "results/coh-%s_%s" % (MAIN_TAG, end)
    return name if os.path.exists(name) else None


def bat_tracks(swarm):
    """Per-step log of every bat with a fixed bat number. The 'focus_bat' column of the log is the
    bat's position in the list of active bats, which shifts when bats leave through the exit, so
    each bat's own log is read instead."""
    parts = []
    for number, bat in enumerate(swarm.all_bats):
        data = bat.logger.export()
        if len(data):
            data = data[["simulation_step", "x", "y"]].copy()
            data["bat"] = number
            parts.append(data)
    return pandas.concat(parts, ignore_index=True)


def load_positions(file_name, trim=CM.TRIM):
    result = SaveLoad.pickle_load(file_name)
    log = bat_tracks(result["swarm"])
    arena = result["arena"]
    light = {
        "bat": log["bat"].to_numpy(),
        "step": log["simulation_step"].to_numpy(dtype=int),
        "xy": log[["x", "y"]].to_numpy(dtype=float),
        "outline": numpy.asarray(arena.get("sorted_edge_points", arena["edge_points"]), dtype=float)[:, :2],
        "edges": numpy.asarray(arena["edge_points"], dtype=float)[:, :2],
        "open": result.get("arena_name") == "open",
        "nn": numpy.asarray([x for s, nn, _ in result.get("nn_records", []) if s >= trim for x in nn], dtype=float),
        "metrics": CM.run_metrics(result, trim=trim),
        "series": CM.open_arena_timeseries(result) if result.get("arena_name") == "open" else None,
    }
    del result, log
    gc.collect()
    return light


# ---------------------------------------------------------------------------
# figure 2 and 4: one run as a picture
# ---------------------------------------------------------------------------
def shades(color, n):
    """n shades of one colour, light (early) to dark (late)."""
    base = numpy.array(to_rgb(color))
    light = base + (1 - base) * 0.62
    dark = base * 0.55
    cmap = LinearSegmentedColormap.from_list("s", [light, base, dark])
    return [cmap(x) for x in numpy.linspace(0, 1, n)]


def draw_cave(ax, run):
    if run["open"]:
        ax.scatter(run["edges"][:, 0], run["edges"][:, 1], s=5, color=WALL, lw=0, zorder=2)
    else:
        ax.set_facecolor(ROCK)
        ax.fill(run["outline"][:, 0], run["outline"][:, 1], color="white", zorder=0)
        ring = numpy.vstack([run["outline"], run["outline"][:1]])
        ax.plot(ring[:, 0], ring[:, 1], color=WALL, lw=1.3, zorder=2)


def moments(run, n, first_s=0.6):
    """n moments from first_s seconds to the last step at which >= 80% of the bats are still flying."""
    steps = run["step"]
    counts = numpy.bincount(steps)
    total = counts.max()
    flying = numpy.nonzero(counts >= 0.8 * total)[0]
    last = int(flying.max()) if len(flying) else int(steps.max())
    first = min(int(round(first_s / CM.STEP_SECONDS)), last)
    return [int(round(s)) for s in numpy.linspace(first, last, n)]


def nice_bar(width):
    """A round scale-bar length of about 12% of the picture width."""
    for length in (1, 2, 5, 10, 20, 50, 100):
        if length >= 0.12 * width:
            return length
    return 100


def draw_run(ax, run, rule, n_moments, scale_bar=None, limits=None):
    """Faint path of every bat, plus all bat positions at n_moments moments (light = early, dark = late)."""
    draw_cave(ax, run)
    # faint paths, one line per bat
    for bat in numpy.unique(run["bat"]):
        sel = run["bat"] == bat
        order = numpy.argsort(run["step"][sel])
        xy = run["xy"][sel][order]
        ax.plot(xy[:, 0], xy[:, 1], color="#b9b9bf", lw=0.6, alpha=0.55, zorder=3)
    # positions at a few moments, light (early) to dark (late)
    times = moments(run, n_moments)
    colors = shades(RULE_COLOR[rule], len(times))
    for step, color in zip(times, colors):
        sel = run["step"] == step
        pts = run["xy"][sel]
        ax.scatter(pts[:, 0], pts[:, 1], s=16, color=color, edgecolor="white", lw=0.5, zorder=5,
                   label="%.1f s" % (step * CM.STEP_SECONDS))
    ax.set_aspect("equal")
    if limits is not None:
        ax.set_xlim(*limits[0])
        ax.set_ylim(*limits[1])
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if scale_bar is None:
        scale_bar = nice_bar(ax.get_xlim()[1] - ax.get_xlim()[0])
    if scale_bar:
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        bx, by = x0 + 0.03 * (x1 - x0), y0 + 0.05 * (y1 - y0)
        ax.plot([bx, bx + scale_bar], [by, by], color=INK, lw=2.2, zorder=7, solid_capstyle="butt")
        ax.text(bx + scale_bar / 2, by + 0.02 * (y1 - y0), "%g m" % scale_bar, color=INK, fontsize=7.5,
                ha="center", va="bottom", zorder=7)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(times), fontsize=7.5, handletextpad=0.2,
              columnspacing=1.0, title="bat positions at", title_fontsize=7.5, borderaxespad=0.2)
    m = run["metrics"]
    return "typical spacing %.2f m · wall hits %d" % (m["nn_mode_3d"], m["collision_events_all"])


def panel_title(ax, title, info):
    """Title on top, the run's key numbers on a separate line below it."""
    ax.set_title(title, loc="left", color=INK, fontsize=10, pad=16)
    ax.text(0.0, 1.01, info, transform=ax.transAxes, ha="left", va="bottom", color=INK2, fontsize=8)


def shared_limits(runs, pad=1.5):
    pts = numpy.vstack([numpy.vstack([r["xy"], r["edges"]]) for r in runs])
    pts = pts[numpy.isfinite(pts).all(axis=1)]
    (x0, y0), (x1, y1) = pts.min(axis=0) - pad, pts.max(axis=0) + pad
    return (x0, x1), (y0, y1)


def figure_run(arena, replication, n_moments):
    runs = {}
    for rule in ("original", "cohesion"):
        f = run_file(rule, arena, replication)
        if f is None:
            raise SystemExit("Missing %s run for %s, replication %d" % (rule, arena, replication))
        print("  loading %s" % f, flush=True)
        runs[rule] = load_positions(f)
    lim = shared_limits(list(runs.values()))
    wide = (lim[0][1] - lim[0][0]) >= (lim[1][1] - lim[1][0])
    panel_w = 6.0 if wide else 4.2
    panel_h = panel_w * (lim[1][1] - lim[1][0]) / (lim[0][1] - lim[0][0])

    # combined figure: stacked if the arena is wide, side by side if it is tall
    if wide:
        fig, axes = pyplot.subplots(2, 1, figsize=(panel_w, 2 * panel_h + 1.4), gridspec_kw={"hspace": 0.38})
    else:
        fig, axes = pyplot.subplots(1, 2, figsize=(2 * panel_w, panel_h + 0.9), gridspec_kw={"wspace": 0.08})
    for ax, (tag, rule) in zip(axes, (("a", "original"), ("b", "cohesion"))):
        info = draw_run(ax, runs[rule], rule, n_moments, limits=lim)
        panel_title(ax, "(%s) %s" % (tag, RULE_NAME[rule]), info)
    out = "output/report_fig2_%s_%03d.png" % (arena, replication)
    fig.savefig(out)
    pyplot.close(fig)
    print("Saved %s" % out)

    for rule in ("original", "cohesion"):
        fig, ax = pyplot.subplots(figsize=(panel_w, panel_h + 0.5))
        info = draw_run(ax, runs[rule], rule, n_moments, limits=lim)
        panel_title(ax, RULE_NAME[rule], info)
        out = "output/report_fig2_%s_%03d_%s.png" % (arena, replication, rule)
        fig.savefig(out)
        pyplot.close(fig)
        print("Saved %s" % out)


# ---------------------------------------------------------------------------
# figure 3: spacing distribution
# ---------------------------------------------------------------------------
def figure_spacing(arena, replications):
    pooled = {"original": [], "cohesion": []}
    rows = {"original": [], "cohesion": []}
    for rule in ("original", "cohesion"):
        for rep in replications:
            f = run_file(rule, arena, rep)
            if f is None:
                continue
            print("  loading %s" % f, flush=True)
            run = load_positions(f)
            pooled[rule].append(run["nn"])
            rows[rule].append(run["metrics"])
            del run
            gc.collect()
    if not rows["original"] or not rows["cohesion"]:
        raise SystemExit("Need both original and cohesion runs for %s" % arena)

    fig, ax = pyplot.subplots(figsize=(6.4, 3.4))
    grid = numpy.linspace(0, 2.0, 500)
    for rule in ("original", "cohesion"):
        values = numpy.concatenate(pooled[rule])
        values = values[numpy.isfinite(values) & (values <= 3)]
        y = gaussian_kde(values, bw_method=0.1)(grid)
        peak = grid[numpy.argmax(y)]
        ax.fill_between(grid, 0, y, color=RULE_COLOR[rule], alpha=0.15, lw=0)
        ax.plot(grid, y, color=RULE_COLOR[rule], lw=2.2,
                label="%s (most common %.2f m)" % (RULE_NAME[rule].lower(), peak))
    ax.axvline(CM.TARGET_NN_MODE, color=INK, lw=1.2, ls="--")
    ax.text(CM.TARGET_NN_MODE, ax.get_ylim()[1] * 0.98, " real bats\n 0.47 m", color=INK, fontsize=8,
            va="top", ha="left")
    ax.set_xlim(0, 2.0)
    ax.set_ylim(bottom=0)
    ax.set_yticks([])
    ax.set_xlabel("distance to the nearest bat (m)")
    ax.set_ylabel("how often")
    ax.legend(loc="upper right", fontsize=8)
    n = len(rows["cohesion"])
    ax.set_title("%s arena, 25 bats, %d runs per rule (same starts)" % (arena, n), loc="left", color=INK2,
                 fontsize=8.5)
    out = "output/report_fig3_spacing_%s.png" % arena
    fig.savefig(out)
    pyplot.close(fig)
    print("Saved %s" % out)

    # small table for the report: median over runs
    def med(rule, key):
        vals = [r[key] for r in rows[rule] if numpy.isfinite(r.get(key, numpy.nan))]
        return numpy.median(vals) if vals else numpy.nan
    table = [("typical distance to nearest bat (m)", "nn_mode_3d", "%.2f", "0.47"),
             ("average distance to nearest bat (m)", "nn_mean_3d", "%.2f", "0.69"),
             ("bat-steps with a neighbour closer than 13 cm (%)", "pct_agent13", "%.2f", "0.55"),
             ("wall hits per run", "collision_events_all", "%.0f", "-"),
             ("time until half the bats are out (s)", "exit_time_s", "%.2f", "-")]
    lines = ["| | original rule | with cohesion | real bats |", "|---|---|---|---|"]
    for name, key, fmt, real in table:
        lines.append("| %s | %s | %s | %s |" % (name, fmt % med("original", key), fmt % med("cohesion", key), real))
    text = "\n".join(lines)
    out = "tables/report_table_%s.md" % arena
    with open(out, "w") as f:
        f.write(text + "\n")
    print(text)
    print("Saved %s (medians over %d runs per rule)" % (out, n))


# ---------------------------------------------------------------------------
# figure 4: open arena
# ---------------------------------------------------------------------------
def figure_open(replication, n_moments, shared_scale=False):
    """Three separate figures: original run, cohesion run, spread over time.
    Each run picture is cropped to its own bats (own scale bar) unless shared_scale is set."""
    runs = {}
    for rule in ("original", "cohesion"):
        f = run_file(rule, "open", replication)
        if f is None:
            raise SystemExit("Missing %s open-arena run, replication %d" % (rule, replication))
        print("  loading %s" % f, flush=True)
        runs[rule] = load_positions(f)
    shared = shared_limits(list(runs.values()), pad=2.0) if shared_scale else None

    for rule in ("original", "cohesion"):
        lim = shared or shared_limits([runs[rule]], pad=2.0)
        ratio = (lim[1][1] - lim[1][0]) / (lim[0][1] - lim[0][0])
        width = 6.0
        fig, ax = pyplot.subplots(figsize=(width, width * ratio + 0.9))
        info = draw_run(ax, runs[rule], rule, n_moments, limits=lim).split(" · ")[0]  # no walls out here
        panel_title(ax, RULE_NAME[rule], info)
        out = "output/report_fig4_open_%03d_%s.png" % (replication, rule)
        fig.savefig(out)
        pyplot.close(fig)
        print("Saved %s" % out)

    fig, ax = pyplot.subplots(figsize=(5.2, 3.4))
    exit_time = None
    for rule in ("original", "cohesion"):
        ts = runs[rule]["series"]
        if ts is None or ts.empty:
            continue
        t = ts["step"].to_numpy() * CM.STEP_SECONDS
        ax.plot(t, ts["rg"], color=RULE_COLOR[rule], lw=2.4, label=RULE_NAME[rule].lower())
        out_steps = ts.loc[ts["share_out"] >= 0.9, "step"]
        if rule == "original" and len(out_steps):
            exit_time = out_steps.iloc[0] * CM.STEP_SECONDS
    ax.set_ylim(bottom=0)
    if exit_time is not None:
        ax.axvline(exit_time, color=INK2, lw=0.8, ls=":")
        ax.text(exit_time, ax.get_ylim()[1] * 0.5, " bats leave\n the cave", color=INK2, fontsize=8, va="center")
    ax.set_xlim(left=0)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("how spread out the group is (m)")
    ax.set_title("Spread of the group over time", loc="left", color=INK, fontsize=10)
    ax.grid(color=GRID, lw=0.6)
    ax.legend(fontsize=8.5, loc="upper left")
    out = "output/report_fig4_open_%03d_spread.png" % replication
    fig.savefig(out)
    pyplot.close(fig)
    print("Saved %s" % out)


# ---------------------------------------------------------------------------
# animation: original rule and cohesion side by side
# ---------------------------------------------------------------------------
def figure_gif(arena, replication, every=2, fps=12, trail=8):
    """Animated GIF: both runs of one seed side by side, bats as dots with a short fading trail."""
    from matplotlib.animation import FuncAnimation, PillowWriter
    runs = {}
    for rule in ("original", "cohesion"):
        f = run_file(rule, arena, replication)
        if f is None:
            raise SystemExit("Missing %s run for %s, replication %d" % (rule, arena, replication))
        print("  loading %s" % f, flush=True)
        runs[rule] = load_positions(f)
    lim = shared_limits(list(runs.values()))
    ratio = (lim[1][1] - lim[1][0]) / (lim[0][1] - lim[0][0])
    wide = ratio < 1
    shape = (2, 1) if wide else (1, 2)
    size = (6.0, 2 * 6.0 * ratio + 1.2) if wide else (2 * 4.2, 4.2 * ratio + 0.8)
    fig, axes = pyplot.subplots(*shape, figsize=size)
    artists = []
    for ax, rule in zip(numpy.ravel(axes), ("original", "cohesion")):
        run = runs[rule]
        draw_cave(ax, run)
        ax.set_aspect("equal")
        ax.set_xlim(*lim[0])
        ax.set_ylim(*lim[1])
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(RULE_NAME[rule], loc="left", color=INK, fontsize=10)
        tail = ax.scatter([], [], s=4, color=RULE_COLOR[rule], alpha=0.25, lw=0, zorder=4)
        dots = ax.scatter([], [], s=18, color=RULE_COLOR[rule], edgecolor="white", lw=0.5, zorder=5)
        artists.append((run, tail, dots))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    clock = fig.text(0.98, 0.98, "", ha="right", va="top", color=INK, fontsize=10)
    last = max(int(r["step"].max()) for r in runs.values())

    def update(step):
        for run, tail, dots in artists:
            now = run["step"] == step
            recent = (run["step"] < step) & (run["step"] >= step - trail)
            dots.set_offsets(run["xy"][now] if now.any() else numpy.empty((0, 2)))
            tail.set_offsets(run["xy"][recent] if recent.any() else numpy.empty((0, 2)))
        clock.set_text("%.1f s" % (step * CM.STEP_SECONDS))
        return []

    out = "output/report_anim_%s_%03d.gif" % (arena, replication)
    FuncAnimation(fig, update, frames=range(0, last + 1, every)).save(out, writer=PillowWriter(fps=fps))
    pyplot.close(fig)
    print("Saved %s" % out)


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("figure", choices=["rule", "run", "spacing", "open", "gif"])
    p.add_argument("--arena", default="branched")
    p.add_argument("--replication", type=int, default=0, help="seed for 'run' and 'open'")
    p.add_argument("--replications", default="0,1,2", help="seeds pooled for 'spacing'")
    p.add_argument("--moments", type=int, default=5, help="number of position snapshots per run picture")
    p.add_argument("--calibration", default=CALIBRATION)
    p.add_argument("--shared-scale", action="store_true",
                   help="open: draw both runs at the same scale (default: each cropped to its own bats)")
    args = p.parse_args()
    if args.figure == "rule":
        figure_rule(args.calibration)
    elif args.figure == "run":
        figure_run(args.arena, args.replication, args.moments)
    elif args.figure == "spacing":
        figure_spacing(args.arena, [int(x) for x in args.replications.split(",")])
    elif args.figure == "open":
        figure_open(args.replication, args.moments, args.shared_scale)
    else:
        figure_gif(args.arena, args.replication)


if __name__ == "__main__":
    main()
