"""
SCRIPT_Cohesion_Analysis.py  -  tables and working plots for cohesion runs (see COHESION.md)

    python SCRIPT_Cohesion_Analysis.py --arena widened
    python SCRIPT_Cohesion_Analysis.py --arena open --patterns "results/base_default_open_000.pck" \
                                       "results/coh-fz_k0p5_e600-668-727-912_*_default_open_000.pck"

Reads results/base_*.pck (original rule) and results/coh-*.pck (cohesion), ONE RUN AT A TIME
(25-bat runs are large). With --arena, files of other arenas are skipped by name.
Metrics as in SCRIPT_Replicate_Paper.py: the first 50 steps are dropped for distances, wall
crossings less than 5 steps apart count as one collision event.

Writes
  tables/cohesion_per_run.csv              one row per run (original rule: cohesion = 'none')
  tables/cohesion_summary_by_condition.csv median/min/max/mean/sd per arena x condition x setting
  tables/cohesion_paired_vs_baseline.csv   setting minus original rule, matched on seed
  output/cohesion_nn_density_<arena>.png   nearest-neighbour distance distributions
  output/cohesion_wall_density_<arena>.png distance-to-wall distributions
  output/cohesion_metrics_<arena>.png      per-run NN mode/mean, collisions, exit time
  output/cohesion_open_timeseries.png      open arena: NN median and spread over time
The figures for reports are made by SCRIPT_Cohesion_Figures.py.
"""
import os

for _folder in ("results", "output", "tables"):
    os.makedirs(_folder, exist_ok=True)

import matplotlib as mpl
mpl.use("Agg")

import argparse
import gc
import glob

import numpy
import pandas
from matplotlib import pyplot
from scipy.stats import gaussian_kde

from library import CohesionMetrics as CM
from pyBat import SaveLoad

INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
# Colours per setting; the original rule is gray.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
REFERENCE_COLOR = "#8c8c8c"


# ---------------------------------------------------------------------------
def short_label(params):
    """Readable label of a setting from its parameter dict (None = original steering)."""
    if not params:
        return "original"
    if params["rule"] == "original":
        return "baseline preset"
    if params["rule"] == "crisp":
        return "crisp %g" % params["crisp_threshold"]
    parts = ["fuzzy k=%g" % params["k_att"]]
    if params.get("guard_full") is None:
        parts.append("no guard")
    if params.get("side") == "graded":
        parts.append("graded side")
    if params.get("adapt"):
        parts.append("adaptive")
    return ", ".join(parts)


def run_files(patterns, arena=None):
    """File names matching the patterns. With --arena, files whose name does not contain
    '_<arena>_' are skipped without opening them (run files are named ..._<arena>_..._000.pck)."""
    files = []
    for pattern in patterns:
        for file_name in sorted(glob.glob(pattern)):
            if arena and ("_%s_" % arena) not in os.path.basename(file_name):
                continue
            if file_name not in files:
                files.append(file_name)
    return files


def load_runs(patterns, arena=None, trim=CM.TRIM):
    """Opens the runs ONE AT A TIME: computes the per-run metrics, keeps only the small arrays
    the plots need (NN distances, wall distances, open-arena time series) and releases the full
    run before opening the next one. Keeps memory use at about one run."""
    rows, runs = [], []
    files = run_files(patterns, arena)
    for i, file_name in enumerate(files, 1):
        result = SaveLoad.pickle_load(file_name)
        if arena and result.get("arena_name") != arena:
            del result
            gc.collect()
            continue
        label = short_label(result.get("cohesion_params"))
        row = CM.run_identity(result, os.path.basename(file_name))
        row["label"] = label
        row.update(CM.run_metrics(result, trim=trim))
        rows.append(row)
        log = CM.bat_log(result)
        light = {
            "_file": os.path.basename(file_name),
            "_label": label,
            "arena_name": result.get("arena_name"),
            "nn_values": numpy.asarray([x for s, nn, _ in result.get("nn_records", []) if s >= trim for x in nn],
                                       dtype=float),
            "wall_values": log.loc[log.simulation_step >= trim, "closest_wall"].to_numpy(dtype=float),
            "open_ts": CM.open_arena_timeseries(result) if result.get("arena_name") == "open" else None,
        }
        runs.append(light)
        del result, log
        gc.collect()
        print("  [%d/%d] %s" % (i, len(files), os.path.basename(file_name)), flush=True)
    return rows, runs


def style(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)


def label_colors(labels):
    """Original steering gray; other settings take categorical slots in order of first appearance."""
    colors, i = {}, 0
    for label in labels:
        if label == "original":
            colors[label] = REFERENCE_COLOR
        elif label not in colors:
            colors[label] = SERIES[i % len(SERIES)]
            i += 1
    return colors


def ordered_labels(per_run):
    labels = list(dict.fromkeys(per_run["label"]))
    return (["original"] if "original" in labels else []) + [l for l in labels if l != "original"]


# ---------------------------------------------------------------------------
def density_plot(runs, column, arena, out, xlabel, target=None, trim=CM.TRIM, source="log"):
    labels = list(dict.fromkeys(["original"] + [r["_label"] for r in runs]))
    labels = [l for l in labels if any(r["_label"] == l for r in runs)]
    colors = label_colors(labels)
    fig, ax = pyplot.subplots(figsize=(7, 4))
    grid = numpy.linspace(0, 3, 600)
    for label in labels:
        values = []
        for r in runs:
            if r["_label"] != label:
                continue
            values += list(r["nn_values"] if source == "nn" else r["wall_values"])
        values = numpy.asarray(values, dtype=float)
        values = values[numpy.isfinite(values) & (values <= 3)]
        if len(values) < 10:
            continue
        y = gaussian_kde(values, bw_method=CM.KDE_BW)(grid)
        n_runs = sum(r["_label"] == label for r in runs)
        ax.plot(grid, y, color=colors[label], lw=2, label="%s (%d runs)" % (label, n_runs))
    if target is not None:
        ax.axvline(target, color=INK, lw=1, ls="--")
        ax.text(target, ax.get_ylim()[1], " real bats %.2f m" % target, color=INK, fontsize=8, va="top")
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel("density", color=INK2)
    ax.set_title(arena, color=INK, fontsize=10, loc="left")
    style(ax)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    pyplot.close(fig)


def metrics_plot(per_run, arena, out):
    sel = per_run[per_run.arena == arena]
    labels = ordered_labels(sel)
    colors = label_colors(labels)
    panels = [("nn_mode_3d", "NN mode (m)", CM.TARGET_NN_MODE), ("nn_mean_3d", "NN mean (m)", CM.TARGET_NN_MEAN),
              ("collision_events_all", "collision events", None), ("exit_time_s", "exit time (s)", None)]
    fig, axes = pyplot.subplots(1, 4, figsize=(12, 0.45 * len(labels) + 1.6), sharey=True)
    for ax, (col, title, target) in zip(axes, panels):
        for i, label in enumerate(labels):
            v = pandas.to_numeric(sel.loc[sel.label == label, col], errors="coerce").dropna()
            jitter = numpy.linspace(-0.12, 0.12, len(v)) if len(v) > 1 else [0]
            ax.scatter(v, i + numpy.asarray(jitter), s=22, color=colors[label], edgecolor="white", lw=0.8, zorder=3)
            if len(v):
                ax.plot([v.median()] * 2, [i - 0.3, i + 0.3], color=INK, lw=2, zorder=4)
        if target is not None:
            ax.axvline(target, color=INK, lw=1, ls="--")
        ax.set_title(title, color=INK, fontsize=9, loc="left")
        style(ax)
    axes[0].set_yticks(range(len(labels)))
    axes[0].set_yticklabels(labels, fontsize=8, color=INK)
    axes[0].invert_yaxis()
    fig.suptitle("%s: one dot per run, bar = median, dashed = real bats" % arena, color=INK2, fontsize=9, x=0.01,
                 ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    pyplot.close(fig)


def open_plot(runs, out):
    runs = [r for r in runs if r.get("arena_name") == "open"]
    if not runs:
        return False
    labels = list(dict.fromkeys(["original"] + [r["_label"] for r in runs]))
    labels = [l for l in labels if any(r["_label"] == l for r in runs)]
    colors = label_colors(labels)
    fig, axes = pyplot.subplots(1, 2, figsize=(10, 3.8))
    for r in runs:
        ts = r["open_ts"]
        if ts is None or ts.empty:
            continue
        for ax, col in zip(axes, ("nn_median", "rg")):
            ax.plot(ts.step, ts[col], color=colors[r["_label"]], lw=1.5, alpha=0.9)
        first_out = ts.loc[ts.share_out >= 0.9, "step"]
        if len(first_out):
            for ax in axes:
                ax.axvline(first_out.iloc[0], color=colors[r["_label"]], lw=0.8, ls=":")
    for label in labels:
        axes[0].plot([], [], color=colors[label], lw=2, label=label)
    axes[0].set_ylabel("NN distance, median over bats (m)", color=INK2)
    axes[1].set_ylabel("group radius of gyration, xy (m)", color=INK2)
    for ax in axes:
        ax.set_xlabel("step (dotted: 90% of bats past the corridor exit)", color=INK2)
        style(ax)
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    pyplot.close(fig)
    return True


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--patterns", nargs="+", default=["results/base_*.pck", "results/coh-*.pck"])
    p.add_argument("--arena", help="only this arena")
    p.add_argument("--trim", type=int, default=CM.TRIM)
    p.add_argument("--tables", default="tables")
    p.add_argument("--plots", default="output")
    args = p.parse_args()

    rows, runs = load_runs(args.patterns, args.arena, args.trim)
    if not runs:
        raise SystemExit("No runs match %s" % args.patterns)
    per_run = pandas.DataFrame(rows)
    per_run.to_csv(os.path.join(args.tables, "cohesion_per_run.csv"), index=False)

    summary = CM.summarize(per_run)
    labels = per_run.drop_duplicates("cohesion").set_index("cohesion")["label"]
    summary.insert(4, "label", summary["cohesion"].map(labels))
    summary.to_csv(os.path.join(args.tables, "cohesion_summary_by_condition.csv"), index=False)
    paired = CM.paired_differences(per_run)
    paired.to_csv(os.path.join(args.tables, "cohesion_paired_vs_baseline.csv"), index=False)

    show = ["arena", "condition", "number_of_bats", "label", "runs", "nn_mode_3d_median", "nn_mean_3d_median",
            "nn_median_3d_median", "pct_agent13_median", "collision_events_all_median", "exit_time_s_median",
            "wall_dist_q05_median", "frac_zone_quiet_median", "frac_zone_comfortable_median",
            "open_rg_growth_median"]
    show = [c for c in show if c in summary.columns]
    with pandas.option_context("display.width", 200, "display.max_columns", 30):
        print(summary[show].round(3).to_string(index=False))
        if not paired.empty:
            print("\nPaired with original steering (same seeds): median difference")
            cols = [c for c in paired.columns if c.endswith("_median") or c in ("cohesion", "arena", "pairs")]
            print(paired[cols].round(3).to_string(index=False))

    for arena in sorted(per_run.arena.unique()):
        arena_runs = [r for r in runs if r.get("arena_name") == arena]
        density_plot(arena_runs, None, arena, os.path.join(args.plots, "cohesion_nn_density_%s.png" % arena),
                     "nearest-neighbour distance (m)", target=CM.TARGET_NN_MODE, trim=args.trim, source="nn")
        density_plot(arena_runs, "closest_wall", arena,
                     os.path.join(args.plots, "cohesion_wall_density_%s.png" % arena),
                     "distance to nearest wall point (m)", trim=args.trim)
        metrics_plot(per_run, arena, os.path.join(args.plots, "cohesion_metrics_%s.png" % arena))
    if open_plot(runs, os.path.join(args.plots, "cohesion_open_timeseries.png")):
        print("Saved output/cohesion_open_timeseries.png")
    print("Saved tables/cohesion_per_run.csv, tables/cohesion_summary_by_condition.csv, "
          "tables/cohesion_paired_vs_baseline.csv and plots in %s/" % args.plots)


if __name__ == "__main__":
    main()
