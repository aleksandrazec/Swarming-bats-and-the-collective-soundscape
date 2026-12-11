"""
SCRIPT_Cohesion_Calibrate.py  -  zone edges for the cohesion rule, from baseline runs (see COHESION.md)

    python SCRIPT_Cohesion_Calibrate.py          # the defaults reproduce results/cohesion_calibration.json

The rule reacts to loudness, but the target is a spacing in metres (real bats: 0.47 m).
Calibration translates between the two:
  1. Loads the 25-bat baseline runs (original rule, branched arena). For every bat and step it
     pairs the level the bat heard (max_integrated) with the true distance to its nearest
     neighbour (closest_echo). Skipped: the first --trim steps, steps closer than --wall-min
     to a wall (a wall would make the level high without a neighbour) and steps whose
     nearest bat is farther than --nn-max (stragglers flatten the fit at short range).
  2. Fits level = a + b * ln(distance) and prints R^2 and binned medians to check it.
  3. Chooses distances (comfortable zone around 0.47 m, full push-away at 0.17 m, full
     pull beyond 0.75 m) and converts them to levels with the fit: these are the zone edges.
  4. Guard edges (only used by the rejected guard switch) are given directly: 350 = median
     level of the 25-bat no_others runs, 450 = just above their 95th percentile (435).
  5. ild_scale = median |right - left| (graded-side switch), adapt_ref = median level (adaptive switch).
Writes results/cohesion_calibration.json (read by SCRIPT_Cohesion.py --calibration) and
output/cohesion_calibration.png. The file used for all reported runs is frozen in git.
"""
import os

for _folder in ("results", "output", "tables"):
    os.makedirs(_folder, exist_ok=True)

import matplotlib as mpl
mpl.use("Agg")

import argparse
import glob
import json
from dataclasses import replace

import numpy
import pandas
from matplotlib import pyplot

from library import Cohesion
from library import CohesionMetrics as CM
from pyBat import SaveLoad

INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
ZONE_COLORS = {"quiet": "#5aa2ea", "comfortable": "#2fb38f", "loud": "#f08a3c"}


def load_logs(pattern):
    logs = []
    for file_name in sorted(glob.glob(pattern)):
        result = SaveLoad.pickle_load(file_name)
        log = CM.bat_log(result)
        log["run"] = os.path.basename(file_name)
        logs.append(log)
    return logs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pattern", default="results/base_default_branched_[0-9]*.pck",
                   help="25-bat baseline runs, original rule (the [0-9] skips files of other swarm sizes)")
    p.add_argument("--wall-min", type=float, default=1.0, help="m; drop steps closer than this to a wall")
    p.add_argument("--nn-max", type=float, default=2.0, help="m; drop steps whose nearest bat is farther")
    p.add_argument("--trim", type=int, default=CM.TRIM, help="drop the first steps (packed start)")
    p.add_argument("--centre", type=float, default=CM.TARGET_NN_MODE, help="m; centre of the comfortable zone")
    p.add_argument("--comfort-ratio", type=float, default=1.15,
                   help="comfortable zone from centre/ratio to centre*ratio (1.15: 0.41-0.54 m)")
    p.add_argument("--quiet-full-distance", type=float, default=0.75, help="m; full pull beyond this")
    p.add_argument("--loud-full-distance", type=float, default=0.17, help="m; full push-away closer than this")
    p.add_argument("--guard-edges", default="350,450", help="'full,end' levels of the (rejected) guard switch")
    p.add_argument("--out", default="results/cohesion_calibration.json")
    p.add_argument("--plot", default="output/cohesion_calibration.png")
    args = p.parse_args()

    # 1. level / distance pairs
    logs = load_logs(args.pattern)
    if not logs:
        raise SystemExit("No runs match %r. Run SCRIPT_Replicate_Paper.py first or pass --pattern." % args.pattern)
    data = pandas.concat(logs, ignore_index=True)
    d, level, ild = CM.level_distance_pairs(data, wall_min=args.wall_min, trim=args.trim)
    keep = d <= args.nn_max
    print("Keeping NN distance <= %.2f m: %d of %d pairs" % (args.nn_max, keep.sum(), len(d)))
    d, level = d[keep], level[keep]
    print("Runs: %d (%s); bat-steps after step %d: %d; at least %.2f m from walls: %d"
          % (len(logs), args.pattern, args.trim, int((data.simulation_step >= args.trim).sum()),
             args.wall_min, len(d)))
    if len(d) < 50:
        raise SystemExit("Too few pairs for a fit; lower --wall-min or --trim.")

    # 2. fit
    fit = CM.fit_log_distance(d, level)
    print("\nFit: level = %.1f + (%.1f) * ln(NN distance / m)   R^2 = %.2f, n = %d"
          % (fit["a"], fit["b"], fit["r2"], fit["n"]))
    print("NN distances in the data: 1%%-99%% = %.2f-%.2f m (outside this range the fit is an extrapolation)"
          % (fit["d_p01"], fit["d_p99"]))
    print("Binned medians (NN distance m -> level, n):")
    for dist, lev, n in fit["bins"]:
        print("   %.2f -> %6.1f  (fit %6.1f, n=%d)" % (dist, lev, CM.level_at(fit, dist), n))
    if fit["r2"] < 0.2:
        print("WARNING: the level explains only %.0f%% of the variance of the NN distance; the zones will\n"
              "control spacing only loosely." % (100 * fit["r2"]))
    for name, dist in (("loud_full", args.loud_full_distance), ("quiet_full", args.quiet_full_distance)):
        if not fit["d_p01"] <= dist <= fit["d_p99"]:
            print("NOTE: %s anchor %.2f m is outside the observed NN range (%.2f-%.2f m): extrapolated"
                  % (name, dist, fit["d_p01"], fit["d_p99"]))

    # 3. edges from chosen distances
    proposed = CM.propose_edges(fit, centre=args.centre, comfort_ratio=args.comfort_ratio,
                                quiet_full_distance=args.quiet_full_distance,
                                loud_full_distance=args.loud_full_distance)

    # 4. guard edges, given directly
    full, end = [float(x) for x in args.guard_edges.split(",")]
    print("\nGuard edges given: guard_full %.0f, guard_end %.0f" % (full, end))
    guard = {"guard_full": full, "guard_end": min(end, proposed["quiet_full"])}
    if end > proposed["quiet_full"]:
        print("WARNING: guard_end %.0f is above quiet_full %.0f; set to quiet_full." % (end, proposed["quiet_full"]))
        guard["guard_full"] = min(full, guard["guard_end"] - 1.0)
    proposed = dict(guard, **proposed)

    # 5. scales for the optional switches
    all_level = data.loc[data.simulation_step >= args.trim, "max_integrated"].to_numpy(dtype=float)
    all_ild = (data["right_integrated"] - data["left_integrated"]).to_numpy(dtype=float)
    proposed["ild_scale"] = float(numpy.nanmedian(numpy.abs(all_ild)))
    proposed["adapt_ref"] = float(numpy.nanmedian(all_level))
    proposed = {k: round(v, 1) for k, v in proposed.items()}

    params = Cohesion.CohesionParams(rule="fuzzy", **proposed)
    print("\nPROPOSED PARAMETERS")
    for key in ("guard_full", "guard_end"):
        print("   %-13s %7.1f   (guard switch only)" % (key, getattr(params, key)))
    for key in ("quiet_full", "comfort_low", "comfort_high", "loud_full"):
        value = getattr(params, key)
        print("   %-13s %7.1f   (NN distance about %.2f m)" % (key, value, CM.distance_at(fit, value)))
    print("   %-13s %7.1f   (median |right - left|)" % ("ild_scale", params.ild_scale))
    print("   %-13s %7.1f   (median level)" % ("adapt_ref", params.adapt_ref))
    print("Comfortable zone %.2f-%.2f m, centre %.2f m; full push-away below %.2f m"
          % (args.centre / args.comfort_ratio, args.centre * args.comfort_ratio, args.centre,
             args.loud_full_distance))
    main_rule = replace(params, guard_full=None)
    print("Main-rule tag: %s" % Cohesion.tag(main_rule))

    shares = numpy.array([Cohesion.memberships(lv, main_rule) for lv in all_level]).mean(axis=0)
    print("\nBaseline steps by zone under these edges, main rule: " +
          ", ".join("%s %.0f%%" % (z, 100 * s) for z, s in zip(Cohesion.ZONES[1:], shares[1:])))
    print("(Mostly 'quiet' means the baseline swarm is looser than the target, so the rule will pull it in.)")

    with open(args.out, "w") as f:
        json.dump({"proposed": proposed, "fit": fit,
                   "anchors": {"centre": args.centre, "comfort_ratio": args.comfort_ratio,
                               "quiet_full_distance": args.quiet_full_distance,
                               "loud_full_distance": args.loud_full_distance, "wall_min": args.wall_min,
                               "nn_max": args.nn_max, "guard_edges": args.guard_edges},
                   "runs": [log["run"].iloc[0] for log in logs]}, f, indent=2)
    print("Saved %s" % args.out)
    plot_calibration(d, level, fit, main_rule, args)
    print("Saved %s" % args.plot)


def plot_calibration(d, level, fit, params, args):
    """Level against nearest-neighbour distance: the pairs, the fit and the zones of the main rule."""
    fig, ax = pyplot.subplots(figsize=(7, 4.5))
    lo, hi = numpy.quantile(level, [0.001, 0.999])
    top = max(hi, params.loud_full) + 200
    bands = [("quiet", lo - 200, params.quiet_full), ("comfortable", params.comfort_low, params.comfort_high),
             ("loud", params.loud_full, top)]
    for zone, a, b in bands:
        ax.axhspan(a, b, color=ZONE_COLORS[zone], alpha=0.15, lw=0, label="%s zone" % zone)
    ax.scatter(d, level, s=4, color=INK2, alpha=0.25, lw=0, label="bat-step (far from walls)")
    xs = numpy.geomspace(0.1, 3.0, 200)
    ax.plot(xs, [CM.level_at(fit, x) for x in xs], color=INK, lw=2, label="fit a + b ln(d)")
    ax.axvline(args.centre, color=INK, lw=1, ls="--")
    ax.text(args.centre, max(hi, params.loud_full), " %.2f m target" % args.centre, color=INK, va="top", fontsize=9)
    ax.set_xscale("log")
    ax.set_xlim(0.1, 3.0)
    ax.set_ylim(lo - 50, max(hi, params.loud_full) + 100)
    ax.set_xlabel("nearest-neighbour distance (m, log scale)", color=INK2)
    ax.set_ylabel("level at louder ear (max_integrated)", color=INK2)
    ax.grid(color=GRID, lw=0.6)
    for spine in ax.spines.values():
        spine.set_color("#c2c2c2")
    ax.tick_params(colors=INK2)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(args.plot, dpi=150)
    pyplot.close(fig)


if __name__ == "__main__":
    main()
