"""
SCRIPT_Compare.py - compares cohesion settings of SCRIPT_Final.py, paired by start positions.

Run from code/, after the runs were made with SCRIPT_Final.py on one computer:
    python SCRIPT_Compare.py                                                   # everything, against 'baseline'
    python SCRIPT_Compare.py --reference current                               # differences from another setting
    python SCRIPT_Compare.py --settings baseline old_edges                     # only these
    python SCRIPT_Compare.py --settings baseline A --from-replication 5        # only replications 5 and later
    python SCRIPT_Compare.py --summary results/final_summary.csv               # a summary stored somewhere else

The names, and the options of SCRIPT_Final.py that make the runs (M = fuzzy_cohesion_noguard):
    baseline     --setting baseline                                       vertical movement, no cohesion
    current      (no options)                                             the runs of the final report
    A            --setting "M:k_att=0"                                    no attraction
    B            --setting "M:loud_full=880"                              stronger avoidance
    old_edges    --edges frozen                                           zone edges of the cohesion-only model
    old_graded   --edges frozen --setting "M:side=graded,ild_scale=53.4"  the same, small ear difference = small turn
    low_edge     --setting "M:quiet_full=600,comfort_low=668"             attraction only when really quiet
    weak         --setting "M:k_att=0.25"                                 weaker attraction

There is one table per arena, corridor height, number of bats and --max-steps. Only replications that exist for all
settings of a table are used, so every setting has the same start positions.
Reads the summary, simulates nothing. Writes tables/compare_settings.csv (one row per table, setting and measure).
Wall hits are given per 100 steps because runs differ in length. steps_run is left out: for a run that hit
--max-steps it is only a lower bound.
"""
import argparse
import os

import numpy
import pandas

SETTINGS = {
    "baseline": "coh-base",
    "current": "coh-fz_k0p5_e758-799-834-945_nog_sg",
    "A": "coh-fz_k0_e758-799-834-945_nog_sg",
    "B": "coh-fz_k0p5_e758-799-834-880_nog_sg",
    "old_edges": "coh-fz_k0p5_e600-668-727-912_nog_sg",
    "old_graded": "coh-fz_k0p5_e600-668-727-912_nog_ild53p4",
    "low_edge": "coh-fz_k0p5_e600-668-834-945_nog_sg",
    "weak": "coh-fz_k0p25_e758-799-834-945_nog_sg",
}
DEFAULT_HEIGHT = 2.0      # runs from before the height option
KEYS = ["arena", "arena_version", "corridor_height", "number_of_bats", "max_steps", "replication"]

# column, text, which direction is better (0 = no direction, judged against the note in the text)
MEASURES = [
    ("finished", "finished (more than half out)", 1),
    ("exited_bats", "bats out", 1),
    ("events_per_100", "wall events per 100 steps", -1),
    ("crossings_per_100", "wall crossings per 100 steps", -1),
    ("speed_mean", "mean speed (m/s)", 1),
    ("nn_mode_3d", "NN mode (m; real bats 0.47)", 0),
    ("nn_median_3d", "NN median (m)", 0),
    ("pct_agent13", "% closer than 13 cm (real 0.55)", 0),
    ("mean_abs_u", "mean turn strength (0-1)", 0),
]


def load(file_name, settings, first):
    if not os.path.exists(file_name):
        raise SystemExit("No file %s. Give its place with --summary." % file_name)
    data = pandas.read_csv(file_name, keep_default_na=False, na_values=[""])
    data = data[data["error"].isna() & (data["mode"] == "combined")].copy()
    names = {SETTINGS[name]: name for name in settings}
    data["setting"] = data["cohesion"].map(names)
    data = data[data["setting"].notna() & (data["replication"] >= first)].copy()
    if "corridor_height" not in data:
        data["corridor_height"] = DEFAULT_HEIGHT
    data["corridor_height"] = data["corridor_height"].fillna(DEFAULT_HEIGHT)
    data["finished"] = data["reached_exit"].astype(str).isin(["True", "1", "1.0"]).astype(int)
    data["events_per_100"] = 100 * data["collision_events_all"] / data["steps_run"]
    data["crossings_per_100"] = 100 * data["wall_crossings_all"] / data["steps_run"]
    if data.duplicated(KEYS + ["setting"]).any():
        raise SystemExit("The same run is in %s more than once." % file_name)
    return data


def compare(data, settings, reference_name):
    """Prints one table per arena and returns the rows of the CSV."""
    rows = []
    for (arena, version, height, bats, cap), group in data.groupby(KEYS[:-1]):
        present = [s for s in settings if (group["setting"] == s).any()]
        if reference_name not in present or len(present) < 2:
            print("\n%s, %g m high, %d bats: skipped, needs runs of %s and another setting; there are only runs of %s" % (
                arena, height, bats, reference_name, ", ".join(present)))
            continue
        runs = {s: group[group["setting"] == s].set_index("replication") for s in present}
        shared = sorted(set.intersection(*[set(r.index) for r in runs.values()]))
        print("\n%s, %g m high, %d bats, at most %d steps: replications %s" % (
            arena, height, bats, cap, shared or "- none in common"))
        missing = [name for name in settings if name not in present]
        if missing:
            print("  no runs yet: %s" % ", ".join(missing))
        if not shared:
            continue
        seeds = {tuple(runs[s].loc[shared, "seed"]) for s in present}
        if len(seeds) > 1:
            raise SystemExit("Seeds differ between settings; these runs are not paired.")
        table = {}
        for column, text, better in MEASURES:
            reference = runs[reference_name].loc[shared, column].astype(float)
            cells = {}
            for s in present:
                values = runs[s].loc[shared, column].astype(float)
                row = {"arena": arena, "arena_version": version, "corridor_height": height,
                       "number_of_bats": bats, "max_steps": cap, "setting": s, "measure": column, "n": len(shared),
                       "median": values.median(), "min": values.min(), "max": values.max(), "sum": values.sum()}
                if column == "finished":
                    cells[s] = "%d of %d" % (values.sum(), len(shared))
                else:
                    cells[s] = "%.2f [%.2f, %.2f]" % (values.median(), values.min(), values.max())
                if s != reference_name:
                    difference = values - reference
                    row["median_difference"] = difference.median()
                    row["runs_higher"], row["runs_lower"] = int((difference > 0).sum()), int((difference < 0).sum())
                    note = "%+.2f, " % difference.median() if column != "finished" else ""
                    if better:
                        good, bad = (difference * better > 0).sum(), (difference * better < 0).sum()
                        note += "better in %d, worse in %d" % (good, bad)
                    else:
                        note += "higher in %d, lower in %d" % (row["runs_higher"], row["runs_lower"])
                    cells["%s - %s" % (s, reference_name)] = note
                rows.append(row)
            table[text] = cells
        with pandas.option_context("display.width", 250, "display.max_columns", None, "display.max_colwidth", None):
            print(pandas.DataFrame(table).T[present].to_string())
            print("Paired differences from %s:" % reference_name)
            print(pandas.DataFrame(table).T[["%s - %s" % (s, reference_name) for s in present
                                             if s != reference_name]].to_string())
    return pandas.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--summary", default=os.path.join("results", "final", "final_summary.csv"))
    p.add_argument("--out", default=os.path.join("tables", "compare_settings.csv"))
    p.add_argument("--settings", nargs="+", choices=list(SETTINGS), default=list(SETTINGS))
    p.add_argument("--reference", choices=list(SETTINGS), default="baseline")
    p.add_argument("--from-replication", type=int, default=0)
    args = p.parse_args()
    settings = [s for s in SETTINGS if s in args.settings or s == args.reference]
    rows = compare(load(args.summary, settings, args.from_replication), settings, args.reference)
    if not len(rows):
        raise SystemExit("Nothing to compare: %s needs runs of '%s' and of another setting with the same arena, "
                         "height, bats, --max-steps and replications." % (args.summary, args.reference))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    rows.to_csv(args.out, index=False)
    print("\nMedians [min, max]; differences are medians of the paired differences.")
    print("With this few runs, read the counts as directions, not as proof. Saved in %s" % args.out)


if __name__ == "__main__":
    main()
