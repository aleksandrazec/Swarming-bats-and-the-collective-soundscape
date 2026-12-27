"""
SCRIPT_Compare.py - compares cohesion settings of SCRIPT_Final.py, paired by start positions.

First run the settings, from code/ (same computer as the runs they are compared with):
    python SCRIPT_Final.py --arenas curved branched --replications 5 --workers 6 --setting "fuzzy_cohesion_noguard:k_att=0"
    python SCRIPT_Final.py --arenas curved branched --replications 5 --workers 6 --setting "fuzzy_cohesion_noguard:loud_full=880"
Then:
    python SCRIPT_Compare.py
    python SCRIPT_Compare.py --summary results/final_summary.csv       # a summary stored somewhere else

    current   the runs of the final report (k_att 0.5, loud_full 945)
    A         no attraction: k_att 0
    B         stronger avoidance: full turn away from level 880 instead of 945

Only replications that exist for all compared settings are used, so every setting has the same start positions.
Reads the summary, simulates nothing. Writes tables/compare_settings.csv (one row per arena, setting and measure).
Wall hits are given per 100 steps because runs differ in length. steps_run is left out: for a run that hit
--max-steps it is only a lower bound.
"""
import argparse
import os

import numpy
import pandas

EDGES = "coh-fz_%s_e758-799-834-%s_nog_sg"
SETTINGS = {"current": EDGES % ("k0p5", "945"), "A": EDGES % ("k0", "945"), "B": EDGES % ("k0p5", "880")}
REFERENCE = "current"
KEYS = ["arena", "arena_version", "number_of_bats", "max_steps", "replication"]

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


def load(file_name):
    if not os.path.exists(file_name):
        raise SystemExit("No file %s. Give its place with --summary." % file_name)
    data = pandas.read_csv(file_name, keep_default_na=False, na_values=[""])
    data = data[data["error"].isna() & (data["mode"] == "combined")].copy()
    names = {tag: name for name, tag in SETTINGS.items()}
    data["setting"] = data["cohesion"].map(names)
    data = data[data["setting"].notna()].copy()
    data["finished"] = data["reached_exit"].astype(str).isin(["True", "1", "1.0"]).astype(int)
    data["events_per_100"] = 100 * data["collision_events_all"] / data["steps_run"]
    data["crossings_per_100"] = 100 * data["wall_crossings_all"] / data["steps_run"]
    if data.duplicated(KEYS + ["setting"]).any():
        raise SystemExit("The same run is in %s more than once." % file_name)
    return data


def compare(data):
    """Prints one table per arena and returns the rows of the CSV."""
    rows = []
    for (arena, version, bats, cap), group in data.groupby(KEYS[:-1]):
        present = [s for s in SETTINGS if (group["setting"] == s).any()]
        if REFERENCE not in present or len(present) < 2:
            continue
        runs = {s: group[group["setting"] == s].set_index("replication") for s in present}
        shared = sorted(set.intersection(*[set(r.index) for r in runs.values()]))
        print("\n%s, %d bats, at most %d steps: replications %s" % (arena, bats, cap, shared or "- none in common"))
        for name in SETTINGS:
            if name not in present:
                print("  no runs of %s yet" % name)
        if not shared:
            continue
        if any(runs[s].loc[shared, "seed"].tolist() != runs[REFERENCE].loc[shared, "seed"].tolist() for s in present):
            raise SystemExit("Seeds differ between settings; these runs are not paired.")
        table = {}
        for column, text, better in MEASURES:
            reference = runs[REFERENCE].loc[shared, column].astype(float)
            cells = {}
            for s in present:
                values = runs[s].loc[shared, column].astype(float)
                row = {"arena": arena, "arena_version": version, "number_of_bats": bats, "max_steps": cap,
                       "setting": s, "measure": column, "n": len(shared), "median": values.median(),
                       "min": values.min(), "max": values.max(), "sum": values.sum()}
                if column == "finished":
                    cells[s] = "%d of %d" % (values.sum(), len(shared))
                else:
                    cells[s] = "%.2f [%.2f, %.2f]" % (values.median(), values.min(), values.max())
                if s != REFERENCE:
                    difference = values - reference
                    row["median_difference"] = difference.median()
                    row["runs_higher"], row["runs_lower"] = int((difference > 0).sum()), int((difference < 0).sum())
                    note = "%+.2f, " % difference.median() if column != "finished" else ""
                    if better:
                        good, bad = (difference * better > 0).sum(), (difference * better < 0).sum()
                        note += "better in %d, worse in %d" % (good, bad)
                    else:
                        note += "higher in %d, lower in %d" % (row["runs_higher"], row["runs_lower"])
                    cells["%s - %s" % (s, REFERENCE)] = note
                rows.append(row)
            table[text] = cells
        order = present + ["%s - %s" % (s, REFERENCE) for s in present if s != REFERENCE]
        with pandas.option_context("display.width", 250, "display.max_columns", None, "display.max_colwidth", None):
            print(pandas.DataFrame(table).T[order].to_string())
    return pandas.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--summary", default=os.path.join("results", "final", "final_summary.csv"))
    p.add_argument("--out", default=os.path.join("tables", "compare_settings.csv"))
    args = p.parse_args()
    rows = compare(load(args.summary))
    if not len(rows):
        raise SystemExit("Nothing to compare: %s needs runs of 'current' and of A or B with the same arena, "
                         "replications and --max-steps." % args.summary)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    rows.to_csv(args.out, index=False)
    print("\nMedians [min, max]; differences are medians of the paired differences.")
    print("With this few runs, read the counts as directions, not as proof. Saved in %s" % args.out)


if __name__ == "__main__":
    main()
