"""
SCRIPT_Soundscape_Figures.py - figures of the 3D cohesion results (see SOUNDSCAPE.md). Reads saved runs, simulates nothing.

    python SCRIPT_Soundscape_Figures.py        # from code/, after the runs below; writes output/soundscape_*.png

    python SCRIPT_Soundscape.py --arenas open_3d emergence --height 5 --first 100 --replications 10 --tracks
    python SCRIPT_Soundscape.py --arenas big_cave branched curved widened --first 100 --replications 10
    python SCRIPT_Soundscape.py --arenas branched curved --height 5 --first 100 --replications 10

  soundscape_spacing.png     distance to the nearest bat in open air, with and without cohesion, and the real-bat value
  soundscape_emergence.png   the group after it leaves the cave, with and without cohesion (the run with the median spread)
  soundscape_arenas.png      average distance to the nearest bat in every arena, with and without cohesion
"""
import SCRIPT_Soundscape as script      # first: sets the BLAS threads before numpy is loaded

import glob
import os
from os import path

import matplotlib
matplotlib.use("Agg")
import numpy
import pandas
from matplotlib import pyplot

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {"cohesion": "#257de0", "none": "#f47230"}
NAME = {"cohesion": "with cohesion", "none": "without cohesion"}
pyplot.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                        "figure.facecolor": "white", "savefig.dpi": 200, "savefig.bbox": "tight"})


def tag(rule):
    return script.Cohesion.tag(script.rule_params(rule)) or "none"


def tracks(arena, rule):
    files = sorted(glob.glob(path.join(script.FOLDER, "%s_*_25_%s_c_3d_new_balanced_2.0_*.npz" % (arena, tag(rule)))))
    if not files:
        raise SystemExit("No saved tracks of %s, rule %s; the commands are at the top of this file." % (arena, rule))
    return [numpy.load(f) for f in files]


def positions(t, step):
    now = t["simulation_step"] == step
    return numpy.column_stack((t["x"][now], t["y"][now], t["z"][now]))


def spread(t, step):
    p = positions(t, step)
    return numpy.sqrt(((p - p.mean(axis=0)) ** 2).sum(axis=1).mean())


def save(figure, name):
    os.makedirs("output", exist_ok=True)
    figure.savefig(path.join("output", name))
    pyplot.close(figure)
    print("Saved output/%s" % name)


def spacing():
    figure, ax = pyplot.subplots(figsize=(6.8, 3.6))
    bins = numpy.geomspace(0.1, 100, 46)
    for rule in ("cohesion", "none"):
        nn = numpy.concatenate([script.base.nearest_neighbour(positions(t, s)) for t in tracks("open_3d", rule) for s in range(50, 300, 5)])
        share = 100 * numpy.histogram(nn, bins)[0] / len(nn)
        centre = numpy.sqrt(bins[:-1] * bins[1:])
        ax.fill_between(centre, share, color=COLOR[rule], alpha=0.12, lw=0)
        ax.plot(centre, share, color=COLOR[rule], lw=2)
        k = numpy.argmax(share)
        left = rule == "none"
        ax.text(centre[k] / 1.35 if left else centre[k] * 1.35, share[k], NAME[rule], color=INK, va="center", ha="right" if left else "left")
    ax.axvline(0.47, color=INK, lw=1, ls=(0, (4, 3)))
    ax.text(0.43, ax.get_ylim()[1] * 0.97, "real bats\n0.47 m", color=INK, ha="right", va="top")
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100], ["0.1", "0.2", "0.5", "1", "2", "5", "10", "20", "50", "100"])
    ax.minorticks_off()
    ax.set(xlabel="distance to the nearest bat (m, log scale)", ylabel="% of all bats and moments", xlim=(0.1, 100), ylim=(0, None))
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.set_title("Open air: with cohesion the bats stay close to the real-bat distance", loc="left", color=INK, fontsize=11)
    save(figure, "soundscape_spacing.png")


def emergence(step=230):
    figure, axes = pyplot.subplots(2, 1, figsize=(7.2, 6.4), sharex=True, sharey=True)
    for ax, rule in zip(axes, ("none", "cohesion")):
        runs = tracks("emergence", rule)
        order = numpy.argsort([spread(t, step) for t in runs])
        t = runs[order[len(order) // 2]]
        for bat in numpy.unique(t["bat"]):
            k = (t["bat"] == bat) & (t["simulation_step"] <= step)
            ax.plot(t["x"][k], t["y"][k], color=COLOR[rule], lw=0.6, alpha=0.45)
        p = positions(t, step)
        ax.scatter(p[:, 0], p[:, 1], s=16, color=COLOR[rule], edgecolor="white", linewidth=0.6, zorder=3)
        ax.fill([-30, 0, 0, -30], [-2.5, -2.5, 2.5, 2.5], color="#f1f0ec", zorder=0)
        ax.plot([0, 0, -30, -30, 0, 0], [-28, -2.5, -2.5, 2.5, 2.5, 28], color=INK2, lw=1.2)
        ax.set_aspect("equal")
        ax.set(xlim=(-32, 62), ylim=(-28, 28), ylabel="y (m)")
        ax.set_title("%s: group spread %.0f m, %.1f s after the start" % (NAME[rule].capitalize(), spread(t, step), step / 25), loc="left", color=INK, fontsize=11)
    axes[0].text(-29, 4, "cave", color=INK2)
    axes[1].set_xlabel("x (m), seen from above; dots = bats now, lines = where they flew")
    save(figure, "soundscape_emergence.png")


def arenas():
    data = pandas.read_csv(script.SUMMARY, keep_default_na=False, na_values=[""])
    keep = (data["bats"] == 25) & data["error"].isna()
    for name, value in script.Settings()._asdict().items():      # only runs with the default settings
        keep &= data[name].fillna("") == value
    data = data[keep]
    rows = [("open_3d", 5, "open air"), ("big_cave", 10, "big cave, 15 x 10 m"), ("emergence", 5, "cave, then open air"),
            ("curved", 5, "curved, 5 m high"), ("branched", 5, "branched, 5 m high"), ("widened", 2, "widened, 2 m high"),
            ("curved", 2, "curved, 2 m high"), ("branched", 2, "branched, 2 m high")]
    figure, ax = pyplot.subplots(figsize=(6.8, 4.8))
    labels = []
    for arena, height, name in rows:
        part = data[(data["arena"] == arena) & (data["height"] == height)]
        values = {rule: part.loc[part["rule"] == tag(rule), "nn_mean"].median() for rule in COLOR}
        if any(numpy.isnan(v) for v in values.values()):
            continue
        y = len(labels)
        labels.append(name)
        ax.plot([values["cohesion"], values["none"]], [y, y], color=GRID, lw=3, zorder=1)
        for rule, v in values.items():
            ax.scatter(v, y, s=60, color=COLOR[rule], edgecolor="white", linewidth=1.5, zorder=3, label=NAME[rule] if not y else None)
        low, high = sorted(values.values())
        near = high / low < 1.35      # labels side by side would touch: spread them outwards
        ax.text(low, y - 0.2, "%.2f" % low, ha="right" if near else "center", va="bottom", color=INK, fontsize=9)
        ax.text(high, y - 0.2, "%.2f" % high if high < 10 else "%.0f" % high, ha="left" if near else "center", va="bottom", color=INK, fontsize=9)
    ax.axvline(0.69, color=INK, lw=1, ls=(0, (4, 3)), zorder=0)
    ax.text(0.71, len(labels) - 0.6, "real bats\n0.69 m", color=INK, ha="left", va="bottom", fontsize=9)
    ax.set_xscale("log")
    ax.set_xlim(0.5, 40)
    ax.set_xticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
    ax.minorticks_off()
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.7)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("average distance to the nearest bat (m, log scale), median of the runs")
    ax.legend(frameon=False, loc="lower right", labelcolor=INK)
    ax.set_title("The more room, the more cohesion matters", loc="left", color=INK, fontsize=11, pad=14)
    save(figure, "soundscape_arenas.png")


if __name__ == "__main__":
    spacing()
    emergence()
    arenas()
