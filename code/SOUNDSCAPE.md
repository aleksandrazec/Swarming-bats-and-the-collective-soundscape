# 3D cohesion: one loudness rule in caves and in the open

The authors' sound model is unchanged. New are a floor and ceiling that echo like walls, equal turning limits for both axes,
three arenas with room to fly, and a C version of the sound calculation for fast runs.

| File | What it does |
|---|---|
| `SCRIPT_Soundscape.py` | runs and summaries; all flags are explained at the top |
| `library/SurfaceEchoes.py` | the new floor and ceiling echoes, in Python |
| `library/OpenArenas.py` | the arenas `open_3d`, `emergence`, `big_cave` |
| `library/SoundEngine.c`, `library/SoundEngine.py` | what one bat hears in one call, in C |
| `library/SoundscapeSwarm.py` | the 3D swarm on the C engine (subclass of `VerticalSwarm`) |
| `results/soundscape_calibration.json` | zone edges and pull strength |
| `SCRIPT_Soundscape_Check.py`, `SCRIPT_Soundscape_Figures.py` | checks and figures |
| `SCRIPT_Figures_3D.py` | 3D view, side view and animation of any saved run |

Changed files: `VerticalSwarm.py`, `CombinedSwarm.py`, `FastSwarm.py` (three new options, off by default) and `Cohesion.py` (the
memory rule, off by default). **All earlier scripts give the same numbers as before.**

## How to run (from `code/`)

```bash
sudo apt install gcc                                     # once; the C engine compiles itself at the first run
python SCRIPT_Soundscape.py --check                      # must end with "36 of 36 checks passed", about 4 minutes
python SCRIPT_Soundscape.py --arenas branched curved --replications 5 --workers 4
python SCRIPT_Soundscape.py --arenas open_3d big_cave --bats 50 --workers 4
python SCRIPT_Soundscape.py --summarize
```

**What to run**

| Flag | Default | Meaning |
|---|---|---|
| `--arenas` | none, must be given | one or more arena names; `--list` prints them all |
| `--rules` | `none cohesion` | steering rules to compare. Also `old` (pull 0.5, full push at 912), `memory`, or changed numbers: `cohesion:k_att=0` |
| `--bats` | `25` | number of bats |
| `--height` | `2` | floor to ceiling in m; `open_3d` and `big_cave` have their own |
| `--steps` | `300` | longest run; 25 steps are one second |
| `--replications` | `5` | how many runs per arena and rule, each with other start positions |
| `--first` | `0` | number of the first replication, see below |
| `--workers` | half of the processors | how many runs at the same time |
| `--tracks` | off | also save the flight paths, see "Where the results are" |

`--first`: the number of a replication decides its start positions. `--first 100 --replications 10` runs numbers 100 to 109. The rule was
tuned on numbers 0-15, so the final results use 100-109, which the tuning never saw. It also adds runs to earlier ones: after
`--replications 5` (numbers 0-4), `--first 5 --replications 5` makes 5-9.

**Which model**

| Flag | Default | Other values |
|---|---|---|
| `--engine` | `c` | `python`: the team's classes with `FastSwarm`; no gcc needed, about 100 times slower |
| `--floor` | `new` | `old`: 36 echoes from right under the bat |
| `--turning` | `balanced` | `budget`: up/down gets what 3 g leaves |
| `--turn-g` | `2` (the paper) | for example `3` |
| `--mode` | `3d` | `2d`: the paper's fixed heights, no floor or ceiling |
| `--paper-changes` | none | `one_time_per_call`, `no_self_echo`, `body2_equation4` (explained in `SoundEngine.py`); they change the authors' model, so results are then not comparable with the paper |

**Instead of running:** `--check` (is everything correct?), `--summarize` (table of all runs so far), `--list` (names of the arenas),
`--help` (all flags).

`--engine python --floor old --turning budget` gives exactly the runs of `SCRIPT_Final.py` with the same edges.

### Where the results are

* `results/soundscape/runs.csv`: always written, one row per run with its settings and all measures. Repeating a run replaces its row.
* `results/soundscape/*.npz`: only with `--tracks`, one file per run with position, direction and loudness of every bat at every step.
  Open with `numpy.load`. Single echoes are never saved.
* `Final report/soundscape_summary.csv`: the runs behind the tables below. `results/` and `output/` are ignored by git, this file is not.

### Figures

`SCRIPT_Soundscape_Figures.py` draws three figures from saved runs into `output/`; it simulates nothing. It needs these runs first:

```bash
python SCRIPT_Soundscape.py --arenas open_3d emergence --height 5 --first 100 --replications 10 --tracks
python SCRIPT_Soundscape.py --arenas big_cave branched curved widened --first 100 --replications 10
python SCRIPT_Soundscape.py --arenas branched curved --height 5 --first 100 --replications 10
python SCRIPT_Soundscape_Figures.py
```

| Figure | Shows, with and without cohesion |
|---|---|
| `soundscape_spacing.png` | distance to the nearest bat in open air, next to the real-bat value |
| `soundscape_emergence.png` | flight paths from above when the group leaves the cave |
| `soundscape_arenas.png` | average distance to the nearest bat in every arena |

### 3D figures and animations

`SCRIPT_Figures_3D.py` draws the cave with the flight paths in 3D and, next to it, a side view with the heights.

```bash
python SCRIPT_Figures_3D.py --arena big_cave --replication 100 --animate                  # without and with cohesion
python SCRIPT_Figures_3D.py --arena curved --height 5 --rules cohesion --color zone       # colour: pull, straight, push
python SCRIPT_Figures_3D.py --list                                                        # all saved runs, with numbers
python SCRIPT_Figures_3D.py --runs 3 7 --animate mp4                                      # by number, or by file name
```

With `--arena`, a run that has no saved flight paths is made first. `--runs` takes any run with flight paths: `.npz` files of
`--tracks` and `.pck` files of `SCRIPT_Final.py`, `SCRIPT_Combined.py` and `SCRIPT_Vertical.py`. Output: `output/3d_*.png`, `.gif`, `.mp4`
(mp4 needs `sudo apt install ffmpeg`). More options are explained at the top of the script.

### Two ways to count wall hits

`wall_events`, used in all tables here and in the earlier reports, follows the paper's code: hits less than 5 steps apart are one event, **also
if they are of different bats**. When many bats hit walls at the same time it is too low. The 3D figures count per bat.
Averages of the final cave runs (six caves, 10 runs each):

| | `wall_events` | counted per bat | bats that hit a wall |
|---|---|---|---|
| without cohesion | 6.1 | 9.1 | 6.5 |
| with cohesion | 5.3 | 9.2 | 7.1 |
| with cohesion, `--turn-g 3` | 3.0 | 5.2 | 4.4 |

Per bat, cohesion does not change the number of wall hits overall: fewer in 2 m high caves (13.5 -> 10.6), more in 5 m high ones (3.9 -> 11.5).

## The rule

Loudness = 1 ms around the loudest moment, at the louder ear. It decides what to do, for both axes at once:

| Loudness | Zone | Left/right and up/down |
|---|---|---|
| below 600 | quiet | toward the louder side, 0.2 of the full turn |
| 668 - 727 | comfortable | straight on, level out |
| above 800 | loud | away from the louder side, full turn |

In between it changes gradually. The louder ear gives left or right, the louder half gives up or down. The first three edges are those
of `COHESION.md`. Full push starts at 800 instead of 912, the pull is 0.2 instead of 0.5.

`memory` (optional, C engine only): the pull uses the average of the last 5 calls. It was not better than the simple rule.

## Floor and ceiling echoes

The paper cuts the horizontal plane around the bat into 36 slices of 10 degrees and hears the closest wall point in each. The earlier
floor used the same slices. Seen from above, the closest floor point in every slice is the one almost under the bat: 36 echoes from one
spot. Now the slices lie in the vertical plane through caller and listener, as if the wall was turned on its side: up to 18 points,
spread along the floor. Strengths, spreading and random times are the paper's. At 1 m a bat hears its own echo of a wall with loudness
526, of the floor with 455, of the ceiling with 318 (the call points slightly down); the old floor gave 583.

Effect of this change alone (rule `old`, turning `budget`, C engine, the same 20 start positions, branched and curved, averages):

| | old floor | new floor |
|---|---|---|
| runs in which more than half got out | 16 of 20 | 20 of 20 |
| steps until then | 232 | 184 |
| wall hits per run | 13.9 | 9.5 |

## Turning

* **Left/right, 2 g:** the paper's limit, from the largest turning rates measured by Holderied (2001) in several bat species.
* **Up/down, before:** what a total of 30 m/s² (3 g) left over. That number is the filter threshold of a tracking program
  (Brasar 2026), not a measurement. It also made a gentle turn unequal: at half strength 1 g sideways, 1.45 g up/down.
* **Up/down, now:** 2 g, the same as left/right. The same rule steers both axes, so both get the same limit.

Is 2 g realistic? Kloepper et al. (2025) measured diving *T. brasiliensis*, our species. Speed² x average path curvature from their table gives
a sustained turn of 2.8 g (median of 26 bats, 1.3-5.7); the largest value per bat was 2.6-9.2 g. The slowest bat (10.7 m/s, close
to our 9 m/s) turned with 2.0 g on average and 4.1 g at most. So 2 g is what these bats do all the time and 3 g is well within their reach.
Those were steep dives, not group flight in a cave: for that there are no measurements.

Tested with cohesion in all six caves (60 pairs of runs with the same start, seeds 100-109, averages):

| | 2 g | 3 g |
|---|---|---|
| wall hits per run | 5.3 | 2.9 |
| steps until half are out | 154 | 152 |
| most common distance to the nearest bat | 0.69 m | 0.69 m |

So a good part of the remaining wall hits comes from the turning limit, not from the loudness rule. **But 3 g has a side effect:** a bat that
does hit a wall often gets stuck there. The longest row of hits by one bat is 29 steps on average, against 4 with 2 g. The likely reason
is the restart after a hit: at 1 m/s, 3 g turns a bat by 67 degrees per step, and the arenas were built for the 45 degrees of 2 g. Without cohesion 4 g is
too much: the bats zigzag, hit the ceiling more often and need longer to get out. `budget` and `balanced` differ little in results.

The default stays 2 g, to keep the comparison with the paper. `--turn-g 3` is a fair sensitivity test for the report.

## The C engine

| | time per bat update | one complete 25-bat run |
|---|---|---|
| original Python | 1153 ms | - |
| `FastSwarm` (Python) | 292 ms | about 30 minutes |
| **C engine** | **2.4 ms** | **10 seconds** |

(One processor of the test machine; two runs at a time.)

**Is it the same model? Yes.** For the same sounds, C and Python give the same loudness (largest difference 0.004 %) and the same turn (0.0002 of a
full turn). For the same positions but new random sounds they agree on average: 600 moments from two flights, mean loudness 853 in
Python and 855 in C, no detectable difference.

**Are single runs the same? No.** Every echo gets a random strength and time, and C has its own random numbers. Because every bat reacts to
the others, a different first echo is enough for a different flight. A C run differs from a Python run as two Python runs with different
seeds differ. That is why results are always given over several runs.

**Which one to use**
* C for tuning and for all tables with many runs. The result table below took under an hour; in Python it would take days.
* Python as the reference, and for the paper's special conditions (`perched`, `no_others` and so on), which C does not have.
* Never mix the two in one comparison: compared runs should come from the same engine and the same computer.

## Zone edges

Tuned by result, seeds 0-15, in open air, the big cave, and the branched and curved caves 2 and 5 m high. Pull 0.2: closest to the
real-bat distance with the fewest wall hits; 0.5 breaks the group up, 0 leaves the bats too far apart. Full push at 800, 850 or 912 makes
no reliable difference in open air and in 2 m high caves. In the curved cave 5 m high, 800 gets the bats out 22 steps faster than 850
and 72 faster than 912.

## Results (seeds 100-109, not used for tuning; 10 runs each, medians)

Real bats: most common distance to the nearest bat 0.47 m, average 0.69 m, 0.55 % closer than 13 cm (Weesner et al. 2023).

| Arena | Cohesion | most common (m) | average (m) | group spread (m) | wall hits | steps until half are out |
|---|---|---|---|---|---|---|
| open air | no | - | 25.66 | 79 | - | - |
|  | **yes** | 0.59 | 0.89 | 13 | - | - |
| big cave, 15 x 10 m | no | 2.44 | 3.81 | 16 | 3 | 135.5 |
|  | **yes** | 0.63 | 0.80 | 4 | 0 | 128 |
| cave, then open air | no | 0.98 | 12.26 | 42 | 5 | - |
|  | **yes** | 0.65 | 1.11 | 7 | 0 | - |
| branched, 5 m high | no | 1.14 | 2.18 | 11 | 3 | 168 |
|  | **yes** | 0.76 | 1.40 | 9 | 6.5 | 175 |
| curved, 5 m high | no | 1.08 | 1.94 | 9 | 3.5 | 154 |
|  | **yes** | 0.70 | 1.13 | 7 | 5 | 166 |
| branched, 2 m high | no | 0.84 | 1.74 | 17 | 10.5 | 171.5 |
|  | **yes** | 0.68 | 1.48 | 11 | 7 | 171 |
| curved, 2 m high | no | 0.77 | 1.65 | 14 | 11 | 158.5 |
|  | **yes** | 0.64 | 1.39 | 10 | 9 | 161 |
| widened, 2 m high | no | 0.82 | 1.66 | 10 | 5.5 | 114 |
|  | **yes** | 0.72 | 1.28 | 8 | 5 | 113 |

* Every run in a cave finished (more than half the bats out within 300 steps).
* **Where there is room, cohesion holds the group together** near the real-bat distance. The pull does part of it: the same rule
  without pull gives 1.33 / 1.95 m in open air and 0.86 / 1.19 m in the big cave.
* **In narrow caves it changes less:** the walls already keep the bats together.
* In the 5 m high caves cohesion costs 7-12 steps and adds wall hits: they rise from 3 to 6.5 per run in the branched cave and from 3.5 to 5 in the curved one.

## Limits

* 2 m high caves still give 5-9 wall hits per run with cohesion; the 2D model gives 1-6.
* In open air the group tends to split into a few clusters: a bat follows its loudest neighbours, not the whole swarm.
* Not repeated with the final settings: groups of 10 and 50 bats, `urban_pillars` and `roost`. With an earlier sound model cohesion
  did not help in arenas with obstacles or very narrow passages.
