# Combined model: vertical movement + cohesion

One driver runs all four versions of the model with the same seeds.

| Mode | Model | Steering |
|---|---|---|
| `original` | `Swarm.Swarm` | left/right, away from the louder side |
| `vertical` | `VerticalSwarm` with floor/ceiling echoes (`v1_fc1` in VERTICAL.md) | the same, plus up/down |
| `cohesion` | `Swarm.Swarm(cohesion=...)`, main rule of COHESION.md | left/right, toward (quiet) or away (loud) |
| `combined` | `CombinedSwarm` | both axes, toward (quiet) or away (loud) |

New files, no existing file changed: `library/CombinedSwarm.py` (the model), `SCRIPT_Combined.py` (the driver),
`results/combined_calibration.json` (zone edges) and this file.

## How to run (from `code/`)

```bash
python SCRIPT_Combined.py --dry-run                            # what would run and what is reused
python SCRIPT_Combined.py --verify                             # checks, 5 bats, about 2 minutes
python SCRIPT_Combined.py --modes combined --replications 1    # one combined run
python SCRIPT_Combined.py --workers 4                          # all modes, branched, 3 replications
python SCRIPT_Combined.py --modes vertical combined --arenas sloped --workers 4
python SCRIPT_Combined.py --modes combined --edges frozen      # with the cohesion-only zone edges
python SCRIPT_Combined.py --summarize                          # medians and paired differences
```

Rerun the same command to resume: saved runs are reused. `--setting` takes any setting of COHESION.md, e.g.
`fuzzy_cohesion_noguard:adapt=true`.

Original and cohesion runs keep their usual names (`results/base_*.pck`, `results/coh-*.pck`), so existing runs count.
Vertical and combined runs and the summary are in `results/combined/`. Original and cohesion modes run only in
`branched`, `curved` and `widened`; the other two also run in the arenas of `ExtraArenas.py`.

**Seeds.** Replication r starts from the same positions in all four modes (the baseline seeds), so modes are compared in
pairs. The runs in `results/vertical/` used other seeds and are not reused.

## The rule

The level at the louder ear, L, gives one rule output, as in the cohesion-only model:

    g = w_loud(L) - k * w_quiet(L)          k = 0.5

It is applied to both axes: `turn = max turn * (side of the ears) * g` and `v = (up/down cue) * g`. The cue is the one of
`VerticalSwarm`: +1 if the lower half is louder, -1 if the upper half is, 0 if they differ by less than 10 %. A loud bat
steers away from the louder half; a quiet bat steers toward it at half strength.

The flight-path angle changes by `v * largest change + (1 - |v|) * relaxation to level`. With |v| = 1 this is
`VerticalSwarm`, with v = 0 its "no cue" case; in between the change is gradual. The relaxation share is a modelling choice: without
it, a bat in the comfortable zone would keep climbing or diving.

The premise holds: the bat uses only summed loudness (louder ear, louder half, overall level).

## Zone edges

The zones are defined by distances: comfortable at 0.41-0.54 m around the 0.47 m of real bats (Weesner et al. 2023), full
pull beyond 0.75 m, full avoidance below 0.17 m. Loudness is only the conversion. Floor and ceiling echoes raise the
loudness (median level 720 against 589, branched), so the combined model keeps the distances and converts them again, using the
three `v1_fc1` branched runs:

| | L1 (quiet) | L2-L3 (comfortable) | L4 (loud) | R² of the fit |
|---|---|---|---|---|
| cohesion only (frozen) | 600 | 668-727 | 912 | 0.31 |
| combined | 758 | 799-834 | 945 | 0.02 |

Share of steps of those `v1_fc1` runs in the quiet / comfortable / loud zone: 28 / 40 / 33 % with the frozen edges, 62 / 15 / 23 % with
the new ones (original model with the frozen edges: 61 / 27 / 12 %).

```bash
python SCRIPT_Cohesion_Calibrate.py --pattern "results/vertical/vertical_branched_v1_fc1_*.pck" \
       --out results/combined_calibration.json --plot output/combined_calibration.png
```

## Limitations

* **Weak calibration.** The median level still falls with distance (814 at 0.44 m, 753 at 0.72 m), but R² = 0.02: for a single
  bat and step, loudness says very little about distance once floor and ceiling reflect sound. Cohesion may therefore
  control spacing less well than in the cohesion-only model. The 0.17 m edge is an extrapolation.
* The edges come from the branched arena and are used in all arenas.
* The combined and cohesion modes differ in vertical movement, floor/ceiling echoes and zone edges. `--edges frozen` keeps the
  edges equal. There is no fixed-height control with floor/ceiling echoes and cohesion.
* Up/down attraction can pull quiet bats toward the floor or ceiling. Check `floor_events_all`, `ceiling_events_all` and
  `h_mean` in the summary. Two 10-bat runs of 35 steps showed no floor or ceiling hits, which is too short to rule it out.
