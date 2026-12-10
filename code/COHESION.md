# Cohesion

Extension "cohesion". The original bats only ever turn **away** from the louder ear, so the
swarm keeps spreading out (the paper notes it found no acoustic mechanism that keeps the agents together). This
extension adds a rule that also lets a bat turn **toward** the others, using nothing but the same collective
soundscape: the bat still cannot tell calls of others, body echoes and wall echoes apart.

| File | Role |
|---|---|
| `library/Cohesion.py` | the rule: zones on loudness, soft transitions, presets (new) |
| `library/CohesionMetrics.py` | per-run measures, summaries, paired comparison, calibration fit (new) |
| `SCRIPT_Cohesion.py` | runs: pilot, final and open stages, single custom runs (new) |
| `SCRIPT_Cohesion_Calibrate.py` | sets the zone edges from the baseline runs (new) |
| `SCRIPT_Cohesion_Analysis.py` | tables and working plots (new) |
| `SCRIPT_Cohesion_Figures.py` | figures for the reports (new) |
| `results/cohesion_calibration.json` | the frozen zone edges used for every reported run (new) |
| `library/Swarm.py` | **changed**: optional `cohesion=None` argument; 17 added lines (store the rule, replace the turn after the steering line, log the zone) |
| `SCRIPT_Replicate_Paper.py` | **changed**: `run_one(..., cohesion=None)`, cohesion runs saved as `coh-*.pck` |
| `SCRIPT_Swarm.py` | **changed**: one setting `cohesion = None` to watch a cohesion run interactively |

With `cohesion=None` (the default everywhere) none of the new code runs and the model is the original one:
re-running branched default replications 0-2 reproduced the baseline runs exactly (same steps, collision
events and nearest-neighbour modes).

Run everything from `code/`.

## Quick start

```bash
# once: zone edges from the 25-bat branched baseline runs (the defaults reproduce the frozen file)
python SCRIPT_Cohesion_Calibrate.py

# check that every pilot setting starts (5 bats, 3 steps each, nothing saved)
python SCRIPT_Cohesion.py --stage pilot --calibration results/cohesion_calibration.json --smoke-test

# runs (3 in parallel; finished runs are skipped, so an interrupted stage can be restarted)
python SCRIPT_Cohesion.py --stage pilot --workers 3 --calibration results/cohesion_calibration.json
python SCRIPT_Cohesion.py --stage custom --arena branched --setting fuzzy_cohesion_noguard \
                          --replications 3 --workers 3 --calibration results/cohesion_calibration.json
python SCRIPT_Cohesion.py --stage open --best fuzzy_cohesion_noguard --workers 3 \
                          --calibration results/cohesion_calibration.json

# tables and working plots (one arena at a time; runs are loaded one by one)
python SCRIPT_Cohesion_Analysis.py --arena widened

# report figures
python SCRIPT_Cohesion_Figures.py rule
python SCRIPT_Cohesion_Figures.py run --arena branched --replication 0
python SCRIPT_Cohesion_Figures.py spacing --arena widened
python SCRIPT_Cohesion_Figures.py open --replication 0
python SCRIPT_Cohesion_Figures.py gif --arena branched --replication 1     # animation, both rules side by side
```

Always pass `--calibration results/cohesion_calibration.json`; without it the fuzzy settings use the provisional
edges in `Cohesion.py` and a warning is printed. A setting is `PRESET` or `PRESET:param=value,...`, e.g.
`fuzzy_cohesion_noguard:adapt=true`; `none` is the original rule.

Cohesion runs use the same seed as the original-rule run with the same arena, condition, swarm size and
replication, so every cohesion run has a **paired** original run with the same start. The analysis reports each
setting minus its paired original run.

## The rule

Each step the bat has the two numbers the original model computes: the **level** at the louder ear
(`maxed1`, model units) and **which ear** is louder. The original rule always makes a full turn away. The cohesion
rule sorts the level into three zones:

| Zone | Level (frozen edges) | Typical distance to the nearest bat | Turn |
|---|---|---|---|
| quiet | below 600 | farther than 0.75 m | toward the louder side, half strength (`k_att` = 0.5) |
| comfortable | 668-727 | 0.41-0.54 m | straight on |
| loud | above 912 | closer than 0.17 m | away, full turn (as the original) |

Between the zones the turn changes linearly (fuzzy memberships that always sum to 1), so there are no jumps at the
edges. `Cohesion.turn_fraction` returns a turn fraction `u` in [-1, 1]; `Swarm.py` multiplies it with the original
maximum turning rate.

### Calibration

The rule acts on loudness, the target is in metres (real bats: most common nearest-neighbour distance 0.47 m,
Weesner et al. 2023 as reanalysed by Vanderelst & Peremans 2025). `SCRIPT_Cohesion_Calibrate.py` pairs, for every
bat and step of the 25-bat branched baseline runs, the level the bat heard with its true nearest-neighbour
distance (steps after 50, at least 1 m from a wall, nearest bat within 2 m), fits
`level = a + b ln(distance)` and converts chosen distances to levels:

* fit: `level = 539.2 - 210.2 ln(d)`, R² = 0.31, 6522 bat-steps; binned medians within about 20 of the fit
  from 0.42 to 1.47 m.
* R² = 0.31 means loudness is a rough distance cue: at the same distance the level varies a lot (direction of the
  neighbour relative to the call beam, random echo strength, the rest of the swarm). The 0.17 m edge lies below
  the observed distances (1 % quantile 0.29 m) and is an extrapolation.

The resulting file is frozen; all reported runs use it.

### Presets and switches

| Setting | What it is |
|---|---|
| `fuzzy_cohesion_noguard` | **main rule** (three zones above) |
| `fuzzy_repulsion_only:guard_full=None` | same zones, no attraction: separates "pulling" from "turning less hard" |
| `...:k_att=0.25`, `...:k_att=1.0` | weaker / stronger pull |
| `fuzzy_cohesion_noguard:adapt=true` | adaptive pull (Gorbonos et al. 2016): pull up to 2x harder when the last 0.2 s were quiet |
| `fuzzy_cohesion_noguard:side=graded` | turn size also depends on how much louder one ear is |
| `fuzzy_cohesion` | main rule plus a **guard** zone below 350-450 that keeps the original repulsion (rejected, see below) |
| `crisp_authors` | the authors' unpublished `cohesion` condition: full turn toward below 700, away above |
| `baseline` | the original rule through the controller (reproduces it exactly) |

## Measures

Per run (`CohesionMetrics.run_metrics`), first 50 steps dropped, as in `SCRIPT_Replicate_Paper.py`:

* `nn_mode_3d`, `nn_mean_3d`, `nn_median_3d`: most common / average / median distance to the nearest bat
  (real bats: mode 0.47 m, mean 0.69 m).
* `pct_agent13`: % of bat-steps with a neighbour closer than 13 cm (real bats 0.55 %).
* `collision_events_all`: wall crossings, crossings less than 5 steps apart count as one event.
* `exit_time_s`: time until half of the bats have left; `pct_wall13`, `wall_dist_*`: closeness to walls.
* `frac_zone_*`: share of bat-steps in each zone.
* Open arena (after 90 % of the bats left the corridor): spread of the group (radius of gyration: root-mean-square
  distance of the bats from the group centre), groups of bats linked by neighbours closer than 2 m, share of
  isolated bats.

## Results

**Pilot**, widened arena, 25 bats, 3 seeds per setting, medians (paired = setting minus original, same seeds):

| Setting | NN mode (m) | NN mean (m) | < 13 cm (%) | wall events | exit (s) |
|---|---|---|---|---|---|
| original rule | 0.75 | 1.50 | 0.00 | 2 | 4.48 |
| **main rule** | **0.50** | 1.08 | 0.26 | 3 | 4.60 |
| main rule, adaptive | 0.49 | 0.84 | 0.35 | 3 | 4.64 |
| main rule, k = 1 | 0.49 | 1.02 | 0.27 | 4 | 5.72 |
| main rule, k = 0.25 | 0.60 | 1.10 | 0.13 | 3 | 4.64 |
| no attraction | 0.74 | 1.73 | 0.19 | 4 | 4.64 |
| guard on | 0.57 | 1.61 | 0.13 | 5 | 4.64 |
| graded side | 0.62 | 1.03 | 0.06 | 4 | 4.64 |
| authors' crisp rule | 0.64 | 1.60 | 0.15 | 6 | 5.68 |

* The pull brings the spacing from 0.75 m to about 0.50 m (real bats 0.47 m) on all three seeds; without
  attraction the spacing stays at the original value, so the pull, not the softer turning, causes it.
* Near-touches stay below the real-bat 0.55 %. Cost: about one more wall event per run (within the baseline range
  1-6) and no slower exit. Strong pull (k = 1) and the authors' crisp rule slow the exit by about 28 %.
* The guard does not help: fewer close bats, more wall events, stragglers drift off.
* With attraction, bats gather about 0.7 m from the walls (no peak without attraction): near a wall its echoes make
  the louder side the wall, so the bat turns toward it until the level reaches the comfortable band.

**Open arena**, 25 bats, 200 steps, seed 0: with the original rule the bats fan out in all directions (spread about
57 m after 8 s); with the main rule they leave as a group (spread about 12 m, most common spacing 0.48 m). Part of
that spread is one pair that leaves the group: two bats at about 0.5 m hear each other in the comfortable band and
no longer turn toward the quieter main group.

**Branched arena**, main rule, 25 bats, seeds 0-2 (medians, paired with the original rule on the same seeds):

| | NN mode (m) | NN median (m) | NN mean (m) | < 13 cm (%) | wall events | exit (s) |
|---|---|---|---|---|---|---|
| original rule | 0.65 | 0.81 | 1.45 | 0.07 | 3 | 6.60 |
| main rule | 0.45 | 0.69 | 1.62 | 0.39 | 5 | 7.92 |

* The spacing drops on all three seeds (NN mode 0.38 / 0.45 / 0.50 m against 0.65 / 0.62 / 0.83 m), to about the
  real-bat value; near-touches stay below 0.55 %.
* The cost is larger than in the widened arena: about 2 more wall events per run, 20 % slower exit (+1.4 s) and
  more time close to walls (5 % of steps less than 0.19 m from a wall, original 0.67 m). Seed 0 had 13 wall events
  and needed 234 steps.

## Known limitations

* **One loudness scale for walls and bats.** The pull also draws bats toward walls (the 0.7 m peak in the widened
  arena; more wall events and a slower exit in the narrower, branching corridor). The guard zone,
  meant to protect against this, was rejected: in a full corridor a quiet bat is a straggler in the middle of the
  corridor (nearest bat about 11 m away), not a bat next to a wall, and near a wall the level is high (median 1018
  within 0.3 m), so the loud zone already pushes away from walls.
* **Cohesion is local.** A bat turns toward its loudest neighbours, not toward the centre of the swarm, so small
  groups and pairs can split off.
* **Loudness is a rough ruler** (R² = 0.31), and a neighbour behind or beside the bat can be almost silent; a
  bat moves 0.36 m per step, so a few close passes cannot be avoided at this time resolution.
* **Not combined with vertical movement.** `VerticalSwarm` has its own copy of `simulation_step`; to run both
  extensions together the hook from `Swarm.py` has to be added there as well.
* The pilot used 3 seeds: enough to choose a rule, not to prove an effect.
