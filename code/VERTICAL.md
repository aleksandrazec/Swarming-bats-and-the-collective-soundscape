# Vertical movement

Extension "vertical movement" (report section 2.3.1). Four new files; no existing file is
modified:

| File | Role |
|---|---|
| `library/VerticalSwarm.py` | `VerticalSwarm(Swarm.Swarm)`: floor/ceiling, floor/ceiling acoustics, vertical steering, motion limits. All parameters are in one block at the top. |
| `library/VerticalKinematics.py` | trajectory metrics defined as in the two field sources (Kloepper-style per bat, Brasar-style per step, heights) + self-test |
| `SCRIPT_Vertical.py` | experiment driver (mirrors `SCRIPT_Replicate_Paper.py` / `SCRIPT_Arenas.py` and imports their metric code), plus `--verify` and `--diagnostics` |
| `VERTICAL.md` | this file |

Run everything from `code/`.

## How to run

```bash
python SCRIPT_Vertical.py --dry-run          # plan, seeds, required climb angles, bounds check
python SCRIPT_Vertical.py --smoke-test       # 5 bats, 5 steps per configuration, nothing saved
python SCRIPT_Vertical.py --workers 3        # full set, 15 replications (resumes if interrupted)
python SCRIPT_Vertical.py --sensitivity      # also H = 1.6 / 4.0 m and GAMMA_MAX = 20 / 58 deg
python SCRIPT_Vertical.py --arenas branched sloped --replications 1
python SCRIPT_Vertical.py --summarize        # next to the baselines + field plausibility table
python SCRIPT_Vertical.py --recompute        # rebuild the summary CSV from saved .pck files (no rerun)
python SCRIPT_Vertical.py --verify           # regression vs Swarm + unit checks (5 bats; --verify-bats 25)
python SCRIPT_Vertical.py --diagnostics --workers 4   # grid spacing, runtime, level change, mode agreement
python library/VerticalKinematics.py         # kinematics self-test on synthetic tracks
```

Other flags: `--replications`, `--max-steps` (default 300), `--overwrite`.
A 25-bat run needs about 1 GB of RAM (the stored pulses, as in the baselines), so pick
`--workers` from your memory, not your core count.

In code:

```python
from library import VerticalSwarm
s = VerticalSwarm.VerticalSwarm(25, arena)                                   # vertical + floor/ceiling on
s = VerticalSwarm.VerticalSwarm(25, arena, vertical=False,
                                floor_ceiling_acoustics=False)               # == Swarm.Swarm, step by step
s = VerticalSwarm.VerticalSwarm(25, arena, floor_ceiling_acoustics=False)    # diagnostic: no centring cue
s = VerticalSwarm.VerticalSwarm(25, arena, route_prior=True)                 # route-prior hypothesis
s = VerticalSwarm.VerticalSwarm(25, arena, vertical_mode='louder_ear')       # cheaper up/down levels
```

### Experiment set (25 bats, condition `default`)

The results below use 3 replications per configuration (`--replications 3`); 15 would
match the baselines.

| Arena | Configurations |
|---|---|
| `branched` | 2 × 2: vertical {off, on} × floor/ceiling acoustics {off, on} (`v0_fc0`, `v0_fc1`, `v1_fc0`, `v1_fc1`) |
| `curved`, `widened` | `v1_fc1` and the `v0_fc1` control |
| `sloped`, `sloped_curved` | `v1_fc1`, `v0_fc1`, `v1_fc1_rp` (route prior) |
| `sloped_flat` | `v1_fc1`, `v0_fc1` |
| `roost` | `v1_fc1`, `v0_fc1` (Mazar & Yovel L-corridor with obstacle, flat; see `ARENAS.md`) |
| `urban_canyon`, `urban_pillars`, `urban_blocks` | `v1_fc1`, `v0_fc1` (flat street layouts; obstacles are holes in the floor/ceiling grid; see `ARENAS.md`) |
| `--sensitivity` | `branched`, `sloped`: `v1_fc1` with H = 1.6 or 4.0 m, or GAMMA_MAX = 20 or 58° (one change at a time) |

`v0_fc0` is the original model, run with this script's seeds (a fresh replicate of B1).
`v0_fc1` separates the effect of the extra reflectors from the effect of moving
vertically. `v1_fc0` is the diagnostic: without floor/ceiling echoes there is no vertical
centring cue and bats can drift. With vertical movement off, bats keep their fixed height
(original model). In the sloped arenas the rising floor then passes above them; those
steps are counted as floor/ceiling crossings but not corrected.

**Exit test.** Flat arenas keep the original 2D test (`Swarm.remove_bats_in_end_region`).
Sloped arenas with vertical movement use `remove_bats_in_end_region_3d`: horizontal distance
< 0.15 m and z inside the corridor bounds at the exit's floor height.

**Seeds.** CRC32 of `vertical|arena|condition|n_bats|replication|config` (the scheme of
`make_seed` with a `vertical` tag and the configuration), so runs are repeatable and never
share seeds with the baseline or arena runs.

**Output.** `results/vertical/vertical_<arena>_<config>_<rep>.pck`,
`results/vertical/vertical_summary.csv`, `tables/vertical_comparison.csv`. The files
`baseline_summary.csv` and `arenas_summary.csv` are only read.

## The model

### Floor and ceiling

Bounds per position: floor = `floor_height(x, y)` − H/2, ceiling = `floor_height(x, y)` + H/2.
`floor_height` is the corridor's **mid** height: `ExtraArenas._finalize` puts the wall
reflectors at `floor(x, y) + U[-1, 1]`. The original SVG arenas have no `floor_height`
and get a flat profile at 0. Start heights are as in the original (U[−0.5, 0.5] m),
relative to the local `floor_height` at the start position. They are inside the bounds
for every H ≥ 1.0 m, so also for H = 1.6 m. No extra random numbers are drawn.

A floor or ceiling crossing is handled like a wall crossing. It is counted separately
(`floor_crossed` / `ceiling_crossed` per step in the log, positions in
`swarm.floor_positions` / `ceiling_positions`), z is put back `CLAMP_MARGIN` inside the
bound, the speed drops to 1 m/s and the flight-path angle is set to level.

### Floor and ceiling acoustics

Floor and ceiling reflector grids cover the arena polygon (holes excluded). For each focus
bat, the floor points and the ceiling points within `SURFACE_RADIUS` go to
`PulseGeneration.get_pulses` as **two separate reflector sets**, each with its own
`'walls'` and `'walls2'` call. They are never merged with the wall reflectors, so each
surface gets its own closest-reflector-per-10°-azimuth selection and cannot mask a wall
echo (checked in `--verify`). The rows keep `pulse_type` `'walls'` / `'walls2'`, so
`get_delays` and `process_pulses` treat them like walls. A `surface` column (`wall`,
`floor`, `ceiling`, `bat`, `perched`) is added for diagnostics.

Implementation detail: before the call, the points are reduced to exactly the points
`get_pulses` would select (closest per azimuth segment, computed with
`PulseGeneration.closest_point_per_segment` on the same angles and distances).
`get_pulses` would set all other points to −1000 dB, so the audible result is the same,
and the call is ~100× cheaper. Each surface contributes about 36 echoes ('walls') plus
36 × (number of other bats) ('walls2').

### Vertical steering rule

The horizontal rule is unchanged: turn away from the louder ear (ILD sign) at the 2 g
turning rate. The vertical rule is its analogue on the same collective soundscape. The
pulses the focus bat hears (the same DataFrame used for the ILD: other bats' calls, all
echoes, walls, floor, ceiling) are split by arrival elevation in the bat's own frame into
**above** and **below** its horizontal plane. Pulses within ±`DEAD_ZONE_DEG` count for
neither half. Each half goes through the same cochlear model (`Tadarida.pulses2cochlear`
with the same delays) and is integrated over the **same window** as the ILD
(`half_width` samples around the ILD maximum). The ears are combined as for 'maxed'
(maximum of left and right). If the lower half is louder by more than
`VERTICAL_THRESHOLD` (relative), the bat steers up; if the upper half is, it steers down.
Otherwise there is no vertical cue and the flight-path angle relaxes towards its preferred
value with time constant `TAU_RELAX`: level by default, or the corridor slope with the
route prior. This follows Kloepper et al.: real bats do not re-adjust pitch echo by echo.

**This is an idealisation.** It assumes the bat can tell sound from above apart from
sound from below with the elevation-dependent hearing already in the model, and that it
can compare the integrated loudness of the two hemifields the way it compares its two
ears. The model has no mechanism for how a real bat would do that.

The halves contain every row, including the rows `get_pulses` masks at −1000 dB
(non-selected wall points, clipped to 0 dB SPL by `Tadarida.get_decibels`), exactly as
in the ILD. `DROP_MASKED_IN_HALVES = True` leaves them out. That saves only ~2% of
runtime, because most masked rows are distant walls inside the dead zone, so each half
holds only ~3–4k of the ~52k rows. It gave the same up/down decision in 100% of the
bat-steps checked by `--diagnostics`. About 20% of the *audible* rows (distant wall
echoes and some bats) fall inside the ±5° dead zone and count for neither half.

### Motion and limits

* The flight-path angle γ (relative to the horizon, > 0 climbing, like Kloepper's pitch
  angle) and the heading ψ are set explicitly each step: move `speed · dt` along
  (ψ, γ), then `Bat.goto(x, y, z, yaw=ψ, pitch=−γ, roll=0)`. pyBat's pitch is positive
  **nose down** (checked in `--verify`). As in `Frame.move`, the rotation is applied
  before the move.
* Heading: ψ += `Holderied.turning_rate(speed)` · sign · dt, identical to the original
  (2 g at 3D speed). With γ held at 0 this reproduces `Bat.motion` to 1e-9 m (checked in
  `--verify`).
* Speed: unchanged (+0.12 m/s per step up to 9 m/s, now the 3D speed). Horizontal ground
  speed is speed · cos γ. Kloepper's dive speeds (max 11.1–22.8 m/s) are higher because
  they are open-air dives. Brasar's 7 m/s cap is a tracker filter for a different, smaller
  species in a small chamber.
* Vertical acceleration: at most a_v = sqrt(A_TOTAL² − a_h²), where a_h = v cos γ |ψ̇| is
  the horizontal (lateral) acceleration of this step (2 g at level flight). The vertical
  turn rate is a_v / v, so at 9 m/s in a 2 g turn γ changes by up to 5.8° per step. After
  a crossing (1 m/s), both turn rates are very large, as in the original model (45° per
  step horizontally). The tangential acceleration of the speed-up (3 m/s²) is not counted
  in the budget.
* |γ| ≤ GAMMA_UP_MAX / GAMMA_DOWN_MAX. Vertical speed is therefore ≤ v sin(GAMMA_MAX),
  with no separate cap.
* Route prior (`route_prior=True`, `--route-prior` configurations `*_rp`, off by default):
  γ relaxes towards the local corridor slope, atan((floor(p + 1 m · heading) − floor(p)) / 1 m),
  instead of to 0. Acoustic cues still override it. This is a modelling hypothesis
  motivated by Kloepper's stereotyped dives, which were probably guided by a cognitive map
  and vision.
* `--dry-run` prints the climb angle each arena requires (atan of the steepest
  `floor_height` slope) and warns if it is ≥ GAMMA_MAX or within 10° of it. The sloped
  arenas need 3.7° (straight) and 3.3° (curved), far below 20°.

### Parameters

All in one block at the top of `library/VerticalSwarm.py`.

| Parameter | Default | Source |
|---|---|---|
| `CORRIDOR_HEIGHT` H | 2.0 m | original model: wall reflectors span ±1 m (`Utils.symmetric_uniform(x, 1)`, `ExtraArenas.WALL_Z_HALF_RANGE`). Sensitivity 1.6 m (Brasar's chamber height) and 4.0 m (assumption) |
| `START_Z_HALF_RANGE` | 0.5 m | original model (`Swarm.__init__`: z ~ U[−0.5, 0.5]) |
| `GAMMA_UP_MAX`, `GAMMA_DOWN_MAX` | 40°, 40° | Kloepper: mean dive pitch −36.8° (per bat −9.0 to −58.4°). Symmetric = **assumption** (no climb data). Sensitivity 20°, 58° |
| `A_TOTAL` | 30 m/s² | Brasar tracker filter threshold (not a measurement); conservative next to Kloepper's measured 2.6–9.2 g |
| horizontal turning | 2 g | original model (`Holderied.turning_rate`) |
| speed | +0.12 m/s per step, max 9 m/s, 1 m/s after a crossing | original model |
| `TAU_RELAX` | 0.25 s | assumption (6 calls) |
| `VERTICAL_THRESHOLD` | 0.1 (relative level difference) | assumption |
| `DEAD_ZONE_DEG` | 5° | assumption |
| `SURFACE_RADIUS` | 6 m | assumption for speed (the selection does not change up to 50 m, see diagnostics) |
| `SURFACE_SPACING` | 0.1 m | = wall reflector spacing; 0.2 m shifted the selected echo levels by ~2 dB (median) and was rejected; 0.05 / 0.1 / 0.2 m compared in `--diagnostics` |
| `CLAMP_MARGIN` | 0.02 m | assumption |
| `RECOVERY_SPEED` | 1 m/s | original model (wall crossings) |
| `SLOPE_LOOKAHEAD` | 1 m | assumption (route prior only) |
| `VERTICAL_MODE` | `'full'` | 4 cochlear runs (both ears, both halves); `'louder_ear'` = 2 runs |
| `DROP_MASKED_IN_HALVES` | False | exact pipeline; True saves ~2% runtime with identical decisions (`--diagnostics`) |

## Measures

`SCRIPT_Vertical.py` reports everything `SCRIPT_Replicate_Paper.compute_metrics` reports,
with identical definitions (first 50 steps trimmed, collision events = crossings < 5 steps
apart, `*_all` / `*_after50`, % within 13 cm, NN modes 3D and xy). It also reports the
exit and geometry measures of `SCRIPT_Arenas.py` (`exit_prob`, `exit_steps_*`,
`pct_wall13_xy`, ...) and adds:

* `floor_crossings_*`, `floor_events_*`, `ceiling_crossings_*`, `ceiling_events_*`:
  separately, with the same event rule as the walls
* `surface_bounces`: a floor hit followed by a ceiling hit (or the reverse) of the same
  bat within 5 steps
* heights relative to the local corridor mid height (`h_mean`, `h_sd`, `h_q05` … `h_q95`,
  `h_pct_near_surface` = % of time within 13 cm of floor or ceiling); `z_std` (absolute z,
  as in B6) is kept for comparison with the baseline
* `vz_abs_*`, `gamma_abs_*`, `gamma_median`: vertical speed and flight-path angle (median,
  95th percentile, max)
* Kloepper-style per bat (`kl_<x>_med/min/max` over the bats of a run): max, min and
  average 3D speed, max g-force, straightness index, average and max curvature, mean
  flight-path angle
* Brasar-style per step: `br_frac_pass` (acc ≤ 30 m/s², turn ≤ 50° per 25 ms,
  displacement ≤ 1 m), the separate criteria, `br_frac_speed7_ok` (≤ 7 m/s, reported
  separately because the model's 9 m/s exceeds it by design), `br_acc_*`, `br_turn25_*`
* vertical cue statistics (`frac_cue_up/down/none`, `vertical_relative_abs_median`),
  floor/ceiling echo counts, `seconds_per_step`, `seconds_per_bat_step`

**Smoothing.** The log has one position per call (25 Hz). Positions are smoothed with a
Savitzky–Golay filter (5 samples = 0.2 s, cubic). Velocity and acceleration are the
derivatives of the same local polynomials. Kloepper used spline smoothing of 50 fps video;
this is the local-polynomial equivalent and is the same for all conditions. Tracks are cut
at every wall/floor/ceiling crossing, because the snap-back is not flight. Derivatives
are taken only within free-flight segments of at least 5 samples. Straightness uses the
whole track. Derivatives use only samples with a full centred window: the first and last
2 samples of a segment are dropped, because the polynomial fit at the edges amplified the
model's alternating turns to ~5 g. Per-bat numbers use the whole track; per-step and
height numbers skip the first 50 steps, like `compute_metrics`.
`python library/VerticalKinematics.py` checks the functions on straight lines, circles,
helices, accelerating tracks and a zig-zag with known values.

Caveat: the model turns bang-bang (±2 g, sign chosen anew every 40 ms). The raw
step-to-step acceleration is 2 g horizontally, plus the vertical part. Smoothing reduces
an alternating left/right zig-zag to ~0.3 g, while consistent turns stay at 2 g. The
smoothed numbers therefore describe the flight path, not the instantaneous control
commands. Kloepper's numbers are smoothed too.

`--summarize` prints median [min, max] per configuration next to `v0_fc0` and the
matching baseline (B1/B6 for branched, B2 for curved/widened, `arenas_summary.csv` for the
sloped arenas). It also prints a **field plausibility** table: simulated per-bat max g,
straightness, curvature, mean γ and speeds next to Kloepper's ranges, and the share of
steps that pass Brasar's criteria. These are plausibility ranges, not targets.

## What the two field sources do and do not provide

**Kloepper et al. 2025** (iScience 28:114099): *T. brasiliensis*, our model species. 26
single bats diving into a canyon roost in open air at dawn, tracked 9.5–25.6 m above the
ground. Per bat: max speed 11.1–22.8 m/s (mean 18.1), average speed 10.7–19.6 (16.5), max
g-force 2.6–9.2 g (6.1), mean pitch −9.0 to −58.4° (−36.8°), straightness 0.43–1.00
(0.90), mean curvature 0.11 1/m, max curvature 0.08–0.55 1/m. The bats did not change
pitch or curvature in response to individual echoes. Ground echoes were modelled as a
specular reflection off the nearest large surface.
*Does not provide:* climb data (dives only), swarms, confined flight, height
distributions.

**Brasar 2026** (Lund University MSc thesis, LUTFMA-3629-2026): *Myotis myotis/blythii*
in a 5 × 3 × 1.6 m cave chamber, up to 5 bats, 3D positions accurate to ~3.6 cm. The
tracker accepts a point only if it is ≤ 25 ms after and ≤ 1 m from the previous one,
speed ≤ 7 m/s, acceleration ≤ 30 m/s², turn ≤ 50°. **These are filter thresholds judged
realistic by an expert, not measured distributions.** Trajectories are 1–25.5 m long
(mean 6.1 m) and last 0.35–7.2 s.
*Does not provide:* climb-angle, vertical-speed or height distributions.

Neither matches our setting (a dense swarm of *T. brasiliensis* in a corridor), so they
give plausible ranges, not targets.

## Known limitations

* No gravity or energy cost of climbing: climbing and diving are symmetric apart from the
  separate angle limits, and speed does not depend on γ.
* Call rate fixed at 25 Hz (one decision per call). Kloepper's diving bats called about
  every 160 ms.
* Up/down discrimination is idealised (see the steering rule).
* The model's emission beam (`nose_function`) points downward: at azimuth 0 it is −0.1 dB
  at −30° elevation and −7.1 dB at +30°. At equal distance the floor is therefore louder
  than the ceiling (about 8–9 dB near the vertical), and bats settle above the corridor
  mid height (see the results below). This comes from the HRTFs already in the model, not
  from the new code.
* The vertical rule is bang-bang like the horizontal one. The relative up/down
  difference is usually far above the threshold, so γ zig-zags by a few degrees per step
  rather than relaxing.
* With vertical movement off, `VerticalSwarm` calls `Swarm.get_closest_point`, which writes
  z into the arena arrays (original behaviour, needed for the exact regression). With
  vertical movement on it uses non-mutating helpers.
* `Swarm` logs `focus_bat` as the bat's list index at that step, which shifts when bats
  exit. Per-bat metrics therefore use `VerticalKinematics.bat_data(swarm)`, which reads
  each bat's own logger and adds the real `bat_id`. Grouping `export_bat_data()` by
  `focus_bat` stitches different bats together once any bat has exited.
* Supported conditions with the extension on: `default`, `no_others`, `cohesion`,
  `random`, `perched`, `perched2` (not `muted` / `differential`).
* With H = 4 m the wall reflectors still only span ±1 m around the mid height.
* The corridor height (2 m, an assumption) and the flight-path angle limit (40°, taken
  from dives) were not varied: the `--sensitivity` set exists but was not run. Results
  that depend on them, such as the number of ceiling events and the 3D spacing, are
  untested against these choices.

## Results of the checks (2026-12-10)

All numbers below are from this machine.

**`--verify`** passed. `VerticalSwarm(vertical=False, floor_ceiling_acoustics=False)`
equals `Swarm.Swarm` exactly: position difference 0, identical logs, wall crossings and
arena arrays, 2 seeds × 30 steps × 5 bats. Unit checks: pitch sign; γ = 0 reproduces
`Bat.motion` (9e-15 m over 50 steps); at γ = 25° the yaw rate and ground track are
unchanged; Δγ = sqrt(30² − a_h²)/v·dt (5.8° per step); the γ limit; floor/ceiling
clamping and separate counting; the above/below split and decision; the elevation
column (all floor echoes below, all ceiling echoes above); end-to-end, a bat 0.15 m
above the floor steers up 5/5 times and 0.15 m below the ceiling steers down 5/5 times;
wall echoes selected with floor/ceiling on are identical to those with them off; the
kinematics self-test. At mid height the cue was "up" 5/5 times (emission-beam bias,
see the limitations).

**`--diagnostics`** (branched, 25 bats, 3 steps, same seed; the three short runs were
running at the same time, so absolute times are inflated):

| variant | s/step | × original |
|---|---|---|
| `Swarm` | 56.1 | 1.00 |
| `v0_fc0` | 55.9 | 1.00 |
| `v0_fc1` (floor/ceiling only) | 63.8 | 1.14 |
| `v1_fc1` full (default) | 74–75 | 1.32–1.34 |
| `v1_fc1` louder_ear | 63.7 | 1.14 |

* Floor/ceiling add exactly 36 + 36 selected echoes per bat (~1800 rows with 'walls2').
* The paired median change of `max_integrated` at step 0 is **+20%** (range −26 … +77%).
* The louder-ear mode and dropping the masked rows both gave the same up/down decision
  as the default in 100% of 75 bat-steps. The full mode does not double the runtime, so
  it stays the default.
* Grid spacing: with the closest point per azimuth segment, the selected floor/ceiling
  level depends on the grid (0.2 m vs 0.1 m: median 2.3 dB, max 4 dB; 0.05 m vs 0.1 m:
  median 1.2 dB, max 3.8 dB). 0.1 m is used (= wall spacing); selection costs ~5 ms per
  surface per bat. A radius of 6 m vs 50 m changes nothing (0.000 dB).

## Results: 3 replications per configuration (2026-12-11)

48 runs: the 16 main configurations × 3 replications (25 bats, condition `default`,
300-step cap). The sensitivity set was not run. Values are the median over the 3 runs,
with [min, max] where the spread matters. Baselines (B1 for branched, the `default`
runs for curved/widened) are 15 runs each from `baseline_summary.csv`. Reproduce with
`python SCRIPT_Vertical.py --summarize`.

**With 3 runs, treat these as directions, not effect sizes.** Steps, speed, levels and
height spread are already stable with 3–5 runs. Collision counts, NN modes and the
% within 13 cm vary a lot and would need about 10–15 runs.

### Flat arenas

| | steps to >50% exit | wall collision events | floor / ceiling events | NN mode 3D / xy (m) | mean speed (m/s) | median level |
|---|---|---|---|---|---|---|
| **branched** B1 (15 runs) | 165 [163, 167] | 3 [1, 6] | – | 0.72 / 0.57 | 8.78 | 577 |
| `v0_fc0` (original model, new seeds) | 166 [164, 167] | 4 [3, 7] | 0 / 0 | 0.65 / 0.54 | 8.71 | 569 |
| `v0_fc1` (floor/ceiling echoes only) | 170 [168, 189] | 11 [5, 14] | 0 / 0 | 0.77 / 0.52 | 7.90 | 782 |
| `v1_fc0` (vertical, no floor/ceiling echoes) | **never** (300-step cap, 0 exits) | 3 [0, 7] | 1 / 1 | 2.01 / 0.82 | 1.12 | 494 |
| `v1_fc1` (vertical) | 205 [202, 205] | 9 [8, 12] | 0 / 5 [3, 5] | 0.90 / 0.78 | 7.71 | 725 |
| **curved** baseline (15 runs) | 150 | 4 [0, 5] | – | 0.74 / 0.57 | 8.67 | 629 |
| `v0_fc1` | 156 [154, 158] | 10 [9, 11] | 0 / 0 | 0.68 / 0.60 | 7.90 | 812 |
| `v1_fc1` | 195 [195, 211] | 13 [12, 15] | 0 / 6 [4, 7] | 0.82 / 0.98 | 7.02 | 713 |
| **widened** baseline (15 runs) | 112 | 3 [0, 5] | – | 0.73 / 0.62 | 8.71 | 592 |
| `v0_fc1` | 114 [113, 120] | 6 [2, 8] | 0 / 0 | 0.80 / 0.72 | 8.01 | 821 |
| `v1_fc1` | 143 [117, 157] | 9 [5, 11] | 0 / 4 [3, 5] | 0.76 / 0.67 | 7.29 | 712 |

* **The original model is reproduced.** `v0_fc0` matches B1 within its range (166 vs 165
  steps, 4 vs 3 collision events), with this script's own seeds.
* **Floor/ceiling echoes alone change the horizontal behaviour.** With heights fixed
  (`v0_fc1`), the extra echoes raise the median level (782 vs 569) and roughly double to
  triple the wall collision events in all three arenas (11 vs 4, 10 vs 4, 6 vs 3).
  Bats also spend more time within 13 cm of a wall (2.3% vs 0.4% of steps in branched).
  Exit times change little. A likely reason is that the extra, roughly left/right
  symmetric echoes mask part of the wall echoes and weaken the left/right difference.
  This was not tested directly.
* **Vertical movement slows the exit further.** `v1_fc1` needs 20–30% more steps than
  `v0_fc1` (205 vs 170, 195 vs 156, 143 vs 114) and adds 3–7 ceiling events per run.
  Mean speed is lower (7.0–7.7 vs 7.9–8.0 m/s), mainly because every crossing (wall,
  floor or ceiling) resets the speed to 1 m/s. Bats are slightly more spread out in 3D
  in branched and curved (NN mode 0.90 / 0.82 m vs 0.77 / 0.68 m), not in widened.
* **Heights stay inside the corridor.** With floor/ceiling echoes, the height spread
  (SD 0.29–0.31 m) is similar to the fixed random heights of the original model
  (0.28 m). There are no floor↔ceiling bounces, and bats are within 13 cm of a surface
  in only 1.1–1.6% of steps. Floor events are almost absent (1 in 24 vertical runs):
  bats settle about 0.2 m above the mid height (5–95%: −0.3 … +0.7 m), which is the
  emission-beam bias described in the limitations.
* **Without floor/ceiling echoes, vertical flight fails** (`v1_fc0`, all 3 runs). Every
  bat drifts onto the floor or ceiling, stays pinned there at 1 m/s, and no bat exits
  in 300 steps. Other bats and the ±1 m wall band do not give a usable vertical cue.

### Sloped arenas

| | steps to >50% exit | bats exited | wall collision events | floor / ceiling events | height rel. to mid, 5–95% (m) | mean flight-path angle per bat |
|---|---|---|---|---|---|---|
| **sloped** (ramp 3.7°) `v0_fc1` (fixed height) | 215 [206, 264] | 13 | 8 [8, 12] | 1 / 0 | −2.56 … +0.02 | 0° (fixed) |
| `v1_fc1` | 132 [127, 133] | 13 | 5 [4, 7] | 0 / 3 [2, 7] | −0.33 … +0.72 | +3.3° |
| `v1_fc1_rp` (route prior) | 130 [128, 136] | 13–14 | 6 [5, 8] | 0 / 4 [4, 5] | −0.32 … +0.70 | +3.6° |
| **sloped_curved** (ramp 3.3°) `v0_fc1` | **never**: 0.20–0.24 exited by step 300 | 5–6 | 9 [7, 12] | 1 / 0 | −2.05 … +0.28 | 0° (fixed) |
| `v1_fc1` | 175 [168, 177] | 13 | 13 [9, 13] | 0 / 5 [4, 9] | −0.33 … +0.69 | +2.9° |
| `v1_fc1_rp` | 185 [149, 187] | 13 | 11 [7, 12] | 0 / 4 [4, 7] | −0.28 … +0.69 | +2.7° |
| **sloped_flat** (control, no ramp) `v0_fc1` | 124 [124, 125] | 13–15 | 5 [4, 6] | 0 / 0 | −0.39 … +0.40 | 0° (fixed) |
| `v1_fc1` | 132 [125, 135] | 13 | 8 [4, 12] | 0 / 2 [2, 6] | −0.34 … +0.71 | 0.0° |

* **On a slope, vertical movement is what lets the swarm through.** Fixed-height bats
  end up far below the rising corridor (in `v0_fc1` up to 2.6 m below the mid height;
  with vertical movement off this is counted but not corrected). They take 60% longer in sloped (215 vs 132 steps). In sloped_curved, at most 24% exit
  within 300 steps. With vertical movement, bats follow the ramp without being told to:
  their mean flight-path angle (+3.3° and +2.9°) is close to the ramp angle (3.7° and
  3.3°).
* **The route prior adds nothing measurable.** `v1_fc1_rp` and `v1_fc1` are within
  each other's range on every measure in both sloped arenas. The acoustic floor/ceiling
  cue alone is enough to climb.
* **The slope costs nothing for vertical bats.** Without a ramp (`sloped_flat`)
  vertical movement costs a few steps (132 vs 124). With a ramp, the vertical swarm
  takes the same 132 steps in sloped. The flat-arena slowdown and the slope advantage
  are therefore the same mechanism seen from two sides: vertical freedom costs a little
  time where height doesn't matter, and is essential where it does.

### Field plausibility (ranges, not targets)

Per-bat measures, median over the 24 `v1_fc1` / `v1_fc1_rp` runs [lowest, highest run]:

| | model | Kloepper et al. 2025 |
|---|---|---|
| max speed (m/s) | 9.0 | 11.1–22.8 (model capped at 9) |
| average speed (m/s) | 8.6 [7.3, 9.0] | 10.7–19.6 |
| max g | 3.06 [3.05, 3.06] | 2.6–9.2 (model capped by A_TOTAL = 30 m/s²) |
| straightness | 0.84 [0.65, 0.96] | 0.43–1.00 (mean 0.90) |
| average curvature (1/m) | 0.40 [0.22, 0.52] | mean 0.11 |
| max curvature (1/m) | 3.3 [0.37, 5.4] | 0.08–0.55 |
| mean flight-path angle (deg) | +0.7 [−0.7, +3.6] | −58 … −9 (dives) |
| \|γ\| 95th percentile (deg) | 29 [25, 32] | – |
| \|v_z\| 95th percentile (m/s) | 3.5 [3.0, 3.8] | – |
| Brasar: steps passing acc/turn/displacement | 99.7% [99.4, 99.9] | (filter limits) |

Accelerations reach the 30 m/s² budget (95th percentile 29.8 m/s²) but stay at or below
it. Curvature is higher than Kloepper's because the model always turns at its 2 g limit.
The large max curvatures are the 1 m/s steps right after a crossing: a 2 g turn at 1 m/s
has a radius of 5 cm. Arenas with few crossings (sloped, sloped_flat) have a max
curvature of 0.37 1/m, inside Kloepper's range. Mean flight-path angles are near level
in the flat arenas and follow the ramp in the sloped ones, unlike Kloepper's dives.
This is expected for corridor flight rather than a dive into a roost.

### Runtime

Seconds per bat-step on this laptop, plugged in, performance mode, 4 runs in parallel:
original model 0.9, floor/ceiling echoes only 0.7–1.1, vertical 1.2–2.1 (more in the
longer arenas, because of the extra up/down cochlear runs). One run takes 35 min to
3 h.
