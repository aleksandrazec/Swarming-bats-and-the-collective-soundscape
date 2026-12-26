# Additional arenas

Extension "additional arenas" (report section 2.3.2). Two new files, nothing
existing is modified:

| File | Role |
|---|---|
| `library/ExtraArenas.py` | builds the arenas as shapely geometry; same dict as `ReadArena.read_arena()` |
| `SCRIPT_Arenas.py` | runs experiments in them; mirrors `SCRIPT_Replicate_Paper.py` and imports its metric code |

Run everything from `code/`.

## Quick start

```bash
python library/ExtraArenas.py              # build + check every arena, plots in output/arena_<name>.png
python SCRIPT_Arenas.py --dry-run          # run plan + geometry next to 'branched'
python SCRIPT_Arenas.py --smoke-test       # 5 bats, 5 steps per arena, nothing saved
python SCRIPT_Arenas.py --workers 6        # 6 arenas x 15 replications, 25 bats (resumes if interrupted)
python SCRIPT_Arenas.py --summarize        # median [min, max] next to branched/curved/widened
```

Other flags: `--arenas NAME ...` (subset; also `sloped_flat`, a flat control),
`--no-others` (also run the `no_others` condition), `--run-until-all` (see below),
`--replications`, `--max-steps`, `--overwrite`.

The baselines stay with `python SCRIPT_Replicate_Paper.py`.

## Arenas

All start at the west end. Bats initially fly in +x because `Swarm` draws the heading from
[-10°, 10°]. Every arena except `roost` has a 12.2 m² start disc (the same start surface as the originals,
so the starting density is the same), wall reflectors every 0.1045 m (the same density as
branched) with z uniform in [-1, 1] m, and 5 m corridors unless stated otherwise.

| Name | Group | Layout (defaults, all parameters of the builder) |
|---|---|---|
| `sloped` | A1 | straight 45 m corridor, exit floor `height_difference`=2.5 m above the entrance |
| `sloped_curved` | A1 | the same with a 10 m bend |
| `urban_canyon` | A2a | 5 m main street, 3 m side streets every 9 m (6 m buildings), 5 m deep, on both sides (four-way intersections) |
| `urban_pillars` | A2b | 7 m street, 1 × 1 m pillars every 4 m, staggered ±1.25 m |
| `urban_blocks` | A2b | 13 m street, 6 × 4 m building blocks with 3 m gaps, 4.5 m passages on both sides |
| `roost` | A3 | Mazar & Yovel (2025) L-shaped corridor, 14.5 × 2.5 m, right-angle turn 5.5 m before the exit, 1.25 m obstacle 2.25 m before the opening; 2 × 1.5 m start area instead of the start disc (see below) |
| `widened_up`, `widened_down` | A4 | original `widened` floor plan, exit 2.5 m higher / lower |
| `curved_up`, `curved_down` | A4 | original `curved` floor plan, exit 2.5 m higher / lower |
| `branched_up`, `branched_down` | A4 | original `branched` floor plan, both exits 2.5 m higher / lower |
| `branched_updown` | A4 | original `branched` floor plan, left exit 2.5 m higher, right exit 2.5 m lower; the ramps start after the split, so they are steeper |
| `sloped_flat` | control | `sloped` with `height_difference=0` (not run by default) |

The A4 arenas are for the combined model (`SCRIPT_Final.py`) and are not in the default set of
`SCRIPT_Arenas.py`, whose bats keep a fixed height. Their walls, start, exits and centre points
have exactly the x and y of the original arena; only the height is added. `python library/ExtraArenas.py`
checks this, the exit heights and that the floor has no steps.

Override any parameter: `ExtraArenas.build_arena('sloped', height_difference=3.0)`,
`build_arena('urban_canyon', street_width=6, gap_width=4)`, etc. To run such a variant
through the driver, add it to `ExtraArenas.ARENAS` under a new name. Seeds and result files
are keyed by name.

### Mazar & Yovel (2025) roost

Constants at the top of `library/ExtraArenas.py`. "Theirs" values come from the Methods of
Mazar & Yovel (2025, eLife 14:RP105571); "ours" values are not given in their text and were
chosen here.

| Constant | Value | Source | Meaning |
|---|---|---|---|
| `MY_CORRIDOR_LENGTH` | 14.5 m | theirs | corridor length along the centre line |
| `MY_CORRIDOR_WIDTH` | 2.5 m | theirs | corridor width |
| `MY_TURN_BEFORE_EXIT` | 5.5 m | theirs | right-angle turn this far before the opening |
| `MY_TURN` | `'left'` | ours | turn direction (`'left'` or `'right'`, not stated) |
| `MY_OBSTACLE_WIDTH` | 1.25 m | theirs | obstacle extent across the corridor |
| `MY_OBSTACLE_DISTANCE` | 2.25 m | theirs | obstacle distance in front of the opening |
| `MY_OBSTACLE_DEPTH` | 0.25 m | ours | obstacle extent along the corridor |
| `MY_OBSTACLE_SIDE` | `'centre'` | ours | `'centre'` (free-standing, two gaps) or `'left'` / `'right'` (attached to a wall, one gap); check their Fig. 1A |
| `MY_START_LENGTH` | 2.0 m | theirs | start area along the corridor |
| `MY_START_WIDTH` | 1.5 m | theirs | start area across the corridor |
| `MY_EXIT_DEPTH` | 1.0 m | ours | short passage behind the opening that holds the exit zone |
| `MY_CORNER_INSIDE` | 0.25 m | ours | corner rounding; must stay below half the narrowest gap |
| `MY_CORNER_BUILDING` | 0.1 m | ours | rounding of the obstacle corners |

The first leg runs along +x from the start area (bats start heading +x), then the corridor
turns 90° and runs `MY_TURN_BEFORE_EXIT` m to the opening; the whole corridor end is the
exit. Unlike the other arenas the roost starts bats in its 2 × 1.5 m (3 m²) start area, not
in a 12.2 m² disc, so the starting density is higher. A bat has exited once it is through
the opening: the exit zone starts 0.2 m behind the opening, and Swarm removes bats within
0.15 m of it. Only their arena and measures are taken over, not their navigation strategy.

## Measures

`SCRIPT_Arenas.py` reports everything `SCRIPT_Replicate_Paper.compute_metrics` does, with
identical definitions: first 50 steps trimmed, collision events = crossings < 5 steps apart,
`*_all` / `*_after50`, % of steps within 13 cm, nearest-neighbour modes. It adds:

* `exit_prob`: fraction of the bats that reached the exit
* `exit_steps_median`, `_q25`, `_q75`, `_iqr`: per-agent steps to exit, over the bats that exited
* `half_exit_step`: step at which more than half had exited (the baseline "steps" measure, under any stop rule)
* `pct_wall13_xy`, `wall_dist_mode_xy`: wall distance in the horizontal plane (see the sloped limitation below)
* `max_consecutive_crossings`: the longest streak of consecutive wall crossings by one bat; ≥ 3 would mean a bat is stuck snapping back and forth

**Stop rule.** By default a run stops once more than half the bats exited, as in the
baselines, so the numbers are comparable but `exit_prob` is capped near 0.5. With
`--run-until-all` a run continues until all bats exited or `--max-steps`. These runs go to
separate `*_untilall_*` files and have their own `stop_rule` column. The acoustic model
needs at least two active bats, so the run also ends when one bat is left, and
`exit_prob` ≤ 24/25. Seeds are shared, so these runs are identical to the default ones up
to the point where those stop.

**Output.** `results/arenas/arena_<condition>_<arena>[_untilall]_<rep>.pck`,
`results/arenas/arenas_summary.csv` and `tables/arenas_comparison.csv`.
`baseline_summary.csv` is only read, never written. It is looked for in `results/` and in
the repository root.

## Geometry details

* Polygons are built directly in metres (`Polygon(exterior, holes=[...])`), so
  `ReadArena.check_within()` handles obstacles correctly. `sorted_edge_points` is the outer
  wall only, which is what `Utils.plot_swarm` draws. Obstacle outlines are in
  `arena['obstacle_rings']`.
* **Corners are rounded** (inside corners 0.6 m, building corners 0.4 m). After a wall
  crossing, `Swarm` snaps the bat onto the nearest wall point and aims it at the centre
  point nearest its *outside* position, at 1 m/s, where it turns about 45° per step. At sharp
  90° corners that aim runs along the corner bisector, about 45° off the wall, and the bat
  can cross again. The original corridors avoid this with round caps.
* **Centre points** are the skeleton of the free space (as in ReadArena), a ring 2.4 m
  inside the walls (the originals' half-width) and, where the skeleton gives bad headings
  (urban, roost), a curve 0.5 m inside every wall. On a straight wall every option gives the
  same heading, perpendicular to the wall. `check_recovery()` simulates crossings up to the
  maximum step (0.36 m) at every wall point and requires a heading within 40° of the wall
  normal along a line through free space. All arenas pass. `python library/ExtraArenas.py`
  prints the count.

## Limitations

* **Sloped arenas (A1) are only partly meaningful until vertical movement exists.** Bats
  keep the fixed height drawn by `Swarm` (-0.5 to 0.5 m). The floor profile only raises the
  wall reflectors (and the stored exit height), so towards the exit the walls are acoustically
  above the bats. Swarm's 3D `closest_wall`, and with it `pct_wall13` and `wall_dist_mode`,
  then mixes in that height offset; use the `*_xy` versions for the geometry. The exit test
  is horizontal. The profile is stored for the vertical-movement extension:
  `arena['floor_height'](x, y)`, `arena['height_difference']`, `arena['floor_height_samples']`
  (x, y, h along the corridor).
* `Swarm.get_closest_point` writes `point[2] = 0` into a numpy view. During a run this
  overwrites z in `end_region` and `center_points` for the points it looks up, and a wall
  crossing sets the snapped reflector's z to the bat's height. This is existing behaviour
  (Swarm.py is unchanged) and also happens in the original arenas. Take heights from
  `floor_height`, not from `end_region[:, 2]` after a run.
* Reflector z spans [-1, 1] m above the local floor in every arena, including the urban
  ones, so wall loudness stays comparable. Real buildings are taller.
