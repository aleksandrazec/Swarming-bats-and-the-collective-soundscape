"""
Metrics and calibration helpers for the cohesion extension (see COHESION.md).

Works on the result dictionaries written by SCRIPT_Replicate_Paper.run_one
(results/base_*.pck = original rule, results/coh-*.pck = cohesion runs).
Uses numpy / pandas / scipy only; it does not import the simulator.

  per run      run_metrics: spacing, near-touches, wall hits, exit time, zone shares,
               open-arena group measures
  across runs  summarize (per setting), paired_differences (setting minus original, same seed)
  calibration  level_distance_pairs, fit_log_distance, propose_edges
"""
import math

import numpy
import pandas
from scipy.stats import gaussian_kde

TRIM = 50              # first steps not counted (PaperSettings.throw_away_steps)
PROXIMITY = 0.13       # m, the paper's "within 13 cm" (PaperSettings.wingspan)
KDE_BW = 0.06          # PaperSettings.bw
STEP_SECONDS = 1 / 25
EVENT_SEPARATION = 5   # steps, as Utils.count_hits
NAN = float('nan')
ZONE_NAMES = ('guard', 'quiet', 'comfortable', 'loud')

# Real-bat targets (Weesner et al. 2023, as reanalysed in Vanderelst & Peremans 2025)
TARGET_NN_MODE = 0.47
TARGET_NN_MEAN = 0.69


# ---------------------------------------------------------------------------
# small helpers (same definitions as SCRIPT_Replicate_Paper)
# ---------------------------------------------------------------------------
def kde_mode(values, low=0.0, high=3.0, bw=KDE_BW):
    values = numpy.asarray(values, dtype=float)
    values = values[numpy.isfinite(values)]
    values = values[(values >= low) & (values <= high)]
    if len(values) < 10 or numpy.ptp(values) == 0:
        return NAN
    kde = gaussian_kde(values, bw_method=bw)
    grid = numpy.linspace(low, high, 600)
    return float(grid[numpy.argmax(kde(grid))])


def count_events(steps, separation=EVENT_SEPARATION):
    steps = numpy.sort(numpy.asarray(steps, dtype=float))
    if len(steps) == 0:
        return 0
    return int(1 + numpy.sum(numpy.diff(steps) >= separation))


def nearest_neighbour(points):
    if len(points) < 2:
        return numpy.array([])
    diff = points[:, None, :] - points[None, :, :]
    dist = numpy.sqrt((diff ** 2).sum(axis=-1))
    numpy.fill_diagonal(dist, numpy.inf)
    return dist.min(axis=1)


def _q(values, q):
    values = numpy.asarray(values, dtype=float)
    values = values[numpy.isfinite(values)]
    return float(numpy.quantile(values, q)) if len(values) else NAN


def bat_log(result):
    """Per bat and step log of a run (pandas DataFrame)."""
    return result['swarm'].export_bat_data()


def run_identity(result, file_name=''):
    swarm = result['swarm']
    tag = result.get('cohesion', getattr(swarm, 'cohesion_tag', '')) or 'none'
    return {
        'file': file_name,
        'arena': result.get('arena_name'),
        'condition': result.get('condition', getattr(swarm, 'condition', None)),
        'cohesion': tag,
        'number_of_bats': result.get('number_of_bats'),
        'replication': result.get('replication'),
        'seed': result.get('seed', NAN),
    }


# ---------------------------------------------------------------------------
# per-run metrics
# ---------------------------------------------------------------------------
def run_metrics(result, trim=TRIM):
    """All per-run numbers for one result dictionary."""
    swarm = result['swarm']
    m = {}
    steps_run = swarm.simulation_step_nr
    m['steps_run'] = steps_run
    m['exit_time_s'] = steps_run * STEP_SECONDS
    m['reached_exit'] = bool(result.get('reached_exit', NAN))
    m['exited_bats'] = len(swarm.inactive_bats)

    # wall collisions: rows of outside_positions are [bat id, step, x, y]
    outside = numpy.array(swarm.outside_positions, dtype=float).reshape(-1, 4)
    col_steps = outside[:, 1]
    m['wall_crossings_all'] = len(col_steps)
    m['collision_events_all'] = count_events(col_steps)
    m['collision_events_after50'] = count_events(col_steps[col_steps >= trim])

    # nearest neighbour from the per-step positions stored by run_one
    nn = [r[1] for r in result.get('nn_records', []) if r[0] >= trim and len(r[1])]
    nn = numpy.concatenate(nn) if nn else numpy.array([])
    m['nn_mode_3d'] = kde_mode(nn)
    m['nn_mean_3d'] = float(nn.mean()) if len(nn) else NAN
    m['nn_median_3d'] = float(numpy.median(nn)) if len(nn) else NAN
    m['nn_p05_3d'] = _q(nn, 0.05)
    m['pct_nn13'] = float((nn < PROXIMITY).mean() * 100) if len(nn) else NAN

    data_all = bat_log(result)
    data = data_all[data_all['simulation_step'] >= trim]
    if len(data):
        m['pct_agent13'] = float((data['closest_echo'] < PROXIMITY).mean() * 100)
        m['pct_wall13'] = float((data['closest_wall'] < PROXIMITY).mean() * 100)
        wall = data['closest_wall'].values
        m['wall_dist_mode'] = kde_mode(wall)
        for name, q in (('q05', 0.05), ('q25', 0.25), ('q50', 0.5)):
            m['wall_dist_' + name] = _q(wall, q)
        level = data['max_integrated'].values
        for name, q in (('q25', 0.25), ('q50', 0.5), ('q75', 0.75), ('q95', 0.95)):
            m['level_' + name] = _q(level, q)
    else:
        for key in ('pct_agent13', 'pct_wall13', 'wall_dist_mode', 'wall_dist_q05', 'wall_dist_q25',
                    'wall_dist_q50', 'level_q25', 'level_q50', 'level_q75', 'level_q95'):
            m[key] = NAN

    # controller behaviour (only for runs with the controller)
    if 'coh_zone' in data.columns and len(data):
        shares = data['coh_zone'].value_counts(normalize=True)
        for zone in ZONE_NAMES:
            m['frac_zone_' + zone] = float(shares.get(zone, 0.0))
        m['mean_abs_u'] = float(data['coh_u'].abs().mean())
        m['frac_toward'] = float((data['coh_g'] < 0).mean())
    else:
        for zone in ZONE_NAMES:
            m['frac_zone_' + zone] = NAN
        m['mean_abs_u'] = NAN
        m['frac_toward'] = NAN

    if result.get('arena_name') == 'open':
        m.update(open_arena_metrics(result))
    return m


def positions_per_step(log):
    """dict step -> (n, 3) array of positions logged at that step (after the move)."""
    out = {}
    for step, group in log.groupby('simulation_step'):
        out[int(step)] = group[['x', 'y', 'z']].to_numpy(dtype=float)
    return out


def open_arena_metrics(result, outside_share=0.9, lost_distance=2.0):
    """Does the group stay together after leaving the corridor of the open arena?
    Exit line = largest x of the corridor walls. The post-exit window starts at the first
    step in which at least `outside_share` of the bats are past it and runs to the end of
    the run (bats that later drift back behind the line still count). Compares the first
    and last third of that window. Groups at the last step: bats linked by chains of
    neighbours closer than `lost_distance`."""
    exit_x = float(numpy.max(result['arena']['edge_points'][:, 0]))
    per_step = positions_per_step(bat_log(result))
    rows = []
    first_exit = None
    for step in sorted(per_step):
        pos = per_step[step]
        if len(pos) < 2:
            continue
        if first_exit is None and (pos[:, 0] > exit_x).mean() >= outside_share:
            first_exit = step
        if first_exit is None:
            continue
        nn = nearest_neighbour(pos)
        centred = pos[:, :2] - pos[:, :2].mean(axis=0)
        rows.append((step, numpy.median(nn), math.sqrt((centred ** 2).sum(axis=1).mean()),
                     float((nn > lost_distance).mean())))
    m = {'open_exit_x': exit_x, 'open_post_exit_steps': len(rows)}
    keys = ('open_nn_median_early', 'open_nn_median_late', 'open_rg_early', 'open_rg_late',
            'open_rg_growth', 'open_frac_isolated_late', 'open_first_exit_step',
            'open_groups_last', 'open_largest_group_frac_last')
    m.update(dict.fromkeys(keys, NAN))
    if len(rows) >= 3:
        rows = numpy.array(rows)
        third = max(1, len(rows) // 3)
        early, late = rows[:third], rows[-third:]
        m['open_first_exit_step'] = float(first_exit)
        m['open_nn_median_early'] = float(numpy.median(early[:, 1]))
        m['open_nn_median_late'] = float(numpy.median(late[:, 1]))
        m['open_rg_early'] = float(numpy.median(early[:, 2]))
        m['open_rg_late'] = float(numpy.median(late[:, 2]))
        m['open_rg_growth'] = m['open_rg_late'] / m['open_rg_early']
        m['open_frac_isolated_late'] = float(late[-1, 3])
        sizes = group_sizes(per_step[int(rows[-1, 0])], lost_distance)
        m['open_groups_last'] = float(len(sizes))
        m['open_largest_group_frac_last'] = float(max(sizes) / sum(sizes))
    return m


def group_sizes(points, link_distance=2.0):
    """Sizes of the groups formed by linking bats closer than link_distance (single linkage)."""
    from scipy.sparse.csgraph import connected_components
    diff = points[:, None, :] - points[None, :, :]
    adjacency = numpy.sqrt((diff ** 2).sum(axis=-1)) < link_distance
    n, labels = connected_components(adjacency, directed=False)
    return sorted(numpy.bincount(labels).tolist(), reverse=True)


def open_arena_timeseries(result):
    """Per step: share of bats past the exit, NN median, radius of gyration (for plots)."""
    exit_x = float(numpy.max(result['arena']['edge_points'][:, 0]))
    per_step = positions_per_step(bat_log(result))
    rows = []
    for step in sorted(per_step):
        pos = per_step[step]
        if len(pos) < 2:
            continue
        centred = pos[:, :2] - pos[:, :2].mean(axis=0)
        rows.append({'step': step, 'share_out': float((pos[:, 0] > exit_x).mean()),
                     'nn_median': float(numpy.median(nearest_neighbour(pos))),
                     'rg': math.sqrt((centred ** 2).sum(axis=1).mean())})
    return pandas.DataFrame(rows)


# ---------------------------------------------------------------------------
# summaries
# ---------------------------------------------------------------------------
SUMMARY_METRICS = ['nn_mode_3d', 'nn_mean_3d', 'nn_median_3d', 'nn_p05_3d', 'pct_nn13', 'pct_agent13',
                   'collision_events_all', 'collision_events_after50', 'wall_crossings_all',
                   'pct_wall13', 'wall_dist_mode', 'wall_dist_q05', 'wall_dist_q25', 'wall_dist_q50',
                   'steps_run', 'exit_time_s', 'level_q50', 'frac_zone_guard', 'frac_zone_quiet',
                   'frac_zone_comfortable', 'frac_zone_loud', 'mean_abs_u', 'frac_toward',
                   'open_nn_median_early', 'open_nn_median_late', 'open_rg_growth',
                   'open_frac_isolated_late', 'open_groups_last', 'open_largest_group_frac_last']
GROUP_KEYS = ['arena', 'condition', 'number_of_bats', 'cohesion']


def summarize(per_run):
    """Median, min, max, mean, sd and n per (arena, condition, bats, cohesion)."""
    rows = []
    for key, group in per_run.groupby(GROUP_KEYS, dropna=False):
        row = dict(zip(GROUP_KEYS, key))
        row['runs'] = len(group)
        for metric in SUMMARY_METRICS:
            if metric not in group.columns:
                continue
            values = pandas.to_numeric(group[metric], errors='coerce').dropna()
            if values.empty:
                continue
            row[metric + '_median'] = values.median()
            row[metric + '_min'] = values.min()
            row[metric + '_max'] = values.max()
            row[metric + '_mean'] = values.mean()
            row[metric + '_sd'] = values.std(ddof=1) if len(values) > 1 else NAN
        rows.append(row)
    return pandas.DataFrame(rows)


def paired_differences(per_run, reference='none', metrics=('nn_mode_3d', 'nn_mean_3d', 'nn_median_3d',
                                                           'pct_agent13', 'collision_events_all',
                                                           'exit_time_s', 'pct_wall13')):
    """Each cohesion setting minus the reference (default: original steering), matched on
    arena, condition, bats and replication (same seed). Median and range of the differences."""
    keys = ['arena', 'condition', 'number_of_bats', 'replication']
    ref = per_run[per_run['cohesion'] == reference]
    rows = []
    for tag, group in per_run[per_run['cohesion'] != reference].groupby('cohesion'):
        merged = group.merge(ref, on=keys, suffixes=('', '_ref'))
        if merged.empty:
            continue
        for (arena, condition, bats), g in merged.groupby(['arena', 'condition', 'number_of_bats']):
            row = {'cohesion': tag, 'arena': arena, 'condition': condition, 'number_of_bats': bats,
                   'pairs': len(g)}
            for metric in metrics:
                if metric in g.columns and metric + '_ref' in g.columns:
                    d = (pandas.to_numeric(g[metric], errors='coerce')
                         - pandas.to_numeric(g[metric + '_ref'], errors='coerce')).dropna()
                    if len(d):
                        row['d_' + metric + '_median'] = d.median()
                        row['d_' + metric + '_min'] = d.min()
                        row['d_' + metric + '_max'] = d.max()
            rows.append(row)
    return pandas.DataFrame(rows)


# ---------------------------------------------------------------------------
# calibration: level vs distance
# ---------------------------------------------------------------------------
def level_distance_pairs(log, distance_column='closest_echo', wall_min=1.0, trim=0):
    """(distance, level, ild) per bat and step, after `trim` steps. With distance_column
    'closest_echo' only steps at least wall_min metres from a wall are kept."""
    data = log[log['simulation_step'] >= trim]
    if distance_column == 'closest_echo':
        data = data[data['closest_wall'] >= wall_min]
    d = data[distance_column].to_numpy(dtype=float)
    level = data['max_integrated'].to_numpy(dtype=float)
    ild = (data['right_integrated'] - data['left_integrated']).to_numpy(dtype=float)
    ok = numpy.isfinite(d) & numpy.isfinite(level) & (d > 0)
    return d[ok], level[ok], ild[ok]


def fit_log_distance(distance, level):
    """Robust fit level = a + b * ln(distance). Returns dict with a, b, r2, n and binned medians."""
    from scipy.optimize import least_squares
    x = numpy.log(distance)
    b0, a0 = numpy.polyfit(x, level, 1)
    fit = least_squares(lambda p: p[0] + p[1] * x - level, x0=[a0, b0], loss='soft_l1',
                        f_scale=max(1.0, numpy.std(level) * 0.5))
    a, b = fit.x
    pred = a + b * x
    ss_res = numpy.sum((level - pred) ** 2)
    ss_tot = numpy.sum((level - level.mean()) ** 2)
    edges = numpy.quantile(distance, numpy.linspace(0, 1, 11))
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (distance >= lo) & (distance <= hi)
        if sel.sum():
            bins.append((float(numpy.median(distance[sel])), float(numpy.median(level[sel])), int(sel.sum())))
    return {'a': float(a), 'b': float(b), 'r2': float(1 - ss_res / ss_tot) if ss_tot > 0 else NAN,
            'n': int(len(level)), 'd_p01': _q(distance, 0.01), 'd_p99': _q(distance, 0.99), 'bins': bins}


def level_at(fit, distance):
    """Level the fit predicts for a nearest-neighbour distance (m)."""
    return fit['a'] + fit['b'] * math.log(distance)


def distance_at(fit, level):
    """Nearest-neighbour distance (m) the fit predicts for a level."""
    return math.exp((level - fit['a']) / fit['b'])


def propose_edges(fit, centre=0.47, comfort_ratio=1.15, quiet_full_distance=0.75,
                  loud_full_distance=0.17):
    """Zone edges from distance anchors. The comfortable plateau runs from centre*ratio to
    centre/ratio (geometric centre = `centre`); loud is full at loud_full_distance; quiet is
    full beyond quiet_full_distance. Requires b < 0 (louder when closer)."""
    if not fit['b'] < 0:
        raise ValueError("level does not rise when neighbours get closer (b = %.3g)" % fit['b'])
    return {'quiet_full': level_at(fit, quiet_full_distance),
            'comfort_low': level_at(fit, centre * comfort_ratio),
            'comfort_high': level_at(fit, centre / comfort_ratio),
            'loud_full': level_at(fit, loud_full_distance)}
