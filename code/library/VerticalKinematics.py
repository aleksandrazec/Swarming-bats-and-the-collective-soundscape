"""
VerticalKinematics.py - trajectory metrics of simulated bats, defined like the two
field sources used for the vertical-movement extension, so the numbers can be put
side by side (as PLAUSIBILITY RANGES, not targets).

    python library/VerticalKinematics.py     # self-test on synthetic tracks

Kloepper et al. 2025, iScience 28:114099 (T. brasiliensis, single bats diving
into a canyon roost in open air; spline-smoothed 50 fps video). Per bat:
    max / min / average 3D speed (m/s), max g-force (|a| / 9.81), straightness
    index (start-end distance / path length), average and max curvature (1/m),
    average pitch (flight-path) angle relative to the horizon (deg).
Brasar 2026, Lund MSc thesis LUTFMA-3629-2026 (Myotis in a 5 x 3 x 1.6 m chamber).
His tracker accepts a point only if <= 25 ms after the previous one, <= 1 m away,
speed <= 7 m/s, acceleration <= 30 m/s^2 and turn angle <= 50 deg. These are
expert-judged FILTER THRESHOLDS, not measured distributions. Per step we report
speed, acceleration, the turn angle between successive displacement vectors (also
scaled to a 25 ms interval) and the share of steps that would pass his criteria;
the 7 m/s speed criterion is reported separately because the model's maximum
speed is 9 m/s by design.

SMOOTHING (identical for all conditions)
    The simulation logs one position per call (25 Hz). Positions are smoothed
    with a Savitzky-Golay filter (window SMOOTH_WINDOW = 5 samples = 0.2 s,
    polynomial order SMOOTH_ORDER = 3), and velocity and acceleration are the
    analytic first and second derivatives of the same local polynomials. This is
    a local-polynomial (spline-like) smoother in the spirit of Kloepper's spline
    smoothing; it leaves constant-speed straight flight and arcs of constant
    curvature essentially unchanged (see self_test). Tracks are cut into
    free-flight segments at every wall, floor or ceiling crossing (the model
    snaps the bat back, which is not flight), and derivatives are only taken
    within segments of at least SMOOTH_WINDOW samples, and only at samples with a
    full centred window (the first and last SMOOTH_WINDOW // 2 samples of a
    segment are dropped: the polynomial fit at the edges amplified the model's
    alternating 2 g turns to ~5 g).
"""
import os
import sys

if __name__ == "__main__" and __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy
from scipy.signal import savgol_filter

GRAVITY = 9.81
DT = 1 / 25                 # s, Swarm.pulse_interval
SMOOTH_WINDOW = 5           # samples (0.2 s)
SMOOTH_ORDER = 3
NEAR_SURFACE = 0.13         # m, PaperSettings.wingspan ("within 13 cm")

# Brasar 2026 tracker thresholds (filter limits, not measurements)
BRASAR = {'dt_max': 0.025, 'distance_max': 1.0, 'speed_max': 7.0, 'acc_max': 30.0,
          'turn_max_deg': 50.0}

# Kloepper et al. 2025, per-bat ranges (min, max) and means, 26 diving T. brasiliensis
KLOEPPER = {
    'max_speed': (11.1, 22.8, 18.1),
    'avg_speed': (10.7, 19.6, 16.5),
    'max_g': (2.6, 9.2, 6.1),
    'mean_pitch': (-58.4, -9.0, -36.8),
    'straightness': (0.43, 1.00, 0.90),
    'avg_curvature': (numpy.nan, numpy.nan, 0.11),   # only the mean is reported
    'max_curvature': (0.08, 0.55, numpy.nan),
}


def smooth_derivatives(positions, dt=DT, window=SMOOTH_WINDOW, order=SMOOTH_ORDER):
    """Smoothed positions, velocity and acceleration (N x 3 each) of one segment."""
    positions = numpy.asarray(positions, dtype=float)
    if len(positions) < window:
        raise ValueError("segment shorter than the smoothing window")
    p = savgol_filter(positions, window, order, axis=0)
    v = savgol_filter(positions, window, order, deriv=1, delta=dt, axis=0)
    a = savgol_filter(positions, window, order, deriv=2, delta=dt, axis=0)
    return p, v, a


def segments(breaks):
    """Index ranges [start, stop) of free-flight segments. breaks[i] True means
    sample i was put back by a crossing correction: it starts a new segment."""
    breaks = numpy.asarray(breaks, dtype=bool)
    starts = [0] + list(numpy.where(breaks)[0])
    stops = starts[1:] + [len(breaks)]
    return [(a, b) for a, b in zip(starts, stops) if b > a]


def segment_kinematics(positions, breaks=None, dt=DT, window=SMOOTH_WINDOW):
    """Per-sample quantities over all free-flight segments of one track."""
    positions = numpy.asarray(positions, dtype=float)
    if breaks is None:
        breaks = numpy.zeros(len(positions), dtype=bool)
    out = {k: [] for k in ('speed', 'acc', 'curvature', 'gamma', 'vz', 'turn', 'displacement')}
    for start, stop in segments(breaks):
        if stop - start < window:
            continue
        p, v, a = smooth_derivatives(positions[start:stop], dt, window)
        # only samples with a full centred window: the polynomial fit at the segment
        # ends ('interp' edges) amplifies the model's alternating turns several-fold
        half = window // 2
        p, v, a = p[half:len(p) - half], v[half:len(v) - half], a[half:len(a) - half]
        if len(p) < 1:
            continue
        speed = numpy.linalg.norm(v, axis=1)
        acc = numpy.linalg.norm(a, axis=1)
        cross = numpy.linalg.norm(numpy.cross(v, a), axis=1)
        with numpy.errstate(divide='ignore', invalid='ignore'):
            curvature = numpy.where(speed > 1e-9, cross / speed ** 3, numpy.nan)
        gamma = numpy.degrees(numpy.arctan2(v[:, 2], numpy.hypot(v[:, 0], v[:, 1])))
        d = numpy.diff(p, axis=0)
        length = numpy.linalg.norm(d, axis=1)
        cos = (d[1:] * d[:-1]).sum(axis=1) / numpy.maximum(length[1:] * length[:-1], 1e-12)
        turn = numpy.degrees(numpy.arccos(numpy.clip(cos, -1, 1)))
        out['speed'].append(speed)
        out['acc'].append(acc)
        out['curvature'].append(curvature)
        out['gamma'].append(gamma)
        out['vz'].append(v[:, 2])
        out['turn'].append(turn)
        out['displacement'].append(length)
    return {k: (numpy.concatenate(v) if v else numpy.zeros(0)) for k, v in out.items()}


def straightness(positions):
    positions = numpy.asarray(positions, dtype=float)
    if len(positions) < 2:
        return numpy.nan
    path = numpy.linalg.norm(numpy.diff(positions, axis=0), axis=1).sum()
    return float(numpy.linalg.norm(positions[-1] - positions[0]) / path) if path > 0 else numpy.nan


def per_bat_kloepper(positions, breaks=None, dt=DT):
    """Kloepper-style per-bat numbers for one track (whole track for straightness,
    free-flight segments for derivatives)."""
    k = segment_kinematics(positions, breaks, dt)
    nan = numpy.nan
    result = dict.fromkeys(['max_speed', 'min_speed', 'avg_speed', 'max_g', 'straightness',
                            'avg_curvature', 'max_curvature', 'mean_pitch', 'mean_abs_pitch'], nan)
    result['straightness'] = straightness(positions)
    if len(k['speed']):
        result.update(max_speed=float(k['speed'].max()), min_speed=float(k['speed'].min()),
                      avg_speed=float(k['speed'].mean()),
                      max_g=float(k['acc'].max() / GRAVITY),
                      avg_curvature=float(numpy.nanmean(k['curvature'])),
                      max_curvature=float(numpy.nanmax(k['curvature'])),
                      mean_pitch=float(k['gamma'].mean()),
                      mean_abs_pitch=float(numpy.abs(k['gamma']).mean()))
    return result


def brasar_steps(kin, dt=DT):
    """Per-step Brasar criteria from segment_kinematics output. Turn angles and
    displacements are between successive 40 ms samples; turn angles are also scaled
    to a 25 ms interval (x 25/40, constant turn rate) to compare with his 50 deg."""
    scale = BRASAR['dt_max'] / dt
    turn25 = kin['turn'] * scale
    # align: turn has one value per interior sample of a segment; use acc/speed of all
    acc_ok = kin['acc'] <= BRASAR['acc_max']
    speed_ok = kin['speed'] <= BRASAR['speed_max']
    turn_ok = turn25 <= BRASAR['turn_max_deg']
    disp_ok = kin['displacement'] <= BRASAR['distance_max']
    n = min(len(acc_ok), len(turn_ok), len(disp_ok))
    return {'acc': kin['acc'], 'turn25': turn25, 'speed': kin['speed'],
            'frac_acc_ok': float(acc_ok.mean()) if len(acc_ok) else numpy.nan,
            'frac_turn_ok': float(turn_ok.mean()) if len(turn_ok) else numpy.nan,
            'frac_disp_ok': float(disp_ok.mean()) if len(disp_ok) else numpy.nan,
            'frac_speed7_ok': float(speed_ok.mean()) if len(speed_ok) else numpy.nan,
            # all three geometric criteria on the same samples (speed criterion apart)
            'frac_pass': float((acc_ok[:n] & turn_ok[:n] & disp_ok[:n]).mean()) if n else numpy.nan}


def height_metrics(z_rel, corridor_height, prefix='h_'):
    """Height relative to the local corridor mid height (z_rel) and to the floor."""
    z_rel = numpy.asarray(z_rel, dtype=float)
    z_rel = z_rel[numpy.isfinite(z_rel)]
    keys = ['mean', 'sd', 'q05', 'q25', 'q50', 'q75', 'q95', 'pct_near_surface',
            'pct_near_floor', 'pct_near_ceiling']
    m = {prefix + k: numpy.nan for k in keys}
    if not len(z_rel):
        return m
    above_floor = z_rel + corridor_height / 2
    below_ceiling = corridor_height / 2 - z_rel
    q = numpy.quantile(z_rel, [0.05, 0.25, 0.5, 0.75, 0.95])
    m.update({prefix + 'mean': float(z_rel.mean()), prefix + 'sd': float(z_rel.std(ddof=1)) if len(z_rel) > 1 else numpy.nan,
              prefix + 'q05': q[0], prefix + 'q25': q[1], prefix + 'q50': q[2], prefix + 'q75': q[3],
              prefix + 'q95': q[4],
              prefix + 'pct_near_floor': float((above_floor < NEAR_SURFACE).mean() * 100),
              prefix + 'pct_near_ceiling': float((below_ceiling < NEAR_SURFACE).mean() * 100),
              prefix + 'pct_near_surface': float(((above_floor < NEAR_SURFACE)
                                                  | (below_ceiling < NEAR_SURFACE)).mean() * 100)})
    return {k: float(v) for k, v in m.items()}


def _quantiles(values, prefix):
    values = numpy.asarray(values, dtype=float)
    values = values[numpy.isfinite(values)]
    if not len(values):
        return {prefix + 'median': numpy.nan, prefix + 'p95': numpy.nan, prefix + 'max': numpy.nan}
    return {prefix + 'median': float(numpy.median(values)),
            prefix + 'p95': float(numpy.quantile(values, 0.95)), prefix + 'max': float(values.max())}


KLOEPPER_KEYS = ['max_speed', 'min_speed', 'avg_speed', 'max_g', 'straightness',
                 'avg_curvature', 'max_curvature', 'mean_pitch', 'mean_abs_pitch']


def run_metrics(data, corridor_height, trim=50, min_samples=SMOOTH_WINDOW):
    """All section-4 metrics of one run: one row per bat and step, with a 'bat_id'
    column (see bat_data()); without it 'focus_bat' is used, which is only correct
    while no bat has exited. Per-bat (Kloepper) numbers use the whole track; per-step
    (Brasar) and height numbers skip the first `trim` steps like compute_metrics."""
    m = {}
    per_bat = []
    steps_all = []
    # 'focus_bat' in Swarm logs is the bat's list index at that step, which shifts when
    # bats exit; group by the real bat id ('bat_id', added by the caller) when present
    key = 'bat_id' if 'bat_id' in data.columns else 'focus_bat'
    for bat_id, track in data.groupby(key):
        track = track.sort_values('simulation_step')
        if len(track) < min_samples:
            continue
        positions = track[['x', 'y', 'z']].values.astype(float)
        breaks = numpy.zeros(len(track), dtype=bool)
        for column in ('corrected', 'floor_crossed', 'ceiling_crossed'):
            if column in track.columns:
                breaks |= track[column].fillna(False).astype(bool).values
        per_bat.append(per_bat_kloepper(positions, breaks))
        keep = track['simulation_step'].values >= trim
        if keep.sum() >= min_samples:
            # trimmed part, cut at the trim point (its first sample starts a segment)
            kin = segment_kinematics(positions[keep], breaks[keep])
            steps_all.append(kin)
    for key in KLOEPPER_KEYS:
        values = numpy.array([b[key] for b in per_bat], dtype=float)
        values = values[numpy.isfinite(values)]
        m['kl_%s_med' % key] = float(numpy.median(values)) if len(values) else numpy.nan
        m['kl_%s_min' % key] = float(values.min()) if len(values) else numpy.nan
        m['kl_%s_max' % key] = float(values.max()) if len(values) else numpy.nan
    if steps_all:
        kin = {k: numpy.concatenate([s[k] for s in steps_all]) for k in steps_all[0]}
    else:
        kin = {k: numpy.zeros(0) for k in ('speed', 'acc', 'curvature', 'gamma', 'vz', 'turn', 'displacement')}
    b = brasar_steps(kin)
    m.update({'br_frac_pass': b['frac_pass'], 'br_frac_acc_ok': b['frac_acc_ok'],
              'br_frac_turn_ok': b['frac_turn_ok'], 'br_frac_disp_ok': b['frac_disp_ok'],
              'br_frac_speed7_ok': b['frac_speed7_ok']})
    m.update(_quantiles(b['acc'], 'br_acc_'))
    m.update(_quantiles(b['turn25'], 'br_turn25_'))
    m.update(_quantiles(numpy.abs(kin['vz']), 'vz_abs_'))
    m.update(_quantiles(numpy.abs(kin['gamma']), 'gamma_abs_'))
    m['gamma_median'] = float(numpy.median(kin['gamma'])) if len(kin['gamma']) else numpy.nan
    trimmed = data[data['simulation_step'] >= trim]
    if 'z_rel' in trimmed.columns:
        m.update(height_metrics(trimmed['z_rel'].values, corridor_height))
    else:
        m.update(height_metrics(numpy.zeros(0), corridor_height))
    return m


def bat_data(swarm):
    """Per-step log of every bat (active and exited) with its real id in 'bat_id'.
    Swarm.export_bat_data() has only 'focus_bat', the list index at that step."""
    import pandas
    frames = [bat.logger.export().assign(bat_id=bat.id) for bat in swarm.all_bats]
    return pandas.concat(frames, ignore_index=True).sort_values(['bat_id', 'simulation_step'])


# --------------------------------------------------------------------------
# Self-test on synthetic tracks with known speed and curvature
# --------------------------------------------------------------------------
def _helix(speed, radius, climb_deg, n=150, dt=DT):
    """Constant-speed helix: horizontal circle of `radius`, flight-path angle climb_deg."""
    g = numpy.radians(climb_deg)
    vh = speed * numpy.cos(g)
    t = numpy.arange(n) * dt
    phi = vh * t / radius
    pos = numpy.column_stack((radius * numpy.sin(phi), radius * (1 - numpy.cos(phi)),
                              speed * numpy.sin(g) * t))
    # exact values for a helix: curvature = r_h / (r_h^2 + c^2) with c = pitch / (2 pi)
    c = speed * numpy.sin(g) * radius / vh
    curvature = radius / (radius ** 2 + c ** 2)
    return pos, curvature


def self_test(verbose=True):
    ok = True

    def check(name, value, expected, tol):
        nonlocal ok
        good = abs(value - expected) <= tol
        ok &= good
        if verbose:
            print("  %-44s %10.4f  expected %10.4f  %s" % (name, value, expected, "ok" if good else "FAIL"))

    # straight line, 9 m/s, 20 deg climb
    t = numpy.arange(100) * DT
    g = numpy.radians(20)
    line = numpy.column_stack((9 * numpy.cos(g) * t, 0 * t, 9 * numpy.sin(g) * t))
    k = per_bat_kloepper(line)
    if verbose: print("straight line, 9 m/s, climbing 20 deg:")
    check("max speed (m/s)", k['max_speed'], 9.0, 1e-6)
    check("avg speed (m/s)", k['avg_speed'], 9.0, 1e-6)
    check("max g", k['max_g'], 0.0, 1e-6)
    check("straightness", k['straightness'], 1.0, 1e-9)
    check("mean pitch (deg)", k['mean_pitch'], 20.0, 1e-6)
    check("max curvature (1/m)", k['max_curvature'], 0.0, 1e-6)

    # model-like horizontal turn: 9 m/s at 2 g -> radius 81 / 19.62 = 4.13 m
    radius = 9 ** 2 / (2 * GRAVITY)
    circle, curvature = _helix(9.0, radius, 0.0, n=60)
    k = per_bat_kloepper(circle)
    if verbose: print("level circle, 9 m/s, 2 g (r = %.2f m):" % radius)
    check("avg speed (m/s)", k['avg_speed'], 9.0, 0.05)
    check("max g", k['max_g'], 2.0, 0.05)
    check("avg curvature (1/m)", k['avg_curvature'], curvature, 0.005)
    check("mean pitch (deg)", k['mean_pitch'], 0.0, 1e-6)
    steps = brasar_steps(segment_kinematics(circle))
    turn = numpy.degrees(9 * DT / radius) * 25 / 40
    check("turn per 25 ms (deg)", float(numpy.median(steps['turn25'])), turn, 0.05)
    check("fraction passing Brasar (acc 19.6 < 30)", steps['frac_pass'], 1.0, 1e-9)

    # descending helix: 15 m/s, r = 8 m, -30 deg
    helix, curvature = _helix(15.0, 8.0, -30.0, n=120)
    k = per_bat_kloepper(helix)
    if verbose: print("descending helix, 15 m/s, r = 8 m, -30 deg:")
    check("avg speed (m/s)", k['avg_speed'], 15.0, 0.05)
    check("avg curvature (1/m)", k['avg_curvature'], curvature, 0.003)
    check("mean pitch (deg)", k['mean_pitch'], -30.0, 0.05)
    check("max g", k['max_g'], 15 ** 2 * curvature / GRAVITY, 0.05)

    # accelerating straight flight: 1 -> 9 m/s at 3 m/s^2 (the model's acceleration)
    a = 3.0
    t = numpy.arange(60) * DT
    x = 1.0 * t + 0.5 * a * t ** 2
    acc_line = numpy.column_stack((x, 0 * t, 0 * t))
    k = per_bat_kloepper(acc_line)
    if verbose: print("straight, accelerating at 3 m/s^2:")
    check("max g", k['max_g'], a / GRAVITY, 1e-3)
    check("min speed (m/s), first centred sample", k['min_speed'], 1.0 + a * 2 * DT, 1e-3)

    # the model's bang-bang turning: alternating +-2 g turns every step
    theta = 2 * GRAVITY / 9.0 * DT
    heading = numpy.cumsum(theta * numpy.where(numpy.arange(80) % 2 == 0, 1.0, -1.0))
    steps_xy = 9.0 * DT * numpy.column_stack((numpy.cos(heading), numpy.sin(heading), 0 * heading))
    zigzag = numpy.vstack((numpy.zeros(3), numpy.cumsum(steps_xy, axis=0)))
    k = per_bat_kloepper(zigzag)
    if verbose: print("zig-zag of alternating 2 g turns (raw 2nd difference = 2 g):")
    check("max g after smoothing (<= 2)", min(k['max_g'], 2.0), k['max_g'], 1e-9)

    # segment cut: a snap in the middle must not create a huge acceleration
    snapped = line.copy()
    snapped[50:] += numpy.array([0.0, -0.5, 0.0])
    breaks = numpy.zeros(len(snapped), dtype=bool)
    breaks[50] = True
    k = per_bat_kloepper(snapped, breaks)
    if verbose: print("straight line with a 0.5 m snap at sample 50 (segment break):")
    check("max g", k['max_g'], 0.0, 1e-6)

    # heights
    h = height_metrics(numpy.array([-0.95, -0.5, 0.0, 0.5, 0.9]), 2.0)
    if verbose: print("heights (H = 2 m):")
    check("% near floor/ceiling (< 13 cm)", h['h_pct_near_surface'], 40.0, 1e-9)
    if verbose: print("self-test %s" % ("PASSED" if ok else "FAILED"))
    return ok


if __name__ == "__main__":
    sys.exit(0 if self_test() else 1)
