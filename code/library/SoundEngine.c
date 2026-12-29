/*
SoundEngine.c - what one bat hears during one call, in C (see SOUNDSCAPE.md).

Compiled automatically by library/SoundEngine.py. It does the work of PulseGeneration.get_pulses,
Tadarida.pulses2cochlear and VerticalSwarm.add_vertical_columns / half_level for one bat and one step:

  1. make a list of all sounds that reach the bat: level in each ear, arrival time, from above or below
  2. turn the list into the signal of each ear (every sound becomes the compressed call at its arrival time)
  3. run the cochlear model (10 gammatone filters, half-wave rectification, power 0.4, 1 kHz low-pass)
  4. find the loudest moment and add up 1 ms around it: left, right, upper half, lower half

Sounds that the original masks at -1000 dB are left out (they are inaudible there).

With all switches in Options at 0 the engine is the authors' model with VerticalSwarm's floor and ceiling.
*/
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define NAZ 145
#define NEL 73
#define BANDS 10
#define LANES 16          /* bands padded to a full vector */
#define SEGMENTS 36
#define MAXN 6000         /* samples that can be processed */
#define DEG 57.29577951308232

enum { BODY = 0, WALL = 1, CALL = 2, BODY2 = 3, WALL2 = 4, SURF = 5, SURF2 = 6, TYPES = 7 };

typedef struct {
    double fs, sound_speed, emission_db, reference, alpha;
    double interval;          /* time between calls, s */
    double hearing;           /* part of the interval that is processed, s */
    double offset;            /* shift of every sound on the time axis, s (original: half a call) */
    double min_delay;         /* shortest random arrival time, s */
    double dead_zone;         /* deg; sounds this close to the bat's horizontal plane are neither up nor down */
    double corridor_height;   /* floor to ceiling, m */
    int32_t half_width;       /* samples on each side of the loudest moment */
    int32_t call_length;
    int32_t one_time_per_call;    /* changes the paper: all sounds caused by one call share its random time */
    int32_t no_self_echo;         /* changes the paper: a call does not echo from the body of its own caller */
    int32_t body2_equation4;      /* changes the code of the paper: distances of second-hand body echoes as in Eq 4 */
    int32_t slices;               /* floor and ceiling: 0 = points from outside (VerticalSwarm 'above'),
                                     1 = sliced like the paper's walls (VerticalSwarm 'slices') */
    int32_t has_floor, has_ceiling;
    int32_t vertical;             /* also compute the upper and lower half */
} Options;

typedef struct {              /* where there is a floor (bit 1) and a ceiling (bit 2) */
    const uint8_t *cell; int32_t nx, ny; double x0, y0, step; int32_t outside;
} Cover;
static inline int covered(const Cover *m, double x, double y, int side) {
    int i = (int)floor((x - m->x0) / m->step + 0.5), j = (int)floor((y - m->y0) / m->step + 0.5);
    int value = (i < 0 || j < 0 || i >= m->nx || j >= m->ny) ? m->outside : m->cell[(long)j * m->nx + i];
    return value & (side < 0 ? 1 : 2);
}

typedef struct {              /* tables that never change; set once by se_setup */
    float emission[NAZ][NEL], left[NAZ][NEL], right[NAZ][NEL];
    double coef_re[LANES], coef_im[LANES], factor[LANES];
    double lb[3], la[3];
    float *autocorrelation;   /* of the call, lags -(L-1) .. (L-1) */
} Tables;

static Tables T;

/* ---------------------------------------------------------------- random numbers (xoshiro256+) */
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline double rnd(uint64_t *s) {
    uint64_t result = s[0] + s[3], t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
    return (result >> 11) * (1.0 / 9007199254740992.0);
}
static inline double uniform(uint64_t *s, double a, double b) { return a + (b - a) * rnd(s); }

/* ---------------------------------------------------------------- directions */
static inline float lookup(float table[NAZ][NEL], double az, double el) {
    double a = (az + 180.0) / 2.5, e = (el + 90.0) / 2.5;
    int i = (int)a, j = (int)e;
    if (i < 0) i = 0; if (i > NAZ - 2) i = NAZ - 2;
    if (j < 0) j = 0; if (j > NEL - 2) j = NEL - 2;
    double u = a - i, v = e - j;
    return (float)((1 - u) * ((1 - v) * table[i][j] + v * table[i][j + 1])
                 + u * ((1 - v) * table[i + 1][j] + v * table[i + 1][j + 1]));
}

/* azimuth, elevation (deg) and distance of a world point in the frame of a bat; R = world to bat */
static inline void direction(const double *p, const double *R, const double *q, double *az, double *el, double *d) {
    double x = q[0] - p[0], y = q[1] - p[1], z = q[2] - p[2];
    double bx = R[0] * x + R[1] * y + R[2] * z, by = R[3] * x + R[4] * y + R[5] * z, bz = R[6] * x + R[7] * y + R[8] * z;
    double h = bx * bx + by * by;
    *az = atan2(by, bx) * DEG; *el = atan2(bz, sqrt(h)) * DEG; *d = sqrt(h + bz * bz);
}

/* ---------------------------------------------------------------- list of sounds */
typedef struct { float left, right; double delay; float el; int type; } Sound;
typedef struct { Sound *s; int n, cap; } List;

static void add(List *L, double left, double right, double delay, double el, int type) {
    if (L->n == L->cap) { L->cap = L->cap ? 2 * L->cap : 4096; L->s = realloc(L->s, L->cap * sizeof(Sound)); }
    Sound *q = &L->s[L->n++];
    q->left = (float)left; q->right = (float)right; q->delay = delay; q->el = (float)el; q->type = type;
}

/* height of the middle of the corridor and its slope, from a grid (bilinear); 0 without a grid */
typedef struct { const double *mid; int nx, ny; double x0, y0, step; } Ground;
static double middle(const Ground *g, double x, double y, double *gx, double *gy) {
    *gx = *gy = 0;
    if (!g->nx) return 0;
    double a = (x - g->x0) / g->step, b = (y - g->y0) / g->step;
    int i = (int)floor(a), j = (int)floor(b);
    if (i < 0) i = 0; if (i > g->nx - 2) i = g->nx - 2;
    if (j < 0) j = 0; if (j > g->ny - 2) j = g->ny - 2;
    double u = a - i, v = b - j;
    if (u < 0) u = 0; if (u > 1) u = 1; if (v < 0) v = 0; if (v > 1) v = 1;
    double z00 = g->mid[j * g->nx + i], z10 = g->mid[j * g->nx + i + 1];
    double z01 = g->mid[(j + 1) * g->nx + i], z11 = g->mid[(j + 1) * g->nx + i + 1];
    *gx = ((1 - v) * (z10 - z00) + v * (z11 - z01)) / g->step;
    *gy = ((1 - u) * (z01 - z00) + u * (z11 - z10)) / g->step;
    return (1 - u) * (1 - v) * z00 + u * (1 - v) * z10 + (1 - u) * v * z01 + u * v * z11;
}

/* foot of the perpendicular from p to the floor (side -1) or ceiling (+1); returns the distance */
static double foot(const Ground *g, const Options *o, const double *p, int side, double *f) {
    double gx, gy, z = middle(g, p[0], p[1], &gx, &gy) + side * o->corridor_height / 2;
    double n = 1 / (1 + gx * gx + gy * gy), dz = p[2] - z;
    f[0] = p[0] + gx * dz * n; f[1] = p[1] + gy * dz * n; f[2] = p[2] - dz * n;
    double d = fabs(dz) * sqrt(n);
    return d < 1e-3 ? 1e-3 : d;
}

/* ---------------------------------------------------------------- cochlear model */
/* mean output of the 10 channels for samples 0 .. n-1; sum of samples from .. n-1 if out is NULL */
static double cochlea(const float *signal, int n, float *out, int from) {
    float r1[LANES] = {0}, i1[LANES] = {0}, r2[LANES] = {0}, i2[LANES] = {0};
    float r3[LANES] = {0}, i3[LANES] = {0}, r4[LANES] = {0}, i4[LANES] = {0};
    float cr[LANES], ci[LANES], fa[LANES];
    double w1[LANES] = {0}, w2[LANES] = {0};
    for (int b = 0; b < LANES; b++) { cr[b] = (float)T.coef_re[b]; ci[b] = (float)T.coef_im[b]; fa[b] = (float)T.factor[b]; }
    const double b0 = T.lb[0], b1 = T.lb[1], b2 = T.lb[2], a1 = T.la[1], a2 = T.la[2];
    double total = 0;
    enum { BLOCK = 64 };
    float band[BLOCK][LANES];
    for (int start = 0; start < n; start += BLOCK) {
        int m = n - start < BLOCK ? n - start : BLOCK;
        for (int k = 0; k < m; k++) {
            float x = signal[start + k];
            #pragma GCC ivdep
            for (int b = 0; b < LANES; b++) {
                float a, c;
                a = fa[b] * x + cr[b] * r1[b] - ci[b] * i1[b]; c = cr[b] * i1[b] + ci[b] * r1[b]; r1[b] = a; i1[b] = c;
                a = r1[b] + cr[b] * r2[b] - ci[b] * i2[b]; c = i1[b] + cr[b] * i2[b] + ci[b] * r2[b]; r2[b] = a; i2[b] = c;
                a = r2[b] + cr[b] * r3[b] - ci[b] * i3[b]; c = i2[b] + cr[b] * i3[b] + ci[b] * r3[b]; r3[b] = a; i3[b] = c;
                a = r3[b] + cr[b] * r4[b] - ci[b] * i4[b]; c = i3[b] + cr[b] * i4[b] + ci[b] * r4[b]; r4[b] = a; i4[b] = c;
                band[k][b] = a > 1e-20f ? a : 1e-20f;
            }
        }
        float *flat = &band[0][0];
        #pragma GCC ivdep
        for (int k = 0; k < m * LANES; k++) flat[k] = powf(flat[k], 0.4f);
        for (int k = 0; k < m; k++) {
            double sum = 0;
            #pragma GCC ivdep
            for (int b = 0; b < BANDS; b++) {
                double x = band[k][b], y = b0 * x + w1[b];
                w1[b] = b1 * x - a1 * y + w2[b];
                w2[b] = b2 * x - a2 * y;
                sum += y > 0 ? y : 0;
            }
            sum /= BANDS;
            if (out) out[start + k] = (float)sum;
            else if (start + k >= from) total += sum;
        }
    }
    return total;
}

/* ---------------------------------------------------------------- setup */
void se_setup(const double *emission, const double *left, const double *right, const double *coef_re,
              const double *coef_im, const double *factor, const double *lb, const double *la,
              const double *autocorrelation, int call_length) {
    for (int i = 0; i < NAZ; i++) for (int j = 0; j < NEL; j++) {
        T.emission[i][j] = (float)emission[i * NEL + j];
        T.left[i][j] = (float)left[i * NEL + j];
        T.right[i][j] = (float)right[i * NEL + j];
    }
    memset(T.factor, 0, sizeof T.factor); memset(T.coef_re, 0, sizeof T.coef_re); memset(T.coef_im, 0, sizeof T.coef_im);
    for (int b = 0; b < BANDS; b++) { T.coef_re[b] = coef_re[b]; T.coef_im[b] = coef_im[b]; T.factor[b] = factor[b]; }
    for (int k = 0; k < 3; k++) { T.lb[k] = lb[k]; T.la[k] = la[k]; }
    int n = 2 * call_length - 1;
    free(T.autocorrelation);
    T.autocorrelation = malloc(n * sizeof(float));
    for (int k = 0; k < n; k++) T.autocorrelation[k] = (float)autocorrelation[k];
}

/* From the list of sounds to the loudness numbers.
   out: 0 left, 1 right, 2 upper, 3 lower, 4 closest bat, 5 closest wall, 6 type of the strongest sound,
        7 its level, 8 its distance (as travel time), 9 type of the strongest sound in the 1 ms window,
        10 time of the loudest moment, 11 number of sounds, 12.. share of each type in the window */
static void levels(List *L, const Options *o, double *out) {
    static __thread float sig[2][3][MAXN], total[2][MAXN], coch[2][MAXN];
    const int n = (int)(o->hearing * o->fs), len = o->call_length;
    memset(sig, 0, sizeof sig);
    double strongest = -1e9; int which = -1;
    float *pl = malloc(L->n * sizeof(float) + 4), *pr = malloc(L->n * sizeof(float) + 4);
    int *index = malloc(L->n * sizeof(int) + 4);
    for (int k = 0; k < L->n; k++) {
        Sound *q = &L->s[k];
        double m = q->left > q->right ? q->left : q->right;
        if (m > strongest) { strongest = m; which = k; }
        double dl = q->left + o->emission_db, dr = q->right + o->emission_db;
        pl[k] = (float)(o->reference * exp((dl > 0 ? dl : 0) * 0.11512925464970229));      /* 10^(x/20) */
        pr[k] = (float)(o->reference * exp((dr > 0 ? dr : 0) * 0.11512925464970229));
        index[k] = (int)floor((q->delay + o->offset) * o->fs + 0.5);
    }
    for (int k = 0; k < L->n; k++) {
        const float a = pl[k], b = pr[k];
        int lo = index[k] - (len - 1), hi = index[k] + len;
        if (lo < 0) lo = 0;
        if (hi > n) hi = n;
        if (lo >= hi) continue;
        const float el = L->s[k].el;
        int half = el > o->dead_zone ? 1 : (el < -o->dead_zone ? 2 : 0);
        const float *ac = T.autocorrelation + (len - 1) - index[k];
        float *sl = sig[0][half], *sr = sig[1][half];
        #pragma GCC ivdep
        for (int t = lo; t < hi; t++) { sl[t] += a * ac[t]; sr[t] += b * ac[t]; }
    }
    for (int e = 0; e < 2; e++) {
        for (int t = 0; t < n; t++) total[e][t] = sig[e][0][t] + sig[e][1][t] + sig[e][2][t];
        cochlea(total[e], n, coch[e], 0);
    }
    int peak = 0; float best = -1;
    for (int t = 0; t < n; t++) {
        float m = coch[0][t] > coch[1][t] ? coch[0][t] : coch[1][t];
        if (m > best) { best = m; peak = t; }
    }
    int from = peak - o->half_width, to = peak + o->half_width;
    if (from < 0) from = 0; if (to > n) to = n;
    double l = 0, r = 0;
    for (int t = from; t < to; t++) { l += coch[0][t]; r += coch[1][t]; }
    out[0] = l; out[1] = r; out[2] = out[3] = 0;
    if (o->vertical) {
        /* only the window is needed; the filters forget what happened more than 4 ms before (0.98^1000) */
        int begin = from - 1000 > 0 ? from - 1000 : 0;
        for (int half = 1; half <= 2; half++) {
            double a = cochlea(sig[0][half] + begin, to - begin, NULL, from - begin),
                   b = cochlea(sig[1][half] + begin, to - begin, NULL, from - begin);
            out[1 + half] = a > b ? a : b;
        }
    }
    out[6] = which >= 0 ? L->s[which].type : -1; out[7] = strongest;
    out[8] = which >= 0 ? L->s[which].delay : 0;
    out[10] = peak / o->fs; out[11] = L->n;
    /* who is in the window: pressure per type at the louder ear. The filters delay the peak by ~0.2 ms */
    float *p = l > r ? pl : pr; double share[TYPES] = {0}, sum = 0, top = -1; int winner = -1;
    int lag = (int)(0.0002 * o->fs);
    for (int k = 0; k < L->n; k++) if (abs(index[k] + lag - peak) <= o->half_width) {
        share[L->s[k].type] += p[k]; sum += p[k];
        if (p[k] > top) { top = p[k]; winner = L->s[k].type; }
    }
    out[9] = winner;
    for (int k = 0; k < TYPES; k++) out[12 + k] = sum > 0 ? share[k] / sum : 0;
    free(pl); free(pr); free(index);
}

/* For tests: loudness numbers of a given list of sounds */
void se_levels(const double *left, const double *right, const double *delay, const double *elevation, const int32_t *type,
               int n, const Options *o, double *out) {
    List L = {0};
    for (int k = 0; k < n; k++) add(&L, left[k], right[k], delay[k], elevation[k], type[k]);
    levels(&L, o, out);
    free(L.s);
}

static __thread List *last;   /* the sounds of the latest call of se_hear */

/* For tests and figures: left, right (dB), delay (s), elevation (deg), type of the sounds of the latest se_hear */
int se_last_sounds(double *out, int most) {
    int n = last ? (last->n < most ? last->n : most) : 0;
    for (int k = 0; k < n; k++) {
        Sound *q = &last->s[k];
        out[5 * k] = q->left; out[5 * k + 1] = q->right; out[5 * k + 2] = q->delay; out[5 * k + 3] = q->el; out[5 * k + 4] = q->type;
    }
    return n;
}

/* What bat 'me' hears. pos: n x 3, rot: n x 9 (world to bat), walls: nw x 3.
   mid: height of the middle of the corridor on a grid (nx = 0: flat at 0). cover: where the surfaces exist.
   floor_points / ceiling_points: only without slices (already selected by VerticalSwarm). */
void se_hear(const double *pos, const double *rot, int n, int me, const double *walls, int nw,
             const double *mid, int nx, int ny, double x0, double y0, double step, const Cover *cover,
             const double *floor_points, int nf, const double *ceiling_points, int nc,
             const Options *o, uint64_t *seed, double *out) {
    static __thread List L;
    L.n = 0;
    const double *p = pos + 3 * me, *R = rot + 9 * me;
    const double c = o->sound_speed, al = o->alpha, T0 = o->interval;
    double *az = malloc(n * 4 * sizeof(double)), *el = az + n, *dist = az + 2 * n, *calltime = az + 3 * n;
    float *hl = malloc(2 * n * sizeof(float)), *hr = hl + n;
    double closest_bat = 1e18, closest_wall = 1e36;
    /* arrival time of a sound caused by bat j's call after a path of length s */
    #define ARRIVAL(j, s) (o->one_time_per_call ? fmod(calltime[j] + (s) / c, T0) : uniform(seed, o->min_delay, T0))

    for (int j = 0; j < n; j++) {
        if (j == me) continue;
        calltime[j] = uniform(seed, 0, T0);
        double d;
        direction(p, R, pos + 3 * j, &az[j], &el[j], &d);
        if (d < closest_bat) closest_bat = d;
        dist[j] = d;
        hl[j] = lookup(T.left, az[j], el[j]); hr[j] = lookup(T.right, az[j], el[j]);
        double dc = d < 0.1 ? 0.1 : d;
        /* the call of j */
        double a2, e2, d2;
        direction(pos + 3 * j, rot + 9 * j, p, &a2, &e2, &d2);
        double s = lookup(T.emission, a2, e2) - 20 * log10(dc) - al * dc;
        add(&L, s + hl[j], s + hr[j], ARRIVAL(j, dc), el[j], CALL);
        /* own call back from the body of j */
        s = lookup(T.emission, az[j], el[j]) - 40 * log10(dc) - 2 * al * dc + uniform(seed, -44, -10);
        add(&L, s + hl[j], s + hr[j], 2 * dc / c, el[j], BODY);
    }
    /* call of j back from the body of k */
    for (int j = 0; j < n; j++) {
        if (j == me) continue;
        double strength = uniform(seed, -44, -10);
        for (int k = 0; k < n; k++) {
            if (k == me || (k == j && o->no_self_echo)) continue;
            double a, e, d = 0, s;
            if (k == j) { a = 0; e = 0; } else direction(pos + 3 * j, rot + 9 * j, pos + 3 * k, &a, &e, &d);
            double path = d + dist[k];
            if (path < 0.1) path = 0.1;
            if (o->body2_equation4) {
                double d1 = d < 0.1 ? 0.1 : d, d2 = dist[k] < 0.1 ? 0.1 : dist[k];
                s = -20 * log10(d1) - 20 * log10(d2);
            } else s = -40 * log10(path);
            s += lookup(T.emission, a, e) - al * path + strength;
            add(&L, s + hl[k], s + hr[k], ARRIVAL(j, path), el[k], BODY2);
        }
    }
    /* walls: the closest point in each 10 degree slice around the listener */
    double bestd[SEGMENTS]; int bestk[SEGMENTS];
    for (int g = 0; g < SEGMENTS; g++) { bestd[g] = 1e18; bestk[g] = -1; }
    for (int k = 0; k < nw; k++) {
        double x = walls[3 * k] - p[0], y = walls[3 * k + 1] - p[1], z = walls[3 * k + 2] - p[2];
        double bx = R[0] * x + R[1] * y + R[2] * z, by = R[3] * x + R[4] * y + R[5] * z;
        double dd = x * x + y * y + z * z;
        if (dd < 0.01) dd = 0.01;
        double raw = x * x + y * y + z * z;
        if (raw < closest_wall) closest_wall = raw;
        int g = (int)floor((atan2(by, bx) * DEG + 180) / 10);
        if (g < 0) g = 0; if (g > SEGMENTS - 1) g = SEGMENTS - 1;
        if (dd < bestd[g]) { bestd[g] = dd; bestk[g] = k; }
    }
    closest_wall = sqrt(closest_wall);
    /* a set of reflecting points: own echo and the echo of everybody else's call from each point */
    #define REFLECTOR(q, own, second) do { \
        double a, e, d; direction(p, R, (q), &a, &e, &d); if (d < 0.1) d = 0.1; \
        double eh_l = lookup(T.left, a, e), eh_r = lookup(T.right, a, e), lg = log10(d); \
        double s = lookup(T.emission, a, e) - uniform(seed, 20, 40) * lg - 2 * al * d - 12 + uniform(seed, -3, 3); \
        add(&L, s + eh_l, s + eh_r, 2 * d / c, e, own); \
        double spread = -uniform(seed, 0, 20) * lg; \
        for (int j = 0; j < n; j++) { if (j == me) continue; \
            double a1, e1, d1; direction(pos + 3 * j, rot + 9 * j, (q), &a1, &e1, &d1); \
            double path = d + d1; if (d1 < 0.1) d1 = 0.1; \
            s = lookup(T.emission, a1, e1) - 20 * log10(d1) + spread - al * path - 12 + uniform(seed, -3, 3); \
            add(&L, s + eh_l, s + eh_r, ARRIVAL(j, path), e, second); } } while (0)
    for (int g = 0; g < SEGMENTS; g++) if (bestk[g] >= 0) REFLECTOR(walls + 3 * bestk[g], WALL, WALL2);
    for (int k = 0; k < nf; k++) REFLECTOR(floor_points + 3 * k, SURF, SURF2);
    for (int k = 0; k < nc; k++) REFLECTOR(ceiling_points + 3 * k, SURF, SURF2);
    /* floor and ceiling */
    Ground ground = { mid, nx, ny, x0, y0, step };
    for (int side = -1; side <= 1 && o->slices; side += 2) {
        if (side < 0 ? !o->has_floor : !o->has_ceiling) continue;
        double f0[3], h0 = foot(&ground, o, p, side, f0);
        for (int j = 0; j < n; j++) {        /* j = me: the bat's own call */
            const double *pj = pos + 3 * j, *Rj = rot + 9 * j;
            /* The paper cuts the horizontal plane around the bat into 10 degree slices and takes the closest point of the
               wall in each. Here the same is done in the vertical plane that holds the caller and the listener (own
               call: the direction of flight). This plane also holds the real bounce point. */
            double ux = j == me ? R[0] : pj[0] - p[0], uy = j == me ? R[1] : pj[1] - p[1];
            double norm = sqrt(ux * ux + uy * uy);
            if (norm < 1e-6) { ux = 1; uy = 0; } else { ux /= norm; uy /= norm; }
            for (int g = 0; g < 18; g++) {
                double q[3], gx, gy, a, e, d, s;
                /* the closest reflector of a row with one every 0.1 m, as in the walls */
                double t = (h0 * tan((g / 2) * 10 / DEG) + uniform(seed, 0, 0.1)) * (g % 2 ? -1 : 1);
                q[0] = f0[0] + t * ux; q[1] = f0[1] + t * uy;
                if (!covered(cover, q[0], q[1], side)) continue;
                q[2] = middle(&ground, q[0], q[1], &gx, &gy) + side * o->corridor_height / 2;
                direction(p, R, q, &a, &e, &d);
                double hear_l = lookup(T.left, a, e), hear_r = lookup(T.right, a, e);
                if (j == me) {
                    if (d < 0.1) d = 0.1;
                    s = lookup(T.emission, a, e) - uniform(seed, 20, 40) * log10(d) - 2 * al * d - 12 + uniform(seed, -3, 3);
                    add(&L, s + hear_l, s + hear_r, 2 * d / c, e, SURF);
                } else {
                    double a1, e1, d1;
                    direction(pj, Rj, q, &a1, &e1, &d1);
                    double path = d + d1;
                    if (d < 0.1) d = 0.1;
                    if (d1 < 0.1) d1 = 0.1;
                    s = lookup(T.emission, a1, e1) - 20 * log10(d1) - uniform(seed, 0, 20) * log10(d) - al * path
                        - 12 + uniform(seed, -3, 3);
                    add(&L, s + hear_l, s + hear_r, ARRIVAL(j, path), e, SURF2);
                }
            }
        }
    }
    last = &L;
    levels(&L, o, out);
    out[4] = closest_bat; out[5] = closest_wall;
    free(az); free(hl);
}
