"""
SoundEngine.py - what a bat hears, computed in C (SoundEngine.c). See SOUNDSCAPE.md.

    from library import SoundEngine
    ear = SoundEngine.Ear(arena, seed=1, corridor_height=2.0)
    heard = ear.hear(positions, rotations, me=0)      # heard.left, heard.right, heard.upper, ...

By default this is the authors' sound model, with floor and ceiling as in SurfaceEchoes.py. It has its own random
numbers, so a run is not the same run as in Python, but the results agree on average (SCRIPT_Soundscape.py --check).
The C file is compiled the first time (gcc, a few seconds) and again whenever it changes.

PAPER_CHANGES: three switches that CHANGE THE AUTHORS' MODEL. Off by default; with one of them on, results cannot be
compared with the paper or the earlier reports.
  one_time_per_call   a bat calls once per step, so everything caused by that call shares one random time plus its
                      own travel time. The authors draw a new random time for every echo.
  no_self_echo        a call does not bounce off the body of the bat that made it.
  body2_equation4     distances of second-hand body echoes as in Eq 4 of the paper (20 log D1 + 20 log D2).
                      The authors' code has 40 log (D1 + D2).
"""
import ctypes
import os
import subprocess
import tempfile
from collections import namedtuple
from os import path

import numpy
import shapely

from library import PulseGeneration
from library import Tadarida
from pyBat import Acoustics

SOURCE = path.join(path.dirname(path.abspath(__file__)), "SoundEngine.c")
FLAGS = ["-O3", "-march=native", "-mprefer-vector-width=512", "-ffast-math", "-fopenmp-simd", "-std=gnu11", "-fPIC"]
PAPER_CHANGES = ("one_time_per_call", "no_self_echo", "body2_equation4")
HALF_WIDTH = 125      # samples, as library/Swarm.py
TYPES = ("body", "wall", "call", "body2", "wall2", "surface", "surface2")
N_OUT = 12 + len(TYPES)

Heard = namedtuple("Heard", ["left", "right", "upper", "lower", "closest_bat", "closest_wall", "strongest_type",
                             "strongest_level", "strongest_delay", "window_type", "peak_time", "n_sounds", "shares"])


class Options(ctypes.Structure):
    _fields_ = [(name, ctypes.c_double) for name in (
        "fs", "sound_speed", "emission_db", "reference", "alpha", "interval", "hearing", "offset", "min_delay",
        "dead_zone", "corridor_height")] + [(name, ctypes.c_int32) for name in (
            "half_width", "call_length", "one_time_per_call", "no_self_echo", "body2_equation4", "slices",
            "has_floor", "has_ceiling", "vertical")]


class Cover(ctypes.Structure):
    _fields_ = [("cell", ctypes.POINTER(ctypes.c_uint8)), ("nx", ctypes.c_int32), ("ny", ctypes.c_int32),
                ("x0", ctypes.c_double), ("y0", ctypes.c_double), ("step", ctypes.c_double), ("outside", ctypes.c_int32)]


def _library_file():
    """Next to the source if possible. The name contains the processor, because of -march=native."""
    import platform
    import zlib
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next((line for line in f if line.startswith("model name")), "")
    except OSError:
        cpu = platform.processor()
    with open(SOURCE, "rb") as f:
        key = zlib.crc32(f.read() + cpu.encode() + " ".join(FLAGS).encode())
    return path.join(path.dirname(SOURCE), "_SoundEngine_%08x.so" % key)


def _compile():
    target = _library_file()
    if not path.exists(target):
        handle, temporary = tempfile.mkstemp(suffix=".so", dir=path.dirname(target))
        os.close(handle)
        try:
            # Two steps on purpose. Linking with -ffast-math makes gcc < 13 switch the WHOLE Python process to
            # flushing tiny numbers to zero, which crashed shapely (segmentation fault) while an arena was built.
            for step in (FLAGS + ["-c", SOURCE, "-o", temporary + ".o"],
                         ["-shared", temporary + ".o", "-o", temporary, "-lm"]):
                subprocess.run(["gcc"] + step, check=True, capture_output=True, text=True)
        except FileNotFoundError:
            os.remove(temporary)
            raise SystemExit("The C compiler is missing. Install it once (sudo apt install gcc) or use --engine python.")
        except subprocess.CalledProcessError as error:
            os.remove(temporary)
            raise SystemExit("SoundEngine.c did not compile:\n" + error.stderr)
        finally:
            if path.exists(temporary + ".o"):
                os.remove(temporary + ".o")
        os.replace(temporary, target)      # two workers may compile at once; the last one wins
    return ctypes.CDLL(target)


_pd = ctypes.POINTER(ctypes.c_double)
_lib = None


def _p(array):
    return array.ctypes.data_as(_pd)


def library():
    """The compiled engine with its tables loaded."""
    global _lib
    if _lib is None:
        lib = _compile()
        nose, left, right, _ = PulseGeneration.stored_hrtfs["mid"]
        for table in (nose, left, right):
            assert table.values.shape == (145, 73) and table.grid[0][0] == -180 and table.grid[1][0] == -90
        tables = [numpy.ascontiguousarray(t.values, dtype=float) for t in (nose, left, right)]
        coefficients = Tadarida.model.gammatone._coeffs
        assert len(coefficients) == 10
        coef = numpy.array([-a[1] for _, a in coefficients])
        factor = numpy.array([abs(b[0]) for b, _ in coefficients], dtype=float)
        re, im = coef.real.copy(), coef.imag.copy()
        lb = numpy.array(Tadarida.model.filter.b, dtype=float)
        la = numpy.array(Tadarida.model.filter.a, dtype=float)
        correlation = numpy.correlate(Tadarida.call, Tadarida.call, mode="full")
        lib.se_setup(*[_p(a) for a in tables + [re, im, factor, lb, la, correlation]], ctypes.c_int(Tadarida.length_call))
        lib.se_hear.restype = lib.se_levels.restype = None
        _lib = lib
    return _lib


def make_options(paper_changes=(), slices=True, corridor_height=2.0, dead_zone=5.0, has_floor=True, has_ceiling=True,
                 vertical=True, interval=1 / 25, hearing=0.5 / 25):
    unknown = set(paper_changes) - set(PAPER_CHANGES)
    if unknown:
        raise ValueError("unknown paper changes %s; choose from %s" % (sorted(unknown), PAPER_CHANGES))
    alpha = PulseGeneration.stored_hrtfs["mid"][3]
    o = Options(fs=Tadarida.fs, sound_speed=Tadarida.speed_of_sound, emission_db=Tadarida.emission_db,
                reference=Acoustics.reference_sound_pressure, alpha=alpha, interval=interval, hearing=hearing,
                offset=Tadarida.emission_duration / 2, min_delay=0.0005, dead_zone=dead_zone,
                corridor_height=corridor_height, half_width=HALF_WIDTH, call_length=Tadarida.length_call,
                slices=slices, has_floor=has_floor, has_ceiling=has_ceiling, vertical=vertical)
    for name in paper_changes:
        setattr(o, name, 1)
    return o


def rotation_world2bat(yaw, gamma):
    """World to bat for heading yaw and flight-path angle gamma (deg, > 0 climbing), no roll."""
    y, g = numpy.radians(yaw), numpy.radians(gamma)
    cy, sy, cg, sg = numpy.cos(y), numpy.sin(y), numpy.cos(g), numpy.sin(g)
    return numpy.array([cy * cg, sy * cg, sg, -sy, cy, 0.0, -cy * sg, -sy * sg, cg])


def _unpack(out):
    return Heard(out[0], out[1], out[2], out[3], out[4], out[5], int(out[6]), out[7], out[8], int(out[9]), out[10],
                 int(out[11]), out[12:].copy())


def levels(left, right, delay, elevation, types, options):
    """Loudness numbers of a given list of sounds (for tests)."""
    a = [numpy.ascontiguousarray(v, dtype=float) for v in (left, right, delay, elevation)]
    t = numpy.ascontiguousarray(types, dtype=numpy.int32)
    out = numpy.zeros(N_OUT)
    library().se_levels(*[_p(v) for v in a], t.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), ctypes.c_int(len(t)),
                        ctypes.byref(options), _p(out))
    return _unpack(out)


class Ear:
    """Hearing in one arena. Has its own random numbers, so it does not disturb those of the run."""
    GROUND_STEP = 0.1

    def __init__(self, arena, seed=0, paper_changes=(), slices=True, corridor_height=2.0, dead_zone=5.0,
                 surfaces=True, has_floor=True, has_ceiling=True, vertical=True, hearing=0.5 / 25):
        self.lib = library()
        self.surfaces = bool(surfaces)
        self.options = make_options(paper_changes, slices and surfaces, corridor_height, dead_zone, has_floor,
                                    has_ceiling, vertical, hearing=hearing)
        self.walls = numpy.ascontiguousarray(arena["edge_points"], dtype=float).reshape(-1, 3).copy()
        self.seed = numpy.random.SeedSequence(int(seed)).generate_state(4, dtype=numpy.uint64)
        self.out = numpy.zeros(N_OUT)
        self.mid, self.origin = self._ground(arena)
        self._cells, self.cover = self._cover(arena)

    def _ground(self, arena):
        """Height of the middle of the corridor on a grid; empty for a flat arena."""
        floor = arena.get("floor_height")
        if floor is None or getattr(floor, "is_flat", False) or not self.surfaces:
            return numpy.zeros((0, 0)), (0.0, 0.0)
        x0, y0, x1, y1 = arena["edge_poly"].bounds
        xs = numpy.arange(x0 - 1, x1 + 1, self.GROUND_STEP)
        ys = numpy.arange(y0 - 1, y1 + 1, self.GROUND_STEP)
        X, Y = numpy.meshgrid(xs, ys)
        rows = [numpy.asarray(floor(x, y), dtype=float) for x, y in zip(X, Y)]      # row by row: little memory
        return numpy.ascontiguousarray(rows), (float(xs[0]), float(ys[0]))

    def _cover(self, arena):
        """Where a call can bounce off the floor and the ceiling: inside the walls of the arena. An arena with open
        space gives its own arena['cover'] = (cells, x0, y0, step, outside), 1 = floor, 2 = ceiling, 3 = both."""
        if not self.options.slices:
            cells, x0, y0, step, outside = numpy.zeros((0, 0), dtype=numpy.uint8), 0.0, 0.0, 1.0, 3
        elif "cover" in arena:
            cells, x0, y0, step, outside = arena["cover"]
        else:
            x0, y0, x1, y1 = arena["edge_poly"].bounds
            step, outside = self.GROUND_STEP, 0
            X, Y = numpy.meshgrid(numpy.arange(x0, x1 + step, step), numpy.arange(y0, y1 + step, step))
            cells = 3 * shapely.contains_xy(arena["edge_poly"], X, Y)
        cells = numpy.ascontiguousarray(cells, dtype=numpy.uint8)
        cover = Cover(cells.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), cells.shape[1], cells.shape[0], x0, y0, step, outside)
        return cells, cover      # the cells must stay alive as long as the pointer is used

    def hear(self, positions, rotations, me, floor_points=None, ceiling_points=None):
        """positions n x 3, rotations n x 9 (rotation_world2bat), both C-contiguous float arrays. floor_points and
        ceiling_points are only used without slices."""
        empty = numpy.zeros((0, 3))
        floor_points = empty if floor_points is None else numpy.ascontiguousarray(floor_points, dtype=float)
        ceiling_points = empty if ceiling_points is None else numpy.ascontiguousarray(ceiling_points, dtype=float)
        ny, nx = self.mid.shape
        i, f = ctypes.c_int, ctypes.c_double
        self.lib.se_hear(_p(positions), _p(rotations), i(len(positions)), i(me), _p(self.walls), i(len(self.walls)),
                         _p(self.mid), i(nx), i(ny), f(self.origin[0]), f(self.origin[1]), f(self.GROUND_STEP), ctypes.byref(self.cover),
                         _p(floor_points), i(len(floor_points)), _p(ceiling_points), i(len(ceiling_points)),
                         ctypes.byref(self.options), self.seed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), _p(self.out))
        return _unpack(self.out)

    def last_sounds(self):
        """The sounds of the latest hear(): n x 5, left and right (dB), delay (s), elevation (deg), type (see TYPES)."""
        out = numpy.zeros((int(self.out[11]), 5))
        self.lib.se_last_sounds(_p(out), ctypes.c_int(len(out)))
        return out
