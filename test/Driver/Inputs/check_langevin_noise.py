"""Checks the noise of Langevin dynamics against Philox 4x32-10 of the
runtime (which test/Runtime/random.test checks against Random123): after
one step from velocities of 0, with c = exp(-gamma dt) of e^-1 and a step
short enough that the forces move the velocities by less than 1e-6 of the
noise, each velocity is sqrt((1 - c^2) k_B T / m) times three normal
numbers from the block of Philox under the key of A13: the seed, and the
counter (step, number of the particle, stream 2 << 24). The velocities come
from `mdir checkpoint --print=velocities`.

In double precision the numbers are the Box-Muller transform in binary64
of the uniforms (k + 1/2) 2^-32 of the words k. With --binary32 (mixed
and single precision, D[noise-f32]) they are the transform in binary32 of
the uniforms (k + 1/2) 2^-32 rounded toward zero to binary32, computed
here with the binary32 functions of the C library (logf, sqrtf, sinf,
cosf) and each product rounded to binary32; on a device the functions are
not those of the engine, so the bound is a few ulp of binary32 of the
largest radius.
A particle whose word 0 or 2 is 0 or 2^32 - 1 is printed: the word 0 gives
the largest radius, sqrt(-2 ln 2^-33) = 6.7637, and the word 2^32 - 1 the
uniform 1 - 2^-24, whose radius 3.45e-4 is not 0 and not that of binary64
(1.53e-5). For radii above 0.01 the binary32 deviates are within 6.4e-6
of those of binary64 when the functions round correctly (D[noise-f32]);
the bound of 1e-5 leaves room for the ulp of the engine's functions.

    mdir checkpoint --print=velocities CHECKPOINT \\
        | check_langevin_noise.py [--binary32] LIBMDRT SEED STEP TEMPERATURE"""

import ctypes
import ctypes.util
import math
import struct
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3] / "scripts"))
from mdir_physical_constants import MOLAR_GAS_CONSTANT  # noqa: E402

arguments = sys.argv[1:]
binary32 = arguments[0] == "--binary32"
if binary32:
    arguments = arguments[1:]
library = ctypes.CDLL(arguments[0])
seed, step, temperature = (int(arguments[1]), int(arguments[2]),
                           float(arguments[3]))
Words4 = ctypes.c_uint32 * 4
Words2 = ctypes.c_uint32 * 2
kT = MOLAR_GAS_CONSTANT * temperature
c = math.exp(-1.0)


def normals64(words):
    u = [(w + 0.5) * 2.0**-32 for w in words]
    r0, r1 = math.sqrt(-2 * math.log(u[0])), math.sqrt(-2 * math.log(u[2]))
    return [r0 * math.cos(2 * math.pi * u[1]),
            r0 * math.sin(2 * math.pi * u[1]),
            r1 * math.cos(2 * math.pi * u[3])]


libm = ctypes.CDLL(ctypes.util.find_library("m"))
for name in ("logf", "sqrtf", "sinf", "cosf"):
    getattr(libm, name).restype = ctypes.c_float
    getattr(libm, name).argtypes = [ctypes.c_float]


def f32(x):
    """x rounded to binary32 (a product or sum of two binary32 numbers is
    exact in binary64, so this rounds it once)."""
    return struct.unpack("f", struct.pack("f", x))[0]


def uniform32(k):
    """RD((k + 1/2) 2^-32) in binary32, from its definition: the value is
    exact in binary64 (33 significant bits at most); round it to the nearest
    binary32 and, if that is above it, take the binary32 number below."""
    exact = (k + 0.5) * 2.0**-32
    nearest = f32(exact)
    if nearest > exact:
        bits = struct.unpack("<I", struct.pack("<f", nearest))[0]
        nearest = struct.unpack("<f", struct.pack("<I", bits - 1))[0]
    return nearest


def normals32(words):
    u = [uniform32(w) for w in words]
    two_pi = f32(6.283185307179586)
    r0 = libm.sqrtf(f32(-2.0 * libm.logf(u[0])))
    r1 = libm.sqrtf(f32(-2.0 * libm.logf(u[2])))
    t0, t1 = f32(two_pi * u[1]), f32(two_pi * u[3])
    return [f32(r0 * libm.cosf(t0)), f32(r0 * libm.sinf(t0)),
            f32(r1 * libm.cosf(t1))]


# Both references differ from the engine by the forces (below 1e-6) and
# the binary32 one, on a device, by the ulp of its functions (5.0e-7 on the
# CPU, 5.9e-7 on an RTX 4090); the binary64 reference is 2.3e-6 from the
# mixed precision of this seed.
bound = 1.5e-6 if binary32 else 1e-6
worst, count = 0.0, 0
extremes = []
for line in sys.stdin:
    fields = line.split()
    index, mass = int(fields[0]), float(fields[1])
    velocity = [float(v) for v in fields[2:5]]
    count += 1
    if mass <= 0.0:
        continue
    words = Words4()
    library.mdrtPhilox4x32(
        Words4(step & 0xFFFFFFFF, step >> 32, index, 2 << 24),
        Words2(seed & 0xFFFFFFFF, seed >> 32), words)
    words = list(words)
    normal = normals32(words) if binary32 else normals64(words)
    spread = math.sqrt((1 - c * c) * kT / mass)
    scale = math.sqrt(kT / mass)
    for v, n in zip(velocity, normal):
        worst = max(worst, abs(v - spread * n) / scale)
    for place in (0, 2):
        if words[place] in (0, 0xFFFFFFFF):
            extremes.append((index, place, words[place],
                             [v / spread for v in velocity],
                             normals64(words)))
print(f"{count} particles, largest difference {worst:.1e} of sqrt(kT/m): "
      f"{'ok' if worst < bound else 'FAILED'}")
for index, place, word, z, z64 in extremes:
    # The pair of the word: numbers 0 and 1 for word 0, number 2 for word 2.
    taken = [0, 1] if place == 0 else [2]
    radius = math.hypot(*[z[i] for i in taken]) if place == 0 else abs(z[2])
    finite = all(math.isfinite(z[i]) for i in taken)
    nonzero = all(z[i] != 0.0 for i in taken)
    away = max(abs(z[i] - z64[i]) for i in taken)
    print(f"particle {index}: word {place} = {word:#010x}, deviates "
          f"{' '.join(f'{z[i]:.4e}' for i in taken)}, finite {finite}, "
          f"not 0 {nonzero}, at most 6.7638 {radius <= 6.7638}, "
          f"from binary64 {away:.1e}, within 1e-5 {away < 1e-5}")
