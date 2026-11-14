"""SIMDe's x86 intrinsics (SSE2, AVX, AVX2, FMA) as CosmoLike calls them, lane by lane.

Stands for the intrinsics by their C names (README, Conventions: Outside libraries). A simde__m128d (v2d) is a
NumPy array of 2 float64, a simde__m256d (v4d) one of 4, lane 0 first, as the C's memory order; a simde__m128i of
32-bit integers is an array of 4 int32. Each function returns a new array; a store writes into its array in place,
and a load reads the first lanes of the array (or view) it is given, as an unaligned load from that address.

Each lane rounds as the instruction does: add, sub, mul, div are IEEE double operations, and the fused multiply-adds
(fmadd, fmsub, fnmadd) round once, through math.fma (Python 3.13), as the instructions do on a build with FMA.
SIMDE_X86_FMA_NATIVE is True: the C is built with -march=native (cocoa_roman_real's MakefileCosmolike) on machines
with FMA. On a build without FMA, SIMDe's portable fallback computes these as a multiply and an add, rounding twice
(unless the compiler contracts them), so such a build's results can differ from these in the last bit.
"""

import math

import numpy as np


SIMDE_X86_FMA_NATIVE = True

SIMDE_MM_FROUND_TO_NEAREST_INT = 0x00
SIMDE_MM_FROUND_TO_NEG_INF = 0x01
SIMDE_MM_FROUND_TO_POS_INF = 0x02
SIMDE_MM_FROUND_TO_ZERO = 0x03
SIMDE_MM_FROUND_CUR_DIRECTION = 0x04
SIMDE_MM_FROUND_NO_EXC = 0x08


def _load(mem_addr: np.ndarray, lanes: int) -> np.ndarray:
    """The first `lanes` doubles of mem_addr, copied (an IndexError where the C would read past the array's end)."""
    return np.array([mem_addr[i] for i in range(lanes)], dtype=np.float64)


def _sign_bits(a: np.ndarray) -> np.ndarray:
    """Each lane's sign bit, as booleans (set for -0.0 and for NaNs with the sign bit, as the instructions read it)."""
    return np.signbit(np.asarray(a, dtype=np.float64))


# ---------------------------------------------------------------------------
# 128-bit vectors of 2 doubles (SSE2, FMA)
# ---------------------------------------------------------------------------
def simde_mm_setzero_pd() -> np.ndarray:
    """(0, 0)."""
    return np.zeros(2)


def simde_mm_set1_pd(a: float) -> np.ndarray:
    """(a, a)."""
    return np.array([a, a], dtype=np.float64)


def simde_mm_set_pd(e1: float, e0: float) -> np.ndarray:
    """Lane 1 e1, lane 0 e0: the array (e0, e1), the high lane named first, as in C."""
    return np.array([e0, e1], dtype=np.float64)


def simde_mm_loadu_pd(mem_addr: np.ndarray) -> np.ndarray:
    """The two doubles at mem_addr (mem_addr[0], mem_addr[1])."""
    return _load(mem_addr, 2)


def simde_mm_storeu_pd(mem_addr: np.ndarray, a: np.ndarray) -> None:
    """Store a's two lanes into mem_addr[0], mem_addr[1], in place."""
    for i in range(2): mem_addr[i] = a[i]


def simde_mm_add_pd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a + b, lane by lane."""
    return a + b


def simde_mm_sub_pd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a - b, lane by lane."""
    return a - b


def simde_mm_mul_pd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a * b, lane by lane."""
    return a * b


def simde_mm_div_pd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a / b, lane by lane (IEEE: x/0 is inf or NaN, without an exception)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return a / b


def simde_mm_fmadd_pd(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """a*b + c, lane by lane, rounded once."""
    return np.array([math.fma(float(a[i]), float(b[i]), float(c[i])) for i in range(2)])


def simde_mm_fmsub_pd(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """a*b - c, lane by lane, rounded once."""
    return np.array([math.fma(float(a[i]), float(b[i]), -float(c[i])) for i in range(2)])


def simde_mm_fnmadd_pd(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """-(a*b) + c, lane by lane, rounded once."""
    return np.array([math.fma(-float(a[i]), float(b[i]), float(c[i])) for i in range(2)])


def simde_mm_unpacklo_pd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The low lanes of a and b: (a[0], b[0])."""
    return np.array([a[0], b[0]], dtype=np.float64)


def simde_mm_unpackhi_pd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The high lanes of a and b: (a[1], b[1])."""
    return np.array([a[1], b[1]], dtype=np.float64)


# ---------------------------------------------------------------------------
# 128-bit vectors of 4 int32 (SSE2)
# ---------------------------------------------------------------------------
def simde_mm_set1_epi32(a: int) -> np.ndarray:
    """(a, a, a, a) as int32."""
    return np.full(4, a, dtype=np.int32)


def simde_mm_add_epi32(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a + b on each int32 lane, wrapping around on overflow as the instruction does."""
    return (a.astype(np.int64) + b.astype(np.int64)).astype(np.uint32).view(np.int32)


# ---------------------------------------------------------------------------
# 256-bit vectors of 4 doubles (AVX, AVX2, FMA)
# ---------------------------------------------------------------------------
def simde_mm256_setzero_pd() -> np.ndarray:
    """(0, 0, 0, 0)."""
    return np.zeros(4)


def simde_mm256_set1_pd(a: float) -> np.ndarray:
    """(a, a, a, a)."""
    return np.full(4, a, dtype=np.float64)


def simde_mm256_set_m128d(hi: np.ndarray, lo: np.ndarray) -> np.ndarray:
    """The 256-bit vector of two halves: lanes 0, 1 from lo, lanes 2, 3 from hi (the high half named first)."""
    return np.array([lo[0], lo[1], hi[0], hi[1]], dtype=np.float64)


def simde_mm256_castpd256_pd128(a: np.ndarray) -> np.ndarray:
    """The low half of a: (a[0], a[1])."""
    return np.array([a[0], a[1]], dtype=np.float64)


def simde_mm256_extractf128_pd(a: np.ndarray, imm8: int) -> np.ndarray:
    """One half of a: the low (imm8 & 1 == 0) or the high (imm8 & 1 == 1)."""
    k = 2 * (imm8 & 1)
    return np.array([a[k], a[k + 1]], dtype=np.float64)


def simde_mm256_loadu_pd(mem_addr: np.ndarray) -> np.ndarray:
    """The four doubles at mem_addr (mem_addr[0] to mem_addr[3])."""
    return _load(mem_addr, 4)


def simde_mm256_storeu_pd(mem_addr: np.ndarray, a: np.ndarray) -> None:
    """Store a's four lanes into mem_addr[0] to mem_addr[3], in place."""
    for i in range(4): mem_addr[i] = a[i]


def simde_mm256_i32gather_pd(base_addr: np.ndarray, vindex: np.ndarray, scale: int) -> np.ndarray:
    """Gather four doubles: lane i is the double at byte offset vindex[i]*scale from base_addr, base_addr[vindex[i]]
    for scale 8 (sizeof(double)); another scale must be a multiple of 8 here."""
    if scale % 8 != 0:
        raise ValueError("simde_mm256_i32gather_pd: a scale of %d bytes does not address whole doubles" % scale)
    step = scale // 8
    return np.array([base_addr[int(vindex[i]) * step] for i in range(4)], dtype=np.float64)


def simde_mm256_add_pd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a + b, lane by lane."""
    return a + b


def simde_mm256_sub_pd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a - b, lane by lane."""
    return a - b


def simde_mm256_mul_pd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a * b, lane by lane."""
    return a * b


def simde_mm256_div_pd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a / b, lane by lane (IEEE: x/0 is inf or NaN, without an exception)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return a / b


def simde_mm256_fmadd_pd(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """a*b + c, lane by lane, rounded once."""
    return np.array([math.fma(float(a[i]), float(b[i]), float(c[i])) for i in range(4)])


def simde_mm256_fnmadd_pd(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """-(a*b) + c, lane by lane, rounded once."""
    return np.array([math.fma(-float(a[i]), float(b[i]), float(c[i])) for i in range(4)])


def simde_mm256_max_pd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The instruction's maximum, lane by lane: a[i] if a[i] > b[i], else b[i] (so b where either is NaN, and b for
    +0 against -0)."""
    return np.array([a[i] if a[i] > b[i] else b[i] for i in range(4)], dtype=np.float64)


def simde_mm256_min_pd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The instruction's minimum, lane by lane: a[i] if a[i] < b[i], else b[i] (so b where either is NaN, and b for
    +0 against -0)."""
    return np.array([a[i] if a[i] < b[i] else b[i] for i in range(4)], dtype=np.float64)


def simde_mm256_round_pd(a: np.ndarray, rounding: int) -> np.ndarray:
    """Round each lane to an integer value, as rounding says: SIMDE_MM_FROUND_TO_NEAREST_INT (half to even),
    TO_NEG_INF (floor), TO_POS_INF (ceil), TO_ZERO (truncate), or CUR_DIRECTION (the default mode, half to even);
    the NO_EXC bit is ignored."""
    mode = rounding & 0x07
    if mode == SIMDE_MM_FROUND_TO_NEG_INF: return np.floor(a)
    if mode == SIMDE_MM_FROUND_TO_POS_INF: return np.ceil(a)
    if mode == SIMDE_MM_FROUND_TO_ZERO: return np.trunc(a)
    return np.rint(a)


def simde_mm256_floor_pd(a: np.ndarray) -> np.ndarray:
    """floor of each lane."""
    return np.floor(a)


def simde_mm256_cvttpd_epi32(a: np.ndarray) -> np.ndarray:
    """Each lane truncated toward zero to an int32 (a simde__m128i of 4 int32); a NaN or a value out of int32's range
    gives INT32_MIN, the instruction's integer indefinite."""
    out = np.empty(4, dtype=np.int32)
    for i in range(4):
        v = float(a[i])
        if v != v or not (-2147483649.0 < v < 2147483648.0): out[i] = -2147483648
        else: out[i] = int(v)
    return out


def simde_mm256_xor_pd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The bitwise exclusive or of the lanes' 64-bit patterns (with -0.0, a sign flip)."""
    return (np.asarray(a, dtype=np.float64).view(np.uint64) ^ np.asarray(b, dtype=np.float64).view(np.uint64)).view(
        np.float64)


def simde_mm256_blendv_pd(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Lane by lane, b[i] where mask[i]'s sign bit is set, else a[i]."""
    sign = _sign_bits(mask)
    return np.array([b[i] if sign[i] else a[i] for i in range(4)], dtype=np.float64)


def simde_mm256_movemask_pd(a: np.ndarray) -> int:
    """The four lanes' sign bits as an int, lane i in bit i."""
    sign = _sign_bits(a)
    return int(sign[0]) | (int(sign[1]) << 1) | (int(sign[2]) << 2) | (int(sign[3]) << 3)
