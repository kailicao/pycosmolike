"""FAST-PT's complex-valued helpers: the Gamma-function ratios that serve as kernels of the FFTLog integrals of
cfastpt.c, computed with the Lanczos approximation of ln Gamma, and a real FFT convolution used by the two
direct-convolution terms of the TATT spectra.

Translates cfastpt/utils_complex_cfastpt.h and cfastpt/utils_complex_cfastpt.c (cocoa-cosmolike-core 3ab49b0).

The header (header lines 1-23) includes <complex.h> before <fftw3.h>, so here FFTW's fftw_complex is C99's
`double complex`: the arrays of fftw_complex are complex128 arrays (not the (n, 2) float64 arrays of basics'
malloc2d_fftwc). The C's complex library (clog, cexp, csin) is Python's `cmath`, complex arithmetic NumPy's or
Python's; fftw_malloc becomes NumPy allocation (np.empty, uninitialized as fftw_malloc leaves it), fftw_free nothing.
The header's declaration of c_window (header line 11) has no Python: it is defined nowhere.
"""

import cmath
import math

import numpy as np

from pycosmolike._translated.lib import fftw


# ln 2 (gsl/gsl_math.h), used by f_z.
M_LN2 = 0.69314718055994530942

# The Lanczos coefficients for g = 7, nine terms (C lines 12-22).
LANCZOS_P = (
    0.99999999999980993227684700473478,
    676.520368121885098567009190444019,
    -1259.13921672240287047156078755283,
    771.3234287776530788486528258894,
    -176.61502916214059906584551354,
    12.507343278686904814458936853,
    -0.13857109526572011689554707,
    9.984369578019570859563e-6,
    1.50563273514931155834e-7,
)


# ---------------------------------------------------------------------------
# lngamma_lanczos: Compute ln(Gamma(z)) for complex z using the Lanczos
# approximation with g=7 and 9 coefficients.
#
# The Lanczos approximation gives:
#   Gamma(z) ≈ sqrt(2*pi) * (z + g - 0.5)^(z - 0.5) * exp(-(z + g - 0.5)) * x(z)
# where x(z) = P[0] + sum_{n=1}^{8} P[n]/(z-1+n).
#
# Taking the logarithm:
#   ln(Gamma(z)) = 0.5*ln(2*pi) + (z-0.5)*ln(z+g-0.5) - (z+g-0.5) + ln(x(z))
#
# For Re(z) < 0.5, the Euler reflection formula is used:
#   Gamma(z) * Gamma(1-z) = pi / sin(pi*z)
#   => ln(Gamma(z)) = ln(pi) - ln(sin(pi*z)) - ln(Gamma(1-z))
# This recurses once with (1-z), which has Re(1-z) > 0.5.
#
# NOTE: This function is only used standalone for rare cases
# The hot path uses lngamma_ratio instead, which computes ln(Gamma(a)) - ln(Gamma(b))
# in a single fused pass for better performance and numerical stability.
# ---------------------------------------------------------------------------
def lngamma_lanczos(z: complex) -> complex:
    """ln Gamma(z) for complex z by the Lanczos approximation (g = 7), with Euler's reflection for Re z < 0.5.
    No caller but itself.

    Translates: cfastpt/utils_complex_cfastpt.c#lngamma_lanczos (3ab49b0)

    Parameters: z, the complex argument.
    Returns: ln(Gamma(z)) as a complex.
    """
    # The reflection formula for Re z < 0.5 (C lines 51-52).
    if z.real < 0.5:
        return cmath.log(math.pi) - cmath.log(cmath.sin(math.pi*z)) - lngamma_lanczos(1. - z)

    # The Lanczos series and the logarithm of the approximation (C lines 53-58).
    z -= 1
    x = complex(LANCZOS_P[0])
    for n in range(1, 9):
        x += LANCZOS_P[n] / (z + float(n))
    t = z + 7.5
    return 0.5 * math.log(2*math.pi) + (z+0.5)*cmath.log(t) - t + cmath.log(x)


# ---------------------------------------------------------------------------
# lngamma_ratio: Compute ln(Gamma(a)) - ln(Gamma(b)) in a single pass.
#
# Instead of two independent lngamma_lanczos calls (each doing 9 complex
# divisions, a clog, etc.), this fused version shares the Lanczos series
# loop: both xa and xb are accumulated in the same iteration, halving
# the number of complex divisions.
#
# The Lanczos approximation (g=7) gives:
#   ln(Gamma(z+1)) = 0.5*ln(2*pi) + (z+0.5)*ln(z+g+0.5) - (z+g+0.5) + ln(x(z))
# where x(z) = P[0] + sum_{n=1}^{8} P[n]/(z+n).
#
# For the ratio ln(Gamma(a)) - ln(Gamma(b)), the 0.5*ln(2*pi) terms cancel,
# leaving only the difference of the remaining terms.
#
# ASSUMPTION: Re(a) >= 0.5 and Re(b) >= 0.5, so the Lanczos reflection
# formula (for Re(z) < 0.5) is not needed. This holds for all FAST-PT
# calls where a and b come from (mu+1+q)/2 with mu >= 0.5.
# ---------------------------------------------------------------------------
def lngamma_ratio(a: complex, b: complex) -> complex:
    """ln Gamma(a) - ln Gamma(b) in one Lanczos pass (no reflection: Re a, Re b >= 0.5 assumed).

    Translates: cfastpt/utils_complex_cfastpt.c#lngamma_ratio (3ab49b0)

    Parameters: a, b, complex arguments with Re(a) >= 0.5 and Re(b) >= 0.5.
    Returns: ln(Gamma(a)) - ln(Gamma(b)) as a complex.
    """
    # Both Lanczos series in one loop (C lines 86-93).
    a -= 1
    b -= 1
    xa = complex(LANCZOS_P[0])
    xb = complex(LANCZOS_P[0])
    for n in range(1, 9):
        xa += LANCZOS_P[n] / (a + float(n))
        xb += LANCZOS_P[n] / (b + float(n))

    # The difference of the logarithms; the 0.5*ln(2*pi) terms cancel (C lines 94-96).
    ta = a + 7.5
    tb = b + 7.5
    return (a+0.5)*cmath.log(ta) - (b+0.5)*cmath.log(tb) - ta + tb + cmath.log(xa) - cmath.log(xb)


# ---------------------------------------------------------------------------
# g_m_vals: Compute the g_m kernel values for the FAST-PT algorithm.
#
# Evaluates the ratio of Gamma functions:
#   g_m(mu, q, q_imag) = Gamma((mu+1+q+I*q_imag)/2) / Gamma((mu+1-q-I*q_imag)/2)
# for each frequency mode i, where q_imag = q_imag[i].
#
# This kernel appears in the Mellin-space representation of the FAST-PT
# convolution integrals. The mu parameter controls the spherical Bessel function
# order (mu = J + 0.5 for the J_abJ1J2Jk_ar terms), and q_real is the biasing exponent.
#
# Uses lngamma_ratio for numerical stability: the log of the Gamma ratio
# is computed in a single Lanczos pass (no overflow), then exponentiated.
# ---------------------------------------------------------------------------
def g_m_vals(mu: float, q_real: float, q_imag: np.ndarray, gm: np.ndarray, N: int) -> None:
    """The kernel g_m = Gamma((mu+1+q+i q_imag)/2) / Gamma((mu+1-q-i q_imag)/2) at each frequency q_imag[i].

    Translates: cfastpt/utils_complex_cfastpt.c#g_m_vals (3ab49b0)

    Parameters:
        mu: the order parameter (typically J + 0.5).
        q_real: the real part of the biasing exponent.
        q_imag: double array [N], the imaginary parts (Fourier frequencies).
        gm: complex array [N], written: the kernel values.
        N: the number of frequency modes.
    Returns: nothing (gm is written in place).
    """
    # The real parts of the two Gamma arguments (C lines 121-122).
    a_real = (mu + 1. + q_real) / 2.
    b_real = (mu + 1. - q_real) / 2.

    # The kernel at each frequency (C lines 123-127).
    # OpenMP: parallel for over i (C line 123)
    for i in range(N):
        qi = q_imag[i] / 2.
        gm[i] = cmath.exp(lngamma_ratio(a_real + 1j*qi, b_real - 1j*qi))


# ---------------------------------------------------------------------------
# gamma_ratios: Compute ratios of Gamma functions for the FFT-PT kernels.
#
# Evaluates g_l(nu, eta) = Gamma((l+nu+I*eta)/2) / Gamma((3+l-nu-I*eta)/2)
# for each frequency mode i, where eta = eta[i].
#
# These ratios appear in the spherical Bessel function decomposition of the
# FAST-PT integrals. The l parameter is the order of the spherical Bessel
# function, and nu is the biasing exponent.
#
# The computation uses lngamma_ratio to evaluate the log of the ratio
# in a single pass (shared Lanczos series loop, no overflow risk), then
# exponentiates once. This is both faster and more numerically stable
# than computing two separate lngamma calls.
# ---------------------------------------------------------------------------
def gamma_ratios(l: float, nu: float, eta: np.ndarray, gl: np.ndarray, N: int) -> None:
    """The ratio g_l = Gamma((l+nu+i eta)/2) / Gamma((3+l-nu-i eta)/2) at each frequency eta[i] (no caller).

    Translates: cfastpt/utils_complex_cfastpt.c#gamma_ratios (3ab49b0)

    Parameters:
        l: the spherical Bessel function's order (an integer, passed as a double).
        nu: the biasing exponent.
        eta: double array [N], the Fourier frequencies.
        gl: complex array [N], written: the Gamma ratios.
        N: the number of frequency modes.
    Returns: nothing (gl is written in place).
    """
    # The real parts of the two Gamma arguments (C lines 153-154).
    a_real = (l + nu) * 0.5
    b_real = (3. + l - nu) * 0.5

    # The ratio at each frequency (C lines 156-160).
    # OpenMP: parallel for over i (C line 156)
    for i in range(N):
        ei = eta[i] * 0.5
        gl[i] = cmath.exp(lngamma_ratio(a_real + 1j*ei, b_real - 1j*ei))


# ---------------------------------------------------------------------------
# f_z: Compute the f(z) kernel for the FFT-PT algorithm.
#
# Computes f(z) = sqrt(pi)/2 * 2^z * g_m(0.5, z_real - 0.5, z_imag)
# where z = z_real + I*z_imag[i] for each frequency mode i.
#
# This function evaluates the Fourier-space kernel needed by the FAST-PT
# convolution integrals. It combines two pieces:
#   1. g_m_vals(mu=0.5, q=z_real-0.5): ratio of Gamma functions
#      Gamma((mu+1+q+I*q_imag)/2) / Gamma((mu+1-q-I*q_imag)/2)
#      evaluated at each imaginary frequency z_imag[i].
#   2. The factor sqrt(pi)/2 * 2^z, where the power 2^z = exp(z * ln2)
#      is computed for complex z via cexp.
#
# The relationship between f_z and the original gamma_ratios formulation:
#   f_z encodes g_l = exp(z*ln2 + lngamma((l+z)/2) - lngamma((3+l-z)/2))
#   specialized to l=0, rewritten in terms of g_m_vals for efficiency.
# ---------------------------------------------------------------------------
def f_z(z_real: float, z_imag: np.ndarray, fz: np.ndarray, N: int) -> None:
    """The kernel f(z) = sqrt(pi)/2 * 2^z * g_m(0.5, z_real - 0.5; z_imag[i]), z = z_real + i z_imag[i].

    Translates: cfastpt/utils_complex_cfastpt.c#f_z (3ab49b0)

    Parameters:
        z_real: the real part of z (the C's comment: "the biasing exponent nu"; J_abl passes p + 1).
        z_imag: double array [N], the imaginary parts (Fourier frequencies).
        fz: complex array [N], written: the kernel values.
        N: the number of frequency modes.
    Returns: nothing (fz is written in place).
    """
    # Question (see the page): the C's comment calls z_real "the biasing exponent nu", while J_abl passes p + 1.

    # Step 1: Compute the Gamma-function ratio part.
    # g_m_vals with mu=0.5 and q_real=z_real-0.5 gives:
    #   fz[i] = Gamma((1.5 + z_real - 0.5 + I*z_imag[i]) / 2)
    #         / Gamma((1.5 - z_real + 0.5 - I*z_imag[i]) / 2)
    #         = Gamma((1 + z_real + I*z_imag[i]) / 2)
    #         / Gamma((2 - z_real - I*z_imag[i]) / 2)
    # (C lines 189-195).
    g_m_vals(0.5, z_real - 0.5, z_imag, fz, N)

    # Step 2: Multiply by the prefactor sqrt(pi)/2 * 2^z.
    # The 2^z = exp(z * ln2) factor arises from the change of variables
    # in the Hankel-like transform underlying FFT-PT.
    # M_LN2 = ln(2) from gsl/gsl_math.h, avoids recomputing log(2).
    # (C lines 197-207).
    sqrt_pi_2 = math.sqrt(math.pi) / 2.

    # OpenMP: parallel for over i (C line 203)
    for i in range(N):
        z = z_real + 1j*z_imag[i]
        fz[i] *= sqrt_pi_2 * cmath.exp(z * M_LN2)


# ---------------------------------------------------------------------------
# fftconvolve_real: Real-valued FFT convolution of in1 (length N1) and
# in2 (length N2), result in out (length N1+N2-1).
#
# Computes the linear (non-circular) convolution:
#   out[k] = sum_j  in1[j] * in2[k-j]
# using the convolution theorem: FFT(in1) * FFT(in2) -> IFFT -> out.
#
# Used by IA_ta (deltaE2 term) and IA_mix (B term) for the direct
# convolution integrals that don't go through J_abJ1J2Jk_ar.
#
# OPTIMIZATIONS (vs original fftconvolve_real):
# 1. Static caching of memory blocks and FFTW plans. The sizes N1 and N2
#    are always Nk and 2*Nk-1 (set by the IA kernel), so they never change
#    across calls. Plans and buffers are created once and reused.
# 2. Two template r2c plans + one c2r plan instead of creating/destroying
#    3 plans per call. The r2c plans use fftw_execute (same buffers), the
#    c2r plan uses fftw_execute_dft_c2r to write directly into 'out'.
# 3. Pre-zero-pad tails once at allocation time. Per-call memcpy only
#    writes the data portion; the zero-padded tail is untouched.
# 4. Eliminated the separate output array 'c' — the backward FFT writes
#    directly into the caller's 'out' buffer via fftw_execute_dft_c2r.
# ---------------------------------------------------------------------------

# Not thread-safe: uses static buffers/plans.
# STATIC CACHE: buffers and plans persist across calls.
# Rebuilt only if N1 or N2 change (which in practice never happens).
# (C lines 236-248.)
_fftconvolve_real_s_N1 = 0                 # cached input sizes
_fftconvolve_real_s_N2 = 0
_fftconvolve_real_s_Ntotal = 0             # N1 + N2 - 1 (output/FFT size)
_fftconvolve_real_s_Ncomplex = 0           # number of complex bins in r2c output
_fftconvolve_real_s_inv_Ntotal = 0.0       # 1.0 / Ntotal (IFFT normalization)
_fftconvolve_real_s_a = None               # real input buffers
_fftconvolve_real_s_b = None
_fftconvolve_real_s_a1 = None              # complex FFT output buffers
_fftconvolve_real_s_b1 = None
_fftconvolve_real_s_pa = None              # r2c plan: s_a -> s_a1
_fftconvolve_real_s_pb = None              # r2c plan: s_b -> s_b1
_fftconvolve_real_s_pc = None              # c2r plan: s_a1 -> out (template)


def fftconvolve_real(in1: np.ndarray, in2: np.ndarray, N1: int, N2: int, out: np.ndarray) -> None:
    """The linear convolution out[k] = sum_j in1[j] in2[k-j], of length N1 + N2 - 1, by zero-padded real FFTs.
    Keeps its buffers and plans between calls (not thread-safe).

    Translates: cfastpt/utils_complex_cfastpt.c#fftconvolve_real (3ab49b0)

    Parameters:
        in1: double array [N1], the first input.
        in2: double array [N2], the second input.
        N1, N2: their lengths.
        out: double array [N1 + N2 - 1], written: the convolution.
    Returns: nothing (out is written in place).
    """
    global _fftconvolve_real_s_N1, _fftconvolve_real_s_N2, _fftconvolve_real_s_Ntotal
    global _fftconvolve_real_s_Ncomplex, _fftconvolve_real_s_inv_Ntotal
    global _fftconvolve_real_s_a, _fftconvolve_real_s_b, _fftconvolve_real_s_a1, _fftconvolve_real_s_b1
    global _fftconvolve_real_s_pa, _fftconvolve_real_s_pb, _fftconvolve_real_s_pc

    # Rebuild if sizes changed (C lines 250-251).
    if _fftconvolve_real_s_N1 != N1 or _fftconvolve_real_s_N2 != N2:

        # Free old buffers and plans if they exist (C lines 253-262).
        if _fftconvolve_real_s_a is not None:
            fftw.fftw_destroy_plan(_fftconvolve_real_s_pa)
            fftw.fftw_destroy_plan(_fftconvolve_real_s_pb)
            fftw.fftw_destroy_plan(_fftconvolve_real_s_pc)
            # fftw_free(s_a): nothing in Python
            # fftw_free(s_b): nothing in Python
            # fftw_free(s_a1): nothing in Python
            # fftw_free(s_b1): nothing in Python

        # Cache sizes and normalization constant (C lines 264-270).
        _fftconvolve_real_s_N1 = N1
        _fftconvolve_real_s_N2 = N2
        _fftconvolve_real_s_Ntotal = N1 + N2 - 1
        # Number of complex bins in r2c output: floor(Ntotal/2) + 1
        _fftconvolve_real_s_Ncomplex = ((_fftconvolve_real_s_Ntotal + 1) // 2 if _fftconvolve_real_s_Ntotal % 2 == 1
                                        else _fftconvolve_real_s_Ntotal // 2 + 1)
        _fftconvolve_real_s_inv_Ntotal = 1.0 / float(_fftconvolve_real_s_Ntotal)

        # Allocate zero-padded real buffers (length Ntotal each).
        # in1 has N1 data points + (Ntotal-N1) zeros at the tail.
        # in2 has N2 data points + (Ntotal-N2) zeros at the tail.
        # (C lines 272-276; fftw_malloc.)
        _fftconvolve_real_s_a = np.empty(_fftconvolve_real_s_Ntotal)
        _fftconvolve_real_s_b = np.empty(_fftconvolve_real_s_Ntotal)

        # Allocate complex buffers for r2c FFT output (C lines 278-280; fftw_malloc).
        _fftconvolve_real_s_a1 = np.empty(_fftconvolve_real_s_Ncomplex, dtype=np.complex128)
        _fftconvolve_real_s_b1 = np.empty(_fftconvolve_real_s_Ncomplex, dtype=np.complex128)

        # Create FFTW plans:
        #   s_pa, s_pb: forward r2c, always applied to s_a/s_b -> s_a1/s_b1
        #   s_pc: backward c2r template, created with s_a1 -> s_a but applied
        #         via fftw_execute_dft_c2r to write into the caller's 'out'
        # (C lines 282-288).
        _fftconvolve_real_s_pa = fftw.fftw_plan_dft_r2c_1d(_fftconvolve_real_s_Ntotal, _fftconvolve_real_s_a,
                                                           _fftconvolve_real_s_a1, fftw.FFTW_ESTIMATE)
        _fftconvolve_real_s_pb = fftw.fftw_plan_dft_r2c_1d(_fftconvolve_real_s_Ntotal, _fftconvolve_real_s_b,
                                                           _fftconvolve_real_s_b1, fftw.FFTW_ESTIMATE)
        _fftconvolve_real_s_pc = fftw.fftw_plan_dft_c2r_1d(_fftconvolve_real_s_Ntotal, _fftconvolve_real_s_a1,
                                                           _fftconvolve_real_s_a, fftw.FFTW_ESTIMATE)

        # Pre-zero-pad the tails once. Per-call memcpy only overwrites the
        # data portion (indices 0..N1-1 and 0..N2-1), leaving zeros intact.
        # (C lines 290-293.)
        _fftconvolve_real_s_a[N1:_fftconvolve_real_s_Ntotal] = 0.0  # memset(s_a + N1, 0, ...)
        _fftconvolve_real_s_b[N2:_fftconvolve_real_s_Ntotal] = 0.0  # memset(s_b + N2, 0, ...)

    # Copy input data into the cached buffers (zero-padded tails untouched) (C lines 296-298).
    _fftconvolve_real_s_a[:N1] = in1[:N1]  # memcpy(s_a, in1, sizeof(double) * N1)
    _fftconvolve_real_s_b[:N2] = in2[:N2]  # memcpy(s_b, in2, sizeof(double) * N2)

    # Forward r2c FFTs: real input -> complex frequency domain (C lines 300-302).
    fftw.fftw_execute(_fftconvolve_real_s_pa)
    fftw.fftw_execute(_fftconvolve_real_s_pb)

    # Pointwise multiply in frequency domain (convolution theorem) (C lines 304-307).
    for i in range(_fftconvolve_real_s_Ncomplex):
        _fftconvolve_real_s_a1[i] *= _fftconvolve_real_s_b1[i]

    # Backward c2r FFT: complex frequency domain -> real output.
    # Uses fftw_execute_dft_c2r to write directly into caller's 'out'
    # buffer instead of an intermediate array.
    # (C lines 309-312.)
    fftw.fftw_execute_dft_c2r(_fftconvolve_real_s_pc, _fftconvolve_real_s_a1, out)

    # FFTW's backward transform is unnormalized — divide by Ntotal (C lines 314-317).
    for i in range(_fftconvolve_real_s_Ntotal):
        out[i] *= _fftconvolve_real_s_inv_Ntotal
