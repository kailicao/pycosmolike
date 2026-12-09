"""The FFTLog engine of the C version of FAST-PT: the one-loop perturbation-theory integrals, each a convolution of the
linear power spectrum with itself against a power-law kernel, evaluated by expanding the spectrum in complex power
laws of k and convolving with FFTs. Two entry points: J_abJ1J2Jk for the tensor terms of the intrinsic-alignment
(TATT) spectra, and J_abl for the scalar terms of the nonlinear galaxy-bias spectra.

Translates cfastpt/cfastpt.h and cfastpt/cfastpt.c (cocoa-cosmolike-core 3ab49b0). The header's struct fastpt_config
comes first (header lines 7-14); its declarations of J_abl and J_abJ1J2Jk (header lines 16-41) are the functions
below.

cfastpt.c includes <complex.h> before <fftw3.h> (C lines 4 and 7), so here FFTW's fftw_complex is C99's
`double complex`: the arrays of fftw_complex are complex128 arrays (not the (n, 2) float64 arrays of basics'
malloc2d_fftwc). fftw_malloc and malloc become NumPy allocation (np.empty, uninitialized as they leave it), the C's
variable-length arrays too; fftw_free and free become nothing. A pointer into a block (`base + 2*s_Ntotal`) is the
view from that offset (`base[2*s_Ntotal:]`). The functions' caches (C's static locals) are module variables
`_<function>_<name>`; the file-scope cache of get_cached_gm_abl keeps its C names.
"""

import math

import numpy as np

from pycosmolike._translated.lib import fftw
from pycosmolike._translated.lib import log
from pycosmolike._translated.cfastpt import utils_complex_cfastpt


# ---------------------------------------------------------------------------
# The header (header lines 7-14)
# ---------------------------------------------------------------------------
class fastpt_config:
    """The FFTLog setup shared by J_abl and J_abJ1J2Jk: padding, extrapolation, window width, and J_abl's nu.

    Translates: cfastpt/cfastpt.h#fastpt_config (3ab49b0)
    """

    def __init__(self) -> None:
        # Fields (header lines 7-14).
        self.nu: float = 0.0              # only used in scalar; in tensor, nu1,nu2 are computed by alpha,beta
        self.c_window_width: float = 0.0
        self.N_pad: int = 0
        self.N_extrap_low: int = 0
        self.N_extrap_high: int = 0


# -----------------------------------------------------------------------------
# IA --------------------------------------------------------------------------
# -----------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# next_fft_size: Round up n to the next "FFT-friendly" number whose only
# prime factors are 2, 3, 5, or 7.
#
# The FFT algorithm works by recursively splitting a size-N transform into
# smaller sub-transforms based on N's prime factorization.
# FFTW has highly optimized, SIMD-vectorized "codelets" for small prime factors
# (2, 3, 5, 7), making these splits very fast.
#
# When N has a large prime factor p, FFTW cannot split it efficiently and
# must fall back to generic algorithms, which are slower and cannot be vectorized.

# For example:
#   N = 10240 = 2^11 × 5  → 11 radix-2 stages + 1 radix-5 stage, all fast
#   N = 10201 = 101 × 101 → two levels of prime-101 sub-transforms, slow
#
# Padding to a slightly larger FFT-friendly size does not affect the convolution
# result: the extra elements are zeros, and we read the same output indices
# regardless of the padded size.
# ---------------------------------------------------------------------------
def next_fft_size(n: int) -> int:
    """The smallest n' >= n whose only prime factors are 2, 3, 5, and 7 (it may be odd).

    Translates: cfastpt/cfastpt.c#next_fft_size (3ab49b0)

    Parameters: n, a positive integer.
    Returns: n'.
    """
    # Divide out 2, 3, 5, 7; stop when nothing is left, else try n + 1 (C lines 46-54).
    while True:
        m = n
        while m % 2 == 0: m //= 2
        while m % 3 == 0: m //= 3
        while m % 5 == 0: m //= 5
        while m % 7 == 0: m //= 7
        if m == 1: return n
        n += 1
    return n  # never reached (C line 55)


# ---------------------------------------------------------------------------
# J_abJ1J2Jk: Core FAST-PT computation engine
# ---------------------------------------------------------------------------
# Name breakdown
#   J        The function computes J-type integrals involving angular
#              momentum coupling via Wigner 3-j and 6-j symbols
#   a, b     The two biasing exponents alpha and beta, which control the
#              power-law debiasing: fb1 = f / x^(-2-alpha), fb2 = f / x^(-2-beta)
#   J1,J2,Jk The angular momentum quantum numbers in the recoupling scheme:
#              J1 couples (l, l2), J2 couples (l1, l), Jk couples (l1, l2).
#              These index the Gamma-ratio kernels g_m(J) that encode the
#              spherical Bessel function content
#
# Convolution integrals using the FFT-based algorithm. Each term is specified by
# (alpha, beta, J1, J2, Jk). Result for term i is stored in Fy[i][0..N_original-1].
#
# This function is called once per cosmology evaluation, always with the
# same k grid and config but different fx (power spectrum).
# The implementation exploits this by caching everything that doesn't depend on fx.
#
# ALGORITHM PER TERM
#   1. Multiply precomputed windowed FFT(fb) by g_m(J) -> a, b
#   2. FFT(a) -> a1,  FFT(b) -> b1           (2 FFTs)
#   3. Pointwise multiply: a1 *= b1
#   4. IFFT(a1) -> cv                         (1 FFT)
#   5. cv * conj(g_m(Jk)) / Ntotal -> out_vary
#   6. IFFT(out_vary) -> out_ifft             (1 FFT)
#   7. Extract and normalize: Fy = out_ifft * pi^(3/2)/8 / x
# ---------------------------------------------------------------------------

# The size of the kernel cache, indexed by J (C line 111: a #define inside J_abJ1J2Jk).
GM_J_MAX = 16

# STATIC CACHE of J_abJ1J2Jk (C lines 106-158). These variables persist across calls. Everything is rebuilt only when
# N changes (which in practice means only on the very first call).
# Cached padded size and derived constants
_J_abJ1J2Jk_s_N = 0
_J_abJ1J2Jk_s_Ntotal = 0           # next_fft_size(2*N + 1) (convolution output size)
_J_abJ1J2Jk_s_Nterms_alloc = 0
_J_abJ1J2Jk_s_c2r_size = 0         # 2N
_J_abJ1J2Jk_s_Ncut = 0             # number of c_window tapering points
_J_abJ1J2Jk_s_eta_len = 0          # halfN + 1 (positive-frequency count)
_J_abJ1J2Jk_s_tau_len = 0          # N + 1
# Frequency grids (depend only on N and dlnx)
_J_abJ1J2Jk_s_eta_m = None         # eta_m[i] = 2*pi*i / (dlnx*N), i=0..halfN
_J_abJ1J2Jk_s_tau_l = None         # tau_l[i] = 2*pi*i / (dlnx*N), i=0..N
# Precomputed c_window weights: tapering function applied to the
# high-frequency end of the FFT output to suppress ringing.
_J_abJ1J2Jk_s_c_win = None
# Cached padded k grid: x_full is deterministic from k_min/k_max/N,
# so we compute it once and reuse. Only f_unbias changes per call.
_J_abJ1J2Jk_s_x_full = None
# g_m_vals cache: indexed directly by J value (0..GM_J_MAX-1).
_J_abJ1J2Jk_s_gm_eta = np.full(GM_J_MAX, None, dtype=object)  # g_m for eta frequencies
_J_abJ1J2Jk_s_gm_tau = np.full(GM_J_MAX, None, dtype=object)  # g_m for tau frequencies
_J_abJ1J2Jk_s_gm_valid = np.zeros(GM_J_MAX, dtype=np.int32)   # 1 if cached, 0 if not
# Contiguous memory blocks (allocated for exact Nterms on first call):
#   s_dbl_block:  out_ifft arrays, 2*N doubles per term (c2r FFT output)
#   s_fft_block2: out_vary arrays, (N+1) complex per term (c2r FFT input)
#   s_fft_block3: a/b/a1/b1/cv, 5*Ntotal complex per term
_J_abJ1J2Jk_s_dbl_block = None
_J_abJ1J2Jk_s_fft_block2 = None
_J_abJ1J2Jk_s_fft_block3 = None
# Template FFTW plans: 5 templates instead of hundreds of per-term plans.
#   s_plan_pa:   FFT forward,  size Ntotal (a -> a1)
#   s_plan_pb:   FFT forward,  size Ntotal (b -> b1)
#   s_plan_pc:   FFT backward, size Ntotal (a1 -> cv)
#   s_plan_back: c2r backward, size 2*N    (out_vary -> out_ifft)
#   s_plan_r2c:  r2c forward,  size N      (fb_tmp -> fft_tmp, alpha/beta)
_J_abJ1J2Jk_s_plan_pa = None
_J_abJ1J2Jk_s_plan_pb = None
_J_abJ1J2Jk_s_plan_pc = None
_J_abJ1J2Jk_s_plan_back = None
_J_abJ1J2Jk_s_plan_r2c = None
# The grid of the last call, for the defensive check (C line 183, statics of an inner block).
_J_abJ1J2Jk_s_x0 = 0.0
_J_abJ1J2Jk_s_dlnx = 0.0


def J_abJ1J2Jk(x: np.ndarray, fx: np.ndarray, N: int, alpha: np.ndarray, beta: np.ndarray, J1: np.ndarray,
               J2: np.ndarray, Jk: np.ndarray, Nterms: int, config: fastpt_config, Fy: np.ndarray) -> None:
    """The tensor FFTLog integrals of the TATT spectra, one output array per term (alpha, beta, J1, J2, Jk).

    Translates: cfastpt/cfastpt.c#J_abJ1J2Jk (3ab49b0)

    Parameters:
        x: double array [N], the input k grid (log-spaced wavenumbers).
        fx: double array [N], the input power spectrum P(k) (changes each call).
        N: the number of input k points (before padding).
        alpha: int array [Nterms], biasing exponent 1 per term: nu1 = -2 - alpha[i].
        beta: int array [Nterms], biasing exponent 2 per term: nu2 = -2 - beta[i].
        J1, J2, Jk: int arrays [Nterms], the angular momentum couplings (they index the g_m cache).
        Nterms: the number of terms.
        config: the padding and windowing setup (config.nu is not read).
        Fy: double array [Nterms][N], written: Fy[i][j] the result for term i at k-point j.
    Returns: nothing (Fy is written in place).
    """
    global _J_abJ1J2Jk_s_N, _J_abJ1J2Jk_s_Ntotal, _J_abJ1J2Jk_s_Nterms_alloc, _J_abJ1J2Jk_s_c2r_size
    global _J_abJ1J2Jk_s_Ncut, _J_abJ1J2Jk_s_eta_len, _J_abJ1J2Jk_s_tau_len
    global _J_abJ1J2Jk_s_eta_m, _J_abJ1J2Jk_s_tau_l, _J_abJ1J2Jk_s_c_win, _J_abJ1J2Jk_s_x_full
    global _J_abJ1J2Jk_s_dbl_block, _J_abJ1J2Jk_s_fft_block2, _J_abJ1J2Jk_s_fft_block3
    global _J_abJ1J2Jk_s_plan_pa, _J_abJ1J2Jk_s_plan_pb, _J_abJ1J2Jk_s_plan_pc
    global _J_abJ1J2Jk_s_plan_back, _J_abJ1J2Jk_s_plan_r2c
    global _J_abJ1J2Jk_s_x0, _J_abJ1J2Jk_s_dlnx

    # typedef fftw_complex fftwc (C line 105): a complex128 element here.

    # ---------------------------------------------------------------------------
    # PARAMETER SETUP (C lines 160-177)
    # ---------------------------------------------------------------------------
    N_original = N
    N_pad = config.N_pad
    N_extrap_low = config.N_extrap_low
    N_extrap_high = config.N_extrap_high

    # Pad N: zero-padding + extrapolation regions on both sides
    N += (2*N_pad + N_extrap_low + N_extrap_high)

    if N % 2:
        log.log_fatal("J_abJ1J2Jk_ar: Please use even number of x !")
        raise SystemExit(1)
    halfN = N // 2
    x0 = x[0]
    dlnx = math.log(x[1] / x0)  # log-spacing of input k array

    # Defensive check: if the k grid changed (different x0 or spacing) but
    # N stayed the same, the cached x_full/eta_m/tau_l are stale. Force a
    # full cache rebuild by resetting s_N, which triggers the one-time setup.
    # (C lines 179-190.)
    if (_J_abJ1J2Jk_s_N == N and (abs(_J_abJ1J2Jk_s_x0 - x0) > 1e-14 * abs(x0) or
            abs(_J_abJ1J2Jk_s_dlnx - dlnx) > 1e-14 * abs(dlnx))):
        _J_abJ1J2Jk_s_N = 0  # force rebuild
    _J_abJ1J2Jk_s_x0 = x0
    _J_abJ1J2Jk_s_dlnx = dlnx

    # ---------------------------------------------------------------------------
    # ONE-TIME SETUP (first call, or if N changes)
    #
    # Allocates memory, creates plans, precomputes grids/weights/x_full.
    # Everything here is reused on all subsequent calls since only fx
    # (the power spectrum) changes between cosmology evaluations.
    # (C lines 192-388.)
    # ---------------------------------------------------------------------------
    if (_J_abJ1J2Jk_s_N != N) or (_J_abJ1J2Jk_s_Nterms_alloc != Nterms):
        # Free the old cache (C lines 201-227).
        if _J_abJ1J2Jk_s_eta_m is not None:
            # free(s_eta_m): nothing in Python
            _J_abJ1J2Jk_s_eta_m = None
            # free(s_tau_l): nothing in Python
            _J_abJ1J2Jk_s_tau_l = None
            # free(s_c_win): nothing in Python
            _J_abJ1J2Jk_s_c_win = None
            # free(s_x_full): nothing in Python
            _J_abJ1J2Jk_s_x_full = None
        for j in range(GM_J_MAX):
            if _J_abJ1J2Jk_s_gm_valid[j]:
                # free(s_gm_eta[j]): nothing in Python
                _J_abJ1J2Jk_s_gm_eta[j] = None
                # free(s_gm_tau[j]): nothing in Python
                _J_abJ1J2Jk_s_gm_tau[j] = None
            _J_abJ1J2Jk_s_gm_valid[j] = 0
        if _J_abJ1J2Jk_s_dbl_block is not None:
            # free(s_dbl_block): nothing in Python
            _J_abJ1J2Jk_s_dbl_block = None
            # fftw_free(s_fft_block2): nothing in Python
            _J_abJ1J2Jk_s_fft_block2 = None
            # fftw_free(s_fft_block3): nothing in Python
            _J_abJ1J2Jk_s_fft_block3 = None
        if _J_abJ1J2Jk_s_plan_pa is not None:
            fftw.fftw_destroy_plan(_J_abJ1J2Jk_s_plan_pa)
            fftw.fftw_destroy_plan(_J_abJ1J2Jk_s_plan_pb)
            fftw.fftw_destroy_plan(_J_abJ1J2Jk_s_plan_pc)
            fftw.fftw_destroy_plan(_J_abJ1J2Jk_s_plan_back)
        if _J_abJ1J2Jk_s_plan_r2c is not None:
            fftw.fftw_destroy_plan(_J_abJ1J2Jk_s_plan_r2c)

        # -------------------------------------------------------------------------
        # s_Ntotal = 2*N + 1 is the size of the complex-to-complex FFT used
        # in the convolution step. The convolution inputs a and b each have
        # N+1 complex elements (indices 0..N, representing the positive and
        # negative frequency modes plus the zero-padding). The linear (non-
        # circular) convolution of two arrays of length N+1 produces an output
        # of length (N+1) + (N+1) - 1 = 2*N + 1. This is the standard
        # zero-padded FFT convolution size that avoids wrap-around aliasing.
        # (C lines 229-252.)
        # -------------------------------------------------------------------------
        _J_abJ1J2Jk_s_N = N

        _J_abJ1J2Jk_s_Nterms_alloc = Nterms  # make sure the number of terms (in IA) is the same

        # Pad c2c convolution size to the next FFT-friendly number (only small
        # prime factors). E.g., 10201 = 101^2 → 10240 = 2^11 × 5, giving 3-5x
        # faster FFTs. Safe because the extra entries are time-domain zeros that
        # don't affect the linear convolution result.
        _J_abJ1J2Jk_s_Ntotal = next_fft_size(2*N + 1)

        # c2r size is NOT padded — zero-padding in the frequency domain would
        # add spurious high-frequency components and change the reconstruction.
        # 2*N = 10200 = 2^3 × 3 × 5^2 × 17, which FFTW handles reasonably well.
        _J_abJ1J2Jk_s_c2r_size = 2*N

        # -------------------------------------------------------------------------
        # Frequency grids for the log-Fourier transform.
        #
        # FAST-PT works in log-space: the input k array is log-spaced with spacing
        # dlnx = ln(k[1]/k[0]). The FFT of a function on this log-grid produces
        # Fourier modes at discrete frequencies eta_m and tau_l.
        #
        # eta_m[m] = 2*pi*m / (dlnx * N) for m = 0, 1, ..., halfN
        #   The positive Fourier frequencies of the biased input arrays (fb1, fb2)
        #   They are used as the imaginary argument to g_m_vals when computing the
        #   Gamma-ratio kernels for J1/J2. Only m >= 0 modes are stored since the
        #   input is real-valued (negative freq. follow from conjugate symmetry).
        #
        # tau_l[l] = 2*pi*l / (dlnx * N) for l = 0, 1, ..., N
        #   The Fourier freq. of the convolution output. They are used as the imaginary
        #   argument to g_m_vals when computing the Gamma-ratio kernel for Jk (the
        #   third angular momentum in the recoupling scheme). The output has N+1 modes
        #   b/c the convolution of 2 length-N sequences produces a longer result.
        # (C lines 254-282.)
        # -------------------------------------------------------------------------
        _J_abJ1J2Jk_s_eta_len = halfN + 1
        _J_abJ1J2Jk_s_tau_len = N + 1
        _J_abJ1J2Jk_s_eta_m = np.empty(_J_abJ1J2Jk_s_eta_len)
        _J_abJ1J2Jk_s_tau_l = np.empty(_J_abJ1J2Jk_s_tau_len)
        for i in range(_J_abJ1J2Jk_s_eta_len):
            _J_abJ1J2Jk_s_eta_m[i] = 2*math.pi / dlnx / N * i
        for i in range(_J_abJ1J2Jk_s_tau_len):
            _J_abJ1J2Jk_s_tau_l[i] = 2.*math.pi / dlnx / N * i

        # -------------------------------------------------------------------------
        # c_window weights: smooth tapering applied to the high-frequency end
        # of the FFT output before convolution.
        #
        # Without tapering, the sharp truncation at the Nyquist frequency causes ringing
        # artifacts in the convolution result. The c_window smoothly rolls off the
        # FFT coefficients near the Nyquist freq. to suppress this.
        #
        # The window function is: W(i) = i/Ncut - sin(2*pi*i/Ncut) / (2*pi)
        # which satisfies W(0) = 0 (fully suppressed at Nyquist) and W(Ncut) = 1
        # (no tapering below the cutoff). The sin term makes the transition smooth
        # (continuous first derivative at both ends).
        #
        # Ncut = halfN * c_window_width determines how many high-frequency modes are
        # tapered. A typical value c_window_width = 0.65 means the top 65% of freq.
        # are untouched, and the remaining 35% near Nyquist are smoothly rolled off
        #
        # The weights are applied in reverse order to the FFT output:
        #   out[halfN - i] *= c_win[i]
        # so c_win[0] multiplies the Nyquist frequency (strongest suppression)
        # and c_win[Ncut] multiplies the cutoff frequency (no suppression).
        # (C lines 284-310.)
        # -------------------------------------------------------------------------
        # `cfastpt/cfastpt.c`, suspected bug 5 (and question 1): the comment above has 65% untouched; the code tapers
        # the 65% nearest Nyquist.
        _J_abJ1J2Jk_s_Ncut = int(halfN * config.c_window_width)
        _J_abJ1J2Jk_s_c_win = np.empty(_J_abJ1J2Jk_s_Ncut + 1)
        for i in range(_J_abJ1J2Jk_s_Ncut + 1):
            _J_abJ1J2Jk_s_c_win[i] = (float(i) / _J_abJ1J2Jk_s_Ncut
                                      - 1./(2.*math.pi) * math.sin(2.*i*math.pi / _J_abJ1J2Jk_s_Ncut))

        # -------------------------------------------------------------------------
        # Cached x_full (padded k grid)
        # The k grid is deterministic from k_min/k_max/N, so x_full never changes.
        # The per-call work only rebuilds f_unbias (which changing power spectrum fx).
        # (C lines 312-337.)
        # -------------------------------------------------------------------------
        _J_abJ1J2Jk_s_x_full = np.empty(N)

        for i in range(N_pad):
            _J_abJ1J2Jk_s_x_full[i] = math.exp(math.log(x0) + (i - N_pad - N_extrap_low) * dlnx)
            _J_abJ1J2Jk_s_x_full[N-1-i] = math.exp(math.log(x0) + (N-1-i - N_pad - N_extrap_low) * dlnx)

        if N_extrap_low:
            for i in range(N_pad, N_pad + N_extrap_low):
                _J_abJ1J2Jk_s_x_full[i] = math.exp(math.log(x0) + (i - N_pad - N_extrap_low) * dlnx)

        for i in range(N_pad + N_extrap_low, N_pad + N_extrap_low + N_original):
            _J_abJ1J2Jk_s_x_full[i] = x[i - N_pad - N_extrap_low]

        if N_extrap_high:
            for i in range(N - N_pad - N_extrap_high, N - N_pad):
                _J_abJ1J2Jk_s_x_full[i] = math.exp(math.log(x[N_original-1])
                                                   + (i - N_pad - N_extrap_low - N_original) * dlnx)

        # -------------------------------------------------------------------------
        # Template r2c plan for alpha/beta forward FFTs (Created with tmp arrays)
        # fftw_execute_dft_r2c applies it to the actual fb_tmp/fft_tmp arrays later
        # (C lines 339-349.)
        # -------------------------------------------------------------------------
        tmp_in = np.empty(N)                                    # fftw_malloc
        tmp_out = np.empty(halfN + 1, dtype=np.complex128)      # fftw_malloc
        _J_abJ1J2Jk_s_plan_r2c = fftw.fftw_plan_dft_r2c_1d(N, tmp_in, tmp_out, fftw.FFTW_ESTIMATE)
        # fftw_free(tmp_in): nothing in Python
        tmp_in = None
        # fftw_free(tmp_out): nothing in Python
        tmp_out = None

        # -------------------------------------------------------------------------
        # Contiguous memory blocks for Nterms ---
        #   s_dbl_block:  Nterms * 2*N doubles    (out_ifft, c2r output)
        #   s_fft_block2: Nterms * (N+1) complex  (out_vary, c2r input)
        #   s_fft_block3: Nterms * 5*Ntotal complex (a, b, a1, b1, cv)
        # (C lines 351-359.)
        # -------------------------------------------------------------------------
        _J_abJ1J2Jk_s_dbl_block = np.empty(Nterms * _J_abJ1J2Jk_s_c2r_size)
        _J_abJ1J2Jk_s_fft_block2 = np.empty(Nterms * (_J_abJ1J2Jk_s_c2r_size//2 + 1), dtype=np.complex128)
        _J_abJ1J2Jk_s_fft_block3 = np.empty(Nterms * 5 * _J_abJ1J2Jk_s_Ntotal, dtype=np.complex128)

        # -------------------------------------------------------------------------
        # 4 template plans using first term's arrays as prototypes
        # fftw_execute_dft applies the same algorithm to any term's arrays.
        # (C lines 361-376.)
        # -------------------------------------------------------------------------
        base0 = _J_abJ1J2Jk_s_fft_block3

        _J_abJ1J2Jk_s_plan_pa = fftw.fftw_plan_dft_1d(_J_abJ1J2Jk_s_Ntotal, base0,
                                                      base0[2*_J_abJ1J2Jk_s_Ntotal:], fftw.FFTW_FORWARD,
                                                      fftw.FFTW_ESTIMATE)

        _J_abJ1J2Jk_s_plan_pb = fftw.fftw_plan_dft_1d(_J_abJ1J2Jk_s_Ntotal, base0[_J_abJ1J2Jk_s_Ntotal:],
                                                      base0[3*_J_abJ1J2Jk_s_Ntotal:], fftw.FFTW_FORWARD,
                                                      fftw.FFTW_ESTIMATE)

        _J_abJ1J2Jk_s_plan_pc = fftw.fftw_plan_dft_1d(_J_abJ1J2Jk_s_Ntotal, base0[2*_J_abJ1J2Jk_s_Ntotal:],
                                                      base0[4*_J_abJ1J2Jk_s_Ntotal:], fftw.FFTW_BACKWARD,
                                                      fftw.FFTW_ESTIMATE)

        _J_abJ1J2Jk_s_plan_back = fftw.fftw_plan_dft_c2r_1d(_J_abJ1J2Jk_s_c2r_size, _J_abJ1J2Jk_s_fft_block2,
                                                            _J_abJ1J2Jk_s_dbl_block, fftw.FFTW_ESTIMATE)

        # -------------------------------------------------------------------------
        # Pre-zero-pad a and b tails for all terms
        # The convolution requires zero-padding from index N+1 to Ntotal-1.
        # Done once here; the main loop only writes indices 0..N.
        # (C lines 378-387.)
        # -------------------------------------------------------------------------
        for i in range(Nterms):
            base = _J_abJ1J2Jk_s_fft_block3[i * 5 * _J_abJ1J2Jk_s_Ntotal:]
            base[N+1:_J_abJ1J2Jk_s_Ntotal] = 0.0                                                # a tail
            base[_J_abJ1J2Jk_s_Ntotal + (N+1):_J_abJ1J2Jk_s_Ntotal + _J_abJ1J2Jk_s_Ntotal] = 0.0  # b tail

    # ---------------------------------------------------------------------------
    # CACHE g_m_vals FOR UNIQUE J VALUES
    #
    # g_m_vals computes Gamma-ratio arrays involving lngamma evaluations
    # over halfN+1 or N+1 points. J values are small integers (0-8 typically)
    # that repeat across terms. Each unique J is computed once and cached
    # forever (until N changes).
    # (C lines 390-410.)
    # ---------------------------------------------------------------------------
    # `cfastpt/cfastpt.c`, suspected bug 4: J is not checked against GM_J_MAX; a J >= 16 writes past the arrays in C.
    # Python raises an IndexError there instead.
    for i in range(Nterms):
        js = np.array([J1[i], J2[i], Jk[i]], dtype=np.int32)
        for k in range(3):
            j = int(js[k])
            if not _J_abJ1J2Jk_s_gm_valid[j]:
                _J_abJ1J2Jk_s_gm_eta[j] = np.empty(_J_abJ1J2Jk_s_eta_len, dtype=np.complex128)
                _J_abJ1J2Jk_s_gm_tau[j] = np.empty(_J_abJ1J2Jk_s_tau_len, dtype=np.complex128)
                utils_complex_cfastpt.g_m_vals(j + 0.5, -0.5, _J_abJ1J2Jk_s_eta_m, _J_abJ1J2Jk_s_gm_eta[j],
                                               _J_abJ1J2Jk_s_eta_len)
                utils_complex_cfastpt.g_m_vals(j + 0.5, -0.5, _J_abJ1J2Jk_s_tau_l, _J_abJ1J2Jk_s_gm_tau[j],
                                               _J_abJ1J2Jk_s_tau_len)
                _J_abJ1J2Jk_s_gm_valid[j] = 1

    # ---------------------------------------------------------------------------
    # BUILD f_unbias (PER-CALL: changes each evaluation because fx changes)
    #
    # x_full is cached (deterministic from k grid), so only f_unbias needs
    # rebuilding. The padded array has:
    #   - Zero-padding at both ends (N_pad on each side)
    #   - Log-extrapolation regions beyond the original data
    #   - Original fx data in the middle
    # (C lines 412-453.)
    # ---------------------------------------------------------------------------
    f_unbias = np.empty(N)

    for i in range(N_pad):  # Zero-padding at both ends
        f_unbias[i] = 0.
        f_unbias[N-1-i] = 0.

    if N_extrap_low:  # Low-side log-extrapolation
        sign = 1 if (fx[0] > 0) else -1

        dlnf_low = math.log(fx[1] / fx[0])

        for i in range(N_pad, N_pad + N_extrap_low):
            f_unbias[i] = sign * math.exp(math.log(fx[0]*sign)
                                          + (i - N_pad - N_extrap_low) * dlnf_low)

    # Copy original data into the middle
    for i in range(N_pad + N_extrap_low, N_pad + N_extrap_low + N_original):
        f_unbias[i] = fx[i - N_pad - N_extrap_low]

    if N_extrap_high:  # High-side log-extrapolation
        sign = 1 if (fx[N_original-1] > 0) else -1

        dlnf_high = math.log(fx[N_original-1] / fx[N_original-2])

        for i in range(N - N_pad - N_extrap_high, N - N_pad):
            f_unbias[i] = sign * math.exp(math.log(fx[N_original-1]*sign)
                                          + (i - N_pad - N_extrap_low - N_original) * dlnf_high)

    # ---------------------------------------------------------------------------
    # PRECOMPUTE WINDOWED FFTs FOR UNIQUE ALPHA/BETA VALUES
    #
    # In the original code, each term i computed two biased arrays:
    #   fb1[i] = f_unbias / x^nu1   where nu1 = -2 - alpha[i]
    #   fb2[i] = f_unbias / x^nu2   where nu2 = -2 - beta[i]
    # then forward-FFT'd each one and applied c_window. This was done
    # inside the per-term loop, resulting in 2*Nterms forward FFTs.
    #
    # Key insight: fb1 depends only on alpha (not on J1, J2, Jk, or beta),
    # and fb2 depends only on beta (not on J1, J2, Jk, or alpha). The J
    # values only enter later when fb is multiplied by the g_m(J) Gamma
    # ratios. So if multiple terms share the same alpha, their fb1 arrays
    # are identical — we can compute the FFT once and reuse it.
    #
    # Procedure:
    #   1. Find unique alpha values → compute FFT(fb) + c_window once each
    #   2. Find unique beta values  → same
    #   3. Each term looks up its precomputed result by index
    # (C lines 455-505.)
    # ---------------------------------------------------------------------------
    unique_alpha = np.empty(Nterms, dtype=np.int32)
    n_unique_alpha = 0
    for i in range(Nterms):
        found = 0

        for j in range(n_unique_alpha):
            if unique_alpha[j] == alpha[i]:
                found = 1
                break
        if not found:
            unique_alpha[n_unique_alpha] = alpha[i]
            n_unique_alpha += 1

    unique_beta = np.empty(Nterms, dtype=np.int32)
    n_unique_beta = 0
    for i in range(Nterms):
        found = 0

        for j in range(n_unique_beta):
            if unique_beta[j] == beta[i]:
                found = 1
                break
        if not found:
            unique_beta[n_unique_beta] = beta[i]
            n_unique_beta += 1

    # Allocate storage for precomputed windowed FFT results (C lines 507-510; fftw_malloc).
    fft_small = halfN + 1
    fft_alpha = np.empty(n_unique_alpha*fft_small, dtype=np.complex128)
    fft_beta = np.empty(n_unique_beta*fft_small, dtype=np.complex128)

    # Temporary arrays for forward FFT (stack-allocated).
    # Uses cached s_plan_r2c template plan via fftw_execute_dft_r2c.
    # (C lines 512-515.)
    fb_tmp = np.empty(N)
    fft_tmp = np.empty(fft_small, dtype=np.complex128)

    # Compute windowed FFT for each unique alpha value:
    #   1. Bias: fb_tmp[i] = f_unbias[i] / x_full[i]^nu,  where nu = -2 - alpha
    #   2. Forward r2c FFT (using cached template plan, no plan creation)
    #   3. Apply c_window tapering to suppress high-frequency ringing
    #   4. Store result for lookup by all terms sharing this alpha
    # (C lines 517-541.)
    for u in range(n_unique_alpha):
        nu = -2. - unique_alpha[u]

        for i in range(N):
            # Bias: fb_tmp[i] = f_unbias[i] / x_full[i]^nu,  where nu = -2 - alpha
            fb_tmp[i] = f_unbias[i] / math.pow(_J_abJ1J2Jk_s_x_full[i], nu)

        fftw.fftw_execute_dft_r2c(_J_abJ1J2Jk_s_plan_r2c, fb_tmp, fft_tmp)  # 2. Forward r2c FFT

        # Apply c_window tapering to suppress high-frequency ringing
        for i in range(_J_abJ1J2Jk_s_Ncut + 1):
            fft_tmp[halfN-i] *= _J_abJ1J2Jk_s_c_win[i]

        # Copy the windowed FFT result from the temporary buffer into the
        # fft_alpha storage at the slot for unique alpha index u.
        # memcpy(dest, src, nbytes) copies fft_small complex values contiguously.
        fft_alpha[u*fft_small:u*fft_small + fft_small] = fft_tmp[:fft_small]

    # Same for each unique beta value (fb2 depends only on beta, not alpha or J) (C lines 543-560).
    for u in range(n_unique_beta):
        nu = -2. - unique_beta[u]
        for i in range(N):
            fb_tmp[i] = f_unbias[i] / math.pow(_J_abJ1J2Jk_s_x_full[i], nu)

        fftw.fftw_execute_dft_r2c(_J_abJ1J2Jk_s_plan_r2c, fb_tmp, fft_tmp)

        for i in range(_J_abJ1J2Jk_s_Ncut + 1):
            fft_tmp[halfN-i] *= _J_abJ1J2Jk_s_c_win[i]

        # Copy the windowed FFT result from the temporary buffer into the
        # fft_beta storage at the slot for unique beta index u.
        # memcpy(dest, src, nbytes) copies fft_small complex values contiguously.
        fft_beta[u*fft_small:u*fft_small + fft_small] = fft_tmp[:fft_small]

    # Build lookup: for each term, which unique alpha/beta index to use (C lines 562-574).
    idx_alpha = np.empty(Nterms, dtype=np.int32)
    for i in range(Nterms):
        for u in range(n_unique_alpha):
            if unique_alpha[u] == alpha[i]: idx_alpha[i] = u
    idx_beta = np.empty(Nterms, dtype=np.int32)
    for i in range(Nterms):
        for u in range(n_unique_beta):
            if unique_beta[u] == beta[i]: idx_beta[i] = u

    # --------------------------------------------------------------------------
    # DERIVE POINTER ARRAYS from cached contiguous blocks.
    #
    # The static blocks (s_dbl_block, s_fft_block2, s_fft_block3) are large
    # contiguous allocations that hold all per-term working arrays. Instead
    # of malloc'ing each array individually, we carve them out of the
    # pre-allocated blocks using pointer arithmetic.
    #
    # s_dbl_block layout (doubles, stride = 2*N per term):
    #   out_ifft[i] = s_dbl_block + i * 2*N
    #   (real-valued output of the final c2r IFFT, length 2*N)
    #
    # s_fft_block2 layout (fftw_complex, stride = N+1 per term):
    #   out_vary[i] = s_fft_block2 + i * (N+1)
    #   (complex input to the final c2r IFFT, length N+1)
    #
    # s_fft_block3 layout (fftw_complex, stride = 5*Ntotal per term):
    #   a[i]  = base + 0*Ntotal   convolution input 1 (from alpha/gl1)
    #   b[i]  = base + 1*Ntotal   convolution input 2 (from beta/gl2)
    #   a1[i] = base + 2*Ntotal   FFT(a) output, then overwritten by a1 *= b1
    #   b1[i] = base + 3*Ntotal   FFT(b) output
    #   cv[i] = base + 4*Ntotal   IFFT(a1*b1) convolution result
    # (C lines 576-616; the pointer arrays are lists of views.)
    # --------------------------------------------------------------------------
    out_ifft = [None] * Nterms
    out_vary = [None] * Nterms
    a = [None] * Nterms; b = [None] * Nterms; a1 = [None] * Nterms; b1 = [None] * Nterms; cv = [None] * Nterms
    for i in range(Nterms):
        out_ifft[i] = _J_abJ1J2Jk_s_dbl_block[i * _J_abJ1J2Jk_s_c2r_size:]
        out_vary[i] = _J_abJ1J2Jk_s_fft_block2[i * (_J_abJ1J2Jk_s_c2r_size//2 + 1):]
        base = _J_abJ1J2Jk_s_fft_block3[i * 5 * _J_abJ1J2Jk_s_Ntotal:]
        a[i] = base
        b[i] = base[_J_abJ1J2Jk_s_Ntotal:]
        a1[i] = base[2*_J_abJ1J2Jk_s_Ntotal:]
        b1[i] = base[3*_J_abJ1J2Jk_s_Ntotal:]
        cv[i] = base[4*_J_abJ1J2Jk_s_Ntotal:]

    pi_factor = math.pow(math.pi, 1.5) / 8.

    # OpenMP: parallel for over i_term (C line 620)
    for i_term in range(Nterms):  # MAIN COMPUTATION LOOP
        # --- Step 1: Build convolution inputs a and b ---
        #
        # Each term's convolution inputs are constructed by combining two pieces:
        #   a[m] = FFT(fb1)[m] / N * g_m(J1)[m]
        #   b[m] = FFT(fb2)[m] / N * g_m(J2)[m]
        #
        # The precomputed FFT results (out_a, out_b) contain only the
        # non-negative frequencies (indices 0..halfN), as output by r2c.
        # We write these into indices halfN..N of the a/b arrays, then
        # fill indices 0..halfN-1 using conjugate symmetry:
        #   a[i] = conj(a[N-i])
        # This reconstructs the full complex spectrum needed by the
        # complex-to-complex FFT in the convolution step.
        #
        # Indices N+1..Ntotal-1 are zero-padding for the linear (non-circular)
        # convolution. These were pre-zeroed at allocation time and are not
        # touched here.
        # (C lines 622-670.)

        # Look up precomputed windowed FFT for this term's alpha and beta
        out_a = fft_alpha[idx_alpha[i_term] * fft_small:]
        out_b = fft_beta[idx_beta[i_term] * fft_small:]

        # Look up cached Gamma-ratio kernels for J1 and J2
        gl1 = _J_abJ1J2Jk_s_gm_eta[J1[i_term]]
        gl2 = _J_abJ1J2Jk_s_gm_eta[J2[i_term]]

        # Positive frequencies (indices halfN..N)
        for i in range(halfN + 1):
            a[i_term][i+halfN] = out_a[i] * (1.0 / float(N)) * gl1[i]
            b[i_term][i+halfN] = out_b[i] * (1.0 / float(N)) * gl2[i]

        # Negative frequencies (indices 0..halfN-1): conjugate symmetry
        # For real-valued inputs, FFT[-m] = conj(FFT[m]), so a[i] = conj(a[N-i])
        for i in range(halfN):
            a[i_term][i] = np.conj(a[i_term][N-i])
            b[i_term][i] = np.conj(b[i_term][N-i])

        # Indices N+1..Ntotal-1 were pre-zero-padded at allocation time.

        # ------------------------------------------------------------------------
        # Steps 2-4: Convolution via FFT
        #
        # This computes the convolution of the two biased, windowed inputs:
        #   conv[h] = sum_m  a[m] * b[h-m]
        # which in Fourier space becomes a pointwise product:
        #   FFT(conv) = FFT(a) * FFT(b)
        #
        # The convolution result cv is normalized here by 1/Ntotal
        # FFTW's backward transform is unnormalized.
        # This makes cv the true convolution values, keeping Step 5 cleaner.
        # (C lines 672-697.)
        # ------------------------------------------------------------------------
        fftw.fftw_execute_dft(_J_abJ1J2Jk_s_plan_pa, a[i_term], a1[i_term])  # FFT(a) -> a1
        fftw.fftw_execute_dft(_J_abJ1J2Jk_s_plan_pb, b[i_term], b1[i_term])  # FFT(b) -> b1
        for i in range(_J_abJ1J2Jk_s_Ntotal):
            a1[i_term][i] *= b1[i_term][i]                                    # a1 *= b1
        fftw.fftw_execute_dft(_J_abJ1J2Jk_s_plan_pc, a1[i_term], cv[i_term])  # IFFT(a1) -> cv
        for i in range(_J_abJ1J2Jk_s_Ntotal):
            cv[i_term][i] *= (1.0 / float(_J_abJ1J2Jk_s_Ntotal))              # normalize IFFT

        # ------------------------------------------------------------------------
        # Step 5: Multiply by conj(g_m(Jk)) and zero-pad for c2r FFT
        #
        # After the convolution (Steps 2-4), cv holds the normalized result
        # C_h for h = 0, 1, ..., 2*N (normalization by 1/Ntotal was already
        # applied at the end of Step 4). We need only the h = 0..N portion,
        # stored at cv[N..2N] due to FFT index ordering.
        #
        # The FAST-PT algorithm (McEwen et al 2016) requires multiplying
        # C_h by the conjugate of the third Gamma-ratio kernel g_m(Jk),
        # which accounts for the Jk angular coupling in the three-point
        # recoupling scheme (J1, J2, Jk).
        #
        # cv[N] is forced real because it's the Hermitian midpoint of the
        # complex-valued convolution — any imaginary part is numerical noise.
        #
        # The result out_vary is the input for the final c2r IFFT (Step 6).
        # Its length is s_c2r_size/2 + 1, which may be larger than N+1 due
        # to FFT-friendly padding (e.g., 2*N=10200 padded to s_c2r_size=10240).
        # The physical data fills indices 0..N; the remaining indices
        # N+1..s_c2r_size/2 are zero-padded to match the padded transform size.
        # This padding does not affect the result — we read the same output
        # indices in Step 7 regardless of the padded size.
        # (C lines 699-731; the zeroing loop never runs, since s_c2r_size is 2N.)
        # ------------------------------------------------------------------------
        cv[i_term][N] = cv[i_term][N].real  # Hermitian midpoint must be real
        fz = _J_abJ1J2Jk_s_gm_tau[Jk[i_term]]
        for i in range(N + 1):
            out_vary[i_term][i] = cv[i_term][i+N] * np.conj(fz[i])  # C_h * conj(g_m(Jk))
        # Zero-pad for FFT-friendly c2r transform size
        for i in range(N+1, _J_abJ1J2Jk_s_c2r_size//2 + 1):
            out_vary[i_term][i] = 0.0

        # ------------------------------------------------------------------------
        # Step 6: Final backward c2r FFT
        #
        # Transform out_vary (complex, length N+1) back to real space
        # (length 2*N). This is the last FFT in the FAST-PT pipeline —
        # the result is the real-space contribution of this term to the
        # output power spectrum, still in the padded/extrapolated grid.
        # (C lines 733-741.)
        # ------------------------------------------------------------------------
        fftw.fftw_execute_dft_c2r(_J_abJ1J2Jk_s_plan_back, out_vary[i_term], out_ifft[i_term])

        # ------------------------------------------------------------------------
        # Step 7: Extract result and normalize
        #
        # The c2r output out_ifft has length 2*N, but only every other element
        # corresponds to a point on the original k grid (the interleaving
        # comes from the zero-padded convolution doubling the array size).
        #
        # We extract elements at indices 2*(i + N_pad + N_extrap_low), which
        # skips the zero-padding and extrapolation regions at both ends,
        # recovering only the N_original points that correspond to the
        # original input k values.
        #
        # The normalization factor pi^(3/2) / 8 comes from the angular integration
        # in the FAST-PT formalism. Division by x[i] = k[i] converts from
        # the log-spaced convolution variable back to the physical power spectrum.
        # (C lines 743-761.)
        # ------------------------------------------------------------------------
        for i in range(N_original):
            Fy[i_term][i] = out_ifft[i_term][2*(i+N_pad+N_extrap_low)]*pi_factor/x[i]

    # CLEANUP: only the per-call alpha/beta FFT storage.
    # Everything else persists in static variables for the next call.
    # (C lines 764-767.)
    # fftw_free(fft_alpha): nothing in Python
    fft_alpha = None
    # fftw_free(fft_beta): nothing in Python
    fft_beta = None


# -----------------------------------------------------------------------------
# HIGHER ORDER BIAS -----------------------------------------------------------
# -----------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# J_abl_ar: Core FAST-PT computation engine for scalar bias integrals
# ---------------------------------------------------------------------------
# Name breakdown
#   J        The function computes J-type integrals
#   a, b     The two biasing exponents alpha and beta, which control the
#              power-law debiasing: nu1 = 1.5 + nu + alpha, nu2 = 1.5 + nu + beta
#   l        The angular momentum quantum number ell, which enters the
#              Gamma-ratio kernel as g_m(ell+0.5, nu1_or_nu2, eta_m)
#
# Computes convolution integrals using the FFT-based algorithm from
# McEwen et al (2016). Each term is specified by (alpha, beta, ell).
# Result for term i is stored in Fy[i][0..N_original-1].
#
# KEY DIFFERENCES FROM J_abJ1J2Jk (used by IA/TATT):
#   - J_abJ1J2Jk has 3 angular momenta (J1, J2, Jk) with g_m at fixed
#     nu=-0.5. The Jk kernel is applied to the convolution output.
#   - J_abl_ar has 1 angular momentum (ell) but variable nu (via alpha/beta).
#     The convolution output is post-processed with f_z() instead of g_m(Jk).
#   - J_abJ1J2Jk normalizes by pi^(3/2)/8/x. J_abl_ar normalizes by
#     (-1)^ell * 2^(2+2*nu+alpha+beta) / (pi^2) * x^(-p-2).
#
# ALGORITHM PER TERM
#   1. Multiply FFT(fb) by g_m(ell+0.5, nu1, eta_m) -> pad1
#   2. Multiply FFT(fb) by g_m(ell+0.5, nu2, eta_m) -> pad2
#      (or pad2 = pad1 if alpha == beta, i.e., self-convolution)
#   3. Reconstruct negative frequencies via conjugate symmetry
#   4. FFT(pad1) -> a1, FFT(pad2) -> b1                      (2 FFTs)
#   5. Pointwise multiply: a1 *= b1 / Ntotal
#   6. IFFT(a1) -> conv_out                                   (1 FFT)
#   7. Extract h_part, multiply by conj(f_z) * 2^(i*tau_l)
#   8. IFFT(out_vary) -> out_ifft                             (1 FFT)
#   9. Extract and normalize Fy
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# g_m_vals cache
# ---------------------------------------------------------------------------
#
# File-scope because it is shared between get_cached_gm_abl() and J_abl_ar().
#
# Unlike J_abJ1J2Jk, where g_m is indexed by a small integer J value
# (g_m(J+0.5, -0.5, eta_m)), here g_m takes variable parameters:
#   g_m(ell+0.5, 1.5 + nu + alpha_or_beta, eta_m)
#
# The cache is a simple linear-search table keyed by (ell_val, nu_param).
# For the 13 bias terms there are 7 unique (ell_val, nu_param) pairs:
#   alpha=0 side: (0.5,-0.5), (2.5,-0.5), (4.5,-0.5)
#   alpha=1 side: (1.5, 0.5), (3.5, 0.5)
#   beta=-1 side: (1.5,-1.5), (3.5,-1.5)
#
# The cache is invalidated at the start of each J_abl_ar call because ell
# values may differ between bias and IA code paths. Within a single call,
# the 7 unique combinations are computed once and reused across the 13 terms.
# (C lines 814-838.)
# ---------------------------------------------------------------------------
GM_ABL_MAX = 16
s_abl_gm_count = 0
s_abl_gm_ell = np.zeros(GM_ABL_MAX)
s_abl_gm_nu = np.zeros(GM_ABL_MAX)
s_abl_gm_data = np.full(GM_ABL_MAX, None, dtype=object)  # each [halfN+1]


# ---------------------------------------------------------------------------
# Helper: find or compute cached g_m_vals
# ---------------------------------------------------------------------------
# Looks up (ell_val, nu_param) in the cache. On cache miss, computes
# g_m_vals and stores the result. Returns a pointer to the cached array.
# The cast (double *)eta_m is needed because g_m_vals in
# utils_complex_cfastpt.h declares q_imag as non-const.
# ---------------------------------------------------------------------------
def get_cached_gm_abl(ell_val: float, nu_param: float, eta_m: np.ndarray, len: int) -> np.ndarray:
    """The kernel g(ell_val, nu_param; eta_m) from the file-scope table of up to 16 entries, computed on a miss.

    Translates: cfastpt/cfastpt.c#get_cached_gm_abl (3ab49b0)

    Parameters:
        ell_val: ell + 0.5.
        nu_param: the kernel's q (1.5 + nu + alpha or beta).
        eta_m: double array [len], the frequencies.
        len: the number of frequencies.
    Returns: the cached complex array [len] (the table's own array, not a copy).
    """
    global s_abl_gm_count

    # A hit returns the stored array (C lines 855-861).
    for i in range(s_abl_gm_count):
        if s_abl_gm_ell[i] == ell_val and s_abl_gm_nu[i] == nu_param:
            return s_abl_gm_data[i]

    # A full table stops the program (C lines 862-866).
    if s_abl_gm_count >= GM_ABL_MAX:
        log.log_fatal("get_cached_gm_abl: too many unique g_m_vals")
        raise SystemExit(1)

    # A miss: a new entry, computed (C lines 867-872); the C's cast (double *)eta_m is nothing in Python.
    idx = s_abl_gm_count
    s_abl_gm_count += 1
    s_abl_gm_ell[idx] = ell_val
    s_abl_gm_nu[idx] = nu_param
    s_abl_gm_data[idx] = np.empty(len, dtype=np.complex128)
    utils_complex_cfastpt.g_m_vals(ell_val, nu_param, eta_m, s_abl_gm_data[idx], len)
    return s_abl_gm_data[idx]


# STATIC CACHE of J_abl (C lines 890-933). These variables persist across calls. Everything is rebuilt only when
# N changes (which in practice means only on the very first call).
# Cached padded size and derived constants
_J_abl_s_abl_N = 0
_J_abl_s_abl_halfN = 0
_J_abl_s_abl_Ntotal = 0            # next_fft_size(2*N+1), convolution FFT size
_J_abl_s_abl_inv_N = 0.            # 1/N, forward FFT normalization
_J_abl_s_abl_inv_Ntotal = 0.       # 1/Ntotal, convolution IFFT normalization
# Frequency grids (depend only on N and dlnx)
_J_abl_s_abl_eta_m = None          # eta_m[i] = 2*pi*i/(dlnx*N), i=0..halfN
_J_abl_s_abl_tau_l = None          # tau_l[i] = 2*pi*i/(dlnx*N), i=0..N
# Precomputed c_window weights
_J_abl_s_abl_Ncut = 0              # number of tapering points
_J_abl_s_abl_c_win = None
# Template FFTW plans: 4 templates instead of per-term plans.
#   s_abl_plan_r2c: r2c forward, size N      (fb -> out)
#   s_abl_plan_fwd: c2c forward, size Ntotal (conv input -> freq domain)
#   s_abl_plan_bwd: c2c backward, size Ntotal (freq domain -> conv output)
#   s_abl_plan_c2r: c2r backward, size 2*N   (out_vary -> out_ifft)
_J_abl_s_abl_plan_r2c = None
_J_abl_s_abl_plan_fwd = None
_J_abl_s_abl_plan_bwd = None
_J_abl_s_abl_plan_c2r = None
# Template arrays for plan creation. FFTW plans encode the array
# alignment chosen at creation time; fftw_execute_dft then applies
# the same algorithm to any array with matching alignment.
_J_abl_s_abl_fb_template = None    # [N]
_J_abl_s_abl_r2c_template = None   # [halfN+1]
_J_abl_s_abl_fwd_template = None   # [Ntotal]
_J_abl_s_abl_fwd_out = None        # [Ntotal]
_J_abl_s_abl_bwd_template = None   # [Ntotal]
_J_abl_s_abl_c2r_in = None         # [N+1]
_J_abl_s_abl_c2r_out = None        # [2*N]
# The grid of the last call, for the defensive check (C line 961, statics of an inner block).
_J_abl_s_x0 = 0.0
_J_abl_s_dlnx = 0.0


def J_abl(x: np.ndarray, fx: np.ndarray, N: int, alpha: np.ndarray, beta: np.ndarray, ell: np.ndarray,
          isP13type: np.ndarray, Nterms: int, config: fastpt_config, Fy: np.ndarray) -> None:
    """The scalar FFTLog integrals of the galaxy-bias spectra, one output array per term (alpha, beta, ell).

    Translates: cfastpt/cfastpt.c#J_abl (3ab49b0)

    Parameters:
        x: double array [N], the input k grid (log-spaced wavenumbers).
        fx: double array [N], the input power spectrum P(k).
        N: the number of input k points (before padding).
        alpha: int array [Nterms], biasing exponent per term: nu1 = 1.5 + nu + alpha[i].
        beta: int array [Nterms], biasing exponent per term: nu2 = 1.5 + nu + beta[i].
        ell: int array [Nterms], angular momentum per term (ell + 0.5 in g_m).
        isP13type: unused, kept for API compatibility.
        Nterms: the number of terms.
        config: the padding and windowing setup, with the bias exponent nu.
        Fy: double array [Nterms][N], written: Fy[i][j] the result for term i at k-point j.
    Returns: nothing (Fy is written in place).
    """
    global s_abl_gm_count
    global _J_abl_s_abl_N, _J_abl_s_abl_halfN, _J_abl_s_abl_Ntotal, _J_abl_s_abl_inv_N, _J_abl_s_abl_inv_Ntotal
    global _J_abl_s_abl_eta_m, _J_abl_s_abl_tau_l, _J_abl_s_abl_Ncut, _J_abl_s_abl_c_win
    global _J_abl_s_abl_plan_r2c, _J_abl_s_abl_plan_fwd, _J_abl_s_abl_plan_bwd, _J_abl_s_abl_plan_c2r
    global _J_abl_s_abl_fb_template, _J_abl_s_abl_r2c_template, _J_abl_s_abl_fwd_template, _J_abl_s_abl_fwd_out
    global _J_abl_s_abl_bwd_template, _J_abl_s_abl_c2r_in, _J_abl_s_abl_c2r_out
    global _J_abl_s_x0, _J_abl_s_dlnx

    # (void)isP13type (C line 888): nothing in Python.

    # -------------------------------------------------------------------------
    # PARAMETER SETUP (C lines 936-955)
    # -------------------------------------------------------------------------
    N_original = N
    N_pad = config.N_pad
    N_extrap_low = config.N_extrap_low
    N_extrap_high = config.N_extrap_high

    # Pad N: zero-padding + extrapolation regions on both sides
    N += (2 * N_pad + N_extrap_low + N_extrap_high)

    # Round up to next even FFT-friendly size (factors of 2,3,5,7 only).
    # Must be even so halfN = N/2 is an integer.
    # `cfastpt/cfastpt.c`, suspected bug 2: the extra points of the rounding are left as zeros between the data and
    # the high-side extrapolation, which is placed from the rounded end.
    if N % 2: N += 1
    N = next_fft_size(N)
    if N % 2: N = next_fft_size(N + 1)

    halfN = N // 2
    x0 = x[0]
    dlnx = math.log(x[1] / x0)

    # Defensive check: if the k grid changed (different x0 or spacing) but
    # N stayed the same, the cached eta_m/tau_l are stale. Force a
    # full cache rebuild by resetting s_abl_N, which triggers the one-time setup.
    # (C lines 957-969.)
    if (_J_abl_s_abl_N == N and (abs(_J_abl_s_x0 - x0) > 1e-14 * abs(x0) or
            abs(_J_abl_s_dlnx - dlnx) > 1e-14 * abs(dlnx))):
        _J_abl_s_abl_N = 0  # force rebuild
    _J_abl_s_x0 = x0
    _J_abl_s_dlnx = dlnx

    # -------------------------------------------------------------------------
    # ONE-TIME SETUP (first call, or if N changes)
    #
    # Allocates memory, creates plans, precomputes grids/weights.
    # Everything here is reused on all subsequent calls since only fx
    # (the power spectrum) changes between cosmology evaluations.
    # (C lines 971-1105.)
    # -------------------------------------------------------------------------
    if _J_abl_s_abl_N != N:
        # --- free old cache --- (C lines 980-1008)
        if _J_abl_s_abl_eta_m is not None:
            # free(s_abl_eta_m): nothing in Python
            _J_abl_s_abl_eta_m = None
            # free(s_abl_tau_l): nothing in Python
            _J_abl_s_abl_tau_l = None
            # free(s_abl_c_win): nothing in Python
            _J_abl_s_abl_c_win = None
        for i in range(s_abl_gm_count):
            # free(s_abl_gm_data[i]): nothing in Python
            s_abl_gm_data[i] = None
        s_abl_gm_count = 0
        if _J_abl_s_abl_plan_r2c is not None:
            fftw.fftw_destroy_plan(_J_abl_s_abl_plan_r2c)
            fftw.fftw_destroy_plan(_J_abl_s_abl_plan_fwd)
            fftw.fftw_destroy_plan(_J_abl_s_abl_plan_bwd)
            fftw.fftw_destroy_plan(_J_abl_s_abl_plan_c2r)
        if _J_abl_s_abl_fb_template is not None:
            # free(s_abl_fb_template): nothing in Python
            _J_abl_s_abl_fb_template = None
            # fftw_free(s_abl_r2c_template): nothing in Python
            _J_abl_s_abl_r2c_template = None
            # fftw_free(s_abl_fwd_template): nothing in Python
            _J_abl_s_abl_fwd_template = None
            # fftw_free(s_abl_fwd_out): nothing in Python
            _J_abl_s_abl_fwd_out = None
            # fftw_free(s_abl_bwd_template): nothing in Python
            _J_abl_s_abl_bwd_template = None
            # fftw_free(s_abl_c2r_in): nothing in Python
            _J_abl_s_abl_c2r_in = None
            # free(s_abl_c2r_out): nothing in Python
            _J_abl_s_abl_c2r_out = None

        # -----------------------------------------------------------------------
        # Store constants (C lines 1010-1023)
        # -----------------------------------------------------------------------
        _J_abl_s_abl_N = N
        _J_abl_s_abl_halfN = halfN

        # s_abl_Ntotal: size of the c2c FFT used in the convolution step.
        # The convolution of two arrays of length N+1 produces output of length
        # 2*N+1. Padded to next FFT-friendly number for speed. Safe because
        # extra entries are time-domain zeros that don't affect the linear
        # convolution result.
        _J_abl_s_abl_Ntotal = next_fft_size(2 * N + 1)
        _J_abl_s_abl_inv_N = 1.0 / float(N)
        _J_abl_s_abl_inv_Ntotal = 1.0 / float(_J_abl_s_abl_Ntotal)

        # -----------------------------------------------------------------------
        # Frequency grids for the log-Fourier transform.
        #
        # eta_m[m] = 2*pi*m / (dlnx * N) for m = 0, 1, ..., halfN
        #   Positive Fourier frequencies of the biased input (fb). Only m >= 0
        #   modes are stored since the input is real (negative frequencies
        #   follow from conjugate symmetry). Used as the imaginary argument to
        #   g_m_vals when building the pad arrays.
        #
        # tau_l[l] = 2*pi*l / (dlnx * N) for l = 0, 1, ..., N
        #   Fourier frequencies of the convolution output. Used as the argument
        #   to f_z() which replaces the g_m(Jk) kernel from J_abJ1J2Jk.
        # (C lines 1025-1051.)
        # -----------------------------------------------------------------------
        _J_abl_s_abl_eta_m = np.empty(halfN + 1)
        _J_abl_s_abl_tau_l = np.empty(N + 1)
        for i in range(halfN + 1):
            _J_abl_s_abl_eta_m[i] = 2 * math.pi / dlnx / N * i
        for i in range(N + 1):
            _J_abl_s_abl_tau_l[i] = 2. * math.pi / dlnx / N * i

        # -----------------------------------------------------------------------
        # c_window weights: smooth tapering applied to the high-frequency end
        # of the FFT output before convolution.
        #
        # Without tapering, the sharp truncation at Nyquist causes ringing.
        # The window function W(i) = i/Ncut - sin(2*pi*i/Ncut)/(2*pi)
        # satisfies W(0)=0 (fully suppressed at Nyquist) and W(Ncut)=1
        # (no tapering below cutoff). The sin term makes the transition
        # smooth (continuous first derivative at both ends).
        #
        # Ncut = halfN * c_window_width: how many high-frequency modes are
        # tapered. Typical c_window_width = 0.65 means the top 65% of
        # frequencies are untouched, remaining 35% near Nyquist are rolled off.
        # (C lines 1053-1073.)
        # -----------------------------------------------------------------------
        # `cfastpt/cfastpt.c`, suspected bug 5 (and question 1): the comment above has 65% untouched; the code tapers
        # the 65% nearest Nyquist.
        _J_abl_s_abl_Ncut = int(halfN * config.c_window_width)
        _J_abl_s_abl_c_win = np.empty(_J_abl_s_abl_Ncut + 1)
        for i in range(_J_abl_s_abl_Ncut + 1):
            _J_abl_s_abl_c_win[i] = (float(i) / _J_abl_s_abl_Ncut -
                                     1. / (2. * math.pi) * math.sin(2. * i * math.pi / _J_abl_s_abl_Ncut))

        # -----------------------------------------------------------------------
        # Template arrays for FFTW plans.
        # Plans are created once on these arrays; fftw_execute_dft_r2c /
        # fftw_execute_dft / fftw_execute_dft_c2r then applies the same
        # algorithm to the actual working arrays (which must have matching
        # alignment -- fftw_malloc guarantees this).
        # (C lines 1075-1088; malloc and fftw_malloc.)
        # -----------------------------------------------------------------------
        _J_abl_s_abl_fb_template = np.empty(N)
        _J_abl_s_abl_r2c_template = np.empty(halfN + 1, dtype=np.complex128)
        _J_abl_s_abl_fwd_template = np.empty(_J_abl_s_abl_Ntotal, dtype=np.complex128)
        _J_abl_s_abl_fwd_out = np.empty(_J_abl_s_abl_Ntotal, dtype=np.complex128)
        _J_abl_s_abl_bwd_template = np.empty(_J_abl_s_abl_Ntotal, dtype=np.complex128)
        _J_abl_s_abl_c2r_in = np.empty(N + 1, dtype=np.complex128)
        _J_abl_s_abl_c2r_out = np.empty(2 * N)

        # -----------------------------------------------------------------------
        # Create template plans
        #   r2c: forward FFT of the biased input fb, size N -> halfN+1
        #   fwd: forward c2c for convolution, size Ntotal
        #   bwd: backward c2c for convolution, size Ntotal
        #   c2r: final backward FFT, size 2*N (complex N+1 -> real 2*N)
        # (C lines 1090-1104.)
        # -----------------------------------------------------------------------
        _J_abl_s_abl_plan_r2c = fftw.fftw_plan_dft_r2c_1d(N, _J_abl_s_abl_fb_template,
                                                          _J_abl_s_abl_r2c_template, fftw.FFTW_ESTIMATE)
        _J_abl_s_abl_plan_fwd = fftw.fftw_plan_dft_1d(_J_abl_s_abl_Ntotal, _J_abl_s_abl_fwd_template,
                                                      _J_abl_s_abl_fwd_out, fftw.FFTW_FORWARD, fftw.FFTW_ESTIMATE)
        _J_abl_s_abl_plan_bwd = fftw.fftw_plan_dft_1d(_J_abl_s_abl_Ntotal, _J_abl_s_abl_fwd_out,
                                                      _J_abl_s_abl_bwd_template, fftw.FFTW_BACKWARD,
                                                      fftw.FFTW_ESTIMATE)
        _J_abl_s_abl_plan_c2r = fftw.fftw_plan_dft_c2r_1d(2 * N, _J_abl_s_abl_c2r_in,
                                                          _J_abl_s_abl_c2r_out, fftw.FFTW_ESTIMATE)

    # -------------------------------------------------------------------------
    # INVALIDATE PER-CALL g_m CACHE
    #
    # The g_m cache is keyed by (ell_val, nu_param). These values differ
    # between bias calls (ell=0,1,2,3,4; nu varies with alpha/beta) and
    # IA calls (different ell set). Resetting ensures no stale entries
    # from a prior call with different parameters.
    #
    # Within a single call, the cache hits for the 7 unique (ell, nu) pairs
    # among the 13 bias terms, avoiding 6 redundant g_m_vals computations.
    # (C lines 1107-1118.)
    # -------------------------------------------------------------------------
    # `cfastpt/cfastpt.c`, suspected bug 3: the count is reset without freeing the arrays, which leak in C;
    # in Python the old arrays are dropped when their entries are overwritten.
    s_abl_gm_count = 0

    # -------------------------------------------------------------------------
    # FORWARD FFT (shared across all terms)
    #
    # Unlike J_abJ1J2Jk, where multiple unique alpha/beta values require
    # separate forward FFTs (one per unique biasing exponent), J_abl
    # uses a single fixed nu = config->nu for the debiasing step:
    #   fb[i] = fx[i] / x[i]^nu
    #
    # The alpha/beta dependence enters later through the g_m_vals kernels,
    # not through the debiasing. So one forward FFT suffices for all terms.
    #
    # The padded array has:
    #   - Zero-padding at both ends (N_pad on each side)
    #   - Log-extrapolation regions beyond the original data
    #   - Original fx data in the middle
    # (C lines 1120-1137.)
    # -------------------------------------------------------------------------
    fb = np.empty(N)
    fb[:N] = 0.0  # memset(fb, 0, sizeof(double) * N)

    # zero-pad (C lines 1139-1144)
    for i in range(N_pad):
        fb[i] = 0.
        fb[N - 1 - i] = 0.

    # low-side extrapolation (C lines 1146-1168)
    if N_extrap_low:
        if fx[0] == 0:
            log.log_fatal("J_abl_ar: Can't log-extrapolate zero on the low side!")
            raise SystemExit(1)
        sign = 1 if (fx[0] > 0) else -1
        if fx[1] / fx[0] <= 0:
            log.log_fatal("J_abl_ar: Log-extrapolation on the low side fails "
                          "due to sign change!")
            raise SystemExit(1)
        dlnf_low = math.log(fx[1] / fx[0])

        for i in range(N_pad, N_pad + N_extrap_low):
            xi = math.exp(math.log(x0) + (i - N_pad - N_extrap_low) * dlnx)
            fb[i] = sign * math.exp(math.log(fx[0] * sign) +
                                    (i - N_pad - N_extrap_low) * dlnf_low) / math.pow(xi, config.nu)

    # main data (C lines 1170-1173)
    for i in range(N_pad + N_extrap_low, N_pad + N_extrap_low + N_original):
        fb[i] = fx[i - N_pad - N_extrap_low] / math.pow(x[i - N_pad - N_extrap_low], config.nu)

    # high-side extrapolation (C lines 1175-1198)
    if N_extrap_high:
        if fx[N_original - 1] == 0:
            log.log_fatal("J_abl_ar: Can't log-extrapolate zero on the high side!")
            raise SystemExit(1)

        sign = 1 if (fx[N_original - 1] > 0) else -1
        if fx[N_original - 1] / fx[N_original - 2] <= 0:
            log.log_fatal("J_abl_ar: Log-extrapolation on the high side fails "
                          "due to sign change!")
            raise SystemExit(1)

        dlnf_high = math.log(fx[N_original - 1] / fx[N_original - 2])

        # `cfastpt/cfastpt.c`, suspected bug 2: placed from the rounded N, leaving zeros before it.
        for i in range(N - N_pad - N_extrap_high, N - N_pad):
            xi = math.exp(math.log(x[N_original - 1]) +
                          (i - N_pad - N_extrap_low - N_original) * dlnx)
            fb[i] = (sign * math.exp(math.log(fx[N_original - 1] * sign) +
                                     (i - N_pad - N_extrap_low - N_original) * dlnf_high) /
                     math.pow(xi, config.nu))

    # ---------------------------------------------------------------------------
    # Forward r2c FFT of the debiased input (using cached template plan) (C lines 1200-1205; fftw_malloc)
    # ---------------------------------------------------------------------------
    out = np.empty(halfN + 1, dtype=np.complex128)
    fftw.fftw_execute_dft_r2c(_J_abl_s_abl_plan_r2c, fb, out)
    # free(fb): nothing in Python
    fb = None

    # ---------------------------------------------------------------------------
    # Apply c_window tapering to suppress high-frequency ringing. The weights are
    # applied so that c_win[0] multiplies the Nyquist frequency (strongest
    # suppression)  and c_win[Ncut] multiplies the cutoff frequency (no suppression).
    # (C lines 1207-1219.)
    # ---------------------------------------------------------------------------
    # `cfastpt/cfastpt.c`, suspected bug 1: the weights are applied in reverse, and the two ranges overlap, so low
    # and middle frequencies are suppressed and the highest are not.
    for i in range(_J_abl_s_abl_Ncut + 1):
        out[halfN - _J_abl_s_abl_Ncut + i] *= _J_abl_s_abl_c_win[i]
    for i in range(_J_abl_s_abl_Ncut + 1):
        out[i] *= _J_abl_s_abl_c_win[_J_abl_s_abl_Ncut - i]

    # -------------------------------------------------------------------------
    # PRE-POPULATE g_m CACHE (before parallel loop)
    #
    # get_cached_gm_abl modifies file-scope statics (s_abl_gm_count++),
    # so it is NOT thread-safe. We populate all unique (ell, nu) pairs
    # here in a serial loop. The parallel term loop below then only reads
    # from the cache (cache hits return a pointer without any writes).
    #
    # For the 13 bias terms there are 7 unique pairs:
    #   alpha=0 side: (0.5,-0.5), (2.5,-0.5), (4.5,-0.5)
    #   alpha=1 side: (1.5, 0.5), (3.5, 0.5)
    #   beta=-1 side: (1.5,-1.5), (3.5,-1.5)
    # (C lines 1221-1244.)
    # -------------------------------------------------------------------------
    for i_term in range(Nterms):
        ell_val = ell[i_term] + 0.5
        get_cached_gm_abl(ell_val, 1.5 + config.nu + alpha[i_term],
                          _J_abl_s_abl_eta_m, halfN + 1)
        if alpha[i_term] != beta[i_term]:
            get_cached_gm_abl(ell_val, 1.5 + config.nu + beta[i_term],
                              _J_abl_s_abl_eta_m, halfN + 1)

    # -------------------------------------------------------------------------
    # PER-TERM COMPUTATION (parallelized over terms)
    #
    # Each thread needs its own working arrays to avoid data races.
    # Allocated as contiguous blocks (one large malloc), then sliced
    # into per-term pointers — same pattern as J_abJ1J2Jk.
    #
    # Memory layout (stride per term shown):
    #   pad_block:  Nterms * 2*(N+1) complex  (pad1 + pad2 interleaved)
    #   conv_block: Nterms * 5*Ntotal complex (conv_a, conv_b, conv_a1, conv_b1, conv_out)
    #   vary_block: Nterms * (N+1) complex    (out_vary, c2r input)
    #   ifft_block: Nterms * 2*N doubles       (out_ifft, c2r output)
    # (C lines 1246-1265; fftw_malloc and malloc.)
    # -------------------------------------------------------------------------
    pad_stride = 2 * (N + 1)
    conv_stride = 5 * _J_abl_s_abl_Ntotal

    pad_block = np.empty(Nterms * pad_stride, dtype=np.complex128)
    conv_block = np.empty(Nterms * conv_stride, dtype=np.complex128)
    vary_block = np.empty(Nterms * (N+1), dtype=np.complex128)
    ifft_block = np.empty(Nterms * 2 * N)

    # Pre-zero the conv_block tails: indices N+1..Ntotal-1 for conv_a/conv_b in each term
    # Parallel loop only writes indices 0..N, so the zero-padded tails must be set beforehand.
    # (C lines 1267-1275.)
    for i_term in range(Nterms):
        base = conv_block[i_term * conv_stride:]
        # conv_a tail
        base[N + 1:_J_abl_s_abl_Ntotal] = 0.0
        # conv_b tail
        base[_J_abl_s_abl_Ntotal + (N + 1):_J_abl_s_abl_Ntotal + _J_abl_s_abl_Ntotal] = 0.0

    # OpenMP: parallel for over i_term (C line 1277)
    for i_term in range(Nterms):
        # --- Derive per-term pointers from contiguous blocks --- (C lines 1280-1289)
        pad1_buf = pad_block[i_term * pad_stride:]
        pad2_buf = pad1_buf[(N + 1):]
        conv_a = conv_block[i_term * conv_stride:]
        conv_b = conv_a[_J_abl_s_abl_Ntotal:]
        conv_a1 = conv_b[_J_abl_s_abl_Ntotal:]
        conv_b1 = conv_a1[_J_abl_s_abl_Ntotal:]
        conv_out = conv_b1[_J_abl_s_abl_Ntotal:]
        out_vary = vary_block[i_term * (N + 1):]
        out_ifft = ifft_block[i_term * 2 * N:]

        # -------------------------------------------------------------------------
        # Step 1: Build pad1 from windowed FFT and g_m(ell, alpha) ---
        #
        # pad1[m] = out[m] / N * g_m(ell+0.5, 1.5 + nu + alpha, eta_m[m])
        #
        # The windowed FFT 'out' contains only non-negative frequencies (indices 0..halfN)
        # as output by the r2c transform. We write these into indices halfN..N of pad1,
        # then fill indices 0..halfN-1 using conjugate symmetry: pad1[i] = conj(pad1[N-i]).
        # This reconstructs the full complex spectrum for the c2c convolution.
        # (C lines 1291-1310.)
        # -------------------------------------------------------------------------
        ell_val = ell[i_term] + 0.5
        nu1 = 1.5 + config.nu + alpha[i_term]
        gl1 = get_cached_gm_abl(ell_val, nu1, _J_abl_s_abl_eta_m, halfN+1)

        for i in range(halfN + 1):
            pad1_buf[i + halfN] = out[i] * _J_abl_s_abl_inv_N * gl1[i]
        for i in range(halfN):
            pad1_buf[i] = np.conj(pad1_buf[N - i])

        # -------------------------------------------------------------------------
        #  Step 2: Build pad2, or reuse pad1 if alpha == beta
        #
        # When alpha[i] == beta[i] (self-convolution), pad2 is identical to pad1 so
        # we skip the computation and point pad2_ptr at pad1_buf. This saves one g_m_vals
        # lookup and one array fill for 10 of the 13 bias terms (all the alpha=0, beta=0 terms).
        # (C lines 1312-1336.)
        # -------------------------------------------------------------------------
        if alpha[i_term] != beta[i_term]:
            nu2 = 1.5 + config.nu + beta[i_term]
            gl2 = get_cached_gm_abl(ell_val, nu2, _J_abl_s_abl_eta_m, halfN+1)

            for i in range(halfN + 1):
                pad2_buf[i + halfN] = out[i] * _J_abl_s_abl_inv_N * gl2[i]
            for i in range(halfN):
                pad2_buf[i] = np.conj(pad2_buf[N - i])
            pad2_ptr = pad2_buf
        else:
            pad2_ptr = pad1_buf

        # -------------------------------------------------------------------------
        # Steps 3-4: Convolution via FFT
        #
        # Computes the linear convolution of pad1 and pad2: conv[h] = sum_m pad1[m] * pad2[h-m]
        # which in Fourier space becomes a pointwise product: FFT(conv) = FFT(pad1) * FFT(pad2)
        #
        # Zero-pad both inputs from length N+1 to Ntotal to avoid wrap-around aliasing
        # The normalization by 1/Ntotal accounts for FFTW's unnormalized backward transform.
        # (C lines 1338-1364.)
        # -------------------------------------------------------------------------
        for i in range(N + 1):
            conv_a[i] = pad1_buf[i]
        for i in range(N + 1):
            conv_b[i] = pad2_ptr[i]

        # Forward FFTs, pointwise multiply with normalization, backward FFT
        fftw.fftw_execute_dft(_J_abl_s_abl_plan_fwd, conv_a, conv_a1)
        fftw.fftw_execute_dft(_J_abl_s_abl_plan_fwd, conv_b, conv_b1)

        for i in range(_J_abl_s_abl_Ntotal):
            conv_a1[i] = conv_a1[i] * conv_b1[i] * _J_abl_s_abl_inv_Ntotal

        fftw.fftw_execute_dft(_J_abl_s_abl_plan_bwd, conv_a1, conv_out)

        # -------------------------------------------------------------------------
        # Step 5: Extract h_part and apply f_z
        #
        # After convolution, conv_out holds C_h for h = 0..2*N. We need only
        # h = 0..N, stored at conv_out[N..2N] due to FFT index ordering
        #
        # conv_out[N] forced real: it's the Hermitian midpoint; any imag is numerical noise.
        #
        # Unlike J_abJ1J2Jk which multiplies by conj(g_m(Jk)), J_abl uses f_z(p+1, tau_l)
        # combined with 2^(i*tau_l). The exponent p = -5 - 2*nu - alpha - beta
        # encodes the total power-law index of the integrand.
        # (C lines 1366-1388.)
        # -------------------------------------------------------------------------
        conv_out[N] = conv_out[N].real

        # Question (see the page): (int)config->nu is cast to an integer here, while the prefactor uses the double
        # (question 2). The int p becomes a double at the call of f_z, as in C.
        p = -5 - 2 * int(config.nu) - int(alpha[i_term]) - int(beta[i_term])
        fz = np.empty(N + 1, dtype=np.complex128)
        utils_complex_cfastpt.f_z(float(p + 1), _J_abl_s_abl_tau_l, fz, N + 1)

        # cpow(2., I*tau) is Python's complex power of a real base: exp(I*tau*ln 2), as glibc's cpow gives it.
        for i in range(N + 1):
            out_vary[i] = (conv_out[i + N] * np.conj(fz[i]) *
                           2. ** (1j * float(_J_abl_s_abl_tau_l[i])))

        # -------------------------------------------------------------------------
        # Step 6: Final backward c2r FFT
        #
        # Transform out_vary (complex, length N+1) back to real space (length 2*N)
        # (C lines 1390-1395.)
        # -------------------------------------------------------------------------
        fftw.fftw_execute_dft_c2r(_J_abl_s_abl_plan_c2r, out_vary, out_ifft)

        # -------------------------------------------------------------------------
        # Step 7: Extract result and normalize
        #
        # The c2r output has length 2*N, but only every other element
        # corresponds to a point on the original k grid (the interleaving
        # comes from the zero-padded convolution doubling the array size).
        #
        # We extract elements at indices 2*(i + N_pad + N_extrap_low),
        # skipping the zero-padding and extrapolation regions.
        #
        # The normalization differs from J_abJ1J2Jk:
        #   J_abJ1J2Jk: pi^(3/2) / 8 / x[i]
        #   J_abl:      (-1)^ell * 2^(2+2*nu+alpha+beta) / pi^2 * x[i]^(-p-2)
        # (C lines 1397-1419.)
        # -------------------------------------------------------------------------
        sign_ell = (-1 if ell[i_term] % 2 else 1)
        prefactor = (sign_ell / (math.pi * math.pi) *
                     math.pow(2., 2. + 2 * config.nu + alpha[i_term] + beta[i_term]))

        for i in range(N_original):
            Fy[i_term][i] = (out_ifft[2 * (i + N_pad + N_extrap_low)] *
                             prefactor * math.pow(x[i], -p - 2.))

    # ---------------------------------------------------------------------------
    # CLEANUP (only per-call allocations) (C lines 1422-1429)
    # ----------------------------------------------------------------------------
    # fftw_free(out): nothing in Python
    out = None
    # fftw_free(pad_block): nothing in Python
    pad_block = None
    # fftw_free(conv_block): nothing in Python
    conv_block = None
    # fftw_free(vary_block): nothing in Python
    vary_block = None
    # free(ifft_block): nothing in Python
    ifft_block = None
