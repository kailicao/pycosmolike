"""The single-Bessel FFTLog transforms of the covariance's non-Limber spectra: for each radial function f(chi) and
each integer multipole l, F_l(k) = integral dlnchi f(chi) j_l(k chi)/(k chi)^p on a logarithmic k grid, p = 0
(density), 2 (lensing), or the redshift-space kernel j_l''.

Translates cosmolike/covariances/fftlog_cov.c and its header fftlog_cov.h (cocoa-cosmolike-core, 3ab49b0). The file
includes <complex.h> before <fftw3.h>, so fftw_complex is C99's `double complex`: the complex rows are complex128
arrays, `basics.malloc2d_fftwc(n, m).view(np.complex128)[:, :, 0]`, and the C's complex library (cexp, conj) is
Python's `cmath` and `.conjugate()`; `I` is `1j`. FFTW goes through `fftw.py`, GSL through `gsl.py`, OpenMP's
runtime through `omp.py`, and the SIMDe vectors (v2d, two doubles) through `simde.py`, by the C names; the OpenMP
pragmas are comments, and the loops run in order. The build defines _OPENMP, so its branches are taken.
"""

import cmath
import math

import numpy as np

from pycosmolike.legacy import accel, fftw, gsl, log, omp, simde
from pycosmolike.legacy.cosmolike import basics


# ---------------------------------------------------------------------------
# The header's content (header lines 8-15)
# ---------------------------------------------------------------------------

# The inverse_power value of a redshift-space input: its kernel is the
# second derivative j_l''(t) instead of a power of j_l(t) (header lines 13-15).
FFTLOG_RSD_COV = 4

# SIMD applies one operation to several numbers at once; each number sits
# in a vector position called a lane. A v2d holds two doubles, lanes 0
# and 1 (one SSE2 register on x86-64, one NEON register on arm64). SIMDe
# translates the x86-named simde_mm_* calls to either instruction set.
# typedef simde__m128d v2d (C lines 19-23): an alias, for hints.
v2d = np.ndarray


# A recipe is an FFTW plan: FFTW's precomputed sequence of steps for one
# transform length and memory layout. Executing an existing plan on new
# arrays is thread safe; creating or destroying one is not.
# The caller owns one recipe and one set of radial Fourier coefficients.
# Workers borrow that recipe, but only write their own scratch rows,
# indexed by OpenMP thread number. A real input of length nfft has
# nfreq = nfft/2+1 independent Fourier coefficients, frequencies
# 0..nfft/2; the negative frequencies are their complex conjugates.
class fftlog_workspace_cov:
    """The opaque workspace (header lines 8-11): the FFTW plans, the saved forward transform of every radial input,
    and one scratch row per OpenMP worker.

    Translates: cosmolike/covariances/fftlog_cov.c#fftlog_workspace_cov (3ab49b0), C lines 25-48.
    """

    def __init__(self) -> None:
        self.nchi: int = 0                # number of physical distance samples
        self.padding: int = 0             # zero guard before the physical interval
        self.nfft: int = 0                # full, padded transform length
        self.extra: int = 0               # extra reciprocal-grid samples per end
        self.nfield: int = 0              # number of radial functions
        self.nthreads: int = 0            # allocated worker count
        self.inverse_power = None         # int [field], density 0, lensing 2 or RSD
        self.chi_min: float = 0.0         # first physical distance
        self.dlnchi: float = 0.0          # uniform logarithmic spacing
        self.real = None                  # [thread][nfft], input or inverse output
        self.scratch = None               # complex [thread][nfft/2+1], inverse coefficients
        self.forward = None               # complex [field][nfft/2+1], reusable forward FFT
        self.kernel = None                # complex [ell in block][frequency], density Mellin
        self.inverse = None               # single shared complex-to-real recipe


# -----------------------------------------------------------------------
# Prepare the ell-independent part of a spherical-Bessel projection.
#
# A projected field contains integral dlnchi f(chi) j_l(k chi). FFTLog
# represents f as complex powers of chi, whose Bessel integrals are
# known analytically. The powers come from an ordinary discrete Fourier
# transform in ln(chi): on a uniform ln(chi) grid the Fourier mode
# exp(i eta ln chi) is the power chi^(i eta).
#
# We use bias nu=1: Fourier transform f(chi)/chi, so each mode of f is
# chi^(1+i eta), then restore the removed power through the Mellin kernel
# and 1/k (fftlog_execute_cov). The Mellin integrals converge for
# -l < Re(s) < 2 (density), 2-l < Re(s) < 4 (lensing, j_l(t)/t^2) and
# 2-l < Re(s) < 2 (redshift space, j_l''(t));
# Re(s) = nu = 1 lies inside all three for every l >= 2.
# This is the single-Bessel construction of Fang et al. (1911.11947).
#
# Array layout: real[m] = f(chi_m)/chi_m, with
#   chi_m = chi_min*exp((m-padding)*dlnchi),  m = 0..nfft-1.
# The physical interval occupies indices padding..padding+nchi-1.
# Everything else is zero: those empty samples separate periodic copies
# of the input, rather than extrapolating the survey to other distances.
# A frequency taper suppresses the highest quarter of Fourier modes to
# reduce ringing at interval edges. Radial support and taper accuracy
# must still be tested against direct integrals for each survey.
#
# Only two plans are made, serially, because FFTW's planner is not thread
# safe. FFTW_ESTIMATE picks each recipe by heuristics, without trial
# transforms, so planning neither overwrites the arrays nor depends on
# timing measurements. Every field uses the same forward recipe with new
# arrays; it is destroyed after the coefficients are saved. The inverse
# recipe survives for every later multipole block.
# Dimensions and alignment are identical for the worker scratch rows:
# new-array execution needs the planned length, the same out-of-place
# layout and the same alignment, and the grouped allocations give every
# row the 64-byte alignment of row 0, on which the plans were made.
# -----------------------------------------------------------------------
def fftlog_create_cov(nchi: int, padding: int, nfft: int, extra: int, chi_min: float, dlnchi: float, nfield: int,
                      inverse_power: np.ndarray, radial: np.ndarray) -> fftlog_workspace_cov:
    """Prepare F_l(k) = integral dlnchi f(chi) j_l(k chi)/(k chi)^p: lay out f/chi on the padded ln(chi) array of
    each field, save its forward FFT, and taper the top quarter of its frequencies.

    Translates: cosmolike/covariances/fftlog_cov.c#fftlog_create_cov (3ab49b0)

    Header (lines 17-36): chi[i] = chi_min*exp(i*dlnchi); p is 0 (density) or 2 (lensing); f already includes the
    dchi -> dlnchi Jacobian, f = chi*W for a radial weight W per unit distance (growth included), so
    F = integral dchi W j_l(k chi)/(k chi)^p; p = FFTLOG_RSD_COV selects F = integral dchi W j_l''(k chi), the Kaiser
    term of a density field in redshift space. No spin factor is supplied; the caller multiplies F by its angular
    factor. Grid contract: nchi >= 3; padding >= 1 zero samples below chi_min; nfft >= 8 and nfft >= nchi+2*padding,
    even, with no prime factor above 7; 0 <= extra <= padding. The workspace holds one scratch row per thread of
    omp_get_max_threads() at creation. Input arrays are copied, never retained or modified.

    Parameters:
        nchi, chi_min, dlnchi: the physical samples chi_min*exp(i*dlnchi).
        padding, nfft: the zero guard below chi_min; the padded FFT length.
        extra: the reciprocal samples read beyond each end.
        nfield, inverse_power: the number of inputs; int [field], the kernel power 0 or 2 each, or FFTLOG_RSD_COV.
        radial: [field][nchi], the values f = chi*W, copied.
    Returns: the workspace; release it with fftlog_free_cov.
    """
    # Invalid grids stop the program (C lines 108-122).
    if (nchi < 3
            or padding < 1
            or nfft < 8
            or nfft < nchi+2*padding
            or nfft % 2 != 0
            or extra < 0
            or extra > padding
            or nfield < 1
            or not math.isfinite(chi_min)
            or chi_min <= 0.0
            or not math.isfinite(dlnchi)
            or dlnchi <= 0.0):
        log.log_fatal("fftlog_create_cov: invalid radial grid or FFT shape")
        raise SystemExit(1)

    # FFTW splits these lengths into short transforms of 2, 3, 5 or 7
    # samples. A length with a large prime factor needs a different, more
    # expensive decomposition. The caller rounds its base size once and
    # doubles it with refinement so the Fourier period remains fixed.
    # The factor of a short transform is called its radix: a length
    # N = 2^a 3^b 5^c 7^d is a chain of radix-2, 3, 5 and 7 steps, each
    # done by a small, hard-coded FFTW kernel. The loop below divides out
    # each allowed factor as often as it divides; any remainder above 1 is
    # a larger prime factor, which is rejected.
    # The radix check (C lines 124-143); both operands are positive, so // is C's division.
    remaining = nfft
    factors = (2, 3, 5, 7)
    for factor in range(4):
        while remaining % factors[factor] == 0:
            remaining //= factors[factor]
    if remaining != 1:
        log.log_fatal("fftlog_create_cov: FFT length needs only 2/3/5/7 factors")
        raise SystemExit(1)

    # The workspace and its scalars (C lines 145-156).
    work = fftlog_workspace_cov()  # malloc(sizeof(*work))
    if work is None:
        log.log_fatal("fftlog_create_cov: workspace allocation failed")
        raise SystemExit(1)
    work.nchi = nchi
    work.padding = padding
    work.nfft = nfft
    work.extra = extra
    work.nfield = nfield
    work.chi_min = chi_min
    work.dlnchi = dlnchi

    # Worker rows are indexed by omp_get_thread_num(), so allocate one for
    # every thread of the largest team a later parallel region can start.
    # The worker count (C lines 158-163); #ifdef _OPENMP is taken.
    work.nthreads = 1
    work.nthreads = omp.omp_get_max_threads()

    # Group arrays by role: a real row and a complex scratch row for each
    # worker, the nfreq saved forward coefficients of every field, and the
    # Mellin kernels of at most 16 multipoles, one block of the caller.
    # The grouped allocations (C lines 165-174).
    nfreq = nfft//2+1
    work.inverse_power = basics.malloc1d_int(nfield)
    work.real = basics.malloc2d(work.nthreads, nfft)
    work.scratch = basics.malloc2d_fftwc(work.nthreads, nfreq).view(np.complex128)[:, :, 0]
    work.forward = basics.malloc2d_fftwc(nfield, nfreq).view(np.complex128)[:, :, 0]
    work.kernel = basics.malloc2d_fftwc(16, nfreq).view(np.complex128)[:, :, 0]

    # Plan serially on worker row 0. The real-to-complex (r2c) recipe maps
    # nfft doubles to nfreq coefficients; the complex-to-real (c2r) recipe
    # maps them back. FFTW lets a c2r transform overwrite its complex input,
    # so the inverse only ever reads a worker's scratch copy, never the
    # saved forward coefficients (fftlog_execute_cov).
    # The two plans (C lines 176-189).
    forward = fftw.fftw_plan_dft_r2c_1d(nfft, work.real[0],
                                        work.scratch[0], fftw.FFTW_ESTIMATE)
    work.inverse = fftw.fftw_plan_dft_c2r_1d(nfft, work.scratch[0],
                                             work.real[0], fftw.FFTW_ESTIMATE)
    if (forward is None
            or work.inverse is None):
        log.log_fatal("fftlog_create_cov: FFTW plan creation failed")
        raise SystemExit(1)

    # Each field has its own radial selection. Save its forward transform
    # once: changing ell later changes only the Bessel integration kernel.
    # One iteration prepares one field on one worker: it lays out f/chi on
    # the padded ln(chi) array, expands it in Fourier modes (the powers of
    # chi of the header) and tapers the highest frequencies. Fields are
    # independent, and each writes only its own coefficient row.
    # A worker fully clears its row before inserting the physical samples,
    # including the unused tail left by rounding the FFT size upward.
    # One field per iteration (C lines 191-214).
    # OpenMP: parallel for over field, schedule(static) (C line 199)
    for field in range(nfield):
        id = 0
        id = omp.omp_get_thread_num()  # #ifdef _OPENMP
        if (inverse_power[field] != 0
                and inverse_power[field] != 2
                and inverse_power[field] != FFTLOG_RSD_COV):
            log.log_fatal("fftlog_create_cov: kernel must be power 0, 2 or FFTLOG_RSD_COV")
            raise SystemExit(1)
        work.inverse_power[field] = inverse_power[field]
        for node in range(nfft):
            work.real[id][node] = 0.0

        # Physical sample node sits at chi = chi_min*exp(node*dlnchi), array
        # index padding+node. Dividing f by chi applies the bias nu = 1.
        # The physical samples (C lines 216-225).
        for node in range(nchi):
            if not math.isfinite(radial[field][node]):
                log.log_fatal("fftlog_create_cov: radial input must be finite")
                raise SystemExit(1)
            chi = chi_min*math.exp(node*dlnchi)
            work.real[id][padding+node] = radial[field][node]/chi

        # New-array execution shares the recipe, not its original buffers.
        # Each field writes separate coefficients; a later inverse cannot
        # overwrite them because it uses the worker's scratch allocation.
        # FFTW's forward sign: X_j = sum_m real[m]*exp(-2 pi i j m/nfft),
        # stored for j = 0..nfft/2.
        # The forward transform (C lines 227-232).
        fftw.fftw_execute_dft_r2c(forward, work.real[id], work.forward[field])

        # Taper the top quarter of the stored frequencies: width = nfft/8 of
        # the nfft/2 frequency steps (the FAST-PT window of McEwen et al.,
        # arXiv:1603.04826, appendix on edge effects). x = position falls
        # from 1 at the first tapered node to 0 at the Nyquist frequency
        # nfft/2, and the taper is
        #   W(x) = x - sin(2 pi x)/(2 pi),  W' = 1 - cos(2 pi x).
        # W, W' and W'' join the untouched modes (W = 1) continuously and all
        # vanish at the Nyquist end. W = 0 there also removes the Nyquist
        # coefficient, whose frequency +nfft/2 is the same discrete mode as
        # -nfft/2; once multiplied by a complex kernel, its imaginary part
        # would be discarded by FFTW's c2r inverse.
        # The taper (C lines 234-250).
        width = nfft//8
        for node in range(nfreq-1-width, nfreq):
            position = float(nfreq-1-node)/width
            taper = position-math.sin(2.0*math.pi*position)/(2.0*math.pi)
            work.forward[field][node] *= taper

    # Every field's coefficients are saved; the forward recipe is no longer
    # needed. The inverse recipe stays in the workspace.
    # (C lines 253-256.)
    fftw.fftw_destroy_plan(forward)
    return work


# -----------------------------------------------------------------------
# Integrate each radial Fourier mode against a spherical Bessel function.
#
# One FFTLog transform has three steps: expand the radial input in
# powers of distance (the forward FFT saved by fftlog_create_cov),
# integrate each power against the Bessel kernel analytically (multiply
# its coefficient by a Mellin kernel), and add the integrated powers at
# every output k (one inverse FFT per field and multipole).
#
# A Fourier mode of f/chi becomes chi^s in f, where s=1+i eta.
# Substitution t=k chi gives k^-s times the Mellin integral
#   M_l(s) = integral_0^infinity dt t^(s-1) j_l(t)
#          = sqrt(pi) 2^(s-2) Gamma((l+s)/2)/Gamma((l+3-s)/2).
# Multiplying the Fourier coefficients by M_l performs this integral
# for all modes; the inverse FFT adds their contributions at each k.
#
# Compute gamma ratios for the first even and odd ell only. The identity
# Gamma(z+1)=z Gamma(z) advances each sequence by two multipoles:
#   M_(l+2)(s) = (l+s)/(l+3-s) M_l(s).
# For lensing, the radial input stays f = chi*W, as for density: the
# 1/(k chi)^2 stays inside the Bessel kernel, j_l(t)/t^2, instead of an
# external k^-2 with the input divided by chi^2. Its Mellin kernel is
# M_l(s-2) = M_l(s)/[(l+s-2)(l+3-s)], again from Gamma(z+1)=z Gamma(z).
# This avoids amplifying the observer endpoint by chi^-2 (N5K,
# arXiv:2212.04291, Eq. 24).
# For redshift space the kernel is j_l''(t). Integrating by parts twice
# (both boundary terms vanish inside the convergence strip),
#   integral dt t^(s-1) j_l''(t) = (s-1)(s-2) integral dt t^(s-3) j_l(t)
#                                = (s-1)(s-2) M_l(s-2),
# the lensing kernel times (s-1)(s-2). The radial input is again f = chi*W.
#
# The two padded origins set the Fourier phase. FFT index padding is
# anchored at k0=(ell+1)/chi_max; reading extra earlier/later indices
# extends the integration range without changing that phase anchor.
#
# PHYSICAL DERIVATION & LOGIC FLOW
# Notation: N = nfft, L = N*dlnchi (the ln(chi) period of the array),
# eta_j = 2 pi j/L, s_j = 1 + i eta_j, p = inverse_power (0 or 2).
#
# 1. Expansion (fftlog_create_cov). Array index m holds
#      chi_m = chi_origin*exp(m*dlnchi),
#      chi_origin = chi_min*exp(-padding*dlnchi),
#    and X_j = sum_m [f/chi](chi_m) exp(-2 pi i j m/N). Inverting,
#      f(chi) = (1/N) sum_j X_j chi_origin^(-i eta_j) chi^(s_j),
#    where a negative j carries the complex conjugate of X_|j|.
# 2. Bessel integral of one power, with t = k chi:
#      integral dlnchi chi^s j_l(k chi)/(k chi)^p = k^(-s) M_l(s-p).
# 3. Sum over powers:
#      F_l(k) = (1/(N k)) sum_j X_j M_l(s_j-p) (chi_origin k)^(-i eta_j).
# 4. Output grid. Inverse index n holds k_n = k_origin*exp(n*dlnchi),
#      k_origin = k0*exp(-padding*dlnchi),
#    so index padding holds k0 = (l+1)/chi_max. Then
#      (chi_origin k_n)^(-i eta_j) = phase_j exp(-2 pi i j n/N),
#      phase_j = (chi_origin k_origin)^(-i eta_j),
#    and chi_origin*k_origin = origin*k0 in the code: the product of the
#    two padded origins.
# 5. Sign. FFTW's c2r inverse sums exp(+2 pi i j n/N). The sum of step 4
#    is real, so it equals the FFTW inverse of conjugated coefficients:
#      scratch_j = conj(X_j * kernel_j * phase_j),
#    kernel_j = M_l(s_j) for p = 0, M_l(s_j-2) for p = 2 and
#    (s_j-1)(s_j-2) M_l(s_j-2) for FFTLOG_RSD_COV.
# 6. Normalization: transfer = inverse/(N k). FFTW does not divide by
#    N, and 1/k = k^(-Re s) is the non-oscillating factor of k^(-s); its
#    oscillating factor k^(-i eta) went into the phase of step 4.
# -----------------------------------------------------------------------
def fftlog_execute_cov(work: fftlog_workspace_cov, first: int, nell: int, wave: np.ndarray,
                       transfer: np.ndarray) -> None:
    """F_l(k) of every field for the consecutive multipoles l = first, ..., first+nell-1: the density Mellin
    kernels of the block, the shared output k grid of each multipole, then one inverse FFT per field and multipole,
    normalized by N k.

    Translates: cosmolike/covariances/fftlog_cov.c#fftlog_execute_cov (3ab49b0)

    Header (lines 49-57): first >= 2; nell <= 16 bounds the temporary Mellin kernels. The output k grid has
    nk = nchi+2*extra nodes and is shared by every field at a given ell: wave[index][q] = k0*exp((q-extra)*dlnchi),
    k0 = (l+1)/chi_max, with chi_max the last radial sample; its logarithmic step equals dlnchi, so a later k
    integral uses dlnk = dlnchi. transfer[index][field][q] is that field's F_l at wave[index][q]. All output entries
    are overwritten; arrays must not overlap.

    Parameters:
        work: the prepared workspace, of which only the worker rows and the kernel table are written.
        first: the first integer ell, >= 2.
        nell: the block length, 1..16.
        wave: [nell][nk], written: increasing positive k.
        transfer: [nell][field][nk], written: F_l(k).
    Returns: nothing; the results are written into wave and transfer.
    """
    # The kernel table holds 16 multipoles. l >= 2: the lensing integral
    # of j_l(t)/t^2 converges at Re(s) = 1 only for l >= 2, and spin-2
    # fields have no l < 2 modes.
    # Invalid blocks stop the program (C lines 338-346).
    if (first < 2
            or nell < 1
            or nell > 16):
        log.log_fatal("fftlog_execute_cov needs ell >= 2 and 1..16 multipoles")
        raise SystemExit(1)

    # Worker rows are indexed by thread number: a team larger than the one
    # counted at creation would index past the allocated rows.
    # The team check (C lines 348-355); #ifdef _OPENMP is taken.
    if omp.omp_get_max_threads() > work.nthreads:
        log.log_fatal("fftlog_execute_cov: recreate workspace for a larger team")
        raise SystemExit(1)

    # nfreq stored frequencies and nk output samples per transform. The
    # array period L = nfft*dlnchi in ln(chi) sets eta_j = 2 pi j/L.
    # chi_max is the last physical sample. origin*k0 = chi_origin*k_origin
    # is the product of the two padded origins of the derivation (step 4),
    # each padding samples below its first physical value.
    # The sizes and the two origins (C lines 357-368).
    nfreq = work.nfft//2+1
    nk = work.nchi+2*work.extra
    period = work.nfft*work.dlnchi
    chi_max = (work.chi_min
               * math.exp((work.nchi-1)*work.dlnchi))
    origin = (work.chi_min
              * math.exp(-2*work.padding*work.dlnchi))

    # Tabulate the density kernels M_l(s_j) of the whole block; every field
    # shares them. At one frequency the even and the odd multipoles form two
    # independent recurrences, so one task is a (parity, frequency) pair: it
    # evaluates M_l exactly for the first multipole of its parity and steps
    # up by two. Distribute frequencies as well as parity so the table
    # uses the whole team: 2*nfreq tasks, whatever the field count.
    # Workers store disjoint kernels; no Fourier sum is split among them.
    # The kernel table (C lines 370-415).
    # OpenMP: parallel for collapse(2) over (parity, node), schedule(static) (C line 377)
    if accel.USE_NUMBA and first+1.0 > 0.0 and isinstance(work.kernel, np.ndarray):
        # The array form of the loop below (accel.py): the log-gammas of all frequencies in one call each, the
        # seeds from them, and the recurrence in one kernel.
        etas = [2.0*math.pi*node/period for node in range(nfreq)]
        half_eta = np.array(etas)/2.0
        front = math.sqrt(math.pi)/2.0
        log2 = math.log(2.0)
        for parity in range(2):
            numerator, numerator_phase = gsl.gsl_sf_lngamma_complex_array((first+parity+1.0)/2.0, half_eta)
            denominator, denominator_phase = gsl.gsl_sf_lngamma_complex_array((first+parity+2.0)/2.0, -half_eta)
            # The seeds stay in Python: cmath.exp takes its sine and cosine from the C library's separate routines,
            # a kernel from its sincos, which can round differently (basics.cosmo_sincos).
            seeds = np.array([front*cmath.exp(nv-dv+1j*(eta*log2+nph-dph)) for eta, nv, nph, dv, dph in
                              zip(etas, numerator.tolist(), numerator_phase.tolist(), denominator.tolist(),
                                  denominator_phase.tolist())])
            _fftlog_execute_cov_mellin_nb(first, nell, nfreq, period, parity, seeds, work.kernel)
    else:
        for parity in range(2):
            for node in range(nfreq):
                eta = 2.0*math.pi*node/period
                s = 1.0+1j*eta

                # Seed l = first+parity from log-gamma: Gamma((l+1)/2) alone
                # overflows a double above l ~ 342, and |Gamma| underflows at large
                # eta (it decays like exp(-pi |eta|/4)), while the ratio of the two
                # Gammas stays moderate. GSL returns ln Gamma(z) = ln|Gamma(z)| +
                # i arg Gamma(z) as two results, for z = (l+s)/2 = (l+1)/2 + i eta/2
                # and z = (l+3-s)/2 = (l+2)/2 - i eta/2.
                # The two log-gammas (C lines 383-396).
                numerator = gsl.gsl_sf_result()          # logarithmic gamma amplitude
                numerator_phase = gsl.gsl_sf_result()    # gamma phase in radians
                denominator = gsl.gsl_sf_result()        # logarithmic gamma amplitude
                denominator_phase = gsl.gsl_sf_result()  # gamma phase in radians
                _, numerator, numerator_phase = gsl.gsl_sf_lngamma_complex_e(
                    (first+parity+1.0)/2.0, eta/2.0, numerator, numerator_phase)
                _, denominator, denominator_phase = gsl.gsl_sf_lngamma_complex_e(
                    (first+parity+2.0)/2.0, -eta/2.0, denominator, denominator_phase)

                # M_l(s) = sqrt(pi) 2^(s-2) Gamma((l+s)/2)/Gamma((l+3-s)/2), with
                # 2^(s-2) = (1/2) exp(i eta ln 2): sqrt(pi)/2 is the real prefactor,
                # eta ln 2 joins the gamma phases, and the amplitudes subtract.
                # The seed (C lines 398-404).
                mellin = (math.sqrt(math.pi)/2.0
                          * cmath.exp(numerator.val-denominator.val
                                      + 1j*(eta*math.log(2.0)+numerator_phase.val
                                            - denominator_phase.val)))

                # Store M_l for each multipole of this parity in the block, then
                # advance to l+2 with M_(l+2)(s) = (l+s)/(l+3-s) M_l(s). A block of
                # 16 takes at most seven steps from the exact seed.
                # The recurrence (C lines 406-413); Python's complex division may round differently from C's (GCC's
                # __divdc3, with scaling) in the last bits.
                for index in range(parity, nell, 2):
                    ell = float(first+index)
                    work.kernel[index][node] = mellin
                    mellin *= (ell+s)/(ell+3.0-s)

    # The reciprocal grid of each multipole. FFTLog's output has the same
    # logarithmic step as its input: k_q = k0*exp((q-extra)*dlnchi). Node
    # extra holds k0 = (l+1)/chi_max. Below k0 even the farthest shell has
    # k chi < l+1, before the first peak of j_l, which falls toward zero
    # like (k chi)^l there; node nk-1-extra holds (l+1)/chi_min. The extra
    # nodes at each end extend the k range beyond these two anchors.
    # The k grids (C lines 417-428).
    if accel.USE_NUMBA and isinstance(wave, np.ndarray):  # the Numba kernel of the loop below (accel.py)
        _fftlog_execute_cov_waves_nb(first, nell, nk, work.extra, work.dlnchi, chi_max, wave)
    else:
        for index in range(nell):
            k0 = (first+index+1.0)/chi_max
            for node in range(nk):
                wave[index][node] = k0*math.exp((node-work.extra)*work.dlnchi)

    # A transform belongs to one field and one ell: it applies steps 3-6
    # of the derivation to that field's saved coefficients. Collapse both
    # axes so the number of parallel tasks is not limited by the catalog
    # count. Each task writes its entire transfer row and borrows one
    # worker's scratch. The saved forward coefficients and plan remain
    # read-only.
    # One transform per (index, field) (C lines 430-545).
    # OpenMP: parallel for collapse(2) over (index, field), schedule(static) (C line 436)
    shared = None  # for the Numba path: the factors all fields share at one multipole
    for index in range(nell):
        for field in range(work.nfield):
            id = 0
            id = omp.omp_get_thread_num()  # #ifdef _OPENMP
            # phase_j = (origin*k0)^(-i eta_j) = exp(i j phase_step), with
            # phase_step = -2 pi ln(origin*k0)/L (step 4 of the derivation).
            # rotation = exp(i phase_step) turns phase_j into phase_(j+1).
            # The phase recurrence's constants (C lines 443-450).
            ell = float(first+index)
            k0 = (ell+1.0)/chi_max
            phase_step = -2.0*math.pi*math.log(origin*k0)/period
            rotation = basics.cexp_sincos(1j*phase_step)
            phase = complex(1.0)

            # Successive Fourier frequencies differ by a constant. Rotate the
            # phase rather than recomputing trigonometry for every coefficient;
            # reset it every 64 nodes to bound roundoff in that recurrence.
            # One iteration prepares the inverse coefficient of frequency node.
            # The inverse coefficients (C lines 452-480).
            if accel.USE_NUMBA:
                # The Numba kernels of the loop below (accel.py): what the fields share at this multipole (the three
                # forms of the kernel and the phases) once, at the first field, then this field's row from them.
                if field == 0:
                    if shared is None:
                        shared = np.empty((4, nfreq), dtype=np.complex128)
                        batch_in = np.empty((work.nfield, nfreq), dtype=np.complex128)
                        batch_out = np.empty((work.nfield, work.nfft))
                    _fftlog_execute_cov_factors_nb(work.kernel[index], nfreq, ell, period, phase_step, shared)
                power = int(work.inverse_power[field])
                _fftlog_execute_cov_coeffs_nb(work.forward[field],
                                              shared[0 if power == 0 else 2 if power == FFTLOG_RSD_COV else 1],
                                              shared[3], batch_in[field], nfreq)
                if field < work.nfield-1:
                    continue
                # The inverse transforms of all fields of this multipole in one batched call (each row's values are
                # those of its own call), then each field's normalization, as below.
                fftw.fftw_execute_dft_c2r_rows(work.inverse, batch_in, batch_out)
                for done in range(work.nfield):
                    _fftlog_execute_cov_scale_nb(batch_out[done][work.padding-work.extra:], wave[index],
                                                 transfer[index][done], nk, float(work.nfft))
                continue
            else:
                for node in range(nfreq):
                    if node % 64 == 0:
                        phase = basics.cexp_sincos(1j*(node*phase_step))

                    # Density (p = 0) uses M_l(s) from the shared table. Lensing
                    # (p = 2) divides by (l+s-2)(l+3-s), which turns it into
                    # M_l(s-2), the Mellin integral of j_l(t)/t^2. Redshift space
                    # multiplies that by (s-1)(s-2), the Mellin integral of j_l''(t).
                    kernel = complex(work.kernel[index][node])
                    if work.inverse_power[field] != 0:
                        s = 1.0+1j*(2.0*math.pi*node/period)
                        kernel /= (ell+s-2.0)*(ell+3.0-s)
                        if work.inverse_power[field] == FFTLOG_RSD_COV:
                            kernel *= (s-1.0)*(s-2.0)

                    # Step 5: the conjugate lets FFTW's exp(+i...) inverse evaluate
                    # the exp(-i...) sum of step 4. The product goes to this worker's
                    # scratch row; the saved coefficients are only read.
                    work.scratch[id][node] = \
                        (complex(work.forward[field][node])*kernel*phase).conjugate()
                    phase *= rotation

            # New-array execution of the shared inverse recipe: it reads this
            # worker's scratch row, which a c2r transform may overwrite, and
            # writes the worker's real row: real[n] = sum over frequencies.
            # The inverse transform (C lines 482-485).
            fftw.fftw_execute_dft_c2r(work.inverse, work.scratch[id], work.real[id])

            # Step 6: normalize and store F_l(k).
            #
            # The transfer at output node q is the inverse sum at index
            # padding-extra+q divided by N*k_q. N supplies the 1/N that FFTW's
            # unnormalized inverse omits; 1/k is the k^(-1) left by the bias
            # nu=1. Output node extra is inverse index padding, the anchor k0.
            # The two lanes hold two adjacent output nodes, q and q+1, of the
            # same field and multipole. Nothing is summed across lanes, and each
            # lane performs the scalar operations below (one multiply and one
            # divide, each rounded once), so SIMD and scalar results are bitwise
            # equal.
            #
            # scalar:
            #   for (int node=0; node<nk; node++) {
            #     output[node] = input[node]/(work->nfft*wave[index][node]);
            #   }
            # The shifted input and the output row (C lines 487-504).
            input = work.real[id][work.padding-work.extra:]
            output = transfer[index][field]

            if accel.USE_NUMBA:  # the Numba kernel of the normalization below (accel.py)
                _fftlog_execute_cov_scale_nb(input, wave[index], output, nk, float(work.nfft))
                continue

            # set1 duplicates N = nfft, converted to double, into both lanes so
            # both samples use the same normalization.
            # (C lines 506-508.)
            vlength = simde.simde_mm_set1_pd(float(work.nfft))

            # Two output nodes per step while node and node+1 are both valid;
            # an odd nk leaves the last node to the scalar statement below.
            # The loop's index carries on past it, so it is a while loop (C lines 510-537).
            node = 0
            while node+1 < nk:
                # loadu reads input[node], input[node+1], the unnormalized
                # inverse sums at k[node] and k[node+1], into lanes 0 and 1; it
                # does not require the shifted physical interval to start at a
                # 16-byte aligned address.
                vinput = simde.simde_mm_loadu_pd(input[node:])

                # loadu reads wave[index][node], wave[index][node+1], the two
                # wavenumbers, into lanes 0 and 1, matching vinput lane by lane.
                vwave = simde.simde_mm_loadu_pd(wave[index][node:])

                # mul forms N*k separately for the two wavenumbers:
                # scalar nfft*wave[index][q], rounded once.
                vscale = simde.simde_mm_mul_pd(vlength, vwave)

                # div applies the normalization independently in both lanes:
                # input[q]/(N*k_q), rounded once, the transfer F_l(k_q).
                vvalue = simde.simde_mm_div_pd(vinput, vscale)

                # storeu writes both results to ordinary adjacent output doubles,
                # output[node] and output[node+1], i.e. transfer[index][field]
                # [node..node+1]; both exist since node+1 < nk, and no alignment
                # is required.
                simde.simde_mm_storeu_pd(output[node:], vvalue)
                node += 2

            # Scalar remainder: the last node when nk is odd (always so for the
            # nonlimber_cov.c grid, nk = nchi+2*extra with nchi odd).
            # (C lines 539-543.)
            if node < nk:
                output[node] = input[node]/(work.nfft*wave[index][node])


# Release serially after all executions finish. No output borrows storage
# from the workspace, so returned transfer arrays remain valid afterwards.
# Each grouped array is one allocation, so one free releases it; the plan
# is released through FFTW.
def fftlog_free_cov(work: fftlog_workspace_cov) -> None:
    """Destroy the inverse plan and release every workspace array; call once, serially, after the last execution.

    Translates: cosmolike/covariances/fftlog_cov.c#fftlog_free_cov (3ab49b0)

    Parameters: work, the workspace (its arrays dropped).
    Returns: nothing.
    """
    # The plan through FFTW, then the grouped arrays (C lines 555-561).
    fftw.fftw_destroy_plan(work.inverse)
    # free(work->inverse_power): nothing in Python
    work.inverse_power = None
    # free(work->real): nothing in Python
    work.real = None
    # free(work->scratch): nothing in Python
    work.scratch = None
    # free(work->forward): nothing in Python
    work.forward = None
    # free(work->kernel): nothing in Python
    work.kernel = None
    # free(work): nothing in Python
    work = None  # noqa: F841


@accel.njit
def _fftlog_execute_cov_mellin_nb(first, nell, nfreq, period, parity, seeds, kernel):
    """Numba kernel of fftlog_execute_cov's table of Mellin kernels for one parity: at each frequency, the seed
    stored for the first multipole of the parity and stepped up by two with M_(l+2)(s) = (l+s)/(l+3-s) M_l(s), in
    the plain loop's operations and order. The complex division is written out as CPython's (the larger component
    of the divisor divides first, then two real divisions), so that each quotient is the plain loop's.

    Parameters: first, nell, nfreq, period: as there; parity (0 or 1); seeds [nfreq] (complex): M_l(s_j) at l =
        first+parity; kernel [>=nell][nfreq] (complex), written at the multipoles of this parity.
    Returns: nothing.
    """
    for node in range(nfreq):
        eta = 2.0*math.pi*node/period
        s = 1.0+1j*eta
        mellin = seeds[node]
        for index in range(parity, nell, 2):
            ell = float(first+index)
            kernel[index, node] = mellin
            top = ell+s
            bottom = ell+3.0-s
            if abs(bottom.real) >= abs(bottom.imag):
                ratio = bottom.imag/bottom.real
                denom = bottom.real+bottom.imag*ratio
                quotient = complex((top.real+top.imag*ratio)/denom, (top.imag-top.real*ratio)/denom)
            else:
                ratio = bottom.real/bottom.imag
                denom = bottom.real*ratio+bottom.imag
                quotient = complex((top.real*ratio+top.imag)/denom, (top.imag*ratio-top.real)/denom)
            mellin *= quotient


@accel.njit
def _fftlog_execute_cov_waves_nb(first, nell, nk, extra, dlnchi, chi_max, wave):
    """Numba kernel of fftlog_execute_cov's k grids, in the plain loop's operations.

    Parameters: first, nell, nk, extra, dlnchi, chi_max: as there; wave [>=nell][>=nk], written.
    Returns: nothing.
    """
    for index in range(nell):
        k0 = (first+index+1.0)/chi_max
        for node in range(nk):
            wave[index, node] = k0*math.exp((node-extra)*dlnchi)


@accel.njit
def _fftlog_execute_cov_factors_nb(kernel, nfreq, ell, period, phase_step, shared):
    """Numba kernel of what fftlog_execute_cov's coefficient loop computes alike for every field at one multipole:
    at each frequency the Mellin kernel as the density fields use it (shared[0]), divided by (l+s-2)(l+3-s) for
    lensing (shared[1]), and that times (s-1)(s-2) for RSD (shared[2]), and the output-grid phase (shared[3]),
    advanced by rotation and reset exactly every 64 nodes, in the plain loop's operations and order.

    Parameters: kernel [nfreq] (complex); nfreq; ell; period; phase_step; shared [4][nfreq] (complex), written.
    Returns: nothing.
    """
    rotation = cmath.exp(1j*phase_step)
    phase = complex(1.0)
    for node in range(nfreq):
        if node % 64 == 0:
            phase = cmath.exp(1j*(node*phase_step))
        value = kernel[node]
        shared[0, node] = value
        s = 1.0+1j*(2.0*math.pi*node/period)
        value /= (ell+s-2.0)*(ell+3.0-s)
        shared[1, node] = value
        value *= (s-1.0)*(s-2.0)
        shared[2, node] = value
        shared[3, node] = phase
        phase *= rotation


@accel.njit
def _fftlog_execute_cov_coeffs_nb(forward, value, phase, scratch, nfreq):
    """Numba kernel of fftlog_execute_cov's coefficient loop for one field and multipole, from the factors of
    _fftlog_execute_cov_factors_nb: the field's forward transform times its form of the kernel, times the phase,
    conjugated for the complex-to-real inverse, in the plain loop's operations and order.

    Parameters: forward [nfreq] (complex); value [nfreq] (complex), the kernel in the field's form; phase [nfreq]
        (complex); scratch [nfreq] (complex), written; nfreq.
    Returns: nothing.
    """
    for node in range(nfreq):
        scratch[node] = (forward[node]*value[node]*phase[node]).conjugate()


@accel.njit
def _fftlog_execute_cov_scale_nb(input, wave, output, nk, nfft):
    """Numba kernel of fftlog_execute_cov's normalization: output[q] = input[q]/(nfft*wave[q]), each lane of the
    two-lane loop and the odd tail rounded as the plain loop rounds them.

    Parameters: input [nk]; wave [nk]; output [nk], written; nk; nfft (as a double).
    Returns: nothing.
    """
    for node in range(nk):
        output[node] = input[node]/(nfft*wave[node])
