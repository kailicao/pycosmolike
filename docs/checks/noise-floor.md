# The noise floor, and the C builds compared

The C builds the comparisons use, and how far each code moves under a change that should change nothing: the floor below which a difference between the Python and the C says nothing.

## The C builds

All four compile the same sources as the Roman project's Makefile, with:

| Build | Flags |
|---|---|
| default | the Makefile's: `-O3 -march=native -flto=auto`, strict IEEE options, OpenMP; GCC fuses multiply-adds (`-ffp-contract=fast`) |
| nofma | default with `-ffp-contract=off` |
| O0 | `-O0 -ffp-contract=off`, OpenMP: no fused multiply-adds, no vectorized sums |
| fastmath | `-O3 -march=native -ffast-math`: deliberately reordered, not a valid build |

## Nov 18, 2026: the null change, each code's noise floor

Every value of CAMB's ln P_lin, ln P_lin,cb, and ln P_nl (all 630,000) shifted by log1p(ε), everything else unchanged, and the outputs compared with an unperturbed run of the same code, at DC1's real-space ML point: the C's default build, and the Python with its Numba kernels (4 threads for the covariance). One job at a time, peak 1.8 GB.

**The data vectors.** Both codes respond to ε = 1e-10 by exactly 1 + 1e-10, as a vector linear in P should. The departures from that scaling, the largest over the mask's kept entries, are the floor:

| | ξ+ | ξ− | γt | w | C_EE | C_gs | C_gg |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Python | 5.1e-14 | 6.5e-14 | 3.5e-12 | 6.1e-14 | 1.6e-15 | 4.9e-15 | 1.3e-15 |
| C | 1.4e-14 | 1.5e-14 | 3.3e-11 | 1.1e-14 | 6.7e-16 | 2.7e-15 | 6.6e-16 |

Δχ² of the change under the challenge's covariance: 2.9e-15 for both (the scaling itself). γt's larger floor is likely its non-Limber part (FFTLog below ℓ = 150), suspected in [`docs/checks/real-space.md`](real-space.md) (Real space, the data vector) of amplifying small changes (not traced). Against the Python–C differences of the unperturbed vectors: γt's (4.3e-12) is under the C's own floor (3.3e-11), so its probable cause (NumPy's FFT against FFTW) needs no further chase; w, C_EE, and C_gg (4.6e-14, 2.3e-15, 1.4e-15) are at the floor; C_gs (4.3e-13) is about 100 times the floor, but equal to the spread between the C's O0 and default builds (4.3e-13; the Python equals the O0 build there), a sensitivity the null change misses and the builds' compiler differences reach, so this block keeps the builds' spread as its tolerance; ξ± (2.6e-6 at the smallest angles) are far above the floor, as known (`gsl.py`'s Legendre derivatives, [`docs/checks/real-space.md`](real-space.md), Nov 14).

**The covariance.** The largest |ΔC_ij| / √(C_ii C_jj) over the kept matrix, against the same code's unperturbed run:

| Setting | Code | ε | Gaussian | SSC | connected | total |
| --- | --- | --- | --- | --- | --- | --- |
| `COV_LOW=1` | Python | 1e-10 | 2.0e-10 | 3.5e-7 | 4.2e-7 | 4.3e-7 |
| | | −1e-10 | 2.0e-10 | 3.0e-7 | 1.0e-6 | 9.7e-7 |
| | | 1e-12 | 2.0e-12 | 1.5e-7 | 4.0e-8 | 1.4e-7 |
| | C | 1e-10 | 2.0e-10 | 2.0e-7 | 5.5e-8 | 2.0e-7 |
| | | −1e-10 | 2.0e-10 | 2.2e-7 | 1.5e-7 | 2.1e-7 |
| | | 1e-12 | 2.0e-12 | 9.4e-8 | 5.7e-8 | 8.3e-8 |
| full accuracy | Python | 1e-10 | 2.0e-10 | 4.4e-7 | 6.5e-7 | 6.3e-7 |
| | | 1e-12 | 2.0e-12 | 1.2e-7 | 9.1e-8 | 1.0e-7 |
| | C | 1e-10 | 2.0e-10 | 2.8e-6 | 1.2e-7 | 2.8e-6 |
| | | 1e-12 | 2.0e-12 | 1.1e-7 | 1.9e-7 | 2.0e-7 |

The Gaussian part scales exactly (by 2ε, since it goes as P²). The non-Gaussian parts (super-sample and connected) change by 1e-7 to 3e-6 of the diagonal, 1,000 to 100,000 times the input, and barely less when ε falls a hundredfold: not a linear response but discrete jumps, of the kind an adaptive step, a bracket, or a switch makes when an input moves at all (where in the code was not traced). The entries hit hardest are, in the C, γt diagonal entries with a large super-sample share (20–30% of the total) and, in the Python, w entries; 311 (Python) and 378 (C) of the 1,950 kept diagonal entries change by more than 1e-8. The Python–C differences (1.35e-7 at full accuracy, 2.2e-7 at `COV_LOW=1`, [`docs/checks/covariance.md`](covariance.md)) are inside both codes' own floors (Python 1.0e-7 to 9.7e-7, C 8.3e-8 to 2.8e-6), which answers the note in [`docs/checks/covariance.md`](covariance.md) that at `COV_LOW=1` they are not all within the C builds' spread: The builds' spread underestimates the floor, which a change of 1e-12 in P already reaches.

**Tolerances it gives** for comparisons that are not bit for bit, each the larger of this floor and the C builds' spread: data vectors about 1e-13 (γt 1e-10, C_gs 1e-12), Δχ² far below 1e-10; the covariance's Gaussian part about 1e-13, its non-Gaussian parts about 3e-6 of √(C_ii C_jj) at full accuracy. Bit-for-bit checks (a kernel against its plain loop) stay as they are. In passing: The C's real-space `driver.py` ends with a segmentation fault (signal 11) after saving its vector, in both runs; the saved vectors equal those of Nov 13 bit for bit.
