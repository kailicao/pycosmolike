# The version toggle

`pycosmolike.support.settings.cosmolike_version` is the one home of the toggle: its docstring lists what `"dc1"` switches. This page gives the toggle's settings, the evidence behind each difference, and the checks.

## The settings

`pycosmolike.support.settings.cosmolike_version` selects the code the translation reproduces ([`pycosmolike/support/settings.py`](../pycosmolike/support/settings.py)):

- `"3ab49b0"` (the default): the core translated here, as written. Its outputs are unchanged by the toggle (the real-space and Fourier-space vectors of the tests identical bit for bit, Nov 14, 2026).
- `"dc1"`: the June 2025 code used for the Roman data challenge DC1 and its Fisher paper (CoCoA aa1530b2, cocoa_roman_real 8a13be5, cocoa_roman_fourier 407a35a), as far as ten known differences reach (points 5–8 found by bisecting the core's history, Nov 14, 2026: the bisection, below; points 9 and 10 on Nov 15, 2026):
  1. **Galaxy–galaxy lensing in Limber.** Non-Limber galaxy–galaxy lensing came with core 7ce8a79 ("cosmo2D: non-Limber galaxy-galaxy lensing (C_gs_tomo, adopt_limber_gs)," Sep 28, 2026) and became the Roman default in cocoa_roman_real f75cc69 (Sep 28, 2026); under `"dc1"`, `init_adopt_limber_gs` keeps the Limber path whatever the likelihood passes.
  2. **The switch-to-Limber tolerance of the non-Limber w(θ), 0.01.** Core 8b3ec5a ("cosmo2D: w_gg_tomo switches to Limber at 0.2%, not 1%," Sep 30, 2026) made it 0.002 (`cosmo2D.c` line 1556; here `TwoPoint`'s `GG_NONLIMBER_TOLERANCE_DC1`, [`twopoint/two_point.py`](../pycosmolike/twopoint/two_point.py)).
  3. **The P(k, z) grids and growth factor of the 2025 likelihoods.** cocoa_roman_real 2af6a0e ("Update with lmax option," Jul 21, 2025) replaced the 2025 grids; later commits refined the z grid (b1a1718, Sep 21, 2026), moved the growth factor to the dense z grid and to k = 0.05/Mpc (138696e, Sep 30, and bbe52df, Oct 3, 2026), and added the cb spectrum (62f38cf, Sep 30, 2026). These live in the likelihood, outside the translated code: Under `"dc1"`, `likelihood_tables` ([`pycosmolike/cosmology/camb_run.py`](../pycosmolike/cosmology/camb_run.py), which the tests' [`camb_inputs.py`](../tests/camb_inputs.py) calls) builds the 2025 grids, G, and inputs (real and Fourier space differ).
  4. **CAMB 1.5.9, not 2.0.5.** CAMB is outside pycosmolike; CoCoA's CAMB pin changed in 74a1ccd3 (May 4, 2026). Under `"dc1"`, [`camb_inputs.py`](../tests/camb_inputs.py) warns once if the CAMB it imports is not 1.5.9. `"dc1"` needs CAMB 1.5.9 in its own environment (the tests install it in a folder of its own and put that on `PYTHONPATH`).

  5. **The linear Limber term of the non-Limber clustering split, P_lin(k, a).** Core 0082374 ("cosmo2D: separable growth in the subtracted Limber term of non-Limber C_gg," Sep 28, 2026) made it D(a)² P_lin(k, z = 0), to match the FFTLog term when growth is scale dependent (massive neutrinos); its message gives Δχ² 0.0083 in w for roman_real. Under `"dc1"`, `cosmo2D.C_gg_tomo_limber_work` reads P_lin(k, a) at each node.
  6. **The separable spectrum of that split anchored at z = 0.** Core 3c9ed69 ("cosmo2D: per-lens-bin pivot for the FKEM separable spectrum," Sep 28, 2026) anchored it at each lens bin's mean redshift; under `"dc1"`, `C_cl_tomo_core` and `C_gg_tomo_limber_work` take the z = 0 anchor, as the C's `COSMO2D_FKEM_PIVOT_Z0` does.
  7. **The 2025 table sizes: 300 scale factors and 350 multipole nodes, every node exact.** Core dad0eed ("Squash merge with dev - version 4.0," Aug 25, 2025) made them 225 and 300, 279910e ("Cosmo2d 50% faster on 3x2pt," May 9, 2026) 256 and 512, and a3d19e2 (Sep 28, 2026) added a coarse 192-node grid for the shear and galaxy–galaxy lensing tables; under `"dc1"`, `structs.reset_Ntable_struct` sets 300, 350, and no coarse grid.
  8. **The Fourier-space C_l read from the tables.** The 2025 Fourier assembly interpolated the C_l tables in ln ℓ at each multipole; core 05937ea ("small updates and bug fixes from YZ and JX cosmolike_core (SBU-cosmo org)," Apr 1, 2026) made it exact there. Under `"dc1"`, the Fourier assembly (`TwoPoint.C_ss_ells`, `C_gs_ells`, and `C_gg_ells`) reads `C_ss_tomo_limber`, `C_gs_tomo_limber`, and `C_gg_tomo_limber`.

  9. **The 2025 distance grid, with z = 3.0 twice.** The June 2025 likelihoods built z_1D from two grids that share the node z = 3.0, and the 2025 `chi_all` and `a_chi` found the bracket by bisection, which accepts the repeat (dχ/dz near z = 3 then comes from one-sided differences); 3ab49b0's `set_distances` refuses it. Under `"dc1"`, `cosmo3D.chi_all` and `a_chi` bisect as the 2025 code did, `generic_interface.set_distances` accepts the repeat (no segments, no bucket index), and `likelihood_tables` keeps it.

  10. **The 2025 Limber integration rules.** The June 2025 core integrated the Limber C_ss, C_gs, and C_gg with 60 Gauss–Legendre nodes (`60 + 50*high_def_integration`) over each lens bin's whole range; the squash dad0eed (Aug 25, 2025) made them 40, 90, and 90, later commits 96, 64, and 128, and core 7e8f5d6 ("cosmo2D: a lens range widened by magnification gets one Gauss-Legendre rule on the n(z) and one on the foreground," Sep 30, 2026) split a lens range widened by magnification into two rules. With the repeated node of point 9, whose step in dχ/dz these rules sample at a few nodes, the difference reaches 3.5e-4 in the highest lens bin's C_gg. Under `"dc1"`, `cosmo2D.create_cosmo_nodes_lens` takes one rule and the five Limber rules of C_ss, C_gs, and C_gg take `60 + 50*high_def_integration` nodes; the rules of the derivative and CMB-lensing spectra (`dC_ss_dlnk`, gk, ks, kk), not in the DC1 vectors, are 3ab49b0's.

  In Fourier space the 2025 code had Limber C_gs and C_gg; under `"dc1"` the Fourier assembly (`TwoPoint`'s `C_gg_ells`) takes the Limber C_gg too.

A configuration fixes the version when it is made (`accuracy.cosmolike_version`, from the package's setting at that moment): `settings.set_cosmolike_version("dc1")` after `from pycosmolike.support import settings`, or for scripts `PYCOSMOLIKE_VERSION=dc1` in the environment, or the setting itself in the configuration. The translated code's caches are not keyed on it, so a change of the package's setting after a model's setup raises ([`tests/guards.py`](../tests/guards.py)).

At the Fisher paper's maximum-likelihood points, `"dc1"` differs from the paper's vectors by Δχ² 0.0006 in real space (w 6.7e-5) and 0.0008 in Fourier space (C_gg 4.7e-6; the Fourier vector as the Roman Fourier project's likelihood assembles it), under the challenge's covariance, against 1.70 in each space for `"3ab49b0"` (with CAMB 2.0.5 and 3ab49b0's grids); the 2025 C build gives the paper's vectors to 7e-14. With points 1–8 alone they are 0.0078 and 0.036, and with point 9 but 3ab49b0's Limber rules 0.012 and 0.059; points 9 and 10 together are the cause of the offset of the highest lens bin's C_gg ([`docs/checks/fourier-space.md`](checks/fourier-space.md), Nov 15, 2026). What remains is within the code differences of the core's Aug 25, 2025 squash, which has no finer history, and is a known limit.

### The source edge, an option

The June 2025 code ended the source line-of-sight integrals at the table's top, zmax_all (CoCoA aa1530b2's `redshift_spline.c`, its `amin_source`); 3ab49b0 ends them at zmax_all + max(0, max_j Δz_j) (`zmax_source_photoz`, `cosmolike/redshift_spline.c`, lines 89–96), so that every source bin's integrals move with the largest positive shift. At the Fisher paper's MAP point the largest shift is Δz₂, and the moving edge alone makes `"dc1"`'s ∂/∂Δz₂ differ from the 2025 C build's by 2.9e-3 (relative norm; 0.2 in the cosmic-shear block, from the pairs with bin 8, whose n(z) reaches the table's top), against 1e-4 to 3.5e-4 for the other seven shifts. With the edge at zmax_all the difference is 3.5e-4. The edge is therefore an option, `accuracy.source_edge` (`"shifted"`, the default, `"fixed"`, or a redshift, for a vector smooth in the shifts: [`docs/checks/fisher.md`](checks/fisher.md); `pycosmolike.support.settings`), not an eleventh point of `"dc1"`: `"dc1"` keeps today's references, and the option reproduces the 2025 derivative where a Fisher analysis needs it ([`tests/source_edge.py`](../tests/source_edge.py): 3.54e-4 with the fixed edge, 2.91e-3 without, Dec 16, 2026; with every shift negative the two edges give the same vector, bit for bit). A fixed edge removes the coupling of every bin to the largest shift; a bin whose n(z) is nonzero at the table's top stays non-smooth in its own shift, under either edge.

### The magnification in clustering's non-Limber sums, an option

Until its commit ad317e3 (Sep 30, 2026), the core set the magnification's rows of clustering's non-Limber sums to zero outside the lens bin's own n(z), while the linear Limber term subtracted from them runs over everything in front of the lenses. With a magnification bias, w then misses the foreground's magnification squared at the multipoles below about 100. The challenge's magnified real-space vector (its alternate v11, b_mag = 0.3 i in lens bin i) was made with that code. `accuracy.nonlimber_magnification: nz_range` reproduces it: The Δχ² of w against the file, under the challenge's covariance and mask, is 101 with the default (`lens_range`, today's code) and 1.35 with the option (1.23 with `"dc1"` too). What is left is in lens bin 7, whose non-Limber sum stopped at a lower multipole in the file: stopped by hand between 30 and 60, it leaves 0.2 in all. The challenge's magnified Fourier-space vector is Limber: Δχ² 1.24 with Limber sums, 6.0 with the package's default, and 67 with the option. As with the source edge, `"dc1"` does not set it ([`tests/nonlimber_magnification.py`](../tests/nonlimber_magnification.py)).

## Why 3ab49b0 differs from the 2025 challenge vectors

The June 2025 code (CoCoA aa1530b2, cocoa_roman_real 8a13be5, cocoa_roman_fourier 407a35a), built out of tree in the build folder and run with CAMB 1.5.9 (CoCoA's 2025 version) on the 2025 likelihood grids, gives back the Fisher paper's vectors to 4e-14 (real) and 6e-14 (Fourier), Δχ² 0.0104 and 0.064 against the challenge. The gaps of 3ab49b0 (with CAMB 2.0.5) come from:

| Block (Δχ²) | Source | Evidence | Δχ² after it |
|---|---|---|---|
| γt (0.60) | Non-Limber galaxy–galaxy lensing became the default (it did not exist in 2025) | core 7ce8a79, "cosmo2D: non-Limber galaxy-galaxy lensing (C_gs_tomo, adopt_limber_gs)"; cocoa_roman_real f75cc69, "Non-Limber ggl default" (Sep 28, 2026) | 0.018 with `adopt_limber_gs` = 1; 0.002 also with the 2025 z grid |
| w (0.33) | The non-Limber clustering switches to Limber at 0.2%, not 1% | core 8b3ec5a (Sep 30, 2026), `cosmo2D.c` line 1556, its comment giving the accuracy reason | 0.036 at 1% with the 2025 inputs (a rebuilt copy) |
| w | The z grid of P(k, z): Today's at refinement 1 is coarser than converged; the challenge carries the 2025 grid | runs on both grids | 0.28 → 0.097 |
| C_gg (1.63) | The z grid of P(k, z) | refinement 1 → 4 | 1.63 → 0.35 (0.32 on the 2025 grid) |
| C_gg | CAMB 2.0.5 against 1.5.9 | same grids, both CAMB versions | 0.32 → 0.094 |

None of these is a bug in 3ab49b0: Two are deliberate model and accuracy changes, recorded in their commits, and two are inputs (the z grid, the CAMB version). Not settled: With identical inputs, today's core at the 1% tolerance still differs from the 2025 core by Δχ² 0.027 in w (smooth, growing with angle), and today's Limber C_gg differs from 2025's by 0.05 (integration accuracy ruled out). Both were traced by the bisection (Nov 14, 2026: the bisection, below). A side finding: At the real-space DC1 maximum-likelihood point (massive neutrinos, m_ν = 0.06 eV), `pk_z_refinement` 1 against 2 moves the vector by Δχ² 0.076 under the challenge's covariance; the likelihood's comment gives "at most 0.004" for the same change, and the two numbers were not measured at the same point.

## Nov 14, 2026: the version toggle (`cosmolike_version`)

The toggle (The settings, above; [`tests/README.md`](../tests/README.md) for the commands), at the Fisher paper's maximum-likelihood points.

`"3ab49b0"` (the default) after the toggle was added: the real-space vector and both Fourier vectors of `fourier_dv.py` (Limber and non-Limber C_gg) identical bit for bit to the vectors of Nov 14 ([`docs/checks/real-space.md`](checks/real-space.md), Nov 14).

`"dc1"`, with CAMB 1.5.9 on the 2025 likelihoods' grids (the inputs `likelihood_tables` makes are identical to those of the 2025 C build's runs, but for the repeated z = 3.0 in the 2025 z_1D grid, which today's interface refuses under `"3ab49b0"` (`"dc1"` accepts it since Nov 15, point 9)), against the Fisher paper's model vectors: Δχ² under the challenge's covariance (each block under its own sub-covariance) and max |frac| per block, over the mask's kept entries (entries below 1e-3 of the block's largest |value| left out of the fractional measure). Against the 2025 C build's vectors the numbers are the same to the digits shown (that build gives the paper's vectors to 7e-14).

| pycosmolike | all | ξ+ | ξ− | γt | w |
|---|---|---|---|---|---|
| `"dc1"`, Δχ² | 0.044 | 8.4e-5 | 2.0e-4 | 8.2e-4 | 0.027 |
| `"dc1"`, max \|frac\| | | 2.5e-4 | 3.4e-4 | 5.4e-3 | 1.6e-2 |
| `"3ab49b0"`, Δχ² | 1.70 | 7.1e-4 | 1.3e-3 | 0.60 | 0.31 |

| pycosmolike | all | C_EE | C_gs | C_gg |
|---|---|---|---|---|
| `"dc1"`, Δχ² | 0.073 | 1.5e-3 | 5.5e-3 | 0.050 |
| `"dc1"`, max \|frac\| | | 4.6e-4 | 2.6e-3 | 5.6e-4 |
| `"3ab49b0"`, Δχ² | 1.70 | 3.1e-3 | 0.021 | 1.63 |

The two residuals named above remain: w (Δχ² 0.027) and C_gg (0.050); the bisection below traces them.

The switches checked against the C: Today's C with the same settings (a copy of the core rebuilt at the 0.01 tolerance, `adopt_limber_gs` = 1, the same inputs) gives the same Δχ² against the paper (0.044; w 0.027), and pycosmolike's `"dc1"` vector differs from it as the Python differs from the C on Nov 14 (γt and w within 6.1e-14; ξ± up to 2.6e-6 at the smallest angles, from `gsl.py`; Δχ² 7.3e-10). In Fourier space, pycosmolike's `"dc1"` vector equals the O0 build's Limber assembly on the same inputs (C_EE and C_gg identical, C_gs within 4.4e-16), and the Fourier project's own assembly in Python ([`fourier_project.py`](../tests/fourier_project.py)) under `"dc1"`, with the likelihood's flags for non-Limber C_gs and C_gg, gives the Limber vector (C_gs and C_gg identical, C_EE within 4.4e-16).

## Nov 14, 2026: the bisection

The June 2025 core is cocoa-cosmolike-core e61785d ("updated links to get repo from sbucosmolike forks," Jun 12, 2025), whose `cosmolike/` equals CoCoA aa1530b2's. Each commit tested was built out of tree with the Roman real-space interface of its date, as that interface's makefile lists the sources, and run on the same inputs (CAMB 1.5.9 on the 2025 grids), with the known switches at their 2025 settings (Limber γt; w's tolerance 0.01). The build path rebuilds e61785d to 3e-14 of the 2025 build. Δχ² below is under the challenge's covariance, over the mask's kept entries.

**Real space.** The paper's real-space vector was made from a distance grid z_1D that repeats the node z = 3.0 (220 nodes); the 2025 code run on the 219 nodes that today's code accepts (`likelihood_tables` drops the repeat) differs from the paper by Δχ² 0.010, all in w (max |frac| 1.9e-3). The 2025 `chi_all` takes dχ/da from the neighboring nodes, so a repeated node changes it near z = 3; today's `chi_all` and `set_distances` refuse a repeated node (under `"3ab49b0"`; `"dc1"` accepts it since Nov 15, point 9). This is an input, not code. Against the 2025 code on the 219-node grid, today's code (with the known switches) differs by Δχ² 0.042 (w 0.025). The bisection of w:

| Core commit | Δχ² vs the 2025 code: all | w |
|---|---|---|
| ec71741 ("Small deletion on generic interface," Aug 25, 2025) | 0.0028 | 5.8e-4 |
| 9544956, 0c73862 (Apr 2 and 29, 2026) | 0.0031 | 7.6e-4 |
| 279910e ("Cosmo2d 50% faster on 3x2pt," May 9, 2026) | 0.0063 | 2.7e-3 |
| e7a51af (Sep 28, 2026) | 0.0038 | 2.7e-3 |
| 0082374 (Sep 28, 2026) | 0.039 | 0.023 |
| 3c9ed69 (Sep 28, 2026), and every later commit tested | 0.042 | 0.025 |

The commits found, all deliberate:

- **0082374** ("cosmo2D: separable growth in the subtracted Limber term of non-Limber C_gg," Sep 28, 2026): The non-Limber C_gg is C_FFTLog(P_lin) + C_Limber(P_δ) − C_Limber(P_lin), and the subtracted term changed from `p_lin(k,a)` to `gf*gf*p_lin(k,1.0)`, the separable growth of the FFTLog term. Its message: With massive neutrinos the two linear terms "never cancelled at high l: C_gg below the switch carried a -0.85% to -1.6% offset, and the 1% early exit fired near l = 50"; it gives Δχ² 0.0083 for roman_real.
- **3c9ed69** ("cosmo2D: per-lens-bin pivot for the FKEM separable spectrum," Sep 28, 2026): The separable spectrum became (D(z)/D(a_piv))² P_lin(k, a_piv), anchored at a_piv = 1/(1 + zmean(bin)), in the FFTLog term and the subtracted term; `COSMO2D_FKEM_PIVOT_Z0` keeps z = 0.
- **279910e** (May 9, 2026): The table sizes N_a 225 → 256 and N_ell 300 → 512. The 2025 core had 300 and 350; dad0eed ("Squash merge with dev - version 4.0," Aug 25, 2025) made them 225 and 300. a3d19e2 ("cosmo2D: internal coarse ell grid for the C_ss/C_gs tables," Sep 28, 2026) added a coarse 192-node grid.
- **05937ea** ("small updates and bug fixes from YZ and JX cosmolike_core (SBU-cosmo org)," Apr 1, 2026), for Fourier space: The 2025 Fourier assembly read `C_gg_tomo_limber(like.ell[i], nz, nz)` (and C_ss, C_gs), tables of 350 nodes in ln ℓ interpolated linearly; 05937ea changed it to `C_gg_tomo_limber_nointerp(like.ell[i], nz, nz, 0)`, exact at the multipoles. `fourier_dv.py`, which calls the exact spectra, gives Δχ² 0.064 against the paper even from the 2025 build (C_gg 0.055).

Today's C with the first three switched back (a rebuilt copy: tolerance 0.01, `COSMO2D_FKEM_PIVOT_Z0`, the subtracted term at P_lin(k, a), N_a 300, N_ell 350, no coarse grid) differs from the 2025 code by Δχ² 0.0013 (ξ+ 2.4e-5, ξ− 6.1e-5, γt 4.8e-4, w 4.5e-4). The remaining code difference is mostly in dad0eed, a squash of the 2025 development branch with no finer history in the repository (ec71741 against the 2025 code: 0.0028). The 2025 a_min (z = 10, today z = 40) changes nothing.

**pycosmolike.** The four were added to `"dc1"` (The settings, above, points 5–8). `"3ab49b0"` after the change: the real-space vector and both Fourier vectors of `fourier_dv.py` identical bit for bit to the vectors of Nov 14 ([`docs/checks/real-space.md`](checks/real-space.md), Nov 14). `"dc1"` in real space differs from the C copy above as the Python differs from the C on Nov 14 (Δχ² 7.3e-10; γt and w within 7e-14). The Fourier vector of `"dc1"` is now the project's assembly ([`fourier_project.py`](../tests/fourier_project.py); [`tests/README.md`](../tests/README.md)). Against the Fisher paper's vectors (Δχ², max |frac|):

| pycosmolike `"dc1"` | all | ξ+ | ξ− | γt | w |
|---|---|---|---|---|---|
| after the bisection, Δχ² | 0.0078 | 2.5e-5 | 6.3e-5 | 4.8e-4 | 0.0067 |
| after the bisection, max \|frac\| | | 4.2e-4 | 3.2e-4 | 3.1e-3 | 1.9e-3 |
| Nov 14, Δχ² | 0.044 | 8.4e-5 | 2.0e-4 | 8.2e-4 | 0.027 |

| pycosmolike `"dc1"` | all | C_EE | C_gs | C_gg |
|---|---|---|---|---|
| after the bisection, Δχ² | 0.036 | 1.8e-4 | 7.0e-4 | 0.034 |
| after the bisection, max \|frac\| | | 8.4e-4 | 1.4e-3 | 2.8e-4 |
| Nov 14, Δχ² | 0.073 | 1.5e-3 | 5.5e-3 | 0.050 |

Not to rounding. What remains:

- **Real space, w (0.0067):** mostly the repeated node of the 2025 distance grid, an input (the code alone leaves 4.5e-4 in w against the 2025 code on 219 nodes).
- **Fourier space, C_gg (0.034):** 0.033 of it is the highest lens bin, where `"dc1"` lies 2.5e-4 above the paper at every multipole (other bins about 1e-5, up to 2e-4 at the two lowest multipoles of the first lens bin). The 2025 build itself shows it: Its exact C_gg of that bin (the vectorized binding) lies 3e-4 above its own table (the paper's), while today's exact C_gg agrees with the 2025 exact one to 6e-5. Not settled: why the 2025 table and the 2025 exact spectrum of that bin differ.
- **Both spaces:** the code differences of the Aug 25, 2025 squash (about Δχ² 0.001), not traced further.
