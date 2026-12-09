# The Fourier-space data vector

## The current result

DC1's Fourier-space data vectors, non-Limber and with Limber C_gs and C_gg, are frozen references of `tests/test_references.py`: The classes give them bit for bit, and agree with the translation within the tolerance of `docs/checks/real-space.md`. The Python–C gaps are within the spread of the C's own builds for the data vectors in both spaces, the Fourier project's own assembly included.

## Fourier space, the data vector

Assembled from the interface's Limber spectra (`fourier_dv.py`), since the Roman Fourier project is not checked out; the challenge's Fourier vector has massless neutrinos and Limber clustering.

| Comparison | C_EE | C_gs | C_gg |
|---|---|---|---|
| nofma vs default (floor) | 2.2e-15 / 6.7e-16 | 4.3e-13 / 8.9e-16 | 1.1e-15 / 2.2e-16 |
| O0 vs default (floor) | 2.3e-15 / 6.7e-16 | 4.3e-13 / 8.9e-16 | 1.4e-15 / 3.3e-16 |
| fastmath vs default (reordered) | 1.0e-15 / 2.2e-16 | 4.6e-15 / 2.2e-16 | 8.9e-16 / 2.2e-16 |
| **pycosmolike vs O0** (Nov 13) | 0 (all identical) | 0 (all identical) | 0 (all identical) |
| **pycosmolike vs default** | 2.3e-15 / 6.7e-16 | 4.3e-13 / 8.9e-16 | 1.4e-15 / 3.3e-16 |
| default vs the challenge's `challenge1.modelvector` | 1.8e-3 / 3.8e-4 | 1.8e-1 / 5.3e-4 | 2.4e-3 / 2.9e-4 |

Against the challenge: Δχ² = 1.72 for the C (C_EE 0.015, C_gs 0.043, C_gg 1.63), against 0.064 for the Fisher paper's model vector.

## The Roman Fourier project

CoCoA's Fourier-space project, github.com/CosmoLike/cocoa_roman_fourier at 36ae7a8 (Oct 16, 2026), cloned read-only into the build folder, built against the same core (default and O0, by the external harness) and driven as its likelihood does (`fourier_project.py`). Its vector: `init_binning_fourier(15, 30, 4000, 4000)`, then `compute_Mx2pt_N_masked<1,3>`: C_EE in Limber, C_gs and C_gg non-Limber below ℓ = 150 unless `adopt_limber_gs`/`_gg` is set, (1 + m) per source leg. Today's `combo_3x2pt.yaml` defaults are accuracy boost 2, `pk_z_refinement` 2 (a finer z grid for P(k, z)), and non-Limber C_gs and C_gg; the challenge's yaml sets the boost to 1.

Δχ² against the challenge's vector under its covariance (all / C_EE / C_gs / C_gg; 1528 kept entries); "z m" is `pk_z_refinement`, L0 non-Limber, L1 Limber:

| Vector | Δχ² vs the challenge |
|---|---|
| z2, L0 (the project's defaults at boost 1) | 5.22 / 0.014 / 0.43 / 2.03 |
| z1, L1 | 1.72 / 0.015 / 0.043 / 1.63 |
| z2, L1 | 0.52 / 0.014 / 0.042 / 0.46 |
| z4 or z8, L1 | 0.41 / 0.014 / 0.041 / 0.35 |
| the Fisher paper's vector | 0.064 / 0.008 / 0.018 / 0.043 |

Median |frac| is 4 to 4.5e-4 in every row. The challenge was made with Limber C_gs and C_gg. The Limber assembly of `fourier_dv.py` above equals the project's vector at z1, L1 to 3e-15 (1034 of 1528 entries identical).

Rounding floor, O0 vs default: 4.3e-13 in Limber; 8.7e-9 in the non-Limber C_gs (on entries above 1e-3 of their error; 1e-11 of the error in absolute terms).

pycosmolike, run through the translated core templates of the same calls (Nov 13, with the first `_translated/lib/gsl.py`; not rerun since): at z1, L1 bit-identical to O0 on all 1528 entries; at z2, L0, C_EE identical, C_gg within 1e-14, and C_gs different from O0 only in the five non-Limber bands below ℓ = 150, by at most 4.7e-8 (4e-11 of the error), from the FFT stand-in (`_translated/lib/fftw.py` uses NumPy's FFT, not bitwise FFTW's), which the non-Limber step amplifies as it amplifies the C builds' spread.

## Nov 15, 2026: the highest lens bin's C_gg, and the repeated z = 3.0 node

**The cause.** The Fisher paper's Fourier vector, like its real-space one, was made from the 2025 distance grid with the node z = 3.0 repeated (220 nodes). The 2025 Fourier build run on that grid gives the paper's vector to 6.2e-14; run on the 219 nodes that `"dc1"` was given until now, it gives C_EE and C_gs within 1.9e-5 of the paper, C_gg of lens bins 0–6 within 2.4e-14, and C_gg of the highest lens bin 2.9e-4 to 3.4e-4 above the paper at every multipole, the offset `"dc1"` showed. The 2025 build's exact C_gg of that bin moves by the same amount with the grid (−2.9e-4 to −3.2e-4 at ℓ = 50 to 3000), so the offset reported on Nov 14 between its exact spectrum and its table came from comparing the two grids, not from the table. So the offset is the repeated node, an input.

The repeat changes dχ/dz only between z = 2.97 and 3.07, by up to +0.9% below z = 3 and −0.5% above it (the 2025 `chi_all` takes the derivative from the neighboring nodes, which there are one-sided). Inside the highest lens bin (z 1.24 to 3.99, about a tenth of its galaxies between 2.9 and 3.1), the Limber integral samples that step at a few of its Gauss–Legendre nodes, so its effect depends on the rule: −3e-4 with the 2025 rule (60 nodes over [amin_lens, amax_lens]), +6e-5 with today's (128 nodes for C_gg, the range split at the near edge of the lens n(z) when magnification widens it; core 7e8f5d6, "cosmo2D: a lens range widened by magnification gets one Gauss-Legendre rule on the n(z) and one on the foreground," Sep 30, 2026). The 2025 core used 60 nodes for the Limber C_ss, C_gs, and C_gg; the squash dad0eed ("Squash merge with dev - version 4.0," Aug 25, 2025) made them 40, 90, and 90, and later commits 96, 64, and 128. Without the repeat, going back to the 2025 rules moves C_gg by at most 6.5e-5, and the C_gg block then differs from the paper by Δχ² 0.051, as the 2025 build on the same 219 nodes does (0.051); with the repeat, the rules move the highest lens bin by about 3.5e-4.

**The repeated node under `"dc1"`.** `cosmo3D.chi_all` and `a_chi` find the bracket by bisection, as the 2025 code did, and `generic_interface.set_distances` accepts the repeat (`docs/versions.md`, The settings, point 9); `camb_inputs.py` keeps it, and its inputs then equal the 2025 runs' bit for bit in both spaces. The Numba twins (`_chi_all_nb`, `_a_chi_nb`) bisect the same way: The `"dc1"` vectors with the kernels on and off are identical bit for bit (real space and the Fourier project), and `"3ab49b0"` is unchanged bit for bit (the real-space vector and both vectors of `fourier_dv.py`). `test_kernels.py` then passed in full (all 65 outputs identical). Against the Fisher paper's vectors (Δχ²):

| pycosmolike `"dc1"` | all | ξ+ | ξ− | γt | w |
|---|---|---|---|---|---|
| the repeated node | 0.012 | 2.5e-5 | 6.3e-5 | 4.8e-4 | 0.011 |
| the repeated node and the 2025 Limber rules | 0.00060 | 2.1e-5 | 4.9e-5 | 3.0e-4 | 6.7e-5 |
| Nov 14, 219 nodes | 0.0078 | 2.5e-5 | 6.3e-5 | 4.8e-4 | 0.0067 |

| pycosmolike `"dc1"` | all | C_EE | C_gs | C_gg |
|---|---|---|---|---|
| the repeated node | 0.059 | 1.8e-4 | 7.0e-4 | 0.057 |
| the repeated node and the 2025 Limber rules | 0.00077 | 5.1e-5 | 3.9e-4 | 4.7e-6 |
| Nov 14, 219 nodes | 0.036 | 1.8e-4 | 7.0e-4 | 0.034 |

The repeated node alone makes `"dc1"` farther from the paper, since 3ab49b0's rules sample its step differently; with the 2025 rules as well (60 nodes for the Limber C_ss, C_gs, and C_gg, one rule per lens bin; `docs/versions.md`, The settings, point 10), both spaces come within Δχ² 0.001 of the paper, the largest fractional differences 1.6e-3 (w) and 5.6e-4 (C_gs). With that change too, the `"dc1"` vectors with the kernels on and off are identical bit for bit (real space and the Fourier project), and `"3ab49b0"` is unchanged bit for bit (the real-space vector and both vectors of `fourier_dv.py`).

**A known limit.** What remains, Δχ² below 0.001 in each space, lies within the code differences of the squash dad0eed, which has no finer history in the repository (against the 2025 code on the same inputs, ec71741 differs by 0.0028 in real space, of which the Limber rules are part). It is not traced further.
