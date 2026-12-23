# The covariance's choices

What `covariance_from_model(model, params, choices={...})` takes, and Cobaya's `covariance_choices` with it. Without a choice, the default holds: the data vector's own model where the C's covariance has it, and the C's treatment elsewhere. An unknown choice or value is refused. `format_differences(cov.differences)` shows, for a covariance made, what follows the data vector and what does not. How the choices are computed is in the docstring of `Covariance.compute` ([`covariance.py`](../pycosmolike/covariance/covariance.py)), and what they change in [`docs/checks/covariance.md`](checks/covariance.md).

| Choice | Values (the default first) | What it does |
|---|---|---|
| `ia` | `"model"`; a dictionary, such as `{"ia": "NLA", "A1": 0.5}` or `{"ia": "none"}` | The Gaussian part's alignments: the data vector's, or those given |
| `alignments` | `"none"`; `"linear"`, `"tatt"` | The super-sample and connected parts without alignments, with the linear ones (NLA, or TATT's A1), or with A2 and B_TA too, at tree level |
| `nonlinear_bias` | `None`; `"tree_level"` | The super-sample and connected parts with linear galaxy bias, or with b2 and its tidal bias bs2 at tree level |
| `nonlimber` | `"model"`; `True`, `False` | Non-Limber spectra in the Gaussian part: when the data vector has them, always, or never |
| `rsd` | `"model"`; `True`, `False` | Redshift-space distortions in the Gaussian part's clustering, likewise |
| `magnification` | `None`; `"model"` | A nonzero `<prefix>BMAG_<i>` is refused, or enters every part |
| `shear_calibration` | `True`; `False` | The data vector's calibration `<prefix>M<i>` on the sources' signal |
| `tables` | `"model"`; `"forecast"` | The power tables given to the data vector, or a CAMB run of the covariance's own |
| `neutrinos` | `None`; `"cb"` | A nonzero neutrino mass is refused, or the halo model follows the cold matter |
| `feedback` | `None`; `"suppress"` | The connected part without baryons, or with the tables' suppression (tables from a `FeedbackProvider`) |
| `spectra` | `"own"`; `"model"` | The Gaussian part's spectra from the covariance's own integrals, or the data vector's (real space) |
| `fourier_bands` | `"model"`; `"averages"`, `"centers"` | Each Fourier band as the data vector has it, averaged, or at its center |
| `galaxies` | `"bias"`; `"model"`, `"hod"` | Linear biases, or the data vector's HOD (`"model"`: where it has one; `"hod"`: refused without one). A prototype |
| `hod_connected` | `"bias"`; `"one_halo"` | With an HOD, the connected part's one-halo term from the biases, or from the HOD |
| `lens_noise` | `"survey"`; `"hod"` | The lenses' shot noise from the survey's densities, or from the HOD's |
| `tidal` | `None`; `"tree_level"` | The super-sample part without, or with, the matter's response to the long mode's tidal field |
| `long_mode` | `"footprint"`; `"flat_sky"`, `"full_sky"` | The long mode's variance from the footprint's angular power, from a disk of its area on the flat sky, or from the full sky's over the sky fraction |
| `response` | `"halo"`; `"tree_level"`, `"tree_level_today"` | The super-sample part's response to the long mode's density: the halo model's, or (47/21 − (1/3) d ln P/d ln k) P, the slope that of each redshift's nonlinear power or, as in CosmoCov, of today's |
| `survey_mean` | `"projected"`; `"local"` | The counts' response to their own mean: the projected spectra times each shell's mean, or, as in CosmoCov, −2 b P and −b P on each shell |
| `connected` | `"halo"`; `"none"` | The halo model's connected part, or none |
| `super_sample` | `"moves"`; `"response_held"` | From point to point, the whole super-sample part follows, or the responses stay those of the first point computed (in Cobaya, those of the point given as `covariance_held_at`) |
| `sky` | `"model"`; `"curved"`, `"flat"` | The angular bins' operators, averaged over each bin in every case: as the vector's `layout.sky`, or set here |
| `nz_at_zero` | `"refuse"`; `"keep"` | A point whose photo-z shift or stretch moves a bin's galaxies to z = 0 is refused, or computed |

**Named sets.** `choices="cosmolike"` is the C's own set, whatever the data vector has: no alignments, non-Limber spectra, no RSD, no calibration, bands averaged. `choices="cosmocov"` is the recipe of CosmoCov that made the challenge's covariance files: the same with Limber spectra, the response `"tree_level_today"`, the survey's mean `"local"`, a disk on the flat sky, and no connected part ([`docs/checks/covariance.md`](checks/covariance.md)). `choices={"set": "cosmolike", "rsd": True}` starts from a set and changes one choice at a time; in Cobaya, `covariance_choices: {set: cosmolike}`.

Beside the choices, the function's own arguments: `survey` (the area, the densities, and the shape noise; by default DC1's; in Cobaya, `covariance_survey`), `low` (True: a coarse accuracy, to try a script; `"middle"`: one within 0.3% of full accuracy's errors, in less time), `strict` (refuse a covariance that differs from the data vector's model in any aspect), and the controls of the accuracy (`accuracy_boost` and those of [`accuracy.py`](../pycosmolike/covariance/accuracy.py)).

## Refused points in a chain

Cobaya takes a refused point as one of zero likelihood, so a refusal cuts the prior. With DC1's sources, the first bin's galaxies reach z = 0 at a shift `roman_DZ_S1` below about −0.005, 1.8 of the challenge's prior widths (0.003). The adapter's log says when this happens. With `nz_at_zero: "keep"`, such points are computed: The covariance changes smoothly through −0.005 (by 0.7% of a variance at most for a step of 0.0005), and depends on its integration grid no more than elsewhere ([`tests/cov_nz_at_zero.py`](../tests/cov_nz_at_zero.py)).
