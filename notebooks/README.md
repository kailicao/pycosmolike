# Tutorials: a DC1 explorer

Six notebooks on the inputs of the Roman data challenge DC1, each run from top to bottom with its outputs kept, and each ending with what its own output shows. They import the installed package (`pip install .[camb]`, with matplotlib) and read the challenge's files from the folder in the environment variable `PYCOSMOLIKE_DATA`, laid out as `tests/README.md` (What they need) says; the files are not part of the package, and the wheel leaves the notebooks out.

| Notebook | What it shows | Time on one thread |
| --- | --- | --- |
| `01_data_vector.ipynb` | The real-space vector at the maximum-likelihood point against the challenge's data: its χ², the blocks plotted with their error bars, and each block's signal-to-noise. | 23 s |
| `02_cosmology.ipynb` | How the vector follows Ω_m and A_s, through `likelihood_tables` (one CAMB run per point), and a derivative checked at two step sizes. | 43 s |
| `03_nuisance.ipynb` | Which blocks each of the 26 nuisance parameters moves, the cosmology's tables reused. | 27 s |
| `04_model_options.ipynb` | Options beyond DC1's model (TATT alignments, the one-loop bias, magnification, Limber, the linear power spectrum, the Akima n(z)) and how far each moves the vector. | 113 s |
| `05_fourier_space.ipynb` | The Fourier-space vector of the Roman Fourier project's dataset and its χ². | 20 s |
| `06_covariance.ipynb` | The covariance at the coarse accuracy: its three parts and its correlation matrix, beside the challenge's. | 36 s |

The times are those of the run that wrote the kept outputs, the six at once on a shared node of a cluster (load average about 10), with the kernels already compiled in Numba's cache; on an empty cache, each took 18 to 28 s more.

**Running them.** With Jupyter: `jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb`. Without it, `python dev/run_notebooks.py notebooks/*.ipynb` runs each notebook's cells in order, each notebook in its own process, and writes the outputs back, stopping at the first error.
