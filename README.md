# albireo

[![CI](https://github.com/tjayasinghe/albireo/actions/workflows/ci.yml/badge.svg)](https://github.com/tjayasinghe/albireo/actions/workflows/ci.yml)
[![Docs](https://github.com/tjayasinghe/albireo/actions/workflows/docs.yml/badge.svg)](https://tjayasinghe.github.io/albireo/)
[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)

albireo separates the spectra of the stars in a double- or multiple-lined spectroscopic
binary from a time series of composite spectra, and determines the orbit at the same time.
It works like the wavelength-space disentangling codes: for a trial orbit the component
spectra follow from a linear least-squares fit, here with a smoothing penalty, and the orbit
is adjusted around that fit. Compared with the established codes (KOREL, fd3, Spectangular
and shift-and-add), three things differ:

- Every disentangled spectrum has an uncertainty band. The smoothing penalty is treated as a
  Gaussian prior, so the regularized solution is the posterior mean of the spectra, and the
  matrix solved for it gives their covariance.
- The strength of the smoothing is fitted to the data, by maximizing the marginal
  likelihood, rather than set by hand or by the number of iterations.
- The orbit is sampled by Markov chain Monte Carlo (the No-U-Turn Sampler), not only
  optimized. The spectra are integrated out at every step, so the sampler explores only the
  orbital parameters, however many pixels there are.

PSOAP (Czekala et al. 2017) introduced a probabilistic treatment of this kind for spectral
segments of about 10 Å; albireo applies it to whole spectra, at a cost linear in their length.

The [method overview](docs/method.md) explains each step with figures and defines the
statistical terms, and the [comparison](docs/comparison.md) sets albireo beside KOREL, fd3,
Spectangular, shift-and-add and PSOAP. The package is written in JAX (float64), is
differentiable end to end, and runs on CPU or GPU. It is named after Albireo, the double star
in Cygnus.

> [!WARNING]
> **Status: pre-alpha.** The API is unstable and may change without notice.

## Quickstart

A simulated double-lined binary with a known injected orbit ships with the package, so
the first fit needs no data and no network:

```python
import albireo as ab

dataset, truth = ab.load_example("sb2_sim", with_truth=True)   # 12 epochs, one instrument

dis = ab.Disentangler(
    dataset,
    components=[ab.Star("primary", light=0.62), ab.Star("secondary", light=0.38)],
    orbit=ab.Orbit(period=ab.Between(5.5, 6.5), k=ab.Between([10.0, 10.0], [90.0, 90.0])),
    lsf={"DEMO": 6.5},                     # Gaussian LSF sigma in km/s
)
fit = dis.fit()                            # best fit of the orbit and the smoothing weights
post = fit.sample(seed=0)                  # NUTS over the orbit; spectra solved at each step
print(post.summary())

ab.plot_spectra(dis.grid, fit.spectra(), std=fit.std())
```

The semi-amplitudes are recovered to better than 0.1% of the injected values. No per-epoch
radial velocities are measured: the orbit is inferred directly from the spectra. The
annotated version is [`docs/quickstart.md`](docs/quickstart.md), and the low-level
equivalent is [`examples/00_quickstart.py`](examples/00_quickstart.py).

## Capabilities

### The disentangling

- **Joint inference of orbit and spectra.** For a trial orbit the component spectra follow
  from a regularized linear least-squares fit, and they are integrated out in closed form.
  The No-U-Turn Sampler therefore explores only the orbital and instrumental parameters, 10
  to 200 of them whatever the number of pixels, and the spectra with their covariance are
  recovered at each posterior draw.
- **Wavelength-space model on native pixel grids.** Data are never resampled: each
  spectrum is modelled on its own pixel grid with its per-pixel weights. Masks, chip gaps
  and cosmic-ray hits are pixels of zero weight, and non-uniform sampling and
  multi-instrument data sets need no special treatment.
- **Degeneracies made explicit.** The low-frequency separation degeneracy, the light-ratio
  versus line-depth degeneracy, and the systemic-velocity zero point are regularized with
  explicit prior scales and reported in the posterior. There is no default light fraction:
  the treatment must be declared, and per-epoch light fractions can be inferred where
  eclipses exist.
- **Instrumental and astrophysical nuisance components.** The model includes telluric
  absorption, nebular emission with a free amplitude per exposure, per-epoch response
  polynomials, per-instrument and wavelength-dependent line-spread functions with an
  optional Gauss-Hermite asymmetry, per-epoch noise rescaling, and first-order
  autoregressive correlated noise. Hierarchical triples are modelled as nested Keplerians.
- **Faint-companion detection for single-lined systems.** The companion semi-amplitude is
  scanned with the companion spectrum marginalized at every trial value, optionally with
  the primary semi-amplitude integrated out. Detection limits and false-alarm probabilities
  are measured by injection and recovery through the operators of the observed data set.
- **Observing-strategy forecasts.** The posterior covariance of the spectra does not
  depend on the observed fluxes, so the uncertainty band, the worst-determined spectral
  modes and the expected information gain of a planned set of epochs can be computed
  before the data are taken.

### Tools around it

- **Stellar labels for template selection.** Effective temperature, surface gravity,
  metallicity and projected rotation are fitted to the disentangled components against
  published synthetic grids (BOSZ, POLLUX). The dilution of both components is fitted
  jointly through a shared radius ratio. Two uncertainty estimates are reported: the
  formal covariance and the spread over refits of joint posterior draws.
- **Epoch radial velocities by TODCOR.** One velocity per component per epoch is measured
  by N-dimensional correlation against templates from a library, a label fit, or the
  disentangling itself. The correlation is evaluated as a weighted least-squares fit, so
  masks and mixed instruments need no special treatment. A Keplerian is fitted to the
  resulting table with the same solver and conventions as the joint model.
- **Archive access and preprocessing.** ESO Phase 3 and IRAF-style FITS spectra are read
  with the wavelength frame, time system and barycentric correction taken from the header.
  PEPSI products and APF exposures of the CPS pipeline are recognised by their headers; an
  APF exposure is calibrated with a wavelength solution, and its zero point and
  line-spread width are measured from its own telluric lines (experimental).
  The ESO archive is queried and downloaded from with the standard library only.
  Gaia DR4 RVS epoch spectra are retrieved by `source_id` with the double-lined transit
  velocities and the orbital solution, and become a dataset and a disentangler declared
  from the published orbit (experimental).
  Continuum normalization, noise estimation and masking are provided for reduced spectra
  that lack them.
- **A pipeline and command line.** `albireo run config.toml` reads each star's epochs,
  disentangles them, fits labels, measures velocities and fits the orbit. It writes
  tables, spectra with uncertainty bands, a JSON report and diagnostic figures. Stars run
  in parallel worker processes, and a failure is recorded without stopping the batch.
- **Gaia RVS simulation and benchmark.** `albireo.gaia` builds RVS epoch spectra of a
  binary as the archive delivers them (the S/N that follows from G_RVS, photon noise on the
  detector grid, the correlated noise of the delivered grid, the scanning-law cadence).
  `albireo.population` draws double-lined binaries from the field or from real catalogues.
  `scripts/gaia_rvs_benchmark.py` runs them through the pipeline at several levels of
  prior knowledge, from a known orbit to a blind period search, and reports how well the
  orbits, velocities, spectra and labels are recovered.

The scientific background and the literature behind each method are summarized in
[`docs/science.md`](docs/science.md).

## Command line

The command line needs the `io` and `plots` extras; see [Installation](#installation).

```bash
albireo demo                      # two simulated stars with known answers, offline
albireo init                      # writes an annotated albireo.toml
albireo run albireo.toml --jobs 4
albireo fetch 1605384768664712320  # a Gaia DR4 source: caches its spectra, prints its entry
```

Each star's output directory contains `summary.txt`, `result.json`, the velocity table,
the disentangled spectra with their uncertainty bands, the orbit, the labels and the
figures. The batch directory contains `results.csv` with one row per star. Light fractions
and the wavelength medium have no defaults and must be given in the configuration file.
See [`docs/tutorials/pipeline.md`](docs/tutorials/pipeline.md).

## Installation

albireo is not yet on PyPI. Install from a clone:

```bash
git clone https://github.com/tjayasinghe/albireo.git
cd albireo
pip install -e ".[dev]"
```

Python 3.12 or newer is required. JAX 64-bit mode is enabled when the package is imported;
all computation is done in float64.

Two optional extras exist. The core package imports neither, so a fit on a headless node
does not need them:

- `pip install -e ".[io]"` installs astropy for reading and writing FITS (`albireo.io`);
- `pip install -e ".[plots]"` installs matplotlib and ArviZ for `albireo.plotting` and
  the posterior diagnostics.

Every install command in the documentation takes this editable form until the first PyPI
release, when each becomes `pip install "albireo[...]"`.

For a GPU build, install the `jax[cuda]` wheel for the platform, following the
[JAX installation guide](https://docs.jax.dev/en/latest/installation.html).

## Low-level interface

`Disentangler` is a declarative front end. From the declaration it derives the solver's
velocity budget, the model grid margins, the conjunction phase and the smoothness
hyperparameters, and `dis.expert()` returns the model it built with its `priors`, `init`
and `fixed` dictionaries. The underlying classes and functions are the supported interface:

```python
import albireo as ab
import jax.numpy as jnp
import numpyro.distributions as dist

ds = ab.Dataset([ab.EpochData(wave=w, flux=f, ivar=iv, bjd=t, v_bary=vb, instrument="HERMES"), ...])
model = ab.MarginalOrbitModel(
    ab.LogGrid.from_wavelength_range(4000.0, 6800.0, dv_kms=1.0),
    ds,
    light_fractions=[0.62, 0.38],
    lsf_sigma_v={"HERMES": 4.0},
    v_rel_max_kms=250.0,   # velocity budget of the static solver; exceeding it is guarded
)
priors = {
    "period": dist.Normal(63.1, 0.01),
    "t_conj": dist.Normal(2457811.5, 0.1),
    "secosw": dist.Uniform(-1, 1),
    "sesinw": dist.Uniform(-1, 1),
    "k": dist.Uniform(jnp.array([5.0, 5.0]), jnp.array([120.0, 120.0])),
    "log_tau": dist.Normal(jnp.log(300.0) * jnp.ones(2), 3.0),
    "log_eta": dist.Normal(jnp.log(5.0) * jnp.ones(2), 3.0),
}
map_fit = ab.run_map(model.model(priors), init=init_values)          # MAP and ML-II
hyper = {s: map_fit.params[s] for s in ("log_tau", "log_eta")}
nuts_model = model.model({s: d for s, d in priors.items() if s not in hyper}, fixed=hyper)
mcmc = ab.run_nuts(
    nuts_model,
    rng_key=key,
    init=map_fit.params,
    inverse_mass_matrix=ab.laplace_inverse_mass(nuts_model, map_fit.params),
)
spectra = ab.posterior_spectra(model, mcmc.get_samples(), key, extra=hyper)
```

Reading archival spectra:

```python
ds = ab.read_dataset(
    "data/hr6819/*.fits",            # ESO Phase 3 or IRAF-style 1-D spectra
    instrument="FEROS",
    region=(4380.0, 4600.0),
    smooth_angstrom=120.0,           # continuum stiffness
)
ds = ab.Dataset(ab.share_wavelength_grid(list(ds)), frame=ds.frame)
grid = ab.LogGrid.covering(ds, dv_kms=1.5, v_margin_kms=90.0, lsf_sigma_kms=2.65)
```

The reader warns about every quantity it had to assume (frame, time system, wavelength
unit). See [`examples/03_hr6819_real_data.py`](examples/03_hr6819_real_data.py) for a
complete analysis of archival FEROS spectra.

## Documentation

- [`docs/quickstart.md`](docs/quickstart.md): the first fit, on packaged data.
- [`docs/method.md`](docs/method.md): what a fit computes, step by step, in the terms of a
  regularized least-squares fit, with figures and a glossary of the statistical terms.
- [`docs/comparison.md`](docs/comparison.md): albireo beside the other disentangling codes.
- [`docs/science.md`](docs/science.md): scientific background and references.
- [`examples/`](examples/): executable tutorials, each ending in assertions against the
  injected values. The same material is written out in [`docs/tutorials/`](docs/tutorials/).
- [`docs/math.md`](docs/math.md): the forward model, the marginal likelihood, the
  degeneracy analysis, and the estimators for labels and epoch velocities.
- [`docs/benchmarks.md`](docs/benchmarks.md): the validation and performance record.
- [`docs/reports/`](docs/reports/gaia-rvs-eclipsing-binaries.md): a simulated survey of
  7800 Gaia DR4 eclipsing binaries, with both velocities of every RVS transit measured by
  correlation and the orbits that follow.
- [`docs/reports/gaia-dr4-rv-quality.md`](docs/reports/gaia-dr4-rv-quality.md): a test of
  the Gaia DR4 epoch radial velocities and their errors, from the published values of 2.2
  million stars and from a second measurement of the epoch spectra of 21,633 stars.
- [`CONTRIBUTING.md`](CONTRIBUTING.md): development setup and test requirements.

The pages above are the published documentation, built with MkDocs Material:

```bash
pip install -e ".[docs]"
mkdocs serve
```

[`internal/`](internal/) holds maintainers' notes that are not part of that site: the
design decisions and architecture ([`internal/design.md`](internal/design.md)), the plan
and the stated non-goals ([`internal/roadmap.md`](internal/roadmap.md)), and the release
procedure ([`internal/releasing.md`](internal/releasing.md)). They are kept in the
repository because the code and the tests cite them.

## Citation

A methods paper is in preparation. Until it appears, please cite the repository; see
[`CITATION.cff`](CITATION.cff) and [`docs/citing.md`](docs/citing.md).

## License

BSD 3-Clause. See [`LICENSE`](LICENSE).
