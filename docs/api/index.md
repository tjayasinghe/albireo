# API reference

These pages are generated from the docstrings in the source and are the reference for the
package. The [method overview](../method.md) describes what a fit computes and maps each step
to its module, the [scientific background](../science.md) and the
[mathematical foundations](../math.md) explain the choices behind the code, and the
[tutorials](../tutorials/sb2-end-to-end.md) are worked examples.

Nearly every public name is re-exported at the top level, so `albireo.build_problem` and
`albireo.forward.build_problem` are the same function. The short form is preferred.

## Module overview

The path from a directory of FITS files to a posterior passes through the modules in
approximately this order:

| Stage | Module | Contents |
|---|---|---|
| Declare | [`albireo.facade`](facade.md) | `Disentangler`, the experimental front end that compiles a declaration into the modules below |
| Fetch | [`albireo.archive`](archive.md) | ESO ObsCore/TAP queries and resumable downloads; BLOeM targets resolved by name |
| Fetch | [`albireo.gaia_dr4`](gaia_dr4.md) | Gaia DR4 RVS epoch spectra, double-lined transit velocities and orbital solutions by `source_id`, read into a `Dataset` and a `Disentangler` declared from the published orbit (experimental) |
| Read | [`albireo.io`](io.md) | FITS to `RawSpectrum` to `EpochData`, with a warning for every assumption made |
| Read | [`albireo.pepsi`](pepsi.md), [`albireo.apf`](apf.md) | two instrument formats that `albireo.io` recognises: PEPSI products, and APF exposures extracted with a wavelength solution, a telluric zero point and a telluric line-spread width ([`albireo.telluric`](telluric.md)) |
| Repair | [`albireo.preprocess`](preprocess.md) | continuum, inverse variance, masks, one shared grid |
| Hold | [`albireo.data`](data.md) | `EpochData` / `Dataset`, the pure-NumPy containers for user data, and `LogGrid` |
| Build | [`albireo.forward`](forward.md) | `Dataset` + grid to `Problem`, the fixed-θ forward model |
| Evaluate | [`albireo.likelihood`](likelihood.md) | the marginal likelihood with the component spectra integrated out |
| Infer | [`albireo.inference`](inference.md) | the numpyro model, MAP, Laplace mass matrix, NUTS |
| Search | [`albireo.scan`](scan.md) | the SB1 faint-companion K₂ scan |
| Calibrate | [`albireo.calibrate`](calibrate.md) | injection–recovery detection limits and false-alarm probabilities |
| Forecast | [`albireo.forecast`](forecast.md) | the information that planned epochs would add, computable before they are taken |
| Stock | [`albireo.library`](library.md) | published synthetic grids in a standard form, with the wavelength medium declared and differentiable interpolation over them |
| Label | [`albireo.match`](match.md) | Teff / log g / [M/H] / *v* sin *i* against those grids, for template selection rather than abundance analysis |
| Measure | [`albireo.todcor`](todcor.md) | one velocity per component per epoch by N-dimensional correlation against templates (disentangled components, a label match, or a library), with calibrated errors and a batch driver |
| Export | [`albireo.curves`](curves.md) | the chi-square of one template at every epoch on a shared velocity axis, for orbit fits to the spectra of faint stars, written as the table nssvet reads (experimental) |
| Fit | [`albireo.templatefit`](templatefit.md) | library templates fitted to the epochs together with the velocities: the labels, rotation and light fractions of every star, their covariance, and the sensitivity of every velocity to them |
| Solve | [`albireo.rvorbit`](rvorbit.md) | a Keplerian fitted to that table with the same solver and conventions as the joint model, a period search, and the decisions an orbit makes for the epochs of a table: the order of two alike components and the minimum of a blended epoch |
| Run | [`albireo.pipeline`](pipeline.md) | every stage above for a list of stars from one declaration (`albireo run config.toml`), in worker processes, with structured products, figures and a record of failures |

[`albireo.gaia`](gaia.md), [`albireo.population`](gaia.md) and
[`albireo.benchmark`](gaia.md) are not stages of the path and are used to test it. They
provide a simulator of Gaia RVS epoch spectra, populations of double-lined binaries drawn
from the field or from real catalogues, and a benchmark that runs them through the pipeline
under knowledge tiers and reports the recovery.

[`albireo.eclipsing`](eclipsing.md) and [`albireo.survey`](survey.md) are a second test of
the path that skips the disentangling. The first draws detached eclipsing binaries as a
magnitude-limited catalogue lists them, with evolved stars, eclipse geometry and library
boxes that cover 3200 to 10,000 K. The second measures such a population by correlation
alone, a few seconds per system, and writes one table per system and one per epoch.

[`albireo.simulate`](simulate.md) provides the test data of the path: every closed-loop test is
written against the injected values it generates. It is not a stage. The response polynomial
it shares with the forward model, `chebyshev_response`, is defined in `albireo.forward`, so
the forward model does not import the simulator.

Three modules are lower-level than the rest and are documented for their numerics rather
than as entry points: [`albireo.operators`](operators.md) (shifts, convolutions and
rebinning, each with an exact adjoint), [`albireo.solver`](solver.md) (the block-tridiagonal
Cholesky, selected inverse and sampling), and [`albireo.kepler`](kepler.md) (a
differentiable Kepler solver).

## Conventions

- **Units.** Wavelengths are ångström and velocities are km/s throughout.
- **Masking.** A pixel is masked by setting `ivar == 0`. The model has no separate mask
  array, and data are never deleted or resampled to work around a gap.
- **Deviation spectra.** The component spectra the model solves for are deviations `d` from
  a normalized continuum, so the modelled flux is `1 + d`. Absorption is negative and
  emission is positive.
- **Guards.** Where a parameter leaves the range for which a structure fixed at build time
  was built (solver bandwidth, LSF kernel radius, eccentricity), the log-density returns
  `-inf` rather than an approximation.

Background and references: [science overview](../science.md).
