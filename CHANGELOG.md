# Changelog

All notable changes to albireo are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and albireo uses
[semantic versioning](https://semver.org/spec/v2.0.0.html), with the caveat that while the
version is below 1.0 the public API may change in any release.

Below 1.0 that caveat applies to every module, but the modules are not equally settled.
The three tiers below state where changes are expected.

- **Supported.** This tier is the model layer: `data`, `grids`, `preprocess`, `forward`,
  `likelihood`, `priors`, `inference`, `kepler`, `operators`, `scan`, `calibrate`,
  `simulate`, `examples`, `io`, `results` and `plotting`. A change here is recorded below
  with the action it requires.
- **Experimental.** These modules are marked as such in their docstrings: `facade` (the
  `Disentangler` declaration) and `specs` (its parameter specifications), `pipeline`
  together with the `albireo` command line and the TOML schema it reads, `todcor`,
  `rvorbit`, `curves`, `library`, `match`, `templatefit`, `forecast`, `archive`, `handoff`, and the
  instrument readers `pepsi` and `apf` with the telluric line list `telluric`, and the
  Gaia DR4 archive client and reader `gaia_dr4`. Their
  names and interfaces are not settled and may change in any release below 1.0. Each is a
  convenience over the model layer, where the same computation is available directly.
- **Internal.** `assembly` and `solver` have no stability guarantee.

Every name above is re-exported at the top level, so the marker is on the module, not on
the import path.

This file records what changed. The reasons are recorded elsewhere:
[`internal/design.md`](internal/design.md) §2 is the decision record, and
[`docs/benchmarks.md`](docs/benchmarks.md) is the validation and performance record.

## [Unreleased]

### Added

- **A BOSZ 2024 box from 10,000 to 16,000 K for late-B stars.** `bosz2024-lateb-rvs` and
  `bosz2024-lateb-r20000` cover 10,000 to 16,000 K in 500 K steps, log g 3.0 to 5.0 and
  [M/H] -1.0 to +0.5, the top of BOSZ 2024. All 455 nodes are published and ATLAS9
  (verified against the archive listing on 2026-12-16, a harvest of which is a test
  fixture), and the bottom row is the top row of the hot box. The download is 687.8 MB
  once; the caches are 4.9 MB (RVS) and 51.4 MB (optical). `crossval_library` at doubled
  spacing gives an rms error in normalized flux of 0.21% (RVS) and 0.093% (optical) for
  the cubic. The caveats state that the grid is LTE and which lines are biased by it, that
  the Paschen wings leave no continuum pixel in the RVS band, and how wide the Balmer
  wings are against the default knots of `Fit.renormalize_epochs`.
  `scripts/bosz_lateb_checks.py` prints the numbers the caveats quote, and
  `scripts/bosz_lateb_closed_loop.py` disentangles and label-fits simulated late-B SB2s
  from the box. In the optical (R = 10,000, S/N 150, 20 epochs) a fit in the right basin
  recovers log g to 0.013 dex. `Fit.renormalize_epochs` at its default 12 Angstrom knots
  moves log g by up to 0.205 dex, and at 100 Angstrom knots by at most 0.008 dex. In the
  Gaia DR4 RVS epoch product at S/N 80 none of three simulated pairs is disentangled;
  the caveats state both results.

- **Non-LTE B-star entries from TLUSTY BSTAR2006, and `ingest_tlusty`.**
  `tlusty-bstar2006-rvs` and `tlusty-bstar2006-r20000` are the solar, 2 km/s set of Lanz &
  Hubeny (2007): Teff 15,000 to 30,000 K in 1000 K steps and log g 3.0 to 4.75 in 0.25 dex,
  128 models, with no metallicity axis. The authors' site no longer serves the grid, so
  `ingest_tlusty` fetches the 359.1 MB archive file from the Internet Archive's capture of
  2020-12-29 in byte ranges, accepts it only with its pinned size and SHA-256, normalizes
  the intrinsic spectra by their continuum files and convolves them to R = 20,000. The
  continuum is kept as the Eddington flux, the quantity of the BOSZ continuum: at 15,000
  and 16,000 K the TLUSTY continuum is 0.95-0.99 of the BOSZ one. The grid's terms allow
  non-commercial use only and forbid redistribution without the authors' permission;
  `library_info` states them and the build prints them. `crossval_library` at doubled
  spacing gives 0.061% (RVS) and 0.075% (optical) for the cubic. Where the families overlap,
  the non-LTE spectra at 15,000 K fitted with the LTE late-B box come out 0.19-0.28 dex high
  in log g in the optical and 746-2163 K cool in the RVS band; the caveats of both state
  this. `scripts/tlusty_bstar2006_checks.py` prints the numbers, and
  `scripts/bosz_lateb_closed_loop.py --library tlusty` runs the closed loop on an early-B
  pair.

- **Localization, binomial intervals and trials that depart from the scan in
  `detection_limit`.** Every trial now records the trial K2 at its peak
  (`DetectionLimit.null_k2_peaks`, `signal_k2_peaks`, `signal_k2_true`), and
  `DetectionLimit.localization` counts the injected trials that are detected and peak
  within `k2_tolerance` of the injected K2 (default: the larger of the largest step of the
  K2 grid and the largest LSF width), reported beside the completeness, since a peak at
  the wrong semi-amplitude detects something other than the injected companion.
  `completeness_interval()`, `localization_interval()` and `false_alarm_interval()` give
  two-sided Clopper-Pearson intervals from the stored trials. Four options draw the trials
  from a model other than the scan's, which is unchanged: `k2_true=(low, high)` draws
  each injected K2 uniformly from an interval, so that companions fall between the trial
  values; `draw_k1_sigma` draws the injected K1 about the assumed value in every trial,
  the companion-free ones included; `draw_noise_scale` and `draw_noise_correlation` give
  the drawn noise its own standard deviation relative to the dataset's errors and its own
  AR(1) coefficient; and `draw_templates="posterior"` injects a draw from the conditional
  posterior of the no-companion fit in each trial instead of its posterior mean. Each
  departure draws from a stream of the trial's seed that the others do not use, and with
  all of them off the trials are those of the earlier calibration, draw for draw (the
  null and injected peaks of the test fixture and of the Gaia DR4 record are identical).
  `summary()` adds the detected and localized counts at the quoted rung and names the
  departures. No action is required. The method is in `docs/math.md` §6.2, the
  decisions in `internal/design.md` D79, and the measurement on Gaia DR4 spectra in
  `docs/benchmarks.md`.
- **Per-epoch chi-square curves against velocity (experimental).**
  `velocity_curves(dataset, template, velocity)` (`albireo.curves`) evaluates, at every
  epoch, the chi-square of the one-template fit of `todcor` on a shared axis of trial
  velocities, exactly at the fractional shift of each velocity, so that every epoch has the
  same axis in either frame. An orbit can then be fitted to the sum of the curves of epochs
  too faint for a velocity each. `VelocityCurves.write()` writes a long CSV table
  (identifier, velocity, chi-square less the epoch's minimum, BJD, flag) in the form nssvet
  reads, and beside it a JSON description with each epoch's minimum and null chi-square,
  degrees of freedom and status, the epochs left out before the call and the settings;
  `read_velocity_curves()` reads both back. `GaiaDR4Source.velocity_curves()` labels the
  epochs by `transit_id`, flags the transits with deblended CCD spectra, records every
  transit the dataset leaves out with its reason, and keeps the published flux errors,
  because a curve is a diagonal chi-square (with `ERROR_SCALE` the curves would be 1.38
  times too steep). The decisions are in `internal/design.md` D78 and the interface in
  `docs/api/curves.md`.
- **A study of the velocity bias from a blended companion on Gaia DR4 spectra.**
  `scripts/gaia_dr4_blending.py` adds the light of a simulated companion to the RVS epoch
  spectra of Gaia DR4 1826385849976147840 through the source's own forward model, and
  measures the shift of K1 under the one-star disentangling, one-template velocities and
  three fixed-weight models, for 22 companions from 4500 to 10,000 K, at rest or in
  antiphase, in a noise-free layer and in 12 paired draws of DR4-like noise. Every
  companion lowers K1. At 10% of the light the disentangling K1 moves by -0.70 to
  -3.55 km/s, most for cool, sharp-lined companions and for a companion with the
  primary's spectrum; neither a two-star model nor a static spectrum removes the shift.
  On the reference source, a companion that the calibrated scan detects in 7% of trials
  lowers K1 by 1.65 standard deviations. The record and its figure are in
  `docs/benchmarks.md`. No module of the package changes.
- **A calibration of the faint-companion scan on Gaia DR4 spectra with trials that depart
  from it.** `scripts/gaia_dr4_k2_calibration.py` runs `detection_limit` with the new
  options on Gaia DR4 1826385849976147840 in seven configurations, and draws
  companion-free trials for 30 SB1 control sources, whose own peak D tests the size of
  each null. On the 28 controls without a likely companion, white draws at the published
  errors leave too many controls above every draw (5 of 28, 1.3 expected), DR4-like noise
  on the posterior-mean templates gives a null that is too high, and DR4-like noise with
  posterior templates is not rejected. On the reference source, companions injected at
  20% of the light are detected in 28 to 30 of 30 trials but peak within 11.6 km/s of
  their K2 in 7 to 9, and with a static spectrum in both models at most 11 of 30 are
  detected. The record and its figure are in `docs/benchmarks.md`.
- **A test of the faint-companion scan on Gaia DR4 spectra.**
  `scripts/gaia_dr4_k2_scan.py` runs `k2_scan` and `detection_limit` on the RVS epoch
  spectra of the single-lined source Gaia DR4 1826385849976147840 (P = 164 d, mass
  function 1.74 solar masses) and of eleven SB1 and twelve constant control sources, with
  the declaration varied one element at a time and companion-free draws under three noise
  models. On that source the statistic, D = 25.0, exceeds every companion-free draw and
  every control without a likely companion, but it does not localize K2, and with a static
  spectrum in both models it falls to 4.0 and is flat in K2; the companion-free draws are
  not valid for that configuration. D depends more on the companion's curvature weight and
  the light fractions than on K1 or the ephemeris, and the white noise that
  `detection_limit` draws is narrower than the spread of D over real SB1 sources. Two of
  the eleven SB1 controls probably hold a companion. The record and its figure are in
  `docs/benchmarks.md`. No module of the package changes.
- **A test of the Gaia DR4 radial velocities against the epoch spectra.**
  [`docs/reports/gaia-dr4-rv-quality.md`](docs/reports/gaia-dr4-rv-quality.md) reports two
  tests of the published epoch velocities and their errors. The first uses the published
  values alone, 60,418,987 valid epoch velocities of 2,226,663 stars read from the DR4 bulk
  repository. The second measures the velocities again from the published epoch spectra of
  21,633 stars with `todcor` and one synthetic template. The published epoch errors are
  right to 10 percent from G_RVS = 5 to 12.5; they are too large by 4 to 7 percent at 9 to
  10.5, too small fainter than 12.5 and too small for templates hotter than 7500 K. On the
  same transits the scatter of the second measurement is 1.02 to 1.08 times that of the
  published velocities. Two residuals are not described in the DR4 papers: the source
  velocity of a star fainter than G_RVS = 11 lies below the median of its own epoch
  velocities, and the two fields of view differ in the median by −0.08 km/s at G_RVS = 11
  and −0.33 at 13. Between 7000 and 10,000 K the second measurement lies 1.0 to 3.5 km/s
  below the published velocities, increasing with rotation; standards and cluster members
  indicate that the larger part is probably a bias of the second measurement for rapid
  rotators. Fainter than G_RVS = 13, where the pipeline flags 64 to 95 percent of the
  transits invalid, the velocities published for the flagged transits hold 0.6 to 4 times
  the information of the valid ones, and the second measurement holds no more on those
  transits. A circular orbit at a known ephemeris fitted to the spectra themselves,
  through the chi-square of each transit over velocity (`gaia_dr4_rv_quality.py curves`),
  has an error of the semi-amplitude of 2.5 km/s at G_RVS 13 to 13.5, against 3.1 from
  epoch velocities of the second measurement and 4.5 from the valid published ones, for
  the same stars; both tests use stars of constant velocity. The page sets sixteen
  statements of the DR4 papers against these measurements. It, its fourteen figures and
  its numbers are written by
  `scripts/gaia_dr4_rv_quality_write.py` from the tables of
  `scripts/gaia_dr4_rv_quality_report.py`; the data are read by
  `scripts/gaia_dr4_rv_quality_bulk.py` (which needs `pyarrow`) and measured by
  `scripts/gaia_dr4_rv_quality.py`. No module of the package changes.
- **Gaia DR4 epoch spectra by `source_id` (experimental).** `albireo.gaia_dr4` retrieves,
  for one source or many, the RVS epoch spectra (`rvs_epoch_spectrum`), the double-lined
  transit velocities (`rvs_epoch_parameters_double`), the orbital solutions
  (`nss_two_body_orbit`) and the per-source flags, through the archive's DataLink and TAP
  services with the standard library, and caches every table. `fetch_gaia_dr4(source_id)`
  returns a `GaiaDR4Source`, whose `dataset()` is a `Dataset` in the barycentric frame with
  BJD in TDB, whose `velocity_table()` holds Gaia's own velocities in the order of the
  orbit, whose `rv_orbit()` fits a Keplerian to them with or without a published order,
  and whose `disentangler()` is a `Disentangler` declared from the published or fitted
  orbit. The declaration takes the conjunction about the published one by default (within
  0.05 P, narrower where an eccentric orbit brings the other component's conjunction
  closer), because the spectra do not determine which star is which and the phase scan
  exchanged the names on the example source. `EclipsingSpectroSB2` solutions, which
  publish the mass ratio instead of K2, are read as double-lined, and their published
  G-band luminosity ratio gives the light fractions, the brighter fraction going to the
  component with the smaller semi-amplitude. `double_lined_targets()` lists the 8,387
  double-lined solutions with epoch spectra. The pipeline reads a star declared with
  `gaia_dr4 = <source_id>`, and `albireo fetch <source_id> ...` caches the sources in
  joint requests (`prefetch()` in Python) and prints a `[[stars]]` entry for each. Five
  conventions were measured on the released data rather than taken from the data model: a few transits are published twice
  under two `transit_id` values, and the second copy is left out;
  `is_reordered` marks transits whose components must still be exchanged (the table as
  listed misses the orbit by 84 km/s rms on the example source, 0.7 km/s after the
  exchange); `t_periastron` is counted from J2017.5 in TCB; the published `flux_error`
  overstates the noise variance by a factor of 1/0.726, corrected by `ERROR_SCALE = 0.85`;
  and the resampling correlates neighbouring samples with a lag-one coefficient of 0.24,
  declared as an AR(1) noise model by default (a diagonal model keeps the published errors,
  whose overstatement then offsets the correlation it ignores; a zero correlation is
  diagonal too). Of fourteen validation sources, the nine whose lines separate by more than
  three resolution elements at the observed transits, other than a contact binary, give
  semi-amplitudes within 1.9 combined standard errors of the NSS values, and within 0.2 to
  1.1 km/s of the three ground-based orbits among them that have errors. Two pairs whose
  lines never separate by more than about two resolution elements differ from the NSS
  values by up to 2.7 km/s; the contact binary, a third such pair with a solution from 16
  transits, an eccentricity above 0.95, and the period and eccentricity of one further
  source were not reproduced.
  The validation is in
  `docs/benchmarks.md`, the decisions in `internal/design.md` D77, and a worked example in
  `examples/16_gaia_dr4.py` and the tutorial `docs/tutorials/gaia-dr4.md`. Six figures,
  each in a light and a dark rendering (two in the tutorial, four in the benchmark
  section), are drawn by `scripts/build_gaia_dr4_figures.py`.

- **The widening that holding the regularization weights leaves out, in every posterior
  report.** `Fit.sample()` holds the curvature and continuum weights at their ML-II values,
  a plug-in approximation. It now also takes the Laplace approximation at the best fit with
  the weights free under their hyperpriors, one more Hessian, and
  `Posterior.plug_in_widening` gives the ratio of the free to the held standard deviation
  of each sampled coordinate; `Posterior.summary()` states the largest. On the packaged
  example it is 1.00011, for the time of conjunction, because no orbital coordinate
  correlates with a weight by more than 0.011. Marginalizing the spectra over the weights
  widens their bands by 5.5 and 9.1 per cent, almost entirely as a constant offset of each
  component, the k = 0 mode that constant-light data do not determine.
  `scripts/plug_in_bench.py` measures both; the record is in `docs/benchmarks.md`, "The
  plug-in of the regularization weights, measured (2026-10-20)". The statement of the
  end-to-end tutorial that the plug-in costs "a few percent in coverage", which no
  measurement supported, is replaced by this measurement.
- **Labels and absolute velocities from epochs sharper than the library.** The epoch
  comparison of the label fit raises where the library is at or below an instrument's
  resolving power, because a library spectrum cannot be sharpened, and no fetched library
  is sharper than APF or PEPSI. `Fit.match_labels(..., smoothing="auto")` now smooths the
  epochs of such an instrument to the library's resolution, `sqrt(sigma_lib^2 + sigma_q^2)`
  with `sigma_q = max(3 km/s, 1.2 dv)`, and runs the comparison there; the frame offsets it
  measures set the zero points of the original fit's templates. `albireo.smooth_epoch`
  convolves one epoch in velocity on its native pixels, with pixel-width weights, filled
  cosmic-ray hits and a kernel kept whole at every pixel it returns, and keeps the epoch's
  own inverse variances, so that the formal errors are upper bounds on the noise part.
  `Fit.smoothing_widths` gives the widths, `Fit.smoothed` the fit on smoothed epochs at the
  original MAP, and `EpochStatistics.smoothed_lsf_sigma_kms`, `Fit.smoothing` and a note on
  the statistics record what was done. On an APF binary (R = 46,600-56,000) and a PEPSI
  binary (R = 44,300) against BOSZ at R = 20,000, the systemic velocities differ by 0.036
  and 0.045 km/s from those of libraries sharper than the data. The labels are measured at
  the library's resolution, and v sin i below about the smoothed width is not resolved.
  The method is in `docs/math.md` §9.2b and the measurement in `docs/benchmarks.md`;
  decision D74.
- **BOSZ 2024 at R = 50,000: `bosz2024-fgk-r50000` and `bosz2024-hot-r50000`.** The FGK
  and hot boxes of the R = 20,000 entries at the archive's sharpest broadened product, with
  the same nodes, band, medium and composition. The downloads are 1371 and 1140 MB and the
  cached builds 112.5 and 93.1 MB. They are sharper than an instrument below R = 50,000,
  PEPSI among them, and are compared with it at its own resolution; HARPS, ESPRESSO and
  most APF exposures are sharper than them, and are smoothed (above).
- **Readers for PEPSI products and APF exposures.** `read_spectrum`, `read_dataset` and
  the pipeline recognise two instrument formats by their headers, so that a directory of
  either is analysed like any other set of spectra. PEPSI products of the SDS pipeline
  (`albireo.pepsi`, `INSTRUME = 'PEPSI'`) are read with the time from `JD-TDB`, the
  barycentric correction from `SSBVEL` (sign reversed, m/s to km/s), air wavelengths in
  the barycentric frame, and a resolving power of 44,300 for the 300 um fibre, measured
  from the widths of 14 telluric O2 lines. APF exposures extracted by the CPS pipeline
  (`albireo.apf`), 79 x 4608 images of counts without wavelengths, are calibrated with a
  wavelength solution passed as `apf={"wavelengths": "apf_wave_2022.fits"}`, or
  `[read.apf]` in a pipeline configuration. The zero point and the line-spread width of
  every exposure are measured from its own telluric lines, the orders are divided by their
  upper envelopes and merged without resampling, cosmic rays and night-sky lines are
  masked, exposures through the iodine cell are refused unless `iodine="mask"`, and
  BJD_TDB and the barycentric correction are computed with astropy at the photon-weighted
  midpoint. `albireo.apf.refine_wavelengths` and the command `albireo apf-wavelengths`
  refit the solution to the stellar and telluric lines of one exposure of a line-rich
  star. On ten exposures of a K-type star not used in the fit, the scatter of chunk
  velocities about each exposure's median falls from 0.86 to 0.56 km/s, and the offset of
  the blue quarter of the orders from 1.2 to 0.1 km/s. `albireo.telluric` holds the
  packaged line list (183 O2 and H2O lines, 6276-7410 A, air) and the shift and width
  measurements. All three modules are experimental. Tutorial:
  `docs/tutorials/apf-pepsi.md`; decision D73.
- **`region_coverage`, `min_coverage` and `RawSpectrum.calibration`.**
  `albireo.io.region_coverage` returns the fraction of a region that the good pixels of a
  spectrum span, and `dataset_from_raw` and `read_dataset` take `min_coverage` to leave
  out the spectra below it, with a warning that names them: the red-arm files of a PEPSI
  directory when the region is in the blue, for example. `RawSpectrum.calibration` records
  what an instrument reader measured or assumed (for APF the zero point and its error, the
  line-spread width and its source, and the steps taken). No action is required.
- **Diagnostics and remedies for four failure modes found on APF and PEPSI spectra.** A
  blind test on raw spectra of ten binaries found four ways in which a fit can be wrong
  without an error being raised. `docs/method.md` describes them in Sections 7, 8, 10 and
  11.
  - *The continuum weight.* Continuum errors that differ between epochs, such as a residual
    blaze of 1-3% on the scale of the echelle orders, lead ML-II to lower the continuum
    weight `eta`, and the components take them up as opposite drifts that their
    light-weighted sum does not show. On PEPSI spectra of a binary with 15 epochs, `eta`
    fell from 5 to 0.015 and 0.0014 and the components drifted by several continuum units.
    `Fit.summary()` flags a component whose `eta` fell more than one hyperprior standard
    deviation below its centre, in a model of two or more components, and
    `Smoothness(eta_min=...)` bounds `eta` from below through a truncated hyperprior. A
    declaration without a bound builds the same model as before, and its fits are
    unchanged. `tests/test_low_frequency.py` reproduces the failure on a simulated binary
    with a ripple of 2.5% rms in every epoch.
  - *Renormalization of the epochs.* `Fit.renormalize_epochs()` divides every epoch by a
    cubic spline with knots every 12 Å, fitted to its ratio to the model, three times at
    the fit's parameters, and returns the corrected dataset (`EpochRenormalization`) for a
    new fit. In the model used for the ratio, the structure of every star on scales above
    12 Å is that of the composite, which the data determine. With the spectra as fitted,
    the corrections converge slowly to a state that keeps the drifts. On a simulated binary
    with a ripple of 1.3% rms per epoch, the fit after renormalization had `eta` of 6.9 and
    7.8 (0.4 and 0.025 before) and drifts of 0.008 and 0.028 continuum units (0.28 and
    0.85), as for the same binary without the ripple. `preprocess.continuum_correction` is
    the spline fit of one epoch. A reallocation of the components' broad structure that
    keeps the composite, applied in the blind test as a last step, is documented as an
    assumption about the stars and is not provided.
  - *A Laplace approximation where the posterior is not Gaussian.*
    `inference.laplace_check` returns the Laplace covariance with the gradient, the
    eigenvalues and the Newton step, and evaluates the potential at that step and at plus
    and minus one standard deviation along every principal axis (`LaplaceCheck`). The
    approximation is valid where the Hessian is positive definite, no evaluation is lower
    than the point by more than 0.5 nats, and the potential rises by about 0.5 nats at one
    standard deviation, as for a Gaussian. `laplace_inverse_mass` warns where a condition
    fails, `Fit.laplace_check()` tests the orbit as `Fit.sample()` uses it, and
    `Fit.sample()` and `Fit.velocity_errors()` warn. The shift operator is linear between
    pixels, so the potential has kinks where a shift crosses one (`docs/math.md` §10.3),
    and an optimization can stop at a kink with a large gradient that no step lowers. In
    the blind test, the two fits whose Laplace errors disagreed with a Keplerian fit to
    their TODCOR velocities (by up to a factor of 360, 37 against 0.1 km/s) had stopped at
    kinks, on PEPSI spectra fitted on a model grid of one pixel per LSF sigma: the
    potential rose by up to 9 nats at one standard deviation, and on a grid twice as fine
    it was quadratic to 1% at the same point. Three fits to APF spectra passed.
    `MAPResult.potential_trace` records the potential at every step and
    `MAPResult.potential_fall()` its decrease over the last steps, which `Fit.summary()`
    reports for a fit stopped at its step cap, flagging a decrease above 1 nat.
  - *Per-component systemic velocities at few phases.* `RVOrbit.gamma_correlation` gives
    the largest correlation of a per-component systemic velocity with a semi-amplitude or
    an eccentricity parameter, `RVOrbit.summary()` prints it, and `fit_rv_orbit` warns
    above 0.9 (`assign_components` warns once, for the orbit it returns). On a TODCOR table
    of 7 epochs it was 0.96, and both semi-amplitudes were three standard errors below the
    disentangling's; tables of 9 to 19 epochs stayed below 0.72.
- **A method overview and a comparison with other codes in the documentation.**
  `docs/method.md` describes a fit step by step in the terms of a regularized least-squares
  fit, in the order Seeburger et al. (2024) use: the linear step, the curvature penalty and
  its reading as a prior, the marginal likelihood as the penalized chi-square plus an Occam
  term, the regularization weights fitted by ML-II, the stages of the orbital inference, the
  quantities the data do not determine, a map from each step to its module, and a glossary
  of the statistical terms. Its figures are made from the packaged example by
  `scripts/build_method_figures.py`. `docs/comparison.md` sets albireo beside KOREL,
  FDBinary and fd3, CRES, Spectangular, shift-and-add, PSOAP and Seeburger et al. (2024),
  with a source for every entry. Mermaid diagrams render on the site through
  `scripts/mkdocs_mermaid_hook.py`.
- **Convergence diagnostics in `Posterior.summary()`.** Each orbital parameter is reported
  with its unit, mean, standard deviation, 95% highest-density interval, split R-hat and
  effective sample size. The eccentricity and the argument of periastron are reported when
  they were sampled, the latter about its circular mean. Other sampled sites are summarized
  by their largest R-hat and smallest effective sample size.
- **`albireo.templatefit` (experimental): library templates fitted to the epochs.**
  `fit_templates` fits the effective temperature, the surface gravity and the rotation of
  every star, a metallicity and the light fractions to a multi-epoch dataset, together with
  the velocities of every epoch. `todcor` measures against templates that are given, and
  its accuracy is bounded by how well they agree with the stars. The labels are declared as
  for the label fit of a disentangled component (`StarLabels`): held, in a range, or with a
  Gaussian prior, the classification of the star with its error. A bounded
  Levenberg-Marquardt minimises the sum of the chi-squares of the epochs with every
  epoch's shifts at their own minimum (variable projection), and alternates with a new
  measurement of every epoch by `todcor` until the velocities stop changing. The result,
  `TemplateFit`, has the labels and light fractions with their covariance, the share of each
  prior that the epochs left (`prior_fraction`), the fitted templates and the velocity
  table measured with them. `TemplateDeviation` and `line_deviation` add a component that
  no library spectrum has, such as emission in line cores, with a fitted amplitude. On
  1,200 simulated eclipsing binaries in the Gaia RVS, templates fitted from a
  classification give both semi-amplitudes within 10 percent for 84, 76 and 66 percent of
  the systems at G_RVS 6 to 9, 9 to 10 and 10 to 11, where the classified templates give
  62, 56 and 52 and the injected ones 86, 78 and 67. Fitted from one catalogue template for
  both stars they give 76, 68 and 63 percent, against 47, 42 and 42. The pulls of the
  semi-amplitudes of the recovered systems have robust widths of 1.03 and 1.12, against
  1.57 and 2.54 with the classified templates. Fainter than G_RVS = 11 the noise of the
  transits limits the orbit and the fit recovers little: 51 against 48 percent at 11 to
  12. Emission in the Ca II cores lowers the share recovered among the systems that have it
  from 48 to 29 percent with classified templates, and 50 percent are recovered when its
  equivalent width is fitted beside the labels. A fit takes 2.6 s in the median. The joint
  fit of templates and epoch velocities is the approach of Nachmani, Faigler & Mazeh
  (2026). The templates here are interpolated in a published grid and nothing is
  synthesised. The method is in `docs/math.md` §10.7, the numbers in `docs/benchmarks.md`,
  and `examples/15_fit_templates.py` runs a toy binary.
- **The order and the names of two stars in the fit.** The correlation returns each pair
  of velocities in the order of the lower chi-square, which for two alike stars the noise
  decides. Between two passes `fit_templates` exchanges a pair to the order of the table
  before only where the chi-square with the two velocities exchanged is within the
  threshold of the blend flag, scaled for a declared noise correlation, so a starting table
  in error does not exchange two distinct stars. A starting table with the stars in the
  other order throughout leads to the solution with their labels exchanged, which the
  epochs cannot tell from priors given to the other star. `exchange_stars` says which names
  the stars: the declared priors (default), where their sum is lower at the exchanged
  solution by more than 9, or the starting table.
- **The sensitivity of every velocity to the templates, on the table.** A table measured
  by `fit_templates` records the derivative of each velocity with respect to each fitted
  parameter (`VelocityTable.sensitivity`, `parameter_names`, `parameter_covariance`). An
  error of a template moves the velocities of every epoch together, so that part of their
  error is common to the epochs, and `VelocityTable.template_sigma` gives its size per
  velocity. After a fit it is 0.06 of the quoted error in the median of 47 simulated
  systems. An orbit fit that solves for the template parameters beside the orbit was
  measured and not adopted: it leaves 43 of 48 systems within 10 percent where 44 were, so
  the orbit fits of `rvorbit` use `sigma` alone.
- **Two fitted declarations in `albireo.survey`.** `classified-fitted` and
  `catalogue-fitted` fit the templates of a system to its transits out of eclipse, from the
  classified labels or from one catalogue template, and use the fitted templates for every
  later step. The photometric ephemeris orders the table the fit starts from and names the
  stars of the fitted table. `SurveyConfig` gains `catalogue_errors`, `fit_emission` and
  `emission_max`, which are left out of a recorded configuration while they have their
  defaults, so the runs of the report are read and continued as before, and the three
  declarations that are not fitted reproduce its tables exactly. `scripts/rvs_eb_run.py`
  has the runs `fitted`, `activity-fitted` and `activity-emission`, and
  `scripts/template_fit_bench.py` tabulates them.
- **A simulated survey of Gaia DR4 eclipsing binaries, measured by correlation alone.**
  [`docs/reports/gaia-rvs-eclipsing-binaries.md`](docs/reports/gaia-rvs-eclipsing-binaries.md)
  reports 7,800 detached eclipsing binaries simulated as DR4 RVS epoch spectra, with both
  velocities of every transit measured by `todcor` against library templates and an orbit
  fitted at the photometric ephemeris. With templates from a classification, both
  semi-amplitudes are within 10 percent for 61 percent of the systems brighter than G_RVS =
  9, 53 percent at 10 to 11, 43 percent at 11 to 12 and 15 percent at 12 to 13. Among the
  systems whose secondary has more than a fifth of the primary's flux the shares are 80, 81,
  70 and 25 percent. With the injected templates the scatter of a transit's velocity about
  the velocity in its spectrum is 0.93 times the photon-limited prediction. The simulated
  transits are at the photon limit, and the scatter that the errors of Gaia DR3 imply for
  one transit of a single dwarf is 1.2, 1.5 and 1.6 times larger at G_RVS = 8, 10 and 12,
  the equivalent of 0.5, 0.7 and 0.6 mag, which the page gives as its first limit. An
  unresolved third star that the analysis is not told of lowers the share recovered from 51
  to 33 percent among the systems that have one, and Ca II emission at the strength of
  saturated activity from 45 to 28 percent. One system takes 6.4 s under three template
  declarations. The page, its sixteen figures in a light and a dark rendering, the binned
  tables behind them and every number are written by `scripts/rvs_eb_report.py` from the
  runs of `scripts/rvs_eb_run.py`, and `tests/test_survey_report.py` holds the page to its
  numbers and tables.
- **`albireo.survey` (experimental): a population measured by correlation.** `run_system`
  simulates one system with its eclipses and measures it under three declarations of the
  templates (`injected`, `classified`, `catalogue`), with the transits in eclipse kept out
  of the orbit and a single-template measurement beside the double-lined one. `run_survey`
  runs a population in worker processes, one resumable file per chunk, each system from its
  own seed, and `collect` joins the chunks into one table per system and one per epoch with
  a manifest. Four variants add one effect to the baseline: the primary alone (`null`), an
  unmodelled third star, Ca II emission in the line cores, and a background and a
  normalisation residual that vary between transits.
- **`albireo.eclipsing` (experimental): detached eclipsing binaries as a catalogue lists
  them.** `draw_eclipsing_population` draws a sample stratified in G_RVS and in the
  temperature class of the primary: stars on evolutionary tracks, the companion
  distributions of Moe & Di Stefano (2017) from q = 0.1, orientations kept where the system
  eclipses and the photometry would find it, selection by the volume the combined light
  reaches, and tidal rotation. `StellarTracks` reads a table of MIST v1.2 tracks kept in the
  package (219 kB, `scripts/build_mist_tracks.py`). `eclipse_light` gives the light
  fractions of two limb-darkened spheres at any epoch, `LibrarySet` joins library boxes into
  one label space with one continuum scale, and `catalogue_weights` maps the sample onto
  catalogue counts. The twin excess is 0.3 of the published fraction, rising from q = 0.85:
  the published form gives 53 percent of twins where two eclipsing samples have 30.
- **An orbit fit at a held ephemeris.** `rvorbit.fit_rv_ephemeris` holds the period and the
  time of conjunction, as the light curve of an eclipsing binary gives them. The model is
  then linear in the semi-amplitudes and the systemic velocity, which are found without a
  starting value; the eccentricity can be fitted around that solution. `assign_by_ephemeris`
  makes the decisions of `assign_components` with it, from the order of the pair that the
  ephemeris gives. On tables of two alike stars with every epoch in a random order it
  recovers 20 of 20 in 0.9 ms per table, where `assign_components` takes 43 to 74 ms. Where
  the eccentricity is fitted, the order of the pairs depends on a shape that is not yet
  known, so each of 73 trial shapes orders them in its own way and the rounds start from the
  three whose held fit is best: 20 of 20 tables at eccentricities of 0.2, 0.4 and 0.6. The
  ephemeris names the two stars. It does not add recovered orbits: on the 7,800 simulated
  systems the share with both semi-amplitudes within 10 percent is within 2 percentage
  points of that of `assign_components` at the known period in every half magnitude.
- **A cool BOSZ box in the RVS band.** `fetch_library("bosz2024-cool-rvs")` builds 140 nodes
  from 3200 to 4000 K (185 MB of downloads, 1.6 MB cached), for the secondaries of pairs
  whose primaries the FGK and hot boxes hold. Its continuum equals that of the FGK box at
  the shared 4000 K nodes.
- **`kepler.true_anomaly_numpy`**, the true anomaly in NumPy for callers that evaluate many
  orbits at different numbers of epochs and need no derivative, and
  **`simulate_rvs_dataset(response_order=, response_amplitude=)`**, which passes a
  normalisation residual per transit to the detector epochs.
- **A step-by-step TODCOR notebook on Gaia RVS spectra.** `docs/tutorials/gaia-rvs-todcor.ipynb`
  measures the epoch velocities of simulated Gaia RVS binaries by `todcor` against library
  templates, with nothing disentangled and the outputs committed. It measures one binary and
  fits its orbit, tabulates the errors against the line separation and the S/N, measures the
  effect of templates offset from the stars, and repeats the measurement on the 33 systems and
  epochs of the recorded disentangling runs under five declarations of what is known about the
  templates. With templates at the injected labels the median error of an epoch velocity is
  0.55 km/s for the primaries and 0.96 km/s for the secondaries, over the 93 percent of the
  epochs that are usable. The orbit fitted to a table then gives both semi-amplitudes within
  5 percent for 21 of the 22 systems with a largest separation above 100 km/s and for 9 of
  the 11 below, at 10 ms per epoch. With the label errors of a classification the counts are
  17 of 22 and 2 of 11 (18 and 3 with `scale="free"`), and with the pipeline's generic
  templates 16 and 1.
  `scripts/build_gaia_rvs_todcor_notebook.py` regenerates the notebook in about five minutes,
  and its `--prose-only` option replaces the Markdown cells without executing anything.
  `scripts/todcor_blend_bench.py` compares the search of `todcor` with the lowest chi-square of
  a lattice of shifts, and tabulates what the blend flag marks.
- **A blend flag for an epoch with a second solution, and its margin (D67).**
  `VelocityTable.margin` is the rise in chi-square from the minimum `todcor` returns to the
  lowest other minimum it refined at which the velocities differ. `blended` is raised where
  the margin is below 9 times the reduced chi-square (9 under `errors="ivar"`), beside the
  ridge it already marked. `VelocityTable.second_minimum` marks the epochs flagged for this
  reason, the written table has a `margin` column, and `summary()` counts them. Where the
  lines of two components overlap, noise can make the pair exchanged about the
  light-weighted mean the lowest minimum, and the curvature there is regular: on simulated
  Gaia RVS epochs of a pair at light fractions of 0.625 and 0.375 this happens at 46, 17, 1
  and 0 of 480 epochs for a S/N of 15, 40, 100 and 300, with the injected pair the other
  minimum at most 8.4 above. Two minima give different velocities where, in every order of
  the components, some velocity differs by more than three quoted errors. The order is free
  because two alike stars have a second minimum with the two velocities interchanged at
  every separation: a flag that counted it marked every usable epoch of three benchmark
  systems. The margin flags 33 of the 64 wrong epochs and 96 correct ones, and the other 31
  are the same pair in the other order to within three quoted errors
  (`scripts/todcor_blend_bench.py --margin`). Thresholds of 16 and 25 flag no further wrong
  epoch. On the 33 systems of the benchmark with templates at the injected labels the flag
  marks 3 percent of the epochs, the velocities beyond five quoted errors fall from 0.1 and
  0.5 percent to 0.0 and 0.1, and 9 of the 11 systems below 100 km/s have both
  semi-amplitudes within 5 percent against 8. A flagged epoch is left out unless an orbit
  decides it (D68, below). An elongated single minimum, which occurs where the lines are
  closer than their width, is flagged only by the correlation of the two velocities.
- **`albireo.rvorbit.assign_components`: the velocities of two alike stars assigned to the stars
  at a known period (D67).** Each epoch of two alike stars gives the pair of velocities in one of
  the two orders. The function fits a Keplerian, exchanges the epochs the fit contradicts
  (`reassign_by_orbit`) and repeats until no epoch moves, from the table as measured and from up
  to three assignments made from the period alone. For those, the magnitude of the velocity
  difference is fitted with the magnitude of a Keplerian's relative velocity over a grid of
  phase, eccentricity and argument of periastron. It returns the table, the orbit and the
  decisions (an `Assignment`, D68). An assignment made from the period alone replaces the one
  reached from the table as measured only where it lowers the chi-square by more than nine times
  its reduced chi-square, and no epoch is exchanged at light fractions more than a factor of
  three apart. On simulated tables of twelve epochs in a random order
  (`scripts/assignment_bench.py`), one exchange by the first fit, as the pipeline's candidate
  fits made it before D68, gives both semi-amplitudes within 2 percent for 2, 1, 2 and 0 of 60
  tables at eccentricities of 0, 0.3, 0.6 and 0.8, and the function for 60, 60, 48 and 12. On the
  33 benchmark systems with the injected templates the counts within 5 percent above 100 km/s are
  18 and 21 of 22. The procedure is that of the TODCOR notebook, whose scan of circular curves
  gave 60, 45, 24 and 3 on the same tables. The pipeline's candidate fits use it since D68.
- **The other minimum of a blended epoch, and the decision between the two by an orbit
  (D68).** Where the margin flags an epoch, `todcor` records the minimum it refers to.
  `VelocityTable.alternative` has its velocities and `alternative_covariance` their
  covariance, on the scale of that minimum's own chi-square, with `alternative_sigma` the
  errors and `alt_<name>`, `alt_sigma_<name>` the columns of the written table. On the
  sweep of D67 the recorded minimum is the injected pair at each of the 33 flagged wrong
  epochs and a wrong pair at 95 of the 96 flagged correct ones.
  `albireo.rvorbit.assign_by_orbit` compares the two minima of every such epoch with
  predicted velocities, each through its own covariance, with the rise in the chi-square of
  the spectrum added to the other one, and takes the lower (`docs/math.md` §10.6). It also
  makes the exchange of `reassign_by_orbit`, and returns the table with an `Assignment`:
  the masks `exchanged`, `alternative` and `resolved`, and `apply`, which makes the same
  decisions on another table with the same epochs. A decided epoch loses the `blended`
  flag. `assign_components` makes these decisions in every round of its fit. On a pair at
  light fractions of 0.625 and 0.375 observed at 240 epochs
  (`docs/tutorials/gaia-rvs-todcor.ipynb`) the orbit decides the 8 and 6 flagged epochs at
  a S/N of 15 and 40, and none of the 6 and 2 epochs that were wrong as measured remains
  wrong. On the 33 benchmark systems with templates at the injected labels it decides 34
  epochs, one of them wrongly, and the usable epochs rise from 93.4 to 96.6 percent. With
  templates in error the decided epochs share the mismatch, which the quoted errors do not
  include: 20 of 63 are more than five quoted errors and 3 km/s off under the classified
  labels and 55 of 126 under the generic templates, where 5 and 25 percent of the other
  usable epochs are. The numbers of systems with both semi-amplitudes within 5 percent at
  a known period are those of the tables with the flagged epochs left out, to within one
  system either way. The quoted errors of a decided epoch are those of the curvature at
  one of two minima and are smaller than its errors (a pull rms of 0.7 to 1.9 on 14
  epochs).
- **`assign_components(period_window=...)`: a period known to a fraction of 1/T (D68).** An
  assignment is the sign of the predicted relative velocity at each epoch. A period off by
  `x / T` in frequency, with `T` the time span, puts the phase off by `x / 2` of a cycle at
  either end of the span, and the fit does not leave the assignment made there. With a
  window the starting assignments are also made at the periods within that many `1 / T`
  of the one given, eight per `1 / T`, and each is fitted from the period of its curve. On
  simulated tables of twelve epochs of two alike stars (`scripts/assignment_bench.py`), a
  period given 0.25, 0.5 and 1 times `1 / T` off recovers 29, 6 and 1 of 60 circular
  tables without the window and all 60 with a window of 1. The default is zero, for a
  known period, and the results at the period itself are unchanged. The grid of curves is
  evaluated with Kepler's equation solved once per phase and eccentricity, 3 to 10 times
  faster than before with identical values.
- **`scripts/period_decision_bench.py`.** The script measures the pipeline's bootstrap table
  again for the 33 blind systems of the recorded Gaia RVS runs and gives the rank of the
  injected period in the chi-square ranking of the candidate orbits, under the candidate
  fit before D68 and under the present one, with and without its two parts.
- **A step-by-step Gaia RVS notebook.** `docs/tutorials/gaia-rvs-benchmark.ipynb` renders two
  stars from the library, simulates the epochs Gaia would deliver, disentangles them, measures
  the epoch velocities and the labels, draws a population and runs a three-system benchmark,
  with the outputs committed. Its report section tabulates the key numbers of that run from
  `summary.json`, and a closing section summarises the recorded full runs by line separation
  and by tier. `scripts/build_gaia_rvs_notebook.py` regenerates it.
- **Pipeline setting for the label comparison, and epoch-fit results in the report (D65).**
  `Analysis.label_compare` (`compare` under `[labels]`, default `"epochs"`, validated against
  `"epochs"`, `"native"` and `"matched"`) is passed to `Fit.match_labels`, which already had
  that default, and recorded as `labels.compare`. Under `labels`, `result.json` also records
  the light fraction the fit measured and its formal error (`flux_ratio`, `flux_ratio_errors`),
  the declared fraction (`light_declared`), the sites the epoch fit left without a formal error
  and the reason (`at_bounds`), the notes of its restarts (`notes`) and a summary of its
  optimisation (`epoch_fit`). Under `velocities` it records the source of the correlation's
  amplitudes (`light_source`: `"declared"` or `"global re-measure"`). The measured light is not
  used as the correlation's amplitude. The disentangled components are `(w / l0) t`, so `l0` is
  the amplitude that reproduces the epochs with them. On a simulated pair with true light
  fractions of 0.70 and 0.30, declared as 0.45 and 0.55, holding the true fractions instead
  raised the fainter component's rms velocity error from 0.34 to 14.3 km/s (2.3 km/s over the
  eight epochs still measured after the search change of D66, which reports the two conjunction
  epochs as not measured). Templates rescaled by `l0 / w` gave the declared case's velocities
  exactly
  (`test_disentangled_templates_are_reproduced_by_the_declared_light_not_the_measured_one`).
- **`albireo.gaia.rvs_delivered_sigma_kms` (D65).** The function returns the Gaussian width of
  a line resampled by `deliver`: `sigma_eff^2 = sigma_R^2 + Delta_det^2 / 6 + (Delta_det^2 -
  Delta_prod^2) / 12`. This holds because a linear interpolation at fraction `t` between
  detector pixels is a two-tap kernel of zero mean and variance `t (1 - t) Delta_det^2`, and
  `t` takes every value across the band on both shipped grids. Each delivered sample also
  retains the detector pixel's box average, whereas an analysis's operator integrates over the
  delivered pixel. At the nominal resolving power of 11,500 the width is 11.60 km/s on the DR4
  grid and 11.83 km/s on the DR3 grid against 11.07, with `Delta_det = 8.56` km/s at the band
  centre. `simulation_dv_kms` adds the simulation's `(5/12) dv^2` (entry under Changed). The
  tests measure the second moment `deliver` adds to 49 lines placed at every phase of the DR4
  grid's beat, which is within 0.1 percent of `Delta_det^2 / 6` on both products. For lines
  integrated over the detector pixels against the same lines integrated over the delivered
  ones, the added moment is 17.312 km^2/s^2 against 17.303 predicted on the DR3 grid and 12.06
  against 11.96 on the DR4 grid.
- `compare="epochs"` for `match_labels`, which compares the template composite with the epoch
  spectra through the disentangling's sufficient statistics (`EpochStatistics`,
  `Fit.epoch_statistics`). The chi-square is exact for the noise model including AR(1) and
  independent of the declared light fractions. It is minimised by a bounded
  Levenberg-Marquardt with rotation, node and joint restarts. Formal errors come from the
  Gauss-Newton matrix, and the restarts are recorded on the result. (D65)
- `SpectralLibrary.resolving_power`, read from `meta["resolving_power"]` or the BOSZ
  `meta["resolution"]`. (D65)
- `LabelMatch.restarts`, `LabelMatch.at_bounds`, `LabelMatch.flux_ratio_errors` and
  `LabelMatch.epoch_fit`. (D65)
- **A detection threshold in the bootstrap's period search (D65).** `Analysis.detection_min`
  (`detection_min` under `[analysis]`, default 100, `0` to turn it off) applies only in the
  period search and the candidate orbit fits of the `period = "search"` bootstrap. There, a
  companion's velocity whose detection statistic is below the threshold is set to `nan` in a
  copy of the table, and the first component of the epoch is kept. Only the components after
  the first, declared in order of decreasing mass, are subject to the threshold. The selected
  orbit is fitted to that copy and gives the disentangling's semi-amplitude, conjunction and
  eccentricity starts. The written table, the light measured from it, the known-period
  route's template table and every velocity measured after the disentangling are left as
  measured. `bootstrap.detection_gate` counts the velocities removed per component. Over the
  33 blind tables of the benchmark's third run, rerun with the code as implemented, the
  threshold changed 9. A field system whose 7% secondary the library templates never detected
  moved from absent in the chi-square ranking to rank 1 (547.4 d against a true 552.5 d). A
  Gaia system moved from rank 20 to 8, and another field system from rank 24 to absent. No
  system lost its rank 1 (21 at rank 1 against 20). A threshold of 25, the table summary's
  value, failed because six epochs with statistics between 25 and 61 kept secondary velocities
  up to 212 km/s in error. With the first component also subject to the threshold, a field
  system whose first template fell below 100 at 5 of 16 epochs moved from rank 2 to absent,
  and the period decision compares the top four.
- **Leave-one-epoch-out candidate periods on short bootstrap tables (D65).** This step runs in
  the bootstrap only (`_period_candidates(..., leave_one_out=True)`). The `velocities = "file"`
  route does not run it. On a table of at most 25 usable epochs as measured
  (`_LEAVE_ONE_OUT_MAX_EPOCHS`, counted before the detection threshold is applied), the
  one-harmonic search is repeated with each of those epochs left out in turn. The three highest
  peaks of each repetition (`_LEAVE_ONE_OUT_PEAKS`) are appended after the round robin wherever
  they lie more than 2% from every start already listed. Rerun with the code as implemented,
  over the 17 blind tables of at most 25 usable epochs this added 18 starts. A Gaia system whose
  twin components were exchanged at one epoch of twelve moved from absent to rank 1, one other
  moved from rank 37 to 38, and no system lost its rank 1 (21 at rank 1 against 20). The
  searches record the added starts under `leave_one_out`, and the bootstrap report counts them.
- **The D65 search changes measured together (D65).** Over the 33 blind tables of the third
  run the chi-square ranking placed the true period first on 22 systems against 20 before,
  gaining the two above and losing none. The other ranks moved among near-degenerate candidates:
  one Gaia system from 39 to 12, one from 23 to 24, one from 20 to 9, one from 3 to 4, one from
  37 to 39, and field systems from 40 to 41, 2 to 6 and 24 to absent.
- **A flag for a bootstrap table on fewer than eight nights (D65).** When the usable epochs of
  the bootstrap table fall on fewer than eight distinct integer parts of the BJD
  (`_FEW_NIGHTS`), a flag states that the velocities cannot be expected to determine the period,
  and `bootstrap.n_nights` records the count. Nothing else changes. Three of the 33 blind tables
  were that sparse, and the search recovered none of them.
- **The table used by the period search is written beside the delivered one (D64).** On the
  search route the delivered `template_velocities.rv` has the selected orbit's component
  assignment rather than the correlation's, because the bootstrap re-assigns the epochs
  where the correlation exchanged two similar spectra. Its header now states this and
  gives the number of re-assigned epochs. Whenever an epoch was re-assigned, the table as
  measured is written beside it as `template_velocities_unexchanged.rv`. Without that
  table the period search cannot be reproduced from the written products.

- **The template velocity table is written by every run that measures one (D63).** The
  bootstrap of the search route, the light measurement and the semi-amplitude start each
  measure the epochs against library templates at the declared starting labels before
  anything is disentangled. That table determines the period and the starting
  semi-amplitudes. It is now written as soon as it exists (`template_velocities.rv` and
  `.csv`, with the purpose in the header), so it is on disk when a later stage fails and
  the decision based on it can be examined.
- **Gaia transit times from GOST (D63).** `gost_transits(ra_deg, dec_deg)` fetches the
  forecast of a sky position's field-of-view crossings from ESA's ObjVisSAP endpoint (the
  nominal scanning law, barycentric MJD in TCB, no CCD row and no scan angle), parses the
  VOTable with the standard library and caches the response under the cache directory.
  `rvs_transit_times_from_gost` keeps the crossings inside the release span, draws the RVS
  rows (four of the seven, since the service does not publish the row) and thins them to
  the usable fraction of 0.78, on which GOST's reception rate, Katz et al. 2023 and the
  DR3 counts agree. `BinarySystem` has `ra_deg` and `dec_deg`, filled from the Gaia
  query or drawn at the population's ecliptic latitude and rotated to ICRS
  (`ecliptic_to_icrs`, within an arcsecond of astropy's mean ecliptic). The benchmark's
  `cadence="gost"` (`--cadence gost`) simulates each system at its own forecast epochs,
  with `system_transit_times` to compute them first and the minimum transit rule applied
  to the forecast. The statistical cadence remains the default. Where a position is known
  the phase of the scanning law is now reproduced. The first two benchmark runs had
  stated it as an approximation.
- **A BOSZ 2024 box above 7000 K for A and early-F stars (D63).** `bosz2024-hot-rvs` and
  `bosz2024-hot-r20000` cover 7000 to 10,000 K in 250 K steps, log g 3.5 to 5.0 and [M/H]
  -1.0 to +0.5. All 364 nodes are published (verified against the archive listing on
  2026-09-10, a harvest of which is a test fixture), so the cubic interpolant applies with
  nothing filled. The box crosses the MARCS/ATLAS9 transition between 8000 and 8250 K. Its
  caveats state the effect of that transition, the effect of the Paschen series on a
  velocity from the RVS band above 8000 K, that A stars rotate faster than R = 11,500
  resolves, that the LTE error there is unquantified, and that the archive's hot shards
  predate the hydrogen-line recomputation date. The one-time download is 532 MB
  (`fetch_library`), and the cached RVS slice is 4 MB. With this box the benchmark
  script's `--library` accepts the catalogue systems above 7000 K. The FGK entries'
  declared sizes are corrected to the measured ones (621 MB to fetch, 5 MB and 51 MB
  cached; previously 645, 16 and 95).

- **The measured epoch velocities are recorded by every run and collected by the benchmark
  (D62).** The pipeline has always written one velocity per component per epoch, by TODCOR
  against the disentangled components with the label fit's zero points (`velocities.rv`,
  `velocities.csv`). `result.json` now also records the disentangling's Keplerian at every
  epoch and, for a simulation, the injected velocity of every epoch in the order in which
  the components were compared. In the benchmark, `collect_velocities` writes
  `velocities.csv` (one row per system, tier, epoch and component, with the error, the
  flags, the injected velocity and the pull), and `summarize_velocities` pools the usable
  epochs per tier into an "Epoch velocities" section of the report. Every tier's systems
  are plotted phase-folded against the injected orbit (`figures/rv_curves_<tier>.png`).
- **A declared noise correlation, applied at every stage.**
  `Disentangler(noise_correlation=...)` (a number, a table per instrument, or a
  `Between`/`Known` to fit one shared value) makes the noise model AR(1) along the pixel
  index, held or fitted through the `ar1_phi` site the low-level model already had.
  `explain()` states it, and a declared value is listed as an assumption.
  `todcor(noise_correlation=...)` replaces the curvature error by the sandwich computed
  with it (math.md §10.4), which `Fit.measure_velocities` applies with the declared value.
  The pipeline's `noise_correlation` setting passes it to every stage. The benchmark
  declares the delivered grid's lag-one correlation to every tier as the simulation
  measured it (`noise_model="correlated"`, the default), because the pixels of a resampled
  spectrum are not independent and the archive's errors do not record this.
- **A joint scan over the semi-amplitudes and the phase before the fit.** With a
  semi-amplitude declared as a range, `Disentangler.fit` (`k_scan="auto"`) scans the
  marginal likelihood over a geometric grid of the ranged semi-amplitudes crossed with a
  grid of conjunction phases, refined twice around the best trial. The scan runs on a
  copy of the declaration with the model grid at twice the pixel size. L-BFGS starts from
  the best trial when its likelihood exceeds that of the declared start. The record is
  `fit.k_scan`, and the pipeline's `k_scan` setting, on by default, reports and flags
  what the scan moved. On the Gaia DR3 population a template table of a dozen epochs had
  started the routes with ranged semi-amplitudes in the wrong basin on half the systems.
  The phase must be scanned with the semi-amplitudes, because a phase located at
  semi-amplitudes a factor of three off can be a quarter of a period from the true value.
  The template table's orbit now also initialises a free eccentricity and argument of
  periastron (`Orbit(ecc=Between(0, hi, start_at=e), omega=w)`) when it detected them at
  three sigma, so the scan uses a velocity curve of the correct shape.
- **The one gap in the BOSZ FGK box is filled, and the cubic interpolant is used again.**
  `ingest_bosz` now fills a missing node that two published neighbours bracket along one
  axis by linear interpolation between them (metallicity first) and records it in
  `meta["filled_nodes"]`. The library summary and the label report name it. An
  unbracketed node is still dropped. The registry version of both BOSZ libraries moves to
  2, so cached builds are remade from the raw shards on first use. BOSZ publishes no model
  at 5750 K, log g 3.0, [M/H] -0.75. With that node missing the grid was not a complete
  box, so `library_interpolator` fell back to the barycentric simplex path, which is
  piecewise linear over an arbitrary triangulation of the lattice, and the label fit
  stopped at its kinks. On a perfect spectrum drawn from the grid itself the fit ended 20
  to 150 K from the true labels with a chi-square above theirs. This was the temperature
  bias that the first Gaia RVS benchmark reported as open (D61). With the box completed
  and the Catmull-Rom cubic in use, the same fits end within about 30 K.
- **A Gaia RVS simulator, populations of double-lined binaries, and a benchmark that runs
  them through the pipeline (D60, D61).** `albireo.gaia` reproduces the Gaia RVS
  observation chain of Rowan's reference notebook, with every constant verified against a
  primary source. The chain is G_RVS from the colour, the S/N per detector pixel from G_RVS
  and the transit count, photon noise on the detector grid, delivery onto the DR3
  mean-spectrum or the DR4 epoch grid with the variance propagated and the noise
  correlation recorded, the in-flight resolving powers per CCD row, and a transit cadence
  with the scanning law's measured structure. `albireo.population` draws systems from the
  field's distributions (Moe & Di Stefano 2017, a dwarf sequence, the eclipse geometry,
  tidal synchronisation, the RVS light ratio from the library continua) as selected by a
  magnitude-limited double-lined survey, or builds them from DEBCat and the Gaia DR3
  double-lined orbits. `albireo.benchmark` simulates each system once, runs it under
  knowledge tiers (`oracle`, `eclipsing`, `orbit`, `blind`) through `run_pipeline`, and
  writes `report.md` with figures, `rows.csv` and `summary.json`.
  `scripts/gaia_rvs_benchmark.py` runs it and resumes an interrupted run. The new names are
  `simulate_rvs_dataset`, `rvs_snr_per_pixel`, `predict_grvs`, `rvs_transit_times`,
  `RVS_DR3_MEAN`, `RVS_DR4_EPOCH`, `RVSProduct`, `RVSTruth`, `BinarySystem`,
  `MainSequence`, `draw_population`, `from_debcat`, `from_gaia_sb2`, `query_gaia_sb2`,
  `read_population`, `write_population`, `BenchmarkConfig`, `BenchmarkRun`, `Tier`,
  `run_benchmark`, `write_report` and `t_conj_from_t_peri`. `simulate_dataset` gains
  photon-counting noise (`InstrumentSpec.shot_noise`, `snr_window`) and a per-epoch
  `epoch_snr`, and the injected truth records the noise sigma. `examples/14_gaia_rvs.py`
  reproduces the notebook's system.
- **Pipeline declarations for the quantities known for an eclipsing binary.** `StarConfig`
  takes `t_conj` (a known conjunction instead of the phase scan), `ecc` (held or a range)
  and `omega`. `ComponentConfig(light="measure")` measures the light fractions against
  library templates on any route with a library. The injected-truth block reports element
  and velocity pulls, the recovered spectra's correlation and equivalent widths per
  window, and the light fractions as declared and as measured. `find_period` oversamples
  the baseline. `reassign_by_orbit` exchanges the two components of a velocity table at
  the epochs where, according to the disentangling's orbit, the correlation selected the
  mirror minimum, which occurs for similar components at similar light fractions. The
  pipeline applies it and flags the count. `find_period(swap_invariant=True)` searches the
  magnitude of the relative velocity, which the exchange leaves unchanged. The search
  route's bootstrap tries its peaks and their doubles, re-assigns the table by each
  candidate orbit, and falls back to the declared K range when a bootstrap semi-amplitude
  is degenerate. A semi-amplitude declared as a range now starts at the value from a
  library-template table fitted at the declared period, instead of at evenly spaced
  points of the range. Over a range of 2 to 250 km/s those points started a 23 km/s
  primary at 85 km/s, and the fit converged to the static-component minimum. A component
  the table could not measure starts from its nearest measured neighbour, above it for a
  lighter star and below it for a heavier one, and every start is held strictly inside the
  range. `Between.start` now rejects a start on a bound, which numpyro reports only as
  "cannot find valid initial parameters". The injected-truth block detects a pair
  recovered in the other order (twins, to which the mass-order convention does not
  apply), flags it, and compares in that order.

### Changed

- **On a Gaia DR4 dataset, `detection_limit` draws its trials with the measured DR4 noise
  and posterior templates by default.** `GaiaDR4Source.dataset()` returns a
  `GaiaDR4Dataset`, a `Dataset` that records the factor applied to the published errors
  (`error_scale`) and states the trials a calibration of these spectra calls for
  (`calibration_draws`): noise of `ERROR_SCALE` times the published errors, expressed
  relative to the errors the dataset holds, with the lag-one correlation
  `NOISE_CORRELATION`, and primary templates drawn from the posterior of the no-companion
  fit. The defaults of `draw_noise_scale`, `draw_noise_correlation` and `draw_templates`
  are now `"auto"`, which takes that statement; on any other dataset they are the trials
  the scan assumes, as before. On 28 SB1 control sources this combination was the one
  tried whose companion-free draws had the spread of D on the real spectra, and on the
  reference source of that study it raises the 1% threshold from 11.77 to 14.16
  (`docs/benchmarks.md`). Action: for the earlier trials on a Gaia DR4 dataset, pass
  `draw_noise_scale=None, draw_noise_correlation=None, draw_templates="mean"`;
  `scripts/gaia_dr4_k2_scan.py` and `scripts/gaia_dr4_k2_calibration.py` pass their
  trials explicitly and reproduce their records. A dataset rebuilt from the epochs of a
  `GaiaDR4Dataset` is a plain `Dataset` and states nothing.
- **Compilation, memory and wall-clock time.** On the packaged example with the quickstart
  declaration, a first `Disentangler.fit()` compiles 99 programs instead of 685 and takes
  62.6 s instead of 79.6 s, `Fit.laplace_check()` compiles 18 instead of 516 and takes
  3.8 s instead of 15.3 s, and the process peaks at 1.27 GB instead of 3.06 GB; the best
  fit is identical bit for bit (`docs/benchmarks.md`, "The optimization pass of
  2026-10-21"). The fast test suite, 1,731 tests instead of 1,404, runs in 380 s instead of
  450 s in three processes. Each item below states whether its outputs are identical bit for bit to
  those of the previous code. Times were measured on a shared 32-thread desktop and give
  the size of each change.
  - *`run_map` (bit-identical).* The start is computed from the supports of an abstract
    trace of the model, as numpyro's `initialize_model` computes it, without its eager
    evaluation of the model (2.3 to 12.6 s per model before, under 0.1 s after). The L-BFGS
    step is compiled once per call; weakly typed starts compiled it again at the second and
    third steps. The constrained values of the result and of every `callback` call come from
    `postprocess_model`, the model without its marginal likelihood, which
    `MarginalOrbitModel.model` provides (0.4 to 0.6 s per call before, 0.001 s after).
  - *The Laplace approximation (last bits).* `laplace_check` and `laplace_inverse_mass`
    compile the potential, its gradient and its Hessian, still reverse over reverse (D28),
    into one program, which evaluates the rows of the Hessian one at a time. The
    covariance differs from the eager one by 1.7e-14 of its largest entry at the
    quickstart best fit, by up to 6e-12 on small test models and by 1.7e-11 in a label fit,
    and `Fit.velocity_errors()`, the label errors, `Posterior.plug_in_widening` and the NUTS
    mass matrix change with it. NUTS chains from the new mass matrix therefore differ from
    earlier ones, by at most 1e-8 posterior standard deviations over the 300 iterations
    tested; longer chains, such as those of the recorded summaries, were not rerun.
  - *Solver and band assembly (bit-identical on the paths the package calls).* Of 1126
    arrays compared, one differs: a direct call of `selected_inverse_cotangent` with
    Python-float cotangents, by 1.8e-15 absolute; its only caller passes arrays. The loop
    bodies of the solver and the assembly are module-level functions, so a repeated eager
    call reuses its compiled programs: twenty evaluations of the marginal, its standard
    deviations and four draws take 0.8 s and 2 MB instead of 12.7 s and 554 MB.
    `build_problem` gives the exposure groups of an instrument one LSF bank (4.8 MB instead
    of 96 MB on 20 groups).
  - *The `Disentangler` (bit-identical except the scan's trial values).* The semi-amplitude
    scan runs through one compiled sweep in chunks of 16 trials, halved until a chunk fits
    in 1 GiB: its first call takes 1.5 to 2.0 s instead of 3.5 to 4.0 s on the packaged
    example. Its trial values differ by up to 1.2e-10 nats there and 1.9e-9 nats on a
    2,509-pixel coarse grid, and the selected trial was the same in every case compared. A
    `Fit` solves its marginal once for all its accessors (2 solves instead of 11 for those
    the pipeline reads).
  - *The label fit (bit-identical).* The warm-start scan broadens each block of nodes once
    per trial rotation and scans only the nodes the priors allow (5.6 s instead of 30 to
    38 s per component at 13,454 pixels). Its compiled programs are kept for the most recent
    argument signature only: a repeated fit at 965 pixels compiles 4 programs in 0.8 s
    instead of 12 in 3.5 s.
  - *TODCOR and template fits (bit-identical).* With `light="global"` the held pass reuses
    the convolved templates and inner products of the free pass (ten epochs of 25,000
    pixels in 0.54 s instead of 1.00 s), and a new template-grid length no longer compiles
    five programs. TODCOR epochs, template fits and library projections build their rebin
    operator in NumPy, which removes three compilations per new epoch length, and
    `fit_templates` pads its template stacks to a multiple of 1024 pixels as `todcor` does:
    a template fit on a new grid length of the test binary compiles 5 programs instead of
    11 to 13.
  - *`sensitivity_forecast` (last bits in `p_eff`).* The subspace iteration no longer
    compiles on every call, the prior is factored once instead of three times, and `p_eff`
    comes from the Takahashi sweep of the pointwise band, within 1.2e-13 relative of the
    earlier value on the designs of `examples/08_forecast.py` and within 7.4e-13 on eight
    configurations of the test fixture, among them jitter with AR(1) noise, a telluric
    component, one stellar component and `half_bandwidth=40`. A repeated forecast of the
    example takes 1.3 s instead of 3.9 s. `tests/test_forecast.py`, with its 40 earlier
    tests, runs in 50 s with 1,311 compilations and 2.9 GB, against 117 s, 2,371 and 4.7 GB.
  - *The pipeline and other modules (bit-identical except where stated).* The candidate
    periods of `period = "search"` share one compiled coarse model (26.6 s instead of 39.9 s
    for four candidates), and a star's products share one solve of the marginal. The peak of
    `crossval_library` grows by 0.016 MB per model pixel instead of 0.44 MB, with the last
    bit of a single held-out node free to change. A draw of the F class of the eclipsing
    population takes 6.1 to 6.5 s instead of 15.1 to 15.9 s, `apf.extract` 0.30 s instead of
    0.50 s per exposure, and `read_dataset` and the pipeline's reader cut each file to the
    region as they read it, so that one full-band file is held at a time.
    `run_benchmark` no longer keeps every star's live objects for the whole batch; it reads
    only the products on disk.
- **`run_pipeline(keep_live=..., release_compiled=...)`.** In one process (`jobs = 1`),
  `keep_live=False` releases each star's live objects after the star, and
  `release_compiled`, by default `not keep_live`, calls `jax.clear_caches()` before the next
  star, which also clears the caches of other JAX code in the process. `albireo run` and
  `albireo demo` pass `keep_live=False`. Over five simulated stars without the label stage,
  all with the live objects released, the resident memory stayed between 0.61 and 0.69 GB
  with the compiled programs released and rose from 1.95 to 3.94 GB without. With them
  released each star took 40 to 47 s instead of 26 to 34 s, since its programs were
  compiled again, and the products were identical bit for bit. The cost with the label
  stage and on real data has not been measured.
- **The reports of the pipeline.** `result.json` and `results.json` write a non-finite NumPy
  or JAX value as `null`, as for a Python float, where they wrote `NaN` and `Infinity`,
  which strict JSON readers reject; `results.csv` writes an empty cell.
  `velocities.light_source` reads `"measured (correlation)"` for fractions measured by
  correlation, and the light of the bootstrap is flagged once, which lowers `n_flags` by one
  on some systems of the blind tier of the Gaia RVS benchmark.
- **Pipeline configurations are checked when they are read.** `PipelineConfig` raises an
  error naming the star for a value that a stage would reject: a reversed `region`, `k_min`
  above `k_max`, semi-amplitude priors of different kinds within one star (a component
  without `k` counts as a range), a held eccentricity outside [0, 1), `light = "measure"`
  with declared `velocities`, an empty `{lo, hi}` range or a `{value, sigma}` prior with a
  sigma that is not positive and finite. These cases failed after the library load and the
  bootstrap, or inside numpyro.
- **Wavelength grids and threads of the pipeline.** The grids are shared per instrument. An
  instrument with distinct wavelength solutions per exposure, such as APF, no longer keeps
  every other instrument on per-exposure grids; for a star that combines the two, the other
  instrument's wavelengths move by at most 0.05 km/s and its epochs are trimmed to their
  common overlap. The worker environment no longer sets `intra_op_parallelism_threads`, a
  token that XLA ignores: the BLAS and OpenMP threads are capped and XLA's are not.
- **The line-spread function of an in-memory dataset in the pipeline.** An instrument of a
  star given as `StarConfig(dataset=...)`, with no LSF declared for it and with every epoch
  declaring `EpochData.lsf_sigma_kms`, is modelled per epoch, as an instrument whose files
  declare a resolving power already was. Before, such a star raised an error. The adoption
  is flagged, since the widths can be nominal rather than delivered: `gaia.deliver`
  declares the nominal RVS width of 11.07 km/s by default, narrower than the 11.60 km/s of
  a line delivered on the DR4 grid (`rvs_delivered_sigma_kms`, D65). Declare `lsf` on the
  star or under `[instrument.<key>]` where the widths are not the delivered ones.
- **Smaller changes of the pipeline and the `Disentangler`.**
  - A failed star that wrote products before the failure, such as a template table, lists
    them in `products.json`, and a re-run of the star removes them.
  - A configuration path that is `~` or begins with `~/` is expanded. A file name that
    begins with a tilde is read from the configuration's directory, as before.
  - The library is loaded only when a stage uses it. The pipeline keeps one library in
    memory, and a library file is read again when its modification time or size changes.
  - `Disentangler.noise_correlation_per_epoch()` returns the held value for a `Fixed`
    correlation instead of `None`.
  - `Smoothness` raises an error for a non-positive or non-finite `tau0`, `eta0` or
    `sigma`, and the bounds of a fitted `noise_correlation=Between(lo, hi)` must lie within
    [-1, 1].
- **`LabelMatch.libraries` holds a record of each library without its flux.** The record has
  the label names, nodes, medium, metadata, resolving power and `bounds`. The projected
  flux, which the interpolator also holds, was a second copy of 0.26 GB at 455 nodes and
  36,085 pixels; code that read it must project the library again with
  `SpectralLibrary.resampled_to`. In `LabelMatch.node_scan` the nodes that the priors
  exclude are not scanned and have NaN trial values.
- **Label priors beyond a box library are narrowed to it.** A box library is extrapolated
  beyond its nodes without a barrier, and a fit of D74 returned [M/H] = -1.24 on a box that
  ends at -1.0 (`docs/benchmarks.md`, PEPSI, route (a); a rerun would stop at -1.0). A
  uniform prior that extends past the box is narrowed to it with a `UserWarning` and a
  record under `assumptions["label_priors_narrowed_to_library"]`, and the epoch comparison
  bounds every label of a box library by the box
  (`assumptions["label_bounds_from_library"]`).
- **Library files are read without unpickling.** `load_library` read every file with
  `allow_pickle=True`, so a crafted file in a shared cache or named in a pipeline
  configuration could execute code when loaded. The label names are stored as text, and a
  file written by an earlier `save_library` raises an error until it is converted once by
  `albireo.save_library(albireo.load_library(path, label_names=(...)), path)`, with the
  label axes in order. Cached registry libraries need no conversion.
- **File names of `save_fit`, `write_gssp` and `write_ispec`.** `save_fit` appends `.npz`:
  `"AI_Phe.map"` and `"AI_Phe.k2"` were both written to `AI_Phe.npz`. With `component=i` of
  several components, `write_gssp` and `write_ispec` write to the path given, as
  `write_ascii` does, where they wrote `path_{i+1}`, and a `component` outside `[0, n_comp)`
  raises an error in all three; a negative index named the file after `index + 1`.
- **Read-only arrays.** `synthetic_library` and `fetch_library(wave_range=...)` return
  read-only arrays, as a library read from a file has, so their projections and
  interpolators are kept. `Fit.spectra()` and `Fit.std()` return the same read-only arrays
  on every call, and the arrays of `telluric_lines()` and of a `velocities=` table are
  read-only. Code that modified them in place must copy them first.
- **Equality by identity.** `EpochData`, `Dataset`, `RVOrbit`, `TelluricLines`,
  `ApfWavelengths`, `ApfExposure`, `ApfSpectrum` and `RefinedWavelengths` compare and hash
  by identity. The generated methods compared their arrays, so `==` raised an error for
  distinct instances and `hash()` for any.
- **Errors where a call returned a result that did not reflect its input.**
  - `reassign_by_orbit` and `assign_by_orbit` with a prediction that is not `(2, n_epochs)`
    for a two-component table, which was returned unchanged.
  - `continuum_correction` with a reversed excluded range, which excluded nothing.
  - `Disentangler.scan()` and `detection_limit()` with a nonzero or fitted
    `noise_correlation`, which `k2_scan` does not model and which was dropped.
  - `gaia.deliver` with epochs on the air scale, which were declared vacuum, about 80 km/s
    off.
  - `sensitivity_forecast` with `ar1_phi` outside (-1, 1), which was clipped to 0.999.
  - `SurveyConfig` with a variant of `simulation="recorded"`, which that simulation ignores.
  - `resolve_bloem` and `bloem_catalogue` with classification, when VizieR returns an
    empty classification table, which gave targets without a class; the message names
    `with_classification=False`. The pipeline resolves BLOeM stars without the class
    table, and `albireo fetch` prints the stars unclassified (see Fixed).
- **New keyword arguments and attributes.** `Problem.half_bandwidth_bound(..., ar1=True)`,
  `Fit.free_velocities(tol=...)`, `Fit.max_steps`, `rvs_transit_times(release=...)`,
  `query_gaia_sb2(order="random")` and `read_raw_spectra(epoch_kwargs=...)`.
  `RawSpectrum.quality` keeps the integer type of the file's flag column.
  `Disentangler.detection_limit(block_size=...)` overrides the declaration's `block_size`,
  where it raised `TypeError` when both were set, and an argument that the declaration
  supplies raises a `TypeError` that names it.
- **The pixel-locking warning of `todcor`** is set by the width of the convolved lines,
  `max(sigma_inst, sigma_kms)`, instead of the width that the LSF adds in quadrature. On a
  grid of 1.5 km/s per pixel a template of 4.9 km/s against an LSF of 5 km/s no longer
  raises it (0.66 pixel before, lines 3.3 pixels wide now), and a template broader than the
  LSF on too coarse a grid now raises it. With `lsf_sigma_v=None` the width is the
  templates' own `sigma_kms`; before, the warning was not raised. The default `coarse_step`
  is unchanged.
- **The period comparison of `period = "search"` also values each candidate at its own
  table orbit (D75).** The comparison scored each candidate by the best its coarse scans
  reached. The scans hold the period at the table's value and the eccentricity at its
  start, which is the default e = 0.05 at 0.5 rad wherever the table does not detect the
  eccentricity at three sigma, and they place the conjunction and the semi-amplitudes on
  lattices; the table's own orbit was never evaluated. On a seven-epoch PEPSI binary at
  R = 44,300 the scans placed the table's correct period, 6.2663 d with an undetected
  eccentricity, 3.3 km/s rms from the measured epoch velocities, and an eccentric alias at
  7.80 d was chosen by 11,487 nats although the true orbit is 24,606 nats higher on the
  same coarse model. The final orbit then had a table reduced chi-square of 1611.
  `_decide_period_by_disentangling` now also evaluates each candidate at its table orbit
  (`_table_orbit_trial`) and takes the larger value. On that binary the table's period is
  kept by 29,453 nats and the run ends at P = 6.268254 d, K = 62.83 and 68.51 km/s, the
  orbit a declared period gives. On the 53 Gaia RVS benchmark systems replayed with a
  comparison, the trial restores one period lost the same way (mixed-0014) and changes no
  correct decision. Each entry of `bootstrap.decision.candidates` in `result.json` gains
  `scan_nats`, `table_orbit_nats` and `scored_at`, and its `n_trials` counts the
  table-orbit trial.
- **The pipeline's label stage smooths the epochs where the library is broader than them.**
  It stopped with the flag "the library is broadened to R = 20000 ... use a library at a
  higher resolving power than the data", and the epoch velocities stayed differential with
  one gamma per component. It now runs the label fit on the epochs of those instruments
  smoothed to the library's resolution (`smoothing="auto"`), adopts its frame offsets as
  zero points as before, and flags the smoothing with the width, the resolving power and
  the consequences for v sin i and for the errors. The frame-offset scan steps by twice the
  smoothed width, and `result.json` records the widths under `labels.epoch_operator` and
  `velocities.zero_points`. With a library sharper than every instrument nothing changes.
  The error `Fit.epoch_statistics` raises for a library broader than the data names
  `smoothing=` as the alternative.
- **A directory contributes PEPSI products, and an APF exposure is read once.** A
  directory passed to `read_dataset`, `read_raw_spectra` or the pipeline now contributes
  the files named `pepsib.*` and `pepsir.*` as well as its FITS files. A list that holds
  both `r<night>.<n>.fits` and its sky-subtracted copy `r<night>.<n>_skysub.fits` (CPS
  products of the APF) reads the first only, with a warning; both were read before, which
  counted the exposure twice. On the 8 arcsec N decker the subtracted sky contains the
  star's own light. To read the sky-subtracted products, list only those files.
- **The pipeline leaves out the files that do not reach the declared region.** A file
  whose good pixels span less than 1% of `region` is left out, with a line in the log;
  the run previously stopped with an error. A file that covers part of the region is kept
  as before.
- **A TODCOR warning is issued once per template for widths declared per epoch.** The
  warning that a template is broader than the line-spread function named each epoch's
  width, so a pipeline log of 20 APF exposures repeated it 40 times. For an instrument
  declared per epoch it now names no width and is reported once per template.
- **The regularization report of `Fit.summary()`.** It gives the move of `eta` in
  hyperprior standard deviations beside that of `tau`, and labels the first value of each
  weight as the hyperprior's centre, which it is: the start of the optimization differs
  from it where the semi-amplitude scan adapted it or a bound on `eta` moved it. A fit
  stopped at its step cap has a line on the decrease of the potential over its last steps.
- **`laplace_inverse_mass` warns where the Laplace approximation is not valid** (a
  `RuntimeWarning`, from the test of `laplace_check`, which evaluates the potential twice
  per coordinate around the point). `warn=False` skips the test and the warning. The
  returned matrix is unchanged.
- **`Disentangler.expert()` returns the sites the declaration holds constant.** It
  returned `(model, priors, init)`, and a model rebuilt from those three lacked the sites
  in `dis.fixed`: for a circular orbit `model.model(priors)` raises for the missing
  `secosw` and `sesinw`. It now returns `(model, priors, init, fixed)`, and
  `model.model(priors, fixed=fixed)` passes them as `fit()` does. Code that unpacks three
  values must unpack four, `model, priors, init, fixed = dis.expert()`. The `Disentangler`
  interface is experimental, so the change is made without a deprecation period.
- **The forward model does not import the simulator, and the label fit does not import
  `albireo.facade`.** `chebyshev_response`, the response polynomial of `build_problem`, is
  defined in `albireo.forward` and re-exported by `albireo.simulate`. The parameter
  specifications `Spec`, `Fixed`, `Known`, `Between`, `Scanned` and `Sampled` are defined
  in a new module, `albireo.specs`, which `albireo.facade` and the top level re-export, so
  `ab.Between` and `albireo.facade.Between` are the same class as before. With the two
  moves the modules of the package import one another without a cycle, counting the
  imports made inside functions, and `tests/test_import_graph.py` checks that this
  remains so. Every existing import path still works, and no numerical result changes.
- **`Posterior.star()["k_hdi"]` is a highest-density interval.** It was the equal-tailed
  2.5 to 97.5 percentile interval under that name. The two differ for a skewed posterior;
  the pipeline's `result.json` (`hdi95`) changes with it.
- **The wording of `Fit.summary()` and `Disentangler.explain()`.** The first line of the
  fit summary reads "Best fit (maximum a posteriori)", with the negative log posterior in
  place of "potential", and the ML-II block is headed as the regularization weights of the
  component spectra, with the curvature and continuum weights named. `explain()` states the
  meaning of every sampled site. No reported value changes.
- **`docs/math.md` describes only what is implemented.** Strategies B and C (§4.3, §4.4),
  the batching over wavelength chunks and systems (§4.2) and the cubic shift kernel (§7.2)
  are marked as considered and not implemented, the response polynomial is off unless
  declared (§1.3, §5), and §3.4 describes the custom VJP that computes the gradient. A
  reader's guide replaces the status line.
- **The detection gate of the period search is lower on a weakly detected pair in
  antiphase (D71).** On the search route (`period = "search"`) a companion's velocity
  below `detection_min` (100) had no weight in the period search and the candidate fits.
  It is now kept where its statistic is at least 25 and at least a tenth of the statistic
  of the epoch as a whole (the table's `chi2_null - chi2`, or the first component's own
  statistic where that is larger), on a two-component table whose columns have a
  correlation coefficient below -0.9 over at least eight such epochs. The threshold was
  measured on tables whose first component is strongly detected. On a faint pair of
  comparable stars it removed the companion at every epoch, and the first component's
  column that remained held the velocities of both stars. No velocity of the 32 blind
  tables of the Gaia RVS benchmark is gated differently. On 1,200 simulated tables of
  eclipsing binaries measured with classified templates, selected for an orbit that the
  table gives at the known period, the injected period is first in the chi-square ranking
  on 1,107 against 1,072, and first with both semi-amplitudes within 10 percent on 1,013
  against 947. On 400 tables drawn without that selection the numbers are 311 against 306
  and 184 against 169, and on 122 tables of faint pairs measured by the pipeline with
  unrotated templates the period is first on 64 against 53. Run through the whole
  pipeline before and after the change, the 21 of those tables on which the candidate
  fits decide differently give the injected period on 20 against 10 and both
  semi-amplitudes within 10 percent as well on 17 against 8, with none lost, and two
  systems of the benchmark give the same final result to every digit.
  `bootstrap.detection_gate` of `result.json` gains `kept_below`, the velocities kept
  under the declared threshold, and `antiphase`, the number of epochs and the coefficient
  of the test where it was made. A `detection_min` above 100 raises the threshold of a
  strongly detected pair only. The antiphase test has one known failure, two identical
  templates narrower than the lines of a single star. Searching the table as measured
  while the fits stay gated was measured and not adopted: the gated fits do not confirm
  the periods it adds. The measurements are in `docs/benchmarks.md` and
  `internal/research/2026-10-13-detection-gate/`.
- **A library read from a file has read-only arrays, and what is derived from it is kept.**
  `load_library` and `fetch_library` return arrays that cannot be written to. For such a
  library `SpectralLibrary.resampled_to` returns the same object for the same grid and
  medium. It keeps the most recently used results up to 96 MB per library, which holds a
  simulation grid and a template grid of the Gaia RVS band and no optical grid of 20,000
  pixels. `library_interpolator` builds the interpolator of a read-only library of at most
  96 MB once per method. A library built from arrays that can be written to is resampled on
  every call, as before, since a change in place would make a kept result wrong. Two
  templates on a shared grid take 0.012 s where they took 0.16 s. Code that changed the
  arrays of a loaded library in place now raises an error; `SpectralLibrary.replace` makes
  the changed copy.
- **The pipeline decides the open epochs of a table with the orbit (D68).** The candidate
  fits of the period search (`period = "search"`) call `assign_components` with a
  `period_window` of 1 in place of one exchange by the first fit: the exchange is repeated
  from the table as measured and from assignments made from the period alone, and every
  epoch flagged for a second minimum takes the minimum the candidate's orbit fits better,
  where it had no weight before. On the 32 blind tables of the third run that the
  correlation measures, the injected period is first in the chi-square ranking on 26,
  against 20, and first with both semi-amplitudes within 5 percent on 17, against 10
  (`scripts/period_decision_bench.py`). The repeated assignment gains five systems and
  would lose one without the window, and the decision of the flagged epochs gains one.
  One system at rank 23 becomes absent. The candidate fits take 7 s per system against
  1 s. The runs of the benchmark were not repeated, so the number of periods recovered
  end to end is not measured. After the disentangling, `assign_by_orbit` replaces
  `reassign_by_orbit`: the disentangling's orbit also decides the flagged epochs of the
  final table, at any light ratio, a flag counts them, and `velocities_unexchanged.rv` is
  written when any epoch was exchanged or decided.
- **`light="global"` holds positive light fractions or raises an error (D68).** The median of the
  free pass is over the epochs at which every amplitude is positive. Where no epoch qualified as
  usable and detected, the median was over every epoch with finite amplitudes and could be
  negative: two templates that describe neither star fit a blend as a difference of the two. A
  negative held fraction left every epoch of one benchmark system on a ridge, and for two others
  gave tables in which every epoch counted as usable while the companion's velocities were tens
  of km/s off. `todcor` now raises an error where no epoch has positive amplitudes, and
  `light="free"` returns the amplitudes as solved. In the pipeline the star stops with that error
  on the routes that asked for the template table (`period = "search"`, `light = "measure"`),
  continues with a flag where the table was only a source of starting values, and after the
  disentangling measures the table with the amplitudes of each epoch, with a flag and
  `velocities.light_source` set to `"free per epoch"`. One of the 33 blind systems of the
  benchmark is in this case with the default templates. With the search before D66 its light
  fractions were those of one epoch at which a higher minimum was returned, and its recorded run
  did not recover the period.
- **`VelocityTable.blended` is raised by a second solution as well as by a ridge (D67).**
  `good`, `find_period` and `fit_rv_orbit` therefore leave out more epochs than before where
  lines overlap: 3 to 12 percent of the epochs of the benchmark's 33 systems, by template
  tier. The first pass of `light="global"` supplies the light fractions only and does not
  search for second minima. The pipeline's tables and the recorded benchmark runs were
  measured before the change. A `VelocityTable` built by hand has an infinite `margin`.
- **The epoch comparison removes the model grid's smoothing from its operator (D65).**
  `Fit.epoch_statistics(grid_compensation=True)`, the default, and so `Fit.match_labels`, build
  the stellar operator with `sigma_op^2 = sigma_inst^2 - sigma_lib^2 - (7/12) dv^2`. Five discrete
  steps between a library spectrum and the epoch pixels smooth the template by `(7/12) dv^2`:
  the library's box average onto the model grid, the rotation kernel's pixel integration and
  the model pixel in the rebin, each `dv^2 / 12`, and the frame shift and the epoch shifts by
  linear interpolation, each `dv^2 / 6` on average. The epochs do not have this smoothing, and
  the difference was absorbed into `v sin i`. On the closed-loop fixture of
  `tests/test_pipeline.py` (native pixel 4.63 km/s, LSF 5.5 km/s, 11 km/s injected) the mean
  `v sin i` error over five noise draws went from -3.02 to -0.24 km/s.
  `test_the_pipeline_recovers_the_injected_system` had returned 6.91 km/s against the 8.25 its
  25 percent tolerance allows, and now passes with the tolerance unchanged (9.82 km/s in the
  study, with the temperatures, gravities, light fractions, semi-amplitudes and systemic
  velocity unchanged; `d65_grid_smoothing.md`). The compensation assumes epochs with no
  discretisation of their own. Epochs simulated on the model grid itself have all of it but
  the frame shift, and against them the compensation biases `v sin i` high (9 km/s fitted at
  11.1 in `tests/test_match_epochs.py`, whose recovery test now renders its epochs on a 1 km/s
  grid). A width that would fall below half a model pixel (when `dv > 1.10 sigma_q`) is floored
  there. That case and a model grid coarser than `sigma_q` each raise a `UserWarning` that
  names the grid spacing that avoids it. `EpochStatistics` records `grid_variance_kms2`,
  `operator_sigma_kms` and `notes` beside `lsf_sigma_kms`, which now holds the widths before
  the compensation, and prints them in the new `EpochStatistics.summary()`.
  `LabelMatch.assumptions` contains `epoch_quadrature_lsf_sigma_kms` and
  `epoch_grid_variance_kms2`. `match_labels` checks a compensated operator through those fields
  and rejects one whose widths do not follow from the declared instrument width, as produced by
  the resolving-power workaround of the research runs. The pipeline records the operator as
  `labels.epoch_operator` in `result.json` and flags a floored or coarse-grid compensation.
  `grid_compensation=False` reproduces the previous operator exactly.
- **The Gaia benchmark also declares the simulation's discretisation and the detector pixel
  (D65).** `build_star` declares `rvs_delivered_sigma_kms(product, simulation_dv_kms=grid.dv_kms)`,
  11.67 km/s on the DR4 grid (11.90 km/s on the DR3 grid), in place of 11.61. The
  simulation renders its epochs on a 2 km/s model grid through the box average, the rotation
  kernel, the shift interpolation and the rebin, which add `(5/12) dv^2` in variance (measured
  through the shipped chain: 1.29 km^2/s^2 without rotation, 1.52 to 1.58 with it). Each
  delivered sample retains the 0.245 A detector pixel's box average, whereas the operator
  integrates over the delivered pixel. The difference is `(Delta_det^2 - Delta_prod^2) / 12`:
  -0.25 km^2/s^2 on the DR4 grid and +5.09 on the DR3 grid (measured 17.312 against 17.303 with
  the interpolation). The previous declaration left both terms out.
  `gaia.SIMULATION_VARIANCE_FACTOR` is the `5/12`. On three slow-rotator products rebuilt at
  their archived MAP with the grid compensation on, the median `v sin i` error of the six
  components was +0.63 km/s (+0.32 for the primaries) at this declaration. It was +1.09 at
  11.61, +4.22 at the nominal width and +3.06 for the previous, uncompensated fit.
  Temperatures were within 0.9 K, gravities within 0.003 dex and light fractions within
  0.0001 of that fit. Benchmark results before and after are not comparable in rotation.
- **`gaia.simulate_rvs_dataset` takes the components' resolving power from their library
  (D65).** The new `library=` argument supplies `SpectralLibrary.resolving_power` (20,000 for
  the BOSZ entries, `None` for an intrinsic grid) as the default of `library_resolving_power`,
  which no longer defaults to 20,000. One of the two must be given, and they must agree when
  both are. The 20,000 default had broadened an intrinsic library to 9.06 km/s where the RVS
  gives 11.07. `benchmark.simulate_system`, `examples/14_gaia_rvs.py` and the tutorial pass the
  library, and the example and the tutorial now declare the delivered width to the
  disentangler and to TODCOR rather than the nominal 11,500.
- **The Gaia benchmark declares the line-spread width of the delivered epochs (D65).**
  `build_star` declares `rvs_delivered_sigma_kms`, 11.61 km/s at first and 11.67 km/s with the
  terms of the entry above, under both `resolving_power` settings. It previously declared the
  nominal resolving power of 11,500 (11.07 km/s). The manifest records the width as
  `settings.lsf_sigma_kms` and the report states it. Only the delivery's smoothing is added,
  not any model-grid smoothing of the analysis. On the D65 products the converged label fit
  had absorbed the difference into `v sin i`, so benchmark results from before and after this
  change are not comparable in rotation. The disentangled components, the velocity tables and
  the label fits all use the wider operator. `simulate_system` now takes the library's
  resolving power from `SpectralLibrary.resolving_power` instead of
  `meta.get("resolution", 20_000)`. Both give 20,000 for every BOSZ registry entry, but the
  fallback had simulated an intrinsic library (the test suite's toy grid) as one at 20,000,
  so that its delivered epochs had a width of 9.71 km/s against a declared 11.61. With the new
  declaration and the old fallback, the velocity table of one oracle system of the
  benchmark's end-to-end test failed (semi-amplitudes from the table 463 and 695 percent
  high, reduced chi-square 42.5). With both changes the semi-amplitudes are 1.7 and 3.7
  percent low at quoted errors of 2.7 and 2.9 percent.
- **The label stage flags what the epoch fit did not measure, and the light flag tests a ratio
  as well as a difference (D65).** A label in `LabelMatch.at_bounds` is named in its own flag
  with the reason, since a site on a bound or on the rotation plateau is left out of the
  covariance and the posterior-width flag does not detect it. Every note of `epoch_fit.notes`
  (a collapsed faint component) becomes a flag. The light flag is raised when the measured
  fraction differs from the declared one by more than a factor of 1.5 or by more than 0.15. It
  lists every component with its formal error, and it replaces the flag that named only the
  first component past 0.15. With sampling on, an epochs match is not refitted over `d_hat`
  draws, which `refit_draws` rejects. The stage logs this and does not flag a failure.
- **`LabelMatch.summary()` groups the additive-offset pairs of the epochs comparison (D65).**
  The offsets of the components enter the epochs only as their light-weighted sum, so their
  pairs correlate near -0.99 on every fit. They are now one line under "Degenerate pairs"
  rather than one line each, and an offset paired with a label is still listed.
  `flagged_correlations` is unchanged.
- `Fit.match_labels` defaults to `compare="epochs"`, built at the libraries' common resolving
  power. `albireo.match_labels` keeps `"native"` and rejects `statistics` without
  `compare="epochs"`. (D65)
- The warm-start `scan_vsini` default is 1, 5 and 10 km/s and a fifth and a half of the
  prior's upper bound, so slow rotation is tried. (D65)
- `compare="matched"` convolves each template with sqrt(sigma_inst^2 - sigma_lib^2) when its
  library declares a resolving power, and rejects a library at or below the instrument's.
  (D65)
- `match_labels(jitter=...)` defaults to None, which means on for the d_hat comparisons and off
  for "epochs". (D65)
- docs/math.md gains section 9.2a and the measured pull calibration in 9.5. (D65)
- **The candidate periods are merged by rank, and fifty peaks are taken instead of twenty
  (D64).** `_period_candidates` now merges its four periodogram sources round robin by rank,
  which resolves a collision in favour of the higher-ranked peak whichever source proposed it
  and makes a larger count strictly additive. It previously concatenated them in a fixed order
  with the swap-invariant peaks last, then deduplicated greedily at two percent. A low-ranked
  peak of an early source therefore displaced the top peak of a late one, and the proposal was
  not monotone in the peak count: 233 of 1296 starts present at twenty peaks were absent at
  fifty. Over the 33 blind systems of the benchmark's third run, the merge alone brought the
  true period to chi-square rank 1 on one further system, and no system lost its place.
  Raising the count to fifty (`_PERIODOGRAM_PEAKS`) gained one further system again, at twice
  the wall-clock time of the candidate fitting. A hundred peaks was measured and gained
  nothing beyond fifty.
- **`Analysis.period_decision_candidates` defaults to four instead of eight (D64).** Eight was
  set on the assumption that the true period ranked fourth to fourteenth among the candidates
  on the systems the search missed. The whole chi-square ranking, rebuilt offline, shows that
  the true period ranks first on every system recovered and is absent from the candidate list
  on nine of thirty-three. Eight would therefore reach one further system per population, at
  four more coarse scans per blind star. The docstring now records what the stage can and
  cannot do. The stage scores each candidate at a single point in the period and the
  eccentricity, the two quantities a sparse velocity table measures worst. Scanning each
  candidate's whole window instead is biased toward the shortest period, since peaks are
  spaced by about `0.28 P / T` and a short period's window holds ten to thirty times more
  independent trials. It is also unaffordable, at about 62 hours for four candidates against
  116 seconds. The stage has converted no benchmark miss into a hit. Its value is the flag it
  raises. On the Gaia blind tier the flag was raised four times, each on a system that ended
  with a wrong period.
- **The period search uses a floating-mean periodogram with twenty candidates, and the
  orbit fit decides among more of them (D63).** `find_period` computes the weighted
  generalized Lomb-Scargle periodogram of Zechmeister and Kurster (2009), with a free
  constant, in numpy. It replaces `scipy.signal.lombscargle` on the series scaled by the
  square root of its weights. Ten to twenty-five epochs falling into a dozen visibility
  windows hundreds of days apart have a sampling window whose mean is large at most
  frequencies, and a sinusoid with no constant term absorbs it as spurious power. On the
  oracle-tier tables of the second Gaia benchmark the true period ranked 9, 9, 15, 25 and
  103 among the distinct peaks on the five Gaia-like systems the search had missed, and
  1, 1, 1, 10 and 3 with the floating mean. `n_peaks` (default twenty, the best plus
  nineteen aliases) replaces the fixed six. The greedy peak loop visits the local maxima
  only. `n_harmonics=2` fits a fundamental and its first harmonic for eccentric orbits.
  The pipeline's search route proposes the union of the twenty single-harmonic peaks, the
  twenty two-harmonic peaks, the twenty peaks of the first component's own velocities and
  the swap-invariant peaks with their doubles. The first component's velocities are
  unaffected by a companion the templates could not follow, whose relative velocity is
  then noise while the primary's curve is intact. Every candidate orbit above the declared
  semi-amplitude ceiling or eccentricity maximum is set aside, because the spurious
  velocities of a 7-percent secondary had caused a wrong period to be selected at
  1537 km/s and e = 0.94. A semi-amplitude below the floor is not tested, because an
  unmeasurable companion gives one at any period. The route fits the eccentric Keplerian
  at every distinct start, merges fits agreeing within 2 percent on the fitted period and
  keeps the lowest chi-square. It names every distinct fitted period within 25 in
  chi-square of that fit as an ambiguity (`bootstrap.ambiguous`, `n_candidates`,
  `harmonic_peak` in the report). On the same 32 tables the recovery within 2 percent went
  from 23 to 28. The four left are two tables of ten or eleven epochs whose true Keplerian
  fits worse than an alias (the flag is raised on both), one period 2.04 percent off and
  one decision lost by 4.4 in chi-square. The frequency grid (ten per inverse baseline)
  and the 2 percent distinctness rule were tested and kept. A period near a third of the
  baseline is located to a few percent by the grid and determined by the fit. On the third
  Gaia run the table's chi-square still selected implausible orbits inside the declared
  ranges on the noisier bootstrap tables (twins at 6.10 d fitted at 0.248 d with
  K 233/239 at e 0.73; a 5.36-day pair at 1.13 d). The disentangling therefore now decides
  among the best few candidates (`Analysis.period_decision_candidates`, default 8: on the
  third run's misses the true period ranked 4 to 14 in the table's chi-square). Each
  candidate is declared with every semi-amplitude as the same range, so the model grids
  match. Its conjunction and semi-amplitudes are located by the coarse scans, and the
  prior-free marginal log-likelihoods are compared. When the table is overruled, a flag
  names both choices and the margin in nats. `bootstrap.decision` records every candidate.
  The decision takes about 340 coarse solves per candidate.
- **The semi-amplitude scan takes one component at a time and evaluates the move jointly
  (D63).** The scan now takes the first ranged component over a geometric grid at ratio
  1.25 with eight phases, and each further component over its own grid at the values
  already located. It then refines jointly twice, takes each component once more over its
  whole grid at the refined best, and tries the exchange-symmetric twin of the best for
  two ranged components. The start moves when the best trial exceeds it by more than 25
  nats jointly, and a component whose own move gains less than 5 nats returns to its
  start. The scan uses fewer trials than before (about 270 against 446 for two
  components), and the record's notes state which guard acted. The change follows from a
  measurement on the Gaia system whose 7-percent secondary the D62 scan had missed. The
  companion changes the log-likelihood by about 25 nats over its whole range, and its
  maximum is at its true semi-amplitude only while the primary's is within about ten
  percent of the true value. The primary's own peak falls by 50 nats within twenty
  percent. On a product grid at ratio 1.8, no trial held the primary close enough for the
  companion's likelihood to peak at the true value, and the local refinement did not move
  the companion out of the basin in which it started. The guard then rejected the correct
  joint move (39 nats) as two single-component holds of 15 nats each. Between two passes
  each star's prior amplitude is now profiled at the located orbit through the model's
  light site. The marginal likelihood is exactly invariant under scaling a star's light by
  a factor and its smoothness hyperparameters by the factor squared (to 5e-10 nats). The
  profile therefore measures the best-fitting prior amplitude and not the light (its
  maximum was at 0.3 to 0.7 of the injected fraction on four systems). Where the profile
  peaks a factor of two or more from the start, the hyperparameter starts are moved and
  the scan is repeated (`fit.k_scan.prior_scales`, a note in the record). A secondary
  declared at six times its light, for which the scan had returned a static companion,
  was then recovered to within 4 percent of its semi-amplitude.

### Fixed

- **The continuum unit of the BOSZ entries.** `ingest_bosz` recorded
  `meta["continuum_unit"]` as "upstream BOSZ surface flux". The BOSZ 2024 files hold the
  Eddington flux H_lambda (erg s-1 cm-2 A-1), the surface flux divided by 4 pi; the
  TLUSTY entries, which store H_lambda, have continua 0.95-0.99 of the BOSZ ones at the
  nodes the two share. The key now reads "upstream Eddington flux H_lambda, erg s-1 cm-2
  A-1" for both families, and a cache built earlier is relabelled when it is read; its
  arrays and content digest are unchanged. Only the label was wrong: the model uses ratios
  of continua, in which the unit cancels.
- **A check that libraries mixed in one model share the continuum unit.** The
  `SpectralLibrary` docstring said that the fit checks `meta["continuum_unit"]`, and no
  code read the key. `RadiusRatio`, through `match_labels` and `Fit.match_labels`, and
  `eclipsing.LibrarySet` divide one library's continuum by another's, and now refuse
  libraries that record different units, or a library that records one beside a library
  that records none; libraries that all record none are not compared. `Fit.match_labels`
  checks before it builds the epoch statistics. `ScalarDilution` and `FixedDilution` do
  not read the continua and are not checked. A unit checked against another grid's is
  recorded with `library.replace(meta={**library.meta, "continuum_unit": unit})`.
- **The simplex interpolator outside the hull of a lattice.** `SimplexInterpolator` takes
  the simplex whose smallest barycentric coordinate is largest. Outside the hull of a
  lattice several simplices share that coordinate exactly (it is the point's distance
  beyond the hull plane in lattice steps), and a plain `argmax` left the choice to the
  rounding of the coordinates, which changes with the batch layout and the jax version.
  The clipped weights of the tied simplices give different spectra: on the test grid a
  point moved by up to 0.021 in normalized flux between one batch and blocks of 16 under
  jax 0.12.1, and by up to 9.7e-4 between one batch and the point alone under jax 0.11.0.
  The first simplex within `HULL_MARGIN_TOL` of the largest is now taken, so the
  extrapolated spectrum no longer depends on rounding. Inside the hull a tie is a point on
  a shared facet, where the simplices agree, and the result changes at most at the
  rounding level; under jax 0.11.0 the 47 points of the test agree bit for bit with the
  previous code in one batch. The interpolator is the default only for grids that are not
  complete boxes (`method="auto"` takes the cubic on a box). The label fit's soft hull
  barrier pushes a fit back inside the hull, but its optimizer steps outside the hull
  evaluated these spectra. Found when jax 0.12.1 made
  `test_crossval_evaluates_in_blocks_with_programs_it_keeps` fail in CI. On the
  barycentric path that test now compares the blocks with one batch to rounding, since jax
  0.12.1 compiles the contraction differently for the two batch sizes (the last bit
  moves); the box paths stay bit-identical.
- **A jitter test's tolerance.** `test_jitter_equals_rescaling_the_inverse_variances`
  compared each element of `d_hat` to an absolute 1e-12. Under jax 0.12.1 the two routes
  to the same likelihood round differently in the solve, by up to 1.2e-11 of the largest
  element (zero under 0.11.0), so elements near 1e-3 failed. The absolute tolerance is now
  1e-9 of the largest element.
- **The windows of a nebular component at a nonzero velocity.** `Nebular(v_kms=u)` shifts
  the component by `u` (`nebular_v_kms` of `build_problem`), so its spectrum holds the lines
  at rest, but the `Disentangler` built the confining windows at `u`, `u` away from the
  lines. Beyond the 300 km/s half-width a window missed its line. On a simulated SB2 with a
  nebula at +400 km/s the emission went into the stars and both semi-amplitudes ran to the
  lower bounds of their ranges (-65% and -63%), against 1% with the windows at rest. The
  windows are now built at rest. Declarations with `v_kms = 0`, the default and that of
  every recorded run and of `examples/04_nebular.py`, build the same windows. A declaration
  that followed the BLOeM tutorial with a nonzero `v_kms` now has its windows centred on the
  lines, and its fit changes. The docstrings of `nebular_windows`, `build_problem` and
  `Nebular`, `docs/math.md` and the BLOeM tutorial, which stated that the shift and the
  windows take the same velocity, now define the windows' velocity as that of the lines in
  the component's spectrum, the nebula's velocity minus `nebular_v_kms`.
- **The `Disentangler`'s conjunction scan, ranges and renormalization.** The phase scan took
  the first NaN trial as its maximum, which could then start the fit; such trials now rank
  below every finite one, and `Disentangler.fit` raises an error when no trial is finite.
  A vector `Between` semi-amplitude range below zero was bounded per star by the magnitude
  of its upper end (40 km/s for `Between(-120, -40)`), and is now bounded by
  `max(|lo|, |hi|)`, as `Between.upper` takes it; ranges above zero keep their bounds.
  `Fit.renormalize_epochs` applied a generator `exclude` to the first epoch only and turned
  a reversed range into one warning per epoch; the ranges are now read once and a malformed
  range raises `ValueError` before any epoch is corrected.
- **Zero points and failures in the pipeline's velocity stage.** The stage dropped the
  template zero points and correlated again on any `ValueError`; it now does so only where
  the default search window that the zero points leave is empty (a `ValueError` subclass
  raised by the `Disentangler`), and raises any other failure at once. Where no epoch has
  the weighted pixels the free pass of `light="global"` needs, the pipeline reports the
  correlation's own reason instead of templates that do not describe the components. A
  `Fixed` noise correlation was recorded as fitted in `result.json` and the log; its value
  is now recorded per instrument.
- **BLOeM stars when the multiplicity table cannot be read.** The pipeline resolves BLOeM
  stars without the class table, which it does not read. `albireo fetch` reads the class
  table once per command; if it is empty, renamed or unreachable, the stars are printed as
  unclassified and are not failed.
- **Benchmark result paths, cadence and figures.** The benchmark read the result of a star
  whose name differs from another's only in case from the other star's directory; it now
  finds each directory with the pipeline's own assignment. DR3 transit counts of the
  scanning-law cadence were placed over DR4's 66 months and are now placed over DR3's 34;
  the DR4 epochs are unchanged, and a DR3 scanning-law benchmark resumed in an existing
  directory keeps its earlier results, since the resume key does not record the span. The
  Teff panel of the summary figure now compares component A with the star it was matched to
  where the pair was recovered in the other order, and velocity panels of equal periods are
  ordered by name.
- **XLA thread settings of the survey's worker processes.** The bare
  `intra_op_parallelism_threads=1` token, which XLA ignores, is removed, and the caller's
  `XLA_FLAGS` are kept, as for the pipeline's workers.
- **Band assembly and null models at a declared prior bandwidth.** `band_block_tridiagonal`
  raises a `ValueError` for a half-bandwidth below the prior's declared one, including
  through an explicit `sensitivity_forecast(half_bandwidth=...)`, instead of assembling a
  truncated prior in which a negative slot index wrapped to the main diagonal; no internal
  caller reaches this case. The null model of `k2_scan` and the prior that
  `MarginalOrbitModel` rebuilds from fitted `(tau, eta)` keep the declared prior's
  half-bandwidth, as `calibrate.detection_limit` does; with the default prior the results
  are unchanged.
- **Concurrent writers of one library or BOSZ shard.** `save_library` and the shard
  download of `fetch_library` wrote through a fixed `<name>.part`, so two processes
  finishing together could collide on the rename. Each write now goes to a temporary name
  of its own beside the destination and is moved into place with `os.replace`. A process
  stopped during a write leaves its temporary file; the next write of the same target
  removes those not modified for a day.
- **Messages and annotations.** A declaration that `fit_templates` rejects now names the
  star and the label (`logg of 'B': Known(4.3, 0.0): sigma must be positive`), and the
  annotation of `simulate_dataset` accepts an array for `epoch_snr`, as the function
  already did.
- **`Problem.half_bandwidth_bound` with AR(1) noise.** The bound left out
  `Problem.ar_bandwidth_extra`, so a jitted marginal with
  `half_bandwidth=Problem.half_bandwidth_bound(v)` could assemble an incomplete band and
  return a wrong value without an error (-inf in the case measured). The bound includes the
  extra on a correlated problem, and with `ar1=True` on the diagonal problem.
  `MarginalOrbitModel` reserved the extra itself, so fits through it are unchanged.
- **Error paths of the likelihood.** The check of `marginal_loglikelihood(validate=True)`
  was an `assert`, which `python -O` removes, and `draw_spectra` on a result read back
  without its precision raised an `AttributeError`. Both raise their intended errors.
- **`Between.upper()` and empty priors.** `Between.upper()` returned the largest `|hi|`, 40
  for `Between(-120, -40)` instead of 120, so the warm-start velocity trials of the label
  fit lay outside the prior or on its edge. It returns the larger of `|lo|` and `|hi|`;
  symmetric and non-negative ranges are unchanged. `Between` with `lo >= hi` and `Known`
  with a non-positive `sigma` had a NaN log density, and the fit failed inside numpyro; both
  raise a `ValueError` where the prior is used.
- **`SmoothnessPrior.half_bandwidth` under `jax.jit`.** It was not part of the pytree, and
  every pytree transformation reset a value set by the caller to the default of 2. It is
  static data of the pytree. Priors with the default are unchanged.
- **`solve_kepler` and `radial_velocity` differentiated at `ecc=0`.** `jax.grad` and
  `jax.jacfwd` raised "Called multiply with a float0 array" for an integer eccentricity.
- **`share_wavelength_grid` on log-uniform grids.** Without `step`, an epoch was placed by
  the reference's median step, too large at the blue end of a log-uniform grid, and the call
  raised an error as for different wavelength solutions. The offset is the rounded
  fractional index on the reference wavelengths. Grids of constant step are unchanged.
- **Headers read by `albireo.io`.** `read_raw_spectra` ignored
  `[read] frame = "barycentric"` of a pipeline configuration, so a file without `SPECSYS`
  was read as topocentric. A FITS `-LOG` axis overflowed, a natural-logarithm axis (HERMES)
  gave 2.6e8 Å and `DC-FLAG = -1` gave 10 to 1000 Å; each is read as defined or raises an
  error. A date-only `DATE-OBS` was read as midnight; the time is taken from `TIME-OBS`,
  `UTSTART`, `UT-START` or `UT`, and without one of them the reader raises an error that
  advises `bjd=`. Sexagesimal site, `RA` and `DEC` keywords are read. Linear and
  `DC-FLAG = 1` axes whose wavelengths lie between 100 Å and 1e6 Å are read as before; an
  axis with wavelengths outside that range, such as one in metres without `CUNIT1`, raises
  an error that names `wave_scale=`. A binary table whose wavelength and flux columns
  differ in length raises an error that names them; before, the reader fell back to the
  image HDUs and could read another array of the file, such as a VARIANCE image, as the
  spectrum.
- **Saved results.** A fit read back with `load_fit`, such as the pipeline's `fit.npz`,
  lacked `MAPResult.potential_trace` and returned `potential_fall() == (nan, 0)`; the trace
  is stored. A `MarginalResult` read back without its precision could not be saved again.
  The fallback of `to_inference_data` used arviz 0.x keywords, which arviz 1.x rejects, and
  dropped the divergences. `export_draws(..., format="ispec", std=...)` raised an error for
  a standard deviation with one row per component.
- **`simulate_dataset` and two plots.** `simulate_dataset` rejected an LSF width given as a
  NumPy scalar, and a scalar `bjd` raised `IndexError`. `plot_light_fractions` raised a size
  mismatch for a constant light ratio against epoch times, and `plot_residual_zscores`
  titled its lag-1 panel "median nan" where an epoch had fewer than three good pixels.
- **`import albireo.__main__`** ran the command line, so a tool that imports every module,
  such as pydoc, parsed its own arguments and exited.
- **Truncated and concurrent downloads.** The helper with which `albireo.examples` and
  `albireo.library` fetch files did not check the body against its `Content-Length`, so a
  truncated BOSZ shard or wavelength grid was kept as complete. Each transfer is checked and
  written to a temporary file of its own. Caches built before this change are not checked
  again.
- **`albireo.archive`.** An `ssl.SSLError` or `http.client.IncompleteRead` during `download`
  escaped the per-record handling, so no `manifest.json` was written; each failure is that
  record's `FAIL` line, and a record listed twice is downloaded once. `spectra_query` wrote
  NumPy 2 coordinates into the ADQL as `np.float64(...)`, which the service rejected.
- **`Disentangler.fit()` with a telluric or nebular component and an adapted prior
  amplitude** raised `AttributeError`, because the adaptation looked up the star's row by
  component name.
- **The phase scan of `Disentangler.fit()` after an adapted semi-amplitude scan.** Where the
  first pass of the semi-amplitude scan moved the start and the repeated pass did not, the
  phase scan at the chosen semi-amplitudes was skipped, and the fit started from the
  conjunction of the joint scan. It runs whenever either pass moved the start. The pipeline
  fits every star with a ranged `k`, so the Gaia RVS benchmark runs from D63 onward may
  include stars that took this path (D63 records one); they were not rerun, and the size of
  the effect is not known. The packaged example declared with light fractions 0.3 and 0.7
  takes the path and is unchanged bit for bit.
- **The checks of a `velocities=` declaration** tested the declared table, while the model
  removes one zero point per star, so a table that differed between the stars only by a
  constant passed, although after centring it is the cold start that fails (D42). The
  cold-start check and the warning for velocities inside the LSF width both use the centred
  table, with a tolerance of 1e-9 of its largest velocity, so per-star offsets no longer
  hide an unresolved pattern from the warning.
- **Semi-amplitude specifications for several stars.** `Orbit(k=Between(10, 90))` with two
  stars built a scalar `k` site, which failed at the first likelihood evaluation, and
  `k=40.0` raised `TypeError`; a single-valued specification for two or more stars raises an
  error that names the vector form. `Between([10, 5], 90)` scanned both stars from the first
  lower bound, and is scanned per star.
- **Free velocity tables.** `Fit.free_velocities()` on a declaration that fixes an orbital
  site, a circular orbit among them, returned a table on which every solve raised
  `ValueError`. A fitted noise correlation was not carried over, so the table and its
  `velocity_errors()` were fitted under the diagonal noise model. Both are corrected.
- **Reports of the `Disentangler`.** `Fit.summary()` raised `KeyError` for `k=Fixed(...)`,
  and `Posterior.summary()` raised `IndexError` for a single star. `Fit.laplace_check()` and
  `Fit.sample()` on a fit from `Fit.smoothed()` used the conjunction window of the
  declaration. One failed phase trial made `PhaseScan.contrast` infinite, and `explain()`
  reported a `Fixed` noise correlation as fitted.
- **One-star label fits.** `match_labels` raised an error for every one-star declaration
  with the default `ScalarDilution`, whose factor started on the upper bound of its prior,
  and the pipeline flagged such stars "labels failed". For a declared light of 1 or more the
  prior extends to twice the declared light. In the pipeline such a star now has labels, and
  the label fit sets the zero point of its template, as for a pair.
- **The warm start and the draws of the label fit.** `refit_draws` started each draw from
  the warm-start node, and on the test problem 40 to 60 steps left even a draw equal to the
  data 10 and 32 K short of the optimum in Teff, so the spread included the optimizer's
  distance from convergence; the draws start at the best fit, and one star's Teff spread
  fell from 8.3 to 4.0 K. The default scan trials ignored each component's own prior.
- **The label fit against `d_hat`.** A NaN pixel made every scan chi-square NaN, reported as
  priors that no node satisfies; it raises an error that counts the pixels. With
  `compare="matched"` the convolution spread excluded flux into pixels that stayed in the
  likelihood; each excluded range is widened by the kernel's half-width. With a shared [M/H]
  the nearest-node null summed best nodes on different metallicity slices; it is the best
  scan candidate. The nulls of `examples/11_labels.py` in `docs/benchmarks.md` (7.6e3, 3.8e4
  and 1.5e5) were computed this way and were not regenerated; on one configuration of the
  example the null rises from 10,810 to 12,070. A failed Laplace approximation is recorded
  under `assumptions["laplace_failed"]`.
- **`todcor` with a velocity range shorter than the refinement window.** A minimum up to
  about 3 pixels beyond the end of `v_range` was reported as the velocity without the
  `at_edge` flag; those shifts are no longer searched. Ranges at least `2 coarse_step + 5`
  shifts wide, as used by `Fit.measure_velocities`, the pipeline and the survey, give the
  same tables bit for bit.
- **Other defects of `todcor`.** Under `light="global"` an instrument whose every epoch had
  too few weighted pixels raised an error or a `KeyError`; its epochs are skipped with a
  warning. The grid-margin warning tested the spread of the barycentric offsets, so one
  topocentric epoch could leave the template grid short by up to its barycentric velocity
  without a warning; it tests the shifts searched. `todcor_batch` stopped with `KeyError`
  under `on_error="record"` for a star without templates.
- **`find_period` with a zero error.** The velocity had an infinite weight, every power was
  zero, and the end of the frequency grid was returned as the period. A velocity enters the
  search only with a positive finite error. Tables with positive errors are unchanged bit
  for bit.
- **Starting values and summaries of the velocity-table fits.** `fit_rv_orbit` with `ecc=0`,
  a start outside the bounds of 0.95 or a `k` of the wrong length failed inside SciPy or
  NumPy; each raises a `ValueError` that states the domain. `RVOrbit.summary()` reported a
  held eccentric shape of `fit_rv_ephemeris` as "held at zero" and its held period and
  conjunction with zero errors.
- **`detection_limit` with a trial that is not finite.** A NaN peak sorted first among the
  null peaks, so with fewer than 200 null trials one failed trial became the threshold,
  every injected trial fell below it, and the summary quoted `D > nan`. A failed trial stops
  the calibration with its seed, and a template with a non-finite value at a sampled pixel
  raises an error.
- **`SpectralLibrary.resampled_to` on a grid that the library covers in part.** An end pixel
  that overhung the library came out scaled by its coverage, a false line of depth one minus
  the coverage. The projection raises an error where a model pixel is covered by less than
  1 - 1e-10. Grids padded as the pipeline pads them are not affected.
- **The cubic interpolant on label axes of unequal steps.** Catmull-Rom in its equal-step
  form was not exact on linear data along such an axis (2.5e-3 at 4350 K on an axis of 4000,
  4100, 4200, 4500 and 5000 K) and its derivative jumped at the nodes. The tangent is that
  of the parabola through the node and its two neighbours. The registered boxes have equal
  steps and are unchanged bit for bit.
- **`fit_templates` near the seam of two library boxes.** Within 5 K below the shared
  temperature, the upper side of the temperature difference was rendered from the next box
  at that box's edges, so the derivative was in part a difference in gravity (18 times the
  derivative in the star's own box on the case measured). The template fits of the Gaia RVS
  eclipsing-binary survey (D70), with seams at 4000 and 7000 K, went through this path for
  any star within 5 K below a seam during the fit; the effect on the recorded survey was not
  measured.
- **Other defects of `fit_templates`.** A star whose library has no metallicity axis
  reported the shared metallicity; it reports NaN. A free-scale epoch at the limit of 20
  scale rounds returned a residual and design that did not match its shifts, a limit no test
  fit reached.
- **The comparison of an exchanged simulated pair with its injected values.** Where the
  components come out in the other order, `result.json` compares them with the injected
  values in that order, but the orbital elements were not exchanged, so
  `elements_disentangling`, `elements_table` and their pulls reported an error of about
  180 degrees in `omega_deg` on an eccentric orbit, and an error in `t_conj` equal to the
  phase between the two conjunctions (0.5 on a circular orbit, 0.39 at e = 0.3 in the case
  tested). The exchanged values carry `omega + pi` and the other conjunction. The rows
  "abs(d t_conj) [phase]" of the Gaia RVS benchmark in `docs/benchmarks.md`, whose orbit and
  blind tiers had 5 to 26 per cent of their systems exchanged, and the tables of
  `docs/tutorials/gaia-rvs-benchmark.ipynb` include these errors and were not recomputed.
- **Semi-amplitude errors of exchanged pairs in the Gaia RVS benchmark.**
  `benchmark.collect` divided the semi-amplitude differences of an exchanged pair by the
  unexchanged injected semi-amplitudes, so each relative error was off by about q or 1/q.
  The rows "abs(dK1 / K1)", "abs(dK2 / K2)" and "K1 and K2 within 5%" in
  `docs/benchmarks.md`, whose orbit and blind tiers include exchanged runs, and the tables
  of `docs/tutorials/gaia-rvs-benchmark.ipynb`, whose twin pair is exchanged under the
  `orbit` tier, include these errors. The size of the effect was not computed; the
  per-system rows of the runs in `docs/benchmarks.md` were not available.
- **Resumed and GOST runs of the Gaia RVS benchmark.** A resume kept any existing
  `result.json`, although the noise seed of a system depends on the planned set, so a change
  of tiers or of `min_transits` mixed results simulated with other noise. A result recorded
  under other settings (`benchmark_key.json`) is run again with a warning, and the earlier
  one is kept as `result.stale.json`. Under the GOST cadence, `snr_total` and the figures
  use the number of epochs simulated (`n_epochs`, a new column of `rows.csv`) instead of
  the system's number of transits, and `simulate_system` without `bjd` restricts the GOST
  transits to the span of the product's release, where it took the DR4 span for every
  product.
- **The argument of periastron of an exchanged catalogue pair.** Where a catalogue lists the
  less massive star first, the adapters of `albireo.population` exchange the components, and
  the new component 1 kept the other star's `omega`, which mirrors its velocity curve. It
  takes `omega + pi`. Four eccentric SB2 systems of the recorded Gaia population of D61 and
  D63 (e = 0.013, 0.050, 0.087 and 0.468) went through this path. Their injected values were
  self-consistent, so the recorded scores stand, but their curve shapes differ from the
  catalogue's, materially at e = 0.468, until the population is rebuilt from the archive.
- **Catalogue adapters of `albireo.population`.** `query_gaia_sb2` converted every cell with
  `float()`, so a `source_id` above 2^53 lost its low digits, and its join repeated 72 of
  5376 sources; the 14 recorded Gaia systems are not affected. `from_debcat` with
  `relation="eker"` read M_G and M_V on two different rows, an error of up to 1.4 mag, and a
  system without a colour took the mean of the two stars' G - G_RP, which differs from the
  colour of the summed fluxes by up to 0.43 mag for mass ratios of at least 0.3. No recorded
  benchmark uses either.
- **The GOST cache.** An interrupted write left a truncated GOST cache file that failed on
  every later call; the response is written to a temporary file and moved into place.
- **`eclipse_light` and `survey.collect`.** With a scalar time `eclipse_light` mixed the
  light fractions of the two stars; every caller in the package passes one-dimensional
  times. `survey.collect` recorded the commit of any git work tree around the installed
  package; it records one only for a checkout with the package at `src/albireo`.
- **PEPSI products with repeated or non-finite wavelengths.** A repeated wavelength raised
  an error later without the name of the file, and a non-finite one kept an `.all` product
  from being labelled `arm = "both"`. No product checked for D73 contains either.
- **`telluric_shift` with a region whose maximum lies outside the refinement window.** The
  parabola through the window's edge extrapolated without bound: with the O2 gamma band of a
  noiseless spectrum displaced by 9 or 10 km/s, the zero point was -0.97 or -1.65 km/s
  instead of 0. Such a region is left out. The zero points of the 93 APF exposures of the
  blind test are unchanged.
- **Rows in the APF reader.** `apf.extract` merged the rows in the order given, so rows in
  echelle-order sequence returned part of the spectrum without an error and repeated rows a
  wrong one. Rows are taken in increasing order without repeats, and a row outside 0 to 78
  or not an integer raises an error.
- **`sensitivity_forecast` with `region_floor=0`, and `plan_epochs`.** `region_floor=0` kept
  coordinates that no epoch reaches, 270 instead of 237 on the test fixture, with a leading
  mode at the prior's width. `plan_epochs` built epochs without `lsf_sigma_kms`, so a design
  under a `PER_EPOCH` LSF raised an error; planned epochs take the width of their template
  under its own instrument key.
- **The candidate fits and the mirror flag of the pipeline.** After a disentangling with
  declared `velocities`, the candidate fits of the orbit interchanged the components at any
  light ratio: on 54 simulated 95/5 tables this put K1 (30 km/s injected) as high as
  45 km/s. The interchange is skipped above a light ratio of 3, as on the Keplerian route
  (D65). The mirror-orbit flag compared the two best of 42 phase trials, neighbours near a
  broad peak, and fired on most scans; it compares the best trial with the best one at least
  a quarter period away, which changes `n_flags` in benchmark rows.
- **The `period = "search"` route.** A declared `k` prior was replaced by a Gaussian on the
  table's value; it is kept. One phase trial without a finite marginal likelihood made a
  candidate's value NaN; the value is the maximum over the finite trials. Results are
  unchanged wherever every value is finite.
- **Batches and re-runs of the pipeline.** `run_pipeline(stars=[...])` assigned directories
  over the selection only, so of `HD 1` and `HD_1` the second overwrote the first when run
  alone; directories are assigned over the whole batch, names that differ only in case
  included. A failed re-run could leave an earlier `result.json`, which `benchmark.collect`
  scores as a success; a re-run removes the earlier products. A non-finite residual z-score
  rms stops the star.
- **The memory of the label stage on long optical windows.** `Fit.match_labels` with
  `compare="epochs"` needed about 12 GB on an 18,739-pixel PEPSI window with the 455-node
  BOSZ FGK R = 20,000 library, and by XLA's buffer assignment would have needed about 47 GB
  of commit on a 36,085-pixel APF window. The warm-start node scan evaluated all the nodes
  in one vmapped program, with 11.2 and 21.5 GB of temporaries, and jaxlib releases a
  program's temporaries only after the next call of the scan has allocated its own, which
  doubles the commit. Five changes bound it. The scan evaluates the nodes in blocks of 32.
  `BoxInterpolator` gathers only the rows of its stencil, 4 x 4 x 4 = 64 for the cubic on a
  three-label box, instead of the first axis's stencil across the other axes, 4 x 5 x 7 = 140
  on the BOSZ box, which halves the temporaries of every program that interpolates. The
  restart scans of the epoch comparison evaluate 8 points per program instead of 32.
  `Fit.match_labels` takes the spectra and their standard deviation from one solve of the
  marginal at the MAP; `Fit.spectra()` and `Fit.std()` solve it once each, and in succession
  the second solve allocated its buffers before those of the first were released, 7.1 GB
  of commit at 36,085 pixels against 5.1 GB for one solve. `Fit.write_spectra` and the
  pipeline's products, plots and spectral comparison use the same single solve. Stars that
  declare the same library object share its projection onto the model grid and its
  interpolator, which were made once per star where the library's own cache does not apply
  (above 96 MB, about 13,800 model pixels for this box), 0.25 GB per copy at 36,085 pixels.
  On a simulated 4,000-pixel case the peak commit of the stage fell from 10.2 to 3.2 GB and
  its wall-clock time from 116 to 67 s, and every output of `LabelMatch`, both node-scan
  surfaces included, was identical bit for bit. On simulated cases of 18,739 and 36,085
  pixels the stage peaks at 4.1 and 5.3 GB of commit, in the node scan, with outputs
  identical bit for bit to runs with restart batches of 32 and the earlier setup. The
  restart scores in batches of 8 differ from those in batches of 32 by up to 3.2e-16
  relative, so a near tie between two restart starts can be resolved differently. Tests
  bound the XLA temporaries of the scan program on a 455-node box and check that the
  spectra and their errors come from one solve and that stars share a library's projection.
- **Bold symbols in the mathematics of the documentation site.** `\boldsymbol` was left
  unrendered on the site (64 expressions of `docs/math.md`, among them every
  $`\boldsymbol\Lambda`$), because MathJax's on-demand loading of the extension did not
  survive the page's re-typeset. `docs/javascripts/mathjax.js` now loads it explicitly. GitHub's
  rendering of the same pages was not affected.
- **Statements about other disentangling codes, checked against their sources.**
  `docs/science.md` credited González & Levato (2006) with the $`\chi^2`$ grid over the
  semi-amplitudes (it is due to Shenar et al. 2020 and 2022; the iteration is due to
  Marchenko, Moffat & Eenens 1998), described Spectangular as weighted and without orbital
  errors (it is unweighted and gives curvature-matrix errors), called fd3 an open program (no
  licence is stated), attributed the Fourier undulations to Ilijić, Hensberge & Pavlovski
  (2001), stated that the interpretation of LB-1 and HR 6819 depended on the light ratio (in
  LB-1 it changed the abundances, not the semi-amplitudes), and gave PSOAP's limit as a
  cubic scaling (the authors state 10 Å segments). `docs/benchmarks.md` gave Shenar et al.
  2020 as A&A 639, A6 (it is L6), misquoted González & Levato, and attributed the LB-1 and
  HR 6819 analyses to a code that those papers do not name. The same entries are corrected in
  `internal/design.md` and `paper/paper.md`.
- **The accuracy comparison of albireo, fd3 and shift-and-add, scored at a common
  resolution.** `scripts/fd3_bench.py` scored every code against the injected spectra before
  the line-spread function. albireo is given the LSF and deconvolves, while fd3 and
  shift-and-add return the spectra at the instrumental resolution, so the LSF's own
  broadening was counted as their error, and the documents stated that albireo had about
  half the error of the other two. The harness now scores every code against the injected
  spectra convolved with the LSF, with albireo's spectra convolved with the same LSF. On the
  recorded benchmark the aligned errors are 0.0033 / 0.0052 (albireo), 0.0055 / 0.0090 (fd3)
  and 0.0145 / 0.0226 (shift-and-add, seven sweeps): albireo's are 0.6 times fd3's over twenty
  noise realizations, from noise above the LSF cutoff that it removes because it is given the
  LSF. Seven sweeps of shift-and-add are far from converged, and its limit, after about
  20,000 sweeps, is 0.0041 / 0.0064. `scripts/fd3_bench_checks.py` adds the noise
  realizations, albireo without the LSF and with ML-II weights, the error by frequency band,
  the bias and the dependence on the number of sweeps. `docs/benchmarks.md` ("The three-code
  comparison at a common resolution") and `docs/comparison.md` §4 are corrected.
- **Two AI Phoenicis statements, measured again under the corrected conventions.**
  `scripts/aiphe_bench.py` compared albireo's deconvolved spectra with those of
  shift-and-add, which are at the instrumental resolution. It now convolves albireo's spectra
  with each epoch's line-spread function, averages them over the epochs, and prints the
  recorded convention beside the result. After seven sweeps the mean-aligned differences are
  0.025 / 0.030 on 5341–5440 Å, recorded as 0.029 / 0.037 on 5340–5440 Å, and most of the
  remainder lies at periods the epochs determine weakly. The test of the library's
  microturbulence, run in August with `compare="matched"`, was repeated in native mode: at
  ξ = 1 km/s the secondary is again hotter (+254 K against +215 K) and χ² larger (454,292
  against 419,616). `docs/benchmarks.md` is corrected, with the earlier values kept, and the
  AI Phe tutorial quotes the native figures.
- **`todcor` on two identical templates with free amplitudes.** Where two templates are the
  same spectrum and their shifts nearly coincide, the normal equations are singular to
  rounding, the minimum chi-square can come out negative and a variance of the error
  sandwich not positive. Such an epoch raised `ValueError: math domain error` or was
  returned with an error of zero. It is now flagged `blended` and has no error, as an epoch
  with an indefinite curvature is.
- **`solve_kepler` and `radial_velocity` are compiled once per array shape outside `jit`.**
  The Newton step of the solver was a closure made on every call. Outside `jit`, JAX compiles
  a loop once per body function and keeps the program, so every call compiled the loop again:
  29 to 40 ms and 1.9 MB of retained memory per call, over 1500 calls of `radial_velocity` on
  arrays of one shape. The step is now a function of the module, with the eccentricity and the
  mean anomaly in the loop state. The same calls take 0.5 ms each and the memory does not
  grow. The values are unchanged bit for bit outside `jit`, under `jit` and `vmap`, and
  through the derivative rule. `RVOrbit.predict` had been given a compiled predictor for this
  reason, and keeps it.
- **A simulated population no longer compiles array programs for every system.**
  `benchmark.simulate_system` built a model grid whose length followed from each system's
  velocities and rotation. Outside `jit`, JAX compiles an array operation once per array
  length and keeps the program: 59 compilations, 1.36 s and 87 MB of retained memory per
  system, 2.4 GB after 24 systems drawn from the FGK box. Four changes remove it.
  `simulate_system` rounds the number of pixels of the grid it builds up to a multiple of 512
  at the red end, where the library extends that far (`rvs_model_grid(length_multiple=...)`).
  `simulate_dataset` evaluates the Keplerian velocities and the velocity-to-pixel conversions
  in blocks of 32 epochs; a new number of epochs had cost 17 compilations, 0.38 s and 28 MB.
  `todcor` converts the barycentric velocities of a dataset in the same blocks, where it
  compiled once per number of epochs.
  `SpectralLibrary.resampled_to` is a sparse matrix product in SciPy and compiles nothing, and
  `Template.from_library` and `library_component` build their kernels in NumPy. The
  simulation now takes 0.13 to 0.17 s per system and compiles nothing after the first
  systems, and the memory of the process is flat. The delivered epochs, the noiseless
  detector spectra, the injected velocities and the templates of the 24 systems are unchanged
  bit for bit. The component spectra returned with a system differ in the last 3 to 47 pixels
  of the unrounded grid, where its rotation kernel met the zero-filled end; those pixels are
  in the margin and do not reach the detector. The record of a run has the rounded `grid_n`
  (`docs/benchmarks.md`).
- **`VelocityTable.settings["scale"]` records the `scale` option.** The loop over the epochs
  reused the name for the rescaling of the errors, so the entry held the reduced chi-square
  of the last epoch, or 1.0 under `errors="ivar"`. Nothing in the package read it.
- **`todcor` returns the lowest minimum of the chi-square where the lines overlap (D66).** The
  surface of two components with overlapping lines is a valley of constant light-weighted mean
  velocity with two minima: the solution, and the pair with the velocity difference of the
  opposite sign. The search refined the lowest sample of its coarse pass alone, within the
  cells touching the lowest integer shift, and neither the coarse samples nor the integer
  shifts show which minimum is the lower. On simulated Gaia RVS epochs with the lines up to
  60 km/s apart it returned a minimum above the lowest at 43, 70, 73 and 90 of 360 epochs for a
  S/N of 15, 40, 100 and 300, by up to 1421 in chi-square, and 45 to 49 of the 480 epochs of
  the sweep had a velocity more than five quoted errors off at every S/N. The search now
  refines every minimum of the coarse surface and of each full-resolution window that can
  contain the lowest one, moves the refinement from cell to cell until no neighbouring cell is
  lower, and is repeated from the exchanged pair of every pair of components. It returns the
  lowest chi-square of a lattice of an eighth of a pixel at all 1440 epochs
  (`scripts/todcor_blend_bench.py`). The epochs more than five quoted errors off are now 46,
  17, 1 and 0 of 480: those at which the noise has made the exchanged pair the better fit
  (`docs/math.md` §10.3), which the margin of D67 flags where the two minima give different
  velocities. The result no longer depends on `coarse_step`, and the minimum over a cell is
  computed in closed form from the integer-shift inner products. A start that can reach
  neither a lower minimum nor one within the threshold of the flag is skipped, so the cost
  is unchanged where the lines are resolved (0.059 and 0.088 s per epoch of 39,680 pixels on
  the wall-clock fixture of `scripts/todcor_bench.py`, before and after). On that sweep,
  three quarters of whose epochs have the lines within 60 km/s, it is 8.4 ms per epoch
  against 6.2 ms, of which about 1 ms is the search for second minima.
  A component whose lowest chi-square inside `v_range` is at the end of the range is reported
  as not measured, as the documentation of `at_edge` states, in cases where a minimum inside
  the range had been reported: with disentangled templates held at light fractions other than
  the declared ones, two conjunction epochs of a test fixture change from 30 km/s off to not
  measured, and `docs/api/pipeline.md` quotes the new values.
- **Links from the notebook pages of the docs site.** A relative `.md` or `.ipynb` link in an
  executed notebook was published as written and led to a missing page on the site, although
  it resolved on GitHub. `scripts/mkdocs_notebook_links_hook.py` rewrites these links to the
  built page URLs and warns on a missing target, which fails a strict build.
- **`MAPResult.potential` docstring corrected (D65).** The docstring called it the negative
  log joint. It is numpyro's unconstrained-space potential, which also includes the
  log-Jacobian of every bounded site's transform, so `run_map` returns the mode in the
  unconstrained coordinates. Over the 72 archived benchmark fits that sample a bounded site,
  the difference from the constrained-space MAP on recovered orbits has a median of 0.007
  formal sigma and is at most 0.23, so `run_map` is unchanged.
- **`Template.from_labels` records the width the label template already has (D65).** It
  read `match.config["lsf_sigma_kms"]`, a key the config never has, so a `"matched"` template
  recorded `sigma_kms = 0` and TODCOR applied the instrument profile a second time. A
  `"native"` or `"epochs"` template drawn from a library at its own resolving power had that
  width without recording it, and TODCOR applied the whole instrument profile as well. It now
  records `c / (R 2 sqrt(2 ln 2))` from the match's library, as `Template.from_library` does,
  and for `"matched"` also the width the fit applied, which together make the declared
  instrument width. TODCOR then applies only the quadrature remainder. This changes the
  velocities measured against label templates. The pipeline correlates against the
  disentangled components and is not affected.
- Label templates drawn from a library at its own resolving power are no longer broadened
  twice in the epoch and matched comparisons. (D65)
- **A velocity is used wherever its own component was measured (D65).** `find_period` and
  `fit_rv_orbit` intersected their own finiteness test with `VelocityTable.good`, which
  requires every component to be finite and off the search edge. The search on the first
  component alone, the source for a companion the templates could not follow, therefore lost
  the primary epochs at which that companion was at the edge (one on a benchmark system with
  a 7% secondary, two on another). A velocity is now used where its own component has a
  finite velocity and error off its own search edge at an epoch that is not blended. The
  relative velocity still needs both. Nothing changes where every component is valid.
  `find_period` returns the epochs its series used under `used`. The semi-amplitude start is
  still half the range of a component's velocities, now of its own usable ones. In a joint
  fit a component with no more usable velocities than parameters of its own (one, or two with
  its own systemic velocity) is held (`RVOrbit.held`). Its semi-amplitude stays at 1e-3 km/s
  or the caller's `k` and its own systemic velocity at its start. Neither is fitted or
  counted, both have `nan` errors, and its velocities have no weight. `mass_ratio`,
  `minimum_masses` and `projected_semiaxes` return nothing for it. Left free, such a
  semi-amplitude reached 1.5e7 km/s on a benchmark table whose secondary the detection gate
  removed at every epoch, and the ranking excluded the true period as outside the ranges. A
  start of `sqrt(2)` times the weighted standard deviation was tried and rejected. It is 0.34
  to 0.51 of `K` at `e = 0.9` and moved the ranking on six tables whose components were all
  usable.
- **`fit_rv_orbit` and `RVOrbit.predict` no longer recompile at every call (D65).** The
  residuals and Jacobian were closures over each call's data, and `predict` evaluated the
  Kepler solver eagerly, which compiled its fixed-count Newton loop again at every call. The
  period search's candidate loop calls both once per starting period. Both are now
  module-level functions compiled once per configuration and array shape (`_objective`,
  `_predictor`), with results bit-identical to the base commit on the all-valid reference
  table. On the benchmark harness, three tables through six search configurations took 269 s
  and reached a peak working set of 5061 MB with the objective alone moved, and 26 s and
  446 MB with `predict` moved too. The full 33-table rerun of every configuration peaked at
  697 MB.
- **The velocity CSV has one edge flag per component (D65).** `velocities.csv` and
  `template_velocities.csv` add one `at_edge_<component>` column per component beside the
  merged `at_edge`, which the `.rv` files keep unchanged.
- **A period search can be reproduced from the written velocity table (D65).** `find_period`'s
  default grid was spaced evenly between `1/(2 T)` and `1/(2 dt_min)`, so a shift of 1e-6 d in
  the closest pair of epochs moved every upper frequency. On a Gaia-like table it moved the
  top of the grid by more than a step and changed the order of near-degenerate short-period
  peaks. The velocity tables gave the epoch time to six decimals, and the recorded peaks of
  five benchmark tables could be reproduced only by moving the shortest period by 0.5 to
  4e-6 d. The default grid is now anchored at its low end with a step of `1/(N T)`, `N`
  computed from the span rounded down to two significant figures, and the high end appended.
  Moving an epoch other than the first and last leaves every point below both high ends in
  place unless `N` changes. On a multi-year table (`N = 10`) it cannot, and below that it
  changes only at a rounding boundary. `VelocityTable.write` and the pipeline's CSV write the
  epoch times with every digit of a float64. An explicit `n_frequencies` still gives an
  evenly spaced grid. Over the 33 blind tables of the third run the new grid leaves the
  number of systems whose true period ranks first at 20. It reorders near-degenerate
  candidates elsewhere: one Gaia system from rank 39 to 11, one from 23 to 24, one from 3 to
  4, and field systems from 40 to 41 and from 2 to 6. The last takes that system's true
  period out of the top four that the decision by the disentangling compares, where the start
  nearest the true period now converges at chi-square 587 instead of 460. That decision has
  converted no miss into a hit on either population (D64).
- **The bootstrap's candidate fits follow the exchange rule of the later stage (D65).**
  `_orbit_over_candidates` re-assigned the components at every candidate, whereas the
  velocities measured after the disentangling are exchanged only where the light fractions are
  within a factor 3 (`_exchange_allowed`). The candidate fits now apply the same rule to the
  light fractions of the library table's own amplitudes and flag the skip. The winning orbits
  of two field systems at factors 7.1 and 3.25 had re-assigned 3 and 11 of their epochs. Over
  the 33 blind tables of the third run, the rule skips the exchange on 8 and no system loses
  its rank 1. Under it the true period of one Gaia system moves from rank 20 to 28, of
  another from 37 to 38, and of the field system with the 7% secondary from absent to 25.
- **The conjunction-phase grid contains the antipode of every trial (D64).**
  `Disentangler._scan_phase` placed 41 trials over one period. With an odd count the antipode
  of every trial fell midway between two others, and the grid could not choose between the
  two mirrors of a near-equal pair. The count is now 42, which is even and also finer. On one
  benchmark star the antipode the old grid could not sample was better by 672 nats. The later
  semi-amplitude scan found it and moved the conjunction half a period, which is the origin
  of the D63 initialisation failure.
- **A star whose files declare no wavelength medium no longer fails at the semi-amplitude
  start (D64).** Where a semi-amplitude is a range and a library is configured, the pipeline
  takes the starting values from a template table. That table is not requested, but it
  raised the undeclared-medium error when the files declared no air-or-vacuum scale, which
  failed the star and, among others, the shipped `albireo demo`. The stage is now skipped with
  a flag stating what was skipped and how to enable it, which is the module's policy for a
  stage that cannot run. The error is still raised where the user declared
  `period = "search"` or `light = "measure"`, which are stages that cannot proceed without the
  medium.
- **Three unsupported claims in `docs/math.md` section 5.2 corrected (D64).** The physicality
  floor was described as "available as an optional constraint", but nothing in the package
  imposes it. It is now described as a bound worth reporting beside a declared light. Measured
  over 66 components, it reaches a median 0.61 of the true fraction and never exceeds it. The
  section also documented a `light_ratio=` argument taking `Fixed(values)`, `Free(prior=...)`
  or `PerEpoch(...)`. None of those names exist: the D46 review of the `Disentangler`
  interface rejected that argument in favour of `light=` on the `Star`. The section now states
  what the two paths provide.

- **The marginal likelihood rejects an evaluation with a negative chi-square (D63).** One
  oracle-tier fit of the second Gaia benchmark diverged (traced in
  `internal/research/2026-09-09-gaia-rvs-benchmark/`). ML-II was raising a component's
  smoothness precision toward its interior optimum when a line search accepted a trial at
  tau of 2e19. There the assembled posterior precision has a Cholesky pivot of 5e9 against a
  data scale of 1e4, and the forward substitution loses every digit. The quadratic form
  exceeded the data term, and the negative chi-square was reported as a 216,000-nat
  improvement. The period then moved 228 prior sigma and the residual z-score rms ended at
  45. `marginal_loglikelihood` now returns minus infinity for a negative chi-square. The
  form is positive definite by Woodbury, so a negative value is an invalid evaluation. A
  valid value and its gradient are bit-identical to before, and a rejected point has a zero
  gradient. `MarginalOrbitModel` also has a `smoothness_bound` factor beside its AR(1) and
  LSF bounds, which rejects `log_tau - log_eta` above 30, the ratio at which the prior's own
  factorization is documented to round its pivot to zero (defaults start six hyperprior
  sigma inside it). The same fit now ends at z-score rms 0.97 with the period and both
  semi-amplitudes within 0.1 percent of the true values, the potential decreasing at every
  step. There the sign check alone suffices and the bound is never active. The AR(1) noise
  model is not the cause: at correlations of 0.0, 0.1 and 0.5 the same fit converged and
  only the trajectory differed.
- **The correlation stage no longer writes a velocity it did not measure (D63).** An
  archived oracle-tier star whose disentangling had diverged was written with fifteen rows of
  plausible velocities, all at one value. The label fit had put the primary's zero point on
  the bound of its frame-offset scan. Composed with that zero point, the shared search window
  built from the fitted Keplerian contained none of that component's true velocities. The
  coarse pass returned the top node of the range in every epoch. The fine pass moved its
  window out of the range four times and reported a shift five pixels beyond the last point
  at which the chi-square had been evaluated. The update of the window start was applied
  after the last evaluation and added to a position from the previous window. `todcor` now
  reports the position it evaluated, clamps the fine window inside the requested range, and
  flags `at_edge` when the fine minimum is still on the window boundary after the last
  attempt. For a component it could not measure it writes `nan` for the velocity and error
  and keeps every diagnostic of the point it evaluated. The summary counts such epochs as
  "at the search edge, not measured". `Fit.measure_velocities` builds one window per
  template, each offset by that template's zero point relative to the median, so every
  component is searched over the same interval of reported velocity. It raises an error
  naming a component whose zero point puts its window off its own fitted velocities, with the
  two remedies. Here that zero point was 247 km/s from the other component's, on a fit where
  both share one systemic velocity.
- **The pipeline stops at a diverged fit, rejects an unmeasured zero point, and marks a
  failed table (D63).** The same archived star had passed three checks it should have
  failed. `Analysis.z_rms_max` (default 10) now stops a star after the disentangling, before
  the label and velocity stages, with a flag and a recorded failure. Correct fits are near
  1, a fit at a wrong period on the blind route near 2 to 3, and the one divergence observed
  was at 45. The template table is already on disk. A label fit no longer sets the
  templates' zero points in three cases: it is better than neither null, its frame offset is
  within one trial step of its scan's bound, or its components' offsets differ by more than
  the velocity budget on a Keplerian fit (one systemic velocity by construction). The table
  then stays differential with one gamma per component, and `velocities.zero_points` records
  what was adopted or rejected and why. A table whose median R-squared is negative (the
  templates fit worse than no template) or with no usable epoch has
  `velocities.status = "failed"`, its orbit stage is skipped, and its `velocities.rv` begins
  with a `FAILED` line. The "weakly detected" check is unchanged. A declared velocity table
  (`velocities = "file"`) with a non-finite entry for a matched epoch raises an error naming
  the component and epoch, because the free fit has no site for an unmeasured epoch. Zero
  points that leave no search window containing every component (a label fit of a
  broad-lined contact pair put them 95 km/s apart) are dropped with a flag and the
  velocities measured as differential, instead of failing the star.
- **The velocity table no longer loses a component to the exchange step, to shrunk templates
  or to an unconstrained zero point (D63).** Three failures of the third run's tables were
  traced on the archived products with the fit's own templates. First, the exchange of two
  components by the orbit assumed similar spectra at similar light fractions. On a 95/5 pair
  it exchanged 19 of 80 epochs on noise draws of the faint component's velocity and moved
  the primary's semi-amplitude from 5 to 56 percent off. The exchange now runs only when
  the two fractions are within a factor 3 of each other, and the table as measured is kept
  beside the delivered one (`velocities_unexchanged.rv`) whenever an epoch was exchanged.
  Second, the correlation held the light at the declared fractions, on the argument that the
  disentangling recovers each component at that amplitude. Once ML-II has raised a
  component's smoothness precision by an order of magnitude, the recovered lines are
  shallower. A secondary lost a quarter of its depth as tau went from 400 to 2000, and the
  table lost that secondary, at -89 percent. A free amplitude gave -25. The amplitudes are
  therefore fitted freely when any smoothness precision moved more than a factor 10 from its
  start, with a flag stating that the light column is then a template scale and not a
  fraction. Third, a label fit that did not constrain a component's frame offset (posterior
  as wide as the prior, the component mostly noise) no longer sets that component's zero
  point. A secondary that kept 11 percent of its equivalent width had every velocity 46 km/s
  off. That component's velocities stay differential with their own systemic velocity, and
  the other's remain absolute.
- **The conjunction window is centred on the fit's starting conjunction (D63).** One field
  star failed twice at the optimizer's initialisation. The semi-amplitude scan had moved the
  conjunction half a period, because its phase grid contains the antipode that the 41-point
  phase scan cannot sample, which was 672 nats better. The second scan pass had exactly zero
  gain, so the final phase scan did not run. The one-period window was still centred on the
  phase scan's best trial, which put the start on the window's edge, where the
  unconstraining transform is infinite. The fit's window and the sampler's are now centred
  on the conjunction they start from.
- The pipeline's label and bootstrap stages sliced the library in its own wavelength scale
  before converting to the dataset's. On a vacuum dataset this lost about 2.3 A of coverage
  at each edge, and the label fit failed. The library is now converted first.
- The BOSZ 2024 citation is A&A 688, A197, not A171.

### Added

- **`albireo.pipeline` and the `albireo` command line: one command from a list of stars to
  spectra, labels, velocities and orbits (D58).** `albireo init` writes an annotated TOML,
  `albireo run config.toml --jobs 4` runs every star in it, and `albireo demo` runs the same
  pipeline offline on two simulated stars with known injected values. For each star the
  driver reads the epochs and disentangles them (`Disentangler`). It fits Teff / log g /
  [M/H] / *v* sin *i* to the components against a synthetic grid (`match_labels`), measures
  one velocity per component per epoch against those components (`todcor`), and fits the
  Keplerian to the table (`fit_rv_orbit`). It writes `summary.txt`, `result.json`, the
  velocity table as commented ASCII and CSV, the component spectra with their bands, the
  orbit, the labels, `fit.npz`, and six diagnostic figures. A batch adds `results.csv` (one
  row per star), `results.json`, `summary.txt` and `failures.txt`. New names:
  `PipelineConfig`, `StarConfig`, `ComponentConfig`, `Analysis`, `StarResult`, `PipelineRun`,
  `run_pipeline`, `run_star`, `load_config`, `config_from_dict`, `write_config_template`,
  `demo_config`; `plot_phase_scan`; `albireo.simulate.synthetic_library` and
  `library_component` (the toy grid the demo and the tests are built on);
  `albireo.io.read_raw_spectra` and `dataset_from_raw` (the two halves of `read_dataset`, so
  a caller can read the header's resolving power before building the epochs). A console
  script `albireo` (`[project.scripts]`) and `python -m albireo` are added, with no new
  dependencies: the configuration is TOML, read with the standard library.

  Three routes lead into the orbit: a period prior (the Keplerian is inferred from the
  spectra), `period = "search"` (library templates measure a first table, a periodogram finds
  the period, an orbit fitted to the table warm-starts the disentangling through
  `RVOrbit.to_theta()`), or a file of measured velocities (the free per-epoch table). Stars
  run in a spawn-based process pool, with a measured speed-up of 2.0× for four workers and
  2.5× for eight on a batch of eight simulated stars, sub-linear because one star already
  uses several cores. Each worker's XLA and BLAS threads are capped at `cpu_count // jobs` as
  a precaution (the cap made no measurable difference on that benchmark). A failed star is
  recorded and the batch continues. Every caveat a run records is a flag on the report: a
  noise model that does not describe the data, a skipped stage and why, a table whose
  semi-amplitudes disagree with the disentangling. The two rules of the stages are enforced
  unchanged: light fractions are declared, never defaulted, and the wavelength medium is
  declared before a synthetic grid is consulted.

  Components must be declared in order of decreasing mass, and the fit is started with
  K₁ < K₂. A symmetric semi-amplitude prior gives the conjunction scan two equally deep
  minima, the declared assignment and its mirror with the spectra exchanged and rescaled by
  the light ratio, and the first demo run converged to the mirror. The convention is stated
  in the template, and the label stage checks it (a fitted light fraction far from the
  declared one is flagged). `Disentangler`'s `_vector_spec` also dropped every entry's
  `start_at` when a semi-amplitude was declared per component, so every star started at its
  midpoint, which is the symmetric configuration. This is fixed, with a regression test.
  Docs: `docs/api/pipeline.md`, `docs/tutorials/pipeline.md`, `examples/13_pipeline.py`,
  `scripts/pipeline_bench.py`, `docs/benchmarks.md` ("The pipeline in worker processes").

- **`albireo.todcor`: epoch radial velocities for every component by N-dimensional
  correlation (D56).** The two-dimensional correlation of Zucker & Mazeh (1994) is
  generalized to any number of components and to weighted, masked, multi-instrument data by
  writing it as the weighted least-squares fit of shifted templates to the observed pixels.
  This is the model of `docs/math.md` §1.4 with the spectra given rather than marginalized.
  On a uniform grid with uniform weights it is TODCOR: the symmetric expression with the
  light ratio maximized out and the original fixed-ratio one both agree with a NumPy
  transcription to 1e-10 in the tests. New names: `Template` (from a flux array, a library at
  given labels, or a label match), `todcor`, `todcor_batch`, `todcor_surface`,
  `VelocityTable`, `TodcorBatch`, `TodcorSurface`, plus `plot_todcor_surface` and
  `plot_velocity_table`. No dependency is added.

  The shifted, LSF-convolved templates are projected onto each epoch's own pixels (data are
  never resampled, D4), so masks, chip gaps, cosmic rays, per-pixel weights and mixed
  samplings enter through the weights and change no formula. The sub-pixel minimum is
  computed rather than interpolated. The shift operator is linear in the template, so the
  chi-square is an exact quadratic inside each pixel cell, reconstructed from 3^N exact
  evaluations and minimized in closed form. The same linearity bounds the operator's
  pixel-locking ripple at ~0.1/σ_px² pixels, which sets the sampling rule (three pixels per
  LSF sigma) and the warning below two. Errors are the maximum-likelihood ones of Zucker
  (2003), the curvature rescaled by the reduced chi-square, beside the version without the
  rescaling. The covariance's off-diagonal flags blended epochs, a per-component Δχ²
  indicates whether the epoch detects each star, and a minimum at the search edge is
  flagged. Light fractions default to `"global"` (free per epoch, then held at the weighted
  median over well-detected unblended epochs), with `"free"`, fixed fractions, and the
  classic free-scale form available.

  Every table states its zero point. A synthetic template is absolute. The rest frame of a
  disentangled component is not identified (§5.3), and the velocities measured against it are
  reported as differential.

- **`albireo.rvorbit`: orbits from velocity tables (D57), connected to the disentangling
  through the `Disentangler` interface.** `fit_rv_orbit` fits the Keplerian by weighted least
  squares with the JAX Jacobian, using the same Kepler solver and angle conventions as the
  joint model. It fits one systemic velocity per component whenever a component is
  differential (a shared γ across two zero points is absorbed into both K's, which a test
  constructs and checks). `find_period` runs a Lomb-Scargle search on the difference of the
  first two components and returns the aliases. `RVOrbit.to_theta()` returns the elements as
  a disentangling warm start. `Fit.templates()` converts a fit's stellar components into
  templates (upsampled to three pixels per LSF sigma, intrinsic, zero point declared
  unknown), and `Fit.measure_velocities()` measures the epochs against them with the declared
  fractions and the declared LSF per instrument. Docs: `docs/math.md` §10,
  `docs/api/todcor.md`, `docs/api/rvorbit.md`, `docs/tutorials/todcor.md`,
  `examples/12_todcor.py`, `scripts/todcor_bench.py`, `docs/benchmarks.md` ("Epoch
  velocities by N-dimensional correlation").

- **Validation of the label mode on observed spectra of AI Phoenicis, and a resulting
  correction (D55).** `scripts/download_aiphe.py` fetches the 36 archival HARPS spectra, and
  `scripts/aiphe_labels_bench.py` scores a label fit against them.
  `docs/tutorials/aiphe-labels.ipynb` is that run, executed, for reading without the 840 MB
  download. AI Phe was chosen because every quantity the mode produces has an independent
  published value, including a photometrically measured radius ratio that is not given to
  the fit. The primary is recovered at +0.52% in Teff, inside the documented 2–3% target. The
  secondary, at +4.33%, is outside it and is recorded as a miss.

  `LabelMatch.radius_ratio` is new, because on an eclipsing system the shared dilution scalar
  is a measurement that can be compared with an external value.

- **`match_labels(compare=...)` now defaults to `"native"`, not `"matched"` (D55).** Convolving
  both sides with the LSF correlates the residuals over the kernel width while the likelihood
  stays diagonal, so χ² is over-counted by `1/Σk²` (predicted 4.91 on this dataset, measured
  4.26). *v* sin *i* absorbs the mis-specification, and the χ² does not show it. On AI Phe
  `matched` put both components at the floor of their *v* sin *i* prior, where `native`
  returns a physical 2.2 km/s. `matched` remains available and is the right choice only
  together with a residual-covariance model. The closed-loop test could not detect this,
  because its rows pass through neither an LSF nor a disentangling.

- **`fetch_library`: named synthetic grids, downloaded and cached (D52).** The label mode
  could fit any library the user constructed but provided no way to obtain one. Three named
  grids are now registered: `bosz2024-fgk-r20000` (BOSZ 2024 MARCS, Teff 4000–7000 K in 250 K
  steps, log g 3–5, [M/H] −1→+0.5; 455 nodes over 4000–7000 Å), `bosz2024-fgk-rvs` (the same
  nodes in the Gaia RVS window), and `pollux-ob-smc24` (POLLUX CMFGEN, SMC metallicity). New
  names: `fetch_library`, `library_names`, `library_info`, `clear_library_cache`,
  `ingest_bosz`, `ingest_pollux`, `save_library`, `load_library`. Again no dependency is
  added: both grids are plain ASCII, so astropy is not needed.

  BOSZ is built automatically because its URLs on MAST are deterministic. The shards are
  downloaded in parallel, the raw files are kept so another band can be cut without
  downloading again, and the result is sliced to the registered band. POLLUX serves its
  collections through a form that posts to `/download/`, so `ingest_pollux` explains the
  manual step and stops. No parser is shipped, because the file format has not been
  inspected.

  Three details of the archive were checked against it, and two differ from what a careful
  reading of the documentation gives. Teff is not zero-padded in a BOSZ filename (`t6000`,
  not `t06000`), and the atmosphere code changes across the grid: MARCS spherical below
  log g 3.5, plane-parallel at and above it, and ATLAS9 above 8000 K. Both are asserted by
  tests. The third is the medium. A build measures it with `line_core_medium`, which on the
  real grid returns air at a ratio of 256 to 1, and raises an error if the result disagrees
  with the registry.

  A cached build is verified on every load against a digest taken over the arrays rather
  than the file, so the digest is unchanged by a save/load round trip and reproducible
  across machines. The build path reads back what it wrote, so a warm cache and a cold one
  return bit-identical arrays. Otherwise they would differ in the last digits according to
  whether the fluxes had yet been converted to float32.

- **`albireo.match` and `albireo.library`: stellar labels for template selection (D52, D53).**
  A new optional mode fits Teff, log g, [M/H] and *v* sin *i* to disentangled component
  spectra against published synthetic grids, so a component can be rendered as a template
  for measuring epoch radial velocities elsewhere. New names: `SpectralLibrary`,
  `library_interpolator`, `crossval_library`, `line_core_medium`, `BoxInterpolator`,
  `SimplexInterpolator`, `match_labels`, `refit_draws`, `LabelMatch`, `StarLabels`,
  `RadiusRatio`, `ScalarDilution`, `FixedDilution`, plus `Fit.match_labels(...)` on the
  `Disentangler` interface and `rotational_kernel` / `rotational_kernel_traced` /
  `rotational_radius_for` in `albireo.operators`. No dependency is added.

  The scope is narrow by design, and the non-goal in `internal/roadmap.md` is amended
  explicitly. The mode synthesizes no spectrum, includes no line list, solves no radiative
  transfer and fits no abundances. `albireo.handoff` remains the route to GSSP, iSpec,
  Korg.jl and PySME. The mode covers the first half of the analysis: choosing the right
  template, fixing the per-component velocity zero point, and checking an assumed flux ratio.

  Dilution is fitted jointly, through one shared radius ratio with wavelength-dependent
  light fractions written as a softmax over the grids' own continua, so they sum to one at
  every pixel by construction (GSSP's `gssp_binary` parameterization). A wrong assumed light
  ratio is then recovered as dilution and does not bias the temperature, and the
  spectroscopic light ratio becomes a result. The nuisance is additive, because the `k = 0`
  null space of `docs/math.md` §5.1 is confined to the continuum, where a multiplicative
  polynomial is identically zero. Its zeroth term is the unconstrained zero point, fitted
  and reported. Uncertainties are quoted twice, as the Laplace curvature and the spread from
  refitting joint posterior draws, because formal errors on correlated residuals are too
  small by a factor of five to ten. `summary()` prints both with their ratio.

  Interpolation is in flux, never in model atmospheres (0.031% for a cubic against 0.19% for
  atmospheres on BOSZ's own spacing). It uses Catmull-Rom on a complete axis product and
  barycentric interpolation over a Delaunay triangulation where the grid's corners are
  missing for physical reasons. Both reproduce a node bit-for-bit. Whether a learned emulator
  would be more accurate on a given grid has to be measured, which `crossval_library` does.

  `SpectralLibrary.medium` is required and has no default. Air and vacuum differ by ~83 km/s,
  and the upstream documentation is not a reliable source: BOSZ 2017 was vacuum throughout
  and BOSZ 2024 is air above 200 nm, under the same name. `line_core_medium` measures the
  convention from the spectra.

  Docs: `docs/math.md` §9 (the forward model, an extension of the §5.4 summary of
  degeneracies, the treatment of uncertainties, and the accuracy target with citations),
  `docs/api/library.md`, `docs/api/match.md`, `docs/tutorials/labels.md`, and
  `examples/11_labels.py`, an offline closed-loop test that gives the fit wrong light
  fractions and asserts they are recovered as dilution.

- **`docs/tutorials/showcase.ipynb`, an executed notebook showing every main output** on the
  packaged example: `explain()`, the fit summary, the component spectra with their
  uncertainty band, the residual diagnostics, the NUTS posterior (RV-curve draws and a corner
  plot), spectra drawn from the joint posterior, and a sensitivity forecast with six planned
  epochs against the twelve existing ones. It is rendered into the docs site by
  `mkdocs-jupyter`, which had been a declared docs dependency since the D39 block but had
  never been configured. With `execute: false` the site shows the committed outputs, and the
  docs build stays cheap and offline. `scripts/build_showcase_notebook.py` regenerates it (a
  release-time step, ~10 minutes of NUTS), strips kernel-environment noise from the outputs,
  and palette-quantizes the figures (884 → 373 KiB, under the 500 kB pre-commit file-size
  limit).
- **A feature-level comparison with the shift-and-add repository** in
  [`docs/benchmarks.md`](docs/benchmarks.md) ("Feature comparison with the established
  shift-and-add repository"). `TomerShenar/Disentangling_Shift_And_Add` is examined as
  software, since the three-way table already compares the algorithms. The comparison covers
  the orbit treatment (a χ² grid over semi-amplitudes against joint inference), uncertainty
  (χ² contours on K and nothing on the spectra, against posteriors on both), SB3 support,
  masking (part of the published method, so not claimed as an albireo advantage), and
  distribution (unlicensed research scripts against a BSD-3 package). It was written from the
  repository's README and GitHub API metadata only, without opening the source, so
  `scripts/shift_and_add.py` remains a clean-room implementation.

### Fixed

- **`docs/quickstart.md` overlaid the injected truth on the wrong wavelength grid.** A
  simulation's truth is stored on the grid it was generated on. The model is solved on a
  grid that is widened by the velocity budget and the LSF radius and takes its sampling from
  the data. On the packaged example those are 663 and 1074 pixels, so the quickstart's final
  plotting call raised an error inside matplotlib. The page now resamples first, as
  `scripts/build_showcase_notebook.py` already did. `plot_spectra` now validates `truth`
  against the grid as it already validated the mean, so the error names the cause and gives
  the one-line fix instead of reporting a shape mismatch. With two grids of equal length the
  old code would have plotted the truth against the wrong wavelengths without an error.

- `example_info("sb2_sim")` described the packaged example as a "circular SB2". It is
  eccentric by design, e = 0.15, so that the first example a new user runs does not start at
  the `(sqrt(e) cos w, sqrt(e) sin w)` singularity. A comment in the generator script states
  this, and the registry description contradicted it. The description now states e = 0.15.

### Changed

- **Gradient evaluation is ~2x faster, with bit-identical results.** Two exact changes were
  made in `albireo.assembly` after re-profiling. D28's recorded attribution ("92% comb
  probing") had been stale since D28 removed probing from the hot path. The measured split
  is 82% of a gradient in the assembly, whose backward pass cost 3.3x its forward pass.
  1. `_band_accumulate` is a `custom_vjp` for the per-epoch band update. The forward is
     `band + place(f)`, the identity in `band`, but reverse mode transposes the
     `dynamic_update_slice` and the `dynamic_slice` separately and reconstructs that identity
     from three passes over the whole band tensor, once per component pair per epoch. This is
     313 GB of memory traffic to reproduce an input at the benchmark ladder's first row. The
     closed form (`band_bar = out_bar`, `f_bar = ds(out_bar, idx)`) avoids these passes.
  2. The second kernel application in `G = K^T H K` translates columns only, since unlike
     the first it has no row shift, so it is one contraction against a static banded matrix
     instead of `2r+1` read-modify-write passes over the widest image in the assembly. That
     stage is 18x faster with no extra memory. Contracting both applications at once would
     need a 1.9 GB neighbourhood stack, the intermediate that D29 removed.

  Measured at 31,734 model px, SB2, 50 epochs, p = 513: evaluation 2.97 → 2.20 s, gradient
  10.23 → 5.19 s. The log-likelihood and its gradient are bit-identical before and after
  (compared as IEEE-754 hex) for stationary, AR(1) and wavelength-dependent-LSF problems.
  The Hessian changes by 4e-13 relative. Four other candidates were measured and rejected: a
  blocked Cholesky, j-factoring the T-sandwich, `remat=False`, and the custom-VJP
  band-to-block packing named in D28's own record. See
  [`docs/benchmarks.md`](docs/benchmarks.md) ("Second speedup pass", D49) for the numbers,
  including why XLA's fp64 `cholesky` at n = 513, running at 13 GFLOP/s against `matmul`'s
  249, is not fixable by blocking.

  The cost is that albireo no longer has a forward-mode path through the marginal
  likelihood, because `custom_vjp` rejects `jax.jvp`. `forecast._effective_parameters` was
  the package's only forward-mode site (D47 obtains `p_eff` from one directional derivative
  of `log det` in the noise scale). Both `t` and the log-determinant are scalars, so it now
  uses `jax.grad`, which returns the bit-identical number in 0.532 s instead of 0.283 s once
  per forecast, against 1.8x on a gradient run ~2,600 times per posterior. D28 had already
  removed forward mode one stage later, at `_solve_stage`, and second derivatives remain
  available through reverse-over-reverse.

- **The three-way comparison was re-run on one machine, and `scripts/fd3_bench.py` now
  times shift-and-add in a fresh process.** Under the old convention the timing depended on
  the heap state. Timed in-process after the XLA solve (the convention behind both previously
  recorded timings), the identical call is 40–80% slower. XLA's allocations leave the Windows
  CRT heap serving shift-and-add's ~35 KB temporaries through microsecond free-list
  traversals, with allocating ufuncs ~4× slower and their `out=` equivalents unchanged. The
  re-run reproduced all twelve recorded RMS values exactly and re-measured the timings under
  one protocol on a recorded software stack: shift-and-add 0.026 s, albireo 0.059 s, fd3
  0.064 s single-threaded (0.104 s as shipped, with its OpenBLAS running 32 threads). See
  [`docs/benchmarks.md`](docs/benchmarks.md) ("Re-run of the three-code comparison on one
  machine", D50).

### Fixed

- **A detector gap is no longer weighted like data.** `albireo.mask_flux_gaps` zero-weights
  contiguous runs of non-positive flux and warns with the wavelength range. `to_epoch` calls
  it before the spike clip, because a flat run of zeros has no local scatter for a running
  median to detect.
  The defect appeared on observed HARPS spectra of AI Phoenicis, where the two CCDs leave
  32.9 Å of exact zeros at 5304.67–5337.61 Å. Nothing marked them: the pixels are finite,
  there is no quality column, and because HARPS provides no error array the inverse variance
  was estimated from the local scatter, which is small across a flat run of zeros. They had
  median ivar 6398 against 6231 for real pixels, and an analysis window that was 33% detector
  gap disentangled to component spectra with negative flux.
  The rule applies to runs, not to individual non-positive pixels. `RawSpectrum.bad_pixels`
  correctly does not treat zero flux as missing, because one zero can be a saturated core or
  a clipped cosmic ray. Eight consecutive zeros cannot. The defect has the form of D45's
  (zero errors read as infinite precision), one level up, and the same rule applies: the
  reader does not interpret an ambiguous value.

### Added

- **`albireo.handoff`: input files for the atmosphere codes, and posterior draws that
  propagate the uncertainty.** `write_gssp`, `write_ispec` and `export_draws`, with
  [a tutorial](docs/tutorials/downstream.md) and `examples/10_downstream.py`.
  Each format has a requirement whose violation produces no error. iSpec does no unit
  conversion on its text path. Its whole internal scale, atomic line lists included, is
  nanometres, so an ångström value is a factor of ten outside every model grid and is still
  fitted. GSSP infers its synthetic step from the input file ("the step width in wavelength
  that will be used for the calculation of synthetic spectra is computed from the
  observations"), so a log-wavelength grid must be resampled onto an equidistant one. Both
  are regression-tested.
  GSSP has no per-pixel error column, and its configuration has no error path, no S/N entry
  and no weighting entry, so the posterior band cannot be propagated to an effective
  temperature through the file. That requires fitting *N* spectra, which `export_draws`
  writes. `draw_spectra` returns `d_hat + L^-T z` on the vector stacked over all components,
  so draws are correlated across wavelength and across the two stars, and draw *i* of
  component A is the same posterior sample as draw *i* of component B.
  This joint sampling is the reason for the feature. Compared with the established
  procedure of independent per-pixel noise at the band's amplitude (Kiran et al. 2016,
  §3.5), the joint draws give an equivalent-width spread 1.80× and 3.38× larger on the
  packaged example's two components. White noise understates the spread of any integrated
  quantity, and every atmospheric parameter is one. The two components' equivalent widths
  are correlated at −0.992 across draws, against −0.052 under independent noise. This is
  the *k* = 0 exchange mode of D47 appearing in a derived quantity, so the difference
  between the two stars is far better determined than either alone, and independent error
  bars misstate both. See `internal/roadmap.md` Tier 2 item 8 and `docs/api/handoff.md`.

- **`albireo.sensitivity_forecast`: forecasts for planned observations**, for example
  whether twelve more epochs at given phases would separate the two stars.
  `albireo.plan_epochs(template, bjd=...)` builds the planned epochs,
  `sensitivity_forecast(grid, design, orbit=..., baseline=...)` returns what they would add,
  and `albireo.plot_forecast` plots it. This works because the posterior covariance of the
  component spectra, `(Lambda_p + A^T W A)^-1`, contains no flux. Fluxes enter the marginal
  likelihood only through terms that change the posterior mean and the evidence, not the
  covariance. This holds by construction: the precision is assembled directly and the
  right-hand side is never formed. A regression test replaces every flux with noise a
  hundred times the continuum and requires a bit-identical forecast.
  Three exact summaries are returned, each quoted against the same quantity under the prior
  alone, so a design that adds no information is identified. The first is the pointwise
  band. The second is the set of worst-determined modes of the covariance (the spectral
  patterns the design cannot determine), by subspace iteration on the banded factor. The
  third is `p_eff`, the spectral degrees of freedom the data would constrain, from one
  directional derivative of `log det` in the noise scale rather than a stochastic trace
  estimator. Whole designs are ranked by the expected information gain,
  `0.5 (logdet Lambda_t - logdet Lambda_p)`.
  The modes are taken over the pixels the design weights, because a model grid is wider than
  its data. Its margin pixels are constrained by the prior alone and would otherwise be the
  worst-determined direction of every real problem.
  The orbit is not forecast. The Fisher information for a velocity depends on the derivative
  of the component spectrum, so an error bar on `K_2` needs the line depths, which have not
  yet been measured.
  One measured result corrects the interpretation in `docs/math.md` §5.1: the RMS
  differential velocity is the small-*k* expansion, not the objective. A cadence aliased to
  the period maximizes the RMS and is the worst of three plans. Twelve nights at *P*/2 keep
  the RMS at 117.8 km/s, with a blind fraction of 58% of the scale range and a gain of 243
  nats. The same twelve spread over phase lower the RMS to 99.3 km/s and the blind fraction
  to 33%, and gain 375 nats (`examples/08_forecast.py`). See `internal/design.md` D47,
  `docs/math.md` §5.5 and `docs/api/forecast.md`.
- **`Disentangler(velocities=...)`: measured velocities declared in place of an orbit.**
  Exactly one of `orbit=` and `velocities=` is now required. With `velocities=` (an
  `(n_stellar, n_epochs)` km/s table from cross-correlation, shift-and-add, or line splitting
  measured manually) no orbital sites are sampled, and `fit()` returns the free per-epoch RV
  table.
  This removes a circular dependency in the `Disentangler` interface. The table needs a warm
  start (a cold one is 122,000 nats worse, D42), and the only one available was
  `Fit.free_velocities()`, which needs a Keplerian fit and therefore a period. For an
  unsolved system the period comes from the table.
  The declared velocities are a starting point rather than a constraint. The per-component
  zero point stays unidentified, so a systemic offset changes neither the result nor the
  solver's bandwidth, and the velocity budget is derived from the centred table and itemized
  in `explain()`. The mode's one failure case is checked: a declaration whose components
  never separate raises an error, and one that never separates them by more than the LSF
  width warns. `scan()` and `detection_limit()` raise an error without an orbit.
  Warm-started from velocities with 3 km/s of scatter and a 150 km/s systemic offset, the
  table is recovered to 0.096 / 0.070 km/s, the same as D42's Keplerian-warm-started
  0.098 / 0.066. See `internal/design.md` D48.
- **A tutorial that takes a BLOeM SB2 from a survey identifier to disentangled spectra**
  (`docs/tutorials/bloem-sb2.md`), the second item D45 left open. It covers the order of
  steps the survey requires, which no other tutorial needs. With no published period a
  Keplerian fit has no starting point, so the free RV table is fitted first and is the input
  to the periodogram. The work also corrected an error in `examples/06_bloem.py`. Its window
  was documented as "between Hδ and Hγ without either core", but 4000–4300 Å contains Hδ at
  4101.7, and `nebular_windows` places a ±300 km/s window at 4099.7–4107.9 inside it. The
  script's stated reason for not modelling the nebula was therefore false. The window is now
  4120–4300 Å, which contains no nebular line.
- **A worked example for the free per-epoch RV table** (`examples/09_rv_table.py`), the one
  item D42 left open. It demonstrates the two counter-intuitive properties of the mode.
  Shifting one star's velocities by 50 km/s does not change the log-likelihood. The change
  is exactly 0 nats for the relativistic shift against 8.7e-6 for the ordinary one, which is
  its first-order approximation and the reason the centering is done in pixel space. The raw
  Laplace error bars, printed beside the projected ones, are 37.947 km/s on every entry,
  which is `120/√10` and set by the prior, against a measured 0.056–0.065. The example also
  runs the mode's failure case: a cold start converges 122,000 nats worse than the warm one.
- **`albireo.Disentangler`, a declarative front end**, marked experimental because its
  vocabulary is expensive to change once users depend on it. The user declares the system
  (`Star(name, light=...)`, `Telluric()`, `Nebular()`, `Orbit(period=..., k=...)`,
  `LSF.from_resolution(R)`) and it assembles the low-level fit. The packaged example takes
  twelve lines against fifty-nine and recovers the same result.
  `dis.explain()` prints every derivation and `dis.expert()` returns the exact
  `(model, priors, init)` triple, so the low-level API stays the supported interface and
  moving to it takes three lines.
  Four quantities are derived: the solver's velocity budget, the grid margin, the conjunction
  phase and the smoothness hyperparameters. The budget comes from the support of the `k`
  priors, since it must bound what the prior allows rather than the fitted value. The phase
  is found by a scan, because the likelihood is sharply multimodal in phase. The
  hyperparameters are fitted by empirical Bayes and reported per component, with a flag on
  any that did not move from its start. A fifth is structural: a specification such as
  `Between(5.5, 6.5)` holds both its prior and its starting value, so `priors` and `init`
  cannot diverge.
  It does not derive five things for which a default would be a scientific claim: light
  fractions (required per star, must sum to 1, and repeated in an `Assumed, not measured`
  block on every summary), a period search, an undeclared air/vacuum scale when a nebular
  or telluric component is declared (an 83 km/s difference), a velocity budget smaller than
  the priors allow, and the `e = 0` singularity. There, a free eccentricity never starts at
  the origin, and `ecc=Fixed(0.0)` is exact because those sites are not sampled.
  Jitter, AR(1), inferred light fractions and inferred LSF widths are excluded from v1 by
  decision. Also absent, because they could not be delivered reliably, are hierarchical
  triples (`Orbit(outer=...)`), Gauss-Hermite `h3` (it enters the kernel through
  `build_problem`, not through the model the `Disentangler` interface builds), and a lower
  bound on eccentricity (an annulus in the sampled parameterization, not a box). Each raises
  an error rather than being approximated. See `internal/design.md` D46 and
  `docs/api/facade.md`.
- **BLOeM targets are resolved by name**: `albireo.resolve_bloem("1-002")`,
  `albireo.bloem_catalogue(binary_class="SB2")` (the 59 published double-lined systems),
  and `albireo.bloem_spectra(star)` for that star's epochs, ready for `download`. The
  archive does not use the survey's names. BLOeM spectra are stored under
  `obs_collection='GIRAFFE'` with `target_name` set to the Gaia DR3 source id, so the
  cross-match is fetched from VizieR, which uses the same TAP dialect and so needs no new
  dependency.
  Gaia ids are kept as strings because 809 of the 929 are altered by a float64 round trip.
  The default is survey programme `112.25R7`. The same 929 stars are also observed by
  `115.28A9` at *R* = 17000 and 23000 in two other windows, and pooling those with LR02
  under one line-spread function would be wrong. See `internal/design.md` D45.
- **The FITS reader identifies columns by IVOA utype (`TUTYPn`), not by name**, so every
  ESO collection is read with the correct column, unit and wavelength scale. Names remain a
  last-resort fallback for non-ESO files. UCDs would be unsafe as the key, because UVES
  gives its sky-background column the same UCD that HARPS gives its flux column.
  `RawSpectrum` gained `quality`, `specsys`, `v_bary_source`, `err_source`, `columns` and
  `bad_pixels`, so what the reader chose, and why, can be inspected.
- **Quality columns and zero uncertainties now mask pixels**: a flagged pixel, a
  non-finite flux, or a non-positive error gets `ivar = 0` rather than full weight. In
  these pipelines a zero error marks a pixel with no data, not a measurement of infinite
  precision. Flagged pixels are also excluded from the continuum fit. A flag column whose
  convention cannot be determined is ignored. One in which zero never appears does not use
  zero for good pixels: UVES_SQUAD's `STATUS` takes the values `{-5, 1}`, and read with zero
  as good it rejects every pixel of all 467 products in that collection. Columns named only
  `MASK`/`FLAG` are not read, since those names have no agreed polarity. Ignoring a mask is
  recoverable, whereas inverting one keeps exactly the pixels the file rejected.
- `read_dataset(medium=...)`, matching the existing `frame=` override, and an error when
  the files disagree about air vs vacuum.
- **`albireo.archive`**, an ESO Science Archive client: `spectra_query` builds the
  ADQL, `query` runs it, and `download` fetches resumably with a manifest. One query language
  covers FEROS, HARPS, UVES, X-shooter, GIRAFFE and ESPRESSO. It uses only the standard
  library, so finding data adds no dependency. `scripts/download_hr6819.py` is now a thin
  wrapper over it.
  Two checks cover failures the archive does not report. A query that reaches `MAXREC`
  raises an error, because ESO's JSON has no overflow marker and a truncated result is
  indistinguishable from a complete one. A download whose byte count disagrees with
  `Content-Length` is rejected rather than left on disk as if complete.
- **Air vs vacuum is now a declared, validated property**: `EpochData(medium=...)`
  accepts `"air"`, `"vacuum"` or `None` (undeclared, the default and the value of every
  epoch built before this field existed), and `Dataset` rejects a mixture. The offset is a
  nearly constant 83 km/s across the optical, the same order as the semi-amplitudes albireo
  measures, and it does not average out. Mixing declared with undeclared epochs also raises
  an error, because an undeclared medium cannot be checked against a declared one.
- `albireo.air_to_vacuum` / `albireo.vacuum_to_air`, the IAU-adopted Edlen (1966) /
  Birch & Downs (1994) refractivity, evaluated at the vacuum wavenumber so that converted
  line lists agree with published air values. The round trip closes to float64.
- `LogGrid` gained no new state. The conversions are free functions, because the wavelength
  scale of a spectrum is a property of the observation, not of the model grid.
- **A free per-epoch radial-velocity table**: theta site `velocity`
  `(n_stellar, n_epochs)`, which replaces the Keplerian rather than supplementing it
  (mixing the two raises an error). `albireo.relative_velocities` returns the identified
  table, `relative_velocity_errors` its per-epoch error bars, and `keplerian_residuals` the
  model check the mode exists for: free velocities are fitted and then tested against a
  Keplerian. The numpyro model records `velocity_rel` as a deterministic.
  Warm-started from a Keplerian 30% wrong in both semi-amplitudes, the per-epoch RVs are
  recovered to 0.098 / 0.066 km/s, 1/60th of a model pixel, and the Wilson mass ratio to
  0.4%. The mode needs a warm start, as its documentation states. See
  `internal/design.md` D42.
- `albireo.forward.with_shifts`, the pixel-space core of `with_velocities`, which is now
  a wrapper over it. The model's shift composition is exact in pixel shifts, so shifts must
  be added or centered in pixel space.
- `LogGrid.pixels_to_velocity`, the exact inverse of `velocity_to_pixels`.
- **`albireo.calibrate`**: `detection_limit` calibrates the peak of the K₂ scan with an
  empirical null distribution from companion-free trials, a completeness curve from a ladder
  of injected light fractions, and a statement that summarizes them
  (`DetectionLimit.summary()`). `false_alarm_probability` never reports below
  `1 / (n_null + 1)`, and the threshold is defined through it, so the realized false-alarm
  rate over the null trials cannot exceed the nominal one. An interpolating sample quantile
  errs in the other direction. Trials are resimulated through the observed data's own
  operators, so 450 full scans (9,450 marginal solves) take 53 s.
- **`MarginalOrbitModel.log_likelihood_sweep`**: evaluates a grid of trial θ values as one
  batched `lax.map` instead of a Python loop with a device synchronization per point. It ran
  2.0-2.8x faster across problems from 201 to 2,652 model pixels and agreed with the loop to
  1e-12 relative or better. `k2_scan` uses it.
- **`k2_scan(k1_sigma=, k1_nodes=)`**: marginalizes K₁ over a Gaussian prior with a
  Gauss-Hermite rule, applied to the companion and no-companion models so `D` stays a
  ratio of two marginal likelihoods. `K2ScanResult` gains the `(n_k1, n_k2)` surface,
  the quadrature, and `k1_peak`. `k1_sigma=None` is the previous behavior. This corrects
  the failure mode the literature reports. A K₁ 10% high lowered the correlation of the
  recovered companion's line pattern with the injected one from 0.96 to 0.49 while tripling
  `D`, and marginalizing restored the correlation to 0.93. See `internal/design.md` D41.
- **`albireo.forward.with_data` and `albireo.simulate.resimulate`**: the first replaces a
  problem's data term, and the second redraws it from the problem's own forward model.
  Together they form a parametric bootstrap that reuses the rebin operators, pair tables,
  masks and weights, so the calibration costs scan time rather than build time.
- `albireo.plot_detection_limit`: the null distribution with its calibrated threshold
  beside the completeness curve with its limit. An observed peak beyond the histogram's
  range is annotated rather than drawn, since a real companion's `D` can be orders of
  magnitude above the entire null distribution.
- `examples/05_detection_limit.py`: calibrate, detect, and compare the peak with the
  null distribution, with the two-panel figure. Runs in CI.
- **A nebular component** (`build_problem(nebular=True)`, `with_nebular_amplitudes`, θ site
  `log_nebular_amp`): a component at rest in the barycentric frame with a free per-epoch
  amplitude, for the emission lines of the H II region around a massive star. Nebular flux
  is added to the stellar continuum, not taken from it, so the amplitude is outside the
  light-fraction simplex. The amplitude scale is fixed by centering the log-amplitudes
  (`inference.nebular_amplitudes`), and `nebular_v_kms` is a placement convention, not a
  measurement. In the closed-loop test, an unmodelled nebular line leaves the H-beta core
  26% too shallow and the equivalent width 11.5% too small, against 0.14% with the
  component. The orbit is affected more than the spectra. A joint fit without the component
  returns K_2 59% low and drives the eccentricity of a circular orbit to the solver's clip.
  See `internal/design.md` D40.
- **Per-pixel prior strengths**: `SmoothnessPrior(tau_profile=..., eta_profile=...)`, with
  the inferred scalars kept separate so the ML-II fit is unchanged. `albireo.window_profile`,
  `albireo.nebular_windows` and `albireo.NEBULAR_LINES` build the profile that confines a
  nebular component to the lines it can have. Uniform profiles are bit-identical to
  the previous prior.
- `albireo.synthetic_nebular_spectrum` and `simulate_dataset(nebular=, nebular_amplitudes=,
  nebular_v_kms=)`, so the closed-loop tests inject the nebular component through the same
  operator stack as the others. `SimulationTruth` records what was injected.
- `k2_scan(nebular=...)`. A faint-companion scan is a matched filter for a stationary
  residual, and an unmodelled nebular line leaves such a residual.
- **`albireo.results`**: persisting and exporting fits. `save_fit` / `load_fit` round-trip
  `MAPResult`, `K2ScanResult` and `MarginalResult` through `.npz` with a JSON header.
  `to_inference_data` converts a NUTS run for arviz. `write_ascii` writes the disentangled
  spectra with no optional dependency.
- **`albireo.io.write_spectra`**: the disentangled spectra and their uncertainty band as
  FITS or ECSV, with the light fractions and prior hyperparameters recorded in the header
  (the recovered line depths are interpretable only together with them).
- **`albireo.plotting`**: `plot_rv_curve`, `plot_spectra`, `plot_detection`,
  `plot_residual_zscores`, `plot_phase_fold`, `plot_lsf`, `plot_light_fractions`,
  `plot_corner`. The first three were previously defined inside `examples/`, which now
  call the module. It needs the new `plots` extra (matplotlib, arviz), imported lazily as
  `albireo.io` imports astropy.
- **`albireo.examples`**: `load_example`, `example_info`, `example_names`,
  `clear_example_cache`. A simulated SB2 is included in the wheel, so the quickstart runs
  offline, in CI, and in a fresh notebook with no download and no astropy. Larger examples
  download to a platform cache directory and are checksum-verified.
- `examples/00_quickstart.py` and `docs/quickstart.md`: load, fit, plot, export in about
  twenty seconds. Runs in CI.
- `data_residual_zscores(..., per_epoch=True)` returns one array per epoch. The lag-1
  autocorrelation diagnostic needs this, because it is defined only within a single
  exposure.
- `internal/roadmap.md`: the development plan, its order, and the non-goals, with the
  evidence from the software ecosystem behind the ordering.
- Rendered API reference (mkdocstrings) and a GitHub Pages deployment workflow. The
  `mkdocstrings` and `mkdocs-jupyter` dependencies were declared but had never been
  configured: `mkdocs.yml` had no `plugins:` block, so neither had any effect.
- `py.typed`, so downstream type-checkers use the annotations the package already had.
- `tests/conftest.py` with `slow` / `network` / `gpu` markers and matching `--no-slow`,
  `--no-network`, `--no-gpu` opt-outs. A bare `pytest` still runs every test. CI's fast
  matrix deselects the acceptance tests (14 min → 6 min), and a separate job runs them with
  coverage.
- A `bare-install` CI job that installs with no extras and checks that `import albireo`
  works, so the optional-dependency guards are tested.
- `CHANGELOG.md`, `docs/citing.md`, `internal/releasing.md`, `codemeta.json`, and a tag-driven
  release workflow using PyPI trusted publishing.

### Changed

- `K2ScanResult` gained `k1_grid`, `k1_log_weights`, `log_likelihood_grid`,
  `log_likelihood_null_grid` and `k1_peak`, all with defaults, and `save_fit` /
  `load_fit` round-trip them. A scan file written before the K₁ marginalization existed
  still loads, and its `k1_peak` reads back as NaN.
- `k2_scan` at fixed K₁ is no longer bit-identical to its pre-vectorization version.
  Batching the trials into one `lax.map` re-associates the linear algebra, which changes
  the log-likelihoods by ~1e-9 out of ~1e5. This is a floating-point effect, not a change of
  method: the quadrature at `k1_sigma=None` is exactly the identity.
- `with_velocities` and `with_light_fractions` now pass the trailing non-stellar columns
  (telluric, nebular) through unchanged instead of rebuilding the telluric one. The result
  is identical, since those velocity laws depend only on the frame and each epoch's
  `v_bary`, both fixed at build time, and it is correct for any number of non-stellar
  components.
- `marginal_loglikelihood` names the components a mismatched prior is missing, and rejects a
  prior whose per-pixel profiles were built for a different grid.
- The package version is now single-sourced from `src/albireo/__init__.py` via
  `[tool.hatch.version]`, and `pyproject.toml` declares it dynamic. `tests/test_metadata.py`
  asserts that the installed distribution metadata and `CITATION.cff` agree with it.
- `K2ScanResult.model` may now be None, so a scan result can be read back from disk without
  its `MarginalOrbitModel`. `k2_scan` already constructed the result by keyword, so this
  widens the type without changing the signature.
- `MarginalResult.precision` may likewise be None, and `MarginalResult.chol` then raises a
  `ValueError` stating this and where the stored values are, instead of failing inside the
  block Cholesky.
- Markdown is excluded from `ruff format`. Recent ruff formats Python code blocks inside
  `.md` files, which would remove the comment alignment used throughout the docs.

### Fixed

- **The window of `examples/06_bloem.py` contained the Hδ core it was documented to avoid.**
  Its region was described as "between Hδ (4102) and Hγ (4340) without either core", but
  4000–4300 Å contains Hδ at 4101.7, and `nebular_windows` puts a ±300 km/s window at
  4099.7–4107.9 inside it. The script's stated reason for not modelling the nebula was that
  the region avoided the Balmer cores, so that reason was false. The region is now
  4120–4300 Å (`nebular_windows` returns nothing there), and the docstring explains why the
  blue edge cannot be moved.
- **`EpochData.medium` was not set on an epoch read from a file.** `to_epoch` built the
  `EpochData` without it. `preprocess._replace`, which every trimming and masking helper
  calls, also omitted it, so even a manually set value was dropped by the first
  `select_region`. The D43 check against combining air with vacuum therefore could not
  trigger for epochs read from files, and the offset it detects is 83 km/s.
- `ESO TEL TARG ALPHA` / `DELTA` are packed sexagesimal (`HHMMSS.sss`, `±DDMMSS.sss`) and
  were read as degrees. `SkyCoord` accepts any real number as a right ascension, so the
  position wrapped modulo 360 to a plausible value, and the barycentric corrections were
  wrong by minutes and by km/s with no error or warning. These keywords are read only when
  `RA`/`DEC` are absent.
- `MJD-OBS + EXPTIME/2` was used as the mid-exposure time for coadded products, where it
  can be a week early. `MJD-END` is now preferred, and the `EXPTIME` fallback raises an
  error when `TELAPSE` shows the product spans more than one exposure. A product with
  `M_EPOCH=True` warns that it has no single epoch.
- A placeholder `v_bary = 0.0` (no keyword, too little header to compute one) now warns.
  Zero is a legitimate value here, so setting it without a warning was wrong.
- An all-NaN `ERR` column, which FEROS and HARPS products contain, now warns that the
  weights are albireo's assumption rather than the archive's. Previously it was dropped
  without notice.
- `read_spectrum` no longer requires a time keyword when `bjd=` is supplied, as the error
  message for a missing keyword already instructed. Among other things, this allows albireo
  to read back the component spectra it writes.
- The spectrum HDU is chosen by utype and `EXTNAME` before column names, so a short
  calibration table earlier in the file is no longer selected over the spectrum.
- `"R"` was removed from the resolving-power keywords. A one-character card can match
  unrelated keywords, and `R = 3.7` implied a 34,000 km/s line-spread function without a
  warning.
- `read_dataset` on a directory also reads `.fit` and `.fits.gz` files, and no longer passes
  `instrument=`/`frame=` twice when they appear in `read_kwargs`.
- A spectral axis declared as `em.freq` or `em.energy` is rejected rather than read as
  Angstrom. `SpectralAxis` names those axes too, and the result would be a strictly
  increasing but wrong wavelength grid.
- A table declared as the spectrum but with no identifiable flux column now raises an error
  stating this. Previously the image reader was used instead and returned other data in the
  same file as the science spectrum.
- The all-bad-pixel check is evaluated on the pixels that remain after the final trim, not
  on the wider slice used for the continuum fit. Previously a region of bad pixels beside a
  pad of good ones produced a zero-weight epoch, which the solver accepts without warning.
- An error column sharing neither the namespace nor the unit of the chosen flux is rejected
  with a warning, because it is the error on the file's other flux column.
- `HELICORR` and `ESO QC VRAD HELICOR` are recognized as heliocentric. Neither contains
  `HELIO`, so both were treated as barycentric without the warning.
- Passing `frame=` suppresses the warnings whose only purpose is to advise passing `frame=`.
  A `SPECSYS` that albireo does not model (`LSRK`, `GEOCENT`) is now reported as such and
  kept on `RawSpectrum.specsys`. Previously it was discarded and described as a missing
  keyword.
- A TAP service's ADQL error is reported with the message from the VOTable body it returns,
  instead of a bare `HTTP Error 400`.
- `pytest` (the console script) failed to collect `tests/test_ar1.py`,
  `tests/test_lsf_h3.py`, and `tests/test_lsf_varying.py`. They import shared helpers via
  `from tests.test_likelihood import ...`, which resolves only when the repository root is
  on `sys.path`. That is the case under `python -m pytest` but not under `pytest`, the form
  CI runs. Declaring `pythonpath = ["."]` in the pytest configuration makes the two
  invocations equivalent. Nothing had been pushed, so CI had never run and the failure had
  not been observed.
- `ruff format --check .` did not pass on a clean checkout (`src/albireo/solver.py`), which
  would have failed the lint job on the first push.
- `mypy src/albireo` reported two errors on a clean checkout: `examples.load_example`
  passed a list where `Dataset` is annotated for a tuple, and `results.save_fit`'s
  `**arrays` splat is not expressible against numpy's `savez` stub. Both would likewise
  have failed the lint job on the first push. The cause is that of the two defects D39
  records: nothing has ever been pushed, so CI has never run.
- `MarginalOrbitModel` rebuilt the spectral prior from the sampled `log_tau`/`log_eta` and
  dropped any per-pixel profiles, so a window-confined component lost its confinement
  without notice as soon as ML-II was enabled. The profiles are structure and the scalars
  are hyperparameters, so the merge now replaces only the scalars. The defect was found
  before the feature was released. With the confinement applied, the closed-loop K_2 error
  goes from 2.6% to 0.29%.
