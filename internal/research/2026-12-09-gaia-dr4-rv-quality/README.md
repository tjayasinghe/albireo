# Quality of the Gaia DR4 radial velocities: research of 2026-12-09

Input to the study reported in `docs/reports/gaia-dr4-rv-quality.md`: a test of the DR4
epoch and source radial velocities, first from the published values alone and then by a
second measurement from the epoch spectra with `albireo.todcor`. Four Opus agents read the
DR4 papers and documentation, probed the archive anonymously and surveyed the reference
catalogues. Their reports were condensed by the lead session; transcripts and scratch files
are not kept.

| Report | Contents |
|---|---|
| [A_claims.md](A_claims.md) | The quantitative statements of the DR4 papers on accuracy, precision, error calibration, hot and cool stars, deblending and contamination, each marked as stated or read from a figure |
| [B_processing.md](B_processing.md) | How the pipeline derives an epoch velocity, its error and the source velocity; templates; zero-point corrections per field of view and CCD row; inconsistencies between the documents |
| [C_archive.md](C_archive.md) | The radial-velocity tables and their exact counts, the limits of anonymous TAP, the state of DataLink on the day, and the bulk repository |
| [D_reference.md](D_reference.md) | Ground-based reference catalogues, which of them enter the DR4 calibration, and the differences between velocity scales |

## Results used by the study

- Data route. DataLink failed for epoch products on 2026-12-09, so the study reads the bulk
  repository (`https://cdn.gea.esac.esa.int/Gaia/gdr4/`): `RvsEpochParametersSingle`,
  `RvsEpochSpectrumGoldenSample`, `AllSourceRvs`, `GaiaSourceWithRv`, as Parquet row groups
  selected by the positions of the reference stars (216 row groups). Reading needs
  `pyarrow`, which is not a dependency of albireo; the scripts ran it from a separate
  environment.
- Published velocities are cz. albireo measures the logarithmic shift and converts with
  `c expm1(v / c)` before any comparison; the study measures the convention on stars of
  high velocity and does not take it from the papers, which do not state it.
- `rv_systematic_corr` is already applied to the wavelengths of the published spectra.
- Source velocity: median of the valid epoch velocities for G_RVS <= 11, combined
  correlation functions fainter. The two differ by 0.06 km/s at 11 and 0.29 at 13.5, which
  the papers do not describe.
- Error model: error^2 = 0.02 + B(G) raw^2. The polynomial B of the documentation is
  recovered to 0.4 per cent for G_RVS 5 to 13; at G_RVS = 14 the data give the value of the
  polynomial at 13.5 (B = 3.44).
- References are not independent of DR4. The error scaling was calibrated on APOGEE DR17
  and the magnitude-dependent zero-point correction was fitted to the differences between
  the velocities of a preliminary run and literature velocities, then applied to the CCD
  wavelengths. Pairs of transits 106.6 min apart, cluster members and the second
  measurement are the independent tests.
- Statistic of Fig. 16 of Blomme et al. (per-star scatter over error): its expectation for
  exact errors is below one for a finite number of transits (0.83 at 10, 0.94 at 31),
  because the median is fitted to the same values.

## Changes after the independent review

An Opus agent recomputed the headline numbers from the result tables (all confirmed) and
listed twenty defects of interpretation. The report was revised as follows.

- Over-estimate of the epoch errors. The paper's curve for the best reference stars (0.86 to
  0.90) is reproduced by the uncorrected statistic (0.88 to 0.91). Most of the deficit is the
  bias of the statistic; 4 to 7 per cent remain at G_RVS 9 to 10.5 in both the pairs and the
  corrected statistic, and 10 to 27 per cent at 4 to 5. The verdict is "confirmed, smaller
  than read". The paper's lower curve for all stars is not reproduced.
- Precision curve. Fig. 15 of Blomme et al. is the published error, so it is compared with
  the published error of the constant stars, not with their scatter.
- Fields of view. The test uses medians, as the statement of the documentation does: within
  0.02 km/s from G_RVS 5 to 9, -0.08 at 11, -0.15 at 12, -0.33 at 13. The earlier statement
  that the residual lies in the wavelengths of the spectra was withdrawn: the paired
  difference of this study minus DR4 is -0.10 km/s at G_RVS 8 to 11 and +0.03 +- 0.03 at 12
  to 13, between what either origin predicts.
- Hot stars. The difference between the two measurements is confined to 7000 to 10,000 K
  and grows with the fitted rotational broadening (-1.0 km/s below 60 km/s, -3.5 above 120).
  The cluster bin of 7500 to 9000 K holds 31 members of 4 clusters, half of them in NGC 2516;
  with cluster-level resampling DR4 is at +0.6 +- 1.0 km/s and this study at -2.9 +- 1.2
  against its own cool members. Sixteen A-type standards place DR4 at +0.99 +- 0.27 km/s.
  The bias of this study for rapid rotators is stated as probable, its cause as untested.
- Coolest templates. Brighter than G_RVS = 9 they are M giants (95 per cent with log g below
  3.5). The mission-long scatter is 2.2 times the error and the published unit-weight error
  has a median of 3.0, which confirms the documentation; the pairs two hours apart give 0.50.
- Bright-end floor. The residuals of the two measurements of a transit share a dispersion of
  0.175 km/s at G_RVS 5 to 7 (albireo 0.198, DR4 0.175, difference 0.092), more than the
  photon noise of either, and the pairs two hours apart need 0.13 to 0.15 km/s in both.
- Source errors. The scatter about the standards is 1.43 times the source error, 1.26 with
  the median of each spectral type removed and 1.13 for F and G standards.
- Deblended transits. Error ratio times the ratio of scatter over error gives 21 to 29 per
  cent more scatter, as the paper states.

## Results recorded but not acted on

- The reference sample of Figs. 15 and 16 of Blomme et al. is described in a technical note
  that was not available.
- A fit restricted to the Ca II cores, or with fitted template parameters, was not tried for
  A stars.
- The centroids of the two per-field line-spread functions differ by 0.31 samples
  (`../2026-12-07-gaia-dr4/E2_frame_lsf.md`); centring on the centroid was not tried as a
  remedy for the difference of this study between the fields.
- The 150 APOGEE stars at G_RVS 7.75 to 8.25 lie at -0.26 km/s from DR4, where the standards
  of that magnitude lie at -0.01 +- 0.02.
- The difference between the two measurements follows `rv_systematic_corr` with a slope of
  +0.060 +- 0.008, small but not zero.
- The empirical template (mean of the other transits) gives 1.22 times the scatter of the
  synthetic one; template noise explains at most 7 per cent.
- The estimator of `albireo.todcor` returns a share of low-signal transits exactly on a node
  of the 2 km/s template grid (18 per cent below a signal-to-noise ratio of 3), because the
  objective is an exact quadratic between integer shifts with a kink at each. Such a transit
  is displaced by less than 1 km/s against a median error of 7.6 km/s.

## Follow-up of 2026-12-10: flagged transits and orbits at the faint end

Two tests were added after the first version was published, both on the APOGEE stars of
constant velocity of the sample fainter than G_RVS = 12 with a cool template (2,243 of them
between 12.5 and 14). They answer whether a second measurement of the DR4 epoch spectra adds
to the published epoch velocities where most transits are flagged invalid.

- Flagged transits. The pipeline flags 64 per cent of the transits at G_RVS 13 to 13.5 and
  95 per cent at 13.5 to 14. The residuals against APOGEE, published or measured here, are a
  core, a wider Gaussian (about three formal errors) and a uniform background over the 200
  km/s window; the background holds 12 and 17 per cent of the published flagged velocities
  within the window and 15 and 25 per cent of those of this study. The published flagged
  velocities within the window hold 0.57 and 4.4 times the information of the valid ones in
  the two bins, the velocities of this study on the same transits 0.48 and 4.2, and on every
  flagged transit 0.59 and 5.4; the excess of the last comes from the search window about
  the velocity of the mean spectrum. Without the wider Gaussian the first pair is 0.54 and
  4.0.
- Velocity of a star. For the stars with three valid transits the published source velocity
  scatters about APOGEE by 1.81 and 2.29 km/s and the velocity of this study on the mean
  spectrum by 1.84 and 2.25; medians of epoch velocities give 3.30 (valid published), 2.45
  (all published within the window) and 2.64 (this study) at 13 to 13.5.
- Orbits. `gaia_dr4_rv_quality.py curves` stores the chi-square of every transit on a grid
  of velocities (the functions that evaluate it are internal to `albireo.todcor`). A
  circular orbit at a known ephemeris fitted to the sum of those curves gives the
  semi-amplitude with an error of 2.7 km/s at G_RVS 13 to 13.5 and 4.3 at 13.5 to 14 for all
  stars, against 3.4 and 5.8 from the epoch velocities of this study and 3.3 and 6.8 from
  all published epoch velocities. For the stars with five valid transits (88 and 17 per cent
  of the stars) the valid published velocities give 4.5 and 8.5, where the fit to the
  spectra gives 2.5 and 3.2. The stars are constant: the fitted amplitude is the error, and
  the detection statistic of an injected orbit is the objective displaced by its amplitude.
- Decision recorded for the question of a catalogue of albireo velocities for every DR4
  epoch spectrum: not built. For single stars the second measurement reproduces the
  published velocities with 1.02 to 1.08 times their scatter, and on flagged transits it
  holds what the published table already holds. The measured gain is for orbits fainter than
  G_RVS = 13 fitted to the spectra themselves.

An Opus agent reviewed the two sections and their code. Its findings and what was done:

- The first model of the residuals, a core on a uniform background, was wrong: the wings
  fall by a factor of three to five between 60 and 180 km/s. A wider Gaussian was added; the
  relative information moved by a tenth at most, and the shares of the core and the
  statements built on them were withdrawn.
- Transits with a spectrum and no row in the published epoch table were counted as flagged,
  and by the outlier bit, because the fill value has every bit set. They are now left out.
- The Nelder-Mead refinement of an orbit fit started from an amplitude of exactly zero in a
  few per cent of the fits and never left it, because the default first simplex is a
  fraction of the start. The first simplex now spans one cell of the coarse grid.
- The selection by the detection statistic of this study was compared with the flag on
  different velocities; both are now scored on the velocities of this study.
- A star-level check of the information (one variance ratio that matched its prediction) was
  selected from four that do not all match, and was removed.
- The injection identity is exact for fixed transits, flags and curves. The text now states
  that the flags, the template and the window centres are those of constant stars, and that
  the fits to published velocities are favoured if the outlier flag responds to an orbit.

Not done: a period search, eccentric orbits, double-lined stars, a test on known binaries, a
model of the components transit by transit for the fits to velocities, and a test of whether
the outlier flag responds to the spread of the velocities of a source.
