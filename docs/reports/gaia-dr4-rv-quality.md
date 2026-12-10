# Gaia DR4 radial velocities: a check against the epoch spectra

Gaia DR4 publishes a radial velocity and an error for every transit of a star across the
Radial Velocity Spectrometer (RVS), and for stars brighter than G_RVS = 14 the spectrum of
the transit. This page reports two tests of those epoch velocities. The first uses the
published values alone: 60,418,987 valid epoch velocities of 2,226,663 stars. The second
measures the velocities again from the published epoch spectra of 21,633 stars, with the
template correlation of albireo, which shares no code and no templates with the Gaia
pipeline. The results are set against the statements of the DR4 papers ([Blomme et al.
(2026)](https://arxiv.org/abs/2612.04042), [Sartoretti et al.
(2026)](https://arxiv.org/abs/2612.05093), [Lobel et al.
(2026)](https://arxiv.org/abs/2612.02866), [Fabricius et al.
(2026)](https://arxiv.org/abs/2612.02792)). The page and its figures are written by
`scripts/gaia_dr4_rv_quality_write.py` from the result tables (albireo 505156d with
uncommitted changes, 2026-12-09 UTC); the values of the papers are entered as read.

## Summary

1. **Precision of one transit.** For reference stars of constant velocity the scatter of the
   published epoch velocities is 0.16 km/s at G_RVS = 6, 0.33 at 8, 0.74 at 10, 3.6 at 12
   and 10.6 at 13.5. The median published error of the same stars is within 10 percent of
   that scatter from G_RVS 6 to 13, and the precision curve of the validation paper is
   within 24 percent of that error.
2. **Calibration of the published errors.** For two transits 106.6 minutes apart, the
   scatter of the velocity difference over its published error is 0.90 to 1.09 from G_RVS =
   5 to 12.5. Within that band the errors are too large by 4 to 7 percent at G_RVS 9 to 10.5
   and by 10 to 27 percent at 4 to 5. Fainter than 12.5 they are too small: by 18 percent at
   13 and 52 at 13.5 from the pairs, by 6 and 12 percent from the constant stars. For
   templates hotter than 7500 K they are too small by 17 to 69 percent.
3. **The over-estimate stated by the validation paper.** The paper reads errors that are too
   large from a per-star statistic below 1. Its values for the best reference stars (0.86 to
   0.90) are reproduced (0.88 to 0.91), but most of their deficit is a bias of the
   statistic, which is 0.94 for exact errors and 31 transits. The over-estimate that remains
   is the 4 to 7 percent above.
4. **Agreement of an independent measurement.** albireo, with BOSZ synthetic templates and
   the published line-spread functions, reproduces the epoch velocities of cool stars: on
   the same transits its scatter is 1.02 to 1.08 times that of the published velocities, and
   the difference between the two has a scatter of 0.35 to 0.43 of the published error
   fainter than G_RVS = 11.5. On pairs of transits brighter than G_RVS = 8, albireo's formal
   errors need 0.15 km/s added in quadrature, where the model of the published errors
   contains 0.141 km/s, and the residuals of the two measurements of a bright transit are
   largely common.
5. **Zero point.** The published source velocities differ in the median by +0.017 ± 0.008
   km/s from 987 velocity standards and by −0.043 ± 0.003 km/s from 26,366 APOGEE DR17
   stars; both sets entered the calibration of DR4. The offset depends on the spectral type
   (A +0.99, F +0.11, G +0.02, K −0.03, M −0.32 km/s) and on metallicity (−0.05 ± 0.01 km/s
   per dex for giants, −0.14 ± 0.03 for dwarfs). On the same spectra, this study minus DR4
   runs from −0.12 km/s (M dwarfs) to +0.23 (K giants) over the classes of cool stars: the
   zero point depends on the templates at the level of a few tenths of a km/s.
6. **Residual offsets at the faint end.** Fainter than G_RVS = 11 the source velocity, from
   combined correlation functions, is 0.062 km/s below the median of the same star's epoch
   velocities at 11 and 0.22 at 13. The median difference between the following and the
   preceding field of view of a pair is within 0.02 km/s from G_RVS 5 to 9, −0.08 at 11,
   −0.15 at 12 and −0.33 at 13. The papers document the offsets before correction; these
   residuals are not described.
7. **Hot stars.** Between 7000 and 10,000 K the velocities of this study are 1.4 to 3.4 km/s
   below the published ones, and the difference grows with rotation. 16 A-type standards
   place the published velocities at +0.99 ± 0.27 km/s, inside the 0 to +1 km/s read from
   the validation paper. 31 members of 4 open clusters place them at +0.6 ± 1.0 km/s and
   this study at −2.9 ± 1.2: the larger part of the difference is probably a bias of this
   study for rapidly rotating A stars.
8. **Faint end.** Of the transits with a spectrum, the share with a valid published velocity
   is 99.7 percent brighter than G_RVS = 9, 76 percent at 12.5 to 13 and 5 percent at 13.5
   to 14. Among valid velocities, pairs of transits that disagree by more than five
   published errors are 0.2 percent at G_RVS = 10, 1.1 at 12, 2.3 at 13 and 6.4 at 13.5.

## Data

**Published epoch velocities.** The table of epoch parameters (`RvsEpochParametersSingle`)
was read from the DR4 bulk repository for 216 row groups, the regions of the sky that hold
the reference stars of this study, and every star in them was used. A transit is kept where
`rv_validity_flag` is true and a star where it has at least five such transits: 2,226,663
stars and 60,418,987 epoch velocities, 8.7 percent of the valid epoch velocities of DR4.
9,740,477 pairs of consecutive transits are 106.6 minutes apart, the star crossing the
preceding and then the following field of view in one spin of the satellite. Template
parameters, source velocities, photometry and astrometry were joined for 835,312 of the
stars.

**Epoch spectra.** 27,914 stars of the same regions were selected for a second measurement:
all reference stars, and a random draw of the remaining stars with equal numbers per cell of
magnitude and template temperature. Epoch spectra are published for 23,752 of them (791,819
transits). The 4,162 stars without spectra include 1,110 with an orbital solution, whose
spectra are not in the table that was read. 21,633 stars have at least eight transits
measured by both albireo and the pipeline.

**Reference velocities.** Three sets: the standards of Soubiran et al. (2018) (987 in the
regions), APOGEE DR17 stars with at least three visits and a scatter of at most 0.2 km/s
(28,133), and members of nearby open clusters from Hunt & Reffert (2023). The first two also
define the stars of constant velocity (46,114 with published epoch velocities, 4,211 with
spectra). They are not independent of DR4: the scaling of the published errors was
calibrated on APOGEE DR17 (Sartoretti et al.), and the magnitude-dependent correction of the
zero point was fitted to literature velocities. Agreement with them in the median is
therefore partly built in; the pairs of transits, the cluster members and the second
measurement are independent tests.

[![Figure 1](gaia-dr4-rv-quality/figures/fig01-sample-light.png#only-light)](gaia-dr4-rv-quality/figures/fig01-sample-light.png)
[![Figure 1](gaia-dr4-rv-quality/figures/fig01-sample-dark.png#only-dark)](gaia-dr4-rv-quality/figures/fig01-sample-dark.png)

*Figure 1. The stars of the study. Left: stars with re-measured epoch spectra on the
colour-magnitude diagram, the reference sets in colour. Right: number of stars per half
magnitude in the two samples.*

## Method

**Statistics.** A dispersion is half the range between the 15.85th and the 84.15th
percentile. Three statistics test the published errors. (a) For a pair of transits 106.6
minutes apart, the dispersion of the velocity difference divided by the quadrature sum of
the two errors; no star varies on that baseline except the closest binaries, so the
statistic needs no selection of constant stars. An error common to the two transits cancels
in the difference: (a) tests the part of the error that is independent between transits. (b)
For a reference star of constant velocity, the dispersion of its epoch velocities about
their median divided by their errors, the statistic of Fig. 16 of the validation paper. (c)
The dispersion of a source velocity about a reference velocity. Statistic (b) is biased low
for a finite number of transits, since the median is fitted to the same values: for unit
Gaussian errors its median over stars is 0.831 for 10 transits, 0.911 for 20 and 0.954 for
40. Every per-star value on this page is divided by that expectation.

**Second measurement.** Each transit is fitted with one synthetic template (BOSZ, at the
grid node nearest the template parameters that DR4 lists for the star), broadened by
rotation and by the line-spread function published for the field of view, with a quadratic
continuum term and the amplitude of the lines held at the value fitted to the star's mean
spectrum (`albireo.todcor` with one template). The rotational broadening is fitted once per
star on the mean spectrum. The noise is the published flux error with a correlation of 0.24
between adjacent samples. Stars whose first-pass velocities spread by more than their errors
are fitted again with the transits aligned. albireo measures the logarithmic Doppler shift;
it is converted to cz before any comparison (see the checks below). For stars with a median
signal-to-noise ratio above 25 a second estimate uses no synthetic spectrum: the template of
a transit is the mean of the star's other transits.

**Reach of the comparison.** The two measurements use the same spectra, hence the same
photon noise, wavelength calibration and line-spread function. Their difference isolates the
method: templates, the treatment of the continuum, the estimator and its error. An error of
the wavelength scale common to a transit is invisible to it and is tested by the pairs of
transits and by the reference velocities.

[![Figure 2](gaia-dr4-rv-quality/figures/fig02-spectra-light.png#only-light)](gaia-dr4-rv-quality/figures/fig02-spectra-light.png)
[![Figure 2](gaia-dr4-rv-quality/figures/fig02-spectra-dark.png#only-dark)](gaia-dr4-rv-quality/figures/fig02-spectra-dark.png)

*Figure 2. Six transits with the fitted template, from G_RVS = 7 to 13. Each label gives the
velocity and error of this study and of DR4 for that transit.*

## Precision of one transit

The scatter of the epoch velocities of constant reference stars about their median follows
their median published error from 0.16 km/s at G_RVS = 6 to 8.2 km/s at 13, within 10
percent (Fig. 3 and the table). The constant stars are APOGEE DR17 stars and standards; no
cut in temperature is applied to them, and the table gives the error of all stars beside
theirs. Brighter than G_RVS = 7 the error levels off near 0.15 km/s, the constant term of
the error model (0.141 km/s). The pairs of transits, on which a star does not vary, require
a term of 0.12 to 0.17 km/s at G_RVS 5 to 8 beside the scaled raw error. The validation
paper states a precision better than 1 km/s to G_RVS = 10, which holds (published error 0.73
km/s, scatter 0.74). The caption of its Fig. 15 attributes the curve to the published error.
Read from the figure, the curve lies 19 to 24 percent above the published error of the
constant stars from G_RVS 6 to 9 and within 8 percent from 10 to 13; the reference stars of
that figure are not the stars used here.

| G_RVS | stars | S/N | published error, all | constant stars | published error, constant | scatter, DR4 | scatter, albireo | DR4 paper | pairs / error | constant stars / error |
|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 595 | 205 | 0.16 | 24 | 0.16 | 0.15 |  | 0.18 | 0.90 | 0.92 |
| 6 | 1,595 | 129 | 0.16 | 57 | 0.16 | 0.16 |  | 0.20 | 0.99 | 0.96 |
| 7 | 4,361 | 80 | 0.18 | 211 | 0.20 | 0.21 | 0.23 | 0.24 | 1.06 | 1.01 |
| 8 | 10,576 | 50 | 0.25 | 264 | 0.30 | 0.33 | 0.35 | 0.36 | 1.01 | 1.01 |
| 9 | 25,561 | 30 | 0.43 | 1,157 | 0.39 | 0.41 | 0.43 | 0.48 | 0.93 | 0.96 |
| 10 | 58,777 | 17 | 0.86 | 2,337 | 0.73 | 0.74 | 0.75 | 0.78 | 0.93 | 0.93 |
| 11 | 130,130 | 9 | 1.67 | 4,688 | 1.46 | 1.56 | 1.66 | 1.50 | 1.03 | 1.01 |
| 12 | 278,179 | 4 | 3.80 | 7,799 | 3.38 | 3.65 | 3.99 | 3.10 | 1.07 | 1.04 |
| 13 | 525,257 | 2 | 8.29 | 6,280 | 7.51 | 8.19 | 8.88 | 7.20 | 1.18 | 1.06 |
| 13.5 | 237,337 | 2 | 9.92 | 2,219 | 8.92 | 10.57 | 11.95 | 10.40 | 1.52 | 1.12 |

*Epoch precision by magnitude (km/s). Published error: median over all stars and over the
constant reference stars. Scatter: constant reference stars, DR4 on all their valid transits
and albireo on the transits of those with spectra and a template cooler than 6750 K. DR4
paper: curve read from Fig. 15 of Blomme et al. The last two columns are statistics (a) and
(b).*

[![Figure 3](gaia-dr4-rv-quality/figures/fig03-precision-light.png#only-light)](gaia-dr4-rv-quality/figures/fig03-precision-light.png)
[![Figure 3](gaia-dr4-rv-quality/figures/fig03-precision-dark.png#only-dark)](gaia-dr4-rv-quality/figures/fig03-precision-dark.png)

*Figure 3. Epoch precision against magnitude. Top: median published error of the constant
reference stars (line), their scatter in the published velocities and in those of this
study, and the curve of the validation paper. Bottom: the two ratios that compare this study
with DR4 on the same transits.*

## Calibration of the published errors

**By magnitude.** Statistic (a) is 0.90 to 1.09 from G_RVS = 5 to 12.5 and statistic (b),
for constant stars, 0.93 to 1.06 from 6.5 to 12.5 (Fig. 4, left). At G_RVS 9 to 10.5 the
errors are too large by 4 to 7 percent (statistic (a) 0.93 to 0.96, measured to 0.001;
statistic (b) 0.93 to 0.96). At 6.5 to 8 and at 11 to 12.5 they are too small by up to 9
percent. Brighter than 5 they are too large (0.73 at G_RVS = 4, 0.86 at 4.5). Fainter than
12.5 they are too small, as [Lobel et al. (2026)](https://arxiv.org/abs/2612.02866) state
without a number: statistic (a) gives 18 percent at 13 and 52 at 13.5, statistic (b) 6 and
12 percent. The pairs contain every star with two valid transits and have wide tails there
(6.4 percent beyond five errors at 13.5); the constant stars are a reference sample.

**The statistic of the validation paper.** Blomme et al. read an over-estimate of the errors
from statistic (b): 0.75 to 0.84 at G_RVS 7 to 10 for all their stars, and 0.86 to 0.90 at
8.25 to 10.5 for the best reference stars, for which they call the over-estimate minor. For
the constant stars of this study the same statistic, without the correction for the number
of transits, is 0.88 to 0.91 at G_RVS 8.5 to 10.5: the values for the best reference stars
are reproduced. With exact errors the statistic has an expected value of 0.94 at the median
of 31 transits and 0.83 at 10 transits, so most of the deficit from 1 is a property of the
statistic. After the correction 4 to 7 percent remain at G_RVS 9 to 10.5, as in the pairs.
The over-estimate is confirmed at that level and at 10 to 27 percent at G_RVS 4 to 5; from
5.5 to 8.5 the pairs give 0.96 to 1.07. The paper's lower curve for all stars is not
reproduced: all stars of this study, which include stars of variable velocity, give 0.94 to
1.20 at 7 to 10 without the correction. The selection behind that curve is not described in
the text that was read.

**By temperature.** At G_RVS 8.5 to 11, statistic (a) is 0.92 to 0.98 for templates of 3700
to 6500 K, 1.17 at 7500 to 9000 K and 1.69 above 12,000 K: the errors of hot stars are too
small at every magnitude (Fig. 4, right). Templates cooler than 3700 K brighter than G_RVS =
9 belong to giants (95 percent of 1,120 stars with log g below 3.5). For these templates
statistic (a) is 0.37 to 0.70 brighter than G_RVS = 10 and 0.86 at 10 to 11: on a baseline
of two hours the errors are too large. Fainter than 11 the statistic rises above 1. Over the
whole mission the stars brighter than 9 scatter by 2.2 times their errors, and their
published unit-weight error has a median of 3.0; the documentation gives a value above 1.5
there. The excess over the short baseline is variance on time scales longer than two hours.
Intrinsic variability of M giants and the non-physical variability that the papers report
for stars with molecular bands are both candidates, and this study does not separate them.

**Error model.** The documented model, error² = 0.02 + B(G) raw², with B a polynomial of
degree five in G_RVS, is recovered from the two published error columns to 0.4 percent from
G_RVS 5 to 13. At G_RVS = 14 the data give B = 3.44, the value of the polynomial at 13.5
(3.44), where the polynomial itself gives 5.14: the scaling appears to be held constant
beyond 13.5.

[![Figure 4](gaia-dr4-rv-quality/figures/fig04-calibration-light.png#only-light)](gaia-dr4-rv-quality/figures/fig04-calibration-light.png)
[![Figure 4](gaia-dr4-rv-quality/figures/fig04-calibration-dark.png#only-dark)](gaia-dr4-rv-quality/figures/fig04-calibration-dark.png)

*Figure 4. Calibration of the published epoch errors. Left: statistic (a), and statistic (b)
with and without the correction for the number of transits, against the two curves read from
Fig. 16 of the validation paper (uncorrected). Right: statistic (a) by template temperature
and magnitude; red cells have errors that are too small.*

## Agreement of the two measurements

On 598,488 transits of stars cooler than 6750 K the velocity of this study minus the
published one has a median of 0.11 to 0.20 km/s, a zero-point difference discussed below,
and a dispersion that is 0.59 to 0.73 of the published error at G_RVS 6.5 to 8.5 and 0.35 to
0.43 fainter than 11.5 (Fig. 5). Two estimators that share the photon noise of a spectrum
are expected to agree to a fraction of the error; the fraction measures how differently they
weight the spectrum.

For constant cool stars the scatter of this study is 1.02 to 1.08 times the scatter of the
published velocities on the same transits (median 1.05). The pipeline is therefore slightly
more precise than a single-template least-squares fit, and neither leaves precision unused
at the level of 10 percent. The formal errors of this study are too small at the bright end:
for 242 constant stars brighter than G_RVS = 9 the ratio of scatter to formal error is 1.21,
and it reaches 1 when 0.15 km/s is added in quadrature (the published errors of the same
transits give 0.97). On 4,096 pairs of transits two hours apart at G_RVS 5 to 8 the formal
errors of this study need 0.15 km/s, and the published errors of the same pairs, with the
constant of their model removed, need 0.13 km/s, where the model has 0.141: the term changes
between two transits of one night. It is also shared by the two measurements. At G_RVS 5 to
7 the residuals of a transit about the median of its star have a dispersion of 0.198 km/s in
this study and 0.175 in DR4, and their difference one of 0.092, so that 0.175 km/s is common
to both, more than the photon noise of either (formal error 0.128 km/s in this study, raw
error 0.096 in DR4). A term that two estimators share and that is independent between
transits is what an error of the wavelength zero point of a transit produces; variability of
the stars within two hours is not excluded by these tests.

**Template from the star itself.** With the mean of the other transits as template, the
scatter of 258 bright constant stars (median signal-to-noise ratio 45) is 1.22 times the
scatter with the synthetic template. An empirical template built in this way does not
improve on the synthetic one. The noise of the template accounts for at most 7 percent, the
value for a star with eight transits; the cause of the remainder was not isolated.

[![Figure 5](gaia-dr4-rv-quality/figures/fig05-agreement-light.png#only-light)](gaia-dr4-rv-quality/figures/fig05-agreement-light.png)
[![Figure 5](gaia-dr4-rv-quality/figures/fig05-agreement-dark.png#only-dark)](gaia-dr4-rv-quality/figures/fig05-agreement-dark.png)

*Figure 5. This study minus DR4, transit by transit, for stars cooler than 6750 K. Left:
median and central 68 percent of the difference, with the published error for scale. Right:
dispersion of the difference in units of the published error.*

## Dependence on stellar class

The velocity information of a spectrum depends on its lines. The product of the published
epoch error and the signal-to-noise ratio per sample, the error at unit signal, is 11 km/s
for K giants, 17 for FGK dwarfs, 17 for M dwarfs, 91 for A stars and 167 for B stars (Fig.
6). At equal signal a K giant is measured 8 times better than an A star. On the
colour-magnitude diagram (Fig. 7) the same quantity separates the upper main sequence from
everything else. The ratio of scatter to error is high on the upper main sequence, at the
tip of the giant branch and along the lower main sequence, where under-estimated errors (hot
stars), intrinsic variability and binaries all contribute. The difference between the two
measurements changes sign between cool giants and A stars.

| class | stars | published error | scatter / error, DR4 | scatter / error, albireo | scatter albireo / DR4 | albireo − DR4 | DR4 − reference | albireo − reference |
|---|---|---|---|---|---|---|---|---|
| M giants | 442 | 0.58 | 1.52 | 1.91 | 1.01 | +0.106 ± 0.008 |  |  |
| K giants | 5,751 | 0.67 | 0.99 | 1.14 | 1.05 | +0.235 ± 0.002 | +0.03 ± 0.02 | +0.27 ± 0.02 |
| G giants | 480 | 1.12 | 0.96 | 1.08 | 1.03 | +0.193 ± 0.009 | −0.11 ± 0.05 | +0.06 ± 0.06 |
| M dwarfs | 57 | 0.96 | 0.91 | 1.03 | 1.02 | −0.12 ± 0.02 | −0.24 ± 0.05 | −0.40 ± 0.04 |
| K dwarfs | 397 | 1.10 | 0.95 | 1.06 | 1.07 | +0.093 ± 0.008 | −0.09 ± 0.03 | +0.01 ± 0.03 |
| G dwarfs | 1,394 | 1.19 | 0.96 | 1.06 | 1.05 | +0.168 ± 0.005 | −0.13 ± 0.03 | +0.02 ± 0.03 |
| F stars | 2,661 | 1.51 | 0.99 | 1.06 | 0.98 | +0.084 ± 0.006 | −0.04 ± 0.03 | +0.04 ± 0.03 |
| A stars | 723 | 4.13 | 1.25 | 1.16 | 1.00 | −2.77 ± 0.11 |  |  |
| B stars | 128 | 6.54 | 1.51 | 1.34 | 1.01 | +0.08 ± 0.20 |  |  |

*Stars with re-measured spectra brighter than G_RVS = 11, by class from the template
parameters (medians over stars; errors and velocity differences in km/s). The ratios of
scatter to error include stars of variable velocity. Reference columns are filled where the
class has at least 15 reference stars.*

[![Figure 6](gaia-dr4-rv-quality/figures/fig06-signal-to-noise-light.png#only-light)](gaia-dr4-rv-quality/figures/fig06-signal-to-noise-light.png)
[![Figure 6](gaia-dr4-rv-quality/figures/fig06-signal-to-noise-dark.png#only-dark)](gaia-dr4-rv-quality/figures/fig06-signal-to-noise-dark.png)

*Figure 6. Published epoch error against the signal-to-noise ratio of a transit, by class. B
stars are drawn from a ratio of 10: below it their median error falls again, which indicates
that only a subset keeps valid velocities.*

[![Figure 7](gaia-dr4-rv-quality/figures/fig07-map-light.png#only-light)](gaia-dr4-rv-quality/figures/fig07-map-light.png)
[![Figure 7](gaia-dr4-rv-quality/figures/fig07-map-dark.png#only-dark)](gaia-dr4-rv-quality/figures/fig07-map-dark.png)

*Figure 7. Three quantities on the colour-magnitude diagram. Left: published error at unit
signal-to-noise ratio. Middle: scatter of the epoch velocities over their error, all stars.
Right: median difference between this study and DR4.*

## Zero point

**Against references.** The published source velocities minus the standards have a median of
+0.017 ± 0.008 km/s (987 stars) and minus APOGEE DR17 of −0.043 ± 0.003 km/s (26,366 stars
brighter than G_RVS = 12.5). The validation paper states an accuracy better than 0.05 km/s
over most of the magnitude range, which these medians support; both sets entered the
calibration of DR4. The medians hide structure with the kind of star (Fig. 8). By spectral
type of the standards the offset is +0.99 ± 0.27 km/s for 16 A stars, +0.11 (F), +0.02 (G),
−0.03 (K) and −0.32 ± 0.04 (M). Against APOGEE the giants are at +0.001 km/s and the dwarfs
at −0.114. The 150 APOGEE stars at G_RVS 7.75 to 8.25 (median temperature 5681 K, log g 3.9)
are at −0.26 km/s, where the standards of the same magnitude are at −0.01 ± 0.02; this was
not followed up.

**Metallicity.** The difference from APOGEE changes by −0.10 ± 0.01 km/s per dex of [M/H].
[Fabricius et al. (2026)](https://arxiv.org/abs/2612.02792) give 0.15 km/s per dex with the
same sign. The slope is −0.05 ± 0.01 for giants and −0.14 ± 0.03 for dwarfs.

**Two measurements of the same spectra.** For the stars with spectra, this study minus DR4
is +0.235 ± 0.002 km/s for K giants, +0.168 ± 0.005 for G dwarfs and −0.12 ± 0.02 for M
dwarfs (Fig. 9). Against the references, this study is at +0.25 ± 0.02 km/s for APOGEE
giants and +0.00 ± 0.02 for APOGEE dwarfs, where DR4 is at +0.02 ± 0.02 and −0.12 ± 0.02.
Neither the standards nor, as far as the papers state, the published velocities are
corrected for gravitational redshift and convective shift, which differ by several tenths of
a km/s between dwarfs and giants; a velocity from synthetic templates differs from both
scales by an amount that depends on the class. The two sets of templates define zero points
that differ by 0.35 km/s between the classes of cool stars.

**Source velocities fainter than G_RVS = 11.** Brighter than 11 the source velocity is the
median of the valid epoch velocities; the two are identical for 96.2 to 99.9 percent of the
stars, by magnitude. Fainter, it comes from the combination of the correlation functions of
the transits, and it is lower than the median of the same star's epoch velocities by 0.062
km/s at G_RVS = 11, 0.077 at 12, 0.22 at 13 and 0.29 at 13.5 (Fig. 12, right). Against
APOGEE the medians of the epoch velocities are at −0.007, −0.017, +0.023 km/s at G_RVS = 11,
11.5, 12 and the source velocities of the same stars at −0.070, −0.085, −0.061, with errors
near 0.01 km/s. A median and a combination of correlation functions need not agree where the
distribution of the epoch velocities is asymmetric, and the zero-point corrections of the
pipeline were derived for epoch velocities. Since APOGEE entered the calibration, the
comparison does not settle which of the two is offset in an absolute sense. The median of
the epoch velocities of a faint star does not reproduce its published source velocity to
better than these amounts.

[![Figure 8](gaia-dr4-rv-quality/figures/fig08-accuracy-light.png#only-light)](gaia-dr4-rv-quality/figures/fig08-accuracy-light.png)
[![Figure 8](gaia-dr4-rv-quality/figures/fig08-accuracy-dark.png#only-dark)](gaia-dr4-rv-quality/figures/fig08-accuracy-dark.png)

*Figure 8. Published source velocities against references. Left: median difference by
magnitude for the two reference sets. Middle: against APOGEE metallicity, for giants and
dwarfs. Right: by spectral type of the standards.*

[![Figure 9](gaia-dr4-rv-quality/figures/fig09-zero-point-light.png#only-light)](gaia-dr4-rv-quality/figures/fig09-zero-point-light.png)
[![Figure 9](gaia-dr4-rv-quality/figures/fig09-zero-point-dark.png#only-dark)](gaia-dr4-rv-quality/figures/fig09-zero-point-dark.png)

*Figure 9. Zero point by class for the stars with spectra brighter than G_RVS = 11: this
study minus DR4, and each of the two minus the reference velocities where the class has
them.*

## Hot stars

**Difference between the two measurements.** For templates of 7000 to 10,000 K the
velocities of this study are 1.4 to 3.4 km/s below the published ones (Fig. 10, left).
Hotter than 10,000 K the two agree: −0.07 ± 0.29 km/s at 10,000 to 12,000 K, +0.60 ± 0.69
km/s at 12,000 to 16,000 K. The difference grows with the rotational broadening fitted by
this study: −1.04 ± 0.05 km/s for a broadening below 60 km/s, −3.00 ± 0.13 km/s from 60 to
120 km/s, −3.53 ± 0.17 km/s above 120 km/s.

**References.** 16 A-type standards place the published source velocities at +0.99 ± 0.27
km/s. For the 8 A-type reference stars with spectra this study is at −0.65 ± 0.69 km/s and
DR4 at +0.77 ± 0.40; their fitted broadening has a median of 22 km/s and does not exceed 70,
so they test slow rotators only. For rapid rotators the members of 6 open clusters (Blanco
1, Melotte 22, NGC 2516, NGC 2632, NGC 2682, NGC 752) are used: the velocity of a hot member
is compared with a plane fitted through the cool members of its cluster (4500 to 6500 K),
each measurement against its own cool members. At 7500 to 9000 K (31 members of 4 clusters,
52 percent of them in NGC 2516) the published velocities are at +0.57 ± 1.00 km/s and those
of this study at −2.91 ± 1.24, with errors from resampling clusters and then members;
without any one cluster this study stays between −3.5 and −2.7 km/s. At 6500 to 7500 K (48
members) the two are at +0.44 ± 0.38 and −0.08 ± 0.38.

**Reading.** The validation paper reads 0 to +1 km/s between 6000 and 10,000 K from its Fig.
8; the standards and the cluster members are consistent with it. For rapid rotators the
larger part of the difference is therefore probably a bias of this study (2.3 standard
errors from zero at 7500 to 9000 K). Its cause was not tested. In an A star the Ca II lines
sit in the wings of Paschen lines, so that a fit of the whole window is sensitive to the
temperature, gravity and broadening of the template; this study fits the broadening, and the
pipeline broadens hot templates by a fixed 100 km/s. The published errors of A stars are too
small by 17 to 35 percent (templates of 7500 to 12,000 K; see the calibration above). The
zero point of an A-star velocity from the RVS is uncertain at the level of 1 km/s, and a
second analysis differs by 1.0 to 3.5 km/s depending on rotation.

[![Figure 10](gaia-dr4-rv-quality/figures/fig10-hot-light.png#only-light)](gaia-dr4-rv-quality/figures/fig10-hot-light.png)
[![Figure 10](gaia-dr4-rv-quality/figures/fig10-hot-dark.png#only-dark)](gaia-dr4-rv-quality/figures/fig10-hot-dark.png)

*Figure 10. Hot stars. Left: this study minus DR4 against template temperature. Right:
members of open clusters relative to the cool members of the same cluster, each measurement
against its own cool members, with errors from resampling clusters; values read from Fig. 8
of the validation paper in grey.*

## Fields of view and focal plane

The pipeline removes velocity offsets per field of view and CCD row with a polynomial in
magnitude, fitted to the differences between its velocities and literature velocities and
applied to the wavelengths. The documentation shows the offsets before correction, which
reach 1 to 2 km/s at G_RVS 13 to 14 and are largest in CCD row 7, and states that the
correction removes them in the median and not star by star. The difference between the two
transits of a pair, following minus preceding field, tests what remains without any
reference. Its median is within 0.02 km/s from G_RVS 5 to 9 (−0.015 ± 0.002 at 9), −0.034 ±
0.003 at 10, −0.081 ± 0.004 at 11, −0.154 ± 0.006 at 12, −0.33 ± 0.01 at 13 and −0.39 ± 0.06
at 13.5 (Fig. 11). The weighted mean is smaller in size by 0.01 to 0.03 km/s from 10 to
12.5. The residual grows across the focal plane: at G_RVS 12 to 13 the median is −0.04 km/s
in CCD row 4 and −0.44 in row 7. At G_RVS = 12 it is small against the error of one transit
(3.8 km/s) and 22 percent of the error of a mean of 30 transits; it matters for averages
over many stars and wherever the two fields are compared. The residuals after correction are
not described in the papers.

The velocities of this study differ between the fields by −0.16 to −0.10 km/s (medians) at
G_RVS 8 to 11, where the published ones differ by at most 0.03. A possible cause, not
tested, is the centre of the line-spread functions: the two differ in shape, this study
convolves its templates with them as published, with the maximum at zero offset, and the
pipeline fixes the zero point of each field and row on literature velocities. On the same
pairs, the difference of this study minus that of the published velocities is −0.098 ±
0.005, −0.105 ± 0.004, −0.108 ± 0.005 km/s in the three magnitude bins from 8 to 11, −0.04 ±
0.01 at 11 to 12 and +0.03 ± 0.03 at 12 to 13. The offset of this study relative to the
published velocities is therefore not constant with magnitude, and at 12 to 13 the two
measurements show the same difference between the fields. A residual that both estimators
saw in the spectra would leave the paired difference at its bright value; a residual of the
published velocities alone would move it by the full residual. The measured change lies
between the two, and the correction of the pipeline is derived with its own estimator and
written into the wavelengths, so this comparison does not determine where the faint-end
residual arises.

[![Figure 11](gaia-dr4-rv-quality/figures/fig11-field-of-view-light.png#only-light)](gaia-dr4-rv-quality/figures/fig11-field-of-view-light.png)
[![Figure 11](gaia-dr4-rv-quality/figures/fig11-field-of-view-dark.png#only-dark)](gaia-dr4-rv-quality/figures/fig11-field-of-view-dark.png)

*Figure 11. Median velocity difference between the two fields of view for transits 106.6
minutes apart. Left: against magnitude, for the published velocities and for this study.
Right: by CCD row, in four magnitude ranges.*

## Faint end

**Validity.** The share of transits with a valid published velocity falls from 99.4 percent
at G_RVS 11.5 to 12 to 76 percent at 12.5 to 13 and 5 percent at 13.5 to 14 (table and Fig.
12, left). The flag separates discrepant velocities: of the invalid transits that carry a
velocity, 11 to 53 percent lie more than three errors from the star's median in this study,
against 2 to 8 percent of the valid ones brighter than G_RVS = 13.5. In the last half
magnitude, where 5 percent of the transits are valid, 26 percent of the valid velocities are
that far from the median. Stars of variable velocity are in both groups. A fit of this study
finds a minimum inside its window for nearly every transit, which is not evidence of a
correct velocity.

| G_RVS | transits | valid (%) | velocity published (%) | albireo minimum (%) | invalid, beyond 3σ (%) | valid, beyond 3σ (%) |
|---|---|---|---|---|---|---|
| 5 to 9 | 50,612 | 99.7 | 100.0 | 100.0 | 30 | 7 |
| 9 to 10 | 76,386 | 99.8 | 100.0 | 100.0 | 11 | 3 |
| 10 to 11 | 194,030 | 99.8 | 100.0 | 100.0 | 19 | 2 |
| 11 to 11.5 | 59,825 | 99.7 | 100.0 | 100.0 | 16 | 2 |
| 11.5 to 12 | 91,768 | 99.4 | 99.8 | 100.0 | 47 | 3 |
| 12 to 12.5 | 50,936 | 95.9 | 99.2 | 99.9 | 53 | 4 |
| 12.5 to 13 | 73,508 | 76.1 | 97.3 | 99.4 | 41 | 6 |
| 13 to 13.5 | 57,826 | 33.0 | 94.1 | 98.3 | 37 | 8 |
| 13.5 to 14 | 57,382 | 4.6 | 83.3 | 95.4 | 44 | 26 |

*Transits with spectra of stars cooler than 6750 K. The last two columns give the share of
published velocities more than three published errors from the median velocity of the star
in this study.*

**Outliers among valid velocities.** Pairs of valid transits that differ by more than five
times their combined error are 0.21 percent at G_RVS = 10, 1.1 at 12, 2.3 at 13 and 6.4 at
13.5 (Fig. 12, middle). Blomme et al. give a contamination below 1 percent to G_RVS = 13.2
after the outlier filter, with a different definition.

**Source velocities.** A velocity measured in this study on the mean of all spectra of a
star differs from the published source velocity by a dispersion of 0.26 km/s at G_RVS = 11,
0.40 at 12 and 1.0 at 13, below the published error in every bin, with 0.4 percent of the
stars beyond 10 km/s at 12 and 1.1 percent at 13.

[![Figure 12](gaia-dr4-rv-quality/figures/fig12-faint-light.png#only-light)](gaia-dr4-rv-quality/figures/fig12-faint-light.png)
[![Figure 12](gaia-dr4-rv-quality/figures/fig12-faint-dark.png#only-dark)](gaia-dr4-rv-quality/figures/fig12-faint-dark.png)

*Figure 12. The faint end. Left: share of transits with a valid published velocity, with any
published velocity, and with a minimum in this study. Middle: pairs of valid transits that
disagree by more than 5 and 10 published errors. Right: for source velocities from combined
correlation functions, the source velocity minus the median of the star's epoch velocities,
and each of the two minus APOGEE.*

## Conventions and flags

- **Doppler convention.** The papers do not state whether a velocity is cz or the
  relativistic or logarithmic shift. For 359 stars with |v| of 150 to 250 km/s the
  logarithmic velocity of this study differs from the published one by −0.105 ± 0.007 km/s
  relative to stars at rest. A published cz predicts −0.086 km/s, a logarithmic or
  relativistic velocity predicts zero. DR4 publishes cz. After conversion −0.027 ± 0.007
  km/s remains; stars of high velocity are mostly metal-poor, and the difference between the
  two measurements varies by more than this between classes of stars.
- **Systematic correction.** The column `rv_systematic_corr` is already contained in the
  wavelengths of the published spectra: the difference between the velocities of this study
  and the published ones follows it with a slope of +0.060 ± 0.008, where a correction
  applied to the published velocities alone would give a slope of magnitude 1. The small
  slope that remains is significant and was not followed up.
- **Deblended transits.** 16.7 percent of the transits used had a neighbouring spectrum
  removed. Their published errors are 1.14 to 1.25 times those of the clean transits of
  stars of the same magnitude, and their scatter in units of the error is larger in every
  magnitude bin (1.03 to 1.22 against 1.00 to 1.11). The product of the two gives a scatter
  larger by 21 to 29 percent, as the paper states (20 to 30 percent).
- **Grid of this study.** The fit of this study is exact between two integer shifts of a
  template sampled every 2 km/s and has a kink at each integer shift, so that 18 percent of
  the transits with a signal-to-noise ratio below 3 and 1.9 percent above 40 are returned
  exactly on a grid point. Such a transit is displaced by less than 1 km/s, half the step of
  the grid, against a median error of 7.6 km/s in the first group. In units of the formal
  errors the scatter of those transits is 0.86 against 1.13 for the others below a
  signal-to-noise ratio of 3, and 1.88 against 1.84 above 40.

## Statements of the DR4 papers against these measurements

Each row gives a statement, what this study measures, and a verdict. Values marked as read
were taken from a figure, with an uncertainty of 5 to 10 percent on logarithmic axes.

| statement | this study | verdict |
|---|---|---|
| Epoch precision better than 1 km/s to G_RVS = 10 (Blomme et al., Sect. 6) | published error of constant stars 0.73 km/s, their scatter 0.74; median published error of all stars 0.86 | confirmed |
| Precision curve, G_RVS 6 to 13.5 (read, Blomme et al., Fig. 15): 0.2, 0.36, 0.78, 3.1, 10.4 km/s at 6, 8, 10, 12, 13.5 | published error of constant stars 0.16, 0.30, 0.73, 3.4, 8.9; their scatter 0.16, 0.33, 0.74, 3.6, 10.6 | confirmed within 24 percent |
| Floor of the epoch error 0.14 to 0.15 km/s at G_RVS 3 to 7 (Blomme et al.) | median published error 0.155 at 5 and 0.156 at 6; pairs require 0.12 to 0.17 km/s at G_RVS 5 to 8 | confirmed |
| Epoch errors over-estimated at G_RVS 4 to 10; minor for the best reference stars, per-star statistic 0.86 to 0.90 at 8.25 to 10.5 (read, Blomme et al., Fig. 16) | same statistic 0.88 to 0.91 at 8.5 to 10.5; 0.94 expected for exact errors; after correction 0.93 to 0.96 and pairs 0.93 to 0.96 at 9 to 10.5; pairs 0.73 to 0.90 at 4 to 5 and 0.96 to 1.07 at 5.5 to 8.5 | confirmed at 4 to 7 percent, smaller than read |
| Same figure, all stars: 0.75 to 0.84 at G_RVS 7 to 10 (read) | all stars of this study 0.94 to 1.20 without correction | not reproduced |
| At the faint end the errors do not increase fast enough (Lobel et al.) | too small by 6 to 18 percent at 13 and 12 to 52 percent at 13.5, by statistic | confirmed, quantified |
| Unit-weight error 0.9 to 0.95 at 4000 to 6800 K, G_RVS 8.5 to 11; above 1.25 for hot stars (read, documentation Fig. 6.27) | pairs: 0.92 to 0.98 at 3700 to 6500 K; 1.17 to 1.69 above 7500 K | confirmed |
| Unit-weight error above 1.5 below 3700 K at G_RVS < 9 (read, documentation Fig. 6.27) | mission-long scatter 2.2 times the error (median published unit-weight error 3.0); pairs two hours apart 0.50, where the errors are too large | confirmed |
| Deblended transits 20 to 30 percent less precise, accuracy unaffected (Blomme et al.) | scatter larger by 21 to 29 percent (error ratio times scatter over error) | confirmed |
| Accuracy better than 0.05 km/s over most of the range (Blomme et al., Sect. 6) | +0.017 km/s against standards, −0.043 against APOGEE; offsets of +0.11 (F) to −0.32 (M) by spectral type | confirmed in the median |
| Offsets per field of view and CCD row removed in the median (documentation Sect. 6) | median of following minus preceding field within 0.02 km/s from G_RVS 5 to 9; −0.034 at 10, −0.081 at 11, −0.33 at 13 | confirmed to G_RVS 9 only |
| Gaia minus APOGEE rises by 0.15 km/s per dex of decreasing [M/H] (Fabricius et al.) | 0.10 ± 0.01 km/s per dex; 0.14 for dwarfs, 0.05 for giants | confirmed in sign, smaller |
| Hot stars: source velocity 0 to +1 km/s from references at 6000 to 10,000 K (read, Blomme et al., Fig. 8) | 16 A-type standards +0.99 ± 0.27 km/s; cluster members +0.4 ± 0.4 at 6500 to 7500 K, +0.6 ± 1.0 at 7500 to 9000 K | consistent |
| Source velocity brighter than G_RVS = 11 is the median of the valid epoch velocities (Sartoretti et al.) | identical for 96.2 to 99.9 percent of the stars | confirmed |
| Source errors: under-estimated by 1.6 in clusters, called inconclusive (Fabricius et al.) | scatter about standards (G_RVS 5.3 to 9.6) 1.43 times the source error; 1.26 with the median of each spectral type removed, 1.13 for F and G standards; about APOGEE 0.99 to 1.01 fainter than 12 | under-estimated by 13 to 26 percent for bright standards |
| Contamination below 1 percent to G_RVS = 13.2 after the outlier filter (Blomme et al.) | pairs beyond five errors: 1.1 percent at 12, 2.3 at 13 | different definition |

## Limitations

- The published epoch velocities cover 8.7 percent of DR4, in regions chosen by the
  positions of reference stars and not by any property of a velocity. Rare populations are
  thinly sampled.
- A star enters the first test with at least five valid transits. Fainter than G_RVS = 13
  most transits are invalid, and the statistics describe the transits that pass the filter.
- Epoch spectra were available for 23,752 of the 27,914 selected stars; stars with orbital
  solutions are nearly absent from the second test.
- The second measurement shares the spectra with the pipeline. It cannot detect an error of
  the wavelength scale or of the line-spread function that is common to a transit.
- The zero point of this study depends on its templates: relative to DR4 it runs from −0.12
  km/s (M dwarfs) to +0.23 (K giants) over the classes of cool stars and reaches 3.5 km/s
  for rapidly rotating A stars. Its velocities differ between the two fields of view by 0.10
  km/s more than the published ones at G_RVS 8 to 11, and its formal errors lack a floor.
- Statistic (a) tests the part of an error that is independent between two transits; an
  error common to both cancels in their difference.
- Stars of constant velocity are defined by ground-based surveys. A star that is constant in
  three APOGEE visits can vary over the years of the mission; statistic (a) does not depend
  on the selection, statistic (b) does. The error scaling of DR4 was calibrated on APOGEE
  DR17, so statistic (b) on APOGEE stars is not an independent test, and the zero point
  against APOGEE and the standards is partly built in.
- The cluster test of hot stars rests on 31 members of 4 clusters at 7500 to 9000 K, 52
  percent of them in one cluster. No B star enters it.
- Values of the papers read from figures carry the reading error; the reference sample of
  the validation figures is described in a technical note that was not available.

## Reproduction

All data are public and are read anonymously from the DR4 bulk repository. The reference
catalogues are placed in the work folder first. The bulk reader needs `pyarrow`; the other
scripts need albireo only.

```bash
python scripts/gaia_dr4_rv_quality_bulk.py plan
python scripts/gaia_dr4_rv_quality_bulk.py catalogue
python scripts/gaia_dr4_rv_quality_bulk.py select
python scripts/gaia_dr4_rv_quality_bulk.py spectra
python scripts/gaia_dr4_rv_quality_bulk.py epochs
python scripts/gaia_dr4_rv_quality.py templates .cache/gaia_dr4_rv_quality/sample.csv
python scripts/gaia_dr4_rv_quality.py measure .cache/gaia_dr4_rv_quality/sample.csv --jobs 8
python scripts/gaia_dr4_rv_quality.py collect .cache/gaia_dr4_rv_quality/sample.csv
python scripts/gaia_dr4_rv_quality_report.py reduce
python scripts/gaia_dr4_rv_quality_report.py analyse
python scripts/gaia_dr4_rv_quality_figures.py
python scripts/gaia_dr4_rv_quality_write.py
```
