# Velocity curves

This module evaluates, for every epoch, the chi-square of one template on a shared axis of
trial velocities, and writes the curves in a form that other codes read. A velocity
measured at one epoch keeps only the minimum and the curvature of such a curve. Where the
signal of an epoch is weak, as in a Gaia RVS transit fainter than G_RVS ≈ 13, the minimum
is poorly defined and the curve can have more than one. An orbit is then better fitted to
the sum of the curves at the velocities it predicts than to a table of minima. The
[DR4 radial-velocity report](../reports/gaia-dr4-rv-quality.md) measured the gain from such
a fit on constant stars, and nssvet tests published orbits against curves of this kind
(its ADR 0012).

## The statistic

At epoch $`j`$ and trial velocity $`v`$ the curve is the chi-square of the fit that
[`todcor`](todcor.md) makes with one template
([§10.1](../math.md#101-the-estimator)):

```math
\chi^2_j(v) = \min_{\boldsymbol c} \sum_p w_{jp} \left[ z_{jp} - a \left( R_j B_j T(\delta_j(v)) \, t \right)_p - \left( P_j \boldsymbol c \right)_p \right]^2
```

with $`z_{jp}`$ the normalized flux less one, $`w_{jp}`$ the inverse variances with the
masks applied, $`t`$ the template, $`B_j`$ the line-spread function, $`T`$ the shift,
$`R_j`$ the projection onto the epoch's own pixels, and $`P_j`$ an additive Chebyshev
polynomial of order `nuisance_order`. The amplitude $`a`$ is held at one (`scale="fixed"`,
the template at its own depth) or solved at every trial (`scale="free"`). A solved
amplitude bounds the curve by the chi-square of the polynomial alone, and it can be
negative, which fits the template as emission. `VelocityCurves.amplitude` records it.

The shift $`\delta_j(v)`$ is the exact inverse of the velocity that `todcor` reports. The
template's zero point `v_zero_kms` is composed in where it is known, and for topocentric
data the epoch's barycentric motion is removed. The chi-square is evaluated at that
fractional shift through the linear shift operator of the forward model
([§10.3](../math.md#103-exact-fractional-shifts-and-pixel-locking)), not at the integer
shifts of the template grid. Every epoch therefore has the same axis in either frame. At
the velocity that `todcor` reports for an epoch the curve equals its chi-square to 1e-9
(`tests/test_curves.py`).

The data are not resampled, and the weighted pixels are the same at every trial. A
velocity that would shift the template off its grid at a weighted pixel raises an error
rather than filling the pixel with continuum. The template grid must extend beyond the data
by the largest velocity of the axis (`LogGrid.covering(dataset, ..., v_margin_kms=...)`).
An epoch with fewer than eight weighted pixels, or fewer than its parameters plus two, has
no curve, and `status` records why.

## Weights and correlated noise

A curve is $`-2 \ln L`$ up to a constant per epoch only where the inverse variances
describe the noise and the noise is uncorrelated between pixels. The constant is the same
at every velocity of an epoch, so differences along the axis are what an orbit fit uses.
Absolute values compare epochs or templates only under the same weights and nuisance
polynomial.

For Gaia DR4 the archive's interpolation onto the published grid both correlates
neighbouring samples (lag-one coefficient 0.24) and overstates their variance (by a
factor 1/0.726). In a diagonal model the two nearly cancel with the published errors:
parameter errors are then within about 4%, and with the variance corrected by
`ERROR_SCALE` alone they would be 12-18% too small
([Gaia DR4 conventions](gaia_dr4.md#conventions-the-reader-applies)). A curve is a diagonal
chi-square, so `GaiaDR4Source.velocity_curves` keeps the published errors
(`error_scale=1.0`).

`reduced_chi2`, the minimum of each curve over its degrees of freedom, checks the weights.
It is near one where they describe the noise and the template fits. `contrast`, the rise of
a curve from its minimum to its maximum over the axis, is of order one or less for an epoch
that does not constrain the velocity within the axis. `at_edge` marks a minimum at the
first or last velocity, which the axis does not bracket.

## Files

`VelocityCurves.write(path)` writes a long table with one row per epoch and velocity, for
the epochs with a curve, in the epochs' order:

| column | content |
|---|---|
| `id_name` (`transit_id` for Gaia) | epoch identifier |
| `velocity` | trial velocity, km/s |
| `chi2` | chi-square less the epoch's minimum over the axis |
| `bjd` | epoch time as the dataset gives it |
| `flag` | the caller's flag (Gaia: deblended CCD spectra), where given |
| `amplitude` | solved amplitude, with `scale="free"` |

A path ending in `.gz` is compressed. A JSON description goes beside the table, at the same
path with `.json` in place of `.csv` or `.csv.gz`. It records what the table does not: the
axis, each epoch's minimum chi-square, null chi-square, pixel count, degrees of freedom and
status, the epochs left out before the call with their reasons, the template's broadening
and zero point, the settings, and the caller's metadata (for Gaia the source, the time
scale and the error scale). Identifiers are stored as decimal strings, so a 64-bit Gaia
`transit_id` keeps every digit. Floats are written with all their digits, and
`read_velocity_curves(path)` recovers the curves to rounding.

nssvet reads the table as `rvs_curves_<source_id>.csv.gz` in its epoch directory, through
the identifier, `velocity`, `chi2` and `flag` columns. The table has no `t_mjd` column, so
nssvet times the transits from its own Gaia epoch table, in TCB, by `transit_id`. The
`bjd` column is in TDB, 18 to 21 s earlier over the DR4 interval. nssvet requires a uniform
axis.

## Gaia DR4

```python
import numpy as np
import albireo as ab

source = ab.fetch_gaia_dr4(source_id)  # a GaiaDR4Source
curves = source.velocity_curves(template, np.arange(-150.0, 150.1, 1.0), nuisance_order=2)
print(curves.reduced_chi2, curves.excluded)
curves.write(f"epochs/rvs_curves_{source_id}.csv.gz")
```

`template` is an [`albireo.todcor.Template`](todcor.md) on a grid that covers the RVS
range at every velocity of the axis. `lsf_sigma_v=None` (the default) takes it to be at the
RVS resolution already, and `{ab.gaia_dr4.INSTRUMENT: ab.PER_EPOCH}` convolves an intrinsic
template with each epoch's declared width. The epochs are labelled by `transit_id`, the
transits with deblended CCD spectra are flagged, and every transit that
`GaiaDR4Source.dataset` leaves out (a duplicate, an unusable normalisation, contamination,
or one not requested) is listed in `excluded` with its reason.

The theory is in
[§10](../math.md#10-epoch-velocities-by-n-dimensional-correlation).

::: albireo.curves
