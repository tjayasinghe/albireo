# Analyse Gaia DR4 epoch spectra

This page describes how to take a Gaia DR4 double-lined binary from its `source_id` to its
two component spectra, and how to compare the orbit the spectra give with the published
one. Gaia DR4 (2 December 2026) publishes one RVS spectrum per field-of-view transit
(`rvs_epoch_spectrum`, 6.9 billion spectra; epoch velocities only for G_RVS ≤ 12), the two
velocities of every transit with G_RVS ≤ 12 in which the RVS pipeline detected double lines
(`rvs_epoch_parameters_double`), and
orbital solutions (`nss_two_body_orbit`). On 7 December 2026 the archive held 8,387
double-lined solutions for sources with epoch spectra. None of the published products is a
component spectrum.

The executable starting point is
[`examples/16_gaia_dr4.py`](https://github.com/tjayasinghe/albireo/blob/main/examples/16_gaia_dr4.py):

```bash
python examples/16_gaia_dr4.py                    # Gaia DR4 1605384768664712320
python examples/16_gaia_dr4.py <source_id> --light 0.6 0.4
```

The figures of this page are drawn by
[`scripts/build_gaia_dr4_figures.py`](https://github.com/tjayasinghe/albireo/blob/main/scripts/build_gaia_dr4_figures.py).

!!! warning "Experimental"
    `albireo.gaia_dr4` is a client of a service released in December 2026, and its names may
    change while the release is new. Every convention the reader applies is listed with its
    source on the [API page](../api/gaia_dr4.md); the ones that could be checked against
    the released data were.

## The short version

```python
import albireo as ab

star = ab.fetch_gaia_dr4(1605384768664712320)   # a few minutes the first time, then cached
print(star.summary())
dis = star.disentangler(light=(0.5, 0.5))        # the orbit declared from the NSS solution
fit = dis.fit()
print(fit.summary())
```

No optional extra is needed: the archive is reached with the standard library, and every
table is cached on disk, so a source is downloaded once.

## 1. Choosing a source

`double_lined_targets` queries the archive for double-lined solutions whose source has epoch
spectra and epoch velocities (`has_epoch_rvs = 3`, G_RVS ≤ 12; every double-lined solution
has this level):

```python
rows = ab.gaia_dr4.double_lined_targets(grvs_max=9.0, period_range=(1.0, 100.0), limit=200)
for row in rows[:5]:
    print(row["source_id"], row["solution_type"], row["period"],
          row["semi_amplitude_primary"], row["semi_amplitude_secondary"],
          row["g_luminosity_ratio"], row["rv_nb_transits"])
```

Of the 8,387 solutions, 6,699 are `SB2`, 1,156 `AstroSpectroSB2`, 429
`EclipsingSpectroSB2`, 98 `SB2ScanAngleK1` and 5 `SB2ScanAngleK12`. Any source with epoch
spectra can be passed to `fetch_gaia_dr4`, including the double-lined sources the NSS
processing did not confirm (§6).

## 2. What one call retrieves

```text
Gaia DR4 1605384768664712320
  has_epoch_rvs = 3, rv_assumed_sb2 = True, fraction_double_lined = 0.9791667, external_apparent_grvs = 7.187205
  48 epoch spectra, 48 kept by default; normalisation_method counts {3: 48}, 0 contaminated
  47 double-lined transits, components ordered by the NSS orbit
  SB2/Elliptical: P = 4.00737 +- 6.76025e-06 d, K1 = 79.19 +- 0.13, K2 = 80.18 +- 0.13 km/s, e = 0.002 +- 0.001, gamma = -41.66 +- 0.07 km/s
```

`fetch_gaia_dr4` makes two TAP queries (the per-source flags and the orbital solutions) and
two DataLink requests (the epoch spectra and the double-lined velocities). In the week
after the release a request for the spectra of 8 to 10 sources took 9 to 16 minutes, one to
two minutes per source with the wait of two to three minutes for the first byte included,
and the double-lined table about 20 s per source. For many sources,
`ab.gaia_dr4.prefetch(ids)` makes one TAP query of each kind for all of them and retrieves
both DataLink products 50 sources per request (the limit without an archive login), caching
each source separately; `fetch_gaia_dr4` then reads the cache.

The source above, HD 127029, is a pair of near-twins on a 4.0-day circular orbit, G_RVS = 7.2, with 47 of
its 48 transits double-lined. It is the default of the example script.

## 3. Gaia's velocities and the order of the components

```python
import numpy as np

table = star.velocity_table()                     # albireo.todcor.VelocityTable
orbit = star.sb2_orbit                            # albireo.gaia_dr4.NSSOrbit
model = np.stack([orbit.radial_velocity(table.bjd, c) for c in (0, 1)])
print(np.sqrt(np.nanmean((table.velocity - model) ** 2, axis=1)))   # [0.69 0.76] km/s
```

`rvs_epoch_parameters_double` lists the two velocities of a transit in the order the RVS
pipeline chose for that transit, which is not consistent from transit to transit. For a
source the NSS pipeline confirmed, `is_reordered` marks the transits whose two components
must be exchanged to follow the orbit. The exchange has not been applied in the table. On
this source the velocities as listed miss the NSS orbit by 84 km/s rms; with the 17 flagged
transits exchanged, `velocity_table()` matches it to 0.73 km/s. A transit of a confirmed
source whose flag is null has no defined order and is left out.

DR4 counts `t_periastron` from `ref_epoch`, J2017.5 in TCB, where DR3 used J2016.0, and
`obs_time_rv` is the barycentric Julian date in TCB minus 2,455,197.5 d. `NSSOrbit` converts
both to BJD in TDB, the scale of albireo's epochs; with J2016.0 the orbit above would miss
the velocities by 91 km/s rms (42 km/s even with the better of the two orders at each
transit).

[![Figure 1](../reports/gaia-dr4/figures/fig02-conventions-light.png#gh-light-mode-only)](../reports/gaia-dr4/figures/fig02-conventions-light.png)
[![Figure 1](../reports/gaia-dr4/figures/fig02-conventions-dark.png#gh-dark-mode-only)](../reports/gaia-dr4/figures/fig02-conventions-dark.png)

*Figure 1.* Gaia's double-lined velocities of HD 127029 (Gaia DR4 1605384768664712320;
points) against its NSS orbit (lines), by phase from the superior conjunction of the
published primary on the orbit with `t_periastron` from J2017.5. (a) The two velocities of
each transit as listed, `radial_velocity_primary` in blue and `radial_velocity_secondary` in
orange; the 17 transits with `is_reordered` true are ringed, and at each of them the listed
primary lies on the orbit of the secondary. (b) With those transits exchanged, as
`velocity_table()` returns them: the primary in blue, the secondary in orange. (c) As (b),
with `t_periastron` counted from J2016.0 instead of J2017.5. The rms differences from the
orbit are 84, 0.73 and 91 km/s.

## 4. The dataset and its noise

```python
ds = star.dataset()
print(ds.summary())
```

```text
Dataset: 48 epochs, frame='barycentric'
  BJD_TDB 2456894.77657 to 2458845.66221 (span 1950.88564 d)
  instruments (1):
    RVS  48 epochs, 8460.00-8700.00 A, 46128 px, LSF sigma 11.598 km/s
  good pixels: 46064 / 46128 (99.9%)
```

The spectra are in the barycentric frame, in vacuum, on the 961-sample grid of 0.25 Å.
Transits flagged `is_contaminated` (a second source in the window) are left out unless
`contaminated=True`; `min_ccds=` sets the least number of CCD spectra a combined spectrum
must have; `region=` cuts the window and `mask=` gives zero weight to wavelength ranges, for
example the cores of the Ca II triplet in a chromospherically active star. The archive
publishes a few transits twice, under two `transit_id` values with the same time, field of
view, CCD row and flux (three pairs among the 59 transits of Gaia DR4 5257316501780040192);
the second copy is left out (`star.spectra.duplicates()`), and `star.spectra.reasons()`
gives the reason for every transit left out.

The published `flux_error` is not the noise of the published samples. The archive
interpolated the squared errors of the CCD spectra linearly onto the published grid, which
overstates the variance of an interpolated sample, and the interpolation correlates
neighbouring samples. In the continuum of six sources the noise variance was 0.72 to 0.74
of the published one and the lag-one correlation 0.23 to 0.27. `dataset()` therefore scales
the errors by `ERROR_SCALE = 0.85`, and `disentangler()` declares an AR(1) noise model with
`NOISE_CORRELATION = 0.24`. With the diagonal model (`noise_correlation=None`)
`disentangler()` keeps the published errors instead: their overstated variance then offsets
the correlation that model ignores. For the measured noise, the standard errors of a
continuum level, a line amplitude and a velocity under that model are within about 4% of
the true ones, whereas the scaled errors with a diagonal model would be 12-18% too small.
On the ten sources of the
[benchmarks](../benchmarks.md#gaia-dr4-epoch-spectra-against-the-nss-orbits-2026-12-07)
where the Laplace approximation is valid at both fits, the standard errors of K from the
two models differ by 0.3 to 13%.

## 5. Disentangling at the published orbit

```python
dis = star.disentangler(light=(0.5, 0.5))
fit = dis.fit()
print(fit.summary())
print(fit.orbit())
```

`disentangler()` declares the orbit from the double-lined NSS solution
(`orbit_declaration()`):

- the period uniformly over ten published errors either side of the published value (at
  least $`10^{-4} P`$), started at it;
- each semi-amplitude uniformly over ±30% of its published value;
- the eccentricity over $`[0, \min(0.95, \max(e + 0.1, e + 5\sigma_e))]`$, started at
  $`e`$, or held at zero for a circular solution (0.95 is the largest eccentricity the
  `Disentangler` accepts; a published $`e`$ above it is reported with a warning);
- the conjunction uniformly about the solution's, within 0.05 P or half the phase distance
  to the other component's conjunction, whichever is smaller;
- the more massive component (the smaller semi-amplitude) first, the order in which
  albireo declares components: the NSS order on this source ($`K_1 < K_2`$), and the
  published secondary first where a row has $`K_1 > K_2`$.

**The conjunction keeps the names on the right stars.** The spectra do not determine which
star is which. Exchanging the two components (their spectra, scaled by the light
fractions, and their semi-amplitudes) and moving the conjunction to the other one fits the
data equally well, and the exchanged semi-amplitudes lie inside the ±30% ranges wherever
$`K_1/K_2 > 1/1.3 = 0.77`$. albireo's phase scan (`t_conj="scan"`) can then end in either
identification. On this source the pipeline with the scan returned
$`K_\mathrm{primary} = 80.08`$ and $`K_\mathrm{secondary} = 79.29`$ km/s, the published
values in the reverse order. The declared conjunction excludes the exchanged solution,
whose conjunction lies half a period away on a circular orbit, and on an eccentric one
at $`\omega = 90`$° or 270°; at any other $`\omega`$ it lies closer on an eccentric orbit
(0.019 P at $`e = 0.9`$ for $`\omega = 0`$ or 180°). The window is therefore ±0.05 P
unless that distance falls below 0.1 P, which requires $`e`$ above 0.69 at
$`\omega = 0`$ or 180° and above 0.80 at $`\omega = \pm 45`$° (Figure 4a of the
[benchmarks](../benchmarks.md#which-star-is-which)).

**The light fractions are an assumption the spectra cannot check.** The likelihood depends
only on the products $`\ell_i d_i`$ ([§5.2](../math.md#52-light-ratio-line-depth)), so every
recovered line depth scales as $`1/\ell_i`$. Where the solution publishes
`g_luminosity_ratio` (a G-band ratio, published only by the eclipsing solutions),
`disentangler()` uses it; otherwise `light=` is required. Equal fractions are the natural
assumption for this pair of near-twins ($`K_1/K_2 = 0.988`$). For any other source, state
the value and report how the component spectra change across a plausible range.

[![Figure 2](../reports/gaia-dr4/figures/fig01-spectra-light.png#gh-light-mode-only)](../reports/gaia-dr4/figures/fig01-spectra-light.png)
[![Figure 2](../reports/gaia-dr4/figures/fig01-spectra-dark.png#gh-dark-mode-only)](../reports/gaia-dr4/figures/fig01-spectra-dark.png)

*Figure 2.* The fit of this section, with light fractions of 0.5 and 0.5. Top: the spectrum
of the transit at which the fitted velocities of the two stars differ most, by 160 km/s
(grey), and the model at the best fit. Bottom: the two component spectra on the model grid,
at the systemic velocity of the NSS solution (−41.7 km/s), with one standard deviation
(band); the secondary is offset by −0.55. Below about 8457 Å and above about 8703 Å no
transit covers the model grid: there the component spectra remain at the continuum, the mean
of the prior, and the band is about six times as wide as in the middle of the grid. The
residual z-score RMS of the fit is 1.00.

The fitted elements of this source and of thirteen others are compared with the NSS solutions
in the [benchmarks](../benchmarks.md#gaia-dr4-epoch-spectra-against-the-nss-orbits-2026-12-07).

## 6. A source without an orbital solution

About three quarters of the 31,222 sources with `rv_assumed_sb2` (ten or more double-lined
transits) have no double-lined NSS solution. Their `is_reordered` flags are all null, so the order of the two
velocities is undefined in every transit. `rv_orbit()` searches the period on a statistic
that does not depend on the order (`find_period(..., swap_invariant=True)`, with one
harmonic and with two), tries each of the four highest peaks of each search and twice each
of them, orders the components at each trial period (`assign_components`), and keeps the
Keplerian with the lowest reduced chi-square. At each trial period an epoch whose velocity
lies more than five times the robust scatter off the fitted orbit is left out and the fit
repeated once, before the trials are compared: the RVS pipeline marks a few velocities
valid that no orbit fits, and one of them can otherwise favour an alias. The result declares the
disentangler in place of the NSS solution:

```python
orbit = star.rv_orbit()                        # albireo.rvorbit.RVOrbit, smaller K first
dis = star.disentangler(light=(0.6, 0.4), source=orbit)
```

For a source with an NSS solution, `rv_orbit()` fits the ordered table starting from the
published period, which is fitted with the other elements; the comparison of the two is a check on the published solution. The light fractions
of a solution's `g_luminosity_ratio` apply to an orbit fitted with `rv_orbit()` as well.

## 7. Many sources

```bash
albireo fetch 1605384768664712320
```

The command retrieves the source and prints a `[[stars]]` entry for the
[pipeline](pipeline.md) with the orbit, the eccentricity range, the conjunction and the
semi-amplitude ranges filled in from the solution:

```toml
[[stars]]
name = "Gaia DR4 1605384768664712320"
gaia_dr4 = 1605384768664712320
region = [8460.0, 8700.0]        # the RVS grid, vacuum Angstrom
period = [4.0069683, 4.0077698]  # NSS SB2/Elliptical: 4.007369 +- 6.8e-06 d
ecc = [0.0, 0.102]               # e = 0.00171
t_conj = [2457938.20135, 2457938.60209] # BJD TDB, the solution's conjunction +- 0.05 P: keeps which star is which
noise_correlation = 0.24         # the resampling onto the grid

[[stars.components]]
name = "primary"
light = 0.5                      # PLACEHOLDER, not a measurement: no luminosity ratio is published; or light = "measure" with a [labels] library
k = [55.43, 102.9]               # K = 79.19 km/s

[[stars.components]]
name = "secondary"
light = 0.5
k = [56.13, 104.2]               # K = 80.18 km/s
```

The `gaia_dr4` key replaces `spectra`: the pipeline reads the cached spectra, declares the
RVS width (`default_lsf_sigma_kms()`, 11.60 km/s), and applies `ERROR_SCALE` where
`noise_correlation` declares a nonzero or fitted correlation for RVS (with none, with 0, or
with a table that has no RVS entry, the published errors). The `region` line overrides
a region of `[analysis]` meant for other spectra, and where the eccentricity range reaches
above the pipeline's default of 0.5 the entry adds `ecc_max`. Replace the placeholder light
fractions before running `albireo run`. Where a source has no NSS solution but at least six
double-lined transits, the entry is filled from `rv_orbit()` if that orbit is plausible (a
reduced chi-square of at most 20, and $`K_1 + K_2`$ at most 1.5 times the largest
separation of the two velocities measured); otherwise, and with fewer transits, it reads
`period = "search"`.

`albireo fetch` takes several source identifiers at once and retrieves them in joint
requests, 50 sources per request, before it prints their entries.

## 8. Assumptions and limitations

**Light fractions.** As in §5. Every summary and pipeline report repeats the declared
values under the assumptions.

**The line-spread function.** The model convolves with a Gaussian of 11.60 km/s, the
nominal resolving power of 11,500 with the smoothing of the interpolation onto the published
grid added in quadrature. The LSFs published with DR4 differ between the two fields of view
and have broad wings. Measured against the published single-lined velocities, one Gaussian
for both fields of view leaves velocity offsets of 0.2 to 0.4 km/s between transits of the
two fields; albireo has no per-transit velocity offset, so this enters as a small
transit-dependent error, below the semi-amplitude errors of most double-lined solutions.

**Contamination and activity.** Contaminated transits are left out by default. Emission in
the Ca II triplet is not in any template; `mask=` removes it.

**Epoch coverage.** The DR4 epochs span 66 months (July 2014 to January 2020), with a few
tens of transits per source, spaced unevenly by the scanning law. A period long compared
with the span is poorly constrained by any method.
