# Gaia DR4 epoch spectra

This module reads the RVS epoch spectra of Gaia DR4 (released 2 December 2026) and sets up
their analysis. One call retrieves everything an analysis of one source uses: the epoch
spectra, the double-lined transit velocities, the orbital solutions and the per-source
flags. Two more calls give an albireo `Dataset` and a `Disentangler` declared from the
published orbit. The module uses only the standard library to talk to the archive, and
every download is cached, so a source is retrieved once.

```python
import albireo as ab

star = ab.fetch_gaia_dr4(1605384768664712320)   # first call: a few minutes; then cached
print(star.summary())
dis = star.disentangler(light=(0.5, 0.5))       # orbit from the NSS solution
fit = dis.fit()
```

From the command line, `albireo fetch 1605384768664712320` retrieves the same source and
prints a `[[stars]]` entry for the [pipeline](pipeline.md) with the orbit filled in.
The [tutorial](../tutorials/gaia-dr4.md) works through a source end to end.

## What is retrieved

| Product | Service | Read into |
|---|---|---|
| `rvs_epoch_spectrum`: one spectrum per field-of-view transit (`has_epoch_rvs` > 0) | DataLink, `EPOCH_SPECTRUM_RVS` | `EpochSpectra` |
| `rvs_epoch_parameters_double`: the two velocities of each double-lined transit | DataLink, `EPOCH_PARAMETERS_RVS_DOUBLE` | `DoubleLinedVelocities` |
| `nss_two_body_orbit`: every orbital solution of the source | TAP | `NSSOrbit` |
| `all_source_flags`, `all_source_rvs`, `all_source_astrometry`, `all_source_photometry` | TAP | `GaiaDR4Source.info` |

The DataLink products are requested as `DATA_STRUCTURE=DATAMODEL_GAIA`, `FORMAT=csv`: one
row per transit with the arrays as cells, which the standard library reads. In the week
after the release a request for the spectra of 8 to 10 sources took 558-963 s, 56 to 107 s
per source with the wait of two to three minutes for the first byte included, and a
request for the double-lined table about 20 s per source. `datalink_tables` takes many
sources per request (50, the limit without an archive login), `prefetch` retrieves the
catalogue rows and both DataLink products of many sources in joint requests, and each
source is cached separately under `albireo.examples.cache_dir() / "gaia_dr4"`. A response without a table
is not cached.

## Conventions the reader applies

Each convention below is stated in the DR4 documentation (§25.18) or the DR4 RVS paper
(Sartoretti et al. 2026), and the ones marked *measured* were checked against the released
data.

**Wavelengths.** 961 samples, `846.0 + 0.025 i` nm, in vacuum: the grid of
`albireo.gaia.RVS_DR4_EPOCH`. The epochs are in vacuum angstrom.

**Frame.** The wavelength grid of each CCD spectrum was shifted by the transit's
barycentric correction before the CCDs were combined, so the spectra are in the
barycentric frame. The dataset is declared `frame="barycentric"` with `v_bary = 0`.

**Times.** `obs_time_rv` is the barycentric Julian date in TCB minus 2,455,197.5 d.
albireo's epochs carry BJD in TDB; `tcb_to_tdb` applies the defining relation of IAU 2006
Resolution B3. TCB runs ahead of TDB by 18.4 s at the start of the DR4 data and 21.1 s at
its end.

**Normalisation (measured).** Each CCD spectrum was normalised to its pseudo-continuum
before the combination, and the combined spectrum was divided by its median
(`normalisation_method = 3`). The data model assigns method 0 (not divided by the median)
to transits with double lines, but in a census of 1456 epoch spectra of 36 sources, 866
of them double-lined transits, every spectrum had method 3. The reader divides a
method-0 spectrum by its median so that every epoch would have the same scale, and leaves it
out if its median is not positive. A spectrum whose median was negative (`4`), or one of the
few normalised by mistake with a template (`2`), is left out.

**Duplicated transits (measured).** The archive publishes a few transits twice, under two
`transit_id` values with the same time, field of view, CCD row and flux (to 1e-7): three
pairs among the 59 transits of Gaia DR4 5257316501780040192, whose double-lined table marks
the second copy of each pair invalid. Counted twice, such a transit would have twice its
weight in a fit. `EpochSpectra.duplicates()` finds them, and the second copy is left out.

**Contamination.** A transit flagged `is_contaminated` contains the lines of a second
source at its own velocity, which the model has no component for, and is left out by
default (`contaminated=True` keeps it).

**The noise (measured).** The fluxes and the squared errors of the CCD spectra were
linearly interpolated onto the published grid before they were averaged. Interpolating a
squared error is not error propagation: an interpolated sample `(1 - f) x_i + f x_(i+1)`
has the variance `((1 - f)^2 + f^2) sigma^2`, two thirds of the published `sigma^2` on
average, and its neighbours share pixels with it. In the continuum of six sources of
G_RVS 6.8 to 9.9 the noise variance was 0.72 to 0.74 of the published one, the lag-one
correlation 0.23 to 0.27, and the correlation at lags two to five below 0.06. The dataset
therefore scales the published errors by `ERROR_SCALE` = 0.85 by default, and
`disentangler()` declares an AR(1) noise model with `NOISE_CORRELATION` = 0.24, the AR(1)
closest to the measured covariance. Without either, a fit's residual z-score RMS is about
0.86 rather than 1. The scale belongs with the AR(1) model: with a diagonal model
(`noise_correlation=None`) `disentangler()` and the pipeline keep the published errors,
whose overstated variance then offsets the correlation that model ignores; the parameter
errors are then within about 4%, and with the scaled errors they would be 12-18% too
small.

**The line-spread function.** The model's Gaussian width is `default_lsf_sigma_kms()`,
11.60 km/s: the nominal resolving power of 11,500 with the smoothing of the interpolation
onto the published grid added in quadrature.

## The double-lined velocities and the orbit

**Component order (measured).** `rvs_epoch_parameters_double` lists each transit's two
velocities in the order the RVS pipeline chose for that transit, which is not consistent
from transit to transit. For a source the NSS pipeline confirmed, `is_reordered` marks the
transits whose two components must be exchanged to follow the orbit, as the DR4 RVS paper
states (Sect. 6.1.1). The data model's description reads as though the exchange had been
made in the table; it has not. On Gaia DR4 1605384768664712320 the velocities as listed
miss the NSS orbit by 84 km/s rms, and with the 17 flagged transits exchanged they match it
to 0.7 km/s. `DoubleLinedVelocities.reordered()` makes the exchange, and
`GaiaDR4Source.velocity_table()` uses it. A few transits of some confirmed sources have no
flag (one to six of 26 to 72 in five of fourteen sources examined); their order is undefined,
and they are left out. Where the NSS pipeline did not confirm the source, every flag is
null, and `rv_orbit()` searches the period on a statistic that does not depend on the
order and then orders the components at that period.

**The orbital solution (measured).** In DR4 `t_periastron` is counted from
`gaia_source.ref_epoch`, J2017.5 in TCB (DR3 used J2016.0), and the solution type is in
`solution_type` and `subtype` (DR3 had `nss_solution_type`). With J2017.5 the NSS orbit
reproduces the published double-lined velocities of the source above; with J2016.0 it
misses them by 91 km/s rms (42 km/s with the better of the two orders at each transit).
In the NSS convention the primary is the more massive component, `K1 < K2`, the order in
which albireo declares components; where a solution
has `K1 > K2` (some SB2ScanAngleK1, AstroSpectroSB2 and EclipsingSpectroSB2 rows) the
declaration takes the smaller semi-amplitude first. `NSSOrbit` converts the epochs to
BJD in TDB and gives the conjunction in albireo's convention.

**Eclipsing solutions.** The 429 `EclipsingSpectroSB2` solutions publish `mass_ratio`
(`K1 / K2`) and leave `semi_amplitude_secondary` and `period_error` null; `NSSOrbit`
computes K2 from the mass ratio, and the period range is then 1e-4 of the period either
side. Their primary is the brighter star in G, and they are the only solutions with a
`g_luminosity_ratio`. ESA lists 686 eclipsing solutions whose two components must be
exchanged (Gaia DR4 known issues); all 104 of them among the `EclipsingSpectroSB2` rows
have `K1 > K2`. `light_fractions()` therefore gives the brighter fraction to the
component with the smaller semi-amplitude, which is correct for the listed solutions
without the list and assumes the brighter star is the more massive for the ten other
rows with `K1 > K2`.

**The declaration.** `orbit_declaration()` declares the period uniformly over ten
published errors either side (at least 1e-4 of the period), each semi-amplitude uniformly
over ±30% of the published value, and the eccentricity over
`[0, min(0.95, max(e + 0.1, e + 5 sigma_e))]`, started at the published elements. 0.95 is
the largest eccentricity the `Disentangler` accepts (`ecc_max`); a published `e` above it
cannot be reproduced, and a warning says so. The conjunction is declared about the
solution's (`t_conj="gaia"`, the default), within 0.05 P or half the phase distance to the
other component's conjunction, whichever is smaller, because the spectra do not determine
which star is which: exchanging the two components, with their light-scaled spectra and
their semi-amplitudes, and moving the conjunction to the other one fits equally well, and
the exchanged semi-amplitudes lie inside the ±30% ranges wherever the smaller
semi-amplitude exceeds 1/1.3 = 0.77 of the larger. The two conjunctions are half a period
apart on a circular orbit, and on an eccentric one at ω = 90° or 270°; at any other ω they
are closer on an eccentric orbit (0.019 P at e = 0.9 for ω = 0° or 180°), and the window
is narrower than ±0.05 P where that distance is below 0.1 P. `t_conj="scan"` locates the conjunction by albireo's phase scan
instead, which may exchange the names. The light fractions are an assumption the spectra
cannot check; `g_luminosity_ratio` (G band, eclipsing solutions only) is used where the
solution publishes it, and otherwise `light=` is required.

## Velocity curves

`GaiaDR4Source.velocity_curves(template, velocity)` returns the chi-square of one template
at every transit on a shared velocity axis ([`albireo.curves`](curves.md)), for orbit fits
to the spectra of stars too faint for a velocity per transit. The epochs are labelled by
`transit_id`, the transits with deblended CCD spectra are flagged, and every transit that
`dataset()` leaves out is recorded with its reason. A curve is a diagonal chi-square, so
the method keeps the published errors (`error_scale=1.0`) for the reason given under *The
noise* above.

## Calibrating a companion search

`dataset()` returns a `GaiaDR4Dataset`, a `Dataset` that also records the factor applied to
the published errors. Through it `detection_limit`, and `Disentangler.detection_limit`,
draws its companion-free and injected trials with the noise measured on DR4 spectra,
`ERROR_SCALE` times the published errors with the lag-one correlation `NOISE_CORRELATION`,
and with the primary's spectrum drawn in each trial from the posterior of the no-companion
fit (`GaiaDR4Dataset.calibration_draws`). The K₂ scan evaluates the diagonal noise model
only, so its dataset keeps the published errors (`dataset(error_scale=1.0)`), and the
drawn noise is then 0.85 of them. On 28 SB1 control sources, white draws at the published
errors left 5 controls above all 20 of their draws where 1.3 are expected, and DR4-like
noise about the posterior-mean templates gave a null that was too high; the default
combination was the only one tried that the controls did not reject
([benchmarks](../benchmarks.md)). `draw_noise_scale=None, draw_noise_correlation=None,
draw_templates="mean"` draws the trials the scan assumes instead. A dataset rebuilt from
the epochs is a plain `Dataset` and draws those.

## Validation

Fourteen double-lined sources were disentangled with the orbit declared from their NSS
solutions, under the AR(1) and the diagonal noise models, and the fitted elements were
compared with the published ones and, for six sources, with orbits from ground-based
spectra (five double-lined, one single-lined; `scripts/gaia_dr4_nss_check.py`,
[benchmarks](../benchmarks.md#gaia-dr4-epoch-spectra-against-the-nss-orbits-2026-12-07)).
On the nine sources whose lines separate by more than three resolution elements at the
observed transits, other than a contact binary, the semi-amplitudes agree with the NSS values within 1.9 combined standard
errors (by 0.08 to 0.73 km/s where the fit converged, up to 3.0 km/s where the NSS errors
are 1.6 to 3.3 km/s, and up to 1.2 km/s for two near-circular fits that stopped at the step
cap) and with the ground-based orbits of the three of them that have errors to 0.2 to
1.1 km/s; the formal errors of a bright source need a floor of a few tenths of a km/s. Where the lines
never separate by more than about two resolution elements at the observed transits, the
disentangled K and e can differ from the NSS values by several of their errors. A contact
binary, an eccentricity above 0.95, a solution from 16 transits and the period and
eccentricity of TYC 3257-628-1 (G_RVS 9.76) were not reproduced. With the conjunction
located by the phase scan instead, the identification of the stars was exchanged on one
source of the fourteen.

::: albireo.gaia_dr4
