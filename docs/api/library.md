# Synthetic spectral libraries

A library is a published grid of synthetic spectra (BOSZ, TLUSTY, POLLUX, PHOENIX) reduced
to the four quantities a label fit needs: the node labels, the normalized flux at each
node, the continuum at each node, and the wavelength scale on which they are defined.
albireo reads grids computed elsewhere and stores their citations. It contains no line
list and no radiative transfer.

Two requirements are stricter than usual, because the alternative in each case fails
without warning.

**The wavelength medium is a required field with no default.** Air and vacuum wavelengths
differ by about 83 km/s across the optical, the same order as the orbital semi-amplitudes
albireo measures, so a library on the wrong scale gives a precise but wrong answer rather
than a slightly worse fit. Upstream documentation is not a reliable source: BOSZ 2017 was
vacuum throughout and BOSZ 2024 is air above 200 nm, under the same name.
`line_core_medium` therefore measures the convention from the spectra, and the ingest
paths use it to verify a declaration rather than to supply one.

**Interpolation is in flux, not in model atmospheres.** On the 250 K / 0.5 dex spacing
that BOSZ uses, Mészáros & Allende Prieto (2013) measured 0.19% scatter when interpolating
atmospheres, against 0.051% when interpolating fluxes linearly and 0.031% with a cubic. A
Payne-style neural emulator reaches about 0.1%. On a well-sampled grid the differentiable
cubic used here is therefore the more accurate option, with no training cost and no weights
to host. Whether this holds for a particular grid is measured by `crossval_library`.

`library_interpolator` selects its method from the grid's geometry: a separable
Catmull-Rom cubic on a complete axis product, and barycentric interpolation over a Delaunay
triangulation when physical limits have removed corners of the grid, as they have for every
public OB library. Along an axis of unequal steps the cubic takes the tangent at a node
from the parabola through the node and its two neighbours, which equals the Catmull-Rom
tangent where the steps are equal, so it stays exact on linear data
([§9.3](../math.md#93-interpolation-of-the-spectral-grid)). The cubic reproduces a node
bit-for-bit, because at a node the weights are exactly 1 and 0. The simplex path
reproduces one to rounding, because its weights are an affine transform of the point. Its
error is machine epsilon times the spread of the spectra across the simplex, at the ulp
level for a library whose neighbouring nodes are alike. Either error is far below what the
data can distinguish, so the warm-start node scan in [`albireo.match`](match.md) and the
continuous fit can be compared directly.

The two methods are not equivalent for the fit that follows. The simplex interpolant is
piecewise linear, and on a lattice with a piece removed the triangulation is arbitrary, so
the objective has kinks along simplex faces where a gradient method stops. On a perfect
spectrum drawn from the BOSZ grid, the label fit under the simplex path ended 20 to 150 K
from the true temperature with a chi-square above that of the true labels, while the cubic
path recovers them. BOSZ lacks one model in its FGK box, (5750 K, log g 3.0, [M/H] −0.75),
and one gap removes the grid's box structure. `ingest_bosz` therefore fills a missing node
that two published neighbours bracket along one axis by linear interpolation between them
(metallicity first, then gravity, then temperature). It records the node and the rule in
`meta["filled_nodes"]`, and the summary and the label report name the node. A node with no
neighbours across it, a corner, is still dropped. A fit within one grid step of a filled
node depends partly on that interpolation.

## The library's own resolving power

A published grid is not an intrinsic spectrum: every BOSZ entry in the registry is the
R = 20,000 file, or the R = 50,000 file for the two `-r50000` entries, so each line is already
broadened by a Gaussian of $`\sigma_{\mathrm{lib}} = c/(R\, 2\sqrt{2\ln 2})`$, 6.37 or
2.55 km/s. A comparison that convolves such a template with the whole instrument profile
broadens it twice, and the fitted *v* sin *i* absorbs the difference. On the D65 Gaia RVS
benchmark this put *v* sin *i* at the lower bound of its prior on 6 of 24 components.
`SpectralLibrary.resolving_power` therefore reports the value, and the label fit applies only
the quadrature width $`\sqrt{\sigma_{\mathrm{inst}}^2 - \sigma_{\mathrm{lib}}^2}`$ wherever it
convolves a template ([§9.2a](../math.md#92a-comparing-in-the-epoch-space)). A library at or
below the instrument's resolving power cannot be brought to it by any convolution. The
comparisons against the disentangled components reject it, and the epoch comparison rejects
it unless the epochs are smoothed to the library's resolution instead
(`Fit.match_labels(..., smoothing="auto")`, [§9.2b](../math.md#92b-epochs-sharper-than-the-library)),
which the pipeline's label stage does by itself.

The property reads `meta["resolving_power"]`, the key to set on a manually built library,
and otherwise `meta["resolution"]`, which `ingest_bosz` records:

| source | `resolving_power` |
|---|---|
| `fetch_library` / `ingest_bosz`, the `bosz2024-*` entries | 20,000, or 50,000 for the two `-r50000` entries, preserved through the cache, `wave_range=`, `sliced`, `in_medium` and `resampled_to` |
| `fetch_library` / `ingest_tlusty`, the `tlusty-bstar2006-*` entries | 20,000: the intrinsic upstream spectra are convolved to it at ingest, and `meta["resolution"]` records it |
| `pollux-ob-smc24`, built manually (`ingest_pollux` raises) | `None` unless the builder sets `meta["resolving_power"]`, which it should |
| `albireo.simulate.synthetic_library` and any library declaring neither key | `None`: an intrinsic grid |

A value that is not a finite positive number raises an error and is not read as intrinsic.

## Obtaining a grid

`fetch_library` builds a named library on first use and caches it, so the download occurs
once per machine:

```python
import albireo as ab

ab.library_names()
# ['bosz2024-cool-rvs', 'bosz2024-fgk-r20000', 'bosz2024-fgk-r50000', 'bosz2024-fgk-rvs',
#  'bosz2024-hot-r20000', 'bosz2024-hot-r50000', 'bosz2024-hot-rvs',
#  'bosz2024-lateb-r20000', 'bosz2024-lateb-rvs', 'pollux-ob-smc24',
#  'tlusty-bstar2006-r20000', 'tlusty-bstar2006-rvs']

ab.library_info("bosz2024-fgk-r20000")["licence"]   # check the licence before downloading
library = ab.fetch_library("bosz2024-fgk-r20000")   # ~621 MB once, ~51 MB cached
```

The cache is under `albireo.examples.cache_dir()`, and `$ALBIREO_DATA_DIR` redirects
it, which is also how a shared or pre-populated directory is used on a cluster. Narrowing
the band with `wave_range=` is supported. Widening it raises an error, because the
registered band is what was downloaded and returning a narrower band than requested would
be a silent failure.

| name | grid | coverage | band | nodes |
|---|---|---|---|---|
| `bosz2024-fgk-r20000` | BOSZ 2024, MARCS, R = 20,000 | Teff 4000–7000 K (250 K), log g 3–5 (0.5), [M/H] −1→+0.5 | 4000–7000 Å | 455, one filled |
| `bosz2024-fgk-rvs` | the same nodes | as above | 8350–8850 Å, the Gaia RVS window | 455, one filled |
| `bosz2024-fgk-r50000` | BOSZ 2024, MARCS, R = 50,000 | as `bosz2024-fgk-r20000` | 4000–7000 Å | 455, one filled |
| `bosz2024-hot-r20000` | BOSZ 2024, MARCS + ATLAS9, R = 20,000 | Teff 7000–10,000 K (250 K), log g 3.5–5 (0.5), [M/H] −1→+0.5 | 4000–7000 Å | 364, all published |
| `bosz2024-hot-r50000` | BOSZ 2024, MARCS + ATLAS9, R = 50,000 | as `bosz2024-hot-r20000` | 4000–7000 Å | 364, all published |
| `bosz2024-hot-rvs` | the same nodes | as above | 8350–8850 Å, the Gaia RVS window | 364, all published |
| `bosz2024-lateb-r20000` | BOSZ 2024, ATLAS9, R = 20,000, LTE | Teff 10,000–16,000 K (500 K), log g 3–5 (0.5), [M/H] −1→+0.5 | 4000–7000 Å | 455, all published |
| `bosz2024-lateb-rvs` | the same nodes | as above | 8350–8850 Å, the Gaia RVS window | 455, all published |
| `tlusty-bstar2006-r20000` | TLUSTY BSTAR2006, non-LTE, solar, convolved to R = 20,000 | Teff 15,000–30,000 K (1000 K), log g 3–4.75 (0.25), [M/H] = 0 fixed | 4000–7000 Å | 128, all present |
| `tlusty-bstar2006-rvs` | the same nodes | as above | 8350–8850 Å, the Gaia RVS window | 128, all present |
| `pollux-ob-smc24` | POLLUX, CMFGEN, non-LTE | Teff 23–55 kK, log g 2.5–4.5, [M/H] = −0.73 fixed | 3850–4650 Å | 915 |

BOSZ 2024 (Mészáros et al. 2024) and POLLUX (Palacios et al. 2010) are CC BY 4.0. TLUSTY
BSTAR2006 (Lanz & Hubeny 2007) is not: its terms allow non-commercial use and forbid
redistribution without the authors' permission (see the section on it below).
`library_info` gives the terms and the citation of each.

**BOSZ builds automatically; POLLUX does not.** BOSZ's URLs on MAST are deterministic, so
`ingest_bosz` constructs them, downloads the shards in parallel, keeps the raw files so that
another band can be cut without a new download, and slices to the registered band. POLLUX
serves its collections through a form that posts to `/download/`, so there is no stable URL
to fetch. `ingest_pollux` raises an error stating this rather than parsing a file format
that has not been examined. TLUSTY BSTAR2006 is one archive file per composition, which
`ingest_tlusty` fetches, checks against a pinned size and SHA-256, and reads without
extracting it.

**Integrity of a cached build.** A cached build is verified on every load against a digest
taken over the arrays. The digest is therefore reproducible across machines and independent
of how the `.npz` was compressed, and two users can compare `meta["content_sha256"]` to
confirm they built the same library. The assembled spectra have their medium measured and
checked against the registry's declaration. A disagreement raises an error and is not
reconciled. A registry-level pin published under a DOI is not yet in place. BOSZ was
recomputed on 2025-09-25 to correct its hydrogen lines and OH⁺ strength without a change of
name, so the build date is recorded in `meta["retrieved"]`, and an older build is a
different calculation.

**A library read from a file is read-only.** `fetch_library` (with or without
`wave_range=`), `load_library` and `albireo.simulate.synthetic_library` return arrays that
cannot be written to, and `SpectralLibrary.replace` makes a changed copy. For such a library
`resampled_to` returns the same object for the same grid and medium, and
`library_interpolator` builds its interpolator once per method, so rendering many
templates on one grid resamples the library once (0.012 s for two templates of the RVS
box, against 0.16 s when each resamples it). The results kept per library are the most
recently used, up to 96 MB: a simulation grid and a template grid of the Gaia RVS band,
and no optical grid of 20,000 pixels. A library built from arrays that can be written to
is resampled on every call.

**Library files are read without unpickling.** Unpickling a file can execute code, and a
library cache can be a shared directory, so `load_library` reads every file with
`allow_pickle=False`. `save_library` stores the label names as text. A file written by an
earlier version stores them as a pickled object array and raises an error until it is
converted once, with its label axes in order:

```python
ab.save_library(ab.load_library(path, label_names=("teff", "logg", "mh")), path)
```

The cached builds of the registry need no conversion.

## Above 7000 K: the hot box

`bosz2024-hot-rvs` and `bosz2024-hot-r20000` cover Teff 7000 to 10,000 K in 250 K steps,
log g 3.5 to 5.0 in 0.5 dex, and [M/H] −1.0 to +0.5 in 0.25 dex. All 364 nodes are
published at the composition the registry pins, checked against the archive's index on
2026-09-10, so nothing is filled or dropped and the cubic applies without the filled-node
caveat. The temperature axis continues the FGK box's 250 K spacing and does not reach the
step changes BOSZ's grid has at 4000 and 12,000 K, so the Catmull-Rom weights, written in
their uniform-parameter form, are valid over the whole range. The lower gravity limit of
3.5 is set for the main sequence, since an A or early-F dwarf has log g between 3.9 and
4.3. It also keeps the MARCS part of the box plane-parallel, the geometry ATLAS9 uses, so
the spherical-to-plane-parallel step inside the FGK box's log g axis does not occur in this
one.

The box is not a continuation of the FGK library. Five of its properties affect the
meaning of a velocity or a label taken from it.

**A boundary between two model-atmosphere codes.** MARCS supplies the box to 8000 K and
ATLAS9 from 8250 K, on different solar abundance scales (Grevesse et al. 2007 below,
Asplund et al. 2005 above). Mészáros et al. (2024) measure the two families as differing by
about half a percent in flux between 350 and 1000 nm at 8000 K, and give no recommendation
on interpolating across them. The overlap spectra exist to quantify the difference, not to
blend it. A cubic stencil spanning 7750 to 8500 K mixes the two codes into one tangent, so
a temperature within one grid step of 8125 K depends on that mixture. A smooth flux offset
divides out of the normalized spectrum and is absorbed into `log_continuum`. The boundary
should therefore be expected to affect the light ratio, which `rvs_light_ratio` takes from
`log_continuum`, before it affects the velocities. The half a percent is a flux difference
over 350 to 1000 nm and is not a measurement in the RVS band or after normalization. The
7500 to 8000 K overlap publishes both families at the same parameters, so the difference
can be measured directly.

**The Ca II triplet and the Paschen series.** Between 5000 and 10,000 K the triplet's line
depths fall from 0.66–0.72 to 0.34–0.47 while Paschen 12, 14 and 16 deepen to 0.33, 0.21
and 0.10. Five Paschen members lie inside albireo's `RVS_BAND` of 8460 to 8700 Å, at 8467,
8502, 8545, 8598 and 8665 Å in air. Two of them are blends: P15 at 8545.4 Å is 3.3 Å from
Ca II 8542.09, and P13 at 8665.0 Å is 2.9 Å from Ca II 8662.14. Above roughly 8000 K a
velocity measured in this band is therefore a hydrogen-line velocity with a calcium blend
rather than a metal-line velocity. Hydrogen lines are broad and pressure sensitive, so the
velocity and the gravity are correlated, which they are not for an FGK star.

**Rotation exceeds the RVS resolution element.** `RVS_RESOLVING_POWER` is 11,500, which is
26.1 km/s FWHM, or 11.1 km/s of Gaussian $`\sigma`$. A field A star rotates at 100 to
200 km/s, four to eight times that width. At $`v \sin i = 150`$ km/s the rotational
half-width at 8542 Å is 4.3 Å, so the profile spans 8.5 Å and the Ca II and Paschen pair,
3.3 Å apart, is not resolved within it. `_draw_vsini` in
[`albireo.population`](gaia.md#populations) draws rotation above the Kraft break from a
log-normal around 40 km/s, which is an F-star rate. For A stars this rate is too low, and a
population drawn with it understates the difficulty of this box.

**Unquantified LTE error.** Every BOSZ 2024 spectrum assumes LTE. The paper stops the grid
at 16,000 K because ATLAS9 has no NLTE, gives no estimate of the LTE error below that, and
does not discuss the Ca II triplet. For cool stars the 3D non-LTE radial-velocity
correction on the triplet reaches about 0.25 km/s typically and 1 km/s in outliers at RVS
resolution (Lagae, Amarsi & Lind 2025), a lower limit on the error of any LTE template. The
literature the registry cites has no equivalent number for A stars. The ATLAS9 half is also
untested against data. The paper's CALSPEC comparison reaches only 9420 K, and its one
quantified statement about the hot models compares model with model: a 10 to 15 per cent
flux change from BOSZ 2017 near the Paschen jump above 10,000 K, which affects
`log_continuum` at the top of the box more than the normalized flux. Every ATLAS9 node in
the grid is published, so that half is the complete one, but completeness does not imply
reliability.

**The recomputation date is not settled for these shards.** BOSZ 2024 was recomputed on
2025-09-25 to correct the hydrogen lines and the OH⁺ band strength. The archive's shards
for this box have Last-Modified dates in April and May 2025, before that date, while their
directories were rewritten in late September. The correction replaced an eight-level
hydrogen atom, which has no transition from $`n \geq 9`$, and $`n \geq 9`$ is the crowded
end of the Paschen series inside this band. The MAST README limits the defect to
wavelengths above 5.8 μm, which is hard to reconcile with this. A build should be checked
on the high Paschen members before the band above 8000 K is relied on.

Both entries request the same 364 shards, 532 MB, so a machine that builds one and then the
other downloads them once. The built caches are 4 MB for the RVS slice and 41 MB for the
optical, and the raw shards are retained unless `ingest_bosz(..., keep_raw=False)` is used.

```python
library = ab.fetch_library("bosz2024-hot-rvs")   # ~532 MB once, ~4 MB cached
ab.library_info("bosz2024-hot-rvs")["caveats"]   # the same statements, beside the numbers
```

One run uses one library, so a benchmark or a pipeline configuration selects the box that
matches its sample. `python scripts/gaia_rvs_benchmark.py --library bosz2024-hot-rvs`
includes the catalogue systems above 7000 K and leaves out the cool ones.

## Above 10,000 K: the late-B box

`bosz2024-lateb-rvs` and `bosz2024-lateb-r20000` continue the hot box from 10,000 K to
16,000 K, the top of BOSZ 2024. Mészáros et al. (2024) end the grid there because ATLAS9
has no NLTE. Both entries request the same 455 nodes: Teff 10,000 to 16,000 K in 500 K
steps, log g 3.0 to 5.0 in 0.5 dex, and [M/H] −1.0 to +0.5 in 0.25 dex. BOSZ publishes
250 K steps below 12,000 K and 500 K steps above, so every second node is taken below
12,000 K and the temperature axis is uniform, as the Catmull-Rom weights require. Above
12,000 K BOSZ publishes no gravity below 3.0, which sets the lower edge of a complete box.
All 455 nodes are published, all are ATLAS9, and the bottom row is the top row of the hot
box, so the two boxes meet at 10,000 K in one model family. The shards total 687.8 MB, and
the caches are 4.9 MB for the RVS slice and 51.4 MB for the optical.

```python
library = ab.fetch_library("bosz2024-lateb-rvs")   # ~688 MB once, ~5 MB cached
```

**Interpolation error.** `crossval_library` holds out every second node on each axis of five
or more values, so the temperature step doubles to 1000 K and the log g step to 1.0 dex. The
rms error in normalized flux is 0.21% in the RVS band and 0.093% in the optical for the
cubic, against 0.30% and 0.15% for the linear interpolant. It is largest at 10,000 to
11,000 K (0.30% to 0.34% in the RVS band), where the metal lines still change fastest with
temperature, and falls to 0.13% to 0.16% above 14,000 K. These are errors at twice the
box's spacing, so the error at the box's own nodes is smaller. The script
`scripts/bosz_lateb_checks.py` prints these numbers and the line measurements below.

**The Paschen series fills the RVS band.** From 10,000 to 16,000 K at log g 4.0 the depth
of Ca II 8542 falls from 0.45 to 0.16, while P13 falls only from 0.28 to 0.16 and P12 from
0.33 to 0.20. Ca II 8498, 8542 and 8662 lie within 4.5 Å of P16, P15 and P13, so a velocity
from this band is a hydrogen-line velocity. The Stark wings of neighbouring members meet:
no pixel of `RVS_BAND` is within 1% of the continuum at 10,000, 12,000, 14,000 or
16,000 K, the flux between members peaks at 0.96 to 0.99, and the mean depth of the band
is 8.6% at 10,000 K and 4.7% at 16,000 K. Any continuum correction on the scale of the band
removes part of these wings, and the wings carry log g.

**The Balmer wings are wider than the default renormalization knots.** In the optical,
H-delta to H-alpha stay 1% below the continuum to 31–37 Å from their centres at
16,000 K and to 47–63 Å at 10,000 K. `Fit.renormalize_epochs` places its knots every
12 Å by default. In a closed loop on two simulated late-B pairs at 4280–4520 Å and
R = 10,000 (`scripts/bosz_lateb_closed_loop.py`), the correction applied to exactly
normalized epochs moved the fitted log g up to 0.205 dex from the truth, against at most
0.013 dex without it. Excluding H-gamma to 50 Å still left 0.090 dex, while knots every
100 Å (`scale_angstrom=100`) left at most 0.008 dex. Such epochs should be renormalized
with knots wider than the wings, or not at all.

**Everything is LTE.** BOSZ 2024 combines ATLAS9 atmospheres with Synspec spectra computed
through Synple. The published non-LTE studies of B stars at these temperatures find the
hydrogen wings close to LTE at log g of 3.5 and above, with LTE placing log g slightly
high. They find He I 5876 and 6678 not reproducible in LTE from about 15,000 K, Mg II
4481 strengthened by non-LTE (abundance corrections of −0.16 to −0.36 dex at 10,400 to
17,500 K; Alexeeva et al. 2018), the non-LTE corrections of Si II 6347 and 6371 changing
sign near 13,000 to 14,000 K (Mashonkina 2020), and Ca II overionized above about 9000 K
(Sitnova et al. 2018), so an [M/H] that follows the triplet comes out low. No non-LTE grid
covers 10,000 to 15,000 K on a regular grid: the TLUSTY B-star grid and the PoWR OB grids
begin at 15,000 K, and the POLLUX OB grids at 23,000 K. Where the box overlaps the TLUSTY
entries of the next section, at 15,000 and 16,000 K, their non-LTE spectra fitted with
this box come out 0.19–0.28 dex high in log g in the optical and 746–2163 K cool in the
RVS band. `library_info(name)["caveats"]` gives these statements with the numbers above.

**Closed loop.** `scripts/bosz_lateb_closed_loop.py` simulates three late-B SB2s from the
box (12,300 to 15,800 K, v sin i 100 to 250 km/s, P = 4.5 d), disentangles them and fits
their labels in the epoch comparison. In the optical (4280–4520 Å, R = 10,000, S/N 150,
20 epochs), a fit in the right basin recovers Teff to 50 K and log g to 0.013 dex, and the
label fit's Chebyshev nuisance changes log g by at most 0.005 dex. The disentangled
component spectra exchange smooth flux, and with it the fainter star's wings, as a near
constant that cancels in the composite. An equivalent width or a template comparison on
one component alone is therefore biased, while the epoch comparison is not. For one pair,
whose 250 km/s primary carries 79% of the light, the default semi-amplitude scan chose a
basin of lower posterior density than the one around the truth. In the RVS band (the DR4
epoch product, 36 transits, S/N 80) none of the three pairs was disentangled. The two
stars' broad hydrogen profiles largely cancel in the composite as they move in antiphase,
and for one pair the posterior prefers a single static spectrum to the true orbit. That
limit lies in the epochs, not in the library.

## Above 15,000 K: the non-LTE BSTAR2006 entries

`tlusty-bstar2006-rvs` and `tlusty-bstar2006-r20000` are the solar, 2 km/s set of the
TLUSTY B-star grid (Lanz & Hubeny 2007): non-LTE, line-blanketed, plane-parallel and
hydrostatic atmospheres from TLUSTY 201 with spectra from SYNSPEC 48, at the composition of
Grevesse & Sauval (1998) with He/H = 0.1 by number. The box is the largest rectangle of
that set: Teff 15,000 to 30,000 K in 1000 K steps and log g 3.0 to 4.75 in 0.25 dex, 128
models, all present in the archive. The grid's lower gravity edge rises from 1.75 at
15,000 K to 3.00 at 29,000 and 30,000 K, which sets the floor of the box. There is one
composition, so the entries have no metallicity axis, and the label fit holds [M/H] at 0,
its default when no library has the axis. The atmospheres have no wind, so supergiants and
emission-line stars are outside the model.

**Source and terms.** The authors' site has served no grid since at least May 2026.
`ingest_tlusty` therefore fetches the composition's archive file (`BGvispec_v2.tar`,
359.1 MB) from the Internet Archive's capture of 2020-12-29, in byte ranges of 16 MiB that
are retried one by one, and accepts it only with the size and SHA-256 recorded in the
registry. The TLUSTY copyright page allows non-commercial, not-for-profit use and forbids
redistribution without the authors' prior authorization; it is written for the codes, and
no separate statement for the grids was found. albireo does not redistribute the grid. Each
machine downloads the archive, and neither the archive nor the built cache should be shared
beyond the group that uses it without the authors' permission. The build prints the terms.

```python
ab.library_info("tlusty-bstar2006-rvs")["licence"]
library = ab.fetch_library("tlusty-bstar2006-rvs")   # ~359 MB once, ~2 MB cached
```

**Ingest.** The upstream spectra are intrinsic, sampled irregularly at a λ/Δλ of about
270,000. Each is divided by its continuum file, convolved with a Gaussian of FWHM
λ/20,000 and sampled on a uniform ln λ grid at the pixel density of the BOSZ R = 20,000
products, so the entries declare `resolving_power` 20,000, as the BOSZ entries do. The
continuum is stored as the files give it, the Eddington flux H<sub>λ</sub>, which is also
the quantity of the BOSZ 2024 continuum (both are SYNSPEC output). At 15,000 and 16,000 K
the TLUSTY continuum is 0.95–0.97 of the BOSZ one in the optical and 0.97–0.99 in the RVS
band, so a fit that combines a BOSZ and a TLUSTY component has consistent light ratios. Both
families record the unit in `meta["continuum_unit"]`, and `RadiusRatio` and
`eclipsing.LibrarySet`, which divide one library's continuum by another's, refuse libraries
that record different units. The wavelengths are on the air scale, which
`line_core_medium` checks at each build of the optical entry. The caches are 1.8 MB for the
RVS slice and 15.0 MB for the optical.

**Interpolation error.** At doubled spacing (2000 K, 0.5 dex) `crossval_library` gives an
rms error in normalized flux of 0.061% in the RVS band and 0.075% in the optical for the
cubic, against 0.093% and 0.11% for the linear interpolant. Per held-out temperature it is
0.033–0.086% in the RVS band from 15,000 to 28,000 K and 0.020–0.041% in the optical from
15,000 to 21,000 K, and it rises to 0.15% and 0.22% at 29,000 K. The largest optical error,
9.7%, is in the core of He I 6678 at 29,000 K and log g 3.25, the hot, low-gravity corner
of the box, where the lines change fastest with the labels.

**Lines.** The Paschen series fills the RVS band at these temperatures as well: at log g
4.0 no pixel of the band is within 1% of the continuum at 15,000, 18,000, 20,000, 25,000 or
30,000 K, and from 15,000 to 30,000 K the depth of Ca II 8542 falls from 0.22 to 0.04 and
that of P13 from 0.21 to 0.07. Ca is not among the explicit, non-LTE species of BSTAR2006
(Lanz & Hubeny 2007, Sect. 3), so the Ca II triplet here does not carry the non-LTE
overionization of Ca II. In the optical the Balmer wings stay 1% below the continuum to
34–42 Å from their centres at 15,000 K and 18.6–19.5 Å at 30,000 K (log g 4.0), wider at
every temperature measured than the default knots of 12 Å of `Fit.renormalize_epochs`.

**Against the LTE box.** At 15,000 and 16,000 K the BOSZ late-B box and these entries
overlap (log g 3.0–4.5, [M/H] 0). The normalized spectra differ by 0.79–1.17% rms in the
optical and 2.5–3.0% in the RVS band. In the optical the He I lines are stronger in
non-LTE: at 15,000 K and log g 4.0 the central depth of He I 5876 is 0.47 against 0.33 in
LTE, that of He I 6678 0.34 against 0.22, and that of Mg II 4481 0.58 against 0.49. In the
RVS band the non-LTE spectra absorb more, with a mean depth of the band of 5.8–6.9% against
3.4–4.4%. Each family was fitted to the other's spectra with an additive Chebyshev of order
2 and no rotation. The non-LTE spectra at 15,000 K, fitted with the LTE box, come out
0.19–0.28 dex high in log g and 350 K to the top of the box hot in the optical, and
746–2163 K cool in the RVS band. The LTE spectra at 16,000 K, fitted with the non-LTE
entries, come out 0.22–0.27 dex low in log g in the optical, with Teff at or near the
bottom of the box, and 95–1152 K hot in the RVS band. The comparison does not separate
non-LTE from the families' other differences (codes, atomic data, solar mixture), but it
bounds what the choice of grid does to the labels near 15,000 K. From 15,000 K up, where
the non-LTE studies cited in the previous section find He I 5876 and 6678 not
reproducible in LTE, these entries are the preferable model. `python
scripts/tlusty_bstar2006_checks.py --out <dir> --cross-fits` prints every number of this
section.

**Closed loop.** `python scripts/bosz_lateb_closed_loop.py --library tlusty --band optical
--out <dir>` simulates an early-B pair from these entries (23,500 K, log g 3.95 and v sin i 150 km/s with 17,300 K,
4.20 and 90 km/s; 85% and 15% of the light; P = 4.5 d) in the optical set-up of the
late-B loop (4280–4520 Å, R = 10,000, S/N 150, 20 epochs). The disentangling recovers K1
to +0.52% and K2 to −4.10%, after 250 steps without meeting its convergence test, as in
the late-B runs. The label fit recovers Teff to 54 K and 37 K and log g to 0.001 and
0.011 dex, within 1.7 posterior standard deviations, and the light fractions to 0.004.
The secondary's v sin i comes out 6.0 km/s high (3.2 standard deviations). The 8.2 km/s
error in K2 displaces its lines in the epochs and could produce this broadening; that
was not tested. The disentangled secondary loses most of its equivalent width in the
window (11.70 to 1.38 Å) to the same exchange of smooth flux as in the late-B pairs.

The theory is in [§9.3](../math.md#93-interpolation-of-the-spectral-grid).

Background and references: [science overview](../science.md).

::: albireo.library
