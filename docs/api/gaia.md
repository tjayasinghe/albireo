# Gaia RVS: simulator, populations, benchmark

Three modules measure how well albireo recovers double-lined binaries from Gaia RVS epoch
spectra. `albireo.gaia` simulates the instrument: the S/N that follows from G_RVS, the
detector and delivered grids, the noise correlation the archive's resampling introduces,
and the transit cadence of the scanning law. `albireo.population` draws the systems, either
from the field's distributions or from real catalogues. `albireo.benchmark` runs every
system through the [pipeline](pipeline.md) under knowledge tiers and writes a report.
Nothing outside albireo is used at any stage. A worked introduction is in the
[tutorial](../tutorials/gaia-rvs.md).

```python
import albireo as ab
from albireo.gaia import rvs_components, rvs_model_grid, rvs_transit_times

library = ab.fetch_library("bosz2024-fgk-rvs")
grid = rvs_model_grid(250.0, vsini_max_kms=30.0)
components = rvs_components(
    library,
    [{"teff": 6100.0, "logg": 4.2, "mh": -0.1}, {"teff": 5700.0, "logg": 4.3, "mh": -0.1}],
    grid,
    vsini_kms=[12.0, 11.0],
)
dataset, truth = ab.simulate_rvs_dataset(
    components,
    grid,
    bjd=rvs_transit_times(35),
    light_fractions=(0.625, 0.375),
    orbit=ab.OrbitParams(period=4.0, t_peri=2457000.76, ecc=0.1, omega=0.7, k=(87.7, 95.0)),
    grvs=10.5,
    library=library,   # the components already have its resolving power
)
```

## What the simulator reproduces, and what it does not

The chain is that of the reference implementation (Rowan's `SyntheticSB2` with its
`GAIA_RVS` preset). The components are shifted to a Keplerian orbit and combined at a flux
ratio, observed on the 0.245 Å detector grid, given photon noise there at the S/N that
follows from G_RVS, and delivered on the archive grid by interpolation, so the delivered
noise is correlated. Every constant of the S/N model is a field of `RVSConstants` with its
source. The model reproduces the archive's `rv_expected_sig_to_noise` to 3-8% between
G_RVS 6 and 14. Two products are shipped: the DR3 mean-spectrum sampling (0.01 nm, 2401
samples, 2.45 delivered pixels per detector pixel and a lag-one noise correlation above
0.5) and the DR4 epoch grid (0.025 nm, 961 samples), which the released data confirm. The
simulator propagates the variance through the interpolation; the archive interpolated the
squared errors instead, so its published `flux_error` overstates the variance by about
1/0.73, which [`albireo.gaia_dr4`](gaia_dr4.md) corrects when it reads the released spectra.

The component spectra come from a published grid through [`albireo.library`](library.md),
not from a synthesis code, because albireo does not synthesise spectra (the roadmap's
standing non-goal). BOSZ 2024 at R = 20,000 is broadened to the RVS resolving power by a
Gaussian of the quadrature width, which differs from a direct convolution by 0.3% in line
depth. Its microturbulence is fixed. Its scale is air and is converted to vacuum, the scale
Gaia uses. Its FGK box stops at 7000 K, above which `bosz2024-hot-rvs` continues to
10,000 K on the same 250 K spacing over MARCS and then ATLAS9 atmospheres. One run uses one
library, so `--library bosz2024-hot-rvs` includes the catalogue systems the FGK box
excludes and leaves out the cool ones. The limitations of the hot box (a boundary between
two model codes, a band dominated by the Paschen series rather than by Ca II, and rotation
against a resolving power of 11,500) are set out in
[`albireo.library`](library.md#above-7000-k-the-hot-box). The resolving power can be drawn
per transit from the values measured in flight per CCD row (10,983 to 12,587) while the
analysis declares the nominal 11,500, the systematic present in a real analysis.

The delivery smooths the lines as well as correlating the noise. A delivered sample a
fraction $`t`$ of the way between two detector pixels, $`(1 - t) f_k + t f_{k+1}`$, is a
two-tap kernel of zero mean and variance $`t(1 - t)\,\Delta_{\rm det}^2`$. On both shipped
grids $`t`$ takes every value across the band (the DR4 grid's 0.25 Å against the
detector's 0.245 Å beat with a period of 49 samples), so the mean added variance is
$`\Delta_{\rm det}^2 / 6`$. Each detector sample also integrated the line over a detector
pixel, whereas an analysis's operator integrates over the delivered pixel, which adds
$`(\Delta_{\rm det}^2 - \Delta_{\rm prod}^2)/12`$. A simulated epoch also includes the
smoothing of the model grid on which it was rendered. The library's box average onto the
grid, the pixel-integrated rotation kernel and the model pixel held constant in the rebin
onto the detector pixels each add $`\Delta v_{\rm sim}^2/12`$, and the linear-interpolation
shift to the epoch velocity adds $`f(1-f)\,\Delta v_{\rm sim}^2`$,
$`\Delta v_{\rm sim}^2/6`$ on average. The effective width of the delivered epochs is
therefore

```math
\sigma_{\rm eff}^2 = \sigma_R^2 + \frac{\Delta_{\rm det}^2}{6}
+ \frac{\Delta_{\rm det}^2 - \Delta_{\rm prod}^2}{12} + \frac{5}{12}\,\Delta v_{\rm sim}^2 ,
```

with $`\Delta_{\rm det}`$ and $`\Delta_{\rm prod}`$ the detector and delivered steps in km/s at the
band centre (8.56 km/s for the detector at 8580 Å) and the last term only for simulated
epochs. `rvs_delivered_sigma_kms(product, resolving_power, simulation_dv_kms=None)` returns
it. At the nominal resolving power the pixel term is $`-0.25`$ km$`^2`$ s$`^{-2}`$ on the DR4 grid
and $`+5.09`$ on the DR3 grid, so the width of archive epochs is 11.60 and 11.83 km/s
against 11.07, and that of epochs simulated on the 2 km/s grid of `rvs_model_grid` is 11.67
and 11.90 km/s. The added variances were measured through the shipped chain on narrow lines
at 2496 positions and phases. Without rotation the simulation added 1.29 km$`^2`$ s$`^{-2}`$
on the 2 km/s grid, which is $`(4/12)\,\Delta v^2`$ less the 0.05 by which the sampled
Gaussian kernel, truncated at four sigma, falls short of $`\sigma^2`$. With rotation at 5 to
25 km/s it added 1.52 to 1.58, where the rotation kernel's pixel term averages 0.70 to 0.89
of $`\Delta v^2/12`$. The delivery added 12.09 on the DR4 grid and 17.31 on the DR3 grid,
against 11.96 and 17.30 predicted.

The width declared on the delivered epochs (`EpochData.lsf_sigma_kms`) stays the nominal
one, since that is what the archive states, and the benchmark declares the effective width
to the analysis. The effective width is a mean. A line where $`t`$ is near 0 or 1 is not
smoothed and one where $`t = 1/2`$ is smoothed by $`\Delta_{\rm det}^2 / 4`$, which no
stationary profile represents, and the simulation's shift term varies with each epoch's
phase in the same way. An analysis's own model-grid smoothing is not included, since it
belongs to the model: the label fit removes $`(7/12)\,\Delta v^2`$ of it from its operator
([`albireo.match`](match.md)). The label fit compares a library template broadened to the
declared width with the epochs. On the D65 benchmark products, while the nominal width was
declared, it absorbed the undeclared smoothing into $`v \sin i`$.

The cadence model reproduces the measured structure of the scanning law: the count
distribution of `rv_nb_transits` and its dependence on ecliptic latitude, the visibility
periods of about one and a half transits separated by at least four days, and the
106.5-minute field-of-view pairs. It does not reproduce the law's phase, so the epochs
are statistically correct but individually wrong. The real times of the next section are
passed as `bjd` in their place.

## Real transit times from GOST

`gost_transits(ra_deg, dec_deg)` queries the Gaia Observation Forecast Tool
(<https://gaia.esac.esa.int/gost/>) for the times at which Gaia crossed a position. The
call is one GET against ESA's IVOA Object Visibility endpoint,
`https://gaia.esac.esa.int/gost/ObjVisSAP/gaiaobjvisap?s_ra=&s_dec=`, read with `urllib`
and parsed with `xml.etree`. It adds no dependency and returns about 32 kB per position
(142 field-of-view crossings over the whole mission at RA 45, Dec +20). The service returns
`t_start` and `t_stop` of each crossing as barycentric MJD in TCB. `GostTransits.bjd` is
their mid-point plus 2400000.5, on the same TCB scale Gaia's archive uses.

The forecast is the nominal scanning law, not the attitude as flown. The manual states that
GOST computes the transits "based on the routine nominal scanning law" and that "this is
not a full guarantee of getting the transits observed", and the service still predicts
transits after science operations ended on 15 January 2025. Two corrections are needed to
turn that forecast into an RVS epoch list. `rvs_transit_times_from_gost` applies both after
restricting the transits to the release's data span:

- **The CCD rows.** The RVS is twelve CCDs in three strips over four of the seven rows of
  the focal plane, so it observes $`4/7`$ of the field-of-view transits. The DR3
  documentation describes the spectroscopic instrument as "only served by 4 of the 7 Video
  Processing Units". The anonymous endpoint does not publish which row a transit crossed
  (the interactive form's CSV does, as `CcdRow[1-7]`, and `GostTransits` stores it when
  given), so the row is drawn uniformly from the seven. This is an approximation. The
  across-scan position varies slowly with the scanning law and is correlated inside a
  visibility period, so an independent draw gives the correct number of RVS epochs and the
  wrong clumping.
- **The losses.** `GOST_USABLE_FRACTION = 0.78` of the predicted RVS transits yield a
  usable spectrum. GOST's landing page gives the probability of the data reaching the
  ground as about 80%. Katz et al. (2023) §2 report that dead time and the processing
  filters reduce the effective number of transits by about 25%. A rate of 8 RVS transits
  per star per year over DR3's 34 months predicts 22.7 against the published median of 18,
  a ratio of 0.79. The number describes a bright, isolated star, and neither crowding nor
  the fainter magnitudes are modelled.

Both steps are random and seeded, so the result is one realisation of a plausible epoch
list and does not state which nights Gaia observed a particular star.

The raw response is cached under `cache_dir() / "gost"` in a file named for the parameters
of the query, with the position and the window to four decimals (1e-4 degree, 1e-4 day),
and the cache is read before the network is used. A benchmark that revisits a position
therefore queries the service once, and a cached position needs no network. The file
appears under its name only when it is complete. When the request fails and nothing is
cached, the `RuntimeError` names the endpoint and the path the response would have been
written to, so the file can be fetched elsewhere and copied in. A cached file that is not
well-formed XML is fetched again and kept beside the new one with the suffix
`.unreadable`; when the service cannot be reached, the error names it. A cached table that
is well-formed but unusable, such as one with an empty CCD row, raises an error that names
the file and is not replaced.

`draw_population` gives every drawn system a position (an ecliptic longitude uniform over
[0, 360) at the latitude already drawn, rotated to ICRS by `ecliptic_to_icrs`), and
`from_gaia_sb2` takes the catalogue's, so a population can be passed to the forecast.
The benchmark uses the forecast through `--cadence gost`, which replaces the drawn
`n_transits` with the number that the service and the two corrections leave inside the span
of the release named by `--product`. A system left below `min_transits` is reported and not
simulated, and a system without a position raises an error that names it.

```python
from albireo.gaia import gost_transits, rvs_transit_times_from_gost

transits = gost_transits(45.0, 20.0)          # 142 crossings, cached after the first call
bjd = rvs_transit_times_from_gost(transits, release="dr4", seed=0)
```

## Populations

`draw_population` combines published prescriptions: a Salpeter mass function, the
period, mass-ratio and eccentricity distributions of Moe & Di Stefano (2017) with the
twin excess defined as they define it, against the companions above $`q = 0.3`$, and
Pecaut & Mamajek's (2013) dwarf sequence or the relations of Eker et al. (2018) for the
stellar quantities. The others are the eclipse geometry with its eccentric-orbit factor,
tidal synchronisation below 15 days, and the RVS light ratio from the library's own
continua and the radius ratio. Two selections distinguish the sample from the field. First,
the mass function is weighted as in a magnitude-limited survey: a star of absolute
magnitude $`M_G`$ is observed over a volume proportional to $`10^{-0.6 M_G}`$, and a pair
over the volume its combined light reaches. The F and G dwarfs of Gaia's double-lined
sample therefore replace the field's K dwarfs (`mass_weighting="volume"` turns this off).
Second, `min_separation_kms` keeps only the orbits whose largest separation,
$`(K_1 + K_2)(1 + e)`$, a double-lined analysis can resolve. The benchmark script uses
40 km/s, one and a half RVS resolution elements. Under the FGK library box and these
selections about half the pairs are twins with $`q > 0.95`$, as in a magnitude-limited
double-lined sample. `from_debcat` and `from_gaia_sb2` build the same records from real
catalogues and fill in only what the catalogue lacks. `query_gaia_sb2` fetches the Gaia DR3
double-lined orbits with their masses (network). Its `limit` keeps the first sources by
`source_id` by default, which begins with the HEALPix index of the position and so selects
one region of the sky; `order="random"` keeps the first by the archive's `random_index`, a
random subsample. Gaia publishes no G_RVS, no transit count
and no light ratio for its double-lined sources, and the adapters state what they
substitute.

One prescription does not extend to the hot box. Above the Kraft break `_draw_vsini` draws
an unsynchronised rotation from a log-normal around 40 km/s, which is an F-star rate. A
field A star rotates at 100 to 200 km/s, four to eight times the RVS resolution element.
The rotation of a population drawn over `bosz2024-hot-rvs` is therefore too slow, and its
recovery rates are an upper bound on what the same systems would give at A-star rates.
Systems below the 15-day synchronisation threshold are unaffected, because their rotation
follows the orbit.

## The benchmark

`run_benchmark` simulates every system once and runs the same epochs under each tier:

| tier | period | conjunction | elements | light fractions | label priors |
|---|---|---|---|---|---|
| `oracle` | known | known | e, ω held; K to 15% | injected | ±300 K, ±0.3 dex |
| `eclipsing` | known | known | free | injected | ±300 K, ±0.3 dex |
| `orbit` | known | scanned | free | measured against library templates | the library box |
| `blind` | searched | scanned | free | measured against library templates | the library box |

The tiers are declared with the pipeline's own options (`StarConfig`'s `period`,
`t_conj`, `ecc`, `omega`, `k` and `light = "measure"`), so the benchmark runs what a user
runs. Every number in the report is the pipeline's own comparison against the injected
truth: semi-amplitude, element and velocity pulls against the quoted errors,
epoch-velocity residuals, the recovered spectra's correlation and equivalent widths
against the injected ones, label offsets, and the measured light fractions. Every tier
declares the delivered grid's lag-one noise correlation to the analysis as the simulation
measured it (`noise_model="correlated"`, the default; `"diagonal"` takes the pixels as
independent), an instrument property declared like the LSF. Under both `resolving_power`
settings the LSF is declared as the effective width of the simulated, delivered epochs: the
nominal resolving power with the smoothing of the resampling and of the simulation's
2 km/s model grid added (`rvs_delivered_sigma_kms(product, simulation_dv_kms=2.0)`,
11.67 km/s on the DR4 grid and 11.90 km/s on the DR3 grid). Until D65 it was the nominal
11.07 km/s. The measured epoch velocities are also a product of the run.
`collect_velocities` gathers every star's table with the injected velocity of each epoch
into `velocities.csv` (one row per system, tier, epoch and component),
`summarize_velocities` pools the usable epochs per tier, and the report plots each tier's
systems phase-folded against the injected orbit (`figures/rv_curves_<tier>.png`).
`write_report` regenerates the report (`report.md`, `rows.csv`, `velocities.csv`,
`summary.json`, figures) at any time, and an interrupted run resumes. Beside each result
the run records what the result depends on (`benchmark_key.json`: the system, its
simulation seed, the product, library, cadence and resolving power, the tier and the
analysis settings). A resumed run compares that record with its own, field by field and
with NaN equal to NaN. A result recorded under other values, such as a run with other tiers
or another `min_transits`, which renumbers the noise seeds, is run again with a warning,
and the earlier `result.json` is kept as `result.stale.json`.

```bash
python scripts/gaia_rvs_benchmark.py --n 40 --jobs 8 --out bench/rvs
```

Background and references: [science overview](../science.md).

::: albireo.gaia

::: albireo.population

::: albireo.benchmark
