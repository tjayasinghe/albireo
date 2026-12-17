# Synthetic spectra above 10,000 K: a late-B BOSZ box and the non-LTE grids

Research note, 2026-12-16, branch `claude/laughing-khayyam-d1a641` (uncommitted).

Every step of albireo that needs a synthetic spectrum stopped at 10,000 K, the top of the
hot BOSZ box. This note records a BOSZ 2024 box from 10,000 to 16,000 K built through the
existing ingest, its interpolation error, a closed-loop test on simulated late-B SB2s, and a
survey of the non-LTE grids that could carry the labels above 16,000 K.

## Summary

- **Built.** `bosz2024-lateb-rvs` and `bosz2024-lateb-r20000`: BOSZ 2024 (ATLAS9 and
  Synspec, LTE) from 10,000 to 16,000 K in 500 K steps, log g 3.0-5.0, [M/H] −1.0 to
  +0.5. All 455 nodes are published; 687.8 MB to download once; caches of 4.9 and 51.4 MB.
  Registry entries with caveats, tests and user documentation are in place.
- **Interpolation error** at doubled spacing (`crossval_library`, cubic): 0.21% rms in
  normalized flux in the RVS band and 0.093% in the optical.
- **Closed loop, RVS band.** None of three simulated late-B SB2s in the DR4 epoch product
  (36 transits, S/N 80) is disentangled. For S1 the posterior prefers a single static
  spectrum to the true orbit: the epochs carry too little orbital signal, because the two
  stars' broad hydrogen profiles cancel as they move in antiphase.
- **Closed loop, optical** (R = 10,000, S/N 150, 20 epochs). In the right basin the labels
  are recovered to 50 K in Teff and 0.013 dex in log g. The label fit's Chebyshev
  nuisance does not absorb the hydrogen wings. The disentangled component spectra do
  exchange the fainter star's wings with the brighter one's. `Fit.renormalize_epochs` at
  its default 12 Å knots moves log g by up to 0.205 dex, and at 100 Å knots by at most
  0.008 dex. For one pair the default semi-amplitude scan chose a basin of lower posterior
  density than the truth's.
- **Next grid, built on 2026-12-17 (Sect. 6):** TLUSTY BSTAR2006, solar, non-LTE,
  15,000-30,000 K × log g 3.0-4.75, from the Internet Archive capture with a pinned
  digest, under terms that allow non-commercial use only. Interpolation error 0.061%
  (RVS) and 0.075% (optical) at doubled spacing. At 15,000 K its spectra fitted with the
  LTE box come out 0.19-0.28 dex high in log g in the optical and 746-2163 K cool in the
  RVS band. A simulated early-B pair (23,500 and 17,300 K) recovers Teff to 54 K and log g
  to 0.011 dex in the optical. POLLUX remains second; its download does not need the user.

Numbers on the box come from `scripts/bosz_lateb_checks.py --archive`
(`library_checks.json`; log in `runs/checks.log`). Numbers on the closed loop come from
`scripts/bosz_lateb_closed_loop.py`, with logs in `runs/`:

- `orbital_signal_rvs.json` and `orbital_signal_optical.json` (`--signal`);
- `closed_loop_rvs.json` (`--band rvs --renormalize`);
- `closed_loop_optical.json` (`--band optical --systems S2,S1 --renormalize`);
- `closed_loop_optical_S2_renormalize.json` (`--band optical --systems S2 --renormalize`,
  with the 100 Å variant);
- `closed_loop_optical_S1_from_truth.json` (`--band optical --systems S1 --start truth
  --renormalize`);
- `closed_loop_rvs_S1_truth_start.json` (`--band rvs --systems S1 --truth-start`).

The first RVS run predates the potential and 100 Å options of the script. Its S1 numbers
are reproduced exactly by the `--truth-start` run, and the S2 optical numbers by the
`--systems S2` run. Statements on the upstream grids come from the three research notes
in this directory, which give their sources and mark each statement as verified, likely
or unverified:

- `research_bosz_hot_lte.md`: BOSZ 2024 above 10,000 K and the size of the LTE error;
- `research_powr_pollux.md`: the PoWR OB grids and the POLLUX CMFGEN collections;
- `research_tlusty.md`: TLUSTY OSTAR2002, BSTAR2006 and NLTE-OBGRID.

## 1. The late-B box

### 1.1 BOSZ 2024 above 10,000 K

BOSZ 2024 publishes ATLAS9 spectra in 250 K steps with log g 2.0 to 5.0 up to 12,000 K,
and in 500 K steps with log g 3.0 to 5.0 from 12,500 to 16,000 K, at 14 metallicities
(Mészáros et al. 2024, Table 2; confirmed against the archive index on 2026-12-16, which is
the test fixture `tests/data/bosz2024_lateb_shards.txt`). The grid stops at 16,000 K for
want of non-LTE in ATLAS9 (Sect. 2.1). The spectra are LTE throughout: ATLAS9 atmospheres
and Synspec synthesis through Synple, not SYNTHE (Sect. 3.1). The 2017 BOSZ grid
(SYNTHE, LTE, vacuum) reached 30,000 K but is superseded.

### 1.2 The box

| entry | band | nodes | download | cache |
|---|---|---|---|---|
| `bosz2024-lateb-rvs` | 8350-8850 Å (air), R = 20,000 | 455 | 687.8 MB, shared | 4.9 MB |
| `bosz2024-lateb-r20000` | 4000-7000 Å (air), R = 20,000 | 455 | 687.8 MB, shared | 51.4 MB |

Axes: Teff 10,000 to 16,000 K in 500 K steps (13 values), log g 3.0 to 5.0 in 0.5 dex
(5), [M/H] −1.0 to +0.5 in 0.25 dex (7); alpha, carbon 0, microturbulence 2 km/s. Every
second node is taken below 12,000 K so that the temperature axis is uniform, as the
Catmull-Rom weights assume; 3.0 is the lowest gravity published above 12,000 K. All 455
nodes are published and all are ATLAS9 (`ap`), so nothing is filled or dropped. The
bottom row is the top row of `bosz2024-hot-*` at 10,000 K, so the two boxes meet in one
model family. The shards have Last-Modified dates of 3 to 7 April 2025.

The registry entries are in `src/albireo/library.py` (`_BOSZ_LATEB_AXES`,
`_BOSZ_LATEB_CAVEATS`, `_BOSZ_LATEB_PASCHEN_CAVEAT`, `_BOSZ_LATEB_BALMER_CAVEAT`), the
tests in `tests/test_library.py` (registration, archive coverage against the fixture,
continuity with the hot box, and a network test that the top shard is still served), and
the user documentation in `docs/api/library.md`, "Above 10,000 K: the late-B box".

### 1.3 Interpolation error

`crossval_library` holds out every second node on each axis of five or more values. For
this box that doubles the temperature step to 1000 K, the log g step to 1.0 dex and the
[M/H] step to 0.5 dex. rms error in normalized flux over the held-out nodes:

| library | held out | cubic rms | cubic p95 | cubic max | linear rms |
|---|---|---|---|---|---|
| `bosz2024-lateb-rvs` | 371 | 0.214% | 0.501% | 1.44% | 0.304% |
| `bosz2024-lateb-r20000` | 371 | 0.093% | 0.178% | 3.99% | 0.153% |
| `bosz2024-hot-rvs` (reference) | 252 | 0.052% | 0.074% | 3.57% | 0.088% |
| `bosz2024-fgk-rvs` (reference) | 371 | 0.200% | 0.388% | 2.78% | 0.285% |

The hot box's log g axis has four values and is not thinned, so its figure is not
comparable with the other three. Per held-out temperature the RVS cubic error is 0.30% to
0.34% at 10,000 to 11,000 K and 0.13% to 0.16% above 14,000 K; the optical follows the same
pattern at about half the size. These are errors at twice the box's spacing; the error at
the box's own spacing is smaller.

### 1.4 Line structure of the two bands

RVS band, log g 4.0, [M/H] 0 (depths below the continuum):

| Teff | Ca II 8542 | P17 | P16 | P15 | P14 | P13 | P12 | mean depth of `RVS_BAND` |
|---|---|---|---|---|---|---|---|---|
| 10,000 K | 0.454 | 0.064 | 0.101 | 0.148 | 0.212 | 0.276 | 0.331 | 8.6% |
| 12,000 K | 0.306 | 0.060 | 0.093 | 0.138 | 0.195 | 0.247 | 0.290 | 7.5% |
| 14,000 K | 0.212 | 0.044 | 0.069 | 0.105 | 0.151 | 0.196 | 0.237 | 5.8% |
| 16,000 K | 0.156 | 0.034 | 0.054 | 0.083 | 0.122 | 0.163 | 0.201 | 4.7% |

No pixel of `RVS_BAND` (8460-8700 Å, vacuum) is within 1% of the continuum at any of the
four temperatures; the flux between neighbouring members peaks at 0.96 to 0.99. The band
has no continuum, and the Paschen wings carry log g.

Optical, log g 4.0, [M/H] 0: the half-widths at which H-delta to H-alpha reach 1% of the
continuum are 46.9 to 62.6 Å at 10,000 K and 30.7 to 36.5 Å at 16,000 K; at 5% they are
26.6 to 34.1 Å and 13.9 to 16.4 Å. `Fit.renormalize_epochs` places its knots every 12 Å by
default. The medium measured from the Balmer cores is air (ratio 351, 3 lines), as the
registry declares.

### 1.5 What LTE costs in this range (from `research_bosz_hot_lte.md`)

- Balmer wings: LTE adequate at log g ≥ 3; LTE places log g high, by an amount that is
  inferred to be well below 0.1 dex here (0.2 dex is the bound at 35,000 K).
- Paschen lines: likely adequate at log g ≥ 3.5 by the same argument; no study quantifies
  P12-P22 for B dwarfs at 10,000 to 16,000 K.
- Ca II triplet: overionized in non-LTE above about 9000 K, so an LTE [M/H] that follows it
  comes out low. In Gaia DR3 a mismatch in the Ca II to Paschen ratio of the templates
  moved hot-star velocities by about −20 km/s before it was reduced to about −5 km/s
  (Blomme et al. 2023).
- He I: 4026 and 4471 close to LTE; 5876 and 6678 not reproducible in LTE from about
  15,000 K.
- Mg II 4481: non-LTE abundance corrections of −0.16 to −0.36 dex at 10,400 to 17,500 K.
- Si II: the corrections change sign near 13,000 to 14,000 K.

These statements are in the registry caveats.

## 2. Closed loop

### 2.1 Set-up

Three SB2s, each of two stars between 12,000 and 16,000 K off the grid nodes, rendered from
the late-B box by `library_component` and observed by `simulate_dataset`:

| system | primary | secondary | masses (M☉) | [M/H] | K1, K2 (km/s) |
|---|---|---|---|---|---|
| S1 | 15,800 K, log g 4.10, v sin i 250 | 12,300 K, log g 4.30, v sin i 100 | 5.0, 3.3 | −0.10 | 100.40, 152.12 |
| S2 | 14,700 K, log g 4.05, v sin i 100 | 13,100 K, log g 4.20, v sin i 250 | 4.4, 3.6 | +0.15 | 112.25, 137.19 |
| S3 | 13,900 K, log g 4.20, v sin i 200 | 13,400 K, log g 4.25, v sin i 180 | 4.0, 3.8 | 0.00 | 120.50, 126.84 |

Orbit: P = 4.5 d, e = 0.05, ω = 1.0 rad, i = 75°, γ = 0. Light fractions follow from R²
(from mass and log g) times the library's continuum in the window: 0.772, 0.670 and 0.554
for the primaries in the RVS band, and 0.790, 0.681 and 0.558 in the optical.

- RVS band: `bosz2024-lateb-rvs` through `rvs_components` and `simulate_rvs_dataset`, the
  DR4 epoch product, 36 transits at the scanning law's cadence (seed 7), S/N 80 per
  detector pixel, delivered line σ 11.67 km/s.
- Optical: `bosz2024-lateb-r20000` at 4280-4520 Å (H-gamma with its wings, He I 4471,
  Mg II 4481), R = 10,000 (σ 12.73 km/s), S/N 150, 20 epochs over 400 days.

The disentangling has the period known and K and e free, starts K at 0.9 K1 and 1.1 K2,
and runs the default semi-amplitude and phase scans and at most 250 L-BFGS steps. The
labels (Teff 10,000-16,000 K, log g 3-5, [M/H], v sin i 0-350 km/s, a velocity offset
within ±40 km/s) are fitted in the epoch comparison against the same library three ways:
the default (an additive Chebyshev nuisance of order 2 per star), without the nuisance,
and with log g fixed at the truth.

### 2.2 Orbital information in the epochs

`--signal` renders the epochs without noise and gives the χ² by which the best static
model (the mean over epochs) misfits them, weighted by the noisy epochs' inverse variances:

| system | RVS, both stars move | RVS, primary alone | RVS, secondary alone | optical, both | optical, primary alone | optical, secondary alone |
|---|---|---|---|---|---|---|
| S1 | 1553 | 7887 | 3380 | 27,338 | 69,860 | 16,262 |
| S2 | 3995 | 14,222 | 4336 | 60,684 | 123,263 | 21,984 |
| S3 | 708 | 8645 | 6729 | 5401 | 57,552 | 42,108 |

(RVS: 34,560 samples, median σ 0.0094; optical: 27,300 samples, median σ 0.0067.) When both
stars move, the signal is a fraction of either star's alone: in antiphase the blended,
rotationally broadened hydrogen profiles shift in opposite directions and largely cancel
in the composite, the more so the more alike the two stars are (S3). For S1 and S2 the
RVS epochs carry 15 to 18 times less orbital information than the optical ones.

### 2.3 RVS band

| system | K1 (km/s) | K2 (km/s) | z_rms | secondary EW, injected → recovered (Å) |
|---|---|---|---|---|
| S1 | 20.41 (−79.7%) | 205.06 (+34.8%) | 0.996 | 15.58 → 0.00 |
| S2 | 126.58 (+12.8%) | 219.25 (+59.8%) | 0.991 | 14.69 → 0.55 |
| S3 | 24.61 (−79.6%) | 23.17 (−81.7%) | 0.996 | 13.81 → 6.09 |

None of the three is disentangled. In S1 and S2 the secondary's spectrum is empty and the
primary's holds the lines of both stars (in S1 its EW rises from 11.23 to 15.85 Å, in S2
from 12.73 to 19.73 Å); in S3 both stars are fitted as nearly static. Each fit reaches z_rms ≤ 0.996, so the
data do not reject these solutions. The label fit follows the components: S1 assigns 98%
of the light to the primary and pins the secondary at the box edges, and S3 is wrong by
850 to 2090 K across the three fits. In S2 the epoch comparison nevertheless recovers log g
to 0.026 dex and Teff to 262 K, with the secondary's v sin i 34 km/s low.

The failure is a property of the data, not of the search. S1 disentangled again with
`--truth-start` (`closed_loop_rvs_S1_truth_start.json`) reproduces the default fit
exactly (K 20.41 and 205.06 km/s, potential −112,844.31). Started at the injected
semi-amplitudes with the semi-amplitude scan off, L-BFGS leaves the truth and reaches the
same kind of solution, K 20.89 and 235.25 km/s with an empty secondary and z_rms 0.999, at
a potential of −112,052.00. The default fit's potential is lower by 792.31 nats. The
posterior of these epochs, with the components marginalized and their smoothness
hyperparameters fitted (ML-II), prefers a single nearly static spectrum to the true orbit,
which is consistent with the small orbital signal of Sect. 2.2 (a χ² of 1553 over 34,560
samples). The disentangling does not use the library, so for this pair the limit lies in
the RVS epochs at S/N 80 and would not be lifted by a better grid. S2 and S3 were not
re-run from the truth; their signals (3995 and 708) are of the same order.

### 2.4 Optical

| system | K1 (km/s) | K2 (km/s) | e | z_rms | steps |
|---|---|---|---|---|---|
| S2 | 112.20 (−0.04%) | 140.32 (+2.3%) | 0.032 | 0.987 | 250 (cap) |
| S1 | 109.70 (+9.3%) | 31.32 (−79.4%) | 0.134 | 1.023 | 250 (cap) |

S2 is disentangled. Its labels in the epoch comparison (default, with the order-2
nuisance), offset from the truth and with the Laplace error:

| star | Teff | log g | [M/H] | v sin i | light |
|---|---|---|---|---|---|
| primary | −18 ± 15 K | −0.006 ± 0.006 | −0.004 | +0.3 km/s | 0.682 (0.681) |
| secondary | +1 ± 35 K | +0.002 ± 0.013 | −0.004 | +2.9 km/s | 0.318 (0.319) |

Without the nuisance the offsets change by at most 0.005 dex in log g and 0.6 K in Teff,
and with log g fixed by at most 22 K. S1 is not disentangled: its z_rms of 1.023, against
0.987 for S2, leaves part of the signal unexplained, the secondary's recovered core depth
is 1.07 of the continuum, and the secondary's labels are 1511 K and 148 km/s off.

Started at the injected semi-amplitudes with the semi-amplitude scan off (`--start truth`,
`closed_loop_optical_S1_from_truth.json`), the same S1 data give K1 = 102.06 km/s
(+1.7%), K2 = 147.68 km/s (−2.9%), z_rms 0.982 and a potential of −97,175.05, against
−95,801.57 for the default fit. The default fit therefore stopped in a basin of lower
posterior density than the one around the truth: the semi-amplitude and phase scans chose
the wrong basin for a pair whose 250 km/s primary carries 79% of the light. From the truth
basin the labels are recovered:

| star | Teff | log g | [M/H] | v sin i | light |
|---|---|---|---|---|---|
| primary | +50 ± 20 K | −0.013 ± 0.006 | −0.016 ± 0.010 | +0.8 ± 0.8 km/s | 0.781 (0.790) |
| secondary | +24 ± 53 K | +0.012 ± 0.014 | −0.016 ± 0.010 | +2.6 ± 1.4 km/s | 0.219 (0.210) |

Both S1 fits and the S2 fit stopped at the 250-step cap.

### 2.5 Do the continuum responses absorb the hydrogen wings?

Three continuum responses act on these spectra. Measured on the optical fits that found the
truth basin (S2, and S1 started at the truth):

1. **The label fit's additive Chebyshev nuisance (order 2 per star): no.** Without it the
   log g offsets change by at most 0.005 dex and Teff by at most 6 K (S1 from the truth:
   −0.013 → −0.011 and +0.012 → +0.017 dex; S2: −0.006 → −0.006 and +0.002 → +0.007 dex),
   all within the Laplace errors of 0.005 to 0.014 dex.
2. **The disentangling's exchange of smooth flux between components: yes, in the
   individual component spectra, without consequence for the epoch comparison.** In both
   fits the secondary, the fainter star, loses its broad wings to the primary as a near
   constant that cancels in the light-weighted sum. S2: the secondary's wing depth falls
   from 0.080 to 0.030 and its equivalent width over the window from 13.34 to 0.82 Å, with
   a difference constant of +0.052 against −0.025 for the primary. S1 from the truth:
   0.110 → 0.051, 14.45 → 0.11 Å, +0.060 against −0.016. This is the exchange mode that the
   continuum weight leaves free, and the labels above are fitted to the epochs, which do
   not see it. Anything that reads one component's spectrum on its own (an equivalent
   width, a comparison of `fit.spectra()` with a template, a label fit to the components
   rather than to the epochs) is biased by it.
3. **`Fit.renormalize_epochs` on exactly normalized epochs: yes, at its default knots.**

| fit | knots | exclude | correction rms | log g offset, primary | log g offset, secondary |
|---|---|---|---|---|---|
| S2 | none | | | −0.006 | +0.002 |
| S2 | 12 Å | | 0.0011 | +0.039 | −0.077 |
| S2 | 12 Å | H-gamma ± 50 Å | 0.0031 | −0.016 | +0.066 |
| S2 | 100 Å | | 0.0005 | −0.005 | +0.001 |
| S1 from the truth | none | | | −0.013 | +0.012 |
| S1 from the truth | 12 Å | | 0.0016 | +0.077 | −0.205 |
| S1 from the truth | 12 Å | H-gamma ± 50 Å | 0.0032 | −0.012 | +0.090 |
| S1 from the truth | 100 Å | | 0.0005 | −0.008 | +0.005 |

   The 12 Å knots follow the wings and move log g by up to 0.205 dex. Excluding H-gamma
   to its 1% radius does not protect it here, but in this window the exclusion leaves
   only 10 Å of spectrum blueward of the line, so the spline across the excluded range is
   held on one side only; in a wider window the exclusion may behave better, which was not
   tested. Knots every 100 Å, wider than the wings on both sides, leave log g within
   0.008 dex. The registry caveat and `docs/api/library.md` state this.

In the RVS band the question cannot be answered from these fits, because none found the
orbit (Sect. 2.3). The library measurements of Sect. 1.4 still apply: no pixel of the band
is continuum, so any correction on the scale of the band takes flux from the Paschen wings.

## 3. Non-LTE grids above 15,000 K

No non-LTE grid covers 10,000 to 15,000 K on a regular grid. TLUSTY BSTAR2006 announced a
late-B and A-star extension that was never released; PoWR starts at 15,000 K; the POLLUX
OB collections at 23,000 K. Below 15,000 K a non-LTE library would have to be computed.

| grid | Teff | log g | metallicity | RVS band | blue | sampling or R | medium | licence | route and size |
|---|---|---|---|---|---|---|---|---|---|
| TLUSTY BSTAR2006 | 15-30 kK, 1 kK | 1.75-4.75 (lower edge 1.75 at 15 kK to 3.00 at 30 kK), 0.25 | 2, 1, 1/2, 1/5, 1/10 Z☉ (optical) | yes | yes | λ/Δλ ≈ 270,000, intrinsic | air | non-commercial, no redistribution without permission | site offline since at least May 2026; Internet Archive capture of 2020-12-29, one tar per metallicity, 356-362 MB |
| TLUSTY OSTAR2002 | 27.5-55 kK, 2.5 kK | 3.00-4.75 | 10 values, 2 to 0 Z☉ | no (optical stops at 7500 Å) | yes | intrinsic | air | as above | as above, 87-90 MB per metallicity |
| NLTE-OBGRID (MAST, 2022) | 15-55 kK | as BSTAR2006 and OSTAR2002 | 2 to 0.1 Z☉ | yes | yes | R = 5000 | vacuum | CC BY 4.0 | one file per model at deterministic URLs |
| PoWR OB grids (11) | 15-57 kK, 1 kK | 2.0-4.4, 0.2, bounded by tracks: at 15 kK only to 3.0 (fixed Mdot) or 3.6 (Vd3) | Galactic, LMC, SMC, 1/31 Z☉ | yes | yes | 3.1-4.3 km/s, intrinsic | air (visual band) | none stated on the site; Zenodo copy of the Vd3 grids CC BY 4.0 | POST per model, scriptable; Zenodo 1.6 GB |
| POLLUX OB-SMC-24 | 23-55 kK, 1-2 kK | 2.5-4.5, 0.1, triangular | [Fe/H] −0.73 (SMC) | yes | yes | R > 81,000, about 2 km/s | vacuum (header says air) | CC BY 4.0 | stable URL, 659.7 MB zip |
| POLLUX OB-LMC-24 | 23-55 kK | 2.6-4.4, 0.1 | [Fe/H] −0.3 (LMC) | yes | yes | as above | vacuum | CC BY 4.0 | stable URL, 610.6 MB zip |

Two corrections to what the task assumed: the POLLUX download does not need the user (the
collection URL `https://pollux.oreme.org/collections/OB-SMC-24/download/` serves the zip to
a plain GET, verified on its first bytes), and its spectra cover 3000 to 12,000 Å, the RVS
band included, not 3850 to 4650 Å.

## 4. Recommendation

**Add TLUSTY BSTAR2006 next, solar composition first.** It is the only non-LTE grid that
starts where the late-B box ends and covers main-sequence B stars:

- 15,000 to 30,000 K in 1000 K steps with log g up to 4.75 at every temperature. The lower
  edge is at or below 3.0 throughout, so a complete box of 15,000-30,000 K × log g
  3.0-4.75 (16 × 8 = 128 models per metallicity) needs no filled node. PoWR has no
  dwarfs below about 18,000 K, and POLLUX starts at 23,000 K.
- Galactic composition, with 2, 1, 1/2, 1/5 and 1/10 Z☉ in the optical, which is what Gaia
  DR4 binaries are. The POLLUX OB grids are SMC and LMC only.
- Microturbulence 2 km/s and air wavelengths, as in BOSZ. Intrinsic spectra at
  λ/Δλ ≈ 270,000 over 3200-10,000 Å cover both registered bands and can be broadened to
  R = 20,000 and cut to the RVS window as `ingest_bosz` does.
- It overlaps the late-B box at 15,000-16,000 K. The same node computed in LTE and in
  non-LTE gives the first direct measurement of the LTE error at the seam, which this work
  could not make.

Cost:

- Download: `BGvispec_v2.tar`, 359,065,600 bytes for the solar set; 1.79 GB for the five
  metallicities. Members are gzip-compressed two-column ASCII (wavelength, H_λ), one per
  model, with a continuum file per model (`.vis.17`).
- Code: an `ingest_tlusty` that reads the members of an uncompressed tar, normalizes by the
  continuum file, multiplies H_λ by 4π to obtain a surface flux for `log_continuum` (not
  done: the BOSZ continuum is H_λ as well, Sect. 6.2), and
  then broadens and resamples as `ingest_bosz` does; two registry entries with caveats
  (Grevesse and Sauval 1998 abundances against BOSZ's Asplund et al. 2005, He/H = 0.1);
  tests on a fixture of member names. The ingest is of the size of the BOSZ one.
- Two decisions belong to the user (both taken on 2026-12-17; Sect. 6):
  1. The source. The TLUSTY site has been offline since at least May 2026. The tarballs
     survive only in an Internet Archive capture of 2020-12-29, at a deterministic URL
     that returns the original bytes, but the route is not a sanctioned distribution
     channel and was rate-limited during this work. Pinning the SHA-256 of each tarball makes a build
     reproducible. Asking the authors (I. Hubeny, T. Lanz) for a current location is the
     alternative.
  2. The licence. The site's terms allow non-commercial use and forbid redistribution
     without the authors' permission. albireo would download and build locally, as it
     does for BOSZ, and would not ship spectra, but the terms bind every user of the built
     library.

**Second: POLLUX OB-SMC-24 and OB-LMC-24, for O and early-B stars.** CC BY 4.0, a stable
URL (659.7 and 610.6 MB), both registered bands at R > 81,000, vacuum. The registry entry
`pollux-ob-smc24` already exists but states the wrong band, medium and download route
(Sect. 5). An `ingest_pollux` has to read an archive whose layout is not yet verified (one
nested zip per spectrum is likely). A complete box exists on 23,000-47,000 K × log g
3.5-4.4 (21 × 10 = 210 models), on a temperature axis with 2000 K steps below 31,000 K
and 1000 K above, which the Hermite form of the cubic handles; the full 305 models would
fall back to barycentric interpolation. No user step is needed. The grids are not
Galactic, and their microturbulence differs between the paper (10 km/s) and the files
(20 km/s).

**Not recommended now:**

- PoWR: no dwarf gravities below about 18,000 K, no licence on the web data (the Zenodo
  copy of the Vd3 grids is CC BY 4.0, 1.6 GB), per-model wavelength axes, and a hydrogen
  broadening defect in the Vd3 grids corrected only on 2025-12-15.
- NLTE-OBGRID: CC BY 4.0 and served per model by MAST, but at R = 5000, coarser than the
  RVS resolving power of 11,500 and the R = 20,000 optical.
- OSTAR2002: its optical spectra stop at 7500 Å, so it has no RVS band, and it uses
  10 km/s microturbulence.

Below 15,000 K no non-LTE alternative exists: the late-B box is LTE or nothing until a
grid is computed.

## 5. Statements elsewhere in albireo that this work contradicts

Not changed here, because they belong to other entries:

1. `pollux-ob-smc24` in `src/albireo/library.py`: `wave_range` (3850, 4650) should be the
   VIS range 3000-12,000 Å; `medium` is vacuum, not "unverified"; the upstream note's "no
   stable URL" is false; the docs table's 915 counts 305 models in three spectral ranges.
   `ingest_pollux` and `docs/api/library.md` ("POLLUX does not [build automatically]")
   repeat the stable-URL statement.
2. The hot box's last caveat (`_BOSZ_HOT_CAVEATS`) and its paragraph in
   `docs/api/library.md` say that the 2025 recomputation replaced an eight-level hydrogen
   atom with no transition from n ≥ 9, the crowded end of the Paschen series in the RVS
   band. The HLSP README limits that defect to hydrogen lines beyond 5.8 μm; Synspec
   computes the Paschen lines in the band from the Tremblay and Bergeron tables (upper
   levels to n = 22) and sums upper levels to n = 43, independently of the explicit model
   atom (`research_bosz_hot_lte.md`, Sects. 1.4 and 1.7).
3. `_BOSZ_RECOMPUTE_NOTE` dates the recomputation 2025-09-25; the README and the MAST page
   date it 2025 Sept. 24.
4. `albireo.eclipsing.DEFAULT_LIBRARIES` does not include the late-B box.
5. `ingest_bosz` recorded the continuum as `"upstream BOSZ surface flux"`. It is the
   Eddington flux H_λ, as the comparison with TLUSTY shows (Sect. 6.2). Corrected on
   2026-12-17 at the user's request: both families now record "upstream Eddington flux
   H_lambda, erg s-1 cm-2 A-1", and an older BOSZ cache is relabelled when it is read.
6. The `SpectralLibrary` docstring says that two libraries mixed in one fit must share the
   continuum unit and that the fit checks `meta["continuum_unit"]`. No code read that key.
   Added on 2026-12-17 at the user's request: `RadiusRatio` (in `match_labels` and, before
   the epoch statistics, `Fit.match_labels`) and `eclipsing.LibrarySet` refuse libraries
   that record different units, or one that records a unit beside one that records none.

## 6. TLUSTY BSTAR2006, built 2026-12-17

The user chose BSTAR2006 as the next grid on 2026-12-17, with the Internet Archive capture
as its source. Numbers in this section come from `scripts/tlusty_bstar2006_checks.py
--cross-fits` (`tlusty_checks.json`; log in `runs/tlusty/checks.log`), the build log
`runs/tlusty/build.log`, and `scripts/bosz_lateb_closed_loop.py --library tlusty`
(`closed_loop_optical_tlusty.json`).

### 6.1 What was built

- `tlusty-bstar2006-rvs` (8350-8850 Å) and `tlusty-bstar2006-r20000` (4000-7000 Å): the
  solar (BG), 2 km/s set, Teff 15,000-30,000 K in 1000 K steps × log g 3.0-4.75 in 0.25 dex,
  128 models. The member list of the archive file holds 163 models, each with a spectrum
  (`.vis.7.gz`) and a continuum (`.vis.17.gz`), and all 128 of the box; the list is the test
  fixture `tests/data/tlusty_bstar2006_BGvispec_v2_members.txt`. Labels are (teff, logg); the
  label fit holds [M/H] at 0, its default when no library has the axis.
- `ingest_tlusty` fetches `BGvispec_v2.tar` from
  `https://web.archive.org/web/20201229054924id_/http://tlusty.oca.eu/Tlusty2002/database/BGvispec_v2.tar`
  in byte ranges of 16 MiB, each retried on its own, and accepts the file only with the
  pinned size (359,065,600 bytes) and SHA-256 (`bc26fd04…c37b`). The first build fetched it
  in this way and built the RVS entry in 294 s; the optical entry then took 17 s from the
  kept archive. The tar is read without extraction.
- Each spectrum is divided by its continuum file (interpolated linearly in log flux),
  interpolated onto a uniform ln λ grid of 0.25 km/s, convolved with a Gaussian of FWHM
  λ/20,000 and sampled at the pixel density of the BOSZ R = 20,000 products (a ln λ step of
  2.1538 × 10⁻⁵). `meta["resolution"]` is 20,000. The medium check of the optical build
  found air.
- Registry caveats state the source, the terms, the physics (no wind, one composition,
  He/H = 0.1, vt = 2 km/s), the resolution step, the interpolation error, the line
  structure and the comparison with the LTE box. The late-B box gained a caveat with the
  comparison from its side.
- Tests: registry, member fixture, uniform axes, an offline build from a synthetic tar
  served in ranges (download once, cache, line width and equivalent width after the
  convolution, continuum), a tampered archive refused, a server that ignores ranges refused,
  a missing member named, and a network test on the pinned capture.

### 6.2 The continuum is the Eddington flux, as in BOSZ

Sect. 4 planned to multiply H_λ by 4π to obtain a surface flux, because the BOSZ ingest
records its continuum as "upstream BOSZ surface flux". The first build did so, and the
ratio of the two families' continua at the shared nodes then came out 4π times the values
below. Without the factor the TLUSTY continuum is 0.949-0.967 of the BOSZ one in the
optical and 0.967-0.990 in the RVS band. The BOSZ 2024 continuum is therefore the Eddington
flux as well, which is what Synspec writes, and the TLUSTY entries keep H_λ, so a fit that
combines a BOSZ and a TLUSTY component has consistent light ratios. The BOSZ metadata label
was wrong and has been corrected (Sect. 5).

### 6.3 Interpolation error

At doubled spacing (2000 K, 0.5 dex):

| entry | pixels | cache | cubic rms | cubic p95 | cubic max | linear rms | held out |
|---|---|---|---|---|---|---|---|
| `tlusty-bstar2006-rvs` | 2701 | 1.8 MB | 0.061% | 0.102% | 2.3% | 0.093% | 73 |
| `tlusty-bstar2006-r20000` | 25983 | 15.0 MB | 0.075% | 0.055% | 9.7% | 0.112% | 73 |

| held-out Teff (K) | RVS, cubic rms | optical, cubic rms |
|---|---|---|
| 15,000 | 0.046% | 0.020% |
| 16,000 | 0.056% | 0.041% |
| 17,000 | 0.044% | 0.024% |
| 18,000 | 0.041% | 0.026% |
| 19,000 | 0.037% | 0.027% |
| 20,000 | 0.033% | 0.025% |
| 21,000 | 0.041% | 0.028% |
| 22,000 | 0.042% | 0.040% |
| 23,000 | 0.056% | 0.039% |
| 24,000 | 0.044% | 0.067% |
| 25,000 | 0.054% | 0.080% |
| 26,000 | 0.054% | 0.061% |
| 27,000 | 0.079% | 0.085% |
| 28,000 | 0.086% | 0.131% |
| 29,000 | 0.153% | 0.224% |

The largest errors: +2.3% at 8820.48 Å for the held-out node (24,000 K, 3.25) in the RVS
band, and +9.7% at 6678.10 Å (He I 6678) for (29,000 K, 3.25) in the optical.

### 6.4 Lines

At log g 4.0 from 15,000 to 30,000 K, Ca II 8542 falls from a depth of 0.222 to 0.039 and
P13 from 0.208 to 0.074; the mean depth of `RVS_BAND` from 8.41% to 3.05%; no pixel of the
band is within 1% of the continuum at 15,000, 18,000, 20,000, 25,000 or 30,000 K. The
Balmer lines (H-delta to H-alpha) stay 1% below the continuum to 34.0-42.2 Å from their
centres at 15,000 K and 18.6-19.5 Å at 30,000 K, and 5% below it to 15.7-18.1 Å and
8.6-9.3 Å.

### 6.5 Against the LTE box at 15,000 and 16,000 K

| Teff / log g | RVS rms difference | RVS mean depth, non-LTE / LTE | RVS continuum, TLUSTY / BOSZ | optical rms difference | optical continuum, TLUSTY / BOSZ |
|---|---|---|---|---|---|
| 15000/3.0 | 2.98% | 6.79% / 4.34% | 0.967 | 1.11% | 0.949 |
| 15000/3.5 | 2.83% | 6.92% / 4.39% | 0.974 | 0.98% | 0.955 |
| 15000/4.0 | 2.74% | 6.75% / 4.19% | 0.982 | 0.87% | 0.961 |
| 15000/4.5 | 2.69% | 6.31% / 3.78% | 0.990 | 0.79% | 0.967 |
| 16000/3.0 | 2.89% | 6.39% / 4.02% | 0.967 | 1.17% | 0.951 |
| 16000/3.5 | 2.71% | 6.47% / 4.05% | 0.973 | 1.06% | 0.956 |
| 16000/4.0 | 2.61% | 6.27% / 3.84% | 0.980 | 0.94% | 0.961 |
| 16000/4.5 | 2.54% | 5.83% / 3.43% | 0.987 | 0.85% | 0.967 |

| central depth at 15,000 K, log g 4.0 | non-LTE | LTE |
|---|---|---|
| He I 4026 | 0.411 | 0.399 |
| Si II 4128 | 0.345 | 0.378 |
| He I 4471 | 0.452 | 0.395 |
| Mg II 4481 | 0.576 | 0.493 |
| He I 4922 | 0.307 | 0.267 |
| He I 5876 | 0.467 | 0.328 |
| Si II 6347 | 0.276 | 0.274 |
| He I 6678 | 0.341 | 0.219 |
| H-gamma | 0.707 | 0.677 |
| H-beta | 0.722 | 0.649 |
| Ca II 8542 | 0.222 | 0.177 |
| P16 | 0.098 | 0.060 |
| P14 | 0.167 | 0.135 |
| P13 | 0.208 | 0.178 |
| P12 | 0.249 | 0.217 |

Each family fitted to the other's node spectra (an additive Chebyshev of order 2 solved
linearly, no rotation, the whole band, the fitted family's box as bounds):

| spectrum | fitted with | band | Teff (offset) | log g (offset) | residual rms | at a bound |
|---|---|---|---|---|---|---|
| TLUSTY 15000/3.0 | LTE box | RVS | 12837 (-2163) | 3.044 (+0.044) | 0.94% |  |
| BOSZ 16000/3.0 | TLUSTY | RVS | 17152 (+1152) | 3.286 (+0.286) | 0.96% |  |
| TLUSTY 15000/3.5 | LTE box | RVS | 13586 (-1414) | 3.510 (+0.010) | 0.74% |  |
| BOSZ 16000/3.5 | TLUSTY | RVS | 16777 (+777) | 3.683 (+0.183) | 0.70% |  |
| TLUSTY 15000/4.0 | LTE box | RVS | 14254 (-746) | 4.002 (+0.002) | 0.59% |  |
| BOSZ 16000/4.0 | TLUSTY | RVS | 16353 (+353) | 4.117 (+0.117) | 0.54% |  |
| TLUSTY 15000/4.5 | LTE box | RVS | 14173 (-827) | 4.633 (+0.133) | 0.41% |  |
| BOSZ 16000/4.5 | TLUSTY | RVS | 16095 (+95) | 4.547 (+0.047) | 0.40% |  |
| TLUSTY 15000/3.0 | LTE box | optical | 16000 (+1000) | 3.245 (+0.245) | 1.01% | yes |
| BOSZ 16000/3.0 | TLUSTY | optical | 15307 (-693) | 3.000 (+0.000) | 1.07% | yes |
| TLUSTY 15000/3.5 | LTE box | optical | 15963 (+963) | 3.782 (+0.282) | 0.86% |  |
| BOSZ 16000/3.5 | TLUSTY | optical | 15000 (-1000) | 3.280 (-0.220) | 0.90% | yes |
| TLUSTY 15000/4.0 | LTE box | optical | 15676 (+676) | 4.254 (+0.254) | 0.75% |  |
| BOSZ 16000/4.0 | TLUSTY | optical | 15000 (-1000) | 3.730 (-0.270) | 0.79% | yes |
| TLUSTY 15000/4.5 | LTE box | optical | 15350 (+350) | 4.692 (+0.192) | 0.66% |  |
| BOSZ 16000/4.5 | TLUSTY | optical | 15215 (-785) | 4.245 (-0.255) | 0.71% |  |

Without the Chebyshev nuisance the optical offsets are similar (log g +0.231 to +0.294 for
the non-LTE spectra fitted with the LTE box), while in the RVS band the non-LTE spectra at
15,000 K come out 2777-3119 K cool and the LTE spectra at 16,000 K 3142-6641 K hot: there
the nuisance absorbs part of the difference in mean depth, and Teff follows it.

The differences combine non-LTE with the families' other differences (TLUSTY/SYNSPEC 48
against ATLAS9/Synspec, atomic data, Grevesse & Sauval 1998 against the BOSZ solar
mixture), which this comparison does not separate. Its use is the bound it puts on what the
choice of grid does to the labels: with the nuisance, 0.19-0.28 dex in log g in the optical
and up to 2163 K in Teff in the RVS band.

### 6.6 Closed loop on an early-B pair

`scripts/bosz_lateb_closed_loop.py --library tlusty --band optical` simulates the pair E1
from `tlusty-bstar2006-r20000` (`closed_loop_optical_tlusty.json`; log in
`runs/tlusty_loop/`): 23,500 K, log g 3.95, v sin i 150 km/s and 10 M☉ with 17,300 K,
4.20, 90 km/s and 5.5 M☉, light fractions 0.852 and 0.148, on the orbit of the late-B
loop (P = 4.5 d, e = 0.05, i = 75°) and in its optical set-up (4280-4520 Å,
R = 10,000, S/N 150, 20 epochs, the same seed, default start). A first run stopped with
an out-of-memory error in JAX (an allocation of 0.95 GB); the rerun, unchanged,
completed.

| | primary | secondary |
|---|---|---|
| K injected → recovered (km/s) | 110.34 → 110.92 (+0.52%) | 200.63 → 192.40 (−4.10%) |
| Teff offset, default fit (K) | +54 (+1.69 sd) | −37 (−0.62 sd) |
| log g offset, default fit | −0.001 (−0.14 sd) | −0.011 (−0.59 sd) |
| v sin i offset, default fit (km/s) | −0.2 (−0.44 sd) | +6.0 (+3.17 sd) |
| light fraction injected → fitted | 0.852 → 0.848 | 0.148 → 0.152 |
| Teff offset, no nuisance (K) | +58 (+2.08 sd) | −13 (−0.23 sd) |
| Teff offset, log g held at the truth (K) | +64 (+4.44 sd) | −12 (−0.27 sd) |
| EW in the window, injected → disentangled (Å) | 10.15 → 11.95 | 11.70 → 1.38 |

The disentangling ran its 250 steps without meeting its convergence test, as the
optical late-B runs did, and took 357 s; e came out 0.045 against 0.05. In the default
fit the secondary's v sin i is the one label outside two standard deviations; holding
log g at the truth narrows the primary's Teff interval, and its offset becomes 4.4 of
them. An error of 8.2 km/s in K2
displaces the secondary's lines by up to that amount in the epochs, which the label
fit can absorb as broadening; this explanation was not tested (a label fit at the true
orbit would test it). The disentangled spectra exchange smooth flux (difference
constants −0.0075 and +0.0430), and the 15% secondary loses 88% of its equivalent
width in the window, as in the late-B pairs (Sect. 2.5); the epoch comparison does
not use the disentangled spectra and is not affected. One pair is a demonstration
that the non-LTE entries work end to end in the label fit with two labels per star,
not a calibration. The RVS loop was not run on these entries.

### 6.7 Not done

- The other compositions (BC, BL, BS, BT: 2, 1/2, 1/5 and 1/10 Z☉, 356-362 MB each) would
  give an [M/H] axis of +0.30, 0, −0.30, −0.70 and −1.00, unequal steps that the Hermite
  form of the cubic handles. Each needs its own pinned digest.
- The 10 km/s sets (supergiants, log g ≤ 3.0) are not registered.
- The authors have not been asked about the current location of the grid or about the
  terms for the grid files.
