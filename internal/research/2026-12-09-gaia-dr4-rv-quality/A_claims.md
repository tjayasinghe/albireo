# DR4 radial-velocity quality: claims in the release papers

Agent report from the research of 2026-12-09 (Opus), condensed by the lead session; the
agent's transcript was not kept. Sources, all v1 of 1-3 December 2026: Blomme et al.
(arXiv:2612.04042, "B"), Lobel et al. (2612.02866, "L"), Gaia Collaboration, Brown et al.
(2612.06191, "Br"), Sartoretti et al. (2612.05093, "S"), Fabricius et al., catalogue
validation (2612.02792, "F"), the SB1 paper (2612.07386), the massive-star multiplicity
paper (2612.04293, "M"), the DR4 documentation chapter 6 ("doc") and the known-issues
page. The RV validation paper (Katz et al.), the outlier paper (Snaith et al.), the SB2
paper (Damerdji et al.) and the mean-spectra paper (Seabroke et al.) are listed as
"Expected 2027" on the ESA papers page (2026-12-09). "Read" = taken from a figure (about
5-10% on logarithmic axes, 0.01-0.02 km/s on the accuracy panels); "stated" = printed.
G is G_RVS (`external_apparent_grvs` drives the processing).

## A. Epoch-RV accuracy and zero point

- A1 (stated, B Sect. 6, Fig. 15): "for most of the range, the accuracy is below
  50 m s-1"; exceptions at the very bright and the faint end. Valid epochs
  (`rv_invalid_reason = 0`), against Soubiran et al. 2018 highest-quality stars and
  APOGEE DR17 for G > 8.5; median of Gaia - ground per 0.5 mag.
- A2 (read, B Fig. 15, not blended; km/s): G 3: +0.22; 3.5: +0.13; 4: +0.10; 4.5-9: -0.01
  to +0.03; 9.5: +0.05; 10: +0.06; 10.5-12.5: +0.02 to +0.04; 13: +0.06; 13.5: +0.19;
  14: +0.40 (interval -0.2 to +0.65).
- A3: deblended epochs, "no effect on the accuracy"; read: -0.04 to +0.06 over 7.2-12.7;
  +0.20 at 13.2; +0.62 at 13.7.
- A4 (read, doc Fig. 6.22, 0.2 mag bins): about 0 for G 5-9; +0.05 to +0.09 at 9.3-9.9;
  0 to +0.05 for 10-13; +0.17 (13.3), +0.32 (13.7), +0.58 (13.9); +0.62 (2.7), +0.24 (3.7).
- A5-A8: zero point corrected per trending epoch (medians to zero) and by a 7th-degree
  polynomial in G per FoV x CCD row (G 3.5-13), applied to the CCD wavelengths and
  published as `rv_systematic_corr`. Uncorrected offsets (read, doc Fig. 6.13, FoV 0):
  row 4 about 0 (G 4-8), -0.15 (9), +0.25 (11), +0.65 (12), +1.05 (13), +1.7 (14); row 6
  -0.28 (9), 0 (11.5), +0.15 (13), +0.6 (14); row 7 up to +2 (13.5). The correction "does
  not eliminate the magnitude-dependent offset on an individual star basis, it does so on
  the median".
- A9 (read, B Fig. 8; source RV - reference against template Teff): G <= 12: 0 to +1 at
  6-10 kK; -1 at 11 kK; -4 at 12-13 kK; -10 at 13.5 kK and -16 at 14.5 kK (both valid).
  12 < G <= 14: 0 +- 1 to 8 kK; -2 at 8.5 kK; -5 to -7 at 9-11 kK.
- A10: invalid where G <= 12 and template Teff > 14,500 K, or G > 12 and > 8,500 K.
- A11 (stated, F Sect. 8): RV_Gaia - RV_APOGEE rises by 0.15 km/s per dex decrease in
  [M/H], "as in Gaia DR3".
- A12 (stated, F): 159 open clusters, median - Survey of Surveys: +0.31 km/s, MAD 0.79.

## B. Epoch-RV precision and error calibration

- B1 (stated, B): "precision is better than 1 km s-1 up to G_RVS magnitude 10 ...
  reaching ~20 km s-1 at G_RVS magnitude 14" (the caption says the internal
  `radial_velocity_error`; statistic not stated).
- B2 (read, B Fig. 15, not blended; km/s): G 3: 0.09; 4-5: 0.16-0.18; 6: 0.20; 7: 0.24;
  8: 0.36; 9: 0.48; 10: 0.78; 11: 1.5; 12: 3.1; 13: 7.2; 13.5: 10.4; 14: 18.5.
- B3: deblended 20-30% worse (stated); read: 7.2: 0.33; 8.2: 0.44; 9.2: 0.63; 10.2: 1.1;
  11.2: 2.25; 12.2: 4.8; 13.2: 10; 13.7: 16.
- B4 (read, doc Fig. 6.22; external precision = robust dispersion of Gaia - ground,
  Katz et al. 2019 Sect. 5.3): 3.3: 0.16; 4: 0.15; 5: 0.17; 6: 0.20; 7: 0.23; 8: 0.36;
  9: 0.46; 10: 0.75; 11: 1.4; 12: 2.9; 13: 7.0; 13.5: 11; 13.9: 29.
- B5-B6: `radial_velocity_error` = sqrt(0.02 + B(G) raw^2) (doc eq. 6.7; B App. B.3
  prints A + B(G) raw). sqrt(B): G 3: 1.18; 4: 0.90; 5: 0.63; 6: 0.58; 7: 0.75; 8: 0.96;
  9: 1.11; 10: 1.17; 11: 1.16; 12: 1.21; 13: 1.54; 14: 2.27.
- B7-B8 (read, doc Figs. 6.14-6.15): uncorrected internal z dispersion 1.9 (G 3-4), 1.4
  (5), 1.05 (7.5), 1.1 (9-11), 1.2 (12), 1.4 (13), 2.4 (14); after correction about 1.0
  internally, 0.6-0.8 at G 4-7 against high-quality ground-based stars.
- B9 (stated, B Sect. 6, Fig. 16): per source, half the 15.85-84.15 percentile range of
  (RV_i - median)/err_i; median per 0.25 mag. "somewhat below 1.0 for part of the
  magnitude range, which suggests that the radial_velocity_error are over-estimated";
  with the best ground-based stars "the over-estimate is minor".
- B10 (read, B Fig. 16). All stars: G 3: 0.70; 4-4.5: 0.70-0.72; 5: 0.62; 5.75: 0.57;
  7: 0.84; 8: 0.81; 9: 0.75; 10: 0.80; 11: 0.95; 11.25-13.25: 0.97-1.00; 13.5: 1.03; both
  curves above 2 at G 13.6-13.75 (not mentioned in the text). Best-quality stars:
  0.82-0.97 for G 5-8; 0.86-0.90 for 8.25-10.5; about 1.0 for 11.5-13.5.
- B11: floor of `radial_velocity_error` 0.14-0.15 km/s for G 3-7; a jump at G = 12.
- B13 (S eqs. 2-3): S/N = S sqrt(n_ccd) / sqrt(S + S_stray + RON^2), S = 10^(-0.4 (G -
  ZP)) t n; t = 4.4 s, n = 1000 samples, S_stray ~ 70 e-, RON^2 = 9, n_ccd = 3.
- B14 (stated, L): at the faint end `rv_mean_of_errors_robust` "does not increase
  sufficiently fast"; the excess of p <= 1e-16 "should not be interpreted as evidence" of
  variability.
- B15 (F Sect. 8.1): 19,314 members of 159 open clusters (Hunt & Reffert 2024), source
  RVs: residual from the cluster median MAD 3.56 km/s; residual/error MAD 1.06, "would
  indicate that uncertainties are underestimated by a factor 1.6", called inconclusive.
- B16 (F Sect. 8.2): wide binaries (El-Badry et al. 2021), normalised difference "broadly
  follows the expected unit Gaussian" with a "moderate excess of outliers".
- B17 (read, doc Fig. 6.27; mode of the unit-weight error by template Teff and G):
  0.9-0.95 for 4000-6800 K at G 8.5-11; 1.0-1.05 at G 11-12 and at G < 8 for 4000-6000 K;
  above 1.5 for Teff < 3700 K at G < 9; 1.3-1.5 for 7000-8000 K at G < 8; 1.25-1.5 and
  above for hot stars.

## C. Source-level velocities

- C1-C2: method 1 (G <= 11) median of valid epoch RVs, sigma_raw = sqrt(pi/(2N)) sigma;
  method 2 (G > 11) combined CCF; error sqrt((f sigma_raw)^2 + 0.112^2) as printed by
  this agent (agent B reads S eq. 8 as f sqrt(sigma_raw^2 + 0.112^2); to be checked on the
  data), f = 1, 1.3 (11 < G <= 14), cubic above 14.
- C5: 250,019,611 with `radial_velocity_single`, 84,672,577 valid.
- C6 (read, doc Fig. 6.24; median `radial_velocity_single_error`, 3500-6500 K): G 3-4:
  0.13; 5-7: 0.12; 8: 0.14; 9: 0.16; 10: 0.21; 11: 0.34; 12: 0.75; 13: 1.5; 14: 3.4;
  15: 8; 16: 15.
- C7 (read, Br Fig. 8; DR4/DR3): 4: 0.13/0.15; 6: 0.12/0.135; 8: 0.14/0.17; 10: 0.22/0.28;
  11: 0.37/0.55; 12: 0.75/1.25; 13: 1.6/2.8; 14: 3.6/6.3.
- C10: valid sample 96.2% at 3500-6500 K, 3.2% at 6500-8500 K, 0.4% <= 3500 K, 0.2%
  > 8500 K.

## D. Epoch flags and counts

- D1: 6,910,785,949 epoch spectra of 296,037,326 sources; 1,350,138,497 epoch RVs for
  40,528,415 sources (external G <= 14); 696,260,959 valid for 29,956,949 sources.
- D2: epoch `rv_invalid_reason` bits (per cent of transits): 1 hot 1.665; 3 emission
  0.023; 6 large error 0.002; 8 contamination 0.363; 9 outlier probability 43.913; 10
  scan angle 0.011; 11 no RV 6.130; 12 std >= 577 0.258; 13 template mismatch 1.588; 14
  method discrepancy 0.001; 15 duplicated 0.016; 16 one transit 0.191; 62 SB2 0.010.
- D3: bit 9 where `rv_outlier_probability` > 7.0 - 0.5 G for G 12-14 (computed for
  G > 11 and template Teff 3700-6500 K), or `rv_outlier_condition` >= 0.76.
- D4: contamination after bit 9 "below 1% up to G_RVS = 13.2", about 7% towards 14.
- D5: G <= 11 median of three modules (final value from RvDir 48%, RvMdM 26%, RvFou 23%);
  RvFou only fainter.
- D6: template broadening 0 km/s at log Teff <= 3.8, 100 km/s at >= 3.9, linear between.
- D7: spurious CCF peaks at +-450 and +-930 km/s; non-physical RV variability of the
  coolest stars with molecular bands.

## E. Time-series statistics (Lobel et al.)

- 47 parameters; 40,005,978 sources with at least 2 transits; 1,343,407,434 RV transits,
  80.41% robust. `rv_chisq_pvalue`: about 30 of 40 million sources have P <= 0.05, 21.99
  million P <= 1e-16.
- RV-constant bulk: robust amplitude below about 2 km/s; `rv_amplitude_robust` not to be
  trusted at G >= 13.
- `rv_renormalised_gof` > 4: variability probability above about 99%; only for
  5.5 <= G <= 12 and template Teff < 14,500 K.

## F. Use by the NSS pipeline

- The SB1 pipeline takes valid epoch RVs and inflates their errors by the astrometric
  excess noise "to account for the wavelength zero-point fluctuations arising from the
  astrometry and slitless nature" of the RVS.

## Inconsistencies noted

1. The error model: linear in B App. B.3, quadratic in the documentation; the floor of
   Fig. F.1 (0.141 km/s) matches the documentation.
2. "Precision" in B Fig. 15 is the internal error; in doc Fig. 6.22 the robust dispersion
   against ground-based velocities. The curves nearly coincide except in the faintest bin.
3. Direction of the error miscalibration: over-estimated at G 4-10 (B), under-estimated at
   the faint end (L), under-estimated by 1.6 in clusters at source level (F, inconclusive).

## Not found

Epoch accuracy or precision against Teff, log g, [Fe/H], vbroad, S/N or the number of
transits (only the hot-star figure and the unit-weight-error map); residuals by field of
view, CCD row or time after correction; dependence on sky position or crowding; the
selection of the reference sample of B Figs. 15-16 (a technical note, Marchal 2025).
