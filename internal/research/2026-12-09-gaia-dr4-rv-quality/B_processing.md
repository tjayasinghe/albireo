# DR4 radial velocities: derivation, uncertainties and validation

Agent report from the research of 2026-12-09 (Opus), condensed by the lead session; the
agent's transcript was not kept. Sources: Sartoretti et al. (arXiv:2612.05093, [S]),
Blomme et al. (arXiv:2612.04042, [B]), the DR4 documentation chapter 6 and data model
([D]), Seabroke et al. (arXiv:2612.06128), Frémat et al. (arXiv:2612.06096), the
known-issues page as of 2026-12-09, and for DR3 Katz et al. 2023 [K23], Blomme et al.
2023 [B23], Babusiaux et al. 2023 [Bab23]. "S" = stated in text, "F" = read from a figure.

## (a) Per-transit pipeline

- Three modules, each a CCF per CCD spectrum combined on a common velocity grid: RvDir
  (Pearson correlation in direct space), RvFou (Fourier CCF), RvMdM (minimum distance).
- G_RVS_ext <= 11: median of the three modules (origin of the final value: RvDir 48%,
  RvMdM 26%, RvFou 23%, mean of two 3%). G_RVS_ext > 11: RvFou only (B footnote 11: the
  other two show a repeating pattern for faint stars). Recorded in `radial_velocity_status`.
- Bright/NSS mode measures on each CCD spectrum separately. No epoch RVs for G > 14.
- Search range +-1000 km/s; wavelength range 846-870 nm; masked: cosmic rays, saturation,
  bad deblending. Masking of the Ca II cores: not stated.
- Two passes (G <= 12): vbroad from an unbroadened template, then the template broadened
  by a law in log Teff, published as `rv_template_vsini`: 0 km/s (D ch. 6) or 5 km/s (data
  model) for log Teff <= 3.8, 100 km/s above 3.9, linear between.
- TodCor only at G <= 12 (S, D; B says < 11); double-lined transits go to
  `rvs_epoch_parameters_double`.
- Emission lines: CNN at G <= 13; transits with emission get no RV; sources with
  `fraction_emission_lines` > 0.4 have all RVs invalidated.
- Normalisation: G <= 12, median flux > 30 e-, 3500-6500 K: second-degree polynomial with
  [-3, +10] sigma clipping; low flux or Teff <= 3500 K: median; hot stars (>= 6500 K,
  G <= 12): template-based; G > 12: a flux offset to the expected flux, then median. The
  template is normalised in the same way. B 4.4: the published continuum of bright stars
  is "clearly too low" in some spectra.
- 66 months (2014-07-25 to 2020-01-20), 27 billion CCD spectra, 6.91 billion epoch
  spectra, 83% with S/N < 1.

## (b) Templates

- 6639 synthetic spectra: MARCS (3828; 2500-7000 K; 100 K steps to 3900 K, then 250 K;
  log g -0.5 to 5.0; [Fe/H] -5 to +1) and TLUSTY/SYNSPEC (2811; 7000-55000 K).
- Selection: nearest grid point by D = |dTeff|/100 + |dlogg|/3 + |d[Fe/H]|/2.
- Parameter sources by priority (S Table B.1): literature 1.5%, GSP-Spec 1.5%, ESP-HS 1%,
  ESP-UCD, Andrae 2023 18%, GSP-Phot 63%, DetermineAp 0.5%, default 5500/4.5/0 for
  G > 12 14.5%. `rv_atm_param_origin`: 000 default, 111 GSP-Phot, 2xx ground-based,
  333 DetermineAP, 444/440 GSP-Spec, 550 ESP-HS, 600 ESP-UCD, 777 Andrae, 888 invalid.
- ReDetermineApHotStars for Teff > 6500 K and G <= 12 (1,134,257 stars); its template
  parameters "may be very different" from the star's.
- Template convolved with the along-scan LSF per CCD, FoV and time (1 h units).
- Template mismatch: hot stars given a cool template err by about 100 km/s; Ca II +
  Paschen blends; spurious CCF peaks at +-450 and +-930 km/s; TiO in M stars gives
  "variability which is not physical".

## (c) Epoch RV error

- D eq. 6.7: `radial_velocity_error` = sqrt(A + B(G) raw^2), A = 0.02 (floor 0.141 km/s),
  raw = `raw_radial_velocity_error`.
- D eq. 6.10: B(G) = 7.8146038320653192e-04 G^5 - 2.8485029136372929e-02 G^4
  + 3.8110718469028160e-01 G^3 - 2.2406743009303907 G^2 + 5.3790510926722277 G
  - 2.7580932807261211, fitted over G_RVS 3-14.

| G | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 13.5 | 14 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B | 1.385 | 0.806 | 0.398 | 0.331 | 0.563 | 0.930 | 1.240 | 1.368 | 1.349 | 1.473 | 2.378 | 3.440 | 5.142 |
| sqrt(B) | 1.18 | 0.90 | 0.63 | 0.58 | 0.75 | 0.96 | 1.11 | 1.17 | 1.16 | 1.21 | 1.54 | 1.86 | 2.27 |

- Calibrated on z = (RV_i - median)/sigma_i with the dispersion (P84.15 - P15.85)/2;
  A set so that high-quality ground-based stars have z ~ 1. Not applied to the
  double-lined table.
- B Fig. 16 (valid epochs): S: the median z-dispersion is "somewhat below 1.0" (errors
  over-estimated). F: all stars 0.6-0.8 at G 3-9.5, 0.9-1.0 at G 10.5-13.5, rising
  steeply at 13.6-14; best-quality stars 0.85-1.0 over G 5-13.5.
- D Fig. 6.27 (F), mode of the unit-weight error by template: 0.9-1.05 for FGK at
  G 7.5-12, 1.2-1.3 at 7000-8000 K, above 1.5 for Teff > 8000 K and < 3600 K.
- `radial_velocity_error` has a discontinuity at G = 12 (flux offset fainter than 12).

## (d) Source RV

- Method 1 (G <= 11): median of the valid epoch RVs;
  sigma_raw = sqrt(pi/2) sigma / sqrt(rv_nb_transits).
- Method 2 (G > 11): RvFou epoch CCFs combined into one CCF; Zucker (2003) variance.
- Method 5: scan-angle model (about 6000 sources).
- S eq. 8: sigma = f sqrt(sigma_raw^2 + 0.112^2), f = 1 at G <= 11, 1.3 at 11 < G <= 14,
  a cubic above 14 (1.30 at 14, 1.56 at 15, 2.48 at 16). Calibrated against APOGEE DR17.
- 250,019,611 produced; 84,672,577 valid (bright 37,971,446; faint 46,701,131).
- `rv_invalid_reason` bits: 0 hot (G <= 12 and template Teff > 14500 K, or G > 12 and
  > 8500 K); 2 suspected SB2 (`fraction_double_lined` >= 0.1); 3 emission; 5 G > 16;
  8 error > 1000; 9 spurious CCF peak; 12 |RV| > 1000; 20 template mismatch; 22
  contaminated; 23 outlier probability; 24 no RV; 25 G <= 11 and std >= 577; 26 G > 14
  with template Teff outside 3700-6500 K; 27 no atmospheric parameters; 28 one transit.

## (e) Zero point

- Stage 1: median offsets per trending epoch set to zero. Stage 2: a 7th-degree
  polynomial in G per FoV x CCD row, fitted over G 3.5-13, held constant outside; applied
  by shifting the CCD wavelengths (DR3 published a formula instead); published per epoch
  as `rv_systematic_corr`. D Fig. 6.13 (F): about 0 at G 4-9, a dip of -0.15 to -0.2 at
  G 9-10, about +1 at G 13, +1.5 to 2 km/s at G 14; larger for CCD rows 4 and 7.
- D 6.4.8.6: the correction "does not eliminate the magnitude-dependent offset on an
  individual star basis".
- Accuracy of valid epochs against Soubiran 2018 + APOGEE DR17 (B Fig. 15, D Fig. 6.22;
  F): +0.25 at G ~3.2, +0.1 at 4-4.5, 0 +- 0.07 over G 5-12.5, +0.1-0.3 at 13-13.5,
  +0.4-0.6 at 13.7-14. S: "for most of the range, the accuracy is below 50 m/s".
- Absolute zero point tied to the RV standards (Soubiran 2018 CU6GB-cal, 2973 stars, and
  XHIP stars brought to that scale). Gravitational redshift and convective shift: not
  stated. No dependence on Teff, colour or sky position quantified apart from hot stars.

## (f) Hot and cool stars

- B Fig. 8 (F): G <= 12 valid points near 0 up to about 13000 K, then -5 to -10 km/s at
  13000-14500 K; 12 < G <= 14 valid points near 0 to about 8500 K.
- Valid sample: 96.2% at 3500-6500 K, 3.2% at 6500-8500 K, 0.4% < 3500 K, 0.2% > 8500 K.
- `rv_renormalised_gof` unreliable for template Teff <~ 3625 K and for bright hot stars.

## (g) Validation numbers

Epoch external precision, non-blended transits (D Fig. 6.22 / B Fig. 15, F; robust
dispersion of the residuals):

| G | 3-5 | 6 | 7 | 8.5 | 9.5 | 10.3 | 11.5 | 12.5 | 13.3 | 14 |
|---|---|---|---|---|---|---|---|---|---|---|
| km/s | 0.13-0.15 | 0.2 | 0.25 | 0.4 | 0.55 | 1.0 | 2 | 4.5 | 9 | 20-25 |

- Deblended epochs: precision 20-30% worse, no offset.
- Median `radial_velocity_single_error` (S Fig. 6, F), 3500-6500 K: 0.13 at G 4-7, 0.15
  at 9, 0.2 at 10, 0.35 at 11, 0.6 at 12, 1.3 at 13, 3 at 14, 7 at 15, 15 at 16;
  6500-8500 K: 0.3 at 6, 0.6 at 9, 1.5 at 10.8, 4 at 12.5, 10 at 14; > 8500 K: 0.5 at
  G 5, 1 at 8.5, 3-7 at 10-11.
- Epoch outliers: contamination below 1% up to G 13.2, about 7% at 14.
- Epochs: 1,349,351,185 produced, 695,483,605 valid (S, D).

## (h) Variability indicators

- `rv_renormalised_gof` = sqrt(4.5 nu) (RUWE^(2/3) + 2/(9 nu) - 1), nu = N - 1, with the
  mode of the unit-weight error from a table in template Teff x G (5.5 <= G <= 12).
- `rv_chisq_pvalue` for G <= 14, outlier transits excluded; at G >= 13.5 "often below
  1E-16".
- Suggested variables: `rv_chisq_pvalue` < 0.01, `rv_renormalised_gof` > 4,
  `rv_nb_stat_transits_robust` >= 10. No constant-star criterion stated.

## (i) Deblending and contamination

- Deblending raises the flux standard deviation by about sqrt(2); no velocity offsets;
  about 24% of a source's transits deblended at G <= 14.
- `is_contaminated` (epoch bit 8): recovers about 87% of contaminated transits, at about
  6 valid transits flagged per contaminated one.

## (j) FoV and CCD row

- Zero-point polynomial, wavelength calibration and LSF are all per FoV (and CCD row or
  CCD). Residual offsets by FoV or row after correction: not quantified anywhere.

## (k) Resolution

- R ~ 11,500; native sample 0.02453 nm; resampling degrades the resolution by about 4%.

## (l) DR3 against DR4

| Item | DR3 | DR4 |
|---|---|---|
| Span | 34 months | 66 months |
| Valid source RVs | 33,812,183 (G_RVS <= 14) | 84,672,577 (G_RVS <= 16) |
| Epoch RVs | not public | public for G <= 14 |
| Constant error term | 0.113 km/s | 0.112 km/s, then x f |
| Magnitude trend | K23 eq. 5 (user-applied, ~0.4 km/s at 14) | corrected in the pipeline |
| Hot stars | B23: RV - 7.98 + 1.135 G for 8500-14500 K | built in |
| Formal precision | 1.3 km/s at G 12, 6.4 at 14 | ~0.6 at 12, ~3 at 14 (F) |

## Inconsistencies between documents

1. Epoch error: D eq. 6.7 has sqrt(A + B sigma^2); B App. B.3 prints sqrt(A + B sigma).
2. The vsini law below log Teff 3.8: 0 km/s (D ch. 6) or 5 km/s (data model).
3. TodCor limit G <= 12 (S, D) or < 11 (B).
4. Epoch counts differ between S/D and B.

## Not found

Gravitational-redshift treatment; Ca II core masking; residual offsets by FoV, CCD row,
sky position, colour or Teff; the coefficients of `rv_systematic_corr`; numbers in the
validation chapter 19.11 (it lists tests only). The known-issues page has no item on RV
values or errors.
