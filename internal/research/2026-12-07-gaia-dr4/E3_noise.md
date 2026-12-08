# The noise of the published epoch spectra

Agent report from the research workflow of 2026-12-07 (Opus).

## Summary

I measured the noise in real DR4 epoch spectra of six constant, slowly rotating single stars with G_RVS 6.76 to 9.86 (438 transits from DataLink). The method was pairwise transit differences and leave-one-out residuals. Every pair fit includes a smooth continuum term, a first-order velocity shift, a line-depth offset and an LSF-width term. Every estimator was then calibrated by pushing a simulation of the documented resampling through the same code.

1. The released data model states that both the fluxes and the squared uncertainties of each CCD spectrum are linearly interpolated onto the grid. The published flux_error is therefore the per-detector-sample error and is not reduced by the interpolation. The interpolation alone would make the true variance 2/3 of flux_error^2.
2. Measured in the continuum, the true variance is 0.726 ± 0.004 × flux_error^2. The six stars range from 0.716 to 0.739, with no trend with G_RVS. So flux_error overstates the per-pixel scatter by 1/0.852 (17%) rather than understating it. This is 1.089 ± 0.006 times the interpolation-only prediction.
3. The lag-1 correlation is 0.242 ± 0.005 for the four stars with G_RVS ≥ 8, against 0.236 predicted for linear interpolation (pooled definition). It rises to 0.25-0.29 for G_RVS < 7.5, where line systematics add to it. Lags 2-5 are 0.016-0.018, where AR(1) would give 0.059, 0.014, 0.003, 0.001. The true shape is therefore MA(1) plus a weak broad tail, but the best-fitting AR(1) (phi 0.240, scale 0.725) captures about 95% of the improvement over a diagonal model. Parameter errors then come out within ±5% (in sigma).
4. The diagonal model with flux_error left unscaled also gives parameter errors within -4% to +3%, because the overstatement and the ignored correlation cancel. Its chi^2/dof is 0.73. A noise scale fitted freely on a diagonal model would converge to 0.73 and make the errors 12-18% too small.
5. The correlation is periodic along the grid at the beat frequency 0.018-0.0195 cycles per sample (period about 52 samples). The amplitude is about 0.9 of the documented-model prediction. It is weak because three CCDs with independent phases are averaged, and it cannot be predicted without the CCD wavelength solutions.
6. Line pixels carry extra correlated structure that grows with S/N. Per-transit line depths scatter by 0.8-1.5% rms (an additive offset f -> f + delta(1-f)). Transits before the decontamination at OBMT revolution 1317 have lines 4-5% shallower and 2.4-3.7 times the residual variance in lines.
7. About 2% of transits (7 of 356 after decontamination) have flux_error inflated 1.08-3.5 times. For these the real scatter follows expected_sig_to_noise from EPOCH_PARAMETERS_RVS_SINGLE.
8. The test of the normalisation_method 3 scaling confirms the documentation: flux_error is divided by the same median as flux. The photon-noise slope matched the electron count from grvs_flux to 1.024-1.044. If the errors were not divided, the ratio would be m^2 = 0.86-0.96.

## Findings

### epoch spectrum resampling and error propagation

Each CCD spectrum is normalised, then its flux AND its squared uncertainty are linearly interpolated onto the 0.025 nm grid. The n CCDs are averaged: flux = sum(f_j)/n, sigma = sqrt(sum sigma_j^2)/n. The combined spectrum is then renormalised. Because the variance is interpolated linearly, flux_error^2 at a grid point is the detector-sample variance, not the reduced variance ((1-t)^2+t^2)v of an interpolated value.

*Evidence:* Data model text: 'The fluxes and uncertainties-squared of the CCD spectra are linearly interpolated onto a fixed wavelength grid'. The text also gives the two combination formulas.

*Source:* https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_spectroscopy/ssec_dm_rvs_epoch_spectrum.html (Section 25.18.3, flux and flux_error), Documentation release 1.0, generated 30 Nov 2026 (local copy saved by task A)

*Kind:* documented

### predicted noise from the documented resampling

With independent detector samples of width 0.02453 nm and three CCDs at random phase, the documented resampling predicts: true variance / published flux_error^2 = 0.6666; lag-1 correlation 0.236 (pooled, ratio of mean covariance to mean variance); lags 2 and above exactly 0, an MA(1) shape. The variance ratio is modulated with period 52.19 samples, fundamental amplitude 0.10 for three CCDs and 0.20 for one. The albireo figure of about 0.27 is a per-pixel mean for a single interpolation, not the pooled value a stationary likelihood needs.

*Evidence:* Monte Carlo over detector phases: nccd=3 gives a ratio of 0.6666 ± 0.0011 and lag-1 to 5 of [0.236, 0, 0, 0, 0].

*Source:* scripts/interp_prediction.py -> results/interp_prediction.txt

*Kind:* inferred

### variance scale of flux_error

For full-CCD continuum pixels (template > 0.97) of post-decontamination transits, the true per-pixel variance is s × flux_error^2 with s = 0.726 ± 0.004 (mean ± SEM over 6 stars, sd 0.009). The per-star values are 0.739, 0.729, 0.716, 0.721, 0.729, 0.719 at G_RVS 6.76, 7.45, 8.04, 8.18, 9.41, 9.86. The error factor is sqrt(s) = 0.852 ± 0.003, so flux_error overstates the scatter by 17%. This is 1.089 ± 0.006 times the documented-model prediction of 0.667. Over all full-CCD pixels including lines, s = 0.72-0.73 for G_RVS ≥ 8 and 0.75-0.78 for G_RVS < 7.5.

*Evidence:* Raw pair differences with no model give a continuum variance of 0.717-0.767, against 0.656-0.676 in the simulation. The MAD-based variance agrees with the plain variance (0.70-0.75), and no |z| > 5 pixels remain in the clean set. The noise is Gaussian.

*Source:* E3_EXTRA=add,lsf E3_POLYDEG=8 python -I scripts/run_real_clean.py ...; scripts/sim_documented.py; scripts/final_summary.py -> results/final_summary.csv

*Kind:* measured

### lag-1 correlation

The bias-corrected lag-1 correlation is 0.254, 0.242, 0.229, 0.243 for the four G_RVS ≥ 8 stars (mean 0.242 ± 0.005, per-star SE about 0.007). It is 0.285 and 0.253 for G_RVS 6.76 and 7.45. Continuum-only values: 0.252, 0.237, 0.230, 0.231 (G_RVS ≥ 8) and 0.270, 0.252 (bright). These agree with the 0.236 predicted for linear interpolation.

*Evidence:* The same pipeline applied to simulated documented noise returns 0.213-0.224 for a true value of 0.236 (fit and LOO bias of about -0.017). Corrected value = real - sim + 0.236. The uncertainty comes from disjoint pairings (each transit used once).

*Source:* results/real_clean_deg8_add,lsf/summary_*.json and results/sim_deg8_addlsf/summary_*.json; results/final_summary.csv

*Kind:* measured

### correlation shape at lags 2-5 (AR(1) versus MA(1))

After bias correction, the lag-2 to lag-5 correlations for G_RVS ≥ 8 average 0.016, 0.017, 0.018, 0.016 (individual stars -0.000 to 0.029). For G_RVS < 7.5 they are 0.02-0.06. AR(1) with phi 0.242 predicts 0.059, 0.014, 0.003, 0.001. The shape is MA(1), as linear interpolation implies, plus a weak flat tail of about 0.02 that dies out by lag about 8. With only a degree-2 continuum polynomial, lags 2-10 were 0.02-0.08. Degree 8 removes this, so most of the long-range correlation is a per-transit continuum difference.

*Evidence:* Pooled lags 1-10 with degree 2, 8 and 16. Degree 16 drives them negative (about -0.02, the overfit bias), which is why degree 8 was adopted.

*Source:* results/pairs_deg2, pairs_deg8, pairs_deg16 (scripts/table_pairs.py); results/final_summary.csv

*Kind:* measured

### best-fitting AR(1) and the consequences of each covariance model

The AR(1) that minimises KL divergence for the measured noise has phi = 0.240 and scale 0.725 (error factor 0.852), with KL of 1.5e-3 per sample. A diagonal model at the best scale has 3.2e-2 per sample. Estimator variance claimed / true, for a continuum level, a line amplitude (sigma 1.3 px) and a velocity: diagonal with unscaled flux_error 0.93/0.97/1.07; diagonal with fitted scale 0.73 about 0.67/0.71/0.77 (errors too small by 12-18% in sigma); AR(1) phi 0.24 with scale 0.726 1.10/1.04/0.96; MA(1) with scale 0.726 exactly 1. The efficiency loss of the diagonal model is at most 1.3% in variance.

*Evidence:* Exact Gaussian algebra on a 961-sample Toeplitz covariance, and a grid search over phi with the scale solved analytically.

*Source:* scripts/cov_model_efficiency.py 0.242 0.726 -> results/cov_model_efficiency_measured.txt; scripts/ar1_kl_fit.py and grid -> results/ar1_kl_grid.txt

*Kind:* inferred

### periodicity of the noise along the grid

Stacked power spectra of z^2 from per-transit LOO residuals show excess power at 0.012-0.028 cycles per sample, peaking at 0.018-0.0195 (beat with 0.02453 nm samples: 0.0192). The excess is 0.08-0.26 over the floor, against 0.20-0.32 in the documented-model simulation, giving amplitude ratios of 0.35-1.12 (median about 0.9). The z_k z_{k+1} product is modulated more weakly (excess 0.02-0.16, near the noise level of the control bands). The modulation is present and consistent with linear interpolation, diluted by averaging three CCDs.

*Evidence:* Band-averaged power relative to the median power at 0.03-0.1. Control band 0.040-0.056: -0.015 to 0.059.

*Source:* scripts/periodicity.py, results/periodicity_real_clean.png, periodicity_sim.png; inline band-power comparison on results/real_clean_deg8_add,lsf vs results/sim_deg8_addlsf loo_power_*.npz

*Kind:* measured

### line cores versus continuum

After removing per-transit continuum (degree 8), shift, line-depth offset and LSF-width terms, variance scale and lag-1 by template depth are: continuum 0.716-0.739 / 0.23-0.27; wings (0.85-0.97) 0.716-0.813 / 0.22-0.29; lines (0.6-0.85) 0.75-0.81 / 0.24-0.33 for G_RVS ≥ 8 and 0.88-1.06 / 0.35-0.42 for G_RVS < 7.5. The excess in lines grows with S/N and is a correlated mismatch between transits, not white noise. The published error does follow photon noise into the lines: flux_error / continuum flux_error is 0.67-0.74 at template < 0.6.

*Evidence:* Without the depth-offset term, the deep-line (< 0.6) variance was 1.43-1.69 for the bright stars and 0.79-0.94 for the fainter ones. The excess correlates with depth (1 - T), not with the gradient |dT|.

*Source:* results/real_clean_deg8 and results/real_clean_deg8_add,lsf summaries; gradient/depth regression run inline on power_*.npz

*Kind:* measured

### per-transit line-depth scatter

Fitting f = T*P8 + delta*(1-T) + shift to each transit against a leave-one-out template gives an intrinsic rms of delta, after the formal error is removed in quadrature, of about 0.010 (G_RVS 6.76), 0.010 (7.45), 0.008 (8.04), 0.011 (8.18), 0.014 (9.41) and 0.015 (9.86). Line depths therefore vary from transit to transit by about 1% (0.8-1.5%), with chi^2/dof of delta between 2.3 and 18. Cause not determined: an additive offset such as straylight or background, or an LSF change.

*Evidence:* rms(delta) 0.010-0.018 against median formal errors of 0.0024-0.010 (formal error inflated for the measured correlated noise).

*Source:* python -I scripts/additive_offsets.py data/xP/EPOCH_PARAMETERS_RVS_SINGLE_DATAMODEL_GAIA.csv data/per_source/*.csv -> results/additive_offsets.txt

*Kind:* measured

### pre-decontamination transits

25 of the 438 normalised, uncontaminated, non-deblended, 3-CCD transits (0-20 per star; 20 of 76 for 4985491457585783552) predate OBMT revolution 1317. Their lines are shallower by delta = +0.037 to +0.050, their line-pixel variance is 2.4-3.7 times that of later transits, and lag-1 is 0.36. The revolution decoded from transit_id, (204800 ns × ((transit_id >> 17) & 0x3FFFFFFFFFF)) / 21600 s < 1317, matches vbroad_invalid_reason bit 5 in 28 of 28 cases and 426 of 426 non-cases.

*Evidence:* The documentation describes vbroad_invalid_reason bit 5 as 'Transit before the decontamination at OBMT revolution 1317'.

*Source:* https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_spectroscopy/ssec_dm_rvs_epoch_parameters_single.html (vbroad_invalid_reason); results/loo_deg8/loo_*.csv; inline cross-tab

*Kind:* measured

### transits with inflated flux_error

Define q = (1 / median continuum flux_error) / expected_sig_to_noise (from EPOCH_PARAMETERS_RVS_SINGLE). For most transits q is 0.985-1.001 (5-95% range 0.92-1.01). 7 of 356 post-decontamination transits have q < 0.93 (0.29-0.93). Their continuum var(z) is 0.07-0.65, and var/q^2 = 0.69-0.84 is normal. For these transits the true noise follows expected_sig_to_noise and flux_error is inflated by 1/q (up to 3.5x, uniformly across the spectrum).

*Evidence:* An example transit has flux_error 0.139 against about 0.040 for the same star's other transits, with expected_sig_to_noise 24.9 and var_cont 0.066.

*Source:* inline join of results/loo_deg8/loo_*.csv with data/xP/EPOCH_PARAMETERS_RVS_SINGLE_DATAMODEL_GAIA.csv

*Kind:* measured

### normalisation_method 3 scaling of flux_error

The documentation states that both flux and flux_error are divided by the median of the combined spectrum. Measured: all 438 epoch spectra of these single stars have normalisation_method 3 and a per-transit median flux of exactly 1.0000. The photon-noise slope a of flux_error^2 = a f + b, times the electron scale predicted from grvs_flux (S = grvs_flux × n_ccd × 4.4167032 × 0.02453/24, divided by the mean flux), is 1.024-1.044 per star. Errors not divided by the median would give m^2 = 0.86-0.96. The fitted noise also reproduces expected_sig_to_noise to 1.0-2.1%. Errors share the flux normalisation; the remaining 2-4% is within the uncertainty of the grvs_flux electron scale.

*Evidence:* Documentation for method 3 includes 'Both the fluxes and the flux errors are divided by the median'. The 16-84% range of a·N_pred per star is about ±0.02.

*Source:* ssec_dm_rvs_epoch_spectrum.html (normalisation_method); ssec_dm_rvs_epoch_parameters_single.html (expected_sig_to_noise formula); python -I scripts/error_scaling.py ... -> results/error_scaling.txt

*Kind:* measured

### pixels with a reduced CCD count

Pixels with combined_ccd_in_index < combined_ccds make up 0.9-1.9% of interior pixels per transit (maximum 10%), 7-12% of the first 15 samples, and 0-4 NaN pixels per transit (indices 0-2 with count 0 are typical). The reduced pixels sit in short interior runs of 3-9 samples. Their bias-corrected variance scale is 0.72-0.83 and lag-1 0.16-0.30, matching full-CCD pixels within about 5% (12% for the brightest star). The documented 1/n combination therefore handles them, and no separate treatment is needed.

*Evidence:* var_red / sim × 0.667 = 0.830, 0.762, 0.719, 0.757, 0.722, 0.717.

*Source:* results/final_summary.csv (scale_reduced_ccd, rho1_reduced_ccd); inline reduced-fraction count

*Kind:* measured

### DataLink batching and coverage

Comma-separated ID= works. A 3-source EPOCH_SPECTRUM_RVS call returned one zip with ONE CSV (EPOCH_SPECTRUM_RVS_DATAMODEL_GAIA.csv) with all sources concatenated, not one file per source. Two such calls took 275 s and 316 s (1.6 and 2.1 MB zips). A 6-source EPOCH_PARAMETERS_RVS_SINGLE call took 148 s (53 kB). The number of epoch spectra per star (52-96) is below nb_transits_total (85-184). For example, 4985491457585783552 has 93 epoch spectra against nb_transits_total 184 and rv_nb_transits 90.

*Evidence:* curl status files: '200 1564836 / elapsed 275', '200 2054269 / elapsed 316', '200 53311 / elapsed 148'.

*Source:* data/dlA, dlB, dlP status.txt; scripts/split_by_source.py output

*Kind:* measured

### published shifts versus measured shifts

Velocities of each transit relative to the star's template, measured from the spectra, correlate with the published epoch radial_velocity at r = 0.74-0.86. The measured spread is 0.22-0.43 km/s, against 0.15-0.35 km/s published. All or nearly all pairs had |dv| < 1 km/s, and a first-order shift term was fitted in every pair.

*Evidence:* corr(vrel, rv) = 0.86, 0.77, 0.82, 0.75, 0.74, 0.76.

*Source:* inline join of LOO velocities with EPOCH_PARAMETERS_RVS_SINGLE

*Kind:* measured

### detector sample width

The documentation gives PIXEL_WIDTH_AL = 0.02453 nm (in the expected-S/N formula). The measured beat peak at 0.018-0.0195 cycles per sample matches local sample widths of about 0.0245-0.02455 nm.

*Evidence:* The all_source_rvs and rvs_epoch_parameters_* documentation lists PIXEL_WIDTH_AL = 0.02453 [nm].

*Source:* https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_all--source_catalogues/ssec_dm_all_source_rvs.html (rv_expected_sig_to_noise)

*Kind:* documented

## Design implications

- Covariance for an instrument key such as 'gaia_rvs_dr4' with normalisation_method 3: ivar = 1 / (0.726 × flux_error^2) together with AR(1) phi = 0.24 (or a tridiagonal MA(1) with rho1 = 0.24, which is exact). Defaults: phi 0.24 ± 0.01, error factor 0.85 ± 0.01. For G_RVS < 7.5, an effective rho1 of about 0.27 and scale of about 0.75 absorb some of the line systematics.
- If the model stays diagonal, keep flux_error unscaled (s = 1): parameter errors are then right to about ±4%, but expect chi^2/dof of about 0.73. Never fit a free noise scale on a diagonal Gaia model. It converges to 0.73 and makes the errors 12-18% too small. If albireo's per-instrument ML noise scale or AR(1) fit is used, it should land near phi 0.24 and s 0.725, which can serve as a regression test.
- The simulator albireo.gaia.deliver does not reproduce the archive's errors. It propagates the variance as (1-t)^2 v0 + t^2 v1, while the archive interpolates the squared uncertainties linearly, (1-t) v0 + t v1, averaged over three CCDs at independent phases. To mimic the product, publish the linear-interpolated variance and average three CCD interpolations. The lag-1 value to quote is the pooled 0.236 (measured 0.24), not the per-pixel mean of about 0.27.
- The reader should decode the OBMT revolution from transit_id and flag transits before revolution 1317 (pre-decontamination: lines 4-5% shallower, line residual variance 2.4-3.7x). Either exclude them or give them their own LSF or epoch group. They are 6% of transits here and up to 26% for some stars.
- Check each transit's errors. Without the parameter table, compare its median continuum flux_error with the star's median across transits. With EPOCH_PARAMETERS_RVS_SINGLE, compute q = (1/median continuum flux_error) / expected_sig_to_noise. Where q < about 0.93, rescale flux_error by q, since the true noise follows expected_sig_to_noise. About 2% of transits are affected, by up to 3.5x.
- Allow a per-epoch line-depth or dilution nuisance, f -> f + delta(1-f) with an rms of about 0.01. In SB2 disentangling, 1% transit-to-transit depth variations otherwise look like light-ratio variations or add correlated residuals in the lines.
- The per-epoch continuum or response polynomial over 846-870 nm should be at least degree 8 (Chebyshev or Legendre). Degree 2 leaves lag-2 to lag-10 correlations of 0.02-0.08 from continuum differences between transits.
- No special handling is needed for reduced-CCD pixels beyond using the published errors (they match within about 5%). Mask NaN pixels, typically indices 0-2.
- The periodic 52-sample modulation of the variance and lag-1 coefficient cannot be predicted from the published product, because the CCD wavelength solutions are not published. Use a stationary correlation model.
- Archive client: a multi-ID EPOCH_SPECTRUM_RVS request returns a single CSV with all sources mixed, so the reader must group rows by source_id. Expect about 100 s per source at present. Epoch-spectrum counts are below nb_transits_total, so never size arrays from that column.

## Open questions

- The 9% excess variance over the interpolation-only prediction is not attributed. It could be an underestimate of the CCD-level error budget or an extra smooth component (the lag-2 to lag-8 tail of about 0.02). Telling them apart needs CCD-level data, which the archive does not publish as spectra.
- The sample covers only G_RVS 6.8-9.9 (five cool giants and one F dwarf). The background- and read-noise-dominated regime (G_RVS 10-14) and hot stars are untested, as are 2D windows (G_RVS <= 7, one star here) against 1D windows. Repeat with 3-5 constant stars at G_RVS 11-13.
- SB2 transits with normalisation_method 0 (not normalised) are untested: their flux and flux_error units and error scaling need the same check before albireo uses them. Their error/flux relation and the photon-slope test in scripts/error_scaling.py would apply directly.
- Deblended transits (deblended_ccds > 0) and contaminated transits were excluded. Their noise properties are unmeasured, and the documentation says deblending degrades RV precision by 20-30%.
- The cause of the transits with inflated flux_error (q << 1) is unknown. Possibly one CCD with an overstated error term. Its frequency over the whole catalogue is unknown.
- Whether the 1% per-transit line-depth scatter comes from straylight or background subtraction (an additive offset) or from LSF variation across field of view, CCD row and across-scan position. Correlating delta with rvs_transit_description background columns would decide.
- The DATAMODEL_STANDARD serialisation was not compared with DATAMODEL_GAIA values.
- The Blomme et al. (2026) validation of epoch spectra was not located on arXiv in one search. Its own noise assessment, if any, should be compared with these numbers.

## Artifacts

Scratch files of the run; they are not kept in the repository.

- <scratch>/research\e3_noise\scripts\rvs_epoch_io.py
- <scratch>/research\e3_noise\scripts\split_by_source.py
- <scratch>/research\e3_noise\scripts\noise_pairs.py
- <scratch>/research\e3_noise\scripts\noise_loo.py
- <scratch>/research\e3_noise\scripts\run_real_clean.py
- <scratch>/research\e3_noise\scripts\sim_documented.py
- <scratch>/research\e3_noise\scripts\interp_prediction.py
- <scratch>/research\e3_noise\scripts\periodicity.py
- <scratch>/research\e3_noise\scripts\additive_offsets.py
- <scratch>/research\e3_noise\scripts\error_scaling.py
- <scratch>/research\e3_noise\scripts\cov_model_efficiency.py
- <scratch>/research\e3_noise\scripts\ar1_kl_fit.py
- <scratch>/research\e3_noise\scripts\table_pairs.py
- <scratch>/research\e3_noise\scripts\final_summary.py
- <scratch>/research\e3_noise\results\final_summary.csv
- <scratch>/research\e3_noise\results\error_scaling.txt
- <scratch>/research\e3_noise\results\additive_offsets.txt
- <scratch>/research\e3_noise\results\interp_prediction.txt
- <scratch>/research\e3_noise\results\cov_model_efficiency_measured.txt
- <scratch>/research\e3_noise\results\ar1_kl_grid.txt
- <scratch>/research\e3_noise\results\periodicity_real_clean.png
- <scratch>/research\e3_noise\results\periodicity_sim.png
- <scratch>/research\e3_noise\results\real_clean_deg8_add,lsf
- <scratch>/research\e3_noise\results\sim_deg8_addlsf
- <scratch>/research\e3_noise\data\cand1.csv
- <scratch>/research\e3_noise\data\per_source
- <scratch>/research\e3_noise\data\xP\EPOCH_PARAMETERS_RVS_SINGLE_DATAMODEL_GAIA.csv
