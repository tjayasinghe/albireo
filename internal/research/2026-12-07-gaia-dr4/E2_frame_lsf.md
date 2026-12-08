# Medium, frame and LSF

Agent report from the research workflow of 2026-12-07 (Opus).

## Summary

I measured the medium and frame on 7 bright (G_RVS 6.2-7.9), slowly rotating, 4500-5500 K single stars with has_epoch_rvs=3: 492 transits, matched 1:1 on transit_id between EPOCH_SPECTRUM_RVS and EPOCH_PARAMETERS_RVS_SINGLE. Five stars lie near the ecliptic plane or at mid latitude, where rad_vel_bary_corr spans +-21 to +-30 km/s; two are near the ecliptic pole. (a) The grid is vacuum. Against a BOSZ 2024 template on the vacuum scale, the spectrum velocity minus the published epoch RV is +0.10 to +0.39 km/s per star. On the air scale it is +82.5 to +82.8 km/s. (b) The spectra are barycentric. Spectrum velocity regressed on rad_vel_bary_corr gives a pooled slope of +0.0003 +- 0.0009; a Gaia-frame grid would give -1. The NaN blue edge moves redward with positive BC, as expected if each CCD spectrum was redshifted by +BC before resampling. albireo must therefore not apply rad_vel_bary_corr again. (c) Velocities from the spectra alone scatter by 0.12-0.37 km/s per transit. The published epoch RVs scatter by 0.13-0.32 km/s, with median radial_velocity_error 0.155-0.31, so the spectra reach the published precision within a factor 0.8-1.3 once the right LSF is used. (d) The main new finding is a field-of-view effect. With one symmetric or both-FoV LSF, the spectra show a FoV-dependent velocity offset that the published RVs do not have. FoV2 minus FoV1 is +0.25 +- 0.01 km/s over the full band, about +0.9 km/s for the weak lines and about -0.3 km/s for the Ca II windows. The official DR4 per-FoV LSFs (combined_lsf_fov_1/2) reproduce this offset. Convolving each transit's template with the LSF of its own FoV (FoV taken from bits 15-16 of transit_id) removes it: residual +0.017 +- 0.012 km/s, and the scatter about the published RVs falls by up to a factor 3. After that, the spectrum minus published offset is +0.20 km/s (spread 0.05 km/s between stars) with BOSZ node templates, which is template-dependent. The sources say rv_systematic_corr is applied to the spectra, but the measurement does not confirm it. Within stars, spectrum minus published regresses on it with slope +0.8 +- 0.12; the slope is 0 if the correction is in the spectra and +1 if it is not. The slope also depends on the mask (weak lines 1.2-1.6, Ca II 0.2-0.4), so it is unresolved and only 0-0.28 km/s is at stake. Two smaller findings: epoch spectra are delivered only for transits with at least one valid CCD (92 of 377 transits for one polar star), and flux_error overstates the per-pixel scatter by 10-20%.

## Findings

### wavelength grid

The rvs_epoch_spectrum flux arrays sit on a fixed grid wave[i] = 846.0 + 0.025 i nm, i = 0..960. The data model has no wavelength column.

*Evidence:* The DR4 datamodel 25.18.3 gives this formula for the flux bins. All 492 analysed transits had 961-element flux and flux_error arrays.

*Source:* https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_spectroscopy/ssec_dm_rvs_epoch_spectrum.html (flux column)

*Kind:* documented

### frame (documentation)

The documentation says epoch spectra are delivered in the barycentric frame, while rvs_mean_spectrum is in the stellar rest frame.

*Evidence:* Datamodel 25.18.3 says the spectra are shifted from the Gaia reference frame to the barycentric frame. Sartoretti et al. 2026 Table: 'rvs_epoch_spectrum DataLink Epoch spectra (barycentric frame)'. Blomme et al. 2026, Fig. C.1 caption, attributes the offset between transit and source spectra to the barycentric versus rest frame.

*Source:* ssec_dm_rvs_epoch_spectrum.html; arXiv:2612.05093 (Sartoretti et al. 2026) table of DataLink products and Sect. 5.2; arXiv:2612.04042 (Blomme et al. 2026) App. A and Fig. C.1

*Kind:* documented

### wavelength medium (documentation)

The DR4 datamodel pages for the RVS epoch tables never state the medium. The DR4 RVS overview paper uses vacuum throughout, and ESA's LSF tutorial converts the solar atlas from air to vacuum before comparing it with epoch spectra.

*Evidence:* Sartoretti et al. 2026 Sect. 1 states that all wavelengths in the paper are vacuum, and quotes the Ca II triplet at 850.04, 854.44 and 866.45 nm, which are vacuum values. The tutorial notebook's step list includes converting the solar wavelength scale from air to vacuum.

*Source:* arXiv:2612.05093 Sect. 1 and Fig. caption near the mean-spectrum examples; https://github.com/yfremat/gdr4_rvs_lsf_tutorial (read via the text copy <scratch>/research\taskC\txt\lsf_nb.txt)

*Kind:* documented

### wavelength medium (measured)

The epoch-spectrum grid is vacuum. The spectrum velocity minus the published radial_velocity is +0.10 to +0.39 km/s with a vacuum template and +82.47 to +82.76 km/s with the same template on the air scale. Ca II core fits against vacuum rest wavelengths give +0.56 to +1.21 km/s.

*Evidence:* Velocity by least-squares fit with a linear continuum. BOSZ 2024 node spectra, degraded to R=11500, were placed on vacuum (albireo air_to_vacuum) or on air wavelengths. Per-star medians over 30-112 transits are vac +0.197, +0.102, +0.244, +0.392, +0.165, +0.217, +0.125 and air +82.53, +82.47, +82.61, +82.75, +82.53, +82.57, +82.49 km/s.

*Source:* <scratch>/research\e2_frame\scripts\analyse_frame.py; log at ...\e2_frame\results\analyse_frame_log.txt

*Kind:* measured

### velocity frame (measured)

The epoch spectra are barycentric. For constant stars, line positions do not follow rad_vel_bary_corr; a Gaia-frame grid would give slope -1. The pooled slope bounds any BC-proportional residual to below about 0.08 km/s at BC = 30 km/s (3 sigma).

*Evidence:* Per-star slopes of the spectrum velocity (against the star's own mean spectrum) on BC, for BC ranges of +-21 to +-30 km/s: +0.0009+-0.0020, -0.0017+-0.0024, +0.0007+-0.0020, +0.0013+-0.0013, -0.0000+-0.0014. Pooled over 492 transits: +0.00028+-0.00089. The published RV on BC gives +0.00015+-0.00072.

*Source:* ...\e2_frame\scripts\analyse_frame.py and pool_results.py; ...\e2_frame\results\pool_log.txt

*Kind:* measured

### BC sign / edge pixels

The NaN blue edge of each epoch spectrum moves with BC. The first finite pixel is 0 for BC < -2 km/s and rises by +0.09 to +0.15 pixel per km/s for BC > 0. A +BC redshift of the CCD spectra predicts +0.113 pixel per km/s. This matches the documented sign, where a positive rad_vel_bary_corr is a redshift.

*Evidence:* First finite index regressed on BC over transits with combined_ccds=3: slopes +0.092, +0.097, +0.154, +0.092 pixel per km/s for BC>2 in 4 plane or mid-latitude stars. The datamodel says a positive barycentric correction corresponds to a redshift of the spectrum.

*Source:* analyse_frame.py edge test, results\analyse_frame_log.txt; ssec_dm_rvs_epoch_parameters_single.html (rad_vel_bary_corr)

*Kind:* measured

### FoV-dependent LSF offset (measured)

With a single symmetric or both-FoV LSF, epoch-spectrum velocities carry a FoV-dependent offset that the published epoch RVs do not have. FoV2 minus FoV1 of (v_spec - v_pub) is +0.252+-0.010 km/s pooled over the full band (+0.20 to +0.33 per star). It is +0.68 to +1.03 km/s with weak lines only and -0.11 to -0.46 km/s with Ca II windows only. The published RVs show FoV2 minus FoV1 of -0.07 to +0.09 km/s.

*Evidence:* FoV = 1 + ((transit_id>>15)&3). The opposite signs for Ca II and weak lines rule out a pure wavelength zero-point shift; the effect is a line-profile (LSF asymmetry) effect. An empirical test gives the same: per-FoV mean spectra aligned on the published RVs differ by +0.26..+0.42 (full), +0.67..+1.05 (weak lines) and -0.30..-0.75 km/s (Ca II).

*Source:* ...\e2_frame\scripts\fov_diag.py, line_subset_test.py; results\fov_diag_log.txt, results\line_subset_log.txt

*Kind:* measured

### per-FoV LSF product

DR4 ships official per-FoV RVS along-scan LSFs: combined_lsf_fov_1, combined_lsf_fov_2 and combined_lsf_both_fov. Each has 321 points from -20 to +20 samples in steps of 0.125 sample, normalised to sum 8, with the peak at sample 0. ESA's tutorial convolves on ln lambda at 8.55 km/s per sample and picks the kernel from the FoV bits of transit_id. The cosmos page says field-dependent LSFs improved epoch astrophysical parameters; the tutorial says the LSF depends significantly on the FoV.

*Evidence:* Downloaded zip of 14665 bytes. Measured moments: centroid +0.177 sample (FoV1), -0.131 (FoV2), +0.020 (both). Core (|x| <= 3) centroid -0.059 (FoV1) and +0.040 (FoV2), i.e. FoV2 minus FoV1 of about +0.85 km/s. FWHM about 2.0-2.1 samples.

*Source:* https://www.cosmos.esa.int/web/gaia/dr4-radial-velocity-spectrometer-line-spread-functions ; https://anonftp.cosmos.esa.int/pub/GAIA_PUBLIC_DATA/Gaia_DR4/gaia-dr4-radial-velocity-spectrometer-line-spread-functions.zip ; extracted to ...\e2_frame\data\x_lsf

*Kind:* documented

### per-FoV LSF removes the offset (measured)

Convolving the template with the LSF of each transit's own FoV removes the FoV offset. The pooled FoV2 minus FoV1 becomes +0.017+-0.012 km/s (full), +0.025+-0.022 (weak lines) and +0.014+-0.021 (Ca II). sd(v_spec - v_pub) per star drops from 0.12-0.24 to 0.07-0.21 km/s (full band) and from 0.40-0.59 to 0.13-0.36 km/s (weak lines). The FoV2 minus FoV1 shifts predicted from the LSFs alone match the observed offsets.

*Evidence:* Predicted shifts per star are +0.32..+0.48 (full), +0.81..+0.90 (weak lines) and -0.43..-0.54 km/s (Ca II), against observed +0.18..+0.39, +0.68..+1.01 and -0.08..-0.38. Configuration offsets left after the per-FoV LSF are within +-0.06 km/s, except FoV2 row 7 at +0.131+-0.021 km/s.

*Source:* ...\e2_frame\scripts\lsf_test.py, own_lsf_stats.py; results\lsf_test_log.txt, results\own_lsf_stats_log.txt, results\row_offsets_log.txt, results\lsf_test_transits.csv

*Kind:* measured

### per-transit scatter (c)

For constant stars at G_RVS 6.2-7.9, velocities from the epoch spectra alone (BOSZ template, own-FoV LSF, full band) scatter by 0.12, 0.16, 0.19, 0.21, 0.21, 0.25 and 0.37 km/s. The published epoch RVs of the same transits scatter by 0.13-0.32 km/s, with median radial_velocity_error 0.155-0.31 km/s. The ratio of our sd to the published median error is 0.77-1.32. The published (rv - median)/error has dispersion 0.72-1.02, so the published errors are realistic.

*Evidence:* Per star: sd(v_own)/sd(pub) = 0.212/0.204, 0.373/0.317, 0.249/0.203, 0.185/0.159, 0.120/0.127, 0.158/0.138, 0.206/0.183. sd(v_own - pub) is 0.07-0.21 km/s. The formal velocity sigma from flux_error with delta chi2 = 1 (empirical-template fit) underestimates the scatter by a factor 1.3-2.7.

*Source:* own_lsf_stats.py and analyse_frame.py; results\own_lsf_stats_log.txt, results\analyse_frame_log.txt

*Kind:* measured

### absolute offset (d)

Spectrum velocities minus published epoch RVs (BOSZ 2024 node templates, own-FoV LSF) are +0.11 to +0.27 km/s over the full band (mean +0.197, star-to-star sd 0.054). With weak lines only the mean is +0.09 (sd 0.17); with Ca II windows only it is +0.33 (sd 0.15). The mask dependence and the template choice (BOSZ rather than Gaia's MARCS-for-RVS, log g clipped to 3.0) mean the absolute zero point is set only to about 0.2 km/s by these templates. No significant offset survives at the 0.1-0.2 km/s level.

*Evidence:* Per-star medians, full band: +0.111, +0.265, +0.262, +0.171, +0.181, +0.178, +0.211 km/s.

*Source:* lsf_test.py / own_lsf_stats.py; results\own_lsf_stats_log.txt

*Kind:* measured

### rv_systematic_corr (documentation)

The documentation says rv_systematic_corr is applied by shifting the wavelength grid of the CCD spectra as they enter STA, which is where the epoch spectra are combined, and that a positive value is a blueshift. An additional correction, not stored, is applied to the spectra of about 1.5 million assumed astrometric binaries processed in NSS mode.

*Evidence:* Datamodel: the correction shifts the CCD wavelength grid, positive meaning blueshift. Blomme et al. 2026 App. A and B.3: the shift is applied to the wavelength grid without resampling. Sartoretti et al. 2026 step 16: applied to all CCD spectra, plus the unstored astrometric-motion correction (ccd_status bit 38, radial_velocity_status bit 54).

*Source:* ssec_dm_rvs_epoch_parameters_single.html (rv_systematic_corr); GDR4 doc Sect. 6.4.8.6; arXiv:2612.04042 App. A, B.3; arXiv:2612.05093 Sect. 4 step 16

*Kind:* documented

### rv_systematic_corr (measured, unresolved)

The data do not clearly confirm that the epoch spectra carry rv_systematic_corr. Within stars, (v_spec - v_pub) regressed on rv_systematic_corr gives slope +0.74+-0.11 (star offsets) and +0.82+-0.12 (star plus FoV/row offsets) over the full band. Weak lines give +1.24 to +1.62 +-0.21; Ca II gives +0.16 to +0.41 +-0.21. Across stars, offset = 0.135 + 0.81(+-0.28) x median sysc. The expected slope is 0 if the spectra carry the correction and +1 if they lack it. rv_systematic_corr spans -0.07 to +0.28 km/s here, with star medians 0.03 to 0.19.

*Evidence:* Inferred, not shown: the mask dependence suggests at least part of the slope is a time- or configuration-dependent line-profile effect correlated with sysc (both follow trending epochs), not a pure wavelength shift.

*Source:* sysc_test.py, fov_diag.py, own_lsf_stats.py; results\sysc_test_log.txt, results\fov_diag_log.txt, results\own_lsf_stats_log.txt

*Kind:* measured

### time stamps and join

obs_time_rv is identical in rvs_epoch_spectrum and rvs_epoch_parameters_single for every matched transit, and transit_id joins the two products 1:1. Documented definition: mean barycentric time over the CCDs used, BJD(TCB) - 2455197.5, after the Roemer correction.

*Evidence:* max |delta t| = 0.000 s over 492 transits. Datamodel obs_time_rv: Barycentric JD in TCB - 2455197.5.

*Source:* analyse_frame.py (time match line in results\analyse_frame_log.txt); ssec_dm_rvs_epoch_spectrum.html

*Kind:* measured

### which transits have epoch spectra

For these stars, EPOCH_SPECTRUM_RVS returned exactly rv_nb_transits spectra: the transits with at least one valid CCD. Transits whose three CCDs were invalidated early are absent; nb_transits_total counts them (it equals the number of rvs_transit_description rows).

*Evidence:* Source 1633302743286498176: 377 rvs_transit_description rows. 285 have all three CCDs invalid (204 with reason 29, required deblending but not deblended; 74 with reason 1, bad data interval), leaving 92 epoch spectra. Source 3891803771102563968: 56 rows, 15 all-invalid, 41 spectra. Single-table row counts are 41/31/30/93/92/112/97, equal to rv_nb_transits.

*Source:* TAP query on gaiadr4.rvs_transit_description (...\e2_frame\data\transit_desc_nep.csv); GDR4 doc ccd_invalid_reason definitions

*Kind:* measured

### flux_error realism

flux_error overstates the per-pixel transit-to-transit scatter of bright constant stars by about 10-20%.

*Evidence:* Leave-one-out residuals per star and FoV (aligned on published RVs, linear continuum removed, 847.5-872.5 nm) give median chi2_red 0.70-0.86 and robust normalised sd 0.83-0.92, at S/N per pixel 47-119. Inferred cause: the CCD spectra are linearly interpolated onto the grid, which correlates neighbouring pixels while sigma^2 is interpolated linearly (documented in the flux_error description).

*Source:* ...\e2_frame\scripts\fluxerr_check.py; results\fluxerr_check_log.txt; ssec_dm_rvs_epoch_spectrum.html (flux_error)

*Kind:* measured

### normalisation codes

normalisation_method also takes the value 2: about 10 spectra were mistakenly template-normalised, which made their flux and flux_error spurious. All 492 transits analysed here were method 3, none contaminated; combined_ccds was 3 for 478 and 1 or 2 for 14.

*Evidence:* The datamodel lists 0, 3 and 4 and notes that about 10 spectra were wrongly given method 2.

*Source:* ssec_dm_rvs_epoch_spectrum.html (normalisation_method); analyse_frame_log.txt

*Kind:* documented

### barycentric correction definition

rad_vel_bary_corr comes from the Gaia Relativity Model, with an error of about 1 cm/s. It is computed for each source position from the Gaia BCRS velocity projected on the line of sight; a single field-centre value would be off by up to 200 m/s at the field edges. Values span about +-30 km/s.

*Evidence:* Datamodel rad_vel_bary_corr; Sartoretti et al. 2026 Sect. 4 step 12; GDR4 doc Sect. 3.4.6 (which also quotes an RMS of about 0.05 km/s for the knot-table scheme). Measured ranges: -29.46..+30.42 km/s (ecliptic-plane stars), -21.5..+21.5 (beta about 45 deg), -1.3..+1.4 and -0.14..+0.25 (beta 87-90 deg).

*Source:* ssec_dm_rvs_epoch_parameters_single.html; arXiv:2612.05093 Sect. 4; GDR4 documentation Sect. 3.4.6

*Kind:* documented

### archive access behaviour

A multi-ID DataLink call returns one zip holding one CSV with all requested sources. EPOCH_SPECTRUM_RVS took 516 s for 5 IDs (433 transits; zip 2.30 MB, CSV 6.67 MB) and 214 s for 2 IDs (209 transits). EPOCH_PARAMETERS_RVS_SINGLE took 115 s for 5 IDs and 47 s for 2. Anonymous async TAP jobs abort at 60 s; sync TAP returned HTTP 408 for an unindexed join. Cone (CONTAINS/CIRCLE) and source_id queries finish in 3-42 s.

*Evidence:* Measured timings from fetch_datalink.py and tap_async.py. The UWS error read: Maximum execution time (60 s) reached. Job aborted.

*Source:* ...\e2_frame\scripts\fetch_datalink.py, tap_async.py, tap.py

*Kind:* measured

## Design implications

- Declare the rvs_epoch_spectrum grid as vacuum Angstrom, wave = 8460.0 + 0.25*i (i = 0..960). Never convert it to air. Templates from air libraries (BOSZ 2024) must go through in_medium('vacuum'); the error otherwise is about 82.5 km/s.
- Treat epoch spectra as already barycentric. Velocities fitted to them are directly comparable to radial_velocity, radial_velocity_primary/secondary and the NSS orbits. Do NOT apply rad_vel_bary_corr; doing so would inject errors of up to +-30 km/s. Keep it only as metadata.
- Make the per-transit LSF FoV-specific by default. Take FoV = 1 + ((transit_id >> 15) & 3) and convolve with the official DR4 combined_lsf_fov_1/2 kernels on ln lambda at 8.55 km/s per sample, kernel centred at sample 0. Do not re-centre or symmetrise the kernels: their asymmetry is what reproduces the published velocities. A Gaussian R=11500 or both-FoV LSF leaves FoV-dependent shifts of about +-0.12 km/s over the full band, about +-0.45 km/s for weak lines and about -+0.15 for Ca II, all varying from epoch to epoch.
- Ship the three DR4 LSF files, or fetch them with checksum verification, together with their citation (Sartoretti et al. 2026, 2018; ESA/Gaia/DPAC/CU6). Record which kernel was applied to each epoch in the product metadata.
- Update albireo.gaia's simulator, written against the draft model, to draw an asymmetric per-FoV LSF for each simulated transit. Otherwise simulated benchmarks miss a 0.1-1 km/s systematic that real data carry.
- Join rvs_epoch_spectrum to rvs_epoch_parameters_single/double on transit_id. Use obs_time_rv (BJD_TCB - 2455197.5) from either product; they are identical. Add 2455197.5 for BJD and state that the time scale is TCB.
- Expect epoch spectra only for transits with at least one valid CCD. Use gaiadr4.rvs_transit_description (TAP, indexed by source_id) to report how many transits exist and why the rest are missing (ccd_invalid_reason).
- Parse flux and flux_error from '(v1, v2, ...)' strings with NaN. Mask NaN edges per transit: the blue NaN edge moves with BC by up to about 4 pixels, so the common finite range differs from epoch to epoch. Optionally use combined_ccd_in_index/index to down-weight edge bins combined from fewer CCDs.
- Noise model: flux_error overstates the per-pixel scatter by about 10-20% for bright stars, and neighbouring pixels are correlated by the linear interpolation. Either fit a per-star error scale or model the covariance. Do not use delta chi2 = 1 velocity errors from flux_error at face value (they understate the scatter by 1.3-2.7x with simple templates).
- Precision to expect for constant stars at G_RVS 6-8: 0.12-0.37 km/s per transit from the spectra alone, comparable to radial_velocity_error. A per-epoch velocity jitter term of about 0.1 km/s after per-FoV LSF modelling is reasonable, plus a known configuration offset (FoV2 row 7, about +0.13 km/s).
- Expose rv_systematic_corr and the astrometric-motion flags (radial_velocity_status bit 54, ccd_status bit 38) in the reader, but do not apply sysc by default. Its presence in the spectra is unresolved, and the effect is at most 0.28 km/s here. Offer a user switch and document it.
- When combining Gaia RVS epochs with ground-based spectra or RVs, fit an instrument zero-point offset. The spectrum zero point against synthetic templates is template-dependent at the 0.1-0.3 km/s level.
- Archive client: batch IDs in one DataLink call (one CSV is returned for all IDs) with timeouts of at least 600 s and at most 2 calls in flight; budget about 100 s per source. Run TAP selections through async jobs with indexed constraints (source_id lists, cones), since anonymous jobs abort at 60 s.

## Open questions

- Is rv_systematic_corr really in the delivered epoch spectra, as Blomme et al. 2026 App. A and Sartoretti et al. 2026 step 16 imply? The measured within-star slope is +0.8+-0.12 and depends on the mask (weak lines 1.2-1.6, Ca II 0.2-0.4); it is confounded with time-variable LSF changes at trending-epoch boundaries. A decisive test needs stars where sysc varies widely with magnitude at fixed configuration, or a statement from DPAC.
- The per-FoV LSFs are mission medians. The pipeline uses time-trended LSFs for each of 24 configurations (12 CCDs x 2 FoVs) and half-hour calibration units, which are not published. Residual offsets by CCD row (FoV2 row 7 +0.13 km/s) and possible trends in time remain.
- The kernel velocity step: the ESA tutorial uses 8.55 km/s per LSF sample, while the epoch grid has 0.025 nm, about 8.8 km/s at 850 nm. Whether the kernel sample means one detector sample (about 0.0245 nm) everywhere in the band was not checked independently.
- Not tested: double-lined transits (normalisation_method 0, not normalised), deblended or contaminated transits, faint stars (G_RVS > 10, degraded normalisation), hot stars, and NSS-mode astrometric binaries whose spectra carry an unstored astrometric-motion shift. Rerun the frame and FoV tests on SB2 epochs before relying on them for disentangling.
- The DR4 datamodel page for rvs_epoch_spectrum never states the medium; vacuum rests on Sartoretti et al. 2026, the ESA LSF tutorial and this measurement. Not checked: whether DATAMODEL_STANDARD (the IVOA serialisation) carries an explicit wavelength column with a declared medium.
- The remaining absolute offset of about +0.1 to +0.2 km/s against BOSZ templates: is it template mismatch, gravitational redshift or convective-shift conventions, or part of the sysc question? Answering it would need Gaia's own MARCS-for-RVS templates or ground-based RV standards.

## Artifacts

Scratch files of the run; they are not kept in the repository.

- <scratch>/research\e2_frame\scripts\tap.py
- <scratch>/research\e2_frame\scripts\tap_async.py
- <scratch>/research\e2_frame\scripts\fetch_datalink.py
- <scratch>/research\e2_frame\scripts\export_templates.py
- <scratch>/research\e2_frame\scripts\analyse_frame.py
- <scratch>/research\e2_frame\scripts\pool_results.py
- <scratch>/research\e2_frame\scripts\sysc_test.py
- <scratch>/research\e2_frame\scripts\fov_diag.py
- <scratch>/research\e2_frame\scripts\line_subset_test.py
- <scratch>/research\e2_frame\scripts\lsf_test.py
- <scratch>/research\e2_frame\scripts\own_lsf_stats.py
- <scratch>/research\e2_frame\scripts\fluxerr_check.py
- <scratch>/research\e2_frame\results\analyse_frame_log.txt
- <scratch>/research\e2_frame\results\summary.csv
- <scratch>/research\e2_frame\results\pool_log.txt
- <scratch>/research\e2_frame\results\sysc_test_log.txt
- <scratch>/research\e2_frame\results\fov_diag_log.txt
- <scratch>/research\e2_frame\results\line_subset_log.txt
- <scratch>/research\e2_frame\results\lsf_test_log.txt
- <scratch>/research\e2_frame\results\lsf_test.csv
- <scratch>/research\e2_frame\results\lsf_test_transits.csv
- <scratch>/research\e2_frame\results\own_lsf_stats_log.txt
- <scratch>/research\e2_frame\results\row_offsets_log.txt
- <scratch>/research\e2_frame\results\fluxerr_check_log.txt
- <scratch>/research\e2_frame\results\transits_481837713628780288.csv
- <scratch>/research\e2_frame\results\transits_1105376324018576000.csv
- <scratch>/research\e2_frame\results\transits_1633302743286498176.csv
- <scratch>/research\e2_frame\results\transits_1633882563869647360.csv
- <scratch>/research\e2_frame\results\transits_3698945892537848576.csv
- <scratch>/research\e2_frame\results\transits_3699151295053118592.csv
- <scratch>/research\e2_frame\results\transits_3891803771102563968.csv
- <scratch>/research\e2_frame\data\cand_plane180.csv
- <scratch>/research\e2_frame\data\cand_nep.csv
- <scratch>/research\e2_frame\data\cand_mid.csv
- <scratch>/research\e2_frame\data\transit_desc_nep.csv
- <scratch>/research\e2_frame\data\templates.npz
- <scratch>/research\e2_frame\data\x_spec
- <scratch>/research\e2_frame\data\x_single
- <scratch>/research\e2_frame\data\x_lsf
- <scratch>/research\e2_frame\data\papers\2612.04042.txt
- <scratch>/research\e2_frame\data\papers\2612.05093.txt
- <scratch>/research\e2_frame\data\docs
