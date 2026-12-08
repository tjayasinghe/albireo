# The released data model

Agent report from the research workflow of 2026-12-07 (Opus).

## Summary

Gaia DR4 serves rvs_epoch_spectrum only through DataLink (EPOCH_SPECTRUM_RVS). Each row is one field-of-view transit holding flux[961] and flux_error[961] on the fixed grid wave[i] = 846.0 + 0.025·i nm, together with obs_time_rv = BJD(TCB) − 2455197.5, combined_ccds, deblended_ccds, combined_ccd_in_index/index, normalisation_method and is_contaminated. The grid, the barycentric frame and the time convention in the draft are all confirmed. Ca II fits to 43 transits of two NSS-confirmed SB2s, measured against the published TodCor velocities, give offsets of −1.67 ± 0.18 and −0.43 ± 0.27 km/s; an air-wavelength axis would be 82 km/s off. The slopes against rad_vel_bary_corr are −0.020 ± 0.016 and −0.002 ± 0.011, where a Gaia-centric frame would give 1. The axis is therefore vacuum and barycentric, and the derivation paper states 'All the wavelengths quoted in this paper are vacuum wavelengths'. Each epoch flux is the mean of up to 3 normalised CCD spectra, linearly interpolated onto the grid, with error sqrt(Σσ²)/n_s; the measured 2-CCD/3-CCD error ratio is 1.228 against √1.5 = 1.225. The spectrum is then divided by its median. NaN appears in flux and error together, exactly where no sample contributed, mostly at the blue edge. The documentation (data model; Blomme et al. 2026, A.4) says double-lined epoch spectra are not normalised (method 0). In the data, all 112 measured spectra, including 106 double-lined transits, carry method 3 with median 1.000, and the archive statistics give a method range of 1–4. A reader must not branch on method 0. In DR4, TodCor is a global multi-epoch fit: one template pair per source from a 28-spectrum grid, one vbroad per component per source, and a flux ratio α fitted at each transit but not published. Primary and secondary are published in pipeline order. is_reordered, set only for NSS-confirmed SB2s (226,398 of 787,312 rows), means swap to the NSS convention (M1 > M2, K1 < K2); this matched 106 of 106 transits against the NSS orbits. rad_vel_bary_corr equals the projected Gaia barycentric velocity (residual RMS 0.09–0.22 km/s against Earth's), so v_bary = v_Gaia + rad_vel_bary_corr. This correction, rv_systematic_corr and, in NSS mode, an unstored astrometric-photocentre shift are already applied to the CCD spectra before they are combined. The LSF is now published as three ASCII files (FoV1, FoV2, both) on −20..+20 CCD samples at 0.125-sample steps, about 8.55 km/s per sample. Its FWHM is 2.16 samples (≈18.5 km/s), but 16.5% of the area lies outside ±3 samples. The nominal R is 11,500 (3 px), and resampling onto the 0.025 nm grid degrades the resolution by about 4%. DataLink accepts comma-separated IDs, with a cap of 50 per call anonymously (51 returned HTTP 500) and 5000 authenticated, not the draft's flat 5000; measured responses took 60–265 s for 2–3 sources. The STANDARD structure gives one file per transit with a wavelength column and IVOA Spectrum 1.2 utypes, contrary to the draft's 'no utypes'. The GAIA structure gives one table, without wavelength, for all the requested sources. The bulk Parquet CDN excludes rvs_epoch_spectrum (58 TB, SFTP on request), while the 787,312-row double table is a 128 MB bulk file. Of the 31,222 rv_assumed_sb2 sources, none has a mean RV or mean spectrum, and fewer than one third are confirmed by NSS. has_epoch_rvs (0–3, graded by G_RVS) has a known issue: it is non-zero for 296M sources, but only about 40M have epoch RVs.

## Findings

### rvs_epoch_spectrum columns

The released rvs_epoch_spectrum columns are: solution_id (long), source_id (long), transit_id (long), flux (float[961]), flux_error (float[961]), obs_time_rv (double, d), combined_ccds (byte), deblended_ccds (byte), combined_ccd_in_index (short[]), index (short[]), normalisation_method (byte) and is_contaminated (boolean). There is no wavelength column in the archive table and no per-bin CCD count array; the per-bin count must be rebuilt from combined_ccds and index/combined_ccd_in_index.

*Evidence:* Data model entry for rvs_epoch_spectrum. A DATAMODEL_GAIA CSV for sources 1605384768664712320 and 2666724303366201856 has exactly these 12 columns.

*Source:* Gaia DR4 documentation 1.0 (https://gea.esac.esa.int/archive/documentation/GDR4/), Sect. 25.18.3 rvs_epoch_spectrum; local copy <scratch>/research\taskA_dr4_datamodel\pdf\GaiaDR4_documentation_1.0.pdf; measured file ...\taskA_dr4_datamodel\datalink\x_spec2\EPOCH_SPECTRUM_RVS_DATAMODEL_GAIA.csv

*Kind:* documented

### rvs_epoch_spectrum wavelength grid

Grid: wave[i] = 846.0 + 0.025·i nm, i = 0..960 (961 bins, 846.0–870.0 nm inclusive). The STANDARD files carry this as an explicit wavelength column that equals 846 + 0.025·i exactly.

*Evidence:* Data model: 'wave[i]=846.0+i×0.025 nm (i=0..960)'. Derivation paper Sect. 5.2: '961 spectral elements, spanning the range of 846–870 nm with a constant step size of 0.025 nm'. Measured: the STANDARD CSV wavelength column minus (846 + 0.025 i) is 0 for all 961 bins.

*Source:* GDR4 doc Sect. 25.18.3; [arXiv:2612.05093](https://arxiv.org/abs/2612.05093) Sect. 5.2; script <scratch>/research\taskA_dr4_datamodel\scripts\measure_epoch_spectra.py -> results_epoch_spectrum_structure.txt

*Kind:* documented

### vacuum wavelengths

The epoch-spectrum wavelength axis is in vacuum. The derivation paper says so explicitly. Ca II fits against the published TodCor RVs agree with vacuum line positions to within 2 km/s; air positions would give an offset of about 82 km/s.

*Evidence:* Paper Sect. 2: 'All the wavelengths quoted in this paper are vacuum wavelengths.' Measured: two Gaussians per Ca II line at λ_vac(1+(v_k+δ)/c) with published v1 and v2 give δ = −1.67 ± 0.18 km/s (1605384768664712320, n = 31 transits with |v1−v2| > 100 km/s) and δ = −0.43 ± 0.27 km/s (2666724303366201856, n = 12). Air rest wavelengths would give δ ≈ +82.4 km/s. The STANDARD VOTable gives spectral_axis_ucd em.wl and unit nm, with no air/vacuum keyword.

*Source:* [arXiv:2612.05093](https://arxiv.org/abs/2612.05093) Sect. 2; script <scratch>/research\taskA_dr4_datamodel\scripts\frame_test_cat.py -> results_frame_test_1605384768664712320.txt, results_frame_test_2666724303366201856.txt

*Kind:* measured

### barycentric frame of epoch spectra

The epoch spectra are in the solar-system barycentric frame. Each CCD wavelength grid is shifted by the per-source barycentric correction (Gaia velocity projected on the source direction, about 1 cm/s accuracy) before combination, so the user applies no further barycentric correction. The epoch spectra are not shifted to the stellar rest frame; only the combined (mean) spectra are.

*Evidence:* Paper step 12: 'The wavelength grid of each spectrum is shifted using the barycentric radial velocity correction ... from the Gaia-centric frame to the solar-system barycentric frame'. Blomme et al. App. C: 'the transit spectrum is in the barycentric frame while the source spectrum is in the rest frame'. Measured: the Ca II offset δ against rad_vel_bary_corr has slope −0.020 ± 0.016 (range ±14 km/s) and −0.002 ± 0.011 (range ±30 km/s); a Gaia-frame axis would give slope 1.

*Source:* [arXiv:2612.05093](https://arxiv.org/abs/2612.05093) Sect. 5.1 step 12; [arXiv:2612.04042](https://arxiv.org/abs/2612.04042) Sect. 4.3 and App. C; frame_test_cat.py results

*Kind:* measured

### obs_time_rv

obs_time_rv = BJD(TCB) − 2455197.5 d. It is the barycentric (Roemer-corrected) time of the transit averaged over the CCDs actually used. The value in rvs_epoch_spectrum can differ from the same transit's value in rvs_epoch_parameters_double/single by up to 2.4 s, because different CCD sets are averaged.

*Evidence:* STANDARD VOTable: TIMESYS refposition=BARYCENTER timeorigin=2455197.5 timescale=TCB, plus PARAM time_extent 13.3 s. Measured max|Δ obs_time_rv| (spectrum minus double table) = 2.428 s for 1605384768664712320. NSS SB2 orbits with T0 = 2739.375 + t_periastron (J2017.5 in these units) reproduce the double-table RVs with RMS 0.71/0.75 and 0.86/0.69 km/s for two bright twins.

*Source:* GDR4 doc Sect. 25.18.3; probe_copy STANDARD VOTable; script <scratch>/research\taskA_dr4_datamodel\scripts\double_table_vs_orbit.py -> results_double_vs_orbit.txt

*Kind:* measured

### obs_time_rv documentation inconsistency

The NSS SB2 chapter describes obs_time_rv as 'stored relative to J2017.5'. This contradicts the data model and the data, where values run from 1697 to 3651 d, consistent with the JD 2455197.5 origin. Only nss_two_body_orbit.t_periastron is relative to J2017.5 (gaia_source.ref_epoch).

*Evidence:* Measured obs_time_rv range 1697–3651 d on three sources. Orbit residuals of about 0.7 km/s are obtained only with T0 = 2739.375 + t_periastron.

*Source:* GDR4 doc NSS SB2 chapter; results_double_vs_orbit.txt

*Kind:* measured

### flux and flux_error combination

The flux in each bin is the mean of the n_s valid, linearly interpolated, normalised CCD samples, and the error is sqrt(Σσ_j²)/n_s (error of the mean). The whole epoch spectrum (flux and error) is then divided by its median. Blomme et al. A.4 calls the error a 'root-mean-squared average of the flux errors', sqrt(Σσ²/n), which would make it independent of n; the data contradict that wording.

*Evidence:* Data model and paper Sect. 5.2: 'square root of the sum of their squared interpolated uncertainties divided by n_s'. Measured median error ratio: 2-CCD/3-CCD bins 1.228 (√1.5 = 1.225); 1-CCD/3-CCD bins 1.79 (√3 = 1.73).

*Source:* GDR4 doc Sect. 25.18.3; [arXiv:2612.05093](https://arxiv.org/abs/2612.05093) Sect. 5.2; [arXiv:2612.04042](https://arxiv.org/abs/2612.04042) App. A.4; measure_epoch_spectra.py -> results_epoch_spectrum_structure.txt

*Kind:* measured

### NaN and null semantics

flux is NaN exactly where flux_error is NaN, and both are NaN exactly where no valid CCD sample contributed (per-bin count 0); no mismatches were found. Most NaNs sit at the edges: 0–5 leading bins and up to 76 trailing bins in the sample. Blomme et al. report the blue edge as dominant archive-wide, and interior NaN runs occur (7 interior bins seen). In CSV, arrays are written '(v, ...)' with NaN tokens, and a null index or combined_ccd_in_index is an empty field. combined_ccd_in_index is stored only for bins where the count is below combined_ccds and is null when index is null.

*Evidence:* Measured on 112 spectra of 3 sources: 0 mismatches between NaN(flux), NaN(error) and count = 0. Archive statistics (Table 22.49): flux NaN count max 496, mean 9.2; combined_ccd_in_index null for 525,322,092 of 6,910,785,949 rows; index length up to 839.

*Source:* GDR4 doc Sect. 25.18.3 and Table 22.49; [arXiv:2612.04042](https://arxiv.org/abs/2612.04042) Sect. 4.3; measure_epoch_spectra.py -> results_epoch_spectrum_structure.txt, results_epoch_spectrum_structure_spec2.txt

*Kind:* measured

### negative and extreme flux_error

Epoch spectra are never invalidated and are all published, including those with SNR < 1, very large values or negative errors. The archive-wide minimum of flux_error is negative (−111). When the pre-normalisation median is small, the normalised fluxes and errors are inflated. Most epoch spectra have S/N < 1, and S/N ≈ 1 is reached at about G_RVS 13.5.

*Evidence:* Validation chapter 19.12.2: epoch spectra are never invalidated and may contain very large values. Table 22.49: flux_error min −111. Blomme et al. Sect. 4.4: 'the median before normalisation is quite small, which artificially increases the fluxes and flux errors'.

*Source:* GDR4 doc Sects. 19.12.2, 22 (Table 22.49), CU6 Sect. 6.1.2.3; [arXiv:2612.04042](https://arxiv.org/abs/2612.04042) Sect. 4.4

*Kind:* documented

### normalisation_method values (documented)

Documented codes are: 0 = not normalised ('combined spectra where double-lines are detected are not normalised'); 1 and 2 = polynomial/template, not applicable (about 10 spectra were mistakenly given 2); 3 = 'Degraded (scaled with a constant)', i.e. divided by the median; 4 = median negative, left unnormalised. Before combination the CCD spectra are normalised by template ratio (Teff ≥ 6500 K, G_RVS ≤ 12, median > 30 e⁻), a 2nd-degree polynomial (3500–6500 K, G_RVS ≤ 12, median > 30), or the median (otherwise, with a flux offset for G_RVS > 12). The epoch combination is always divided again by its median. Blomme et al. also state that 'Double-lined spectra, and spectra where the median is negative were not normalised.'

*Evidence:* Data model text for normalisation_method; [arXiv:2612.04042](https://arxiv.org/abs/2612.04042) App. A.3, A.4; [arXiv:2612.05093](https://arxiv.org/abs/2612.05093) step 15 and Sect. 5.2.

*Source:* GDR4 doc Sect. 25.18.3; arXiv:2612.04042 App. A.3–A.4

*Kind:* documented

### normalisation_method values (measured)

In the data, double-lined epoch spectra are median-normalised with normalisation_method = 3, contrary to the documented method-0 rule. All 112 measured spectra have method 3 and median 1.000, including all 106 transits that appear in rvs_epoch_parameters_double. Archive-wide, the column has min 1, max 4, mean 3 and std 0.0361, so code 0 never occurs and code 1 occurs.

*Evidence:* Measured median(flux) = 1.000 and method = 3 for 112/112 spectra of 1605384768664712320 (48), 2666724303366201856 (33) and 573568559984580736 (31). All transits of 1605384768664712320 have ccd_invalid_reason 76 (double-lined) in rvs_transit_description. Table 22.49 gives the archive statistics.

*Source:* measure_epoch_spectra.py -> results_epoch_spectrum_structure.txt, results_spec2_summary.txt; transit_description.py -> results_transit_description_1605384768664712320.txt; GDR4 doc Table 22.49

*Kind:* measured

### continuum level

Median normalisation puts the continuum of bright stars clearly below the true continuum, and the TiO gradient of cool stars is not removed. The authors invite users to re-determine the continuum.

*Evidence:* Blomme et al. Sect. 4.4: 'for brighter stars this continuum level is clearly too low compared to the true continuum'.

*Source:* [arXiv:2612.04042](https://arxiv.org/abs/2612.04042) Sect. 4.4 and Fig. 7

*Kind:* documented

### corrections included in epoch spectra

The CCD spectra receive the following shifts before they are combined into the epoch spectrum: (a) the barycentric correction (step 12); (b) rv_systematic_corr, a magnitude- and time-dependent wavelength shift ranging from −0.272 to +0.665 km/s in the double table (step 16, 'applied to all CCD spectra'); and (c) for about 1.5 million NSS-mode candidate astrometric binaries, an unstored shift that removes the artificial wavelength offset from the photocentre's astrometric motion. The physical orbital Doppler shift is not removed; affected stars are flagged by all_source_rvs.astrometric_motion_corrected and ccd_status bit 38. The ground-measured filter response is also removed before normalisation. The measured frame test cannot confirm (b) independently because its range in the test sources is only about 0.1 km/s.

*Evidence:* Derivation paper step 16: 'it is applied to all CCD spectra and stored in the rv_systematic_corr field'. On the NSS correction: 'an additional correction (which is not stored) is applied exclusively to the spectra of approximately 1.5 million stars'. Sect. 5.2 combines 'CCD spectra (processed as described in the previous section)'.

*Source:* [arXiv:2612.05093](https://arxiv.org/abs/2612.05093) Sect. 5.1 steps 12, 15, 16 and Sect. 5.2; GDR4 doc STA flowchart ('Apply RV corrections' before 'Combine spectra')

*Kind:* documented

### deblending, contamination and smoothing

deblended_ccds counts CCDs that were deblended. A 3×3 boxcar smoothing (over three wavelength bins) is applied to all deblended epoch spectra fainter than G_RVS 14, which degrades the resolution; it is recorded in ccd_status bit isBoxCarDeblended. is_contaminated marks a bright nearby contaminant that was not deblended (deblended_ccds = 0), which maps to ccd_invalid_reason 78 or 81. Archive means: is_contaminated 0.00939, deblended_ccds 0.744, combined_ccds 2.76.

*Evidence:* Blomme et al. Sect. 4.3 and 4.5; data model; Table 22.49 statistics.

*Source:* [arXiv:2612.04042](https://arxiv.org/abs/2612.04042) Sects. 4.3, 4.5; GDR4 doc Sect. 25.18.3, Table 22.49

*Kind:* documented

### which transits have epoch spectra

Epoch spectra are published for every valid transit, including double-lined, emission-line and contaminated ones (ccd_invalid_reason 51–90). Transits whose CCD spectra were all rejected earlier have no spectrum. For 1605384768664712320, rvs_transit_description lists 60 transits but only 48 spectra exist; the 12 without spectra have reasons 1 (×9), 29 (×2) and 45 (×1). Every epoch spectrum's transit appears in exactly one of rvs_epoch_parameters_single or _double (48 = 47 + 1, 33 = 32 + 1, 31 = 27 + 4).

*Evidence:* TAP query on rvs_transit_description cross-matched with the DataLink spectra.

*Source:* script <scratch>/research\taskA_dr4_datamodel\scripts\transit_description.py -> results_transit_description_1605384768664712320.txt; tap\rtd_1605384768664712320.csv; GDR4 doc CU6 Sect. 6.1.2.3

*Kind:* measured

### hot faint single-epoch stars missing

Through an oversight, epoch spectra of faint hot stars with only one epoch were never normalised and are therefore missing from the archive.

*Evidence:* Blomme et al. Sect. 4.4: 'for faint hot stars with only one epoch, the template spectrum was not calculated ... these epoch spectra are therefore missing from the archive'.

*Source:* [arXiv:2612.04042](https://arxiv.org/abs/2612.04042) Sect. 4.4

*Kind:* documented

### rvs_epoch_parameters_double columns

The released columns are: solution_id, source_id, transit_id, rv_assumed_sb2; radial_velocity_primary, radial_velocity_primary_error, rv_validity_flag_primary; radial_velocity_secondary, radial_velocity_secondary_error, rv_validity_flag_secondary; is_reordered; rad_vel_bary_corr; obs_time_bary_corr (ns, Roemer); obs_time_rv; els_probability[3]; radial_velocity_single, radial_velocity_single_error, rv_single_validity_flag (single-star TodCorLight model); template_teff/logg/fe_h for primary and for secondary; vbroad_primary/secondary with _error and validity flags; grvs_flux, grvs_flux_error, grvs_mag, grvs_mag_error, grvs_zero_point, grvs_validity_flag, grvs_invalid_reason; expected_sig_to_noise; rv_systematic_corr; covariance_v1_v2. There is no flux-ratio column.

*Evidence:* Data model; tap_schema.columns dump; DataLink CSV for 3 sources (106 rows).

*Source:* GDR4 doc (rvs_epoch_parameters_double); <scratch>/research\taskA_dr4_datamodel\tap\tap_columns_rvs.csv; datalink\x_double3

*Kind:* documented

### TodCor model in DR4

DR4 TodCor is a global multi-epoch fit. All transits of a source are fitted together with per-transit V1, V2 and flux ratio α, and per-source parameters: one template pair chosen by nested loops from a grid of 28 synthetic spectra (component Teff within 30%) and one broadening velocity per component. The fit uses the non-normalised CCD spectra, modelled as P(λ)·T_comp + b with a per-CCD continuum polynomial. A transit is called double-lined from an F-test plus an empirical rejection envelope. α is fitted but not published.

*Evidence:* Derivation paper Sect. 6.1.1 and Eq. 4. Measured: vbroad_primary/secondary and template_teff/logg/fe_h each take a single value per source across all transits (e.g. vbroad 16.03/15.60 km/s and template 5500/3.5/0.0 for 1605384768664712320). For SB2 sources the single-table vbroad equals vbroad_primary.

*Source:* [arXiv:2612.05093](https://arxiv.org/abs/2612.05093) Sect. 6.1.1; double_table_vs_orbit.py -> results_double_vs_orbit.txt, results_double_single_details.txt

*Kind:* documented

### is_reordered semantics

The published primary and secondary are in pipeline label order, which is not consistent from transit to transit; the RVS pipeline does no reordering. For NSS-confirmed SB2s, is_reordered = true means the two components must be swapped to follow the NSS convention (primary = more massive, M1 > M2, K1 < K2). For unconfirmed candidates is_reordered is null and no consistent order exists. Null rows number 560,914 of 787,312; where defined, the mean is 0.615.

*Evidence:* Paper: 'the is_reordered flag indicates whether the primary and secondary listed in a given epoch table should be swapped ... (in the NSS convention, the primary is the more massive component, M1>M2, i.e. K1<K2)'. Measured: the crosstab of is_reordered against 'published primary matches the NSS K1 orbit' is perfect for 106/106 transits (true ⇔ the published primary matches K2). One source (573568559984580736, q ≈ 0.4) has is_reordered = true for 26/27 transits.

*Source:* [arXiv:2612.05093](https://arxiv.org/abs/2612.05093) Sect. 6.1.1; double_table_vs_orbit.py -> results_double_vs_orbit.txt; GDR4 doc Table 22 statistics

*Kind:* measured

### rad_vel_bary_corr sign

rad_vel_bary_corr is the Gaia barycentric velocity projected on the source direction, +v_Gaia·n̂. It is positive when it redshifts the spectrum, so v_bary = v_Gaia-frame + rad_vel_bary_corr. It is already applied to the published RVs and spectra. Range in the double table: −30.6 to +30.7 km/s.

*Evidence:* Data model: computed with GREM to about 1 cm/s, 'positive = redshift of the spectrum'. Measured: rad_vel_bary_corr − v_earth·n̂ has mean −0.010/+0.012/+0.003 and RMS 0.218/0.089/0.090 km/s on three sources (Earth used as a proxy for Gaia at L2); with the opposite sign the RMS is 15–51 km/s.

*Source:* GDR4 doc rvs_epoch_parameters_double/single; [arXiv:2612.05093](https://arxiv.org/abs/2612.05093) step 12; script <scratch>/research\taskA_dr4_datamodel\scripts\bary_sign2.py -> results_bary_sign.txt

*Kind:* measured

### obs_time_bary_corr

obs_time_bary_corr is the Roemer light-travel correction in ns, with t_bary = t_Gaia + obs_time_bary_corr. It spans about ±360 s and is already included in obs_time_rv.

*Evidence:* Measured: it agrees with the projected light-travel time with RMS 1–2 s. Ranges −242..+241 s, −354..+363 s and −212..+207 s on the three sources.

*Source:* double_table_vs_orbit.py / bary_sign2.py results

*Kind:* measured

### rv_systematic_corr sign

rv_systematic_corr is documented as positive = blueshift. In rvs_epoch_parameters_double it ranges from −0.272 to +0.665 km/s, and it is stored per transit in both epoch tables.

*Evidence:* Data model column description; Table 22 statistics; per-source ranges about 0.1 km/s in results_double_vs_orbit.txt.

*Source:* GDR4 doc rvs_epoch_parameters_double; results_double_vs_orbit.txt

*Kind:* documented

### double-table velocities against NSS orbits

For bright NSS-confirmed twins the double-table velocities fit the published NSS SB2 orbit with RMS about 0.7–0.9 km/s, with median quoted errors of 0.32–0.38 km/s, so the formal errors appear underestimated by about a factor of 2. For a fast-rotating (vbroad about 100 km/s) q ≈ 0.4 system, the RMS is 9.3/3.9 km/s against median errors of 1.7/1.9 km/s. covariance_v1_v2 gives correlation coefficients with medians of 0.07–0.38.

*Evidence:* rms1/rms2 = 0.71/0.75 (1605384768664712320), 0.86/0.69 (2666724303366201856), 9.28/3.92 (573568559984580736).

*Source:* double_table_vs_orbit.py -> results_double_vs_orbit.txt

*Kind:* measured

### double-lined detection magnitude limit

Double-line detection is restricted to bright stars without emission lines. The data model and the derivation paper say G_RVS^ext ≤ 12; Blomme et al. App. B.4 says G_RVS < 11. The SB2 candidate threshold is 'at least 10' double-lined transits in the data model but 'more than 10' in the derivation paper. Fewer than one third of candidates are confirmed by NSS.

*Evidence:* Derivation paper Sect. 6.1.1: 'restricted to bright stars (G_RVS^ext ≤ 12)'; 'more than 10 of its transits'. Blomme et al. App. B.4: 'For bright stars (G_RVS<11)'.

*Source:* [arXiv:2612.05093](https://arxiv.org/abs/2612.05093) Sect. 6.1.1; [arXiv:2612.04042](https://arxiv.org/abs/2612.04042) App. B.4; GDR4 doc all_source_rvs

*Kind:* documented

### rvs_epoch_parameters_double statistics

787,312 rows (transits, not stars), a 128 MB bulk file. rv_assumed_sb2 mean 0.965; radial velocities within ±950 km/s; radial_velocity_single null for 148,622 rows; template_teff 3000–37,500 K.

*Evidence:* ESA DR4 content table; GDR4 doc Table 22 statistics.

*Source:* https://www.cosmos.esa.int/web/gaia/dr4 ; GDR4 doc Sect. 22

*Kind:* documented

### rvs_epoch_parameters_single columns for comparison

The columns needed to compare an epoch spectrum with its published RV are transit_id, radial_velocity, radial_velocity_error, raw_radial_velocity_error, radial_velocity_status, rv_validity_flag, rv_invalid_reason, rad_vel_bary_corr, obs_time_bary_corr, obs_time_rv, rv_systematic_corr, emission_lines, rv_assumed_sb2, vbroad and expected_sig_to_noise. radial_velocity_error is the corrected error sqrt(0.02 + B(G)·err²) (units as documented). rv_invalid_reason bit 62 marks TodCorLight transits of rv_assumed_sb2 sources. Status bits: 52 assumed SB2, 54 astrometric motion corrected, 55 reblended, 56 deblended. The table has 6,910,423,894 rows.

*Evidence:* Data model. Measured on the three SB2s: the single-lined transits are mostly valid, with bit 62 set on only 1 of 6; status bits 10, 12–15, 17–19, 52 and 58 are set.

*Source:* GDR4 doc rvs_epoch_parameters_single; datalink\x_single3; results_double_single_details.txt

*Kind:* documented

### all_source_flags.has_epoch_rvs

has_epoch_rvs is a graded quality level, not a boolean: 0 = none; 1 = G_RVS > 14 (spectra only); 2 = 12 < G_RVS ≤ 14; 3 = G_RVS ≤ 12 (with epoch RV and vbroad). The data model types it as byte, TAP reports short, and one doc passage wrongly says to select has_epoch_rvs = 'true'. Known issue: it is non-zero for 296,460,293 sources, but only about 40 million have epoch RVs; filter with external_apparent_grvs < 14.

*Evidence:* Data model all_source_flags; tap_schema.columns; Blomme et al. Sect. 3.1 and Fig. 4 (completeness about 1.0 for has_epoch_rvs = 3 at G 5–12); known-issues page. Blomme et al. count 296,037,326 sources with epoch spectra.

*Source:* GDR4 doc all_source_flags; https://www.cosmos.esa.int/web/gaia-users/known-issues ; [arXiv:2612.04042](https://arxiv.org/abs/2612.04042) Sect. 3.1; tap\tap_columns_rvs.csv

*Kind:* documented

### all_source_rvs.rv_assumed_sb2 and fraction_double_lined

rv_assumed_sb2 = true marks SB2 candidates (≥10 or >10 double-lined transits). These sources skip MTA, so they have no mean RV, mean spectrum, vbroad or mean G_RVS. fraction_double_lined = N_double/N_tot, with rv_nb_transits = N_tot·(1 − fdl). It is null for 271,689,699 of 312,247,580 rows. The TAP count of rv_assumed_sb2 = 'true' on 2026-12-07 is 31,222. Example 1605384768664712320: fdl = 0.9792 = 47/48, rv_nb_transits = 0, nb_transits_total = 60. For these sources gaia_source.radial_velocity holds the NSS systemic velocity.

*Evidence:* Data model; TAP COUNT(*) query; tap\asr_examples.csv, tap\count_sb2.csv, tap\gs_examples.csv.

*Source:* GDR4 doc all_source_rvs; <scratch>/research\taskA_dr4_datamodel\tap\count_sb2.csv

*Kind:* measured

### confirmed SB2 solution types

NSS confirmation corresponds to solution_type SB2, SB2ScanAngleK1, SB2ScanAngleK12, AstroSpectroSB2 or EclipsingSpectroSB2 in nss_two_body_orbit; TrendSB2 in nss_non_linear_spectro; and SB2SB1 or SB2TrendSB1 in nss_multiple_orbits. The data-model list for is_reordered omits plain 'SB2', although nss_two_body_orbit contains 6,699 ('SB2','Elliptical') rows.

*Evidence:* Derivation paper Sect. 6.1.1 list; TAP count on nss_two_body_orbit.

*Source:* [arXiv:2612.05093](https://arxiv.org/abs/2612.05093) Sect. 6.1.1; tap\nss_examples.csv

*Kind:* documented

### NSS known issues affecting SB2 ordering

Known issues: 686 EclipsingSpectroSBx solutions need a component swap (CSV in gaia-dr4-known-issue-NSSEclipsingSpectroSBxComponentSwap.zip); 560 EclipsingSpectroSBx solutions should have been excluded; the non_single_star flag misses EclipsingSpectroSB2 (429 sources); ref_flux_g, g_rank and rp_rank in nss_two_body_orbit are always null. No known issue concerns rvs_epoch_spectrum itself.

*Evidence:* DR4 known-issues page.

*Source:* https://www.cosmos.esa.int/web/gaia-users/known-issues

*Kind:* documented

### LSF files

DR4 publishes the RVS LSF as three ASCII two-column files (Sample, Amplitude): combined_lsf_fov_1, combined_lsf_fov_2 and combined_lsf_both_fov. Each has 321 points from −20 to +20 CCD samples in steps of 0.125 and is normalised so that sum × step = 1. One sample is about 8.55 km/s, so the step is 8.55/8 km/s. The LSF page itself is inconsistent: it states −20.5..20.5 at 0.125 in one place and '−20.0 to +20.0 per 0.175' in another. The DPAC tutorial picks the FoV as fov = 1 + ((transit_id >> 15) & 3) and convolves in ln λ.

*Evidence:* Measured from the zip (14,665 B): n = 321, step 0.125, x = [−20, 20], sum·step = 1.000000.

*Source:* https://www.cosmos.esa.int/web/gaia/dr4-radial-velocity-spectrometer-line-spread-functions ; zip https://anonftp.cosmos.esa.int/pub/GAIA_PUBLIC_DATA/Gaia_DR4/gaia-dr4-radial-velocity-spectrometer-line-spread-functions.zip ; https://github.com/yfremat/gdr4_rvs_lsf_tutorial ; script <scratch>/research\taskA_dr4_datamodel\scripts\inspect_lsf.py -> lsf_summary.txt

*Kind:* measured

### LSF shape and resolving power

FWHM is 2.163 samples (both FoV), 2.195 (FoV1) and 2.147 (FoV2), about 18.5 km/s, which corresponds to R ≈ 16,000 by FWHM. The profile has Airy-like wings: area/peak = 2.82 samples (≈24.1 km/s, R ≈ 12,400), only 0.835 of the area lies within ±3 samples and 0.908 within ±5, and the RMS width is 3.15 samples. Centroids are +0.177 (FoV1), −0.131 (FoV2) and +0.020 (both) samples. The documented nominal R is 11,500 (resolution element about 3 pixels; derivation paper and GSP-Spec), and 11,700 in documentation Sect. 1.1.3.12. These LSFs describe the CCD spectrum. Resampling onto the 0.025 nm epoch grid degrades the resolution by about 4%, according to a comparison with ground-based spectra.

*Evidence:* Measured on the LSF files. Blomme et al. Sect. 4.3: 'the resolution is degraded by ∼4%'. Derivation paper abstract and Sect. 2: R ≃ 11,500.

*Source:* lsf_summary.txt; [arXiv:2612.04042](https://arxiv.org/abs/2612.04042) Sect. 4.3; [arXiv:2612.05093](https://arxiv.org/abs/2612.05093) Sect. 2; GDR4 doc Sect. 1.1.3.12

*Kind:* measured

### DataLink retrieval types and parameters

Endpoint: https://gea.esac.esa.int/data-server/data. The RVS retrieval types are MEAN_SPECTRUM_RVS, EPOCH_SPECTRUM_RVS, EPOCH_PARAMETERS_RVS_SINGLE and EPOCH_PARAMETERS_RVS_DOUBLE (EPOCH_FLAGS_NSS and others also exist; there are 21 products in total, and ALL is allowed). Parameters: RETRIEVAL_TYPE (mandatory), ID, RELEASE (default 'Gaia DR4'), LINKING_PARAMETER (SOURCE_ID, TRANSIT_ID, IMAGE_ID), FORMAT (VOTABLE default, VOTABLE_PLAIN, FITS, CSV, ECSV) and DATA_STRUCTURE (DATAMODEL_STANDARD default, DATAMODEL_GAIA; COMBINED is deprecated). DATAMODEL_GAIA was formerly RAW and DATAMODEL_STANDARD formerly INDIVIDUAL. ID accepts comma lists, inclusive ranges a-b, designations, job:<id>.<col> and user tables. The links endpoint is /data-server/datalink/links?ID=...&RELEASE=Gaia+DR4.

*Evidence:* DataLink products help page.

*Source:* https://www.cosmos.esa.int/web/gaia-users/archive/datalink-products

*Kind:* documented

### DataLink ID limit

There is a cap of 50 source IDs per DataLink call for anonymous users and 5000 for authenticated users (the draft had a flat 5000). Exceeding it returns HTTP 500 with an HTML body, after the full wait.

*Evidence:* Help page quotas: 50 anonymous / 5000 authenticated. Measured: 51 IDs anonymously → HTTP 500 after 333 s with 'Maximum number of Source Ids reached (max: 50, found: 51)'.

*Source:* https://www.cosmos.esa.int/web/gaia-users/archive/datalink-products ; script <scratch>/research\taskA_dr4_datamodel\scripts\datalink_fetch.sh -> datalink\double51.out, double51.headers, run.log

*Kind:* measured

### DataLink multi-ID behaviour and latency

Comma-separated IDs in one call work. EPOCH_PARAMETERS_RVS_DOUBLE for 3 IDs returned one CSV with 106 rows in 60 s; SINGLE for 3 IDs took 63 s; EPOCH_SPECTRUM_RVS for 2 IDs took 210 s; the links request took 265 s. Responses are application/zip named anonymous-<uuid>.zip. USE_ZIP_ALWAYS=true was sent but is not documented in the DR4 help. The links listing for an SB2 has 14 products and no MEAN_SPECTRUM_RVS.

*Evidence:* curl -G sequential calls with -m 600, at most 2 concurrent.

*Source:* datalink_fetch.sh -> datalink\run.log, *.headers, links_1605384768664712320.xml

*Kind:* measured

### DATAMODEL_STANDARD vs DATAMODEL_GAIA packaging

STANDARD returns one file per transit, named EPOCH_SPECTRUM_RVS_Gaia_DR4_<source_id>-<transit_id>.<ext>, with a wavelength column (nm), flux, flux_error and combined_ccds_used (the data model calls it combined_ccds_full). Scalar columns become PARAMs. GAIA returns one file holding all requested sources and transits in archive-table layout, without wavelength. Flux and error agree bit for bit between the two. A help-page sentence says the STANDARD structure omits wavelength; in fact it is the GAIA structure that omits it.

*Evidence:* Measured on the 1605384768664712320 probe downloads in CSV, FITS and VOTable, and on the GAIA CSV for 2 sources.

*Source:* probe_copy\dl_EPOCH_SPECTRUM_RVS_DATAMODEL_STANDARD_*, x_spec2; measure_epoch_spectra.py -> results_epoch_spectrum_structure.txt

*Kind:* measured

### IVOA utypes in STANDARD VOTable

The DATAMODEL_STANDARD VOTable carries IVOA Spectrum DM 1.2 utypes. Fields: wavelength = spec:Data.SpectralAxis.Value (ucd em.wl, unit nm), flux = spec:Data.FluxAxis.Value (ucd phot.flux.density;arith.ratio, flux_axis_unit empty), flux_error = spec:Data.FluxAxis.Accuracy.StatError. PARAMs: spec:Spectrum.CoordSys.TimeFrame.* = TCB / 2455197.5 / Barycentric; obs_time_rv = spec:Spectrum.Char.TimeAxis.Coverage.Location.Value; transit_id = spec:Spectrum.Target.Description; source_id = spec:Spectrum.Target.Name. There is no spectral reference-frame keyword (no air/vacuum or barycentric marker for the spectral axis). The GAIA VOTable has only utype spec:Spectrum on the resource.

*Evidence:* grep of FIELD/PARAM in the STANDARD and GAIA VOTables.

*Source:* <scratch>/research\taskA_dr4_datamodel\probe_copy\dl_EPOCH_SPECTRUM_RVS_DATAMODEL_STANDARD_votable\*.xml

*Kind:* measured

### identifiers

solution_id differs between tables (spectrum, single, double) and between sources, so it must not be used as a join key. Join on (source_id, transit_id). transit_id also encodes the FoV in bits 15–16.

*Evidence:* Measured distinct solution_id values in the CSVs; FoV bit rule from the DPAC LSF tutorial.

*Source:* measure_epoch_spectra.py, double_table_vs_orbit.py results; https://github.com/yfremat/gdr4_rvs_lsf_tutorial

*Kind:* measured

### bulk download

The bulk-download CDN (cdn.gea.esac.esa.int/Gaia/gdr4/, Parquet) excludes rvs_epoch_spectrum. The bulk documentation gives 58 TB, available over SFTP on request; the ESA DR4 content table says 49 TB. Row counts: epoch_spectrum 6,910,785,949; single 6,910,423,894; double 787,312 (128 MB); rvs_transit_description 9,020,054,046 (TAP only).

*Evidence:* Bulk-download page and ESA DR4 content table.

*Source:* https://www.cosmos.esa.int/web/gaia/dr4 ; GDR4 bulk-download documentation

*Kind:* documented

### TAP quotas

Anonymous TAP is limited to 50,000 rows and a 1-minute async limit. rvs_transit_description (per-transit ccd_status bits, ccd_invalid_reason) is TAP-queryable, unlike the spectra.

*Evidence:* Archive help; TAP queries saved under tap\.

*Source:* https://www.cosmos.esa.int/web/gaia-users/archive ; tap\rtd_1605384768664712320.csv

*Kind:* documented

### DR4 RVS papers

The ESA DR4 papers page now lists the RVS processing papers with arXiv IDs: 'Epoch Radial Velocity Spectrometer spectra and radial velocities' (Blomme et al. 2026, arXiv:2612.04042) and 'Derivation and publication of the RVS data products' (arXiv:2612.05093). 'Measuring and validating radial velocities of RVS double lined spectra and the related SB2 orbital solutions' (Damerdji et al. 2026b), 'Properties and validation of the radial velocities' and 'Mean RVS spectra' are marked 'Expected 2027'.

*Evidence:* Page fetched 2026-12-07.

*Source:* https://www.cosmos.esa.int/web/gaia/dr4-papers ; [arXiv:2612.04042](https://arxiv.org/abs/2612.04042) ; [arXiv:2612.05093](https://arxiv.org/abs/2612.05093)

*Kind:* documented

### observation span

DR4 RVS spectra cover OBMT 1078.38 (2014-07-25) to 9100.30 (2020-01-20), about 66 months, with data gaps totalling 7.6% of nominal time. Exposure time is 4.4 s per CCD. At grvs_mag about 14 the typical S/N per sample is 0.4 for a single CCD and 0.7 for a 3-CCD transit.

*Evidence:* Derivation paper Sect. 2.

*Source:* [arXiv:2612.05093](https://arxiv.org/abs/2612.05093) Sect. 2

*Kind:* documented

### epoch grid sampling vs LSF

At 860 nm the 0.025 nm epoch bin is about 8.7 km/s, roughly one CCD sample, so the LSF core (FWHM about 18.5 km/s, Gaussian-equivalent σ about 7.9 km/s) is sampled at about 0.9 bins per σ. The linear interpolation plus the 3-CCD averaging add broadening, consistent with the documented 4%. This was not measured here.

*Evidence:* Arithmetic from the measured LSF FWHM and the documented grid.

*Source:* lsf_summary.txt; GDR4 doc Sect. 25.18.3

*Kind:* inferred

### time scale

obs_time_rv is in TCB, not TDB. Around 2017, TCB − TDB ≈ L_B·(t − 1977) ≈ 20 s. Mixing with ground BJD_TDB epochs therefore shifts phases by about 20 s, which is negligible for most SB2 periods but should be converted explicitly.

*Evidence:* From the TCB/TDB definitions (L_B = 1.55e−8); not measured.

*Source:* STANDARD VOTable TIMESYS timescale=TCB

*Kind:* inferred

## Design implications

- The fetcher should call https://gea.esac.esa.int/data-server/data with RETRIEVAL_TYPE=EPOCH_SPECTRUM_RVS (plus EPOCH_PARAMETERS_RVS_DOUBLE and EPOCH_PARAMETERS_RVS_SINGLE) and RELEASE=Gaia DR4. Prefer DATA_STRUCTURE=DATAMODEL_GAIA, FORMAT=CSV or VOTABLE, because one file holds every requested source. Join ID lists with commas in chunks of at most 50 (anonymous); allow up to 5000 only when the user supplies an authenticated session. Run at most 2 calls concurrently, set timeouts of at least 600 s, cache per source_id, and treat an HTTP 500 with 'Maximum number of Source Ids' as a chunking bug rather than a transient error.
- Build the wavelength array as 846.0 + 0.025*np.arange(961) nm. Treat it as vacuum and barycentric, and apply no barycentric correction to the epoch spectra. Templates in air (e.g. BOSZ 2024) must be converted to vacuum. Do not shift the spectra by rad_vel_bary_corr; carry it only as metadata for diagnostics.
- Do not key normalisation handling on normalisation_method == 0, because double-lined spectra come out as method 3 in practice. Accept 3; flag 4 (negative median, unnormalised) and the rare 1 or 2. Fit the continuum as a nuisance (albireo's chebyshev_response or an equivalent), because the median sits below the true continuum for bright stars and does not remove TiO gradients.
- Mask bins where flux or flux_error is NaN, and also non-finite or non-positive errors (the archive minimum is −111). Optionally down-weight transits with is_contaminated or deblended_ccds > 0, and at G_RVS > 14 those with boxcar smoothing, which needs ccd_status from rvs_transit_description over TAP. Rebuild the per-bin CCD count from combined_ccds, index and combined_ccd_in_index if the noise model needs it.
- Join spectra with their RVs on (source_id, transit_id), never on solution_id. Each transit sits in exactly one of the single or double tables. Use the obs_time_rv from the spectrum table for the spectrum; it differs from the RV table's value by up to 2.4 s.
- When reading double-table velocities as starting values or comparison data, swap primary and secondary (values, errors and validity flags) where is_reordered is true. Where it is null (not NSS-confirmed), treat the labels as an unordered pair and let albireo's assign_by_orbit or assign_components decide. The NSS convention (primary = more massive, K1 < K2) matches albireo's decreasing-mass declaration order.
- The DR4 flux ratio α is fitted but not published, so albireo must fit the light ratio itself. Per-source template_teff/logg/fe_h and vbroad_* in the double table can seed albireo's label fit but come from a coarse 28-template grid.
- Model the instrument with the published LSF files: pick combined_lsf_fov_1 or _2 per transit from fov = 1 + ((transit_id >> 15) & 3), work in ln λ at about 8.55 km/s per CCD sample, and add the epoch-grid resampling (linear interpolation onto 0.025 nm, about 4% broadening) as declared extra broadening. Do not assume a Gaussian: 16.5% of the area lies outside ±3 samples. The 0.9 bins-per-σ sampling makes exact fractional shifts and forward modelling on the native grid mandatory for TODCOR and disentangling.
- Time handling: t = obs_time_rv + 2455197.5 is BJD in TCB. Convert to TDB when combining with ground data (about 20 s). For NSS orbits, T_peri = 2739.375 + t_periastron in obs_time_rv units.
- Target selection: the 31,222 rv_assumed_sb2 = 'true' sources are the natural DR4 disentangling sample. They have no mean RV or mean spectrum, so epoch spectra are the only input. Select by external_apparent_grvs, or with rv_assumed_sb2 / fraction_double_lined, rather than has_epoch_rvs > 0, which is inflated by a known issue. Pull NSS solutions for the listed SB2 solution types and apply the 686-solution EclipsingSpectroSBx component-swap list.
- The STANDARD VOTable carries IVOA Spectrum 1.2 utypes, so albireo's existing utype-dispatched SDP reader could parse it. The flux unit is empty and no spectral frame is declared, so a Gaia-specific adapter must still hard-code vacuum and barycentric. The GAIA structure needs its own parser for the '(v, ...)' array cells in CSV, or array FIELDs in VOTable.
- Bulk work cannot use the CDN for spectra (58 TB, SFTP on request). The 128 MB double table can be bulk-downloaded as Parquet for offline selection. Spectra for more than 50 stars require an authenticated DataLink session, which the user must supply; the package must never store credentials.

## Open questions

- The exact LSF of the published epoch spectrum (after 0.025 nm linear interpolation and averaging of up to 3 CCDs with different FoV, CCD and time-dependent LSFs) is not published. Is the 4% resolution loss quoted by Blomme et al. adequate, or should albireo derive an effective epoch LSF from the CCD LSF plus a linear-interpolation kernel?
- Why do double-lined epoch spectra carry normalisation_method = 3 when the data model and Blomme et al. A.4 say they are not normalised (code 0)? Is this a documentation error or a processing difference? It needs confirmation on more sources, or a known-issue entry.
- Damerdji et al. 2026b (the SB2 paper) is 'Expected 2027'. Until it appears, the definition of els_probability[3], the exact F-test envelope and the TodCor error model are undocumented beyond the data model. The quoted errors look about a factor of 2 small against NSS orbits for bright twins.
- Magnitude limit for double-line detection: G_RVS^ext ≤ 12 (data model and derivation paper) or G_RVS < 11 (Blomme et al. App. B.4)? And is the SB2-candidate threshold 'at least 10' or 'more than 10'?
- The small residual Ca II offset (−1.67 ± 0.18 km/s on one twin) could come from template mismatch in the 28-template TodCor grid, the 3D NLTE Ca II shifts, or the rv_systematic_corr convention. It is not resolved with two sources.
- Does astroquery.gaia (or the GaiaXPy/DR4 tooling) already wrap DR4 DataLink with the 50-ID chunking and DATAMODEL_GAIA parsing? This was not checked; it would decide whether albireo calls the HTTP endpoint directly.
- The size of rvs_epoch_spectrum is quoted as 58 TB (bulk documentation) and 49 TB (ESA content table); this is cosmetic, but there is no single authoritative figure.

## Artifacts

Scratch files of the run; they are not kept in the repository.

- <scratch>/research\taskA_dr4_datamodel\scripts\measure_epoch_spectra.py
- <scratch>/research\taskA_dr4_datamodel\scripts\frame_test_cat.py
- <scratch>/research\taskA_dr4_datamodel\scripts\double_table_vs_orbit.py
- <scratch>/research\taskA_dr4_datamodel\scripts\bary_sign2.py
- <scratch>/research\taskA_dr4_datamodel\scripts\inspect_lsf.py
- <scratch>/research\taskA_dr4_datamodel\scripts\transit_description.py
- <scratch>/research\taskA_dr4_datamodel\scripts\datalink_fetch.sh
- <scratch>/research\taskA_dr4_datamodel\scripts\html2txt.py
- <scratch>/research\taskA_dr4_datamodel\results_epoch_spectrum_structure.txt
- <scratch>/research\taskA_dr4_datamodel\results_epoch_spectrum_structure_spec2.txt
- <scratch>/research\taskA_dr4_datamodel\results_spec2_summary.txt
- <scratch>/research\taskA_dr4_datamodel\results_frame_test_1605384768664712320.txt
- <scratch>/research\taskA_dr4_datamodel\results_frame_test_2666724303366201856.txt
- <scratch>/research\taskA_dr4_datamodel\results_double_vs_orbit.txt
- <scratch>/research\taskA_dr4_datamodel\results_double_single_details.txt
- <scratch>/research\taskA_dr4_datamodel\results_bary_sign.txt
- <scratch>/research\taskA_dr4_datamodel\results_transit_description_1605384768664712320.txt
- <scratch>/research\taskA_dr4_datamodel\lsf_summary.txt
- <scratch>/research\taskA_dr4_datamodel\lsf_dl\gaia-dr4-rvs-lsf.zip
- <scratch>/research\taskA_dr4_datamodel\datalink\run.log
- <scratch>/research\taskA_dr4_datamodel\datalink\x_double3
- <scratch>/research\taskA_dr4_datamodel\datalink\x_single3
- <scratch>/research\taskA_dr4_datamodel\datalink\x_spec2
- <scratch>/research\taskA_dr4_datamodel\datalink\links_1605384768664712320.xml
- <scratch>/research\taskA_dr4_datamodel\probe_copy
- <scratch>/research\taskA_dr4_datamodel\tap\tap_columns_rvs.csv
- <scratch>/research\taskA_dr4_datamodel\tap\count_sb2.csv
- <scratch>/research\taskA_dr4_datamodel\tap\nss_examples.csv
- <scratch>/research\taskA_dr4_datamodel\pdf\GaiaDR4_documentation_1.0.pdf
- <scratch>/research\taskA_dr4_datamodel\dl\arxiv_2612.04042.txt
- <scratch>/research\taskA_dr4_datamodel\dl\arxiv_2612.05093.txt
