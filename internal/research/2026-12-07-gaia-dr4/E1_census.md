# A census of bright sources

Agent report from the research workflow of 2026-12-07 (Opus).

## Summary

Census of 36 sources (26 rv_assumed_sb2 at G_ext 5.25-10.53, 13 of them with an SB2-family nss_two_body_orbit solution, 13 without; 10 single stars at G_ext 5.32-11.42), 1456 epoch-spectrum transits, fetched with 11 DataLink calls (at most 2 in flight). All 1456 transits have normalisation_method = 3 with median flux equal to 1 to within 1.0e-7. None has 0 or 4. That includes all 866 transits that appear in rvs_epoch_parameters_double. The released documentation (section 25.18.3) still says the combined spectra of double-lined transits are not normalised (method 0), but the data contradict it: the reader cannot use normalisation_method to find double-lined epochs and needs no flux-unit branch. In rvs_transit_description, ccd_status shows the CCD spectra of double-lined transits were continuum-normalised (isNormalised bit on 98% of their CCD rows) before combination. The epoch-spectrum transits of every source split exactly and disjointly into the double table plus the single table (36/36 sources, 0 overlaps, 0 missing). fraction_double_lined equals n_double/n_epoch_spectra exactly (26/26 SB2s). The tables join on (source_id, transit_id). obs_time_rv agrees to within 0.05 s when combined_ccds = 3 but differs by ±2.4 s or ±4.9 s otherwise, and solution_id differs between the products, so neither is a join key. Rows are not sorted by time (0/36 sources). is_reordered is null for every double-lined transit of the 13 SB2s without an NSS orbit (436 transits). For the 13 with an SB2-family orbit it is true 239, false 179, null 12 (of 430), and it is populated for plain solution_type 'SB2', which the documentation's 'confirmed' list omits. ccd_invalid_reason = 76 is set on the single-lined transits of assumed SB2s as well (232 non-double transits carry 76 on all 3 CCDs), so it is not a per-transit double-lined flag. Per transit: combined_ccds 3/2/1 = 1324/115/17. deblended_ccds > 0 in 110 (7.6%). is_contaminated is true in 29 transits, all from one source (5616197646838713728, reason 78), and 26 of them are in the double table. NaN covers 0.39% of samples and occurs exactly where combined_ccd_in_index = 0: 0-5 leading samples at the blue edge, and interior NaNs only in deblended transits. Samples combined from fewer CCDs make up 1.73% and have flux_error inflated by sqrt(n/c) as documented (measured 1.224 vs 1.225). The per-sample S/N, median(flux/flux_error), equals the pipeline's per-transit expected_sig_to_noise (median ratio 0.999; p5-p95 0.95-1.01; 1456 transits) and follows the albireo model: a log-linear fit gives 125/47/18/6.6 (SB2) and 138/48/16.5/5.7 (singles) at G_RVS 6/8/10/12 against the predicted 133/52/18/4.6; median measured/predicted is 0.97-0.98 over G 5-11.4. Against that, the scatter of single-star epochs about their stack median is only 0.74-0.82 of flux_error for G ≥ 7, with lag-1 correlation 0.21-0.26. Both are consistent with linear interpolation from the 0.0245 nm detector pixels onto the 0.025 nm grid (expected 0.816 and 0.25); that cause is an inference. CSV and FITS (DATAMODEL_GAIA) carry identical numbers for 1605384768664712320: flux differs by at most 6e-8, times are bit-identical, scalars and sparse arrays match. The FITS file uses variable-length PE(961) columns with no wavelength or flux-unit keywords. DataLink cost: spectra took 558-963 s per call (56-107 s per source; 2.4-12.8 MB unzipped), with 132-185 s before the first byte. Parameter tables took 144-252 s for 8-13 IDs (about 18-20 s per ID). A comma-separated RETRIEVAL_TYPE is rejected at once with HTTP 500 'Unknown retrieval type'. Only 63-73% of nb_transits_total transits have an epoch spectrum; the rest carry FullExtraction or preprocessing reasons (29 in 524 of 709, 1 in 104, 45 in 28). Double-line detection, and so rv_assumed_sb2, stops at G_ext about 11.0 in the data (3330 SB2s in a 10.7% random subset, maximum G_ext 10.998, none with fraction_double_lined > 0 above 11), although the documentation says ≤ 12.

## Findings

### normalisation_method of double-lined epoch spectra

In 1456 real DR4 epoch spectra (26 SB2s plus 10 singles), every transit has normalisation_method = 3, including all 866 transits present in rvs_epoch_parameters_double. No transit has normalisation_method 0 or 4, and none of the ~10 documented method-2 cases appeared. For method 3, max |median(flux) - 1| = 1.0e-7 over finite samples. Flux ranges from -2.12 to 4.15 (155 negative samples, essentially all in deblended transits), and no flux_error is ≤ 0.

*Evidence:* census.py and flux_stats.py: normalisation_method counts {3: 1456}; double transits {3: 866}; SB2 non-double {3: 262}. The release documentation still says '0: Not normalised. The combined spectra where double-lines are detected are not normalised.'

*Source:* <scratch>/research\taskE1_census\scripts\census.py; results\census_summary.txt, results\flux_stats.txt; doc: https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_spectroscopy/ssec_dm_rvs_epoch_spectrum.html (25.18.3, normalisation_method)

*Kind:* measured

### CCD-level normalisation of double-lined transits

The CCD spectra behind double-lined transits are continuum-normalised before combination. isNormalised (ccd_status bit 21) is set on 1861 of 1899 (98.0%) of their CCD rows in rvs_transit_description; NormTemplate (bit 22) on 4.8%; DegradedNorm (bit 24) on 1.9%. For single-lined transits of SB2-assumed sources: isNormalised 95.8%, DegradedNorm 24.4%, NormTemplate 22.0%, positive-gradient flag 24.3%.

*Evidence:* status_bits.py over the ccd_status arrays of the 1128 SB2 spectrum transits. The documentation defines bit 21 as 'set to true if the spectrum has been normalised by dividing by the continuum'.

*Source:* <scratch>/research\taskE1_census\results\status_bits.txt; doc: https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_spectroscopy/ssec_dm_rvs_transit_description.html (ccd_status)

*Kind:* measured

### astrometric-motion correction flag

ccd_status bit 38 (astrometric_motion_corrected) is set on 19.6% of the CCD rows of double-lined transits (372/1899) and 3.6% of SB2 single-lined rows. The documentation says this bit means the spectrum wavelengths were shifted to correct for astrometric motion (STAMTA in NSS mode).

*Evidence:* status_bits.py: 'astromMotionCorr 372 0.196' (SB2-double); 54, 0.036 (SB2-notdouble). The documentation reads 'spectrum wavelengths have been shifted to correct for astrometric motion'.

*Source:* results\status_bits.txt; https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_spectroscopy/ssec_dm_rvs_transit_description.html (ccd_status bit 38)

*Kind:* measured

### spectrum = double ∪ single

For every source (36/36), the epoch-spectrum transits are exactly the union of rvs_epoch_parameters_double and rvs_epoch_parameters_single rows. The two tables are disjoint (0 transits in both) and no spectrum transit is in neither. All 866 double rows and all 590 single rows match a spectrum transit on (source_id, transit_id). For SB2s: 866 double plus 262 single = 1128 spectra.

*Evidence:* census.py coverage check: 'sources with n_spec == n_double + n_single: 36 of 36'; 'in_double + in_single coverage of SB2 spectrum transits: {(True, False): 866, (False, True): 262}'.

*Source:* results\census_summary.txt, results\per_source.csv

*Kind:* measured

### fraction_double_lined definition

all_source_rvs.fraction_double_lined equals n(double-table transits) / n(epoch-spectrum transits) exactly for all 26 SB2s (e.g. 11/59 = 0.1864407 vs 0.18644068; 41/60 = 0.6833333 vs 0.68333334). The minimum n_double among the 26 is 10, consistent with the documented threshold of 'double lines are detected in at least 10 RVS transits'.

*Evidence:* per_source.csv: n_double/n_spec vs fraction_double_lined, matching to float32 precision for every SB2.

*Source:* results\per_source.csv; doc 25.18.1 rv_assumed_sb2: https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_spectroscopy/ssec_dm_rvs_epoch_parameters_double.html

*Kind:* measured

### join keys

Join the products on (source_id, transit_id). obs_time_rv in the parameter tables matches the spectrum table to within 0.05 s when combined_ccds = 3 (1324 cases). It differs by ±2.4 s (half a CCD interval) or ±4.9 s (one interval) when the spectrum combined 2 or 1 CCDs; the CCD spacing is 4.853/4.856 s. solution_id differs between the spectrum product (e.g. 5950701822735171922) and the parameter products (e.g. 5950666653799792689) of the same source, but is constant within a product and source.

*Evidence:* Histogram of (params - spectrum) obs_time_rv: double cc=3 -0.0 s ×800; cc=2 ±2.4 s ×51, 0 s ×10; cc=1 ±4.9 s ×5; single similar. Max |dt| 5.62e-5 d.

*Source:* inline analysis in this session using rvs_io.py; per_transit.csv

*Kind:* measured

### row order

Rows in the DataLink CSV are not sorted by obs_time_rv for any source (0/36 time-sorted). obs_time_rv spans 1690.7-3670.4 d (BJD(TCB) - 2455197.5).

*Evidence:* flux_stats.py: 'sources whose rows are time-sorted: 0 of 26' (SB2s), and the same for the singles.

*Source:* results\flux_stats.txt

*Kind:* measured

### is_reordered

is_reordered is null for all 436 double-lined transits of the 13 assumed SB2s without an NSS two-body orbit, as documented. For the 13 sources with an SB2-family solution it is true 239, false 179, null 12 (of 430); the 12 nulls have valid RVs. It is populated for plain solution_type 'SB2' (10 sources), which the documentation's list of 'confirmed SB2' types (SB2ScanAngleK1, SB2ScanAngleK12, AstroSpectroSB2, EclipsingSpectroSB2) does not include. The true fraction varies by source from 2/36 to 65/72.

*Evidence:* Per source, e.g. 1067685718250692352 (AstroSpectroSB2): true 65, false 1, null 6; 1605384768664712320 (SB2): false 30, true 17; 1207420658159673728 (SB2): false 33, true 2, null 1.

*Source:* results\per_source.csv (is_reordered_counts); doc 25.18.1 is_reordered

*Kind:* measured

### ccd_invalid_reason 76 is not a per-transit double-lined flag

In rvs_transit_description, 232 single-lined epoch-spectrum transits of assumed SB2s have ccd_invalid_reason 76 ('Double lined transit') on all 3 CCDs. Only 3 of the 262 single-lined transits carry no 76. Conversely, 31 double-table transits carry 78 (contamination) or 71 (duplicate) instead of 76. For example, 5257316501780040192 has 76 on 56 of 59 spectrum transits but only 11 double-lined transits. The likeliest explanation is that reason 76 is assigned at source level for rv_assumed_sb2 (inferred). The double-table membership is the per-transit indicator.

*Evidence:* in_double vs reason-76 count: {(True,3): 771, (False,3): 232, (True,0): 31, ...}. The documentation says the field stores 'the first invalidity detected'.

*Source:* results\census_summary.txt; results\per_transit.csv (td_reasons)

*Kind:* measured

### transits without epoch spectra

Only 62.6-73.0% of nb_transits_total transits have an epoch spectrum: SB2 with orbit 607/832, SB2 without 521/832, singles 328/501. The 709 transits without one have reasons 29 (needs deblending, not deblended) ×524, 1 (bad data interval) ×104, 45 (low-priority double detection) ×28, mixed 28/29/30/31 ×~50, 10 ×3, 40 ×1, and 56 ×3. Reason 56 lies in the documented 51-90 'still produced' range but has no spectrum. nb_transits_total equals the number of rvs_transit_description rows for 36/36 sources. combined_ccds always equals the number of CCDs with reason 0 or 51-90 ((3,3) 1324, (2,2) 115, (1,1) 17).

*Evidence:* census.py cross-match of the TAP table rvs_transit_description (2165 rows for the 36 sources) with the DataLink spectra.

*Source:* results\census_summary.txt; results\sample_transit_description.csv; doc 25.18.3 combined_ccds

*Kind:* measured

### combined_ccds, deblended_ccds, is_contaminated

combined_ccds is 3 in 1324 transits (90.9%), 2 in 115 (7.9%) and 1 in 17 (1.2%). deblended_ccds > 0 in 110 (7.6%), and deblended_ccds always equals the count of ccd_status bit 0. is_contaminated is true in 29 transits (2.0%), all from one source (5616197646838713728), all with reason 78, and 26 of them are in the double table. No transit is both deblended and contaminated, as documented.

*Evidence:* census_summary.txt group tables; 'deblended_ccds vs ccd_status bit0 count: {(0,0):1346,(1,1):21,(2,2):22,(3,3):67}'.

*Source:* results\census_summary.txt, results\per_source.csv

*Kind:* measured

### NaN and reduced-CCD samples

NaN flux covers 5471 of 1,399,216 samples (0.39%) in 892 of 1456 transits, and in 1456/1456 transits occurs exactly where combined_ccd_in_index = 0. flux and flux_error share the same NaN pattern (0 mismatches). In non-deblended transits, NaN is a leading run of 0-5 samples at the blue edge (1345/1346; one 2-CCD transit also has 3 trailing NaN). Interior NaN runs of up to 292 samples occur only in deblended transits. Samples combined from fewer CCDs than combined_ccds make up 24,192 (1.73%), a median of 10 per transit (non-deblended median 10, max 92), often as interior runs of 3-25 samples. index is null in 127 transits. combined_ccd_in_index takes values 0, 1 and 2.

*Evidence:* census.py flags nan_equals_zero_ccd and nan_subset_index are True for all transits; inspect_index.py run listing for the reference source.

*Source:* results\census_summary.txt, results\per_transit.csv; scripts\inspect_index.py

*Kind:* measured

### flux_error at reduced-CCD samples

flux_error at samples combined from c < n CCDs is larger than at neighbouring full-count samples by sqrt(n/c), matching the documented sigma_bin = (1/n) sqrt(sum sigma_j^2). Measured medians: n=3,c=2 → 1.224 (expected 1.225, 15,572 samples); n=3,c=1 → 1.760 (1.732, 255); n=2,c=1 → 1.417 (1.414, 1683).

*Evidence:* err_at_reduced.py: ratio of e[i] to the median e of full-count samples within ±15.

*Source:* results\err_at_reduced.txt; scripts\err_at_reduced.py

*Kind:* measured

### median flux_error vs G_RVS and S/N model

Per-transit median(flux/flux_error) equals the pipeline's expected_sig_to_noise (from the parameter tables) with median ratio 0.999 (p5 0.952, p95 1.012; 1456 transits; by combined_ccds 3/2/1: 1.000/0.995/0.974). Against G_ext (3-CCD, non-deblended, method 3), log-linear fits give S/N per 0.025 nm sample of 125/47/18/6.6 (SB2s) and 138/48/16.5/5.7 (singles) at G_RVS 6/8/10/12, compared with the predicted 133/52/18/4.6. Median measured/predicted is 0.974 (SB2) and 0.981 (singles); single-star ratios range 0.907-1.053. Outliers are SB2s whose RVS flux disagrees with external_apparent_grvs (6709885711285320832: 0.58; 128614483602226304: 0.78; 4134618441534614784: 1.41). The pipeline's own expected S/N tracks those too. Typical median flux_error: 0.0052 at G 5.25, 0.0136 at 7.19, 0.0323 at 8.96, 0.0603 at 10.2, 0.1601 at 11.42. flux_error quotes the per-detector-pixel noise: the ~2% difference between 0.025 nm and 0.0245 nm pixels does not appear, because σ² is interpolated rather than rebinned (inference from the documented method).

*Evidence:* sn_compare.py table (36 sources). The documentation states that 'The fluxes and uncertainties-squared of the CCD spectra are linearly interpolated'.

*Source:* results\sn_vs_grvs.csv, results\sn_compare.txt; scripts\sn_compare.py

*Kind:* measured

### empirical noise vs flux_error

For the 10 single stars (3-CCD, non-deblended transits, samples 100-860), the robust scatter of (flux - stack median)/flux_error, corrected for stack noise, is 0.74-0.82 for G ≥ 7.4. It is 0.85-0.91 at G 5.3-6.3, where RV jitter or systematics add to it. The lag-1 autocorrelation of residuals is 0.21-0.26 for G ≥ 7.4 (0.32-0.38 at the bright end) and lag-2 is about 0. These numbers agree with the expectation for linear interpolation of white pixel noise onto a slightly coarser grid (std factor sqrt(2/3) = 0.816, lag-1 = 0.25). That this is the cause is inferred, not shown.

*Evidence:* noise_check.py, e.g. 437698437808627200 (G 9.18, N 28): ratio 0.797, lag1 0.221; 1992377539835153408 (G 11.42, N 37): 0.821, 0.219.

*Source:* results\noise_check.txt; scripts\noise_check.py

*Kind:* measured

### rvs_epoch_parameters_double columns

The DATAMODEL_GAIA CSV has 40 columns: solution_id, source_id, transit_id, rv_assumed_sb2, radial_velocity_primary(+_error), rv_validity_flag_primary, radial_velocity_secondary(+_error), rv_validity_flag_secondary, is_reordered, rad_vel_bary_corr, obs_time_bary_corr, obs_time_rv, els_probability (3-array), radial_velocity_single(+_error), rv_single_validity_flag, template_teff/logg/fe_h_primary and _secondary, vbroad_primary/secondary (+_error, +validity flags), grvs_flux(+_error), grvs_mag(+_error), grvs_zero_point, grvs_validity_flag, grvs_invalid_reason, expected_sig_to_noise, rv_systematic_corr and covariance_v1_v2. Validity in batch A: rv_validity_flag_primary true 454 of 485, with the secondary flag identical; vbroad_validity_flag_primary true 399; radial_velocity_single empty in 30. The single table has 32 columns, including rv_validity_flag, rv_invalid_reason, radial_velocity, radial_velocity_error, emission_lines, rv_outlier_probability, outlier_status, raw_radial_velocity_error, radial_velocity_mc_error and expected_sig_to_noise.

*Evidence:* Header lines of EPOCH_PARAMETERS_RVS_DOUBLE_DATAMODEL_GAIA.csv and EPOCH_PARAMETERS_RVS_SINGLE_DATAMODEL_GAIA.csv inside the zips.

*Source:* <scratch>/research\taskE1_census\data\dl\double_A.zip, single_S1.zip; doc 25.18.1

*Kind:* measured

### CSV vs FITS

For 1605384768664712320 (48 transits), FORMAT=csv and FORMAT=fits (DATAMODEL_GAIA) contain the same rows, transit_ids, NaN patterns, scalars and sparse arrays. Max |flux diff| is 6.0e-8 and max |flux_error diff| 9.3e-10 (CSV decimal rounding of float32); obs_time_rv is bit-identical. The FITS file is one BINTABLE with variable-length columns flux/flux_error 'PE(961)' and index/combined_ccd_in_index 'PI(59)', normalisation_method 'I', is_contaminated 'L', and only obs_time_rv carries a TUNIT ('d'). There is no wavelength WCS or flux unit, and TUCD values are given. The FITS zip is 316 kB against 379 kB for the CSV zip.

*Evidence:* csv_vs_fits.py output: 'max |flux diff| 5.95e-08 max |err diff| 9.30e-10 max |t diff| d 0.0 NaN-pattern mismatches 0; scalar mismatches 0'.

*Source:* scripts\csv_vs_fits.py on <scratch>/dr4probe\dl_EPOCH_SPECTRUM_RVS_DATAMODEL_GAIA_{csv,fits}.zip

*Kind:* measured

### DataLink wall-clock

EPOCH_SPECTRUM_RVS calls took: 9 IDs 963 s (TTFB 185 s, 12.8 MB unzipped); 8 IDs 833 s; 8 IDs 575 s; 10 IDs 558 s. That is 56-107 s per source, with chunked streaming after a 132-185 s wait. Parameter-table calls (DOUBLE or SINGLE) took 144-252 s for 8-13 IDs, about 18-20 s per ID; almost all of that is time to first byte, and outputs are 12-30 kB zipped. A comma-separated RETRIEVAL_TYPE ('EPOCH_PARAMETERS_RVS_DOUBLE,EPOCH_PARAMETERS_RVS_SINGLE') fails in 0.7 s with HTTP 500 'Unknown retrieval type'. Responses come back as Transfer-Encoding: chunked with Connection: close and are named anonymous-<uuid>.zip, each holding one CSV for all IDs (e.g. EPOCH_SPECTRUM_RVS_DATAMODEL_GAIA.csv). Other agents were using the same server at the same time.

*Evidence:* fetch_log.jsonl and datalink_timing.csv.

*Source:* <scratch>/research\taskE1_census\results\datalink_timing.csv; scripts\fetch.py

*Kind:* measured

### magnitude reach of SB2 detection

In the data, rv_assumed_sb2 = true occurs only up to G_ext = 10.998: 3330 sources in a random_index_as < 3e8 subset (~10.7% of the sky catalogue), G_ext 3.11-10.998, which scales to roughly 31,000 sources overall (inferred). In a 1% subset, no source with external_apparent_grvs > 11 has fraction_double_lined > 0. The documentation says double-line detection is performed for external_apparent_grvs ≤ 12.

*Evidence:* TAP: COUNT/MIN/MAX on all_source_rvs WHERE rv_assumed_sb2='true' AND random_index_as<3e8 → 3330, 3.108, 10.998; fraction_double_lined>0 AND external_apparent_grvs>11 AND random_index_as<3e7 → 0.

*Source:* results\sb2_count_10pct.csv, results\fdl_faint_check.csv, results\sb2_faint_check.csv; doc 25.18.1

*Kind:* measured

### has_epoch_rvs grades

In a random subset (random_index_as < 3e6), has_epoch_rvs = 3 covers G_ext 3.42-12.0 (8371 single plus 38 SB2), 2 covers 12.0004-14.0, 1 covers 14.00001-17.998, and 0 covers 9.1-18.0 (no epoch spectra). rv_assumed_sb2 = true occurs only with grade 3. SB2-assumed sources have has_rvs = 0 (no mean spectrum), rv_nb_transits = 0, and null grvs_mag and rv_expected_sig_to_noise in all_source_rvs. The singles have has_rvs = 3.

*Evidence:* q_grade.adql grouped result; sample_flags.csv; sample_all_source_rvs.csv. The documentation states that for rv_assumed_sb2 'no combined radial velocity, line-broadening velocity, mean spectrum ... are produced'.

*Source:* results\grade_by_sb2.csv, results\sample_flags.csv, results\sample_all_source_rvs.csv

*Kind:* measured

### documented grid, frame, time

The released documentation (Gaia DR4 Documentation release 1.0, 25.18.3) gives: 961 elements, 'wave[i]=846.0+i×0.025 nm (i=0..960)'; 'The spectra are shifted from the Gaia reference frame to the barycentric reference frame and are normalised'; obs_time_rv is BJD(TCB) − 2 455 197.5, the mean over the CCDs used for the spectrum. Every one of the 1456 transits has 961-sample flux and flux_error arrays. Air vs vacuum was not checked in this task.

*Evidence:* Text of the downloaded data-model page.

*Source:* https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_spectroscopy/ssec_dm_rvs_epoch_spectrum.html

*Kind:* documented

### double-lined transits that are not SB2s

The documentation says a double-lined transit does not necessarily imply a physical SB2: the second set of lines may come from a background contaminant. It also says double-lined transits with rv_assumed_sb2 = false exist but are excluded from multi-transit analysis, and that only about one third of rv_assumed_sb2 sources are confirmed by NSS. In this sample, 26 of the 29 contaminated transits (one source) are in the double table.

*Evidence:* Quoted wording: 'the second set of lines may arise from a background contaminant'.

*Source:* https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_spectroscopy/ssec_dm_rvs_epoch_parameters_double.html; https://gea.esac.esa.int/archive/documentation/GDR4/Data_processing/chap_cu6spe/sec_cu6spe_intro/ssec_cu6spe_epochdataprod.html

*Kind:* documented

## Design implications

- The reader should not branch on normalisation_method to detect double-lined or unnormalised spectra: every one of 1456 real transits (866 double-lined) is method 3 with median flux exactly 1. Keep a defensive check that logs or rejects methods 0, 2 and 4, but do not build a flux-unit path for them.
- Identify double-lined epochs, and take the pipeline velocities used as starting values, by joining EPOCH_PARAMETERS_RVS_DOUBLE and EPOCH_PARAMETERS_RVS_SINGLE to EPOCH_SPECTRUM_RVS on (source_id, transit_id). Every spectrum appears in exactly one of the two tables. Never join on solution_id or obs_time_rv. For a given SB2, fetch all three products (three calls; one retrieval type per call).
- Sort rows by obs_time_rv after reading; the server returns them unsorted.
- Mask NaN samples (they are exactly the combined_ccd_in_index = 0 samples, mostly 0-5 at the blue edge). Use flux_error as delivered, because it already inflates by sqrt(n/c) at reduced-CCD samples. Keep index and combined_ccd_in_index only as diagnostics.
- Default-exclude, or at least flag, deblended_ccds > 0 transits (7.6%). They carry all interior NaN runs (up to 292 samples), most reduced-CCD samples and the negative fluxes (down to -2.1). Flag is_contaminated = true transits too (2%, one source), because the second set of lines there may come from the contaminant.
- flux_error equals the pipeline's expected_sig_to_noise (median ratio 0.999) and the gaia.py S/N model (median measured/predicted 0.97-0.98 at G 5-11.4), so the simulator's noise level is validated against the release. The real noise differs in structure, though: the white scatter is about 0.8 × flux_error with lag-1 correlation of about 0.22. The likelihood (or the simulator, if it is to mimic DR4) needs an error rescale and/or a banded noise covariance. Calibrate this on more stars before choosing a constant.
- When using pipeline velocities, apply is_reordered (swap primary and secondary when true). Treat null as 'no consistent labelling' for sources without an NSS SB2-family solution. Count plain solution_type 'SB2' as confirmed, since it carries is_reordered. Do not use rvs_transit_description reason 76 as a per-transit double-lined flag.
- Do not expect DR4 SB2 epochs beyond G_RVS ≈ 11: rv_assumed_sb2 ends at G_ext 10.998 in the data. Any example selection or survey forecast in albireo should use ≤ 11 for SB2s, and should expect only about 63-73% of nb_transits_total to have epoch spectra (lower for crowded sources, e.g. 18 of 85).
- For SB2s, all_source_rvs has no grvs_mag or expected S/N and no mean spectrum (has_rvs = 0). Use external_apparent_grvs and the per-transit expected_sig_to_noise from the parameter tables for source-level magnitude and S/N.
- The archive client must allow for slow calls: about 2-4 min to the first byte, then roughly 1-2 min per source for spectra and about 20 s per ID for the parameter tables. Use a long per-read timeout (600 s worked), cache zips keyed by (retrieval_type, ID set, format), batch about 8-13 IDs per call, keep concurrency at 2 or below, and stream to disk because the response is chunked with no Content-Length.
- CSV and FITS are numerically equivalent (differences at float32 rounding). The FITS zip is only about 17% smaller and needs variable-length-array handling. Either format works; the wavelength grid must come from the documented formula, since FITS carries no WCS.
- Consider whether the astrometric-motion-corrected flag (ccd_status bit 38, about 20% of double-lined CCD spectra) matters for the wavelength frame albireo assumes.

## Open questions

- Does normalisation_method 0 (documented for double-lined spectra) or 4 occur anywhere in DR4, or does the documentation describe a pre-release behaviour? It was not seen in 1456 transits, and the epoch spectra cannot be queried through TAP to count it globally.
- How much residual continuum shape remains in method-3 double-lined spectra (CCD-level polynomial normalisation applied to a composite spectrum)? Not measured here.
- Does ccd_status bit 38 (astrometric_motion_corrected) mean the published epoch-spectrum wavelengths include an extra shift for about 20% of double-lined CCD spectra, and should a disentangling model undo it?
- Is the 0.8 × flux_error scatter with lag-1 ≈ 0.22 constant across magnitude and CCD count, and is it fully explained by interpolation? The bright end (G < 6.5) shows larger ratios and lag-1, probably RV jitter or systematics in the stack-median method. This overlaps the separate noise task.
- Why do 12 double-lined transits of NSS-confirmed SB2s have null is_reordered despite valid RVs (possibly transits rejected by the NSS fit)?
- Do the per-ID DataLink costs (spectra 56-107 s, parameters ~19 s) scale linearly to large batches (the draft's 5000-source limit was not tested), and how much of the cost came from other agents loading the server at the same time?
- Why does reason 56 ('Calibration Faint Star', inside the documented 51-90 'spectra still produced' range) have no epoch spectrum in 3 transits?
- Is the documentation's 'detection of double lines is performed for external_apparent_grvs ≤ 12' a documentation error, or are G 11-12 detections present but always fewer than 10 per source? fraction_double_lined is 0 for all G > 11 sources in a 1% subset, which points to the former.

## Artifacts

Scratch files of the run; they are not kept in the repository.

- <scratch>/research\taskE1_census\results\per_source.csv
- <scratch>/research\taskE1_census\results\per_transit.csv
- <scratch>/research\taskE1_census\results\census_summary.txt
- <scratch>/research\taskE1_census\results\sn_vs_grvs.csv
- <scratch>/research\taskE1_census\results\sn_compare.txt
- <scratch>/research\taskE1_census\results\noise_check.txt
- <scratch>/research\taskE1_census\results\status_bits.txt
- <scratch>/research\taskE1_census\results\flux_stats.txt
- <scratch>/research\taskE1_census\results\err_at_reduced.txt
- <scratch>/research\taskE1_census\results\datalink_timing.csv
- <scratch>/research\taskE1_census\results\fetch_log.jsonl
- <scratch>/research\taskE1_census\results\batches.txt
- <scratch>/research\taskE1_census\results\batches_single_params.txt
- <scratch>/research\taskE1_census\results\sample_transit_description.csv
- <scratch>/research\taskE1_census\results\sample_all_source_rvs.csv
- <scratch>/research\taskE1_census\results\grade_by_sb2.csv
- <scratch>/research\taskE1_census\results\sb2_count_10pct.csv
- <scratch>/research\taskE1_census\scripts\fetch.py
- <scratch>/research\taskE1_census\scripts\tap.py
- <scratch>/research\taskE1_census\scripts\rvs_io.py
- <scratch>/research\taskE1_census\scripts\census.py
- <scratch>/research\taskE1_census\scripts\csv_vs_fits.py
- <scratch>/research\taskE1_census\scripts\sn_compare.py
- <scratch>/research\taskE1_census\scripts\noise_check.py
- <scratch>/research\taskE1_census\scripts\status_bits.py
- <scratch>/research\taskE1_census\scripts\err_at_reduced.py
- <scratch>/research\taskE1_census\scripts\flux_stats.py
- <scratch>/research\taskE1_census\scripts\pick_sample.py
- <scratch>/research\taskE1_census\data\dl\spec_A.zip
- <scratch>/research\taskE1_census\data\dl\spec_B.zip
- <scratch>/research\taskE1_census\data\dl\spec_C.zip
- <scratch>/research\taskE1_census\data\dl\spec_D.zip
- <scratch>/research\taskE1_census\data\dl\double_A.zip
- <scratch>/research\taskE1_census\data\dl\double_B.zip
- <scratch>/research\taskE1_census\data\dl\double_C.zip
- <scratch>/research\taskE1_census\data\dl\single_S1.zip
- <scratch>/research\taskE1_census\data\dl\single_S2.zip
- <scratch>/research\taskE1_census\data\dl\single_S3.zip
- <scratch>/research\taskE1_census\data\docs\ssec_dm_rvs_epoch_spectrum.html
- <scratch>/research\taskE1_census\data\docs\ssec_dm_rvs_epoch_parameters_double.html
- <scratch>/research\taskE1_census\data\docs\transit_description.txt
