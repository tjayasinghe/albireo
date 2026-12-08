# NSS conventions

Agent report from the research workflow of 2026-12-07 (Opus).

## Summary

Every DR4 epoch in nss_two_body_orbit is counted from gaia_source.ref_epoch. The documentation gives that epoch as J2017.5 = JD 2457936.875 (TCB). The data agree: ref_epoch is 2017.5 in all 100,000 sampled gaia_source rows, and t_periastron/P lies in [-0.5, +0.5] for every spectroscopic type. So T_peri(BJD_TCB) = 2457936.875 + t_periastron, which is t_periastron + 2739.375 in obs_time_rv units. The eclipse times use the same zero point.

I checked this against the DR4 double-lined epoch RVs (DataLink EPOCH_PARAMETERS_RVS_DOUBLE) for 10 systems: 4 SB2, 2 AstroSpectroSB2 and 4 EclipsingSpectroSB2. With J2017.5 the RV residuals are 0.7-5 km/s. The one exception is a poorly fitted SB2 at 13 km/s, and it still fits best at J2017.5. The DR3 epoch J2016.0 gives 26-188 km/s. Scanning the reference epoch freely puts the best value within 1-2 sigma of J2017.5 for 9 of the 10 systems; the exception is an eclipsing SB2 off by 8 catalogue sigma, with residuals still 5 km/s.

arg_periastron is in degrees and belongs to the primary, with RV1 = gamma + K1[cos(v+w) + e cos w] and RV2 = gamma - K2[...]. Adding 180 degrees gives 58-157 km/s residuals. For SB2 the primary is the more massive star (K1 <= K2 in all 6699 rows). This convention is broken in 19 SB2ScanAngleK1 rows, 68 AstroSpectroSB2 rows and 114 EclipsingSpectroSB2 rows (q > 1); 104 of those 114 are on ESA's component-swap list.

EclipsingSpectroSB2 (429 rows) stores no K2 (use K2 = K1/mass_ratio) and no period_error. 402 of them are circular, with e = 0 and w = 0, and their t_periastron is exactly eclipse_time_primary - P/4. That is the epoch of maximum primary RV, not the time of primary eclipse as the documentation says. The eclipse times are computed from (P, e, w, T_peri) to machine precision, so they add no independent information.

g_luminosity_ratio (G band, secondary/primary, range 0.005-0.997) and mass_ratio are filled only for EclipsingSpectroSB2. They are NULL in every SB2, SB2ScanAngle and AstroSpectroSB2 row. No SB2-family row is circular: all are 'Elliptical' with bit_index 255.

The SB2 parameter order for the covariance is (center_of_mass_velocity, period, semi_amplitude_primary, semi_amplitude_secondary, eccentricity, arg_periastron, t_periastron). The correlations are stored as an upper triangle, packed column-major. Measured vector lengths are 21 (SB2), 36 and 55 (ScanAngle types), 105 (AstroSpectroSB2: 15 parameters, although the documentation says 17) and 190 (EclipsingSpectroSB2: 20 slots, NaN where a parameter was not fitted).

The catalogue (w, T_p) uncertainties are not usable for near-circular orbits. For source 1605384768664712320 (e = 0.0017) the catalogue gives sigma_w = 0.11 deg and sigma_Tp = 0.001 d, while a Fisher matrix from the epoch RVs gives 54 deg and 0.60 d. The phase quantity T_max = T_p - wP/360 agrees between the two (0.0013 vs 0.0012 d). 2077 of the 6699 SB2 orbits have e/sigma_e < 2.

The published epoch RVs are not reordered. Swap primary and secondary wherever is_reordered = true; without the swap the residuals are 50-90 km/s instead of about 1. Rows with NULL is_reordered occur even in confirmed SB2s, and their meaning is not documented.

All SB2-family sources have has_epoch_rvs = 3 and rv_assumed_sb2 = true. That is 8387 main-table rows plus 26 in nss_two_body_orbit_supp, 8394 distinct sources, out of 31,222 sources flagged rv_assumed_sb2.

A source can have several rows: SB2 sources also carry Orbital, OrbitalAlternative and EclipsingBinary rows, but never two SB2-family rows in the main table. There is no column marking a preferred solution. gaia_source.radial_velocity_origin and astrometry_origin name the table that was adopted, and radial_velocity equals the SB2-family systemic velocity to within 1e-5 km/s. 19 supplementary AstroSpectroSB2 solutions duplicate main-table SB2 rows; this explains the documentation's SB2 count of 6680 against 6699 in TAP. The documentation says supplementary astrometric results supersede the main table, but gaia_source keeps the main-table SB2 systemic velocity for those 19.

## Findings

### t_periastron reference epoch (documented)

t_periastron (days) is counted from gaia_source.ref_epoch and lies in [-P/2, +P/2].

*Evidence:* Datamodel 25.10.12: "The epoch at periastron is given relative to gaia_source.ref_epoch, in the range [-period/2, +period/2]." TAP unit 'd'.

*Source:* https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_non--single_stars/ssec_dm_nss_two_body_orbit.html (t_periastron); tap_schema.columns

*Kind:* documented

### gaia_source.ref_epoch value and timescale

The DR4 reference epoch is J2017.5 = JD 2457936.875 (TCB) = 2017-07-02 09:00:00 TCB. So T_peri(BJD_TCB) = 2457936.875 + t_periastron, and in obs_time_rv units (BJD_TCB - 2455197.5) it is t_periastron + 2739.375 d. DR3 used J2016.0 = JD 2457389.0, which is 547.875 d earlier.

*Evidence:* gaia_source datamodel: "For Gaia DR4, this is J2017.5 = JD 2457 936.875 (TCB) = 2017 July 2, 09:00:00 (TCB)." TAP: ref_epoch = 2017.5 in 100000 of 100000 random_index-selected rows and for the test sources.

*Source:* https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_main_source_catalogue/ssec_dm_gaia_source.html (ref_epoch); data/ref_epoch_distinct.csv

*Kind:* documented

### t_periastron range (measured)

t_periastron/period lies within [-0.49998, +0.49997] for SB2. Every spectroscopic solution type (SB1, AstroSpectroSB1/2, EclipsingSpectroSB1/2, SB2ScanAngle*) also stays within [-0.5, +0.5].

*Evidence:* MIN/MAX(t_periastron/period) grouped by solution_type, subtype, bit_index.

*Source:* scripts/tap.py with the query saved in data/counts_spectro_main.csv (async TAP)

*Kind:* measured

### t_periastron epoch verified against epoch RVs

On 10 systems, the epoch RVs fit the catalogue orbit when T_peri = J2017.5 + t_periastron; J2016.0 and 2010.0 do not. RMS residuals at J2017.5: 1605384768664712320 (SB2) 0.69/0.76 km/s; 4638088148766107904 (SB2, e=0.52) 0.74/0.90; 6649390993837037824 (SB2) 1.6/2.4; 3398869648691924864 (SB2, gof 22.6) 12.7/13.1; 4565427644399371648 (AstroSpectroSB2) 1.40; 5376714217486454016 (AstroSpectroSB2, e=0.70) 0.85; 495709221044416896 (EclipsingSpectroSB2, circular) 5.0; 2974701294175037056 (EclipsingSpectroSB2) 4.2; 3001376339617792512 and 4500441112720667904 (EclipsingSpectroSB2, swap-listed) 5.1 and 1.3. At J2016.0 the same systems give 26-188 km/s. A free scan of the reference epoch over one period gives best REF - J2017.5 = +0.0007+-0.0010, +0.0037+-0.0059, -0.011+-0.036, +0.31+-0.16 (the poor fit), 0.000 (grid step 0.003 d), 0.000 (grid step 0.002 d), +0.0049 (catalogue sigma_Tp 0.0006), -0.094 (sigma_Tp 0.047), -0.0014 (sigma_Tp 0.006) and -0.0004 (sigma_Tp 0.0007) d.

*Evidence:* Keplerian model of Eq. 11.93 with t = obs_time_rv + 2455197.5. Only pairs with both rv_validity flags true; primary and secondary swapped where is_reordered = true; NULL is_reordered rows dropped. Inverse-variance chi2 scan over 20001-40001 grid points.

*Source:* python -I scripts/verify_tperi.py dl1/x/EPOCH_PARAMETERS_RVS_DOUBLE_DATAMODEL_GAIA.csv data/rows_4sb2.csv data/verify_tperi_results.csv; scripts/verify_tperi_combined.py (data/verify_tperi_combined_output.txt); scripts/verify_swaplisted.py (data/verify_swaplisted_output.txt)

*Kind:* measured

### obs_time_rv zero point

obs_time_rv is BJD(TCB) - 2455197.5 d (2010-01-01T00:00 TCB), not relative to J2017.5. NSS section 11.6.3 says it is "stored relative to the reference epoch J2017.5", which contradicts both the datamodel and the data.

*Evidence:* rvs_epoch_parameters_double datamodel: "Barycentric JD in TCB - 2 455 197.5 (day)". Measured values for 1605384768664712320 run from 1697.28 to 3648.16, i.e. 2014.6-2020.0, which would be impossible if counted from J2017.5.

*Source:* https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_spectroscopy/ssec_dm_rvs_epoch_parameters_double.html (obs_time_rv); https://gea.esac.esa.int/archive/documentation/GDR4/Data_analysis/chap_cu4nss/sec_cu4nss_spectroSB2/ssec_cu4nss_spectroSB2_cleaning.html; dl1/x/EPOCH_PARAMETERS_RVS_DOUBLE_DATAMODEL_GAIA.csv

*Kind:* measured

### eclipse_time_primary/secondary

Eclipse times are in days from the same J2017.5 reference as t_periastron, and they are not wrapped (eclipse_time_primary/P ranges from -0.44 to 1.46 in EclipsingSpectroSB2). They are computed from (P, e, w, T_p): primary eclipse when v + w = 90 deg, secondary when v + w = 270 deg, using the primary's w. For all 27 eccentric EclipsingSpectroSB2 rows the agreement is at machine precision (max |dphase| 4e-16). For the 402 circular rows, ecl1 = T_p + P/4 (358 rows) or T_p + 5P/4 (44 rows), and ecl2 - ecl1 = P/2 exactly.

*Evidence:* Datamodel: "expressed relative to the same reference epoch as the periastron epoch, i.e., gaia_source.ref_epoch" (unit given as Julian Date (day); TAP unit 'd'). Measured: (t_periastron - eclipse_time_primary)/P is -0.25 or -1.25 for every circular row.

*Source:* Datamodel 25.10.12 (eclipse_time_primary); python -I scripts/eclipse_times_check.py data/ecl_vs_tp.csv; data/circ_omega.csv

*Kind:* measured

### circular orbits: what t_periastron means

For circular eclipsing and combined solutions (e = 0, w = 0), the stored t_periastron is the epoch of maximum primary RV (the ascending node), so RV1 = gamma + K1 cos(2 pi (t - T_p)/P). It is NOT the time of primary eclipse, as the datamodel states; primary eclipse falls at T_p + P/4. This holds for all 402 circular EclipsingSpectroSB2 rows and, by the same 0.25-period offset, for all circular EclipsingBinary and EclipsingSpectroSB1 rows.

*Evidence:* The datamodel says, for combined eclipsing/spectroscopic binaries, that t_periastron "is the time of primary eclipse". RV test: with the stored T_p and w = 0 the residuals are 5.0 km/s (495709221044416896) and 1.29 km/s (4500441112720667904, labels swapped); with T_p := J2017.5 + eclipse_time_primary they are 101 and 110 km/s.

*Source:* Datamodel 25.10.12 (t_periastron); data/circ_omega.csv; data/verify_tperi_combined_output.txt; data/verify_tperi_swaplisted_output.txt

*Kind:* measured

### arg_periastron convention

arg_periastron is in degrees and is the primary's w, measured from the ascending node (the node where the star recedes). The model is RV1 = gamma + K1[cos(v+w) + e cos w] and RV2 = gamma - K2[cos(v+w) + e cos w]. Circular orbits store w = 0 with NULL arg_periastron_error. Stored ranges: SB2 [0.02, 359.996] and AstroSpectroSB2 [0.11, 359.40], but EclipsingSpectroSB2 [-177.3, 163.5] and EclipsingSpectroSB1 [-178.6, 178.2], so eclipsing types use (-180, 180].

*Evidence:* Datamodel: "zero point of the angle is the ascending node (node on the line of nodes where the objects are moving away from the observer)". Section 11.6.6.2 Eq. 11.93 and section 11.8.3 Eq. 11.109 (RV1 = K1[cos(nu + w1) + e cos w1]). Measured: w+180 with the same K assignment gives 58-157 km/s RMS against 0.7-5 km/s for w.

*Source:* Datamodel 25.10.12 (arg_periastron); https://gea.esac.esa.int/archive/documentation/GDR4/Data_analysis/chap_cu4nss/sec_cu4nss_spectroSB2/ssec_cu4nss_spectroSB2_model.html; data/omega_range.csv; data/verify_tperi_results.csv

*Kind:* measured

### which star is the primary

For SB2 the primary is the more massive star (K1 <= K2): the SB2 pipeline swaps components and adds pi to w whenever K1 > K2. The datamodel wording ("first component ... expected to be any of the two stars") is outdated. Measured K1/K2 <= 0.999993 in all 6699 SB2 rows. The rule does not hold elsewhere: K1 > K2 in 19/98 SB2ScanAngleK1 and 68/1156 AstroSpectroSB2 rows. For EB-based solutions the primary is the brighter star in G, and q = M2/M1 > 1 in 114/429 EclipsingSpectroSB2 rows.

*Evidence:* Section 11.6.6.2: "the velocity pairs are swapped whenever K1>K2, with the longitude of periastron w simultaneously incremented by pi". Section 11.7.6: "the primary is the more luminous component in the case of an EB but the more massive component in the case of an SB".

*Source:* https://gea.esac.esa.int/archive/documentation/GDR4/Data_analysis/chap_cu4nss/sec_cu4nss_spectroSB2/ssec_cu4nss_spectroSB2_model.html; .../sec_cu4nss_eclipsing_bin/ssec_cu4nss_eclipsing_bin_combined.html; data/k1k2_order.csv, data/k1gtk2.csv, data/q_gt1.csv

*Kind:* measured

### units and meanings of orbital columns

period: d. center_of_mass_velocity: km/s, barycentric; it equals gaia_source.radial_velocity within 1e-5 km/s (and its error equals radial_velocity_error) for 8339 SB2-family rows with radial_velocity_origin = 'nss_two_body_orbit'. semi_amplitude_primary/secondary: km/s. mass_ratio: q = M_S/M_P, dimensionless. g_luminosity_ratio: G-band luminosity of secondary over primary. temperature_primary/secondary: K. temperature_ratio: fitted temperature over unfitted temperature, with temperature_ratio_definition 1 = T1(fit)/T2(fixed), 2 = T2(fit)/T1(fixed), 3 = T1/T2 both fitted; the primary is always the brighter in G.

*Evidence:* TAP units: period 'd', velocities 'km.s**-1', temperatures 'K'. Datamodel: "The mass ratio q=M_S/M_P"; "Ratio of the G-band luminosity of the secondary over the primary"; temperature_ratio_definition codes. gaia_source comparison from data/gs_origin_main.csv (mean |diff| 4e-7 km/s).

*Source:* data/cols_nss_desc.csv (tap_schema.columns); Datamodel 25.10.12; data/gs_origin_main.csv

*Kind:* documented

### which columns are filled per solution type

SB2 (6699 rows, all subtype 'Elliptical', bit_index 255) and SB2ScanAngleK1/K12 (98 and 5 rows): K1 and K2 with errors, e, w, T_p and P with errors all present; mass_ratio, g_luminosity_ratio, temperatures, inclination, eclipse times and rv_used are all NULL. AstroSpectroSB2 (1156 main + 26 supp): K2 present, mass_ratio and g_luminosity_ratio NULL. EclipsingSpectroSB2 (429 rows): semi_amplitude_secondary and its error are NULL (K2 = K1/mass_ratio), period_error is NULL (period fixed from photometry), while mass_ratio, g_luminosity_ratio (0.0053-0.997), temperatures, inclination and eclipse times are present. The draft said g_luminosity_ratio is NULL for many SB2; in fact it is NULL for every SB2, SB2ScanAngle and AstroSpectroSB2 row.

*Evidence:* COUNT(column) grouped by solution_type, subtype and bit_index. RV check of K2 = K1/q: 4.2-5.1 km/s RMS on two EclipsingSpectroSB2 systems.

*Source:* data/counts_spectro_main.csv, data/counts_spectro_supp.csv, data/k1k2_order.csv; data/verify_tperi_combined_output.txt

*Kind:* measured

### solution_type and subtype vocabulary

The documented solution_type values are AstroSpectroSB1, AstroSpectroSB2, EclipsingBinary, EclipsingSpectroSB1, EclipsingSpectroSB2, Orbital, OrbitalPoorlyConstrained, OrbitalAlternative, Pulsation, PulsationScanAngleK1, PulsationScanAngleK12, SB1, SB1ScanAngleK1, SB1ScanAngleK12, SB2, SB2ScanAngleK1, SB2ScanAngleK12 and VIMO. subtype is 'Elliptical' or 'Circular' for SB and AstroSpectro types; 'Elliptical', 'Circular' or 'Faceon' for Orbital types; and for Eclipsing* types a concatenation of the fitted keys Mass, S1, S2, Ecc, T1, T2 (no 'Ecc' means circular). The double-lined types carrying K2 are SB2, SB2ScanAngleK1 and SB2ScanAngleK12, plus AstroSpectroSB2. EclipsingSpectroSB2 is double-lined but stores q instead of K2. Measured counts in the main table: SB2/Elliptical 6699; SB2ScanAngleK1/Elliptical 98; SB2ScanAngleK12/Elliptical 5; AstroSpectroSB2/Elliptical 1156 (+26 in _supp); EclipsingSpectroSB2: MassS1S2T1 190, MassS1S2T2 143, MassS1S2T1T2 32, MassS2T2 21, MassS1S2EccT1 17, MassS2T1 16, MassS1S2EccT2 8, MassS1S2EccT1T2 2. Outside this table: SB2SB1 240 and SB2TrendSB1 58 in nss_multiple_orbits, TrendSB2 12 in nss_non_linear_spectro.

*Evidence:* Datamodel lists for solution_type and subtype; SELECT solution_type, subtype, bit_index, COUNT(*) ... GROUP BY.

*Source:* Datamodel 25.10.12 (solution_type, subtype); data/counts_spectro_main.csv; data/other_sb2_tables.csv, data/other_sb2_tables2.csv

*Kind:* documented

### how circular orbits are stored

No SB2-family row is circular in DR4: every SB2 row is 'Elliptical'. The minimum e is 1.8e-4, and the 8 rows with e < 0.0005 still have a non-NULL eccentricity_error, so the documented 'pseudo-circular' NULL-error convention is not applied to SB2. Circular orbits exist only in EclipsingSpectroSB2 (402/429; subtypes without 'Ecc'), SB1 'Circular' and similar types: there e = 0.0 exactly, w = 0.0, and eccentricity_error and arg_periastron_error are NULL.

*Evidence:* COUNT(eccentricity_error) = 6699 = n for SB2; MIN/MAX(eccentricity) = 0.0/0.0 for non-Ecc eclipsing subtypes; circ_omega.csv shows wmin = wmax = 0 and n_werr = 0.

*Source:* data/counts_spectro_main.csv; data/circ_omega.csv; data/sb2_all_flags.csv

*Kind:* measured

### covariance reconstruction: bit_index and order

bit_index has M+1 bits: the most significant bit is always 1, the next bit belongs to the first parameter in the documented list, and the least significant bit to the last. A 1 means fitted. correlations always holds M(M-1)/2 values (NaN where a parameter was not fitted), packed as the upper triangle in column-major order: for j = 1..M-1 and i = 0..j-1, R[i,j] = C[k++]. Build Cov = R * outer(sigma, sigma) from the *_error columns. Parameter orders: SB2 (bit_index 255, M = 7): center_of_mass_velocity, period, semi_amplitude_primary, semi_amplitude_secondary, eccentricity, arg_periastron, t_periastron. SB2ScanAngleK1 (1023, M = 9): the same plus velocity_scan_angle_cosine1, velocity_scan_angle_sine1. SB2ScanAngleK12 (4095, M = 11): plus velocity_scan_angle_cosine2, velocity_scan_angle_sine2. AstroSpectroSB2 (65535, M = 15): ra, dec, parallax, pmra, pmdec, semi_major_axis, arg_periastron, pos_ascending_node, inclination, semi_amplitude_primary, center_of_mass_velocity, semi_amplitude_secondary, eccentricity, period, t_periastron. EclipsingSpectroSB2 (M = 20): internal, t_periastron, center_of_mass_velocity, semi_amplitude_primary, mass_ratio, fill_factor_primary, fill_factor_secondary, esinw, inclination, ecosw, internal, internal, temperature_primary, temperature_secondary, then 6 internal slots. Measured vector lengths: 21, 36, 55, 105 and 190. Two EclipsingSpectroSB2 rows have 162 and 145 NaN of 190. SB1 'Circular' bit_index 121 = 0b1111001 decodes correctly to e and w not fitted.

*Evidence:* Datamodel bit_index text: "bit_index contains M+1 bits ... The last variable is related to the trailing Least Significant Bit"; correlations: "column-major storage scheme" with the matrix layout C[0], C[1], C[2], C[3]...

*Source:* Datamodel 25.10.12 (bit_index, correlations); data/row_1605384768664712320.csv, data/rows_ecl_astro.csv, data/scanangle_rows.csv

*Kind:* documented

### AstroSpectroSB2 parameter count in the documentation

The documentation says AstroSpectroSB2 has "the following 17 parameters" but lists 15. bit_index 65535 has 16 bits (MSB + 15), and the correlations vector has 105 = 15*14/2 entries, so M = 15.

*Evidence:* Measured len(correlations) = 105 with 0 NaN for 4565427644399371648 and 5376714217486454016.

*Source:* Datamodel 25.10.12; python check in transcript on data/rows_ecl_astro.csv

*Kind:* measured

### check of correlation packing against the epoch RVs

I could not confirm the correlation order independently. A Fisher matrix built from the published double-lined epochs agrees only loosely with the catalogue correlations unpacked column-major (Pearson r = 0.74, 0.35, 0.53, 0.12 for four SB2s) and slightly better than row-major (r = 0.22, 0.33, 0.10, -0.30). Across all 5040 parameter permutations, the documented order ranks 5th, 528th, 63rd and 1003rd, and no permutation fits well (best RMS 0.21-0.51). The likely reasons are that NSS also fits single-lined epochs as equal RV pairs, inflates the errors, and uses covariance_v1_v2; this is an inference.

*Evidence:* RMS(catalogue - Fisher) over the 21 correlations: 0.32/0.25/0.26/0.58 for column-major vs 0.53/0.25/0.33/0.63 for row-major.

*Source:* python -I scripts/check_correlations.py ...; python -I scripts/corr_hypotheses.py ... (data/check_correlations_output.txt, data/corr_hypotheses_output.txt)

*Kind:* measured

### near-circular orbits: catalogue (w, T_p) errors

For near-circular SB2s the catalogue uncertainties of w and T_p describe only the well-measured phase, not the w-T_p degeneracy. For 1605384768664712320 (e = 0.0017 +- 0.0014): catalogue sigma_w = 0.108 deg, sigma_Tp = 0.00103 d and rho(w, Tp) = +0.34; the Fisher matrix from 47 epochs, scaled by reduced chi2 = 3.34, gives 54 deg, 0.60 d and +1.000. The phase quantity T_max = T_p - wP/360 agrees (0.00130 vs 0.00115 d). The catalogue sigma(e sin w) of 0.00046 is about 3 times smaller than the Fisher value of 0.0015. Across the catalogue, 2077 of 6699 SB2s (31%) have e/sigma_e < 2 (2653 have < 3); for them the median sigma_w is 0.85 deg, whereas sigma_e/e implies a median of 52 deg.

*Evidence:* Fisher matrix from the documented non-linear model and the published epoch RVs; catalogue covariance rebuilt with the documented recipe. Population statistics from 6699 SB2 rows.

*Source:* python -I scripts/near_circular_phase.py dl1/x/EPOCH_PARAMETERS_RVS_DOUBLE_DATAMODEL_GAIA.csv data/rows_4sb2.csv 1605384768664712320 (data/near_circular_phase_output.txt); data/sb2_all_flags.csv

*Kind:* measured

### how the catalogue errors are scaled

The catalogue errors are already rescaled. For 1605384768664712320, catalogue sigma for gamma, P, K1, K2 and e is 1.66-1.93 times the unit-weight Fisher sigma; the published RV errors give reduced chi2 = 3.1-3.3 about the catalogue orbit, i.e. a factor of about 1.76. The other eccentric SB2s show factors of about 3.4-4.1. Documented: errors of P, e, w and T_p are "revised by a multiplicative factor that would yield a zero goodness of fit", and NSS inflates the input RV errors by (0.146 x astrometric excess noise in mas) added in quadrature.

*Evidence:* Ratios of catalogue to Fisher sigma (data/check_correlations_output.txt); chi2/(2N) = 3.09, 3.78 and 10.19 at J2017.5 for three good SB2s.

*Source:* Datamodel 25.10.12 (period_error etc.); Section 11.6.3; scripts/check_correlations.py, scripts/near_circular_phase.py

*Kind:* measured

### is_reordered in rvs_epoch_parameters_double

radial_velocity_primary/secondary are published in the original per-transit order of the RVS pipeline. To get the NSS-consistent primary, the user must swap primary and secondary (with their errors and per-component fields) where is_reordered = true. Without the swap, the RMS about the catalogue orbit is 84, 49, 56 and 59 km/s for four SB2s; with it, 0.73, 0.82, 2.0 and 28 km/s (the last includes 2 NULL rows). After the swap, no further epoch prefers the opposite assignment in 7 systems. For 1605384768664712320, exactly the 17 epochs flagged is_reordered = true prefer the swap.

*Evidence:* Datamodel: "This flag indicates whether the primary and secondary radial velocities ... have been swapped for a given transit." The wording does not say whether the published values were swapped; the data show they were not.

*Source:* https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_spectroscopy/ssec_dm_rvs_epoch_parameters_double.html (is_reordered); per-epoch tests run inline in the transcript and with scripts/verify_tperi.py

*Kind:* measured

### rows with NULL is_reordered in confirmed SB2s

Transits with is_reordered = NULL do occur in NSS-confirmed SB2s (2 of 25, 4 of 68, 3 of 59 and 1 of 34 rows in four sources). The documentation describes NULL only for unconfirmed SB2s. Of 10 such rows, 6 match the orbit within 1.0-3.4 km/s with free assignment and 4 are off by 12-145 km/s.

*Evidence:* Per-row residuals of the NULL rows against the catalogue orbit at J2017.5.

*Source:* inline Python in the transcript on dl2/x and dl3/x CSVs; data/verify_tperi_results.csv

*Kind:* measured

### single-lined transits in the NSS SB2 fit

The NSS SB2 fit includes single-lined transits as pairs with RV1 = RV2. For example, 3398869648691924864 has rv_n_good_obs = 31 but only 25 double-lined rows, and 4638088148766107904 has 31 against 24.

*Evidence:* Section 11.6.3: single-lined velocities "are internally converted to a double-lined shaped radial velocities with a pair of two equal radial velocities"; the NSS also rejects pairs with an orthogonal-regression filter.

*Source:* https://gea.esac.esa.int/archive/documentation/GDR4/Data_analysis/chap_cu4nss/sec_cu4nss_spectroSB2/ssec_cu4nss_spectroSB2_cleaning.html; data/rows_4sb2.csv

*Kind:* documented

### flags

flags is a 64-bit mask; the bit table is in datamodel 25.10.12. Bits 0-2 are astrometric (LARGE_GOF, LARGE_ECCENTRICITY, LARGE_ANGLE), 8-30 spectroscopic, 32 eclipsing (no covariance) and 48-59 combination. Bits observed: SB2 has 22 SOLUTION_OUTSIDE_E_LOGP_ENVELOP (168), 48 COMBINED_SOLUTION_EXIST (82), 49 COMBINATION_REJECTED_BAD_F2 (790), 53 ECLIPSING_SPECTRO_TRIED (361), 54 ASTRO_SPECTRO_TRIED (802) and 55 COMBINATION_FAILED (1081). AstroSpectroSB2 has 10 (15), 52 (15), 56 (7), 57 (14) and 59 TIMEOUT_OCCURRED (209), although 57 and 59 are documented only for EclipsingSpectro combinations. EclipsingSpectroSB2 has 51 DUPLICATE_PERIOD_USED (163). None of the 82 SB2 rows with bit 48 has a published combined row in nss_two_body_orbit or nss_multiple_orbits.

*Evidence:* GROUP BY solution_type, flags, decoded locally.

*Source:* Datamodel 25.10.12 (flags); data/flags_sb2.csv; data/sb2_bit48_others.csv

*Kind:* measured

### rv_used

rv_used matters only for astrometric orbits: bit 0 = an RV was available, bit 1 = it was used for the perspective-acceleration (mu_r) correction. It is NULL for all SB2 and EclipsingSpectroSB2 rows and 0 for all 1156 AstroSpectroSB2 rows, so it carries no information for an SB2 prior.

*Evidence:* Datamodel: "Reports whether any radial velocity was available and used for astrometric orbits". TAP GROUP BY rv_used.

*Source:* Datamodel 25.10.12 (rv_used); data/rvused_sb2.csv

*Kind:* documented

### counts with has_epoch_rvs and rv_assumed_sb2

Every SB2-family solution has has_epoch_rvs = 3 and rv_assumed_sb2 = true: SB2 6699, SB2ScanAngleK1 98, SB2ScanAngleK12 5, AstroSpectroSB2 1156, EclipsingSpectroSB2 429 (main table, 8387 rows), plus 26 AstroSpectroSB2 in nss_two_body_orbit_supp. That makes 8394 distinct sources, since 19 supp rows duplicate main-table SB2 sources. all_source_rvs has 31,222 sources with rv_assumed_sb2 = true, so these orbits cover 27%.

*Evidence:* LEFT OUTER JOIN of all_source_flags and all_source_rvs by source_id, grouped by solution_type, has_epoch_rvs and rv_assumed_sb2 (async TAP).

*Source:* data/join_sb2_flags_main.csv, data/join_sb2_flags_supp.csv, data/n_assumed_sb2.csv

*Kind:* measured

### several solutions per source

A source can have several rows in nss_two_body_orbit, so joins must filter by solution_type. SB2 sources also have Orbital (718), OrbitalAlternative (614), OrbitalPoorlyConstrained (70), EclipsingBinary (125) and VIMO (1) rows. AstroSpectroSB2 sources have OrbitalAlternative (590). EclipsingSpectroSB2 sources have Orbital (38), OrbitalAlternative (12), OrbitalPoorlyConstrained (4) and VIMO (1). No source has two SB2-family rows in the main table.

*Evidence:* Datamodel N.B.: "a source may receive independent astrometric, spectroscopic or photometric orbits, so a query using a given source_id may return several solutions". Self-join on source_id.

*Source:* Datamodel 25.10.12 introduction; data/multi_solutions_main.csv

*Kind:* measured

### how DR4 marks the preferred solution

nss_two_body_orbit has no 'preferred' column. Preference is visible only in gaia_source: radial_velocity_origin and astrometry_origin name the adopted table, and radial_velocity equals the SB2-family center_of_mass_velocity. 48 AstroSpectroSB2 sources have NULL radial_velocity_origin, with astrometry_origin = nss_multiple_orbits. Known issue: the 1108 AstroSpectroSB2 sources have no parallax or proper motion in gaia_source.

*Evidence:* Datamodel of gaia_source (radial_velocity_origin, astrometry_origin). Measured mean |radial_velocity - gamma| = 4e-7 km/s. DR4 known-issues page.

*Source:* data/gs_origin_main.csv; https://www.cosmos.esa.int/web/gaia/dr4-known-issues

*Kind:* measured

### supplementary table nss_two_body_orbit_supp

nss_two_body_orbit_supp has the same structure as the main table and contains no SB2 or EclipsingSpectroSB2 rows, only 26 AstroSpectroSB2 (and AstroSpectroSB1). 19 of the 26 coexist with a main-table SB2 row for the same source; this explains Table 11.1's SB2 count of 6680 against 6699 in TAP. For those 19, gaia_source.radial_velocity equals the main SB2 gamma, which differs from the supp gamma by 0.13-1.0 km/s. The documentation says the supplementary astrometric results supersede the main tables.

*Evidence:* Section 11.1.3.4: "Astrometric results in these supplementary tables supersede those in the main tables." Table 11.1: SB2 6680; AstroSpectroSB2 1182 'accounting for both original and supplementary tables'.

*Source:* https://gea.esac.esa.int/archive/documentation/GDR4/Data_analysis/chap_cu4nss/sec_cu4nss_intro/ssec_cu4nss_intro_preprocessing.html; .../ssec_cu4nss_intro_sourcepertype.html; data/supp_astrosb2.csv, data/gs_origin_supp.csv, data/multi_solutions_supp_vs_main.csv

*Kind:* measured

### EclipsingSpectroSBx known issues

ESA lists 686 EclipsingSpectroSBx solutions whose components must be swapped and 560 that should have been excluded. Among the 429 EclipsingSpectroSB2 rows, 104 are on the swap list (all of them have q > 1; only 10 of the other 325 do) and 24 are on the reject list. For the two swap-listed systems tested, the catalogue K1 and w belong to the epoch-table secondary after the is_reordered swap, and J2017.5 then fits at 5.1 and 1.3 km/s RMS.

*Evidence:* Known-issues page: "686 published solutions in 'nss_two_body_orbit' require the primary and secondary components to be swapped"; "560 solutions ... should have been excluded". The lists esbxtoSwap.csv and esbxtoReject.csv were downloaded.

*Source:* https://www.cosmos.esa.int/web/gaia/dr4-known-issues; ki/NSSEclipsingSpectroSBxComponentSwap/.../esbxtoSwap.csv; ki/NSSEclipsingSpectroSBxExcludedSrcs/.../esbxtoReject.csv; data/verify_swaplisted_output.txt

*Kind:* measured

### documentation inconsistency: rv_assumed_sb2

The rv_assumed_sb2 description, in both gaia_source and rvs_epoch_parameters_double, lists the confirmed SB2 types as SB2ScanAngleK1, SB2ScanAngleK12, AstroSpectroSB2 and EclipsingSpectroSB2, leaving out plain 'SB2', which is the largest group (6699 rows, all with rv_assumed_sb2 = true).

*Evidence:* Text quoted from the datamodel pages; join counts.

*Source:* gaia_source and rvs_epoch_parameters_double datamodel pages; data/join_sb2_flags_main.csv

*Kind:* documented

### TCB versus TDB at the reference epoch

J2017.5 is a TCB epoch and obs_time_rv is BJD in TCB. At this epoch TCB - TDB is about 19.8 s (2.3e-4 d). This matters only where sigma_Tp is below about 1e-3 d; for 1605384768664712320 (sigma_Tp = 0.001 d) it is 0.2 sigma.

*Evidence:* L_B x (JD - 2443144.5) x 86400 s = 1.5505e-8 x 14792 x 86400 = 19.8 s (computed, not documented).

*Source:* standard IAU 2006 definition; computed

*Kind:* inferred

## Design implications

- Absolute periastron time: T_peri(BJD_TCB) = 2457936.875 + t_periastron, which is t_periastron + 2739.375 on the obs_time_rv scale. Eclipse times use the same offset. Hard-code J2017.5 as the DR4 reference epoch (not DR3's J2016.0), or read gaia_source.ref_epoch and treat it as Julian years in TCB.
- When building the orbit prior, map w directly to the primary's argument of periastron (RV1 = gamma + K1[cos(v+w) + e cos w]) and take it modulo 360, because eclipsing types store (-180, 180]. Do not add 180 degrees.
- Component order: SB2 rows already have the more massive star as primary (K1 <= K2), which matches albireo's rule of declaring components in decreasing-mass order. For SB2ScanAngleK1, AstroSpectroSB2 and EclipsingSpectroSB2 (q > 1 in 114 rows), sort by K, or swap (K1, K2, w + 180, q -> 1/q) when K1 > K2.
- EclipsingSpectroSB2: compute K2 = K1/mass_ratio and propagate sigma_K2 from K1, q and their correlation. period_error is NULL, so supply a period width, for example from vari_eclipsing_binary or a fixed small value. Apply ESA's component-swap list (104 EclipsingSpectroSB2 rows) and exclude or flag the reject list (24 rows). Do not treat the eclipse times as independent constraints: they are computed from (P, e, w, T_p).
- Circular EclipsingSpectroSB2 rows (402 of 429) store e = 0, w = 0 and NULL errors, with T_p equal to the epoch of maximum primary RV (eclipse_time_primary - P/4), not the eclipse time as the documentation says. Use T_p directly with w = 0.
- Covariance: rebuild it from correlations, packed as the upper triangle in column-major order, in the per-type parameter order given in the findings (SB2: gamma, P, K1, K2, e, w, T_p). The vector length must be M(M-1)/2; drop NaN rows and columns for unfitted parameters. Keep a unit test against row 1605384768664712320.
- Do not use the catalogue (w, T_p) block as a prior when e/sigma_e < 3 (2653 of 6699 SB2s). Instead put the prior on P, T_max = T_p - wP/360 (catalogue sigma is reliable: 0.0013 vs Fisher 0.0012 d) and (e cos w, e sin w), or (sqrt(e) cos w, sqrt(e) sin w), with an isotropic width of about sigma_e. Otherwise the prior will pin w to within 0.1 degree when the data allow about 50 degrees.
- The catalogue errors are already rescaled (about 1.7-4 times the published-RV Fisher values), and the published epoch RVs scatter about the catalogue orbit with reduced chi2 of about 3-10. If albireo refits the Gaia epoch RVs, it should fit a jitter term rather than trust the per-epoch errors.
- Epoch-RV reader for EPOCH_PARAMETERS_RVS_DOUBLE: swap radial_velocity_primary/secondary, their errors, vbroad, template parameters and validity flags wherever is_reordered = true. Rows with is_reordered NULL are unassigned: assign them by the orbit or drop them, and report how many. Keep only rows with both validity flags true.
- Archive client: query both gaiadr4.nss_two_body_orbit and gaiadr4.nss_two_body_orbit_supp with solution_type IN ('SB2','SB2ScanAngleK1','SB2ScanAngleK12','AstroSpectroSB2','EclipsingSpectroSB2'). Never select by source_id alone, because SB2 sources also carry Orbital and EclipsingBinary rows. For the 19 sources with both a main SB2 row and a supp AstroSpectroSB2 row, choose one explicitly, record which, and expose the choice to the user. Note that gaia_source.radial_velocity follows the main SB2 row.
- Selection for the DR4 SB2 benchmark: all 8394 SB2-family sources have has_epoch_rvs = 3 and rv_assumed_sb2 = true, so has_epoch_rvs needs no extra filter. A useful quality flag is eclipse/scan-angle provenance plus flags bit 22 (outside the e-logP envelope, 168 SB2 rows).
- albireo's simulator and time conventions should store times as BJD_TCB, or document the 19.8 s TCB-TDB offset when combining Gaia epochs with ground-based BJD_TDB spectra.

## Open questions

- Why do the catalogue correlations (for eccentric orbits too) agree only loosely with a Fisher matrix from the published epoch RVs? Plausible causes are the single-lined pseudo-pairs, error inflation, covariance_v1_v2 and a truncated pseudo-inverse, but DPAC does not document how it builds the covariance. A DPAC contact or the Gosset et al. (2025) appendix might settle whether the near-circular (w, T_p) errors come from a pseudo-inverse.
- Should the supp AstroSpectroSB2 solution supersede the main SB2 for the 19 overlapping sources? The documentation says only that astrometric results supersede; gaia_source keeps the main SB2 gamma.
- What do NULL is_reordered rows mean inside NSS-confirmed SB2s (6 of 10 fit the orbit, 4 are outliers)? Are they the transits rejected by the NSS orthogonal filter or 3-sigma clipping?
- What does flags bit 48 (COMBINED_SOLUTION_EXIST) mean on 82 SB2 rows that have no published combined row? Why do bits 57 and 59, documented for EclipsingSpectro combinations, appear on 14 and 209 AstroSpectroSB2 rows?
- For the 686 swap-listed EclipsingSpectroSBx solutions, should temperatures, fill factors, g_luminosity_ratio and eclipse times also be swapped, or only the RV labelling? I tested only the RV side, on two systems.
- Is eclipse_time_primary meant to be the conjunction time even at low inclination, where the true mid-eclipse can shift for eccentric orbits? The catalogue values equal the conjunction times to machine precision.
- I did not check SB2SB1, SB2TrendSB1 (nss_multiple_orbits) or TrendSB2 (nss_non_linear_spectro) for time conventions or has_epoch_rvs. They probably use the same J2017.5 convention, but this is not verified.

## Artifacts

Scratch files of the run; they are not kept in the repository.

- <scratch>/research\taskB_nss\scripts\tap.py
- <scratch>/research\taskB_nss\scripts\html2txt.py
- <scratch>/research\taskB_nss\scripts\verify_tperi.py
- <scratch>/research\taskB_nss\scripts\verify_tperi_combined.py
- <scratch>/research\taskB_nss\scripts\verify_swaplisted.py
- <scratch>/research\taskB_nss\scripts\check_correlations.py
- <scratch>/research\taskB_nss\scripts\corr_hypotheses.py
- <scratch>/research\taskB_nss\scripts\near_circular_phase.py
- <scratch>/research\taskB_nss\scripts\eclipse_times_check.py
- <scratch>/research\taskB_nss\data\cols_nss_desc.csv
- <scratch>/research\taskB_nss\data\counts_spectro_main.csv
- <scratch>/research\taskB_nss\data\counts_spectro_supp.csv
- <scratch>/research\taskB_nss\data\join_sb2_flags_main.csv
- <scratch>/research\taskB_nss\data\join_sb2_flags_supp.csv
- <scratch>/research\taskB_nss\data\multi_solutions_main.csv
- <scratch>/research\taskB_nss\data\multi_solutions_supp_vs_main.csv
- <scratch>/research\taskB_nss\data\gs_origin_main.csv
- <scratch>/research\taskB_nss\data\gs_origin_supp.csv
- <scratch>/research\taskB_nss\data\supp_astrosb2.csv
- <scratch>/research\taskB_nss\data\circ_omega.csv
- <scratch>/research\taskB_nss\data\ecl_vs_tp.csv
- <scratch>/research\taskB_nss\data\k1k2_order.csv
- <scratch>/research\taskB_nss\data\k1gtk2.csv
- <scratch>/research\taskB_nss\data\q_gt1.csv
- <scratch>/research\taskB_nss\data\omega_range.csv
- <scratch>/research\taskB_nss\data\flags_sb2.csv
- <scratch>/research\taskB_nss\data\rvused_sb2.csv
- <scratch>/research\taskB_nss\data\sb2_all_flags.csv
- <scratch>/research\taskB_nss\data\ref_epoch_distinct.csv
- <scratch>/research\taskB_nss\data\n_assumed_sb2.csv
- <scratch>/research\taskB_nss\data\rows_4sb2.csv
- <scratch>/research\taskB_nss\data\rows_ecl_astro.csv
- <scratch>/research\taskB_nss\data\rows_swap.csv
- <scratch>/research\taskB_nss\data\row_1605384768664712320.csv
- <scratch>/research\taskB_nss\data\verify_tperi_results.csv
- <scratch>/research\taskB_nss\data\verify_tperi_combined_output.txt
- <scratch>/research\taskB_nss\data\verify_tperi_swaplisted_output.txt
- <scratch>/research\taskB_nss\data\verify_swaplisted_output.txt
- <scratch>/research\taskB_nss\data\check_correlations_output.txt
- <scratch>/research\taskB_nss\data\corr_hypotheses_output.txt
- <scratch>/research\taskB_nss\data\near_circular_phase_output.txt
- <scratch>/research\taskB_nss\data\eclipse_times_check_output.txt
- <scratch>/research\taskB_nss\dl1\x\EPOCH_PARAMETERS_RVS_DOUBLE_DATAMODEL_GAIA.csv
- <scratch>/research\taskB_nss\dl2\x\EPOCH_PARAMETERS_RVS_DOUBLE_DATAMODEL_GAIA.csv
- <scratch>/research\taskB_nss\dl3\x\EPOCH_PARAMETERS_RVS_DOUBLE_DATAMODEL_GAIA.csv
- <scratch>/research\taskB_nss\ki\NSSEclipsingSpectroSBxComponentSwap\gaia-dr4-known-issue-NSSEclipsingSpectroSBxComponentSwap\esbxtoSwap.csv
- <scratch>/research\taskB_nss\ki\NSSEclipsingSpectroSBxExcludedSrcs\gaia-dr4-known-issue-NSSEclipsingSpectroSBxExcludedSrcs\esbxtoReject.csv
- <scratch>/research\taskB_nss\docs\nss_tbo_compact.txt
- <scratch>/research\taskB_nss\docs\Data_analysis__chap_cu4nss__sec_cu4nss_spectroSB2__ssec_cu4nss_spectroSB2_model.txt
- <scratch>/research\taskB_nss\docs\gaia_source.txt
- <scratch>/research\taskB_nss\docs\dr4_known_issues.txt
