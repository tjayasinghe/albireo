# The DR4 RVS papers

Agent report from the research workflow of 2026-12-07 (Opus).

## Summary

Seven of the DR4 RVS papers are on arXiv:
- Blomme (2612.04042, epoch spectra and RVs);
- Sartoretti (2612.05093, RVS processing);
- Seabroke (2612.06128, deblending);
- Damerdji (2612.07386, SB1);
- Bashi (2612.02782, LIA);
- Lobel (2612.02866, time-series statistics);
- Frémat (2612.06096, emission-line stars; not read).

The double-lined RV / SB2 paper (Damerdji et al. 2026b), Katz's RV validation paper and Seabroke's mean-spectra paper are marked "Expected 2027" and are not on arXiv. The SB2 pipeline is documented only in DR4 documentation Sect. 11.6.

Epoch spectra:
- They are the average of up to three CCD spectra, each normalised by its own median for most stars. Each CCD spectrum is linearly interpolated, fluxes and variances alike, onto 846 + 0.025 i nm (vacuum, i = 0..960). The wavelength grid has already been shifted to the barycentre and by the magnitude- and time-dependent rv_systematic_corr, so neither should be applied again.
- After combination each epoch is divided by its median. On the measured data this is also true for double-lined transits: all 48 spectra of an SB2 have normalisation_method = 3, although the datamodel says double-lined spectra get code 0 and are not normalised.

No source documents noise correlation between neighbouring samples. I modelled it from the documented interpolation and then measured it on 126 epoch spectra of two RV-constant G_RVS ≈ 9.5 stars:
- the lag-1 correlation is 0.21–0.22 measured (0.25–0.27 modelled); lags 2–5 are 0 to within ±0.01;
- the true scatter is 0.82–0.85 of the published flux_error (modelled 0.81).
This also shows the error formula applied is sqrt(Σσ²)/n (Sartoretti), not the RMS that Blomme A.4 describes.

LSF:
- The published global LSF is tabulated in native AL samples (0.0245 nm ≈ 8.55 km/s), oversampled ×8, not on the 0.025 nm grid. It differs by field of view (FoV), which can be decoded from transit_id.
- Its core FWHM is 2.15–2.19 samples (R ≈ 16,000, against the nominal 11,500), but its wings are broad: the rms width is about 3.1–3.2 samples. The per-FoV centroids differ by 0.31 samples (about 2.6 km/s).

Double-lined detection and the SB2 orbits:
- Double-lined detection runs only at G_RVS^ext ≤ 12 (Blomme says < 11). It is a global fit with one template pair and one vbroad per component, and per-transit V1, V2 and flux ratio α.
- α is not published anywhere. In the NSS orbit tables no light-ratio column is populated except the G-band ones of eclipsing solutions.

Counts (TAP, measured):
- rv_assumed_sb2 = true for 31,222 sources;
- 37,643 sources have at least one double-lined transit;
- 8,387 distinct sources have an SB2-type solution in nss_two_body_orbit (about 27% of the assumed SB2s, matching "about/less than one third").

Ordering conventions:
- NSS SB2 orbits take the more massive star as primary (K1 ≤ K2). The per-transit is_reordered maps the unordered RVS V1/V2 onto those labels, and is null when unconfirmed.
- t_periastron is relative to J2017.5 = JD 2457936.875 (TCB). The phase is therefore obs_time_rv − 2739.375 d − t_periastron, which I verified to 0.7 km/s rms on a real SB2.
- EclipsingSpectroSB2 rows have K2 = NULL, take the G-brighter star as primary, and 686 of them need a swap (known issue).

RV zero point:
- The zero-point correction is a per-FoV, per-CCD-row polynomial in G_RVS, applied as a wavelength shift. It leaves offsets at the level of individual stars; the quoted epoch accuracy is < 50 m/s.
- The double-lined RV errors receive none of the A + B(G_RVS) calibration given to single-lined errors.

## Findings

### papers

DR4 RVS papers on arXiv (id, first author, title): 2612.04042 R. Blomme, 'Gaia Data Release 4: Epoch Radial Velocity Spectrometer spectra and radial velocities'; 2612.05093 P. Sartoretti, 'Gaia Data Release 4. Derivation and publication of the RVS data products'; 2612.06128 G. M. Seabroke, 'Gaia Data Release 4: Deblending the RVS spectra' (on arXiv although the ESA papers page shows only a Sharepoint link); 2612.07386 Y. Damerdji, 'Gaia DR4: Single-lined spectroscopic binaries and multiple systems'; 2612.02782 D. Bashi, '...Spectroscopic characterisation of astrometric binaries via a line integral analysis of Gaia RVS spectra'; 2612.02866 A. Lobel, '...Statistical parameters for radial velocity, line broadening, and RVS magnitude time series'; 2612.06096 Y. Frémat, '...Processing of emission-line stars by the RVS and Apsis pipelines' (not read); 2612.06191 Gaia Collaboration/A. Brown, 'Content and Properties'; 2612.03650 Gaia Collaboration/C. Babusiaux, 'Mass-luminosity relation'.

*Evidence:* PDFs downloaded from arxiv.org and converted to text; titles and authors taken from page 1 of each.

*Source:* https://arxiv.org/abs/2612.04042 (and the other ids); https://www.cosmos.esa.int/web/gaia/dr4-papers; local copies in research\taskC\pdfs

*Kind:* documented

### papers

Not on arXiv as of 2026-12-07, listed as 'Expected 2027' on the DR4 papers page: Damerdji et al. 2026b, the paper on measuring and validating RVs of double-lined RVS spectra and the related SB2 orbits; Katz, properties and validation of the radial velocities; Seabroke, mean RVS spectra; the validation of the line-broadening parameters; Snaith, ML identification of RV outliers. The SB2 pipeline is documented instead in DR4 documentation Sect. 11.6 (Damerdji & Gosset).

*Evidence:* ESA DR4 papers page rows (saved as dr4_papers_rows.txt); arXiv API searches by title and author returned nothing.

*Source:* https://www.cosmos.esa.int/web/gaia/dr4-papers; research\taskC\txt\dr4_papers_rows.txt

*Kind:* documented

### epoch spectrum: grid and frame

Epoch spectra are on a fixed uniform grid of 961 elements from 846 to 870 nm in 0.025 nm steps, i.e. 846.0 + 0.025 i nm for i = 0..960, with vacuum wavelengths. The barycentric correction is applied to the wavelength grid, computed for the source position (residual about 1 cm/s; a FoV-centre correction would have left up to 200 m/s). rad_vel_bary_corr is positive for a redshift.

*Evidence:* Sartoretti Sect. 5.2 states the 961-element, 0.025 nm grid; Sect. 2 states that all wavelengths are in vacuum; Sect. 5.1 steps 10-16 describe the barycentric shift; DR4 doc 25.18 gives the sign.

*Source:* arXiv:2612.05093 Sects. 2, 5.1, 5.2; DR4 documentation 25.18.1-25.18.3

*Kind:* documented

### epoch spectrum: zero-point shift already applied

Besides the barycentric shift, the wavelength grid of each transit is also shifted by rv_systematic_corr (a CTI-, time- and magnitude-dependent zero-point correction, positive for a blueshift). Published epoch spectra, CCFs and epoch RVs all have this correction already applied, so the spectra are not in a purely barycentric frame and a reader must not apply it again. Measured range on one SB2: -0.008 to +0.108 km/s.

*Evidence:* Doc 6.4.9 says the epoch RVs, CCFs and spectra are provided with these corrections already applied; doc 25.18.1 gives the sign convention (positive = blueshift); Sartoretti Sect. 5.1 step 16 applies the shift in STA. The range comes from join_norm_double.py on source 1605384768664712320.

*Source:* DR4 documentation 6.4.9, 25.18.1; arXiv:2612.05093 Sect. 5.1 step 16; research\taskC\scripts\join_norm_double.py

*Kind:* documented

### epoch spectrum: time

obs_time_rv = BJD(TCB) - 2455197.5 d, the mean over the CCDs used. For the same transit, the obs_time_rv in rvs_epoch_spectrum and in rvs_epoch_parameters_double differ by up to 2.4 s.

*Evidence:* Definition from the datamodel; the 2.4 s maximum difference comes from joining 47 transits by transit_id.

*Source:* DR4 documentation 25.18.1-25.18.3; research\taskC\scripts\join_norm_double.py

*Kind:* measured

### time origin of NSS orbits

t_periastron in nss_two_body_orbit (and in rvs_two_body_orbit) is relative to gaia_source.ref_epoch = J2017.5 = JD 2457936.875 (TCB), not to the obs_time_rv origin. The orbital time for an epoch is therefore t = obs_time_rv - 2739.375 d. With this offset and RV1 = γ + K1[cos(ν+ω) + e cos ω], RV2 = γ − K2[cos(ν+ω) + e cos ω], after mapping per-transit labels with is_reordered, the published orbit of SB2 1605384768664712320 (P = 4.007369 d, K1 = 79.19, K2 = 80.18 km/s) fits its 47 double-lined transits to 0.69 / 0.76 km/s rms. Offsets of 2738.5 d and 0 d give rms of about 68 and 119 km/s.

*Evidence:* Doc 25.18.6 states t_periastron is relative to gaia_source.ref_epoch; the SB1 paper Sect. 2.1 describes the internal J2010.0 to J2017.5 conversion; the rms values come from check_orbit_time.py.

*Source:* DR4 documentation 25.18.6; arXiv:2612.07386 Sect. 2.1; research\taskC\scripts\check_orbit_time.py; research\taskC\tap\orbit_1605384768664712320.csv

*Kind:* measured

### normalisation of epoch spectra

Documented codes for the second (post-combination) normalisation: 0 = not normalised, for combined spectra with detected double lines; 3 = divided by the median of the combined spectrum (fluxes and errors); 4 = median negative, not normalised. Codes 1 and 2 are CCD-level methods, and about 10 spectra were mistakenly given code 2. Measured: all 48 epoch spectra of SB2 1605384768664712320, including its 47 double-lined transits, have normalisation_method = 3 and a median of exactly 1. All 126 spectra of two constant stars are also code 3. Double-lined transits therefore cannot be identified from normalisation_method == 0.

*Evidence:* DR4 datamodel 25.18.3: "The combined spectra where double-lines are detected are not normalised." (code 0). Blomme A.4 says the same. Measured by joining the epoch-spectrum and double-lined tables by transit_id.

*Source:* DR4 documentation 25.18.3 (p. 2534); arXiv:2612.04042 App. A.4; research\taskC\scripts\join_norm_double.py; research\taskC\tap\empirical_noise.txt

*Kind:* measured

### epoch spectrum: CCD normalisation

Each CCD spectrum is normalised before combination. For the vast majority (median flux < 30 e-, roughly G_RVS^epoch ≳ 11.7) and for cool TiO stars this is a division by the median; otherwise a pseudo-continuum polynomial, or a template-based normalisation for hot stars. CCD spectra with detected emission lines are not normalised. The ground-measured RVS filter response is removed in FullExtraction.

*Evidence:* Sartoretti Sect. 5.1 steps 14-15; DR4 doc 6.4.5 (filter response), doc Fig. 6.10.

*Source:* arXiv:2612.05093 Sect. 5.1; DR4 documentation 6.4.5

*Kind:* documented

### epoch spectrum: CCD combination

Each CCD spectrum's fluxes and squared uncertainties are linearly interpolated onto the fixed grid. Valid samples are averaged with equal weights; error = sqrt(Σ interpolated σ²)/n_s; NaN if n_s = 0. combined_ccds gives the number of CCDs; index and combined_ccd_in_index are sparse arrays listing only the samples where fewer than combined_ccds CCDs contributed. Blomme A.4 instead calls the error an RMS average, which conflicts with Sartoretti. Measured sparse example: combined_ccds = 3 with index (230..235) and combined_ccd_in_index (2,2,2,2,2,2), an interior masked stretch rather than a border.

*Evidence:* Sartoretti Sect. 5.2 (interpolation, average, error); datamodel 25.18.3 (sparse fields stored only when the count is strictly smaller than combined_ccds); first row of the constant-star CSV.

*Source:* arXiv:2612.05093 Sect. 5.2; arXiv:2612.04042 App. A.4; DR4 documentation 25.18.3; research\taskC\tap\empirical_noise.txt

*Kind:* documented

### epoch spectrum: which error formula is applied

The data are consistent with the Sartoretti error formula sqrt(Σσ²)/n and not with an RMS average: the empirical scatter relative to flux_error is 0.84 for 3-CCD epochs and 0.86-0.87 for 1-2-CCD epochs. An RMS average, sqrt(Σσ²/n), would make 3-CCD errors larger by sqrt(3) and the ratio about 0.47.

*Evidence:* Normalised leave-one-out residuals, split by combined_ccds, for two constant stars (see the noise finding).

*Source:* research\taskC\scripts\empirical_noise.py; research\taskC\tap\empirical_noise.txt

*Kind:* inferred

### epoch spectrum: resolution loss and smoothing

Resampling degrades the resolution by about 4%, found by comparison with ground-based spectra. CCD spectra of sources with G_RVS^ext > 14 that undergo deblending are boxcar-smoothed: Sartoretti specifies 3×3, applied only to the truncated part and flagged by ccd_status bit 10 (isBoxCarDeblended); Blomme describes it as three wavelength bins.

*Evidence:* Blomme Sect. 4.3; Sartoretti Table 1 and Sect. 5.1 step 9.

*Source:* arXiv:2612.04042 Sect. 4.3; arXiv:2612.05093 Table 1, Sect. 5.1 step 9

*Kind:* documented

### epoch spectrum: exclusions, NaN, contamination

A CCD spectrum is removed for more than 300 masked samples (reason 91), more than 40 saturated samples, 100 or more cosmic-ray samples (50), or a deblending failure (29; about 5.7 billion CCD spectra, 70% of the 8 billion removed). NaNs come mainly from the blue edge, because the grid spans all barycentric shifts, and from masks aligned across CCDs. is_contaminated flags a bright neighbour outside the overlap area (ccd_status bit 12, reason 78); it identifies about 87% of contaminated bright transits at a cost of about 6 valid transits flagged per contaminated one. Epoch RV precision of deblended transits is 20-30% worse, with no accuracy offset. The three CCD spectra of a transit can differ slightly in wavelength zero point, range and sampling.

*Evidence:* Sartoretti Sects. 4.5 and 5.1, Table 2; Blomme Sect. 4 and Fig. 15; DR4 doc 6.4.8.3 and Fig. 6.22.

*Source:* arXiv:2612.05093 Sects. 4.5, 5.1, Table 2; arXiv:2612.04042 Fig. 15; DR4 documentation 6.4.8.3

*Kind:* documented

### deblending noise

Deblending uses an SVD pseudo-inverse, masking condition numbers RCN < 0.5. The quoted noise increase is inconsistent within the paper: about 40% in the abstract, about a factor of 2 in Sect. 2.3. Deblended fluxes are correlated across sources through C_I = (V W^-1 U^T) C_S (V W^-1 U^T)^T. 2D (WC0) windows are never deblended.

*Evidence:* Seabroke abstract, Sects. 2.2-2.3.

*Source:* arXiv:2612.06128 abstract, Sect. 2

*Kind:* documented

### noise correlation: documentation

No paper or documentation section makes any statement on the correlation of noise between neighbouring samples of the epoch spectra; only per-sample propagated uncertainties are described.

*Evidence:* Full-text searches of the 2612.04042, 2612.05093 and 2612.06128 texts and of the 88k-line DR4 documentation for correlat*, covariance and neighbouring samples found nothing about the epoch-spectrum sample covariance; the only covariance found is the cross-source deblending one.

*Source:* research\taskC\txt\b04042.txt, s05093.txt, 2612.06128.txt, docu.txt

*Kind:* documented

### noise correlation: model

A Monte Carlo of the documented construction (native sample 0.02453 nm, random sub-sample offset per CCD, linear interpolation of fluxes and variances onto the 0.025 nm grid, average over n CCDs) predicts:
- lag-1 correlation 0.27 (n = 1), 0.251 (n = 2) and 0.249 (n = 3), with 0 at lag ≥ 2;
- true SD / published-style SD averaging 0.81 (range 0.71-1.0);
- variance of a broad sum about 1.50× the diagonal value.

*Evidence:* Exact covariance C = σ² Σ_c W_c W_cᵀ / n² over 40 offset draws per n.

*Source:* research\taskC\scripts\sim_interp_noise.py; output research\taskC\tap\sim_interp_noise.txt

*Kind:* inferred

### noise correlation: measurement

On real epoch spectra of two RV-constant stars (5454563596399334656, G_RVS 9.39, 65 epochs; 3168087659874914304, G_RVS 9.58, 61 epochs; S/N per sample about 21-24; no deblending; none contaminated), normalised leave-one-out residuals with a degree-7 polynomial removed give:
- lag-1 autocorrelation 0.215 and 0.221 on all samples (0.212 / 0.220 near the continuum; 0.213 / 0.219 for 3-CCD epochs; ±0.005);
- lag 2-5 autocorrelations between -0.009 and +0.009;
- SD of the residual relative to the published flux_error 0.847 / 0.848 (robust 0.833 / 0.829).
A perfect model with diagonal published errors therefore gives χ²/dof ≈ 0.72.

*Evidence:* empirical_noise.py run with python -I on the DataLink CSV (DATAMODEL_GAIA). The stars were selected by TAP as constant (p = 0.967, rv std 0.54 km/s).

*Source:* research\taskC\scripts\empirical_noise.py; research\taskC\tap\empirical_noise.txt; data research\taskC\dl_const\x\EPOCH_SPECTRUM_RVS_DATAMODEL_GAIA.csv; selection research\taskC\tap\constant_candidates.csv

*Kind:* measured

### LSF model and calibration

The LSF is modelled as L(u) = H0 + Σ h_n H_n with 8 basis functions:
- LSF-AL is calibrated per 1 h unit and per configuration (12 CCDs × 2 FoVs = 24), trended in time, fitted against ground-based high-resolution spectra of 2210 stars, in a single waveband with no wavelength dependence modelled;
- LSF-AC uses 12 wavebands of 2 nm;
- templates are convolved per CCD, FoV and time, and the FAINT mode uses a combined three-CCD LSF.
The ESA LSF page gives a 0.5 h unit, which is the LSF-AC value, so the page is inconsistent with doc 6.3.4.

*Evidence:* DR4 doc 6.3.4; the ESA DR4 RVS LSF web page.

*Source:* DR4 documentation 6.3.4; https://www.cosmos.esa.int/web/gaia/dr4-radial-velocity-spectrometer-line-spread-functions

*Kind:* documented

### LSF product units and use

The published global LSF-AL (combined_lsf_both_fov, combined_lsf_fov_1, combined_lsf_fov_2) is tabulated in native along-scan samples, not on the 0.025 nm epoch grid. Each sample has an average step of 8.55 km/s, and the table is oversampled ×8 (0.125-sample steps over ±20 samples; the page says ±20 at 0.175 and the documentation ±20.5). The official tutorial:
- selects the FoV as fov = 1 + ((transit_id >> 15) & 3);
- convolves on a log-λ grid and then uses a flux-conserving resampler onto the epoch grid;
- uses the combined LSF for mean spectra;
- cites Palicio et al. 2026 for a significant FoV dependence.

*Evidence:* Tutorial README and notebook at github.com/yfremat/gdr4_rvs_lsf_tutorial (linked from the ESA LSF page); the step was measured on the files by Task A.

*Source:* https://github.com/yfremat/gdr4_rvs_lsf_tutorial (README, rvs_lsf_tutorial.ipynb); research\taskC\web\lsfnb; research\taskA_dr4_datamodel\lsf_summary.txt

*Kind:* documented

### LSF width and centroid

Global LSF core FWHM is 2.19 / 2.16 / 2.15 native samples (FoV1 / both / FoV2), i.e. R ≈ 16,000-16,350 at 860 nm, against the nominal R ≈ 11,500 (about 3 pixels per resolution element). The kernel has broad wings: the rms width is 3.08-3.22 samples (Gaussian-equivalent FWHM 7.3-7.6 samples) and amplitudes go slightly negative. Centroids are +0.177 (FoV1), -0.131 (FoV2) and +0.020 (both) samples; the FoV1-FoV2 difference of 0.31 samples is about 2.6 km/s.

*Evidence:* Task A read the three ASCII LSF files and computed the FWHM, trapezoid area (1.000), rms width and centroid.

*Source:* research\taskA_dr4_datamodel\lsf_summary.txt (Task A script on the ESA LSF zip)

*Kind:* measured

### wavelength calibration accuracy

Wavelength calibration is solved per 30 h calibration unit, per CCD and FoV, and trended within 26 trending epochs. The zero point is fixed by RV standard stars, and DR4 solves the three CCDs of a transit simultaneously with a common RV to reduce inter-detector bias. Spectra with an along-scan field-angle error > 200 mas (about 30 km/s; 1 mas ≈ 146 m/s) are removed. No per-transit wavelength-calibration accuracy is quoted anywhere. The NSS pipeline inflates RV errors as σ² + (0.146 km/s/mas × astrometric excess noise)² to account for wavelength zero-point fluctuations.

*Evidence:* DR4 doc 6.3.3; doc 11.6.3; SB1 paper Sect. 2.1.

*Source:* DR4 documentation 6.3.3, 11.6.3; arXiv:2612.07386 Sect. 2.1

*Kind:* documented

### RV zero point

The epoch RV zero point is corrected in two stages:
- time-dependent medians;
- a 7-degree polynomial in G_RVS per FoV and CCD row, limited to G_RVS 3.5-13, applied as a wavelength shift (rv_systematic_corr).
The documentation says this does not remove the magnitude-dependent offset of individual stars. Epoch RV accuracy is < 50 m/s over most of the range against Soubiran et al. 2018 and APOGEE DR17. No DR3-style user-side correction is published, and no colour dependence is quantified in the available papers; the validation paper by Katz is expected in 2027.

*Evidence:* DR4 doc 6.4.8.6 and 6.4.9; Blomme Sect. 6.3.

*Source:* DR4 documentation 6.4.8.6; arXiv:2612.04042 Sect. 6.3

*Kind:* documented

### RV uncertainties and hot stars

Single-lined epoch RV errors are calibrated as A + B(G_RVS), with A = 0.02 and B a polynomial given in doc eq. 6.10. This calibration is not applied to the double-lined table. The source-level error is sqrt((f σ_raw)² + 0.112²) km/s. RVs are flagged for hot stars: template Teff > 14,500 K at G_RVS ≤ 12, and > 8,500 K at fainter magnitudes.

*Evidence:* DR4 doc eq. 6.10; Blomme App. B.3; Sartoretti eq. 8 and Table 1.

*Source:* DR4 documentation 6.4; arXiv:2612.04042 App. B.3; arXiv:2612.05093 eq. 8, Table 1

*Kind:* documented

### double-lined detection and measurement

TodCor is run only at G_RVS^ext ≤ 12, for transits without emission lines; Blomme App. B.4 says G_RVS < 11, a discrepancy. The measurement is a global multi-epoch fit:
- free per transit: V1, V2 and flux ratio α;
- common to all transits: one template pair from a 28-template grid (component Teff within 30% of each other) and one vbroad per component;
- method: a 2D CCF on normalised CCD spectra, then Levenberg-Marquardt on the non-normalised CCD spectra with S(λ) = P(λ) × T_comp(V1, V2, α, vb1, vb2) + b.
The single-lined model is rejected by an F-test plus an empirical envelope (TodCorHeavy, 99.9%). Sources with more than 10 double-lined transits become SB2 candidates (rv_assumed_sb2); the datamodel says at least 10. RR Lyrae can be spuriously flagged.

*Evidence:* Sartoretti Sect. 6.1.1 and Table 1; Blomme App. B.4; DR4 doc 6.4.

*Source:* arXiv:2612.05093 Sect. 6.1.1, Table 1; arXiv:2612.04042 App. B.4

*Kind:* documented

### double-lined table content

The flux ratio α fitted per transit is not published. rvs_epoch_parameters_double has V1 and V2 with errors, covariance_v1_v2, radial_velocity_single (TodCorLight), template Teff per component, vbroad per component, grvs_flux, rv_systematic_corr, rad_vel_bary_corr, expected_sig_to_noise, validity flags and is_reordered. There are no invalidation reasons for double-lined data. On SB2 1605384768664712320:
- template pair 5500/5500 and vbroad 16.03/15.60 km/s, identical at every transit;
- median σ1 ≈ σ2 ≈ 0.376 km/s;
- V1-V2 correlation median 0.066 (range 0.018-0.59).

*Evidence:* Column lists from the datamodel and TAP; values from join_norm_double.py.

*Source:* DR4 documentation 25.18.1; research\taskC\tap\sb2_cols.csv; research\taskC\scripts\join_norm_double.py

*Kind:* measured

### double-lined table size

The double-lined table holds 787,312 epochs for 37,643 sources, of which 777,354 epochs for 37,542 sources are valid. TAP: 37,643 sources have fraction_double_lined > 0, of which 36,679 have 0 < fdl < 1 and 964 have fdl = 1.

*Evidence:* Blomme Table 1; TAP COUNT queries on gaiadr4.all_source_rvs.

*Source:* arXiv:2612.04042 Table 1; research\taskC\tap\n_fdl_mixed.csv, n_fdl_one.csv

*Kind:* measured

### rv_assumed_sb2 count

31,222 sources have rv_assumed_sb2 = true. Another 6,421 sources have at least one double-lined transit but rv_assumed_sb2 = false.

*Evidence:* TAP: SELECT COUNT(*) FROM gaiadr4.all_source_rvs WHERE rv_assumed_sb2 = 'true', plus a split on fraction_double_lined > 0.

*Source:* research\taskC\tap\count_assumed_sb2.csv, n_assumed_total.csv, sb2_vs_assumed.csv

*Kind:* measured

### component ordering

The RVS pipeline applies no ordering to V1 and V2. is_reordered is set per transit from the confirmed NSS orbit and is null when the orbit is not confirmed. The NSS SB2 convention takes the more massive star as primary, with K1 ≤ K2 after swapping. Measured on SB2 1605384768664712320: 17 transits reordered and 30 not.

*Evidence:* Sartoretti Sect. 6.1.1; DR4 doc 11.6; join_norm_double.py counts.

*Source:* arXiv:2612.05093 Sect. 6.1.1; DR4 documentation 11.6, 25.18.1; research\taskC\scripts\join_norm_double.py

*Kind:* documented

### SB2 orbit fitting

SB2 orbits:
- Inputs: at least 10 double-lined RV pairs. Single-lined RVs enter as equal pairs, and errors are inflated by the astrometric excess noise term.
- Pre-filtering: an orthogonal filter on RV2 versus RV1 with 5×MAD rejection and label swaps.
- Period search: Stetson periodogram of |RV1 − RV2|, with a 5% false-alarm probability threshold.
- Fit: χ² on |ΔRV| by separable Levenberg-Marquardt from 64 starts, then γ, K1 and K2 by least squares, swapped so that K1 ≤ K2; a Lucy-Sweeney test for e = 0; covariance rescaled to gof = 0.
- Acceptance filters (doc Table 11.21): significance ≥ 5, gap ≤ 0.4, bootstrap ≥ 0.5, |γ| < 600 km/s, K1 < 350 km/s, gof ≤ 50.

*Evidence:* DR4 documentation Sect. 11.6 (Damerdji & Gosset), including Table 11.21.

*Source:* DR4 documentation 11.6, Table 11.21

*Kind:* documented

### SB2 validation and confirmed fraction

Fraction confirmed: 'less than one third' of the SB2 candidates (Sartoretti) and 'about one third' (datamodel). Measured: 8,387 distinct sources with an SB2-type solution in nss_two_body_orbit (SB2 6,699; AstroSpectroSB2 1,156; EclipsingSpectroSB2 429; SB2ScanAngleK1 98; SB2ScanAngleK12 5), all with rv_assumed_sb2 = true, i.e. 26.9% of 31,222. Another 26 AstroSpectroSB2 are in the supplementary table, plus 12 TrendSB2, 240 SB2SB1 and 58 SB2TrendSB1 in the multiple-system tables, for about 8,723 (27.9%) in all. Validation against SBX (250 objects):
- period recovered for 93.2%;
- γ within ±5 km/s for 91.6%;
- K1 recovery about 90% and K2 about 93%;
- mass ratio good for q < 2, biased above 2.5;
- WISE comparison 90.1%; APOGEE γ about 100%.
The MLR paper finds unmodelled template-mismatch systematics in SB2 solutions and K uncertainties underestimated even after inflation.

*Evidence:* TAP GROUP BY nss_solution_type; DR4 doc 11.6 validation subsection; Babusiaux et al. MLR paper.

*Source:* research\taskC\tap\nss_types.csv, sb2_distinct.csv, supp_types.csv, multi_types.csv; DR4 documentation 11.6; arXiv:2612.03650; arXiv:2612.05093 Sect. 6.1.1

*Kind:* measured

### light ratio

No RVS-band light or flux ratio is published anywhere. g_luminosity_ratio (G band, L2/L1 ≤ 1, primary = the brighter star in G) and mass_ratio are populated only for Eclipsing* solutions; for pure SB2 solutions both are NULL. nss_masses gives G-band flux ratios.

*Evidence:* TAP column-population counts per solution type; datamodel definitions.

*Source:* research\taskC\tap\sb2_cols.csv; DR4 documentation 25 (nss_two_body_orbit, nss_masses)

*Kind:* measured

### EclipsingSpectroSB2 conventions

EclipsingSpectroSB2 rows have K1, γ, temperature_primary, eclipse times, mass_ratio and g_luminosity_ratio, but K2 is NULL. The primary is the brighter star in G, not the more massive. Known issues (published 2 Dec 2026):
- 686 EclipsingSpectroSBx solutions need a component swap;
- 560 should have been excluded;
- the non_single_star flag misses the 429 EclipsingSpectroSB2.
The MLR paper states that an extra global swap is needed to reproduce their SB2 part.

*Evidence:* TAP column-population query; the DR4 known-issues page; Babusiaux et al.

*Source:* research\taskC\tap\sb2_cols.csv; https://www.cosmos.esa.int/web/gaia/dr4-known-issues; arXiv:2612.03650

*Kind:* measured

### source-level flags

has_epoch_rvs (short) grades epoch-spectrum availability: 0 = none, 1 = G_RVS > 14, 2 = 12-14, 3 = G_RVS ≤ 12. has_epoch_rv (boolean) is wrongly true for 296,460,293 sources, although epoch RVs exist only for about 40 million sources with G_RVS < 14; the known-issues page recommends external_apparent_grvs < 14 instead. Epoch spectra are published for 296,037,326 sources, about 83% of all epoch spectra have S/N < 1, and 312,247,580 sources entered the pipeline.

*Evidence:* Blomme Sect. 3.1 bullet on all_source_flags; TAP tap_schema shows has_epoch_rvs is a short and has_epoch_rv a boolean; known-issues page; Sartoretti Sects. 4.5 and 9.

*Source:* arXiv:2612.04042 Sect. 3.1; research\taskC\tap\flags_cols.csv; https://www.cosmos.esa.int/web/gaia/dr4-known-issues; arXiv:2612.05093 Sect. 9

*Kind:* documented

### DataLink

There are two data structures: DATAMODEL_GAIA (formerly RAW) and DATAMODEL_STANDARD (formerly INDIVIDUAL). Guidance for samples larger than 5000 sources is on the Archive help pages. Measured: one DATAMODEL_GAIA CSV request for 2 sources (126 epoch spectra; 2.89 MB CSV, 1.03 MB zip) took 212 s. The CSV holds flux and flux_error as parenthesised strings of 961 values, with NaN at masked samples.

*Evidence:* Doc 23.1.2 paragraph on DataLink; wall-clock time measured with curl and time.

*Source:* DR4 documentation 23.1.2; https://gea.esac.esa.int/data-server/data (RETRIEVAL_TYPE=EPOCH_SPECTRUM_RVS, RELEASE=Gaia DR4)

*Kind:* measured

### known issues relevant to SB2 work

Further known issues: supplementary nss_*_supp tables hold solutions for bright sources; ref_flux_g, g_rank and rp_rank in nss_two_body_orbit are always null; rvs_two_body_orbit (the LIA table) is itself subject to a known issue.

*Evidence:* ESA COSMOS DR4 known-issues page; DR4 doc 25.18.6 note.

*Source:* https://www.cosmos.esa.int/web/gaia/dr4-known-issues; research\taskC\txt\known_issues.txt; DR4 documentation 25.18.6

*Kind:* documented

## Design implications

- Wavelength grid: build it as 846.0 + 0.025 i nm (i = 0..960) in vacuum, and treat it as barycentric plus rv_systematic_corr. Neither the barycentric correction nor rv_systematic_corr should be applied again. A truly barycentric scale needs the per-transit rv_systematic_corr undone, positive being a blueshift.
- Double-lined transits: identify them by joining rvs_epoch_parameters_double on transit_id. normalisation_method == 0 does not work: the measured double-lined spectra carry code 3 with a median of 1. The second normalisation is a single scale factor, so treat all epochs alike: continuum, then median-normalised.
- Noise model: declare a correlated noise model, not a diagonal one.
- Lag-1 correlation ≈ 0.22, zero beyond; per-sample SD ≈ 0.84 × flux_error.
- In a Fourier-domain likelihood the noise power is ∝ 1 + 2ρ1 cos(2π k/N), so modes near Nyquist are about 0.56× as noisy as white noise of the same variance.
- With diagonal published errors a perfect fit gives χ²/dof ≈ 0.72. For broad features the summed published variance is about right (≈1.02×).
- Either fit a noise scale by ML-II or hard-code the measured values, and re-measure per star when possible (the leave-one-out residual method in empirical_noise.py is cheap).
- LSF: declare it per transit from the published global LSF-AL, selecting the FoV with fov = 1 + ((transit_id >> 15) & 3). Convert native samples to velocity at 8.55 km/s per sample (0.125-sample table step), convolve in log-λ, then flux-conservingly resample to the 0.025 nm grid.
- Do not use a Gaussian at R = 11,500: the core is R ≈ 16,000 but the wings are broad (rms width ≈ 3.2 samples).
- The per-FoV kernels have centroids differing by 0.31 samples (about 2.6 km/s). Recentre them, or confirm the calibration convention, before using them, or the components pick up FoV-dependent velocity offsets.
- No wavelength or time dependence is published for users, and the ≈4% resolution loss from resampling is extra.
- Velocity inputs: rvs_epoch_parameters_double gives V1, V2, σ and covariance_v1_v2.
- They are raw TodCor outputs with no A + B error calibration and with template-mismatch systematics, so use them as starting values with inflated or ML-II-scaled errors.
- Map labels with is_reordered before comparing with NSS. NSS takes the more massive star as primary (K1 ≤ K2); EclipsingSpectroSB2 takes the G-brighter star as primary, has K2 NULL, and 686 of its solutions need a swap.
- Time: obs_time_rv + 2455197.5 = BJD(TCB). For NSS orbit predictions use t = obs_time_rv − 2739.375 d relative to t_periastron. RV1 = γ + K1[cos(ν+ω) + e cos ω] and RV2 = γ − K2[...] reproduce the published SB2 to 0.7 km/s rms.
- Light ratio: nothing in the RVS band is published (α is fitted but withheld), so albireo must fit the light ratio itself. The only priors are g_luminosity_ratio for eclipsing systems (G band, which needs a band conversion) and the G-band flux ratios in nss_masses.
- Target selection:
- rv_assumed_sb2 = true gives 31,222 sources; fraction_double_lined > 0 gives 37,643; 8,387 have an SB2-type NSS orbit.
- Restrict to has_epoch_rvs = 3 (G_RVS ≤ 12), the only regime where TodCor ran.
- Use external_apparent_grvs < 14, not has_epoch_rv, to find sources with epoch RVs.
- Per-transit quality handling:
- Drop or down-weight transits with is_contaminated = true or deblended_ccds > 0: deblended RV precision is 20-30% worse, and deblended flux noise is correlated with the neighbour and possibly boxcar-smoothed above G_RVS 14.
- Mask NaNs, which concentrate at the blue edge and at aligned CCD masks.
- The sparse index and combined_ccd_in_index arrays mark samples built from fewer CCDs, where flux_error is larger and the lag-1 correlation slightly different.
- Continuum: CCD spectra are normalised separately, mostly by a median, before averaging, so the continuum shape differs between transits. A low-order per-epoch continuum nuisance is required, which is inferred and not separately measured.
- DataLink batching: fetching many SB2s is slow (212 s for 2 sources). Batch IDs, keep at most 2 concurrent requests, use DATAMODEL_GAIA (one row per transit with array strings), and cache the results locally.

## Open questions

- Normalisation code for double-lined spectra: the datamodel and Blomme App. A.4 say code 0 (not normalised), but the measured SB2 has code 3 on all 47 double-lined transits. Is that general, or limited to some double-lined spectra (for example those with an NSS orbit)? Checking several SB2s with fdl = 1 would settle it.
- Epoch-error formula: Sartoretti Sect. 5.2 gives sqrt(Σσ²)/n, Blomme App. A.4 an RMS average. The measured scatter ratio (0.84) supports Sartoretti, but this rests on two stars only.
- Noise correlation was measured only on two non-deblended G_RVS ≈ 9.5 stars, mostly with 3 CCDs. Faint stars (median-normalised at G_RVS ≳ 11.7), boxcar-smoothed deblended transits (G_RVS > 14) and samples with fewer CCDs are untested. The model predicts the lag-1 value is nearly independent of n_ccd.
- LSF centroid convention: do the per-FoV LSF centroid offsets (+0.18 / −0.13 samples) correspond to shifts already absorbed by the wavelength calibration? Recentring the kernels versus using them as published changes the derived velocities by about ±1.3 km/s. The source is Palicio et al. 2026, which was not located.
- No per-transit wavelength-calibration accuracy is quoted. The only proxy is the NSS inflation 0.146 km/s per mas of astrometric excess noise.
- The magnitude and colour dependence of the zero point for double-lined RVs, the validation of double-lined RVs, and the SB2 paper itself (Damerdji et al. 2026b; Katz validation paper) are expected in 2027 and not yet available.
- Detection limit for TodCor: G_RVS^ext ≤ 12 (Sartoretti, Table 1) versus < 11 (Blomme App. B.4). The SB2-candidate threshold also differs: 'more than 10' versus 'at least 10' double-lined transits.
- Seabroke's deblending noise increase is internally inconsistent: about 40% in the abstract, about ×2 in Sect. 2.3.
- Global LSF grid: the ESA page says ±20 samples at 0.175, the documentation ±20.5 at 0.125, and the files are ±20 at 0.125. The LSF-AL calibration unit is 1 h in doc 6.3.4 and 0.5 h on the page.
- Frémat et al. (2612.06096, emission-line stars) was not read; its treatment of emission-line transits in SB2s is unknown.

## Artifacts

Scratch files of the run; they are not kept in the repository.

- <scratch>/research\taskC\scripts\empirical_noise.py
- <scratch>/research\taskC\tap\empirical_noise.txt
- <scratch>/research\taskC\scripts\sim_interp_noise.py
- <scratch>/research\taskC\tap\sim_interp_noise.txt
- <scratch>/research\taskC\scripts\join_norm_double.py
- <scratch>/research\taskC\scripts\check_orbit_time.py
- <scratch>/research\taskC\dl_const\x\EPOCH_SPECTRUM_RVS_DATAMODEL_GAIA.csv
- <scratch>/research\taskC\tap\constant_candidates.csv
- <scratch>/research\taskC\tap\count_assumed_sb2.csv
- <scratch>/research\taskC\tap\n_assumed_total.csv
- <scratch>/research\taskC\tap\n_fdl_mixed.csv
- <scratch>/research\taskC\tap\n_fdl_one.csv
- <scratch>/research\taskC\tap\sb2_vs_assumed.csv
- <scratch>/research\taskC\tap\nss_types.csv
- <scratch>/research\taskC\tap\supp_types.csv
- <scratch>/research\taskC\tap\multi_types.csv
- <scratch>/research\taskC\tap\nonlin_types.csv
- <scratch>/research\taskC\tap\sb2_distinct.csv
- <scratch>/research\taskC\tap\sb2_cols.csv
- <scratch>/research\taskC\tap\all_source_rvs_cols.csv
- <scratch>/research\taskC\tap\flags_cols.csv
- <scratch>/research\taskC\tap\orbit_1605384768664712320.csv
- <scratch>/research\taskC\txt\b04042.txt
- <scratch>/research\taskC\txt\s05093.txt
- <scratch>/research\taskC\txt\2612.06128.txt
- <scratch>/research\taskC\txt\docu.txt
- <scratch>/research\taskC\txt\known_issues.txt
- <scratch>/research\taskC\txt\dr4_papers_rows.txt
- <scratch>/research\taskC\web\lsfnb\rvs_lsf_tutorial.ipynb
- <scratch>/research\taskC\pdfs
- <scratch>/research\taskA_dr4_datamodel\lsf_summary.txt
