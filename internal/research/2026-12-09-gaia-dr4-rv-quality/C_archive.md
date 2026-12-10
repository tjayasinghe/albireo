# Gaia DR4 archive: radial-velocity tables, counts, limits and the bulk repository

Condensed from the archive probe of 2026-12-09 (Opus agent, anonymous TAP) and from the
main session's inspection of the bulk repository. Counts are exact full-table TAP counts
unless marked.

## Source-level tables

- `gaiadr4.all_source_rvs`: 312,247,580 rows, 101 columns, one row per source, invalid
  values included. `radial_velocity_single` is filled for about 250 million sources, so
  `radial_velocity_single_is_valid` must always be applied (84,672,577 valid).
- `rv_single_method_used`: 0 no velocity; 1 median of the epoch velocities (G_RVS <= 11;
  3.06 million valid); 2 combined epoch correlation functions (11 < G_RVS <= 14 and
  fainter; 81.6 million); 5 copied from `radial_velocity_scan_angle` (5.8 thousand).
- Variability statistics exist for 37.9 million valid sources (`rv_chisq_pvalue`,
  `rv_amplitude_robust`, `rv_std_dev_robust`, `rv_mean_of_errors_robust`);
  `rv_renormalised_gof` for 7.48 million (5.5 <= G_RVS^ext <= 12 and template
  Teff < 14,500 K only). There is no median-epoch-error column.
- `rv_atm_param_origin`: 000 default, 111 GSP-Phot (35.9 M), 222 ground-based (3.0 M),
  333 DetermineAP, 444 GSP-Spec (3.7 M), 550 ESP-HS, 600 ESP-UCD, 777 Andrae et al. 2023
  (26.2 M), 888 corrected and invalid.
- `gaiadr4.gaia_source.radial_velocity`: 84,325,724 non-null; about 0.97 million come from
  orbit or variability tables (`radial_velocity_origin`), so it is not always the RVS mean.
- `non_single_star` is in `all_source_flags`, not in `gaia_source`.
- `has_epoch_rv` and `has_epoch_rvs > 0` are inflated (296 million against 40.6 million
  sources with epoch velocities). `has_epoch_rvs` = 3 for 7,762,923 sources
  (G_RVS^ext <= 12), 2 for 32,794,958 (12 to 14), 1 for fainter sources.

## Valid velocities per magnitude (FLOOR of `external_apparent_grvs`)

| bin | valid in all_source_rvs | mean error (km/s) |
|---|---|---|
| 4 | 3,917 | 0.34 |
| 5 | 13,019 | 0.58 |
| 6 | 39,281 | 0.76 |
| 7 | 110,087 | 0.66 |
| 8 | 296,544 | 0.77 |
| 9 | 754,506 | 0.92 |
| 10 | 1,843,127 | 1.23 |
| 11 | 4,434,912 | 0.89 |
| 12 | 9,749,471 | 1.59 |
| 13 | 20,711,590 | 3.49 |
| 14 | 34,363,655 | 6.58 |
| 15 | 12,350,909 | 11.39 |

Transits per source with a valid velocity at G_RVS^ext < 12: 10th, 50th and 90th
percentiles 15, 32 and 53.

## Epoch table (`rvs_epoch_parameters_single`)

- Not served by TAP: DataLink (`EPOCH_PARAMETERS_RVS_SINGLE`) or the bulk repository.
- `rv_invalid_reason` bits: 1 hot star (Teff > 14,500 K at G_RVS <= 12, > 8500 K fainter);
  3 emission lines; 6 error > 1000 km/s; 8 contaminated by a bright neighbour; 9 outlier
  probability (the bulk of the invalid epochs); 10 scan-angle signal; 11 no velocity (the
  only bit set at G_RVS^ext > 14); 12 `rv_std_dev` >= 577 km/s; 13 template mismatch;
  14 two methods differ by > 200 km/s; 15 duplicated transit; 16 one transit only;
  17 no atmospheric parameters; 62 TodCorLight transits of `rv_assumed_sb2` stars.
- Only bits 3, 8, 15 and 62 exclude a transit from the source velocity. A transit with
  `rv_validity_flag` false for another reason was still used.
- `radial_velocity_status` bits: 0-8 RvDir, RvFou, RvMdM used, valid, ambiguous; 55
  reblended; 56 deblended; 57 crowded-field; 58 always set.
- `rv_outlier_probability` is filled only at G_RVS > 11 and 3700-6500 K.

## Anonymous TAP limits

- Results are truncated silently at 50,000 rows, synchronous and asynchronous.
- Execution time is capped at 60 s in both modes.
- `TAP_UPLOAD` works anonymously; a join of 20,000 uploaded identifiers takes 27 s.
- ADQL of this server rejects `CASE WHEN` and `GROUP BY FLOOR(x)`; booleans compare
  as `= 'true'`.

## DR3 to DR4 identifiers

Of 1000 DR3 sources with velocities, 962 keep their `source_id` in DR4 and 38 have a new
one; `gaiadr4.dr3_neighbourhood` with `probable_match = 'true'` is the join. The archive
hosts no APOGEE or GALAH table; RAVE DR5/DR6, Gaia-ESO (no Gaia identifier) and LAMOST DR9
are in schema `external`.

## DataLink on 2026-12-09

Every DataLink data request between 17:02 and 17:21 UTC was reset after 10.7 s or timed
out; the links endpoint answered twice, after 40 s and 128 s. One request of the main
session (3 sources) had succeeded minutes earlier at 66 s per source for the spectra. ESA
had announced maintenance for that day until 17:00 UTC. The study does not use DataLink.

## Bulk repository (main session)

- `https://cdn.gea.esac.esa.int/Gaia/gdr4/` holds every table as VOParquet, partitioned
  by region, and answers HTTP range requests (CDN, 34 MB/s measured).
- A region name is the base HEALPix pixel (0-9, A, B) followed by one base-4 digit per
  level; `source_id >> 35` is the level-12 nested index. There are 1788 regions.
- `Golden_sample/RvsEpochSpectrumGoldenSample`: epoch spectra of all sources with
  G_RVS < 14; 9.0 TB in 30,735 files of about 300 MB; three row groups per file, each of
  about 19,800 transits (about 470 sources, 130 MB), ordered by `source_id`. The full
  product (to G_RVS 16) is 58 TB and is served on request only.
- `Spectroscopy/RvsEpochParametersSingle`: 323 GB in 2160 files; row groups of 2.7
  million transits, 130 MB.
- `All-source/AllSourceRvs` and `GaiaSourceWithRv`: one file of 25 to 30 MB per region.
- `flux` and `flux_error` are lists of 961 samples; `index` and `combined_ccd_in_index`
  are the sparse per-sample CCD counts, null in some rows.
