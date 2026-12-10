# Ground-based radial-velocity references for the Gaia DR4 quality study

Condensed from the reference-catalogue research of 2026-12-09 (Opus agent). Items the agent
could not verify are marked.

## Independence from the Gaia DR4 scale

The DR4 zero point is not independent of two of the references. Blomme et al. 2026
(arXiv:2612.04042, Sect. 6.3) compare DR4 with the best Soubiran et al. (2018) standards,
extended with APOGEE DR17 for stars fainter than magnitude 8.5. The magnitude-dependent
correction `rv_systematic_corr` was fitted to literature velocities of a preliminary run
(sample not named in the text read). The DR4 uncertainty scaling was calibrated on
APOGEE DR17 (Sartoretti et al. 2026, arXiv:2612.05093, Sect. 6.2.1). Catalogues independent
of DR4: GALAH, Gaia-ESO, CARMENES, Nidever et al. 2002, HARPS, cluster means.

## Catalogues

| Catalogue | Content | Precision, zero point | Constancy information |
|---|---|---|---|
| Soubiran et al. 2018 (J/A+A/616/A7) | 4813 stars, V 5.8-11.3; G 2206, K 1219, F 846, M 336, A 28, B 3; 239 of class III | SOPHIE scale; median uncertainty 15 m/s; minus Nidever 2002 +26 m/s; M dwarfs about 0.4 km/s between masks | N, Tbase, s_RV; inclusion: >= 2 observations >= 30 d apart, sigma < 0.3 km/s; Flag CAL1 (DR2 and DR3 calibrator), CAL2, CAL3, VAL |
| APOGEE DR17 (III/286; Data Lab `sdss_dr17.apogee2_allstar`) | 279,007 stars with NVISITS >= 3 and VSCATTER <= 0.2 km/s; 258,076 after the Katz et al. 2023 quality cuts (181,617 giants, 76,459 dwarfs; 159 with template Teff > 7000 K) | median VERR 0.035, median VSCATTER 0.074 km/s | NVISITS, VSCATTER |
| GALAH DR4 (J/other/PASA/42.51) | 663,075 stars with flag_sp = 0; G 9.9-14.5 | median error 0.23 km/s; minus Gaia DR3 +0.15 km/s; minus APOGEE -0.09 km/s | one row per star, no scatter |
| Survey of Surveys (J/A+A/659/A95) | 11 million stars; Gaia DR2 scale shifted to the standards | zero point 0.16-0.31 km/s | spread between surveys |
| CARMENES (Lafarga et al. 2020, J/A+A/636/A36) | 323 M dwarfs | RVabs has the gravitational redshift removed, so RVccf is the column comparable with Gaia; velocities in m/s | sigmaRVccf |
| Tarricq et al. 2021 (J/A+A/647/A19) | 1382 cluster mean velocities | 0.03 (Pleiades) to 0.48 km/s (IC 2391) | - |
| Hunt & Reffert 2023 (J/A+A/673/A114) | members of 14 nearby clusters, 15,209 rows, Gaia DR3 identifiers | - | - |

Soubiran identifiers: 4605 standards have a DR4 candidate, 4538 keep the same identifier,
4287 have `probable_match` true. APOGEE and GALAH: 97% of DR3 identifiers are unchanged in
DR4.

No dedicated field catalogue of B and A star velocities was verified; cluster means stand
in for it. Hunt members of class B or A at G < 13.5: NGC 6475 42, NGC 2516 39, alpha Per 25,
Pleiades 20, IC 2602 18, Praesepe 11. Tarricq means: Hyades 37.97 +- 0.16, Pleiades
5.88 +- 0.03, Praesepe 34.94 +- 0.08, M67 34.18 +- 0.14, NGC 2516 24.24 +- 0.07,
IC 2602 17.60 +- 0.12 km/s.

## Differences between velocity scales

- Gravitational redshift: 0.636 km/s x (M/R) in solar units; about 0.6-0.7 km/s for
  dwarfs from K to A, 1 km/s for B dwarfs, 0.08 km/s for a clump giant, 0.01 km/s for an
  M giant (illustrative values, agent's own masses and radii).
- Convective shift in the RVS range: below 0.1 km/s for late K, 0.3 km/s or more for early
  F dwarfs (Allende Prieto et al. 2013); 3D minus 1D between -0.235 and +0.361 km/s
  (Chiavassa et al. 2018).
- Gaia DR3 velocities are not corrected for either (Katz et al. 2023); the DR4 treatment
  was not found stated. Soubiran velocities are not corrected; the SOPHIE G2 mask is built
  from the solar spectrum, which removes the solar shifts for solar-type stars. A velocity
  from synthetic templates (as measured here with BOSZ) therefore differs from both scales
  by a quantity that depends on spectral type.
- Published offsets: Gaia DR3 magnitude trend (0.02755 G^2 - 0.55863 G + 2.81129 km/s for
  G_RVS >= 11, cooler than 8500 K); DR3 hot stars 7.98 - 1.135 G_RVS km/s; Gaia DR2 minus
  surveys: APOGEE DR16 +0.04, GALAH DR2 +0.49, Gaia-ESO DR3 +0.22, RAVE DR6 +0.32,
  LAMOST DR5 +4.97 km/s.

## Not verified

The Marchal et al. 2025 technical note with the DR4 standards selection; the Katz et al.
DR4 validation paper (not on arXiv); the treatment of gravitational redshift in APOGEE DR17
and GALAH DR4; whether the Tarricq member velocities are ground-based only; cluster
internal dispersions and perspective effects.

## Files

`<scratchpad>/research/D_reference/data/` on 2026-12-09; the four used by the study are
copied to `.cache/gaia_dr4_rv_quality/reference/`:
`soubiran2018_rvstd_dr3_dr4.csv`, `apogee_dr17_rvconst_nvis3_vscat0p2.csv`,
`hunt2023_members_nearby_clusters.csv`, `tarricq2021_cluster_mean_rvs.csv`.
VizieR tables were taken from the CfA mirror (`vizier.cfa.harvard.edu/viz-bin/asu-tsv`)
because the CDS services timed out.
