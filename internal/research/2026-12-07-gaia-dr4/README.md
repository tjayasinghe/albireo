# Gaia DR4 epoch spectra: research of 2026-12-07

Gaia DR4 was released on 2026-12-02. Seven Opus agents read the DR4 documentation and the
RVS papers, probed the archive, and measured the conventions of the released products on
real sources, as input to `albireo.gaia_dr4` (`internal/design.md` D77). Each report below
is an agent's return value, filed as written; scratch paths are replaced by `<scratch>/`
and the scratch files are not kept.

| Report | Contents |
|---|---|
| [A_data_model.md](A_data_model.md) | The released `rvs_epoch_spectrum` and `rvs_epoch_parameters_double` columns, the DataLink service (50 identifiers per anonymous request), the wavelength grid, the error construction, `is_reordered` (106 of 106 transits) |
| [B_nss_conventions.md](B_nss_conventions.md) | `t_periastron` from J2017.5 (TCB), verified on ten systems; the K1 < K2 convention and its exceptions; EclipsingSpectroSB2 rows publish `mass_ratio` and no K2; ESA's component-swap and exclusion lists |
| [C_papers.md](C_papers.md) | The DR4 RVS papers on arXiv and what each states about the epoch products |
| [D_tooling.md](D_tooling.md) | astroquery and other tools as of the release; the DR4 known issues that bear on RVS work |
| [E1_census.md](E1_census.md) | 36 bright sources: products present, normalisation methods, null `is_reordered` flags, double-lined fractions |
| [E2_frame_lsf.md](E2_frame_lsf.md) | Vacuum and barycentric, measured on 492 transits of seven single stars; the field-of-view-dependent LSF and its velocity offset |
| [E3_noise.md](E3_noise.md) | The published `flux_error` against the measured noise of six constant stars; the lag-one correlation; the AR(1) model closest to the measured covariance |

## Results used by the module

- Spectra: vacuum, barycentric, `846.0 + 0.025 i` nm; `normalisation_method` 3 for every
  spectrum measured, including double-lined transits, although the documentation says 0.
- Noise: variance 0.716-0.739 of the published one (0.666 predicted by the interpolation of
  squared errors), lag-one correlation 0.23-0.29, lags two to five below 0.06; AR(1)
  `phi = 0.24` with the errors scaled by 0.85 gives formal variances within 10% of the
  measured ones for line amplitudes and velocities, and the diagonal model with the scale
  0.67-0.77 of them.
- `is_reordered`: true means the two components must still be exchanged to follow the NSS
  orbit; null on every transit of an unconfirmed source and on a few transits of some
  confirmed ones.
- NSS: `t_periastron` from J2017.5 (TCB); the primary is the more massive (K1 < K2) except
  in 19 SB2ScanAngleK1, 68 AstroSpectroSB2 and 114 EclipsingSpectroSB2 rows; eclipsing rows
  give K2 as `K1 / mass_ratio` and publish no period error.

## Results recorded but not acted on

- The DR4 LSFs (`combined_lsf_fov_1`, `_fov_2`, `_both_fov`) have a core FWHM of 2.15-2.19
  samples and wings carrying 16.5% of the area beyond ±3 samples; their centroids differ by
  0.31 samples between the fields of view. One symmetric LSF leaves a velocity offset of
  FoV2 - FoV1 = +0.25 ± 0.01 km/s over the full band (+0.9 km/s in weak lines, -0.3 km/s in
  the Ca II windows), which the per-FoV kernels remove. albireo's LSF is Gaussian, and the
  module declares one width for all transits.
- `rv_systematic_corr`: whether it is applied in the epoch spectra is unresolved (at most
  0.28 km/s on the stars measured).
- `nss_two_body_orbit_supp` holds 26 AstroSpectroSB2 solutions of bright sources that the
  module does not query.
