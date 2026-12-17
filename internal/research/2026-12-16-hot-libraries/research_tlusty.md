# Non-LTE hot-star spectrum grids: TLUSTY OSTAR2002, BSTAR2006 and NLTE-OBGRID

Research note, 2026-12-16. Scope: the TLUSTY grids of OB-star model atmospheres and synthetic spectra, namely OSTAR2002 (Lanz & Hubeny 2003, ApJS 146, 417), BSTAR2006 (Lanz & Hubeny 2007, ApJS 169, 83) and every later TLUSTY OB-star release found. The only later release found is NLTE-OBGRID (Bohlin, Krick, Gordon & Hubeny 2022, AJ 164, 10; MAST High Level Science Product, DOI 10.17909/bsbk-pj11), a SYNSPEC re-synthesis with TLUSTY 208 on the published OSTAR2002 and BSTAR2006 atmospheric structures. Target use: non-LTE label grids for albireo between 15,000 and 50,000 K, and the 10,000 to 16,000 K gap above the packaged BOSZ grids.

## Method and status convention

Facts were taken from the arXiv versions of the three papers (astro-ph/0210157v1, astro-ph/0611891v1, arXiv:2205.08322v1), from the TLUSTY web pages as captured by the Internet Archive on 2020-12-29 (the live site is offline, Sect. 1), from the MAST HLSP page and README, from HTTP HEAD responses, and from files downloaded into `C:\Users\thari\Documents\temp\claude\s\390178048846\scratchpad\tlusty_sample` (one new directory per download, read with `python -I`). Volume downloaded: about 25 MB, consisting of the first 6 MiB of `BGvispec_v2.tar`, the first 4 MiB of `Gvispec.tar` and the first 2 MiB of `Gflux.tar` (HTTP Range requests against the archived copies), the 22 model-summary tarballs of both grids (5.3 MB), one NLTE-OBGRID model in FITS and ASCII (1.1 MB), three papers (4.1 MB), the TLUSTY User's Guide III (1.3 MB) and HTML pages. Complete tar members were extracted from the truncated downloads by reading the 512-byte tar headers.

Status labels:

- **VERIFIED**: read in the primary source (paper, web page, page source, file header, server response) or measured from a downloaded file.
- **LIKELY**: inferred from verified facts, or read through an intermediate summary of the primary source.
- **UNVERIFIED**: not established, or stated by a source that could not be checked.

Air-vacuum test: each spectrum was divided by its continuum file, and the wavelength of the flux minimum of a hydrogen line was located by a parabola through the three lowest points. Reference rest wavelengths (air / vacuum, A): H-beta 4861.33 / 4862.68, H-alpha 6562.80 / 6564.61, Pa 16 8502.48 / 8504.82, Pa 15 8545.38 / 8547.73, Pa 14 8598.39 / 8600.75, Pa 13 8665.02 / 8667.40. Where a conversion was needed, the Morton (2000) refractive index formula was inverted by iteration.

## 1. State of the primary distribution site

| Item | Finding | Status |
|---|---|---|
| `https://tlusty.oca.eu/` | HTTP 403; every grid page and `Tlusty2002/database/` path returns 404 (probed 2026-12-17 02:16 UTC) | VERIFIED |
| `http://tlusty.oca.eu/` | 301 to `https://carmen.oca.eu/`, which returns 403 (root) or 404 (TLUSTY paths) | VERIFIED |
| `nova.astro.umd.edu` (URL printed in BSTAR2006, Sect. 4.1 and 6) | 301 to `http://tlusty.oca.eu/` | VERIFIED |
| `tlusty.gsfc.nasa.gov` (URL printed in OSTAR2002, abstract and Sect. 5.1) | host name does not resolve | VERIFIED |
| Site history | Internet Archive: pages under `https://tlusty.oca.eu/tlusty/Tlusty2002/` returned 200 on 2025-09-01 and 2026-01-27; on 2026-05-15 `http://tlusty.oca.eu/tlusty/index.html` redirected to `https://www-n.oca.eu/agat2016/tlusty/index.html`, which now returns 404 | VERIFIED |
| Archived copy of the data | The Internet Archive holds every grid tarball under `http://tlusty.oca.eu/Tlusty2002/database/` from a crawl on 2020-12-29 (61 spectral and SED tarballs, plus models, departure coefficients, model summaries and Cloudy files); playback supports byte ranges (`accept-ranges: bytes`) and reports the original `Content-Length` and a server `Last-Modified` of 2015-09 | VERIFIED |
| Whether the move is temporary | No announcement found | UNVERIFIED |

Consequence: in December 2026 the original OSTAR2002 and BSTAR2006 spectra are obtainable only from the Internet Archive capture or from the authors. The MAST product of Sect. 4 is the only TLUSTY OB grid currently served by a maintained archive.

## 2. OSTAR2002

### 2.1 Grid parameters

| Property | Value | Source | Status |
|---|---|---|---|
| Teff | 27,500 to 55,000 K, step 2,500 K (12 values) | paper, abstract and Sect. 5 | VERIFIED |
| log g | 3.00 to 4.75, step 0.25 (8 values) | paper, abstract and Sect. 5 | VERIFIED |
| Lower log g limit | 3.00 at 27,500 and 30,000 K; 3.25 at 32,500 and 35,000 K; 3.50 at 37,500 and 40,000 K; 3.75 at 42,500 to 47,500 K; 4.00 at 50,000 to 55,000 K; upper limit 4.75 throughout; no gaps | counted from the ten `*modsum.tar` archives | VERIFIED |
| Origin of the lower limit | approximate Eddington limit from NLTE H-He models; the true limit lies 0.1 to 0.2 dex below the grid edge | paper, Sect. 5 | VERIFIED |
| Metallicity (Z/Z_sun) | 2 (C), 1 (G), 1/2 (L), 1/5 (S), 1/10 (T), 1/30 (V), 1/50 (W), 1/100 (X), 1/1000 (Y), 0 (Z) | paper, Table 2 | VERIFIED |
| Solar reference | Grevesse & Sauval (1998); all metals scaled | paper, Sect. 5 | VERIFIED |
| Helium | He/H = 0.1 by number | paper, Sect. 5 | VERIFIED |
| Microturbulence | 10 km/s for every model, included in the turbulent pressure | paper, Sect. 5; `v10` in every file name | VERIFIED |
| Number of models | paper: 680, "68 model atmospheres" per composition (Sect. 5); archive: 69 per composition, 690 in total | paper; model-summary tarballs | VERIFIED (discrepancy) |
| Codes | TLUSTY 198 (BSTAR2006 paper, Sect. 2); SYNSPEC 45 (OSTAR2002, Sect. 5.1) | papers | VERIFIED |

### 2.2 Distributed spectra

| Product | Range | Content | Status |
|---|---|---|---|
| `*.vis.7` / `*.vis.17` | 3000 to 7500 A | detailed spectrum / continuum, two-column ASCII: wavelength (A), Eddington flux H_lambda (erg s-1 cm-2 A-1) | VERIFIED (paper Sect. 5.1; archived page OS02-VIspec.html; measured) |
| `*.uv.7` / `*.uv.17` | 900 to 2000 A | as above; 9 compositions (no metal-free set) | VERIFIED (paper; OS02-UVspec.html) |
| `*.hhe.7` / `*.hhe.17` | optical only | metal-free models (the Z set) | VERIFIED in paper Sect. 5.1; member names inside `Zvispec.tar` UNVERIFIED |
| `*.flux` (SED) | 4.5 nm to 300 um | frequency (Hz), Eddington flux H_nu (erg s-1 cm-2 Hz-1), irregular frequency sampling, 180,000 to 200,000 points | VERIFIED (OS02-SED.html; measured) |

Measurements on `G27500g350v10.vis.7.gz` (Teff 27,500 K, log g 3.50, solar):

- 199,087 points from 3000.0000 to 7500.0000 A, monotonic; step 0.0008 to 0.0356 A, median 0.0218 A. The step scales with wavelength: median lambda/dlambda 213,000 (about 1.4 km/s per point), with additional points inserted near continuum edges (VERIFIED).
- The continuum file `.vis.17` has 1703 points over the same range (VERIFIED).
- Optical blue 3800 to 5000 A: covered, 59,963 points, median step 0.0199 A (VERIFIED).
- Gaia RVS band 8350 to 8850 A: not covered by any detailed spectrum (VERIFIED: range ends at 7500 A). Only the SED covers it: `G27500g300v10.flux` has 109 irregularly spaced frequencies between 8350 and 8850 A, clustered (median spacing 0.24 A) and leaving most of the band unsampled, so it is not a usable line spectrum (VERIFIED).
- Wavelength medium: air. H-alpha minimum at 6562.813 A, H-beta at 4861.328 A (VERIFIED, measured). This matches the SYNSPEC convention that line wavelengths at and above 2000 A are on the standard-air scale, described in Hubeny et al. (2021), Sect. 3.1.1 and 3.2.2, for SYNSPEC 54 (LIKELY: read through a summary of the ar5iv rendering of that guide).
- Broadening: intrinsic spectra; neither rotation nor instrumental profile applied. The archived pages direct users to the program ROTIN for rotational and instrumental convolution (VERIFIED).
- SED unit: the integral of column 2 of `G27500g300v10.flux` over frequency equals sigma Teff^4 / (4 pi) to 0.04 per cent, so the column is H_nu per Hz (VERIFIED, measured; 176,840 frequencies, slightly below the 180,000 quoted on the page, 44.9 A to 300 um). The OSTAR2002 paper, Sect. 5.1, prints the unit as erg s-1 cm-2 A-1; this is a misprint (VERIFIED by the measurement).

### 2.3 Files and sizes

Each product is one uncompressed tar per composition, containing one gzip-compressed ASCII file per model and product (for example `G27500g350v10.vis.7.gz`, 1.30 MB, and `G27500g350v10.vis.17.gz`, 15.5 kB; `G27500g300v10.flux.gz`, 1.31 MB). Tar member times are 2002-09-01. Sizes below are the original `Content-Length` reported by the Internet Archive (VERIFIED); the archived pages quote rounded MB values that agree.

| Archive | Bytes | Archive | Bytes |
|---|---|---|---|
| Cvispec.tar | 90,265,600 | Vvispec.tar | 88,227,840 |
| Gvispec.tar | 89,733,120 | Wvispec.tar | 88,115,200 |
| Lvispec.tar | 89,323,520 | Xvispec.tar | 88,002,560 |
| Svispec.tar | 88,842,240 | Yvispec.tar | 87,756,800 |
| Tvispec.tar | 88,565,760 | Zvispec.tar | 87,367,680 |
| Guvspec.tar | 80,097,280 | Gflux.tar | 93,982,720 |
| Gmodels.tar | 17,418,240 | all ten `*vispec.tar` | 886,200,320 (0.89 GB) |

Archived page sizes for the other products: UV tarballs 54 to 84 MB, SED tarballs 87 to 95 MB (3 MB for Z) (OS02-UVspec.html, OS02-SED.html; VERIFIED).

## 3. BSTAR2006

### 3.1 Grid parameters

| Property | Value | Source | Status |
|---|---|---|---|
| Teff | 15,000 to 30,000 K, step 1,000 K (16 values) | paper, abstract and Sect. 4 | VERIFIED |
| log g | 1.75 to 4.75, step 0.25 (13 values) | paper, abstract and Sect. 4 | VERIFIED |
| Lower log g limit, vt = 2 km/s, compositions BC, BG, BL | 1.75 at 15 kK; 2.00 at 16 to 18 kK; 2.25 at 19 and 20 kK; 2.50 at 21 to 24 kK; 2.75 at 25 to 28 kK; 3.00 at 29 and 30 kK; upper limit 4.75 throughout; no gaps (163 models each) | counted from `B?modsum_v2.tar` | VERIFIED |
| Lower log g limit, vt = 2 km/s, compositions BS, BT, BZ | as above except 2.25 at 21 kK (164 models each) | counted from `B?modsum_v2.tar` | VERIFIED |
| Origin of the lower limit | models become numerically unstable when max(g_rad)/g exceeds 0.9 (Sect. 5.4); Eddington limit log g_Edd tabulated from 1.67 at 15 kK to 3.83 at 55 kK (Table 5) | paper | VERIFIED |
| Metallicity (Z/Z_sun) | 2 (BC), 1 (BG), 1/2 (BL), 1/5 (BS), 1/10 (BT), 0 (BZ) | paper, Table 2 | VERIFIED |
| Solar reference | Grevesse & Sauval (1998); all metals scaled | paper, Sect. 4 | VERIFIED |
| Helium | He/H = 0.1 by number (main grid) | paper, Sect. 4 | VERIFIED |
| Microturbulence | 2 km/s (main grid) | paper, Sect. 4 | VERIFIED |
| Supergiant supplements (log g <= 3.0) | set 1: vt = 10 km/s, solar-scaled; set 2 ("CN"): vt = 10 km/s, He/H = 0.2, N x 5, C x 0.5 | paper, Sect. 4 | VERIFIED |
| Number of models | paper: 1540 (abstract), "265 model atmospheres" per metallicity, 163 at 2 km/s plus two sets of 51 (Sect. 4); archive: 981 at 2 km/s (163, 163, 163, 164, 164, 164 for BC, BG, BL, BS, BT, BZ), 302 at 10 km/s (48 to 52 per composition), 249 "CN" (48 to 52; none for BZ), total 1532 | paper; model-summary tarballs | VERIFIED (difference of 8) |
| Codes | TLUSTY 201, SYNSPEC 48; about 380,000 frequencies per model at 2 km/s, about 175,000 at 10 km/s | paper, Sect. 2 and 4.1 | VERIFIED |

The 10 km/s sets stop at log g 3.0 and their lower limits differ slightly from the 2 km/s set (for example 2.25 instead of 2.00 at 18 kK for BC and BG) (VERIFIED, model-summary tarballs).

### 3.2 Distributed spectra

| Product | Range | Content | Status |
|---|---|---|---|
| `*.vis.7` / `*.vis.17` | 3200 to 10,000 A | detailed spectrum / continuum, wavelength (A), H_lambda (erg s-1 cm-2 A-1); 5 compositions (no BZ) x 2 microturbulences | VERIFIED (paper Sect. 4.1; archived BS06-VIspec.html; Internet Archive index has no `BZvispec`) |
| `*.uv.7` / `*.uv.17` | 900 to 3200 A | as above; 5 compositions x 2 microturbulences | VERIFIED (paper; BS06-UVspec.html) |
| `*.flux` (SED) | 5.5 nm to 300 um | frequency (Hz), H_nu (erg s-1 cm-2 Hz-1); 6 compositions | VERIFIED (BS06-SED.html; paper Sect. 4.1) |

Measurements on `BG15000g200v2.vis.7.gz` (Teff 15,000 K, log g 2.00, solar, 2 km/s):

- 316,859 points from 3200.0001 to 9999.0096 A, monotonic; step 0.0010 to 0.0378 A, median 0.0203 A; median lambda/dlambda 270,000 (about 1.1 km/s per point) (VERIFIED).
- Gaia RVS band 8350 to 8850 A: covered, 15,884 points, median step 0.0319 A (VERIFIED).
- Optical blue 3800 to 5000 A: covered, 76,693 points, median step 0.0157 A (VERIFIED).
- Continuum file `.vis.17`: 2710 points, 3200.000 to 9999.010 A (VERIFIED).
- Wavelength medium: air. Normalised minima at H-beta 4861.328 A, H-alpha 6562.813 A, Pa 16 8502.445 A, Pa 14 8598.351 A, Pa 13 8664.978 A, each within 0.05 A of the air wavelength and 1.3 to 2.4 A from the vacuum wavelength (VERIFIED, measured).
- Broadening: intrinsic (H-alpha central depth 0.36 of the continuum at 1.1 km/s sampling); ROTIN is provided for convolution (VERIFIED).
- Flux: H_lambda, with F_lambda = 4 pi H_lambda (paper footnote 7). The continuum at 3200 A, 3.2e7 erg s-1 cm-2 A-1, is close to B_lambda(15,000 K)/4 = 4.7e7 and a factor 4 pi below a surface flux, consistent with H_lambda (VERIFIED, order-of-magnitude check).
- The UV files follow the same SYNSPEC convention, hence vacuum below 2000 A and air above (LIKELY; not measured).

### 3.3 Files and sizes

One uncompressed tar per composition, product and microturbulence (`<key>vispec_v2.tar`, `<key>vispec_v10.tar`, `<key>uvspec_v2.tar`, `<key>flux_v2.tar`, `<key>models_v2.tar`, `<key>bfac_v2.tar`, `<key>modsum_v2.tar`, and the `_v10` counterparts). Members are gzip-compressed ASCII, for example `BG15000g200v2.vis.7.gz` (2.16 MB) and `BG15000g200v2.vis.17.gz` (25.7 kB); tar member times are 2006-10-17. In the `BT` model-summary tarballs the members are not compressed (VERIFIED). The `_v10` spectral tarballs hold both the solar-scaled and the "CN" 10 km/s models, judging by their size (about 97 models at 2.2 MB) (LIKELY).

| Archive | Bytes | Archive | Bytes |
|---|---|---|---|
| BCvispec_v2.tar | 361,676,800 | BCvispec_v10.tar | 213,473,280 |
| BGvispec_v2.tar | 359,065,600 | BGvispec_v10.tar | 213,923,840 |
| BLvispec_v2.tar | 356,915,200 | BLvispec_v10.tar | 218,972,160 |
| BSvispec_v2.tar | 356,966,400 | BSvispec_v10.tar | 226,058,240 |
| BTvispec_v2.tar | 355,758,080 | BTvispec_v10.tar | 220,815,360 |
| BGuvspec_v2.tar | 466,012,160 | BGuvspec_v10.tar | 218,460,160 |
| BGflux_v2.tar | 424,499,200 | BGflux_v10.tar | 121,344,000 |
| BGmodels_v2.tar | 48,947,200 | BGmodels_v10.tar | 29,470,720 |

Totals: the five optical tarballs at 2 km/s hold 1,790,382,080 bytes (1.79 GB); at 10 km/s 1,093,242,880 bytes (1.09 GB) (VERIFIED, sums of the sizes above). The archived page BS06-VIspec.html quotes 339 to 345 MB and 204 to 216 MB (VERIFIED). The VIspec and UVspec pages label the BS row "1 / 2" instead of "1 / 5", a typographical error; the SED and model pages give 1/5 (VERIFIED).

## 4. NLTE-OBGRID (TLUSTY 208 re-synthesis, MAST, 2022)

### 4.1 Nature of the product

Hubeny recomputed emergent spectra with SYNSPEC on the published OSTAR2002 and BSTAR2006 atmospheric structures (temperature, electron density and level populations), with a more complete hydrogen atom, improved line confluence, level dissolution and additional scattering opacities. The atmospheres themselves were not recomputed; the authors state that the continuum level changes by at most a few tenths of a per cent (Bohlin et al. 2022, Sect. 4) (VERIFIED). The spectra use the Asplund et al. (2009) abundances, while the structures were computed with Grevesse & Sauval (1998) scaled abundances (VERIFIED from Sect. 4 and Sect. 2.1, 3.1 above); the helium abundance used in the re-synthesis is not stated (UNVERIFIED).

### 4.2 Grid parameters

| Property | Value | Source | Status |
|---|---|---|---|
| Teff | 15,000 to 30,000 K in 1,000 K steps (`b-star/`), 30,000 to 55,000 K in 2,500 K steps (`o-star/`); the OSTAR2002 27,500 K column is omitted | file names in the bulk-download scripts | VERIFIED |
| log g and lower limits | identical to the 2 km/s BSTAR2006 sets (Sect. 3.1) and to OSTAR2002 from 30,000 K upward (Sect. 2.1); upper limit 4.75 | file names | VERIFIED |
| Metallicity (Z/Z_sun) | 2, 1, 0.5, 0.2, 0.1 (codes z20, z10, z05, z02, z01); no metal-free models and none of the OSTAR2002 sets below 1/10 | README; file names | VERIFIED |
| Microturbulence | README and paper: 2 km/s for all models. File names: `v2` for all 817 B-star models, `v10` for all 305 O-star models | README; paper Sect. 4; file names | VERIFIED (contradiction); value actually used for the O-star synthesis UNVERIFIED, LIKELY 10 km/s |
| Number of models | README: 1082 spectrum-continuum pairs. File names: 817 B-star + 305 O-star = 1122; the difference, 40, is the 30,000 K column present in both directories (8 gravities x 5 metallicities) | README; scripts | VERIFIED |
| Supergiant 10 km/s and CN sets | not included | file names | VERIFIED |

### 4.3 Spectra

Measurements on `hlsp_nlte-obgrid_tlusty208_model_z10t15000g200v2_r5000_v1_spec.fits` and its continuum:

- FITS: empty primary HDU with `DOI`, `HLSPID`, `LICENSE = 'CC BY 4.0'`; binary table extension with columns `wavelength` (Angstrom) and `flux` (erg/cm**2/s/Angstrom), 32-bit floats, keyword `AIRORVAC = 'vacuum'` (VERIFIED).
- 29,957 points from 800.000 A to 320,039 A (32.0 um), lambda/dlambda between 4998.7 and 5001.6 (VERIFIED). The continuum file has 2676 points from 800 A to 30.6 um (VERIFIED). The ASCII twin agrees with the FITS file to 5e-6 A and 6e-8 in relative flux (VERIFIED).
- Gaia RVS band: covered, 291 points with a step of 1.72 A (VERIFIED). Optical blue: covered, 1372 points between 3800 and 5000 A (VERIFIED).
- Wavelength medium: vacuum. Minima at H-beta 4862.63, H-alpha 6564.88, Pa 16 8504.69, Pa 15 8547.56, Pa 14 8600.59, Pa 13 8667.52 A, all within 0.3 A of the vacuum wavelengths at a 1 to 1.7 A sampling (VERIFIED).
- Resolution: the line profiles are degraded, not point-sampled. Against the BSTAR2006 spectrum of the same model, converted to vacuum, normalised and convolved with a Gaussian of FWHM lambda/5000, the rms difference in H-beta, H-alpha and Pa 13 windows is 0.007; against the same spectrum point-sampled it is 0.020 to 0.051 (VERIFIED for this model; LIKELY for the grid). The README describes the sampling as "steps of a constant 5000 Angstroms", which is a misstatement of R = 5000 (VERIFIED).
- Flux quantity: the `flux` column equals the Eddington flux H_lambda, not the surface flux F_lambda = 4 pi H_lambda. At 4000, 5500 and 8600 A the NLTE-OBGRID continuum is 0.0794 times 4 pi H_lambda of the BSTAR2006 continuum of the same model, that is 0.998 H_lambda (VERIFIED, measured). The unit label is correct for H_lambda but the README calls it flux.

### 4.4 Files and sizes

| File | Bytes (HTTP Content-Length) | Status |
|---|---|---|
| `*_spec.fits` | 247,680 (fixed, 29,957 rows) | VERIFIED (4 files) |
| `*_cont.fits` | 28,800 to 31,680 | VERIFIED (3 files) |
| `*_spec.txt` | 838,796 | VERIFIED (3 files) |
| `*_cont.txt` | 75,068 | VERIFIED (1 file) |

The MAST page quotes totals of about 654 MB (B stars, FITS), 1.3 GB (B stars, ASCII), 244 MB (O stars, FITS) and 472 MB (O stars, ASCII) (VERIFIED as quoted). The per-file sizes give about 226 MB, 747 MB, 84 MB and 279 MB (LIKELY; computed from the model counts and the sampled sizes). There are no tarballs; the bulk route is four shell scripts of `curl` commands, one file per line (VERIFIED). Released 2022-06-17 (VERIFIED, MAST page).

## 5. Download routes and URL schemes

| Grid | Page | Example file | Scheme | Status |
|---|---|---|---|---|
| OSTAR2002 | `http://tlusty.oca.eu/Tlusty2002/tlusty-frames-OS02.html` (offline); archived `https://web.archive.org/web/20201229044425/http://tlusty.oca.eu/Tlusty2002/OS02-VIspec.html` | `http://tlusty.oca.eu/Tlusty2002/database/Gvispec.tar` (offline); archived `https://web.archive.org/web/20201229045811id_/http://tlusty.oca.eu/Tlusty2002/database/Gvispec.tar` | `database/<K><product>.tar`, K in {C,G,L,S,T,V,W,X,Y,Z}, product in {vispec, uvspec, flux, models, bfac, modsum}; members `<K><Teff>g<100 log g>v10.<ext>.gz` | VERIFIED |
| BSTAR2006 | `http://tlusty.oca.eu/Tlusty2002/tlusty-frames-BS06.html` (offline); archived `https://web.archive.org/web/20201229044426/http://tlusty.oca.eu/Tlusty2002/BS06-VIspec.html` | `http://tlusty.oca.eu/Tlusty2002/database/BGvispec_v2.tar` (offline); archived `https://web.archive.org/web/20201229054924id_/http://tlusty.oca.eu/Tlusty2002/database/BGvispec_v2.tar` | `database/B<K><product>_v<2|10>.tar`, K in {C,G,L,S,T,Z}; members `B<K><Teff>g<100 log g>v<2|10>[CN].<ext>.gz` | VERIFIED |
| NLTE-OBGRID | `https://archive.stsci.edu/hlsp/nlte-obgrid` | `https://archive.stsci.edu/hlsps/nlte-obgrid/b-star/hlsp_nlte-obgrid_tlusty208_model_z10t15000g200v2_r5000_v1_spec.fits` | `hlsps/nlte-obgrid/{b-star,o-star}/hlsp_nlte-obgrid_tlusty208_model_z<ZZ>t<Teff>g<100 log g>v<2|10>_r5000_v1_{spec,cont}.{fits,txt}` | VERIFIED |

The original grids offer no per-model URL: a single model requires the whole composition tarball (0.36 GB for one BSTAR2006 optical set), or a byte-range read of the archived tarball, which works because tar is sequential and the members are individually compressed (VERIFIED, done here). The Internet Archive route is deterministic (a `web/<timestamp>id_/` URL returns the original bytes; a partial timestamp such as `web/20201229id_/` redirects to the nearest capture) but is not a sanctioned distribution channel and was rate-limited during this work (HTTP connection refusals and a "temporarily offline" page after bursts of requests) (VERIFIED). The NLTE-OBGRID URLs are fully deterministic from the parameters and served individually (VERIFIED).

Low-resolution SEDs rebinned for Cloudy are distributed by the TLUSTY site (`ostar2002_*.ascii.gz`, `bstar2006_*.ascii.gz`, `obstar_merged_*.ascii.gz`, about 1.4 to 86 MB each; VERIFIED in the Internet Archive index) and by the Spanish Virtual Observatory as "TLUSTY OSTAR2002", "TLUSTY BSTAR2006" and "TLUSTY OSTAR2002+BSTAR2006" (LIKELY, read through a summary of the SVO page). Their resolution was not checked and is LIKELY too coarse for line work.

## 6. Licence and citation

| Grid | Terms | Citation | Status |
|---|---|---|---|
| OSTAR2002, BSTAR2006 | The site's copyright page ("Copyright 1988-2012 Ivan Hubeny and Thierry Lanz") states that "this set of computer codes" is free for non-commercial, not-for-profit purposes and "cannot be redistributed without prior authorization". No separate statement for the model grids was found | Lanz & Hubeny (2003), ApJS 146, 417; Lanz & Hubeny (2007), ApJS 169, 83; SVO also lists Hubeny & Lanz (1995), ApJ 439, 875, for the method | Terms: VERIFIED as written; their application to the grid files UNVERIFIED. Redistribution in a package would need the authors' permission (LIKELY) |
| NLTE-OBGRID | CC BY 4.0 (MAST page and the `LICENSE` keyword in every FITS header) | Bohlin, Krick, Gordon & Hubeny (2022), AJ 164, 10, and DOI 10.17909/bsbk-pj11 (MAST requests both); citing Lanz & Hubeny (2003, 2007) for the structures is good practice | VERIFIED (licence, requested citation); journal reference LIKELY (bibcode 2022AJ....164...10B in the IPAC bibliography listing, not opened) |

## 7. Coverage below 15,000 K and the limits of LTE

- No TLUSTY OB grid reaches below 15,000 K. BSTAR2006 starts at 15,000 K, NLTE-OBGRID inherits that limit, and OSTAR2002 starts at 27,500 K (VERIFIED). The BSTAR2006 introduction announces "a third forthcoming paper" extending the grids to late B and early A stars (Sect. 1) (VERIFIED); no such grid or paper was found in searches of the literature and of the archived site (LIKELY never released).
- BSTAR2006, Sect. 5.1, compares NLTE and Kurucz (1993) LTE models. Temperature structures agree at Rosseland optical depth above 1 and the NLTE models are hotter in the outer layers. For three solar models at log g 3.0 (the hottest at 25,000 K), LTE fluxes are about 10 per cent higher in the near UV (Balmer continuum, n = 2 overpopulated in NLTE); a smaller difference appears in the Paschen continuum of the cooler models; at 25,000 K the LTE Lyman-continuum flux is a factor 2 lower. In SYNSPEC profiles at 20,000 K, log g 3.0, the NLTE Balmer lines are broader and stronger, so that analyses with LTE atmospheres "tend to overestimate surface gravities derived from Balmer line wings"; He I 4471, Mg II 4481 and Si III 4552 to 4575 are stronger in NLTE, O II and Al III 4480 change little, and LTE overestimates Ne abundances by up to 0.5 dex. The authors nevertheless write that Kurucz LTE models "might have been a reasonable choice" for UV and optical spectra of B stars, the NLTE grid being the improvement (VERIFIED).
- OSTAR2002, Sect. 6: at 30,000 to 40,000 K the NLTE and Kurucz optical fluxes agree very well, and Kurucz models remain "a reasonable choice for analyzing low-resolution UV and optical spectra of O stars"; the advantage of NLTE lies in high-resolution line profiles (VERIFIED).
- Neither paper quantifies LTE errors below 15,000 K (VERIFIED by reading Sect. 5.1 and 6). Outside the TLUSTY papers, Nieva & Przybilla (2007, A&A 467, 295) show that LTE atmospheres combined with NLTE line formation reproduce the H and He lines of OB dwarfs and giants, and that pure LTE overestimates gravities from H-gamma wings by up to about 0.2 dex at the hot end of their sample (LIKELY, read through a summary of the arXiv abstract; the temperature of that boundary UNVERIFIED).
- TLUSTY and SYNSPEC can compute models below 15,000 K (TLUSTY 201 added treatment for convection in cool models, BSTAR2006 Sect. 2; SYNSPEC runs on Kurucz atmospheres, BSTAR2006 Sect. 5.1) (VERIFIED), so a 10,000 to 15,000 K extension would have to be computed rather than downloaded.

## 8. Findings that contradict common assumptions

1. The original TLUSTY site is offline (Sect. 1); the URLs in both papers and in most software documentation no longer serve the grids.
2. OSTAR2002 detailed optical spectra stop at 7500 A, so they do not cover the Gaia RVS band or the Ca II triplet and Paschen lines. Above 30,000 K the only TLUSTY spectra covering 8350 to 8850 A are the R = 5000 NLTE-OBGRID spectra (or the unresolved SEDs).
3. OSTAR2002 uses vt = 10 km/s throughout, not 2 km/s; the BSTAR2006 main grid uses 2 km/s. A merged grid therefore changes microturbulence at 30,000 K, and NLTE-OBGRID keeps this step despite its README.
4. The detailed OSTAR2002 and BSTAR2006 spectra are on air wavelengths above 2000 A; NLTE-OBGRID is on vacuum wavelengths.
5. All three products give the Eddington flux H_lambda (or H_nu), a factor 4 pi below the surface flux; NLTE-OBGRID labels it "flux".
6. NLTE-OBGRID is a re-synthesis on the 2003 and 2007 structures, not new atmospheres, and its spectral abundances (Asplund et al. 2009) differ from those of the structures (Grevesse & Sauval 1998).
7. Model counts differ from the papers: 690 OSTAR2002 models in the archive versus 680 in the paper; 1532 BSTAR2006 model summaries versus 1540; 1122 NLTE-OBGRID file pairs versus 1082 in the README (the 30,000 K duplicates).
8. The OSTAR2002 paper prints the SED unit per Angstrom; the files are per Hz.

## 9. Relevance to albireo

- For 15,000 to 30,000 K, BSTAR2006 provides intrinsic spectra at lambda/dlambda of about 270,000 over 3200 to 10,000 A in air, covering both the optical blue and the RVS band, at five metallicities from 2 to 1/10 solar with vt = 2 km/s. Its non-rectangular log g coverage (lower edge from 1.75 at 15 kK to 3.00 at 30 kK) must be handled by the label-grid interpolator.
- For 30,000 to 50,000 K, the original distribution offers no RVS coverage; NLTE-OBGRID covers it at R = 5000, below the nominal RVS resolving power of about 11,500, and at 10 km/s only.
- Packaging any of the original TLUSTY spectra inside albireo would need the authors' permission under the site's terms; NLTE-OBGRID could be redistributed under CC BY 4.0 with attribution, at the cost of its R = 5000 resolution.

## Sources

- Lanz, T., & Hubeny, I. 2003, ApJS, 146, 417, arXiv:astro-ph/0210157v1: https://arxiv.org/abs/astro-ph/0210157 (PDF read: https://arxiv.org/pdf/astro-ph/0210157v1)
- Lanz, T., & Hubeny, I. 2007, ApJS, 169, 83, arXiv:astro-ph/0611891v1: https://arxiv.org/abs/astro-ph/0611891 ; ADS: https://ui.adsabs.harvard.edu/abs/2007ApJS..169...83L/abstract
- Bohlin, R. C., Krick, J. E., Gordon, K. D., & Hubeny, I. 2022, AJ, 164, 10, arXiv:2205.08322v1: https://arxiv.org/abs/2205.08322 ; bibliographic record: https://www.ipac.caltech.edu/publication/2022AJ....164...10B
- NLTE-OBGRID HLSP page: https://archive.stsci.edu/hlsp/nlte-obgrid ; DOI: https://doi.org/10.17909/bsbk-pj11
- NLTE-OBGRID README: https://archive.stsci.edu/hlsps/nlte-obgrid/hlsp_nlte-obgrid_tlusty208_model_all_r5000_v1_readme.txt
- NLTE-OBGRID bulk scripts: https://archive.stsci.edu/hlsps/nlte-obgrid/download_scripts/hlsp_nlte-obgrid_tlusty208_model_b-star_r5000_v1_bulk-dl-fits.sh , https://archive.stsci.edu/hlsps/nlte-obgrid/download_scripts/hlsp_nlte-obgrid_tlusty208_model_b-star_r5000_v1_bulk-dl-txt.sh , https://archive.stsci.edu/hlsps/nlte-obgrid/download_scripts/hlsp_nlte-obgrid_tlusty208_model_o-star_r5000_v1_bulk-dl-fits.sh , https://archive.stsci.edu/hlsps/nlte-obgrid/download_scripts/hlsp_nlte-obgrid_tlusty208_model_o-star_r5000_v1_bulk-dl-txt.sh
- NLTE-OBGRID sample files: https://archive.stsci.edu/hlsps/nlte-obgrid/b-star/hlsp_nlte-obgrid_tlusty208_model_z10t15000g200v2_r5000_v1_spec.fits , https://archive.stsci.edu/hlsps/nlte-obgrid/b-star/hlsp_nlte-obgrid_tlusty208_model_z10t15000g200v2_r5000_v1_cont.fits , https://archive.stsci.edu/hlsps/nlte-obgrid/b-star/hlsp_nlte-obgrid_tlusty208_model_z10t15000g200v2_r5000_v1_spec.txt
- TLUSTY site, archived pages (capture 2020-12-29): https://web.archive.org/web/20201229044426/http://tlusty.oca.eu/Tlusty2002/tlusty-BS06.html , https://web.archive.org/web/20201229044426/http://tlusty.oca.eu/Tlusty2002/BS06-VIspec.html , https://web.archive.org/web/20201229044426/http://tlusty.oca.eu/Tlusty2002/BS06-UVspec.html , https://web.archive.org/web/20201229044425/http://tlusty.oca.eu/Tlusty2002/BS06-SED.html , https://web.archive.org/web/20201229044426/http://tlusty.oca.eu/Tlusty2002/BS06-Models.html , https://web.archive.org/web/20201229044425/http://tlusty.oca.eu/Tlusty2002/OS02-VIspec.html , https://web.archive.org/web/20201229044425/http://tlusty.oca.eu/Tlusty2002/OS02-UVspec.html , https://web.archive.org/web/20201229044425/http://tlusty.oca.eu/Tlusty2002/OS02-SED.html , https://web.archive.org/web/20201229044417/http://tlusty.oca.eu/Tlusty2002/tlusty-grids.html , https://web.archive.org/web/20201229044415/http://tlusty.oca.eu/Tlusty2002/copyright.html
- TLUSTY site, later captures: https://web.archive.org/web/20250901080609/https://tlusty.oca.eu/tlusty/Tlusty2002/tlusty-frames-BS06.html , https://web.archive.org/web/20260515064020/http://tlusty.oca.eu/tlusty/index.html
- Internet Archive index of the database directory: https://web.archive.org/cdx/search/cdx?url=tlusty.oca.eu/Tlusty2002/database/&matchType=prefix
- Archived tarballs read in part: https://web.archive.org/web/20201229054924id_/http://tlusty.oca.eu/Tlusty2002/database/BGvispec_v2.tar , https://web.archive.org/web/20201229045811id_/http://tlusty.oca.eu/Tlusty2002/database/Gvispec.tar , https://web.archive.org/web/20201229044849id_/http://tlusty.oca.eu/Tlusty2002/database/Gflux.tar ; model-summary tarballs `https://web.archive.org/web/20201229id_/http://tlusty.oca.eu/Tlusty2002/database/<name>modsum[_v2|_v10].tar`
- Live site probes (2026-12-17 UTC): https://tlusty.oca.eu/ , http://tlusty.oca.eu/ , https://carmen.oca.eu/ , https://nova.astro.umd.edu/ , https://www-n.oca.eu/agat2016/tlusty/index.html
- Hubeny, I., Allende Prieto, C., Osorio, Y., & Lanz, T. 2021, TLUSTY and SYNSPEC User's Guide IV, arXiv:2104.02829 (Sect. 3.1.1, 3.2.2, 4.2): https://arxiv.org/abs/2104.02829
- Hubeny, I., & Lanz, T. 2017, TLUSTY User's Guide III, arXiv:1706.01937: https://arxiv.org/abs/1706.01937
- Nieva, M.-F., & Przybilla, N. 2007, A&A, 467, 295, arXiv:astro-ph/0608117: https://arxiv.org/abs/astro-ph/0608117
- Spanish Virtual Observatory theoretical spectra, TLUSTY collections: https://svo2.cab.inta-csic.es/theory/newov2/index.php?models=tlusty_bstarbin
