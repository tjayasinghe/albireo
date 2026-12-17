# Non-LTE hot-star spectrum grids: PoWR OB grids and POLLUX CMFGEN collections

Research note, 2026-12-16. Scope: (a) the PoWR OB-star grids (Hainich et al. 2019 and all later releases on the PoWR site); (b) the POLLUX database (Palacios et al. 2010), in particular the collection OB-SMC-24, and every other POLLUX collection with O or B stars. Target use: non-LTE label grids for albireo between 15,000 and 50,000 K at Galactic, LMC and SMC metallicity.

## Method and status convention

All facts were taken from the PoWR and POLLUX web sites as served on 2026-12-16, from the papers listed under Sources, and from sample files downloaded into `C:\Users\thari\Documents\temp\claude\s\390178048846\scratchpad\powr_pollux_sample` (one new directory per download, read with `python -I`). Total volume downloaded: about 16 MB (PoWR spectra 4.2 MB, one POLLUX spectrum 1.1 MB, POLLUX user guide 8.4 MB, papers and HTML about 2 MB). No account was created and no form asking for personal data was submitted. The POLLUX collection archives (0.35 to 0.66 GB each) were not downloaded; their sizes come from HTTP HEAD responses.

Status labels:

- **VERIFIED**: read in the primary source (paper, web page, page source, server response) or measured from a downloaded file.
- **LIKELY**: inferred from verified facts, or read through an intermediate summary of the primary source.
- **UNVERIFIED**: stated by a source that could not be checked, or not established.

Air-vacuum comparisons use the Morton (2000) refractive index formula (as adopted by VALD), inverted by iteration. Line centroids are absorption-weighted means within 0.35 A of the profile minimum.

## 1. PoWR OB-star grids

### 1.1 Grid inventory

The PoWR site lists eleven OB grids in four metallicity groups (https://www.astro.physik.uni-potsdam.de/PoWR/powrgrid1.php, OB table and drop-down). Model counts and Teff limits were counted from the model-selection pages (`powrgrid2.php?type=ob&grid=<GRID>`) and from the parameter files (`isoplots/<grid>/parameters.txt`); both counts agree for every grid (VERIFIED).

| Grid | Metallicity | Teff (kK), step | log g, step | Models | Mass loss | Reference | Status |
|---|---|---|---|---|---|---|---|
| OB-I (recalculated 2026-01-06) | Galactic | 15-54, 1 | 2.0-4.4, 0.2 | 203 | log Mdot = -7.0 | Hainich et al. 2019 set-up | VERIFIED |
| OB-I-2018 | Galactic | 15-56, 1 | 2.0-4.4, 0.2 | 204 | log Mdot = -7.0 | Hainich et al. 2019 | VERIFIED |
| GAL-OB-Vd3 (2025-01) | Galactic | 15-56, 1 | 2.0-4.2, 0.2 | 243 | Vink et al. (2001) / 3 | Pauli et al. 2026 | VERIFIED |
| LMC-OB-I | LMC (1/2 Zsun) | 15-50, 1 | 2.0-4.4, 0.2 | 193 | log Mdot = -7.0 | Hainich et al. 2019 | VERIFIED |
| LMC-OB-Vd3 (2025-01) | LMC | 15-56, 1 | 2.0-4.4, 0.2 | 261 | Vink / 3 | Pauli et al. 2026 | VERIFIED |
| SMC-OB-I | SMC (1/7 Zsun) | 15-50, 1 | 2.0-4.4, 0.2 | 194 | log Q = -13.0 | Hainich et al. 2019 | VERIFIED |
| SMC-OB-II | SMC | 15-50, 1 | 2.0-4.4, 0.2 | 194 | log Q = -12.0 | Hainich et al. 2019 | VERIFIED |
| SMC-OB-III (2019-08) | SMC | 15-50, 1 | 2.0-4.4, 0.2 | 194 | log Q = -14.0 | site only | VERIFIED |
| SMC-OB-Vd3 (2025-02 version) | SMC | 15-57, 1 | 2.0-4.4, 0.2 | 278 | Vink / 3 | Pauli et al. 2026 | VERIFIED |
| SMC-OB-Vd3-2021 | SMC | 15-50, 1 | not tabulated | 227 | Vink / 3 | superseded | VERIFIED (count, Teff) |
| subSMC-OB-Vd3 (2024-12) | 1/31 Zsun | 15-62, 1 | 2.0-4.4, 0.2 | 290 | Vink / 3 | Pauli et al. 2026 | VERIFIED |

Notes on the inventory:

- The four grids of Hainich et al. (2019) sum to 204 + 193 + 194 + 194 = 785 models, the total quoted in the paper abstract and Sect. 3 (arXiv:1811.06307v1) (VERIFIED). The Galactic grid of that paper is the one now listed as OB-I-2018; the current OB-I was recalculated on 2026-01-06 and replaces it (powrgrid1.php, "Grid OB-I recalculated") (VERIFIED).
- The PoWR index table gives 15...56 kK for the current OB-I, but its parameter file and selection page stop at 54 kK (VERIFIED discrepancy).
- The ranges of log Mdot inside the fixed-Q and Vd3 grids, from the parameter files (VERIFIED): SMC-OB-I -7.96 to -6.22; SMC-OB-II -6.96 to -5.22; SMC-OB-III -8.96 to -7.22; GAL-OB-Vd3 -10.6 to -3.4; LMC-OB-Vd3 -11.7 to -3.7; SMC-OB-Vd3 -12.6 to -4.2; subSMC-OB-Vd3 -13.5 to -5.7.
- Model names are `TT-GG`, Teff in kK and 10 log g, e.g. `30-44` (parameter files; Pauli et al. 2026, Sect. 2.3) (VERIFIED).
- No PoWR grid of OB or B stars other than those above was found on the site (the WR grids are not relevant here) (VERIFIED for the site; no separate B-star release was found in the literature search, UNVERIFIED beyond that).

### 1.2 log g coverage as a function of Teff

The grids are not rectangular: the luminosity of each (Teff, log g) point is taken from evolutionary tracks (Brott et al. 2011 for LMC and SMC, Ekstrom et al. 2012 for the Galactic grid of Hainich et al. 2019, Sect. 3; MIST tracks of Choi et al. 2016 for the Vd3 grids, Pauli et al. 2026, Sect. 2.1.1), so the log g range at each Teff is bounded by the track coverage. Range min-max of log g per Teff, read from the parameter files; no grid has internal holes at the 0.2 dex step (VERIFIED):

| Teff (kK) | 15 | 17 | 20 | 23 | 25 | 27 | 30 | 35 | 40 | 45 | 50 | 55 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| OB-I, OB-I-2018 | 2.0-3.0 | 2.2-3.2 | 2.4-3.8 | 2.6-4.2 | 2.8-4.2 | 3.0-4.4 | 3.2-4.4 | 3.4-4.2 | 3.6-4.2 | 3.8-4.2 | 4.0-4.2 | (2018 only) |
| LMC-OB-I | 2.0-3.0 | 2.2-3.2 | 2.4-3.6 | 2.8-4.2 | 2.8-4.4 | 3.0-4.4 | 3.2-4.4 | 3.4-4.4 | 3.8-4.4 | 4.0-4.4 | 4.4 | - |
| SMC-OB-I, II, III | 2.0-2.8 | 2.2-3.2 | 2.4-3.6 | 2.6-4.0 | 2.8-4.4 | 3.0-4.4 | 3.2-4.4 | 3.4-4.4 | 3.8-4.2 | 4.0-4.4 | 4.2-4.4 | - |
| GAL-OB-Vd3 | 2.0-3.6 | 2.0-3.8 | 2.2-4.2 | 2.4-4.2 | 2.6-4.2 | 2.8-4.2 | 3.0-4.2 | 3.2-4.2 | 3.6-4.2 | 3.8-4.2 | 4.0-4.2 | 4.2 |
| LMC-OB-Vd3 | 2.0-3.6 | 2.0-3.8 | 2.2-4.4 | 2.4-4.4 | 2.6-4.4 | 2.8-4.4 | 3.0-4.4 | 3.2-4.4 | 3.6-4.2 | 3.8-4.2 | 4.0-4.2 | 4.2 |
| SMC-OB-Vd3, subSMC-OB-Vd3 | 2.0-3.6 | 2.0-3.8 | 2.2-4.4 | 2.4-4.4 | 2.6-4.4 | 2.8-4.4 | 3.0-4.4 | 3.2-4.4 | 3.6-4.4 | 3.8-4.4 | 4.0-4.4 | 4.2-4.4 |

At the cool end the upper log g limit is low: 3.0 (fixed-Mdot grids) or 3.6 (Vd3 grids) at 15 kK, reaching 4.0 only at 18 kK (Vd3) or 21 to 23 kK (fixed-Mdot grids) (parameter files, VERIFIED). Main-sequence B stars between 15 and about 18 kK (log g near 4.0 to 4.3) are therefore outside every PoWR OB grid (LIKELY, given typical dwarf gravities; the grid limits themselves are VERIFIED).

### 1.3 Physical assumptions

| Quantity | Hainich et al. 2019 grids (OB-I-2018, LMC-OB-I, SMC-OB-I/II/III) | Vd3 grids (Pauli et al. 2026) | Status |
|---|---|---|---|
| Inner boundary, Teff definition | R* at tau_Ross = 20, T* from L and R*; Rmax = 100 R* (Sect. 2) | R* at tau_Ross = 20; T_eff(2/3) below T* by at most 1% for thin winds (Sect. 2.1.1) | VERIFIED |
| Velocity law | beta = 0.8 (Sect. 2) | beta = 0.8 (Sect. 2.2) | VERIFIED |
| Terminal velocity | 1.3 v_esc below 21 kK, 2.6 v_esc above, times (Z/Zsun)^0.13 for LMC and SMC (Sect. 3) | 1.3 v_esc below about 25 kK, 2.6 v_esc above, no Z scaling (Sect. 2.1.3) | VERIFIED |
| Clumping | D = 10, from the sonic point, full value at 10 R* (Sect. 2; detail pages) | same (Sect. 2.2; details_gal-ob-vink-models.php) | VERIFIED |
| Microturbulence, spectrum synthesis | xi(R*) = 14 km/s rising to 0.1 v_inf (Sect. 2) | xi_phot = 10 km/s, xi(r) = 0.1 v(r) in the wind (Sect. 2.2) | VERIFIED (papers) |
| v_mic,phot in parameters.txt | 10 km/s for OB-I-2018, LMC-OB-I, SMC-OB-I/II/III; 14 km/s for the recalculated OB-I | 10 km/s | VERIFIED |
| Turbulent pressure term | comoving frame xi = 10 km/s (MW, LMC), 14 km/s (SMC) (Sect. 3); index table v_turb = 7 (OB-I, LMC-OB-I), 10 (SMC) | xi_hse = 10 km/s (Sect. 2.2); index table v_turb = 7 | VERIFIED, mutually inconsistent |
| H, He mass fractions | X_H = 0.74 (Sect. 3); site: X_H = 0.738, X_He = 0.251 (MW), 0.258 (LMC), 0.261 (SMC) | X_H = 0.7375; X_He about 0.251, 0.258, 0.261, 0.262 (GAL, LMC, SMC, subSMC) (Table 1, read via summary) | VERIFIED (site), LIKELY (Pauli Table 1) |
| Abundances | Asplund et al. 2009 (MW); Hunter et al. 2007 and Trundle et al. 2007 for C, N, O, Mg, Si, Fe in LMC and SMC; P, S scaled by 1/2 and 1/7 (Sect. 3) | Asplund et al. 2009 plus Scott et al. 2015; LMC 1/2, SMC 1/7, subSMC 1/31 Zsun ([Fe/H] = -1.5); tailored C, N, O for LMC and SMC (Sect. 2.1.2) | VERIFIED |
| Iron mass fraction (site table) | 1.3E-3 (MW), 7.0E-4 (LMC), 3.5E-4 (SMC) | same; 3.8E-5 (subSMC) | VERIFIED |
| Elements in non-LTE | H, He, C, N, O, Mg, Si, P, S, iron group as superlevels (Sect. 2, Table A.1) | adds Ne and Al; ionisation stages limited by Teff (Sect. 2.1.2, Table 2) | VERIFIED |

Pauli et al. (2026, Sect. 2.1.2) print the Galactic metallicity as "Z_sun = 0.0012", which is probably a typographical error (UNVERIFIED). Pauli et al. (Sect. 2.2) state that Hainich et al. used 14 km/s only for the SMC grids, which matches neither the arXiv text of Hainich et al. (14 km/s in the formal integral for all grids) nor the parameter files (10 km/s); the published A&A version of Hainich et al. could not be read (HTTP 403), so the arXiv v1 text is the one quoted (VERIFIED for arXiv v1).

### 1.4 Wavelength coverage and medium

Wavelength bands offered per model, from the band-selection fragment the model page loads (`ajax.php`, `content=ranges`), identical for every OB grid except that SMC-OB-Vd3-2021 has no LWIR band (VERIFIED):

| Band | Range as labelled | Medium as labelled |
|---|---|---|
| UV | 920-3100 A | vacuum |
| Visual | 3099-9997 A | air |
| NIR | 1.00-3.00 micron | vacuum |
| MIR | 3.00-10.00 micron | vacuum |
| LWIR | 10.00-30.00 micron | vacuum |

A free "Limit range" (start, end) can be set inside any band (VERIFIED, form fields `start`, `end`). Hainich et al. (2019, Sect. 3.1) describe continuous coverage from 920 A to 2.4 micron plus 10 to 20 micron; Pauli et al. (2026, Sect. 2.3) give 920 A to 30 micron (VERIFIED).

- **Gaia RVS band (8350-8850 A)**: covered by the Visual band. Normalised and calibrated spectra of 8300-8900 A were downloaded from SMC-OB-I (30-40), OB-I (20-30), GAL-OB-Vd3 (20-30) and LMC-OB-Vd3 (40-40) (VERIFIED).
- **Blue optical (3800-5000 A)**: covered by the Visual band; the full band 3099.1-9996.9 A of SMC-OB-I 30-40 was downloaded and has no gaps (largest step 1.47E-5 in ln lambda) (VERIFIED).
- **Medium of the Visual band**: air. Besides the label, line centroids in SMC-OB-I 30-40 agree with air wavelengths: Si III 4552.62, 4567.84, 4574.76 and O II 4649.14 within 0.02 A of air and 1.28 to 1.30 A short of vacuum; He I 4026.19, He II 4541.59 and H delta within 0.02 A of air; He I 8776.77, P12 and P14 within 0.06 A of air and 2.30 to 2.43 A short of vacuum (VERIFIED, measured).

### 1.5 Sampling, resolution and flux units

- The spectra are tabulated on a grid uniform in ln lambda. Measured steps: d ln lambda = 1.44E-5 (4.3 km/s, lambda/d lambda about 69,500) for SMC-OB-I 30-40 and OB-I 20-30; 1.02E-5 (3.1 km/s, about 97,000) for GAL-OB-Vd3 20-30 and LMC-OB-Vd3 40-40 (VERIFIED). Wavelengths are printed to 0.001 A (VERIFIED).
- Hainich et al. (2019, Sect. 3.1) quote "R = 160.000 (corresponding to 5 km/s)", which is internally inconsistent (5 km/s corresponds to R = 60,000) and does not match the measured 4.3 km/s step (VERIFIED). Pauli et al. (2026, Sect. 2.3) set the step to 0.3 times the Doppler width of the narrowest line, "roughly R = 100,000", consistent with the measured 3.1 km/s (VERIFIED).
- The wavelength axis differs between the four sampled models (first points 8300.050, 8300.087, 8300.048, 8300.024 A; two different steps) (VERIFIED); a common axis within one grid was not tested, and the step rule of Pauli et al. makes it unlikely (LIKELY: each model has its own axis). Resampling to a common axis is required.
- The spectra are intrinsic (no rotational or instrumental convolution): Hainich et al. (Sect. 5) leave the separation of rotational and turbulent broadening to the user, and measured FWHM of Si III 4552.6, 4567.8 and O II 4649.1 in SMC-OB-I 30-40 are 34 to 39 km/s (LIKELY).
- Normalised spectra ("Line Spectrum (normalized)", normalised to the model continuum) and calibrated spectra ("Line Spectrum (calibrated)", log10 F_lambda at 10 pc in erg cm^-2 s^-1 A^-1) are offered for every band, on the same wavelength axis (labels on the model page; identical axes in the two RVS downloads) (VERIFIED). A low-resolution SED (flux at 10 pc over the whole spectrum) is offered separately (VERIFIED).
- Since March 2025 the calibrated spectra of recent models are computed directly; for older models they are the normalised spectra times the SED continuum, with percent-level flux inconsistencies (powrgrid1.php, "Calibrated line spectra improved") (VERIFIED).

### 1.6 File format and download route

- **Format**: two-column ASCII, no header, wavelength (A) and normalised flux or log10 F_lambda (VERIFIED). File names `<grid>_<model>_line.txt` or `<grid>_<model>_line_calib.txt` (Content-Disposition header) (VERIFIED). Options: `.txt`, `.tgz`, `.zip`; the `.tgz` holds the single `.txt` (VERIFIED).
- **Per-model route**: the model page submits a form by HTTP POST to `https://www.astro.physik.uni-potsdam.de/PoWR/download.php` with fields `content=specdl`, `grid=<GRID>`, `model=<TT-GG>`, `datatype=line|line_calib|sed`, `wvlb=0..4` (band index), `start`, `end`, `dlformat=txt|tgz|zip`. The same request by POST returns the file; by GET it returns HTTP 200 with an empty body (Content-Length: 0) (VERIFIED). The route is therefore deterministic and scriptable by POST, with no session, cookie or token (VERIFIED for the requests made), but it has no stable GET URL and is not a documented API (VERIFIED: no API documentation found on the site).
- **Per-grid route**: after selecting any model, a "Start grid download" button compiles the selected product for all models of the grid on the server (`ajax.php`, `content=griddl`, progress polled with `content=gridprogress`) and then serves it by GET as `download.php?content=file&file=<name>`; only `.tgz` or `.zip` are allowed and the page warns of long run times (model page source; Hainich et al. 2019, Sect. 3.2) (VERIFIED from page code, not executed).
- **Model parameter tables**: `https://www.astro.physik.uni-potsdam.de/PoWR/isoplots/<grid>/parameters.txt` (lower-case grid key, e.g. `smc-ob-vd3`) (VERIFIED).
- **Sizes**: SMC-OB-I 30-40, full Visual band, normalised: 81,371 points, 2,359,759 bytes as `.txt`, 538,904 bytes as `.tgz`; 8300-8900 A: 140,621 bytes (VERIFIED). A Vd3 model has about 1.4 times more points (6,820 against 4,884 points in 8300-8900 A) (VERIFIED), hence about 3.3 MB per Visual band (LIKELY). One normalised Visual band for a whole grid is then about 0.46 GB uncompressed and 0.1 GB compressed for the fixed-Mdot grids, about 0.8 to 1.0 GB uncompressed for the Vd3 grids (LIKELY, extrapolated); the RVS band alone is about 0.12 MB per model (LIKELY).
- **Zenodo copy of the Vd3 grids**: record 10.5281/zenodo.18173695 (v2, 2026-01-07, D. Pauli), one file "PoWR Vd3-Grids.zip" of 1.6 GB, md5 bf4c426b73d91e39a946b5769aa8f67b, licence CC BY 4.0, described as "Normalized UV and optical spectra of the PoWR Vd3 grids" (record page) (VERIFIED). Zenodo cannot list the archive ("Too many files") and the API refused the request (HTTP 403); its internal layout and whether it contains the post-2025-12-15 corrected spectra are UNVERIFIED. Pauli et al. (Sect. 2.3) "strongly advise using the model spectra from the PoWR homepage" (VERIFIED).

### 1.7 Known defects

- Feb. 2021: H I Paschen 3-16 (about 8502 A) shifted redwards by 2.4 A "in all model spectra with fixed log M or log Q"; S IV 1062-1073 A missing in the same grids (powrgrid1.php, older notes) (VERIFIED as stated). Measured: the P16 minimum lies at 8502.48 A in OB-I 20-30 and 8502.43 A in GAL-OB-Vd3 20-30 (air value 8502.48 A, so not shifted there); in SMC-OB-I 30-40 no minimum is present at 8504.9 A, but minima at 8500.4 and 8501.9 A are unexplained (VERIFIED measurement; status of the defect in LMC-OB-I and SMC-OB-I/II/III UNVERIFIED). The line lies inside the RVS band.
- Dec. 2025: in all Vd3 grids hydrogen lines were under-broadened by pressure; corrected spectra online since 2025-12-15. The same defect affects the NIR, MIR and LWIR bands of the other OB grids, with recalculation pending (powrgrid1.php) (VERIFIED as stated). The Visual band of the fixed-Mdot grids is not named as affected (VERIFIED as stated).

### 1.8 Licence and citation

- The PoWR site states no licence or terms of use; it has only a "How to cite the grids and models" list (powrgrid1.php; no match for licence, copyright or terms in the index, model and detail pages) (VERIFIED).
- Citations requested for the OB grids: Pauli et al. 2026, A&A 714, A207 (doi 10.1051/0004-6361/202556876, Crossref) and Hainich et al. 2019, A&A 621, A85 (doi 10.1051/0004-6361/201833787, Crossref); for the code: Grafener, Koesterke & Hamann 2002, A&A 387, 244; Hamann & Grafener 2003, A&A 410, 993; Sander et al. 2015, A&A 577, A13 (VERIFIED). The arXiv version of Pauli et al. carries CC BY 4.0 (arXiv page) (VERIFIED); this applies to the paper, not to the PoWR web data.

### 1.9 Lower Teff limit and the range 10,000 to 15,000 K

- Every PoWR OB grid starts at 15 kK; PoWR offers no OB or B-star model between 10 and 15 kK (parameter files) (VERIFIED).
- No explicit lower Teff limit of non-LTE validity is stated in Hainich et al. (2019) or Pauli et al. (2026). Hainich et al. (Sect. 3) describe the grids as being for "early B-type and O-type stars"; Pauli et al. (Sect. 2) note that the code has been used for hot stars "(T >~ 15 kK)" (VERIFIED).

## 2. POLLUX database

### 2.1 Database, licence and citation

- POLLUX (https://pollux.oreme.org/, LUPM, Montpellier) distributes synthetic spectra from ATLAS12, CMFGEN, MARCS, PHOENIX and STAGGER; current collections: 1 ATLAS12, 16 CMFGEN, 3 MARCS, 1 PHOENIX, 3 STAGGER (collections page) (VERIFIED).
- Terms: "All Pollux data are distributed under the CC-BY 4.0 license"; publications must cite Palacios et al. 2010, A&A 516, A13, and include the acknowledgment sentence given on the home page (home page) (VERIFIED). Each download contains a README naming the producer paper to be cited; for OB-SMC-24: Marcolino, Bouret, Martins & Hillier 2024 (README_OB-SMC-24.txt) (VERIFIED). That paper (A&A 690, A318, doi 10.1051/0004-6361/202451540) is itself CC BY 4.0 (Crossref licence record) (VERIFIED).

### 2.2 Collection OB-SMC-24

Producer and paper: computed by F. Martins (LUPM) (collection page; header keywords `author_atm`, `author_synth`) and published as the SMC grid of Marcolino et al. 2024, A&A 690, A318 (header `ref3`; README; Crossref) (VERIFIED). Code CMFGEN 2014.6 with CMF_FLUX; synthesis date 2024-06-12 in the sampled header (VERIFIED). Added to POLLUX in the release of 2024-06-24 (news page) (VERIFIED).

| Item | Value | Source | Status |
|---|---|---|---|
| Models | 305 per spectral range (UV, VIS, IR), 915 spectra; SED collection 305 | `/search/` listing; collections page | VERIFIED |
| Teff | 23,000-55,000 K, 25 values: 23, 25, 27, 29, then 31-47 kK in 1 kK steps, then 49, 51, 53, 55 kK | listing; Marcolino et al. Sect. 2.2 | VERIFIED |
| log g | 2.5-4.5, step 0.1, no internal holes | listing | VERIFIED |
| log g per Teff | 23 kK: 2.5-4.5; 25: 2.7-4.5; 27: 2.8-4.5; 29: 2.9-4.4; 31: 3.0-4.4; 32-39: 3.2-4.4 (33 kK: 3.3-4.4); 40-41: 3.3-4.4; 42-43: 3.4-4.4; 44-47: 3.5-4.4; 49: 3.6-4.4; 51: 3.7-4.4; 53: 3.9-4.4; 55: 4.0-4.3 | listing | VERIFIED |
| Grid construction | first log g = rounded ZAMS value of Geneva tracks; each 0.1 dex decrease in log g raises log L by 0.1 dex (constant mass) | Marcolino et al. Sect. 2.2 | VERIFIED |
| Metallicity | 1/5 Zsun (paper); [Fe/H] = -0.73 (POLLUX listing, header Fe = 6.77); user guide Table 6 gives -0.80 and Z = 0.0022 | paper abstract; listing; guide | VERIFIED, inconsistent labels |
| Helium | He/H = 0.085 by number (header log eps(He) = 10.93) | Sect. 2.2; header | VERIFIED |
| Wind | Vink et al. (2001) Mdot at the grid metallicity; v_inf = 3.0 v_esc; beta = 1.0; no clumping, no X-rays (header f_inf = 1.0) | Sect. 2.1-2.2; header | VERIFIED |
| Microturbulence | paper: fixed 10 km/s in the atmosphere; formal solution from about 10 km/s to about 0.1 v_inf. Sample header: atmosphere `turbvel = 20`, synthesis linear law 10 to 169 km/s. Listing: turbvel 20 km/s for 304 of 305 models | Sect. 2.1-2.2; header; listing | VERIFIED, inconsistent |
| Spectral ranges | UV 900-3000 A, VIS 3000-12000 A, IR 12000-25000 A; SED 50-250,000 A at R = 10,000 | collections page; user guide Table 1 and Sect. 3.2 | VERIFIED |
| VIS file measured | 3000.00-11999.94 A, 207,669 points, no gaps | sample file | VERIFIED |
| RVS band 8350-8850 A | covered (VIS) | sample file | VERIFIED |
| Blue optical 3800-5000 A | covered (VIS) | sample file | VERIFIED |
| Resolution | "> 81 000" | collections page; guide Table 1 | VERIFIED as stated |
| Sampling (measured) | wavelengths printed to 0.01 A; step 0.02 A at 3000 A rising to 0.08 A at 12000 A; median velocity step 1.8-2.3 km/s (lambda/d lambda 1.3-1.6E5) | sample file | VERIFIED |
| Convolution | intrinsic; users add rotational and instrumental broadening | Marcolino et al. Sect. 2.3 | VERIFIED |
| Columns | wavelength (A), absolute flux (erg cm^-2 s^-1 A^-1), normalised flux | header; guide Sect. 3.2 | VERIFIED |
| Wavelength medium | header says air; the data are in vacuum (Sect. 2.4) | header; measured | VERIFIED contradiction |
| Flux scale | surface flux (Sect. 2.4); the paper's "observer at 1 kpc" default does not apply to the POLLUX files | measured | LIKELY |
| Archive | `OB-SMC-24.zip`, 659,709,556 bytes (629.15 MiB) | HTTP HEAD | VERIFIED |

### 2.3 Collection OB-LMC-24

Produced by J.-C. Bouret (LAM) (collections page) and published as the LMC grid of Marcolino et al. 2024 (VERIFIED). 272 models per range (VIS listing) (VERIFIED); Teff 23,000-55,000 K in 25 values (23, 25, 27, 29-45 in 1 kK steps, 47, 49, 51, 53, 55 kK) and log g 2.6-4.4, step 0.1 (listing) (VERIFIED); [Fe/H] = -0.3, Z = 1/2 Zsun (listing; paper abstract) (VERIFIED); file names carry f_inf = 1.0 (unclumped) and v_cl = 30 (listing) (VERIFIED); turbvel 10 km/s for 260 models, 15 for 10, 20 for 2 (listing) (VERIFIED). Archive `OB-LMC-24.zip`, 610,603,096 bytes (HEAD) (VERIFIED). Marcolino et al. report 606 models and 26 LMC temperatures (abstract; Sect. 2.2) (VERIFIED), while POLLUX holds 305 + 272 = 577 per range and 25 LMC temperatures (VERIFIED); the missing 29 models are unexplained (UNVERIFIED).

### 2.4 Other POLLUX collections with O or B stars

| Collection | Content | Teff | Relevance | Status |
|---|---|---|---|---|
| CMFGEN-SPEC (with CMFGEN-SED) | spectra along evolutionary tracks, irregular (Teff, log g); 424 VIS spectra (1,276 over UV, VIS, IR); [Fe/H] 0.0 or -0.01 (133 VIS), -0.73 (131), -1.48 (160); papers Martins & Palacios 2017 (Zsun), 2021 (A&A 645, A67), 2022 (1/30 Zsun), Martins et al. 2013 (A&A 560, A16); 144 duplicated (Teff, log g, Z) entries; VIS 3000-12500 A with 950,001 points (versions V6, V8) or 3000-11999.94 A with 207,669 points (V9B); archive 659,786,996 bytes | 12,020-63,880 K | not a regular grid; 7 VIS spectra below 15 kK (12,020-14,960 K, log g 2.15-2.53, near solar) and 44 between 15 and 23 kK | VERIFIED (listing, headers, HEAD) |
| VMS-ZSMC, VMS-Z0p1Zsun, VMS-Z0p01Zsun, VMS-ZLMC (+ SED) | very massive stars, Martins et al. 2025 (A&A 698, A262) | about 20,580-85,052 K | the listed "log g" 6.38-6.90 are luminosities; not usable as a Teff-log g grid | VERIFIED (collections page, news) |
| WR, WR-SED | Wolf-Rayet stars | T* 33,780-74,300 K | not relevant | VERIFIED |
| POPSYCLE | ATLAS12 and SYNTHE, LTE, globular-cluster abundances, [alpha/Fe] = +0.4, Y = 0.256 or 0.300, VIS 2900-10100 A, R > 295,000 | 3,800-14,000 K | the only POLLUX spectra between 10 and 14 kK on a grid, but LTE and cluster-specific | VERIFIED (collections page; guide Table 6) |

The 2010 release contained ATLAS12 and SYNSPEC spectra for 7,000-15,000 K and CMFGEN spectra for 27,500-49,091 K, and stated that it included no early-B spectra (Palacios et al. 2010, Sects. 2, 3.3, 3.4, read through a summary of the ar5iv text) (LIKELY). The 7,000-15,000 K ATLAS12/SYNSPEC set is absent from the current collection list; the user guide (V13, Sect. 5.1) announces ATLAS data "to fill the gap of warm stellar spectra" as future work (VERIFIED).

### 2.5 Wavelength medium, sampling and flux scale of OB-SMC-24 (measured)

The VIS spectrum of model `C_s34000g3.30z-0.73...Mdot-6.36Vinfty1676...` (Teff 34,000 K, log g 3.30) was downloaded and measured (VERIFIED):

- **Medium**: absorption centroids lie within -0.15 to +0.01 A of vacuum wavelengths and +1.1 to +2.3 A from air: He I 4026.19 (air) at +1.122 A from air and -0.016 A from vacuum; He I 4713.15: +1.287, -0.032; He I 4921.93: +1.349, -0.025; He II 4199.83: +1.127, -0.056; He II 4541.59: +1.202, -0.072; H delta: +1.169, +0.012; N III 4097.33: +1.146, -0.010; He I 8776.77: +2.285, -0.126; P12: +2.280, -0.123; P14: +2.216, -0.146. The data are in vacuum although the header keyword `column1` reads "air wavelength". The same check on PoWR (Sect. 1.4) recovers air, so the method separates the two media.
- **Sampling**: the step is quantised by the 0.01 A print precision (0.02, 0.03, 0.04 A ...), so individual steps jitter by up to 0.005 A (0.5 km/s at 3000 A). The POLLUX guide (Table 1 note) states that Delta lambda is constant over the domain; the measured step increases fourfold from 3000 to 12000 A (contradiction).
- **Flux scale**: continuum flux (column 2 divided by column 3) divided by pi B_lambda(34,000 K) is 0.99 at 3000 A, 0.97 at 3600 A, 1.06 at 4000 A, 1.08 at 5000 A, 1.09 at 6000 A, 1.10 at 8000 A, 1.14 at 10,000 A, 1.15 at 11,990 A, i.e. column 2 is the emergent flux per unit stellar surface (LIKELY).
- **Line widths**: FWHM of He I 4713 and 4922 are 29 and 36 km/s, consistent with unconvolved profiles (VERIFIED measurement).
- **File size**: the `.spec` file is 5,426,704 bytes uncompressed (the guide, Table 4, says 8 MB) and 1,121,892 bytes deflated (VERIFIED).

### 2.6 Download routes

- **Whole collection**: the collections page opens a dialog whose form POSTs only a CSRF token to `/collections/<NAME>/download/` (page source) (VERIFIED). The same URL also answers a plain HTTP HEAD, without cookie or token, with `200 OK`, `Content-Type: application/zip`, `Content-Disposition: attachment; filename="OB-SMC-24.zip"`, `Content-Length: 659709556` (VERIFIED). A plain GET of `https://pollux.oreme.org/collections/OB-SMC-24/download/` therefore serves the archive at a stable URL (LIKELY; the body was not downloaded). Byte ranges are not supported: a range request was answered with the full length and status 200 (VERIFIED). Other archives: OB-LMC-24 610,603,096 bytes; OB-SMC-24-SED 351,896,400 bytes; CMFGEN-SPEC 659,786,996 bytes (HEAD) (VERIFIED). The archive layout is UNVERIFIED; a single-spectrum download (next item) suggests one nested zip per spectrum plus a README (LIKELY).
- **Single spectrum**: POST with CSRF cookie and token to `/spectra/<key>/download/`, field `format=flat|fits|xml|bintable.xml`; GET or HEAD return HTTP 500 (VERIFIED). The flat download is `spectrum.zip` (1,126,354 bytes for the sample) containing `<name>.spec.flat.zip` (with `<name>.spec` data and `<name>.spec.txt` header) and `README_OB-SMC-24.txt` (VERIFIED).
- **Header only**: GET `/spectra/<key>/header/` returns the header as HTML without token (VERIFIED).
- **Model list**: POST to `/search/` with `req_type=spectra_list`, `collection`, `spec_range`, `model_type=s`, `spec_type=spec`, `model_atmosphere=CMFGEN` and a CSRF token returns JSON with keys and parameters; GET `/search/?req_type=collections` and `/search/?req_type=min_max` return collection metadata and parameter ranges (VERIFIED).
- **VO access**: POLLUX is registered as an SSAP service, `ivo://ov-gso/ssap/pollux` (user guide Sect. 3.4) (VERIFIED as stated); the endpoint was not tested (UNVERIFIED).

### 2.7 Lower Teff limit and the range 10,000 to 15,000 K

- OB-SMC-24 and OB-LMC-24 start at 23,000 K; Marcolino et al. (Sect. 2.2) give coarser 2 kK steps near both ends because fewer ULLYSES targets are expected there, and state no non-LTE validity limit (VERIFIED).
- Palacios et al. (2010, Sect. 3.3) applied CMFGEN to stars hotter than 25,000 K (LIKELY, via summary).
- Between 10,000 and 15,000 K, POLLUX offers only the 7 irregular CMFGEN-SPEC supergiant spectra (12,020-14,960 K) and the LTE POPSYCLE grid (up to 14,000 K, cluster abundances) (VERIFIED).

## 3. Departures from the stated beliefs and between sources

1. OB-SMC-24 does not cover 3850-4650 A only: its VIS spectra span 3000.00-11999.94 A (207,669 points), and the collection also holds UV (900-3000 A) and IR (12000-25000 A) cuts. The RVS band is covered (VERIFIED).
2. OB-SMC-24 has a stable download URL: `https://pollux.oreme.org/collections/OB-SMC-24/download/` answers HEAD with the zip (659,709,556 bytes) without form, cookie or token (VERIFIED for HEAD). "629 MB" is 629.15 MiB, i.e. 659.7 MB (VERIFIED).
3. OB-SMC-24 wavelengths are vacuum although the header says air (VERIFIED, measured).
4. OB-SMC-24 starts at 23,000 K as believed, but with 2 kK steps up to 31 kK and above 47 kK (VERIFIED).
5. POLLUX holds 577 of the 606 Marcolino et al. models per range (VERIFIED).
6. The POLLUX guide's constant-Delta-lambda statement and 8 MB file size do not match the measured file (VERIFIED).
7. PoWR now has, besides Hainich et al. (2019), the Vd3 grids of Pauli et al. (2026) at four metallicities and a recalculated OB-I (2026-01-06) (VERIFIED). PoWR Visual-band spectra are in air, UV and IR in vacuum (VERIFIED).
8. PoWR sampling is 4.3 or 3.1 km/s depending on the grid family, not the "R = 160,000" of Hainich et al. (VERIFIED).
9. PoWR microturbulence values differ between Hainich et al. (arXiv v1), Pauli et al., the site table and the parameter files (VERIFIED inconsistency).

## 4. Consequences for albireo label grids

- Neither source covers 10,000-15,000 K with non-LTE models on a grid; PoWR starts at 15 kK, the POLLUX OB grids at 23 kK (VERIFIED).
- PoWR grids at 15-18 kK reach only log g 3.0-4.0, so late-B dwarfs are not covered (VERIFIED limits).
- Both sources cover the RVS band and the blue optical at R >= 70,000 (VERIFIED).
- Packaging requires resampling (PoWR: per-model axes; POLLUX: 0.01 A-rounded axis), a medium conversion for one of the two (PoWR air, POLLUX vacuum), and a decision on the inconsistent POLLUX metallicity labels (-0.73 or -0.80) (VERIFIED facts, LIKELY consequences).
- Licences: POLLUX and the Zenodo copy of the Vd3 grids are CC BY 4.0; the PoWR web data carry no stated licence (VERIFIED), so redistribution of PoWR-derived files needs the authors' permission or reliance on the Zenodo record (LIKELY).

## Sample files

| Directory under `scratchpad\powr_pollux_sample` | Content | Bytes |
|---|---|---|
| dl2_post_rvs | PoWR SMC-OB-I 30-40, normalised, 8300-8900 A | 140,621 |
| dl3_post_blue | PoWR SMC-OB-I 30-40, normalised, 4000-4700 A | 324,916 |
| dl4_post_rvs_calib | PoWR SMC-OB-I 30-40, calibrated, 8300-8900 A | 140,621 |
| dl5_post_fullvis | PoWR SMC-OB-I 30-40, normalised, 3099-9997 A, txt | 2,359,759 |
| dl6_post_fullvis_tgz | same, tgz | 538,904 |
| dl7_OB-I_20-30, dl7_GAL-OB-Vd3_20-30, dl7_LMC-OB-Vd3_40-40 | PoWR normalised, 8300-8900 A | 141,636; 197,780; 194,967 |
| dl8_pollux_obsmc_vis | POLLUX OB-SMC-24, Teff 34,000 K, log g 3.30, VIS, flat zip | 1,126,354 |
| dl10_pollux_guide | POLLUX user guide V13 | 8,441,308 |
| params | PoWR parameters.txt for ten grids | 1.0 MB in total |

## Sources

- PoWR grid index: https://www.astro.physik.uni-potsdam.de/PoWR/powrgrid1.php
- PoWR model selection, e.g.: https://www.astro.physik.uni-potsdam.de/PoWR/powrgrid2.php?type=ob&grid=SMC-OB-I
- PoWR model page, e.g.: https://www.astro.physik.uni-potsdam.de/PoWR/powrgrid3.php?grid=SMC-OB-I&model=30-40
- PoWR download endpoint (POST): https://www.astro.physik.uni-potsdam.de/PoWR/download.php
- PoWR band and option fragments (POST): https://www.astro.physik.uni-potsdam.de/PoWR/ajax.php
- PoWR JavaScript: https://www.astro.physik.uni-potsdam.de/PoWR/powrscriptbib.js
- PoWR grid details: https://www.astro.physik.uni-potsdam.de/PoWR/details_mwob2025models.php, https://www.astro.physik.uni-potsdam.de/PoWR/details_gal-ob-vink-models.php, https://www.astro.physik.uni-potsdam.de/PoWR/details_lmc-ob-vink-models.php, https://www.astro.physik.uni-potsdam.de/PoWR/details_smc-ob-vink-models.php, https://www.astro.physik.uni-potsdam.de/PoWR/details_subsmc-ob-vink-models.php, https://www.astro.physik.uni-potsdam.de/PoWR/details_lmcob2017models.php, https://www.astro.physik.uni-potsdam.de/PoWR/details_smcob-i-2016models.php, https://www.astro.physik.uni-potsdam.de/PoWR/details_smcob-ii-2016models.php, https://www.astro.physik.uni-potsdam.de/PoWR/details_smcobiiimodels.php
- PoWR parameter files: https://www.astro.physik.uni-potsdam.de/PoWR/isoplots/ob-i/parameters.txt (and `ob-i-2018`, `lmc-ob-i`, `smc-ob-i`, `smc-ob-ii`, `smc-ob-iii`, `gal-ob-vd3`, `lmc-ob-vd3`, `smc-ob-vd3`, `subsmc-ob-vd3`)
- Hainich et al. 2019, A&A 621, A85, arXiv v1: https://arxiv.org/pdf/1811.06307
- Pauli et al. 2026, A&A 714 (A207 per PoWR site), arXiv: https://arxiv.org/abs/2608.25003 and https://arxiv.org/html/2608.25003v1
- Zenodo record of the Vd3 grids: https://zenodo.org/records/18173695 (doi 10.5281/zenodo.18173695)
- Crossref records: https://api.crossref.org/works/10.1051/0004-6361/201833787, https://api.crossref.org/works/10.1051/0004-6361/202451540, https://api.crossref.org/works/10.1051/0004-6361/200913932, https://api.crossref.org/works?query.bibliographic=Potsdam+Wolf-Rayet+stellar+atmosphere+grids+of+OB-type+stars
- POLLUX home page (licence, citation): https://pollux.oreme.org/
- POLLUX collections: https://pollux.oreme.org/collections/
- POLLUX news: https://pollux.oreme.org/news/
- POLLUX search API: https://pollux.oreme.org/search/?req_type=collections, https://pollux.oreme.org/search/?req_type=min_max, https://pollux.oreme.org/search/ (POST)
- POLLUX collection archive: https://pollux.oreme.org/collections/OB-SMC-24/download/
- POLLUX spectrum header, sample: https://pollux.oreme.org/spectra/C_s34000g3.30z-0.73t10.0_a0.00c0.02n0.02o0.02_Mdot-6.36Vinfty1676beta1.0finfty1.0vcl100.0_VIS_V12.spec/header/
- POLLUX JavaScript: https://pollux.oreme.org/static/polluxwebapp/js/explore.js
- POLLUX user guide V13: https://pollux.oreme.org/files/usersguide/versions/USERGUIDE_V13.pdf
- Marcolino et al. 2024, A&A 690, A318, arXiv: https://arxiv.org/abs/2408.10364 and https://arxiv.org/html/2408.10364v1
- Palacios et al. 2010, A&A 516, A13, arXiv: https://ar5iv.labs.arxiv.org/html/1003.4682
