# BOSZ 2024 at the hot end, and LTE errors for B stars at 10,000-16,000 K

Prepared 2026-12-16 for the planned albireo BOSZ 2024 box (ATLAS9 atmospheres,
10,000-16,000 K, 4000-7000 Angstrom and 8350-8850 Angstrom in air, R = 20,000).
Archive coverage is measured separately and is not repeated here.

Status tags: **VERIFIED** (read in the primary source, or read directly in the
source code or data file named), **LIKELY** (inferred from primary material, or
read only in a search-engine extract of a primary abstract, or a secondary
citation), **UNVERIFIED** (not checked, or an inference made here). Statements
labelled "inference" are reasoning by the author of this note, not results from
the literature. Direct quotation is limited to one short fragment; everything
else is paraphrase with section, table or figure numbers.

No file in the repository other than this note was modified. Synple and Synspec
sources were read as text from GitHub (callendeprieto/synple, master branch,
last commit 2026-12-10); no spectra were downloaded.

---

## 0. Corrections to premises in the request

| Premise | Correction | Status |
|---|---|---|
| BOSZ 2024 spectra are SYNTHE spectra | BOSZ 2024 is synthesised with **Synspec** (Hubeny et al. 2021) through the Synple wrapper, in LTE (Meszaros et al. 2024, Sect. 3.1; HLSP README, "2024 Version"). SYNTHE was the code of the legacy 2017 grid (Meszaros et al. 2024, Sect. 1). The hydrogen and helium treatment is therefore Synspec's, not SYNTHE's. | **VERIFIED** |
| Hydrogen recomputation dated 2025-09-25 | The README and the MAST page both date the update **2025 Sept. 24**. | **VERIFIED** |
| The 2025 recomputation concerns the hydrogen lines in the optical or RVS bands | It does not. The defect was an eight-level H atom that left out hydrogen lines **above 5.8 micron**; the README states that 50 nm to 5.8 micron was unaffected. The second fix (OH+ partition function) concerns models **below 6500 K** only. | **VERIFIED** (README text) |
| Fremat et al. 2023, A&A 674, A8 describes ESP-HS | A&A 674, A8 is the RVS **line-broadening (vbroad)** paper. ESP-HS is documented in the Gaia DR3 online documentation (Sect. 11.3.8, with libraries in Sects. 11.2.3 and 11.2.4) and in Fouesneau et al. 2023 (A&A 674, A28, Sect. 3.2.1). | **VERIFIED** |
| Auer and Mihalas 1969-1973 cover hydrogen in B stars | Their 1969-1972 series (ApJ 156, 157; 157, 681; 158, 641; 160, 233; 160, 1161; ApJS 24, 193) treats non-LTE atmospheres and the H and He spectra of O and early B stars. Hydrogen-line and continuum parameters in B stars are Mihalas 1972 (ApJ 176, 139, single author). He I in B stars is Auer and Mihalas 1973 (ApJS 25, 433; the ADS title carries a typo, "H II" for "He I"). | **VERIFIED** (Mihalas bibliography, LANL; OSTI record) |
| Nieva and Przybilla 2007 and Lanz and Hubeny 2007 cover the albireo range | Nieva and Przybilla 2007 validate their method for 20,000-35,000 K (Sect. 7); BSTAR2006 starts at 15,000 K (Lanz and Hubeny 2007, Sect. 4). Neither covers 10,000-15,000 K. | **VERIFIED** |

---

## 1. BOSZ 2024 at the hot end (question A)

Primary sources: Meszaros et al. 2024, A&A 688, A197 (arXiv:2407.10872v2,
HTML version read); HLSP README `hlsp_bosz_bosz_sim_all_all_v1_readme.txt`
(read in full as plain text); MAST page https://archive.stsci.edu/hlsp/bosz.

### 1.1 Synthesis code, atmospheres and line data

- Synthesis: Synspec via Synple, LTE for all spectra (Sect. 3.1); Synple can
  handle non-LTE input but was not used that way. **VERIFIED**
- Hot atmospheres: ATLAS-APOGEE ATLAS9 grid of Meszaros et al. 2012, plane
  parallel, microturbulence 2 km/s, Asplund et al. 2005 solar mixture
  (Sect. 2.1). **VERIFIED**
- Atomic line list: Kurucz 2017 list with van der Waals updates of Allende
  Prieto et al. 2018 (Sect. 3.1). **VERIFIED**
- Continuous opacity: bound-free H-, H I, H2+, CH, OH and the first two
  ionisation stages of He, C, N, O, Na, Mg, Al, Si, Ca, Fe; free-free H-, H2+,
  He- (Sect. 3.1). **VERIFIED**
- Wavelengths in air above 200 nm, vacuum below (Sect. 3.1). **VERIFIED**
- The paper does not mention Paschen lines, He I lines, the Ca II triplet or
  Gaia RVS (keyword search of the HTML text). **VERIFIED** (absence)

### 1.2 Teff and log g limits (Table 2)

Meszaros et al. 2024, Table 2 and Sect. 2.1; identical ranges on the MAST page.
log g step 0.5 dex everywhere. **VERIFIED**

| Atmosphere | Teff range (K) | Teff step (K) | log g range | Spectra (Table 2) |
|---|---|---|---|---|
| MARCS | 7250-8000 | 250 | 2.0-5.0 | 36,528 |
| ATLAS9 | 7500-12,000 | 250 | 2.0-5.0 | 178,752 |
| ATLAS9 | 12,500-16,000 | 500 | 3.0-5.0 | 53,760 |

Consequences for the albireo box (inference from the table): from 12,500 K
upward the grid has no node below log g = 3.0, so B giants with log g < 3 are
off-grid above 12,000 K; the Teff step doubles at 12,000 K. The README gives
the upper limit 16,000 K and the plane-parallel ATLAS9 token `ap`.
**VERIFIED** (table), inference (consequences)

The legacy 2017 grid (SYNTHE, LTE) reached 30,000 K, with log g 4-5 at
21,000-30,000 K (MAST page). **VERIFIED**

### 1.3 Reason for the 16,000 K limit

Meszaros et al. 2024, Sect. 2.1: hotter models are omitted "due to the lack of
the necessary NLTE effects in ATLAS9". The same section notes that Bohlin et
al. (2022) replaced BOSZ models with non-LTE models for the hottest stars.
The Conclusions repeat that the hottest spectra are 16,000 K ATLAS9 models.
**VERIFIED**

### 1.4 Hydrogen lines: broadening, high series members, jumps

What the paper states:

- Stark broadening of hydrogen lines from Tremblay and Bergeron (2009)
  (Sect. 3.1). Nothing else on hydrogen-line physics: no level count, no
  occupation probability, no series-limit treatment (Sect. 3.1). **VERIFIED**
- Against the 2017 grid, the 10,000 K and 16,000 K spectra change by up to
  10-15 percent near the Balmer jump (360-400 nm) and near the Paschen jump
  (850-900 nm), attributed to changes in continuous opacity; the
  hydrogen-line discrepancy in the infrared falls to at most 5-7 percent
  (Sect. 4.1, Fig. 5, solar composition, log g 4.5, R = 5000). The 850-900 nm
  interval overlaps the RVS box. **VERIFIED**

What Synspec 54 and Synple do (read in the source; that BOSZ ran exactly this
configuration is **LIKELY**, because the paper names Synple and Tremblay and
Bergeron 2009, and the files below predate the BOSZ 2024 computation):

- Synple's `write55` writes the Synspec switches IHYDPR = 2, IHE1PR = 1,
  IHE2PR = 1 by default (synple.py, `write55`, argument `hydprf=2`).
  **VERIFIED** (code)
- IHYDPR = 2 makes Synspec read `data/tremblay.dat` (synspec54.f, HYDINI).
  The Synspec guide describes this file as the extended Tremblay and Bergeron
  set (Hubeny et al. 2021, Sects. 2.5.1 and 5.1). Parsing the file headers
  gives tabulated profiles for Lyman n = 2-21, **Balmer upper n = 3-22,
  Paschen upper n = 4-22**, Brackett upper n = 5-14. The file was last changed
  in the Synple repository on 2021-06-20. **VERIFIED** (data file)
- In the RVS box (air, computed from the Rydberg formula): P12 8750.5,
  P13 8665.1, P14 8598.4, P15 8545.4, P16 8502.5, P17 8467.3, P18 8438.0,
  P19 8413.4, P20 8392.5, P21 8374.5, P22 8359.1 Angstrom; P11 (8862.8) and
  P23 (8345.6) fall just outside 8350-8850. Every Paschen line in the box is
  therefore within the tabulated set. Paschen limit 8203.6 Angstrom (air),
  146 Angstrom blueward of the box. In 4000-7000 Angstrom the Balmer lines are
  Hdelta (4101.8) to Halpha (6562.9), all tabulated. **VERIFIED**
  (computation, wavelengths to 0.1 Angstrom)
- Higher series members: routine HYDLIN sums, for the Paschen series, upper
  levels from n = 4 to n = 43 (lower level + 40); for the Balmer series up to
  roughly n = 40 + 3, plus 5 when log g > 3. Upper-level populations beyond the
  explicit levels are LTE populations multiplied by Hummer and Mihalas (1988)
  occupation probabilities (function WNHINT; routine comment cites Hummer and
  Mihalas, ApJ 331, 794). **VERIFIED** (code)
- Hydrogen model atom of the Synple default atom set (`ap18`): `data/h1s.dat`
  with eight explicit levels (n = 1-8) and a ninth merged level whose
  cross-section is a sum over occupation-probability-weighted upper levels
  (SGMERG). This matches the README's description of the published 2024
  spectra as computed with an eight-level H atom. **VERIFIED** (file),
  **LIKELY** (identity with BOSZ)
- Balmer and Paschen jumps: in `h1s.dat` the bound-free transitions from
  n = 1, 2, 3 carry photoionisation mode 5, for which Synspec multiplies the
  cross-section by the dissolved fraction (routine DWNFR1, Hubeny, Hummer and
  Lanz 1994 pseudo-continuum). The Balmer and Paschen edges are therefore
  rounded by level dissolution rather than sharp. **VERIFIED** (code and file),
  **LIKELY** (BOSZ)
- Lines without a table entry fall back to Synspec's approximate Stark
  treatment (Hubeny et al. 1994), which is the IHYDPR = 0 default (Hubeny et al.
  2021, Sect. 2.5.1). In the two albireo bands no hydrogen line needs this
  fallback. **LIKELY** (fallback path not traced line by line)

### 1.5 Helium lines

- The paper lists He only among continuous opacity sources; He I lines are not
  discussed (Sect. 3.1). **VERIFIED** (absence)
- With IHE1PR = 1, Synspec reads `data/he1prf.dat`: He I 4471 from Barnard,
  Cooper and Smith (1974), He I 4026, 4387 and 4922 from Shamey (1969)
  (synspec54.f, HE1INI comment block and the line-selection code near
  4471, 4388, 4026, 4922 Angstrom). **VERIFIED** (code), **LIKELY** (BOSZ)
- He I 5876 and 6678 have no special profile in Synspec and are computed from
  the line list with Voigt profiles and the line-list damping. **LIKELY**
- The `ap18` atom set includes He I and He II with 14 explicit levels each for
  the continuum (synple.py, `write5`). **VERIFIED** (code)

### 1.6 Microturbulence

- Synthesis at 0, 1, 2 and 4 km/s (Sect. 3.3; README); the 2017 grid had 2 km/s
  only (Sect. 3.3). **VERIFIED**
- The ATLAS9 atmospheres themselves use 2 km/s for every model (Sect. 2.1), so
  the v0, v1 and v4 products are synthesis-side changes on a 2 km/s structure.
  **VERIFIED**

### 1.7 The 2024-10-25 known issues and the 2025-09-24 recomputation

README and MAST page (both read). **VERIFIED**

- Known issues posted 2024 Oct. 25: (1) OH+ wrongly included, giving too-strong
  molecular absorption at 300-450 nm and at 1 and 8 micron for models below
  6500 K; hotter models unaffected. (2) Eight-level H atom, so hydrogen lines
  above 5.8 micron missing; 50 nm to 5.8 micron unaffected.
- Update of 2025 Sept. 24: all models recomputed; a higher-level H atom now
  gives all hydrogen lines to 32 micron; the OH+ partition function corrected;
  users are advised to replace old downloads.
- No change of the Balmer or Paschen line treatment, of the Stark tables, of
  He I, or of the optical and RVS ranges is announced, and no temperature range
  other than "below 6500 K" (OH+) is named. For a 10,000-16,000 K box in
  4000-7000 and 8350-8850 Angstrom, neither documented defect applies.
  **VERIFIED** (README statements); byte-level equality of old and new hot
  spectra in these bands **UNVERIFIED**.
- Synple ships `h1s16.dat` and `h1_16lev2.dat` (16-level H atoms) beside
  `h1s.dat`; which one the recomputation used is **UNVERIFIED**.
- The README still carries, under "2024 Version", a stale note that the
  5.8-32 micron region is being recomputed. **VERIFIED**
- The albireo research note of 2026-09-09
  (`internal/research/2026-09-09-gaia-rvs-benchmark/research_bosz_korg.md`)
  recorded Last-Modified dates of 2025-04-03 and 2025-05-22 for two served
  spectra, so the files served now are probably the recomputed ones.
  **LIKELY**
- No erratum or corrigendum to A&A 688, A197 was found in a web search.
  **UNVERIFIED** (absence)

### 1.8 Comparisons of the hot models with observations

- Section 4.2 and Table 5 fit three CALSPEC stars with the old and new grids.
  The hottest is BD+60 1753 (A type): Teff 9480 K (old) and 9420 K (new),
  log g 3.75 in both; the largest Teff change among the three stars is 60 K.
  No chi-square values are given. Fig. 7 compares with STIS data; neither grid
  reproduces every ultraviolet feature. **VERIFIED**
- No B star, no hot-star line profile, no Balmer or Paschen profile comparison
  with observations appears in the paper. **VERIFIED** (absence)
- Section 3.4: MARCS and ATLAS9 agree to about plus or minus 0.5 percent in
  absolute flux at 8000 K between 350 and 1000 nm, apart from deep line cores.
  **VERIFIED**
- The 2017 grid was fitted to O, B, A, F, G stars observed with HST/STIS and
  compared with Castelli and Kurucz (2004) (README, "2017 Version").
  **VERIFIED**

---

## 2. Non-LTE effects for B stars at 10,000-16,000 K (question B)

### 2.1 Coverage of the literature

Most quantitative non-LTE work on hydrogen and helium in B stars is at
Teff >= 20,000 K (Nieva and Przybilla 2007, validated 20,000-35,000 K,
Sect. 7), starts at 15,000 K (BSTAR2006, Lanz and Hubeny 2007, Sect. 4;
Przybilla, Nieva and Butler 2011, 15,000-35,000 K, Sect. 1), or concerns BA
supergiants (Przybilla and Butler 2004). For metals (Mg, Si, Ca, He) the
Mashonkina group has computed non-LTE corrections for reference stars at
10,400 K (21 Peg), 12,700-12,800 K (HD 22136, pi Cet) and 17,500 K (iota Her).
No paper was found that fits LTE spectra to non-LTE spectra (or to stars) at
10,000-16,000 K and reports the resulting Teff and log g offsets for dwarfs and
giants. The statements below are therefore bounds and directions, with sources.
**VERIFIED** (scope of the papers read)

### 2.2 Overall adequacy of LTE

- Przybilla, Nieva and Butler 2011 (J. Phys. Conf. Ser. 328, 012015,
  arXiv:1111.1445): ATLAS9/SYNTHE (LTE), TLUSTY/SYNSPEC (non-LTE) and
  ATLAS9 + DETAIL/SURFACE (hybrid) compared for main-sequence stars and giants
  at 15,000-35,000 K. LTE and non-LTE atmospheric structures agree closely over
  the whole range, differing by about 1-2 percent in the outermost layers
  (Sect. 4, Fig. 2 at 22,000 K). Pure LTE modelling gives meaningful results on
  the main sequence up to about 22,000 K if the right indicators are used
  (Balmer wings and the He I lines 3867, 4121, 4437, 4713, 5016, 5048)
  (Sects. 4 and 5). Non-LTE effects set in quickly over 22,000-25,000 K
  (Sect. 4). **VERIFIED**
- Nieva and Przybilla 2007 (A&A 467, 295): LTE atmospheres are a still better
  description at lower Teff and higher gravity (Sect. 2); the ATLAS9 + SYNTHE
  "Padova" grid (Munari et al. 2005) gives hydrogen and helium profiles that
  may be used below about 22,000 K (Sect. 7). **VERIFIED**
- Lanz and Hubeny 2007 (ApJS 169, 83): continuum spectra differ little, while
  cores of strong lines and lines of minor ions are most affected; differences
  are reduced at higher gravity (Sect. 5.1). **VERIFIED**
- Huang and Gies 2006 (ApJ 648, 591): Hgamma fits with ATLAS9 LTE + SYNSPEC over
  10,000-30,000 K; non-LTE Balmer profiles differ significantly only above
  30,000 K (Sect. 2); non-LTE He abundance corrections from Lanz and Hubeny
  models were below 0.1 dex in most cases (Sect. 5.1). **VERIFIED**
- Xiang et al. 2022 (HotPayne, Kurucz ATLAS12/SYNTHE LTE, LAMOST): non-LTE
  strongly affects He and metal lines at all temperatures and hydrogen lines
  above about 25,000 K (Appendix C, Figs. C.1-C.2, comparison with PoWR).
  **VERIFIED** (arXiv:2108.02878); journal reference A&A 662, A66 **LIKELY**

### 2.3 Balmer lines (Hdelta to Halpha, 4000-7000 Angstrom)

- Vega (9550 K, log g 3.95): Balmer and Paschen lines well matched by LTE and
  practically identical to non-LTE (Przybilla and Butler 2004, Sect. 3.3).
  **VERIFIED**
- 20,000 K, log g 3.0: wings of the Balmer lines agree much better between
  LTE (ATLAS9 + SURFACE) and hybrid non-LTE than at higher Teff; line cores
  remain discrepant, increasingly from Hdelta to Halpha (Nieva and Przybilla
  2007, Sect. 5.2 item iii, Fig. 13). **VERIFIED**
- 20,000 K, log g 3.0 (BSTAR2006 vs Kurucz): non-LTE Balmer lines are broader
  and stronger, mainly from overpopulation of n = 2, so LTE analyses tend to
  overestimate log g from Balmer wings (Lanz and Hubeny 2007, Sect. 5.1,
  Fig. 7). No value in dex is given. **VERIFIED**
- Size of the log g error from Hgamma in LTE: up to about 0.2 dex for dwarfs at
  35,000 K, the largest effects at the highest Teff (Nieva and Przybilla 2007,
  abstract and Sect. 6; Przybilla et al. 2011, Sect. 4). **VERIFIED**
- 22,000 K (gamma Peg): good agreement of non-LTE and ATLAS9/SYNTHE Balmer
  profiles (Przybilla et al. 2011, Sect. 4). **VERIFIED**
- Verdict: LTE adequate for Balmer wings at 10,000-16,000 K and log g >= 3.
  Direction of the residual error: LTE overestimates log g. Expected size well
  below 0.1 dex, decreasing toward 10,000 K (inference from the 0.2 dex bound at
  35,000 K, the good wing agreement at 20,000-22,000 K and the LTE identity at
  Vega). **UNVERIFIED** (inference). The Halpha and Hbeta cores are the
  non-LTE-sensitive part and are the natural candidates for masking.

### 2.4 Paschen lines (P12-P22, 8350-8850 Angstrom)

- Vega: non-LTE deviations negligible for the Paschen series (Przybilla and
  Butler 2004, Sect. 3.3; Przybilla 2010, arXiv:1012.0605, Fig. 3 discussion).
  **VERIFIED**
- BA supergiants (eta Leo, A0 Ib, log g 2.0; beta Ori, B8 Ia, 12,000 K,
  log g 1.75): Paschen lines behave like the Brackett lines; for Pgamma and
  Brgamma, LTE line formation is ruled out (Przybilla and Butler 2004,
  Sect. 3.3, Fig. 9); Brackett equivalent widths change by a factor of about 2
  between LTE and non-LTE in beta Ori (Przybilla 2010, Fig. 4). Model-atom
  collision data dominate the infrared results (Przybilla and Butler 2004,
  Sect. 2.4). **VERIFIED**
- Paschen continuum: at log g 3.0 and 15,000-25,000 K the LTE-non-LTE
  difference in the Paschen continuum is smaller than in the Balmer continuum
  of the cooler models, because n = 3 is also overpopulated (Lanz and Hubeny
  2007, Sect. 5.1, Fig. 6). **VERIFIED**
- No study was found that quantifies non-LTE effects on P12-P22 for B dwarfs or
  giants at 10,000-16,000 K. **UNVERIFIED** (absence)
- Verdict: LTE LIKELY adequate for log g >= 3.5 (by analogy with the Balmer
  wings and with Vega), with the same direction of bias (log g too high);
  not adequate for low-gravity objects (log g <= 2.5, which BOSZ covers at
  <= 12,000 K). The Gaia DR3 hot-star pipeline also used LTE grids below
  15,000 K for RVS (Sect. 2.10). Size **UNVERIFIED**.

### 2.5 Ca II infrared triplet (8498, 8542, 8662 Angstrom)

- Sitnova, Mashonkina and Ryabchikova 2018 (MNRAS 477, 3343): at
  7000-8000 K, departures from LTE are small for Ca II 3933 and the IR triplet;
  above 9000 K Ca II is overionised, lines weaken and the non-LTE abundance
  corrections are positive, up to 0.3 dex for 3933 and 1 dex for 8927
  (Sect. 3.2). No numerical corrections are given for the triplet at
  10,000-17,500 K; the authors advise against 8498 and 8542 (close to the
  Paschen lines, where the hydrogen calculation is uncertain) and favour 8662
  (Sect. 3.2, Conclusions). In non-LTE the triplet gives higher Ca abundances
  than the visible Ca II lines in Vega and 21 Peg and lower in iota Her
  (Sect. 4.2). **VERIFIED**
- Gaia DR3: template mismatch in the relative strengths of the Ca II triplet
  and the Paschen lines pulled hot-star RVs by about -20 km/s for
  Teff > 7000 K; improved template selection reduced this to about -5 km/s
  (Blomme et al. 2023, A&A 674, A7, Sects. 2.2 and 4.1). This is a template
  issue, not shown to be a non-LTE one. **VERIFIED**
- Verdict: LTE not adequate for Ca abundance from the triplet above about
  9000 K: LTE overestimates line strength at fixed abundance, so a fit that lets
  [M/H] follow the triplet will underestimate [M/H] (direction from the sign of
  the corrections; size for the triplet **UNVERIFIED**). For Teff and log g the
  triplet carries little weight at 12,000-16,000 K because it is weak and
  blended with P13, P15 and P16 (inference). Gaia's experience shows that an
  error in the Ca/Paschen ratio becomes an RV error of tens of km/s.

### 2.6 He I (4026, 4471, 4922, 5876, 6678 Angstrom)

- Mechanism at 10,400 K (21 Peg) and 17,500 K (iota Her): lower levels of the
  observed transitions overpopulated, upper levels less so; every observed line
  is strengthened, all non-LTE abundance corrections negative (Bayazitov,
  Mashonkina, Pakhomov and Yakunin 2026, arXiv:2603.05307, Sect. 3.3, Fig. 4).
  **VERIFIED**
- Size (same paper, Sect. 3.3, Table 4): corrections between -0.01 and
  -0.13 dex for 21 Peg and between 0 and -0.08 dex for iota Her; in iota Her
  the profiles of He I 4921, 5015, 5875, 6678, 7065 and 7281 could not be
  reproduced in LTE at all. Korotin and Ryabchikova (2018) found -0.17 dex for
  5875 and 6678 in 21 Peg (as cited there). **VERIFIED** (Bayazitov et al.);
  Korotin and Ryabchikova value **LIKELY** (secondary)
- Korotin and Ryabchikova 2018 (Astron. Lett. 44, 621), 9300-20,000 K: He I
  lines in B stars cannot be fitted in LTE with one He abundance; LTE and
  non-LTE abundances differ by up to a factor 2-3 depending on parameters;
  departures grow with Teff; blue lines are less affected. **LIKELY**
  (search-engine extract of the journal abstract; full text not reached)
- Auer and Mihalas 1973 (ApJS 25, 433): non-LTE changes equivalent widths
  little in the blue-violet but strongly in the visual-red (6678); the
  blue-violet singlet/triplet ratio is unaffected, the 6678/5876 ratio strongly
  affected. **LIKELY** (ADS abstract via search-engine extract)
- Heasley, Wolff and Timothy 1982 (ApJ 262): in 17 B0-B5 stars, non-LTE models
  fit the blue He I lines best, where departures from LTE are small; 5876 and
  6678 are observed stronger than even the non-LTE predictions in early B stars
  and at log g < 3.5. **VERIFIED** (OSTI abstract)
- 20,000 K, log g 3.0: many He I lines undergo significant non-LTE
  strengthening, especially red lines; 4437 and 4713 agree between LTE and
  non-LTE (Nieva and Przybilla 2007, Sect. 5.2 iii). 22,000 K (gamma Peg):
  4921, 5875 and 6678 depth discrepancies against ATLAS9/SYNTHE are genuine
  non-LTE effects (Przybilla et al. 2011, Sect. 4). 4471 is somewhat stronger
  in non-LTE at 20,000 K, log g 3.0 (Lanz and Hubeny 2007, Sect. 5.1).
  **VERIFIED**
- Verdict: 4026 and 4471 approximately adequate in LTE at 10,000-16,000 K
  (abundance-equivalent errors of order 0.1 dex or less); 4922 marginal;
  5876 and 6678 not adequate from about 15,000 K, and progressively less so
  toward giants. Because He I lines strengthen with Teff below about
  20,000 K, an LTE fit at fixed solar He that lets the He I lines drive Teff
  will overestimate Teff (inference, size **UNVERIFIED**); an LTE fit that
  frees He will overestimate the He abundance (Xiang et al. 2022, Sect. 4.7,
  report about +0.10 in N_He/N_tot for their LTE labels on hot stars).

### 2.7 Mg II 4481 Angstrom

- Alexeeva, Ryabchikova, Mashonkina and Hu 2018 (ApJ 866, 153,
  arXiv:1809.06969), Table 4: non-LTE corrections for 4481 of -0.16 dex
  (21 Peg, 10,400 K), -0.22 dex (HD 22136, 12,700 K), -0.26 dex (pi Cet,
  12,800 K; the text of Sect. 2.3 gives -0.22 dex for the same model) and
  -0.36 dex (iota Her, 17,500 K). The line is strengthened because its source
  function drops below the Planck function. The authors recommend Mg II 3848,
  3850, 4384, 4390, 4427 and 4433, not 4481, for 7000-17,500 K, even in LTE
  (Sect. 4.2, Conclusions). **VERIFIED**
- Lanz and Hubeny 2007: 4481 somewhat stronger in non-LTE at 20,000 K,
  log g 3.0 (Sect. 5.1). Przybilla et al. 2011: LTE and non-LTE Mg II
  solutions very similar for gamma Peg, 22,000 K (Sect. 4). The two statements
  differ in degree, not in sign. **VERIFIED**
- Mihalas 1972 (ApJ 177, 115): non-LTE fits 4481 from B5 to O6 with solar Mg;
  LTE fails for the earliest types with abundance errors of an order of
  magnitude. **LIKELY** (ADS abstract via search-engine extract)
- Verdict: not adequate for abundances. An LTE fit at 10,000-16,000 K that lets
  [M/H] follow 4481 overestimates [M/H] by about 0.15-0.3 dex (Alexeeva et
  al. 2018). Effect on Teff and log g small (inference). 4481 is also blended
  with Al III 4479.9 in B stars (Lyubimkov et al. 2005, abstract).

### 2.8 Si II (4128/4130, 5041/5056, 6347/6371 Angstrom)

- Mashonkina 2020 (MNRAS, DOI 10.1093/mnras/staa653, arXiv:2003.01598):
  - Sign change with Teff. Up to 12,800 K non-LTE strengthens 6347/6371
    (source function below Planck); above about 14,000 K overionisation
    dominates and weakens them. Grid at log g 4.0 (Table 9): 6371 from about
    -0.35 dex at 10,000 K to +0.63 dex at 17,000 K; 6347 most negative
    (-0.40 dex) at 9000-10,000 K and positive from 14,000 K; 5978 from about
    -0.10 to +0.78 dex. Star values: 6371 -0.65 dex in 21 Peg (10,400 K),
    -0.18 dex in pi Cet (12,800 K); 6347 and 6371 +0.60 and +0.67 dex in
    iota Her (17,500 K), where the author regards the effect as overestimated.
    Other Si II lines in iota Her: +0.34 to +0.98 dex (5055 the largest).
  - Ionisation balance: Si II minus Si III is -0.72 dex in LTE and +0.20 dex in
    non-LTE for iota Her; -0.23 dex in LTE and +0.03 dex in non-LTE for pi Cet.
    Si II/Si III equilibrium is only usable for parameters without LTE.
  **VERIFIED**
- Przybilla et al. 2011: most Si lines strongly non-LTE affected in early B
  stars; LTE Si analyses can bias atmospheric parameters (Sect. 4). Nieva and
  Przybilla 2012 (A&A 539, A143) did not use Si II (footnote 13). **VERIFIED**
- Verdict: not adequate. Bias reverses sign near 13,000-14,000 K, so no single
  offset applies across the box. In a full-spectrum fit Si II and Si III lines
  act as an ionisation-balance Teff indicator; the LTE Si II/Si III offset of
  0.2-0.9 dex at 12,800-17,500 K implies a Teff bias if they carry weight
  (inference; size in K **UNVERIFIED**). Si II lines should be down-weighted
  or excluded from the Teff/log g likelihood.

### 2.9 Continuum around the Paschen jump

- Lanz and Hubeny 2007 (Sect. 5.1, Fig. 6; solar composition, log g 3.0,
  15,000, 20,000, 25,000 K): LTE near-ultraviolet (Balmer continuum) fluxes
  about 10 percent higher than non-LTE, from n = 2 overpopulation; a smaller
  difference in the Paschen continuum of the cooler models, from n = 3
  overpopulation; differences reduced at higher gravity. **VERIFIED**
- Przybilla et al. 2011 (Sect. 4): LTE and non-LTE SEDs agree well; significant
  discrepancies only in the Lyman and helium continua. **VERIFIED**
- Model-physics scale for comparison: BOSZ 2024 vs BOSZ 2017 differ by up to
  10-15 percent at 850-900 nm at 10,000 and 16,000 K from continuous opacity
  alone (Meszaros et al. 2024, Sect. 4.1). ESP-HS found observed vs synthetic
  BP/RP systematics above 10,000 K and Brackett-continuum discrepancies,
  corrected empirically and by restricting BP/RP to 340-800 nm (DR3
  documentation, Sect. 11.3.8). **VERIFIED**
- Verdict: for continuum-normalised spectra, non-LTE effects on the Paschen
  continuum at 10,000-16,000 K are smaller than the documented model-to-model
  continuum differences. The relevant protection is a free low-order continuum
  (inference).

### 2.10 Gaia DR3 processing of hot stars

- ESP-HS (DR3 documentation, Sect. 11.3.8, Eq. 11.29): BP/RP simulations from
  the "A" library for 7000-15,000 K and the "OB" library for 15,000-50,000 K;
  RVS used when its S/N exceeds 10, with a Gaussian LSF at R = 11,500 and RVS
  spectra rebinned by 3. **VERIFIED**
- Library origin (Sect. 11.2.3, Table 11.13): "OB" spectra from the TLUSTY
  grids of Lanz and Hubeny 2003, 2007 (non-LTE; microturbulence 2 km/s below
  30,000 K); LL models (Shulyak et al. 2004) used for B-F stars. **VERIFIED**
  That the "A" library is the LL-model (LTE) grid is **LIKELY**: Sect. 11.2.4
  states that the A and OB atmospheres have the same origin as those used for
  BP/RP, and LLmodels is an LTE code (Shulyak et al. 2004, not reread here).
- RVS libraries (Table 11.14): SYNSPEC/ATLAS, 229 spectra, 7000-20,000 K,
  log g -0.5 to 5.0, solar (module-specific); OB, 216 spectra,
  15,000-55,000 K; A, 2332 spectra, 6000-16,000 K. **VERIFIED**
  Summary: LTE grids below 15,000 K, non-LTE TLUSTY above, with LTE
  SYNSPEC/ATLAS spectra extending to 20,000 K in the RVS analysis.
- ESP-HS offsets for 10,000-20,000 K against literature (Table 11.31): Teff
  +306 K (PASTEL, n = 262), -108 K and -188 K (Stromgren calibrations),
  -31 K (LAMOST OBA, n = 32,317), +303 K (Gaia-ESO, n = 568); log g +0.05,
  -0.10, -0.11, +0.09, -0.08 dex respectively. These mix LTE/non-LTE,
  calibration and data effects and are not a non-LTE measurement. **VERIFIED**
- CU6 radial velocities extend to 14,500 K with an "A stars" template grid at
  8500-12,000 and 13,000-14,500 K in 500 K steps (no 12,500 K template),
  log g 2.0-5.0 (Blomme et al. 2023, Table 1, Sect. 4.4); a magnitude-dependent
  correction RV_offset = 7.98 - 1.135 G_RVS km/s for 8500-14,500 K templates
  and 6 <= G_RVS <= 12 (Sect. 4.1, Eq. 1; Sect. 5, Eq. 2). The template
  physics (LTE or non-LTE) is not stated in that paper. **VERIFIED**
- Fremat et al. 2023 (A&A 674, A8): vbroad for 3500-14,500 K from comparison
  with synthetic spectra broadened to the along-scan LSF (abstract). **VERIFIED**

### 2.11 Other non-LTE-sensitive lines in the two bands

O I 8446 lies in the RVS box and the O I infrared lines (7771-5, 8446) carry
large non-LTE corrections in A and B stars (Takeda et al. 2010, Sect. 1
footnote, qualitative; IAU proceedings abstract on A-K stars, up to an order of
magnitude for A stars). Not checked for 10,000-16,000 K. **UNVERIFIED**

---

## 3. Summary per line family

| Line family | Band | LTE adequate at 10-16 kK? | Direction of LTE error | Size (source) | Status |
|---|---|---|---|---|---|
| Balmer wings (Hdelta-Halpha) | optical | Yes, log g >= 3 | log g too high | 0.2 dex is the bound at 35 kK (NP07); expected well below 0.1 dex here (inference) | bound VERIFIED, size UNVERIFIED |
| Balmer cores (Halpha, Hbeta) | optical | Marginal | core depth | discrepancy grows Hdelta to Halpha at 20 kK (NP07 Sect. 5.2) | VERIFIED (20 kK) |
| Paschen P12-P22 | RVS | Likely yes, log g >= 3.5; no for supergiants | log g too high (by analogy) | not quantified; negligible at Vega (PB04) | LIKELY |
| Ca II IR triplet | RVS | No for Ca abundance above 9 kK | lines too strong in LTE, [M/H] too low | triplet values not published; 3933 up to +0.3 dex (Sitnova 2018) | direction VERIFIED, size UNVERIFIED |
| He I 4026, 4471 | optical | Approximately | lines too weak in LTE | all He I lines 0 to -0.13 dex at 10.4-17.5 kK (Bayazitov 2026); blue lines the least affected (AM73, KR18) | VERIFIED / LIKELY |
| He I 4922, 5876, 6678 | optical | No, from about 15 kK | lines too weak in LTE; Teff too high if He I drives Teff | up to -0.17 dex at 10.4 kK (KR18 via Bayazitov); LTE fails in profile at 17.5 kK | VERIFIED / LIKELY |
| Mg II 4481 | optical | No for abundance | line too weak in LTE, [M/H] too high | -0.16 to -0.36 dex at 10.4-17.5 kK (Alexeeva 2018) | VERIFIED |
| Si II 4128-6371 | optical | No | sign reverses near 13-14 kK | -0.65 to +0.98 dex by line and Teff (Mashonkina 2020) | VERIFIED |
| Paschen-jump continuum | RVS edge | Yes for normalised data | LTE flux high in Balmer continuum, smaller in Paschen | about 10 percent near-UV at log g 3.0 (LH07); model-to-model 10-15 percent at 850-900 nm (Meszaros 2024) | VERIFIED |

Abbreviations: PB04 Przybilla and Butler 2004; NP07 Nieva and Przybilla 2007;
LH07 Lanz and Hubeny 2007; AM73 Auer and Mihalas 1973; KR18 Korotin and
Ryabchikova 2018.

No source quantifies the joint Teff and log g bias of a full-spectrum LTE fit at
10,000-16,000 K. On the bounding evidence above (LTE adequate for hydrogen to
about 22,000 K on the main sequence; Gaia DR3 switching to non-LTE only at
15,000 K), the hydrogen-driven bias is expected to be small (Teff of order
100 K or less, log g a few hundredths of a dex) provided He I red lines, Si II,
Mg II 4481 and the Ca II triplet are down-weighted. These two numbers are an
inference, **UNVERIFIED**.

---

## Sources

- Meszaros, S., et al. 2024, A&A 688, A197, "The updated BOSZ synthetic stellar spectral library": https://arxiv.org/html/2407.10872v2 ; https://www.aanda.org/10.1051/0004-6361/202449306
- BOSZ HLSP README: https://archive.stsci.edu/hlsps/bosz/bosz2024/hlsp_bosz_bosz_sim_all_all_v1_readme.txt
- BOSZ MAST page: https://archive.stsci.edu/hlsp/bosz
- Hubeny, I., Allende Prieto, C., Osorio, Y., Lanz, T. 2021, TLUSTY and SYNSPEC Users's Guide IV: https://ar5iv.arxiv.org/html/2104.02829
- Synple repository (synple.py, synspec/synspec54.f, data/tremblay.dat, data/h1s.dat): https://github.com/callendeprieto/synple ; https://raw.githubusercontent.com/callendeprieto/synple/master/synple.py ; https://raw.githubusercontent.com/callendeprieto/synple/master/synspec/synspec54.f ; https://raw.githubusercontent.com/callendeprieto/synple/master/data/tremblay.dat ; https://raw.githubusercontent.com/callendeprieto/synple/master/data/h1s.dat
- Przybilla, N., Butler, K. 2004, ApJ 609, 1181, "Non-LTE line formation for hydrogen revisited": https://arxiv.org/abs/astro-ph/0406458 ; https://ar5iv.labs.arxiv.org/html/astro-ph/0406458
- Przybilla, N. 2010, "Non-LTE line formation in the near-IR: hot stars": https://arxiv.org/html/1012.0605
- Nieva, M.-F., Przybilla, N. 2007, A&A 467, 295: https://arxiv.org/abs/astro-ph/0608117 ; https://ar5iv.labs.arxiv.org/html/astro-ph/0608117
- Nieva, M.-F., Przybilla, N. 2012, A&A 539, A143: https://arxiv.org/abs/1203.5787 ; https://ar5iv.labs.arxiv.org/html/1203.5787
- Przybilla, N., Nieva, M.-F., Butler, K. 2011, J. Phys. Conf. Ser. 328, 012015: https://arxiv.org/abs/1111.1445 ; https://ar5iv.labs.arxiv.org/html/1111.1445
- Lanz, T., Hubeny, I. 2007, ApJS 169, 83 (BSTAR2006): https://arxiv.org/abs/astro-ph/0611891 ; https://ar5iv.labs.arxiv.org/html/astro-ph/0611891
- Mihalas bibliography (Auer and Mihalas titles and references): https://cdn.lanl.gov/files/mihalasbiblio_7bde2.pdf
- Mihalas, D. 1972, ApJ 176, 139 (OSTI record): https://www.osti.gov/biblio/4662672-non-lte-effects-continuum-hydrogen-line-parameters-stars
- Auer, L. H., Mihalas, D. 1973, ApJS 25, 433 (ADS record): https://ui.adsabs.harvard.edu/abs/1973ApJS...25..433A/abstract
- Mihalas, D. 1972, ApJ 177, 115 (ADS record): https://ui.adsabs.harvard.edu/abs/1972ApJ...177..115M/abstract
- Heasley, J. N., Wolff, S. C., Timothy, J. G. 1982, ApJ 262 (OSTI record): https://www.osti.gov/biblio/5705411
- Huang, W., Gies, D. R. 2006, ApJ 648, 591: https://arxiv.org/abs/astro-ph/0510720 ; https://ar5iv.arxiv.org/html/astro-ph/0510720
- Xiang, M., et al. 2022 (HotPayne): https://ar5iv.labs.arxiv.org/html/2108.02878 ; https://www.aanda.org/articles/aa/abs/2022/06/aa41570-21/aa41570-21.html
- Alexeeva, S., Ryabchikova, T., Mashonkina, L., Hu, S. 2018, ApJ 866, 153: https://ar5iv.arxiv.org/html/1809.06969 ; https://iopscience.iop.org/article/10.3847/1538-4357/aae1a8
- Lyubimkov, L. S., et al. 2005, MNRAS 358, 193: https://arxiv.org/abs/astro-ph/0501389
- Mashonkina, L. 2020, MNRAS (DOI 10.1093/mnras/staa653), Si I-II-III in A-B stars: https://arxiv.org/abs/2003.01598 ; https://ar5iv.labs.arxiv.org/html/2003.01598
- Sitnova, T. M., Mashonkina, L. I., Ryabchikova, T. A. 2018, MNRAS 477, 3343: https://ar5iv.arxiv.org/html/1803.11020
- Bayazitov, R. M., Mashonkina, L. I., Pakhomov, Yu. V., Yakunin, I. A. 2026, "HD 188101: a spotted B star with abundance anomalies": https://arxiv.org/abs/2603.05307
- Korotin, S., Ryabchikova, T. 2018, Astron. Lett. 44, 621 (journal page, not reachable): https://journal-vniispk.ru/1063-7737/article/view/190821
- Takeda, Y., et al. 2010, O and Ne abundances of B stars: https://ar5iv.arxiv.org/html/1008.1220
- Gaia DR3 documentation, Sect. 11.3.8 (ESP-HS): https://gea.esac.esa.int/archive/documentation/GDR3/Data_analysis/chap_cu8par/sec_cu8par_apsis/ssec_cu8par_apsis_esphs.html
- Gaia DR3 documentation, Sect. 11.2.3 (BP/RP libraries): https://gea.esac.esa.int/archive/documentation/GDR3/Data_analysis/chap_cu8par/sec_cu8par_data/ssec_cu8par_data_xp.html
- Gaia DR3 documentation, Sect. 11.2.4 (RVS libraries): https://gea.esac.esa.int/archive/documentation/GDR3/Data_analysis/chap_cu8par/sec_cu8par_data/ssec_cu8par_data_rvs.html
- Fouesneau, M., et al. 2023, A&A 674, A28 (Apsis II): https://arxiv.org/abs/2206.05992 ; https://ar5iv.labs.arxiv.org/html/2206.05992
- Blomme, R., et al. 2023, A&A 674, A7 (hot-star RVs): https://arxiv.org/abs/2206.05486 ; https://ar5iv.labs.arxiv.org/html/2206.05486
- Fremat, Y., et al. 2023, A&A 674, A8 (vbroad): https://arxiv.org/abs/2206.10986
- Fremat, Y. 2024, EES2023 proceedings, hot stars in Gaia DR3: https://arxiv.org/html/2411.04887v1
