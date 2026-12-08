# Tooling and known issues

Agent report from the research workflow of 2026-12-07 (Opus).

## Summary

Gaia DR4 tooling as of 2026-12-07, checked against primary sources (astroquery source and PyPI, ESA Cosmos pages, the GDR4 online documentation, the CDN manifests and Parquet footers, and live TAP and DataLink calls). astroquery 0.4.12 (2026-11-30) supports EPOCH_SPECTRUM_RVS and EPOCH_PARAMETERS_RVS_DOUBLE. However, its MAIN_GAIA_TABLE is still gaiadr3.gaia_source. The data_structure names are now DATAMODEL_GAIA and DATAMODEL_STANDARD, and the server rejects the old INDIVIDUAL default of 0.4.11 and earlier with HTTP 500. An explicit data_structure works even in 0.4.11. One source with 48 transits took about 108 s by both routes, run concurrently. DATAMODEL_STANDARD returns 48 IVOA Spectrum 1.2 VOTables, one per transit, each with wavelength (float64, nm, 846.0 to 870.0 in 0.025 nm steps, 961 samples), flux, flux_error and combined_ccds_used columns; zipped they are 619 KB. DATAMODEL_GAIA ECSV returns one 1.0 MB table with one row per transit and no wavelength column; zipped it is 374 KB. astropy 7.1.1 parses its array columns into per-row float32 ndarrays, with nulls as NaN (0 to 3 per transit). Anonymous DataLink calls are limited to 50 sources, authenticated calls to 5000, and ESA's own tutorial advises 500 or fewer and one product at a time above 1000 sources. The full rvs_epoch_spectrum (58 TB in the bulk-download pages, 49 TB on the content page) is not on the CDN; it is available only by SFTP through the Helpdesk. The CDN holds a 9.0 TB 'G_RVS < 14' golden sample: VOParquet, 1788 HEALPix regions, 30,735 files sorted by source_id. Measurements show its cut uses gaia_source.grvs_mag, which is NULL for every one of the 8,368 Gaia SB2-type orbit solutions in gaia_source. So the golden sample contains essentially no SB2s, and DataLink is the only public route to SB2 epoch spectra. rvs_epoch_parameters_double is small (128 MB, 1684 files, measured 113 MB) and has 40 columns, more than the draft listed, including covariance_v1_v2, rv_assumed_sb2 and per-component validity flags. The CDN and DataLink copies were identical for the test source. There is no ESA notebook for epoch RVS spectra or SB2 epoch RVs, and no community package disentangles DR4 SB2 spectra or runs TODCOR on them. The nearest packages are gaia-io (MIT, retrieval only), lsdb-gaia (MIT, tables only, no RVS epoch spectra) and harv (MIT, Keplerian sampling). Several DR4 known issues bear on RVS work:
- has_epoch_rv is wrongly true for 296,460,293 sources; filter on all_source_rvs.external_apparent_grvs < 14 instead.
- Bright-source NSS solutions are in the _supp tables.
- 560 EclipsingSpectroSBx solutions should have been excluded, and 686 need a component swap.
- 1,108 AstroSpectroSB2 sources lack parallax and proper motion in gaia_source.
- ap_rvs_epoch timestamps are OBMT, not TCB.
- The data model's FoV expression has an operator-precedence ambiguity.
The data are licensed CC BY-NC 3.0 IGO. Users must include the DPAC acknowledgement and cite Prusti et al. 2016 and Gaia Collaboration, Brown, Vallenari et al. 2026b (arXiv 2612.06191). The RVS papers to cite are Sartoretti, Blomme, Seabroke and others (arXiv 2612.0xxxx); the DR4 SB2 paper is 'Expected 2027'.

## Findings

### astroquery release

The latest astroquery on PyPI is 0.4.12, uploaded 2026-11-30. On main, the gaia module is identical to tag v0.4.12.

*Evidence:* PyPI JSON info.version=0.4.12, upload_time 2026-11-30. A diff of core.py and __init__.py between main and v0.4.12 shows no changes.

*Source:* https://pypi.org/pypi/astroquery/json; https://github.com/astropy/astroquery/tree/v0.4.12/astroquery/gaia; downloaded to dl/core_main.py, dl/core_v0412.py, dl/init_main.py, dl/init_v0412.py

*Kind:* measured

### astroquery defaults

astroquery 0.4.12 does NOT default to DR4 for table queries: conf.MAIN_GAIA_TABLE is still 'gaiadr3.gaia_source', so cone_search and query_object hit DR3 unless the caller sets Gaia.MAIN_GAIA_TABLE='gaiadr4.gaia_source'. VALID_DATALINK_RETRIEVAL_TYPES includes EPOCH_SPECTRUM_RVS, MEAN_SPECTRUM_RVS, EPOCH_PARAMETERS_RVS_SINGLE, EPOCH_PARAMETERS_RVS_DOUBLE and RVS.

*Evidence:* In __init__.py at v0.4.12, MAIN_GAIA_TABLE = _config.ConfigItem("gaiadr3.gaia_source", ...). The retrieval-type list contains the strings above.

*Source:* https://github.com/astropy/astroquery/blob/v0.4.12/astroquery/gaia/__init__.py

*Kind:* documented

### astroquery load_data

In 0.4.12 the signature is load_data(ids, *, data_release=None, data_structure='DATAMODEL_STANDARD', retrieval_type='ALL', linking_parameter='SOURCE_ID', valid_data=False, band=None, avoid_datatype_check=False, format='votable', dump_to_file=False, overwrite_output_file=False, verbose=False, output_file=None).

- It always sends USE_ZIP_ALWAYS=true.
- It sends RELEASE only when data_release is given.
- It returns a dict {filename: [Table]}, or a (dict, zip_path) tuple when dump_to_file=True.

Recommended DR4 call: Gaia.load_data(ids=[...], data_release='Gaia DR4', retrieval_type='EPOCH_SPECTRUM_RVS', data_structure='DATAMODEL_GAIA' (or 'DATAMODEL_STANDARD'), format='ecsv' or 'votable', dump_to_file=True).

*Evidence:* Read from the core.py source at v0.4.12. The CHANGES entry says load_data returns the path of the downloaded DataLink archive [#3673].

*Source:* https://github.com/astropy/astroquery/blob/v0.4.12/astroquery/gaia/core.py; https://github.com/astropy/astroquery/blob/main/CHANGES.rst (0.4.12 section)

*Kind:* documented

### DATA_STRUCTURE rename

DataLink DATA_STRUCTURE values were renamed: RAW became DATAMODEL_GAIA and INDIVIDUAL became DATAMODEL_STANDARD. The server now rejects INDIVIDUAL, which is the default in astroquery 0.4.11 and earlier, so old clients fail unless they pass data_structure explicitly.

*Evidence:* From CHANGES 0.4.12: data_structure values changed from RAW to DATAMODEL_GAIA and from INDIVIDUAL to DATAMODEL_STANDARD [#3629]. A live request with DATA_STRUCTURE=INDIVIDUAL returned HTTP 500 after 12 s, with the message that INDIVIDUAL is deprecated and DATAMODEL_STANDARD should be used.

*Source:* https://github.com/astropy/astroquery/blob/main/CHANGES.rst; live call to https://gea.esac.esa.int/data-server/data (scratchpad dl/datalink/B_headers.txt, B_epd_individual.zip)

*Kind:* measured

### astroquery 0.4.11 with explicit structure

astroquery 0.4.11 succeeds when called with data_structure='DATAMODEL_STANDARD', data_release='Gaia DR4' and retrieval_type='EPOCH_SPECTRUM_RVS'. For source 1605384768664712320 it took 108.2 s and returned a dict of 48 VOTable files, one per transit, named EPOCH_SPECTRUM_RVS_Gaia_DR4_<source_id>-<transit_id>.xml. The zip is 619,467 bytes.

*Evidence:* aq_test.py printed 'seconds 108.2', 'n files 48', and each table has 961 rows with columns wavelength float64 nm, flux float32, flux_error float32 and combined_ccds_used int32.

*Source:* scratchpad aq_test.py, run with C:/ProgramData/anaconda3/python.exe -I; output zip dl/aq_run/datalink_output_20261207T211139.163928.zip

*Kind:* measured

### DATAMODEL_STANDARD epoch spectrum format

In DATAMODEL_STANDARD each epoch spectrum is a separate IVOA Spectrum 1.2 VOTable with 961 rows: wavelength 846.000 to 870.000 nm in 0.025 nm steps, flux, flux_error and combined_ccds_used. Per-transit PARAMs:

- source_id, solution_id, transit_id
- combined_ccds, deblended_ccds, normalisation_method, is_contaminated
- obs_time_rv (d)
- time_frame_name TCB, time_frame_zero 2455197.5 d, time_frame_ref_pos Barycentric
- time_extent 13.3 s
- spectral_start 846.0 nm, spectral_stop 870.0 nm, spectral_axis_ucd em.wl
- flux_axis_ucd phot.flux.density;arith.ratio, with an empty flux unit
- citation, terms, issues, publisher ESA/Gaia/DPAC, release Gaia DR4

*Evidence:* PARAM dump of the first transit (transit_id 102715977260492509): obs_time_rv 3254.409503369463 d, combined_ccds 3, deblended_ccds 0, normalisation_method 3, data_model 'Spectrum 1.2'.

*Source:* scratchpad dl/aq_unzip/*.xml (48 files); the aq_test.py log

*Kind:* measured

### Documentation inconsistency, STANDARD columns

The DataLink-products page contradicts itself about the RVS STANDARD serialisation:

- It says that neither wavelength nor combined_ccds_full is included in DATAMODEL_STANDARD.
- A few lines later it says both products include combined_ccds_full in DATAMODEL_STANDARD.

The data contain a wavelength column and a column named combined_ccds_used, not combined_ccds_full. The page's own Python recipe builds the per-pixel CCD count from combined_ccds, index and combined_ccd_in_index.

*Evidence:* The page (§2.4, 'RVS mean and epoch spectra') says the wavelength field is not in DATAMODEL_GAIA, then that neither field is in DATAMODEL_STANDARD. The measured VOTable columns are wavelength, flux, flux_error and combined_ccds_used.

*Source:* https://www.cosmos.esa.int/web/gaia-users/archive/datalink-products §2.4; scratchpad dl/aq_unzip

*Kind:* measured

### DATAMODEL_GAIA ECSV epoch spectrum format

In DATAMODEL_GAIA with FORMAT=ecsv there is one file per source and one row per transit: 48 rows and 12 columns (solution_id, source_id, transit_id, flux, flux_error, obs_time_rv, combined_ccds, deblended_ccds, combined_ccd_in_index, index, normalisation_method, is_contaminated). There is no wavelength column.

- Array columns are declared as datatype string with subtype 'float32[null]' or 'int16[null]'.
- astropy 7.1.1 Table.read(format='ascii.ecsv') reads them in 0.08 s as object columns whose elements are float32 ndarrays of length 961.
- Nulls become NaN: 0 to 3 per transit, median 1, at the array edges.
- The table metadata declares refposition BARYCENTER, timeorigin 2455197.5 and timescale TCB.
- File size: 1,027,482 bytes unzipped, 374,330 bytes zipped. The curl request took 107.9 s.

*Evidence:* read_ecsv2.py prints 'flux elem type ndarray float32 961' and 'flux lengths [961]'. read_ecsv3.py prints 'NaN per row min/median/max 0 1 3'. Row 0 index is [0 1 2 899 900 901 902] and combined_ccd_in_index is [0 0 0 2 2 2 2]. The index column is masked (empty) in 2 rows.

*Source:* curl -G https://gea.esac.esa.int/data-server/data ID=1605384768664712320 RETRIEVAL_TYPE=EPOCH_SPECTRUM_RVS RELEASE='Gaia DR4' DATA_STRUCTURE=DATAMODEL_GAIA FORMAT=ecsv USE_ZIP_ALWAYS=true; scratchpad read_ecsv2.py and read_ecsv3.py, run with -I

*Kind:* measured

### Epoch spectrum example statistics

For SB2 source 1605384768664712320 the DataLink epoch spectra contain:

- 48 transits, spanning obs_time_rv 1697.28 to 3648.16 d (1950.9 d);
- normalisation_method 3 for all transits;
- 0 contaminated transits;
- combined_ccds = 2 for 2 transits and 3 for 46;
- deblended_ccds = 0 for all;
- 26 transits in FoV 1 and 22 in FoV 2, decoded as 1 + ((transit_id >> 15) & 3).

rvs_epoch_parameters_double has 47 rows for the same source, one fewer than the spectra.

*Evidence:* read_ecsv2.py output: 'combined_ccds [0, 0, 2, 46] deblended [48]', 'FoV {1: 26, 2: 22}'

*Source:* scratchpad read_ecsv2.py on dl/C_unzip/*.ecsv; results_cdn_epd_1605384768664712320.csv

*Kind:* measured

### DataLink RELEASE default

DataLink RELEASE now defaults to Gaia DR4. A request without RELEASE returned a file named ..._Gaia_DR4_..._DATAMODEL_GAIA.csv, and the links endpoint labelled IDs as Gaia DR4.

*Evidence:* The programmatic-access parameter table gives the RELEASE default as Gaia+DR4. The live request without RELEASE returned EPOCH_PARAMETERS_RVS_DOUBLE..._Gaia_DR4_..._DATAMODEL_GAIA.csv in 25 s. The links call took 4 min 39 s.

*Source:* https://www.cosmos.esa.int/web/gaia-users/archive/programmatic-access; scratchpad dl/datalink/A_epd_norelease.zip, links_default.xml

*Kind:* measured

### DataLink parameters

Documented DataLink parameters:

- RETRIEVAL_TYPE is mandatory.
- FORMAT defaults to VOTABLE; the alternatives are VOTABLE_PLAIN, FITS, CSV and ECSV.
- DATA_STRUCTURE defaults to DATAMODEL_STANDARD.
- LINKING_PARAMETER is SOURCE_ID, TRANSIT_ID or IMAGE_ID.
- ID accepts a single id, a designation, a comma-separated list, an inclusive range id1-id2, job:<job_id>.<column>, or user_<name>.<table>.<column>.

EPOCH_SPECTRUM_RVS and EPOCH_PARAMETERS_RVS_DOUBLE/SINGLE can be linked by source_id or transit_id.

*Evidence:* From the programmatic-access parameter table, and the products table on the datalink-products page, which lists 'source_id, transit_id' for these retrieval types.

*Source:* https://www.cosmos.esa.int/web/gaia-users/archive/programmatic-access; https://www.cosmos.esa.int/web/gaia-users/archive/datalink-products (products table)

*Kind:* documented

### DataLink quotas

A DataLink call takes at most 50 source IDs when anonymous and at most 5000 when authenticated. Other quotas, anonymous versus authenticated:

- sync TAP timeout: 60 s for both;
- async timeout: 1 min versus 120 min;
- active jobs: anonymous pool versus 5;
- rows per query: 50,000 versus unlimited;
- job retention: 24 h versus unlimited.

*Evidence:* The datalink-products page says more than 5000 sources in one call is not possible for registered users, and 50 for anonymous users. The quotas table is on the collaborate page.

*Source:* https://www.cosmos.esa.int/web/gaia-users/archive/collaborate#GaiaArchiveUserQuotas; https://www.cosmos.esa.int/web/gaia-users/archive/datalink-products

*Kind:* documented

### DataLink etiquette

ESA's large-sample DataLink tutorial recommends chunks of 500 sources or fewer. Above 1000 sources it recommends one retrieval type per call, because requesting several products at once can severely delay server-side preparation or cause download errors.

*Evidence:* The tutorial notebook's markdown cells (paraphrased).

*Source:* https://github.com/esa/gaia-jupyter-notebooks, tutorial_datalink_large_samples.ipynb (DR3 tutorials)

*Kind:* documented

### DataLink latency

The server-side preparation time for one source is about 108 s for EPOCH_SPECTRUM_RVS, measured on two concurrent requests in two structures. It is 25 s for EPOCH_PARAMETERS_RVS_DOUBLE. Latency is dominated by preparation, not transfer: 0.4 to 0.6 MB per source.

*Evidence:* astroquery: 108.2 s. curl: 1m47.9s. EPOCH_PARAMETERS_RVS_DOUBLE: 25 s. All on 2026-12-07 at about 21:11 UTC.

*Source:* scratchpad dl/datalink/C_time.txt, A_time.txt; the aq_test.py log

*Kind:* measured

### ESA tutorials

The esa/gaia-jupyter-notebooks data-release-4-tutorials directory, added 2026-12-02, has notebooks for Epoch_Astrometry, Epoch_Image, XP_mean_and_GravlensXPmean, gaia_source, nss_resolved_pair, nss_two_body_orbit, an epoch-astrometry prerelease notebook, and a Datalabs Welcome. There is no notebook for epoch RVS spectra or SB2 epoch RVs. The nss_two_body_orbit notebook counts solution types (5,901,111 rows: Orbital 3,411,353, EclipsingBinary 1,182,252, OrbitalPoorlyConstrained 540,552) and runs gof- and period-filtered joins to gaia_source. esa/gaia-supdate covers astrometric parameters from epoch astrometry only. The Cosmos notebooks page lists the same six DR4 notebooks.

*Evidence:* Repository tree listing, plus a grep for RVS, EPOCH_SPECTRUM and SB2 across the notebook cells (no matches in an RVS-epoch context).

*Source:* https://github.com/esa/gaia-jupyter-notebooks/tree/main/data-release-4-tutorials; https://github.com/esa/gaia-supdate; https://www.cosmos.esa.int/web/gaia-users/archive/notebooks

*Kind:* measured

### DR4 NSS table size

DR4 nss_two_body_orbit has 5,901,111 solutions. The draft figure of 443,205 is DR3. SB2-type solution counts: SB2 6,699; AstroSpectroSB2 1,156; EclipsingSpectroSB2 429; SB2ScanAngleK1 98; SB2ScanAngleK12 5.

*Evidence:* Notebook output for the total. A TAP COUNT grouped by solution_type LIKE '%SB2%' for the SB2 counts.

*Source:* esa/gaia-jupyter-notebooks data-release-4-tutorials/nss_two_body_orbit notebook; TAP https://gea.esac.esa.int/tap-server/tap/sync, scratchpad results_tap_sb2_all.csv and results_tap_sb2_extgrvs14.csv

*Kind:* measured

### Community software

No public package found reads DR4 epoch RVS spectra and does SB2 disentangling or TODCOR. Related packages:

- saharsh1/gaia-io (MIT; not on PyPI; created 2026-11-22): retrieves and tidies DataLink products including epoch_spectrum_rvs, and keeps an errata file (RAW rejected, FoV precedence, RC3 name retired 2026-11-30).
- astronomy-commons/lsdb-gaia (MIT; PyPI 0.0.5, 2026-12-02): LSDB/HATS access to DR4 CDN tables including rvs_epoch_parameters_double/single, rvs_mean_spectrum, rvs_transit_description and rvs_two_body_orbit. Its table map has no RVS epoch spectrum golden sample.
- adrn/harv (MIT; PyPI 0.2.0; arXiv 2611.35085): a JAX/numpyro Keplerian sampler for RVs and Gaia epoch astrometry.
- nsstools-dr4 (DPAC; PyPI 0.1.0; CC-BY-NC-SA-4.0; gitlab.obspm.fr/gaia/nsstools-dr4): NSS covariance and orbit tools.
- yfremat/gdr4_rvs_lsf_tutorial (BSD-3, DPAC): convolves spectra with the RVS LSFs.
- yuhzastro/kasif (MIT): a compact-object toolkit with DataLink and a CDN fallback.
- jdeast/EXOZIPPy: uses EPOCH_PARAMETERS_RVS_DOUBLE.

*Evidence:* GitHub repository and code searches (EPOCH_SPECTRUM_RVS, rvs_epoch_spectrum, gaia dr4 sb2/rvs/spectra), PyPI, an arXiv API query for 'Gaia DR4' with RVS/SB2/TODCOR/disentangling, and the DPAC DR4 software-tools page. lsdb-gaia's src/lsdb_gaia/dr4/tables.py lists the table directories.

*Source:* scratchpad dl/gh/*.json, dl/arxiv/*.xml; https://github.com/astronomy-commons/lsdb-gaia/blob/main/src/lsdb_gaia/dr4/tables.py; https://www.cosmos.esa.int/web/gaia/dr4-software-tools

*Kind:* measured

### gaia-io open questions

gaia-io records two open questions: whether obs_time_rv already includes the barycentric correction, and whether the epoch-spectrum wavelengths are air or vacuum. The DR4 epoch-spectrum metadata measured here declares a barycentric TCB time frame but does not say air or vacuum: the spectral axis UCD is em.wl with no medium keyword.

*Evidence:* The gaia-io errata/notes file. The measured STANDARD PARAMs carry time_frame_ref_pos Barycentric and no medium keyword.

*Source:* https://github.com/saharsh1/gaia-io; scratchpad dl/aq_unzip

*Kind:* measured

### Bulk CDN coverage

The bulk-download repository holds every DR4 product except the six largest epoch products, including rvs_epoch_spectrum at 58 TB. The full set of those six is available only by SFTP on request through the Gaia Helpdesk. For each of the six, the CDN holds only a 'Golden Sample'. The RVS one is limited to G_RVS < 14 and is 9.0 TB of 58 TB.

*Evidence:* §23.2.3 says the repository contains all products except the six most voluminous epoch products. CDN _readme.txt says rvs_epoch_spectrum is limited to G_RVS < 14 mag with volume 9.0 TB (total volume 58 TB).

*Source:* https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_archive/sec_cu9arch_changes_compared_with_previous_version/ssec_cu9arch_bulk_download.html (§23.2.3); https://cdn.gea.esac.esa.int/Gaia/gdr4/_readme.txt

*Kind:* documented

### Volume discrepancy

rvs_epoch_spectrum is listed as 49 TB in _catalogue_sizes.txt (marked with an asterisk) and on the Cosmos DR4 content page (6,910,785,949 rows), but as 58 TB in _readme.txt and §23.2.3.

*Evidence:* _catalogue_sizes.txt gives rvs_epoch_spectrum 49 TB (*). _readme.txt gives total volume 58 TB.

*Source:* https://cdn.gea.esac.esa.int/Gaia/gdr4/_catalogue_sizes.txt; _readme.txt; https://www.cosmos.esa.int/web/gaia/dr4

*Kind:* documented

### Bulk format and partitioning

Bulk files are VOParquet: Parquet with a VOTable header in the key-value metadata. They are partitioned into 1788 HEALPix 'regions' at levels 2 to 6, named by the base-pixel hex digit followed by base-4 digits, under region=<id>/ directories. Product directories are CamelCase, for example Gaia/gdr4/Spectroscopy/RvsEpochParametersDouble/, Golden_sample/RvsEpochSpectrumGoldenSample/, Non-single_stars/NssTwoBodyOrbit/ and Spectroscopy/RvsTransitDescription/.

*Evidence:* §18.5.3 (partitioning) and §18.5.4 (format). The S3 listing (gaia-dr4.eu-1.cdn77-storage.com, prefix and delimiter, paginated) gives 1788 region directories.

*Source:* GDR4 documentation .../chap_cu9cva/sec_cu9cva_ingestion/ssec_cu9cva_ingestion_partitioning.html (§18.5.3) and ssec_cu9cva_ingestion_format.html (§18.5.4); scratchpad s3ls.py; dl/cdn/gdr4_dirs.txt

*Kind:* measured

### Bulk download script

The documented example path for bulk_download.sh, gdr4/gaia_source/, 301-redirects to the file browser; the real path is gdr4/GaiaSource/. The script builds its file list from _MD5SUM.txt, runs 8 parallel jobs with --parallel, and the documentation says wget --recursive does not work.

*Evidence:* An HTTP 301 on the snake_case path. The script text was read but not executed.

*Source:* https://www.cosmos.esa.int/web/gaia-users/archive/extract-data (bulk download section); scratchpad dl/cosmos/script_dl/bulk_download.sh.txt

*Kind:* measured

### Golden-sample file layout

The RVS epoch-spectrum golden sample has 30,735 files in 1788 regions:

- about 300 MB and about 44.8k transits per file, in 3 row groups;
- about 6.7 KB per transit, ZSTD-compressed, sorted by source_id;
- offset index on all columns, but no column index on flux.

Reading one row group fetched 132 MB in 5.8 s (22.8 MB/s). A footer is about 64 KB. Scanning the source_id column of one whole region (42 files) took 3 MB and 65 s. Across 25 files: normalisation_method 3 to 4 only, combined_ccds 1 to 3, deblended_ccds 0 to 3, obs_time_rv 1666.5 to 3670.5 d. The 12-column schema matches the DataLink DATAMODEL_GAIA columns.

*Evidence:* HTTP Range reads through a custom io.RawIOBase into pyarrow 24.0.0, plus a minimal Thrift footer parser.

*Source:* scratchpad cdn_find_source.py, cdn_pageindex.py, cdn_stats.py, cdn_scan_region.py, pq_footer.py; dl/cdn/golden_md5.txt

*Kind:* measured

### DR4 time span

Golden-sample obs_time_rv runs from 1666.5 to 3670.5 d after JD 2455197.5, a span of about 2004 d. This supports raising the draft DR4 span of 1998 d to about 2005 d.

*Evidence:* Row-group min/max statistics aggregated over 25 random golden files.

*Source:* scratchpad cdn_stats.py

*Kind:* measured

### Golden-sample selection rule

The golden sample is exactly the gaia_source rows with grvs_mag < 14. The G_RVS used is gaia_source.grvs_mag, not all_source_rvs.external_apparent_grvs.

*Evidence:* Separation was perfect in two regions: region 230, file 023, 961/961 in and 48/48 out; region 0010, 1227/1227 and 1357/1357.

*Source:* scratchpad golden_rule_check.py, results_tap_region230_file023_rvs.csv, results_tap_file023_bright.csv, results_tap_missing_from_golden.csv

*Kind:* inferred

### SB2s absent from golden sample

All 8,368 SB2-type nss_two_body_orbit solutions whose source is in gaia_source have gaia_source.grvs_mag NULL, although all have external_apparent_grvs < 14. Of the 31,222 sources with rv_assumed_sb2 true, none has grvs_mag < 14. The test SB2 (source 1605384768664712320, external_apparent_grvs 7.19) is absent from its golden region. Under the rule above, the CDN golden sample contains essentially no SB2 epoch spectra.

*Evidence:* TAP COUNTs; results_tap_sb2_golden.csv (SB2 types with grvs_mag < 14) returned zero rows; results_golden_meta_1605384768664712320.csv is header only.

*Source:* TAP https://gea.esac.esa.int/tap-server/tap/sync; scratchpad results_tap_sb2_*.csv, results_golden_meta_1605384768664712320.csv, region_of.py

*Kind:* measured

### source_id to bulk region

The bulk region of a source can be computed offline. Take the HEALPix level-12 nested index source_id >> 35, write it as the base pixel in hex followed by 12 base-4 digits, and match the longest region name that is a prefix of that string.

*Evidence:* Verified for the test source and for the golden files that were scanned.

*Source:* scratchpad region_of.py

*Kind:* measured

### rvs_epoch_parameters_double

rvs_epoch_parameters_double has 787,312 rows and 128 MB according to the content page. On the CDN it is 1684 files, measured at 113 MB with MD5 verified. The released schema has 40 columns, more than the draft list. The additions include:

- rv_assumed_sb2;
- rv_validity_flag_primary and rv_validity_flag_secondary;
- els_probability (float array);
- radial_velocity_single and radial_velocity_single_error, with rv_single_validity_flag;
- grvs_flux, grvs_mag (with errors), grvs_zero_point, grvs_validity_flag, grvs_invalid_reason;
- expected_sig_to_noise, rv_systematic_corr;
- covariance_v1_v2 (km^2/s^2).

The CDN and DataLink copies are identical for the test source: 47 rows by 40 columns. obs_time_rv has a TCB, barycentric time frame with timeorigin 2455197.5; obs_time_bary_corr is in ns.

*Evidence:* The VOTable extracted from the Parquet footer, and a comparison of RvsEpochParametersDouble_230_001_001.parquet with the DataLink CSV. The test source has both components on 5500/3.5/0.0 templates and is_reordered true in 17 of 47 rows.

*Source:* https://cdn.gea.esac.esa.int/Gaia/gdr4/Spectroscopy/RvsEpochParametersDouble/; scratchpad pq_votable.py, results_cdn_epd_1605384768664712320.csv, dl/cdn/pq/

*Kind:* measured

### Known issue: has_epoch_rv

has_epoch_rv is wrongly true for 296,460,293 sources. Epoch RVs exist only for G_RVS < 14, about 40 million sources. ESA's fix is to filter on all_source_rvs.external_apparent_grvs < 14.

*Evidence:* DR4 known-issues page, published 2 December 2026.

*Source:* https://www.cosmos.esa.int/web/gaia/dr4-known-issues

*Kind:* documented

### Known issues: NSS

Documented DR4 known issues for the NSS tables:

- Bright-source solutions missing from the main NSS tables are published in *_supp tables. nss_two_body_orbit_supp contains, by measurement: Orbital 14,406; OrbitalPoorlyConstrained 11,150; AstroSpectroSB1 8,778; OrbitalAlternative 3,243; AstroSpectroSB2 26.
- 560 EclipsingSpectroSBx solutions should have been excluded (gaia-dr4-known-issue-NSSEclipsingSpectroSBxExcludedSrcs.zip), and 686 need a primary/secondary swap (...ComponentSwap.zip).
- 1,108 AstroSpectroSB2 sources lack parallax and proper motion in gaia_source; take them from nss_two_body_orbit.
- ref_flux_g, g_rank and rp_rank in nss_two_body_orbit are always null.
- The non_single_star flag is missing bit 1 for EclipsingSpectroSB1 (5,749), EclipsingSpectroSB2 (429) and PulsationScanAngleK1/K12.

*Evidence:* DR4 known-issues page. The _supp counts come from a TAP GROUP BY.

*Source:* https://www.cosmos.esa.int/web/gaia/dr4-known-issues; TAP gaiadr4.nss_two_body_orbit_supp

*Kind:* documented

### Known issue: rvs_two_body_orbit

gaiadr4.rvs_two_body_orbit is a new table with 638,966 rows: SB1-like LIA solutions with K1 and gamma only. It contains spurious solutions: flag 1 marks 51,717, flag 2 marks 59,646, and 527,603 are retained. The flags are distributed in gaia-dr4-known-issue-NSSSpuriousSrcRVStwobodyorbit.zip.

*Evidence:* DR4 known-issues page; table columns from TAP_SCHEMA.

*Source:* https://www.cosmos.esa.int/web/gaia/dr4-known-issues; TAP_SCHEMA.columns

*Kind:* documented

### Known issue: time stamps

ap_rvs_epoch time stamps are in OBMT rather than TCB. rvs_epoch_spectrum and rvs_epoch_parameters_* declare barycentric TCB days from JD 2455197.5.

*Evidence:* The known-issues page for the first part. The VOTable and ECSV time-frame metadata for the second.

*Source:* https://www.cosmos.esa.int/web/gaia/dr4-known-issues; scratchpad dl/C_unzip/*.ecsv header, dl/aq_unzip/*.xml

*Kind:* documented

### FoV decoding

The released data model writes the field of view as 1 + (transit_id >> 15) & 0x03, which is ambiguous under operator precedence. The intended form is 1 + ((transit_id >> 15) & 0x03). Decoded this way, the test source has FoV1 26 and FoV2 22 transits, and CCD rows 4 to 7. gaia-io records the same erratum.

*Evidence:* The rvs_epoch_spectrum data-model page (§25.18.3) and the gaia-io errata. Decoding was done on the measured transit_ids.

*Source:* https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_spectroscopy/ssec_dm_rvs_epoch_spectrum.html; scratchpad read_ecsv2.py

*Kind:* measured

### RVS LSF

The DR4 RVS LSF package (14.7 KB zip) contains three files: fov_1, fov_2 and both_fov. Each has 321 points from -20 to +20 samples in steps of 0.125 sample; the page text says 0.175, which is wrong. Each integrates to 1.0 with FWHM about 2.15 to 2.19 samples. The readme asks users to cite Sartoretti et al. 2026 and 2018 and to credit ESA/Gaia/DPAC/CU6.

*Evidence:* Parsed the files in dl/lsf/lsf.zip.

*Source:* https://www.cosmos.esa.int/web/gaia/dr4-radial-velocity-spectrometer-line-spread-functions; scratchpad dl/lsf/

*Kind:* measured

### Licence

Gaia data are distributed under the CC BY-NC 3.0 IGO licence, which is non-commercial. ESDC terms and conditions also apply. Use is free provided credit is given to 'ESA/Gaia/DPAC'.

*Evidence:* The licence page says Gaia data are distributed under the CC BY-NC 3.0 IGO license.

*Source:* https://www.cosmos.esa.int/web/gaia-users/license; https://www.cosmos.esa.int/web/esdc/terms-and-conditions; CDN _license.txt

*Kind:* documented

### Acknowledgement text

The required acknowledgement is: This work has made use of data from the European Space Agency (ESA) mission Gaia (https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis Consortium (DPAC, https://www.cosmos.esa.int/web/gaia/dpac/consortium). Funding for the DPAC has been provided by national institutions, in particular the institutions participating in the Gaia Multilateral Agreement.

*Evidence:* From the GDR4 credit and citation instructions, which also give a LaTeX version.

*Source:* https://gea.esac.esa.int/archive/documentation/GDR4/Miscellaneous/sec_credit_and_citation_instructions/

*Kind:* documented

### Citations

Users must cite Gaia Collaboration, Prusti et al. 2016, A&A 595, A1, and Gaia Collaboration, Brown, Vallenari et al. 2026b, 'Gaia Data Release 4: content and properties' (submitted; arXiv 2612.06191, 471 authors, posted 2026-12-03). RVS-relevant DR4 papers:

- Sartoretti et al. (arXiv 2612.05093), RVS data products;
- Blomme et al. (2612.04042), epoch RVs;
- Seabroke et al. (2612.06128), deblending;
- Lobel et al. (2612.02866; doi 10.1051/0004-6361/202662630);
- Frémat et al. (2612.06096), emission-line stars;
- Bashi et al. (2612.02782), LIA;
- Damerdji et al. (2612.07386), SB1.

The DR4 SB2 paper is listed as 'Expected 2027'. Every VOParquet and DataLink product carries CITATION, TERMS, ISSUES and RELEASE metadata.

*Evidence:* The credit page, the Cosmos DR4 papers page, and the arXiv API.

*Source:* https://gea.esac.esa.int/archive/documentation/GDR4/Miscellaneous/sec_credit_and_citation_instructions/; https://www.cosmos.esa.int/web/gaia/dr4-papers; https://export.arxiv.org/api/query (scratchpad dl/arxiv/dr4_papers.xml)

*Kind:* documented

### DR4 DOI

The DR4 dataset DOI could not be retrieved. The ESDC DOI page returned HTTP 503 to both curl and WebFetch on 2026-12-07.

*Evidence:* HTTP 503 from esdcdoi.esac.esa.int.

*Source:* scratchpad dl/cosmos/doi.html

*Kind:* measured

### Datalabs

ESA Datalabs has a Gaia DR4 app with 32 GB RAM, 2 cores, a 100 GB workspace and direct access to the CDN or bulk tree. It is a server-side route for golden-sample work without downloading.

*Evidence:* The Datalabs Welcome notebook in data-release-4-tutorials.

*Source:* https://github.com/esa/gaia-jupyter-notebooks/tree/main/data-release-4-tutorials (Datalabs/Welcome)

*Kind:* documented

### gaia_source_with_rv

The CDN has an extra product, gaia_source_with_rv: gaia_source restricted to sources with a radial velocity, 84,325,724 sources.

*Evidence:* From the CDN _readme.txt.

*Source:* https://cdn.gea.esac.esa.int/Gaia/gdr4/_readme.txt

*Kind:* documented

### Local environment

albireo's .venv has no pyarrow, so it cannot read the CDN Parquet files. The measurements here used the Anaconda base interpreter (pyarrow 24.0.0, astroquery 0.4.11, astropy 7.1.1, pandas 2.3.3), always run with -I. Nothing was installed.

*Evidence:* Import attempts in each interpreter.

*Source:* scratchpad scripts, run with C:/ProgramData/anaconda3/python.exe -I

*Kind:* measured

## Design implications

- The DR4 reader should accept both DataLink structures. DATAMODEL_GAIA (one table per source, one row per transit, no wavelength column) needs the grid rebuilt as 846.0 + 0.025*i for i = 0..960. DATAMODEL_STANDARD gives one VOTable per transit, with wavelength, flux, flux_error and combined_ccds_used columns and per-transit PARAMs such as obs_time_rv, transit_id, normalisation_method, combined_ccds, deblended_ccds and is_contaminated. Dispatch on column names, not on the file-name pattern.
- Default fetch: DATAMODEL_GAIA with FORMAT=ecsv. It returns one file per source at about 40% smaller zip size than STANDARD (374 vs 619 KB for 48 transits) with the same roughly 108 s latency. astropy at least 7.1 parses its array columns into float32 ndarrays, with nulls as NaN; a reader must mask NaNs in flux and flux_error (0 to 3 per transit at the edges). Plain CSV leaves arrays as strings.
- Never rely on astroquery defaults. Pass data_release='Gaia DR4' and data_structure explicitly, which keeps astroquery 0.4.11 working; otherwise require astroquery at least 0.4.12. Set Gaia.MAIN_GAIA_TABLE='gaiadr4.gaia_source' before any cone search, because the default is still DR3. A thin direct-HTTP client (GET /data-server/data with ID, RETRIEVAL_TYPE, RELEASE, DATA_STRUCTURE, FORMAT, USE_ZIP_ALWAYS) works and would make astroquery an optional dependency.
- Batching policy: at most 50 IDs per call when anonymous and at most 5000 when logged in, with a default chunk of 500 or fewer as ESA advises. Request one retrieval type per call. Run calls serially or two at a time; the cost is about 100 s of preparation per call, so batch IDs rather than making per-star calls. Use job:<id>.source_id to pass TAP results without listing IDs.
- SB2 epoch spectra must come from DataLink, or from SFTP for the full product. Measurements show the CDN golden sample excludes every Gaia SB2 orbit solution (gaia_source.grvs_mag is NULL), so the reader must not route SB2 targets to the CDN or Parquet path. That path is for non-SB2 sources with grvs_mag < 14, and pyarrow would be an optional extra, since it is absent from the current .venv.
- Use rvs_epoch_parameters_double (40 columns; 128 MB in total on the CDN, or EPOCH_PARAMETERS_RVS_DOUBLE per source) as the per-epoch velocity initialiser and comparison for TODCOR and disentangling. Carry covariance_v1_v2, rv_validity_flag_primary/secondary, is_reordered and rv_assumed_sb2 through. Expect one fewer epoch-parameter row than spectra for some sources (47 vs 48).
- Target selection: decide which sources have epoch spectra with all_source_rvs.external_apparent_grvs < 14, not with has_epoch_rv, which is wrong for 296 million sources. For orbits, union nss_two_body_orbit and nss_two_body_orbit_supp. Apply the EclipsingSpectroSBx exclusion list (560) and component-swap list (686). Take parallax and proper motion from nss_two_body_orbit for the 1,108 AstroSpectroSB2 sources. Apply the rvs_two_body_orbit spurious-solution flags.
- LSF per epoch: decode FoV as 1 + ((transit_id >> 15) & 3), with explicit parentheses, and select the fov_1 or fov_2 DPAC LSF, sampled at 321 points with a 0.125-sample step across ±20 samples. Use combined_ccds and deblended_ccds, or the per-pixel combined_ccds_used and combined_ccds_full map, in the noise model, and record normalisation_method (3 or 4) per epoch.
- Time: treat obs_time_rv as barycentric TCB days from JD 2455197.5, as the product metadata declares, and apply no further barycentric correction. Never mix in ap_rvs_epoch times, which are OBMT according to a known issue. Raise the DR4 span constant to about 2005 d; the golden-sample obs_time_rv span is 2004 d.
- Provenance: write the DPAC acknowledgement, the Prusti 2016 and Brown/Vallenari 2026b (arXiv 2612.06191) citations, the RVS papers and the CC BY-NC 3.0 IGO licence into every output's metadata and the CLI's end-of-run message. Do not bundle Gaia-derived spectra as package data without checking that the non-commercial licence fits albireo's own licence.
- albireo would be the first public tool to disentangle DR4 epoch RVS spectra of SB2s or run TODCOR on them. gaia-io and lsdb-gaia are retrieval layers only, and harv fits orbits only. This is worth stating in the docs and the JOSS statement of need, since ESA ships no RVS-epoch notebook.

## Open questions

- Are DR4 epoch-spectrum wavelengths in air or vacuum? The product metadata gives only em.wl, and gaia-io lists this as open. The DR3 mean spectra were vacuum. The Sartoretti et al. 2026 data-products paper (arXiv 2612.05093) should say, and has not been read in full.
- Are the epoch spectra already shifted to the solar barycentric rest frame of wavelength (the draft's ESA content-page claim)? Only the time frame was verified (Barycentric TCB). The wavelength frame was not tested directly, for example by checking telluric-free Ca II positions against the epoch RVs.
- The golden-sample rule (gaia_source.grvs_mag < 14) is inferred from two regions only. Does any SB2 reach the golden sample through some other route? A full scan was not done.
- The DR4 dataset DOI is unknown: esdcdoi.esac.esa.int returned 503 on 2026-12-07.
- Is the 49 TB vs 58 TB rvs_epoch_spectrum discrepancy a compression or units difference? It matters for anyone planning the SFTP route.
- How does DataLink latency scale with the number of IDs per call (1, 50, 500)? Only single-source calls were timed, with two running concurrently. The scaling sets the optimal chunk size.
- The DR4 SB2 paper is 'Expected 2027', so SB2-pipeline caveats (template choice, is_reordered semantics, els_probability) are not yet documented beyond the data-model text.
- What per-transit information does the DR4 table rvs_transit_description (listed in lsdb-gaia's CDN map) provide that the reader could use, such as CCD row, window type or AC position? Not examined.
- astroquery 0.4.12's behaviour was read from source but not executed; 0.4.11 with an explicit data_structure was executed and worked.
- The meaning of a masked or empty 'index' array, seen in 2 of 48 transits of the test source, is unconfirmed. Presumably every pixel then has combined_ccds CCDs, following the documented recipe.

## Artifacts

Scratch files of the run; they are not kept in the repository.

- <scratch>/research\taskD_tooling\aq_test.py
- <scratch>/research\taskD_tooling\read_ecsv2.py
- <scratch>/research\taskD_tooling\read_ecsv3.py
- <scratch>/research\taskD_tooling\region_of.py
- <scratch>/research\taskD_tooling\s3ls.py
- <scratch>/research\taskD_tooling\pq_votable.py
- <scratch>/research\taskD_tooling\pq_footer.py
- <scratch>/research\taskD_tooling\cdn_find_source.py
- <scratch>/research\taskD_tooling\cdn_pageindex.py
- <scratch>/research\taskD_tooling\cdn_stats.py
- <scratch>/research\taskD_tooling\cdn_scan_region.py
- <scratch>/research\taskD_tooling\cdn_vs_datalink_spectra.py
- <scratch>/research\taskD_tooling\golden_rule_check.py
- <scratch>/research\taskD_tooling\results_cdn_epd_1605384768664712320.csv
- <scratch>/research\taskD_tooling\results_golden_meta_1605384768664712320.csv
- <scratch>/research\taskD_tooling\results_region_230_golden_source_ids.npy
- <scratch>/research\taskD_tooling\results_tap_region230_file023_rvs.csv
- <scratch>/research\taskD_tooling\results_tap_file023_bright.csv
- <scratch>/research\taskD_tooling\results_tap_missing_from_golden.csv
- <scratch>/research\taskD_tooling\results_tap_sb2_all.csv
- <scratch>/research\taskD_tooling\results_tap_sb2_extgrvs14.csv
- <scratch>/research\taskD_tooling\results_tap_sb2_golden.csv
- <scratch>/research\taskD_tooling\dl\C_unzip\EPOCH_SPECTRUM_RVS_Gaia_DR4_1605384768664712320_DATAMODEL_GAIA.ecsv
- <scratch>/research\taskD_tooling\dl\aq_unzip
- <scratch>/research\taskD_tooling\dl\datalink
- <scratch>/research\taskD_tooling\dl\cdn
- <scratch>/research\taskD_tooling\dl\cosmos
- <scratch>/research\taskD_tooling\dl\gdr4doc
- <scratch>/research\taskD_tooling\dl\lsf
