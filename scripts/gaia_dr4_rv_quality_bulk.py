"""Bulk-repository reader and sample builder for the Gaia DR4 radial-velocity quality study.

The Gaia DR4 bulk repository (https://cdn.gea.esac.esa.int/Gaia/gdr4) serves every table as
Parquet files partitioned by HEALPix region, and it answers HTTP range requests. The RVS
epoch spectra of all sources brighter than G_RVS = 14 are there (the "golden sample",
9 TB in 30,735 files), ordered by ``source_id`` in row groups of about 470 sources and
130 MB. One row group is therefore retrieved in a few seconds, where the DataLink service
returns one source per minute. This script selects row groups that contain reference stars
(radial-velocity standards, APOGEE stars of constant velocity, members of nearby open
clusters), reads the catalogue rows of the same regions, selects the stars of the study
among everything those row groups hold, and writes per-source files that
``gaia_dr4_rv_quality.py`` reads.

It needs ``pyarrow``, which albireo does not depend on; run it with an interpreter that has
``numpy`` and ``pyarrow``. All access is anonymous.

Steps, in order::

    python gaia_dr4_rv_quality_bulk.py plan        # reference stars -> row groups
    python gaia_dr4_rv_quality_bulk.py catalogue   # all_source_rvs + gaia_source rows
    python gaia_dr4_rv_quality_bulk.py select      # the sample (sample.csv)
    python gaia_dr4_rv_quality_bulk.py spectra     # epoch spectra, one file per source
    python gaia_dr4_rv_quality_bulk.py epochs      # published epoch velocities

The reference catalogues are read from ``<work>/reference`` (Soubiran et al. 2018,
J/A+A/616/A7, with Gaia DR4 identifiers; APOGEE DR17 stars with at least three visits and a
velocity scatter of at most 0.2 km/s; Hunt & Reffert 2023 members of nearby clusters).
"""

from __future__ import annotations

import argparse
import csv
import http.client
import io
import itertools
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("RVQ_WORK", REPO / ".cache" / "gaia_dr4_rv_quality"))
BASE = "https://cdn.gea.esac.esa.int/Gaia/gdr4"
USER_AGENT = "python-urllib (astronomy research script)"
PRODUCTS = {
    "spectrum": "Golden_sample/RvsEpochSpectrumGoldenSample",
    "epoch_rv": "Spectroscopy/RvsEpochParametersSingle",
    "rvs": "All-source/AllSourceRvs",
    "source": "GaiaSourceWithRv",
}
N_SAMPLES = 961
SEED = 20261209

#: Columns of ``all_source_rvs`` kept in the catalogue files.
RVS_COLUMNS = (
    "source_id grvs_mag grvs_mag_error external_apparent_grvs radial_velocity_single "
    "radial_velocity_single_error radial_velocity_single_is_valid raw_rad_vel_single_error "
    "rv_single_method_used rv_invalid_reason rv_nb_transits rv_nb_stat_transits "
    "rv_nb_stat_transits_robust rv_nb_deblended_transits nb_transits_total "
    "rv_visibility_periods_used rv_time_duration rv_template_teff rv_template_logg "
    "rv_template_fe_h rv_template_vsini rv_atm_param_origin rv_atm_param_gb_catalogue "
    "rv_atm_param_star_teff rv_atm_param_star_logg rv_atm_param_star_fe_h "
    "rv_expected_sig_to_noise rvs_spec_sig_to_noise rv_median rv_median_error "
    "rv_median_robust rv_mean rv_mean_robust rv_std_dev rv_std_dev_robust rv_mad "
    "rv_amplitude rv_amplitude_robust rv_interquartile_range_robust rv_mean_of_errors "
    "rv_mean_of_errors_robust rv_uwe rv_uwe_robust rv_renormalised_gof rv_chisq_pvalue "
    "rv_abbe_value rv_skewness rv_kurtosis rv_single_outlier_probability rv_mean_ccf_max "
    "vbroad vbroad_error vbroad_is_valid fraction_double_lined fraction_emission_lines "
    "rv_assumed_sb2 has_systemic_rv radial_velocity_sys redetermine_ap_hot_stars "
    "in_gaia_source radial_velocity_scan_angle scan_angle_signal_significance"
).split()

#: Columns of ``gaia_source`` joined to them (``gs_`` is prefixed where a name repeats).
SOURCE_COLUMNS = (
    "source_id ra dec l b ecl_lat parallax parallax_error pmra pmdec ruwe "
    "astrometric_excess_noise visibility_periods_used blended ipd_frac_multi_peak "
    "ipd_frac_odd_win phot_g_mean_mag phot_bp_mean_mag phot_rp_mean_mag bp_rp "
    "radial_velocity radial_velocity_error radial_velocity_origin teff logg mh ag ebpminrp "
    "distance_gspphot phot_variable_flag"
).split()

#: Columns of ``rvs_epoch_parameters_single`` kept per transit.
EPOCH_COLUMNS = (
    "source_id transit_id rv_validity_flag rv_invalid_reason vbroad_validity_flag "
    "grvs_validity_flag emission_lines rv_assumed_sb2 radial_velocity radial_velocity_error "
    "radial_velocity_status rad_vel_bary_corr obs_time_rv raw_radial_velocity_error "
    "radial_velocity_mc_error rv_outlier_probability rv_outlier_condition outlier_status "
    "vbroad vbroad_error grvs_mag grvs_mag_error expected_sig_to_noise rv_systematic_corr"
).split()


# ---------------------------------------------------------------------------
# HTTP and Parquet
# ---------------------------------------------------------------------------


def _get(url: str, headers: dict | None = None, *, timeout: float = 900.0, attempts: int = 6):
    """The body and headers of one GET, repeated after a transport error."""
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": USER_AGENT, **(headers or {})}
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read(), response.headers
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException):
            if attempt == attempts - 1:
                raise
            time.sleep(3.0 * (attempt + 1))
    raise RuntimeError("unreachable")


class RangeFile(io.RawIOBase):
    """A read-only file over HTTP range requests; the tail (the Parquet footer) is kept."""

    def __init__(self, url: str, tail: int = 1 << 17):
        super().__init__()
        self.url = url
        data, headers = _get(url, {"Range": f"bytes=-{tail}"})
        content_range = headers.get("Content-Range")
        self.size = int(content_range.rsplit("/", 1)[1]) if content_range else len(data)
        self._tail_start = self.size - len(data)
        self._tail = data
        self._pos = 0
        self.transferred = len(data)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self._pos = {0: offset, 1: self._pos + offset, 2: self.size + offset}[whence]
        return self._pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self._pos
        start, stop = self._pos, min(self._pos + n, self.size)
        if stop <= start:
            return b""
        if start >= self._tail_start:
            data = self._tail[start - self._tail_start : stop - self._tail_start]
        else:
            data, _ = _get(self.url, {"Range": f"bytes={start}-{stop - 1}"})
            if len(data) != stop - start:
                raise OSError(f"{self.url}: {len(data)} bytes for a range of {stop - start}")
            self.transferred += len(data)
        self._pos = stop
        return data

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def _url(product: str, rel: str) -> str:
    return f"{BASE}/{PRODUCTS[product]}/{rel}"


def listing(product: str) -> dict[str, list[str]]:
    """Per region, the relative paths of a product's files (from its ``_MD5SUM.txt``)."""
    path = WORK / "bulk" / "listing" / f"{product}.txt"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        data, _ = _get(f"{BASE}/{PRODUCTS[product]}/_MD5SUM.txt")
        path.write_bytes(data)
    regions: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 2 or "region=" not in parts[1]:
            continue
        rel = parts[1].removeprefix("./")
        regions.setdefault(rel.split("region=")[1].split("/")[0], []).append(rel)
    return {region: sorted(files) for region, files in regions.items()}


_BASE_PIXELS = "0123456789AB"


def region_of(source_id: int, regions) -> str:
    """The repository region of a source: a prefix of its nested HEALPix index.

    ``source_id >> 35`` is the level-12 nested index. A region name is the base pixel (one
    of twelve characters) followed by one base-4 digit per further level.
    """
    h12 = int(source_id) >> 35
    name = _BASE_PIXELS[h12 >> 24]
    rest = h12 & 0xFFFFFF
    for level in range(13):
        if name in regions:
            return name
        if level < 12:
            name += str((rest >> (2 * (11 - level))) & 3)
    raise KeyError(f"no region holds source {source_id}")


def footer(product: str, rel: str) -> list[dict]:
    """Per row group of a file: its rows and the range of ``source_id`` (cached)."""
    import pyarrow.parquet as pq

    cache = WORK / "bulk" / "footers" / product / (Path(rel).stem + ".json")
    if cache.is_file():
        return json.loads(cache.read_text(encoding="utf-8"))
    meta = pq.ParquetFile(RangeFile(_url(product, rel))).metadata
    first = meta.row_group(0)
    names = [first.column(i).path_in_schema for i in range(first.num_columns)]
    k = names.index("source_id")
    groups = []
    for index in range(meta.num_row_groups):
        group = meta.row_group(index)
        stats = group.column(k).statistics
        groups.append({"rows": group.num_rows, "lo": int(stats.min), "hi": int(stats.max)})
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(groups), encoding="utf-8")
    return groups


def footers(product: str, rels, threads: int = 32) -> dict[str, list[dict]]:
    rels = list(dict.fromkeys(rels))
    with ThreadPoolExecutor(threads) as pool:
        return dict(zip(rels, pool.map(lambda rel: footer(product, rel), rels), strict=False))


def locate(product: str, ids, files: dict[str, list[str]], threads: int = 32) -> dict:
    """``{(rel, group): ids}`` for the row groups whose ``source_id`` range holds each id."""
    by_region: dict[str, list[int]] = {}
    for sid in ids:
        by_region.setdefault(region_of(sid, files), []).append(int(sid))
    known = footers(product, [rel for region in by_region for rel in files[region]], threads)
    out: dict[tuple[str, int], list[int]] = {}
    for region, members in by_region.items():
        members = np.asarray(sorted(members), dtype=np.int64)
        for rel in files[region]:
            for index, group in enumerate(known[rel]):
                lo = int(np.searchsorted(members, group["lo"], "left"))
                hi = int(np.searchsorted(members, group["hi"], "right"))
                if hi > lo:
                    out.setdefault((rel, index), []).extend(members[lo:hi].tolist())
    return out


def read_group(product: str, rel: str, group: int, columns=None):
    """One row group as an Arrow table, and the bytes transferred."""
    import pyarrow.parquet as pq

    handle = RangeFile(_url(product, rel))
    file = pq.ParquetFile(handle)
    if columns is not None:
        columns = [name for name in columns if name in file.schema_arrow.names]
    table = file.read_row_group(group, columns=columns)
    return table, handle.transferred


def _numpy(column) -> np.ndarray:
    """A numpy array of an Arrow column: nulls are NaN, -1, False or the empty string."""
    import pyarrow as pa

    kind = column.type
    if pa.types.is_boolean(kind):
        return column.fill_null(False).to_numpy(zero_copy_only=False).astype(bool)
    if pa.types.is_integer(kind):
        return column.fill_null(-1).to_numpy(zero_copy_only=False).astype(np.int64)
    if pa.types.is_floating(kind):
        values = column.to_numpy(zero_copy_only=False)
        return values if kind == pa.float64() else values.astype(np.float32)
    return np.asarray(column.fill_null("").to_pylist(), dtype=str)


def _columns(table, names=None) -> dict[str, np.ndarray]:
    import pyarrow as pa

    out = {}
    for name in table.column_names if names is None else names:
        if name in table.column_names and not pa.types.is_list(table.schema.field(name).type):
            out[name] = _numpy(table.column(name))
    return out


# ---------------------------------------------------------------------------
# Reference catalogues
# ---------------------------------------------------------------------------


def _float(text) -> float:
    try:
        return float(text)
    except (TypeError, ValueError):
        return float("nan")


def read_soubiran() -> list[dict]:
    """Soubiran et al. (2018) standards that have one probable Gaia DR4 counterpart."""
    path = WORK / "reference" / "soubiran2018_rvstd_dr3_dr4.csv"
    out = []
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if not row["dr4_source_id"] or row["dr4_probable_match"] != "true":
                continue
            out.append(
                {
                    "source_id": int(row["dr4_source_id"]),
                    "ref_name": row["ID"],
                    "ref_rv": _float(row["RV"]),
                    "ref_rv_error": _float(row["eRV"]),
                    "ref_scatter": _float(row["s_RV"]),
                    "ref_n": _float(row["N"]),
                    "ref_baseline_d": _float(row["Tbase"]),
                    "ref_flag": row["Flag"],
                    "sptype": row["SpType"].strip(),
                    "vmag": _float(row["Vmag"]),
                    "ra": _float(row["RA_ICRS"]),
                    "dec": _float(row["DE_ICRS"]),
                }
            )
    return out


def read_apogee() -> dict[str, np.ndarray]:
    """APOGEE DR17 stars of constant velocity that pass the quality selection."""
    path = WORK / "reference" / "apogee_dr17_rvconst_nvis3_vscat0p2.csv"
    names = (
        "hrv hrv_err hrv_scatter nvis snr teff logg m_h rv_teff rv_logg rv_feh vsini hmag ra dec"
    ).split()
    columns: dict[str, list] = {name: [] for name in names}
    ids, labels = [], []
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["katz2023_quality"] != "True" or row["rv_starflag_clean"] != "True":
                continue
            if row["is_duplicate"] == "True" or row["gaiaedr3_source_id"] in ("", "0"):
                continue
            ids.append(int(row["gaiaedr3_source_id"]))
            labels.append(row["apogee_id"])
            for name in names:
                columns[name].append(_float(row[name]))
    out = {name: np.asarray(values, dtype=np.float64) for name, values in columns.items()}
    out["source_id"] = np.asarray(ids, dtype=np.int64)
    out["apogee_id"] = np.asarray(labels)
    _, first = np.unique(out["source_id"], return_index=True)
    return {name: values[first] for name, values in out.items()}


def read_clusters(min_probability: float = 0.7) -> list[dict]:
    path = WORK / "reference" / "hunt2023_members_nearby_clusters.csv"
    out = []
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if _float(row["Prob"]) < min_probability or not row["GaiaDR3"]:
                continue
            out.append(
                {
                    "source_id": int(row["GaiaDR3"]),
                    "cluster": row["Name"],
                    "cluster_probability": _float(row["Prob"]),
                    "bp_rp": _float(row["BP-RP"]),
                    "gmag": _float(row["Gmag"]),
                    "ra": _float(row["RA_ICRS"]),
                    "dec": _float(row["DE_ICRS"]),
                }
            )
    return out


def _spectral_class(sptype: str) -> str:
    """One of B, A, F, G, K, M and ``giant`` (luminosity class III or brighter)."""
    text = sptype.replace(" ", "")
    letter = text[:1].upper()
    if letter not in "OBAFGKM" or not letter:
        return "other"
    if "III" in text or "II" in text.replace("III", ""):
        return "giant"
    return "B" if letter == "O" else letter


# ---------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------


def _spread(items: list[dict], key: str, count: int) -> list[dict]:
    """``count`` items evenly spaced in the order of ``key``."""
    items = sorted((item for item in items if np.isfinite(item[key])), key=lambda i: i[key])
    if len(items) <= count:
        return items
    picks = np.unique(np.round(np.linspace(0, len(items) - 1, count)).astype(int))
    return [items[k] for k in picks]


def command_plan(args) -> None:
    files = listing("spectrum")
    plan: dict[tuple[str, int], dict] = {}

    def add(key, why, members):
        entry = plan.setdefault(key, {"why": [], "anchors": []})
        entry["why"].append(why)
        entry["anchors"].extend(int(m) for m in members)

    # Radial-velocity standards, evenly spaced in V within each spectral class.
    standards = read_soubiran()
    quotas = {
        "B": 99,
        "A": 99,
        "F": args.standards,
        "G": args.standards,
        "K": args.standards,
        "M": args.standards,
        "giant": args.standards,
    }
    chosen = []
    for name, quota in quotas.items():
        pool = [s for s in standards if _spectral_class(s["sptype"]) == name]
        if name not in ("B", "A"):
            pool = [s for s in pool if s["ref_n"] >= 4 and s["ref_scatter"] <= 0.1]
        chosen.extend(_spread(pool, "vmag", quota))
    for key, members in locate("spectrum", [s["source_id"] for s in chosen], files).items():
        add(key, "standard", members)
    print(f"standards: {len(chosen)} chosen, {len(plan)} row groups", flush=True)

    # APOGEE stars of constant velocity: the row groups richest in each category.
    apogee = read_apogee()
    teff = np.where(np.isfinite(apogee["teff"]), apogee["teff"], apogee["rv_teff"])
    logg = np.where(np.isfinite(apogee["logg"]), apogee["logg"], apogee["rv_logg"])
    categories = {
        "apogee_m_dwarf": (teff < 4000) & (logg >= 4.3),
        "apogee_dwarf": (teff >= 4000) & (logg >= 4.0),
        "apogee_giant": logg < 3.5,
        "apogee_metal_poor": apogee["m_h"] < -1.0,
        "apogee_hot": apogee["rv_teff"] >= 7000,
    }
    pixel = apogee["source_id"] >> (35 + 2 * 5)  # nested level 7
    for name, mask in categories.items():
        values, counts = np.unique(pixel[mask], return_counts=True)
        top = values[np.argsort(-counts)[: args.apogee_pixels]]
        ids = apogee["source_id"][mask & np.isin(pixel, top)]
        located = locate("spectrum", ids, files)
        ranked = sorted(located.items(), key=lambda item: -len(set(item[1])))
        taken, per_region = 0, {}
        for key, members in ranked:
            region = key[0].split("region=")[1].split("/")[0]
            if per_region.get(region, 0) >= 2 or taken >= args.apogee_groups:
                continue
            per_region[region] = per_region.get(region, 0) + 1
            add(key, name, sorted(set(members)))
            taken += 1
        print(f"{name}: {int(mask.sum())} stars, {taken} row groups", flush=True)

    # Nearby open clusters: the row groups with the most members, the hot ones weighted.
    members = read_clusters()
    for cluster in sorted({m["cluster"] for m in members}):
        own = [m for m in members if m["cluster"] == cluster and m["gmag"] < 14.0]
        hot = {m["source_id"] for m in own if m["bp_rp"] < 0.6}
        located = locate("spectrum", [m["source_id"] for m in own], files)
        ranked = sorted(
            located.items(),
            key=lambda item: -(len(set(item[1])) + 3 * len(hot.intersection(item[1]))),
        )
        for key, ids in ranked[: args.cluster_groups]:
            if len(set(ids)) >= 6:
                add(key, f"cluster:{cluster}", sorted(set(ids)))
    known = footers("spectrum", [key[0] for key in plan])
    groups = []
    for (rel, index), entry in sorted(plan.items()):
        stats = known[rel][index]
        groups.append(
            {
                "rel": rel,
                "group": index,
                "region": rel.split("region=")[1].split("/")[0],
                "rows": stats["rows"],
                "lo": stats["lo"],
                "hi": stats["hi"],
                "why": sorted(set(entry["why"])),
                "anchors": sorted(set(entry["anchors"])),
            }
        )
    out = WORK / "bulk" / "plan.json"
    out.write_text(json.dumps({"groups": groups}, indent=1), encoding="utf-8")
    rows = sum(group["rows"] for group in groups)
    regions = {group["region"] for group in groups}
    print(f"{len(groups)} row groups in {len(regions)} regions, {rows} transits -> {out}")


def read_plan() -> list[dict]:
    return json.loads((WORK / "bulk" / "plan.json").read_text(encoding="utf-8"))["groups"]


# ---------------------------------------------------------------------------
# catalogue
# ---------------------------------------------------------------------------


def _region_catalogue(region: str, ranges: list[tuple[int, int]]) -> str:
    """Write ``catalogue/<region>.npz``: the sources of interest in one region."""
    import pyarrow.parquet as pq

    out = WORK / "catalogue" / f"{region}.npz"
    if out.is_file():
        return f"{region}: present"
    t0 = time.time()
    tables = {}
    for product, wanted in (("rvs", RVS_COLUMNS), ("source", SOURCE_COLUMNS)):
        parts = []
        for rel in listing(product)[region]:
            data, _ = _get(_url(product, rel))
            file = pq.ParquetFile(io.BytesIO(data))
            names = [name for name in wanted if name in file.schema_arrow.names]
            parts.append(_columns(file.read(columns=names)))
        tables[product] = {name: np.concatenate([p[name] for p in parts]) for name in parts[0]}
    rvs, source = tables["rvs"], tables["source"]
    sid = rvs["source_id"]
    magnitude = np.where(
        np.isfinite(rvs["grvs_mag"]), rvs["grvs_mag"], rvs["external_apparent_grvs"]
    )
    inside = np.zeros(sid.size, dtype=bool)
    for lo, hi in ranges:
        inside |= (sid >= lo) & (sid <= hi)
    keep = inside | (rvs["radial_velocity_single_is_valid"] & (magnitude <= 12.1))
    result = {name: values[keep] for name, values in rvs.items()}
    result["in_plan"] = inside[keep]
    order = np.argsort(source["source_id"])
    where = np.searchsorted(source["source_id"][order], result["source_id"])
    where = np.clip(where, 0, order.size - 1)
    matched = source["source_id"][order][where] == result["source_id"]
    for name, values in source.items():
        if name == "source_id":
            continue
        target = f"gs_{name}" if name in result else name
        column = values[order][where]
        if column.dtype.kind == "f":
            column = np.where(matched, column, np.nan).astype(column.dtype)
        elif column.dtype.kind == "U":
            column = np.where(matched, column, "")
        else:
            column = np.where(matched, column, -1)
        result[target] = column
    result["in_gaia_source_with_rv"] = matched
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **result)
    elapsed = time.time() - t0
    return f"{region}: {int(keep.sum())} sources ({int(inside.sum())} in plan), {elapsed:.0f} s"


def command_catalogue(args) -> None:
    ranges: dict[str, list[tuple[int, int]]] = {}
    for group in read_plan():
        ranges.setdefault(group["region"], []).append((group["lo"], group["hi"]))
    with ThreadPoolExecutor(args.threads) as pool:
        for line in pool.map(lambda item: _region_catalogue(*item), sorted(ranges.items())):
            print(line, flush=True)


def read_catalogue(regions=None) -> dict[str, np.ndarray]:
    """The catalogue rows of the given regions (all regions on disk by default)."""
    paths = sorted((WORK / "catalogue").glob("*.npz"))
    if regions is not None:
        paths = [path for path in paths if path.stem in set(regions)]
    parts = []
    for path in paths:
        with np.load(path) as data:
            part = {name: data[name] for name in data.files}
        part["region"] = np.full(part["source_id"].size, path.stem)
        parts.append(part)
    names = [name for name in parts[0] if all(name in part for part in parts)]
    return {name: np.concatenate([part[name] for part in parts]) for name in names}


# ---------------------------------------------------------------------------
# select
# ---------------------------------------------------------------------------


def _separation_arcsec(ra1, dec1, ra2, dec2):
    d_ra = (np.asarray(ra1) - np.asarray(ra2)) * np.cos(np.radians(dec1))
    return 3600.0 * np.hypot(d_ra, np.asarray(dec1) - np.asarray(dec2))


def command_select(args) -> None:
    rng = np.random.default_rng(SEED)
    plan = read_plan()
    cat = read_catalogue({group["region"] for group in plan})
    cat = {name: values[cat["in_plan"]] for name, values in cat.items()}
    order = np.argsort(cat["source_id"])
    cat = {name: values[order] for name, values in cat.items()}
    sid = cat["source_id"]
    n = sid.size
    magnitude = np.where(
        np.isfinite(cat["grvs_mag"]), cat["grvs_mag"], cat["external_apparent_grvs"]
    )

    def rows_of(ids):
        ids = np.asarray(ids, dtype=np.int64)
        where = np.clip(np.searchsorted(sid, ids), 0, n - 1)
        return where, sid[where] == ids

    extra: dict[str, np.ndarray] = {
        "ref_set": np.full(n, "", dtype="U16"),
        "ref_name": np.full(n, "", dtype="U32"),
        "ref_rv": np.full(n, np.nan),
        "ref_rv_error": np.full(n, np.nan),
        "ref_scatter": np.full(n, np.nan),
        "ref_n": np.full(n, np.nan),
        "ref_baseline_d": np.full(n, np.nan),
        "ref_flag": np.full(n, "", dtype="U8"),
        "ref_sptype": np.full(n, "", dtype="U16"),
        "apogee_teff": np.full(n, np.nan),
        "apogee_logg": np.full(n, np.nan),
        "apogee_m_h": np.full(n, np.nan),
        "apogee_vsini": np.full(n, np.nan),
        "cluster": np.full(n, "", dtype="U24"),
        "cluster_probability": np.full(n, np.nan),
    }
    # APOGEE first, so that a standard that is also an APOGEE star keeps the standard's entry.
    apogee = read_apogee()
    where, found = rows_of(apogee["source_id"])
    # APOGEE positions are those of 2MASS (epoch about 2000); Gaia DR4 is at J2017.5.
    years = 17.5
    pmra = np.nan_to_num(cat["pmra"][where].astype(np.float64))
    pmdec = np.nan_to_num(cat["pmdec"][where].astype(np.float64))
    dec_then = cat["dec"][where] - years * pmdec / 3.6e6
    ra_then = cat["ra"][where] - years * pmra / 3.6e6 / np.cos(np.radians(cat["dec"][where]))
    near = _separation_arcsec(apogee["ra"], apogee["dec"], ra_then, dec_then) < 3.0
    ok = found & near
    extra["ref_set"][where[ok]] = "apogee"
    extra["ref_name"][where[ok]] = apogee["apogee_id"][ok]
    extra["ref_rv"][where[ok]] = apogee["hrv"][ok]
    extra["ref_rv_error"][where[ok]] = apogee["hrv_err"][ok]
    extra["ref_scatter"][where[ok]] = apogee["hrv_scatter"][ok]
    extra["ref_n"][where[ok]] = apogee["nvis"][ok]
    teff = np.where(np.isfinite(apogee["teff"]), apogee["teff"], apogee["rv_teff"])
    logg = np.where(np.isfinite(apogee["logg"]), apogee["logg"], apogee["rv_logg"])
    extra["apogee_teff"][where[ok]] = teff[ok]
    extra["apogee_logg"][where[ok]] = logg[ok]
    extra["apogee_m_h"][where[ok]] = apogee["m_h"][ok]
    extra["apogee_vsini"][where[ok]] = apogee["vsini"][ok]
    print(f"APOGEE: {int(ok.sum())} matched ({int((found & ~near).sum())} rejected by position)")

    standards = read_soubiran()
    where, found = rows_of([s["source_id"] for s in standards])
    count = 0
    for star, row, hit in zip(standards, where, found, strict=False):
        if not hit:
            continue
        count += 1
        extra["ref_set"][row] = "standard"
        for name in (
            "ref_name",
            "ref_rv",
            "ref_rv_error",
            "ref_scatter",
            "ref_n",
            "ref_baseline_d",
            "ref_flag",
        ):
            extra[name][row] = star[name]
        extra["ref_sptype"][row] = star["sptype"][:16]
    print(f"standards: {count} matched")

    members = read_clusters()
    where, found = rows_of([m["source_id"] for m in members])
    count = 0
    for star, row, hit in zip(members, where, found, strict=False):
        if (
            hit
            and _separation_arcsec(star["ra"], star["dec"], cat["ra"][row], cat["dec"][row]) < 1.5
        ):
            extra["cluster"][row] = star["cluster"]
            extra["cluster_probability"][row] = star["cluster_probability"]
            count += 1
    print(f"cluster members: {count} matched")

    # The row group of each source; a source on a boundary may be split, so it is left out.
    group_index = np.full(n, -1)
    boundary = np.zeros(n, dtype=bool)
    for k, group in enumerate(plan):
        inside = (sid >= group["lo"]) & (sid <= group["hi"])
        group_index[inside] = k
        boundary |= (sid == group["lo"]) | (sid == group["hi"])
    transits = cat["rv_nb_transits"]
    hot = cat["rv_template_teff"] >= 7500
    m_dwarf = (cat["rv_template_teff"] < 4000) & (cat["rv_template_logg"] >= 4.0)
    usable = (
        (group_index >= 0)
        & ~boundary
        & cat["radial_velocity_single_is_valid"]
        & (transits >= args.min_transits)
    )
    reference = (extra["ref_set"] != "") | (extra["cluster"] != "")
    take = usable & (
        reference | (magnitude < 11.0) | (hot & (magnitude < 12.0)) | (m_dwarf & (magnitude < 13.0))
    )
    for lo, hi, cap in (
        (11.0, 12.0, args.cap_11),
        (12.0, 13.0, args.cap_12),
        (13.0, 14.0, args.cap_13),
    ):
        band = usable & ~take & (magnitude >= lo) & (magnitude < hi)
        for k in range(len(plan)):
            rows = np.flatnonzero(band & (group_index == k))
            take[rng.permutation(rows)[:cap]] = True
    rows = np.flatnonzero(take)
    table = {name: values[rows] for name, values in cat.items()}
    table.update({name: values[rows] for name, values in extra.items()})
    table["grvs"] = magnitude[rows]
    table["group_rel"] = np.asarray([plan[k]["rel"] for k in group_index[rows]])
    table["group_index"] = np.asarray([plan[k]["group"] for k in group_index[rows]])
    table["plan_row"] = group_index[rows]
    path = WORK / "sample.csv"
    names = ["source_id"] + [name for name in table if name != "source_id"]
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(names)
        for k in range(rows.size):
            writer.writerow([table[name][k] for name in names])
    edges = [0, 6, 7, 8, 9, 10, 11, 12, 13, 14.5]
    histogram = np.histogram(table["grvs"], edges)[0]
    print(f"{rows.size} sources -> {path}")
    print(
        "  by G_RVS",
        dict(
            zip(
                [f"{a}-{b}" for a, b in itertools.pairwise(edges)], histogram.tolist(), strict=False
            )
        ),
    )
    for name in ("standard", "apogee"):
        print(f"  {name}: {int((table['ref_set'] == name).sum())}")
    print(f"  cluster members: {int((table['cluster'] != '').sum())}")
    print(f"  hot (template >= 7500 K): {int((table['rv_template_teff'] >= 7500).sum())}")


def read_sample() -> list[dict]:
    with open(WORK / "sample.csv", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


# ---------------------------------------------------------------------------
# spectra
# ---------------------------------------------------------------------------


def _fixed_lists(column, width: int, dtype) -> np.ndarray:
    """A ``(rows, width)`` array of a list column whose lists all have ``width`` items."""
    array = column.combine_chunks()
    lengths = array.value_lengths().to_numpy(zero_copy_only=False)
    if array.null_count or not np.all(lengths == width):
        raise ValueError(f"lists are not all of length {width}")
    return array.flatten().to_numpy(zero_copy_only=False).astype(dtype).reshape(-1, width)


def _spectrum_group(rel: str, group: int, wanted: np.ndarray) -> str:
    import pyarrow as pa

    wanted = wanted[[not (WORK / "spectra" / f"{sid}.npz").is_file() for sid in wanted]]
    if not wanted.size:
        return f"{Path(rel).stem} group {group}: present"
    t0 = time.time()
    table, transferred = read_group("spectrum", rel, group)
    keep = np.isin(table.column("source_id").to_numpy(zero_copy_only=False), wanted)
    table = table.filter(pa.array(keep))
    scalars = _columns(table)
    flux = _fixed_lists(table.column("flux"), N_SAMPLES, np.float32)
    error = _fixed_lists(table.column("flux_error"), N_SAMPLES, np.float32)
    index = table.column("index").to_pylist()
    counts = table.column("combined_ccd_in_index").to_pylist()
    ccds = np.repeat(np.maximum(scalars["combined_ccds"], 0)[:, None], N_SAMPLES, axis=1).astype(
        np.int8
    )
    for k, (where, values) in enumerate(zip(index, counts, strict=False)):
        if where is not None and values is not None and len(where) == len(values):
            ccds[k, np.asarray(where, dtype=np.int64)] = np.asarray(values, dtype=np.int8)
    sid = scalars["source_id"]
    written = 0
    (WORK / "spectra").mkdir(parents=True, exist_ok=True)
    for source in np.unique(sid):
        rows = np.flatnonzero(sid == source)
        rows = rows[np.lexsort((scalars["transit_id"][rows], scalars["obs_time_rv"][rows]))]
        np.savez(
            WORK / "spectra" / f"{source}.npz",
            transit_id=scalars["transit_id"][rows],
            obs_time_rv=scalars["obs_time_rv"][rows],
            flux=flux[rows],
            flux_error=error[rows],
            combined_ccds=np.maximum(scalars["combined_ccds"][rows], 0).astype(np.int16),
            deblended_ccds=np.maximum(scalars["deblended_ccds"][rows], 0).astype(np.int16),
            ccds=ccds[rows],
            normalisation_method=scalars["normalisation_method"][rows].astype(np.int16),
            is_contaminated=scalars["is_contaminated"][rows],
            solution_id=scalars["solution_id"][rows],
        )
        written += 1
    return (
        f"{Path(rel).stem} group {group}: {written} of {wanted.size} sources, "
        f"{transferred / 1e6:.0f} MB, {time.time() - t0:.0f} s"
    )


def command_spectra(args) -> None:
    by_group: dict[tuple[str, int], list[int]] = {}
    for row in read_sample():
        by_group.setdefault((row["group_rel"], int(row["group_index"])), []).append(
            int(row["source_id"])
        )
    jobs = sorted(by_group.items())[args.offset :: args.stride]
    print(f"{len(jobs)} row groups", flush=True)

    def run(item):
        (rel, group), ids = item
        try:
            return _spectrum_group(rel, group, np.asarray(sorted(ids), dtype=np.int64))
        except Exception as exc:
            return f"{Path(rel).stem} group {group}: FAILED {exc!r}"

    with ThreadPoolExecutor(args.threads) as pool:
        for done, line in enumerate(pool.map(run, jobs), 1):
            print(f"[{done}/{len(jobs)}] {line}", flush=True)


# ---------------------------------------------------------------------------
# epochs
# ---------------------------------------------------------------------------

_TIER1_COLUMNS = (
    "source_id transit_id obs_time_rv radial_velocity radial_velocity_error "
    "raw_radial_velocity_error rv_invalid_reason radial_velocity_status "
    "rv_outlier_probability outlier_status emission_lines rv_assumed_sb2 grvs_mag "
    "expected_sig_to_noise rv_systematic_corr vbroad"
).split()


def _epoch_group(rel: str, group: int, wanted: np.ndarray) -> str:
    stem = f"{Path(rel).stem}_g{group}"
    tier1 = WORK / "tier1" / f"{stem}.npz"
    if tier1.is_file():
        return f"{stem}: present"
    t0 = time.time()
    table, transferred = read_group("epoch_rv", rel, group, EPOCH_COLUMNS)
    columns = _columns(table)
    del table
    sid = columns["source_id"]
    # The published epoch velocities of the selected sources, valid or not.
    (WORK / "epoch_rv").mkdir(parents=True, exist_ok=True)
    rows = np.flatnonzero(np.isin(sid, wanted))
    written = 0
    if rows.size:
        own = sid[rows]
        starts = np.flatnonzero(np.r_[True, own[1:] != own[:-1]])
        stops = np.r_[starts[1:], own.size]
        for a, b in zip(starts, stops, strict=False):
            part = rows[a:b]
            np.savez(
                WORK / "epoch_rv" / f"{own[a]}.npz", **{n: v[part] for n, v in columns.items()}
            )
            written += 1
    # Every valid epoch velocity of the row group, for the catalogue-level statistics.
    valid = columns["rv_validity_flag"]
    tier1.parent.mkdir(parents=True, exist_ok=True)
    np.savez(tier1, **{name: columns[name][valid] for name in _TIER1_COLUMNS})
    return (
        f"{stem}: {written} sources, {int(valid.sum())} valid of {sid.size} transits, "
        f"{transferred / 1e6:.0f} MB, {time.time() - t0:.0f} s"
    )


def command_epochs(args) -> None:
    files = listing("epoch_rv")
    sample = np.asarray(sorted(int(row["source_id"]) for row in read_sample()), dtype=np.int64)
    located = locate("epoch_rv", sample, files, args.threads)
    jobs = sorted(located.items())[args.offset :: args.stride]
    print(f"{len(jobs)} row groups for {sample.size} sources", flush=True)

    def run(item):
        (rel, group), ids = item
        try:
            return _epoch_group(rel, group, np.asarray(sorted(set(ids)), dtype=np.int64))
        except Exception as exc:
            return f"{Path(rel).stem} group {group}: FAILED {exc!r}"

    with ThreadPoolExecutor(args.threads) as pool:
        for done, line in enumerate(pool.map(run, jobs), 1):
            print(f"[{done}/{len(jobs)}] {line}", flush=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--standards", type=int, default=32, help="standards per spectral class")
    plan.add_argument("--apogee-pixels", type=int, default=40)
    plan.add_argument("--apogee-groups", type=int, default=10)
    plan.add_argument("--cluster-groups", type=int, default=2)
    plan.set_defaults(run=command_plan)
    catalogue = sub.add_parser("catalogue")
    catalogue.add_argument("--threads", type=int, default=4)
    catalogue.set_defaults(run=command_catalogue)
    select = sub.add_parser("select")
    select.add_argument("--min-transits", type=int, default=8)
    select.add_argument("--cap-11", type=int, default=15)
    select.add_argument("--cap-12", type=int, default=6)
    select.add_argument("--cap-13", type=int, default=6)
    select.set_defaults(run=command_select)
    for name, run in (("spectra", command_spectra), ("epochs", command_epochs)):
        command = sub.add_parser(name)
        command.add_argument("--threads", type=int, default=3)
        command.add_argument("--offset", type=int, default=0)
        command.add_argument("--stride", type=int, default=1)
        command.set_defaults(run=run)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    sys.exit(main())
