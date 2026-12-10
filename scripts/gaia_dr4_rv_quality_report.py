"""Analysis of the Gaia DR4 radial-velocity quality study.

``reduce`` turns the published epoch velocities of the downloaded regions (the files of
``<work>/tier1``, written by ``gaia_dr4_rv_quality_bulk.py epochs``) into one row per
source and one row per pair of transits taken 106 minutes apart, joined with the
catalogue rows and the ground-based references.

Usage::

    python scripts/gaia_dr4_rv_quality_report.py reduce
"""

from __future__ import annotations

import argparse
import csv
import itertools
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("RVQ_WORK", REPO / ".cache" / "gaia_dr4_rv_quality"))

#: Half the 15.85-84.15 percentile range is the robust dispersion of the DR4 papers.
Q_LOW, Q_HIGH = 0.1585, 0.8415
PAIR_WINDOW_D = 0.1
MIN_TRANSITS = 5


def group_quantiles(values, starts, counts, quantiles):
    """Quantiles of each group of ``values``, which is sorted within every group."""
    out = []
    last = starts + counts - 1
    for q in quantiles:
        position = starts + q * (counts - 1)
        low = np.floor(position).astype(np.int64)
        high = np.minimum(low + 1, last)
        weight = position - low
        out.append(values[low] * (1.0 - weight) + values[high] * weight)
    return out


def robust_width(values, starts, counts):
    low, high = group_quantiles(values, starts, counts, (Q_LOW, Q_HIGH))
    return 0.5 * (high - low)


def reduce_file(path: Path) -> tuple[dict, dict]:
    """Per-source statistics and transit pairs of one file of valid epoch velocities."""
    with np.load(path) as stored:
        data = {name: stored[name] for name in stored.files}
    order = np.lexsort((data["obs_time_rv"], data["source_id"]))
    data = {name: values[order] for name, values in data.items()}
    sid = data["source_id"]
    good = np.isfinite(data["radial_velocity"]) & (data["radial_velocity_error"] > 0)
    data = {name: values[good] for name, values in data.items()}
    sid = data["source_id"]
    ids, starts, counts = np.unique(sid, return_index=True, return_counts=True)
    # A source at either end of a row group may continue in the next file.
    inner = np.ones(ids.size, dtype=bool)
    inner[[0, -1]] = False
    group = np.repeat(np.arange(ids.size), counts)
    v = data["radial_velocity"].astype(np.float64)
    error = data["radial_velocity_error"].astype(np.float64)
    raw = data["raw_radial_velocity_error"].astype(np.float64)
    time = data["obs_time_rv"]

    def sorted_within(values):
        return values[np.lexsort((values, group))]

    median, low, high = group_quantiles(sorted_within(v), starts, counts, (0.5, Q_LOW, Q_HIGH))
    pull = (v - median[group]) / error
    out = {
        "source_id": ids,
        "n": counts,
        "v_median": median,
        "s_robust": 0.5 * (high - low),
        "s_std": np.sqrt(
            np.maximum(
                np.add.reduceat((v - median[group]) ** 2, starts) / np.maximum(counts - 1, 1), 0
            )
        ),
        "error_median": group_quantiles(sorted_within(error), starts, counts, (0.5,))[0],
        "error_rms": np.sqrt(np.add.reduceat(error**2, starts) / counts),
        "raw_median": group_quantiles(sorted_within(raw), starts, counts, (0.5,))[0],
        "z_robust": robust_width(sorted_within(pull), starts, counts),
        "z_rms": np.sqrt(np.add.reduceat(pull**2, starts) / np.maximum(counts - 1, 1)),
        "grvs_epoch": group_quantiles(
            sorted_within(np.nan_to_num(data["grvs_mag"].astype(np.float64), nan=99.0)),
            starts,
            counts,
            (0.5,),
        )[0],
        "snr_median": group_quantiles(
            sorted_within(
                np.nan_to_num(data["expected_sig_to_noise"].astype(np.float64), nan=-1.0)
            ),
            starts,
            counts,
            (0.5,),
        )[0],
        "corr_median": group_quantiles(
            sorted_within(np.nan_to_num(data["rv_systematic_corr"].astype(np.float64), nan=0.0)),
            starts,
            counts,
            (0.5,),
        )[0],
        "time_span": np.maximum.reduceat(time, starts) - np.minimum.reduceat(time, starts),
    }
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(raw > 0, (error**2 - 0.02) / raw**2, np.nan)
    ratio = np.nan_to_num(ratio, nan=-1.0)
    out["inflation_median"] = group_quantiles(sorted_within(ratio), starts, counts, (0.5,))[0]
    keep = inner & (counts >= MIN_TRANSITS)
    out = {name: values[keep] for name, values in out.items()}

    # Consecutive transits of one source within the window: the two fields of view of one
    # spin of the satellite, 106 minutes apart.
    same = (sid[1:] == sid[:-1]) & (time[1:] - time[:-1] < PAIR_WINDOW_D)
    same &= keep[group[1:]]
    first = np.flatnonzero(same)
    transit = data["transit_id"]
    pairs = {
        "source_id": sid[first],
        "dv": (v[first + 1] - v[first]).astype(np.float32),
        "error_a": error[first].astype(np.float32),
        "error_b": error[first + 1].astype(np.float32),
        "raw_a": raw[first].astype(np.float32),
        "raw_b": raw[first + 1].astype(np.float32),
        "dt": (time[first + 1] - time[first]).astype(np.float32),
        "fov_a": (1 + ((transit[first] >> 15) & 3)).astype(np.int8),
        "fov_b": (1 + ((transit[first + 1] >> 15) & 3)).astype(np.int8),
        "row_a": ((transit[first] >> 12) & 7).astype(np.int8),
        "row_b": ((transit[first + 1] >> 12) & 7).astype(np.int8),
        "grvs": data["grvs_mag"][first].astype(np.float32),
        "time": time[first].astype(np.float32),
    }
    return out, pairs


def read_catalogue() -> dict[str, np.ndarray]:
    parts = []
    for path in sorted((WORK / "catalogue").glob("*.npz")):
        with np.load(path) as stored:
            part = {name: stored[name] for name in stored.files}
        part["region"] = np.full(part["source_id"].size, path.stem)
        parts.append(part)
    names = [name for name in parts[0] if all(name in part for part in parts)]
    table = {name: np.concatenate([part[name] for part in parts]) for name in names}
    _, first = np.unique(table["source_id"], return_index=True)
    return {name: values[first] for name, values in table.items()}


def _float(text) -> float:
    try:
        return float(text)
    except (TypeError, ValueError):
        return float("nan")


def read_references() -> dict[str, np.ndarray]:
    """Reference velocities by Gaia identifier: standards first, then APOGEE."""
    ids, rv, error, scatter, count, kind = [], [], [], [], [], []
    teff, logg, m_h, baseline, sptype = [], [], [], [], []
    path = WORK / "reference" / "soubiran2018_rvstd_dr3_dr4.csv"
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["dr4_source_id"] and row["dr4_probable_match"] == "true":
                ids.append(int(row["dr4_source_id"]))
                rv.append(_float(row["RV"]))
                error.append(_float(row["eRV"]))
                scatter.append(_float(row["s_RV"]))
                count.append(_float(row["N"]))
                kind.append("standard")
                teff.append(float("nan"))
                logg.append(float("nan"))
                m_h.append(float("nan"))
                baseline.append(_float(row["Tbase"]))
                sptype.append(row["SpType"][:12])
    path = WORK / "reference" / "apogee_dr17_rvconst_nvis3_vscat0p2.csv"
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["katz2023_quality"] != "True" or row["rv_starflag_clean"] != "True":
                continue
            if row["is_duplicate"] == "True" or row["gaiaedr3_source_id"] in ("", "0"):
                continue
            ids.append(int(row["gaiaedr3_source_id"]))
            rv.append(_float(row["hrv"]))
            error.append(_float(row["hrv_err"]))
            scatter.append(_float(row["hrv_scatter"]))
            count.append(_float(row["nvis"]))
            kind.append("apogee")
            teff.append(_float(row["teff"]))
            logg.append(_float(row["logg"]))
            m_h.append(_float(row["m_h"]))
            baseline.append(float("nan"))
            sptype.append("")
    table = {
        "source_id": np.asarray(ids, dtype=np.int64),
        "ref_rv": np.asarray(rv),
        "ref_rv_error": np.asarray(error),
        "ref_scatter": np.asarray(scatter),
        "ref_n": np.asarray(count),
        "ref_set": np.asarray(kind),
        "ref_teff": np.asarray(teff),
        "ref_logg": np.asarray(logg),
        "ref_m_h": np.asarray(m_h),
        "ref_baseline_d": np.asarray(baseline),
        "ref_sptype": np.asarray(sptype),
    }
    _, first = np.unique(table["source_id"], return_index=True)  # the first entry wins
    return {name: values[first] for name, values in table.items()}


def join(left_ids, right: dict[str, np.ndarray], prefix: str = "") -> dict[str, np.ndarray]:
    """Columns of ``right`` at the rows of ``left_ids`` (NaN, -1 or '' where absent)."""
    order = np.argsort(right["source_id"])
    where = np.clip(np.searchsorted(right["source_id"][order], left_ids), 0, order.size - 1)
    found = right["source_id"][order][where] == left_ids
    out = {f"{prefix}matched": found}
    for name, values in right.items():
        if name == "source_id":
            continue
        column = values[order][where]
        if column.dtype.kind == "f":
            column = np.where(found, column, np.nan)
        elif column.dtype.kind == "U":
            column = np.where(found, column, "")
        elif column.dtype.kind == "b":
            column = np.where(found, column, False)
        else:
            column = np.where(found, column, -1)
        out[f"{prefix}{name}"] = column
    return out


def command_reduce(args) -> None:
    sources: dict[str, list] = {}
    pairs: dict[str, list] = {}
    paths = sorted((WORK / "tier1").glob("*.npz"))
    for done, path in enumerate(paths, 1):
        one, two = reduce_file(path)
        for name, values in one.items():
            sources.setdefault(name, []).append(values)
        for name, values in two.items():
            pairs.setdefault(name, []).append(values)
        if done % 25 == 0 or done == len(paths):
            print(f"{done}/{len(paths)} files", flush=True)
    table = {name: np.concatenate(parts) for name, parts in sources.items()}
    _, first = np.unique(table["source_id"], return_index=True)
    table = {name: values[first] for name, values in table.items()}
    table.update(join(table["source_id"], read_catalogue(), "cat_"))
    table.update(join(table["source_id"], read_references(), "ref_"))
    out = WORK / "results"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "tier1_sources.npz", **table)
    pair_table = {name: np.concatenate(parts) for name, parts in pairs.items()}
    np.savez(out / "tier1_pairs.npz", **pair_table)
    print(
        f"{table['source_id'].size} sources ({int(table['cat_matched'].sum())} with catalogue "
        f"rows, {int(table['ref_matched'].sum())} with a reference), "
        f"{pair_table['dv'].size} pairs -> {out}"
    )


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

#: Bin centres in G_RVS; every bin is 0.5 mag wide.
MAG_CENTRES = tuple(np.arange(4.0, 14.01, 0.5).round(2).tolist())
TEFF_EDGES = (3100, 3700, 4250, 5000, 5750, 6500, 7500, 9000, 12000, 20000)
#: The values read from the DR4 papers (A_claims.md), by G_RVS.
CLAIM_PRECISION = {
    4.0: 0.16,
    5.0: 0.18,
    6.0: 0.20,
    7.0: 0.24,
    8.0: 0.36,
    9.0: 0.48,
    10.0: 0.78,
    11.0: 1.5,
    12.0: 3.1,
    13.0: 7.2,
    13.5: 10.4,
    14.0: 18.5,
}
CLAIM_Z_ALL = {
    4.0: 0.70,
    5.0: 0.62,
    5.75: 0.57,
    7.0: 0.84,
    8.0: 0.81,
    9.0: 0.75,
    10.0: 0.80,
    11.0: 0.95,
    12.0: 0.98,
    13.0: 0.99,
    13.5: 1.03,
}
# Fig. 16 of Blomme et al., the best ground-based reference stars (as read): ranges only
CLAIM_Z_BEST = {(5.0, 8.0): (0.82, 0.97), (8.25, 10.5): (0.86, 0.90), (11.5, 13.5): (1.0, 1.0)}

CLAIM_SQRT_B = {
    4.0: 0.90,
    5.0: 0.63,
    6.0: 0.58,
    7.0: 0.75,
    8.0: 0.96,
    9.0: 1.11,
    10.0: 1.17,
    11.0: 1.16,
    12.0: 1.21,
    13.0: 1.54,
    14.0: 2.27,
}
#: The quintic of the documentation for B(G) (eq. 6.7), highest power first.
B_COEFFICIENTS = (
    7.8146038320653192e-04,
    -2.8485029136372929e-02,
    3.8110718469028160e-01,
    -2.2406743009303907,
    5.3790510926722277,
    -2.7580932807261211,
)


def width(values) -> float:
    """Half the 15.85-84.15 percentile range."""
    values = np.asarray(values, dtype=np.float64)
    if values.size < 2:
        return float("nan")
    low, high = np.quantile(values, [Q_LOW, Q_HIGH])
    return 0.5 * float(high - low)


def width_error(values, rng, draws: int = 60, cap: int = 40000) -> float:
    """Bootstrap standard error of :func:`width`."""
    values = np.asarray(values, dtype=np.float64)
    if values.size < 8:
        return float("nan")
    scale = 1.0
    if values.size > cap:
        scale = (cap / values.size) ** 0.5
        values = rng.choice(values, cap, replace=False)
    samples = [width(rng.choice(values, values.size)) for _ in range(draws)]
    return float(np.std(samples)) * scale


def median_error(values) -> float:
    """Standard error of a median from the robust dispersion."""
    values = np.asarray(values)
    return 1.2533 * width(values) / max(values.size, 1) ** 0.5


def small_sample_expectation(max_n: int = 200, draws: int = 8000, seed: int = 5) -> np.ndarray:
    """Median of the per-source robust dispersion for ``n`` unit Gaussian values.

    Entry ``n`` is the median, over sources, of half the 15.85-84.15 percentile range of
    ``n`` values about their own median. It is below one for a finite sample (0.91 at 20
    transits), so a published error that is exactly right gives a statistic below one.
    """
    cache = WORK / "results" / f"small_sample_{max_n}_{draws}_{seed}.npy"
    if cache.is_file():
        return np.load(cache)
    rng = np.random.default_rng(seed)
    out = np.full(max_n + 1, np.nan)
    for n in range(3, max_n + 1):
        x = rng.standard_normal((draws, n))
        x -= np.median(x, axis=1, keepdims=True)
        low, high = np.quantile(x, [Q_LOW, Q_HIGH], axis=1)
        out[n] = np.median(0.5 * (high - low))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, out)
    return out


def expectation_for(counts) -> np.ndarray:
    table = small_sample_expectation()
    return table[np.clip(np.asarray(counts, dtype=np.int64), 3, table.size - 1)]


def weighted_mean(values, errors) -> tuple[float, float]:
    weight = 1.0 / np.asarray(errors, dtype=np.float64) ** 2
    total = weight.sum()
    if not total > 0:
        return float("nan"), float("nan")
    return float(np.sum(weight * values) / total), float(total**-0.5)


MODEL_FLOOR_VARIANCE = 0.02  # (km/s)^2, the constant term of the documented error model


def implied_floor(dv, error_a, error_b, removed: float = 0.0) -> float:
    """The per-transit term that gives the pairs a unit pull when added in quadrature.

    ``removed`` is a variance each error already contains (the constant of the published
    model), taken out first. NaN where the errors are large enough without any floor.
    """
    dv = np.asarray(dv, dtype=np.float64)
    base = np.clip(np.asarray(error_a, dtype=np.float64) ** 2 - removed, 1e-8, None)
    base = base + np.clip(np.asarray(error_b, dtype=np.float64) ** 2 - removed, 1e-8, None)
    if dv.size < 100 or width(dv / np.sqrt(base)) <= 1.0:
        return float("nan")
    low, high = 0.0, 2.0
    for _ in range(40):
        middle = 0.5 * (low + high)
        if width(dv / np.sqrt(base + 2.0 * middle**2)) > 1.0:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def clustered_error(groups: list[np.ndarray], rng, draws: int = 2000) -> float:
    """Standard error of a median over members of clusters, resampling clusters then members."""
    if len(groups) < 2:
        return float("nan")
    medians = np.empty(draws)
    for k in range(draws):
        pick = rng.integers(0, len(groups), len(groups))
        medians[k] = np.median(
            np.concatenate([rng.choice(groups[i], groups[i].size) for i in pick])
        )
    return float(np.std(medians))


def load_tier1() -> tuple[dict, dict]:
    sources = dict(np.load(WORK / "results" / "tier1_sources.npz"))
    pairs = dict(np.load(WORK / "results" / "tier1_pairs.npz"))
    sources["expectation"] = expectation_for(sources["n"])
    sources["z_corrected"] = sources["z_robust"] / sources["expectation"]
    sources["s_corrected"] = sources["s_robust"] / sources["expectation"]
    reference = sources["ref_matched"]
    with np.errstate(invalid="ignore"):
        sources["constant"] = reference & (np.abs(sources["v_median"] - sources["ref_ref_rv"]) < 10)
    # template temperature of the pairs, from the catalogue rows of their sources
    where = np.clip(
        np.searchsorted(sources["source_id"], pairs["source_id"]), 0, reference.size - 1
    )
    found = sources["source_id"][where] == pairs["source_id"]
    pairs["teff"] = np.where(found, sources["cat_rv_template_teff"][where], np.nan)
    pairs["constant"] = found & sources["constant"][where]
    pairs["error"] = np.hypot(pairs["error_a"], pairs["error_b"]).astype(np.float64)
    return sources, pairs


def tier1_by_magnitude(sources: dict, pairs: dict) -> list[dict]:
    """The published epoch velocities against magnitude: errors, scatter, pulls, offsets."""
    rng = np.random.default_rng(11)
    g, n = sources["grvs_epoch"], sources["n"]
    rows = []
    for centre in MAG_CENTRES:
        inside = (np.abs(g - centre) < 0.25) & (n >= 8)
        constant = inside & sources["constant"]
        pair = np.abs(pairs["grvs"] - centre) < 0.25
        dv = pairs["dv"][pair].astype(np.float64)
        error = pairs["error"][pair]
        row = {
            "grvs": centre,
            "n_sources": int(inside.sum()),
            "n_constant": int(constant.sum()),
            "n_pairs": int(pair.sum()),
        }
        if inside.sum() >= 20:
            row.update(
                n_transits=float(np.median(n[inside])),
                expectation=float(np.median(sources["expectation"][inside])),
                error=float(np.median(sources["error_median"][inside])),
                raw_error=float(np.median(sources["raw_median"][inside])),
                snr=float(np.median(sources["snr_median"][inside])),
                scatter_all=float(np.median(sources["s_corrected"][inside])),
                z_all_raw=float(np.median(sources["z_robust"][inside])),
                z_all=float(np.median(sources["z_corrected"][inside])),
                z_all_error=median_error(sources["z_corrected"][inside]),
                excess_fraction=float(np.mean(sources["z_corrected"][inside] > 2.0)),
                inflation=float(np.median(sources["inflation_median"][inside])),
                inflation_model=float(np.polyval(B_COEFFICIENTS, centre)),
            )
        if constant.sum() >= 10:
            row.update(
                scatter_constant=float(np.median(sources["s_corrected"][constant])),
                error_constant=float(np.median(sources["error_median"][constant])),
                z_constant_raw=float(np.median(sources["z_robust"][constant])),
                z_constant=float(np.median(sources["z_corrected"][constant])),
                z_constant_error=median_error(sources["z_corrected"][constant]),
            )
        if pair.sum() >= 200:
            core = np.abs(dv) < 6.0 * error
            mean, mean_error = weighted_mean(dv[core], error[core])
            row.update(
                pair_sigma=width(dv) / 2**0.5,
                pair_sigma_error=width_error(dv, rng) / 2**0.5,
                pair_pull=width(dv / error),
                pair_pull_error=width_error(dv / error, rng),
                pair_error=float(np.median(error)) / 2**0.5,
                pair_outliers=float(np.mean(np.abs(dv) > 5.0 * error)),
                pair_outliers_10=float(np.mean(np.abs(dv) > 10.0 * error)),
                fov_offset=mean,
                fov_offset_error=mean_error,
                fov_median=float(np.median(dv)),
                fov_median_error=median_error(dv),
            )
            if centre <= 8.0:
                row["pair_floor"] = implied_floor(
                    dv, pairs["error_a"][pair], pairs["error_b"][pair], MODEL_FLOOR_VARIANCE
                )
        rows.append(row)
    return rows


def tier1_by_temperature(sources: dict, pairs: dict) -> dict:
    """Pair pulls and per-source dispersions in template temperature and magnitude."""
    rng = np.random.default_rng(12)
    mags = (5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0)
    grid = np.full((len(TEFF_EDGES) - 1, len(mags) - 1), np.nan)
    count = np.zeros(grid.shape, dtype=np.int64)
    pulls = pairs["dv"].astype(np.float64) / pairs["error"]
    for i, (t0, t1) in enumerate(itertools.pairwise(TEFF_EDGES)):
        in_t = (pairs["teff"] >= t0) & (pairs["teff"] < t1)
        for j, (g0, g1) in enumerate(itertools.pairwise(mags)):
            cell = in_t & (pairs["grvs"] >= g0) & (pairs["grvs"] < g1)
            count[i, j] = int(cell.sum())
            if count[i, j] >= 300:
                grid[i, j] = width(pulls[cell])
    lines = []
    for t0, t1 in itertools.pairwise(TEFF_EDGES):
        cell = (
            (pairs["teff"] >= t0)
            & (pairs["teff"] < t1)
            & (pairs["grvs"] >= 8.5)
            & (pairs["grvs"] < 11)
        )
        star = (
            (sources["cat_rv_template_teff"] >= t0)
            & (sources["cat_rv_template_teff"] < t1)
            & (sources["grvs_epoch"] >= 8.5)
            & (sources["grvs_epoch"] < 11)
            & (sources["n"] >= 8)
        )
        lines.append(
            {
                "teff_low": t0,
                "teff_high": t1,
                "n_pairs": int(cell.sum()),
                "n_sources": int(star.sum()),
                "pair_pull": width(pulls[cell]) if cell.sum() >= 300 else float("nan"),
                "pair_pull_error": width_error(pulls[cell], rng)
                if cell.sum() >= 300
                else float("nan"),
                "z_all": float(np.median(sources["z_corrected"][star]))
                if star.sum() >= 30
                else float("nan"),
            }
        )
    teff, g_star, enough = sources["cat_rv_template_teff"], sources["grvs_epoch"], sources["n"] >= 8
    z_grid = np.full(grid.shape, np.nan)
    for i, (t0, t1) in enumerate(itertools.pairwise(TEFF_EDGES)):
        for j, (g0, g1) in enumerate(itertools.pairwise(mags)):
            star = enough & (teff >= t0) & (teff < t1) & (g_star >= g0) & (g_star < g1)
            if star.sum() >= 30:
                z_grid[i, j] = float(np.median(sources["z_corrected"][star]))
    # the range of the documentation's statement on the coolest templates
    coolest = enough & (teff < TEFF_EDGES[1]) & (g_star < 9.0)
    cool_pairs = (pairs["teff"] < TEFF_EDGES[1]) & (pairs["grvs"] < 9.0)
    cool_bright = {
        "n": int(coolest.sum()),
        "z_all": float(np.median(sources["z_corrected"][coolest])),
        "z_all_raw": float(np.median(sources["z_robust"][coolest])),
        "uwe_published": float(np.nanmedian(sources["cat_rv_uwe"][coolest])),
        "giant_fraction": float(np.mean(sources["cat_rv_template_logg"][coolest] < 3.5)),
        "n_pairs": int(cool_pairs.sum()),
        "pair_pull": width(pulls[cool_pairs]),
    }
    return {
        "teff_edges": list(TEFF_EDGES),
        "mag_edges": list(mags),
        "pair_pull": grid.tolist(),
        "n_pairs": count.tolist(),
        "z_all": z_grid.tolist(),
        "cool_bright": cool_bright,
        "bright": lines,
    }


def tier1_systematics(pairs: dict) -> dict:
    """The mean difference between the two fields of view, by CCD row and by time."""
    d = pairs["dv"].astype(np.float64)
    error = pairs["error"]
    core = np.abs(d) < 6.0 * error
    out = {
        "rows": [],
        "time": [],
        "fraction_fov1_first": float(np.mean(pairs["fov_a"] == 1)),
        "interval_min": float(np.median(pairs["dt"])) * 1440.0,
    }
    for row in (4, 5, 6, 7):
        for g0, g1 in ((6, 9), (9, 11), (11, 12), (12, 13)):
            every = (pairs["row_a"] == row) & (pairs["grvs"] >= g0) & (pairs["grvs"] < g1)
            cell = core & every
            mean, mean_error = weighted_mean(d[cell], error[cell])
            out["rows"].append(
                {
                    "row": row,
                    "g_low": g0,
                    "g_high": g1,
                    "n": int(cell.sum()),
                    "offset": mean,
                    "error": mean_error,
                    "median": float(np.median(d[every])),
                    "median_error": median_error(d[every]),
                }
            )
    edges = np.arange(1650, 3700, 250)
    for t0, t1 in itertools.pairwise(edges):
        for g0, g1 in ((6, 10), (10, 12), (12, 13)):
            cell = (
                core
                & (pairs["time"] >= t0)
                & (pairs["time"] < t1)
                & (pairs["grvs"] >= g0)
                & (pairs["grvs"] < g1)
            )
            mean, mean_error = weighted_mean(d[cell], error[cell])
            out["time"].append(
                {
                    "t_low": float(t0),
                    "t_high": float(t1),
                    "g_low": g0,
                    "g_high": g1,
                    "n": int(cell.sum()),
                    "offset": mean,
                    "error": mean_error,
                }
            )
    return out


def tier1_references(sources: dict) -> dict:
    """The source velocities against the ground-based references."""
    g = sources["grvs_epoch"]
    with np.errstate(invalid="ignore"):
        d = sources["cat_radial_velocity_single"] - sources["ref_ref_rv"]
        sigma = np.hypot(
            sources["cat_radial_velocity_single_error"],
            np.nan_to_num(sources["ref_ref_rv_error"], nan=0.0),
        )
    usable = sources["ref_matched"] & np.isfinite(d) & (np.abs(d) < 15)
    apogee = usable & (sources["ref_ref_set"] == "apogee")
    standard = usable & (sources["ref_ref_set"] == "standard")
    out: dict = {
        "n_apogee": int(apogee.sum()),
        "n_standard": int(standard.sum()),
        "magnitude": [],
        "metallicity": [],
        "temperature": [],
        "gravity": [],
        "spectral_type": [],
    }

    def cell(mask):
        if mask.sum() < 8:
            return None
        centre = float(np.median(d[mask]))
        return {
            "n": int(mask.sum()),
            "offset": centre,
            "offset_error": median_error(d[mask]),
            "width": width(d[mask]),
            "pull": width((d[mask] - centre) / sigma[mask]),
            "error": float(np.median(sources["cat_radial_velocity_single_error"][mask])),
        }

    for centre in MAG_CENTRES:
        for label, mask in (("apogee", apogee), ("standard", standard)):
            got = cell(mask & (np.abs(g - centre) < 0.25))
            if got:
                out["magnitude"].append({"grvs": centre, "set": label, **got})
    selections = {
        "all": apogee,
        "giants": apogee & (sources["ref_ref_logg"] < 3.5),
        "dwarfs": apogee & (sources["ref_ref_logg"] >= 4.0),
    }
    for label, mask in selections.items():
        edges = (-2.5, -1.5, -1.0, -0.6, -0.3, -0.1, 0.1, 0.5)
        for lo, hi in itertools.pairwise(edges):
            got = cell(
                mask & (g < 12.5) & (sources["ref_ref_m_h"] >= lo) & (sources["ref_ref_m_h"] < hi)
            )
            if got:
                out["metallicity"].append({"low": lo, "high": hi, "set": label, **got})
        fit = mask & (g < 12.5) & np.isfinite(sources["ref_ref_m_h"]) & (np.abs(d) < 3)
        design = np.vstack([np.ones(fit.sum()), sources["ref_ref_m_h"][fit]]).T
        coefficient, residual, *_ = np.linalg.lstsq(design, d[fit], rcond=None)
        covariance = np.linalg.inv(design.T @ design) * float(residual[0]) / (fit.sum() - 2)
        out[f"metallicity_slope_{label}"] = float(coefficient[1])
        out[f"metallicity_slope_{label}_error"] = float(covariance[1, 1] ** 0.5)
        out[f"metallicity_n_{label}"] = int(fit.sum())
    edges = (3100, 3600, 4000, 4500, 5000, 5500, 6000, 6500, 8000)
    for lo, hi in itertools.pairwise(edges):
        got = cell(
            apogee & (g < 12.5) & (sources["ref_ref_teff"] >= lo) & (sources["ref_ref_teff"] < hi)
        )
        if got:
            out["temperature"].append({"low": lo, "high": hi, **got})
    edges = (0.0, 1.0, 2.0, 3.0, 3.8, 4.4, 5.5)
    for lo, hi in itertools.pairwise(edges):
        got = cell(
            apogee & (g < 12.5) & (sources["ref_ref_logg"] >= lo) & (sources["ref_ref_logg"] < hi)
        )
        if got:
            out["gravity"].append({"low": lo, "high": hi, **got})
    kinds = np.array([text[:1] for text in sources["ref_ref_sptype"]])
    for kind in "BAFGKM":
        got = cell(standard & (kinds == kind))
        if got:
            out["spectral_type"].append({"type": kind, **got})
    for label, mask in (("apogee", apogee & (g < 12.5)), ("standard", standard)):
        got = cell(mask)
        out[f"all_{label}"] = got
    # scatter of the standards about the source velocity in units of the errors: all, with
    # the median of each spectral type removed, for F and G only, and by magnitude
    typed = np.zeros(standard.size, dtype=bool)
    flat = d.copy()
    for kind in "BAFGKM":
        mask = standard & (kinds == kind)
        if mask.sum() >= 8:
            flat[mask] = d[mask] - np.median(d[mask])
            typed |= mask
    solar = standard & ((kinds == "F") | (kinds == "G"))
    centre = float(np.median(d[standard]))
    out["standard_pull"] = {
        "all": width((d[standard] - centre) / sigma[standard]),
        "n_typed": int(typed.sum()),
        "types_removed": width(flat[typed] / sigma[typed]),
        "n_fg": int(solar.sum()),
        "fg": width(flat[solar] / sigma[solar]),
        "bright": width((d[standard & (g < 8.0)] - centre) / sigma[standard & (g < 8.0)]),
        "n_bright": int((standard & (g < 8.0)).sum()),
        "faint": width((d[standard & (g >= 8.0)] - centre) / sigma[standard & (g >= 8.0)]),
        "n_faint": int((standard & (g >= 8.0)).sum()),
        "g_low": float(np.percentile(g[standard], 5)),
        "g_median": float(np.median(g[standard])),
        "g_high": float(np.percentile(g[standard], 95)),
    }
    bright_apogee = apogee & (g >= 7.75) & (g < 8.25)
    out["bright_apogee"] = {
        "n": int(bright_apogee.sum()),
        "offset": float(np.median(d[bright_apogee])) if bright_apogee.any() else float("nan"),
        "teff": float(np.nanmedian(sources["ref_ref_teff"][bright_apogee])),
        "logg": float(np.nanmedian(sources["ref_ref_logg"][bright_apogee])),
    }
    return out


def tier1_methods(sources: dict) -> list[dict]:
    """The source velocity against the median of the valid epoch velocities, by method."""
    g = sources["grvs_epoch"]
    with np.errstate(invalid="ignore"):
        d = sources["cat_radial_velocity_single"] - sources["v_median"]
        to_reference = sources["cat_radial_velocity_single"] - sources["ref_ref_rv"]
        epoch_to_reference = sources["v_median"] - sources["ref_ref_rv"]
        usable = (
            sources["cat_matched"]
            & np.isfinite(d)
            & (sources["n"] >= 8)
            & (np.abs(d) < 30)
            & sources["cat_radial_velocity_single_is_valid"]
        )
    apogee = sources["constant"] & (sources["ref_ref_set"] == "apogee")
    rows = []
    for centre in MAG_CENTRES:
        for method in (1, 2):
            inside = (
                usable
                & (np.abs(g - centre) < 0.25)
                & (sources["cat_rv_single_method_used"] == method)
            )
            if inside.sum() < 200:
                continue
            row = {
                "grvs": centre,
                "method": method,
                "n": int(inside.sum()),
                "difference": float(np.median(d[inside])),
                "difference_error": median_error(d[inside]),
                "identical_fraction": float(np.mean(np.abs(d[inside]) < 1e-4)),
            }
            both = inside & apogee
            if both.sum() >= 30:
                row.update(
                    n_apogee=int(both.sum()),
                    source_reference=float(np.median(to_reference[both])),
                    source_reference_error=median_error(to_reference[both]),
                    epoch_reference=float(np.median(epoch_to_reference[both])),
                    epoch_reference_error=median_error(epoch_to_reference[both]),
                )
            rows.append(row)
    return rows


def tier1_map(sources: dict) -> dict:
    """Calibration and precision of the epoch velocities over the colour-magnitude diagram."""
    colour_edges = np.arange(-0.3, 3.31, 0.1)
    magnitude_edges = np.arange(-4.0, 12.01, 0.4)
    with np.errstate(invalid="ignore", divide="ignore"):
        abs_g = sources["cat_phot_g_mean_mag"] + 5.0 * np.log10(sources["cat_parallax"] / 100.0)
        good = (
            sources["cat_matched"]
            & np.isfinite(sources["cat_bp_rp"])
            & np.isfinite(abs_g)
            & (sources["cat_parallax"] > 5.0 * sources["cat_parallax_error"])
            & (sources["n"] >= 8)
        )
    i = np.digitize(abs_g, magnitude_edges) - 1
    j = np.digitize(sources["cat_bp_rp"], colour_edges) - 1
    shape = (magnitude_edges.size - 1, colour_edges.size - 1)
    inside = good & (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1])
    flat = i[inside] * shape[1] + j[inside]
    order = np.argsort(flat, kind="stable")
    cells, starts, counts = np.unique(flat[order], return_index=True, return_counts=True)
    z = sources["z_corrected"][inside][order]
    # the published error scaled to a common signal: error times signal-to-noise ratio
    quality = (sources["error_median"] * sources["snr_median"])[inside][order]
    faint_enough = (sources["grvs_epoch"] > 8.5)[inside][order]
    z_map = np.full(shape[0] * shape[1], np.nan)
    q_map = np.full(shape[0] * shape[1], np.nan)
    n_map = np.zeros(shape[0] * shape[1], dtype=np.int64)
    for cell, start, count in zip(cells, starts, counts, strict=True):
        n_map[cell] = count
        if count >= 12:
            z_map[cell] = np.median(z[start : start + count])
            part = quality[start : start + count][faint_enough[start : start + count]]
            if part.size >= 8:
                q_map[cell] = np.median(part)
    return {
        "colour_edges": colour_edges.tolist(),
        "magnitude_edges": magnitude_edges.tolist(),
        "z": z_map.reshape(shape).tolist(),
        "quality": q_map.reshape(shape).tolist(),
        "n": n_map.reshape(shape).tolist(),
        "n_sources": int(inside.sum()),
    }


def tier1_signal_to_noise(sources: dict) -> dict:
    """The published epoch error against the expected signal-to-noise ratio, by class."""
    teff = sources["cat_rv_template_teff"]
    logg = sources["cat_rv_template_logg"]
    classes = {
        "M dwarfs": (teff < 3900) & (logg >= 4.0),
        "K giants": (teff >= 3900) & (teff < 5200) & (logg < 3.5),
        "FGK dwarfs": (teff >= 5200) & (teff < 6500) & (logg >= 3.8),
        "A stars": (teff >= 7500) & (teff < 10000),
        "B stars": teff >= 10000,
    }
    edges = np.geomspace(1.5, 400.0, 17)
    out = {"snr_edges": edges.tolist(), "classes": {}}
    for label, mask in classes.items():
        mask = mask & sources["cat_matched"] & (sources["n"] >= 8) & (sources["snr_median"] > 0)
        centre, error, scatter, count = [], [], [], []
        for lo, hi in itertools.pairwise(edges):
            cell = mask & (sources["snr_median"] >= lo) & (sources["snr_median"] < hi)
            count.append(int(cell.sum()))
            ok = cell.sum() >= 15
            centre.append(float(np.median(sources["snr_median"][cell])) if ok else float("nan"))
            error.append(float(np.median(sources["error_median"][cell])) if ok else float("nan"))
            scatter.append(float(np.median(sources["s_corrected"][cell])) if ok else float("nan"))
        out["classes"][label] = {
            "snr": centre,
            "error": error,
            "scatter": scatter,
            "n": count,
            "n_sources": int(mask.sum()),
        }
    return out


# ---------------------------------------------------------------------------
# The albireo measurements
# ---------------------------------------------------------------------------

C_KMS = 299792.458
_SOURCE_NUMBERS = (
    "grvs external_apparent_grvs rv_template_teff rv_template_logg rv_template_fe_h ref_rv "
    "ref_rv_error radial_velocity_single radial_velocity_single_error rv_single_method_used "
    "stack_velocity stack_sigma stack_vsini stack_amplitude vsini_used realigned bp_rp "
    "phot_g_mean_mag parallax parallax_error rv_median cluster_probability apogee_teff apogee_logg "
    "apogee_m_h ruwe rv_renormalised_gof rv_amplitude_robust vbroad ra dec rv_nb_transits "
    "n_transits n_kept node_teff node_logg node_mh first_pass_spread"
).split()


def classify(teff, logg) -> np.ndarray:
    """Stellar class from the template parameters of the DR4 pipeline."""
    out = np.full(np.shape(teff), "other", dtype="U12")
    dwarf = logg >= 3.8
    out[(teff < 3900) & dwarf] = "M dwarfs"
    out[(teff < 3900) & ~dwarf] = "M giants"
    out[(teff >= 3900) & (teff < 5200) & ~dwarf] = "K giants"
    out[(teff >= 3900) & (teff < 5200) & dwarf] = "K dwarfs"
    out[(teff >= 5200) & (teff < 6000) & dwarf] = "G dwarfs"
    out[(teff >= 5200) & (teff < 6000) & ~dwarf] = "G giants"
    out[(teff >= 6000) & (teff < 7250)] = "F stars"
    out[(teff >= 7250) & (teff < 10000)] = "A stars"
    out[teff >= 10000] = "B stars"
    return out


GRID_KMS = 2.0  # step of the template grid of the measurement script
CLASS_ORDER = (
    "M giants",
    "K giants",
    "G giants",
    "M dwarfs",
    "K dwarfs",
    "G dwarfs",
    "F stars",
    "A stars",
    "B stars",
)


def load_tier2(folder: str = "results") -> tuple[dict, dict]:
    """The per-transit table and the per-source table of the albireo measurements."""
    base = WORK / folder
    transits = dict(np.load(base / "transits.npz"))
    with open(base / "sources.csv", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    sources = {
        name: np.array([_float(row.get(name, "")) for row in rows]) for name in _SOURCE_NUMBERS
    }
    sources["source_id"] = np.array([int(row["source_id"]) for row in rows], dtype=np.int64)
    for name in ("status", "ref_set", "cluster", "ref_name", "ref_sptype"):
        sources[name] = np.array([row.get(name, "") for row in rows])
    for name in ("radial_velocity_single_is_valid", "has_systemic_rv"):
        sources[name] = np.array([row.get(name, "") == "True" for row in rows])
    order = np.argsort(sources["source_id"])
    sources = {name: values[order] for name, values in sources.items()}
    sources["class"] = classify(sources["rv_template_teff"], sources["rv_template_logg"])
    with np.errstate(invalid="ignore", divide="ignore"):
        sources["abs_g"] = sources["phot_g_mean_mag"] + 5.0 * np.log10(sources["parallax"] / 100.0)
    row = np.searchsorted(sources["source_id"], transits["source_id"])
    transits["row"] = row
    transits["grvs"] = sources["grvs"][row]
    transits["teff"] = sources["rv_template_teff"][row]
    # albireo measures the shift of the logarithm of wavelength; the published velocities
    # are c z (tested in tier2_checks), so the albireo velocity is converted first
    transits["v_log"] = transits["t_velocity"]
    transits["v_a"] = C_KMS * np.expm1(transits["t_velocity"] / C_KMS)
    transits["v_g"] = transits["g_radial_velocity"]
    transits["ok"] = np.isfinite(transits["t_velocity"]) & ~transits["t_at_edge"] & transits["kept"]
    # sources without a file of published epoch velocities leave these columns as NaN
    transits["g_matched"] = np.nan_to_num(transits["g_matched"].astype(np.float64), nan=0.0) > 0.5
    transits["valid"] = np.nan_to_num(transits["g_rv_validity_flag"], nan=0.0) > 0.5
    transits["common"] = transits["ok"] & transits["valid"] & np.isfinite(transits["v_g"])
    return transits, sources


def tier2_source_statistics(transits: dict, sources: dict) -> None:
    """Per-source statistics on the transits measured by both, added to ``sources``."""
    n_sources = sources["source_id"].size
    names = (
        "n_common",
        "med_a",
        "med_g",
        "s_a",
        "s_g",
        "z_a",
        "z_a_profiled",
        "z_g",
        "d",
        "d_width",
        "d_width_normalised",
        "sigma_a",
        "sigma_g",
        "snr",
        "s_self",
        "s_a_self",
        "n_self",
    )
    for name in names:
        sources[name] = np.full(n_sources, np.nan)
    transits["res_a"] = np.full(transits["row"].size, np.nan)
    transits["res_g"] = np.full(transits["row"].size, np.nan)
    index = np.flatnonzero(transits["common"])
    index = index[np.argsort(transits["row"][index], kind="stable")]
    rows, starts, counts = np.unique(transits["row"][index], return_index=True, return_counts=True)
    v_a, v_g = transits["v_a"], transits["v_g"]
    for row, start, count in zip(rows, starts, counts, strict=True):
        sources["n_common"][row] = count
        if count < 8:
            continue
        sel = index[start : start + count]
        scale = float(expectation_for(count))
        a, g = v_a[sel], v_g[sel]
        res_a, res_g = a - np.median(a), g - np.median(g)
        transits["res_a"][sel], transits["res_g"][sel] = res_a, res_g
        d = a - g
        sources["med_a"][row], sources["med_g"][row] = np.median(a), np.median(g)
        sources["s_a"][row], sources["s_g"][row] = width(res_a) / scale, width(res_g) / scale
        sources["z_a"][row] = width(res_a / transits["t_sigma_ivar"][sel]) / scale
        sources["z_a_profiled"][row] = width(res_a / transits["t_sigma"][sel]) / scale
        sources["z_g"][row] = width(res_g / transits["g_radial_velocity_error"][sel]) / scale
        sources["d"][row] = np.median(d)
        sources["d_width"][row] = width(d) / scale
        sources["d_width_normalised"][row] = (
            width((d - np.median(d)) / transits["g_radial_velocity_error"][sel]) / scale
        )
        sources["sigma_a"][row] = np.median(transits["t_sigma_ivar"][sel])
        sources["sigma_g"][row] = np.median(transits["g_radial_velocity_error"][sel])
        sources["snr"][row] = np.nanmedian(transits["snr_median"][sel])
        own = np.isfinite(transits["s_velocity"][sel])
        sources["n_self"][row] = own.sum()
        if own.sum() >= 8:
            # the response of a leave-one-out reference to a change of velocity is n/(n-1)
            per_fov = max(own.sum() / 2.0, 2.0)
            response = per_fov / (per_fov - 1.0)
            scale_own = float(expectation_for(int(own.sum())))
            sources["s_self"][row] = width(transits["s_velocity"][sel][own]) / response / scale_own
            sources["s_a_self"][row] = width(res_a[own]) / scale_own
    with np.errstate(invalid="ignore"):
        sources["constant"] = np.isfinite(sources["ref_rv"]) & (
            np.abs(sources["med_g"] - sources["ref_rv"]) < 10.0
        )
    sources["measured"] = np.isfinite(sources["s_a"])


def _cell(values) -> dict:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size < 5:
        return {
            "n": int(values.size),
            "median": float("nan"),
            "error": float("nan"),
            "width": float("nan"),
        }
    return {
        "n": int(values.size),
        "median": float(np.median(values)),
        "error": median_error(values),
        "width": width(values),
    }


def tier2_by_magnitude(sources: dict) -> list[dict]:
    """Constant cool stars: scatter, formal errors and pulls of both measurements."""
    rows = []
    cool = sources["rv_template_teff"] < 6750
    for centre in MAG_CENTRES:
        inside = (
            sources["measured"]
            & sources["constant"]
            & cool
            & (np.abs(sources["grvs"] - centre) < 0.25)
        )
        row = {"grvs": centre, "n": int(inside.sum())}
        if inside.sum() >= 10:
            for name in (
                "s_a",
                "s_g",
                "sigma_a",
                "sigma_g",
                "z_a",
                "z_a_profiled",
                "z_g",
                "d",
                "d_width_normalised",
                "snr",
            ):
                cell = _cell(sources[name][inside])
                row[name] = cell["median"]
                row[f"{name}_error"] = cell["error"]
            row["scatter_ratio"] = float(np.median(sources["s_a"][inside] / sources["s_g"][inside]))
            row["scatter_ratio_error"] = median_error(
                sources["s_a"][inside] / sources["s_g"][inside]
            )
            row["sigma_ratio"] = float(
                np.median(sources["sigma_g"][inside] / sources["sigma_a"][inside])
            )
        rows.append(row)
    return rows


def tier2_agreement(transits: dict) -> dict:
    """The difference albireo minus Gaia transit by transit, against magnitude."""
    d = transits["v_a"] - transits["v_g"]
    cool = transits["common"] & (transits["teff"] < 6750) & np.isfinite(d)
    rows = []
    for centre in MAG_CENTRES:
        inside = cool & (np.abs(transits["g_grvs_mag"] - centre) < 0.25)
        if inside.sum() < 200:
            continue
        error = transits["g_radial_velocity_error"][inside]
        centre_d = float(np.median(d[inside]))
        rows.append(
            {
                "grvs": centre,
                "n": int(inside.sum()),
                "median": centre_d,
                "median_error": median_error(d[inside]),
                "width": width(d[inside]),
                "gaia_error": float(np.median(error)),
                "albireo_error": float(np.median(transits["t_sigma_ivar"][inside])),
                "normalised_width": width((d[inside] - centre_d) / error),
                "beyond_3": float(np.mean(np.abs(d[inside] - centre_d) > 3.0 * error)),
                "p16": float(np.quantile(d[inside], Q_LOW)),
                "p84": float(np.quantile(d[inside], Q_HIGH)),
            }
        )
    return {"magnitude": rows, "n_transits": int(cool.sum())}


def tier2_by_class(sources: dict) -> list[dict]:
    """The zero-point difference and the calibration of both measurements, by class."""
    rows = []
    bright = sources["measured"] & (sources["grvs"] < 11.0)
    for label in CLASS_ORDER:
        inside = bright & (sources["class"] == label)
        if inside.sum() < 8:
            continue
        row = {"class": label, "n": int(inside.sum())}
        for name in ("d", "z_a", "z_g", "s_a", "s_g", "sigma_a", "sigma_g"):
            cell = _cell(sources[name][inside])
            row[name], row[f"{name}_error"], row[f"{name}_width"] = (
                cell["median"],
                cell["error"],
                cell["width"],
            )
        row["scatter_ratio"] = float(np.median(sources["s_a"][inside] / sources["s_g"][inside]))
        constant = inside & sources["constant"]
        if constant.sum() >= 8:
            for label_2, name in (("albireo_reference", "med_a"), ("gaia_reference", "med_g")):
                cell = _cell((sources[name] - sources["ref_rv"])[constant])
                row[label_2], row[f"{label_2}_error"] = cell["median"], cell["error"]
                row[f"{label_2}_width"] = cell["width"]
            row["n_reference"] = int(constant.sum())
        rows.append(row)
    return rows


def tier2_references(sources: dict) -> dict:
    """Both source medians against the ground-based references."""
    out: dict = {"magnitude": [], "sets": []}
    usable = sources["measured"] & sources["constant"]
    for centre in np.arange(5.0, 13.6, 1.0):
        inside = (
            usable & (np.abs(sources["grvs"] - centre) < 0.5) & (sources["rv_template_teff"] < 6750)
        )
        if inside.sum() >= 10:
            a = _cell((sources["med_a"] - sources["ref_rv"])[inside])
            g = _cell((sources["med_g"] - sources["ref_rv"])[inside])
            out["magnitude"].append(
                {
                    "grvs": float(centre),
                    "n": a["n"],
                    "albireo": a["median"],
                    "albireo_error": a["error"],
                    "albireo_width": a["width"],
                    "gaia": g["median"],
                    "gaia_error": g["error"],
                    "gaia_width": g["width"],
                }
            )
    selections = {
        "standards": usable & (sources["ref_set"] == "standard"),
        "APOGEE giants": usable & (sources["ref_set"] == "apogee") & (sources["apogee_logg"] < 3.5),
        "APOGEE dwarfs": usable
        & (sources["ref_set"] == "apogee")
        & (sources["apogee_logg"] >= 4.0),
    }
    for label, inside in selections.items():
        inside = inside & (sources["grvs"] < 12.0)
        a = _cell((sources["med_a"] - sources["ref_rv"])[inside])
        g = _cell((sources["med_g"] - sources["ref_rv"])[inside])
        out["sets"].append(
            {
                "set": label,
                "n": a["n"],
                "albireo": a["median"],
                "albireo_error": a["error"],
                "albireo_width": a["width"],
                "gaia": g["median"],
                "gaia_error": g["error"],
                "gaia_width": g["width"],
            }
        )
    return out


def tier2_pairs(transits: dict) -> dict:
    """Pairs of transits 106 minutes apart: field-of-view offsets and pulls of both."""
    index = np.flatnonzero(transits["common"])
    index = index[np.lexsort((transits["obs_time_rv"][index], transits["row"][index]))]
    same = (transits["row"][index][1:] == transits["row"][index][:-1]) & (
        np.diff(transits["obs_time_rv"][index]) < PAIR_WINDOW_D
    )
    first, second = index[:-1][same], index[1:][same]
    keep = (transits["fov"][first] == 1) & (transits["fov"][second] == 2)
    first, second = first[keep], second[keep]
    grvs = transits["g_grvs_mag"][first]
    cool = transits["teff"][first] < 6750
    dv_a = transits["v_a"][second] - transits["v_a"][first]
    dv_g = transits["v_g"][second] - transits["v_g"][first]
    e_a = np.hypot(transits["t_sigma_ivar"][first], transits["t_sigma_ivar"][second])
    e_g = np.hypot(
        transits["g_radial_velocity_error"][first], transits["g_radial_velocity_error"][second]
    )
    rng = np.random.default_rng(21)
    rows = []
    for g0, g1 in (
        (5.0, 8.0),
        (8.0, 9.0),
        (9.0, 10.0),
        (10.0, 11.0),
        (11.0, 12.0),
        (12.0, 13.0),
        (13.0, 14.0),
    ):
        inside = cool & (grvs >= g0) & (grvs < g1)
        if inside.sum() < 100:
            continue
        core_a = inside & (np.abs(dv_a) < 6.0 * e_a)
        core_g = inside & (np.abs(dv_g) < 6.0 * e_g)
        mean_a, error_a = weighted_mean(dv_a[core_a], e_a[core_a])
        mean_g, error_g = weighted_mean(dv_g[core_g], e_g[core_g])
        rows.append(
            {
                "g_low": g0,
                "g_high": g1,
                "grvs": float(np.median(grvs[inside])),
                "n": int(inside.sum()),
                "albireo": mean_a,
                "albireo_error": error_a,
                "gaia": mean_g,
                "gaia_error": error_g,
                "albireo_pull": width(dv_a[inside] / e_a[inside]),
                "albireo_pull_error": width_error(dv_a[inside] / e_a[inside], rng),
                "gaia_pull": width(dv_g[inside] / e_g[inside]),
                "gaia_pull_error": width_error(dv_g[inside] / e_g[inside], rng),
                "albireo_sigma": width(dv_a[inside]) / 2**0.5,
                "gaia_sigma": width(dv_g[inside]) / 2**0.5,
                "albireo_median": float(np.median(dv_a[inside])),
                "albireo_median_error": median_error(dv_a[inside]),
                "gaia_median": float(np.median(dv_g[inside])),
                "gaia_median_error": median_error(dv_g[inside]),
                # the same pairs in both: albireo's field-of-view difference minus the published one
                "paired": float(np.median((dv_a - dv_g)[inside])),
                "paired_error": median_error((dv_a - dv_g)[inside]),
            }
        )
        if g1 <= 9.0:
            rows[-1]["albireo_floor"] = implied_floor(
                dv_a[inside],
                transits["t_sigma_ivar"][first][inside],
                transits["t_sigma_ivar"][second][inside],
            )
            rows[-1]["gaia_floor"] = implied_floor(
                dv_g[inside],
                transits["g_radial_velocity_error"][first][inside],
                transits["g_radial_velocity_error"][second][inside],
                MODEL_FLOOR_VARIANCE,
            )
    return {"magnitude": rows, "n_pairs": int(first.size)}


def tier2_map(sources: dict) -> dict:
    """The difference albireo minus Gaia over the colour-magnitude diagram."""
    colour_edges = np.arange(-0.3, 3.31, 0.15)
    magnitude_edges = np.arange(-4.0, 12.01, 0.5)
    with np.errstate(invalid="ignore"):
        good = (
            sources["measured"]
            & np.isfinite(sources["bp_rp"])
            & np.isfinite(sources["abs_g"])
            & (sources["parallax"] > 5.0 * sources["parallax_error"])
            & (sources["grvs"] < 12.0)
        )
    grid = np.full((magnitude_edges.size - 1, colour_edges.size - 1), np.nan)
    count = np.zeros(grid.shape, dtype=np.int64)
    i = np.digitize(sources["abs_g"], magnitude_edges) - 1
    j = np.digitize(sources["bp_rp"], colour_edges) - 1
    for a in range(grid.shape[0]):
        for b in range(grid.shape[1]):
            cell = good & (i == a) & (j == b)
            count[a, b] = int(cell.sum())
            if count[a, b] >= 4:
                grid[a, b] = float(np.median(sources["d"][cell]))
    return {
        "colour_edges": colour_edges.tolist(),
        "magnitude_edges": magnitude_edges.tolist(),
        "difference": grid.tolist(),
        "n": count.tolist(),
        "n_sources": int(good.sum()),
    }


def tier2_hot(sources: dict) -> dict:
    """Hot stars: albireo minus Gaia by template temperature, and both against clusters."""
    out: dict = {"temperature": [], "clusters": [], "members": []}
    edges = (5500, 6000, 6500, 7000, 7500, 8000, 9000, 10000, 12000, 16000)
    usable = sources["measured"] & (sources["grvs"] < 12.0)
    for lo, hi in itertools.pairwise(edges):
        inside = usable & (sources["rv_template_teff"] >= lo) & (sources["rv_template_teff"] < hi)
        if inside.sum() >= 8:
            cell = _cell(sources["d"][inside])
            out["temperature"].append(
                {
                    "low": lo,
                    "high": hi,
                    **cell,
                    "vsini": float(np.nanmedian(sources["vsini_used"][inside])),
                }
            )
    # the difference for A-type templates against the fitted rotational broadening
    out["rotation"] = []
    a_type = usable & (sources["rv_template_teff"] >= 7000) & (sources["rv_template_teff"] < 10000)
    for lo, hi in ((0.0, 60.0), (60.0, 120.0), (120.0, 1e9)):
        inside = a_type & (sources["vsini_used"] >= lo) & (sources["vsini_used"] < hi)
        if inside.sum() >= 8:
            out["rotation"].append(
                {"low": lo, "high": None if hi > 1e8 else hi, **_cell(sources["d"][inside])}
            )
    # the fitted broadening of the A-type reference stars of the class table
    reference = (
        sources["measured"]
        & sources["constant"]
        & (sources["class"] == "A stars")
        & (sources["grvs"] < 11.0)
    )
    if reference.any():
        broadening = sources["vsini_used"][reference]
        out["a_reference"] = {
            "n": int(reference.sum()),
            "vsini_median": float(np.median(broadening)),
            "vsini_high": float(np.max(broadening)),
        }
    # Clusters: a plane in position through the velocities of the cool members gives the
    # expected velocity of every member (the perspective gradient of a nearby cluster).
    member = usable & (sources["cluster"] != "") & (sources["cluster_probability"] >= 0.7)
    for name in sorted(set(sources["cluster"][member])):
        inside = member & (sources["cluster"] == name)
        cool = inside & (sources["rv_template_teff"] >= 4500) & (sources["rv_template_teff"] < 6500)
        if cool.sum() < 12:
            continue
        cool &= np.abs(sources["med_g"] - np.nanmedian(sources["med_g"][cool])) < 6.0
        cool &= sources["ruwe"] < 1.4
        if cool.sum() < 12:
            continue
        ra0, dec0 = np.median(sources["ra"][inside]), np.median(sources["dec"][inside])
        x = (((sources["ra"] - ra0 + 180.0) % 360.0) - 180.0) * np.cos(np.radians(dec0))
        y = sources["dec"] - dec0
        design = np.vstack([np.ones(cool.sum()), x[cool], y[cool]]).T
        expected = {}
        dispersion = float("nan")
        for label, values in (("gaia", sources["med_g"]), ("albireo", sources["med_a"])):
            keep = np.ones(cool.sum(), dtype=bool)
            for _ in range(3):
                coefficient, *_ = np.linalg.lstsq(design[keep], values[cool][keep], rcond=None)
                residual = values[cool] - design @ coefficient
                keep = np.abs(residual) < 3.0 * max(width(residual[keep]), 0.3)
            expected[label] = coefficient[0] + coefficient[1] * x + coefficient[2] * y
            if label == "gaia":
                dispersion = width(residual[keep])
        out["clusters"].append(
            {
                "cluster": str(name),
                "n_members": int(inside.sum()),
                "n_cool": int(cool.sum()),
                "dispersion": float(dispersion),
            }
        )
        for row in np.flatnonzero(inside):
            out["members"].append(
                {
                    "cluster": str(name),
                    "source_id": int(sources["source_id"][row]),
                    "teff": float(sources["rv_template_teff"][row]),
                    "grvs": float(sources["grvs"][row]),
                    "gaia": float(sources["med_g"][row] - expected["gaia"][row]),
                    "albireo": float(sources["med_a"][row] - expected["gaia"][row]),
                    "albireo_own": float(sources["med_a"][row] - expected["albireo"][row]),
                    "vsini": float(sources["vsini_used"][row]),
                    "ruwe": float(sources["ruwe"][row]),
                }
            )
    members = out["members"]
    out["cluster_temperature"] = []
    for lo, hi in ((4500, 6500), (6500, 7500), (7500, 9000), (9000, 11000), (11000, 16000)):
        part = [
            m for m in members if lo <= m["teff"] < hi and m["ruwe"] < 1.4 and abs(m["gaia"]) < 30
        ]
        if len(part) >= 5:
            g, a = _cell([m["gaia"] for m in part]), _cell([m["albireo"] for m in part])
            own = _cell([m["albireo_own"] for m in part])
            names = sorted({m["cluster"] for m in part})
            sizes = {name: sum(m["cluster"] == name for m in part) for name in names}
            largest = max(sizes, key=sizes.get)
            rng = np.random.default_rng(31)
            errors = {
                key: clustered_error(
                    [np.array([m[key] for m in part if m["cluster"] == name]) for name in names],
                    rng,
                )
                for key in ("gaia", "albireo", "albireo_own")
            }
            without = [
                float(np.median([m["albireo_own"] for m in part if m["cluster"] != name]))
                for name in names
                if len(names) > 1
            ]
            out["cluster_temperature"].append(
                {
                    "low": lo,
                    "high": hi,
                    "n": g["n"],
                    "n_clusters": len(names),
                    "largest_cluster": str(largest),
                    "largest_share": sizes[largest] / len(part),
                    "gaia_error_clustered": errors["gaia"],
                    "albireo_error_clustered": errors["albireo"],
                    "albireo_own_error_clustered": errors["albireo_own"],
                    "albireo_own_without_one": [min(without), max(without)] if without else [],
                    "gaia": g["median"],
                    "gaia_error": g["error"],
                    "gaia_width": g["width"],
                    "albireo": a["median"],
                    "albireo_error": a["error"],
                    "albireo_width": a["width"],
                    "albireo_own": own["median"],
                    "albireo_own_error": own["error"],
                }
            )
    return out


def tier2_faint(sources: dict) -> list[dict]:
    """The velocity of the mean spectrum against the published source velocity."""
    with np.errstate(over="ignore", invalid="ignore"):
        stack = C_KMS * np.expm1(sources["stack_velocity"] / C_KMS)
    d = stack - sources["radial_velocity_single"]
    error = np.hypot(sources["stack_sigma"], sources["radial_velocity_single_error"])
    usable = (
        np.isfinite(d)
        & (sources["rv_template_teff"] < 6750)
        & sources["radial_velocity_single_is_valid"]
    )
    rows = []
    for centre in np.arange(6.0, 14.01, 0.5):
        inside = usable & (np.abs(sources["grvs"] - centre) < 0.25)
        if inside.sum() < 20:
            continue
        centre_d = float(np.median(d[inside]))
        rows.append(
            {
                "grvs": float(centre),
                "n": int(inside.sum()),
                "median": centre_d,
                "median_error": median_error(d[inside]),
                "width": width(d[inside]),
                "gaia_error": float(np.nanmedian(sources["radial_velocity_single_error"][inside])),
                "stack_error": float(np.nanmedian(sources["stack_sigma"][inside])),
                "normalised_width": width((d[inside] - centre_d) / error[inside]),
                "beyond_10": float(np.mean(np.abs(d[inside] - centre_d) > 10.0)),
                "method": float(np.nanmedian(sources["rv_single_method_used"][inside])),
            }
        )
    return rows


def tier2_checks(transits: dict, sources: dict) -> dict:
    """Conventions, corrections, flags and counts."""
    out: dict = {}
    status = sources["status"]
    out["n_sample"] = int(status.size)
    out["n_with_spectra"] = int(np.sum(status != "no epoch spectra"))
    out["n_no_spectra"] = int(np.sum(status == "no epoch spectra"))
    out["n_no_spectra_systemic"] = int(
        np.sum((status == "no epoch spectra") & sources["has_systemic_rv"])
    )
    out["n_failed"] = int(np.sum(np.char.startswith(status, "failed")))
    out["n_not_detected"] = int(np.sum(np.char.startswith(status, "template not detected")))
    out["n_measured"] = int(sources["measured"].sum())
    out["n_constant"] = int((sources["measured"] & sources["constant"]).sum())
    out["n_realigned"] = int(np.nansum(sources["realigned"]))
    out["n_transits"] = int(transits["row"].size)
    out["n_transits_ok"] = int(transits["ok"].sum())
    out["n_transits_common"] = int(transits["common"].sum())
    out["n_transits_at_edge"] = int(transits["t_at_edge"].sum())
    out["n_transits_self"] = int(np.isfinite(transits["s_velocity"]).sum())

    # Doppler convention: albireo's logarithmic velocity minus Gaia, against velocity
    bright = transits["common"] & (transits["grvs"] < 11.0) & (transits["teff"] < 6750)
    d_log = transits["v_log"] - transits["v_g"]
    d_cz = transits["v_a"] - transits["v_g"]
    rest = bright & (np.abs(transits["v_g"]) < 30.0)
    base_log, base_cz = float(np.median(d_log[rest])), float(np.median(d_cz[rest]))
    out["doppler"] = []
    for lo, hi in ((150.0, 250.0), (250.0, 700.0)):
        fast = bright & (np.abs(transits["v_g"]) >= lo) & (np.abs(transits["v_g"]) < hi)
        if fast.sum() >= 50:
            out["doppler"].append(
                {
                    "low": lo,
                    "high": hi,
                    "n": int(fast.sum()),
                    "n_sources": int(np.unique(transits["row"][fast]).size),
                    "logarithmic": float(np.median(d_log[fast])) - base_log,
                    "cz": float(np.median(d_cz[fast])) - base_cz,
                    "error": median_error(d_cz[fast]),
                    "expected": float(-np.median(transits["v_g"][fast] ** 2) / (2.0 * C_KMS)),
                }
            )

    # the systematic correction of the pipeline: is it in the wavelengths of the spectra?
    correction = transits["g_rv_systematic_corr"]
    residual = (transits["v_a"] - transits["v_g"]) - sources["d"][transits["row"]]
    with np.errstate(invalid="ignore"):
        use = (
            transits["common"]
            & np.isfinite(correction)
            & np.isfinite(residual)
            & (transits["grvs"] > 8.0)
            & (transits["grvs"] < 12.0)
            & (np.abs(residual) < 20.0)
        )
    weight = 1.0 / transits["g_radial_velocity_error"][use] ** 2
    x = correction[use] - np.average(correction[use], weights=weight)
    out["correction_slope"] = float(np.sum(weight * x * residual[use]) / np.sum(weight * x * x))
    out["correction_slope_error"] = float(np.sum(weight * x * x) ** -0.5)
    out["correction_range"] = [float(v) for v in np.percentile(correction[use], [1, 50, 99])]

    # deblended transits: published error and scatter against clean transits of the same stars
    deblended = transits["deblended_ccds"] > 0
    out["deblended_fraction"] = float(np.mean(deblended[transits["kept"]]))
    out["deblended"] = []
    error_g, error_a = transits["g_radial_velocity_error"], transits["t_sigma_ivar"]
    for g0, g1 in ((7.0, 9.0), (9.0, 10.0), (10.0, 11.0), (11.0, 12.0), (12.0, 13.0)):
        inside = transits["common"] & np.isfinite(transits["res_g"]) & (transits["teff"] < 6750)
        inside &= (transits["g_grvs_mag"] >= g0) & (transits["g_grvs_mag"] < g1)
        a, b = inside & deblended, inside & ~deblended
        if a.sum() >= 200 and b.sum() >= 200:
            out["deblended"].append(
                {
                    "g_low": g0,
                    "g_high": g1,
                    "n_deblended": int(a.sum()),
                    "n_clean": int(b.sum()),
                    "error_ratio": float(np.median(error_g[a]) / np.median(error_g[b])),
                    "gaia_pull_deblended": width(transits["res_g"][a] / error_g[a]),
                    "gaia_pull_clean": width(transits["res_g"][b] / error_g[b]),
                    "albireo_pull_deblended": width(transits["res_a"][a] / error_a[a]),
                    "albireo_pull_clean": width(transits["res_a"][b] / error_a[b]),
                    "albireo_error_ratio": float(np.median(error_a[a]) / np.median(error_a[b])),
                }
            )

    # validity of the published epoch velocities, and what albireo finds on the invalid ones
    out["validity"] = []
    finite = np.isfinite(transits["v_g"])
    reason = transits["g_rv_invalid_reason"]
    centre_a = sources["med_a"][transits["row"]]
    shift = sources["d"][transits["row"]]
    edges = (5.0, 9.0, 10.0, 11.0, 11.5, 12.0, 12.5, 13.0, 13.5, 14.0)
    for g0, g1 in itertools.pairwise(edges):
        inside = (
            transits["kept"]
            & transits["g_matched"]
            & (transits["grvs"] >= g0)
            & (transits["grvs"] < g1)
        )
        inside &= transits["teff"] < 6750
        if inside.sum() < 500:
            continue
        row = {
            "g_low": g0,
            "g_high": g1,
            "n": int(inside.sum()),
            "valid_fraction": float(np.mean(transits["valid"][inside])),
            "finite_fraction": float(np.mean(finite[inside])),
            "albireo_fraction": float(np.mean(transits["ok"][inside])),
        }
        flagged = inside & finite & ~transits["valid"] & np.isfinite(centre_a)
        good = inside & transits["valid"] & finite & np.isfinite(centre_a)
        row["n_invalid_with_velocity"] = int(flagged.sum())
        if flagged.sum() >= 50:
            # distance of a velocity from albireo's source median, in units of its own error
            pull_bad = (transits["v_g"][flagged] - centre_a[flagged] + shift[flagged]) / error_g[
                flagged
            ]
            pull_good = (transits["v_g"][good] - centre_a[good] + shift[good]) / error_g[good]
            row["invalid_beyond_3"] = float(np.mean(np.abs(pull_bad) > 3.0))
            row["valid_beyond_3"] = float(np.mean(np.abs(pull_good) > 3.0))
            row["outlier_bit_fraction"] = float(np.mean((reason[flagged] >> 9) & 1))
            own = flagged & transits["ok"]
            pull_own = (transits["v_a"][own] - centre_a[own]) / error_a[own]
            row["albireo_on_invalid_beyond_3"] = float(np.mean(np.abs(pull_own) > 3.0))
            own = good & transits["ok"]
            pull_own = (transits["v_a"][own] - centre_a[own]) / error_a[own]
            row["albireo_on_valid_beyond_3"] = float(np.mean(np.abs(pull_own) > 3.0))
        out["validity"].append(row)

    # Transits returned on an integer shift of the template grid. The chi-square is an
    # exact quadratic inside a cell of the grid and has a kink at every integer shift, so
    # a minimum close to a node falls on it. With velocities spread evenly over a cell the
    # share on a node times half the grid step bounds the displacement.
    node = np.abs(transits["v_log"] / GRID_KMS - np.round(transits["v_log"] / GRID_KMS)) < 1e-6
    out["grid"] = []
    for lo, hi in ((0.0, 3.0), (3.0, 6.0), (6.0, 15.0), (15.0, 40.0), (40.0, 1e9)):
        inside = transits["common"] & np.isfinite(transits["res_a"])
        inside &= (transits["snr_median"] >= lo) & (transits["snr_median"] < hi)
        a, b = inside & node, inside & ~node
        if a.sum() < 50:
            continue
        share = float(a.sum() / inside.sum())
        out["grid"].append(
            {
                "snr_low": lo,
                "snr_high": hi if hi < 1e8 else None,
                "n": int(inside.sum()),
                "share": share,
                "pull_on": width(transits["res_a"][a] / error_a[a]),
                "pull_off": width(transits["res_a"][b] / error_a[b]),
                "error": float(np.median(error_a[inside])),
            }
        )

    # the template-free estimate against the template estimate on the same bright transits
    own = (
        sources["measured"]
        & (sources["n_self"] >= 16)
        & sources["constant"]
        & (sources["rv_template_teff"] < 6750)
    )
    out["self_template"] = {"n": int(own.sum())}
    if own.sum() >= 5:
        out["self_template"].update(
            ratio=float(np.median(sources["s_self"][own] / sources["s_a_self"][own])),
            self=float(np.median(sources["s_self"][own])),
            template=float(np.median(sources["s_a_self"][own])),
            snr=float(np.median(sources["snr"][own])),
        )
    return out


def tier2_floor(transits: dict, sources: dict) -> dict:
    """The error to add in quadrature for albireo's formal errors to match bright constant stars.

    For constant cool stars brighter than ``G_RVS`` = 9 the per-source dispersion of the
    residuals over ``sqrt(sigma^2 + floor^2)`` is computed for a range of floors; the floor
    at which its median over the stars equals one is returned. The model of the published
    errors has a floor of ``sqrt(0.02)`` = 0.141 km/s.
    """
    use = (
        sources["measured"]
        & sources["constant"]
        & (sources["rv_template_teff"] < 6750)
        & (sources["grvs"] < 9.0)
    )
    member = transits["common"] & np.isfinite(transits["res_a"]) & use[transits["row"]]
    order = np.argsort(transits["row"][member], kind="stable")
    row = transits["row"][member][order]
    out = {"n": int(np.unique(row).size), "gaia_floor": 0.02**0.5}
    if out["n"] < 30:
        return out
    residual = transits["res_a"][member][order]
    sigma = transits["t_sigma_ivar"][member][order]
    published = transits["g_radial_velocity_error"][member][order]
    residual_g = transits["res_g"][member][order]
    starts = np.flatnonzero(np.r_[True, row[1:] != row[:-1]])
    ends = np.r_[starts[1:], row.size]
    expectation = expectation_for(ends - starts)

    def statistic(pull):
        return float(
            np.median(
                np.array([width(pull[a:b]) for a, b in zip(starts, ends, strict=True)])
                / expectation
            )
        )

    floors = np.arange(0.0, 0.4001, 0.01)
    curve = np.array([statistic(residual / np.hypot(sigma, floor)) for floor in floors])
    out["z_without"] = float(curve[0])
    out["z_gaia"] = statistic(residual_g / published)
    out["sigma"] = float(np.median(sigma))
    out["published"] = float(np.median(published))
    out["floor"] = (
        float(np.interp(1.0, curve[::-1], floors[::-1]))
        if curve[0] > 1.0 > curve[-1]
        else float("nan")
    )
    out["z_with_gaia_floor"] = statistic(residual / np.hypot(sigma, out["gaia_floor"]))
    # Residuals of the two measurements on the same transits: the covariance is the part
    # they share (the star, and anything common to a transit's spectrum), the remainder of
    # each variance is its own.
    out["shared"] = []
    magnitude = sources["grvs"][row]
    for g0, g1 in ((5.0, 7.0), (7.0, 8.0), (8.0, 9.0)):
        inside = (magnitude >= g0) & (magnitude < g1) & np.isfinite(residual_g)
        if inside.sum() < 300:
            continue
        var_a, var_g = width(residual[inside]) ** 2, width(residual_g[inside]) ** 2
        covariance = 0.5 * (var_a + var_g - width((residual - residual_g)[inside]) ** 2)
        out["shared"].append(
            {
                "g_low": g0,
                "g_high": g1,
                "n": int(inside.sum()),
                "albireo": var_a**0.5,
                "gaia": var_g**0.5,
                "difference": width((residual - residual_g)[inside]),
                "common": max(covariance, 0.0) ** 0.5,
                "albireo_own": max(var_a - covariance, 0.0) ** 0.5,
                "gaia_own": max(var_g - covariance, 0.0) ** 0.5,
                "albireo_formal": float(np.median(sigma[inside])),
                "gaia_raw": float(
                    np.median(
                        np.sqrt(np.clip(published[inside] ** 2 - MODEL_FLOOR_VARIANCE, 0, None))
                    )
                ),
            }
        )
    return out


def command_analyse(args) -> None:
    import json

    sources, pairs = load_tier1()
    numbers = {
        "tier1": {
            "n_sources": int(sources["source_id"].size),
            "n_pairs": int(pairs["dv"].size),
            "n_transits": int(sources["n"].sum()),
            "n_constant": int(sources["constant"].sum()),
            "n_catalogue": int(sources["cat_matched"].sum()),
            "magnitude": tier1_by_magnitude(sources, pairs),
            "temperature": tier1_by_temperature(sources, pairs),
            "systematics": tier1_systematics(pairs),
            "references": tier1_references(sources),
            "signal_to_noise": tier1_signal_to_noise(sources),
            "methods": tier1_methods(sources),
            "map": tier1_map(sources),
            "small_sample": {
                str(n): float(small_sample_expectation()[n])
                for n in (8, 10, 15, 20, 25, 30, 40, 60, 100)
            },
        }
    }
    del pairs
    folder = WORK / args.results
    if (folder / "transits.npz").is_file():
        transits, stars = load_tier2(args.results)
        tier2_source_statistics(transits, stars)
        numbers["tier2"] = {
            "counts": tier2_checks(transits, stars),
            "floor": tier2_floor(transits, stars),
            "magnitude": tier2_by_magnitude(stars),
            "agreement": tier2_agreement(transits),
            "classes": tier2_by_class(stars),
            "references": tier2_references(stars),
            "field_of_view": tier2_pairs(transits),
            "map": tier2_map(stars),
            "hot": tier2_hot(stars),
            "faint": tier2_faint(stars),
        }
        keep = {name: values for name, values in stars.items() if values.dtype.kind in "fiub"}
        keep.update({name: stars[name] for name in ("class", "ref_set", "cluster", "status")})
        np.savez(folder / "tier2_sources.npz", **keep)
    path = folder / "numbers.json"
    path.write_text(json.dumps(numbers, indent=1), encoding="utf-8")
    print(f"wrote {path}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    reduce = commands.add_parser("reduce")
    reduce.set_defaults(run=command_reduce)
    analyse = commands.add_parser("analyse")
    analyse.add_argument("--results", default="results")
    analyse.set_defaults(run=command_analyse)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    sys.exit(main())
