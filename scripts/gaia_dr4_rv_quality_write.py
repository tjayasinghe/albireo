"""Report of the Gaia DR4 radial-velocity quality study, written from the result tables.

One description of the study is rendered twice: as the documentation page
``docs/reports/gaia-dr4-rv-quality.md`` and as a self-contained web page with the same
text and figures. Every number comes from ``<work>/<results>/numbers.json``, written by
``gaia_dr4_rv_quality_report.py analyse``; the figures come from
``gaia_dr4_rv_quality_figures.py``.

Usage::

    python scripts/gaia_dr4_rv_quality_write.py [--results results] [--figures DIR]
"""

from __future__ import annotations

import argparse
import datetime
import html
import json
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gaia_dr4_rv_quality_report as study

REPO = study.REPO
WORK = study.WORK
PAGE = REPO / "docs" / "reports" / "gaia-dr4-rv-quality.md"
FIGURES = REPO / "docs" / "reports" / "gaia-dr4-rv-quality" / "figures"

#: Order of the figures on the page; the file of figure ``k`` is ``figKK-<name>-<mode>.png``.
FIGURE_ORDER = ("sample", "spectra", "precision", "calibration", "agreement", "signal_to_noise",
                "map", "accuracy", "zero_point", "hot", "field_of_view", "faint", "flagged",
                "orbits")  # fmt: skip

#: Counts printed in the DR4 papers (Blomme et al. 2026).
DR4_VALID_EPOCH_RVS = 696_260_959

PAPERS = {
    "B": ("Blomme et al. (2026)", "https://arxiv.org/abs/2612.04042"),
    "L": ("Lobel et al. (2026)", "https://arxiv.org/abs/2612.02866"),
    "S": ("Sartoretti et al. (2026)", "https://arxiv.org/abs/2612.05093"),
    "F": ("Fabricius et al. (2026)", "https://arxiv.org/abs/2612.02792"),
}


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------


def good(value) -> bool:
    return value is not None and np.isfinite(value)


def num(value, digits: int = 2) -> str:
    return f"{value:.{digits}f}" if good(value) else "n/a"


def signed(value, digits: int = 2) -> str:
    return f"{value:+.{digits}f}".replace("-", "−") if good(value) else "n/a"


def pm(value, error, digits: int | None = None) -> str:
    if digits is None:
        digits = 3 if good(error) and error < 0.0095 else 2
    return f"{signed(value, digits)} ± {num(error, digits)}"


def both_signed(pair, digits: int = 2) -> str:
    return f"{signed(pair[0], digits)} to {signed(pair[1], digits)}"


def pct(value, digits: int = 0) -> str:
    return f"{100.0 * value:.{digits}f}" if good(value) else "n/a"


def count(value) -> str:
    return f"{int(value):,}"


def at(rows: list[dict], value: float, key: str = "grvs") -> dict:
    for row in rows:
        if abs(row[key] - value) < 1e-6:
            return row
    return {}


def get(row: dict, name: str) -> float:
    value = row.get(name)
    return float(value) if good(value) else float("nan")


def span(
    rows: list[dict], name: str, low: float, high: float, key: str = "grvs"
) -> tuple[float, float]:
    values = [
        row[name] for row in rows if low - 1e-6 <= row[key] <= high + 1e-6 and good(row.get(name))
    ]
    return (min(values), max(values)) if values else (float("nan"), float("nan"))


def both(pair, digits: int = 2) -> str:
    return f"{num(pair[0], digits)} to {num(pair[1], digits)}"


# ---------------------------------------------------------------------------
# Content
# ---------------------------------------------------------------------------


def provenance() -> str:
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True,
                                text=True, check=True).stdout.strip()  # fmt: skip
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO,
                               capture_output=True, text=True, check=True).stdout.strip()  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        return "albireo, commit not recorded"
    today = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d")
    return f"albireo {commit}{' with uncommitted changes' if dirty else ''}, {today} UTC"


def content(numbers: dict) -> list[tuple]:
    """The page as a list of blocks: headings, paragraphs, lists, tables and figures."""
    t1, t2 = numbers["tier1"], numbers["tier2"]
    m1, m2 = t1["magnitude"], t2["magnitude"]
    counts = t2["counts"]
    reference = t1["references"]
    blocks: list[tuple] = []
    add = blocks.append

    # derived values used in more than one place
    scatter = {g: get(at(m1, g), "scatter_constant") for g in (6.0, 8.0, 10.0, 12.0, 13.0, 13.5)}
    published = {
        g: get(at(m1, g), "error") for g in (5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 13.5)
    }
    pull = {g: get(at(m1, g), "pair_pull") for g in (4.0, 5.0, 13.0, 13.5)}
    pull_core = span(m1, "pair_pull", 5.0, 12.5)
    z_core = span(m1, "z_constant", 6.5, 12.5)
    z_raw_all = span(m1, "z_all_raw", 7.0, 10.0)
    claim_z = [v for g, v in study.CLAIM_Z_ALL.items() if 7.0 <= g <= 10.0]
    expectation = get(at(m1, 10.0), "expectation")
    n_typical = get(at(m1, 10.0), "n_transits")
    bright = t1["temperature"]["bright"]
    hot_bins = [r for r in bright if r["teff_low"] >= 7500]
    mid_pull = (min(r["pair_pull"] for r in bright if 3700 <= r["teff_low"] < 6500),
                max(r["pair_pull"] for r in bright if 3700 <= r["teff_low"] < 6500))  # fmt: skip
    heat = np.array(t1["temperature"]["pair_pull"], dtype=float)
    cool_heat = heat[0, :5][np.isfinite(heat[0, :5])]
    ratio_rows = [
        r
        for r in m2
        if 7.0 <= r["grvs"] <= 13.0 and r.get("n", 0) >= 30 and good(r.get("scatter_ratio"))
    ]
    ratio = (
        min(r["scatter_ratio"] for r in ratio_rows),
        max(r["scatter_ratio"] for r in ratio_rows),
    )
    ratio_median = float(np.median([r["scatter_ratio"] for r in ratio_rows]))
    agreement = t2["agreement"]["magnitude"]
    norm_bright = span(agreement, "normalised_width", 6.5, 8.5)
    norm_faint = span(agreement, "normalised_width", 11.5, 13.5)
    offset_range = span(agreement, "median", 6.0, 13.0)
    floor = t2["floor"]
    own = counts["self_template"]
    classes = {r["class"]: r for r in t2["classes"]}
    cool_classes = [
        r for r in t2["classes"] if r["class"] not in ("A stars", "B stars") and r["n"] >= 50
    ]
    lowest = min(cool_classes, key=lambda r: r["d"])
    highest = max(cool_classes, key=lambda r: r["d"])
    class_range = (
        f"{signed(lowest['d'])} km/s ({lowest['class']}) to {signed(highest['d'])} "
        f"({highest['class']})"
    )
    types = {r["type"]: r for r in reference["spectral_type"]}
    methods = t1["methods"]
    method2 = {r["grvs"]: r for r in methods if r["method"] == 2}
    method1 = [r for r in methods if r["method"] == 1 and r["n"] >= 1000]
    identical = min(r["identical_fraction"] for r in method1)
    identical_high = max(r["identical_fraction"] for r in method1)
    fov2 = t2["field_of_view"]["magnitude"]
    hot = t2["hot"]
    hot_rows = [r for r in hot["temperature"] if 7000 <= r["low"] < 10000]
    hot_low, hot_high = min(r["median"] for r in hot_rows), max(r["median"] for r in hot_rows)
    hotter = [r for r in hot["temperature"] if r["low"] >= 10000]
    rotation = hot["rotation"]
    cluster = {r["low"]: r for r in hot["cluster_temperature"]}
    validity = counts["validity"]
    outliers = {g: get(at(m1, g), "pair_outliers") for g in (10.0, 12.0, 13.0, 13.5)}
    quality = {}
    for label, part in t1["signal_to_noise"]["classes"].items():
        values = [e * s for e, s, n in zip(part["error"], part["snr"], part["n"], strict=True)
                  if good(e) and good(s) and 8.0 < s < 60.0 and n >= 100]  # fmt: skip
        quality[label] = float(np.median(values)) if values else float("nan")
    share = t1["n_transits"] / DR4_VALID_EPOCH_RVS
    paper = study.CLAIM_PRECISION
    claim_best = both(study.CLAIM_Z_BEST[(8.25, 10.5)])
    interval = f"{t1['systematics']['interval_min']:.1f}"
    error_constant = {g: get(at(m1, g), "error_constant") for g in paper if at(m1, g)}
    track = max(
        abs(r["error_constant"] / r["scatter_constant"] - 1.0)
        for r in m1
        if 6.0 <= r["grvs"] <= 13.0 and good(r.get("error_constant"))
    )
    paper_bright = [paper[g] / error_constant[g] - 1.0 for g in (6.0, 7.0, 8.0, 9.0)]
    paper_faint = max(abs(paper[g] / error_constant[g] - 1.0) for g in (10.0, 11.0, 12.0, 13.0))
    paper_all = max(abs(paper[g] / error_constant[g] - 1.0) for g in (6.0, 8.0, 10.0, 12.0, 13.5))
    pull_mid = span(m1, "pair_pull", 9.0, 10.5)
    z_mid = span(m1, "z_constant", 9.0, 10.5)
    pull_bright = span(m1, "pair_pull", 4.0, 5.0)
    pull_flat = span(m1, "pair_pull", 5.5, 8.5)
    pull_small = max(span(m1, "pair_pull", 6.5, 8.0)[1], span(m1, "pair_pull", 11.0, 12.5)[1])
    z_faint = {g: get(at(m1, g), "z_constant") for g in (13.0, 13.5)}
    z_raw_best = span(m1, "z_constant_raw", 8.5, 10.5)
    floors = span(m1, "pair_floor", 5.0, 8.0)
    fov_median = {
        g: (get(at(m1, g), "fov_median"), get(at(m1, g), "fov_median_error"))
        for g in (9.0, 10.0, 11.0, 12.0, 13.0, 13.5)
    }
    fov_bright = max(
        abs(r["fov_median"]) for r in m1 if 5.0 <= r["grvs"] <= 9.0 and good(r.get("fov_median"))
    )
    fov_gap = [
        r["fov_offset"] - r["fov_median"]
        for r in m1
        if 10.0 <= r["grvs"] <= 12.5 and good(r.get("fov_median"))
    ]
    cool_m = t1["temperature"]["cool_bright"]
    spull = reference["standard_pull"]
    a_bins = [r for r in bright if 7500 <= r["teff_low"] < 12000]
    pairs_bright = fov2[0]
    paired = {(r["g_low"], r["g_high"]): r for r in fov2}
    shared = floor.get("shared", [{}])[0]
    class_spread = highest["d"] - lowest["d"]
    flag_bins = t2.get("flagged", {}).get("bins", [])
    flag_window = t2.get("flagged", {}).get("window", float("nan"))
    faint_bins = [b for b in flag_bins if b["g_low"] >= 12.5]
    orbit_bins = {b["g_low"]: b["methods"] for b in t2.get("orbits", {}).get("bins", [])}

    def listed(items) -> str:
        items = list(items)
        return ", ".join(items[:-1]) + " and " + items[-1]

    summary_faint = []
    if faint_bins:
        mid_b, last_b = faint_bins[-2], faint_bins[-1]
        summary_faint.append(
            f"**Flagged transits.** For APOGEE stars of constant velocity, "
            f"{pct(mid_b['flagged_share'])} percent of the transits are flagged invalid at G_RVS 13 to 13.5 "
            f"and {pct(last_b['flagged_share'])} percent at 13.5 to 14. Of the velocities published for "
            f"flagged transits, {pct(1 - mid_b['outside_share'])} and {pct(1 - last_b['outside_share'])} "
            f"percent lie within {flag_window:g} km/s of the source velocity, and those hold "
            f"{num(mid_b['gaia_flagged']['relative'])} and {num(last_b['gaia_flagged']['relative'], 1)} "
            f"times the information of the valid velocities ({num(mid_b['gaia_flagged']['relative_simple'])} "
            f"and {num(last_b['gaia_flagged']['relative_simple'], 1)} under a simpler model of the "
            f"residuals). The velocities of this study on the same transits hold "
            f"{num(mid_b['albireo_flagged_same']['relative'])} and "
            f"{num(last_b['albireo_flagged_same']['relative'], 1)}. Neither improves on the published "
            f"source velocity as the velocity of a star."
        )
    if orbit_bins and faint_bins:
        o = orbit_bins[13.0]
        summary_faint.append(
            f"**Orbits at the faint end.** An orbit fitted to the spectra themselves, through the "
            f"chi-square of each transit over velocity, gives the semi-amplitude at a known ephemeris with "
            f"an error of {num(o['joint']['k_error_shared'], 1)} km/s at G_RVS 13 to 13.5, against "
            f"{num(o['albireo_epochs']['k_error_shared'], 1)} from the epoch velocities of this study, "
            f"{num(o['gaia_all']['k_error_shared'], 1)} from all published epoch velocities and "
            f"{num(o['gaia_valid']['k_error_shared'], 1)} from the valid ones, for the same stars. The "
            f"test was made on stars of constant velocity and with their validity flags."
        )

    def figure(name: str, caption: str) -> None:
        add(("figure", name, caption))

    # ------------------------------------------------------------------ introduction
    add(("title", "Gaia DR4 radial velocities: a check against the epoch spectra"))
    add(
        (
            "p",
            f"Gaia DR4 publishes a radial velocity and an error for every transit of a star across the "
            f"Radial Velocity Spectrometer (RVS), and for stars brighter than G_RVS = 14 the spectrum of the "
            f"transit. This page reports two tests of those epoch velocities. The first uses the published "
            f"values alone: {count(t1['n_transits'])} valid epoch velocities of {count(t1['n_sources'])} stars. "
            f"The second measures the velocities again from the published epoch spectra of "
            f"{count(counts['n_measured'])} stars, with the template correlation of albireo, which shares no "
            f"code and no templates with the Gaia pipeline. The results are set against the statements of the "
            f"DR4 papers ([{PAPERS['B'][0]}]({PAPERS['B'][1]}), [{PAPERS['S'][0]}]({PAPERS['S'][1]}), "
            f"[{PAPERS['L'][0]}]({PAPERS['L'][1]}), [{PAPERS['F'][0]}]({PAPERS['F'][1]})). The page and its "
            f"figures are written by `scripts/gaia_dr4_rv_quality_write.py` from the result tables "
            f"({provenance()}); the values of the papers are entered as read.",
        )
    )

    # ------------------------------------------------------------------ summary
    add(("h2", "Summary", "summary"))
    add(
        (
            "ol",
            [
                f"**Precision of one transit.** For reference stars of constant velocity the scatter of the "
                f"published epoch velocities is {num(scatter[6.0])} km/s at G_RVS = 6, {num(scatter[8.0])} at 8, "
                f"{num(scatter[10.0])} at 10, {num(scatter[12.0], 1)} at 12 and {num(scatter[13.5], 1)} at 13.5. "
                f"The median published error of the same stars is within {pct(track)} percent of that scatter "
                f"from G_RVS 6 to 13, and the precision curve of the validation paper is within "
                f"{pct(paper_all)} percent of that error.",
                f"**Calibration of the published errors.** For two transits {interval} minutes apart, the "
                f"scatter of the velocity difference over its published error is {both(pull_core)} from G_RVS = 5 "
                f"to 12.5. Within that band the errors are too large by {pct(1 - pull_mid[1])} to "
                f"{pct(1 - pull_mid[0])} percent at G_RVS 9 to 10.5 and by {pct(1 - pull_bright[1])} to "
                f"{pct(1 - pull_bright[0])} percent at 4 to 5. Fainter than 12.5 they are too small: by "
                f"{pct(pull[13.0] - 1)} percent at 13 and {pct(pull[13.5] - 1)} at 13.5 from the pairs, by "
                f"{pct(z_faint[13.0] - 1)} and {pct(z_faint[13.5] - 1)} percent from the constant stars. For "
                f"templates hotter than 7500 K they are too small by {pct(hot_bins[0]['pair_pull'] - 1)} to "
                f"{pct(hot_bins[-1]['pair_pull'] - 1)} percent.",
                f"**The over-estimate stated by the validation paper.** The paper reads errors that are too "
                f"large from a per-star statistic below 1. Its values for the best reference stars "
                f"({claim_best}) are reproduced ({both(z_raw_best)}), but most of their deficit is a bias of the "
                f"statistic, which is {num(expectation)} for exact errors and {n_typical:.0f} transits. The "
                f"over-estimate that remains is the {pct(1 - pull_mid[1])} to {pct(1 - pull_mid[0])} percent "
                f"above.",
                f"**Agreement of an independent measurement.** albireo, with BOSZ synthetic templates and the "
                f"published line-spread functions, reproduces the epoch velocities of cool stars: on the same "
                f"transits its scatter is {both(ratio)} times that of the published velocities, and the "
                f"difference between the two has a scatter of {both(norm_faint)} of the published error fainter "
                f"than G_RVS = 11.5. On pairs of transits brighter than G_RVS = 8, albireo's formal errors need "
                f"{num(pairs_bright.get('albireo_floor', float('nan')))} km/s added in quadrature, where the "
                f"model of the published errors contains {num(floor['gaia_floor'], 3)} km/s, and the residuals "
                f"of the two measurements of a bright transit are largely common.",
                f"**Zero point.** The published source velocities differ in the median by "
                f"{pm(reference['all_standard']['offset'], reference['all_standard']['offset_error'])} km/s from "
                f"{count(reference['n_standard'])} velocity standards and by "
                f"{pm(reference['all_apogee']['offset'], reference['all_apogee']['offset_error'])} km/s from "
                f"{count(reference['all_apogee']['n'])} APOGEE DR17 stars; both sets entered the calibration of "
                f"DR4. The offset depends on the spectral type (A {signed(types['A']['offset'])}, F "
                f"{signed(types['F']['offset'])}, G {signed(types['G']['offset'])}, K "
                f"{signed(types['K']['offset'])}, M {signed(types['M']['offset'])} km/s) and on metallicity "
                f"({pm(reference['metallicity_slope_giants'], reference['metallicity_slope_giants_error'])} km/s "
                f"per dex for giants, "
                f"{pm(reference['metallicity_slope_dwarfs'], reference['metallicity_slope_dwarfs_error'])} for "
                f"dwarfs). On the same spectra, this study minus DR4 runs from {class_range} over the classes "
                f"of cool stars: the zero point depends on the templates at the level of a few tenths of a "
                f"km/s.",
                f"**Residual offsets at the faint end.** Fainter than G_RVS = 11 the source velocity, from "
                f"combined correlation functions, is {num(-method2[11.0]['difference'], 3)} km/s below the "
                f"median of the same star's epoch velocities at 11 and {num(-method2[13.0]['difference'])} at "
                f"13. The median difference between the following and the preceding field of view of a pair "
                f"is within {num(fov_bright)} km/s from G_RVS 5 to 9, {signed(fov_median[11.0][0])} at "
                f"11, {signed(fov_median[12.0][0])} at 12 and {signed(fov_median[13.0][0])} at 13. The papers "
                f"document the offsets before correction; these residuals are not described.",
                f"**Hot stars.** Between 7000 and 10,000 K the velocities of this study are "
                f"{num(-hot_high, 1)} to {num(-hot_low, 1)} km/s below the published ones, and the difference "
                f"grows with rotation. {types['A']['n']} A-type standards place the published velocities at "
                f"{pm(types['A']['offset'], types['A']['offset_error'])} km/s, inside the 0 to +1 km/s read "
                f"from the validation paper. {cluster[7500]['n']} members of {cluster[7500]['n_clusters']} open "
                f"clusters place them at {pm(cluster[7500]['gaia'], cluster[7500]['gaia_error_clustered'], 1)} "
                f"km/s and this study at "
                f"{pm(cluster[7500]['albireo_own'], cluster[7500]['albireo_own_error_clustered'], 1)}: the "
                f"larger part of the difference is probably a bias of this study for rapidly rotating A "
                f"stars.",
                f"**Faint end.** Of the transits with a spectrum, the share with a valid published velocity is "
                f"{pct(validity[0]['valid_fraction'], 1)} percent brighter than G_RVS = {validity[0]['g_high']:g}, "
                f"{pct(_valid(validity, 12.5), 0)} percent at 12.5 to 13 and {pct(_valid(validity, 13.5), 0)} percent "
                f"at 13.5 to 14. Among valid velocities, pairs of transits that disagree by more than five "
                f"published errors are {pct(outliers[10.0], 1)} percent at G_RVS = 10, {pct(outliers[12.0], 1)} at "
                f"12, {pct(outliers[13.0], 1)} at 13 and {pct(outliers[13.5], 1)} at 13.5.",
                *summary_faint,
            ],
        )
    )

    # ------------------------------------------------------------------ data
    add(("h2", "Data", "data"))
    add(
        (
            "p",
            f"**Published epoch velocities.** The table of epoch parameters (`RvsEpochParametersSingle`) was "
            f"read from the DR4 bulk repository for 216 row groups, the regions of the sky that hold the "
            f"reference stars of this study, and every star in them was used. A transit is kept where "
            f"`rv_validity_flag` is true and a star where it has at least five such transits: "
            f"{count(t1['n_sources'])} stars and {count(t1['n_transits'])} epoch velocities, {pct(share, 1)} "
            f"percent of the valid epoch velocities of DR4. {count(t1['n_pairs'])} pairs of consecutive "
            f"transits are {t1['systematics']['interval_min']:.1f} minutes apart, the star crossing the "
            f"preceding and then the following field of view in one spin of the satellite. Template "
            f"parameters, source velocities, photometry and astrometry were joined for "
            f"{count(t1['n_catalogue'])} of the stars.",
        )
    )
    add(
        (
            "p",
            f"**Epoch spectra.** {count(counts['n_sample'])} stars of the same regions were selected for a "
            f"second measurement: all reference stars, and a random draw of the remaining stars with equal "
            f"numbers per cell of magnitude and template temperature. Epoch spectra are published for "
            f"{count(counts['n_with_spectra'])} of them ({count(counts['n_transits'])} transits). The "
            f"{count(counts['n_no_spectra'])} stars without spectra include "
            f"{count(counts['n_no_spectra_systemic'])} with an orbital solution, whose spectra are not in the "
            f"table that was read. {count(counts['n_measured'])} stars have at least eight transits measured "
            f"by both albireo and the pipeline.",
        )
    )
    add(
        (
            "p",
            f"**Reference velocities.** Three sets: the standards of Soubiran et al. (2018) "
            f"({count(reference['n_standard'])} in the regions), APOGEE DR17 stars with at least three visits "
            f"and a scatter of at most 0.2 km/s ({count(reference['n_apogee'])}), and members of nearby open "
            f"clusters from Hunt & Reffert (2023). The first two also define the stars of constant velocity "
            f"({count(t1['n_constant'])} with published epoch velocities, {count(counts['n_constant'])} with "
            f"spectra). They are not independent of DR4: the scaling of the published errors was calibrated "
            f"on APOGEE DR17 (Sartoretti et al.), and the magnitude-dependent correction of the zero point "
            f"was fitted to literature velocities. Agreement with them in the median is therefore partly "
            f"built in; the pairs of transits, the cluster members and the second measurement are "
            f"independent tests.",
        )
    )
    figure(
        "sample",
        "The stars of the study. Left: stars with re-measured epoch spectra on the colour-magnitude "
        "diagram, the reference sets in colour. Right: number of stars per half magnitude in the two "
        "samples.",
    )

    # ------------------------------------------------------------------ method
    add(("h2", "Method", "method"))
    small = t1["small_sample"]
    add(
        (
            "p",
            f"**Statistics.** A dispersion is half the range between the 15.85th and the 84.15th percentile. "
            f"Three statistics test the published errors. (a) For a pair of transits "
            f"{t1['systematics']['interval_min']:.1f} minutes apart, the dispersion of the velocity difference "
            f"divided by the quadrature sum of the two errors; no star varies on that baseline except the "
            f"closest binaries, so the statistic needs no selection of constant stars. An error common to "
            f"the two transits cancels in the difference: (a) tests the part of the error that is "
            f"independent between transits. (b) For a reference star of constant velocity, the dispersion "
            f"of its epoch velocities about their median divided by their errors, the statistic of Fig. 16 "
            f"of the validation paper. (c) The dispersion of a source velocity about a reference velocity. "
            f"Statistic (b) is biased low for a finite number of "
            f"transits, since the median is fitted to the same values: for unit Gaussian errors its median "
            f"over stars is {num(small['10'], 3)} for 10 transits, {num(small['20'], 3)} for 20 and "
            f"{num(small['40'], 3)} for 40. Every per-star value on this page is divided by that expectation.",
        )
    )
    add(
        (
            "p",
            "**Second measurement.** Each transit is fitted with one synthetic template (BOSZ, at the grid "
            "node nearest the template parameters that DR4 lists for the star), broadened by rotation and by "
            "the line-spread function published for the field of view, with a quadratic continuum term and "
            "the amplitude of the lines held at the value fitted to the star's mean spectrum (`albireo.todcor` "
            "with one template). The rotational broadening is fitted once per star on the mean spectrum. The "
            "noise is the published flux error with a correlation of 0.24 between adjacent samples. Stars "
            "whose first-pass velocities spread by more than their errors are fitted again with the transits "
            "aligned. albireo measures the logarithmic Doppler shift; it is converted to cz before any "
            "comparison (see the checks below). For stars with a median signal-to-noise ratio above 25 a "
            "second estimate uses no synthetic spectrum: the template of a transit is the mean of the star's "
            "other transits.",
        )
    )
    add(
        (
            "p",
            "**Reach of the comparison.** The two measurements use the same spectra, hence the same photon "
            "noise, wavelength calibration and line-spread function. Their difference isolates the method: "
            "templates, the treatment of the continuum, the estimator and its error. An error of the "
            "wavelength scale common to a transit is invisible to it and is tested by the pairs of transits "
            "and by the reference velocities.",
        )
    )
    figure(
        "spectra",
        "Six transits with the fitted template, from G_RVS = 7 to 13. Each label gives the velocity "
        "and error of this study and of DR4 for that transit.",
    )

    # ------------------------------------------------------------------ precision
    add(("h2", "Precision of one transit", "precision"))
    rows = []
    for g in (5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 13.5):
        a, b = at(m1, g), at(m2, g)
        rows.append([f"{g:g}", count(a.get("n_sources", 0)), num(get(a, "snr"), 0), num(get(a, "error")),
                     count(a.get("n_constant", 0)), num(get(a, "error_constant")),
                     num(get(a, "scatter_constant")), num(get(b, "s_a")) if good(get(b, "s_a")) else "",
                     num(paper.get(g, float("nan"))),
                     num(get(a, "pair_pull")), num(get(a, "z_constant"))])  # fmt: skip
    add(
        (
            "p",
            f"The scatter of the epoch velocities of constant reference stars about their median follows "
            f"their median published error from {num(scatter[6.0])} km/s at G_RVS = 6 to "
            f"{num(scatter[13.0], 1)} km/s at 13, within {pct(track)} percent (Fig. 3 and the table). The "
            f"constant stars are APOGEE DR17 stars and standards; no cut in temperature is applied to them, "
            f"and the table gives the error of all stars beside theirs. Brighter than G_RVS = 7 the error "
            f"levels off near 0.15 km/s, the constant term of the error model ({num(floor['gaia_floor'], 3)} "
            f"km/s). The pairs of transits, on which a star does not vary, require a term of "
            f"{both(floors)} km/s at G_RVS 5 to 8 beside the scaled raw error. The validation paper states a "
            f"precision better than 1 km/s to G_RVS = 10, which holds (published error "
            f"{num(error_constant[10.0])} km/s, scatter {num(scatter[10.0])}). The caption of its Fig. 15 "
            f"attributes the curve to the published error. Read from the figure, the curve lies "
            f"{pct(min(paper_bright))} to {pct(max(paper_bright))} percent above the published error of the "
            f"constant stars from G_RVS 6 to 9 and within {pct(paper_faint)} percent from 10 to 13; the "
            f"reference stars of that figure are not the stars used here.",
        )
    )
    add(
        (
            "table",
            [
                "G_RVS",
                "stars",
                "S/N",
                "published error, all",
                "constant stars",
                "published error, constant",
                "scatter, DR4",
                "scatter, albireo",
                "DR4 paper",
                "pairs / error",
                "constant stars / error",
            ],
            rows,
            "Epoch precision by magnitude (km/s). Published error: median over all stars and over the "
            "constant reference stars. Scatter: constant reference stars, DR4 on all their valid transits "
            "and albireo on the transits of those with spectra and a template cooler than 6750 K. DR4 "
            "paper: curve read from Fig. 15 of Blomme et al. The last two columns are statistics (a) and "
            "(b).",
        )
    )
    figure(
        "precision",
        "Epoch precision against magnitude. Top: median published error of the constant reference "
        "stars (line), their scatter in the published velocities and in those of this study, and the "
        "curve of the validation paper. Bottom: the two ratios that compare this study with DR4 on the "
        "same transits.",
    )

    # ------------------------------------------------------------------ calibration
    add(("h2", "Calibration of the published errors", "calibration"))
    faint_model = at(m1, 14.0)
    add(
        (
            "p",
            f"**By magnitude.** Statistic (a) is {both(pull_core)} from G_RVS = 5 to 12.5 and statistic (b), "
            f"for constant stars, {both(z_core)} from 6.5 to 12.5 (Fig. 4, left). At G_RVS 9 to 10.5 the "
            f"errors are too large by "
            f"{pct(1 - pull_mid[1])} to {pct(1 - pull_mid[0])} percent (statistic (a) {both(pull_mid)}, "
            f"measured to {num(get(at(m1, 10.0), 'pair_pull_error'), 3)}; statistic (b) {both(z_mid)}). At "
            f"6.5 to 8 and at 11 to 12.5 they are too small by up to {pct(pull_small - 1)} percent. "
            f"Brighter than 5 they are too large ({num(pull[4.0])} at G_RVS = 4, "
            f"{num(get(at(m1, 4.5), 'pair_pull'))} at 4.5). Fainter than 12.5 they are too small, as "
            f"[{PAPERS['L'][0]}]({PAPERS['L'][1]}) state without a number: statistic (a) gives "
            f"{pct(pull[13.0] - 1)} percent at 13 and {pct(pull[13.5] - 1)} at 13.5, statistic (b) "
            f"{pct(z_faint[13.0] - 1)} and {pct(z_faint[13.5] - 1)} percent. The pairs contain every star "
            f"with two valid transits and have wide tails there ({pct(outliers[13.5], 1)} percent beyond "
            f"five errors at 13.5); the constant stars are a reference sample.",
        )
    )
    add(
        (
            "p",
            f"**The statistic of the validation paper.** Blomme et al. read an over-estimate of the errors "
            f"from statistic (b): {num(min(claim_z))} to {num(max(claim_z))} at G_RVS 7 to 10 for all their "
            f"stars, and {claim_best} at 8.25 to 10.5 for the best reference stars, for which they call the "
            f"over-estimate minor. For the constant stars of this study the same statistic, without the "
            f"correction for the number of transits, is {both(z_raw_best)} at G_RVS 8.5 to 10.5: the values "
            f"for the best reference stars are reproduced. With exact errors the statistic has an expected "
            f"value of {num(expectation)} at the median of {n_typical:.0f} transits and "
            f"{num(t1['small_sample']['10'])} at 10 transits, so most of the deficit from 1 is a property of "
            f"the statistic. After the correction {pct(1 - z_mid[1])} to {pct(1 - z_mid[0])} percent remain "
            f"at G_RVS 9 to 10.5, as in the pairs. The over-estimate is confirmed at that level and at "
            f"{pct(1 - pull_bright[1])} to {pct(1 - pull_bright[0])} percent at G_RVS 4 to 5; from 5.5 to 8.5 "
            f"the pairs give {both(pull_flat)}. The paper's lower curve for all stars is not reproduced: all "
            f"stars of this study, which include stars of variable velocity, give {both(z_raw_all)} at 7 to "
            f"10 without the correction. The selection behind that curve is not described in the text that "
            f"was read.",
        )
    )
    add(
        (
            "p",
            f"**By temperature.** At G_RVS 8.5 to 11, statistic (a) is {both(mid_pull)} for templates of 3700 "
            f"to 6500 K, {num(hot_bins[0]['pair_pull'])} at 7500 to 9000 K and "
            f"{num(hot_bins[-1]['pair_pull'])} above 12,000 K: the errors of hot stars are too small at every "
            f"magnitude (Fig. 4, right). Templates cooler than 3700 K brighter than G_RVS = 9 belong to "
            f"giants ({pct(cool_m['giant_fraction'])} percent of {count(cool_m['n'])} stars with log g below "
            f"3.5). For these templates statistic (a) is {num(float(cool_heat.min()))} to "
            f"{num(float(cool_heat.max()))} brighter than G_RVS = 10 and {num(float(heat[0, 5]))} at 10 to "
            f"11: on a baseline of two hours the errors are too large. Fainter than 11 the statistic "
            f"rises above 1. Over the whole mission the stars brighter than 9 scatter by "
            f"{num(cool_m['z_all'], 1)} times their errors, and their published unit-weight error has a "
            f"median of {num(cool_m['uwe_published'], 1)}; the documentation gives a value above 1.5 there. "
            f"The excess over the short baseline is variance on time scales longer than two hours. "
            f"Intrinsic variability of M giants and the non-physical variability that the papers report "
            f"for stars with molecular bands are both candidates, and this study does not separate them.",
        )
    )
    add(
        (
            "p",
            f"**Error model.** The documented model, error² = 0.02 + B(G) raw², with B a polynomial of "
            f"degree five in G_RVS, is recovered from the two published error columns to "
            f"{pct(_model_deviation(m1), 1)} percent from G_RVS 5 to 13. At G_RVS = 14 the data give B = "
            f"{num(get(faint_model, 'inflation'))}, the value of the polynomial at 13.5 "
            f"({num(get(at(m1, 13.5), 'inflation_model'))}), where the polynomial itself gives "
            f"{num(get(faint_model, 'inflation_model'))}: the scaling appears to be held constant beyond "
            f"13.5.",
        )
    )
    figure(
        "calibration",
        "Calibration of the published epoch errors. Left: statistic (a), and statistic (b) with and "
        "without the correction for the number of transits, against the two curves read from Fig. 16 "
        "of the validation paper (uncorrected). Right: statistic (a) by template temperature and "
        "magnitude; red cells have errors that are too small.",
    )

    # ------------------------------------------------------------------ agreement
    add(("h2", "Agreement of the two measurements", "agreement"))
    add(
        (
            "p",
            f"On {count(t2['agreement']['n_transits'])} transits of stars cooler than 6750 K the velocity of "
            f"this study minus the published one has a median of {both(offset_range)} km/s, a zero-point "
            f"difference discussed below, and a dispersion that is {both(norm_bright)} of the published "
            f"error at G_RVS 6.5 to 8.5 and {both(norm_faint)} fainter than 11.5 (Fig. 5). Two estimators "
            f"that share the photon noise of a spectrum are expected to agree to a fraction of the error; "
            f"the fraction measures how differently they weight the spectrum.",
        )
    )
    add(
        (
            "p",
            f"For constant cool stars the scatter of this study is {both(ratio)} times the scatter of the "
            f"published velocities on the same transits (median {num(ratio_median)}). The pipeline is "
            f"therefore slightly more precise than a single-template least-squares fit, and neither leaves "
            f"precision unused at the level of 10 percent. The formal errors of this study are too small "
            f"at the bright end: for {count(floor['n'])} constant stars brighter than G_RVS = 9 the ratio of "
            f"scatter to formal error is {num(floor.get('z_without', float('nan')))}, and it reaches 1 when "
            f"{num(floor.get('floor', float('nan')))} km/s is added in quadrature (the published errors of "
            f"the same transits give {num(floor.get('z_gaia', float('nan')))}). On {count(pairs_bright['n'])} "
            f"pairs of transits two hours apart at G_RVS 5 to 8 the formal errors of this study need "
            f"{num(pairs_bright.get('albireo_floor', float('nan')))} km/s, and the published errors of the "
            f"same pairs, with the constant of their model removed, need "
            f"{num(pairs_bright.get('gaia_floor', float('nan')))} km/s, where the model has "
            f"{num(floor['gaia_floor'], 3)}: the term changes between two transits of one night. It is "
            f"also shared by the two measurements. At G_RVS {shared['g_low']:g} to {shared['g_high']:g} the "
            f"residuals of a transit about the median of its star have a dispersion of "
            f"{num(shared['albireo'], 3)} km/s in this study and {num(shared['gaia'], 3)} in DR4, and "
            f"their difference one of {num(shared['difference'], 3)}, so that {num(shared['common'], 3)} "
            f"km/s is common to both, more than the photon noise of either (formal error "
            f"{num(shared['albireo_formal'], 3)} km/s in this study, raw error {num(shared['gaia_raw'], 3)} "
            f"in DR4). A term that two estimators share and that is independent "
            f"between transits is what an error of the wavelength zero point of a transit produces; "
            f"variability of the stars within two hours is not excluded by these tests.",
        )
    )
    if own.get("n", 0) >= 5:
        add(
            (
                "p",
                f"**Template from the star itself.** With the mean of the other transits as template, the "
                f"scatter of {count(own['n'])} bright constant stars (median signal-to-noise ratio "
                f"{num(own['snr'], 0)}) is {num(own['ratio'])} times the scatter with the synthetic template. "
                f"An empirical template built in this way does not improve on the synthetic one. The noise "
                f"of the template accounts for at most {pct((8.0 / 7.0) ** 0.5 - 1.0)} percent, the value for "
                f"a star with eight transits; the cause of the remainder was not isolated.",
            )
        )
    figure(
        "agreement",
        "This study minus DR4, transit by transit, for stars cooler than 6750 K. Left: median and "
        "central 68 percent of the difference, with the published error for scale. Right: dispersion "
        "of the difference in units of the published error.",
    )

    # ------------------------------------------------------------------ stellar class
    add(("h2", "Dependence on stellar class", "classes"))
    add(
        (
            "p",
            f"The velocity information of a spectrum depends on its lines. The product of the published "
            f"epoch error and the signal-to-noise ratio per sample, the error at unit signal, is "
            f"{num(quality['K giants'], 0)} km/s for K giants, {num(quality['FGK dwarfs'], 0)} for FGK dwarfs, "
            f"{num(quality['M dwarfs'], 0)} for M dwarfs, {num(quality['A stars'], 0)} for A stars and "
            f"{num(quality['B stars'], 0)} for B stars (Fig. 6). At equal signal a K giant is measured "
            f"{num(quality['A stars'] / quality['K giants'], 0)} times better than an A star. On the "
            f"colour-magnitude diagram (Fig. 7) the same quantity separates the upper main sequence from "
            f"everything else. The ratio of scatter to error is high on the upper main sequence, at the "
            f"tip of the giant branch and along the lower main sequence, where under-estimated errors (hot "
            f"stars), intrinsic variability and binaries all contribute. The difference between the two "
            f"measurements changes sign between cool giants and A stars.",
        )
    )
    rows = []
    for name in study.CLASS_ORDER:
        r = classes.get(name)
        if not r or r["n"] < 10:
            continue
        rows.append([name, count(r["n"]), num(get(r, "sigma_g")), num(get(r, "z_g")), num(get(r, "z_a")),
                     num(get(r, "scatter_ratio")), pm(r["d"], r["d_error"]),
                     pm(get(r, "gaia_reference"), get(r, "gaia_reference_error")) if has_reference(r) else "",
                     pm(get(r, "albireo_reference"), get(r, "albireo_reference_error")) if has_reference(r) else ""])  # fmt: skip
    add(
        (
            "table",
            [
                "class",
                "stars",
                "published error",
                "scatter / error, DR4",
                "scatter / error, albireo",
                "scatter albireo / DR4",
                "albireo − DR4",
                "DR4 − reference",
                "albireo − reference",
            ],
            rows,
            "Stars with re-measured spectra brighter than G_RVS = 11, by class from the template "
            "parameters (medians over stars; errors and velocity differences in km/s). The ratios of "
            "scatter to error include stars of variable velocity. Reference columns are filled where the "
            "class has at least 15 reference stars.",
        )
    )
    figure(
        "signal_to_noise",
        "Published epoch error against the signal-to-noise ratio of a transit, by class. B stars are "
        "drawn from a ratio of 10: below it their median error falls again, which indicates that only "
        "a subset keeps valid velocities.",
    )
    figure(
        "map",
        "Three quantities on the colour-magnitude diagram. Left: published error at unit "
        "signal-to-noise ratio. Middle: scatter of the epoch velocities over their error, all stars. "
        "Right: median difference between this study and DR4.",
    )

    # ------------------------------------------------------------------ zero point
    add(("h2", "Zero point", "zero-point"))
    gravity = reference["gravity"]
    giants = [r for r in gravity if r["high"] <= 3.0 and r["low"] >= 1.0]
    dwarfs = [r for r in gravity if r["low"] >= 3.8]
    odd = reference["bright_apogee"]
    standard_8 = at([r for r in reference["magnitude"] if r["set"] == "standard"], 8.0)
    add(
        (
            "p",
            f"**Against references.** The published source velocities minus the standards have a median of "
            f"{pm(reference['all_standard']['offset'], reference['all_standard']['offset_error'], 3)} km/s "
            f"({count(reference['all_standard']['n'])} stars) and minus APOGEE DR17 of "
            f"{pm(reference['all_apogee']['offset'], reference['all_apogee']['offset_error'], 3)} km/s "
            f"({count(reference['all_apogee']['n'])} stars brighter than G_RVS = 12.5). The validation paper "
            f"states an accuracy better than 0.05 km/s over most of the magnitude range, which these medians "
            f"support; both sets entered the calibration of DR4. The medians hide structure with the kind "
            f"of star (Fig. 8). By spectral type of the standards the offset is "
            f"{pm(types['A']['offset'], types['A']['offset_error'])} km/s for {types['A']['n']} A stars, "
            f"{signed(types['F']['offset'])} (F), {signed(types['G']['offset'])} (G), "
            f"{signed(types['K']['offset'])} (K) and {pm(types['M']['offset'], types['M']['offset_error'])} "
            f"(M). Against APOGEE the giants are at {signed(giants[-1]['offset'], 3)} km/s and the dwarfs at "
            f"{signed(dwarfs[0]['offset'], 3)}. The {odd['n']} APOGEE stars at G_RVS 7.75 to 8.25 (median "
            f"temperature {odd['teff']:.0f} K, log g {num(odd['logg'], 1)}) are at {signed(odd['offset'])} "
            f"km/s, where the standards of the same magnitude are at "
            f"{pm(get(standard_8, 'offset'), get(standard_8, 'offset_error'))}; this was not followed up.",
        )
    )
    add(
        (
            "p",
            f"**Metallicity.** The difference from APOGEE changes by "
            f"{pm(reference['metallicity_slope_all'], reference['metallicity_slope_all_error'])} km/s per dex "
            f"of [M/H]. [{PAPERS['F'][0]}]({PAPERS['F'][1]}) give 0.15 km/s per dex with the same sign. The "
            f"slope is {pm(reference['metallicity_slope_giants'], reference['metallicity_slope_giants_error'])} "
            f"for giants and "
            f"{pm(reference['metallicity_slope_dwarfs'], reference['metallicity_slope_dwarfs_error'])} for "
            f"dwarfs.",
        )
    )
    sets = {r["set"]: r for r in t2["references"]["sets"]}
    add(
        (
            "p",
            f"**Two measurements of the same spectra.** For the stars with spectra, this study minus DR4 is "
            f"{pm(classes['K giants']['d'], classes['K giants']['d_error'], 3)} km/s for K giants, "
            f"{pm(classes['G dwarfs']['d'], classes['G dwarfs']['d_error'], 3)} for G dwarfs and "
            f"{pm(classes['M dwarfs']['d'], classes['M dwarfs']['d_error'])} for M dwarfs (Fig. 9). Against "
            f"the references, this study is at {pm(sets['APOGEE giants']['albireo'], sets['APOGEE giants']['albireo_error'])} "
            f"km/s for APOGEE giants and {pm(sets['APOGEE dwarfs']['albireo'], sets['APOGEE dwarfs']['albireo_error'])} "
            f"for APOGEE dwarfs, where DR4 is at "
            f"{pm(sets['APOGEE giants']['gaia'], sets['APOGEE giants']['gaia_error'])} and "
            f"{pm(sets['APOGEE dwarfs']['gaia'], sets['APOGEE dwarfs']['gaia_error'])}. Neither the standards "
            f"nor, as far as the papers state, the published velocities are corrected for gravitational "
            f"redshift and convective shift, which differ by several tenths of a km/s between dwarfs and "
            f"giants; a velocity from synthetic templates differs from both scales by an amount that "
            f"depends on the class. The two sets of templates define zero points that differ by "
            f"{num(class_spread)} km/s between the classes of cool stars.",
        )
    )
    step = [
        method2.get(g)
        for g in (11.0, 11.5, 12.0)
        if method2.get(g) and good(method2[g].get("epoch_reference"))
    ]
    text = (
        f"**Source velocities fainter than G_RVS = 11.** Brighter than 11 the source velocity is the "
        f"median of the valid epoch velocities; the two are identical for {pct(identical, 1)} to "
        f"{pct(identical_high, 1)} percent of the stars, by magnitude. Fainter, it comes from the "
        f"combination of the correlation functions of the transits, and it is lower than the median of "
        f"the same star's epoch velocities by {num(-method2[11.0]['difference'], 3)} km/s at G_RVS = 11, "
        f"{num(-method2[12.0]['difference'], 3)} at 12, {num(-method2[13.0]['difference'])} at 13 and "
        f"{num(-method2[13.5]['difference'])} at 13.5 (Fig. 12, right)."
    )
    if step:
        epoch_side = ", ".join(signed(r["epoch_reference"], 3) for r in step)
        source_side = ", ".join(signed(r["source_reference"], 3) for r in step)
        magnitudes = ", ".join(format(r["grvs"], "g") for r in step)
        text += (
            f" Against APOGEE the medians of the epoch velocities are at {epoch_side} km/s at "
            f"G_RVS = {magnitudes} and the source velocities of the same stars at {source_side}, with "
            f"errors near {num(step[0]['source_reference_error'])} km/s. A median and a combination of "
            f"correlation functions need not agree where the distribution of the epoch velocities is "
            f"asymmetric, and the zero-point corrections of the pipeline were derived for epoch "
            f"velocities. Since APOGEE entered the calibration, the comparison does not settle which of "
            f"the two is offset in an absolute sense. The median of the epoch velocities of a faint star "
            f"does not reproduce its published source velocity to better than these amounts."
        )
    add(("p", text))
    figure(
        "accuracy",
        "Published source velocities against references. Left: median difference by magnitude for "
        "the two reference sets. Middle: against APOGEE metallicity, for giants and dwarfs. Right: by "
        "spectral type of the standards.",
    )
    figure(
        "zero_point",
        "Zero point by class for the stars with spectra brighter than G_RVS = 11: this study minus "
        "DR4, and each of the two minus the reference velocities where the class has them.",
    )

    # ------------------------------------------------------------------ hot stars
    add(("h2", "Hot stars", "hot-stars"))
    a_class = classes.get("A stars", {})
    c75, c65 = cluster[7500], cluster[6500]
    add(
        (
            "p",
            f"**Difference between the two measurements.** For templates of 7000 to 10,000 K the velocities "
            f"of this study are {num(-hot_high, 1)} to {num(-hot_low, 1)} km/s below the published ones "
            f"(Fig. 10, left). Hotter than 10,000 K the two agree: "
            + ", ".join(
                f"{pm(r['median'], r['error'])} km/s at {r['low']:,} to {r['high']:,} K"
                for r in hotter
            )
            + ". The difference grows with the rotational broadening fitted by this study: "
            + ", ".join(
                f"{pm(r['median'], r['error'])} km/s "
                + (
                    f"above {r['low']:g} km/s"
                    if not r["high"]
                    else f"from {r['low']:g} to {r['high']:g} km/s"
                    if r["low"] > 0
                    else f"for a broadening below {r['high']:g} km/s"
                )
                for r in rotation
            )
            + ".",
        )
    )
    add(
        (
            "p",
            f"**References.** {types['A']['n']} A-type standards place the published source velocities at "
            f"{pm(types['A']['offset'], types['A']['offset_error'])} km/s. For the "
            f"{a_class.get('n_reference', 0)} A-type reference stars with spectra this study is at "
            f"{pm(get(a_class, 'albireo_reference'), get(a_class, 'albireo_reference_error'))} km/s and DR4 "
            f"at {pm(get(a_class, 'gaia_reference'), get(a_class, 'gaia_reference_error'))}; their fitted "
            f"broadening has a median of {num(hot['a_reference']['vsini_median'], 0)} km/s and does not "
            f"exceed {num(hot['a_reference']['vsini_high'], 0)}, so they test slow rotators only. For "
            f"rapid rotators the members of {len(hot['clusters'])} open clusters "
            f"({', '.join(r['cluster'].replace('_', ' ') for r in hot['clusters'])}) are used: the velocity "
            f"of a hot member is compared with a plane fitted through the cool members of its cluster (4500 "
            f"to 6500 K), each measurement against its own cool members. At 7500 to 9000 K ({c75['n']} "
            f"members of {c75['n_clusters']} clusters, {pct(c75['largest_share'])} percent of them in "
            f"{c75['largest_cluster'].replace('_', ' ')}) the published velocities are at "
            f"{pm(c75['gaia'], c75['gaia_error_clustered'])} km/s and those of this study at "
            f"{pm(c75['albireo_own'], c75['albireo_own_error_clustered'])}, with errors from resampling "
            f"clusters and then members; without any one cluster this study stays between "
            f"{signed(c75['albireo_own_without_one'][0], 1)} and {signed(c75['albireo_own_without_one'][1], 1)} "
            f"km/s. At 6500 to 7500 K ({c65['n']} members) the two are at "
            f"{pm(c65['gaia'], c65['gaia_error_clustered'])} and "
            f"{pm(c65['albireo_own'], c65['albireo_own_error_clustered'])}.",
        )
    )
    add(
        (
            "p",
            f"**Reading.** The validation paper reads 0 to +1 km/s between 6000 and 10,000 K from its Fig. "
            f"8; the standards and the cluster members are consistent with it. For rapid rotators the "
            f"larger part of the difference is therefore probably a bias of this study "
            f"({num(abs(c75['albireo_own']) / c75['albireo_own_error_clustered'], 1)} standard errors from "
            f"zero at 7500 to 9000 K). Its cause was not tested. In an A star the Ca II lines sit in the wings of "
            f"Paschen lines, so that a fit of the whole window is sensitive to the temperature, gravity and "
            f"broadening of the template; this study fits the broadening, and the pipeline broadens hot "
            f"templates by a fixed 100 km/s. The published errors of A stars are too small by "
            f"{pct(a_bins[0]['pair_pull'] - 1)} to {pct(a_bins[-1]['pair_pull'] - 1)} percent (templates of "
            f"7500 to 12,000 K; see the calibration above). The zero point of an A-star velocity from the "
            f"RVS is uncertain at the level of 1 km/s, and a second analysis differs by "
            f"{num(-rotation[0]['median'], 1)} to {num(-rotation[-1]['median'], 1)} km/s depending on "
            f"rotation.",
        )
    )
    figure(
        "hot",
        "Hot stars. Left: this study minus DR4 against template temperature. Right: members of open "
        "clusters relative to the cool members of the same cluster, each measurement against its own "
        "cool members, with errors from resampling clusters; values read from Fig. 8 of the validation "
        "paper in grey.",
    )

    # ------------------------------------------------------------------ fields of view
    add(("h2", "Fields of view and focal plane", "fields-of-view"))
    system = t1["systematics"]["rows"]
    faint_rows = {
        r["row"]: r
        for r in system
        if (r["g_low"], r["g_high"]) == max((x["g_low"], x["g_high"]) for x in system)
    }
    add(
        (
            "p",
            f"The pipeline removes velocity offsets per field of view and CCD row with a polynomial in "
            f"magnitude, fitted to the differences between its velocities and literature velocities and "
            f"applied to the wavelengths. The documentation shows the offsets before correction, which "
            f"reach 1 to 2 km/s at G_RVS 13 to 14 and are largest in CCD row 7, and states that the "
            f"correction removes them in the median and not star by star. The difference between the two transits of a "
            f"pair, following minus preceding field, tests what remains without any reference. Its median "
            f"is within {num(fov_bright)} km/s from G_RVS 5 to 9 ({pm(*fov_median[9.0], 3)} at 9), "
            f"{pm(*fov_median[10.0], 3)} at 10, {pm(*fov_median[11.0], 3)} at 11, "
            f"{pm(*fov_median[12.0], 3)} at 12, {pm(*fov_median[13.0])} at 13 and {pm(*fov_median[13.5])} at "
            f"13.5 (Fig. 11). The weighted mean is smaller in size by {num(min(fov_gap))} to "
            f"{num(max(fov_gap))} km/s from 10 to 12.5. The residual grows across the focal plane: at "
            f"G_RVS 12 to 13 the median is {signed(faint_rows[4]['median'])} km/s in CCD row 4 and "
            f"{signed(faint_rows[7]['median'])} in row 7. At G_RVS = 12 it is small against the error of one "
            f"transit ({num(published[12.0], 1)} km/s) and "
            f"{pct(abs(fov_median[12.0][0]) / (published[12.0] / 30.0**0.5), 0)} percent of the error of a "
            f"mean of 30 transits; it matters for averages over many stars and wherever the two fields "
            f"are compared. The residuals after correction are not described in the papers.",
        )
    )
    middle = [paired[key] for key in ((8.0, 9.0), (9.0, 10.0), (10.0, 11.0)) if key in paired]
    faint_pairs = [paired[key] for key in ((11.0, 12.0), (12.0, 13.0)) if key in paired]
    if middle and len(faint_pairs) == 2:
        own = (min(r["albireo_median"] for r in middle), max(r["albireo_median"] for r in middle))
        theirs = max(abs(r["gaia_median"]) for r in middle)
        add(
            (
                "p",
                f"The velocities of this study differ between the fields by {both_signed(own)} km/s "
                f"(medians) at G_RVS 8 to 11, where the published ones differ by at most {num(theirs)}. A "
                f"possible cause, not tested, is the centre of the line-spread functions: the two differ in "
                f"shape, this study convolves its templates with them as published, with the maximum at "
                f"zero offset, and the pipeline fixes the zero point of each field and row on literature "
                f"velocities. On the same pairs, the difference of this study minus that of the published "
                f"velocities is "
                + ", ".join(pm(r["paired"], r["paired_error"], 3) for r in middle)
                + f" km/s in the three magnitude bins from 8 to 11, {pm(faint_pairs[0]['paired'], faint_pairs[0]['paired_error'])} "
                f"at 11 to 12 and {pm(faint_pairs[1]['paired'], faint_pairs[1]['paired_error'])} at 12 to 13. "
                f"The offset of this study relative to the published velocities is therefore not constant "
                f"with magnitude, and at 12 to 13 the two measurements show the same difference between "
                f"the fields. A residual that both estimators saw in the spectra would leave the paired "
                f"difference at its bright value; a residual of the published velocities alone would move "
                f"it by the full residual. The measured change lies between the two, and the correction of "
                f"the pipeline is derived with its own estimator and written into the wavelengths, so this "
                f"comparison does not determine where the faint-end residual arises.",
            )
        )
    figure(
        "field_of_view",
        f"Median velocity difference between the two fields of view for transits {interval} minutes "
        "apart. Left: against magnitude, for the published velocities and for this study. Right: by CCD "
        "row, in four magnitude ranges.",
    )

    # ------------------------------------------------------------------ faint end
    add(("h2", "Faint end", "faint-end"))
    rows = []
    for r in validity:
        rows.append([f"{r['g_low']:g} to {r['g_high']:g}", count(r["n"]), pct(r["valid_fraction"], 1),
                     pct(r["finite_fraction"], 1), pct(r["albireo_fraction"], 1),
                     pct(r["invalid_beyond_3"], 0) if good(r.get("invalid_beyond_3")) else "",
                     pct(r["valid_beyond_3"], 0) if good(r.get("valid_beyond_3")) else ""])  # fmt: skip
    worst = [r for r in validity if good(r.get("invalid_beyond_3"))]
    clean = [r for r in worst if r["g_high"] <= 13.5]
    last = validity[-1]
    add(
        (
            "p",
            f"**Validity.** The share of transits with a valid published velocity falls from "
            f"{pct(_valid(validity, 11.5), 1)} percent at G_RVS 11.5 to 12 to {pct(_valid(validity, 12.5), 0)} "
            f"percent at 12.5 to 13 and {pct(_valid(validity, 13.5), 0)} percent at 13.5 to 14 (table and "
            f"Fig. 12, left). The flag separates discrepant velocities: of the invalid transits that carry "
            f"a velocity, "
            f"{pct(min(r['invalid_beyond_3'] for r in worst), 0)} to "
            f"{pct(max(r['invalid_beyond_3'] for r in worst), 0)} percent lie more than three errors from the "
            f"star's median in this study, against {pct(min(r['valid_beyond_3'] for r in clean), 0)} to "
            f"{pct(max(r['valid_beyond_3'] for r in clean), 0)} percent of the valid ones brighter than "
            f"G_RVS = 13.5. In the last half magnitude, where {pct(last['valid_fraction'], 0)} percent of the "
            f"transits are valid, {pct(last.get('valid_beyond_3', float('nan')), 0)} percent of the valid "
            f"velocities are that far from the median. Stars of variable velocity are in both groups. "
            f"A fit of this study finds a minimum inside its "
            f"window for nearly every transit, which is not evidence of a correct velocity; the next "
            f"section tests those velocities against reference stars.",
        )
    )
    add(
        (
            "table",
            [
                "G_RVS",
                "transits",
                "valid (%)",
                "velocity published (%)",
                "albireo minimum (%)",
                "invalid, beyond 3σ (%)",
                "valid, beyond 3σ (%)",
            ],
            rows,
            "Transits with spectra of stars cooler than 6750 K. The last two columns give the share of "
            "published velocities more than three published errors from the median velocity of the star "
            "in this study.",
        )
    )
    faint = {r["grvs"]: r for r in t2["faint"]}
    add(
        (
            "p",
            f"**Outliers among valid velocities.** Pairs of valid transits that differ by more than five "
            f"times their combined error are {pct(outliers[10.0], 2)} percent at G_RVS = 10, "
            f"{pct(outliers[12.0], 1)} at 12, {pct(outliers[13.0], 1)} at 13 and {pct(outliers[13.5], 1)} at "
            f"13.5 (Fig. 12, middle). Blomme et al. give a contamination below 1 percent to G_RVS = 13.2 "
            f"after the outlier filter, with a different definition.",
        )
    )
    if faint.get(13.0) and faint.get(11.0):
        add(
            (
                "p",
                f"**Source velocities.** A velocity measured in this study on the mean of all spectra of a "
                f"star differs from the published source velocity by a dispersion of "
                f"{num(faint[11.0]['width'])} km/s at G_RVS = 11, {num(faint[12.0]['width'])} at 12 and "
                f"{num(faint[13.0]['width'], 1)} at 13, below the published error in every bin, with "
                f"{pct(faint[12.0]['beyond_10'], 1)} percent of the stars beyond 10 km/s at 12 and "
                f"{pct(faint[13.0]['beyond_10'], 1)} percent at 13.",
            )
        )
    figure(
        "faint",
        "The faint end. Left: share of transits with a valid published velocity, with any published "
        "velocity, and with a minimum in this study. Middle: pairs of valid transits that disagree by "
        "more than 5 and 10 published errors. Right: for source velocities from combined correlation "
        "functions, the source velocity minus the median of the star's epoch velocities, and each of "
        "the two minus APOGEE.",
    )

    # ------------------------------------------------------------------ flagged transits
    if faint_bins:
        add(("h2", "Flagged transits against reference velocities", "flagged-transits"))

        def relative(name: str, key: str = "relative") -> str:
            values = [b[name][key] for b in faint_bins]
            return listed(num(v, 2 if v < 1 else 1) for v in values)

        def shares(name: str, key: str, digits: int = 0) -> str:
            return listed(pct(b[name][key], digits) for b in faint_bins)

        def scales(name: str, key: str) -> str:
            return listed(num(b[name][key], 1 if key == "wide_scale" else 2) for b in faint_bins)

        n_reference = sum(b["stars"]["n"] for b in flag_bins)
        outlier = [b["outlier_share"] for b in faint_bins]
        missing = [b["no_velocity_share"] for b in faint_bins]
        unmatched = [b["unmatched_share"] for b in flag_bins]
        agree = [b["agree_10"] for b in faint_bins]
        giants = [b["giant_share"] for b in flag_bins]
        improved = {
            kind: [
                b[f"{name}_{kind}"]["improvement"]
                for b in faint_bins
                for name in ("gaia", "albireo")
            ]
            for kind in ("flagged", "valid")
        }
        wide_valid = [b["gaia_valid"]["wide"] for b in faint_bins]
        background_valid = [b["gaia_valid"]["background"] for b in faint_bins]
        deficit = [1.0 - b["albireo_flagged_same"]["relative"] / b["gaia_flagged"]["relative"]
                   for b in faint_bins]  # fmt: skip
        add(
            (
                "p",
                f"The validity flag removes most transits fainter than G_RVS = 13, and the previous section "
                f"could not say what the removed transits contain. For a star of constant velocity with a "
                f"ground-based reference, the velocity of a transit minus the reference is the error of that "
                f"transit, however it was measured. The test uses the {count(n_reference)} APOGEE stars of "
                f"the second test with G_RVS 12 to 14 and a template between 3700 and 6750 K, in four bins "
                f"of half a magnitude; {pct(min(giants))} to {pct(max(giants))} percent of them are giants. "
                f"Few transits are flagged in the brightest bin, which serves as a control, and the values "
                f"in the text are for the three fainter bins in order unless stated. The pipeline flags "
                f"{listed(pct(b['flagged_share']) for b in faint_bins)} percent of the transits of these "
                f"stars, against {listed(pct(b['flagged_share_sample']) for b in faint_bins)} percent for "
                f"all cool stars of the sample, and the median signal-to-noise ratio per sample of their "
                f"transits is {listed(num(b['snr']) for b in faint_bins)}, against "
                f"{listed(num(b['snr_sample']) for b in faint_bins)}. Of the flags, {pct(min(outlier))} to "
                f"{pct(max(outlier))} percent are raised by the outlier probability of the transit, and "
                f"{pct(min(missing))} to {pct(max(missing))} percent of the flagged transits have no "
                f"published velocity. Transits with a spectrum and no row in the published table, "
                f"{pct(min(unmatched), 1)} to {pct(max(unmatched), 1)} percent, are left out.",
            )
        )
        add(
            (
                "p",
                f"**Content of the flagged transits.** The residuals of the flagged transits peak at the "
                f"reference velocity, with wings that fall with distance from it out to the edge of the "
                f"window (Fig. 13, left). They were fitted with three components: a Gaussian core and a "
                f"wider Gaussian, each of a width proportional to the error of the transit, and a background "
                f"uniform over ±{flag_window:g} km/s, the search window of one transit in this study. The "
                f"wider Gaussian is required: without it twice the log-likelihood is lower by "
                f"{count(round(min(improved['flagged'])))} to {count(round(max(improved['flagged'])))} for "
                f"the flagged sets and by {count(round(min(improved['valid'])))} to "
                f"{count(round(max(improved['valid'])))} for the valid ones. For the velocities of this "
                f"study on the flagged transits the core holds {shares('albireo_flagged', 'core')} percent "
                f"at {scales('albireo_flagged', 'scale')} times the formal error, the wider component "
                f"{shares('albireo_flagged', 'wide')} percent at {scales('albireo_flagged', 'wide_scale')} "
                f"times the error, and the background {shares('albireo_flagged', 'background')} percent. "
                f"The published velocities of the flagged transits have the same structure: "
                f"{listed(pct(b['outside_share']) for b in faint_bins)} percent lie more than "
                f"{flag_window:g} km/s from the published source velocity, and the others divide into "
                f"{shares('gaia_flagged', 'core')} percent in the core, {shares('gaia_flagged', 'wide')} "
                f"percent in the wider component and {shares('gaia_flagged', 'background')} percent in the "
                f"background. The valid published velocities have the first two components as well, with "
                f"{pct(min(wide_valid))} to {pct(max(wide_valid))} percent in the wider one, and a "
                f"background of {pct(min(background_valid), 1)} to {pct(max(background_valid), 1)} percent. "
                f"Where both velocities of a flagged transit exist they agree within 10 km/s for "
                f"{pct(min(agree))} to {pct(max(agree))} percent of the transits. The fit does not separate "
                f"the core from the wider component sharply, and their shares are a description of the "
                f"distribution, not a count of measurements.",
            )
        )
        add(
            (
                "p",
                f"**Information.** A velocity that may be a measurement or a spurious minimum carries less "
                f"information than the measurement alone, because the two cannot be told apart with "
                f"certainty. The Fisher information on a constant velocity was computed for every transit "
                f"from the fitted components and summed over the transits of a bin. In units of the valid "
                f"published velocities of the bin, the flagged published velocities within the window hold "
                f"{relative('gaia_flagged')}, the velocities of this study on the same transits "
                f"{relative('albireo_flagged_same')}, and the velocities of this study on every flagged "
                f"transit {relative('albireo_flagged')} (table and Fig. 13, middle). A model without the "
                f"wider component gives {relative('gaia_flagged', 'relative_simple')} for the first, "
                f"{relative('albireo_flagged_same', 'relative_simple')} for the second and "
                f"{relative('albireo_flagged', 'relative_simple')} for the third. On the transits that "
                f"both measured, the velocities of this study hold {pct(min(deficit))} to "
                f"{pct(max(deficit))} percent less than the published ones. The third set is larger "
                f"because the search of this study is confined to {flag_window:g} km/s about the velocity "
                f"of the star's mean spectrum, which yields a velocity for the transits that have no "
                f"published velocity or one outside the window. That gain comes from the prior, not from a "
                f"more precise measurement.",
            )
        )
        rows = [
            [
                f"{b['g_low']:g}–{b['g_high']:g}",
                count(b["stars"]["n"]),
                pct(b["flagged_share"]),
                num(b["gaia_valid"]["equivalent_error"], 1),
                num(b["gaia_flagged"]["equivalent_error"], 1),
                *(
                    num(b[name]["relative"], 2 if b["gaia_flagged"]["relative"] < 1 else 1)
                    for name in ("gaia_flagged", "albireo_flagged_same", "albireo_flagged")
                ),
            ]
            for b in flag_bins
        ]
        add(
            (
                "table",
                [
                    "G_RVS",
                    "stars",
                    "flagged (%)",
                    "error, valid (km/s)",
                    "error, flagged (km/s)",
                    "DR4, flagged",
                    "albireo, same transits",
                    "albireo, all flagged",
                ],
                rows,
                "APOGEE stars of constant velocity. The error is the Gaussian error that carries the "
                "information of one published velocity, the inverse square root of that information. The "
                "last three columns give the information of the flagged transits in units of that of the "
                "valid published velocities of the bin, under the model of three components.",
            )
        )
        mid, last = faint_bins[-2]["stars"], faint_bins[-1]["stars"]
        combined = [b["stars"][f"{a}_all"][key] / b["stars"][c][key]
                    for b in faint_bins[-2:] for key in ("same", "width")
                    for a, c in (("albireo", "albireo_stack"), ("gaia", "gaia_source"))]  # fmt: skip
        added = [b["albireo_flagged"][key] / b["gaia_flagged"][key] - 1.0
                 for key in ("relative", "relative_simple") for b in faint_bins[-2:]]  # fmt: skip
        add(
            (
                "p",
                f"**One velocity per star.** At G_RVS 13 to 13.5, for the {count(mid['n_same'])} stars with "
                f"at least three velocities of every kind, the median of the valid published epoch "
                f"velocities scatters about APOGEE by {num(mid['gaia_valid']['same'])} km/s, the median of "
                f"all published epoch velocities within the window by {num(mid['gaia_all']['same'])} and "
                f"the median of all epoch velocities of this study by {num(mid['albireo_all']['same'])}. At "
                f"13.5 to 14 only {pct(last['with_valid'])} percent of the stars have three valid transits; "
                f"for those {count(last['n_same'])} stars the three values are "
                f"{num(last['gaia_valid']['same'], 1)}, {num(last['gaia_all']['same'], 1)} and "
                f"{num(last['albireo_all']['same'], 1)} km/s. For the same stars the published source "
                f"velocity, from the combined correlation functions of all transits, scatters by "
                f"{num(mid['gaia_source']['same'])} and {num(last['gaia_source']['same'])} km/s in the two "
                f"bins, and the velocity of this study on the mean spectrum by "
                f"{num(mid['albireo_stack']['same'])} and {num(last['albireo_stack']['same'])} (Fig. 13, "
                f"right). For all stars of the two bins the source velocity scatters by "
                f"{num(mid['gaia_source']['width'])} and {num(last['gaia_source']['width'])} km/s, the "
                f"velocity on the mean spectrum by {num(mid['albireo_stack']['width'])} and "
                f"{num(last['albireo_stack']['width'])}, the median of all published epoch velocities "
                f"within the window by {num(mid['gaia_all']['width'])} and "
                f"{num(last['gaia_all']['width'])}, and the median of all epoch velocities of this study by "
                f"{num(mid['albireo_all']['width'])} and {num(last['albireo_all']['width'])}. A velocity "
                f"measured once on the combined data is more precise than the median of the velocities of "
                f"single transits by a factor of {num(min(combined), 1)} to {num(max(combined), 1)}: at a "
                f"signal-to-noise ratio near one per sample the lowest minimum of a single transit is not "
                f"always at the velocity of the star.",
            )
        )
        add(
            (
                "p",
                f"**Selection by this study.** If the transits are ranked by the detection statistic of the "
                f"fit of this study and as many are kept as the flag keeps, the velocities of this study on "
                f"the kept transits are {listed(num(b['cut_width'], 1) for b in faint_bins)} km/s wide, "
                f"with {listed(pct(b['cut_beyond_30'], 1) for b in faint_bins)} percent beyond 30 km/s. On "
                f"the transits the flag keeps they are "
                f"{listed(num(b['albireo_valid']['width'], 1) for b in faint_bins)} km/s wide, with "
                f"{listed(pct(b['albireo_valid']['beyond_30'], 1) for b in faint_bins)} percent beyond 30 "
                f"km/s. The two selections are equivalent at G_RVS 12.5 to 13. Fainter, the flag of the "
                f"pipeline removes more of the distant values, and at 13.5 to 14 it gives the narrower "
                f"distribution.",
            )
        )
        add(
            (
                "p",
                f"**Reading.** On the flagged transits with a published velocity inside the window, the "
                f"second measurement holds no more information than the published velocity. The velocities "
                f"it supplies for the other flagged transits raise the information of the flagged transits, "
                f"over that of the published flagged velocities, by {pct(added[0])} and {pct(added[1])} "
                f"percent at G_RVS 13 to 13.5 and 13.5 to 14 ({pct(added[2])} and {pct(added[3])} percent "
                f"without the wider component). The published epoch table holds most of the information "
                f"that a selection by the flag leaves out. It is recovered by keeping the flagged "
                f"velocities within a window about the source velocity and fitting them with a model that "
                f"allows for wide and spurious values. For the mean velocity of a star neither set of epoch "
                f"velocities improves on the published source velocity.",
            )
        )
        figure(
            "flagged",
            "Transits flagged invalid, for APOGEE stars of constant velocity. Left: velocity of a transit "
            "minus the APOGEE velocity at G_RVS 13 to 13.5, for the valid and the flagged published "
            "velocities and for the velocities of this study on the flagged transits. Middle: information "
            "of the flagged transits in units of that of the valid published velocities, under the model "
            "of three components. Right: scatter about APOGEE of one velocity per star, from epoch "
            "velocities and from combined data, for the stars with at least three valid transits.",
        )

    # ------------------------------------------------------------------ orbits
    if orbit_bins and faint_bins:
        orbits = t2["orbits"]
        names = ("gaia_valid", "gaia_all", "albireo_epochs", "joint")
        mid, last, first = orbit_bins[13.0], orbit_bins[13.5], orbit_bins[12.0]

        def gain(methods: dict, key: str) -> float:
            return (
                min(methods[name][key] for name in ("gaia_all", "albireo_epochs"))
                / methods["joint"][key]
            )

        spread = [first[name]["k_error"] for name in names]
        star_gain = [b["stars"]["albireo_all"]["width"] / b["stars"]["albireo_stack"]["width"]
                     for b in faint_bins[-2:]]  # fmt: skip
        add(("h2", "Orbits at the faint end", "orbits"))
        add(
            (
                "p",
                f"A velocity measured on combined data is more precise than a combination of the velocities "
                f"of single transits. For a binary the mean spectrum cannot be formed, because the lines "
                f"move, but the transits can be combined through an orbit: the chi-square of each transit "
                f"against the template is evaluated on a grid of velocities, and the orbit is fitted by "
                f"minimising the sum of those curves at the velocities it predicts. This is a fit of the "
                f"orbit to the spectra themselves, with no velocity per transit. It was compared with three "
                f"fits to velocities on the reference stars of the last section. A circular orbit of known "
                f"period and phase, with the systemic velocity and the semi-amplitude K free, was fitted to "
                f"every star for {orbits['draws']} ephemerides, with periods between "
                f"{orbits['periods'][0]:g} and {orbits['periods'][1]:g} d drawn uniformly in the logarithm "
                f"and random phases. The stars are constant, so the fitted amplitude is the error of an "
                f"amplitude. Adding an orbit of amplitude K to the data moves each objective by K along the "
                f"amplitude, so the statistic that compares an injected orbit with a constant velocity "
                f"follows from the same fit. The data keep the noise of the real spectra; the template, the "
                f"centre of each search window and the validity flags are those of a constant star. The "
                f"fits to velocities use the three components of the last section, separately for valid and "
                f"flagged transits, and need at least {orbits['min_transits']} transits. An orbit counts as "
                f"detected where the statistic exceeds the value that {pct(orbits['false_alarm'])} percent "
                f"of the fits of the same kind exceed without an orbit.",
            )
        )
        add(
            (
                "p",
                f"**Error of the amplitude.** At G_RVS 13 to 13.5 the error of K is "
                f"{num(mid['gaia_valid']['k_error'], 1)} km/s from the valid published velocities, which "
                f"allow a fit for {pct(mid['gaia_valid']['share_fit'])} percent of the stars with a median "
                f"of {num(mid['gaia_valid']['transits'], 0)} transits, "
                f"{num(mid['gaia_all']['k_error'], 1)} from all published velocities within the window, "
                f"{num(mid['albireo_epochs']['k_error'], 1)} from the epoch velocities of this study and "
                f"{num(mid['joint']['k_error'], 1)} from the fit to the spectra, the last three for all "
                f"stars of the bin (table and Fig. 14, left). For the stars that the valid velocities "
                f"allow, the four errors are "
                f"{listed(num(mid[name]['k_error_shared'], 1) for name in names)} km/s. "
                f"At 13.5 to 14 the valid published velocities allow a fit for "
                f"{pct(last['gaia_valid']['share_fit'])} percent of the stars, with an error of "
                f"{num(last['gaia_valid']['k_error'], 1)} km/s where the other three give "
                f"{listed(num(last[name]['k_error_shared'], 1) for name in names[1:])} km/s for the same "
                f"stars. For all stars of the bin the three give "
                f"{num(last['gaia_all']['k_error'], 1)}, {num(last['albireo_epochs']['k_error'], 1)} and "
                f"{num(last['joint']['k_error'], 1)} km/s, with a fit for "
                f"{pct(last['gaia_all']['share_fit'])}, {pct(last['albireo_epochs']['share_fit'])} and "
                f"{pct(last['joint']['share_fit'])} percent. At 12 to 12.5, where few transits are flagged, "
                f"the four errors are {both((min(spread), max(spread)))} km/s.",
            )
        )
        rows = []
        for low, methods in sorted(orbit_bins.items()):
            cell = next(b for b in orbits["bins"] if b["g_low"] == low)
            row = [f"{cell['g_low']:g}–{cell['g_high']:g}", count(cell["n_stars"])]
            row += [num(methods[name].get("k_error", float("nan")), 1) for name in names]
            row += [half_amplitude(methods[name], orbits["amplitudes"]) for name in names]
            rows.append(row)
        add(
            (
                "table",
                [
                    "G_RVS",
                    "stars",
                    "error of K: DR4 valid",
                    "DR4 all",
                    "albireo epochs",
                    "spectra",
                    "half detected at K: DR4 valid",
                    "DR4 all",
                    "albireo epochs",
                    "spectra",
                ],
                rows,
                f"Circular orbit at a known ephemeris on APOGEE stars of constant velocity, in km/s. The "
                f"error of K is the dispersion of the fitted amplitude over the stars with a fit, which for "
                f"the valid published velocities are {pct(mid['gaia_valid']['share_fit'])} percent of the "
                f"stars at 13 to 13.5 and {pct(last['gaia_valid']['share_fit'])} percent at 13.5 to 14. The "
                f"last four columns give the amplitude at which half of all stars of the bin are detected; "
                f"a star without a fit counts as not detected.",
            )
        )
        add(
            (
                "p",
                f"**Detection.** Half of the orbits are detected at K = "
                f"{listed(num(mid[name]['k_half'], 0) for name in names)} km/s in the same order at G_RVS 13 "
                f"to 13.5, and at {listed(num(last[name]['k_half'], 0) for name in names[1:])} km/s for the "
                f"last three at 13.5 to 14 (Fig. 14, middle and right). With the valid published "
                f"velocities the share detected at 13.5 to 14 does not exceed "
                f"{pct(max(last['gaia_valid']['efficiency']))} percent at any amplitude, because most stars "
                f"have too few valid transits for a fit.",
            )
        )
        add(
            (
                "p",
                f"**Reading.** For all stars of a bin, the error of K from the fit to the spectra is smaller "
                f"than that of the better of the two fits to all epoch velocities by a factor of "
                f"{num(gain(mid, 'k_error'))} at G_RVS 13 to 13.5 and {num(gain(last, 'k_error'))} at "
                f"13.5 to 14. For the stars that the valid published velocities allow, "
                f"{count(mid['joint']['n_shared'])} and {count(last['joint']['n_shared'])} of them, the two "
                f"factors are {num(gain(mid, 'k_error_shared'))} and {num(gain(last, 'k_error_shared'))}, "
                f"and against the valid velocities themselves "
                f"{num(mid['gaia_valid']['k_error_shared'] / mid['joint']['k_error_shared'], 1)} and "
                f"{num(last['gaia_valid']['k_error_shared'] / last['joint']['k_error_shared'], 1)}. At "
                f"13.5 to 14 the gain over a fit to all epoch velocities therefore comes mostly from the "
                f"stars with fewer than {orbits['min_transits']} valid transits. At 12 to 12.5 the four fits "
                f"are equivalent. The components of the fits to "
                f"velocities were fitted to the residuals of the same stars against APOGEE, which favours "
                f"those fits. For the velocity of a star in the last section, the "
                f"mean spectrum is more precise than the median of the epoch velocities of this study by "
                f"{num(star_gain[0], 1)} and {num(star_gain[1], 1)} for all stars of the two bins, a "
                f"comparison that does not rest on the model of the residuals. The fits to velocities give "
                f"every transit of a class the same components. A model that sets them transit by transit "
                f"was not tried; it could come closer to the fit to the spectra, which weighs each transit "
                f"through the shape of its curve. No fit to a table of epoch velocities with a model of the "
                f"residuals by class reached the fit to the spectra, which needs the spectra and a "
                f"template. The test covers single-lined stars, circular orbits and a known ephemeris, with "
                f"an amplitude small against the {flag_window:g} km/s window. The validity flags, the "
                f"template, the rotational broadening and the centre of each search window are those of "
                f"constant stars. If the outlier probability that raises most flags responds to the spread "
                f"of the velocities of a source, an orbit moves transits from the valid to the flagged set "
                f"and the fits to the published velocities do worse than shown here; the fit to the spectra "
                f"uses no flag. A search in period, eccentric orbits and stars with two sets of lines were "
                f"not tested.",
            )
        )
        figure(
            "orbits",
            "An orbit at a known ephemeris, fitted to APOGEE stars of constant velocity in four ways. Left: "
            "error of the semi-amplitude for the stars with a fit; an open symbol marks a fit that fewer "
            "than half of the stars allow. Middle and right: share of all stars of the bin for which an "
            "orbit of the given semi-amplitude is detected, at G_RVS 13 to 13.5 and 13.5 to 14. The colours "
            "are those of the left panel.",
        )

    # ------------------------------------------------------------------ checks
    add(("h2", "Conventions and flags", "conventions"))
    doppler = counts["doppler"]
    items = []
    if doppler:
        d = doppler[0]
        items.append(
            f"**Doppler convention.** The papers do not state whether a velocity is cz or the "
            f"relativistic or logarithmic shift. For {d['n_sources']} stars with |v| of {d['low']:g} to "
            f"{d['high']:g} km/s the logarithmic velocity of this study differs from the published one by "
            f"{pm(d['logarithmic'], d['error'], 3)} km/s relative to stars at rest. A published cz predicts "
            f"{signed(d['expected'], 3)} km/s, a logarithmic or relativistic velocity predicts zero. DR4 "
            f"publishes cz. After conversion {pm(d['cz'], d['error'], 3)} km/s remains; stars of high "
            f"velocity are mostly metal-poor, and the difference between the two measurements varies by "
            f"more than this between classes of stars."
        )
    items.append(
        f"**Systematic correction.** The column `rv_systematic_corr` is already contained in the "
        f"wavelengths of the published spectra: the difference between the velocities of this study and "
        f"the published ones follows it with a slope of "
        f"{pm(counts['correction_slope'], counts['correction_slope_error'], 3)}, where a correction "
        f"applied to the published velocities alone would give a slope of magnitude 1. The small slope "
        f"that remains is significant and was not followed up."
    )
    deblended = counts["deblended"]
    if deblended:
        ratios = (
            min(r["error_ratio"] for r in deblended),
            max(r["error_ratio"] for r in deblended),
        )
        pulls_d = (
            min(r["gaia_pull_deblended"] for r in deblended),
            max(r["gaia_pull_deblended"] for r in deblended),
        )
        pulls_c = (
            min(r["gaia_pull_clean"] for r in deblended),
            max(r["gaia_pull_clean"] for r in deblended),
        )
        loss = [
            r["error_ratio"] * r["gaia_pull_deblended"] / r["gaia_pull_clean"] - 1.0
            for r in deblended
        ]
        items.append(
            f"**Deblended transits.** {pct(counts['deblended_fraction'], 1)} percent of the transits "
            f"used had a neighbouring spectrum removed. Their published errors are {both(ratios)} times "
            f"those of the clean transits of stars of the same magnitude, and their scatter in units of "
            f"the error is larger in every magnitude bin ({both(pulls_d)} against {both(pulls_c)}). The "
            f"product of the two gives a scatter larger by {pct(min(loss))} to {pct(max(loss))} percent, "
            f"as the paper states (20 to 30 percent)."
        )
    grid = counts.get("grid", [])
    if grid:
        items.append(
            f"**Grid of this study.** The fit of this study is exact between two integer shifts of a "
            f"template sampled every 2 km/s and has a kink at each integer shift, so that "
            f"{pct(grid[0]['share'], 0)} percent of the transits with a signal-to-noise ratio below 3 and "
            f"{pct(grid[-1]['share'], 1)} percent above 40 are returned exactly on a grid point. Such a "
            f"transit is displaced by less than 1 km/s, half the step of the grid, against a median error "
            f"of {num(grid[0]['error'], 1)} km/s in the first group. In units of the formal errors the "
            f"scatter of those transits is {num(grid[0]['pull_on'])} against {num(grid[0]['pull_off'])} for "
            f"the others below a signal-to-noise ratio of 3, and {num(grid[-1]['pull_on'])} against "
            f"{num(grid[-1]['pull_off'])} above 40."
        )
    add(("ul", items))

    # ------------------------------------------------------------------ claims
    add(("h2", "Statements of the DR4 papers against these measurements", "claims"))
    add(
        (
            "p",
            "Each row gives a statement, what this study measures, and a verdict. Values marked as read "
            "were taken from a figure, with an uncertainty of 5 to 10 percent on logarithmic axes.",
        )
    )
    apogee_mag = [r for r in reference["magnitude"] if r["set"] == "apogee" and r["n"] >= 200]
    faint_pull = [r["pull"] for r in apogee_mag if r["grvs"] >= 12.0]
    claims = [
        (
            "Epoch precision better than 1 km/s to G_RVS = 10 (Blomme et al., Sect. 6)",
            f"published error of constant stars {num(error_constant[10.0])} km/s, their scatter "
            f"{num(scatter[10.0])}; median published error of all stars {num(published[10.0])}",
            "confirmed",
        ),
        (
            "Precision curve, G_RVS 6 to 13.5 (read, Blomme et al., Fig. 15): "
            + ", ".join(f"{paper[g]:g}" for g in (6.0, 8.0, 10.0, 12.0, 13.5))
            + " km/s at 6, 8, 10, 12, 13.5",
            "published error of constant stars "
            + ", ".join(
                num(error_constant[g], 2 if g < 12 else 1) for g in (6.0, 8.0, 10.0, 12.0, 13.5)
            )
            + "; their scatter "
            + ", ".join(num(scatter[g], 2 if g < 12 else 1) for g in (6.0, 8.0, 10.0, 12.0, 13.5)),
            f"confirmed within {pct(paper_all)} percent",
        ),
        (
            "Floor of the epoch error 0.14 to 0.15 km/s at G_RVS 3 to 7 (Blomme et al.)",
            f"median published error {num(published[5.0], 3)} at 5 and {num(published[6.0], 3)} at 6; pairs "
            f"require {both(floors)} km/s at G_RVS 5 to 8",
            "confirmed",
        ),
        (
            "Epoch errors over-estimated at G_RVS 4 to 10; minor for the best reference stars, per-star "
            f"statistic {claim_best} at 8.25 to 10.5 (read, Blomme et al., Fig. 16)",
            f"same statistic {both(z_raw_best)} at 8.5 to 10.5; {num(expectation)} expected for exact "
            f"errors; after correction {both(z_mid)} and pairs {both(pull_mid)} at 9 to 10.5; pairs "
            f"{both(pull_bright)} at 4 to 5 and {both(pull_flat)} at 5.5 to 8.5",
            f"confirmed at {pct(1 - pull_mid[1])} to {pct(1 - pull_mid[0])} percent, smaller than read",
        ),
        (
            f"Same figure, all stars: {num(min(claim_z))} to {num(max(claim_z))} at G_RVS 7 to 10 (read)",
            f"all stars of this study {both(z_raw_all)} without correction",
            "not reproduced",
        ),
        (
            "At the faint end the errors do not increase fast enough (Lobel et al.)",
            f"too small by {pct(z_faint[13.0] - 1)} to {pct(pull[13.0] - 1)} percent at 13 and "
            f"{pct(z_faint[13.5] - 1)} to {pct(pull[13.5] - 1)} percent at 13.5, by statistic",
            "confirmed, quantified",
        ),
        (
            "Unit-weight error 0.9 to 0.95 at 4000 to 6800 K, G_RVS 8.5 to 11; above 1.25 for hot stars "
            "(read, documentation Fig. 6.27)",
            f"pairs: {both(mid_pull)} at 3700 to 6500 K; {num(hot_bins[0]['pair_pull'])} to "
            f"{num(hot_bins[-1]['pair_pull'])} above 7500 K",
            "confirmed",
        ),
        (
            "Unit-weight error above 1.5 below 3700 K at G_RVS < 9 (read, documentation Fig. 6.27)",
            f"mission-long scatter {num(cool_m['z_all'], 1)} times the error (median published unit-weight "
            f"error {num(cool_m['uwe_published'], 1)}); pairs two hours apart {num(cool_m['pair_pull'])}, "
            f"where the errors are too large",
            "confirmed",
        ),
        (
            "Deblended transits 20 to 30 percent less precise, accuracy unaffected (Blomme et al.)",
            (
                f"scatter larger by {pct(min(loss))} to {pct(max(loss))} percent (error ratio times "
                f"scatter over error)"
                if deblended
                else "not measured"
            ),
            "confirmed",
        ),
        (
            "Accuracy better than 0.05 km/s over most of the range (Blomme et al., Sect. 6)",
            f"{signed(reference['all_standard']['offset'], 3)} km/s against standards, "
            f"{signed(reference['all_apogee']['offset'], 3)} against APOGEE; offsets of "
            f"{signed(types['F']['offset'])} (F) to {signed(types['M']['offset'])} (M) by spectral type",
            "confirmed in the median",
        ),
        (
            "Offsets per field of view and CCD row removed in the median (documentation Sect. 6)",
            f"median of following minus preceding field within {num(fov_bright)} km/s from G_RVS 5 to 9; "
            f"{signed(fov_median[10.0][0], 3)} at 10, {signed(fov_median[11.0][0], 3)} at 11, "
            f"{signed(fov_median[13.0][0])} at 13",
            "confirmed to G_RVS 9 only",
        ),
        (
            "Gaia minus APOGEE rises by 0.15 km/s per dex of decreasing [M/H] (Fabricius et al.)",
            f"{num(-reference['metallicity_slope_all'])} ± {num(reference['metallicity_slope_all_error'])} km/s "
            f"per dex; {num(-reference['metallicity_slope_dwarfs'])} for dwarfs, "
            f"{num(-reference['metallicity_slope_giants'])} for giants",
            "confirmed in sign, smaller",
        ),
        (
            "Hot stars: source velocity 0 to +1 km/s from references at 6000 to 10,000 K (read, Blomme et "
            "al., Fig. 8)",
            f"{types['A']['n']} A-type standards {pm(types['A']['offset'], types['A']['offset_error'])} km/s; "
            f"cluster members {pm(cluster[6500]['gaia'], cluster[6500]['gaia_error_clustered'], 1)} at 6500 "
            f"to 7500 K, {pm(cluster[7500]['gaia'], cluster[7500]['gaia_error_clustered'], 1)} at 7500 to "
            f"9000 K",
            "consistent",
        ),
        (
            "Source velocity brighter than G_RVS = 11 is the median of the valid epoch velocities "
            "(Sartoretti et al.)",
            f"identical for {pct(identical, 1)} to {pct(identical_high, 1)} percent of the stars",
            "confirmed",
        ),
        (
            "Source errors: under-estimated by 1.6 in clusters, called inconclusive (Fabricius et al.)",
            f"scatter about standards (G_RVS {num(spull['g_low'], 1)} to {num(spull['g_high'], 1)}) "
            f"{num(spull['all'])} times the source error; {num(spull['types_removed'])} with the median of "
            f"each spectral type removed, {num(spull['fg'])} for F and G standards; about APOGEE "
            f"{num(min(faint_pull))} to {num(max(faint_pull))} fainter than 12"
            if faint_pull
            else "not measured",
            f"under-estimated by {pct(spull['fg'] - 1)} to {pct(spull['types_removed'] - 1)} percent for "
            f"bright standards",
        ),
        (
            "Contamination below 1 percent to G_RVS = 13.2 after the outlier filter (Blomme et al.)",
            f"pairs beyond five errors: {pct(outliers[12.0], 1)} percent at 12, {pct(outliers[13.0], 1)} at 13",
            "different definition",
        ),
    ]
    add(("claims", claims))

    # ------------------------------------------------------------------ limitations
    limit_faint = []
    if faint_bins:
        sets = ("gaia_flagged", "albireo_flagged_same", "albireo_flagged")
        change = max(abs(b[name]["relative_simple"] / b[name]["relative"] - 1.0)
                     for b in faint_bins for name in sets)  # fmt: skip
        limit_faint.append(
            f"The tests of the flagged transits and of orbits use APOGEE stars of constant velocity, about "
            f"half of them giants. The information of a set of velocities rests on a model of its residuals "
            f"with three components, fitted against the same references; without the wider component the "
            f"relative information of the flagged transits changes by up to {pct(change)} percent. The "
            f"search of this study is centred on the velocity of the star's mean spectrum, and the "
            f"published flagged velocities are kept within the same window about the source velocity. No "
            f"binary enters either test, and the orbit test takes the validity flags of the constant stars "
            f"as they are."
        )
    add(("h2", "Limitations", "limitations"))
    add(
        (
            "ul",
            [
                f"The published epoch velocities cover {pct(share, 1)} percent of DR4, in regions chosen by the "
                f"positions of reference stars and not by any property of a velocity. Rare populations are "
                f"thinly sampled.",
                "A star enters the first test with at least five valid transits. Fainter than G_RVS = 13 most "
                "transits are invalid, and the statistics describe the transits that pass the filter.",
                f"Epoch spectra were available for {count(counts['n_with_spectra'])} of the "
                f"{count(counts['n_sample'])} selected stars; stars with orbital solutions are nearly absent from "
                f"the second test.",
                "The second measurement shares the spectra with the pipeline. It cannot detect an error of the "
                "wavelength scale or of the line-spread function that is common to a transit.",
                f"The zero point of this study depends on its templates: relative to DR4 it runs from "
                f"{class_range} over the classes of cool stars and reaches "
                f"{num(-rotation[-1]['median'], 1)} km/s for rapidly rotating A stars. Its velocities differ "
                f"between the two fields of view by {num(-paired[(9.0, 10.0)]['paired'])} km/s more than the "
                f"published ones at G_RVS 8 to 11, and its formal errors lack a floor.",
                "Statistic (a) tests the part of an error that is independent between two transits; an "
                "error common to both cancels in their difference.",
                "Stars of constant velocity are defined by ground-based surveys. A star that is constant in "
                "three APOGEE visits can vary over the years of the mission; statistic (a) does not depend "
                "on the selection, statistic (b) does. The error scaling of DR4 was calibrated on APOGEE DR17, "
                "so statistic (b) on APOGEE stars is not an independent test, and the zero point against "
                "APOGEE and the standards is partly built in.",
                f"The cluster test of hot stars rests on {cluster[7500]['n']} members of "
                f"{cluster[7500]['n_clusters']} clusters at 7500 to 9000 K, "
                f"{pct(cluster[7500]['largest_share'])} percent of them in one cluster. No B star enters it.",
                "Values of the papers read from figures carry the reading error; the reference sample of the "
                "validation figures is described in a technical note that was not available.",
                *limit_faint,
            ],
        )
    )

    # ------------------------------------------------------------------ reproduction
    add(("h2", "Reproduction", "reproduction"))
    add(
        (
            "p",
            "All data are public and are read anonymously from the DR4 bulk repository. The reference "
            "catalogues are placed in the work folder first. The bulk reader needs `pyarrow`; the other "
            "scripts need albireo only.",
        )
    )
    add(
        (
            "code",
            "python scripts/gaia_dr4_rv_quality_bulk.py plan\n"
            "python scripts/gaia_dr4_rv_quality_bulk.py catalogue\n"
            "python scripts/gaia_dr4_rv_quality_bulk.py select\n"
            "python scripts/gaia_dr4_rv_quality_bulk.py spectra\n"
            "python scripts/gaia_dr4_rv_quality_bulk.py epochs\n"
            "python scripts/gaia_dr4_rv_quality.py templates .cache/gaia_dr4_rv_quality/sample.csv\n"
            "python scripts/gaia_dr4_rv_quality.py measure .cache/gaia_dr4_rv_quality/sample.csv --jobs 8\n"
            "python scripts/gaia_dr4_rv_quality.py collect .cache/gaia_dr4_rv_quality/sample.csv\n"
            "python scripts/gaia_dr4_rv_quality.py curves .cache/gaia_dr4_rv_quality/sample.csv\n"
            "python scripts/gaia_dr4_rv_quality_report.py reduce\n"
            "python scripts/gaia_dr4_rv_quality_report.py analyse\n"
            "python scripts/gaia_dr4_rv_quality_figures.py\n"
            "python scripts/gaia_dr4_rv_quality_write.py",
        )
    )
    return blocks


def half_amplitude(method: dict, amplitudes: list[float]) -> str:
    """The amplitude detected for half of the stars, or the bound the tested range gives."""
    efficiency = method.get("efficiency")
    if not efficiency or max(efficiency) < 0.5:
        return f">{amplitudes[-1]:g}"
    if efficiency[0] >= 0.5:
        return f"<{amplitudes[0]:g}"
    return num(method["k_half"], 0)


def has_reference(row: dict) -> bool:
    return good(row.get("gaia_reference")) and (row.get("n_reference") or 0) >= 15


def _valid(validity: list[dict], g_low: float) -> float:
    for row in validity:
        if abs(row["g_low"] - g_low) < 1e-6:
            return row["valid_fraction"]
    return float("nan")


def _model_deviation(rows: list[dict]) -> float:
    values = [abs(r["inflation"] / r["inflation_model"] - 1.0) for r in rows
              if 5.0 <= r["grvs"] <= 13.0 and good(r.get("inflation")) and good(r.get("inflation_model"))]  # fmt: skip
    return max(values) if values else float("nan")


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def wrap(text: str, indent: str = "", first: str | None = None) -> str:
    return textwrap.fill(text, width=92, initial_indent=indent if first is None else first,
                         subsequent_indent=indent, break_long_words=False, break_on_hyphens=False)  # fmt: skip


def figure_file(name: str, mode: str) -> str:
    return f"fig{FIGURE_ORDER.index(name) + 1:02d}-{name.replace('_', '-')}-{mode}.png"


def markdown(blocks: list[tuple]) -> str:
    out: list[str] = []
    folder = "gaia-dr4-rv-quality/figures"
    for block in blocks:
        kind = block[0]
        if kind == "title":
            out.append(f"# {block[1]}")
        elif kind == "h2":
            out.append(f"## {block[1]}")
        elif kind == "p":
            out.append(wrap(block[1]))
        elif kind == "ol":
            out.append("\n".join(wrap(item, "   ", f"{k}. ") for k, item in enumerate(block[1], 1)))
        elif kind == "ul":
            out.append("\n".join(wrap(item, "  ", "- ") for item in block[1]))
        elif kind == "code":
            out.append("```bash\n" + block[1] + "\n```")
        elif kind == "figure":
            index = FIGURE_ORDER.index(block[1]) + 1
            lines = [f"[![Figure {index}]({folder}/{figure_file(block[1], mode)}#only-{mode})]"
                     f"({folder}/{figure_file(block[1], mode)})" for mode in ("light", "dark")]  # fmt: skip
            out.append("\n".join(lines) + "\n\n" + wrap(f"*Figure {index}. {block[2]}*"))
        elif kind == "table":
            head, rows, caption = block[1], block[2], block[3]
            lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
            lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
            out.append("\n".join(lines) + "\n\n" + wrap(f"*{caption}*"))
        elif kind == "claims":
            lines = ["| statement | this study | verdict |", "|---|---|---|"]
            lines += [f"| {a} | {b} | {c} |" for a, b, c in block[1]]
            out.append("\n".join(lines))
    return "\n\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Web page
# ---------------------------------------------------------------------------

_INLINE = (
    (re.compile(r"\*\*(.+?)\*\*"), r"<strong>\1</strong>"),
    (re.compile(r"`(.+?)`"), r"<code>\1</code>"),
    (re.compile(r"\[(.+?)\]\((https?://[^)]+)\)"), r'<a href="\2">\1</a>'),
    (re.compile(r"\bG_RVS\b"), r"<i>G</i><sub>RVS</sub>"),
    (
        re.compile(r"\berror² = 0.02 \+ B\(G\) raw²"),
        r"error<sup>2</sup> = 0.02 + <i>B</i>(<i>G</i>) raw<sup>2</sup>",
    ),
)

VERDICT_STATE = (("not reproduced", "bad"), ("different definition", "none"), ("only", "warn"),
                 ("smaller", "warn"), ("under-estimated", "warn"),
                 ("confirmed", "good"), ("consistent", "good"))  # fmt: skip
VERDICT_MARK = {"good": "✓", "warn": "≈", "bad": "✕", "none": "–"}


def inline(text: str) -> str:
    text = html.escape(text, quote=False)
    for pattern, replacement in _INLINE:
        text = pattern.sub(replacement, text)
    return text


def page(blocks: list[tuple], numbers: dict, template: str) -> str:
    """The web page: the same blocks inside the page template."""
    body: list[str] = []
    contents: list[tuple[str, str]] = []
    title, lede = "", ""
    open_section = False
    for block in blocks:
        kind = block[0]
        if kind == "title":
            title = block[1]
        elif kind == "p" and not lede:
            lede = inline(block[1])
        elif kind == "h2":
            if open_section:
                body.append("</section>")
            body.append(f'<section id="{block[2]}"><h2>{inline(block[1])}</h2>')
            contents.append((block[2], block[1]))
            open_section = True
        elif kind == "p":
            body.append(f"<p>{inline(block[1])}</p>")
        elif kind == "ol":
            items = "".join(f"<li>{inline(item)}</li>" for item in block[1])
            body.append(f'<ol class="findings">{items}</ol>')
        elif kind == "ul":
            items = "".join(f"<li>{inline(item)}</li>" for item in block[1])
            body.append(f"<ul>{items}</ul>")
        elif kind == "code":
            body.append(f"<pre><code>{html.escape(block[1])}</code></pre>")
        elif kind == "figure":
            index = FIGURE_ORDER.index(block[1]) + 1
            images = "".join(
                f'<img class="{mode}" src="figures/{figure_file(block[1], mode)}" alt="Figure {index}: '
                f'{html.escape(block[2], quote=True)}" loading="lazy">' for mode in ("light", "dark"))  # fmt: skip
            body.append(f'<figure class="fig" id="figure-{index}"><button type="button" class="zoom" '
                        f'aria-label="Enlarge figure {index}">{images}</button><figcaption><b>Figure '
                        f"{index}.</b> {inline(block[2])}</figcaption></figure>")  # fmt: skip
        elif kind == "table":
            head = "".join(f"<th>{inline(cell)}</th>" for cell in block[1])
            rows = "".join(
                "<tr>" + "".join(f"<td>{inline(str(cell))}</td>" for cell in row) + "</tr>"
                for row in block[2]
            )
            body.append(f'<div class="table"><table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>'
                        f"</div><p class=\"caption\">{inline(block[3])}</p>")  # fmt: skip
        elif kind == "claims":
            rows = []
            for statement, measured, verdict in block[1]:
                state = next((s for key, s in VERDICT_STATE if key in verdict), "none")
                rows.append(f"<tr><td>{inline(statement)}</td><td>{inline(measured)}</td><td><span class=\"pill "
                            f'{state}"><span aria-hidden="true">{VERDICT_MARK[state]}</span> {inline(verdict)}'
                            f"</span></td></tr>")  # fmt: skip
            body.append('<div class="table claims"><table><thead><tr><th>Statement</th><th>This study</th>'
                        f"<th>Verdict</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>")  # fmt: skip
    if open_section:
        body.append("</section>")
    t1, counts = numbers["tier1"], numbers["tier2"]["counts"]
    stats = (
        (f"{t1['n_transits'] / 1e6:.1f} million", "published epoch velocities analysed"),
        (f"{t1['n_sources'] / 1e6:.2f} million", "stars with five or more valid transits"),
        (count(counts["n_measured"]), "stars measured again from their spectra"),
        (count(counts["n_transits_ok"]), "epoch spectra fitted"),
    )
    tiles = "".join(f"<div><dt>{label}</dt><dd>{value}</dd></div>" for value, label in stats)
    nav = "".join(
        f'<li><a href="#{anchor}">{html.escape(text)}</a></li>' for anchor, text in contents
    )
    filled = template
    for key, value in (("TITLE", html.escape(title)), ("LEDE", lede), ("STATS", tiles), ("NAV", nav),
                       ("BODY", "\n".join(body)), ("PROVENANCE", html.escape(provenance()))):  # fmt: skip
        filled = filled.replace("{{" + key + "}}", value)
    return filled


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", default="results")
    parser.add_argument("--figures", default=str(FIGURES))
    parser.add_argument("--page", default=str(PAGE))
    parser.add_argument(
        "--web", default=None, help="folder of the web page (default <work>/<results>/web)"
    )
    args = parser.parse_args(argv)
    numbers = json.loads((WORK / args.results / "numbers.json").read_text(encoding="utf-8"))
    blocks = content(numbers)
    Path(args.page).write_text(markdown(blocks), encoding="utf-8", newline="\n")
    print(f"wrote {args.page}")
    web = Path(args.web) if args.web else WORK / args.results / "web"
    (web / "figures").mkdir(parents=True, exist_ok=True)
    template = (Path(__file__).resolve().parent / "gaia_dr4_rv_quality_page.html").read_text(
        encoding="utf-8"
    )
    (web / "index.html").write_text(page(blocks, numbers, template), encoding="utf-8", newline="\n")
    for name in FIGURE_ORDER:
        for mode in ("light", "dark"):
            source = Path(args.figures) / figure_file(name, mode)
            if source.is_file():
                shutil.copyfile(source, web / "figures" / source.name)
    print(f"wrote {web / 'index.html'}")


if __name__ == "__main__":
    main()
