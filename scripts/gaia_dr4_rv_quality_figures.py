"""Figures of the Gaia DR4 radial-velocity quality study.

Every figure is drawn from ``<work>/results/numbers.json`` and the result tables written by
``gaia_dr4_rv_quality_report.py analyse``, once on a light and once on a dark surface.

Usage::

    python scripts/gaia_dr4_rv_quality_figures.py [--only NAME ...] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gaia_dr4_rv_quality_report as study
from gaia_dr4_rv_quality_write import FIGURE_ORDER, figure_file

REPO = study.REPO
WORK = study.WORK
FIGURES = REPO / "docs" / "reports" / "gaia-dr4-rv-quality" / "figures"

# The categorical order is fixed: a series keeps its colour in every figure. The values
# were checked for colour-vision separation on both surfaces before use.
THEMES = {
    "light": {
        "surface": "#ffffff",
        "ink": "#191919",
        "muted": "#666666",
        "grid": "#ebebeb",
        "neutral": "#8f8f8f",
        "band": "#f3f3f3",
        "blue": "#257de0",
        "orange": "#f47230",
        "aqua": "#00b894",
        "yellow": "#f2a600",
        "magenta": "#ee7fac",
        "sequential": ("#e4f0fe", "#9cc7f7", "#257de0", "#0e3d7e"),
        "diverging": ("#1b5fb0", "#257de0", "#efefef", "#ec4647", "#b22a2b"),
    },
    "dark": {
        "surface": "#191919",
        "ink": "#efefef",
        "muted": "#9c9c9c",
        "grid": "#2e2e2e",
        "neutral": "#7d7d7d",
        "band": "#232323",
        "blue": "#338ced",
        "orange": "#e76624",
        "aqua": "#00a888",
        "yellow": "#d28e05",
        "magenta": "#e24d8b",
        "sequential": ("#16335a", "#1f5fb0", "#338ced", "#cce3fd"),
        "diverging": ("#7db7f7", "#338ced", "#383838", "#eb6263", "#f5a3a3"),
    },
}


def style(theme: dict) -> dict:
    return {
        "figure.facecolor": theme["surface"],
        "axes.facecolor": theme["surface"],
        "savefig.facecolor": theme["surface"],
        "axes.edgecolor": theme["grid"],
        "axes.labelcolor": theme["muted"],
        "axes.titlecolor": theme["ink"],
        "text.color": theme["ink"],
        "xtick.color": theme["muted"],
        "ytick.color": theme["muted"],
        "xtick.labelcolor": theme["muted"],
        "ytick.labelcolor": theme["muted"],
        "grid.color": theme["grid"],
        "axes.grid": True,
        "grid.linewidth": 0.7,
        "grid.linestyle": "-",
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 21,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.minor.size": 0,
        "ytick.minor.size": 0,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "font.size": 9.5,
        "font.family": ["Segoe UI", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "lines.linewidth": 1.7,
        "lines.markersize": 5.2,
        "lines.markeredgewidth": 1.1,
        "axes.axisbelow": True,
        "figure.dpi": 100,
        "savefig.dpi": 220,
    }


def marker(theme: dict, colour: str, **extra) -> dict:
    """A filled marker with a ring of the surface colour, so overlapping marks separate."""
    return {"marker": "o", "color": colour, "markeredgecolor": theme["surface"], **extra}


def hollow(theme: dict, **extra) -> dict:
    """A reference value read from a paper: an open neutral square, never a series colour."""
    return {
        "marker": "s",
        "linestyle": "none",
        "markerfacecolor": theme["surface"],
        "markeredgecolor": theme["neutral"],
        "markeredgewidth": 1.3,
        "markersize": 5.0,
        "color": theme["neutral"],
        **extra,
    }


def colormap(theme: dict, kind: str):
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(f"study_{kind}", list(theme[kind]))


def note(ax, text: str, theme: dict, *, x=0.0, y=-0.2, size=8.0) -> None:
    ax.text(
        x, y, text, transform=ax.transAxes, ha="left", va="top", fontsize=size, color=theme["muted"]
    )


def subtitle(ax, text: str, theme: dict) -> None:
    label = ax.text(
        0.0,
        1.02,
        text,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.5,
        color=theme["muted"],
    )
    label.set_in_layout(False)  # a long second line must not widen the panel


def titled(ax, title: str, sub: str, theme: dict) -> None:
    ax.set_title(title)
    subtitle(ax, sub, theme)


def magnitude_axis(ax, low=4.0, high=14.0) -> None:
    ax.set_xlim(low - 0.3, high + 0.3)
    ax.set_xticks(np.arange(np.ceil(low), high + 0.1, 1.0))
    ax.set_xlabel(r"$G_{\rm RVS}$ (mag)")


def log_ticks(ax, values, axis="y") -> None:
    from matplotlib.ticker import FixedLocator, NullLocator

    target = ax.yaxis if axis == "y" else ax.xaxis
    target.set_major_locator(FixedLocator(values))
    target.set_minor_locator(NullLocator())
    labels = [f"{v:g}" for v in values]
    (ax.set_yticklabels if axis == "y" else ax.set_xticklabels)(labels)


def column(rows: list[dict], name: str) -> np.ndarray:
    return np.array(
        [row.get(name, np.nan) if row.get(name) is not None else np.nan for row in rows],
        dtype=float,
    )


# ---------------------------------------------------------------------------
# Figures from the published epoch velocities
# ---------------------------------------------------------------------------


def figure_calibration(numbers: dict, theme: dict):
    """Error calibration of the published epoch velocities: by magnitude and by temperature."""
    import matplotlib.pyplot as plt

    rows = numbers["tier1"]["magnitude"]
    g = column(rows, "grvs")
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(10.6, 4.5), gridspec_kw={"width_ratios": [1.12, 1.0]}
    )
    left.axhline(1.0, color=theme["neutral"], linewidth=1.0, zorder=1)
    left.axhspan(0.95, 1.05, color=theme["band"], zorder=0)
    keep = g <= 13.5
    left.plot(
        g[keep],
        column(rows, "pair_pull")[keep],
        label="Pairs of transits 107 min apart",
        **marker(theme, theme["blue"]),
    )
    constant = column(rows, "z_constant")
    usable = keep & np.isfinite(constant) & (column(rows, "n_constant") >= 20)
    left.errorbar(
        g[usable],
        constant[usable],
        yerr=column(rows, "z_constant_error")[usable],
        label="Constant reference stars, all transits",
        elinewidth=1.0,
        capsize=0,
        **marker(theme, theme["orange"]),
    )
    left.plot(
        g[usable],
        column(rows, "z_constant_raw")[usable],
        color=theme["orange"],
        linewidth=1.2,
        linestyle=(0, (4, 2)),
        label="Same, not corrected for the number of transits",
    )
    best = study.CLAIM_Z_BEST
    for k, ((g0, g1), (low, high)) in enumerate(best.items()):
        left.fill_between(
            [g0, g1],
            min(low, high - 0.012),
            max(high, low + 0.012),
            color=theme["neutral"],
            alpha=0.45,
            linewidth=0,
            label="Validation paper, Fig. 16: best reference stars (as read)" if k == 0 else None,
        )
    claim = study.CLAIM_Z_ALL
    left.plot(
        list(claim),
        list(claim.values()),
        label="Validation paper, Fig. 16: all stars (as read)",
        **hollow(theme),
    )
    left.set_ylim(0.5, 1.72)
    magnitude_axis(left, 4.0, 13.5)
    left.set_ylabel("Observed scatter / published error")
    core = column(rows, "pair_pull")[(g >= 5.0) & (g <= 12.5)]
    left.set_title(
        f"Published epoch errors are right to {100 * np.max(np.abs(core - 1)):.0f}% "
        "from $G_{\\rm RVS}$ 5 to 12.5"
    )
    subtitle(left, "Above 1 the errors are too small; the band marks ±5%", theme)
    handles, labels = left.get_legend_handles_labels()
    order = sorted(
        range(len(labels)),
        key=lambda i: (
            "Validation" in labels[i],
            not labels[i].startswith(("Pairs", "Constant")),
            labels[i].startswith("Constant"),
        ),
    )
    left.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="upper left",
        bbox_to_anchor=(0.0, 0.99),
        fontsize=7.9,
        labelspacing=0.35,
    )
    pull = dict(zip(g.tolist(), column(rows, "pair_pull").tolist(), strict=True))
    left.text(
        12.85,
        1.34,
        f"pairs: errors too small\nby {100 * (pull[13.0] - 1):.0f}% at 13 mag,\n"
        f"{100 * (pull[13.5] - 1):.0f}% at 13.5 mag",
        fontsize=8.0,
        color=theme["muted"],
        ha="right",
        va="center",
        linespacing=1.3,
    )

    table = numbers["tier1"]["temperature"]
    pull = np.array(table["pair_pull"], dtype=float)
    teff, mags = table["teff_edges"], table["mag_edges"]
    from matplotlib.colors import TwoSlopeNorm

    image = right.imshow(
        pull,
        origin="lower",
        aspect="auto",
        cmap=colormap(theme, "diverging"),
        norm=TwoSlopeNorm(vcenter=1.0, vmin=0.6, vmax=1.4),
        extent=(0, pull.shape[1], 0, pull.shape[0]),
    )
    right.grid(False)
    for i in range(pull.shape[0]):
        for j in range(pull.shape[1]):
            if np.isfinite(pull[i, j]):
                strong = abs(pull[i, j] - 1.0) > 0.28
                colour = "#ffffff" if strong and theme["surface"] == "#ffffff" else theme["ink"]
                if strong and theme["surface"] != "#ffffff":
                    colour = "#191919"
                right.text(
                    j + 0.5,
                    i + 0.5,
                    f"{pull[i, j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7.8,
                    color=colour,
                )
    # a gap of the surface colour between the cells
    for k in range(1, pull.shape[1]):
        right.axvline(k, color=theme["surface"], linewidth=1.6)
    for k in range(1, pull.shape[0]):
        right.axhline(k, color=theme["surface"], linewidth=1.6)
    right.set_xticks(np.arange(pull.shape[1] + 1), [f"{m:g}" for m in mags])
    right.set_yticks(np.arange(pull.shape[0] + 1), [f"{t / 1000:g}" for t in teff])
    right.set_xlabel(r"$G_{\rm RVS}$ (mag)")
    right.set_ylabel("Template temperature (1000 K)")
    right.set_title("Hot stars have errors too small at every magnitude")
    subtitle(right, "Scatter of transit pairs / published error, by template temperature", theme)
    for spine in right.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(image, ax=right, fraction=0.045, pad=0.03, ticks=[0.6, 0.8, 1.0, 1.2, 1.4])
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=8, length=0)
    fig.tight_layout(w_pad=2.5)
    return fig


def figure_field_of_view(numbers: dict, theme: dict):
    """The mean difference between the two fields of view of one satellite spin."""
    import matplotlib.pyplot as plt

    rows = numbers["tier1"]["magnitude"]
    g = column(rows, "grvs")
    keep = (g >= 6.0) & (g <= 13.5)
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(10.6, 4.2), gridspec_kw={"width_ratios": [1.25, 1.0]}
    )
    left.axhline(0.0, color=theme["neutral"], linewidth=1.0)
    left.errorbar(
        g[keep],
        column(rows, "fov_median")[keep],
        yerr=column(rows, "fov_median_error")[keep],
        elinewidth=1.0,
        capsize=0,
        label="Published epoch velocities, all pairs",
        **marker(theme, theme["blue"]),
    )
    tier2 = numbers.get("tier2", {}).get("field_of_view")
    if tier2:
        t = [r for r in tier2["magnitude"] if r["albireo_median_error"] < 0.15]
        centre = np.array([0.5 * (r["g_low"] + r["g_high"]) for r in t])
        left.errorbar(
            centre,
            column(t, "albireo_median"),
            yerr=column(t, "albireo_median_error"),
            elinewidth=1.0,
            capsize=0,
            label="albireo, pairs of the stars with spectra",
            **marker(theme, theme["orange"]),
        )
        left.legend(loc="lower left")
    magnitude_axis(left, 6.0, 13.5)
    left.set_ylabel("Following − preceding field (km s$^{-1}$)")
    left.set_title("The two fields of view disagree more for fainter stars")
    subtitle(left, "Median velocity difference of transits 107 min apart", theme)

    system = numbers["tier1"]["systematics"]["rows"]
    bins = sorted({(r["g_low"], r["g_high"]) for r in system})
    colours = [theme["blue"], theme["orange"], theme["aqua"], theme["yellow"]]
    right.axhline(0.0, color=theme["neutral"], linewidth=1.0)
    for colour, (g0, g1) in zip(colours, bins, strict=False):
        part = [r for r in system if (r["g_low"], r["g_high"]) == (g0, g1)]
        right.errorbar(
            [r["row"] for r in part],
            [r["median"] for r in part],
            yerr=[r["median_error"] for r in part],
            elinewidth=1.0,
            capsize=0,
            label=f"{g0}–{g1} mag",
            **marker(theme, colour),
        )
        right.text(
            7.12, part[-1]["median"], f"{g0}–{g1}", fontsize=8.2, color=theme["muted"], va="center"
        )
    right.set_xticks([4, 5, 6, 7])
    right.set_xlim(3.7, 7.75)
    right.set_xlabel("CCD row of the preceding-field transit")
    right.set_title("The offset grows across the focal plane")
    subtitle(right, "Same median, by CCD row and $G_{\\rm RVS}$", theme)
    right.legend(loc="lower left", title=r"$G_{\rm RVS}$", title_fontsize=8.5)
    fig.tight_layout(w_pad=2.5)
    return fig


def figure_signal_to_noise(numbers: dict, theme: dict):
    """The published epoch error against the signal-to-noise ratio, by stellar class."""
    import matplotlib.pyplot as plt

    table = numbers["tier1"]["signal_to_noise"]["classes"]
    order = ["K giants", "FGK dwarfs", "M dwarfs", "A stars", "B stars"]
    colours = [theme["blue"], theme["orange"], theme["aqua"], theme["yellow"], theme["magenta"]]
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for label, colour in zip(order, colours, strict=True):
        part = table[label]
        snr, error = np.array(part["snr"], dtype=float), np.array(part["error"], dtype=float)
        ok = np.isfinite(snr) & np.isfinite(error) & (np.array(part["n"]) >= 100)
        if label == "B stars":
            ok &= snr >= 9.0  # below, only a subset has valid velocities (see the report)
        ax.plot(snr[ok], error[ok], label=label, **marker(theme, colour, markersize=4.6))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.4, 450)
    log_ticks(ax, [2, 5, 10, 20, 50, 100, 200], "x")
    log_ticks(ax, [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50], "y")
    ax.set_xlabel("Signal-to-noise ratio per sample of one transit")
    ax.set_ylabel("Published epoch error (km s$^{-1}$)")
    table_k, table_a = table["K giants"], table["A stars"]
    at = [
        i
        for i, (a, b) in enumerate(zip(table_k["snr"], table_a["snr"], strict=True))
        if a is not None and b is not None and 8.0 < a < 60.0 and np.isfinite(a) and np.isfinite(b)
    ]
    gain = float(np.median([table_a["error"][i] / table_k["error"][i] for i in at]))
    ax.set_title(f"At equal signal, a K giant is measured {gain:.0f} times better than an A star")
    subtitle(
        ax, "Median published epoch error; template class from the DR4 template parameters", theme
    )
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def figure_accuracy(numbers: dict, theme: dict):
    """The source velocities against ground-based references."""
    import matplotlib.pyplot as plt

    reference = numbers["tier1"]["references"]
    fig, axes = plt.subplots(
        1, 3, figsize=(11.6, 4.1), gridspec_kw={"width_ratios": [1.25, 1.0, 0.8]}
    )
    left, middle, right = axes
    for ax in axes:
        ax.axhline(0.0, color=theme["neutral"], linewidth=1.0)
        ax.axhspan(-0.05, 0.05, color=theme["band"], zorder=0)
    for label, name, colour in (
        ("APOGEE DR17 constant stars", "apogee", theme["blue"]),
        ("Soubiran et al. (2018) standards", "standard", theme["orange"]),
    ):
        part = [r for r in reference["magnitude"] if r["set"] == name and r["n"] >= 20]
        left.errorbar(
            [r["grvs"] for r in part],
            [r["offset"] for r in part],
            yerr=[r["offset_error"] for r in part],
            elinewidth=1.0,
            capsize=0,
            label=label,
            **marker(theme, colour),
        )
    magnitude_axis(left, 4.0, 13.5)
    left.set_ylim(-0.45, 0.45)
    left.set_ylabel("Gaia DR4 − reference (km s$^{-1}$)")
    cells = [r for r in reference["magnitude"] if r["n"] >= 20]
    inside = sum(abs(r["offset"]) < 0.1 for r in cells)
    left.set_title(f"{inside} of {len(cells)} bins lie within 0.1 km s$^{{-1}}$ of the references")
    subtitle(left, "Median difference per 0.5 mag; the band is ±0.05 km s$^{-1}$", theme)
    left.legend(loc="lower left")

    for label, name, colour in (
        ("Giants (log g < 3.5)", "giants", theme["blue"]),
        ("Dwarfs (log g ≥ 4.0)", "dwarfs", theme["orange"]),
    ):
        part = [r for r in reference["metallicity"] if r["set"] == name and r["n"] >= 20]
        middle.errorbar(
            [0.5 * (r["low"] + r["high"]) for r in part],
            [r["offset"] for r in part],
            yerr=[r["offset_error"] for r in part],
            elinewidth=1.0,
            capsize=0,
            label=label,
            **marker(theme, colour),
        )
    middle.set_xlabel("[M/H] (APOGEE)")
    middle.set_ylim(-0.45, 0.45)
    middle.set_title("A metallicity trend, steeper in dwarfs")
    subtitle(middle, "Gaia DR4 − APOGEE DR17", theme)
    middle.legend(loc="lower left")

    part = [r for r in reference["spectral_type"] if r["type"] in "AFGKM" and r["n"] >= 8]
    positions = np.arange(len(part))
    right.errorbar(
        positions,
        [r["offset"] for r in part],
        yerr=[r["offset_error"] for r in part],
        elinewidth=1.0,
        capsize=0,
        linestyle="none",
        **marker(theme, theme["orange"]),
    )
    for x, r in zip(positions, part, strict=True):
        right.text(
            x,
            r["offset"] + r["offset_error"] + 0.05,
            f"{r['offset']:+.2f}".replace("-", "−"),
            ha="center",
            va="bottom",
            fontsize=8.2,
            color=theme["ink"],
        )
    right.set_xticks(positions, [f"{r['type']}\n{r['n']}" for r in part])
    right.set_xlim(-0.6, len(part) - 0.4)
    right.set_ylim(-0.6, 1.45)
    right.set_xlabel("Spectral type and number of standards")
    right.set_title("By spectral type")
    subtitle(right, "Gaia DR4 − standards", theme)
    fig.tight_layout(w_pad=2.0)
    return fig


# ---------------------------------------------------------------------------
# Figures from the albireo measurements
# ---------------------------------------------------------------------------


def load_stars(numbers: dict) -> dict:
    path = Path(numbers["_folder"]) / "tier2_sources.npz"
    with np.load(path) as stored:
        return {name: stored[name] for name in stored.files}


def figure_sample(numbers: dict, theme: dict):
    """The stars of the study on the colour-magnitude diagram and in magnitude."""
    import matplotlib.pyplot as plt

    stars = load_stars(numbers)
    measured = stars["measured"] & np.isfinite(stars["abs_g"]) & np.isfinite(stars["bp_rp"])
    measured &= stars["parallax"] > 5.0 * stars["parallax_error"]
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(10.6, 4.9), gridspec_kw={"width_ratios": [1.0, 1.15]}
    )
    left.scatter(
        stars["bp_rp"][measured],
        stars["abs_g"][measured],
        s=3.0,
        color=theme["neutral"],
        alpha=0.35,
        linewidths=0,
        rasterized=True,
        label="Re-measured stars",
    )
    groups = (
        ("APOGEE DR17 constant stars", stars["ref_set"] == "apogee", theme["blue"], 5.0),
        ("Cluster members", stars["cluster"] != "", theme["aqua"], 7.0),
        ("Velocity standards", stars["ref_set"] == "standard", theme["orange"], 11.0),
    )
    for label, mask, colour, size in groups:
        mask = mask & measured
        left.scatter(
            stars["bp_rp"][mask],
            stars["abs_g"][mask],
            s=size,
            color=colour,
            linewidths=0.3,
            edgecolors=theme["surface"],
            label=f"{label} ({int(mask.sum()):,})",
            rasterized=True,
        )
    left.set_xlim(-0.4, 3.4)
    left.set_ylim(12.5, -4.5)
    left.set_xlabel(r"$G_{\rm BP} - G_{\rm RP}$ (mag)")
    left.set_ylabel(r"$M_G$ (mag, not dereddened)")
    titled(
        left,
        f"{int(stars['measured'].sum()):,} stars re-measured from their epoch spectra",
        "Parallax better than 20%; reference sets in colour",
        theme,
    )
    legend = left.legend(loc="lower left", markerscale=2.0, handletextpad=0.3)
    for handle in legend.legend_handles:
        handle.set_alpha(1.0)

    rows = numbers["tier1"]["magnitude"]
    centres = column(rows, "grvs")
    edges = np.append(centres - 0.25, centres[-1] + 0.25)
    tier2 = np.histogram(stars["grvs"][stars["measured"]], bins=edges)[0]
    right.stairs(
        column(rows, "n_sources"),
        edges,
        color=theme["blue"],
        linewidth=1.8,
        label="Published epoch velocities analysed",
    )
    right.stairs(
        tier2,
        edges,
        color=theme["orange"],
        linewidth=1.8,
        label="Epoch spectra re-measured with albireo",
    )
    right.set_yscale("log")
    right.set_ylim(8, 2e6)
    log_ticks(right, [10, 100, 1000, 10000, 100000, 1000000])
    right.set_yticklabels(["10", "100", "1,000", "10,000", "100,000", "1,000,000"])
    magnitude_axis(right, 4.0, 14.0)
    right.set_ylabel("Stars per 0.5 mag")
    titled(
        right,
        "Two samples: the published velocities and the spectra",
        f"{numbers['tier1']['n_sources'] / 1e6:.2f} million stars "
        "with at least 5 valid epoch velocities",
        theme,
    )
    right.legend(loc="upper left")
    fig.tight_layout(w_pad=2.5)
    return fig


def _example_model(source_id: int, row: dict):
    """One transit of one star with the fitted template, for display."""
    import gaia_dr4_rv_quality as measure

    spectra = measure.load_spectra(source_id)
    _meta, arrays = measure.read_record(WORK / "records" / f"{source_id}.npz")
    good = np.isfinite(arrays["t_velocity"]) & np.isfinite(arrays.get("g_radial_velocity", np.nan))
    if not good.any():
        return None
    # the transit of median signal-to-noise ratio among those measured by both
    step = measure.TEMPLATE_DV_KMS
    off_node = np.abs(arrays["t_velocity"] / step - np.round(arrays["t_velocity"] / step)) > 1e-6
    if (good & off_node).any():
        good = good & off_node
    order = np.argsort(arrays["snr_median"][good])
    pick = np.flatnonzero(good)[order[order.size // 2]]
    wave = np.asarray(spectra.wave, dtype=float)
    flux = spectra.flux[pick].astype(float)
    error = spectra.flux_error[pick].astype(float)
    node = tuple(float(v) for v in arrays["node"])
    fov = int(arrays["fov"][pick])
    deviation = measure.broadened(measure.node_deviation(node), float(arrays["vsini_used"]), fov)
    template_wave = measure.TEMPLATE_RANGE_A[0] * np.exp(
        np.arange(deviation.size) * measure.TEMPLATE_DV_KMS / measure.C_KMS
    )
    velocity = float(arrays["t_velocity"][pick])
    shifted = np.interp(wave, template_wave * np.exp(velocity / measure.C_KMS), deviation)
    shape = 1.0 + float(arrays["amplitude_used"]) * shifted
    ok = np.isfinite(flux) & np.isfinite(error) & (error > 0)
    x = (wave - wave.mean()) / np.ptp(wave)
    design = np.vstack([shape, shape * x, shape * x * x]).T
    coefficient, *_ = np.linalg.lstsq(
        design[ok] / error[ok, None], flux[ok] / error[ok], rcond=None
    )
    return {
        "wave": wave,
        "flux": np.where(ok, flux, np.nan),
        "model": design @ coefficient,
        "snr": float(arrays["snr_median"][pick]),
        "velocity": measure.C_KMS * np.expm1(velocity / measure.C_KMS),
        "gaia": float(arrays["g_radial_velocity"][pick]),
        "sigma": float(arrays["t_sigma_ivar"][pick]),
        "gaia_error": float(arrays["g_radial_velocity_error"][pick]),
        "node": node,
        "vsini": float(arrays["vsini_used"]),
    }


def figure_spectra(numbers: dict, theme: dict):
    """Single-transit epoch spectra with the fitted templates, from bright to faint."""
    import matplotlib.pyplot as plt

    stars = load_stars(numbers)
    wanted = (
        ("G dwarf", (stars["class"] == "G dwarfs"), 6.5),
        ("K giant", (stars["class"] == "K giants"), 9.0),
        ("A star", (stars["class"] == "A stars") & (stars["vsini_used"] > 60), 8.0),
        ("M dwarf", (stars["class"] == "M dwarfs"), 10.0),
        ("G dwarf", (stars["class"] == "G dwarfs"), 11.5),
        ("K giant", (stars["class"] == "K giants"), 13.0),
    )
    fig, axes = plt.subplots(3, 2, figsize=(10.6, 7.6), sharex=True)
    for ax, (label, mask, magnitude) in zip(axes.T.ravel(), wanted, strict=True):
        mask = mask & stars["measured"] & (stars["z_g"] < 1.5) & (stars["n_common"] >= 15)
        candidates = np.flatnonzero(mask)
        candidates = candidates[np.argsort(np.abs(stars["grvs"][candidates] - magnitude))][:5]
        example = None
        for row in candidates:
            example = _example_model(int(stars["source_id"][row]), {})
            if example is not None:
                break
        if example is None:
            continue
        ax.plot(
            example["wave"] / 10.0,
            example["flux"],
            color=theme["neutral"],
            linewidth=0.8,
            label="One transit",
        )
        ax.plot(
            example["wave"] / 10.0,
            example["model"],
            color=theme["blue"],
            linewidth=1.5,
            label="Fitted template",
        )
        low, high = np.nanpercentile(example["flux"], [0.5, 99.5])
        pad = 0.15 * (high - low)
        floor, top = min(low - pad, np.nanmin(example["model"]) - pad), max(high + pad, 1.1)
        ax.set_ylim(floor - 0.27 * (top - floor), top)  # room for the label under the line cores
        ax.set_xlim(846.0, 870.0)
        text = (
            f"{label}, $G_{{\\rm RVS}}$ = {stars['grvs'][row]:.1f}, "
            f"S/N = {example['snr']:.0f} per sample\n"
            f"albireo {example['velocity']:+.2f} ± {example['sigma']:.2f}, "
            f"Gaia {example['gaia']:+.2f} ± {example['gaia_error']:.2f} km s$^{{-1}}$"
        ).replace("-", "−")
        ax.text(
            0.012,
            0.045,
            text,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=8.3,
            color=theme["ink"],
            linespacing=1.35,
            bbox={"facecolor": theme["surface"], "edgecolor": "none", "alpha": 0.82, "pad": 2.5},
        )
    for ax in axes[-1]:
        ax.set_xlabel("Vacuum wavelength (nm)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Normalised flux")
    titled(
        axes[0, 0],
        "One transit: 4.4 s on each of three CCDs",
        "Published epoch spectra (grey) and the broadened synthetic template "
        "at the fitted velocity (blue)",
        theme,
    )
    axes[0, 1].legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=2, borderaxespad=0.2)
    fig.tight_layout(h_pad=0.8, w_pad=2.0)
    return fig


def figure_agreement(numbers: dict, theme: dict):
    """albireo minus Gaia transit by transit."""
    import matplotlib.pyplot as plt

    rows = numbers["tier2"]["agreement"]["magnitude"]
    g = column(rows, "grvs")
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(10.6, 4.4), gridspec_kw={"width_ratios": [1.25, 1.0]}
    )
    median = column(rows, "median")
    left.fill_between(
        g,
        median - column(rows, "gaia_error"),
        median + column(rows, "gaia_error"),
        color=theme["band"],
        linewidth=0,
        label="± published error of one transit",
    )
    left.fill_between(
        g,
        column(rows, "p16"),
        column(rows, "p84"),
        color=theme["blue"],
        alpha=0.28,
        linewidth=0,
        label="Central 68% of the differences",
    )
    left.plot(g, median, label="Median difference", **marker(theme, theme["blue"]))
    left.axhline(0.0, color=theme["neutral"], linewidth=1.0)
    left.set_yscale("symlog", linthresh=1.0, linscale=1.0)
    left.set_yticks(
        [-10, -3, -1, -0.5, 0, 0.5, 1, 3, 10],
        ["−10", "−3", "−1", "−0.5", "0", "0.5", "1", "3", "10"],
    )
    left.set_ylim(-14, 14)
    magnitude_axis(left, float(np.nanmin(g)), float(np.nanmax(g)))
    left.set_ylabel("albireo − Gaia DR4, one transit (km s$^{-1}$)")
    n = numbers["tier2"]["agreement"]["n_transits"]
    inside = (g >= 6.0) & (g <= 13.0)
    titled(
        left,
        f"This study minus DR4: a median of {np.nanmin(median[inside]):+.2f} to "
        f"{np.nanmax(median[inside]):+.2f} km s$^{{-1}}$",
        f"{n:,} transits of stars cooler than 6750 K; linear inside ±1 km s$^{{-1}}$",
        theme,
    )
    left.legend(loc="upper left")

    ratio = column(rows, "normalised_width")
    right.plot(g, ratio, **marker(theme, theme["blue"]))
    right.axhline(1.0, color=theme["neutral"], linewidth=1.0)
    right.text(
        float(np.nanmin(g)),
        1.02,
        "the published error",
        fontsize=8.3,
        color=theme["muted"],
        va="bottom",
    )
    right.set_ylim(0.0, 1.15)
    magnitude_axis(right, float(np.nanmin(g)), float(np.nanmax(g)))
    right.set_ylabel("Scatter of the difference / published error")
    below = [
        r["grvs"]
        for r in rows
        if all(x["normalised_width"] < 0.5 for x in rows if x["grvs"] >= r["grvs"])
    ]
    start = f"Fainter than {min(below):g} mag the" if below else "The"
    titled(
        right,
        f"{start} two differ by under half the error",
        "Photon noise is common to both; the rest is method",
        theme,
    )
    fig.tight_layout(w_pad=2.5)
    return fig


def figure_precision(numbers: dict, theme: dict):
    """Epoch precision against magnitude: published error, measured scatter, albireo."""
    import matplotlib.pyplot as plt

    tier1 = numbers["tier1"]["magnitude"]
    tier2 = numbers["tier2"]["magnitude"]
    g1, g2 = column(tier1, "grvs"), column(tier2, "grvs")
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(7.6, 7.4), sharex=True, gridspec_kw={"height_ratios": [2.3, 1.0]}
    )
    keep = (
        np.isfinite(column(tier1, "scatter_constant"))
        & (column(tier1, "n_constant") >= 20)
        & (g1 <= 13.5)
    )
    top.plot(
        g1[keep],
        column(tier1, "error_constant")[keep],
        color=theme["blue"],
        label="Gaia DR4: published error of the same stars",
    )
    top.plot(
        g1[keep],
        column(tier1, "scatter_constant")[keep],
        linestyle="none",
        label="Gaia DR4: measured scatter of constant stars",
        **marker(theme, theme["orange"]),
    )
    ok = np.isfinite(column(tier2, "s_a"))
    top.plot(
        g2[ok],
        column(tier2, "s_a")[ok],
        linestyle="none",
        label="albireo: measured scatter, stars with spectra",
        **marker(theme, theme["aqua"], markersize=4.4),
    )
    claim = study.CLAIM_PRECISION
    top.plot(
        list(claim),
        list(claim.values()),
        label="DR4 validation paper, Fig. 15 (as read)",
        **hollow(theme),
    )
    top.set_yscale("log")
    top.set_ylim(0.09, 30)
    log_ticks(top, [0.1, 0.2, 0.5, 1, 2, 5, 10, 20])
    top.set_ylabel("Velocity of one transit (km s$^{-1}$)")
    scatter = dict(zip(g1.tolist(), column(tier1, "scatter_constant").tolist(), strict=True))
    titled(
        top,
        f"One transit: {scatter[6.0]:.2f} km s$^{{-1}}$ at 6 mag, {scatter[10.0]:.2f} at 10, "
        f"{scatter[12.0]:.1f} at 12, {scatter[13.5]:.0f} at 13.5",
        "Reference stars of constant velocity, half the 16–84% range, per 0.5 mag",
        theme,
    )
    top.legend(loc="upper left")

    bottom.axhline(1.0, color=theme["neutral"], linewidth=1.0)
    bottom.axhspan(0.95, 1.05, color=theme["band"], zorder=0)
    bottom.errorbar(
        g2[ok],
        column(tier2, "scatter_ratio")[ok],
        yerr=column(tier2, "scatter_ratio_error")[ok],
        elinewidth=1.0,
        capsize=0,
        label="Scatter: albireo / Gaia DR4",
        **marker(theme, theme["aqua"]),
    )
    bottom.plot(
        g2[ok],
        column(tier2, "sigma_ratio")[ok],
        label="Error: Gaia DR4 published / albireo formal",
        **marker(theme, theme["blue"]),
    )
    bottom.set_ylim(0.82, 1.6)
    magnitude_axis(bottom, 5.0, 13.5)
    bottom.set_ylabel("Ratio")
    bottom.legend(loc="upper right")
    fig.tight_layout(h_pad=1.0)
    return fig


def figure_zero_point(numbers: dict, theme: dict):
    """Velocity zero point by stellar class: albireo, Gaia and the references."""
    import matplotlib.pyplot as plt

    rows = [r for r in numbers["tier2"]["classes"] if r["class"] not in ("A stars", "B stars")]
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    positions = np.arange(len(rows))[::-1].astype(float)
    ax.axvline(0.0, color=theme["neutral"], linewidth=1.0)
    ax.axvspan(-0.05, 0.05, color=theme["band"], zorder=0)
    series = (
        ("albireo − Gaia DR4", "d", "d_error", theme["blue"], 0.22),
        ("Gaia DR4 − reference", "gaia_reference", "gaia_reference_error", theme["orange"], 0.0),
        (
            "albireo − reference",
            "albireo_reference",
            "albireo_reference_error",
            theme["aqua"],
            -0.22,
        ),
    )
    for label, name, error, colour, offset in series:
        x = column(rows, name)
        ok = np.isfinite(x)
        ax.errorbar(
            x[ok],
            positions[ok] + offset,
            xerr=column(rows, error)[ok],
            linestyle="none",
            elinewidth=1.0,
            capsize=0,
            label=label,
            **marker(theme, colour),
        )
    ax.set_yticks(positions, [f"{r['class']}  ({r['n']:,})" for r in rows])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(-0.55, 0.55)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Velocity difference (km s$^{-1}$)")
    largest = max(abs(r["d"]) for r in rows if r["n"] >= 50)
    titled(
        ax,
        f"Cool stars: the two measurements differ by at most {largest:.2f} km s$^{{-1}}$",
        "Medians over stars brighter than $G_{\\rm RVS}$ = 11; the band is ±0.05 km s$^{-1}$",
        theme,
    )
    ax.legend(loc="lower left")
    fig.tight_layout()
    return fig


def figure_hot(numbers: dict, theme: dict):
    """Hot stars: the two measurements against each other and against cluster members."""
    import matplotlib.pyplot as plt

    hot = numbers["tier2"]["hot"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.6, 4.4))
    rows = hot["temperature"]
    centre = np.array([0.5 * (r["low"] + r["high"]) for r in rows]) / 1000.0
    left.axhline(0.0, color=theme["neutral"], linewidth=1.0)
    left.errorbar(
        centre,
        column(rows, "median"),
        yerr=column(rows, "error"),
        elinewidth=1.0,
        capsize=0,
        **marker(theme, theme["blue"]),
    )
    left.set_xlabel("Template temperature (1000 K)")
    left.set_ylabel("albireo − Gaia DR4 (km s$^{-1}$)")
    deepest = min(r["median"] for r in rows if r["n"] >= 50)
    titled(
        left,
        f"Above 7000 K this study falls up to {-deepest:.1f} km s$^{{-1}}$ below DR4",
        "Median over stars brighter than $G_{\\rm RVS}$ = 12",
        theme,
    )

    rows = hot["cluster_temperature"]
    centre = np.array([0.5 * (r["low"] + r["high"]) for r in rows]) / 1000.0
    right.axhline(0.0, color=theme["neutral"], linewidth=1.0)
    right.errorbar(
        centre - 0.07,
        column(rows, "gaia"),
        yerr=column(rows, "gaia_error_clustered"),
        elinewidth=1.0,
        capsize=0,
        linestyle="none",
        label="Gaia DR4 − its cool members",
        **marker(theme, theme["orange"]),
    )
    right.errorbar(
        centre + 0.07,
        column(rows, "albireo_own"),
        yerr=column(rows, "albireo_own_error_clustered"),
        elinewidth=1.0,
        capsize=0,
        linestyle="none",
        label="albireo − its cool members",
        **marker(theme, theme["aqua"]),
    )
    right.fill_between(
        [6.0, 10.0],
        0.0,
        1.0,
        color=theme["neutral"],
        alpha=0.25,
        linewidth=0,
        label="DR4 validation paper, Fig. 8 (as read)",
    )
    right.plot([11.0, 12.5], [-1.0, -4.0], **hollow(theme))
    right.set_xlim(4.9, 13.0)
    right.set_ylim(-6.4, 3.6)
    for x, r in zip(centre, rows, strict=True):
        right.annotate(
            f"{r['n']} stars\n{r['n_clusters']} clusters",
            xy=(x, 0.02),
            xycoords=("data", "axes fraction"),
            fontsize=8,
            color=theme["muted"],
            ha="center",
            va="bottom",
        )
    right.set_xlabel("Template temperature (1000 K)")
    right.set_ylabel("Velocity − cool members of the cluster (km s$^{-1}$)")
    n_clusters = len(hot["clusters"])
    titled(
        right,
        "Against cluster members, this study is low for A stars",
        f"Members of {n_clusters} open clusters; errors from resampling clusters",
        theme,
    )
    right.legend(loc="upper right")
    fig.tight_layout(w_pad=2.5)
    return fig


def figure_map(numbers: dict, theme: dict):
    """The colour-magnitude diagram: information content, calibration and zero point."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, TwoSlopeNorm

    one, two = numbers["tier1"]["map"], numbers["tier2"]["map"]
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 5.0), sharey=True)
    panels = (
        (
            axes[0],
            one,
            np.array(one["quality"], dtype=float),
            colormap(theme, "sequential"),
            LogNorm(vmin=9, vmax=250),
            "Published error × S/N (km s$^{-1}$)",
            [10, 20, 50, 100, 200],
            "Lines carry the velocity",
            "Epoch error at unit signal-to-noise ratio",
        ),
        (
            axes[1],
            one,
            np.array(one["z"], dtype=float),
            colormap(theme, "diverging"),
            TwoSlopeNorm(vcenter=1.0, vmin=0.5, vmax=2.5),
            "Scatter / published error",
            [0.5, 1.0, 1.5, 2.0, 2.5],
            "Where velocities vary",
            "Epoch scatter over published error, all stars",
        ),
        (
            axes[2],
            two,
            np.array(two["difference"], dtype=float),
            colormap(theme, "diverging"),
            TwoSlopeNorm(vcenter=0.0, vmin=-0.6, vmax=0.6),
            "albireo − Gaia DR4 (km s$^{-1}$)",
            [-0.6, -0.3, 0, 0.3, 0.6],
            "Where the two methods differ",
            "Median difference of the two measurements",
        ),
    )
    for ax, table, values, cmap, norm, label, ticks, title, sub in panels:
        mesh = ax.pcolormesh(
            table["colour_edges"],
            table["magnitude_edges"],
            np.ma.masked_invalid(values),
            cmap=cmap,
            norm=norm,
            rasterized=True,
        )
        ax.set_xlim(-0.35, 3.3)
        ax.set_xlabel(r"$G_{\rm BP} - G_{\rm RP}$ (mag)")
        ax.grid(False)
        titled(ax, title, sub, theme)
        bar = fig.colorbar(
            mesh, ax=ax, orientation="horizontal", pad=0.16, fraction=0.05, ticks=ticks
        )
        bar.ax.set_xticklabels([f"{t:g}" for t in ticks])
        bar.ax.minorticks_off()
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=8, length=0)
        bar.set_label(label, fontsize=8.5, color=theme["muted"])
    axes[0].set_ylim(12.0, -4.0)
    axes[0].set_ylabel(r"$M_G$ (mag, not dereddened)")
    fig.tight_layout(w_pad=1.5)
    return fig


def figure_faint(numbers: dict, theme: dict):
    """The faint end: validity, outliers and the step between the two source methods."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.2))
    left, middle, right = axes
    rows = numbers["tier2"]["counts"]["validity"]
    g = np.array([0.5 * (r["g_low"] + r["g_high"]) for r in rows])
    left.plot(
        g,
        100.0 * column(rows, "valid_fraction"),
        label="Gaia DR4: flagged valid",
        **marker(theme, theme["blue"]),
    )
    left.plot(
        g,
        100.0 * column(rows, "finite_fraction"),
        label="Gaia DR4: a velocity is published",
        **marker(theme, theme["orange"]),
    )
    left.plot(
        g,
        100.0 * column(rows, "albireo_fraction"),
        label="albireo: a minimum inside the window",
        **marker(theme, theme["aqua"]),
    )
    left.set_ylim(0, 105)
    magnitude_axis(left, float(g.min()) - 0.25, 14.0)
    left.set_ylabel("Transits (%)")
    minority = [r["g_low"] for r in rows if r["valid_fraction"] < 0.5]
    titled(
        left,
        f"Past {min(minority):g} mag most transits are flagged invalid",
        "Share of the transits with spectra, cool stars",
        theme,
    )
    left.legend(loc="lower left")

    rows = numbers["tier1"]["magnitude"]
    g = column(rows, "grvs")
    keep = (g >= 6.0) & np.isfinite(column(rows, "pair_outliers"))
    middle.plot(
        g[keep],
        100.0 * column(rows, "pair_outliers")[keep],
        label="Beyond 5 published errors",
        **marker(theme, theme["blue"]),
    )
    middle.plot(
        g[keep],
        100.0 * column(rows, "pair_outliers_10")[keep],
        label="Beyond 10 published errors",
        **marker(theme, theme["orange"]),
    )
    middle.set_yscale("log")
    middle.set_ylim(0.01, 40)
    log_ticks(middle, [0.01, 0.1, 1, 10])
    magnitude_axis(middle, 6.0, 14.0)
    middle.set_ylabel("Pairs of valid transits (%)")
    titled(
        middle, "Outliers among valid velocities", "Two transits 107 min apart that disagree", theme
    )
    middle.legend(loc="upper left")

    rows = [r for r in numbers["tier1"]["methods"] if r["grvs"] >= 9.0 and r["grvs"] <= 13.5]
    right.axhline(0.0, color=theme["neutral"], linewidth=1.0)
    part = [r for r in rows if r["method"] == 2 and r["n"] >= 1000]
    for name, label, colour, shift in (
        ("difference", "Source − median of its epochs", theme["blue"], 0.0),
        ("source_reference", "Source − APOGEE", theme["orange"], -0.05),
        ("epoch_reference", "Median of epochs − APOGEE", theme["aqua"], 0.05),
    ):
        some = [r for r in part if r.get(f"{name}_error") is not None and r[f"{name}_error"] < 0.15]
        right.errorbar(
            [r["grvs"] + shift for r in some],
            [r[name] for r in some],
            yerr=[r[f"{name}_error"] for r in some],
            elinewidth=1.0,
            capsize=0,
            label=label,
            **marker(theme, colour),
        )
    magnitude_axis(right, 10.5, 13.5)
    right.set_ylabel("Velocity difference (km s$^{-1}$)")
    titled(
        right,
        "Source velocities lie below their epochs",
        "Sources with a velocity from combined correlation functions",
        theme,
    )
    right.legend(loc="lower left")
    fig.tight_layout(w_pad=2.0)
    return fig


def figure_flagged(numbers: dict, theme: dict):
    """Transits flagged invalid: their residuals, their information and the star velocities."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.2))
    left, middle, right = axes
    bins = numbers["tier2"]["flagged"]["bins"]
    g = np.array([0.5 * (b["g_low"] + b["g_high"]) for b in bins])

    chosen = next(b for b in bins if b["g_low"] == 13.0)
    histogram = chosen["histogram"]
    edges = np.asarray(histogram["edges"])
    centres = 0.5 * (edges[1:] + edges[:-1])
    series = (
        ("gaia_valid", "Gaia DR4, valid transits", theme["blue"]),
        ("gaia_flagged", "Gaia DR4, flagged transits", theme["orange"]),
        ("albireo_flagged", "albireo, flagged transits", theme["aqua"]),
    )
    for name, label, colour in series:
        density = np.asarray(histogram[name]) / (histogram[f"n_{name}"] * np.diff(edges))
        left.step(centres, np.clip(density, 1e-5, None), where="mid", color=colour, label=label)
    left.set_yscale("log")
    left.set_ylim(1.5e-4, 0.8)
    left.set_xlim(-200, 200)
    left.set_xlabel("Transit velocity − APOGEE (km/s)")
    left.set_ylabel("Share of the transits per km/s")
    titled(
        left,
        "Flagged transits peak at the reference velocity",
        f"G_RVS {chosen['g_low']:g} to {chosen['g_high']:g}, share of all transits of each set",
        theme,
    )
    left.legend(loc="upper right")

    middle.axhline(1.0, color=theme["neutral"], linewidth=1.0)
    middle.plot(
        g,
        [b["gaia_flagged"]["relative"] for b in bins],
        label="Gaia DR4, flagged, within 200 km/s",
        **marker(theme, theme["orange"]),
    )
    middle.plot(
        g,
        [b["albireo_flagged_same"]["relative"] for b in bins],
        label="albireo, the same transits",
        **marker(theme, theme["aqua"]),
    )
    middle.plot(
        g,
        [b["albireo_flagged"]["relative"] for b in bins],
        label="albireo, every flagged transit",
        linestyle="--",
        **marker(
            theme, theme["aqua"], markerfacecolor=theme["surface"], markeredgecolor=theme["aqua"]
        ),
    )
    middle.set_yscale("log")
    log_ticks(middle, [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10])
    middle.set_xticks(g)
    middle.set_xticklabels([f"{b['g_low']:g}–{b['g_high']:g}" for b in bins])
    middle.set_xlabel("G_RVS (mag)")
    middle.set_ylabel("Information, valid transits = 1")
    titled(
        middle,
        "Past 13.5 mag the flagged transits hold the most",
        "Information on a constant velocity in the flagged transits",
        theme,
    )
    middle.legend(loc="lower right")

    estimates = (
        ("gaia_valid", "Median of the valid Gaia DR4 epochs", theme["blue"], "-", "o"),
        ("gaia_all", "Median of all Gaia DR4 epochs in the window", theme["orange"], "-", "o"),
        ("albireo_all", "Median of all albireo epochs", theme["aqua"], "-", "o"),
        ("gaia_source", "Gaia DR4 source velocity", theme["blue"], "--", "s"),
        ("albireo_stack", "albireo on the mean spectrum", theme["aqua"], "--", "s"),
    )
    for name, label, colour, line, shape in estimates:
        right.errorbar(
            g,
            [b["stars"][name]["same"] for b in bins],
            yerr=[b["stars"][name]["same_error"] for b in bins],
            label=label,
            linestyle=line,
            elinewidth=1.0,
            **{**marker(theme, colour), "marker": shape},
        )
    right.set_xticks(g)
    right.set_xticklabels([f"{b['g_low']:g}–{b['g_high']:g}" for b in bins])
    right.set_ylim(0, None)
    right.set_xlabel("G_RVS (mag)")
    right.set_ylabel("Scatter about APOGEE (km/s)")
    titled(
        right,
        "Combined spectra give the most precise velocity",
        "One velocity per star, stars with three valid transits",
        theme,
    )
    right.legend(loc="upper left")
    fig.tight_layout(w_pad=2.0)
    return fig


ORBIT_SERIES = (
    ("gaia_valid", "Gaia DR4, valid epoch velocities", "blue"),
    ("gaia_all", "Gaia DR4, all epoch velocities within 200 km/s", "orange"),
    ("albireo_epochs", "albireo, epoch velocities", "aqua"),
    ("joint", "albireo, orbit fitted to the spectra", "magenta"),
)


def figure_orbits(numbers: dict, theme: dict):
    """An orbit at a known ephemeris from four uses of the same transits."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.2))
    left, middle, right = axes
    orbits = numbers["tier2"]["orbits"]
    bins = orbits["bins"]
    g = np.array([0.5 * (b["g_low"] + b["g_high"]) for b in bins])
    for name, label, colour in ORBIT_SERIES:
        rows = [b["methods"][name] for b in bins]
        have = np.array(["k_error" in row for row in rows])
        left.errorbar(
            g[have],
            [row["k_error"] for row in rows if "k_error" in row],
            yerr=[row["k_error_error"] for row in rows if "k_error" in row],
            label=label,
            elinewidth=1.0,
            **marker(theme, theme[colour]),
        )
        # a fit that fewer than half of the stars allow is drawn open
        few = [(x, row["k_error"]) for x, row in zip(g, rows, strict=True)
               if "k_error" in row and row["share_fit"] < 0.5]  # fmt: skip
        for x, y in few:
            left.plot(
                [x],
                [y],
                zorder=5,
                **marker(
                    theme,
                    theme[colour],
                    markerfacecolor=theme["surface"],
                    markeredgecolor=theme[colour],
                ),
            )
    left.set_yscale("log")
    log_ticks(left, [1, 2, 3, 5, 10])
    left.set_ylim(0.9, 13.0)
    left.set_xticks(g)
    left.set_xticklabels([f"{b['g_low']:g}–{b['g_high']:g}" for b in bins])
    left.set_xlabel("G_RVS (mag)")
    left.set_ylabel("Error of the semi-amplitude (km/s)")
    titled(
        left,
        "Smallest error from the spectra past 13 mag",
        "Stars with a fit; open: fewer than half of the stars",
        theme,
    )
    left.legend(loc="upper left")

    amplitudes = np.asarray(orbits["amplitudes"])
    for ax, low in ((middle, 13.0), (right, 13.5)):
        chosen = next(b for b in bins if b["g_low"] == low)
        for name, _label, colour in ORBIT_SERIES:
            row = chosen["methods"][name]
            if "efficiency" in row:
                ax.plot(
                    amplitudes,
                    100.0 * np.asarray(row["efficiency"]),
                    **marker(theme, theme[colour]),
                )
        ax.set_xscale("log")
        log_ticks(ax, [5, 10, 20, 40, 80], axis="x")
        ax.set_ylim(0, 105)
        ax.set_xlabel("Semi-amplitude of the orbit (km/s)")
        ax.set_ylabel("Orbits detected (%)")
        half = chosen["methods"]["joint"]["k_half"]
        titled(
            ax,
            f"G_RVS {low:g} to {chosen['g_high']:g}: half found at {half:.0f} km/s",
            f"All {chosen['n_stars']} stars, false alarms {100 * orbits['false_alarm']:g} percent",
            theme,
        )
    fig.tight_layout(w_pad=2.0)
    return fig


FIGURE_FUNCTIONS = {
    "sample": figure_sample,
    "spectra": figure_spectra,
    "agreement": figure_agreement,
    "precision": figure_precision,
    "calibration": figure_calibration,
    "signal_to_noise": figure_signal_to_noise,
    "accuracy": figure_accuracy,
    "zero_point": figure_zero_point,
    "hot": figure_hot,
    "map": figure_map,
    "field_of_view": figure_field_of_view,
    "faint": figure_faint,
    "flagged": figure_flagged,
    "orbits": figure_orbits,
}


def load_numbers(folder: str = "results") -> dict:
    path = WORK / folder / "numbers.json"
    numbers = json.loads(path.read_text(encoding="utf-8"))
    numbers["_folder"] = str(WORK / folder)
    return numbers


def main(argv=None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--out", default=str(FIGURES))
    parser.add_argument("--results", default="results")
    parser.add_argument("--modes", nargs="*", default=["light", "dark"])
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    numbers = load_numbers(args.results)
    for name in FIGURE_ORDER:
        function = FIGURE_FUNCTIONS[name]
        if args.only and name not in args.only:
            continue
        for mode, theme in THEMES.items():
            if mode not in args.modes:
                continue
            with plt.rc_context(style(theme)):
                fig = function(numbers, theme)
                fig.savefig(out / figure_file(name, mode))
                plt.close(fig)
        print(f"{name}: written", flush=True)


if __name__ == "__main__":
    sys.exit(main())
