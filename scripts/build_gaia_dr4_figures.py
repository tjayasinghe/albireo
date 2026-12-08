"""Build the figures that summarise the Gaia DR4 module (D77) and its validation.

The figures are drawn from the records of ``scripts/gaia_dr4_nss_check.py`` (one JSON
line per source, noise model and conjunction mode) and from the sources in the Gaia DR4
cache, and each is written in a light and a dark rendering to
``docs/reports/gaia-dr4/figures/``:

- ``fig01-spectra`` (``docs/tutorials/gaia-dr4.md``, Figure 2): the disentangled
  component spectra of HD 127029 (Gaia DR4 1605384768664712320) and one epoch with the
  fitted model;
- ``fig02-conventions`` (``docs/tutorials/gaia-dr4.md``, Figure 1): Gaia's double-lined
  velocities of the same source against its NSS orbit, as listed, with ``is_reordered``
  applied, and with ``t_periastron`` counted from J2016.0 instead of J2017.5;
- ``fig03-nss`` (``docs/benchmarks.md``, Figure 2): the semi-amplitudes from the
  disentangled spectra against the NSS values, as a function of the largest separation of
  the two stars' lines at the observed transits;
- ``fig04-ground`` (``docs/benchmarks.md``, Figure 1): the semi-amplitudes from albireo and
  from the NSS solutions against orbits from ground-based spectra;
- ``fig05-noise`` (``docs/benchmarks.md``, Figure 3): the residual z-score RMS and the
  standard errors of K under the AR(1) model with ``ERROR_SCALE`` and under the diagonal
  model with the published errors;
- ``fig06-identity`` (``docs/benchmarks.md``, Figure 4): the phase distance between the two
  conjunctions, which sets the declared conjunction window, the semi-amplitude ratios at
  which the exchanged identification lies inside the declared ranges, and the outcome of
  the phase scan on each source.

The docs number the figures per page; the functions below are named by file.

The arrays are cached in ``.cache/gaia_dr4_figures/arrays.npz``. The records are read
from ``.cache/gaia_dr4_figures/records/`` unless ``--records`` names another directory;
they are the two runs ``gaia_dr4_nss_check.py --errors`` and
``gaia_dr4_nss_check.py --t-conj scan --models ar1``, each with ``--out`` a ``.jsonl``
file in that directory. Usage::

    python scripts/build_gaia_dr4_figures.py                 # compute and draw
    python scripts/build_gaia_dr4_figures.py --figures-only  # redraw from the cache

The sources must be in the Gaia DR4 cache (``albireo fetch`` or the validation script);
the computation fits HD 127029 once, about 15 s.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "docs" / "reports" / "gaia-dr4" / "figures"
CACHE = REPO / ".cache" / "gaia_dr4_figures"
EXAMPLE = 1605384768664712320  # HD 127029, the tutorial's source
C_OVER_R = 299792.458 / 11500.0  # the RVS resolution element, km/s
K_RANGE = 0.3  # GaiaDR4Source.disentangler's default
NOISE_VARIANCE_RATIO = 0.726  # measured noise variance over the published one (D77)

NAMES = {
    1605384768664712320: "HD 127029",
    4951246446383399040: "HD 15064",
    482177600161972352: "HD 29202",
    1067685718250692352: "HD 79968",
    5257316501780040192: "HD 84759",
    3253902412120215936: "BD-02 873",
    1207420658159673728: "OU Ser",
    5494269057224531968: "HD 62112",
    1117299909143656576: "BD+68 545A",
    391458613740030848: "TYC 3257-628-1",
    1348044175263408384: "TX Her",
    2686182772959092736: "TYC 5194-1205-1",
    2027428321280783232: "HD 339241",
    6205411119117905024: "TYC 7315-979-1",
}
CONTACT = 1207420658159673728  # OU Ser

# Orbits from ground-based spectra (benchmarks.md, "Gaia DR4: epoch spectra against the NSS
# orbits"): K1, its error, K2, its error (nan where none), the reference.
GROUND = {
    1605384768664712320: (78.88, 0.27, 80.38, 0.39, "2003ApJS..147..103G"),
    1067685718250692352: (40.27, 0.10, 45.34, 0.14, "1995A&AS..111..255G"),
    3253902412120215936: (74.27, 0.38, 81.48, 0.38, "2009MNRAS.400..969H"),
    1348044175263408384: (114.60, math.nan, 127.80, math.nan, "1970ApJ...162..925P"),
    4951246446383399040: (18.327, 0.012, math.nan, math.nan, "2023A&A...674A.114B"),
    1207420658159673728: (40.59, 0.59, 234.24, 0.69, "2000AJ....120.1133R"),
}

THEMES = {
    "light": {
        "surface": "#ffffff",
        "ink": "#0b0b0b",
        "muted": "#52514e",
        "grid": "#e6e5e1",
        "neutral": "#9a9892",
        "series": ("#2a78d6", "#eb6834", "#1baf7a"),
        "ramp": ("#0e3a73", "#256abf", "#5598e7"),
        "soft": "#a9cbf3",
        "softer": "#f6c3ab",
        "band": "#f1f0ec",
        "faint": "#d3d2cd",
    },
    "dark": {
        "surface": "#1e2129",
        "ink": "#f2f1ee",
        "muted": "#b5b3ad",
        "grid": "#3a3d47",
        "neutral": "#80828c",
        "series": ("#3987e5", "#d95926", "#199e70"),
        "ramp": ("#c2dcfb", "#5d9fee", "#2a69bd"),
        "soft": "#1f4f8f",
        "softer": "#6b3420",
        "band": "#272b35",
        "faint": "#4d505b",
    },
}


def style(theme: dict) -> dict:
    """Matplotlib settings of one theme (as in ``scripts/build_method_figures.py``)."""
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
        "grid.color": theme["grid"],
        "axes.grid": True,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "font.size": 9,
        "font.family": "DejaVu Sans",
        "lines.linewidth": 1.4,
        "lines.markersize": 4.0,
        "axes.axisbelow": True,
    }


# ---------------------------------------------------------------------------
# Arrays
# ---------------------------------------------------------------------------


def load_records(directory: Path) -> list[dict]:
    records = []
    for path in sorted(directory.glob("*.jsonl")):
        records += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not records:
        raise SystemExit(f"no records in {directory}; run scripts/gaia_dr4_nss_check.py first")
    return records


def record(records, sid: int, model: str, mode: str = "gaia") -> dict:
    found = [
        r
        for r in records
        if r["source_id"] == sid and r["model"] == model and r.get("t_conj_mode") == mode
    ]
    if len(found) != 1:
        raise SystemExit(f"{len(found)} records for {sid} {model} {mode}")
    return found[0]


def per_source(records) -> dict[str, np.ndarray]:
    """One row per source of everything fig03 to fig06 plot."""
    from albireo import gaia_dr4

    order = list(NAMES)
    out: dict[str, list] = {
        k: []
        for k in (
            "sid k k_err k_nss k_nss_err converged laplace grvs z_ar1 z_diag k_err_diag "
            "laplace_diag converged_diag sep_max sep_below ecc conj_sep k_ratio "
            "scan_outcome k_diag"
        ).split()
    }
    for sid in order:
        a, d = record(records, sid, "ar1"), record(records, sid, "diagonal")
        scan = record(records, sid, "ar1", "scan")
        star = gaia_dr4.fetch_gaia_dr4(sid)
        orbit = star.sb2_orbit
        bjd = np.asarray(star.dataset().bjd, dtype=float)
        separation = np.abs(orbit.radial_velocity(bjd, 0) - orbit.radial_velocity(bjd, 1))
        elements = gaia_dr4._elements(orbit, sid)
        nan2 = [math.nan, math.nan]
        out["sid"].append(sid)
        out["k"].append(a["k"])
        out["k_err"].append(a.get("k_error") or nan2)
        out["k_nss"].append(a["k_nss"])
        out["k_nss_err"].append(a["k_nss_error"])
        out["converged"].append(bool(a["converged"]))
        out["laplace"].append(bool(a.get("laplace_valid")))
        out["grvs"].append(a["grvs"])
        out["z_ar1"].append(a["z_rms"])
        out["z_diag"].append(d["z_rms"])
        out["k_diag"].append(d["k"])
        out["k_err_diag"].append(d.get("k_error") or nan2)
        out["laplace_diag"].append(bool(d.get("laplace_valid")))
        out["converged_diag"].append(bool(d["converged"]))
        out["sep_max"].append(float(separation.max()))
        out["sep_below"].append(float(np.mean(separation < C_OVER_R)))
        out["ecc"].append(float(elements["ecc"]))
        out["conj_sep"].append(float(elements["conjunction_separation"]))
        k = elements["k"]
        out["k_ratio"].append(float(min(k) / max(k)))
        # The scan against the declared fit, not against the NSS values: the records'
        # `swapped` compares sum |K - K_NSS| in both orders, which ties wherever both fitted
        # K lie on one side of both published K, and cannot see a different solution.
        k_declared, k_scan = np.asarray(a["k"]), np.asarray(scan["k"])
        if np.allclose(k_scan, k_declared, atol=0.1):
            outcome = 0  # the declared fit's solution and identification
        elif np.allclose(k_scan, k_declared[::-1], atol=0.1):
            outcome = 1  # the same solution with the stars exchanged
        else:
            outcome = 2  # a different solution
        out["scan_outcome"].append(outcome)
    return {k: np.asarray(v) for k, v in out.items()}


def conventions() -> dict[str, np.ndarray]:
    """fig02: Gaia's velocities of the example source and its NSS orbit, three ways."""
    import albireo as ab
    from albireo import gaia_dr4

    star = ab.fetch_gaia_dr4(EXAMPLE)
    orbit = star.sb2_orbit
    old = gaia_dr4.NSSOrbit.from_row(orbit.row, ref_epoch=2016.0)
    listed = star.double
    ordered = listed.reordered()
    bjd = np.asarray(listed.bjd, dtype=float)
    out = {
        "bjd": bjd,
        "period": np.array(orbit.period),
        "t_conj": np.array(orbit.t_conj_bjd),
        "flagged": np.array([flag is True for flag in listed.is_reordered]),
    }
    for tag, table in (("listed", listed), ("ordered", ordered)):
        v = np.where(table.valid, np.asarray(table.velocity, dtype=float), np.nan)
        out[f"v_{tag}"] = v
    t = np.linspace(0.0, 1.0, 400) * orbit.period + orbit.t_conj_bjd
    out["curve_t"] = t
    out["curve_2017"] = np.stack([orbit.radial_velocity(t, c) for c in (0, 1)])
    out["curve_2016"] = np.stack([old.radial_velocity(t, c) for c in (0, 1)])
    model_2017 = np.stack([orbit.radial_velocity(bjd, c) for c in (0, 1)])
    model_2016 = np.stack([old.radial_velocity(bjd, c) for c in (0, 1)])

    def rms(v, m):
        r = (v - m)[np.isfinite(v)]
        return float(np.sqrt(np.mean(r**2)))

    out["rms"] = np.array(
        [
            rms(out["v_listed"], model_2017),
            rms(out["v_ordered"], model_2017),
            rms(out["v_ordered"], model_2016),
        ]
    )
    # The values quoted in the docstrings, the tutorial and D77.
    assert abs(out["rms"][0] - 84) < 1 and abs(out["rms"][1] - 0.73) < 0.01, out["rms"]
    assert abs(out["rms"][2] - 91) < 1, out["rms"]
    return out


def example_fit() -> dict[str, np.ndarray]:
    """fig01: the example source disentangled as in the tutorial, and one epoch with its model."""
    import jax.numpy as jnp

    import albireo as ab

    star = ab.fetch_gaia_dr4(EXAMPLE)
    dis = star.disentangler(light=(0.5, 0.5))
    fit = dis.fit()
    d_hat = np.asarray(fit.spectra())
    std = np.asarray(fit.std())
    theta = fit.theta
    problem = dis.model.problem_at(theta)
    velocities = np.asarray(fit.velocities())
    j = int(np.argmax(np.abs(velocities[0] - velocities[1])))
    group_index, row = next(
        (g, group.epoch_indices.index(j))
        for g, group in enumerate(problem.groups)
        if j in group.epoch_indices
    )
    group = problem.groups[group_index]
    linear = np.asarray(ab.forward.apply_model(problem, jnp.asarray(d_hat))[group_index][row])
    r = np.asarray(group.r[row])
    base = np.asarray(group.base)
    good = np.asarray(group.w[row]) > 0
    epoch = dis.dataset[j]
    assert epoch.wave.shape == base.shape, "the epoch is not the group's native grid"
    out = {
        "grid": np.asarray(dis.grid.wave),
        "spectra": d_hat[:2],
        "std": std[:2],
        "wave": np.asarray(epoch.wave),
        "flux": np.where(good, epoch.flux, np.nan),
        "model": np.where(good, r * (base + linear), np.nan),
        "meta": np.array([j, epoch.bjd, *velocities[:, j], fit.z_rms]),
        # The orbit's velocities are about the centre of mass, so the component spectra
        # keep the systemic velocity.
        "gamma": np.array(star.sb2_orbit.center_of_mass_velocity),
    }
    return out


def identity_curves() -> dict[str, np.ndarray]:
    """fig06 (a): the phase distance between the two conjunctions against e, per omega."""
    from albireo.kepler import t_conj_from_t_peri

    ecc = np.linspace(0.0, 0.95, 191)
    omegas = np.radians([0.0, 45.0, 75.0])
    sep = np.empty((omegas.size, ecc.size))
    for i, w in enumerate(omegas):
        for k, e in enumerate(ecc):
            a = float(t_conj_from_t_peri(0.0, period=1.0, ecc=e, omega=w))
            b = float(t_conj_from_t_peri(0.0, period=1.0, ecc=e, omega=w + math.pi))
            phase = (b - a) % 1.0
            sep[i, k] = min(phase, 1.0 - phase)
    # The value quoted in the docstring and D77: 0.019 P at e = 0.9, omega = 0.
    at = float(np.interp(0.9, ecc, sep[0]))
    assert abs(at - 0.0187) < 5e-4, at
    return {"ecc": ecc, "omega_deg": np.degrees(omegas), "sep": sep}


def compute(records_dir: Path) -> None:
    records = load_records(records_dir)
    arrays: dict[str, np.ndarray] = {}
    for prefix, block in (
        ("src_", per_source(records)),
        ("conv_", conventions()),
        ("fit_", example_fit()),
        ("id_", identity_curves()),
    ):
        arrays.update({prefix + k: v for k, v in block.items()})
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE / "arrays.npz", **arrays)
    print(f"arrays written to {CACHE / 'arrays.npz'}")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _names(a) -> list[str]:
    return [NAMES[int(s)] for s in a["src_sid"]]


def fig01_spectra(a: dict, theme: dict):
    plt = _mpl()
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(9.2, 5.6), sharex=True, gridspec_kw={"height_ratios": (1.0, 1.25)}
    )
    blue, orange = theme["series"][0], theme["series"][1]
    _j, _bjd, v1, v2, z = a["fit_meta"]
    top.plot(a["fit_wave"], a["fit_flux"], color=theme["neutral"], lw=1.0, label="observed")
    top.plot(a["fit_wave"], a["fit_model"], color=theme["ink"], lw=0.9, label="model")
    top.set_title(
        f"One epoch of HD 127029, lines {abs(v2 - v1):.0f} km/s apart (about the centre of "
        f"mass: primary {v1:+.0f}, secondary {v2:+.0f} km/s)".replace("-", "\u2212")
    )
    top.set_ylabel("normalised flux")
    top.legend(loc="lower left", ncols=2)
    grid, d, s = a["fit_grid"], a["fit_spectra"], a["fit_std"]
    offset = (0.0, -0.55)
    for i, (name, colour, soft) in enumerate(
        (("primary", blue, theme["soft"]), ("secondary", orange, theme["softer"]))
    ):
        y = 1.0 + d[i] + offset[i]
        bottom.fill_between(grid, y - s[i], y + s[i], color=soft, lw=0, alpha=0.9)
        bottom.plot(grid, y, color=colour, lw=0.9)
        bottom.text(
            grid[-1], 1.0 + offset[i] + 0.06, name, color=theme["ink"], ha="right", va="bottom"
        )
    gamma = float(a["fit_gamma"])
    bottom.set_title(
        "Disentangled component spectra, at the systemic velocity "
        f"(NSS \u03b3 = {gamma:+.1f} km/s; band: one standard deviation)".replace("-", "\u2212")
    )
    bottom.set_ylabel(f"flux (secondary offset by {offset[1]:.2f})".replace("-", "\u2212"))
    bottom.set_xlabel("vacuum wavelength [Å], barycentric frame")
    bottom.set_xlim(grid[0], grid[-1])
    fig.text(
        0.995,
        0.005,
        f"Gaia DR4 {EXAMPLE}; AR(1) noise, light fractions 0.5/0.5; z RMS {z:.2f}",
        ha="right",
        va="bottom",
        fontsize=7,
        color=theme["muted"],
    )
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    return fig


def fig02_conventions(a: dict, theme: dict):
    plt = _mpl()
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.6), sharey=True)
    period, t0 = float(a["conv_period"]), float(a["conv_t_conj"])
    phase = ((a["conv_bjd"] - t0) / period) % 1.0
    curve_phase = ((a["conv_curve_t"] - t0) / period) % 1.0
    sort = np.argsort(curve_phase)
    titles = (
        "(a) As listed",
        "(b) is_reordered applied",
        "(c) As (b), periastron from J2016.0",
    )
    flagged = a["conv_flagged"]
    panels = (
        (a["conv_v_listed"], a["conv_curve_2017"]),
        (a["conv_v_ordered"], a["conv_curve_2017"]),
        (a["conv_v_ordered"], a["conv_curve_2016"]),
    )
    for n, (ax, title, (v, curve), rms) in enumerate(
        zip(axes, titles, panels, a["conv_rms"], strict=True)
    ):
        if n == 0:
            for c in (0, 1):
                ax.plot(
                    phase[flagged],
                    v[c][flagged],
                    "o",
                    ms=9.0,
                    mfc="none",
                    mec=theme["ink"],
                    mew=0.9,
                    label=f"is_reordered true ({int(flagged.sum())} transits)" if c == 0 else None,
                )
        for c, (colour, name) in enumerate(
            ((theme["series"][0], "primary"), (theme["series"][1], "secondary"))
        ):
            ax.plot(curve_phase[sort], curve[c][sort], color=colour, lw=1.1, alpha=0.9)
            ax.plot(
                phase,
                v[c],
                "o",
                ms=4.0,
                mfc=colour,
                mec=theme["surface"],
                mew=0.8,
                label=f"{name}, Gaia",
            )
        quoted = f"{rms:.2f}" if rms < 10 else f"{rms:.0f}"
        ax.set_title(f"{title}\nrms {quoted} km/s")
        ax.set_xlabel("phase from the primary's superior conjunction")
        ax.set_xlim(0, 1)
    axes[0].set_ylabel("radial velocity [km/s]")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower left", ncols=3, fontsize=7.5, bbox_to_anchor=(0.01, 0.04)
    )
    fig.text(
        0.995,
        0.005,
        "HD 127029 (Gaia DR4 1605384768664712320): rvs_epoch_parameters_double against "
        "nss_two_body_orbit (lines)",
        ha="right",
        va="bottom",
        fontsize=7,
        color=theme["muted"],
    )
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    return fig


def fig03_nss(a: dict, theme: dict):
    plt = _mpl()
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.0, 4.2))
    x = a["src_sep_max"] / C_OVER_R
    k, ke, kn, kne = a["src_k"], a["src_k_err"], a["src_k_nss"], a["src_k_nss_err"]
    pull = (k - kn) / np.hypot(ke, kne)
    diff = np.abs(k - kn)
    names = _names(a)
    for ax in (left, right):
        ax.axvline(3.0, color=theme["neutral"], lw=0.9, ls="--")
        ax.axvspan(0.0, 3.0, color=theme["band"], lw=0, zorder=0)
        ax.set_xlim(0, 11.2)
        ax.set_xlabel(
            "largest separation of the lines at the observed transits\n"
            f"on the NSS orbit [c/R = {C_OVER_R:.1f} km/s]"
        )
    for level in (-2.0, 2.0):
        left.axhline(level, color=theme["neutral"], lw=0.8, ls=":")
    left.axhline(0.0, color=theme["neutral"], lw=0.8)
    shown = a["src_sid"] != 5257316501780040192  # HD 84759: sigma_K2 of 558 km/s
    offsets = {0: -0.09, 1: 0.09}
    for c, (colour, label) in enumerate(
        ((theme["series"][0], "primary"), (theme["series"][1], "secondary"))
    ):
        for ax, y, use in ((left, pull[:, c], shown), (right, diff[:, c], np.ones_like(shown))):
            for converged in (True, False):
                m = use & (a["src_converged"] == converged)
                ax.plot(
                    x[m] + offsets[c],
                    y[m],
                    "o",
                    ms=6.0,
                    mfc=colour if converged else theme["surface"],
                    mec=colour,
                    mew=1.4,
                    ls="none",
                    label=(label if converged else f"{label}, fit at step cap"),
                )
    left.set_ylabel(r"$(K - K_\mathrm{NSS})\,/\,\sigma_\mathrm{combined}$")
    left.set_title("(a) Difference in combined standard errors")
    left.set_ylim(-10.5, 8.5)
    right.set_yscale("log")
    right.set_ylim(2e-3, 30)
    right.set_ylabel(r"$|K - K_\mathrm{NSS}|$ [km/s]")
    right.set_title("(b) Absolute difference")
    right.text(
        1.5,
        3e-3,
        "lines never more\nthan ~2 c/R apart",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color=theme["muted"],
    )
    left.text(10.9, 2.15, "±2", ha="right", va="bottom", fontsize=7.5, color=theme["muted"])
    index = {name: i for i, name in enumerate(names)}
    # (name, component, panel, side): one label per point that lies outside the bulk.
    for name, c, ax, side in (
        ("HD 15064", 1, left, 1),
        ("BD+68 545A", 1, left, 1),
        ("BD+68 545A", 0, left, 1),
        ("HD 29202", 0, left, 1),
        ("HD 29202", 1, left, 1),
        ("OU Ser", 1, left, -1),
        ("OU Ser", 0, left, -1),
        ("BD+68 545A", 1, right, 1),
        ("HD 15064", 1, right, 1),
        ("HD 29202", 1, right, -1),
        ("HD 84759", 1, right, 1),
        ("OU Ser", 0, right, -1),
    ):
        i = index[name]
        y = (pull if ax is left else diff)[i, c]
        ax.annotate(
            name + (" (contact)" if name == "OU Ser" and ax is left and c == 1 else ""),
            (x[i] + offsets[c] + 0.22 * side, y),
            ha="left" if side > 0 else "right",
            va="center",
            fontsize=7.5,
            color=theme["ink"],
        )
    handles, labels = left.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower left", ncols=4, fontsize=7.5, bbox_to_anchor=(0.01, 0.075)
    )
    fig.text(
        0.995,
        0.005,
        "AR(1) noise model, conjunction declared about the NSS one. The Laplace check fails "
        "for HD 84759 (\u03c3_K2 = 558 km/s, left out of a),\nHD 339241 and TYC 7315-979-1, "
        "whose differences in standard errors are indicative only",
        ha="right",
        va="bottom",
        fontsize=7,
        color=theme["muted"],
    )
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    return fig


def fig04_ground(a: dict, theme: dict):
    plt = _mpl()
    rows = []
    index = {int(s): i for i, s in enumerate(a["src_sid"])}
    for sid in (
        1605384768664712320,
        1067685718250692352,
        3253902412120215936,
        1348044175263408384,
        4951246446383399040,
    ):
        k1, e1, k2, e2, _ref = GROUND[sid]
        for c, (kg, eg) in enumerate(((k1, e1), (k2, e2))):
            if not math.isfinite(kg):
                continue
            i = index[sid]
            rows.append(
                (
                    f"{NAMES[sid]}  K{c + 1}" + ("  (SB1)" if sid == 4951246446383399040 else ""),
                    a["src_k"][i, c] - kg,
                    a["src_k_err"][i, c],
                    a["src_k_nss"][i, c] - kg,
                    a["src_k_nss_err"][i, c],
                    eg,
                )
            )
    sub_marker = {
        NAMES[sid]: float(a["src_k_err"][index[sid], 0])
        for sid in (1067685718250692352, 4951246446383399040)
    }
    i = index[CONTACT]
    k1, _e1, k2, _e2, _ref = GROUND[CONTACT]
    ou_ser = (
        abs(a["src_k"][i, 0] - k1),
        abs(a["src_k"][i, 1] - k2),
        abs(a["src_k_nss"][i, 0] - k1),
        abs(a["src_k_nss"][i, 1] - k2),
    )
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    y = np.arange(len(rows))[::-1].astype(float)
    ax.axvline(0.0, color=theme["neutral"], lw=0.8)
    for yi, (_label, da, sa, dn, sn, eg) in zip(y, rows, strict=True):
        if math.isfinite(eg):
            ax.add_patch(
                plt.Rectangle((-eg, yi - 0.32), 2 * eg, 0.64, color=theme["faint"], lw=0, zorder=0)
            )
        ax.errorbar(
            dn,
            yi - 0.14,
            xerr=sn,
            fmt="o",
            color=theme["series"][1],
            ms=5.5,
            elinewidth=1.2,
            capsize=0,
        )
        ax.errorbar(
            da,
            yi + 0.14,
            xerr=sa,
            fmt="o",
            color=theme["series"][0],
            ms=5.5,
            elinewidth=1.2,
            capsize=0,
        )
    ax.set_yticks(y, [r[0] for r in rows])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(r"$K - K_\mathrm{ground}$ [km/s]")
    ax.set_title("Semi-amplitudes against orbits from ground-based spectra")
    ax.plot([], [], "o", color=theme["series"][0], label="albireo, DR4 epoch spectra")
    ax.plot([], [], "o", color=theme["series"][1], label="NSS solution")
    ax.add_patch(
        plt.Rectangle((0, 0), 0, 0, color=theme["faint"], label="ground-based \u00b11\u03c3")
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.13), ncols=3, fontsize=7.5)
    fig.text(
        0.995,
        0.005,
        "TX Her (1970) has no errors. Errors smaller than the markers: albireo HD 79968 K1 "
        f"{sub_marker['HD 79968']:.2f}, HD 15064 K1 {sub_marker['HD 15064']:.2f} km/s.\n"
        f"Left out: the contact binary OU Ser (albireo {ou_ser[0]:.1f} and {ou_ser[1]:.1f}, "
        f"NSS {ou_ser[2]:.1f} and {ou_ser[3]:.1f} km/s off)",
        ha="right",
        va="bottom",
        fontsize=7,
        color=theme["muted"],
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.subplots_adjust(bottom=0.24)
    return fig


def fig05_noise(a: dict, theme: dict):
    plt = _mpl()
    names = _names(a)
    order = np.argsort(a["src_grvs"])[::-1]
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.4, 4.6), sharey=True)
    y = np.arange(order.size, dtype=float)
    blue, orange = theme["series"][0], theme["series"][1]
    predicted = math.sqrt(NOISE_VARIANCE_RATIO)
    # Panel (a) compares two noise models, not the two stars: ink and neutral, not blue and
    # orange, so that the colours keep one meaning across the figure set.
    ar1_colour, diag_colour = theme["ink"], theme["neutral"]
    left.axvline(1.0, color=ar1_colour, lw=0.9, ls="--")
    left.axvline(predicted, color=diag_colour, lw=0.9, ls="--")
    for yi, i in zip(y, order, strict=True):
        za, zd = a["src_z_ar1"][i], a["src_z_diag"][i]
        left.plot([zd, za], [yi, yi], color=theme["faint"], lw=2.0, zorder=1)
        for z, colour, marker, converged in (
            (za, ar1_colour, "o", a["src_converged"][i]),
            (zd, diag_colour, "s", a["src_converged_diag"][i]),
        ):
            left.plot(
                z,
                yi,
                marker,
                ms=6,
                mfc=colour if converged else theme["surface"],
                mec=colour,
                mew=1.3,
                zorder=2,
            )
    left.set_yticks(y, [f"{names[i]}  ({a['src_grvs'][i]:.1f})" for i in order])
    left.grid(axis="y", visible=False)
    left.set_xlabel("residual z-score RMS")
    left.set_title("(a) Residuals")
    left.text(1.004, y[-1] + 0.9, "1", ha="left", va="bottom", fontsize=7.5, color=theme["ink"])
    left.text(
        predicted + 0.004,
        y[-1] + 0.9,
        f"{predicted:.2f} predicted",
        ha="left",
        va="bottom",
        fontsize=7.5,
        color=theme["ink"],
    )
    left.set_ylim(-0.7, y[-1] + 1.6)
    left.plot([], [], "o", color=ar1_colour, label="AR(1), errors \u00d7 0.85")
    left.plot([], [], "s", color=diag_colour, label="diagonal, published errors")
    left.plot([], [], "o", mfc=theme["surface"], mec=theme["ink"], mew=1.3, label="fit at step cap")
    left.legend(loc="lower right", fontsize=7.5)
    right.axvline(0.0, color=theme["neutral"], lw=0.8)
    ratio = 100.0 * (a["src_k_err_diag"] / a["src_k_err"] - 1.0)
    valid = a["src_laplace"] & a["src_laplace_diag"]
    for yi, i in zip(y, order, strict=True):
        if not valid[i]:
            if not a["src_laplace"][i] and not a["src_laplace_diag"][i]:
                which = "both fits"
            elif not a["src_laplace"][i]:
                which = "AR(1) fit"
            else:
                which = "diagonal fit"
            right.text(
                0.6,
                yi,
                f"Laplace check fails ({which})",
                ha="left",
                va="center",
                fontsize=7,
                color=theme["muted"],
            )
            continue
        for c, (colour, dy) in enumerate(((blue, 0.12), (orange, -0.12))):
            right.plot(ratio[i, c], yi + dy, "D", color=colour, ms=5)
    right.plot([], [], "D", color=blue, label="primary")
    right.plot([], [], "D", color=orange, label="secondary")
    right.legend(loc="upper left", fontsize=7.5)
    right.set_xlabel(r"$\sigma_K$(diagonal) / $\sigma_K$(AR(1)) $-$ 1 [%]")
    right.set_title("(b) Standard errors of K")
    right.grid(axis="y", visible=False)
    fig.text(
        0.995,
        0.005,
        "Sources by G_RVS (in brackets). Predicted diagonal RMS: sqrt(0.726) = 0.85, the measured "
        "noise variance over the published one",
        ha="right",
        va="bottom",
        fontsize=7,
        color=theme["muted"],
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def fig06_identity(a: dict, theme: dict):
    plt = _mpl()
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(10.0, 4.2), gridspec_kw={"width_ratios": (1.15, 1.0)}
    )
    # The distance is the same at omega, omega + 180, -omega and 180 - omega.
    for i, w in enumerate(a["id_omega_deg"]):
        label = "ω = 0° or 180°" if w == 0 else f"ω = ±{w:.0f}° or 180° ± {w:.0f}°"
        left.plot(a["id_ecc"], a["id_sep"][i], color=theme["ramp"][i], lw=1.6, label=label)
    left.axhline(0.1, color=theme["neutral"], lw=0.9, ls="--")
    left.text(
        0.02,
        0.108,
        "window ±0.05 P above, ± half the distance below",
        fontsize=7.5,
        color=theme["muted"],
        va="bottom",
    )
    shown = a["src_ecc"] <= 0.95
    left.plot(
        a["src_ecc"][shown],
        a["src_conj_sep"][shown],
        "o",
        ms=5.0,
        mfc=theme["ink"],
        mec=theme["surface"],
        mew=0.8,
        ls="none",
        clip_on=False,
        zorder=3,
        label="validation sources (NSS e, ω)",
    )
    left.plot(0.9, 0.0187, "o", ms=4.5, color=theme["ramp"][0], clip_on=False, zorder=3)
    left.annotate(
        "0.019 P at e = 0.9, ω = 0",
        (0.9, 0.0187),
        xytext=(0.42, 0.02),
        fontsize=7.5,
        color=theme["ink"],
        arrowprops={"arrowstyle": "-", "color": theme["muted"], "lw": 0.8},
    )
    left.set_xlim(0, 0.95)
    left.set_ylim(0, 0.53)
    left.set_xlabel("eccentricity")
    left.set_ylabel("phase distance between the two conjunctions")
    left.set_title("(a) The declared conjunction window")
    left.legend(loc="upper right", fontsize=7.5)

    names = _names(a)
    order = np.argsort(a["src_k_ratio"])
    y = np.arange(order.size, dtype=float)
    overlap = (1 - K_RANGE) / (1 + K_RANGE)
    inside = 1 / (1 + K_RANGE)
    right.axvspan(inside, 1.0, color=theme["band"], lw=0, zorder=0)
    right.axvline(overlap, color=theme["neutral"], lw=0.9, ls=":")
    right.axvline(inside, color=theme["neutral"], lw=0.9, ls="--")
    right.text(
        inside + 0.01,
        y[0] - 0.4,
        "exchanged K inside\nthe ±30% ranges",
        fontsize=7.5,
        color=theme["muted"],
        va="top",
    )
    right.text(
        overlap + 0.01,
        y[0] - 0.4,
        "ranges\noverlap",
        fontsize=7.5,
        color=theme["muted"],
        va="top",
        ha="left",
    )
    # The scan's outcome against the declared fit. Blue and orange mean primary and
    # secondary elsewhere, so the outcomes are told apart by marker.
    outcomes = (
        ("o", theme["neutral"], "scan: the declared fit's solution"),
        ("D", theme["ink"], "scan: the same solution, stars exchanged"),
        ("X", theme["ink"], "scan: a different solution"),
    )
    for yi, i in zip(y, order, strict=True):
        marker, colour, _label = outcomes[int(a["src_scan_outcome"][i])]
        right.plot(
            a["src_k_ratio"][i],
            yi,
            marker,
            ms=6.5,
            mfc=colour,
            mec=theme["surface"],
            mew=0.8,
        )
    right.set_yticks(y, [names[i] for i in order])
    right.grid(axis="y", visible=False)
    right.set_xlim(0.15, 1.02)
    right.set_ylim(y[0] - 1.6, y[-1] + 0.6)
    right.set_xlabel(r"$K_\mathrm{smaller} / K_\mathrm{larger}$ (NSS)")
    right.set_title("(b) Where the phase scan can exchange the stars")
    for marker, colour, label in outcomes:
        right.plot([], [], marker, ms=6.5, color=colour, mec=theme["surface"], label=label)
    right.legend(
        loc="center left",
        fontsize=7.5,
        frameon=True,
        facecolor=theme["surface"],
        edgecolor=theme["surface"],
        framealpha=1.0,
    )
    fig.text(
        0.995,
        0.005,
        "(a) HD 84759 (e = 0.991, 0.002 P) lies off the axis; six near-circular sources overlap "
        "at e < 0.02. (b) HD 127029 (0.99) was also\nexchanged by the phase scan in the first "
        "pipeline run",
        ha="right",
        va="bottom",
        fontsize=7,
        color=theme["muted"],
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


FIGURES = (
    ("fig01-spectra", fig01_spectra),
    ("fig02-conventions", fig02_conventions),
    ("fig03-nss", fig03_nss),
    ("fig04-ground", fig04_ground),
    ("fig05-noise", fig05_noise),
    ("fig06-identity", fig06_identity),
)


def draw_all() -> None:
    plt = _mpl()
    a = dict(np.load(CACHE / "arrays.npz"))
    OUT.mkdir(parents=True, exist_ok=True)
    for mode, theme in THEMES.items():
        with plt.rc_context(style(theme)):
            for name, draw in FIGURES:
                fig = draw(a, theme)
                path = OUT / f"{name}-{mode}.png"
                fig.savefig(path, dpi=150)
                plt.close(fig)
                print(f"wrote {path.relative_to(REPO)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--figures-only", action="store_true", help="redraw from the cache")
    parser.add_argument("--records", type=Path, default=CACHE / "records")
    args = parser.parse_args()
    if not args.figures_only:
        compute(args.records)
    draw_all()


if __name__ == "__main__":
    main()
