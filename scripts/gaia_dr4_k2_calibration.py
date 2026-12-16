"""Calibrate the faint-companion scan on Gaia DR4 epoch spectra with trials that depart from it.

``detection_limit`` draws its trials from the scan's own assumptions unless told otherwise
(``albireo.calibrate``, design record D79). This script measures what the departures do on
RVS epoch spectra: on the single-lined source Gaia DR4 1826385849976147840 of
``scripts/gaia_dr4_k2_scan.py``, and on 30 SB1 sources whose spectra test whether a null
distribution has the size it claims. The record is in ``docs/benchmarks.md``, "Gaia DR4:
the faint-companion calibration with trials that depart from the scan (2026-12-16)".

The scan is declared as in ``scripts/gaia_dr4_k2_scan.py``: the published flux errors with
the diagonal noise model, light fractions 0.9 and 0.1, both components with the primary's
smoothness weights from a one-star fit, K1 and the orbit of that fit, trial K2 from 2 to
120 km/s. The static configuration adds a free spectrum at constant velocity to both models
(``nebular=True``), with the same weights.

Trial configurations (the ``draw_*`` arguments of ``detection_limit``):

- ``white``: the default, white noise at the published errors and the posterior-mean
  templates of the no-companion fit;
- ``dr4``: the noise measured on DR4 spectra, 0.85 of the published errors and AR(1) with
  a lag-one coefficient of 0.24 (``gaia_dr4.ERROR_SCALE``, ``gaia_dr4.NOISE_CORRELATION``);
- ``dr4_posterior``: ``dr4`` with the templates drawn from the posterior of that fit;
- ``dr4_k1`` and ``dr4_k1_marginal``: ``dr4`` with the injected K1 drawn about the fitted
  value with the standard deviation that the spectra give (0.98 km/s on the reference), the
  scan holding K1 or marginalizing it with that standard deviation;
- ``static_dr4_mean`` and ``static_dr4_posterior``: the static configuration with
  ``dr4`` noise and the two kinds of template.

The reference source is calibrated in every configuration with 100 companion-free trials
and 30 trials at each of five light fractions, the companion's K2 drawn uniformly from 10
to 34 km/s (34.4 km/s is the largest K2 that the mass function allows for a primary of
3.86 solar masses). Each SB1 control is scanned in the plain and the static configuration
and drawn 20 times without a companion in ``white``, ``dr4``, ``dr4_posterior`` and the two
static configurations, with one seed per source shared by its configurations.

``SB1_CONTROLS`` are the SB1 solutions with a published K1 of at least 20 km/s (21.6 to
48.0) and e below 0.1 among the 3000 rows that the archive returned on 2026-12-16 for the
query of ``scripts/gaia_dr4_k2_scan.py`` (``SB1_QUERY``), after its other cuts; the first
eleven are that script's controls.

Usage::

    python scripts/gaia_dr4_k2_calibration.py run        # every record, about 3 h
    python scripts/gaia_dr4_k2_calibration.py summary    # the numbers of the benchmark section
    python scripts/gaia_dr4_k2_calibration.py figures    # docs/reports/gaia-dr4/figures/fig08-*

``run`` keeps the records it finds in ``.cache/gaia_dr4_k2_calibration/`` (``--force``
recomputes them) and reads the reference record of ``scripts/gaia_dr4_k2_scan.py`` for the
standard deviation of K1.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gaia_dr4_k2_scan as study

REPO = study.REPO
CACHE = REPO / ".cache" / "gaia_dr4_k2_calibration"
OUT = study.OUT

SB1_CONTROLS = (
    *study.SB1_CONTROLS,
    2005034808470704000,
    1868727699132794112,
    430678915063839616,
    2026563070028983424,
    1972795130369206528,
    421807776069738112,
    3012602387697124608,
    2180534319004164224,
    2001118073178781568,
    543785293950497152,
    1972892853764227072,
    887862477017329664,
    2032119555119207936,
    5235479994722785536,
    2919613356444037376,
    2224965373415928704,
    3317344439202044672,
    529815311528247552,
    4309189242690573696,
)
K2_RANGE = (10.0, 34.0)
ELL2_LADDER = (0.02, 0.05, 0.08, 0.12, 0.2)
N_NULL_REFERENCE = 100
N_TRIALS_REFERENCE = 30
N_NULL_CONTROL = 20
SEED_REFERENCE = 1
CONTROL_CONFIGS = ("white", "dr4", "dr4_posterior", "static_dr4_mean", "static_dr4_posterior")


def _dr4() -> dict:
    g = study._gaia()
    return {"draw_noise_scale": g.ERROR_SCALE, "draw_noise_correlation": g.NOISE_CORRELATION}


def configs(k1_sd: float) -> dict[str, dict]:
    """Trial configurations: ``static``, ``scan_k1_sigma`` and the ``draw_*`` arguments.

    Every configuration names all three of ``draw_noise_scale``, ``draw_noise_correlation``
    and ``draw_templates``, since on a Gaia DR4 dataset their defaults are those of
    ``dr4_posterior`` (``GaiaDR4Dataset.calibration_draws``, D79).
    """
    white = {"draw_noise_scale": None, "draw_noise_correlation": None}
    dr4 = _dr4()
    mean = {"draw_templates": "mean"}
    posterior = {"draw_templates": "posterior"}
    return {
        "white": {"static": False, **white, **mean},
        "dr4": {"static": False, **dr4, **mean},
        "dr4_posterior": {"static": False, **dr4, **posterior},
        "dr4_k1": {"static": False, **dr4, **mean, "draw_k1_sigma": k1_sd},
        "dr4_k1_marginal": {
            "static": False,
            **dr4,
            **mean,
            "draw_k1_sigma": k1_sd,
            "scan_k1_sigma": k1_sd,
        },
        "static_dr4_mean": {"static": True, **dr4, **mean},
        "static_dr4_posterior": {"static": True, **dr4, **posterior},
    }


def _static_arguments(dataset, fit: dict) -> dict:
    """The arguments of ``k2_scan`` and ``detection_limit`` in the static configuration."""
    import albireo as ab

    g = study._gaia()
    root = math.sqrt(fit["ecc"])
    return {
        "orbit": {
            "period": fit["period"],
            "t_conj": fit["t_conj"],
            "secosw": root * math.cos(fit["omega"]),
            "sesinw": root * math.sin(fit["omega"]),
        },
        "k1": fit["k1"],
        "k2_grid": study.K2_GRID,
        "light_fractions": (1.0 - study.LIGHT2, study.LIGHT2),
        "lsf_sigma_v": {g.INSTRUMENT: g.default_lsf_sigma_kms()},
        "prior": ab.SmoothnessPrior(tau=np.full(3, fit["tau"]), eta=np.full(3, fit["eta"])),
        "v_rel_max_kms": (fit["k1"] + 140.0) * (1.0 + fit["ecc"]) + 10.0,
        "nebular": True,
        "nebular_v_kms": 0.0,
    }


def calibrate(dataset, fit: dict, config: dict, **kwargs):
    """``detection_limit`` of one configuration."""
    import albireo as ab

    config = dict(config)
    static = config.pop("static")
    scan_k1_sigma = config.pop("scan_k1_sigma", None)
    if static:
        grid = study.declaration(dataset, fit).grid
        return ab.detection_limit(
            grid, dataset, **_static_arguments(dataset, fit), **config, **kwargs
        )
    return study.declaration(dataset, fit, k1_sigma=scan_k1_sigma).detection_limit(
        **config, **kwargs
    )


def _limit_record(limit) -> dict:
    record = {
        name: np.asarray(getattr(limit, name)).tolist()
        for name in (
            "ell2_grid",
            "null_peaks",
            "null_k2_peaks",
            "signal_peaks",
            "signal_k2_peaks",
            "signal_k2_true",
            "threshold",
            "completeness",
            "localization",
            "ell2_limit",
            "k2_tolerance",
        )
    }
    record["completeness_interval"] = limit.completeness_interval().tolist()
    record["localization_interval"] = limit.localization_interval().tolist()
    record["summary"] = limit.summary()
    return record


def run_reference(name: str, config: dict, force: bool) -> None:
    import albireo as ab

    path = CACHE / "reference" / f"{name}.json"
    if path.is_file() and not force:
        return
    start = time.perf_counter()
    fit = json.loads((study.CACHE / "reference.json").read_text(encoding="utf-8"))["fit"]
    dataset = ab.fetch_gaia_dr4(study.REFERENCE).dataset(error_scale=1.0)
    limit = calibrate(
        dataset,
        fit,
        config,
        k2_true=K2_RANGE,
        ell2_grid=np.asarray(ELL2_LADDER),
        n_null=N_NULL_REFERENCE,
        n_trials=N_TRIALS_REFERENCE,
        seed=SEED_REFERENCE,
    )
    record = _limit_record(limit)
    record["wall_s"] = time.perf_counter() - start
    study._save(path, record)
    print(f"reference {name}: {record['wall_s']:.0f} s", flush=True)


def run_control(source_id: int, k1_sd: float, force: bool) -> None:
    import albireo as ab

    path = CACHE / "controls" / f"{source_id}.json"
    if path.is_file() and not force:
        return
    start = time.perf_counter()
    source = ab.fetch_gaia_dr4(source_id)
    dataset = source.dataset(error_scale=1.0)
    fit = study.fit_one_star(source, dataset)
    plain = study.declaration(dataset, fit).scan()
    grid = study.declaration(dataset, fit).grid
    static = ab.k2_scan(grid, dataset, **_static_arguments(dataset, fit))
    record = {
        "source_id": str(source_id),
        "meta": study._meta(source),
        "fit": fit,
        "D": np.asarray(plain.detection).tolist(),
        "D_static": np.asarray(static.detection).tolist(),
        "nulls": {},
    }
    seed = source_id % (2**31 - 1)
    every = configs(k1_sd)
    for name in CONTROL_CONFIGS:
        limit = calibrate(
            dataset,
            fit,
            every[name],
            k2_true=34.0,
            ell2_grid=np.asarray([0.05]),
            n_null=N_NULL_CONTROL,
            n_trials=1,
            seed=seed,
        )
        record["nulls"][name] = {
            "peaks": np.asarray(limit.null_peaks).tolist(),
            "k2": np.asarray(limit.null_k2_peaks).tolist(),
        }
    record["wall_s"] = time.perf_counter() - start
    study._save(path, record)
    print(f"control {source_id}: {record['wall_s']:.0f} s", flush=True)


def command_run(args) -> None:
    study._gaia().prefetch([study.REFERENCE, *SB1_CONTROLS], double=False)
    reference = json.loads((study.CACHE / "reference.json").read_text(encoding="utf-8"))
    k1_sd = float(reference["k1_sd_spectra"])
    for name, config in configs(k1_sd).items():
        run_reference(name, config, args.force)
    for source_id in SB1_CONTROLS:
        run_control(source_id, k1_sd, args.force)


# -- the summary ----------------------------------------------------------------------------


def _load():
    reference = {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((CACHE / "reference").glob("*.json"))
    }
    controls = {
        sid: json.loads((CACHE / "controls" / f"{sid}.json").read_text(encoding="utf-8"))
        for sid in SB1_CONTROLS
        if (CACHE / "controls" / f"{sid}.json").is_file()
    }
    if len(controls) < len(SB1_CONTROLS):
        print(f"(records of {len(controls)} of {len(SB1_CONTROLS)} controls)")
    return reference, controls


def p_value(d: float, null: np.ndarray) -> float:
    """``(1 + #{null >= d}) / (N + 1)``, the false-alarm probability of ``calibrate``."""
    return float((1 + np.count_nonzero(np.asarray(null) >= d)) / (len(null) + 1))


def likely_companions(controls: dict) -> set[int]:
    """The rule of ``gaia_dr4_k2_scan.py``: D above every DR4-like draw by more than 10."""
    return {
        sid for sid, r in controls.items() if max(r["D"]) > max(r["nulls"]["dr4"]["peaks"]) + 10.0
    }


def control_p_values(controls: dict) -> dict[str, np.ndarray]:
    """p-value of each clean control's peak D in each configuration of its own draws."""
    clean = [sid for sid in controls if sid not in likely_companions(controls)]
    out = {}
    for name in CONTROL_CONFIGS:
        key = "D_static" if name.startswith("static") else "D"
        out[name] = np.asarray(
            [
                p_value(max(controls[sid][key]), controls[sid]["nulls"][name]["peaks"])
                for sid in clean
            ]
        )
    return out


def command_summary(args) -> None:
    from scipy.stats import binom
    from scipy.stats import chi2 as chi2_dist

    from albireo.calibrate import _binomial_interval

    reference, controls = _load()
    scan = json.loads((study.CACHE / "reference.json").read_text(encoding="utf-8"))
    d_plain = max(scan["scan"]["D"])
    d_static = max(scan["static"]["equal"]["D"])
    print(f"== reference: D plain {d_plain:.2f}, D static {d_static:.2f}")
    for name, r in reference.items():
        null = np.asarray(r["null_peaks"])
        d = d_static if name.startswith("static") else d_plain
        print(
            f"{name:22s} threshold {r['threshold']:7.2f}; null median {np.median(null):6.2f} "
            f"max {null.max():6.2f}; p of the data {p_value(d, null):.4f}; tolerance "
            f"{r['k2_tolerance']:.1f}; limit {r['ell2_limit']:.4f}; {r['wall_s']:.0f} s"
        )
        k2 = np.asarray(r["null_k2_peaks"])
        print(
            f"   null peaks at K2 = 2: {np.mean(k2 == 2.0):.2f}, "
            f"at K2 >= 10: {np.mean(k2 >= 10):.2f}"
        )
        for ell, comp, ci, loc, li in zip(
            r["ell2_grid"],
            r["completeness"],
            r["completeness_interval"],
            r["localization"],
            r["localization_interval"],
            strict=True,
        ):
            print(
                f"   ell2 {ell:.2f}: completeness {comp:.3f} ({ci[0]:.2f}-{ci[1]:.2f}), "
                f"localized {loc:.3f} ({li[0]:.2f}-{li[1]:.2f})"
            )
        true = np.asarray(r["signal_k2_true"])
        peak = np.asarray(r["signal_k2_peaks"])
        detected = np.asarray(r["signal_peaks"]) > r["threshold"]
        error = (peak - true)[detected]
        if error.size:
            print(
                f"   detected trials: K2 at peak minus injected, median {np.median(error):.1f}, "
                f"16-84% {np.percentile(error, 16):.1f} to {np.percentile(error, 84):.1f} km/s; "
                f"{int(np.sum(peak[detected] > K2_RANGE[1] + r['k2_tolerance']))} of "
                f"{error.size} peak more than the tolerance above the largest injected K2"
            )
        counts = [
            f"{round(c * N_TRIALS_REFERENCE)}/{round(lo * N_TRIALS_REFERENCE)}"
            for c, lo in zip(r["completeness"], r["localization"], strict=True)
        ]
        print(
            f"   row: {np.sum(np.asarray(r['null_peaks']) >= d)} of {null.size} null peaks at "
            f"or above the data; detected/localized by rung {' '.join(counts)}; null peaks "
            f"at K2 = 2: {int(np.sum(k2 == 2.0))}"
        )
        print("   " + r["summary"])
    print("== SB1 controls")
    likely = likely_companions(controls)
    print("likely companions:", sorted(likely))
    for sid, r in controls.items():
        f = r["fit"]
        ps = [
            p_value(max(r["D_static" if n.startswith("static") else "D"]), r["nulls"][n]["peaks"])
            for n in CONTROL_CONFIGS
        ]
        print(
            f"{sid} K1 {f['k1']:.1f} P {f['period']:.2f} D {max(r['D']):7.2f} "
            f"static {max(r['D_static']):7.2f} | p "
            + " ".join(f"{p:.2f}" for p in ps)
            + (" likely companion" if sid in likely else "")
        )
    pv = control_p_values(controls)
    n = next(iter(pv.values())).size
    floor = 1.0 / (N_NULL_CONTROL + 1)
    print(f"clean controls: {n}; p floor {floor:.4f}")
    # Under a valid null the rank of the data among its N draws is uniform, so p takes each
    # value (1 + j) / (N + 1), j = 0..N, with probability 1 / (N + 1).
    values = (1.0 + np.arange(N_NULL_CONTROL + 1)) / (N_NULL_CONTROL + 1)
    print(
        f"expected under a valid null: {floor * n:.1f} at the floor, "
        f"{np.mean(values <= 0.25) * n:.1f} with p <= 0.25, {np.mean(values >= 0.75) * n:.1f} "
        f"with p >= 0.75, median p {np.median(values):.2f}"
    )
    shares = np.asarray(
        [
            np.mean(values <= 0.25),
            np.mean((values > 0.25) & (values < 0.75)),
            np.mean(values >= 0.75),
        ]
    )
    for name, p in pv.items():
        k = int(np.count_nonzero(p <= floor + 1e-12))
        lo, hi = _binomial_interval(np.asarray([k]), n, 0.95)[0]
        observed = np.asarray(
            [np.sum(p <= 0.25), np.sum((p > 0.25) & (p < 0.75)), np.sum(p >= 0.75)]
        )
        chi2 = float(np.sum((observed - n * shares) ** 2 / (n * shares)))
        print(
            f"{name:22s} p at the floor {k} of {n} ({lo:.2f}-{hi:.2f}; P(>= {k}) "
            f"{binom.sf(k - 1, n, floor):.3f}); p <= 0.25: {observed[0]}; p >= 0.75: "
            f"{observed[2]}; median p {np.median(p):.2f}; three-bin chi2 {chi2:.1f}, "
            f"P {chi2_dist.sf(chi2, 2):.1e}"
        )
    for name in CONTROL_CONFIGS:
        key = "D_static" if name.startswith("static") else "D"
        offsets = [
            max(r[key]) - np.median(r["nulls"][name]["peaks"])
            for sid, r in controls.items()
            if sid not in likely
        ]
        print(f"{name:22s} real peak minus null median: median {np.median(offsets):.2f}")
    clean = [sid for sid in controls if sid not in likely]
    for name, p in pv.items():
        at_floor = [str(sid) for sid, value in zip(clean, p, strict=True) if value <= floor + 1e-12]
        print(f"{name:22s} at the floor: {', '.join(at_floor) or 'none'}")
    k1 = [r["fit"]["k1"] for r in controls.values()]
    period = [r["fit"]["period"] for r in controls.values()]
    print(
        f"controls: K1 fit {min(k1):.1f} to {max(k1):.1f} km/s, P {min(period):.2f} to "
        f"{max(period):.2f} d"
    )
    published = [r["fit"]["nss"]["k1"] for r in controls.values()]
    print(f"controls: published K1 {min(published):.1f} to {max(published):.1f} km/s")
    # The differences that the prose quotes.
    offsets = {
        name: np.median(
            [
                max(r["D_static" if name.startswith("static") else "D"])
                - np.median(r["nulls"][name]["peaks"])
                for sid, r in controls.items()
                if sid not in likely
            ]
        )
        for name in ("dr4", "dr4_posterior")
    }
    medians = {name: np.median(r["null_peaks"]) for name, r in reference.items()}
    print(
        f"reference: posterior lowers the median null peak by "
        f"{medians['dr4'] - medians['dr4_posterior']:.2f} (plain) and "
        f"{medians['static_dr4_mean'] - medians['static_dr4_posterior']:.2f} (static); "
        f"K1 draws change the threshold by "
        f"{reference['dr4_k1']['threshold'] - reference['dr4']['threshold']:+.2f} and the "
        f"median by {medians['dr4_k1'] - medians['dr4']:+.2f}; K1 marginalization takes "
        f"{reference['dr4_k1_marginal']['wall_s'] / reference['dr4_k1']['wall_s']:.1f} times "
        f"as long; reference K1 {scan['fit']['k1']:.2f}"
    )
    print(
        f"controls: posterior changes the median offset by "
        f"{offsets['dr4_posterior'] - offsets['dr4']:.2f}"
    )


# -- the figure -----------------------------------------------------------------------------


def figure(reference, controls, theme):
    import matplotlib.pyplot as plt

    blue, orange, green = theme["series"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    ax = axes[0]
    for name, color, label in (
        ("white", theme["neutral"], "white, published errors"),
        ("dr4", blue, "DR4-like noise"),
        ("static_dr4_posterior", orange, "static spectrum, DR4-like, posterior"),
    ):
        r = reference[name]
        ell = 100.0 * np.asarray(r["ell2_grid"])
        comp = np.asarray(r["completeness"])
        ci = np.asarray(r["completeness_interval"])
        ax.errorbar(
            ell,
            comp,
            yerr=[comp - ci[:, 0], ci[:, 1] - comp],
            color=color,
            marker="o",
            ms=5,
            lw=1.6,
            capsize=2,
            label=label,
        )
        ax.plot(ell, r["localization"], color=color, marker="s", ms=5, lw=1.2, ls="--")
    ax.plot([], [], color=theme["muted"], marker="o", lw=1.6, label="detected")
    ax.plot(
        [], [], color=theme["muted"], marker="s", lw=1.2, ls="--", label="detected and localized"
    )
    ax.axhline(0.95, color=theme["muted"], lw=0.8, ls=":")
    ax.set_xlabel("injected companion light fraction $\\ell_2$ (%)")
    ax.set_ylabel("fraction of 30 injected trials")
    ax.set_ylim(-0.03, 1.03)
    ax.set_title("(a) Completeness on Gaia DR4 1826385849976147840")
    ax.legend(loc="upper left")
    ax = axes[1]
    r = reference["dr4"]
    tol = float(r["k2_tolerance"])
    ax.fill_between([0, 40], [-tol, 40 - tol], [tol, 40 + tol], color=theme["band"], lw=0)
    ax.plot([0, 40], [0, 40], color=theme["muted"], lw=0.8)
    detected = np.asarray(r["signal_peaks"]) > r["threshold"]
    for i, color in ((3, theme["neutral"]), (4, blue)):
        ell = 100.0 * r["ell2_grid"][i]
        true = np.asarray(r["signal_k2_true"])[i][detected[i]]
        peak = np.asarray(r["signal_k2_peaks"])[i][detected[i]]
        ax.plot(
            true,
            peak,
            ls="none",
            marker="o",
            ms=5,
            color=color,
            label=f"detected at $\\ell_2$ = {ell:.0f}%",
        )
    ax.set_xlim(8, 36)
    ax.set_ylim(0, 142)
    ax.set_xlabel("injected $K_2$ (km/s)")
    ax.set_ylabel("trial $K_2$ at the peak of D (km/s)")
    ax.set_title("(b) Where the detected trials peak, DR4-like noise")
    ax.legend(loc="upper center", ncol=2)
    ax = axes[2]
    pv = control_p_values(controls)
    for name, color, label in (
        ("white", theme["neutral"], "white, published errors"),
        ("dr4", blue, "DR4-like noise"),
        ("dr4_posterior", green, "DR4-like, posterior templates"),
        ("static_dr4_posterior", orange, "static spectrum, DR4-like, posterior"),
    ):
        p = np.sort(pv[name])
        ax.step(
            np.concatenate([[0.0], p]),
            np.arange(p.size + 1) / p.size,
            where="post",
            color=color,
            lw=1.8,
            label=label,
        )
    ax.plot([0, 1], [0, 1], color=theme["muted"], lw=0.8, ls=":")
    n = next(iter(pv.values())).size
    ax.set_xlabel("p-value of the peak D among its 20 companion-free draws")
    ax.set_ylabel(f"cumulative fraction of {n} SB1 controls")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_title("(c) The null on SB1 controls")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def command_figures(args) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    reference, controls = _load()
    OUT.mkdir(parents=True, exist_ok=True)
    for mode, theme in study.THEMES.items():
        with plt.rc_context(study.style(theme)):
            fig = figure(reference, controls, theme)
            path = OUT / f"fig08-k2-calibration-{mode}.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            print(f"wrote {path.relative_to(REPO)}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="compute every record")
    run.add_argument("--force", action="store_true", help="recompute existing records")
    commands.add_parser("summary", help="print the numbers of the benchmark section")
    commands.add_parser("figures", help="draw the figure in a light and a dark rendering")
    args = parser.parse_args(argv)
    {"run": command_run, "summary": command_summary, "figures": command_figures}[args.command](args)


if __name__ == "__main__":
    main()
