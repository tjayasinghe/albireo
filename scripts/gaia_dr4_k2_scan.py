"""Run the faint-companion scan (K2 scan) on Gaia DR4 epoch spectra and calibrate it.

The scan of ``albireo.scan.k2_scan`` is run on the RVS epoch spectra of one single-lined
source, Gaia DR4 1826385849976147840 (an AstroSpectroSB1 solution with P = 164.4 d around a
giant whose mass function implies a companion of at least 5 solar masses), and on two sets
of control sources, with the configuration varied one element at a time. The record is in
``docs/benchmarks.md``, "Gaia DR4: the faint-companion scan on a single-lined source and
controls (2026-12-16)".

Configuration common to every scan: the published flux errors as they are and the diagonal
noise model (``error_scale=1``), the RVS width of ``gaia_dr4.default_lsf_sigma_kms()``, the
model grid of the ``Disentangler`` declaration, light fractions 0.9 and 0.1, and the
smoothness weights of both components equal to the primary's ML-II values from a
one-component fit of the same spectra. The orbit and K1 are those of that fit (the period
within ten published errors of the NSS value, the conjunction within 0.1 P, K within a
factor 0.5 to 1.5, e held at 0 where the published e is below 0.03 and fitted otherwise).

The reference source is scanned with:

- the declared variants of ``Disentangler.scan()``: K1 held or marginalized, K1 and the
  ephemeris taken from the NSS solution, the companion's curvature weight multiplied by
  100 and by 0.1, the light fractions 0.95/0.05 and 0.7/0.3, the transits with deblended
  CCD spectra left out, and two masks (the diffuse interstellar band at 8621 A and the
  three Ca II lines);
- the companion moving with the primary instead of against it (negative K2), and a grid in
  (K1, K2) on which each model takes its own best K1;
- a static free component in both models (``k2_scan(nebular=True)``);
- companion-free resimulations through the dataset's own operators
  (``albireo.resimulate`` of the one-component fit) with three noise models: white noise at
  the published errors (the noise that ``detection_limit`` drew by default on 2026-12-16),
  white noise at 0.85 of them,
  and the noise measured on DR4 spectra (0.85 of the published errors, AR(1) with a
  lag-one coefficient of 0.24; ``gaia_dr4.ERROR_SCALE``, ``gaia_dr4.NOISE_CORRELATION``),
  and once without noise;
- ``Disentangler.detection_limit()`` with 100 companion-free trials and 30 trials at each of
  six injected light fractions, the companion injected at K2 = 34 km/s.

Controls. ``SB1_CONTROLS``: every SB1 solution with a published K1 of at least 37 km/s
(37.1 to 48.0) and e below 0.1 among the 3000 rows that the archive returned on 2026-12-16
for the query of ``select`` (G_RVS 11.0 to 12.0, an RVS template of 6500 to 8000 K; TOP 3000
without an ordering, so a repeated query can return other rows), after the cuts of
``select``: mass function below 0.1 solar masses, no double-lined transit, ``vbroad`` 15 to
50 km/s, template log g up to 3.5, 28 to 55 transits, P from 5 to 1000 d. Each is fitted,
scanned on both tracks, and resimulated 20 times with white and with DR4-like noise.
``CONSTANT_CONTROLS``: twelve sources without an orbital solution and with
``rv_chisq_pvalue`` above 0.5, of the 40 that the constant-star query of ``select`` returns,
chosen by the score in ``select``; each is fitted as a star at rest at the reference's
ephemeris and scanned with K1 = 0 and K2 from 2 to 170 km/s, which covers the reference's
relative velocities.

Usage::

    python scripts/gaia_dr4_k2_scan.py select     # the archive queries of the controls
    python scripts/gaia_dr4_k2_scan.py run        # every record, about 22 min
    python scripts/gaia_dr4_k2_scan.py summary    # the numbers of the benchmark section
    python scripts/gaia_dr4_k2_scan.py figures    # docs/reports/gaia-dr4/figures/fig07-k2-scan-*

``run`` keeps the records it finds in ``.cache/gaia_dr4_k2_scan/`` (``--force`` recomputes
them) and fetches the sources through the Gaia DR4 cache of ``albireo.gaia_dr4``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
CACHE = REPO / ".cache" / "gaia_dr4_k2_scan"
OUT = REPO / "docs" / "reports" / "gaia-dr4" / "figures"

REFERENCE = 1826385849976147840
SB1_CONTROLS = (
    2275550643532523648,
    2062263181791235456,
    3126119713364141056,
    997183241676053632,
    4484380030988100608,
    3154400045782584192,
    3101382724662243584,
    4049636019671611136,
    4323212139129526016,
    2213468368739513344,
    2060567773534301184,
)
CONSTANT_CONTROLS = (
    1978079451967533312,
    1750967461168383488,
    257529129588587008,
    1824083953691367552,
    408404836704270592,
    201495714932559104,
    263571461374374528,
    1037541743685641472,
    1396980444222399104,
    251819296984630528,
    535264804689367808,
    424973995903395328,
)

M1_REFERENCE = 3.86  # solar masses: nssvet's estimate of the primary of REFERENCE
K2_GRID = np.arange(2.0, 120.1, 2.0)
K2_STATIC_STAR = np.arange(2.0, 170.1, 2.0)
LIGHT2 = 0.1
K2_INJECT = 34.0
ELL2_LADDER = (0.01, 0.02, 0.03, 0.05, 0.08, 0.12)
N_NULL_REFERENCE = 30
N_NULL_CONTROL = 20
MASKS = {
    "dib_8621": [(8612.0, 8630.0)],
    "ca_ii": [(8492.0, 8504.0), (8536.0, 8548.0), (8656.0, 8668.0)],
}
CONSTANT_QUERY = """
SELECT TOP 40 r.source_id, r.grvs_mag, r.rv_template_teff, r.rv_template_logg,
       r.rv_chisq_pvalue, r.rv_nb_transits, r.vbroad, r.rv_amplitude_robust
FROM gaiadr4.all_source_rvs AS r
JOIN gaiadr4.all_source_flags AS f ON f.source_id = r.source_id
LEFT JOIN gaiadr4.nss_two_body_orbit AS o ON o.source_id = r.source_id
WHERE f.has_epoch_rvs = 3 AND r.grvs_mag BETWEEN 11.3 AND 11.8
  AND r.rv_template_teff BETWEEN 6500 AND 8000 AND r.rv_template_logg <= 3.0
  AND r.rv_chisq_pvalue > 0.5 AND r.rv_nb_transits BETWEEN 30 AND 50
  AND r.vbroad BETWEEN 15 AND 50 AND r.fraction_double_lined = 0
  AND o.source_id IS NULL
ORDER BY r.source_id
"""
SB1_QUERY = """
SELECT TOP 3000 o.source_id, o.solution_type, o.period, o.eccentricity,
       o.semi_amplitude_primary, r.grvs_mag, r.rv_template_teff, r.rv_template_logg,
       r.rv_nb_transits, r.vbroad, r.fraction_double_lined
FROM gaiadr4.nss_two_body_orbit AS o
JOIN gaiadr4.all_source_rvs AS r ON r.source_id = o.source_id
WHERE o.solution_type = 'SB1' AND r.grvs_mag BETWEEN 11.0 AND 12.0
  AND r.rv_template_teff BETWEEN 6500 AND 8000 AND o.semi_amplitude_primary BETWEEN 10 AND 70
"""


# -- set-up ---------------------------------------------------------------------------


def _gaia():
    from albireo import gaia_dr4

    return gaia_dr4


def _lsf():
    import albireo as ab

    g = _gaia()
    return {g.INSTRUMENT: ab.LSF(g.default_lsf_sigma_kms())}


def _meta(source) -> dict:
    info = source.info
    return {
        "grvs": info.get("grvs_mag"),
        "teff": info.get("rv_template_teff"),
        "logg": info.get("rv_template_logg"),
        "vbroad": info.get("vbroad"),
        "n_transits": int(source.spectra.n_transits),
        "n_deblended": int(np.sum(np.asarray(source.spectra.deblended_ccds) > 0)),
    }


def _single_lined(source):
    return next(o for o in source.orbits if o.solution_type in ("SB1", "AstroSpectroSB1"))


def fit_one_star(source, dataset, *, at_rest_at=None) -> dict:
    """ML-II fit of one star: its orbit, K1 and smoothness weights.

    ``at_rest_at=(period, t_conj)`` fits a star at rest (K = 0) at that ephemeris, which
    leaves only the smoothness weights to fit.
    """
    import albireo as ab

    if at_rest_at is not None:
        period, t_conj = at_rest_at
        orbit = ab.Orbit(
            period=ab.Fixed(period), t_conj=ab.Fixed(t_conj), ecc=ab.Fixed(0.0), k=ab.Fixed([0.0])
        )
        nss = None
    else:
        orb = _single_lined(source)
        p, k, tc, e = orb.period, orb.semi_amplitude_primary, orb.t_conj_bjd, orb.ecc
        width = max(10.0 * orb.period_error, 1e-4 * p)
        free_e = e > 0.03
        orbit = ab.Orbit(
            period=ab.Between(p - width, p + width, start_at=p),
            k=ab.Between([0.5 * k], [1.5 * k], start_at=[k]),
            t_conj=ab.Between(tc - 0.1 * p, tc + 0.1 * p, start_at=tc),
            ecc=ab.Between(0.0, min(0.6, e + 0.2), start_at=max(e, 0.02))
            if free_e
            else ab.Fixed(0.0),
            omega=float(orb.omega) if free_e else None,
        )
        nss = {
            "period": float(p),
            "period_error": float(orb.period_error),
            "k1": float(k),
            "k1_error": float(orb.errors.get("semi_amplitude_primary", math.nan)),
            "ecc": float(e),
            "t_conj": float(tc),
            "solution_type": orb.solution_type,
        }
    dis = ab.Disentangler(
        dataset,
        components=[ab.Star("primary", light=1.0)],
        orbit=orbit,
        lsf=_lsf(),
        noise_correlation=None,
    )
    fit = dis.fit()
    theta = fit.theta
    return {
        "period": float(np.asarray(theta["period"])),
        "t_conj": float(np.asarray(theta["t_conj"])),
        "k1": float(np.asarray(theta["k"])[0]),
        "ecc": float(np.asarray(theta.get("ecc", 0.0))),
        "omega": float(np.asarray(theta.get("omega", 0.0))),
        "tau": float(fit.hyper["primary"]["tau"]),
        "eta": float(fit.hyper["primary"]["eta"]),
        "summary": fit.summary(),
        "nss": nss,
    }


def declaration(
    dataset,
    fit: dict,
    *,
    k1=None,
    k1_sigma=None,
    period=None,
    t_conj=None,
    tau2=None,
    light2=LIGHT2,
    k2_grid=K2_GRID,
):
    """The two-star declaration of the scan, with one element changed where given."""
    import albireo as ab

    k1 = fit["k1"] if k1 is None else float(k1)
    ecc = fit["ecc"]
    return ab.Disentangler(
        dataset,
        components=[
            ab.Star(
                "primary",
                light=1.0 - light2,
                smoothness=ab.Smoothness(tau0=fit["tau"], eta0=fit["eta"]),
            ),
            ab.Star(
                "companion",
                light=light2,
                smoothness=ab.Smoothness(
                    tau0=fit["tau"] if tau2 is None else tau2, eta0=fit["eta"]
                ),
            ),
        ],
        orbit=ab.Orbit(
            period=ab.Fixed(fit["period"] if period is None else float(period)),
            t_conj=ab.Fixed(fit["t_conj"] if t_conj is None else float(t_conj)),
            ecc=ab.Fixed(ecc),
            omega=ab.Fixed(fit["omega"]) if ecc > 0.0 else None,
            k=[
                ab.Fixed(k1) if k1_sigma is None else ab.Known(k1, float(k1_sigma)),
                ab.Scanned(np.asarray(k2_grid, dtype=float)),
            ],
        ),
        lsf=_lsf(),
        noise_correlation=None,
    )


class Models:
    """The scan's two marginal models, built directly so that any trial K can be evaluated.

    ``static`` adds a free component at rest to both, as ``k2_scan(nebular=True)`` does.
    The prior is the declaration's; the velocity budget covers every trial used here.
    """

    def __init__(self, dataset, fit: dict, *, static: bool = False, k_reach: float = 140.0):
        import jax.numpy as jnp

        import albireo as ab

        g = _gaia()
        self.fit = fit
        self.grid = declaration(dataset, fit).grid
        n = 3 if static else 2
        tau = np.full(n, fit["tau"])
        eta = np.full(n, fit["eta"])
        null_index = [0, 2] if static else [0]
        common = {
            "lsf_sigma_v": {g.INSTRUMENT: g.default_lsf_sigma_kms()},
            "v_rel_max_kms": (fit["k1"] + k_reach) * (1.0 + fit["ecc"]) + 10.0,
            "nebular": static,
            "nebular_v_kms": 0.0,
        }
        self.model = ab.MarginalOrbitModel(
            self.grid,
            dataset,
            light_fractions=np.asarray([1.0 - LIGHT2, LIGHT2]),
            prior=ab.SmoothnessPrior(tau=tau, eta=eta),
            **common,
        )
        self.null = ab.MarginalOrbitModel(
            self.grid,
            dataset,
            light_fractions=np.ones(1),
            prior=ab.SmoothnessPrior(tau=tau[null_index], eta=eta[null_index]),
            **common,
        )
        root = math.sqrt(fit["ecc"])
        self.orbit = {
            "period": jnp.asarray(fit["period"]),
            "t_conj": jnp.asarray(fit["t_conj"]),
            "secosw": jnp.asarray(root * math.cos(fit["omega"])),
            "sesinw": jnp.asarray(root * math.sin(fit["omega"])),
        }
        self.static = static

    def surfaces(self, k1s, k2s, z=None):
        """Log-likelihoods ``(n_k1, n_k2)`` of the two-star model and ``(n_k1,)`` of the null."""
        import jax.numpy as jnp

        import albireo as ab

        k1s, k2s = np.atleast_1d(k1s).astype(float), np.atleast_1d(k2s).astype(float)
        pairs = np.stack([np.repeat(k1s, k2s.size), np.tile(k2s, k1s.size)], axis=1)
        ll = self.model.log_likelihood_sweep(
            self.orbit,
            {"k": jnp.asarray(pairs)},
            problem=None if z is None else ab.with_data(self.model.problem, z),
        )
        ll_null = self.null.log_likelihood_sweep(
            self.orbit,
            {"k": jnp.asarray(k1s[:, None])},
            problem=None if z is None else ab.with_data(self.null.problem, z),
        )
        return np.asarray(ll).reshape(k1s.size, k2s.size), np.asarray(ll_null)

    def detection(self, k2s, z=None) -> np.ndarray:
        """D at the fitted K1 on the trial K2; a negative K2 moves the companion with the star."""
        ll, ll_null = self.surfaces([self.fit["k1"]], k2s, z)
        return 2.0 * (ll[0] - ll_null[0])

    def null_draws(self, k2s, n: int, seed: int, noise: str) -> np.ndarray:
        """D on ``n`` companion-free resimulations of the one-star (plus static) fit.

        ``noise``: ``"white"`` (the published errors), ``"white_085"`` (0.85 of them),
        ``"dr4"`` (0.85 of them, AR(1) 0.24) or ``"none"`` (one draw at 1e-4 of them).
        """
        import jax.numpy as jnp

        import albireo as ab

        g = _gaia()
        k1 = self.fit["k1"]
        fit = self.null.marginal({**self.orbit, "k": jnp.asarray([k1])})
        d_hat = np.asarray(fit.d_hat)
        zero = np.zeros_like(d_hat[0])
        rows = [d_hat[0], zero] + ([d_hat[1]] if self.static else [])
        at = self.model.problem_at({**self.orbit, "k": jnp.asarray([k1, 30.0])})
        base = ab.with_light_fractions(at, jnp.asarray([1.0, 0.0]))
        problem = {
            "white": base,
            "white_085": ab.with_jitter(base, g.ERROR_SCALE),
            "dr4": ab.with_ar1(ab.with_jitter(base, g.ERROR_SCALE), g.NOISE_CORRELATION),
            "none": ab.with_jitter(base, 1e-4),
        }[noise]
        rng = np.random.default_rng(seed)
        out = []
        for _ in range(1 if noise == "none" else n):
            drawn = ab.resimulate(problem, np.stack(rows), seed=int(rng.integers(2**31 - 1)))
            out.append(self.detection(k2s, [group.z for group in drawn.groups]))
        return np.asarray(out)


def _curve(result) -> dict:
    return {
        "k2": np.asarray(result.k2_grid).tolist(),
        "D": np.asarray(result.detection).tolist(),
        "k2_peak": float(result.k2_peak),
        "k1_peak": float(result.k1_peak),
    }


def _runs(wave, z, *, level: float = 2.0) -> list[list[float]]:
    """Wavelength intervals where ``|z|`` exceeds ``level``, with the extreme z in each."""
    index = np.flatnonzero(np.abs(z) > level)
    if index.size == 0:
        return []
    out = []
    for run in np.split(index, np.flatnonzero(np.diff(index) > 2) + 1):
        peak = run[np.argmax(np.abs(z[run]))]
        out.append([float(wave[run[0]]), float(wave[run[-1]]), float(z[peak])])
    return out


def _save(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1), encoding="utf-8")


# -- the reference source ---------------------------------------------------------------


def run_reference(force: bool) -> None:
    import albireo as ab

    path = CACHE / "reference.json"
    if path.is_file() and not force:
        return
    start = time.perf_counter()
    source = ab.fetch_gaia_dr4(REFERENCE)
    dataset = source.dataset(error_scale=1.0)
    fit = fit_one_star(source, dataset)
    nss = fit["nss"]
    record = {"source_id": str(REFERENCE), "meta": _meta(source), "fit": fit}

    base = declaration(dataset, fit).scan()
    record["scan"] = _curve(base)

    # K1 from the spectra: the curvature of the one-star marginal likelihood over the
    # Gauss-Hermite nodes of a wide prior.
    wide = declaration(dataset, fit, k1_sigma=nss["k1_error"]).scan()
    nodes, ll_null = np.asarray(wide.k1_grid), np.asarray(wide.log_likelihood_null_grid)
    c = np.polyfit(nodes - nodes.mean(), ll_null, 2)
    record["k1_sd_spectra"] = float(math.sqrt(-1.0 / (2.0 * c[0])))

    deblended = np.asarray(source.spectra.deblended_ccds) > 0
    clean = [int(t) for t, bad in zip(source.spectra.transit_id, deblended, strict=True) if not bad]
    variants = {
        "k1_known_spectra": {"k1_sigma": record["k1_sd_spectra"]},
        "k1_known_nss": {"k1_sigma": nss["k1_error"]},
        "k1_nss": {"k1": nss["k1"]},
        "k1_plus_2": {"k1": fit["k1"] + 2.0},
        "ephemeris_nss": {"period": nss["period"], "t_conj": nss["t_conj"]},
        "t_conj_plus_2d": {"t_conj": fit["t_conj"] + 2.0},
        "companion_tau_x100": {"tau2": fit["tau"] * 100.0},
        "companion_tau_x0.1": {"tau2": fit["tau"] / 10.0},
        "light_0.05": {"light2": 0.05},
        "light_0.3": {"light2": 0.3},
    }
    record["variants"] = {}
    for name, change in variants.items():
        result = declaration(dataset, fit, **change).scan()
        record["variants"][name] = _curve(result)
        if name == "companion_tau_x0.1":
            wave = np.asarray(declaration(dataset, fit).grid.wave)
            inside = (wave > 8462.0) & (wave < 8698.0)
            z = np.asarray(result.companion) / np.asarray(result.companion_std)
            record["rough_component"] = {
                "k2": float(result.k2_peak),
                "n_pixels": int(inside.sum()),
                "n_above_3": int(np.sum(np.abs(z[inside]) > 3.0)),
                "runs_above_2": _runs(wave[inside], z[inside]),
            }
    for name, mask in MASKS.items():
        result = declaration(source.dataset(error_scale=1.0, mask=mask), fit).scan()
        record["variants"][f"mask_{name}"] = _curve(result)
    result = declaration(source.dataset(error_scale=1.0, transits=clean), fit).scan()
    record["variants"]["no_deblended"] = _curve(result)
    record["variants"]["no_deblended"]["n_transits"] = len(clean)

    models = Models(dataset, fit)
    record["own_models_vs_facade"] = float(
        np.max(np.abs(models.detection(K2_GRID) - np.asarray(base.detection)))
    )
    record["co_moving"] = {"k2": (-K2_GRID).tolist(), "D": models.detection(-K2_GRID).tolist()}
    k1s = fit["k1"] + np.arange(-6.0, 12.1, 1.0)
    k2s = np.concatenate([[2.0], np.arange(5.0, 121.0, 5.0)])
    ll, ll_null = models.surfaces(k1s, k2s)
    record["profile"] = {
        "k1": k1s.tolist(),
        "k2": k2s.tolist(),
        "D": (2.0 * (ll - ll_null.max())).tolist(),
        "k1_null_best": float(k1s[np.argmax(ll_null)]),
    }
    record["nulls"] = {
        noise: models.null_draws(K2_GRID, N_NULL_REFERENCE, seed, noise).tolist()
        for noise, seed in (("white", 11), ("white_085", 12), ("dr4", 13), ("none", 14))
    }

    # A static free component in both models.
    g = _gaia()
    static = {}
    for label, tau_static in (("equal", fit["tau"]), ("rough", fit["tau"] / 10.0)):
        root = math.sqrt(fit["ecc"])
        result = ab.k2_scan(
            models.grid,
            dataset,
            orbit={
                "period": fit["period"],
                "t_conj": fit["t_conj"],
                "secosw": root * math.cos(fit["omega"]),
                "sesinw": root * math.sin(fit["omega"]),
            },
            k1=fit["k1"],
            k2_grid=K2_GRID,
            light_fractions=(1.0 - LIGHT2, LIGHT2),
            lsf_sigma_v={g.INSTRUMENT: g.default_lsf_sigma_kms()},
            prior=ab.SmoothnessPrior(
                tau=np.asarray([fit["tau"], fit["tau"], tau_static]),
                eta=np.full(3, fit["eta"]),
            ),
            v_rel_max_kms=(fit["k1"] + 140.0) * (1.0 + fit["ecc"]) + 10.0,
            nebular=True,
        )
        static[label] = _curve(result)
    with_static = Models(dataset, fit, static=True)
    static["own_models_vs_k2_scan"] = float(
        np.max(np.abs(with_static.detection(K2_GRID) - np.asarray(static["equal"]["D"])))
    )
    static["bootstrap"] = {
        noise: with_static.null_draws(K2_GRID, 8, seed, noise).tolist()
        for noise, seed in (("white", 21), ("none", 22))
    }
    record["static"] = static
    record["wall_s"] = time.perf_counter() - start
    _save(path, record)
    print(f"reference: {record['wall_s']:.0f} s", flush=True)


def run_limit(force: bool) -> None:
    import albireo as ab

    path = CACHE / "limit.json"
    if path.is_file() and not force:
        return
    start = time.perf_counter()
    source = ab.fetch_gaia_dr4(REFERENCE)
    dataset = source.dataset(error_scale=1.0)
    fit = json.loads((CACHE / "reference.json").read_text(encoding="utf-8"))["fit"]
    # The trials the scan assumes: white noise at the published errors and the posterior
    # mean as the injected primary, the defaults of detection_limit when this study was
    # run. A Gaia DR4 dataset now calls for other trials by default (D79).
    limit = declaration(dataset, fit).detection_limit(
        k2_true=K2_INJECT,
        ell2_grid=np.asarray(ELL2_LADDER),
        n_null=100,
        n_trials=30,
        seed=1,
        draw_noise_scale=None,
        draw_noise_correlation=None,
        draw_templates="mean",
    )
    record = {
        name: np.asarray(getattr(limit, name)).tolist()
        for name in (
            "ell2_grid",
            "null_peaks",
            "signal_peaks",
            "threshold",
            "completeness",
            "ell2_limit",
            "fap_floor",
        )
    }
    record["summary"] = limit.summary()
    record["wall_s"] = time.perf_counter() - start
    _save(path, record)
    print(f"detection limit: {record['wall_s']:.0f} s", flush=True)


# -- the controls ---------------------------------------------------------------------------


def run_sb1_control(source_id: int, force: bool) -> None:
    import albireo as ab

    path = CACHE / "sb1" / f"{source_id}.json"
    if path.is_file() and not force:
        return
    start = time.perf_counter()
    source = ab.fetch_gaia_dr4(source_id)
    dataset = source.dataset(error_scale=1.0)
    fit = fit_one_star(source, dataset)
    models = Models(dataset, fit)
    seed = source_id % (2**31 - 1)
    record = {
        "source_id": str(source_id),
        "meta": _meta(source),
        "fit": fit,
        "D": models.detection(K2_GRID).tolist(),
        "co_moving": models.detection(-K2_GRID).tolist(),
        "nulls": {
            noise: models.null_draws(K2_GRID, N_NULL_CONTROL, seed + i, noise).tolist()
            for i, noise in enumerate(("white", "dr4", "none"))
        },
    }
    record["wall_s"] = time.perf_counter() - start
    _save(path, record)
    print(f"SB1 control {source_id}: {record['wall_s']:.0f} s", flush=True)


def run_constant_control(source_id: int, reference_fit: dict, force: bool) -> None:
    import albireo as ab

    path = CACHE / "constant" / f"{source_id}.json"
    if path.is_file() and not force:
        return
    source = ab.fetch_gaia_dr4(source_id)
    dataset = source.dataset(error_scale=1.0)
    fit = fit_one_star(
        source, dataset, at_rest_at=(reference_fit["period"], reference_fit["t_conj"])
    )
    result = declaration(dataset, fit, k2_grid=K2_STATIC_STAR).scan()
    _save(path, {"source_id": str(source_id), "meta": _meta(source), "fit": fit, **_curve(result)})
    print(f"constant control {source_id} done", flush=True)


def command_run(args) -> None:
    _gaia().prefetch([REFERENCE, *SB1_CONTROLS, *CONSTANT_CONTROLS], double=False)
    run_reference(args.force)
    run_limit(args.force)
    for source_id in SB1_CONTROLS:
        run_sb1_control(source_id, args.force)
    reference_fit = json.loads((CACHE / "reference.json").read_text(encoding="utf-8"))["fit"]
    for source_id in CONSTANT_CONTROLS:
        run_constant_control(source_id, reference_fit, args.force)


def command_select(args) -> None:
    """The two archive queries of the controls and the selection applied to their rows."""
    g = _gaia()
    rows = g._tap(CONSTANT_QUERY, timeout=900.0)

    def score(row):
        return (
            abs(float(row["rv_template_teff"]) - 7000.0) / 250.0
            + abs(float(row["vbroad"]) - 30.0) / 8.0
            + abs(int(row["rv_nb_transits"]) - 38) / 6.0
            + abs(float(row["grvs_mag"]) - 11.54) / 0.15
        )

    kept = [
        row
        for row in rows
        if 6750 <= float(row["rv_template_teff"]) <= 7750
        and 18 <= float(row["vbroad"]) <= 45
        and 32 <= int(row["rv_nb_transits"]) <= 48
        and float(row["rv_amplitude_robust"]) < 60
    ]
    print("constant stars:", [int(row["source_id"]) for row in sorted(kept, key=score)[:12]])
    rows = g._tap(SB1_QUERY, timeout=900.0)

    def mass_function(row):
        e = float(row["eccentricity"] or 0.0)
        k = float(row["semi_amplitude_primary"])
        return 1.0361e-7 * float(row["period"]) * k**3 * (1.0 - e * e) ** 1.5

    kept = [
        row
        for row in rows
        if mass_function(row) < 0.1
        and not row["fraction_double_lined"]
        and 15 <= float(row["vbroad"] or 0.0) <= 50
        and float(row["rv_template_logg"]) <= 3.5
        and 28 <= int(row["rv_nb_transits"]) <= 55
        and 5 <= float(row["period"]) <= 1000
        and float(row["eccentricity"] or 0.0) < 0.1
        and float(row["semi_amplitude_primary"]) >= 37.0
    ]
    kept.sort(key=lambda row: -float(row["semi_amplitude_primary"]))
    print("SB1 rows returned:", len(rows))
    print("SB1 controls:", [int(row["source_id"]) for row in kept])


# -- the summary ----------------------------------------------------------------------------


def _load():
    reference = json.loads((CACHE / "reference.json").read_text(encoding="utf-8"))
    limit = json.loads((CACHE / "limit.json").read_text(encoding="utf-8"))
    sb1 = {
        sid: json.loads((CACHE / "sb1" / f"{sid}.json").read_text(encoding="utf-8"))
        for sid in SB1_CONTROLS
    }
    constant = {
        sid: json.loads((CACHE / "constant" / f"{sid}.json").read_text(encoding="utf-8"))
        for sid in CONSTANT_CONTROLS
    }
    return reference, limit, sb1, constant


def _at(curve: dict, k2: float) -> float:
    k = np.asarray(curve["k2"])
    return float(np.asarray(curve["D"])[int(np.argmin(np.abs(k - k2)))])


def _peak(curve: dict) -> tuple[float, float]:
    d = np.asarray(curve["D"])
    return float(d.max()), float(np.asarray(curve["k2"])[int(np.argmax(d))])


def likely_companions(sb1: dict) -> set[int]:
    """Controls whose scan peaks inside the grid above every DR4-like null draw by 10 or more."""
    out = set()
    for sid, r in sb1.items():
        d = np.asarray(r["D"])
        if d.max() > np.asarray(r["nulls"]["dr4"]).max() + 10.0:
            out.add(sid)
    return out


def command_summary(args) -> None:
    reference, limit, sb1, constant = _load()
    fit, nss = reference["fit"], reference["fit"]["nss"]
    print("== reference", reference["source_id"], reference["meta"])
    print(
        f"fit: P {fit['period']:.3f} d (NSS {nss['period']:.3f} +- {nss['period_error']:.3f}), "
        f"K1 {fit['k1']:.2f} (NSS {nss['k1']:.2f} +- {nss['k1_error']:.2f}), e {fit['ecc']:.3f}, "
        f"tau {fit['tau']:.3g}, eta {fit['eta']:.3g}; K1 sd from the spectra "
        f"{reference['k1_sd_spectra']:.2f}"
    )
    print([line for line in fit["summary"].splitlines() if "z-score" in line])
    scan = reference["scan"]
    d = np.asarray(scan["D"])
    k2 = np.asarray(scan["k2"])
    plateau = k2[d >= d.max() - 1.0]
    print(
        f"scan: D max {d.max():.2f} at K2 {k2[np.argmax(d)]:.0f}; within 1 of the max for K2 "
        f"{plateau.min():.0f}-{plateau.max():.0f}; D(2) {d[0]:.2f}, D(60) {_at(scan, 60):.2f}, "
        f"D(120) {d[-1]:.2f}; own models vs facade {reference['own_models_vs_facade']:.2e}"
    )
    print("variants (D max, K2 at max, D(2), D(120)):")
    for name, curve in reference["variants"].items():
        peak, at = _peak(curve)
        extra = f" n={curve['n_transits']}" if "n_transits" in curve else ""
        print(
            f"  {name:22s} {peak:7.2f} {at:6.0f} {_at(curve, 2):7.2f} {_at(curve, 120):7.2f}{extra}"
        )
    print("rough component at K2 = 2:", reference["rough_component"])
    var = reference["variants"]
    small = [
        abs(_peak(var[name])[0] - d.max())
        for name in (
            "k1_known_spectra",
            "k1_known_nss",
            "k1_nss",
            "ephemeris_nss",
            "t_conj_plus_2d",
        )
    ]
    print(
        f"derived: D max - D(2) {d.max() - d[0]:.2f}; K1 + 2 raises D max by "
        f"{_peak(var['k1_plus_2'])[0] - d.max():.2f}; the DIB mask lowers it by "
        f"{d.max() - _peak(var['mask_dib_8621'])[0]:.2f}; K1 and ephemeris variants change it "
        f"by at most {max(small):.2f}"
    )
    fm = 1.0361e-7 * nss["period"] * nss["k1"] ** 3 * (1.0 - nss["ecc"] ** 2) ** 1.5
    m2 = M1_REFERENCE
    for _ in range(200):  # fixed point of m2^3 / (m1 + m2)^2 = f(M) at i = 90 deg
        m2 = (fm * (M1_REFERENCE + m2) ** 2) ** (1.0 / 3.0)
    offset = (nss["period"] - fit["period"]) / nss["period_error"]
    print(
        f"NSS e {nss['ecc']:.3f}; fitted P {offset:.2f}"
        f" published errors below NSS; f(M) {fm:.2f}; for M1 = {M1_REFERENCE} M2 >= {m2:.2f} and "
        f"K2 <= {nss['k1'] * M1_REFERENCE / m2:.1f} km/s"
    )
    co = reference["co_moving"]
    dc = np.asarray(co["D"])
    print(
        f"co-moving: D(|K2|=2) {dc[0]:.2f}, min {dc.min():.2f} at |K2| "
        f"{-np.asarray(co['k2'])[np.argmin(dc)]:.0f}, D(|K2|=120) {dc[-1]:.2f}"
    )
    prof = reference["profile"]
    pd = np.asarray(prof["D"])
    i, j = np.unravel_index(np.argmax(pd), pd.shape)
    print(
        f"profile: null best K1 {prof['k1_null_best']:.2f}; two-star best K1 {prof['k1'][i]:.2f} "
        f"at K2 {prof['k2'][j]:.0f}, profile D {pd[i, j]:.2f}"
    )
    nulls = {k: np.asarray(v) for k, v in reference["nulls"].items()}
    for name in ("white", "white_085", "dr4"):
        c = nulls[name]
        peaks = c.max(axis=1)
        rise = c[:, 14] - c[:, 0]
        print(
            f"null {name:9s}: peak D median {np.median(peaks):6.2f}, max {peaks.max():6.2f}; "
            f"D(2) median {np.median(c[:, 0]):6.2f}, max {c[:, 0].max():6.2f}; rise D(30)-D(2) "
            f"max {rise.max():6.2f}; peak at K2 >= 10 in {np.mean(k2[np.argmax(c, 1)] >= 10):.2f}, "
            f"at K2 = 2 in {np.mean(np.argmax(c, 1) == 0):.2f}"
        )
    print(f"null without noise: {np.round(nulls['none'][0][[0, 14, 29, 59]], 2)} at K2 2/30/60/120")
    print(f"real rise D(30)-D(2): {d[14] - d[0]:.2f}; real D(30) {d[14]:.2f}")
    threshold = float(limit["threshold"])
    for name in ("white", "white_085", "dr4"):
        peaks = nulls[name].max(axis=1)
        print(
            f"null {name:9s}: draws above the detection_limit threshold {threshold:.2f}: "
            f"{int(np.sum(peaks > threshold))} of {peaks.size}"
        )
    st = reference["static"]
    for label in ("equal", "rough"):
        peak, at = _peak(st[label])
        print(
            f"static {label}: D max {peak:.2f} at K2 {at:.0f}; D(2) {_at(st[label], 2):.2f}, "
            f"D(30) {_at(st[label], 30):.2f}, D(60) {_at(st[label], 60):.2f}, "
            f"D(120) {_at(st[label], 120):.2f}"
        )
    low = np.asarray(st["equal"]["D"])[np.asarray(st["equal"]["k2"]) <= 34.0]
    print(f"static equal: D from {low.min():.2f} to {low.max():.2f} over K2 2-34")
    print(f"static, own models vs k2_scan: {st['own_models_vs_k2_scan']:.2e}")
    boot = {k: np.asarray(v) for k, v in st["bootstrap"].items()}
    print(
        f"static bootstrap: noise-free {np.round(boot['none'][0][[0, 14, 29, 59]], 2)}; "
        f"white median {np.round(np.median(boot['white'], 0)[[0, 14, 29, 59]], 2)}"
    )
    print("== detection limit")
    print(limit["summary"])
    nul = np.asarray(limit["null_peaks"])
    print(f"detection_limit wall time {limit['wall_s']:.0f} s")
    print(f"null peaks: min {nul.min():.2f} median {np.median(nul):.2f} max {nul.max():.2f}")
    for ell, comp, row in zip(
        limit["ell2_grid"], limit["completeness"], limit["signal_peaks"], strict=True
    ):
        print(f"  ell2 {ell:.2f}: completeness {comp:.3f}, median peak D {np.median(row):.2f}")
    print("== SB1 controls")
    likely = likely_companions(sb1)
    header = "source P K1 (NSS) e n | D max @K2 D(2) co-max | white med max q | dr4 med max q"
    header += " | none D(2)"
    print(header)
    quantiles = {"white": [], "dr4": []}
    offsets = []
    for sid, r in sb1.items():
        f = r["fit"]
        dd = np.asarray(r["D"])
        qs = []
        for name in ("white", "dr4"):
            peaks = np.asarray(r["nulls"][name]).max(axis=1)
            q = float(np.mean(peaks < dd.max()))
            qs.append((np.median(peaks), peaks.max(), q))
            if sid not in likely:
                quantiles[name].append(q)
        if sid not in likely:
            offsets.append(dd[0] - np.median(np.asarray(r["nulls"]["white"])[:, 0]))
        mark = " likely companion" if sid in likely else ""
        print(
            f"{sid} {f['period']:.3f} {f['k1']:.1f} ({f['nss']['k1']:.1f}) {f['ecc']:.3f} "
            f"{r['meta']['n_transits']} | {dd.max():.2f} @{K2_GRID[np.argmax(dd)]:.0f} {dd[0]:.2f} "
            f"{np.max(r['co_moving']):.2f} | {qs[0][0]:.2f} {qs[0][1]:.2f} {qs[0][2]:.2f} | "
            f"{qs[1][0]:.2f} {qs[1][1]:.2f} {qs[1][2]:.2f} | {r['nulls']['none'][0][0]:.2f}{mark}"
        )
    clean = [sid for sid in sb1 if sid not in likely]
    for name, q in quantiles.items():
        q = np.asarray(q)
        print(
            f"clean ({len(clean)}) {name}: above all {int(np.sum(q == 1.0))}, at or above 0.95 "
            f"{int(np.sum(q >= 0.95))}, at or below 0.05 {int(np.sum(q <= 0.05))}"
        )
    print(f"clean: real D(2) minus white-null median D(2): median {np.median(offsets):.2f}")
    print(f"clean: real D(2) max {max(sb1[s]['D'][0] for s in clean):.2f}")
    print(
        f"clean: real D max range {min(max(sb1[s]['D']) for s in clean):.2f} to "
        f"{max(max(sb1[s]['D']) for s in clean):.2f}"
    )
    none_d2 = [sb1[s]["nulls"]["none"][0][0] for s in sb1]
    print(f"noise-free D(2) over all controls: {min(none_d2):.2f} to {max(none_d2):.2f}")
    print("== constant controls")
    window, edge = [], []
    for sid, r in constant.items():
        kk, dd = np.asarray(r["k2"]), np.asarray(r["D"])
        sel = (kk >= 48.0) & (kk <= 167.0)
        window.append(dd[sel].max())
        edge.append(kk[sel][np.argmax(dd[sel])] >= 166.0)
        print(
            f"{sid}: D max in 48-167 {dd[sel].max():.2f} at {kk[sel][np.argmax(dd[sel])]:.0f}; "
            f"D(2) {dd[0]:.2f}; D(170) {dd[-1]:.2f}; meta {r['meta']}"
        )
    print(
        f"window maxima: median {np.median(window):.2f}, "
        f"range {min(window):.2f} to {max(window):.2f}"
    )
    print(f"window maxima at the upper edge of the window (166): {sum(edge)} of {len(edge)}")
    d2 = [r["D"][0] for r in constant.values()]
    print(f"constant D(2) from {min(d2):.2f} to {max(d2):.2f}")


# -- the figure -----------------------------------------------------------------------------

THEMES = {  # as in scripts/build_gaia_dr4_figures.py
    "light": {
        "surface": "#ffffff",
        "ink": "#0b0b0b",
        "muted": "#52514e",
        "grid": "#e6e5e1",
        "neutral": "#9a9892",
        "series": ("#2a78d6", "#eb6834", "#1baf7a"),
        "band": "#e4e3de",
    },
    "dark": {
        "surface": "#1e2129",
        "ink": "#f2f1ee",
        "muted": "#b5b3ad",
        "grid": "#3a3d47",
        "neutral": "#80828c",
        "series": ("#3987e5", "#d95926", "#199e70"),
        "band": "#353945",
    },
}


def style(theme: dict) -> dict:
    """Matplotlib settings of one theme (as in ``scripts/build_gaia_dr4_figures.py``)."""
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
    }


def figure(reference, limit, sb1, theme):
    import matplotlib.pyplot as plt

    blue, orange, green = theme["series"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    threshold = float(limit["threshold"])
    for ax in axes:
        ax.axhline(0.0, color=theme["muted"], lw=0.8)
        ax.axhline(threshold, color=theme["muted"], lw=1.0, ls=(0, (4, 3)))
        ax.set_xlabel("trial companion semi-amplitude $K_2$ (km/s)")
        ax.set_xlim(0, 128)
    ax = axes[0]
    dr4 = np.asarray(reference["nulls"]["dr4"])
    white = np.asarray(reference["nulls"]["white"])
    ax.fill_between(
        K2_GRID,
        dr4.min(axis=0),
        dr4.max(axis=0),
        color=theme["band"],
        lw=0,
        label=f"DR4-like noise: range of {dr4.shape[0]} companion-free draws",
    )
    ax.plot(
        K2_GRID,
        np.median(white, axis=0),
        color=theme["muted"],
        lw=1.2,
        ls=":",
        label=f"white noise at the published errors: median of {white.shape[0]}",
    )
    ax.plot(
        K2_GRID, reference["scan"]["D"], color=blue, lw=2, label="companion against the primary"
    )
    ax.plot(
        K2_GRID, reference["co_moving"]["D"], color=orange, lw=2, label="companion with the primary"
    )
    ax.plot(
        K2_GRID,
        reference["static"]["equal"]["D"],
        color=green,
        lw=2,
        label="against the primary, static component in both models",
    )
    ax.set_ylabel("$D(K_2)$, two stars against one")
    ax.set_title(f"(a) Gaia DR4 {reference['source_id']}")
    ax.legend(loc="upper right")
    ax = axes[1]
    likely = likely_companions(sb1)
    first = True
    k1s = []
    for sid, r in sb1.items():
        k1s.append(r["fit"]["k1"])
        if sid in likely:
            continue
        ax.plot(
            K2_GRID,
            r["D"],
            color=theme["neutral"],
            lw=1.1,
            label=f"{len(sb1) - len(likely)} SB1 controls" if first else None,
        )
        first = False
    off_scale = []
    for sid in sorted(likely):
        d = np.asarray(sb1[sid]["D"])
        if d.max() > 49.0:
            off_scale.append((sid, d.max(), K2_GRID[np.argmax(d)]))
            continue
        ax.plot(K2_GRID, d, color=theme["ink"], lw=1.6, label=f"{sid}")
        ax.annotate(
            f"D = {d.max():.0f} at {K2_GRID[np.argmax(d)]:.0f} km/s",
            (K2_GRID[np.argmax(d)], d.max()),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color=theme["ink"],
        )
    for k, (sid, peak, at) in enumerate(off_scale):
        ax.text(
            124,
            47.5 - 3.0 * k,
            f"off scale: {sid}, D = {peak:.0f} at {at:.0f} km/s",
            ha="right",
            va="top",
            fontsize=8,
            color=theme["muted"],
        )
    ax.plot(K2_GRID, reference["scan"]["D"], color=blue, lw=2, label="the source of (a)")
    ax.text(
        42,
        threshold + 0.8,
        "1% false-alarm threshold on (a)",
        color=theme["muted"],
        fontsize=8,
    )
    ax.set_ylim(-20, 50)
    ax.set_title(f"(b) SB1 controls, K$_1$ = {min(k1s):.0f} to {max(k1s):.0f} km/s")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def command_figures(args) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    reference, limit, sb1, _ = _load()
    OUT.mkdir(parents=True, exist_ok=True)
    for mode, theme in THEMES.items():
        with plt.rc_context(style(theme)):
            fig = figure(reference, limit, sb1, theme)
            path = OUT / f"fig07-k2-scan-{mode}.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            print(f"wrote {path.relative_to(REPO)}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="compute every record")
    run.add_argument("--force", action="store_true", help="recompute existing records")
    commands.add_parser("select", help="the archive queries of the controls")
    commands.add_parser("summary", help="print the numbers of the benchmark section")
    commands.add_parser("figures", help="draw the figure in a light and a dark rendering")
    args = parser.parse_args(argv)
    {
        "run": command_run,
        "select": command_select,
        "summary": command_summary,
        "figures": command_figures,
    }[args.command](args)


if __name__ == "__main__":
    main()
