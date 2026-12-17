"""Measure how the light of a faint companion biases single-star velocities on Gaia DR4 spectra.

A companion too faint for the scan of ``scripts/gaia_dr4_k2_scan.py`` to detect still adds
its lines to every epoch, and an estimator that assumes one star then measures a velocity
between the two. This script measures that bias on the RVS epoch spectra of the
single-lined source Gaia DR4 1826385849976147840, the reference source of the scan and of
its calibration (``scripts/gaia_dr4_k2_calibration.py``). The record is in
``docs/benchmarks.md``, "Gaia DR4: the velocity bias from a blended companion (2026-12-16)".

Simulated spectra. Composite spectra are drawn through the source's own forward model
(``albireo.resimulate``), so they have its 38 transits, their times, masks, published errors
and line-spread function. The primary moves on the one-star fit of the scan's reference
record (P = 164.24 d, K1 = 46.62 km/s, e = 0). Its spectrum comes from that fit: the
posterior mean, or a draw from the posterior. The companion contributes the fraction ell of
the continuum and either moves in antiphase with K2 = ratio x K1 or is at rest, at the
systemic velocity or at an offset from it. Its spectrum is a BOSZ 2024 spectrum at log g 4.0
and solar metallicity (``bosz2024-fgk-rvs`` to 7000 K, ``bosz2024-hot-rvs`` above),
broadened by rotation and placed at the systemic velocity that the template velocities give
on the real spectra. The ``twin`` companion is instead the posterior mean of the primary's
own spectrum, the companion that the calibration injected.

Estimators, each applied to the composite spectra as it is to the real ones:

- ``template``: one-template velocities (``albireo.todcor`` with a BOSZ 7000 K, log g 3.0
  template broadened to the source's vbroad, and an additive quadratic nuisance), then a
  Keplerian (``albireo.rvorbit.fit_rv_orbit``) with P, T, e, omega, K1 and gamma free.
  Gaia's RVS template grid places the star at log g 2.0, below the library box.
- ``disentangling``: the one-star fit of the reference record
  (``gaia_dr4_k2_scan.fit_one_star``), with the period, conjunction, K1 and the smoothness
  weights free by type-II maximum likelihood.
- ``profile``: the K1 that maximizes the marginal likelihood of the one-star model at the
  smoothness weights of the real-data fit, the ephemeris held at the truth. It shares that
  conditioning with the scan. Every local maximum of the profile within 2 nats of the
  largest is recorded: on blended spectra the profile can have two of nearly equal height.
- ``static``: the same with a free spectrum at rest added to the model, as
  ``k2_scan(nebular=True)`` adds it.
- ``two_star``: the scan's two-star model (light fractions 0.9 and 0.1, both stars at the
  primary's smoothness weights): K2 on the scan's grid and K1 by profile, alternated twice
  from the one-star K1.

The study has two layers:

- ``noise_free``: each companion at ell = 1 to 30% with the noise at 1e-4 of the published
  errors and the posterior-mean primary. Every estimator except ``disentangling`` is applied:
  without noise its smoothness weights are not those of real data. Each template velocity
  is kept, for the response of a velocity to the separation of the two stars. The template
  errors are those of ``ivar``, not the profiled ones, which would weight the epochs by
  their template mismatch.
- ``draws``: ``N_DRAWS`` draws of DR4-like noise (0.85 of the published errors, AR(1) with a
  lag-one coefficient of 0.24) and of the primary's spectrum from the posterior. Each draw
  is analysed without a companion and with each companion at 5, 10 and 20%, so that the
  bias is a difference of two analyses of the same noise. ``static`` and ``two_star`` are
  applied to the companions of the separation, offset and twin axes.

Usage::

    python scripts/gaia_dr4_blending.py run --jobs 3   # about 3 h
    python scripts/gaia_dr4_blending.py summary        # the numbers of the benchmark section
    python scripts/gaia_dr4_blending.py figures        # docs/reports/gaia-dr4/figures/fig09-*

``run`` reads the reference record of ``scripts/gaia_dr4_k2_scan.py`` and keeps the records
it finds in ``.cache/gaia_dr4_blending/`` (``--force`` recomputes them).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gaia_dr4_k2_scan as study

REPO = study.REPO
CACHE = REPO / ".cache" / "gaia_dr4_blending"
OUT = study.OUT

LIGHTS_NOISE_FREE = (0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3)
LIGHTS_DRAWS = (0.05, 0.1, 0.2)
N_DRAWS = 12
SEED_DRAWS = 1000
NOISE_FREE_SCALE = 1e-4
K1_GRID = np.arange(30.0, 62.01, 0.5)
TWO_STAR_ITERATIONS = 2
MAXIMA_WITHIN = 2.0  # nats: local maxima of a K1 profile that are recorded

TEMPLATE_LABELS = {"teff": 7000.0, "logg": 3.0, "mh": 0.0}
TEMPLATE_LIBRARY = "bosz2024-fgk-rvs"
TEMPLATE_DV_KMS = 2.0
TEMPLATE_V_RANGE = 150.0  # km/s either side of the systemic velocity
LIBRARY_RESOLUTION = 20000.0
NUISANCE_ORDER = 2
COMPANION_LOGG = 4.0

# The companions, by axis. The baseline is the companion of the projection test in the
# faint-companion handoff: 9000 K, v sin i 100 km/s, K2/K1 0.7.
SEPARATION_RATIOS = (0.0, 0.35, 0.7, 1.0, 1.5, 3.0)
TEMPERATURES = (4500.0, 5500.0, 6500.0, 7000.0, 8000.0, 9000.0, 10000.0)
ROTATIONS = (10.0, 30.0, 100.0, 200.0)
ROTATION_TEMPERATURES = (9000.0, 5500.0)
OFFSETS = (-30.0, 0.0, 30.0)
TWIN_RATIOS = (0.0, 0.5)


def companion_key(spec: dict) -> str:
    if spec["kind"] == "twin":
        return f"twin_q{spec['ratio']:.2f}"
    return f"T{spec['teff']:.0f}_v{spec['vsini']:.0f}_q{spec['ratio']:.2f}_dv{spec['dv']:+.0f}"


def _library_companion(teff=9000.0, vsini=100.0, ratio=0.7, dv=0.0) -> dict:
    return {"kind": "library", "teff": teff, "vsini": vsini, "ratio": ratio, "dv": dv}


def axes() -> dict[str, list[tuple[float, dict]]]:
    """The companions of each axis, with the value that the axis varies."""
    out = {
        "separation": [(r, _library_companion(ratio=r)) for r in SEPARATION_RATIOS],
        "temperature": [(t, _library_companion(teff=t)) for t in TEMPERATURES],
        "offset": [(d, _library_companion(ratio=0.0, dv=d)) for d in OFFSETS],
        "twin": [(r, {"kind": "twin", "ratio": r, "dv": 0.0}) for r in TWIN_RATIOS],
    }
    for teff in ROTATION_TEMPERATURES:
        out[f"rotation_{teff:.0f}"] = [
            (v, _library_companion(teff=teff, vsini=v)) for v in ROTATIONS
        ]
    return out


def companions() -> dict[str, dict]:
    """Every distinct companion, by key."""
    out: dict[str, dict] = {}
    for members in axes().values():
        for _value, spec in members:
            out.setdefault(companion_key(spec), spec)
    return out


def alternative_keys() -> set[str]:
    """Companions to which ``static`` and ``two_star`` are applied in the draws."""
    return {
        companion_key(spec)
        for name in ("separation", "offset", "twin")
        for _value, spec in axes()[name]
    }


# -- the simulation and the estimators ------------------------------------------------------


class Context:
    """The reference source, its fit, the models and the spectra the study injects."""

    def __init__(self, gamma: float | None = None):
        import jax.numpy as jnp

        import albireo as ab
        from albireo.grids import LogGrid
        from albireo.simulate import library_component
        from albireo.todcor import Template

        g = study._gaia()
        self.g = g
        self.source = ab.fetch_gaia_dr4(study.REFERENCE)
        self.dataset = self.source.dataset(error_scale=1.0)
        record = json.loads((study.CACHE / "reference.json").read_text(encoding="utf-8"))
        self.fit = record["fit"]
        self.meta = record["meta"]
        self.k1 = float(self.fit["k1"])
        self.models = study.Models(self.dataset, self.fit)
        self.static = study.Models(self.dataset, self.fit, static=True)
        self.grid = self.models.grid
        self.problem = self.models.null.problem
        self.posterior = self.models.null.marginal(
            {**self.models.orbit, "k": jnp.asarray([self.k1])}
        )
        self.d_primary = np.asarray(self.posterior.d_hat)[0]
        self.k2_grid = np.asarray(study.K2_GRID, dtype=float)

        sigma_library = 299792.458 / (LIBRARY_RESOLUTION * 2.0 * math.sqrt(2.0 * math.log(2.0)))
        self.vsini_template = float(self.meta["vbroad"])
        tgrid = LogGrid.covering(
            self.dataset, TEMPLATE_DV_KMS, v_margin_kms=TEMPLATE_V_RANGE + 100.0
        )
        deviation = library_component(
            ab.fetch_library(TEMPLATE_LIBRARY),
            TEMPLATE_LABELS,
            tgrid,
            medium="vacuum",
            vsini_kms=self.vsini_template,
        )
        self.template = Template(
            "primary", tgrid, deviation, sigma_kms=sigma_library, v_zero_kms=0.0
        )
        self.lsf = {g.INSTRUMENT: g.default_lsf_sigma_kms()}
        self.gamma = gamma
        self._spectra: dict[str, np.ndarray] = {}

    # -- spectra and data

    def companion_spectrum(self, spec: dict) -> np.ndarray:
        """The companion's deviation spectrum on the model grid, in the model's frame."""
        import albireo as ab
        from albireo.grids import log_doppler_shift
        from albireo.simulate import library_component

        key = companion_key(spec)
        if key in self._spectra:
            return self._spectra[key]
        if spec["kind"] == "twin":
            out = self.d_primary
        else:
            # The model grid's frame holds the primary at its systemic velocity; the library
            # spectrum is at rest, so it is placed at gamma plus the offset.
            velocity = float(self.gamma) + float(spec["dv"])
            shifted = dataclasses.replace(
                self.grid, x0=self.grid.x0 - float(log_doppler_shift(velocity))
            )
            name = "bosz2024-fgk-rvs" if spec["teff"] <= 7000.0 else "bosz2024-hot-rvs"
            out = library_component(
                ab.fetch_library(name),
                {"teff": float(spec["teff"]), "logg": COMPANION_LOGG, "mh": 0.0},
                shifted,
                medium="vacuum",
                vsini_kms=float(spec["vsini"]),
            )
        self._spectra[key] = np.asarray(out, dtype=np.float64)
        return self._spectra[key]

    def primary_draw(self, seed: int) -> np.ndarray:
        """A draw of the primary's spectrum from the posterior of the no-companion fit."""
        import jax

        from albireo.solver import sample_standard

        chol = self.posterior.chol
        z = jax.random.normal(jax.random.PRNGKey(seed), (chol.num_blocks * chol.block_size,))
        n_comp, n_pix = self.posterior.n_components, self.posterior.n_pixels
        draw = np.asarray(sample_standard(chol, z)[: n_comp * n_pix]).reshape(n_pix, n_comp).T
        return draw[0] + self.d_primary

    def composite(
        self, ell: float, spec: dict | None, primary: np.ndarray, *, seed: int, noise: bool
    ):
        """Data ``z`` of the composite spectra: per group, ``(n_epochs, n_native)``."""
        import jax.numpy as jnp

        import albireo as ab

        k2 = 0.0 if spec is None else float(spec["ratio"]) * self.k1
        companion = np.zeros_like(primary) if spec is None else self.companion_spectrum(spec)
        at = self.models.model.problem_at({**self.models.orbit, "k": jnp.asarray([self.k1, k2])})
        at = ab.with_light_fractions(at, jnp.asarray([1.0 - ell, ell]))
        if noise:
            at = ab.with_ar1(ab.with_jitter(at, self.g.ERROR_SCALE), self.g.NOISE_CORRELATION)
        else:
            at = ab.with_jitter(at, NOISE_FREE_SCALE)
        drawn = ab.resimulate(at, np.stack([primary, companion]), seed=seed)
        return [np.asarray(group.z) for group in drawn.groups]

    def as_dataset(self, zs):
        """The composite spectra as a dataset: ``y = z + r (R 1)`` at the weighted pixels.

        A pixel without weight in the model (outside its coverage) is masked.
        """
        import albireo as ab

        epochs = list(self.dataset.epochs)
        for group, z in zip(self.problem.groups, zs, strict=True):
            r, base, w = np.asarray(group.r), np.asarray(group.base), np.asarray(group.w)
            for j, k in enumerate(group.epoch_indices):
                epoch = epochs[k]
                good = w[j] > 0
                flux = np.where(good, z[j] + r[j] * base, 1.0)
                ivar = np.where(good, epoch.ivar, 0.0)
                epochs[k] = dataclasses.replace(epoch, flux=flux, ivar=ivar)
        return ab.Dataset(tuple(epochs), frame=self.dataset.frame)

    # -- estimators

    def template_orbit(self, dataset, *, errors: str):
        from albireo.rvorbit import fit_rv_orbit
        from albireo.todcor import todcor

        centre = 20.0 if self.gamma is None else float(self.gamma)
        table = todcor(
            dataset,
            [self.template],
            v_range=(centre - TEMPLATE_V_RANGE, centre + TEMPLATE_V_RANGE),
            nuisance_order=NUISANCE_ORDER,
            lsf_sigma_v=self.lsf,
            errors=errors,
        )
        orbit = fit_rv_orbit(table, period=self.fit["period"], t_conj=self.fit["t_conj"])
        return table, orbit

    def profile(self, zs, model, *, k2: float | None = None) -> dict:
        """The K1 of largest marginal likelihood on ``K1_GRID``, refined by a parabola."""
        import jax.numpy as jnp

        import albireo as ab

        k = K1_GRID[:, None] if k2 is None else np.stack([K1_GRID, np.full_like(K1_GRID, k2)], 1)
        ll = np.asarray(
            model.log_likelihood_sweep(
                self.models.orbit, {"k": jnp.asarray(k)}, problem=ab.with_data(model.problem, zs)
            )
        )
        return _parabolic_peak(K1_GRID, ll)

    def two_star(self, zs, k1_start: float) -> dict:
        """K2 on the scan's grid and K1 by profile, alternated from ``k1_start``."""
        import jax.numpy as jnp

        import albireo as ab

        model = self.models.model
        problem = ab.with_data(model.problem, zs)
        k1 = float(k1_start)
        edge = False
        for _ in range(TWO_STAR_ITERATIONS):
            pairs = np.stack([np.full_like(self.k2_grid, k1), self.k2_grid], 1)
            ll = np.asarray(
                model.log_likelihood_sweep(
                    self.models.orbit, {"k": jnp.asarray(pairs)}, problem=problem
                )
            )
            k2 = float(self.k2_grid[int(np.argmax(ll))])
            peak = self.profile(zs, model, k2=k2)
            k1, edge = peak["k1"], peak["edge"]
        return {"k1": k1, "k2": k2, "edge": edge}

    def estimate(self, zs, *, noise_free: bool, disentangle: bool, alternatives: bool) -> dict:
        dataset = self.as_dataset(zs)
        out: dict = {}
        table, orbit = self.template_orbit(dataset, errors="ivar" if noise_free else "profiled")
        used = np.asarray(orbit.used, dtype=bool)
        out["template"] = {
            "k1": float(np.asarray(orbit.k)[0]),
            "k1_error": float(np.asarray(orbit.errors["k"])[0]),
            "gamma": float(np.asarray(orbit.gamma)[0]),
            "ecc": float(orbit.ecc),
            "period": float(orbit.period),
            "rms": float(np.asarray(orbit.rms)[0]),
            "n_used": int(used.sum()),
            "n_epochs": int(used.size),
        }
        if noise_free:
            out["template"]["velocity"] = np.asarray(table.velocity)[0].tolist()
        out["profile"] = self.profile(zs, self.models.null)
        if alternatives:
            out["static"] = self.profile(zs, self.static.null)
            out["two_star"] = self.two_star(zs, out["profile"]["k1"])
        if disentangle:
            start = time.perf_counter()
            try:
                fit = study.fit_one_star(self.source, dataset)
                out["disentangling"] = {
                    k: float(fit[k]) for k in ("k1", "period", "t_conj", "tau", "eta")
                }
            except Exception as error:
                out["disentangling"] = {"error": f"{type(error).__name__}: {error}"}
            out["disentangling"]["wall_s"] = time.perf_counter() - start
        return out


def _parabolic_peak(x: np.ndarray, y: np.ndarray) -> dict:
    """The largest value of ``y`` refined by a parabola, and every local maximum near it.

    ``maxima`` lists ``[x, y - max(y)]`` for each local maximum of the grid within
    ``MAXIMA_WITHIN`` of the largest: a likelihood with two maxima of nearly equal height
    has an argmax that moves from one to the other under a small change of the data.
    """
    i = int(np.argmax(y))
    local = [
        [float(x[k]), float(y[k] - y[i])]
        for k in range(1, x.size - 1)
        if y[k] >= y[k - 1] and y[k] >= y[k + 1] and y[i] - y[k] <= MAXIMA_WITHIN
    ]
    edge = i in (0, x.size - 1)
    if edge:
        return {"k1": float(x[i]), "edge": True, "maxima": local}
    a, b, c = y[i - 1 : i + 2]
    step = x[1] - x[0]
    peak = float(x[i] + 0.5 * step * (a - c) / (a - 2.0 * b + c))
    return {"k1": peak, "edge": False, "maxima": local}


def _truth_shape(ctx: Context) -> np.ndarray:
    """The primary's orbital velocity per unit K1 at each epoch, relative to gamma."""
    from albireo.kepler import radial_velocity, t_peri_from_t_conj

    fit = ctx.fit
    t_peri = float(
        t_peri_from_t_conj(fit["t_conj"], period=fit["period"], ecc=fit["ecc"], omega=fit["omega"])
    )
    bjd = np.asarray([epoch.bjd for epoch in ctx.dataset.epochs])
    return np.asarray(
        radial_velocity(
            bjd, period=fit["period"], t_peri=t_peri, ecc=fit["ecc"], omega=fit["omega"], k=1.0
        )
    )


# -- the records ----------------------------------------------------------------------------


def run_setup(force: bool) -> dict:
    """The truth, the template and every estimator on the real spectra."""
    path = CACHE / "setup.json"
    if path.is_file() and not force:
        return json.loads(path.read_text(encoding="utf-8"))
    start = time.perf_counter()
    ctx = Context()
    real = [np.asarray(group.z) for group in ctx.problem.groups]
    table, orbit = ctx.template_orbit(ctx.dataset, errors="profiled")
    errors = {k: np.asarray(v).tolist() for k, v in orbit.errors.items()}
    gamma = float(np.asarray(orbit.gamma)[0])
    ctx.gamma = gamma
    masked = 0
    for group in ctx.problem.groups:
        w = np.asarray(group.w)
        for j, k in enumerate(group.epoch_indices):
            masked += int(np.sum((w[j] <= 0) & (ctx.dataset.epochs[k].ivar > 0)))
    # The dataset rebuilt from the model's own data term reproduces the published fluxes.
    rebuilt = ctx.as_dataset(real)
    round_trip = max(
        float(np.max(np.abs(a.flux - b.flux)[b.ivar > 0]))
        for a, b in zip(rebuilt.epochs, ctx.dataset.epochs, strict=True)
    )
    profile = ctx.profile(real, ctx.models.null)
    record = {
        "source_id": str(study.REFERENCE),
        "truth": {k: ctx.fit[k] for k in ("period", "t_conj", "k1", "ecc", "omega", "tau", "eta")},
        "nss": ctx.fit["nss"],
        "meta": ctx.meta,
        "template": {
            "library": TEMPLATE_LIBRARY,
            "labels": TEMPLATE_LABELS,
            "vsini": ctx.vsini_template,
            "dv_kms": TEMPLATE_DV_KMS,
            "nuisance_order": NUISANCE_ORDER,
        },
        "real": {
            "template": {
                "k1": float(np.asarray(orbit.k)[0]),
                "gamma": gamma,
                "ecc": float(orbit.ecc),
                "period": float(orbit.period),
                "rms": float(np.asarray(orbit.rms)[0]),
                "n_used": int(np.sum(orbit.used)),
                "errors": errors,
                "velocity": np.asarray(table.velocity)[0].tolist(),
            },
            "profile": profile,
            "static": ctx.profile(real, ctx.static.null),
            "two_star": ctx.two_star(real, profile["k1"]),
        },
        "shape": _truth_shape(ctx).tolist(),
        "pixels_masked_by_coverage": masked,
        "round_trip": round_trip,
        "nss_gamma": float(study._single_lined(ctx.source).center_of_mass_velocity),
        "lsf_sigma_kms": float(ctx.g.default_lsf_sigma_kms()),
        "companions": companions(),
        "axes": {
            name: [[value, companion_key(spec)] for value, spec in members]
            for name, members in axes().items()
        },
        "lights_noise_free": list(LIGHTS_NOISE_FREE),
        "lights_draws": list(LIGHTS_DRAWS),
        "noise": {"scale": ctx.g.ERROR_SCALE, "correlation": ctx.g.NOISE_CORRELATION},
        "wall_s": time.perf_counter() - start,
    }
    study._save(path, record)
    return record


def run_noise_free(setup: dict, force: bool) -> None:
    path = CACHE / "noise_free.json"
    if path.is_file() and not force:
        return
    start = time.perf_counter()
    ctx = Context(gamma=setup["real"]["template"]["gamma"])
    record: dict = {
        "none": ctx.estimate(
            ctx.composite(0.0, None, ctx.d_primary, seed=0, noise=False),
            noise_free=True,
            disentangle=False,
            alternatives=True,
        )
    }
    for key, spec in companions().items():
        record[key] = {}
        for ell in LIGHTS_NOISE_FREE:
            zs = ctx.composite(ell, spec, ctx.d_primary, seed=0, noise=False)
            record[key][f"{ell:g}"] = ctx.estimate(
                zs, noise_free=True, disentangle=False, alternatives=True
            )
        print(f"noise-free {key}: {time.perf_counter() - start:.0f} s", flush=True)
    record["wall_s"] = time.perf_counter() - start
    study._save(path, record)


_WORKER: Context | None = None


def _worker_init(gamma: float) -> None:
    global _WORKER
    _WORKER = Context(gamma=gamma)


def run_draw(seed: int, gamma: float | None = None) -> str:
    """One draw of the noise and the primary, analysed without and with every companion."""
    global _WORKER
    path = CACHE / "draws" / f"{seed}.json"
    if _WORKER is None:
        _WORKER = Context(gamma=gamma)
    ctx = _WORKER
    start = time.perf_counter()
    primary = ctx.primary_draw(seed)
    record: dict = {"seed": seed}
    record["none"] = ctx.estimate(
        ctx.composite(0.0, None, primary, seed=seed, noise=True),
        noise_free=False,
        disentangle=True,
        alternatives=True,
    )
    alternative = alternative_keys()
    for key, spec in companions().items():
        record[key] = {}
        for ell in LIGHTS_DRAWS:
            zs = ctx.composite(ell, spec, primary, seed=seed, noise=True)
            record[key][f"{ell:g}"] = ctx.estimate(
                zs, noise_free=False, disentangle=True, alternatives=key in alternative
            )
    record["wall_s"] = time.perf_counter() - start
    study._save(path, record)
    return f"draw {seed}: {record['wall_s']:.0f} s"


def _thread_environment(jobs: int) -> dict[str, str]:
    """Cap each worker's BLAS and OpenMP threads, as ``albireo.pipeline`` does."""
    threads = str(max(1, (os.cpu_count() or 1) // max(1, jobs)))
    env = {"OMP_NUM_THREADS": threads, "OPENBLAS_NUM_THREADS": threads, "MKL_NUM_THREADS": threads}
    flags = os.environ.get("XLA_FLAGS", "")
    if "xla_cpu_multi_thread_eigen" not in flags:
        env["XLA_FLAGS"] = f"{flags} --xla_cpu_multi_thread_eigen=false".strip()
    return env


def command_run(args) -> None:
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor, as_completed

    setup = run_setup(args.force)
    print(f"setup: {setup['wall_s']:.0f} s", flush=True)
    if args.layer in ("all", "noise_free"):
        run_noise_free(setup, args.force)
    if args.layer == "noise_free":
        return
    gamma = setup["real"]["template"]["gamma"]
    seeds = [SEED_DRAWS + i for i in range(args.n_draws)]
    todo = [s for s in seeds if args.force or not (CACHE / "draws" / f"{s}.json").is_file()]
    if args.jobs <= 1:
        for seed in todo:
            print(run_draw(seed, gamma), flush=True)
        return
    os.environ.update(_thread_environment(args.jobs))
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        args.jobs, mp_context=context, initializer=_worker_init, initargs=(gamma,)
    ) as pool:
        futures = [pool.submit(run_draw, seed) for seed in todo]
        for future in as_completed(futures):
            print(future.result(), flush=True)


# -- the summary ----------------------------------------------------------------------------

ESTIMATORS = ("disentangling", "template", "profile")
ALTERNATIVES = ("static", "two_star")
RESPONSE_KEYS = ("T9000_v100_q0.70_dv+0", "T5500_v10_q0.70_dv+0", "twin_q0.50")
SECOND_MAXIMUM = 0.5  # nat
SEPARATION_BINS = (0.0, 15.0, 30.0, 45.0, 60.0, 80.0)


def _load() -> tuple[dict, dict | None, list[dict]]:
    setup = json.loads((CACHE / "setup.json").read_text(encoding="utf-8"))
    path = CACHE / "noise_free.json"
    noise_free = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    draws = [
        json.loads(p.read_text(encoding="utf-8")) for p in sorted((CACHE / "draws").glob("*.json"))
    ]
    return setup, noise_free, draws


def _value(result: dict, estimator: str, name: str = "k1") -> float:
    value = (result.get(estimator) or {}).get(name)
    return math.nan if value is None else float(value)


def paired(draws: list[dict], key: str, ell: float, estimator: str, name: str = "k1"):
    """Per draw: the estimate with the companion minus the estimate without it."""
    return np.asarray(
        [
            _value(d[key][f"{ell:g}"], estimator, name) - _value(d["none"], estimator, name)
            for d in draws
        ]
    )


def _mean_se(x) -> tuple[float, float, int]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return math.nan, math.nan, 0
    se = float(x.std(ddof=1) / math.sqrt(x.size)) if x.size > 1 else math.nan
    return float(x.mean()), se, int(x.size)


def _first(value) -> float:
    return float(np.atleast_1d(np.asarray(value, dtype=float))[0])


def separation(setup: dict, key: str) -> np.ndarray:
    """The velocity of the primary minus that of the companion at each epoch, km/s."""
    spec = setup["companions"][key]
    k1 = setup["truth"]["k1"]
    shape = np.asarray(setup["shape"])
    return (1.0 + spec["ratio"]) * k1 * shape - spec["dv"]


def response(setup: dict, noise_free: dict, key: str, ell: float) -> tuple[np.ndarray, np.ndarray]:
    """Per epoch: the separation and the template velocity's pull per unit light.

    The pull is the shift of the measured velocity towards the companion's velocity,
    ``-sign(v1 - v2)`` times the shift, so that it is positive where the measured velocity
    moves towards the companion on either side of conjunction.
    """
    shift = np.asarray(noise_free[key][f"{ell:g}"]["template"]["velocity"]) - np.asarray(
        noise_free["none"]["template"]["velocity"]
    )
    s = separation(setup, key)
    return s, -np.sign(s) * shift / ell


def _print_setup(setup: dict) -> None:
    truth, real, nss = setup["truth"], setup["real"], setup["nss"]
    t, err = real["template"], real["template"]["errors"]
    print("== Truth and the real spectra")
    print(
        f"truth: P {truth['period']:.3f} d, K1 {truth['k1']:.2f} km/s, e {truth['ecc']:.2f}, "
        f"smoothness tau {truth['tau']:.0f}, eta {truth['eta']:.2f}; NSS K1 "
        f"{nss['k1']:.2f} +- {nss['k1_error']:.2f} km/s"
    )
    labels = setup["template"]["labels"]
    print(
        f"template: {setup['template']['library']} {labels['teff']:.0f} K, log g "
        f"{labels['logg']:.1f}, [M/H] {labels['mh']:.1f}, v sin i {setup['template']['vsini']:.1f} "
        f"km/s (Gaia vbroad); Gaia's RVS template {setup['meta']['teff']:.0f} K, log g "
        f"{setup['meta']['logg']:.1f}"
    )
    print(
        f"template on the real spectra: K1 {t['k1']:.2f} +- {_first(err['k']):.2f}, gamma "
        f"{t['gamma']:.2f} +- {_first(err['gamma']):.2f}, e {t['ecc']:.3f} +- "
        f"{_first(err['ecc']):.3f}, P {t['period']:.2f} d, rms {t['rms']:.2f} km/s, "
        f"{t['n_used']} of {len(t['velocity'])} epochs"
    )
    print(
        f"profile on the real spectra: K1 {real['profile']['k1']:.2f}; static "
        f"{real['static']['k1']:.2f}; two-star K1 {real['two_star']['k1']:.2f} at K2 "
        f"{real['two_star']['k2']:.0f} km/s"
    )
    print(
        f"companion placed at gamma {t['gamma']:.2f} km/s (NSS gamma {setup['nss_gamma']:.2f}); "
        f"RVS LSF sigma {setup['lsf_sigma_kms']:.1f} km/s, twice that "
        f"{2 * setup['lsf_sigma_kms']:.1f} km/s"
    )
    print(
        f"pixels masked by the model's coverage: {setup['pixels_masked_by_coverage']}; "
        f"largest difference of the rebuilt fluxes from the published ones "
        f"{setup['round_trip']:.1e}"
    )


def _print_zero_points(setup: dict, noise_free: dict | None, draws: list[dict]) -> None:
    k1 = setup["truth"]["k1"]
    print("\n== Without a companion: K1 minus the injected K1 (km/s)")
    if noise_free is not None:
        none = noise_free["none"]
        parts = [f"{e} {_value(none, e) - k1:+.3f}" for e in ("template", "profile", *ALTERNATIVES)]
        print(f"noise-free: {', '.join(parts)}; two-star K2 {none['two_star']['k2']:.0f} km/s")
    if not draws:
        return
    print(f"{len(draws)} draws (mean, sd, range):")
    for e in (*ESTIMATORS, *ALTERNATIVES):
        x = np.asarray([_value(d["none"], e) for d in draws]) - k1
        print(f"  {e:14s} {x.mean():+.3f} sd {x.std(ddof=1):.3f} [{x.min():+.2f}, {x.max():+.2f}]")
    formal = [_value(d["none"], "template", "k1_error") for d in draws]
    print(f"  template formal K1 error, median {np.median(formal):.2f} km/s")
    sd = {e: np.std([_value(d["none"], e) for d in draws], ddof=1) for e in ESTIMATORS}
    print(f"  template sd over disentangling sd: {sd['template'] / sd['disentangling']:.1f}")
    k2 = [d["none"]["two_star"]["k2"] for d in draws]
    print(f"  two-star K2 at the maximum: {sorted(k2)}")
    tau = [_value(d["none"], "disentangling", "tau") for d in draws]
    print(f"  disentangling tau: median {np.median(tau):.0f} [{min(tau):.0f}, {max(tau):.0f}]")
    walls, errors = [], 0
    for d in draws:
        for key, value in d.items():
            if key in ("seed", "wall_s"):
                continue
            results = [value] if key == "none" else list(value.values())
            for r in results:
                walls.append(r["disentangling"]["wall_s"])
                errors += "error" in r["disentangling"]
    print(
        f"  disentangling fits: {len(walls)}, median {np.median(walls):.1f} s, "
        f"{np.mean(np.asarray(walls) > 20.0):.0%} above 20 s, {errors} failed"
    )
    used = [
        r["template"]["n_used"] / r["template"]["n_epochs"]
        for d in draws
        for key, value in d.items()
        if key not in ("seed", "wall_s")
        for r in ([value] if key == "none" else value.values())
    ]
    print(f"  template epochs used: minimum {min(used):.3f}, mean {np.mean(used):.4f}")


def _print_draws(setup: dict, draws: list[dict]) -> None:
    print("\n== Paired shift of K1 with a companion, draws (mean +- se, km/s)")
    print(
        "   columns: disentangling, template, profile | template gamma, e | K1 shift per unit light"
    )
    for axis, members in setup["axes"].items():
        print(f"-- {axis}")
        for value, key in members:
            for ell in setup["lights_draws"]:
                cells = []
                for e in ESTIMATORS:
                    m, se, _n = _mean_se(paired(draws, key, ell, e))
                    cells.append(f"{m:+6.2f}+-{se:.2f}")
                dg = _mean_se(paired(draws, key, ell, "template", "gamma"))[0]
                de = _mean_se(paired(draws, key, ell, "template", "ecc"))[0]
                per = _mean_se(paired(draws, key, ell, "disentangling"))[0] / ell
                print(
                    f"  {value:>7g} {key:24s} l {ell:4.2f}: {'  '.join(cells)} | "
                    f"{dg:+5.2f} {de:+6.3f} | {per:+6.1f}"
                )
    print("\nStandard error of the mean paired shift, range over the companions (km/s):")
    keys = list(setup["companions"])
    for ell in setup["lights_draws"]:
        parts = []
        for e in ESTIMATORS:
            se = [_mean_se(paired(draws, k, ell, e))[1] for k in keys]
            parts.append(f"{e} {min(se):.2f}-{max(se):.2f}")
        print(f"  l {ell:.2f}: " + ", ".join(parts))
    means = [
        _mean_se(paired(draws, k, ell, e))[0]
        for k in keys
        for ell in setup["lights_draws"]
        for e in ESTIMATORS
    ]
    print(
        f"negative mean shifts: {sum(m < 0 for m in means)} of {len(means)} "
        f"(companion x light x estimator); the smallest in size {max(means):+.2f} km/s"
    )
    for name in ("gamma", "ecc"):
        cells = {
            (k, ell): _mean_se(paired(draws, k, ell, "template", name))[0]
            for k in keys
            for ell in setup["lights_draws"]
        }
        lo, hi = min(cells, key=cells.get), max(cells, key=cells.get)
        print(
            f"template {name} shift: from {cells[lo]:+.3f} ({lo[0]}, l {lo[1]:g}) to "
            f"{cells[hi]:+.3f} ({hi[0]}, l {hi[1]:g})"
        )
    print("\nRange of the shift over the companions, by light fraction (disentangling, template):")
    for ell in setup["lights_draws"]:
        out = []
        for e in ("disentangling", "template"):
            means = {k: _mean_se(paired(draws, k, ell, e))[0] for k in keys}
            worst, least = min(means, key=means.get), max(means, key=means.get)
            out.append(
                f"{e} {means[worst]:+.2f} ({worst}) to {means[least]:+.2f} ({least}), "
                f"median {np.median(list(means.values())):+.2f}"
            )
        print(f"  l {ell:.2f}: " + "; ".join(out))


def _second_maximum(profile: dict) -> bool:
    """Whether a K1 profile has another local maximum within ``SECOND_MAXIMUM`` nat."""
    near = [m for m in profile.get("maxima", []) if m[1] > -SECOND_MAXIMUM]
    return len(near) > 1


def _print_noise_free(setup: dict, noise_free: dict, draws: list[dict]) -> None:
    print("\n== Noise-free shift of K1 per unit light (km/s), template | profile")
    print(f"   * the profile has a second maximum within {SECOND_MAXIMUM} nat of the largest")
    lights = setup["lights_noise_free"]
    print("   light fractions " + " ".join(f"{ell:>6g}" for ell in lights))
    none = noise_free["none"]
    double = 0
    for key in setup["companions"]:
        row = []
        for e in ("template", "profile"):
            cells = []
            for ell in lights:
                result = noise_free[key][f"{ell:g}"]
                per = (_value(result, e) - _value(none, e)) / ell
                mark = " "
                if e == "profile" and _second_maximum(result["profile"]):
                    mark = "*"
                    double += 1
                cells.append(f"{per:+6.1f}{mark}")
            row.append(" ".join(cells))
        print(f"  {key:24s} {row[0]} | {row[1]}")
    print(
        f"   profiles with a second maximum: {double} of {len(lights) * len(setup['companions'])}"
    )
    gaps = []
    for key in setup["companions"]:
        for ell in lights:
            near = [
                m[0]
                for m in noise_free[key][f"{ell:g}"]["profile"].get("maxima", [])
                if m[1] > -SECOND_MAXIMUM
            ]
            if len(near) > 1:
                gaps.append(max(near) - min(near))
    if gaps:
        print(
            f"   distance between those maxima: median {np.median(gaps):.1f} km/s "
            f"[{min(gaps):.1f}, {max(gaps):.1f}] (grid step {K1_GRID[1] - K1_GRID[0]:g})"
        )
    if not draws:
        return
    print("\nDraws over noise-free, mean shift at l = 0.1 (disentangling over profile noise-free):")
    ratios = {e: [] for e in ("template", "profile", "disentangling")}
    for key in setup["companions"]:
        for e in ratios:
            reference = "profile" if e == "disentangling" else e
            nf = _value(noise_free[key]["0.1"], reference) - _value(none, reference)
            dr = _mean_se(paired(draws, key, 0.1, e))[0]
            if abs(nf) > 0.1:
                ratios[e].append(dr / nf)
    for e, r in ratios.items():
        print(f"  {e:14s} median {np.median(r):.2f} [{min(r):.2f}, {max(r):.2f}] over {len(r)}")


def _print_alternatives(setup: dict, noise_free: dict | None, draws: list[dict]) -> None:
    k1 = setup["truth"]["k1"]
    print("\n== Alternatives: paired shift of K1 (km/s), draws mean +- se | noise-free")
    keys = [key for key in setup["companions"] if key in alternative_keys()]
    for key in keys:
        for ell in setup["lights_draws"]:
            cells = []
            for e in ("profile", *ALTERNATIVES):
                nf = math.nan
                if noise_free is not None:
                    nf = _value(noise_free[key][f"{ell:g}"], e) - _value(noise_free["none"], e)
                m, se, _n = _mean_se(paired(draws, key, ell, e))
                cells.append(f"{e} {m:+6.2f}+-{se:.2f} | {nf:+6.2f}")
            k2 = np.asarray([d[key][f"{ell:g}"]["two_star"]["k2"] for d in draws])
            true = setup["companions"][key]["ratio"] * k1
            near = int(np.sum(np.abs(k2 - true) <= 10.0)) if true > 0 else 0
            print(
                f"  {key:24s} l {ell:4.2f}: {'; '.join(cells)}; two-star K2 median "
                f"{np.median(k2):.0f} (true {true:.0f}), within 10 km/s in {near} of {k2.size}"
            )
    for e in ALTERNATIVES:
        ratio = np.asarray(
            [
                _mean_se(paired(draws, key, ell, e))[0]
                / _mean_se(paired(draws, key, ell, "profile"))[0]
                for key in keys
                for ell in setup["lights_draws"]
            ]
        )
        print(
            f"{e} over profile paired shift, all companions and lights: median "
            f"{np.median(ratio):.2f} [{ratio.min():.2f}, {ratio.max():.2f}] over {ratio.size}"
        )
    if noise_free is not None:
        lights = setup["lights_noise_free"]
        double = sum(
            _second_maximum(noise_free[key][f"{ell:g}"]["static"]) for key in keys for ell in lights
        )
        print(
            f"noise-free static profiles with a second maximum within {SECOND_MAXIMUM} nat: "
            f"{double} of {len(lights) * len(keys)}"
        )


def _print_scaling(setup: dict, draws: list[dict]) -> None:
    print("\n== Scaling of the paired shift (draws)")
    keys = list(setup["companions"])
    lo, hi = min(setup["lights_draws"]), max(setup["lights_draws"])
    for e in ESTIMATORS:
        per = []
        dil = []
        for key in keys:
            a = _mean_se(paired(draws, key, lo, e))[0]
            b = _mean_se(paired(draws, key, hi, e))[0]
            per.append((b / hi) / (a / lo))
            dil.append((b / (hi / (1 - hi))) / (a / (lo / (1 - lo))))
        print(
            f"  {e:14s} shift per unit light at {hi:g} over {lo:g}: median {np.median(per):.2f} "
            f"[{min(per):.2f}, {max(per):.2f}]; per unit l/(1-l): median {np.median(dil):.2f} "
            f"[{min(dil):.2f}, {max(dil):.2f}]"
        )
    print("  disentangling over profile paired shift (ML-II refit over fixed hyperparameters):")
    for ell in setup["lights_draws"]:
        r = [
            _mean_se(paired(draws, k, ell, "disentangling"))[0]
            / _mean_se(paired(draws, k, ell, "profile"))[0]
            for k in keys
        ]
        dtau = [np.median(paired(draws, k, ell, "disentangling", "tau")) for k in keys]
        tau0 = np.median([_value(d["none"], "disentangling", "tau") for d in draws])
        deta = [np.median(paired(draws, k, ell, "disentangling", "eta")) for k in keys]
        eta0 = np.median([_value(d["none"], "disentangling", "eta") for d in draws])
        print(
            f"    l {ell:4.2f}: ratio median {np.median(r):.2f} [{min(r):.2f}, {max(r):.2f}]; "
            f"median paired change of tau {np.median(dtau):+.0f} (of {tau0:.0f}), "
            f"range [{min(dtau):+.0f}, {max(dtau):+.0f}]; of eta {np.median(deta):+.3f} "
            f"(of {eta0:.2f}), range [{min(deta):+.3f}, {max(deta):+.3f}]"
        )


def _print_response(setup: dict, noise_free: dict) -> None:
    print("\n== Template velocity pull towards the companion per unit light, noise-free (km/s)")
    edges = np.asarray(SEPARATION_BINS)
    labels = [f"{edges[i]:.0f}-{edges[i + 1]:.0f}" for i in range(edges.size - 1)]
    print("   |separation| bins " + " ".join(f"{b:>8s}" for b in labels))
    for key in RESPONSE_KEYS:
        for ell in (0.05, 0.2):
            s, per = response(setup, noise_free, key, ell)
            cells = []
            for i in range(edges.size - 1):
                pick = (np.abs(s) >= edges[i]) & (np.abs(s) < edges[i + 1])
                cells.append(f"{np.median(per[pick]):+8.1f}" if pick.any() else f"{'-':>8s}")
            print(f"  {key:24s} l {ell:4.2f}: {' '.join(cells)}")
        s, per = response(setup, noise_free, key, 0.05)
        print(f"     n per bin: {np.histogram(np.abs(s), edges)[0].tolist()}")
        mids = []
        for i in range(edges.size - 1):
            pick = (np.abs(s) >= edges[i]) & (np.abs(s) < edges[i + 1])
            mids.append(f"{np.median(np.abs(s[pick])):.0f}" if pick.any() else "-")
        print(f"     median |separation| per bin: {', '.join(mids)}")


def _print_reference(setup: dict, draws: list[dict]) -> None:
    path = REPO / ".cache" / "gaia_dr4_k2_calibration" / "reference" / "dr4_posterior.json"
    scan = json.loads((study.CACHE / "reference.json").read_text(encoding="utf-8"))
    sd = float(scan["k1_sd_spectra"])
    k1 = setup["truth"]["k1"]
    print("\n== The reference source")
    if path.is_file():
        cal = json.loads(path.read_text(encoding="utf-8"))
        parts = [
            f"{100 * ell:g}% {c:.2f}"
            for ell, c in zip(cal["ell2_grid"], cal["completeness"], strict=True)
        ]
        print(
            f"calibrated completeness (DR4 defaults): {', '.join(parts)}; "
            f"95% limit {cal['ell2_limit']:.2f}"
        )
    print(f"K1 standard deviation from the spectra: {sd:.2f} km/s")
    for key in ("twin_q0.50", "twin_q0.00", "T9000_v100_q0.70_dv+0"):
        for ell in setup["lights_draws"]:
            m = _mean_se(paired(draws, key, ell, "disentangling"))[0]
            print(
                f"  {key:24s} l {ell:4.2f}: disentangling {m:+.2f} km/s = {m / sd:+.2f} sd, "
                f"{100 * m / k1:+.1f}% of K1, mass function {100 * ((1 + m / k1) ** 3 - 1):+.1f}%"
            )


def command_summary(args) -> None:
    setup, noise_free, draws = _load()
    _print_setup(setup)
    _print_zero_points(setup, noise_free, draws)
    if draws:
        _print_draws(setup, draws)
    if noise_free is not None:
        _print_noise_free(setup, noise_free, draws)
        _print_response(setup, noise_free)
    if draws:
        _print_scaling(setup, draws)
        _print_alternatives(setup, noise_free, draws)
        _print_reference(setup, draws)


# -- the figure -----------------------------------------------------------------------------

FIGURE_LIGHT = 0.1
RESPONSE_LIGHT = 0.05


def _shift_series(setup: dict, draws: list[dict], axis: str, estimator: str):
    values, means, errors = [], [], []
    for value, key in setup["axes"][axis]:
        m, se, _n = _mean_se(paired(draws, key, FIGURE_LIGHT, estimator))
        values.append(value)
        means.append(m)
        errors.append(se)
    return np.asarray(values), np.asarray(means), np.asarray(errors)


def figure(setup: dict, noise_free: dict, draws: list[dict], theme: dict):
    import matplotlib.pyplot as plt

    blue, orange, _green = theme["series"]
    styles = (
        ("disentangling", blue, "o", "one-star disentangling"),
        ("template", orange, "s", "template velocities"),
    )
    fig, axs = plt.subplots(2, 2, figsize=(11.0, 8.4))
    light = f"{100 * FIGURE_LIGHT:.0f}%"

    ax = axs[0, 0]
    for estimator, color, marker, label in styles:
        x, m, se = _shift_series(setup, draws, "separation", estimator)
        ax.errorbar(x, m, yerr=se, color=color, marker=marker, ms=5, lw=1.6, capsize=2, label=label)
        x, m, se = _shift_series(setup, draws, "twin", estimator)
        ax.errorbar(
            x,
            m,
            yerr=se,
            color=color,
            marker=marker,
            ms=7,
            mfc=theme["surface"],
            ls="none",
            capsize=2,
        )
    ax.plot(
        [],
        [],
        color=theme["muted"],
        marker="o",
        mfc=theme["surface"],
        ls="none",
        label="companion with the primary's spectrum",
    )
    ax.axhline(0.0, color=theme["muted"], lw=0.8)
    ax.set_xlabel("$K_2/K_1$ (0: at rest at the systemic velocity)")
    ax.set_ylabel(f"shift of $K_1$ at $\\ell$ = {light} (km/s)")
    ax.set_title("(a) Separation: 9000 K, $v \\sin i$ = 100 km/s")
    ax.legend(loc="lower right")

    ax = axs[0, 1]
    for estimator, color, marker, label in styles:
        x, m, se = _shift_series(setup, draws, "temperature", estimator)
        ax.errorbar(x, m, yerr=se, color=color, marker=marker, ms=5, lw=1.6, capsize=2, label=label)
    ax.axhline(0.0, color=theme["muted"], lw=0.8)
    ax.set_xlabel("companion $T_\\mathrm{eff}$ (K)")
    ax.set_ylabel(f"shift of $K_1$ at $\\ell$ = {light} (km/s)")
    ax.set_title("(b) Temperature: $K_2/K_1$ = 0.7, $v \\sin i$ = 100 km/s")

    ax = axs[1, 0]
    for estimator, color, marker, _label in styles:
        for teff, ls in zip(ROTATION_TEMPERATURES, ("-", "--"), strict=True):
            x, m, se = _shift_series(setup, draws, f"rotation_{teff:.0f}", estimator)
            ax.errorbar(x, m, yerr=se, color=color, marker=marker, ms=5, lw=1.6, ls=ls, capsize=2)
    for teff, ls in zip(ROTATION_TEMPERATURES, ("-", "--"), strict=True):
        ax.plot([], [], color=theme["muted"], lw=1.6, ls=ls, label=f"{teff:.0f} K")
    ax.axhline(0.0, color=theme["muted"], lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks(ROTATIONS, [f"{v:.0f}" for v in ROTATIONS])
    ax.set_xlabel("companion $v \\sin i$ (km/s)")
    ax.set_ylabel(f"shift of $K_1$ at $\\ell$ = {light} (km/s)")
    ax.set_title("(c) Rotation: $K_2/K_1$ = 0.7")
    ax.legend(loc="lower right")

    ax = axs[1, 1]
    for key, marker, label in (
        ("T9000_v100_q0.70_dv+0", "o", "9000 K, 100 km/s"),
        ("T5500_v10_q0.70_dv+0", "^", "5500 K, 10 km/s"),
        ("twin_q0.50", "s", "the primary's spectrum, $K_2/K_1$ = 0.5"),
    ):
        s, per = response(setup, noise_free, key, RESPONSE_LIGHT)
        ax.plot(
            np.abs(s),
            per,
            ls="none",
            marker=marker,
            ms=5,
            color=orange,
            mfc=theme["surface"] if marker == "s" else orange,
            label=label,
        )
    ax.axhline(0.0, color=theme["muted"], lw=0.8)
    ax.axvline(2.0 * setup["lsf_sigma_kms"], color=theme["muted"], lw=0.8, ls=":")
    ax.set_xlabel("$|v_1 - v_2|$ at the epoch (km/s)")
    ax.set_ylabel("pull towards the companion per unit light (km/s)")
    ax.set_title(f"(d) Each epoch, noise-free, $\\ell$ = {100 * RESPONSE_LIGHT:.0f}%")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def command_figures(args) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    setup, noise_free, draws = _load()
    if noise_free is None or not draws:
        raise SystemExit("run the noise-free layer and the draws first")
    OUT.mkdir(parents=True, exist_ok=True)
    for mode, theme in study.THEMES.items():
        with plt.rc_context(study.style(theme)):
            fig = figure(setup, noise_free, draws, theme)
            path = OUT / f"fig09-blending-{mode}.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            print(f"wrote {path.relative_to(REPO)}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="compute every record")
    run.add_argument("--force", action="store_true", help="recompute existing records")
    run.add_argument("--jobs", type=int, default=1, help="worker processes for the draws")
    run.add_argument("--n-draws", type=int, default=N_DRAWS, help="number of draws")
    run.add_argument(
        "--layer", choices=("all", "noise_free", "draws"), default="all", help="layers to run"
    )
    commands.add_parser("summary", help="print the numbers of the benchmark section")
    commands.add_parser("figures", help="draw the figure in a light and a dark rendering")
    args = parser.parse_args(argv)
    {"run": command_run, "summary": command_summary, "figures": command_figures}[args.command](args)


if __name__ == "__main__":
    main()
