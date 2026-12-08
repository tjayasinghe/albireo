"""Disentangle confirmed Gaia DR4 SB2s and compare their orbits with the NSS solutions.

For every source the RVS epoch spectra are disentangled with the orbit declared from the
source's ``nss_two_body_orbit`` solution (:meth:`albireo.gaia_dr4.GaiaDR4Source.disentangler`),
under two noise models:

- ``diagonal``: the published ``flux_error`` as it is, no correlation;
- ``ar1``: the published errors times ``ERROR_SCALE`` and a lag-one correlation
  ``NOISE_CORRELATION`` (the values the module declares by default).

The conjunction is declared about the solution's (``--t-conj gaia``, the module's
default) or located by the phase scan (``--t-conj scan``). The spectra do not
determine which star is which, and the scan may exchange them; the record's ``swapped`` is
true where the fitted semi-amplitudes match the NSS values in the reverse order.

With ``--errors`` the Laplace standard errors of the semi-amplitudes are added (one
Hessian per fit), with whether the approximation is valid there.

The fitted period, semi-amplitudes and eccentricity are written beside the NSS values and
their errors, with the residual z-score RMS and the wall time, one JSON line per source and
model. The light fractions are the published ``g_luminosity_ratio`` where there is one and
0.5/0.5 otherwise: they scale the recovered line depths, not the orbit.

Usage::

    python scripts/gaia_dr4_nss_check.py --out runs/gaia_dr4_nss.jsonl
    python scripts/gaia_dr4_nss_check.py --sources 1605384768664712320 --models ar1
    python scripts/gaia_dr4_nss_check.py --t-conj scan --out runs/gaia_dr4_nss_scan.jsonl

The sources are the thirteen with a double-lined NSS solution, epoch spectra and
double-lined transit velocities in a census of 36 sources drawn from ``all_source_rvs`` on
2026-12-07 (``internal/research/2026-12-07-gaia-dr4``), and TX Her
(1348044175263408384), an ``EclipsingSpectroSB2`` solution whose published
``g_luminosity_ratio`` gives the light fractions.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from albireo import gaia_dr4

SOURCES = (
    1605384768664712320,
    4951246446383399040,
    482177600161972352,
    1067685718250692352,
    5257316501780040192,
    3253902412120215936,
    1207420658159673728,
    5494269057224531968,
    1117299909143656576,
    391458613740030848,
    2686182772959092736,
    2027428321280783232,
    6205411119117905024,
    1348044175263408384,
)

MODELS = {
    "diagonal": {"noise_correlation": None, "error_scale": 1.0},
    "ar1": {"noise_correlation": gaia_dr4.NOISE_CORRELATION, "error_scale": gaia_dr4.ERROR_SCALE},
}


def _jsonable(value):
    """NumPy and JAX scalars and arrays as plain Python values."""
    return np.asarray(value).tolist()


def _settings(model: str) -> dict:
    return dict(MODELS[model])


def _k_errors(fit, dis) -> tuple[list[float], bool]:
    """Laplace standard errors of the semi-amplitudes in km/s, and the check's validity.

    The covariance is that of numpyro's unconstrained coordinates; a ``Uniform(lo, hi)``
    semi-amplitude is ``lo + (hi - lo) sigmoid(u)``, so ``dk/du = (k - lo)(hi - k) /
    (hi - lo)``.
    """
    check = fit.laplace_check()
    spec = dis.orbit.k
    lo, hi = np.asarray(spec.lo, dtype=float), np.asarray(spec.hi, dtype=float)
    k = np.asarray(fit.orbit()["k"], dtype=float)
    errors = []
    for j in range(k.size):
        i = check.labels.index(f"k[{j}]")
        jacobian = (k[j] - lo[j]) * (hi[j] - k[j]) / (hi[j] - lo[j])
        errors.append(float(jacobian * math.sqrt(check.covariance[i, i])))
    return errors, bool(check.valid)


def run(source_id: int, model: str, t_conj: str = "gaia", errors: bool = False) -> dict:
    star = gaia_dr4.fetch_gaia_dr4(source_id)
    orbit = star.sb2_orbit
    record: dict = {"source_id": source_id, "model": model, "t_conj_mode": t_conj}
    if orbit is None or star.spectra is None:
        record["skipped"] = "no double-lined solution or no epoch spectra"
        return record
    light = None if star.light_fractions() is not None else (0.5, 0.5)
    settings = _settings(model)
    dis = star.disentangler(light=light, t_conj=t_conj, **settings)
    names = [s.name for s in dis.components]
    start = time.time()
    fit = dis.fit()
    wall = time.time() - start
    fitted = fit.orbit()
    published_k = {
        "primary": (orbit.semi_amplitude_primary, orbit.errors["semi_amplitude_primary"]),
        "secondary": (orbit.semi_amplitude_secondary, orbit.errors["semi_amplitude_secondary"]),
    }
    record.update(
        {
            "solution_type": orbit.solution_type,
            "subtype": orbit.subtype,
            "grvs": star.info.get("external_apparent_grvs"),
            "n_epochs": dis.dataset.n_epochs,
            "light": [float(s.light) for s in dis.components],
            "light_published": star.light_fractions() is not None,
            "names": names,
            "period": float(fitted["period"]),
            "period_nss": orbit.period,
            "period_nss_error": orbit.period_error,
            "k": [float(v) for v in np.asarray(fitted["k"])],
            "k_nss": [published_k[n][0] for n in names],
            "k_nss_error": [published_k[n][1] for n in names],
            "ecc": float(fitted.get("ecc", 0.0)),
            "ecc_nss": orbit.ecc,
            "ecc_nss_error": orbit.errors.get("eccentricity", math.nan),
            "t_conj": float(fitted["t_conj"]),
            # The conjunction of the first declared component, which is the NSS
            # secondary's where the solution has K1 > K2.
            "t_conj_nss": float(gaia_dr4._elements(orbit, source_id)["t_conj"]),
            "z_rms": float(fit.z_rms),
            "converged": "(converged)" in fit.summary().splitlines()[0],
            "fit_line": fit.summary().splitlines()[0],
            "wall_s": wall,
            "noise_correlation": settings["noise_correlation"],
            "error_scale": settings["error_scale"],
        }
    )
    if errors:
        record["k_error"], record["laplace_valid"] = _k_errors(fit, dis)
    phase = (record["t_conj"] - record["t_conj_nss"]) / orbit.period
    record["t_conj_offset_phase"] = phase - round(phase)
    # The fitted semi-amplitudes against the published ones in the declared order and in
    # the reverse order: the closer of the two says whether the names stayed on their stars.
    k, k_nss = np.asarray(record["k"]), np.asarray(record["k_nss"])
    record["swapped"] = bool(np.abs(k - k_nss[::-1]).sum() < np.abs(k - k_nss).sum())
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="gaia_dr4_nss.jsonl")
    parser.add_argument("--sources", nargs="*", type=int, default=list(SOURCES))
    parser.add_argument("--models", nargs="*", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--t-conj", choices=("gaia", "scan"), default="gaia")
    parser.add_argument(
        "--errors", action="store_true", help="add Laplace errors of K (one Hessian per fit)"
    )
    args = parser.parse_args()
    # One DataLink request per product for every source, then each source from the cache.
    gaia_dr4.prefetch(args.sources)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as handle:
        for source_id in args.sources:
            for model in args.models:
                try:
                    record = run(source_id, model, args.t_conj, args.errors)
                except Exception as exc:  # recorded, so that one source does not stop the run
                    record = {"source_id": source_id, "model": model, "error": repr(exc)}
                line = json.dumps(record, default=_jsonable)
                handle.write(line + "\n")
                handle.flush()
                print(line, flush=True)


if __name__ == "__main__":
    main()
