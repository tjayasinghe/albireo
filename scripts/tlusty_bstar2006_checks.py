"""Measurements on the built TLUSTY BSTAR2006 entries that their registry caveats quote.

For ``tlusty-bstar2006-rvs`` and ``tlusty-bstar2006-r20000`` this prints:

1. the size of the cached file and the pixel count of the band;
2. the interpolation error from ``crossval_library`` at doubled node spacing, cubic and
   linear, over the whole band and per held-out temperature;
3. in the RVS band, the depths of Ca II 8542 and of the Paschen members P12-P17 and the
   fraction of the band within 1 percent of the continuum, at log g 4.0 from 15,000 to
   30,000 K;
4. in the optical, the half-widths of H-delta to H-alpha at depths of 1 and 5 percent of the
   continuum, at the same nodes, and the medium measured from the line cores;
5. where the LTE BOSZ late-B boxes overlap them (15,000 and 16,000 K, log g 3.0-4.5,
   [M/H] 0): the rms and largest difference of the normalized spectra, the ratio of the
   continua, the depths of selected lines in both, and the labels each family fits to the
   other's spectrum (``--cross-fits``).

Every number quoted in the registry caveats of the two entries, in ``docs/api/library.md``
and in ``internal/research/2026-12-16-hot-libraries/README.md`` is printed here and written
to ``tlusty_checks.json`` in ``--out``.

    python scripts/tlusty_bstar2006_checks.py --out internal/research/2026-12-16-hot-libraries
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from numpy.polynomial import chebyshev
from scipy.optimize import least_squares

import albireo as ab
from albireo.gaia import RVS_BAND
from albireo.grids import vacuum_to_air
from albireo.library import _library_cache_path, _lookup_library, line_core_medium

jax.config.update("jax_enable_x64", True)

# Vacuum wavelengths (NIST), converted to air with albireo's converter: both families are
# on the air scale.
PASCHEN_VACUUM = {
    "P17": 8469.581,
    "P16": 8504.819,
    "P15": 8547.731,
    "P14": 8600.754,
    "P13": 8667.398,
    "P12": 8752.876,
}
CA_II_8542_VACUUM = 8544.438
BALMER_VACUUM = {
    "H-delta": 4102.8991,
    "H-gamma": 4341.6837,
    "H-beta": 4862.6830,
    "H-alpha": 6564.6127,
}
# Lines compared between the families; air wavelengths of the strongest component.
OPTICAL_LINES_AIR = {
    "He I 4026": 4026.19,
    "Si II 4128": 4128.07,
    "He I 4471": 4471.48,
    "Mg II 4481": 4481.13,
    "He I 4922": 4921.93,
    "He I 5876": 5875.62,
    "Si II 6347": 6347.11,
    "He I 6678": 6678.15,
}
TEFFS = (15000.0, 18000.0, 20000.0, 25000.0, 30000.0)
SEAM_TEFFS = (15000.0, 16000.0)
SEAM_LOGGS = (3.0, 3.5, 4.0, 4.5)
PAIRS = {
    "tlusty-bstar2006-rvs": "bosz2024-lateb-rvs",
    "tlusty-bstar2006-r20000": "bosz2024-lateb-r20000",
}


def row_of(library, labels):
    labels = np.asarray(labels, dtype=float)
    hit = np.flatnonzero(np.all(library.nodes == labels[None, : library.nodes.shape[1]], axis=1))
    if hit.size != 1:
        raise KeyError(tuple(labels))
    return int(hit[0])


def depth_at(wave, flux, centre_air, window=1.0):
    """1 minus the lowest flux within ``window`` Angstrom of a line centre."""
    inside = np.abs(wave - centre_air) <= window
    return float(1.0 - flux[inside].min())


def half_width(wave, flux, centre_air, level, reach=150.0):
    """Mean of the blue and red distances at which 1 - flux first falls below ``level``."""
    sides = []
    core = int(np.argmin(np.abs(wave - centre_air)))
    for direction in (-1, 1):
        i = core
        while 0 < i < wave.size - 1 and abs(wave[i] - centre_air) < reach:
            if 1.0 - flux[i] < level:
                break
            i += direction
        sides.append(abs(wave[i] - centre_air))
    return float(np.mean(sides))


def crossval_by_teff(library, method):
    """``crossval_library`` overall and the rms per held-out temperature (as in the BOSZ checks)."""
    from albireo.library import (
        HULL_MARGIN_TOL,
        _hull_margins,
        _in_node_blocks,
        _normalized_spectra,
        library_interpolator,
    )

    overall = ab.crossval_library(library, method=method)
    keep = np.ones(library.n_nodes, dtype=bool)
    for i, values in enumerate(library.axes()):
        if values.size >= 5:
            keep &= np.isin(library.nodes[:, i], values[::2])
    reduced = library.replace(
        nodes=library.nodes[keep],
        normalized=library.normalized[keep],
        log_continuum=library.log_continuum[keep],
    )
    interpolator = library_interpolator(reduced, method=method)
    test = np.flatnonzero(~keep)
    margin = _in_node_blocks(_hull_margins, interpolator, library.nodes[test])
    test = test[margin >= -HULL_MARGIN_TOL]
    predicted = _in_node_blocks(_normalized_spectra, interpolator, library.nodes[test])
    error = predicted - library.normalized[test]
    per_teff = {}
    for teff in np.unique(library.nodes[test, 0]):
        rows = library.nodes[test, 0] == teff
        per_teff[f"{teff:.0f}"] = {
            "n": int(rows.sum()),
            "rms": float(np.sqrt(np.mean(error[rows] ** 2))),
            "max": float(np.max(np.abs(error[rows]))),
        }
    row, pixel = np.unravel_index(np.argmax(np.abs(error)), error.shape)
    max_at = {
        "labels": [float(v) for v in library.nodes[test[row]]],
        "wave": float(library.wave[pixel]),
        "error": float(error[row, pixel]),
    }
    return {**overall, "per_teff": per_teff, "max_at": max_at}


def rvs_checks(library):
    wave = library.wave
    band = (float(vacuum_to_air(RVS_BAND[0])), float(vacuum_to_air(RVS_BAND[1])))
    inside = (wave >= band[0]) & (wave <= band[1])
    centres = sorted(float(vacuum_to_air(c)) for c in PASCHEN_VACUUM.values())
    out = {}
    for teff in TEFFS:
        flux = library.normalized[row_of(library, (teff, 4.0))]
        out[f"{teff:.0f}"] = {
            "ca_ii_8542": depth_at(wave, flux, float(vacuum_to_air(CA_II_8542_VACUUM)), 0.5),
            **{
                name: depth_at(wave, flux, float(vacuum_to_air(centre)), 1.0)
                for name, centre in PASCHEN_VACUUM.items()
            },
            "band_within_1pc": float(np.mean(flux[inside] > 0.99)),
            "band_mean_depth": float(1.0 - np.mean(flux[inside])),
            "between_members_max_flux": [
                float(flux[(wave > a) & (wave < b)].max()) for a, b in itertools.pairwise(centres)
            ],
        }
    return out


def optical_checks(library):
    wave = library.wave
    out = {}
    for teff in TEFFS:
        flux = library.normalized[row_of(library, (teff, 4.0))]
        out[f"{teff:.0f}"] = {
            name: {
                "depth": depth_at(wave, flux, float(vacuum_to_air(centre)), 1.0),
                "half_width_1pc": half_width(wave, flux, float(vacuum_to_air(centre)), 0.01),
                "half_width_5pc": half_width(wave, flux, float(vacuum_to_air(centre)), 0.05),
            }
            for name, centre in BALMER_VACUUM.items()
        }
    middle = library.normalized[library.n_nodes // 2]
    verdict = line_core_medium(wave, middle)
    out["medium"] = {
        "node": [float(v) for v in library.nodes[library.n_nodes // 2]],
        "medium": verdict["medium"],
        "ratio": verdict["ratio"],
        "n_lines": verdict["n_lines"],
    }
    return out


def seam(tlusty, bosz):
    """TLUSTY against BOSZ at the shared nodes, on the TLUSTY pixels."""
    wave = tlusty.wave
    out = {}
    for teff, logg in itertools.product(SEAM_TEFFS, SEAM_LOGGS):
        t = tlusty.normalized[row_of(tlusty, (teff, logg))]
        j = row_of(bosz, (teff, logg, 0.0))
        b = np.interp(wave, bosz.wave, bosz.normalized[j])
        ratio = np.exp(
            tlusty.log_continuum[row_of(tlusty, (teff, logg))]
            - np.interp(wave, bosz.wave, bosz.log_continuum[j])
        )
        row = {
            "rms": float(np.sqrt(np.mean((t - b) ** 2))),
            "max": float(np.max(np.abs(t - b))),
            "mean_depth_tlusty": float(1.0 - t.mean()),
            "mean_depth_bosz": float(1.0 - b.mean()),
            "continuum_ratio_mean": float(ratio.mean()),
            "continuum_ratio_min": float(ratio.min()),
            "continuum_ratio_max": float(ratio.max()),
        }
        lines = {}
        if wave[0] < 5000.0:
            for name, centre in OPTICAL_LINES_AIR.items():
                lines[name] = (depth_at(wave, t, centre, 0.5), depth_at(wave, b, centre, 0.5))
            for name in ("H-gamma", "H-beta"):
                centre = float(vacuum_to_air(BALMER_VACUUM[name]))
                lines[name] = (depth_at(wave, t, centre), depth_at(wave, b, centre))
                for offset in (5.0, 10.0, 20.0):
                    at = np.abs(wave - (centre + offset)) <= 0.5
                    lines[f"{name} +{offset:.0f} A flux"] = (
                        float(t[at].mean()),
                        float(b[at].mean()),
                    )
        else:
            lines["Ca II 8542"] = (
                depth_at(wave, t, float(vacuum_to_air(CA_II_8542_VACUUM)), 0.5),
                depth_at(wave, b, float(vacuum_to_air(CA_II_8542_VACUUM)), 0.5),
            )
            for name in ("P16", "P14", "P13", "P12"):
                centre = float(vacuum_to_air(PASCHEN_VACUUM[name]))
                lines[name] = (depth_at(wave, t, centre), depth_at(wave, b, centre))
        row["lines_tlusty_bosz"] = lines
        out[f"{teff:.0f}/{logg:.1f}"] = row
    return out


def make_model(library, fixed_mh):
    """Normalized spectrum of ``library`` at (teff, logg), [M/H] fixed where it has an axis."""
    interpolator = ab.library_interpolator(library)
    has_mh = "mh" in library.label_names

    @jax.jit
    def model(teff, logg):
        labels = jnp.stack([teff, logg, fixed_mh]) if has_mh else jnp.stack([teff, logg])
        return interpolator(labels)[0]

    return model


def cross_fit(data_wave, data_flux, library, *, order):
    """Labels of ``library`` that best match one spectrum, with an additive Chebyshev of
    ``order`` (``None``: none), solved linearly for every trial of the labels."""
    model = make_model(library, 0.0)
    lo = max(data_wave[0], library.wave[0])
    hi = min(data_wave[-1], library.wave[-1])
    inside = (data_wave >= lo) & (data_wave <= hi)
    wave, flux = data_wave[inside], data_flux[inside]
    x = 2.0 * (wave - wave[0]) / (wave[-1] - wave[0]) - 1.0
    basis = chebyshev.chebvander(x, order) if order is not None else None

    def residual(p):
        spectrum = np.interp(wave, library.wave, np.asarray(model(p[0], p[1])))
        r = flux - spectrum
        if basis is not None:
            r = r - basis @ np.linalg.lstsq(basis, r, rcond=None)[0]
        return r

    bounds = library.bounds
    nodes = np.unique(library.nodes[:, :2], axis=0)
    best = min(nodes, key=lambda p: float(np.sum(residual(p) ** 2)))
    fit = least_squares(
        residual,
        best,
        bounds=([bounds["teff"][0], bounds["logg"][0]], [bounds["teff"][1], bounds["logg"][1]]),
        x_scale=[500.0, 0.1],
        diff_step=[1e-5, 1e-4],
    )
    return {
        "teff": float(fit.x[0]),
        "logg": float(fit.x[1]),
        "rms": float(np.sqrt(np.mean(fit.fun**2))),
        "at_bound": bool(
            np.isclose(fit.x[0], bounds["teff"]).any() or np.isclose(fit.x[1], bounds["logg"]).any()
        ),
    }


def cross_fits(tlusty, bosz):
    """TLUSTY 15,000 K spectra fitted with BOSZ, and BOSZ 16,000 K spectra with TLUSTY.

    Each grid is fitted where the other has the spectrum inside its own box: BOSZ reaches
    16,000 K, so a 15,000 K TLUSTY spectrum is interior to it, and TLUSTY starts at
    15,000 K, so a 16,000 K BOSZ spectrum is interior to it.
    """
    out = {}
    for order in (None, 2):
        key = "no nuisance" if order is None else f"chebyshev {order}"
        rows = {}
        for logg in SEAM_LOGGS:
            spectrum = tlusty.normalized[row_of(tlusty, (15000.0, logg))]
            rows[f"tlusty 15000/{logg:.1f} fitted with bosz"] = {
                **cross_fit(tlusty.wave, spectrum, bosz, order=order),
                "true_teff": 15000.0,
                "true_logg": logg,
            }
            spectrum = bosz.normalized[row_of(bosz, (16000.0, logg, 0.0))]
            rows[f"bosz 16000/{logg:.1f} fitted with tlusty"] = {
                **cross_fit(bosz.wave, spectrum, tlusty, order=order),
                "true_teff": 16000.0,
                "true_logg": logg,
            }
        out[key] = rows
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cross-fits", action="store_true")
    args = parser.parse_args(argv)
    results = {}
    for name, partner in PAIRS.items():
        library = ab.fetch_library(name, progress=False)
        size_mb = _library_cache_path(_lookup_library(name)).stat().st_size / 1e6
        entry = {"n_nodes": library.n_nodes, "n_pix": library.n_pix, "cache_mb": size_mb}
        for method in ("cubic", "linear"):
            entry[f"crossval_{method}"] = crossval_by_teff(library, method)
        cubic, linear = entry["crossval_cubic"], entry["crossval_linear"]
        print(
            f"{name}: {library.n_nodes} nodes x {library.n_pix} px, {size_mb:.1f} MB; crossval "
            f"at doubled spacing, cubic rms {cubic['rms']:.5f} (p95 {cubic['p95']:.5f}, max "
            f"{cubic['max']:.4f}, {cubic['n_tested']} held out), linear rms {linear['rms']:.5f}"
        )
        at = cubic["max_at"]
        print(
            f"  cubic largest error {at['error']:+.4f} at {at['wave']:.2f} A, held-out node "
            f"{at['labels']}"
        )
        for method in ("cubic", "linear"):
            per = entry[f"crossval_{method}"]["per_teff"]
            print(
                f"  {method} rms per held-out Teff: "
                + ", ".join(f"{t} K {v['rms']:.5f}" for t, v in per.items())
            )
        if library.wave[0] > 8000.0:
            entry["lines"] = rvs_checks(library)
            for teff, row in entry["lines"].items():
                print(
                    f"  {teff} K, log g 4.0: Ca II 8542 depth {row['ca_ii_8542']:.3f}; "
                    + ", ".join(f"{p} {row[p]:.3f}" for p in PASCHEN_VACUUM)
                    + f"; band within 1% of continuum {100 * row['band_within_1pc']:.1f}%; "
                    f"mean depth {row['band_mean_depth']:.4f}; highest flux between members "
                    f"{np.round(row['between_members_max_flux'], 4)}"
                )
        else:
            entry["lines"] = optical_checks(library)
            for teff in (f"{t:.0f}" for t in TEFFS):
                row = entry["lines"][teff]
                print(
                    f"  {teff} K, log g 4.0: "
                    + "; ".join(
                        f"{n} depth {v['depth']:.3f}, half-width {v['half_width_1pc']:.1f} A at "
                        f"1%, {v['half_width_5pc']:.1f} A at 5%"
                        for n, v in row.items()
                    )
                )
            medium = entry["lines"]["medium"]
            print(
                f"  medium from the line cores at {medium['node']}: {medium['medium']} "
                f"(ratio {medium['ratio']:.1f}, {medium['n_lines']} lines)"
            )
        bosz = ab.fetch_library(partner, progress=False)
        entry["seam"] = seam(library, bosz)
        for key, row in entry["seam"].items():
            print(
                f"  against {partner} at {key}: rms {row['rms']:.4f}, max {row['max']:.3f}, "
                f"mean depth {row['mean_depth_tlusty']:.4f} (non-LTE) vs "
                f"{row['mean_depth_bosz']:.4f} (LTE); continuum ratio "
                f"{row['continuum_ratio_mean']:.3f} ({row['continuum_ratio_min']:.3f}-"
                f"{row['continuum_ratio_max']:.3f})"
            )
            print(
                "    non-LTE / LTE: "
                + "; ".join(
                    f"{n} {a:.3f} / {b:.3f}" for n, (a, b) in row["lines_tlusty_bosz"].items()
                )
            )
        if args.cross_fits:
            entry["cross_fits"] = cross_fits(library, bosz)
            for key, rows in entry["cross_fits"].items():
                for label, fit in rows.items():
                    print(
                        f"  cross-fit ({key}): {label}: Teff {fit['teff']:.0f} "
                        f"({fit['teff'] - fit['true_teff']:+.0f}), log g {fit['logg']:.3f} "
                        f"({fit['logg'] - fit['true_logg']:+.3f}), rms {fit['rms']:.4f}"
                        + (" (at a bound)" if fit["at_bound"] else "")
                    )
                for family in ("tlusty 15000", "bosz 16000"):
                    fits = [f for label, f in rows.items() if label.startswith(family)]
                    dg = [f["logg"] - f["true_logg"] for f in fits]
                    dt = [f["teff"] - f["true_teff"] for f in fits]
                    print(
                        f"  cross-fit ({key}), {family} spectra: log g offsets "
                        f"{min(dg):+.3f} to {max(dg):+.3f}, Teff offsets {min(dt):+.0f} to "
                        f"{max(dt):+.0f} K, {sum(f['at_bound'] for f in fits)} of {len(fits)} "
                        "at a bound of the fitted box"
                    )
        results[name] = entry
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "tlusty_checks.json"
    path.write_text(json.dumps(results, indent=1))
    print(f"written {path}")


if __name__ == "__main__":
    main()
