"""Measurements on the built late-B BOSZ boxes that their registry caveats quote.

For ``bosz2024-lateb-rvs`` and ``bosz2024-lateb-r20000`` (and, for reference, the cached
``bosz2024-hot-rvs`` and ``bosz2024-fgk-rvs`` where present) this prints:

1. the size of the cached file and the pixel count of the band;
2. the interpolation error from ``crossval_library`` at doubled node spacing, cubic and
   linear, over the whole band and, for the late-B boxes, per held-out temperature;
3. in the RVS band, the depths of Ca II 8542 and of the Paschen members P12-P17, and the
   fraction of the band within 1 and 0.5 percent of the continuum, at log g 4.0 and
   [M/H] 0 from 10,000 to 16,000 K;
4. in the optical, the half-widths of H-delta, H-gamma, H-beta and H-alpha at depths of
   1 and 5 percent of the continuum, at the same nodes;
5. the wavelength medium measured from the Balmer cores of the optical build;
6. with ``--archive``, the archive's answer to a HEAD request for every shard the box
   requests: how many are published, their total size and their Last-Modified dates.

Every number quoted in ``internal/research/2026-12-16-hot-libraries/README.md`` and in the
registry caveats of the two boxes is printed here and written to ``library_checks.json``
in ``--out``.

    python scripts/bosz_lateb_checks.py --out internal/research/2026-12-16-hot-libraries
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
from pathlib import Path

import numpy as np

import albireo as ab
from albireo.gaia import RVS_BAND
from albireo.grids import vacuum_to_air
from albireo.library import (
    _bosz_url,
    _library_cache_path,
    _lookup_library,
    line_core_medium,
)

# Vacuum wavelengths (NIST), converted to air with albireo's converter for the air-scale
# libraries.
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
TEFFS = (10000.0, 12000.0, 14000.0, 16000.0)


def node(library, teff, logg=4.0, mh=0.0):
    """The stored normalized spectrum at one node."""
    hit = np.flatnonzero(
        (library.nodes[:, 0] == teff) & (library.nodes[:, 1] == logg) & (library.nodes[:, 2] == mh)
    )
    if hit.size != 1:
        raise KeyError((teff, logg, mh))
    return library.normalized[hit[0]]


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
    """``crossval_library`` overall and the rms per held-out temperature.

    The held-out set is the one ``crossval_library`` uses on a complete box: every other
    node along each axis of five or more values. The per-temperature figures repeat its
    computation on that set.
    """
    from albireo.library import (
        HULL_MARGIN_TOL,
        _hull_margins,
        _in_node_blocks,
        _normalized_spectra,
        library_interpolator,
    )

    overall = ab.crossval_library(library, method=method)
    axes = library.axes()
    keep = np.ones(library.n_nodes, dtype=bool)
    for i, values in enumerate(axes):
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
    # Whether held-out nodes on the stored temperatures (only log g or [M/H] held out) are
    # better predicted than those between them.
    return {**overall, "per_teff": per_teff}


def rvs_checks(library):
    wave = library.wave
    out = {}
    band = (float(vacuum_to_air(RVS_BAND[0])), float(vacuum_to_air(RVS_BAND[1])))
    inside = (wave >= band[0]) & (wave <= band[1])
    for teff in TEFFS:
        flux = node(library, teff)
        row = {
            "ca_ii_8542": depth_at(wave, flux, float(vacuum_to_air(CA_II_8542_VACUUM)), 0.5),
            **{
                name: depth_at(wave, flux, float(vacuum_to_air(centre)), 1.0)
                for name, centre in PASCHEN_VACUUM.items()
            },
            "band_within_1pc": float(np.mean(flux[inside] > 0.99)),
            "band_within_0p5pc": float(np.mean(flux[inside] > 0.995)),
            "band_mean_depth": float(1.0 - np.mean(flux[inside])),
        }
        # The highest flux between neighbouring members: whether the wings meet.
        centres = sorted(float(vacuum_to_air(c)) for c in PASCHEN_VACUUM.values())
        row["between_members_max_flux"] = [
            float(flux[(wave > a) & (wave < b)].max()) for a, b in itertools.pairwise(centres)
        ]
        out[f"{teff:.0f}"] = row
    return out


def optical_checks(library):
    wave = library.wave
    out = {}
    for teff in TEFFS:
        flux = node(library, teff)
        out[f"{teff:.0f}"] = {
            name: {
                "depth": depth_at(wave, flux, float(vacuum_to_air(centre)), 1.0),
                "half_width_1pc": half_width(wave, flux, float(vacuum_to_air(centre)), 0.01),
                "half_width_5pc": half_width(wave, flux, float(vacuum_to_air(centre)), 0.05),
            }
            for name, centre in BALMER_VACUUM.items()
        }
    middle = library.normalized[library.n_nodes // 2]
    blue = wave <= 5000.0
    verdict = line_core_medium(wave[blue], middle[blue])
    out["medium"] = {
        "node": [float(v) for v in library.nodes[library.n_nodes // 2]],
        "medium": verdict["medium"],
        "ratio": verdict["ratio"],
        "n_lines": verdict["n_lines"],
        "residuals": verdict["residuals"],
    }
    try:
        line_core_medium(wave, middle)
        out["medium"]["registry_check_runs"] = True
    except ValueError as exc:
        out["medium"]["registry_check_runs"] = False
        out["medium"]["registry_check_message"] = str(exc).split(".")[0]
    return out


def archive_check(name, workers=4, attempts=5):
    """HEAD every shard a registered BOSZ box requests: published, bytes, Last-Modified.

    An HTTP error answer (404) counts as unpublished; a connection that fails is retried.
    """
    lib = _lookup_library(name)
    nodes = list(itertools.product(lib.axes["teff"], lib.axes["logg"], lib.axes["mh"]))

    def head(node):
        url = _bosz_url(*node, **lib.fixed)
        request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "albireo"})
        for attempt in range(attempts):
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    return (
                        int(response.headers["Content-Length"]),
                        response.headers["Last-Modified"],
                    )
            except urllib.error.HTTPError:
                return None
            except (urllib.error.URLError, TimeoutError):
                if attempt == attempts - 1:
                    raise
                time.sleep(5.0 * (attempt + 1))
        return None

    with ThreadPoolExecutor(workers) as pool:
        answers = list(pool.map(head, nodes))
    published = [a for a in answers if a is not None]
    dates = sorted(parsedate_to_datetime(modified) for _, modified in published)
    total = sum(size for size, _ in published)
    return {
        "n_requested": len(nodes),
        "n_published": len(published),
        "download_mb": round(total / 1e6, 1),
        "mean_shard_mb": round(total / max(len(published), 1) / 1e6, 3),
        "last_modified": [f"{dates[0]:%Y-%m-%d}", f"{dates[-1]:%Y-%m-%d}"] if dates else [],
        "registry_download_mb": lib.download_mb,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--archive",
        action="store_true",
        help="also HEAD every shard of the late-B box at the archive (455 requests)",
    )
    args = parser.parse_args(argv)

    results = {}
    if args.archive:
        # Both late-B entries request the same shards, so one of them is asked for.
        archive = archive_check("bosz2024-lateb-rvs")
        results["archive"] = archive
        print(
            f"archive: {archive['n_published']} of {archive['n_requested']} shards published, "
            f"{archive['download_mb']} MB ({archive['mean_shard_mb']} MB per shard; the "
            f"registry states {archive['registry_download_mb']} MB), Last-Modified "
            f"{archive['last_modified'][0]} to {archive['last_modified'][-1]}"
        )
    for name in (
        "bosz2024-lateb-rvs",
        "bosz2024-lateb-r20000",
        "bosz2024-hot-rvs",
        "bosz2024-fgk-rvs",
    ):
        path = _library_cache_path(_lookup_library(name))
        if not path.is_file():
            print(f"{name}: not cached, skipped")
            continue
        # fetch_library reads a cache written in an earlier form with the registry's
        # label names, and verifies its digest.
        library = ab.fetch_library(name, progress=False)
        entry = {
            "cache_mb": round(path.stat().st_size / 1e6, 1),
            "n_nodes": library.n_nodes,
            "n_pix": library.n_pix,
            "wave": [float(library.wave[0]), float(library.wave[-1])],
            "content_sha256": library.meta.get("content_sha256"),
        }
        late_b = name.startswith("bosz2024-lateb")
        for method in ("cubic", "linear"):
            if late_b:
                entry[f"crossval_{method}"] = crossval_by_teff(library, method)
            else:
                entry[f"crossval_{method}"] = ab.crossval_library(library, method=method)
        print(
            f"{name}: {library.n_nodes} nodes x {library.n_pix} px, {entry['cache_mb']} MB; "
            f"crossval at doubled spacing, cubic rms {entry['crossval_cubic']['rms']:.5f} "
            f"(p95 {entry['crossval_cubic']['p95']:.5f}, max {entry['crossval_cubic']['max']:.4f}, "
            f"{entry['crossval_cubic']['n_tested']} held out), linear rms "
            f"{entry['crossval_linear']['rms']:.5f}"
        )
        if late_b:
            for method in ("cubic", "linear"):
                cells = ", ".join(
                    f"{t} K {v['rms']:.5f}"
                    for t, v in entry[f"crossval_{method}"]["per_teff"].items()
                )
                print(f"  {method} rms per held-out Teff: {cells}")
        if name == "bosz2024-lateb-rvs":
            entry["rvs"] = rvs_checks(library)
            for teff, row in entry["rvs"].items():
                paschen = ", ".join(f"{k} {row[k]:.3f}" for k in PASCHEN_VACUUM)
                print(
                    f"  {teff} K, log g 4.0: Ca II 8542 depth {row['ca_ii_8542']:.3f}; {paschen}; "
                    f"band within 1% of continuum {row['band_within_1pc']:.1%}, within 0.5% "
                    f"{row['band_within_0p5pc']:.1%}; mean depth {row['band_mean_depth']:.4f}; "
                    f"highest flux between members {np.round(row['between_members_max_flux'], 4)}"
                )
        if name == "bosz2024-lateb-r20000":
            entry["optical"] = optical_checks(library)
            for teff in (f"{t:.0f}" for t in TEFFS):
                cells = "; ".join(
                    f"{line} depth {v['depth']:.3f}, half-width {v['half_width_1pc']:.1f} A at 1%, "
                    f"{v['half_width_5pc']:.1f} A at 5%"
                    for line, v in entry["optical"][teff].items()
                )
                print(f"  {teff} K, log g 4.0: {cells}")
            medium = entry["optical"]["medium"]
            print(
                f"  medium from the Balmer cores at {medium['node']}: {medium['medium']} "
                f"(ratio {medium['ratio']:.1f}, {medium['n_lines']} lines); the registry's "
                f"check over the whole band runs: {medium['registry_check_runs']}"
            )
        results[name] = entry
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "library_checks.json"
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"written {path}")


if __name__ == "__main__":
    main()
