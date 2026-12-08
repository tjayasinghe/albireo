"""Gaia DR4 by source_id: from the archive to disentangled component spectra.

Gaia DR4 (2 December 2026) publishes one RVS spectrum per field-of-view transit (6.9
billion spectra), the velocities of every transit with G_RVS <= 12, and an orbital solution
for the double-lined binaries the NSS pipeline confirmed. This script takes one such
source from its ``source_id`` to its two component spectra and compares the orbit the
spectra give with the published one.

    python examples/16_gaia_dr4.py                         # Gaia DR4 1605384768664712320
    python examples/16_gaia_dr4.py 1605384768664712320 --light 0.5 0.5
    python examples/16_gaia_dr4.py <source_id> --out components.fits

The first run downloads about 1 MB per source and caches it (the archive took one to two
minutes per source, its initial wait of two to three minutes included, in the week after
the release); later runs read the cache.

What the module does that is not obvious
----------------------------------------
* ``rvs_epoch_parameters_double`` lists the two velocities of a transit in the order the RVS
  pipeline chose for that transit. ``is_reordered`` marks the transits whose two
  components must be exchanged to follow the NSS orbit, as the DR4 RVS paper states; the
  data model's description reads as though the exchange had been applied, and it has not.
  :meth:`~albireo.gaia_dr4.GaiaDR4Source.velocity_table` applies it.
* ``t_periastron`` is counted from ``ref_epoch`` (J2017.5, TCB) in DR4, not from J2016.0
  as in DR3, and the epochs are BJD in TCB minus 2,455,197.5 d. The module converts both to
  BJD in TDB, the scale of albireo's epochs.
* The published ``flux_error`` was obtained by interpolating squared errors, which
  overstates the noise of an interpolated sample, and the interpolation correlates
  neighbouring samples. The defaults of :meth:`~albireo.gaia_dr4.GaiaDR4Source.disentangler`
  correct both (``internal/design.md`` D77).

The light fractions
-------------------
The light fractions are an assumption the spectra cannot check: every recovered line depth
scales as 1 / light. Where the solution publishes ``g_luminosity_ratio`` (G band) the
module uses it and says so; otherwise ``--light`` is required. The default source is a
pair of near-twins (K1/K2 = 0.988), for which equal fractions are the natural assumption
and are what this script declares for it.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

import albireo as ab

DEFAULT_SOURCE = 1605384768664712320


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source_id", nargs="?", default=str(DEFAULT_SOURCE))
    parser.add_argument("--light", nargs=2, type=float, metavar=("PRIMARY", "SECONDARY"))
    parser.add_argument("--t-conj", choices=("gaia", "scan"), default="gaia")
    parser.add_argument("--out", help="write the component spectra to this FITS file")
    args = parser.parse_args()

    star = ab.fetch_gaia_dr4(args.source_id)
    print(star.summary())
    orbit = star.sb2_orbit
    if orbit is None:
        if star.double is None:
            raise SystemExit("no double-lined transits: this source is not an SB2 in Gaia DR4")
        print("no NSS double-lined solution: fitting Gaia's own velocities first")
        orbit = star.rv_orbit()
        print(f"  P = {orbit.period:.6f} d, K = {np.round(orbit.k, 2).tolist()} km/s")

    # Gaia's velocities against the published orbit, components in NSS order.
    if star.double is not None and star.sb2_orbit is not None:
        table = star.velocity_table()
        model = np.stack([star.sb2_orbit.radial_velocity(table.bjd, c) for c in (0, 1)])
        rms = np.sqrt(np.nanmean((table.velocity - model) ** 2, axis=1))
        print(f"Gaia's double-lined velocities about the NSS orbit: rms {np.round(rms, 2)} km/s")

    light = None
    if args.light is not None:
        light = tuple(args.light)
    elif star.source_id == DEFAULT_SOURCE:
        light = (0.5, 0.5)
    dis = star.disentangler(light=light, source=orbit, t_conj=args.t_conj)
    print(dis.dataset.summary())

    start = time.time()
    fit = dis.fit()
    print(fit.summary())
    print(f"fit in {time.time() - start:.0f} s")

    fitted = fit.orbit()
    names = [s.name for s in dis.components]
    published = (
        {"primary": orbit.semi_amplitude_primary, "secondary": orbit.semi_amplitude_secondary}
        if isinstance(orbit, ab.NSSOrbit)
        else dict(zip(orbit.names, orbit.k, strict=True))
    )
    print(f"P  {fitted['period']:.6f} d against {orbit.period:.6f} d")
    for j, name in enumerate(names):
        print(f"K({name})  {fitted['k'][j]:.2f} km/s against {published[name]:.2f} km/s")
    if args.out:
        fit.write_spectra(args.out)
        print(f"component spectra written to {args.out}")


if __name__ == "__main__":
    main()
