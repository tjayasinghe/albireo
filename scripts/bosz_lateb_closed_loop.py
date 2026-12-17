"""Closed-loop test of the late-B BOSZ boxes: B-star SB2s in the RVS band and the optical.

Each system is two stars between 12,000 and 16,000 K rotating at 100 to 250 km/s, rendered
from a late-B box by :func:`albireo.simulate.library_component` and observed by
:func:`albireo.simulate.simulate_dataset`.

- ``--band rvs`` (default): ``bosz2024-lateb-rvs`` through :func:`albireo.gaia.rvs_components`
  and :func:`albireo.gaia.simulate_rvs_dataset`, which call those two functions and then
  deliver the epochs onto the Gaia DR4 epoch grid, at the scanning law's cadence.
- ``--band optical``: ``bosz2024-lateb-r20000`` at 4280-4520 Angstrom (H-gamma with its
  wings, He I 4471, Mg II 4481) through the two functions directly, for a spectrograph of
  resolving power 10,000 observing 20 epochs over 400 days. The window holds one Balmer
  line so that a fit costs about twice an RVS fit rather than five times.

The epochs are disentangled with the period known and the semi-amplitudes and eccentricity
free, and the labels of both stars are fitted against the same library in the epoch
comparison. Three things are measured per system.

1. The semi-amplitudes against the injected ones.
2. Whether the continuum handling removes the hydrogen wings. The recovered components are
   compared with the injected ones, both smoothed to the instrument's line width, as a mean
   depth in the cores of the hydrogen lines and in their wings, and as the constant and
   slope of their difference over the band (the exchange modes that the disentangling
   leaves to its continuum weight).
3. The labels against the injected ones under three fits: the default (an additive
   Chebyshev nuisance of order 2 per star), the control without that nuisance, and the
   default with log g fixed at the injected value, as an eclipsing binary would give it.

With ``--signal`` no fit is run. For each system the epochs are rendered without noise at
the times of the noisy ones, with both stars moving and with each star moving alone, and
the chi-square by which the best static model (the mean over the epochs) misfits them is
printed, weighted by the inverse variances of the noisy epochs. It is the orbital
information the epochs carry before any disentangling, and it is written to
``orbital_signal_<band>.json``.

With ``--truth-start`` every system is also disentangled from the injected semi-amplitudes
with the semi-amplitude scan off, and the potential (the negative log posterior in the
fit's unconstrained coordinates) of the two optima is recorded. A default fit whose
potential lies above that of the fit started at the truth has missed the basin; one whose
potential lies below it has found a solution the data prefer. ``--start truth`` runs only
the fit started at the truth, for comparison with the potential a default run recorded.

With ``--library tlusty`` the stars are early-B (system E1, 17,300 and 23,500 K) and are
rendered from and fitted against ``tlusty-bstar2006-rvs`` or ``tlusty-bstar2006-r20000``,
the non-LTE entries, which have no metallicity axis; the record is written to
``closed_loop_<band>_tlusty.json``.

With ``--renormalize`` the first system of ``--systems`` is also passed through
``Fit.renormalize_epochs`` at its default 12 Angstrom knots, on epochs whose normalisation
is exact, so that any correction it applies is what it took from the stars. In the
optical a second pass excludes the Balmer lines to the radius at which their wings reach
1 percent, and in both bands a third uses knots every 100 Angstrom.

Every number quoted in ``internal/research/2026-12-16-hot-libraries/README.md`` is printed
here and written to ``closed_loop_<band>.json`` in ``--out``.

    python scripts/bosz_lateb_closed_loop.py --out internal/research/2026-12-16-hot-libraries
    python scripts/bosz_lateb_closed_loop.py --band optical --systems S2,S1 --renormalize \
        --out internal/research/2026-12-16-hot-libraries
    python scripts/bosz_lateb_closed_loop.py --band optical --library tlusty --systems E1 \
        --out internal/research/2026-12-16-hot-libraries
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import jax.numpy as jnp
import numpy as np

import albireo as ab
from albireo.gaia import (
    RVS_BAND,
    RVS_DR4_EPOCH,
    random_times,
    rvs_components,
    rvs_delivered_sigma_kms,
    rvs_model_grid,
    rvs_transit_times,
    simulate_rvs_dataset,
)
from albireo.grids import LogGrid, vacuum_to_air
from albireo.library import library_interpolator
from albireo.population import semi_amplitudes
from albireo.simulate import InstrumentSpec, library_component, simulate_dataset

C_KMS = 299_792.458
LOG_G_SUN = 4.438
FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))

# Paschen members in the RVS band, vacuum Angstrom (NIST), as in albireo's Gaia notes.
PASCHEN_VACUUM = {
    "P17": 8469.581,
    "P16": 8504.819,
    "P15": 8547.731,
    "P14": 8600.754,
    "P13": 8667.398,
}
BALMER_VACUUM = {"H-gamma": 4341.6837}

BANDS = {
    "rvs": {
        "window": RVS_BAND,  # vacuum, as Gaia delivers
        "medium": "vacuum",
        "lines": PASCHEN_VACUUM,
        # The Paschen wings meet across the whole band (library_checks.json), so every pixel
        # outside the cores is a wing pixel.
        "wing_reach": None,
    },
    "optical": {
        "window": (4280.0, 4520.0),  # air
        "medium": "air",
        "lines": {k: float(vacuum_to_air(v)) for k, v in BALMER_VACUUM.items()},
        # H-gamma reaches 1 percent of the continuum 32-41 Angstrom from its centre at
        # 16,000-12,000 K and log g 4.0 (library_checks.json).
        "wing_reach": 50.0,
        "resolving_power": 10_000.0,
        "snr": 150.0,
        "n_epochs": 20,
        "span_days": 400.0,
    },
}

# Two stars each between 12,000 and 16,000 K, rotating at 100 to 250 km/s, off the nodes in
# every label so that the interpolant, not a stored node, is what is recovered. Masses are
# those of main-sequence stars of these temperatures; they set the radii (from log g) and
# the semi-amplitudes.
SYSTEMS = (
    {
        "name": "S1",
        "stars": ({"teff": 15800.0, "logg": 4.10}, {"teff": 12300.0, "logg": 4.30}),
        "vsini": (250.0, 100.0),
        "masses": (5.0, 3.3),
        "mh": -0.10,
    },
    {
        "name": "S2",
        "stars": ({"teff": 14700.0, "logg": 4.05}, {"teff": 13100.0, "logg": 4.20}),
        "vsini": (100.0, 250.0),
        "masses": (4.4, 3.6),
        "mh": 0.15,
    },
    {
        "name": "S3",
        "stars": ({"teff": 13900.0, "logg": 4.20}, {"teff": 13400.0, "logg": 4.25}),
        "vsini": (200.0, 180.0),
        "masses": (4.0, 3.8),
        "mh": 0.0,
    },
)
# An early-B pair for the non-LTE entries, off their nodes in both labels.
SYSTEMS_EARLY_B = (
    {
        "name": "E1",
        "stars": ({"teff": 23500.0, "logg": 3.95}, {"teff": 17300.0, "logg": 4.20}),
        "vsini": (150.0, 90.0),
        "masses": (10.0, 5.5),
        "mh": 0.0,
    },
)
LIBRARIES = {
    "bosz": {"rvs": "bosz2024-lateb-rvs", "optical": "bosz2024-lateb-r20000"},
    "tlusty": {"rvs": "tlusty-bstar2006-rvs", "optical": "tlusty-bstar2006-r20000"},
}
PERIOD, ECC, OMEGA, T_PERI, INCL_DEG = 4.5, 0.05, 1.0, 0.3, 75.0
# Knots wider than the 1 percent radius of the Balmer wings on both sides of a line.
COARSE_SCALE_ANGSTROM = 100.0
NAMES = ("primary", "secondary")


def light_fractions(library, labels, masses, window):
    """Light fractions in the window: R^2 times the library's continuum (H_lambda).

    R follows from the mass and log g. The continuum is the interpolated
    ``log_continuum`` averaged over the window, the quantity the label fit's radius ratio
    uses.
    """
    interp = library_interpolator(library.sliced(*window))
    fluxes = []
    for lab, mass in zip(labels, masses, strict=True):
        _, log_cont = interp(jnp.asarray([lab[axis] for axis in library.label_names]))
        radius2 = mass * 10.0 ** (LOG_G_SUN - lab["logg"])
        fluxes.append(radius2 * float(np.mean(np.exp(np.asarray(log_cont)))))
    fluxes = np.asarray(fluxes)
    return fluxes / fluxes.sum()


def gaussian_smooth(values, sigma_pix):
    """Convolve with a unit-area Gaussian of ``sigma_pix`` pixels, edges reflected."""
    half = int(np.ceil(5 * sigma_pix))
    x = np.arange(-half, half + 1)
    kernel = np.exp(-0.5 * (x / sigma_pix) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(values, half, mode="reflect")
    return np.convolve(padded, kernel, mode="valid")


def wing_metrics(wave, injected, recovered, vsini, sigma_kms, dv_kms, setup):
    """Core and wing depths of injected and recovered, both smoothed to the line width.

    The core of a hydrogen line is the rotational half-width plus two line-spread sigmas
    either side of its centre. The wings are the pixels of the window outside the cores
    and, where ``wing_reach`` is set, within that many Angstrom of a centre. The difference
    is fitted with a constant and a slope over the window (x from -1 to 1).
    """
    window, lines, reach = setup["window"], setup["lines"], setup["wing_reach"]
    sigma_pix = sigma_kms / dv_kms
    inj = gaussian_smooth(injected, sigma_pix)
    rec = gaussian_smooth(recovered, sigma_pix)
    inside = (wave >= window[0]) & (wave <= window[1])
    half = (vsini + 2.0 * sigma_kms) / C_KMS
    core = np.zeros_like(inside)
    near = np.zeros_like(inside)
    for centre in lines.values():
        core |= np.abs(wave / centre - 1.0) <= half
        near |= np.abs(wave - centre) <= (reach if reach is not None else np.inf)
    wings = inside & near & ~core
    core &= inside
    x = np.interp(wave[inside], window, (-1.0, 1.0))
    slope, constant = np.polyfit(x, (rec - inj)[inside], 1)
    step = np.gradient(wave)
    return {
        "core_depth_injected": float(-np.mean(inj[core])),
        "core_depth_recovered": float(-np.mean(rec[core])),
        "wing_depth_injected": float(-np.mean(inj[wings])),
        "wing_depth_recovered": float(-np.mean(rec[wings])),
        "ew_injected_angstrom": float(-np.sum(inj[inside] * step[inside])),
        "ew_recovered_angstrom": float(-np.sum(rec[inside] * step[inside])),
        "difference_constant": float(constant),
        "difference_slope": float(slope),
        "difference_rms": float(np.sqrt(np.mean((rec - inj)[inside] ** 2))),
        "wing_fraction_of_window": float(wings.sum() / inside.sum()),
    }


def label_summary(match, truth_rows):
    out = {}
    values = match.labels
    try:
        errors = match.errors("laplace")
    except (ValueError, np.linalg.LinAlgError):
        errors = {}
    ratio = match.flux_ratio
    for name, truth in zip(NAMES, truth_rows, strict=True):
        row = {}
        for key in ("teff", "logg", "mh", "vsini", "v_kms"):
            if key in values[name]:
                row[key] = float(values[name][key])
                err = errors.get(name, {}).get(key)
                row[f"{key}_err"] = None if err is None else float(err)
                if key in truth:
                    row[f"{key}_offset"] = float(values[name][key] - truth[key])
        row["flux_fraction"] = float(ratio[name])
        out[name] = row
    return out


def fit_labels(fit, library, logg, offset_order):
    stars = {
        name: ab.StarLabels(
            library=library,
            teff=ab.Between(*library.bounds["teff"]),
            logg=logg[i],
            vsini=ab.Between(0.0, 350.0),
            v_kms=ab.Between(-40.0, 40.0),
        )
        for i, name in enumerate(NAMES)
    }
    t0 = time.perf_counter()
    match = fit.match_labels(stars, offset_order=offset_order)
    return match, time.perf_counter() - t0


def simulate_rvs(library, labels, vsini, light, orbit, kmax, *, snr, n_epochs, seed):
    grid = rvs_model_grid(kmax + 30.0, vsini_max_kms=max(vsini), length_multiple=512)
    components = rvs_components(library, labels, grid, vsini_kms=vsini)
    dataset, truth = simulate_rvs_dataset(
        components,
        grid,
        bjd=rvs_transit_times(n_epochs, release="dr4", seed=seed),
        light_fractions=light,
        orbit=orbit,
        snr=snr,
        product=RVS_DR4_EPOCH,
        library=library,
        seed=seed,
    )
    sigma = rvs_delivered_sigma_kms(RVS_DR4_EPOCH, simulation_dv_kms=grid.dv_kms)
    return {
        "dataset": dataset,
        "grid": grid,
        "components": truth.simulation.components,
        "instrument": "RVS",
        "sigma_kms": float(sigma),
        "noise_correlation": {"RVS": float(np.mean(truth.delivery.lag1))},
    }


def simulate_optical(library, labels, vsini, light, orbit, kmax, *, setup, seed, snr=None):
    window = setup["window"]
    sigma = C_KMS / setup["resolving_power"] / FWHM_PER_SIGMA
    sigma_lib = C_KMS / library.resolving_power / FWHM_PER_SIGMA
    margin = (kmax + 30.0 + max(vsini) + 5.0 * sigma) / C_KMS
    grid = LogGrid.from_wavelength_range(window[0] * (1 - margin), window[1] * (1 + margin), 2.0)
    pad = 2.0
    sliced = library.sliced(grid.wave[0] - pad, grid.wave[-1] + pad)
    components = [
        library_component(sliced, lab, grid, medium="air", vsini_kms=v)
        for lab, v in zip(labels, vsini, strict=True)
    ]
    # Sampled at 2.5 pixels per resolution element, as a slit spectrograph is.
    native = LogGrid.from_wavelength_range(
        window[0], window[1], C_KMS / setup["resolving_power"] / 2.5
    )
    spec = InstrumentSpec(
        wave=np.asarray(native.wave),
        # The components carry the library's R = 20,000 already, so the simulator applies
        # the quadrature difference, as simulate_rvs_dataset does.
        sigma_v_lsf=float(np.sqrt(sigma**2 - sigma_lib**2)),
        snr=setup["snr"] if snr is None else snr,
    )
    dataset, truth = simulate_dataset(
        grid,
        components,
        bjd=random_times(setup["n_epochs"], setup["span_days"], start=2460000.0, seed=seed),
        instruments={"SPEC": spec},
        light_fractions=light,
        orbit=orbit,
        v_bary=np.zeros(setup["n_epochs"]),
        frame="barycentric",
        seed=seed,
    )
    # The epochs record the full instrumental width and the air scale, as a reader would.
    dataset = ab.Dataset(
        epochs=tuple(
            dataclasses.replace(epoch, lsf_sigma_kms=float(sigma), medium="air")
            for epoch in dataset
        ),
        frame=dataset.frame,
    )
    return {
        "dataset": dataset,
        "grid": grid,
        "components": truth.components,
        "instrument": "SPEC",
        "sigma_kms": float(sigma),
        "noise_correlation": None,
    }


def fit_record(fit, seconds):
    return {
        "k_recovered": [float(fit.star(n)["k"]) for n in NAMES],
        "ecc_recovered": float(fit.orbit()["ecc"]),
        "z_rms": float(fit.z_rms),
        "potential": float(fit.result.potential),
        "num_steps": int(fit.result.num_steps),
        "converged": bool(fit.result.converged),
        "seconds": float(seconds),
    }


def orbital_signal(system, library, band, *, snr, n_epochs, seed):
    """Chi-square excess of a static model over the noise-free epochs, by which star moves."""
    setup = BANDS[band]
    labels = [{**star, "mh": system["mh"]} for star in system["stars"]]
    vsini = system["vsini"]
    k1, k2 = semi_amplitudes(*system["masses"], PERIOD, ECC, np.radians(INCL_DEG))
    lib = library if setup["medium"] == "air" else library.in_medium("vacuum")
    light = light_fractions(lib, labels, system["masses"], setup["window"])

    def render(ks, epoch_snr):
        orbit = ab.OrbitParams(period=PERIOD, t_peri=T_PERI, ecc=ECC, omega=OMEGA, k=ks, gamma=0.0)
        if band == "rvs":
            sim = simulate_rvs(
                library,
                labels,
                vsini,
                light,
                orbit,
                max(k1, k2),
                snr=epoch_snr,
                n_epochs=n_epochs,
                seed=seed,
            )
        else:
            sim = simulate_optical(
                library,
                labels,
                vsini,
                light,
                orbit,
                max(k1, k2),
                setup=setup,
                seed=seed,
                snr=epoch_snr,
            )
        return sim["dataset"]

    noisy = render((k1, k2), snr if band == "rvs" else setup["snr"])
    ivar = np.stack([np.asarray(e.ivar) for e in noisy])
    good = ivar > 0
    out = {
        "light_fractions": [float(v) for v in light],
        "k_injected": [float(k1), float(k2)],
        "n_samples": int(good.sum()),
        "median_sigma": float(np.median(1.0 / np.sqrt(ivar[good]))),
    }
    for key, ks in (("both", (k1, k2)), ("primary", (k1, 0.0)), ("secondary", (0.0, k2))):
        flux = np.stack([np.asarray(e.flux) for e in render(ks, 1e9)])
        deviation = flux - flux.mean(axis=0)
        out[f"chi2_static_{key}"] = float(np.sum(deviation[good] ** 2 * ivar[good]))
        out[f"rms_deviation_{key}"] = float(np.sqrt(np.mean(deviation[good] ** 2)))
    return out


def run_system(
    system,
    library,
    band,
    *,
    snr,
    n_epochs,
    seed,
    renormalize,
    max_steps,
    truth_start=False,
    start="default",
):
    setup = BANDS[band]
    labels = [{**star, "mh": system["mh"]} for star in system["stars"]]
    vsini = system["vsini"]
    k1, k2 = semi_amplitudes(*system["masses"], PERIOD, ECC, np.radians(INCL_DEG))
    orbit = ab.OrbitParams(
        period=PERIOD, t_peri=T_PERI, ecc=ECC, omega=OMEGA, k=(k1, k2), gamma=0.0
    )
    lib = library if setup["medium"] == "air" else library.in_medium("vacuum")
    light = light_fractions(lib, labels, system["masses"], setup["window"])
    if band == "rvs":
        sim = simulate_rvs(
            library, labels, vsini, light, orbit, max(k1, k2), snr=snr, n_epochs=n_epochs, seed=seed
        )
    else:
        sim = simulate_optical(
            library, labels, vsini, light, orbit, max(k1, k2), setup=setup, seed=seed
        )
    dataset, sigma = sim["dataset"], sim["sigma_kms"]

    def declare(start_at):
        return ab.Disentangler(
            dataset,
            components=[ab.Star(NAMES[0], float(light[0])), ab.Star(NAMES[1], float(light[1]))],
            orbit=ab.Orbit(
                period=ab.Known(PERIOD, 1e-4 * PERIOD),
                k=ab.Between([20.0, 20.0], [300.0, 300.0], start_at=start_at),
                ecc=ab.Between(0.0, 0.5),
            ),
            lsf={sim["instrument"]: ab.LSF(sigma_kms=sigma)},
            dv_kms=3.0,
            noise_correlation=sim["noise_correlation"],
        )

    t0 = time.perf_counter()
    if start == "truth":
        fit = declare([k1, k2]).fit(max_steps=max_steps, k_scan=False)
    else:
        fit = declare([0.9 * k1, 1.1 * k2]).fit(max_steps=max_steps)
    seconds = time.perf_counter() - t0
    result = {
        "name": system["name"],
        "band": band,
        "start": start,
        "labels": labels,
        "vsini": list(vsini),
        "masses": list(system["masses"]),
        "light_fractions": [float(v) for v in light],
        "k_injected": [float(k1), float(k2)],
        "k_recovered": [float(fit.star(n)["k"]) for n in NAMES],
        "ecc_recovered": float(fit.orbit()["ecc"]),
        "z_rms": float(fit.z_rms),
        "n_epochs": int(dataset.n_epochs),
        "snr": float(snr if band == "rvs" else setup["snr"]),
        "sigma_kms": sigma,
        "seconds_disentangle": float(seconds),
        "fit": fit_record(fit, seconds),
    }
    print(
        f"  {system['name']}: K {result['k_recovered'][0]:.2f}, {result['k_recovered'][1]:.2f} "
        f"(injected {k1:.2f}, {k2:.2f}); potential {result['fit']['potential']:.2f} after "
        f"{result['fit']['num_steps']} steps; {seconds:.0f} s",
        flush=True,
    )
    if truth_start:
        t0 = time.perf_counter()
        from_truth = declare([k1, k2]).fit(max_steps=max_steps, k_scan=False)
        record = fit_record(from_truth, time.perf_counter() - t0)
        record["spectra"] = None  # filled below, on the same grid
        result["truth_start"] = record
        print(
            f"  from the truth: K {record['k_recovered'][0]:.2f}, {record['k_recovered'][1]:.2f}; "
            f"potential {record['potential']:.2f} after {record['num_steps']} steps "
            f"(default minus truth start: {result['fit']['potential'] - record['potential']:+.2f})",
            flush=True,
        )

    # The recovered components against the injected ones, on the fit's grid.
    fit_grid = fit.dis.grid
    injected = np.stack(
        [np.interp(fit_grid.wave, sim["grid"].wave, np.asarray(c)) for c in sim["components"]]
    )

    def metrics(spectra):
        return {
            name: wing_metrics(
                fit_grid.wave, injected[i], spectra[i], vsini[i], sigma, fit_grid.dv_kms, setup
            )
            for i, name in enumerate(NAMES)
        }

    result["spectra"] = metrics(np.asarray(fit.spectra())[:2])
    if truth_start:
        result["truth_start"]["spectra"] = metrics(np.asarray(from_truth.spectra())[:2])

    lib_fit = lib.sliced(fit_grid.wave[0] - 2.0, fit_grid.wave[-1] + 2.0)
    free_logg = [ab.Between(3.0, 5.0)] * 2
    truth_rows = [{**lab, "vsini": v, "v_kms": 0.0} for lab, v in zip(labels, vsini, strict=True)]
    fits = {}
    for key, logg, order in (
        ("default", free_logg, 2),
        ("no_nuisance", free_logg, None),
        ("logg_fixed", [ab.Fixed(lab["logg"]) for lab in labels], 2),
    ):
        match, seconds = fit_labels(fit, lib_fit, logg, order)
        fits[key] = {"labels": label_summary(match, truth_rows), "seconds": float(seconds)}
    result["label_fits"] = fits

    if renormalize:
        # (knot spacing in Angstrom, excluded ranges): the default, the default with the
        # Balmer lines excluded to their 1 percent radius, and knots wider than the wings.
        variants = {"default": (12.0, ())}
        if setup["wing_reach"] is not None:
            reach = setup["wing_reach"]
            variants["exclude_balmer"] = (
                12.0,
                tuple((c - reach, c + reach) for c in setup["lines"].values()),
            )
        variants["coarse"] = (COARSE_SCALE_ANGSTROM, ())
        result["renormalized"] = {}
        for key, (scale, exclude) in variants.items():
            renorm = fit.renormalize_epochs(scale_angstrom=scale, exclude=exclude)
            corrections = np.concatenate([np.asarray(c) - 1.0 for c in renorm.corrections])
            refit = dataclasses.replace(
                fit, dis=dataclasses.replace(fit.dis, dataset=renorm.dataset)
            )
            match, _ = fit_labels(refit, lib_fit, free_logg, 2)
            result["renormalized"][key] = {
                "scale_angstrom": scale,
                "exclude": [list(r) for r in exclude],
                "correction_rms": float(np.sqrt(np.mean(corrections**2))),
                "correction_max": float(np.max(np.abs(corrections))),
                "pass_rms_median": [float(np.median(row)) for row in renorm.rms],
                "spectra": metrics(np.asarray(refit.spectra())[:2]),
                "labels": label_summary(match, truth_rows),
            }
    return result


def print_spectra(spectra, indent):
    for star, s in spectra.items():
        print(
            f"{indent}{star}: depth, core {s['core_depth_injected']:.4f} -> "
            f"{s['core_depth_recovered']:.4f}; wings {s['wing_depth_injected']:.4f} -> "
            f"{s['wing_depth_recovered']:.4f} ({s['wing_fraction_of_window']:.0%} of the "
            f"window); EW {s['ew_injected_angstrom']:.2f} -> {s['ew_recovered_angstrom']:.2f} A; "
            f"difference constant {s['difference_constant']:+.4f}, slope "
            f"{s['difference_slope']:+.4f}, rms {s['difference_rms']:.4f}"
        )


def print_labels(labels, indent):
    for star, row in labels.items():
        print(
            f"{indent}{star}: Teff {row['teff']:.0f} ({row['teff_offset']:+.0f}), log g "
            f"{row['logg']:.3f} ({row['logg_offset']:+.3f}), "
            + (f"[M/H] {row['mh']:+.3f} ({row['mh_offset']:+.3f}), " if "mh_offset" in row else "")
            + f"vsini {row['vsini']:.1f} "
            f"({row['vsini_offset']:+.1f}), v {row.get('v_kms', float('nan')):+.2f} km/s, "
            f"light {row['flux_fraction']:.3f}"
        )


def report(result):
    k_inj, k_rec = result["k_injected"], result["k_recovered"]
    print(
        f"\n== {result['name']} ({result['band']}): {result['n_epochs']} epochs, "
        f"S/N {result['snr']:g}, line sigma {result['sigma_kms']:.2f} km/s =="
    )
    for i, star in enumerate(NAMES):
        lab = result["labels"][i]
        print(
            f"  {star}: Teff {lab['teff']:.0f} K, log g {lab['logg']:.2f}, [M/H] "
            f"{lab['mh']:+.2f}, vsini {result['vsini'][i]:.0f} km/s, light "
            f"{result['light_fractions'][i]:.3f}; K injected {k_inj[i]:.2f}, recovered "
            f"{k_rec[i]:.2f} km/s ({100 * (k_rec[i] / k_inj[i] - 1):+.2f}%)"
        )
    print(f"  z_rms {result['z_rms']:.3f}; disentangled in {result['seconds_disentangle']:.0f} s")
    print_spectra(result["spectra"], "    ")
    if "truth_start" in result:
        t = result["truth_start"]
        print(
            f"  started at the injected K, no K scan: K {t['k_recovered'][0]:.2f}, "
            f"{t['k_recovered'][1]:.2f}, z_rms {t['z_rms']:.3f}, potential {t['potential']:.2f} "
            f"against {result['fit']['potential']:.2f} for the default fit"
        )
        print_spectra(t["spectra"], "    ")
    for key, entry in result["label_fits"].items():
        print(f"  labels, {key} ({entry['seconds']:.0f} s):")
        print_labels(entry["labels"], "    ")
    for key, r in result.get("renormalized", {}).items():
        print(
            f"  renormalize_epochs ({key}, knots {r.get('scale_angstrom', 12.0):g} A, exclude "
            f"{r['exclude']}) on exact epochs: correction "
            f"rms {r['correction_rms']:.4f}, largest {r['correction_max']:.4f}; pass medians "
            f"{np.round(r['pass_rms_median'], 4).tolist()}"
        )
        print_spectra(r["spectra"], "    ")
        print_labels(r["labels"], "    ")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--band", choices=sorted(BANDS), default="rvs")
    parser.add_argument("--library", choices=sorted(LIBRARIES), default="bosz")
    parser.add_argument("--systems", default=None, help="default: S1,S2,S3 or E1")
    parser.add_argument("--snr", type=float, default=80.0, help="RVS S/N per detector pixel")
    parser.add_argument("--n-transits", type=int, default=36, help="RVS transits")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-steps", type=int, default=250)
    parser.add_argument("--renormalize", action="store_true")
    parser.add_argument("--truth-start", action="store_true")
    parser.add_argument("--signal", action="store_true", help="measure the orbital signal only")
    parser.add_argument(
        "--start",
        choices=("default", "truth"),
        default="default",
        help="'truth' starts the fit at the injected semi-amplitudes with the K scan off",
    )
    args = parser.parse_args(argv)

    library_name = LIBRARIES[args.library][args.band]
    library = ab.fetch_library(library_name)
    systems = SYSTEMS if args.library == "bosz" else SYSTEMS_EARLY_B
    by_name = {system["name"]: system for system in systems}
    # In the order given, so that a long run reports the system of interest first.
    names = args.systems or ",".join(by_name)
    chosen = [by_name[name] for name in names.split(",")]
    suffix = "" if args.library == "bosz" else f"_{args.library}"
    if args.signal:
        signal = {}
        for system in chosen:
            row = orbital_signal(
                system, library, args.band, snr=args.snr, n_epochs=args.n_transits, seed=args.seed
            )
            signal[system["name"]] = row
            print(
                f"{system['name']} ({args.band}): light {row['light_fractions'][0]:.3f} and "
                f"{row['light_fractions'][1]:.3f}, K {row['k_injected'][0]:.1f} and "
                f"{row['k_injected'][1]:.1f} km/s, {row['n_samples']} samples, median sigma "
                f"{row['median_sigma']:.4f}; chi-square of a static model: both stars moving "
                f"{row['chi2_static_both']:.0f}, primary alone {row['chi2_static_primary']:.0f}, "
                f"secondary alone {row['chi2_static_secondary']:.0f}"
            )
        args.out.mkdir(parents=True, exist_ok=True)
        path = args.out / f"orbital_signal_{args.band}{suffix}.json"
        path.write_text(json.dumps(signal, indent=2) + "\n", encoding="utf-8")
        print(f"written {path}")
        return
    results = []
    for system in chosen:
        result = run_system(
            system,
            library,
            args.band,
            snr=args.snr,
            n_epochs=args.n_transits,
            seed=args.seed,
            renormalize=args.renormalize and system is chosen[0],
            max_steps=args.max_steps,
            truth_start=args.truth_start,
            start=args.start,
        )
        report(result)
        results.append(result)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"closed_loop_{args.band}{suffix}.json"
    payload = {
        "library": library_name,
        "content_sha256": library.meta.get("content_sha256"),
        "orbit": {"period": PERIOD, "ecc": ECC, "omega": OMEGA, "incl_deg": INCL_DEG},
        "seed": args.seed,
        "max_steps": args.max_steps,
        "systems": results,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nwritten {path}")


if __name__ == "__main__":
    main()
