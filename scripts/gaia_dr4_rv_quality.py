"""Epoch radial velocities from Gaia DR4 RVS epoch spectra, measured with albireo.

The script re-measures the radial velocity of every field-of-view transit of a sample of
single stars from the published epoch spectra (``rvs_epoch_spectrum``) and records it
beside the velocity the RVS pipeline published for the same transit
(``rvs_epoch_parameters_single``). The report built from its output
(``scripts/gaia_dr4_rv_quality_report.py``, ``docs/reports/gaia-dr4-rv-quality.md``)
compares the two across the Hertzsprung-Russell diagram.

Measurement of one source
-------------------------
1. A synthetic template is taken from the BOSZ 2024 grid (Mészáros et al. 2024) at
   R = 50,000, at the published node nearest to the atmospheric parameters the RVS
   pipeline used for its own template (``rv_template_teff``, ``rv_template_logg``,
   ``rv_template_fe_h``).
2. The template is broadened by rotation and by the line-spread function of the field
   of view of each transit (the DR4 along-scan LSFs of each field, convolved with the
   triangular response of the linear interpolation onto the published grid).
3. ``v sin i``, the amplitude of the template and a first velocity are fitted to the
   inverse-variance mean of the source's epoch spectra, which are published in the
   barycentric frame.
4. Each transit is measured with :func:`albireo.todcor` with that one template: a
   weighted least-squares fit of the shifted template and a quadratic additive
   polynomial, with the AR(1) noise model of :mod:`albireo.gaia_dr4`.
5. A source whose first-pass velocities spread by more than their errors (and by more
   than ``REALIGN_SPREAD_KMS``) is fitted again with the transits aligned on those
   velocities before the mean spectrum is formed.
6. For sources with a median signal-to-noise ratio of at least 25, a second,
   template-free velocity is measured against the mean of the other transits of the
   same field of view (leave-one-out), which is differential.

The velocity returned is the logarithmic shift ``c ln(1 + z)``; the published velocities
are ``c z``, and the report converts before any comparison.

Subcommands
-----------
``fetch``      download the epoch spectra and the epoch velocity tables of a list of
               sources through DataLink (the study itself read the bulk repository,
               ``scripts/gaia_dr4_rv_quality_bulk.py``, which writes the same files)
``templates``  build the template of every atmosphere node the list needs, once
``measure``    measure every source of a list and write one record per source
``collect``    gather the per-source records into one per-transit and one per-source table
``curves``     the chi-square of every transit of the faint reference stars on a grid of
               velocities, for the test of an orbit fitted to the spectra themselves

References
----------
Mészáros, Sz., Bohlin, R., Allende Prieto, C., et al. 2024, A&A, 688, A197
Sartoretti, P., Blomme, R., Guerrier, A., et al. 2026, arXiv:2612.05093
Zucker, S. 2003, MNRAS, 342, 1291
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("RVQ_WORK", REPO / ".cache" / "gaia_dr4_rv_quality"))

EPOCH_PARAMETERS_SINGLE = "EPOCH_PARAMETERS_RVS_SINGLE"
LSF_URL = (
    "https://anonftp.cosmos.esa.int/pub/GAIA_PUBLIC_DATA/Gaia_DR4/"
    "gaia-dr4-radial-velocity-spectrometer-line-spread-functions.zip"
)
USER_AGENT = "python-urllib (astronomy research script)"

C_KMS = 299792.458
# One along-scan sample of the RVS detectors at the centre of the band: 0.02453 nm at
# 858 nm (Cropper et al. 2018, A&A 616, A5). The published LSFs are tabulated in samples.
SAMPLE_KMS = C_KMS * 0.02453 / 858.0
TEMPLATE_DV_KMS = 2.0
TEMPLATE_RANGE_A = (8436.0, 8724.0)
BOSZ_RESOLUTION = 50000
BOSZ_SIGMA_KMS = C_KMS / (BOSZ_RESOLUTION * 2.0 * math.sqrt(2.0 * math.log(2.0)))
VSINI_GRID = (
    0.0,
    4.0,
    7.0,
    10.0,
    13.0,
    16.0,
    20.0,
    25.0,
    30.0,
    37.0,
    45.0,
    55.0,
    70.0,
    85.0,
    100.0,
    125.0,
    150.0,
    200.0,
    250.0,
    300.0,
)
NUISANCE_ORDER = 2
STACK_RANGE_KMS = 500.0
EPOCH_WINDOW_KMS = 200.0
CURVE_HALF_RANGE_KMS = 320.0
CURVE_SAMPLES = 320
REALIGN_SPREAD_KMS = 2.5
SELF_TEMPLATE_MIN_SNR = 25.0

# BOSZ 2024 axes (Mészáros et al. 2024, Table 1). A node is used only if the archive
# serves it (`_node_exists`), because the grid is not a complete tensor product.
_BOSZ_TEFF = np.concatenate(
    [
        np.arange(2800.0, 4000.0, 100.0),
        np.arange(4000.0, 12000.0, 250.0),
        np.arange(12000.0, 16001.0, 500.0),
    ]
)
_BOSZ_LOGG = np.arange(-0.5, 5.51, 0.5)
_BOSZ_MH = np.arange(-2.5, 0.76, 0.5)  # every second node of the 0.25 dex axis


def _anonymous_client() -> None:
    """Send a generic User-Agent on every request albireo makes from this process."""
    import albireo.archive

    albireo.archive._user_agent = lambda: USER_AGENT


# ---------------------------------------------------------------------------
# Line-spread functions
# ---------------------------------------------------------------------------

_LSF_NAMES = {0: "combined_lsf_both_fov", 1: "combined_lsf_fov_1", 2: "combined_lsf_fov_2"}
_LSF_TABLES: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def lsf_tables() -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """The published DR4 along-scan LSFs: ``{0: both fields, 1: FoV 1, 2: FoV 2}``.

    Each is ``(offset in samples, amplitude)`` on -20..+20 samples in steps of 0.125, with
    unit area and its maximum at zero. The archive file is downloaded once into the work
    directory.
    """
    if _LSF_TABLES:
        return _LSF_TABLES
    folder = WORK / "lsf"
    paths = {key: folder / name for key, name in _LSF_NAMES.items()}
    if not all(path.is_file() for path in paths.values()):
        folder.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(LSF_URL, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=120) as response:
            payload = response.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            for member in archive.namelist():
                base = member.rsplit("/", 1)[-1]
                if base in _LSF_NAMES.values() and "__MACOSX" not in member:
                    (folder / base).write_bytes(archive.read(member))
    for key, path in paths.items():
        table = np.loadtxt(path, skiprows=1)
        offset, amplitude = table[:, 0], table[:, 1]
        _LSF_TABLES[key] = (offset, amplitude / (amplitude.sum() * (offset[1] - offset[0])))
    return _LSF_TABLES


def delivered_kernel(
    fov: int, dv_kms: float = TEMPLATE_DV_KMS, *, interpolation: bool = True, mirror: bool = False
) -> np.ndarray:
    """The LSF of one field of view on a velocity grid of step ``dv_kms``, with unit sum.

    The published spectra are linear interpolations of the CCD samples. Averaged over the
    offset between the two grids, the interpolation responds as a triangle with a
    half-width of one sample, which is the convolution of two boxcars one sample wide.
    :func:`albireo.todcor` integrates a template over each pixel of the data, which is the
    second boxcar (the published step, 0.025 nm, is within 2 per cent of the sample).
    ``interpolation`` therefore convolves the LSF with the first boxcar only. ``mirror``
    reverses the kernel (a diagnostic for the sign convention of the published offsets).
    """
    offset, amplitude = lsf_tables()[int(fov)]
    half = math.ceil((offset[-1] + 1.0) * SAMPLE_KMS / dv_kms)
    velocity = np.arange(-half, half + 1) * dv_kms
    kernel = np.interp(velocity / SAMPLE_KMS, offset, amplitude, left=0.0, right=0.0)
    if interpolation:
        reach = math.ceil(0.5 * SAMPLE_KMS / dv_kms) + 1
        edges = (np.arange(-reach, reach + 2) - 0.5) * dv_kms
        boxcar = np.clip(
            np.minimum(edges[1:], 0.5 * SAMPLE_KMS) - np.maximum(edges[:-1], -0.5 * SAMPLE_KMS),
            0.0,
            None,
        )
        kernel = np.convolve(kernel, boxcar / boxcar.sum(), mode="same")
    if mirror:
        kernel = kernel[::-1]
    return kernel / kernel.sum()


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------


def template_grid():
    """The log-wavelength grid of every template (vacuum Angstrom, 2 km/s)."""
    from albireo.grids import LogGrid

    return LogGrid.from_wavelength_range(*TEMPLATE_RANGE_A, TEMPLATE_DV_KMS)


def _bosz_paths(node):
    from albireo.library import _bosz_url, _raw_dir

    teff, logg, mh = node
    url = _bosz_url(teff, logg, mh, alpha=0.0, carbon=0.0, vmicro=2, resolution=BOSZ_RESOLUTION)
    return url, _raw_dir() / url.rsplit("/", 1)[-1]


def _node_exists(node) -> bool:
    """Whether the BOSZ archive serves this node (cached in the work directory)."""
    record = WORK / "bosz_nodes.json"
    known = json.loads(record.read_text()) if record.is_file() else {}
    key = "{:.0f}_{:+.1f}_{:+.2f}".format(*node)
    if key not in known:
        url, path = _bosz_paths(node)
        if path.is_file() and path.stat().st_size > 0:
            known[key] = True
        else:
            request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
            for attempt in range(8):
                try:
                    with urllib.request.urlopen(request, timeout=60) as response:
                        known[key] = response.status == 200
                    break
                except urllib.error.HTTPError as error:
                    if error.code in (403, 404):
                        known[key] = False
                        break
                    if attempt == 7:
                        raise
                except (urllib.error.URLError, TimeoutError, ConnectionError):
                    if attempt == 7:
                        raise
                time.sleep(5.0 * (attempt + 1))
        record.parent.mkdir(parents=True, exist_ok=True)
        merged = json.loads(record.read_text()) if record.is_file() else {}
        merged.update(known)
        record.write_text(json.dumps(merged, indent=0, sort_keys=True))
    return bool(known[key])


def nearest_node(teff: float, logg: float, mh: float) -> tuple[float, float, float]:
    """The published BOSZ node nearest to the given parameters.

    The distance scales 250 K in Teff (100 K below 4000 K), 0.5 dex in log g and 0.5 dex
    in [M/H] to one unit each. Candidates are tried in order of distance until the archive
    serves one.
    """
    teff = float(np.clip(teff, _BOSZ_TEFF[0], _BOSZ_TEFF[-1]))
    logg = float(np.clip(logg, _BOSZ_LOGG[0], _BOSZ_LOGG[-1]))
    mh = float(np.clip(mh, _BOSZ_MH[0], _BOSZ_MH[-1]))
    step = 100.0 if teff < 4000.0 else (250.0 if teff < 12000.0 else 500.0)
    candidates = []
    for t in _BOSZ_TEFF[np.argsort(np.abs(_BOSZ_TEFF - teff))[:5]]:
        for g in _BOSZ_LOGG[np.argsort(np.abs(_BOSZ_LOGG - logg))[:5]]:
            for m in _BOSZ_MH[np.argsort(np.abs(_BOSZ_MH - mh))[:3]]:
                distance = ((t - teff) / step) ** 2 + ((g - logg) / 0.5) ** 2
                distance += ((m - mh) / 0.5) ** 2
                candidates.append((distance, float(t), float(g), float(m)))
    for _, t, g, m in sorted(candidates):
        if _node_exists((t, g, m)):
            return (t, g, m)
    raise RuntimeError(f"no BOSZ node near Teff {teff}, log g {logg}, [M/H] {mh}")


_NODE_CACHE: dict[tuple, np.ndarray] = {}


def node_deviation(node) -> np.ndarray:
    """``flux / continuum - 1`` of a BOSZ node on :func:`template_grid`, in vacuum.

    The R = 50,000 file is downloaded into albireo's library cache on first use, and the
    resampled band is kept as an ``.npy`` file in the work directory.
    """
    from scipy.interpolate import CubicSpline

    from albireo.grids import air_to_vacuum
    from albireo.library import _bosz_wave_url, _fetch_shard, _raw_dir, _read_bosz_shard

    node = tuple(float(v) for v in node)
    if node in _NODE_CACHE:
        return _NODE_CACHE[node]
    folder = WORK / "templates"
    cut = folder / "bosz_r{}_t{:.0f}_g{:+.1f}_m{:+.2f}.npy".format(BOSZ_RESOLUTION, *node)
    if cut.is_file():
        deviation = np.load(cut)
    else:
        folder.mkdir(parents=True, exist_ok=True)
        wave_path = _raw_dir() / f"bosz2024_wave_r{BOSZ_RESOLUTION}.txt"
        _fetch_shard(_bosz_wave_url(BOSZ_RESOLUTION), wave_path)
        wave_cut = folder / f"bosz_wave_r{BOSZ_RESOLUTION}.npz"
        if wave_cut.is_file():
            with np.load(wave_cut) as stored:
                keep, wave_air = stored["keep"], stored["wave_air"]
        else:
            wave_full = np.loadtxt(wave_path, dtype=np.float64)
            keep = np.flatnonzero((wave_full > 8400.0) & (wave_full < 8760.0))
            wave_air = wave_full[keep]
            np.savez(wave_cut, keep=keep, wave_air=wave_air)
        url, path = _bosz_paths(node)
        _fetch_shard(url, path)
        normalized, _ = _read_bosz_shard(path, keep)
        wave_vacuum = np.asarray(air_to_vacuum(wave_air), dtype=np.float64)
        grid = template_grid()
        spline = CubicSpline(np.log(wave_vacuum), normalized - 1.0)
        deviation = spline(grid.x0 + grid.dx * np.arange(grid.n))
        tmp = cut.with_suffix(f".{os.getpid()}.tmp.npy")
        np.save(tmp, deviation)
        os.replace(tmp, cut)
    _NODE_CACHE[node] = deviation
    return deviation


def broadened(deviation: np.ndarray, vsini_kms: float, fov: int, **kernel_options) -> np.ndarray:
    """A template deviation broadened by rotation and by the delivered LSF of ``fov``."""
    from albireo.operators import _rotational_kernel_numpy

    out = deviation
    if vsini_kms > 0.5:
        rotation = _rotational_kernel_numpy(vsini_kms / TEMPLATE_DV_KMS, epsilon=0.6)
        out = np.convolve(out, rotation, mode="same")
    return np.convolve(out, delivered_kernel(fov, **kernel_options), mode="same")


def make_template(deviation: np.ndarray, *, name: str = "star", width_kms: float = 9.0, meta=None):
    """An albireo :class:`~albireo.todcor.Template` already at the instrument's resolution."""
    from albireo.todcor import Template

    return Template(
        name=name,
        grid=template_grid(),
        deviation=np.asarray(deviation, dtype=np.float64),
        sigma_kms=float(width_kms),
        v_zero_kms=0.0,
        meta=dict(meta or {}),
    )


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load_spectra(source_id: int):
    """The epoch spectra of one source (:class:`albireo.gaia_dr4.EpochSpectra`).

    Read from ``<work>/spectra/<source_id>.npz`` (written from the bulk repository by
    ``gaia_dr4_rv_quality_bulk.py``) or, failing that, from the DataLink cache.
    """
    from albireo import gaia_dr4

    path = WORK / "spectra" / f"{int(source_id)}.npz"
    if path.is_file():
        with np.load(path) as stored:
            return gaia_dr4.EpochSpectra(
                source_id=int(source_id),
                transit_id=stored["transit_id"].astype(np.int64),
                obs_time_rv=stored["obs_time_rv"].astype(np.float64),
                flux=stored["flux"].astype(np.float64),
                flux_error=stored["flux_error"].astype(np.float64),
                combined_ccds=stored["combined_ccds"].astype(np.int16),
                deblended_ccds=stored["deblended_ccds"].astype(np.int16),
                ccds=stored["ccds"].astype(np.int16),
                normalisation_method=stored["normalisation_method"].astype(np.int16),
                is_contaminated=stored["is_contaminated"].astype(bool),
                solution_id=stored["solution_id"].astype(np.int64),
            )
    if (WORK / "spectra").is_dir():
        # The bulk route was used: a source without a file has no rows in the product.
        return None
    text = gaia_dr4.datalink_tables([source_id], gaia_dr4.EPOCH_SPECTRUM)[int(source_id)]
    if not text:
        return None
    return gaia_dr4.read_epoch_spectra(text.encode("utf-8"))[int(source_id)]


def _number(cell) -> float:
    if not isinstance(cell, str):
        try:
            return float(cell)
        except (TypeError, ValueError):
            return float("nan")
    cell = cell.strip()
    if cell in ("", "null", "NaN", "nan"):
        return float("nan")
    if cell.lower() in ("true", "false"):
        return 1.0 if cell.lower() == "true" else 0.0
    try:
        return float(cell)
    except ValueError:
        return float("nan")


def load_epoch_rvs(source_id: int) -> dict[int, dict]:
    """The published single-lined epoch parameters of one source, by ``transit_id``."""
    from albireo import gaia_dr4

    path = WORK / "epoch_rv" / f"{int(source_id)}.npz"
    if path.is_file():
        with np.load(path) as stored:
            columns = {name: stored[name] for name in stored.files}
        return {
            int(transit): {name: values[k].item() for name, values in columns.items()}
            for k, transit in enumerate(columns["transit_id"])
        }
    if (WORK / "epoch_rv").is_dir():
        return {}
    text = gaia_dr4.datalink_tables([source_id], EPOCH_PARAMETERS_SINGLE)[int(source_id)]
    if not text:
        return {}
    rows = list(csv.DictReader(io.StringIO(text)))
    return {int(row["transit_id"]): row for row in rows}


def _source(spectra):
    from albireo import gaia_dr4

    return gaia_dr4.GaiaDR4Source(
        source_id=int(spectra.source_id),
        info={},
        orbits=(),
        spectra=spectra,
        double=None,
        double_requested=False,
    )


def stack_dataset(spectra, keep: np.ndarray):
    """The inverse-variance mean of the kept epoch spectra as a one-epoch dataset."""
    from albireo import gaia_dr4
    from albireo.data import Dataset, EpochData

    flux = spectra.flux[keep].astype(np.float64)
    error = spectra.flux_error[keep].astype(np.float64) * gaia_dr4.ERROR_SCALE
    good = np.isfinite(flux) & np.isfinite(error) & (error > 0.0)
    weight = np.where(good, 1.0 / np.where(good, error, 1.0) ** 2, 0.0)
    total = weight.sum(axis=0)
    mean = np.where(
        total > 0, (weight * np.where(good, flux, 0.0)).sum(axis=0) / np.maximum(total, 1e-300), 0.0
    )
    epoch = EpochData(
        wave=spectra.wave,
        flux=mean,
        ivar=total,
        bjd=float(np.mean(spectra.bjd[keep])),
        v_bary=0.0,
        instrument=gaia_dr4.INSTRUMENT,
        medium="vacuum",
    )
    return Dataset([epoch], frame="barycentric"), mean, total


def pixel_mean_interpolant(wave: np.ndarray, flux: np.ndarray, covered: np.ndarray):
    """A deviation on :func:`template_grid` whose pixel averages reproduce ``flux``.

    :func:`albireo.todcor` integrates a template over each pixel of the data, so a template
    built from sampled data must be the function whose pixel averages are the samples, not
    the samples joined by a curve. The cumulative flux at the pixel edges is interpolated
    with a cubic spline and differentiated. Returns ``None`` where less than 80 per cent of
    the grid is covered; the deviation is zero outside the covered range.
    """
    from scipy.interpolate import CubicSpline

    from albireo.operators import bin_edges_from_centers

    if covered.sum() < 0.8 * covered.size:
        return None
    first, last = np.flatnonzero(covered)[[0, -1]]
    inside = slice(first, last + 1)
    values = np.interp(wave[inside], wave[covered], flux[covered])
    values = values / float(np.median(flux[covered])) - 1.0
    edges = np.asarray(bin_edges_from_centers(wave[inside]), dtype=np.float64)
    cumulative = np.concatenate([[0.0], np.cumsum(values * np.diff(edges))])
    density = CubicSpline(edges, cumulative).derivative()
    grid_wave = np.asarray(template_grid().wave, dtype=np.float64)
    reference = np.zeros(grid_wave.size)
    within = (grid_wave >= edges[0]) & (grid_wave <= edges[-1])
    reference[within] = density(grid_wave[within])
    return reference


def _one(table, name: str, index=None):
    value = getattr(table, name)
    value = value[0] if value.ndim == 2 else value
    return value if index is None else value[index]


def fit_stack(dataset, deviation: np.ndarray, *, vsini_grid=VSINI_GRID, fov: int = 0) -> dict:
    """``v sin i``, template amplitude and velocity of the mean spectrum.

    The chi-square of the template with a free amplitude is minimised over the velocity
    for every ``v sin i`` of the grid, and the lowest is returned with the curve.
    """
    from albireo.todcor import todcor

    curve = []
    for vsini in vsini_grid:
        template = make_template(broadened(deviation, vsini, fov))
        try:
            table = todcor(
                dataset,
                [template],
                v_range=(-STACK_RANGE_KMS, STACK_RANGE_KMS),
                light="free",
                nuisance_order=NUISANCE_ORDER,
                errors="ivar",
            )
        except ValueError:
            curve.append((float(vsini), np.inf, np.nan, np.nan, np.nan))
            continue
        velocity = float(_one(table, "velocity", 0))
        amplitude = float(_one(table, "light", 0))
        chi2 = float(table.chi2[0]) if np.isfinite(velocity) and amplitude > 0 else np.inf
        curve.append((float(vsini), chi2, velocity, amplitude, float(_one(table, "sigma_ivar", 0))))
    curve = np.asarray(curve)
    best = int(np.argmin(curve[:, 1]))
    ok = bool(np.isfinite(curve[best, 1]))
    return {
        "ok": ok,
        "vsini": float(curve[best, 0]) if ok else float("nan"),
        "chi2": float(curve[best, 1]),
        "velocity": float(curve[best, 2]) if ok else float("nan"),
        "amplitude": float(curve[best, 3]) if ok else float("nan"),
        "sigma": float(curve[best, 4]) if ok else float("nan"),
        "n_pixels": int(np.count_nonzero(dataset.epochs[0].ivar > 0)),
        "curve": curve,
    }


def _measure(dataset, template, centre: float, window: float, correlation: float | None):
    from albireo.todcor import todcor

    return todcor(
        dataset,
        [template],
        v_range=(centre - window, centre + window),
        light=[1.0],
        scale="fixed",
        nuisance_order=NUISANCE_ORDER,
        errors="profiled",
        noise_correlation=correlation,
    )


_COLUMNS_T = ("velocity", "sigma", "sigma_ivar", "chi2", "chi2_null", "n_pixels", "delta_chi2")


def measure_source(
    source_id: int,
    parameters: tuple[float, float, float],
    *,
    vsini: float | None = None,
    self_template: bool = True,
    realign: bool = True,
    kernel_options: dict | None = None,
    spectra=None,
) -> dict:
    """Measure every transit of one source. Returns a dictionary of per-transit arrays.

    ``parameters`` is ``(Teff, log g, [M/H])`` of the wanted template; the nearest BOSZ
    node is used. ``vsini`` fixes the rotational broadening instead of fitting it.
    """
    from albireo import gaia_dr4

    kernel_options = dict(kernel_options or {})
    if spectra is None:
        spectra = load_spectra(source_id)
    if spectra is None or spectra.n_transits == 0:
        return {"source_id": int(source_id), "status": "no epoch spectra"}
    reasons = spectra.reasons(contaminated=True, min_ccds=1)
    keep = np.array([not reason for reason in reasons])
    n = spectra.n_transits
    out: dict = {
        "source_id": int(source_id),
        "status": "ok",
        "transit_id": spectra.transit_id.astype(np.int64),
        "obs_time_rv": spectra.obs_time_rv.astype(np.float64),
        "fov": spectra.fov.astype(np.int64),
        "ccd_row": spectra.ccd_row.astype(np.int64),
        "combined_ccds": spectra.combined_ccds.astype(np.int64),
        "deblended_ccds": spectra.deblended_ccds.astype(np.int64),
        "is_contaminated": spectra.is_contaminated.astype(bool),
        "normalisation_method": spectra.normalisation_method.astype(np.int64),
        "kept": keep,
        "reason": np.array(reasons),
    }
    flux, error = spectra.flux, spectra.flux_error
    finite = np.isfinite(flux) & np.isfinite(error) & (error > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        snr = np.where(finite, flux / error, np.nan)
    out["n_finite"] = finite.sum(axis=1)
    out["snr_median"] = np.array(
        [np.nanmedian(row) if np.isfinite(row).any() else np.nan for row in snr]
    )
    for name in (*_COLUMNS_T, "amplitude_free"):
        out[f"t_{name}"] = np.full(n, np.nan)
    for name in ("velocity", "sigma", "sigma_ivar", "chi2", "n_pixels"):
        out[f"s_{name}"] = np.full(n, np.nan)
    out["t_at_edge"] = np.zeros(n, dtype=bool)
    if not keep.any():
        out["status"] = "no usable transit"
        return out

    node = nearest_node(*parameters)
    deviation = node_deviation(node)
    stack, _, _ = stack_dataset(spectra, keep)
    if vsini is None:
        solution = fit_stack(stack, deviation)
    else:
        solution = fit_stack(stack, deviation, vsini_grid=(float(vsini),))
    out["node"] = np.asarray(node)
    out["stack"] = {k: v for k, v in solution.items() if k != "curve"}
    out["stack_curve"] = solution["curve"]
    if not solution["ok"]:
        out["status"] = "template not detected in the mean spectrum"
        return out

    source = _source(spectra)
    centre = solution["velocity"]
    datasets = {}
    for fov in (1, 2):
        rows = np.flatnonzero(keep & (spectra.fov == fov))
        if rows.size:
            dataset = source.dataset(contaminated=True, transits=spectra.transit_id[rows])
            datasets[fov] = (rows, dataset)

    def measure_all(vsini_kms: float, amplitude: float) -> None:
        for fov, (rows, dataset) in datasets.items():
            shape = broadened(deviation, vsini_kms, fov, **kernel_options)
            template = make_template(amplitude * shape, meta={"node": node, "fov": fov})
            try:
                table = _measure(
                    dataset, template, centre, EPOCH_WINDOW_KMS, gaia_dr4.NOISE_CORRELATION
                )
            except ValueError as error:
                out["status"] = f"field of view {fov} not measured: {error}"[:200]
                continue
            for name in _COLUMNS_T:
                out[f"t_{name}"][rows] = _one(table, name)
            out["t_at_edge"][rows] = _one(table, "at_edge")

    measure_all(solution["vsini"], solution["amplitude"])
    out["vsini_used"] = np.asarray(solution["vsini"])
    out["amplitude_used"] = np.asarray(solution["amplitude"])
    out["realigned"] = np.asarray(False)

    # A star whose velocity varies has a mean spectrum smeared by its own motion, and the
    # fitted v sin i absorbs the spread. For a star whose velocities scatter significantly,
    # v sin i and the amplitude are fitted again on the transits themselves, each at its
    # own velocity, and the transits are measured a second time.
    good = np.isfinite(out["t_velocity"]) & ~out["t_at_edge"]
    if realign and good.sum() >= 6:
        spread = _half_range(out["t_velocity"][good])
        noise = float(np.median(out["t_sigma_ivar"][good]))
        out["first_pass_spread"] = np.asarray(spread)
        if spread > REALIGN_SPREAD_KMS and spread > 3.0 * noise:
            from albireo.todcor import todcor

            centre = float(np.median(out["t_velocity"][good]))
            best = (np.inf, solution["vsini"], solution["amplitude"])
            for vsini_kms in VSINI_GRID:
                if vsini_kms > solution["vsini"] + 1e-9:
                    break
                total, amplitudes = 0.0, []
                for fov, (_, dataset) in datasets.items():
                    template = make_template(broadened(deviation, vsini_kms, fov, **kernel_options))
                    try:
                        table = todcor(
                            dataset,
                            [template],
                            v_range=(centre - EPOCH_WINDOW_KMS, centre + EPOCH_WINDOW_KMS),
                            light="free",
                            nuisance_order=NUISANCE_ORDER,
                            errors="ivar",
                            noise_correlation=gaia_dr4.NOISE_CORRELATION,
                        )
                    except ValueError:
                        total = np.inf
                        break
                    chi2 = np.asarray(_one(table, "chi2"), dtype=np.float64)
                    light = np.asarray(_one(table, "light"), dtype=np.float64)
                    usable = np.isfinite(chi2) & np.isfinite(light)
                    total += float(np.sum(chi2[usable])) + 1e12 * float(np.sum(~usable))
                    amplitudes.extend(light[usable].tolist())
                if amplitudes and total < best[0]:
                    best = (total, float(vsini_kms), float(np.median(amplitudes)))
            if np.isfinite(best[0]) and best[2] > 0:
                for name in _COLUMNS_T:
                    out[f"t_{name}"][:] = np.nan
                out["t_at_edge"][:] = False
                measure_all(best[1], best[2])
                out["vsini_used"] = np.asarray(best[1])
                out["amplitude_used"] = np.asarray(best[2])
                out["realigned"] = np.asarray(True)

    # The template-free estimate: each transit against the leave-one-out mean of the other
    # transits of its field of view. The epoch spectra share one barycentric grid, so a
    # star of constant velocity has its lines at the same sample phase in every transit.
    # Noise in the reference biases this estimate below a signal-to-noise ratio of about
    # 30 per sample (measured on simulations), so it is computed for bright stars only.
    bright = np.nanmedian(out["snr_median"][keep]) >= SELF_TEMPLATE_MIN_SNR
    if self_template and bright:
        for _fov, (rows, _dataset) in datasets.items():
            if rows.size < 8:
                continue
            for position, row in enumerate(rows):
                others = np.zeros(n, dtype=bool)
                others[np.delete(rows, position)] = True
                _, mean, total = stack_dataset(spectra, others)
                reference = pixel_mean_interpolant(spectra.wave, mean, total > 0)
                if reference is None:
                    continue
                one = source.dataset(contaminated=True, transits=[spectra.transit_id[row]])
                try:
                    result = _measure(
                        one, make_template(reference), 0.0, 100.0, gaia_dr4.NOISE_CORRELATION
                    )
                except ValueError:
                    continue
                for name in ("velocity", "sigma", "sigma_ivar", "chi2", "n_pixels"):
                    out[f"s_{name}"][row] = _one(result, name, 0)
    return out


def transit_curves(source_id: int, folder: Path) -> dict | None:
    """The chi-square of every kept transit of one measured source on a grid of velocities.

    The template, its broadening and its amplitude are those of the source's record, and
    the chi-square is the one :func:`albireo.todcor` minimises for the transit (the template
    at a fixed amplitude and a quadratic additive polynomial), evaluated at the integer
    shifts of the template grid. The curves therefore have the step of that grid,
    ``TEMPLATE_DV_KMS``, and their minima are the velocities of the record. The functions
    that evaluate the chi-square at given shifts are internal to :mod:`albireo.todcor`.

    Returns ``None`` for a source without a usable record. ``velocity`` is the logarithmic
    shift of the first sample of the curves, which is common to the transits of a source.
    """
    import jax.numpy as jnp

    from albireo.grids import log_doppler_shift
    from albireo.todcor import (
        _SHIFT_CHUNK,
        _chi2_grid_fixed,
        _compose,
        _convolved_templates,
        _lsf_key,
        _pad_grid,
        _prepare_epoch,
        _round_up,
        _terms_at,
        _velocity_from_shift,
    )

    path = folder / f"{int(source_id)}.npz"
    if not path.is_file():
        return None
    _, record = read_record(path)
    if "vsini_used" not in record or "t_velocity" not in record:
        return None
    spectra = load_spectra(source_id)
    good = np.isfinite(record["t_velocity"]) & ~record["t_at_edge"]
    if spectra is None or good.sum() < 3:
        return None
    keep = record["kept"].astype(bool)
    deviation = node_deviation(tuple(record["node"]))
    vsini, amplitude = float(record["vsini_used"]), float(record["amplitude_used"])
    centre = float(np.median(record["t_velocity"][good]))
    grid = template_grid()
    low = centre - CURVE_HALF_RANGE_KMS
    first = float(np.asarray(log_doppler_shift(low, relativistic=grid.relativistic)))
    start = math.ceil(first / grid.dx)
    n_pad = _round_up(CURVE_SAMPLES, _SHIFT_CHUNK)
    deltas = (start + np.arange(n_pad))[None, :].astype(np.int32)
    curves = np.full((spectra.n_transits, CURVE_SAMPLES), np.nan, dtype=np.float32)
    source = _source(spectra)
    axis = None
    for fov in (1, 2):
        rows = np.flatnonzero(keep & (spectra.fov == fov))
        if not rows.size:
            continue
        dataset = source.dataset(contaminated=True, transits=spectra.transit_id[rows])
        template = make_template(amplitude * broadened(deviation, vsini, fov))
        for position, row in enumerate(rows):
            epoch = dataset[position]
            stack, _ = _convolved_templates(
                [template],
                grid,
                epoch.instrument,
                None,
                None,
                epoch_sigma_kms=_lsf_key(epoch, None)[1],
            )
            work = _prepare_epoch(position, epoch, grid, NUISANCE_ORDER)
            terms, _ = _terms_at(jnp.asarray(_pad_grid(stack)), work, deltas, None)
            chi2 = np.asarray(_chi2_grid_fixed(*terms, jnp.asarray([1.0]))).reshape(-1)
            curves[row] = chi2[:CURVE_SAMPLES] - np.nanmin(chi2[:CURVE_SAMPLES])
            if axis is None:
                shift, _ = _velocity_from_shift(
                    grid, deltas[0, :CURVE_SAMPLES], dataset.frame, work.bary_pix
                )
                axis = np.asarray(_compose(shift, template.v_zero_kms, grid.relativistic))
    if axis is None:
        return None
    have = np.isfinite(curves).all(axis=1)
    return {
        "source_id": np.full(int(have.sum()), int(source_id), dtype=np.int64),
        "transit_id": spectra.transit_id[have].astype(np.int64),
        "velocity": np.full(int(have.sum()), float(axis[0])),
        "step": np.full(int(have.sum()), float(axis[1] - axis[0])),
        "curve": curves[have],
    }


def command_curves(args) -> None:
    """Chi-square curves of the transits of the faint reference stars of constant velocity."""
    rows = read_sample(Path(args.sample))
    chosen = []
    for row in rows:
        grvs, teff = _number(row.get("grvs", "")), _number(row.get("rv_template_teff", ""))
        if row.get("ref_set") != args.reference or not args.low <= grvs < args.high:
            continue
        if 3700.0 <= teff < 6750.0:
            chosen.append(int(row["source_id"]))
    chosen = sorted(chosen)
    folder = WORK / args.records
    parts: dict[str, list] = {}
    t0 = time.time()
    for done, source_id in enumerate(chosen, 1):
        try:
            result = transit_curves(source_id, folder)
        except ValueError as error:
            print(f"{source_id}: {error}"[:200], flush=True)
            continue
        if result is not None:
            for name, values in result.items():
                parts.setdefault(name, []).append(values)
        if done % 200 == 0:
            print(f"[{done}/{len(chosen)}] {time.time() - t0:.0f} s", flush=True)
    out = WORK / args.out / "curves.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **{name: np.concatenate(values) for name, values in parts.items()})
    total = sum(values.shape[0] for values in parts.get("curve", []))
    print(f"{len(parts.get('curve', []))} sources, {total} transits -> {out}")


def _half_range(values) -> float:
    """Half the 15.85-84.15 percentile range, the robust dispersion of the DR4 papers."""
    low, high = np.percentile(np.asarray(values, dtype=np.float64), [15.85, 84.15])
    return 0.5 * float(high - low)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

# Columns of the published epoch table kept as integers (bit fields and codes).
_INTEGER_COLUMNS = (
    "rv_invalid_reason",
    "radial_velocity_status",
    "outlier_status",
    "vbroad_invalid_reason",
    "grvs_invalid_reason",
)
_SKIPPED_COLUMNS = ("source_id", "transit_id", "solution_id", "els_probability")


def _integer(cell) -> int:
    try:
        return int(cell.strip() if isinstance(cell, str) else cell)
    except (TypeError, ValueError):
        return -1


def write_record(result: dict, published: dict[int, dict[str, str]], path: Path) -> None:
    """Write one source's arrays, with the published epoch parameters joined on transit."""
    arrays = {}
    meta = {}
    for key, value in result.items():
        if isinstance(value, np.ndarray):
            arrays[key] = value
        else:
            meta[key] = value
    if "transit_id" in arrays and published:
        names = sorted({name for row in published.values() for name in row})
        meta["gaia_columns"] = names
        for name in names:
            if name in _SKIPPED_COLUMNS:
                continue
            cells = [published.get(int(t), {}).get(name, "") for t in arrays["transit_id"]]
            if name in _INTEGER_COLUMNS:
                arrays[f"g_{name}"] = np.array([_integer(cell) for cell in cells], dtype=np.int64)
            else:
                arrays[f"g_{name}"] = np.array([_number(cell) for cell in cells])
        arrays["g_matched"] = np.array([int(t) in published for t in arrays["transit_id"]])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez(tmp, meta=json.dumps(meta), **arrays)
    os.replace(tmp, path)


def read_record(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    with np.load(path, allow_pickle=False) as stored:
        meta = json.loads(str(stored["meta"]))
        arrays = {key: stored[key] for key in stored.files if key != "meta"}
    return meta, arrays


def read_sample(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _parameters(row: dict[str, str]) -> tuple[float, float, float]:
    def value(*names, default):
        for name in names:
            number = _number(row.get(name, ""))
            if math.isfinite(number):
                return number
        return default

    return (
        value("tpl_teff", "rv_template_teff", "teff", default=5500.0),
        value("tpl_logg", "rv_template_logg", "logg", default=4.5),
        value("tpl_mh", "rv_template_fe_h", "mh", default=0.0),
    )


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def command_fetch(args) -> None:
    """Download the two DataLink products of every source of the sample, in batches."""
    from albireo import gaia_dr4

    _anonymous_client()
    ids = [int(row["source_id"]) for row in read_sample(Path(args.sample))]
    ids = ids[args.offset :: args.stride]
    products = [EPOCH_PARAMETERS_SINGLE, gaia_dr4.EPOCH_SPECTRUM]
    if args.product:
        products = [args.product]
    for product in products:
        for start in range(0, len(ids), args.batch):
            batch = ids[start : start + args.batch]
            t0 = time.time()
            try:
                tables = gaia_dr4.datalink_tables(
                    batch, product, timeout=args.timeout, batch_size=args.batch
                )
                found = sum(1 for text in tables.values() if text)
                label = f"{product} {start}+{len(batch)}"
                print(f"{label}: {found} with rows, {time.time() - t0:.0f} s", flush=True)
            except Exception as error:  # the next batch may still be served
                label = f"{product} {start}+{len(batch)}"
                print(f"{label}: FAILED {type(error).__name__}: {error}"[:400], flush=True)


def command_templates(args) -> None:
    """Resolve and build the template of every source of the sample, before a parallel run."""
    from concurrent.futures import ThreadPoolExecutor

    rows = read_sample(Path(args.sample))
    triples = sorted({_parameters(row) for row in rows})
    nodes = sorted({nearest_node(*triple) for triple in triples})
    print(f"{len(rows)} sources, {len(triples)} template parameter sets, {len(nodes)} nodes")
    lsf_tables()

    def build(node):
        for attempt in range(6):
            try:
                node_deviation(node)
                return ""
            except Exception as error:
                if attempt == 5:
                    return f"{node}: FAILED {type(error).__name__}: {error}"[:300]
                time.sleep(10.0 * (attempt + 1))
        return ""

    with ThreadPoolExecutor(args.threads) as pool:
        for done, line in enumerate(pool.map(build, nodes), 1):
            if line:
                print(line, flush=True)
            if done % 50 == 0:
                print(f"{done}/{len(nodes)} nodes", flush=True)


def _measure_one(job) -> str:
    source_id, parameters, folder, overwrite = job
    path = Path(folder) / f"{source_id}.npz"
    if path.is_file() and not overwrite:
        return f"{source_id} cached"
    t0 = time.time()
    try:
        result = measure_source(source_id, parameters)
        published = load_epoch_rvs(source_id)
    except Exception as error:
        # A record is written for a failure too, so that no source leaves the sample unseen.
        status = f"failed: {type(error).__name__}: {error}"[:300]
        write_record({"source_id": int(source_id), "status": status}, {}, path)
        return f"{source_id} {status}"
    write_record(result, published, path)
    return f"{source_id} {result['status']} {time.time() - t0:.1f} s"


def command_measure(args) -> None:
    import multiprocessing

    rows = read_sample(Path(args.sample))
    folder = WORK / args.records
    jobs = [(int(row["source_id"]), _parameters(row), str(folder), args.overwrite) for row in rows]
    jobs = jobs[args.offset :: args.stride]
    if args.jobs <= 1:
        for job in jobs:
            print(_measure_one(job), flush=True)
        return
    context = multiprocessing.get_context("spawn")
    with context.Pool(args.jobs, maxtasksperchild=args.recycle) as pool:
        for line in pool.imap_unordered(_measure_one, jobs):
            print(line, flush=True)


_TRANSIT_COLUMNS = (
    "transit_id obs_time_rv fov ccd_row combined_ccds deblended_ccds is_contaminated "
    "normalisation_method kept n_finite snr_median t_velocity t_sigma t_sigma_ivar t_chi2 "
    "t_chi2_null t_n_pixels t_delta_chi2 t_at_edge s_velocity s_sigma s_sigma_ivar s_chi2 "
    "s_n_pixels g_matched g_radial_velocity g_radial_velocity_error "
    "g_raw_radial_velocity_error g_rv_validity_flag g_rv_invalid_reason "
    "g_radial_velocity_status g_rv_outlier_probability g_outlier_status g_grvs_mag "
    "g_expected_sig_to_noise g_rv_systematic_corr g_rad_vel_bary_corr g_emission_lines "
    "g_rv_assumed_sb2 g_vbroad"
).split()
_INTEGER_TRANSIT_COLUMNS = {
    "transit_id",
    "fov",
    "ccd_row",
    "combined_ccds",
    "deblended_ccds",
    "normalisation_method",
    "n_finite",
    "g_rv_invalid_reason",
    "g_radial_velocity_status",
    "g_outlier_status",
}


def command_collect(args) -> None:
    """Gather the records into one per-transit table and one per-source table."""
    folder = WORK / args.records
    sample = {int(row["source_id"]): row for row in read_sample(Path(args.sample))}
    columns: dict[str, list] = {name: [] for name in ("source_id", *_TRANSIT_COLUMNS)}
    sources = []
    for path in sorted(folder.glob("*.npz")):
        if ".tmp" in path.name:
            continue
        meta, arrays = read_record(path)
        sid = int(meta["source_id"])
        stack = meta.get("stack") or {}
        row = {
            "source_id": sid,
            "status": meta.get("status", ""),
            "n_transits": 0,
            "n_kept": 0,
            "node_teff": float("nan"),
            "node_logg": float("nan"),
            "node_mh": float("nan"),
        }
        for name in ("ok", "vsini", "velocity", "sigma", "amplitude", "chi2", "n_pixels"):
            row[f"stack_{name}"] = stack.get(name, float("nan"))
        if "node" in arrays:
            row["node_teff"], row["node_logg"], row["node_mh"] = (float(v) for v in arrays["node"])
        for name in ("vsini_used", "amplitude_used", "realigned", "first_pass_spread"):
            row[name] = float(arrays[name]) if name in arrays else float("nan")
        if "transit_id" in arrays:
            n = arrays["transit_id"].size
            row["n_transits"] = n
            row["n_kept"] = int(arrays["kept"].sum())
            columns["source_id"].append(np.full(n, sid, dtype=np.int64))
            for name in _TRANSIT_COLUMNS:
                if name in arrays:
                    values = arrays[name]
                elif name in _INTEGER_TRANSIT_COLUMNS:
                    values = np.full(n, -1, dtype=np.int64)
                else:
                    values = np.full(n, np.nan)
                if name in _INTEGER_TRANSIT_COLUMNS:
                    values = values.astype(np.int64)
                elif values.dtype != bool:
                    values = values.astype(np.float64)
                columns[name].append(values)
        sources.append({**sample.get(sid, {}), **row})
    out = WORK / args.out
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "transits.npz", **{name: np.concatenate(parts) for name, parts in columns.items()}
    )
    names = list(dict.fromkeys(name for row in sources for name in row))
    with open(out / "sources.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=names, restval="")
        writer.writeheader()
        writer.writerows(sources)
    total = sum(part.size for part in columns["source_id"])
    print(f"{len(sources)} sources, {total} transits -> {out}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch")
    fetch.add_argument("sample")
    fetch.add_argument("--batch", type=int, default=50)
    fetch.add_argument("--timeout", type=float, default=3600.0)
    fetch.add_argument("--offset", type=int, default=0)
    fetch.add_argument("--stride", type=int, default=1)
    fetch.add_argument("--product", default=None)
    fetch.set_defaults(run=command_fetch)
    measure = commands.add_parser("measure")
    measure.add_argument("sample")
    measure.add_argument("--records", default="records")
    measure.add_argument("--jobs", type=int, default=1)
    measure.add_argument("--recycle", type=int, default=20)
    measure.add_argument("--offset", type=int, default=0)
    measure.add_argument("--stride", type=int, default=1)
    measure.add_argument("--overwrite", action="store_true")
    measure.set_defaults(run=command_measure)
    templates = commands.add_parser("templates")
    templates.add_argument("sample")
    templates.add_argument("--threads", type=int, default=6)
    templates.set_defaults(run=command_templates)
    collect = commands.add_parser("collect")
    collect.add_argument("sample")
    collect.add_argument("--records", default="records")
    collect.add_argument("--out", default="results")
    collect.set_defaults(run=command_collect)
    curves = commands.add_parser("curves")
    curves.add_argument("sample")
    curves.add_argument("--records", default="records")
    curves.add_argument("--out", default="results")
    curves.add_argument("--reference", default="apogee")
    curves.add_argument("--low", type=float, default=12.0)
    curves.add_argument("--high", type=float, default=14.0)
    curves.set_defaults(run=command_curves)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    sys.exit(main())
