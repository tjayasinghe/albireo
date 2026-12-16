"""Gaia DR4 RVS epoch spectra: retrieval, reading and the set-up of an analysis.

**Experimental.** This module is a client of an external service released on
2 December 2026; its names may change while the release is new.

Gaia DR4 is the first release to publish one RVS spectrum per field-of-view transit
(``rvs_epoch_spectrum``, 6.9 billion spectra) and the two velocities of every transit in
which the RVS pipeline detected double lines (``rvs_epoch_parameters_double``). For one
source this module retrieves:

- the epoch spectra, through the archive's DataLink service (retrieval type
  ``EPOCH_SPECTRUM_RVS``), read into :class:`EpochSpectra`;
- the double-lined transit velocities (``EPOCH_PARAMETERS_RVS_DOUBLE``), read into
  :class:`DoubleLinedVelocities`;
- the orbital solutions of ``nss_two_body_orbit`` and the per-source flags of
  ``all_source_flags`` and ``all_source_rvs``, through the archive's TAP service.

:func:`fetch_gaia_dr4` returns all of them as one :class:`GaiaDR4Source`, whose
:meth:`~GaiaDR4Source.dataset` is an albireo :class:`~albireo.Dataset` and whose
:meth:`~GaiaDR4Source.disentangler` is a :class:`~albireo.Disentangler` declared from the
published orbit. Every retrieved table is cached on disk under
``albireo.examples.cache_dir() / "gaia_dr4"``, so a source is downloaded once.

The reader applies the conventions of the DR4 data model (Gaia DR4 documentation
§25.18.3), each of which it states rather than assumes:

- The wavelengths are ``846.0 + 0.025 i`` nm for ``i = 0..960``, in vacuum (the grid of
  :data:`albireo.gaia.RVS_DR4_EPOCH`).
- The spectra are in the solar-system barycentric frame: the wavelength grid of each CCD
  spectrum was shifted by the transit's barycentric correction before the three CCDs were
  combined. The dataset is therefore declared ``frame="barycentric"`` with ``v_bary = 0``.
- ``obs_time_rv`` is the barycentric Julian date in TCB minus 2,455,197.5 d. albireo's
  epochs carry BJD in TDB, and the reader converts with the defining relation of IAU 2006
  Resolution B3 (:func:`tcb_to_tdb`); the two scales differ by 18-21 s in 2014-2020.
- Each CCD spectrum was normalised to its pseudo-continuum before the CCDs were combined.
  The combined spectrum was then divided by its median (``normalisation_method = 3``).
  The data model assigns ``0`` (left as combined) to transits with double lines, but every
  measured spectrum, double-lined transits included, carries ``3``; a spectrum with ``0``
  is divided by its median here. A spectrum whose median was negative (``4``) and the few
  spectra normalised by mistake with a template (``2``) are not used.
- The archive publishes a few transits twice, under two ``transit_id`` values with the
  same time, field of view, CCD row and flux; the second copy is left out.
- The fluxes and the squared uncertainties of the CCD spectra were linearly interpolated
  onto the published grid before they were averaged. The interpolation correlates the
  noise of neighbouring samples, which the published ``flux_error`` does not express.

References
----------
Gaia Collaboration 2026, Gaia Data Release 4 documentation, release 1.0, §6 and §25.18
Katz, D., Sartoretti, P., Guerrier, A., et al. 2023, A&A, 674, A5
Sartoretti, P., Blomme, R., Guerrier, A., et al. 2026, arXiv:2612.05093
Sartoretti, P., Katz, D., Cropper, M., et al. 2018, A&A, 616, A6
"""

from __future__ import annotations

import csv
import dataclasses
import io
import math
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from albireo.data import Dataset, EpochData
from albireo.gaia import RVS_DR4_EPOCH

__all__ = [
    "DATALINK_URL",
    "EPOCH_PARAMETERS_DOUBLE",
    "EPOCH_SPECTRUM",
    "ERROR_SCALE",
    "INSTRUMENT",
    "NOISE_CORRELATION",
    "REF_EPOCH_JYEAR",
    "RELEASE",
    "TAP_URL",
    "TIME_ORIGIN_JD",
    "DoubleLinedVelocities",
    "EpochSpectra",
    "GaiaDR4Dataset",
    "GaiaDR4Source",
    "NSSOrbit",
    "datalink_tables",
    "default_lsf_sigma_kms",
    "double_lined_targets",
    "fetch_gaia_dr4",
    "obs_time_to_bjd_tdb",
    "prefetch",
    "read_double_lined_velocities",
    "read_epoch_spectra",
    "tcb_to_tdb",
]

DATALINK_URL = "https://gea.esac.esa.int/data-server/data"
"""The Gaia archive's DataLink service, which serves the epoch products by source."""

TAP_URL = "https://gea.esac.esa.int/tap-server/tap/sync"
"""The Gaia archive's synchronous TAP endpoint (ADQL; a sync query is limited to 60 s)."""

RELEASE = "Gaia DR4"
"""The ``RELEASE`` value of a DataLink request."""

EPOCH_SPECTRUM = "EPOCH_SPECTRUM_RVS"
"""DataLink retrieval type of ``rvs_epoch_spectrum``."""

EPOCH_PARAMETERS_DOUBLE = "EPOCH_PARAMETERS_RVS_DOUBLE"
"""DataLink retrieval type of ``rvs_epoch_parameters_double``."""

TIME_ORIGIN_JD = 2455197.5
"""The offset of ``obs_time_rv``: the barycentric Julian date in TCB of 2010-01-01T00:00:00."""

MAX_SOURCES_PER_CALL = 50
"""The archive's limit on the number of source identifiers in one anonymous DataLink
request: 51 identifiers returned HTTP 500 in December 2026. The limit is 5000 with an
archive login, which this module does not use."""

_N_SAMPLES = int(RVS_DR4_EPOCH.n_pixels)

# IAU 2006 Resolution B3: TDB = TCB - L_B (JD_TCB - T_0) 86400 s + TDB_0.
_L_B = 1.550519768e-8
_T0_JD = 2443144.5003725
_TDB0_DAYS = -6.55e-5 / 86400.0


def tcb_to_tdb(jd_tcb):
    """Barycentric Julian date in TDB from the same date in TCB.

    The defining linear relation of IAU 2006 Resolution B3,
    ``TDB = TCB - L_B (JD_TCB - T_0) + TDB_0``, with ``L_B = 1.550519768e-8``,
    ``T_0 = 2443144.5003725`` and ``TDB_0 = -6.55e-5`` s. Both scales run at the
    barycentre, so no position enters. TCB is ahead of TDB by 18.4 s at the start of the
    DR4 data (2014-07-25) and by 21.1 s at its end (2020-01-20), as astropy's
    ``Time(..., scale="tcb").tdb`` gives to 0.1 ms.

    Parameters
    ----------
    jd_tcb
        Julian date(s) on the TCB scale; scalar or array.

    Returns
    -------
    numpy.ndarray
        The same instants as Julian dates on the TDB scale.

    Examples
    --------
    >>> round(float((tcb_to_tdb(2458000.0) - 2458000.0) * 86400.0), 2)
    -19.9
    """
    jd = np.asarray(jd_tcb, dtype=np.float64)
    return jd - _L_B * (jd - _T0_JD) + _TDB0_DAYS


def obs_time_to_bjd_tdb(obs_time_rv):
    """BJD in TDB from the archive's ``obs_time_rv`` (BJD in TCB minus 2,455,197.5 d)."""
    return tcb_to_tdb(np.asarray(obs_time_rv, dtype=np.float64) + TIME_ORIGIN_JD)


# ---------------------------------------------------------------------------
# The archive's CSV serialisation
# ---------------------------------------------------------------------------


def _array(cell: str | None, dtype=np.float64) -> np.ndarray | None:
    """An array cell of the archive's CSV, ``"(v1, v2, ...)"``; ``None`` for a null cell.

    The archive writes NaN as ``NaN`` and a null array as an empty cell. An empty pair of
    parentheses is an array of length zero.
    """
    if cell is None:
        return None
    text = cell.strip()
    if not text or text.lower() == "null":
        return None
    if text[0] in "([" and text[-1] in ")]":
        text = text[1:-1]
    text = text.strip()
    if not text:
        return np.zeros(0, dtype=dtype)
    values = [value.strip() for value in text.split(",")]
    if np.dtype(dtype).kind in "iu":
        return np.asarray([int(value) for value in values], dtype=dtype)
    return np.asarray(values, dtype=np.float64).astype(dtype, copy=False)


def _scalar(cell: str | None, kind: str):
    """A scalar cell: ``kind`` is ``"int"``, ``"float"``, ``"bool"`` or ``"str"``.

    An empty or ``null`` cell is ``None`` for every kind except ``"float"``, where it is
    ``nan``.
    """
    text = "" if cell is None else cell.strip()
    if not text or text.lower() == "null":
        return math.nan if kind == "float" else None
    if kind == "int":
        return int(text)
    if kind == "float":
        return float(text)
    if kind == "bool":
        lowered = text.lower()
        if lowered in ("true", "t", "1"):
            return True
        if lowered in ("false", "f", "0"):
            return False
        raise ValueError(f"not a boolean cell: {cell!r}")
    return text


def _csv_records(text: str) -> tuple[list[str], list[dict[str, str]]]:
    """The header and the rows of one CSV member, each row a mapping of column to cell."""
    if text.lstrip().startswith("<"):
        raise ValueError(
            "the archive returned XML rather than CSV, usually an error report: "
            f"{text.strip()[:300]!r}"
        )
    reader = csv.reader(io.StringIO(text))
    try:
        header = [name.strip() for name in next(reader)]
    except StopIteration:
        return [], []
    rows = [
        dict(zip(header, cells, strict=False)) for cells in reader if any(c.strip() for c in cells)
    ]
    return header, rows


def _require_columns(header: Sequence[str], needed: Iterable[str], what: str) -> None:
    missing = [name for name in needed if name not in header]
    if missing:
        raise ValueError(
            f"the {what} table lacks the column(s) {missing}; its columns are {list(header)}. "
            "The file is not a DATAMODEL_GAIA serialisation of this product."
        )


# ---------------------------------------------------------------------------
# rvs_epoch_spectrum
# ---------------------------------------------------------------------------

_SPECTRUM_COLUMNS = (
    "source_id",
    "transit_id",
    "flux",
    "flux_error",
    "obs_time_rv",
    "combined_ccds",
    "normalisation_method",
)

_USABLE_NORMALISATIONS = (0, 3)


@dataclasses.dataclass(frozen=True, eq=False)
class EpochSpectra:
    """The ``rvs_epoch_spectrum`` rows of one source, as published.

    One row per field-of-view transit, in the order of ``obs_time_rv``. Arrays are NumPy;
    the spectra are ``(n_transits, 961)``.

    Attributes
    ----------
    source_id
        The Gaia DR4 ``source_id``.
    transit_id
        Per transit. It encodes the field of view and the CCD row (:attr:`fov`,
        :attr:`ccd_row`).
    obs_time_rv
        Per transit, the archive's time: BJD in TCB minus 2,455,197.5 d (:attr:`bjd`
        converts it).
    flux, flux_error
        The published spectra and uncertainties, ``nan`` where every contributing CCD
        sample was masked.
    combined_ccds, deblended_ccds
        Per transit: the CCD spectra combined (1 to 3), and how many of them were
        deblended from an overlapping window.
    ccds
        ``(n_transits, 961)``: the CCD spectra combined in each sample. The archive
        stores the samples with fewer than ``combined_ccds`` sparsely (the
        ``combined_ccd_in_index`` and ``index`` columns); they are scattered here.
    normalisation_method
        Per transit: 3 (divided by the median of the combined spectrum), 0 (not divided
        by the median; the data model assigns it to double-lined transits, but every
        measured spectrum, double-lined ones included, has 3), 4 (negative median, not
        normalised), or 2 (a template normalisation applied by mistake to about ten
        spectra).
    is_contaminated
        Per transit: a nearby source contaminated the window without overlapping it and
        was not deblended.
    solution_id
        Per transit, the DPAC solution identifier.
    """

    source_id: int
    transit_id: np.ndarray
    obs_time_rv: np.ndarray
    flux: np.ndarray
    flux_error: np.ndarray
    combined_ccds: np.ndarray
    deblended_ccds: np.ndarray
    ccds: np.ndarray
    normalisation_method: np.ndarray
    is_contaminated: np.ndarray
    solution_id: np.ndarray

    def __post_init__(self) -> None:
        n = int(np.asarray(self.transit_id).size)
        for name in ("flux", "flux_error", "ccds"):
            value = np.asarray(getattr(self, name))
            if value.shape != (n, _N_SAMPLES):
                raise ValueError(f"{name} must have shape ({n}, {_N_SAMPLES}); got {value.shape}")

    def __len__(self) -> int:
        return int(self.transit_id.size)

    @property
    def n_transits(self) -> int:
        """Number of transits."""
        return int(self.transit_id.size)

    @property
    def wave(self) -> np.ndarray:
        """The published wavelength grid in vacuum Angstrom, ``8460 + 0.25 i``."""
        return RVS_DR4_EPOCH.wave.copy()

    @property
    def bjd(self) -> np.ndarray:
        """Per transit, BJD in TDB (:func:`tcb_to_tdb`)."""
        return obs_time_to_bjd_tdb(self.obs_time_rv)

    @property
    def fov(self) -> np.ndarray:
        """Per transit, the field of view: 1 (preceding) or 2 (following)."""
        return 1 + ((self.transit_id.astype(np.int64) >> 15) & 0x03)

    @property
    def ccd_row(self) -> np.ndarray:
        """Per transit, the across-scan CCD row, 4 to 7 for the RVS."""
        return (self.transit_id.astype(np.int64) >> 12) & 0x07

    def duplicates(self) -> np.ndarray:
        """Per transit, the index of an earlier transit it repeats, or -1.

        The archive publishes a few transits twice, under two ``transit_id`` values with the
        same ``obs_time_rv``, field of view, CCD row and flux (to 1e-6); its double-lined
        table marks the second copy invalid. Counted twice, such a transit would have
        twice its weight in a fit. The first copy in the order of the table (the lower
        ``transit_id``) is the one kept.
        """
        out = np.full(self.n_transits, -1, dtype=np.int64)
        first: dict[tuple[float, int, int], list[int]] = {}
        fov, row = self.fov, self.ccd_row
        for k in range(self.n_transits):
            key = (float(self.obs_time_rv[k]), int(fov[k]), int(row[k]))
            for j in first.get(key, []):
                if np.allclose(self.flux[k], self.flux[j], rtol=0.0, atol=1e-6, equal_nan=True):
                    out[k] = j
                    break
            else:
                first.setdefault(key, []).append(k)
        return out

    def reasons(self, *, contaminated: bool = False, min_ccds: int = 1) -> list[str]:
        """Per transit, why it is left out of :meth:`dataset` (an empty string if kept).

        A transit is left out when it repeats an earlier one (:meth:`duplicates`), when its
        normalisation is not usable (:attr:`normalisation_method` other than 0 and 3, or 0
        with a median that is not positive), when it is contaminated, when it combines
        fewer than ``min_ccds`` CCD spectra, or when fewer than half its samples are
        finite.

        Parameters
        ----------
        contaminated
            Keep the transits flagged ``is_contaminated``. Default ``False``: such a
            spectrum contains the lines of a second source at its own velocity, which the
            model has no component for.
        min_ccds
            Leave out the transits that combine fewer CCD spectra.
        """
        duplicate = self.duplicates()
        out = []
        for k in range(self.n_transits):
            method = int(self.normalisation_method[k])
            finite = np.isfinite(self.flux[k]) & np.isfinite(self.flux_error[k])
            finite &= self.flux_error[k] > 0.0
            if duplicate[k] >= 0:
                out.append(f"duplicate of transit {int(self.transit_id[duplicate[k]])}")
            elif method not in _USABLE_NORMALISATIONS:
                out.append(f"normalisation_method = {method}")
            elif method == 0 and not (finite.any() and np.median(self.flux[k][finite]) > 0.0):
                out.append("normalisation_method = 0 with a median that is not positive")
            elif bool(self.is_contaminated[k]) and not contaminated:
                out.append("is_contaminated")
            elif int(self.combined_ccds[k]) < int(min_ccds):
                out.append(f"combined_ccds = {int(self.combined_ccds[k])} < {int(min_ccds)}")
            elif int(finite.sum()) < _N_SAMPLES // 2:
                out.append(f"{int(finite.sum())} finite samples of {_N_SAMPLES}")
            else:
                out.append("")
        return out


def _scatter_ccds(combined: int, counts: np.ndarray | None, index: np.ndarray | None):
    """The per-sample CCD count from the archive's sparse pair of columns."""
    ccds = np.full(_N_SAMPLES, int(combined), dtype=np.int16)
    if index is None or counts is None:
        if (index is None) != (counts is None):
            raise ValueError("combined_ccd_in_index and index must both be null or neither")
        return ccds
    if index.shape != counts.shape:
        raise ValueError(
            f"combined_ccd_in_index has {counts.size} entries but index has {index.size}"
        )
    if index.size and (int(index.min()) < 0 or int(index.max()) >= _N_SAMPLES):
        raise ValueError(f"index holds a position outside 0..{_N_SAMPLES - 1}")
    ccds[index.astype(np.int64)] = counts.astype(np.int16)
    return ccds


def _spectra_from_rows(rows: Sequence[Mapping[str, str]], source_id: int) -> EpochSpectra:
    if not rows:
        raise ValueError(f"source {source_id} has no epoch spectra in the table")
    parsed = []
    for row in rows:
        flux = _array(row.get("flux"))
        error = _array(row.get("flux_error"))
        if flux is None or error is None:
            raise ValueError(f"transit {row.get('transit_id')} of {source_id} has no flux array")
        if flux.size != _N_SAMPLES or error.size != _N_SAMPLES:
            raise ValueError(
                f"transit {row.get('transit_id')} of {source_id} has {flux.size} flux and "
                f"{error.size} error samples; the DR4 grid has {_N_SAMPLES}"
            )
        combined = _scalar(row.get("combined_ccds"), "int")
        deblended = _scalar(row.get("deblended_ccds"), "int")
        method = _scalar(row.get("normalisation_method"), "int")
        contaminated = _scalar(row.get("is_contaminated"), "bool")
        parsed.append(
            {
                "transit_id": _scalar(row.get("transit_id"), "int"),
                "obs_time_rv": _scalar(row.get("obs_time_rv"), "float"),
                "flux": flux,
                "flux_error": error,
                "combined_ccds": 0 if combined is None else combined,
                "deblended_ccds": 0 if deblended is None else deblended,
                "ccds": _scatter_ccds(
                    0 if combined is None else combined,
                    _array(row.get("combined_ccd_in_index"), np.int64),
                    _array(row.get("index"), np.int64),
                ),
                "normalisation_method": -1 if method is None else method,
                "is_contaminated": bool(contaminated),
                "solution_id": _scalar(row.get("solution_id"), "int") or 0,
            }
        )
    parsed.sort(key=lambda p: (p["obs_time_rv"], p["transit_id"]))
    times = np.asarray([p["obs_time_rv"] for p in parsed], dtype=np.float64)
    if not np.all(np.isfinite(times)):
        raise ValueError(f"source {source_id}: a transit has no obs_time_rv")
    return EpochSpectra(
        source_id=int(source_id),
        transit_id=np.asarray([p["transit_id"] for p in parsed], dtype=np.int64),
        obs_time_rv=times,
        flux=np.stack([p["flux"] for p in parsed]),
        flux_error=np.stack([p["flux_error"] for p in parsed]),
        combined_ccds=np.asarray([p["combined_ccds"] for p in parsed], dtype=np.int16),
        deblended_ccds=np.asarray([p["deblended_ccds"] for p in parsed], dtype=np.int16),
        ccds=np.stack([p["ccds"] for p in parsed]),
        normalisation_method=np.asarray(
            [p["normalisation_method"] for p in parsed], dtype=np.int16
        ),
        is_contaminated=np.asarray([p["is_contaminated"] for p in parsed], dtype=bool),
        solution_id=np.asarray([p["solution_id"] for p in parsed], dtype=np.int64),
    )


def _group_by_source(rows: Iterable[Mapping[str, str]]) -> dict[int, list[Mapping[str, str]]]:
    groups: dict[int, list[Mapping[str, str]]] = {}
    for row in rows:
        source = _scalar(row.get("source_id"), "int")
        if source is None:
            raise ValueError("a row of the table has no source_id")
        groups.setdefault(int(source), []).append(row)
    return groups


def _members(path_or_bytes) -> list[tuple[str, str]]:
    """``(name, text)`` of every CSV in a DataLink zip, or of one CSV file."""
    if isinstance(path_or_bytes, bytes | bytearray):
        payload = bytes(path_or_bytes)
        name = "<bytes>"
    else:
        path = Path(path_or_bytes)
        payload = path.read_bytes()
        name = path.name
    if payload[:4] == b"PK\x03\x04" or payload[:4] == b"PK\x05\x06":
        out = []
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            for info in archive.infolist():
                if info.is_dir() or not info.filename.lower().endswith((".csv", ".ecsv")):
                    continue
                out.append((info.filename, archive.read(info).decode("utf-8")))
        return out
    return [(name, payload.decode("utf-8"))]


def _zip_names(payload: bytes) -> list[str]:
    """The member names of a zip payload; empty for anything else."""
    if payload[:4] not in (b"PK\x03\x04", b"PK\x05\x06"):
        return []
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        return [info.filename for info in archive.infolist() if not info.is_dir()]


def read_epoch_spectra(path) -> dict[int, EpochSpectra]:
    """Read ``rvs_epoch_spectrum`` rows from a DataLink download, by source.

    Parameters
    ----------
    path
        A zip file as the DataLink service returns it, a CSV member of one, or the
        ``bytes`` of either. The serialisation must be ``DATA_STRUCTURE=DATAMODEL_GAIA``
        and ``FORMAT=csv``: one row per transit, with the spectra as array cells.

    Returns
    -------
    dict
        :class:`EpochSpectra` per ``source_id``.

    Raises
    ------
    ValueError
        If a member is not this product, or a transit's arrays are not on the DR4 grid.
    """
    rows: list[dict[str, str]] = []
    for name, text in _members(path):
        header, members = _csv_records(text)
        if not header:
            continue
        _require_columns(header, _SPECTRUM_COLUMNS, f"epoch-spectrum ({name})")
        rows.extend(members)
    return {sid: _spectra_from_rows(group, sid) for sid, group in _group_by_source(rows).items()}


# ---------------------------------------------------------------------------
# rvs_epoch_parameters_double
# ---------------------------------------------------------------------------

_DOUBLE_COLUMNS = (
    "source_id",
    "transit_id",
    "obs_time_rv",
    "radial_velocity_primary",
    "radial_velocity_primary_error",
    "radial_velocity_secondary",
    "radial_velocity_secondary_error",
)


@dataclasses.dataclass(frozen=True, eq=False)
class DoubleLinedVelocities:
    """The ``rvs_epoch_parameters_double`` rows of one source: the double-lined transits.

    The RVS pipeline measured two velocities by two-dimensional correlation (TodCorHeavy)
    at the transits where it detected double lines. The velocities are barycentric and
    absolute, from synthetic templates (the template parameters are those of the
    correlation, not estimates of the stars' own). Per transit, in the order of
    ``obs_time_rv``.

    Attributes
    ----------
    source_id
        The Gaia DR4 ``source_id``.
    transit_id, obs_time_rv
        As in :class:`EpochSpectra`; ``transit_id`` joins the two tables.
    velocity, velocity_error
        ``(2, n)`` km/s: row 0 the primary, row 1 the secondary.
    valid
        ``(2, n)``: the archive's ``rv_validity_flag_primary`` and ``_secondary``.
    vbroad_valid
        ``(2, n)``: ``vbroad_validity_flag_primary`` and ``_secondary``.
    covariance
        ``(n,)`` km^2/s^2, ``covariance_v1_v2`` (``nan`` where not published).
    is_reordered
        ``(n,)``, as published: ``True`` where the two components as listed must be
        exchanged to follow the source's NSS orbit, ``False`` where they already follow
        it, and ``None`` where no order was decided: at every transit of a source the NSS
        pipeline did not confirm as double-lined, whose component order is then not
        consistent from transit to transit, and at a few transits of some confirmed
        sources (one to six of the 26-72 double-lined transits of five of fourteen
        confirmed sources examined, all with valid velocities). The listed
        velocities are those of the RVS pipeline, whose order is decided per transit;
        :meth:`reordered` applies the exchange. (The data model's description reads as
        though the archive had applied it; the velocities show that it has not: on
        Gaia DR4 1605384768664712320 the listed order misses the NSS orbit by 84 km/s
        rms and the exchanged order matches it to 0.7 km/s.)
    rad_vel_bary_corr
        ``(n,)`` km/s: the barycentric correction already applied to the spectra
        (positive is a redshift).
    rv_systematic_corr
        ``(n,)`` km/s: the systematic correction applied to the wavelength grid
        (positive is a blueshift).
    template
        Per component, the template ``teff``, ``logg`` and ``fe_h`` of each transit's
        correlation, each ``(n,)``.
    vbroad, vbroad_error
        ``(2, n)`` km/s, the line broadening per component.
    """

    source_id: int
    transit_id: np.ndarray
    obs_time_rv: np.ndarray
    velocity: np.ndarray
    velocity_error: np.ndarray
    valid: np.ndarray
    covariance: np.ndarray
    is_reordered: tuple[bool | None, ...]
    rad_vel_bary_corr: np.ndarray
    rv_systematic_corr: np.ndarray
    template: dict[str, dict[str, np.ndarray]]
    vbroad: np.ndarray
    vbroad_error: np.ndarray
    vbroad_valid: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.transit_id.size)

    @property
    def bjd(self) -> np.ndarray:
        """Per transit, BJD in TDB (:func:`tcb_to_tdb`)."""
        return obs_time_to_bjd_tdb(self.obs_time_rv)

    @property
    def ordered(self) -> bool:
        """Whether the NSS pipeline ordered the components (any ``is_reordered`` defined).

        :meth:`reordered` then gives the velocities in the order of the NSS orbit.
        """
        return any(flag is not None for flag in self.is_reordered)

    @property
    def n_unordered(self) -> int:
        """Transits whose ``is_reordered`` is null although the source is ordered."""
        if not self.ordered:
            return 0
        return sum(1 for flag in self.is_reordered if flag is None)

    def reordered(self) -> DoubleLinedVelocities:
        """The same transits with the components in the order of the NSS orbit.

        Where ``is_reordered`` is ``True`` the two components exchange every per-component
        field: velocity, error, validity, template parameters and line broadening. A
        transit whose flag is null (:attr:`n_unordered`) has no defined order and is left
        out: both its velocities are marked not valid. The result has ``is_reordered``
        ``False`` at the other transits. In the NSS convention the
        primary is the more massive component, ``K1 < K2`` (Sartoretti et al. 2026,
        Sect. 6.1.1), which is also the order albireo declares components in.

        Raises
        ------
        ValueError
            If the order is not defined (:attr:`ordered` is ``False``): the source has no
            confirmed orbit, and :func:`albireo.rvorbit.assign_components` orders the
            components at a period instead.
        """
        if not self.ordered:
            raise ValueError(
                f"Gaia DR4 {self.source_id}: is_reordered is null, so the archive defines no "
                "component order; order the velocity table at a period with "
                "albireo.rvorbit.assign_components"
            )
        swap = np.asarray([flag is True for flag in self.is_reordered], dtype=bool)
        undecided = np.asarray([flag is None for flag in self.is_reordered], dtype=bool)

        def exchanged(pair):
            if pair is None:
                return None
            pair = np.asarray(pair)
            return np.stack([np.where(swap, pair[1], pair[0]), np.where(swap, pair[0], pair[1])])

        template = {
            component: {
                label: np.where(
                    swap,
                    self.template[other][label],
                    self.template[component][label],
                )
                for label in self.template[component]
            }
            for component, other in (("primary", "secondary"), ("secondary", "primary"))
        }
        return dataclasses.replace(
            self,
            velocity=exchanged(self.velocity),
            velocity_error=exchanged(self.velocity_error),
            valid=exchanged(self.valid) & ~undecided,
            is_reordered=tuple(None if u else False for u in undecided),
            template=template,
            vbroad=exchanged(self.vbroad),
            vbroad_error=exchanged(self.vbroad_error),
            vbroad_valid=exchanged(self.vbroad_valid),
        )

    def usable(self) -> np.ndarray:
        """``(2, n)``: a finite velocity with a positive finite error and a valid flag."""
        v, s = self.velocity, self.velocity_error
        positive = np.where(np.isfinite(s), s, 0.0) > 0.0
        return np.isfinite(v) & np.isfinite(s) & positive & self.valid


def _double_from_rows(rows: Sequence[Mapping[str, str]], source_id: int) -> DoubleLinedVelocities:
    def floats(name: str) -> np.ndarray:
        return np.asarray([_scalar(row.get(name), "float") for row in rows], dtype=np.float64)

    def flags(name: str, default: bool) -> np.ndarray:
        out = []
        for row in rows:
            value = _scalar(row.get(name), "bool")
            out.append(default if value is None else value)
        return np.asarray(out, dtype=bool)

    order = np.argsort(
        np.asarray([_scalar(row.get("obs_time_rv"), "float") for row in rows]), kind="stable"
    )
    rows = [rows[int(k)] for k in order]
    template = {
        component: {
            label: floats(f"template_{label}_{component}") for label in ("teff", "logg", "fe_h")
        }
        for component in ("primary", "secondary")
    }
    return DoubleLinedVelocities(
        source_id=int(source_id),
        transit_id=np.asarray([_scalar(row.get("transit_id"), "int") for row in rows], np.int64),
        obs_time_rv=floats("obs_time_rv"),
        velocity=np.stack([floats("radial_velocity_primary"), floats("radial_velocity_secondary")]),
        velocity_error=np.stack(
            [floats("radial_velocity_primary_error"), floats("radial_velocity_secondary_error")]
        ),
        valid=np.stack(
            [flags("rv_validity_flag_primary", True), flags("rv_validity_flag_secondary", True)]
        ),
        covariance=floats("covariance_v1_v2"),
        is_reordered=tuple(_scalar(row.get("is_reordered"), "bool") for row in rows),
        rad_vel_bary_corr=floats("rad_vel_bary_corr"),
        rv_systematic_corr=floats("rv_systematic_corr"),
        template=template,
        vbroad=np.stack([floats("vbroad_primary"), floats("vbroad_secondary")]),
        vbroad_error=np.stack([floats("vbroad_primary_error"), floats("vbroad_secondary_error")]),
        vbroad_valid=np.stack(
            [
                flags("vbroad_validity_flag_primary", True),
                flags("vbroad_validity_flag_secondary", True),
            ]
        ),
    )


def read_double_lined_velocities(path) -> dict[int, DoubleLinedVelocities]:
    """Read ``rvs_epoch_parameters_double`` rows from a DataLink download, by source.

    The counterpart of :func:`read_epoch_spectra` for ``EPOCH_PARAMETERS_RVS_DOUBLE``.
    """
    rows: list[dict[str, str]] = []
    for name, text in _members(path):
        header, members = _csv_records(text)
        if not header:
            continue
        _require_columns(header, _DOUBLE_COLUMNS, f"double-lined velocity ({name})")
        rows.extend(members)
    return {sid: _double_from_rows(group, sid) for sid, group in _group_by_source(rows).items()}


# ---------------------------------------------------------------------------
# nss_two_body_orbit
# ---------------------------------------------------------------------------

REF_EPOCH_JYEAR = 2017.5
"""``gaia_source.ref_epoch`` of DR4 (Julian year, TCB), the origin of ``t_periastron``."""

_DOUBLE_LINED_TYPES = (
    "SB2",
    "SB2ScanAngleK1",
    "SB2ScanAngleK12",
    "AstroSpectroSB2",
    "EclipsingSpectroSB2",
)
"""The ``solution_type`` values of ``nss_two_body_orbit`` that fit both semi-amplitudes."""


def _jyear_to_jd(jyear: float) -> float:
    return 2451545.0 + (float(jyear) - 2000.0) * 365.25


def _value(row: Mapping[str, Any], name: str) -> float:
    value = row.get(name)
    return math.nan if value is None else float(value)


@dataclasses.dataclass(frozen=True)
class NSSOrbit:
    """One ``nss_two_body_orbit`` solution, with its times converted to BJD in TDB.

    Attributes
    ----------
    source_id, solution_type, subtype
        As published. A double-lined solution has one of the types in
        :attr:`double_lined`.
    period, period_error
        Days.
    t_periastron
        The published periastron epoch: days from ``gaia_source.ref_epoch``
        (J2017.5, TCB), within half a period of it.
    eccentricity, arg_periastron
        ``nan`` where the solution does not fit them; ``arg_periastron`` in degrees, of the
        first component, from the ascending node.
    center_of_mass_velocity, semi_amplitude_primary, semi_amplitude_secondary
        km/s, with their ``*_error`` in ``errors``. ``EclipsingSpectroSB2`` solutions
        publish ``mass_ratio`` (``M2 / M1 = K1 / K2``) and leave
        ``semi_amplitude_secondary`` null; it is computed here as ``K1 / mass_ratio``, with
        the error of K1 and of the mass ratio added in quadrature (their correlation is
        ignored).
    mass_ratio, g_luminosity_ratio
        As published. ``g_luminosity_ratio``, the fainter component's G-band luminosity over
        the brighter one's, is published only for ``EclipsingSpectroSB2``; its primary is
        the brighter star in G.
    errors
        The published standard errors by parameter name (``period_error`` is null for
        ``EclipsingSpectroSB2``).
    row
        Every column of the row.
    ref_epoch
        ``gaia_source.ref_epoch`` of the source in Julian years (TCB), the origin of
        ``t_periastron``: 2017.5 for every DR4 source.
    """

    source_id: int
    solution_type: str
    subtype: str
    period: float
    period_error: float
    t_periastron: float
    eccentricity: float
    arg_periastron: float
    center_of_mass_velocity: float
    semi_amplitude_primary: float
    semi_amplitude_secondary: float
    mass_ratio: float
    g_luminosity_ratio: float
    errors: dict[str, float]
    row: dict[str, Any] = dataclasses.field(repr=False)
    ref_epoch: float = REF_EPOCH_JYEAR

    @classmethod
    def from_row(cls, row: Mapping[str, Any], ref_epoch: float | None = None) -> NSSOrbit:
        names = (
            "period",
            "t_periastron",
            "eccentricity",
            "arg_periastron",
            "center_of_mass_velocity",
            "semi_amplitude_primary",
            "semi_amplitude_secondary",
            "mass_ratio",
        )
        errors = {name: _value(row, f"{name}_error") for name in names}
        solution_type = str(row.get("solution_type") or "")
        k1 = _value(row, "semi_amplitude_primary")
        k2 = _value(row, "semi_amplitude_secondary")
        q = _value(row, "mass_ratio")
        if solution_type == "EclipsingSpectroSB2" and not math.isfinite(k2) and q > 0.0:
            # The eclipsing solutions publish the mass ratio M2/M1 = K1/K2 instead of K2.
            k2 = k1 / q
            relative = math.hypot(errors["semi_amplitude_primary"] / k1, errors["mass_ratio"] / q)
            errors["semi_amplitude_secondary"] = k2 * relative
        return cls(
            source_id=int(row["source_id"]),
            solution_type=solution_type,
            subtype=str(row.get("subtype") or ""),
            period=_value(row, "period"),
            period_error=_value(row, "period_error"),
            t_periastron=_value(row, "t_periastron"),
            eccentricity=_value(row, "eccentricity"),
            arg_periastron=_value(row, "arg_periastron"),
            center_of_mass_velocity=_value(row, "center_of_mass_velocity"),
            semi_amplitude_primary=k1,
            semi_amplitude_secondary=k2,
            mass_ratio=q,
            g_luminosity_ratio=_value(row, "g_luminosity_ratio"),
            errors=errors,
            row=dict(row),
            ref_epoch=REF_EPOCH_JYEAR if ref_epoch is None else float(ref_epoch),
        )

    @property
    def double_lined(self) -> bool:
        """Whether the solution fits both semi-amplitudes (a double-lined type with K2)."""
        return self.solution_type in _DOUBLE_LINED_TYPES and math.isfinite(
            self.semi_amplitude_secondary
        )

    @property
    def ecc(self) -> float:
        """The eccentricity, 0 where the solution is circular (published as null)."""
        return 0.0 if not math.isfinite(self.eccentricity) else float(self.eccentricity)

    @property
    def omega(self) -> float:
        """The first component's argument of periastron in radians (0 where circular)."""
        if not math.isfinite(self.arg_periastron):
            return 0.0
        return math.radians(float(self.arg_periastron))

    @property
    def t_peri_bjd(self) -> float:
        """The periastron epoch as BJD in TDB."""
        return float(tcb_to_tdb(_jyear_to_jd(self.ref_epoch) + float(self.t_periastron)))

    @property
    def t_conj_bjd(self) -> float:
        """The conjunction of the first component (``nu + omega = pi/2``) as BJD in TDB.

        albireo's convention (:func:`albireo.kepler.t_conj_from_t_peri`): the first
        component is then farthest behind the plane of the sky.
        """
        from albireo.kepler import t_conj_from_t_peri

        return float(
            t_conj_from_t_peri(self.t_peri_bjd, period=self.period, ecc=self.ecc, omega=self.omega)
        )

    def radial_velocity(self, bjd, component: int = 0) -> np.ndarray:
        """The solution's velocity of a component (0 first, 1 second) at BJD in TDB, km/s."""
        from albireo.kepler import radial_velocity

        if component not in (0, 1):
            raise ValueError("component must be 0 or 1")
        k = self.semi_amplitude_primary if component == 0 else self.semi_amplitude_secondary
        omega = self.omega + (math.pi if component == 1 else 0.0)
        gamma = self.center_of_mass_velocity
        return np.asarray(
            radial_velocity(
                np.asarray(bjd, dtype=np.float64),
                period=self.period,
                t_peri=self.t_peri_bjd,
                ecc=self.ecc,
                omega=omega,
                k=k,
                gamma=0.0 if not math.isfinite(gamma) else gamma,
            )
        )

    def describe(self) -> str:
        """One line: type, period, semi-amplitudes and eccentricity with their errors."""
        e = self.errors

        def pm(value: float, error: float, fmt: str) -> str:
            if not math.isfinite(value):
                return "-"
            text = format(value, fmt)
            return text if not math.isfinite(error) else f"{text} +- {format(error, fmt)}"

        return (
            f"{self.solution_type}/{self.subtype}: P = {pm(self.period, e['period'], '.6g')} d, "
            f"K1 = {pm(self.semi_amplitude_primary, e['semi_amplitude_primary'], '.2f')}, "
            f"K2 = {pm(self.semi_amplitude_secondary, e['semi_amplitude_secondary'], '.2f')} "
            f"km/s, e = {pm(self.ecc, e['eccentricity'], '.3f')}, gamma = "
            f"{pm(self.center_of_mass_velocity, e['center_of_mass_velocity'], '.2f')} km/s"
        )


# ---------------------------------------------------------------------------
# The archive: DataLink, TAP and the cache
# ---------------------------------------------------------------------------


def _cache_root() -> Path:
    from albireo.examples import cache_dir

    return Path(cache_dir()) / "gaia_dr4"


def _source_ids(source_ids) -> list[int]:
    if isinstance(source_ids, int | np.integer | str):
        source_ids = [source_ids]
    out = []
    for value in source_ids:
        text = str(value).strip()
        if text.lower().startswith("gaia dr4 "):
            text = text[9:].strip()
        if not text.isdigit():
            raise ValueError(f"not a Gaia source_id: {value!r}")
        out.append(int(text))
    if len(set(out)) != len(out):
        raise ValueError("the source identifiers repeat")
    return out


def _datalink_request(ids: Sequence[int], retrieval_type: str, *, timeout: float) -> bytes:
    """One DataLink POST; alone so that a test can replace it."""
    from albireo.archive import _user_agent

    body = urllib.parse.urlencode(
        {
            "ID": ",".join(str(int(i)) for i in ids),
            "RETRIEVAL_TYPE": retrieval_type,
            "RELEASE": RELEASE,
            "DATA_STRUCTURE": "DATAMODEL_GAIA",
            "FORMAT": "csv",
            "USE_ZIP_ALWAYS": "true",
        }
    ).encode()
    request = urllib.request.Request(DATALINK_URL, data=body, headers={"User-Agent": _user_agent()})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _split_by_source(text: str) -> tuple[str, dict[int, list[str]]]:
    """The header line and the data lines of one CSV member, grouped by ``source_id``.

    The lines are kept as the archive wrote them, so a cached source is byte-identical to
    its part of the download. The serialisation has no line breaks inside a cell.
    """
    lines = text.splitlines()
    if not lines:
        return "", {}
    header = lines[0]
    names = [name.strip() for name in next(csv.reader([header]))]
    if "source_id" not in names:
        raise ValueError(f"the DataLink table has no source_id column: {names}")
    column = names.index("source_id")
    groups: dict[int, list[str]] = {}
    for line in lines[1:]:
        if not line.strip():
            continue
        cells = next(csv.reader([line]))
        groups.setdefault(int(cells[column]), []).append(line)
    return header, groups


def _cache_file(retrieval_type: str, source_id: int, *, empty: bool = False) -> Path:
    suffix = "none" if empty else "csv"
    return _cache_root() / retrieval_type.lower() / f"{int(source_id)}.{suffix}"


def datalink_tables(
    source_ids,
    retrieval_type: str = EPOCH_SPECTRUM,
    *,
    cache: bool = True,
    timeout: float = 900.0,
    batch_size: int = 50,
) -> dict[int, str]:
    """The CSV rows of a DataLink product for each source, from the cache or the archive.

    Requests ``DATA_STRUCTURE=DATAMODEL_GAIA`` and ``FORMAT=csv``: one row per transit,
    with the arrays as cells, which the standard library reads. The sources not cached are
    requested in batches of ``batch_size`` identifiers per POST (at most
    :data:`MAX_SOURCES_PER_CALL`, 50, without an archive login). Each source's rows are
    stored under ``cache_dir() / "gaia_dr4" / <retrieval type>`` as a CSV with the
    archive's header. A source absent from a table the archive returned is recorded with an
    empty ``.none`` file, so that it is not requested again; a response without any table
    (an empty body or an empty zip) is returned as ``""`` for its sources and not recorded,
    and a zip holding no table but other members (an error report) raises. Files are
    written only when complete.

    Parameters
    ----------
    source_ids
        One Gaia DR4 ``source_id`` or several (integers, or strings with an optional
        ``"Gaia DR4 "`` prefix).
    retrieval_type
        :data:`EPOCH_SPECTRUM`, :data:`EPOCH_PARAMETERS_DOUBLE`, or another DR4 DataLink
        type whose serialisation has a ``source_id`` column.
    cache
        Read and write the cache. ``False`` requests every source and stores nothing.
    timeout
        Seconds per request. In the week after the release a request for the spectra took
        one to two minutes per source, the wait of two to three minutes for the first byte
        included, and one for the double-lined table about 20 s per source.
    batch_size
        Identifiers per request.

    Returns
    -------
    dict
        Per source, the CSV text (header and that source's rows), or ``""`` where the
        archive has no row.

    Raises
    ------
    RuntimeError
        If a request fails after retries; the message names the sources not retrieved.
    """
    from albireo.archive import _with_retries
    from albireo.gaia import _write_atomically

    ids = _source_ids(source_ids)
    if not 1 <= int(batch_size) <= MAX_SOURCES_PER_CALL:
        raise ValueError(f"batch_size must lie in 1..{MAX_SOURCES_PER_CALL}")
    out: dict[int, str] = {}
    missing = []
    for sid in ids:
        if cache and _cache_file(retrieval_type, sid, empty=True).is_file():
            out[sid] = ""
        elif cache and _cache_file(retrieval_type, sid).is_file():
            out[sid] = _cache_file(retrieval_type, sid).read_text(encoding="utf-8")
        else:
            missing.append(sid)
    for start in range(0, len(missing), int(batch_size)):
        batch = missing[start : start + int(batch_size)]

        def call(batch=batch) -> bytes:
            return _datalink_request(batch, retrieval_type, timeout=timeout)

        try:
            payload = _with_retries(f"Gaia DataLink {retrieval_type}", call, attempts=4)
        except urllib.error.HTTPError as error:
            raise RuntimeError(
                f"the Gaia DataLink service rejected the request for {retrieval_type} "
                f"(HTTP {error.code}); sources not retrieved: {missing[start:]}"
            ) from error
        except RuntimeError as error:
            raise RuntimeError(f"{error}; sources not retrieved: {missing[start:]}") from error
        members = _members(payload)
        if not members:
            others = _zip_names(payload)
            if others:
                raise RuntimeError(
                    f"the Gaia DataLink service returned no table for {retrieval_type} but "
                    f"{others}; sources not retrieved: {missing[start:]}"
                )
        found: dict[int, list[str]] = {}
        header = ""
        for _name, text in members:
            head, groups = _split_by_source(text)
            if not head:
                continue
            if header and head != header:
                raise ValueError("the members of the DataLink download have different columns")
            header = head
            for sid, lines in groups.items():
                found.setdefault(sid, []).extend(lines)
        for sid in batch:
            lines = found.get(sid, [])
            text = "\n".join([header, *lines]) + "\n" if lines else ""
            out[sid] = text
            # Without a table the response says nothing about the source, and recording it
            # as having no rows would hide its data from every later call.
            if cache and header:
                path = _cache_file(retrieval_type, sid, empty=not lines)
                _write_atomically(path, text.encode("utf-8"))
    return {sid: out[sid] for sid in ids}


_SOURCE_ADQL = """
SELECT f.source_id, f.has_epoch_rvs, f.has_epoch_rv, f.in_gaia_source,
       r.rv_assumed_sb2, r.fraction_double_lined, r.external_apparent_grvs, r.grvs_mag,
       r.nb_transits_total, r.rv_nb_transits, r.rv_template_teff, r.rv_template_logg,
       r.rv_template_fe_h, r.vbroad, r.rv_amplitude_robust, r.rv_chisq_pvalue,
       r.fraction_emission_lines,
       a.ra, a.dec, a.ref_epoch, p.phot_g_mean_mag, p.phot_bp_mean_mag, p.phot_rp_mean_mag
FROM gaiadr4.all_source_flags AS f
LEFT JOIN gaiadr4.all_source_rvs AS r ON r.source_id = f.source_id
LEFT JOIN gaiadr4.all_source_astrometry AS a ON a.source_id = f.source_id
LEFT JOIN gaiadr4.all_source_photometry AS p ON p.source_id = f.source_id
WHERE f.source_id IN ({ids})
"""

_ORBIT_ADQL = "SELECT * FROM gaiadr4.nss_two_body_orbit WHERE source_id IN ({ids})"


def _tap(adql: str, *, timeout: float) -> list[dict[str, Any]]:
    """One synchronous ADQL query against the Gaia archive; alone so a test can replace it."""
    from albireo.archive import _tap_rows

    return _tap_rows(adql, url=TAP_URL, maxrec=100_000, timeout=timeout, service="Gaia")


def _catalogue(
    ids: Sequence[int], *, cache: bool, timeout: float, skip_unknown: bool = False
) -> dict[int, dict]:
    """Per source, the flags row and the orbit rows, from the cache or one query each.

    A source absent from ``all_source_flags`` raises, or with ``skip_unknown`` is left out.
    """
    import json

    out: dict[int, dict] = {}
    missing = []
    for sid in ids:
        path = _cache_root() / "catalogue" / f"{sid}.json"
        if cache and path.is_file():
            out[sid] = json.loads(path.read_text(encoding="utf-8"))
        else:
            missing.append(sid)
    if missing:
        listed = ", ".join(str(sid) for sid in missing)
        flags = {
            int(row["source_id"]): row
            for row in _tap(_SOURCE_ADQL.format(ids=listed), timeout=timeout)
        }
        orbits: dict[int, list[dict]] = {}
        for row in _tap(_ORBIT_ADQL.format(ids=listed), timeout=timeout):
            orbits.setdefault(int(row["source_id"]), []).append(row)
        from albireo.gaia import _write_atomically

        for sid in missing:
            if sid not in flags:
                if skip_unknown:
                    continue
                raise ValueError(f"Gaia DR4 has no source {sid} (not in all_source_flags)")
            record = {"source": flags[sid], "orbits": orbits.get(sid, [])}
            out[sid] = record
            if cache:
                path = _cache_root() / "catalogue" / f"{sid}.json"
                _write_atomically(path, json.dumps(record, indent=1, default=str).encode())
    return out


_TARGETS_ADQL = """
SELECT {top}o.source_id, o.solution_type, o.subtype, o.period, o.eccentricity,
       o.semi_amplitude_primary, o.semi_amplitude_secondary, o.center_of_mass_velocity,
       o.mass_ratio, o.g_luminosity_ratio, r.external_apparent_grvs, r.fraction_double_lined,
       r.rv_nb_transits
FROM gaiadr4.nss_two_body_orbit AS o
JOIN gaiadr4.all_source_flags AS f ON f.source_id = o.source_id
JOIN gaiadr4.all_source_rvs AS r ON r.source_id = o.source_id
WHERE o.solution_type IN ({types}) AND f.has_epoch_rvs = 3{where}
"""


def double_lined_targets(
    *,
    grvs_max: float = 12.0,
    period_range: tuple[float, float] | None = None,
    solution_types: Sequence[str] = _DOUBLE_LINED_TYPES,
    limit: int | None = 1000,
    timeout: float = 600.0,
) -> list[dict[str, Any]]:
    """Gaia DR4 sources with a double-lined orbital solution and epoch spectra.

    One TAP query joining ``nss_two_body_orbit`` with ``all_source_flags``
    (``has_epoch_rvs = 3``: epoch spectra and velocities, G_RVS <= 12, the level of every
    double-lined solution) and ``all_source_rvs``. On
    2026-12-07 the archive held 8,387 such solutions: 6,699 ``SB2``, 1,156
    ``AstroSpectroSB2``, 429 ``EclipsingSpectroSB2``, 98 ``SB2ScanAngleK1`` and 5
    ``SB2ScanAngleK12``. Each row can be passed to :func:`fetch_gaia_dr4` by its
    ``source_id``; :func:`datalink_tables` retrieves many sources in one request.

    Parameters
    ----------
    grvs_max
        Upper bound on ``external_apparent_grvs``.
    period_range
        ``(lo, hi)`` in days, or ``None``.
    solution_types
        The ``solution_type`` values to include; default every double-lined type.
    limit
        At most this many rows (``TOP``), or ``None`` for all. The order is the archive's.
    timeout
        Seconds for the query.

    Returns
    -------
    list of dict
        One row per solution: ``source_id``, ``solution_type``, ``subtype``, ``period``,
        ``eccentricity``, ``semi_amplitude_primary``, ``semi_amplitude_secondary`` (null for
        ``EclipsingSpectroSB2``, which gives ``mass_ratio`` = K1 / K2 instead),
        ``center_of_mass_velocity``, ``mass_ratio``, ``g_luminosity_ratio``,
        ``external_apparent_grvs``,
        ``fraction_double_lined`` and ``rv_nb_transits``.
    """
    allowed = set(_DOUBLE_LINED_TYPES)
    unknown = sorted(set(solution_types) - allowed)
    if unknown or not solution_types:
        raise ValueError(
            f"solution_types must be drawn from {sorted(allowed)}; got {list(solution_types)}"
        )
    # ADQL has no literal for an infinite or undefined number.
    if not math.isfinite(float(grvs_max)):
        raise ValueError(f"grvs_max must be a finite magnitude; got {grvs_max!r}")
    where = f" AND r.external_apparent_grvs <= {float(grvs_max)!r}"
    if period_range is not None:
        lo, hi = (float(v) for v in period_range)
        if not (0.0 < lo < hi and math.isfinite(hi)):
            raise ValueError("period_range must be (lo, hi) with 0 < lo < hi, both finite")
        where += f" AND o.period BETWEEN {lo!r} AND {hi!r}"
    if limit is not None and int(limit) < 1:
        raise ValueError("limit must be positive or None")
    adql = _TARGETS_ADQL.format(
        top="" if limit is None else f"TOP {int(limit)} ",
        types=", ".join(f"'{t}'" for t in solution_types),
        where=where,
    )
    return _tap(adql, timeout=timeout)


# ---------------------------------------------------------------------------
# One source
# ---------------------------------------------------------------------------

INSTRUMENT = "RVS"
"""The instrument key of every epoch the reader builds."""

NOISE_CORRELATION = 0.24
"""The lag-one correlation of the noise of neighbouring samples, which
:meth:`GaiaDR4Source.disentangler` declares by default (an AR(1) noise model).

The CCD spectra were linearly interpolated onto the published grid before they were
averaged. For a step equal to the pixel and a uniformly distributed offset, linear
interpolation of white noise gives a lag-one correlation of 0.236 and none beyond; the
published grid (0.25 A) beats against the pixel (0.245 A) with a period of 52 samples, so the
correlation varies along the spectrum about that mean. In the continuum of six sources of
G_RVS 6.8-9.9 the measured lag-one correlation was 0.23-0.27 (lags two to five below 0.06),
and the AR(1) model closest to the measured covariance in Kullback-Leibler divergence has
0.24 (``internal/design.md`` D77)."""

ERROR_SCALE = 0.85
"""The factor :meth:`GaiaDR4Source.dataset` applies to the published ``flux_error``.

The archive interpolated the squared errors of the CCD spectra linearly, which is not error
propagation: a linearly interpolated sample ``(1 - f) x_i + f x_(i+1)`` has the variance
``((1 - f)^2 + f^2) sigma^2``, two thirds of ``sigma^2`` on average, and the published
variance is ``sigma^2``. In the continuum of six sources the variance of the noise was
0.72-0.74 of the published one (0.666 for the interpolation alone), and 0.85 is the square
root of the measured 0.726 (``internal/design.md`` D77). Without the correction a fit's
residual z-score RMS is about 0.86 instead of 1.

The factor belongs with the AR(1) noise model of :data:`NOISE_CORRELATION`. A diagonal
noise model should keep the published errors (``error_scale = 1``): their overstated
variance then offsets the correlation the model ignores, and the parameter errors are within
about 4 per cent, whereas with 0.85 they would be 12-18 per cent too small.
:meth:`GaiaDR4Source.disentangler` and the pipeline choose the factor accordingly."""


@dataclasses.dataclass(frozen=True, eq=False)
class GaiaDR4Dataset(Dataset):
    """The :class:`~albireo.Dataset` that :meth:`GaiaDR4Source.dataset` returns.

    It is a :class:`~albireo.Dataset` in every respect and records, in addition, the factor
    that was applied to the published ``flux_error``, so that the noise of the spectra is
    known relative to the errors it holds. From that it states the trials that a calibration
    of a companion search on these spectra calls for (:attr:`calibration_draws`). A dataset
    rebuilt from its epochs (``Dataset(dataset.epochs)``) is a plain
    :class:`~albireo.Dataset` and states none.

    Parameters
    ----------
    epochs, frame
        As in :class:`~albireo.Dataset`.
    error_scale
        The factor applied to every published ``flux_error``.
    """

    error_scale: float = 1.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if not (math.isfinite(self.error_scale) and self.error_scale > 0.0):
            raise ValueError(f"error_scale must be positive; got {self.error_scale}")

    @property
    def calibration_draws(self) -> dict[str, Any]:
        """The trials a calibration of these spectra calls for.

        The noise measured on DR4 epoch spectra, :data:`ERROR_SCALE` times the published
        errors with the lag-one correlation :data:`NOISE_CORRELATION`, expressed relative to
        the errors this dataset holds, and primary templates drawn from the posterior of
        the no-companion fit. On 28 SB1 control sources this was the one combination of
        those tried whose companion-free draws had the spread of the detection statistic on
        the real spectra (``docs/benchmarks.md``, ``internal/design.md`` D79).
        :func:`albireo.detection_limit` takes these values for the arguments left at
        ``"auto"``.
        """
        return {
            "draw_noise_scale": ERROR_SCALE / self.error_scale,
            "draw_noise_correlation": NOISE_CORRELATION,
            "draw_templates": "posterior",
        }


def default_lsf_sigma_kms() -> float:
    """The Gaussian line-spread width to declare for DR4 epoch spectra, in km/s.

    The nominal RVS resolving power, 11,500, with the smoothing of the linear interpolation
    from the detector pixels onto the published grid added in quadrature
    (:func:`albireo.gaia.rvs_delivered_sigma_kms`): 11.60 km/s against the nominal 11.07.
    """
    from albireo.gaia import rvs_delivered_sigma_kms

    return float(rvs_delivered_sigma_kms(RVS_DR4_EPOCH))


@dataclasses.dataclass(frozen=True, eq=False)
class GaiaDR4Source:
    """Everything Gaia DR4 publishes for one source that an analysis of its spectra uses.

    Built by :func:`fetch_gaia_dr4`. ``spectra`` and ``double`` are ``None`` where the
    archive has no row of that product for the source.

    Attributes
    ----------
    source_id
        The Gaia DR4 ``source_id``.
    info
        The source's row of ``all_source_flags`` joined with ``all_source_rvs``,
        ``all_source_astrometry`` (``ra``, ``dec``, ``ref_epoch``) and
        ``all_source_photometry`` (G, BP, RP).
    orbits
        Every ``nss_two_body_orbit`` solution of the source.
    spectra
        The epoch spectra (:class:`EpochSpectra`).
    double
        The double-lined transit velocities (:class:`DoubleLinedVelocities`).
    double_requested
        Whether ``rvs_epoch_parameters_double`` was requested for the source.
    """

    source_id: int
    info: dict[str, Any]
    orbits: tuple[NSSOrbit, ...]
    spectra: EpochSpectra | None
    double: DoubleLinedVelocities | None
    double_requested: bool = True

    @property
    def has_epoch_rvs(self) -> int | None:
        """``all_source_flags.has_epoch_rvs``, a level graded by G_RVS.

        0: no epoch spectra; 1 (G_RVS > 14) and 2 (12-14): epoch spectra without epoch
        velocities; 3 (G_RVS <= 12): epoch spectra with epoch velocities, where the RVS
        pipeline searched for double lines.
        """
        value = self.info.get("has_epoch_rvs")
        return None if value is None else int(value)

    @property
    def rv_assumed_sb2(self) -> bool:
        """Whether the RVS pipeline detected double lines in at least ten transits."""
        return bool(self.info.get("rv_assumed_sb2"))

    @property
    def sb2_orbit(self) -> NSSOrbit | None:
        """The double-lined orbital solution, or ``None``.

        Where the source has more than one, the one with the most good velocity
        measurements (``rv_n_good_obs_primary``) is returned.
        """
        candidates = [orbit for orbit in self.orbits if orbit.double_lined]
        if not candidates:
            return None
        return max(candidates, key=lambda o: (o.row.get("rv_n_good_obs_primary") or 0, -o.period))

    def dataset(
        self,
        *,
        contaminated: bool = False,
        min_ccds: int = 1,
        error_scale: float | None = None,
        lsf_sigma_kms: float | None = None,
        transits: Sequence[int] | None = None,
        region: tuple[float, float] | None = None,
        mask: Sequence[tuple[float, float]] = (),
    ) -> GaiaDR4Dataset:
        """The epoch spectra as an albireo :class:`~albireo.Dataset`.

        Each kept transit becomes one :class:`~albireo.EpochData` on the published grid
        (vacuum Angstrom), with ``ivar = 1 / (error_scale * flux_error)**2`` and zero
        weight where the flux or its error is not finite or the error is not positive. The
        dataset is barycentric with ``v_bary = 0``, and the epochs carry BJD in TDB. A
        spectrum the archive left on its combined scale (``normalisation_method = 0``,
        which the data model gives for transits with double lines) is divided by its
        median, flux and error alike, which is the archive's own second normalisation of
        every other spectrum; all epochs then have the same scale. (In a census of 1456
        epoch spectra of 36 sources, 866 of them double-lined transits, every spectrum had
        method 3.)

        Parameters
        ----------
        contaminated
            Keep the transits flagged ``is_contaminated``.
        min_ccds
            Leave out the transits that combine fewer CCD spectra.
        error_scale
            Factor applied to every published ``flux_error``; default
            :data:`ERROR_SCALE`, which corrects the variance the archive's interpolation
            overstates. ``1.0`` keeps the published errors. The correlation the same
            interpolation introduces is not in the dataset; declare it in the noise model
            (:data:`NOISE_CORRELATION`, which :meth:`disentangler` does). With a diagonal
            noise model pass ``1.0`` (:data:`ERROR_SCALE`).
        lsf_sigma_kms
            The width each epoch declares (:attr:`albireo.EpochData.lsf_sigma_kms`);
            default :func:`default_lsf_sigma_kms`.
        transits
            Keep only these ``transit_id`` values, in addition to the criteria above.
        region
            ``(lo, hi)`` in vacuum Angstrom: keep only the samples inside.
        mask
            ``(lo, hi)`` ranges in vacuum Angstrom given zero weight (for instance an
            interstellar band or an emission line).

        Returns
        -------
        GaiaDR4Dataset
            A :class:`~albireo.Dataset` that records ``error_scale``. Through it a
            calibration of a companion search (:func:`albireo.detection_limit`) draws its
            trials with the measured DR4 noise and posterior templates by default
            (:attr:`GaiaDR4Dataset.calibration_draws`).

        Raises
        ------
        ValueError
            If the source has no epoch spectra, or none passes the criteria, or the
            region keeps fewer than two samples.
        """
        if self.spectra is None:
            raise ValueError(f"Gaia DR4 {self.source_id} has no epoch spectra")
        error_scale = ERROR_SCALE if error_scale is None else float(error_scale)
        if not (math.isfinite(error_scale) and error_scale > 0.0):
            raise ValueError("error_scale must be positive")
        spectra = self.spectra
        reasons = spectra.reasons(contaminated=contaminated, min_ccds=min_ccds)
        wanted = None if transits is None else {int(t) for t in transits}
        sigma = default_lsf_sigma_kms() if lsf_sigma_kms is None else float(lsf_sigma_kms)
        wave = RVS_DR4_EPOCH.wave
        keep = np.ones(wave.size, dtype=bool)
        if region is not None:
            lo, hi = (float(v) for v in region)
            keep = (wave >= lo) & (wave <= hi)
            if int(keep.sum()) < 2:
                raise ValueError(
                    f"the region {list(region)} keeps {int(keep.sum())} samples of the RVS "
                    f"grid, {wave[0]:.2f}-{wave[-1]:.2f} vacuum Angstrom"
                )
        masked = np.zeros(wave.size, dtype=bool)
        for lo, hi in mask:
            masked |= (wave >= float(lo)) & (wave <= float(hi))
        bjd = spectra.bjd
        epochs = []
        for k in range(spectra.n_transits):
            if reasons[k]:
                continue
            if wanted is not None and int(spectra.transit_id[k]) not in wanted:
                continue
            flux = spectra.flux[k].astype(np.float64, copy=True)
            error = spectra.flux_error[k].astype(np.float64, copy=True)
            good = np.isfinite(flux) & np.isfinite(error) & (error > 0.0)
            if int(spectra.normalisation_method[k]) == 0:
                # reasons() has left out a spectrum whose median is not positive.
                scale = float(np.median(flux[good]))
                flux /= scale
                error /= scale
            ivar = np.zeros_like(flux)
            ivar[good] = 1.0 / (float(error_scale) * error[good]) ** 2
            ivar[masked] = 0.0
            epochs.append(
                EpochData(
                    wave=wave[keep],
                    flux=np.where(good, flux, 0.0)[keep],
                    ivar=ivar[keep],
                    bjd=float(bjd[k]),
                    v_bary=0.0,
                    instrument=INSTRUMENT,
                    medium="vacuum",
                    lsf_sigma_kms=sigma,
                )
            )
        if not epochs:
            kept = sorted({r for r in reasons if r})
            selected = (
                ""
                if wanted is None
                else f"; transits= kept {len(wanted)} transit_id values, of which "
                f"{len(wanted & set(spectra.transit_id.tolist()))} are this source's"
            )
            raise ValueError(
                f"no epoch spectrum of Gaia DR4 {self.source_id} passes the criteria; the "
                f"reasons were {kept}{selected}"
            )
        return GaiaDR4Dataset(tuple(epochs), frame="barycentric", error_scale=error_scale)

    def kept_transits(self, *, contaminated: bool = False, min_ccds: int = 1) -> np.ndarray:
        """The ``transit_id`` of every transit :meth:`dataset` keeps with these criteria."""
        if self.spectra is None:
            return np.zeros(0, dtype=np.int64)
        reasons = self.spectra.reasons(contaminated=contaminated, min_ccds=min_ccds)
        return self.spectra.transit_id[[not r for r in reasons]]

    def velocity_curves(
        self,
        template,
        velocity,
        *,
        contaminated: bool = False,
        min_ccds: int = 1,
        transits: Sequence[int] | None = None,
        region: tuple[float, float] | None = None,
        mask: Sequence[tuple[float, float]] = (),
        lsf_sigma_v: Mapping[str, Any] | None = None,
        nuisance_order: int | None = 0,
        scale: str = "fixed",
        error_scale: float = 1.0,
    ):
        """The chi-square of one template at every transit and every velocity of an axis.

        :func:`albireo.curves.velocity_curves` on :meth:`dataset`, with the epochs labelled
        by ``transit_id``, the transits with deblended CCD spectra flagged, and every
        transit that :meth:`dataset` leaves out recorded in ``excluded`` with its reason.
        The times are BJD in TDB (:func:`obs_time_to_bjd_tdb`). nssvet times the transits
        from its own epoch table, in TCB, by ``transit_id``; the two scales differ by 18 to
        21 s over the DR4 interval.

        Parameters
        ----------
        template, velocity, lsf_sigma_v, nuisance_order, scale
            As in :func:`albireo.curves.velocity_curves`. Pass ``lsf_sigma_v=None`` for a
            template at the RVS resolution, or ``{INSTRUMENT: albireo.forward.PER_EPOCH}``
            to convolve an intrinsic template with each epoch's declared width.
        contaminated, min_ccds, transits, region, mask
            As in :meth:`dataset`.
        error_scale
            Factor on the published ``flux_error``; default 1.0. The curves are diagonal
            chi-squares, and with a diagonal noise model the published errors offset the
            correlation that the archive's interpolation introduced (:data:`ERROR_SCALE`).
            :data:`ERROR_SCALE` would make the curves narrower than the data support.

        Returns
        -------
        albireo.curves.VelocityCurves
        """
        from albireo.curves import velocity_curves

        dataset = self.dataset(
            contaminated=contaminated,
            min_ccds=min_ccds,
            error_scale=error_scale,
            transits=transits,
            region=region,
            mask=mask,
        )
        spectra = self.spectra
        assert spectra is not None  # dataset() raises otherwise
        reasons = spectra.reasons(contaminated=contaminated, min_ccds=min_ccds)
        wanted = None if transits is None else {int(t) for t in transits}
        kept, excluded = [], {}
        for k, reason in enumerate(reasons):
            transit = int(spectra.transit_id[k])
            if reason:
                excluded[str(transit)] = reason
            elif wanted is not None and transit not in wanted:
                excluded[str(transit)] = "not among the requested transits"
            else:
                kept.append(k)
        if len(kept) != dataset.n_epochs:  # dataset() and this selection must agree
            raise RuntimeError(f"{len(kept)} transits selected for {dataset.n_epochs} epochs")
        return velocity_curves(
            dataset,
            template,
            velocity,
            lsf_sigma_v=lsf_sigma_v,
            nuisance_order=nuisance_order,
            scale=scale,
            epoch_id=spectra.transit_id[kept],
            id_name="transit_id",
            flag=spectra.deblended_ccds[kept] > 0,
            excluded=excluded,
            metadata={
                "source_id": str(self.source_id),
                "release": "Gaia DR4",
                "product": "rvs_epoch_spectrum",
                "time_scale": "TDB",
                "time": "BJD from obs_time_rv (albireo.gaia_dr4.obs_time_to_bjd_tdb)",
                "error_scale": float(error_scale),
                "flag": "deblended_ccds > 0",
                "contaminated_kept": bool(contaminated),
                "min_ccds": int(min_ccds),
                "region_angstrom": None if region is None else [float(x) for x in region],
                "mask_angstrom": [[float(lo), float(hi)] for lo, hi in mask],
            },
        )

    def velocity_table(self, *, transits: Sequence[int] | None = None):
        """Gaia's double-lined velocities as an albireo :class:`~albireo.todcor.VelocityTable`.

        One epoch per double-lined transit (or per entry of ``transits``, ``nan`` where a
        transit has no double-lined row), components ``"primary"`` and ``"secondary"``,
        with the published errors and ``covariance_v1_v2``. A velocity whose validity flag
        is false is ``nan``. The velocities are absolute and barycentric.

        Where the NSS pipeline decided the component order
        (:attr:`DoubleLinedVelocities.ordered`), the components follow the NSS orbit
        (:meth:`DoubleLinedVelocities.reordered`). Otherwise they are in the order the
        RVS pipeline chose per transit, which is not consistent, and
        :func:`albireo.rvorbit.assign_components` orders them at a period
        (:meth:`rv_orbit` does both).
        """
        from albireo.todcor import VelocityTable

        if self.double is None:
            raise ValueError(f"Gaia DR4 {self.source_id} has no double-lined transits")
        d = self.double.reordered() if self.double.ordered else self.double
        index = {int(t): k for k, t in enumerate(d.transit_id)}
        order = (
            list(range(len(d))) if transits is None else [index.get(int(t), -1) for t in transits]
        )
        n = len(order)
        velocity = np.full((2, n), np.nan)
        sigma = np.full((2, n), np.nan)
        covariance = np.full((n, 2, 2), np.nan)
        bjd = np.full(n, np.nan)
        usable = d.usable()
        for j, k in enumerate(order):
            if k < 0:
                continue
            bjd[j] = d.bjd[k]
            for c in (0, 1):
                if usable[c, k]:
                    velocity[c, j] = d.velocity[c, k]
                    sigma[c, j] = d.velocity_error[c, k]
            covariance[j, 0, 0] = sigma[0, j] ** 2
            covariance[j, 1, 1] = sigma[1, j] ** 2
            cov = d.covariance[k] if math.isfinite(d.covariance[k]) else 0.0
            covariance[j, 0, 1] = covariance[j, 1, 0] = cov
        if transits is not None and self.spectra is not None:
            times = dict(zip(self.spectra.transit_id.tolist(), self.spectra.bjd, strict=True))
            for j, t in enumerate(transits):
                if not np.isfinite(bjd[j]) and int(t) in times:
                    bjd[j] = times[int(t)]
        nan = np.full(n, np.nan)
        return VelocityTable(
            names=("primary", "secondary"),
            bjd=bjd,
            instrument=(INSTRUMENT,) * n,
            velocity=velocity,
            sigma=sigma,
            sigma_ivar=sigma.copy(),
            covariance=covariance,
            light=np.full((2, n), np.nan),
            light_mode="gaia",
            chi2=nan.copy(),
            chi2_null=nan.copy(),
            n_pixels=np.zeros(n, dtype=int),
            delta_chi2=np.full((2, n), np.nan),
            blended=np.zeros(n, dtype=bool),
            at_edge=np.zeros((2, n), dtype=bool),
            refined=np.ones(n, dtype=bool),
            absolute=(True, True),
            frame="barycentric",
            settings={
                "source": f"Gaia DR4 {self.source_id} rvs_epoch_parameters_double",
                "order": "NSS orbit" if self.double.ordered else "per transit (RVS pipeline)",
            },
        )

    def rv_orbit(
        self,
        *,
        period: float | None = None,
        period_range: tuple[float, float] = (0.2, 3000.0),
        circular: bool = False,
    ):
        """A Keplerian fitted to Gaia's own double-lined velocities.

        For a source whose components the NSS pipeline ordered, the table of
        :meth:`velocity_table` is fitted from the NSS period (or ``period``), which is
        fitted with the other elements. Otherwise the
        period is searched first on the swap-invariant statistic
        (:func:`albireo.rvorbit.find_period` with ``swap_invariant=True``), which needs no
        component order, and the components are then ordered and the Keplerian fitted
        together (:func:`albireo.rvorbit.assign_components`). The second route serves the
        roughly three quarters of ``rv_assumed_sb2`` sources without a double-lined NSS
        solution (22,828 of 31,222 on 2026-12-07). Its result can declare a
        :meth:`disentangler`.

        The systemic velocity is shared: the velocities are absolute, from one template
        grid. The first component of the result is the one with the smaller
        semi-amplitude.

        At each trial period the velocities of an epoch whose residual exceeds five times
        the robust scatter of the normalised residuals (and five standard errors) are left
        out and the fit is repeated once, before the trials are compared: the RVS pipeline
        marks a few velocities valid that no orbit fits (one of 201 km/s where the orbit
        gives -11 and -1 km/s), and one such velocity can otherwise raise the chi-square at
        the period above that of an alias.

        Parameters
        ----------
        period
            The starting period, in days; default the NSS period where there is one.
            Otherwise the periods tried are the four highest peaks of the swap-invariant
            search with one harmonic and with two (the second ranks an eccentric orbit's
            period higher), and twice each of them; the fit with the lowest reduced
            chi-square is kept.
        period_range
            The search range in days, used without a period.
        circular
            Fit a circular orbit.

        Returns
        -------
        albireo.rvorbit.RVOrbit
            The first component has the smaller semi-amplitude. With an NSS order the
            names are the archive's, so ``("secondary", "primary")`` where the NSS
            primary has the larger semi-amplitude; without one the first is named
            ``"primary"``.
        """
        from albireo.rvorbit import assign_components, find_period, fit_rv_orbit

        table = self.velocity_table()
        orbit = self.sb2_orbit
        ordered = self.double is not None and self.double.ordered
        if period is None and ordered and orbit is not None:
            period = orbit.period

        def clipped(fit_one, table):
            """``fit_one(table)``, repeated once without the epochs far off its orbit."""
            fitted, assigned = fit_one(table)
            outliers = _outlying_epochs(fitted, assigned)
            if outliers.any():
                velocity = np.array(table.velocity, dtype=float)
                velocity[:, outliers] = np.nan
                fitted, assigned = fit_one(dataclasses.replace(table, velocity=velocity))
            return fitted, assigned

        def fit(table):
            """The best Keplerian and the table in its component order."""
            if ordered:
                trial = period
                if trial is None:
                    trial = float(find_period(table, period_range=period_range)["period"])

                def one(table):
                    fitted = fit_rv_orbit(
                        table, period=float(trial), circular=circular, gamma="shared"
                    )
                    return fitted, table

                return clipped(one, table)
            if period is not None:
                candidates = [float(period)]
            else:
                # |v1 - v2| repeats every half period on a circular orbit, so each peak of
                # the swap-invariant search is tried at twice its period as well (as the
                # pipeline does), and the Keplerian with the lowest reduced chi-square is
                # kept.
                candidates = []
                for harmonics in (1, 2):
                    found = find_period(
                        table,
                        period_range=period_range,
                        swap_invariant=True,
                        n_harmonics=harmonics,
                    )
                    for peak in [found["period"], *found["aliases"][:3]]:
                        for trial in (float(peak), 2.0 * float(peak)):
                            if not any(abs(trial / p - 1.0) < 0.02 for p in candidates):
                                candidates.append(trial)
            best = None
            for trial in candidates:

                def one(table, trial=trial):
                    assigned, fitted, _assignment = assign_components(
                        table,
                        period=trial,
                        circular=circular,
                        gamma="shared",
                        period_window=_CANDIDATE_PERIOD_WINDOW,
                    )
                    return fitted, assigned

                try:
                    fitted, assigned = clipped(one, table)
                except (ValueError, RuntimeError, np.linalg.LinAlgError):
                    continue
                # Reduced chi-square, so that a trial that used fewer velocities is not
                # preferred for that reason.
                reduced = _reduced_chi2(fitted)
                if best is None or reduced < best[0]:
                    best = (reduced, fitted, assigned)
            if best is None:
                raise ValueError(
                    f"Gaia DR4 {self.source_id}: no Keplerian could be fitted to the "
                    f"double-lined velocities at the periods tried, {candidates}"
                )
            return best[1], best[2]

        fitted, _assigned = fit(table)
        if ordered:
            return _mass_ordered(fitted)
        # Without an NSS order the rows carry no identity: the more massive component
        # (the smaller K) is called the primary, as in the NSS convention.
        return _renamed(_mass_ordered(fitted), ("primary", "secondary"))

    def orbit_declaration(
        self,
        source=None,
        *,
        t_conj: Any = "gaia",
        k_range: float = 0.3,
        period_errors: float = 10.0,
    ):
        """An albireo :class:`~albireo.Orbit` declared from a published or fitted orbit.

        Parameters
        ----------
        source
            The orbit to declare from: an :class:`NSSOrbit`, an
            :class:`~albireo.rvorbit.RVOrbit` (from :meth:`rv_orbit`), or ``None`` for
            :attr:`sb2_orbit`.
        t_conj
            ``"gaia"`` (default) declares the conjunction uniformly about the one of
            ``source``, within five per cent of a period or half the phase distance to the
            other component's conjunction, whichever is smaller; ``"scan"`` locates it by a
            scan over one period, as for any :class:`~albireo.Orbit`; anything else is
            passed on. The spectra do not determine which star is which: exchanging the two
            components (their spectra, light-scaled, and their semi-amplitudes) and moving
            the conjunction to the other one fits equally well, and the exchanged
            semi-amplitudes lie inside the declared ranges wherever
            ``K1 / K2 > 1 / (1 + k_range)`` (for ``K1 < K2``). The scan can then end in
            either identification, and the declared names can end on the wrong stars. The
            default keeps the published identification: the other conjunction lies outside
            its window, which narrows on an eccentric orbit, where the two conjunctions can
            be a few per cent of a period apart.
        k_range
            The semi-amplitude priors are uniform over ``K (1 -+ k_range)`` about the
            values of ``source``.
        period_errors
            The period prior is uniform over this many published standard errors either
            side of the period (at least 1e-4 of the period).

        Returns
        -------
        tuple
            ``(orbit, names)``: the :class:`~albireo.Orbit` and the component names in
            its order, the more massive component (smaller K) first.

        Notes
        -----
        The eccentricity is held at 0 for a circular solution and is otherwise uniform
        over ``[0, min(0.95, max(e + 0.1, e + 5 sigma_e))]``, started at ``e``. 0.95 is
        the largest eccentricity the :class:`~albireo.Disentangler` accepts
        (``ecc_max``); a published ``e`` above it cannot be reproduced, and a warning
        says so.
        """
        import warnings

        from albireo.facade import Orbit
        from albireo.specs import Between, Fixed

        elements = _elements(self.sb2_orbit if source is None else source, self.source_id)
        if not 0.0 < float(k_range) < 1.0:
            raise ValueError("k_range must lie in (0, 1)")
        period, sigma = elements["period"], elements["period_error"]
        width = max(float(period_errors) * sigma if math.isfinite(sigma) else 0.0, 1e-4 * period)
        k = np.asarray(elements["k"], dtype=float)
        lo, hi = k * (1.0 - k_range), k * (1.0 + k_range)
        ecc = elements["ecc"]
        if elements["circular"]:
            ecc_spec, omega = Fixed(0.0), None
        else:
            sigma_e = elements["ecc_error"]
            upper = min(
                _ECC_LIMIT,
                max(ecc + 0.1, ecc + 5.0 * sigma_e if math.isfinite(sigma_e) else 0.0),
            )
            if ecc > _ECC_LIMIT:
                warnings.warn(
                    f"Gaia DR4 {self.source_id}: the orbit's eccentricity {ecc:.3f} lies "
                    f"above {_ECC_LIMIT}, the largest the Disentangler accepts (ecc_max); "
                    f"the declared range [0, {upper}] cannot contain it, and the fitted "
                    "orbit will differ from the published one",
                    stacklevel=2,
                )
            ecc_spec = Between(0.0, upper, start_at=min(max(ecc, 1e-3), 0.95 * upper))
            omega = float(elements["omega"])
        if isinstance(t_conj, str) and t_conj == "gaia":
            centre = float(elements["t_conj"])
            half = _conjunction_window(elements) * period
            t_conj = Between(centre - half, centre + half, start_at=centre)
        orbit = Orbit(
            period=Between(period - width, period + width, start_at=period),
            k=Between(lo.tolist(), hi.tolist(), start_at=k.tolist()),
            t_conj=t_conj,
            ecc=ecc_spec,
            omega=omega,
        )
        return orbit, elements["names"]

    def light_fractions(self, source=None) -> dict[str, float] | None:
        """Light fractions from the published ``g_luminosity_ratio``, or ``None``.

        ``g_luminosity_ratio`` (published only by ``EclipsingSpectroSB2`` solutions, in
        0.005-0.997) is the fainter component's G-band luminosity over the brighter one's.
        The brighter fraction ``1 / (1 + ratio)`` is given to the component with the
        smaller semi-amplitude, the more massive one. For most solutions that is the
        published primary. ESA lists 686 ``EclipsingSpectroSBx`` solutions whose
        components must be exchanged (Gaia DR4 known issues). All 104 of them among the
        ``EclipsingSpectroSB2`` rows have ``K1 > K2``, and this rule assigns them without
        the list; ten rows not on the list also have ``K1 > K2``, and for them the rule
        gives the brighter fraction to the published secondary. The G band (330-1050 nm)
        is not the RVS band (846-870 nm), so for components of different temperature these
        fractions are an approximation, and they are reported as an assumption of the
        analysis.

        ``source`` is an :class:`NSSOrbit` or ``None`` for :attr:`sb2_orbit`. An orbit
        fitted to velocities (:meth:`rv_orbit`) carries no luminosity ratio, and for it the
        fractions are those of :attr:`sb2_orbit`.
        """
        if source is not None and not isinstance(source, NSSOrbit):
            source = None
        orbit = self.sb2_orbit if source is None else source
        if orbit is None:
            return None
        ratio = getattr(orbit, "g_luminosity_ratio", math.nan)
        if ratio is None or not (math.isfinite(ratio) and ratio > 0.0):
            return None
        bright, faint = 1.0 / (1.0 + ratio), ratio / (1.0 + ratio)
        if orbit.semi_amplitude_primary > orbit.semi_amplitude_secondary:
            return {"primary": faint, "secondary": bright}
        return {"primary": bright, "secondary": faint}

    def disentangler(
        self,
        *,
        light: Mapping[str, float] | Sequence[float] | None = None,
        source=None,
        t_conj: Any = "gaia",
        k_range: float = 0.3,
        noise_correlation: Any = "default",
        smoothness: Mapping[str, Any] | None = None,
        lsf_sigma_kms: float | None = None,
        contaminated: bool = False,
        min_ccds: int = 1,
        error_scale: float | None = None,
        transits: Sequence[int] | None = None,
        region: tuple[float, float] | None = None,
        mask: Sequence[tuple[float, float]] = (),
    ):
        """A :class:`~albireo.Disentangler` for the source's epoch spectra and orbit.

        The dataset is :meth:`dataset`; the orbit is :meth:`orbit_declaration` of
        ``source`` (default the NSS double-lined solution); the two :class:`~albireo.Star`
        components are named ``"primary"`` and ``"secondary"`` as in the archive and are
        declared in decreasing mass, the order albireo requires; and the line-spread
        function is Gaussian with :func:`default_lsf_sigma_kms`.

        Parameters
        ----------
        light
            The light fractions in the RVS band, by component name or as
            ``(primary, secondary)``; they must sum to 1. Default: from the published
            ``g_luminosity_ratio`` (:meth:`light_fractions`). The light fractions are an
            assumption the spectra cannot check, and a source without a published ratio
            requires them.
        source
            The orbit to declare from (:meth:`orbit_declaration`).
        t_conj, k_range
            As in :meth:`orbit_declaration`.
        noise_correlation
            The lag-one correlation of the noise of neighbouring samples; ``"default"``
            declares :data:`NOISE_CORRELATION` (an AR(1) noise model), ``None`` the
            diagonal model, and anything else is passed on
            (:class:`~albireo.Disentangler`).
        smoothness
            Per component name, a :class:`~albireo.Smoothness` start.
        error_scale
            As in :meth:`dataset`, except that the default is 1 with the diagonal model
            (``noise_correlation`` ``None``, 0, a held 0, or a table whose ``"RVS"``
            entry is 0): see :data:`ERROR_SCALE`.
        lsf_sigma_kms, contaminated, min_ccds, transits, region, mask
            As in :meth:`dataset`.

        Raises
        ------
        ValueError
            If the source has no double-lined orbit and ``source`` is not given, or if the
            light fractions are neither given nor published.
        """
        from albireo.facade import LSF, Disentangler, Smoothness, Star

        orbit, names = self.orbit_declaration(source, t_conj=t_conj, k_range=k_range)
        fractions = _light_by_name(light, self.light_fractions(source), self.source_id)
        smoothness = dict(smoothness or {})
        unknown = sorted(set(smoothness) - {"primary", "secondary"})
        if unknown:
            raise ValueError(f"smoothness names unknown components {unknown}")
        stars = [
            Star(name, light=fractions[name], smoothness=smoothness.get(name, Smoothness()))
            for name in names
        ]
        if isinstance(noise_correlation, str) and noise_correlation == "default":
            noise_correlation = NOISE_CORRELATION
        if error_scale is None and _is_diagonal(noise_correlation):
            # A diagonal model keeps the published errors (ERROR_SCALE).
            error_scale = 1.0
        dataset = self.dataset(
            contaminated=contaminated,
            min_ccds=min_ccds,
            error_scale=error_scale,
            lsf_sigma_kms=lsf_sigma_kms,
            transits=transits,
            region=region,
            mask=mask,
        )
        sigma = default_lsf_sigma_kms() if lsf_sigma_kms is None else float(lsf_sigma_kms)
        return Disentangler(
            dataset,
            components=stars,
            orbit=orbit,
            lsf={INSTRUMENT: LSF(sigma)},
            noise_correlation=noise_correlation,
        )

    def config_entry(self, *, period_errors: float = 10.0, k_range: float = 0.3) -> str:
        """A ``[[stars]]`` entry of ``albireo.toml`` for this source, with what is known.

        The orbit is the NSS double-lined solution's where there is one: a period range of
        ``period_errors`` published errors either side, an eccentricity range and a
        semi-amplitude range per component of ``K (1 -+ k_range)``, components in
        decreasing mass. A double-lined source without one gets the orbit of
        :meth:`rv_orbit` (Gaia's own velocities, the period searched); any other source
        ``period = "search"``. The light fractions come from ``g_luminosity_ratio`` where
        it is published; otherwise the entry carries equal fractions marked as a
        placeholder. The lines are commented where a value is a guess.

        The entry declares the whole RVS grid as its ``region``, which overrides a region
        of ``[analysis]`` meant for other spectra, and an ``ecc_max`` where the declared
        eccentricity range reaches above the pipeline's default of 0.5. An orbit fitted to
        Gaia's velocities is declared only where it is plausible: a reduced chi-square of at
        most 20, and ``K1 + K2`` at most 1.5 times the largest separation of the two
        velocities measured. Otherwise the entry asks for a search.
        """
        import warnings

        from albireo.specs import Fixed

        lo, hi = float(RVS_DR4_EPOCH.wave[0]), float(RVS_DR4_EPOCH.wave[-1])
        lines = [
            "[[stars]]",
            f'name = "Gaia DR4 {self.source_id}"',
            f"gaia_dr4 = {self.source_id}",
            _commented(f"region = [{lo:.1f}, {hi:.1f}]", "the RVS grid, vacuum Angstrom"),
        ]
        orbit = self.sb2_orbit
        source = orbit
        note = None
        refused = None
        if source is None and self.double is not None and len(self.double) >= 6:
            try:
                source = self.rv_orbit()
                note = "fitted to Gaia's own double-lined velocities (rv_orbit)"
            except ValueError:
                source = None
            if source is not None:
                refused = _implausible(source, self.velocity_table())
                if refused:
                    source = None
        names = ("primary", "secondary")
        k_lines: dict[str, str] = {}
        if source is None:
            why = (
                f"the orbit fitted to Gaia's velocities is implausible ({refused})"
                if refused
                else "no double-lined orbit"
            )
            lines.append(_commented('period = "search"', f"{why}; the search needs [labels]"))
        else:
            above = float(_elements(source, self.source_id)["ecc"]) > _ECC_LIMIT
            with warnings.catch_warnings():
                # The entry states an eccentricity above the limit in its comment.
                warnings.filterwarnings("ignore", message=".*the largest the Disentangler")
                declared, names = self.orbit_declaration(
                    source, k_range=k_range, period_errors=period_errors
                )
            elements = _elements(source, self.source_id)
            error = (
                f" +- {orbit.period_error:.2g} d"
                if orbit is not None and math.isfinite(orbit.period_error)
                else " d (no period error published; range 1e-4 P)"
            )
            what = (
                f"NSS {orbit.solution_type}/{orbit.subtype}: {orbit.period:.7g}{error}"
                if note is None
                else note
            )
            period = declared.period
            lines.append(_commented(f"period = [{period.lo:.8g}, {period.hi:.8g}]", what))
            ecc = declared.ecc
            if isinstance(ecc, Fixed):
                lines.append(_commented("ecc = 0.0", "circular solution"))
            else:
                bound = f"{ecc.hi:.3g}"
                comment = f"e = {elements['ecc']:.3g}"
                if above:
                    comment += f": above {_ECC_LIMIT}, which the range cannot contain"
                lines.append(_commented(f"ecc = [0.0, {bound}]", comment))
                if float(bound) > _PIPELINE_ECC_MAX:
                    lines.append(
                        _commented(
                            f"ecc_max = {bound}",
                            f"the range above reaches past the default {_PIPELINE_ECC_MAX}",
                        )
                    )
            # The conjunction keeps the published identification of the two stars, which
            # the phase scan does not guarantee (orbit_declaration).
            t_conj = declared.t_conj
            half = _conjunction_window(elements)
            lines.append(
                _commented(
                    f"t_conj = [{t_conj.lo:.5f}, {t_conj.hi:.5f}]",
                    f"BJD TDB, the solution's conjunction +- {half:.2g} P: keeps which star "
                    "is which",
                )
            )
            k = declared.k
            for j, name in enumerate(names):
                k_lines[name] = _commented(
                    f"k = [{k.lo[j]:.4g}, {k.hi[j]:.4g}]", f"K = {elements['k'][j]:.2f} km/s"
                )
        if NOISE_CORRELATION is not None:
            lines.append(
                _commented(
                    f"noise_correlation = {NOISE_CORRELATION:g}", "the resampling onto the grid"
                )
            )
        fractions = self.light_fractions(orbit) if orbit is not None else None
        for name in names:
            lines += ["", "[[stars.components]]", f'name = "{name}"']
            first = name == names[0]
            if fractions is None:
                comment = (
                    "PLACEHOLDER, not a measurement: no luminosity ratio is published; "
                    'or light = "measure" with a [labels] library'
                )
                lines.append(_commented("light = 0.5", comment if first else None))
            else:
                comment = "from g_luminosity_ratio (G band): an assumption, quote it"
                lines.append(
                    _commented(f"light = {fractions[name]:.4f}", comment if first else None)
                )
            if name in k_lines:
                lines.append(k_lines[name])
        return "\n".join(lines)

    def summary(self) -> str:
        """A few lines: the flags, the products found, and the double-lined solutions."""
        info = self.info
        lines = [f"Gaia DR4 {self.source_id}"]
        grvs = info.get("external_apparent_grvs")
        lines.append(
            f"  has_epoch_rvs = {self.has_epoch_rvs}, rv_assumed_sb2 = {self.rv_assumed_sb2}, "
            f"fraction_double_lined = {info.get('fraction_double_lined')}, "
            f"external_apparent_grvs = {grvs}"
        )
        if self.spectra is None:
            lines.append("  no epoch spectra")
        else:
            reasons = self.spectra.reasons()
            kept = sum(1 for r in reasons if not r)
            methods = {
                int(m): int(n)
                for m, n in zip(
                    *np.unique(self.spectra.normalisation_method, return_counts=True), strict=True
                )
            }
            lines.append(
                f"  {self.spectra.n_transits} epoch spectra, {kept} kept by default; "
                f"normalisation_method counts {methods}, "
                f"{int(self.spectra.is_contaminated.sum())} contaminated"
            )
        if self.double is None:
            if self.double_requested:
                lines.append("  no double-lined transits in the archive")
            elif _may_be_double(self.info):
                lines.append("  double-lined transit velocities not retrieved")
            else:
                lines.append("  no double-lined transits detected by the RVS pipeline")
        else:
            order = "not ordered"
            if self.double.ordered:
                order = "ordered by the NSS orbit"
                if self.double.n_unordered:
                    order += f" ({self.double.n_unordered} without an order, left out)"
            lines.append(f"  {len(self.double)} double-lined transits, components {order}")
        if not self.orbits:
            lines.append("  no nss_two_body_orbit solution")
        for orbit in self.orbits:
            lines.append(f"  {orbit.describe()}")
        return "\n".join(lines)


def _commented(text: str, comment: str | None, column: int = 32) -> str:
    """A TOML line with its comment aligned at ``column``."""
    if not comment:
        return text
    return f"{text:<{column}} # {comment}"


_ECC_LIMIT = 0.95
"""The largest eccentricity a :class:`~albireo.Disentangler` accepts (its ``ecc_max``)."""

_CONJUNCTION_WINDOW = 0.05
"""Half-width in phase of the conjunction declared with ``t_conj="gaia"``, at most."""


def _conjunction_window(elements: Mapping[str, Any]) -> float:
    """Half-width in phase of the declared conjunction: it excludes the other conjunction."""
    return min(_CONJUNCTION_WINDOW, 0.5 * float(elements["conjunction_separation"]))


_PIPELINE_ECC_MAX = 0.5
"""The pipeline's default ``ecc_max`` (:class:`albireo.pipeline.Analysis`)."""

_IMPLAUSIBLE_CHI2 = 20.0
_IMPLAUSIBLE_SEPARATION = 1.5


def _implausible(orbit, table) -> str | None:
    """Why an orbit fitted to Gaia's velocities is not to be declared, or ``None``.

    A reduced chi-square above :data:`_IMPLAUSIBLE_CHI2`, or ``K1 + K2`` above
    :data:`_IMPLAUSIBLE_SEPARATION` times the largest separation of the two velocities
    measured at one transit. Fitted to a few wrong velocities at a wrong period, the
    Keplerian reaches semi-amplitudes and eccentricities that no transit shows.
    """
    reduced = _reduced_chi2(orbit)
    if not reduced <= _IMPLAUSIBLE_CHI2:
        return f"reduced chi-square {reduced:.3g}"
    velocity = np.asarray(table.velocity, dtype=float)
    separation = np.abs(velocity[0] - velocity[1])
    separation = separation[np.isfinite(separation)]
    total = float(np.sum(orbit.k[:2]))
    if separation.size and total > _IMPLAUSIBLE_SEPARATION * float(separation.max()):
        return (
            f"K1 + K2 = {total:.1f} km/s against a largest separation of "
            f"{float(separation.max()):.1f} km/s"
        )
    return None


_CANDIDATE_PERIOD_WINDOW = 1.0
"""The window of :func:`albireo.rvorbit.assign_components` about each candidate period of
:meth:`GaiaDR4Source.rv_orbit`, in units of 1/T: the pipeline's value (D68)."""

_CLIP_SIGMA = 5.0
""":meth:`GaiaDR4Source.rv_orbit` leaves out an epoch whose normalised residual exceeds
this many times the larger of 1 and the residuals' robust scatter."""


def _is_diagonal(noise_correlation) -> bool:
    """Whether a ``noise_correlation`` declaration leaves the RVS samples uncorrelated.

    ``None``, 0, a held 0 (:class:`~albireo.Fixed`), or a table per instrument whose
    :data:`INSTRUMENT` entry is 0. A table without the entry counts as diagonal
    because the pipeline reads a missing instrument as 0; the ``Disentangler`` requires an
    entry for every instrument of its dataset. A fitted correlation (a prior, or the
    pipeline's ``"fit"``) is not diagonal.
    """
    from albireo.specs import Spec

    declared = noise_correlation
    if isinstance(declared, Mapping):
        declared = declared.get(INSTRUMENT)
    if isinstance(declared, Spec):
        if declared.distribution() is not None:
            return False
        try:
            return bool(np.all(np.asarray(declared.start(), dtype=float) == 0.0))
        except (TypeError, ValueError):
            return False
    if declared is None:
        return True
    if isinstance(declared, str):
        return False
    try:
        return float(declared) == 0.0
    except (TypeError, ValueError):
        return False


def _reduced_chi2(orbit) -> float:
    return float(orbit.chi2) / max(int(orbit.n_points) - int(orbit.n_parameters), 1)


def _outlying_epochs(orbit, table) -> np.ndarray:
    """Per epoch of ``table``, whether a velocity lies far off ``orbit`` (:data:`_CLIP_SIGMA`)."""
    z = np.asarray(orbit.residuals, dtype=float) / np.asarray(table.sigma, dtype=float)
    finite = np.isfinite(z)
    if int(finite.sum()) < 4:
        return np.zeros(z.shape[1], dtype=bool)
    scale = 1.4826 * float(np.median(np.abs(z[finite])))
    limit = _CLIP_SIGMA * max(scale, 1.0)
    return np.any(np.where(finite, np.abs(z) > limit, False), axis=0)


def _second_conjunction(period: float, t_conj: float, h: float, g: float) -> float:
    """The conjunction of the second component (``omega + pi``) after ``t_conj``'s periastron.

    ``h, g`` are ``sqrt(e) cos(omega), sqrt(e) sin(omega)`` of the first component.
    """
    from albireo.kepler import _t_peri_from_t_conj_numpy

    ecc, omega = h * h + g * g, math.atan2(g, h)
    t_peri = _t_peri_from_t_conj_numpy(t_conj, period=period, ecc=ecc, omega=omega)
    # The mean anomaly of the second conjunction, as a fraction of the period.
    phase = -_t_peri_from_t_conj_numpy(0.0, period=1.0, ecc=ecc, omega=omega + math.pi)
    return t_peri + (phase % 1.0) * period


def _mass_ordered(orbit):
    """An RVOrbit with the smaller semi-amplitude first (omega and t_conj follow).

    The conjunction becomes the second component's and ``(secosw, sesinw)`` change sign;
    the covariance is carried through that map to first order, so that the error of the
    new ``t_conj`` is its own.
    """
    from albireo.kepler import t_conj_from_t_peri

    if orbit.k.size < 2 or not orbit.k[0] > orbit.k[1]:
        return orbit
    omega = (float(orbit.omega) + math.pi) % (2.0 * math.pi)
    t_conj = float(
        t_conj_from_t_peri(orbit.t_peri, period=orbit.period, ecc=orbit.ecc, omega=omega)
    )
    errors = dict(orbit.errors)
    for key in ("k", "gamma"):
        if key in errors and np.ndim(errors[key]) and np.size(errors[key]) >= 2:
            errors[key] = np.asarray(errors[key])[[1, 0, *range(2, np.size(errors[key]))]]
    covariance = np.asarray(orbit.covariance, dtype=float)
    names = list(orbit.parameter_names)
    if covariance.ndim == 2 and "period" in names and "t_conj" in names:
        i_p, i_t = names.index("period"), names.index("t_conj")
        jacobian = np.eye(len(names))
        if "secosw" in names:
            i_h, i_g = names.index("secosw"), names.index("sesinw")
            point = np.array([orbit.period, orbit.t_conj, 0.0, 0.0])
            point[2:] = math.sqrt(orbit.ecc) * np.array(
                [math.cos(orbit.omega), math.sin(orbit.omega)]
            )
            steps = np.array([1e-6 * orbit.period, 1e-6 * orbit.period, 1e-6, 1e-6])
            for column, index in enumerate((i_p, i_t, i_h, i_g)):
                up, down = point.copy(), point.copy()
                up[column] += steps[column]
                down[column] -= steps[column]
                difference = _second_conjunction(*up) - _second_conjunction(*down)
                # The conjunction is taken modulo the period; a step across the wrap is
                # brought back.
                difference -= round(difference / orbit.period) * orbit.period
                jacobian[i_t, index] = difference / (2.0 * steps[column])
            jacobian[i_h, i_h] = jacobian[i_g, i_g] = -1.0
        else:
            # Circular: the other conjunction is half a period later.
            jacobian[i_t, i_p] = 0.5
        undefined = ~np.isfinite(np.diag(covariance))
        finite = np.where(np.isfinite(covariance), covariance, 0.0)
        covariance = jacobian @ finite @ jacobian.T
        covariance[undefined, :] = np.nan
        covariance[:, undefined] = np.nan
        errors["t_conj"] = float(np.sqrt(max(covariance[i_t, i_t], 0.0)))
    else:
        errors["t_conj"] = math.nan
    order = [1, 0, *range(2, orbit.k.size)]
    return dataclasses.replace(
        orbit,
        names=tuple(orbit.names[i] for i in order),
        t_conj=t_conj,
        omega=omega,
        k=orbit.k[order],
        gamma=orbit.gamma[order] if np.size(orbit.gamma) == orbit.k.size else orbit.gamma,
        errors=errors,
        residuals=orbit.residuals[order],
        rms=orbit.rms[order],
        covariance=covariance,
    )


def _renamed(orbit, names: tuple[str, ...]):
    """An RVOrbit with its components renamed in order, parameter names and all."""
    mapping = dict(zip(orbit.names, names, strict=True))

    def rename(parameter: str) -> str:
        for prefix in ("k_", "gamma_"):
            if parameter.startswith(prefix) and parameter[len(prefix) :] in mapping:
                return prefix + mapping[parameter[len(prefix) :]]
        return parameter

    return dataclasses.replace(
        orbit,
        names=tuple(names),
        parameter_names=tuple(rename(p) for p in orbit.parameter_names),
        held=tuple(mapping.get(h, h) for h in orbit.held),
    )


def _elements(source, source_id: int) -> dict[str, Any]:
    """Period, conjunction, shape and semi-amplitudes of an orbit, the smaller K first."""
    from albireo.rvorbit import RVOrbit

    if source is None:
        raise ValueError(
            f"Gaia DR4 {source_id} has no double-lined orbital solution in "
            "nss_two_body_orbit; fit one to Gaia's own double-lined velocities with "
            "rv_orbit() and pass it as source="
        )
    if isinstance(source, NSSOrbit):
        if not source.double_lined:
            raise ValueError(
                f"the {source.solution_type} solution of Gaia DR4 {source_id} is not "
                "double-lined; it has no secondary semi-amplitude"
            )
        k = [source.semi_amplitude_primary, source.semi_amplitude_secondary]
        names = ["primary", "secondary"]
        omega = source.omega
        # A circular eclipsing solution publishes e = 0 and omega = 0 without errors.
        circular = (
            not math.isfinite(source.eccentricity)
            or source.subtype.lower() == "circular"
            or (
                source.eccentricity == 0.0
                and not math.isfinite(source.errors.get("eccentricity", math.nan))
            )
        )
        out = {
            "period": float(source.period),
            "period_error": float(source.period_error),
            "t_conj": source.t_conj_bjd,
            "t_peri": source.t_peri_bjd,
            "ecc": source.ecc,
            "ecc_error": float(source.errors.get("eccentricity", math.nan)),
            "circular": circular,
        }
    elif isinstance(source, RVOrbit):
        if source.k.size != 2:
            raise ValueError("the velocity orbit must have two components")
        if set(source.names) != {"primary", "secondary"}:
            raise ValueError(
                "the velocity orbit's components must be named 'primary' and 'secondary', "
                f"as rv_orbit() names them; got {list(source.names)}"
            )
        k = [float(source.k[0]), float(source.k[1])]
        names = list(source.names)
        omega = float(source.omega)
        out = {
            "period": float(source.period),
            "period_error": float(source.errors.get("period", math.nan)),
            "t_conj": float(source.t_conj),
            "t_peri": float(source.t_peri),
            "ecc": float(source.ecc),
            "ecc_error": float(source.errors.get("ecc", math.nan)),
            "circular": "secosw" not in source.parameter_names and float(source.ecc) == 0.0,
        }
    else:
        raise TypeError(f"source must be an NSSOrbit or an RVOrbit, not {type(source).__name__}")
    if not all(math.isfinite(v) and v > 0.0 for v in k):
        raise ValueError(f"the orbit's semi-amplitudes are not both positive: {k}")
    if k[0] > k[1]:
        # albireo declares the more massive component (the smaller K) first; the
        # conjunction of the other component is half a period away only on a circular orbit.
        from albireo.kepler import t_conj_from_t_peri

        k, names = [k[1], k[0]], [names[1], names[0]]
        omega = (omega + math.pi) % (2.0 * math.pi)
        out["t_conj"] = float(
            t_conj_from_t_peri(out["t_peri"], period=out["period"], ecc=out["ecc"], omega=omega)
        )
    out.update(k=k, names=tuple(names), omega=omega)
    # The distance in phase from the declared component's conjunction to the other's: 0.5
    # on a circular orbit and at omega = +-pi/2, less at any other omega on an eccentric
    # one (0.019 at e = 0.9 and omega = 0 or pi).
    if out["circular"]:
        out["conjunction_separation"] = 0.5
    else:
        from albireo.kepler import t_conj_from_t_peri

        other = float(
            t_conj_from_t_peri(
                out["t_peri"], period=out["period"], ecc=out["ecc"], omega=omega + math.pi
            )
        )
        phase = ((other - out["t_conj"]) / out["period"]) % 1.0
        out["conjunction_separation"] = min(phase, 1.0 - phase)
    return out


def _light_by_name(light, published, source_id: int) -> dict[str, float]:
    if light is None:
        if published is None:
            raise ValueError(
                f"Gaia DR4 {source_id}: declare the light fractions, light=(primary, "
                "secondary). The orbital solution publishes no g_luminosity_ratio, and the "
                "fractions are an assumption the spectra cannot check: every recovered line "
                "depth scales as 1 / light."
            )
        return dict(published)
    if isinstance(light, Mapping):
        fractions = {str(k): float(v) for k, v in light.items()}
    else:
        values = [float(v) for v in light]
        if len(values) != 2:
            raise ValueError("light takes two fractions, (primary, secondary)")
        fractions = dict(zip(("primary", "secondary"), values, strict=True))
    if set(fractions) != {"primary", "secondary"}:
        raise ValueError(f"light must name 'primary' and 'secondary'; got {sorted(fractions)}")
    return fractions


def fetch_gaia_dr4(
    source_id,
    *,
    double: bool = True,
    cache: bool = True,
    timeout: float = 900.0,
) -> GaiaDR4Source:
    """Retrieve everything an analysis of one Gaia DR4 source's epoch spectra uses.

    Two TAP queries (the flags and the orbital solutions) and one or two DataLink requests
    (the epoch spectra, and with ``double`` the double-lined velocities). Every result is
    cached (:func:`datalink_tables`), so a second call reads the disk only.

    Parameters
    ----------
    source_id
        The Gaia DR4 ``source_id``: an integer, or a string with an optional
        ``"Gaia DR4 "`` prefix.
    double
        Also retrieve ``rvs_epoch_parameters_double``, for a source with
        ``rv_assumed_sb2`` or a positive ``fraction_double_lined`` (the table has rows
        for sources of both kinds).
    cache
        Read and write the cache.
    timeout
        Seconds per request.

    Returns
    -------
    GaiaDR4Source

    Raises
    ------
    ValueError
        If the source is not in Gaia DR4.

    Examples
    --------
    >>> import albireo as ab  # doctest: +SKIP
    >>> star = ab.fetch_gaia_dr4(1605384768664712320)  # doctest: +SKIP
    >>> print(star.summary())  # doctest: +SKIP
    >>> dataset = star.dataset()  # doctest: +SKIP
    """
    (sid,) = _source_ids(source_id)
    record = _catalogue([sid], cache=cache, timeout=timeout)[sid]
    info = dict(record["source"])
    ref_epoch = info.get("ref_epoch")
    orbits = tuple(NSSOrbit.from_row(row, ref_epoch) for row in record["orbits"])
    spectra = None
    if info.get("has_epoch_rvs"):
        text = datalink_tables([sid], EPOCH_SPECTRUM, cache=cache, timeout=timeout)[sid]
        if text:
            spectra = read_epoch_spectra(text.encode("utf-8")).get(sid)
    velocities = None
    requested = bool(double) and _may_be_double(info)
    if requested:
        text = datalink_tables([sid], EPOCH_PARAMETERS_DOUBLE, cache=cache, timeout=timeout)[sid]
        if text:
            velocities = read_double_lined_velocities(text.encode("utf-8")).get(sid)
    return GaiaDR4Source(
        source_id=sid,
        info=info,
        orbits=orbits,
        spectra=spectra,
        double=velocities,
        double_requested=requested,
    )


def _may_be_double(info: Mapping[str, Any]) -> bool:
    """Whether ``rvs_epoch_parameters_double`` can have rows for a source."""
    fraction = info.get("fraction_double_lined")
    try:
        fraction = float(fraction) if fraction is not None else 0.0
    except (TypeError, ValueError):
        fraction = 0.0
    return bool(info.get("rv_assumed_sb2")) or fraction > 0.0


def prefetch(source_ids, *, double: bool = True, timeout: float = 900.0) -> None:
    """Retrieve several sources into the cache with as few requests as the archive allows.

    One TAP query per kind (the flags and the orbital solutions) for all the sources, and
    one DataLink request per product for each batch of :data:`MAX_SOURCES_PER_CALL`, so
    that :func:`fetch_gaia_dr4` then reads the cache. Calling :func:`fetch_gaia_dr4` for
    each source instead makes two TAP queries and one or two DataLink requests per source,
    and the archive answered each DataLink request after a wait of two to three minutes in
    the week after the release. A source the archive does not know is skipped, to be
    reported by :func:`fetch_gaia_dr4` itself.

    Parameters
    ----------
    source_ids
        Gaia DR4 ``source_id`` values, as for :func:`fetch_gaia_dr4`.
    double, timeout
        As in :func:`fetch_gaia_dr4`.

    Examples
    --------
    >>> ids = [1605384768664712320, 1348044175263408384]  # doctest: +SKIP
    >>> ab.gaia_dr4.prefetch(ids)  # doctest: +SKIP
    >>> stars = [ab.fetch_gaia_dr4(sid) for sid in ids]  # doctest: +SKIP
    """
    ids = _source_ids(source_ids)
    records = _catalogue(ids, cache=True, timeout=timeout, skip_unknown=True)
    known = [(sid, dict(record["source"])) for sid, record in records.items()]
    spectra = [sid for sid, info in known if info.get("has_epoch_rvs")]
    if spectra:
        datalink_tables(spectra, EPOCH_SPECTRUM, timeout=timeout)
    doubles = [sid for sid, info in known if double and _may_be_double(info)]
    if doubles:
        datalink_tables(doubles, EPOCH_PARAMETERS_DOUBLE, timeout=timeout)
