"""Per-epoch chi-square curves of one template against velocity.

**Experimental.** The names, the fields of :class:`VelocityCurves` and the file layout may
change.

A velocity measured at one epoch reduces the spectrum to a minimum and a curvature. Where
the signal of an epoch is weak, as in a Gaia RVS transit of a faint star, the minimum is
poorly defined and the curve can have more than one, and an orbit is better fitted to the
sum of the curves at the velocities it predicts than to a table of minima. This module
evaluates the curves and writes them in a form that other codes read.

For every epoch and every velocity of one shared axis, :func:`velocity_curves` returns the
chi-square of the fit that :func:`albireo.todcor` makes with one template
(``docs/math.md`` §10.1). The template is convolved with the epoch's line-spread function,
shifted, and projected onto the epoch's own pixels. Its amplitude is held at the
template's own depth or solved at every trial, and an additive Chebyshev polynomial of the
declared order is profiled at every trial. The chi-square is evaluated exactly at each
velocity of the axis through the linear shift operator of the forward model (§10.3), not
at the integer shifts of the template grid, so that every epoch has the same axis in
either frame. The data are not resampled, the weighted pixels are the same at every
trial, and an axis that would shift the template off its grid is refused rather than
filled with continuum.

A curve is ``-2 ln L`` up to a constant per epoch only where the inverse variances
describe the noise and the noise is uncorrelated between pixels. The constant is the same
at every velocity of an epoch, so differences along the axis are what an orbit fit uses.
For Gaia DR4 epoch spectra the archive's interpolation both correlates neighbouring
samples and overstates their variance, and in a diagonal model the two nearly cancel with
the published errors (:data:`albireo.gaia_dr4.ERROR_SCALE`), which
:meth:`albireo.gaia_dr4.GaiaDR4Source.velocity_curves` therefore keeps. The reduced
chi-square at each epoch's minimum is recorded as a check on the weights.

:meth:`VelocityCurves.write` writes a long table, one row per epoch and velocity, with a
JSON description beside it, and :func:`read_velocity_curves` reads both back. The table
has the columns that nssvet reads as RV likelihood curves (ADR 0012).
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from albireo.data import Dataset
from albireo.grids import _in_epoch_blocks, log_doppler_shift
from albireo.todcor import (
    _EPS,
    _SHIFT_CHUNK,
    Template,
    _chebyshev_basis,
    _convolved_templates,
    _line_width_px,
    _lsf_key,
    _pad_grid,
    _prepare_epoch,
    _project_shifted,
    _round_up,
)

__all__ = ["VelocityCurves", "read_velocity_curves", "velocity_curves"]

FORMAT = "albireo velocity curves"
FORMAT_VERSION = 1

# An epoch needs this many weighted pixels beyond its parameters for a curve, as in
# albireo.todcor (at least 8 in all).
_MIN_PIXELS = 8


@partial(jax.jit, static_argnames=("chunk",))
def _curve_terms(t, rows, cols, vals, z, w, deltas, basis, chunk: int):
    """The inner products a one-template curve needs at the integer shifts ``deltas``.

    Returns the projection ``b`` of the data on the shifted template, the Gram diagonal
    ``G[s, s]`` and its first off-diagonal ``G[s, s + 1]``, the template-nuisance cross
    terms, and the nuisance and data scalars. A curve at fractional shifts needs no other
    entry of the Gram matrix (:meth:`albireo.todcor._Terms.at`), so the ``S x S`` matrix of
    :func:`albireo.todcor._epoch_terms` is never formed, and the memory per chunk of shifts
    is two ``n_pixels x chunk`` blocks.
    """
    n_out = z.shape[0]
    wz = w * z

    def one(d):
        a0 = _project_shifted(t, d, rows, cols, vals, n_out)
        a1 = _project_shifted(t, d + 1, rows, cols, vals, n_out)
        wa0 = a0 * w[:, None]
        return a0.T @ wz, jnp.sum(a0 * wa0, axis=0), jnp.sum(wa0 * a1, axis=0), basis.T @ wa0

    b, diag, off, pwa = jax.lax.map(one, deltas.reshape(-1, chunk))
    m = basis.shape[1]
    pwa = jnp.transpose(pwa, (1, 0, 2)).reshape(m, -1)
    pwp = basis.T @ (w[:, None] * basis)
    return b.reshape(-1), diag.reshape(-1), off.reshape(-1), pwa, pwp, basis.T @ wz, wz @ z


def _curve(terms, pos: np.ndarray, free: bool):
    """Chi-square, and the amplitude when it is solved, at fractional positions ``pos``.

    The template shifted by ``n + f`` is ``(1 - f)`` times the template shifted by ``n``
    plus ``f`` times the template shifted by ``n + 1``, so every inner product at ``pos``
    is a bilinear combination of the integer-shift ones.
    """
    b, diag, off, pwa, pwp, pwz, zwz = terms
    n = np.clip(np.floor(pos).astype(int), 0, b.size - 2)
    f = pos - n
    u0, u1 = 1.0 - f, f
    bf = u0 * b[n] + u1 * b[n + 1]
    qf = u0**2 * diag[n] + 2.0 * u0 * u1 * off[n] + u1**2 * diag[n + 1]
    pa = u0 * pwa[:, n] + u1 * pwa[:, n + 1]  # (m, n_velocity)
    m = pwp.shape[0]
    if free:
        if m:
            inv_pwz = np.linalg.solve(pwp, pwz)
            null = zwz - pwz @ inv_pwz
            lin = bf - pa.T @ inv_pwz
            quad = qf - np.sum(pa * np.linalg.solve(pwp, pa), axis=0)
        else:
            null, lin, quad = zwz, bf, qf
        amplitude = lin / np.maximum(quad, _EPS)
        return null - lin * amplitude, amplitude
    chi2 = zwz - 2.0 * bf + qf
    if m:
        resid = pwz[:, None] - pa
        chi2 = chi2 - np.sum(resid * np.linalg.solve(pwp, resid), axis=0)
    return chi2, None


def _null_chi2(terms) -> float:
    """Chi-square of the nuisance alone, without the template."""
    _, _, _, _, pwp, pwz, zwz = terms
    if pwp.shape[0] == 0:
        return float(zwz)
    return float(zwz - pwz @ np.linalg.solve(pwp, pwz))


def _epoch_ids(epoch_id, n: int) -> tuple[str, ...]:
    """Epoch labels as strings: a 64-bit identifier keeps every digit through JSON."""
    if epoch_id is None:
        return tuple(str(j) for j in range(n))
    ids = tuple(str(int(x)) if isinstance(x, (int, np.integer)) else str(x) for x in list(epoch_id))
    if len(ids) != n:
        raise ValueError(f"epoch_id has {len(ids)} entries for {n} epochs")
    if len(set(ids)) != n:
        raise ValueError("epoch_id must label every epoch differently")
    return ids


def _check_axis(velocity) -> np.ndarray:
    v = np.asarray(velocity, dtype=np.float64)
    if v.ndim != 1 or v.size < 3:
        raise ValueError("velocity must be a one-dimensional axis of at least 3 values")
    if not np.all(np.isfinite(v)) or np.any(np.diff(v) <= 0.0):
        raise ValueError("velocity must be finite and strictly increasing")
    return v


def _jsonable(value):
    """``value`` with NumPy scalars and arrays as Python ones; anything else as its ``str``."""
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


@dataclass(frozen=True, eq=False)
class VelocityCurves:
    """Chi-square of one template against velocity at every epoch (:func:`velocity_curves`).

    Attributes
    ----------
    velocity
        ``(m,)`` the axis, in km/s: barycentric, with the template's zero point composed in
        where it is known (``template_info["absolute"]``) and differential otherwise, as
        in :class:`albireo.todcor.VelocityTable`.
    chi2
        ``(n, m)`` chi-square of each epoch at each velocity; a row of ``nan`` for an epoch
        without a curve (:attr:`status`).
    bjd
        ``(n,)`` epoch times as the dataset gives them (``metadata["time_scale"]`` names
        the scale where the caller declared it).
    epoch_id
        ``(n,)`` epoch labels, as strings.
    instrument
        Each epoch's instrument.
    n_pixels
        Weighted pixels of each epoch, the same at every velocity.
    dof
        ``n_pixels`` less the parameters of a fit with the velocity free (velocity,
        nuisance coefficients, and the amplitude where it is solved).
    chi2_null
        Chi-square of each epoch with the nuisance polynomial alone.
    status
        ``""`` for an epoch with a curve, otherwise the reason it has none.
    flag
        ``(n,)`` booleans supplied by the caller (for example deblended Gaia transits), or
        None.
    amplitude
        ``(n, m)`` the solved template amplitude with ``scale="free"``, None with the
        amplitude held. A negative amplitude fits the template as emission.
    excluded
        ``{epoch_id: reason}`` for epochs the caller left out before the curves were
        computed, so that every exposure is accounted for.
    id_name
        Name of the identifier column of the written table (``"transit_id"`` for Gaia).
    template
        Name of the template.
    template_info, settings, metadata
        The template's broadening and zero point, the settings of the fit, and the
        caller's description of the data (source, time scale), written beside the table.
    """

    velocity: np.ndarray
    chi2: np.ndarray
    bjd: np.ndarray
    epoch_id: tuple[str, ...]
    instrument: tuple[str, ...]
    n_pixels: np.ndarray
    dof: np.ndarray
    chi2_null: np.ndarray
    status: tuple[str, ...]
    flag: np.ndarray | None = None
    amplitude: np.ndarray | None = None
    excluded: dict[str, str] = field(default_factory=dict)
    id_name: str = "epoch"
    template: str = ""
    template_info: dict = field(default_factory=dict)
    settings: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        v = _check_axis(self.velocity)
        chi2 = np.atleast_2d(np.asarray(self.chi2, dtype=np.float64))
        n = chi2.shape[0]
        if chi2.shape != (n, v.size):
            raise ValueError(f"chi2 has shape {chi2.shape}, expected (n_epochs, {v.size})")
        arrays = {
            "bjd": np.asarray(self.bjd, dtype=np.float64).reshape(-1),
            "n_pixels": np.asarray(self.n_pixels, dtype=np.int64).reshape(-1),
            "dof": np.asarray(self.dof, dtype=np.int64).reshape(-1),
            "chi2_null": np.asarray(self.chi2_null, dtype=np.float64).reshape(-1),
        }
        sequences = {
            "epoch_id": tuple(str(x) for x in self.epoch_id),
            "instrument": tuple(str(x) for x in self.instrument),
            "status": tuple(str(x) for x in self.status),
        }
        for name, values in {**arrays, **sequences}.items():
            if len(values) != n:
                raise ValueError(f"{name} has {len(values)} entries for {n} epochs")
        if len(set(sequences["epoch_id"])) != n:
            raise ValueError("epoch_id must label every epoch differently")
        flag = None if self.flag is None else np.asarray(self.flag, dtype=bool).reshape(-1)
        if flag is not None and flag.size != n:
            raise ValueError(f"flag has {flag.size} entries for {n} epochs")
        amplitude = self.amplitude
        if amplitude is not None:
            amplitude = np.asarray(amplitude, dtype=np.float64)
            if amplitude.shape != chi2.shape:
                raise ValueError(f"amplitude has shape {amplitude.shape}, expected {chi2.shape}")
        excluded = {str(k): str(r) for k, r in dict(self.excluded).items()}
        overlap = sorted(set(excluded) & set(sequences["epoch_id"]))
        if overlap:
            raise ValueError(f"epochs {overlap} are both measured and excluded")
        has = np.array([s == "" for s in sequences["status"]], dtype=bool)
        if not np.all(np.isfinite(chi2[has])):
            raise ValueError("an epoch with a curve must have a finite chi-square everywhere")
        for name, value in {
            "velocity": v,
            "chi2": chi2,
            "flag": flag,
            "amplitude": amplitude,
            "excluded": excluded,
            "id_name": str(self.id_name),
            "template": str(self.template),
            **arrays,
            **sequences,
        }.items():
            object.__setattr__(self, name, value)

    # -- derived quantities --------------------------------------------------------------

    @property
    def n_epochs(self) -> int:
        return int(self.chi2.shape[0])

    @property
    def valid(self) -> np.ndarray:
        """``(n,)`` whether the epoch has a curve."""
        return np.array([s == "" for s in self.status], dtype=bool)

    @property
    def chi2_min(self) -> np.ndarray:
        """``(n,)`` minimum of each curve over the axis (``nan`` without a curve)."""
        out = np.full(self.n_epochs, np.nan)
        out[self.valid] = self.chi2[self.valid].min(axis=1)
        return out

    @property
    def delta_chi2(self) -> np.ndarray:
        """``(n, m)`` each curve less its minimum over the axis."""
        return self.chi2 - self.chi2_min[:, None]

    @property
    def reduced_chi2(self) -> np.ndarray:
        """``chi2_min / dof``: near one where the inverse variances describe the noise."""
        return self.chi2_min / np.maximum(self.dof, 1)

    @property
    def best_velocity(self) -> np.ndarray:
        """``(n,)`` the axis velocity of each curve's minimum (``nan`` without a curve)."""
        out = np.full(self.n_epochs, np.nan)
        out[self.valid] = self.velocity[np.argmin(self.chi2[self.valid], axis=1)]
        return out

    @property
    def at_edge(self) -> np.ndarray:
        """``(n,)`` whether the minimum is at the first or last velocity, so not bracketed."""
        out = np.zeros(self.n_epochs, dtype=bool)
        index = np.argmin(self.chi2[self.valid], axis=1)
        out[self.valid] = (index == 0) | (index == self.velocity.size - 1)
        return out

    @property
    def contrast(self) -> np.ndarray:
        """``(n,)`` rise of each curve from its minimum to its maximum over the axis.

        A value of order one or less means that the epoch does not constrain the velocity
        within the axis.
        """
        out = np.full(self.n_epochs, np.nan)
        rows = self.chi2[self.valid]
        out[self.valid] = rows.max(axis=1) - rows.min(axis=1)
        return out

    @property
    def uniform(self) -> bool:
        """Whether the axis is uniform to one part in 1e6 of its step."""
        step = np.diff(self.velocity)
        return bool(np.max(np.abs(step - step.mean())) <= 1e-6 * step.mean())

    # -- files ---------------------------------------------------------------------------

    def describe(self) -> dict:
        """The JSON description written beside the table (:meth:`write`)."""
        valid = self.valid
        chi2_min = self.chi2_min
        epochs = []
        for j in range(self.n_epochs):
            epochs.append(
                {
                    "id": self.epoch_id[j],
                    "bjd": float(self.bjd[j]),
                    "instrument": self.instrument[j],
                    "status": self.status[j],
                    "n_pixels": int(self.n_pixels[j]),
                    "dof": int(self.dof[j]),
                    "chi2_min": float(chi2_min[j]) if valid[j] else None,
                    "chi2_null": float(self.chi2_null[j]) if valid[j] else None,
                    "flag": None if self.flag is None else bool(self.flag[j]),
                }
            )
        columns = {
            self.id_name: "epoch identifier (a string in the description)",
            "velocity": "velocity of the trial [km/s] (velocity_frame)",
            "chi2": "chi-square at the trial less the epoch's chi2_min",
            "bjd": "time of the epoch as the dataset gives it (metadata.time_scale)",
        }
        if self.flag is not None:
            columns["flag"] = "the caller's flag for the epoch"
        if self.amplitude is not None:
            columns["amplitude"] = "template amplitude solved at the trial"
        return {
            "format": FORMAT,
            "format_version": FORMAT_VERSION,
            "albireo_version": _version(),
            "statistic": "chi2",
            "velocity_unit": "km/s",
            "velocity_frame": "barycentric"
            if self.template_info.get("absolute", False)
            else "barycentric, differential (template zero point unknown)",
            "velocity": [float(x) for x in self.velocity],
            "id_name": self.id_name,
            "columns": columns,
            "template": self.template,
            "template_info": _jsonable(self.template_info),
            "settings": _jsonable(self.settings),
            "metadata": _jsonable(self.metadata),
            "epochs": epochs,
            "excluded": dict(self.excluded),
        }

    def write(self, path) -> tuple[Path, Path]:
        """Write the curves as a long table and their description as JSON.

        The table has one row per epoch with a curve and per velocity, in the epochs'
        order: the identifier column (:attr:`id_name`), ``velocity``, ``chi2`` (the curve
        less its minimum), ``bjd``, and ``flag`` and ``amplitude`` where present. A path
        ending in ``.gz`` is compressed. The description goes to the same path with the
        ``.csv`` or ``.csv.gz`` suffix replaced by ``.json`` and records what the table
        does not: each epoch's ``chi2_min``, ``chi2_null``, pixel count and degrees of
        freedom, the epochs without a curve and the epochs left out, the template, the
        settings and the caller's metadata. Floats are written with all their digits, so
        :func:`read_velocity_curves` recovers the curves to rounding.

        For nssvet, name the table ``rvs_curves_<source_id>.csv.gz`` with ``id_name`` set
        to ``"transit_id"`` and place it in its epoch directory. nssvet reads the
        identifier, ``velocity``, ``chi2`` and ``flag`` columns and times the transits from
        its own Gaia epoch table, since the table has no ``t_mjd`` column.

        Returns
        -------
        tuple of Path
            The table and the description.
        """
        path = Path(path)
        sidecar = _sidecar(path)
        valid = self.valid
        delta = self.delta_chi2
        header = [self.id_name, "velocity", "chi2", "bjd"]
        if self.flag is not None:
            header.append("flag")
        if self.amplitude is not None:
            header.append("amplitude")
        velocity = [repr(float(v)) for v in self.velocity]
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(header)
        for j in np.flatnonzero(valid):
            bjd = repr(float(self.bjd[j]))
            flag = None if self.flag is None else ("True" if self.flag[j] else "False")
            for k in range(self.velocity.size):
                row = [self.epoch_id[j], velocity[k], repr(float(delta[j, k])), bjd]
                if flag is not None:
                    row.append(flag)
                if self.amplitude is not None:
                    row.append(repr(float(self.amplitude[j, k])))
                writer.writerow(row)
        data = buffer.getvalue().encode("utf-8")
        if path.suffix == ".gz":
            data = gzip.compress(data, mtime=0)
        path.write_bytes(data)
        sidecar.write_text(json.dumps(self.describe(), indent=1) + "\n", encoding="utf-8")
        return path, sidecar


def _version() -> str:
    from albireo import __version__

    return __version__


def _sidecar(path: Path) -> Path:
    name = path.name
    for suffix in (".csv.gz", ".csv"):
        if name.endswith(suffix):
            return path.with_name(name[: -len(suffix)] + ".json")
    return path.with_name(name + ".json")


def read_velocity_curves(path) -> VelocityCurves:
    """Read curves written by :meth:`VelocityCurves.write` (the table and its description).

    Raises
    ------
    ValueError
        If the description is of another format or version, or the table does not hold
        every velocity of the axis for every epoch the description lists with a curve.
    """
    path = Path(path)
    info = json.loads(_sidecar(path).read_text(encoding="utf-8"))
    if info.get("format") != FORMAT or info.get("format_version") != FORMAT_VERSION:
        raise ValueError(
            f"{_sidecar(path)} is not an {FORMAT!r} description of version {FORMAT_VERSION}"
        )
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    reader = csv.reader(io.StringIO(raw.decode("utf-8")))
    header = next(reader)
    col = {name: k for k, name in enumerate(header)}
    id_name = info["id_name"]
    velocity = np.asarray(info["velocity"], dtype=np.float64)
    m = velocity.size
    epochs = info["epochs"]
    position = {e["id"]: j for j, e in enumerate(epochs)}
    n = len(epochs)
    delta = np.full((n, m), np.nan)
    amplitude = np.full((n, m), np.nan) if "amplitude" in col else None
    filled = np.zeros((n, m), dtype=bool)
    step = velocity[1:] - velocity[:-1]
    for row in reader:
        j = position.get(row[col[id_name]])
        if j is None:
            raise ValueError(f"the table has epoch {row[col[id_name]]!r}, which is not described")
        v = float(row[col["velocity"]])
        k = int(np.searchsorted(velocity, v))
        k = min(max(k, 0), m - 1)
        if k > 0 and abs(velocity[k - 1] - v) < abs(velocity[k] - v):
            k -= 1
        if abs(velocity[k] - v) > 1e-9 * max(float(step.min()), 1e-300):
            raise ValueError(f"epoch {epochs[j]['id']} has velocity {v}, which is not on the axis")
        delta[j, k] = float(row[col["chi2"]])
        if amplitude is not None:
            amplitude[j, k] = float(row[col["amplitude"]])
        filled[j, k] = True
    status = tuple(e["status"] for e in epochs)
    for j, e in enumerate(epochs):
        if status[j] == "" and not filled[j].all():
            raise ValueError(
                f"epoch {e['id']} lacks {int((~filled[j]).sum())} velocities of the axis"
            )
        if status[j] != "" and filled[j].any():
            raise ValueError(f"epoch {e['id']} has no curve ({status[j]}) but has rows")
    chi2_min = np.array([np.nan if e["chi2_min"] is None else e["chi2_min"] for e in epochs])
    chi2 = delta + chi2_min[:, None]
    flags = [e["flag"] for e in epochs]
    flag = None if all(f is None for f in flags) else np.asarray(flags, dtype=bool)
    return VelocityCurves(
        velocity=velocity,
        chi2=chi2,
        bjd=np.asarray([e["bjd"] for e in epochs], dtype=np.float64),
        epoch_id=tuple(e["id"] for e in epochs),
        instrument=tuple(e["instrument"] for e in epochs),
        n_pixels=np.asarray([e["n_pixels"] for e in epochs], dtype=np.int64),
        dof=np.asarray([e["dof"] for e in epochs], dtype=np.int64),
        chi2_null=np.array([np.nan if e["chi2_null"] is None else e["chi2_null"] for e in epochs]),
        status=status,
        flag=flag,
        amplitude=amplitude,
        excluded=dict(info.get("excluded", {})),
        id_name=id_name,
        template=info.get("template", ""),
        template_info=dict(info.get("template_info", {})),
        settings=dict(info.get("settings", {})),
        metadata=dict(info.get("metadata", {})),
    )


def velocity_curves(
    dataset: Dataset,
    template: Template,
    velocity,
    *,
    lsf_sigma_v: Mapping[str, Any] | None = None,
    lsf_anchors_angstrom: Mapping[str, Sequence[float]] | None = None,
    nuisance_order: int | None = 0,
    scale: str = "fixed",
    epoch_id=None,
    id_name: str = "epoch",
    flag=None,
    excluded: Mapping | None = None,
    metadata: Mapping | None = None,
) -> VelocityCurves:
    """The chi-square of one template at every epoch and every velocity of an axis.

    The fit at each trial is that of :func:`albireo.todcor` with one template
    (``docs/math.md`` §10.1), evaluated exactly at the trial velocity (§10.3). See the
    module docstring for what the curves are and when they are likelihoods.

    Parameters
    ----------
    dataset
        The epochs, continuum-normalized, with their masks in ``ivar``.
    template
        The template (:class:`albireo.todcor.Template`). Its grid must cover every epoch
        at every velocity of the axis: build it with :meth:`albireo.LogGrid.covering` and
        a ``v_margin_kms`` of the largest ``|velocity|``, plus the barycentric motion for
        topocentric data.
    velocity
        The axis, km/s, strictly increasing: barycentric velocities, with the template's
        ``v_zero_kms`` composed in where it is known, as :func:`albireo.todcor` reports
        them. nssvet requires it to be uniform.
    lsf_sigma_v, lsf_anchors_angstrom
        As in :func:`albireo.todcor`. ``None`` means the template is at the instruments'
        resolution.
    nuisance_order
        Order of the additive Chebyshev polynomial profiled at every trial (``None`` for
        none), as in :func:`albireo.todcor`.
    scale
        ``"fixed"`` (default) holds the template at its own depth, the fit of
        :func:`albireo.todcor` with one template. ``"free"`` solves its amplitude at every
        trial, which bounds a curve by the chi-square of the nuisance alone and allows a
        negative amplitude (:attr:`VelocityCurves.amplitude`).
    epoch_id
        One label per epoch (for Gaia, the ``transit_id``); default the epochs' positions.
    id_name
        Name of the identifier column of the written table.
    flag
        One boolean per epoch, carried to the table (for example deblended transits).
    excluded
        ``{epoch_id: reason}`` for epochs left out before this call, recorded so that the
        written description accounts for every exposure.
    metadata
        The caller's description of the data, written with the curves (for example the
        source identifier and the time scale of ``bjd``).

    Returns
    -------
    VelocityCurves

    Raises
    ------
    ValueError
        If an argument is malformed, or a velocity of the axis would shift the template off
        its grid at a weighted pixel of some epoch.
    """
    if not isinstance(dataset, Dataset):
        raise TypeError("dataset must be an albireo Dataset")
    if not isinstance(template, Template):
        raise TypeError("template must be an albireo.todcor.Template")
    if scale not in ("fixed", "free"):
        raise ValueError(f"scale must be 'fixed' or 'free'; got {scale!r}")
    if nuisance_order is not None and nuisance_order < 0:
        raise ValueError("nuisance_order must be None or >= 0")
    v = _check_axis(velocity)
    grid = template.grid
    n_ep = dataset.n_epochs
    ids = _epoch_ids(epoch_id, n_ep)
    flags = None if flag is None else np.asarray(flag, dtype=bool).reshape(-1)
    if flags is not None and flags.size != n_ep:
        raise ValueError(f"flag has {flags.size} entries for {n_ep} epochs")
    free = scale == "free"
    m = 0 if nuisance_order is None else _chebyshev_basis(2, nuisance_order).shape[1]
    n_par = 1 + m + (1 if free else 0)

    keys = [_lsf_key(epoch, lsf_sigma_v) for epoch in dataset]
    stacks = {}
    for key in dict.fromkeys(keys):
        stack, _ = _convolved_templates(
            [template], grid, key[0], lsf_sigma_v, lsf_anchors_angstrom, epoch_sigma_kms=key[1]
        )
        stacks[key] = jnp.asarray(_pad_grid(stack)[0])
    line_px = min(_line_width_px([template], grid, key, lsf_sigma_v) for key in stacks)
    if 0.0 < line_px < 2.0:
        warnings.warn(
            f"the template's lines at the instrument resolution are {line_px:.2f} template "
            "pixels wide (sigma); the shift interpolation's pixel-locking ripple is of order "
            "0.1/sigma_px^2 pixels, so build the template grid at least three pixels per LSF "
            "sigma",
            stacklevel=2,
        )

    # Trial velocity -> shift in template pixels at each epoch: the inverse of the
    # reported velocity of albireo.todcor (composition with v_zero_kms is addition in
    # log-wavelength; a topocentric epoch's shift is the barycentric one less its motion).
    zero = 0.0 if template.v_zero_kms is None else float(template.v_zero_kms)
    xi_zero = float(np.asarray(log_doppler_shift(zero, relativistic=grid.relativistic)))
    pix = (np.asarray(log_doppler_shift(v, relativistic=grid.relativistic)) - xi_zero) / grid.dx
    if dataset.frame == "topocentric":
        bary = np.asarray(_in_epoch_blocks(grid.velocity_to_pixels, dataset.v_bary), dtype=float)
    else:
        bary = np.zeros(n_ep)
    shifts = pix[None, :] - bary[:, None]  # (n_ep, m_velocity)
    low = np.floor(shifts.min(axis=1)).astype(int)
    span = int(np.max(np.floor(shifts.max(axis=1)).astype(int) - low)) + 2
    n_pad = _round_up(span, _SHIFT_CHUNK)

    chi2 = np.full((n_ep, v.size), np.nan)
    amplitude = np.full((n_ep, v.size), np.nan) if free else None
    chi2_null = np.full(n_ep, np.nan)
    n_pixels = np.zeros(n_ep, dtype=np.int64)
    status = [""] * n_ep
    for j, epoch in enumerate(dataset):
        work = _prepare_epoch(j, epoch, grid, nuisance_order)
        n_pixels[j] = work.n_good
        if work.n_good < max(_MIN_PIXELS, n_par + 2):
            status[j] = f"only {work.n_good} weighted pixels"
            continue
        pos = shifts[j] - low[j]
        used = slice(low[j], low[j] + int(np.floor(pos.max())) + 2)
        _check_on_grid(work, grid.n, used, ids[j])
        deltas = (low[j] + np.arange(n_pad)).astype(np.int32)
        out = _curve_terms(
            stacks[keys[j]],
            work.rows,
            work.cols,
            work.vals,
            work.z,
            work.w,
            jnp.asarray(deltas),
            work.basis,
            chunk=_SHIFT_CHUNK,
        )
        b, diag, off, pwa, pwp, pwz, zwz = (np.asarray(x) for x in out)
        terms = (b[:span], diag[:span], off[:span], pwa[:, :span], pwp, pwz, float(zwz))
        row, amp = _curve(terms, pos, free)
        if not np.all(np.isfinite(row)):
            status[j] = "non-finite chi-square"
            continue
        chi2[j] = row
        if free:
            amplitude[j] = amp  # type: ignore[index]
        chi2_null[j] = _null_chi2(terms)

    settings = {
        "nuisance_order": nuisance_order,
        "scale": scale,
        "lsf_sigma_v": lsf_sigma_v,
        "lsf_anchors_angstrom": lsf_anchors_angstrom,
        "frame": dataset.frame,
        "relativistic": grid.relativistic,
        "noise": "diagonal: chi2 = sum over pixels of ivar * (data - model)^2",
        "profiled": ["nuisance polynomial"] + (["template amplitude"] if free else []),
    }
    template_info = {
        "name": template.name,
        "sigma_kms": template.sigma_kms,
        "v_zero_kms": template.v_zero_kms,
        "absolute": template.absolute,
        "grid_dv_kms": float(grid.dv_kms),
        "meta": template.meta,
    }
    return VelocityCurves(
        velocity=v,
        chi2=chi2,
        bjd=np.asarray(dataset.bjd, dtype=np.float64),
        epoch_id=ids,
        instrument=tuple(epoch.instrument for epoch in dataset),
        n_pixels=n_pixels,
        dof=np.maximum(n_pixels - n_par, 0),
        chi2_null=chi2_null,
        status=tuple(status),
        flag=flags,
        amplitude=amplitude,
        excluded=dict(excluded or {}),
        id_name=id_name,
        template=template.name,
        template_info=template_info,
        settings=settings,
        metadata=dict(metadata or {}),
    )


def _check_on_grid(work, n_grid: int, used: slice, epoch: str) -> None:
    """Raise if a shift in ``used`` reads the template off its grid at a weighted pixel."""
    rows = np.asarray(work.rows)
    cols = np.asarray(work.cols)
    weighted = (np.asarray(work.w)[rows] > 0.0) & (np.asarray(work.vals) != 0.0)
    if not weighted.any():
        return
    lo, hi = int(cols[weighted].min()), int(cols[weighted].max())
    short = max(used.stop - 1 - lo, hi - used.start - (n_grid - 1))
    if short > 0:
        raise ValueError(
            f"epoch {epoch}: the velocity axis shifts the template {short} pixels off its "
            "grid, which would fill weighted pixels with continuum. Narrow the axis, or build "
            "the template grid with LogGrid.covering(dataset, ..., v_margin_kms=<the largest "
            "|velocity| of the axis, plus the barycentric motion for topocentric data>)"
        )
