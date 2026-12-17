"""Synthetic spectral libraries: standardized containers and differentiable interpolation.

**Experimental.** The container, the grid identifiers and the cache layout may
change.

A library is a published grid of synthetic spectra (BOSZ, Bohlin et al. 2017 and Mészáros
et al. 2024; TLUSTY BSTAR2006, Lanz & Hubeny 2007; POLLUX, Palacios et al. 2010; PHOENIX,
Husser et al. 2013) reduced to the four quantities a label fit needs: the node labels, the
normalized flux at each node, the continuum at each node, and the wavelength scale those
are tabulated on. The medium of that wavelength scale is a required field of
:class:`SpectralLibrary`. Everything else in the upstream distributions (SEDs,
stratifications, ionizing fluxes) is dropped at ingest.

The module does not synthesize spectra: there is no line list, no model atmosphere and no
radiative transfer. albireo reads grids computed elsewhere and cites them. Bespoke synthesis
is reached through :mod:`albireo.handoff` and GSSP, iSpec, Korg.jl or PySME. Nor does the
module infer the wavelength medium. Air and vacuum differ by ~83 km/s across the optical,
the same order as the orbital semi-amplitudes albireo measures. The distributions are not a
reliable source: BOSZ 2017 was vacuum throughout while BOSZ 2024 is air above 200 nm, under
the same name. :func:`line_core_medium` measures the convention from the spectra. The ingest
paths use it to verify a declaration, not to supply one.

Interpolation is in flux, not in model atmospheres, which is more accurate. On the
250 K / 0.5 dex spacing BOSZ uses, Mészáros & Allende Prieto (2013) measured 0.19% scatter
interpolating atmospheres against 0.051% interpolating fluxes linearly and 0.031% with a
cubic. :func:`library_interpolator` therefore defaults to a cubic in flux space. An emulator
is not an evident improvement on it.

Continua are stored and interpolated in the log. They are positive and span decades across
the Teff range, so the log makes the interpolation accurate and the exponential guarantees
the positivity the light-fraction simplex requires.

References
----------
Bohlin, R. C., Mészáros, Sz., Fleming, S. W., et al. 2017, AJ, 153, 234
Husser, T.-O., Wende-von Berg, S., Dreizler, S., et al. 2013, A&A, 553, A6
Lanz, T., & Hubeny, I. 2007, ApJS, 169, 83
Mészáros, Sz. & Allende Prieto, C. 2013, MNRAS, 430, 3285
Mészáros, Sz., Bohlin, R., Allende Prieto, C., et al. 2024, A&A, 688, A197
Palacios, A., Gebran, M., Josselin, E., et al. 2010, A&A, 516, A13
"""

from __future__ import annotations

import datetime as _dt
import gzip
import hashlib
import itertools
import json
import os
import tarfile
import urllib.error
import urllib.request
import weakref
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from albireo.archive import _part_path, _with_retries
from albireo.examples import _USER_AGENT, _download_with_retries, _sha256, cache_dir
from albireo.grids import C_KMS, LogGrid, air_to_vacuum, vacuum_to_air
from albireo.operators import _rebin_arrays

__all__ = [
    "SUPPORTED_MEDIA",
    "BoxInterpolator",
    "SimplexInterpolator",
    "SpectralLibrary",
    "clear_library_cache",
    "crossval_library",
    "fetch_library",
    "ingest_bosz",
    "ingest_pollux",
    "library_info",
    "library_interpolator",
    "library_names",
    "line_core_medium",
    "load_library",
    "save_library",
]

SUPPORTED_MEDIA = ("air", "vacuum")
"""The two wavelength scales a library may declare. There is no default."""

_KEPT_BYTES = 96 * 2**20
"""Largest total size of the resampled copies kept per library, and the largest library
whose interpolator is kept (:meth:`SpectralLibrary.resampled_to`,
:func:`library_interpolator`).

A BOSZ box of 455 nodes in the Gaia RVS band is 37 MB on a simulation grid of 5000 pixels
and 17 MB on a template grid of 2400, so both are kept. The same box on an optical grid of
20,000 pixels is 146 MB and is not kept."""

# Results that depend only on a library's content, kept per library object and dropped
# when it is collected. They are kept only for a library whose arrays are read-only
# (SpectralLibrary._is_immutable), so that a kept result cannot differ from a new
# computation, and only up to _KEPT_BYTES, so that a process does not grow by a library
# per grid.
_RESAMPLED: dict[int, OrderedDict] = {}
_INTERPOLATORS: dict[int, dict[str, Any]] = {}

_PROJECT_BLOCK = 32
"""Nodes per sparse product in :meth:`SpectralLibrary.resampled_to`."""


def _kept(store: dict, library, factory):
    """The entry of ``store`` for one library object, created on first use."""
    key = id(library)
    entry = store.get(key)
    if entry is None:
        entry = store[key] = factory()
        weakref.finalize(library, store.pop, key, None)
    return entry


# ---------------------------------------------------------------------------
# The container
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpectralLibrary:
    """A grid of synthetic spectra, standardized for label fitting.

    It is a build-time container: plain NumPy, no tracing. The traced object is the
    interpolator that :func:`library_interpolator` builds from it.

    Attributes
    ----------
    label_names
        Names of the label axes, in the column order of ``nodes``, for example
        ``("teff", "logg", "mh")``. A grid computed at one fixed metallicity omits that
        axis; the fit then requires ``mh`` to be ``Fixed``, and reports it.
    nodes
        Label values at each node, shape ``(n_nodes, n_labels)``, in physical units
        (K, dex, dex).
    normalized
        Continuum-normalized flux, shape ``(n_nodes, n_pix)``. Order matches ``nodes``.
    log_continuum
        Natural log of the continuum flux, same shape, in the upstream grid's unit. Only
        ratios between components enter the model, so the unit cancels, but two libraries
        mixed in one fit must share it. ``meta["continuum_unit"]`` records it. The
        :class:`~albireo.RadiusRatio` dilution of the label fit and
        :class:`~albireo.eclipsing.LibrarySet`, which divide one library's continuum by
        another's, refuse libraries that record different units, and a library that
        records one beside a library that records none.
    wave
        Wavelengths in Angstrom, shape ``(n_pix,)``, strictly increasing.
    medium
        ``"air"`` or ``"vacuum"``. Required.
    meta
        Provenance: grid name, upstream version, retrieval date, checksum, microturbulence,
        continuum unit, licence, citation. Copied into every template file written from a
        fit, so the template remains reproducible.
    """

    label_names: tuple[str, ...]
    nodes: np.ndarray
    normalized: np.ndarray
    log_continuum: np.ndarray
    wave: np.ndarray
    medium: str
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        nodes = np.asarray(self.nodes, dtype=np.float64)
        normalized = np.asarray(self.normalized, dtype=np.float64)
        log_continuum = np.asarray(self.log_continuum, dtype=np.float64)
        wave = np.asarray(self.wave, dtype=np.float64)
        object.__setattr__(self, "label_names", tuple(self.label_names))
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "normalized", normalized)
        object.__setattr__(self, "log_continuum", log_continuum)
        object.__setattr__(self, "wave", wave)

        if self.medium not in SUPPORTED_MEDIA:
            raise ValueError(
                f"medium must be one of {SUPPORTED_MEDIA}, got {self.medium!r}. This is "
                "required and has no default: air and vacuum differ by ~83 km/s, and the "
                "upstream documentation is not reliable (BOSZ changed convention between "
                "2017 and 2024 under one name). Use line_core_medium() to measure it."
            )
        if nodes.ndim != 2 or nodes.shape[1] != len(self.label_names):
            raise ValueError(
                f"nodes must be (n_nodes, {len(self.label_names)}) to match label_names "
                f"{self.label_names}; got {nodes.shape}"
            )
        if normalized.shape != log_continuum.shape:
            raise ValueError(
                f"normalized {normalized.shape} and log_continuum {log_continuum.shape} "
                "must have the same shape"
            )
        if normalized.shape != (nodes.shape[0], wave.size):
            raise ValueError(
                f"normalized must be (n_nodes, n_pix) = ({nodes.shape[0]}, {wave.size}); "
                f"got {normalized.shape}"
            )
        if wave.ndim != 1 or wave.size < 2 or np.any(np.diff(wave) <= 0):
            raise ValueError("wave must be 1-D, strictly increasing, with at least 2 points")
        if not np.all(np.isfinite(normalized)) or not np.all(np.isfinite(log_continuum)):
            raise ValueError("normalized and log_continuum must be finite everywhere")
        if not np.all(np.isfinite(nodes)):
            raise ValueError("nodes must be finite")
        if nodes.shape[0] != len({tuple(row) for row in nodes}):
            raise ValueError("nodes contains duplicate label vectors")

    def _is_immutable(self) -> bool:
        """Whether no array of the library can be written to.

        The dataclass is frozen, but an array it was built from can still be changed in
        place. A library read by :func:`load_library` or returned by :meth:`resampled_to`
        has read-only arrays, as have its slices and its copies in another medium.
        """
        arrays = (self.nodes, self.normalized, self.log_continuum, self.wave)
        return not any(array.flags.writeable for array in arrays)

    def _flux_bytes(self) -> int:
        """Size in bytes of the two flux arrays, which dominate the library's memory."""
        return int(self.normalized.nbytes + self.log_continuum.nbytes)

    # -- geometry ----------------------------------------------------------

    @property
    def n_nodes(self) -> int:
        """Number of grid nodes."""
        return int(self.nodes.shape[0])

    @property
    def n_pix(self) -> int:
        """Number of wavelength pixels."""
        return int(self.wave.size)

    @property
    def bounds(self) -> dict[str, tuple[float, float]]:
        """Per-label ``(min, max)`` over the nodes: the box a fit must stay inside."""
        return {
            name: (float(self.nodes[:, i].min()), float(self.nodes[:, i].max()))
            for i, name in enumerate(self.label_names)
        }

    @property
    def resolving_power(self) -> float | None:
        """The resolving power the library's spectra are already broadened to, or ``None``.

        A published grid is not an intrinsic spectrum. BOSZ is distributed at fixed
        resolving powers, and every registry entry here is its ``R = 20,000`` file or, for
        the ``-r50000`` entries, its ``R = 50,000`` file, so a line in it is already
        broadened by a Gaussian of ``sigma = c / (R 2 sqrt(2 ln 2))``, 6.37 or 2.55 km/s.
        Applying the full instrument profile to such a template broadens it twice. The label
        fit therefore applies only the quadrature difference
        ``sqrt(sigma_inst^2 - sigma_lib^2)`` wherever it convolves a template
        (``docs/math.md`` §9.2a). A library at or below the instrument's resolving power
        cannot be brought to it by any convolution: the comparisons against the
        disentangled components reject it, and the epoch comparison rejects it unless the
        epochs are smoothed to the library's resolution instead
        (:meth:`albireo.Fit.match_labels` with ``smoothing=``).

        It is read from ``meta["resolving_power"]`` when present (the key to set on a
        manually built library), otherwise from ``meta["resolution"]`` (the key the BOSZ
        ingest records). ``None`` means an intrinsic-resolution grid, broadened only by its
        line physics. Per source:

        - :func:`ingest_bosz` and :func:`fetch_library` for the ``bosz2024-*`` registry
          entries: 20,000, or 50,000 for the two ``-r50000`` entries, from
          ``meta["resolution"]``, which the cache, the wavelength sub-slice and every
          transform (``sliced``, ``in_medium``, ``resampled_to``) leave unchanged.
        - ``pollux-ob-smc24``: there is no ingest (:func:`ingest_pollux` raises), so a
          library built manually from that archive returns ``None`` unless its ``meta``
          declares ``"resolving_power"``. Declare it: ``None`` asserts an intrinsic grid.
        - :func:`albireo.simulate.synthetic_library` and any other container built
          without either key: ``None``. The toy libraries are intrinsic by construction.

        Raises
        ------
        ValueError
            If the declared value is not a finite positive number.
        """
        for key in ("resolving_power", "resolution"):
            value = self.meta.get(key)
            if value is None:
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                number = float("nan")
            if not (np.isfinite(number) and number > 0.0):
                raise ValueError(
                    f"meta[{key!r}] = {value!r} is not a finite positive resolving power; "
                    "declare the number the spectra are broadened to, or remove the key if "
                    "the grid is intrinsic"
                )
            return number
        return None

    def axes(self) -> list[np.ndarray] | None:
        """Sorted unique values per label axis if the nodes form a complete box, else None.

        A complete box means the node set is exactly the Cartesian product of its axes. A
        BOSZ subset is such a set. A grid whose corners are missing for physical reasons,
        such as POLLUX's OB models, is not. :func:`library_interpolator` dispatches on this.
        """
        axes = [np.unique(self.nodes[:, i]) for i in range(self.nodes.shape[1])]
        if int(np.prod([a.size for a in axes])) != self.n_nodes:
            return None
        return axes

    # -- transforms --------------------------------------------------------

    def in_medium(self, medium: str) -> SpectralLibrary:
        """The same library with wavelengths on the requested scale.

        Converts the wavelength axis only: the fluxes are unchanged, since they are
        tabulated per pixel rather than per unit wavelength. Returns ``self`` when the
        medium already matches, so it may be called unconditionally.
        """
        if medium not in SUPPORTED_MEDIA:
            raise ValueError(f"medium must be one of {SUPPORTED_MEDIA}, got {medium!r}")
        if medium == self.medium:
            return self
        convert = air_to_vacuum if medium == "vacuum" else vacuum_to_air
        return self.replace(wave=np.asarray(convert(self.wave), dtype=np.float64), medium=medium)

    def sliced(self, wave_min: float, wave_max: float) -> SpectralLibrary:
        """Restrict to a wavelength window, keeping one pixel of margin on each side."""
        if not wave_max > wave_min:
            raise ValueError("need wave_min < wave_max")
        lo = int(np.searchsorted(self.wave, wave_min, side="right") - 1)
        hi = int(np.searchsorted(self.wave, wave_max, side="left") + 1)
        lo, hi = max(lo, 0), min(hi + 1, self.n_pix)
        if hi - lo < 2:
            raise ValueError(
                f"window [{wave_min}, {wave_max}] Angstrom does not overlap the library, "
                f"which spans [{self.wave[0]:.1f}, {self.wave[-1]:.1f}]"
            )
        return self.replace(
            normalized=self.normalized[:, lo:hi],
            log_continuum=self.log_continuum[:, lo:hi],
            wave=self.wave[lo:hi],
        )

    def resampled_to(self, grid: LogGrid, *, medium: str) -> SpectralLibrary:
        """Project onto a model grid, converting the wavelength scale.

        Uses flux-conserving pixel integration (:func:`albireo.operators.rebin_operator`)
        from the high-resolution library down to the model grid: a point sample would alias
        the unresolved lines instead of averaging them. The box average is a smoothing of
        variance ``dv^2 / 12`` (1.78 km^2/s^2 at ``dv = 4.63`` km/s) not shared with the
        data, since the epoch spectra are never box-averaged on the model grid. It is one of
        the five discrete steps whose ``(7/12) dv^2`` the epoch comparison removes from its
        operator (:meth:`albireo.Fit.epoch_statistics`). Left in, it alone would reduce a
        fitted ``(v sin i)^2`` by about 8 km^2/s^2 (``docs/math.md`` §9.2a).

        This moves the model onto the data's grid. The data are never resampled. Each library
        sample is taken as a bin about its wavelength, the end bins extending half a step
        beyond the end samples, and the bins must cover every model pixel to its outer
        edges: a pixel covered in part would be scaled by the fraction covered, and a
        ``ValueError`` is raised. A model pixel centred beyond the library's end sample but
        lying within its end bin is covered.

        The projection is a sparse matrix product in NumPy and SciPy, so its cost does not
        depend on whether a grid of that length has been used before. For a library whose
        arrays are read-only (one read by :func:`load_library` or :func:`fetch_library`,
        and its slices) the result is kept and returned again, as the same object, for the
        same grid and medium. The most recently used results are kept, up to 96 MB in all
        per library: a simulation grid and a template grid of the Gaia RVS band, and no
        optical grid of 20,000 pixels. The arrays of the result are read-only.
        """
        kept = _kept(_RESAMPLED, self, OrderedDict) if self._is_immutable() else None
        key = (grid, medium)
        if kept is not None and key in kept:
            kept.move_to_end(key)
            return kept[key]
        library = self.in_medium(medium)
        target = np.asarray(grid.wave, dtype=np.float64)
        # The operator's arrays are built in NumPy, so that no conversion to JAX arrays is
        # compiled for a new grid length.
        rows, cols, vals, coverage, n_out, n_in = _rebin_arrays(library.wave, target)
        # The operator divides each overlap by the width of the model pixel, so a model pixel
        # that the library covers in part would come out scaled by its coverage: a false
        # line in the normalized flux and a continuum too low. The outer edges of the
        # grid's end pixels, not their centres, must lie inside the library. A pixel that
        # is covered sums its overlaps to 1 within rounding (1 - 1e-16 measured).
        if np.any(coverage < 1.0 - 1e-10):
            raise ValueError(
                f"library spans [{library.wave[0]:.2f}, {library.wave[-1]:.2f}] Angstrom in "
                f"{medium} and cannot cover the model grid "
                f"[{target[0]:.2f}, {target[-1]:.2f}] to the outer edges of its end pixels. "
                "Fetch a wider band, or narrow the analysis window."
            )
        from scipy.sparse import csr_matrix  # scipy ships with jax; kept local

        # The operator as a matrix, one row per model pixel. A row sums its entries in the
        # order of the input pixels, as the segment sum of `RebinOperator.__call__` does.
        matrix = csr_matrix((vals, (rows, cols)), shape=(n_out, n_in))

        def project(values: np.ndarray) -> np.ndarray:
            # In blocks of nodes written into the result. SciPy multiplies a sparse matrix
            # by a dense block in C order, so one product over every node copied the whole
            # library to transpose it and copied the transposed result again. Each element
            # is accumulated over the row's entries in the same order whatever the number of
            # vectors, so the blocks give the same result bit for bit. A block of one node
            # would be taken by SciPy's routine for a single vector, so none is formed.
            n = values.shape[0]
            bounds = [*range(0, n, _PROJECT_BLOCK), n]
            if n > 1 and bounds[-1] - bounds[-2] == 1:
                del bounds[-2]
            out = np.empty((n, matrix.shape[0]))
            for start, stop in itertools.pairwise(bounds):
                out[start:stop] = (matrix @ values[start:stop].T).T
            out.flags.writeable = False
            return out

        target.flags.writeable = False
        resampled = SpectralLibrary(
            label_names=library.label_names,
            nodes=library.nodes,
            normalized=project(library.normalized),
            log_continuum=project(library.log_continuum),
            wave=target,
            medium=medium,
            meta={**library.meta, "resampled_to_grid": True},
        )
        if kept is not None and resampled._flux_bytes() <= _KEPT_BYTES:
            kept[key] = resampled
            while sum(entry._flux_bytes() for entry in kept.values()) > _KEPT_BYTES:
                kept.popitem(last=False)
        return resampled

    def replace(self, **changes) -> SpectralLibrary:
        """A copy with fields replaced (``dataclasses.replace``, re-validated)."""
        fields = {
            "label_names": self.label_names,
            "nodes": self.nodes,
            "normalized": self.normalized,
            "log_continuum": self.log_continuum,
            "wave": self.wave,
            "medium": self.medium,
            "meta": dict(self.meta),
        }
        fields.update(changes)
        return SpectralLibrary(**fields)

    def summary(self) -> str:
        """A short human-readable description, including the library's provenance."""
        lines = [
            f"SpectralLibrary: {self.n_nodes} nodes x {self.n_pix} pixels",
            f"  wavelengths  {self.wave[0]:.2f} - {self.wave[-1]:.2f} Angstrom ({self.medium})",
        ]
        for name, (lo, hi) in self.bounds.items():
            n_unique = np.unique(self.nodes[:, self.label_names.index(name)]).size
            lines.append(f"  {name:<12} {lo:g} to {hi:g}  ({n_unique} values)")
        lines.append(f"  geometry     {'complete box' if self.axes() else 'irregular coverage'}")
        resolving = self.resolving_power
        lines.append(
            f"  resolution   R = {resolving:g}"
            if resolving is not None
            else "  resolution   intrinsic (no resolving power declared)"
        )
        filled = self.meta.get("filled_nodes") or []
        if filled:
            listed = "; ".join(
                ", ".join(f"{k} {f[k]:g}" for k in self.label_names if k in f)
                + f" (along {f.get('axis', '?')})"
                for f in filled
            )
            lines.append(f"  filled       {len(filled)} node(s) by interpolation: {listed}")
        for key in ("grid", "version", "retrieved", "vmicro", "citation"):
            if key in self.meta:
                lines.append(f"  {key:<12} {self.meta[key]}")
        return "\n".join(lines)


def _one_continuum_unit(libraries: Mapping[str, Any], where: str, remedy: str) -> str | None:
    """The continuum unit that the libraries record; raises if they record different ones.

    A ratio of two libraries' continua is a flux ratio only when both are in one unit. The
    surface flux is 4 pi times the Eddington flux H_lambda, so a grid that tabulates one,
    mixed with a grid that tabulates the other, puts a factor of 12.6 into every light
    ratio. ``meta["continuum_unit"]`` records the unit. A library that records none is
    accepted only beside others that record none either, since its unit is unknown; the
    toy libraries of :func:`albireo.simulate.synthetic_library` are of this kind.

    Parameters
    ----------
    libraries
        Mapping of a description (a star, a box) to its library. The same library may
        appear under several descriptions.
    where
        What divides the continua, for the message.
    remedy
        What to do instead, for the message.

    Returns
    -------
    str or None
        The unit, or ``None`` when no library records one.
    """
    units = {}
    for key, library in libraries.items():
        meta = getattr(library, "meta", None) or {}
        grid = meta.get("grid")
        units[f"{key} ({grid})" if grid else str(key)] = meta.get("continuum_unit")
    if len(set(units.values())) > 1:
        listed = "; ".join(
            f"{key}: {unit if unit is not None else 'not recorded'}" for key, unit in units.items()
        )
        raise ValueError(
            f"{where} divides one library's continuum by another's, which gives a flux ratio "
            f"only when both are in one unit, and the libraries record different continuum "
            f"units ({listed}). {remedy} A unit checked against another grid's can be "
            "recorded with library.replace(meta={**library.meta, 'continuum_unit': unit})."
        )
    return next(iter(units.values()), None)


# ---------------------------------------------------------------------------
# Interpolators
# ---------------------------------------------------------------------------


def _uniformly_spaced(axis: np.ndarray) -> bool:
    """Whether the steps of a sorted label axis are equal, to a relative 1e-9."""
    steps = np.diff(np.asarray(axis, dtype=np.float64))
    return steps.size < 2 or bool(np.allclose(steps, steps[0], rtol=1e-9, atol=0.0))


def _axis_weights(axis: jax.Array, value, cubic: bool, uniform: bool = True):
    """Stencil indices and weights for one label axis.

    Returns ``(idx, w)`` with ``idx`` of length 2 (linear) or 4 (cubic). Both reproduce a
    node exactly: at a node the fractional coordinate is exactly 0 and the weight vector
    is exactly ``(1, 0, ...)``, so the gather returns the stored spectrum bit for bit. The
    tests assert that with ``==``.

    The cubic is a Hermite cubic in each cell. On an axis of equal steps (``uniform``) it
    is Catmull-Rom, whose tangent at a node is the difference of its two neighbours over
    twice the step. On unequal steps that tangent is not exact on linear data, so the
    tangent there is that of the parabola through the node and its two neighbours
    (Bessel's tangent), which reduces to Catmull-Rom on equal steps. Both are exact on
    linear data and continuous in the first derivative at the nodes.
    """
    n = axis.shape[0]
    if n == 1:
        # A degenerate axis, for example a library sliced to one metallicity. The
        # interpolant is constant along it, because there is no second node. Without this
        # branch the clip below produces an empty cell, lo == hi, and a 0/0 that propagates
        # as a NaN through every pixel.
        return jnp.zeros(1, dtype=int), jnp.ones(1, dtype=jnp.float64)
    i = jnp.clip(jnp.searchsorted(axis, value, side="right") - 1, 0, n - 2)
    lo, hi = axis[i], axis[i + 1]
    t = (value - lo) / (hi - lo)
    if not cubic or n < 3:
        return jnp.stack([i, i + 1]), jnp.stack([1.0 - t, t])
    t2, t3 = t * t, t * t * t
    if uniform:
        # Catmull-Rom in its uniform-parameter form: exact at t = 0 and t = 1.
        w_m1 = -0.5 * t3 + t2 - 0.5 * t
        w_0 = 1.5 * t3 - 2.5 * t2 + 1.0
        w_p1 = -1.5 * t3 + 2.0 * t2 + 0.5 * t
        w_p2 = 0.5 * t3 - 0.5 * t2
    else:
        # The Hermite basis, with the tangent at each end of the cell in units of the
        # cell's width. The steps beyond the end nodes are those of the phantom nodes
        # below, which repeat the end step.
        h00 = 2.0 * t3 - 3.0 * t2 + 1.0
        h10 = t3 - 2.0 * t2 + t
        h01 = -2.0 * t3 + 3.0 * t2
        h11 = t3 - t2
        step = hi - lo
        below = jnp.where(i == 0, step, lo - axis[jnp.maximum(i - 1, 0)])
        above = jnp.where(i == n - 2, step, axis[jnp.minimum(i + 2, n - 1)] - hi)
        # Bessel's tangent at the lower node on f(i-1), f(i), f(i+1), and at the upper
        # node on f(i), f(i+1), f(i+2), each times the width of the cell.
        low_m1 = -step * step / (below * (below + step))
        low_p1 = below / (below + step)
        high_0 = -above / (step + above)
        high_p2 = step * step / (above * (step + above))
        w_m1 = h10 * low_m1
        w_0 = h00 - h10 * (low_m1 + low_p1) + h11 * high_0
        w_p1 = h01 + h10 * low_p1 - h11 * (high_0 + high_p2)
        w_p2 = h11 * high_p2

    # Edge cells need a phantom node. Clamping it to the end node removes linear
    # reproduction there, and on a grid with only a few values per axis the cubic is then
    # less accurate than multilinear over about a third of the range. Extrapolating the
    # phantom linearly, f(-1) := 2 f(0) - f(1), keeps the interpolant exact on linear data
    # everywhere.
    at_low = i == 0
    at_high = i == n - 2
    w_0, w_p1 = (
        jnp.where(at_low, w_0 + 2.0 * w_m1, w_0),
        jnp.where(at_low, w_p1 - w_m1, w_p1),
    )
    w_m1 = jnp.where(at_low, 0.0, w_m1)
    w_p1, w_0 = (
        jnp.where(at_high, w_p1 + 2.0 * w_p2, w_p1),
        jnp.where(at_high, w_0 - w_p2, w_0),
    )
    w_p2 = jnp.where(at_high, 0.0, w_p2)

    idx = jnp.stack([jnp.maximum(i - 1, 0), i, i + 1, jnp.minimum(i + 2, n - 1)])
    return idx, jnp.stack([w_m1, w_0, w_p1, w_p2])


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class BoxInterpolator:
    """Separable interpolation on a complete axis-product grid.

    It is multilinear or Catmull-Rom cubic (the default), applied to the flux. The cubic
    costs 4^k taps rather than 2^k. It is C^1 in the labels, which both L-BFGS and NUTS
    require. It has local support, so it cannot ring across a Balmer jump. On BOSZ's spacing
    it halves the interpolation error (Mészáros & Allende Prieto 2013).

    Catmull-Rom assumes equal steps along an axis. ``uniform`` states per axis whether
    they are equal; along an axis where they are not, the cubic takes the tangent of the
    parabola through each node and its two neighbours (:func:`_axis_weights`), which keeps
    it C^1 and exact on linear data. ``None`` declares every axis uniform, and a single
    ``bool`` applies to every axis. :func:`library_interpolator` measures the steps.

    Call with a label vector; returns ``(normalized, log_continuum)``, each ``(n_pix,)``.

    References
    ----------
    Mészáros, Sz. & Allende Prieto, C. 2013, MNRAS, 430, 3285
    """

    axes: tuple[jax.Array, ...]
    normalized: jax.Array
    log_continuum: jax.Array
    cubic: bool = True
    uniform: tuple[bool, ...] | None = None

    def __post_init__(self):
        # One flag per axis, as Python bools, so that the auxiliary data of the pytree is
        # hashable and compares equal across constructions. None is kept as it is.
        if self.uniform is None:
            return
        n_axes = len(self.axes)
        if isinstance(self.uniform, bool | np.bool_):
            flags = (bool(self.uniform),) * n_axes
        else:
            flags = tuple(bool(flag) for flag in self.uniform)
            if len(flags) != n_axes:
                raise ValueError(
                    f"uniform has {len(flags)} flags for {n_axes} label axes; give one per "
                    "axis, a single bool, or None"
                )
        object.__setattr__(self, "uniform", flags)

    def __call__(self, labels):
        labels = jnp.atleast_1d(jnp.asarray(labels, dtype=jnp.float64))
        uniform = (True,) * len(self.axes) if self.uniform is None else self.uniform
        stencils = [
            _axis_weights(a, labels[i], self.cubic, uniform[i]) for i, a in enumerate(self.axes)
        ]
        # Gather the stencil alone, 4^k rows (2^k when multilinear), and contract it one axis
        # at a time in label order. Gathering the first axis's stencil across the whole extent
        # of the other axes read 4 x 5 x 7 = 140 rows per evaluation of the BOSZ FGK box
        # instead of 4 x 4 x 4 = 64, and doubled the temporaries of every program that
        # interpolates. The products and the order of the sums are unchanged, and the results
        # were identical bit for bit at 400 label points in eager, jit, vmap and jacfwd
        # evaluation.
        index = jnp.ix_(*(idx for idx, _ in stencils))
        out = []
        for values in (self.normalized, self.log_continuum):
            acc = values[index]
            for _, w in stencils:
                acc = jnp.tensordot(w, acc, axes=(0, 0))
            out.append(acc)
        return out[0], out[1]

    def hull_margin(self, labels):
        """Signed distance into the box, in units of each axis span (>= 0 inside)."""
        labels = jnp.atleast_1d(jnp.asarray(labels, dtype=jnp.float64))
        margins = [
            jnp.minimum(labels[i] - a[0], a[-1] - labels[i]) / jnp.maximum(a[-1] - a[0], 1e-30)
            for i, a in enumerate(self.axes)
        ]
        return jnp.min(jnp.stack(margins))

    def tree_flatten(self):
        return (self.axes, self.normalized, self.log_continuum), (self.cubic, self.uniform)

    @classmethod
    def tree_unflatten(cls, aux, children):
        cubic, uniform = aux
        return cls(
            axes=children[0],
            normalized=children[1],
            log_continuum=children[2],
            cubic=cubic,
            uniform=uniform,
        )


# A hull vertex evaluates to a barycentric margin of either sign at the 1e-16 level (measured
# -2.2e-16 over 400 triangulations of the test grids), so membership of the hull is decided
# with this tolerance. A node outside a grid's hull has a margin of order 1e-2. The same
# tolerance decides when two simplices' minimum coordinates are equal (SimplexInterpolator).
HULL_MARGIN_TOL = 1e-12


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class SimplexInterpolator:
    """Barycentric interpolation over a Delaunay triangulation of scattered nodes.

    It is for grids whose coverage is bounded by physics rather than by a box. POLLUX's OB
    models have no cool, low-gravity corner, because no such star exists, so the axis product
    is not the node set and :class:`BoxInterpolator` does not apply.

    The triangulation is built once in NumPy. Under trace, barycentric coordinates are
    evaluated against every simplex by one batched affine map, and the containing simplex is
    the one whose minimum coordinate is largest, the first of them where several are equal
    within ``HULL_MARGIN_TOL``. This is a few thousand floating-point operations for a
    realistic grid, and is jit- and vmap-safe with no callbacks. Outside the hull the
    weights are clipped and renormalized, which extrapolates flat rather than diverging.
    :meth:`hull_margin` is negative there, so the fit can detect it. Outside a lattice's
    hull several simplices are commonly equal, and the rule makes the extrapolated spectrum
    independent of rounding, and so of how the points are batched.

    A node is reproduced to rounding, not bit-for-bit: the barycentric coordinates are an
    affine transform applied to the point, so at a vertex they are ``1 - eps`` and ``eps``
    rather than ``1`` and ``0``. The error is ``eps`` times the spread of the stored rows
    across that simplex's vertices. It is at the ulp level for a library whose neighbouring
    spectra are alike (about one ``eps`` on the test grids, over 400 triangulations), and
    grows with node-to-node roughness rather than with dimension. Which nodes are reproduced
    exactly depends on the triangulation Qhull returns, which differs between scipy builds.
    The box interpolator, whose node weights are exactly ``1`` and ``0`` by construction, is
    bit-exact. Code that needs that property should compare against the library row, not
    an evaluation at the node. The same rounding puts :meth:`hull_margin` at a vertex
    within ``HULL_MARGIN_TOL`` of zero on either side.

    References
    ----------
    Palacios, A., Gebran, M., Josselin, E., et al. 2010, A&A, 516, A13
    """

    transform: jax.Array
    simplices: jax.Array
    scale: jax.Array
    origin: jax.Array
    normalized: jax.Array
    log_continuum: jax.Array

    def _barycentric(self, labels):
        x = (jnp.atleast_1d(jnp.asarray(labels, dtype=jnp.float64)) - self.origin) / self.scale
        k = x.shape[0]
        offset = x[None, :] - self.transform[:, k, :]
        first = jnp.einsum("sij,sj->si", self.transform[:, :k, :], offset)
        return jnp.concatenate([first, 1.0 - jnp.sum(first, axis=1, keepdims=True)], axis=1)

    def __call__(self, labels):
        bary = self._barycentric(labels)
        least = jnp.min(bary, axis=1)
        # On a lattice every simplex with a facet in the same hull plane has the same
        # coordinate opposite that facet, the point's distance beyond the plane in lattice
        # steps, so outside the hull several simplices can share the largest minimum
        # coordinate exactly. Their clipped weights give different spectra (by up to 0.02 in
        # normalized flux on the test grid), and with a plain argmax the rounding of the
        # coordinates, which changes with the batch layout and the jax version, decided
        # between them. The first simplex within HULL_MARGIN_TOL of the largest is taken
        # instead. Inside the hull a tie is a point on a shared facet, where the simplices
        # agree, so there the rule changes the result only at the rounding level.
        best = jnp.argmax(least >= jnp.max(least) - HULL_MARGIN_TOL)
        weights = jnp.clip(bary[best], 0.0, None)
        weights = weights / jnp.sum(weights)
        idx = self.simplices[best]
        return (
            jnp.tensordot(weights, self.normalized[idx], axes=(0, 0)),
            jnp.tensordot(weights, self.log_continuum[idx], axes=(0, 0)),
        )

    def hull_margin(self, labels):
        """Largest minimum barycentric coordinate: ``>= 0`` inside the convex hull."""
        return jnp.max(jnp.min(self._barycentric(labels), axis=1))

    def tree_flatten(self):
        children = (
            self.transform,
            self.simplices,
            self.scale,
            self.origin,
            self.normalized,
            self.log_continuum,
        )
        return children, None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)


def library_interpolator(
    library: SpectralLibrary, *, method: str = "auto"
) -> BoxInterpolator | SimplexInterpolator:
    """Build a differentiable interpolator over a library's nodes.

    Parameters
    ----------
    library
        The grid to interpolate, normally already resampled onto the model grid.
    method
        ``"auto"`` (default) selects a cubic when the nodes form a complete box and
        barycentric interpolation when they do not. ``"linear"`` forces multilinear on a
        box, ``"cubic"`` forces the cubic, and ``"simplex"`` forces the scattered path even
        for a box (to measure what the box structure contributes). The cubic is
        Catmull-Rom along an axis of equal steps, and along an axis of unequal steps a
        Hermite cubic with the tangent of the parabola through each node and its
        neighbours (:class:`BoxInterpolator`); both are exact on linear data.

    Returns
    -------
    BoxInterpolator or SimplexInterpolator
        A callable pytree, safe to pass through ``jit`` as a traced model argument. For a
        library of at most 96 MB whose arrays are read-only, such as the result of
        :meth:`SpectralLibrary.resampled_to` on a grid of the Gaia RVS band, the
        interpolator is built once per method and the same object is returned afterwards.
        ``"auto"`` is the method it selects, so it shares that method's interpolator.
    """
    if method not in ("auto", "linear", "cubic", "simplex"):
        raise ValueError(f"method must be auto, linear, cubic or simplex; got {method!r}")
    if not library._is_immutable() or library._flux_bytes() > _KEPT_BYTES:
        return _build_interpolator(library, method)
    if method == "auto":
        method = "cubic" if library.axes() is not None else "simplex"
    kept = _kept(_INTERPOLATORS, library, dict)
    if method not in kept:
        kept[method] = _build_interpolator(library, method)
    return kept[method]


def _build_interpolator(
    library: SpectralLibrary, method: str
) -> BoxInterpolator | SimplexInterpolator:
    """The interpolator of :func:`library_interpolator`, built anew."""
    axes = None if method == "simplex" else library.axes()

    if axes is not None:
        order = np.lexsort(tuple(library.nodes[:, i] for i in reversed(range(len(axes)))))
        shape = tuple(a.size for a in axes)
        # Every ingest writes the nodes in this order already. Indexing by the identity
        # would copy each flux array once more before the copy into the device array.
        in_order = bool(np.array_equal(order, np.arange(order.size)))

        def arranged(values: np.ndarray) -> jax.Array:
            rows = values if in_order else values[order]
            return jnp.asarray(rows.reshape(*shape, library.n_pix))

        return BoxInterpolator(
            axes=tuple(jnp.asarray(a) for a in axes),
            normalized=arranged(library.normalized),
            log_continuum=arranged(library.log_continuum),
            cubic=method != "linear",
            uniform=tuple(_uniformly_spaced(a) for a in axes),
        )

    if method in ("linear", "cubic"):
        raise ValueError(
            f"method={method!r} needs a complete axis-product grid, but this library's "
            f"{library.n_nodes} nodes do not form one (its coverage is irregular). Use "
            "method='auto' or 'simplex'."
        )
    from scipy.spatial import Delaunay  # scipy ships with jax; imported here to keep it local

    origin = library.nodes.min(axis=0)
    span = np.maximum(library.nodes.max(axis=0) - origin, 1e-30)
    if library.nodes.shape[1] < 2:
        raise ValueError(
            "a one-label library is always a complete box; irregular coverage needs at "
            "least two label axes"
        )
    tri = Delaunay((library.nodes - origin) / span)
    # Published grids are lattices with pieces removed, and a lattice is the cospherical
    # configuration Qhull cannot triangulate uniquely: it emits zero-volume simplices whose
    # barycentric transform is NaN. Those cover no volume, so dropping them loses no domain,
    # while keeping them would give `argmax` a NaN spectrum to return. Joggling the input
    # would fix the degeneracy at the cost of moving the nodes, which would break exact node
    # reproduction.
    usable = ~np.isnan(tri.transform).any(axis=(1, 2))
    if not usable.any():
        raise ValueError(
            f"the Delaunay triangulation of these {library.n_nodes} nodes is entirely "
            "degenerate; the labels are probably collinear or duplicated"
        )
    return SimplexInterpolator(
        transform=jnp.asarray(tri.transform[usable]),
        simplices=jnp.asarray(tri.simplices[usable], dtype=jnp.int32),
        scale=jnp.asarray(span),
        origin=jnp.asarray(origin),
        normalized=jnp.asarray(library.normalized),
        log_continuum=jnp.asarray(library.log_continuum),
    )


# ---------------------------------------------------------------------------
# Measuring the interpolation error
# ---------------------------------------------------------------------------

_NODE_BLOCK = 16
"""Label points per evaluation in :func:`crossval_library`.

Each point of a batch gathers its whole stencil, 4^k spectra of the library, so one batch
of all the held-out nodes of a box of the BOSZ FGK shape (371) peaked at 0.44 MB per
pixel, about 9.7 GB on an optical grid of 22,000 pixels. In blocks of 16 the peak grows by
0.016 MB per pixel, most of it the predicted spectra and their errors (measured on
synthetic boxes of 500 to 8000 pixels)."""


@jax.jit
def _normalized_spectra(interpolator, points):
    """The normalized spectra of an interpolator at a batch of label points."""
    return jax.vmap(lambda point: interpolator(point)[0])(points)


@jax.jit
def _hull_margins(interpolator, points):
    """The hull margins of an interpolator at a batch of label points."""
    return jax.vmap(interpolator.hull_margin)(points)


def _in_node_blocks(function, interpolator, points) -> np.ndarray:
    """``function(interpolator, points)`` evaluated over blocks of the label points.

    The interpolator is an argument of the compiled function, not a constant of it, so one
    program serves every library of the same shapes. The last block is padded with copies
    of its last point to the length of the others, and the padding is dropped from the
    result. On the box path each point is evaluated as in one batch of all the points, bit
    for bit. On the barycentric path it agrees to rounding: jax 0.12.1 compiles the
    barycentric contraction differently for different batch sizes, which moves the last bit
    (2.2e-16 at a flux of 1, measured on the test grid), as does evaluating a point alone.
    """
    points = np.asarray(points, dtype=np.float64)
    n = points.shape[0]
    out = []
    for start in range(0, n, _NODE_BLOCK):
        block = points[start : start + _NODE_BLOCK]
        size = block.shape[0]
        if size < _NODE_BLOCK:
            block = np.concatenate([block, np.repeat(block[-1:], _NODE_BLOCK - size, axis=0)])
        out.append(np.asarray(function(interpolator, jnp.asarray(block)))[:size])
    return np.concatenate(out)


def crossval_library(library: SpectralLibrary, *, method: str = "auto", seed: int = 0) -> dict:
    """Measure interpolation error by holding nodes out and predicting them.

    The result indicates whether a library needs a learned emulator. For comparison, on a
    250 K / 0.5 dex FGK grid Mészáros & Allende Prieto (2013) report 0.051% for linear and
    0.031% for cubic flux interpolation, against roughly 0.1% for a Payne-style network. A
    library near those numbers does not require an emulator; a coarse, strongly non-linear
    grid may.

    For a complete box the held-out set is every other node along each axis, so the
    remaining grid has twice the spacing. This is a pessimistic proxy, since the fit
    interpolates on the full grid. For irregular coverage a random fifth of the nodes is held
    out and the triangulation rebuilt without them.

    Returns
    -------
    dict
        ``n_tested``, ``rms``, ``median``, ``p95``, ``max``, the fractional flux errors on
        the normalized spectra, plus ``spacing`` (``"doubled"`` or ``"scattered"``) and
        ``method``.

    References
    ----------
    Mészáros, Sz. & Allende Prieto, C. 2013, MNRAS, 430, 3285
    """
    axes = library.axes()
    if axes is not None and method != "simplex":
        keep_values = [a[::2] if a.size >= 5 else a for a in axes]
        keep = np.ones(library.n_nodes, dtype=bool)
        for i, values in enumerate(keep_values):
            keep &= np.isin(library.nodes[:, i], values)
        spacing = "doubled"
    else:
        rng = np.random.default_rng(seed)
        keep = np.ones(library.n_nodes, dtype=bool)
        keep[rng.choice(library.n_nodes, size=max(1, library.n_nodes // 5), replace=False)] = False
        spacing = "scattered"

    if keep.sum() < 4 or (~keep).sum() == 0:
        raise ValueError(
            f"library has too few nodes ({library.n_nodes}) to hold any out for cross-validation"
        )
    reduced = library.replace(
        nodes=library.nodes[keep],
        normalized=library.normalized[keep],
        log_continuum=library.log_continuum[keep],
    )
    interpolator = library_interpolator(reduced, method=method)

    test = np.flatnonzero(~keep)
    # Held-out nodes of a lattice are on facets of the reduced hull, at margin zero to
    # rounding. Without the tolerance the triangulation, and so the scipy build, would
    # determine which of them are counted, and n_tested and rms would change with it.
    margin = _in_node_blocks(_hull_margins, interpolator, library.nodes[test])
    inside = margin >= -HULL_MARGIN_TOL
    test = test[inside]
    if test.size == 0:
        raise ValueError("every held-out node fell outside the reduced grid; nothing to measure")
    predicted = _in_node_blocks(_normalized_spectra, interpolator, library.nodes[test])
    error = predicted - library.normalized[test]
    return {
        "n_tested": int(test.size),
        "rms": float(np.sqrt(np.mean(error**2))),
        "median": float(np.median(np.abs(error))),
        "p95": float(np.percentile(np.abs(error), 95)),
        "max": float(np.max(np.abs(error))),
        "spacing": spacing,
        "method": method,
    }


# ---------------------------------------------------------------------------
# Measuring the wavelength medium
# ---------------------------------------------------------------------------

_MEDIUM_LINES: tuple[tuple[str, float], ...] = (
    # Strong, isolated, and present in nearly every optical stellar spectrum.
    # Vacuum wavelengths in Angstrom; the air counterparts are derived with albireo's
    # converter, so a library that agrees with one disagrees with the other by ~1.5 A.
    ("H-delta", 4102.8991),
    ("H-gamma", 4341.6837),
    ("H-beta", 4862.6830),
    ("Mg b1", 5185.0479),
    ("Na D2", 5891.5833),
    ("H-alpha", 6564.6127),
)


def line_core_medium(
    wave, flux, *, window_angstrom: float = 3.0, decisive: float = 4.0
) -> dict[str, Any]:
    """Determine whether a spectrum is on the air or the vacuum scale, by measuring it.

    Locates the core of each strong line in range, refines it with a parabola through the
    three samples around the minimum, and compares the result against both conventions. The
    two differ by ~1.5 Angstrom in the optical while a correctly identified core is within
    a few hundredths, so the result is not marginal. BOSZ requires the measurement: the
    2017 release was vacuum throughout and the 2024 release is air above 200 nm, under one
    name (Bohlin et al. 2017; Mészáros et al. 2024).

    Parameters
    ----------
    wave, flux
        A spectrum covering at least two of the reference lines. Normalized or not.
    window_angstrom
        Half-width of the search window around each reference position.
    decisive
        Required ratio of the larger mean residual to the smaller. Below it an error is
        raised.

    Returns
    -------
    dict
        ``medium`` (``"air"`` or ``"vacuum"``), ``ratio``, ``n_lines``, and per-line
        ``residuals`` in Angstrom for both conventions.

    Raises
    ------
    ValueError
        If fewer than two reference lines are covered, or the result is not decisive; the
        medium must then be established another way.

    References
    ----------
    Bohlin, R. C., Mészáros, Sz., Fleming, S. W., et al. 2017, AJ, 153, 234
    Mészáros, Sz., Bohlin, R., Allende Prieto, C., et al. 2024, A&A, 688, A197
    """
    wave = np.asarray(wave, dtype=np.float64)
    flux = np.asarray(flux, dtype=np.float64)
    if wave.shape != flux.shape or wave.ndim != 1:
        raise ValueError("wave and flux must be 1-D arrays of the same length")

    residuals: dict[str, dict[str, float]] = {}
    for name, vac in _MEDIUM_LINES:
        air = float(vacuum_to_air(vac))
        # Search around the midpoint so neither convention is favoured by the window.
        center = 0.5 * (vac + air)
        lo = int(np.searchsorted(wave, center - window_angstrom))
        hi = int(np.searchsorted(wave, center + window_angstrom))
        if hi - lo < 5 or lo == 0 or hi >= wave.size:
            continue
        k = lo + int(np.argmin(flux[lo:hi]))
        if k <= 0 or k >= wave.size - 1:
            continue
        y0, y1, y2 = flux[k - 1], flux[k], flux[k + 1]
        denominator = y0 - 2.0 * y1 + y2
        shift = 0.5 * (y0 - y2) / denominator if denominator > 0 else 0.0
        measured = wave[k] + shift * (wave[k + 1] - wave[k - 1]) * 0.5
        residuals[name] = {"air": abs(measured - air), "vacuum": abs(measured - vac)}

    if len(residuals) < 2:
        raise ValueError(
            "need at least two reference lines in range to measure the wavelength medium; "
            f"the spectrum spans {wave[0]:.1f}-{wave[-1]:.1f} Angstrom and covered "
            f"{len(residuals)}. Declare the medium explicitly instead."
        )
    means = {m: float(np.mean([r[m] for r in residuals.values()])) for m in SUPPORTED_MEDIA}
    winner = min(means, key=means.__getitem__)
    loser = next(m for m in SUPPORTED_MEDIA if m != winner)
    ratio = means[loser] / max(means[winner], 1e-12)
    if ratio < decisive:
        raise ValueError(
            f"the wavelength medium is not decisive: mean line-core residual "
            f"{means['air']:.4f} A against air and {means['vacuum']:.4f} A against vacuum "
            f"(ratio {ratio:.1f} < {decisive}). The lines may be too broad, too blended, or "
            "too coarsely sampled to locate. Declare the medium explicitly."
        )
    return {
        "medium": winner,
        "ratio": float(ratio),
        "n_lines": len(residuals),
        "residuals": residuals,
    }


# ---------------------------------------------------------------------------
# Named libraries: registry, download, cache
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Library:
    """One named library: its coverage, its source, and its citation.

    ``version`` is a cache key, not the upstream's version. It is incremented whenever the
    build changes (a different band, a different node box, a fixed axis moved), because the
    cached ``.npz`` is named after it. Otherwise a stale cache would be reused.
    """

    name: str
    description: str
    source: str
    version: str
    wave_range: tuple[float, float]
    medium: str
    label_names: tuple[str, ...]
    axes: dict[str, Any]
    fixed: dict[str, Any]
    licence: str
    citation: str
    doi: str | None = None
    upstream_note: str = ""
    caveats: tuple[str, ...] = ()
    known_gaps: tuple[str, ...] = ()
    download_mb: float | None = None
    cache_mb: float | None = None


# The FGK box is the one Mészáros & Allende Prieto (2013) benchmarked interpolation on,
# 250 K in Teff and 0.5 dex in log g, so their measured 0.051% linear and 0.031% cubic apply
# to this grid directly. Verified against the archive listing on 2026-08-27: Teff runs
# 4000..7000 in exact 250 K steps there.
_BOSZ_FGK_AXES: dict[str, Any] = {
    "teff": [float(t) for t in range(4000, 7001, 250)],
    "logg": [3.0, 3.5, 4.0, 4.5, 5.0],
    "mh": [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5],
}
_BOSZ_FIXED: dict[str, Any] = {"alpha": 0.0, "carbon": 0.0, "vmicro": 2, "resolution": 20000}
# The same composition at the archive's sharpest broadened product. Verified against the
# archive index on 2026-10-19: of the boxes' nodes only the FGK gap below is unpublished, as
# at R = 20,000; the shards are 2.4-3.1 MB each, and the shared wavelength file 11.25 MB.
_BOSZ_FIXED_R50000: dict[str, Any] = {**_BOSZ_FIXED, "resolution": 50000}

# The hot box is one uniform 250 K axis from the top of the FGK box to 10,000 K, so the
# Catmull-Rom weights, which assume equal node spacing, are valid across the whole range.
# Verified against the archive listing on 2026-09-10: every one of these 364 nodes is
# published at a+0.00, c+0.00, v2, r20000, with no gap to fill and no node to drop.
# log g starts at 3.5 so that the MARCS half is plane-parallel throughout, the same geometry
# ATLAS9 uses, which removes the spherical-to-plane-parallel step of the FGK box from this one.
_BOSZ_HOT_AXES: dict[str, Any] = {
    "teff": [float(t) for t in range(7000, 10001, 250)],
    "logg": [3.5, 4.0, 4.5, 5.0],
    "mh": [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5],
}

# The cool box is the M-dwarf end below the FGK box: the secondaries of K and G primaries.
# BOSZ steps by 100 K below 4000 K; every second node is taken so that the axis is uniform,
# as the Catmull-Rom weights assume, and its top node is the bottom node of the FGK box.
# Verified against the archive on 2026-10-07 by one HEAD request per node: all 140 are
# published at a+0.00, c+0.00, v2, r20000, 185.4 MB in all. log g starts at 4.0 because the
# box is for dwarfs, which keeps every node plane-parallel.
_BOSZ_COOL_AXES: dict[str, Any] = {
    "teff": [3200.0, 3400.0, 3600.0, 3800.0, 4000.0],
    "logg": [4.0, 4.5, 5.0, 5.5],
    "mh": [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5],
}

# The late-B box continues the hot box from its top node, 10,000 K, to the top of the grid
# at 16,000 K. BOSZ steps by 250 K up to 12,000 K and by 500 K above it; every second node
# is taken below 12,000 K so that the axis is uniform, as the Catmull-Rom weights assume.
# log g 3.0 is the floor of the published grid above 12,000 K (log g 2.0 and 2.5 stop at
# 12,000 K), so the box is the largest rectangle the grid holds over 10,000-16,000 K at the
# [M/H] range of the other boxes. Every node is ATLAS9 ("ap"), so there is no seam. Verified
# against the archive on 2026-12-16 from the fourteen metallicity indexes under r20000/ and
# one HEAD request per node: all 455 are published at a+0.00, c+0.00, v2, r20000, with
# Last-Modified 2025-04-03 to 2025-04-07, 687.8 MB in all.
_BOSZ_LATEB_AXES: dict[str, Any] = {
    "teff": [float(t) for t in range(10000, 16001, 500)],
    "logg": [3.0, 3.5, 4.0, 4.5, 5.0],
    "mh": [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5],
}

# The BSTAR2006 box is the largest rectangle of the solar, 2 km/s set (Lanz & Hubeny 2007).
# Its lower log g edge rises from 1.75 at 15,000 K to 3.00 at 29,000 and 30,000 K, and its
# upper edge is 4.75 throughout, so log g 3.00-4.75 is complete at every temperature.
# Verified on 2026-12-17 from the member list of BGvispec_v2.tar: 163 models, each with its
# spectrum (.vis.7) and continuum (.vis.17), and all 128 nodes of this box among them.
_TLUSTY_BSTAR_AXES: dict[str, Any] = {
    "teff": [float(t) for t in range(15000, 30001, 1000)],
    "logg": [3.0 + 0.25 * i for i in range(8)],
}
# One composition: BG is the solar set (Grevesse & Sauval 1998, He/H = 0.1 by number).
# The intrinsic spectra are convolved here to the resolving power of the BOSZ entries.
_TLUSTY_BSTAR_FIXED: dict[str, Any] = {
    "mh": 0.0,
    "composition": "BG",
    "vmicro": 2,
    "resolution": 20000,
}


@dataclass(frozen=True)
class _PinnedArchive:
    """One upstream archive file, fixed by its size and SHA-256."""

    url: str
    n_bytes: int
    sha256: str


# The authors' site has served no grid since at least May 2026: tlusty.oca.eu answered 403
# and 404 on 2026-12-17, and the URLs printed in the papers redirect to it or no longer
# resolve. The copy fetched is the Internet Archive's capture of 2020-12-29, whose id_ form
# returns the original bytes (original Last-Modified 2015-09-23). The size and the digest
# pin those bytes, measured on the copy downloaded on 2026-12-17, so that a changed capture
# is refused rather than ingested.
_TLUSTY_ARCHIVES: dict[tuple[str, int], _PinnedArchive] = {
    ("BG", 2): _PinnedArchive(
        url="https://web.archive.org/web/20201229054924id_/"
        "http://tlusty.oca.eu/Tlusty2002/database/BGvispec_v2.tar",
        n_bytes=359_065_600,
        sha256="bc26fd04d3a6016ecd0abef54951c3fccd82cdd26d9643eb60830cf99bb1c37b",
    ),
}

_BOSZ_COOL_CAVEATS = (
    "The temperature axis has every second BOSZ node (200 K where the grid has 100 K), so "
    "the interpolation error measured by Meszaros & Allende Prieto (2013) on 250 K does "
    "not transfer; molecular bands change faster with temperature here than atomic lines "
    "do in the FGK box. crossval_library measures it on a build.",
    "Below about 3800 K the band holds TiO absorption as well as the Ca II triplet, and "
    "the pseudo-continuum is not a continuum. The light ratio of a pair with one such star "
    "rests on log_continuum, which is the model's true continuum.",
    "Microturbulence is pinned at 2 km/s, as in the other boxes.",
    "Everything is LTE with MARCS plane-parallel atmospheres. The cores of the Ca II "
    "triplet of an active M dwarf are filled by chromospheric emission that no node has.",
)

_BOSZ_CAVEATS = (
    "MARCS switches geometry inside the log g axis: spherical below log g 3.5, "
    "plane-parallel at and above it. That is the upstream's own arrangement, confirmed "
    "against the archive listing, but it means interpolating across log g 3.5 crosses a "
    "change of model geometry as well as of gravity.",
    "Microturbulence is pinned at 2 km/s. BOSZ offers 0, 1, 2 and 4, and fixing it silently "
    "is a documented way to bias [M/H]; the fit reports it as an assumption rather than "
    "hiding it.",
)

# Confirmed against the archive listing on 2026-08-27: this one model is absent while every
# carbon-varied version of it is present, so it is a gap in the published calculation rather
# than a naming error here. The node is filled by linear interpolation along [M/H] between
# its published neighbours at -1.0 and -0.5 (D62), so that the grid is a complete box and
# the cubic interpolant applies. The library's metadata names it.
_BOSZ_GAPS = (
    "Teff 5750 K, log g 3.0, [M/H] -0.75 is not published (a+0.00, c+0.00, v2); filled by "
    "linear interpolation along [M/H] between its neighbours at -1.0 and -0.5.",
)

_BOSZ_RECOMPUTE_NOTE = (
    "BOSZ 2024 was recomputed on 2025-09-25 to correct the hydrogen lines and the OH+ band "
    "strength. Anything cached before that date is the earlier calculation."
)

# Both R = 50,000 entries state this. The numbers follow from sigma_lib = 2.546 km/s and the
# grid compensation of the epoch comparison (docs/math.md 9.2a), which is floored where
# dv > sqrt(6/5) sigma_q and approximate where dv > sigma_q.
_BOSZ_R50000_CAVEAT = (
    "The spectra are broadened to R = 50,000, a Gaussian sigma of 2.55 km/s, so they are "
    "sharper than an instrument only below that resolving power. HARPS, ESPRESSO and most APF "
    "exposures are sharper than this library, and the label fit smooths their epochs to it "
    "(Fit.match_labels with smoothing=, D74). Above R = 35,700 the width the epoch operator "
    "still applies, sqrt(sigma_inst^2 - sigma_lib^2), is below 2.5 km/s, and the model grid "
    "must be finer than that width for the grid compensation to be exact: dv below 1.3 km/s "
    "for PEPSI at R = 44,300, whose width is 1.33 km/s."
)

# Both RVS entries state this, and they must state the same thing: this is the only band in
# which the library's air scale is compared with a vacuum-scale instrument.
_BOSZ_RVS_MEDIUM_CAVEAT = (
    "Gaia publishes RVS spectra on the vacuum scale and this library is air. Convert with "
    "SpectralLibrary.in_medium('vacuum') before comparing the two."
)

_BOSZ_HOT_CAVEATS = (
    "The box crosses the MARCS/ATLAS9 boundary between 8000 and 8250 K. Below it the "
    "spectra come from MARCS atmospheres on the Grevesse et al. (2007) solar scale; above "
    "it from ATLAS-APOGEE ATLAS9 on the Asplund et al. (2005) scale. Meszaros et al. "
    "(2024, Sect. 3.4) measure the two families as differing by about half a percent in "
    "flux between 350 and 1000 nm at 8000 K, and offer no recommendation on interpolating "
    "across the seam. A cubic stencil spanning 7750 to 8500 K mixes the two codes into one "
    "tangent, so a temperature within one grid step of 8125 K rests on that assumption.",
    "The atmospheres either side of the seam were built at different microturbulence: "
    "1 km/s for MARCS plane-parallel, 2 km/s for ATLAS9, while the synthesis on both is "
    "fixed here at 2 km/s. The inconsistency between structure and synthesis is therefore "
    "present below 8000 K and absent above it.",
    "Everything is LTE. The paper stops the grid at 16,000 K for want of NLTE in ATLAS9 "
    "and gives no estimate of the LTE error below it, so for the A stars in this box the "
    "size of that error is unquantified rather than small.",
    "Above about 8000 K the Ca II triplet weakens and the Paschen series carries the band. "
    "Five Paschen members lie in 8460-8700 Angstrom, and P15 at 8545 A and P13 at 8665 A "
    "sit within 3.3 A of Ca II 8542 and 8662. A velocity measured from this band above "
    "8000 K is a hydrogen-line velocity with a calcium blend, not a metal-line velocity.",
    "Meszaros et al. (2024, Sect. 4.1) report BOSZ 2017 to 2024 flux changes of 10 to 15 "
    "percent near the Paschen jump at 850 to 900 nm above 10,000 K. The normalized flux is "
    "far less affected than the continuum, but log_continuum in this band is "
    "version-sensitive at the top of the box, and it is log_continuum that sets the "
    "light ratio.",
    # Measured on the archive index on 2026-09-10: the 364 shards of this box have
    # Last-Modified 2025-04-03 to 2025-05-25, while their directories were rewritten
    # 2025-09-24 to 2025-10-03.
    "The archive's shards for this box carry Last-Modified dates of April and May 2025, "
    "before the 2025-09-25 recomputation named in the upstream note, so whether the "
    "hydrogen-line correction reached them is not established. That correction replaced an "
    "eight-level hydrogen atom, which carries no transition from n >= 9, and n >= 9 is the "
    "crowded end of the Paschen series inside this band. Check a build on the high Paschen "
    "members before trusting the band above 8000 K.",
)

# Shared by both late-B entries. The band-specific statements follow.
_BOSZ_LATEB_CAVEATS = (
    "Everything is LTE: ATLAS9 atmospheres and spectra synthesized with Synspec through "
    "Synple (Meszaros et al. 2024, Sect. 3.1). The paper stops the grid at 16,000 K for "
    "want of NLTE in ATLAS9 and gives no estimate of the LTE error below it. A Teff or "
    "log g fitted with this box is an LTE label, not a stellar parameter of the quality a "
    "non-LTE analysis of a B star gives. Published non-LTE studies at these temperatures "
    "find the hydrogen wings close to LTE at log g of 3.5 and above, with LTE placing "
    "log g slightly high, and find the metal and helium lines named in the band caveats "
    "biased.",
    # Measured by scripts/bosz_lateb_checks.py on the builds of 2026-12-16.
    "The temperature axis takes every second published node below 12,000 K (500 K where "
    "the grid has 250 K), so that the axis is uniform. The interpolation errors that "
    "Meszaros & Allende Prieto (2013) measured on 250 K steps do not transfer. "
    "crossval_library at the doubled spacing of 1000 K gives an rms error in normalized "
    "flux of 0.21% in the RVS band and 0.093% in the optical for the cubic (0.30% and "
    "0.15% for the linear), largest at 10,000-11,000 K, where the metal lines still "
    "change fastest with temperature.",
    "Microturbulence is pinned at 2 km/s, the value the ATLAS9 atmospheres were computed "
    "with, so structure and synthesis agree. Helium is not an axis of the grid, so a "
    "helium-rich or helium-weak star is outside it.",
    # Measured by scripts/tlusty_bstar2006_checks.py --cross-fits on the builds of
    # 2026-12-17: the non-LTE spectra at 15,000 K and log g 3.0-4.5 fitted with this box.
    "At 15,000 and 16,000 K the box overlaps the non-LTE entries tlusty-bstar2006-*. "
    "Their spectra at 15,000 K and log g 3.0-4.5, fitted with this box (an additive "
    "Chebyshev of order 2, no rotation), come out 0.19-0.28 dex high in log g and 350 K "
    "to the top of the box hot in the optical, and 746-2163 K cool in the RVS band. The "
    "comparison does not separate non-LTE from the two families' other differences "
    "(codes, atomic data, solar mixture), but it bounds what the choice of grid does to "
    "the labels at the top of this box. From 15,000 K up, prefer the TLUSTY entries.",
    # Measured on the archive index on 2026-12-16: the 455 shards of this box have
    # Last-Modified 2025-04-03 to 2025-04-07. The defects are those of the HLSP README
    # (known issues of 2024 Oct. 25, update of 2025 Sept. 24).
    "The archive's shards for this box carry Last-Modified dates of 3 to 7 April 2025, "
    "earlier than the recomputation the upstream note names. The two defects that "
    "recomputation corrected, hydrogen lines missing beyond 5.8 micron and OH+ in models "
    "below 6500 K, reach neither the bands nor the temperatures of this box, so the date "
    "does not bear on it; that the served spectra equal the recomputed ones byte for byte "
    "is not established.",
)

_TLUSTY_BSTAR_CAVEATS = (
    "Source. The authors' site (tlusty.oca.eu) has served no grid since at least May "
    "2026. The archive file is fetched from the Internet Archive's capture of 2020-12-29, "
    "which is not a distribution channel the authors maintain; its size and SHA-256 are "
    "pinned, so a changed capture is refused rather than ingested.",
    "Terms. The TLUSTY copyright page (Hubeny & Lanz) allows non-commercial, not-for-profit "
    "use and forbids redistribution without prior authorization. It is written for the "
    "codes; no separate statement for the grids was found. albireo does not redistribute "
    "the grid: each machine downloads it. Do not share the raw archive or the built cache "
    "outside the group that uses it without the authors' permission.",
    "Physics. Non-LTE, line-blanketed, plane-parallel and hydrostatic atmospheres (TLUSTY "
    "201) with spectra from SYNSPEC 48 (Lanz & Hubeny 2007). There is no wind, so stars "
    "whose lines are shaped by one (supergiants, emission-line stars) are outside the "
    "model; the box stops at log g 3.0. One composition: solar (Grevesse & Sauval 1998) "
    "with He/H = 0.1 by number and a microturbulence of 2 km/s, so [M/H] must be Fixed at "
    "0 in a fit and a helium-enriched star is fitted with the wrong helium lines.",
    "Resolution. The upstream spectra are intrinsic (lambda/dlambda about 270,000, "
    "irregularly sampled). The ingest normalizes each by its continuum file, convolves it "
    "with a Gaussian of FWHM lambda/20,000 and samples it at the pixel density of the BOSZ "
    "R = 20,000 products, so the library declares the same resolving power as the BOSZ "
    "entries. The continuum is the upstream Eddington flux H_lambda, the quantity the BOSZ "
    "2024 continuum also gives, so light ratios between the two families are consistent.",
)
_TLUSTY_UPSTREAM_NOTE = (
    "BSTAR2006 was released in 2007 and has not been recomputed. NLTE-OBGRID (Bohlin et "
    "al. 2022, MAST, CC BY 4.0) re-synthesized its atmospheres with SYNSPEC at R = 5000 "
    "in vacuum; it is not used here because that resolution is below the Gaia RVS's."
)
# Measured by scripts/tlusty_bstar2006_checks.py --cross-fits on the builds of 2026-12-17;
# the line depths at log g 4.0, the comparison with bosz2024-lateb-* at [M/H] 0.
_TLUSTY_BSTAR_OPTICAL_CAVEATS = (
    "crossval_library at doubled spacing (2000 K, 0.5 dex) gives an rms error in "
    "normalized flux of 0.075% for the cubic (0.11% for the linear), 0.020-0.041% per "
    "held-out temperature from 15,000 to 21,000 K and 0.22% at 29,000 K. The largest "
    "error, 9.7%, is in the core of He I 6678 at 29,000 K and log g 3.25, the hot, low-"
    "gravity corner of the box, where the lines change fastest with the labels.",
    "The Balmer wings stay 1% below the continuum out to 34-42 Angstrom from H-delta to "
    "H-alpha at 15,000 K and 18.6-19.5 Angstrom at 30,000 K (log g 4.0). "
    "Fit.renormalize_epochs at its default knots of 12 Angstrom follows wings of that "
    "width (measured on the late-B BOSZ box, whose caveats give the numbers); renormalize "
    "with knots wider than the wings, or not at all.",
    "Against the LTE box bosz2024-lateb-r20000 at 15,000 and 16,000 K (log g 3.0-4.5, "
    "[M/H] 0) the normalized spectra differ by 0.79-1.17% rms. The He I lines are stronger"
    " here: at 15,000 K and log g 4.0 the central depth of He I 5876 is 0.47 against 0.33 "
    "in LTE, that of He I 6678 0.34 against 0.22, and that of Mg II 4481 0.58 against "
    "0.49. Fitted with this entry (an additive Chebyshev of order 2, no rotation), the LTE"
    " spectra at 16,000 K and log g 3.5-4.5 come out 0.22-0.27 dex low in log g, with Teff"
    " at 15,000-15,215 K, at or near the bottom of this box. The comparison does not "
    "separate non-LTE from the families' other differences (codes, atomic data, solar "
    "mixture). The continuum here is 0.95-0.97 of the BOSZ one in this band.",
)
_TLUSTY_BSTAR_RVS_CAVEATS = (
    "crossval_library at doubled spacing (2000 K, 0.5 dex) gives an rms error in "
    "normalized flux of 0.061% for the cubic (0.093% for the linear), 0.033-0.086% per "
    "held-out temperature from 15,000 to 28,000 K and 0.15% at 29,000 K; the largest error"
    " is 2.3%.",
    "The Paschen series fills the band. At log g 4.0 no pixel of it is within 1% of the "
    "continuum at 15,000, 18,000, 20,000, 25,000 or 30,000 K, and the flux between "
    "neighbouring members peaks at 0.94-0.98 at 15,000 K. From 15,000 to 30,000 K the "
    "depth of Ca II 8542 falls from 0.22 to 0.04 and that of P13 from 0.21 to 0.07. Ca is "
    "not among the explicit, non-LTE species of BSTAR2006 (Lanz & Hubeny 2007, Sect. 3: H,"
    " He, C, N, O, Ne, Mg, Al, Si, S and Fe), so the Ca II triplet here does not carry the"
    " overionization of Ca II that Sitnova et al. (2018) find in non-LTE.",
    "Against the LTE box bosz2024-lateb-rvs at 15,000 and 16,000 K (log g 3.0-4.5, [M/H] "
    "0) the normalized spectra differ by 2.5-3.0% rms: the band absorbs more here (mean "
    "depth 5.8-6.9% against 3.4-4.4%), and at 15,000 K and log g 4.0 P13 has a central "
    "depth of 0.21 against 0.18 and Ca II 8542 0.22 against 0.18. Fitted with this entry "
    "(an additive Chebyshev of order 2, no rotation), the LTE spectra at 16,000 K come out"
    " 95-1152 K hot, and these spectra at 15,000 K fitted with the LTE box 746-2163 K "
    "cool. The continuum here is 0.97-0.99 of the BOSZ one in this band.",
    "The air scale cannot be measured in this band, which holds no isolated reference "
    "line. It is checked at every build of the optical entry from the same archive, and "
    "the Paschen minima of the upstream spectra lie within 0.05 Angstrom of their air "
    "wavelengths (measured on BG15000g200v2.vis.7).",
)

# Measured by scripts/bosz_lateb_checks.py at log g 4.0 and [M/H] 0 on the build of
# 2026-12-16; the band is albireo's RVS_BAND, 8460-8700 Angstrom in vacuum. The closed loop
# by scripts/bosz_lateb_closed_loop.py (--band rvs, with --signal and --truth-start).
_BOSZ_LATEB_PASCHEN_CAVEAT = (
    "In the RVS band the Paschen series carries the spectrum at these temperatures. From "
    "10,000 to 16,000 K the depth of Ca II 8542 falls from 0.45 to 0.16 while P13 and P12 "
    "keep depths of 0.28 to 0.16 and 0.33 to 0.20, and Ca II 8498, 8542 and 8662 lie within "
    "4.5 Angstrom of P16, P15 and P13, so a velocity from this band is a hydrogen-line "
    "velocity. The Stark-broadened wings of the members meet: at 10,000, 12,000, 14,000 "
    "and 16,000 K and log g 4.0 no pixel of RVS_BAND is within 1% of the continuum, the "
    "flux between neighbouring members peaks at 0.96 to 0.99, and the band's mean depth "
    "is 8.6% at 10,000 K and 4.7% at 16,000 K. A continuum normalization or an additive "
    "nuisance on the scale of the band therefore removes part of the wings, which carry "
    "log g. Above about 9000 K Ca II is overionized in non-LTE (Sitnova et al. 2018), so "
    "the LTE triplet is too strong at a given abundance and an [M/H] that follows it comes "
    "out low; in Gaia DR3 a mismatch in the Ca II to Paschen ratio of the templates moved "
    "hot-star velocities by about -20 km/s before it was corrected (Blomme et al. 2023). "
    "In a closed loop on three simulated pairs from this box (12,300 to 15,800 K, v sin i "
    "100 to 250 km/s, K of 100 to 152 km/s) in the DR4 epoch product at S/N 80 with 36 "
    "transits, none was disentangled: the broad hydrogen profiles of the two stars largely "
    "cancel in the composite as they move in antiphase, a static model misfits the "
    "noise-free epochs by a chi-square of only 708 to 3995 over 34,560 samples, and for "
    "one pair the posterior prefers a single static spectrum to the true orbit."
)

# Widths measured by scripts/bosz_lateb_checks.py at log g 4.0 and [M/H] 0 on the build of
# 2026-12-16; the effect of renormalize_epochs by scripts/bosz_lateb_closed_loop.py
# (--band optical --renormalize, systems S1 started at the truth and S2).
_BOSZ_LATEB_BALMER_CAVEAT = (
    "The Balmer wings are wide at these temperatures: H-delta to H-alpha stay 1% below the "
    "continuum out to 31-37 Angstrom from their centres at 16,000 K and 47-63 Angstrom at "
    "10,000 K, and 5% below it out to 14-16 and 27-34 Angstrom. A continuum correction "
    "with knots closer than that follows the wings. In a closed loop on two simulated "
    "late-B pairs at 4280-4520 Angstrom and R = 10,000, Fit.renormalize_epochs applied to "
    "exactly normalized epochs at its default knots of 12 Angstrom moved the fitted log g "
    "up to 0.205 dex from the truth, against at most 0.013 dex without it; excluding "
    "H-gamma to 50 Angstrom still left 0.090 dex, and knots every 100 Angstrom left at "
    "most 0.008 dex. Renormalize such epochs with knots wider than the wings, or not at "
    "all. Among the other lines of the range, He I 4026 and 4471 are close to "
    "LTE, while He I 5876 and 6678 cannot be reproduced in LTE from about 15,000 K "
    "(Przybilla et al. 2011; Bayazitov et al. 2026); Mg II 4481 is stronger in non-LTE, "
    "with abundance corrections of -0.16 to -0.36 dex at 10,400 to 17,500 K (Alexeeva et "
    "al. 2018); and the non-LTE corrections of Si II 6347 and 6371 change sign near "
    "13,000 to 14,000 K (Mashonkina 2020). A fit that lets these lines carry [M/H] or Teff "
    "inherits their bias."
)

_LIBRARIES: dict[str, _Library] = {
    "bosz2024-fgk-r20000": _Library(
        name="bosz2024-fgk-r20000",
        description="BOSZ 2024 (MARCS) FGK optical, R = 20,000, 4000-7000 Angstrom",
        source="bosz2024",
        version="2",
        wave_range=(4000.0, 7000.0),
        medium="air",
        label_names=("teff", "logg", "mh"),
        axes=_BOSZ_FGK_AXES,
        fixed=_BOSZ_FIXED,
        licence="CC BY 4.0",
        citation="Meszaros et al. 2024, A&A 688, A197 (arXiv:2407.10872)",
        doi="10.17909/T95G68",
        upstream_note=_BOSZ_RECOMPUTE_NOTE,
        caveats=_BOSZ_CAVEATS,
        known_gaps=_BOSZ_GAPS,
        # Measured on the built files on 2026-09-10.
        download_mb=621.0,
        cache_mb=51.0,
    ),
    "bosz2024-fgk-rvs": _Library(
        name="bosz2024-fgk-rvs",
        description="BOSZ 2024 (MARCS) FGK in the Gaia RVS band, R = 20,000, 8350-8850 Angstrom",
        source="bosz2024",
        version="2",
        wave_range=(8350.0, 8850.0),
        medium="air",
        label_names=("teff", "logg", "mh"),
        axes=_BOSZ_FGK_AXES,
        fixed=_BOSZ_FIXED,
        licence="CC BY 4.0",
        citation="Meszaros et al. 2024, A&A 688, A197 (arXiv:2407.10872)",
        doi="10.17909/T95G68",
        upstream_note=_BOSZ_RECOMPUTE_NOTE,
        caveats=(*_BOSZ_CAVEATS, _BOSZ_RVS_MEDIUM_CAVEAT),
        known_gaps=_BOSZ_GAPS,
        # Measured on the built files on 2026-09-10.
        download_mb=621.0,
        cache_mb=5.1,
    ),
    "bosz2024-fgk-r50000": _Library(
        name="bosz2024-fgk-r50000",
        description="BOSZ 2024 (MARCS) FGK optical, R = 50,000, 4000-7000 Angstrom",
        source="bosz2024",
        version="1",
        wave_range=(4000.0, 7000.0),
        medium="air",
        label_names=("teff", "logg", "mh"),
        axes=_BOSZ_FGK_AXES,
        fixed=_BOSZ_FIXED_R50000,
        licence="CC BY 4.0",
        citation="Meszaros et al. 2024, A&A 688, A197 (arXiv:2407.10872)",
        doi="10.17909/T95G68",
        upstream_note=_BOSZ_RECOMPUTE_NOTE,
        caveats=(*_BOSZ_CAVEATS, _BOSZ_R50000_CAVEAT),
        known_gaps=_BOSZ_GAPS,
        # The download is the sum of the archive's file sizes on 2026-10-19, the wavelength
        # file included; the cache is the built file, measured the same day.
        download_mb=1370.6,
        cache_mb=112.5,
    ),
    "bosz2024-hot-r20000": _Library(
        name="bosz2024-hot-r20000",
        description=(
            "BOSZ 2024 (MARCS + ATLAS9) A and early-F optical, R = 20,000, 4000-7000 Angstrom"
        ),
        source="bosz2024",
        version="1",
        wave_range=(4000.0, 7000.0),
        medium="air",
        label_names=("teff", "logg", "mh"),
        axes=_BOSZ_HOT_AXES,
        fixed=_BOSZ_FIXED,
        licence="CC BY 4.0",
        citation="Meszaros et al. 2024, A&A 688, A197 (arXiv:2407.10872)",
        doi="10.17909/T95G68",
        upstream_note=_BOSZ_RECOMPUTE_NOTE,
        caveats=_BOSZ_HOT_CAVEATS,
        known_gaps=(),
        download_mb=532.0,
        cache_mb=41.0,
    ),
    "bosz2024-hot-r50000": _Library(
        name="bosz2024-hot-r50000",
        description=(
            "BOSZ 2024 (MARCS + ATLAS9) A and early-F optical, R = 50,000, 4000-7000 Angstrom"
        ),
        source="bosz2024",
        version="1",
        wave_range=(4000.0, 7000.0),
        medium="air",
        label_names=("teff", "logg", "mh"),
        axes=_BOSZ_HOT_AXES,
        fixed=_BOSZ_FIXED_R50000,
        licence="CC BY 4.0",
        citation="Meszaros et al. 2024, A&A 688, A197 (arXiv:2407.10872)",
        doi="10.17909/T95G68",
        upstream_note=_BOSZ_RECOMPUTE_NOTE,
        caveats=(*_BOSZ_HOT_CAVEATS, _BOSZ_R50000_CAVEAT),
        known_gaps=(),
        # The download is the sum of the archive's file sizes on 2026-10-19, the wavelength
        # file included; the cache is the built file, measured the same day.
        download_mb=1139.9,
        cache_mb=93.1,
    ),
    "bosz2024-hot-rvs": _Library(
        name="bosz2024-hot-rvs",
        description=(
            "BOSZ 2024 (MARCS + ATLAS9) A and early-F in the Gaia RVS band, "
            "R = 20,000, 8350-8850 Angstrom"
        ),
        source="bosz2024",
        version="1",
        wave_range=(8350.0, 8850.0),
        medium="air",
        label_names=("teff", "logg", "mh"),
        axes=_BOSZ_HOT_AXES,
        fixed=_BOSZ_FIXED,
        licence="CC BY 4.0",
        citation="Meszaros et al. 2024, A&A 688, A197 (arXiv:2407.10872)",
        doi="10.17909/T95G68",
        upstream_note=_BOSZ_RECOMPUTE_NOTE,
        caveats=(*_BOSZ_HOT_CAVEATS, _BOSZ_RVS_MEDIUM_CAVEAT),
        known_gaps=(),
        # The two hot entries share their raw shards, so building the second after the
        # first requires no download.
        download_mb=532.0,
        cache_mb=4.0,
    ),
    "bosz2024-lateb-r20000": _Library(
        name="bosz2024-lateb-r20000",
        description=(
            "BOSZ 2024 (ATLAS9, LTE) late-B optical, R = 20,000, 4000-7000 Angstrom, "
            "10,000-16,000 K"
        ),
        source="bosz2024",
        version="1",
        wave_range=(4000.0, 7000.0),
        medium="air",
        label_names=("teff", "logg", "mh"),
        axes=_BOSZ_LATEB_AXES,
        fixed=_BOSZ_FIXED,
        licence="CC BY 4.0",
        citation="Meszaros et al. 2024, A&A 688, A197 (arXiv:2407.10872)",
        doi="10.17909/T95G68",
        upstream_note=_BOSZ_RECOMPUTE_NOTE,
        caveats=(*_BOSZ_LATEB_CAVEATS, _BOSZ_LATEB_BALMER_CAVEAT),
        known_gaps=(),
        # The download is the sum of the archive's file sizes on 2026-12-16; the cache is
        # the built file, measured the same day.
        download_mb=687.8,
        cache_mb=51.4,
    ),
    "bosz2024-lateb-rvs": _Library(
        name="bosz2024-lateb-rvs",
        description=(
            "BOSZ 2024 (ATLAS9, LTE) late-B in the Gaia RVS band, R = 20,000, "
            "8350-8850 Angstrom, 10,000-16,000 K"
        ),
        source="bosz2024",
        version="1",
        wave_range=(8350.0, 8850.0),
        medium="air",
        label_names=("teff", "logg", "mh"),
        axes=_BOSZ_LATEB_AXES,
        fixed=_BOSZ_FIXED,
        licence="CC BY 4.0",
        citation="Meszaros et al. 2024, A&A 688, A197 (arXiv:2407.10872)",
        doi="10.17909/T95G68",
        upstream_note=_BOSZ_RECOMPUTE_NOTE,
        caveats=(*_BOSZ_LATEB_CAVEATS, _BOSZ_LATEB_PASCHEN_CAVEAT, _BOSZ_RVS_MEDIUM_CAVEAT),
        known_gaps=(),
        # The two late-B entries share their raw shards, and the 28 at 10,000 K and
        # log g 3.5-5.0 are those of the hot box.
        download_mb=687.8,
        cache_mb=4.9,
    ),
    "bosz2024-cool-rvs": _Library(
        name="bosz2024-cool-rvs",
        description=(
            "BOSZ 2024 (MARCS) M dwarfs in the Gaia RVS band, R = 20,000, 8350-8850 Angstrom"
        ),
        source="bosz2024",
        version="1",
        wave_range=(8350.0, 8850.0),
        medium="air",
        label_names=("teff", "logg", "mh"),
        axes=_BOSZ_COOL_AXES,
        fixed=_BOSZ_FIXED,
        licence="CC BY 4.0",
        citation="Meszaros et al. 2024, A&A 688, A197 (arXiv:2407.10872)",
        doi="10.17909/T95G68",
        upstream_note=_BOSZ_RECOMPUTE_NOTE,
        caveats=(*_BOSZ_COOL_CAVEATS, _BOSZ_RVS_MEDIUM_CAVEAT),
        known_gaps=(),
        # The download is the sum of the archive's file sizes on 2026-10-07; the cache is
        # the built file.
        download_mb=185.0,
        cache_mb=1.6,
    ),
    "tlusty-bstar2006-r20000": _Library(
        name="tlusty-bstar2006-r20000",
        description=(
            "TLUSTY BSTAR2006 (non-LTE) solar B stars, optical, R = 20,000, "
            "4000-7000 Angstrom, 15,000-30,000 K"
        ),
        source="tlusty-bstar2006",
        version="1",
        wave_range=(4000.0, 7000.0),
        medium="air",
        label_names=("teff", "logg"),
        axes=_TLUSTY_BSTAR_AXES,
        fixed=_TLUSTY_BSTAR_FIXED,
        licence=(
            "Non-commercial, not-for-profit use; no redistribution without the authors' "
            "prior authorization (TLUSTY copyright page, Hubeny & Lanz)"
        ),
        citation="Lanz & Hubeny 2007, ApJS 169, 83 (arXiv:astro-ph/0611891)",
        doi=None,
        upstream_note=_TLUSTY_UPSTREAM_NOTE,
        caveats=(*_TLUSTY_BSTAR_CAVEATS, *_TLUSTY_BSTAR_OPTICAL_CAVEATS),
        known_gaps=(),
        # The download is the archive file; the cache is the built file, measured on
        # 2026-12-17.
        download_mb=359.1,
        cache_mb=15.0,
    ),
    "tlusty-bstar2006-rvs": _Library(
        name="tlusty-bstar2006-rvs",
        description=(
            "TLUSTY BSTAR2006 (non-LTE) solar B stars in the Gaia RVS band, R = 20,000, "
            "8350-8850 Angstrom, 15,000-30,000 K"
        ),
        source="tlusty-bstar2006",
        version="1",
        wave_range=(8350.0, 8850.0),
        medium="air",
        label_names=("teff", "logg"),
        axes=_TLUSTY_BSTAR_AXES,
        fixed=_TLUSTY_BSTAR_FIXED,
        licence=(
            "Non-commercial, not-for-profit use; no redistribution without the authors' "
            "prior authorization (TLUSTY copyright page, Hubeny & Lanz)"
        ),
        citation="Lanz & Hubeny 2007, ApJS 169, 83 (arXiv:astro-ph/0611891)",
        doi=None,
        upstream_note=_TLUSTY_UPSTREAM_NOTE,
        caveats=(*_TLUSTY_BSTAR_CAVEATS, *_TLUSTY_BSTAR_RVS_CAVEATS),
        known_gaps=(),
        # The two entries share the archive file.
        download_mb=359.1,
        cache_mb=1.8,
    ),
    "pollux-ob-smc24": _Library(
        name="pollux-ob-smc24",
        description="POLLUX OB-SMC-24 (CMFGEN) SMC OB stars, 3850-4650 Angstrom",
        source="pollux",
        version="1",
        wave_range=(3850.0, 4650.0),
        medium="unverified",
        label_names=("teff", "logg"),
        axes={"teff": None, "logg": None},
        fixed={"mh": -0.73},
        licence="CC BY 4.0",
        citation="Palacios et al. 2010, A&A 516, A13 (POLLUX database)",
        doi=None,
        upstream_note=(
            "POLLUX serves its collections through a form that posts to /download/, so there "
            "is no stable URL to fetch and no automatic path. Download the 629 MB OB-SMC-24 "
            "archive by hand from https://pollux.oreme.org/ and pass it to ingest_pollux()."
        ),
        caveats=(
            "[M/H] is fixed at -0.73 (0.19 Z_sun, the value BLOeM adopts for the SMC). It is "
            "not a fitted axis in this regime, and the fit requires mh to be Fixed.",
            "Coverage starts at 23,000 K, so early-B stars below that are absent. The PoWR "
            "SMC-OB grids span 15-50 kK and are the intended complement.",
            "The wavelength medium is undocumented upstream, so ingest_pollux() measures it "
            "with line_core_medium() instead of assuming one.",
        ),
        download_mb=629.0,
        cache_mb=120.0,
    ),
}

_BOSZ_ROOT = "https://archive.stsci.edu/hlsps/bosz/bosz2024"


def library_names() -> list[str]:
    """Names accepted by :func:`fetch_library`."""
    return sorted(_LIBRARIES)


def library_info(name: str) -> dict[str, Any]:
    """The registry entry for one library, without downloading it.

    It includes the licence, the citation, the node box, the pinned axes, the download and
    cache sizes, and the caveats that should accompany any number the library produces.
    """
    lib = _lookup_library(name)
    return {
        "name": lib.name,
        "description": lib.description,
        "source": lib.source,
        "version": lib.version,
        "wave_range": lib.wave_range,
        "medium": lib.medium,
        "label_names": lib.label_names,
        "axes": {k: (list(v) if v is not None else None) for k, v in lib.axes.items()},
        "fixed": dict(lib.fixed),
        "n_nodes": _n_nodes(lib),
        "licence": lib.licence,
        "citation": lib.citation,
        "doi": lib.doi,
        "upstream_note": lib.upstream_note,
        "caveats": list(lib.caveats),
        "known_gaps": list(lib.known_gaps),
        "download_mb": lib.download_mb,
        "cache_mb": lib.cache_mb,
        "cached": _library_cache_path(lib).is_file(),
        "cache_path": str(_library_cache_path(lib)),
    }


def _lookup_library(name: str) -> _Library:
    try:
        return _LIBRARIES[name]
    except KeyError:
        raise KeyError(f"unknown library {name!r}; available: {library_names()}") from None


def _n_nodes(lib: _Library) -> int | None:
    if any(values is None for values in lib.axes.values()):
        return None
    total = 1
    for values in lib.axes.values():
        total *= len(values)
    return total


def _library_cache_path(lib: _Library) -> Path:
    # The version token is part of the filename, so a redefined registry entry cannot read a
    # cache built under the old definition.
    return cache_dir() / "libraries" / f"{lib.name}-v{lib.version}.npz"


def clear_library_cache(name: str | None = None) -> list[Path]:
    """Delete cached libraries; returns the paths removed.

    Raw upstream shards under ``libraries/_raw`` are kept, because re-slicing another band
    from them requires no download; ``name="_raw"`` clears them.
    """
    root = cache_dir() / "libraries"
    if name == "_raw":
        removed = []
        raw = root / "_raw"
        if raw.is_dir():
            for path in sorted(raw.rglob("*")):
                if path.is_file():
                    path.unlink()
                    removed.append(path)
        return removed
    targets = [_lookup_library(name)] if name else list(_LIBRARIES.values())
    removed = []
    for lib in targets:
        path = _library_cache_path(lib)
        if path.is_file():
            path.unlink()
            removed.append(path)
    return removed


# ---------------------------------------------------------------------------
# On-disk format
# ---------------------------------------------------------------------------


def _content_digest(library: SpectralLibrary) -> str:
    """A hash of the library's content, not of the file containing it.

    It is taken over the arrays in their stored precision, so a save/load round trip
    preserves it, and two machines that built the same library agree on it whatever their npz
    compression produced. The file cannot be hashed because the digest is recorded inside it.
    """
    return _arrays_digest(
        library.label_names,
        library.medium,
        {
            "nodes": library.nodes,
            "wave": library.wave,
            "normalized": library.normalized,
            "log_continuum": library.log_continuum,
        },
    )


def _arrays_digest(label_names, medium: str, arrays: dict[str, np.ndarray]) -> str:
    """The digest of :func:`_content_digest` from the label names, the medium and the arrays.

    The fluxes are hashed as float32, the precision :func:`save_library` stores them in, so
    the arrays as read from a file are hashed without a cast.
    """
    digest = hashlib.sha256()
    digest.update("|".join(label_names).encode())
    digest.update(medium.encode())
    for name, dtype in (
        ("nodes", np.float64),
        ("wave", np.float64),
        ("normalized", np.float32),
        ("log_continuum", np.float32),
    ):
        contiguous = np.ascontiguousarray(arrays[name], dtype=dtype)
        digest.update(str(contiguous.shape).encode())
        digest.update(contiguous.data)  # the bytes of tobytes(), without the copy
    return digest.hexdigest()


def save_library(library: SpectralLibrary, path) -> Path:
    """Write a library to a compressed ``.npz``.

    Fluxes are stored as float32 and restored to float64 on load. Interpolation error is
    ~1e-4 in normalized flux while float32 resolves ~1e-7, so the stored precision does not
    limit the result, and the file is much smaller. Every array is numeric or text, so the
    file is read without unpickling.

    The file is written to a temporary name beside ``path`` that is unique to the call and
    renamed onto ``path`` when complete, so that two processes writing one library (pipeline
    workers building the same cache entry) do not write or rename one temporary file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _part_path(path)
    try:
        # Written through a handle: given a name without the .npz suffix, numpy appends one.
        with tmp.open("wb") as handle:
            np.savez_compressed(
                handle,
                label_names=np.asarray(library.label_names, dtype=np.str_),
                nodes=library.nodes,
                normalized=library.normalized.astype(np.float32),
                log_continuum=library.log_continuum.astype(np.float32),
                wave=library.wave,
                medium=np.asarray(library.medium),
                meta=np.asarray(json.dumps(library.meta, default=str)),
            )
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def load_library(path, *, label_names: Sequence[str] | None = None) -> SpectralLibrary:
    """Read a library written by :func:`save_library`.

    The file is read without unpickling, since unpickling a file can execute code and a
    library cache can be a shared directory (``$ALBIREO_DATA_DIR``).

    Parameters
    ----------
    path
        The ``.npz`` file.
    label_names
        The names of the label axes, needed only for a file written by an earlier version
        of :func:`save_library`, which stored them as a pickled object array that is not
        read. Where the file's own names are readable they must equal these. Saving the
        library read this way rewrites the file in the current form.

    Raises
    ------
    ValueError
        If the label names are stored in the earlier form and ``label_names`` is not
        given, or if they differ from ``label_names``.
    """
    return _read_library(path, label_names)[0]


# The continuum unit of the BOSZ 2024 and TLUSTY entries. Both grids store SYNSPEC output,
# the Eddington flux H_lambda (BOSZ 2024 README; Lanz & Hubeny 2007), and at the nodes the
# two share their continua agree to 0.95-0.99 (scripts/tlusty_bstar2006_checks.py).
_EDDINGTON_FLUX = "upstream Eddington flux H_lambda, erg s-1 cm-2 A-1"
# Caches of the BOSZ entries built before 2026-12-17 label the same continuum this way.
# The arrays are the same, and the content digest does not cover meta, so the label is
# corrected when such a file is read.
_EARLIER_BOSZ_CONTINUUM_UNIT = "upstream BOSZ surface flux"


def _read_library(
    path,
    label_names: Sequence[str] | None = None,
    *,
    digest: bool = False,
    check_names: bool = True,
) -> tuple[SpectralLibrary, str | None]:
    """The library of :func:`load_library`, and with ``digest`` its :func:`_content_digest`.

    The digest is taken over the arrays as stored, before the fluxes are cast to float64.
    With ``check_names`` false, ``label_names`` serves only to read a file in the earlier
    form, and readable names that differ from it are returned as stored.
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as handle:
        try:
            names = tuple(str(name) for name in handle["label_names"])
        except ValueError:
            # An object array, which cannot be read without unpickling.
            if label_names is None:
                raise ValueError(
                    f"{path} stores its label names as a pickled object array, the form an "
                    "earlier version of save_library wrote. It is not unpickled, because "
                    "unpickling a file can execute code. A trusted file is rewritten once in "
                    "the current form by albireo.save_library(albireo.load_library("
                    f"{str(path)!r}, label_names=(...)), {str(path)!r}), with the names of its "
                    "label axes in order; load_library and a pipeline configuration that "
                    "names the file then read it."
                ) from None
            names = tuple(str(name) for name in label_names)
        if (
            check_names
            and label_names is not None
            and names != tuple(str(name) for name in label_names)
        ):
            raise ValueError(
                f"{path} has the label names {names}, not the {tuple(label_names)} declared"
            )
        stored = {name: handle[name] for name in ("nodes", "normalized", "log_continuum", "wave")}
        medium = str(handle["medium"])
        meta = json.loads(str(handle["meta"]))
    if meta.get("continuum_unit") == _EARLIER_BOSZ_CONTINUUM_UNIT:
        meta["continuum_unit"] = _EDDINGTON_FLUX
    content = _arrays_digest(names, medium, stored) if digest else None
    arrays = {}
    for name in ("nodes", "normalized", "log_continuum", "wave"):
        arrays[name] = stored.pop(name).astype(np.float64)
        # Read-only, so that what is derived from the library can be kept
        # (SpectralLibrary.resampled_to). A changed library is a new one (replace()).
        arrays[name].flags.writeable = False
    library = SpectralLibrary(label_names=names, medium=medium, meta=meta, **arrays)
    return library, content


# ---------------------------------------------------------------------------
# BOSZ 2024: deterministic URLs, so no search API and no scraping
# ---------------------------------------------------------------------------
#
# Every fact encoded below was checked against the live archive on 2026-08-27 rather than
# read from a paper, because two of them are not what the documentation would predict:
#
#   * Teff is not zero-padded. The token is "t6000" and "t10000", not "t06000".
#   * The atmosphere code varies across the grid: "ms" (MARCS spherical) below log g 3.5,
#     "mp" (MARCS plane-parallel) at and above it, "ap" (ATLAS9) above 8000 K, with both
#     families published in the 7500-8000 K overlap.
#
# A resampled file is two whitespace columns, flux and continuum, with no header and no
# wavelength; the wavelengths are in one shared file per resolution, in Angstrom.


def _bosz_atmosphere(teff: float, logg: float) -> str:
    """Which model family BOSZ published at this node.

    It is MARCS below 8000 K and ATLAS9 above it, with MARCS split by geometry at log g 3.5.
    Both exist inside the 7500-8000 K overlap. MARCS is chosen there, so a library below
    8000 K is one family throughout and never interpolates across a change of code.
    """
    if teff <= 8000.0:
        return "ms" if logg < 3.5 else "mp"
    return "ap"


def _bosz_filename(teff, logg, mh, *, alpha, carbon, vmicro, resolution) -> str:
    return (
        f"bosz2024_{_bosz_atmosphere(teff, logg)}_t{int(teff)}_g{logg:+.1f}_"
        f"m{mh:+.2f}_a{alpha:+.2f}_c{carbon:+.2f}_v{int(vmicro)}_"
        f"r{int(resolution)}_resam.txt.gz"
    )


def _bosz_url(teff, logg, mh, *, alpha, carbon, vmicro, resolution) -> str:
    name = _bosz_filename(
        teff, logg, mh, alpha=alpha, carbon=carbon, vmicro=vmicro, resolution=resolution
    )
    return f"{_BOSZ_ROOT}/r{int(resolution)}/m{mh:+.2f}/{name}"


def _bosz_wave_url(resolution: int) -> str:
    return f"{_BOSZ_ROOT}/wavelength_grids/bosz2024_wave_r{int(resolution)}.txt"


def _raw_dir() -> Path:
    return cache_dir() / "libraries" / "_raw" / "bosz2024"


def _fetch_shard(url: str, destination: Path) -> Path:
    """Download one file unless it is already present, atomically.

    :func:`albireo.examples._download_with_retries` writes the transfer to a temporary name
    beside ``destination`` that is unique to the call and renames it onto ``destination``
    when complete, so that two processes fetching one shard do not share a temporary file.
    Where the rename is refused because another process holds the file it has put in place
    open (Windows), that file is kept: only a complete download is renamed onto
    ``destination``.
    """
    if destination.is_file() and destination.stat().st_size > 0:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        _download_with_retries(url, destination)
    except PermissionError:
        if not (destination.is_file() and destination.stat().st_size > 0):
            raise
    return destination


def _node_key(node) -> tuple[float, ...]:
    return tuple(round(float(v), 6) for v in node)


def _bracketing_neighbours(nodes, index: int, index_of, label_names):
    """Two published neighbours of ``nodes[index]`` along one axis, and the linear weight.

    The axes are tried metallicity first, then gravity, then temperature, because over one
    grid step a spectrum varies least, and most nearly linearly, along [M/H]. Returns
    ``(j_lo, j_hi, weight, axis)`` with the filled spectrum
    ``(1 - weight) * spectrum[j_lo] + weight * spectrum[j_hi]``, or ``None`` when no axis
    has a published node on both sides (a corner of the box, or two gaps in a row).
    """
    node = np.asarray(nodes[index], dtype=float)
    names = list(label_names)
    order = [n for n in ("mh", "logg", "teff") if n in names] + [
        n for n in names if n not in ("mh", "logg", "teff")
    ]
    for name in order:
        axis = names.index(name)
        values = np.unique([n[axis] for n in nodes])
        position = int(np.searchsorted(values, node[axis]))
        if position <= 0 or position >= values.size - 1:
            continue
        lo, hi = node.copy(), node.copy()
        lo[axis], hi[axis] = values[position - 1], values[position + 1]
        j_lo, j_hi = index_of.get(_node_key(lo)), index_of.get(_node_key(hi))
        if j_lo is None or j_hi is None:
            continue
        weight = float((node[axis] - lo[axis]) / (hi[axis] - lo[axis]))
        return j_lo, j_hi, weight, name
    return None


def _read_bosz_shard(path: Path, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (normalized, log_continuum) over the kept pixels of one BOSZ file."""
    with gzip.open(path, "rt") as handle:
        table = np.loadtxt(handle, dtype=np.float64)
    if table.ndim != 2 or table.shape[1] != 2:
        raise ValueError(
            f"{path.name}: expected two columns (flux, continuum), got shape {table.shape}. "
            "The upstream format may have changed; re-check before trusting the ingest."
        )
    flux, continuum = table[keep, 0], table[keep, 1]
    if not np.all(continuum > 0.0):
        raise ValueError(
            f"{path.name}: the continuum column is not everywhere positive over the "
            "requested band, so it cannot be divided out or logged."
        )
    return flux / continuum, np.log(continuum)


def ingest_bosz(
    name: str = "bosz2024-fgk-r20000",
    *,
    jobs: int = 4,
    progress: bool = True,
    keep_raw: bool = True,
) -> SpectralLibrary:
    """Build a BOSZ library from the archive, sliced to the registry's band.

    Downloads one file per node from MAST, keeps the raw shards so a different band can be
    cut later without re-downloading, and writes the standardized ``.npz`` that
    :func:`fetch_library` reads. The URLs are deterministic, so the build is reproducible.

    The medium is measured from the assembled spectra with :func:`line_core_medium` and
    checked against the registry's declaration. A disagreement raises an error, because it
    means the upstream convention has changed.

    References
    ----------
    Mészáros, Sz., Bohlin, R., Allende Prieto, C., et al. 2024, A&A, 688, A197
    """
    lib = _lookup_library(name)
    if lib.source != "bosz2024":
        raise ValueError(f"{name!r} is not a BOSZ library; its source is {lib.source!r}")

    fixed = lib.fixed
    resolution = int(fixed["resolution"])
    nodes = [
        (teff, logg, mh)
        for teff in lib.axes["teff"]
        for logg in lib.axes["logg"]
        for mh in lib.axes["mh"]
    ]

    raw = _raw_dir()
    if progress:
        print(
            f"albireo: building {name!r} from {len(nodes)} BOSZ nodes.\n"
            f"  up to ~{lib.download_mb:.0f} MB of downloads into {raw}\n"
            f"  (already-downloaded shards are reused; clear_library_cache('_raw') frees them)"
        )

    wave_path = raw / f"bosz2024_wave_r{resolution}.txt"
    _fetch_shard(_bosz_wave_url(resolution), wave_path)
    wave_full = np.loadtxt(wave_path, dtype=np.float64)

    lo, hi = lib.wave_range
    keep = np.flatnonzero((wave_full >= lo) & (wave_full <= hi))
    if keep.size < 16:
        raise ValueError(
            f"the shared wavelength grid has only {keep.size} samples between {lo} and "
            f"{hi} Angstrom; the band or the resolution is wrong."
        )
    wave = wave_full[keep]

    targets = []
    for teff, logg, mh in nodes:
        url = _bosz_url(
            teff,
            logg,
            mh,
            alpha=fixed["alpha"],
            carbon=fixed["carbon"],
            vmicro=fixed["vmicro"],
            resolution=resolution,
        )
        targets.append((url, raw / Path(url).name))

    # A published grid is not always the box its axes imply. BOSZ is missing one model in
    # this box, (5750 K, log g 3.0, [M/H] -0.75), while every carbon-varied version of it is
    # present, so it is a gap in the calculation rather than a naming error. With one gap
    # the grid is not a complete box and the cubic interpolant does not apply. The fallback
    # is piecewise linear over a triangulation, whose kinks stop a label fit 20 to 150 K
    # from a perfect spectrum of the same grid (D62). A missing node that two published
    # neighbours bracket along one axis is therefore filled by linear interpolation between
    # them, named, and recorded in the metadata. One that cannot be bracketed is dropped and
    # recorded.
    missing: list[int] = []
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, int(jobs))) as pool:
        futures = {pool.submit(_fetch_shard, url, path): i for i, (url, path) in enumerate(targets)}
        try:
            for future in as_completed(futures):
                index = futures[future]
                try:
                    future.result()
                except urllib.error.HTTPError as exc:
                    if exc.code != 404:
                        raise
                    missing.append(index)
                done += 1
                if progress and (done % 25 == 0 or done == len(targets)):
                    print(f"  {done}/{len(targets)} shards")
        except BaseException:
            # Leaving the block waits for the pool, which would first run every queued
            # download, each with its retries. The queued ones are cancelled; those in
            # progress finish into .part files, which never become cache entries.
            pool.shutdown(wait=False, cancel_futures=True)
            raise

    plan: dict[int, tuple[int, int, float, str]] = {}
    dropped: list[int] = []
    if missing:
        absent = set(missing)
        index_of = {_node_key(nodes[i]): i for i in range(len(nodes)) if i not in absent}
        for i in sorted(absent):
            bracket = _bracketing_neighbours(nodes, i, index_of, lib.label_names)
            if bracket is None:
                dropped.append(i)
            else:
                plan[i] = bracket
        if progress:
            for i, (_, _, _, axis) in plan.items():
                teff, logg, mh = nodes[i]
                print(
                    f"  Teff {teff:.0f}, log g {logg:.1f}, [M/H] {mh:+.2f} is not published; "
                    f"filled by linear interpolation along {axis}"
                )
            if dropped:
                print(f"  {len(dropped)} node(s) are not published, unbracketed, and dropped:")
                for i in dropped[:5]:
                    teff, logg, mh = nodes[i]
                    print(f"    Teff {teff:.0f}, log g {logg:.1f}, [M/H] {mh:+.2f}")
    kept = [i for i in range(len(nodes)) if i not in set(dropped)]
    row_of = {i: r for r, i in enumerate(kept)}

    normalized = np.empty((len(kept), wave.size), dtype=np.float64)
    log_continuum = np.empty_like(normalized)
    for i in kept:
        if i in plan:
            continue
        normalized[row_of[i]], log_continuum[row_of[i]] = _read_bosz_shard(targets[i][1], keep)
    filled: list[dict[str, Any]] = []
    for i, (j_lo, j_hi, weight, axis) in plan.items():
        r, lo, hi = row_of[i], row_of[j_lo], row_of[j_hi]
        normalized[r] = (1.0 - weight) * normalized[lo] + weight * normalized[hi]
        log_continuum[r] = (1.0 - weight) * log_continuum[lo] + weight * log_continuum[hi]
        filled.append(
            {
                **dict(zip(lib.label_names, (float(v) for v in nodes[i]), strict=True)),
                "axis": axis,
                "between": [
                    [float(v) for v in nodes[j_lo]],
                    [float(v) for v in nodes[j_hi]],
                ],
                "weight": float(weight),
            }
        )
    nodes = [nodes[i] for i in kept]
    targets = [targets[i] for i in kept]

    meta = {
        "grid": name,
        "source": "BOSZ 2024 (MAST HLSP)",
        "root": _BOSZ_ROOT,
        "resolution": resolution,
        "version": lib.version,
        "retrieved": _today(),
        "upstream_note": lib.upstream_note,
        "licence": lib.licence,
        "citation": lib.citation,
        "doi": lib.doi,
        "continuum_unit": _EDDINGTON_FLUX,
        "vmicro": fixed["vmicro"],
        "alpha": fixed["alpha"],
        "carbon": fixed["carbon"],
        "caveats": list(lib.caveats),
        "n_requested": len(lib.axes["teff"]) * len(lib.axes["logg"]) * len(lib.axes["mh"]),
        "n_missing": len(missing),
        "n_filled": len(filled),
        "n_dropped": len(dropped),
        "filled_nodes": filled,
        "shard_sha256": {Path(p).name: _sha256(p) for _, p in targets[:1]},
    }
    if filled:
        meta["filled_note"] = (
            "One or more nodes the axes imply are not published upstream and were filled by "
            "linear interpolation between their two published neighbours along one axis "
            "(meta['filled_nodes']), so that the grid is a complete box and the cubic "
            "interpolant applies. A fit within one grid step of a filled node rests partly "
            "on that interpolation. See library_info()['known_gaps']."
        )
    if dropped:
        meta["missing_note"] = (
            "One or more nodes the axes imply are not published upstream, have no published "
            "neighbours on both sides along any axis, and were dropped, so the grid is not a "
            "complete box and interpolation falls back from the cubic to barycentric over a "
            "triangulation. See library_info()['known_gaps']."
        )

    library = SpectralLibrary(
        label_names=lib.label_names,
        nodes=np.asarray(nodes, dtype=np.float64),
        normalized=normalized,
        log_continuum=log_continuum,
        wave=wave,
        medium=lib.medium,
        meta=meta,
    )
    _verify_declared_medium(library, lib)

    if not keep_raw:
        for _, path in targets:
            path.unlink(missing_ok=True)
    return library


def _verify_declared_medium(library: SpectralLibrary, lib: _Library) -> None:
    """Check the registry's medium against the spectra, where the band allows it.

    A band too narrow to contain two reference lines, such as the RVS window, is not an
    error. The check cannot run, and the declaration relies on a measurement in a wider band.
    """
    middle = library.normalized[library.normalized.shape[0] // 2]
    try:
        verdict = line_core_medium(library.wave, middle)
    except ValueError:
        return
    if verdict["medium"] != lib.medium:
        raise ValueError(
            f"{lib.name}: the registry declares {lib.medium!r} but the spectra measure as "
            f"{verdict['medium']!r} (ratio {verdict['ratio']:.1f}). The upstream convention "
            "has moved -- BOSZ has done this once already, vacuum in 2017 and air in 2024 "
            "under one name. Do not override this; re-check the release notes."
        )


# The BOSZ R = 20,000 products are sampled at a near-constant step of 2.1538e-5 in ln lambda
# (6.46 km/s, 2.3 pixels per resolution element), measured on bosz2024_wave_r20000.txt. The
# TLUSTY entries are sampled at the same density on an exactly uniform ln lambda grid.
_TLUSTY_LN_STEP = 2.1538e-5
# The intrinsic spectra (about 1.1 km/s per point) are interpolated onto this uniform
# ln lambda step before the Gaussian is applied.
_TLUSTY_FINE_KMS = 0.25
# Large archive files are fetched in ranges of this many bytes, each retried on its own.
_RANGE_BYTES = 16 * 2**20


def _raw_tlusty_dir() -> Path:
    return cache_dir() / "libraries" / "_raw" / "tlusty-bstar2006"


def _tlusty_member(composition: str, teff: float, logg: float, vmicro: int, kind: int) -> str:
    """The archive member of one model: ``kind`` 7 is the spectrum, 17 its continuum."""
    return f"{composition}{round(teff):d}g{round(100 * logg):03d}v{int(vmicro)}.vis.{kind}.gz"


def _fetch_pinned(pinned: _PinnedArchive, destination: Path, *, progress: bool) -> Path:
    """Download a pinned archive file in byte ranges, then check its size and digest.

    A file already in place is accepted only with the pinned size and digest. The transfer
    is written to a temporary name unique to the call, in ranges of 16 MiB, each retried on
    its own, so a connection lost late in a large file costs one range rather than the file.
    A digest that differs from the pin raises, because the upstream bytes have changed.
    """
    if destination.is_file() and destination.stat().st_size == pinned.n_bytes:
        if _sha256(destination) == pinned.sha256:
            return destination
        raise ValueError(
            f"{destination} has the pinned size but not the pinned SHA-256 {pinned.sha256}. "
            "Delete it to download it again."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = _part_path(destination)
    chunk = _RANGE_BYTES
    try:
        with tmp.open("wb") as handle:
            for start in range(0, pinned.n_bytes, chunk):
                stop = min(start + chunk, pinned.n_bytes)
                handle.write(
                    _with_retries(
                        f"bytes {start}-{stop - 1} of {pinned.url}",
                        lambda start=start, stop=stop: _fetch_range(pinned.url, start, stop),
                    )
                )
                if progress:
                    print(f"  {stop / 1e6:.0f}/{pinned.n_bytes / 1e6:.0f} MB")
        digest = _sha256(tmp)
        if digest != pinned.sha256:
            raise ValueError(
                f"{pinned.url} hashes to {digest}, not the pinned {pinned.sha256}. The "
                "upstream file has changed; it is not ingested."
            )
        os.replace(tmp, destination)
    finally:
        tmp.unlink(missing_ok=True)
    return destination


def _fetch_range(url: str, start: int, stop: int) -> bytes:
    """Bytes ``start`` to ``stop - 1`` of ``url``; a short or unranged answer raises."""
    request = urllib.request.Request(
        url, headers={"User-Agent": _USER_AGENT, "Range": f"bytes={start}-{stop - 1}"}
    )
    with urllib.request.urlopen(request, timeout=120.0) as response:
        if response.status != 206:
            raise RuntimeError(
                f"{url} answered a byte-range request with HTTP {response.status} rather "
                "than 206, so the file cannot be fetched in parts"
            )
        body = response.read()
    if len(body) != stop - start:
        raise ConnectionError(f"truncated range: got {len(body)} bytes of {stop - start}")
    return body


def _read_tlusty_member(archive: tarfile.TarFile, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Wavelength (Angstrom) and Eddington flux of one gzipped two-column archive member."""
    try:
        member = archive.getmember(name)
    except KeyError:
        raise ValueError(f"{name} is not in the archive; the registry's box is wrong") from None
    handle = archive.extractfile(member)
    if handle is None:
        raise ValueError(f"{name} is not a regular file in the archive")
    # SYNSPEC writes E exponents; Fortran's D is accepted as well.
    values = np.array(gzip.decompress(handle.read()).replace(b"D", b"E").split(), dtype=float)
    if values.size % 2 or values.size < 32:
        raise ValueError(
            f"{name}: expected two columns (wavelength, flux), got {values.size} values. The "
            "upstream format may have changed; re-check before trusting the ingest."
        )
    wave, flux = values[0::2], values[1::2]
    if np.any(np.diff(wave) < 0.0) or not np.all(flux > 0.0):
        raise ValueError(f"{name}: wavelengths must increase and fluxes be positive")
    return wave, flux


def _tlusty_to_grid(
    spectrum: tuple[np.ndarray, np.ndarray],
    continuum: tuple[np.ndarray, np.ndarray],
    wave: np.ndarray,
    resolution: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize an intrinsic spectrum, convolve it to ``resolution``, sample it on ``wave``.

    The continuum is interpolated linearly in log flux, the normalized spectrum is
    interpolated onto a uniform ln lambda grid of :data:`_TLUSTY_FINE_KMS` and convolved
    with a Gaussian of FWHM lambda/``resolution``, and both are then sampled on ``wave``.
    Returns ``(normalized, log_continuum)``, the continuum as the upstream Eddington flux
    ``H_lambda``.
    """
    line_wave, line_flux = spectrum
    cont_wave, cont_flux = continuum
    sigma_kms = C_KMS / (resolution * 2.0 * np.sqrt(2.0 * np.log(2.0)))
    step = _TLUSTY_FINE_KMS / C_KMS
    half = int(np.ceil(6.0 * sigma_kms / _TLUSTY_FINE_KMS))
    margin = (half + 2) * step
    ln_lo, ln_hi = np.log(wave[0]) - margin, np.log(wave[-1]) + margin
    if np.exp(ln_lo) < line_wave[0] or np.exp(ln_hi) > line_wave[-1]:
        raise ValueError(
            f"the spectrum covers {line_wave[0]:.1f}-{line_wave[-1]:.1f} Angstrom, short of "
            f"{np.exp(ln_lo):.1f}-{np.exp(ln_hi):.1f} needed for the band and its kernel"
        )
    log_cont = np.log(cont_flux)
    normalized = line_flux / np.exp(np.interp(line_wave, cont_wave, log_cont))
    fine_ln = np.arange(ln_lo, ln_hi + 0.5 * step, step)
    fine = np.interp(np.exp(fine_ln), line_wave, normalized)
    offsets = np.arange(-half, half + 1) * _TLUSTY_FINE_KMS
    kernel = np.exp(-0.5 * (offsets / sigma_kms) ** 2)
    smooth = np.convolve(fine, kernel / kernel.sum(), mode="same")
    out = np.interp(np.log(wave), fine_ln, smooth)
    return out, np.interp(wave, cont_wave, log_cont)


def ingest_tlusty(
    name: str = "tlusty-bstar2006-rvs",
    *,
    progress: bool = True,
    keep_raw: bool = True,
) -> SpectralLibrary:
    """Build a TLUSTY BSTAR2006 library from its archive file, cut to the registry's band.

    Downloads the composition's optical archive once (one tar of gzipped two-column files,
    a spectrum and a continuum per model), checks it against the pinned size and SHA-256,
    and reads the models of the registry's box from it without extracting anything to disk.
    Each spectrum is divided by its continuum, convolved with a Gaussian of FWHM
    lambda/20,000 and sampled on a uniform ln lambda grid at the pixel density of the BOSZ
    R = 20,000 products. The continuum is stored as the files give it, the Eddington flux
    ``H_lambda``, which is also the quantity of the BOSZ 2024 continuum: at 15,000 and
    16,000 K, where the two grids overlap, the TLUSTY continuum is 0.95-0.99 of the BOSZ
    one (measured by ``scripts/tlusty_bstar2006_checks.py``), so light ratios between a
    TLUSTY and a BOSZ component are consistent.

    The medium is measured from the assembled spectra with :func:`line_core_medium` and
    checked against the registry's declaration, as for BOSZ.

    The grid's terms allow non-commercial use and forbid redistribution without the
    authors' permission; see :func:`library_info`.

    References
    ----------
    Lanz, T., & Hubeny, I. 2007, ApJS, 169, 83
    """
    lib = _lookup_library(name)
    if lib.source != "tlusty-bstar2006":
        raise ValueError(f"{name!r} is not a TLUSTY library; its source is {lib.source!r}")
    fixed = lib.fixed
    composition, vmicro = str(fixed["composition"]), int(fixed["vmicro"])
    resolution = float(fixed["resolution"])
    pinned = _TLUSTY_ARCHIVES[(composition, vmicro)]
    raw = _raw_tlusty_dir() / Path(pinned.url).name
    if progress:
        print(
            f"albireo: building {name!r} from TLUSTY BSTAR2006 ({composition}, "
            f"{vmicro} km/s).\n"
            f"  terms: {lib.licence}\n"
            f"  {pinned.n_bytes / 1e6:.0f} MB archive from the Internet Archive into "
            f"{raw.parent} (reused if present)"
        )
    _fetch_pinned(pinned, raw, progress=progress)

    lo, hi = lib.wave_range
    n_pix = int(np.floor(np.log(hi / lo) / _TLUSTY_LN_STEP)) + 1
    wave = lo * np.exp(_TLUSTY_LN_STEP * np.arange(n_pix))
    nodes = [(teff, logg) for teff in lib.axes["teff"] for logg in lib.axes["logg"]]
    normalized = np.empty((len(nodes), wave.size), dtype=np.float64)
    log_continuum = np.empty_like(normalized)
    with tarfile.open(raw) as archive:
        for row, (teff, logg) in enumerate(nodes):
            spectrum = _read_tlusty_member(
                archive, _tlusty_member(composition, teff, logg, vmicro, 7)
            )
            continuum = _read_tlusty_member(
                archive, _tlusty_member(composition, teff, logg, vmicro, 17)
            )
            normalized[row], log_continuum[row] = _tlusty_to_grid(
                spectrum, continuum, wave, resolution
            )
            if progress and ((row + 1) % 32 == 0 or row + 1 == len(nodes)):
                print(f"  {row + 1}/{len(nodes)} models")

    meta = {
        "grid": name,
        "source": "TLUSTY BSTAR2006 (Lanz & Hubeny 2007), Internet Archive capture",
        "root": pinned.url,
        "archive_sha256": pinned.sha256,
        "resolution": int(resolution),
        "resolution_note": (
            "intrinsic upstream spectra convolved at ingest with a Gaussian of FWHM "
            "lambda/resolution"
        ),
        "ln_lambda_step": _TLUSTY_LN_STEP,
        "version": lib.version,
        "retrieved": _today(),
        "upstream_note": lib.upstream_note,
        "licence": lib.licence,
        "citation": lib.citation,
        "doi": lib.doi,
        "continuum_unit": _EDDINGTON_FLUX,
        "composition": composition,
        "mh": float(fixed["mh"]),
        "helium": "He/H = 0.1 by number",
        "vmicro": vmicro,
        "caveats": list(lib.caveats),
        "n_requested": len(nodes),
        "n_missing": 0,
        "n_filled": 0,
        "n_dropped": 0,
    }
    library = SpectralLibrary(
        label_names=lib.label_names,
        nodes=np.asarray(nodes, dtype=np.float64),
        normalized=normalized,
        log_continuum=log_continuum,
        wave=wave,
        medium=lib.medium,
        meta=meta,
    )
    _verify_declared_medium(library, lib)
    if not keep_raw:
        raw.unlink(missing_ok=True)
    return library


def ingest_pollux(archive_path, name: str = "pollux-ob-smc24") -> SpectralLibrary:
    """Build the POLLUX OB library from a manually downloaded archive.

    Not implemented. POLLUX has no stable download URL (its collections are served through
    a form that posts to ``/download/``), so the archive cannot be fetched here, and a
    parser written without seeing the file format could not be verified. The registry entry,
    the citation and the caveats are in place. The reader will be added once the archive is
    available.

    References
    ----------
    Palacios, A., Gebran, M., Josselin, E., et al. 2010, A&A, 516, A13
    """
    lib = _lookup_library(name)
    raise NotImplementedError(
        f"{name!r} cannot be built automatically. {lib.upstream_note}\n"
        f"Once the archive is in hand, build the library directly with SpectralLibrary("
        f"label_names={lib.label_names}, nodes=..., normalized=..., log_continuum=..., "
        f"wave=..., medium=line_core_medium(...)['medium']) and save_library() it to "
        f"{_library_cache_path(lib)}."
    )


# ---------------------------------------------------------------------------
# The public entry point
# ---------------------------------------------------------------------------


def fetch_library(
    name: str,
    *,
    wave_range: tuple[float, float] | None = None,
    progress: bool = True,
    jobs: int = 4,
) -> SpectralLibrary:
    """Load a named library, downloading and building it on first use.

    The build is cached under :func:`albireo.examples.cache_dir` and reused thereafter, so
    the download and build run once per machine. ``$ALBIREO_DATA_DIR`` redirects the cache,
    which also selects a shared or pre-populated directory on a cluster.

    Parameters
    ----------
    name
        One of :func:`library_names`.
    wave_range
        Optional sub-slice, in Angstrom, within the library's band, applied after loading.
        Widening raises an error: the band is what was downloaded, and silently returning
        less than was requested would be worse than an error.
    progress
        Print download and build progress. On by default, since downloads amount to
        hundreds of megabytes.
    jobs
        Parallel downloads during a build.

    Notes
    -----
    The cached build is checksummed on every load against the digest recorded when it was
    written, so later corruption is detected. The upstream shards are verified structurally,
    and the assembled library has its wavelength medium measured rather than assumed. No
    registry-level pin under a DOI exists yet. Until one does, two machines can compare
    ``library.meta["content_sha256"]``, a hash of the arrays and therefore reproducible
    across machines, to confirm they built the same library.
    """
    lib = _lookup_library(name)
    path = _library_cache_path(lib)

    if path.is_file():
        # The registry's label names read a cache written before they were stored as text;
        # the digest below covers them. Names stored as text are compared with the
        # registry's after the digest, so that either disagreement names the remedy.
        library, digest = _read_library(path, lib.label_names, digest=True, check_names=False)
        recorded = library.meta.get("content_sha256")
        if recorded:
            if digest != recorded:
                raise RuntimeError(
                    f"cached library {name!r} at {path} hashes to {digest}, but it records "
                    f"{recorded}. The file was corrupted or edited after it was written; "
                    f"clear_library_cache({name!r}) and rebuild."
                )
        if library.label_names != tuple(lib.label_names):
            raise RuntimeError(
                f"cached library {name!r} at {path} has the label names "
                f"{library.label_names}, but the registry declares {tuple(lib.label_names)}. "
                f"The file was built under another definition; clear_library_cache({name!r}) "
                "and rebuild."
            )
        return _subset(library, wave_range, lib)

    if lib.source == "bosz2024":
        library = ingest_bosz(name, jobs=jobs, progress=progress)
    elif lib.source == "tlusty-bstar2006":
        library = ingest_tlusty(name, progress=progress)
    elif lib.source == "pollux":
        ingest_pollux(None, name)  # raises with the manual instructions
        raise AssertionError("unreachable")  # pragma: no cover
    else:  # pragma: no cover - registry bug, not a user error
        raise RuntimeError(f"library {name!r} has an unknown source {lib.source!r}")

    library.meta["content_sha256"] = _content_digest(library)
    save_library(library, path)
    if progress:
        print(f"albireo: cached {name!r} ({path.stat().st_size / 1e6:.1f} MB) at {path}")
    # Read back the written file rather than returning the in-memory build. Fluxes are
    # stored as float32, so the two differ in the last few digits, and the result must not
    # depend on whether the cache already existed.
    return _subset(load_library(path), wave_range, lib)


def _subset(
    library: SpectralLibrary, wave_range: tuple[float, float] | None, lib: _Library
) -> SpectralLibrary:
    if wave_range is None:
        return library
    lo, hi = float(wave_range[0]), float(wave_range[1])
    band_lo, band_hi = lib.wave_range
    if lo < band_lo - 1e-6 or hi > band_hi + 1e-6:
        raise ValueError(
            f"requested {lo}-{hi} Angstrom but {lib.name!r} was built over "
            f"{band_lo}-{band_hi}. Sub-slicing within the band is free; widening it means "
            "rebuilding, which is a registry change so that the band stays pinnable."
        )
    keep = np.flatnonzero((library.wave >= lo) & (library.wave <= hi))
    if keep.size < 16:
        raise ValueError(f"{lo}-{hi} Angstrom keeps only {keep.size} samples")
    meta = dict(library.meta)
    meta["wave_range"] = [lo, hi]
    # The wavelengths increase, so the pixels kept are one run. The copies free the rest of
    # the band, and they are made read-only, as load_library leaves its arrays, so that the
    # projections and interpolators of the narrowed library are kept.
    first, stop = int(keep[0]), int(keep[-1]) + 1

    def copied(array: np.ndarray) -> np.ndarray:
        out = np.array(array[..., first:stop])
        out.flags.writeable = False
        return out

    return SpectralLibrary(
        label_names=library.label_names,
        nodes=library.nodes,
        normalized=copied(library.normalized),
        log_continuum=copied(library.log_continuum),
        wave=copied(library.wave),
        medium=library.medium,
        meta=meta,
    )


def _today() -> str:
    return _dt.date.today().isoformat()
