"""Tests for synthetic spectral libraries and their differentiable interpolators.

Interpolators are checked against scipy's implementations (``RegularGridInterpolator`` for
the box, ``LinearNDInterpolator`` for the scattered case), so the oracle is independent
code. Node reproduction is the invariant that allows the warm-start node scan and the
continuous fit to be compared on equal terms. The box interpolators return the stored
spectrum bit-for-bit, and the simplex interpolator returns it to rounding, for the reason
recorded at ``NODE_TOL_EPS`` below.

Nothing here needs the network. Libraries are generated in the tests from an analytic rule,
and the air/vacuum measurement is exercised on spectra built with a known convention.
"""

import dataclasses
import gc
import gzip
import hashlib
import io
import json
import os
import tarfile
import urllib.error
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator

import albireo as ab
from albireo import examples as examples_mod
from albireo import library as lib_mod
from albireo.library import (
    BoxInterpolator,
    SimplexInterpolator,
    SpectralLibrary,
    crossval_library,
    library_interpolator,
    line_core_medium,
)
from albireo.operators import rebin_operator

RNG = np.random.default_rng(20260827)

TEFF = np.array([4000.0, 4250.0, 4500.0, 4750.0, 5000.0, 5250.0, 5500.0])
LOGG = np.array([3.0, 3.5, 4.0, 4.5, 5.0])
MH = np.array([-1.0, -0.5, 0.0, 0.5])
WAVE = np.linspace(5150.0, 5250.0, 1200)
INTRINSIC_WIDTH = 0.25  # Angstrom; v sin i broadening is applied by a kernel, never here


def spectrum_rule(teff, logg, mh, wave=WAVE, broaden_kms=0.0):
    """A smooth analytic stand-in for a synthetic spectrum.

    ``broaden_kms`` convolves every line with a Gaussian of that sigma in velocity, as a
    published grid is broadened to its resolving power. The convolution is analytic: each
    line keeps its equivalent width and its sigma becomes
    ``sqrt(INTRINSIC_WIDTH^2 + (center * broaden_kms / c)^2)``.

    The tests that use it depend on two properties.

    Each label controls its own lines. If Teff and [M/H] both scaled a single depth they
    would be exactly interchangeable. A fit would then reach zero chi-square along a curve
    in label space without recovering the injected values, and such a degenerate fixture
    would leave real errors undetected. Here line 1 responds only to Teff, line 3 only to
    log g and line 5 only to [M/H], so the map from labels to spectrum is injective.

    The rule is nonlinear in every label, so multilinear interpolation is not exact and the
    cubic-versus-linear comparison is meaningful.
    """
    t = (teff - 4800.0) / 600.0
    g = logg - 4.0
    lines = (
        (5167.3, 0.30 + 0.13 * np.tanh(t)),  # temperature
        (5172.7, 0.22 - 0.11 * np.tanh(0.8 * t)),  # temperature, opposite sense
        (5183.6, 0.26 + 0.09 * g + 0.02 * g**2),  # gravity
        (5195.4, 0.17 - 0.07 * g),  # gravity, opposite sense
        (5205.9, 0.21 + 0.16 * mh + 0.04 * mh**2),  # metallicity
        (5227.2, 0.19 + 0.10 * mh - 0.03 * np.tanh(t)),  # mildly mixed
    )
    flux = np.ones_like(wave)
    for center, depth in lines:
        width = np.hypot(INTRINSIC_WIDTH, center * float(broaden_kms) / ab.C_KMS)
        flux = flux - depth * (INTRINSIC_WIDTH / width) * np.exp(
            -0.5 * ((wave - center) / width) ** 2
        )
    log_continuum = 30.0 + 4.0 * np.log(teff / 5000.0) - 0.02 * (wave - wave[0]) / 100.0
    return flux, log_continuum


def build_library(teff=TEFF, logg=LOGG, mh=MH, medium="air", drop=(), resolving_power=None):
    """The toy grid; with ``resolving_power`` its lines are broadened to it and it says so."""
    broaden = 0.0
    meta = {"grid": "toy", "citation": "generated in tests"}
    if resolving_power is not None:
        broaden = ab.C_KMS / (float(resolving_power) * 2.0 * np.sqrt(2.0 * np.log(2.0)))
        meta["resolving_power"] = float(resolving_power)
    nodes, normalized, continua = [], [], []
    for t in teff:
        for g in logg:
            for m in mh:
                if (t, g, m) in drop:
                    continue
                flux, log_continuum = spectrum_rule(t, g, m, broaden_kms=broaden)
                nodes.append((t, g, m))
                normalized.append(flux)
                continua.append(log_continuum)
    return SpectralLibrary(
        label_names=("teff", "logg", "mh"),
        nodes=np.asarray(nodes),
        normalized=np.asarray(normalized),
        log_continuum=np.asarray(continua),
        wave=WAVE,
        medium=medium,
        meta=meta,
    )


@pytest.fixture(scope="module")
def library():
    return build_library()


# ---------------------------------------------------------------------------
# container
# ---------------------------------------------------------------------------


def test_library_reports_its_geometry(library):
    assert library.n_nodes == TEFF.size * LOGG.size * MH.size
    assert library.n_pix == WAVE.size
    assert library.bounds["teff"] == (4000.0, 5500.0)
    axes = library.axes()
    assert axes is not None
    np.testing.assert_allclose(axes[0], TEFF)
    assert "complete box" in library.summary()


def test_resolving_power_is_read_from_the_metadata(library):
    """A published grid is already broadened, and the container must report to what (D65).

    ``resolving_power`` takes precedence over the BOSZ ingest's ``resolution``, and a
    library with neither is intrinsic. A value that is not a positive number is rejected,
    because reading it as intrinsic would broaden every template twice without warning.
    """
    assert library.resolving_power is None
    assert "intrinsic" in library.summary()
    bosz_like = library.replace(meta={**library.meta, "resolution": 20000})
    assert bosz_like.resolving_power == 20000.0
    assert "R = 20000" in bosz_like.summary()
    declared = library.replace(meta={"resolving_power": 115000.0, "resolution": 20000})
    assert declared.resolving_power == 115000.0
    # every transform keeps the metadata, so slicing and projection preserve the value
    assert bosz_like.sliced(5160.0, 5240.0).resolving_power == 20000.0
    assert bosz_like.in_medium("vacuum").resolving_power == 20000.0
    for bad in ("orig", -1.0, 0.0, float("nan")):
        with pytest.raises(ValueError, match="finite positive resolving power"):
            _ = library.replace(meta={"resolution": bad}).resolving_power
    # the registry fixes every BOSZ entry at R = 20,000, or at R = 50,000 for the two entries
    # named so, and the ingest records it
    for name in lib_mod.library_names():
        info = lib_mod.library_info(name)
        if info["source"] == "bosz2024":
            expected = 50000 if name.endswith("-r50000") else 20000
            assert info["fixed"]["resolution"] == expected, name
    from albireo.simulate import synthetic_library

    assert synthetic_library(n_pix=64).resolving_power is None


def test_library_detects_irregular_coverage():
    punched = build_library(drop={(5500.0, 3.0, -1.0), (4000.0, 5.0, 0.5)})
    assert punched.axes() is None
    assert "irregular coverage" in punched.summary()


def test_medium_is_required_and_validated():
    with pytest.raises(ValueError, match="medium must be one of"):
        build_library(medium="Air")
    with pytest.raises(ValueError, match="medium must be one of"):
        build_library(medium=None)


def test_library_rejects_malformed_input(library):
    with pytest.raises(ValueError, match="strictly increasing"):
        library.replace(wave=WAVE[::-1])
    with pytest.raises(ValueError, match="duplicate"):
        library.replace(nodes=np.repeat(library.nodes[:1], library.n_nodes, axis=0))
    with pytest.raises(ValueError, match="finite"):
        library.replace(normalized=np.full_like(library.normalized, np.nan))
    with pytest.raises(ValueError, match="same shape"):
        library.replace(normalized=library.normalized[:, :10])
    with pytest.raises(ValueError, match="to match label_names"):
        library.replace(nodes=library.nodes[:, :2])


def test_in_medium_round_trips_against_the_grids_oracle(library):
    vacuum = library.in_medium("vacuum")
    assert vacuum.medium == "vacuum"
    np.testing.assert_allclose(vacuum.wave, np.asarray(ab.air_to_vacuum(WAVE)), rtol=0, atol=0)
    # ~1.4 A in the green, the class of error this conversion prevents
    assert 1.2 < float(np.mean(vacuum.wave - WAVE)) < 1.7
    np.testing.assert_allclose(vacuum.in_medium("air").wave, WAVE, atol=1e-9)
    assert library.in_medium("air") is library  # free to call unconditionally
    np.testing.assert_array_equal(vacuum.normalized, library.normalized)  # fluxes untouched


def test_sliced_keeps_a_margin(library):
    window = library.sliced(5180.0, 5200.0)
    assert window.wave[0] <= 5180.0 and window.wave[-1] >= 5200.0
    assert window.n_pix < library.n_pix
    with pytest.raises(ValueError, match="does not overlap"):
        library.sliced(6000.0, 6100.0)


def test_resampled_to_projects_onto_the_model_grid(library):
    grid = ab.LogGrid.from_wavelength_range(5170.0, 5230.0, dv_kms=8.0)
    projected = library.resampled_to(grid, medium="air")
    assert projected.n_pix == grid.n
    np.testing.assert_allclose(projected.wave, grid.wave)
    # a box average leaves a line-free stretch of continuum at exactly its own level
    continuum = projected.normalized[0][(grid.wave > 5187.5) & (grid.wave < 5192.5)]
    assert continuum.size > 3
    np.testing.assert_allclose(continuum, 1.0, atol=1e-6)
    with pytest.raises(ValueError, match="cannot cover"):
        library.resampled_to(ab.LogGrid.from_wavelength_range(5000.0, 5400.0, 8.0), medium="air")


def test_resampled_to_refuses_a_grid_whose_end_pixels_overhang_the_library(library):
    """A model pixel the library covers in part would be scaled by its coverage.

    The first pixel of this grid is centred just above the library's first wavelength and
    is wider than a library pixel, so part of it lies below the library. Taken as covered,
    its normalized flux would be a false line of depth 1 - coverage and its continuum too
    low.
    """
    grid = ab.LogGrid.from_wavelength_range(float(WAVE[0]) + 0.01, 5200.0, dv_kms=8.0)
    coverage = np.asarray(rebin_operator(library.wave, np.asarray(grid.wave)).coverage)
    assert coverage[0] < 0.9 and np.all(coverage[1:] > 1.0 - 1e-10)
    with pytest.raises(ValueError, match="cannot cover"):
        library.resampled_to(grid, medium="air")
    # A grid whose end pixels lie inside the library to their outer edges is projected.
    inside = ab.LogGrid.from_wavelength_range(float(WAVE[0]) + 0.2, 5200.0, dv_kms=8.0)
    assert library.resampled_to(inside, medium="air").n_pix == inside.n
    # The library's end bin extends half a step beyond its end sample, so a narrow pixel
    # centred below the first sample but within that bin is covered. It takes the first
    # sample's values. The comparison of centres used before refused this grid.
    edge = ab.LogGrid.from_wavelength_range(float(WAVE[0]) - 0.02, 5200.0, dv_kms=1.0)
    half_step = 0.5 * (WAVE[1] - WAVE[0])
    width = edge.wave[1] - edge.wave[0]
    assert edge.wave[0] < WAVE[0] and edge.wave[0] - 0.5 * width > WAVE[0] - half_step
    projected = library.resampled_to(edge, medium="air")
    np.testing.assert_allclose(projected.normalized[:, 0], library.normalized[:, 0], rtol=1e-12)
    np.testing.assert_allclose(
        projected.log_continuum[:, 0], library.log_continuum[:, 0], rtol=1e-12
    )


def test_resampled_to_converts_medium_before_rebinning(library):
    grid = ab.LogGrid.from_wavelength_range(5175.0, 5225.0, dv_kms=6.0)
    vacuum = library.resampled_to(grid, medium="vacuum")
    assert vacuum.medium == "vacuum"
    # the same feature must be ~1.4 A apart on the two scales
    air = library.resampled_to(grid, medium="air")
    offset = (
        grid.wave[int(np.argmin(vacuum.normalized[0]))]
        - grid.wave[int(np.argmin(air.normalized[0]))]
    )
    assert 1.0 < offset < 1.9


def read_only(library):
    """A copy of a library whose arrays cannot be written to, as `load_library` returns."""
    arrays = {}
    for name in ("nodes", "normalized", "log_continuum", "wave"):
        arrays[name] = np.array(getattr(library, name))
        arrays[name].flags.writeable = False
    return library.replace(**arrays)


def test_resampled_to_is_the_rebin_operator_applied_to_every_node(library):
    # The projection is a sparse matrix product in SciPy. It is the pixel-integral operator
    # of albireo.operators, applied here through JAX as the forward model applies it.
    for dv_kms in (3.0, 8.0):  # finer and coarser than the library's 4.8 km/s pixels
        grid = ab.LogGrid.from_wavelength_range(5170.0, 5230.0, dv_kms=dv_kms)
        projected = library.resampled_to(grid, medium="air")
        operator = rebin_operator(library.wave, np.asarray(grid.wave))
        for name in ("normalized", "log_continuum"):
            expected = np.asarray(jax.vmap(operator)(jnp.asarray(getattr(library, name))))
            np.testing.assert_allclose(getattr(projected, name), expected, rtol=1e-13, atol=0)
        # The projection runs over blocks of nodes (140 here, so the last block is short),
        # and gives what one sparse product over every node gives, bit for bit.
        from scipy.sparse import csr_matrix

        matrix = csr_matrix(
            (np.asarray(operator.vals), (np.asarray(operator.rows), np.asarray(operator.cols))),
            shape=(operator.n_out, operator.n_in),
        )
        for name in ("normalized", "log_continuum"):
            whole = (matrix @ getattr(library, name).T).T
            assert np.array_equal(getattr(projected, name), whole)
        assert projected.normalized.flags.c_contiguous
        assert not projected.normalized.flags.writeable
        assert not projected.log_continuum.flags.writeable
        assert not projected.wave.flags.writeable


def test_a_read_only_library_is_resampled_once_per_grid(library):
    frozen = read_only(library)
    grid = ab.LogGrid.from_wavelength_range(5170.0, 5230.0, dv_kms=3.0)
    first = frozen.resampled_to(grid, medium="air")
    assert frozen.resampled_to(grid, medium="air") is first
    # an equal grid built again is the same key; another medium or grid is not
    again = ab.LogGrid.from_wavelength_range(5170.0, 5230.0, dv_kms=3.0)
    assert frozen.resampled_to(again, medium="air") is first
    assert frozen.resampled_to(grid, medium="vacuum") is not first
    other = ab.LogGrid.from_wavelength_range(5172.0, 5228.0, dv_kms=3.0)
    assert frozen.resampled_to(other, medium="air") is not first
    np.testing.assert_array_equal(
        first.normalized, library.resampled_to(grid, medium="air").normalized
    )
    # the result is read-only, so its interpolator is built once per method
    assert library_interpolator(first) is library_interpolator(first)
    assert library_interpolator(first, method="linear") is not library_interpolator(first)
    # "auto" is the method it selects, and shares that method's interpolator
    assert library_interpolator(first, method="cubic") is library_interpolator(first)
    # a slice of a read-only library is read-only, and keeps its own results
    window = frozen.sliced(5165.0, 5235.0)
    assert window.resampled_to(grid, medium="air") is window.resampled_to(grid, medium="air")


def test_a_writable_library_is_resampled_on_every_call(library):
    # An array that can be changed in place can make a kept result wrong, so nothing is kept.
    mutable = library.replace(normalized=np.array(library.normalized))
    grid = ab.LogGrid.from_wavelength_range(5170.0, 5230.0, dv_kms=3.0)
    first = mutable.resampled_to(grid, medium="air")
    assert mutable.resampled_to(grid, medium="air") is not first
    mutable.normalized[:] = 1.0
    np.testing.assert_allclose(
        mutable.resampled_to(grid, medium="air").normalized, 1.0, rtol=0, atol=1e-12
    )
    assert library_interpolator(mutable) is not library_interpolator(mutable)


def test_the_resampled_copies_kept_are_bounded_by_their_size(library, monkeypatch):
    frozen = read_only(library)
    grids = [ab.LogGrid.from_wavelength_range(5170.0 + k, 5230.0, dv_kms=3.0) for k in range(4)]
    size = frozen.resampled_to(grids[0], medium="air")._flux_bytes()
    monkeypatch.setattr(lib_mod, "_KEPT_BYTES", int(2.5 * size))
    results = [frozen.resampled_to(grid, medium="air") for grid in grids]
    # the two used last are kept, and the first has been dropped and is computed again
    assert frozen.resampled_to(grids[3], medium="air") is results[3]
    assert frozen.resampled_to(grids[2], medium="air") is results[2]
    assert frozen.resampled_to(grids[0], medium="air") is not results[0]
    # a result above the bound is not kept, and neither is its interpolator
    monkeypatch.setattr(lib_mod, "_KEPT_BYTES", size // 2)
    large = frozen.resampled_to(grids[1], medium="air")
    assert frozen.resampled_to(grids[1], medium="air") is not large
    assert library_interpolator(large) is not library_interpolator(large)


def test_what_is_kept_for_a_library_is_dropped_with_it(library):
    frozen = read_only(library)
    grid = ab.LogGrid.from_wavelength_range(5170.0, 5230.0, dv_kms=3.0)
    resampled = frozen.resampled_to(grid, medium="air")
    library_interpolator(resampled)
    keys = id(frozen), id(resampled)
    assert keys[0] in lib_mod._RESAMPLED and keys[1] in lib_mod._INTERPOLATORS
    del frozen, resampled
    gc.collect()
    assert keys[0] not in lib_mod._RESAMPLED and keys[1] not in lib_mod._INTERPOLATORS


# ---------------------------------------------------------------------------
# box interpolation
# ---------------------------------------------------------------------------


def test_box_linear_matches_scipy_regular_grid(library):
    interpolator = library_interpolator(library, method="linear")
    assert isinstance(interpolator, BoxInterpolator)
    values = np.stack([spectrum_rule(t, g, m)[0] for t in TEFF for g in LOGG for m in MH]).reshape(
        TEFF.size, LOGG.size, MH.size, WAVE.size
    )
    oracle = RegularGridInterpolator((TEFF, LOGG, MH), values)
    points = np.column_stack(
        [
            RNG.uniform(4000.0, 5500.0, 25),
            RNG.uniform(3.0, 5.0, 25),
            RNG.uniform(-1.0, 0.5, 25),
        ]
    )
    got = np.asarray(jax.jit(jax.vmap(interpolator))(points)[0])
    np.testing.assert_allclose(got, oracle(points), rtol=1e-12, atol=1e-13)


def test_box_cubic_matches_an_independent_catmull_rom(library):
    interpolator = library_interpolator(library, method="cubic")

    def catmull_rom_1d(axis, values, x):
        """Catmull-Rom with the phantom end nodes extrapolated linearly, in plain NumPy."""
        n = axis.size
        i = min(max(int(np.searchsorted(axis, x, side="right") - 1), 0), n - 2)
        t = (x - axis[i]) / (axis[i + 1] - axis[i])
        w = np.array(
            [
                -0.5 * t**3 + t**2 - 0.5 * t,
                1.5 * t**3 - 2.5 * t**2 + 1.0,
                -1.5 * t**3 + 2 * t**2 + 0.5 * t,
                0.5 * t**3 - 0.5 * t**2,
            ]
        )
        if i == 0:  # f(-1) := 2 f(0) - f(1)
            w[1] += 2 * w[0]
            w[2] -= w[0]
            w[0] = 0.0
        if i == n - 2:  # f(n) := 2 f(n-1) - f(n-2)
            w[2] += 2 * w[3]
            w[1] -= w[3]
            w[3] = 0.0
        idx = [max(i - 1, 0), i, i + 1, min(i + 2, n - 1)]
        return np.tensordot(w, values[idx], axes=(0, 0))

    values = np.stack([spectrum_rule(t, g, m)[0] for t in TEFF for g in LOGG for m in MH]).reshape(
        TEFF.size, LOGG.size, MH.size, WAVE.size
    )
    for point in ((4380.0, 3.7, -0.2), (5111.0, 4.9, 0.31), (4020.0, 3.05, -0.98)):
        step = catmull_rom_1d(TEFF, values, point[0])
        step = catmull_rom_1d(LOGG, step, point[1])
        expected = catmull_rom_1d(MH, step, point[2])
        got = np.asarray(interpolator(jnp.asarray(point))[0])
        np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-13)


# The simplex path reproduces a node to rounding, not bit-for-bit. Its weights come from
# Qhull's affine transforms, so at a vertex they are 1 - eps and eps rather than 1 and 0, and
# the error is eps times the spread of the rows across the simplex. The bound is written in
# units of eps * max(|y|, 1), which is between one and two true ulp of y. Over 200
# triangulations of each test grid (node order permuted; 105,600 node evaluations), a quarter
# were inexact and the worst was 1.075 in these units. Four leaves a 3.7x margin on grids
# this smooth. A rougher library would need more, which would be a property of that library.
NODE_TOL_EPS = 4


def _assert_reproduced_to_rounding(got, want):
    tol = NODE_TOL_EPS * np.finfo(np.float64).eps * np.maximum(np.abs(want), 1.0)
    assert np.all(np.abs(np.asarray(got) - want) <= tol)


@pytest.mark.parametrize("method", ["linear", "cubic"])
def test_box_interpolation_at_a_node_is_bit_exact(library, method):
    """At a node the weights are exactly 1 and 0, so the node is returned bit-for-bit."""
    interpolator = library_interpolator(library, method=method)
    for index in (0, 37, library.n_nodes - 1):
        normalized, log_continuum = interpolator(jnp.asarray(library.nodes[index]))
        assert np.array_equal(np.asarray(normalized), library.normalized[index])
        assert np.array_equal(np.asarray(log_continuum), library.log_continuum[index])


def test_simplex_interpolation_at_a_node_is_exact_to_rounding(library):
    """The scattered path is accurate to a few ulp, not bit-exact; see ``NODE_TOL_EPS``."""
    interpolator = library_interpolator(library, method="simplex")
    for index in (0, 37, library.n_nodes - 1):
        normalized, log_continuum = interpolator(jnp.asarray(library.nodes[index]))
        _assert_reproduced_to_rounding(normalized, library.normalized[index])
        _assert_reproduced_to_rounding(log_continuum, library.log_continuum[index])


@pytest.mark.parametrize("fixture", ["library", "punched_library"])
def test_simplex_node_reproduction_does_not_depend_on_the_triangulation(request, fixture):
    """Every node is reproduced to rounding under three triangulations of each grid.

    Which nodes are returned bit-exact is a property of the triangulation Qhull chose, and
    that choice differs between scipy builds: a Linux CI runner and a Windows desktop
    differed. Permuting the node order changes the triangulation the same way, so this
    exercises the guaranteed invariant on every platform. The punched grid is the one that
    reaches the simplex path through ``method="auto"``.
    """
    base = request.getfixturevalue(fixture)
    rng = np.random.default_rng(20260902)
    for _ in range(3):
        perm = rng.permutation(base.n_nodes)
        permuted = base.replace(
            nodes=base.nodes[perm],
            normalized=base.normalized[perm],
            log_continuum=base.log_continuum[perm],
        )
        interpolator = library_interpolator(permuted, method="simplex")
        got, got_lc = jax.jit(jax.vmap(interpolator))(jnp.asarray(permuted.nodes))
        _assert_reproduced_to_rounding(got, permuted.normalized)
        _assert_reproduced_to_rounding(got_lc, permuted.log_continuum)


def test_cubic_beats_linear_on_the_toy_grid(library):
    """The cubic has the smaller error here, which justifies 4^k taps instead of 2^k."""
    coarse = build_library(teff=TEFF[::2], logg=LOGG, mh=MH)
    errors = {}
    for method in ("linear", "cubic"):
        interpolator = library_interpolator(coarse, method=method)
        probes = np.column_stack(
            [RNG.uniform(4000.0, 5500.0, 40), RNG.uniform(3.0, 5.0, 40), RNG.uniform(-1.0, 0.5, 40)]
        )
        got = np.asarray(jax.jit(jax.vmap(interpolator))(probes)[0])
        truth = np.stack([spectrum_rule(*p)[0] for p in probes])
        errors[method] = float(np.sqrt(np.mean((got - truth) ** 2)))
    assert errors["cubic"] < errors["linear"]


def test_the_cubic_on_unequal_steps_is_exact_on_linear_data_and_smooth():
    """Catmull-Rom's tangent assumes equal steps, and a grid built by hand need not have them.

    PHOENIX steps 100 K and then 200 K in temperature, and BOSZ 100 K below 4000 K. With
    the equal-step tangent on such an axis the cubic was off by 2.5e-3 on data linear in
    the label, about ten times BOSZ's cubic error, and its derivative jumped at a node.
    Along an axis of unequal steps the tangent is that of the parabola through a node and
    its two neighbours. The oracle is SciPy's cubic Hermite spline given those tangents,
    and the one-sided secants at the ends that the linearly extrapolated phantom nodes give.
    """
    from scipy.interpolate import CubicHermiteSpline

    teff = np.array([4000.0, 4100.0, 4200.0, 4500.0, 5000.0])
    wave = np.linspace(5000.0, 5010.0, 6)
    phase = np.linspace(0.0, 1.0, wave.size)

    def built(rule):
        rows = np.stack([rule(t) for t in teff])
        return SpectralLibrary(
            label_names=("teff",),
            nodes=teff[:, None],
            normalized=rows,
            log_continuum=np.log(1.0 + rows),
            wave=wave,
            medium="air",
        )

    linear = built(lambda t: 1.0 - 2e-5 * (t - 4000.0) * (1.0 + phase))
    interpolator = library_interpolator(linear)
    assert isinstance(interpolator, BoxInterpolator)
    for t in (4050.0, 4150.0, 4350.0, 4750.0, 4990.0):
        got = np.asarray(interpolator(jnp.asarray([t]))[0])
        np.testing.assert_allclose(got, 1.0 - 2e-5 * (t - 4000.0) * (1.0 + phase), atol=1e-14)
    assert interpolator.uniform == (False,)

    curved = built(lambda t: 1.0 + 0.1 * np.sin((t - 4000.0) / 300.0 + phase))
    interpolator = library_interpolator(curved, method="cubic")
    steps = np.diff(teff)
    secants = np.diff(curved.normalized, axis=0) / steps[:, None]
    tangents = np.empty_like(curved.normalized)
    tangents[0], tangents[-1] = secants[0], secants[-1]
    tangents[1:-1] = (steps[:-1, None] * secants[1:] + steps[1:, None] * secants[:-1]) / (
        steps[:-1, None] + steps[1:, None]
    )
    oracle = CubicHermiteSpline(teff, curved.normalized, tangents, axis=0)
    points = np.linspace(4000.0, 5000.0, 41)
    got = np.asarray(jax.vmap(interpolator)(jnp.asarray(points[:, None]))[0])
    np.testing.assert_allclose(got, oracle(points), rtol=0, atol=1e-13)
    # The derivative is continuous across the node where the step changes.
    slope = jax.jacfwd(lambda t: interpolator(t)[0])
    below = np.asarray(slope(jnp.asarray([4200.0 - 1e-6])))[:, 0]
    above = np.asarray(slope(jnp.asarray([4200.0 + 1e-6])))[:, 0]
    np.testing.assert_allclose(below, above, rtol=1e-6, atol=1e-12)


def test_box_interpolator_takes_one_uniform_flag_or_one_per_axis(library):
    """``BoxInterpolator`` is public, so its flags are checked where it is built rather than
    where it is first called."""
    interpolator = library_interpolator(library, method="cubic")
    assert interpolator.uniform == (True, True, True)

    every = dataclasses.replace(interpolator, uniform=True)
    assert every.uniform == (True, True, True)
    point = jnp.asarray([4712.0, 3.83, -0.17])
    assert np.array_equal(np.asarray(every(point)[0]), np.asarray(interpolator(point)[0]))
    # On equal steps the parabola's tangent is Catmull-Rom's, to rounding.
    unequal = dataclasses.replace(interpolator, uniform=np.False_)
    assert unequal.uniform == (False, False, False)
    assert all(type(flag) is bool for flag in unequal.uniform)
    np.testing.assert_allclose(
        np.asarray(unequal(point)[0]), np.asarray(interpolator(point)[0]), rtol=0, atol=1e-13
    )
    assert dataclasses.replace(interpolator, uniform=None).uniform is None
    with pytest.raises(ValueError, match="2 flags for 3 label axes"):
        dataclasses.replace(interpolator, uniform=(True, False))
    # The flags pass through a pytree round trip unchanged.
    leaves, treedef = jax.tree_util.tree_flatten(unequal)
    assert jax.tree_util.tree_unflatten(treedef, leaves).uniform == (False, False, False)


def test_box_interpolator_gradient_matches_finite_differences(library):
    interpolator = library_interpolator(library)
    point = jnp.asarray([4712.0, 3.83, -0.17])

    def scalar(labels):
        return jnp.sum(interpolator(labels)[0] ** 2)

    analytic = np.asarray(jax.jit(jax.grad(scalar))(point))
    scale = float(np.max(np.abs(analytic)))
    for axis, step in enumerate((1e-3, 1e-6, 1e-6)):
        bump = jnp.asarray(np.eye(3)[axis] * step)
        numeric = (float(scalar(point + bump)) - float(scalar(point - bump))) / (2 * step)
        # atol against the largest component: a near-zero partial cannot be tested to a
        # relative tolerance by finite differences.
        np.testing.assert_allclose(analytic[axis], numeric, rtol=1e-5, atol=1e-6 * scale)


def test_box_hull_margin_signs(library):
    interpolator = library_interpolator(library)
    assert float(interpolator.hull_margin(jnp.asarray([4700.0, 4.0, -0.2]))) > 0
    assert float(interpolator.hull_margin(jnp.asarray([6000.0, 4.0, -0.2]))) < 0
    assert float(interpolator.hull_margin(jnp.asarray([4000.0, 4.0, -0.2]))) == 0.0


# ---------------------------------------------------------------------------
# scattered interpolation
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def punched_library():
    """A grid with its corners removed, as they are in real OB libraries for physical reasons."""
    drop = {
        (t, g, m)
        for t in TEFF
        for g in LOGG
        for m in MH
        if (t >= 5250.0 and g <= 3.0) or (t <= 4250.0 and g >= 5.0)
    }
    return build_library(drop=drop)


def test_simplex_matches_scipy_linear_nd(punched_library):
    interpolator = library_interpolator(punched_library)
    assert isinstance(interpolator, SimplexInterpolator)
    origin = punched_library.nodes.min(axis=0)
    span = punched_library.nodes.max(axis=0) - origin
    oracle = LinearNDInterpolator(
        (punched_library.nodes - origin) / span, punched_library.normalized
    )
    probes = np.column_stack(
        [RNG.uniform(4300.0, 5200.0, 30), RNG.uniform(3.6, 4.4, 30), RNG.uniform(-0.9, 0.4, 30)]
    )
    expected = oracle((probes - origin) / span)
    assert np.all(np.isfinite(expected))  # probes chosen inside the hull
    got = np.asarray(jax.jit(jax.vmap(interpolator))(probes)[0])
    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-11)


def test_simplex_hull_margin_flags_the_punched_corner(punched_library):
    interpolator = library_interpolator(punched_library)
    # strictly inside a simplex
    assert float(interpolator.hull_margin(jnp.asarray([4712.0, 3.87, -0.23]))) > 0
    # exactly on a shared facet: inside the hull, but with no margin. The contract is
    # ">= 0 inside", and a node coordinate puts the point on a lattice hyperplane. The margin
    # is zero to rounding rather than exactly. The barycentric coordinates are Qhull's affine
    # transform applied to the point, and at a vertex they are in error by ~1e-16 of either
    # sign (measured -2.2e-16 at worst over 400 triangulations of the test grids). The
    # tolerance below is the one ``crossval_library`` uses for the same decision.
    margin = float(interpolator.hull_margin(jnp.asarray([4700.0, 4.0, -0.2])))
    assert abs(margin) <= lib_mod.HULL_MARGIN_TOL
    assert float(interpolator.hull_margin(jnp.asarray([5500.0, 3.0, -1.0]))) < 0
    # outside the hull it extrapolates flat rather than diverging
    outside = np.asarray(interpolator(jnp.asarray([5500.0, 3.0, -1.0]))[0])
    assert np.all(np.isfinite(outside)) and outside.max() < 1.5


def test_simplex_gradient_is_finite(punched_library):
    interpolator = library_interpolator(punched_library)

    def scalar(labels):
        return jnp.sum(interpolator(labels)[0] ** 2)

    grad = np.asarray(jax.jit(jax.grad(scalar))(jnp.asarray([4700.0, 4.0, -0.2])))
    assert np.all(np.isfinite(grad)) and np.any(grad != 0.0)


def test_simplex_extrapolation_does_not_depend_on_the_batch(library):
    """Outside the hull of a lattice several simplices share the largest minimum barycentric
    coordinate exactly, and their clipped weights give different spectra. The first of them
    is taken, so a point gets the same spectrum alone, in a batch and in another order. With
    a plain argmax the rounding decided, and these points moved by up to 0.02 in normalized
    flux between one batch and blocks of 16 under jax 0.12.1, and by up to 1e-3 between one
    batch and a point alone under jax 0.11."""
    interpolator = library_interpolator(library, method="simplex")
    points = np.array(
        [[4310.0, 5.11, 0.57], [4560.0, 5.11, -0.43], [5310.0, 4.11, 0.57], [4060.0, 4.61, 0.57]]
    )
    transform = np.asarray(interpolator.transform)
    simplices = np.asarray(interpolator.simplices)
    origin, scale = np.asarray(interpolator.origin), np.asarray(interpolator.scale)
    expected = []
    for point in points:
        x = (point - origin) / scale
        first = np.einsum("sij,sj->si", transform[:, :3, :], x[None, :] - transform[:, 3, :])
        bary = np.concatenate([first, 1.0 - first.sum(axis=1, keepdims=True)], axis=1)
        least = bary.min(axis=1)
        tied = np.flatnonzero(least >= least.max() - lib_mod.HULL_MARGIN_TOL)
        assert least.max() < 0.0 and tied.size >= 2  # outside the hull, and a tie
        weights = np.clip(bary[tied[0]], 0.0, None)
        expected.append(weights / weights.sum() @ library.normalized[simplices[tied[0]]])
    evaluate = jax.jit(jax.vmap(interpolator))
    batch = np.asarray(evaluate(jnp.asarray(points))[0])
    alone = np.concatenate([np.asarray(evaluate(jnp.asarray(p[None]))[0]) for p in points])
    reordered = np.asarray(evaluate(jnp.asarray(points[::-1]))[0])[::-1]
    for got in (batch, alone, reordered):
        np.testing.assert_allclose(got, np.array(expected), rtol=0, atol=1e-12)


def test_forcing_a_box_method_on_scattered_nodes_is_refused(punched_library):
    with pytest.raises(ValueError, match="complete axis-product grid"):
        library_interpolator(punched_library, method="cubic")
    with pytest.raises(ValueError, match="auto, linear, cubic or simplex"):
        library_interpolator(punched_library, method="quadratic")


# ---------------------------------------------------------------------------
# cross-validation
# ---------------------------------------------------------------------------


def test_crossval_reports_error_at_doubled_spacing(library):
    report = crossval_library(library)
    assert report["spacing"] == "doubled"
    assert report["n_tested"] > 0
    assert 0.0 < report["rms"] < 0.05
    assert report["max"] >= report["p95"] >= report["median"]


def test_crossval_prefers_the_cubic(library):
    linear = crossval_library(library, method="linear")
    cubic = crossval_library(library, method="cubic")
    assert cubic["rms"] < linear["rms"]


def test_crossval_handles_scattered_coverage(punched_library):
    report = crossval_library(punched_library, seed=3)
    assert report["spacing"] == "scattered"
    assert report["n_tested"] > 0
    assert np.isfinite(report["rms"])


def test_crossval_evaluates_in_blocks_with_programs_it_keeps(library, compilations):
    """The held-out nodes are evaluated in blocks of a few, so that the gather of their
    stencils does not hold the library many times over, by programs that take the
    interpolator as an argument, so that a second call compiles nothing. Each node gets
    the spectrum that one batch of every node gives it: bit for bit on the box path, and to
    rounding on the barycentric path, whose contraction jax 0.12.1 compiles differently for
    a block of 16 and a batch of 47 (the last bit moves). Several of the points lie outside
    the hull, where simplices tie (test_simplex_extrapolation_does_not_depend_on_the_batch)."""
    for method in ("linear", "cubic", "simplex"):
        crossval_library(library, method=method)
        assert compilations(lambda method=method: crossval_library(library, method=method)) == 0
        interpolator = library_interpolator(library, method=method)
        points = library.nodes[::3] + np.array([60.0, 0.11, 0.07])  # 47 points, 3 blocks
        whole = np.asarray(jax.jit(jax.vmap(interpolator))(jnp.asarray(points))[0])
        blocks = lib_mod._in_node_blocks(lib_mod._normalized_spectra, interpolator, points)
        if method == "simplex":
            np.testing.assert_allclose(blocks, whole, rtol=0, atol=1e-12, err_msg=method)
        else:
            assert np.array_equal(blocks, whole), method


def test_crossval_refuses_a_grid_too_small_to_split():
    tiny = build_library(teff=TEFF[:2], logg=LOGG[:2], mh=MH[:1])
    with pytest.raises(ValueError, match=r"too few nodes|nothing to measure"):
        crossval_library(tiny)


# ---------------------------------------------------------------------------
# wavelength medium, measured
# ---------------------------------------------------------------------------


def medium_test_spectrum(medium, n=6000):
    """A spectrum with absorption at the reference lines, on a declared scale."""
    wave = np.linspace(4050.0, 6650.0, n)
    flux = np.ones_like(wave)
    for _, vac in ab.library._MEDIUM_LINES:
        center = vac if medium == "vacuum" else float(ab.vacuum_to_air(vac))
        flux -= 0.6 * np.exp(-0.5 * ((wave - center) / 0.35) ** 2)
    return wave, flux


@pytest.mark.parametrize("medium", ["air", "vacuum"])
def test_line_core_medium_recovers_a_known_convention(medium):
    """The same code returns the correct medium for spectra built on either scale."""
    verdict = line_core_medium(*medium_test_spectrum(medium))
    assert verdict["medium"] == medium
    assert verdict["n_lines"] >= 5
    assert verdict["ratio"] > 20.0


def test_line_core_medium_refuses_when_it_cannot_tell():
    wave = np.linspace(4050.0, 6650.0, 4000)
    with pytest.raises(ValueError, match="not decisive"):
        line_core_medium(wave, np.ones_like(wave))
    # too narrow a span to contain two reference lines
    narrow = np.linspace(5180.0, 5190.0, 200)
    with pytest.raises(ValueError, match="at least two reference lines"):
        line_core_medium(narrow, np.ones_like(narrow))


def test_line_core_medium_validates_input_shape():
    with pytest.raises(ValueError, match="same length"):
        line_core_medium(np.linspace(4000.0, 6000.0, 10), np.ones(9))


# ---------------------------------------------------------------------------
# tracing contract
# ---------------------------------------------------------------------------


def test_interpolators_survive_a_jit_boundary_as_arguments(library, punched_library):
    """They must pass as traced model arguments, not be embedded as constants (D27)."""

    @jax.jit
    def evaluate(interpolator, labels):
        return interpolator(labels)[0]

    for lib in (library, punched_library):
        interpolator = library_interpolator(lib)
        out = evaluate(interpolator, jnp.asarray([4700.0, 4.0, -0.2]))
        assert out.shape == (lib.n_pix,)
        assert out.dtype == jnp.float64  # the round trip must preserve x64


# ---------------------------------------------------------------------------
# the registry: naming, caching, and downloads that never touch the network
# ---------------------------------------------------------------------------
#
# Everything checkable offline is checked offline, as in tests/test_archive.py: with a fake
# transport, not a recorded cassette. The BOSZ URL facts were confirmed against the live
# archive on 2026-08-27 and are asserted here so that a silent change upstream appears as
# a failing test rather than as a wrong spectrum.


def _fake_bosz_shard(n_pix, seed=0):
    """Two whitespace columns, flux and continuum, gzipped, which is the real BOSZ layout."""
    rng = np.random.default_rng(seed)
    continuum = 1e6 * np.exp(-0.3 * np.linspace(0.0, 1.0, n_pix))
    flux = continuum * (1.0 - 0.4 * rng.random(n_pix))
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb") as handle:
        np.savetxt(handle, np.column_stack([flux, continuum]), fmt="%.6e")
    return buffer.getvalue()


@pytest.fixture
def offline_registry(monkeypatch, tmp_path):
    """A tiny BOSZ-shaped library whose downloads are served from memory."""
    monkeypatch.setenv("ALBIREO_DATA_DIR", str(tmp_path))
    wave = np.linspace(4000.0, 7000.0, 400)
    entry = dataclasses.replace(
        lib_mod._LIBRARIES["bosz2024-fgk-r20000"],
        name="test-grid",
        axes={"teff": [5000.0, 5250.0], "logg": [4.0, 4.5], "mh": [0.0, 0.25]},
        download_mb=1.0,
    )
    monkeypatch.setitem(lib_mod._LIBRARIES, "test-grid", entry)

    calls: list[str] = []

    def fake_download(url, destination, attempts=4):
        calls.append(url)
        if url.endswith(".txt"):  # the shared wavelength grid
            destination.write_text("\n".join(f"{w:.7e}" for w in wave))
        else:
            destination.write_bytes(_fake_bosz_shard(wave.size, seed=len(calls)))

    monkeypatch.setattr(lib_mod, "_download_with_retries", fake_download)
    # The medium check needs real line cores. A random spectrum has none, so the check
    # is not decisive, which is the branch this fixture exercises.
    return entry, calls


@pytest.fixture
def gapped_registry(monkeypatch, tmp_path):
    """A BOSZ-shaped library with one interior node unpublished (the archive returns 404)."""
    monkeypatch.setenv("ALBIREO_DATA_DIR", str(tmp_path))
    wave = np.linspace(4000.0, 7000.0, 400)
    entry = dataclasses.replace(
        lib_mod._LIBRARIES["bosz2024-fgk-r20000"],
        name="gapped-grid",
        axes={"teff": [5000.0, 5250.0], "logg": [4.0, 4.5], "mh": [0.0, 0.25, 0.5]},
        download_mb=1.0,
    )
    monkeypatch.setitem(lib_mod._LIBRARIES, "gapped-grid", entry)
    fixed = entry.fixed
    gap = lib_mod._bosz_url(
        5000.0,
        4.0,
        0.25,
        alpha=fixed["alpha"],
        carbon=fixed["carbon"],
        vmicro=fixed["vmicro"],
        resolution=int(fixed["resolution"]),
    )
    corner = lib_mod._bosz_url(
        5250.0,
        4.5,
        0.5,
        alpha=fixed["alpha"],
        carbon=fixed["carbon"],
        vmicro=fixed["vmicro"],
        resolution=int(fixed["resolution"]),
    )
    calls: list[str] = []

    def fake_download(url, destination, attempts=4):
        calls.append(url)
        if url in (gap, corner):
            raise urllib.error.HTTPError(url, 404, "not found", {}, None)
        if url.endswith(".txt"):
            destination.write_text("\n".join(f"{w:.7e}" for w in wave))
        else:
            destination.write_bytes(_fake_bosz_shard(wave.size, seed=len(calls)))

    monkeypatch.setattr(lib_mod, "_download_with_retries", fake_download)
    return entry, calls


def test_a_bracketed_gap_is_filled_and_an_unbracketed_one_dropped(gapped_registry):
    """The interior gap is filled, keeping the box complete. The unbracketed corner is dropped."""
    library = ab.fetch_library("gapped-grid", progress=False)
    # Twelve nodes are requested and two are unpublished. The interior one is filled and
    # the corner is dropped.
    assert library.n_nodes == 11
    assert library.meta["n_missing"] == 2
    assert library.meta["n_filled"] == 1 and library.meta["n_dropped"] == 1
    (filled,) = library.meta["filled_nodes"]
    assert (filled["teff"], filled["logg"], filled["mh"]) == (5000.0, 4.0, 0.25)
    assert filled["axis"] == "mh" and filled["weight"] == pytest.approx(0.5)
    assert filled["between"] == [[5000.0, 4.0, 0.0], [5000.0, 4.0, 0.5]]
    assert "filled_note" in library.meta and "missing_note" in library.meta
    assert "filled" in library.summary() and "1 node(s) by interpolation" in library.summary()

    def row(teff, logg, mh):
        hits = np.flatnonzero(
            (library.nodes[:, 0] == teff)
            & (library.nodes[:, 1] == logg)
            & (library.nodes[:, 2] == mh)
        )
        assert hits.size == 1
        return int(hits[0])

    filled_row = row(5000.0, 4.0, 0.25)
    lo, hi = row(5000.0, 4.0, 0.0), row(5000.0, 4.0, 0.5)
    np.testing.assert_allclose(
        library.normalized[filled_row], 0.5 * (library.normalized[lo] + library.normalized[hi])
    )
    np.testing.assert_allclose(
        library.log_continuum[filled_row],
        0.5 * (library.log_continuum[lo] + library.log_continuum[hi]),
    )
    # The dropped corner leaves the box irregular here. On the real grid, whose only gap is
    # interior, the fill restores the cubic.
    assert library.axes() is None
    cached = ab.fetch_library("gapped-grid", progress=False)
    assert cached.meta["filled_nodes"] == library.meta["filled_nodes"]


def test_bracketing_prefers_metallicity_then_gravity_then_temperature():
    nodes = [
        (5000.0, 4.0, 0.0),
        (5000.0, 4.0, 0.5),
        (5000.0, 3.5, 0.25),
        (5000.0, 4.5, 0.25),
        (4750.0, 4.0, 0.25),
        (5250.0, 4.0, 0.25),
        (5000.0, 4.0, 0.25),  # the gap, index 6
    ]
    names = ("teff", "logg", "mh")
    present = {lib_mod._node_key(n): i for i, n in enumerate(nodes) if i != 6}
    assert lib_mod._bracketing_neighbours(nodes, 6, present, names) == (0, 1, 0.5, "mh")
    without_mh = {k: v for k, v in present.items() if v not in (0, 1)}
    assert lib_mod._bracketing_neighbours(nodes, 6, without_mh, names) == (2, 3, 0.5, "logg")
    only_teff = {k: v for k, v in present.items() if v in (4, 5)}
    assert lib_mod._bracketing_neighbours(nodes, 6, only_teff, names) == (4, 5, 0.5, "teff")
    assert lib_mod._bracketing_neighbours(nodes, 6, {}, names) is None
    # An edge node has no bracket along an axis it bounds.
    edge = [*nodes, (5000.0, 4.0, -0.5)]
    assert lib_mod._bracketing_neighbours(edge, 7, present, names) is None


def test_the_registry_lists_what_it_can_build():
    names = ab.library_names()
    assert "bosz2024-fgk-r20000" in names
    assert {"bosz2024-hot-r20000", "bosz2024-hot-rvs"} <= set(names)
    assert {"bosz2024-fgk-r50000", "bosz2024-hot-r50000"} <= set(names)
    assert {"bosz2024-lateb-r20000", "bosz2024-lateb-rvs"} <= set(names)
    assert {"tlusty-bstar2006-r20000", "tlusty-bstar2006-rvs"} <= set(names)
    assert names == sorted(names)


@pytest.mark.parametrize(
    ("name", "twin", "n_nodes", "download_mb", "cache_mb"),
    [
        ("bosz2024-fgk-r50000", "bosz2024-fgk-r20000", 455, 1370.6, 112.5),
        ("bosz2024-hot-r50000", "bosz2024-hot-r20000", 364, 1139.9, 93.1),
    ],
)
def test_the_r50000_boxes_are_their_r20000_twins_at_the_sharper_product(
    name, twin, n_nodes, download_mb, cache_mb
):
    """Same nodes, band, medium and composition as the R = 20,000 entry, at R = 50,000.

    The download is the sum of the archive's file sizes on 2026-10-19, the shared wavelength
    file included, and the cache is the file built that day (64,956 pixels per node). The
    caveat states the instruments the library is sharper than.
    """
    entry, other = lib_mod._LIBRARIES[name], lib_mod._LIBRARIES[twin]
    assert entry.axes is other.axes and entry.wave_range == other.wave_range
    assert entry.medium == other.medium == "air" and entry.label_names == other.label_names
    assert entry.fixed == {**other.fixed, "resolution": 50000}
    assert entry.known_gaps == other.known_gaps
    info = ab.library_info(name)
    assert info["n_nodes"] == n_nodes and info["download_mb"] == download_mb
    assert info["cache_mb"] == cache_mb
    assert info["licence"] == "CC BY 4.0" and info["doi"] == "10.17909/T95G68"
    caveat = next(c for c in info["caveats"] if "R = 50,000" in c)
    assert "2.55 km/s" in caveat and "smoothing=" in caveat
    url = lib_mod._bosz_url(6000.0, 4.0, 0.0, **entry.fixed)
    assert url == (
        "https://archive.stsci.edu/hlsps/bosz/bosz2024/r50000/m+0.00/"
        "bosz2024_mp_t6000_g+4.0_m+0.00_a+0.00_c+0.00_v2_r50000_resam.txt.gz"
    )
    assert lib_mod._bosz_wave_url(50000).endswith("/wavelength_grids/bosz2024_wave_r50000.txt")


R50000_SHARDS = Path(__file__).resolve().parent / "data" / "bosz2024_r50000_shards.txt"


def test_every_node_the_r50000_boxes_request_is_published():
    """The archive index harvested 2026-10-19 holds every node of both boxes but one.

    The one is the FGK box's documented gap, (5750 K, log g 3.0, [M/H] -0.75), absent at
    R = 50,000 as at R = 20,000 and filled by the ingest. A change to the axes, to the
    atmosphere dispatch or to the file-name convention appears here as an absent name rather
    than as a 404 partway through a 1.4 GB build.
    """
    lines = R50000_SHARDS.read_text(encoding="utf-8").splitlines()
    published = {line for line in lines if line and not line.startswith("#")}
    assert len(published) == 979
    gap = "bosz2024_ms_t5750_g+3.0_m-0.75_a+0.00_c+0.00_v2_r50000_resam.txt.gz"
    for name, expected_missing in (
        ("bosz2024-fgk-r50000", {gap}),
        ("bosz2024-hot-r50000", set()),
    ):
        entry = lib_mod._LIBRARIES[name]
        requested = {
            lib_mod._bosz_filename(teff, logg, mh, **entry.fixed)
            for teff in entry.axes["teff"]
            for logg in entry.axes["logg"]
            for mh in entry.axes["mh"]
        }
        assert requested - published == expected_missing, name


@pytest.mark.parametrize("name", ["bosz2024-hot-rvs", "bosz2024-hot-r20000"])
def test_the_hot_box_is_registered_as_the_archive_publishes_it(name):
    """Both hot entries have the same 364 nodes and the same shards, in two bands.

    The numbers are the archive's, measured on its index on 2026-09-10, so this test detects
    a silent change to the registered box.
    """
    entry = lib_mod._LIBRARIES[name]
    assert isinstance(entry, lib_mod._Library)
    assert entry.name == name
    assert entry.source == "bosz2024" and entry.medium == "air"
    assert entry.axes is lib_mod._BOSZ_HOT_AXES
    assert entry.fixed is lib_mod._BOSZ_FIXED
    assert set(entry.axes) == set(entry.label_names)

    info = ab.library_info(name)
    assert info["n_nodes"] == 364
    assert (info["axes"]["teff"][0], info["axes"]["teff"][-1]) == (7000.0, 10000.0)
    assert info["axes"]["logg"] == [3.5, 4.0, 4.5, 5.0]
    assert info["axes"]["mh"] == [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5]
    # Every node is published, so nothing is filled and nothing is dropped. The box is
    # complete and the cubic applies with no caveat about an interpolated node.
    assert info["known_gaps"] == []
    assert info["download_mb"] == 532.0
    assert info["wave_range"] == ((8350.0, 8850.0) if name.endswith("rvs") else (4000.0, 7000.0))
    assert any("MARCS/ATLAS9 boundary" in c for c in info["caveats"])
    assert any("Paschen" in c for c in info["caveats"])
    # Only the RVS entry is used with a vacuum-scale instrument.
    assert any("vacuum" in c for c in info["caveats"]) is name.endswith("rvs")


@pytest.mark.parametrize("name", ab.library_names())
def test_every_entry_carries_its_provenance(name):
    """A library without a licence and a citation is not redistributable or publishable."""
    info = ab.library_info(name)
    for key in ("description", "licence", "citation", "medium", "wave_range", "upstream_note"):
        assert info[key], f"{name} is missing {key}"
    assert info["wave_range"][0] < info["wave_range"][1]
    assert info["caveats"], f"{name} records no caveats, which is never true of a real grid"


def test_an_unknown_name_lists_the_known_ones():
    with pytest.raises(KeyError, match="bosz2024-fgk-r20000"):
        ab.library_info("no-such-grid")


def test_bosz_urls_match_the_archive():
    """The URL was confirmed against files fetched from MAST on 2026-08-27.

    Two of its parts are not what a careful reading of the documentation would give: Teff
    is not zero-padded, and the atmosphere code changes across the grid. An error in either
    gives a 404.
    """
    url = lib_mod._bosz_url(6000.0, 4.0, 0.0, alpha=0.0, carbon=0.0, vmicro=2, resolution=20000)
    assert url == (
        "https://archive.stsci.edu/hlsps/bosz/bosz2024/r20000/m+0.00/"
        "bosz2024_mp_t6000_g+4.0_m+0.00_a+0.00_c+0.00_v2_r20000_resam.txt.gz"
    )
    assert "_t6000_" in url and "_t06000_" not in url


@pytest.mark.parametrize(
    ("teff", "logg", "code"),
    [
        (4000.0, 3.0, "ms"),  # MARCS spherical below log g 3.5
        (4000.0, 3.5, "mp"),  # plane-parallel at and above it
        (7000.0, 4.5, "mp"),
        (7750.0, 4.0, "mp"),  # inside the 7500-8000 overlap, where both families exist
        (8000.0, 4.0, "mp"),  # MARCS is used in the 7500-8000 overlap, so one family throughout
        (8250.0, 4.0, "ap"),  # the first ATLAS9 node of the hot box
        (9000.0, 4.0, "ap"),  # ATLAS9 above it
    ],
)
def test_the_atmosphere_code_follows_the_archive(teff, logg, code):
    assert lib_mod._bosz_atmosphere(teff, logg) == code


def test_the_hot_box_crosses_the_atmosphere_seam_where_its_caveat_says():
    """There is one crossing, between 8000 and 8250 K, and the caveat quotes both numbers.

    The hot box is the first registered library to span both model-atmosphere families, so
    the location of the change of code is part of what the entry documents. It is stated in
    prose in the caveats and computed here.
    """
    axis = lib_mod._BOSZ_HOT_AXES["teff"]
    families = [lib_mod._bosz_atmosphere(teff, 4.0) for teff in axis]
    assert families == ["mp"] * 5 + ["ap"] * 8
    first_atlas = families.index("ap")
    assert (axis[first_atlas - 1], axis[first_atlas]) == (8000.0, 8250.0)
    seam = next(c for c in lib_mod._BOSZ_HOT_CAVEATS if "MARCS/ATLAS9 boundary" in c)
    assert "between 8000 and 8250 K" in seam


def test_every_registered_bosz_box_has_uniformly_spaced_axes():
    """A registered box has equal steps along every axis, where the cubic is Catmull-Rom.

    ``_axis_weights`` uses the spline in its uniform-parameter form on an axis of equal
    steps: the tangent at a node is the difference of its two neighbours over twice the
    step. On unequal steps it takes the tangent of the parabola through the three nodes
    instead, another interpolant, to which the measured interpolation errors of the
    registry do not apply. BOSZ's temperature axis changes step twice, 100 K below 4000 K
    and 500 K above 12,000 K. A registered box is therefore in part a choice of a range
    over which the step is constant, and this test asserts that choice.
    """
    boxes = [entry for entry in lib_mod._LIBRARIES.values() if entry.source == "bosz2024"]
    assert len(boxes) >= 4
    for entry in boxes:
        for label, values in entry.axes.items():
            steps = np.diff(np.asarray(values, dtype=float))
            assert steps.size >= 1, f"{entry.name}: the {label} axis has a single node"
            np.testing.assert_allclose(
                steps,
                steps[0],
                rtol=0.0,
                atol=1e-9,
                err_msg=f"{entry.name}: the {label} axis is not uniformly spaced",
            )


HOT_SHARDS = Path(__file__).resolve().parent / "data" / "bosz2024_hot_shards.txt"


def test_every_node_the_hot_box_requests_is_published():
    """The 364 names the box would fetch are in the archive index harvested 2026-09-10.

    The fixture is the harvested listing rather than a regeneration of the axes. It holds
    every published metallicity over the box's temperature and gravity range, fourteen
    against the box's seven, including the hole at (7750 K, log g +4.0, [M/H] -1.25) that
    the box's [M/H] axis avoids. A change to the axes, to the atmosphere dispatch or to
    the file-name convention therefore appears here as a name that is absent from the
    archive, rather than as a 404 partway through a 532 MB build.
    """
    lines = HOT_SHARDS.read_text(encoding="utf-8").splitlines()
    published = {line for line in lines if line and not line.startswith("#")}
    assert len(published) == 895

    axes = lib_mod._BOSZ_HOT_AXES
    requested = {
        lib_mod._bosz_filename(teff, logg, mh, **lib_mod._BOSZ_FIXED)
        for teff in axes["teff"]
        for logg in axes["logg"]
        for mh in axes["mh"]
    }
    assert len(requested) == 364
    assert requested <= published, sorted(requested - published)[:5]

    # This pair shows that the listing is a harvest and not a product of the axes.
    stem = "bosz2024_mp_t7750_g+4.0_m{}_a+0.00_c+0.00_v2_r20000_resam.txt.gz"
    assert stem.format("-1.25") not in published
    assert stem.format("-1.00") in published


LATEB_SHARDS = Path(__file__).resolve().parent / "data" / "bosz2024_lateb_shards.txt"


@pytest.mark.parametrize("name", ["bosz2024-lateb-rvs", "bosz2024-lateb-r20000"])
def test_the_late_b_box_is_registered_as_the_archive_publishes_it(name):
    """Both late-B entries have the same 455 nodes and the same shards, in two bands.

    The numbers are the archive's, measured on its indexes and by one HEAD request per node
    on 2026-12-16, so this test detects a silent change to the registered box. The
    statements a user must read beside a number from the box are in its caveats: that it
    is LTE, the crossvalidated interpolation error, and the hydrogen lines of its band.
    """
    entry = lib_mod._LIBRARIES[name]
    assert entry.name == name
    assert entry.source == "bosz2024" and entry.medium == "air"
    assert entry.axes is lib_mod._BOSZ_LATEB_AXES
    assert entry.fixed is lib_mod._BOSZ_FIXED
    assert set(entry.axes) == set(entry.label_names)

    info = ab.library_info(name)
    assert info["n_nodes"] == 455
    assert info["axes"]["teff"] == [float(t) for t in range(10000, 16001, 500)]
    assert info["axes"]["logg"] == [3.0, 3.5, 4.0, 4.5, 5.0]
    assert info["axes"]["mh"] == [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5]
    assert info["known_gaps"] == []
    assert info["download_mb"] == 687.8
    rvs = name.endswith("rvs")
    assert info["cache_mb"] == (4.9 if rvs else 51.4)
    assert info["wave_range"] == ((8350.0, 8850.0) if rvs else (4000.0, 7000.0))
    assert info["licence"] == "CC BY 4.0" and info["doi"] == "10.17909/T95G68"
    caveats = info["caveats"]
    assert any(c.startswith("Everything is LTE") and "16,000 K" in c for c in caveats)
    # The crossvalidated error of both builds, measured by scripts/bosz_lateb_checks.py.
    crossval = next(c for c in caveats if "crossval_library" in c)
    assert "1000 K" in crossval and "0.21%" in crossval and "0.093%" in crossval
    assert any("Paschen" in c for c in caveats) is rvs
    assert any("Balmer" in c for c in caveats) is not rvs
    # Only the RVS entry is used with a vacuum-scale instrument.
    assert any("in_medium('vacuum')" in c for c in caveats) is rvs


def test_every_node_the_late_b_box_requests_is_published():
    """The 455 names the box would fetch are in the archive index harvested 2026-12-16.

    The listing holds every published metallicity over 10,000-16,000 K from log g 2.5 up.
    It also records the two facts the axes rest on: the grid steps by 250 K up to
    12,000 K, of which the box takes every second node, and log g 2.5 stops at 12,000 K,
    so that 3.0 is the lowest gravity at which a box can reach 16,000 K.
    """
    lines = LATEB_SHARDS.read_text(encoding="utf-8").splitlines()
    published = {line for line in lines if line and not line.startswith("#")}
    assert len(published) == 1316

    axes = lib_mod._BOSZ_LATEB_AXES
    requested = {
        lib_mod._bosz_filename(teff, logg, mh, **lib_mod._BOSZ_FIXED)
        for teff in axes["teff"]
        for logg in axes["logg"]
        for mh in axes["mh"]
    }
    assert len(requested) == 455
    assert requested <= published, sorted(requested - published)[:5]

    stem = "bosz2024_ap_t{}_g{}_m+0.00_a+0.00_c+0.00_v2_r20000_resam.txt.gz"
    assert stem.format(10250, "+4.0") in published  # published, and skipped by the box
    assert stem.format(12000, "+2.5") in published
    assert stem.format(12500, "+2.5") not in published


def test_the_late_b_box_continues_the_hot_box_in_one_model_family():
    """Its bottom node is the hot box's top node, and every node is ATLAS9.

    The hot box crosses the MARCS/ATLAS9 seam at 8125 K. The late-B box lies wholly above
    it, so no stencil in it mixes the two codes and it carries no seam caveat.
    """
    hot, lateb = lib_mod._BOSZ_HOT_AXES, lib_mod._BOSZ_LATEB_AXES
    assert lateb["teff"][0] == hot["teff"][-1] == 10000.0
    assert lateb["teff"][-1] == 16000.0  # the top of the grid
    assert lateb["mh"] == hot["mh"]
    assert set(hot["logg"]) < set(lateb["logg"])
    families = {lib_mod._bosz_atmosphere(t, g) for t in lateb["teff"] for g in lateb["logg"]}
    assert families == {"ap"}
    for name in ("bosz2024-lateb-rvs", "bosz2024-lateb-r20000"):
        assert not any("MARCS/ATLAS9" in c for c in ab.library_info(name)["caveats"])


def test_the_late_b_box_names_what_its_top_does_against_the_non_lte_grid():
    """Where it overlaps BSTAR2006 the box states the label offsets the choice causes."""
    for name in ("bosz2024-lateb-rvs", "bosz2024-lateb-r20000"):
        caveats = ab.library_info(name)["caveats"]
        overlap = next(c for c in caveats if "tlusty-bstar2006" in c)
        assert "0.19-0.28 dex high in log g" in overlap
        assert "746-2163 K cool in the RVS band" in overlap
    assert lib_mod._TLUSTY_BSTAR_AXES["teff"][0] == 15000.0
    assert lib_mod._BOSZ_LATEB_AXES["teff"][-1] == 16000.0


TLUSTY_MEMBERS = (
    Path(__file__).resolve().parent / "data" / "tlusty_bstar2006_BGvispec_v2_members.txt"
)


@pytest.mark.parametrize("name", ["tlusty-bstar2006-rvs", "tlusty-bstar2006-r20000"])
def test_the_bstar2006_box_is_registered_as_the_archive_holds_it(name):
    """16 temperatures by 8 gravities at one composition, with its terms and its source."""
    info = ab.library_info(name)
    assert info["source"] == "tlusty-bstar2006"
    assert info["label_names"] == ("teff", "logg")
    assert info["axes"]["teff"] == [float(t) for t in range(15000, 30001, 1000)]
    assert info["axes"]["logg"] == pytest.approx([3.0 + 0.25 * i for i in range(8)])
    assert info["n_nodes"] == 128
    assert info["fixed"] == {"mh": 0.0, "composition": "BG", "vmicro": 2, "resolution": 20000}
    assert info["medium"] == "air"
    assert info["download_mb"] == pytest.approx(359.1)
    assert "Non-commercial" in info["licence"] and "redistribution" in info["licence"]
    assert "Lanz & Hubeny 2007" in info["citation"]
    rvs = name.endswith("rvs")
    assert info["cache_mb"] == (1.8 if rvs else 15.0)
    caveats = " ".join(info["caveats"])
    for phrase in ("Internet Archive", "Non-LTE", "Fixed", "FWHM lambda/20,000"):
        assert phrase in caveats, phrase
    # The crossvalidated error and the comparison with the LTE box, measured by
    # scripts/tlusty_bstar2006_checks.py.
    crossval = next(c for c in info["caveats"] if c.startswith("crossval_library"))
    assert "2000 K, 0.5 dex" in crossval
    assert ("0.061%" if rvs else "0.075%") in crossval
    assert ("bosz2024-lateb-rvs" if rvs else "bosz2024-lateb-r20000") in caveats
    assert ("Paschen" in caveats) is rvs
    assert ("Balmer" in caveats) is not rvs
    pinned = lib_mod._TLUSTY_ARCHIVES[("BG", 2)]
    assert pinned.n_bytes == 359_065_600
    assert pinned.url.endswith("/Tlusty2002/database/BGvispec_v2.tar")
    assert "web.archive.org/web/20201229054924id_/" in pinned.url


def test_every_node_the_bstar2006_box_requests_is_in_the_archive():
    """Both files of the 128 models are members of the archive, read on 2026-12-17.

    The listing also records the edge the box rests on: log g 3.0 is the lowest gravity
    present at every temperature (it starts at 1.75 at 15,000 K and at 3.00 at 30,000 K).
    """
    lines = TLUSTY_MEMBERS.read_text(encoding="utf-8").splitlines()
    members = {line for line in lines if line and not line.startswith("#")}
    assert len(members) == 326  # 163 models, a spectrum and a continuum each

    axes = lib_mod._TLUSTY_BSTAR_AXES
    requested = {
        lib_mod._tlusty_member("BG", teff, logg, 2, kind)
        for teff in axes["teff"]
        for logg in axes["logg"]
        for kind in (7, 17)
    }
    assert len(requested) == 256
    assert requested <= members, sorted(requested - members)[:5]
    assert "BG15000g175v2.vis.7.gz" in members
    assert "BG30000g300v2.vis.7.gz" in members
    assert "BG30000g275v2.vis.7.gz" not in members


def test_the_bstar2006_axes_are_uniform_for_the_cubic():
    for label, values in lib_mod._TLUSTY_BSTAR_AXES.items():
        steps = np.diff(np.asarray(values, dtype=float))
        np.testing.assert_allclose(steps, steps[0], rtol=0.0, atol=1e-9, err_msg=label)


_LINE_CENTRE = 5050.0
_LINE_SIGMA_KMS = 10.0
_LINE_DEPTH = 0.5


def _fake_tlusty_member(wave, flux):
    """Two whitespace columns with E exponents, gzipped: the BSTAR2006 member layout."""
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb") as handle:
        np.savetxt(handle, np.column_stack([wave, flux]), fmt="%12.5f %14.5E")
    return buffer.getvalue()


def _fake_tlusty_archive(nodes, composition="BG", vmicro=2):
    """A tar of one spectrum and one continuum per node, with a single Gaussian line.

    The spectra are sampled irregularly at about 270,000 per Angstrom ratio, as upstream,
    and the continuum on a coarse grid of its own. The line is the same at every node; the
    continuum level scales with the node index so that the rows can be told apart.
    """
    rng = np.random.default_rng(3)
    steps = (4900.0 / 270000.0) * (0.5 + rng.random(20000))
    wave = 4900.0 + np.cumsum(steps)
    wave = wave[wave < 5200.0]
    cont_wave = np.linspace(4890.0, 5210.0, 300)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for index, (teff, logg) in enumerate(nodes):
            level = 1e7 * (1.0 + index)
            continuum = level * (1.0 + 1e-4 * (cont_wave - 5000.0))
            velocity = (wave - _LINE_CENTRE) / _LINE_CENTRE * 299_792.458
            line = 1.0 - _LINE_DEPTH * np.exp(-0.5 * (velocity / _LINE_SIGMA_KMS) ** 2)
            flux = level * (1.0 + 1e-4 * (wave - 5000.0)) * line
            for kind, payload in (
                (7, _fake_tlusty_member(wave, flux)),
                (17, _fake_tlusty_member(cont_wave, continuum)),
            ):
                info = tarfile.TarInfo(
                    lib_mod._tlusty_member(composition, teff, logg, vmicro, kind)
                )
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
    return buffer.getvalue()


@pytest.fixture
def offline_tlusty(monkeypatch, tmp_path):
    """A 2 x 2 BSTAR2006-shaped library whose archive is served in ranges from memory."""
    monkeypatch.setenv("ALBIREO_DATA_DIR", str(tmp_path))
    axes = {"teff": [15000.0, 16000.0], "logg": [3.0, 3.25]}
    entry = dataclasses.replace(
        lib_mod._LIBRARIES["tlusty-bstar2006-rvs"],
        name="test-tlusty",
        axes=axes,
        wave_range=(5000.0, 5100.0),
        fixed={**lib_mod._TLUSTY_BSTAR_FIXED, "composition": "BT"},
    )
    monkeypatch.setitem(lib_mod._LIBRARIES, "test-tlusty", entry)
    payload = _fake_tlusty_archive(
        [(t, g) for t in axes["teff"] for g in axes["logg"]], composition="BT"
    )
    pinned = lib_mod._PinnedArchive(
        url="https://example.invalid/BTvispec_v2.tar",
        n_bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
    )
    monkeypatch.setitem(lib_mod._TLUSTY_ARCHIVES, ("BT", 2), pinned)
    monkeypatch.setattr(lib_mod, "_RANGE_BYTES", 1 << 18)
    served = {"payload": payload, "ranges": []}

    def fake_range(url, start, stop):
        served["ranges"].append((start, stop))
        return served["payload"][start:stop]

    monkeypatch.setattr(lib_mod, "_fetch_range", fake_range)
    return entry, served


def test_a_tlusty_build_is_fetched_in_ranges_once_and_cached(offline_tlusty):
    _, served = offline_tlusty
    first = ab.fetch_library("test-tlusty", progress=False)
    n_ranges = -(-len(served["payload"]) // lib_mod._RANGE_BYTES)
    assert n_ranges >= 2
    assert len(served["ranges"]) == n_ranges
    assert served["ranges"][-1][1] == len(served["payload"])

    assert first.label_names == ("teff", "logg")
    assert first.nodes.tolist() == [
        [15000.0, 3.0],
        [15000.0, 3.25],
        [16000.0, 3.0],
        [16000.0, 3.25],
    ]
    assert first.medium == "air"
    assert first.resolving_power == 20000.0
    assert first.meta["mh"] == 0.0
    assert first.meta["archive_sha256"] == lib_mod._TLUSTY_ARCHIVES[("BT", 2)].sha256
    steps = np.diff(np.log(first.wave))
    np.testing.assert_allclose(steps, lib_mod._TLUSTY_LN_STEP, rtol=1e-9)
    assert first.wave[0] == pytest.approx(5000.0) and first.wave[-1] <= 5100.0

    second = ab.fetch_library("test-tlusty", progress=False)
    assert len(served["ranges"]) == n_ranges, "a cache hit must not touch the network"
    assert np.array_equal(first.normalized, second.normalized)


def test_a_tlusty_spectrum_is_normalized_and_broadened_to_the_declared_resolution(
    offline_tlusty,
):
    """A Gaussian line of 10 km/s convolved with FWHM lambda/20,000 keeps its equivalent width
    and takes the quadrature width; the continuum is the upstream Eddington flux."""
    library = ab.fetch_library("test-tlusty", progress=False)
    sigma_lsf = 299_792.458 / (20000.0 * 2.0 * np.sqrt(2.0 * np.log(2.0)))
    sigma = np.hypot(_LINE_SIGMA_KMS, sigma_lsf)
    velocity = (library.wave - _LINE_CENTRE) / _LINE_CENTRE * 299_792.458
    expected = 1.0 - _LINE_DEPTH * (_LINE_SIGMA_KMS / sigma) * np.exp(
        -0.5 * (velocity / sigma) ** 2
    )
    # Linear interpolation between the upstream samples, about 1.1 km/s apart, leaves the
    # core of the 10 km/s line 4e-4 shallow; the equivalent width below is unaffected.
    for row in range(library.n_nodes):
        np.testing.assert_allclose(library.normalized[row], expected, atol=1e-3)
    width = np.trapezoid(1.0 - library.normalized[0], library.wave)
    true_width = _LINE_DEPTH * np.sqrt(2.0 * np.pi) * _LINE_SIGMA_KMS * _LINE_CENTRE / 299_792.458
    assert width == pytest.approx(true_width, rel=1e-3)
    level = 1e7 * (1.0 + np.arange(4))[:, None] * (1.0 + 1e-4 * (library.wave - 5000.0))
    np.testing.assert_allclose(library.log_continuum, np.log(level), atol=1e-5)
    assert library.meta["continuum_unit"] == lib_mod._EDDINGTON_FLUX


def test_a_tlusty_archive_that_differs_from_the_pin_is_refused(offline_tlusty):
    _, served = offline_tlusty
    tampered = bytearray(served["payload"])
    tampered[-1] ^= 0xFF
    served["payload"] = bytes(tampered)
    with pytest.raises(ValueError, match="not the pinned"):
        ab.fetch_library("test-tlusty", progress=False)
    raw = lib_mod._raw_tlusty_dir()
    assert not list(raw.glob("*")), "a refused archive must leave nothing behind"


def test_a_server_that_ignores_the_byte_range_is_refused(monkeypatch):
    class Unranged(io.BytesIO):
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(lib_mod.urllib.request, "urlopen", lambda *a, **k: Unranged(b"x" * 8))
    with pytest.raises(RuntimeError, match="206"):
        lib_mod._fetch_range("https://example.invalid/a.tar", 0, 4)


def test_a_model_missing_from_the_archive_is_named(offline_tlusty, monkeypatch):
    entry, _ = offline_tlusty
    widened = dataclasses.replace(entry, axes={"teff": [15000.0, 17000.0], "logg": [3.0, 3.25]})
    monkeypatch.setitem(lib_mod._LIBRARIES, "test-tlusty", widened)
    with pytest.raises(ValueError, match=r"BT17000g300v2\.vis\.7\.gz is not in the archive"):
        ab.fetch_library("test-tlusty", progress=False)


def test_a_build_downloads_once_and_is_cached(offline_registry):
    _, calls = offline_registry
    first = ab.fetch_library("test-grid", progress=False)
    assert first.nodes.shape == (8, 3)
    assert len(calls) == 9  # eight nodes and one shared wavelength grid

    second = ab.fetch_library("test-grid", progress=False)
    assert len(calls) == 9, "a cache hit must not touch the network"
    # The results are bit-identical. The build path reads back what it wrote, so a warm
    # cache and a cold one cannot return different precision.
    assert np.array_equal(first.normalized, second.normalized)
    assert np.array_equal(first.log_continuum, second.log_continuum)


def test_the_build_is_reproducible_across_machines(offline_registry):
    """The digest is over the arrays, not the file, so npz framing cannot change it."""
    built = ab.fetch_library("test-grid", progress=False)
    digest = built.meta["content_sha256"]
    assert digest == lib_mod._content_digest(built)

    path = lib_mod._library_cache_path(lib_mod._LIBRARIES["test-grid"])
    reloaded = lib_mod.load_library(path)
    assert lib_mod._content_digest(reloaded) == digest


def test_the_bosz_continuum_is_labelled_as_the_eddington_flux(offline_registry):
    """BOSZ 2024 stores H_lambda, as TLUSTY does; a cache labelled earlier is relabelled
    when read, and its content digest still matches."""
    built = ab.fetch_library("test-grid", progress=False)
    assert built.meta["continuum_unit"] == lib_mod._EDDINGTON_FLUX
    assert "Eddington flux H_lambda" in lib_mod._EDDINGTON_FLUX

    path = lib_mod._library_cache_path(lib_mod._LIBRARIES["test-grid"])
    with np.load(path, allow_pickle=False) as handle:
        contents = {key: handle[key] for key in handle}
    meta = json.loads(str(contents["meta"]))
    meta["continuum_unit"] = "upstream BOSZ surface flux"
    contents["meta"] = np.asarray(json.dumps(meta))
    np.savez_compressed(path, **contents)

    again = ab.fetch_library("test-grid", progress=False)
    assert again.meta["continuum_unit"] == lib_mod._EDDINGTON_FLUX
    assert again.meta["content_sha256"] == built.meta["content_sha256"]
    assert lib_mod.load_library(path).meta["continuum_unit"] == lib_mod._EDDINGTON_FLUX


def test_a_corrupted_cache_is_caught_and_named(offline_registry):
    ab.fetch_library("test-grid", progress=False)
    path = lib_mod._library_cache_path(lib_mod._LIBRARIES["test-grid"])
    with np.load(path, allow_pickle=True) as handle:
        contents = {key: handle[key] for key in handle}
    contents["normalized"] = contents["normalized"] * 1.01
    np.savez_compressed(path, **contents)

    with pytest.raises(RuntimeError, match="clear_library_cache"):
        ab.fetch_library("test-grid", progress=False)


def test_an_interrupted_download_never_becomes_a_cache_entry(offline_registry, monkeypatch):
    """A shard transfer cut off part way leaves no file where a build would use it.

    Only the transfer is replaced, so the temporary file, its removal and the rename are
    those of the library. The wavelength grid arrives whole and the shards are cut.
    """
    serve = lib_mod._download_with_retries  # the fixture's in-memory server

    def explode(url, destination, *, timeout, user_agent):
        if url.endswith(".txt"):
            serve(url, destination)
            return destination.stat().st_size
        destination.write_bytes(b"half a fi")
        raise RuntimeError("connection reset")

    monkeypatch.setattr(lib_mod, "_download_with_retries", examples_mod._download_with_retries)
    monkeypatch.setattr(examples_mod, "_transfer", explode)
    with pytest.raises(RuntimeError, match="connection reset"):
        ab.fetch_library("test-grid", progress=False)

    path = lib_mod._library_cache_path(lib_mod._LIBRARIES["test-grid"])
    assert not path.is_file()
    raw = lib_mod._raw_dir()
    assert not list(raw.glob("*.gz")), "a partial transfer was left where a build would use it"
    assert not list(raw.glob("*.part")), "a temporary file was left behind"
    assert list(raw.glob("*.txt")), "the wavelength grid was not fetched"


def test_a_failed_download_cancels_the_queued_ones(offline_registry, monkeypatch):
    """An error other than a 404 ends the build without first running every queued
    download, each of which would retry with a back-off on a network that is down.

    The download that starts after the failure is held until the queued downloads are
    cancelled, so that the count does not depend on how quickly the build reacts; the build
    then waits for it to finish, as for any download in progress. Without the cancellation
    the held download is released by its timeout and the 16 queued after it run.
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor

    released = threading.Event()

    class Pool(ThreadPoolExecutor):
        def shutdown(self, wait=True, *, cancel_futures=False):
            if cancel_futures:
                released.set()
            super().shutdown(wait=wait, cancel_futures=cancel_futures)

    monkeypatch.setattr(lib_mod, "ThreadPoolExecutor", Pool)
    entry, _ = offline_registry
    many = dataclasses.replace(
        entry, axes={"teff": [5000.0, 5250.0, 5500.0], "logg": [4.0, 4.5, 5.0], "mh": [0.0, 0.25]}
    )
    monkeypatch.setitem(lib_mod._LIBRARIES, "test-grid", many)
    wave = np.linspace(4000.0, 7000.0, 400)
    calls: list[str] = []
    finished = threading.Event()

    def failing(url, destination, attempts=4):
        calls.append(url)
        if url.endswith(".txt"):
            destination.write_text("\n".join(f"{w:.7e}" for w in wave))
            return
        if len(calls) == 2:
            raise urllib.error.HTTPError(url, 503, "service unavailable", {}, None)
        if len(calls) == 3:
            released.wait(timeout=20.0)
        destination.write_bytes(_fake_bosz_shard(wave.size, seed=len(calls)))
        finished.set()

    monkeypatch.setattr(lib_mod, "_download_with_retries", failing)
    try:
        with pytest.raises(urllib.error.HTTPError):
            lib_mod.ingest_bosz("test-grid", jobs=1, progress=False)
        # The wavelength file, the shard that failed, and at most the one held, of the
        # wavelength file and 18 shards.
        n_calls = len(calls)
    finally:
        released.set()
    if n_calls == 3:
        # Let the held download end before the cache directory is torn down.
        assert finished.wait(timeout=20.0)
    assert n_calls <= 3


def test_a_band_can_be_narrowed_but_not_widened(offline_registry):
    inside = ab.fetch_library("test-grid", wave_range=(5000.0, 6000.0), progress=False)
    assert inside.wave.min() >= 5000.0 and inside.wave.max() <= 6000.0
    # A narrowed band is read-only like the whole one, so what is derived from it is kept.
    assert inside._is_immutable()
    grid = ab.LogGrid.from_wavelength_range(5100.0, 5900.0, dv_kms=40.0)
    assert inside.resampled_to(grid, medium="air") is inside.resampled_to(grid, medium="air")
    whole = ab.fetch_library("test-grid", progress=False)
    keep = (whole.wave >= 5000.0) & (whole.wave <= 6000.0)
    np.testing.assert_array_equal(inside.normalized, whole.normalized[:, keep])
    np.testing.assert_array_equal(inside.wave, whole.wave[keep])

    with pytest.raises(ValueError, match="was built over"):
        ab.fetch_library("test-grid", wave_range=(3000.0, 9000.0), progress=False)


def test_clearing_the_cache_keeps_the_raw_shards(offline_registry):
    ab.fetch_library("test-grid", progress=False)
    raw_before = sorted(p.name for p in lib_mod._raw_dir().glob("*"))
    assert raw_before

    removed = ab.clear_library_cache("test-grid")
    assert removed and not lib_mod._library_cache_path(lib_mod._LIBRARIES["test-grid"]).is_file()
    # Another band can be sliced from the raw shards without downloading them again.
    assert sorted(p.name for p in lib_mod._raw_dir().glob("*")) == raw_before

    assert ab.clear_library_cache("_raw")
    assert not list(lib_mod._raw_dir().glob("*"))


def test_a_declared_medium_is_checked_against_the_spectra(offline_registry, monkeypatch):
    """BOSZ changed convention between 2017 and 2024 under one name. The build therefore
    measures the medium and raises an error if it disagrees with the declared one."""
    entry = lib_mod._LIBRARIES["test-grid"]
    monkeypatch.setitem(
        lib_mod._LIBRARIES, "test-grid", dataclasses.replace(entry, medium="vacuum")
    )
    monkeypatch.setattr(
        lib_mod,
        "line_core_medium",
        lambda *a, **k: {"medium": "air", "ratio": 120.0, "n_lines": 6, "residuals": {}},
    )
    with pytest.raises(ValueError, match="upstream convention has moved"):
        ab.fetch_library("test-grid", progress=False)


def test_a_two_column_file_is_required(tmp_path):
    """The reader states the format it expects rather than silently taking column 0."""
    path = tmp_path / "wrong.txt.gz"
    with gzip.open(path, "wt") as handle:
        np.savetxt(handle, np.ones((10, 3)))
    with pytest.raises(ValueError, match="two columns"):
        lib_mod._read_bosz_shard(path, np.arange(10))


def test_pollux_refuses_rather_than_guessing_a_format():
    """No parser is shipped for a file format that has not been examined."""
    with pytest.raises(NotImplementedError, match="pollux"):
        ab.ingest_pollux(None)


def test_a_single_valued_axis_is_constant_rather_than_nan():
    """A library sliced to one metallicity keeps its column.

    Unless this case is handled, the degenerate cell has lo == hi and the resulting 0/0
    gives a NaN at every pixel. No error is raised, and the only symptom is a fit that
    fails to converge.
    """
    wave = np.linspace(5000.0, 5010.0, 40)
    nodes = [(t, g, 0.0) for t in (6000.0, 6250.0) for g in (4.0, 4.5)]
    lib = SpectralLibrary(
        label_names=("teff", "logg", "mh"),
        nodes=np.asarray(nodes),
        normalized=np.full((4, wave.size), 0.9),
        log_continuum=np.zeros((4, wave.size)),
        wave=wave,
        medium="air",
    )
    out = np.asarray(library_interpolator(lib)(jnp.asarray([6100.0, 4.2, 0.0]))[0])
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out, 0.9)


@pytest.mark.parametrize("second_writer", ["during_transfer", "after_first_rename"])
def test_two_writers_of_one_shard_do_not_share_a_temporary_file(
    tmp_path, monkeypatch, second_writer
):
    """A second process that fetches a shard while the first one fetches it leaves the
    first one's file alone.

    Both wrote ``<name>.part``. A second writer that completed between the first one's
    download into that file and its rename moved the first writer's file into place, and
    the first writer's own rename then raised FileNotFoundError. The second writer runs
    here inside the first one's transfer, or just after its first rename. Only the
    transfer is replaced, so the temporary names and the renames are those of the library.
    """
    destination = tmp_path / "shard.gz"
    url = "https://example.invalid/shard.gz"
    targets: list[Path] = []
    replace = os.replace
    n_renames = 0

    def transfer(url, target, *, timeout, user_agent):
        targets.append(target)
        target.write_bytes(b"shard %d" % len(targets))
        if second_writer == "during_transfer" and len(targets) == 1:
            lib_mod._fetch_shard(url, destination)
        return target.stat().st_size

    def interleaved(src, dst):
        nonlocal n_renames
        n_renames += 1
        replace(src, dst)
        if second_writer == "after_first_rename" and n_renames == 1:
            lib_mod._fetch_shard(url, destination)

    monkeypatch.setattr(lib_mod, "_download_with_retries", examples_mod._download_with_retries)
    monkeypatch.setattr(examples_mod, "_transfer", transfer)
    monkeypatch.setattr(os, "replace", interleaved)
    assert lib_mod._fetch_shard(url, destination) == destination
    if second_writer == "during_transfer":
        assert len(targets) == 2 and targets[0] != targets[1]
    assert destination.read_bytes() in (b"shard 1", b"shard 2")
    assert [p.name for p in tmp_path.iterdir()] == ["shard.gz"]


@pytest.mark.parametrize("put_in_place", [True, False])
def test_a_refused_shard_rename_keeps_a_complete_shard_in_place(
    tmp_path, monkeypatch, put_in_place
):
    """On Windows a file that another process holds open cannot be replaced.

    A shard that another process has put in place is kept, and the call returns it.
    Without one the PermissionError is raised. The temporary file is removed in both
    cases.
    """
    destination = tmp_path / "shard.gz"
    replace = os.replace

    def transfer(url, target, *, timeout, user_agent):
        target.write_bytes(b"ours")
        return 4

    def refused(src, dst):
        if Path(dst) == destination:
            if put_in_place:
                destination.write_bytes(b"theirs")
            raise PermissionError(13, "Access is denied", str(dst))
        replace(src, dst)

    monkeypatch.setattr(lib_mod, "_download_with_retries", examples_mod._download_with_retries)
    monkeypatch.setattr(examples_mod, "_transfer", transfer)
    monkeypatch.setattr(os, "replace", refused)
    url = "https://example.invalid/shard.gz"
    if put_in_place:
        assert lib_mod._fetch_shard(url, destination) == destination
        assert destination.read_bytes() == b"theirs"
        assert [p.name for p in tmp_path.iterdir()] == ["shard.gz"]
    else:
        with pytest.raises(PermissionError):
            lib_mod._fetch_shard(url, destination)
        assert not list(tmp_path.iterdir())


def test_two_writers_of_one_library_do_not_share_a_temporary_file(tmp_path, monkeypatch):
    """A second process that saves the same library while the first is writing it leaves
    the first one's file alone, as for a shard."""
    wave = np.linspace(4500.0, 4600.0, 16)
    lib = SpectralLibrary(
        label_names=("teff", "logg"),
        nodes=np.asarray([(6000.0, 4.0), (6250.0, 4.0), (6000.0, 4.5), (6250.0, 4.5)]),
        normalized=np.full((4, wave.size), 0.9),
        log_continuum=np.zeros((4, wave.size)),
        wave=wave,
        medium="vacuum",
    )
    path = tmp_path / "shared.npz"
    savez = np.savez_compressed
    writes = []

    def interleaved(file, *args, **kwargs):
        writes.append(file)
        savez(file, *args, **kwargs)
        if len(writes) == 1:
            lib_mod.save_library(lib, path)

    monkeypatch.setattr(lib_mod.np, "savez_compressed", interleaved)
    assert lib_mod.save_library(lib, path) == path
    assert len(writes) == 2
    np.testing.assert_array_equal(lib_mod.load_library(path).nodes, lib.nodes)
    assert [p.name for p in tmp_path.iterdir()] == ["shared.npz"]


def test_saving_and_loading_round_trips(tmp_path):
    wave = np.linspace(4500.0, 4600.0, 64)
    rng = np.random.default_rng(3)
    lib = SpectralLibrary(
        label_names=("teff", "logg"),
        nodes=np.asarray([(6000.0, 4.0), (6250.0, 4.0), (6000.0, 4.5), (6250.0, 4.5)]),
        normalized=rng.random((4, wave.size)),
        log_continuum=rng.random((4, wave.size)),
        wave=wave,
        medium="vacuum",
        meta={"grid": "unit-test", "citation": "nobody 2026"},
    )
    path = lib_mod.save_library(lib, tmp_path / "round-trip.npz")
    back = lib_mod.load_library(path)

    assert back.label_names == lib.label_names
    assert back.medium == "vacuum"
    assert back.meta["citation"] == "nobody 2026"
    assert back.normalized.dtype == np.float64  # stored as float32, restored to x64
    # a library read from a file cannot be changed in place, so what is derived from it is kept
    assert back._is_immutable() and not back.normalized.flags.writeable
    np.testing.assert_array_equal(back.nodes, lib.nodes)
    np.testing.assert_allclose(back.normalized, lib.normalized, rtol=1e-6)
    with np.load(path, allow_pickle=False) as handle:
        assert handle["label_names"].dtype.kind == "U"  # text, not a pickled object array


class _Unpickled:
    """An object whose unpickling prints a marker, as a hostile cache file could run code."""

    def __reduce__(self):
        return (print, ("albireo-test: unpickled",))


def _earlier_form(path, label_names):
    """Rewrite a saved library with its label names in a pickled object array, the form
    save_library wrote before it stored them as text."""
    with np.load(path) as handle:
        contents = {key: handle[key] for key in handle.files if key != "label_names"}
    names = np.empty(len(label_names), dtype=object)
    names[:] = list(label_names)
    np.savez_compressed(path, label_names=names, **contents)


def test_a_library_file_is_read_without_unpickling(tmp_path, capsys):
    """A cache directory can be shared ($ALBIREO_DATA_DIR), and unpickling runs code."""
    lib = build_library(teff=TEFF[:2], logg=LOGG[:2], mh=MH[:2])
    path = lib_mod.save_library(lib, tmp_path / "hostile.npz")
    _earlier_form(path, [_Unpickled(), "logg", "mh"])
    with pytest.raises(ValueError, match="pickled object array"):
        lib_mod.load_library(path)
    assert "albireo-test: unpickled" not in capsys.readouterr().out


def test_a_library_in_the_earlier_form_is_read_with_its_label_names(tmp_path, offline_registry):
    """A file whose label names are a pickled object array is read with the names given,
    and a cache of the registry in that form is read with the registry's, which the
    recorded digest of the content covers."""
    lib = build_library(teff=TEFF[:2], logg=LOGG[:2], mh=MH[:2])
    path = lib_mod.save_library(lib, tmp_path / "earlier.npz")
    _earlier_form(path, lib.label_names)
    with pytest.raises(ValueError, match="label_names="):
        lib_mod.load_library(path)
    back = lib_mod.load_library(path, label_names=lib.label_names)
    assert back.label_names == lib.label_names and back._is_immutable()
    with pytest.raises(ValueError, match="not the"):
        lib_mod.load_library(lib_mod.save_library(back, path), label_names=("a", "b", "c"))

    built = ab.fetch_library("test-grid", progress=False)
    cache = lib_mod._library_cache_path(lib_mod._LIBRARIES["test-grid"])
    _earlier_form(cache, built.label_names)
    again = ab.fetch_library("test-grid", progress=False)
    assert again.label_names == built.label_names
    assert np.array_equal(again.normalized, built.normalized)


def test_the_refusal_of_the_earlier_form_gives_the_conversion(tmp_path):
    """A file named in a pipeline configuration is read by load_library alone, so the
    message carries the one call that rewrites the file."""
    lib = build_library(teff=TEFF[:2], logg=LOGG[:2], mh=MH[:2])
    path = lib_mod.save_library(lib, tmp_path / "earlier.npz")
    _earlier_form(path, lib.label_names)
    with pytest.raises(ValueError, match="pickled object array") as caught:
        lib_mod.load_library(path)
    call = (
        f"albireo.save_library(albireo.load_library({str(path)!r}, label_names=(...)), "
        f"{str(path)!r})"
    )
    assert call in str(caught.value)
    # The call runs as written once the names are filled in, and the file is then current.
    eval(call.replace("(...)", repr(lib.label_names)), {"albireo": ab})
    assert lib_mod.load_library(path).label_names == lib.label_names


def test_a_cache_that_disagrees_with_the_registry_names_the_remedy(offline_registry, monkeypatch):
    """Label names stored as text that differ from the registry's, whether written under
    another definition of the entry or edited afterwards, are refused by fetch_library
    with the instruction to clear the cache, as a corrupted file is."""
    entry, _ = offline_registry
    ab.fetch_library("test-grid", progress=False)
    cache = lib_mod._library_cache_path(entry)

    renamed = dataclasses.replace(entry, label_names=("teff", "logg", "feh"))
    monkeypatch.setitem(lib_mod._LIBRARIES, "test-grid", renamed)
    with pytest.raises(RuntimeError, match=r"registry declares .*clear_library_cache"):
        ab.fetch_library("test-grid", progress=False)

    monkeypatch.setitem(lib_mod._LIBRARIES, "test-grid", entry)
    with np.load(cache, allow_pickle=False) as handle:
        contents = {key: handle[key] for key in handle.files}
    contents["label_names"] = np.asarray(("teff", "logg", "feh"), dtype=np.str_)
    np.savez_compressed(cache, **contents)
    with pytest.raises(RuntimeError, match=r"hashes to .*clear_library_cache"):
        ab.fetch_library("test-grid", progress=False)


@pytest.mark.network
def test_the_archive_still_serves_what_the_registry_expects():
    """One live request checks the two facts that a silent upstream change would break.

    The request is small: it fetches headers for a single shard and no spectrum.
    """
    import urllib.request

    url = lib_mod._bosz_url(6000.0, 4.0, 0.0, alpha=0.0, carbon=0.0, vmicro=2, resolution=20000)
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "albireo test"})
    with urllib.request.urlopen(request, timeout=60) as response:
        assert response.status == 200
        assert int(response.headers["Content-Length"]) > 100_000


@pytest.mark.network
def test_the_archive_still_serves_the_top_of_the_late_b_box():
    """Headers for the box's hottest, lowest-gravity, most metal-poor corner; no spectrum."""
    import urllib.request

    url = lib_mod._bosz_url(16000.0, 3.0, -1.0, **lib_mod._BOSZ_FIXED)
    assert "/m-1.00/bosz2024_ap_t16000_g+3.0_m-1.00_" in url
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "albireo test"})
    with urllib.request.urlopen(request, timeout=60) as response:
        assert response.status == 200
        assert int(response.headers["Content-Length"]) > 1_000_000


@pytest.mark.network
def test_the_internet_archive_still_serves_the_pinned_bstar2006_file():
    """Headers and the first tar header of the pinned capture; no spectrum is fetched."""
    import urllib.request

    pinned = lib_mod._TLUSTY_ARCHIVES[("BG", 2)]
    request = urllib.request.Request(
        pinned.url, method="HEAD", headers={"User-Agent": "albireo test"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        assert response.status == 200
        assert int(response.headers["Content-Length"]) == pinned.n_bytes
    first = lib_mod._fetch_range(pinned.url, 0, 512)
    assert first[:23] == b"BG15000g175v2.vis.17.gz"


@pytest.mark.network
def test_the_archive_still_serves_the_r50000_product():
    """Headers for one R = 50,000 shard and its wavelength file; no spectrum is fetched."""
    import urllib.request

    fixed = lib_mod._LIBRARIES["bosz2024-fgk-r50000"].fixed
    for url, smallest in (
        (lib_mod._bosz_url(6000.0, 4.0, 0.0, **fixed), 2_000_000),
        (lib_mod._bosz_wave_url(50000), 10_000_000),
    ):
        request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "albireo test"})
        with urllib.request.urlopen(request, timeout=60) as response:
            assert response.status == 200
            assert int(response.headers["Content-Length"]) > smallest, url
