"""Per-epoch chi-square curves of one template against velocity (``albireo.curves``).

Five claims are tested.

1. **The curve is the weighted least-squares fit.** At every velocity of the axis it equals
   the chi-square of a direct NumPy fit: the template shifted by linear interpolation on its
   grid, projected by the rebin matrix, with the Chebyshev nuisance (and the amplitude, with
   ``scale="free"``) solved by least squares under the epoch's weights.
2. **The velocity has the sign of a redshift, in both frames.** A narrow line placed at a
   known barycentric velocity gives the minimum there, for barycentric data and for
   topocentric data with a barycentric correction.
3. **The curve agrees with ``albireo.todcor``.** At the velocity that ``todcor`` reports for
   an epoch, the curve has todcor's chi-square, and its neighbours on the axis are higher.
4. **Nothing is lost in the files.** Two minima of one curve, an epoch without a curve and
   an epoch left out before the call survive :meth:`VelocityCurves.write` and
   :func:`read_velocity_curves`, and the table has the columns nssvet reads.
5. **Invalid requests are refused**: an axis that would shift the template off its grid,
   and an axis that does not increase.

All data are generated in the tests. Nothing is downloaded.
"""

from __future__ import annotations

import csv
import gzip
import io

import numpy as np
import pytest

import albireo as ab
from albireo.curves import VelocityCurves, read_velocity_curves, velocity_curves
from albireo.data import Dataset, EpochData
from albireo.grids import log_doppler_shift
from albireo.operators import _rebin_arrays
from albireo.todcor import Template, todcor

GRID = ab.LogGrid.from_wavelength_range(5000.0, 5060.0, dv_kms=1.5)
NATIVE = np.arange(5012.0, 5048.0, 0.04)
C1 = ab.synthetic_deviation_spectrum(GRID, seed=21, sigma_v_range=(4.0, 12.0), margin=0.12)


def _projection(wave=NATIVE):
    """The dense rebin matrix from the model grid to ``wave``, and the full-coverage mask."""
    rows, cols, vals, coverage, _, _ = _rebin_arrays(x_in=GRID.wave, x_out=wave)
    matrix = np.zeros((wave.size, GRID.n))
    np.add.at(matrix, (rows, cols), vals)
    return matrix, coverage >= 1.0 - 1e-10


def _shifted(deviation, pixels: float):
    """``deviation`` shifted by ``pixels`` on the grid, by linear interpolation."""
    index = np.arange(GRID.n, dtype=float)
    return np.interp(index - pixels, index, deviation, left=0.0, right=0.0)


def _pixels(v_kms: float) -> float:
    return float(np.asarray(GRID.velocity_to_pixels(v_kms)))


def _epoch(components, *, noise=0.004, seed=0, frame_pixels=0.0, wave=NATIVE, ivar=None):
    """Flux ``1 + sum a R T(s) c`` plus noise, from ``(amplitude, velocity)`` pairs."""
    rng = np.random.default_rng(seed)
    matrix, _ = _projection(wave)
    flux = np.ones(wave.size)
    for amplitude, v_kms in components:
        flux += amplitude * matrix @ _shifted(C1, _pixels(v_kms) - frame_pixels)
    flux += noise * rng.standard_normal(wave.size)
    if ivar is None:
        ivar = rng.uniform(0.5, 1.5, wave.size) / noise**2
        ivar[rng.random(wave.size) < 0.03] = 0.0  # masked pixels
    return flux, ivar


def _direct_chi2(flux, ivar, v_kms, order, free):
    """Chi-square of the weighted least-squares fit, assembled without albireo's terms."""
    matrix, full = _projection()
    w = np.where(full, ivar, 0.0)
    z = np.where(w > 0, flux - 1.0, 0.0)
    basis = np.polynomial.chebyshev.chebvander(np.linspace(-1.0, 1.0, NATIVE.size), order)
    column = matrix @ _shifted(C1, _pixels(v_kms))
    if free:
        design, target = np.column_stack([column, basis]), z
    else:
        design, target = basis, z - column
    sw = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(design * sw[:, None], target * sw, rcond=None)
    return float(np.sum(w * (target - design @ coef) ** 2))


# ---------------------------------------------------------------------------
# 1. the weighted least-squares fit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scale", ["fixed", "free"])
def test_the_curve_is_the_weighted_least_squares_fit(scale):
    flux, ivar = _epoch([(1.0, 23.4)], seed=1)
    dataset = Dataset([EpochData(wave=NATIVE, flux=flux, ivar=ivar, bjd=0.0)], frame="barycentric")
    template = Template("A", GRID, C1, v_zero_kms=0.0)
    axis = np.arange(-61.3, 60.0, 0.7)  # not on the integer shifts of the grid
    curves = velocity_curves(dataset, template, axis, nuisance_order=2, scale=scale)
    direct = np.array([_direct_chi2(flux, ivar, v, 2, scale == "free") for v in axis])
    np.testing.assert_allclose(curves.chi2[0], direct, rtol=1e-9)
    assert abs(curves.best_velocity[0] - 23.4) <= 0.7
    assert curves.dof[0] == curves.n_pixels[0] - (3 + 1 + (scale == "free"))
    if scale == "free":
        # Amplitude zero is a candidate at every trial, so no trial is worse than the null.
        assert np.all(curves.chi2[0] <= curves.chi2_null[0] * (1 + 1e-12))
        at_best = np.argmin(curves.chi2[0])
        assert curves.amplitude[0, at_best] == pytest.approx(1.0, abs=0.05)
    else:
        assert curves.amplitude is None


# ---------------------------------------------------------------------------
# 2. the sign of the velocity
# ---------------------------------------------------------------------------


def _line(x_center: float, depth=0.5, sigma_kms=6.0):
    """A Gaussian absorption line in log-wavelength, as a function of ``ln(lambda)``."""
    width = sigma_kms / ab.C_KMS
    return lambda x: -depth * np.exp(-0.5 * ((x - x_center) / width) ** 2)


@pytest.mark.parametrize("frame, v_bary", [("barycentric", 0.0), ("topocentric", 25.0)])
def test_a_redshifted_line_has_a_positive_velocity(frame, v_bary):
    rest = np.log(5030.0)
    template = Template("line", GRID, _line(rest)(np.log(GRID.wave)), v_zero_kms=0.0)
    wave = np.arange(5015.0, 5045.0, 0.01)
    # The epoch sees the barycentric velocity less its own motion (albireo's convention:
    # a topocentric shift plus the barycentric correction is the barycentric shift).
    xi = float(log_doppler_shift(40.0)) - float(log_doppler_shift(v_bary))
    flux = 1.0 + _line(rest + xi)(np.log(wave))
    epoch = EpochData(wave=wave, flux=flux, ivar=np.full(wave.size, 1e4), bjd=0.0, v_bary=v_bary)
    curves = velocity_curves(Dataset([epoch], frame=frame), template, np.arange(-100, 100.1, 0.5))
    assert curves.best_velocity[0] == pytest.approx(40.0, abs=0.5)
    assert not curves.at_edge[0]
    edge = velocity_curves(Dataset([epoch], frame=frame), template, np.arange(-100, 20.1, 0.5))
    assert edge.at_edge[0] and edge.best_velocity[0] == 20.0


# ---------------------------------------------------------------------------
# 3. agreement with albireo.todcor
# ---------------------------------------------------------------------------


def test_the_curve_has_todcors_chi_square_at_todcors_velocity():
    rng = np.random.default_rng(3)
    bjd = np.sort(rng.uniform(0.0, 21.0, size=5))
    inst = {"a": ab.InstrumentSpec(wave=np.arange(5008.0, 5052.0, 0.05), sigma_v_lsf=5.0, snr=80.0)}
    orbit = ab.OrbitParams(period=6.31, t_peri=2.0, ecc=0.15, omega=0.7, k=(30.0,), gamma=12.0)
    dataset, _ = ab.simulate_dataset(
        GRID,
        [C1],
        bjd=bjd,
        instruments=inst,
        light_fractions=(1.0,),
        orbit=orbit,
        seed=5,
        cosmic_fraction=0.002,
        gap_fraction=0.03,
        frame="topocentric",
    )
    template = Template("A", GRID, C1, v_zero_kms=0.0)
    lsf = {"a": 5.0}
    table = todcor(dataset, [template], light=(1.0,), v_range=(-150.0, 150.0), lsf_sigma_v=lsf)
    for j in range(dataset.n_epochs):
        v0 = float(table.velocity[0, j])
        axis = v0 + 0.25 * np.arange(-8, 9)
        one = Dataset([dataset[j]], frame="topocentric")
        curves = velocity_curves(one, template, axis, lsf_sigma_v=lsf)
        assert curves.chi2[0, 8] == pytest.approx(float(table.chi2[j]), rel=1e-9)
        assert curves.chi2_null[0] == pytest.approx(float(table.chi2_null[j]), rel=1e-9)
        assert np.argmin(curves.chi2[0]) == 8
        assert curves.n_pixels[0] == table.n_pixels[j]


# ---------------------------------------------------------------------------
# 4. the files
# ---------------------------------------------------------------------------


def _local_minima(row, velocity, depth=25.0):
    """Velocities of the minima of ``row`` that lie ``depth`` below both sides."""
    out = []
    for k in range(1, row.size - 1):
        if row[k] < row[k - 1] and row[k] < row[k + 1]:
            left, right = row[: k + 1].max(), row[k:].max()
            if min(left, right) - row[k] > depth:
                out.append(float(velocity[k]))
    return out


@pytest.fixture(scope="module")
def two_minima():
    double, ivar = _epoch([(1.0, 60.0), (0.7, -50.0)], seed=2)
    single, ivar1 = _epoch([(1.0, 10.0)], seed=3)
    sparse_ivar = np.zeros(NATIVE.size)
    sparse_ivar[400:405] = 1e4
    epochs = [
        EpochData(wave=NATIVE, flux=double, ivar=ivar, bjd=2457001.25),
        EpochData(wave=NATIVE, flux=single, ivar=ivar1, bjd=2457003.5),
        EpochData(wave=NATIVE, flux=single, ivar=sparse_ivar, bjd=2457004.75),
    ]
    ids = [4000000000000000123, 4000000000000000456, 4000000000000000789]
    return velocity_curves(
        Dataset(epochs, frame="barycentric"),
        Template("A", GRID, C1, v_zero_kms=0.0),
        np.arange(-100.0, 100.1, 1.0),
        nuisance_order=1,
        epoch_id=ids,
        id_name="transit_id",
        flag=[False, True, False],
        excluded={"4000000000000000999": "is_contaminated"},
        metadata={"source_id": "4000000000000000001", "time_scale": "TDB"},
    )


def test_two_minima_and_every_epoch_survive_the_files(two_minima, tmp_path):
    curves = two_minima
    assert curves.status[2] == "only 5 weighted pixels" and not curves.valid[2]
    assert np.all(np.isnan(curves.chi2[2])) and np.isnan(curves.best_velocity[2])
    minima = _local_minima(curves.delta_chi2[0], curves.velocity)
    assert any(abs(v - 60.0) <= 1.0 for v in minima) and any(abs(v + 50.0) <= 1.0 for v in minima)

    table, sidecar = curves.write(tmp_path / "rvs_curves_4000000000000000001.csv.gz")
    assert sidecar.name == "rvs_curves_4000000000000000001.json"
    back = read_velocity_curves(table)
    assert isinstance(back, VelocityCurves)
    np.testing.assert_array_equal(back.velocity, curves.velocity)
    np.testing.assert_allclose(back.chi2, curves.chi2, rtol=1e-14, equal_nan=True)
    np.testing.assert_allclose(back.delta_chi2, curves.delta_chi2, atol=1e-9, equal_nan=True)
    assert _local_minima(back.delta_chi2[0], back.velocity) == minima
    assert (
        back.epoch_id
        == curves.epoch_id
        == ("4000000000000000123", "4000000000000000456", "4000000000000000789")
    )
    np.testing.assert_array_equal(back.bjd, curves.bjd)
    np.testing.assert_array_equal(back.flag, curves.flag)
    np.testing.assert_array_equal(back.n_pixels, curves.n_pixels)
    np.testing.assert_array_equal(back.dof, curves.dof)
    np.testing.assert_allclose(back.chi2_null, curves.chi2_null, rtol=0, equal_nan=True)
    assert back.status == curves.status
    assert back.excluded == {"4000000000000000999": "is_contaminated"}
    assert back.metadata == curves.metadata and back.id_name == "transit_id"
    assert back.settings["nuisance_order"] == 1 and back.template_info["absolute"] is True


def test_the_table_has_the_columns_nssvet_reads(two_minima, tmp_path):
    table, _ = two_minima.write(tmp_path / "rvs_curves_1.csv.gz")
    rows = list(csv.reader(io.StringIO(gzip.decompress(table.read_bytes()).decode("utf-8"))))
    assert rows[0] == ["transit_id", "velocity", "chi2", "bjd", "flag"]
    body = rows[1:]
    # One row per velocity for each epoch with a curve, and none for the epoch without.
    assert len(body) == 2 * two_minima.velocity.size
    assert {r[0] for r in body} == {"4000000000000000123", "4000000000000000456"}
    for epoch in ("4000000000000000123", "4000000000000000456"):
        chi2 = np.array([float(r[2]) for r in body if r[0] == epoch])
        assert chi2.min() == 0.0
        velocity = np.array([float(r[1]) for r in body if r[0] == epoch])
        np.testing.assert_array_equal(velocity, two_minima.velocity)
    assert {r[4] for r in body if r[0] == "4000000000000000456"} == {"True"}


def test_an_uncompressed_table_and_a_free_amplitude_survive_the_files(tmp_path):
    flux, ivar = _epoch([(0.8, -12.0)], seed=4)
    dataset = Dataset([EpochData(wave=NATIVE, flux=flux, ivar=ivar, bjd=1.0)], frame="barycentric")
    curves = velocity_curves(
        dataset, Template("A", GRID, C1), np.arange(-40.0, 40.1, 2.0), scale="free"
    )
    assert curves.template_info["absolute"] is False
    table, sidecar = curves.write(tmp_path / "curves.csv")
    assert sidecar.name == "curves.json"
    back = read_velocity_curves(table)
    np.testing.assert_array_equal(back.amplitude, curves.amplitude)
    np.testing.assert_allclose(back.chi2, curves.chi2, rtol=1e-14)


# ---------------------------------------------------------------------------
# 5. refusals
# ---------------------------------------------------------------------------


def test_an_axis_off_the_template_grid_is_refused():
    flux, ivar = _epoch([(1.0, 0.0)], seed=5)
    dataset = Dataset([EpochData(wave=NATIVE, flux=flux, ivar=ivar, bjd=0.0)], frame="barycentric")
    template = Template("A", GRID, C1)
    with pytest.raises(ValueError, match="off its grid"):
        velocity_curves(dataset, template, np.arange(-1500.0, 1500.0, 10.0))


@pytest.mark.parametrize(
    "axis, message",
    [
        (np.arange(10.0, -10.0, -1.0), "strictly increasing"),
        (np.array([0.0, 1.0]), "at least 3"),
        (np.array([0.0, np.nan, 2.0]), "finite"),
    ],
)
def test_an_axis_that_does_not_increase_is_refused(axis, message):
    flux, ivar = _epoch([(1.0, 0.0)], seed=6)
    dataset = Dataset([EpochData(wave=NATIVE, flux=flux, ivar=ivar, bjd=0.0)], frame="barycentric")
    with pytest.raises(ValueError, match=message):
        velocity_curves(dataset, Template("A", GRID, C1), axis)


def test_labels_must_be_distinct_and_counted():
    flux, ivar = _epoch([(1.0, 0.0)], seed=7)
    epochs = [EpochData(wave=NATIVE, flux=flux, ivar=ivar, bjd=float(k)) for k in range(2)]
    dataset = Dataset(epochs, frame="barycentric")
    axis = np.arange(-10.0, 10.1, 1.0)
    with pytest.raises(ValueError, match="differently"):
        velocity_curves(dataset, Template("A", GRID, C1), axis, epoch_id=[7, 7])
    with pytest.raises(ValueError, match="entries for 2 epochs"):
        velocity_curves(dataset, Template("A", GRID, C1), axis, flag=[True])
    with pytest.raises(ValueError, match="both measured and excluded"):
        velocity_curves(dataset, Template("A", GRID, C1), axis, excluded={"1": "duplicate"})
