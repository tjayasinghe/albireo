"""The Gaia DR4 reader, its archive client, and the declarations built from it.

The offline tests build tables in the archive's own serialisation (``DATA_STRUCTURE =
DATAMODEL_GAIA``, ``FORMAT = csv``: one row per transit, arrays as ``"(v1, v2, ...)"``
cells, ``NaN`` for a masked sample and an empty cell for a null), from an orbit whose
velocities are known, and stub the two services. One test, marked ``network``, reads a
real source from the archive.
"""

from __future__ import annotations

import io
import math
import tomllib
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest

import albireo as ab
from albireo import gaia_dr4 as g
from albireo.facade import Disentangler, Orbit
from albireo.specs import Between, Fixed

SID = 4000000000000000001
OTHER = 4000000000000000002
N_SAMPLES = 961


def _transit_id(k: int, fov: int, row: int) -> int:
    return (k << 20) | ((fov - 1) << 15) | (row << 12) | 7


def _cell(values) -> str:
    return "(" + ", ".join("NaN" if not np.isfinite(v) else repr(float(v)) for v in values) + ")"


def _csv(header: list[str], rows: list[dict]) -> str:
    import csv

    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    for row in rows:
        writer.writerow(["" if row.get(name) is None else row[name] for name in header])
    return buffer.getvalue()


def _zip(members: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in members.items():
            archive.writestr(name, text)
    return buffer.getvalue()


SPECTRUM_HEADER = [
    "solution_id",
    "source_id",
    "transit_id",
    "flux",
    "flux_error",
    "obs_time_rv",
    "combined_ccds",
    "deblended_ccds",
    "combined_ccd_in_index",
    "index",
    "normalisation_method",
    "is_contaminated",
]

DOUBLE_HEADER = [
    "solution_id",
    "source_id",
    "transit_id",
    "rv_assumed_sb2",
    "radial_velocity_primary",
    "radial_velocity_primary_error",
    "rv_validity_flag_primary",
    "radial_velocity_secondary",
    "radial_velocity_secondary_error",
    "rv_validity_flag_secondary",
    "is_reordered",
    "rad_vel_bary_corr",
    "obs_time_rv",
    "template_teff_primary",
    "template_logg_primary",
    "template_fe_h_primary",
    "template_teff_secondary",
    "template_logg_secondary",
    "template_fe_h_secondary",
    "vbroad_primary",
    "vbroad_primary_error",
    "vbroad_validity_flag_primary",
    "vbroad_secondary",
    "vbroad_secondary_error",
    "vbroad_validity_flag_secondary",
    "rv_systematic_corr",
    "covariance_v1_v2",
]


def _nss_row(source_id=SID, **changes) -> dict:
    row = {
        "source_id": source_id,
        "solution_type": "SB2",
        "subtype": "Elliptical",
        "period": 4.0,
        "period_error": 1e-5,
        "t_periastron": 0.7,
        "t_periastron_error": 0.01,
        "eccentricity": 0.15,
        "eccentricity_error": 0.005,
        "arg_periastron": 40.0,
        "arg_periastron_error": 1.0,
        "center_of_mass_velocity": -10.0,
        "center_of_mass_velocity_error": 0.1,
        "semi_amplitude_primary": 50.0,
        "semi_amplitude_primary_error": 0.2,
        "semi_amplitude_secondary": 70.0,
        "semi_amplitude_secondary_error": 0.2,
        "mass_ratio": None,
        "g_luminosity_ratio": 0.5,
        "rv_n_good_obs_primary": 30,
    }
    row.update(changes)
    return row


def _times(n: int = 40, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.sort(rng.uniform(1700.0, 3700.0, n))


def _spectrum_rows(source_id=SID, n=40, *, methods=None, contaminated=None, seed=1):
    rng = np.random.default_rng(seed)
    times = _times(n, seed)
    rows = []
    for k, t in enumerate(times):
        flux = 1.0 + 0.01 * rng.standard_normal(N_SAMPLES)
        error = np.full(N_SAMPLES, 0.01)
        flux[:3] = np.nan
        error[:3] = np.nan
        method = 3 if methods is None else methods[k]
        if method == 0:
            flux *= 2.5e4
            error *= 2.5e4
        rows.append(
            {
                "solution_id": 5950701822332518737,
                "source_id": source_id,
                "transit_id": _transit_id(k, 1 + k % 2, 4 + k % 4),
                "flux": _cell(flux),
                "flux_error": _cell(error),
                "obs_time_rv": repr(float(t)),
                "combined_ccds": 3,
                "deblended_ccds": 0,
                "combined_ccd_in_index": "(0, 0, 0, 2)" if k == 0 else None,
                "index": "(0, 1, 2, 900)" if k == 0 else None,
                "normalisation_method": method,
                "is_contaminated": "true" if contaminated and k in contaminated else "false",
            }
        )
    return rows


def _double_rows(orbit: g.NSSOrbit, n=40, *, reordered="alternate", noise=0.3, seed=1):
    """Double-lined rows from ``orbit``, listed in an order that ``is_reordered`` undoes."""
    rng = np.random.default_rng(seed + 7)
    times = _times(n, seed)
    bjd = g.obs_time_to_bjd_tdb(times)
    v1 = orbit.radial_velocity(bjd, 0) + noise * rng.standard_normal(n)
    v2 = orbit.radial_velocity(bjd, 1) + noise * rng.standard_normal(n)
    rows = []
    for k, t in enumerate(times):
        if reordered == "alternate":
            flag, swap = ("true", True) if k % 3 == 0 else ("false", False)
            if k == 4:  # a confirmed source can leave a transit's order undecided
                flag, swap = None, True
        else:  # null: no NSS confirmation, the order chosen per transit
            flag, swap = None, bool(rng.integers(2))
        first, second = (v2[k], v1[k]) if swap else (v1[k], v2[k])
        teff = (6000.0, 5000.0) if not swap else (5000.0, 6000.0)
        rows.append(
            {
                "solution_id": 5950666653799792689,
                "source_id": orbit.source_id,
                "transit_id": _transit_id(k, 1 + k % 2, 4 + k % 4),
                "rv_assumed_sb2": "true",
                "radial_velocity_primary": repr(float(first)),
                "radial_velocity_primary_error": "0.3",
                "rv_validity_flag_primary": "true",
                "radial_velocity_secondary": repr(float(second)),
                "radial_velocity_secondary_error": "0.4",
                "rv_validity_flag_secondary": "false" if k == 5 else "true",
                "is_reordered": flag,
                "rad_vel_bary_corr": "-6.7",
                "obs_time_rv": repr(float(t)),
                "template_teff_primary": teff[0],
                "template_logg_primary": 4.0,
                "template_fe_h_primary": 0.0,
                "template_teff_secondary": teff[1],
                "template_logg_secondary": 4.5,
                "template_fe_h_secondary": 0.0,
                "vbroad_primary": 10.0,
                "vbroad_primary_error": 1.0,
                "vbroad_validity_flag_primary": "true",
                "vbroad_secondary": 20.0,
                "vbroad_secondary_error": 2.0,
                "vbroad_validity_flag_secondary": "true",
                "rv_systematic_corr": "0.05",
                "covariance_v1_v2": "0.01",
            }
        )
    return rows


def _source(*, nss=None, reordered="alternate", n=40, info=None) -> g.GaiaDR4Source:
    orbit = g.NSSOrbit.from_row(_nss_row() if nss is None else nss)
    spectra = g.read_epoch_spectra(_csv(SPECTRUM_HEADER, _spectrum_rows(n=n)).encode())[SID]
    double = g.read_double_lined_velocities(
        _csv(DOUBLE_HEADER, _double_rows(orbit, n=n, reordered=reordered)).encode()
    )[SID]
    orbits = (orbit,) if reordered == "alternate" else ()
    flags = {"source_id": SID, "has_epoch_rvs": 3, "rv_assumed_sb2": True}
    flags.update(info or {})
    return g.GaiaDR4Source(SID, flags, orbits, spectra, double)


# -- times ---------------------------------------------------------------------------


def test_tcb_to_tdb_follows_the_iau_2006_relation():
    # TCB - TDB in seconds at the start and end of the DR4 data, as astropy gives them.
    for jd, seconds in ((2456863.5, 18.37870), (2458868.5, 21.06470)):
        assert (jd - float(g.tcb_to_tdb(jd))) * 86400.0 == pytest.approx(seconds, abs=1e-4)
    assert float(g.obs_time_to_bjd_tdb(0.0)) == pytest.approx(
        float(g.tcb_to_tdb(g.TIME_ORIGIN_JD)), abs=0.0
    )


# -- the serialisation ---------------------------------------------------------------


def test_array_and_scalar_cells():
    np.testing.assert_array_equal(g._array("(1.0, NaN, 2.5E-3)")[[0, 2]], [1.0, 2.5e-3])
    assert np.isnan(g._array("(1.0, NaN, 2.5E-3)")[1])
    assert g._array("") is None and g._array(None) is None
    assert g._array("()").size == 0
    np.testing.assert_array_equal(g._array("(0, 2, 899)", np.int64), [0, 2, 899])
    assert g._scalar("", "float") != g._scalar("", "float")  # nan
    assert g._scalar("", "bool") is None
    assert g._scalar("true", "bool") is True and g._scalar("false", "bool") is False
    with pytest.raises(ValueError, match="not a boolean"):
        g._scalar("yes", "bool")


def test_epoch_spectra_are_read_from_a_zip_by_source_and_sorted_in_time():
    rows = _spectrum_rows(n=6) + _spectrum_rows(source_id=OTHER, n=4, seed=3)
    rng = np.random.default_rng(0)
    rows = [rows[i] for i in rng.permutation(len(rows))]
    half = len(rows) // 2
    payload = _zip(
        {
            "a.csv": _csv(SPECTRUM_HEADER, rows[:half]),
            "b.csv": _csv(SPECTRUM_HEADER, rows[half:]),
            "README.txt": "not a table",
        }
    )
    spectra = g.read_epoch_spectra(payload)
    assert sorted(spectra) == [SID, OTHER]
    first = spectra[SID]
    assert first.n_transits == 6 and first.flux.shape == (6, N_SAMPLES)
    assert np.all(np.diff(first.obs_time_rv) > 0.0)
    np.testing.assert_allclose(first.wave[[0, 1, -1]], [8460.0, 8460.25, 8700.0])
    assert set(first.fov.tolist()) <= {1, 2} and set(first.ccd_row.tolist()) <= {4, 5, 6, 7}
    # The sparse pair (combined_ccd_in_index, index) is scattered over combined_ccds.
    k0 = int(np.flatnonzero(first.transit_id == _transit_id(0, 1, 4))[0])
    assert first.ccds[k0, :3].tolist() == [0, 0, 0] and first.ccds[k0, 900] == 2
    assert first.ccds[k0, 500] == 3


def test_a_table_of_another_product_is_refused():
    with pytest.raises(ValueError, match="lacks the column"):
        g.read_epoch_spectra(_csv(["source_id", "transit_id"], [{"source_id": 1}]).encode())
    with pytest.raises(ValueError, match="XML"):
        g.read_epoch_spectra(b"<VOTABLE><INFO name='QUERY_STATUS' value='ERROR'/></VOTABLE>")


def test_a_spectrum_off_the_dr4_grid_is_refused():
    rows = _spectrum_rows(n=1)
    rows[0]["flux"] = "(1.0, 1.0)"
    with pytest.raises(ValueError, match="961"):
        g.read_epoch_spectra(_csv(SPECTRUM_HEADER, rows).encode())


# -- the dataset -------------------------------------------------------------------------


def test_dataset_conventions():
    methods = [3] * 10
    methods[1], methods[2] = 0, 4
    rows = _spectrum_rows(n=10, methods=methods, contaminated={3})
    spectra = g.read_epoch_spectra(_csv(SPECTRUM_HEADER, rows).encode())[SID]
    source = g.GaiaDR4Source(SID, {"has_epoch_rvs": 3}, (), spectra, None)
    reasons = spectra.reasons()
    assert reasons[2] == "normalisation_method = 4" and reasons[3] == "is_contaminated"
    dataset = source.dataset()
    assert dataset.n_epochs == 8 and dataset.frame == "barycentric"
    epoch = dataset[0]
    assert epoch.instrument == g.INSTRUMENT and epoch.medium == "vacuum"
    assert epoch.lsf_sigma_kms == pytest.approx(g.default_lsf_sigma_kms())
    assert epoch.bjd == pytest.approx(float(spectra.bjd[0]))
    assert np.all(epoch.ivar[:3] == 0.0) and np.all(epoch.flux[:3] == 0.0)
    # The published errors are scaled by ERROR_SCALE by default.
    assert epoch.ivar[10] == pytest.approx(1.0 / (g.ERROR_SCALE * 0.01) ** 2)
    assert source.dataset(error_scale=1.0)[0].ivar[10] == pytest.approx(1.0 / 0.01**2)
    # A spectrum left on its combined scale (method 0) is divided by its median.
    method0 = source.dataset(error_scale=1.0)[1]
    assert np.median(method0.flux[3:]) == pytest.approx(1.0, abs=0.01)
    assert method0.ivar[10] == pytest.approx(1.0 / 0.01**2, rel=0.03)
    assert source.dataset(contaminated=True).n_epochs == 9
    scaled = source.dataset(error_scale=0.5)
    assert scaled[0].ivar[10] == pytest.approx(4.0 / 0.01**2)
    assert source.kept_transits().size == 8
    cut = source.dataset(region=(8490.0, 8680.0), mask=[(8540.0, 8545.0)])
    assert cut[0].wave[0] >= 8490.0 and cut[0].wave[-1] <= 8680.0
    inside = (cut[0].wave >= 8540.0) & (cut[0].wave <= 8545.0)
    assert inside.any() and np.all(cut[0].ivar[inside] == 0.0)
    with pytest.raises(ValueError, match="keeps"):
        source.dataset(region=(9000.0, 9100.0))
    with pytest.raises(ValueError, match=r"passes the criteria.*transits= kept 1"):
        source.dataset(transits=[123])


def test_dataset_states_the_trials_a_calibration_calls_for():
    """The dataset records its error factor and states the measured DR4 noise relative to it."""
    rows = _spectrum_rows(n=6)
    spectra = g.read_epoch_spectra(_csv(SPECTRUM_HEADER, rows).encode())[SID]
    source = g.GaiaDR4Source(SID, {"has_epoch_rvs": 3}, (), spectra, None)
    scaled = source.dataset()
    assert isinstance(scaled, g.GaiaDR4Dataset) and isinstance(scaled, ab.Dataset)
    assert scaled.error_scale == g.ERROR_SCALE
    # The noise is ERROR_SCALE times the published errors, which these errors already are.
    assert scaled.calibration_draws == {
        "draw_noise_scale": pytest.approx(1.0),
        "draw_noise_correlation": g.NOISE_CORRELATION,
        "draw_templates": "posterior",
    }
    published = source.dataset(error_scale=1.0)
    assert published.error_scale == 1.0
    assert published.calibration_draws["draw_noise_scale"] == pytest.approx(g.ERROR_SCALE)
    # A dataset rebuilt from the epochs is a plain Dataset and states nothing.
    rebuilt = ab.Dataset(published.epochs, frame=published.frame)
    assert not hasattr(rebuilt, "calibration_draws")
    with pytest.raises(ValueError, match="error_scale must be positive"):
        g.GaiaDR4Dataset(published.epochs, frame=published.frame, error_scale=0.0)


def test_a_transit_published_twice_is_kept_once():
    # The archive publishes a few transits twice: two transit_id values with the same time,
    # field of view, CCD row and flux (to rounding).
    rows = _spectrum_rows(n=6)
    copy = dict(rows[2])
    copy["transit_id"] = _transit_id(40, 1 + 2 % 2, 4 + 2 % 4)
    flux = g._array(copy["flux"]) + 3e-8
    copy["flux"] = _cell(flux)
    shifted = dict(rows[3])  # same time and place but another flux: not a copy
    shifted["transit_id"] = _transit_id(41, 1 + 3 % 2, 4 + 3 % 4)
    shifted["flux"] = _cell(g._array(rows[3]["flux"]) + 0.01)
    spectra = g.read_epoch_spectra(_csv(SPECTRUM_HEADER, [*rows, copy, shifted]).encode())[SID]
    duplicates = spectra.duplicates()
    k = int(np.flatnonzero(spectra.transit_id == copy["transit_id"])[0])
    first = int(np.flatnonzero(spectra.transit_id == rows[2]["transit_id"])[0])
    assert duplicates[k] == first and np.sum(duplicates >= 0) == 1
    assert spectra.reasons()[k] == f"duplicate of transit {rows[2]['transit_id']}"
    source = g.GaiaDR4Source(SID, {"has_epoch_rvs": 3}, (), spectra, None)
    assert source.dataset().n_epochs == 7 and source.kept_transits().size == 7
    assert copy["transit_id"] not in source.kept_transits()


def test_a_method_0_spectrum_without_a_positive_median_is_left_out_by_reasons():
    rows = _spectrum_rows(n=4, methods=[3, 0, 3, 3])
    flux = -np.abs(g._array(rows[1]["flux"]))
    rows[1]["flux"] = _cell(flux)
    spectra = g.read_epoch_spectra(_csv(SPECTRUM_HEADER, rows).encode())[SID]
    assert spectra.reasons()[1].startswith("normalisation_method = 0 with a median")
    source = g.GaiaDR4Source(SID, {"has_epoch_rvs": 3}, (), spectra, None)
    # kept_transits() and dataset() agree.
    assert source.kept_transits().size == source.dataset().n_epochs == 3


# -- the double-lined velocities and the NSS orbit ---------------------------------------


def test_nss_times_are_counted_from_j2017_5_in_tcb():
    orbit = g.NSSOrbit.from_row(_nss_row())
    # J2017.5 = JD 2457936.875 in TCB; 0.7 d later TCB - TDB is 19.8176 s (IAU 2006 B3).
    assert orbit.t_peri_bjd == pytest.approx(2457937.575 - 19.81759 / 86400.0, abs=1e-6)
    # At the conjunction nu + omega = pi/2, so v1 = gamma + K1 e cos(omega).
    v = float(orbit.radial_velocity(orbit.t_conj_bjd, 0))
    assert v == pytest.approx(-10.0 + 50.0 * 0.15 * math.cos(math.radians(40.0)), abs=1e-6)
    assert orbit.double_lined and "SB2/Elliptical" in orbit.describe()


def test_is_reordered_marks_the_transits_to_exchange():
    source = _source()
    d = source.double
    assert d.ordered and any(f is True for f in d.is_reordered)
    o = source.sb2_orbit
    listed = np.sqrt(np.mean((d.velocity[0] - o.radial_velocity(d.bjd, 0)) ** 2))
    fixed = d.reordered()
    kept = fixed.valid[0]
    rms = np.sqrt(np.mean((fixed.velocity[0] - o.radial_velocity(d.bjd, 0))[kept] ** 2))
    assert listed > 10.0 and rms < 1.0
    # Every per-component field moves with the velocity.
    swapped = np.asarray([f is True for f in d.is_reordered], dtype=bool)
    assert np.all(np.delete(fixed.template["primary"]["teff"], 4) == 6000.0)
    np.testing.assert_array_equal(fixed.velocity_error[0], np.where(swapped, 0.4, 0.3))
    assert not swapped[5] and not fixed.valid[1, 5] and fixed.valid[0, 5]
    # The transit without a flag has no order and is left out.
    assert d.n_unordered == 1 and d.is_reordered[4] is None
    assert not fixed.valid[:, 4].any() and fixed.is_reordered[4] is None
    assert sum(1 for f in fixed.is_reordered if f) == 0
    assert "1 without an order, left out" in source.summary()


def test_an_unconfirmed_source_has_no_order_to_apply():
    source = _source(reordered="null")
    assert not source.double.ordered
    with pytest.raises(ValueError, match="assign_components"):
        source.double.reordered()
    assert source.velocity_table().settings["order"].startswith("per transit")


def test_velocity_table_follows_the_nss_orbit():
    source = _source()
    table = source.velocity_table()
    o = source.sb2_orbit
    assert table.names == ("primary", "secondary") and table.frame == "barycentric"
    assert table.absolute == (True, True)
    assert np.isnan(table.velocity[1, 5])  # its validity flag is false
    model = np.stack([o.radial_velocity(table.bjd, c) for c in (0, 1)])
    good = np.isfinite(table.velocity)
    assert np.sqrt(np.mean((table.velocity - model)[good] ** 2)) < 1.0
    assert table.covariance[0, 0, 1] == pytest.approx(0.01)
    sub = source.velocity_table(transits=[int(source.double.transit_id[2]), 999])
    assert sub.velocity.shape == (2, 2) and np.all(np.isnan(sub.velocity[:, 1]))


@pytest.mark.parametrize("reordered", ["alternate", "null"])
def test_rv_orbit_recovers_the_period_with_and_without_an_nss_order(reordered):
    # A twin on a circular orbit: |v1 - v2| repeats every half period, so the
    # swap-invariant search alone returns P/2.
    nss = _nss_row(
        subtype="Circular",
        eccentricity=None,
        arg_periastron=None,
        semi_amplitude_primary=60.0,
        semi_amplitude_secondary=62.0,
    )
    source = _source(nss=nss, reordered=reordered, n=45)
    fitted = source.rv_orbit(circular=True)
    assert fitted.period == pytest.approx(4.0, rel=1e-4)
    np.testing.assert_allclose(fitted.k, [60.0, 62.0], atol=0.5)
    assert fitted.names == ("primary", "secondary")
    # The covariance is labelled by the names the components now carry.
    names = list(fitted.parameter_names)
    for j, name in enumerate(fitted.names):
        row = names.index(f"k_{name}")
        assert math.sqrt(fitted.covariance[row, row]) == pytest.approx(fitted.errors["k"][j])


def test_rv_orbit_leaves_out_a_velocity_no_orbit_fits():
    # One velocity flagged valid lies 200 km/s off the orbit (as one of Gaia DR4
    # 1348044175263408384 does).
    orbit = g.NSSOrbit.from_row(_nss_row())
    rows = _double_rows(orbit, n=40, reordered="null")
    rows[30]["radial_velocity_primary"] = "201.3"
    double = g.read_double_lined_velocities(_csv(DOUBLE_HEADER, rows).encode())[SID]
    spectra = g.read_epoch_spectra(_csv(SPECTRUM_HEADER, _spectrum_rows(n=40)).encode())[SID]
    source = g.GaiaDR4Source(SID, {"has_epoch_rvs": 3}, (), spectra, double)
    fitted = source.rv_orbit()
    assert fitted.period == pytest.approx(4.0, rel=1e-3)
    np.testing.assert_allclose(fitted.k, [50.0, 70.0], atol=1.0)
    k = int(np.argmin(np.abs(source.velocity_table().bjd - double.bjd[30])))
    assert np.all(np.isnan(fitted.residuals[:, k]))
    assert g._implausible(fitted, source.velocity_table()) is None


def test_the_outlier_is_left_out_at_every_trial_period_before_they_are_compared():
    # With the velocity of transit 17 far off, the chi-square at the true period exceeds
    # that at an alias; clipping only after the choice kept the alias (0.277 d).
    orbit = g.NSSOrbit.from_row(_nss_row())
    rows = _double_rows(orbit, n=40, reordered="null", seed=2)
    rows[17]["radial_velocity_primary"] = "201.3"
    double = g.read_double_lined_velocities(_csv(DOUBLE_HEADER, rows).encode())[SID]
    source = g.GaiaDR4Source(SID, {"has_epoch_rvs": 3}, (), None, double)
    assert source.rv_orbit().period == pytest.approx(4.0, rel=1e-3)


def test_reordering_by_mass_carries_the_covariance():
    # K1 > K2 in the NSS order: _mass_ordered exchanges the components, and its conjunction
    # and covariance equal those of a fit to the table with the components exchanged.
    import dataclasses

    from albireo.rvorbit import fit_rv_orbit

    source = _source(nss=_nss_row(semi_amplitude_primary=70.0, semi_amplitude_secondary=50.0))
    table = source.velocity_table()
    fitted = fit_rv_orbit(table, period=4.0, gamma="shared")
    assert fitted.k[0] > fitted.k[1]
    ordered = g._mass_ordered(fitted)
    flip = [1, 0]
    exchanged = dataclasses.replace(
        table,
        names=table.names[::-1],
        velocity=table.velocity[flip],
        sigma=table.sigma[flip],
        sigma_ivar=table.sigma_ivar[flip],
        covariance=table.covariance[:, flip][:, :, flip],
        light=table.light[flip],
        delta_chi2=table.delta_chi2[flip],
        at_edge=table.at_edge[flip],
        absolute=table.absolute[::-1],
    )
    direct = fit_rv_orbit(exchanged, period=4.0, gamma="shared")
    np.testing.assert_allclose(ordered.k, direct.k, rtol=1e-6)
    phase = (ordered.t_conj - direct.t_conj) / 4.0
    assert abs(phase - round(phase)) < 1e-6
    assert ordered.errors["t_conj"] == pytest.approx(direct.errors["t_conj"], rel=1e-3)
    names = list(ordered.parameter_names)
    for name in ("t_conj", "secosw", "sesinw"):
        i = names.index(name)
        assert ordered.covariance[i, i] == pytest.approx(direct.covariance[i, i], rel=1e-3)
    i, j = names.index("t_conj"), names.index("secosw")
    assert ordered.covariance[i, j] == pytest.approx(direct.covariance[i, j], rel=1e-2, abs=1e-12)
    # The fitted eccentricity error reaches the declared range.
    assert g._elements(ordered, SID)["ecc_error"] == ordered.errors["ecc"]


# -- the declarations ------------------------------------------------------------------


def test_orbit_declaration_from_the_nss_solution():
    source = _source()
    orbit, names = source.orbit_declaration()
    assert isinstance(orbit, Orbit) and names == ("primary", "secondary")
    # The default declares the solution's conjunction, which keeps the identification.
    assert orbit.t_conj.start_at == pytest.approx(source.sb2_orbit.t_conj_bjd, abs=1e-6)
    assert source.orbit_declaration(t_conj="scan")[0].t_conj == "scan"
    assert orbit.period.lo == pytest.approx(4.0 - 1e-4 * 4.0)  # 10 errors < 1e-4 P
    np.testing.assert_allclose(orbit.k.start_at, [50.0, 70.0])
    np.testing.assert_allclose(orbit.k.lo, [35.0, 49.0])
    assert isinstance(orbit.ecc, Between) and orbit.ecc.start_at == pytest.approx(0.15)
    assert orbit.omega == pytest.approx(math.radians(40.0))
    gaia, _ = source.orbit_declaration(t_conj="gaia")
    assert gaia.t_conj.start_at == pytest.approx(source.sb2_orbit.t_conj_bjd, abs=1e-6)
    assert gaia.t_conj.hi - gaia.t_conj.lo == pytest.approx(0.1 * 4.0)


def test_the_more_massive_component_is_declared_first():
    source = _source(nss=_nss_row(semi_amplitude_primary=70.0, semi_amplitude_secondary=50.0))
    orbit, names = source.orbit_declaration(t_conj="gaia")
    assert names == ("secondary", "primary")
    np.testing.assert_allclose(orbit.k.start_at, [50.0, 70.0])
    assert orbit.omega == pytest.approx(math.radians(40.0) + math.pi)
    # The declared conjunction is that of the component declared first.
    nss = source.sb2_orbit
    v = float(nss.radial_velocity(orbit.t_conj.start_at, 1))
    expected = -10.0 + 50.0 * 0.15 * math.cos(math.radians(40.0) + math.pi)
    assert v == pytest.approx(expected, abs=1e-6)


def test_a_circular_solution_is_held_circular():
    nss = _nss_row(subtype="Circular", eccentricity=None, arg_periastron=None)
    orbit, _ = _source(nss=nss).orbit_declaration()
    assert isinstance(orbit.ecc, Fixed) and orbit.omega is None


def test_light_fractions_are_published_or_required():
    source = _source()
    assert source.light_fractions() == pytest.approx({"primary": 2 / 3, "secondary": 1 / 3})
    dis = source.disentangler()
    assert isinstance(dis, Disentangler)
    assert [s.name for s in dis.components] == ["primary", "secondary"]
    assert dis.components[0].light == pytest.approx(2 / 3)
    assert dis.lsf[g.INSTRUMENT].sigma_kms == pytest.approx(g.default_lsf_sigma_kms())
    assert dis.noise_correlation == g.NOISE_CORRELATION
    assert source.disentangler(noise_correlation=None).noise_correlation is None
    dark = _source(nss=_nss_row(g_luminosity_ratio=None))
    with pytest.raises(ValueError, match="declare the light fractions"):
        dark.disentangler()
    assert dark.disentangler(light=(0.6, 0.4)).components[1].light == pytest.approx(0.4)
    assert dark.disentangler(light={"secondary": 0.3, "primary": 0.7}).components[0].light == 0.7
    with pytest.raises(ValueError, match="must name"):
        dark.disentangler(light={"A": 0.5, "B": 0.5})


def test_an_eclipsing_solution_gives_k2_from_the_mass_ratio():
    # EclipsingSpectroSB2 rows publish K1 and M2/M1 = K1/K2, not K2, and no period error.
    eclipsing = _nss_row(
        solution_type="EclipsingSpectroSB2",
        subtype="Circular",
        semi_amplitude_secondary=None,
        semi_amplitude_secondary_error=None,
        mass_ratio=0.8,
        mass_ratio_error=0.008,
        period_error=None,
        eccentricity=0.0,
        eccentricity_error=None,
        arg_periastron=0.0,
        g_luminosity_ratio=0.25,
    )
    source = _source(nss=eclipsing)
    orbit = source.sb2_orbit
    assert orbit is not None and orbit.double_lined
    assert orbit.semi_amplitude_secondary == pytest.approx(62.5)
    expected = 62.5 * math.hypot(0.2 / 50.0, 0.008 / 0.8)
    assert orbit.errors["semi_amplitude_secondary"] == pytest.approx(expected)
    declared, names = source.orbit_declaration()
    assert names == ("primary", "secondary") and isinstance(declared.ecc, Fixed)
    assert declared.period.hi - declared.period.lo == pytest.approx(2e-4 * 4.0)
    assert source.light_fractions() == pytest.approx({"primary": 0.8, "secondary": 0.2})
    # K1 > K2 (the solutions ESA lists for a component swap): the brighter fraction goes to
    # the component with the smaller semi-amplitude.
    swapped = _source(nss={**eclipsing, "mass_ratio": 1.25})
    assert swapped.sb2_orbit.semi_amplitude_secondary == pytest.approx(40.0)
    assert swapped.light_fractions() == pytest.approx({"primary": 0.2, "secondary": 0.8})
    assert swapped.orbit_declaration()[1] == ("secondary", "primary")
    assert swapped.disentangler().components[0].light == pytest.approx(0.8)


def test_a_source_without_a_double_lined_solution_needs_an_orbit():
    source = _source(reordered="null")
    with pytest.raises(ValueError, match="rv_orbit"):
        source.orbit_declaration()
    fitted = source.rv_orbit()
    orbit, names = source.orbit_declaration(fitted)
    assert orbit.period.start_at == pytest.approx(4.0, rel=1e-4)
    dis = source.disentangler(source=fitted, light=(0.5, 0.5))
    assert [s.name for s in dis.components] == list(names)


def test_an_eccentricity_above_the_limit_is_reported():
    source = _source(nss=_nss_row(eccentricity=0.99, eccentricity_error=0.0015))
    with pytest.warns(UserWarning, match="cannot contain"):
        orbit, _ = source.orbit_declaration()
    assert orbit.ecc.hi == pytest.approx(0.95)
    entry = tomllib.loads(source.config_entry())["stars"][0]
    assert entry["ecc"] == [0.0, 0.95] and entry["ecc_max"] == 0.95


def test_the_conjunction_window_excludes_the_other_conjunction():
    # At e = 0.9 and omega = 30 deg the two conjunctions are 0.027 P apart, inside the
    # +-0.05 P window of a circular orbit.
    from albireo.kepler import t_conj_from_t_peri

    nss = _nss_row(eccentricity=0.9, eccentricity_error=0.001, arg_periastron=30.0)
    source = _source(nss=nss)
    orbit, _ = source.orbit_declaration()
    o = source.sb2_orbit
    other = float(t_conj_from_t_peri(o.t_peri_bjd, period=4.0, ecc=0.9, omega=o.omega + math.pi))
    centre = orbit.t_conj.start_at
    shift = other - centre - round((other - centre) / 4.0) * 4.0
    assert 0.0 < abs(shift) < 0.05 * 4.0
    assert not orbit.t_conj.lo <= centre + shift <= orbit.t_conj.hi
    assert orbit.t_conj.hi - orbit.t_conj.lo == pytest.approx(abs(shift), rel=1e-6)


def test_a_fitted_orbit_keeps_the_archive_names_and_published_light():
    source = _source()
    fitted = source.rv_orbit()
    # The luminosity ratio is the solution's; the fitted orbit carries none.
    dis = source.disentangler(source=fitted)
    assert dis.components[0].light == pytest.approx(2 / 3)
    renamed = g._renamed(fitted, ("A", "B"))
    with pytest.raises(ValueError, match="named 'primary' and 'secondary'"):
        source.orbit_declaration(renamed)


def test_the_diagonal_model_keeps_the_published_errors():
    source = _source()
    scaled = source.disentangler().dataset[0].ivar[10]
    assert scaled == pytest.approx(1.0 / (g.ERROR_SCALE * 0.01) ** 2)
    diagonal = source.disentangler(noise_correlation=None).dataset[0].ivar[10]
    assert diagonal == pytest.approx(1.0 / 0.01**2)
    forced = source.disentangler(noise_correlation=None, error_scale=0.85).dataset[0].ivar[10]
    assert forced == pytest.approx(scaled)
    # A zero correlation is the diagonal model too.
    for declared in (0.0, {"RVS": 0.0}, Fixed(0.0)):
        ivar = source.disentangler(noise_correlation=declared).dataset[0].ivar[10]
        assert ivar == pytest.approx(1.0 / 0.01**2)
    from albireo import Between

    assert g._is_diagonal({"GIRAFFE": 0.3}) and g._is_diagonal(None)
    assert not g._is_diagonal("fit") and not g._is_diagonal(Between(-0.9, 0.9))
    assert not g._is_diagonal({"RVS": 0.24})
    assert g._is_diagonal(Fixed(0.0)) and not g._is_diagonal(Fixed(0.24))


def _rvs_template():
    grid = ab.LogGrid.from_wavelength_range(8400.0, 8760.0, dv_kms=2.0)
    x = np.log(grid.wave)
    deviation = np.zeros(grid.n)
    for line in (8500.4, 8544.4, 8664.5):  # the calcium triplet, vacuum
        deviation -= 0.3 * np.exp(-0.5 * ((x - np.log(line)) / (12.0 / ab.C_KMS)) ** 2)
    return ab.Template("star", grid, deviation, v_zero_kms=0.0)


def test_velocity_curves_keep_the_published_errors_and_every_transit():
    methods = [3] * 10
    methods[2] = 4
    rows = _spectrum_rows(n=10, methods=methods, contaminated={3})
    rows[5]["deblended_ccds"] = 2
    spectra = g.read_epoch_spectra(_csv(SPECTRUM_HEADER, rows).encode())[SID]
    source = g.GaiaDR4Source(SID, {"has_epoch_rvs": 3}, (), spectra, None)
    axis = np.arange(-100.0, 100.1, 2.0)
    curves = source.velocity_curves(_rvs_template(), axis, scale="free")
    kept = source.kept_transits()
    assert curves.epoch_id == tuple(str(int(t)) for t in kept) and curves.id_name == "transit_id"
    reasons = spectra.reasons()
    assert curves.excluded == {
        str(int(spectra.transit_id[k])): reasons[k] for k in range(10) if reasons[k]
    }
    assert set(curves.excluded) | set(curves.epoch_id) == {str(int(t)) for t in spectra.transit_id}
    np.testing.assert_array_equal(curves.flag, kept == spectra.transit_id[5])
    np.testing.assert_array_equal(curves.bjd, spectra.bjd[[not r for r in reasons]])
    assert curves.metadata["time_scale"] == "TDB" and curves.metadata["source_id"] == str(SID)
    assert curves.metadata["error_scale"] == 1.0
    # The fixture's noise has the size of its published error: with the published errors
    # the reduced chi-square is one, with ERROR_SCALE it would be 1 / 0.85^2.
    assert np.median(curves.reduced_chi2) == pytest.approx(1.0, abs=0.06)
    scaled = source.velocity_curves(_rvs_template(), axis, scale="free", error_scale=g.ERROR_SCALE)
    assert np.median(scaled.reduced_chi2) == pytest.approx(1.0 / g.ERROR_SCALE**2, rel=0.06)
    # A selection of transits leaves the others accounted for.
    chosen = source.velocity_curves(_rvs_template(), axis, transits=kept[:2])
    assert chosen.epoch_id == tuple(str(int(t)) for t in kept[:2])
    assert sum(r == "not among the requested transits" for r in chosen.excluded.values()) == 6


# -- the archive client ------------------------------------------------------------------


@pytest.fixture
def archive(monkeypatch, tmp_path):
    """Both services stubbed, the cache in ``tmp_path``; ``calls`` records every request."""
    monkeypatch.setenv("ALBIREO_DATA_DIR", str(tmp_path))
    orbit = g.NSSOrbit.from_row(_nss_row())
    tables = {
        g.EPOCH_SPECTRUM: (SPECTRUM_HEADER, {SID: _spectrum_rows(n=12)}),
        g.EPOCH_PARAMETERS_DOUBLE: (DOUBLE_HEADER, {SID: _double_rows(orbit, n=12)}),
    }
    calls: dict[str, list] = {"datalink": [], "tap": []}

    def datalink(ids, retrieval_type, *, timeout):
        calls["datalink"].append((tuple(ids), retrieval_type))
        header, by_source = tables[retrieval_type]
        rows = [row for sid in ids for row in by_source.get(sid, [])]
        return _zip({f"{retrieval_type}.csv": _csv(header, rows)})

    def tap(adql, *, timeout):
        calls["tap"].append(adql)
        if "nss_two_body_orbit" in adql:
            return [_nss_row()] if str(SID) in adql else []
        out = []
        for sid in (SID, OTHER):
            if str(sid) in adql:
                out.append(
                    {
                        "source_id": sid,
                        "has_epoch_rvs": 3 if sid == SID else 0,
                        "rv_assumed_sb2": sid == SID,
                        "ref_epoch": 2017.5,
                    }
                )
        return out

    monkeypatch.setattr(g, "_datalink_request", datalink)
    monkeypatch.setattr(g, "_tap", tap)
    return calls


def test_datalink_tables_are_cached_per_source(archive, tmp_path):
    tables = g.datalink_tables([SID, OTHER], g.EPOCH_SPECTRUM, batch_size=1)
    assert tables[OTHER] == "" and tables[SID].startswith("solution_id,")
    assert len(archive["datalink"]) == 2
    assert (tmp_path / "gaia_dr4" / "epoch_spectrum_rvs" / f"{SID}.csv").is_file()
    assert (tmp_path / "gaia_dr4" / "epoch_spectrum_rvs" / f"{OTHER}.none").is_file()
    again = g.datalink_tables([f"Gaia DR4 {SID}", OTHER], g.EPOCH_SPECTRUM)
    assert again == tables and len(archive["datalink"]) == 2
    assert g.read_epoch_spectra(again[SID].encode())[SID].n_transits == 12
    with pytest.raises(ValueError, match="repeat"):
        g.datalink_tables([SID, SID])
    with pytest.raises(ValueError, match="not a Gaia source_id"):
        g.datalink_tables(["HD 123"])


def test_a_response_without_a_table_is_not_cached(archive, tmp_path, monkeypatch):
    real = g._datalink_request
    monkeypatch.setattr(g, "_datalink_request", lambda ids, kind, *, timeout: b"")
    assert g.datalink_tables([SID]) == {SID: ""}
    assert not list((tmp_path / "gaia_dr4").rglob(f"{SID}.*"))
    monkeypatch.setattr(g, "_datalink_request", real)
    assert g.datalink_tables([SID])[SID].startswith("solution_id,")
    # A zip with an error report and no table raises and names the sources.
    report = _zip({"error.xml": "<error/>"})
    monkeypatch.setattr(g, "_datalink_request", lambda ids, kind, *, timeout: report)
    with pytest.raises(RuntimeError, match=f"error.xml.*{OTHER}"):
        g.datalink_tables([OTHER])


def test_a_failed_request_names_the_sources(archive, monkeypatch):
    from albireo import archive as client

    def fail(what, call, attempts=5):
        raise RuntimeError(f"{what} failed after {attempts} attempts: TimeoutError()")

    monkeypatch.setattr(client, "_with_retries", fail)
    with pytest.raises(RuntimeError, match=f"sources not retrieved: \\[{SID}, {OTHER}\\]"):
        g.datalink_tables([SID, OTHER], cache=False)


def test_prefetch_retrieves_many_sources_in_joint_requests(archive):
    g.prefetch([SID, OTHER])
    # One query of each kind for both sources; spectra for the one that has them.
    assert len(archive["tap"]) == 2
    assert archive["datalink"] == [((SID,), g.EPOCH_SPECTRUM), ((SID,), g.EPOCH_PARAMETERS_DOUBLE)]
    n = len(archive["datalink"]) + len(archive["tap"])
    ab.fetch_gaia_dr4(SID)
    ab.fetch_gaia_dr4(OTHER)
    assert len(archive["datalink"]) + len(archive["tap"]) == n


def test_prefetch_skips_an_unknown_source_within_the_joint_query(archive):
    g.prefetch([4000000000000000009, SID, OTHER])
    assert len(archive["tap"]) == 2
    assert archive["datalink"] == [((SID,), g.EPOCH_SPECTRUM), ((SID,), g.EPOCH_PARAMETERS_DOUBLE)]
    with pytest.raises(ValueError, match="no source"):
        ab.fetch_gaia_dr4(4000000000000000009)


def test_the_double_lined_table_is_requested_where_it_can_have_rows(archive):
    assert g._may_be_double({"rv_assumed_sb2": False, "fraction_double_lined": 0.1})
    assert g._may_be_double({"rv_assumed_sb2": True})
    assert not g._may_be_double({"rv_assumed_sb2": False, "fraction_double_lined": 0.0})
    assert not g._may_be_double({"fraction_double_lined": None})
    star = ab.fetch_gaia_dr4(SID, double=False)
    assert star.double is None and not star.double_requested
    assert "not retrieved" in star.summary()
    assert "no double-lined transits detected" in ab.fetch_gaia_dr4(OTHER).summary()
    empty = g.GaiaDR4Source(SID, star.info, star.orbits, star.spectra, None)
    assert "no double-lined transits in the archive" in empty.summary()


def test_fetch_assembles_a_source_and_reads_it_back_from_the_cache(archive):
    star = ab.fetch_gaia_dr4(SID)
    assert star.spectra.n_transits == 12 and len(star.double) == 12
    assert star.sb2_orbit.period == 4.0 and star.rv_assumed_sb2
    assert "ordered by the NSS orbit" in star.summary()
    n_requests = len(archive["datalink"]) + len(archive["tap"])
    again = ab.fetch_gaia_dr4(f"Gaia DR4 {SID}")
    assert len(archive["datalink"]) + len(archive["tap"]) == n_requests
    np.testing.assert_array_equal(again.spectra.flux, star.spectra.flux)
    faint = ab.fetch_gaia_dr4(OTHER)
    assert faint.spectra is None and faint.double is None
    with pytest.raises(ValueError, match="no source"):
        ab.fetch_gaia_dr4(4000000000000000009)


def test_the_config_entry_loads_as_a_pipeline_star(archive):
    from albireo.pipeline import config_from_dict

    source = ab.fetch_gaia_dr4(SID)
    entry = source.config_entry()
    data = tomllib.loads(entry)
    star = data["stars"][0]
    assert star["gaia_dr4"] == SID and star["period"][0] < 4.0 < star["period"][1]
    # The solution's conjunction is declared, so the names stay on the published stars.
    assert star["t_conj"][0] < source.sb2_orbit.t_conj_bjd < star["t_conj"][1]
    assert [c["name"] for c in star["components"]] == ["primary", "secondary"]
    assert star["components"][0]["light"] == pytest.approx(2 / 3, abs=1e-4)
    assert star["noise_correlation"] == g.NOISE_CORRELATION
    config = config_from_dict(data)
    assert config.stars[0].gaia_dr4 == SID
    assert star["region"] == [8460.0, 8700.0]


def test_the_config_entry_overrides_the_template_region_and_eccentricity(archive):
    from albireo.pipeline import (
        _check_declared_ecc,
        _star_settings,
        config_from_dict,
        config_template,
    )

    source = ab.fetch_gaia_dr4(SID)
    text = config_template() + "\n" + source.config_entry()
    config = config_from_dict(tomllib.loads(text))
    star = next(s for s in config.stars if s.gaia_dr4 == SID)
    settings = _star_settings(star, config.analysis)
    assert tuple(settings.region) == (8460.0, 8700.0)
    _check_declared_ecc(star, settings)
    eccentric = g.GaiaDR4Source(
        SID,
        source.info,
        (g.NSSOrbit.from_row(_nss_row(eccentricity=0.6)),),
        source.spectra,
        source.double,
    )
    entry = tomllib.loads(eccentric.config_entry())["stars"][0]
    assert entry["ecc"] == [0.0, 0.7] and entry["ecc_max"] == 0.7
    config = config_from_dict({"stars": [entry]})
    _check_declared_ecc(config.stars[0], _star_settings(config.stars[0], config.analysis))


def test_an_implausible_fitted_orbit_is_not_declared(monkeypatch):
    source = _source(reordered="null")
    entry = tomllib.loads(source.config_entry())["stars"][0]
    assert isinstance(entry["period"], list)  # the fitted orbit is plausible
    implausible = g._implausible
    monkeypatch.setattr(g, "_implausible", lambda orbit, table: "reduced chi-square 87")
    text = source.config_entry()
    assert 'period = "search"' in text and "implausible (reduced chi-square 87)" in text
    entry = tomllib.loads(text)["stars"][0]
    assert "k" not in entry["components"][0] and "t_conj" not in entry
    stub = SimpleNamespace(chi2=10.0, n_points=12, n_parameters=7, k=np.array([150.0, 160.0]))
    table = SimpleNamespace(velocity=np.array([[10.0, -50.0], [-20.0, 60.0]]))
    assert "K1 + K2 = 310.0" in implausible(stub, table)
    worse = SimpleNamespace(**{**vars(stub), "chi2": 200.0})
    assert "reduced chi-square 40" in implausible(worse, table)
    plausible = SimpleNamespace(**{**vars(stub), "k": np.array([50.0, 60.0])})
    assert implausible(plausible, table) is None


def test_double_lined_targets_builds_one_query(monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(g, "_tap", lambda adql, *, timeout: seen.append(adql) or [])
    assert g.double_lined_targets(grvs_max=9.0, period_range=(1.0, 10.0), limit=5) == []
    adql = seen[0]
    assert "TOP 5 " in adql and "has_epoch_rvs = 3" in adql
    assert "external_apparent_grvs <= 9.0" in adql and "BETWEEN 1.0 AND 10.0" in adql
    assert "'EclipsingSpectroSB2'" in adql
    g.double_lined_targets(limit=None, solution_types=["SB2"])
    assert "TOP" not in seen[1] and "IN ('SB2')" in seen[1]
    with pytest.raises(ValueError, match="solution_types"):
        g.double_lined_targets(solution_types=["SB1"])
    with pytest.raises(ValueError, match="period_range"):
        g.double_lined_targets(period_range=(5.0, 1.0))
    with pytest.raises(ValueError, match="period_range"):
        g.double_lined_targets(period_range=(1.0, math.inf))
    for magnitude in (math.inf, math.nan):
        with pytest.raises(ValueError, match="grvs_max"):
            g.double_lined_targets(grvs_max=magnitude)


# -- the pipeline and the command line ----------------------------------------------------


def test_a_pipeline_star_takes_exactly_one_source():
    from albireo.pipeline import ComponentConfig, StarConfig

    parts = {"period": [3.9, 4.1], "components": [ComponentConfig("A", 1.0)]}
    star = StarConfig(name="x", gaia_dr4=f"Gaia DR4 {SID}", **parts)
    assert star.gaia_dr4 == SID
    with pytest.raises(ValueError, match="gaia_dr4="):
        StarConfig(name="x", gaia_dr4=SID, spectra="*.fits", **parts)
    for wrong in ("HD 123", [SID, OTHER], 4.5e18):
        with pytest.raises(ValueError, match="star 'x': gaia_dr4 takes one Gaia DR4 source_id"):
            StarConfig(name="x", gaia_dr4=wrong, **parts)


def test_the_pipeline_reads_a_gaia_dr4_star(archive):
    from albireo import pipeline

    logs: list[str] = []
    ctx = SimpleNamespace(
        star=SimpleNamespace(gaia_dr4=SID),
        settings=SimpleNamespace(region=None, mask=()),
        log=logs.append,
        flag=logs.append,
    )
    dataset, widths = pipeline._fetch_gaia_dr4(ctx)
    assert dataset.n_epochs == 12 and widths == {"RVS": pytest.approx(11.6, abs=0.01)}
    assert any("12 epoch spectra" in line for line in logs)
    # Without a declared correlation the model is diagonal and keeps the published errors.
    assert any("noise_correlation = 0.24" in line for line in logs)
    assert dataset[0].ivar[10] == pytest.approx(1.0 / 0.01**2)
    ctx.settings = SimpleNamespace(
        region=[8500.0, 8600.0], mask=[[8540.0, 8545.0]], noise_correlation=0.24
    )
    dataset, _ = pipeline._fetch_gaia_dr4(ctx)
    assert dataset[0].wave[0] >= 8500.0 and dataset[0].wave[-1] <= 8600.0
    assert dataset[0].ivar[10] == pytest.approx(1.0 / (g.ERROR_SCALE * 0.01) ** 2)
    # A zero correlation, or a table that leaves RVS out (0 for it), is diagonal as well;
    # a fitted correlation is not.
    for declared, scale in ((0.0, 1.0), ({"GIRAFFE": 0.3}, 1.0), ("fit", g.ERROR_SCALE)):
        ctx.settings = SimpleNamespace(region=None, mask=(), noise_correlation=declared)
        dataset, _ = pipeline._fetch_gaia_dr4(ctx)
        assert dataset[0].ivar[10] == pytest.approx(1.0 / (scale * 0.01) ** 2)


def test_fetch_on_the_command_line_routes_gaia_identifiers(archive, capsys, monkeypatch):
    from albireo import archive as eso
    from albireo import cli

    def no_bloem(*args, **kwargs):
        raise AssertionError("a Gaia identifier went to the BLOeM route")

    monkeypatch.setattr(eso, "resolve_bloem", no_bloem)
    assert cli.main(["fetch", str(SID)]) == 0
    out = capsys.readouterr().out
    assert f"gaia_dr4 = {SID}" in out and "Add to your albireo.toml" in out
    assert cli.main(["fetch", str(OTHER)]) == 1
    assert "no epoch spectra" in capsys.readouterr().err


# -- the archive itself --------------------------------------------------------------------


@pytest.mark.network
def test_a_real_source_follows_its_published_orbit(tmp_path, monkeypatch):
    monkeypatch.setenv("ALBIREO_DATA_DIR", str(tmp_path))
    star = ab.fetch_gaia_dr4(1605384768664712320)
    assert star.has_epoch_rvs == 3 and star.spectra.n_transits >= 40
    orbit = star.sb2_orbit
    assert orbit is not None and orbit.solution_type == "SB2"
    table = star.velocity_table()
    model = np.stack([orbit.radial_velocity(table.bjd, c) for c in (0, 1)])
    good = np.isfinite(table.velocity)
    assert np.sqrt(np.mean((table.velocity - model)[good] ** 2)) < 2.0
    dataset = star.dataset()
    assert dataset.n_epochs == star.kept_transits().size
