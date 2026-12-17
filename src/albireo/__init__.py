"""albireo: GPU-accelerated Bayesian spectral disentangling of spectroscopic binaries.

albireo infers the orbital elements and the individual component spectra of double- and
multiple-lined spectroscopic binaries from a time series of composite spectra, in JAX.
The component spectra are marginalized analytically and only the nonlinear parameters
are sampled. The equations are in ``docs/math.md``.

albireo requires float64: the adjoint identities, log-determinants and sub-km/s velocity
work are not reliable in float32, so importing the package enables JAX x64 mode. Setting
the environment variable ``ALBIREO_DISABLE_X64`` before import disables this for
experiments; the test suite does not pass without x64.
"""

import os

if not os.environ.get("ALBIREO_DISABLE_X64"):
    import jax

    jax.config.update("jax_enable_x64", True)

from albireo.apf import ApfWavelengths, read_apf_exposure
from albireo.archive import (
    ArchiveRecord,
    BloemTarget,
    bloem_catalogue,
    bloem_spectra,
    download,
    query,
    resolve_bloem,
    spectra_query,
)
from albireo.benchmark import BenchmarkConfig, BenchmarkRun, Tier, run_benchmark, write_report
from albireo.calibrate import DetectionLimit, detection_limit
from albireo.curves import VelocityCurves, read_velocity_curves, velocity_curves
from albireo.data import Dataset, EpochData
from albireo.examples import clear_example_cache, example_info, example_names, load_example
from albireo.facade import (
    LSF,
    Between,
    Disentangler,
    EpochRenormalization,
    Fit,
    Fixed,
    Known,
    Nebular,
    Orbit,
    Posterior,
    Sampled,
    Scanned,
    Smoothness,
    Star,
    Telluric,
)
from albireo.forecast import SensitivityForecast, plan_epochs, sensitivity_forecast
from albireo.forward import (
    PER_EPOCH,
    Problem,
    build_problem,
    data_residual_zscores,
    with_ar1,
    with_data,
    with_jitter,
    with_light_fractions,
    with_lsf,
    with_nebular_amplitudes,
    with_response,
    with_shifts,
    with_velocities,
)
from albireo.gaia import (
    RVS_DR3_MEAN,
    RVS_DR4_EPOCH,
    RVSProduct,
    RVSTruth,
    predict_grvs,
    rvs_snr_per_pixel,
    rvs_transit_times,
    simulate_rvs_dataset,
)
from albireo.gaia_dr4 import GaiaDR4Source, NSSOrbit, fetch_gaia_dr4
from albireo.grids import C_KMS, LogGrid, air_to_vacuum, log_doppler_shift, vacuum_to_air
from albireo.handoff import export_draws, write_gssp, write_ispec
from albireo.inference import (
    LaplaceCheck,
    MAPResult,
    MarginalOrbitModel,
    keplerian_residuals,
    laplace_check,
    laplace_inverse_mass,
    nebular_amplitudes,
    orbit_parameters,
    orbit_velocities,
    posterior_spectra,
    relative_velocities,
    relative_velocity_errors,
    run_map,
    run_nuts,
)
from albireo.kepler import (
    radial_velocity,
    solve_kepler,
    t_conj_from_t_peri,
    t_peri_from_t_conj,
    true_anomaly,
)
from albireo.library import (
    BoxInterpolator,
    SimplexInterpolator,
    SpectralLibrary,
    clear_library_cache,
    crossval_library,
    fetch_library,
    ingest_bosz,
    ingest_pollux,
    ingest_tlusty,
    library_info,
    library_interpolator,
    library_names,
    line_core_medium,
    load_library,
    save_library,
)
from albireo.likelihood import (
    MarginalResult,
    draw_spectra,
    marginal_loglikelihood,
    spectra_std,
)
from albireo.match import (
    EpochStatistics,
    FixedDilution,
    LabelMatch,
    RadiusRatio,
    ScalarDilution,
    StarLabels,
    match_labels,
    refit_draws,
)
from albireo.operators import (
    InterpOperator,
    RebinOperator,
    bin_edges_from_centers,
    convolve_spectrum,
    convolve_varying,
    convolve_varying_adjoint,
    gauss_hermite_kernel_traced,
    gaussian_kernel,
    gaussian_kernel_traced,
    gaussian_lsf_profiles,
    interp_operator,
    lsf_anchor_tables,
    rebin_operator,
    rotational_kernel,
    rotational_kernel_traced,
    rotational_radius_for,
    shift_spectrum,
    shift_spectrum_adjoint,
)
from albireo.pepsi import read_pepsi
from albireo.pipeline import (
    Analysis,
    ComponentConfig,
    PipelineConfig,
    PipelineRun,
    StarConfig,
    StarResult,
    config_from_dict,
    demo_config,
    load_config,
    run_pipeline,
    run_star,
    write_config_template,
)
from albireo.population import (
    BinarySystem,
    MainSequence,
    draw_population,
    from_debcat,
    from_gaia_sb2,
    query_gaia_sb2,
    read_population,
    write_population,
)
from albireo.preprocess import (
    TELLURIC_BANDS,
    continuum_correction,
    der_snr_sigma,
    estimate_ivar,
    fit_continuum,
    mask_flux_gaps,
    mask_ranges,
    mask_spikes,
    mask_tellurics,
    normalize,
    select_region,
    share_wavelength_grid,
    smooth_epoch,
)
from albireo.priors import (
    NEBULAR_LINES,
    SmoothnessPrior,
    nebular_windows,
    window_profile,
)
from albireo.results import load_fit, save_fit, to_inference_data, write_ascii
from albireo.rvorbit import RVOrbit, find_period, fit_rv_orbit
from albireo.scan import K2ScanResult, k2_scan
from albireo.simulate import (
    InstrumentSpec,
    OrbitParams,
    SimulationTruth,
    resimulate,
    simulate_dataset,
    synthetic_deviation_spectrum,
    synthetic_nebular_spectrum,
    synthetic_telluric_spectrum,
)
from albireo.telluric import (
    TelluricLines,
    TelluricShift,
    telluric_lines,
    telluric_lsf,
    telluric_shift,
)
from albireo.templatefit import TemplateDeviation, TemplateFit, fit_templates, line_deviation
from albireo.todcor import (
    Template,
    TodcorBatch,
    TodcorSurface,
    VelocityTable,
    todcor,
    todcor_batch,
    todcor_surface,
)

__version__ = "0.1.0.dev0"

# albireo.io and albireo.plotting import their optional dependencies (astropy; matplotlib
# and arviz) inside their functions, so either module could be imported here. They are
# imported on first attribute access instead, which keeps two large modules that most
# analyses do not call out of `import albireo`. A function called without its dependency
# raises an error that names the missing extra.
_IO_EXPORTS = frozenset(
    {
        "RawSpectrum",
        "read_dataset",
        "read_spectrum",
        "region_coverage",
        "to_epoch",
        "write_spectra",
    }
)

_PLOT_EXPORTS = frozenset(
    {
        "plot_corner",
        "plot_detection",
        "plot_detection_limit",
        "plot_forecast",
        "plot_light_fractions",
        "plot_lsf",
        "plot_phase_fold",
        "plot_phase_scan",
        "plot_residual_zscores",
        "plot_rv_curve",
        "plot_spectra",
        "plot_todcor_surface",
        "plot_velocity_table",
    }
)


def __getattr__(name: str):
    if name in _IO_EXPORTS:
        from albireo import io

        return getattr(io, name)
    if name in _PLOT_EXPORTS:
        from albireo import plotting

        return getattr(plotting, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(__all__) | _IO_EXPORTS | _PLOT_EXPORTS)


__all__ = [
    "C_KMS",
    "LSF",
    "NEBULAR_LINES",
    "PER_EPOCH",
    "RVS_DR3_MEAN",
    "RVS_DR4_EPOCH",
    "TELLURIC_BANDS",
    "Analysis",
    "ApfWavelengths",
    "ArchiveRecord",
    "BenchmarkConfig",
    "BenchmarkRun",
    "Between",
    "BinarySystem",
    "BloemTarget",
    "BoxInterpolator",
    "ComponentConfig",
    "Dataset",
    "DetectionLimit",
    "Disentangler",
    "EpochData",
    "EpochRenormalization",
    "EpochStatistics",
    "Fit",
    "Fixed",
    "FixedDilution",
    "GaiaDR4Source",
    "InstrumentSpec",
    "InterpOperator",
    "K2ScanResult",
    "Known",
    "LabelMatch",
    "LaplaceCheck",
    "LogGrid",
    "MAPResult",
    "MainSequence",
    "MarginalOrbitModel",
    "MarginalResult",
    "NSSOrbit",
    "Nebular",
    "Orbit",
    "OrbitParams",
    "PipelineConfig",
    "PipelineRun",
    "Posterior",
    "Problem",
    "RVOrbit",
    "RVSProduct",
    "RVSTruth",
    "RadiusRatio",
    "RawSpectrum",
    "RebinOperator",
    "Sampled",
    "ScalarDilution",
    "Scanned",
    "SensitivityForecast",
    "SimplexInterpolator",
    "SimulationTruth",
    "Smoothness",
    "SmoothnessPrior",
    "SpectralLibrary",
    "Star",
    "StarConfig",
    "StarLabels",
    "StarResult",
    "Telluric",
    "TelluricLines",
    "TelluricShift",
    "Template",
    "TemplateDeviation",
    "TemplateFit",
    "Tier",
    "TodcorBatch",
    "TodcorSurface",
    "VelocityCurves",
    "VelocityTable",
    "air_to_vacuum",
    "bin_edges_from_centers",
    "bloem_catalogue",
    "bloem_spectra",
    "build_problem",
    "clear_example_cache",
    "clear_library_cache",
    "config_from_dict",
    "continuum_correction",
    "convolve_spectrum",
    "convolve_varying",
    "convolve_varying_adjoint",
    "crossval_library",
    "data_residual_zscores",
    "demo_config",
    "der_snr_sigma",
    "detection_limit",
    "download",
    "draw_population",
    "draw_spectra",
    "estimate_ivar",
    "example_info",
    "example_names",
    "export_draws",
    "fetch_gaia_dr4",
    "fetch_library",
    "find_period",
    "fit_continuum",
    "fit_rv_orbit",
    "fit_templates",
    "from_debcat",
    "from_gaia_sb2",
    "gauss_hermite_kernel_traced",
    "gaussian_kernel",
    "gaussian_kernel_traced",
    "gaussian_lsf_profiles",
    "ingest_bosz",
    "ingest_pollux",
    "ingest_tlusty",
    "interp_operator",
    "k2_scan",
    "keplerian_residuals",
    "laplace_check",
    "laplace_inverse_mass",
    "library_info",
    "library_interpolator",
    "library_names",
    "line_core_medium",
    "line_deviation",
    "load_config",
    "load_example",
    "load_fit",
    "load_library",
    "log_doppler_shift",
    "lsf_anchor_tables",
    "marginal_loglikelihood",
    "mask_flux_gaps",
    "mask_ranges",
    "mask_spikes",
    "mask_tellurics",
    "match_labels",
    "nebular_amplitudes",
    "nebular_windows",
    "normalize",
    "orbit_parameters",
    "orbit_velocities",
    "plan_epochs",
    "plot_corner",
    "plot_detection",
    "plot_detection_limit",
    "plot_forecast",
    "plot_light_fractions",
    "plot_lsf",
    "plot_phase_fold",
    "plot_phase_scan",
    "plot_residual_zscores",
    "plot_rv_curve",
    "plot_spectra",
    "plot_todcor_surface",
    "plot_velocity_table",
    "posterior_spectra",
    "predict_grvs",
    "query",
    "query_gaia_sb2",
    "radial_velocity",
    "read_apf_exposure",
    "read_dataset",
    "read_pepsi",
    "read_population",
    "read_spectrum",
    "read_velocity_curves",
    "rebin_operator",
    "refit_draws",
    "region_coverage",
    "relative_velocities",
    "relative_velocity_errors",
    "resimulate",
    "resolve_bloem",
    "rotational_kernel",
    "rotational_kernel_traced",
    "rotational_radius_for",
    "run_benchmark",
    "run_map",
    "run_nuts",
    "run_pipeline",
    "run_star",
    "rvs_snr_per_pixel",
    "rvs_transit_times",
    "save_fit",
    "save_library",
    "select_region",
    "sensitivity_forecast",
    "share_wavelength_grid",
    "shift_spectrum",
    "shift_spectrum_adjoint",
    "simulate_dataset",
    "simulate_rvs_dataset",
    "smooth_epoch",
    "solve_kepler",
    "spectra_query",
    "spectra_std",
    "synthetic_deviation_spectrum",
    "synthetic_nebular_spectrum",
    "synthetic_telluric_spectrum",
    "t_conj_from_t_peri",
    "t_peri_from_t_conj",
    "telluric_lines",
    "telluric_lsf",
    "telluric_shift",
    "to_epoch",
    "to_inference_data",
    "todcor",
    "todcor_batch",
    "todcor_surface",
    "true_anomaly",
    "vacuum_to_air",
    "velocity_curves",
    "window_profile",
    "with_ar1",
    "with_data",
    "with_jitter",
    "with_light_fractions",
    "with_lsf",
    "with_nebular_amplitudes",
    "with_response",
    "with_shifts",
    "with_velocities",
    "write_ascii",
    "write_config_template",
    "write_gssp",
    "write_ispec",
    "write_population",
    "write_report",
    "write_spectra",
]
