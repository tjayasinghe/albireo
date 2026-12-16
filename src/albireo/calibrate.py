"""Injection-recovery calibration of the faint-companion detection statistic.

:func:`albireo.scan.k2_scan` reports the detection statistic ``D`` and the semi-amplitude
at its peak. Interpreting the peak requires the null distribution of ``D`` (how often noise
alone produces a peak of that size) and the completeness (how often a companion of a given
brightness would have been detected). Neither has a closed form. ``D`` is not
asymptotically chi-squared. The companion is a boundary hypothesis whose nuisance parameter
is a prior-regularized function, so Wilks' theorem does not apply. ``D`` depends on the
companion's prior scale ``(tau_2, eta_2)``, on the epoch sampling, on the masks and on the
per-pixel weights (``docs/math.md`` section 6.2).

Both distributions are therefore measured. Companion-free datasets drawn from the fitted
model and scanned exactly as the observed data were give the null distribution of the peak
``D``. A companion injected at a ladder of light fractions gives the completeness curve.
Together they give a completeness limit at a stated confidence: the light fraction above
which a companion would have been detected at, for example, 95% confidence. Each trial is
drawn through the observed dataset's own operators (:func:`albireo.simulate.resimulate`),
so the epoch times, barycentric velocities, chip gaps, cosmic-ray hits, native wavelength
solutions, response and per-pixel weights are those of the data. Only the noise and the
injected spectra change, through a data-term swap (:func:`albireo.forward.with_data`) that
reuses the rebin operators and pair tables, so thousands of trials cost scan time rather
than build time.

The detection threshold is the smallest ``D`` whose estimated false-alarm probability
``(1 + #{null >= D}) / (N + 1)`` is no larger than requested, so the realized null
exceedance never exceeds the nominal rate, and no false-alarm probability below
``1 / (N + 1)`` is reported.

The calibration is conditional on the assumed ``K_1``, orbit, light fractions and
companion spectrum. By default the null trials are drawn at the ``K_1``, orbit and light
fractions the scan assumes, so the threshold is self-consistent with those assumptions
and cannot show that any of them is wrong. ``K_1`` matters most, because an error in it inflates
``D``. Unremoved primary signal is coherent across epochs, the companion's free spectrum
absorbs it, and the peak grows. A ``K_1`` 10% high tripled the detection statistic and
lowered the recovered companion's correlation with the injected line pattern from 0.96 to
0.49 (``docs/benchmarks.md``). A calibrated threshold does not flag this. Marginalizing
``K_1`` (``k1_sigma=``) addresses it, and the two are complementary. The observable is
``ell_2 * d_2``, so a companion with no lines is undetectable at any light fraction and
one with deeper lines than assumed is found below the quoted limit. The default template
is the primary's own recovered spectrum, the usual assumption in the literature. The
assumption should be quoted with the limit.

Four options separate the trials from the scan's assumptions, so that the calibration can
measure what a self-consistent one cannot (``docs/math.md`` section 6.2). With all of
them off the trials are those of the self-consistent calibration, draw for draw. They are
off by default, except that a dataset can state the noise and templates its data call
for, and the defaults then follow it: a Gaia DR4 dataset
(:class:`albireo.gaia_dr4.GaiaDR4Dataset`) calls for the measured DR4 noise and posterior
templates.

* ``k2_true=(low, high)`` draws each injected companion's semi-amplitude uniformly from
  that interval, so that a companion falls between the trial values of the scan as a
  real one would. A companion injected on a trial value is recovered at its own value,
  which no real companion is.
* ``draw_k1_sigma`` draws the injected primary's ``K_1`` per trial from a normal
  distribution about the assumed value, in the companion-free trials as well. The
  threshold then includes the peaks that an error in ``K_1`` produces.
* ``draw_noise_scale`` and ``draw_noise_correlation`` give the drawn noise its own
  standard deviation, relative to the dataset's errors, and its own AR(1) coefficient,
  while the scan keeps its own noise model. A dataset whose published errors are wrong
  or whose noise is correlated is then calibrated with the noise it has rather than the
  noise the scan assumes.
* ``draw_templates="posterior"`` injects, in each trial, a draw of the primary's spectrum
  (and of the telluric and nebular ones) from the conditional posterior of the
  no-companion fit, instead of its posterior mean. The posterior mean is smoother than
  the spectrum it estimates, and a model with one more free component can recover part
  of what the smoothing removed. On Gaia DR4 RVS spectra the posterior mean raised the
  companion-free peaks, and of the draws tried only the measured DR4 noise with
  posterior templates gave a null of the right size on SB1 control sources
  (``docs/benchmarks.md``).

Every trial also records the trial ``K_2`` at its peak. A detection at the wrong
semi-amplitude is a detection but not a localization, and the two are reported
separately: :attr:`DetectionLimit.localization` counts the injected trials that are
detected and peak within ``k2_tolerance`` of the injected ``K_2``. Completeness,
localization and the false-alarm probability have exact binomial intervals
(:meth:`DetectionLimit.completeness_interval`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from albireo.data import Dataset
from albireo.forward import with_ar1, with_data, with_jitter, with_light_fractions
from albireo.grids import LogGrid
from albireo.inference import MarginalOrbitModel
from albireo.likelihood import _unpack
from albireo.priors import SmoothnessPrior
from albireo.scan import _check_search, _k1_quadrature, _logsumexp, _scan_grids
from albireo.simulate import _model_applier, resimulate
from albireo.solver import sample_standard

__all__ = ["DetectionLimit", "detection_limit"]


@dataclass(frozen=True)
class DetectionLimit:
    """Result of :func:`detection_limit`: a null distribution and a completeness curve.

    ``null_peaks`` is the largest ``D`` reached anywhere on ``k2_grid`` in each
    companion-free trial. That maximum, not ``D`` at one trial ``K_2``, is the statistic
    a search reports, and calibrating the pointwise statistic instead understates the
    false-alarm rate. ``signal_peaks`` is the same quantity with a companion injected,
    one row per rung of ``ell2_grid``.

    ``null_k2_peaks`` and ``signal_k2_peaks`` hold the trial ``K_2`` at which each of
    those maxima falls, and ``signal_k2_true`` the ``K_2`` at which each companion was
    injected. ``k2_true`` is a number, or the ``(low, high)`` interval from which the
    injected ``K_2`` were drawn. ``draws`` records how the trials differ from the scan's
    assumptions (the ``draw_*`` arguments of :func:`detection_limit`; ``None`` where they
    do not).
    """

    ell2_grid: np.ndarray  # injected companion light fractions
    null_peaks: np.ndarray  # (n_null,) max D per companion-free trial
    signal_peaks: np.ndarray  # (n_ell, n_trials) max D per injected trial
    threshold: float  # D at the requested false-alarm probability
    false_alarm: float  # the requested false-alarm probability
    fap_floor: float  # 1 / (n_null + 1): the smallest FAP this many trials can resolve
    completeness: np.ndarray  # (n_ell,) fraction of injected trials above threshold
    confidence: float
    ell2_limit: float  # smallest ell_2 detected at `confidence` (nan if never reached)
    k2_true: float | tuple[float, float]
    k2_grid: np.ndarray
    k1_marginalized: bool
    limit_is_bracketed: bool = True  # False when the ladder never straddles `confidence`
    null_k2_peaks: np.ndarray | None = None  # (n_null,) trial K2 at each null maximum
    signal_k2_peaks: np.ndarray | None = None  # (n_ell, n_trials) trial K2 at each maximum
    signal_k2_true: np.ndarray | None = None  # (n_ell, n_trials) injected K2 of each trial
    k2_tolerance: float = float("nan")  # largest |K2 at peak - injected K2| that localizes
    draws: Mapping | None = None  # the draw_* arguments: how the trials depart from the scan

    @property
    def n_null(self) -> int:
        return int(self.null_peaks.size)

    def false_alarm_probability(self, d: float) -> float:
        """Probability that a companion-free dataset yields a peak at least as large as ``d``.

        The estimator is ``(1 + #{null >= d}) / (n_null + 1)``, which never returns
        zero. With finitely many trials, having no null trial above ``d`` is evidence for
        a small false-alarm rate, not for zero. A value equal to :attr:`fap_floor` means
        the rate is below the resolution of this calibration. A tighter bound needs more
        null trials.
        """
        return float((1 + np.count_nonzero(self.null_peaks >= d)) / (self.n_null + 1))

    @property
    def detected(self) -> np.ndarray:
        """``(n_ell, n_trials)``: whether each injected trial's peak exceeds the threshold."""
        return self.signal_peaks > self.threshold

    @property
    def localized(self) -> np.ndarray:
        """``(n_ell, n_trials)``: detected, and peaked within ``k2_tolerance`` of the truth.

        A peak at the wrong semi-amplitude is a detection of something, but not a
        measurement of the companion that was injected.
        """
        if self.signal_k2_peaks is None or self.signal_k2_true is None:
            raise ValueError("this result does not record where the injected trials peaked")
        near = np.abs(self.signal_k2_peaks - self.signal_k2_true) <= self.k2_tolerance
        return self.detected & near

    @property
    def localization(self) -> np.ndarray:
        """``(n_ell,)``: the fraction of injected trials that are :attr:`localized`."""
        return np.mean(self.localized, axis=1)

    def completeness_interval(self, level: float = 0.95) -> np.ndarray:
        """``(n_ell, 2)``: Clopper-Pearson interval of the completeness of each rung.

        The interval is exact for the binomial count of detected trials and conservative
        (its coverage is at least ``level``). It describes the uncertainty from the number
        of injected trials at a given threshold. The threshold is itself estimated from
        the companion-free trials, and that uncertainty is not included.
        """
        n = self.signal_peaks.shape[1]
        return _binomial_interval(np.count_nonzero(self.detected, axis=1), n, level)

    def localization_interval(self, level: float = 0.95) -> np.ndarray:
        """``(n_ell, 2)``: Clopper-Pearson interval of :attr:`localization`."""
        n = self.signal_peaks.shape[1]
        return _binomial_interval(np.count_nonzero(self.localized, axis=1), n, level)

    def false_alarm_interval(self, d: float, level: float = 0.95) -> tuple[float, float]:
        """Clopper-Pearson interval of the probability that noise alone exceeds ``d``.

        From the number of companion-free trials whose peak is at least ``d``. Its upper
        end states how small a false-alarm rate the trials can support: with no trial
        above ``d`` it is ``1 - ((1 - level) / 2) ** (1 / n_null)``, about
        ``3.7 / n_null`` at ``level = 0.95``, not zero.
        """
        k = np.count_nonzero(self.null_peaks >= d)
        lo, hi = _binomial_interval(np.asarray([k]), self.n_null, level)[0]
        return float(lo), float(hi)

    def _quoted_rung(self) -> int:
        """The rung the summary describes: the first at or above the limit, else the last."""
        if np.isfinite(self.ell2_limit):
            return int(np.nonzero(self.ell2_grid >= self.ell2_limit - 1e-15)[0][0])
        return int(self.ell2_grid.size - 1)

    def summary(self) -> str:
        """One-paragraph statement of the result."""
        pct = 100.0 * self.confidence
        if np.isfinite(self.ell2_limit) and self.limit_is_bracketed:
            limit = (
                f"Any companion contributing more than {100.0 * self.ell2_limit:.2f}% of "
                f"the light would have been detected at {pct:.0f}% confidence"
            )
        elif np.isfinite(self.ell2_limit):
            # The faintest rung was already recovered at the requested confidence: the
            # ladder bounds the limit but does not measure it.
            limit = (
                f"The limit is at most {100.0 * self.ell2_limit:.2f}% of the light: the "
                f"faintest rung tested, and it was recovered {100.0 * self.completeness[0]:.0f}% "
                f"of the time, so the search is more sensitive than this ladder resolves. "
                f"Extend ell2_grid downward to measure the {pct:.0f}% crossing"
            )
        else:
            limit = (
                f"No rung of the injected ladder (up to "
                f"{100.0 * self.ell2_grid[-1]:.2f}% of the light) reached {pct:.0f}% "
                f"completeness, so the search sets no limit at this confidence"
            )
        if isinstance(self.k2_true, tuple):
            injected = (
                f"K_2 drawn uniformly from {self.k2_true[0]:.1f} to {self.k2_true[1]:.1f} km/s"
            )
        else:
            injected = f"K_2 = {self.k2_true:.1f} km/s"
        text = (
            f"{limit}, against a detection threshold D > {self.threshold:.1f} set at a "
            f"{100.0 * self.false_alarm:.2g}% false-alarm probability from "
            f"{self.n_null} companion-free trials (resolution floor "
            f"{100.0 * self.fap_floor:.2g}%). Companion injected at {injected}; K_1 "
            f"{'marginalized' if self.k1_marginalized else 'held fixed'}."
        )
        if self.signal_k2_peaks is not None and self.signal_k2_true is not None:
            i = self._quoted_rung()
            n = self.signal_peaks.shape[1]
            lo, hi = self.completeness_interval()[i]
            text += (
                f" At ell_2 = {100.0 * self.ell2_grid[i]:.2f}%, "
                f"{int(np.count_nonzero(self.detected[i]))} of {n} injected trials were "
                f"detected (95% interval {lo:.2f}-{hi:.2f}), and "
                f"{int(np.count_nonzero(self.localized[i]))} of them peaked within "
                f"{self.k2_tolerance:.1f} km/s of the injected K_2."
            )
        departures = _describe_draws(self.draws)
        if departures:
            text += f" The trials depart from the scan's assumptions: {departures}."
        return text


def _describe_draws(draws: Mapping | None) -> str:
    """The departures of the trials from the scan's assumptions, as one clause."""
    if not draws:
        return ""
    parts = []
    if draws.get("noise_scale") is not None:
        parts.append(f"noise {draws['noise_scale']:.3g} times the dataset's errors")
    if draws.get("noise_correlation") is not None:
        parts.append(f"an AR(1) noise coefficient of {draws['noise_correlation']:.3g}")
    if draws.get("k1_sigma"):
        parts.append(f"K_1 scattered by {draws['k1_sigma']:.3g} km/s")
    if draws.get("templates") == "posterior":
        parts.append("templates drawn from the posterior of the no-companion fit")
    if len(parts) > 1:
        return ", ".join(parts[:-1]) + " and " + parts[-1]
    return "".join(parts)


_DRAW_ARGUMENTS = ("draw_noise_scale", "draw_noise_correlation", "draw_templates")


def _stated_draws(
    dataset,
    noise_scale,
    noise_correlation,
    templates,
    *,
    templates_given: bool,
) -> tuple[float | None, float | None, str]:
    """Resolve ``"auto"`` in the three draw arguments against the dataset's statement.

    A dataset states the trials its data call for through ``calibration_draws``, a
    mapping of the draw argument names to values (:class:`albireo.gaia_dr4.GaiaDR4Dataset`).
    An argument other than ``"auto"`` is returned as given.
    """
    stated = dict(getattr(dataset, "calibration_draws", None) or {})
    unknown = sorted(set(stated) - set(_DRAW_ARGUMENTS))
    if unknown:
        raise ValueError(f"the dataset's calibration_draws names unknown arguments {unknown}")
    given = {
        "draw_noise_scale": noise_scale,
        "draw_noise_correlation": noise_correlation,
        "draw_templates": templates,
    }
    fallback = {"draw_noise_scale": None, "draw_noise_correlation": None, "draw_templates": "mean"}
    out = {}
    for name, value in given.items():
        if isinstance(value, str) and value == "auto":
            if name == "draw_templates" and templates_given:
                value = "mean"
            else:
                value = stated.get(name, fallback[name])
        elif isinstance(value, str) and name != "draw_templates":
            raise ValueError(f"{name} must be a number, None or 'auto'; got {value!r}")
        out[name] = value
    return out["draw_noise_scale"], out["draw_noise_correlation"], out["draw_templates"]


def _binomial_interval(k: np.ndarray, n: int, level: float) -> np.ndarray:
    """``(len(k), 2)``: two-sided Clopper-Pearson intervals of ``k`` successes in ``n``."""
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must lie in (0, 1); got {level}")
    from scipy.stats import beta

    k = np.asarray(k, dtype=np.float64)
    tail = 0.5 * (1.0 - level)
    lo = np.where(k > 0, beta.ppf(tail, np.maximum(k, 1.0), n - k + 1.0), 0.0)
    hi = np.where(k < n, beta.ppf(1.0 - tail, k + 1.0, np.maximum(n - k, 1.0)), 1.0)
    return np.stack([lo, hi], axis=-1)


def _threshold_at(null_peaks: np.ndarray, false_alarm: float) -> float:
    """The smallest ``D`` whose estimated false-alarm probability is at most ``false_alarm``.

    Defined through :meth:`DetectionLimit.false_alarm_probability` rather than as a
    sample quantile, so the two agree by construction: every reported detection has a
    false-alarm probability no larger than requested (``docs/math.md`` section 6.2).

    An interpolating quantile is anti-conservative. ``np.quantile(null, 0.95)`` falls
    between order statistics, so with 24 trials it can leave two of them above the
    threshold, an 8% empirical false-alarm rate reported as 5%. Here the threshold is the
    ``(c+1)``-th largest null peak with ``c = floor(fa (n+1)) - 1``, which bounds the
    strict exceedance count by ``c`` and hence gives ``FAP <= fa``. When ``fa`` is below
    the resolution floor ``1/(n+1)`` the rule reduces to exceeding every null trial.
    """
    c = max(0, int(np.floor(false_alarm * (null_peaks.size + 1))) - 1)
    ordered = np.sort(null_peaks)[::-1]
    return float(ordered[min(c, ordered.size - 1)])


def _check_peak_finite(peak: float, trial: str, seed: int) -> None:
    """Raise if the peak ``D`` of one trial is not finite, naming the trial and its seed.

    In descending order a nan sorts first, so a failed null trial would become the
    threshold. A failed injected trial would count as a non-detection and lower the
    completeness without notice. The seed is the one passed to
    :func:`albireo.simulate.resimulate`, so the failed trial can be drawn again alone.
    """
    if not np.isfinite(peak):
        raise ValueError(
            f"the {trial} (seed {seed}) returned a non-finite peak D: its scan failed, and a "
            "threshold or completeness from the other trials would not describe the search"
        )


def _data_not_finite(problem, d_stack) -> bool:
    """Whether the noise-free data drawn from ``d_stack`` are non-finite at a good pixel.

    The trial data of :func:`albireo.simulate.resimulate` are the response times this
    model plus noise, and :func:`albireo.forward.with_data` sets the masked pixels to
    zero, so only pixels with ``w > 0`` are tested. The model is the compiled one that
    :func:`albireo.simulate.resimulate` evaluates.
    """
    model = _model_applier()(problem, jnp.asarray(d_stack))
    for g, model_dev in zip(problem.groups, model, strict=True):
        data = np.asarray(g.r) * np.asarray(model_dev)
        if not np.all(np.isfinite(data[np.asarray(g.w) > 0.0])):
            return True
    return False


def _interpolate_limit(
    ell2: np.ndarray, completeness: np.ndarray, confidence: float
) -> tuple[float, bool]:
    """Smallest ``ell_2`` whose completeness reaches ``confidence``, linear between rungs.

    Takes the first upcrossing rather than the global one. Completeness is monotone in
    principle but is estimated from a finite number of trials, so a later dip below the
    line is noise and does not move the limit outward.

    Returns the limit and whether the ladder brackets it. It does not when the faintest
    rung is already complete: the search is then more sensitive than any rung tested,
    and the value is an upper bound on the limit, not a measurement. Reporting the first
    rung as a measured crossing would understate the sensitivity and be indistinguishable
    from a real crossing.
    """
    hits = np.nonzero(completeness >= confidence)[0]
    if hits.size == 0:
        return float("nan"), False
    i = int(hits[0])
    if i == 0:
        return float(ell2[0]), False
    c0, c1 = completeness[i - 1], completeness[i]
    if c1 <= c0:
        return float(ell2[i]), True
    frac = (confidence - c0) / (c1 - c0)
    return float(ell2[i - 1] + frac * (ell2[i] - ell2[i - 1])), True


def detection_limit(
    grid: LogGrid,
    dataset: Dataset,
    *,
    orbit: Mapping,
    k1: float,
    k2_true: float,
    k2_grid,
    light_fractions,
    lsf_sigma_v: Mapping[str, float],
    prior: SmoothnessPrior,
    v_rel_max_kms: float,
    ell2_grid,
    primary_template=None,
    companion_template=None,
    extra_templates=None,
    k1_sigma: float | None = None,
    k1_nodes: int = 7,
    n_null: int = 100,
    n_trials: int = 50,
    false_alarm: float = 0.01,
    confidence: float = 0.95,
    seed: int = 0,
    k2_tolerance: float | None = None,
    draw_k1_sigma: float | None = None,
    draw_noise_scale: float | str | None = "auto",
    draw_noise_correlation: float | str | None = "auto",
    draw_templates: str = "auto",
    telluric: bool = False,
    nebular: bool = False,
    nebular_v_kms: float = 0.0,
    response_coeffs=None,
    block_size: int | None = None,
    sweep_batch: int | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> DetectionLimit:
    """Calibrate the K2 scan by injection and recovery through the observed data's operators.

    Runs ``n_null`` companion-free trials to obtain the null distribution of the scan's
    peak ``D``, then ``n_trials`` trials at each rung of ``ell2_grid`` to obtain the
    completeness. Every trial is a full :func:`albireo.scan.k2_scan` over ``k2_grid``
    with the grid, prior and ``K_1`` treatment of the real analysis. A threshold
    calibrated for a different search does not apply to this one. The output is a
    completeness limit at a stated confidence (``docs/math.md`` section 6.2 and the
    module docstring).

    Parameters
    ----------
    grid, dataset, lsf_sigma_v, telluric, nebular, nebular_v_kms, response_coeffs,
    block_size, sweep_batch
        As in :func:`albireo.scan.k2_scan`.
    orbit, k1, k2_grid, light_fractions, prior, v_rel_max_kms, k1_sigma, k1_nodes
        As in :func:`albireo.scan.k2_scan`; they must match the real scan.
        ``light_fractions`` is the assumed pair the analysis scans with. The injected
        amplitude is set independently by ``ell2_grid``: the assumption is part of the
        analysis, and the limit refers to the true fraction.
    k2_true
        Semi-amplitude [km/s] at which the companion is injected, or a ``(low, high)``
        pair from which each injected trial draws its own uniformly. A value on
        ``k2_grid`` is recovered at a trial value equal to the truth, which a real
        companion is not; an interval that spans several grid steps calibrates the scan
        for companions between them. In an SB2 the
        components move in antiphase, so their relative velocity never drops below
        roughly ``K_1``, and the limit is nearly flat in ``K_2`` whenever ``K_1`` is
        large. Measured limits are 0.292 / 0.296 / 0.297% at ``K_2`` = 20 / 40 / 65 km/s
        with ``K_1`` = 55 km/s (``docs/benchmarks.md``). A real dependence is expected only
        when ``K_1`` is small enough that the pair is barely resolved at any phase. The
        limit should then be calibrated at several ``K_2`` and the worst quoted.
    ell2_grid
        Ladder of injected companion light fractions, ascending, in ``(0, 1)``. Each rung
        costs ``n_trials`` scans.
    primary_template
        Deviation spectrum injected for the primary, ``(grid.n,)``. Default: the
        no-companion fit to the observed data, which makes the calibration a parametric
        bootstrap of the real analysis.
    companion_template
        Deviation spectrum injected for the companion, ``(grid.n,)``. Default: the
        primary template, i.e. a companion with the primary's line pattern. The limit is
        conditional on this choice (see the module docstring), which should be quoted
        with it.
    extra_templates
        Deviation spectra injected for the non-stellar components, ``(n_extra, grid.n)``
        in the order telluric, nebular, for whichever are enabled. Default: their rows of
        the same no-companion fit, so the trials contain these components at their
        observed strength.

        An injected template may hold non-finite values only at pixels that the
        observations do not sample at the injected orbit, such as padding beyond the
        coverage of a synthetic library. Elsewhere zero, the continuum, stands for a
        pixel without a value.
    n_null, n_trials
        Number of companion-free trials, and of trials per rung. ``n_null`` sets the
        resolution floor on the false-alarm probability at ``1 / (n_null + 1)``: 100
        trials cannot substantiate a claim below about 1%.
    false_alarm
        False-alarm probability at which the detection threshold is placed (default
        0.01). The threshold is conservative by construction (:func:`_threshold_at`):
        the realized rate over the null trials is at most this value.
    confidence
        Completeness at which the reported limit is quoted (default 0.95).
    seed
        Base seed. Every trial receives its own derived seed, so the calibration is
        reproducible and no two trials share a noise draw. The ``K_1``, ``K_2`` and
        template draws of a trial come from streams of its own seed separate from the
        noise, so that switching one of them on leaves the others unchanged.
    k2_tolerance
        Largest difference [km/s] between the trial ``K_2`` at an injected trial's peak
        and the injected ``K_2`` for which the trial counts as localized
        (:attr:`DetectionLimit.localization`). It should be fixed before the
        calibration is run. Default: the larger of the largest step of ``k2_grid`` and
        the largest LSF width in ``lsf_sigma_v``, a ``K_2`` error that moves the
        companion's lines at their largest separation by about one LSF width.
    draw_k1_sigma
        Standard deviation [km/s] of the injected primary's ``K_1`` about ``k1``, drawn
        per trial, in the companion-free trials as well. The scan keeps ``k1`` (or its
        quadrature, with ``k1_sigma``). Default: ``K_1`` is injected at ``k1``.
    draw_noise_scale, draw_noise_correlation
        Standard deviation of the drawn noise relative to the dataset's errors, and its
        lag-one AR(1) coefficient (:func:`albireo.forward.with_jitter`,
        :func:`albireo.forward.with_ar1`). The scan keeps the noise model of the dataset
        as given. ``None`` draws the noise the scan assumes. ``"auto"`` (default) takes
        the value that the dataset states for its own noise, and is ``None`` for a
        dataset that states none (see below).
    draw_templates
        ``"mean"`` injects the primary's (and the telluric and nebular) spectra as the
        posterior mean of the no-companion fit, or as given. ``"posterior"`` injects a
        new draw from that fit's conditional posterior in each trial
        (:func:`albireo.likelihood.draw_spectra`). It cannot be combined with
        ``primary_template`` or ``extra_templates``. The companion's template is not
        drawn. ``"auto"`` (default) takes the dataset's statement, and is ``"mean"`` for
        a dataset that states none or when ``primary_template`` or ``extra_templates``
        is given.

        A dataset states the trials its data call for through a
        ``calibration_draws`` mapping of these three argument names to values. The one
        reader that sets it is :meth:`albireo.gaia_dr4.GaiaDR4Source.dataset`
        (:class:`albireo.gaia_dr4.GaiaDR4Dataset`): the noise measured on Gaia DR4 RVS
        spectra, relative to the errors the dataset holds, and posterior templates,
        the combination that gave a null of the right size on SB1 control sources
        (``docs/benchmarks.md``). On any other dataset the defaults draw the trials the
        scan assumes. Pass ``None``, ``None`` and ``"mean"`` for those trials on a Gaia
        DR4 dataset.
    progress
        Optional ``callback(done, total)``, called after each trial. A full calibration
        is thousands of linear solves with no other feedback.

    Returns
    -------
    DetectionLimit

    Raises
    ------
    ValueError
        If an argument is malformed, or an injected template is non-finite at a pixel the
        observations sample. Also if the scan of a trial returns a non-finite peak ``D``.
        That trial stops the calibration when it occurs, and the message names it and its
        seed. A failed trial is not counted, neither as a null peak nor as a
        non-detection.

    Examples
    --------
    >>> lim = detection_limit(grid, ds, ell2_grid=np.linspace(0.01, 0.1, 5), ...)  # doctest: +SKIP
    >>> print(lim.summary())  # doctest: +SKIP
    """
    ell = np.asarray(light_fractions, dtype=np.float64)
    if ell.shape[0] != 2:
        raise ValueError("light_fractions must have two components (primary, companion)")
    ell2_grid = np.atleast_1d(np.asarray(ell2_grid, dtype=np.float64))
    if np.any(ell2_grid <= 0.0) or np.any(ell2_grid >= 1.0):
        raise ValueError("ell2_grid entries must lie strictly between 0 and 1")
    if np.any(np.diff(ell2_grid) <= 0.0):
        raise ValueError("ell2_grid must be strictly ascending")
    if not 0.0 < false_alarm < 1.0:
        raise ValueError(f"false_alarm must lie in (0, 1); got {false_alarm}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must lie in (0, 1); got {confidence}")
    if n_null < 1 or n_trials < 1:
        raise ValueError("n_null and n_trials must be at least 1")
    k2_range = np.atleast_1d(np.asarray(k2_true, dtype=np.float64))
    if k2_range.shape not in ((1,), (2,)) or not np.all(np.isfinite(k2_range)):
        raise ValueError("k2_true must be a finite semi-amplitude or a (low, high) pair")
    if k2_range.size == 2 and not k2_range[0] < k2_range[1]:
        raise ValueError(f"k2_true=(low, high) needs low < high; got {tuple(k2_range)}")
    draw_noise_scale, draw_noise_correlation, draw_templates = _stated_draws(
        dataset,
        draw_noise_scale,
        draw_noise_correlation,
        draw_templates,
        templates_given=primary_template is not None or extra_templates is not None,
    )
    if draw_templates not in ("mean", "posterior"):
        raise ValueError(
            f"draw_templates must be 'auto', 'mean' or 'posterior'; got {draw_templates!r}"
        )
    if draw_templates == "posterior" and (
        primary_template is not None or extra_templates is not None
    ):
        raise ValueError(
            "draw_templates='posterior' draws the primary's spectrum (and the telluric and "
            "nebular ones) from the no-companion fit, so primary_template and "
            "extra_templates cannot be given with it"
        )
    if draw_k1_sigma is not None and not (np.isfinite(draw_k1_sigma) and draw_k1_sigma >= 0.0):
        raise ValueError(f"draw_k1_sigma must be finite and non-negative; got {draw_k1_sigma}")
    if draw_noise_scale is not None and not (
        np.isfinite(draw_noise_scale) and draw_noise_scale > 0.0
    ):
        raise ValueError(f"draw_noise_scale must be positive; got {draw_noise_scale}")
    if draw_noise_correlation is not None and not -1.0 < draw_noise_correlation < 1.0:
        raise ValueError(
            f"draw_noise_correlation must lie in (-1, 1); got {draw_noise_correlation}"
        )

    orbit, k2_grid = _check_search(orbit, k2_grid)
    if k2_tolerance is None:
        steps = np.diff(np.sort(k2_grid))
        widths = [float(np.max(np.asarray(v, dtype=np.float64))) for v in lsf_sigma_v.values()]
        k2_tolerance = max([*widths, float(steps.max()) if steps.size else 0.0])
    elif not (np.isfinite(k2_tolerance) and k2_tolerance > 0.0):
        raise ValueError(f"k2_tolerance must be positive; got {k2_tolerance}")
    k1_grid, k1_log_w = _k1_quadrature(k1, k1_sigma, k1_nodes)

    common = {
        "lsf_sigma_v": lsf_sigma_v,
        "v_rel_max_kms": v_rel_max_kms,
        "response_coeffs": response_coeffs,
        "telluric": telluric,
        "nebular": nebular,
        "nebular_v_kms": nebular_v_kms,
        "block_size": block_size,
    }
    extra = [name for name, on in (("telluric", telluric), ("nebular", nebular)) if on]
    n_expected = 2 + len(extra)
    if prior.n_components != n_expected:
        raise ValueError(
            f"prior must have {n_expected} components (primary, companion"
            + "".join(f", {name}" for name in extra)
            + f"); got {prior.n_components}"
        )
    model = MarginalOrbitModel(grid, dataset, light_fractions=ell, prior=prior, **common)
    null_idx = np.asarray([0, *range(2, n_expected)])
    null_prior = SmoothnessPrior(
        prior.tau[null_idx],
        prior.eta[null_idx],
        None if prior.tau_profile is None else prior.tau_profile[null_idx],
        None if prior.eta_profile is None else prior.eta_profile[null_idx],
        half_bandwidth=prior.half_bandwidth,
    )
    null_model = MarginalOrbitModel(
        grid,
        dataset,
        light_fractions=np.ones((1,)) if ell.ndim == 1 else np.ones((1, ell.shape[1])),
        prior=null_prior,
        **common,
    )

    # Everything injected other than the companion comes from the no-companion fit to
    # the observed data, so the trials are a parametric bootstrap of the analysis. A
    # telluric or nebular component, if the scan models one, is present in the trials
    # at its observed strength. Injecting zero for those would calibrate against data
    # with less contamination than observed and understate the false-alarm rate, because
    # the scan attributes an unmodelled static residual to a companion.
    n_extra = model.problem.n_components - 2
    fit = None
    if primary_template is None or (n_extra and extra_templates is None):
        fit = null_model.marginal({**orbit, "k": jnp.asarray([k1])})
    # The posterior draws share one factorization of the fit's posterior precision.
    posterior = fit if draw_templates == "posterior" else None
    chol = None if posterior is None else posterior.chol
    if primary_template is None:
        primary_template = np.asarray(fit.d_hat[0])  # type: ignore[union-attr]
    primary_template = np.asarray(primary_template, dtype=np.float64)
    if primary_template.shape != (grid.n,):
        raise ValueError(f"primary_template must have shape ({grid.n},)")
    if companion_template is None:
        companion_template = primary_template
    companion_template = np.asarray(companion_template, dtype=np.float64)
    if companion_template.shape != (grid.n,):
        raise ValueError(f"companion_template must have shape ({grid.n},)")
    if n_extra:
        if extra_templates is None:
            extras = np.asarray(fit.d_hat[1:])  # type: ignore[union-attr]
        else:
            extras = np.atleast_2d(np.asarray(extra_templates, dtype=np.float64))
        if extras.shape != (n_extra, grid.n):
            raise ValueError(
                f"extra_templates must have shape ({n_extra}, {grid.n}); one row per "
                f"non-stellar component, in the order " + ", ".join(extra) + f"; got {extras.shape}"
            )
    else:
        extras = np.zeros((0, grid.n))

    # Injection problem: the two-component model at the true orbit. Only its light
    # fractions change between rungs; the companion's amplitude is the ladder variable.
    d_inject = np.concatenate([primary_template[None], companion_template[None], extras], axis=0)
    inject_at = model.problem_at({**orbit, "k": jnp.asarray([k1, float(k2_range[0])])})

    # A non-finite template pixel that the observations sample makes the data, and the peak,
    # of every trial non-finite, the companion-free ones included (zero light times nan).
    # One outside the sampled range, such as nan padding beyond a library's coverage, never
    # reaches the data and is accepted. Each template with a non-finite value is drawn
    # alone, at positive light fractions and at the injected orbit, where every trial
    # draws it; with an interval of K2, at both of its ends, between which the sampled
    # pixels of the companion lie.
    names = ["primary_template", "companion_template"]
    names += [f"extra_templates[{j}] ({name})" for j, name in enumerate(extra)]
    probes: list = []
    for row, name in enumerate(names):
        n_bad = int(d_inject[row].size - np.count_nonzero(np.isfinite(d_inject[row])))
        if n_bad == 0:
            continue
        if not probes:
            ends = [inject_at]
            if k2_range.size == 2:
                ends.append(model.problem_at({**orbit, "k": jnp.asarray([k1, k2_range[1]])}))
            probes = [with_light_fractions(end, jnp.asarray([0.5, 0.5])) for end in ends]
        alone = np.zeros_like(d_inject)
        alone[row] = d_inject[row]
        if any(_data_not_finite(probe, alone) for probe in probes):
            raise ValueError(
                f"{name} has {n_bad} non-finite values, and the observations sample at least "
                "one of them at the injected orbit. A deviation spectrum is zero at the "
                "continuum, so a pixel without a value should be set to zero"
            )

    total = n_null + n_trials * ell2_grid.size
    done = 0

    varies = bool(draw_k1_sigma) or k2_range.size == 2
    draws = {
        "k1_sigma": draw_k1_sigma,
        "noise_scale": draw_noise_scale,
        "noise_correlation": draw_noise_correlation,
        "templates": draw_templates,
    }

    def trial_problem(ell2: float, trial_seed: int):
        """The problem one trial is drawn from, and its injected K2."""
        # Both numbers are drawn whether or not they are used, from a stream of the trial
        # seed that the noise does not use, so that each is the same with or without the
        # other and the default trials are those of the self-consistent calibration.
        stream = np.random.default_rng([trial_seed, 1])
        z1, u = float(stream.standard_normal()), float(stream.uniform())
        k1_t = float(k1) + (float(draw_k1_sigma) * z1 if draw_k1_sigma else 0.0)
        k2_t = float(k2_range[0] + u * (k2_range[-1] - k2_range[0]))
        base = inject_at
        if varies:
            base = model.problem_at({**orbit, "k": jnp.asarray([k1_t, k2_t])})
        # Stellar columns only; with_light_fractions leaves the telluric and nebular
        # columns unchanged (fraction 1, amplitude 1).
        problem = with_light_fractions(base, jnp.asarray([1.0 - ell2, ell2]))
        if draw_noise_scale is not None:
            problem = with_jitter(problem, float(draw_noise_scale))
        if draw_noise_correlation is not None:
            problem = with_ar1(problem, float(draw_noise_correlation))
        return problem, k2_t

    def trial_templates(trial_seed: int) -> np.ndarray:
        """The spectra one trial injects."""
        if posterior is None or chol is None:
            return d_inject
        z = jax.random.normal(jax.random.PRNGKey(trial_seed), (chol.num_blocks * chol.block_size,))
        n_comp, n_pix = posterior.n_components, posterior.n_pixels
        draw = _unpack(sample_standard(chol, z)[: n_comp * n_pix], n_comp, n_pix)
        draw = np.asarray(draw + posterior.d_hat)
        return np.concatenate([draw[:1], d_inject[1:2], draw[1:]], axis=0)

    def run(ell2: float, trial_seed: int) -> tuple[float, float, float]:
        """One trial: inject at ell2, redraw the noise, scan.

        Returns the peak D, the trial K2 at the peak and the injected K2.
        """
        problem, k2_t = trial_problem(ell2, trial_seed)
        drawn = resimulate(problem, trial_templates(trial_seed), seed=trial_seed)
        z = [g.z for g in drawn.groups]
        ll_grid, ll_null_grid = _scan_grids(
            model,
            null_model,
            orbit,
            k1_grid,
            k2_grid,
            sweep_batch=sweep_batch,
            problem=with_data(model.problem, z),
            null_problem=with_data(null_model.problem, z),
        )
        ll = _logsumexp(k1_log_w[:, None] + ll_grid, axis=0)
        ll_null = float(_logsumexp(k1_log_w + ll_null_grid, axis=0))
        detection = 2.0 * (ll - ll_null)
        if not np.all(np.isfinite(detection)):
            return float("nan"), float("nan"), k2_t
        i = int(np.argmax(detection))
        return float(detection[i]), float(k2_grid[i]), k2_t

    # One row of seeds for the null trials and one per rung, in the order of the ladder,
    # each max(n_null, n_trials) wide and drawn in row order from one stream. A rung
    # appended above the ladder leaves every other row unchanged while that width is
    # unchanged. Inserting a rung moves the rows of the rungs above it. A change of the
    # width moves the rows of every rung, and the null row keeps only its leading seeds.
    rng = np.random.default_rng(seed)
    seeds = rng.integers(0, 2**31 - 1, size=(ell2_grid.size + 1, max(n_null, n_trials)))

    # A trial whose scan fails stops the calibration at once (_check_peak_finite).
    null_peaks = np.empty(n_null)
    null_k2_peaks = np.empty(n_null)
    for t in range(n_null):
        null_peaks[t], null_k2_peaks[t], _ = run(0.0, int(seeds[0, t]))
        _check_peak_finite(
            null_peaks[t], f"companion-free trial {t + 1} of {n_null}", int(seeds[0, t])
        )
        done += 1
        if progress is not None:
            progress(done, total)

    signal_peaks = np.empty((ell2_grid.size, n_trials))
    signal_k2_peaks = np.empty((ell2_grid.size, n_trials))
    signal_k2_true = np.empty((ell2_grid.size, n_trials))
    for i, ell2 in enumerate(ell2_grid):
        for t in range(n_trials):
            signal_peaks[i, t], signal_k2_peaks[i, t], signal_k2_true[i, t] = run(
                float(ell2), int(seeds[i + 1, t])
            )
            _check_peak_finite(
                signal_peaks[i, t],
                f"injected trial {t + 1} of {n_trials} at ell2 = {ell2:.6g}",
                int(seeds[i + 1, t]),
            )
            done += 1
            if progress is not None:
                progress(done, total)

    threshold = _threshold_at(null_peaks, float(false_alarm))
    completeness = np.mean(signal_peaks > threshold, axis=1)
    ell2_limit, bracketed = _interpolate_limit(ell2_grid, completeness, float(confidence))
    return DetectionLimit(
        ell2_grid=ell2_grid,
        null_peaks=null_peaks,
        signal_peaks=signal_peaks,
        threshold=threshold,
        false_alarm=float(false_alarm),
        fap_floor=1.0 / (n_null + 1),
        completeness=completeness,
        confidence=float(confidence),
        ell2_limit=ell2_limit,
        k2_true=float(k2_range[0])
        if k2_range.size == 1
        else (
            float(k2_range[0]),
            float(k2_range[1]),
        ),
        k2_grid=k2_grid,
        k1_marginalized=k1_sigma is not None and k1_sigma > 0.0,
        limit_is_bracketed=bracketed,
        null_k2_peaks=null_k2_peaks,
        signal_k2_peaks=signal_k2_peaks,
        signal_k2_true=signal_k2_true,
        k2_tolerance=float(k2_tolerance),
        draws=draws,
    )
