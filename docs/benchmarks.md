# Benchmarks & validation record

This page records correctness and performance results at each milestone. The numbers are
from the referenced tests, which reproduce them deterministically (fixed seeds). No claim
is made here without a test.

## The machine

Every table in this file was measured on one computer: an AMD Ryzen 9 9950X3D desktop,
16 cores / 32 threads, 32 GB, Windows 11 Pro build 26200, CPU only, float64. Tables
written before the D50 re-run label it a "Windows 11 laptop". It is the same machine.

Two statements in later sections assumed two machines and are incorrect:

* The 1.46× "residual clean-machine gap" between shift-and-add's recorded 0.018 s and the
  0.0263 s measured under the D50 protocol is not a hardware difference. Its cause cannot
  be determined. The earlier number's software stack, warmup and amount of heap
  contamination were not recorded, and contamination slows a run, so it does not explain
  a time below the uncontaminated one. The 0.018 s measurement is unreproduced.
* There was no hardware change behind "fd3 moved 12% across the hardware change". D50
  attributed part of that difference to OpenBLAS oversubscription. The remainder is
  unexplained.

The accuracy record does not depend on this. Those results are deterministic and were
reproduced exactly in the re-run, so accuracy is the durable comparison here and the
timings are not.

## The fixed-orbit linear solver (2026-08-11)

Machine: the desktop above, CPU only, float64, un-jitted (JAX 0.11). This is a correctness
milestone. Performance work (jit, custom band assembly, GPU batching) comes later.

### Exactness

| Check | Result | Test |
|---|---|---|
| marginal log-likelihood vs. dense brute-force marginalization (mixed instruments, masks, response) | rtol 1e-10 | `test_marginal_matches_dense_brute_force` |
| posterior mean & pointwise variance vs. dense | rtol 1e-7 | same |
| block-tridiagonal Cholesky / logdet / solves / Takahashi selected inverse vs. LAPACK dense | rtol 1e-10 | `test_solver.py` |
| comb-probe assembly reproduces the matrix-free operator | exact (validated per run) | `test_probe_assembly_is_exact`, `validate=True` |
| arbitrary values at masked pixels change nothing | rtol 1e-12 | `test_masked_pixel_values_do_not_affect_anything` |

### Closed-loop recovery (the acceptance test)

The simulated SB2 has SNR 100, 30 epochs (4 in partial eclipse), K = (45, 70) km/s,
e = 0.2, Gaussian LSF 4 km/s, model grid dv = 2.5 km/s (n = 2114 px) and 5% chip gaps +
cosmic-ray hits. It is solved at the injected nonlinear parameters
(`test_closed_loop_recovery_snr100_30_epochs`):

| Metric | Component 1 | Component 2 | Criterion |
|---|---|---|---|
| line-region RMS error | 0.52% | 0.73% | < 1% ✓ |
| whitened data residual variance | 0.975 (pooled) | | ~1 ✓ |
| posterior-draw std vs. Takahashi std (median ratio) | ~1.0 | | consistency ✓ |

One full marginal-likelihood evaluation (assembly + factorization + solve + logdet) at
this scale took 1.6 s of wall time (CPU, un-jitted, probe assembly = 141 operator
applications). The design-target scale (2×10⁵ px, 50 epochs) on GPU is the scale
criterion below.

### Nullspace / degeneracy analysis (empirical)

The low-frequency separation theory of [math.md §5.1](math.md) is verified
numerically. The posterior variance of the per-mode difference direction matches
`1 / (w l² (J − |g(k)|) + prior(k))` with `g(k) = Σ_j e^{ik ΔΔ_j}` within a factor of
~1.5 over a decade of spatial frequency, with the predicted ~5× variance inflation
toward low k (`test_low_frequency_degeneracy_matches_theory`, Hann-windowed modes).

The closed-loop test shows two properties, both covered by tests and documentation:

1. **The k = 0 additive indeterminacy.** The mean absorption depression differs between
   the components. With constant light ratios the data constrain only the light-weighted
   sum, and the unobservable difference (the `ℓ₁Δd₁ + ℓ₂Δd₂ = 0` direction) is set by
   the prior. This gives a ~1.5–2% systematic offset between components in this
   configuration, for any method. Four eclipse epochs (per-epoch light fractions) make
   the difference observable and remove the offset, demonstrating the degeneracy
   breaking of math.md §5.2 end to end.
2. **Sub-LSF scales are unrecoverable.** With a weak smoothness prior the posterior
   std is dominated by a flat ~5–7% contribution from deconvolution modes below the
   instrument resolution. The prior curvature scale must encode the true spectral
   smoothness (set manually here; ML-II is introduced with joint inference, below). This
   contribution is included in the reported variance.

## Joint NUTS inference (2026-08-11)

Machine: the same desktop, CPU only, float64. The whole θ → velocities → shifts → probed
marginal likelihood path (math.md §7.1) is now jit-compiled, with reverse-mode gradients
through the comb probing and the scan-based block Cholesky.

### θ-path exactness and gradients

| Check | Result | Test |
|---|---|---|
| jitted `MarginalOrbitModel.log_likelihood(θ)` vs. the fixed-orbit `build_problem` route (different but sufficient bandwidths) | rtol 1e-12 | `test_model_loglike_matches_m2_path` |
| `orbit_velocities(θ)` vs. the simulator's Kepler conventions | atol 1e-10 | `test_orbit_velocities_match_simulator` |
| ∂ log p/∂θ (K, t_conj, √e cos ω, log τ) vs. central finite differences | rtol 1e-4 (measured ~1e-7) | `test_gradient_matches_finite_differences` |
| bandwidth guard: epoch-realized shift excess ⇒ non-finite log-density | pass | `test_bandwidth_guard_rejects_out_of_bound_orbits` |
| chi-square sign guard (D63): a negative quadratic form ⇒ log-likelihood −∞ with a zero gradient; a healthy value and its gradient bit-identical | pass | `test_negative_chi_square_is_rejected_with_a_finite_gradient`, `test_sign_guard_leaves_a_healthy_evaluation_and_its_gradient_untouched` |
| smoothness bound (D63): log τ − log η above 30 ⇒ non-finite log-density | pass | `test_smoothness_bound_rejects_extreme_stiffness_ratios` |

At n = 1191 px × 2 components, 14 epochs and half-bandwidth bound 45 (probe stride 187),
the jitted marginal evaluation took 53 ms and value+gradient 222 ms, against 1.6 s
un-jitted at the larger fixed-orbit configuration. Jit alone gains about an order of
magnitude on CPU.

### The MAP → Laplace → NUTS pipeline

On the acceptance-test problem (below), NUTS with numpyro's default warmup (unit-scale
initial mass matrix) spends its early transitions at the tree-depth cap (2⁸ leapfrogs ×
~30 ms each), because the posterior scales span ~5 orders of magnitude (σ_P ~ 9×10⁻⁴ d
vs. σ_K ~ 0.06 km/s). It was still in warmup after >35 min. The shipped pipeline instead
runs three stages:

1. **MAP + ML-II** (L-BFGS on numpyro's unconstrained potential, hyperparameters
   included): 40 s, K's to 0.3% before any sampling.
2. **Laplace inverse mass matrix** at the MAP (6-dim dense Hessian, eigenvalue-floored):
   23 s.
3. **NUTS with mass adaptation off** (the supplied matrix would otherwise be
   overwritten by a poor few-sample estimate in the first adaptation window):
   150 warmup + 250 samples in 102 s, 0 divergences, mean 6.5 leapfrogs per
   transition.

The total is ~3 min for a converged orbital posterior on one desktop CPU.

### Closed-loop NUTS acceptance test

The simulated SB2 has SNR 130, 12 epochs, K = (30, 22) km/s, e = 0.2, ω = 0.7, LSF
7 km/s, grid dv = 5.5 km/s (n = 490 px), a topocentric frame with |v_bary| ≤ 25 km/s, and
gaps + cosmic-ray hits. The priors are a photometric-quality Normal on P and T_conj,
Uniform(−1, 1)² on the √e-pair (disk-constrained) and Uniform on the K's spanning ±50%.
Hyperparameters are set by ML-II (`test_nuts_gate_k_within_one_percent`):

| Parameter | Posterior mean − injected value | Posterior sd | Criterion |
|---|---|---|---|
| K₁ | −0.100 km/s (**0.33%**) | 0.058 km/s | < 1% ✓ |
| K₂ | +0.042 km/s (**0.19%**) | 0.091 km/s | < 1% ✓ |
| P | −7.1×10⁻⁵ d | 9.0×10⁻⁴ d | injected value in 95% CI ✓ |
| t_conj | +0.0021 d | 0.0023 d | ✓ |
| e | −0.0017 | 0.0011 | ✓ |
| ω | −0.0009 | 0.0072 | ✓ |

There were 0 divergences, and every injected value is inside its central 95% interval.
ML-II selected τ ≈ (330, 390) and η ≈ (0.5, 2.4), a weaker continuum anchor than the
manually set fixed-orbit value. This is expected, because without eclipse epochs the
k = 0 anchor is prior-dominated (see below).

### Posterior spectra under θ uncertainty

`posterior_spectra` mixes conditional Gaussian draws over posterior θ samples. In the
acceptance-test configuration (constant light fractions, no eclipse epochs) the
light-weighted observable combination ℓ₁d₁ + ℓ₂d₂ is recovered to < 2% RMS in line
cores, while the individual components show the expected scatter along the unobservable
k = 0 direction. This is the additive indeterminacy of the fixed-orbit section, larger
here because ML-II does not impose a tight continuum anchor that the data do not
constrain. The test asserts both properties (`test_posterior_spectra_from_samples`).

### Injection–coverage study

`scripts/m3_coverage.py` (fixed seed, reproducible) runs 24 injections with parameters
drawn from the sampling priors (disk + bandwidth-guard truncation replicated exactly).
Each has an independent random line list, so the spectral prior is misspecified by
construction and (τ, η) are refit by ML-II each time. Each is sampled with NUTS 150+250
through the MAP → Laplace → NUTS pipeline. The study took 101 min on the desktop CPU
(~4.2 min/injection).

| Site | cov68 | cov90 | mean \|z\| | rank-KS |
|---|---|---|---|---|
| period | 0.62 | 0.92 | 0.89 | 0.182 |
| t_conj | 0.62 | 0.96 | 0.82 | 0.151 |
| √e cos ω | 0.54 | 0.92 | 0.98 | 0.187 |
| √e sin ω | 0.75 | 0.92 | 0.87 | 0.166 |
| K₁ | 0.58 | 0.92 | 0.84 | 0.168 |
| K₂ | 0.67 | 0.96 | 0.82 | 0.109 |

Binomial 1σ at n = 24 is ±0.095 (cov68) and ±0.06 (cov90), N(0,1) gives mean |z| = 0.80,
and the KS critical value (α = 0.05) is 0.278. Every site is consistent with a calibrated
posterior: central-interval coverage is within 1.5σ of nominal (slightly over-covered at
90%), |z| is never above 2.05 across 144 site-checks, and the truth-rank distributions
are consistent with uniform. The underestimate of uncertainty from the empirical-Bayes
plug-in, the known cost of fixing hyperparameters at ML-II (math.md §7.3), is not
detectable at this sample size. (It was measured directly on 2026-10-20,
[below](#the-plug-in-of-the-regularization-weights-measured-2026-10-20).)

For point recovery across the prior, the median worst-of-(K₁, K₂) error is 0.74% and the
maximum 5.0%. The tail cases are draws with wide posteriors (K₂ ≈ 5–7 km/s at e ≈ 0.8,
where 5% is ~1.5 posterior sd), not misestimates. Divergences were 24 of 6000 post-warmup
transitions (0.4%), concentrated in the 3 injections with parameters against the hard
constraint boundaries (e = 0.75–0.95 at K₁+K₂ ≈ 70–76 km/s, the e_max and bandwidth-guard
boundaries), where reflecting trajectories are expected to diverge. Interior-of-prior
injections show none. The Laplace mass matrix remains adequate across the whole prior:
median 6.6 leapfrogs per transition, maximum 36. The strict MAP `converged` flag
(grad-norm < 10⁻²) was set in only 5/24. The tolerance is conservative, and MAP point
quality (K's to <1% typical) is unaffected.

### The plug-in of the regularization weights, measured (2026-10-20)

`Fit.sample` holds the curvature and continuum weights of each component at their ML-II
values, so the orbital intervals do not include the uncertainty of the weights. The
omission was measured on the packaged example with the quickstart declaration, at the best
fit of `dis.fit()`, which is joint over the orbit and the four weights. The Hessian of the
potential there was taken with the weights held, as for the mass matrix of `Fit.sample`, and
with the weights free under their hyperpriors. The orbital block of the free covariance is
the Laplace approximation marginalized over the weights, and the held covariance is the
plug-in. The held covariance equals the conditional of the free one to 9 × 10⁻¹⁴. The
harness is `scripts/plug_in_bench.py`. Its Hessians were evaluated operation by operation.
Since 2026-10-21 `laplace_check` evaluates them in one compiled program, so a rerun can
give another value at the level of rounding for this agreement; the ratios of the table
are not expected to change at the printed precision. The script was not rerun.

| sampled coordinate | free / held standard deviation | largest correlation with a weight |
|---|---|---|
| K₁ | 1.00007 | 0.010 |
| K₂ | 1.00001 | 0.004 |
| P | 1.00003 | 0.006 |
| √e cos ω | 1.00005 | 0.009 |
| √e sin ω | 1.00001 | 0.004 |
| T_conj | 1.00011 | 0.011 |

The ratios are taken in numpyro's unconstrained coordinates, which transform each site entry
by entry, so to first order they are the ratios for the parameters. The weights are
determined to standard deviations of 0.12 and 0.13 in ln τ and 0.18 and 0.23 in ln η, but no
orbital coordinate correlates with a weight by more than 0.011, so freeing them widens no
orbital standard deviation by more than 0.011 per cent. The coverage study above could not
have detected an effect of this size.

For the spectra, the four weights were drawn 64 times from their Laplace covariance at the
best orbit, and the spectra were solved at each draw. Inside the data range, the band
marginalized over the weights (the square root of the mean conditional variance plus the
variance of the conditional means) is wider than the band at the ML-II weights by a median of
5.5 per cent for the primary and 9.1 per cent for the secondary, by about the same in line
cores and in the continuum, and by at most 7.0 and 10.1 per cent. Almost all of the
difference is a constant offset of each component, in opposite directions: over the draws the
constant moves by 0.0055 and 0.0089 rms, a slope by 0.0002 and 0.0003, and the rest by
0.0006, against bands of 0.017 and 0.020. The light-weighted sum ℓ₁d₁ + ℓ₂d₂ moves by
0.0004. Without the constant and the slope, the band changes by less than 1 per cent. The
constant is the k = 0 mode of each component, which constant-light data do not determine and
the continuum weight η sets ([above](#nullspace-degeneracy-analysis-empirical)), so on this
example the plug-in narrows the bands only along that mode.

This is one simulated example, at S/N 80, with the posterior of the weights approximated as
a Gaussian in ln τ and ln η rather than sampled. Where the data constrain the weights less,
the widening can be larger: on spectra whose continuum normalization differs between
epochs, ML-II can lower η by orders of magnitude (`Smoothness(eta_min=...)`). `Fit.sample`
therefore computes the free Hessian at every best fit; on this example it took 18 s of the
1,002 s of `fit.sample()` in the same run, with other jobs running on the machine.
`Posterior.summary` states the largest widening
and its parameter, and `Posterior.plug_in_widening` holds the ratio for every sampled
coordinate.

## Realism: tellurics, SB3, per-epoch light, LSF widths, K₂ scan (2026-08-11)

Machine: the same desktop, CPU only, float64, jitted θ-path throughout. Every
number below is asserted (usually with margin) by a deterministic closed-loop test.

### θ-path exactness (new sites)

| Check | Result | Test |
|---|---|---|
| `with_light_fractions` vs. fresh `build_problem` (± telluric, constant & per-epoch) | rtol 1e-14 | `test_forward.py`, `test_realism.py` |
| `with_lsf` vs. fresh build at matched kernel radius | identical kernels; loglike rtol 1e-12 | same |
| `with_lsf` at narrower width vs. fresh (smaller-radius) build | truncation-tail level (~1e-5) | `test_with_lsf_narrower_width_agrees_to_truncation` |
| SB3 `orbit_velocities` vs. manually composed nested Keplerians | atol 1e-12 | `test_sb3_velocities_match_hand_composed` |
| ∂ log p / ∂(light, lsf_sigma) vs. finite differences | rtol 1e-4 | `test_gradients_light_lsf_match_finite_differences` |
| LSF-bound / outer-disk guards reject | non-finite log-density | `test_guards_reject_wide_lsf_and_outer_disk` |

### Closed-loop tests (one acceptance test per feature)

All are at the scale of the joint-NUTS acceptance test (n = 490 px, 10–14 epochs,
SNR 110–150, topocentric, gaps + cosmic-ray hits), with MAP/ML-II point recovery:

| Feature | Recovery | Wall time |
|---|---|---|
| **Tellurics** (3rd component, topocentric) | K₁ 0.07%, K₂ 0.41%; telluric spectrum RMS 0.047, corr 0.989 (135 core px) | 57 s |
| **SB3** (hierarchical, 14 epochs over 2.2 P_out) | K₁ 0.10%, K₂ −0.08%, K_AB 0.39%, K_C 0.50%; e_in ±0.004, e_out ±0.008, P_out rel 9e-5; observable combination RMS 0.007 | 76 s |
| **Per-epoch light** (12 epochs, 3 in partial eclipse, ℓ inferred with flat Dirichlet) | ℓ₁ per-epoch rms 0.0028 (eclipse epochs ±0.004); K's −0.77% / −0.14%; **each component individually recovered** (core RMS 0.010 / 0.012) | 48 s |
| **LSF widths** (2 instruments, reference pinned) | σ_B −0.67% (asserted <3%); K's <0.2% | 36 s |
| **K₂ scan** (ℓ₂ = 0.1 companion, 15-point grid) | peak exactly at injected K₂ = 38; contrast > 4000 in D over the scan edges; companion line pattern corr 0.977, offset-removed RMS 0.05 | ~3 s/scan |

In the per-epoch-light row, the k = 0 additive indeterminacy that limited constant-light
component recovery to the ~0.1 level is removed by eclipse epochs whose light fractions
are inferred rather than supplied. The component spectra are recovered individually at
the 0.01 level, with ℓ(t) to 0.003.

### Negative results

1. **Absolute LSF widths are unidentifiable in a template-free model.** ML-II with
   both instruments free inflates σ by +35% / +13% (a trade-off with intrinsic line
   widths; K's unaffected at <0.2%). With one reference instrument fixed, the other
   width is recovered to <1%. The policy is to fix one instrument, the same
   declared-anchor convention as the light ratio.
2. **The K₂-scan null is negative.** On a companion-free dataset, D(K₂) ∈ [−544, −465]
   over the whole grid, because the marginal likelihood's Occam term penalizes the extra
   marginalized component and no coherent signal offsets the penalty. Detection
   thresholds remain empirically calibrated (math.md §6), but the baseline is negative,
   not zero.
3. **The faint companion's envelope is prior-dominated.** At ℓ₂ = 0.1 the §5.1
   low-frequency degeneracy is amplified by ℓ₁/ℓ₂ = 9: the recovered companion has a
   ~+0.19 constant offset (its mean blanketing is absorbed by the primary) while the
   line pattern is intact. This is recorded in math.md §6. The scan delivers
   line-pattern quantities.
4. **A second exact k = 0 mode appears with tellurics** (telluric constant vs.
   common stellar constant, since Σℓ = 1). The measured offsets are +0.030 / −0.029,
   cancelling to 0.001 in the light-weighted sum. A row was added to the summary of
   degeneracies (math.md §5.4).
5. **Injected tellurics must be representable on the model grid.** Sub-pixel telluric
   lines behind a 7 km/s LSF are resolution-limited (RMS against the raw injected
   spectrum no better than ≈ 0.2 at any SNR or epoch count). This is a constraint on the
   simulator configuration, not a solver limitation.

## Scale, benchmarks, release readiness (2026-08-11)

Machine: the same desktop (32 GB RAM), CPU, float64. The scale criterion ("2×10⁵
px / 50 epochs samples in minutes on one GPU") was projected from these CPU
measurements. In the GPU run (below, 2026-08-14) the CUDA path works and scales as
predicted, but the criterion is not met on the consumer card available here. The card has
16 GB of device memory against a gradient that needs 18.24 GB, and runs fp64 at 1/50 of
fp32. The criterion remains unmet, with a specific hardware requirement.

### Three memory defects at survey scale

At survey scale (n = 31,750 px × 2 components, 50 epochs, half-bandwidth 513) the
marginal-likelihood evaluation initially failed on an 82 GB allocation. There were three
distinct causes, each now fixed and covered by the exactness suite (identical
log-likelihoods to 12 digits before/after):

1. **Closure-captured data arrays.** `jax.jit` of a method closing over the problem
   embedded every data array as an XLA constant, and the constant-folded θ-independent
   graph grew very large. `Problem`/`EpochGroup` are now registered pytrees, and the
   jitted marginal takes the problem as an argument (runtime parameter). At the failing
   size this fix alone left the planned temporaries unchanged.
2. **Unrolled probe batches.** Comb probing applied 2p+1 = 1027 matvecs in 16 unrolled
   `vmap` chunks with no data dependence between them. XLA scheduled them with
   overlapping live ranges, and its buffer analysis planned 79.6 GB of temporaries.
   Probing is now a sequential `lax.scan` over batches (combs generated from offsets
   inside the body), which forces buffer reuse: planned temporaries dropped to 2.1 GB
   (38×) and compile time fell ~5× (one scan body instead of 16 unrolled copies). The
   scatter-based block assembly (O(n·p) index maps, ~8 GB at design scale) was likewise
   replaced by per-block gathers under `lax.map` (O(B²) transients).
3. **Scan storage for the backward pass.** Reverse mode through the probe scan saved
   every batch's forward intermediates, so gradient memory returned to the unrolled
   total, with 469 GB requested at the design target. With `jax.checkpoint` on the batch
   body, the backward sweep recomputes each batch (~1.5-2× backward probing cost) and
   gradient memory stays at the outputs array plus one batch.

Unconditional rematerialization (remat) with serialized small batches cost up to 2× in
NUTS wall time at small scale (tutorial run 72 → 141 s, acceptance test 156 s vs ~102 s
at the joint-NUTS baseline, bit-identical posteriors). XLA's parallel execution of
independent unrolled probe batches, which overlapped 80 GB of live buffers at large scale,
is a multi-core speedup at small scale. Batch size and remat are therefore size-adaptive
on the probe-output footprint (64 MB threshold): small problems run all probes as one
parallel batch without remat (acceptance test back to 112 s), and large problems use the
sequential remat scan. The prior factor has its own small block size instead of the
posterior's: its bandwidth is 2 per component, and factorizing it at block 513 doubled
the Cholesky cost for a determinant of negligible cost.

### Design-target ladder (CPU, jitted, fixed bandwidth p = 513, 50 epochs, SB2)

| n (model px) | native px/epoch | eval | ∇ eval |
|---|---|---|---|
| 31,750 | 13,134 | 24.7 s | 102.7 s |
| 74,331 | 33,134 | 52.5 s | 249.9 s |
| 135,063 | 66,467 | 96.9 s | 466.0 s |
| **203,497 (design target)** | 106,467 | **149.7 s** | **729.9 s** |

Both times scale linearly in n at fixed bandwidth (~0.75 ms/px eval, ~3.4 ms/px
gradient), as the O(n·p²) flop count predicts. Log-likelihood values are bit-identical
across all three solver revisions. Peak memory stayed within the machine's 32 GB at every
size. A single design-target marginal evaluation (disentangled spectra at a given orbit)
took 2.5 min on one desktop CPU. Posterior sampling at this scale is deferred to the GPU
(below).

### GPU projection (stated as projection, not measurement)

At the design target a NUTS run needs ~2,600 gradient evaluations (150+250 transitions
× 6.5 mean leapfrogs, the pipeline numbers measured above). On this CPU that is 2600 ×
12.2 min ≈ three weeks, hence the GPU target. The dominant costs (batched probe matvecs;
800-step scanned Cholesky of 513² blocks) are dense, batched and fp64. On a single
A100-class device the same graph is expected to run the gradient in ~1-3 s (probe batches
become large GEMM-like work, the block Cholesky ~0.1 s of batched `potrf`/`trsm`). A
converged posterior would then take 1-2 hours for the widest-bandwidth massive-star
configuration, and tens of minutes at moderate bandwidths (p ~ 200: flops drop ~6×). The
tuning options are `probe_chunk` (raise on GPU) and `remat=False` (80 GB HBM holds the
stored backward pass). These projections are untested until a run on such hardware.

### First GPU run (2026-08-14)

Hardware: NVIDIA GeForce RTX 5070 Ti, 16 GB, driver 595.97, under WSL2 Ubuntu with
`jax 0.11.0` on the `cuda12` backend (`jax.default_backend()` → `gpu`,
`[CudaDevice(id=0)]`). Blackwell needs no special handling. The graph is the same
`scripts/m5_scale_bench.py` graph as in the CPU ladder above.

The CUDA path runs, and its time is linear in *n*, as the flop count predicts:

| n (model px) | native px/epoch | eval | ∇ eval |
|---|---|---|---|
| 4,877 | 1,702 | 0.232 s | 0.236 s |
| 9,526 | 3,457 | 0.447 s | 0.461 s |
| 18,221 | 6,965 | 0.915 s | 0.871 s |
| 31,734 | 13,062 | **out of memory** | — |

The scale criterion is not met on this card, for two independent hardware reasons.

**Memory.** The run failed at 31,734 model px (one sixth of the design target) on a
single 7.42 GiB request, with 13.8 GiB free and preallocation disabled. This is consistent
with the memory-pass table below: the gradient needs 18.24 GB at the design target, more
than any 16 GB card has. The GPU requests ~2.5× the CPU peak at the same size in one
contiguous buffer, so the CPU figures are a lower bound for GPU sizing, not an estimate.

**Arithmetic.** A GeForce card runs double precision at a fraction of its single-precision
rate, and albireo's solver requires float64. A 4096³ matmul gave:

| | GFLOP/s |
|---|---|
| float32 | 39,023 |
| float64 | **783** |

The fp64 rate is 50× lower. At 783 GFLOP/s it is the rate of a good desktop CPU, not of
an accelerator, so the eval times above are only about 2× faster than this desktop's CPU
rather than the projected order of magnitude. The projection assumed A100-class fp64,
which consumer hardware does not provide.

The hardware requirement is therefore ≥ 24–40 GB of device memory and a 1:2 fp64 ratio,
i.e. A100 or H100 class, not "one GPU". On that hardware neither limit applies: 80 GB
holds the 18.24 GB gradient with room to set `remat=False`, and ~10–20 TFLOP/s of vector
fp64 is 12–25× the card measured here. Nothing measured here contradicts or confirms the
1–2 hour projection above.

Independently of the throughput criterion, the run establishes portability: albireo's
graph compiles and runs correctly under CUDA with no code change, on a consumer card, on
Windows via WSL2.

### Systematic error from a manually set light ratio (`scripts/m5_light_ratio_demo.py`)

This is the LB-1/HR 6819-type failure mode, measured on a seeded simulation (the paper
asset for the planned main case, HR 6819):

1. Disentangling at a wrong, manually set ℓ rescales the recovered line depths by exactly
   ℓ_true/ℓ_assumed. The measured affine slopes are 1.44 / 0.97 / 0.59 against predictions
   of 1.50 / 1.00 / 0.60 (assumed ℓ₂ = 0.2 / 0.3 / 0.5, true value 0.3), with the separate
   additive k≈0 envelope offset isolated by the fit. Line depths enter log g /
   luminosity-class diagnostics, which is the mechanism behind the debate.
2. The marginal likelihood profiled over ℓ₁ with hyperparameters refit by ML-II at
   every trial (like for like) is flat to <0.5 log-units across ℓ₁ ∈ [0.50, 0.85]
   under constant light. The data contain no light-ratio information. With fixed
   hyperparameters the profile shows O(10–100) spurious curvature that arises entirely
   through the prior (a wrong ℓ forces rescaled spectra, which a fixed prior scale
   penalizes). This failure mode is documented. With three partial-eclipse epochs the
   same profile peaks at the true ℓ₁ = 0.70 with Δlog L = −145 at ±0.05.

### fd3 comparison harness (`scripts/fd3_bench.py`)

The fd3 v3.1 input format was reverse-engineered from the official example files and
the C source (documented in the script header). It comprises a ln-λ master matrix with a
`# ncols X nrows` header, a comment-free stdin token stream for the control file, ω in
degrees, and per-epoch σ only. There are no per-pixel weights and no masks, so the
benchmark runs gap-free and neither code is at a disadvantage. Component B's RV sign is
applied internally (identical to albireo's ω+π convention), and fd3's internal c is
299,800 km/s. The harness simulates an SB2 on the common log grid fd3 requires (no
resampling for either code), writes fd3 separation- and fit-mode inputs, runs the albireo
side, and compares component spectra (raw and mean-aligned, since both codes have a k≈0
freedom) and wall time. The fd3 side needs the binary (~1.9 MB source tarball, GSL,
builds on Linux/WSL). No license is stated on the fd3 page or in its source (FDBinary V.2
was GPL; the 2012 page announced the GPL for fd3 once finished, and v3.1 carries no grant), so
the author should be contacted before any redistribution.

### Comparison with fd3 (2026-08-14)

The tarball's prebuilt binary is 32-bit i386 and does not run on a modern x86-64 host, so
fd3 was rebuilt from source against conda-forge GCC and GSL under WSL2 Ubuntu. It is not
vendored into this repository, because the distribution states no license.

The build was validated against the author's shipped `.mod` / `.res` / `.rvs` outputs for
four worked examples, which tests the rebuild across a different compiler, architecture
and GSL:

| example | fd3 wall time | max abs. difference from the shipped `.mod` |
|---|---|---|
| `art_single` | 0.14 s | **0** (exact) |
| `art_double` | 2.52 s | 1.3 × 10⁻⁶ (the files are written to ~6 dp) |
| `art_triple` | 3.58 s | 1.0 × 10⁻⁹ |
| **`V453_Cyg`** (1344 px, a real published system) | 62.6 s | **0** (exact) |

The comparison uses the harness's seeded SB2 (20 epochs, SNR 100, a 6 km/s Gaussian LSF, a
common ln-λ grid so that neither code resamples, no gaps and no masks so that neither is at
a disadvantage, and the orbit fixed at the injected values for both). fd3 takes no LSF and
returns the spectra at the instrumental resolution, and albireo is given the LSF and returns
them deconvolved. Both are scored at the instrumental resolution: against the injected
spectra convolved with the LSF, with albireo's spectra convolved with the same LSF before
scoring ([the comparison at a common
resolution](#the-three-code-comparison-at-a-common-resolution-2026-10-15)):

| | comp 1 RMS | comp 2 RMS | steady-state wall time |
|---|---|---|---|
| **albireo** | 0.0078 | 0.0131 | 0.182 s |
| **fd3** | 0.1653 | 0.2698 | **0.111 s** |
| albireo, mean-aligned | **0.0033** | **0.0052** | |
| fd3, mean-aligned | 0.0055 | 0.0090 | |

The table as first recorded scored both codes against the injected spectra before the LSF
(albireo 0.0118 / 0.0165 raw and 0.0093 / 0.0116 mean-aligned, fd3 0.1767 / 0.2597 and
0.0198 / 0.0223). That charged the broadening of the LSF itself, 0.0190 / 0.0206
mean-aligned, to fd3 and not to albireo, and is not a comparison of the two codes.

fd3 was faster: 1.64× in steady state and 5.7× from a cold start (0.630 s including JAX
compilation). It is a small C program that starts, solves and exits, and a 1200-pixel
two-component separation is the regime in which a compiled direct method is expected to
be faster. albireo is in the same class, not an order of magnitude slower. (The harness's
earlier 3.93 s figure was its un-jitted single-solve path and overstated the difference
by 20×.) Timings are the minimum of five repeats, both codes on CPU.

fd3's raw error is about 21× larger, and almost all of it is a constant: mean-aligning
reduces comp 1 from 0.1653 to 0.0055. The constant is the *k* = 0 freedom that both codes
have, and constant-light data do not determine it. It is the null space of
[§5.1](math.md#51-the-low-frequency-degeneracy-the-undulations-theorem), and the reason
the literature's workflow includes a manual renormalization against an external light
ratio. albireo's smoothness prior sets the offset. fd3 leaves it to the user.

With that offset removed, albireo's errors are 0.6 times fd3's (0.0033 / 0.0052 against
0.0055 / 0.0090; 0.61 and 0.63 on average over twenty noise realizations). The two codes
have the same error at low frequencies and in the band of the lines. albireo's is lower
above the cutoff of the LSF, where the instrumental spectrum has no power and the error is
noise, which albireo removes because it is given the LSF. The explanation first recorded
here, that the prior constrains the low-*k* modes, does not hold (see [the comparison at a
common resolution](#the-three-code-comparison-at-a-common-resolution-2026-10-15)).

fd3 returns a point estimate with no uncertainty on the component spectra. [The handoff
tutorial](tutorials/downstream.md) converts albireo's uncertainty into an error bar on
log *g*.

### Clean-room shift-and-add implementation (2026-08-15)

The third method, iterative shift-and-add, is widely used in the massive-star literature.
`scripts/shift_and_add.py` is a clean-room implementation written from González & Levato
(2006) §2.1 Eqs. (1)–(2) and §2.3, whose recurrence is restated identically and independently
by Quintero et al. (2020). No source code was consulted. The widely used public
implementation has no license file and was never opened.

Two details of the published method are easily implemented incorrectly. The iteration is
Gauss–Seidel: the *B* update uses the *A* produced in the same sweep. The Jacobi variant
is a different algorithm with a different convergence rate. The initialization is B = 0
with A not seeded, so the first primary estimate is the plain rest-frame co-add.

The implementation is validated against the paper's theory. §2.3 derives that the residual
is not removed but diffused: each sweep convolves it with
`f(x) = n⁻² Σ δ(x − dᵢ + d_k)`, so after *m* sweeps it has been broadened by a Gaussian of
`σ = √(2m)·σ_d`. Seeding a delta-function error and measuring the returned width
reproduces that relation (`tests/test_shift_and_add.py`), evidence that the coded
recurrence is the paper's.

The method has no stopping rule. The paper gives the number of sweeps as "rarely more than
5–7". On the benchmark's data, scored at the instrumental resolution (against the injected
spectra convolved with the LSF, which shift-and-add does not take), seven sweeps are far
from converged:

| sweeps | comp 1 aligned | comp 2 aligned | wall time |
|---|---|---|---|
| 1 | 0.0385 | 0.0362 | 0.0039 s |
| **7** (published figure) | **0.0145** | **0.0226** | **0.0269 s** |
| 50 | 0.0086 | 0.0113 | 0.194 s |
| 20,000 (the limit of the iteration) | 0.0041 | 0.0064 | 103 s |

Fifty sweeps reduce the error by 41% and 50% for seven times the cost, and are 2.6 and 2.2
times albireo's (0.0033 / 0.0052). The iteration reaches its limit after about 20,000 sweeps,
with errors 1.2 times albireo's and below fd3's (0.0055 / 0.0090). Stopping at the
published count therefore costs accuracy, and almost all of the excess error lies at the
lowest frequencies, where the iteration converges slowly ([the comparison at a common
resolution](#the-three-code-comparison-at-a-common-resolution-2026-10-15)). The times are
for a fresh interpreter, the convention of the 2026-08-16 re-run.

The table as first recorded scored against the injected spectra before the LSF (aligned
0.0431 / 0.0458, 0.0248 / 0.0302 and 0.0221 / 0.0239 at 1, 7 and 50 sweeps) and timed
in-process after the XLA solve (0.003, 0.018 and 0.128 s). The LSF's own broadening,
0.0190 / 0.0206, dominated those errors and hid the convergence, and the conclusion drawn
from them, that seven sweeps are close to converged and that stopping early does not put
the method at a disadvantage, does not hold.

### Three-way comparison on identical data

The data are the same seeded SB2: 20 epochs, SNR 100, a common ln-λ grid so that no code
resamples, no gaps or masks, and the orbit fixed at its injected values for every code.
Shift-and-add uses albireo's linear shift operator, so the comparison is between
algorithms rather than between two interpolators. fd3 applies the same linear interpolation
in Fourier space. The errors are scored at the instrumental resolution, against the
injected spectra convolved with the LSF, with albireo's deconvolved spectra convolved with
the same LSF ([the comparison at a common
resolution](#the-three-code-comparison-at-a-common-resolution-2026-10-15)):

| | comp 1 raw | comp 1 aligned | comp 2 raw | comp 2 aligned | wall time | uncertainty |
|---|---|---|---|---|---|---|
| **albireo** | **0.0078** | **0.0033** | **0.0131** | **0.0052** | 0.182 s | **yes, a posterior** |
| fd3 | 0.1653 | 0.0055 | 0.2698 | 0.0090 | 0.111 s | no |
| shift-and-add, 7 sweeps | 0.0335 | 0.0145 | 0.0725 | 0.0226 | **0.018 s** | no |

The table as first recorded scored every code against the injected spectra before the LSF:
albireo 0.0118 / 0.0093 and 0.0165 / 0.0116, fd3 0.1767 / 0.0198 and 0.2597 / 0.0223,
shift-and-add 0.0317 / 0.0248 and 0.0849 / 0.0302 (raw / aligned, comp 1 and comp 2). It
charged the LSF's broadening to fd3 and shift-and-add, and its accuracy columns are not a
comparison of the codes.

albireo was the slowest of the three. Shift-and-add was 10× faster than albireo's steady
state and 6× faster than fd3. It is a small number of array shifts and means, and this is
the expected ordering for a 1200-pixel two-component separation.

These timings depend on the measurement convention and do not characterize the codes. The
re-run section at the end of this file ran all three on the same desktop under one
protocol. Every accuracy value reproduced exactly. The shift-and-add time had been
contaminated by the harness's in-process timing (in both recorded measurements) and the
fd3 time inflated by its BLAS running 32 threads. The uncontaminated ranking is
shift-and-add 0.026 s, albireo 0.059 s, fd3 0.064 s with thread pinning.

The aligned ordering is albireo 0.0033 / 0.0052, fd3 0.0055 / 0.0090, shift-and-add
0.0145 / 0.0226. albireo's errors are 0.6 times fd3's, from the noise above the LSF cutoff
that albireo removes because it is given the LSF. Shift-and-add's are 4.4 times albireo's
at seven sweeps and depend on the number of sweeps (see the sweep table): the iteration
converges after about 20,000 sweeps, to 0.0041 / 0.0064.

The two established codes have different raw errors, both from the same degeneracy.
fd3's raw RMS is 21× albireo's, and almost all of it is a constant. Shift-and-add's raw
error is much smaller than fd3's but larger on the fainter component (0.0725 raw against
0.0226 aligned), because `B = 0` leaves the secondary's continuum level set by the
initialization rather than by the data. Both lie in the *k* = 0 null space: in the
periodic analysis of the shift-and-add recursion the per-mode convergence factor has
modulus exactly 1 at zero frequency, so that mode is a fixed point of the iteration. On a
finite window padded with continuum the factor is slightly below 1, and over some 10⁴
sweeps the padding determines the level. All three independent methods are subject to the
degeneracy of
[§5.1](math.md#51-the-low-frequency-degeneracy-the-undulations-theorem): the data do not
determine that mode. albireo's smoothness prior sets it. The other two codes leave it to the
user, which is the purpose of the literature's manual renormalization against an external
light ratio.

No adjustment to the comparison changes the last column, the presence of an uncertainty.

A comparison on an SB2 with a nebular line, between a method that masks the contaminated
pixels and methods that cannot, would be unfair to shift-and-add. González & Levato
explicitly allow "the inclusion of weights or of some rejection algorithm", so
masking is part of the published method. `tests/test_shift_and_add.py` exercises it:
setting an epoch's weight to zero removes an unusable epoch. The method cannot produce an
uncertainty.

### AI Phoenicis: observed spectra and a published orbit as the reference (2026-08-15)

AI Phe has 36 archival HARPS spectra (ESO, 3782–6913 Å, SNR 41–129, all ten phase bins
filled, fetched with `albireo.archive`): thirty high-accuracy-mode (HAM) exposures at
*R* = 115,000 and six high-efficiency (EGGS) exposures at *R* = 80,000. The runs in this
section modelled all 36 at the HAM width
([D59, below](#two-resolving-powers-under-one-instrument-name-d59-2026-09-03)). No true
spectrum is known, but the orbit is published to a precision no disentangling code
approaches (Maxted et al. 2020, MNRAS 498, 332):

> K₁ = 51.164 ± 0.007 km/s,  K₂ = 49.106 ± 0.010 km/s,  P = 24.5924 d,
> e = 0.1878 ± 0.0006,  ω = 110.30 ± 0.06°,  T₀ = BJD_TDB 2458362.82847

The semi-amplitude uncertainties are 0.014% and 0.020%, and several independent studies
agree to 0.1%, so the orbit is the ground truth. `scripts/aiphe_bench.py` runs the
benchmark.

The eccentricity is recovered from the spectra alone, with the optimizer started 15% from
the published eccentricity vector and 8% from both semi-amplitudes:

| | albireo | published | |
|---|---|---|---|
| e | **0.1879** | 0.1878 ± 0.0006 | +0.0001 |

A TESS light curve and 36 HARPS spectra agree on the eccentricity to 0.05% by independent
methods.

The semi-amplitudes have a reproducible ~1% systematic error. Two disjoint windows, chosen
to share no lines, give:

| | 5150–5250 Å | 5340–5440 Å | published |
|---|---|---|---|
| K₁ | 50.452 (−1.39%) | 50.440 (−1.42%) | 51.164 ± 0.007 |
| K₂ | 49.495 (+0.79%) | 49.479 (+0.76%) | 49.106 ± 0.010 |
| *q* = K₁/K₂ | 1.0193 | 1.0194 | 1.0419 |

Both runs used the period rounded to 24.5924 d and a second window starting at 5340 Å.
`aiphe_bench.py` now uses the unrounded photometric period, 24.592483 d (Kirkby-Kent
et al. 2016), and starts the cross-check window at 5341 Å so that its 3 Å pad does not
reach HARPS's inter-CCD gap, 5304.67–5337.61 Å. At 5340 Å the pad extended 0.6 Å into the
gap, over about 33 pixels per epoch, which `mask_flux_gaps` removed. Neither change
affects this table: `period` and `t_conj` are free in the K fit, and the removed pixels
have no flux. Both changes affect the runs below that hold the velocities fixed.

The two windows agree with each other to 0.02% in K₁ and 0.01% in the mass ratio, and both
differ from the published values by the same amount. Four explanations are excluded:

* **The optimizer.** The fit converged, with `|grad| = 9e-03`, and the result is the same
  for a 250-step run that reached its step limit and a 444-step run that did not.
* **Line selection or the window.** Two disjoint windows agree to 0.02%.
* **The light ratio.** Sweeping the assumed ℓ₂ from 0.38 to 0.53 changes the likelihood
  difference between albireo's K and the published K by 9 nats out of 53,306.
* **The line-spread width.** Six exposures were modelled at the wrong width. At their
  declared width the mass ratio changes by 0.004%
  ([D59, below](#two-resolving-powers-under-one-instrument-name-d59-2026-09-03)).

This leaves a ~1% systematic error in the disentangling of this system, biasing the mass
ratio 2.2% toward unity, the direction expected when the line signals of two similar
stars are partly confused. It is an unresolved discrepancy, not a measurement and not a
correction to the literature: a value good to 0.02% from several independent
cross-correlation studies of full échelle spectra is the better one.

The formal statistics do not decide between the two values. albireo's optimum is 53,306
nats above the published K, which is not decisive: with 358,265 high-SNR pixels, a
one-pixel systematic velocity offset changes the log-likelihood by that much. When formal
precision is far finer than the systematic error, likelihood ratios are not informative.
The residual z-RMS is 2.64 rather than 1. HARPS provides no error array, so the weights
are albireo's own scatter estimate, and any formal error bar from this fit is ~2.6× too
small until the weights are rescaled.

With no true spectrum, the available consistency check is the agreement between the spectra
of albireo and of the clean-room shift-and-add (seven sweeps) in the line cores of the
5340–5440 Å window, against line depths near 0.8. Scored at the instrumental resolution, with
albireo's spectra convolved with the epochs' line-spread functions as in D72, the
mean-aligned RMS differences are 0.026 and 0.031 in the configuration of 2026-08-15, and
0.025 and 0.030 in that of the current harness (2026-10-19). The values first recorded, 0.029
and 0.037, compared albireo's deconvolved spectra with shift-and-add's at the instrumental
resolution. Most of the remaining difference lies at periods above about 7.7 Å, which the
epochs determine weakly
([below](#agreement-with-shift-and-add-at-a-common-resolution-2026-10-19)). Shift-and-add
took 0.07 s against albireo's 11 s (2026-08-15).

### Defect found on observed data

A second window at 5300–5400 Å spans the gap between HARPS's two CCDs (5304.67–5337.61 Å,
32.9 Å of exact zeros), and the gap pixels were weighted as data. They are finite, there
is no quality column, and, because HARPS provides no error array, the inverse variance is
estimated from the local scatter, which is small across a flat run of zeros. Median ivar
was 6398 across the gap against 6231 for real pixels, with `mask` empty. A window that
was 33% detector gap gave disentangled component spectra with negative flux.

`albireo.mask_flux_gaps` zero-weights contiguous runs of non-positive flux and warns with
the wavelength range. `to_epoch` calls it before the spike clip, since a flat run has no
local scatter for a running median to detect. The rule applies to runs:
`RawSpectrum.bad_pixels` does not treat a single zero flux value as missing, because one
zero can be a saturated core or a clipped cosmic ray, whereas eight in a row cannot. It
parallels the reader's rule that a zero error is not infinite precision: the reader may
leave an ambiguous value unclassified, but does not infer its meaning.

### Two resolving powers under one instrument name (D59, 2026-09-03)

The 36 spectra were taken in two instrument modes: thirty in the high-accuracy mode (HAM) at
*R* = 115,000 and six in the high-efficiency mode (EGGS) at *R* = 80,000. Every file has
`INSTRUME = 'HARPS'`, and the reader stores each file's `SPEC_RES`. The line-spread width was
keyed by instrument name, so the AI Phe runs of 2026-08-15 and 2026-08-27 modelled the six
EGGS exposures at the HAM width, a Gaussian σ of 1.107 km/s against the declared
1.591 km/s, and no warning was raised. Five of the six lie near one orbital phase, the
maximum of the primary's velocity.

The width is now a property of the exposure (`EpochData.lsf_sigma_kms`).
`lsf_sigma_v={"HARPS": PER_EPOCH}` models each epoch at its declared width, and a single
width given for a key whose epochs declare several produces a warning that names them
([One instrument name, two resolving powers](api/facade.md#one-instrument-name-two-resolving-powers)).
`aiphe_bench.py` and `aiphe_labels_bench.py` use the per-epoch widths. Their effect on the
temperatures fitted with log g declared is below 2 K
([label fit, 2026-10-15](#effect-of-the-width-the-period-and-the-library-build-2026-10-15)).

The effect on the semi-amplitudes was measured with `scripts/aiphe_offset_tests.py` on the
5150–5250 Å window. Both rows are MAP fits of the orbit with the same priors and light
fractions. The second gives the six EGGS exposures their own instrument key and width:

| line-spread width | K₁ [km/s] | K₂ [km/s] | *q* = K₁/K₂ | optimizer steps |
|---|---|---|---|---|
| the HAM width for all 36 (as on 2026-08-15) | 50.454 (−1.39%) | 49.495 (+0.79%) | 1.0194 | 400, the step limit |
| the declared width of each mode | 50.451 (−1.39%) | 49.490 (+0.78%) | 1.0194 | 313, converged |

The first row reproduces the 5150–5250 Å values recorded on 2026-08-15 to 0.002 km/s. It stopped
at the step limit without meeting the gradient tolerance, with K₁ between 50.451 and
50.454 km/s and K₂ at 49.495 km/s from step 100 on. The declared widths change K₁ by
−0.003 km/s, K₂ by −0.005 km/s and the mass ratio by 0.004%, against offsets of −0.71 and
+0.39 km/s from the published values. The pooled width does not explain the offset. No
result is recorded for the other configurations of the script (the six exposures removed, a
stationary third light, refits at several light fractions, the period held at the
photometric value, rescaled weights, a jitter site). The results and the log of the two fits
are in `internal/research/2026-09-03-adoption/aiphe_offset/`.

### Agreement with shift-and-add at a common resolution (2026-10-19)

The agreement with shift-and-add was first scored against albireo's deconvolved spectra,
while shift-and-add returns its spectra at the instrumental resolution, the convention that
D72 corrected on simulated data. Shift-and-add co-adds the 36 epochs with equal weights,
each at its own resolution, so its spectra are at the resolution of the mean of the epochs'
line-spread functions: thirty Gaussians of σ = 1.107 km/s and six of 1.591 km/s.
`aiphe_bench.py` now convolves albireo's spectra with each epoch's kernel, averages the
results over the epochs, and prints the agreement in both conventions. The core is where
component 1 is below −0.10, at the instrumental resolution in the new convention and
deconvolved in the recorded one, with a twelfth of the grid left out at either end. The
mean of the difference over the core is removed. Shift-and-add runs seven sweeps, as in the
harness. The results and logs are in `internal/research/2026-10-19-aiphe-recheck/`.

| configuration | deconvolved (recorded convention) | instrumental resolution |
|---|---|---|
| 5340–5440 Å, HAM width for all 36, P = 24.5924 d (2026-08-15) | 0.0287 / 0.0366 | 0.0260 / 0.0315 |
| the same, each epoch at its declared width | 0.0292 / 0.0375 | 0.0261 / 0.0317 |
| 5341–5440 Å, declared widths, P = 24.592483 d (the harness now) | 0.0282 / 0.0362 | **0.0248 / 0.0305** |

The first row reproduces the recorded 0.029 and 0.037. At the instrumental resolution the
differences are 9 to 16 per cent smaller. The broadening of the line-spread function itself,
the difference between albireo's spectra at the instrumental resolution and deconvolved, is
0.012 and 0.019 in the same cores and adds to the difference approximately in quadrature.
The declared widths, the unrounded period and the window start change the values by at most
0.0013.

Most of the remaining difference lies at low frequencies. Split into the bands of the D72
analysis (a low band at periods above 535 px, or 430 km/s, where the 36 epochs give the
difference mode less than half its information; a line band from there to the cutoff of the
mean line-spread function, at a period of 7.9 px; and the band above the cutoff), the
difference in the current configuration is:

| shift-and-add | total | low band | line band | above the cutoff |
|---|---|---|---|---|
| 7 sweeps | 0.0248 / 0.0305 | 0.0233 / 0.0267 | 0.0061 / 0.0120 | 0.0018 / 0.0029 |
| 50 sweeps | 0.0161 / 0.0217 | 0.0141 / 0.0165 | 0.0061 / 0.0119 | 0.0018 / 0.0029 |
| limit of the iteration | 0.0186 / 0.0242 | 0.0174 / 0.0200 | 0.0061 / 0.0119 | 0.0018 / 0.0029 |

The limit is solved directly, as in D72, and agrees with 5,000 sweeps to 1.5 × 10⁻⁵.

In the low band the difference depends on shift-and-add's iteration: on the number of
sweeps and, at the limit, on the edges of the window. Moving the start of the window from
5340 to 5341 Å, with everything else kept, changes shift-and-add's converged spectra by 0.018
and 0.021 (mean-aligned, almost all in the low band), its spectra after seven sweeps by
0.0014 and 0.0015, and albireo's by 0.0023 and 0.0028. The agreement at the limit is
therefore 0.0074 / 0.0140 for the window starting at 5340 Å and 0.0186 / 0.0242 for the one
starting at 5341 Å. The period alone changes neither code's spectra in the low band. In the
line band the two codes differ by 0.006 and 0.011 to 0.012 at every number of sweeps and in
every configuration, against deepest lines of 0.71 and 0.97 at the instrumental resolution.
On the harness's default window, 5150–5250 Å, which contains the Mg I b lines, the
agreement after seven sweeps is 0.0517 / 0.0624 at the instrumental resolution (0.0535 /
0.0651 deconvolved), of which 0.0502 / 0.0599 lies in the low band and 0.0058 / 0.0119 in
the line band.

### AI Phe: the eclipse and the spectroscopic light ratio

AI Phe eclipses, but the eclipse does not give the spectroscopic light ratio directly. It
determines the fractional radii, the inclination and the surface-brightness ratio in the
photometric band (TESS, centred near 7860 Å). The light ratio in an optical spectroscopic
window is a different quantity, computed from the radii and the two temperatures. It
depends strongly on wavelength: for AI Phe's 6310 K + 5010 K pair at R₂/R₁ = 1.624, a
blackbody estimate gives ℓ₂ = 0.375 at 4000 Å and 0.510 at 6500 Å. It is far better
constrained than for a non-eclipsing system, but using the TESS-band value at 5200 Å would
be a ~10% error in the quantity by which every recovered line depth scales.

### Tutorials, examples, CI

Two executable tutorials (`examples/01_sb2_end_to_end.py`, `02_k2_scan.py`) run the
pipeline with asserts and underlie the narrative docs pages. A dedicated CI smoke job
runs both with `ALBIREO_EXAMPLE_FAST=1` (~3.6 min + 7 s measured). At tutorial scale the
SB2 example's NUTS posterior gives P to 0.013%, K₁ to 0.015% and K₂ to 0.21%, with zero
divergences.

### Release readiness (JOSS) and the real-data decision

`paper/paper.md` and `paper.bib` were drafted (claims cross-checked against this file;
"GPU-accelerated" kept out of the title until the GPU criterion is met) and
`CONTRIBUTING.md` was added. The remaining JOSS blockers are maintainer-only (affiliation,
ORCID, archive DOI at acceptance, PyPI registration). For the end-to-end run on an
observed, published SB2, the research recommendation is HR 6819 (51 public FEROS spectra,
one ESO program, ~153 MB, no login). Its manually set light ratio is central to the 2020
black-hole debate, and GRAVITY provides an interferometric ground truth,
f = 0.439 ± 0.013, to score the posterior against. AI Phoenicis is the precision backup
(60 public epochs; K's known to 0.02%). The data download is pending maintainer approval.

## Speedup pass: direct band assembly and a closed-form gradient (2026-08-11)

The machine, ladder configuration and seeds are unchanged. Log-likelihoods agree with the
scale section to machine precision (several rows bit-identical, the rest to ~1e-15
relative, since the assembly changes only the floating-point summation order).

### Cost breakdown

A stage-split profile at the 31.7k ladder row attributed 22.3 s of the 24.3 s evaluation
(92%) to comb probing. The block Cholesky took 0.86 s, and the remainder was noise.
Probing uses 2p+1 = 1027 matrix-free operator applications, covering the union of all
epochs' band offsets, although each epoch contributes only a ~50-pixel-wide band at a
velocity-determined offset. That redundancy, not the factorization, dominated the cost at
scale.

### Implementation

1. **Direct per-epoch band assembly** (`albireo/assembly.py`, math.md §4.5). Each
   epoch's (i,j) block is ℓᵢℓⱼ·T(δᵢ)ᵀ·G·T(δⱼ) with G = KᵀRᵀW′RK a narrow band. It is
   assembled by static rebin pair tables (one `segment_sum` per epoch), two
   unrolled kernel-shift passes, and a four-term tent-weighted combination of
   row-translated copies, and accumulated into a global band tensor by
   `dynamic_update_slice` (no scatters on the hot path). The work per epoch is
   O(band width) instead of O(bandwidth) matvecs, ~12× faster on the assembly stage.
   Probing remains as `assembly="probe"` (reference) and as the `validate=True` oracle,
   which now checks the band assembly against the matrix-free operator directly.
2. **Closed-form solve-stage gradient** (custom VJP). Cotangents of
   {log det, quadratic form, d̂} with respect to the precision are computed from the
   block-Takahashi banded selected inverse and d̂-outer products, so reverse mode does
   not traverse the Cholesky/solve scans. Assembly-side reverse work was reduced further
   by hoisting the velocity-independent G stage out of the rematerialized scan and by
   expressing row translation as clip-safe `dynamic_slice` (its transpose is a contiguous
   copy, where a gather's transpose is a scatter). The gradient is verified against plain
   autodiff to 1e-13 relative and by finite differences.

### Ladder, before → after (CPU, same desktop, jitted, p = 513, 50 epochs, SB2)

| n (model px) | eval before | eval after | ∇ before | ∇ after |
|---|---|---|---|---|
| 31,734 | 24.7 s | **3.0 s** (8.2×) | 102.7 s | **10.6 s** (9.7×) |
| 74,322 | 52.5 s | **8.0 s** (6.6×) | 249.9 s | **24.9 s** (10.0×) |
| 135,052 | 96.9 s | **14.5 s** (6.7×) | 466.0 s | **56.5 s** (8.2×) |
| **203,440 (design target)** | 149.7 s | **26.0 s** (5.8×) | 729.9 s | **111.3 s** (6.6×) |

The table is a single sequential run of `scripts/m5_scale_bench.py` with no external
load. A design-target marginal evaluation (disentangled spectra at a fixed orbit) took
~26 s on one desktop CPU (previously 2.5 min), and a gradient under 2 min (previously
12 min). The NUTS acceptance test took ~65 s of wall time (Laplace + warmup + 250
samples) against ~102 s at the joint-NUTS baseline and 112 s in the scale section. The
small-problem slowdown that the size-adaptive probing policy prevented therefore no
longer occurs, and the policy is no longer needed. The speedup ratios are lower at the
design-target row because the gradient's working set exceeded this machine's 32 GB
(measured 34.0 GB; the memory pass below brought it to 18.2 GB and that row to
22.2 s / 87.4 s). At realistic single-star bandwidths (HR 6819-like: p ≈ 160 rather than
the ladder's conservative 513) the same operations take seconds per gradient. Full NUTS
posteriors for real SB2 problems are then feasible on one desktop CPU, and the GPU
becomes spare capacity rather than a requirement.

### Defective Hessian in the Laplace mass matrix

Two second-order errors were found. First, the initial custom rule was exact to first
order but wrong to second order (8e-3 relative): its forward rule called the custom
function itself, so Hessians re-entered the custom boundary and lost the Cholesky-mediated
terms through the dropped cotangent. Inlining the primal in the forward rule corrects
this, and `jacrev(jacrev(...))` then agrees with plain autodiff to 1e-15. Second,
independently of the scale work, `jax.hessian` (forward-over-reverse) produces an
asymmetric Hessian on this stack even for the plain-autodiff path (off-diagonal 0.566 vs
0.855 on the diagnostic problem), while reverse-over-reverse matches central finite
differences of the gradient to 8 digits at three step sizes. `laplace_inverse_mass`, the
only forward-mode consumer in the package, had been symmetrizing a slightly wrong matrix
since joint inference was added. It now uses reverse-over-reverse (math.md §4.5). The
mass matrix is a preconditioner, so posteriors were not biased. Warmup was tuned from a
mildly wrong curvature estimate.

### GPU consequences

The hot path now consists of vmapped dense convolution-like passes, contiguous dynamic
slices, and one 50-step scan with large per-step work, all GPU-native. The
`probe_chunk`/`remat` tuning was removed with probing. The remaining GPU-specific
bottleneck is chain latency in the sequential block Cholesky/Takahashi scans (~800 steps
of 513² work at the design target). The remaining options are the associative-scan
(parallel-prefix) factorization that removes it, a custom-VJP band→block packing, a fully
analytic assembly VJP, and opt-in mixed precision. As a projection, not a measurement, the
design-target gradient takes ~0.5–1.5 s on one A100-class device and a converged
design-target posterior tens of minutes. The earlier 1–2 h projection remains the
conservative bound.

---

## Memory pass and a grid-boundary defect (2026-08-12)

After the speedup pass the design target was fast, but its gradient did not fit in
memory: XLA `memory_analysis()` of the compiled executables (buffer assignment without
allocation) gave 34.0 GB against 32 GB of RAM.

### Memory breakdown (design target: 203,440 model px, SB2, 50 epochs, p = 513)

| stage | GB | outcome |
|---|---|---|
| `G` pre-pass, `vmap`ped over all 50 epochs | ~9 | `vmap` batches every intermediate of the chain (H, the two kernel stages), not only the 4.5 GB result |
| band tensor + its cotangent | 6.2 | unchanged (next candidate) |
| `bt` + Cholesky factor | 6.2 | unchanged (both live) |
| selected inverse (`s_diag`, `s_sub`) | 3.1 | **removed**: fused into the cotangent |
| `_pack_band` gather indices/masks, stacked over K blocks | ~5 | **removed**: hoisted + rematerialized |
| prior block-tridiagonal factor | 0.8 | **removed**: scalar recursion |

### Four exact reductions

1. **Fuse the Takahashi sweep into the cotangent** (`solver.selected_inverse_cotangent`).
   Each Σ block is contracted against `d`, `u` at the step that produces it, so
   the `2K − 1` selected-inverse blocks and the outer-product temporaries are never
   materialized. `selected_inverse_blocks` remains as the test oracle.
2. **Batch the `G` pre-pass over epochs** (`epoch_chunk`). Because `G` is
   velocity-independent it is computed once per epoch either way, so any
   batching costs exactly one extra `G` pass in the rematerialized backward, and
   the size matters only for `vmap` width. By default the whole pre-pass is hoisted
   below ~1 GB (small and acceptance-test-scale problems are unaffected) and otherwise
   batched to ~0.5 GB.
3. **Prior determinant by scalar pentadiagonal recursion**
   (`assembly.prior_logdet`) instead of factorizing a bandwidth-2 matrix as
   6,358 dense 64×64 blocks.
4. **Hoist `_pack_band`'s gather indices** out of the `lax.map` body (the band
   coordinates depend only on the within-block (row, col), never on the block
   counter) and rematerialize the body, so that reverse mode no longer stacks (B, B)
   index and mask arrays over all K iterations.

| n (model px) | eval before → after | ∇ before → after |
|---|---|---|
| 31,734 | 2.93 → 2.94 GB | 5.02 → **4.00 GB** |
| 74,322 | 7.04 → **4.86 GB** | 11.92 → **11.47 GB** |
| 135,052 | 12.0 → **7.83 GB** | 16.64 → **14.37 GB** |
| **203,440 (design target)** | 20.64 → **11.06 GB** | 34.00 → **18.24 GB** |

Log-likelihoods, gradients and Hessians are unchanged. The equivalences are
regression-tested against the implementations they replaced (blocked prior determinant,
unfused selected inverse, unbatched pre-pass).

On the same desktop with the same seeds, the pass also reduced the wall time at the
design target:

| n (model px) | eval, before → after | ∇, before → after |
|---|---|---|
| 31,734 | 3.0 → **2.82 s** | 10.6 → 11.22 s |
| 74,322 | 8.0 → **6.95 s** | 24.9 → 30.67 s |
| 135,052 | 14.5 → 14.90 s | 56.5 → 59.53 s |
| **203,440 (design target)** | 26.0 → **22.16 s** | 111.3 → **87.43 s** |

The middle rows' gradients are slower by 5–23%, because of the batched pre-pass's extra
backward `G` pass, incurred where memory was not the binding constraint. At the design
target, which previously did not fit, halving the working set reduced the time because
the gradient had been thrashing against RAM. Raising `epoch_chunk` to the epoch count on
a machine with spare memory (or on GPU) recovers the lost time.

### Grid-boundary defect in the band assembly

Re-deriving the band layout exposed a correctness defect in the new assembly.
`G = Kᵀ(RᵀW′R)K` is built as a band image. `H` is exactly zero outside the model grid,
but the LSF convolution spreads in-grid entries outward, writing band entries at column
indices that correspond to no grid pixel. The T-sandwich reads those entries whenever an
epoch's shift places a component's support against a grid edge, where `T(δ)` has no row
and the contribution should be zero.

The defect occurs when the data-coverage margin, in model pixels, is smaller than the LSF
kernel radius. Band assembly was compared with probing, dense and entrywise (probing is
the symmetric reference, and only the column side was affected, so asymmetry identifies
the defect):

| coverage margin (model px) | kernel radius | max relative entry error | Δ log L |
|---|---|---|---|
| ~24 | 6 | 6.4e-15 | 2.7e-15 |
| ~8 | 6 | 6.4e-15 | 0 |
| ~4 | 6 | 6.4e-04 | 1.8e-07 |
| **0** | **6** | **6.8e-02** (asymmetry 6.8e-02) | **−57 nats** |
| 19 | 34 | 6.9e-04 | 0.16 nats |

In the last row, at a fixed grid, fitting a wider LSF is enough to trigger the defect. A
margin of zero is a usual configuration: it follows from choosing a model grid narrower
than the observed range to fit a sub-region, the documented usage. Every earlier fixture
had a margin larger than the kernel radius, so the weights were zero where the defect
occurs and 174 tests passed despite it. The largest row of `scripts/m5_scale_bench.py`
was about one pixel from the boundary.

The fix masks the out-of-grid columns of `G` at the source (one static boolean per
group), and the margin-0 case then agrees to 5.7e-15 with asymmetry 2.9e-16. Two fixtures
cover it, `edge_covered` in the equivalence set and a dedicated
model-grid-inside-the-data case. The equivalence check gained an entrywise dense
comparison and an asymmetry assertion, because the log-determinant and solve it
previously relied on average out a boundary defect, which at the 0.3 Å margin put it
below a 1e-11 scalar threshold.

### Two further silent defects

- **Gradients through the Cholesky factor were identically zero.** `_solve_stage`
  returned the factor, but its closed-form reverse rule cannot propagate a cotangent
  on it (doing so is the reverse pass through the factorization that the rule exists to
  avoid). Anything differentiating `spectra_std` or `draw_spectra` therefore received
  zero with no error. `MarginalResult` now stores the precision and rebuilds the factor
  outside the custom boundary, where plain autodiff applies. The cost is one extra block
  Cholesky, only for callers that request the factor, which the sampling hot path never
  does.
- **A few wide native pixels set the solver bandwidth without warning.** `row_support`
  is a max over native rows, and it determines a cost quadratic in the block size. In
  observed spectra a wide row usually means samples were deleted (telluric window, order
  or chip gap): pixel edges are at midpoints, so each of the two bracketing pixels
  absorbs half the gap. `build_problem` now warns, names the pixel, and states the remedy
  (mask with `ivar = 0`, or split into separate instrument labels).

### Remaining memory use

The band tensor and its cotangent (6.2 GB) still store both triangles of a
symmetric matrix, and `bt` and its factor (6.2 GB) are both live across the
Cholesky. The next options are folding the band to one triangle and assembling directly
into block storage, so that the band tensor is never stored. Neither is needed to
run the design target, which has ~13 GB of spare memory on this machine.

## HR 6819: the first observed dataset (2026-08-12)

The first observed dataset is the 51 public FEROS exposures of HR 6819
(ESO 073.D-0274(A), PI Rivinius, 153 MB, anonymous), the data used by every published
analysis of the system.

### Data properties: expected and delivered

| | expected | delivered |
|---|---|---|
| continuum | flux ~ 1 | `CONTNORM = False`; raw merged-echelle ADU, response falling **20×** over 3850–4750 Å, negative below ~3830 Å |
| uncertainties | `ivar > 0` | `ERR` column **all NaN** ("Error spectrum not available") |
| wavelength grid | one per instrument | 0.03 Å step shared, but start wavelengths spread over 0.78 Å and lengths 189621–189653, giving **28 distinct grids** |
| frame | declared | `SPECSYS = BARYCENT`, correction in `ESO DRS BARYCORR` (−25.13 to +16.12 km/s) |
| time | BJD_TDB mid-exposure | `TMID` = MJD(UTC), in the extension header, not the primary |

### Five defects found on the observed data

1. **A NaN at a zero-weight pixel made the whole likelihood `nan`.** `data.py`
   documents that a masked pixel's flux "is never read", but `build_problem` formed
   `z = flux − r·base` unmasked and every consumer multiplies by `w`, so
   `0 · nan = nan`. `normalize` writes such pixels wherever the fitted continuum
   approaches zero. The log-likelihood is identical before and after the fix when
   the masked block holds `nan`, `±inf`, or `1e300`.
2. **Per-exposure grids were rejected.** Grouping is now by (instrument, grid). The
   LSF is still keyed by instrument, so `lsf_sigma_v` has one entry per instrument,
   not 28.
3. **`prior_logdet` returned `nan` below `eta/tau ≈ 1e-13`**, which unbounded ML-II
   can reach, from an unguarded `sqrt` of a difference of like-sized terms.
4. **The row-support warning reported the `int64` minimum as its median** whenever
   more than half an epoch lay outside the model grid. Rows untouched by the rebin
   operator held a sentinel and were not excluded.
5. **A region disjoint from the model grid failed with "empty rebin operator"**,
   with no indication of which of the two ranges was wrong.

### Continuum fit in log flux

A curvature penalty applied to the flux cannot follow a multiplicative response.
On one exposure over 3850–4750 Å, normalizing with a 150 Å linear-space
smoother left the 97th percentile of the normalized flux at 0.55–0.63 in the
worst 50 Å bins, a 40% error. The fit is therefore made to `log(flux)`, where a
pure exponential is a straight line and straight lines are in the penalty's
nullspace:

| smoothing scale | p97 of normalized flux, per 50 Å bin, 3850–4750 Å |
|---|---|
| 80 Å | 1.006 – 1.010 |
| 150 Å | 1.007 – 1.011 |

The result is flat across the whole 20× gradient and insensitive to the
smoothing scale.

The second part of the fix is the knot basis. A per-pixel Whittaker smoother needs
`λ ≈ (L_px/2π)^4`. At the 5000–10000 pixel smoothing lengths that a merged echelle
spectrum requires, this is `λ ~ 10¹²`, the weight term is lost to rounding, and
`solveh_banded` fails with "leading minor not positive definite". Eight knots per
smoothing length keep `λ ≈ 2.6` at any requested scale.

### Barycentric sign convention: telluric check

No test compared albireo's `v_bary` convention with an external standard. The telluric
O₂ A band (7595–7660 Å) was cross-correlated across epochs spanning 55 km/s of correction:

| | rms residual |
|---|---|
| telluric shift = **+BARYCORR** | **0.138 km/s** |
| telluric shift = −BARYCORR | 59.3 km/s |

The slope is 0.9993, so `frame="barycentric"` with `v_bary = ESO DRS BARYCORR` is
correct. The 0.14 km/s floor is CCF precision plus water-vapour variability.
Independently, astropy's correction agrees with the pipeline's keyword to 0.017 km/s.

### Configuration for the science run

The window is 4380–4600 Å (He I 4388/4471, Mg II 4481, Si III 4552/4568/4575), with lines
photospheric in both components, no Balmer core, no variable disc emission, and the
nearest telluric band 1200 Å away. After `share_wavelength_grid` (residual relabelling
0.007 km/s, 1/300 of a pixel) the 28 groups reduce to 1.

| | |
|---|---|
| epochs / native pixels | 51 / 373,983 (100.0% good) |
| model grid | 9,938 px, 4378.45–4601.65 Å, dv = 1.50 km/s |
| operator groups | 1 |
| row support / kernel radius | 3 / 8 |
| half-bandwidth `b_nat`, `p` | 81, 163 |
| marginal log-likelihood eval | 0.5 s (after a 1.0 s compile) |

### Fit results and systematic errors

The fit was MAP + ML-II from a conjunction-phase scan: 120 L-BFGS steps, 2820 s, peak RSS
2.6 GB. The gradient norm plateaued near 4×10² and oscillated, because `run_map`'s
absolute `tol` is unreachable at 3.7×10⁵ good pixels. A `callback` allows convergence to
be judged from the parameters instead of the flag.

The marginal likelihood was profiled around the MAP in two independent windows:

| | A: 4380–4600 Å | B: 4120–4330 Å | Klement et al. 2025 |
|---|---|---|---|
| lines | He I 4388/4471, Mg II 4481, Si III 4552/68/75 | He I 4144/4169, Si II, Fe II | — |
| period [d] | 40.36583 ± 0.00045 | 40.37022 ± 0.00065 | 40.3261 ± 0.0013 |
| K<sub>pre-sd</sub> [km/s] | 63.314 ± 0.013 | 63.724 ± 0.019 | 61.15 ± 0.88 |
| K<sub>Be</sub> [km/s] | 1.985 ± 0.151 | 3.022 ± 0.153 | 3.90 ± 0.27 |
| eccentricity | 0.0302 | — | 0.0289 ± 0.0058 |
| whitened residual sd | 1.674 | 1.403 | 1 if calibrated |

The result is useful, but the orbit is not publishable:

* The eccentricity agrees to 0.2σ: 0.0302 against 0.0289 ± 0.0058, for a nearly circular
  orbit, from spectra alone.
* The quoted ± are statistical only and are too small by at least an order of magnitude.
  The two windows differ by 0.0044 d in period (5.6σ of their combined internal errors) and
  0.41 km/s in K<sub>pre-sd</sub> (17.8σ). The window-to-window scatter, not the
  likelihood curvature, is the lower bound on the error bar.
* The residual scatter, 1.4–1.7× the assumed noise, indicates unmodelled structure. In
  rough order of plausibility, the candidate causes are the pipeline's resampling of
  these spectra onto a common step (the diagonal `ivar` model then understates the
  uncertainties by construction), per-epoch continuum residuals, the Gaussian
  approximation to FEROS's LSF, and the Be star's disc emission, which violates the
  one-static-spectrum-per-component assumption over a 135-day baseline.
* K<sub>pre-sd</sub> is 3.5–4% above the literature value in both windows. The sign is
  as expected physically: the published values come from cross-correlation and Gaussian
  line fits, which blend the sharp lines with the Be star's broad, nearly stationary
  ones and are therefore biased toward the systemic velocity. Deblending should raise K.
  This run does not test that hypothesis.
* K<sub>Be</sub> is detected but not measured. The profile has a single well-defined
  peak, 83 nats above K = 0 in window A, but the two windows give 1.99 and 3.02 against a
  literature 3.90. At v sin i ≈ 200 km/s the Be star's reflex motion is ~1/50 of a line
  width, the unattributable regime of `math.md` §5.1, and its recovered spectrum is
  prior-dominated.

NUTS would return the same underestimated width around the same systematics-limited
point. The run first needs a noise model with a fitted inflation factor, a wider window,
and a check of whether the period offset persists under a per-epoch continuum treatment.

---

## The jitter site and its effect on the HR 6819 orbit (2026-08-12)

The run above used its estimated `ivar` as given and reported a residual scatter of
1.4–1.7 as a caveat. `forward.with_jitter` and the `log_jitter` θ site add a per-epoch
noise-inflation factor.

### Shared jitter: profiled α and the effective number of parameters

A single shared α was profiled at the previous MAP and compared with the standard
deviation of the whitened residuals (the naive estimator):

| | window A | window B |
|---|---|---|
| weighted pixels `N` | 373,813 | 356,928 |
| residual sd (the naive estimator) | 1.6743 | 1.4030 |
| profiled `α̂` | **1.6807** | **1.4088** |
| implied `p_eff = N[1 − (sd/α̂)²]` | **2,843** | **2,930** |
| model pixels `n_comp · n_pix` | 19,876 | 20,160 |
| resolution elements (FWHM = 4.16 px) | 4,779 | 4,846 |

The correction has the predicted sign (`math.md` §3.2a: `α̂² = χ²/(N − p_eff)`,
not `χ²/N`), but here it is only 0.4%, because `p_eff` is not the model pixel count. At
`dv = 1.5` km/s the grid oversamples FEROS by 4.2×, and the ML-II smoothness prior
constrains the spectra further, so of ~20,000 nominal spectral parameters only ~2,900 are
data-determined, roughly 60% of the resolution-element count. Inverting the two
estimators is an inexpensive route to `p_eff`, which is otherwise awkward to obtain. In
the `tests/test_jitter.py` fixture, built with a weak prior, the same inversion gives
`p_eff/N = 0.09` and the naive estimator is 4.6% low.

Per-epoch factors gain much more than one shared factor: +19,763 nats (A) and
+10,020 nats (B) over the best shared α. The exposures differ in quality: α ranges over
1.11–3.61 in window A, so the worst exposure has 1/13 of the weight the `ERR`-free
DER_SNR estimate would have given it.

### Per-epoch jitter: effect on the residuals and the orbit

A joint MAP over orbit, hyperparameters and 51 per-epoch jitters ran for 70 L-BFGS steps
(~380 s per window), with each window fitted independently:

| | A, no jitter | A, jitter | B, no jitter | B, jitter | Klement et al. 2025 |
|---|---|---|---|---|---|
| period [d] | 40.36583 ± 0.00045 | **40.44429 ± 0.00067** | 40.37022 ± 0.00065 | **40.42979 ± 0.00088** | 40.3261 ± 0.0013 |
| K<sub>pre-sd</sub> [km/s] | 63.314 ± 0.013 | **63.074 ± 0.022** | 63.724 ± 0.019 | **63.400 ± 0.024** | 61.15 ± 0.88 |
| K<sub>Be</sub> [km/s] | 1.985 ± 0.151 | **1.450 ± 0.209** | 3.022 ± 0.153 | **2.658 ± 0.248** | 3.90 ± 0.27 |
| eccentricity | 0.0302 | **0.0241** | — | **0.0213** | 0.0289 ± 0.0058 |
| whitened residual sd | 1.674 | **0.997** | 1.403 | **0.997** | 1 if calibrated |

The noise model is now self-consistent, with residual sd 0.997 in both windows. Of the
comparisons below, the two semi-amplitude agreements between windows improved and the
other three worsened:

| | no jitter | with jitter |
|---|---|---|
| window A vs B, period | 5.6 × combined formal σ | **13.1 ×** |
| window A vs B, K<sub>pre-sd</sub> | 17.8 × | 10.0 × |
| window A vs B, K<sub>Be</sub> | 4.8 × | 3.7 × |
| period vs literature (A) | 28.9 σ | **80.7 σ** |
| eccentricity vs literature (A) | 0.2 σ | 0.8 σ |

The error bars grew by about α, as expected (1.3–1.7×). The central values moved much
further: the period shifted by 0.078 d, which is 174× the no-jitter formal error on the
same window, and away from the published value.

### Cause of the period shift under jitter

The reweighting moved the optimum, and the optimizer did not fail. Both parameter vectors
were evaluated under both weightings:

| | weights α = 1 | weights α = MAP |
|---|---|---|
| θ from the no-jitter fit | **1,350,406** | 1,514,430 |
| θ from the jittered fit | 1,339,784 | **1,518,265** |

Each has the higher log-likelihood under its own weights, by 10,622 and 3,835 nats
respectively, so both fits are correct, each for its own objective. A period scan under
the jittered weights shows structure far wider than the surface's curvature. From the
no-jitter θ the conditional optimum is 40.3600 ± 0.0007 and from the jittered θ it is
40.4442 ± 0.0007, two optima 125 σ apart, with the second higher.

The cause is which exposures were downweighted. Within window A,
`corr(α, phase along the baseline) = −0.25`: the noisiest exposures are concentrated
early, with four of the worst five below phase 0.35 of the 134.7-day baseline.
Downweighting one end of the baseline weakens the period constraint there, and a period
fit pivots about the weighted centre of its data, which the reweighting moved from phase
0.581 to 0.605. Accordingly, the two solutions agree on a conjunction at BJD 2453221.7
(phase 0.615, within 1.4 d of that weighted centroid) and diverge on either side of it.

### Conclusions on the jitter site

* The jitter site is exact: jitter α is bit-equivalent to supplying `ivar/α²`. Its
  profiled value is the degrees-of-freedom (dof) corrected estimate, and it replaces a
  residual excess of 1.67× reported as a caveat with a fitted parameter.
* A jitter does not correct correlated residuals, because a rescaled diagonal noise model
  is still diagonal. Here it whitened the residual scale, left the source of the residual
  structure unmodelled, and moved the period by 174 formal σ.
* Two defensible noise models, fitted to the same data in the same window, disagree by far
  more than either one's stated error, so the noise model selects the optimum. The spread
  across independent windows and across defensible noise models should be quoted with any
  formal error.
* The eccentricity remains consistent with the literature, but less closely: 0.0241 and
  0.0213 against 0.0289 ± 0.0058, i.e. 0.8σ and 1.3σ, where the no-jitter run gave 0.2σ.
  The 0.2σ agreement was fortuitous.

## The response site and the continuum test (2026-08-12)

Per-epoch continuum residuals were a leading candidate for the 1.4–1.7× residual excess
on HR 6819. The multiplicative response coefficients, previously fixed at build time, are
now a θ site, and fitting them rules the continuum out.

### Exact response substitution

The response enters the targets ``z = y − r(R·1)`` and the sandwich weights ``w r²``, not
only the forward operator. The substitution is exact and inexpensive because ``R·1`` (the
rebinned unit continuum, stored per group) is response-independent.
``z_new = z_old + (r_old − r_new)·R·1`` rebuilds the target without the raw fluxes,
re-masked so that the ``0·nan`` defect found on HR 6819 cannot recur, and the
``Σ log w`` term is unchanged because the noise is defined on the data (math.md §7.5).
The traced Clenshaw recurrence matches ``np.polynomial.chebyshev.chebval`` operation for
operation, so `with_response` equals a fresh ``build_problem``, with ``r`` bitwise
identical and the marginal to rtol 1e-12 (`tests/test_response.py`).

### Closed loop (10 epochs, order 2, injected c ~ N(0, 0.03), SNR 130)

A joint MAP over orbit, hyperparameters and 30 response coefficients gave a
difference-mode error rms of 0.0020 for an injected coefficient rms of 0.0343, K errors of
+0.21% / −0.10%, and a fitted response 29,938 nats above the unit response at the same
orbit. The epoch-shared mode is returned at its zero-centered prior, not at the injected
value (c₀ error −0.069 against a 0.05 prior σ), which is §5's response-to-broad-features
degeneracy. The test asserts the common mode at prior scale, since a tighter assertion
would test the prior and not the data.

### HR 6819 with a fitted response

`scripts/hr6819_response_run.py` fitted both windows with 150 L-BFGS steps per
configuration, the response fits warm-started from the baseline MAP with order 2 per
epoch (153 coefficients) and prior N(0, 0.02²). Uncertainties are conditional-orbit
Laplace (nuisances at MAP), computed identically for all four fits. They are ~2× the
formal errors recorded above, which were obtained differently, and this does not affect
the comparisons below.

| | A: baseline | A: response | B: baseline | B: response |
|---|---|---|---|---|
| period [d] | 40.36566 ± 0.00099 | 40.36606 ± 0.00099 | 40.36091 ± 0.00140 | 40.36069 ± 0.00140 |
| K<sub>pre-sd</sub> [km/s] | 63.308 ± 0.015 | 63.308 ± 0.015 | 63.575 ± 0.021 | 63.575 ± 0.021 |
| K<sub>Be</sub> [km/s] | 1.928 ± 0.189 | 1.928 ± 0.193 | 2.946 ± 0.175 | 2.947 ± 0.178 |
| eccentricity | 0.0302 | 0.0301 | 0.0240 | 0.0240 |
| whitened residual sd | 1.674 | **1.668** | 1.401 | **1.394** |
| Δ log-likelihood | — | **+4,100** | — | **+3,926** |
| fitted response rms | — | 0.0044 | — | 0.0011 |
| … difference mode | — | 0.0005 | — | 0.0005 |

* The site works, and the continuum was already accurate. Coefficients of a few per mil
  absorb thousands of nats of epoch-structured signal, with epoch-to-epoch differences of
  5×10⁻⁴ rms in both windows. The log-space knot fit of `preprocess.normalize` had left
  half a per mil of per-epoch continuum error unmodelled.
* The orbit is nearly unchanged. The period shifts by +0.0004 / −0.0002 d (0.4σ / 0.2σ of
  the formal error, against 174σ for the jitter site), K by < 0.001 km/s, the eccentricity
  by ≤ 0.0001, and the residual sd by 0.4–0.5%, so the excess scatter is not a continuum
  error. Window-to-window disagreement is unchanged: ΔP 2.8σ → 3.1σ,
  ΔK<sub>pre-sd</sub> 10.5σ → 10.4σ.
* The continuum is ruled out by measurement. The remaining candidates for the correlated
  residual are the pipeline's resampling (the diagonal ivar understates the uncertainties
  by construction), the Gaussian approximation to FEROS's LSF, and the Be star's variable
  disc emission. The next steps are a correlated-noise model and a wider window. The
  continuum treatment remains a minor correction, not a remedy.

Window A's baseline reproduces the earlier record to 0.0002 d. Window B's
uniform-procedure MAP is P = 40.36091, 0.0093 d below the 40.37022 recorded there and
6.6× the combined formal errors, with both runs converged (parameters stationary to
~0.0002 d over the final 20 steps). With the jitter shift (174σ) and the two optima of the
period scan (125σ apart), this is the third case in which this surface has optima far
outside their curvature widths, selected by the optimizer's path. Every comparison in the
table above is therefore between fits sharing one procedure.

## The AR(1) chain: effect on the residuals and the orbit (2026-08-12)

With the continuum ruled out, the pipeline's resampling correlations are the leading
candidate. They are modelled as an AR(1) chain per epoch,
`C = α²·D^(−1/2)·R_φ·D^(−1/2)` (math.md §1.4a), with φ a θ site shared across epochs
(a property of the resampling, not of one exposure) and fitted alongside the per-epoch
jitters. The model whitens the residuals in both moments without the jitter model's
period shift.

### Closed forms and the autocorrelation diagnostic

The correlation matrix `R_φ` has unit diagonal by construction, so heteroscedastic pixels
keep their supplied variances and the residual-sd diagnostic is insensitive to φ. The
diagnostic for φ is the lag-1 autocorrelation of the whitened residuals: ~φ under diagonal
whitening, ~0 under the chain whitener.

Masked pixels are treated exactly: a subset of a Markov chain is Markov, so a gap becomes
a single link with `ρ = φ^gap`. The gap is capped at build time (`ar1_max_gap=4`) and the
chain restarts beyond it, which at |φ| ≤ 0.9 discards ρ < 0.66⁴ ≈ 0.2 in the worst case
and ~1e-3 at the fitted values below. The precision stays tridiagonal with closed-form
`log det`, and the whitener is the innovation transform
`(ε_i − ρ_i·ε_prev)/√(1 − ρ_i²)`. All of this is tested against an independent dense
reference, the chain correlation matrix built from link products and inverted with
LAPACK. The marginal log-likelihood agrees to rtol 1e-10 with gaps and jitter composed,
`φ = 0` reproduces the diagonal model to rtol 1e-12, and gradients agree with finite
differences, including at φ = 0. `jnp.power` has a nan gradient at a zero base, so the
gap-1 links use φ directly.

The chain has two structural costs. The direct band assembly assumes diagonal weights, so
a correlated problem uses the probe path: 2p + 1 = 347 operator applications per
evaluation with plain reverse-mode gradients, ~15× the response-site per-step cost as
measured below. The tridiagonal band-sandwich extension was deferred until the AR(1)
model was adopted, and is built in the band-assembly section below. The chain also
couples pixels across masked gaps, so the solver bandwidth grows by a statically reserved
`ar_bandwidth_extra` (the declared-bandwidth convention; 5 and 6 model pixels on the
HR 6819 windows), enabled by an explicit `MarginalOrbitModel(ar1=True)`.

### Closed loop: joint recovery of φ and α

At acceptance-test scale (10 epochs, SNR 130), both miscalibrations were injected at once:
correlation φ = 0.45 and a supplied `ivar` overstated by α² = 1.5²:

| | injected | recovered |
|---|---|---|
| φ | 0.45 | **0.4493** |
| α | 1.5 | **1.4868** |
| K errors | — | −0.05% / −0.31% |
| chain-whitened residual sd, lag-1 | 1, 0 | 0.944, −0.077 |
| same residuals, diagonal whitener: lag-1 | φ ≈ 0.45 | **+0.395** |

The 0.944 is not a miscalibration: residuals about the fitted spectra are low by
`√(1 − p_eff/N)` (math.md §3.2a, the dof effect of the jitter section; p_eff/N ≈ 0.11 at
this scale), and the marginal's own α̂ is dof-corrected. On the identical residual vectors
of the last two rows, the diagonal whitener retains the injected correlation and the
chain whitener removes it.

### HR 6819 with the chain noise model

The uniform procedure of the response-site fits was used (conjunction scan, literature
initialization, 150 L-BFGS steps), with θ = orbit + hyperparameters + 51 per-epoch
jitters + shared φ. The probe path took ~53–56 s/step (8,369 / 7,948 s per window)
against ~3.6–4.2 s/step for those fits.

| | A: baseline | A: jitter | A: AR(1) | B: baseline | B: jitter | B: AR(1) |
|---|---|---|---|---|---|---|
| period [d] | 40.36566 | 40.44429 | **40.37115** | 40.36091 | 40.42979 | **40.36956** |
| K<sub>pre-sd</sub> [km/s] | 63.308 | 63.074 | **63.242** | 63.575 | 63.400 | **63.518** |
| K<sub>Be</sub> [km/s] | 1.928 | 1.450 | **2.446** | 2.946 | 2.658 | **3.756** |
| eccentricity | 0.0302 | 0.0241 | **0.0273** | 0.0240 | 0.0213 | **0.0228** |
| φ̂ | — | — | **+0.801** | — | — | **+0.694** |
| α̂ range (median) | — | 1.11–3.61 | 1.55–1.93 (1.66) | — | — | 1.27–1.58 (1.40) |
| whitened residual sd | 1.674 | 0.997 | **0.997** | 1.401 | 0.997 | **0.997** |
| whitened residual lag-1 | — | — | **+0.041** | — | — | **+0.012** |
| … diagonal whitener, lag-1 | — | — | +0.797 | — | — | +0.688 |

(Klement et al. 2025: P 40.3261 ± 0.0013, K 61.15 ± 0.88, K_Be 3.90 ± 0.27,
e 0.0289 ± 0.0058.)

* The noise model is self-consistent in both moments: both windows have sd 0.997 with
  lag-1 +0.041 and +0.012, the first fits in this campaign to do so (the jitter corrected
  the scale and left the structure, and the response site corrected neither). As a check,
  the same residuals under the diagonal whitener have lag-1 +0.797 and +0.688, which is φ̂
  (+0.801, +0.694) to two decimals. In ML-II terms, window A's chain model is ~1.7×10⁵
  nats above the diagonal-jitter model (1,691,463 vs the 1,518,265 recorded at that
  model's own MAP): the correlation term accounts for most of the miscalibration.
* The jitter model's period shift does not recur. Under the chain the per-epoch jitters
  narrow from 1.11–3.61 to 1.55–1.93, and their medians (1.66 and 1.40) are close to the
  earlier residual sds (1.674, 1.403). The diagonal jitters were fitting correlated
  structure, epoch by epoch, as per-exposure scale, and the epochs where they over-fitted
  it were the ones whose downweighting moved the period. Modelled as correlation, the
  excess is roughly uniform across epochs, as the resampling hypothesis predicts for a
  pipeline property, and the period is within 0.006/0.009 d of the diagonal baselines
  instead of 0.08 d away.
* The two windows agree better in period: ΔP is 0.00475 d at the baseline and 0.00159 d
  under the chain, 3.0× closer, where the jitter model widened it to 0.0145 d. The
  K<sub>pre-sd</sub> spread is nearly unchanged (0.267 → 0.276 km/s). This is the first
  noise model to improve the agreement between the windows, the available internal
  evidence that the chain describes these data more accurately.
* K<sub>Be</sub> moves toward the literature and remains unmeasured: 1.93 → 2.45 (A) and
  2.95 → 3.76 (B), against 3.90 ± 0.27, so window B is now within 1σ of Klement et al.
  The A–B spread grew (1.02 → 1.31 km/s) and A's value was still changing at step 150.
  A noise model does not resolve the Be star's ~1/50-linewidth reflex (math.md §5.1's
  unattributable regime).
* The period offset from the literature persists under a third noise model: 40.3712 and
  40.3696 against 40.3261, a difference of 0.044 d, marginally larger than at the
  baseline. Measurement rules out the continuum, the noise scale and the pixel
  correlation as its cause. The remaining candidates are the Gaussian approximation to
  FEROS's LSF, the Be disc's variability, and the published CCF analysis, which blends
  the components this model separates and cannot be tested here. φ̂ = 0.7–0.8 sets the
  scale by which the first fit understated its uncertainties: at these correlations a
  diagonal model overcounts low-frequency information by (1+φ)/(1−φ) ≈ 5.5–9×, which is
  why formal errors of ±0.0005 d accompanied window disagreements of 0.005 d.

## The numpyro path: the problem as a traced argument (2026-08-12)

`MarginalOrbitModel.marginal` passes the `Problem` pytree to `jax.jit` as an argument,
because closure-captured arrays are embedded in the graph as constants. XLA then
evaluates every θ-independent subgraph over them at compile time, at a cost in
compile-time memory (~80 GB at the design target when first measured). The numpyro path
did not do this: the model closure from `MarginalOrbitModel.model()` captured
`self.problem`, so `run_map`'s jitted L-BFGS step and the NUTS sample loop both compiled
with the problem embedded. The fix uses numpyro's own mechanism for this case:

* the model takes the base problem as an optional argument and exposes it through a
  `model_args` attribute on the returned closure;
* `run_map` and `laplace_inverse_mass` build the potential with
  `initialize_model(..., dynamic_args=True, model_args=...)`. Since 2026-10-21 they build it
  with numpyro's `get_potential_fn(..., dynamic_args=True)`, from the supports that an
  abstract trace of the model gives, and use `initialize_model` only where that trace does
  not apply. The model arguments are traced as before;
* `run_nuts` runs `MCMC(..., jit_model_args=True)`, which regenerates the potential from
  the traced arguments inside the jitted sample loop (`hmc.py`'s `_potential_fn_gen`).

Existing call sites need no change (the runners resolve `model_args` as explicit
argument > model attribute > none). Calling the model with no argument, as plain numpyro
utilities such as `log_density` do, uses the closure, which is correct but incurs the
compile-time cost at scale. `model_args=()` selects that path explicitly.

### Cost of the numpyro potential: compile time, memory and run time

`scripts/d32_model_args_bench.py` timed value+grad of the numpyro potential (the graph
that L-BFGS and NUTS compile) on the m5-ladder SB2 (50 epochs, p = 513), CPU, with one
process per cell (the peak-working-set counter is monotone) and a single run per cell:

| | 31,734 px, arg | 31,734 px, closure | 74,322 px, arg | 74,322 px, closure |
|---|---|---|---|---|
| compile | **0.8 s** | 20.9 s | **0.8 s** | 10.8 s |
| constants embedded in the executable | 0.02 GiB | **1.99 GiB** | 0.04 GiB | 0.04 GiB |
| process peak during compile | +0.00 GiB | **+1.35 GiB** | +0.00 GiB | +0.00 GiB |
| value+grad runtime | 6.2 s | 5.9 s | 20.6 s | 19.0 s |
| potential, gradient | identical to all printed digits | ← | identical | ← |

During the closure builds XLA's slow-operation alarm identifies the mechanism, on the
predicted instructions: "Constant folding an instruction is taking > 1s:
%scatter-add.342 = f64[50,126936] scatter(...)". These are θ-independent weight/response
subgraphs evaluated at compile time, at 50 × native-pixels scale.

Two qualifications apply:

* The memory cost depends on XLA's folding heuristics. At 31.7k px XLA folded ~2 GiB of
  derived constants into the executable. At 74.3k px its folding guards skipped the
  largest folds, so the memory cost did not occur while the compile-time cost (13×)
  remained. Whether it recurs at a given scale depends on XLA's internal thresholds and
  version, and passing the problem as an argument removes that dependence.
* Folded constants are marginally faster at runtime (5.9 vs 6.2 s at row 0), the
  trade-off XLA is designed to make. At survey scale it is the wrong one: the same
  mechanism costs tens of GB at the design target, and a NUTS warmup recompiling per
  mass-matrix window would repeat the folding.

### Regression tests (`tests/test_inference.py`)

* `test_potential_with_model_args_embeds_no_problem_constants` asserts on the jaxpr
  consts in both directions: nothing problem-sized with the problem as an argument, and
  problem-sized constants in the closure build, which confirms that the check detects
  them.
* `test_run_map_closure_and_argument_paths_agree` (float tolerance, different graphs) and
  `test_laplace_closure_and_argument_paths_agree` compare the two paths. The Laplace
  comparison was exact while the Hessian was evaluated operation by operation. Since
  2026-10-21 both paths compile it, as two different graphs, and they agree to about 1e-7
  relative (1.1e-12 at most on entries of order 1e-5), the rounding of two compiled graphs
  amplified by the inversion.
* The NUTS acceptance test now runs through `jit_model_args=True` by default, so it also
  regression-tests the traced sample loop.

## Band assembly with correlated noise (2026-08-12)

The AR(1) fits above ran on the probe path at ~15× the response-site per-step cost. AR(1)
is the only noise model that whitens both moments and the first to bring the two windows
into closer agreement, so the tridiagonal band-sandwich extension was built. The next
step, a wider window, also cannot run on the probe path, whose gradient peaked at
23.7 GiB at the current window scale on a 32 GB machine.

### The extension

The only stage of the direct band assembly that assumed diagonal noise is the innermost
sandwich `H = RᵀW′R`. The chain adds one symmetric cross-row term per link,
`−c·√(wₙw_p)·rₙr_p·(RₙᵀR_p + R_pᵀRₙ)`, and re-weights the diagonal by the chain
diagonal `1 + Σ a` (math.md §4.5a). Both use the mechanism that already handles the
diagonal. A second set of static pair tables (`operators.rebin_link_pair_tables`), built
at `build_problem` time over the union of links realized in any epoch, is consumed by one
extra `segment_sum` per epoch whose traced weights depend on φ, α and r. Because masks
differ by epoch, a per-epoch gap test selects each epoch's own links from the shared
tables. `H` widens by the group's static `ar_step`, which is the `ar_bandwidth_extra`
the bandwidth reservation already declared. All later stages are unchanged: the LSF
convolutions, the T-sandwich, the band accumulation, the chunking, and the custom-VJP
solve operate on a slightly wider velocity-independent band image. The likelihood now
always auto-selects `"band"`, and probing remains the reference implementation and the
`validate` oracle.

Exactness is preserved: the dense-LAPACK reference test (gaps + jitter composed) passes on
the band path at the same rtol 1e-10, band = probe at rtol 1e-12 with ∂/∂φ agreeing to
1e-9, and `epoch_chunk` batching leaves the result unchanged. The AR weight tuple
(diagonal, link, gap table) is padded and sliced together, which a test asserts because a
batched run that dropped link terms would fail silently.

### Correlated marginal at HR-window scale: timing and memory

`scripts/d35_ar1_band_bench.py` used 51 epochs, 9,796 model px, 367,200 native px and
half-bandwidth 85 on CPU, with one assembly path per process (the peak-working-set counter
is monotone). Gradients are in velocities, φ and the jitter, i.e. one L-BFGS step's work:

| | probe path | band path | ratio |
|---|---|---|---|
| eval, steady | 5.10 s | **0.71 s** | 7.2× |
| value+grad, steady | 58.83 s | **3.07 s** | **19.2×** |
| eval peak working set | 11.34 GiB | **1.14 GiB** | 9.9× |
| grad peak working set | 23.69 GiB | **1.85 GiB** | **12.8×** |
| log-likelihood, gradients | 1165077.330 | identical to all printed digits | — |

The gradient ratio exceeds the eval ratio, as in the first speedup pass: the band path's
solve stage has the closed-form custom VJP, while the probe path uses plain reverse mode
through 2p + 1 = 347 operator applications. At 1.85 GiB the wider window fits in memory,
where 23.7 GiB was already close to the machine's limit.

### Window A refitted on the band path

`scripts/hr6819_ar1_run.py --windows A`, rerun with only the assembly changed, took 868 s
where the probe path took 8,369 (9.6× end-to-end, 5.8 vs 55.8 s/step). It converged to the
same optimum: log-likelihood 1,691,463.5 to the printed digit, φ̂ +0.801, P 40.37113 vs
40.37115 (0.02 formal σ), with α range 1.55–1.93 (median 1.66) and residual diagnostics
(chain sd/lag-1 0.997/+0.041, diagonal lag-1 +0.797) identical. K<sub>Be</sub> is 2.420
vs 2.446, a difference along the direction in which both runs were still moving at step
150, the flattest axis of the surface, and not a path discrepancy.

## One wide window: 4120–4600 Å, Hγ masked (2026-08-12)

Feasible only with the band assembly, `scripts/hr6819_wide_run.py` joins windows A and B
into a single fit of 22,169 model px and ~765k good native pixels, 2.26× window A,
including the 25 Å strip 4355–4380 not previously fitted. Hγ's core (4325–4355 Å) is
masked by `preprocess.mask_ranges`: ivar = 0 keeps the sampling regular, the AR(1) chain
restarts across the masked range (a gap beyond `ar1_max_gap`), and the bandwidth is
unchanged. The broad absorption wings, which are static stellar features, remain in the
fit. The noise model and procedure are those of the AR(1) configuration. The fit ran 200
L-BFGS steps in 2,447 s at 12.2 s/step, linear in pixels from the window A refit
(5.8 s/step at 0.44× the size). The probe path would have taken roughly 7 hours and
needed a ~50 GB gradient, which exceeds this machine's memory.

| | A: AR(1) | B: AR(1) | **wide: AR(1)** | Klement et al. 2025 |
|---|---|---|---|---|
| period [d] | 40.37115 | 40.36956 | **40.36750** | 40.3261 ± 0.0013 |
| K<sub>pre-sd</sub> [km/s] | 63.242 | 63.518 | **63.396** | 61.15 ± 0.88 |
| K<sub>Be</sub> [km/s] | 2.446 | 3.756 | **3.482** | 3.90 ± 0.27 |
| eccentricity | 0.0273 | 0.0228 | **0.0261** | 0.0289 ± 0.0058 |
| φ̂ | +0.801 | +0.694 | **+0.737** | — |
| α̂ range (median) | 1.55–1.93 (1.66) | 1.27–1.58 (1.40) | 1.46–1.86 (1.61) | — |
| whitened residual sd, lag-1 | 0.997, +0.041 | 0.997, +0.012 | **0.997, +0.019** | 1, 0 |
| … diagonal whitener, lag-1 | +0.797 | +0.688 | +0.731 | — |

* The noise model remains self-consistent at 2.3× the data: sd 0.997 with lag-1 +0.019,
  and the diagonal whitener gives +0.731 against φ̂ = +0.737. φ̂ and the α̂ range lie
  between the two single-window values, as expected of a pipeline property that varies
  mildly with wavelength.
* K<sub>Be</sub> moves toward the literature: 3.48 against 3.90 ± 0.27 (1.5σ), where
  window A alone gave 2.42. The ~1/50-linewidth reflex is the direction the data
  constrain least (math.md §5.1), and more lines in one joint fit constrain it better.
* The eccentricity is unchanged at 0.0261, 0.5σ from the published 0.0289 ± 0.0058.
* The period is below both single-window optima, 40.3675 against 40.3711/40.3696, and
  outside their interval. A joint fit is not an average of window MAPs (the cross-window
  coupling and the new pixels add information), and the multimodality noted above
  applies to any single optimum. The value moves toward the literature and remains
  0.041 d away.

The period offset from the literature persists in a fourth configuration. Across two
independent windows, three noise models, and one joint wide fit, P ∈ [40.3675, 40.3712],
internally consistent to 0.004 d, against a published 40.3261 ± 0.0013. K<sub>pre-sd</sub>
is 63.2–63.5, consistently 3.7–4% above the CCF value, in the direction deblending
predicts. Measurement rules out the continuum, the noise scale, the pixel correlation and
the window choice. The remaining candidates are the Gaussian approximation to FEROS's LSF
(a tabulated LSF is a banded-operator substitution, which the design provides for), the
Be disc's variability, and the blending in the published CCF analysis.

## Tabulated LSF: fitted σ(λ) and its effect on the orbit (2026-08-12)

The design reserved this extension (a tabulated LSF in v2, as a banded matrix with no
structural change). The kernel is now a per-pixel profile bank realized from per-anchor
kernels through static log-λ interpolation tables (`operators.convolve_varying`, exact
adjoint pair, arbitrary asymmetric banks accepted). The band assembly keeps its
structure, with scalar taps replaced by row-shifted profile columns and the second
sandwich application run against the band-transpose of the first (G = Kᵀ(KᵀH)ᵀ, by G's
symmetry, since only left applications broadcast on a row-major band image). Band, probe
and dense agree to rtol 1e-12/1e-10 under diagonal and AR(1) noise, with per-anchor width
gradients to 1e-9, and random asymmetric banks guard against an undetected kernel flip.
The suite had 320 tests.

In the closed loop (acceptance-test scale, injected σ ramp 5.0→9.5 km/s) the joint fit
leaves the orbit unbiased (K to 0.3%) and recovers the ramp's direction, but the marginal
is not highest at the injected profile. A flat width exceeded it by ~3 nats, and the
maximum-likelihood profile exceeded it by ~8 while ~3 km/s from the injected value at one
anchor. A stationary kernel change commutes with the shifts, so the free spectra absorb
it (deconvolution), and the preferred width is set mainly by the smoothness prior, not by
the instrument. Only the anchor-to-anchor variation is data-identified, through the
epoch-dependent shifts. Fitted anchor widths are therefore diagnostics, not measurements,
and the result of interest is the orbit's response.

On HR 6819, `scripts/hr6819_lsf_run.py` used the wide-window configuration (4120–4600 Å,
Hγ core masked, per-epoch jitters + shared AR(1) φ) plus 13 Gaussian width anchors every
40 Å (the FEROS order scale), bounded to 1.5–3.5 km/s around the nominal 2.652. The bound
sets the kernel radius (half-bandwidth 91 vs 87). The fit ran 200 L-BFGS steps in 5,650 s
at 28.3 s/step (2.3× the wide-window fit: larger radius, varying-kernel band stages,
13-anchor VJP).

| | fixed σ = 2.652 | **fitted σ(λ) ×13** | Klement et al. 2025 |
|---|---|---|---|
| period [d] | 40.36750 | **40.36769** | 40.3261 ± 0.0013 |
| K<sub>pre-sd</sub> [km/s] | 63.396 | **63.395** | 61.15 ± 0.88 |
| eccentricity | 0.0261 | **0.0262** | 0.0289 ± 0.0058 |
| φ̂ | +0.737 | **+0.737** | — |
| α̂ range (median) | 1.46–1.86 (1.61) | 1.46–1.86 (1.61) | — |
| whitened residual sd, lag-1 | 0.997, +0.019 | 0.998, +0.019 | 1, 0 |
| log-likelihood | 3,388,604.2 | **3,388,694.7** | — |

σ̂(λ) at the anchors is 2.15 km/s at 4120 Å and 3.1–3.4 km/s across the rest of the
window, close to the 3.5 bound. As in the closed loop, broader kernels imply smoother
spectra and a higher marginal likelihood, so the absolute level is bound-limited and
diagnostic only. K<sub>Be</sub> is omitted from the table because it did not converge in
200 steps. It oscillated over 1.30–4.16 across the last 100 steps (a range that includes
the fixed-σ value 3.48), ending at 1.30 with |grad| 59 where that fit ended at 3.85. The
13 near-flat width directions slow convergence along the already-flattest axis. Every
tabulated quantity above was stable over the same trajectory (P within ±0.001, K₁ within
±0.02, φ̂ to three digits).

The fitted width profile gains +90.5 nats, so the effective width has wavelength
structure, but the orbit does not respond: P +0.0002 d (0.5% of the offset, within the
trajectory variation), K₁ −0.001 km/s, e +0.0001, with φ̂ and the residual moments
unchanged to one unit in the last tabulated digit. The response site gave the same
pattern (+4,100 nats absorbed, orbit unchanged). The period offset persists in a fifth
configuration, and σ(λ) is ruled out. The remaining LSF candidate is profile asymmetry,
the first-order centroid channel, whose epoch-coupled part enters as an apparent velocity
perturbation ∝ λc′(λ)v(t)/c (math.md §1.3). The operator already accepts arbitrary banks,
so only a θ-parameterization (e.g. per-anchor Gauss–Hermite h₃) would be new. Beyond the
LSF, the candidates are disc variability and the published CCF blending.

## LSF asymmetry: fitted h₃ and its effect on the orbit (2026-08-13)

Profile asymmetry, the first-order centroid effect that a symmetric kernel cannot produce,
is parameterized by a per-anchor Gauss–Hermite h₃ (`operators.gauss_hermite_kernel_traced`,
|h₃| ≤ 0.2, h₃ = 0 bit-identical to the Gaussian implementation) as an `lsf_h3` site.

In the closed loop h₃ is less well identified than the widths: an injected h₃ ramp of
∓0.12 was returned flat (fitted |h₃| ≤ 0.03) with the orbit recovered to 1%. A free
spectrum can represent any static centroid-warp field c(λ) ≈ √3·h₃(λ)·σ, so the only
data-identified part is the epoch-coupled sampling of the warp's gradient,
Δc ≈ c′(λ)·λ·(v − v_bary)/c ≈ 30 m/s at this configuration (math.md §1.3). This is two
orders below the ~4 km/s of accumulated RV signature the 0.041 d offset represents, and
it also rules out the instrument-frame per-epoch kernel realization. The fixed-spectra
data term is higher for the injected profile, so the injection is present and detected.
Band, probe and dense agree with h₃ anchors under diagonal and AR(1) noise, with
gradients in h₃ to 1e-9. The suite had 329 tests.

On HR 6819, `scripts/hr6819_h3_run.py` used the fitted-σ(λ) configuration plus 13 free h₃
anchors, 26 LSF parameters joint with the orbit and the AR(1) noise model. It ran 300
L-BFGS steps in 10,789 s at 36.0 s/step and ended at |grad| 44, better converged than the
200-step width run.

| | fixed LSF | fitted σ(λ) | **fitted σ, h₃** | Klement et al. 2025 |
|---|---|---|---|---|
| period [d] | 40.36750 | 40.36769 | **40.36719** | 40.3261 ± 0.0013 |
| K<sub>pre-sd</sub> [km/s] | 63.396 | 63.395 | **63.391** | 61.15 ± 0.88 |
| eccentricity | 0.0261 | 0.0262 | **0.0261** | 0.0289 ± 0.0058 |
| φ̂ | +0.737 | +0.737 | **+0.737** | — |
| whitened residual sd, lag-1 | 0.997, +0.019 | 0.998, +0.019 | **0.998, +0.020** | 1, 0 |
| log-likelihood | 3,388,604.2 | 3,388,694.7 | **3,388,721.3** | — |

ĥ₃(λ) is at the |h₃| ≤ 0.02 level at the interior anchors. The largest values,
0.042–0.052, are at three anchors including the poorly constrained blue edge, and imply
centroid shifts of −0.13 to +0.31 km/s, a 0.53 km/s spread. All are diagnostics by the
closed-loop measurement. The fit gains +26.6 nats over the width fit for 13 parameters,
an order below the widths' +90.5, because asymmetry has far less to absorb once the
spectra are free. K<sub>Be</sub> again did not converge along its flat axis
(2.73 at |grad| 44, inside the 1.3–4.2 range of the width run). Every tabulated quantity
above was stable.

The LSF is ruled out in full, and the offset persists in a sixth configuration. P moved
−0.0005 d from the width fit, within its own trajectory variation, and K₁, e, φ̂, α̂ and
both residual moments changed by at most a few units in the last tabulated digit. Every
instrumental effect this model can represent has been given a θ site and tested against
the orbit: the continuum (+4.1k nats), the noise scale, the pixel correlation
(+1.7e5 nats), the window choice, the LSF width (+90.5 nats), and the LSF asymmetry
(+26.6 nats). None removed the period offset. Across all six configurations
P ∈ [40.3672, 40.3712], internally consistent to 0.004 d, against a published
40.3261 ± 0.0013. The remaining candidates are not instrumental: the Be disc's
variability (a time-variable component this static-spectrum model cannot represent, and
a systematic of the published analysis as well), and the published CCF blending, which
measures velocities on composite line profiles this model separates. The
instrumental-systematics campaign on this dataset is complete.


---

## The nebular component, and per-pixel prior strengths (2026-08-13)

`tests/test_nebular.py` and `examples/04_nebular.py` simulate one SB2 in an H II region:
12 epochs, SNR 220, 540 model pixels over 4838-4886 A, K = (58, 41) km/s, light fractions
(0.7, 0.3). Both stars have a broad Hbeta absorption (true composite depth -0.506,
EW 1.911 A). A static nebular Hbeta emission line of peak 0.45 varies in amplitude
by +-30% per epoch, with a factor of ~2 between the best and worst night.

### Exactness

| Check | Result |
|---|---|
| forward model vs. the simulator's injection, barycentric and topocentric | atol **1e-12** |
| `with_velocities` + `with_light_fractions` vs. a fresh `build_problem` | rtol **1e-14** (the nebular and telluric columns are kept, not rebuilt) |
| `with_nebular_amplitudes` vs. a fresh `build_problem` | bit-identical |
| band assembly vs. the matrix-free operator, nebular column + window profile | `validate=True`, rel err < 1e-10 |
| band vs. probe assembly, same configuration | log-likelihood rtol **1e-11**, spectra atol 1e-9 |
| per-pixel prior `apply` / `dense` / `prior_logdet` vs. dense NumPy | rtol **1e-12 / 1e-10** |
| uniform profile vs. the unprofiled prior | rtol 1e-14 (`apply`, `dense`, `prior_logdet`) |
| d(log L)/d(log_nebular_amp) vs. central differences | < 1e-4 relative; the gradient sums to zero, as centering requires |

The determinant recursion is the component most prone to an undetected error:
`prior_logdet` is an O(P) scalar Cholesky over the pentadiagonal prior, and per-pixel
`tau` and `eta` change all three of its diagonals. It is checked against `slogdet` of the
dense construction with random profiles spanning 0.2-40 in curvature and 0.1-1e4 in ridge,
not against a uniform special case.

### Effect of the contamination on the spectra (orbit fixed at the injected values)

The same data were disentangled twice with identical stellar priors, with and without the
nebular component, and with the orbit fixed at the injected values.

| | injected | no nebular component | **with the component** |
|---|---|---|---|
| Hbeta core depth (light-weighted composite) | -0.506 | -0.375 (**26% shallower**) | **-0.508** |
| mean core error | 0 | **+0.154** | **+0.0015** |
| core RMS error | 0 | 0.155 | **0.0057** |
| Hbeta equivalent width [A] | 1.911 | 1.690 (**-11.5%**) | **1.908 (-0.14%)** |
| marginal log-likelihood | — | reference | **+81,424 nats** |

Both log-likelihoods are marginal, with the component spectra integrated out and the
Occam terms included, so their difference is a Bayes factor rather than a fit-quality
score. The extra component lowers the marginal likelihood unless coherent signal offsets
the penalty, and here the net gain is 8.1e4 nats.

Equivalent width is the quantity passed to the atmosphere code. An 11.5% error in a
Balmer EW is a large, systematic error in log g, and nothing in the current literature
propagates it: disentangled spectra are passed to the next stage without an uncertainty.

`examples/04_nebular.py` adds the third treatment used in the literature, masking the
contaminated pixels (`ivar = 0` over +-150 km/s). It is defensible but has a cost: the
masked pixels are constrained only by the prior, so the composite is recovered flat there
and the spectrum is incomplete at the wavelengths where a Balmer gravity diagnostic is
measured. The three-way comparison takes 9 seconds to produce.

### Effect of the contamination on the orbit (joint MAP, cold start)

Both fits used the same data, priors and starting point, with 300 L-BFGS steps of ML-II
MAP over the orbit and the hyperparameters (plus the 12 log-amplitudes when the component
exists).

| | injected | no nebular component | **with the component** |
|---|---|---|---|
| K<sub>1</sub> [km/s] | 58.0 | 57.38 (-1.1%) | **57.91 (-0.15%)** |
| K<sub>2</sub> [km/s] | 41.0 | **16.77 (-59.1%)** | **40.88 (-0.29%)** |
| period [d] | 5.70000 | **5.87115 (+0.171)** | **5.69986 (-0.00014)** |
| eccentricity | 0 | **0.950 (the solver's clip)** | **0.0022** |
| potential at the end | — | +30,629 | **-19,220** |
| gradient norm at the end | — | 2.9e4 (not stationary) | 8.3 (stationary) |
| wall-clock time | — | 177 s | 49 s |

A static line is a component with K = 0, so a model with no component for it assigns it
to whichever stellar component can be made to move least. The secondary's semi-amplitude
falls by 59%, and the period and eccentricity change with it, giving a circular orbit
reported at *e* = 0.95, which is the eccentricity clip rather than a fit. Only
K<sub>1</sub> is recovered, because 70% of the light constrains it. Without the component
the fit is not stationary at 300 steps, unlike the fit with it, and takes 3.6x the
wall-clock time. Neither sets `MAPResult.converged`: that flag tests an absolute
gradient-norm tolerance that is unreachable at these pixel counts, as on HR 6819. The
three orders of magnitude between the two gradient norms is the usable indicator.

The recovered per-epoch amplitudes have correlation 0.99930 with the injected ones and
0.0066 rms difference in log, against an injected spread of 0.78x to 1.50x. They are
compared after centering, because only `a_j * d_neb` is observable and the geometric mean
is a convention (math.md §1.3). ML-II independently makes the nebular component less
smooth than the stellar ones (log tau 7.9 against 11.4), recovering a shape about which
the prior had no information.

The window profile affects the fit. The same joint fit with the nebular component free
across the whole grid gives K<sub>2</sub> at +2.6% instead of -0.29%, with the potential
250 nats worse: without the profile the component absorbs stellar signal at wavelengths
where a nebula has no lines. The measurement also exposed a defect: `MarginalOrbitModel`
rebuilt the prior from the sampled `log_tau`/`log_eta` and dropped the profiles, so a
windowed component silently lost its confinement whenever ML-II was enabled. The profiles
are structure and the scalars are hyperparameters, and the merge now keeps the profiles
(math.md §2).

### Conclusions on the nebular component

Nebular contamination is more damaging than the literature describes, and correcting it
is inexpensive. The published concern is line-profile narrowing and biased atmospheric
parameters, which is confirmed (-11.5% in EW). The contamination also propagates into
the dynamical result, the masses, through a 59% error in K<sub>2</sub>. One extra
component and twelve extra parameters remove both, at 49 s against 177 s for the fit
without the component.

The nebular column is one more column of A with a different velocity law and a free
amplitude, so the band assembly, the AR(1) link tables, the chunking policy, the
custom-VJP solve, and the bandwidth contract are unchanged. The per-pixel prior
generalizes three diagonals and keeps the same O(P) determinant recursion. By the same
property of the linear-Gaussian family, a general time-variable component, of which this
is the rank-one case, can be a change of basis rather than a change of method.

Two degeneracies are resolved by convention, not by data (math.md §5.4): the amplitude
scale, fixed by centering the log-amplitudes, and the nebular velocity, which sets where
the component's lines fall on the model grid and is not a measurement.



---

## Calibrated faint-companion detection (2026-08-13)

This work vectorized the scan, marginalized K₁, and calibrated the statistic by injection
and recovery. `tests/test_calibrate.py` and `examples/05_detection_limit.py` use one
SB1/SB2 pair (14 epochs, SNR 200, 717 model pixels over 5000-5060 A, 520 native pixels,
K = (55, 40) km/s, light fractions (0.93, 0.07), P = 7.3 d, e = 0.12) scanned on a
20-point K₂ grid from 14 to 71 km/s.

### The vectorized sweep

One batched `lax.map` over the trial grid replaces a Python loop (one jitted call and one
device synchronization per point). Timings are best of three on a shared machine.

| model pixels | native | epochs | half-bandwidth | loop / point | sweep / point | speedup | relative agreement |
|---|---|---|---|---|---|---|---|
| 201 | 100 | 8 | 46 | 3.71 ms | 1.33 ms | **2.8x** | 1.1e-12 |
| 717 | 520 | 14 | 55 | 17.34 ms | 8.66 ms | **2.0x** | 1.4e-13 |
| 2,652 | 2,150 | 20 | 66 | 97.41 ms | 43.91 ms | **2.2x** | 1.8e-16 |

The factor is nearly independent of problem size, so the gain comes from the batching
rather than from removing per-point dispatch (a dispatch-overhead explanation would
predict the opposite). The acceptance test asserts only 1.5x. The sweep is not
bit-identical to the loop: batching re-associates the linear algebra, and the
log-likelihoods differ in the last few digits. It makes two further features practical: a
7x20 (K₁, K₂) grid costs 0.88 s where the loop would need ~1.41 s, and the 450-scan
calibration below, 9,450 marginal solves, costs 53 s.

### Marginalized K₁ compared with a fixed, incorrect K₁

The literature reports that a small error in the assumed primary semi-amplitude produces
spurious features in the recovered secondary spectrum. The effect on the detection
statistic is unreported and more consequential.

| K₁ treatment | K₂ peak [km/s] | companion line-pattern correlation | D at the peak |
|---|---|---|---|
| correct, fixed | 41 | **0.961** | 40,609 |
| 5% high (57.75), fixed | 38 (one grid step low) | 0.720 | **66,837** |
| 5% high, marginalized (σ = 5%) | **41** | **0.955** | 40,455 |
| 10% high (60.5), fixed | 41 | **0.486** | **135,410** |
| 10% high, marginalized (σ = 10%) | **41** | **0.931** | 41,310 |

A wrong K₁ increases D while the recovered spectrum degrades. Unremoved primary signal
is coherent across epochs, and the companion's free spectrum is the only component that
can absorb it, so D more than triples while the recovered spectrum correlates 0.49 with
the injected one. Marginalizing over a Gauss-Hermite rule on N(μ₁, σ₁²), applied to the
companion model and the no-companion model so that D stays a ratio of two marginal
likelihoods, recovers 0.93-0.96 and returns D to the level it has with the correct K₁.
Correlations are offset-removed: at ℓ₂ = 0.07 the companion's smooth envelope is
prior-dominated (math.md §5.1-5.2), so the information is in the line pattern.

The 7-node rule costs about 30% more wall-clock time than the fixed scan (2.2 s against
1.7 s), not 7x, because the trials share one compiled graph.

### The calibrated limit

The null distribution uses 200 companion-free trials and completeness uses 50 trials at
each of six injected light fractions, all resimulated through the observed dataset's own
operators. The 450 full scans took 71 s.

| | |
|---|---|
| null peak D | min -776.6, median -730.1, max **-676.7** |
| threshold at 1% false alarm | **-692.2** |
| realized null exceedance | 0.0050 (budget 0.01) |
| resolution floor, 1/(N+1) | 0.0050 |
| the real SB2's peak | D = 40,609 at K₂ = 41, FAP at the floor |

| injected ℓ₂ | 0.05% | 0.10% | 0.15% | 0.20% | 0.30% | 0.50% |
|---|---|---|---|---|---|---|
| detected | 0.00 | 0.10 | 0.18 | 0.36 | 0.96 | 1.00 |
| median D | -730.8 | -723.1 | -714.9 | -705.5 | -653.1 | -508.7 |

> Any companion contributing more than 0.30% of the light would have been detected at
> 95% confidence, against a detection threshold D > -692.2 set at a 1% false-alarm
> probability from 200 companion-free trials.

The null peaks are strictly negative, because the marginal likelihood's Occam term
penalizes the companion's free spectrum and, with no companion present, no signal offsets
the penalty. "D > 0" would have been a conservative test on this dataset. On another it
need not be, which is why the threshold is measured.

Two properties are enforced by construction. The threshold is defined through the
false-alarm estimator (1 + #{null >= D})/(N+1) rather than as a sample quantile.
`np.quantile` interpolates between order statistics, and on a 24-trial run it left 8.3%
of the null above a nominal 5% threshold (detected by a test), which is anti-conservative
in the direction that matters for a detection claim. No FAP below 1/(N+1) is reported.
Below that value the rule reduces to "must exceed every null trial".

### Dependence of the limit on K₂

| injected K₂ [km/s] | 20 | 40 | 65 |
|---|---|---|---|
| limit on ℓ₂ | 0.292% | 0.296% | 0.297% |

The limit is flat in K₂. In an SB2 the components move in antiphase, so their relative
velocity never falls below about K₁, and at K₁ = 55 km/s the pair is well separated at
every trial K₂. A K₂ dependence should appear only when K₁ is small enough that the pair
is barely resolved at any phase.

The calibration does not check the model. The null trials are drawn at the same K₁, orbit
and light fractions the scan assumes, so the threshold is self-consistent with those
assumptions and insensitive to errors in them. The K₁ table above is such a case, and no
calibrated threshold would have detected it. The limit is also conditional on the assumed
companion template: the observable is ℓ₂·d₂, and a featureless companion is undetectable
at any light fraction. Both conditions are stated wherever the numbers are.

---

## The free per-epoch radial-velocity table (2026-08-13)

No Keplerian is fitted: each epoch's velocity is a separate parameter. The numbers are from
`tests/test_velocity_table.py`. The fixture is one SB2 with 10 epochs, SNR 200, 400 model
pixels at dv = 6.00 km/s over 5000-5040 A (284 native pixels), K = (30, 55) km/s, light
fractions (0.6, 0.4), P = 6.31 d and e = 0.15.

### The zero point and its removal

A free table has one arbitrary zero point per component: with no orbit relating the stars,
each free spectrum absorbs a constant added to its own shifts. The equality
`T(d + D) x = T(d) [T(D) x]` is exact only for whole-pixel `D`, because the model shifts by
linear interpolation and a fractional shift blurs as well as translates.

| common shift applied to one component | change in log-likelihood |
|---|---|
| 1.00 model pixel | **4e-9 relative** (boundary effects only) |
| 0.10 model pixel | -7.3 nats |
| 0.01 model pixel | -0.11 nats |

An uncentered table's absolute level is therefore set by interpolation error, not by the
data. It would resemble a systemic velocity, change when the grid is resampled, and contain
no information. albireo centers the pixel shifts per component, which makes the likelihood
exactly invariant:

| offset added to one component (relativistic addition) | change in log-likelihood |
|---|---|
| 5 / 50 / 200 km/s | **0.000e+00**, exactly |
| 0.5 km/s | -9.3e-10 (relative 9.8e-14, float64 round-off) |

Centering in velocity space is correct only to `O(v^2/c^2)` and leaves a residual four to
six orders of magnitude larger (-9.9e-8 at 0.5 km/s, +8.7e-6 at 50 km/s, measured in the
test suite).

### Recovery, by starting point

Each fit ran 250 L-BFGS steps of ML-II MAP over the 20 velocities and the four
hyperparameters.

| start | per-epoch RV rms [km/s] | Wilson slope | potential |
|---|---|---|---|
| the injected Keplerian | 0.098 / 0.066 | -1.8255 | -9627.1 |
| K wrong by 10% | 0.106 / 0.063 | -1.8300 | -9627.6 |
| **K wrong by 30%** | **0.098 / 0.066** | **-1.8255** | **-9627.1** |
| injected velocities + 15 km/s noise | 0.098 / 0.066 | -1.8255 | -9627.1 |
| cold start (every epoch at 0) | **12.94 / 28.70** | **+0.5916** | **+112,692** |

The injected slope is -1.8333 = -K2/K1, so the recovered mass ratio is 0.4% off. An rms of
0.098 km/s is 1/60th of a model pixel. Every warm start reaches the same optimum to four
decimals, including one 30% wrong in both semi-amplitudes.

The cold start fails: with every epoch at one velocity the two components are
indistinguishable, and the mode is documented as needing a warm start. The failure is
detectable, at 122,000 nats worse with a Wilson slope of the wrong sign.

### Uncertainties and the zero-point projection

| | mean sigma [km/s] | rms error [km/s] | error / sigma |
|---|---|---|---|
| raw Laplace diagonal | **37.95** | 0.098 / 0.066 | 0.002-0.26 |
| zero points projected out | **0.059** | 0.098 / 0.066 | 1.44 |

The raw value is `120/sqrt(10)`, the `Normal(0, 120)` prior divided by the epoch count,
identical to four digits for both components and all ten epochs. This is characteristic of
a flat direction, whose posterior width is the prior width and which every epoch's marginal
variance inherits. The value is 640x too large and would be the same for a dataset that
constrained nothing. `relative_velocity_errors` projects out each component's mean. The
projected block then has exactly 2 zero eigenvalues, one per component, which confirms the
identifiability claim numerically.

The projected error bars are ~1.4x too small against the realized errors, as expected of a
Laplace approximation with the hyperparameters fixed at their MAP values. Posterior samples
of the `velocity_rel` deterministic need no projection and no Gaussian assumption and are
the recommended route. The Laplace value is the fast estimate.

Per-epoch precision of 0.059 km/s is 1/102 of a model pixel.

### The model check

`keplerian_residuals` centers both tables in the same way and differences them in pixel
space, so the two arbitrary zero points cancel exactly. Offsetting the recovered table by
+77 and -31 km/s changes the residuals by < 1e-9.

| Keplerian tested against the recovered table | max abs residual | in units of the per-epoch sigma |
|---|---|---|
| the orbit that generated the data | 0.164 km/s | 2.8 |
| period wrong by 0.5% | 2.979 km/s | 50 |
| K_2 wrong by 5% | 2.581 km/s | 44 |

A Keplerian is a strong constraint, and a table fitted without one indicates whether the
data support it.

---

## Second speedup pass: the assembly's reverse pass and four rejected optimizations (2026-08-15)

The harness is that of the scale and speedup ladders above, on [the machine](#the-machine),
measured at 66.8 GB/s streaming (triad) and 1188 GFLOP/s fp64 `dgemm` at n = 2000. The
earlier tables ran under an unrecorded software stack, so absolute numbers are not
comparable with them. Every before/after pair below was measured back to back and is valid.

### Evaluation cost by stage

The first speedup pass attributed 92% of an evaluation to probing and then removed probing
from the hot path, so that attribution no longer applies. The jitted stages were re-measured
at the ladder's first row (31,734 model px, SB2, 50 epochs, p = 513):

| stage | s | % |
|---|---|---|
| band assembly (incl. band to block packing) | 1.94 | 65.2 |
| block Cholesky | 0.93 | 31.4 |
| solves + quadratic form | 0.075 | 2.5 |
| `A^T W z` | 0.025 | 0.8 |
| log-determinants, weighted data terms | 0.003 | 0.1 |
| **whole marginal (jitted)** | **2.97** | |
| **gradient in the velocities** | **10.23** | 3.45x eval |

Within the assembly, 88% is the epoch band scan, divided almost equally between the
velocity-independent `G = K^T H K` pre-pass (0.80 s) and the T-sandwich accumulation
(0.76 s).

### Gradient cost by stage

NUTS computes the gradient ~2,600 times per posterior and the evaluation once, so the
gradient sets the wall-clock time. By stage, it divides as follows:

| stage | value | gradient | backward only | ratio |
|---|---|---|---|---|
| band assembly | 1.91 | **8.27** | 6.37 | 4.34x |
| solve stage (custom VJP) | 0.98 | 1.68 | 0.70 | 1.71x |
| full marginal | 3.01 | 10.15 | 7.15 | 3.38x |

The assembly is 82% of the gradient, and its backward pass takes 3.3x as long as its
forward pass. The solve stage, for which the custom VJP was written, is 16%. Of the
assembly's 6.37 s backward pass, 5.94 s is in the epoch band scan and 0.20 s in the
band-to-block packing.

### Change 1: closed-form reverse rule for the band accumulate

Each epoch adds its (i, j) block to the global band tensor as

    band_out = dus(band, ds(band, idx) + f, idx)

which is `band + place(f, idx)`, the identity in `band`. Reverse mode transposes the
`dynamic_update_slice` and the `dynamic_slice` separately and rebuilds that identity as

    band_bar = dus(out_bar, 0, idx) + dus(zeros_like(band), ds(out_bar, idx), idx)

which is algebraically `out_bar` but takes three passes over the whole 522 MB band tensor
for each (i, j) block of each epoch. This is 4 x 50 x 3 x 522 MB = 313 GB of memory
traffic to reproduce an input, and it scales with the size of the band tensor, not with
that of the slice updated. `assembly._band_accumulate` is a `custom_vjp` whose reverse rule
is the closed form: the operand's cotangent is the output cotangent, and that of `f` is the
slice of it. An isolated harness at this scale gives, with values and gradients
bit-identical:

| | forward | gradient | backward |
|---|---|---|---|
| nested dynamic slices | 0.390 s | 5.615 s | 5.224 s |
| closed-form `custom_vjp` | 0.370 s | **0.840 s** | **0.470 s** |

A forward-only profile does not show this, because the ablation has opposite effects on the
two passes: deleting the band accumulate makes the forward pass 24% slower (0.98 s against
0.79 s) and the backward pass 2.7x faster.

### Change 2: the second kernel application of `G` as one contraction

`G = K^T H K` was two unrolled accumulations over the 2r+1 kernel taps. The first shifts
rows, so it remains a loop. The second does not: it adds `kernel[s] * u` at column offset
`2r - s`, which makes it a contraction against a static `(w_u, w_g)` banded matrix,
`Q[k2, k] = kernel[k2 + 2r - k]`. The loop form read and rewrote the widest image in the
assembly once per tap:

| stage | s |
|---|---|
| first (row-shifting) loop | 0.327 |
| second loop, as written | 0.548 |
| second stage as one contraction | **0.030** |

The contraction is 18x faster on that stage and 2.45x on the whole `G` pre-pass, with no
extra memory. The two applications also compose into a single `((2r+1) w_h, w_g)` map, so
both can be one contraction. That needs a 37 MB neighbourhood stack per epoch, or 1.9 GB
across a hoisted 50-epoch pre-pass (the kind of vmapped intermediate the memory pass
removed), and measured 0.32 s against 0.36 s. Ten percent for 1.9 GB was not adopted.

### Combined effect of the two changes

The full design-target ladder was run with `scripts/m5_scale_bench.py` on the same seeds and
machine. The "before" column is a re-run of the committed code (changes stashed), not a copy
of the earlier tables:

| n (model px) | eval before | eval after | | ∇ before | ∇ after | |
|---|---|---|---|---|---|---|
| 31,734 | 2.71 s | **2.16 s** | 1.25x | 10.07 s | **5.52 s** | **1.82x** |
| 74,322 | 6.45 s | **5.24 s** | 1.23x | 27.98 s | **15.25 s** | **1.83x** |
| 135,052 | 12.64 s | **10.15 s** | 1.25x | 53.02 s | **29.09 s** | **1.82x** |
| **203,440 (design target)** | 19.11 s | **15.67 s** | 1.22x | 80.23 s | **45.88 s** | **1.75x** |

The ratios are independent of problem size, 1.22–1.25x on an evaluation and 1.75–1.83x on a
gradient, as both changes predict: each removes a fixed multiple of the per-epoch band
traffic, which is linear in `n`. A design-target gradient takes 46 s, and the
gradient/evaluation ratio falls from 4.2x to 2.9x.

Stage by stage at row 0:

| | before | after | |
|---|---|---|---|
| band assembly | 1.94 s | 1.38 s | 1.41x |
| block Cholesky | 0.93 s | 0.72 s | — (unchanged; run-to-run spread) |
| whole marginal evaluation | 2.97 s | 2.20 s | 1.35x |
| gradient in the velocities | 10.23 s | 5.19 s | 1.97x |

Repeat runs of the whole-marginal figure vary by about 10% on this machine, so the ladder
above is the figure to quote. The gradient ratio is stable.

### Exactness

The log-likelihood and its gradient are bit-identical before and after, compared as raw
IEEE-754 hex rather than to a tolerance, in all three model variants: stationary LSF,
AR(1) correlated noise, and wavelength-dependent LSF. The Hessian changes by 4e-13
relative, which is due to reassociation in the second-order path.

Bit-identity was measured. It is not guaranteed. Like the rest of the band assembly, the
contraction of change 2 equals the loop only up to summation order: increasing `k2` is
increasing `s`, so the two ideal orders coincide, but XLA may block a GEMM's accumulation in
any order. Against a random kernel it differs from the loop by 0.5 ulp. The code comments
make the weaker claim.

The earlier second-order re-entry defect recurred and its regression test detected it. A
`custom_vjp` whose forward rule calls the custom function itself is first-order exact but
returns the transpose of the true Hessian, and
`test_second_order_reverse_matches_plain_autodiff` failed on the first version. The
correction is the same: the primal is inlined in the forward rule.

### Partial recheck of the three-code comparison

On the fd3 benchmark's configuration (4,444 px, 20 epochs, `b_nat` = 63) this pass reduces
albireo's steady-state time from 0.071 s to 0.059 s, or 1.20x, consistent with the ladder.
This is the only part of the comparison measured with a single change.

The comparison now differs from the recorded one, mostly for reasons other than this pass:

| | recorded earlier | this machine |
|---|---|---|
| albireo, committed code | 0.182 s | 0.071 s |
| albireo, with this pass | — | **0.059 s** |
| fd3 (rebuilt binary, WSL, min of five) | 0.111 s | 0.099 s |
| shift-and-add, 7 sweeps | 0.018 s | 0.049 s (**does not reproduce**) |

fd3 changed by 12% and albireo by 2.6x between the two measurements, with no hardware change
(see [The machine](#the-machine)). fd3 is a single-threaded C program and albireo's XLA uses
all 32 threads. In this measurement albireo is ~1.7x faster than fd3. The earlier record has
it 1.64x slower.

The three-way table above was not updated from this partial recheck. The shift-and-add
figure did not reproduce (0.049 s against 0.018 s recorded, while every other figure was
faster or unchanged), and a fair comparison needs all three codes re-run end to end under
one protocol. Accuracy is unaffected: the recovered spectra reproduce the recorded RMS
exactly (0.0093 / 0.0116 mean-aligned, against the injected spectra before the LSF; at the
instrumental resolution the values are 0.0033 / 0.0052, see [the comparison at a common
resolution](#the-three-code-comparison-at-a-common-resolution-2026-10-15)).

The re-run at the end of this file did that. It reproduced all twelve accuracy values
exactly and attributed the 0.049 s to the harness's in-process convention, which timed
shift-and-add on a heap the XLA solve had just used and is shared by both recorded numbers.
It also found fd3's OpenBLAS running 32 threads (pinned to one, fd3 is 1.7× faster) and
changed the harness to fresh-process timing.

### Peak memory

A speedup must not undo the memory pass. Peak buffer-assignment bytes, from XLA
`memory_analysis()` as in that pass, are:

| n (model px) | eval, then | eval, now | ∇, then | ∇, now |
|---|---|---|---|---|
| 31,734 | 2.94 GB | 2.96 GB | 4.00 GB | 4.02 GB |
| 74,322 | 4.86 GB | 4.76 GB | 11.47 GB | **10.26 GB** |
| 135,052 | 7.83 GB | 7.81 GB | 14.37 GB | **12.84 GB** |
| **203,440** | 11.06 GB | 11.14 GB | 18.24 GB | 18.33 GB |

Peak memory is unchanged at the design target (+0.5%, the row that has to fit in 32 GB) and
8-11% lower in the middle rows, where the closed-form reverse rule no longer materializes
whole-tensor temporaries.

### Removal of the forward-mode path

`custom_vjp` does not support `jax.jvp`, and `forecast._effective_parameters` was the only
place in albireo that used forward mode. The forecast obtained `p_eff = tr[Sigma A^T W A]`
from one directional derivative of `log det` in the noise scale, because `with_jitter` is
already that one-parameter family. The full suite showed eleven failures in
`test_forecast.py` and two in `test_plotting.py`, all `TypeError: can't apply forward-mode
autodiff (jvp) to a custom_vjp function`.

Both `t` and the log-determinant are scalars, so forward and reverse mode compute the
same single number, which is now obtained with `jax.grad`:

| | committed code | with this pass |
|---|---|---|
| forward (`jax.jvp`) | 0.283 s | **rejected** |
| reverse (`jax.grad`) | 0.773 s | 0.532 s |
| `p_eff` | 3979.897960 | 3979.897960 |

The values are bit-identical (absolute difference exactly 0), and
`test_p_eff_matches_dense_trace` tests the value against a dense trace oracle at rel 1e-8
on either route. The cost is 0.283 s → 0.532 s on a call made once per forecast, against a
gain of 1.8x on a gradient evaluated ~2,600 times per posterior.

Forward mode through the marginal likelihood is now unavailable. The first speedup pass had
already removed it one stage later (`_solve_stage` is a `custom_vjp`, which is why
`laplace_inverse_mass` uses reverse-over-reverse). Second derivatives remain available, and
tested, through reverse-over-reverse.

Since 2026-10-21 `sensitivity_forecast` does not take this derivative. It contracts the
diagonal and first subdiagonal blocks of `Sigma`, which the Takahashi sweep for the pointwise
band forms one at a time, against those of `A^T W A`. The two routes agree to 1.2e-13
relative on the designs of `examples/08_forecast.py`, and to within 7.4e-13 on eight
configurations of the test fixture, among them jitter with AR(1) noise, a telluric
component, one stellar component and `half_bandwidth=40`. `forecast._effective_parameters`,
the route above, is kept as the reference of the tests and for
`scripts/aiphe_k1k2_map.py`.

### Rejected optimizations

Four candidates looked correct in analysis and were rejected on measurement. They bound the
remaining speedup.

1. **A blocked Cholesky.** The block factorization is 31% of an evaluation, and XLA's
   fp64 dense `cholesky` is far slower per flop than its `matmul` at the block size the
   solver uses:

   | n | `matmul` | `cholesky` | `solve_triangular` |
   |---|---|---|---|
   | 256 | 183 GF/s | 7 GF/s | 41 GF/s |
   | **513** | **249** | **13** | **103** |
   | 1026 | 390 | 26 | 164 |
   | 2048 | 921 | 69 | 281 |

   A recursive blocked factorization built from trsm + gemm was expected to be faster by a
   large factor. It gained 1.36x (2.39 ms against 3.26 ms at n = 513, best inner block
   128), because neither trsm nor the leaf factorizations parallelize at that size.
   Larger blocks are worse: the cost is `O(n B^2)`, so doubling `B` takes 4x the flops for
   about 2x the rate. The block Cholesky is at its practical limit on this stack, and is
   now the largest single item in an evaluation.
2. **j-factoring the T-sandwich.** `f_ij = sum_ab w_i[a] w_j[b] S[i][a][1+b-a]` equals
   `A_i + frac_j * B_i`, which builds the tent slices once per component instead of
   once per (i, j) pair, 16 slab operations reduced to 10. It measured slower (0.81 s
   against 0.79 s; results agree to 5e-16). XLA already fuses the four terms into one
   pass, so the restructured form only adds a materialized intermediate.
3. **`remat=False`.** The memory pass chose rematerialization of the epoch body, which is
   also faster: 7.64 s against 9.81 s for the epoch scan's gradient. The memory and time
   choices coincide.
4. **A custom-VJP band-to-block packing**, from the earlier list of remaining options.
   The effect exists (`_pack_band`'s gather transposes to a scatter), but it is 0.20 s of
   a 10 s gradient. It was not implemented, by decision.

One more candidate was rejected by arithmetic before implementation: laying out the band
tensor as `(nc, nc, n_pix, n_k)` so that each epoch's slice is contiguous rather than
strided by `nc`. The band read-modify-write is only ~0.15 s of the 0.76 s T-sandwich, and
removing it made the forward pass slower: the traffic is in building `f`, not in storing it.

## Re-run of the three-code comparison on one machine (2026-08-16)

All three codes were run under one protocol on one machine. The two anomalous wall-clock
times are properties of the environment, not of the codes.

Stack: AMD Ryzen 9 9950X3D (16 cores / 32 threads), 31.1 GiB, Windows 11 Pro build 26200,
WSL2 kernel 6.18.33.2 for fd3; Python 3.13.9, jax 0.11.0, numpy 2.5.2. The original tables
record no stack, so the earlier 0.018 s could not be tested.

### Accuracy: reproduction of the twelve recorded values

Each code ran once before any timing. All twelve recorded RMS values reproduce to the
printed precision (albireo 0.0118 / 0.0093 and 0.0165 / 0.0116, fd3 0.1767 / 0.0198 and
0.2597 / 0.0223, shift-and-add 0.0317 / 0.0248 and 0.0849 / 0.0302). The exported fd3
inputs are checksum-identical to those of the earlier session, and fd3's deterministic
output `.mod` is byte-identical. The computed spectra are unchanged. Only the timing
protocol differs. These values score every code against the injected spectra before the
LSF, which charges the LSF's broadening to fd3 and shift-and-add; the comparison at the
instrumental resolution is in [the comparison at a common
resolution](#the-three-code-comparison-at-a-common-resolution-2026-10-15).

### Wall-clock times under one protocol

Each code had two to three warmups and nine recorded repeats, strictly sequential, with
nothing else running:

| | recorded earlier | min | median | convention |
|---|---|---|---|---|
| shift-and-add, 7 sweeps | 0.018 s | **0.0263 s** | 0.0267 s | fresh process, jax never imported |
| albireo | 0.182 s | **0.0591 s** | 0.0625 s | jitted steady state; cold compile + first call 0.495 s |
| fd3, `OMP_NUM_THREADS=1` | — | **0.0636 s** | 0.0640 s | full WSL process; see below |
| fd3, environment as found | 0.111 s | 0.1042 s | 0.1113 s | full WSL process |

Shift-and-add is fastest, albireo and single-threaded fd3 are at parity (minima 0.0591
against 0.0636, medians 0.0625 against 0.0640), and fd3 as found is slowest. The earlier
statement that albireo is slower than both described one measurement. The lasting
conclusions are that shift-and-add is fastest in every measurement, as expected of a small
number of array shifts and means, and that albireo's 32-thread XLA graph offsets fd3's
single-thread advantage on current hardware. The partial recheck of the speedup pass
reproduces: its 0.059 s is this table's 0.0591, its fd3 0.099 s is inside a later control
series (minima 0.092–0.104), and its irreproducible 0.049 s is inside the contaminated
range below.

### Heap fragmentation in the in-process timing of shift-and-add

The committed harness timed shift-and-add in the same process, after the albireo solve,
the convention of both recorded numbers. In one process, the minimum time per stage was
0.0265 s with numpy only, 0.0267 s after `import jax`, 0.0267 s after backend init,
0.0275 s after a small jit and 0.0632–0.0736 s after the large jitted solve. It did not
recover: 0.0729 s after `clear_caches()` plus gc, 0.0787 s after three seconds idle. The
inner `_shift` slowed from 45.9 to 125.8 µs. Neither threads nor the CPU is the cause: the
code is pure NumPy, thread pinning has no effect, and at every stage user time ≈ wall-clock
time with sys = 0 and zero page faults. The same thread therefore runs the same
instructions ~2.7× slower, but only when it allocates.

Allocating ufuncs slow ~4× (`np.floor(a)` 0.82 → 3.46 µs, `a + b` 0.88 → 3.42 µs), while the
same calls with `out=` do not (0.62 → 0.64, 0.76 → 0.77 µs). The slowdown has the size
dependence of the Windows CRT heap. Requests of 8 KB (low-fragmentation heap) are unchanged
at 0.17 → 0.15 µs. Requests of 34.6 KB, the size of shift-and-add's full-grid temporaries,
go from 0.23 to 2.14 µs, 128 KB from 0.23 to 5.54 µs, and 800 KB from 0.24 to 9.96 µs. After
XLA's allocations, a request above 16 KB spends microseconds traversing a user-mode free
list (the same address is returned, so the traversal is the cost), and `disentangle` makes
~10⁴ such allocations per call. That is +20–45 ms, the observed range. The committed
convention reproduces it: 0.037–0.043 s here, and 0.049–0.084 s after fully jitted runs,
which contains that 0.049 s.

The earlier 0.018 s was taken under the same convention on the same machine, with an
unknown amount of contamination, so the 1.46× residual (0.0263 here against 0.018 there)
cannot be decomposed further (see [The machine](#the-machine)). It combines serial
small-array NumPy throughput on an unrecorded stack with contamination of a size that cannot
be reconstructed, and contamination only slows a run. The 0.018 s is unreproduced.
`scripts/fd3_bench.py` now times shift-and-add in a fresh interpreter (warmup, then min of
five), the convention of the table above, whose shift-and-add row is its first number under
a recorded stack.

### fd3 timing and the OpenBLAS thread count

fd3 is single-threaded C and was used as the control, on the expectation that its timing
would not depend on thread pinning. It does depend on it, because the binary as built links
GSL against OpenBLAS. In the default environment it runs at 1938% CPU, with 1.95 s of user
time in a 0.10 s wall-clock run and 32 threads active. With `OMP_NUM_THREADS=1` it runs at
93% CPU and takes 0.0636 s, 1.7× faster. On a many-core machine the OpenBLAS thread pool
increases fd3's wall-clock time by 60%. This accounts for part of the 12% change in fd3
noted above (see [The machine](#the-machine)). The pinned figure is the one to use for fd3
as an algorithm. The as-found row stays in the table because fd3 is normally run that way.

### Status of the earlier tables

The earlier tables remain a record of this same desktop, with the software stack and the
timing contamination unrecorded. Exact replication confirmed the computation a second
time: the same accuracy values, the same *k* = 0 null space in all three codes, and a
posterior from one of them. It did not test the comparison. The accuracy values scored
every code against the injected spectra before the LSF, so most of the recorded error of
fd3 and shift-and-add was the LSF's own broadening, charged to the two codes that take no
LSF. At the instrumental resolution albireo's errors are 0.6 times fd3's and 0.23 times
shift-and-add's at seven sweeps ([the comparison at a common
resolution](#the-three-code-comparison-at-a-common-resolution-2026-10-15)).

## Feature comparison with the established shift-and-add repository (2026-08-27)

The clean-room `scripts/shift_and_add.py` implements only the recurrence of González &
Levato, so the three-way table compares methods, not codebases. This section compares
the public repository of the method,
[`TomerShenar/Disentangling_Shift_And_Add`](https://github.com/TomerShenar/Disentangling_Shift_And_Add),
as software: what it provides, how it is distributed, and where it differs from albireo in
kind rather than in degree.

Provenance: everything below comes from the repository's README and the GitHub API. The
source files were never opened. The repository has no license (`"license": null` from the
API, checked 2026-08-27), so reading it would contaminate the one implementation of this
algorithm that albireo can legally maintain. Anyone who does open it should not afterwards
edit `scripts/shift_and_add.py`. Where the rule limits what this page can claim, the limit
is stated.

The repository is a set of Python research scripts, configured by editing
`Input_disentangle.py` and run as `python disentangle_shift_and_add.py`, with the core in
`Disentangling/disentangle_functions.py`. Besides the recurrence it provides the other
parts of a working research tool: a χ² grid over the semi-amplitudes (K₁ and K₂, and K₃,
since it supports triples) given (P, T0, e, ω) from another source, and a negativity
constraint against spurious emission features. It also has multi-instrument input in ASCII
or FITS, mock-data generators for SB2s and SB3s, and plotting utilities. V2.0 is dated
September 2023 and the last commit 2024-03-07. At the check date it had 10 stars, 2 forks
and 1 open issue. It cites González & Levato (2006) for the algorithm and asks users to
cite Shenar et al. 2020 (A&A 639, L6) and 2022 (A&A 665, A148), both already in
`paper/paper.bib`.

The numbers above cover the shared core only. The method has no stopping rule, and the
three-way table ran the published recurrence for seven sweeps, the upper end of the "rarely
more than 5–7" that González & Levato report, with the orbit fixed at the injected values.
Its RMS and wall-clock values therefore apply to the repository's algorithm, not to its
code. The negativity constraint and the χ² grid are built on that core, were never run
here, and under the provenance rule cannot be reimplemented from the source. A direct
comparison with the repository as distributed would be legitimate (running unlicensed code
is permitted; deriving from it is not) and has not been made.

| | `Disentangling_Shift_And_Add` | albireo |
|---|---|---|
| orbit | χ² grid over (K₁, K₂[, K₃]); P, T0, e, ω supplied | joint inference of every orbital site, gradient-based, with NUTS |
| uncertainty on K | χ² map over the grid | posterior draws |
| uncertainty on spectra | none | pointwise band, and draws from the joint posterior |
| the *k* = 0 null space | left at its initial value by the recurrence (a fixed point at zero frequency); the negativity constraint is described as a remedy for spurious wings | not determined by the data; set by the smoothness prior and reported as the leading mode by the forecast |
| contaminated pixels | masking/weights (in the published method) | the same masking, plus telluric and nebular components when masking would discard the pixels the science needs |
| triples | yes, K₃ in the grid | yes at the expert level (hierarchical outer orbit); the `Disentangler` interface rejects it in v1 |
| validation | mock-data generators | closed-loop acceptance tests in CI against packaged injected values, plus calibrated detection |
| distribution | scripts + a config file; no license, no package, no tests | BSD-3-Clause package on PyPI, CI, docs, tutorials |

The differences in degree are those measured above. At seven sweeps the algorithm has the
shortest wall-clock time in the comparison, as expected of a small number of shifts and
means, and aligned errors 4.4 times albireo's at the instrumental resolution. With more
sweeps the errors fall to 1.2 times albireo's at the limit of the iteration, after about
20,000 sweeps and 103 s. The difference in kind is the column of the
three-way table that no choice of test conditions equalizes: an uncertainty on the
disentangled spectra, which no code in
[the survey of methods](science.md#2-methods-of-spectral-disentangling) produces. The
practical difference is the license. The repository cannot be vendored, forked, or legally
built upon, which is why the clean-room implementation exists and is a barrier for anyone
extending the method. This is not a criticism of its authors, for whom disentangling is a
means to an end and the software a by-product of the science.

As noted above, weights and rejection are part of the published method, so masking is not
an albireo advantage. The difference arises when masking would discard the pixels the
science needs, such as a nebular line within Hβ, where albireo models the contaminant
instead. Unmodelled, it changes K₂ by −59% and gives e = 0.95 for a circular orbit, so the
choice affects the masses and not only the atmospheres.

BLOeM, the survey used in [the BLOeM tutorial](tutorials/bloem-sb2.md), is led by the
repository's author, and its 59 published SB2s have no orbital solutions, the case
`Disentangler(velocities=...)` was written for. The two codes serve successive stages and
are not rivals: the repository's shift-and-add found several of those systems, and albireo
addresses what follows, namely the orbit, the spectra, and the error bars on both.


## Stellar labels from disentangled components (2026-08-27)

Machine: [the desktop](#the-machine), CPU only, float64; comparable with the second
speedup pass and the re-run, not with the earlier tables (unrecorded stack). Harness:
`scripts/label_bench.py`, offline and reproducible. The grid is a toy at BOSZ's own node
density (250 K in Teff, 0.5 dex in log g, 0.25 dex in [M/H]; 455 nodes x 2000 px), so that
the interpolation numbers can be compared with the published ones.

### Interpolation error and the case for an emulator

The leave-out error at doubled node spacing, in fractional normalized flux, is a pessimistic
proxy, since the real fit interpolates on the full grid:

| method | rms | p95 | max | n tested |
|---|---|---|---|---|
| multilinear | 3.88e-04 | 1.74e-06 | 8.16e-03 | 371 |
| Catmull-Rom cubic | **1.84e-04** | 2.00e-07 | 4.51e-03 | 371 |

The literature values for the same spacing on a real ATLAS9 grid (Meszaros & Allende Prieto
2013) are linear 5.1e-04, cubic-Bezier 3.1e-04, and a Payne-style network about 1e-03.

1. The cubic is worth its 4^k taps: 2.1x better than multilinear here, 1.6x in the
   published comparison.
2. On a grid at this density a learned emulator would be worse by roughly a factor of
   five, so none is built for FGK. This does not apply to the coarse, strongly non-linear
   OB grids, where the same measurement has to be repeated before an emulator is built or
   ruled out. `crossval_library` is that measurement and is part of the package.

Node reproduction on this box grid is bit-for-bit (`==`, not a tolerance), so the
warm-start node scan and the continuous fit can be compared on the same basis. The simplex
path used for incomplete grids reproduces a node only to rounding (its weights at a vertex
are 1 − ε and ε), and which nodes are reproduced exactly depends on the triangulation Qhull
chose. The test suite asserts the rounding bound under permuted node orders, so that the
comparison holds on every scipy build.

### Closed-loop recovery

Two components were injected at off-node labels and fitted with wrong assumed light
fractions (0.72/0.28 assumed against 0.62/0.38 injected), with noise at the declared level:

| S/N | star | dTeff [K] | dlog g | d[M/H] | dv sin i [km/s] | formal sigma(Teff) [K] | fitted light fraction |
|---|---|---|---|---|---|---|---|
| 100 | A | +17.9 | +0.0010 | +0.0080 | -0.887 | 11.05 | 0.621 |
| 100 | B | +12.6 | -0.0125 | +0.0080 | +0.195 | 7.68 | 0.379 |
| 250 | A | +7.2 | +0.0003 | +0.0033 | -0.333 | 4.36 | 0.620 |
| 250 | B | +5.0 | -0.0048 | +0.0033 | +0.077 | 3.09 | 0.380 |
| 500 | A | +3.7 | +0.0004 | +0.0017 | -0.169 | 2.13 | 0.620 |
| 500 | B | +2.3 | -0.0016 | +0.0017 | +0.033 | 1.57 | 0.380 |

The worst row is 0.35% in Teff against a target of 2-3% (math.md 9.6), 0.013 dex in log g
against 0.15, and 8% in v sin i against 10%. For comparison, GSSP's own simulation recovery
at S/N 150 is +-40 K and +-0.06 dex, so this is within the accuracy the mode requires, on a
toy grid (see the scope note below).

The main result is the light ratio. It is recovered as 0.621/0.379 against injected values
of 0.62/0.38, from an assumed 0.72/0.28: the joint radius-ratio fit absorbed a 16% error in
the assumed dilution in the dilution parameter and not in the temperatures. It is compared
with `FixedDilution` on the same data, where the example asserts that the frozen fit is
never closer to the injected values.

Chi-square is 1835.8 for 2020 pixels at all three signal-to-noise levels, as expected. The
quoted sigma matches the injected noise and the seed is fixed, so residual/sigma is the
same array and the reduced chi-square is 0.909 at every noise scale. The null chi-squares
change as expected: the nearest-node null is 7.6e3 / 3.8e4 / 1.5e5 and the no-template null
1.7e5 / 1.1e6 / 4.2e6, both in units of the decreasing sigma. The nearest-node null was then
the sum of each star's best node, which with a shared [M/H] can combine nodes on different
metallicity slices. Since 2026-10-21 it is the best scan candidate, a pair on one slice.
With `scripts/label_bench.py` on the current scan this raises the null by 5.6, 11.6 and
13.7 percent at the three signal-to-noise levels. The recorded values were not
regenerated. The earlier rule on the current code gives 3.4e3 / 1.1e4 / 3.7e4, so the
recorded values also predate later changes of the scan. The no-template null and the
chi-square are not affected by this change.

### Wall clock

| stage | seconds |
|---|---|
| resample the library onto the model grid | 0.05 |
| build the interpolator | 0.00 |
| `match_labels`: node scan + 4 x L-BFGS + Laplace | 27.8 |
| refit 8 posterior draws | 41.1 |

The library is 455 nodes x 2000 px, projected onto 1010 model pixels. The draws refit is the
more expensive stage, scales linearly with the draw count, and is optional.

### Formal errors and the spread over refitted draws

| star | label | formal | draws | ratio |
|---|---|---|---|---|
| A | Teff | 4.36 | 17.60 | 4.0x |
| A | v sin i | 0.182 | 0.339 | 1.9x |
| B | Teff | 3.09 | 4.33 | 1.4x |
| B | v sin i | 0.087 | 0.556 | 6.4x |
| A | log g | 0.007 | 0.007 | 0.9x |
| B | log g | 0.005 | 0.003 | 0.5x |

This run establishes that the propagation path works end to end and that the two numbers
are reported side by side with their ratio. The ratios in the table do not represent real
disentangled spectra. The harness has no disentangling, so the draws are the data plus new
white noise and have none of the correlated structure that makes the formal error too
small. The spread measures label-space non-linearity alone, and the scatter across rows
(0.5x to 6.4x) is partly the sampling error of a standard deviation over eight draws, about
27%. The literature's 5-10x (Gebruers et al. 2022: 70 K formal against 425 K realistic;
Czekala et al. 2015) is for joint posterior draws of real disentangled spectra, which
contain the low-k exchange modes. Reproducing it is left to the AI Phe validation run.

### Scope of these numbers

Every figure above is on a toy grid whose spectra are analytic Gaussian lines, with each
label controlling its own set so that the label-to-spectrum map is invertible. (On a grid
where Teff and [M/H] both scale one depth, chi-square reached 1e-26 without recovering the
injected labels.) Real grids have blends, saturated cores and a continuum that is not a
smooth exponential in Teff, so the recovery figures here are an upper bound. The acceptance
test on real data is AI Phe against Maxted et al. (2020), not run here.


## AI Phoenicis: the label fit on observed spectra (2026-08-27)

Machine: the same desktop. Harness: `scripts/aiphe_labels_bench.py` on the 36 archival
HARPS spectra (`scripts/download_aiphe.py`), disentangled on 5150-5250 A with the
velocities held at the published orbit, so that the run tests the label fit and not the
orbit. Library: `bosz2024-fgk-r20000`, 454 nodes (cache version 1). The fixed-log-g figures
are the output of the notebook `docs/tutorials/aiphe-labels.ipynb` of that date, which was
regenerated on 2026-10-15 with the configuration of the re-run below.

The velocities were held at the rounded period, 24.5924 d, and the six EGGS exposures at
*R* = 80,000 were modelled at the HAM width of *R* = 115,000
([D59](#two-resolving-powers-under-one-instrument-name-d59-2026-09-03)).
`aiphe_labels_bench.py` now takes 24.592483 d from `aiphe_bench.py`, which changes the fixed
velocities by up to 0.107 km/s at the steepest phases, and models each exposure at its
declared width. The figures in this section predate both changes. In the re-run of
2026-10-15 ([below](#re-run-at-the-declared-widths-and-the-unrounded-period-2026-10-15))
neither change moves a temperature fitted with log g declared by more than 2 K, and the
difference from these figures comes from the library build.

Every quantity the mode produces has an independent published value for AI Phe: Teff
6310 K and 5010 K, log g 4.001 and 3.598, R2/R1 = 1.6237 (Maxted et al. 2020, run C). The
log g values are derived from the spectroscopic and photometric elements rather than
quoted, via `g_i = 2 pi sqrt(1-e^2) K_j / (P r_i^2 sin i)`. This expression needs no
absolute masses and reproduces the published values to 0.002 dex, which the script asserts.

### Result

| configuration | primary Teff | secondary Teff | R2/R1 | chi2 |
|---|---|---|---|---|
| log g declared, dilution fitted | **6342.5 K (+0.52%)** | **5227.0 K (+4.33%)** | 1.5416 (-5.1%) | 425,869 |
| log g free | 6019.7 K (-4.60%) | 4900.3 K (-2.19%) | 1.5459 | 412,882 |
| log g declared, dilution frozen | 6449.4 K (+2.21%) | 5179.8 K (+3.39%) | n/a | 1,853,578 |

The primary is recovered to 0.52 per cent, within the 2-3 per cent that math.md 9.6 gives
as sufficient for template selection. The secondary is not, at +217 K or 4.3 per cent. The
radius ratio, which is not given to the fit, is 5 per cent low from spectroscopy alone
against a photometric measurement.

Freeing log g reproduces on real data the failure described in the tutorial: log g goes to
the lower limit of its prior (3.000, the grid edge) and both temperatures decrease with it,
while chi-square improves. The correlation report is empty, because a parameter at a bound
does not vary and the curvature at the optimum then does not show the degeneracy that
produced the result. A flagged correlation is evidence of a degeneracy, but an empty report
is not evidence of its absence.

### Re-run at the declared widths and the unrounded period (2026-10-15)

Harness: `scripts/aiphe_labels_bench.py` at 5bc9658, unchanged. Wall-clock times are not
compared. Each exposure is modelled at its declared width (`lsf_sigma_v={"HARPS": PER_EPOCH}`:
a Gaussian σ of 1.107 km/s for the 30 HAM and 1.591 km/s for the 6 EGGS exposures), and the
velocities are held at the published orbit with P = 24.592483 d. At the 36 epochs these
velocities differ from those at 24.5924 d by at most 0.082 km/s (RMS 0.050 km/s), a tenth
of a model pixel. The model grid has 7,582 pixels, against 7,578 when the HAM width set its
margin, and the label fit uses 15,164 component pixels against 15,156.

The library build differs as well. Since D62 the registry builds `bosz2024-fgk-r20000` as
cache version 2. BOSZ publishes no model at 5750 K, log g 3.0, [M/H] -0.75, and version 2
fills that node by linear interpolation along [M/H], so that the 455 nodes form a complete
box and the label fit interpolates with the Catmull-Rom cubic
([D62, item 4](#the-second-run-d62-2026-09-10-the-epoch-velocities-as-a-product-the-noise-model-the-scan-the-library)).
The run of 2026-08-27 read version 1, 454 nodes, which the fit interpolated piecewise
linearly over a triangulation.

| configuration | primary Teff | secondary Teff | R2/R1 | chi2 |
|---|---|---|---|---|
| log g declared, dilution fitted | **6313.9 K (+0.06%)** | **5224.9 K (+4.29%)** | 1.5297 (-5.8%) | 419,615 |
| log g free | 5966.0 K (-5.45%) | 4875.9 K (-2.68%) | 1.5844 (-2.4%) | 407,932 |
| log g declared, dilution frozen | 6385.3 K (+1.19%) | 5148.1 K (+2.76%) | n/a | 427,533 |

The primary is recovered to 0.06 per cent (+3.9 K) and the secondary is 4.29 per cent
(+214.9 K) too hot, against +0.52 and +4.33 per cent on 2026-08-27. The secondary remains
outside the 2-3 per cent of math.md 9.6, and the radius ratio is 5.8 per cent low (5.1 per
cent before). The fitted light fractions are 0.5086 and 0.4914 against the assumed 0.5441
and 0.4559, [M/H] is -0.050, v sin i is 2.22 and 2.20 km/s, and the formal Teff errors are
16.3 and 12.7 K. The notebook, regenerated with this configuration and its own v sin i
prior (0.1 to 30 km/s, against 0.5 to 25 km/s in the script), gives 6314.5 K, 5224.7 K and
R2/R1 = 1.5300.

With log g free both gravities fall, to 3.465 and 3.023 (3.488 and 3.000 in the notebook),
the temperatures fall by 5.45 and 2.68 per cent, and chi-square decreases by 11,684. The
correlation report is again empty. At the optimum the largest correlation between two
labels is 0.75 (the primary's Teff and log g), below the reporting threshold of 0.95. With
the dilution frozen at the blackbody estimate the primary is 75 K and the secondary 138 K
too hot, against +4 and +215 K with the dilution fitted.

The current code rejects `compare="matched"` for this library: BOSZ is broadened to
R = 20,000 (σ = 6.37 km/s), more than the HARPS profile, and a template cannot be sharpened
by a convolution. With the library's resolving power left undeclared, which reproduces the
computation of 2026-08-27, matched gives 6293.3 and 5242.6 K, v sin i of 0.59 and 0.54 km/s
against the prior's lower bound of 0.5 km/s, and a chi-square of 1,785,910. That is 4.26
times the native value, as on 2026-08-27, against the 4.91 the kernel predicts.

### Effect of the width, the period and the library build (2026-10-15)

The changes were applied one at a time with the functions and configurations of
`aiphe_labels_bench.py`, its module constants switched. The harness, the results and the
logs are in `internal/research/2026-10-15-aiphe-labels/`. Log g declared, dilution fitted:

| library build | line-spread width | period [d] | primary Teff [K] | secondary Teff [K] | R2/R1 | chi2 |
|---|---|---|---|---|---|---|
| version 1 | HAM width for all 36 | 24.5924 | 6331.0 | 5269.5 | 1.5155 | 425,696 |
| version 2 | HAM width for all 36 | 24.5924 | 6314.7 | 5225.4 | 1.5302 | 425,203 |
| version 2 | HAM width for all 36 | 24.592483 | 6315.5 | 5224.3 | 1.5304 | 422,402 |
| version 2 | declared per exposure | 24.5924 | 6316.1 | 5224.1 | 1.5314 | 422,439 |
| version 2 | declared per exposure | 24.592483 | 6313.9 | 5224.9 | 1.5297 | 419,615 |
| version 1 | declared per exposure | 24.592483 | 6334.8 | 5268.3 | 1.5171 | 420,080 |

On version 2 the declared widths alone move the two temperatures by +1.5 and -1.3 K, the
unrounded period alone by +0.9 and -1.1 K, and the two together by -0.8 and -0.5 K, so the
effects do not add. Each fit stops at its limit of 400 L-BFGS steps, with final gradient
norms of 3 to 33, and differences of one or two kelvin are within the variation of that end
point. With the dilution frozen the four fits agree to 1.1 K. With log g free, where the fit
follows the degeneracy and stops with gradient norms of up to 400, they spread over 24 and
19 K. Together the two changes alter the disentangled spectra by an RMS of 0.0025 and 0.0030
in normalized flux, about a sixth of their median posterior standard deviation. Neither the
width nor the period has a measurable effect on the labels. Chi-square decreases from
425,203 to 419,615 across the four rows, but each row fits a different disentangling, with
its own `d_hat`, standard deviations and pixel count, so the values do not rank the
configurations.

The difference from the figures of 2026-08-27 comes from the library build. On version 1
the end point of the fit depends on settings that change neither the data nor the model, as
D62 found on simulated spectra. The version-1 runs below differ in the code (5bc9658, or
ee8e46d of 2026-08-27), the v sin i prior (the script's or the notebook's), the width and the
period; the version-2 runs in the prior, the width and the period. Their end points span:

| configuration | version 1 (4 runs) | version 2 (5 runs) |
|---|---|---|
| log g declared, dilution fitted: Teff [K] | 6331.0 to 6383.3; 5214.1 to 5269.5 | 6313.9 to 6316.1; 5224.1 to 5225.4 |
| log g declared, dilution frozen: Teff [K] | 6387.0 to 6446.6; 5114.9 to 5264.3 | 6384.9 to 6386.2; 5147.5 to 5148.3 |
| log g free: primary log g | 3.600 to 3.954 | 3.465 to 3.514 |

The fixed-log-g row of 2026-08-27 is the output of the notebook of that date. The code of
that date reproduces it to the last digit (6342.503 K, 5226.975 K, chi-square 425,869.2)
with the notebook's v sin i prior, and gives 6383.3 and 5214.1 K with the script's. The
temperatures recorded on 2026-08-27 therefore carried an uncertainty of about 50 K from the
piecewise-linear interpolant, which the complete box removes. The primary's change from
6342.5 to 6313.9 K is of that size. The near-agreement of the secondary between the two
dates (5227.0 and 5224.9 K) is not evidence of stability, since the version-1 runs of the
same configuration span 5214.1 to 5269.5 K.

Two entries of the 2026-08-27 table come from other runs. Its frozen-dilution row
(6449.4 K, 5179.8 K, chi-square 1,853,578) is not a native fit: with the code and the
notebook of that date the native fit gives 6444.4 and 5264.3 K and a chi-square of 435,714.
The radius ratio of its free row, 1.5459, is reproduced by neither prior (1.6028 with the
notebook's, 1.5141 with the script's).

### Change of the default comparison mode from matched to native

`compare="matched"` convolves both the model and the data with the declared LSF before
comparing them, on the argument that `d_hat` is a regularized partial deconvolution. It was
the original default. On AI Phe it placed both components at the lower limit of their
`v sin i` prior (0.14 and 0.46 km/s) and gave a larger chi-square than `native`:

| mode | primary Teff | secondary Teff | v sin i | chi2 |
|---|---|---|---|---|
| `matched` | 6319.5 K (+0.15%) | 5280.1 K (+5.39%) | 0.14 / 0.46 km/s | 1,813,881 |
| `native` | 6342.5 K (+0.52%) | 5227.0 K (+4.33%) | 2.23 / 2.21 km/s | 425,869 |

Convolving the residuals correlates them over the kernel width while the likelihood remains
diagonal, so chi-square is over-counted by the effective-sample-size factor `1/sum(k^2)`.
At sigma_LSF = 1.38 px that predicts 4.91 and the fit measured 4.26, the whole difference
between the two modes. The mis-specified likelihood does not only inflate chi-square:
`v sin i` absorbs it. The default is now `native`. `matched` is appropriate only once a
residual-covariance model represents the correlation it creates.

The closed-loop test cannot detect this. Its injected rows do not pass through an LSF or a
disentangling, so they are intrinsic spectra and both modes recover them (matched is better
at S/N 1000: -0.1 K against -4.6 K). Only real data that have been through a deconvolution
separate the two modes.

### Microturbulence as the cause of the secondary offset (negative result)

The first candidate cause of the secondary's offset was the library's fixed
microturbulence. BOSZ provides xi in {0, 1, 2, 4} km/s and the registry fixes it at 2. A K
subgiant requires nearer 1.3, and too much microturbulence makes the model's metal lines
too strong, which a fit can compensate by raising Teff. The sign is as required: at the
t5250/g3.5 node, xi = 2 gives 8.45 per cent more equivalent width than xi = 1 (2026-08-27,
definition not recorded; 11.6 per cent over 5150-5250 A at [M/H] 0 on 2026-10-19, from the
same BOSZ files), so a 160-node library was rebuilt at xi = 1: Teff 4500-6750 K, log g
3.0-4.5, [M/H] -0.50 to +0.25.

On 2026-08-27 the secondary's offset increased (+292 K against +273 K), and chi-square with
it (1.97e6 against 1.81e6), while [M/H] rose by 0.10 dex. Those chi-square values are about
4.3 times those of a native fit, the inflation of `compare="matched"`, then the default
([above](#change-of-the-default-comparison-mode-from-matched-to-native)).

The test was repeated in native mode on 2026-10-19 with the configuration of the re-run of
2026-10-15: each exposure at its declared width, P = 24.592483 d, log g declared, dilution
fitted. Both libraries cover the 160 nodes, at xi = 2 and xi = 1, and were built from the
cached BOSZ files by the current ingest. They form a complete box, so the fit interpolates
with the Catmull-Rom cubic. The xi = 2 build is identical to the same nodes of the registry's
version-2 build, and the xi = 1 build to that of 2026-08-27. The Teff and [M/H] priors are
confined to the box. Both fits converged, in 688 and 990 L-BFGS steps:

| xi | primary Teff | secondary Teff | [M/H] | v sin i [km/s] | R2/R1 | chi2 |
|---|---|---|---|---|---|---|
| 2 km/s | 6314.7 K (+0.08%) | 5225.2 K (+4.29%) | -0.050 | 2.21 / 2.20 | 1.5299 | 419,616 |
| 1 km/s | 6285.8 K (-0.38%) | 5263.5 K (+5.06%) | +0.089 | 2.00 / 2.00 | 1.5258 | 454,292 |

At xi = 1 the secondary's offset increases from +215 to +254 K, chi-square by 34,677 (8.3
per cent) and [M/H] by 0.14 dex, while the primary falls by 29 K. With the dilution frozen
at the blackbody estimate (both fits converged), the secondary rises by 21 K, the primary by
0.9 K, [M/H] by 0.14 dex and chi-square by 40,419. The conclusion of 2026-08-27 holds in
native mode: the fixed xi = 2 does not explain the secondary's offset, and [M/H] moves with
xi, the [M/H]-xi degeneracy that math.md 9.2 describes. With the 160 nodes at xi = 2 the fit
agrees with the 455-node library to 1 K. The results and logs are in
`internal/research/2026-10-19-aiphe-recheck/`.

Most of the secondary's offset remains unexplained. Three candidates are untested: a 100 A
window constraining temperature far more strongly for an F star than for a K subgiant, the
published 5010 K being a photometric/SED temperature rather than a spectroscopic one, and
the assumed light fractions, which the fitted radius ratio only partly absorbs.

### Caveats on these numbers

The formal Teff errors (17.6 and 6.5 K on 2026-08-27, 16.3 and 12.7 K on 2026-10-15)
contain no information: they are the curvature of an optimum on correlated residuals, and
`summary()` states this whenever it prints them.
`refit_draws` gives the number to quote and was not run for this record. HARPS provides no
error array, so the weights are albireo's own estimate (the z-RMS 2.64 noted in the
D-numbered AI Phe disentangling entry applies here too). This is a validation on one
system, one window and one library, not a survey.

## Epoch velocities by N-dimensional correlation (2026-09-01)

Machine: the same desktop, CPU only, float64. Harness: `scripts/todcor_bench.py`, offline
and reproducible. The fixture is an SB2 simulated through the package's operator stack (LSF
sigma 5 km/s, rebin onto a 0.05 Å native grid, light 0.6/0.4, barycentric motion). The
templates are the injected component spectra on a 1 km/s grid (five pixels per LSF sigma).
Every number here describes the estimator and excludes template mismatch, which a real star
adds (see the end of this section).

### Equivalence to TODCOR

On a uniform grid with uniform weights and the data on the model grid, albireo's
weighted-least-squares surface reproduces Zucker & Mazeh's (1994) symmetric two-dimensional
correlation (light ratio maximized out), their original fixed-ratio expression, and the
least squares with the scale held fixed. Each agrees to 1e-10 with an independent NumPy
transcription of the published formulae (`tests/test_todcor.py`, the three identity tests).
The rest of this section covers data the published form does not accept.

### Precision, bias and calibration against S/N

The table uses sixteen noise realizations of eight epochs each, fixed light fractions and
profiled errors (Zucker 2003). The last column takes the declared weights at face value:

| S/N | star | bias [km/s] | scatter [km/s] | mean quoted sigma [km/s] | pull rms | pull rms (ivar errors) |
|---|---|---|---|---|---|---|
| 30 | A | -0.0233 +- 0.0142 | 0.1604 | 0.1702 | 0.957 | 0.953 |
| 30 | B | +0.0208 +- 0.0168 | 0.1901 | 0.1923 | 0.999 | 0.993 |
| 100 | A | -0.0070 +- 0.0043 | 0.0484 | 0.0510 | 0.961 | 0.958 |
| 100 | B | +0.0065 +- 0.0051 | 0.0573 | 0.0577 | 1.005 | 0.999 |
| 300 | A | -0.0023 +- 0.0014 | 0.0161 | 0.0170 | 0.960 | 0.957 |
| 300 | B | +0.0021 +- 0.0017 | 0.0192 | 0.0192 | 1.007 | 1.001 |

The quoted errors are calibrated: the pull rms is between 0.96 and 1.01 at every S/N,
reproducing Zucker's (2003) Figure 4 for the weighted, projected, sub-pixel version. The
profiled and declared-weight errors agree because the noise was injected at the declared
level. The rescaling matters only on real data. The scatter scales as 1/(S/N) from 0.16 to
0.016 km/s, a sixtieth of a pixel at S/N 300. There is a bias of a few thousandths of a
km/s, of opposite sign in the two components and independent of S/N (−0.002 / +0.002 km/s
at S/N 300, about 1.5 sigma each). It is the shift-interpolation systematic of the next
table, at the 0.002–0.006 px level this grid sampling predicts, not a property of the noise.

### Pixel locking of the shift operator against template sampling

The linear shift operator blurs a template at half-pixel shifts, which adds a
one-pixel-periodic ripple to the chi-square and moves the minimum toward integer shifts
(math.md §10.3). It was measured on noiseless data simulated at 0.25 km/s. The templates
were rebinned onto coarser grids so that the template interpolation error is real and not
an inverse crime, and the injected velocities span a whole pixel of the coarsest grid in
eighths:

| template dv [km/s] | LSF sigma [px] | estimate 0.1/sigma_px^2 [px] | max abs error [px] | max abs error [km/s] | rms error [km/s] |
|---|---|---|---|---|---|
| 0.50 | 10.0 | 0.0010 | 0.0022 | 0.0011 | 0.0007 |
| 1.00 | 5.0 | 0.0040 | 0.0058 | 0.0058 | 0.0033 |
| 2.50 | 2.0 | 0.0250 | 0.0153 | 0.0382 | 0.0173 |
| 5.00 | 1.0 | 0.1000 | 0.0293 | 0.1463 | 0.0967 |

The order-of-magnitude estimate is correct within a factor of three either way. The
documentation quotes it as an estimate and this table as the measurement. Three or more
pixels per LSF sigma keep the systematic below a hundredth of a pixel, while at one pixel
per sigma it is a tenth of a km/s, the size of a good epoch error. `Fit.templates()`
therefore upsamples to three per sigma, and `todcor` warns below two.

### One-dimensional and two-dimensional correlation as the components blend

The same spectra were correlated against the primary's template alone (the one-dimensional
CCF, `todcor` with one template) and with the two-dimensional fit, over a range of injected
separations of the two stars' lines, at S/N 200:

| separation [km/s] | 1-D primary error [km/s] | 2-D primary error [km/s] | 2-D secondary error [km/s] | 2-D sigma A | blended flag |
|---|---|---|---|---|---|
| 0 | -1.924 | +0.010 | -0.001 | 0.024 | no |
| 5 | -2.369 | -0.023 | +0.056 | 0.026 | no |
| 10 | -2.743 | +0.019 | +0.022 | 0.025 | no |
| 20 | -0.990 | +0.026 | +0.047 | 0.026 | no |
| 40 | -0.267 | +0.003 | -0.018 | 0.025 | no |
| 80 | -0.148 | +0.028 | -0.007 | 0.026 | no |
| 120 | +0.621 | -0.019 | +0.012 | 0.026 | no |
| 160 | -0.316 | +0.001 | +0.065 | 0.025 | no |

The one-dimensional error reaches 2.7 km/s at 10 km/s separation, a hundred times the
two-dimensional quoted error, and it does not vanish when the lines separate. A secondary
with 40% of the light contaminates the primary's peak at every separation, with a sign set
by which of its lines fall near the primary's (+0.6 km/s at 120 km/s). The two-dimensional
fit is unbiased throughout because the contaminant is in the model, and its error does not
depend on separation. The blending flag is correctly never set here: two different spectra
at the same velocity remain separable because their line lists differ, and the flag depends
on the covariance, not on the velocity difference. It is set for twin spectra at one
velocity (`test_twin_stars_at_the_same_velocity_are_flagged_blended...`), the degenerate
case.

### Wall clock

The runs use fixed light, one instrument and a coarse search with a stride of five template
pixels (the LSF sigma). The table gives the minimum of three after a warm-up, and the
compile:

| window [A] | native pixels | search range [km/s] | coarse step [px] | compile + first epoch [s] | per epoch [s] |
|---|---|---|---|---|---|
| 60 | 220 | +-100 | 5 | 0.23 | 0.007 |
| 60 | 220 | +-300 | 5 | 0.11 | 0.007 |
| 60 | 880 | +-100 | 5 | 0.01 | 0.006 |
| 60 | 880 | +-300 | 5 | 0.10 | 0.006 |
| 60 | 3520 | +-100 | 5 | 0.22 | 0.011 |
| 60 | 3520 | +-300 | 5 | 0.11 | 0.012 |
| 2000 | 39680 | +-100 | 5 | 0.39 | 0.081 |
| 2000 | 39680 | +-300 | 5 | 0.25 | 0.125 |

A whole optical range (2000 Å at 0.05 Å, forty thousand pixels, the orders of one echelle
spectrum) over ±300 km/s takes 0.13 s per epoch on the CPU. The compile takes a quarter of
a second per distinct (instrument, pixel count) shape. A BLOeM-sized survey (929 stars × 25
epochs of ~2000 pixels) takes minutes rather than hours. The cost is dominated by the pair
Gram matrix, one matrix product of size pixels × shifts², an operation suited to a GPU when
the window and the search range are both large. The example's twelve epochs of ten thousand
pixels take 0.6 s including everything but the compile.

### Three components

| star | rms error [km/s] | mean quoted sigma [km/s] | pull rms | recovered light |
|---|---|---|---|---|
| A | 0.0251 | 0.0313 | 0.816 | 0.500 |
| B | 0.0413 | 0.0389 | 1.098 | 0.300 |
| C | 0.0645 | 0.0649 | 0.962 | 0.200 |

The light fractions 0.5/0.3/0.2 were fitted freely at S/N 200 over ±80 km/s, and four
epochs took 1.3 s including the compile. The 20% component, a TRICOR tertiary, is recovered
to 0.06 km/s with a calibrated error, and its light fraction to three decimals. The search
grid grows as the cube of the shift count, so the range was kept narrow. Beyond three
components the docstring recommends narrowing `v_range` and coarsening `coarse_step`.

### Scope of these numbers

These numbers measure the estimator against its own templates. A real star adds template
mismatch (the wrong temperature, gravity or rotation, or a disentangled component's own
noise and null-space contamination, §5.1), which is outside the quoted error. According to
the literature cited in `docs/tutorials/labels.md` (Posbic et al. 2012), its main effect is
a constant zero point per component rather than a loss of precision. The one check here
that resembles real data is the self-consistent loop in `examples/12_todcor.py`. Against
the components recovered by a MAP disentangling of the packaged example, the velocities are
recovered to 0.13 and 0.10 km/s rms once each component's zero point is removed. The
Keplerian fitted to them returns *K* to 0.05%, and the reduced chi-square of the correlation
is 1.005. AI Phoenicis, where every element has a published value and the templates would
be the label fits above, is the next acceptance test and has not been run.

## The pipeline in worker processes (2026-09-01)

Machine: the same desktop, CPU only, float64. Harness: `scripts/pipeline_bench.py`,
offline. The batch is eight simulated stars (the pipeline's own toy star, a two-component
SB2 drawn from `albireo.simulate.synthetic_library` at known labels, 8 epochs of 725 native
pixels each, S/N 120), identical except for the noise seed. The label stage and the figures
are off, so the timing covers the stages every star requires: the conjunction scan and
60 L-BFGS steps of disentangling on an 893-pixel grid, the velocity table against the fit's
own components, the orbit fit, and the products. One warm-up star is run in-process first,
so that the compile precedes the in-process timing. Every worker also compiles once. Another
project's test suite was running during the first four rows and had finished before the last
two. The capped eight-worker point was measured in both states and agreed to 0.1 s.

| workers | threads per worker | batch wall-clock time [s] | mean per star [s] | speedup |
|---|---|---|---|---|
| 1 (in-process) | 32 | 132.2 | 16.5 | 1.00× |
| 2 | 16 | 101.4 | 24.0 | 1.30× |
| 4 | 8 | 66.7 | 29.9 | 1.98× |
| 8 | 4 | 54.0 | 43.5 | 2.45× |
| 8 | 32 (cap off) | 54.7 | 43.0 | 2.42× |

Workers reduce the batch time sub-linearly. Four workers finish the batch twice as fast as
one process and eight 2.5× as fast, while the mean wall-clock time per star rises from 16.5
to 43.5 s as the workers share the machine. A single in-process star is not a serial
program: XLA's CPU backend already distributes the banded solve and the operator assembly
over the cores. The extra processes therefore overlap only the serial remainder of each star
(compilation, the Python loop of the 41-point conjunction scan, the orbit fit, the writing),
which bounds the gain.

The one thread setting that the comparison varied made no measurable difference. The
pipeline caps each worker's BLAS and OpenMP threads at `cpu_count // jobs`
(`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`) and sets
`--xla_cpu_multi_thread_eigen=false`. The run labelled "32 (cap off)" set that flag to true
and kept the BLAS and OpenMP caps, which were 4 threads per worker in both eight-worker
runs; it finished the same batch in 54.7 s against 54.1 s.
XLA's own thread pool was capped in neither run: the `intra_op_parallelism_threads` token
that the pipeline also set is not an XLA flag and was ignored. This paragraph stated before
2026-10-21 that the run compared XLA and BLAS thread caps, which it did not; the token is no
longer set. The BLAS and OpenMP caps are kept as a precaution, because oversubscription has
been observed on this machine in BLAS-heavy stages (the re-run's 32-thread OpenBLAS). Their
effect on this workload has not been measured.

`jobs="auto"` is `cpu_count // 4`, eight on this machine, the last capped row. More workers
than cores gain nothing on a CPU: once the serial remainder is overlapped the batch is
compute-bound, and each worker holds its own XLA runtime (a few hundred megabytes) and its
own copy of the shared configuration.

Two cases were not measured. The label stage is the most expensive part of a full run
(~50 s against ~30 s of disentangling on this star in fast mode) and scales the same way,
being one more in-process JAX program per star. On a GPU the in-process star would be
faster and the workers' overlap smaller.

## Gaia RVS: disentangling and velocities on simulated double-lined binaries (2026-09-10)

Machine: the same desktop, CPU only, float64. Harness: `scripts/gaia_rvs_benchmark.py`,
which calls `albireo.benchmark.run_benchmark` and writes the full report with its figures,
`rows.csv` and `summary.json`, from which the numbers below are copied. Every star is run
as a user runs it, through `run_pipeline` from a `StarConfig`, and every metric comes from
the pipeline's truth block, so the harness adds nothing the pipeline does not report.
Research notes cited by file name in this section are in the repository under
`internal/research/2026-09-09-gaia-rvs-benchmark/`.

**Systems recovered in the other order (note of 2026-10-21).** Two defects of the
comparison with the injected values, fixed on 2026-10-21, affect the tables of this section
through the runs whose components came out in the other order (the row "components
recovered in the other order", up to 26 percent of the orbit and blind tiers). The orbital
elements were not exchanged with the components, so the conjunction of such a run was
compared with the other star's. The error is half a phase on a circular orbit, and 0.2 to
0.5 of a phase on the eccentric orbits of these populations, depending on e and ω.
`benchmark.collect` divided the semi-amplitude difference of each component of such a run
by the injected semi-amplitude of the star it was not compared with, so each relative error
was off by a factor of about q or 1/q. The rows "abs(d t_conj) [phase]", "abs(dK1 / K1)",
"abs(dK2 / K2)" and "K1 and K2 within 5%" include these errors and were not recomputed.
The pulls of the semi-amplitudes and the velocities, and the other rows, are not affected.

**Simulation.** Each system's two components are BOSZ 2024 spectra (`bosz2024-fgk-rvs`,
R = 20,000) at the labels the dwarf sequence gives for the masses, rotationally broadened,
and broadened to the RVS resolving power of 11,500 by the quadrature width. They are
shifted on the relativistic log-wavelength grid, combined at the RVS light fractions (the
library's continua times the radius ratio), and observed at the epochs of the cadence
model. Photon noise is added per 0.245 A detector pixel at the S/N the ESA predictive
formula gives for the system's G_RVS and one transit per epoch. The detector spectrum is
then delivered on the DR4 epoch grid (0.025 nm, 961 samples from 846.0 to 870.0 nm) by
linear interpolation with the variance propagated. The delivered noise is therefore
correlated, as the archive's will be (lag-1 coefficient 0.27 on this grid, 0.81 on the DR3
mean-spectrum grid), and this is not declared to the pipeline. Wavelengths are vacuum and
barycentric.

**Two populations.** The first is the field as a magnitude-limited double-lined survey
observes it: 20 systems drawn (`--n 20 --seed 3`) from the Moe & Di Stefano (2017) period,
mass-ratio and eccentricity distributions. The primary mass function is weighted by the
survey volume, each pair is kept in proportion to the volume its combined light reaches,
and the largest velocity separation has a floor of 40 km/s. G comes from the Gaia
double-lined sample's distribution and the transit count from the scanning-law model over
the DR4 span. One system with four transits was left out (the harness requires ten). The
quartiles of the 20 drawn are P 4.8 / 34 / 267 d, e 0 / 0.43 / 0.65,
K1 + K2 57 / 70 / 122 km/s, q 0.87 / 0.94 / 0.98, F2/F1 0.62 / 0.81 / 0.89,
Teff1 6100 / 6400 / 6700 K, G_RVS 8.5 / 9.2 / 10.1 and transits 28 / 40 / 53. Two eclipse.
Half the pairs are twins with q > 0.95, as in a magnitude-limited double-lined sample. One
pair has a secondary with 5 percent of the light (q 0.54, P 117 d, e 0.72), and one a
period of 844 days over the 1998-day span.

The second population is real: the first 16 double-lined orbits (`SB2` and `SB2C`
solutions) the Gaia archive returns from `nss_two_body_orbit`. Each has its
`binary_masses` where the catalogue gives them (else masses from the sequence at the Gaia
temperature and the catalogue's semi-amplitude ratio), the catalogue's period,
eccentricity, argument of periastron, semi-amplitudes and systemic velocity, the
inclination that reconciles the masses with the semi-amplitudes, the DR3 number of good
transits, and G_RVS from G and G_RP. Systems the library cannot render (a primary above
7000 K) are left out and named. The others are observed on the DR4 epoch grid with their
DR3 transit counts: the sample DR4 will contain, at a fraction of the epochs it will have.
Fourteen systems ran (46 runs). One run failed on the first pass at a starting value on the
range's bound and completed on the rerun after a guard was added. The quartiles are
P 3.1 / 5.9 / 8.6 d, e 0.013 / 0.068 / 0.36, K1 + K2 105 / 141 / 187 km/s,
q 0.93 / 0.96 / 0.98, F2/F1 0.76 / 0.85 / 0.96, Teff1 5800 / 6200 / 6700 K,
G_RVS 7.4 / 8.5 / 9.7 and transits 12 / 15 / 16. Four eclipse. Where the catalogue lists
the less massive star first, the components are exchanged. Until 2026-10-21 the new first
component kept the other star's argument of periastron, which mirrors its velocity curve.
Four eccentric systems of this population (e = 0.013, 0.050, 0.087 and 0.468) were built
that way. Their injected values are self-consistent, so the scores below stand, but their
curve shapes differ from the catalogue's, materially at e = 0.468; a population rebuilt
from the archive gives them ω + π.

**Tiers.** Every system is simulated once and analysed under four declarations, each a
`StarConfig` in the pipeline's own vocabulary:

| tier | period | conjunction | elements | light fractions | label priors |
|---|---|---|---|---|---|
| oracle | known (Gaussian, width 1e-4 P) | known | known (e, omega held) | injected | narrow (300 K, 0.3 dex) |
| eclipsing | known | known (an eclipse ephemeris) | free | injected | narrow |
| orbit | known to a Gaia solution's precision | scanned | free | measured by correlation | wide |
| blind | searched (bootstrap from library templates) | scanned | free | measured by correlation | wide |

The eclipsing tier runs only on the eclipsing systems. The oracle tier measures the
disentangling and the velocities alone. The blind tier measures what the pipeline delivers
from the spectra alone. The semi-amplitudes are a range of 2 to 250 km/s wherever they are
not declared, the same for every system.

**The field population: 19 systems, 59 runs, none failed.** Entries are the median and the
16th to 84th percentile over each tier's systems, from `summary.json`. The semi-amplitudes
come from two sources, the Keplerian of the disentangling and the orbit fitted afterwards
to the velocity table, because they fail differently.

| quantity | oracle (19) | eclipsing (2) | orbit (19) | blind (19) |
|---|---|---|---|---|
| abs(dK1 / K1) [%], disentangling | 1.69 (0.15 to 14.8) | 1.69 (1.65 to 1.73) | 1.78 (0.45 to 56.7) | 2.11 (0.31 to 13.6) |
| abs(dK2 / K2) [%], disentangling | 0.72 (0.12 to 8.8) | 0.67 (0.61 to 0.74) | 2.61 (0.28 to 25.2) | 12.2 (0.45 to 100) |
| K1 and K2 within 5%, disentangling | 63% and 79% | 100% and 100% | 74% and 58% | 63% and 42% |
| abs(dK1 / K1) [%], velocity table | 1.79 (0.28 to 14.7) | 1.67 (1.55 to 1.79) | 1.84 (0.33 to 32.6) | 1.78 (0.27 to 87.6) |
| abs(dK2 / K2) [%], velocity table | 2.5 (0.16 to 23.7) | 0.31 (0.26 to 0.36) | 2.87 (0.22 to 29.5) | 19.4 (0.47 to 121) |
| K1 and K2 pull rms, velocity table | 3.3 and 6.3 | 4.2 and 0.7 | 5.9 and 13.7 | 2.0 and 6.3 |
| components recovered in the other order | 0% | 0% | 21% | 5% |
| abs(dP / P) from the table | 3.1e-5 | 4.1e-6 | 2.5e-5 | 4.2e-4 |
| abs(de) | 0.004 | 0.008 | 0.004 | 0.017 |
| abs(d t_conj) [phase] | 0.0012 | 0.0027 | 0.0075 | 0.084 |
| abs(d gamma) [km/s] | 0.10 | 0.11 | 0.21 | 0.27 |
| epoch velocity rms, A and B [km/s] | 1.35 and 1.95 | 2.23 and 2.21 | 1.42 and 2.25 | 3.5 and 14.2 |
| epoch velocity pull rms, A and B | 1.49 and 1.23 | 1.33 and 1.21 | 1.44 and 1.61 | 3.8 and 3.1 |
| spectrum correlation, A and B | 0.92 and 0.80 | 0.90 and 0.91 | 0.89 and 0.78 | 0.92 and 0.74 |
| abs(dTeff), A and B [K] | 130 and 179 | 143 and 262 | 255 and 561 | 302 and 453 |
| abs(dlog g), A | 0.20 | 0.28 | 0.29 | 0.33 |
| period search recovered within 2% | | | | 58% (11 of 19) |
| wall-clock time per star [s], 8 workers | 476 (296 to 641) | 533 | 742 (579 to 978) | 647 (460 to 1650) |

The velocity separation determines the recovery more than the magnitude or the transit
count. Ten of the nineteen systems have a largest velocity separation above four
line-spread widths (about 100 km/s): nine with P < 25 d and the eccentric 117-day pair.
Under the oracle tier all ten had both semi-amplitudes within 1.7 percent, seven within
0.7. Under the orbit tier all were within 2.3 percent except the faint companion of the
117-day pair (4.2). Under the blind tier seven of the ten were within 2.1 percent. The
exceptions were a twin whose period was found at a third of its value (P = 3.95 d, both
semi-amplitudes then 10 percent off) and two secondaries at 3.6 and 6 percent. The
recovered spectra of the ten correlated with the injected ones at 0.85 to 0.99. The nine
below four widths (K1 + K2 of 34 to 72 km/s, seven with P > 130 d and e of 0.4 to 0.7,
11 to 62 transits, S/N of 7 to 11 per pixel) had oracle-tier primary errors of 3 to 32
percent and secondary errors of 0.1 to 76, larger under the other tiers, and spectra
correlating at 0.4 to 0.7. The lines of such a pair never separate by more than two
resolution elements, and no cadence compensates for that. G_RVS and the transit count order
the residuals only within the separated group.

The blind period search recovered 11 of 19 within 2 percent: every system with P < 50 d
but one (the 3.95-day twin above, found at 0.30 of its period), and the 117-day pair,
whose primary alone produced the periodogram signal. All seven with P > 130 d failed,
going to aliases at 0.0003 to 0.09 of the true period. The scanning law's day-scale
structure, sampled 11 to 62 times over the 1998-day span, aliases a slow orbit whose
semi-amplitudes are one resolution element.

The two sources of K fail differently. For the four systems with a faint secondary (F2/F1
of 0.05 to 0.17) the disentangling recovered K2 to 0.1 to 8 percent under the oracle tier.
Under the blind tier it recovered that of the 5 percent companion to 0.02 km/s, once the
semi-amplitudes were started from the table. The correlation table gave zero for that
companion in every tier (the template of a 5 percent secondary aligns with the primary's
lines, and the pipeline flags the disagreement with the disentangling). The table's formal
errors were too small. The semi-amplitude pull rms was 3 to 6 in the tiers where the orbit
is known, with the scatter about the Keplerian above the per-epoch errors for the poorly
separated systems. The epoch-velocity pulls were 1.2 to 1.5 (the delivered grid's noise
correlation of 0.27 was not in the noise model, which took the per-epoch errors as white).

Twins were recovered in the other order in four of the nineteen orbit-tier runs and one
blind run. At q of 0.98 with the light fractions measured rather than declared, the
mass-order convention could not distinguish the components, and the fit converged with K_A
above K_B by the 2 percent the data allow. The truth comparison recognises the exchange and
evaluates the recovery in that order, in which these runs are as good as the rest (0.1 to
2.3 percent). The eclipsing tier, where the light fractions are declared, kept the order.

The label fit's temperatures were 130 K (primary) and 180 K (secondary) from the injected
values under the oracle tier, and 250 to 300 K and 450 to 560 K under the wide priors of
the orbit and blind tiers. The primary's error was negative in fifteen of nineteen oracle
runs, a bias that needs separate study. Surface gravity was recovered to 0.2 to 0.3 dex.
The light fraction the label fit measures agreed with the declared one to 0.008 under the
oracle tier and to 0.03 to 0.05 where the fractions were themselves measured by
correlation.

Starting the semi-amplitudes from a template table was a change this run required
(decision record, `internal/design.md` section 2). Before it, the orbit tier of the same
population had a median secondary error of 44 percent over its 13 completed runs, with
both semi-amplitudes of the faint-secondary system at the floor of the range. The oracle
tier, whose semi-amplitudes are declared, is unaffected.

At 100 disentangling and 80 label steps with eight workers, the wall-clock time was 476 s
per oracle star (the velocity budget follows the declared K), 742 s per orbit-tier star
and 647 s per blind star (a range of 2 to 250 km/s sets a 998 km/s budget and a 3500-pixel
grid). The 59 runs took 110 minutes.

**The Gaia DR3 orbits: 14 systems, 46 runs.** These are the archive's first sixteen
double-lined orbits (`--gaia-sb2 16`), with two left out for a primary above the library's
7000 K. The fourteen have P of 0.54 to 30 d, K1 + K2 of 29 to 296 km/s, q of 0.53 to 1.00,
F2/F1 of 0.07 to 0.98, G_RVS of 6.7 to 10.4, and 10 to 25 transits, the DR3 counts. Four
eclipse at the inclination that reconciles their masses with their semi-amplitudes. Two
are near-contact pairs at 0.54 and 0.58 d with synchronised rotation of 100 to 120 km/s.

| quantity | oracle (14) | eclipsing (4) | orbit (14) | blind (14) |
|---|---|---|---|---|
| abs(dK1 / K1) [%], disentangling | 0.27 (0.04 to 1.5) | 16.4 (8.1 to 38.6) | 12.8 (0.42 to 79) | 56 (2.9 to 88) |
| abs(dK2 / K2) [%], disentangling | 0.21 (0.05 to 0.60) | 34.5 (9.6 to 76.4) | 25 (0.47 to 62) | 57 (3.3 to 110) |
| K1 and K2 within 5%, disentangling | 100% and 100% | 0% and 25% | 43% and 43% | 21% and 21% |
| abs(dK1 / K1) [%], velocity table | 1.1 (0.18 to 4.3) | 37.6 (9.1 to 66.1) | 10.5 (0.63 to 87) | 40 (3.6 to 79) |
| abs(dK2 / K2) [%], velocity table | 0.72 (0.22 to 6.9) | 34.3 (7.7 to 73.7) | 20 (0.22 to 91) | 32 (3.4 to 109) |
| K1 and K2 pull rms, velocity table | 1.6 and 1.8 | 12.0 and 7.8 | 3.8 and 7.2 | 9.6 and 9.4 |
| components recovered in the other order | 0% | 0% | 21% | 7% |
| abs(de) | 0.005 | 0.068 | 0.046 | 0.12 |
| abs(d t_conj) [phase] | 0.0018 | 0.023 | 0.076 | 0.21 |
| epoch velocity rms, A and B [km/s] | 1.1 and 1.9 | 60 and 64 | 5.2 and 14.1 | 43 and 53 |
| epoch velocity pull rms, A and B | 1.53 and 1.39 | 38 and 40 | 4.5 and 7.7 | 41 and 33 |
| spectrum correlation, A and B | 0.89 and 0.85 | 0.76 and 0.50 | 0.81 and 0.80 | 0.79 and 0.57 |
| abs(dTeff), A and B [K] | 192 and 209 | 257 and 205 | 210 and 326 | 388 and 473 |
| period search recovered within 2% | | | | 36% (5 of 14) |
| wall-clock time per star [s], 8 workers | 369 (277 to 435) | 400 (273 to 466) | 462 (394 to 552) | 495 (378 to 811) |

This population separates the performance of the disentangling from that of its starting
values. With the orbit declared, the oracle tier recovered all fourteen systems within 4
percent in both semi-amplitudes on 10 to 25 epochs, at medians of 0.27 and 0.21 percent.
Ten were within 1 percent in the primary and thirteen in the secondary. The epoch
velocities were recovered to 1 to 2 km/s with pulls of 1.4 to 1.5. The worst system was the
0.72-day pair whose semi-amplitudes sum to 29 km/s, one line-spread width (4.1 percent on
K1). Gaia's DR3 epoch count supports this recovery when the period, the conjunction and
the elements are known.

With a semi-amplitude left as a range the same systems failed on about half the runs: 43
percent of the orbit-tier runs were within 5 percent, and 21 percent of the blind ones. The
failures come from the starting value, not from the fit that follows. A template table of
10 to 16 epochs does not give a reliable start. On the 2.81-day twins the eclipsing tier's
table had its semi-amplitudes reduced by exchanged epochs and started the fit at 37 and
32 km/s for a pair at 102 and 104. L-BFGS converged from there to 47 and 49, half the
injected values. The orbit tier's table of the same star, made with measured light
fractions, started at 130 and 127 and the fit converged to 102.2 and 103.9. On an 18.9-day
pair with a secondary rotating at 87 km/s the table started the secondary at 228 km/s for
an injected 35, and the fit stayed near it. On a 5.36-day twin the table measured neither
star, and the evenly spaced starts ended with the primary at the floor. The blind tier adds
the period search, which recovered 5 of 14 within 2 percent on 10 to 25 epochs (the field
population's 11 of 19 had 28 to 100). The rest went to aliases at 0.04 to 2.3 of the
period. The next step, not in this run, is a coarse scan over the semi-amplitudes through
the existing conjunction scan before L-BFGS on every route where they are a range.

Twins were recovered in the other order in 21 percent of the orbit-tier runs and 7 percent
of the blind, as in the field population, and are evaluated in that order. The label fit
gave temperatures 190 to 210 K from the injected values under the oracle tier on these 10
to 25 epochs, against 130 to 180 K on the field population's 28 to 100.

**Changes to albireo and open items.** Every defect the harness found is in the decision
record (D61). The changes visible to a user follow. The bootstrap of the search route
re-assigns exchanged epochs by each candidate orbit and tries the peaks of a
swap-invariant periodogram. With a degenerate bootstrap semi-amplitude the fit searches the
range and is not held at that value. A semi-amplitude declared as a range now starts at the
value from a template table fitted at the declared period, every start held strictly
inside the range. A pair recovered in the other order is recognised in the truth
comparison and flagged. The report tabulates the semi-amplitudes of the disentangling
beside the table's. The scan over the semi-amplitudes, the noise correlation in the noise
model and the temperature bias were left open and are taken up by the second run below,
which found the bias to be the library's, not the disentangling's. The scanning law's
phase and the ATLAS9 box above 7000 K, which would admit the two Gaia systems left out
here, remain open.

### The second run (D62, 2026-09-10): the epoch velocities as a product, the noise model, the scan, the library

Both populations were run again with the same simulated epochs (the same seeds) and the
same optimizer budgets, with five or six workers on the same desktop. The desktop was also
running unrelated jobs for much of the time, so the wall-clock times below are not
comparable with the first run's.

**Changes.** (1) The measured epoch velocities, one per component per epoch from TODCOR
against the disentangled components with the label fit's zero points, were a product of
every star run (`velocities.rv`), but the report gave only two statistics of them. The
benchmark now gathers them all with the injected velocity of each epoch into
`velocities.csv`, pools the usable epochs per tier, and draws every system phase-folded
against the injected orbit.

(2) The delivered grid's lag-one noise correlation (0.27 on the DR4 grid) is declared to
every tier. The disentangling runs the AR(1) noise model along the pixel index, and the
velocity table's errors include the correlation through the sandwich of math.md §10.4.

(3) A template table of a dozen epochs had started the range-K routes in the wrong basin
on half the Gaia population. A scan over the semi-amplitudes alone, at the phase the
conjunction scan had located at the wrong semi-amplitudes, found nothing on three test
systems. A phase located at semi-amplitudes a factor of three off was a quarter of a period
from the injected one. The `Disentangler` interface therefore scans the marginal
likelihood jointly over a geometric grid of every ranged semi-amplitude and eight
conjunction phases, refined twice around the best trial. The scan runs on a copy of the
declaration with the model grid at twice the pixel (a quarter of the cost at a dozen
epochs, two thirds at eighty). L-BFGS starts from the best trial when it is better than the
start. On the 2.81-day Gaia twins started at 37 and 32 km/s the joint scan returned 105.7
and 105.7 for a 102/103 pair, with the correct phase, and holding either component at its
start costs 350 to 400 nats. Two guards were added after a first rerun. A best trial with
every ranged semi-amplitude at the floor of its grid is the static-component minimum and
is rejected (it was returned for an eccentric contact pair scanned near-circular). A
component is moved from its start only when holding it there costs more than 25 nats
(holding a 7-percent secondary at its start cost 11). The template table's orbit starts a
free eccentricity where it detected one at three sigma. A dozen epochs fit an eccentricity
of 0.2 to a circular pair as readily as not, and a scan on that shape of curve lost the
same secondary.

(4) The temperature bias was not the disentangling's. A label fit on a perfect spectrum
drawn from the grid itself ended 20 to 150 K from the true labels with a chi-square above
theirs. This is because BOSZ publishes no model at 5750 K, log g 3.0, [M/H] −0.75, and that
one gap had made the whole grid fall back from the Catmull-Rom cubic to the barycentric
simplex interpolant. That interpolant is piecewise linear over an arbitrary triangulation
of the lattice, and its kinks stop L-BFGS. The gap is now filled by linear interpolation
along [M/H] between its published neighbours, so the box is complete, the cubic applies,
and the same fits end within about 30 K. The first run's formal label errors, meaningless
at a kink (a pull rms of 2300 in the oracle tier), are now curvatures of a smooth surface.

**The field population again: 19 systems, 59 runs, none failed.** The nineteen systems
and their epochs are those above. Entries are the median and the 16th to 84th percentile
over each tier's systems. The first run's value follows in brackets where it differs by
more than the spread.

| quantity | oracle (19) | eclipsing (2) | orbit (19) | blind (19) |
|---|---|---|---|---|
| abs(dK1 / K1) [%], disentangling | 0.77 (0.14 to 20) [1.7] | 2.0 | 1.9 (0.35 to 66) | 3.4 (0.48 to 84) |
| abs(dK2 / K2) [%], disentangling | 0.79 (0.22 to 4.1) | 1.2 | 1.8 (0.76 to 110) | 5.4 (0.6 to 49) [12] |
| K1 and K2 within 5%, disentangling | 58% and 84% | 100% and 100% | 63% and 58% [74 and 58] | 53% and 47% [63 and 42] |
| abs(dK1 / K1) [%], velocity table | 2.1 (0.27 to 47) | 1.6 | 1.2 (0.22 to 12) | 3.6 (0.41 to 74) |
| abs(dK2 / K2) [%], velocity table | 1.0 (0.17 to 42) [2.5] | 0.89 | 1.8 (0.47 to 62) | 14 (0.51 to 81) |
| components recovered in the other order | 0% | 0% | 26% | 16% [5] |
| abs(de) | 0.008 | 0.010 | 0.006 | 0.015 |
| abs(d t_conj) [phase] | 0.0015 | 0.0007 | 0.018 | 0.024 [0.084] |
| epoch velocity rms, A and B [km/s] | 2.2 and 2.7 [1.3 and 1.9] | 2.6 and 2.6 | 1.9 and 2.7 | 4.0 and 4.5 [3.5 and 14] |
| epoch velocity pull rms, A and B | 1.4 and 1.1 [1.5 and 1.2] | 1.3 and 1.2 | 1.4 and 1.3 | 1.3 and 1.6 [3.8 and 3.1] |
| epochs, pooled: median abs residual A and B [km/s] | 0.91 and 1.3 | 2.6 and 1.9 | 0.93 and 1.4 | 1.2 and 1.9 |
| epochs, pooled: within 3 sigma, A and B | 90% and 91% | 99% and 100% | 86% and 84% | 80% and 80% |
| spectrum correlation, A and B | 0.94 and 0.78 | 0.91 and 0.91 | 0.89 and 0.78 | 0.89 and 0.72 |
| abs(dTeff), A and B [K] | 123 and 186 | 114 and 104 [143 and 262] | 128 and 424 [255 and 561] | 191 and 488 [302 and 453] |
| period search recovered within 2% | | | | 63% (12 of 19) [58%] |
| wall-clock time per star [s], 5 workers, shared machine | 421 | 477 | 614 | 580 |

This population's range-K routes were started from tables of 28 to 100 epochs, which gave
good starts, so the scan changed little and mostly agreed with them. The orbit-tier
medians moved within their spread (1.9 and 1.8 percent against 1.8 and 2.6). The blind
tier's secondary improved from 12 to 5.4 percent and its conjunction error from 0.084 of a
period to 0.024. The period search found 12 of 19 against 11, and the blind tier's
epoch-velocity pulls fell from 3.8 and 3.1 to 1.3 and 1.6. The oracle tier's primary
improved from 1.7 to 0.8 percent. Its epoch velocities (859 pooled epochs, of which 98
percent are usable) were within three sigma of the injected value 90 percent of the time
at pulls of 1.4 and 1.1. Their median absolute residual was 0.9 and 1.3 km/s against a
median quoted error of 1.0 and 1.2. The exchanged runs rose from four to five in the orbit
tier and from one to three in the blind, the same twins at q of 0.98, evaluated in the
order recovered.

The velocity separation still determines the recovery. The seven systems with P above 130
days and K1 + K2 below 65 km/s were the worst of every tier, the oracle included, where
their primaries were 6 to 59 percent off (three of them 54 to 59 percent low). No other
tier did better, because their lines never separate by more than two resolution elements,
and for the same reason the scan found nothing there.

The label fit's temperatures improved where the disentangled spectra are good: the
eclipsing tier's secondary from 262 to 104 K and the orbit tier's primary from 255 to 128.
They stayed at 120 to 190 K under the oracle tier's 300 K priors, where the reports again
state that the fit learned nothing about the primary's temperature in fifteen of the
nineteen runs.

**The Gaia DR3 orbits again: 14 systems, 46 runs, none failed.** The fourteen systems and
their epochs are those above. Entries are the median and the 16th to 84th percentile over
each tier's systems. The first run's value follows in brackets where it differs by more
than the spread.

| quantity | oracle (14) | eclipsing (4) | orbit (14) | blind (14) |
|---|---|---|---|---|
| abs(dK1 / K1) [%], disentangling | 0.45 (0.23 to 3.0) | 3.0 (1.4 to 6.4) [16] | 3.5 (0.32 to 34) [13] | 24 (3.8 to 110) [56] |
| abs(dK2 / K2) [%], disentangling | 0.36 (0.03 to 1.1) | 14 (5.2 to 22) [34] | 4.2 (0.57 to 88) [25] | 24 (3.5 to 150) [57] |
| K1 and K2 within 5%, disentangling | 93% and 100% | 75% and 25% [0 and 25] | 64% and 50% [43 and 43] | 21% and 21% |
| abs(dK1 / K1) [%], velocity table | 0.62 (0.31 to 7.3) | 1.9 (1.0 to 5.4) [38] | 0.91 (0.18 to 25) [10] | 27 (1.5 to 86) |
| abs(dK2 / K2) [%], velocity table | 0.77 (0.12 to 1.9) | 11 (4.4 to 19) [34] | 1.9 (0.09 to 82) [20] | 25 (2.2 to 280) |
| components recovered in the other order | 0% | 0% | 7% [21] | 14% |
| abs(de) | 0.005 | 0.011 [0.068] | 0.011 [0.046] | 0.20 |
| abs(d t_conj) [phase] | 0.0022 | 0.0065 [0.023] | 0.0046 [0.076] | 0.29 |
| epoch velocity rms, A and B [km/s] | 1.2 and 2.9 | 3.5 and 14 [60 and 64] | 1.9 and 3.0 [5.2 and 14] | 20 and 31 [43 and 52] |
| epoch velocity pull rms, A and B | 1.1 and 0.94 [1.5 and 1.4] | 2.4 and 2.8 [38 and 40] | 1.5 and 1.3 [4.5 and 7.7] | 16 and 17 [41 and 33] |
| epochs, pooled: median abs residual A and B [km/s] | 0.61 and 0.78 | 1.6 and 8.7 | 0.65 and 0.93 | 1.9 and 1.8 |
| epochs, pooled: within 3 sigma, A and B | 93% and 95% | 78% and 56% | 81% and 79% | 59% and 57% |
| spectrum correlation, A and B | 0.92 and 0.86 | 0.82 and 0.81 [0.76 and 0.50] | 0.86 and 0.63 | 0.91 and 0.61 |
| abs(dTeff), A and B [K] | 196 and 122 [192 and 209] | 28 and 74 [257 and 205] | 166 and 260 [210 and 326] | 155 and 432 [388 and 473] |
| period search recovered within 2% | | | | 21% (3 of 14) [36%] |
| wall-clock time per star [s], 6 then 5 workers, shared machine | 413 | 609 | 581 | 551 |

The results changed in the range-K tiers. With the period known and the conjunction
scanned, nine of the fourteen systems were within 5 percent in both semi-amplitudes,
against six before. The median errors fell from 13 and 25 percent to 3.5 and 4.2, and the
table's from 10 and 20 to 0.9 and 1.9. The conjunction error fell from 0.076 of a period
to 0.005, the exchanged runs from three to one, and the epoch-velocity pulls from 4.5 and
7.7 to 1.5 and 1.3. The 2.81-day twins, whose eclipsing-tier fit had converged to half the
semi-amplitudes from a table start of 37 and 32 km/s, were recovered to 3 percent in that
tier and 5 in the orbit tier. In this run the table itself started them well, at 98 and
101 km/s, because the cubic interpolant had improved its templates, and the scan agreed
with that start. The four eclipsing runs improved from 16 and 34 percent to 3 and 14.

The remaining failures have causes the scan does not address. The 0.54-day contact pair at
e = 0.21, with both stars rotating at 100 km/s, has lines four resolution elements wide.
The scan from a near-circular start returned the static minimum, which was rejected, and
the fit from the starting values stayed 51 and 68 percent low. For the 7-percent secondary
of the 0.58-day pair, the coarse scan put the semi-amplitude of 193 km/s at 23 with a hold
cost of 43 nats, above the guard's 25, while the primary was recovered to 13 percent. The
0.72-day pair has K1 + K2 = 28 km/s, one line-spread width, which no start corrects. For
the 18.9-day pair at e = 0.41, whose secondary rotates at 87 km/s, a static broad secondary
fits as well as the moving one at the scan's resolution. The 8.86-day pair started the
orbit tier at the table's 54 and 53 km/s (injected 53 and 55), the scan found nothing
better, and the fit ended at 62 and 64 after its 100 L-BFGS steps. The fit moved away from
a good start, an outcome decided by the step budget or the shape of the likelihood, not by
the scan.

The oracle tier was unchanged within its spread (medians 0.45 and 0.36 percent against
0.27 and 0.21). Under the AR(1) noise model its epoch-velocity pull rms fell from 1.5 and
1.4 to 1.1 and 0.94. Of the 215 pooled epochs, 93 to 95 percent were within three sigma of
the injected velocity, with a median absolute residual of 0.6 and 0.8 km/s against a median
quoted error of 0.7 and 0.9. The pooled rms residuals (18 km/s in this tier) are dominated
by the two pairs whose lines never separate, the 13/15 km/s pair and the contact pair, so
the report quotes them beside the medians. The blind tier remained limited by the period
search: 3 of 14 were found within 2 percent (5 before, the difference within the noise of a
bootstrap whose templates changed), and every failure after it follows from an alias.

The label fit's temperatures improved where the disentangled spectra allow it: the
eclipsing tier's errors fell from 257 and 205 K to 28 and 74, the orbit tier's from 210 and
326 to 166 and 260, and the blind tier's primary from 388 to 155 K. The oracle tier stayed
at 196 K for the primary. In eight of its fourteen runs the fit reported that it
"learned nothing about teff_A" (a posterior width above 80 percent of the prior). The ten
to twenty-five epochs at S/N 14 to 100 per pixel contain little temperature information in
this band once the prior is 300 K wide, so the residual is the prior's and not the
interpolant's.

**Conclusions and open items.** The epoch velocities are a product that can be read
directly from the report. Their errors are calibrated where the noise model is the declared
one. Under the oracle and orbit tiers the pull rms of the usable epochs is 0.9 to 1.5 and
more than 80 percent of them lie within three sigma of the injected velocity, which the
first run's diagonal errors did not achieve. The range-K routes recover the systems whose
lines separate by more than about three resolution elements, from a template table of a
dozen epochs or from none. The remaining failures are of four kinds a scan cannot correct:
lines that never separate (a combined semi-amplitude of one resolution element),
companions of a few percent of the light whose semi-amplitude the coarse likelihood does
not determine, rotation at a hundred kilometres per second in an eccentric orbit, and a
period the blind search did not find. The temperature scatter of the label fit was the
interpolant's, and the eclipsing and orbit tiers now measure temperatures to a few tens
and somewhat over a hundred kelvin. Where the prior is 300 K wide and the epochs are few,
the fit correctly reports that it learned nothing. The third run below takes up the period
search (on a floating mean with the disentangling deciding), the step budget (measured,
300), the scanning law's phase (real epochs from GOST are now a cadence) and the ATLAS9
box above 7000 K (registered, not yet fetched). The lines that never separate remain. The
DR4 grid is still based on the draft data model, and no run here was made on the released
product.

### The third run (D63, 2026-09-11): the period search, the sequential semi-amplitude scan, the step budget and real epochs

Each open item of the second run was first measured on that run's archived products and
then changed. Both populations were run again with the same simulated epochs (the same
seeds), under the changed code and a step budget of 300. The wall-clock times are again
not comparable, because the desktop was shared with other jobs and fewer workers were used.

**Measured on the second run's archive before any change.** (1) The blind tier's period
search lost the period at candidate generation, not at the decision. On the oracle tier's
velocity tables of the same epochs (velocities near the injected ones with realistic
errors, 32 usable systems), the true period ranked 9, 9, 15, 25 and 103 among the distinct
peaks of the classical Lomb-Scargle periodogram on the five Gaia-like systems the search
had lost. On a floating-mean periodogram of the same series it ranked 1, 1, 1, 10 and 3.
`scipy.signal.lombscargle` fits a sinusoid with no constant term. Ten to twenty-five
epochs falling into a dozen visibility windows hundreds of days apart have a sampling
window whose mean is large at most frequencies. The constant the model cannot fit is then
absorbed into the sinusoid, and spurious peaks outrank the true period. Six candidates
were also too few (twenty is right). The point-wise scaling of the series by the square
root of its weights (wrong, but with a small effect here) and the frequency grid's density
(ten per inverse baseline; refining it to fifty changed no outcome) were not the cause.
The orbit's chi-square decides well: where the true period was among the candidates it won
in 27 of 29 systems, usually by hundreds. Twenty candidates from the floating-mean
periodogram and twenty from its two-harmonic form, with the swap-invariant peaks kept,
raised the recovery on those tables from 23 to 28 of 32. The four left are two tables of
ten or eleven epochs whose true Keplerian fits worse than an alias, a period 2.04 percent
off, and one decision lost by 4.4 in chi-square.

(2) The scan did not lose the 7-percent secondary to the coarse model. With the pixel
doubled and the primary at its injected value, the marginal likelihood peaks at 203 km/s
for an injected 193, as in the full model, and is 15 to 18 nats higher there than at the
static value. The secondary was lost because the companion's likelihood peaks at the true
semi-amplitude only while the primary's is within about ten percent of its true value,
whereas the primary's own peak falls by 50 nats within twenty percent. On the product grid
at ratio 1.8 no trial held the primary close enough, and the local refinement did not move
the companion out of its starting basin. The guard then rejected the correct joint move of
39 nats as two single-component holds of 15 and 16.

(3) The fit is limited by the step budget, not by the shape of the likelihood. The
8.86-day pair's orbit-tier fit, reproduced to the last digit at 100 steps, ended 8.8 and
8.4 km/s from the injected semi-amplitudes, at 300 steps 3.5 and 2.8, and at 1000 steps
1.6 and 0.7. Across these budgets the eccentricity error went from +0.20 to +0.04 and the
conjunction error from 1.05 to 0.16 d. The gradient norm was still 6500 times the
tolerance at the end. The potential is a poor proxy for the progress: 95 percent of its
fall occurred by step 300, and the largest gain in K_B after it. The velocity table's
orbit, which the report quotes, stopped improving by 300 steps. Steps 101 to 300 cost
about 1.1 s each on 16 epochs.

(4) The light fractions the orbit and blind tiers measure by correlation against generic
library templates were off by more than a factor 1.5 on 8 of 33 systems. The errors form
two separate groups: secondaries below 8 percent of the light were measured too bright (a
6.7-percent star at 0.40), and near-equal pairs too faint (0.42 to 0.54 at 0.18 to 0.30).
The sign of the error sets the sign of the semi-amplitude error: K_B is too small for a
secondary measured too bright and too large for one measured too faint. The label fit
inherits the error without correcting it, and the second correlation pass holds the light
fixed, so no later stage re-measures it. The velocity table's detection statistic for the
secondary is a test for this error: a value below 100 selects 11 of the 16 runs and 4 of
50 good ones.

(5) One oracle-tier table of the second run had every epoch at the search edge with no
error. Its disentangling had diverged. The line search accepted a single trial at a
smoothness precision of 2e19, where the Cholesky solve loses every digit, the quadratic
form came out above the data term, and the negative chi-square was read as a 216,000-nat
improvement. At correlations 0.0, 0.1 and 0.5 the same fit converges. The label fit had
marked its own result as unreliable and returned a zero point on its scan bound. The
correlation stage had searched a window that could not contain the true velocities, and a
fine-pass defect reported a position five pixels from any it had evaluated.

**Changes.** They are listed in the order of the measurements above. (1) The period
search, `find_period`, is the weighted floating-mean generalized Lomb-Scargle periodogram
of Zechmeister and Kurster (2009), with twenty peaks and a two-harmonic form. The pipeline
proposes the union of those two lists, the peaks of the first component alone (the source
unaffected by a companion the templates could not follow) and the swap-invariant peaks
with their doubles. It fits the eccentric Keplerian at every distinct start and sets aside
an orbit above the declared semi-amplitude ceiling or eccentricity maximum (a lost
companion's velocities had let a wrong period win at 1537 km/s and e = 0.94). It merges
fits on the fitted period and flags every rival within 25 in chi-square. The disentangling
then decides among the best four candidates, a number that a later measurement kept. This
stage ran on the Gaia population and on one field system, having been finished after the
field blind tier had run. Each candidate is declared with every semi-amplitude as the same
range so that the coarse grids match, located by the coarse scans, and compared on the
prior-free marginal log-likelihood. The stage was added because on the noisier bootstrap
tables the chi-square still chose grossly wrong orbits inside the declared ranges (twins
at 6.10 d sent to 0.248 d at K 233/239 and e 0.73). On the 32 archived tables the
candidate list and the chi-square alone recovered 28 against 23, and the flag was raised
on three of the four misses and on no recovery.

(2) The semi-amplitude scan takes its axes one at a time. It scans the first ranged
component at a factor 1.25 with eight phases and each further one at the values already
located, refines jointly, scans each component once more over its whole grid, and tries
the exchange-symmetric twin of the best trial. It moves the start only when the best trial
beats it by 25 nats jointly, and a component whose own move is worth under 5 nats returns
to its start. The scan takes about 270 trials against 446.

(3) Between two scan passes each star's prior amplitude is profiled at the located orbit
through the model's light site, and the hyperparameter starts are moved where the profile
indicates a factor of two or more. The profile is exactly a profile over the prior
amplitude, not a light measurement. The marginal likelihood is invariant, to 5e-10 nats,
under scaling a star's light by a factor and its smoothness hyperparameters by the factor
squared, and as a light estimate the profile was at 0.3 to 0.7 of the injected value. It
nevertheless rejected the declared amplitude of the 7-percent secondary by 150 nats at the
orbit the first scan had located, and the re-scan brought the secondary's semi-amplitude
error to 4 percent, where the second run had a static companion.

(4) The step budget is 300.

(5) The marginal likelihood returns minus infinity on a negative chi-square, and the model
rejects a smoothness ratio above e^30. The diverged fit now ends at z-score rms 0.97,
within 0.1 percent of the injected values.

(6) The correlation stage reports the position it evaluated, clamps its window, writes nan
for an unmeasured component, and searches one window per template, offset by its zero
point. The pipeline rejects a zero point that the label fit marked as unreliable, marks a
failed table in its file and report, stops a star whose residual z-score rms exceeds 10,
and rejects a declared table with an unmeasured epoch.

(7) Real transit times from GOST are available (`cadence="gost"`) but were not used in
this run, so that its epochs stay those of the first two.

(8) A BOSZ box from 7000 to 10,000 K is registered but not downloaded, so the two hot Gaia
systems stay out of this run as before.

(9) The library-template velocity table is a product of every run.

(10) Three guards on the velocity table come from the third run's own products and were
added after its tables were measured (the tables below predate them). The exchange of the
two components by the orbit runs only when their light fractions are within a factor 3 (on
a 95/5 pair it had swapped 19 of 80 epochs on noise and moved the primary from 5 to 56
percent off). The table as measured is kept beside the delivered one. The amplitudes are
fitted freely when any smoothness precision has moved more than a factor 10 from its start
(a secondary whose lines ML-II had made a quarter shallower was lost at the declared
fraction and half recovered with a free amplitude). A frame offset the label fit did not
constrain no longer sets that component's zero point (a mostly-noise secondary had a
46 km/s offset in every velocity).

**The Gaia DR3 orbits again: 14 systems, 46 runs, none failed.** The fourteen systems and
their epochs are those of the two runs above, at 300 steps. Entries are the median and the
16th to 84th percentile over the systems of each tier, with the second run's value in
brackets where it lies outside the spread. The blind tier was run last, after the decision
by the disentangling had been added. The eclipsing contact pair had failed at the
correlation stage's new window check and was run again once the zero points could be
dropped instead.

| quantity | oracle (14) | eclipsing (4) | orbit (14) | blind (14) |
|---|---|---|---|---|
| abs(dK1 / K1) [%], disentangling | 0.59 (0.2 to 3) | 5.9 (2.3 to 51.5) | 1 (0.36 to 17.3) | 5.7 (0.44 to 44.0) [24] |
| abs(dK2 / K2) [%], disentangling | 0.49 (0.32 to 3.6) | 9.1 (2.8 to 39.2) | 2.2 (0.23 to 58.2) | 6.3 (1.1 to 56.0) [24] |
| K1 and K2 within 5%, disentangling | 93% and 93% [100] | 50% [75] and 50% [25] | 71% [64] and 79% [50] | 50% [21] and 50% [21] |
| abs(dK1 / K1) [%], velocity table | 0.53 (0.23 to 2.8) | 4.8 (1.1 to 31.0) | 0.59 (0.33 to 6.6) | 1.4 (0.26 to 32.4) [27] |
| abs(dK2 / K2) [%], velocity table | 1 (0.21 to 2.8) | 7.8 (2.4 to 56.2) | 0.9 (0.29 to 21.9) | 2.2 (0.2 to 58.8) [25] |
| components recovered in the other order | 0% | 0% | 7% | 14% |
| abs(de) | 0.0034 | 0.043 | 0.009 | 0.074 [0.20] |
| abs(d t_conj) [phase] | 0.0027 | 0.011 | 0.0029 | 0.17 [0.29] |
| epoch velocity rms, A and B [km/s] | 1.1 and 2 | 4.6 and 14.1 | 1.1 and 2.2 | 4.3 and 9.2 [20 and 31] |
| epoch velocity pull rms, A and B | 1.1 and 0.97 | 0.99 [2.4] and 1.2 | 1.3 and 1.1 | 3.7 and 3.6 [16 and 17] |
| epochs, pooled: median abs residual A and B [km/s] | 0.64 and 0.79 | 3.1 and 7.1 [1.6 and 8.7] | 0.59 and 0.83 | 0.96 and 1.5 [2.2 and 2.2] |
| epochs, pooled: within 3 sigma, A and B | 92% and 91% | 100% and 82% [78 and 56] | 86% and 83% [81 and 79] | 70% and 69% [59 and 57] |
| spectrum correlation, A and B | 0.89 and 0.89 | 0.86 and 0.86 | 0.86 and 0.86 | 0.9 and 0.8 |
| abs(dTeff), A and B [K] | 132 and 108 | 258 [27.5] and 166 | 136 and 328 | 186 and 320 |
| period search recovered within 2% | | | | 50% (7 of 14) [21%] |
| wall-clock time per star [s], 3 workers, shared machine | 403 | 580 | 654 | 671 |

The results changed in the blind tier. With nothing declared but the spectra, the period
was found within 2 percent on seven of the fourteen systems against three. The median
semi-amplitude errors fell from 24 percent to 6, the table's from 27 and 25 to 1.4 and
2.2, the epoch-velocity pulls from 16 and 17 to 3.7 and 3.6, and the eccentricity error
from 0.20 to 0.07. The decision by the disentangling overruled the table's chi-square on
four of the seven misses and chose another alias each time. The whole chi-square ranking,
rebuilt offline from the archived bootstrap tables with their component exchange undone,
reproduces the run's own choice on 30 of the 33 blind systems and supersedes the ranks
first quoted here (4, 6, 6 and 14). In it the true period is first on every system the run
recovered, third on one miss, in the fifth to eighth places on one, in the ninth to
twentieth on one, and absent from the candidate list on four
(d64_period_candidate_ranks.md). Raising the number compared from four to eight would
reach one further system in each population, so the default stays at four.

**The decision by the disentangling flags an unreliable period and does not correct it
(D64, measured on the archive).** The comparison scans the semi-amplitudes and the
conjunction but scores each candidate at a single point in period and eccentricity, the
two quantities a sparse table measures worst. On the one Gaia system where the true period
was among the four compared, it scored 251 nats below the winner, while the same model at
the true period, eccentricity and conjunction scores 185 above it
(d64_period_decision_scan.md). Scoring each candidate over its whole declared window is
neither reliable nor affordable. The window maximum favours the shortest period: peaks are
spaced by about $`0.28\,P/T`$, so a three percent window holds about 50 independent trials
for a candidate near the true period against 550 to 1500 for its shorter rivals. When that
bias is corrected by extreme-value extrapolation, two estimators disagree on the winner.
The true period is found only when the semi-amplitudes are scanned inside the period loop,
which costs about 62 hours for four candidates against the 116 seconds of the point
comparison and scales as $`T/P`$. The stage has converted no miss into a hit on either
population and has caused no additional miss. All four of its overrules on the Gaia blind
tier were on systems that ended on a wrong period, and three further misses were not
overruled. Its flag therefore indicates that the period is unreliable, not that the
selected period is better.

In the orbit tier, with the period known and the conjunction scanned, both semi-amplitudes
were within 5 percent on ten of the fourteen systems against nine before, and the medians
went from 3.5 and 4.2 percent to 1.0 and 2.2. The 7-percent secondary, static in the
second run, was 7.5 and 2.8 percent off, because the prior-amplitude pass rejected its
declared amplitude and the sequential scan found it. Three systems still failed: the
0.54-day contact pair with both stars rotating at 100 km/s (46 and 94 percent off, in
every tier but the oracle), the 0.72-day pair whose lines never separate, and the 18.9-day
pair at e = 0.41 whose secondary rotates at 87 km/s. For the last, a static broad
secondary now has the higher marginal likelihood even under the oracle tier. At 300 steps
the fit reached a minimum 12 nats deeper than the second run's, with K_B at 2 km/s
against 35. The preference is a property of the likelihood at this resolution, not of the
optimizer.

The oracle tier was unchanged within its spread, and its epoch velocities remained
calibrated (92 and 91 percent of the 215 pooled epochs within three sigma, median absolute
residuals 0.64 and 0.79 km/s). The eclipsing tier's medians were set by the contact pair.
The other three systems were at 2 to 6 percent, and the tier's epoch-velocity pulls fell
from 2.4 and 2.8 to 1.0 and 1.2 with the correlation stage's window per template.

The label fit's temperatures worsened. The eclipsing tier's primary error rose from 28 K
to 258 and the orbit tier's secondary error from 260 to 328, and on two more stars the fit
reported that it learned nothing about the temperature. The step budget caused this
through ML-II. At 100 steps the smoothness precision had barely left its start (300 to 400
on the twins). At 300 it reached its optimum, 1e4 to 1e6 on most stars, and the
disentangled components were better correlated with the injected ones (0.82 to 0.93 in the
eclipsing tier) and had a smaller standard deviation of the normalised flux. That decrease
is not a shrunken posterior mean whose lost depth the label fit takes for dilution, which
was the reading first given here (corrected in d64_posterior_smoothing.md). The curvature
penalty is identically zero at zero frequency, and an equivalent width is the
zero-frequency component, so a component's own smoothness cannot change its equivalent
width. The transfer there is the data weight over the data weight plus the ridge, which
holds to 0.8 percent over 34 components, and the smoothness precision does not enter it.
Most of the lost standard deviation is noise the smoothing removed, not line depth: on
mixed-0008's primary the standard deviation fell to 0.797 while the equivalent width over
the same window moved by 1.021. An equivalent width is changed by the coupling between the
components, the off-diagonal blocks of the accumulated normal matrix, which account for a
median 0.952 of the archived departure against 0.003 for any per-component filter. The
orbits improved and the labels did not, and both follow from the same change.

**The field population again: 19 systems, 59 runs, none failed once the window was centred.**
The nineteen systems and their epochs are those above, at 300 steps. One orbit-tier run of
the 3.99-day twins had failed twice at the optimizer's initialisation. The semi-amplitude
scan had moved the conjunction by half a period (its phase grid contains the antipode that
the 41-point phase scan cannot sample, 672 nats better there). The second scan pass gained
exactly nothing, so the final phase scan did not run, and the one-period window was still
centred on the phase scan's best. That put the start on the window's edge, where the
unconstraining transform is infinite. With the window centred on the start of the fit, the
star converges to within 0.2 and 0.1 km/s of the injected values. The blind run of the
553-day pair had failed at the same window check and was run again with the zero points
dropped. Since 2026-10-21 the final phase scan runs whenever either scan pass moved the
start. On a rerun, the fit of the orbit-tier run of the 3.99-day twins, and of any later
run that took the same path, therefore starts from the conjunction of the final phase scan,
which can differ from that of the semi-amplitude scan. On the packaged example declared
with light fractions 0.3 and 0.7, which takes this path, the fit is identical bit for bit.
These runs were not rerun, and the size of the effect is not known.

| quantity | oracle (19) | eclipsing (2) | orbit (19) | blind (19) |
|---|---|---|---|---|
| abs(dK1 / K1) [%], disentangling | 1.5 (0.12 to 20.1) | 0.92 (0.8 to 1) [2] | 1.5 (0.29 to 73.4) | 4.9 (0.3 to 51.3) |
| abs(dK2 / K2) [%], disentangling | 0.98 (0.25 to 6) | 0.2 (0.17 to 0.23) [1.2] | 1.7 (0.21 to 36.1) | 9.9 (0.42 to 78.7) |
| K1 and K2 within 5%, disentangling | 58% and 74% [84] | 100% and 100% | 58% [63] and 58% | 53% and 42% [47] |
| abs(dK1 / K1) [%], velocity table | 2.7 (0.26 to 56.1) | 0.85 (0.51 to 1.2) [1.6] | 4.6 (0.39 to 29.0) | 5.8 (0.36 to 74.2) |
| abs(dK2 / K2) [%], velocity table | 1.1 (0.18 to 19.3) | 0.093 (0.062 to 0.12) [0.89] | 6.9 (0.2 to 78.6) | 9.2 (0.23 to 72.2) |
| components recovered in the other order | 0% | 0% | 16% [26] | 16% |
| abs(de) | 0.0034 | 0.012 [0.01] | 0.0041 | 0.044 |
| abs(d t_conj) [phase] | 0.0035 | 0.00085 | 0.0092 | 0.095 |
| epoch velocity rms, A and B [km/s] | 2.2 and 2.7 | 2.6 and 2.7 | 3 and 2.7 | 4.6 and 6.2 |
| epoch velocity pull rms, A and B | 1.4 and 1.1 | 1 [1.3] and 0.98 [1.2] | 1.2 and 1.3 | 1.9 and 1.8 |
| epochs, pooled: median abs residual A and B [km/s] | 0.91 and 1.2 | 1.8 and 2 [2.6 and 1.9] | 0.95 and 1.3 | 1.2 and 2 |
| epochs, pooled: within 3 sigma, A and B | 91% and 92% | 100% and 100% | 85% and 86% | 76% and 77% |
| spectrum correlation, A and B | 0.94 and 0.79 | 0.95 [0.91] and 0.94 [0.91] | 0.92 and 0.85 | 0.91 and 0.79 |
| abs(dTeff), A and B [K] | 124 and 187 | 117 and 215 [104] | 150 and 412 | 256 and 430 |
| period search recovered within 2% |  |  |  | 58% (11 of 19) [63%] |
| wall-clock time per star [s], 3 workers, shared machine | 506 | 779 | 908 | 757 |

This population did not improve, for the reason given in the two runs above. The seven
systems with periods above 130 days and K1 + K2 below 65 km/s, whose lines never separate
by more than two resolution elements, are the worst of every tier and vary from run to run
(the oracle tier's primaries are 6 to 59 percent off in both). The twelve short-period
systems were already within a few percent at 100 steps and remain there.

Two results changed, both in the velocity table. First, the orbit tier's table errors rose
from 1.2 and 1.8 percent to 4.6 and 6.9 because three tables lost a component. Each loss
was traced on the archived products to a different cause. On the 95/5 pair the exchange
step swapped 19 of 80 epochs on noise draws of the faint component's velocity and moved a
primary measured to 5 percent to 56. On the 2.09-day pair the disentangled secondary,
shallower by a quarter as its smoothness precision went from 400 to 2000, was lost under
the declared light fraction and half recovered under a free amplitude. On the 553-day pair
the label fit had placed the rest frame of a mostly-noise secondary 46 km/s from the
systemic velocity. The three guards that followed (an exchange only between similar light
fractions, free amplitudes once the smoothness has moved, no zero point from an
unconstrained frame offset) were added after these tables were measured. Second, the blind
tier's period search found eleven against twelve. The difference is one long-period system
whose 2 percent window is the grid's own resolution. Those eleven come from the candidate
list and the chi-square alone. The decision by the disentangling did not run on this
population, because the stage was finished after this population's blind tier had run. The
one field system on which it ran is the 553-day pair, rerun afterwards, where it overruled
the table and chose another alias.

**Both populations by line separation.** The 33 systems of the two tables above are
divided here at a largest velocity separation $`(K_1 + K_2)(1 + e)`$ of 100 km/s, 3.8
times the FWHM of the line-spread function. Twenty-two are above it (eleven of each
population) and eleven below (three Gaia orbits and eight field systems). The counts are
taken from the `rows.csv` of the two runs (`gaia_d63/` and `field_d63/` in the research
directory). A system is counted when both semi-amplitudes of the disentangling are within
5 percent of the injected values.

| quantity | oracle | orbit | blind |
|---|---|---|---|
| above 100 km/s: K1 and K2 within 5% | 21 of 22 | 19 of 22 | 15 of 22 |
| above 100 km/s: median abs(dK1 / K1) and abs(dK2 / K2) [%] | 0.36 and 0.42 | 0.65 and 0.75 | 1.0 and 1.6 |
| above 100 km/s: period search recovered within 2% | | | 16 of 22 |
| below 100 km/s: K1 and K2 within 5% | 1 of 11 | 2 of 11 | 0 of 11 |
| below 100 km/s: median abs(dK1 / K1) and abs(dK2 / K2) [%] | 11.7 and 3.9 | 18.1 and 33.2 | 46 and 73 |
| below 100 km/s: period search recovered within 2% | | | 2 of 11 |

Above 100 km/s the system outside 5 percent under the oracle tier is a 45-day pair at a
S/N of 10 per pixel with a flux ratio of 0.17 (5.8 and 7.4 percent). Under the orbit tier
it is joined by the 0.54-day contact pair and by the 0.58-day pair with the 7-percent
secondary (7.5 and 2.8 percent). Five of the six periods the blind tier misses above
100 km/s belong to twins with a mass ratio above 0.97. Below 100 km/s the system within 5
percent under both tiers is a 7.68-day pair of slow rotators at a S/N of 97 whose
semi-amplitudes sum to 53 km/s, and the second under the orbit tier is a 309-day pair with
a flux ratio of 0.30 (2.5 and 4.6 percent). Five of the 33 systems have a component
rotating at 85 to 122 km/s. Three are within 5 percent under the oracle tier and one
under the orbit tier.

**Conclusions and open items.** On Gaia's own epochs, ten to twenty-five per star over
five years, the blind route now finds the period on half the double-lined orbits and
recovers both semi-amplitudes within 5 percent on half, up from a fifth. With the period
known, ten of fourteen systems are within 5 percent on both, the one with the faint
secondary among them. The epoch velocities, which are the product, remain calibrated where
the orbit is right (pulls of 1.0 to 1.3 in the oracle, eclipsing and orbit tiers) and are
reported as failed, not as numbers, where it is wrong.

The run measured three things. The fit is limited by the step budget, and the budget
cannot be inferred from the potential. The divergence recorded in the second run was
caused by the arithmetic of the marginal likelihood at a smoothness precision of 2e19, not
by the noise model, and is now guarded against. The disentangled components change with the
budget in a way that is not passed to the label fit, and its temperatures are worse as a
result. The mechanism is not a shrinking of the lines by ML-II: no per-component smoothing
can change an equivalent width, and the coupling between the components accounts for a
median 0.952 of the departure (d64_posterior_smoothing.md).

Four items remain open, in the order they should be taken. The first is the label fit
compared through the operator the disentangling applies, which is the coupled one over
both components and not a per-component smoothing. The second is the candidate periods.
The decision among them scores each candidate at a single point in period and in
eccentricity, the two quantities a sparse table measures worst, and was afterwards
measured to have converted no miss into a hit in fourteen systems. The third is a light
measurement, which cannot come from the disentangling because the likelihood depends only
on the products of light and line depth. The fourth is the lines that never separate,
which no route here recovers. A phase grid that samples its own antipode has since been
implemented. The label fit, the light measurement and the velocity-table failures were
examined afterwards on this run's archive, in the D65 subsection below.

### After the third run (D65, 2026-09-17): offline measurements on its archive

Everything in this subsection was measured offline on the third run's archived products.
The code described here postdates the tables above, and no benchmark has been rerun with
it.

**The third run's label temperatures are set by the warm start, not by the likelihood.**
Its label fits stopped near the node the warm-start scan chose, at the 80 L-BFGS steps
allowed. Started at the injected labels instead, the fit reached a lower value of the same
objective on 8 of 12 products and ended a median 7 K from the injected value
(d65_label_likelihoods.md). The oracle tier's label priors are also centred on the
injected values, and the optimiser's unconstrained-space Jacobian shifts a weakly
constrained label towards the centre of its prior, so a label the data barely constrain
appears accurate there.

**Compared against the epochs instead of the disentangled components, and converged, the
label fit halves its temperature error.** The disentangling's statistics give the
chi-square of a template pair against the epoch spectra in closed form, exact for the
correlated noise and independent of the declared light. Minimised by a bounded
Levenberg-Marquardt algorithm with restarts over 22 products, it gave a median
temperature error of 60 K against 119 K for the previous comparison converged the same
way. The corresponding errors were 0.040 and 0.134 dex against 0.060 and 0.692 in surface
gravity, for primaries and secondaries, and 0.006 against 0.024 dex in metallicity. The
formal errors were close to calibrated for temperature, gravity and metallicity
(d65_converged_labels.md). This comparison is now the default of `Fit.match_labels` and of
the pipeline's label stage.

**The same comparison measures the light fraction, which the disentangling cannot.** On
the orbit tier its light fraction differed from the injected one by a median 0.011,
against 0.043 for the fraction the light stage measured by correlation before the
disentangling, and it was closer on 10 of 11 products. The exception is the product whose
archived orbit is wrong. The pipeline reports the measured fraction beside the declared
value and flags a disagreement. It does not replace the declared value in the velocity
measurement, because the velocity templates are the disentangled components, whose line
depths only the declared light reproduces.

**Rotation was biased by smoothing that was not declared, in the data and in the model,
and both are now accounted for.** The delivered epochs include the delivery interpolation,
the detector pixel and the simulator's own grid in addition to the nominal resolving
power, a width of 11.670 km/s on the DR4 product and 11.896 on DR3 against 11.07. The
benchmark now declares that width. Separately, the disentangling's own shifts and pixel
boxes on the model grid add seven twelfths of the squared grid spacing, which the label
fit attributed to slower rotation (6.9 against 11.0 km/s on the pipeline's closed-loop
test at its default grid). The epoch comparison now removes it by default
(d65_grid_smoothing.md). On three products the median rotation error fell from +3.06
to +0.63 km/s, with about 0.9 square km/s of width still unaccounted for.

**Two of the five blind systems the period search never reached are recovered by changes
to the velocity table, and two cannot be.** The tables were examined epoch by epoch
(d65_velocity_table_failures.md). One twin at 5.36 days had a single exchanged epoch of
twelve. It is recovered by proposing the peaks of the leave-one-epoch-out periodograms on
tables of at most 25 epochs. A 7 percent companion at 553 days was undetected at 24 of 26
epochs and corrupted the joint fit. It is recovered by giving a companion's velocity no
weight where its detection statistic is under 100. Over the 33 blind tables the true
period reaches rank 1 on 22 against 20, with none lost. A pair of 100 km/s rotators at
0.54 days measured with unrotated templates, and a nine-epoch table on seven nights, are
not recoverable from their tables. The pipeline now flags a table on fewer than eight
nights. A near-twin at 310 days whose lines blend at 55 of 62 epochs is recovered only by
an assignment rule that loses two other systems, and is left open.

**The detection threshold of 100.** Measured with the code as implemented over the 33
blind tables, the detection threshold changes 9 of them, those with a companion velocity
whose statistic is below 100. The 7 percent secondary at 553 days was not detected by the
library templates at any epoch. Its velocities were spread across the whole search window
at statistics of 1.4 to 61 and, fitted jointly, had moved the orbit from the true period
to 511 d. The threshold takes that system from absent in the chi-square ranking to rank 1,
at 547.4 d against a true 552.5 d. It moves one Gaia system from rank 20 to rank 8 and one
field system from rank 24 to absent, and no system loses its rank 1. The true period ranks
first on 21 systems against 20, and the leave-one-epoch-out candidates add the 22nd. At
25, the table summary's own threshold for a weak detection, the rule fails on the 553-day
system, because six epochs with statistics between 25 and 61 keep secondary velocities up
to 212 km/s off. On the field population a statistic of 100 also separates blended epochs
from measured ones, which the table's blend flag does not mark at this resolution. On one
system all 55 epochs whose lines are less than one line width apart are below it and all 7
separated epochs above. The threshold is never applied to the first component. Applying it
to every component was also measured and lost one system. A field system whose first
template fell below 100 at 5 of 16 epochs had its true period go from rank 2 of the
chi-square ranking to absent, and the period decision compares the top four of that
ranking.

**The optimiser's change of variables does not bias the orbits it recovers, and a hard
eccentricity bound holds some of the others fixed.** Removing the log-Jacobian that
`run_map` minimises along with the posterior moves the archived orbits by a median 0.007
formal sigma and at most 0.23. The pull is larger only where a semi-amplitude has fallen
into the bottom 5 percent of its range, which is the case for 7 products, of which 6 were
failed orbits (d65_run_map_jacobian.md). Nine archived fits, all failed orbits, are on the
eccentricity limit of 0.9, where the model's bound is an infinite barrier that stops the
line search, so those fits never left it.

The open items follow, in the order they should be taken. The first is a fourth run with
these changes, which is the only way to turn the offline numbers above into benchmark
numbers. Next are a blend flag that is raised at this resolving power (the present one was
raised on none of 86 blended epochs), an eccentricity bound that does not hold the fit
fixed, and the assignment rule measured inside the period decision. The rest are the
remaining width on the RVS products, the lines that never separate, a GOST-cadence run,
the hot box, and the DR4 grid against the release.

## Gaia RVS: epoch velocities by correlation against library templates (2026-10-07)

Machine: the same desktop, CPU only, float64. Harnesses: `scripts/todcor_blend_bench.py`
for the tables of the search and of the blend flag, `scripts/assignment_bench.py` for the
assignment of alike components, `scripts/period_decision_bench.py` for the ranking of the
pipeline's candidate periods, and the notebook `docs/tutorials/gaia-rvs-todcor.ipynb`,
regenerated by `scripts/build_gaia_rvs_todcor_notebook.py`, whose committed outputs are the
record of every other number. Nothing is disentangled. The simulation is that of the
preceding section. The analysis declares the line-spread sigma of the delivered epochs,
11.67 km/s (FWHM 27.5 km/s), and the lag-one noise correlation of the DR4 grid, 0.27. The
templates are BOSZ spectra on a grid of three pixels per line-spread sigma (3.89 km/s).

### The search at blended epochs (D66)

Where the lines of two components overlap, the chi-square is a valley of constant
light-weighted mean velocity with two minima: the solution, and the pair with the velocity
difference of the opposite sign (math.md §10.3). The test pair is a 6100 K and a 5700 K
dwarf at light fractions of 0.625 and 0.375, placed at twelve separations from 0 to
160 km/s, forty epochs at each, and measured with the light fractions held. For the 360
epochs with the lines at most 60 km/s apart, the exact chi-square was evaluated on a
lattice of an eighth of a template pixel over 28 pixels on either side of the injected
pair, and the lowest lattice value was refined. "Before" is the search of commit d5cb014,
which refined the lowest sample of the coarse pass within the cells touching the lowest
integer shift. "After" is the present search, with the second minima of the next
subsection. An epoch is wrong where either velocity is more than five quoted errors and
3 km/s from the injected value.

| S/N | search | above the lattice minimum | largest excess in chi-square | wrong epochs | per epoch [ms] |
|---|---|---|---|---|---|
| 15 | before | 43 of 360 | 8.5 | 49 of 480 | 6.2 |
| 15 | after | 0 of 360 | 0 | 46 of 480 | 8.7 |
| 40 | before | 70 of 360 | 34 | 49 of 480 | 6.4 |
| 40 | after | 0 of 360 | 0 | 17 of 480 | 8.8 |
| 100 | before | 73 of 360 | 166 | 45 of 480 | 6.3 |
| 100 | after | 0 of 360 | 0 | 1 of 480 | 7.9 |
| 300 | before | 90 of 360 | 1421 | 47 of 480 | 6.0 |
| 300 | after | 0 of 360 | 0 | 0 of 480 | 8.3 |

Before the change the number of wrong epochs did not depend on the S/N, and at a S/N of
300 the minimum returned was up to 1421 above the lowest. After it the search returns the
lattice minimum at every epoch. The wrong epochs that remain are those at which the noise
has made the exchanged pair the better fit, and their number falls with the S/N.

Three properties of the surface caused the failures. A sample at a displacement from a
minimum lies above it by half the curvature times the square of the displacement, and the
curvature across the valley is large, so neither the coarse samples nor the integer shifts
show which minimum is the lower. The lowest integer sample is the one nearest the floor of
the valley and can be several pixels from either minimum, while the refinement examined
the cells touching that sample only. A basin need not contain a local minimum of the
samples. The search now refines every local minimum of the coarse surface, and of each
full-resolution window, whose basin can be the lowest (a quarter of the sum of the second
differences along the axes bounds how far a quadratic basin lies below its lowest sample).
It moves the refinement from cell to cell until no cell touching the position is lower,
and it is repeated from the exchanged pair of every pair of components. The minimum over a
cell is computed in closed form from the integer-shift inner products.

A start is skipped where it can reach neither a lower minimum nor one within the threshold
of the blend flag: a coarse minimum whose sample less its bound is above the minimum
already refined by more than the threshold, and the exchanged pair where the coarse
samples around it, less twice the bound, are. The second case is that of lines that do not
overlap. On this sweep, three quarters of whose epochs have the lines within 60 km/s, the
cost is 8.4 ms per epoch against 6.2 ms, of which about 1 ms is the search for second
minima. On the wall-clock fixture of `scripts/todcor_bench.py`, whose epochs are
resolved but for one, the cost is unchanged: 0.004 to 0.012 s per epoch for the 60 Å
windows and 0.059 and 0.088 s for 39,680 pixels, with the present search and with that of
d5cb014, measured in one session.
On 2304 searches of synthetic blended pairs (identical and different spectra, light
fractions of 0.5 to 0.8, strides of 1, 3 and 6 pixels) the skips of D66 changed no
chi-square, and the starts that D67 adds come after those that can contain the lowest
minimum, so they do not change which of those are refined.

On a synthetic pair of identical spectra with lines 5 to 9
pixels wide, at separations of 4 to 16 pixels and a S/N of 500, the search before the
change returned the exchanged pair at 1, 4 and 5 of 16 epochs for coarse strides of 1, 3
and 6 pixels (`test_the_lowest_minimum_is_found_where_the_lines_overlap`).

### The blend flag (D67)

At a wrong epoch the search has returned the lowest minimum, and the noise has made it the
wrong one. The curvature there is regular, so the flag of the correlation of the two
velocities does not mark it. The search now keeps every minimum it refines.
`VelocityTable.margin` is the rise in chi-square from the minimum returned to the lowest
other one at which the velocities differ, and the epoch is flagged `blended` where the
margin is below 9 times the reduced chi-square. Two minima give different velocities
where, in every order of the components, some velocity differs by more than three quoted
errors (math.md §10.3). The table below is from `scripts/todcor_blend_bench.py --margin`,
on the 480 epochs of the sweep at each S/N. A returned pair is counted at the exchanged
pair of the injected one where both velocities are within three quoted errors, or 4 km/s
if larger, of it.

| S/N | wrong epochs | at the exchanged pair | the injected pair a refined minimum (largest rise) | flagged by the margin | not flagged, right when interchanged | not flagged, wrong in either order | correct epochs flagged | flagged by the curvature |
|---|---|---|---|---|---|---|---|---|
| 15 | 46 | 45 | 46 (8.4) | 22 | 24 | 0 | 48 | 54 |
| 40 | 17 | 17 | 17 (7.2) | 10 | 6 | 1 | 43 | 59 |
| 100 | 1 | 1 | 1 (5.0) | 1 | 0 | 0 | 5 | 74 |
| 300 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 78 |

Every wrong epoch is the exchanged pair, with one exception 5 km/s from it, and at every
one the injected pair is another minimum the search refined, at most 8.4 above. The margin
flags 33 of the 64, with 96 epochs that were measured correctly. At the other 31 the two
minima are the same pair of velocities in the two orders to within three quoted errors,
which the margin does not count. With the two velocities interchanged, 30 of them are
within five quoted errors or 3 km/s of the injected values. The epochs flagged by the
curvature are at separations of 15 km/s and below, most of them at 0 and 5 km/s, and none
of them is wrong.

The threshold of 9 is the lowest that flags all the wrong epochs the margin can flag
(`--thresholds 4 9 16 25`, summed over the four values of the S/N):

| threshold | wrong epochs flagged, of 64 | correct epochs flagged |
|---|---|---|
| 4 | 27 | 46 |
| 9 | 33 | 96 |
| 16 | 33 | 158 |
| 25 | 33 | 217 |

**Why the order of the components is free.** Two alike spectra at alike light fractions
give a surface that is nearly symmetric under the exchange of the two shifts. The minimum
with the two velocities interchanged is then present at every separation, about as deep as
the solution, and a flag that counts it marks resolved epochs. During the development the
search recorded every refined minimum, and the definitions below were compared on the
tables of the 33 systems of a later subsection, measured with the injected templates and
assigned and fitted at their periods by the circular scan of the last subsection. These
counts are a development measurement and are not reproduced by a script.

| a second minimum counts where it is | usable epochs [%] | K1 and K2 within 5 %, above and below 100 km/s | systems with no orbit |
|---|---|---|---|
| no margin flag | 96.6 | 21 of 22, 8 of 11 | 0 |
| more than a pixel away | 71.2 | 18 of 22, 8 of 11 | 3 |
| different by one quoted error, in every order | 86.5 | 21 of 22, 8 of 11 | 0 |
| by two quoted errors | 92.3 | 21 of 22, 9 of 11 | 0 |
| by three quoted errors | 93.4 | 21 of 22, 9 of 11 | 0 |

The flag without the order marked 272 of the 1037 usable epochs, and every usable epoch of
three Gaia systems of 10 to 15 epochs with flux ratios of 0.94 to 0.98, which then have no
orbit. On the sweep it marks all 64 wrong epochs, with 153, 99 and 12 correct ones at a S/N
of 15, 40 and 100.

**Two corrections and a limit.** The first measurement of the margin, made before it was a
column, found a second minimum at 50 of the 64 wrong epochs and took the other 14 to have
one merged minimum. It counted one minimum per full-resolution window. A window spans
19 km/s on either side of its centre, two minima closer than that lie in one window, and
the search now records both: all 64 have a second minimum. The statement that the returned
minimum was the exchanged pair at four in five of the wrong epochs was wrong for the same
reason, and the count is 63 of 64. A merged minimum does occur where the lines are closer
than their width. On a synthetic pair of identical spectra 4 pixels apart with lines of 5
to 9 pixels sigma, at light fractions of 0.6 and 0.4 and a noise of 0.06 of the continuum,
2 of 20 noise realizations returned the exchanged pair from a single elongated minimum,
with a correlation of -0.85 between the two velocities and no flag (a development
measurement on the fixture of `tests/test_todcor.py`). The margin does not see such an
epoch, and the curvature flags it only above a correlation of 0.9.

### One pair: errors against the line separation and the S/N

The same sweep, from the notebook's step 3. The median errors are at a S/N of 40, over all
forty epochs of a row. The number of wrong epochs that are not flagged is in brackets, and
the flagged epochs are those flagged for either reason.

| separation [km/s] | median error, primary and secondary [km/s] | wrong at S/N 15 | at S/N 40 | at S/N 100 | flagged at S/N 15 | at S/N 40 | at S/N 100 |
|---|---|---|---|---|---|---|---|
| 0 | 1.24, 1.84 | 0 (0) | 0 (0) | 0 (0) | 27 | 33 | 39 |
| 5 | 1.32, 2.26 | 0 (0) | 0 (0) | 0 (0) | 16 | 24 | 36 |
| 10 | 0.71, 1.37 | 2 (2) | 6 (6) | 1 (0) | 8 | 4 | 5 |
| 15 | 0.61, 0.89 | 7 (6) | 5 (1) | 0 (0) | 4 | 27 | 0 |
| 20 | 0.40, 0.69 | 18 (13) | 5 (0) | 0 (0) | 10 | 21 | 0 |
| 25 | 0.39, 0.74 | 10 (3) | 1 (0) | 0 (0) | 26 | 3 | 0 |
| 30 | 0.59, 0.47 | 7 (0) | 0 (0) | 0 (0) | 27 | 0 | 0 |
| 40 | 0.45, 0.61 | 2 (0) | 0 (0) | 0 (0) | 6 | 0 | 0 |
| 60 | 0.48, 0.68 | 0 (0) | 0 (0) | 0 (0) | 0 | 0 | 0 |
| 80 | 0.49, 0.69 | 0 (0) | 0 (0) | 0 (0) | 0 | 0 | 0 |
| 120 | 0.48, 0.67 | 0 (0) | 0 (0) | 0 (0) | 0 | 0 | 0 |
| 160 | 0.58, 0.84 | 0 (0) | 0 (0) | 0 (0) | 0 | 0 | 0 |

At 60 km/s and above, 2.2 FWHM, the rms error of the primary is 1.74, 0.65 and 0.26 km/s at
a S/N of 15, 40 and 100, which is 26 km/s divided by the S/N, and that of the secondary is
1.7 times larger. The pull rms is 1.0 for the primary and 1.1 for the secondary. With the
noise taken as white the quoted errors are a fifth smaller and the pull rms is 1.23 and
1.36. No epoch at these separations is flagged. Below 10 km/s most epochs are flagged by
the curvature and the quoted errors are as large as the errors. Between 10 km/s and 1.5
FWHM the wrong epochs are the exchanged pair, and the margin flags those whose velocities
differ from the injected ones in either order. At a S/N of 15 the wrong epochs that are
not flagged are at 10 to 25 km/s, where the two orders differ by a quarter of the
separation, less than three quoted errors.

On the ten epochs of the disentangling notebook's system (K of 87.7 and 95.0 km/s, a S/N of
40) the rms errors are 0.62 and 1.10 km/s, and no epoch is flagged. The margin of the most
blended epoch, with the lines 21 km/s apart, is 9.15. The orbit fitted to the table at the
known period gives K1 = 87.39 +- 0.30 and K2 = 95.36 +- 0.46 km/s, an eccentricity of
0.097 +- 0.003 for an injected 0.10, and a systemic velocity of -18.24 +- 0.18 km/s for an
injected -18.0. The velocities are absolute because library templates are at rest.

### Templates offset from the stars

The same pair at 80 epochs over one orbit, a S/N of 40, with the light fractions measured
(`light="global"`). The statistics are over the usable epochs among the 62 with the lines
more than 60 km/s apart. The zero point is the mean error and the scatter its standard
deviation.

| templates | usable epochs | zero point, A and B [km/s] | scatter, A and B [km/s] | pull rms, A and B | light fraction of A | order |
|---|---|---|---|---|---|---|
| the injected labels | 74 of 80 | -0.10, -0.13 | 0.63, 0.92 | 0.97, 0.93 | 0.623 | as declared |
| both 250 K cooler | 74 of 80 | +0.04, +0.05 | 0.62, 1.08 | 0.98, 1.12 | 0.626 | as declared |
| both 250 K hotter | 77 of 80 | -0.33, -0.41 | 0.64, 1.24 | 1.03, 1.20 | 0.622 | as declared |
| both 500 K hotter | 76 of 80 | -0.27, -0.97 | 0.83, 1.36 | 1.17, 1.37 | 0.596 | exchanged |
| one temperature for both, 5900 K | 74 of 80 | -0.00, -0.16 | 0.63, 0.98 | 0.97, 0.97 | 0.612 | as declared |
| log g higher by 0.5 dex | 74 of 80 | +0.06, +0.03 | 0.63, 0.96 | 0.96, 0.94 | 0.627 | as declared |
| [M/H] lower by 0.3 dex | 77 of 80 | -0.34, -0.48 | 0.70, 1.91 | 0.99, 1.62 | 0.617 | as declared |
| [M/H] higher by 0.3 dex | 75 of 80 | +0.04, +0.05 | 0.75, 1.81 | 1.13, 1.78 | 0.628 | as declared |
| no rotation | 76 of 80 | -0.13, -0.10 | 0.62, 0.92 | 1.05, 1.01 | 0.621 | as declared |
| v sin i of 30 km/s | 72 of 80 | -0.01, -0.10 | 0.75, 1.16 | 0.81, 0.77 | 0.628 | as declared |
| v sin i of 50 km/s | 67 of 80 | -0.10, +0.11 | 1.08, 2.17 | 0.78, 0.94 | 0.635 | as declared |
| generic: 6000 and 5000 K, no rotation | 78 of 80 | -0.25, -0.04 | 0.65, 0.90 | 1.14, 1.01 | 0.642 | as declared |

The injected stars are at 6100 and 5700 K, [M/H] of -0.1, with v sin i of 12 and 11 km/s
and a light fraction of 0.625 for A. The zero points move by 0.5 km/s or less under the
label offsets. The metallicity offsets double the scatter of the secondary without
changing its quoted error. The usable epochs were 78 to 80 of 80 before the margin, but
for the two pairs of rotating templates, which are unchanged at 72 and 67. With both
templates 500 K too hot the pair is matched to the stars in the other order at every
epoch.

### The 33 systems of the recorded disentangling runs

The populations and the simulation seeds of the third run above (19 field systems and 14
Gaia DR3 orbits, 1074 epochs) were read from its archive, and the epoch counts and the S/N
of the re-simulated systems were checked against its manifest. Every system was measured
over 350 km/s on either side under five declarations: `injected` (the injected labels,
rotation and light fractions), `labels` (the light fractions measured), `classified` (label
errors drawn once per system from widths of 150 K, 0.2 dex in log g, 0.15 dex in [M/H] and
20 percent in v sin i, the light measured), `classified, free scale` (the same with
`scale="free"`), and `generic` (6000 and 5000 K at the middle of the library box in log g
and [M/H], no rotation, the light measured: the templates with which the pipeline starts an
analysis that declares no labels). The period is declared for the orbit fit, for the
assignment of the epochs of alike pairs and for the decision of the epochs flagged for a
second minimum (`assign_components`, the next two subsections). An epoch is wrong where
either velocity is more than five quoted errors and 3 km/s from the injected one. The
epoch statistics pool the usable epochs, the decided ones included.

| quantity | injected | labels | classified | classified, free scale | generic |
|---|---|---|---|---|---|
| usable epochs as measured [%] | 93.4 | 93.1 | 90.7 | 90.1 | 81.2 |
| flagged by a second minimum [%] | 3.2 | 3.5 | 5.9 | 5.3 | 12.1 |
| decided by the orbit, other minimum taken, wrong | 34, 6, 1 | 38, 9, 1 | 63, 22, 20 | 57, 16, 13 | 126, 66, 55 |
| wrong among the other usable epochs [%] | 0.1 | 0.1 | 5.3 | 5.0 | 25.3 |
| usable epochs [%] | 96.6 | 96.6 | 96.6 | 95.4 | 92.9 |
| epoch velocity error, A and B [km/s] | 0.55, 0.98 | 0.58, 0.97 | 0.87, 1.57 | 0.77, 1.33 | 1.24, 2.32 |
| within three quoted errors, A and B [%] | 99.4, 98.9 | 99.3, 99.2 | 89.6, 86.3 | 94.4, 88.8 | 69.1, 66.3 |
| beyond five quoted errors, A and B [%] | 0.0, 0.2 | 0.1, 0.1 | 3.8, 5.0 | 2.6, 4.8 | 21.4, 20.6 |
| light fraction error of A | 0.000 | 0.003 | 0.011 | 0.011 | 0.039 |
| K1 and K2 within 5 %, above 100 km/s | 21 of 22 | 21 of 22 | 17 of 22 | 19 of 22 | 16 of 22 |
| K1 and K2 within 5 %, below 100 km/s | 9 of 11 | 8 of 11 | 1 of 11 | 3 of 11 | 1 of 11 |
| with the flagged epochs left out, above and below | 21 and 9 | 21 and 8 | 17 and 2 | 18 and 3 | 16 and 1 |
| after one exchange only, above and below | 18 and 9 | 18 and 8 | 12 and 2 | 14 and 3 | 12 and 2 |
| K1, K2 error above 100 km/s [%] | 0.22, 0.26 | 0.32, 0.19 | 0.52, 1.04 | 0.44, 0.40 | 0.74, 2.34 |
| systemic velocity error [km/s] | 0.09 | 0.09 | 0.26 | 0.23 | 0.28 |
| epochs exchanged by the orbit [%] | 6.9 | 6.9 | 11.6 | 8.8 | 10.3 |
| systems matched in the other order | 0 | 2 | 6 | 6 | 9 |
| correlation time per epoch [ms] | 12 | 40 | 40 | 43 | 35 |

Before the margin (D66, the first form of this section) the same rows read 96.6, 96.6,
96.6, 95.5 and 93.2 percent of usable epochs, 99.1 and 98.3 percent of the velocities
within three quoted errors under `injected` (0.1 and 0.5 percent beyond five), and both
semi-amplitudes within 5 percent for 21, 21, 16, 19 and 16 systems above 100 km/s and for
8, 7, 0, 2 and 3 below. The assignment was then the circular scan of the next subsection.
With the margin and the flagged epochs left out (D67) they read 93.4, 93.1, 92.2, 90.1
and 81.1 percent of usable epochs, median errors of 0.55 and 0.96 km/s under `injected`
and of 1.03 and 1.83 km/s under `generic`, and the semi-amplitude counts of the row with
the flagged epochs left out. The decided epochs are blended ones, with larger errors than
the rest, and they raise the medians of the usable epochs. Under `classified` the usable
epochs of D67 included the 37 epochs of two systems whose tables held a negative light
fraction (the last paragraph of the subsection on D68).

The median errors by population, primary and secondary, are 0.62 and 1.07 km/s on the field
systems and 0.42 and 0.61 km/s on the Gaia orbits under `injected`, 0.80, 1.46 and 0.62,
0.87 under `classified, free scale`, and 1.32, 2.49 and 0.98, 1.64 under `generic`. The
third run's correlation against the disentangled components gave 0.91, 1.21 and 0.64, 0.79
under its `oracle` tier and 0.95, 1.33 and 0.59, 0.83 under its `orbit` tier, with both
semi-amplitudes of the disentangling within 5 percent for 21 of 22 and 1 of 11 systems
(`oracle`) and for 19 of 22 and 2 of 11 (`orbit`). That run predates the search of D66 and
the margin.

Where the labels are known, the correlation against library templates has epoch errors 12
to 34 percent below those against the disentangled components and recovers 9 of the 11
systems whose lines never separate by 100 km/s. The three systems outside 5 percent under
`injected` have periods of 45 to 844 d, eccentricities of 0.5 to 0.6 and a S/N of 9 to 17.
Where the labels are not known the disentangling recovers more systems (19 and 2 against
16 and 1 with the period alone), and its result does not depend on a classification. The
semi-amplitude of the secondary with 5 percent of the light is 3.8 percent off under
`injected` and 51 percent off under `generic`, where the disentangling recovered it within
0.5 percent.

The five tiers take 4.1 minutes for the 33 systems, and the notebook 6.0 minutes, where
the third run took 7 to 15 minutes per star and tier.

### The assignment of two alike components (D67)

Each epoch of two alike stars gives the pair of velocities in one of the two orders.
`albireo.rvorbit.assign_components` finds the assignment and the orbit together at a known
period (math.md §10.6): a Keplerian is fitted, the epochs it contradicts are exchanged, and
the fit is repeated until no epoch moves, from the table as measured and from up to three
assignments made from the period alone. `scripts/assignment_bench.py` builds velocity
tables directly: semi-amplitudes of 61 and 64 km/s at a period of 6.31 d, the argument and
the time of periastron drawn per table, random times over 40 d, errors of 0.5 km/s, and the
two velocities of every epoch in a random order. The entries are the number of tables, of
60, with both semi-amplitudes within 2 percent in either order of the stars. "One exchange"
is a fit, one call of `reassign_by_orbit` and a second fit, which is what the pipeline's
candidate fits applied before D68. "Circular scan" is the repeated exchange from the table
as measured and from one assignment by the best circular curve of a scan of phases, the
procedure of the notebook before it was moved into the library.

| eccentricity | epochs | one exchange | circular scan | `assign_components` |
|---|---|---|---|---|
| 0.0 | 10 | 6 | 60 | 60 |
| 0.0 | 12 | 2 | 60 | 60 |
| 0.0 | 20 | 2 | 60 | 60 |
| 0.0 | 40 | 1 | 60 | 60 |
| 0.3 | 10 | 5 | 47 | 59 |
| 0.3 | 12 | 1 | 45 | 60 |
| 0.3 | 20 | 2 | 52 | 60 |
| 0.3 | 40 | 1 | 57 | 60 |
| 0.6 | 10 | 2 | 23 | 41 |
| 0.6 | 12 | 2 | 24 | 48 |
| 0.6 | 20 | 0 | 28 | 59 |
| 0.6 | 40 | 2 | 34 | 58 |
| 0.8 | 10 | 0 | 2 | 10 |
| 0.8 | 12 | 0 | 3 | 12 |
| 0.8 | 20 | 1 | 9 | 29 |
| 0.8 | 40 | 1 | 8 | 42 |

One exchange fails at every eccentricity, because the first fit to a table in random order
is poor and the exchanges it proposes are poor as well. The circular curve is the orbit at
zero eccentricity and a worse description of the relative velocity as the eccentricity
grows. The grid of eccentric curves (eccentricities of 0.2, 0.4, 0.6 and 0.8, eight
arguments of periastron and 60 phases each, with the three best distinct assignments kept)
recovers every table at an eccentricity of 0.3 from twelve epochs on, and most at 0.6 from
twenty. At 0.8 a table of ten or twelve epochs rarely samples the periastron passage.

On the 33 systems above, 7 percent of the epochs are exchanged under `injected`, and one
exchange gives both semi-amplitudes within 5 percent for 18, 18, 12, 14 and 12 of the 22
systems above 100 km/s under the five tiers, where `assign_components` gives 21, 21, 17, 19
and 16 (18 under the fourth with the flagged epochs left out, as in D67). Below 100 km/s
the two agree to within one system.

**The lowest chi-square is not taken as it stands.** An assignment made from the period
alone replaces the one reached from the table as measured only where it lowers the
chi-square of the orbit by more than nine times its reduced chi-square. The first form of
the function kept the lowest. On one field system of 11 epochs, 10 of them usable (an
eccentricity of 0.58, a S/N of 17), the assignment as measured gives semi-amplitudes 9 and
12 percent below the injected ones at a chi-square of 23.1 for 13 degrees of freedom. With
two epochs exchanged, an orbit of eccentricity 0.88 and semi-amplitudes eight times the
injected ones fits at 18.8, and under `labels` one of eighteen times at 15.8 against 21.1.
Over the five tiers the rule changes the assignment of ten tables and no count of systems
within 5 percent (a development measurement).

### The second minimum recorded and decided, the period window, and the period decision (D68)

**The recorded minimum.** Where the margin flags an epoch, the table records the minimum it
refers to, with the covariance of its velocities (`VelocityTable.alternative`,
`alternative_covariance`). On the sweep of the blend flag the recorded minimum is the
injected pair at each of the 33 flagged wrong epochs (22, 10 and 1 at a S/N of 15, 40 and
100), by the criterion of five quoted errors and 3 km/s, and a wrong pair at 95 of the 96
flagged correct ones (the notebook's step 3).

**The decision by an orbit.** `assign_by_orbit` compares the two minima of a flagged epoch
with predicted velocities, each through its own covariance, with the rise in the chi-square
of the spectrum added to the other one (math.md §10.6), and `assign_components` makes that
decision in every round of its fit. The reference pair was observed at 240 epochs over ten
orbits with the light fractions held (the notebook's step 3):

| S/N | flagged by a second minimum | decided | other minimum taken | wrong as measured | of those, flagged and usable | wrong among the usable epochs afterwards | usable epochs | pull rms of the decided epochs, A and B |
|---|---|---|---|---|---|---|---|---|
| 15 | 8 | 8 | 2 | 6 | 2 and 4 | 0 | 229 to 237 | 1.93, 1.48 |
| 40 | 6 | 6 | 1 | 2 | 1 and 1 | 0 | 232 to 238 | 1.50, 0.74 |

The wrong epochs that are usable as measured are the same pair in the two orders, which the
orbit interchanges (D67). At a S/N of 15 the semi-amplitudes are 87.78 +- 0.18 and
95.05 +- 0.28 km/s, for an injected 87.70 and 95.00, against 87.70 +- 0.26 and
95.05 +- 0.39 km/s from a fit to the table as measured, in which four wrong epochs enter.
The quoted errors of the decided epochs are smaller than their errors, as the pull rms
shows: they are the curvature errors at one of two minima of a valley.

On the 33 systems (the table of the subsection above) the orbit decides 34, 38, 63, 57 and
126 epochs under the five tiers and takes the other minimum at 6, 9, 22, 16 and 66.
Afterwards 1, 1, 20, 13 and 55 of them are wrong, where 0.1, 0.1, 5.3, 5.0 and 25.3 percent
of the other usable epochs are. Under the templates in error the decided epochs share the
mismatch of the templates, which the quoted errors do not include, and the wrong ones are
concentrated in the systems whose companion those templates do not measure: 11 of the 20
and of the 13 in the field system with the 7 percent secondary, and 40 of the 55 in that
system and in a field system of which the generic templates leave 17 of 62 epochs usable as
measured. At a known period the semi-amplitudes gain little from the decisions: with the
flagged epochs left out, both are within 5 percent for 21, 21, 17, 18 and 16 systems above
100 km/s and for 9, 8, 2, 3 and 1 below, against 21, 21, 17, 19 and 16 and 9, 8, 1, 3 and 1
with them decided. One Gaia system of 11 epochs with a flux ratio of 0.07 is gained under
the free scale, where 5 decided epochs take the error of the primary's semi-amplitude from
11.2 to 2.7 percent, and one field system is lost under `classified`, where the error of
the secondary's goes from 4.7 to 5.4 percent (the two systems were identified in a
development measurement). The correlation costs the same with the minimum recorded: 8.9 ms
per epoch on the sweep with the light fractions held, against 8.9 to 9.7 ms for the module
of D67 in the same session, and 47 to 50 ms against 46 to 48 ms with them measured (a
development measurement).

**The period window.** An assignment is the sign of the predicted relative velocity at
each epoch, so it needs the phase, and a period that is off by $`x/T`$ in frequency, with
$`T`$ the time span of the epochs, puts the phase off by $`x/2`$ of a cycle at either end
of the span (math.md §10.6). With `period_window=1`, `assign_components` also makes its
starting assignments at the periods within $`1/T`$ of the one given, eight per $`1/T`$,
and fits each from the period of its curve. `scripts/assignment_bench.py` gives the period
to the function with such an error, on the tables of twelve epochs of the subsection
above. The entries are the tables recovered, of 60:

| eccentricity | $`x`$ | at the period given | with a window of 1 |
|---|---|---|---|
| 0.0 | 0.1 | 57 | 60 |
| 0.0 | 0.25 | 29 | 60 |
| 0.0 | 0.5 | 6 | 60 |
| 0.0 | 1 | 1 | 60 |
| 0.0 | 1.5 | 1 | 1 |
| 0.3 | 0.1 | 56 | 60 |
| 0.3 | 0.25 | 32 | 60 |
| 0.3 | 0.5 | 5 | 60 |
| 0.3 | 1 | 0 | 60 |
| 0.3 | 1.5 | 0 | 0 |
| 0.6 | 0.1 | 40 | 46 |
| 0.6 | 0.25 | 17 | 46 |
| 0.6 | 0.5 | 0 | 46 |
| 0.6 | 1 | 0 | 44 |
| 0.6 | 1.5 | 1 | 1 |

At the period itself the function recovers 60, 60 and 48 of these tables, and with the
window at its default of zero the first table of the subsection above is reproduced
entry for entry. An error of a quarter of $`1/T`$ halves the recovery without the window.
A period outside the window is not repaired. The grid of curves is now evaluated with
Kepler's equation solved once per phase and eccentricity, since the argument of periastron
does not enter it: 2.6 ms against 8.8 ms for 13 epochs and 10.6 ms against 106 ms for 100,
with identical values (a development measurement).

**The period decision.** The pipeline's blind route measures a table with library
templates at the starting labels, proposes candidate periods from four periodograms, fits
an orbit from every candidate, and ranks the orbits by chi-square
([the pipeline](api/pipeline.md)). `scripts/period_decision_bench.py` measures that table
again for the 33 systems of the third run, with the pipeline's functions and settings, and
ranks the candidates with four forms of the candidate fit. The rank of the injected period
is the place of the first distinct orbit within 2 percent of it. One system has no table
(next paragraph), and the counts are over the other 32.

| candidate fit | first | within the first 4 | within the first 8 | absent | first, with both semi-amplitudes within 5 % | seconds per system |
|---|---|---|---|---|---|---|
| one exchange by the first fit, flagged epochs left out (before D68) | 20 | 22 | 23 | 5 | 10 | 1 |
| `assign_components` with the window, flagged epochs left out | 25 | 25 | 26 | 4 | 17 | 7 |
| `assign_components` at the candidate period only, flagged epochs decided | 25 | 25 | 25 | 6 | 16 | 4 |
| `assign_components` with the window, flagged epochs decided (the pipeline) | 26 | 26 | 26 | 5 | 17 | 7 |

The systems whose place changes between the first row and the last:

| system | epochs (usable, flagged) | before D68: rank, larger error of K | now: rank, larger error of K |
|---|---|---|---|
| mixed-0003 | 53 (48, 5) | 2, 4.6 % | 1, 0.6 % |
| mixed-0014 | 48 (46, 0) | 34, 61 % | 1, 1.3 % |
| mixed-0017 | 22 (12, 4) | 6, 12.5 % | 1, 11.2 % |
| gaia-37608387208382848 | 15 (15, 0) | 4, 106 % | 1, 0.6 % |
| gaia-40041022325608704 | 12 (12, 0) | 48, 21 % | 1, 2.0 % |
| gaia-45354171749336960 | 25 (25, 0) | absent | 1, 0.2 % |
| gaia-47620265212420096 | 13 (12, 0) | 1, 163 % | 1, 0.3 % |
| gaia-17170287112790656 | 11 (8, 3) | 23, 100 % | absent |

The repeated assignment accounts for five of the six systems that move to the first place,
and the decision of the flagged epochs for one, mixed-0017. The window accounts for
gaia-47620265212420096, a pair of nearly equal stars with 12 usable epochs over 716 d. Its
nearest candidate is 7.650 d for an injected 7.675 d, $`0.30/T`$ away. The assignment made
at that period gives an orbit at a chi-square of 175 with semi-amplitudes eleven times the
injected ones, above the declared ceiling of 250 km/s, and the injected period is then
absent from the ranking. With the window the same candidate reaches the injected orbit at
a chi-square of 14.9. The system that becomes absent has a flux ratio of 0.07, and the
generic templates do not measure its companion: every orbit near its period has a
semi-amplitude of zero or above the ceiling. Four systems are absent under every form.

The ranking is the input of the decision by the disentangling, which compares the first
four candidates. The runs of the benchmark were not repeated with these rankings, so the
number of periods that the pipeline recovers end to end is not measured here.

**Amplitudes that are not positive.** `light="global"` takes the median of the free
amplitudes over the epochs at which all are positive, and raises an error where there is
none. With the generic templates of 6000 and 5000 K, the Gaia pair of 6950 and 6530 K whose
lines are never more than 32 km/s apart is fitted as a difference of the two templates at
each of its 14 epochs, with amplitudes of 1.3 to 1.5 and -0.4 to -0.6. Until D68 the median
was then taken over those epochs. The held fractions were 1.52 and -0.52, every epoch was
on a ridge, and the period search had no usable epoch. The search of commit d5cb014
returns, at one epoch, a minimum 2.65 higher in chi-square with amplitudes of 0.74 and 0.14
and the second template at 42 km/s, 27 km/s from the systemic velocity, and the light
fractions it holds for the whole table are those of that epoch, 0.84 and 0.16 for an
injected 0.60 and 0.40. The recorded third run held 0.82 and 0.18 and did not recover the
period. The system has no table in the bench above, and in the pipeline it stops with an
error that asks for starting temperatures closer to the stars. Under `classified` two
further systems have no epoch with positive amplitudes: the field system with the 7 percent
secondary, whose template receives -0.02 to -0.07 at every epoch, and a Gaia pair with v
sin i of 101 and 99 km/s whose drawn label errors give the primary a template of 205 km/s.
Until D68 their tables held fractions of 1.045 and -0.045 and of 1.667 and -0.667, counted
all 27 and all 10 epochs as usable, and had the companion's velocities 19 km/s off in the
median for the first (measurements with the search of D67, made during the development).
The notebook measures the three systems with the amplitudes of each epoch, and none has
both semi-amplitudes within 5 percent.

### Scope of these numbers

The `injected` and `labels` tiers use the spectra from which the epochs were made, and the
`classified` tier's templates and the simulated stars are spectra of the same grid, so a
real star adds a mismatch these numbers do not contain. The period is declared wherever an
orbit is fitted, an epoch assigned or a flagged epoch decided. The label errors are one
draw per system. The line-spread function is a Gaussian, and the epochs follow the
statistics of the scanning law and not its phase. The quoted errors of a decided epoch are
those of one minimum of a blended surface and are smaller than its errors. The period
decision is measured as the ranking of the candidate periods on the tables, and the runs
of the pipeline were not repeated.

## Simulating a population: array programs compiled per system (2026-10-07)

Machine: the same desktop, CPU only, float64, JAX 0.11.0. It was shared with other work
during the measurements, so the times are indicative; the counts of compilations and the
memory are not affected. The systems are those of `draw_population(kind="eclipsing")` from
the BOSZ FGK box in the RVS band, with periods of 0.5 to 20 d, each simulated by
`benchmark.simulate_system` as DR4 epochs, half of them with one resolving power per
transit. The measurements were made with throw-away scripts and are recorded in
`internal/research/2026-10-07-rvs-eclipsing-todcor/C_pilot.md`.

Outside `jit`, JAX compiles an array operation once per argument shape and keeps the
compiled program for the life of the process. Three lengths followed from the system being
simulated: that of the model grid, whose margin is the system's velocity amplitude and
rotation, the number of epochs, and that of the rotation kernel. A fourth cause did not
depend on a shape: the Newton step of `solve_kepler` was a closure made on every call, and a
loop is compiled once per body function. A population therefore compiled for every system,
at a cost that the 400 to 800 s of a disentangling had hidden.

| quantity | before | after |
|---|---|---|
| distinct lengths of the model grid over 24 systems | 21 (4380 to 4570 pixels) | 1 (4608) |
| compilations per system, after the first systems | 59 | 0 |
| simulation per system [s] | 1.36 | 0.13 to 0.17 |
| resident memory after 24 systems [GB] | 2.40 | 0.77 |
| growth of the resident memory | 87 MB per system | none from the 20th to the 60th system |
| two templates on a shared grid [s] | 0.16 | 0.012 |
| `radial_velocity` outside `jit`, per call | 29 to 40 ms and 1.9 MB retained | 0.5 ms, nothing retained |
| a new number of epochs | 17 compilations, 0.38 s, 28 MB | 0.02 s, 1.6 MB |

The changes are four. `simulate_system` rounds the number of pixels of the grid it builds
up to a multiple of 512 by adding pixels at the red end, beyond the margin
(`rvs_model_grid(length_multiple=...)`). `simulate_dataset` evaluates the Keplerian
velocities and the velocity-to-pixel conversions in blocks of 32 epochs, and `todcor` does
the same for the barycentric velocities of a dataset. The Newton step is a function of the
module, with the eccentricity and the mean anomaly in the loop state.
`SpectralLibrary.resampled_to` is a sparse matrix product in SciPy, and for a library whose
arrays are read-only its result and the interpolator are kept, up to 96 MB per library.

**The values are unchanged.** The 24 systems were simulated before and after with the same
seeds. The delivered flux and inverse variance, the noiseless detector spectra, the
injected velocities, the S/N and the lag-one correlation of every epoch, 16 templates and a
resampled library are equal bit for bit, 186 arrays in all. The component spectra returned
with a system differ in the last 3 to 47 pixels of the unrounded grid, by up to 0.014 of
the continuum: the rotation kernel of the unrounded grid met its zero-filled end there, and
the rounded grid has the library's spectrum beyond it. Those pixels lie in the margin and
do not reach the detector. The Kepler solver in its new form equals the old one bit for
bit outside `jit`, under `jit` and `vmap`, and through `grad` and `jacfwd` (34 comparisons).
Padding the epochs to a block changes no bit for 2 to 140 epochs. For a single epoch it
changed the last bit of the velocity-to-pixel conversion, and a single epoch is not padded.

**What is not changed.** In the chain of the preceding section (simulation, two templates,
`todcor`, `assign_components`), the first three compile nothing after the first ten
systems. `assign_components` still compiles for each new number of usable epochs, two to
four programs per system over the first 80 systems, during which the process grew by 8 MB
per system, against 33 MB before the changes.

## Gaia RVS: a population of eclipsing binaries measured by correlation alone (2026-10-07)

Machine: the same desktop, CPU only, float64, shared with other work during the runs. The
experiment is reported in full in [Gaia DR4 eclipsing binaries in the
RVS](reports/gaia-rvs-eclipsing-binaries.md), with its figures and the binned tables behind
them. This section records the numbers that other pages quote and the checks that tie the
experiment to the records above.

**The experiment.** 7,800 detached eclipsing binaries were drawn in fifteen bins of G_RVS
from 6.0 to 13.5 by four classes of the primary's temperature, 130 per cell
([`albireo.eclipsing`](api/eclipsing.md)): stars on MIST tracks, periods and mass ratios of
Moe & Di Stefano (2017) from q = 0.1, isotropic orientations kept where they eclipse, and
weights that map the cells onto the 36,131 Gaia DR3 candidates of the detached light-curve
classes. Each system was simulated as DR4 epoch spectra with its eclipses and measured by
[`albireo.survey`](api/survey.md): `todcor` against BOSZ templates under three declarations
of what is known about them, and an orbit fitted with the photometric period and time of
eclipse held (`assign_by_ephemeris`). The runs are those of `scripts/rvs_eb_run.py`, and
`scripts/rvs_eb_report.py` writes the report from their tables.

**Recovery.** Percent of systems with both semi-amplitudes within 10 percent of the injected
ones, the four classes weighted to the catalogue. The last column is for the systems whose
secondary has less than a tenth of the primary's flux, and gives the share whose primary's
semi-amplitude is within 10 percent when the transits are measured with the primary's
classified template alone.

| G_RVS | injected templates | classified | one catalogue template | classified, flux ratio above 0.2 | K1 from one template, flux ratio below 0.1 |
|---|---|---|---|---|---|
| 6 to 9 | 85 | 61 | 44 | 80 | 97 |
| 9 to 10 | 80 | 60 | 47 | 81 | 97 |
| 10 to 11 | 67 | 53 | 41 | 81 | 97 |
| 11 to 12 | 52 | 43 | 39 | 70 | 94 |
| 12 to 13 | 22 | 15 | 16 | 25 | 79 |
| 13 to 13.5 | 4 | 3 | 4 | 6 | 57 |

A stratum contains every mass ratio from 0.1, and 57 percent of the weighted sample has a
secondary with more than a fifth of the primary's flux. Half of those systems are recovered
at G_RVS = 12.2, 12.0 and 12.0 under the three declarations.

**Single transits.** With the injected templates the scatter of the primary's velocity about
the velocity in its spectrum is 0.93 times the photon-limited prediction at S/N above 10,
and the pulls have robust widths of 0.98 and 1.01 for the two stars. With classified
templates the widths are 1.23 and 1.46, and with the catalogue template 2.11 and 2.11. Every
transit also carries a zero point of 0.17 km/s that no quoted error contains: against the
orbit the scatter is 0.99 times the prediction, and 1.11 times at S/N above 100. Among the
systems with a flux ratio above 0.2, 1.1, 6.5 and 20.1 percent of the usable transits have a
velocity more than five quoted errors and 3 km/s from the injected one under the three
declarations.

**Orbits.** For the recovered systems the pulls of the two semi-amplitudes have robust
widths of 0.95 and 0.99 with the injected templates and of 1.62 and 2.40 with classified
ones. The quoted error of a semi-amplitude contains the photon noise of the transits and not
the mismatch of the templates.

**The ephemeris.** The fit with the period and the time of eclipse held recovers 56, 33 and
6 percent of the systems at G_RVS 6 to 11, 11 to 12.5 and 12.5 to 13.5. `assign_components`
with the period alone recovers 55, 33 and 7 percent where its semi-amplitudes are compared
with the injected ones in the order that fits, which 20 percent of its tables needed. The
two shares differ by at most 2 percentage points in any half magnitude. At a known period
the time of eclipse names the two stars and does not add recovered orbits.

**Effects outside the baseline.** Twenty systems of every cell were simulated again with one
effect that the analysis does not model, on the same transits and noise seeds. The shares
are of systems with both semi-amplitudes within 10 percent under classified templates, and
the last column is the change of the scatter of the primary's velocity.

| effect | systems affected | recovered without it [%] | recovered with it [%] | change of the scatter [%] |
|---|---|---|---|---|
| an unmodelled third star | 590 | 51 | 33 | +28 |
| a third star above 10 percent of the light | 259 | 51 | 12 | +165 |
| Ca II emission in the line cores | 530 | 45 | 28 | +79 |
| background and normalisation of a transit | 1200 | 50 | 52 | +8 |
| the same, systems fainter than G_RVS = 11 | 400 | 25 | 26 | +4 |

In the model of the population 49 percent of the systems have an unresolved third star
(Tokovinin et al. 2006) and 44 percent a star with saturated activity, whose emission fills
the Ca II cores at the strong end of what RAVE observed in this band. These are the two
effects that the baseline leaves out and that matter, and they act in opposite directions:
among the affected systems with a flux ratio above 0.2 and G_RVS below 11, the median errors
of the two semi-amplitudes are -6.7 and -29.2 percent under a third light above a tenth,
whose lines stand at the systemic velocity, and +2.1 and +3.6 percent under the emission.

**Scale of the noise.** The primaries of the null run, measured with their own template
alone, are single stars. Their scatter about the velocity in the spectrum is 0.87 times the
photon-limited prediction at S/N above 10, and their pulls have a robust width of 0.96. For
those of 5500 to 6500 K that rotate below 20 km/s the scatter of a transit about the orbit
is 0.20, 0.30, 0.73 and 2.63 km/s at G_RVS 6.0 to 6.5, 7.5 to 8.5, 9.5 to 10.5 and 11.5 to
12.0. The errors that Gaia DR3 publishes for such stars imply 0.20, 0.36, 1.07 and 4.31 km/s
in the same ranges, which is 1.0, 1.2, 1.5 and 1.6 times the simulated scatter. With the
zero point of 0.17 km/s taken from both, a transit of DR3 has the scatter of a simulated
transit 0.5, 0.7 and 0.6 mag fainter at G_RVS = 8, 10 and 12. The simulation is at the
photon limit of the S/N that DPAC expects for a source, with the mission's median background
at every transit, and DR3's transits were not. A background that is up to 5.5 times the
median or below it raises the standard deviation of the noise of a transit by 6 percent at
G_RVS = 10 and 15 percent at 12 in the S/N model, a small part of the difference, and the
experiment does not separate the rest. If the transits of DR4 are as DR3 measured them, a
recovery quoted here at a magnitude holds about that much brighter.

**Detection and yield.** On 900 single stars analysed with the two templates of a pair, one
in a hundred has a secondary's semi-amplitude above 3.0, 6.4 and 7.7 times its quoted error
under the three declarations, and these values are the detection thresholds. Weighted to the
catalogue, with classified templates, the simulation gives 4,789 double-lined orbits
brighter than G_RVS = 12 and 7,123 brighter than 13.5, of 10,082 and 36,131 candidates, with
both minimum masses to 10 percent for 4,880 systems and to 3 percent for 1,552.

**Checks.**

- The 33 systems of the recorded disentangling runs, simulated from their recorded seeds and
  measured by the new chain with the injected templates, give 93.4 percent of usable epochs
  and both semi-amplitudes within 5 percent for 21 of 22 systems above 100 km/s of
  separation and 9 of 11 below. These are the numbers of the TODCOR notebook (D66).
- The tables of 96 systems are identical when run by one process and by six.
- 0 of the 7,800 systems raised an error.
- An earlier form of `assign_by_ephemeris` took the order of the two velocities of a transit
  from the sign of a circular curve where the eccentricity was fitted. It exchanged
  correctly measured transits of eccentric pairs of alike stars: on tables of 24 epochs it
  recovered both semi-amplitudes within 5 percent for 16 of 20 tables at e = 0.4 and 12 of
  20 at 0.6, and 20 of 20 after the correction, in which every trial shape orders the pairs
  in its own way. The runs reported here were made after it.

**Cost.** The 7,800 systems, 313,125 transits, took 109 minutes on 8 processes of the
32-thread desktop, at 1.0 GB per process. The stages of one system sum to 6.4 s with the
eight processes running (0.2 s for the simulation, 5.7 s for the correlations under three
declarations and 0.6 s for the orbit fits), and to 4.8 s in one process alone (60 systems,
one of every cell). The orbit fit with a free conjunction compiled one set of array programs
for every number of usable epochs, and a process that fitted the tables of a population grew
by 16 MB per system. The survey evaluates that fit on epochs padded to whole blocks
(`rvorbit._epoch_blocks`), which removed the growth. The padding changes the fitted values
of 5 of 40 tables, by at most 1.4e-10 of their size, so it is not the default of
`fit_rv_orbit`.

**What the population needed.** The published twin excess of Moe & Di Stefano makes 53
percent of a magnitude-limited eclipsing sample have q above 0.95. The compilation of Eker
et al. (2018) has 30 percent, and the Gaia DR3 candidates of the detached classes at most 28
percent of equal eclipse depths. The draw takes 0.3 of the published excess, rising from q =
0.85, and then has 31, 50 and 86 percent above 0.95, 0.9 and 0.7 among its systems with a
flux ratio above 0.1, against 30, 49 and 83 in the compilation.

## Gaia RVS: templates fitted to the epochs (2026-10-13)

Machine: the same desktop, CPU only, float64, shared with other work during the runs. The
method is in [§10.7](math.md#107-templates-fitted-to-the-epochs) and the interface is
[`fit_templates`](api/templatefit.md). The runs are those of `scripts/rvs_eb_run.py`
(`fitted`, `activity-fitted` and `activity-emission`), and `scripts/template_fit_bench.py`
tabulates them.

**The experiment.** Twenty systems of every cell of the population of the section above,
1,200 in all, were simulated on the transits and the noise seeds of its runs and measured
under five declarations of the templates. Three are those of that section. Under the other
two the templates are fitted to the transits out of eclipse
([`albireo.survey`](api/survey.md)). `classified-fitted` starts from the classified labels,
with the errors of the classification as Gaussian priors: 150 K or 3 percent in
temperature, 0.2 dex in log g, 0.15 dex in [M/H] and 20 percent in the rotation.
`catalogue-fitted` starts from one catalogue template for both stars, with priors of 1000 K
or 20 percent, 0.5 dex, 0.3 dex and 50 percent. The light fractions are fitted with the
labels. The table a fit starts from is put in the order the photometric ephemeris gives,
every later step uses the fitted templates and the velocities measured with them, and the
orbit is fitted at the ephemeris in both orders of the table, as under the catalogue
declaration.

**Recovery.** Percent of systems with both semi-amplitudes within 10 percent of the
injected ones, the four classes weighted to the catalogue. The second number of the fitted
columns is the share within 5 percent.

| G_RVS | systems | injected templates | classified | one catalogue template | fitted from the classified ones | fitted from the catalogue template |
|---|---|---|---|---|---|---|
| 6 to 9 | 480 | 86 | 62 | 47 | 84, 79 | 76, 75 |
| 9 to 10 | 160 | 78 | 56 | 42 | 76, 69 | 68, 65 |
| 10 to 11 | 160 | 67 | 52 | 42 | 66, 58 | 63, 57 |
| 11 to 12 | 160 | 59 | 48 | 42 | 51, 41 | 51, 40 |
| 12 to 13 | 160 | 18 | 12 | 13 | 14, 6 | 12, 3 |
| 13 to 13.5 | 80 | 5 | 2 | 2 | 2, 0 | 0, 0 |

The shares within 5 percent are 82, 73, 58, 48, 6 and 4 with the injected templates and
53, 45, 44, 35, 3 and 0 with the classified ones. Of the points between the classified and
the injected templates, the fit from a classification recovers 22 of 24 at G_RVS 6 to 9,
20 of 22 at 9 to 10 and 14 of 15 at 10 to 11. Of those between the catalogue template and
the injected ones, the fit from the catalogue template recovers 29 of 39, 26 of 36 and 21
of 25. Fainter than 11 the noise of the transits limits the orbit and the fit recovers
little.

**System by system.** The fitted declarations against the ones they start from, on the
same systems: the systems gained and lost, and the difference of the weighted shares with
the 16th and 84th percentiles of a bootstrap over systems.

| G_RVS | from the classified templates: gained, lost | difference [points] | from the catalogue template: gained, lost | difference [points] |
|---|---|---|---|---|
| 6 to 9 | 106, 2 | +22.2 (+18.9, +25.4) | 142, 0 | +28.8 (+25.2, +32.4) |
| 9 to 10 | 26, 0 | +19.4 (+15.5, +23.4) | 40, 0 | +25.4 (+20.8, +29.9) |
| 10 to 11 | 20, 2 | +13.6 (+10.1, +17.4) | 28, 1 | +21.1 (+16.9, +25.2) |
| 11 to 12 | 12, 3 | +2.9 (+0.6, +5.2) | 19, 3 | +8.9 (+6.4, +11.7) |
| 12 to 13 | 7, 5 | +1.9 (-0.2, +4.0) | 9, 8 | -0.9 (-3.6, +1.9) |
| 13 to 13.5 | 1, 1 | +0.8 (-0.4, +2.1) | 1, 2 | -2.1 (-4.2, +0.0) |

Over the 1,200 systems the fit from the classified templates gains 172 and loses 13, and
the fit from the catalogue template gains 239 and loses 14.

**The semi-amplitudes of the recovered systems.** The robust widths of the pulls of the
two semi-amplitudes over the systems recovered under each declaration are 0.95 and 1.05
with the injected templates, 1.57 and 2.54 with the classified ones, 2.02 and 3.16 with the
catalogue template, 1.03 and 1.12 after the fit from the classified templates and 1.03 and
1.15 after the fit from the catalogue template. On the 589 systems recovered with the
classified templates and with the fit from them, the median errors of the two
semi-amplitudes fall from 0.48 and 1.35 percent to 0.25 and 0.36 percent. On the 472
recovered with the catalogue template and with the fit from it, they fall from 0.87 and
1.76 percent to 0.23 and 0.29 percent.

**The fitted parameters.** Median absolute errors over the systems with both
semi-amplitudes within 10 percent, with the stars named by the orbit at the ephemeris.

| start | G_RVS | systems | Teff 1 [K] | Teff 2 [K] | log g 1 | log g 2 | v sin i 1 [km/s] | v sin i 2 [km/s] | light fraction |
|---|---|---|---|---|---|---|---|---|---|
| classified | 6 to 10 | 543 | 12 | 25 | 0.02 | 0.05 | 0.65 | 1.10 | 0.001 |
| classified | 10 to 12 | 190 | 45 | 76 | 0.07 | 0.12 | 1.94 | 3.35 | 0.008 |
| classified | 12 to 13 | 26 | 115 | 144 | 0.14 | 0.14 | 5.14 | 5.43 | 0.030 |
| catalogue | 6 to 10 | 505 | 12 | 25 | 0.02 | 0.06 | 0.70 | 1.41 | 0.001 |
| catalogue | 10 to 12 | 181 | 56 | 89 | 0.09 | 0.17 | 2.62 | 5.00 | 0.008 |
| catalogue | 12 to 13 | 24 | 191 | 264 | 0.18 | 0.24 | 7.88 | 13.62 | 0.025 |

These are errors against the labels of the same library that rendered the simulated stars.
They do not contain the error of a library against a real star.

**Convergence of the alternation.** The velocities of the last two measurements agree for
82 percent of the fits from the classified templates and 75 percent of those from the
catalogue template. A fit that did not converge marks a table that is not to be trusted:
at G_RVS 6 to 10 both semi-amplitudes are within 10 percent for 90 percent of the
converged fits and for 20 and 14 percent of the others, and at 10 to 12 for 71 and 72
percent against 11 and 16. For 85 systems the table measured with the templates fitted
from the classified ones has fewer than three usable transits where the table of the
classified templates had six or more. None of the 85 was recovered with the classified
templates. Their median flux ratio is 0.02, and 52 percent of the usable transits of their
classified tables are more than five quoted errors and 3 km/s from the injected
velocities, against 15 percent for the other systems: the fitted templates flag transits
that the classified ones measured wrongly.

**Emission in the Ca II cores.** Ten systems of every cell were simulated again with the
emission of the activity variant of the section above, and measured with the classified
templates, with the templates fitted from them, and with the equivalent width of the
emission in each star's line cores fitted beside the labels (`TemplateDeviation`). Percent
of the 282 systems with emission that have both semi-amplitudes within 10 and within 5
percent, unweighted as in the table of effects of that section:

| simulated | templates | within 10 percent | within 5 percent |
|---|---|---|---|
| without emission | classified | 48 | 41 |
| without emission | fitted | 60 | 51 |
| with emission | classified | 29 | 15 |
| with emission | fitted, the emission not in the model | 34 | 27 |
| with emission | fitted, with the emission | 50 | 48 |

Fitting the emission gains 49 systems and loses 3 against the fit without it. The fitted
equivalent widths have a median error of 0.01 Å at G_RVS 6 to 10 and of 0.06 Å at 10 to
12, for injected medians of 0.62 and 0.64 Å. Fainter than 12 the emission is not measured:
the median of the fitted widths is zero. For the stars without emission it is zero in
every range. Over the 600 systems of the run, the weighted shares with the emission fitted
are 81, 72, 59, 38 and 7 percent at G_RVS 6 to 9, 9 to 10, 10 to 11, 11 to 12 and 12 to
13, against 77, 67, 47, 34 and 5 for the fit without it and 56, 51, 39, 33 and 4 for the
classified templates. The pulls of the semi-amplitudes of the recovered systems have widths
of 1.11 and 1.08, against 1.29 and 1.19, and 1.99 and 2.98.

**Errors of the fitted parameters under correlated noise.** Sixteen simulated datasets of
twelve epochs at each lag-one coefficient, on the toy binary of
`tests/test_templatefit.py`, with eight fitted parameters each.

| coefficient | declared | rms pull of the parameters | rms pull of the velocities |
|---|---|---|---|
| 0 | | 1.10 | 1.08 |
| 0.27 | no | 1.42 | 1.39 |
| 0.27 | yes | 1.09 | 1.09 |
| 0.6 | no | 1.98 | 1.97 |
| 0.6 | yes | 1.06 | 1.11 |

**The order of two alike stars.** Two identical stars of equal light at S/N 60, 24 epochs
and six realisations at each coefficient, started from a table in the injected order. Of
the 114 usable epochs with more than 40 km/s between the stars, the table returned has
none in the other order at coefficients of 0, 0.27, 0.5 and 0.8. With the threshold of the
order not scaled for the declared correlation it has 0, 0, 3 and 11.

**Measured and not adopted.** Both on 48 systems brighter than G_RVS = 12.6 with a flux
ratio above 0.1 (`internal/research/2026-10-12-template-fit/`).

- *The template parameters solved for in the orbit fit.* With the covariance of the fit as
  their prior, 43 systems have both semi-amplitudes within 10 percent where 44 had, and the
  68th percentiles of the absolute pulls go from 1.30 and 1.25 to 1.25 and 1.27. The error
  of a velocity from the fitted templates is 0.06 of its quoted error in the median system.
  With templates that are not fitted and the variances of the classification as the prior,
  the percentiles go from 2.01 and 3.58 to 1.18 and 1.87 and 38 systems are recovered
  where 37 were. The orbit fits use the quoted errors alone.
- *Starting a loosely declared label from several values.* From the catalogue template 40
  systems are recovered with the scan and 40 without, at 11.6 against 5.1 s per fit
  (measured with the first form of the fit).

**Checks.**

- The three declarations that are not fitted give, on the 1,200 systems, the numbers of
  the run of the section above in every column compared (semi-amplitudes and their errors,
  chi-square, usable transits, light fractions, the fit with the period alone, the
  single-lined fit, the decisions of the orbit): the largest relative difference is zero.
- 0 of the 1,200 systems raised an error, and a fit was made for 1,200 and 1,199.
- An earlier form of the fit put a table measured between two passes in the order of the
  table before it wherever the other order of a pair was nearer the velocities it had. For
  two distinct stars it exchanged correctly measured transits to follow a starting table in
  error: one system at G_RVS = 6.1 had nine of its 52 transits exchanged and the secondary's
  semi-amplitude 70 percent low. The order of a pair is now decided by the chi-square of
  its two orders (§10.7). A run of the same 1,200 systems before that correction and the two
  that followed it, the exchange of the two stars and the use of the ephemeris for their
  order, recovered 680 and 643 systems under the two fitted declarations, against 761 and
  711 here. Of the systems brighter than G_RVS = 10 the fit reported here recovers 63 and
  54 that the earlier one did not, and loses none.
- The orbit under the classified declaration is fitted in the order of its templates, as in
  the section above. Its table has the stars in the other order at 80 percent or more of
  the separated transits for 82 of the 1,200 systems. Fifty-nine of those are recovered,
  by the exchange of single transits that the orbit makes where the light ratio is below 3,
  and none of the 10 with a larger light ratio. Under the fitted declarations the orbit of
  9 and 22 recovered systems is the one of the table in its other order.

**Cost.** The 1,200 systems under five declarations took 67 minutes on 8 processes. A fit
takes 2.6 s from the classified templates and 3.7 s from the catalogue template in the
median, 8.5 and 11.5 s at the 90th percentile and 27 s at most, with the eight processes
running. The alternation ends after two passes for 50 and 45 percent of the fits and runs
its four for 29 and 36 percent.

**A defect at the seams of the library boxes (note of 2026-10-21).** For a star within 5 K
below the temperature that two library boxes share (4000 and 7000 K here), `fit_templates`
rendered the upper side of the temperature difference from the next box, with the other
labels at that box's edges, so the temperature derivative was in part a difference in
gravity. The fits of this run took that path for any star that came within 5 K below a
seam. The defect was fixed on 2026-10-21; its effect on these numbers was not measured.

## Gaia RVS: the detection gate on faint pairs (2026-10-13)

Machine: the same desktop, CPU only, float64, shared with other work during the runs. The
rule is under [The detection gate](api/pipeline.md) on the pipeline's page, and the
scripts and their full tables are in `internal/research/2026-10-13-detection-gate/`.

**The question.** In the bootstrap of a binary without a period, a companion's velocity
has no weight in the period search and the candidate fits where its detection statistic
is below `detection_min`, 100 (D65, above). On a faint table that removes the searches
that need the companion. Two changes were measured: searching the table as measured while
the fits stay gated, and a threshold that is lower where the pair as a whole is weakly
detected. The first was not made and the second was (D71).

**The samples.** (1) The 32 blind tables of the benchmark, on which the threshold was
set. (2) Tables of the simulated survey of eclipsing binaries of the sections above, the
transits out of eclipse measured with classified templates: 1,200 held-out tables
selected for an orbit at the known period with both semi-amplitudes within 10 percent,
150 of them, and 400 tables with at least 8 usable epochs drawn without regard to the
orbit. These tables are rebuilt from stored rows without second minima, so the decision
of the epochs flagged for one is not exercised on them. (3) 150 systems of that
population with G_RVS between 11 and 13 and at least 12 transits, simulated by the
benchmark's simulator and measured by the pipeline's own bootstrap stage with the two
unrotated templates of the blind tier (6000 and 5000 K), of which 122 have a table and a
decision. The candidates and the candidate fits are the pipeline's functions in every
case, with the pair exchanged where the rule on the light fractions allows it.

**The search without the gate.** On the 1,200 tables, with the fits gated:

| search | listed within 2 % | within reach of a fit | rank 1 | rank 1, both K within 10 % |
|---|---|---|---|---|
| gated | 1,122 | 1,107 | 1,072 | 947 |
| the table as measured | 1,162 | 1,151 | 1,069 | 947 |

Within reach is within $`1/T`$ in frequency, $`T`$ being the span of the usable epochs: of
the candidate fits started within $`0.5/T`$ of the injected period 204 of 210 end on it,
and of those started beyond $`2/T`$ and within 2 percent none of 209 does. The search of
the table as measured gains one table at rank 1 and loses four. The periods it adds are
those of faint pairs of alike stars: on the 43 tables on which it alone lists the period,
the median G_RVS is 12.1, the light ratio is above a third on all, a median 40 percent of
the usable epochs have the pair in the other order, and the companion is below 100 at
every usable epoch on 28. With the companion gated, the first component's column that
the fits are left with holds the velocities of both stars and has no pair to exchange.

**Companion velocities below the threshold.** The error of a velocity is that of its pair
against the injected velocities, in the order of the pair that fits better. Over the
147,796 usable epochs of the 5,286 survey tables outside the 1,200:

| velocities | number | within 20 km/s % | above 50 km/s % | median error, km/s |
|---|---|---|---|---|
| statistic above 100 (kept by the fixed threshold) | 91,697 | 85.5 | 9.4 | 3.2 |
| below 100 (removed by it) | 56,099 | 40.0 | 44.0 | 34.5 |
| below 100 and at least 25 | 25,893 | 62.1 | 23.1 | 13.1 |
| returned by the first two conditions | 8,413 | 73.2 | 6.5 | 11.8 |
| returned by the rule adopted | 6,672 | 79.6 | 2.2 | 10.6 |

A statistic between 25 and 100 is not worth the same on every table. The errors above
50 km/s are 8 to 14 percent of such velocities where the first component has a median
statistic below 1,000, and 43 percent where it is above 5,000: beside a strong first
component a weak solution is often the second template fitted to the residuals of the
first, and on a faint pair there is no such residual above the noise. The first two
conditions are a statistic of at least 25, the value under which the table's summary
counts a weak detection, and of at least a tenth of the statistic of the epoch as a
whole: the rise in chi-square when every template is removed, or the first component's
own statistic where that is larger. The whole does not fall where the lines of a bright
pair blend, as both of the stars' statistics do, so a blended epoch keeps its threshold.

**The antiphase of the two columns.** With templates far from the stars the two
conditions are not enough. On the 122 pipeline-built tables they return 833 velocities,
of which 24.7 percent are more than 50 km/s off: the second template takes up the lines
that the first does not fit and follows the first star. The velocities of the two stars
of a binary lie on a line of negative slope whatever the period, so the correlation
coefficient of the two columns, over the usable epochs that meet the two conditions,
separates the cases. The survey columns are the tables outside the 1,200, and every
table has at least eight such epochs.

| coefficient | survey: tables | velocities returned | within 20 km/s % | above 50 km/s % | pipeline-built: tables | velocities returned | within 20 km/s % | above 50 km/s % |
|---|---|---|---|---|---|---|---|---|
| below -0.95 | 366 | 5,907 | 82.2 | 1.2 | 30 | 392 | 80.1 | 1.5 |
| -0.95 to -0.90 | 49 | 765 | 59.7 | 9.4 | 5 | 64 | 48.4 | 10.9 |
| -0.90 to -0.80 | 16 | 246 | 45.1 | 20.7 | 2 | 23 | 39.1 | 8.7 |
| -0.80 to -0.50 | 14 | 191 | 55.0 | 20.9 | 4 | 50 | 30.0 | 16.0 |
| above -0.50 | 17 | 199 | 24.1 | 47.2 | 15 | 207 | 7.2 | 76.3 |

The condition adopted is a coefficient below -0.9 over at least eight epochs. With it
the rule returns 456 velocities on 35 of the pipeline-built tables, of which 2.9 percent
are more than 50 km/s off, against 19.7 percent of the velocities above 100 of the same
tables. The velocities returned are noisier than those the threshold keeps and less
often grossly wrong. The cut was fixed at -0.7 after the first 50 of the pipeline-built
systems had been read, and was moved to -0.9 after an independent review measured the
rule on the other runs of the survey: over eight combinations of run and declaration
the velocities returned are within 20 km/s for 77 to 84 percent below -0.9 and for 28 to
62 percent between -0.9 and -0.8. The two cuts give the same counts of decisions on the
samples of this section.

**The period decided.** Rank 1 and rank 1 with both semi-amplitudes within 10 percent,
with the tables gained and lost against the fixed threshold in brackets. The last row is
the changed package. The row above it is the first two conditions alone, with the whole
as the reference.

| threshold | blind, 32 | survey, 150 | survey, 400 without selection | survey, 1,200 |
|---|---|---|---|---|
| fixed at 100 | 26, 18 | 136, 114 | 306, 169 | 1,072, 947 |
| none | 23, 17 | 139 (5, 2), 135 (21, 0) | 299 (9, 16), 202 (41, 8) | not run |
| fixed at 25 | 24, 17 | 140 (5, 1), 136 (22, 0) | 312 (8, 2), 202 (41, 8) | not run |
| 25 and a tenth of the epoch | 26, 18 | 140 (5, 1), 126 (12, 0) | 310 (5, 1), 190 (21, 0) | 1,106 (36, 2), 1,018 (71, 0) |
| the rule adopted | 26, 18 | 141 (5, 0), 126 (12, 0) | 311 (5, 0), 184 (15, 0) | 1,107 (36, 1), 1,013 (66, 0) |

On the blind tables the rule adopted gates no velocity differently from the fixed
threshold: the largest share of the epoch's statistic that a companion below 100 has on
them is 0.066. Their ranking is the one recorded in the sections above, and
`scripts/period_decision_bench.py` with the changed package prints the recorded row. The
150 tables are among the 1,200, and on the other 1,050 the period is first on 966
against 936 and both semi-amplitudes are within 10 percent on 887 against 833. On the
927 of the 1,200 whose first component has a median statistic above 500 the rule changes
no decision. On the 122 where that median is below 125 the period is first on 60 against
31, and both semi-amplitudes are within 10 percent on 53 against 11.

On the 122 pipeline-built tables, by what the bootstrap hands to the disentangling: the
period with both semi-amplitudes within 15 percent, which become a Gaussian prior; the
period with a semi-amplitude held or outside the declared range, which the disentangling
then searches; the period with a semi-amplitude more than 30 percent off, which becomes a
wrong prior; or another period. Two tables of every row lie between 15 and 30 percent.

| threshold | period first | both K within 15 % | companion open | more than 30 % off | period wrong |
|---|---|---|---|---|---|
| fixed at 100 | 53 | 20 | 28 | 3 | 69 |
| none | 68 | 43 | 16 | 7 | 54 |
| 25 and a tenth of the epoch | 67 | 40 | 19 | 6 | 55 |
| the rule adopted | 64 | 37 | 22 | 3 | 58 |

Twelve tables go from a wrong period to both semi-amplitudes and one the other way, with
the injected orbit then at rank 3 behind an alias. The number of wrong priors does not
rise, and with the first two conditions alone it doubles. On the 72 tables read after
the first form of the rule was fixed, 11 gain and none loses.

**The pipeline end to end.** The blind tier was run by the pipeline with the package
before the change and with the changed one, on the same simulated epochs: the search and
the candidate fits, the comparison of the best four candidates by the disentangling's
likelihood, the disentangling, the label fit, TODCOR against the fitted templates and the
orbit fit. The systems are the 21 of the 122 pipeline-built tables on which the outcome
of the candidate fits changes, and two systems of the recorded benchmark. They and the
measures were fixed before a result was read. The disentangling's period is bounded to
within 3 percent of the period the bootstrap hands on, so a run whose bootstrap handed on
a period more than 10 percent from the injected one was stopped after 30 minutes and
counted as not recovered: six runs before the change and none after it. No run failed.

| the final result, of 21 | before the change | after it | gained | lost |
|---|---|---|---|---|
| period within 2 percent | 10 | 20 | 10 | 0 |
| period, and both semi-amplitudes within 10 percent | 8 | 17 | 9 | 0 |
| period, and both semi-amplitudes within 5 percent | 6 | 13 | 8 | 1 |

The two benchmark systems give the same final period and semi-amplitudes to every digit
before and after the change. The gain is that of the first four candidates of the
ranking, which the disentangling compares, and not that of the first place: on the 21
tables the injected period is first on 8 with the fixed threshold and on 19 with the
rule, and within the first four on 11 and on 20. Over the 122 tables it is within the
first four on 60 and on 69, with none lost. The runs took 9.5 hours before the change and
5.8 after it. A bootstrap that hands on a wrong short period with a semi-amplitude left
open sends the disentangling through the declared range on a velocity budget of about
1,000 km/s or more, and the rule takes that path less often.

**Scope of these numbers.** Apart from the 23 systems of the last table they are the
bootstrap's decision, and all are of simulated tables with Gaussian noise at a lag-one
coefficient of 0.27. The 33 systems of the benchmark were not run again, and a floor of
25 has not been measured against cosmic rays or bad pixels. A weak
companion beside a strong first component stays gated whether it is a detection or not:
on the survey tables a threshold of 25 everywhere has both semi-amplitudes on 22 further
tables of 150 where the rule has 12, and it loses two first places on the blind tables.
Tables with fewer than eight epochs that meet the conditions, tables whose errors are
more than about a quarter of the semi-amplitudes, and tables of three components keep
the fixed threshold. The antiphase condition has one known failure: two identical
templates narrower than the lines of a single star divide its line in either order. A
simulated star at rest whose lines are three times as broad as the templates gives a
coefficient of -0.86 at a S/N of 5 and -0.94 at a S/N of 9, where the statistics are
above 100 and the fixed threshold returns an orbit of two components already.

## The three-code comparison at a common resolution (2026-10-15)

The accuracy values of the three-code comparison (the fd3, shift-and-add and three-way
sections of 2026-08-14 and 2026-08-15, and the re-run of 2026-08-16) scored every code
against the injected spectra before the line-spread function. `simulate_dataset` convolves
each epoch with the LSF, a Gaussian of σ = 6 km/s (2 px), after summing the components.
albireo is given the LSF and returns the component spectra deconvolved, *d*. fd3 and
shift-and-add take no LSF and return them at the instrumental resolution, *B d*. The
recorded errors of fd3 and shift-and-add therefore contained the broadening of the LSF
itself: *B d* − *d* on the benchmark's mask is 0.0190 / 0.0206 mean-aligned, against fd3's
recorded 0.0198 / 0.0223. The statement that albireo is about twice as accurate, and its
explanation, that the prior constrains the low-*k* modes, rested on those values.

Harnesses: `scripts/fd3_bench.py`, which now scores at the instrumental resolution and
prints the recorded convention beside it, and `scripts/fd3_bench_checks.py` for the noise
realizations, the smoothing weights, the frequency bands, the bias and the number of sweeps.
Machine and fd3 build: those of the 2026-08-16 re-run.

### Scoring convention

Every code is scored against *B d*, the injected spectra convolved with the simulator's own
kernel (`gaussian_kernel` at 6 km/s, truncated at 4σ). albireo's deconvolved spectra are
convolved with the same kernel before scoring, so that the three codes estimate the same
quantity. The core is where *B d* is below −0.15, with 80 px left out at either end (596
and 522 px for the two components). The mask of the recorded tables, *d* < −0.15, changes
the aligned values of albireo, fd3 and shift-and-add at 7 and 50 sweeps by at most 0.0001
(seed 7). The errors are given raw and mean-aligned, with the mean of the error over the
core removed. The data do not determine that mean: albireo's smoothness prior sets it, and
fd3 and shift-and-add leave it to the user.

### Reproduction of the recorded values

Before any re-scoring, the seeded harness reproduced every recorded value to the printed
precision: the twelve values of the three-way table and the three rows of the sweep table.
The exported fd3 inputs are checksum-identical to those of the 2026-08-16 re-run, and a new
fd3 run gives a byte-identical `.mod` file.

### Accuracy at the instrumental resolution

Seed 7 is the recorded realization. The configuration is the harness's: the orbit held at
the injected values, the LSF given to albireo, and its smoothing weights held at τ = 300 and
η = 5.

| | comp 1 raw / aligned | comp 2 raw / aligned | aligned against *d* (the recorded convention) |
|---|---|---|---|
| albireo | 0.0078 / **0.0033** | 0.0131 / **0.0052** | 0.0093 / 0.0116 |
| fd3 | 0.1653 / 0.0055 | 0.2698 / 0.0090 | 0.0198 / 0.0223 |
| shift-and-add, 7 sweeps | 0.0335 / 0.0145 | 0.0725 / 0.0226 | 0.0248 / 0.0302 |
| shift-and-add, 50 sweeps | 0.0319 / 0.0086 | 0.0594 / 0.0113 | 0.0221 / 0.0239 |
| shift-and-add, limit | 0.0056 / 0.0041 | 0.0106 / 0.0064 | 0.0209 / 0.0227 |

Over twenty noise realizations (seeds 1 to 20 of the simulator's noise, with the spectra,
epochs and orbit of the benchmark):

| aligned, mean ± sd | comp 1 | comp 2 | relative to fd3, mean (range) per seed |
|---|---|---|---|
| albireo | 0.0033 ± 0.0006 | 0.0054 ± 0.0010 | 0.61 (0.46–0.81), 0.63 (0.44–0.87) |
| fd3 | 0.0054 ± 0.0004 | 0.0085 ± 0.0006 | |
| shift-and-add, 7 sweeps | 0.0146 ± 0.0002 | 0.0228 ± 0.0002 | 2.69, 2.68 |
| shift-and-add, 50 sweeps | 0.0086 ± 0.0002 | 0.0117 ± 0.0003 | 1.60, 1.38 |
| shift-and-add, limit | 0.0040 ± 0.0004 | 0.0062 ± 0.0007 | 0.73, 0.73 |

albireo's aligned error is lower on both components than fd3's and than shift-and-add's at
7 and 50 sweeps on every seed, and lower than the limit of shift-and-add on 15 of the 20.

### The frequencies at which the errors differ

Each error is split into three frequency bands by Gaussian filters whose transfer is one
half at the band edges. The low band holds the periods at which the epochs give the
difference mode less than half its information
([math.md §5.1](math.md#51-the-low-frequency-degeneracy-the-undulations-theorem)),
computed from the benchmark's relative shifts: periods above 171 px (514 km/s). The line
band runs from there to the cutoff of the LSF, where its transfer is one half, at a period
of 10.7 px. Above the cutoff *B d* has almost no power, and an error there is noise. Seed 7,
aligned core RMS against *B d*, comp 1 / comp 2 (the parts do not add exactly in
quadrature, because the core is a subset of the window):

| | total | low band | line band | above the LSF cutoff |
|---|---|---|---|---|
| albireo | 0.0033 / 0.0052 | 0.0025 / 0.0036 | 0.0015 / 0.0022 | 0.0011 / 0.0018 |
| fd3 | 0.0055 / 0.0090 | 0.0025 / 0.0036 | 0.0015 / 0.0022 | 0.0045 / 0.0074 |
| shift-and-add, 7 sweeps | 0.0145 / 0.0226 | 0.0139 / 0.0216 | 0.0020 / 0.0024 | 0.0024 / 0.0039 |
| shift-and-add, 50 sweeps | 0.0086 / 0.0113 | 0.0079 / 0.0101 | 0.0019 / 0.0023 | 0.0024 / 0.0039 |
| shift-and-add, limit | 0.0041 / 0.0064 | 0.0024 / 0.0036 | 0.0019 / 0.0023 | 0.0024 / 0.0039 |
| albireo, no LSF given | 0.0052 / 0.0078 | 0.0025 / 0.0036 | 0.0015 / 0.0022 | 0.0041 / 0.0060 |
| albireo, no LSF, ML-II weights | 0.0035 / 0.0053 | 0.0026 / 0.0037 | 0.0015 / 0.0022 | 0.0015 / 0.0019 |

In the low band and in the line band albireo and fd3 have the same error, and in the low
band the limit of shift-and-add has it too. The explanation recorded for albireo's margin,
that the prior constrains the low-*k* modes, therefore does not hold. At low frequencies the
prior is weak against the data: its curvature term falls as the fourth power of the
frequency, and its ridge outweighs the epochs only in modes longer than the window, so that
in effect it constrains the constant offset, which the alignment removes. albireo's lower
error lies above the LSF cutoff. albireo is given the LSF, and its deconvolved spectra,
convolved with the LSF for scoring, lose the noise at the frequencies where *B d* has no
power. fd3 keeps that noise. Shift-and-add interpolates each observation into the rest frame of a component,
which smooths part of it. After 7 or 50 sweeps shift-and-add differs in the low band, where
its iteration converges slowly.

### The information given to each code

albireo is given the LSF, which fd3 and shift-and-add do not take. Given an identity kernel
instead (σ = 0.001 km/s), the information the other codes receive, albireo's aligned errors
are 0.96 and 0.92 times fd3's over the twenty seeds (range 0.78 to 1.12). At the harness's
weights its prior removes little of the noise above the cutoff (0.0041 / 0.0060 there,
against fd3's 0.0045 / 0.0074).

The harness holds the smoothing weights at τ = 300 and η = 5, the starting values of the
`Disentangler` interface, which then fits them by ML-II. Fitted by ML-II at the injected
orbit, they are τ ≈ 7,970 and 6,480 and η ≈ 2.0 and 3.4 with the LSF, and τ ≈ 21,100 and
17,150 and η ≈ 1.6 and 2.8 without it, within 3% of these values on every seed:

| aligned, 20 seeds, mean ± sd | comp 1 | comp 2 | relative to fd3 |
|---|---|---|---|
| LSF given, weights held (the harness) | 0.0033 ± 0.0006 | 0.0054 ± 0.0010 | 0.61, 0.63 |
| LSF given, ML-II weights | 0.0032 ± 0.0007 | 0.0053 ± 0.0012 | 0.60, 0.63 |
| no LSF, weights held | 0.0052 ± 0.0004 | 0.0079 ± 0.0007 | 0.96, 0.92 |
| no LSF, ML-II weights | 0.0036 ± 0.0006 | 0.0056 ± 0.0011 | 0.66, 0.66 |

With its weights fitted, albireo without the LSF removes most of the noise above the cutoff
through the curvature term (0.0015 / 0.0019 there, seed 7), and its errors are two thirds of
fd3's. With the LSF given, the fitted weights change the mean errors at the instrumental
resolution by 3% or less, but they change the deconvolved spectra. Against the injected
spectra before the LSF the aligned errors are 0.0093 / 0.0116 at the held weights (the
values of the earlier tables) and 0.0044 / 0.0071 at the ML-II weights (seed 7; 0.0046 /
0.0072 over the twenty seeds). fd3 and shift-and-add return no deconvolved spectrum, so
these values have no counterpart in the comparison.

### Bias

On a noiseless copy of seed 7, with the weights kept, the error of each code is its bias.
fd3's aligned bias is below 0.0001: it multiplies each Fourier mode by the transform of a
linear interpolation, the simulator's shift operator, so all of its error is noise.
albireo's bias is 0.0008 / 0.0014, in the low band, from the ridge of the prior.
Shift-and-add's bias is 0.0143 / 0.0222 after 7 sweeps, 0.0080 / 0.0105 after 50, and
0.0015 / 0.0015 at the limit, where it lies in the line band: the interpolation of each
observation into the rest frame smooths the lines.

### Shift-and-add and the number of sweeps

| sweeps | comp 1 raw / aligned | comp 2 raw / aligned | wall-clock time |
|---|---|---|---|
| 1 | 0.0481 / 0.0385 | 0.1296 / 0.0362 | 0.0039 s |
| 7 | 0.0335 / 0.0145 | 0.0725 / 0.0226 | 0.0269 s |
| 50 | 0.0319 / 0.0086 | 0.0594 / 0.0113 | 0.194 s |
| 500 | 0.0264 / 0.0098 | 0.0468 / 0.0135 | 2.38 s |
| 5,000 | 0.0080 / 0.0047 | 0.0149 / 0.0072 | 25.8 s |
| 20,000 | 0.0056 / 0.0041 | 0.0106 / 0.0064 | 103 s |
| limit | 0.0056 / 0.0041 | 0.0106 / 0.0064 | |

Seed 7. The times are for a fresh interpreter that never imports jax, the minimum of five
after a warmup (20,000 sweeps: one run), with another job holding about 12% of the CPU. The
7-sweep time is 2% above the 0.0263 s of the 2026-08-16 re-run, and the time per sweep rises
from 3.8 ms to 5.1 ms in the longest runs.

The aligned error is not monotonic in the number of sweeps. It falls to 0.0086 / 0.0113 at
50 sweeps, rises to 0.0098 / 0.0135 at 500, and falls again to the limit, which the iterate
reaches to 7 × 10⁻⁶ (largest absolute difference) after 20,000 sweeps. The limit is the
fixed point of the iteration, solved directly from the shift matrices. The raw error falls
with it, from 0.0335 / 0.0725 at seven sweeps to 0.0056 / 0.0106. In the periodic analysis
of González & Levato the mean level of each component is a fixed point of the iteration. On
a window padded with continuum (the module's zero padding of deviations) it is not exactly
one, and over thousands of sweeps the padding determines it.

At the instrumental resolution seven sweeps are therefore far from converged. Stopping at
the published count leaves errors 4.4 times albireo's, almost all of it in the low band.
5,000 sweeps (26 s) bring the errors below fd3's. The limit, after about 20,000 sweeps
(103 s), has errors 1.2 times albireo's and 0.73 times fd3's, against 0.059 s for albireo
and 0.064 s for fd3 on one thread. Shift-and-add is the fastest of the three codes at the
published count of sweeps, and the slowest at its limit.

### Status of the earlier tables

The tables of "Comparison with fd3", "Clean-room shift-and-add implementation" and
"Three-way comparison on identical data" now give the values at the instrumental
resolution, with the recorded values beside them. Their wall-clock times are those recorded
at the time, except the sweep table's, which are the fresh-process times above. The
reproduction statements of the partial recheck and of the 2026-08-16 re-run remain true of
the computation, which is unchanged. [The comparison with other codes](comparison.md#4-accuracy-and-speed-on-identical-data)
quotes the values of this section. The agreement of albireo and shift-and-add on the observed
spectra of AI Phe was scored in the same convention on 2026-10-19
([AI Phoenicis](#agreement-with-shift-and-add-at-a-common-resolution-2026-10-19)).

## Labels from epochs sharper than the library (D74, 2026-10-19)

The label stage's epoch comparison applies `sqrt(sigma_inst^2 - sigma_lib^2)` to the
templates (§9.2a of the method), so it cannot run where the library is broader than the
data. Three routes to absolute epoch velocities, a systemic velocity and labels for such
data were measured on the two binaries of the APF and PEPSI validation
([tutorial](tutorials/apf-pepsi.md)), whose spectra are not distributed with albireo. PEPSI:
seven epochs at R = 44,300 (sigma 2.874 km/s). APF: twenty epochs at R = 46,600-56,000
(sigma 2.273-2.731 km/s). Both were fitted on a model grid of 2 km/s.

Harness: the fits of the validation runs were rebuilt from their saved MAPs with the
pipeline's own declaration functions. The model grids, velocities and hyperparameters are
as recorded, and the rebuilt fits reproduce the written velocity tables to 5e-7 km/s, so no
disentangling was repeated. The scripts were run from the session's scratch area and are not
part of the repository.

### The routes

- **(a) Smoothed epochs.** The label fit on epochs smoothed to
  `sqrt(sigma_lib^2 + sigma_q^2)` = 7.04 km/s (BOSZ at R = 20,000, `sigma_q` = 3 km/s), with
  the epochs' own inverse variances. This is the route adopted (`Fit.match_labels(...,
  smoothing="auto")`; method §9.2b).
- **(b) Library-template zero points.** Each component's zero point is the median, over the
  epochs, of the velocity against a library template less its differential velocity. The
  templates are at the pipeline's starting labels, or at labels fitted by `fit_templates`,
  which is how the dedicated analysis of the validation set its zero points.
- **(c) Libraries sharper than the data.** The label fit at the data's resolution on a
  1.4 km/s model grid. For PEPSI the library is BOSZ at R = 50,000 (126 nodes, 6250-7500 K,
  log g 4.0-5.0, [M/H] -2.0 to -0.5). For APF it is the original-resolution BOSZ synthesis,
  intrinsic spectra sampled every 1.07 km/s, convolved to 1.0 km/s and declared at
  R = 117,000 (60 nodes, 5500-6500 K, log g 3.0-4.5, [M/H] -1.25 to -0.75).

### Systemic velocities

The systemic velocity is the shared gamma of `fit_rv_orbit` on the absolute table, and
`gamma_A - gamma_B` is the difference of the two gammas of the same fit with one systemic
velocity per component. Values are relative to route (c), in km/s; the orbit errors of
gamma are 0.03 km/s (APF) and 0.015 km/s (PEPSI).

| route | APF | APF gamma_A - gamma_B | PEPSI | PEPSI gamma_A - gamma_B |
|---|---|---|---|---|
| (c) sharper library | 0 | +0.120 | 0 | -0.098 |
| (a) smoothed, epochs' own variances | +0.036 | +0.178 | -0.045 | +0.029 |
| (a) smoothed, propagated variances | +0.024 | +0.174 | | |
| (a) `sigma_q` = 5 km/s | | | -0.067 | +0.065 |
| (b) labels from `fit_templates` | +0.017 | +0.197 | -0.029 | -0.055 |
| (b) starting labels | -0.043 | +0.181 | -0.060 | +0.378 |
| (b) labels from `fit_templates`, epochs smoothed | | | +0.022 | +0.146 |
| dedicated analysis | +0.023 | +0.096 | -0.226 | -1.177 |

The dedicated analysis used its own reduction of the APF exposures. Velocities against the
same library templates differ between the two reductions by +0.302 km/s per APF epoch (median
of the mean of the two stars, rms 0.102 km/s over 19 epochs) and -0.004 km/s per PEPSI epoch
(rms 0.005 km/s), and its APF row is given on the reader's scale. Which of the two APF scales
is correct was not established here. Its PEPSI row comes from its own orbit
(K_A = 63.09 km/s against 62.78) and from a per-star estimator over seven epochs, with an
error of 0.42 km/s.

One grid step in one label of one star (250 K, 0.5 dex in log g, 0.25 dex in [M/H]) moves
the systemic velocity of route (b) by at most 0.021 km/s (APF) and 0.042 km/s (PEPSI).
Fitting the orbit to the library-template velocities themselves, instead of taking the
median offsets, spreads it over 0.07 and 0.12 km/s. The routes share the BOSZ line list and
its one-dimensional LTE rest frame, so this comparison measures the handling of the
resolution and the template mismatch, not the absolute accuracy of the systemic velocity.

### Labels

Teff (K), log g, [M/H] and v sin i (km/s) of route (a) against route (c):

| | APF A | APF B | PEPSI A |
|---|---|---|---|
| Teff | +166 | +122 | -9 |
| log g | +0.34 | +0.29 | +0.13 |
| [M/H] | +0.04 | +0.04 | -0.01 |
| v sin i | -1.6 | below the smoothed width | -1.2 |

The PEPSI secondary is on the box's lower Teff and upper log g bounds in both routes and is
flagged as collapsed; the box does not bracket it. `fit_templates` at R = 20,000 against the
APF epochs put log g on the box's bound for both stars and v sin i at 3.4 and 2.7 km/s,
against 9.2 and 6.4 from route (c). The reduced chi-square of route (c) is 1.13 on APF (the
disentangling's z-rms 1.008); that of route (a) is 3.4 times its noise expectation.

### The noise treatment and the smoothing width

With the epochs' own inverse variances and with the propagated variances, route (a) gave
zero points within 0.014 km/s and labels within 12 K and 0.01 dex on APF. The formal errors
differ by `(sum k^2)^-1/2` = 4.7 (`sum k^2` = 0.045 on APF, 0.126 on PEPSI), and the reduced
chi-squares by 22. Route (a) on PEPSI with the registered FGK box, whose [M/H] axis ends at
-1.0 (the fit extrapolated to -1.24), and with the low-metallicity box gave systemic
velocities 0.011 km/s apart, while the primary's Teff differed by 410 K and its [M/H] by
0.43 dex. Since 2026-10-21 a uniform label prior that extends beyond a box library is
narrowed to the box with a warning, and the epoch comparison bounds every label of a box
library by the box, so the same declaration would now be bounded at [M/H] = -1.0, with a
warning where the declared prior is uniform.

### Cost

Wall-clock times were measured with two or three jobs on the 32-thread desktop. The
smoothing takes under 15 s. The label stage took 200-560 s for route (a) and 650-700 s for
route (c). Its peak memory was about 12 GB with the 455-node FGK box on the 18,739-pixel PEPSI
grid and 4-5 GB with boxes of 60-126 nodes. With the 455-node box on the 36,085-pixel APF
grid it passed 11 GB within half a minute and was stopped when the machine, which was
running other jobs, ran out of memory. The label stage then evaluated every node of the
library on the model grid at once, so its memory grew with both. Since 2026-10-20 the node
scan evaluates the nodes in blocks of 32, and on simulated cases of 18,739 and 36,085
pixels with the 455-node box the stage peaks at 4.1 and 5.3 GB of commit (`CHANGELOG.md`).
`fit_templates` took 15 s (PEPSI) and 230 s (APF). The R = 50,000 boxes are 1371 MB (FGK)
and 1140 MB (hot) to download; the original-resolution files are 12.5 MB per node, about
5.7 GB for the FGK box.

### The pipeline's own stages

Run through the pipeline's label, zero-point, velocity and orbit stages with the adopted
code (`smoothing="auto"`, a kernel truncated at five sigma), the two binaries gave the
systemic velocities of route (a) to 0.003 km/s, with the smoothing flagged and the
zero points adopted. On APF the shared systemic velocity carries the stars' 0.18 km/s
zero-point difference into the orbit: K_A rises by 0.02 km/s (its error is 0.05), e from
0.0037 to 0.0048, and the reduced chi-square from 5.4 to 6.3.

### Scope of these numbers

There are two binaries, with one spectral window each. The comparison does not test the
absolute systemic velocity, for which the line list, the 1D atmospheres, convective
blueshift and gravitational redshift are common to every route. The closed loop of
`tests/test_label_smoothing.py` tests the smoothing alone: with epochs at 7 km/s and a library
at R = 15,000 the labels and frame offsets agree with those of the native comparison with
the intrinsic library to 3 K, 0.003 dex and 0.03 km/s.

## The optimization pass of 2026-10-21

An audit of every module of the package (D76) listed defects and the costs of compilation,
memory and repeated work, which were then removed. This section records the measured
effect on a fit and on the fast test suite, and the changes that were measured and not
made because they alter recorded results.

### The quickstart fit before and after

`scripts/compile_bench.py out.json --laplace` was run in a fresh process on 3605cc6 (the
code before the pass) and then on the code after it, one after the other on the otherwise
idle desktop (18 GB free, 3% CPU at the start). The declaration is that of
`docs/quickstart.md` on the packaged example, 300 L-BFGS steps. Compilations are XLA
backend compilations; memory is the resident set after each stage and the process's peak
working set so far.

| Stage | Wall-clock time [s] | Compilations | Compilation time [s] | Resident set [GB] | Peak working set [GB] |
|---|---|---|---|---|---|
| first `fit()` | 79.6 → 62.6 | 685 → 99 | 15.8 → 3.0 | 1.91 → 0.57 | 2.12 → 0.77 |
| second `fit()`, same declaration | 75.4 → 65.6 | 38 → 1 | 8.6 → 1.6 | 2.06 → 0.59 | 2.26 → 0.84 |
| `summary()` | 0.6 → 1.6 | 12 → 86 | 0.5 → 1.3 | 2.10 → 0.71 | 2.26 → 0.84 |
| `laplace_check()` | 15.3 → 3.8 | 516 → 18 | 10.5 → 1.9 | 2.70 → 0.83 | 3.06 → 1.27 |

The best fit is identical bit for bit: potential -28052.559579827797, gradient norm
382.87787057846987, 300 steps, and every parameter equal. The Laplace check is valid in both,
and its eigenvalues and the diagonal of its covariance differ by at most 1.6e-14 and
1.7e-14 relative, because the Hessian is now compiled (CHANGELOG.md, [Unreleased]).
`summary()` compiles the eager evaluation of the problem at the best fit, which the eager
initialization of the optimizer used to compile as a side effect; the total over the four
stages is 204 compilations instead of 1,251.

Compilation is now 3 s of the 62.6 s of a first fit, and the 300 L-BFGS steps take the
rest. The cost of an evaluation of the marginal likelihood and its gradient is unchanged:
every change that would reduce it alters the last bits of the result (below).

### The fast test suite

`pytest --no-slow --no-network`, one module per process, three processes drawing from one
queue with the largest test file first, on the desktop with other jobs light: 380 s after
the pass against 450 s before, for 1,731 tests against 1,404. The 61 modules that both
versions have take 1,047 s of process time against 1,324 s; the 12 new modules, which hold
regression tests of the defects fixed, take 91 s. The modules whose time changed most:

| Module | Tests | Process time [s] |
|---|---|---|
| `test_pipeline.py` | 64 → 72 | 258 → 139 |
| `test_forecast.py` | 40 → 56 | 113 → 51 |
| `test_assembly.py` | 43 → 50 | 102 → 74 |
| `test_cli.py` | 6 → 7 | 34 → 15 |
| `test_jitter.py` | 13 → 13 | 40 → 22 |
| `test_facade.py` | 73 → 98 | 35 → 22 |
| `test_plotting.py` | 24 → 28 | 32 → 22 |
| `test_library.py` | 76 → 90 | 8 → 31 |

Most of `test_library.py`'s increase was one new test that waited out a 20 s timeout on
every run; it now releases the held download when the queued ones are cancelled, and the
module takes 11 s. The slow
tests (`-m "slow and not network"`) pass on the code after the pass: 68 tests, 859 s of
wall-clock time in three processes.

### Measured and not made

These changes were measured during the pass, on the shared desktop under load, and left
out because each changes recorded results, in the last bits or more. Each needs a
decision and a re-run of the records it touches.

| Change | Measured effect | Why it was not made |
|---|---|---|
| Stop L-BFGS when the potential no longer falls | on the quickstart, after step 200 the potential fell by 4.9e-7 nats in 55% of the loop's time, and 39 steps used the line search's cap of 20 evaluations | changes the step counts and printed digits of every fit; in D63 (4) a fit's largest gain in K came after 95% of the potential's fall |
| The barycentric term of the velocity budget in the grid margin only, for stellar components on topocentric data | half-bandwidth 127 to about 111 px on the quickstart, about 25% of the Cholesky cost | changes the block size and so the last bits of every such fit; a decision against D46 and the bandwidth guard |
| One fused sum in the first kernel application of the stationary pre-pass (`assembly`) | evaluation 14 to 23% faster, velocity gradient 2 to 8% faster, LSF-width gradient 14% slower | LSF-width and AR(1) gradients differ by about 1e-13 relative |
| Semi-amplitude sweeps in fixed chunks of the batch size | one compilation per model instead of one per trial count (1 to 2 s each) | trial values differ by up to 5.8e-11 nats; the selected trial was unchanged in the six sweeps compared |
| The sweep's memory estimate counted per component | the present rule under-sizes memory by about 1.3 for two stars and up to 2.7 with telluric and nebular components | changes the batch widths, and so the last bits, of large sweeps |
| `find_period` normal matrices by `matmul` | 10 to 1 ms per chunk, about 40% of `find_period(n_harmonics=2)` | last bits of the periodogram; near-tied peaks may reorder |
| TODCOR's default coarse step from the line width instead of the quadrature excess | at 25,000 px, 3.15 to 1.56 s and 0.95 to 0.66 GB with templates as sharp as the instrument | the Gaia RVS configuration's stride changes from 2 to 3, so D69 to D71 would not reproduce bit for bit |

## Gaia DR4: epoch spectra against the NSS orbits (2026-12-07)

`albireo.gaia_dr4` (D77) reads the RVS epoch spectra of Gaia DR4 and declares a
`Disentangler` from a source's double-lined NSS solution. This section records the first
disentangling of released DR4 spectra: fourteen double-lined sources, fitted with the orbit
declared from their NSS solutions and compared with those solutions and, where one exists,
with an orbit from ground-based spectra.

### Sample and procedure

Thirteen sources are those with a double-lined NSS solution, epoch spectra and double-lined
transit velocities in a census of 36 sources at G_RVS 5.2 to 11.4 drawn from
`all_source_rvs` on 2026-12-07 (`internal/research/2026-12-07-gaia-dr4`). The fourteenth,
TX Her, was added as a second `EclipsingSpectroSB2` solution (HD 62112 is the first) whose
published `g_luminosity_ratio` gives the light fractions. Three of the census sources
(TYC 5194-1205-1, HD 339241 and TYC 7315-979-1, G_RVS 9.6 to 10.4) were missing from the
first run and were added after a review of this section found them.
`scripts/gaia_dr4_nss_check.py --errors` fetches each source and fits the best orbit
(`fit()`, 300 L-BFGS steps at most) of `star.disentangler()` with its defaults: the period
within ten published errors (at least 1e-4 P), each K within ±30%, e within
`[0, min(0.95, max(e + 0.1, e + 5σ_e))]`, the conjunction within 0.05 P of the solution's
or within half the phase distance to the other component's conjunction where that distance
is below 0.1 P (HD 84759 alone of the fourteen; Figure 4), the RVS width 11.60 km/s. The light fractions are
0.5/0.5 where no ratio is published; they scale the recovered line depths and not the
orbit. Two noise models were fitted to each source: `diagonal`, the published `flux_error`
as it is, and `ar1`, the module's default (errors times `ERROR_SCALE` = 0.85, AR(1) with
`NOISE_CORRELATION` = 0.24). The standard errors of K are the Laplace approximation at the
best fit (`fit.laplace_check()`). The same procedure with the conjunction located by the
phase scan (`--t-conj scan`, `ar1` only) is the comparison of the identification below.
`scripts/build_gaia_dr4_figures.py` draws the figures of this section from the records
of the runs with `--errors` and with `--t-conj scan` and from the transit times and NSS
solutions in the Gaia DR4 cache.
The runs took place on the desktop of [The machine](#the-machine); an unrelated process
kept two of its 32 threads busy during most of them, so the wall times are indicative.

Orbits from ground-based spectra were sought for every source in SB9 (VizieR B/sb9), the
large survey catalogues on VizieR and the literature, by Opus agents. Five sources have a
double-lined one: HD 127029 (2003ApJS..147..103G), HD 79968 (1995A&AS..111..255G),
BD-02 873 (2009MNRAS.400..969H), OU Ser (2000AJ....120.1133R) and TX Her
(1970ApJ...162..925P, without errors). HD 15064 has a single-lined orbit
(2023A&A...674A.114B, K1 = 18.327 km/s, e = 0.247). None was found for the other eight.

### Results

The `ar1` fits. K is given as albireo / NSS / ground-based, in km/s, with standard errors.

| Source | Name | Solution | G_RVS | N | P − P_NSS [σ] | K₁ | K₂ | e: albireo / NSS | Wall [s] |
|---|---|---|---|---|---|---|---|---|---|
| 1605384768664712320 | HD 127029 | SB2 | 7.19 | 48 | +1.3 | 79.29 ± 0.14 / 79.19 ± 0.13 / 78.88 ± 0.27 | 80.08 ± 0.16 / 80.18 ± 0.13 / 80.38 ± 0.39 | 0.002 / 0.002 | 11 |
| 4951246446383399040 | HD 15064 | SB2 | 5.33 | 60 | −0.7 | 18.68 ± 0.02 / 18.55 ± 0.31 / 18.33 ± 0.01 (SB1) | 27.46 ± 0.12 / 25.13 ± 0.30 / – | 0.250 / 0.278 | 24 |
| 482177600161972352 | HD 29202 | SB2 | 5.89 | 68 | −1.7 | 24.16 ± 0.12 / 25.91 ± 0.45 / – | 24.03 ± 0.11 / 26.74 ± 0.29 / – | 0.583 / 0.628 | 34 |
| 1067685718250692352 | HD 79968 | AstroSpectroSB2 | 6.83 | 77 | +5.9 | 40.08 ± 0.03 / 39.92 ± 0.33 / 40.27 ± 0.10 | 45.74 ± 0.07 / 45.87 ± 0.38 / 45.34 ± 0.14 | 0.186 / 0.192 | 19 |
| 5257316501780040192 | HD 84759 | SB2 | 6.29 | 56 | +0.0 | 0.80 / 0.62 ± 0.06 / – | 2.88 / 3.31 ± 0.07 / – | 0.942 / 0.991 | 598 (step cap) |
| 3253902412120215936 | BD-02 873 | SB2 | 7.82 | 30 | −0.3 | 73.53 ± 0.28 / 72.83 ± 0.76 / 74.27 ± 0.38 | 80.39 ± 0.44 / 80.30 ± 0.67 / 81.48 ± 0.38 | 0.142 / 0.128 | 9 |
| 1207420658159673728 | OU Ser | SB2 | 7.36 | 40 | +0.6 | 48.59 ± 0.99 / 61.17 ± 2.14 / 40.59 ± 0.59 | 222.02 ± 1.21 / 210.79 ± 1.69 / 234.24 ± 0.69 | 0.006 / 0.017 | 22 |
| 5494269057224531968 | HD 62112 | EclipsingSpectroSB2 | 8.01 | 33 | – | 133.54 ± 0.61 / 134.17 ± 1.85 / – | 140.24 ± 0.81 / 142.08 ± 3.34 / – | 0 (held) | 8 |
| 1117299909143656576 | BD+68 545A | SB2ScanAngleK1 | 8.44 | 16 | −0.0 | 27.72 ± 0.23 / 39.27 ± 2.01 / – | 54.44 ± 0.41 / 42.22 ± 2.23 / – | 0.304 / 0.341 | 128 (step cap) |
| 391458613740030848 | TYC 3257-628-1 | SB2 | 9.76 | 39 | −4.8 | 39.04 ± 1.04 / 38.31 ± 2.11 / – | 42.72 ± 0.85 / 39.67 ± 1.63 / – | 0.297 / 0.385 | 9 |
| 2686182772959092736 | TYC 5194-1205-1 | SB2 | 9.58 | 53 | +0.1 | 52.53 ± 0.65 / 52.80 ± 0.81 / – | 53.30 ± 0.67 / 53.58 ± 0.80 / – | 0.268 / 0.263 | 10 |
| 2027428321280783232 | HD 339241 | SB2 | 10.13 | 41 | −0.4 | 82.17 ± 0.78 / 83.36 ± 0.55 / – | 84.02 ± 0.89 / 83.92 ± 0.54 / – | 0.001 / 0.012 | 202 (step cap) |
| 6205411119117905024 | TYC 7315-979-1 | SB2 | 10.43 | 43 | −0.1 | 99.82 ± 0.86 / 99.50 ± 1.53 / – | 105.71 ± 1.27 / 105.41 ± 1.47 / – | 0.005 / 0.011 | 163 (step cap) |
| 1348044175263408384 | TX Her | EclipsingSpectroSB2 | 7.68 | 46 | – | 115.48 ± 0.24 / 116.19 ± 0.30 / 114.60 | 129.66 ± 0.31 / 129.74 ± 0.59 / 127.80 | 0 (held) | 13 |

N is the number of transits kept: the duplicates are left out (three of the 59 transits of
HD 84759), and so are the contaminated ones (none here). The two eclipsing solutions publish
no period error and are circular. The Laplace errors of HD 84759 are not given:
`fit.laplace_check()` finds the approximation invalid at its fit, which stopped at the
step cap (its σ_K₂ is 558 km/s). The check also fails at the fits of HD 339241 and
TYC 7315-979-1, which stopped at the step cap, so their errors are indicative; the fit of
BD+68 545A stopped at the step cap and passes it.

**Against the ground-based orbits.** For the three detached sources whose double-lined
ground-based orbit has errors (HD 127029, HD 79968 and BD-02 873; the contact binary OU Ser
is treated below), albireo's K lie 0.19 to 1.09 km/s from it (−1.9 to +2.5 combined
standard errors), and the NSS values 0.20 to 1.44 km/s (−1.7 to +1.3). The orbit of TX Her
from 1970 has no errors; albireo's K lie 0.88 and 1.86 km/s from it, the NSS values 1.59
and 1.94. Of the eight K of these four orbits, albireo's is the closer in six; the NSS
values are the closer for both of HD 127029, by 0.1 km/s. The eccentricities of HD 79968
and HD 15064 are closer to the ground-based ones than the NSS values are (0.186 and 0.250
against 0.187 and 0.247; NSS 0.192 and 0.278); that of BD-02 873 is not (0.142 against
0.132; NSS 0.128).

[![Figure 1](reports/gaia-dr4/figures/fig04-ground-light.png#gh-light-mode-only)](reports/gaia-dr4/figures/fig04-ground-light.png)
[![Figure 1](reports/gaia-dr4/figures/fig04-ground-dark.png#gh-dark-mode-only)](reports/gaia-dr4/figures/fig04-ground-dark.png)

*Figure 1.* The semi-amplitudes of the four sources other than OU Ser with a double-lined
ground-based orbit, and K₁ of the single-lined orbit of HD 15064, as differences from the
ground-based values: albireo (`ar1`; blue) and the NSS solution (orange), each with its
standard error. The grey bands are the ground-based standard errors; the orbit of TX Her has
none, and the band of K₁ of HD 15064 (±0.012 km/s) is narrower than the line at zero. The
albireo errors of K₁ of HD 79968 (0.03 km/s) and HD 15064 (0.02 km/s) are smaller than the
markers. OU Ser, whose K lie 8.0 and 12.2 km/s (albireo) and 20.6 and 23.4 km/s (NSS) from
its ground-based orbit, is left out.

**Against the NSS solutions.** On the seven sources whose lines separate and whose fits
converged, other than the contact binary (HD 127029, HD 79968, BD-02 873, HD 62112,
TYC 3257-628-1, TYC 5194-1205-1, TX Her), K differs from the NSS value by 0.08 to 0.73 km/s
and by 1.8 and 3.0 km/s for K₂ of HD 62112 and TYC 3257-628-1, within 1.9 combined
standard errors throughout (1.84 for K₁ of TX Her; the NSS errors of those two K are 3.3 and 1.6 km/s). The two
fits that stopped at the step cap with e near 0, HD 339241 and TYC 7315-979-1, differ by
0.1 to 1.2 km/s (at most 1.3 combined errors).

[![Figure 2](reports/gaia-dr4/figures/fig03-nss-light.png#gh-light-mode-only)](reports/gaia-dr4/figures/fig03-nss-light.png)
[![Figure 2](reports/gaia-dr4/figures/fig03-nss-dark.png#gh-dark-mode-only)](reports/gaia-dr4/figures/fig03-nss-dark.png)

*Figure 2.* The differences between albireo's semi-amplitudes (`ar1`) and the NSS values, as
a function of the largest separation of the two stars' lines at the observed transits,
computed from the NSS orbit, in resolution elements (c/R = 26.1 km/s). (a) The differences
in combined standard errors, with dotted lines at ±2. (b) Their absolute values in km/s, on
a logarithmic scale. The primary is blue and the secondary orange; open markers are fits
that stopped at the step cap. The shaded region, below 3 c/R, holds the four sources whose
lines are at most 2.1 c/R apart at the observed transits: HD 15064, HD 29202, BD+68 545A and
HD 84759. The Laplace approximation is invalid at the fits of HD 84759 (σ_K₂ = 558 km/s),
which is left out of (a), and of HD 339241 and TYC 7315-979-1, whose differences in standard
errors are indicative.

**Formal errors.** albireo's standard errors of K are close to the NSS errors for HD 127029
(0.14 and 0.16 km/s against 0.13 and 0.13) and smaller on every other source whose fit
converged, by factors of 1.2 to 16 (HD 79968: 0.03 and 0.07 km/s against 0.33 and 0.38).
At that level they do not cover the differences from the ground-based orbits: the pulls of
HD 79968 are −1.8 and +2.5. The model has no term for the field-of-view offset of 0.2 to
0.4 km/s that a single Gaussian line-spread function leaves (D77), nor for template
mismatch in the ground-based orbits, and a floor of a few tenths of a km/s should be added
to the formal error of a bright source.

**Where the two disagree.** HD 15064 and HD 29202 have K1 + K2 of 46 and 48 km/s (NSS 44
and 53), at most about twice the RVS resolution element (c/R = 26.1 km/s). On the NSS orbits their
lines are at most 55 and 44 km/s apart at the observed transits (2.1 and 1.7 resolution
elements), and less than one element apart at 40 and 69 per cent of them; the periastron of
HD 29202, where they would separate by 86 km/s, was not observed. albireo's K₂ of HD 15064
is 2.3 km/s above the NSS value (7 combined standard errors) while its K₁ agrees to
0.13 km/s, and both K of HD 29202 are 1.7 and 2.7 km/s below it (3.8 and 8.8), with e lower
by 0.046 (10 NSS errors). Gaia's own double-lined velocities of these two sources scatter by
0.85 to 1.9 km/s about the NSS orbit against formal errors of 0.14 to 0.20 km/s, and an
orbit fitted to them with `rv_orbit()` gives K 18.76 / 25.40 and 26.87 / 28.07 km/s.
Neither source has a ground-based double-lined orbit to decide between the two. albireo's
K₁ and e of HD 15064 are 0.36 km/s and 0.003 from its single-lined ground-based orbit, the
NSS values 0.22 km/s and 0.031. The residual z-score RMS of these two fits is 1.27 and 1.10,
above the 0.98 to 1.02 of the well-separated sources, so the model does not describe the
blended spectra to the noise.

**OU Ser** is a contact binary (P = 0.297 d). Its ground-based orbit, from broadening
functions, has q = 0.173; albireo gives K 48.6 and 222.0 km/s (q = 0.219) and NSS 61.2 and
210.8 (q = 0.290). Two fixed spectra shifted in velocity do not describe a contact binary,
whose components are tidally distorted and whose light fractions vary with phase, and
neither result is a measurement of its orbit.

**Three solutions the spectra do not reproduce.** HD 84759 has a published e = 0.991 and K
of 0.6 and 3.3 km/s, so its lines are never more than 6.2 km/s apart at the observed
transits, a quarter of a resolution element. The declared range is capped at 0.95, the
largest eccentricity the `Disentangler` accepts; the fit stopped at the step cap at
e = 0.942, and a warning now says that the range cannot contain the published value.
BD+68 545A (16 transits, an `SB2ScanAngleK1` solution) stopped at the step cap with K of
27.7 and 54.4 km/s against 39.3 and 42.2, and its conjunction at 0.049 P from the published
one, the edge of the declared window: the spectra prefer a conjunction the published
solution excludes. TYC 3257-628-1 (G_RVS 9.76) gives K 0.73 and
3.0 km/s from the NSS values, but a period 4.8 published errors shorter and e = 0.297 against
0.385 ± 0.048.

**Near-circular orbits.** HD 339241 and TYC 7315-979-1 have published e = 0.012 ± 0.007 and
0.011 ± 0.014, and their fits stopped at the step cap at e = 0.001 and 0.005, near the
boundary of the range, where ω is undefined. Their K do not depend on where the optimizer
stopped: with the conjunction from the phase scan they are the same to 0.003 km/s (in the
exchanged order for HD 339241, below).

**Periods.** Ten of the twelve fitted periods with a published error lie within 1.8 of its
errors. HD 79968 lies 5.9 errors above (30.50327 d against 30.50163 ± 0.00028; the
ground-based period, 30.5025 d, lies between them) and TYC 3257-628-1 4.8 errors below.

### The noise model

| Source | z RMS diag / AR(1) | σ_K₁ diag / AR(1) | σ_K₂ diag / AR(1) | K₁ diag − AR(1) | K₂ diag − AR(1) |
|---|---|---|---|---|---|
| HD 127029 | 0.86 / 1.00 | 0.145 / 0.144 | 0.159 / 0.158 | +0.01 | −0.01 |
| HD 15064 | 1.15 / 1.27 | 0.022 / 0.019 | 0.130 / 0.115 | +0.02 | +0.26 |
| HD 29202 | 0.96 / 1.10 | 0.131 / 0.117 | 0.126 / 0.112 | +0.10 | +0.11 |
| HD 79968 | 0.88 / 1.02 | 0.037 / 0.034 | 0.077 / 0.071 | −0.00 | +0.02 |
| HD 84759 | 1.15 / 1.28 | – | – | −0.00 | −0.00 |
| BD-02 873 | 0.85 / 0.99 | 0.273 / 0.277 | 0.431 / 0.439 | −0.19 | −0.28 |
| OU Ser | 0.85 / 1.00 | 0.922 / 0.992 | 1.123 / 1.207 | +0.02 | −0.05 |
| HD 62112 | 0.83 / 0.98 | 0.565 / 0.608 | 0.753 / 0.811 | +0.00 | +0.01 |
| BD+68 545A | 1.01 / 1.14 | 0.224 / 0.233 | 0.412 / 0.408 | −0.00 | +0.04 |
| TYC 3257-628-1 | 0.85 / 1.01 | 0.999 / 1.037 | 0.845 / 0.854 | +0.08 | +0.02 |
| TYC 5194-1205-1 | 0.85 / 1.01 | 0.666 / 0.651 | 0.669 / 0.665 | −0.16 | +0.23 |
| HD 339241 | 0.86 / 1.02 | 0.740 / 0.775 | 0.847 / 0.888 | +0.03 | +0.05 |
| TYC 7315-979-1 | 0.86 / 1.02 | 0.813 / 0.859 | 1.183 / 1.270 | +0.03 | +0.03 |
| TX Her | 0.87 / 1.01 | 0.225 / 0.238 | 0.292 / 0.310 | +0.02 | −0.05 |

The diagonal model keeps the published errors (`disentangler(noise_correlation=None)`), and
its residual z-score RMS is 0.83 to 0.88 where the model describes the spectra, as the
measured variance ratio of 0.726 predicts (0.85). The AR(1) model with the scaled errors
gives 0.98 to 1.02 on the same sources. Where both Laplace approximations are valid, the
standard errors of K from the two models differ by 0.3 to 13 per cent (the check fails at
both fits of HD 84759, HD 339241 and TYC 7315-979-1, and at the diagonal fit of
BD+68 545A; the standard errors of HD 84759 are not given). Where
both fits converged, K differs by at most 0.11 km/s, except K₂ of HD 15064 (0.26 km/s, 2.2
of its errors) and TYC 5194-1205-1 (0.16 and 0.23 km/s, a quarter and a third of its
errors); the
diagonal fits of BD-02 873 and OU Ser stopped at the step cap. This is the result the noise
analysis predicted (D77): with the published errors the diagonal model's overstated
variance offsets the correlation it ignores. The diagonal model with the scaled errors,
which the module applied to every model before the review, would give errors 15 per cent
smaller than the diagonal model's with the published errors and 4 to 21 per cent smaller
than the AR(1) model's.

[![Figure 3](reports/gaia-dr4/figures/fig05-noise-light.png#gh-light-mode-only)](reports/gaia-dr4/figures/fig05-noise-light.png)
[![Figure 3](reports/gaia-dr4/figures/fig05-noise-dark.png#gh-dark-mode-only)](reports/gaia-dr4/figures/fig05-noise-dark.png)

*Figure 3.* The two noise models on the fourteen sources, ordered by G_RVS (in brackets).
(a) The residual z-score RMS of the AR(1) model with the scaled errors (circles) and of the
diagonal model with the published errors (squares); open markers are fits that stopped at
the step cap. The dashed lines mark 1 and the 0.85 that the measured variance ratio of 0.726
predicts for the diagonal model. (b) The standard errors of K from the diagonal model
relative to those from the AR(1) model (the primary blue, the secondary orange), where the
Laplace approximation is valid at both fits.

### Which star is which

Exchanging the two components (their spectra, scaled by the light fractions, and their
semi-amplitudes) and moving the conjunction to the other component's fits the spectra
equally well, so the spectra do not identify the stars. The first pipeline run on
HD 127029 located the conjunction by the phase scan and returned K_primary = 80.08 and
K_secondary = 79.29 km/s, the published values in the reverse order. With the conjunction
declared within 0.05 P of the solution's, the pipeline on the code of this section returns
79.29 and 80.08, as does the script.

With `--t-conj scan` on the fourteen sources the fit reached the same solution and
identification as with the declared conjunction on eleven. It returned the exchanged
identification on HD 339241, whose published K are 83.36 and 83.92 km/s (84.02 and 82.17
against 82.17 and 84.02), and a different solution on HD 84759 (a conjunction 0.45 P away)
and on BD+68 545A (K₂ = 33.4 km/s), both of which stop at the step cap in either mode. On
the eleven sources where the two agree the scan took longer on every one, by a factor of 1.1
to 3.8 (15 to 176 s against 8 to 163 s), and seven of its fourteen fits stopped at the step
cap against four. Where the two
semi-amplitudes are close (K₁/K₂ = 0.99 for both HD 127029 and HD 339241), which of the two
equivalent optima a scan reaches depends on its starting point. The declared conjunction
removes that choice, and is the default.

[![Figure 4](reports/gaia-dr4/figures/fig06-identity-light.png#gh-light-mode-only)](reports/gaia-dr4/figures/fig06-identity-light.png)
[![Figure 4](reports/gaia-dr4/figures/fig06-identity-dark.png#gh-dark-mode-only)](reports/gaia-dr4/figures/fig06-identity-dark.png)

*Figure 4.* (a) The phase distance between the conjunctions of the two components against
the eccentricity, for three arguments of periastron (the distance is the same at ω, ω +
180°, −ω and 180° − ω), and the distance at the NSS e and ω of each source (points; HD
84759, at e = 0.991 and 0.002 P, lies beyond the plotted range). The declared window is
±0.05 P where the distance exceeds 0.1 P (dashed) and ± half the distance below it. (b) The
ratio of the smaller to the larger NSS semi-amplitude of each source. The marker gives the
outcome of the fit with the conjunction from the phase scan, compared with the fit with the
declared conjunction: the same solution and identification (circles), the exchanged
identification (diamond) or a different solution (crosses). Above 1/1.3 = 0.77 (dashed) the
exchanged semi-amplitudes lie inside the ±30% ranges; above 0.7/1.3 = 0.54 (dotted) the
ranges overlap.

### Conclusions

- On the nine sources whose lines separate by more than three resolution elements at the
  observed transits, other than the contact binary OU Ser, the semi-amplitudes from the
  disentangled DR4 spectra agree with the NSS values to within 1.9 combined standard errors (0.08 to 0.73 km/s
  where the fit converged, up to 3.0 km/s where the NSS errors are 1.6 to 3.3 km/s, and up
  to 1.2 km/s for the two near-circular fits that stopped at the step cap), and with the
  ground-based orbits of the three of them that have errors to 0.2 to 1.1 km/s (0.9 and
  1.9 km/s for the 1970 orbit of TX Her, which has none). Of the eight K of these four
  ground-based orbits, albireo's are the closer in six and the NSS values in two.
  albireo's formal errors are below the differences from the ground-based orbits at the
  bright end; a floor of a few tenths of a km/s applies.
- Where the lines never separate by more than about two resolution elements at the
  observed transits, the disentangled K and e can differ from the NSS values by several of
  their errors (K₂ of HD 15064, both K and e of HD 29202), the model leaves residuals above
  the noise, and no independent orbit decides between the two.
- Contact binaries, eccentricities above 0.95 and solutions from a few transits are outside
  what this comparison validates; the period and eccentricity of TYC 3257-628-1
  (G_RVS 9.76) were not reproduced.
- The AR(1) model with `ERROR_SCALE` and the diagonal model with the published errors give
  the same K to 0.11 km/s on most sources where both fits converged (0.26 km/s at most)
  and standard errors that differ by 0.3 to 13 per cent; the AR(1) model has the residual z-score RMS of 1.
- The declared conjunction keeps the published identification of the stars and saves time.
  The phase scan returned the exchanged identification on HD 339241 in this run and on
  HD 127029 in an earlier pipeline run.

## Gaia DR4: the faint-companion scan on a single-lined source and controls (2026-12-16)

The K₂ scan (`k2_scan`, `Disentangler.scan()`) and its calibration (`detection_limit`)
were run on Gaia DR4 RVS epoch spectra: on one single-lined source whose mass function
requires a massive companion, and on 23 control sources. The study follows the assessment
of an external proposal for the follow-up of single-lined Gaia binaries with faint
companions (`internal/design.md` D78). `python scripts/gaia_dr4_k2_scan.py run` writes the
records (about 22 minutes), `summary` prints every number below, and `figures` draws
Figure 5. No module of the package changes.

### Source, controls and configuration

Gaia DR4 1826385849976147840 has G_RVS = 11.54, 38 transits with epoch spectra (12 of them
with deblended CCD spectra, none flagged double-lined), an RVS template of 7000 K and
log g 2.0, and `vbroad` = 29.7 km/s. Its AstroSpectroSB1 solution has P = 164.395 ± 0.248 d,
K₁ = 46.77 ± 2.17 km/s and e = 0.015, and a mass function of 1.74 M☉. For a primary of
3.86 M☉ (the mass that nssvet estimates for this source) the companion has at least
5.25 M☉, and K₂ is at most 34.4 km/s. A companion of that mass is a compact object, a close
pair, or a hot star whose RVS spectrum holds few lines other than the broad Paschen lines.

A one-star fit sets the orbit and the smoothness weights of every scan: one star of light
1, the period within ten published errors of the NSS value, K₁ within 0.5 to 1.5 times
it, the conjunction within 0.1 P, and e held at 0 (the published e is below 0.03). It gives
P = 164.237 d (0.64 published errors below the NSS value), K₁ = 46.62 km/s, a residual
z-score RMS of 0.888, and τ = 4.9 × 10³ and η = 6.88. The curvature of the one-star
marginal likelihood over K₁ gives a standard deviation of K₁ of 0.98 km/s, against the
published 2.17.

The scan declares two stars of light 0.9 and 0.1, both with the primary's smoothness
weights, and holds the orbit and K₁ of the one-star fit. The trial K₂ runs from 2 to
120 km/s in steps of 2. The noise model is diagonal with the published flux errors
(`error_scale=1`, `noise_correlation=None`), and the line spread function is the default
RVS width. D(K₂) is twice the logarithm of the ratio of the marginal likelihoods of the
two-star and the one-star models.

The controls are of two kinds:

* **SB1 controls.** Every SB1 solution with a published K₁ of at least 37 km/s (37.1 to
  48.0) and e below 0.1 among the 3000 rows that the archive returned on 2026-12-16 for
  SB1 solutions with G_RVS 11.0 to 12.0 and an RVS template of 6500 to 8000 K, after
  cuts on the mass function (below 0.1 M☉), double-lined transits (none), `vbroad` (15 to
  50 km/s), template log g (up to 3.5), transits (28 to 55) and period (5 to 1000 d).
  Eleven sources, with P = 5.4 to 8.4 d. The query has no ordering, so a repeated query
  can return other rows; the identifiers are fixed in the script. Each is fitted and
  scanned like the reference source.
* **Constant controls.** Twelve sources without an orbital solution, with
  `rv_chisq_pvalue` above 0.5, the twelve closest to the reference source in G_RVS,
  template temperature, `vbroad` and number of transits among the 40 that the script's
  constant-star query returns. Each is
  fitted as a star at rest at the reference's ephemeris and scanned with K₁ = 0 and K₂
  from 2 to 170 km/s. For a star at rest the trial K₂ is the relative semi-amplitude, and
  the window from 48 to 167 km/s covers K₁ + K₂ over the reference's grid.

The companion-free draws resimulate the posterior mean of the one-star fit through the
dataset's own operators (`resimulate`), with three noise models: white noise at the
published errors (the noise that `detection_limit` drew by default at the time), white
noise at 0.85 of them,
and DR4-like noise (0.85 of the published errors and AR(1) with a lag-one coefficient of
0.24, the noise measured in the previous section). One further draw has no noise. The
reference source has 30 draws per noise model and each SB1 control 20.

### The scan of the reference source

| Declaration | D max | K₂ at max [km/s] | D(K₂ = 2) | D(K₂ = 120) |
|---|---|---|---|---|
| as declared | 25.00 | 28 | 21.57 | 8.09 |
| K₁ marginalized, σ = 0.98 km/s (from the spectra) | 25.31 | 28 | 21.83 | 8.46 |
| K₁ marginalized, σ = 2.17 km/s (NSS) | 25.35 | 28 | 21.84 | 8.54 |
| K₁ = 46.77 km/s (NSS) | 25.21 | 28 | 21.77 | 8.33 |
| K₁ + 2 km/s | 28.42 | 26 | 24.73 | 11.79 |
| NSS period and conjunction | 24.76 | 36 | 21.32 | 8.32 |
| conjunction + 2 d | 24.88 | 36 | 21.25 | 9.12 |
| companion τ × 100 (smoother) | 6.91 | 120 | 0.08 | 6.91 |
| companion τ × 0.1 (rougher) | 38.52 | 2 | 38.52 | 1.55 |
| light fractions 0.95 and 0.05 | 11.72 | 52 | 7.59 | 8.25 |
| light fractions 0.7 and 0.3 | 10.23 | 2 | 10.23 | −87.55 |
| 8612-8630 Å masked (interstellar band at 862 nm) | 22.28 | 26 | 19.29 | 7.68 |
| Ca II triplet masked | 35.25 | 28 | 31.66 | 22.75 |
| the 26 transits without deblended CCD spectra | 15.00 | 16 | 14.03 | −0.34 |

The curve is broad. D lies within 1 of its maximum from K₂ = 14 to 48 km/s and is 21.57
at K₂ = 2, 3.4 below the maximum.

Marginalizing K₁, the NSS K₁, the NSS ephemeris and a shift of the conjunction by 2 d
change D by at most 0.35. A K₁ 2 km/s too high raises D by 3.4, the effect recorded in
"Calibrated faint-companion detection". On a grid of K₁ from 6 km/s below to 12 km/s
above the fitted value in steps of 1, each model at its own best K₁, the one-star model
takes the fitted 46.62 km/s and the two-star model 47.62 km/s at K₂ = 35, with D = 25.61.

The companion's curvature weight changes D from 6.91 to 38.52, with the maximum at
either end of the grid, and the light fractions lower it to 11.72 and 10.23. At the
rougher weight the companion spectrum at its maximum (K₂ = 2) has no pixel beyond 3σ of
zero among the 944 from 8462 to 8698 Å. D does not come from the interstellar band or the
Ca II lines: masking the band lowers it by 2.7, and masking the Ca II lines raises it to
35.25. Leaving out the 12 transits with deblended spectra lowers D to 15.00, part of
which is the smaller sample.

A companion moving with the primary instead of against it (negative K₂) gives D = 20.04
at |K₂| = 2. It gives −2.45 at |K₂| = 46, where the companion follows the primary and its
spectrum cannot be told from the primary's, and 17.79 at |K₂| = 120. Near K₂ = 0 the two
tracks describe the same nearly static spectrum and give D of 20 to 22. A high D
therefore does not require a component that moves against the primary.

### Companion-free draws and the detection limit

`detection_limit` injected the companion at K₂ = 34 km/s, with 100 companion-free trials
and 30 trials at each injected light fraction (303 s), drawn with the noise and templates
the scan assumes (on a Gaia DR4 dataset these are no longer the defaults; see the next
section). The threshold at a false-alarm
probability of 1% is D = 11.77; the companion-free peaks lie from −8.40 to 11.77 with a
median of 1.15. No rung reached 95% completeness, so no limit is set.

| ℓ₂ | 0.01 | 0.02 | 0.03 | 0.05 | 0.08 | 0.12 |
|---|---|---|---|---|---|---|
| completeness | 0 | 0 | 0 | 0.033 | 0.200 | 0.867 |
| median peak D | 3.17 | 3.51 | 3.48 | 4.97 | 8.61 | 18.61 |

The data exceed all 100 companion-free peaks. The three noise models give:

| Noise of the draws | peak D median | peak D max | D(K₂ = 2) max | D(30) − D(2) max | draws above 11.77 |
|---|---|---|---|---|---|
| white, published errors | 2.18 | 7.47 | 7.47 | −1.60 | 0 of 30 |
| white, 0.85 × published errors | −4.43 | 1.58 | 1.58 | −4.41 | 0 of 30 |
| DR4-like | 4.91 | 14.66 | 14.52 | 0.53 | 1 of 30 |
| the data | 25.00 | | 21.57 | 3.39 | |

Under white noise 29 of the 30 draws at the published errors and all 30 at 0.85 of them
peak at K₂ = 2, none at 10 km/s or more, and D(30) lies below D(2) in every draw. Under
DR4-like noise 20 of 30 peak at K₂ = 2 and 7 at 10 km/s or more. The data lie outside
every draw of the three models, both in level (D(K₂ = 2) = 21.57 against at most 14.52)
and in the rise from K₂ = 2 to 30 (3.39 against at most 0.53). Without noise the
companion-free draw gives D = −17.52 at K₂ = 2 and −40.52 at 120, so on this source the
injection of the posterior mean does not by itself raise D.

### A static spectrum in both models

`k2_scan(nebular=True)` adds a third free spectrum, at constant velocity and with the
primary's smoothness weights, to both models. D then has a maximum of 4.02 at K₂ = 34 and
is 3.99 at K₂ = 2, 3.97 at 30, 3.43 at 60 and −0.26 at 120. With the static spectrum's
curvature weight a tenth of the primary's, D is at most 6.85, at K₂ = 2. The static
spectrum takes up the part of D that does not depend on K₂. What remains lies from 3.88
to 4.02 between K₂ = 2 and 34 km/s, so the position of its maximum carries no
information.

The companion-free draws do not hold for this configuration. Without noise, the draw from
the fit with the static spectrum gives D = 17.24 at K₂ = 2, 13.67 at 30, 7.25 at 60 and
−3.85 at 120, where the plain configuration gives −17.52 at K₂ = 2. With white noise at
the published errors the median of 8 draws is 10.15 at K₂ = 2. The data, at 3.99, lie
below the median of their own null. The cause of the offset has not been established.
D = 4.0 therefore has no null distribution, and it is neither a detection nor a limit.
The constant controls cannot supply one, because for a star at rest the static spectrum
is the primary's.

### Controls

| Source | P [d] | K₁ fit (NSS) [km/s] | transits | D max | K₂ at max | D(K₂ = 2) | co-moving max | white draws median / max | DR4-like draws median / max |
|---|---|---|---|---|---|---|---|---|---|
| 2275550643532523648 | 5.502 | 50.6 (48.0) | 33 | 153.82 | 82 | 66.76 | 61.34 | −0.87 / 9.35 | 5.17 / 16.43 |
| 2062263181791235456 | 8.059 | 46.2 (48.0) | 41 | 9.78 | 38 | 5.75 | 4.96 | 1.04 / 6.34 | 6.10 / 14.10 |
| 3126119713364141056 | 5.803 | 44.4 (44.6) | 36 | −0.18 | 104 | −1.37 | −0.66 | 4.11 / 7.34 | 5.94 / 16.48 |
| 997183241676053632 | 6.483 | 41.4 (42.5) | 37 | −3.55 | 54 | −4.22 | −3.05 | 1.12 / 12.93 | 6.90 / 16.15 |
| 4484380030988100608 | 7.668 | 40.3 (41.0) | 52 | 37.20 | 74 | 11.40 | 9.69 | 3.54 / 9.18 | 8.95 / 15.94 |
| 3154400045782584192 | 8.404 | 40.9 (40.9) | 41 | 3.36 | 104 | −3.94 | −0.74 | 1.59 / 6.44 | 6.33 / 12.39 |
| 3101382724662243584 | 6.568 | 38.7 (40.1) | 33 | 0.92 | 120 | −2.24 | −0.28 | 0.67 / 5.53 | 5.58 / 17.58 |
| 4049636019671611136 | 6.727 | 34.7 (38.8) | 33 | 7.69 | 120 | 0.73 | 4.62 | 3.59 / 10.30 | 3.87 / 12.77 |
| 4323212139129526016 | 6.846 | 38.1 (38.6) | 42 | −3.18 | 94 | −3.50 | −2.89 | 2.25 / 11.75 | 6.83 / 14.94 |
| 2213468368739513344 | 7.838 | 38.3 (37.6) | 35 | 8.89 | 120 | −0.69 | 0.23 | 2.42 / 8.66 | 5.04 / 11.00 |
| 2060567773534301184 | 5.372 | 36.6 (37.1) | 41 | 2.63 | 112 | −0.71 | −0.99 | 3.01 / 5.96 | 4.57 / 10.12 |

Two SB1 controls exceed every draw by far, with a maximum inside the grid:
2275550643532523648 (D = 153.82 at K₂ = 82 km/s, the co-moving track 61.34) and
4484380030988100608 (37.20 at 74 km/s). Their spectra probably hold a companion's lines.
They were not examined further and are left out of the statements below, which use the
script's rule (a maximum more than 10 above every DR4-like draw).

On the other nine, D lies from −3.55 to 9.78 and D(K₂ = 2) is at most 5.75. Two exceed
all 20 white-noise draws, three lie at or above the 95th percentile of them and three at
or below the 5th. None lies at or above the 95th percentile of the DR4-like draws, and
three lie at or below the 5th. The white-noise draws are therefore narrower than the
spread of D over real SB1 sources, and the DR4-like draws lie above it. Nine controls and
20 draws each do not determine the noise model between the two.

Without noise, D(K₂ = 2) over the eleven SB1 controls lies from −20.74 to 4.33. It is
positive on two, 4049636019671611136 (4.33) and 2060567773534301184 (2.13), so the
injection of the posterior mean can raise D by a few units in the plain configuration
too.

On the constant controls, D(K₂ = 2) lies from −3.22 to −1.83. The maximum of D in the
window from 48 to 167 km/s lies from −4.46 to 13.24 (median −0.77). It falls at the upper
edge of the window on five of the twelve, and the two largest (10.38 and 13.24) rise
toward K₂ = 170.

[![Figure 5](reports/gaia-dr4/figures/fig07-k2-scan-light.png#gh-light-mode-only)](reports/gaia-dr4/figures/fig07-k2-scan-light.png)
[![Figure 5](reports/gaia-dr4/figures/fig07-k2-scan-dark.png#gh-dark-mode-only)](reports/gaia-dr4/figures/fig07-k2-scan-dark.png)

*Figure 5.* D(K₂) against the trial K₂. (a) Gaia DR4 1826385849976147840: the companion
moving against the primary (blue), moving with it (orange, plotted at |K₂|), and moving
against it with a static spectrum in both models (green). The shaded band is the range of
30 companion-free draws with DR4-like noise, and the dotted line the median of 30 with
white noise at the published errors. (b) The nine SB1 controls without a likely companion
(gray), 4484380030988100608 (black) and the source of (a) (blue); 2275550643532523648
(D = 154) is off scale. The dashed line in both panels is the 1% false-alarm threshold of
`detection_limit` on the source of (a), D = 11.77.

### Conclusions

- On Gaia DR4 1826385849976147840, D = 25.0 exceeds every companion-free draw of three
  noise models, the 1% threshold of `detection_limit` (11.77), and every control without
  a likely companion. It does not localize K₂ (within 1 of its maximum from 14 to
  48 km/s), and 21.6 of it is reached at K₂ = 2. With a static spectrum in both models it
  falls to 4.0 and is flat in K₂. The departure of the spectra from the one-star model is
  described by a static spectrum. Whether a moving companion is also present cannot be
  decided, because the companion-free draws are not valid with a static component.
- On DR4 spectra D depends more on the companion's curvature weight (6.9 to 38.5) and the
  light fractions (10.2 to 25.0) than on K₁ within its errors (25.0 to 25.4) or the
  ephemeris (24.8 to 25.0). A search must fix these before it is calibrated, and calibrate
  with the values it uses.
- The error of the ephemeris does not change D on this source, so draws over the
  ephemeris are not needed for it.
- The default noise of `detection_limit` at the time (white, at the published errors) is
  narrower than the spread of D over real SB1 sources, and DR4-like noise lies above it.
  The threshold of 11.77 is exceeded by 1 of 30 DR4-like draws on the reference source.
- Without noise, the resimulation from the posterior mean gives D(K₂ = 2) = +17.2 when
  the models hold a static spectrum, and up to +4.3 on two of eleven SB1 controls without
  one.
- A calibration on DR4 spectra needs: correlated noise at the measured level in the
  companion-free draws; a static spectrum in the companion-free model, with draws that do
  not rest on the posterior mean; controls with moving primaries, since constant stars
  cannot test static light; a report of the interval of K₂ over which D lies near its
  maximum; and the co-moving track as a control.

## Gaia DR4: the faint-companion calibration with trials that depart from the scan (2026-12-16)

`detection_limit` can now draw its trials from a model other than the one the scan
assumes, and it records the trial K₂ at which each trial peaks (`internal/design.md` D79,
`docs/math.md` §6.2). The new options were run on the RVS epoch spectra of the previous
section: on Gaia DR4 1826385849976147840 in seven configurations, and on 30 SB1 sources
whose peak D is compared with companion-free draws of their own, a test of whether a null
distribution has the size it claims. `python scripts/gaia_dr4_k2_calibration.py run`
writes the records (about 3 hours: 75 minutes for the reference source, 147 to 289 s per
control), `summary` prints every number below, and `figures` draws Figure 6.

### Configurations and controls

The scan is declared as in the previous section: light fractions 0.9 and 0.1, both stars
with the primary's smoothness weights from the one-star fit, K₁ = 46.62 km/s and the orbit
of that fit, trial K₂ from 2 to 120 km/s, and the published flux errors with the diagonal
noise model. The static configuration adds a free spectrum at rest to both models, with
the same weights. The configurations differ in how the trials are drawn and, in one, in
the scan:

| Configuration | noise of the draws | injected primary | injected K₁ [km/s] | scan |
|---|---|---|---|---|
| white | white, published errors | posterior mean | 46.62 | K₁ held |
| DR4-like | 0.85 × published errors, AR(1) 0.24 | posterior mean | 46.62 | K₁ held |
| DR4-like, posterior | as DR4-like | posterior draw per trial | 46.62 | K₁ held |
| DR4-like, K₁ drawn | as DR4-like | posterior mean | 46.62 ± 0.98 | K₁ held |
| DR4-like, K₁ drawn and marginalized | as DR4-like | posterior mean | 46.62 ± 0.98 | K₁ marginalized, σ = 0.98 |
| static, DR4-like | as DR4-like | posterior mean | 46.62 | static spectrum in both models |
| static, DR4-like, posterior | as DR4-like | posterior draw per trial | 46.62 | static spectrum in both models |

The DR4-like noise is that measured in the previous section (`gaia_dr4.ERROR_SCALE`,
`gaia_dr4.NOISE_CORRELATION`). 0.98 km/s is the standard deviation of K₁ that the spectra
give; 46.62 ± 0.98 stands for a draw from a normal distribution in every trial, the
companion-free ones included. On the reference source each configuration has 100 companion-free trials and 30
trials at each of ℓ₂ = 2, 5, 8, 12 and 20%, all with the same seed. The injected K₂ is
drawn uniformly from 10 to 34 km/s; for a primary of 3.86 M☉ the mass function allows at
most 34.4 km/s. A trial is localized when it is detected and its peak lies within
11.6 km/s of its injected K₂. This is the default tolerance, here the RVS LSF width, which
exceeds the grid step of 2 km/s.

The SB1 controls are the eleven of the previous section and nineteen more from the same
3000 rows and cuts, with a published K₁ of at least 20 km/s in place of 37: 30 sources
with K₁ from 21.6 to 48.0 km/s (22.3 to 50.6 fitted) and P from 5.22 to 30.17 d. Each is
fitted and scanned like the reference source, in the plain and the static configuration,
and drawn 20 times without a companion in the white, DR4-like, DR4-like posterior and the
two static configurations, with one seed per source shared by its configurations. The
p-value of a control is (1 + the number of draws at or above its peak D)/21. If the draws
have the distribution of D on companion-free data, it takes each of the values 1/21 to
21/21 with probability 1/21. The two controls that the previous section found probably
hold a companion are left out by the same rule (a peak more than 10 above every DR4-like
draw), which leaves 28.

### The reference source

| Configuration | 1% threshold | median companion-free peak | companion-free peaks at K₂ = 2 | detected at ℓ₂ = 12% | detected at 20% | localized at 20% | limit | time [s] |
|---|---|---|---|---|---|---|---|---|
| white | 11.77 | 1.15 | 97 | 20 | 30 | 8 | 18.8% | 292 |
| DR4-like | 17.59 | 4.98 | 79 | 15 | 30 | 9 | 19.2% | 290 |
| DR4-like, posterior | 14.16 | 1.60 | 80 | 18 | 30 | 7 | 19.0% | 281 |
| DR4-like, K₁ drawn | 17.58 | 5.13 | 79 | 16 | 30 | 7 | 19.1% | 289 |
| DR4-like, K₁ drawn and marginalized | 17.70 | 5.06 | 80 | 10 | 28 | 8 | none | 1991 |
| static, DR4-like | 20.59 | 11.34 | 36 | 2 | 4 | 0 | none | 662 |
| static, DR4-like, posterior | 17.09 | 7.82 | 30 | 4 | 11 | 1 | none | 667 |

Counts are of 100 companion-free and 30 injected trials. With 100 trials the 1% threshold
is the largest companion-free peak, and a trial is detected when its peak exceeds it. The
limit is interpolated between the rungs at 12 and 20%. No trial is detected at 2%.

The white configuration draws the companion-free trials of the previous section draw for
draw: its 100 peaks and its threshold of 11.77 are identical to that record. With K₂ drawn
from 10 to 34 km/s instead of fixed at 34, 20 of 30 trials are detected at ℓ₂ = 12%,
against 26 in the previous section.

The data's D = 25.0 lies above all 100 companion-free peaks in the five plain
configurations. DR4-like noise raises the threshold from 11.77 to 17.59 and the median
peak from 1.15 to 4.98. Posterior templates lower them again, to 14.16 and 1.60. Drawing
K₁ with a standard deviation of 0.98 km/s changes the threshold by −0.02 and the median by
+0.15. Marginalizing K₁ in the scan leaves the companion-free peaks almost unchanged
(threshold 17.70, median 5.06) and takes 6.9 times as long. With the same noise draws it
detects 10 trials at ℓ₂ = 12% instead of 16 and 28 at 20% instead of 30, so it sets no
limit.

**Localization.** At ℓ₂ = 20% the plain configurations detect 28 to 30 of 30 trials and
localize 7 to 9 of them. Over all rungs, from half (28 of 56, white draws) to 64% (32 of
50, DR4-like draws) of the detected trials peak more than 11.6 km/s above 34 km/s, the
largest injected K₂. The K₂ at the peak exceeds the injected K₂ by a median of
22.8 to 35.7 km/s, and its 84th percentile lies at 90.3 to 91.9 km/s (Figure 6b). On this
source the position of the peak of D does not measure the K₂ of a detected companion. This
agrees with the flat D(K₂) of the data in the previous section.

**A static spectrum in both models.** Companions with K₂ from 10 to 34 km/s are rarely
detected: at ℓ₂ = 20%, 4 of 30 with the posterior mean and 11 of 30 with posterior draws,
of which 0 and 1 are localized. All 8 detected trials of the first and 15 of the 17 of
the second peak more than 11.6 km/s above 34 km/s. A companion moving at most 34 km/s
about the systemic velocity, about three LSF widths, is largely taken up by the static
spectrum. All 100 companion-free peaks drawn from the posterior mean lie above the data's
D = 4.02, and 92 of the 100 drawn from posterior draws.

### The size of the null on SB1 controls

| Draws | p at the floor (1/21) | p ≤ 0.25 | p ≥ 0.75 | median p | χ² over three bins, P | peak D minus median draw, median |
|---|---|---|---|---|---|---|
| expected under a valid null | 1.3 | 6.7 | 8.0 | 0.52 | | |
| white | 5 | 9 | 11 | 0.57 | 4.1, 0.13 | −0.36 |
| DR4-like | 0 | 6 | 18 | 0.86 | 19.1, 7.1 × 10⁻⁵ | −2.09 |
| DR4-like, posterior | 2 | 10 | 8 | 0.43 | 2.5, 0.29 | +0.86 |
| static, DR4-like | 0 | 0 | 28 | 1.00 | 70.0, 6.3 × 10⁻¹⁶ | −6.08 |
| static, DR4-like, posterior | 0 | 0 | 20 | 0.86 | 26.8, 1.5 × 10⁻⁶ | −2.43 |

Counts are of the 28 controls without a likely companion. The three bins are p ≤ 0.25,
0.25 < p < 0.75 and p ≥ 0.75, with probabilities 5/21, 10/21 and 6/21 under a valid null.

With white draws, 5 of the 28 controls lie above all 20 draws, where 1.3 are expected; the
probability of 5 or more is 0.010. The white null is too narrow in its upper tail, the
part that sets a threshold, although its three bins are not rejected. With DR4-like draws
from the posterior mean, no control lies at the floor and 18 lie at p ≥ 0.75, so that
null is too high and a threshold from it is conservative. With posterior templates as
well, 2 controls lie at the floor (probability of 2 or more 0.39) and the three bins hold
10, 10 and 8. This is the only one of the five configurations that the controls do not
reject. In the static configurations the null lies above the controls, and posterior
templates reduce the median offset from −6.08 to −2.43 without removing it.

The controls at the floor are 2062263181791235456, 2213468368739513344,
2026563070028983424, 2919613356444037376 and 529815311528247552 with white draws, and
2919613356444037376 and 529815311528247552 with DR4-like posterior draws. A faint
companion in a control lowers its p-value in every configuration, so the test cannot
separate false alarms from companions among the controls, and the counts at the floor
are upper limits on the false alarms. Twenty draws per control resolve p-values of 1/21:
the test reaches the level of a 5% threshold, not the 1% of the reference source's
calibration.

[![Figure 6](reports/gaia-dr4/figures/fig08-k2-calibration-light.png#gh-light-mode-only)](reports/gaia-dr4/figures/fig08-k2-calibration-light.png)
[![Figure 6](reports/gaia-dr4/figures/fig08-k2-calibration-dark.png#gh-dark-mode-only)](reports/gaia-dr4/figures/fig08-k2-calibration-dark.png)

*Figure 6.* (a) The fraction of 30 injected trials detected (circles, solid) and detected
and localized (squares, dashed) against the injected light fraction on Gaia DR4
1826385849976147840, with K₂ drawn from 10 to 34 km/s: white draws at the published
errors (gray), DR4-like draws (blue), and DR4-like posterior draws with a static spectrum
in both models (orange). The error bars are 95% Clopper-Pearson intervals of the detected
fraction, and the dotted line marks 95%. (b) The trial K₂ at the peak of D against the
injected K₂ for the detected trials of the DR4-like configuration at ℓ₂ = 12% (gray) and
20% (blue). The shaded band is the localization tolerance, ±11.6 km/s. (c) The cumulative
distribution of the p-values of the 28 SB1 controls without a likely companion, each
among 20 companion-free draws of its own, in four configurations. The dotted diagonal is
the distribution under a valid null.

### Conclusions

- With every option off, the calibration is unchanged: the white companion-free trials of
  the reference source are those of the previous section, draw for draw.
- On Gaia DR4 RVS spectra, white draws at the published errors give a null that is too
  narrow in its upper tail (5 of 28 SB1 controls above all 20 draws, 1.3 expected), and
  DR4-like draws from the posterior mean give one that is too high (18 of 28 at
  p ≥ 0.75, 8.0 expected). DR4-like draws with posterior templates
  (`draw_noise_scale=gaia_dr4.ERROR_SCALE`,
  `draw_noise_correlation=gaia_dr4.NOISE_CORRELATION`, `draw_templates="posterior"`) are
  not rejected by the controls. With them the 1% threshold on the reference source is
  14.16, and D = 25.0 exceeds all 100 companion-free peaks. These are the defaults of
  `detection_limit` on a dataset from `GaiaDR4Source.dataset()` since the change recorded
  in `internal/design.md` D79.
- The posterior mean, injected as the primary, raises the null on these spectra: the
  median companion-free peak of the reference source is higher by 3.4 than with posterior
  draws, and by 3.5 with a static spectrum, and over the controls the median offset of the
  data from their draws changes by 2.96.
- An error of K₁ at the level that the spectra allow (0.98 km/s) does not move the null on
  this source. Marginalizing K₁ takes 6.9 times as long and does not change the threshold.
- Detection is not localization. At 20% of the light the plain configurations detect 28
  to 30 of 30 injected companions and localize 7 to 9, and 50 to 64% of the detected
  trials peak more than one LSF width above any injected K₂. The position of the
  peak of D is not an estimate of K₂ on these spectra.
- A static spectrum in both models takes up most of a companion with K₂ up to 34 km/s: at
  most 11 of 30 are detected at 20% of the light. The static configuration cannot test the
  reference source for such a companion, and its null lies above the controls even with
  posterior templates. The D = 4.0 of the previous section is neither a detection nor a
  limit.

## Gaia DR4: the velocity bias from a blended companion (2026-12-16)

The two previous sections ask whether a second star can be seen in the RVS spectra of Gaia
DR4 1826385849976147840. A companion that is not seen still adds its lines to every epoch,
and an estimator that assumes one star then measures a velocity between the two. This
section measures how far such a companion moves the K₁ of the primary under the
estimators used on this source, as a function of the companion's light, separation,
temperature and rotation. `python scripts/gaia_dr4_blending.py run --jobs 3` writes the
records (about 3 hours), `summary` prints every number below, and `figures` draws
Figure 7. No module of the package changes.

### Simulated spectra

The composite spectra are drawn through the forward model of the source's own 38 transits
(`resimulate`), so that they have the transits' times, masks, published errors and
line-spread function. Each epoch's flux is rebuilt from the model's data term as
y = z + r (R 1); on the real data this reproduces the published fluxes to 5.6 × 10⁻¹⁷,
and no weighted pixel lies outside the model's coverage. The primary moves on the
one-star fit of the reference record of the scan (P = 164.237 d, K₁ = 46.62 km/s, e = 0),
and its spectrum is taken from that fit. The companion contributes the fraction ℓ of the
continuum in the RVS band, and it either moves in antiphase with K₂ = (K₂/K₁) × K₁ or is
at rest. Its spectrum is a BOSZ 2024 spectrum at log g 4.0 and solar metallicity
(`bosz2024-fgk-rvs` to 7000 K, `bosz2024-hot-rvs` above), broadened by rotation and
placed at the systemic velocity that the template velocities give on the real spectra,
22.41 km/s (the NSS orbit has 19.55 km/s). The twin companion is the posterior mean of
the primary's own spectrum, the companion that the calibration of the previous section
injected.

| Axis | companions | held |
|---|---|---|
| separation | K₂/K₁ = 0 (at rest), 0.35, 0.7, 1.0, 1.5, 3.0 | 9000 K, v sin i = 100 km/s |
| temperature | 4500, 5500, 6500, 7000, 8000, 9000, 10,000 K | K₂/K₁ = 0.7, v sin i = 100 km/s |
| rotation | v sin i = 10, 30, 100, 200 km/s, at 9000 K and at 5500 K | K₂/K₁ = 0.7 |
| offset | at rest, −30, 0 and +30 km/s from the systemic velocity | 9000 K, v sin i = 100 km/s |
| twin | K₂/K₁ = 0 and 0.5 | the primary's spectrum |

The 22 distinct companions lie inside the two BOSZ boxes (4000 to 10,000 K). The
baseline, 9000 K, v sin i = 100 km/s and K₂/K₁ = 0.7, is the companion of the projection
test in the external proposal that D78 assessed. The default RVS line-spread function has
σ = 11.6 km/s, so that even without rotation the lines of the two stars are not separated
where |v₁ − v₂| is below about twice that, 23.2 km/s. The primary's lines are broadened
further, to the `vbroad` of 29.7 km/s.

### Estimators

| Estimator | what is fitted | applied |
|---|---|---|
| template velocities | the velocity of each epoch by one-template TODCOR, then a Keplerian: P, T, e, ω, K₁, γ | both layers |
| one-star disentangling | the type-II maximum-likelihood fit of the reference record: P, conjunction, K₁, smoothness weights τ and η, e held at 0 | draws |
| profile | the K₁ of largest marginal likelihood of the one-star model at the smoothness weights of the real-data fit, ephemeris held at the truth | both layers |
| static | the profile of a model with a free spectrum at rest added (`k2_scan(nebular=True)`) | both layers, 10 companions in the draws |
| two-star | the scan's two-star model (light 0.9 and 0.1, both stars at the primary's weights): K₂ on the scan's grid of 2 to 120 km/s and K₁ by profile, alternated twice from the one-star K₁ | both layers, 10 companions in the draws |

The template is the BOSZ spectrum at 7000 K, log g 3.0 (the lowest log g of the box; the
RVS template of this source is 7000 K and log g 2.0) and solar metallicity, broadened to
the source's `vbroad` of 29.7 km/s, with an additive quadratic nuisance. On the real
spectra it gives K₁ = 45.75 ± 1.50 km/s, γ = 22.41 ± 0.92 km/s and e = 0.057 ± 0.032,
with residuals of 3.95 km/s RMS at all 38 epochs. The one-star disentangling of the scan's
record gives 46.62 km/s, and the NSS orbit 46.77 ± 2.17 km/s. On the real spectra the
profile gives 46.65 km/s, the static model 48.45 km/s, and the two-star model 47.52 km/s
at K₂ = 28 km/s, where the scan of the earlier section peaks.

The disentangling and the template velocities are the estimators of an orbit. The profile
shares the scan's conditioning on the smoothness weights, and it is the estimator to which
the static and two-star alternatives compare. Where its likelihood has more than one local
maximum within 2 nats, every maximum is recorded.

### Two layers and the paired draws

The **noise-free** layer draws each companion at ℓ = 1, 2, 5, 10, 15, 20 and 30% with the
noise at 10⁻⁴ of the published errors and the posterior-mean primary. Every estimator
except the disentangling is applied: without noise the smoothness weights that it fits are
not those of real data. Each template velocity is kept, and the template errors are those
of `ivar`, since the profiled ones would weight the epochs by their template mismatch.

The **draws** layer has 12 draws of DR4-like noise (0.85 of the published errors and
AR(1) with a lag-one coefficient of 0.24, the noise measured in an earlier section) and of
the primary's spectrum from the posterior of the one-star fit. The posterior draw follows
the calibration of the previous section, where only DR4-like noise with posterior templates
gave a null of the right size. Each draw is analysed without a companion and with each
companion at ℓ = 5, 10 and 20%, with the same noise and the same primary, so that the
shift of K₁ is a difference of two analyses of the same data less the companion. The
spread of K₁ between draws, 0.60 km/s for the disentangling, then cancels in the shift,
whose standard error at ℓ = 5% is 0.03 to 0.05 km/s for the disentangling and 0.04 to
0.10 km/s for the template velocities. Every shift below is the mean over the 12 draws,
with its standard error.

### Without a companion

| Estimator | noise-free | draws: mean | sd | range |
|---|---|---|---|---|
| one-star disentangling | not applied | −0.195 | 0.603 | −1.16 to +0.79 |
| template velocities | −0.040 | +0.058 | 2.314 | −4.09 to +3.58 |
| profile | −0.036 | −0.164 | 0.644 | −1.34 to +0.81 |
| static | −1.391 | −1.372 | 1.215 | −3.27 to +0.45 |
| two-star | −0.237 | +0.032 | 0.704 | −1.06 to +1.13 |

The table gives K₁ minus the injected 46.62 km/s, in km/s. Without a companion the
estimators recover K₁ within their spread, except the static model, which lies 1.4 km/s
low on spectra that have no static component. The template velocities scatter 3.8 times
as much as the disentangling, and their median formal error, 2.42 km/s, agrees with
their scatter. On the draws the disentangling fits a smoothness weight τ of median 7339
(6153 to 9117), against 4903 on the real spectra, so that by this measure the simulated
spectra are smoother than the real ones. None of the 804 disentangling fits failed; the
median took 7.3 s, and 29% took more than 20 s. The template velocities kept at least
94.7% of the epochs in every analysis. Without a companion the two-star model places K₂ at
2 to 4 km/s in 9 of the 12 draws, and at 68, 114 and 120 km/s in the other three.

### The shift of K₁

Every companion lowers K₁. The mean shift is negative in all 198 combinations of
companion, light fraction and estimator (the smallest in size is −0.26 km/s), whether the
companion moves in antiphase or is at rest at the systemic velocity or 30 km/s from it.

| Companion: T_eff, v sin i, K₂/K₁ | ℓ = 5%, disentangling | template | ℓ = 10%, disentangling | template | ℓ = 20%, disentangling | template |
|---|---|---|---|---|---|---|
| the primary's spectrum, K₂/K₁ = 0.5 | −1.61 ± 0.04 | −1.35 ± 0.07 | −3.55 ± 0.09 | −2.92 ± 0.15 | −9.65 ± 0.17 | −6.89 ± 0.34 |
| the primary's spectrum, at rest | −1.57 ± 0.04 | −1.46 ± 0.07 | −3.30 ± 0.07 | −3.01 ± 0.11 | −7.58 ± 0.12 | −6.71 ± 0.24 |
| 5500 K, 10 km/s, 0.7 | −1.61 ± 0.05 | −1.83 ± 0.10 | −3.51 ± 0.09 | −3.90 ± 0.18 | −10.19 ± 0.29 | −10.01 ± 0.65 |
| 4500 K, 100 km/s, 0.7 | −1.28 ± 0.04 | −1.39 ± 0.06 | −2.82 ± 0.07 | −2.90 ± 0.11 | −7.44 ± 0.20 | −6.67 ± 0.37 |
| 7000 K, 100 km/s, 0.7 | −0.94 ± 0.04 | −1.06 ± 0.05 | −2.15 ± 0.05 | −2.16 ± 0.10 | −5.07 ± 0.16 | −4.88 ± 0.21 |
| 9000 K, 100 km/s, 0.7 (baseline) | −0.53 ± 0.03 | −0.54 ± 0.04 | −1.17 ± 0.05 | −1.07 ± 0.09 | −2.85 ± 0.10 | −2.46 ± 0.19 |
| 9000 K, 100 km/s, at rest | −0.35 ± 0.03 | −0.38 ± 0.04 | −0.78 ± 0.04 | −0.72 ± 0.08 | −1.97 ± 0.07 | −1.43 ± 0.20 |
| 9000 K, 100 km/s, 3.0 | −0.71 ± 0.03 | −0.50 ± 0.05 | −1.60 ± 0.05 | −1.03 ± 0.09 | −3.77 ± 0.14 | −2.21 ± 0.21 |
| 10,000 K, 100 km/s, 0.7 | −0.41 ± 0.03 | −0.41 ± 0.05 | −0.92 ± 0.05 | −0.78 ± 0.09 | −2.34 ± 0.08 | −1.59 ± 0.21 |
| 9000 K, 200 km/s, 0.7 | −0.33 ± 0.03 | −0.28 ± 0.05 | −0.75 ± 0.04 | −0.53 ± 0.09 | −1.93 ± 0.07 | −0.96 ± 0.21 |
| 5500 K, 200 km/s, 0.7 | −0.62 ± 0.03 | −0.51 ± 0.04 | −1.43 ± 0.05 | −1.12 ± 0.10 | −3.36 ± 0.10 | −2.38 ± 0.18 |

The table gives the shift of K₁ in km/s, the mean and its standard error over the 12
paired draws, for 11 of the 22 companions; `summary` prints all of them, with the
profile. Over the 22 companions the disentangling shift ranges from −0.31 to −1.61 km/s
at ℓ = 5% (median −0.63), from −0.70 to −3.55 km/s at 10% (median −1.43), and from −1.79
to −10.19 km/s at 20% (median −3.41). The template shift has medians of −0.60, −1.28 and
−2.84 km/s.

The size of the shift follows the strength and the width of the companion's lines in the
RVS band more than its velocity (Figure 7). At ℓ = 10% and v sin i = 100 km/s the
disentangling shift is −2.82 km/s for the 4500 K companion and −0.92 km/s for the
10,000 K companion. The 5500 K companion shifts K₁ by −3.51 km/s at v sin i = 10 km/s and
by −1.43 km/s at 200 km/s. A companion with the primary's own spectrum shifts K₁ as much
as the sharp-lined 5500 K companion, both at rest (−3.30 km/s) and in antiphase
(−3.55 km/s). The velocity of the companion matters less: the 9000 K companion moves K₁ by
−0.78 km/s at rest and by −1.60 km/s at K₂/K₁ = 3.

The two estimators carry nearly the same bias. The template velocities shift less for
broad-lined companions far from the primary (K₂/K₁ = 3 at ℓ = 10%: −1.03 against
−1.60 km/s; 9000 K at 200 km/s: −0.53 against −0.75 km/s) and more for the sharp-lined
5500 K companion (−3.90 against −3.51 km/s). Since the template velocities scatter 3.8
times as much without a companion, the disentangling has the smaller error at equal bias.

The template fit also moves γ and e. The systemic velocity shifts by −2.83 km/s for the
5500 K companion at 10 km/s and ℓ = 20%, and by +1.38 km/s for the 9000 K companion at
rest 30 km/s above the systemic velocity. Its sign changes with the companion: at
K₂/K₁ = 0.7 it is positive for the 8000 to 10,000 K companions at 100 km/s, and negative
for the cooler ones and for the 9000 K companion at 10 and 30 km/s. The eccentricity of the circular
orbit rises by +0.003 to +0.063.

### Proportion to the light

The shift is not proportional to ℓ. Per unit light, the disentangling shift at ℓ = 20% is
1.39 times that at 5% (median over the 22 companions; 1.21 to 1.58), and the template
shift 1.16 times (0.85 to 1.38). Per unit of the companion's light relative to the
primary's, ℓ/(1 − ℓ), the template shift is constant (median ratio 0.98; 0.72 to 1.16)
and the disentangling shift still grows (1.17; 1.02 to 1.33).

The excess of the disentangling comes with the smoothness weights that it fits. The
profile at fixed weights shifts less: the ratio of the disentangling shift to the
profile shift has medians of 1.15, 1.19 and 1.22 at ℓ = 5, 10 and 20%. With the companion
the fitted τ rises by a median of 1375, 3267 and 9813 from 7339, so that the fit takes the
composite for a smoother primary, and η changes by a median of +0.028, 0.000 and −0.286
from 6.01.

### Noise-free spectra and the draws

The noise-free layer predicts the mean of the draws. At ℓ = 10% the mean shift over the
draws is a median 1.04 times the noise-free shift for the template velocities (0.95 to
1.16 over the 22 companions) and 1.05 times for the profile (0.79 to 1.16). The
disentangling shift of the draws is 1.29 times the noise-free profile shift (0.82 to
1.33), the factor of the fitted weights above. The bias is a property of the expected
spectra and not of the noise, and the noise-free layer maps it at light fractions that
the draws do not cover:

| Companion | ℓ = 1% | 2% | 5% | 10% | 15% | 20% | 30% |
|---|---|---|---|---|---|---|---|
| 9000 K, 100 km/s, 0.7 | −7.5 | −9.2 | −10.6 | −9.7 | −12.8 | −12.5 | −14.7 |
| 5500 K, 10 km/s, 0.7 | −36.8 | −34.4 | −35.9 | −39.2 | −42.6 | −45.8 | −58.6 |
| the primary's spectrum, 0.5 | −26.2 | −26.1 | −26.0 | −28.8 | −30.5 | −34.2 | −40.1 |

The table gives the noise-free shift of the template K₁ per unit light, in km/s.

The profile of the noise-free spectra has two local maxima within 0.5 nat of each other
in 12 of 154 cases, 1.5 to 2.5 km/s apart (median 2.0 km/s). As ℓ grows the larger
maximum passes from one to the other, and the noise-free profile shift per unit light
jumps, for example from −21.8 to −32.5 km/s between ℓ = 10 and 15% for the 4500 K
companion. The draws average over the two: for the same companion their mean profile
shift is −1.13, −2.52 and −5.99 km/s at ℓ = 5, 10 and 20%.

### The pull at each epoch

Figure 7d shows the shift of each epoch's template velocity towards the velocity of the
companion, per unit light, on the noise-free spectra at ℓ = 5%. In bins of |v₁ − v₂| of
0 to 15, 15 to 30, 30 to 45, 45 to 60 and 60 to 80 km/s, with median separations of 5,
16, 39, 54 and 79 km/s, the median pull is:

| Companion | 0 to 15 | 15 to 30 | 30 to 45 | 45 to 60 | 60 to 80 km/s |
|---|---|---|---|---|---|
| 9000 K, 100 km/s, 0.7 | −0.9 | +0.5 | +3.5 | +4.9 | +8.5 |
| 5500 K, 10 km/s, 0.7 | +22.3 | +33.9 | +44.9 | +43.1 | +29.9 |
| the primary's spectrum, 0.5 | +9.3 | +19.3 | +26.5 | +26.3 | +32.7 |

The bins hold 2, 1, 6, 4 and 25 epochs (3, 1, 5, 7 and 22 for the companion with the
primary's spectrum, whose separations are smaller, with medians of 5, 28, 36, 51 and
70 km/s). The pull is not proportional to the separation, and the separation at which it
is largest depends on the companion. For the 5500 K companion at 10 km/s it lies at 30 to
60 km/s. For the 9000 K companion at 100 km/s the pull is close to zero below twice the σ
of the line-spread function and still rising at the largest separation of this orbit. No single factor per
unit light converts a companion's light into a correction of the epoch velocities.

### Two-star and static models

A two-star model does not remove the bias at these light fractions. Over the 10
companions and three light fractions of the alternatives its shift is a median 0.89
times that of the profile (0.71 to 0.97); at ℓ = 10% it is −2.74 ± 0.15 km/s against
−3.31 ± 0.09 km/s for the companion with the primary's spectrum at K₂/K₁ = 0.5, and
−0.84 ± 0.06 against −0.97 ± 0.04 km/s for the baseline. Its K₂ lies within 10 km/s of
the injected one in at most 2 of the 12 draws of any companion. The median K₂ is 2 to
7 km/s, except at ℓ = 20% for the companion with the primary's spectrum (29 km/s,
injected 23 km/s) and for K₂/K₁ = 3 (99 km/s, injected 140 km/s). As in the previous
section, the two-star model does not locate a companion of this light, and without its
K₂ it does not correct K₁.

The static model, with a free spectrum at rest, does not take up a companion at rest.
For the 9000 K companion at the systemic velocity its shift at ℓ = 5% is
−0.77 ± 0.25 km/s, against −0.29 ± 0.01 km/s for the profile, and over the 10 companions
and three light fractions it is a median 2.16 times that of the profile (0.46 to 3.20).
Its K₁ is weakly constrained by these spectra: without a companion it spreads by
1.22 km/s over the draws against 0.64 km/s for the profile, and its noise-free profile has
two maxima within 0.5 nat in 31 of 70 cases. The cause was not established.

### The reference source

The calibration of the previous section detects the companion with the primary's
spectrum, with K₂ from 10 to 34 km/s, in 7% of trials at ℓ₂ = 5%, 13% at 8% and 60% at
12%, with 95% completeness at 19% of the light. That companion at K₂/K₁ = 0.5
(K₂ = 23 km/s) lowers the K₁ of the one-star disentangling as follows:

| ℓ | shift of K₁ (km/s) | in K₁ standard deviations | of K₁ | of the mass function |
|---|---|---|---|---|
| 5% | −1.61 | −1.65 | −3.5% | −10.0% |
| 10% | −3.55 | −3.63 | −7.6% | −21.2% |
| 20% | −9.65 | −9.85 | −20.7% | −50.2% |

The standard deviation is that of K₁ from the spectra, 0.98 km/s, and the mass function
changes as (1 + ΔK₁/K₁)³ at fixed P and e. The baseline 9000 K companion, whose
detection was not calibrated, moves K₁ by −0.53, −1.17 and −2.85 km/s at ℓ = 5, 10 and
20%, and the mass function by −3.4, −7.3 and −17.2%.

Since every companion of the study lowers K₁, a companion that the scan misses makes the
one-star K₁ and mass function of this source too small. Blending of this kind cannot
produce a large mass function from a small one, and a correction for it would raise the
minimum mass of the companion.

[![Figure 7](reports/gaia-dr4/figures/fig09-blending-light.png#gh-light-mode-only)](reports/gaia-dr4/figures/fig09-blending-light.png)
[![Figure 7](reports/gaia-dr4/figures/fig09-blending-dark.png#gh-dark-mode-only)](reports/gaia-dr4/figures/fig09-blending-dark.png)

*Figure 7.* The shift of K₁ of Gaia DR4 1826385849976147840 caused by a companion that
contributes ℓ = 10% of the light, the mean and its standard error over 12 paired draws,
for the one-star disentangling (blue circles) and the template velocities (orange
squares). (a) Against K₂/K₁ for a 9000 K companion at v sin i = 100 km/s; the hollow
markers are the companion with the primary's spectrum. (b) Against the companion's
temperature at K₂/K₁ = 0.7 and v sin i = 100 km/s. (c) Against v sin i at K₂/K₁ = 0.7,
for 9000 K (solid) and 5500 K (dashed). (d) The shift of each epoch's template velocity
towards the companion's velocity per unit light, on the noise-free spectra at ℓ = 5%,
against |v₁ − v₂| at that epoch, for three companions. The dotted line marks twice the σ
of the RVS line-spread function.

### Conclusions

- A companion's light lowers the K₁ of every estimator tested, in all 198 combinations of
  companion, light fraction and estimator, whether the companion moves in antiphase or is
  at rest. A one-star K₁ from blended RVS spectra, and the mass function from it, are
  underestimates.
- The size of the shift is set by the companion's lines more than by its velocity. At
  10% of the light the disentangling K₁ moves by −0.70 to −3.55 km/s (median −1.43 km/s);
  cool, sharp-lined companions and companions with the primary's spectrum move it most,
  hot and rapidly rotating companions least.
- The template velocities and the one-star disentangling carry nearly the same bias, and
  the disentangling has 3.8 times smaller scatter.
- The shift grows faster than ℓ. For the disentangling it is 1.39 times larger per unit
  light at 20% than at 5%, and its fitted smoothness weights add 15 to 22% to the shift at
  fixed weights.
- The noise-free spectra predict the mean shift of the noisy draws to a median of 4 to 5%
  for the template velocities and the profile.
- The pull at each epoch depends on the separation and on the width of the companion's
  lines, so no correction proportional to the light and the separation removes it.
- Neither a two-star model nor a free spectrum at rest removes the bias up to 20% of the
  light. The two-star model does not locate K₂, and the static model's K₁ is less
  constrained than the one-star K₁.
- On the reference source, a companion with the primary's spectrum at 5% of the light,
  which the calibrated scan detects in 7% of trials, lowers K₁ by 1.65 standard deviations
  and the mass function by 10.0%; at 10% the shift is 3.63 standard deviations and the
  mass function falls by 21.2%. If such a companion is present, the one-star K₁ of
  46.62 km/s underestimates the primary's.

### Not covered

- One source, one circular orbit of 164 d with K₁ = 46.6 km/s, and its 38 transits, in
  the RVS band at its one resolving power.
- Companions from 4500 to 10,000 K at log g 4.0 and solar metallicity, taken from the BOSZ
  2024 boxes. Hotter companions, such as a main-sequence B star, lie outside the packaged
  libraries.
- Companions in antiphase or at rest. An inner pair and a third star on its own orbit are
  not simulated.
- The detection of companions other than the one with the primary's spectrum was not
  calibrated, so for them the light below which the scan misses them is not known.
- The disentangling is applied to the draws only, since its smoothness weights on
  noise-free spectra are not those of real data. The noise-free layer stands in for it
  through the profile at fixed weights.
- Twelve draws: the standard errors are those of the tables. The cause of the weak
  constraint on the static model's K₁ was not established.
