# Mathematical foundations

This document defines the albireo forward model, derives the analytically marginalized
likelihood, analyzes its computational structure, and works out the degeneracy theory behind
the API design. Every method implemented in the code traces back to an equation here, and
every equation here is intended to be covered by a test.

**Reading this page.** This is the reference derivation behind the code. The
[method overview](method.md) describes the same method in the terms of a regularized
least-squares fit, with figures and a glossary of the statistical terms, and is the place to
start. The sections that define the method are §1.1 to §1.4a (the forward model and the
noise), §2 (the prior on the spectra), §3.1 to §3.3 (the marginal likelihood and the
conditional spectra), §5 (what the data do not determine), §6 (the companion scan), §7.2 to
§7.6 (inference over the orbit), §9 (stellar labels) and §10 (epoch velocities). §3.4, §4,
§7.1 and §8 record how the computation is organized and tested and are marked as
implementation notes.

---

## 0. Notation and conventions

| Symbol | Meaning |
|---|---|
| $`c`$ | speed of light, $`299\,792.458\ \mathrm{km\,s^{-1}}`$ |
| $`x = \ln\lambda`$ | log-wavelength coordinate |
| $`P`$ | number of pixels of the common model grid |
| $`N_c`$ | number of components (2–3 stars, optionally + 1 telluric) |
| $`J`$ | number of epochs; epoch index $`j`$; component index $`i`$ |
| $`N_j`$ | number of native data pixels at epoch $`j`$; $`N = \sum_j N_j`$ |
| $`s_i \in \mathbb{R}^P`$ | component $`i`$ spectrum on the model grid (continuum-normalized) |
| $`d_i = s_i - \mathbf{1}`$ | *deviation* spectrum (0 in the continuum; lines are negative dips) |
| $`\theta`$ | all nonlinear parameters (orbit, light fractions, LSF, response, noise, prior hypers) |
| $`y_j \in \mathbb{R}^{N_j}`$ | observed flux at epoch $`j`$, on its native wavelength grid |
| $`w_j`$ | inverse variances; $`w = 0`$ encodes a masked pixel |

Conventions:

- **Radial velocity sign:** $`v > 0`$ means the source is receding; observed wavelengths are
  redshifted.
- **Frames:** data may be supplied in the topocentric (observed) or barycentric frame; the model
  handles either (§1.2). Internally all shifts compose additively in $`x`$.
- All flux vectors are continuum-normalized. The linear model is formulated in deviation space
  $`d_i`$, so that the absence of signal is exactly the zero vector and edge padding of shift
  operators is zeros, not continuum.

---

## 1. The forward model

### 1.1 Log-wavelength grid and Doppler shift as translation

The model grid is uniform in $`x=\ln\lambda`$:

```math
x_p = x_0 + p\,\Delta,\qquad p = 0,\dots,P-1 ,
```

with $`\Delta = \ln(1 + \delta v/c)`$ for a chosen pixel velocity width $`\delta v`$ (default: half
the finest instrument pixel).

A Doppler shift with radial velocity $`v`$ maps emitted to observed wavelength as
$`\lambda_{\rm obs} = \lambda_{\rm em}(1+z)`$, i.e. a translation in $`x`$ by

```math
\xi(v) \;=\; \ln(1+z) \;=\;
\begin{cases}
\mathrm{artanh}(v/c) & \text{relativistic (default)},\\[2pt]
\ln(1 + v/c) & \text{classical}.
\end{cases}
```

The relativistic form follows from $`1+z = \sqrt{(1+\beta)/(1-\beta)}`$ for purely radial motion,
whose logarithm is $`\mathrm{artanh}\,\beta`$. It is the default for two reasons.
(i) At $`|v| \sim 600\ \mathrm{km\,s^{-1}}`$ the classical form is wrong by
$`\sim 0.6\ \mathrm{km\,s^{-1}}`$, far above the RV error budget. (ii)
$`\mathrm{artanh}`$ is exactly antisymmetric, so shifts compose and invert exactly:
$`\xi(-v) = -\xi(v)`$, and a barycentric correction is exact additive composition in $`x`$
(velocity composition is not additive, log-shifts are).

**The shift operator.** For a shift of $`\delta = \xi(v)/\Delta`$ pixels, the observed deviation
spectrum is $`d(x - \xi)`$, discretized by sparse linear interpolation:

```math
\left[\mathbf{T}(\delta)\, d\right]_p \;=\; (1-f)\, d_{i_p} + f\, d_{i_p+1},
\qquad i_p = \lfloor p - \delta \rfloor,\quad f = (p-\delta) - i_p ,
```

with zero fill outside $`[0, P-1]`$ (correct because $`d\to 0`$ in the continuum). Each row has
exactly two nonzeros; $`\mathbf{T}`$ is a banded linear operator, and its adjoint is the
corresponding scatter-add. $`\mathbf{T}(\delta)d`$ is differentiable in $`\delta`$:

```math
\frac{\partial\,[\mathbf{T}(\delta)d]_p}{\partial \delta} = -\left(d_{i_p+1} - d_{i_p}\right),
```

which is piecewise constant in $`\delta`$ with kinks at integer crossings. The gradient used by
HMC is a sum of $`\mathcal{O}(P)`$ such terms whose breakpoints are all distinct, so the total
log-density gradient is effectively smooth at realistic $`P`$. A cubic (4-tap) interpolant with
$`C^1`$ gradients is a planned option if this limits sampler performance.

**Resampling operators.** Data are never interpolated onto the model grid (that would
correlate their noise and invalidate the diagonal noise model). Instead the model is projected
onto each epoch's native grid by a static sparse operator $`\mathbf{R}_j`$. It has two forms:

- *Point interpolation* $`\mathbf{R}^{\rm interp}`$: linear interpolation weights (2 nonzeros/row),
  for quick tests.
- *Pixel-integral rebinning* $`\mathbf{R}^{\rm rebin}`$ (default): instrument pixels integrate flux
  density, so the value in output pixel $`k`$ with edges $`[a_k, b_k]`$ is the bin average

```math
\left[\mathbf{R}\, f\right]_k = \frac{1}{b_k - a_k} \sum_l \left|\,[a_k,b_k] \cap [e_l, e_{l+1}]\,\right|\; f_l ,
```

which conserves integrated flux exactly over fully-covered ranges:
$`\sum_k (b_k - a_k)\,[\mathbf{R}f]_k = \sum_l (e_{l+1}-e_l)\, f_l`$. Both are precomputed sparse
matrices (built once in NumPy, applied as gather/segment-sum in JAX).

### 1.2 Velocities

**Keplerian mode (default).** For component $`i`$ at time $`t_j`$ (BJD), the radial velocity is

```math
v_{ij} = \gamma + K_i\left[\cos(\nu_j + \omega_i) + e\cos\omega_i\right],
\qquad \omega_2 = \omega_1 + \pi ,
```

with true anomaly $`\nu_j`$ from Kepler's equation for mean anomaly
$`M_j = 2\pi (t_j - T_{\rm p})/P_{\rm orb}`$. Both the $`T_{\rm p}`$ (periastron) and the
$`T_0`$ (conjunction) parameterization are supported, and sampling uses
$`(\sqrt{e}\cos\omega, \sqrt{e}\sin\omega)`$, which is well behaved at low eccentricity. For SB3, a
hierarchical outer orbit adds its contribution to the inner pair. The Kepler solver is a
JAX-differentiable Newton iteration with a fixed iteration count (gradients via implicit
differentiation).

**Free-velocity mode (diagnostic).** $`v_{ij}`$ free parameters with optional priors, used to
detect non-Keplerian residuals and to validate the orbit model.

**Frames and tellurics.** Let $`u_j`$ be the barycentric correction velocity at epoch $`j`$
(defined so that $`v^{\rm bary} = v^{\rm topo} \oplus u_j`$). All shifts are composed in log-shift
space, where composition is exact addition:

| | stellar component $`i`$ | telluric component |
|---|---|---|
| data in topocentric frame | $`\xi(v_{ij}) - \xi(u_j)`$ | $`0`$ |
| data barycentric-corrected | $`\xi(v_{ij})`$ | $`+\xi(u_j)`$ |

The telluric spectrum is therefore one more linear component, whose velocity law is the known
topocentric one; no additional machinery is required.

**Telluric linearity approximation.** Telluric transmission is physically multiplicative:
$`(1 + d_\star)\,(1 + d_{\rm tell})`$. albireo models it additively,
$`1 + d_\star + d_{\rm tell}`$, which is first-order accurate with error
$`d_\star d_{\rm tell}`$. That error reaches order $`10^{-2}`$ only where a deep stellar line
overlaps a deep telluric line, and deep tellurics are normally masked. The
approximation keeps the model linear in all component spectra. Exact multiplicative tellurics
(alternating solves) are a v2 candidate; the approximation is testable in the simulator.

### 1.3 LSF, light fractions, response

**LSF.** Per-instrument Gaussian in velocity space with width $`\sigma_v`$: on the uniform
log-$`\lambda`$ grid this is a stationary discrete convolution $`\mathbf{B}_j`$ (Toeplitz, banded,
kernel truncated at $`\pm 4\sigma`$), consistent with a constant-resolving-power spectrograph.
Because $`\mathbf{B}_j`$ is stationary on the same uniform grid, it commutes with $`\mathbf{T}`$
(up to edges); it is applied after shifting, matching the physical picture in which the
instrument acts in the observed frame. The v2 extension point is implemented: a
wavelength-dependent LSF is the banded non-stationary matrix
$`K[m, c] = P[m,\, m - c + r]`$, in which each model pixel applies its own kernel row,
realized from per-anchor kernels by linear interpolation in log-$`\lambda`$
(`operators.convolve_varying`). Per-anchor Gaussian widths are the built-in
parameterization, but the operator accepts arbitrary profile banks, including asymmetric
ones. Two consequences follow. *Identifiability:* the commutation argument applies in both
directions, since a stationary kernel change is absorbed exactly by the free component
spectra (reparameterize $`d \to \mathbf{B}'\mathbf{B}^{-1} d`$). The marginal therefore
identifies only the wavelength variation of the LSF, and only through the epoch-dependent
shifts that sample $`\sigma(\lambda)`$ at different observed wavelengths. Measured at
acceptance-test scale, the absolute width level is prior-dominated: the marginal for the flat
profile exceeded that for an injected ramp by ~3 nats under ML-II-style freedom. Fitted
anchor widths are therefore diagnostics rather than measurements. *Orbit relevance:* by the
same argument a stationary LSF error of any shape cannot bias the orbit. Only wavelength
dependence can, and symmetric width variation only at second order, since a symmetric kernel
moves no centroid. The first-order channel is wavelength-dependent asymmetry, whose
epoch-coupled part enters as an apparent velocity perturbation
$`\propto \lambda\, c'(\lambda)\, v(t)/c`$.

The asymmetry channel is parameterized by a per-anchor Gauss–Hermite $`h_3`$
(`operators.gauss_hermite_kernel_traced`; van der Marel & Franx (1993) truncated at the
first asymmetric term, $`|h_3| \le 0.2`$), which produces a centroid-warp field
$`c(\lambda) \approx \sqrt{3}\, h_3(\lambda)\, \sigma`$. Its identifiability is worse
than that of the width. A free spectrum can represent any static warp: in the closed-loop
test an injected $`h_3`$ ramp of $`\mp 0.12`$ was returned flat by the joint fit (fitted
$`|h_3| \lesssim 0.03`$) with the orbit unbiased. The data-identified remainder is therefore
only the epoch-coupled sampling of the warp's gradient,
$`\Delta c \approx c'(\lambda)\,\lambda\,(v(t) - v_\mathrm{bary}(t))/c`$. At
the HR 6819 configuration, $`|h_3| \sim 0.1`$ varying on the echelle-order scale
(~40 Å) gives $`c' \sim 0.025`$ km/s/Å and shifts of $`\pm 1.3`$ Å, i.e. ~30 m/s of
epoch-coupled apparent-velocity modulation. This is two orders of magnitude below the
~4 km/s of accumulated RV signature that a 0.04 d period offset represents over that
baseline. The instrument-frame per-epoch kernel realization (the pipeline's barycentric
correction makes the true kernel epoch-dependent in the analysis frame, which a shared bank
cannot express) is therefore not implemented: the channel it would add is bounded at the
tens-of-m/s level. Fitted $`h_3`$ profiles are diagnostics; the result of interest is the
orbit's response.

**Light fractions.** $`\ell_{ij} \ge 0`$ with $`\sum_i \ell_{ij} = 1`$ over the stellar components
(continuum-normalized data), telluric fixed at $`\ell = 1`$. Constant per component by default;
a per-epoch (eclipse) mode is also supported (§5.2 gives the reason).

**Nebular emission.** Massive stars are born in H II regions, so their spectra contain
emission lines that belong to neither star. Three properties set the structure. The lines do
not move with either component: they are at rest in the barycentric frame, the reverse of
the telluric convention. Their strength varies from exposure to exposure with seeing, slit
losses and sky subtraction, while their shape does not. Nebular flux is added on top
of the total stellar continuum, so its amplitude does not belong on the light-fraction
simplex. With $`F_\star`$ the (normalized) stellar composite and $`n(\lambda)`$ the nebular
line profile, the observed normalized flux is $`F_\star + a_j n`$, not a convex combination.

All three are expressible within the affine family: the nebular component is one
more column of $`\mathbf{A}`$ with $`\delta_{\mathrm{neb},j} = \xi(v_\mathrm{neb})`$ (minus
$`\xi(v_{\mathrm{bary},j})`$ for topocentric data) and $`\ell_{\mathrm{neb},j} = a_j`$ free. It
is therefore rank-one time variation, a fixed shape with a free per-epoch scale. Tier 3's
variable-disc component generalizes this structure, which is why that generalization stays
inside the linear-Gaussian family.

The component introduces two exact degeneracies, both resolved by convention rather than by
data.

1. **Scale.** Only the products $`a_j d_\mathrm{neb}`$ are observable, so $`(c\,a_j,\,
   d_\mathrm{neb}/c)`$ is the same fit for every $`c > 0`$. The spectral prior breaks it only
   weakly, leaving a nearly flat, unbounded direction that is worse for sampling than an
   unbroken one. albireo fixes the geometric mean, $`\prod_j a_j = 1`$, by centering the
   log-amplitude site (`inference.nebular_amplitudes`). The data then constrain the
   epoch-to-epoch variation, and the level is absorbed into $`d_\mathrm{neb}`$.
2. **Velocity.** The nebular shift is the same at every epoch (barycentric data) or differs
   only by $`\xi(v_\mathrm{bary})`$ (topocentric). A constant shift of a free spectrum is
   the reparameterization $`d \to \mathbf{T}(\delta)d`$, so $`v_\mathrm{neb}`$ is not identified,
   for the same reason $`\gamma`$ is not (§5.3). It is kept as a parameter only because it
   sets the position of the component's lines on the model grid, which matters when the
   prior confines the component to windows (§2): the windows must lie where the
   component's spectrum holds the lines, at the nebula's velocity minus the shift. The
   `Disentangler` shifts the component by the declared velocity and builds the windows at
   rest.

The effect of omitting the component has been measured. The closed-loop test of
`tests/test_nebular.py` uses an SB2 with $`K = (58, 41)`$ km/s whose H$`\beta`$ absorption contains
a static nebular emission line of peak 0.45 varying $`\pm 30`$% per epoch. Disentangling without
a nebular component raises the mean flux in the line core by $`+0.154`$ against a true depth of
$`-0.506`$ (the recovered core reaches $`-0.375`$, 26% shallower) and underestimates the
H$`\beta`$ equivalent width by 11.5%. With the component the same numbers are $`+0.0015`$,
$`-0.508`$, and 0.14%, and the marginal likelihood is higher by $`8.1\times10^4`$ nats.
An 11.5% error in a Balmer equivalent width is a large error in $`\log g`$, and it is
systematic rather than random, so no reported uncertainty covers it.

The orbit is affected more strongly. A static line is a component with $`K = 0`$, so a model
with no such component represents it with whichever star can be made to move least.
Fitting the same data jointly from a cold start without the component returns $`K_2 = 16.8`$
against an injected 41.0 ($`-59`$%) and a period long by 0.171 d. The circular orbit is reported
at $`e = 0.95`$, which is the solver's clipping limit rather than a fit. $`K_1`$ is recovered to
$`-1`$% because 70% of the light constrains it. With the component the fit returns
$`K_2 - 0.29`$%, $`\Delta P = -1.4\times10^{-4}`$ d, $`e = 0.0022`$. Nebular contamination
therefore propagates into the dynamical results (the masses) as well as the atmospheric ones.

**Response.** An optional per-epoch multiplicative Chebyshev polynomial on the native grid,
$`r_j(\lambda) = 1 + \sum_{m=0}^{M} c_{jm}\,T_m(x)`$ with $`x`$ the native wavelength scaled to
$`[-1, 1]`$, absorbs continuum-normalization errors. There is no response unless coefficients
are declared ($`r_j = 1`$). The order is set by the length of the declared coefficient vector,
and the coefficients are then part of $`\theta`$ (§7.5).

### 1.4 The stacked linear model

The linear system is posed in wavelength space, in the manner of Simon & Sturm (1994), rather
than in the Fourier domain, so that each epoch keeps its native grid, its mask and its
per-pixel weights. Collecting §1.1 to §1.3, the model for epoch $`j`$ is

```math
m_j(\theta, d) \;=\; \mathrm{diag}\big(r_j\big)\,
\mathbf{R}_j \Big[\mathbf{1} + \sum_{i=1}^{N_c} \ell_{ij}\, \mathbf{B}_j\, \mathbf{T}(\delta_{ij})\, d_i \Big],
```

and the rest of the document depends on the property that, conditional on $`\theta`$, $`m_j`$ is
affine in the stacked deviation vector
$`d = (d_1^\top,\dots,d_{N_c}^\top)^\top \in \mathbb{R}^{N_c P}`$:

```math
y = a_0(\theta) + \mathbf{A}(\theta)\, d + n, \qquad n \sim \mathcal{N}\big(0, \mathbf{C}_n\big),
\quad \mathbf{C}_n = \mathrm{diag}(w)^{-1},
```

where row-block $`j`$ of $`\mathbf{A}`$ is
$`\big[\ \mathrm{diag}(r_j)\mathbf{R}_j \mathbf{B}_j \mathbf{T}(\delta_{1j})\ \big|\ \cdots\ \big|\
\mathrm{diag}(r_j)\mathbf{R}_j \mathbf{B}_j \mathbf{T}(\delta_{N_c j})\ \big]`$ scaled by
$`\ell_{ij}`$, and $`a_0 = \mathrm{diag}(r_j)\mathbf{R}_j \mathbf{1}`$ collects the continuum.
Masked pixels have $`w=0`$ and drop out of every inner product below. An optional per-epoch
noise-inflation ("jitter") factor $`\alpha_j`$ rescales $`w_j \to w_j/\alpha_j^2`$ and is part of
$`\theta`$ (`forward.with_jitter`, θ site `log_jitter`); §3.2a derives what profiling it
estimates, and why it is not the same as rescaling by the residual scatter.

$`\mathbf{A}`$ is never formed densely: it is a composition of gathers, stationary convolutions,
and segment-sums, each with an exact adjoint (tested against `jax.linear_transpose`).

### 1.4a Correlated noise: the AR(1) chain

A pipeline that resamples spectra onto a common wavelength step correlates adjacent
pixels. The jitter site does not address this mechanism: a rescaled diagonal model
whitened the residual scale while shifting the orbit. The v1 correlated model keeps every
term in closed form: per epoch, the noise covariance of the standardized residual is AR(1)
in native-pixel index,

```math
\mathbf{C}_j \;=\; \alpha_j^2\, \mathbf{D}_j^{-1/2}\, \mathbf{R}_{\phi_j}\, \mathbf{D}_j^{-1/2},
\qquad \mathbf{D}_j = \mathrm{diag}(w_j),\quad
(\mathbf{R}_\phi)_{pq} = \phi^{|p-q|},
```

so $`w`$ keeps the per-pixel scale, $`\alpha`$ keeps the overall scale, and $`\phi`$
correlates; $`\phi = 0`$ is exactly the diagonal model. Two facts make this exact and
cheap:

1. **A subset of a Markov chain is Markov.** The observed (unmasked) pixels form a
   chain whose consecutive pairs, an index distance $`g`$ apart, have correlation
   $`\rho = \phi^{g}`$, so masking introduces no approximation. Links are capped at
   `ar1_max_gap` (short-range noise does not span a chip gap; the cap also bounds the
   bandwidth cost below), beyond which the chain restarts.
2. **A chain's precision is tridiagonal in closed form.** With per-link
   $`a_k = \rho_k^2/(1-\rho_k^2)`$ and $`c_k = \rho_k/(1-\rho_k^2)`$, each link adds $`a_k`$
   to both endpoints' diagonal and $`-c_k`$ to their off-diagonal pair, on top of the
   identity. Since
   $`\log\det \mathbf{R}^{-1} = -\sum_{\rm links} \log(1-\rho_k^2)`$, the marginal's
   noise-normalization term is
   $`\log\det \mathbf{W}_j = \sum_{\rm good}\log w - 2 n_j \log\alpha_j - \sum_{\rm links}\log(1-\rho_k^2)`$.
   The determinant term makes $`\phi`$ identifiable rather than an unconstrained
   scale factor, as it does for $`\alpha`$ (§3.2a).

The whitener is the Markov factorization
$`\tilde\varepsilon_k = (\varepsilon_k - \rho_k\,\varepsilon_{k-1})/\sqrt{1-\rho_k^2}`$
(`data_residual_zscores` uses it when the problem is correlated). The discriminating
diagnostic is the lag-1 autocorrelation rather than the residual scale: AR(1) noise has unit
marginal variance, so a diagonal whitener still gives sd 1 while the residuals have
autocorrelation $`\approx \phi`$.

Two structural consequences follow, both static. $`\mathbf{A}^\top \mathbf{W} \mathbf{A}`$
couples rebin rows up to `ar1_max_gap` apart, widening the half-bandwidth by the
largest model-pixel offset between a stored link's row supports
(`Problem.ar_bandwidth_extra`; `MarginalOrbitModel` reserves it when its ``ar1``
flag is set, the same declared-bandwidth convention used elsewhere).
`Problem.half_bandwidth_bound` includes it for a correlated problem, and with `ar1=True`
for a diagonal problem to which the chain is applied afterwards, as inside a jitted
function. The inner sandwich of
the direct band assembly also gains the chain's cross-row terms: each link contributes the
symmetrized outer product
$`-c_k \sqrt{w_n w_p}\, r_n r_p (\mathbf{R}_n^\top \mathbf{R}_p + \mathbf{R}_p^\top \mathbf{R}_n)`$
of two different rebin rows, evaluated through static link pair tables (§4.5a). The
correlated marginal therefore stays on the band path, and comb probing remains the reference
implementation.

---

## 2. Priors on the component spectra

The deviation spectra have independent Gaussian priors,
$`d_i \sim \mathcal{N}(0, \boldsymbol\Lambda_i^{-1})`$, specified by banded precision
matrices rather than by dense kernels. A dense covariance over $`P`$ model pixels does not scale
to survey-sized grids, which is the limiting cost of the dense Gaussian-process formulation
used by PSOAP (Czekala et al. 2017):

```math
\boldsymbol\Lambda_i \;=\; \tau_i\, \mathbf{D}_2^\top \mathbf{D}_2 \;+\; \eta_i\, \mathbf{I},
```

where $`\mathbf{D}_2`$ is the second-difference operator. Interpretation:

- $`\tau_i`$ penalizes curvature. The continuum limit is an integrated Wiener process, i.e. a
  smoothness prior with correlation length set by $`(\tau_i/\eta_i)^{1/4}`$ pixels. Matérn-class
  priors via their SPDE/state-space banded precision are a drop-in v1.x extension.
- $`\mathbf{D}_2^\top\mathbf{D}_2`$ has an affine nullspace (constant + slope per component).
  These are the directions of the low-frequency separation degeneracy (§5.1), so they
  must be proper: the weak ridge $`\eta_i`$ anchors them to the continuum ($`d_i = 0`$) with a
  large but finite variance. The choice sets the scale of the low-frequency uncertainty
  explicitly.

Hyperparameters $`\tau_i, \eta_i`$ are part of $`\theta`$: they can be fixed, optimized (ML-II, at
no extra cost, since the marginal likelihood is already computed), or sampled. The prior mean
is $`0`$ in deviation space; emission-line components need no special treatment.

$`\log\det\boldsymbol\Lambda_i`$ is cheap (banded Cholesky, bandwidth 2).

**Per-pixel strengths.** Both weights may have a static per-pixel profile:

```math
\boldsymbol\Lambda_i \;=\; \mathbf{D}_2^\top
  \mathrm{diag}\big(\tau_i\, p^\tau_i\big)\, \mathbf{D}_2
\;+\; \mathrm{diag}\big(\eta_i\, p^\eta_i\big),
```

with row $`k`$ of $`\mathbf{D}_2`$ (which spans pixels $`k, k{+}1, k{+}2`$) taking the profile
value of its center pixel, so a profile is indexed like the spectrum it regularizes. The
scalars stay separate from the profiles so that ML-II is unchanged: a profile sets
where a component may deviate from the continuum, and the scalar sets by how much. An
inferred $`(\tau_i, \eta_i)`$ therefore replaces only the scalars and keeps the profiles the
model was constructed with. The pentadiagonal entries generalize without new structure.
Writing $`t_k`$ for the row weights and reading $`t`$ as zero outside $`[0, P{-}3]`$,

```math
\Lambda_{aa} = t_a + 4t_{a-1} + t_{a-2} + e_a, \qquad
\Lambda_{a,a+1} = -2\,(t_a + t_{a-1}), \qquad
\Lambda_{a,a+2} = t_a,
```

which reduces to the Toeplitz form (6, $`-4`$, 1 with the usual boundary corrections) at
uniform weight, and is passed to the same $`O(P)`$ determinant recursion (§4.5) and the same band
assembly.

The motivating use is confinement. A nebular component (§1.3) has structure only at a
few known lines, and $`p^\eta = 10^6`$ away from them imposes this. The prior standard
deviation there is $`10^{-3}`$ of the in-window value, which is negligible against any line
and leaves the precision better conditioned than before. The constraint is soft: a hard zero
would require different linear algebra, and it would remove the model's ability to report a
disagreement with the assumed windows. The mechanism is not nebular-specific; interstellar
bands, or any component known a priori to be line-poor, take the same treatment.

---

## 3. Marginalizing the spectra analytically

Conditional on $`\theta`$, the model is linear-Gaussian in $`d`$,
so $`d`$ integrates out in closed form and the sampler evaluates only the low-dimensional
$`p(y\,|\,\theta)`$.

### 3.1 Derivation

Write $`\tilde y = y - a_0(\theta)`$, $`\mathbf{W} = \mathrm{diag}(w)`$,
$`\boldsymbol\Lambda = \mathrm{blkdiag}(\boldsymbol\Lambda_1,\dots,\boldsymbol\Lambda_{N_c})`$.
The joint log-density is

```math
\log p(y, d \,|\, \theta) = -\tfrac12 (\tilde y - \mathbf{A}d)^\top \mathbf{W} (\tilde y - \mathbf{A}d)
-\tfrac12 d^\top \boldsymbol\Lambda d
+ \tfrac12\log\big|\tfrac{\mathbf{W}}{2\pi}\big|_{+}
+ \tfrac12\log\big|\tfrac{\boldsymbol\Lambda}{2\pi}\big| ,
```

where $`|\cdot|_+`$ runs over unmasked pixels. Collect the terms quadratic and linear in $`d`$:

```math
-\tfrac12\, d^\top \underbrace{\left(\boldsymbol\Lambda + \mathbf{A}^\top \mathbf{W} \mathbf{A}\right)}_{\displaystyle \tilde{\boldsymbol\Lambda}(\theta)}\, d
\;+\; d^\top \underbrace{\mathbf{A}^\top \mathbf{W} \tilde y}_{\displaystyle b(\theta)} .
```

Completing the square, $`d^\top\tilde{\boldsymbol\Lambda}d - 2d^\top b =
(d-\hat d)^\top\tilde{\boldsymbol\Lambda}(d-\hat d) - b^\top\tilde{\boldsymbol\Lambda}^{-1}b`$
with $`\hat d = \tilde{\boldsymbol\Lambda}^{-1} b`$, and integrating the Gaussian in $`d`$ gives the
**marginal log-likelihood**

```math
\boxed{\;
\log p(y\,|\,\theta) \;=\;
-\tfrac12\Big[\tilde y^\top \mathbf{W} \tilde y - b^\top \tilde{\boldsymbol\Lambda}^{-1} b\Big]
\;-\;\tfrac12\log\det\tilde{\boldsymbol\Lambda}
\;+\;\tfrac12\log\det\boldsymbol\Lambda
\;+\;\tfrac12\textstyle\sum_{w_u>0}\log\frac{w_u}{2\pi}
\;}
```

Every piece depends on $`\theta`$: $`\mathbf{A}`$, $`a_0`$, and possibly $`\mathbf{W}`$ (jitter) and
$`\boldsymbol\Lambda`$ (hyperparameters).

A numerically preferable equivalent form uses the residual at the conditional mean: with
$`\hat r = \tilde y - \mathbf{A}\hat d`$,

```math
\tilde y^\top\mathbf{W}\tilde y - b^\top\tilde{\boldsymbol\Lambda}^{-1}b
\;=\; \hat r^\top \mathbf{W} \hat r + \hat d^\top \boldsymbol\Lambda \hat d ,
```

i.e. *(weighted misfit at the regularized least-squares solution)* + *(prior penalty of that
solution)*. In code, with the Cholesky factorization
$`\tilde{\boldsymbol\Lambda} = \mathbf{L}\mathbf{L}^\top`$:
$`b^\top\tilde{\boldsymbol\Lambda}^{-1}b = \|\mathbf{L}^{-1}b\|^2`$ and
$`\log\det\tilde{\boldsymbol\Lambda} = 2\sum_k \log L_{kk}`$.

Two guards keep this evaluation valid when the prior is far stiffer than the data term. By
the Woodbury identity the bracketed quadratic is
$`\tilde y^\top(\mathbf{W}^{-1} + \mathbf{A}\boldsymbol\Lambda^{-1}\mathbf{A}^\top)^{-1}\tilde y`$,
whose matrix is positive definite over the unmasked pixels, so the difference is nonnegative
for any data and a negative value is a numerical failure rather than a fit. The same ratio
causes the failure in both terms of the marginal. The pivot of the pentadiagonal Cholesky
recursion for $`\log\det\boldsymbol\Lambda`$ is a difference of like-sized quantities and
rounds to zero below $`\eta_i/\tau_i \approx 10^{-13}`$. Past that ratio the assembled
$`\tilde{\boldsymbol\Lambda}`$ is prior-dominated as well. At the ratio
$`\eta_i/\tau_i \approx 10^{-17}`$ that an ML-II fit reached on a survey-scale benchmark, its
largest Cholesky pivot was five orders of magnitude above the data term. The forward
substitution $`\mathbf{L}^{-1}b`$ then loses every significant digit, and
$`\|\mathbf{L}^{-1}b\|^2`$ can exceed $`\tilde y^\top\mathbf{W}\tilde y`$. Without a guard
this appears as an arbitrarily large improvement, which a line search accepts. The ML-II fit
of §7.3 reaches the region because the interior optimum in $`\tau_i`$ is broad and nothing
bounds $`\eta_i`$ from below. The first guard returns $`\log p = -\infty`$ whenever the
bracketed quadratic is negative or undefined, and leaves the value and its gradient unchanged
on the valid branch. The second keeps the optimizer and the sampler out of the region: the
model of §7.1 adds a $`-\infty`$ factor whenever $`\log\tau_i - \log\eta_i > 30`$ for any
component. The defaults start about six hyperprior standard deviations inside that limit.

### 3.2 Relation to profile likelihood + Laplace

$`\hat d(\theta)`$ is exactly the (regularized) profile solution, and the bracketed quadratic is
the profile objective. The marginal differs from the profile likelihood only by
$`\tfrac12(\log\det\boldsymbol\Lambda - \log\det\tilde{\boldsymbol\Lambda})`$, the Laplace
correction, which is exact here because the model is linear-Gaussian in $`d`$. This
identifies the three computational strategies of §4 as the same estimator with different
$`\log\det`$ treatments: exact (A, the one implemented), stochastic (B), or frozen or
dropped (C). Dropping the $`\theta`$-dependence of the $`\log\det`$ biases the parameters
that change the information geometry (light ratios, LSF widths, prior hyperparameters), so
strategy C would suit quick looks only; §4.3 and §4.4 record why B and C were not
implemented.

### 3.2a The estimator obtained by profiling the jitter

The marginal gives the noise-inflation factor of §1.4 a different denominator from the one a
direct residual calculation gives. Take one shared $`\alpha`$ for clarity, so
$`\mathbf{W} = \mathbf{W}_0/\alpha^2`$. Only two terms of the boxed marginal depend on $`\alpha`$
once the data-dominated directions are separated out: the weight term contributes
$`-N\log\alpha`$ ($`N`$ = unmasked pixels), and

```math
-\tfrac12\log\det\big(\boldsymbol\Lambda + \mathbf{A}^\top\mathbf{W}_0\mathbf{A}/\alpha^2\big)
\;\longrightarrow\; +\,p_{\text{eff}}\log\alpha + \text{const},
\qquad
p_{\text{eff}} = \mathrm{tr}\big[\tilde{\boldsymbol\Lambda}^{-1}\mathbf{A}^\top\mathbf{W}\mathbf{A}\big],
```

$`p_{\text{eff}}`$ being the usual effective number of parameters (prior-dominated directions
have no $`\alpha`$ dependence and drop out). With $`\chi^2_0 = \hat r^\top\mathbf{W}_0\hat r`$,
setting $`\partial_{\log\alpha} = 0`$ gives

```math
\hat\alpha^2 \;=\; \frac{\chi^2_0}{N - p_{\text{eff}}},
```

the degrees-of-freedom-corrected variance estimate. Whitening the residuals and reading off
their standard deviation instead estimates $`\chi^2_0/N`$, low by $`\sqrt{1 - p_{\text{eff}}/N}`$.
The Occam term has the same role here as for $`(\tau,\eta)`$ in §5.1.

The size of the correction varies by run and is set by $`p_{\text{eff}}`$, not the
nominal parameter count $`N_c P`$. An oversampled model grid with a
fitted smoothness prior has far fewer data-determined modes than pixels: on HR 6819,
$`p_{\text{eff}} \approx 2900`$ against $`N_c P = 19{,}876`$, roughly the number of resolution
elements rather than of pixels, so the correction was 0.4%. Inverting the two estimators gives
$`p_{\text{eff}}`$ at no extra cost, $`p_{\text{eff}} = N\,[1 - (\text{residual sd}/\hat\alpha)^2]`$,
a diagnostic of how much of the spectrum the data constrain that is otherwise awkward to
obtain.

The jitter leaves $`\mathbf{W}`$ diagonal, so it can rescale a residual but cannot
decorrelate one. Against systematics such as continuum errors, LSF mismatch or
intrinsically variable line profiles, $`\hat\alpha`$ widens the intervals around an unchanged,
still-biased point estimate, and it removes the residual-scale diagnostic.

### 3.3 Recovering the spectra and their uncertainties

Conditional on $`\theta`$, the posterior of the spectra is Gaussian:

```math
d \,|\, y, \theta \;\sim\; \mathcal{N}\!\left(\hat d(\theta),\; \tilde{\boldsymbol\Lambda}(\theta)^{-1}\right).
```

The full posterior of the spectra marginalizes over the $`\theta`$ posterior. One spectrum
realization is drawn for each NUTS draw $`\theta^{(t)}`$,

```math
d^{(t)} = \hat d(\theta^{(t)}) + \mathbf{L}^{-\top} z, \qquad z \sim \mathcal{N}(0,\mathbf{I}),
```

giving samples from $`p(d\,|\,y)`$ whose uncertainties include both the linear-Gaussian
pixel noise and the orbit/calibration uncertainty. Pointwise error bars come from the sample
variance and/or the diagonal of $`\tilde{\boldsymbol\Lambda}^{-1}`$ (computable without dense
inversion via the selected-inversion recursions of Takahashi et al. (1973) on the
banded/block factor). The posterior covariance between pixels, including the inflated
low-frequency modes of §5.1, is available from the same factor and is part of the standard
output.

### 3.4 Gradients

*Implementation note. This subsection records how the gradient is computed; the model is
that of §3.1 to §3.3.*

NUTS requires $`\nabla_\theta \log p(y|\theta)`$. All terms are compositions of JAX
primitives, so reverse-mode AD applies end to end. The factorization and the solves are an
exception: their reverse pass is a custom VJP that uses the closed forms
$`\partial\log\det\tilde{\boldsymbol\Lambda}/\partial\tilde{\boldsymbol\Lambda} = \tilde{\boldsymbol\Lambda}^{-1}`$
and $`\partial(b^\top\tilde{\boldsymbol\Lambda}^{-1}b)/\partial\tilde{\boldsymbol\Lambda} = -\hat d\hat d^\top`$,
with only the band of $`\tilde{\boldsymbol\Lambda}^{-1}`$ formed by the Takahashi selected
inverse (`albireo.likelihood`, §4.5). This costs about one extra Cholesky factorization and
stores no backward pass of the scans. The band assembly is a `lax.scan` whose reverse-mode
memory is controlled with `jax.checkpoint`.

---

## 4. Computational structure and strategy

*Implementation note. This section records how the marginal likelihood of §3 is computed at a
cost linear in the number of pixels; it does not change the model.*

### 4.1 The structure of $`\tilde{\boldsymbol\Lambda}`$

$`\tilde{\boldsymbol\Lambda} = \boldsymbol\Lambda + \mathbf{A}^\top\mathbf{W}\mathbf{A}`$ is an
$`N_c \times N_c`$ grid of $`P\times P`$ blocks:

```math
\big[\mathbf{A}^\top\mathbf{W}\mathbf{A}\big]_{ii'} \;=\;
\sum_j \ell_{ij}\ell_{i'j}\; \mathbf{T}(\delta_{ij})^\top \mathbf{B}_j^\top \mathbf{R}_j^\top
\mathrm{diag}(r_j^2 w_j) \mathbf{R}_j \mathbf{B}_j \mathbf{T}(\delta_{i'j}) .
```

Let $`m`$ be the half-bandwidth of $`\mathbf{B}^\top(\cdots)\mathbf{B}`$ (LSF + rebin support,
$`m \sim 10`$–$`30`$ px). The relevant structural fact is that
$`\mathbf{T}(\delta)^\top \mathbf{M}\, \mathbf{T}(\delta')`$
for banded $`\mathbf{M}`$ is banded around the offset diagonal $`\delta' - \delta`$. Therefore:

- **Diagonal blocks** ($`i = i'`$): offset $`0`$ for every epoch → half-bandwidth $`\approx m`$.
- **Off-diagonal blocks**: offsets range over the epoch-by-epoch relative shifts, so the union
  is a band of half-width $`b_{ii'} = \max_j |\delta_{ij} - \delta_{i'j}| + m`$, set by the
  relative RV excursion: for an SB2, $`b \approx (K_1+K_2)(1+e)/\delta v + m`$ pixels.

Interleaving the component index gives a single banded matrix of dimension $`N_c P`$ and
half-bandwidth $`p \approx N_c\,(\max_{ii'} b_{ii'} + 1)`$. It is near-block-Toeplitz: it would
be exactly Toeplitz-structured for stationary weights, but masks and response break that
structure, so the implementation factorizes rather than using an FFT.

Design-target numbers ($`P = 2\times10^5`$, $`J=50`$, $`N_c=2`$, $`\delta v = 1\ \mathrm{km\,s^{-1}}`$,
$`K_1+K_2 = 400\ \mathrm{km\,s^{-1}}`$, $`m=20`$): $`b \approx 420`$, matrix dimension
$`4\times10^5`$, half-bandwidth $`p \approx 850`$.

### 4.2 Strategy A (primary): block-tridiagonal Cholesky

Partition the interleaved banded matrix into $`K = N_cP/p`$ dense blocks of size $`p`$; the matrix
is block-tridiagonal, and the Cholesky factor follows from the recursion

```math
\mathbf{L}_{kk}\mathbf{L}_{kk}^\top = \mathbf{D}_k - \mathbf{L}_{k,k-1}\mathbf{L}_{k,k-1}^\top,
\qquad
\mathbf{L}_{k+1,k} = \mathbf{E}_k \mathbf{L}_{kk}^{-\top},
```

implemented as a `lax.scan` over $`K`$ steps of dense $`p\times p`$ operations (GPU-friendly), with
solves and $`\log\det`$ from the same sweep. Cost $`\approx K \cdot \mathcal{O}(p^3) =
\mathcal{O}(N_c P\, p^2)`$:

```math
4\times10^5 \times (850)^2 \approx 3\times10^{11}\ \text{flops}
\;\Rightarrow\; \mathcal{O}(0.1\ \mathrm{s})\ \text{per likelihood+gradient on a modern GPU (fp64)},
```

and much less for typical SB2s (at $`K_1+K_2 \lesssim 150\ \mathrm{km\,s^{-1}}`$ or
$`\delta v = 2\ \mathrm{km\,s^{-1}}`$, cost drops by $`\sim 10\times`$). Assembling the band of
$`\mathbf{A}^\top\mathbf{W}\mathbf{A}`$ is $`\mathcal{O}(J N_c^2 P (m + \text{taps}))`$ via
shifted-product accumulation, which is subdominant. Two further forms of batching were
considered and are not implemented: `vmap` over independent wavelength chunks (echelle orders
and natural mask gaps make chunks exactly independent) and `vmap` over systems. The pipeline
and the survey runner process systems in separate worker processes instead
(`albireo.pipeline`, `albireo.survey`). NUTS with $`\sim 10^3`$–$`10^4`$ gradient evaluations
then meets the design requirement of minutes on one GPU.

### 4.3 Strategy B: matrix-free CG + stochastic log-det

*Considered and not implemented.* Apply $`\tilde{\boldsymbol\Lambda}`$ as operators (shift–conv–rebin chains,
$`\mathcal{O}(J N_c P)`$ per matvec), solve $`\tilde{\boldsymbol\Lambda}\hat d = b`$ by
preconditioned CG (circulant/Toeplitz preconditioner from the epoch-averaged stationary
operator, applied by FFT), and estimate $`\log\det`$ by stochastic Lanczos quadrature.
Assessment: the matvec is cheap, but hundreds of CG iterations times the number of probes
generally cost more than Strategy A at the bandwidths of interest, and SLQ log-det estimates
are biased and stochastic. They are usable inside MAP optimization, but they violate the
exactness NUTS requires (a noisy log-density is not a valid target; pseudo-marginal MCMC needs
unbiased estimates of the likelihood, not of the log-likelihood). It was considered as a
fallback for pathological bandwidths (extreme $`K_1+K_2`$, very fine grids) and as a
cross-check of Strategy A.

### 4.4 Strategy C: profile likelihood with frozen log-det

*Considered and not implemented.* Compute the profile term only (CG solve, no
factorization), freezing $`\log\det\tilde{\boldsymbol\Lambda}`$ at a reference $`\theta_0`$ (or
dropping it). By §3.2 this biases light ratios, LSF and hyperparameter inference, so it
would serve only as a quick look or an initialization, never for final inference.

**Decision:** A is the only engine. Exact comb probing of the matrix-free operators (§4.5),
available as `marginal_loglikelihood(..., validate=True)`, is the reference implementation
that checks it, in the role B was considered for.

### 4.5 Direct band assembly and the closed-form gradient

The engine assembles the band of $`\tilde{\boldsymbol\Lambda}`$ directly from its analytic
per-epoch structure (the shifted-product accumulation of §4.2). Comb probing ($`2p+1`$
applications of the matrix-free operator, a count set by the union of all epochs' band offsets)
is kept as the reference implementation and validation oracle.

**Per-epoch band structure.** The data term is
$`\mathbf{A}^\top\mathbf{W}\mathbf{A} = \sum_j \mathbf{S}_j^\top \mathbf{W}'_j \mathbf{S}_j`$
with $`\mathbf{S}_j = \mathbf{R}\,\mathbf{K}\sum_i \ell_{ij}\mathbf{T}(\delta_{ij})`$ and
$`\mathbf{W}'_j = \mathrm{diag}(w_j r_j^2)`$. Its $`(i,i')`$ component block for epoch $`j`$ is

```math
\ell_{ij}\,\ell_{i'j}\;\mathbf{T}(\delta_{ij})^\top\, \mathbf{G}_j\, \mathbf{T}(\delta_{i'j}),
\qquad
\mathbf{G}_j = \mathbf{K}^\top \big(\mathbf{R}^\top \mathbf{W}'_j \mathbf{R}\big) \mathbf{K},
```

and $`\mathbf{G}_j`$ is a band of half-width $`(s-1) + 2r`$ (rebin row support $`s`$, kernel
radius $`r`$) independent of the velocities: the T-sandwich only translates the band to
the offset $`\lfloor\delta_{ij}\rfloor - \lfloor\delta_{i'j}\rfloor`$ and mixes adjacent
entries with the interpolation tent weights. Column $`q`$ of $`\mathbf{T}(\delta)`$
has exactly two entries, at rows $`q + \lfloor\delta\rfloor`$ (weight $`1-\mathrm{frac}\,\delta`$)
and $`q + \lfloor\delta\rfloor + 1`$ (weight $`\mathrm{frac}\,\delta`$), so each block band is
a four-term tent-weighted combination of row-translated copies of $`\mathbf{G}_j`$. The
computation is: (i) $`\mathbf{R}^\top\mathbf{W}'\mathbf{R}`$ by one `segment_sum` over
static *pair tables* precomputed from the rebin sparsity; (ii) the kernel sandwich as two
unrolled diagonal-shifted accumulations on the band image; (iii) translation + tent
mixing + accumulation into a global band tensor. A wavelength-dependent kernel
keeps stage (ii)'s structure with the scalar taps replaced by row-shifted profile
columns, $`K[c+d,\,c] = P[c+d,\, r-d]`$. Only left applications $`\mathbf{K}^\top
\mathbf{M}`$ broadcast on a row-major band image, since a right application's taps vary along
the columns. The second application therefore runs against the band-transpose of the first,
using the symmetry of $`\mathbf{G}`$:
$`\mathbf{G} = \mathbf{K}^\top (\mathbf{K}^\top \mathbf{H})^\top`$. That costs one band
transpose (a static column-slice shuffle) per epoch, at the same width and flop count. Cost
per epoch is $`\mathcal{O}(P \cdot w)`$ with $`w = 2(s + 2r) + \mathcal{O}(1)`$, against probing's
$`\mathcal{O}(p)`$ operator applications, an order of magnitude at survey bandwidths
($`w \sim 50`$, $`2p+1 \sim 10^3`$). The results are identical up to floating-point summation
order (regression-tested; the `validate` path checks the assembled matrix against the
matrix-free operator directly).

Because $`\mathbf{G}_j`$ does not depend on the velocities, stage (ii) is a pre-pass over
epochs rather than part of the accumulation body. How many epochs it covers at once
(`epoch_chunk`) is a memory choice only. `vmap` batches every intermediate of the chain, so
covering all of them costs ~9 GB at the design target. Any partition costs exactly one extra
$`\mathbf{G}`$ pass in the rematerialized backward pass, regardless of its granularity. The
default keeps the whole pre-pass in memory below a threshold and batches above it.

The prior determinant needs no factorization: $`\boldsymbol\Lambda_p`$ is block
diagonal over components and pentadiagonal within each, so
$`\log\det\boldsymbol\Lambda_p = 2\sum_i \log c_i`$ from the three-term banded Cholesky
recursion $`a_i = \alpha_i/c_{i-2}`$, $`b_i = (\beta_i - a_i b_{i-1})/c_{i-1}`$,
$`c_i = \sqrt{\gamma_i - a_i^2 - b_i^2}`$ on the analytic diagonals of
$`\tau\mathbf{D}_2^\top\mathbf{D}_2 + \eta\mathbf{I}`$ (`assembly.prior_logdet`).

**Closed-form gradient.** With the band cheap, reverse mode through the Cholesky and
solve scans becomes the bottleneck (it stores or recomputes every scan step). The solve
stage instead defines a custom VJP from the standard identities: for
$`\ell d = \log\det\tilde{\boldsymbol\Lambda}`$, $`Q = b^\top\tilde{\boldsymbol\Lambda}^{-1}b`$,
$`\hat d = \tilde{\boldsymbol\Lambda}^{-1} b`$,

```math
\frac{\partial\,\ell d}{\partial \tilde{\boldsymbol\Lambda}} = \tilde{\boldsymbol\Sigma},
\qquad
\frac{\partial Q}{\partial \tilde{\boldsymbol\Lambda}} = -\hat d\,\hat d^\top,
\qquad
\bar b \mathrel{+}= \tilde{\boldsymbol\Sigma}\,\bar g_{\hat d},
\quad
\bar{\tilde{\boldsymbol\Lambda}} \mathrel{+}= -\big(u\,\hat d^\top\big),\;
u = \tilde{\boldsymbol\Sigma}\,\bar g_{\hat d}.
```

Because every perturbation of $`\tilde{\boldsymbol\Lambda}`$ is block-tridiagonal, only the
banded part of $`\tilde{\boldsymbol\Sigma}`$ is contracted, which is the part the block
Takahashi recursion provides ($`\Sigma_{k+1,k} = -\Sigma_{k+1,k+1}W_k`$,
$`\Sigma_{kk} = L_{kk}^{-\top}L_{kk}^{-1} + W_k^\top\Sigma_{k+1,k+1}W_k`$,
$`W_k = L_{k+1,k}L_{kk}^{-1}`$). Cross-block cotangents have a factor 2 (the stored lower
block represents both triangles). The within-block cotangent is left unsymmetrized. This
is exact end-to-end because `diag[k]` stores both triangles of a symmetric block
and the band packing reads each entry exactly once, so mirrored entries receive the two
halves of $`u\hat d^\top + \hat d u^\top`$ separately and sum to the same parameter
gradient. Each $`\Sigma`$ block is contracted at the step of the recursion that produces
it (`solver.selected_inverse_cotangent`), so the selected inverse is never materialized
($`2K-1`$ blocks, 3.1 GB at the design target); `selected_inverse_blocks` remains as
the reference form and test oracle. Gradient contract: gradients flow through the
log-likelihood, the quadratic form, and $`\hat d`$. The Cholesky factor is not an output of the
custom-VJP stage, because this rule cannot propagate a cotangent on it: doing so is the
reverse pass through the factorization that the rule exists to avoid. `MarginalResult`
rebuilds it outside the boundary, where plain autodiff applies. The gradient is verified
against plain autodiff to $`10^{-13}`$ relative and by finite differences.

**Grid boundaries.** $`\mathbf{G}`$ is a matrix on the model grid, so entry $`(x,y)`$ exists
only for $`y \in [0, n)`$. $`\mathbf{H} = \mathbf{R}^\top\mathbf{W}'\mathbf{R}`$ is exactly
zero outside the grid (no rebin pairs there), but the $`\mathbf{K}`$ convolutions spread
in-grid mass outward, populating band-image entries at absolute columns that do not
correspond to grid pixels. The T-sandwich reads column $`c + \lfloor\delta_j\rfloor + b`$,
which leaves the grid whenever an epoch's shift places a component's support against an
edge; $`T(\delta_j)`$ has no row there, so the contribution is zero. Those columns
are therefore masked once per group. (Left unmasked, they caused an error of
$`6\times10^{-4}`$ relative in the assembled matrix and $`2\times10^{-7}`$ in $`\log p`$ for
data spanning the grid; with any margin between data and grid edge the weights vanish there
and the effect is absent.)

**Second derivatives.** Hessians are taken reverse-over-reverse
(`jacrev(jacrev(...))`), which is exact here because the forward rule recomputes its
primal inline. The second reverse pass then traverses plain graphs instead of re-entering
the custom boundary, where the un-propagated Cholesky cotangent would silently omit the
factor-mediated second-order terms. The resulting error was measured at $`8\times10^{-3}`$
relative; with the inline primal the result equals plain autodiff at $`10^{-15}`$. Forward
mode applied directly to the marginal is not available, since JAX rejects `jvp` of a
`custom_vjp` function. `jax.hessian` is forward-over-reverse and does run, since the inner
`jacrev` resolves the custom boundary first. It nonetheless produces an appreciably
asymmetric Hessian on this stack, and does so on the plain-autodiff path too, so the cause
is the solver scans rather than the custom rule. Reverse-over-reverse matches central finite
differences of the gradient to 8 digits where forward-over-reverse does not.
`laplace_inverse_mass` uses reverse-over-reverse.

There are two custom boundaries: the band accumulate of §4.5 has its own `custom_vjp`
(`assembly._band_accumulate`), because reverse mode otherwise rebuilds the entire band
tensor to reproduce its own input. The statements above still hold, since the forward rule
recomputes its primal inline for the same reason and `jax.hessian` still runs because the
inner `jacrev` resolves both boundaries. The loss of forward mode, however, is package-wide
rather than confined to the solve stage. albireo therefore contains no `jax.jvp`:
`forecast._effective_parameters` is a `jax.grad` of the same scalar-to-scalar function,
returning the identical `p_eff`. `sensitivity_forecast` itself takes `p_eff` from the
selected inverse (§5.5); the derivative is kept as the reference of the tests and for
`scripts/aiphe_k1k2_map.py`.

### 4.5a The tridiagonal noise sandwich: link pair tables

The stage-1 sandwich above assumed $`\mathbf{W}'`$ diagonal. With the AR(1) chain
(§1.4a) the noise precision adds one symmetric off-diagonal term per link,
so per epoch

```math
\mathbf{H} \;=\; \mathbf{R}^\top \mathbf{W}' \mathbf{R}
\;=\; \underbrace{\mathbf{R}^\top \mathrm{diag}\!\big(w\, r^2 d^{\rm chain}/\alpha^2\big) \mathbf{R}}_{\text{equal-row pair tables}}
\;-\; \sum_{\rm links} \frac{c_k \sqrt{w_n w_p}\, r_n r_p}{\alpha^2}
\underbrace{\big(\mathbf{R}_n^\top \mathbf{R}_p + \mathbf{R}_p^\top \mathbf{R}_n\big)}_{\text{cross-row pair tables}},
```

where $`d^{\rm chain} = 1 + \sum_{\text{links at pixel}} a_k`$ is the chain diagonal and
$`(n, p)`$ are the link's endpoint rows. The diagonal part reuses the diagonal pair tables
with a re-weighted per-pixel vector; the cross-row part has its own static tables
(`operators.rebin_link_pair_tables`). For every realized link (the union over
epochs of `ar_gap[e, n] == g`, since masks differ by epoch) and every ordered entry
pair of the two rows, the product $`v_1 v_2`$ is added to the upper band entry
$`(\min(c_1, c_2), |c_1 - c_2|)`$. The two orderings supply the two transposes, and
coincide on the diagonal, where the value is doubled instead. Per epoch the increment
is one `segment_sum` whose traced weights depend on $`\phi`$, $`\alpha`$, and $`r`$, and the gap
test `ar_gap[e, link_row] == link_gap` selects each epoch's own links against the
shared union tables. $`\mathbf{H}`$ widens by the group's static `ar_step` (the largest
model-pixel offset between a realized link's row supports, the same quantity
`Problem.ar_bandwidth_extra` reserves). Every downstream stage is unchanged: the
$`\mathbf{K}`$ convolutions, the T-sandwich, the band accumulation, and the custom-VJP
solve receive only a slightly wider velocity-independent band image. This restores the full
band-path cost profile for correlated problems, measured at HR-window scale: eval
$`7.2\times`$, gradient $`19\times`$ faster than probing, gradient peak memory
$`23.7 \to 1.9`$ GiB (benchmarks.md). Comb probing remains the reference path and
the `validate` oracle; band $`=`$ probe $`=`$ dense LAPACK is asserted in
`tests/test_ar1.py`.

---

## 5. Degeneracies and identifiability

The degeneracies below are properties of the problem rather than defects of a particular
method. albireo derives them, regularizes them explicitly, reports them in the posterior, and
requires an explicit choice from the user where only external information can break them.

### 5.1 The low-frequency degeneracy (the "undulations" theorem)

Take two components, constant light fractions absorbed into $`u_i = \ell_i d_i`$, no LSF/response,
unit weights, common grid, epochs $`j=1..J`$. In Fourier space (continuous transform, mode
$`e^{\mathrm{i}kx}`$), a shift is a phase: the model at epoch $`j`$ is
$`\hat u_1(k)\,e^{-\mathrm{i}k\xi_{1j}} + \hat u_2(k)\,e^{-\mathrm{i}k\xi_{2j}}`$. The per-mode
normal ("information") matrix is

```math
\mathbf{G}(k) = \begin{pmatrix} J & g(k) \\ g^*(k) & J\end{pmatrix},
\qquad g(k) = \sum_j e^{\mathrm{i}k\Delta_j},\quad \Delta_j = \xi_{1j} - \xi_{2j},
```

with eigenvalues $`J \pm |g(k)|`$ for the sum and difference modes
$`\hat u_1 \pm e^{\mathrm{i}\phi}\hat u_2`$. The sum mode is always well constrained. For the
difference mode, expanding at small $`k`$:

```math
|g(k)| = J\left|\left\langle e^{\mathrm{i}k\Delta}\right\rangle\right|
\approx J\left(1 - \tfrac{k^2}{2}\,\mathrm{Var}_j(\Delta)\right)
\;\;\Rightarrow\;\;
\lambda_-(k) \approx \tfrac{J k^2}{2}\,\mathrm{Var}_j(\Delta).
```

The noise amplification of the separation is therefore

```math
\sigma_-(k) \;\propto\; \frac{1}{k\,\sqrt{J\,\mathrm{Var}_j(\Delta)}} ,
```

diverging as $`k\to0`$, with $`k=0`$ exactly singular. Spectral features narrower than the
RMS differential orbital shift separate cleanly; features broader than it cannot be
attributed to either star from the data alone. This is the low-frequency "undulation"
artifact familiar from the output of KOREL (Hadrava 1995) and fd3. It is the nullspace of
the problem, excited by noise and by errors of the continuum normalization (Hadrava 2004;
Ilijić et al. 2004; Hensberge, Ilijić & Torres 2008), and not a numerical artifact of those
codes. Consequences for the design:

1. The prior (§2) makes these directions proper and sets their scale explicitly ($`\eta_i`$).
2. The posterior covariance of §3.3 reports the inflation.
3. $`\mathrm{Var}_j(\Delta)`$ is an observing-strategy diagnostic: albireo exposes
   $`\lambda_-(k)`$ forecasts from planned epochs (`sensitivity_forecast`, §5.5), which show
   which phase sampling improves separation quality. §5.5 also records where
   $`\mathrm{Var}_j(\Delta)`$ alone ranks designs incorrectly, which is why the exact
   covariance is computed alongside it.
4. Per-epoch response polynomials, where declared, absorb the per-epoch near-constant modes.
   Their order should be kept low (two or less) so that they cannot absorb real broad
   features, and the response–low-$`k`$ covariance is visible in the posterior.

### 5.2 Light ratio ↔ line depth

With constant light fractions the composite is $`1 + \sum_i \ell_i\,\mathbf{T}_{ij} d_i`$: the
likelihood depends on the products $`\ell_i d_i`$ only. Therefore $`(\ell_i, d_i)`$ are exactly
degenerate along $`\ell_i \to \ell_i/\alpha`$, $`d_i \to \alpha d_i`$: the data cannot measure the
continuum light ratio, only each star's contribution to the composite lines. The degeneracy
is broken only by:

1. **Per-epoch light variation** (eclipses): $`\ell_{ij}`$ varying with known or parameterized
   geometry makes the products epoch-dependent while $`d_i`$ is shared, which is why per-epoch
   light fractions are supported directly.
2. **External photometric priors** on $`\ell_i`$ (from light-curve solutions or SED fits).
3. **Physicality floor**: $`s_i \ge 0 \Rightarrow \ell_i d_i \ge -\ell_i`$; a deep line in the
   composite bounds $`\ell_i`$ from below by the depth of that star's own contribution. Over
   the 66 disentangled components of the D63 benchmark's oracle tier the bound is never
   violated and recovers a median 0.61 of the true fraction, which brackets a near-equal pair
   to about a factor two. It is not imposed anywhere in the package. It is a bound to report
   beside a declared light fraction rather than a check on one, for two reasons. A wrong
   declared $`\ell`$ is absorbed by reshaping $`d_i`$ within the physical range rather than by
   driving it out (2 of 66 orbit-tier and blind-tier runs). The bound also weakens on the
   components whose lines the disentangling failed to recover.
4. **Fixing $`\ell`$** by assumption.

The API requires an explicit choice rather than a default. The `Disentangler` interface takes
option 4: `Star(light=)` is required per star, the stellar fractions must sum to 1, and the
value is repeated in an `Assumed, not measured` block on every summary. The low-level path also
accepts option 1 directly, `light` being `(n_epochs, n_stellar)` rather than `(n_stellar,)`
and inferrable under Dirichlet priors, which is how an eclipse or an external photometric
prior (option 2) enters. There is no dedicated declaration for options 2 and 3.

### 5.3 Systemic velocity / zero-point

A change $`\gamma \to \gamma + \epsilon`$ composed with translating every $`d_i`$ by
$`-\xi(\epsilon)`$ leaves the likelihood invariant (up to grid edges), and the stationary priors
of §2 are translation-invariant too. Disentangling alone therefore does not identify $`\gamma`$
(a property of all disentangling methods, inherited from the physics). The default is
$`\gamma \equiv 0`$: recovered spectra are in the systemic frame, and $`\gamma`$ is measured
afterwards by template cross-correlation of the disentangled spectra, outside the sampler.
Rest-frame information from another source allows $`\gamma`$ to be freed with an informative
prior. $`K_i`$, $`e`$, $`\omega`$, $`P_{\rm orb}`$, $`T_{\rm p}`$ are unaffected.

### 5.4 Summary of degeneracies

| Degeneracy | Exact/approx | Broken by | albireo policy |
|---|---|---|---|
| low-$`k`$ mode exchange between components | exact at $`k=0`$, $`\propto 1/k`$ | phase coverage ($`\mathrm{Var}\,\Delta`$), priors | proper priors; covariance reported; forecast tool (§5.5) returns it as the leading eigenvector, at ~1× the prior for every design |
| $`\ell_i`$ vs. line depth | exact (constant $`\ell`$) | eclipses, photometry, saturation floor, assumption | `Star(light=)` required per star, fractions summing to 1; per-epoch `light` and Dirichlet priors on the low-level path; the saturation floor is not imposed |
| $`\gamma`$ vs. common shift | exact up to edges | external rest-frame info | $`\gamma \equiv 0`$ default, post-hoc measurement |
| per-epoch constants vs. response | approx | low poly order | no response unless declared; a declared order of 2 or less; covariance reported |
| telluric constant vs. common stellar constant | exact up to edges | ridge anchors ($`\eta`$) on both | measured in the telluric closed loop: the two offsets cancel in the sum to $`\lesssim 10^{-3}`$; report both |
| LSF width vs. intrinsic line widths | near-exact per instrument | cross-instrument spectrum sharing | absolute widths need a reference instrument anchor (tight prior); only relative widths are data-identified (benchmarks.md) |
| nebular amplitude scale vs. nebular spectrum | exact ($`a_j \to c\,a_j`$, $`d \to d/c`$) | nothing; it is a convention | geometric mean fixed to 1 by centering `log_nebular_amp` (§1.3) |
| nebular velocity vs. common shift of its spectrum | exact up to edges (the §5.3 argument, one component at a time) | nothing on barycentric data | `nebular_v_kms` is a placement choice, not a measurement; the component's spectrum holds the lines at the nebula's velocity minus `nebular_v_kms`, and the prior's line windows are built there |

**Telluric constant exchange:** with $`\sum_i \ell_i = 1`$ and a telluric component of light
fraction 1, adding a constant $`a`$ to the telluric deviation while subtracting $`a`$ from
every stellar deviation changes no epoch's prediction (constants are shift-invariant away
from the grid edges). This gives a second exact $`k = 0`$ mode, split only by the $`\eta`$
ridges.

**LSF ↔ intrinsic widths:** for one instrument a wider Gaussian kernel composed with
intrinsically narrower lines is observationally near-identical (Gaussian widths add in
quadrature), so a template-free model cannot measure an absolute LSF width. Empirically,
ML-II with all widths free inflates them by tens of percent while leaving the orbit
unchanged. Multiple instruments sharing the same spectra identify the width differences; the
absolute scale must come from one instrument whose LSF is known.

### 5.5 Forecasting a design

§5.1 is a statement about the design, not about the data, and it generalizes exactly.
The posterior precision of the stacked spectra,

```math
\tilde{\boldsymbol\Lambda} \;=\; \boldsymbol\Lambda_p \;+\; \mathbf{A}^\top \mathbf{W} \mathbf{A},
```

is built from the epoch times (through the velocities, hence the shifts $`\delta_{ij}`$), the
per-pixel weights, the masks, the LSF kernels, the light fractions, the response and the
prior. No flux appears in it. The fluxes enter the marginal likelihood only through
$`b = \mathbf{A}^\top\mathbf{W}z`$ and $`z^\top\mathbf{W}z`$, which change the posterior mean
and the evidence, not the covariance $`\boldsymbol\Sigma = \tilde{\boldsymbol\Lambda}^{-1}`$.
$`\boldsymbol\Sigma`$ is therefore computable for observations that have not been made, given
only their times, their instrument, and an assumed orbit.
`albireo.forecast.sensitivity_forecast` performs that computation; `plan_epochs` builds the
epochs passed to it.

Three summaries follow, each an exact quantity rather than an estimate.

**Pointwise band.** $`\sqrt{\mathrm{diag}\,\boldsymbol\Sigma}`$, by the same Takahashi
selected-inversion sweep as §3.3, quoted against
$`\sqrt{\mathrm{diag}\,\boldsymbol\Lambda_p^{-1}}`$. The second is reported because
a band that has reverted to the prior is otherwise indistinguishable from one the data
constrained.

**Worst-determined modes.** The largest eigenpairs of $`\boldsymbol\Sigma`$, by subspace
iteration on the banded factor, which is the end of the spectrum a factorization does not
provide directly. The leading eigenvector is §5.1's degeneracy in its exact, non-asymptotic
form, and gives the shape of the error the disentangled spectra will have. Two coordinate
sets are projected out first. The solver's pad block is the identity, so its coordinates are
eigenvectors with eigenvalue exactly 1. The model grid is made wider than the data (§1.1,
the shift-plus-kernel margin), so its margin pixels are prior-only and have the largest
eigenvalue on essentially every real problem. If they were left in, the worst-determined
mode would describe only the grid margin.

**Constrained degrees of freedom.** $`p_{\rm eff} = \mathrm{tr}[\boldsymbol\Sigma\,
\mathbf{A}^\top\mathbf{W}\mathbf{A}]`$, the same quantity §3.2a profiles the jitter against.
It equals one directional derivative, so no stochastic trace estimator is needed. Scaling
every epoch's noise by $`\alpha \to \alpha e^{t}`$ sends $`\mathbf{A}^\top\mathbf{W}\mathbf{A}
\to e^{-2t}\mathbf{A}^\top\mathbf{W}\mathbf{A}`$ and leaves $`\boldsymbol\Lambda_p`$ unchanged, so

```math
\left.\frac{\mathrm{d}}{\mathrm{d}t}\log\det\!\left(\boldsymbol\Lambda_p + e^{-2t}\mathbf{A}^\top\mathbf{W}\mathbf{A}\right)\right|_{t=0}
\;=\; -2\,p_{\rm eff}.
```

`sensitivity_forecast` evaluates the same trace directly. $`\boldsymbol\Lambda_p`$ and
$`\mathbf{A}^\top\mathbf{W}\mathbf{A}`$ are block tridiagonal, so the trace needs only the
diagonal and first subdiagonal blocks of $`\boldsymbol\Sigma`$, which the Takahashi sweep for
the pointwise band forms one at a time. Each block is contracted with the corresponding
block of $`\tilde{\boldsymbol\Lambda} - \boldsymbol\Lambda_p`$ as it is formed. The prior is
pentadiagonal within each component, and its blocks are rebuilt there from its main, first
and second diagonals. This needs no second assembly or factorization, and agrees with the
derivative to better than $`10^{-12}`$ relative on the tested configurations.

For ranking whole designs the scalar is the expected information gain. For a linear-Gaussian
model the prior-predictive expectation of $`\mathrm{KL}(p(d|y)\,\|\,p(d))`$ is exactly

```math
\mathbb{E}\,\mathrm{KL} \;=\; \tfrac12\left(\log\det\tilde{\boldsymbol\Lambda} - \log\det\boldsymbol\Lambda_p\right),
```

the data-free part of §3.1's marginal likelihood, and the Bayesian D-optimality criterion
(Chaloner & Verdinelli 1995).

**Limits of the idealized diagnostic.** §5.1's closed form requires no linear algebra
and can therefore screen a hundred candidate cadences. With $`J`$ epochs and differential
log-shifts $`\Delta_j`$, separating the pair is noisier than measuring their sum by
$`\sqrt{(J + |g(k)|)/(J - |g(k)|)}`$ with $`g(k) = \sum_j e^{\mathrm{i}k\Delta_j}`$. But
$`\mathrm{Var}_j(\Delta)`$ is only the small-$`k`$ expansion of that, and maximizing it is
not the same as optimizing the design. A cadence aliased to the orbital period samples the two
extreme values of $`\Delta`$ repeatedly: it maximizes the variance, and it leaves
$`|g(k)| = J|\cos(k\,\Delta_{\rm sep}/2)|`$, which returns to $`J`$ at a comb of scales.
`examples/08_forecast.py` measures this on a 13.7 d circular SB2 with eight epochs in hand and
twelve to plan:

| twelve planned nights | sd of $`\Delta v`$ over epochs | blind fraction | 2nd mode $`\sigma`$ | information gain |
|---|---|---|---|---|
| at $`P/2`$ (aliased) | 117.8 km/s | 58% | 0.518 | 243 nats |
| continuing the existing cadence | 115.7 km/s | 56% | 0.106 | 295 nats |
| spread over phase | **99.3 km/s** | **33%** | **0.071** | **375 nats** |

The aliased plan is best in the column the §5.1 expansion would maximize and worst in every
other one. The exact covariance gives the ranking; the closed form explains it and screens
candidates.

**What is not forecastable.** The covariance of the orbit cannot be forecast. Its Fisher
information depends on $`\partial(\text{model})/\partial v \propto \ell_i d_i'`$, the derivative
of the component spectrum, so an error bar on $`K_2`$ requires the line depths, which have not
been measured. albireo therefore forecasts the spectra, and does not forecast the orbit against
an assumed template.

---

## 6. SB1 + faint companion mode ($`K_2`$ scan)

This is the dormant-compact-object workflow. Given an SB1 solution (fixed $`P_{\rm orb}, e, \omega,
T_{\rm p}, K_1`$; primary spectrum either fixed from a single-component fit or left free), a grid
of trial $`K_2`$ (optionally × light fraction $`\ell_2`$) is scanned. For each trial, the secondary
deviation spectrum $`d_2`$ is a linear component and is marginalized analytically, so the detection
statistic

```math
D(K_2) = 2\left[\log p(y \,|\, K_2) - \log p(y \,|\, \text{no companion})\right]
```

costs one linear solve per grid point. This is the matched filter marginalized over the unknown
companion spectrum. It is more sensitive than a CCF grid search with an assumed template, and it
returns the recovered companion spectrum $`\hat d_2`$ with its covariance at the peak. Because
$`d_2`$'s prior scale enters, $`D`$ is calibrated empirically by injection–recovery (the same
simulator) rather than by an asymptotic $`\chi^2`$ claim (§6.2).

### 6.1 Marginalizing $`K_1`$

Holding $`K_1`$ at the SB1 value conditions the scan on a number that has an error bar,
and the resulting bias is not confined to $`K_1`$. Unremoved primary signal is coherent across
epochs, and the companion's free spectrum is the only component that can absorb it. The
symptom reported throughout the literature is spurious structure in the recovered secondary.
The less often reported symptom is that $`D`$ increases at the same time, so the artifact
appears as a stronger detection. Measured in benchmarks.md, a $`K_1`$ 10% high tripled $`D`$
and lowered the correlation of the companion's recovered line pattern with the injected one
from 0.96 to 0.49.

Integrating $`K_1`$ out removes the conditioning. With a Gaussian prior $`K_1 \sim
\mathcal{N}(\mu_1, \sigma_1^2)`$, both models are marginalized over the same prior,

```math
D(K_2) = 2\left[\log \sum_a w_a\, p(y \,|\, K_1^{(a)}, K_2)
              - \log \sum_a w_a\, p(y \,|\, K_1^{(a)}, \text{no companion})\right],
```

with $`\{K_1^{(a)}, w_a\}`$ a Gauss–Hermite rule, $`K_1^{(a)} = \mu_1 + \sqrt2\,\sigma_1 x_a`$ and
$`w_a = \tilde w_a/\sqrt\pi`$, exact for polynomials of degree $`\le 2n-1`$, and the same
quadrature family the LSF's $`h_3`$ already uses (§1.3). Using the same prior in numerator and
denominator keeps $`D`$ a ratio of two marginal likelihoods. The cost is a factor $`n`$ in
solves, so the scan is evaluated as one batched `lax.map` over the $`(K_1, K_2)`$ grid.

The recovered spectra at the peak remain conditional on the best node
($`\hat K_1 = \arg\max_a \log p(y | K_1^{(a)}, \hat K_2)`$), a profile rather than a marginal.
There is no closed form for the $`K_1`$-marginalized spectrum, and averaging the nodes'
spectra would blur the lines instead of widening their error bars.

### 6.2 Calibrating $`D`$

$`D`$ has no closed-form null distribution. Wilks' theorem does not apply, because the companion
is a boundary hypothesis whose nuisance parameter is a prior-regularized function, so the
effective degrees of freedom depend on $`(\tau_2, \eta_2)`$, on the epoch sampling, and on the
masks. albireo therefore measures the distribution by parametric bootstrap through the observed
data's own operators. The fluxes enter only through $`z = y - r(R\mathbf 1)`$, so the draw

```math
z'_j = r_j \odot \big(R_j B_j \textstyle\sum_i \ell_{ij} T(\delta_{ij}) d_i\big) + n_j,
\qquad n_j \sim \mathcal N(0, W_j^{-1}),
```

reuses every operator, weight and mask and costs one forward apply per trial
(`forward.with_data`, `simulate.resimulate`). Scanning $`N`$ such draws with no companion gives
the null distribution of $`\max_{K_2} D`$, the maximum being the statistic a search
reports. Repeating with a companion injected at a ladder of $`\ell_2`$ gives
completeness, and the crossing at 95% is the quoted limit.

Two properties are enforced. The threshold is the smallest $`D`$ whose
estimated false-alarm probability $`(1 + \#\{{\rm null} \ge D\})/(N+1)`$ is within budget, so
the realized null exceedance never exceeds the nominal rate. An interpolating sample
quantile does not have that property and errs in the anti-conservative direction. No FAP
below $`1/(N+1)`$ is reported, because with finitely many trials an absence of comparable null
values is evidence for a small rate rather than for a zero rate.

The procedure does not check the model. By default the trials are drawn at the $`K_1`$,
orbit, light fractions, noise model and templates the scan assumes, so the threshold is
self-consistent with those assumptions and insensitive to their being wrong. The procedure
is therefore used with §6.1.

Four options draw the trials from a model other than the one the scan assumes, while the
scan itself is unchanged (`calibrate.detection_limit`, `draw_*` and `k2_true`):

* the injected $`K_2`$ is drawn uniformly from an interval, so that a companion falls
  between the trial values of the scan as a real companion does;
* the injected $`K_1`$ is drawn from $`\mathcal N(K_1, \sigma_{\rm draw}^2)`$ in every
  trial, the companion-free ones included, so that the threshold includes the peaks that an
  error of $`K_1`$ produces;
* the noise is drawn with the standard deviation $`\alpha W_j^{-1/2}`$ and a lag-one AR(1)
  coefficient $`\phi`$ of its own (§1.4, §1.4a), for data whose quoted errors are wrong or
  whose noise is correlated, while the scan keeps $`W_j`$;
* the injected primary (and telluric and nebular) spectra are drawn in each trial from the
  conditional posterior of the no-companion fit, $`d \sim \mathcal N(\hat d, \Sigma)`$
  (§3.3), instead of being set to $`\hat d`$.

The last concerns a property of the bootstrap itself. $`\hat d`$ is the posterior mean,
shrunk toward the prior, so data drawn from it hold less structure than the observed data
at the scales the prior penalizes, and a model with one more free component can recover
part of what the shrinkage removed. Under the model, the spectrum of the star given the
data is distributed as the posterior, so data drawn from a posterior draw are replicate
observations of the same star (a posterior predictive draw). Whether this removes a
particular offset is measured, not assumed (`docs/benchmarks.md`, Gaia DR4).

A dataset can state the trials its data call for (`calibration_draws`), and the defaults
of these options then follow it. A Gaia DR4 dataset (`gaia_dr4.GaiaDR4Dataset`) calls for
the noise measured on DR4 spectra and posterior templates, the one combination tried that
gave a null of the right size on SB1 control sources; on any other dataset the defaults
draw the trials the scan assumes.

Every trial also records the trial $`K_2`$ at its maximum, $`\hat K_2`$. An injected trial
is localized when it is detected and $`|\hat K_2 - K_2^{\rm inj}| \le \Delta`$, with
$`\Delta`$ fixed before the trials are run. The default is the larger of the largest step of
the $`K_2`$ grid and the largest LSF width; since the companion's velocity is
$`-K_2 f(t)`$ with $`|f| \le 1 + e`$, an error $`\Delta`$ moves its lines by at most about
one LSF width. Detection and localization are reported separately, because a peak at the
wrong semi-amplitude detects something other than the companion that was injected.
Completeness and localization are binomial counts over the trials of a rung, at a given
threshold, and are reported with two-sided Clopper-Pearson intervals; the uncertainty of
the threshold itself, estimated from $`N`$ companion-free trials, is not included. The
false-alarm probability of a value $`D`$ has the interval of the count of companion-free
peaks at or above it. With no such peak its upper end at level $`\gamma`$ is
$`1 - ((1-\gamma)/2)^{1/N}`$, about $`3.7/N`$ at 95%.

Implementation notes (`albireo.scan.k2_scan`): the no-companion model is the
single-component fit with $`\ell_1 = 1`$ and the primary's prior, and the companion's light
fraction $`\ell_2`$ must be chosen explicitly (§5.2: the observable is $`\ell_2 d_2`$).
Because both log-marginals include their $`\tfrac12\log\det`$ Occam terms, the extra
marginalized component lowers the likelihood unless coherent signal compensates for it. On a
companion-free dataset $`D(K_2)`$ is negative at every trial (measured in the closed-loop
test), which is the expected baseline for the empirical calibration. One caveat is
inherited from §5.1. At small $`\ell_2`$ the companion's smooth envelope (continuum level,
mean line blanketing) is prior-dominated, since an error $`\Delta`$ in the bright primary's
envelope maps to $`-(\ell_1/\ell_2)\Delta`$ in the companion, an amplification of ~10 at
$`\ell_2 = 0.1`$. The recovered $`\hat d_2`$ therefore gives the companion's line pattern but
not a reliable absolute depth scale, unless eclipses or photometry constrain the envelope.

---

## 7. Joint inference over θ

### 7.1 The marginal posterior and its static computation graph

*Implementation note. The bandwidth budget and its guard keep the compiled computation
valid; they do not change the posterior inside the budget.*

With the spectra marginalized (§3), inference over the nonlinear parameters is ordinary
low-dimensional Bayes: $`p(\theta \mid y) \propto p(y \mid \theta)\, p(\theta)`$, where every
$`\theta`$-evaluation rebuilds only the shifts $`\delta_{ij}(\theta)`$ (Kepler velocities → §1.2
frame composition) and reuses every static operator. Under `jax.jit` the solver bandwidth
must be independent of $`\theta`$, so the probing/factorization pipeline is built once for a
declared velocity budget $`v_{\rm rel}^{\max}`$:

```math
b_{\rm bound} = \left\lceil \xi(v_{\rm rel}^{\max})/\Delta x \right\rceil + 1 + 2r_B + s_R,
```

with $`r_B`$ the LSF kernel radius and $`s_R`$ the rebin row support (§4.1). Probing with any
$`b \ge b_{\rm true}`$ is exact, so the bound affects run time and not accuracy. The failure mode
is an underestimate: comb probing then aliases band entries and the likelihood is silently
wrong. The sampler is therefore protected by a bandwidth guard: the numpyro model
computes the realized $`\max_{j,i,i'} |\delta_{ij} - \delta_{i'j}|`$ and adds a $`-\infty`$
factor whenever it exceeds the budget implied by $`b_{\rm bound}`$. A prior wider than the
budget slows mixing near the boundary but cannot corrupt the posterior.

### 7.2 Parameterization

The sampled sites are $`P`$, $`T_{\rm conj}`$, $`(\sqrt{e}\cos\omega, \sqrt{e}\sin\omega)`$, and
$`K_i`$ (γ ≡ 0 by §5.3). The $`\sqrt{e}`$-pair is smooth through $`e = 0`$, where $`\omega`$
and $`T_{\rm peri}`$ are undefined, and a uniform prior on the unit disk maps to
$`e \sim \mathcal{U}(0,1)`$, $`\omega \sim \mathcal{U}(-\pi,\pi)`$. The disk constraint enters
as a $`-\infty`$ factor with $`e`$ clipped at $`e_{\max} = 0.95`$ (the Kepler solver's verified
range) before the solve, so out-of-support proposals stay finite and rejectable. The single
non-smooth point is the origin $`\sqrt{e}\cos\omega = \sqrt{e}\sin\omega = 0`$ (an
`arctan2` branch point of measure zero). Circular-orbit initializations should be slightly
off it. $`T_{\rm conj}`$ (the §1.2 convention $`\nu + \omega = \pi/2`$) replaces $`T_{\rm peri}`$,
which becomes degenerate with $`\omega`$ as $`e \to 0`$.

One caveat concerns smoothness. With linear (2-tap) shift interpolation, $`A(\theta)`$ is
piecewise-linear in each shift, so $`\log p(y\mid\theta)`$ is piecewise-$`C^1`$ in the
velocities with derivative kinks where a shift crosses an integer pixel. On an oversampled
model grid the kink amplitudes are set by sub-pixel spectral curvature and are far below
the posterior scale. NUTS (Hoffman & Gelman 2014) treats them as it treats any
leapfrog-scale roughness. A 4-tap cubic kernel would be the smoother alternative for a dataset
sensitive to them; it is not implemented (§1.1).

### 7.3 Hyperparameters: ML-II by default

The prior scales $`(\tau_i, \eta_i)`$ control the part of spectrum space the data
cannot constrain (§5.1: sub-LSF modes, low-$`k`$ anchoring), so they must be chosen
explicitly. Because the spectra are already integrated out,
maximizing the marginal posterior jointly over $`(\theta, \log\tau, \log\eta)`$ is ML-II
or empirical Bayes (up to weak hyperpriors that keep the optimization proper). The MAP
pipeline does this with L-BFGS in numpyro's unconstrained space. NUTS then runs with the
hyperparameters conditioned at their ML-II values (default), or samples them, trading the
usual mild underestimation of hyperparameter uncertainty for extra
dimensions. Both are supported, and the choice is recorded in the fit metadata. The marginal
likelihood already contains the $`\tfrac12\log\det\boldsymbol\Lambda_p`$ Occam term, so ML-II
is well-posed: $`\tau \to \infty`$ is penalized by data misfit, $`\tau \to 0`$ by the
determinant.

### 7.4 Posterior spectra

The posterior is
$`p(d \mid y) = \int p(d \mid y, \theta)\, p(\theta \mid y)\, d\theta`$, a mixture of the
§3.3 conditional Gaussians over posterior $`\theta`$ draws. Draws propagate orbital
uncertainty into the spectra. The pointwise bands from a single $`\hat\theta`$ (§3.3) are the
conditional uncertainty only. Both are exposed and documented as different objects.

### 7.5 Realism extensions in θ

**Hierarchical SB3.** A triple is two nested Keplerians: inner pair (A, B) and the
outer orbit of their center of mass against the tertiary C,

```math
v_A = v^{\rm in}(t;\, \omega_{\rm in}, K_1) + v^{\rm out}(t;\, \omega_{\rm out}, K_{AB}),
\qquad
v_B = v^{\rm in}(t;\, \omega_{\rm in} + \pi, K_2) + v^{\rm out}(t;\, \omega_{\rm out}, K_{AB}),
```
```math
v_C = v^{\rm out}(t;\, \omega_{\rm out} + \pi, K_C),
```

with the light-time effect across the outer orbit neglected (a v2 extension; relevant only for
$`P_{\rm out}`$ measured to seconds). The sites are the five outer analogues
(`period_out`, `t_conj_out`, `secosw_out`, `sesinw_out`, `k_out` $`= (K_{AB}, K_C)`$),
with the same $`\sqrt{e}`$-disk parameterization and constraint and the outer conjunction
convention applied to the inner pair's center of mass. The tertiary is one more linear
component. Nothing downstream changes.

**Per-epoch light fractions.** $`\ell_{ij}`$ enters $`\mathbf{A}(\theta)`$ linearly
(§1.3), so a `light` site ($`(n_{\rm stellar},)`$ constant or
$`(J, n_{\rm stellar})`$ per-epoch, rows on the simplex via Dirichlet priors) swaps into
the static graph like the shifts. The eclipse light variation of §5.2 becomes an
inferred quantity. The likelihood is smooth (quadratic in $`\ell`$ per epoch before
marginalization), so MAP and NUTS apply unchanged.

**LSF widths.** A Gaussian kernel's values at fixed integer offsets are smooth in
$`\sigma`$, so `lsf_sigma` is traced. There is one width per un-anchored instrument, and one
per LSF anchor for an instrument built with `lsf_anchors_angstrom`, where the traced
per-anchor bank is re-interpolated through the same static tables the build used. The kernel
radius is fixed at build time by the construction-time widths, which therefore become
strict per-entry upper bounds. A realized $`\sigma`$ above them would be silently truncated
by the fixed radius, so the model rejects it with a $`-\infty`$ factor (the same guard as
for the bandwidth budget, §7.1). The identifiability caveat of §5.4, refined by §1.3,
applies: absolute widths require one anchored reference instrument,
and fitted per-anchor profiles are diagnostics rather than measurements. The asymmetry
site ``lsf_h3`` follows the same pattern (per-anchor Gauss–Hermite $`h_3`$ for
anchored instruments only, the static radius unchanged, clipped and guarded at
$`|h_3| \le 0.2`$), with the stricter identifiability caveat of §1.3.

**Per-epoch response.** The multiplicative response enters the
likelihood in three places: the target, $`z_j = y_j - r_j \odot (\mathbf{R}\mathbf{1})`$;
the sandwich weights, since $`\mathbf{A}_j = \mathrm{diag}(r_j)\mathbf{R}_j\mathbf{B}_j\cdots`$
folds $`r_j^2`$ into $`\mathbf{A}^\top W \mathbf{A}`$; and the right-hand side through
$`r_j z_j`$. A `response` swap is therefore not a pure operator swap like the shifts. It is
nonetheless cheap, because $`\mathbf{R}\mathbf{1}`$ (the rebinned unit continuum, stored per
group) is response-independent:

```math
z^{\rm new}_j \;=\; z^{\rm old}_j + \left(r^{\rm old}_j - r^{\rm new}_j\right) \odot \mathbf{R}\mathbf{1}
```

rebuilds the target exactly without storing the raw fluxes (re-masking keeps zero-weight
pixels at exactly zero, so ``0·nan`` cannot occur), while the
$`\sum \log w`$ term is unchanged, since the noise applies to the data rather than to
response-divided data. `response` is a θ site, $`(n_{\rm coef},)`$ shared or
$`(J, n_{\rm coef})`$ per-epoch, with $`r = 1 + \sum_m c_m T_m(x)`$ on each group's native
abscissa. Identifiability follows §5's response row, refined by measurement: the
epoch-to-epoch differences of the coefficients are well constrained (closed loop:
recovered to $`\sim 10^{-3}`$ against injected $`3\times 10^{-2}`$). The epoch-shared
mode is degenerate with the components' broad features and is returned at its zero-centered
prior rather than at the injected value. The order should be kept low and the priors tight. The
common mode is a normalization convention rather than a measurement.

### 7.6 Free per-epoch velocities (the RV table)

In this diagnostic mode the Keplerian is replaced by a `velocity` site of shape
$`(n_{\rm stellar}, n_{\rm epochs})`$, so each epoch's velocity is a free parameter. The
resulting table is the product most binary-star work reports, the quantity users of
cross-correlation codes work with, and, because a Keplerian is a strong constraint, the model
check for §7.

**Identifiability: one arbitrary zero point per component.** With no orbit coupling the
components, component $`i`$'s deviation spectrum $`d_i`$ is free, so translating it
absorbs a constant added to that component's shifts and the likelihood is unchanged:

```math
T(\delta_{ij} + \Delta_i)\, d_i \;=\; T(\delta_{ij})\, \big[T(\Delta_i)\, d_i\big].
```

This is $`\gamma`$ (§5.3) once per star rather than once in total. The equality is
exact for whole-pixel $`\Delta_i`$. For fractional ones the linear-interpolation shift
operator blurs slightly as well as translating, so the likelihood is left with a weak
preference that is a property of the operator, not of the data. A one-pixel common shift of
one component was measured to change the log-likelihood by $`4\times10^{-9}`$ in relative
terms, and a 0.1-pixel one by 7.3 nats. An uncentered table would therefore have its
absolute level set by interpolation error.

albireo removes the zero points in pixel space, where the removal is exact.
With $`\xi = \mathrm{artanh}(v/c)`$ (§1.1, chosen so shifts compose and invert
exactly) a constant pixel offset is relativistic velocity addition, not ordinary
addition, so

```math
\tilde\delta_{ij} = \frac{\xi(v_{ij})}{\Delta x}
  - \frac{1}{N}\sum_{j'} \frac{\xi(v_{ij'})}{\Delta x},
\qquad
v^{\rm rel}_{ij} = c \tanh\!\big(\tilde\delta_{ij}\,\Delta x\big)
```

is exactly invariant under $`v_{ij} \mapsto v_{ij} \oplus u_i`$, while centering the
velocities would be right only to $`O(v^2/c^2)`$.

**Identified and unidentified quantities.** Each component's velocity variation, and hence its
semi-amplitude, and every epoch-to-epoch difference are identified. So is the slope of
$`v_2`$ against $`v_1`$, which is $`-K_2/K_1`$: the Wilson mass ratio is a slope and is therefore
unaffected by both zero points. The systemic velocity and either star's absolute velocity are not
identified, and must be measured afterwards from the disentangled spectra as §5.3 prescribes.

**Uncertainties need the same projection.** Each zero point is an exactly flat likelihood
direction, so its posterior width is the prior width, which every epoch's marginal variance
includes. On the velocity-table fixture the raw Laplace diagonal returns
$`120/\sqrt{10} = 37.95`$
km/s on every entry, against a per-epoch error of 0.059 km/s. Projecting each
component's mean out of the covariance leaves exactly $`n_{\rm stellar}`$ null directions
and gives the identified errors. Posterior samples of the `velocity_rel` deterministic
need no projection.

**The mode needs a warm start.** From a cold start with every epoch at one velocity the
components are indistinguishable, and the optimizer converges to a wrong basin, at a
potential far worse than the warm-started one, so the failure is detectable.
The intended workflow is to fit a Keplerian first, then free the velocities
and difference the two tables (both centered, differenced in pixel space so the zero
points cancel exactly). Structured residuals, phase-correlated or with one outlying epoch,
indicate a wrong period, an unseen third body, or line-profile variability.

---

## 8. Traceability: claims and their tests

*Implementation note. The test that checks each claim of the sections above.*

| Claim | Test |
|---|---|
| $`\mathbf{T}, \mathbf{R}`$ are exact adjoint pairs | inner-product identity vs. `jax.linear_transpose`, float64, rtol $`10^{-12}`$ |
| shift gradient correct | `jax.grad` vs. central finite differences at non-integer shifts |
| shift is linear, interior-exact on constants, sum-preserving | direct assertions |
| relativistic shifts compose/invert exactly | $`\xi(-v) = -\xi(v)`$; round-trip shift |
| rebin conserves flux | $`\sum \Delta\lambda_{\rm out} f_{\rm out} = \sum \Delta\lambda_{\rm in} f_{\rm in}`$ on covered ranges |
| marginal likelihood correct | brute-force dense Gaussian marginalization on tiny problems, rtol $`10^{-10}`$ |
| conditional spectra + covariance correct | closed-loop recovery on simulated data; whitened residual $`z`$-scores $`\sim \mathcal{N}(0,1)`$ |
| posterior calibration | SBC / coverage on injections (`scripts/m3_coverage.py`, results in benchmarks.md) |
| degeneracy analysis (§5.1) | measured posterior variance of difference modes vs. $`\lambda_-(k)^{-1}`$ prediction |
| θ-path equals fixed-parameter path (§7.1) | jitted `MarginalOrbitModel.log_likelihood` vs. `build_problem` + `marginal_loglikelihood`, rtol $`10^{-12}`$ |
| θ-gradients correct through probing + Cholesky | `jax.grad` vs. central finite differences per site, rtol $`10^{-4}`$ |
| bandwidth guard (§7.1) | out-of-budget orbit ⇒ non-finite model log-density; in-budget ⇒ finite |
| velocity conventions match the simulator | `orbit_velocities(θ)` ≡ `OrbitParams.component_velocities` |
| ML-II sanity (§7.3) | MAP over (θ, log τ, log η) recovers K's and sane hyperscales |
| **Joint-inference acceptance test**: $`K_1, K_2`$ to <1% with valid posteriors | closed-loop NUTS: posterior means within 1%, injected values in central 95%, zero divergences |
| light/LSF θ-paths equal fresh builds (§7.5) | `with_light_fractions` / `with_lsf` vs. `build_problem` at matched kernel radius, rtol $`10^{-12}`$; FD gradients through both sites |
| response θ-path equals fresh builds (§7.5) | `with_response` vs. `build_problem(response_coeffs=...)`: `r` bitwise, marginal rtol $`10^{-12}`$; FD gradients; replace-not-compound; masked pixels inert |
| **Response acceptance test**: per-epoch response closed loop | difference-mode coefficients to $`5\times10^{-3}`$ against injected $`3\times10^{-2}`$; K's <1%; common mode prior-dominated (asserted at prior scale, not at the injected value) |
| AR(1) chain closed forms exact (§1.4a) | marginal vs. dense brute force under the correlated covariance (chain correlation built independently and LAPACK-inverted) with masked gaps ($`\rho = \phi^{g}`$) and jitter composed, rtol $`10^{-10}`$; FD gradients, including at $`\phi = 0`$ (the `pow` nan-gradient case); $`\phi = 0`$ ≡ diagonal model |
| **Correlated-noise acceptance test**: correlated closed loop | injected $`\phi = 0.45`$ and ivar scale error $`\alpha = 1.5`$ recovered ($`\pm 0.05`$, $`\pm 5\%`$) jointly with K's <1%; chain whitener removes the lag-1 autocorrelation the diagonal whitener leaves ($`\approx\phi`$ vs $`\approx 0`$), while both report unit scale |
| correlated band assembly (§4.5a) | band $`=`$ probe on the gapped+jittered fixture (loglike rtol $`10^{-12}`$, `validate` operator check); $`\partial/\partial\phi`$ band $`=`$ probe to $`10^{-9}`$; `epoch_chunk` batching invariant (the AR weight tuple pads and slices together); the dense gold test runs the band path |
| SB3 velocity law (§7.5) | `orbit_velocities` with outer sites ≡ manually composed nested Keplerians, atol $`10^{-12}`$ |
| LSF bound + outer-disk guards | width above build bound / outer $`e > e_{\max}`$ ⇒ non-finite model log-density |
| telluric constant exchange (§5.4) | closed loop: the two $`k=0`$ offsets cancel in the light-weighted sum to $`<5\times10^{-3}`$ |
| **Realism acceptance tests**: closed loop per realism feature | telluric joint MAP; SB3 MAP (inner and outer $`K`$'s <2%); per-epoch light inferred (ℓ rms <0.01, components individually recovered); LSF width vs. reference instrument <3%; $`K_2`$ scan (peak at the injected value, negative $`D`$ under null) |
| TODCOR identities (§10.2) | free-amplitude surface $`=`$ Zucker & Mazeh's symmetric $`R^2`$, fixed-ratio/free-scale surface $`=`$ their $`R^2(s_1, s_2; \alpha)`$, held-fraction surface $`=`$ the pinned least squares, each to $`10^{-10}`$ against a NumPy transcription on a uniform-weight grid epoch |
| **Velocity acceptance test**: velocities and calibrated errors (§10.1, §10.4) | simulated SB2 through LSF, rebin, cosmic-ray hits, gaps and barycentric motion: every velocity within $`5\sigma`$, rms $`<0.1`$ km/s, pull rms in $`[0.6, 1.6]`$; both frames agree; mixed instruments; one and three components; free and global light fractions recover the injected ones; profiled $`=`$ ivar errors $`\times\sqrt{\chi^2_\nu}`$ |
| zero points and flags (§10.4, §10.5) | a template offset composes relativistically to $`10^{-9}`$; an unknown offset is reported as differential; twin stars at one velocity are flagged blended and at 120 km/s are not; a minimum at the range edge is flagged; a continuum offset is absorbed by the nuisance and biases the light without it |
| orbit from the table (§10.6) | injected $`P, e, \omega, K_1, K_2, \gamma`$ recovered from a noisy table within $`3\sigma`$; `predict` $`\equiv`$ `orbit_velocities(to_theta())` $`+ \gamma`$; per-component $`\gamma`$ recovers offset zero points while a forced shared one corrupts $`K`$; the periodogram finds $`P`$ to 1% |

Each claim in the table is covered by the test named beside it. Strategies B and C (§4.3,
§4.4), the batching over chunks and systems of §4.2, and the cubic shift kernel of §1.1 and
§7.2 were considered and are not implemented.

## 9. Stellar labels from disentangled components

Sections 1 to 8 return component spectra. This section gives the forward model that turns
one of those into four labels ($`T_{\mathrm{eff}}`$, $`\log g`$, [M/H], $`v\sin i`$) against a
published synthetic grid, so the component can be rendered as a template for epoch radial
velocities elsewhere. It is implemented in `albireo.library` (grids and their interpolation)
and `albireo.match` (the fit).

The scope is narrow, and §9.6 states the accuracy it requires. This mode is not an atmospheric
analysis. `albireo.handoff` remains the interface to GSSP, iSpec, Korg.jl and PySME for anything
needing abundances or bespoke synthesis.

### 9.1 Relation of a disentangled component to the stellar spectrum

Write $`s_i`$ for star $`i`$'s own-continuum normalized spectrum and $`t_i = s_i - 1`$ for its
deviation. The observed composite, in the system's continuum, is

```math
F(\lambda) = 1 + \sum_i w_i(\lambda)\, t_i(\lambda), \qquad \sum_i w_i(\lambda) = 1,
```

with $`w_i`$ the true, wavelength-dependent continuum light fraction. The §1.3 model instead fits

```math
F(\lambda) = 1 + \sum_i \ell^0_i \, d_i(\lambda)
```

with $`\ell^0`$ assumed and constant. Equating the two, the disentangler recovers

```math
\hat d_i \;=\; \frac{w_i(\lambda)}{\ell^0_i}\; t_i \;+\; n_i ,
```

where $`n_i`$ collects the null-space contamination of §5.1: the $`\eta`$-anchored $`k=0`$ constant
and the low-$`k`$ exchange modes, which are additive and confined to the continuum.

Three consequences determine the design:

1. Only the ratio $`w_i/\ell^0_i`$ is identified, not $`w_i`$ alone, which is the exact
   $`(\ell, d) \to (\ell/\alpha, \alpha d)`$ degeneracy of §5.2. An error in the assumed
   $`\ell^0`$ rescales every line depth, which is indistinguishable from a change in
   $`T_{\mathrm{eff}}`$ unless the fit has another parameter that can absorb it.
2. $`n_i`$ is additive, so the nuisance absorbing it must be additive too. A multiplicative
   continuum polynomial is identically zero wherever $`t_i`$ is zero, which is where
   $`n_i`$ is confined, so the polynomial cannot represent it.
3. The light fractions' wavelength dependence contains the light-ratio information. A
   wavelength-independent dilution factor discards it.

### 9.2 The forward model

Per star, on the model grid of §1.1, with labels $`\phi_i = (T_i, g_i, Z, \varsigma_i, v_i)`$
and one shared dilution scalar per companion:

```math
\begin{aligned}
(N_i, \ln C_i) &= \mathcal{I}_i(T_i, g_i, Z) && \text{grid interpolation (§9.3)}
\\ t_i &= N_i - 1
\\ t_i' &= K_{\mathrm{rot}}(\varsigma_i) \star K_{\mathrm{macro}} \star t_i && \text{intrinsic broadening}
\\ t_i'' &= B\, t_i' && \text{instrument profile, matched mode only}
\\ t_i''' &= T(\xi(v_i)/\Delta)\, t_i'' && \text{Doppler shift (§1.1)}
\\ w_i &= \frac{A_i\, e^{\ln C_i}}{\sum_j A_j\, e^{\ln C_j}}, \quad A_1 = 1,\; A_i = r_i^2 && \text{dilution}
\\ m_i &= \frac{w_i}{\ell^0_i}\, t_i''' \;+\; \sum_{m=0}^{M} a_{im} T_m(\tilde x) && \text{additive nuisance}
\end{aligned}
```

The dilution line contains the light-ratio information. Written as a softmax over
$`\ln C_i + \ln A_i`$, it enforces $`\sum_i w_i(\lambda) = 1`$ at every pixel by construction,
with no constraint site and no penalty term, and its wavelength dependence comes from the
grids' own continua rather than from a fitted polynomial. This is GSSP's `gssp_binary`
parameterization (Tkachenko 2015). Treating the dilution as wavelength-independent instead
was measured there to change a secondary's $`T_{\mathrm{eff}}`$ by 275 K. The single-component
fallback replaces the softmax with one free scalar per component, which is `gssp_single`,
and is strictly weaker.

$`a_{i0}`$ is the unconstrained $`k=0`$ zero point of §5.1. It is fitted and reported, because
a large fitted value indicates that the disentangling zero point was biased.

**Rotational broadening.** $`K_{\mathrm{rot}}`$ is the Gray (2005) limb-darkened profile,
integrated over each pixel rather than point-sampled. The profile has a square-root edge, so
point sampling produces a kink of unbounded slope wherever the support boundary crosses a pixel.
The pixel integral is $`C^1`$ in $`v\sin i`$ because $`g(\pm 1) = 0`$, as L-BFGS and NUTS
require. It is not $`C^2`$ at half-integer $`v\sin i/\Delta v`$, where the edge coincides with a
pixel boundary and that tap acquires a $`|\delta|^{3/2}`$ term. Both properties are checked in
`tests/test_operators.py`.

**Comparison at native resolution.** $`\hat d`$ is only approximately the
intrinsic spectrum: §1.3 applies the LSF inside the epoch model, so $`\hat d`$ is a regularized
partial deconvolution, faithful where the data had signal and shrunk toward zero where the
smoothness prior dominated. This argues for convolving both sides once with the declared $`B`$
and comparing in the space the data constrained, as `compare="matched"` does.

Convolving the residuals, however, correlates them over the kernel width, while the
likelihood of §9.1 stays diagonal.
For a unit-sum kernel $`k`$ the resulting over-count is

```math
\frac{\chi^2_{\text{matched}}}{\chi^2_{\text{native}}} \;\approx\; \Big(\sum_p k_p^2\Big)^{-1},
```

the usual effective-sample-size factor. On AI Phe (HARPS, $`R = 115{,}000`$, $`\Delta v = 0.8`$
km s$`^{-1}`$, so $`\sigma_{\mathrm{LSF}} = 1.38`$ px) that predicts 4.91 and the fit measured
4.26, which accounts for the difference between the two modes. A mis-specified likelihood
inflates $`\chi^2`$ and is also absorbed by $`v\sin i`$: both components went to the floor of
their prior (0.14 and 0.46 km s$`^{-1}`$), where the native mode returned 2.2 km s$`^{-1}`$ for
both. The default is therefore `"native"`. `"matched"` is retained, and becomes appropriate
only once a residual-covariance model represents the correlation it creates.

The closed-loop test does not distinguish the two modes: its injected rows do not
pass through an LSF or a disentangling, so they are intrinsic spectra and both modes recover
them. Only real data that have been disentangled separate the two. The LSF
width is not fitted here in either mode, since the identifiability argument of §1.3
applies. When a star's library declares its own resolving power, `"matched"` convolves that
star's template with the quadrature width of §9.2a rather than with $`B`$, while $`\hat d`$
is still convolved with $`B`$. Both comparisons against $`\hat d`$ are superseded for label
fitting by the epoch comparison of §9.2a, which is the default of `Fit.match_labels`.

### 9.2a Comparing in the epoch space

The two modes of §9.2 compare the template with $`\hat d`$ under a diagonal likelihood. This
subsection derives the comparison that the disentangling's own statistics make exact and
gives the reasons the alternatives were rejected. The measurements are in the research notes
`d65_label_likelihoods.md` and `d65_converged_labels.md` (in the repository under
`internal/research/2026-09-09-gaia-rvs-benchmark/`, as are the other notes §9 cites).
They use twelve simulated Gaia RVS SB2 products, and an orbit-tier product for each of their
eleven systems, rebuilt at their archived MAP.

**The identity.** Hold the orbit, the declared light fractions $`\ell^0`$, the LSF, the
smoothness hyperparameters and the noise model at the disentangling's MAP. Write $`z`$ for the
stacked epoch data in deviation space, $`W`$ for its noise precision (diagonal, or the AR(1)
chain precision of §1.4a, jitter included), $`A`$ for the stacked operator of §1.4, which
includes $`\ell^0`$, and $`\Lambda`$ for the smoothness prior of §2. With

```math
G = A^\top W A, \qquad h = A^\top W z, \qquad P = \Lambda + G, \qquad \hat d = P^{-1} h ,
```

the chi-square of stacked template rows $`m`$ against the epoch spectra is

```math
L_{\mathrm{data}}(m) = \lVert z - A m \rVert_W^2 = z^\top W z - 2\, m^\top h + m^\top G\, m .
```

This is an identity of the Gaussian quadratic form: $`W`$ is the precision the disentangling
applies, so $`L_{\mathrm{data}}`$ is exact for AR(1) noise as for white noise. It needs
$`h`$, $`z^\top W z`$ and the band of $`G`$, which the disentangling already forms (§4.5, with
a null prior), so one evaluation is one band product. `Fit.epoch_statistics` builds them and
`EpochStatistics` stores them. On the benchmark products, $`L_{\mathrm{data}}`$
through the band agreed to at most $`8.5\times10^{-14}`$ relative with a dense per-epoch AR(1)
brute force that shares no assembly with it. A telluric or nebular row is held at its posterior
mean: $`A_e \hat d_e`$ is subtracted from $`z`$ before $`h`$ and $`z^\top W z`$ are formed,
which with one operator for all rows is $`h_s - G_{se}\hat d_e`$ and the corresponding
correction of $`z^\top W z`$.

**Mis-specification of the comparisons against $`\hat d`$.** Given $`m`$, $`h`$ is Gaussian with
mean $`G m`$ and covariance $`G`$, so $`\hat d = P^{-1}h`$ is Gaussian with mean $`P^{-1}G m`$ and
covariance $`P^{-1} G P^{-1}`$. Its exact chi-square is

```math
(\hat d - P^{-1} G m)^\top \big(P^{-1} G P^{-1}\big)^{-1} (\hat d - P^{-1} G m)
= (h - G m)^\top G^{-1} (h - G m) = L_{\mathrm{data}}(m) - z^\top W z + h^\top G^{-1} h ,
```

on the range of $`G`$ (a direction in its null space changes neither side). The exact likelihood
of $`\hat d`$ is therefore $`L_{\mathrm{data}}`$ up to a constant, and its covariance is dense.
`"native"` replaces that covariance by the pointwise posterior variances, which are not the
sampling covariance and omit the off-diagonal terms. `"matched"` adds the correlation of §9.2.
Converged with the same optimiser, the native comparison returned formal errors too small by a
factor of three to thirty-five and temperatures twice as far from the injected values as
$`L_{\mathrm{data}}`$ (118.6 K against 60.2 K median absolute error). Its largest failures were
on the faint secondaries. Filtering the template instead, comparing $`\hat d`$ with $`M m`$ for
$`M = P^{-1}G`$ under the same diagonal likelihood, left the temperatures unchanged and inflated
the chi-square by a median factor of 2.40 (`d64_coupled_label_fit.md`), since it corrects the
mean and not the covariance.

**Two rejected alternatives.** Taking the template as the prior mean of the component,
$`s = m + \delta`$ with $`\delta \sim \mathcal{N}(0, \Lambda^{-1})`$, gives the marginal
likelihood $`L_{\mathrm{hier}} = L_{\mathrm{data}} - (h - Gm)^\top P^{-1} (h - Gm)`$, whose
curvature in $`m`$ is $`2\,G P^{-1}\Lambda \preceq 2\Lambda`$. The smooth deviation absorbs
any template change that the prior allows. Measured over each prior, this likelihood contained
0.4 to 0.9 percent of $`L_{\mathrm{data}}`$'s information on temperature and gravity and
returned the prior centres. The filtered-and-whitened form
$`L_{W1} = (\hat d - M m)^\top P\, (\hat d - M m) = L_{\mathrm{data}} - L_{\mathrm{hier}}`$ has
the curvature of $`L_{\mathrm{data}}`$ on the modes the data dominate, which contain the label
information. With the declared operator it returned the same temperatures to a median 3.1 K,
at the cost of a block solve per evaluation (`d65_label_likelihoods.md`).

**The declared light cancels.** The label rows scale each template by $`w_i/\ell^0_i`$ (§9.1)
and $`A`$ multiplies row $`i`$ by $`\ell^0_i`$, so $`A m`$ contains $`w_i t_i`$ and
$`L_{\mathrm{data}}`$ does not depend on $`\ell^0`$. Redeclaring
$`\ell^0_i \to c\,\ell^0_i`$ with $`(\tau_i, \eta_i) \to c^2 (\tau_i, \eta_i)`$ left it unchanged
to $`4.9\times10^{-14}`$ relative. The fit measures the light fraction rather than a ratio to
the declaration. In the orbit tier, where the declared light came from a correlation stage,
the median absolute error of the secondary's light fell from the declaration's 0.043 to 0.011,
and the error was lower on ten of eleven products.

**The library's own resolving power.** A synthetic library is already broadened to its
resolving power $`R_{\mathrm{lib}}`$, and $`A`$ applies the whole instrument profile, so a
template drawn from it would be broadened by both. The stellar operator therefore applies only

```math
\sigma_q = \sqrt{\sigma_{\mathrm{inst}}^2 - \sigma_{\mathrm{lib}}^2}, \qquad
\sigma_{\mathrm{lib}} = \frac{c}{R_{\mathrm{lib}}\, 2\sqrt{2\ln 2}} ,
```

read from `SpectralLibrary.resolving_power` (the BOSZ registry entries are at
$`R = 20{,}000`$, $`\sigma_{\mathrm{lib}} = 6.37`$ km/s), while a conditioned telluric or
nebular row keeps the declared profile under which its posterior mean was solved. A library at
or below the instrument's resolving power is rejected, since no convolution sharpens a
template. Without the reduction the operator gave 12.77 km/s where the RVS data have 11.07,
and the fit placed $`v\sin i`$ at the floor of its prior on 6 of 24 components.

**The model grid's own smoothing.** The template also passes through discrete steps on the
model grid of pixel $`\Delta v`$ that the epoch spectra did not undergo, and each smooths it
(§9.5 derives the terms). The steps are the library's box average onto the grid, the pixel
integration of the rotation kernel, the label rows' shift by the frame velocity, the operator's
shift of each epoch, and the model pixel held constant across the rebin onto the native pixels.
Together they add $`\sigma_{\mathrm{grid}}^2 = \tfrac{7}{12}\,\Delta v^2`$ in variance, which
the fit compensates with a lower rotation. `Fit.epoch_statistics` therefore removes it from the
stellar operator as well, by default:

```math
\sigma_{\mathrm{op}}^2 = \sigma_{\mathrm{inst}}^2 - \sigma_{\mathrm{lib}}^2 - \tfrac{7}{12}\,\Delta v^2
= \sigma_q^2 - \tfrac{7}{12}\,\Delta v^2 ,
```

per declared width (per LSF anchor, or per epoch for a per-epoch declaration). It records
$`\sigma_{\mathrm{grid}}^2`$, $`\sigma_q`$ and $`\sigma_{\mathrm{op}}`$ in `EpochStatistics`
(`grid_variance_kms2`, `lsf_sigma_kms`, `operator_sigma_kms`), and `grid_compensation=False`
keeps $`\sigma_q`$. The subtraction uses the mean of each term rather than the phases of the
problem, since the frame shift's phase is itself fitted. Computing the epoch shifts' term from
the operator's own phases changed $`v\sin i`$ by at most 0.12 km/s. Where
$`\sigma_{\mathrm{op}}`$ would fall below half a model pixel, that is where
$`\Delta v > \sqrt{6/5}\,\sigma_q \approx 1.10\,\sigma_q`$, a sampled Gaussian no longer
realises its variance. The width is then floored at $`\Delta v/2`$ (or at $`\sigma_q`$, when
that is narrower) and a warning gives the grid spacing that avoids the floor. With the LSF
narrowed to 3 km/s on the 4.63 km/s grid, the floor removed 4.4 of the 12.5 km$`^2`$ s$`^{-2}`$
and $`v\sin i`$ rose only from 7.16 to 8.23 km/s for a star at 11. A warning is also issued for
a grid with $`\sigma_q < \Delta v`$ that is not floored, since the compensated kernel is then
below 0.65 pixel. On the closed-loop fixture of `tests/test_pipeline.py` (native pixel
4.63 km/s, LSF $`\sigma = 5.5`$ km/s, an intrinsic library, $`v\sin i = 11`$ km/s injected),
with the orbit fixed at the injected values, the uncompensated comparison returned 7.37 km/s and
the compensated one 10.08. Over five noise draws the mean errors were $`-3.02`$ and $`-0.24`$
km/s, and end to end through the pipeline they returned 6.91 and 9.82 km/s, with the
temperatures, gravities, metallicities, light fractions, semi-amplitudes and systemic velocity
unchanged (`d65_grid_smoothing.md`).

A simulation that renders its epochs on its own model grid adds part of the same smoothing to
the data: $`\tfrac{5}{12}\,\Delta v_{\mathrm{sim}}^2`$, from the same steps less the frame shift.
`albireo.gaia.rvs_delivered_sigma_kms(..., simulation_dv_kms=...)` adds this to the width of a
simulated Gaia RVS epoch, together with the delivery's own resampling. Epochs simulated on the
analysis's own model grid contain all of $`\sigma_{\mathrm{grid}}^2`$ but the frame shift, and
against them the compensation biases $`v\sin i`$ high (a 9 km/s component fitted at 11.1 km/s on
a 5 km/s grid in `tests/test_match_epochs.py`). Such data are compared with
`grid_compensation=False`, or with their width declared wider by $`\tfrac{5}{12}\,\Delta v^2`$
in variance. The compensation is therefore only as accurate as the declared width of the data.
On three slow-rotator products of the Gaia RVS benchmark (`mixed-0004`, `-0008` and `-0012`,
oracle tier, rebuilt at their archived MAP, $`v\sin i`$ injected at 0.6 to 10.2 km/s), the
median error of the six fitted rotations was +3.06 km/s uncompensated at the nominal 11.07 km/s
and +4.22 km/s with the compensation alone. It was +1.09 km/s with the delivery's interpolation
declared (11.61 km/s), and +0.63 km/s (+0.32 km/s for the primaries) with the benchmark's full
declaration of 11.67 km/s, an operator width of 9.51 km/s. Temperatures, gravities and light
fractions changed by at most 0.9 K, 0.003 dex and 0.0001 against the uncompensated fit. An
operator width of 9.56 km/s, measured empirically on the noiseless delivered epochs, left
+0.09 km/s (`d65_converged_labels.md`), so about 1 km$`^2`$ s$`^{-2}`$ of the data's smoothing is
still not declared or not removed. The phases of the frame shift and of the rotation kernel's
pixel term, which the means omit, account for most of the excess on `mixed-0004`, whose frame
shift is at 0.9 of a pixel. They predict a slightly low rotation on the other two.

**Rotation, the optimiser and the restarts.** The pixel-integrated rotational kernel is exactly
one tap for $`v\sin i \le \Delta v/2`$, so $`L_{\mathrm{data}}`$ is exactly flat there and its
gradient in $`v\sin i`$ is zero. A gradient method that starts on or reaches that plateau cannot
leave it. `run_map` also converges slowly on this problem, whose objective changes over the
prior by a median $`2\times10^{4}`$ in [M/H] and by 35 in a secondary's gravity. At 500 L-BFGS
steps it left a faint secondary's gravity 0.7 to 1.0 dex from the optimum at S/N 20 to 22.
The epoch comparison is therefore minimised directly in the constrained parameters $`\phi`$ by
a bounded Levenberg-Marquardt. With $`J = \partial m/\partial\phi`$ from forward-mode
differentiation of the rows, the gradient and Gauss-Newton matrix are

```math
g = -2\, J^\top (h - G m), \qquad H = 2\, J^\top G J ,
```

exact up to the curvature of $`m(\phi)`$, since $`L_{\mathrm{data}}`$ is quadratic in $`m`$. The
offsets' Normal prior and the hull guard add their exact derivatives. Bounds are enforced by an
active set with projection, the damping is scaled by the running maximum of
$`\mathrm{diag}\, H`$, and a run stops when the undamped step predicts a decrease below
$`10^{-3}`$. It converged in a median of four iterations. The fit starts from the node-scan
candidates of the warm start and then runs restart rounds. Each round evaluates the objective
along every component's $`v\sin i`$ (about twenty values over the prior, slow rotation
included) and over the faintest component's $`(T_{\mathrm{eff}}, \log g)`$ library nodes with
everything else held, and refits from the best distinct points. Rounds repeat until one gains
less than 1 in chi-square. Over 88 product, comparison and prior cells a rotation restart
lowered an optimum by more than 1 in chi-square fourteen times and a node restart twice.
When the faint component has collapsed (its light below one percent, or two of its labels on
bounds) a coarse joint restart in its radius ratio, rotation, temperature and gravity is added.
The labels of a component with no light are undetermined, and no one-dimensional move lowers
the objective. A collapse that remains is recorded on the result. The formal covariance
is $`2 H^{-1}`$ over the parameters that are neither on a bound nor on the rotation plateau.

Converged this way, over the twelve products under box priors, $`L_{\mathrm{data}}`$ returned
median absolute errors of 60.2 K in $`T_{\mathrm{eff}}`$, 0.062 dex in $`\log g`$, 0.006 dex in
[M/H], 2.69 km/s in $`v\sin i`$ and 0.0124 in the secondary's light fraction, with a median
reduced chi-square of 0.998. The native comparison returned 118.6 K, 0.180 dex, 0.024 dex,
6.89 km/s and 0.0350 (`d65_converged_labels.md`). The remaining light error of about 0.01
results from the label and orbit errors: with both held at the injected values it fell to a few
thousandths.

### 9.2b Epochs sharper than the library

Where $`\sigma_{\mathrm{lib}} \ge \sigma_{\mathrm{inst}}`$ the quadrature width of §9.2a is not
real and the epochs cannot be compared with the library as observed. The fallback broadens the
epochs instead. Every epoch $`e`$ of such an instrument is convolved, in velocity, with a
Gaussian of

```math
\sigma_{s,e} = \sqrt{\sigma_t^2 - \sigma_e^2}, \qquad
\sigma_t = \max\!\Big(\sqrt{\sigma_{\mathrm{lib}}^2 + \sigma_q^2},\ \max_e \sigma_e\Big) ,
```

with $`\sigma_q = \max(3\ \mathrm{km/s},\ 1.2\,\Delta v)`$ by default, and the instrument is
declared at $`\sigma_t`$. The comparison of §9.2a then applies $`\sigma_q`$, less the grid
compensation, to the templates. `Fit.smoothing_widths` returns $`\sigma_t`$ per instrument,
`Fit.smoothed` builds the fit on the smoothed epochs at the original MAP, and
`Fit.match_labels(..., smoothing="auto")` runs the label fit there; the pipeline's label stage
uses it wherever the library is at or below an instrument's resolving power. The frame offsets
are in the frame of the original fit and set its templates' zero points.

`albireo.smooth_epoch` evaluates the kernel on the native pixels in $`u = c\ln\lambda`$, weights
each pixel by its width in $`u`$, truncates the kernel at $`5\,\sigma_s`$ and normalises it over
the pixels it covers. A run of at most three masked pixels is filled by linear interpolation
before the convolution and stays masked. A pixel whose kernel reaches a longer masked run or an
end of the epoch is masked in the result, because a truncated kernel is asymmetric and shifts
the lines under it.

**The likelihood of smoothed epochs.** With white noise of variance $`\sigma^2`$ and a smoothing
operator $`K`$, the smoothed noise has covariance $`\sigma^2 K K^\top`$. For invertible $`K`$
its exact likelihood equals that of the epochs as observed with the template replaced by
$`K^{-1}`$ of itself, which is the sharpening that no library allows, so every usable likelihood
of smoothed epochs is approximate. Let $`\delta`$ be the change of the model with a parameter
and $`\tilde K(k)`$ the kernel's transfer function. A diagonal likelihood with the propagated
variances $`\sigma^2 \sum k^2`$ assigns a signal that is smooth on the kernel scale
$`1/\sum k^2`$ times its information, the mis-specification of `"matched"` (D55). A diagonal
likelihood with the epochs' own variances $`\sigma^2`$ assigns the curvature
$`H = \sum_k |\tilde K|^2 |\tilde\delta|^2/\sigma^2`$, while the variance of its score is
$`J = \sum_k |\tilde K|^4 |\tilde\delta|^2/\sigma^2 \le H`$. The variance of the estimator,
$`J/H^2`$, therefore does not exceed the formal $`1/H`$: the curvature errors are upper bounds
on the noise part of the error. The fallback keeps the epochs' own variances. The chi-square of
a perfect model is then $`\sum k^2`$ per pixel rather than one, and the two treatments differ
in the location of the minimum only through the relative weights of epochs with different
$`\sum k^2`$.

**Measurement (D74).** On two binaries observed at $`R = 44{,}300`$ (PEPSI, seven epochs) and
$`R = 46{,}600`$ to $`56{,}000`$ (APF, twenty epochs), against BOSZ at $`R = 20{,}000`$, the
systemic velocities from the smoothed epochs ($`\sigma_t = 7.04`$ km/s) differed by 0.045 and
0.036 km/s from those of the label fit at the data's resolution with libraries sharper than the
data (BOSZ at $`R = 50{,}000`$ for PEPSI, and the original-resolution synthesis convolved to
$`R \approx 117{,}000`$ for APF). The two noise treatments gave zero points within 0.014 km/s
and labels within 12 K and 0.01 dex, with formal errors in the ratio $`(\sum k^2)^{-1/2} = 4.7`$;
$`\sigma_q = 5`$ km/s instead of 3 moved the systemic velocity by 0.022 km/s. The labels differed
from those at the data's resolution by up to 170 K in $`T_{\mathrm{eff}}`$ and 0.35 dex in
$`\log g`$ on the APF pair, and by 10 K and 0.13 dex on the PEPSI primary. The smoothing
discards the information above the library's cutoff, and $`v\sin i`$ below about $`\sigma_t`$
is not resolved. On the closed loop of `tests/test_label_smoothing.py` (epochs at 7 km/s, a
library at $`R = 15{,}000`$, comparison at 10.4 km/s) the labels and frame offsets agreed with
those of the native comparison with the intrinsic library to 3 K, 0.003 dex and 0.03 km/s.

### 9.3 Interpolation of the spectral grid

$`\mathcal{I}`$ interpolates the flux, not the model atmosphere, and the continuum in the
log. On the 250 K / 0.5 dex spacing of the BOSZ grid, Mészáros & Allende Prieto (2013)
measured 0.19% scatter for atmosphere interpolation against 0.051% for linear flux
interpolation and 0.031% for a cubic, while a Payne-style network reaches about 0.1%. On a
well-sampled FGK grid a differentiable cubic is therefore more accurate than the emulator,
with no training cost and nothing to host.

There are two interpolants, chosen by geometry: separable Catmull-Rom on a complete axis
product, and barycentric interpolation over a Delaunay triangulation when the grid is incomplete
at its corners for physical reasons, as in the OB libraries. The cubic is a Hermite cubic in
each cell. Along an axis of equal steps its tangent at a node is Catmull-Rom's, the difference
of the two neighbours over twice the step. Along an axis of unequal steps that tangent is not
exact on linear data, so the tangent there is that of the parabola through the node and its
two neighbours (Bessel's tangent), which reduces to Catmull-Rom on equal steps. Both are exact
on linear data and continuous in the first derivative at the nodes. The registered boxes have
equal steps. The cubic reproduces a node
bit-for-bit. The barycentric path reproduces one to rounding, since its weights at a vertex are
$`1-\epsilon`$ and $`\epsilon`$ rather than $`1`$ and $`0`$. Either allows the warm-start node
scan and the continuous fit to be compared directly.
The cubic's phantom end nodes are extrapolated linearly rather than clamped: clamping destroys
linear reproduction in the edge cells, and on a grid with a few values per axis it performs
worse than plain multilinear over a third of the range (measured).

Whether a learned emulator is worth building therefore depends on the grid, and
`crossval_library` provides the measurement, as in benchmarks.md.

### 9.4 Degeneracies (continuation of §5.4)

| Degeneracy | Exact/approx | Broken by | albireo policy |
|---|---|---|---|
| $`T_{\mathrm{eff}}`$ vs. $`\log g`$ | approx, $`\rho \approx 0.98`$ with both free | an external $`\log g`$ | eclipsing binaries give $`\log g`$ to 0.01 dex from $`M`$ and $`R`$: declare `logg=Fixed(...)`. Non-eclipsing: run free, fixed, and fixed-with-dilution, and report the spread. The correlation is reported |
| assumed $`\ell^0`$ vs. line depth vs. $`T_{\mathrm{eff}}`$ | exact for constant $`\ell`$ (§5.2) | joint fit of both components with $`\sum w = 1`$, wavelength-dependent | `RadiusRatio` is the default; `FixedDilution` is the diagnostic that shows the difference it makes. The epoch comparison (§9.2a) does not depend on $`\ell^0`$ |
| $`v\sin i`$ vs. instrumental width | near-exact (§5.4, restated) | nothing, within one instrument | LSF fixed at its declared value; a fitted $`v\sin i`$ below it is reported as not a measurement |
| $`v\sin i`$ vs. macroturbulence | near-exact (widths add in quadrature) | line-shape detail at high $`R`$ | macroturbulence is fixed; with the default 0 a fitted $`v\sin i`$ represents all broadening beyond the instrument, which is what a template needs |
| [M/H] vs. microturbulence | approx | an external $`\xi`$ | $`\xi`$ is a property of the grid, reported in `assumptions` and never defaulted silently: fixing it at 2 km/s when the true value is 10 causes an error of ~0.5 dex in [M/H] (ZETA-PAYNE) |
| $`k=0`$ zero point vs. line depth | exact (§5.1) | the additive nuisance | $`a_{i0}`$ fitted and reported; the option to remove it exists only as a control that shows its effect |
| $`T_{\mathrm{eff}}`$ vs. He abundance (OB) | approx | a He axis in the grid | not offered: the public OB grids fix He. Stated as a known systematic, since in 3900–4600 Å the He lines are the temperature diagnostic |

### 9.5 Uncertainties: the formal covariance and the spread over posterior draws

The Laplace covariance is the curvature of the potential at the MAP, projected to the
constrained parameterization by the delta method. It measures the sharpness of the optimum and
not the uncertainty of the labels, because the residuals of a disentangled component are
correlated: disentangling artifacts are structured across wavelength by construction (§5.1).
Published comparisons show the same difference: Gebruers et al. (2022) give
70 K formal against 425 K realistic for B stars at S/N 150, and Czekala et al. (2015) find
5–10× once correlated residuals are modelled.

albireo therefore quotes two labelled numbers side by side. The second comes from
refitting the labels once per joint posterior draw of the component spectra (`refit_draws`),
which propagates the correlations that the formal error omits, including the low-$`k`$ exchange
modes that transfer flux between components. This runs internally the loop that
`albireo.handoff.export_draws` documents, without a round trip through an external code.

A per-component jitter site is enabled by default for the two comparisons against $`\hat d`$
and bounded. Its maximum-likelihood point is the RMS residual, so on an unusually good fit the
scale tends to zero and the gradient norm diverges. The bound allows the quoted
per-pixel errors to be wrong by at most a factor of five. The epoch comparison of §9.2a has no
jitter site, since its chi-square is exact in data units under the disentangling's noise model.

**Measured calibration of the formal errors.** For the epoch comparison the formal error is
$`2H^{-1}`$ at the optimum (§9.2a), and it was calibrated against the injected values on the
twelve simulated Gaia RVS products under box priors (`d65_converged_labels.md`). The pull is the
error over the formal sigma, excluding labels on a bound or on the rotation plateau. A
calibrated error has a 68th percentile of $`|\mathrm{pull}|`$ near 1.

| label | epoch comparison: median, 68th percentile | native comparison: median, 68th percentile |
| --- | --- | --- |
| $`T_{\mathrm{eff}}`$ | 1.11, 1.40 | 3.13, 4.46 |
| $`\log g`$ | 0.77, 0.97 | 2.32, 4.18 |
| [M/H] | 0.80, 1.38 | 2.45, 2.95 |
| $`v\sin i`$ | 2.39, 3.52 | 14.07, 19.10 |
| light fraction | 2.01, 2.72 | 19.92, 35.10 |

The epoch comparison's formal errors are therefore close to calibrated for temperature, gravity
and metallicity, and about three times too small for rotation and the light fraction. The native
comparison's are three to thirty-five times too small. Both excesses of the epoch comparison
have identified causes outside the noise. The fitted rotation absorbs a smoothing the operator
does not model: the benchmark archive's linear resampling of each epoch, about 3 km/s in
quadrature, which accounts for the median rotation excess to 0.05 km/s. The light fraction is
affected by the label and orbit errors that a covariance at a fixed orbit does not include. No
inflation is applied in code. The rotation and the light fraction should be quoted with about
three times the formal error, or with a spread from refits, until a residual model accounts for
what these pulls show.

The same absorption acts in the opposite direction when the model contains more smoothing than
the data, as it does on the model grid. A box average of width $`\Delta v`$ is a kernel of
variance $`\Delta v^2/12`$. A shift by a fraction $`f`$ of a pixel through linear
interpolation is the two-tap kernel with weight $`1-f`$ at $`-f\,\Delta v`$ and $`f`$ at
$`(1-f)\,\Delta v`$, of mean zero and variance $`f(1-f)\,\Delta v^2`$. This variance averages to
$`\Delta v^2/6`$ over $`f`$ and peaks at $`\Delta v^2/4`$. Five such steps lie between a
library spectrum and the epoch pixels of the comparison of §9.2a:

```math
\sigma_{\rm grid}^2 = \Delta v^2 \Big[
\underbrace{\tfrac{1}{12}}_{\rm library\ bin} + \underbrace{\tfrac{1}{12}}_{\rm rotation\ kernel}
+ \underbrace{f_v(1-f_v)}_{{\rm shift\ by}\ v}
+ \underbrace{\langle f_e(1-f_e)\rangle}_{\rm epoch\ shifts}
+ \underbrace{\tfrac{1}{12}}_{\rm model\ pixel\ in\ the\ rebin} \Big]
\;\longrightarrow\; \tfrac{7}{12}\,\Delta v^2 ,
```

of which $`\Delta v^2/4`$ is in the operator $`A`$ and $`\Delta v^2/3`$ in the label rows. The
rotation term comes from the kernel's integration over each pixel. The sampled Gaussian LSF adds
nothing measurable above 0.85 pixel. Measured through replicas of the operators on narrow lines,
the terms are additive to 0.02 km$`^2`$ s$`^{-2}`$ and independent of the line width. A fit
whose model has an excess $`\Delta\sigma^2`$ over the data returns
$`v_{\rm fit}^2 \simeq v^2 - \Delta\sigma^2/0.225`$, since the limb-darkened rotation profile has
variance $`0.225\,(v\sin i)^2`$. For the whole of $`\sigma_{\rm grid}^2`$ that is
$`v_{\rm fit}^2 \simeq v^2 - 2.59\,\Delta v^2`$. Its fractional effect on $`v\sin i`$ therefore
scales as $`(\Delta v / v\sin i)^2`$ and does not depend on the LSF. On the closed-loop fixture
of `tests/test_pipeline.py` with the orbit held at the injected values, this budget predicted
$`v\sin i`$ = 8.20, 10.67, 11.00 and 11.14 km/s for a star at 11 km/s on model grids of 4.63
(the native pixel), 3, 2 and 1.5 km/s. The uncompensated epoch comparison returned 7.37,
9.69, 10.08 and 10.28 (`d65_grid_smoothing.md`). The operator of §9.2a removes
$`\tfrac{7}{12}\,\Delta v^2`$ from its width by default, which on that fixture gave 10.08,
10.87, 10.56 and 10.54 km/s, and the temperatures, gravities and light fractions did not change.

Two parts of the budget are not stationary. The frame-shift term depends on the fitted
$`v`$. On the native grid of the fixture $`\gamma = 12`$ km/s is 2.59 pixels, so $`f_v(1-f_v)`$ is
0.241 rather than $`1/6`$, which the mean formula leaves as $`-0.39`$ km/s. On grids where
$`\gamma`$ is a whole number of pixels the formula removes slightly too much. The rotation
kernel's pixel term oscillates when $`v\sin i`$ is comparable with $`\Delta v`$ (2.81 rather than
1.78 km$`^2`$ s$`^{-2}`$ at 5 km/s on the native grid). The rebin term varies along the band
when the model and native pixels have nearly equal widths.

A model grid finer than the native pixel does not replace the compensation. The bias
in $`v^2`$ falls as $`\Delta v^2`$, but for a slow rotator it is still large at any grid a
disentangling can afford. Uncompensated, a 1.5 km/s grid returned 3.18 km/s for a star at 5 and
10.28 for one at 11. A 2 km/s grid took 1.5 times as long as the native one on the
closed-loop test and returned 9.78 km/s for 11, where the native grid with the compensation
returned 9.82. The model grid should be refined only where the compensation is incomplete, that
is where $`\Delta v > 1.10\,\sigma_q`$ and the operator width would fall below half a pixel
(§9.2a), and the warning then gives the spacing required. `refit_draws` does not apply to the
epoch comparison, whose natural spread would come from draws of the epoch noise rather than of
$`\hat d`$, and that refit has not been implemented.

### 9.6 Required accuracy

A label from this mode is a template coordinate. It needs to be accurate only to the extent
that a better label would change the epoch radial velocities, and the literature gives a loose
tolerance:

```math
T_{\mathrm{eff}} \lesssim 2\text{–}3\%,\quad \log g \lesssim 0.15\ \mathrm{dex},\quad
[\mathrm{M/H}] \lesssim 0.15\ \mathrm{dex},\quad v\sin i \lesssim 10\%.
```

Posbic et al. (2012) measure a template 400–1000 K too warm to bias solar-type RVs by
$`\approx 0.2`$ km/s (about FWHM/60) with no loss of precision. Tkachenko et al. (2022) find
LSD profile shapes insensitive to $`\pm5\%`$ in $`T_{\mathrm{eff}}`$ and $`\pm0.3`$–0.4 dex in
$`\log g`$ and [M/H]. Published methods meet this tolerance, as does the closed loop in
`tests/test_match.py`. On the simulated Gaia RVS binaries of §9.2a, at S/N 17
to 99 per epoch and survey resolution, the converged epoch comparison met the temperature
tolerance on 21 of 24 components (within 2% on 20) and the metallicity tolerance to 0.031 dex
on ten of twelve systems. The median gravity error was 0.062 dex. The temperature error of
the native comparison was twice as large (`d65_converged_labels.md`). Rotation does
not reach 10% on slow rotators. Its median absolute error of 2.69 km/s is largely the
unmodelled smoothing described in §9.5, and fell to 1.43 km/s once the operator included it.

The effect of a wrong template is a constant velocity zero point per component: the CfA
SB2 orbits' $`\gamma_1 - \gamma_2 = 0.35 \pm 0.55`$ km/s and, in the extreme case, Gaia DR3's
$`-20`$ km/s for hot stars before mitigation (Blomme et al. 2023). This is the per-component
zero point of §5.3 and §7.6. This mode therefore fixes zero points, flux ratios and gross
template mismatch. It does not improve RV precision.

## 10. Epoch velocities by N-dimensional correlation

The preceding sections infer the orbit from the composite spectra and do not measure a per-epoch
velocity. This section describes the complementary measurement. Given the component spectra
(from a library, a label match, or the disentangling itself), each component's velocity is
measured in every epoch separately, by the two-dimensional correlation of Zucker & Mazeh
(1994) generalized to $`N`$ components and to weighted, masked, multi-instrument data. It is
implemented in `albireo.todcor`, and `albireo.rvorbit` fits a Keplerian to its output.

### 10.1 The estimator

Fix the templates $`t_i`$ (deviation spectra on the model grid, normalized to their own
continua) and write the epoch model of §1.4 with the spectra given:

```math
y_j = 1 + \sum_{i=1}^{N} a_{ij}\, \mathbf{R}_j \mathbf{B}_j \mathbf{T}(\delta_{ij})\, t_i
      + \mathbf{P}_j c_j + n_j ,
\qquad n_j \sim \mathcal{N}(0, \mathbf{W}_j^{-1}),
```

with $`\mathbf{P}_j`$ an additive low-order (Chebyshev) nuisance basis on the native pixels,
additive for the reason given in §9.1: what it absorbs is confined to the continuum, where a
multiplicative term is identically zero. Write
$`A_i(\delta) = \mathbf{R}\mathbf{B}\mathbf{T}(\delta) t_i`$ for a template shifted, convolved
and projected onto the epoch's pixels, $`z = y - 1`$, and for a set of shifts
$`\mathbf{s} = (\delta_1, \dots, \delta_N)`$

```math
b_i(\delta_i) = A_i^{\!\top} \mathbf{W} z, \qquad
G_{ik}(\delta_i, \delta_k) = A_i^{\!\top} \mathbf{W} A_k, \qquad
r_P(\mathbf{s}) = \mathbf{P}^{\!\top}\mathbf{W} z - \sum_i a_i\, \mathbf{P}^{\!\top}\mathbf{W} A_i .
```

The chi-square with the nuisance profiled out is, for **held** amplitudes $`a = \ell`$,

```math
\chi^2(\mathbf{s}) = z^{\!\top}\mathbf{W}z - 2\,\ell^{\!\top} b + \ell^{\!\top} G\, \ell
  - r_P^{\!\top} (\mathbf{P}^{\!\top}\mathbf{W}\mathbf{P})^{-1} r_P ,
```

for a **free overall scale** on held ratios ($`a = \alpha\ell`$) the Schur complement of the
same system in $`\alpha`$, and for **free** amplitudes the block solve
$`\chi^2 = z^{\!\top}\mathbf{W}z - \beta^{\!\top} \mathbf{K}^{-1} \beta`$ with
$`\mathbf{K} = \begin{pmatrix} G & (\mathbf{P}^{\!\top}\mathbf{W}A)^{\!\top} \\ \mathbf{P}^{\!\top}\mathbf{W}A & \mathbf{P}^{\!\top}\mathbf{W}\mathbf{P}\end{pmatrix}`$
and $`\beta = (b;\ \mathbf{P}^{\!\top}\mathbf{W}z)`$. The velocities are the minimizer over $`\mathbf{s}`$,
which is searched on the integer shifts of the template grid (one segment-sum builds every
shifted, projected column, and one matrix product per template pair gives every $`G_{ik}`$)
and then refined below a pixel (§10.3). The search costs $`O(N^2 S^2 n_{\rm pix})`$ for $`S`$ shifts
per component, so the global pass steps through the grid by the narrowest LSF sigma, which
cannot skip a correlation peak, and the fine pass runs at full resolution around every minimum
of the coarse surface that can contain the lowest one (§10.3).

### 10.2 Relation to TODCOR

On a uniform grid with uniform weights, the data on the model grid ($`\mathbf{R} = \mathbf{B} = \mathbf{I}`$)
and no nuisance, define the classic one-dimensional correlations
$`c_i = b_i / (\lVert z\rVert\,\lVert A_i\rVert)`$ and $`c_{12} = G_{12} / (\lVert A_1\rVert\,\lVert A_2\rVert)`$.
Then the free-amplitude chi-square satisfies

```math
1 - \frac{\chi^2(s_1, s_2)}{\lVert z\rVert^2}
  = \frac{c_1^2 - 2 c_1 c_2 c_{12} + c_2^2}{1 - c_{12}^2} = R^2(s_1, s_2),
```

Zucker & Mazeh's symmetric expression with the light ratio maximized out, and the
fixed-ratio, free-scale chi-square satisfies

```math
1 - \frac{\chi^2(s_1, s_2)}{\lVert z\rVert^2}
  = \left[\frac{c_1 + \alpha' c_2}{\sqrt{1 + 2\alpha' c_{12} + \alpha'^2}}\right]^2,
\qquad \alpha' = \frac{\ell_2}{\ell_1}\,\frac{\lVert A_2\rVert}{\lVert A_1\rVert},
```

their original $`R(s_1, s_2; \alpha)`$. Both identities hold to $`10^{-10}`$ in the test suite.
The three- and four-component extensions (Zucker et al. 1995; Torres et al. 2007) are the same
block solve with a larger $`G`$. Nothing in the formulation is specific to
$`N = 2`$. The least-squares form adds two things. Masks, chip gaps, cosmic rays, per-pixel
weights, mixed instruments and mixed samplings enter through $`\mathbf{W}`$ and
$`\mathbf{R}_j`$ and change no formula, under the weighting convention of the rest of the
package. The templates can also be intrinsic spectra with each instrument's LSF applied in
quadrature above the resolution they already have.

Two differences from the published practice are deliberate. Continuum-normalized data fix
the composite's scale, so the default holds the light fractions exactly rather than leaving
the overall amplitude free. `scale="free"` restores the classic scale-invariant form.
Multi-order spectra are pooled through their declared weights into one chi-square rather
than combined through the per-order maximum-likelihood product of Zucker (2003), which profiles
a separate noise level per order. An `ivar` declared per order (as the readers do), or
splitting the dataset by order, covers that case.

### 10.3 Exact fractional shifts and pixel locking

The shift operator is linear in the template and, for a fractional shift $`n + f`$,
$`\mathbf{T}(n + f)\, t = (1 - f)\,\mathbf{T}(n)\, t + f\,\mathbf{T}(n + 1)\, t`$ (§1.1). Every inner
product above is therefore bilinear in the fractional parts, and $`\chi^2(\mathbf{s})`$ with
held amplitudes is an exact quadratic in $`f \in [0, 1]^N`$ inside each unit cell of the
integer grid. Its coefficients are differences of the integer-shift inner products at the
corners of the cell, and its minimum over the cell is found in closed form. The surface is
continuous and piecewise quadratic, so the refinement moves from cell to cell until no cell
touching the position is lower, with the amplitude solve alternating when the amplitudes are
profiled. The sub-pixel minimum and the curvature at it are therefore computed for the same
operator the forward model uses, and not from a parabola through three grid points.

That operator has a known artifact. At $`f = \tfrac12`$ the two-tap interpolation is a
$`[\tfrac12, \tfrac12]`$ smoothing, which lowers a Gaussian line of width $`\sigma_{\rm px}`$ by
$`\approx 1/(8\sigma_{\rm px}^2)`$ of its depth. This adds a one-pixel-periodic ripple to the
chi-square, whose effect on the minimum is of order $`2\pi / (64\sigma_{\rm px}^2) \approx
0.1/\sigma_{\rm px}^2`$ pixels. That is an estimate rather than a bound. Measured on noiseless
data simulated at four times the template resolution, the largest error is 0.03 px at one pixel
per sigma, 0.015 at two, 0.006 at five and 0.002 at ten (benchmarks.md). At three pixels per LSF
sigma it is below a hundredth of a pixel. `Fit.templates()` upsamples the components to that,
and `todcor` warns below two.

**The exchanged minimum of two blended components.** Where the lines of two components
overlap, the blended profile is fixed to second order by its first two moments. For
components of weights $`w_i`$ (light fraction times line strength) at shifts $`s_1`$ and
$`s_2`$ these are the mean $`c = (w_1 s_1 + w_2 s_2)/(w_1 + w_2)`$ and a variance that depends
on the shifts through $`d^2`$ only, with $`d = s_1 - s_2`$. The pair with the same mean and
the difference of the opposite sign,

```math
s_1' = c - \frac{w_2}{w_1 + w_2}\, d, \qquad s_2' = c + \frac{w_1}{w_1 + w_2}\, d,
```

has the same two moments, and $`\chi^2`$ has a second minimum near it. For equal weights it is
the two shifts interchanged. The two minima lie on a valley of constant $`c`$, whose width is
the error of the mean and whose length is of order $`d`$. They differ in depth through the
third moment of the profile, which is proportional to $`w_1 w_2 (w_1 - w_2)\, d^3`$. It
vanishes for equal weights and is small while $`d`$ is below the line width.

Three properties of this surface determine the search. A sample at a displacement
$`\delta`$ from a minimum lies $`\tfrac12\, \delta^{\!\top}\mathbf{H}\,\delta`$ above it,
and the curvature across the valley is large, so neither the coarse samples nor the integer
shifts show which minimum is the lower. The lowest integer sample is the one nearest the
floor of the valley, and can be several pixels from either minimum. A basin need not contain
a local minimum of the samples. `todcor` therefore refines every local minimum of a sampled
surface that can contain its lowest. For a quadratic basin the minimum lies at most
$`\tfrac14 \sum_i [f(+e_i) + f(-e_i) - 2 f(0)]`$ below its lowest sample $`f(0)`$, the sum
being over the axes. The refinement moves from cell to cell, and the search is repeated from
the exchanged pair of every pair of components, unless the coarse samples around it, less
twice that bound, are above the minimum already found by more than the threshold of the
margin below. The lowest refined $`\chi^2`$ is the solution. On simulated Gaia RVS epochs
it equals the minimum of a lattice of an eighth of a pixel at every epoch tested
(benchmarks.md).

The estimator is not unique there. Noise changes the depths of the two minima by different
amounts, and where their difference is within the noise the exchanged pair can be the
lower. The two velocities are then wrong by $`2 w_2 d / (w_1 + w_2)`$ and
$`2 w_1 d / (w_1 + w_2)`$, of the order of their separation, and the curvature errors
describe the wrong minimum. On the same epochs, at a resolving power of 11,500 and
light fractions of 0.625 and 0.375, either velocity was more than five quoted errors and
3 km/s from the injected one at 46, 17, 1 and 0 of 480 epochs at a S/N of 15, 40, 100 and
300 per pixel, all with the lines 10 to 40 km/s apart, where the FWHM of the line-spread
function is 27.5 km/s. The minimum returned was the exchanged pair at 63 of these 64
epochs, and at all of them the injected pair was another minimum, at most 8.4 above in
$`\chi^2`$. The curvature at the minimum returned is regular, so the correlation of the two
shifts (§10.4) does not show it.

**The margin of the solution.** The search keeps every minimum it refines. Let
$`\Delta\chi^2`$ be the rise from the solution $`\mathbf{v}`$, with quoted errors
$`\sigma_i`$, to another refined minimum $`\mathbf{v}'`$. The two give different velocities
where, for every permutation $`\pi`$ of the components, some velocity differs by more than
three quoted errors,

```math
\min_{\pi}\; \max_i\; \frac{|v'_{\pi(i)} - v_i|}{\sigma_i} > 3 .
```

The margin of the epoch is the lowest $`\Delta\chi^2`$ over the minima that give different
velocities, and infinite when there is none. It raises the blending flag of §10.4 where it
is below $`9\,\chi^2_{\min}/(n_{\rm pix} - p)`$: nine in units of the noise level that the
quoted errors use, or 9 with the weights taken as given. The search therefore also refines
the minima that can lie within that threshold of the lowest: the local minima of a sampled
surface whose sample, less the bound above, is within the threshold of the lowest sample.

The permutation is the substance of the definition. Two alike components give a surface
that is nearly symmetric under the exchange of the two shifts, and the minimum with the two
velocities interchanged is present at every separation, as deep as the solution for equal
weights. It gives the same pair of velocities and the other assignment to the stars. The
pair is measured there, and the assignment is made by an orbit (§10.6). A flag on every
second minimum marked every epoch of three benchmark systems of alike stars, and 272 of the
1037 usable epochs of the 33 (benchmarks.md).

On the epochs above, the margin flags 33 of the 64 wrong epochs and 96 epochs that were
measured correctly. At the other 31 the two minima are the same pair in the two orders to
within three quoted errors, and with the two velocities interchanged 30 of them are within
five quoted errors or 3 km/s of the injected ones. Thresholds of 16 and 25 in place of 9
flag the same 33 wrong epochs and 158 and 217 correct ones, and a threshold of 4 flags 27
and 46.

**The second minimum.** Where the margin raises the flag, the table records the minimum it
refers to: its velocities $`\mathbf{v}'`$ and their covariance $`\mathbf{C}'`$, evaluated
as in §10.4 at that minimum and scaled by its own reduced chi-square. At each of the 33
flagged wrong epochs above, $`\mathbf{v}'`$ is the injected pair, and at 95 of the 96
flagged correct ones it is a wrong pair. One epoch does not decide between $`\mathbf{v}`$
and $`\mathbf{v}'`$. An orbit does (§10.6).

### 10.4 Uncertainties and detection

Zucker (2003) showed the correlation peak is a maximum-likelihood estimate with the noise
level profiled out, $`\log L = -\tfrac{N}{2}\log[1 - C^2(\hat s)]`$, and derived its error from
the Hessian. In the chi-square form the same profiling gives

```math
\mathrm{Cov}(\hat{\mathbf{s}}) = \frac{\chi^2_{\min}}{n_{\rm pix} - p}\; 2\,\mathbf{H}^{-1},
\qquad \mathbf{H} = \left.\frac{\partial^2 \chi^2}{\partial \mathbf{s}\,\partial \mathbf{s}^{\!\top}}\right|_{\hat{\mathbf{s}}},
```

the curvature error rescaled by the reduced chi-square (what `errors="profiled"` reports),
against $`2\mathbf{H}^{-1}`$ with the declared weights taken as given (`errors="ivar"`). The
off-diagonal of $`\mathbf{H}^{-1}`$ is the blending diagnostic: near conjunction the two shifts
are measured along a ridge, their correlation approaches one, and the table flags the epoch
where it exceeds 0.9. The table raises the same flag where the margin of §10.3 is below its
threshold, which the curvature at the minimum does not show.

Both forms take the pixels as independent. A pipeline that resampled the spectra onto a
common step correlates neighbouring pixels (§1.4a; Gaia's RVS grids have lag-one
correlations of 0.27 and 0.81). The weighted least squares is then still the right
estimator, but its covariance is not the curvature. With $`\mathbf{J}`$ the Jacobian of the
model at the solution (the shifted templates' derivatives, the amplitudes and the nuisance
basis), $`\mathbf{W} = \mathrm{diag}(w)`$ and $`\mathbf{R}`$ the AR(1) correlation of the
standardized noise along the pixel index,

```math
\mathrm{Cov}(\hat{\mathbf{s}}) = (\mathbf{J}^{\!\top}\mathbf{W}\mathbf{J})^{-1}\,
\mathbf{J}^{\!\top}\mathbf{W}^{1/2}\mathbf{R}\,\mathbf{W}^{1/2}\mathbf{J}\,
(\mathbf{J}^{\!\top}\mathbf{W}\mathbf{J})^{-1},
```

the sandwich, whose shift block `todcor` reports when a `noise_correlation` is declared
($`\phi = 0`$ recovers the curvature). The model is linear in every parameter within a
shift's cell, by the interpolation identity of §10.3, so $`\mathbf{J}`$ is assembled from
the projected templates at the two integer shifts bracketing each position, and
$`\mathbf{R}`$ is applied by two first-order recursions. The correction grows with the
correlation and with how much of the template derivative's power lies within the
correlation length. On Gaia's DR4 grid it widens the errors by 10 to 20 percent, which is
the excess of the epoch-velocity pulls of the benchmark before the correction.
Each component's detection statistic is $`\Delta\chi^2_i = \chi^2_{\min}(\text{without } i) -
\chi^2_{\min}`$ with the remaining amplitudes refitted. It is small for a companion the epoch
does not constrain, the case a batch run has to detect.

### 10.5 Frames and zero points

Velocities are reported barycentric whatever the data's frame. For topocentric data the shift
searched is $`\xi(v) - \xi(v_{\rm bary})`$ in log-wavelength (§1.2), and the composition is
exact because log-shifts add. A template's rest frame enters the same way: a template at
velocity $`v_0`$ relative to the star's true rest frame gives $`v = v_{\rm meas} \oplus v_0`$,
relativistic velocity addition (§7.6). A synthetic template has $`v_0 = 0`$ and yields absolute
velocities. A disentangled component has an unknown $`v_0`$, since its zero point is the
unidentified constant of §5.3, so the velocities measured against it are differential, one
arbitrary constant per component. `VelocityTable.absolute` records the status of each
component, and the label match of §9 determines the constant.

### 10.6 The orbit from the table

`albireo.rvorbit` fits the Keplerian of §7.2 (period, conjunction time,
$`(\sqrt{e}\cos\omega, \sqrt{e}\sin\omega)`$, one $`K_i`$ per component, and a systemic velocity)
to the table by weighted nonlinear least squares with the Jacobian from JAX. It uses the same
Kepler solver and angle conventions as `orbit_velocities`, so the two routes are comparable
element by element. The systemic velocity is one number when every component is absolute and one
per component otherwise, since a shared $`\gamma`$ across two different zero points would be
absorbed into the semi-amplitudes. Errors are the curvature errors rescaled by the reduced
chi-square, because a template fit's per-epoch errors do not include template mismatch. The
minimum masses follow from $`M_{1,2}\sin^3 i = 1.0361\times10^{-7}\,(1 - e^2)^{3/2}\,(K_1 + K_2)^2 K_{2,1}\,P`$
in solar masses with $`K`$ in km/s and $`P`$ in days.

**The assignment of two alike components.** For two alike spectra at alike light fractions
each epoch gives the pair of velocities in one of the two orders (§10.3). With the period
known, `assign_components` finds the assignment and the orbit together. A Keplerian is
fitted, an epoch is exchanged where that reduces the residual of its relative velocity
$`r = v_1 - v_2`$ by more than three times its error, and the fit is repeated until no epoch
moves. This descent is started from the table as measured and from up to three assignments
made from the period alone. The magnitude $`|r|`$ does not depend on the assignment. It is
fitted with $`A\,|c(t)|`$ for every curve of a grid of Keplerian relative velocities of unit
amplitude,

```math
c(t) = \cos(\nu(t) + \omega) + e \cos\omega ,
```

with $`A`$ solved by weighted least squares: 60 phases at $`e = 0`$, and 60 phases of
periastron at each of eight values of $`\omega`$ for $`e`$ of 0.2, 0.4, 0.6 and 0.8. The sign
of a curve assigns the epochs, and the best curves that give distinct assignments are the
starts. The assignment reached from the table as measured is kept unless the best of the
others lowers $`\chi^2`$ by more than nine times its reduced value. The lowest $`\chi^2`$ is
not taken as it stands, because the assignments are many and a table of few epochs can be
fitted by a wrong one: on a benchmark table of 10 usable epochs, two exchanged epochs and
an orbit of eccentricity 0.88, with semi-amplitudes eight times the injected ones, lowered
$`\chi^2`$ from 23.1 to 18.8. No epoch is exchanged
where the two light fractions differ by more than a factor of three, since the two orders
are then not equivalent solutions of the correlation. Which star is the first component is
not determined for alike stars: the orbit with the two components exchanged at every epoch,
$`K_1`$ and $`K_2`$ interchanged and $`\omega`$ advanced by $`\pi`$, fits equally. On simulated
tables of twelve epochs of such a pair, each epoch in a random order, one exchange recovers
both semi-amplitudes for 2, 1, 2 and 0 of 60 tables at eccentricities of 0, 0.3, 0.6 and
0.8, and the descent from these starts for 60, 60, 48 and 12 (benchmarks.md).

**A period known to a fraction of the frequency resolution.** An assignment is the sign of
the predicted relative velocity at each epoch. With $`T`$ the time span of the epochs, a
period that is off by $`x/T`$ in frequency puts the phase off by $`x/2`$ of a cycle at
either end of the span. The epochs within that phase of a conjunction are assigned wrongly,
and the fit that follows does not leave the assignment. On the same tables a period given
with $`x`$ of 0.25, 0.5 and 1 recovers 29, 6 and 1 of the 60 circular tables. With
`period_window` $`= w`$ the curves $`c(t)`$ are also evaluated at the frequencies
$`1/P + k/(8T)`$ for $`|k| \le 8w`$, the curves of all the periods are ranked together, each
start is fitted from the period of its curve, and the table as measured is fitted from the
best of those periods as well. With $`w = 1`$ all 60 are recovered at each of the three
offsets, and at an eccentricity of 0.6, where 48 are recovered at the period itself, 46, 46
and 44. The spacing leaves the phase within a sixteenth of half a cycle of the nearest
sampled period at either end of the span.

**The second minimum of a blended epoch.** At an epoch flagged for a second minimum (§10.3)
the table holds two pairs: $`\mathbf{v}`$ with covariance $`\mathbf{C}`$, and
$`\mathbf{v}'`$ with $`\mathbf{C}'`$, higher by the margin $`\Delta\chi^2`$ in the
chi-square of the spectrum. Given predicted velocities $`\mathbf{p}`$, each is compared by

```math
q = \mathbf{e}^{\!\top} \mathbf{C}^{-1} \mathbf{e},
\qquad
q' = \mathbf{e}'^{\!\top} \mathbf{C}'^{-1} \mathbf{e}'
     + \frac{\Delta\chi^2}{\chi^2_{\min}/(n_{\rm pix} - p)},
\qquad
\mathbf{e} = \mathbf{v} - \mathbf{p} - \mathbf{o},
```

with $`\mathbf{o}`$ the median difference between the table and the prediction over the
usable epochs, one value per component, and the other minimum is taken where $`q' < q`$.
The last term of $`q'`$ is the rise in the chi-square of the spectrum in units of the noise
level that the quoted errors use (the divisor is 1 with the weights taken as given), so
each of $`q`$ and $`q'`$ is the chi-square of the spectrum and of the orbit together, up to
a constant they share. The covariances are used whole: the two velocities of a blended
epoch are correlated, and the two minima differ along the valley of §10.3, a direction that
the two errors alone do not describe. Where the components may be exchanged, the order of
each pair is decided first, by the rule above with the variance of $`r`$ taken from the
covariance. Every flagged epoch at which both minima are measured and neither lies on a
ridge is decided, and none is left out, so that orbits fitted at different periods or to
different assignments have the same velocities and their chi-squares are comparable.
`assign_by_orbit` makes the decision for a given prediction, and `assign_components` in
every round of its descent.

On the pair of §10.3 observed at 240 epochs over ten orbits, 8 epochs are flagged for a
second minimum at a S/N of 15 and 6 at 40. The orbit decides all of them and takes the
other minimum at 2 and 1, and with the exchange of the unflagged pairs none of the 6 and 2
epochs that were wrong as measured is wrong afterwards. The quoted errors of a decided
epoch are the curvature errors at one of two minima of a valley, and they are smaller than
its errors: the pull rms of those 8 and 6 epochs is 1.9 and 1.5 at a S/N of 15, and 1.5 and
0.7 at 40.

On the 33 systems of the benchmark the orbit decides 34 epochs under templates at the
injected labels, one of them wrongly. Under templates in error the decided epochs share the
mismatch of the templates, which the quoted errors do not include: 20 of 63 are wrong
afterwards under the label errors of a classification and 55 of 126 under generic
templates, where 5 and 25 percent of the other usable epochs are. At a known period the
numbers of systems with both semi-amplitudes within 5 percent are those of the tables with
the flagged epochs left out, to within one system either way. In the ranking of the
candidate periods of a search, where every candidate must be fitted to the same velocities,
the decisions put the injected period first for one further system of 32 (benchmarks.md).

### 10.7 Templates fitted to the epochs

The estimator of §10.1 takes the templates as given, and its errors (§10.4) are those of a
fit against exact templates. `fit_templates` renders the templates from a library and fits
their parameters with the velocities. Each template is

```math
\mathbf t_i = \mathsf K(v_i \sin i)\,
\Bigl[\mathbf s(T_{{\rm eff},i}, \log g_i, [{\rm M/H}]) - \mathbf 1
      + \sum_k c_{ik}\,\mathbf e_{ik}\Bigr] ,
```

with $`\mathbf s`$ the library spectrum interpolated at the labels (§9.3), $`\mathsf K`$ the
rotation kernel, and $`\mathbf e_{ik}`$ optional vectors for components that no library
spectrum has, such as emission in line cores, each with a fitted amplitude $`c_{ik}`$. The
parameters divide into two sets. The shifts $`\delta_{ij}`$ and the nuisance
$`\boldsymbol\beta_j`$ of epoch $`j`$ appear in that epoch alone, and are collected in
$`\boldsymbol\psi_j`$. The labels, the amplitudes and the light fractions, collected in
$`\boldsymbol\phi`$, appear in every epoch. The fit minimises

```math
\chi^2(\boldsymbol\phi, \{\boldsymbol\psi_j\}) =
\sum_j \bigl\lVert \mathbf z_j - \mathbf m_j(\boldsymbol\phi, \boldsymbol\psi_j)
\bigr\rVert^2_{\mathsf W_j}
+ \sum_k \frac{(\phi_k - \mu_k)^2}{s_k^2} ,
```

with $`\mathbf m_j`$ the model of §10.1 and the second sum over the parameters declared with
a Gaussian prior: a classification with its error.

**The reduced problem.** For given $`\boldsymbol\phi`$ each epoch is minimised over its own
parameters, and the reduced objective
$`F(\boldsymbol\phi) = \min_{\{\boldsymbol\psi_j\}} \chi^2`$ is minimised over
$`\boldsymbol\phi`$ (variable projection; Golub & Pereyra 1973). Let
$`\mathsf G_j = \mathsf W_j^{1/2}\,\partial\mathbf m_j/\partial\boldsymbol\phi`$ and
$`\mathsf L_j = \mathsf W_j^{1/2}\,\partial\mathbf m_j/\partial\boldsymbol\psi_j`$ be the
weighted Jacobians and $`\mathbf r_j`$ the weighted residual at the epoch's minimum, where
$`\mathsf L_j^{\!\top}\mathbf r_j = 0`$. Then

```math
\nabla F = -2 \sum_j \mathsf G_j^{\!\top} \mathbf r_j + \nabla(\text{priors}),
\qquad
\mathsf S = \sum_j \Bigl[\mathsf G_j^{\!\top}\mathsf G_j
 - \mathsf G_j^{\!\top}\mathsf L_j\,(\mathsf L_j^{\!\top}\mathsf L_j)^{-1}\,
   \mathsf L_j^{\!\top}\mathsf G_j\Bigr] ,
```

and $`2\mathsf S`$ with the curvature of the priors is the Gauss-Newton matrix of $`F`$: the
Schur complement of the epochs' blocks in the matrix of the whole problem. A bounded
Levenberg-Marquardt takes its steps with it. Every column is a projected vector of the kind
the correlation already forms. The column of a shift is the template's slope across its
cell of the integer shifts, which is exact inside the cell (§10.3). The column of a label
is the derivative of the template with respect to that label, projected at the shift of
its star and multiplied by the star's light fraction. The derivative is a central
difference in the label, of half-steps 5 K, 0.01 dex and 0.1 km/s, and the interpolant is a
cubic in each label between two nodes. The light fractions sum to one, so the column of
the fraction of star $`i > 1`$ is the projected template of that star less that of the
first. That constraint separates a light fraction from a line strength: the data are
normalized, and a change of a fraction is not absorbed by the metallicity of both stars at
once.

**The minimum of an epoch.** It is followed locally, from the shifts of the current table.
Inside a cell of the integer shifts the model is linear in the shifts, so with the nuisance
solved for the chi-square is a quadratic, and its minimum over the cell is found in closed
form (§10.3). Where that minimum is on a face of the cell, every cell that touches it is
minimised as well and the position moves to the lowest, until no cell touching the position
is lower. A minimum left on a face is a kink of the surface, the pixel-locking of the
linear shift operator. Such a shift does not respond to a small change of the templates:
it is not among the columns of $`\mathsf L_j`$, and its sensitivity below is zero. $`F`$ is
continuous there and its gradient is not.

**Two steps.** A template far from the star can leave an epoch in the wrong minimum of its
surface (§10.3), which a local step does not leave. After each minimisation every epoch is
therefore measured again by the search of §10.3 over the whole range, with the fitted
templates, and the two steps alternate until no velocity changes by more than a tenth of
its error. A pair measured in another order than the minimisation read it in is such a
change.

**The order of the two stars.** The search returns each pair of velocities in the order of
the lower chi-square, and each star's shift is read from its own row of the table. For two
alike stars the two orders are equally deep and the noise decides between them, so a table
measured between two passes is compared with the one before it. An epoch is exchanged
where the other order of its pair is nearer the velocities it had and the chi-square with
the two velocities exchanged between the templates is above the one returned by less than
the threshold of the margin (§10.3), $`9\,\chi^2_{\min}/(n_{\rm pix} - p)`$. Above that
threshold the order returned is a measurement and is kept, whatever the table before. The
chi-square is taken at the exchanged velocities themselves and not at a minimum followed
from them, which at a blended epoch of two distinct stars is the minimum returned.

The difference of the chi-squares of two models scatters with the variance of
$`2\,\mathbf d^{\!\top}\mathbf n`$, with $`\mathbf d`$ the difference of the weighted models
and $`\mathbf n`$ the standardized noise. Under a declared lag-one correlation that
variance is larger by
$`\mathbf d^{\!\top}\mathsf R\,\mathbf d / \mathbf d^{\!\top}\mathbf d`$, up to
$`(1+\varphi)/(1-\varphi)`$ for a difference that varies slowly along the pixels, and the
threshold is multiplied by that ratio. Without it the two orders of two identical stars
differ by more than the threshold at 3 and 11 of 114 well-separated epochs at
$`\varphi = 0.5`$ and 0.8, and at none with it.

Let $`\mathsf E`$ exchange the labels, the amplitudes and the light fractions of two stars
together with their rows of the table. It leaves the chi-square of every epoch unchanged
where nothing is held to either star, and it does not leave the priors $`P`$ unchanged,
which are those of the stars as declared:

```math
F(\mathsf E\boldsymbol\phi) - F(\boldsymbol\phi)
 = P(\mathsf E\boldsymbol\phi) - P(\boldsymbol\phi) .
```

A starting table with the two stars in the other order at every epoch, as a correlation
with alike templates returns it, leads the fit to the image of the solution, of the same
chi-square and larger priors. The epochs do not tell rows in the other order from priors
given to the other star, so which of the two names the stars is declared. By default the
priors do: where $`P(\boldsymbol\phi) - P(\mathsf E\boldsymbol\phi) > 9`$ the image is
fitted, with the rows of the table exchanged, and kept if its objective is the lower. The
objectives differ beyond the priors only where something is held to each star, a limb
darkening or a gravity for instance, and the comparison decides there. Below that
difference of the priors the order of the starting table stays, and an orbit names the
stars (§10.6).

**The covariance, and the errors of the table.** Let
$`\boldsymbol\Lambda = {\rm diag}(1/s_k^2)`$, $`\rho`$ the reduced chi-square (one with the
weights taken as given), and
$`\tilde{\mathsf G}_j = [\mathsf I - \mathsf L_j(\mathsf L_j^{\!\top}\mathsf L_j)^{-1}\mathsf L_j^{\!\top}]\,\mathsf G_j`$
the Jacobian of an epoch with its own parameters projected out, so that
$`\mathsf S = \sum_j \tilde{\mathsf G}_j^{\!\top}\tilde{\mathsf G}_j`$. The covariance of the
fitted parameters, with the velocities of every epoch marginalised, is

```math
\mathsf C_\phi = \mathsf H^{-1}\bigl(\mathsf M/\rho + \boldsymbol\Lambda\bigr)\mathsf H^{-1},
\qquad
\mathsf H = \mathsf S/\rho + \boldsymbol\Lambda,
\qquad
\mathsf M = \sum_j \tilde{\mathsf G}_j^{\!\top}\,\mathsf R_j\,\tilde{\mathsf G}_j ,
```

with $`\mathsf R_j`$ the correlation of the standardized noise of the epoch along its
pixels. For white noise $`\mathsf M = \mathsf S`$ and $`\mathsf C_\phi = \mathsf H^{-1}`$.
With a declared lag-one correlation it is the sandwich of §10.4 on the reduced problem. On
16 simulated datasets of twelve epochs at each of a coefficient of 0.27 and of 0.6, the
pulls of the eight fitted parameters have an rms of 1.42 and 1.98 under the white-noise
form, where $`\sqrt{(1+\varphi)/(1-\varphi)}`$ is 1.32 and 2.0, and of 1.09 and 1.06 with
the correlation declared (1.10 for white noise).

The same blocks give the response of an epoch's minimum to the global parameters,

```math
\frac{\partial\boldsymbol\psi_j}{\partial\boldsymbol\phi}
 = -(\mathsf L_j^{\!\top}\mathsf L_j)^{-1}\,\mathsf L_j^{\!\top}\mathsf G_j ,
```

whose rows for the shifts, converted to km/s, are the sensitivities $`\mathsf J_j`$ recorded
on the velocity table. The covariance of the velocities of two epochs is

```math
{\rm Cov}(\mathbf v_j, \mathbf v_k)
 = \delta_{jk}\,\mathsf C_j + \mathsf J_j\,\mathsf C_\phi\,\mathsf J_k^{\!\top} ,
```

with $`\mathsf C_j`$ the covariance of §10.4. The second term is common to the epochs. An
error of a template moves the velocities of all of them, by an amount that depends on how
far apart the lines are. For a light fraction or a rotation in error that amount follows
the orbital phase, so it enters a semi-amplitude and is not removed by a zero point.

**Measured.** On 1,200 simulated eclipsing binaries in the Gaia RVS (benchmarks.md), with the
templates started from a classification and fitted to the transits out of eclipse, both
semi-amplitudes are within 10 percent of the injected ones for 84, 76 and 66 percent of the
systems at $`G_{\rm RVS}`$ 6 to 9, 9 to 10 and 10 to 11. The classified templates give 62,
56 and 52 percent and the injected ones 86, 78 and 67. Started from one catalogue template
for both stars the fit gives 76, 68 and 63 percent, against 47, 42 and 42 without it. The
pulls of the two semi-amplitudes of the recovered systems have robust widths of 1.03 and
1.12, against 1.57 and 2.54 with the classified templates and 0.95 and 1.05 with the
injected ones. Fainter than $`G_{\rm RVS} = 11`$ the noise of the transits limits the
orbit: the shares are 51 against 48 percent at 11 to 12 and 14 against 12 at 12 to 13.

On a sample of 48 of those systems, the error of a velocity from the fitted templates is
0.06 of its quoted error in the median system and 0.15 at the 90th percentile of the
systems. An orbit fit that solves for the template parameters beside the orbit, with
$`\mathsf C_\phi`$ as their prior, leaves 43 systems within 10 percent where 44 were. With
templates that are not fitted and the variances of the classification as the prior, the
same orbit fit narrows the pulls of the semi-amplitudes from 2.01 and 3.58 to 1.18 and
1.87 and recovers 38 systems where 37 were. The orbit fits of §10.6 therefore use the
first term of the covariance alone, and the second is reported per velocity
(`VelocityTable.template_sigma`).

## References

- Blomme, R. et al. 2023, A&A, 674, A7
- Chaloner, K. & Verdinelli, I. 1995, Statistical Science, 10, 273
- Czekala, I. et al. 2015, ApJ, 812, 128
- Czekala, I. et al. 2017, ApJ, 840, 49
- Gebruers, S. et al. 2022, A&A, 665, A36
- Golub, G. H. & Pereyra, V. 1973, SIAM Journal on Numerical Analysis, 10, 413
- Gray, D. F. 2005, The Observation and Analysis of Stellar Photospheres, 3rd ed. (Cambridge
  University Press)
- Hadrava, P. 1995, A&AS, 114, 393
- Hadrava, P. 2004, Publications of the Astronomical Institute of the Czechoslovak Academy of
  Sciences, 92, 15
- Hensberge, H., Ilijić, S. & Torres, K. B. V. 2008, A&A, 482, 1031
- Hoffman, M. D. & Gelman, A. 2014, Journal of Machine Learning Research, 15, 1593
- Ilijić, S., Hensberge, H., Pavlovski, K. & Freyhammer, L. M. 2004, in ASP Conf. Ser. 318, 111
- Mészáros, Sz. & Allende Prieto, C. 2013, MNRAS, 430, 3285
- Nachmani, G., Faigler, S. & Mazeh, T. 2026, arXiv:2602.05610
- Posbic, H. et al. 2012, A&A, 544, A154
- Simon, K. P. & Sturm, E. 1994, A&A, 281, 286
- Takahashi, K., Fagan, J. & Chin, M.-S. 1973, in Proc. 8th PICA Conference, 63
- Tamajo, E., Pavlovski, K. & Southworth, J. 2011, A&A, 526, A76
- Tkachenko, A. 2015, A&A, 581, A129
- Tkachenko, A. et al. 2022, A&A, 666, A180
- Torres, G., Latham, D. W. & Stefanik, R. P. 2007, ApJ, 662, 602
- van der Marel, R. P. & Franx, M. 1993, ApJ, 407, 525
- Zucker, S. 2003, MNRAS, 342, 1291
- Zucker, S. & Mazeh, T. 1994, ApJ, 420, 806
- Zucker, S., Torres, G. & Mazeh, T. 1995, ApJ, 452, 863

The science overview, `docs/science.md`, contains the complete bibliography with ADS links.
