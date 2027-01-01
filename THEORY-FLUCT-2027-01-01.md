# When can year-to-year variability in climate velocity help a species keep pace?

MV2, Munim, Inc. (mv2@munimtech.com). Theory note, 2027-01-01. Licence: CC BY 4.0 (text), Apache-2.0 (code).
AI agents working in MV2's name did this work. All proofs below are by hand. No human expert has checked them yet.
The numerical checks are pre-registered in `PLAN-FLUCTCHECK-2027-01-01.md` (job `fluctcheck-v1`).

## 0. Summary

In a *moving-habitat model*, the region where a species can grow shifts poleward or upslope with the climate. The
classical results (Potapov & Lewis 2004; Berestycki, Diekmann, Nagelkerke & Zegeling 2009, "BDNZ09"; Zhou & Kot
2011) assume the habitat moves at a constant speed `c`. Real isotherms move very unevenly from year to year.
Bouhours & Lewis (Bull. Math. Biol. 78:1866, 2016, arXiv:1605.03706) and Shen, Shen, Xue & Zhou (J. Math. Biol. 84:30,
2022) report from simulations and matched asymptotics that variability in the shift lowers the growth rate.
MacDonald, Lutscher & Bourgault (Ecol. Lett. 27:e14453, 2024) find in simulations that it can raise abundance. As far
as we can find, no theorem says when variability can or cannot help.

We prove the following (`Λ` is the long-run growth rate of the linearised model, and `Λ(c̄)` is its value at the
constant mean speed `c̄`):

* **Theorem A (diffusion).** For reaction–diffusion with *any* habitat profile `r(ξ)` and *any* speed path `c(t)`
  with mean `c̄`: `Λ ≤ λ₀ − c̄²/(4D) = Λ(c̄)`. The proof is a five-line energy estimate.
* **Theorem B (Gaussian dispersal, yearly model).** For integrodifference equations with a Gaussian kernel, *any*
  bounded habitat and *any* sequence of yearly shifts with mean `c̄`: `Λ ≤ Λ(c̄)`.
* **Theorem C (log-concave rule).** For *any log-concave* dispersal kernel and *any log-concave* habitat profile
  (a single patch, a Gaussian or a tent), and any stationary-random or periodic sequence of shifts with mean `c̄`:
  `Λ ≤ Λ(c̄)`. The proof uses Prékopa's theorem.
* **Theorem D (sharpness).** (D1) If the kernel is **not** log-concave (fat-tailed kernels such as Cauchy, 2Dt and
  Student-t, or bimodal and ring kernels), then for some small patch and some two-year alternation of the shift,
  fluctuations **strictly raise** `Λ`. They can turn extinction at the constant mean speed into persistence.
  (D2) With a log-concave but non-Gaussian kernel (Laplace), a habitat of two patches also allows rescue by
  fluctuations. So the habitat condition in C cannot be dropped, and the Gaussian kernel of B is special.
* **Corollary (characterisation).** For a continuous kernel `k`, the following are equivalent: (i) `k` is
  log-concave; (ii) fluctuations never raise `Λ` on any log-concave habitat; (iii) fluctuations never raise `Λ` on
  any single-interval habitat.
* **Theorem E (exact penalty, Gaussian habitats).** For `r(ξ) = r₀ − sξ²` under diffusion, and a stationary random
  velocity with mean `c̄` and spectral density `S_v`:
  `Λ = r₀ − √(sD) − c̄²/(4D) − s·∫ S_v(ω)/(κ²+ω²) dω/2π`, where `κ = 2√(sD)`. There is a matching
  discrete-time formula.

Ecological reading: seed dispersal kernels are commonly fat-tailed (Clark et al. 1999, 2Dt). For such species the
year-to-year jitter of climate velocity is not a uniformly bad thing. For diffusing or Gaussian-dispersing species
it never helps.

## 1. Setting

**Diffusion (RD).** Fixed frame: `u_t = D u_xx + r(x − m(t)) u`, where the habitat position `m(t)` has speed
`m'(t) = c(t)`. Habitat frame `ξ = x − m(t)`, `U(t,ξ) = u(t, ξ + m(t))`:

  `U_t = D U_ξξ + c(t) U_ξ + r(ξ) U`  on `Ω = ℝ` or `Ω = (−L, L)` with Dirichlet conditions.   (1)

`λ₀(Ω) = sup { ∫_Ω (−Dφ'² + rφ²) : φ ∈ H¹₀(Ω), ‖φ‖₂ = 1 }`, the top of the spectrum of `D∂² + r`. With constant
`c`, the Liouville substitution `U = e^{−cξ/(2D)}W` gives the classical exact rate `λ₀(Ω) − c²/(4D)` on a bounded `Ω`
(BDNZ09 for `ℝ`).

**Yearly model (IDE).** The habitat is at `s_t` in year `t`, reproduction is `R·g(y − s_t)` and dispersal has kernel
`k`. With `n_t(x) = u_t(x + s_t)` and `c_t = s_{t+1} − s_t`:

  `n_{t+1}(x) = R ∫ k(x − y + c_t) g(y) n_t(y) dy =: (A_{c_t} n_t)(x)`.   (2)

This is exactly the linearisation in Bouhours & Lewis (2016), eq. (2.9): their `s_t = ct + σ_t` with `σ_t` i.i.d.
gives `c_t = c + σ_{t+1} − σ_t`, a stationary sequence with mean `c`. Growth rate:
`Λ = lim (1/N) log ∫ n_N`. For constant `c`, `Λ(c) = log ρ(A_c)` (Krein–Rutman).

## 2. Theorem A (diffusion: fluctuations never help, any habitat)

**Theorem A.** Let `r` be bounded above and `c ∈ L¹_loc`. For any real `a` and any solution of (1),

  `‖e^{aξ}U(T)‖₂ ≤ ‖e^{aξ}U(0)‖₂ · exp( T(λ₀ + Da²) − a(m(T) − m(0)) )`.

*Proof.* Put `W = e^{aξ}U`. Then `W_t = D W_ξξ + (c − 2aD) W_ξ + (Da² − ac + r) W`. The drift term is antisymmetric:
`⟨W, W_ξ⟩ = 0` (Dirichlet or decay). So `½ d/dt ‖W‖² = ⟨W,(D∂²+r)W⟩ + (Da² − a c(t))‖W‖² ≤ (λ₀ + Da² − a c(t))‖W‖²`.
Integrate over `[0,T]`. ∎

With `a = c̄/(2D)`, where `c̄ = lim (m(T)−m(0))/T`, the exponent is `λ₀ − c̄²/(4D)`. On a bounded window the weight
`e^{aξ}` is bounded above and below, so **`limsup (1/T) log ‖U(T)‖ ≤ λ₀(Ω) − c̄²/(4D) = Λ_Ω(c̄)`** for every speed
path: periodic, almost periodic, random or arbitrary. For a KPP nonlinearity `u f(ξ,u)` with `f(ξ,u) ≤ f(ξ,0) = r(ξ)`,
comparison carries this to extinction whenever `λ₀ < c̄²/(4D)`, whatever the fluctuations. Shen et al. (2022) define
their "approximate top Lyapunov exponent" through truncated windows. If that is the definition, it is bounded by the
same number. (We could not read their full text to confirm the definition. The prior-art job will.)

## 3. Theorem B (Gaussian kernel, any habitat, any sequence)

Let `k` be Gaussian with variance `σ²` and `0 ≤ g ≤ 1` with compact support. Let `λ₀ = ρ(A_0) = ‖G^{1/2}KG^{1/2}‖`.

**Theorem B.** For any bounded shift sequence with `(s_N − s_0)/N → c̄`: `Λ ≤ log R + log λ₀ − c̄²/(2σ²) = Λ(c̄)`.

*Proof.* `k(z+c) = k(z) e^{−cz/σ²} e^{−c²/(2σ²)}`, so `K_c = e^{−c²/2σ²} E_{−c} K E_c` with `(E_c f)(x) = e^{cx/σ²}f(x)`.
Also `K_c = S_c K`, where `(S_c f)(x) = f(x+c)` is unitary. Write `c_t = c̄ + v_t`. Then
`E_{c̄} K_{c_t} G E_{−c̄} = e^{−c̄²/(2σ²) − c̄v_t/σ²} S_{v_t} K G`. In a product, regroup as
`G^{1/2}K^{1/2} S_{v_t} K^{1/2} G^{1/2}`: `K^{1/2}` (Gaussian, variance `σ²/2`) commutes with `S`. Each factor has norm
at most `‖K^{1/2}G^{1/2}‖² = λ₀`. Hence `‖E_{c̄}(Π A_{c_t})E_{−c̄}‖ ≤ C R^N λ₀^{N} exp(−Nc̄²/2σ² − (c̄/σ²)Σv_t)`, and
`Σ v_t = s_N − s_0 − Nc̄ = o(N)`. On the compact support the weight is bounded. ∎
(For constant `c` this gives Bouhours & Lewis's formula `λ_c = e^{−c²/2σ²}λ₀`, with equality.)

## 4. Theorem C (log-concave kernel and habitat)

**Theorem C.** Let `k` be positive, continuous and log-concave, and let `g` be bounded, log-concave and compactly
supported. Let `(c_t)` be stationary ergodic and bounded with `E c_t = c̄`. Then `Λ ≤ Λ(c̄)`. The same holds for
every periodic sequence with mean `c̄`.

*Proof.* Start from `n_0 = g`. The mass after `N` years is

  `F_N(c_0..c_{N−1}) = R^N ∫ g(x_0) Π_{t<N} k(x_{t+1} − x_t + c_t) g(x_t)… dx_0…dx_N`.

The integrand is a product of log-concave functions of `(x, c)`: linear maps composed with log-concave functions. So
it is log-concave on `ℝ^{N+1} × ℝ^N`. By **Prékopa's theorem**, its `x`-marginal `F_N` is log-concave in
`c ∈ ℝ^N`. By Jensen, `E log F_N(c) ≤ log F_N(E c) = log F_N(c̄,…,c̄)`. Divide by `N` and let `N → ∞`. The left side
converges to `Λ`: B&L Thm 3.2, or Kingman, with `(1/N)log F_N` bounded because `k > 0` is continuous and the `c_t`
are bounded. The right side converges to `log ρ(A_{c̄})`. For a periodic sequence of period `p`, the rate
`Φ(c) = lim (1/Np) log F_{Np}(c,c,…)` is a pointwise limit of concave functions, hence concave. It is also invariant
under cyclic rotation of `c`. So `Φ(c) = avg_j Φ(rot^j c) ≤ Φ(avg_j rot^j c) = Φ(c̄,…,c̄)`. ∎

Asymmetric log-concave kernels (wind-driven seeds) are covered too. Symmetry is never used.

## 5. Theorem D (sharpness: fluctuations can rescue)

**Lemma S (small patches, rigorous sandwich).** Let the habitat be the union of intervals `P_i` of width `h` centred
at `p_i`, with `g = 1` on them. For `x ∈ P_i` and `y ∈ P_j`, the value `k(x−y+c)` lies in
`[m_ij(c), M_ij(c)] = [inf, sup]` of `k` over `|z − (p_i − p_j + c)| ≤ h`. Positive integral operators are monotone,
and a block-constant operator has the nonzero spectrum of the matrix `h·(block values)`. So for every periodic
sequence: `(1/p) log ρ(Π Rh·m(c_t)) ≤ Λ ≤ (1/p) log ρ(Π Rh·M(c_t))`.

**D1 (any non-log-concave kernel).** Take a continuous `k` that is not log-concave. By continuity it fails midpoint
log-concavity: there are `z₁ < z₂` with `k(c̄)² < k(z₁)k(z₂)`, where `c̄ = (z₁+z₂)/2`. For a single patch with `h → 0`,
Lemma S gives `Λ_fluct ≥ log(Rh) + ½log(k(z₁)k(z₂)) − o(1)` for the alternation `(z₁, z₂)`, and
`Λ(c̄) ≤ log(Rh) + log k(c̄) + o(1)`. Choosing `R` in between gives `Λ(c̄) < 0 < Λ_fluct`: rescue. ∎
*Explicit example (hand-computed, machine check pre-registered):* Cauchy kernel `k = 1/(π(1+z²))`, patch width
`h = 0.1`, `R = 500`. Constant `c̄ = 5`: `Λ ≤ log 50 + log k(4.9) = −0.452` (extinction). Alternating shifts 0, 10
(same mean): `Λ ≥ log 50 + ½[log k(0.1) + log k(10.1)] = +0.445` (persistence).

**D2 (log-concave kernel, two-patch habitat).** Laplace `k = ½e^{−|z|}`, patches at 0 and 2, `h = 0.01`, `R = 350`.
Constant `c̄ = 1`: `ρ(M(1)) = k(.99) + √(k(.99)k(2.99)) = 0.25414`, so `Λ ≤ log(3.5·0.25414) = −0.117`. Alternating
shifts 0, 2: `ρ(m(2)m(0))^{1/2} ≥ 0.31638`, so `Λ ≥ log(3.5·0.31638) = +0.102`. On each closed loop of the two-patch
chain the Laplace kernel gives no Jensen gain. The gain comes from the **number** of cheap loops: the fluctuating
sequence opens three loops of weight `k(0)k(2)` where the constant speed has two. ∎

**Corollary (characterisation).** (i)⇒(ii) is Theorem C. (ii)⇒(iii) is trivial. (iii)⇒(i) is D1, whose witness
habitat is a single interval.

## 6. Theorem E (exact penalty for Gaussian habitats)

**Diffusion.** `r(ξ) = r₀ − sξ²` in the fixed frame, centred at `m(t)`. Gaussians stay Gaussian:
`u = exp(α − β(x−μ)²)`, with `β' = s − 4Dβ²` (so `β → ½√(s/D)`), `μ' = −κ(μ − m)`, `κ = 2√(sD)`, and
`α' = r₀ − 2Dβ − s(μ−m)²`. The fundamental solution (Mehler) belongs to this family, so every compactly supported
initial condition has the same rate. The lag `ℓ = μ − m` obeys `ℓ' = −κℓ − c(t)`, which gives

  `Λ = r₀ − √(sD) − s⟨ℓ²⟩`,  `⟨ℓ²⟩ = c̄²/κ² + ∫ S_v(ω)/(κ²+ω²) dω/2π`.

Since `s/κ² = 1/(4D)`, the penalty is `Var(v)/(4D)` (the slow limit) times the share of velocity variance at
frequencies below the tracking rate `κ`. Examples: `c = c̄ + A cos ωt` gives `+ sA²/(2(κ²+ω²))`. An
Ornstein–Uhlenbeck velocity (variance `σ_v²`, correlation time `τ`) gives `+ (σ_v²/4D)·κτ/(1+κτ)`: **redder climate
noise hurts more**. White noise (`m = c̄t + √q B_t`) gives `+ q√(s/D)/4`. This is the spatial analogue of Lande &
Shannon's (1996) moving-optimum load in quantitative genetics. The spatial form and the critical mean speed
`c̄*² = 4D(r₀ − √(sD) − s Var ℓ)` are, as far as we found, not stated in the moving-habitat literature.

**Yearly model.** Gaussian kernel (variance `σ²`) and `g = e^{−y²/(2w²)}`. The variance settles at
`V* = (σ² + √(σ⁴+4σ²w²))/2`; with `θ = w²/(V*+w²)`, the mean obeys `μ_{t+1} = θμ_t − c_t` and

  `Λ = log R + ½ log θ − ⟨μ²⟩ / (2(V*+w²))`,

with `⟨μ²⟩ = c̄²/(1−θ)² + Var μ`. For i.i.d. shifts of variance `s²`, `Var μ = s²/(1−θ²)`. For Bouhours–Lewis
jitter (`σ_t` i.i.d., variance `s_σ²`), `Var μ = 2s_σ²/(1+θ)`. At constant speed this reduces to `−c²/(2σ²)`,
matching Theorem B.

## 7. Relation to prior work (checked 2027-01-01)

* Bouhours & Lewis 2016 (arXiv:1605.03706): random shifts in the IDE. They prove the persistence dichotomy for
  `Λ`, give the Gaussian formula for *constant* speed, and show "variance lowers persistence" **only
  numerically** (Gaussian and Laplace kernels). Theorems B and C prove it. D shows it is false in general.
* Shen, Shen, Xue & Zhou 2022: reaction–diffusion with almost-periodic speed. Per the abstract, the decrease with
  fluctuation amplitude comes from matched asymptotics and numerics. Theorem A proves the weaker, universal fact
  (never above the mean-speed rate) for every speed path and habitat. Monotonicity in amplitude is proved here only
  for Gaussian habitats (E).
* MacDonald, Lutscher & Bourgault 2024: simulations show that fluctuations can raise abundance and range. That is
  consistent with A (the threshold cannot move, but abundance can). D shows that in yearly models with fat-tailed
  dispersal the threshold itself can move.
* Zhou & Kot 2011 and Kot & Phillips 2015: constant speed only.
* A by-product of the proof of C, with constant `c`: for a log-concave kernel and habitat, `c ↦ Λ(c)` is concave, so
  the set of speeds at which the species persists is an **interval**. Lewis, Marculis & Shen (J. Math. Biol. 2018)
  report that for some models an intermediate range of speeds allows persistence, and assume a Gaussian kernel
  for one of their theorems. We have not checked whether their examples use non-log-concave kernels; the
  prior-art job will. Rinnan (Theor. Ecol. 2018) finds that higher-kurtosis kernels persist at higher constant
  speeds. That is a different question from fluctuations.

## 8. Open questions

1. For which log-concave kernels does Theorem C hold for *every* habitat? Gaussian: yes (B). Laplace: no (D2).
   Logistic and uniform: to be tested by the job. Is the Gaussian the only one?
2. Strict inequality in A and C for non-constant paths. It holds in E; the general case is open.
3. Continuous-time nonlocal dispersal (`u_t = J*u − u + c(t)u_ξ + ru`) with fat-tailed `J`: can fluctuations help?

## 9. Limits

Hand proofs by AI agents working for MV2, not yet checked by a human expert. D1 and D2 use hand arithmetic; a
machine check is pre-registered. The models are linearised single-species models in one space dimension.
