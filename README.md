# Halo Probing: A Local-Scale Sampling Operator for Adaptive Particle Discretizations

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24420333.svg)](https://doi.org/10.5281/zenodo.24420333)

**光晕探测：自适应粒子离散中的局部尺度采样算子**

Technical preprint · 2026-11-21 · Chris Liu

---

## Abstract

In adaptive particle discretizations, the smoothing length `h` must remain consistent with the
local inter-particle spacing. We introduce and analyze **halo probing**: a set of massless
virtual probe points is placed around each particle along fixed directions, the number of
particles within a sphere centered on each probe is counted, and the count is inverted into a
local length scale. We give a formal definition, show that the resulting observable is a
**zeroth-order (number-density) statistic**, derive its sampling-noise floor, and evaluate seven
uses on a single sphere-entry benchmark.

The observable is equivalent to a local number density and is therefore insensitive to
anisotropy of the particle arrangement. Using it to smooth `h` loses about 12% of local
detail; using it to detect isolated structures yields insufficient sensitivity and specificity;
using it to estimate an anisotropic smoothing length fails on rotated lattices and is
equivalent to a direct construction from neighborhood basis vectors. The only use with a
positive effect is **selecting the placement direction of child particles in a split
operation** by means of directional spacing: density noise is reduced by 41% where a resolvable
void exists, and the effect is neutral on uniform arrangements.

**Keywords**: smoothed particle hydrodynamics; adaptive particle methods; smoothing length;
local scale estimation; meshfree methods; halo probing

---

## 1. Introduction

### 1.1 Problem

In smoothed particle hydrodynamics (SPH) and its adaptive variants, the smoothing length `h_i`
determines the kernel support and is conventionally tied to the local inter-particle spacing
`s_i` (for the cubic-spline kernel, `h ≈ 1.15 s`). When this ratio is violated, the number of
neighbors inside the support departs from its design value, the density estimate acquires a
systematic bias, and the pressure field is distorted accordingly.

Mismatch arises from two sources:

1. **Scale transition.** Across a fine/coarse boundary `h` is spatially discontinuous, and
   particles in the transition band interact through mixed widths `hij = (h_i + h_j)/2`.
2. **Arrangement drift.** Splitting, merging and advection move the particle arrangement away
   from the regular lattice used at initialization, so that the actual spacing no longer equals
   the nominal spacing implied by the mass density.

A local length-scale observable that is **independent of `h` itself** is therefore required.
Halo probing is introduced for this purpose.

### 1.2 Contributions

1. A formal definition of the construction and of its parameter constraints (§2).
2. Proof that the observable is a zeroth-order statistic of the local number density, a
   derivation of its sampling-noise floor, and an analysis of its insensitivity to
   anisotropy (§3).
3. An evaluation of seven uses on a common benchmark, reporting all outcomes including the
   negative ones (§5).
4. Identification of the only use with a positive effect, together with its applicability
   conditions (§5.4).

---

## 2. Definitions

### 2.1 Particle system

Let `X = {x_i} ⊂ ℝ³` be a particle set, where particle `i` carries mass `m_i`, velocity `v_i`
and smoothing length `h_i`. The construction introduces no additional degrees of freedom: probe
points carry no mass, momentum or energy and enter only through counting.

### 2.2 Probe set and probe measure

Given a direction set `U = {u_k}`, `‖u_k‖ = 1`, `k = 1..K`, and an offset `δ > 0`, define the
probe points

```
p_{i,k} = x_i + δ u_k
```

and the probe measure

```
n_{i,k} = |{ j : ‖p_{i,k} − x_j‖ < R }| ,     R > 0 .
```

The map

```
T_i : X ↦ ( n_{i,1}, …, n_{i,K} )
```

is called the **probe operator** of particle `i`.

### 2.3 Directional spacing and composite scale

Under a locally uniform and isotropic arrangement the counts satisfy

```
E[ n_{i,k} ] = n(x_i) · V_R ,        V_R = (4π/3) R³ ,
```

from which the directional spacing and the composite scale are defined as

```
s_{i,k} = R · ( 4.19 / n_{i,k} )^(1/3) ,        4.19 = 4π/3
ĥ_i     = (1.15 / K) · Σ_k s_{i,k} .
```

The factor `1.15` is the spacing-to-smoothing-length convention of the cubic-spline kernel.

### 2.4 Transition band and relaxation

A transition band is delimited by the largest jump of `h` within the neighborhood, and `h` is
updated by relaxation:

```
B = { i : max_{j∈N(i)} |h_i − h_j| > τ h_i }
h_i ← (1 − α) h_i + α ĥ_i ,   i ∈ B
h_i ← h_i ,                   i ∉ B ,
```

where `τ` is the band threshold and `α` the relaxation coefficient.

### 2.5 Parameter constraint

The counting sphere must lie inside the neighbor-search radius, hence

```
δ + R ≤ 2 h
```

is a hard constraint; if violated, probe points fall outside the neighbor list and the counts
are incomplete.

---

## 3. Analysis

### 3.1 Neutrality with respect to conserved quantities

Probe points do not participate in transport, so the construction is strictly neutral with
respect to mass, momentum and energy conservation. It changes only the observable, not the
discrete system itself.

### 3.2 Decoupling from `h`

The counts `n_{i,k}` depend only on particle positions and on `(δ, R)`; they do not depend on
`h_i`. This distinguishes the construction from re-estimating `h` from the neighbor list, which
defines the neighborhood through `h` and thus forms a circular dependency.

### 3.3 Statistical order: a zeroth-order, anisotropy-blind quantity

`n_{i,k}` measures the local **number density**. Consider two particle sets with identical
local number density, one of which is an anisotropically stretched lattice. The two are
indistinguishable in `E[n_{i,k}]`. Consequently:

- `s_{i,k}` may be interpreted as a spacing only under the assumption of **local isotropy**;
- in general it is a directional projection of the density, not a metric quantity.

The effect is directly observable. On a lattice obtained by 2×2×1 block merging (principal
spacings in the ratio 2:1), the six-direction count ratio is only 1.02–1.05, whereas the ratio
of directional nearest-neighbor distances is 1.06.

### 3.4 Sampling noise

The counting process is approximately Poisson, `Var[n] ≈ n V_R`, and since `s ∝ n^(−1/3)`,

```
σ_s / s ≈ (1/3) · (n V_R)^(−1/2) .
```

Averaging over `K` directions reduces the noise by `1/√K`. With `n V_R ≈ 10` this gives about
±10% per direction and ±4% for `K = 6`. **This is the smoothing floor of the observable**: no
update based on it can be smoother than this.

### 3.5 Locality and cost

The probe support is of order `max(δ, R)`, comparable to the kernel support, and the
construction introduces no global coupling. Each evaluation amounts to `K` neighborhood
counts and does not increase the complexity of the neighbor search.

---

## 4. Uses

| No. | Use | Form |
|---|---|---|
| U1 | Scale self-consistency | Measure the local mismatch `ε_i = ĥ_i/h_i − 1` |
| U2 | Scale-transition smoothing | Relaxation within the band (§2.4) |
| U3 | Directional sampling | Treat `{s_{i,k}}` as `K` directional density projections |
| U4 | Cross-representation sampling | Place probes inside another representation's domain and read the field there |

---

## 5. Evaluation

### 5.1 Benchmark and implementation

Sphere entry into a tank of `0.30 × 0.35 × 0.30 m` with a water depth of `0.20 m`, sphere
radius `0.03 m`, impact speed `2 m/s`, simulated to `T = 0.12 s`. Two discretizations are
compared:

- **A (uniform fine)**: `h = 0.008 m`, 25 725 particles;
- **B (adaptive)**: `h = 0.008 m` in the fine region and `h = 0.014 m` in the coarse region,
  7 420 particles.

All comparisons use a single-variable switch: apart from the construction being evaluated, the
time-step policy, neighbor search and boundary treatment are held fixed.

### 5.2 Results

| Use | Criterion | Outcome | Verdict |
|---|---|---|---|
| U2 smoothing, both sides | Lower noise without loss of accuracy | Band `|Δh|/h` falls from 0.260 to 0.231; peak splash height falls from 0.3406 m to 0.2989 m (**−12%**) | No |
| U2 smoothing, coarse side only | As above | Band jump rises from 0.307 to 0.334 | No |
| U3 isolated-structure detection | Sensitivity and specificity | 5/5 for single-particle fragments; 0/74 for 6- and 69-particle fragments; 15 false positives in the bulk | No |
| U3 anisotropy estimation, fixed axes | Rotation invariance and unbiasedness (error < 5%) | A rotated isotropic lattice reports spurious anisotropy of 1.08–1.49 | No |
| U3 anisotropy estimation, adaptive axes | As above | Pointwise equivalent to taking the lengths of the neighborhood's reduced basis (0.0%; 24.4% under jitter; 2.3–7.4% under thinning) | No |
| U3 split placement, count-based | Lower density noise after splitting | Noise rises by 18% on the merged state | No |
| **U3 split placement, directional distance** | As above | 0.0291 → **0.0170** where a resolvable void exists; neutral (±3%) on uniform arrangements | **Yes (narrow)** |

### 5.3 Failure mechanisms

**U2.** A fine particle probing toward the coarse side sees inherently fewer neighbors in its
counting sphere; `T` therefore judges the local scale to be larger and raises the fine-side
`h`. The smoothing succeeds numerically, at the cost of erasing fine-scale resolution. The same
holds at a free surface, where the missing neighbors are geometric rather than a sign of
sparseness.

**U3 (anisotropy estimation).** Estimating an anisotropic smoothing length requires first
determining the local principal axes; any estimator that determines those axes (reduced basis,
structure tensor) also yields the corresponding lengths. The probe points are therefore
informationally redundant with respect to the quantity they are meant to supply, and adaptive
orientation is pointwise equivalent to its direct counterpart.

### 5.4 The only positive result: split-direction selection

For a two-child split, the conventional implementation places the children at
`x_i ± 0.25 h_i x̂`. The alternative selects

```
u* = argmax_k s_{i,k}          (directions without neighbors are set to +∞)
x_{child±} = x_i ± 0.25 h_i u* .
```

| Case | Before split | Fixed `±x` | Count-based | Directional distance |
|---|---|---|---|---|
| Regular lattice with a z-normal void | 1.0024 ± 0.0007 | 0.9856 ± 0.0291 | 0.9972 ± 0.0170 | **0.9972 ± 0.0170** |
| Merged, non-lattice arrangement | 1.0096 ± 0.0292 | 1.0218 ± 0.0497 | 1.0314 ± 0.0585 | 1.0241 ± 0.0511 |

**Applicability.** The rule is enabled only where a **resolvable void** exists
(`s_{i,k} = ∞` or well above the median spacing in some direction); otherwise the fixed axis is
retained. The improvement concerns defect repair rather than global accuracy.

### 5.5 Condition for cross-representation sampling

If the probe points are to couple two representations (particle ↔ grid or height field), the
observable becomes an **integral over the kernel support**. A small number of probe points is
then insufficient as a quadrature: for a planar interface the missing fraction is 0.1878, the
six-direction template yields 2.099 (error 1018%, because only one probe lies on the far side),
and a dense quadrature (24³) yields 0.1854 (error 1.3%). **This use requires a dense sampling
template, not a fixed six-direction template.**

---

## 6. Discussion

### 6.1 Relation to existing constructions

| Construction | Relation |
|---|---|
| Ghost / halo cells on a grid | Same idea of extra sampling near a boundary; region-level buffer versus per-particle probes |
| Meshfree stencils | Same fixed-direction template; stencils construct differential operators, whereas probes observe a length scale |
| Variable-`h` SPH (`h ∝ (m/ρ)^(1/d)`) | Same target; neighbor list versus independent probes |
| Kernel density estimation | `n_{i,k}` is an unweighted, unnormalized spherical-window counting estimate |
| Anisotropic kernels (ellipsoidal support) | Estimation of `H` is shown in §5.3 to be equivalent to neighborhood basis vectors, hence not independent information |

### 6.2 Where the information sits

Combining §3 and §5, the observable is a coarse sampling of `(ρ, ∇ρ, neighborhood set)`: its
zeroth-order component corresponds to number density and its directional component to the
density gradient. The only information not directly available from these three is the ability
to **sample at positions where no particle sits** (U4); the integral-type requirement of U4,
however, exceeds what a sparse template provides (§5.5).

---

## 7. Limitations and applicability

**Conditions under which the construction is meaningful**

- The arrangement is approximately isotropic within the probe support, so that `s_{i,k}` can be
  read as a spacing;
- The scale transition is resolved (band width `≳ 2h`);
- `δ + R ≤ 2h`.

**Conditions under which it is not**

- The anisotropy of the arrangement is itself the target quantity (§3.3);
- The transition band is narrower than the kernel support, so statistical noise dominates;
- The application requires an integral over a region (§5.5).

**Uses evaluated without gain**: smoothing of `h` (U2), isolated-structure detection,
anisotropic smoothing-length estimation, and count-based placement (U3).

---

## 8. Conclusion

Halo probing provides a local length-scale observable decoupled from `h`, whose statistical
order is zeroth (number density) and whose noise floor is
`(1/3)(nV_R)^(−1/2)/√K`. A systematic evaluation on a common benchmark shows that it should
not be used for scale smoothing, structure detection or anisotropy estimation. Its feasible and
beneficial use is **guiding the placement direction of child particles in a split operation**
by means of directional spacing, limited to resolvable voids. Coupling across representations
requires a dense sampling template.

Future work: (i) integrate the placement rule into an adaptive solver's split operator and
evaluate it end to end; (ii) examine the dense-template form of U4 in a system that actually
possesses a second representation.

---

## References

1. Gingold R. A., Monaghan J. J. Smoothed particle hydrodynamics: theory and application to
   non-spherical stars. *Monthly Notices of the Royal Astronomical Society*, 1977.
2. Monaghan J. J. Smoothed particle hydrodynamics. *Annual Review of Astronomy and
   Astrophysics*, 1992.
3. Xu R., Stansby P., Laurence D. Accuracy and stability in incompressible SPH (ISPH) based on
   the projection method and a new approach. *Journal of Computational Physics*, 2009.
4. Akinci N., Akinci G., Teschner M. Versatile surface tension and adhesion for SPH fluids.
   *ACM Transactions on Graphics*, 2013.

> These references serve only to locate the kernel, variable-smoothing-length and
> color-field constructions referred to in the text; no new claim is attributed to them.
