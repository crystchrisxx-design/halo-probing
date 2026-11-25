# Halo Probing: A Local-Scale Sampling Operator for Adaptive Particle Discretizations

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24420332.svg)](https://doi.org/10.5281/zenodo.24420332)


Preprint · version 7 · 2026-11-25 · Chris Liu

**Published version**: [10.5281/zenodo.24530413](https://zenodo.org/records/24530413) ·
**Concept DOI**: [10.5281/zenodo.24420332](https://doi.org/10.5281/zenodo.24420332)

---

## Abstract

In adaptive particle discretizations, the smoothing length `h` must remain consistent with the
local inter-particle spacing. We introduce and analyze **halo probing**: a set of massless
virtual probe points is placed around each particle along fixed directions, the number of
particles within a sphere centered on each probe is counted, and the count is inverted into a
local length scale. We give a formal definition, show that the resulting observable is a
**zeroth-order (number-density) statistic**, derive its sampling-noise floor, and evaluate eight
uses on a single sphere-entry benchmark.

The observable is equivalent to a local number density and is therefore insensitive to
anisotropy of the particle arrangement. Using it to smooth `h` loses about 12% of local
detail; using it to detect isolated structures yields insufficient sensitivity and specificity;
using it to estimate an anisotropic smoothing length fails on rotated lattices and is
equivalent to a direct construction from neighborhood basis vectors. The only use with a
positive effect is **selecting the placement direction of child particles in a split
operation** by means of directional spacing: density noise is reduced by 41% where a resolvable
void exists, and the effect is neutral on uniform arrangements.

We then develop the construction into a **transition-band algorithm** for hybrid
particle/level discretizations: a legality gate (band width, seam curvature, level
resolution), analytic or dense-stencil compensation of the missing kernel contribution,
density-driven spawning of new particles, and a conservative particle↔cell transfer.
Measured on synthetic seam benchmarks, the seam layer density rises from 0.77 ρ0 to
0.96 ρ0 once particles are spawned from the level, spawned particles reproduce the target
density to 0.8%, and the transfer conserves mass and momentum to 10⁻¹⁷ per operation.
The seam result is reproduced on the flow field of an independent
mature solver (PySPH, three-dimensional dam break): converting the bottom 45% of the mass to
a level representation reduces the degrees of freedom by 39.8% while lowering the mean seam
density error from 10.8% to 4.4%. The same solver reproduces the Martin & Moyce (1952)
dam-break front within 0.22 column widths, which sets the error budget against which any
hybrid must be judged. Repeated round trips, however, project the fine structure onto the
level representation: the weighted variance of a mass distribution grows by 11% after one
round trip, which bounds the algorithm to predominantly one-way conversion.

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
5. A transition-band algorithm that turns the construction into a usable hybrid interface,
   with quantified legality conditions, compensation accuracy, conservative transfer and
   long-term consistency limits (§6).

---

## 2. Definitions

### 2.1 Particle system

Let `X = {x_i} ⊂ ℝ³` be a particle set, where particle `i` carries mass `m_i`, velocity `v_i`
and smoothing length `h_i`. The construction introduces no additional degrees of freedom: probe
points carry no mass, momentum or energy and enter only through counting.


**Table 1.** Notation used throughout the paper.

| Symbol | Meaning |
|---|---|
| `x_i, v_i, m_i, h_i` | position, velocity, mass and smoothing length of particle `i` |
| `W`, `W_ij` | cubic-spline kernel, `W(|x_i − x_j|; h)` |
| `δ, R, K` | probe offset, counting radius, number of probe directions |
| `p_{i,k}, n_{i,k}, s_{i,k}` | probe point, probe count, directional spacing |
| `ĥ` | composite scale estimator |
| `φ(x)` | signed distance to the seam (seam at `φ = 0`) |
| `κ` | principal curvature of the seam; `R_min = 1/κ_max` |
| `Δ_L` | cell size of the level representation |
| `ρ_L` | density of the level representation |
| `B` | linear B-spline (partition of unity) used in the transfer |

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

is called the **probe operator** of particle `i` (Figure 1).

![Figure 1](halo-probes.png)

**Figure 1.** Probe geometry for one particle in three dimensions: the particle `i` (filled
dot), the six probe points `p_{i,k}` at offset `δ = 0.6h` (open circles), and the counting
sphere of radius `R = 1.2h` attached to one probe, together with the neighbours it counts
(grey dots). The construction carries no mass, momentum or energy.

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

The estimator is **calibrated, not exact**: on a regular lattice it returns `ĥ/h = 1.033`
(deterministic, spread < 10⁻⁴ for 3375 particles; 1.039 for a 4096-particle region, so the
bias is weakly region-dependent), a bias of about +3–4% that the `1.15` factor absorbs. The bias depends on `(δ, R)` and on the kernel, so it must be re-measured if
those parameters change. It is also geometry-dependent: particles at a free surface read
`ĥ/h ≈ 1.15`, because they miss neighbours rather than being sparse.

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

The counting process is approximately Poisson with mean `n ≡ E[n] = ρ V_R`, hence
`Var[n] ≈ n`, and since `s ∝ n^(−1/3)`,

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

**Table 2.** Uses examined in this work.

| No. | Use | Form |
|---|---|---|
| U1 | Scale self-consistency | Measure the local mismatch `ε_i = ĥ_i/h_i − 1` |
| U2 | Scale-transition smoothing | Relaxation within the band (§2.4) |
| U3 | Directional sampling | Treat `{s_{i,k}}` as `K` directional density projections |
| U4 | Cross-representation sampling | Place probes inside another representation's domain and read the field there; developed into a full transition algorithm in §6 |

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

**Table 3.** Evaluation of the uses on the sphere-entry benchmark.

| Use | Criterion | Outcome | Verdict |
|---|---|---|---|
| U1 scale self-consistency | Bias and response to arrangement drift | Regular lattice: `ĥ/h = 1.033` ± 0.000; a 2:1 coarsened patch reads **2.22** (2.15×); free-surface particles read ≈ 1.15 | Measurement works, but drift and an under-sized `h` are indistinguishable |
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

**Table 4.** Split-direction selection: density noise before and after splitting.

| Case | Before split | Fixed `±x` | Count-based | Directional distance |
|---|---|---|---|---|
| Regular lattice with a z-normal void | 1.0024 ± 0.0007 | 0.9856 ± 0.0291 | 0.9972 ± 0.0170 | **0.9972 ± 0.0170** |
| Merged, non-lattice arrangement | 1.0096 ± 0.0292 | 1.0218 ± 0.0497 | 1.0314 ± 0.0585 | 1.0241 ± 0.0511 |

On the regular lattice (case 1) the count-based and the directional variant coincide
(0.9972 ± 0.0170): the empty direction is both the sparsest count and the farthest neighbour,
so no distinction can be made there. On the merged, non-lattice arrangement (case 2) the
count-based variant is 18% noisier than the fixed axis, while the directional variant is
within 3% of it. The advantage is thus specific to *directional distance* on a resolved void.

**Applicability.** The rule is enabled only where a **resolvable void** exists
(`s_{i,k} = ∞` or well above the median spacing in some direction); otherwise the fixed axis is
retained. The improvement concerns defect repair rather than global accuracy.

### 5.5 Condition for cross-representation sampling

If the probe points are to couple two representations (particle ↔ grid or height field), the
observable becomes an **integral over the kernel support**. A small number of probe points is
then insufficient as a quadrature: for a planar interface the missing fraction is 0.1878, the
six-direction template yields 2.099 (error 1018%, because only one probe lies on the far side),
and a dense quadrature (24³) yields 0.1854 (error 1.3%). **This use requires a dense sampling
template, not a fixed six-direction template.** The percentages in this paragraph are
relative to the *missing fraction*; §6.2 reports the same template relative to the *total
density*, which is why the same six-probe template appears as 1018% in this paragraph and as +102%
in §6.2: the deficit is about 10% of `ρ0`, so an eleven-fold overestimate of the deficit
becomes a doubling of the total.

---

## 6. Transition-band algorithm

A hybrid discretization exchanges material between particles and a second representation
(here called the *level*) across a seam. The level is treated as a source of two quantities:
a density field `ρ_L(x)`, obtained from the level's own state (in the tests, by averaging the
adjacent cells), and the geometric seam `φ(x) = 0` that separates the two representations. The construction is used at a seam particle to
measure what its kernel support is missing on the far side, and to decide where new
particles may be placed. The algorithm has four parts: a legality gate, deficit
compensation, density-driven spawning, and a conservative transfer. All results below are
from the planar and spherical seam benchmarks described in the text; particle spacing is
`s = 10 mm` and `h = 11.5 mm` throughout. Figure 2 summarises the geometry and the defining
expressions.

![Figure 2](halo-transition.png)

**Figure 2.** Transition-band algorithm. Left: a two-dimensional section through the seam
`φ(x) = 0`; the level region `Ω_L` occupies the upper half, the kernel support of radius `2h`
is dashed, the part of the support beyond the seam (`Ω_L ∩ supp W`) is shaded, the four
in-section probes are shown (the three-dimensional set is `K = 6`: `±x, ±y, ±z`), and the
dense stencil `K³` samples the level side. Right: the six defining expressions — compensation
of the missing kernel contribution, probe set, probe count, local scale, legality criteria,
and conservative transfer.

### 6.1 Legality gate

Legality is decided per particle from the signed distance field (SDF) of the seam. Three
rules are imposed, each derived from a measured failure mode:

**Table 5.** Legality rules of the transition gate.

| Rule | Criterion | Measured consequence of violation |
|---|---|---|
| R1 band | `|sdf| ≤ 2h` | outside the band there is no deficit to compensate |
| R2 curvature | `R_min ≥ 5h` | at `R/h = 2.5` compensation overshoots by 20–40%; at `1.5` it recovers only 42–57% |
| R3 level resolution | `Δ_level ≤ 2h` | a coarser level cannot represent the seam |

`R_min` is obtained from the two principal curvatures of the SDF Hessian restricted to the
tangent plane; no additional geometric input is required. The sampling template follows
from the curvature: `R_min ≥ 20h` admits an analytic planar treatment; `5h ≤ R_min < 20h`
requires a dense stencil (512–1000 points).

Gate behaviour on synthetic seams (`h = 11.5 mm`, 4000 sample points):

**Table 6.** Gate behaviour on synthetic seams.

| Seam | In band | Legal | Rejected | Analytic | Dense |
|---|---|---|---|---|---|
| plane | 453 | 453 | 0 | 453 | 0 |
| sphere, `R = 10h` | 420 | 420 | 0 | 0 | 420 |
| sphere, `R = 3h` | 37 | 0 | **37** | 0 | 0 |
| sphere, `R = 2h` | 17 | 0 | **17** | 0 | 0 |
| wave, `A = h`, `λ = 10h` | 453 | 186 | **267** | 44 | 142 |

On a wavy surface about 41% of band particles are rejected: the algorithm withholds the
conversion rather than performing an unsupported one.

### 6.2 Compensation of the missing kernel contribution

A particle on the seam loses the part of its kernel support that lies beyond the seam; for
the planar benchmark the aggregate deficit is **9.9%** (`ρ/ρ0 = 0.901`). Compensating that
fraction requires a quadrature over the far side:

**Table 7.** Compensation of the missing kernel contribution.

| Scheme | Points | Seam `ρ/ρ0` | Error |
|---|---|---|---|
| particles only | — | 0.901 | −9.9% |
| six-direction template | 6 | 2.025 | **+102%** |
| dense volume stencil, `8³` | 512 | 0.998 | −0.2% |
| dense volume stencil, `16³` | 4096 | 0.999 | −0.1% |
| dense volume stencil, `24³` | 13 824 | 1.028 | +2.8% |

The six-direction template does not merely lack precision: on a plane only one of its six
probes lies beyond the seam, so it overestimates the missing fraction by a factor of ~11.
Directional stencils (`K` directions × `M` shells) do not remedy this — adding angular
resolution from 6 to 104 points moves the error only from +56% to +31%, because the
limiting factor is the *radial* integration. For a planar seam the integral is available in
closed form (a one-dimensional integral, O(1) cost), which removes the sampling error
altogether.

Curvature limits the stencil approach. With a spherical level region, the recovered
fraction of the true deficit is:

**Table 8.** Curvature sensitivity of the compensation.

| `R0/h` | Recovered fraction | `ρ/ρ0` error |
|---|---|---|
| 5.0 | 0.82–0.95 | −0.4 … −1.3% |
| 2.5 | 1.2–1.4 | +0.9 … +1.7% |
| 1.5 | 0.42–0.57 | −1.9 … −2.6% |

Increasing the number of stencil points from 64 to 1000 does not change these numbers: the
residual is a discrepancy between the discrete particle sum and the continuous level
representation at unresolved curvature, not a sampling error. This is the same resolution
floor that prevents sub-`5h` structures (droplets) from being represented at all.

### 6.3 Density-driven spawning

When a level region is refined back into particles, the probe positions cannot define the
particle count. For a `200 × 200 × 23 mm` region at `h = 11.5 mm` the target density
requires 920 particles, whereas the probe set of the adjacent seam supplies 361 — a factor
of 2.5. (The thinning argument uses this thin region; the spawning test below uses a thicker
`200 × 200 × 100 mm` region so that an interior exists.) The probes also lie on a fixed-radius shell (`δ = 0.6h`), which cannot fill a
region of thickness `2h` and would imprint a shell structure.

The count must therefore follow the density (`V/s³`, with `s = h/1.15`), the positions a
jittered lattice, and the probe data a small orientation correction (≤ 0.15 `s`) towards the
emptiest direction. Masses are `ρ(x) s³`, deducted from the level. Results:

**Table 9.** Density-driven spawning.

| Quantity | Value |
|---|---|
| spawned particles in a `200 × 200 × 100 mm` region | 4000 (required: 4000) |
| interior density of spawned particles | **1.008 ± 0.035** |
| seam top layer, particles only → after spawning | **0.774 → 0.962** |
| layers away from the seam | 0.9256 → 0.9258 (unchanged) |

### 6.4 Conservative transfer

Restriction (particle → cell) uses a linear B-spline that satisfies a partition of unity;
prolongation distributes each cell's mass among the particles in proportion to the same
weights. In a one-dimensional test, one round trip leaves mass and momentum residuals of
1.4 × 10⁻¹⁷.

### 6.5 Long-term consistency

Repeated round trips are conservative but not idempotent. For a Gaussian mass distribution
the weighted variance grows by 11% after a single round trip and by a factor 3.8–5.7 after
100 round trips (two prolongation variants), while mass is conserved to 1.4 × 10⁻¹⁴. The
exchange operator projects the distribution onto what the level can represent; the
sub-cell structure is not recovered. The algorithm is therefore intended for predominantly
**one-way conversion**; repeated back-and-forth transfer across the same seam is not
advisable.

### 6.6 Pipeline

**Table 10.** The six stages of the transition pipeline.

| Stage | Operation | Measured outcome |
|---|---|---|
| S1 measure | six-direction counts and directional spacing | anisotropy 1.005; spacing 10.0 mm |
| S2 gate | R1–R3 legality, template selection | plane: 16 analytic / 184 outside band |
| S3 compensate | analytic (plane) or dense stencil (curved) | planar fractions 0.363 / 0.188 / 0.033; curved `8³` point estimate 0.144 |
| S4 spawn | density-driven lattice + probe micro-orientation | 4000 = required 4000 |
| S5 transfer | restriction / prolongation | mass drift 2.2 × 10⁻¹⁶ |
| S6 audit | conservation, density, legality statistics | seam 0.774 → 0.962; spawned 1.008 ± 0.035 |

Taken together, the algorithm converts a local measurement construction into a usable hybrid
interface with explicit, measured validity conditions.

### 6.7 Validation on a mature solver

The transition results above were obtained with the reference implementation. To exclude an
implementation artefact, the frozen-field test was repeated on the flow field of an
independent, mature solver: PySPH 1.0b2 (WCSPH), three-dimensional dam break, 9360 fluid
particles, particle spacing 0.04 m, `h = 0.052 m`, snapshot at `t = 0.45` (the full
simulation contains 24 672 particles including boundaries and runs in 65 s). The lowest 45%
of the mass by vertical position was converted to level cells, and the seam was compensated
with the analytic plane solution.

**Table 11.** Transition applied to the flow field of an independent mature solver (PySPH, 3-D dam break).

| Quantity | Result |
|---|---|
| degrees of freedom | 5148 particles + 491 cells = **−39.8%** |
| seam band (2234 particles), mean error | **10.78% → 4.38%** |
| median | 3.13 → **1.16%** |
| 95th percentile | 34.5 → **17.2%** |
| all retained particles, mean error | 1.90% (p95 13.1%) |
| mass / momentum residual | 1.1 × 10⁻¹³ / 2.3 × 10⁻¹³ (relative ≈ 2 × 10⁻¹⁶) |

The same trade-off appears on a foreign flow field: the mean seam error is roughly halved,
the degrees of freedom fall by about 40%, and the tail of the error distribution remains
(17% at the 95th percentile).

A separate control on the reference implementation shows that the level cell size must match
the particle support. Converting the same snapshot with cell sizes of 1.4, 2.0 and 3.0
particle spacings (`s = h/1.15`) gives mean seam errors of 6.34%, **3.83%** and 4.68%
respectively: cells finer than about `2s` become under-populated (two to three particles per
cell) and their density becomes noisy. The optimum, `≈ 2s ≈ 1.7h`, lies inside the `Δ ≤ 2h`
criterion of §6.1.

### 6.8 Comparison with experimental data

The accuracy of the mature solver itself was quantified against two published dam-break
experiments whose digitised data are distributed with the solver: Martin & Moyce (1952) and
Koshizuka & Oka (1996). The front position `Z/L` is plotted against `T = t√(2g/L)` in Figure 3.

![Figure 3](dambreak_vs_exp.png)

**Figure 3.** Front position of the mature solver (PySPH, solid line) against the
Martin & Moyce (1952) and Koshizuka & Oka (1996) dam-break experiments, in the standard
dimensionless variables. The simulated front runs ahead at large `T` (RMS deviation
0.22–0.31 column widths).

**Table 12.** Front position of the mature solver against two dam-break experiments.

| `T` | PySPH `Z/L` | Koshizuka & Oka | Martin & Moyce (1) | Martin & Moyce (2) |
|---|---|---|---|---|
| 1.0 | 1.51 | 1.40 | 1.33 | 1.33 |
| 2.0 | 2.61 | 2.30 | 2.35 | 2.30 |
| 3.0 | 3.96 | 3.47 | 3.79 | 3.64 |

**Table 13.** Deviation of the mature solver from the two experiments.

| Comparison | RMS (`Z/L`) | maximum deviation |
|---|---|---|
| versus Koshizuka & Oka (1996) | 0.306 | 0.575 |
| versus Martin & Moyce (1952, set 1) | **0.223** | 0.278 |

The simulated front consistently runs ahead of the experiments at large `T`, the familiar
behaviour of weakly compressible SPH at moderate resolution. Two consequences follow. First,
the error budget for any hybrid discretisation is of order `0.2 Z/L`: a transition that
perturbs the front by more than this is not acceptable. Second, the seam density error
reported in §6.7 (4.4%) cannot be converted into a front-position error without running a
dynamic hybrid; the present work therefore establishes numerical admissibility, not physical
impact.

### 6.9 Where the construction is useful

**Table 14.** Where the construction is useful, with the measured evidence and the boundary of validity.

| Property | Evidence | Boundary |
|---|---|---|
| Samples the field where no particle exists | the kernel can only sample at particle positions; a virtual point is the only way to read across a seam | the sole structural advantage |
| Repairs the seam density | mean seam error 10.8% → 4.4% (independent solver); exact for a plane | requires `R ≥ 5h`, band `2h` |
| Supplies directional information | split-placement noise −41% in resolvable voids | neutral on uniform arrangements |
| Orients spawning | offsets ≤ 0.15 `s`, directed by empty directions | small gain, not essential |
| Geometric input to the legality gate | pass/reject table over five seams | the gate itself does not need probes |
| Controllable cost | 6 probes outside the band (negligible), dense stencil inside (5–10% of particles) | ≈10% overhead in the band |

The negative results are equally part of the characterisation (smoothing of `h`, structure
detection, anisotropy estimation, six-probe compensation, probe-defined spawn counts,
repeated round trips; §5 and §6.5).

The construction is therefore useful in one situation and one only: **when a second
representation exists and material must cross between the two**. In a
single-representation particle solver it has no runtime role, and its cost is better spent
elsewhere.

---

## 7. Discussion

### 7.1 Relation to existing constructions

**Table 15.** Relation to existing constructions.

| Construction | Relation |
|---|---|
| Ghost / halo cells on a grid [8] | Same idea of extra sampling near a boundary; region-level buffer versus per-particle probes |
| Meshfree stencils | Same fixed-direction template; stencils construct differential operators, whereas probes observe a length scale |
| Variable-`h` SPH (`h ∝ (m/ρ)^(1/d)`) [5, 6] | Same target; neighbor list versus independent probes |
| Kernel density estimation [7] | `n_{i,k}` is an unweighted, unnormalized spherical-window counting estimate |
| Anisotropic kernels (ellipsoidal support) | Estimation of `H` is shown in §5.3 to be equivalent to neighborhood basis vectors, hence not independent information |

### 7.2 Where the information sits

Combining §3 and §5, the observable is a coarse sampling of `(ρ, ∇ρ, neighborhood set)`: its
zeroth-order component corresponds to number density and its directional component to the
density gradient. The only information not directly available from these three is the ability
to **sample at positions where no particle sits** (U4); the integral-type requirement of U4,
however, exceeds what a sparse template provides (§5.5).

---

## 8. Limitations and applicability

**Conditions under which the construction is meaningful**

- The arrangement is approximately isotropic within the probe support, so that `s_{i,k}` can be
  read as a spacing;
- The scale transition is resolved (band width `≳ 2h`);
- `δ + R ≤ 2h`.

**Conditions under which it is not**

- The anisotropy of the arrangement is itself the target quantity (§3.3);
- The transition band is narrower than the kernel support, so statistical noise dominates;
- The application requires an integral over a region (§5.5), unless a dense stencil or an
  analytic form is supplied;
- The seam curvature radius falls below `5h` (§6.2), or the level does not resolve the seam
  (`Δ_level > 2h`, §6.1);
- Material is transferred back and forth across the same seam repeatedly: the exchange is
  conservative but not idempotent and diffuses the fine structure (§6.5).
- The discretisation has only one representation: the construction then has no runtime role,
  and its cost is better spent on resolution (§6.9);
- The transition has been verified on frozen fields only. A dynamic hybrid (level evolution,
  momentum and pressure coupling across the seam, automatic particle/level exchange) has not
  been implemented, and the present results therefore establish admissibility rather than a
  working hybrid solver.

**Uses evaluated without gain**: smoothing of `h` (U2), isolated-structure detection,
anisotropic smoothing-length estimation, and count-based placement (U3).

---

## 9. Conclusion

Halo probing provides a local length-scale observable decoupled from `h`, whose statistical
order is zeroth (number density) and whose noise floor is
`(1/3)(nV_R)^(−1/2)/√K`. A systematic evaluation on a common benchmark shows that it should
not be used for scale smoothing, structure detection or anisotropy estimation. Its feasible and
beneficial use is **guiding the placement direction of child particles in a split operation**
by means of directional spacing, limited to resolvable voids.

Beyond that, the construction supports a **transition-band algorithm** for hybrid
particle/level discretizations (§6): a legality gate with measured thresholds (band `2h`,
curvature `5h`, level resolution `2h`), compensation of the seam deficit by an analytic
planar integral or a dense stencil (512–1000 points; recovery 0.82–0.95 at `R/h = 5`),
density-driven spawning (interior density 1.008 ± 0.035; seam layer 0.774 → 0.962) and a
conservative transfer (`1.4 × 10⁻¹⁷`). The remaining bound is long-term: repeated round
trips diffuse the fine structure, so conversion should be predominantly one way.

The construction is, in one sentence, a device that **samples the field where no particle
exists**: it is the only structural capability it has, and it is also the exact boundary of
its usefulness. It does not make a single-representation solver more accurate; it makes two
representations meet, conservatively and within measured geometric conditions.

Future work: (i) integrate the placement rule and the transition pipeline into an adaptive
solver and evaluate them end to end; (ii) examine the dense-stencil form of U4 in a system
whose second representation is dynamically resolved; (iii) replace the exchange operators
with a formulation that preserves sub-cell structure across repeated conversions.

---

## Appendix A. Reproducibility

The reference implementation accompanies this preprint and is released under the MIT
licence. It contains three files:

| File | Content |
|---|---|
| `halo_core.py` | probe operator, legality gate, compensation, spawning, conservative transfer |
| `halo_algo_min.py` | the transition-band algorithm as a single-file, one-dimensional demonstration |
| `check_all.py` | a self-contained verification suite (thirteen checks) |

The verification suite is executed with

```
python3 check_all.py
```

and reports the status of the thirteen checks (measurement, calibration, dynamic probe
count, legality gate, compensation, spawning, transfer, uniform state, mass conservation,
and transmission through the seam). The exit status is zero when all checks pass.

**Scope.** The implementation is one-dimensional. The operators are dimension-independent
in form, but only the one-dimensional version has been verified; no claim is made about
three-dimensional accuracy. The host solver included for the demonstration is not a
production flow solver, and the far-field boundaries are treated by reflection, which is
outside the scope of the transition operator.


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
5. Benz W. Smooth particle hydrodynamics: a review. In *Numerical Modelling of Nonlinear
   Stellar Pulsations*, NATO ASI Series C 302, 1990.
6. Price D. J. Smoothed particle hydrodynamics and magnetohydrodynamics. *Journal of
   Computational Physics*, 231(3):759–794, 2012.
7. Silverman B. W. *Density Estimation for Statistics and Data Analysis*. Chapman & Hall,
   1986.
8. Fedkiw R., Aslam T., Merriman B., Osher S. A non-oscillatory Eulerian approach to
   interfaces in multimaterial flows (the ghost fluid method). *Journal of Computational
   Physics*, 152(2):457–492, 1999.

> These references serve only to locate the kernel, variable-smoothing-length and
> color-field constructions referred to in the text; no new claim is attributed to them.
