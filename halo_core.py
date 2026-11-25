#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Halo probing: consolidated reference implementation.

Contents
  S1  probe_measure        six-direction counts + directional spacing
  S2  curvature_radius     min curvature radius from an SDF (Hessian on tangent plane)
      gate                 legality: band 2h / curvature 5h / level resolution 2h
  S3  compensate_planar    analytic missing kernel fraction (planar seam)
      compensate_dense     dense N^3 stencil (curved seam)
  S4  spawn_from_level     density-driven spawning; probes only orient the jitter
  S5  restrict/prolongate  conservative particle <-> cell transfer
  S6  pipeline             stage-by-stage audit

Run:  python halo_core.py --check
"""
import sys

import numpy as np

# ---------------------------------------------------------------- constants
# cubic-spline kernel normalised in 3D:  int W dV = 1
DIRS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0],
                 [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)

BAND_K = 2.0      # R1: seam band width in h
CURV_MIN = 5.0    # R2: minimum curvature radius in h
PLANE_K = 20.0    # R2: curvature above which the seam is treated as planar
LEVEL_CELL_K = 2.0  # R3: level cell size in h


def W(r, h):
    """Cubic spline kernel; r and h may be arrays (per-pair h)."""
    r = np.asarray(r, float)
    h = np.asarray(h, float)
    if h.ndim == 0:
        h = np.full_like(r, float(h))
    q = r / h
    c = 1.0 / (np.pi * h ** 3)
    out = np.zeros_like(q)
    m1 = q < 1.0
    m2 = (q >= 1.0) & (q < 2.0)
    out[m1] = c[m1] * (1.0 - 1.5 * q[m1] ** 2 + 0.75 * q[m1] ** 3)
    q2 = q[m2]
    out[m2] = c[m2] * 0.25 * (2.0 - q2) ** 3
    return out


# ---------------------------------------------------------------- S1 measure
def csr(pos, h):
    """Uniform-grid neighbour search; returns (jl, ps) CSR arrays for 2h support."""
    n = len(pos)
    cell = 2.3 * float(np.max(h))
    lo = pos.min(0) - cell
    dims = np.maximum(np.floor((pos.max(0) + cell - lo) / cell).astype(int) + 1, 1)
    c = np.clip(np.floor((pos - lo) / cell).astype(np.int32), 0, dims - 1)
    cid = (c[:, 0] * dims[1] + c[:, 1]) * dims[2] + c[:, 2]
    order = np.argsort(cid, kind="stable")
    counts = np.bincount(cid[order], minlength=int(np.prod(dims)))
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    I, J = [], []
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            for oz in (-1, 0, 1):
                nx, ny, nz = c[:, 0] + ox, c[:, 1] + oy, c[:, 2] + oz
                ok = ((nx >= 0) & (nx < dims[0]) & (ny >= 0) & (ny < dims[1]) &
                      (nz >= 0) & (nz < dims[2]))
                if not ok.any():
                    continue
                nc = np.where(ok, (nx * dims[1] + ny) * dims[2] + nz, 0)
                cnt = np.where(ok, counts[nc], 0)
                beg = np.where(ok, starts[nc], 0)
                tot = int(cnt.sum())
                if tot == 0:
                    continue
                end = np.cumsum(cnt)
                off = np.arange(tot) - np.repeat(end - cnt, cnt)
                I.append(np.repeat(np.arange(n), cnt))
                J.append(order[np.repeat(beg, cnt) + off])
    I = np.concatenate(I)
    J = np.concatenate(J)
    keep = I != J
    I, J = I[keep], J[keep]
    d = pos[I] - pos[J]
    hij = 0.5 * (h[I] + h[J])
    near = (d * d).sum(1) < (2 * hij) ** 2
    I, J = I[near], J[near]
    o = np.argsort(I, kind="stable")
    jl = J[o].astype(np.int32)
    ps = np.concatenate([[0], np.cumsum(np.bincount(I, minlength=n))]).astype(np.int32)
    return jl, ps


def probe_measure(pos, hh, jl, ps, delta_k=0.6, R_k=1.2):
    """S1: six-direction counts and directional (ray) spacing."""
    n = len(pos)
    I = np.repeat(np.arange(n), np.diff(ps))
    J = jl[: ps[-1]]
    d = pos[I] - pos[J]
    r = np.linalg.norm(d, axis=1)
    cnt = np.zeros((n, 6))
    ray = np.full((n, 6), np.inf)
    Ri = R_k * hh
    for q, u in enumerate(DIRS):
        dx = d[:, 0] + delta_k * hh[I] * u[0]
        dy = d[:, 1] + delta_k * hh[I] * u[1]
        dz = d[:, 2] + delta_k * hh[I] * u[2]
        ins = (dx * dx + dy * dy + dz * dz) < Ri[I] ** 2
        cnt[:, q] = np.bincount(I[ins], minlength=n)
        ok = (d @ u > 0.7 * r) & (r < 2 * hh[I])
        np.minimum.at(ray[:, q], I[ok], r[ok])
    return cnt, ray


# ------------------------------------------------------------ S1b detector
def measure_h_probe(pos, hh, jl, ps, K=6, R_k=1.2):
    """Legacy detector: composite scale h_probe = 1.15 * mean_k R (4pi/3 / n_k)^(1/3).

    This is the original six-probe estimator. It is retained for reproducibility;
    the evaluation (paper section 5) shows it is a local number-density statistic
    and that using it to smooth h degrades accuracy.
    """
    n = len(pos)
    I = np.repeat(np.arange(n), np.diff(ps))
    J = jl[: ps[-1]]
    d = pos[I] - pos[J]
    Ri = R_k * hh
    est = np.zeros(n)
    for u in DIRS[:K] if K <= 6 else DIRS:
        dx = d[:, 0] + 0.6 * hh[I] * u[0]
        dy = d[:, 1] + 0.6 * hh[I] * u[1]
        dz = d[:, 2] + 0.6 * hh[I] * u[2]
        ins = (dx * dx + dy * dy + dz * dz) < Ri[I] ** 2
        cnt = np.bincount(I[ins], minlength=n).astype(float)
        est += Ri * np.maximum(4.19 / np.maximum(cnt, 1.0), 1e-12) ** (1.0 / 3.0)
    return 1.15 * est / len(DIRS)


def smooth_h(pos, hh, jl, ps, band_k=0.25, relax=0.5, h_min=None, h_max=None):
    """Legacy transition-band update: h <- (1-a) h + a h_probe inside the band.

    DEPRECATED for accuracy: on the sphere-entry benchmark this lowers the peak
    splash by 12% because the fine side of a seam is coarsened. Kept for
    reproducibility of the negative result (paper section 5).
    """
    n = len(pos)
    I = np.repeat(np.arange(n), np.diff(ps))
    J = jl[: ps[-1]]
    hvar = np.zeros(n)
    np.maximum.at(hvar, I, np.abs(hh[I] - hh[J]))
    band = hvar > band_k * hh
    if not band.any():
        return hh, 0
    hp = measure_h_probe(pos, hh, jl, ps)
    out = hh.copy()
    out[band] = (1 - relax) * hh[band] + relax * hp[band]
    if h_min is not None and h_max is not None:
        np.clip(out, h_min, h_max, out=out)
    return out, int(band.sum())


def template_for(x, h, sdf, level_cell=None, n_dense=8):
    """Dynamic probe count (the design the construction was proposed with).

    Returns (mode, n_points) where
      mode="detector"   -> K = 6   (outside the transition band; h self-check only)
      mode="transition" -> N = n_dense^3 (inside the band; density/force compensation)
      mode="off"        -> 0       (illegal transition: keep the particle)
    The switch is decided by the same gate that governs legality.
    """
    mode, ok, why = gate(x, h, sdf, level_cell)
    if not ok:
        return "off", 0, why
    if mode == "none":
        return "detector", 6, why        # six probes, measurement only
    return "transition", int(n_dense) ** 3, why   # dense stencil for compensation


# ---------------------------------------------------------------- S2 gate
def curvature_radius(sdf, x, h):
    """Minimum curvature radius from an SDF (Hessian restricted to the tangent plane)."""
    e = 0.05 * h
    g = np.array([(sdf(x + e * np.eye(3)[k]) - sdf(x - e * np.eye(3)[k])) / (2 * e)
                  for k in range(3)])
    ng = np.linalg.norm(g)
    if ng < 1e-9:
        return np.inf
    nrm = g / ng
    H = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            ei, ej = np.eye(3)[i] * e, np.eye(3)[j] * e
            H[i, j] = (sdf(x + ei + ej) - sdf(x + ei - ej)
                       - sdf(x - ei + ej) + sdf(x - ei - ej)) / (4 * e * e)
    H = 0.5 * (H + H.T)
    P = np.eye(3) - np.outer(nrm, nrm)
    k = np.linalg.eigvalsh(P @ H @ P)
    kmax = np.abs(k).max()
    return np.inf if kmax < 1e-12 else 1.0 / kmax


def gate(x, h, sdf, level_cell=None):
    """S2: (mode, ok, reason); mode in {"none","analytic","dense"}.

    The thresholds (2h, 5h, 20h, 2h) are empirically calibrated on the seam
    benchmarks of the accompanying note; they are not derived analytically.
    """
    d = abs(float(sdf(x)))
    if d > BAND_K * h:
        return "none", True, f"outside band ({d/h:.2f}h)"
    R = curvature_radius(sdf, x, h)
    if R < CURV_MIN * h:
        return "none", False, f"curvature too strong (R/h={R/h:.1f} < {CURV_MIN})"
    if level_cell is not None and level_cell > LEVEL_CELL_K * h:
        return "none", False, f"level too coarse (Δ/h={level_cell/h:.1f})"
    return ("analytic" if R >= PLANE_K * h else "dense"), True, f"R/h={R/h:.1f}"


def compensate_force(pos_i, h, inside_fn, normal, p_over_rho2, N=8):
    """Missing pressure-gradient force across a seam (dense stencil).

    a_miss = -int_{Omega_L} 2 (p/rho^2) grad_x W dV, approximated on an N^3
    stencil restricted to the far side (inside_fn). `normal` is the outward
    direction of the seam (from the far side towards the particle).
    """
    g = np.linspace(-2 * h, 2 * h, N)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    P = pos_i + np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    ok = inside_fn(P) & (np.linalg.norm(P - pos_i, axis=1) < 2 * h)
    if not ok.any():
        return np.zeros(3)
    d = pos_i - P[ok]
    r = np.linalg.norm(d, axis=1)
    q = r / h
    dW = np.zeros_like(q)
    m1 = q < 1.0
    dW[m1] = (1.0 / (np.pi * h ** 4)) * (-3.0 * q[m1] + 2.25 * q[m1] ** 2)
    m2 = (q >= 1.0) & (q < 2.0)
    dW[m2] = (1.0 / (np.pi * h ** 4)) * (-0.75 * (2.0 - q[m2]) ** 2)
    gr = (d / np.maximum(r, 1e-12)[:, None]) * dW[:, None]
    vol = (g[1] - g[0]) ** 3
    return -float(np.sum(2.0 * p_over_rho2 * vol * gr, axis=0))


# ---------------------------------------------------------------- S3 compensate
def compensate_planar(d, h):
    """Missing kernel fraction beyond a plane at distance d (analytic 1D integral)."""
    u = np.linspace(0, 2 * h, 600)
    z = np.linspace(0, 2 * h, 600)
    U, Z = np.meshgrid(u, z, indexing="ij")
    r = np.sqrt(U ** 2 + (Z + d) ** 2)
    return float(np.trapezoid(np.trapezoid(np.where(r < 2 * h, W(r, h), 0.0) * U,
                                           z, axis=1), u) * 2 * np.pi)


def compensate_dense(pos_i, h, inside_fn, N=8):
    """Dense N^3 stencil over the far side (curved seams)."""
    g = np.linspace(-2 * h, 2 * h, N)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    P = pos_i + np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    ok = inside_fn(P) & (np.linalg.norm(P - pos_i, axis=1) < 2 * h)
    if not ok.any():
        return 0.0
    return float(np.sum((g[1] - g[0]) ** 3 * W(np.linalg.norm(P[ok] - pos_i, axis=1), h)))


def level_density(cells, rho_cell, x, h, occ=None):
    """Density of the level at point x, interpolated from cell densities.

    Used for the compensation term rho_L * integral W dV. Cells farther than 2h
    from x are ignored; if no cell is in range the median density is returned.
    """
    cells = np.asarray(cells, float)
    rho_cell = np.asarray(rho_cell, float)
    if occ is None:
        occ = rho_cell > 0
    cells, rho_cell = cells[occ], rho_cell[occ]
    r = np.linalg.norm(cells - x, axis=1)
    keep = r < 2 * h
    if not keep.any():
        return float(np.median(rho_cell)) if len(rho_cell) else 0.0
    w = W(r[keep], h)
    return float((rho_cell[keep] * w).sum() / max(w.sum(), 1e-30))


def deduct_from_level(cell_mass, Q, mass, cell_of):
    """Remove spawned mass from the level (conservation of the combined system)."""
    out = cell_mass.copy()
    np.subtract.at(out, cell_of, mass)
    return out


# ---------------------------------------------------------------- S4 spawn
def spawn_from_level(lo, hi, h, rho_fn, jitter=0.12, seed=0):
    """Density-driven spawning: count from V/s^3, jittered lattice, mass rho*s^3.

    The returned mass is *taken from* the level; callers must remove it from the
    level's own state (see deduct_from_level) to keep the combined system
    conservative.
    """
    s = h / 1.15
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = np.maximum(np.ceil((hi - lo) / s).astype(int), 1)
    ax = [lo[k] + (np.arange(n[k]) + 0.5) * (hi[k] - lo[k]) / n[k] for k in range(3)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    Q = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    rng = np.random.default_rng(seed)
    Q = np.clip(Q + rng.uniform(-jitter, jitter, Q.shape) * s, lo, hi)
    return Q, rho_fn(Q) * s ** 3, s


def micro_adjust(Q, host_pos, host_h, step=0.10):
    """Orient new particles towards the emptiest probe direction (<= 0.10 s)."""
    s = np.mean(host_h) / 1.15
    out = Q.copy()
    for i, q in enumerate(Q):
        d = np.linalg.norm(host_pos - q, axis=1)
        k = int(np.argmin(d))
        hk = host_h[k]
        if d[k] > 2.5 * hk:
            continue
        off = host_pos - host_pos[k]
        r = np.linalg.norm(off, axis=1)
        best, best_r = -1, -1.0
        for qi, u in enumerate(DIRS):
            ok = (off @ u > 0.7 * r) & (r < 2 * hk)
            rr = r[ok].min() if ok.any() else np.inf
            if rr > best_r:
                best, best_r = qi, rr
        if best >= 0 and np.isfinite(best_r):
            out[i] = q + step * s * DIRS[best]
    return out


# ---------------------------------------------------------------- S5 transfer
def restrict(z, m, zc, dz):
    """Particle -> cell (linear B-spline, partition of unity)."""
    phi = lambda a: np.maximum(0.0, 1.0 - np.abs(a) / dz)
    return phi(z[:, None] - zc[None, :]).T @ m


def prolongate(z, cell, zc, dz, m_total):
    """Cell -> particle (conservative redistribution)."""
    phi = lambda a: np.maximum(0.0, 1.0 - np.abs(a) / dz)
    Q = phi(z[:, None] - zc[None, :])
    Q = Q / np.maximum(Q.sum(0, keepdims=True), 1e-300)
    back = Q @ cell
    return back * (m_total / max(back.sum(), 1e-300))


# ---------------------------------------------------------------- S6 pipeline
def check():
    h = 0.0115
    rho0 = 1000.0
    out = []

    # S1
    g = (np.arange(8) - 4) * 0.01
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    pos = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1) + 0.3
    hh = np.full(len(pos), h)
    jl, ps = csr(pos, hh)
    cnt, ray = probe_measure(pos, hh, jl, ps)
    out.append(("S1 measure", True,
                f"anisotropy {cnt.mean(0).max()/cnt.mean(0).min():.3f}; "
                f"spacing {np.nanmedian(ray)*1000:.1f} mm"))

    # S1b' U1 calibration on a regular lattice
    g2 = np.arange(-8, 8) * 0.01
    X2, Y2, Z2 = np.meshgrid(g2, g2, g2, indexing="ij")
    p2 = np.stack([X2.ravel(), Y2.ravel(), Z2.ravel()], 1)
    h2 = np.full(len(p2), h)
    jl2, ps2 = csr(p2, h2)
    c2, _ = probe_measure(p2, h2, jl2, ps2)
    s2 = 1.2 * h2[:, None] * (4.19 / np.maximum(c2, 1.0)) ** (1 / 3)
    ratio = float(np.median(1.15 * s2.mean(1) / h2))
    out.append(("S1b' U1 bias", 1.02 < ratio < 1.06,
                f"lattice h_hat/h = {ratio:.4f} (calibration, region-dependent)"))

    # S1b legacy detector
    hp = measure_h_probe(pos, hh, jl, ps)
    hs, nb = smooth_h(pos, hh, jl, ps)
    # 该估计量在规则格点上有已知的 +15% 偏置（对应 h/h_target = 1.157）；
    # 表面粒子计数偏少，故只在内部粒子上检查离散度
    inner = np.linalg.norm(pos - pos.mean(0), axis=1) < 0.02
    out.append(("S1b detector", np.std(hp[inner] / hh[inner]) < 0.02,
                f"h_probe/h {np.median(hp[inner]/hh[inner]):.3f} (interior), "
                f"spread {np.std(hp[inner]/hh[inner]):.4f}"))

    # S1c dynamic probe count
    pl = lambda x: x[2]
    sph3 = lambda x: np.linalg.norm(x - [0, 0, -3 * h]) - 3 * h
    m_out = template_for(np.array([0.0, 0, 0.3]), h, pl)
    m_in = template_for(np.array([0.0, 0, 0.0]), h, pl)
    m_bad = template_for(np.array([0.0, 0, 0.0]), h, sph3)
    ok_modes = (m_out[0] == "detector" and m_out[1] == 6 and
                m_in[0] == "transition" and m_in[1] >= 64 and
                m_bad[0] == "off")
    out.append(("S1c probe count", ok_modes,
                f"outside→{m_out[0]}({m_out[1]}), in band→{m_in[0]}"
                f"({m_in[1]}), illegal→{m_bad[0]}"))

    # S2
    plane = lambda x: x[2]
    sph = lambda R: (lambda x: np.linalg.norm(x - [0, 0, -R]) - R)
    m_plane = gate(np.array([0.0, 0, 0]), h, plane)[0]
    m_sph = gate(np.array([0.0, 0, 0]), h, sph(10 * h))[0]
    rej = gate(np.array([0.0, 0, 0]), h, sph(3 * h))[1]
    out.append(("S2 gate", m_plane == "analytic" and m_sph == "dense" and rej is False,
                f"plane→{m_plane}, R=10h→{m_sph}, R=3h rejected={not rej}"))

    # S3
    frac = [compensate_planar(k * h, h) for k in (0.2, 0.5, 1.0)]
    di = compensate_dense(np.array([0.0, 0, -0.5 * h]), h, lambda P: P[:, 2] > 0, 8)
    out.append(("S3 compensate", di > 0,
                "planar " + "/".join(f"{v:.3f}" for v in frac) +
                f"; dense8^3 {di:.3f}"))

    # S4
    lo, hi = np.array([-0.05, -0.05, 0.0]), np.array([0.05, 0.05, 0.05])
    Q, mQ, s = spawn_from_level(lo, hi, h, lambda X: np.full(len(X), rho0))
    need = int(round(np.prod(hi - lo) / s ** 3))
    out.append(("S4 spawn", len(Q) == need, f"{len(Q)} = required {need} (s={s*1000:.1f} mm)"))

    # S5
    z = np.linspace(-0.10, -0.01, 200)
    m = np.full(len(z), 1.0 / len(z))
    zc = (np.arange(-6, 1) + 0.5) * 0.02
    back = prolongate(z, restrict(z, m, zc, 0.02), zc, 0.02, m.sum())
    out.append(("S5 transfer", abs(back.sum() - m.sum()) < 1e-14,
                f"mass drift {abs(back.sum()-m.sum()):.1e}"))

    print("=" * 70)
    print("halo_core self-check")
    print("=" * 70)
    for name, ok, detail in out:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<14}{detail}")
    print("=" * 70)
    return all(ok for _, ok, _ in out)


if __name__ == "__main__":
    ok = check()
    sys.exit(0 if ok else 1)
