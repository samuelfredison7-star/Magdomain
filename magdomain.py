#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MagDomain - propagação/atenuação magnética em corpos ferromagnéticos 3D
=======================================================================
DOMÍNIO PÚBLICO (Unlicense / CC0). Use, copie, modifique e distribua à vontade.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import warnings

import numpy as np
from scipy.interpolate import PchipInterpolator, interp1d
from scipy.optimize import curve_fit
from scipy.signal import lfilter, lfilter_zi, savgol_filter
from scipy.sparse.linalg import LinearOperator, cg, eigsh

MU0 = 4e-7 * math.pi
CM = 1e-2
AX = {"x": 0, "y": 1, "z": 2}
MATERIALS_FILE = "materiais.json"

DEFAULT_MATERIALS = {
    "aco_baixo_carbono": dict(chi0=200.0, Ms=1.6e6, sigma=5.0e6),
    "ferro_puro": dict(chi0=3000.0, Ms=1.71e6, sigma=1.0e7),
    "niquel": dict(chi0=150.0, Ms=4.9e5, sigma=1.4e7),
    "ferrita_MnZn": dict(chi0=1500.0, Ms=3.0e5, sigma=1.0),
}


def load_materials(path=MATERIALS_FILE):
    mats = {k: dict(v) for k, v in DEFAULT_MATERIALS.items()}
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                custom = json.load(f)
            mats.update(custom)
        except Exception:
            pass
    return mats


def save_material(name, chi0, Ms, sigma, tau_s=None, path=MATERIALS_FILE):
    mats = load_materials(path)
    entry = {"chi0": float(chi0), "Ms": float(Ms), "sigma": float(sigma)}
    if tau_s is not None and tau_s > 0:
        entry["tau_s"] = float(tau_s)
    mats[name] = entry
    with open(path, "w", encoding="utf-8") as f:
        json.dump(mats, f, indent=2, ensure_ascii=False)
    return mats


MATERIALS = load_materials()

# ----------------------------------------------------------------------------
# 1. GEOMETRIAS
# ----------------------------------------------------------------------------


class Shape:
    def contains(self, P):
        raise NotImplementedError

    def bbox(self):
        raise NotImplementedError

    def min_thickness(self):
        return None


class Box(Shape):
    def __init__(self, center, size):
        self.c = np.asarray(center, float) * CM
        self.hs = np.asarray(size, float) * CM / 2

    def bbox(self):
        return self.c - self.hs, self.c + self.hs

    def contains(self, P):
        return np.all(np.abs(P - self.c) <= self.hs, axis=1)

    def min_thickness(self):
        return 2 * self.hs.min()


class Cylinder(Shape):
    def __init__(self, center, radius, length, axis="x", inner_radius=0.0):
        self.c = np.asarray(center, float) * CM
        self.R, self.r = radius * CM, inner_radius * CM
        self.L, self.ax = length * CM, AX[axis]

    def bbox(self):
        half = np.full(3, self.R)
        half[self.ax] = self.L / 2
        return self.c - half, self.c + half

    def contains(self, P):
        d = P - self.c
        a = d[:, self.ax]
        perp = np.delete(d, self.ax, axis=1)
        rr = np.hypot(perp[:, 0], perp[:, 1])
        return (np.abs(a) <= self.L / 2) & (rr <= self.R) & (rr >= self.r)

    def min_thickness(self):
        return (self.R - self.r) if self.r > 0 else min(2 * self.R, self.L)


class Sphere(Shape):
    def __init__(self, center, radius, inner_radius=0.0):
        self.c = np.asarray(center, float) * CM
        self.R, self.r = radius * CM, inner_radius * CM

    def bbox(self):
        return self.c - self.R, self.c + self.R

    def contains(self, P):
        rr = np.linalg.norm(P - self.c, axis=1)
        return (rr <= self.R) & (rr >= self.r)

    def min_thickness(self):
        return (self.R - self.r) if self.r > 0 else 2 * self.R


class Ellipsoid(Shape):
    def __init__(self, center, semi_axes):
        self.c = np.asarray(center, float) * CM
        self.a = np.asarray(semi_axes, float) * CM

    def bbox(self):
        return self.c - self.a, self.c + self.a

    def contains(self, P):
        return np.sum(((P - self.c) / self.a) ** 2, axis=1) <= 1.0

    def min_thickness(self):
        return 2 * self.a.min()


class MeshShape(Shape):
    def __init__(self, path, offset=(0, 0, 0)):
        try:
            import trimesh
        except ImportError as e:
            raise SystemExit("Para STL instale: pip install trimesh") from e
        self.mesh = trimesh.load(path, force="mesh")
        self.mesh.apply_translation(np.asarray(offset, float))
        self.mesh.apply_scale(CM)

    def bbox(self):
        return self.mesh.bounds[0], self.mesh.bounds[1]

    def contains(self, P):
        return self.mesh.contains(P)


def shape_from_dict(d):
    t = d["type"].lower()
    if t == "box":
        return Box(d["center"], d["size"])
    if t in ("cylinder", "tube", "cilindro", "cano"):
        return Cylinder(d["center"], d["radius"], d["length"], d.get("axis", "x"),
                        d.get("inner_radius", 0.0))
    if t == "sphere":
        return Sphere(d["center"], d["radius"], d.get("inner_radius", 0.0))
    if t == "ellipsoid":
        return Ellipsoid(d["center"], d["semi_axes"])
    if t == "stl":
        return MeshShape(d["path"], d.get("offset_cm", (0, 0, 0)))
    raise ValueError(f"forma desconhecida: {t}")


class Body:
    def __init__(self, spec):
        self.name = spec.get("name", "corpo")
        self.shape = shape_from_dict(spec["shape"])
        mat = spec.get("material", "aco_baixo_carbono")
        if isinstance(mat, str):
            mats = load_materials()
            mat = mats[mat]
        self.chi0 = float(mat["chi0"])
        self.Ms = float(mat.get("Ms", mat.get("Ms_A_per_m", 1.6e6)))
        self.sigma = float(mat.get("sigma", mat.get("sigma_S_per_m", 0.0)))
        self.tau = mat.get("tau_s")
        if self.tau is None:
            d = self.shape.min_thickness() or 0.0
            self.tau = MU0 * (1 + self.chi0) * self.sigma * d * d / math.pi ** 2
            self.tau_estimated = True
        else:
            self.tau, self.tau_estimated = float(self.tau), False


# ----------------------------------------------------------------------------
# 2. DISCRETIZAÇÃO E FÍSICA
# ----------------------------------------------------------------------------


def voxelize(bodies, max_cells, log=print):
    lo = np.min([b.shape.bbox()[0] for b in bodies], axis=0)
    hi = np.max([b.shape.bbox()[1] for b in bodies], axis=0)
    ext = hi - lo
    h = (ext.prod() / max_cells) ** (1 / 3) / 2

    def build(h):
        n = np.maximum(np.ceil(ext / h).astype(int), 1)
        if n.prod() > 4_000_000:
            return None
        axes = [lo[i] + (np.arange(n[i]) + 0.5) * h for i in range(3)]
        P = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        bid = -np.ones(len(P), int)
        for k, b in enumerate(bodies):
            m = b.shape.contains(P) & (bid < 0)
            bid[m] = k
        idx = np.flatnonzero(bid >= 0)
        return P[idx], bid[idx]

    for _ in range(30):
        out = build(h)
        if out is None:
            h *= 1.4
            continue
        n = len(out[0])
        if n == 0:
            h /= 1.5
            continue
        if 0.7 * max_cells <= n <= max_cells:
            break
        h *= (n / max_cells) ** (1 / 3) * 1.02
    out = build(h)
    while out is None or len(out[0]) > max_cells:
        h *= 1.05
        out = build(h)
    P, bid = out
    for k, b in enumerate(bodies):
        t = b.shape.min_thickness()
        if t is not None and t < 2 * h:
            log(f"  AVISO: '{b.name}' tem espessura {t/CM:.2f} cm < 2 células "
                f"({2*h/CM:.2f} cm). Aumente max_cells para resultado confiável.")
    return P, bid, h


FACE_FACTOR = 0.846


def dipole_kernel(rt, rs, same=False, h=None):
    d = rt[:, None, :] - rs[None, :, :]
    r2 = np.einsum("mnk,mnk->mn", d, d)
    if same:
        np.fill_diagonal(r2, np.inf)
    r = np.sqrt(r2)
    n = d / r[..., None]
    G = 3 * n[..., :, None] * n[..., None, :] - np.eye(3)
    G /= 4 * np.pi * r[..., None, None] ** 3
    if same and h is not None:
        G[np.abs(r - h) < 1e-6 * h] *= FACE_FACTOR
    return G.transpose(0, 2, 1, 3).reshape(3 * len(rt), 3 * len(rs))


def dipole_H(m, p, X):
    d = X - p
    r = np.linalg.norm(d, axis=1)
    n = d / r[:, None]
    return (3 * n * (n @ m)[:, None] - m) / (4 * np.pi * r[:, None] ** 3)


def _cg(A, b, x0, M):
    try:
        return cg(A, b, x0=x0, M=M, rtol=1e-6, maxiter=600)
    except TypeError:
        return cg(A, b, x0=x0, M=M, tol=1e-6, maxiter=600)


class MagSolver:
    def __init__(self, cells, bid, h, bodies):
        self.N, self.V = len(cells), h ** 3
        self.G = dipole_kernel(cells, cells, True, h)
        n3 = 3 * self.N
        VG = LinearOperator((n3, n3), matvec=lambda x: self.V * (self.G @ x), dtype=float)
        lam = float(eigsh(VG, k=1, which="LA", return_eigenvectors=False)[0])
        self.shift = max(0.0, lam - 1.0 / 3.0) + 0.005
        self.chi0 = np.array([bodies[b].chi0 for b in bid])
        self.Ms = np.array([bodies[b].Ms for b in bid])
        self.chi = self.chi0.copy()
        self.M = np.zeros((self.N, 3))
        self.max_iter_used = 0
        self.warn_unconverged = 0

    def solve(self, H0, max_iter=30, tol=2e-3):
        N, V, G, c = self.N, self.V, self.G, 1.0 / 3.0 + self.shift
        for it in range(max_iter):
            d3 = np.repeat(1.0 / self.chi + c, 3)
            A = LinearOperator((3 * N, 3 * N), matvec=lambda x: d3 * x - V * (G @ x), dtype=float)
            P = LinearOperator((3 * N, 3 * N), matvec=lambda x: x / d3, dtype=float)
            x, info = _cg(A, H0.ravel(), self.M.ravel(), P)
            if info != 0:
                self.warn_unconverged += 1
            self.M = x.reshape(N, 3)
            Hint = H0 + V * (G @ x).reshape(N, 3) - c * self.M
            chi_new = self.chi0 / (1 + self.chi0 * np.linalg.norm(Hint, axis=1) / self.Ms)
            change = np.max(np.abs(chi_new - self.chi) / self.chi)
            self.chi = 0.5 * self.chi + 0.5 * chi_new
            if change < tol:
                break
        else:
            self.warn_unconverged += 1
        self.max_iter_used = max(self.max_iter_used, it + 1)
        return self.M

# ----------------------------------------------------------------------------
# 3. CENA PADRÃO, SIMULAÇÃO E SENSORES
# ----------------------------------------------------------------------------


def default_cfg():
    return {
        "bodies": [{
            "name": "cano",
            "shape": {"type": "cylinder", "center": list((20, 0, 0)), "radius": 1.5,
                      "inner_radius": 1.0, "length": 40, "axis": "x"},
            "material": "aco_baixo_carbono",
        }],
        "magnet": {"moment_Am2": 8.0, "direction": list((1, 0, 0)),
                   "start_cm": list((-30, 0, 0)), "end_cm": list((-1, 0, 0)),
                   "t_start": 0.3, "t_move": 1.2},
        "sensors": [{"name": f"S{i+1}", "pos_cm": [x, 0, 0], "axis": list((1, 0, 0))}
                    for i, x in enumerate([5, 15, 25, 35])],
        "sim": {"duration": 3.0, "fs": 500, "max_cells": 1000,
                "n_positions": 36, "seed": 1},
        "noise": {"gain_sigma": 0.02, "offset_sigma_mT": 0.05, "white_rms_mT": 0.03,
                  "flicker_rms_mT": 0.02, "drift_mT_per_sqrt_s": 0.01,
                  "adc_bits": 12, "adc_range_mT": 20.0},
        "background_uT": list((18.0, 0.0, -45.0)),
    }

def _pink(n, rng):
    f = np.fft.rfftfreq(n)
    f[0] = f[1]
    w = (rng.normal(size=len(f)) + 1j * rng.normal(size=len(f))) / np.sqrt(f)
    x = np.fft.irfft(w, n)
    return x / np.std(x)


def apply_sensor_model(clean_mT, bg_mT, t, nz, rng):
    ns, nt = clean_mT.shape
    dt = t[1] - t[0]
    out = np.empty_like(clean_mT)
    for i in range(ns):
        gain = 1 + rng.normal(0, nz["gain_sigma"])
        off = rng.normal(0, nz["offset_sigma_mT"])
        w = nz["white_rms_mT"] * rng.lognormal(0, 0.2) * rng.normal(size=nt)
        p = nz["flicker_rms_mT"] * rng.lognormal(0, 0.2) * _pink(nt, rng)
        dr = np.cumsum(rng.normal(size=nt)) * nz["drift_mT_per_sqrt_s"] * math.sqrt(dt)
        out[i] = gain * (clean_mT[i] + bg_mT[i]) + off + w + p + dr
    lsb = 2 * nz["adc_range_mT"] / 2 ** nz["adc_bits"]
    out = np.clip(np.round(out / lsb) * lsb, -nz["adc_range_mT"], nz["adc_range_mT"])
    return out


def simulate(cfg, log=print):
    sim, mg, nz = cfg["sim"], cfg["magnet"], cfg["noise"]
    rng = np.random.default_rng(sim.get("seed"))
    bodies = [Body(b) for b in cfg["bodies"]]
    cells, bid, h = voxelize(bodies, sim["max_cells"], log)
    N = len(cells)
    log(f"  {N} células cúbicas de {h/CM:.2f} cm | {len(bodies)} corpo(s)")

    spos = np.array([s["pos_cm"] for s in cfg["sensors"]], float) * CM
    sax = np.array([s.get("axis", [1, 0, 0]) for s in cfg["sensors"]], float)
    sax /= np.linalg.norm(sax, axis=1, keepdims=True)
    dmin = np.min(np.linalg.norm(spos[:, None] - cells[None], axis=2))
    if dmin < 0.75 * h:
        log("  AVISO: sensor muito próximo/dentro de uma célula; refine a malha "
            "ou mova o sensor para o ar.")

    solver = MagSolver(cells, bid, h, bodies)
    log(f"  piso de desmagnetização numérico s = {solver.shift:.3f}")
    Gs = dipole_kernel(spos, cells)
    m_vec = mg["moment_Am2"] * np.array(mg["direction"], float) / np.linalg.norm(mg["direction"])
    p0, p1 = np.array(mg["start_cm"], float) * CM, np.array(mg["end_cm"], float) * CM

    K = sim["n_positions"]
    s_k = (1 - np.cos(np.pi * np.linspace(0, 1, K))) / 2
    nb, ns = len(bodies), len(spos)
    B_src, B_ind = np.zeros((K, ns)), np.zeros((K, nb, ns))
    for k in range(K):
        pos = p0 + s_k[k] * (p1 - p0)
        H0 = dipole_H(m_vec, pos, cells)
        M = solver.solve(H0)
        B_src[k] = np.einsum("ij,ij->i", MU0 * dipole_H(m_vec, pos, spos), sax) * 1e3
        for b in range(nb):
            Mb = M * (bid == b)[:, None]
            Bv = MU0 * solver.V * (Gs @ Mb.ravel()).reshape(ns, 3)
            B_ind[k, b] = np.einsum("ij,ij->i", Bv, sax) * 1e3
        if k % 6 == 0 or k == K - 1:
            log(f"  posição {k+1}/{K} (iter. não-lineares: {solver.max_iter_used})")
    M_final = solver.M.copy()
    if solver.warn_unconverged:
        log(f"  AVISO: {solver.warn_unconverged} resolução(ões) sem convergência plena.")

    dt = 1.0 / sim["fs"]
    t = np.arange(0, sim["duration"], dt)
    u = np.clip((t - mg["t_start"]) / mg["t_move"], 0, 1)
    s_t = u * u * u * (10 - 15 * u + 6 * u * u)
    src_t = PchipInterpolator(s_k, B_src, axis=0)(s_t).T
    clean = src_t.copy()
    for b, body in enumerate(bodies):
        ind_t = PchipInterpolator(s_k, B_ind[:, b, :], axis=0)(s_t).T
        if body.tau > 0.05 * dt:
            a = math.exp(-dt / body.tau)
            zi = lfilter_zi([1 - a], [1, -a])[None, :] * ind_t[:, :1]
            ind_t, _ = lfilter([1 - a], [1, -a], ind_t, axis=-1, zi=zi)
        clean += ind_t
        log(f"  corpo '{body.name}': tau = {body.tau*1e3:.2f} ms"
            f"{' (estimado: corrente parasita)' if body.tau_estimated else ''}")
    bg = np.array(cfg.get("background_uT", [0, 0, 0]), float) * 1e-3
    bg_mT = (sax @ bg)[:, None] * np.ones((1, len(t)))
    meas = apply_sensor_model(clean, bg_mT, t, nz, rng)
    dist_cm = np.linalg.norm(spos - p1, axis=1) / CM
    return dict(t=t, clean=clean, meas=meas, names=[s["name"] for s in cfg["sensors"]],
                dist_cm=dist_cm, cells=cells, bid=bid, h=h, M_final=M_final,
                bodies=bodies, spos=spos, p0=p0, p1=p1, cfg=cfg)


# ----------------------------------------------------------------------------
# 4. LEITURA INTELIGENTE DE CSV E ANÁLISE ESTATÍSTICA
# ----------------------------------------------------------------------------


def _scale_unit(u):
    return {"mT": 1.0, "uT": 1e-3, "T": 1e3, "G": 0.1}[u]


def load_experimental_csv(source, unit="mT"):
    """Lê CSV de arquivo ou buffer, limpa NaNs e reamostra se o tempo não for uniforme."""
    if hasattr(source, "read"):
        raw = source.read()
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8-sig", errors="replace")
        lines = [ln for ln in raw.splitlines() if ln.strip()]
    else:
        with open(source, encoding="utf-8-sig") as fh:
            lines = [ln for ln in fh.read().splitlines() if ln.strip()]

    head = lines[0]
    delim = ";" if head.count(";") > head.count(",") else ","
    names = [c.strip() for c in head.split(delim)][1:]

    rows = []
    for ln in lines[1:]:
        parts = [p.strip().replace(",", ".") if delim == ";" else p.strip() for p in ln.split(delim)]
        try:
            vals = [float(p) for p in parts]
            if all(np.isfinite(vals)):
                rows.append(vals)
        except ValueError:
            continue

    data = np.array(rows, float)
    if data.ndim != 2 or len(data) < 10:
        raise ValueError("CSV inválido ou com menos de 10 linhas numéricas válidas.")

    t = data[:, 0]
    Y = data[:, 1:].T * _scale_unit(unit)

    order = np.argsort(t)
    t, Y = t[order], Y[:, order]
    uniq = np.concatenate([[True], np.diff(t) > 1e-9])
    t, Y = t[uniq], Y[:, uniq]

    resampled = False
    if not np.allclose(np.diff(t), np.diff(t)[0], rtol=0.05):
        dt_med = float(np.median(np.diff(t)))
        t_uni = np.arange(t[0], t[-1], dt_med)
        Y_uni = np.empty((len(Y), len(t_uni)))
        for i in range(len(Y)):
            f_interp = interp1d(t, Y[i], kind="linear", fill_value="extrapolate")
            Y_uni[i] = f_interp(t_uni)
        t, Y = t_uni, Y_uni
        resampled = True

    return t, Y, names, resampled


def _mean_se(a, n_blocks=8):
    k = max(2, min(n_blocks, len(a) // 5))
    bm = np.array([b.mean() for b in np.array_split(a, k)])
    return a.mean(), max(bm.std(ddof=1) / math.sqrt(k), a.std(ddof=1) / math.sqrt(len(a)))


def _cross(t, ys, level, sign, w):
    above = sign * (ys - level) >= 0
    for i in np.flatnonzero(above):
        if i > 0 and above[i:i + w].all():
            f = (level - ys[i - 1]) / (ys[i] - ys[i - 1] + 1e-30)
            return t[i - 1] + f * (t[i] - t[i - 1]), i
    return float("nan"), None


def step_metrics(t, y, base_frac=0.10, plat_frac=0.20):
    n, dt = len(y), t[1] - t[0]
    nb, npl = max(int(n * base_frac), 10), max(int(n * plat_frac), 10)
    b_m, b_se = _mean_se(y[:nb])
    p_m, p_se = _mean_se(y[-npl:])
    dB, s_dB = p_m - b_m, math.hypot(b_se, p_se)
    res = y[:nb] - np.polyval(np.polyfit(t[:nb], y[:nb], 1), t[:nb])
    noise = float(np.std(res, ddof=2))
    w = int(max(5, n // 100)) | 1
    ys = savgol_filter(y, w, 2)
    dy = savgol_filter(y, int(max(9, n // 40)) | 1, 2, deriv=1, delta=dt)
    sign = 1.0 if dB >= 0 else -1.0
    out = dict(baseline=b_m, plateau=p_m, dB=dB, s_dB=s_dB, noise_rms=noise,
               detectable=bool(abs(dB) > 5 * s_dB and abs(dB) > 3 * noise))
    noise_s = float(np.std(ys[:nb] - np.polyval(np.polyfit(t[:nb], ys[:nb], 1), t[:nb])))
    for name, frac in (("t10", 0.1), ("t50", 0.5), ("t90", 0.9)):
        tc, i = _cross(t, ys, b_m + frac * dB, sign, w)
        out[name] = tc
        if i is not None:
            slope = abs(dy[i])
            out["s_" + name] = max(noise_s / max(slope, 1e-12), dt)
        else:
            out["s_" + name] = float("nan")
    return out


def m_exp(x, B0, a):
    return B0 * np.exp(-a * x)


def m_pow(x, A, n):
    return A * np.power(x, -n)


def m_dip(x, A, x0):
    return A / np.power(x + x0, 3)


def _p0_and_bounds(name, x, y):
    ly = np.log(np.clip(y, 1e-12, None))
    if name == "exp":
        s, c = np.polyfit(x, ly, 1)
        return [math.exp(c), max(-s, 1e-4)], ([0, -1], [np.inf, 5])
    if name == "pow":
        s, c = np.polyfit(np.log(x), ly, 1)
        return [math.exp(c), min(max(-s, 0.1), 9)], ([0, 0], [np.inf, 10])
    x0 = 0.0
    return [y[0] * (x[0] + x0) ** 3, x0], ([0, -0.9 * x.min()], [np.inf, 200])


MODELS = {"exp": (m_exp, "B0·exp(-αx)", ("B0", "alpha")),
          "pow": (m_pow, "A·x^-n", ("A", "n")),
          "dip": (m_dip, "A/(x+x0)³", ("A", "x0"))}


def _fit(f, x, y, s, p0, bnd):
    return curve_fit(f, x, y, p0=p0, sigma=s, absolute_sigma=True, bounds=bnd, maxfev=20000)


def fit_spatial(x, y, s, n_boot=300, seed=0):
    rng = np.random.default_rng(seed)
    n = len(x)
    xg = np.linspace(x.min() * 0.9, x.max() * 1.05, 80)
    out = {}
    for key, (f, label, pnames) in MODELS.items():
        k = len(pnames)
        r = dict(label=label, pnames=pnames, ok=False)
        try:
            p0, bnd = _p0_and_bounds(key, x, y)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p, cov = _fit(f, x, y, s, p0, bnd)
            res = (y - f(x, *p)) / s
            chi2 = float(np.sum(res ** 2))
            dof = n - k
            aicc = chi2 + 2 * k + (2 * k * (k + 1) / (n - k - 1) if n - k - 1 > 0 else math.inf)
            ss_res, ss_tot = np.sum((y - f(x, *p)) ** 2), np.sum((y - y.mean()) ** 2)
            r2 = 1 - ss_res / ss_tot
            r2adj = 1 - (1 - r2) * (n - 1) / dof if dof > 0 else float("nan")
            loo = []
            for i in range(n):
                m = np.arange(n) != i
                try:
                    q0, qb = _p0_and_bounds(key, x[m], y[m])
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        q, _ = _fit(f, x[m], y[m], s[m], q0, qb)
                    loo.append(((y[i] - f(x[i], *q)) / y[i]) ** 2)
                except Exception:
                    loo.append(float("nan"))
            boots = []
            for _ in range(n_boot if n >= 3 else 0):
                yb = np.clip(y + rng.normal(0, s), 1e-9, None)
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        q, _ = _fit(f, x, yb, s, p, bnd)
                    boots.append(f(xg, *q))
                except Exception:
                    pass
            band = (np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0)) if len(boots) > 30 else None
            r.update(ok=True, p=p, perr=np.sqrt(np.diag(cov)), chi2=chi2, dof=dof, chi2_red=chi2 / dof if dof > 0 else float("nan"), aicc=aicc, bic=chi2 + k * math.log(n), r2=float(r2), r2adj=float(r2adj), loo_rel_rmse=float(np.sqrt(np.nanmean(loo))), resid=res, band=band)
        except Exception as e:
            r["error"] = str(e)
        out[key] = r
    good = {k: v for k, v in out.items() if v["ok"]}
    best = None
    if good:
        fin = {k: v for k, v in good.items() if np.isfinite(v["aicc"])}
        best = min(fin, key=lambda k: fin[k]["aicc"]) if fin else min(good, key=lambda k: good[k]["loo_rel_rmse"])
    return out, best, xg


def fit_delay(x, t, st):
    n, out = len(x), {}
    for key, f, p0 in (("balistico", lambda x, t0, sl: t0 + sl * x, [t[0], 1e-2]), ("difusivo", lambda x, t0, k: t0 + k * x ** 2, [t[0], 1e-4])):
        try:
            p, cov = curve_fit(f, x, t, p0=p0, sigma=st, absolute_sigma=True)
            chi2 = float(np.sum(((t - f(x, *p)) / st) ** 2))
            aicc = chi2 + 4 + (12 / (n - 3) if n - 3 > 0 else math.inf)
            e = np.sqrt(np.diag(cov))
            d = dict(p=p, perr=e, chi2=chi2, dof=n - 2, aicc=aicc, f=f)
            if key == "balistico":
                d["v"], d["s_v"] = 1 / p[1], e[1] / p[1] ** 2
                d["signif"] = bool(abs(p[1]) > 3 * e[1])
            else:
                d["D"], d["s_D"] = 1 / (2 * p[1]), e[1] / (2 * p[1] ** 2)
            out[key] = d
        except Exception:
            pass
    best = min(out, key=lambda k: out[k]["aicc"]) if out else None
    return out, best


def analyze(t, Y, dists, names, n_boot=300, rel_sys=0.02):
    mets = [step_metrics(t, Y[i]) for i in range(len(Y))]
    for m in mets:
        m["s_dB"] = math.hypot(m["s_dB"], rel_sys * abs(m["dB"]))
    ana = dict(t=t, Y=Y, dists=np.asarray(dists, float), names=names, metrics=mets, warnings=[], rel_sys=rel_sys)
    det = np.array([m["detectable"] for m in mets])
    ana["det"] = det
    x = ana["dists"][det]
    if det.sum() < len(det):
        bad = [names[i] for i in np.flatnonzero(~det)]
        ana["warnings"].append(f"Sem degrau detectavel (<5s): {', '.join(bad)}")
    if det.sum() >= 2:
        y = np.abs([m["dB"] for m, d in zip(mets, det) if d])
        s = np.array([m["s_dB"] for m, d in zip(mets, det) if d])
        signs = {np.sign(m["dB"]) for m, d in zip(mets, det) if d}
        if len(signs) > 1:
            ana["warnings"].append("Sinais de dB diferentes entre sensores: ajuste usa |dB|.")
        o = np.argsort(x)
        ana["x"], ana["y"], ana["s"] = x[o], y[o], s[o]
        if len(x) >= 3:
            ana["spatial"], ana['best'], ana['xg'] = fit_spatial(ana["x"], ana["y"], ana["s"], n_boot)
        else:
            ana["warnings"].append("Menos de 3 sensores detectaveis: sem ajuste espacial.")
        if len(x) <= 3:
            ana["warnings"].append("Poucos pontos (n<=3): modelos com 2 parametros tem <=1 grau de liberdade.")
    t50 = np.array([m["t50"] for m in mets])
    s50 = np.array([m["s_t50"] for m in mets])
    ok = det & np.isfinite(t50) & np.isfinite(s50)
    if ok.sum() >= 3:
        o = np.argsort(ana["dists"][ok])
        ana["dx"], ana["dt"], ana["dst"] = ana["dists"][ok][o], t50[ok][o], s50[ok][o]
        ana["delay"], ana["delay_best"] = fit_delay(ana["dx"], ana["dt"], ana["dst"])
    return ana


def _daicc(spatial):
    a = {k: r["aicc"] for k, r in spatial.items() if r["ok"] and np.isfinite(r["aicc"])}
    if not a:
        return {}
    m = min(a.values())
    return {k: v - m for k, v in a.items()}


def report_text(ana, extra_lines=()):
    L = ["MAGDOMAIN - RELATORIO", "=" * 54]
    L += list(extra_lines)
    L.append(f"[ Por sensor ]  dist | dB +- s (mT)  (s inclui {100*ana.get('rel_sys',0):.0f}% sist.) | t50 +- s (s)")
    for nm, d, m in zip(ana["names"], ana["dists"], ana["metrics"]):
        t50 = f"{m['t50']:.3f} +- {m['s_t50']:.3f}" if np.isfinite(m["t50"]) else "   n/d"
        flag = "" if m["detectable"] else " *"
        L.append(f"  {nm:<4}{d:6.1f} | {m['dB']:8.3f} +- {m['s_dB']:.3f} | {t50}{flag}")
    L.append("  (* sem degrau detectavel)")
    if "spatial" in ana:
        dA = _daicc(ana["spatial"])
        L.append("[ Atenuacao espacial ]  modelo       chi2red  dAICc   LOO%   R2aj")
        for k, r in ana["spatial"].items():
            if not r["ok"]:
                L.append(f"  {r['label']:<14} falhou")
                continue
            cr = f"{r['chi2_red']:.2f}" if np.isfinite(r['chi2_red']) else " n/d"
            da = f"{dA[k]:.1f}" if k in dA else " n/d"
            ra = f"{r['r2adj']:.3f}" if np.isfinite(r['r2adj']) else " n/d"
            L.append(f"  {r['label']:<14}{cr:>8}{da:>8}{100*r['loo_rel_rmse']:7.1f}{ra:>7}")
        b = ana["spatial"].get(ana["best"]) if ana.get("best") else None
        if b:
            pe = ", ".join(f"{n}={v:.4g}+-{e:.2g}" for n, v, e in zip(b["pnames"], b["p"], b["perr"]))
            L.append(f"  Menor AICc: {b['label']}: {pe}")
            if np.isfinite(b["chi2_red"]) and b["chi2_red"] > 3:
                L.append("  ! chi2red>3: modelo/incertezas inadequados.")
            if ana["best"] == "exp":
                L.append(f"  Comprimento de atenuacao 1/a = {1/b['p'][1]:.1f} cm")
    if "delay" in ana:
        L.append("[ Atraso do degrau vs distancia ]")
        bal = ana["delay"].get("balistico")
        if bal is not None and not bal["signif"]:
            L.append("  Inclinacao t50(x) != 0 nao e significativa (<3s): NAO ha atraso mensuravel.")
        else:
            for k, d in ana["delay"].items():
                val = f"v = {d['v']:.1f} +- {d['s_v']:.1f} cm/s" if k == "balistico" else f"D_ef = {d['D']:.1f} +- {d['s_D']:.1f} cm2/s"
                L.append(f"  {k:<10} {val}  (AICc {d['aicc']:.1f})")
            L.append(f"  Menor AICc: {ana['delay_best']}.")
    for w in ana["warnings"]:
        L.append("! " + w)
    return "\n".join(L)



# ----------------------------------------------------------------------------
# 5. VISUALIZAÇÃO
# ----------------------------------------------------------------------------


def draw_scene(fig, ax, res):
    P = res["cells"] / CM
    Mm = np.linalg.norm(res["M_final"], axis=1) / 1e6
    sc = ax.scatter(P[:, 0], P[:, 1], P[:, 2], c=Mm, s=10, cmap="viridis", alpha=0.6)
    fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.0, orientation="horizontal", label="|M| (MA/m)")
    sp = res["spos"] / CM
    ax.scatter(sp[:, 0], sp[:, 1], sp[:, 2], c="red", s=40, depthshade=False)
    for nm, q in zip(res["names"], sp):
        ax.text(q[0], q[1], q[2] + 0.8, nm, fontsize=7, color="red")
    a, b = res["p0"] / CM, res["p1"] / CM
    ax.plot(*zip(a, b), "--", color="k", lw=1)
    ax.scatter(*b, marker="s", s=70, c="crimson", depthshade=False)
    ax.text(*(b + [0, 0, 1.2]), "ímã", color="crimson", fontsize=8)
    allp = np.vstack([P, sp, a[None], b[None]])
    lo, hi = allp.min(0), allp.max(0)
    rng = hi - lo
    w = np.maximum(rng, 0.3 * rng[0])
    mid = (hi + lo) / 2
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(mid[1] - w[1] / 2, mid[1] + w[1] / 2)
    ax.set_zlim(mid[2] - w[2] / 2, mid[2] + w[2] / 2)
    ax.set_box_aspect(w)
    ax.set_xlabel("x (cm)"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.set_title(f"Geometria 3D (magnetização final) — {len(P)} células", fontsize=9)
    ax.view_init(22, -62)


C_MAIN, C_ACC, C_GRID = "#16324f", "#c0392b", "#e3e8ee"
MODEL_TEX = {"exp": r"$B_0\,e^{-\alpha x}$", "pow": r"$A\,x^{-n}$", "dip": r"$A\,/\,(x+x_0)^{3}$"}
PARAM_TEX = {"exp": (r"$B_0$", r"$\alpha$"), "pow": (r"$A$", r"$n$"), "dip": (r"$A$", r"$x_0$")}
PARAM_UNIT = {"exp": ("mT", "cm⁻¹"), "pow": ("", ""), "dip": ("", "cm")}


def _pm(v, e):
    return f"{v:.3g} ± {e:.2g}"


def _table(ax, rows, cols, widths, highlight=None, fs=8.2):
    ax.axis("off")
    tb = ax.table(cellText=rows, colLabels=cols, colWidths=widths, loc="upper center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(fs)
    tb.scale(1, 1.75)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#cfd7e0")
        cell.set_linewidth(0.6)
        if r == 0:
            cell.set_facecolor(C_MAIN)
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#fdecea" if highlight == r - 1 else ("white" if r % 2 else "#f6f8fa"))
    return tb


def _equation_lines(ana, res):
    L = []
    if res is not None:
        L += [r"$\mathbf{B}=\frac{\mu_0}{4\pi}\,\frac{3(\mathbf{m}\cdot\hat{r})\hat{r}-\mathbf{m}}{r^{3}}$",
              r"$\mathbf{M}_i=\chi(H_i)\,\mathbf{H}_i,\quad \chi=\frac{\chi_0}{1+\chi_0 H/M_s}$",
              r"$\mathbf{H}_i=\mathbf{H}_0+V\sum_{j\neq i}\mathbf{G}_{ij}\mathbf{M}_j-\mathbf{M}_i/3$",
              r"$\tau\,\dot{B}_{ind}+B_{ind}=B_{eq},\quad \tau\approx\mu_0\mu_r\sigma d^{2}/\pi^{2}$"]
    L.append(r"$\Delta B=\bar{B}_{plat}-\bar{B}_{base}$")
    return L


def _derived_lines(ana):
    L = []
    best = ana.get("best")
    if best:
        r = ana["spatial"][best]
        if best == "exp":
            al, ea = r["p"][1], r["perr"][1]
            L.append(rf"$L=1/\alpha={1/al:.1f}\pm{ea/al**2:.1f}$ cm")
            L.append(rf"Queda a cada 10 cm: {100*(1-math.exp(-10*al)):.0f}%")
    rt = [(m["t90"] - m["t10"]) for m in ana["metrics"] if m["detectable"] and np.isfinite(m["t90"] - m["t10"])]
    if rt:
        L.append(rf"Tempo de subida $t_{{10\to90}}$ médio: {np.mean(rt):.3f} s")
    bal = ana.get("delay", {}).get("balistico")
    if bal is not None:
        L.append("Atraso t50(x): não significativo (<3σ)" if not bal["signif"]
                 else rf"Velocidade aparente da frente: {bal['v']:.1f}±{bal['s_v']:.1f} cm/s")
    return L


def dashboard(ana, path=None, res=None, show=False, title=""):
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8a96a3", "axes.titleweight": "bold", "axes.titlesize": 10})
    fig = plt.figure(figsize=(16, 10.5), facecolor="white")
    gs = fig.add_gridspec(3, 2, width_ratios=[1, 1.15], height_ratios=[1, 1, 0.95], hspace=0.40,
                          wspace=0.14, left=0.045, right=0.985, top=0.925, bottom=0.03)
    fig.suptitle(title or "MagDomain", fontsize=14, fontweight="bold", color=C_MAIN)

    if res is not None:
        ax3 = fig.add_subplot(gs[0:2, 0], projection="3d")
        draw_scene(fig, ax3, res)

    axs = fig.add_subplot(gs[0, 1] if res is not None else gs[0:2, 0])
    t, mets = ana["t"], ana["metrics"]
    cols = plt.cm.tab10.colors
    if res is not None:
        mg = res["cfg"]["magnet"]
        axs.axvspan(mg["t_start"], mg["t_start"] + mg["t_move"], color="#9aa5b1", alpha=0.13,
                    label="ímã em movimento", lw=0)
    first = True
    for i, (nm, d) in enumerate(zip(ana["names"], ana["dists"])):
        y = ana["Y"][i] - mets[i]["baseline"]
        axs.plot(t, y, color=cols[i % 10], lw=1.0, label=f"{nm}  (d = {d:.0f} cm)")
        if np.isfinite(mets[i]["t50"]):
            yy = 0.5 * mets[i]["dB"]
            axs.plot([mets[i]["t50"]] * 2, [0, yy], ":", color=cols[i % 10], lw=1)
            axs.errorbar(mets[i]["t50"], yy, xerr=mets[i]["s_t50"], fmt="o", color="k", ms=4,
                         label=r"$t_{50}\pm\sigma$" if first else None)
            first = False
    axs.set_title("Sinais dos sensores Hall (linha de base subtraída)")
    axs.set_xlabel("Tempo (s)"); axs.set_ylabel(r"$\Delta B$ (mT)")
    axs.grid(color=C_GRID)
    lo_, hi_ = axs.get_ylim()
    axs.set_ylim(lo_, hi_ + 0.28 * (hi_ - lo_))
    axs.legend(fontsize=7.5, ncol=3, loc="upper left", frameon=False)

    axa = fig.add_subplot(gs[1, 1] if res is not None else gs[0:2, 1])
    axa.set_title("Atenuação espacial do campo")
    if "x" in ana:
        axa.errorbar(ana["x"], ana["y"], yerr=ana["s"], fmt="o", color=C_MAIN, ms=6, capsize=3,
                     label="dados ± 1σ", zorder=5)
    if "spatial" in ana:
        xg = ana["xg"]
        for k, r in ana["spatial"].items():
            if not r["ok"]:
                continue
            f, isb = MODELS[k][0], k == ana["best"]
            axa.plot(xg, f(xg, *r["p"]), "-" if isb else "--", lw=2.2 if isb else 1.1,
                     color=C_ACC if isb else "#8a96a3", label=MODEL_TEX[k])
            if isb and r["band"] is not None:
                axa.fill_between(xg, *r["band"], color=C_ACC, alpha=0.14, lw=0, label="IC 95%")
        b = ana["spatial"].get(ana["best"])
        if b and b["ok"]:
            p = b["p"]
            eq = {"exp": rf"$B(x)={p[0]:.2f}\,e^{{-{p[1]:.4f}\,x}}$",
                  "pow": rf"$B(x)={p[0]:.3g}\,x^{{-{p[1]:.2f}}}$",
                  "dip": rf"$B(x)={p[0]:.3g}\,/\,(x{p[1]:+.2f})^{{3}}$"}[ana["best"]]
            axa.text(0.97, 0.40, eq, transform=axa.transAxes, ha="right", fontsize=11, color=C_ACC,
                     bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=C_ACC, lw=0.8))
    axa.set_xlabel("Distância à fonte (cm)"); axa.set_ylabel(r"$|\Delta B|$ (mT)")
    axa.grid(color=C_GRID); axa.legend(fontsize=8, frameon=False, loc="upper right")

    sub = gs[2, :].subgridspec(1, 3, width_ratios=[1.0, 1.55, 0.95], wspace=0.04)
    axt1, axt2, axe = (fig.add_subplot(sub[0, i]) for i in range(3))

    rows = []
    for nm, d, m in zip(ana["names"], ana["dists"], mets):
        t50 = f"{m['t50']:.3f} ± {m['s_t50']:.3f}" if np.isfinite(m["t50"]) else "—"
        rows.append([nm, f"{d:.1f}", f"{m['dB']:.3f} ± {m['s_dB']:.3f}", t50,
                     "sim" if m["detectable"] else "não"])
    axt1.set_title("Dados por sensor", loc="left")
    _table(axt1, rows, ["Sensor", "d (cm)", "ΔB (mT)", "t50 (s)", "Degrau"],
           [0.14, 0.15, 0.30, 0.28, 0.13])

    axt2.set_title("Coeficientes dos modelos de atenuação", loc="left")
    if "spatial" in ana:
        dA = _daicc(ana["spatial"])
        rows, hl = [], None
        for i, (k, r) in enumerate(ana["spatial"].items()):
            if not r["ok"]:
                continue
            if k == ana["best"]:
                hl = len(rows)
            n1, n2 = PARAM_TEX[k]
            u1, u2 = PARAM_UNIT[k]
            par = f"{n1}={_pm(r['p'][0], r['perr'][0])} {u1}   {n2}={_pm(r['p'][1], r['perr'][1])} {u2}"
            rows.append([MODEL_TEX[k], par.strip(),
                         f"{r['chi2_red']:.2f}" if np.isfinite(r["chi2_red"]) else "n/d",
                         f"{dA[k]:.1f}" if k in dA else "n/d",
                         f"{r['r2adj']:.3f}" if np.isfinite(r["r2adj"]) else "n/d",
                         f"{100*r['loo_rel_rmse']:.0f}"])
        _table(axt2, rows, ["Modelo", "Parâmetros ± erro", r"$\chi^2_{red}$", r"$\Delta$AICc", r"$R^2_{aj}$", "LOO (%)"],
               [0.17, 0.43, 0.10, 0.10, 0.10, 0.10], highlight=hl)
        axt2.text(0.0, 0.18, "Linha destacada = menor AICc.  LOO = erro relativo de validação cruzada.",
                  transform=axt2.transAxes, fontsize=7.5, color="#6b7785")
    else:
        axt2.axis("off")
        axt2.text(0.0, 0.8, "Sem ajuste espacial (menos de 3 sensores com degrau detectável).", fontsize=9)

    axe.axis("off")
    axe.set_title("Equações e grandezas derivadas", loc="left")
    y0 = 0.93
    for ln in _equation_lines(ana, res):
        axe.text(0.0, y0, ln, transform=axe.transAxes, fontsize=8.6, va="top", color="#222")
        y0 -= 0.14 if "frac" in ln else 0.10
    y0 -= 0.02
    for ln in _derived_lines(ana):
        axe.text(0.0, y0, ln, transform=axe.transAxes, fontsize=8.6, va="top", color=C_ACC)
        y0 -= 0.10
    wtxt = ana.get("warnings", [])
    if wtxt:
        axe.text(0.0, 0.0, "! " + wtxt[0][:70], transform=axe.transAxes, fontsize=7, color="#8a6d00", va="bottom")

    if path:
        fig.savefig(path, dpi=130)
    if show:
        plt.show()
    return fig
def _save_common(ana, out, extra):
    os.makedirs(out, exist_ok=True)
    ana["extra"] = extra
    txt = report_text(ana, extra)
    open(os.path.join(out, "relatorio.txt"), "w", encoding="utf-8").write(txt)
    summary = {"sensores": [dict(nome=n, dist_cm=float(d), **{k: (None if isinstance(v, float) and not np.isfinite(v) else v)
                                                              for k, v in m.items()})
                            for n, d, m in zip(ana["names"], ana["dists"], ana["metrics"])]}
    if "spatial" in ana:
        summary["espacial"] = {k: {"modelo": r["label"], **({"params": dict(zip(r["pnames"], map(float, r["p"]))),
                                                            "erros": list(map(float, r["perr"])), "chi2_red": float(r["chi2_red"]),
                                                            "aicc": float(r["aicc"]), "loo_rel_rmse": r["loo_rel_rmse"]}
                                                           if r["ok"] else {"erro": r.get("error")})}
                               for k, r in ana["spatial"].items()}
        summary["melhor_espacial"] = ana["best"]
    summary["avisos"] = ana["warnings"]
    json.dump(summary, open(os.path.join(out, "relatorio.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False, default=float)
    print(txt)


def cmd_run(cfg, out, show=False):
    print("Simulando...")
    res = simulate(cfg)
    os.makedirs(out, exist_ok=True)
    np.savetxt(os.path.join(out, "sinais.csv"), np.vstack([res["t"], res["meas"]]).T,
               delimiter=",", header="t_s," + ",".join(f"{n}_mT" for n in res["names"]), comments="")
    ana = analyze(res["t"], res["meas"], res["dist_cm"], res["names"])
    extra = [f"Células: {len(res['cells'])} (h={res['h']/CM:.2f} cm) | ímã m="
             f"{cfg['magnet']['moment_Am2']} A·m²"]
    _save_common(ana, out, extra)
    fig = dashboard(ana, os.path.join(out, "painel.png"), res, show=show,
                    title="MagDomain — simulação 3D e análise de atenuação")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"\nArquivos em: {os.path.abspath(out)}")


def cmd_analyze(csv, dist, unit, out, show=False):
    t, Y, names, resampled = load_experimental_csv(csv, unit)
    if resampled:
        print("AVISO: tempo não uniforme detectado; sinais reamostrados automaticamente.")
    d = [float(v) for v in dist.split(",")]
    if len(d) != len(Y):
        raise SystemExit(f"{len(d)} distâncias para {len(Y)} sensores.")
    ana = analyze(t, Y, d, names)
    _save_common(ana, out, [f"Arquivo: {os.path.basename(csv)} | fs≈{1/np.diff(t).mean():.0f} Hz"])
    fig = dashboard(ana, os.path.join(out, "painel.png"), None, show=show,
                    title="MagDomain — análise de dados medidos")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"\nArquivos em: {os.path.abspath(out)}")




def main():
    ap = argparse.ArgumentParser(description="MagDomain (domínio público)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("demo"); p.add_argument("--out", default="saida")
    sub.add_parser("selftest")
    p = sub.add_parser("example-config"); p.add_argument("file")
    p = sub.add_parser("run"); p.add_argument("config"); p.add_argument("--out", default="saida")
    p = sub.add_parser("analyze"); p.add_argument("csv"); p.add_argument("--dist", required=True)
    p.add_argument("--unit", default="mT", choices=["mT", "uT", "T", "G"]); p.add_argument("--out", default="saida")
    for q in sub.choices.values():
        q.add_argument("--show", action="store_true", help="abre janela interativa")
    args = ap.parse_args()
    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    if args.cmd == "selftest":
        cmd_selftest()
    elif args.cmd == "demo":
        cmd_run(default_cfg(), args.out, show=args.show)
    elif args.cmd == "example-config":
        json.dump(default_cfg(), open(args.file, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print("Gravado:", args.file)
    elif args.cmd == "run":
        cmd_run(json.load(open(args.config, encoding="utf-8")), args.out, show=args.show)
    else:
        cmd_analyze(args.csv, args.dist, args.unit, args.out, show=args.show)


if __name__ == "__main__":
    main()

