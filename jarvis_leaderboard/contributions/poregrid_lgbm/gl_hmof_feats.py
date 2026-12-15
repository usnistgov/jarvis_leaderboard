"""Structure-only descriptors for hMOF (own geometry; no stored sibling-task fields are read — the npz does not contain them).
usage: gl_hmof_feats.py <idfile.npy of row indices> <out.npy>"""
import sys, numpy as np, time
from scipy.spatial import cKDTree
D = np.load("hmof_struct.npz")
LAT, OFF, ZZ, FR = D["lattice"], D["offsets"], D["Z"], D["frac"]
EL = [1, 6, 7, 8, 9, 17, 23, 29, 30, 35, 40]
MASS = {1: 1.008, 6: 12.011, 7: 14.007, 8: 15.999, 9: 18.998, 17: 35.45, 23: 50.942, 29: 63.546, 30: 65.38, 35: 79.904, 40: 91.224}
# UFF Lennard-Jones (sigma A, epsilon K) and vdW radii (A)
SIG = {1: 2.571, 6: 3.431, 7: 3.261, 8: 3.118, 9: 2.997, 17: 3.516, 23: 2.801, 29: 3.114, 30: 2.462, 35: 3.732, 40: 2.783}
EPS = {1: 22.14, 6: 52.84, 7: 34.72, 8: 30.19, 9: 25.16, 17: 114.2, 23: 8.05, 29: 2.516, 30: 62.4, 35: 126.3, 40: 34.72}
RV = {k: 0.5*v*2**(1/6) for k, v in SIG.items()}            # r_min/2
RC = 12.0; PROBES = (0.0, 1.2, 1.65, 1.86, 2.5, 3.5); TEMPS = (298.0,)
NA = 6.02214e23
_SPH = None
def sphere(n=24):
    global _SPH
    if _SPH is None:
        i = np.arange(n) + 0.5; ph = np.arccos(1 - 2*i/n); th = np.pi*(1 + 5**0.5)*i
        _SPH = np.c_[np.cos(th)*np.sin(ph), np.sin(th)*np.sin(ph), np.cos(ph)]
    return _SPH

def feats(i, rng):
    L = LAT[i].astype(np.float64); z = ZZ[OFF[i]:OFF[i+1]]; f = FR[OFF[i]:OFF[i+1]].astype(np.float64); n = len(z)
    V = abs(np.linalg.det(L)); o = {}
    a, b, c = np.linalg.norm(L, axis=1)
    hts = V/np.array([np.linalg.norm(np.cross(L[1], L[2])), np.linalg.norm(np.cross(L[2], L[0])), np.linalg.norm(np.cross(L[0], L[1]))])
    m = np.array([MASS[int(x)] for x in z]); M = m.sum()
    o["V"] = V; o["n"] = n; o["M"] = M; o["dens"] = M/V*1.66054; o["ndens"] = n/V; o["V_per_g"] = V*NA*1e-24/M
    ls = np.sort([a, b, c]); o["a0"], o["a1"], o["a2"] = ls; o["hmin"] = hts.min(); o["hmax"] = hts.max()
    for e in EL:
        k = (z == e).sum(); o[f"n_{e}"] = k/n; o[f"rho_{e}"] = k/V; o[f"molkg_{e}"] = k/M*1000
    met = np.isin(z, (23, 29, 30, 40)); o["n_metal"] = met.sum(); o["metal_mfrac"] = m[met].sum()/M
    o["polar_molkg"] = np.isin(z, (7, 8, 9, 17, 35)).sum()/M*1000
    # periodic images within RC
    nrep = np.ceil(RC/hts).astype(int)
    sh = np.array([[i_, j_, k_] for i_ in range(-nrep[0], nrep[0]+1) for j_ in range(-nrep[1], nrep[1]+1) for k_ in range(-nrep[2], nrep[2]+1)], float)
    cart = f @ L
    allc = (cart[None] + (sh @ L)[:, None]).reshape(-1, 3); allz = np.tile(z, len(sh))
    lo = np.minimum(0, L.sum(0)*0) ; corners = np.array([[i_, j_, k_] for i_ in (0, 1) for j_ in (0, 1) for k_ in (0, 1)], float) @ L
    keep = np.all((allc > corners.min(0) - RC) & (allc < corners.max(0) + RC), 1)
    allc = allc[keep]; allz = allz[keep]
    tree = cKDTree(allc)
    r_at = np.array([RV[int(x)] for x in allz]); sig = np.array([SIG[int(x)] for x in allz]); eps = np.array([EPS[int(x)] for x in allz])
    # --- grid in the cell
    G = int(np.clip(V/3.0, 1500, 5000)); g = rng.random((G, 3)) @ L
    K = min(48, len(allc)); dd, ii = tree.query(g, k=K, distance_upper_bound=RC)
    ok = np.isfinite(dd); ii = np.where(ok, ii, 0)
    surf = np.minimum(np.where(ok, dd - r_at[ii], np.inf).min(1), RC)   # distance to nearest vdW surface (neg = inside an atom)
    for p in PROBES:
        o[f"vf_{p}"] = (surf > p).mean(); o[f"pv_{p}"] = o[f"vf_{p}"]*o["V_per_g"]
    q = np.quantile(surf, [.5, .75, .9, .99]); o["s50"], o["s75"], o["s90"], o["s99"] = q; o["smax"] = surf.max(); o["smean_pos"] = surf[surf > 0].mean() if (surf > 0).any() else 0.0
    for lo_, hi_ in ((0, 1), (1, 2), (2, 3.5), (3.5, 6), (6, 99)): o[f"sh_{lo_}"] = ((surf > lo_) & (surf <= hi_)).mean()
    # --- LJ energy of a united-atom CO2-like probe (sigma 3.6 A, eps 200 K; Lorentz-Berthelot), K units
    s_ij = 0.5*(sig[ii] + 3.6); e_ij = np.sqrt(eps[ii]*200.0)
    x = np.where(ok, (s_ij/np.maximum(dd, 0.5))**6, 0.0); E = (4*e_ij*(x*x - x)).sum(1); E = np.minimum(E, 5000.0)
    for T in TEMPS:
        bf = np.exp(-np.clip(E/T, -30, 50)); o[f"henry_{int(T)}"] = np.log(bf.mean() + 1e-12); o[f"henry_g_{int(T)}"] = np.log(bf.mean()*o["V_per_g"] + 1e-12)
    o["Emin"] = E.min(); qs = np.quantile(E, [.01, .05, .25, .5]); o["E01"], o["E05"], o["E25"], o["E50"] = qs
    for thr in (-3000, -2500, -2000, -1500, -1000, -500, 0):
        fr_ = (E < thr).mean(); o[f"fE{thr}"] = fr_; o[f"pvE{thr}"] = fr_*o["V_per_g"]
    acc = E < 0; o["Emean_acc"] = E[acc].mean() if acc.any() else 0.0
    w = np.exp(-np.clip(E/298.0, -30, 50)); o["Ebolt"] = (E*w).sum()/w.sum()
    # crude saturation proxies: Langmuir-like site filling at 2.5 bar equivalent strengths
    for k0 in (1e-4, 1e-3, 1e-2):
        th = k0*w/(1 + k0*w); o[f"lang_{k0}"] = th.mean()*o["V_per_g"]
    # --- accessible surface area (probe 1.65 A) by sphere sampling on unit-cell atoms
    S = sphere(); rz = np.array([RV[int(x)] for x in z]) + 1.65
    pts = (cart[:, None, :] + rz[:, None, None]*S[None]).reshape(-1, 3)
    d2, i2 = tree.query(pts, k=min(12, len(allc)), distance_upper_bound=6.0)
    ok2 = np.isfinite(d2); i2 = np.where(ok2, i2, 0)
    buried = (np.where(ok2, d2 - (r_at[i2] + 1.65), np.inf) < -1e-6).any(1).reshape(n, -1)
    area = ((~buried).mean(1)*4*np.pi*rz**2)
    o["asa"] = area.sum(); o["asa_m2g"] = area.sum()*1e-20*NA/M; o["asa_m2cm3"] = area.sum()/V*1e4
    for e in (1, 6, 7, 8, 23, 29, 30, 40): o[f"asa_{e}"] = area[z == e].sum()*1e-20*NA/M
    o["asa_metal"] = area[met].sum()*1e-20*NA/M; o["metal_exposed"] = ((~buried).mean(1)[met] > 0.05).sum()/M*1000 if met.any() else 0.0
    return o

if __name__ == "__main__":
    idx = np.load(sys.argv[1]); out = sys.argv[2]; t0 = time.time(); rows = []; names = None
    for j, i in enumerate(idx):
        r = feats(int(i), np.random.default_rng(int(i)))
        if names is None: names = list(r.keys())
        rows.append([r[k] for k in names])
        if j % 2000 == 0: print(j, round(time.time() - t0), flush=True)
    np.save(out, np.array(rows, np.float32)); np.save(out.replace(".npy", "_names.npy"), np.array(names))
    print("DONE", len(rows), len(names), "sec", round(time.time() - t0), "per-structure", round((time.time() - t0)/len(rows), 4), flush=True)
