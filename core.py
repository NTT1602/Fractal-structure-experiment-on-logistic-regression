import numpy as np
from scipy.optimize import minimize

C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, SURF, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e2dc"

def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2.0, "lines.markersize": 6, "font.size": 10,
        "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "legend.frameon": False, "legend.fontsize": 9, "figure.dpi": 130,
    })
    return plt

def sig(t):
    return 1.0 / (1.0 + np.exp(-np.clip(t, -50, 50)))

def logloss(m):
    return np.logaddexp(0.0, -m)

def svm_nobias(Z):
    n = len(Z); G = Z @ Z.T
    f = lambda a: (0.5 * a @ G @ a - a.sum(), G @ a - 1.0)
    r = minimize(f, np.zeros(n), jac=True, method="L-BFGS-B", bounds=[(0, None)] * n,
                 options=dict(maxiter=100000, maxfun=200000, ftol=1e-16, gtol=1e-13))
    a = r.x
    act = a > 1e-5 * a.max()
    for _ in range(10):
        aa = np.linalg.lstsq(G[np.ix_(act, act)], np.ones(act.sum()), rcond=None)[0]
        if (aa > 0).all():
            a2 = np.zeros(n); a2[act] = aa
            if (Z @ (Z.T @ a2)).min() > 1 - 1e-7:
                a = a2
            break
        idx = np.where(act)[0]; act[idx[aa <= 0]] = False
    return Z.T @ a, a

def w_star(Z, lam, w0=None, tol=1e-11):
    n, d = Z.shape
    w = np.zeros(d) if w0 is None else w0.copy()
    F = lambda v: logloss(Z @ v).mean() + 0.5 * lam * v @ v
    for _ in range(2000):
        s = sig(-(Z @ w))
        g = -(Z.T @ s) / n + lam * w
        if np.linalg.norm(g) <= tol * lam * max(np.linalg.norm(w), 1e-3):
            break
        H = (Z.T * (s * (1 - s))) @ Z / n + lam * np.eye(d)
        p = np.linalg.solve(H, g); t = 1.0; F0 = F(w)
        while F(w - t * p) > F0 - 1e-4 * t * (g @ p) and t > 1e-10:
            t *= 0.5
        w = w - t * p
    return w

def hessian(Z, w, lam):
    s = sig(-(Z @ w))
    return (Z.T * (s * (1 - s))) @ Z / len(Z) + lam * np.eye(Z.shape[1])

def ou_cov(Z, w, lam, eta):
    from scipy.linalg import solve_discrete_lyapunov
    s = sig(-(Z @ w)); n = len(Z)
    Gs = -(Z * s[:, None]) + lam * w
    C = Gs.T @ Gs / n - np.outer(Gs.mean(0), Gs.mean(0))
    A = np.eye(Z.shape[1]) - eta * hessian(Z, w, lam)
    return solve_discrete_lyapunov(A, eta ** 2 * C)

def sgd(Z, eta, lam, W0, rng, b=1, burn=0, n_rec=0, rec_every=1, lyap=False):
    R, d = W0.shape
    per_chain = (Z.ndim == 3); n = Z.shape[-2]
    ar = np.arange(R)[:, None]
    W = W0.copy(); shrink = 1.0 - eta * lam
    rec = np.empty((n_rec, R, d)); k = 0
    if lyap:
        assert d == 2
        q = rng.normal(size=(R, d)); q /= np.linalg.norm(q, axis=1, keepdims=True)
        l1 = np.zeros(R); lsum = np.zeros(R); lop = np.zeros(R); cnt = 0
        I2 = np.eye(2)
    T = burn + n_rec * rec_every
    for t in range(T):
        idx = rng.integers(0, n, size=(R, b))
        Zi = Z[ar, idx] if per_chain else Z[idx]
        s = sig(-np.einsum("rbd,rd->rb", Zi, W))
        if lyap and t >= burn:
            c = s * (1 - s)
            J = shrink * I2 - (eta / b) * np.einsum("rb,rbd,rbe->rde", c, Zi, Zi)
            ev = np.abs(np.linalg.eigvalsh(J))
            lop += np.log(ev.max(1)); lsum += np.log(ev).sum(1)
            v = np.einsum("rde,re->rd", J, q); nv = np.linalg.norm(v, axis=1)
            l1 += np.log(nv); q = v / nv[:, None]; cnt += 1
        W = shrink * W + (eta / b) * np.einsum("rb,rbd->rd", s, Zi)
        if t >= burn and (t - burn + 1) % rec_every == 0:
            rec[k] = W; k += 1
    out = dict(W=W, rec=rec)
    if lyap:
        out.update(l1=l1 / cnt, lsum=lsum / cnt, lop=lop / cnt)
    return out

def designed2d(n, k, rng, gamma=1.0, a=(1.0, 0.5), gap=1.0, s=1.0, tau=1.5, phi=np.deg2rad(30)):
    u = np.array([np.cos(phi), np.sin(phi)]); up = np.array([-np.sin(phi), np.cos(phi)])
    sv = [gamma * u] if k == 1 else [gamma * u + a[0] * up, gamma * u - a[1] * up]
    m = n - k
    par = gamma + gap + s * rng.random(m); lat = tau * (2 * rng.random(m) - 1)
    Z = np.vstack([np.array(sv), par[:, None] * u + lat[:, None] * up])
    return Z, u, up

def designed_d(n, k, d, rng, gamma=1.0, a=1.0, gap=1.0, s=1.0, tau=0.5):
    u = np.zeros(d); u[0] = 1.0
    if k == 1:
        V = np.zeros((1, d))
    else:
        E = np.eye(k) - 1.0 / k
        Q, _ = np.linalg.qr(E[:, : k - 1])
        Vk = E @ Q; Vk /= np.linalg.norm(Vk, axis=1, keepdims=True)
        V = np.zeros((k, d)); V[:, 1:k] = Vk
    sv = gamma * u + a * V
    m = n - k
    par = gamma + gap + s * rng.random(m)
    lat = tau * (2 * rng.random((m, d - 1)) - 1)
    rest = np.zeros((m, d)); rest[:, 0] = par; rest[:, 1:] = lat
    return np.vstack([sv, rest]), u

def kaplan_yorke(h, chis):
    chis = np.sort(np.asarray(chis, float)); acc = 0.0
    for k, c in enumerate(chis):
        if h <= acc + c:
            return k + (h - acc) / c
        acc += c
    return float(len(chis))

def entropy_merged(n, k_eff):
    p0 = 1.0 - k_eff / n
    h = k_eff / n * np.log(n)
    if p0 > 0:
        h -= p0 * np.log(p0)
    return h

def box_counts(P, deltas):
    P = P - P.min(0); out = []
    for dl in deltas:
        ij = np.floor(P / dl).astype(np.int64)
        out.append(len(np.unique(ij[:, 0] * (ij[:, 1].max() + 1) + ij[:, 1])))
    return np.array(out)
