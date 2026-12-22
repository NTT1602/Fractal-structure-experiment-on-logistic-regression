import ctypes, os, shutil, subprocess, tempfile
import numpy as np
from scipy.linalg import solve_continuous_lyapunov, solve_sylvester
from core import designed2d, w_star, hessian, sig

HERE = os.path.dirname(os.path.abspath(__file__))

CONFIGS = [("k=1", 1, (0.0, 0.0)), ("k=2, a=(0.5, 0.5)", 2, (0.5, 0.5)), ("k=2, a=(1, 0.5)", 2, (1.0, 0.5)), ("k=2, a=(2, 2)", 2, (2.0, 2.0))]

def data(k, a, n=100):
    return designed2d(n, k, np.random.default_rng(10), a=a, phi=0.0)[0]

def _load():
    gcc = shutil.which("gcc")
    if gcc is None or os.environ.get("E3_NUMPY"):
        return None
    lib = os.path.join(tempfile.mkdtemp(), "e3_sim" + (".dll" if os.name == "nt" else ".so"))
    try:
        subprocess.run([gcc, "-O3", "-march=native", "-shared", "-fPIC", "-o", lib, os.path.join(HERE, "e3_sim.c"), "-lm"],
                       check=True, capture_output=True)
        L = ctypes.CDLL(lib)
    except (subprocess.CalledProcessError, OSError):
        return None
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"); i, f, q = ctypes.c_int, ctypes.c_double, ctypes.c_int64
    L.sim.argtypes = [i, i, arr, f, f, arr, arr, i, q, q, q, ctypes.c_uint64, i] + [arr] * 8; L.sim.restype = None
    L.escape.argtypes = [i, i, arr, f, f, arr, arr, arr, q, i, ctypes.c_uint64, arr]; L.escape.restype = None
    return L

LIB = _load()

def _step(Zi, a, eta, W, U):
    p = 1.0 / (1.0 + np.exp((W * Zi).sum(1))); s = p * (1 - p)
    U = a * U - (eta * s * (Zi * U).sum(1))[:, None] * Zi
    r = np.sqrt((U * U).sum(1))
    return a * W + (eta * p)[:, None] * Zi, U / r[:, None], np.log(r), s

def simulate(Z, eta, lam, chains=64, burn=0, T=1000, L=None, nsnap=50, seed=1):
    Z = np.ascontiguousarray(Z, dtype=float); n, d = Z.shape; a = 1 - eta * lam
    L = L or T; T = T // L * L; nb = T // L
    c = w_star(Z, lam); v1 = np.linalg.eigh(hessian(Z, c, lam))[1][:, 0].copy()
    bY = np.zeros((chains, nb)); ldet, lop, phi, pmax = np.zeros((4, chains)); Ysum, cnt = np.zeros((2, n)); snap = np.zeros((chains, nsnap, d))
    if LIB:
        o = [np.ascontiguousarray(x) for x in (bY, ldet, lop, Ysum, cnt, phi, pmax, snap)]
        LIB.sim(n, d, Z, eta, lam, c, v1, chains, burn, T, L, seed, nsnap, *o); bY, ldet, lop, Ysum, cnt, phi, pmax, snap = o
    else:
        rng = np.random.default_rng(seed); zz = (Z ** 2).sum(1); W = np.tile(c, (chains, 1)); every = T // nsnap
        U = rng.random((chains, d)) - 0.5; U /= np.linalg.norm(U, axis=1, keepdims=True); I = None
        for j, t in enumerate(range(-burn, T)):
            if j % 4096 == 0: I = rng.integers(0, n, size=(4096, chains))
            i = I[j % 4096]
            if t >= 0 and t % every == 0 and t // every < nsnap: snap[:, t // every] = W
            W, U, lr, s = _step(Z[i], a, eta, W, U)
            if t < 0: continue
            Y = np.log(a) - lr; other = np.abs(a - eta * s * zz[i])
            bY[:, t // L] += Y; Ysum += np.bincount(i, Y, n); cnt += np.bincount(i, minlength=n)
            ldet += np.log(other / a); lop += np.log(np.maximum(other, a))
            f = 1 - (U @ v1) ** 2; phi += f; pmax = np.maximum(pmax, f)
    return dict(T=T, D=bY.sum(1) / T, blockY=bY, chiC=-lop.mean() / T, total=-ldet.mean() / T, Yi=Ysum / np.maximum(cnt, 1),
                phi=phi / T, phimax=pmax.max(), W=snap.reshape(-1, d))

def escape_times(Z, eta, lam, reps=400, seed=7):
    Z = np.ascontiguousarray(Z, dtype=float); n, d = Z.shape
    c = w_star(Z, lam); V = np.linalg.eigh(hessian(Z, c, lam))[1]; v1, v2 = V[:, 0].copy(), V[:, 1].copy()
    out = np.zeros(reps); burn = int(3 / (eta * lam))
    if LIB:
        LIB.escape(n, d, Z, eta, lam, c, v1, v2, burn, reps, seed, out); return out
    rng = np.random.default_rng(seed); W = np.tile(c, (reps, 1)); U = np.tile(v2, (reps, 1))
    for _ in range(burn): W = _step(Z[rng.integers(0, n, reps)], 1 - eta * lam, eta, W, U)[0]
    t = 0
    while (out == 0).any():
        W, U = _step(Z[rng.integers(0, n, reps)], 1 - eta * lam, eta, W, U)[:2]; t += 1
        out[(out == 0) & ((U @ v1) ** 2 >= 0.5)] = t
    return out

def theory(Z, eta, lam):
    n, d = Z.shape; a = 1 - eta * lam; c = w_star(Z, lam)
    p = sig(Z @ c); s = p * (1 - p); s1 = s * (1 - 2 * p); s2 = s * ((1 - 2 * p) ** 2 - 2 * s)
    H = hessian(Z, c, lam); h, V = np.linalg.eigh(H); v = V[:, 0]; zv = Z @ v
    QZ = Z - np.outer(zv, v)
    xi = -(1 - p)[:, None] * Z + lam * c
    D = QZ.T @ (s[:, None] * QZ) / n - (h[0] - lam) * (np.eye(d) - np.outer(v, v))
    B = (QZ.T * (s1 * zv)) @ Z / n; K = (xi.T * (s * zv)) @ QZ / n
    S = solve_continuous_lyapunov(H, eta * xi.T @ xi / n)
    X = solve_sylvester(H, D, -S @ B.T + eta * K)
    zSz = np.einsum("ij,jk,ik->i", Z, S, Z)
    b = -0.5 * np.linalg.solve(H, Z.T @ (s1 * zSz) / n)
    first = eta * (h[0] - lam)
    out = dict(h=h.tolist(), first=first, kick=eta ** 2 / 2 * np.mean(s ** 2 * zv ** 4),
               cloud=eta * np.mean((s1 * (Z @ b) + 0.5 * s2 * zSz) * zv ** 2), couple=eta * np.trace(B @ X))
    out["full"] = first * (1 + eta * lam) + out["kick"] + out["cloud"] + out["couple"]
    if d == 2:
        g = h[1] - h[0]; trN = np.mean(s ** 2 * zv ** 2 * (QZ ** 2).sum(1))
        beta = Z.T @ (s1 * zv * (Z @ V[:, 1])) / n
        kick_u = s / a * zv * (Z @ V[:, 1]) - xi @ np.linalg.solve(a * H + g * np.eye(2), beta)
        out["P"] = (eta / 2 * trN - np.trace(B @ X)) / g
        out["escape"] = a / (2 * eta * g) * (np.log(np.pi ** 2 * g / (8 * a * eta * np.mean(kick_u ** 2))) + 0.787)
    return out

def bounds(Z, eta, lam, W):
    n, d = Z.shape; a = 1 - eta * lam; p = sig(W @ Z.T); s = p * (1 - p); t = eta * s * (Z ** 2).sum(1) / a
    M = np.einsum("ti,ij,ik->tjk", s * (1 - t / 2), Z, Z) / n
    return eta / a * np.linalg.eigvalsh(M)[:, 0].mean(), -np.log(np.abs(1 - t)).mean() / d
