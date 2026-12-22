import sys, json, time
import numpy as np
from scipy.stats import spearmanr
from core import *
plt = style(); plt.rcParams["axes.axisbelow"] = True

def save(name, obj): json.dump(obj, open(f"out/{name}.json", "w"), indent=1, default=float)
def load(name): return json.load(open(f"out/{name}.json"))

def sample(n, d, corr, seed, delta, scale, n_test=4000):
    rng = np.random.default_rng(seed); mu = np.zeros(d); mu[0] = delta / 2
    y = rng.choice([-1, 1], n); X = (y[:, None] * mu + rng.normal(size=(n, d))) * scale
    yt = rng.choice([-1, 1], n_test); Xt = (yt[:, None] * mu + rng.normal(size=(n_test, d))) * scale
    y = np.where(rng.random(n) < corr, rng.choice([-1, 1], n), y)
    yt = np.where(rng.random(n_test) < corr, rng.choice([-1, 1], n_test), yt)
    return X, y, Xt, yt, rng

def run_sgd(X, y, Xt, yt, rng, eta, lam, model):
    n, d = X.shape; Z = X * y[:, None]; Zt = Xt * yt[:, None]; a = 1 - eta * lam; tau = int(np.ceil(1 / (eta * lam)))
    w0 = w_star(Z, lam, tol=1e-9) if model == "logistic" else np.linalg.solve(X.T @ X / n + lam * np.eye(d), X.T @ y / n)
    w = w0.copy(); zz = (Z ** 2).sum(1); T = 20 * tau; op = 0.0; tr, te = [], []
    for t in range(-3 * tau, T):
        i = rng.integers(n); m = Z[i] @ w
        p, s = (sig(-m), sig(m) * sig(-m)) if model == "logistic" else (1 - m, 1.0)
        if t >= 0:
            op += np.log(max(a, abs(a - eta * s * zz[i])))
            if t % (T // 40) == 0: tr.append((Z @ w <= 0).mean()); te.append((Zt @ w <= 0).mean())
        w = a * w + eta * p * Z[i]
    return dict(R=np.log(n) / (-op / T), train=100 * np.mean(tr), test=100 * np.mean(te), gap=100 * (np.mean(te) - np.mean(tr)),
                gap_center=100 * ((Zt @ w0 <= 0).mean() - (Z @ w0 <= 0).mean()))

def labels():
    n, d, eta, lam = 100, 200, 0.5, 1e-2; rows = []
    for corr in (0, 0.1, 0.25, 0.5, 1.0):
        for model, c in (("logistic", 1.0), ("least squares", 0.5)):
            S = []
            for seed in range(20):
                X, y, Xt, yt, rng = sample(n, d, corr, seed, 6.0, c * 2 / np.sqrt(d)); r = run_sgd(X, y, Xt, yt, rng, eta, lam, model)
                if model == "logistic":
                    w, al = svm_nobias(X * y[:, None]); r.update(k=int((al > 1e-6 * al.max()).sum()), margin=1 / np.linalg.norm(w))
                S.append(r)
            rows.append(dict(model=model, corr=corr, R_min=min(r["R"] for r in S), R_max=max(r["R"] for r in S), **{q: np.mean([r[q] for r in S]) for q in S[0] if q != "R"}))
            r = rows[-1]; print(f"E6 {model:13s} nhãn ngẫu nhiên {100*corr:3.0f}%: R = {r['R_min']:.4f}..{r['R_max']:.4f} | train sai {r['train']:.1f}% test sai {r['test']:.1f}% gap {r['gap']:.1f}"
                                + (f" | số SV {r['k']:.1f}, margin {r['margin']:.3f}" if model == "logistic" else ""), flush=True)
    noisy = [run_sgd(*sample(n, d, 1.0, s, 3.0, 2 / np.sqrt(d)), 1.0, 0.1, "logistic") for s in range(20)]
    noisy = {q: np.mean([r[q] for r in noisy]) for q in ("gap", "gap_center")}
    print(f"E6 nhiễu lớn (η=1, λ=0.1, nhãn ngẫu nhiên): gap của tâm {noisy['gap_center']:.1f}, gap của SGD {noisy['gap']:.1f}")
    save("E6_labels", dict(rows=rows, noisy=noisy))

def batch():
    eta, lam = 0.5, 1e-2; tau = int(1 / (eta * lam)); rows = []
    Z = designed2d(100, 2, np.random.default_rng(10), a=(2.0, 2.0), phi=0.0)[0]; c = w_star(Z, lam)
    for b in (1, 2, 4, 16, 100):
        o = sgd(Z, eta, lam, np.tile(c, (64, 1)), np.random.default_rng(1), b=b, burn=5 * tau, n_rec=1, rec_every=40 * tau, lyap=True)
        rows.append(dict(b=b, camuto=-o["lop"].mean(), lyapunov=-o["l1"].mean(), formula=-np.log(1 - eta * lam)))
        print(f"E6 batch {b:3d} (d=2): Camuto {rows[-1]['camuto']:.4f}, số mũ thật {rows[-1]['lyapunov']:.4f}, −ln(1−ηλ) = {rows[-1]['formula']:.4f}", flush=True)
    save("E6_batch", rows)

def dims():
    eta, lam = 0.5, 1e-2; rows = []
    for n, d in ((100, 2), (100, 50), (100, 1000), (2000, 2000)):
        for corr in (0.0, 1.0):
            X, y, Xt, yt, rng = sample(n, d, corr, 0, 6.0, 1 / np.sqrt(d / 4 + 2.25)); Z = X * y[:, None]; Zt = Xt * yt[:, None]
            c = w_star(Z, lam, tol=1e-7); m = Z @ c; s = sig(m) * sig(-m); k = min(n, d); L = np.log(n)
            M = (Z.T * (s / n)) @ Z if d <= n else (Z @ Z.T) * np.sqrt(np.outer(s, s)) / n
            chi = -np.log(1 - eta * (lam + np.maximum(np.sort(np.linalg.eigvalsh(M))[-k:], 0)))
            r = dict(n=n, d=d, corr=corr, camuto=L / -np.log(1 - eta * lam), corrected=L / chi[0], dim=kaplan_yorke(L, chi), ceiling=k,
                     gap_center=100 * ((Zt @ c <= 0).mean() - (Z @ c <= 0).mean()))
            rows.append(r); print(f"E6 n={n} d={d} {'nhãn ngẫu nhiên' if corr else 'nhãn thật      '}: Camuto {r['camuto']:.0f}, đã sửa {r['corrected']:.0f}, số chiều dự đoán {r['dim']:.0f}, trần {k}, gap của tâm {r['gap_center']:.1f}", flush=True)
    save("E6_dims", rows)

def corr():
    S = [r for r in load("E5_rows") if r["n"] == 20]; E = sorted({r["eta"] for r in S}); L = sorted({r["lam"] for r in S}); gap = lambda r: r["test01"] - r["train01"]
    m = lambda e, l, f: np.mean([f(r) for r in S if r["eta"] == e and r["lam"] == l]); P = [(e, l) for e in E for l in L]
    R = [m(e, l, lambda r: r["camuto"]) for e, l in P]; one = []
    for l in L:
        for d in range(40):
            T = sorted([r for r in S if r["lam"] == l and r["d"] == d], key=lambda r: r["eta"]); g = [gap(r) for r in T]
            if len(set(np.round(g, 12))) > 1: one.append(spearmanr([r["camuto"] for r in T], g)[0])
    out = dict(all_gap=spearmanr(R, [m(e, l, gap) for e, l in P])[0], all_test=spearmanr(R, [m(e, l, lambda r: r["test01"]) for e, l in P])[0], eta_only=np.mean(one))
    print(f"E6 tương quan Spearman trên E5 (n=20): R với gap khi đổi cả η, λ {out['all_gap']:.2f}; chỉ đổi η {out['eta_only']:.2f}; R với lỗi test {out['all_test']:.2f}"); save("E6_corr", out)

def fig_labels():
    R = [r for r in load("E6_labels")["rows"] if r["model"] == "logistic"]; x = [100 * r["corr"] for r in R]; fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    ax[0].plot(x, [r["R_max"] for r in R], "o-", color=C2); ax[0].set_ylim(0, 1200); ax[0].set_title("R của Camuto: không đổi")
    ax[1].plot(x, [r["gap"] for r in R], "o-", color=C1); ax[1].set_ylim(0, 45); ax[1].set_title("Gap: từ gần 0 lên 40 điểm %")
    ax[2].plot(x, [r["k"] for r in R], "o-", color=C3); ax[2].set_ylim(0, 100); ax[2].set_title("Số support vector: tăng theo")
    for a, l in zip(ax, ("R", "gap (điểm %)", "số SV trên 100 mẫu")): a.set_xlabel("phần nhãn bị thay bằng nhãn ngẫu nhiên (%)"); a.set_ylabel(l)
    fig.suptitle("E6 · Giữ nguyên dữ liệu, chỉ thay nhãn thật bằng nhãn ngẫu nhiên (logistic, n = 100, d = 200)", x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    fig.tight_layout(); fig.savefig("figs/E6_labels.png"); plt.close(fig)

def fig_copies():
    V = np.array([[0, 1], [-0.866, -0.5], [0.866, -0.5]]); fig, ax = plt.subplots(1, 3, figsize=(12, 4.2))
    for a, eta in zip(ax, (0.5, 0.2, 0.05)):
        rng = np.random.default_rng(0); w = np.zeros((4000, 2)); 
        for _ in range(int(12 / eta)): i = rng.integers(0, 3, 4000); w = (1 - eta) * w + eta * V[i]
        for j, col in enumerate((C3, C2, C1)): a.plot(*w[i == j].T, ".", color=col, ms=2.5, label=f"vừa bốc mẫu {j + 1}")
        a.set_title(f"η = {eta}: mỗi bản còn {100 * (1 - eta):.0f}%\ncông thức: {np.log(3) / -np.log(1 - eta):.1f}, tối đa: 2"); a.set_aspect("equal", "datalim"); a.set_xticks([]); a.set_yticks([]); a.grid(False)
    ax[0].legend(markerscale=5, loc="upper right", fontsize=8); fig.suptitle("Đám mây SGD với 3 mẫu = 3 bản thu nhỏ của chính nó (mỗi màu một bản, hình đã phóng to)", x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    fig.tight_layout(); fig.savefig("figs/E3_3_copies.png"); plt.close(fig)

RUN = dict(labels=labels, batch=batch, dims=dims, corr=corr)

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which not in [*RUN, "all", "figs"]: sys.exit("python run_e6.py labels|batch|dims|corr|all|figs")
    for name, f in RUN.items():
        if which in (name, "all"): t = time.time(); f(); print(f"{name} xong sau {time.time() - t:.0f}s")
    fig_labels(); fig_copies()
