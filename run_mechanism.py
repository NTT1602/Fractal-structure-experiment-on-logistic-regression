"""
run_mechanism.py — E1..E4: cơ chế nối max-margin (Nacson) với hình học của độ đo bất biến (Camuto).
Chạy:  python run_mechanism.py E1   (hoặc E2, E3, E4, all)
"""
import sys, json, numpy as np
from core import *
plt = style()
OUT = {}

def unit(v): return v / np.linalg.norm(v)

# =====================================================================================
# E1 — Tái hiện Nacson et al. 2019 (lam = 0): hướng -> max-margin, ||w|| ~ log t,
#      loss ~ 1/t, và "eta tỉ lệ với b => tốc độ theo epoch không phụ thuộc b".
# =====================================================================================
def E1():
    rng = np.random.default_rng(1)
    n = 100; Z, u, up = designed2d(n, 2, rng)
    w_hat, _ = svm_nobias(Z); gamma = 1 / np.linalg.norm(w_hat)
    eta0, R, epochs = 0.05, 8, 30000
    ep_grid = np.unique(np.round(np.logspace(0, np.log10(epochs), 55)).astype(int))
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9)); res = {}
    for b, col in zip([1, 4, 16], [C1, C2, C3]):
        W = np.zeros((R, 2)); done = 0; nrm, dev, loss = [], [], []
        for ep in ep_grid:
            steps = (ep - done) * n // b
            W = sgd(Z, eta0 * b, 0.0, W, rng, b=b, burn=steps)["W"]; done = ep
            nr = np.linalg.norm(W, axis=1)
            nrm.append(nr.mean())
            dev.append(np.linalg.norm(W / nr[:, None] - unit(w_hat), axis=1).mean())
            loss.append(logloss(W @ Z.T).mean())
        nrm, dev, loss = map(np.array, (nrm, dev, loss))
        late = ep_grid >= 3000
        sl_norm = np.polyfit(np.log(ep_grid[late]), nrm[late], 1)[0]
        sl_loss = np.polyfit(np.log(ep_grid[late]), np.log(loss[late]), 1)[0]
        res[b] = dict(slope_norm_vs_logt=sl_norm, slope_loss=sl_loss, dev_final=dev[-1],
                      dev_x_logt=(dev[late] * np.log(ep_grid[late] * n / b)).tolist()[::4])
        lab = f"b={b}, η={eta0*b:g}"
        ax[0].semilogx(ep_grid, nrm, color=col, label=lab)
        ax[1].loglog(ep_grid, dev, color=col, label=lab)
        ax[2].loglog(ep_grid, loss, color=col, label=lab)
    ax[0].semilogx(ep_grid, nrm[-1] + (np.log(ep_grid) - np.log(ep_grid[-1])) / gamma, color=INK2, ls=":", lw=1.3,
                   label="độ dốc 1/γ · ln t")
    ax[1].loglog(ep_grid[5:], dev[-1] * np.log(ep_grid[-1]) / np.log(ep_grid[5:]), color=INK2, ls=":", lw=1.3, label="∝ 1/ln t")
    ax[2].loglog(ep_grid, loss[-1] * ep_grid[-1] / ep_grid, color=INK2, ls=":", lw=1.3, label="∝ 1/t")
    ax[0].set_title("‖w_t‖ tăng như (1/γ)·ln t"); ax[1].set_title("Sai lệch hướng ‖w_t/‖w_t‖ − ŵ/‖ŵ‖‖: tiệm cận ∝ 1/ln t")
    ax[2].set_title("Training loss giảm như 1/t")
    for a in ax: a.set_xlabel("epoch"); a.legend()
    fig.suptitle("E1 · SGD không regularize trên dữ liệu tách được (η ∝ b): ba cỡ batch trùng nhau theo epoch",
                 x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    fig.tight_layout(); fig.savefig("figs/E1_nacson.png"); OUT["E1"] = dict(gamma=gamma, per_b=res)
    print("E1", json.dumps(OUT["E1"], indent=1, default=float))

# =====================================================================================
# E2 — Cầu nối: lam -> 0.  Nghiệm/độ đo dừng của SGD có regularization tiến về max-margin;
#      trọng số gradient của từng mẫu tiến về biến đối ngẫu alpha_i của SVM.
# =====================================================================================
def E2():
    rng = np.random.default_rng(2)
    n = 100; Z, u, up = designed2d(n, 2, rng)
    w_hat, alpha = svm_nobias(Z); gamma = 1 / np.linalg.norm(w_hat)
    lams = np.logspace(-1, -8, 29); rho, ang, tv, w = [], [], [], None
    for lam in lams:
        w = w_star(Z, lam, w)
        s = sig(-(Z @ w))
        rho.append(gamma * np.linalg.norm(w))
        ang.append(np.degrees(np.arccos(np.clip(unit(w) @ unit(w_hat), -1, 1))))
        tv.append(0.5 * np.abs(s / s.sum() - alpha / alpha.sum()).sum())
    rho, ang, tv = map(np.array, (rho, ang, tv))
    
    at = alpha[alpha > 0] / alpha.sum(); k_eff = np.exp(-(at * np.log(at)).sum())
    pred = []
    for lam in lams:
        c = np.log(k_eff * gamma ** 2 / (n * lam)); r = max(c, 1.0)
        for _ in range(60): r -= (r + np.log(r) - c) / (1 + 1 / r); r = max(r, 1e-6)
        pred.append(r)
    eta = 0.5; sg_l, sg_mean, sg_std = [], [], []
    for lam in [1e-1, 1e-2, 1e-3, 1e-4]:
        w0 = w_star(Z, lam); tau = int(1 / (eta * lam))
        o = sgd(Z, eta, lam, np.tile(w0, (64, 1)), rng, burn=2 * tau, n_rec=60, rec_every=max(tau // 4, 1))
        Wr = o["rec"].reshape(-1, 2)
        th = np.degrees(np.arctan2(Wr @ up, Wr @ u))            # góc lệch so với w_hat (có dấu)
        sg_l.append(lam); sg_mean.append(abs(th.mean())); sg_std.append(th.std())
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    ax[0].semilogx(lams, rho, color=C1, label="ρ_λ = γ‖w*_λ‖ (Newton)")
    ax[0].semilogx(lams, pred, color=INK2, ls=":", lw=1.3, label="nghiệm của ρ + ln ρ = ln(k_eff·γ²/(nλ))")
    ax[0].set_title("Chuẩn của nghiệm tăng như ln(1/λ)"); ax[0].legend()
    ax[1].loglog(lams, ang, color=C1, label="góc(w*_λ, ŵ)  — độ lệch (bias)")
    ax[1].loglog(sg_l, sg_std, "o-", color=C2, label="độ lệch chuẩn góc của SGD dừng (η=0.5)")
    ax[1].set_title("Hướng → max-margin: bias chậm, nhiễu nhanh"); ax[1].set_ylabel("độ"); ax[1].legend(loc="lower right")
    ax[2].loglog(lams, tv, color=C1)
    ax[2].set_title("TV( σ(−m_i)/Σσ ,  α_i/Σα ) → 0")
    for a in ax: a.set_xlabel("λ"); a.invert_xaxis()
    fig.suptitle("E2 · Cầu nối λ → 0: bài toán có regularization (có độ đo dừng) hội tụ về max-margin SVM",
                 x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    fig.tight_layout(); fig.savefig("figs/E2_bridge.png")
    OUT["E2"] = dict(k_eff=k_eff, lams=lams[::4].tolist(), rho=rho[::4].tolist(), rho_pred=np.array(pred)[::4].tolist(),
                     angle_deg=ang[::4].tolist(), tv=tv[::4].tolist(),
                     sgd=dict(lam=sg_l, angle_bias=sg_mean, angle_std=sg_std))
    print("E2", json.dumps(OUT["E2"], indent=1, default=float))

# =====================================================================================
# E3 — Jacobian/Hessian viết theo support vector:
#        H(w*_λ) ≈ λ [ I + ρ_λ G ],   G = Σ_i α_i z_i z_i^T,   ρ_λ = γ‖w*_λ‖
#      và số mũ Lyapunov của SGD ≈ η·eig(H), trong khi tốc độ co theo chuẩn toán tử
#      (đại lượng trong Corollary 1 của Camuto) kẹt ở η·λ khi b < d.
# =====================================================================================
def E3():
    rng = np.random.default_rng(3); n = 100; eta = 0.5
    cfgs = [("k=1", 1, (1, 1)), ("k=2, a₁a₂=0.25", 2, (0.5, 0.5)), ("k=2, a₁a₂=0.5", 2, (1.0, 0.5)),
            ("k=2, a₁a₂=1", 2, (1.0, 1.0)), ("k=2, a₁a₂=2", 2, (2.0, 1.0))]
    rows_h, rows_l = [], []
    for name, k, a in cfgs:
        Z, u, up = designed2d(n, k, rng, a=a)
        w_hat, alpha = svm_nobias(Z); gamma = 1 / np.linalg.norm(w_hat)
        G = (Z.T * alpha) @ Z; g = np.sort(np.linalg.eigvalsh(G))
        w = None
        for lam in [1e-2, 1e-3, 1e-4, 1e-6, 1e-8]:
            w = w_star(Z, lam, w); rho = gamma * np.linalg.norm(w)
            ex = np.sort(np.linalg.eigvalsh(hessian(Z, w, lam))) / lam
            pr = 1 + rho * g
            rows_h.append(dict(data=name, lam=lam, rho=rho, exact=ex.tolist(), pred=pr.tolist()))
            if lam >= 1e-4:
                tau = int(1 / (eta * lam))
                o = sgd(Z, eta, lam, np.tile(w, (64, 1)), rng, burn=tau, n_rec=1, rec_every=min(4 * tau, 60000), lyap=True)
                chi1 = -o["l1"].mean(); chi2 = -(o["lsum"].mean() - o["l1"].mean()); cop = -o["lop"].mean()
                rows_l.append(dict(data=name, lam=lam, chi=[chi1, chi2], etaH=(eta * ex * lam).tolist(), camuto_rate=cop,
                                   eta_lam=-np.log(1 - eta * lam)))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    groups = [("λ = 1e-2 … 1e-3", lambda l: l >= 1e-3, C3), ("λ = 1e-4", lambda l: l == 1e-4, C2), ("λ ≤ 1e-6", lambda l: l <= 1e-6, C1)]
    for lab, cond, col in groups:
        xs = [p for r in rows_h if cond(r["lam"]) for p in r["pred"]]
        ys = [e for r in rows_h if cond(r["lam"]) for e in r["exact"]]
        ax[0].loglog(xs, ys, "o", color=col, mec=SURF, mew=1.2, ms=7, label=lab)
    lim = [0.8, 60]; ax[0].plot(lim, lim, color=INK2, ls=":", lw=1.3)
    ax[0].set_xlabel("dự đoán  1 + ρ_λ·g_j   (g_j: trị riêng của G = Σ αᵢ zᵢzᵢᵀ)"); ax[0].set_ylabel("chính xác  eig(H(w*_λ)) / λ")
    ax[0].set_title("Hessian tại nghiệm do support vector quyết định"); ax[0].legend()
    x1 = [r["etaH"][0] for r in rows_l]; x2 = [r["etaH"][1] for r in rows_l]
    ax[1].loglog(x1, [r["chi"][0] for r in rows_l], "o", color=C1, mec=SURF, mew=1.2, ms=7, label="χ₁ (co yếu nhất, đo từ SGD)")
    ax[1].loglog(x2, [r["chi"][1] for r in rows_l], "s", color=C3, mec=SURF, mew=1.2, ms=7, label="χ₂ (đo từ SGD)")
    ax[1].loglog(x1, [r["camuto_rate"] for r in rows_l], "^", color=C2, mec=SURF, mew=1.2, ms=7,
                 label="−E ln‖J‖_op (Camuto): luôn = −ln(1−ηλ)")
    lim = [3e-5, 0.2]; ax[1].plot(lim, lim, color=INK2, ls=":", lw=1.3)
    ax[1].set_xlabel("η · eig_j(H(w*_λ))"); ax[1].set_ylabel("tốc độ co đo được (mỗi bước)")
    ax[1].set_title("Số mũ Lyapunov thấy hình học dữ liệu; chuẩn toán tử thì không"); ax[1].legend()
    fig.suptitle("E3 · Tốc độ co của SGD-IFS gần max-margin: H ≈ λ(I + ρ_λ G)", x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    fig.tight_layout(); fig.savefig("figs/E3_hessian_lyapunov.png")
    OUT["E3"] = dict(hessian=rows_h, lyapunov=rows_l)
    for r in rows_h: print("E3H", r["data"], f"lam={r['lam']:g} rho={r['rho']:.2f}", np.round(r["exact"], 3), np.round(r["pred"], 3))
    for r in rows_l: print("E3L", r["data"], f"lam={r['lam']:g}", "chi", np.round(r["chi"], 6), "etaH", np.round(r["etaH"], 6),
                           f"camuto {r['camuto_rate']:.6f} eta*lam {r['eta_lam']:.6f}")

# =====================================================================================
# E4 — Hình học của độ đo bất biến: đám mây iterate nằm trong span(support vectors).
#   (a,b) 2D: k=1 -> đoạn thẳng (chiều ≈1), k=2 -> mảng 2 chiều; đếm ô N(δ).
#   (c)   phần phương sai nằm ngoài span(SV) -> 0 khi λ -> 0 (đo và dự đoán tuyến tính hoá).
#   (d)   d=10: số hướng PCA đáng kể của đám mây = số support vector.
# =====================================================================================
def E4():
    rng = np.random.default_rng(4); n = 100; eta = 0.5; lam = 1e-3
    fig, ax = plt.subplots(1, 4, figsize=(16.5, 4.1)); res = {}
    lam_ab, gap_ab = 1e-4, 2.0                                       # khe margin lớn để tách thang rõ
    for k, col in [(2, C2), (1, C1)]:
        Z, u, up = designed2d(n, k, rng, gap=gap_ab)
        w0 = w_star(Z, lam_ab); tau = int(1 / (eta * lam_ab))
        o = sgd(Z, eta, lam_ab, np.tile(w0, (256, 1)), rng, burn=tau, n_rec=4000, rec_every=20)
        P = (o["rec"].reshape(-1, 2) - w0) @ np.stack([u, up]).T      # toạ độ (dọc ŵ, vuông góc ŵ)
        sd = P.std(0); D = np.ptp(P, 0).max()
        deltas = D / 2 ** np.arange(1, 13); N = box_counts(P, deltas)
        ok = N < len(P) / 20
        loc = np.diff(np.log(N)) / np.log(2)                          # độ dốc cục bộ giữa hai thang liên tiếp
        res[f"k={k}"] = dict(std_along=sd[0], std_perp=sd[1], N=N.tolist(), local_slope=loc.tolist(), usable=ok.tolist())
        ax[1].loglog(D / deltas[ok], N[ok], "o-", color=col, label=f"k={k} support vector")
        sub = P[rng.choice(len(P), 6000, replace=False)]
        ax[0].scatter(sub[:, 0], sub[:, 1], s=2, color=col, alpha=0.5, label=f"k={k}", rasterized=True)
    x = np.array([2, 2048.0])
    ax[1].loglog(x, 2.2 * x, color=INK2, ls=":", lw=1.3, label="độ dốc 1"); ax[1].loglog(x, 1.2 * x ** 2, color=INK2, ls="--", lw=1.3, label="độ dốc 2")
    ax[1].set_xlabel("đường kính / δ"); ax[1].set_ylabel("N(δ): số ô phủ"); ax[1].legend()
    ax[1].set_title("k=1: chiều 1 ở thang thô → 2 ở thang mịn")
    ax[0].set_aspect("equal", "datalim"); ax[0].set_xlabel("lệch dọc ŵ"); ax[0].set_ylabel("lệch vuông góc ŵ")
    ax[0].legend(markerscale=5); ax[0].set_title("Đám mây dừng quanh w*_λ (λ=1e-4)")
    # (c) phương sai ngoài span(SV), k=1
    rc = {}
    for gap, col in [(0.5, C1), (1.0, C2)]:
        Z, u, up = designed2d(n, 1, np.random.default_rng(40), gap=gap)
        ls_ou = np.logspace(-1.5, -6, 19); fr_ou = []; w = None
        for l in ls_ou:
            w = w_star(Z, l, w); S = ou_cov(Z, w, l, eta); fr_ou.append((up @ S @ up) / np.trace(S))
        ls_m = [1e-2, 1e-3, 1e-4]; fr_m = []
        for l in ls_m:
            w0 = w_star(Z, l); tau = int(1 / (eta * l))
            o = sgd(Z, eta, l, np.tile(w0, (128, 1)), rng, burn=tau, n_rec=40, rec_every=max(tau // 8, 1))
            Pc = o["rec"].reshape(-1, 2); Pc = Pc - Pc.mean(0); fr_m.append(((Pc @ up) ** 2).mean() / (Pc ** 2).sum(1).mean())
        ax[2].loglog(ls_ou, fr_ou, color=col, label=f"khe margin = {gap}γ (tuyến tính hoá)")
        ax[2].loglog(ls_m, fr_m, "o", color=col, mec=SURF, mew=1.2, ms=8, label=f"khe margin = {gap}γ (SGD đo được)")
        rc[f"gap={gap}"] = dict(lam_ou=ls_ou[::3].tolist(), frac_ou=np.array(fr_ou)[::3].tolist(), lam_sgd=ls_m, frac_sgd=fr_m,
                                slope_ou=np.polyfit(np.log(ls_ou[-8:]), np.log(fr_ou[-8:]), 1)[0])
    ax[2].invert_xaxis(); ax[2].set_xlabel("λ"); ax[2].set_ylabel("tỉ lệ phương sai ⊥ span(SV)"); ax[2].legend(fontsize=8)
    ax[2].set_title("k=1: phương sai ngoài span(SV) → 0")
    res["var_outside_span"] = rc
    # (d) d = 10
    d = 10; rd = {}
    for k, col, mk in [(1, C1, "o"), (3, C2, "s"), (5, C3, "^")]:
        Z, u = designed_d(200, k, d, np.random.default_rng(50 + k))
        w_hat, alpha = svm_nobias(Z); nsv = int((alpha > 1e-8).sum())
        w0 = w_star(Z, lam); tau = int(1 / (eta * lam))
        o = sgd(Z, eta, lam, np.tile(w0, (128, 1)), rng, burn=tau, n_rec=200, rec_every=100)
        Pc = o["rec"].reshape(-1, d); ev = np.sort(np.linalg.eigvalsh(np.cov(Pc.T)))[::-1]; ev = ev / ev[0]
        rd[f"k={k}"] = dict(n_sv=nsv, pca=ev.tolist())
        ax[3].semilogy(np.arange(1, d + 1), ev, mk + "-", color=col, mec=SURF, mew=1.2, ms=7, label=f"k={k} support vector")
    ax[3].set_xlabel("thành phần PCA thứ j"); ax[3].set_ylabel("phương sai (chuẩn hoá)"); ax[3].legend()
    ax[3].set_title("d=10: số hướng đáng kể = k"); res["d10"] = rd
    fig.suptitle("E4 · Độ đo bất biến của SGD sống trong span của các support vector", x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    fig.tight_layout(); fig.savefig("figs/E4_cloud_geometry.png"); OUT["E4"] = res
    print("E4", json.dumps(res, indent=1, default=float))

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, f in [("E1", E1), ("E2", E2), ("E3", E3), ("E4", E4)]:
        if which in (name, "all"):
            f()
            json.dump(OUT[name], open(f"out/{name}.json", "w"), indent=1, default=float)
