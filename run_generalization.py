"""
run_generalization.py — E5, E6.
E5: tổng quát hoá.  Dữ liệu ngẫu nhiên từ một phân phối tách được; quét (η, λ); so khoảng cách
    tổng quát hoá (0-1 và logistic) với các độ đo phức tạp:
      - Camuto:  R = ln n / (−E ln‖J‖_op)                (thuật toán; mù dữ liệu khi b<d)
      - k/n (leave-one-out), R²/(γ²n) (margin)            (dữ liệu; mù thuật toán)
      - chiều Lyapunov với entropy thô ln n / entropy hiệu dụng (gộp các ánh xạ gần như chỉ co)
    và tách gap = gap của tâm w*_λ + phần do đám mây SGD quanh tâm.
"""
import sys, json, itertools, numpy as np
from scipy.stats import kendalltau
from core import *
plt = style()

U_TRUE = np.array([np.cos(np.deg2rad(40)), np.sin(np.deg2rad(40))])

def sample_pop(n, rng, g0=0.02, scale=(1.5, 0.5), rmax=3.0):
    """x ~ N(0, diag(1.5², 0.5²)), y = sign(u·x), bỏ dải |u·x| < g0 và ‖x‖ > rmax.  Trả về z = y·x."""
    Z = np.empty((0, 2))
    while len(Z) < n:
        x = rng.normal(size=(4 * n + 50, 2)) * scale; p = x @ U_TRUE
        keep = (np.abs(p) >= g0) & (np.linalg.norm(x, axis=1) <= rmax)
        Z = np.vstack([Z, x[keep] * np.sign(p[keep])[:, None]])
    return Z[:n]

def k_eff_from_kicks(kick, thr=0.1):
    return int((kick >= thr * kick.max()).sum())

def E5():
    rng = np.random.default_rng(5)
    Zte = sample_pop(20000, rng)
    etas, lams, ND, NC = [0.05, 0.2, 0.8], [1e-3, 1e-2, 1e-1], 40, 8
    rows = []
    for n in [20, 80]:
        Zs = np.stack([sample_pop(n, rng) for _ in range(ND)])
        svm = [svm_nobias(Z) for Z in Zs]
        Zrep = np.repeat(Zs, NC, axis=0)
        for eta, lam in itertools.product(etas, lams):
            w0 = np.stack([w_star(Z, lam) for Z in Zs]); tau = 1 / (eta * lam)
            o = sgd(Zrep, eta, lam, np.repeat(w0, NC, axis=0), rng, burn=int(2 * tau) + 50,
                    n_rec=40, rec_every=max(int(tau / 4), 1), lyap=True)
            for d in range(ND):
                sl = slice(d * NC, (d + 1) * NC); W = o["rec"][:, sl].reshape(-1, 2); Z = Zs[d]
                mtr = W @ Z.T; mte = W @ Zte.T
                w_hat, alpha = svm[d]
                chi1 = -o["l1"][sl].mean(); chi2 = -(o["lsum"][sl].mean() - o["l1"][sl].mean()); cop = -o["lop"][sl].mean()
                kick = eta * sig(-mtr).mean(0) * np.linalg.norm(Z, axis=1); ke = k_eff_from_kicks(kick)
                h_eff = entropy_merged(n, ke)
                nrm = np.linalg.norm(W, axis=1); wc = w0[d]
                rows.append(dict(
                    n=n, d=d, eta=eta, lam=lam,
                    train01=(mtr <= 0).mean(), test01=(mte <= 0).mean(),
                    trainlog=logloss(mtr).mean(), testlog=logloss(mte).mean(),
                    svm_test01=(Zte @ w_hat <= 0).mean(),
                    c_train01=(Z @ wc <= 0).mean(), c_test01=(Zte @ wc <= 0).mean(),      # tại tâm w*_λ
                    k=int((alpha > 1e-8).sum()), gamma=1 / np.linalg.norm(w_hat), Rx=np.linalg.norm(Z, axis=1).max(),
                    chi1=chi1, chi2=chi2, cop=cop, k_eff=ke, h_eff=h_eff,
                    camuto=np.log(n) / cop, ky_raw=kaplan_yorke(np.log(n), [chi1, chi2]), ky_eff=kaplan_yorke(h_eff, [chi1, chi2]),
                    rel_cloud=np.sqrt(((W - W.mean(0)) ** 2).sum(1).mean()) / nrm.mean(), norm=nrm.mean()))
            print(f"n={n} eta={eta} lam={lam} done", flush=True)
    json.dump(rows, open("out/E5_rows.json", "w"), default=float)

def E5_analyze():
    rows = json.load(open("out/E5_rows.json"))
    for r in rows:
        r["gap01"] = r["test01"] - r["train01"]; r["gaplog"] = r["testlog"] - r["trainlog"]
        r["gapC"] = r["c_test01"] - r["c_train01"]          # gap của tâm w*_λ (tất định, phụ thuộc dữ liệu)
        r["gapF"] = r["gap01"] - r["gapC"]                  # phần do đám mây SGD quanh tâm
        r["dtest"] = r["test01"] - r["c_test01"]; r["dtrain"] = r["train01"] - r["c_train01"]
        r["loo"] = r["k"] / r["n"]; r["margin"] = r["Rx"] ** 2 / (r["gamma"] ** 2 * r["n"])
    ns = sorted({r["n"] for r in rows}); etas = sorted({r["eta"] for r in rows}); lams = sorted({r["lam"] for r in rows})
    res = {"table": [], "kendall_eta_only": {}, "bounds": {}}
    keys = ["train01", "test01", "gap01", "gapC", "gapF", "dtest", "dtrain", "gaplog", "camuto", "ky_raw", "ky_eff", "k_eff", "rel_cloud"]
    print(" n   eta    lam   train01 test01  gap01   gapC    gapF    dTest   dTrain  gaplog  Camuto_R  KY   k_eff  cloud/‖w‖")
    for n, eta, lam in itertools.product(ns, etas, lams):
        S = [r for r in rows if r["n"] == n and r["eta"] == eta and r["lam"] == lam]
        t = dict(n=n, eta=eta, lam=lam, **{k: float(np.mean([r[k] for r in S])) for k in keys})
        res["table"].append(t)
        print(f"{n:3d} {eta:5.2f} {lam:6.3f}  {t['train01']:.4f} {t['test01']:.4f} {t['gap01']:+.4f} {t['gapC']:+.4f} {t['gapF']:+.4f} "
              f"{t['dtest']:+.4f} {t['dtrain']:+.4f} {t['gaplog']:+.4f} {t['camuto']:8.0f}  {t['ky_raw']:.2f} {t['k_eff']:5.1f}   {t['rel_cloud']:.4f}")
    for n in ns:
        R = [r for r in rows if r["n"] == n]
        def tau_eta(target):                                 # cùng dữ liệu, cùng λ, chỉ đổi η: Camuto_R có xếp hạng đúng không?
            out = []
            for d in range(40):
                for l in lams:
                    S = sorted([r for r in R if r["d"] == d and r["lam"] == l], key=lambda r: r["eta"])
                    y = [r[target] for r in S]
                    if len(set(np.round(y, 12))) > 1: out.append(kendalltau([r["camuto"] for r in S], y).statistic)
            return float(np.mean(out)), len(out)
        res["kendall_eta_only"][n] = {t: tau_eta(t) for t in ["gap01", "gaplog", "test01"]}
        one = [r for r in R if r["eta"] == etas[0] and r["lam"] == lams[0]]
        res["bounds"][n] = dict(svm_test01=float(np.mean([r["svm_test01"] for r in one])), loo_k_over_n=float(np.mean([r["loo"] for r in one])),
                                margin_R2_over_gamma2n=float(np.mean([r["margin"] for r in one])), mean_k=float(np.mean([r["k"] for r in one])))
        print(f"n={n}: Kendall(Camuto_R, ·) khi chỉ đổi η:", res["kendall_eta_only"][n], "| bounds:", res["bounds"][n])
    json.dump(res, open("out/E5.json", "w"), indent=1, default=float)
    # ---- hình ----
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.3)); n = 20; T = [t for t in res["table"] if t["n"] == n]
    for eta, col, mk in zip(etas, [C1, C2, C3], ["o", "s", "^"]):
        tt = [t for t in T if t["eta"] == eta]
        ax[0].semilogx([t["lam"] for t in tt], [100 * t["gap01"] for t in tt], mk + "-", color=col, mec=SURF, mew=1.2, ms=8,
                       label=f"η = {eta}  (R Camuto: {tt[0]['camuto']:,.0f} → {tt[-1]['camuto']:,.0f})")
    tt = [t for t in T if t["eta"] == etas[0]]
    ax[0].semilogx([t["lam"] for t in tt], [100 * t["gapC"] for t in tt], color=INK2, ls=":", lw=1.6, label="gap của tâm w*_λ (không có nhiễu SGD)")
    ax[0].set_xlabel("λ"); ax[0].set_ylabel("gap lỗi 0-1 (điểm %)"); ax[0].legend(fontsize=8)
    ax[0].set_title(f"Gap 0-1 gần như không đổi theo η dù R đổi 16 lần (n={n})")
    TT = res["table"]
    ax[1].plot([t["rel_cloud"] for t in TT], [100 * t["dtest"] for t in TT], "o", color=C1, mec=SURF, mew=1.2, ms=8, label="Δ lỗi test do nhiễu SGD")
    ax[1].plot([t["rel_cloud"] for t in TT], [100 * t["dtrain"] for t in TT], "s", color=C2, mec=SURF, mew=1.2, ms=8, label="Δ lỗi train do nhiễu SGD")
    ax[1].axhline(0, color=INK2, lw=0.8); ax[1].set_xlabel("cỡ đám mây / ‖w‖ (trung bình mỗi cấu hình)"); ax[1].set_ylabel("điểm %"); ax[1].legend()
    ax[1].set_title("Nhiễu SGD đẩy cả lỗi test lẫn lỗi train lên (≤ 0.5 điểm %)")
    fig.suptitle("E5 · Tổng quát hoá: gap nằm ở tâm w*_λ (dữ liệu), đám mây SGD quanh tâm gần như không đổi gap",
                 x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    fig.tight_layout(); fig.savefig("figs/E5_generalization.png")


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "E5": E5(); E5_analyze()
    if which == "E5a": E5_analyze()
