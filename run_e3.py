import sys, json, time
import numpy as np
from core import *
from e3_tools import CONFIGS, LIB, data, simulate, escape_times, theory, bounds
plt = style(); plt.rcParams["axes.axisbelow"] = True
from matplotlib.ticker import NullFormatter
C4 = "#8a63d2"
COL = dict(zip([c[0] for c in CONFIGS], zip([C3, C1, C2, C4], ["o", "s", "^", "D"])))

def save(name, obj): json.dump(obj, open(f"out/{name}.json", "w"), indent=1, default=float)
def load(name): return json.load(open(f"out/{name}.json"))

def measure(Z, eta, lam, chains=64, tmult=20, nsnap=50, **kw):
    tau = int(np.ceil(1 / (eta * lam))); return simulate(Z, eta, lam, chains, 3 * tau, tmult * tau, nsnap=nsnap, **kw)

def E31():
    rows = []
    for name, k, a in CONFIGS:
        Z = data(k, a); alpha = svm_nobias(Z)[1]; sv = alpha > 1e-8
        for lam in [1e-2, 1e-3, 1e-4]:
            for eta in [0.1, 0.5]:
                o = measure(Z, eta, lam); th = theory(Z, eta, lam); lo, up = bounds(Z, eta, lam, o["W"]); D = o["D"]
                r = dict(data=name, lam=lam, eta=eta, chiC=o["chiC"], chiC_formula=-np.log(1 - eta * lam), delta=D.mean(),
                         se=D.std(ddof=1) / np.sqrt(len(D)), delta_min=D.min(), ratio=1 + D.mean() / o["chiC"], ratio_pred=th["h"][0] / lam,
                         first=th["first"], full=th["full"], kick=th["kick"], cloud=th["cloud"], couple=th["couple"],
                         lower=lo, upper=up, total=o["total"], share_sv=o["Yi"][sv].sum() / o["Yi"].sum(),
                         Yi=o["Yi"].tolist(), sv=np.where(sv)[0].tolist())
                rows.append(r)
                print(f"E3.1 {name:17s} λ={lam:g} η={eta}: χ₁/χ_C = {r['ratio']:.3f} (dự đoán {r['ratio_pred']:.3f}) | Δ = {r['delta']:.3e} ± {r['se']:.0e}, "
                      f"sai số bậc một {100*(1-r['first']/r['delta']):+.2f}%, bậc hai {100*(1-r['full']/r['delta']):+.2f}% | cận dưới/Δ {lo/r['delta']:.3f}, "
                      f"cận trên/Δ {up/r['delta']:.2f} | phần do SV {100*r['share_sv']:.0f}%", flush=True)
    save("E3_1", rows)

def fig31():
    R = load("E3_1"); fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, (col, mk) in COL.items():
        S = [r for r in R if r["data"] == name]
        ax[0].loglog([r["ratio_pred"] for r in S], [r["ratio"] for r in S], mk, color=col, mec=SURF, mew=1.2, ms=8, label=name)
        S = [r for r in S if r["eta"] == 0.5]
        ax[1].semilogx([r["lam"] for r in S], [r["ratio"] for r in S], mk + "-", color=col, mec=SURF, mew=1.2, ms=8, label=name)
    lim = [0.9, 8]; ax[0].plot(lim, lim, color=INK2, ls=":", lw=1.3); ax[0].set_xlim(lim); ax[0].set_ylim(lim)
    for f in (ax[0].set_xticks, ax[0].set_yticks): f([1, 2, 4, 8], ["1", "2", "4", "8"])
    ax[0].xaxis.set_minor_formatter(NullFormatter()); ax[0].yaxis.set_minor_formatter(NullFormatter())
    for a in ax: a.axhline(1, color=INK2, lw=1)
    ax[0].text(7.8, 1.04, "nếu Camuto đúng", ha="right", color=INK2, fontsize=9); ax[1].set_ylim(0.6, 7.2)
    ax[1].text(1.05e-4, 0.72, "nếu Camuto đúng", ha="right", color=INK2, fontsize=9)
    ax[0].set_xlabel("dự đoán  h_min / λ"); ax[0].set_ylabel("đo được  χ₁ / χ_C"); ax[0].set_title("SGD co nhanh hơn Camuto đúng h_min/λ lần"); ax[0].legend()
    ax[1].invert_xaxis(); ax[1].set_xlabel("λ"); ax[1].set_ylabel("χ₁ / χ_C  (η = 0.5)"); ax[1].set_title("λ càng nhỏ, k=2 càng lệch; k=1 thì không")
    fig.suptitle("E3.1 · Độ lệch giữa số mũ Lyapunov và con số của Camuto", x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    fig.tight_layout(); fig.savefig("figs/E3_1_delta.png"); plt.close(fig)

def E32():
    Z = data(2, (1.0, 0.5)); out = []
    for lam, eta in [(1e-3, 0.5), (1e-2, 0.5)]:
        o = measure(Z, eta, lam, chains=512, tmult=50, L=100, seed=7); D = o["D"].mean(); cum = np.cumsum(o["blockY"], 1); rows = []
        for T in [100, 300, 1000, 3000, 10_000, 30_000, 100_000]:
            if T > o["T"]: continue
            q = cum[:, T // 100 - 1] / T / D
            rows.append(dict(T=T, mean=q.mean(), sd=q.std(ddof=1), q05=np.quantile(q, .05), q95=np.quantile(q, .95), min=q.min(),
                             hist=np.histogram(q, bins=50, range=(0, 2.5), density=True)[0].tolist()))
            print(f"E3.2 λ={lam:g} T={T:>6}: D_T/Δ trung bình {q.mean():.3f}, 5%–95% [{rows[-1]['q05']:.3f}, {rows[-1]['q95']:.3f}], nhỏ nhất {q.min():.3f}, sd·√T = {q.std(ddof=1)*np.sqrt(T):.2f}", flush=True)
        out.append(dict(lam=lam, eta=eta, delta=D, sigma_inf=o["D"].std(ddof=1) * np.sqrt(o["T"]) / D, rows=rows))
        print(f"E3.2 λ={lam:g}: σ∞/Δ = {out[-1]['sigma_inf']:.2f}  →  số bước để sai số ±10% (95%): {(1.96*out[-1]['sigma_inf']/0.1)**2:.0f}")
    save("E3_2", out)

def fig32():
    O = load("E3_2")[0]; fig, ax = plt.subplots(1, 3, figsize=(13, 3.9)); x = np.linspace(0, 2.5, 51)
    for T, col in [(100, C2), (1000, C1), (10_000, C3)]:
        h = [r for r in O["rows"] if r["T"] == T][0]["hist"]; ax[0].step(x[:-1], h, where="post", color=col, label=f"T = {T}")
    ax[0].axvline(1, color=INK2, ls=":", lw=1.3); ax[0].axvline(0, color=INK, lw=1.2); ax[0].set_xlim(-0.05, 2.5)
    ax[0].set_xlabel("D_T / Δ"); ax[0].set_ylabel("mật độ (512 chuỗi)"); ax[0].legend(); ax[0].set_title("Luôn dương, dồn về Δ khi T tăng")
    T = np.array([r["T"] for r in O["rows"]])
    ax[1].fill_between(T, [r["q05"] for r in O["rows"]], [r["q95"] for r in O["rows"]], color=C1, alpha=0.2, lw=0, label="khoảng 5%–95% đo được")
    ax[1].semilogx(T, [r["mean"] for r in O["rows"]], "o-", color=C1, label="trung bình")
    for sg in (-1, 1): ax[1].plot(T[2:], 1 + sg * 1.645 * O["sigma_inf"] / np.sqrt(T[2:]), color=INK2, ls=":", lw=1.3, label="1 ± 1.645·σ/√T" if sg > 0 else None)
    ax[1].set_xlabel("số bước T"); ax[1].set_ylabel("D_T / Δ"); ax[1].legend(); ax[1].set_title("Độ rộng giảm như 1/√T")
    r = [r for r in load("E3_1") if r["data"] == "k=2, a=(1, 0.5)" and r["lam"] == 1e-4 and r["eta"] == 0.5][0]
    y = np.array(r["Yi"]) / r["delta"]; o = np.argsort(-y); sv = np.isin(o, r["sv"]); j = np.arange(1, len(y) + 1)
    ax[2].semilogy(j[~sv], y[o][~sv], "o", color=C1, ms=5, label="mẫu khác"); ax[2].semilogy(j[sv], y[o][sv], "*", color=C2, ms=14, label="support vector")
    ax[2].axhline(1, color=INK2, ls=":", lw=1.3); ax[2].text(100, 1.2, "mức trung bình Δ", ha="right", color=INK2, fontsize=9); ax[2].set_ylim(1e-3, 200)
    ax[2].set_xlabel("mẫu, xếp theo cú co thêm"); ax[2].set_ylabel("co thêm mỗi lần trúng / Δ"); ax[2].legend(); ax[2].set_title(f"Hai SV gánh {100*r['share_sv']:.0f}% của Δ (λ = 1e-4)")
    fig.suptitle("E3.2 · Độ lệch đo trong T bước, nhìn như một biến ngẫu nhiên (a = (1, 0.5), η = 0.5, λ = 1e-3)", x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    fig.tight_layout(); fig.savefig("figs/E3_2_probability.png"); plt.close(fig)

def E34():
    Z = data(2, (1.0, 0.5)); lam = 1e-3; rows = []
    for eta in [0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6]:
        o = measure(Z, eta, lam, tmult=40, seed=1); th = theory(Z, eta, lam); D = o["D"].mean(); se = o["D"].std(ddof=1) / 8
        rows.append(dict(eta=eta, delta=D, se=se, first=th["first"], full=th["full"]))
        print(f"E3.4 η={eta:<5}: Δ = {D:.4e}; sai số bậc một {100*abs(D-th['first'])/D:.3f}%, bậc hai {100*abs(D-th['full'])/D:.3f}%, 2 sai số chuẩn {200*se/D:.3f}%", flush=True)
    save("E3_4", rows)

def fig34():
    R = load("E3_4"); S = load("E3_1"); fig, ax = plt.subplots(1, 3, figsize=(13, 3.9)); eta = [r["eta"] for r in R]
    ax[0].fill_between(eta, 1e-3, [200 * r["se"] / r["delta"] for r in R], color=GRID, lw=0, label="nhiễu mô phỏng (2 s.e.)")
    ax[0].loglog(eta, [100 * abs(r["delta"] - r["first"]) / r["delta"] for r in R], "o-", color=C1, label="bậc một")
    ax[0].loglog(eta, [100 * abs(r["delta"] - r["full"]) / r["delta"] for r in R], "s-", color=C3, label="bậc hai")
    ax[0].set_ylim(5e-3, 10); ax[0].set_xlabel("η"); ax[0].set_ylabel("sai số của Δ (%)"); ax[0].legend(loc="upper left"); ax[0].set_title("Bậc hai khớp tới mức nhiễu mô phỏng")
    x = np.arange(4); base = np.zeros(4); T = [r for r in S if r["lam"] == 1e-3 and r["eta"] == 0.5]
    for key, lab, col in [("kick", "cú đá hiếm", C2), ("cloud", "đám mây", C1), ("couple", "ghép", C3)]:
        v = np.array([100 * r[key] / r["first"] for r in T]); ax[1].bar(x, v, 0.55, bottom=base, color=col, label=lab, edgecolor=SURF, lw=1.5); base += v
    ax[1].hlines([100 * (r["delta"] / r["first"] - 1) for r in T], x - 0.32, x + 0.32, color=INK, lw=2.2, label="đo được")
    ax[1].set_xticks(x, [r["data"].replace("k=2, ", "") for r in T]); ax[1].set_ylabel("hiệu chỉnh so với bậc một (%)"); ax[1].legend(loc="upper left"); ax[1].set_title("Ba nguồn hiệu chỉnh (η = 0.5, λ = 1e-3)")
    S = sorted(S, key=lambda r: r["upper"] / r["delta"]); j = np.arange(1, 25); lo = [r["lower"] / r["delta"] for r in S]; up = [r["upper"] / r["delta"] for r in S]
    ax[2].vlines(j, lo, up, color=GRID, lw=5); ax[2].semilogy(j, up, "s", color=C2, ms=5, label="cận trên"); ax[2].semilogy(j, lo, "o", color=C1, ms=5, label="cận dưới")
    ax[2].axhline(1, color=INK, lw=1.2, ls=":"); ax[2].set_ylim(0.7, 7); ax[2].set_yticks([1, 2, 4], ["1", "2", "4"]); ax[2].yaxis.set_minor_formatter(NullFormatter())
    ax[2].set_xlabel("24 lần chạy của E3.1"); ax[2].set_ylabel("cận / Δ đo được"); ax[2].legend(loc="upper left"); ax[2].set_title("Cận dưới sát, cận trên lỏng")
    fig.suptitle("E3.4 · Công thức và hai cận của Δ, không cần chạy SGD", x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    fig.tight_layout(); fig.savefig("figs/E3_4_formula.png"); plt.close(fig)

def E35():
    rows = []
    for name, k, a in CONFIGS:
        Z = data(k, a); R2 = (Z ** 2).sum(1).max()
        for lam in [1e-2, 1e-3]:
            for eta in [0.025, 0.05, 0.1, 0.2, 0.4]:
                th = theory(Z, eta, lam); g = th["h"][1] - th["h"][0]
                o = simulate(Z, eta, lam, 64, int(3 / (eta * lam) + 20 / (eta * g)), min(int(20 / (eta * lam)), 3_000_000))
                r = dict(data=name, lam=lam, eta=eta, phi=o["phi"].mean(), se=o["phi"].std(ddof=1) / 8, P=th["P"], phimax=o["phimax"], allowed=bool(eta * R2 <= 2 * (1 - eta * lam)))
                if lam == 1e-3: r.update(escape=np.median(escape_times(Z, eta, lam)), escape_pred=th["escape"])
                rows.append(r)
                print(f"E3.5 {name:17s} λ={lam:g} η={eta:<5}: E sin² = {r['phi']:.2e}, đo/dự đoán = {r['phi']/r['P']:.3f} ± {r['se']/r['P']:.3f}, lớn nhất {r['phimax']:.2g}"
                      + (f", rời v₂: {r['escape']:.0f} bước (dự đoán {r['escape_pred']:.0f})" if lam == 1e-3 else "") + ("" if r["allowed"] else "  [ngoài giả thiết]"), flush=True)
    save("E3_5", rows)

def fig35():
    R = load("E3_5"); fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    for name, (col, mk) in COL.items():
        S = [r for r in R if r["data"] == name and r["lam"] == 1e-3]; eta = [r["eta"] for r in S]
        ax[0].loglog(eta, [r["phi"] for r in S], mk, color=col, mec=SURF, mew=1.2, ms=8, label=name); ax[0].loglog(eta, [r["P"] for r in S], color=col, lw=1.2, ls=":")
        ax[1].errorbar(eta, [r["phi"] / r["P"] for r in S], [2 * r["se"] / r["P"] for r in S], marker=mk, color=col, ms=6, lw=1.6, capsize=2)
        ax[2].loglog([r["escape_pred"] for r in S], [r["escape"] for r in S], mk, color=col, mec=SURF, mew=1.2, ms=8)
    ax[0].set_xlabel("η"); ax[0].set_ylabel("trung bình sin²(góc giữa u và v₁)"); ax[0].legend(); ax[0].set_title("u bám v₁, lệch cỡ √η (nét chấm: dự đoán)")
    ax[1].set_xscale("log"); ax[1].axhline(1, color=INK2, ls=":", lw=1.3); ax[1].set_ylim(0.8, 2.3); ax[1].set_xlabel("η"); ax[1].set_ylabel("đo được / dự đoán"); ax[1].set_title("Chỉ a=(2, 2) với η lớn là trượt")
    for a in ax[:2]: a.set_xticks([0.025, 0.05, 0.1, 0.2, 0.4], ["0.025", "0.05", "0.1", "0.2", "0.4"]); a.xaxis.set_minor_formatter(NullFormatter())
    lim = [1.5e3, 3e5]; ax[2].plot(lim, lim, color=INK2, ls=":", lw=1.3); ax[2].set_xlabel("dự đoán (bước)"); ax[2].set_ylabel("đo được (trung vị, bước)"); ax[2].set_title("Đặt u vào hướng sai: bao lâu thì thoát")
    fig.suptitle("E3.5 · Hướng u tự quay về hướng co yếu nhất v₁ (λ = 1e-3)", x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    fig.tight_layout(); fig.savefig("figs/E3_5_direction.png"); plt.close(fig)

def E33():
    bound = [dict(data=r["data"], lam=r["lam"], camuto=np.log(100) / r["chiC"], lyap=np.log(100) / (r["chiC"] + r["delta"])) for r in load("E3_1") if r["eta"] == 0.5]
    for b in bound: print(f"E3.3 {b['data']:17s} λ={b['lam']:g}: ln n/χ_C = {b['camuto']:.0f}, ln n/χ₁ = {b['lyap']:.0f}, số chiều thật ≤ 2")
    high = []
    for d, k in [(20, 5), (20, 20), (50, 5)]:
        Z = designed_d(200, k, d, np.random.default_rng(100 * d + k))[0]
        for lam in [1e-3, 1e-4]:
            o = measure(Z, 0.5, lam, chains=16, tmult=60); r = dict(d=d, k=k, lam=lam, ratio=1 + o["D"].mean() / o["chiC"], ratio_pred=np.linalg.eigvalsh(hessian(Z, w_star(Z, lam), lam))[0] / lam)
            high.append(r); print(f"E3.3 d={d} k={k:<2} λ={lam:g}: χ₁/χ_C = {r['ratio']:.3f} (dự đoán {r['ratio_pred']:.3f})", flush=True)
    save("E3_3", dict(bound=bound, high=high))

def fig33():
    O = load("E3_3"); fig, ax = plt.subplots(1, 2, figsize=(11, 4.2)); S = [b for b in O["bound"] if b["data"] == "k=2, a=(2, 2)"]; lam = [b["lam"] for b in S]
    ax[0].loglog(lam, [b["camuto"] for b in S], "^-", color=C2, ms=8, mec=SURF, label="ln n / χ_C  (Camuto)"); ax[0].loglog(lam, [b["lyap"] for b in S], "o-", color=C1, ms=8, mec=SURF, label="ln n / χ₁  (số mũ thật)")
    ax[0].axhline(2, color=INK, lw=1.6); ax[0].text(1.05e-2, 2.3, "số chiều lớn nhất có thể: d = 2", color=INK, fontsize=9); ax[0].set_ylim(1, 3e5); ax[0].invert_xaxis()
    ax[0].set_xlabel("λ"); ax[0].set_ylabel("cận của số chiều"); ax[0].legend(loc="upper left"); ax[0].set_title("Tốt lên 2.6–6.6 lần, vẫn cao hơn d = 2 hàng trăm lần")
    H = O["high"]; x = np.arange(len(H)); ax[1].bar(x, [h["ratio"] for h in H], 0.5, color=C1, label="đo được"); ax[1].hlines([h["ratio_pred"] for h in H], x - 0.3, x + 0.3, color=INK, lw=2.2, label="dự đoán h_min/λ")
    ax[1].axhline(1, color=INK2, lw=1); ax[1].set_xticks(x, [f"d={h['d']}, k={h['k']}\nλ={h['lam']:g}" for h in H], fontsize=8.5); ax[1].set_ylim(0, 1.6); ax[1].set_ylabel("χ₁ / χ_C"); ax[1].legend(loc="upper left"); ax[1].set_title("Nhiều chiều, ít SV: gần như không lệch")
    fig.suptitle("E3.3 · Thay số mũ thật vào cận của Camuto thì được gì", x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    fig.tight_layout(); fig.savefig("figs/E3_3_bound.png"); plt.close(fig)

RUN = {"E3.1": (E31, fig31), "E3.2": (E32, fig32), "E3.3": (E33, fig33), "E3.4": (E34, fig34), "E3.5": (E35, fig35)}

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which not in [*RUN, "all", "figs"]: sys.exit("python run_e3.py E3.1|E3.2|E3.3|E3.4|E3.5|all|figs")
    if which != "figs": print("vòng lặp:", "C (gcc)" if LIB else "numpy")
    for name, (run, fig) in RUN.items():
        if which in (name, "all"): t = time.time(); run(); print(f"{name} xong sau {time.time()-t:.0f}s")
        if which in (name, "all", "figs"): fig()
