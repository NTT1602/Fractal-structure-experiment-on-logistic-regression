# Max-margin của SGD ↔ hình học của độ đo bất biến

Bộ thực nghiệm nhỏ (chủ yếu 2D) cho **logistic regression tuyến tính không bias trên dữ liệu tách được**, huấn luyện bằng SGD. Bộ thực nghiệm nối hai mảng lý thuyết:

- **Implicit bias / max-margin** (Soudry et al. 2018, Nacson et al. 2019): khi không regularize, hướng của SGD hội tụ về nghiệm SVM.
- **Hình học fractal của độ đo bất biến của SGD** (Camuto et al. 2021): khi có regularization, SGD có một phân phối dừng. "Số chiều" của phân phối này được dùng để chặn sai số tổng quát hoá.

Kết luận chung: **mọi đại lượng hình học của SGD gần max-margin (độ cong, tốc độ co, hình dạng và số chiều của đám mây dừng) đều do các support vector quyết định. Khoảng cách tổng quát hoá nằm ở tâm $w^\star_\lambda$ của đám mây, không nằm ở đám mây.**

## Cách chạy

```
python run_mechanism.py E1|E2|E3|E4|all     # cơ chế  (E1 mất ~3 phút, còn lại < 1 phút)
python run_generalization.py E5             # tổng quát hoá: mô phỏng + phân tích (~5 phút)
python run_generalization.py E5a            # chỉ phân tích và vẽ lại từ out/E5_rows.json
```

Cần `numpy`, `scipy`, `matplotlib`. Kết quả số nằm trong `out/*.json` và `out/*.log`, hình nằm trong `figs/`.

Trên Windows, đặt `PYTHONIOENCODING=utf-8` trước khi chạy (PowerShell: `$env:PYTHONIOENCODING="utf-8"`). Nếu không, lệnh `print` các ký tự như `‖` sẽ báo `UnicodeEncodeError`.

| | Câu hỏi | Liên hệ |
|---|---|---|
| E1 | $\lambda=0$: hướng → max-margin, $\lVert w_t\rVert \sim \gamma^{-1}\ln t$, loss $\sim 1/t$, $\eta\propto b$ | Nacson et al. 2019 |
| E2 | $\lambda\to 0$: $w^\star_\lambda$ → max-margin; trọng số gradient → biến đối ngẫu $\alpha$ | cầu nối |
| E3 | $H(w^\star_\lambda)\approx\lambda(I+\rho_\lambda G)$; số mũ Lyapunov so với chuẩn toán tử | Camuto et al. 2021, Cor. 1 |
| E4 | Đám mây dừng nằm trong $\operatorname{span}(\text{SV})$; số chiều phụ thuộc thang đo | hình học của độ đo bất biến |
| E5 | gap $=$ gap của tâm $w^\star_\lambda$ $+$ phần do đám mây; so các độ đo độ phức tạp | cận tổng quát hoá |

---

## 0. Setting và ký hiệu chung

### 0.1 Dữ liệu, margin, loss

Mẫu $(x_i, y_i)$, với $x_i\in\mathbb R^d$ và $y_i\in\lbrace -1,+1\rbrace $, $i=1,\dots,n$. Bộ phân loại tuyến tính thuần nhất (không bias) là $x\mapsto\operatorname{sign}\langle w,x\rangle$. Đặt

$$
z_i = y_i x_i, \qquad m_i(w) = \langle w, z_i\rangle \quad(\text{margin của điểm } i).
$$

Điểm $i$ được phân loại đúng khi và chỉ khi $m_i(w)>0$. Ma trận $Z\in\mathbb R^{n\times d}$ có hàng thứ $i$ là $z_i^\top$. Dữ liệu **tách được** nếu tồn tại $w$ với $m_i(w)>0$ cho mọi $i$.

Logistic loss và hàm sigmoid:

$$
\ell(m)=\ln\negthinspace \left(1+e^{-m}\right),\qquad \sigma(t)=\frac{1}{1+e^{-t}},\qquad
\ell'(m) = -\sigma(-m),\qquad \ell''(m)=\sigma(m)\thinspace \sigma(-m).
$$

Với $m$ lớn: $\sigma(-m)\approx e^{-m}$ và $\sigma(m)\approx 1$. Hầu hết các đạo hàm bên dưới dựa trên hai xấp xỉ này.

### 0.2 Bài toán có regularization và nghiệm $w^\star_\lambda$

$$
F_\lambda(w) = \frac1n\sum_{i=1}^n \ell\big(\langle w,z_i\rangle\big) + \frac\lambda2\lVert w\rVert^2 .
$$

$$
\nabla F_\lambda(w) = -\frac1n\sum_{i} \sigma(-m_i)\thinspace z_i + \lambda w,\qquad
\nabla^2 F_\lambda(w) = H(w) = \frac1n\sum_i \sigma(m_i)\sigma(-m_i)\thinspace  z_i z_i^\top + \lambda I .
$$

Với $\lambda>0$, $F_\lambda$ lồi chặt nên có nghiệm duy nhất $w^\star_\lambda$. Cho gradient bằng 0, ta được **điều kiện dừng**

$$
\boxed{\thickspace \lambda\thinspace  w^\star_\lambda = \frac1n\sum_{i=1}^n s_i\thinspace  z_i,\qquad s_i=\sigma\negthinspace \big(-m_i(w^\star_\lambda)\big)\thickspace }\qquad(\star)
$$

Tức là $w^\star_\lambda$ là tổ hợp tuyến tính của các $z_i$ với trọng số $s_i$. Điểm có margin nhỏ có trọng số lớn, và trọng số giảm như $e^{-m_i}$.

**`hessian(Z, w, lam)`** trả về $H(w)$. **`w_star(Z, lam, w0)`** tìm $w^\star_\lambda$ bằng Newton: $w\leftarrow w - t\thinspace H^{-1}\nabla F_\lambda$, với $t$ chọn theo backtracking Armijo $F_\lambda(w-tp)\le F_\lambda(w)-10^{-4}\thinspace t\thinspace \langle\nabla F_\lambda,p\rangle$. Vòng lặp dừng khi $\lVert\nabla F_\lambda\rVert\le 10^{-11}\thinspace \lambda\max(\lVert w\rVert,10^{-3})$. Khi quét nhiều giá trị $\lambda$, hàm được warm start từ nghiệm của $\lambda$ trước.

### 0.3 SVM cứng không bias

$$
\hat w=\arg\min_w \tfrac12\lVert w\rVert^2\quad\text{s.t.}\quad \langle w,z_i\rangle\ge 1\ \ \forall i .
$$

Bài toán đối ngẫu, với $K=ZZ^\top$:

$$
\max_{\alpha\ge 0}\ \sum_i\alpha_i - \tfrac12\alpha^\top K\alpha,\qquad \hat w=\sum_i \alpha_i z_i .
$$

Theo KKT, $\alpha_i>0$ chỉ khi $m_i(\hat w)=1$. Các điểm đó là **support vector (SV)**, và $k$ là số SV. **Margin hình học** là $\gamma = \min_i\langle \hat w/\lVert\hat w\rVert, z_i\rangle = 1/\lVert\hat w\rVert$.

Hai đẳng thức được dùng nhiều lần:

$$
\sum_i\alpha_i = \sum_i\alpha_i\langle z_i,\hat w\rangle = \lVert\hat w\rVert^2=\frac1{\gamma^2},
\qquad
p_i := \frac{\alpha_i}{\sum_j\alpha_j}=\gamma^2\alpha_i .
$$

Từ đó định nghĩa thêm:

- **Entropy và số SV hiệu dụng:** $\thickspace \mathcal H(p) = -\sum_i p_i\ln p_i,\quad k_{\rm eff}=e^{\mathcal H(p)}\in[1,k]$.
- **Ma trận SV:** $\thickspace G=\sum_i\alpha_i z_i z_i^\top$ (ma trận $d\times d$, chỉ gồm SV, hạng $\le k$).
- **Độ lớn chuẩn hoá:** $\thickspace \rho(w)=\gamma\lVert w\rVert$. Nếu $w=\rho\thinspace \hat w$ thì mọi SV có margin đúng bằng $\rho$. Vậy $\rho$ vừa là "w lớn gấp bao nhiêu lần $\hat w$", vừa là margin của SV.

**`svm_nobias(Z)`** giải bài toán đối ngẫu (dạng $\min\ \tfrac12\alpha^\top K\alpha-\mathbf 1^\top\alpha$, $\alpha\ge 0$) bằng L-BFGS-B. Sau đó nó "đánh bóng" nghiệm: trên tập active $A$, giải $K_{AA}\alpha_A=\mathbf 1$ và loại các phần tử $\alpha\le 0$. Hàm trả về $(\hat w,\alpha)$.

### 0.4 SGD như một hệ hàm lặp ngẫu nhiên (IFS)

Mỗi bước bốc $b$ chỉ số đều, độc lập, có hoàn lại, thành batch $B_t$:

$$
w_{t+1}=h_{B_t}(w_t),\qquad
h_B(w) = (1-\eta\lambda)\thinspace w + \frac{\eta}{b}\sum_{i\in B}\sigma(-\langle w,z_i\rangle)\thinspace z_i .
$$

Đây đúng là $w - \eta\big(\nabla_{\negthinspace B}\text{loss} + \lambda w\big)$. Mỗi batch cho một ánh xạ $h_B$, nên SGD là một **IFS**. Jacobian của một bước là

$$
J_B(w) = Dh_B(w) = (1-\eta\lambda)\thinspace I - \frac\eta b\sum_{i\in B}\sigma(m_i)\sigma(-m_i)\thinspace z_i z_i^\top ,
$$

một ma trận **đối xứng**, với $\mathbb E_B[J_B(w)] = I-\eta H(w)$.

- $\lambda>0$: SGD có **độ đo dừng** $\mu_{\eta,\lambda}$, với thời gian hồi phục $\tau = 1/(\eta\lambda)$ (vì $(1-\eta\lambda)^\tau\approx e^{-1}$).
- $\lambda=0$: không có điểm dừng, và $\lVert w_t\rVert\to\infty$.

**`sgd(Z, eta, lam, W0, rng, b, burn, n_rec, rec_every, lyap)`** chạy $R$ chuỗi song song, mỗi hàng của `W0` là một chuỗi. Nó chạy `burn` bước, rồi ghi `n_rec` trạng thái, mỗi `rec_every` bước một lần. Nếu `Z` có shape $(R,n,d)$ thì mỗi chuỗi dùng tập dữ liệu riêng. Với `lyap=True`, hàm đo thêm các số mũ Lyapunov (xem E3).

### 0.5 Dữ liệu được thiết kế

**`designed2d(n, k, rng, γ=1, a=(a₁,a₂), gap=1, s=1, τ=1.5, φ=30°)`** sinh dữ liệu trong $\mathbb R^2$. Đặt $u=(\cos\varphi,\sin\varphi)$ và $u_\perp=(-\sin\varphi,\cos\varphi)$.

- **SV:** với $k=1$, $z_1=\gamma u$. Với $k=2$, $z_1=\gamma u+a_1u_\perp$ và $z_2=\gamma u-a_2u_\perp$.
- **$n-k$ điểm còn lại:** $z=p\thinspace u+\ell\thinspace u_\perp$, với $p\sim\mathcal U[\gamma+\mathrm{gap},\ \gamma+\mathrm{gap}+s]$ và $\ell\sim\mathcal U[-\tau,\tau]$. Margin của chúng dưới $\hat w$ là $p/\gamma\ \ge 1+\mathrm{gap}/\gamma$.

Khi đó $\hat w = u/\gamma$. Với $k=2$, giải $\sum\alpha_iz_i=u/\gamma$ được

$$
\alpha_1=\frac{a_2}{\gamma^2(a_1+a_2)},\quad \alpha_2=\frac{a_1}{\gamma^2(a_1+a_2)},\qquad
p=\Big(\tfrac{a_2}{a_1+a_2},\tfrac{a_1}{a_1+a_2}\Big),
$$

$$
G = u u^\top + \frac{a_1a_2}{\gamma^2}\thinspace u_\perp u_\perp^\top
\quad\Longrightarrow\quad \operatorname{eig}(G)=\Big\lbrace 1,\ \frac{a_1a_2}{\gamma^2}\Big\rbrace \ (k=2),\qquad \lbrace 1,\ 0\rbrace \ (k=1).
$$

**`designed_d(n, k, d, rng, γ=1, a=1, gap=1, s=1, τ=0.5)`** sinh dữ liệu trong $\mathbb R^d$ với $\hat w=e_1/\gamma$. Các SV là $\gamma e_1 + a\thinspace v_j$ ($j=1..k$), với $v_j$ là các đỉnh (chuẩn hoá) của một đơn hình đều nằm trong $\operatorname{span}\lbrace e_2,\dots,e_k\rbrace $. Do đó $\dim\operatorname{span}(\text{SV})=k$. Các điểm còn lại là $p\thinspace e_1+\ell$, với $\ell\in[-\tau,\tau]^{d-1}$ nằm trên các toạ độ $2..d$.

### 0.6 Bảng đối chiếu code ↔ ký hiệu

| code | ký hiệu | | code | ký hiệu |
|---|---|---|---|---|
| `Z` | $Z$, hàng $z_i^\top$ | | `w_hat`, `alpha` | $\hat w$, $\alpha$ |
| `eta`, `lam`, `b` | $\eta,\ \lambda,\ b$ | | `gamma` | $\gamma = 1/\lVert\hat w\rVert$ |
| `w_star(Z, lam)` | $w^\star_\lambda$ | | `rho` | $\rho_\lambda=\gamma\lVert w^\star_\lambda\rVert$ |
| `sig(-(Z@w))` | $s_i=\sigma(-m_i)$ | | `k_eff` (E2) | $e^{\mathcal H(p)}$ |
| `hessian(Z, w, lam)` | $H(w)$ | | `G`, `g` | $G$, $\operatorname{eig}(G)$ |
| `u`, `up` | $u$, $u_\perp$ | | `tau` | $\tau=1/(\eta\lambda)$ |
| `l1`, `lsum`, `lop` | $\ell_1$, $\ell_1+\ell_2$, $\mathbb E\ln\lVert J\rVert_{\rm op}$ | | `chi1`, `chi2` | $\chi_1,\chi_2$ |
| `ou_cov(Z, w, lam, eta)` | $\Sigma$ (hiệp phương sai dừng tuyến tính hoá) | | `camuto` | $\mathcal R$ |

---

## E1 · $\lambda=0$: hướng của SGD → max-margin

![E1](figs/E1_nacson.png)

### Lý thuyết

Với $\lambda=0$, dữ liệu tách được, và learning rate đủ nhỏ, GD và SGD thoả (Soudry et al. 2018; Nacson et al. 2019)

$$
w_t = \hat w\thinspace \ln t + r_t,\qquad \sup_t\lVert r_t\rVert<\infty .
$$

Hệ quả:

$$
\lVert w_t\rVert = \frac1\gamma\ln t + O(1),\qquad
\left\lVert\frac{w_t}{\lVert w_t\rVert}-\frac{\hat w}{\lVert\hat w\rVert}\right\rVert = O\negthinspace \Big(\frac1{\ln t}\Big),\qquad
F_0(w_t)=O\negthinspace \Big(\frac1t\Big).
$$

**Suy luận heuristic.** Ở giai đoạn muộn, chỉ SV còn đóng góp gradient đáng kể, và $w\approx\rho\hat w$ với $\rho=\gamma^2\langle w,\hat w\rangle$. Chiếu một bước (lấy trung bình theo batch) lên $\hat w$:

$$
\rho_{t+1}-\rho_t=\gamma^2\Big\langle \frac\eta n\sum_i s_iz_i,\hat w\Big\rangle\approx \frac{\eta\gamma^2}{n}\sum_{i\in\rm SV}e^{-m_i}\approx \frac{\eta\gamma^2k'}{n}e^{-\rho_t}
$$

với $k'$ là một hằng số cỡ số SV. Coi đây là phương trình vi phân $\dot\rho=c\thinspace e^{-\rho}$, ta được $e^{\rho_t}\approx ct$. Từ đó $\rho_t\approx\ln t$, $\lVert w_t\rVert=\rho_t/\gamma\approx\gamma^{-1}\ln t$, và $F_0\approx\frac{k'}{n}e^{-\rho_t}\propto 1/t$. Phần dư $r_t$ bị chặn, nên sai lệch hướng $\approx\lVert r_{t,\perp}\rVert/\lVert w_t\rVert\propto 1/\ln t$.

**Linear scaling $\eta=\eta_0 b$.** Một bước dịch chuyển $\eta_0 b\cdot\overline{\nabla}_B$, và mỗi epoch có $n/b$ bước. Tổng dịch chuyển mỗi epoch vì thế $\approx\eta_0 n\thinspace \overline\nabla$, không phụ thuộc $b$. Khi vẽ theo epoch, các đường của các $b$ khác nhau trùng nhau.

### Code (`run_mechanism.py`, `E1`)

- Dữ liệu `designed2d(100, 2)` với $\gamma=1$ và $a=(1,0.5)$. Chạy $R=8$ chuỗi từ $w_0=0$ với $\eta_0=0.05$, $b\in\lbrace 1,4,16\rbrace $, $\eta=\eta_0b$, tới $30\thinspace 000$ epoch, và đo tại 55 mốc cách đều theo thang log.
- Ba đại lượng (trung bình trên $R$ chuỗi): $\lVert w_t\rVert$, $D_t=\lVert w_t/\lVert w_t\rVert-\hat w/\lVert\hat w\rVert\rVert$, và $L_t=\frac1n\sum_i\ell(m_i(w_t))$.
- Hồi quy trên epoch $\ge 3000$: độ dốc của $\lVert w\rVert$ theo $\ln t$ (lý thuyết: $1/\gamma$) và của $\ln L$ theo $\ln t$ (lý thuyết: $-1$). Thêm $D_t\cdot\ln t_{\rm step}$ với $t_{\rm step}=\text{epoch}\cdot n/b$, đại lượng này phải gần hằng số.

### Kết quả (`out/E1.json`, $\gamma=1$)

| $b$ | độ dốc $\lVert w\rVert$ theo $\ln t$ | độ dốc $\ln L$ theo $\ln t$ | $D$ cuối | $D\cdot\ln t_{\rm step}$ (4 điểm muộn) |
|---|---|---|---|---|
| 1 | 0.924 | −0.933 | 0.0520 | 0.70 → 0.78 |
| 4 | 0.924 | −0.933 | 0.0519 | 0.63 → 0.70 |
| 16 | 0.924 | −0.933 | 0.0518 | 0.55 → 0.63 |

- Ba cỡ batch cho kết quả trùng nhau đến 3 chữ số, đúng như linear scaling dự đoán.
- Hai độ dốc gần với $1/\gamma=1$ và $-1$, nhưng chưa bằng hẳn: trong cửa sổ $[3\cdot10^3,3\cdot10^4]$ epoch hệ vẫn chưa hoàn toàn ở chế độ tiệm cận.
- $D\cdot\ln t$ chỉ thay đổi khoảng 10% khi $t$ tăng 10 lần. Giá trị khác nhau giữa các $b$ vì $\ln t_{\rm step}$ lệch nhau một hằng số $\ln(n/b)$.

---

## E2 · Cầu nối $\lambda\to 0$: $w^\star_\lambda$ → max-margin

![E2](figs/E2_bridge.png)

### Lý thuyết

So sánh điều kiện dừng $(\star)$ với công thức của SVM:

$$
w^\star_\lambda = \frac{1}{n\lambda}\sum_i s_i z_i
\qquad\text{và}\qquad
\hat w=\sum_i\alpha_i z_i .
$$

Cả hai đều là tổ hợp tuyến tính của các $z_i$. Hướng của $w^\star_\lambda$ tiến về hướng của $\hat w$ khi **trọng số chuẩn hoá** $s_i/\sum_js_j$ tiến về $p_i=\alpha_i/\sum_j\alpha_j$.

**Định lượng $\rho_\lambda$.** Giả thiết (ở bậc dẫn đầu khi $\lambda\to0$):

- (A1) $w^\star_\lambda=\rho\thinspace \hat w+v$, với $\rho=\gamma^2\langle w^\star_\lambda,\hat w\rangle$, $v\perp\hat w$, và $\lVert v\rVert=O(1)$;
- (A2) các điểm không phải SV có $s_i$ không đáng kể;
- (A3) $s_i\approx e^{-m_i}$;
- các SV độc lập tuyến tính, nên hệ số trong $(\star)$ là duy nhất.

So hệ số của $z_i$ ($i\in$ SV) hai vế của $(\star)$, bỏ qua $\lambda v=O(\lambda)$ so với $\lambda\rho$:

$$
\frac1n e^{-m_i}=\lambda\rho\thinspace \alpha_i
\quad\Longrightarrow\quad
m_i=\ln\frac{\gamma^2}{n\lambda\rho}-\ln p_i .
$$

Lấy trung bình có trọng số $p_i$ và dùng $\sum_ip_im_i=\gamma^2\langle w^\star_\lambda,\sum_i\alpha_iz_i\rangle=\gamma^2\langle w^\star_\lambda,\hat w\rangle=\rho$:

$$
\rho=\ln\frac{\gamma^2}{n\lambda\rho}+\mathcal H(p)
\qquad\Longrightarrow\qquad
\boxed{\thickspace \rho+\ln\rho=\ln\frac{k_{\rm eff}\thinspace \gamma^2}{n\lambda}\thickspace }
$$

Nghiệm có dạng $\rho_\lambda=\ln\frac1\lambda-\ln\ln\frac1\lambda+O(1)$, nên $\lVert w^\star_\lambda\rVert=\rho_\lambda/\gamma\approx\gamma^{-1}\ln(1/\lambda)$. So với E1 ($\lVert w_t\rVert\approx\gamma^{-1}\ln t$): **$\lambda$ đóng vai trò của $1/t$**.

Ý nghĩa của từng số hạng:

- $\ln\rho$ đến từ chữ $\rho$ trong vế trái $\lambda w^\star=\lambda\rho\hat w$: lực regularization tăng tỉ lệ với $\rho$.
- $\ln k_{\rm eff}$ xuất hiện vì có $k$ SV chia nhau lực kéo. Mỗi SV chỉ cần kéo khoảng $1/k_{\rm eff}$, nên margin được lớn hơn khoảng $\ln k_{\rm eff}$.

**Góc lệch.** Từ $m_i=\rho+\langle v,z_i\rangle$ ta có $\langle v,z_i\rangle=\ln(1/p_i)-\mathcal H(p)$. Vế phải **không phụ thuộc $\lambda$**, nên $v$ là một vector cố định, và

$$
\angle(w^\star_\lambda,\hat w)\approx\frac{\lVert v\rVert}{\lVert w^\star_\lambda\rVert}=\frac{\gamma\lVert v\rVert}{\rho_\lambda}=O\negthinspace \Big(\frac{1}{\ln(1/\lambda)}\Big).
$$

Với `designed2d`, $k=2$, đặt $v=\beta u_\perp$, ta được $\beta=\big(\ln(1/p_1)-\mathcal H(p)\big)/a_1$. Với $a=(1,0.5)$: $p=(1/3,2/3)$, $k_{\rm eff}=1.890$, $\beta=0.462$, và dự đoán góc $\approx 26.5^\circ/\rho_\lambda$.

**Vì sao các điểm không phải SV biến mất.** Với $i\notin$ SV, margin là $m_i\approx\rho\thinspace (1+\delta_i)$ với $\delta_i\ge\mathrm{gap}/\gamma$. Do đó

$$
\frac{s_i}{s_{\rm SV}}\approx e^{-\rho\thinspace \delta_i}\ \xrightarrow[\lambda\to0]{}\ 0 .
$$

Margin của mọi điểm tăng cùng tỉ lệ $\rho$, nhưng trọng số giảm theo hàm mũ của margin. Gradient vì thế tự "lọc" ra các SV. Đây là cơ chế của implicit bias.

### Code (`run_mechanism.py`, `E2`)

- Dữ liệu `designed2d(100, 2)` với $a=(1,0.5)$. Quét 29 giá trị $\lambda\in[10^{-8},10^{-1}]$ (thang log), tính $w^\star_\lambda$ bằng Newton có warm start.
- Ba đại lượng:
  - $\rho_\lambda=\gamma\lVert w^\star_\lambda\rVert$;
  - góc $\arccos\langle w^\star_\lambda/\lVert w^\star_\lambda\rVert,\ \hat w/\lVert\hat w\rVert\rangle$, tính bằng độ;
  - khoảng cách total variation $\mathrm{TV}=\tfrac12\sum_i\big\lvert s_i/\textstyle\sum_js_j-p_i\big\rvert$.
- Đường dự đoán: giải $\rho+\ln\rho=c$ bằng Newton một biến, $\rho\leftarrow\rho-(\rho+\ln\rho-c)/(1+1/\rho)$.
- **SGD dừng** ($\eta=0.5$, $b=1$, $\lambda\in\lbrace 10^{-1},\dots,10^{-4}\rbrace $): 64 chuỗi bắt đầu tại $w^\star_\lambda$, burn-in $2\tau$, rồi ghi 60 mẫu, mỗi $\tau/4$ bước một mẫu. Vì $\hat w\parallel u$, góc có dấu là $\theta=\operatorname{atan2}(\langle w,u_\perp\rangle,\langle w,u\rangle)$. Code ghi lại $\lvert\bar\theta\rvert$ (bias của tâm đám mây) và $\operatorname{std}\theta$ (độ rộng đám mây).

### Kết quả (`out/E2.json`)

| $\lambda$ | $10^{-1}$ | $10^{-3}$ | $10^{-5}$ | $10^{-6}$ | $10^{-7}$ | $10^{-8}$ |
|---|---|---|---|---|---|---|
| $\rho_\lambda$ (Newton) | 1.21 | 2.96 | 5.85 | 7.81 | 9.87 | 11.98 |
| $\rho$ dự đoán | 0.16 | 2.17 | 5.79 | 7.79 | 9.86 | 11.97 |
| góc (°) | 1.18 | 2.09 | 3.21 | 2.69 | 2.24 | 1.90 |
| góc $\times\rho$ | 1.4 | 6.2 | 18.8 | 21.0 | 22.1 | 22.7 |
| TV | 0.91 | 0.48 | 0.064 | 0.035 | 0.026 | 0.022 |

- Công thức cho $\rho$ khớp đến 2–3 chữ số khi $\lambda\le10^{-5}$. Nó sai ở $\lambda$ lớn, vì (A2) và (A3) chỉ đúng khi $\rho$ lớn.
- **Góc không đơn điệu.** Ở $\lambda$ lớn, góc nhỏ chỉ là trùng hợp: mọi điểm đều kéo $w$ (TV ≈ 0.9), và dữ liệu đối xứng quanh $u$. Ở giữa là giai đoạn chuyển tiếp. Khi $\lambda\le10^{-6}$, góc giảm như $C/\rho_\lambda$, với $C$ đo được là 21 → 22.7, đang tiến dần về giá trị dự đoán 26.5.
- **SGD dừng:**

  | $\lambda$ | $10^{-1}$ | $10^{-2}$ | $10^{-3}$ | $10^{-4}$ |
  |---|---|---|---|---|
  | $\lvert\bar\theta\rvert$ (°) | 1.45 | 1.23 | 2.05 | 3.13 |
  | góc của $w^\star_\lambda$ (°) | 1.18 | 1.29 | 2.09 | 3.13 |
  | $\operatorname{std}\theta$ (°) | 3.55 | 1.66 | 1.05 | 0.58 |

  Tâm đám mây SGD trùng với $w^\star_\lambda$. Độ rộng giảm theo luỹ thừa của $\lambda$, còn bias chỉ giảm như $1/\ln(1/\lambda)$: **bias chậm, nhiễu nhanh**. SGD không bao giờ gần max-margin hơn $w^\star_\lambda$ tính trung bình. Nó chỉ dao động quanh $w^\star_\lambda$.

---

## E3 · Hessian và tốc độ co của SGD viết theo support vector

![E3](figs/E3_hessian_lyapunov.png)

### Lý thuyết: Hessian tại $w^\star_\lambda$

Tại $w^\star_\lambda$, với SV ta có $\sigma(m_i)\approx1$ và $\frac1n s_i\approx\lambda\rho\thinspace \alpha_i$ (từ E2). Phần không phải SV không đáng kể. Do đó

$$
H(w^\star_\lambda)=\frac1n\sum_i\sigma(m_i)\thinspace s_i\thinspace z_iz_i^\top+\lambda I
\ \approx\ \lambda\rho\sum_{i}\alpha_iz_iz_i^\top+\lambda I
=\boxed{\thickspace \lambda\thinspace (I+\rho_\lambda G)\thickspace }
$$

$$
\operatorname{eig}_j\negthinspace \big(H(w^\star_\lambda)\big)/\lambda\ \approx\ 1+\rho_\lambda\thinspace g_j,\qquad g_j=\operatorname{eig}_j(G).
$$

Với `designed2d`:

| hướng | $H/\lambda$ |
|---|---|
| dọc $\hat w$ | $1+\rho$ |
| vuông góc, $k=2$ | $1+\rho\thinspace a_1a_2/\gamma^2$ |
| vuông góc, $k=1$ | $1$ (chỉ còn regularization) |

Phần bị bỏ qua là $\frac1n\sum_{i\notin\rm SV}s_iz_iz_i^\top$. So với $\lambda$, nó có cỡ $\propto\lambda^{\delta}\times$ (thừa số log), với $\delta$ là khe margin tương đối. Nó $\to0$ khi $\lambda\to0$, nhưng có thể đáng kể ở $\lambda$ vừa phải. Với $k=1$, theo hướng vuông góc, $\lambda$ rất nhỏ nên phần này dễ chiếm ưu thế (xem E4c).

### Lý thuyết: số mũ Lyapunov và chuẩn toán tử

Tích các Jacobian dọc theo quỹ đạo, $J^{(T)}=J_{B_T}(w_{T-1})\cdots J_{B_1}(w_0)$, xác định các **số mũ Lyapunov** $\ell_1\ge\ell_2$:

$$
\ell_1=\lim_{T\to\infty}\frac1T\ln\lVert J^{(T)}q\rVert\ \ (q\text{ tổng quát}),\qquad
\ell_1+\ell_2=\mathbb E\ln\lvert\det J\rvert .
$$

Tốc độ co là $\chi_1=-\ell_1\le\chi_2=-\ell_2$; $\chi_1$ là hướng co **yếu nhất**. Vì $\mathbb E J=I-\eta H$, với $\eta$ nhỏ, tích các $J$ hành xử như $e^{-\eta HT}$, nên

$$
\chi_j\approx\eta\thinspace \operatorname{eig}_j\negthinspace \big(H(w^\star_\lambda)\big)\approx\eta\lambda\thinspace (1+\rho_\lambda g_j).
$$

**Chuẩn toán tử bị kẹt khi $b<d$.** Gọi $c_i=\sigma(m_i)\sigma(-m_i)\in(0,\tfrac14]$. Với $b<d$, luôn tồn tại $v\ne0$ vuông góc với mọi $z_i$, $i\in B$. Khi đó $J_Bv=(1-\eta\lambda)v$. Các trị riêng còn lại nằm trong $\big[1-\eta\lambda-\tfrac\eta b\sum_{i\in B}c_i\lVert z_i\rVert^2,\ 1-\eta\lambda\big]$. Nếu $\tfrac\eta b\sum_{i\in B}c_i\lVert z_i\rVert^2\le2(1-\eta\lambda)$ (đúng với mọi cấu hình đo Lyapunov ở E3 và E5, vì $c_i\le\tfrac14$, $\eta\le0.8$, $b=1$ và $\lVert z_i\rVert^2\le11.25$), thì vì $J_B$ đối xứng,

$$
\lVert J_B\rVert_{\rm op}=1-\eta\lambda\quad\text{ở mọi bước}
\qquad\Longrightarrow\qquad
-\mathbb E\ln\lVert J\rVert_{\rm op}=-\ln(1-\eta\lambda)\approx\eta\lambda ,
$$

**không phụ thuộc dữ liệu**. Đây là đại lượng trong Corollary 1 của Camuto et al.: nó không thấy hình học SV, trong khi $\chi_j$ thì có.

### Code (`run_mechanism.py`, `E3`)

- 5 bộ dữ liệu `designed2d(100, k, a)`: $k=1$; $k=2$ với $a_1a_2\in\lbrace 0.25,0.5,1,2\rbrace $.
- Với $\lambda\in\lbrace 10^{-2},10^{-3},10^{-4},10^{-6},10^{-8}\rbrace $: so $\operatorname{eig}(H(w^\star_\lambda))/\lambda$ chính xác với $1+\rho_\lambda g_j$. Cả hai được sắp xếp tăng dần.
- Với $\lambda\ge10^{-4}$: chạy SGD ($\eta=0.5$, $b=1$, 64 chuỗi bắt đầu tại $w^\star_\lambda$, burn-in $\tau$, đo trong $\min(4\tau,60\thinspace 000)$ bước) với `lyap=True`. Tại **mỗi bước**, với $J$ tính tại vị trí hiện tại của SGD và điểm vừa bốc:
  - lặp luỹ thừa: $v=Jq$, cộng dồn $\ln\lVert v\rVert$ vào $\ell_1$, rồi $q\leftarrow v/\lVert v\rVert$;
  - cộng dồn $\ln\lvert\det J\rvert$ (tổng các số mũ) và $\ln\lVert J\rVert_{\rm op}=\ln\max\lvert\operatorname{eig}J\rvert$.
- Lấy trung bình theo thời gian, rồi theo 64 chuỗi: $\chi_1=-\ell_1$, $\chi_2=-\ell_2=-\big[(\ell_1+\ell_2)-\ell_1\big]$. So với $\eta\operatorname{eig}_j(H)$ (tính riêng bằng Newton) và với $-\ln(1-\eta\lambda)$.

### Kết quả (`out/E3.json`)

**Hessian** (chính xác so với dự đoán, dạng $(\text{eig}_1,\text{eig}_2)/\lambda$):

| dữ liệu | $\lambda=10^{-2}$ | $\lambda=10^{-8}$ |
|---|---|---|
| $k=1$ | (1.50, 5.52) vs (1, 2.98) | (1.0005, 12.385) vs (1, 12.384) |
| $k=2$, $a_1a_2=0.25$ | (1.53, 5.35) vs (1.51, 3.03) | (4.005, 13.023) vs (4.005, 13.022) |
| $k=2$, $a_1a_2=2$ | (2.04, 5.37) vs (3.00, 5.00) | (12.97, 25.16) vs (12.97, 24.94) |

Ở $\lambda\le10^{-6}$ dự đoán gần như chính xác. Ở $\lambda$ lớn nó lệch, vì các điểm không phải SV vẫn còn đóng góp.

**Tốc độ co** ($\lambda=10^{-4}$):

| dữ liệu | $\chi_1$ | $\eta\operatorname{eig}_1H$ | $\chi_2$ | $\eta\operatorname{eig}_2H$ | $-\mathbb E\ln\lVert J\rVert_{\rm op}$ |
|---|---|---|---|---|---|
| $k=1$ | $9.07\cdot10^{-5}$ | $7.87\cdot10^{-5}$ | $3.61\cdot10^{-4}$ | $3.72\cdot10^{-4}$ | $5.0001\cdot10^{-5}$ |
| $a_1a_2=0.5$ | $1.71\cdot10^{-4}$ | $1.58\cdot10^{-4}$ | $3.18\cdot10^{-4}$ | $3.29\cdot10^{-4}$ | $5.0001\cdot10^{-5}$ |
| $a_1a_2=2$ | $3.45\cdot10^{-4}$ | $3.34\cdot10^{-4}$ | $3.71\cdot10^{-4}$ | $3.76\cdot10^{-4}$ | $5.0001\cdot10^{-5}$ |

- $\chi_j$ khớp $\eta\operatorname{eig}_jH$ trong khoảng 10–15%. Phần lệch đến từ $\eta$ hữu hạn và từ việc $J$ được tính tại $w_t\ne w^\star$.
- Cột cuối bằng $-\ln(1-\eta\lambda)$ đến 10 chữ số, **như nhau với mọi bộ dữ liệu**. Nó thấp hơn $\chi_1$ tới 7 lần.

---

## E4 · Đám mây dừng nằm trong $\operatorname{span}(\text{SV})$

![E4](figs/E4_cloud_geometry.png)

### Lý thuyết: hiệp phương sai dừng tuyến tính hoá

Đặt $\delta_t=w_t-w^\star_\lambda$. Gần $w^\star_\lambda$, với $b=1$:

$$
\delta_{t+1}=(I-\eta H)\thinspace \delta_t-\eta\thinspace \xi_t,\qquad
\xi_t=-s_{i_t}z_{i_t}+\lambda w^\star_\lambda,\quad\mathbb E\xi_t=0,
$$

$$
C=\operatorname{Cov}(\xi)=\frac1n\sum_is_i^2z_iz_i^\top-\lambda^2w^\star_\lambda w^{\star\top}_\lambda .
$$

Hiệp phương sai dừng $\Sigma$ thoả phương trình Lyapunov rời rạc

$$
\boxed{\thickspace \Sigma=A\Sigma A^\top+\eta^2C,\qquad A=I-\eta H\thickspace }
\qquad\xrightarrow{\ \eta\ \text{nhỏ}\ }\qquad H\Sigma+\Sigma H\approx\eta\thinspace C .
$$

Nếu $H$ và $C$ gần như cùng hệ trục riêng thì $\Sigma_{jj}\approx\eta\thinspace C_{jj}/(2H_{jj})$. Nghĩa là **độ rộng theo mỗi hướng = nhiễu bơm vào ÷ tốc độ co**.

**Vì sao đám mây nằm trong span(SV).** Nhiễu $\xi$ là tổ hợp của các $s_iz_i$. Theo hướng nằm ngoài $\operatorname{span}(\text{SV})$, chỉ có các điểm không phải SV bơm nhiễu, với $s_i$ nhỏ theo hàm mũ. Do đó $C$ gần như có hạng $k$, nằm trong span(SV), và đám mây dẹt theo các hướng còn lại.

Lưu ý: với $k=1$, hướng $u_\perp$ là hướng **co yếu nhất** (E3), nhưng đám mây lại **mỏng nhất** theo hướng đó, vì gần như không có nhiễu được bơm vào.

**Định lượng cho $k=1$ (`designed2d`, $\gamma=1$).** Đặt $\Delta=\mathrm{gap}$. SV có margin $\rho$ và $e^{-\rho}\approx n\lambda\rho$ (E2 với $k_{\rm eff}=1$). Các điểm khác có margin $(1+\Delta+U)\rho$ với $U\sim\mathcal U[0,1]$, và lệch ngang $\ell\sim\mathcal U[-\tau,\tau]$.

- Dọc $u$: $C_\parallel\approx n\lambda^2\rho^2$ và $H_\parallel\approx\lambda(1+\rho)$, nên $\Sigma_\parallel\approx\eta\thinspace n\lambda\rho/2$.
- Vuông góc: $C_\perp\approx\frac{\tau^2}{3}\thinspace \mathbb E_U\big[e^{-2(1+\Delta+U)\rho}\big]$ và $H_\perp\approx\lambda+H_\perp^{\rm far}$, với $H_\perp^{\rm far}\approx\frac{\tau^2}{3}\thinspace \mathbb E_U\big[e^{-(1+\Delta+U)\rho}\big]$.

Có hai chế độ, tuỳ theo số hạng nào chiếm ưu thế trong $H_\perp$:

$$
\frac{\Sigma_\perp}{\Sigma_\parallel}\approx
\begin{cases}
\dfrac{(n\lambda\rho)^{\Delta}}{2}, & H_\perp^{\rm far}\gg\lambda\quad(\text{độ cong }\perp\text{ do điểm xa}),\cr
\text{const}\cdot(n\lambda\rho)^{2\Delta}\times\text{(log)}, & H_\perp^{\rm far}\ll\lambda\quad(\text{độ cong }\perp\text{ do regularization}).
\end{cases}
$$

Vì $H_\perp^{\rm far}/\lambda\propto\lambda^{\Delta}\to0$, **tiệm cận thật sự là $\lambda^{2\Delta}$** (với thừa số log). Với các tham số trong code, khoảng $\lambda\in[10^{-6},10^{-4}]$ nằm ở vùng chuyển tiếp giữa hai chế độ. Ví dụ với $\Delta=0.5$, $\lambda=10^{-6}$ ($\rho=7.57$): công thức chế độ 1 cho $0.0138$, còn đo được (tuyến tính hoá) là $0.0135$.

### Lý thuyết: số chiều đếm ô (box-counting)

Phủ tập điểm bằng lưới ô vuông cạnh $\delta$, và gọi $N(\delta)$ là số ô có chứa điểm. Khi đó

$$
\dim_B=\lim_{\delta\to0}\frac{\ln N(\delta)}{\ln(1/\delta)},\qquad
\text{độ dốc cục bộ } s_j=\log_2\frac{N(\delta_{j+1})}{N(\delta_j)}\quad(\delta_{j+1}=\delta_j/2).
$$

Một dải dài $L$, dày $\sigma_\perp\ll L$, có $s_j\approx1$ khi $\delta\gg\sigma_\perp$ và $s_j\approx2$ khi $\delta\ll\sigma_\perp$. **Số chiều nhìn thấy phụ thuộc thang đo**, và thang chuyển tiếp là $\delta\approx\sigma_\perp$.

### Code (`run_mechanism.py`, `E4`)

- **(a, b)** `designed2d(100, k)` với $k\in\lbrace 1,2\rbrace $, $\mathrm{gap}=2$, $\lambda=10^{-4}$, $\eta=0.5$. Chạy 256 chuỗi × 4000 mẫu (mỗi 20 bước), khoảng $10^6$ điểm. Toạ độ là $(\langle\delta,u\rangle,\langle\delta,u_\perp\rangle)$. Đếm ô với $\delta_j=D/2^j$, $j=1..12$, trong đó $D$ là đường kính. Chỉ dùng các mức có $N<M/20$ ($M$ là số điểm). Khi $N$ gần $M$, mỗi điểm chiếm một ô riêng và độ dốc tụt về 0 một cách giả tạo.
- **(c)** $k=1$, $\mathrm{gap}\in\lbrace 0.5,1\rbrace $. Tỉ lệ phương sai ngoài span(SV) là $\dfrac{u_\perp^\top\Sigma u_\perp}{\operatorname{tr}\Sigma}$, tính theo hai cách:
  - giải phương trình Lyapunov (`ou_cov`, 19 giá trị $\lambda\in[10^{-6},10^{-1.5}]$);
  - đo trực tiếp từ SGD (128 chuỗi × 40 mẫu, $\lambda\in\lbrace 10^{-2},10^{-3},10^{-4}\rbrace $).

  Độ dốc log-log được fit trên 8 giá trị $\lambda$ nhỏ nhất.
- **(d)** `designed_d(200, k, 10)` với $k\in\lbrace 1,3,5\rbrace $, $\lambda=10^{-3}$. Chạy 128 chuỗi × 200 mẫu, rồi lấy trị riêng của ma trận hiệp phương sai mẫu (PCA), chia cho trị riêng lớn nhất.

### Kết quả (`out/E4.json`)

**(a)** Độ lệch chuẩn của đám mây:

| | dọc $\hat w$ | vuông góc |
|---|---|---|
| $k=2$ | 0.061 | 0.055 |
| $k=1$ | 0.070 | 0.00066 |

Với $k=2$ đám mây tròn. Với $k=1$ nó là một dải mỏng hơn khoảng 100 lần.

**(b)** Độ dốc cục bộ:

| | thang thô | thang mịn |
|---|---|---|
| $k=2$ | 1.64–1.88 | 1.64–1.88 |
| $k=1$ | 0.74 → 0.98 | 1.5–1.7 |

Với $k=2$ độ dốc gần 2 ở mọi thang. Với $k=1$ nó gần 1 ở thang thô (một đường), rồi tăng lên khi $\delta$ nhỏ hơn độ dày của dải.

**(c)** Tỉ lệ phương sai ngoài span(SV):

| $\lambda$ | $10^{-2}$ | $10^{-3}$ | $10^{-4}$ | $10^{-6}$ | độ dốc |
|---|---|---|---|---|---|
| gap 0.5, SGD | 0.72 | 0.44 | 0.17 | | |
| gap 0.5, tuyến tính hoá | | 0.44 | | 0.0135 | 0.55 |
| gap 1.0, SGD | 0.53 | 0.136 | 0.019 | | |
| gap 1.0, tuyến tính hoá | | 0.140 | | 0.00021 | 0.99 |

SGD thật khớp tuyến tính hoá. Tỉ lệ $\to0$ khi $\lambda\to0$, và gap càng lớn thì giảm càng nhanh. Các độ dốc 0.55 và 0.99 thuộc vùng chuyển tiếp đã mô tả ở trên.

**(d)** Phương sai PCA (chuẩn hoá):

| | $j=1$ | $2$ | $3$ | $4$ | $5$ | $6$ | $10$ |
|---|---|---|---|---|---|---|---|
| $k=1$ | **1** | 0.10 | 0.09 | 0.08 | 0.08 | 0.07 | 0.05 |
| $k=3$ | **1** | **0.98** | **0.39** | 0.013 | 0.011 | 0.010 | 0.004 |
| $k=5$ | **1** | **0.99** | **0.92** | **0.89** | **0.78** | 0.011 | 0.005 |

Có một cú rơi rõ ràng ngay sau đúng $k$ hướng: **số hướng đáng kể của đám mây $=$ số SV**. Với $k=1$, cú rơi nhỏ hơn vì $\lambda=10^{-3}$ chưa đủ nhỏ, đúng như (c) cho thấy.

---

## E5 · Tổng quát hoá: gap nằm ở tâm, không ở đám mây

![E5](figs/E5_generalization.png)

### Setting

**Phân phối.** Lấy $x\sim\mathcal N\big(0,\operatorname{diag}(1.5^2,0.5^2)\big)$, rồi giữ lại các điểm có $\lvert\langle u^\ast,x\rangle\rvert\ge0.02$ và $\lVert x\rVert\le3$. Nhãn là $y=\operatorname{sign}\langle u^\ast,x\rangle$, với $u^\ast=(\cos40^\circ,\sin40^\circ)$. Phân phối này tách được với margin tối thiểu $0.02$ và có bán kính bị chặn. Code trả về $z=yx$ (`sample_pop`).

**Lỗi.** Lỗi 0-1 và logistic, trên tập train $S$ và trên phân phối $\mathcal D$:

$$
\widehat L_{01}(w)=\frac1n\sum_i\mathbf 1\lbrace \langle w,z_i\rangle\le0\rbrace ,\qquad
L_{01}(w)=\Pr_{z\sim\mathcal D}\big[\langle w,z\rangle\le0\big].
$$

$L_{01}$ được ước lượng trên một tập test chung gồm $20\thinspace 000$ điểm.

**Trung bình theo độ đo dừng.** SGD không trả về một điểm, mà dao động theo $\mu=\mu_{\eta,\lambda,S}$. Lỗi của SGD được định nghĩa là $\bar L=\mathbb E_{w\sim\mu}L(w)$, ước lượng bằng 8 chuỗi × 40 mẫu $=320$ mẫu cho mỗi tập train.

### Phân rã gap

$$
\underbrace{\bar L_{01}-\bar{\widehat L}_{01}}_{\texttt{gap01}}
=\underbrace{L_{01}(w^\star_\lambda)-\widehat L_{01}(w^\star_\lambda)}_{\texttt{gapC}:\ \text{tâm, tất định}}
+\underbrace{\big(\bar L_{01}-L_{01}(w^\star_\lambda)\big)}_{\Delta_{\rm test}}
-\underbrace{\big(\bar{\widehat L}_{01}-\widehat L_{01}(w^\star_\lambda)\big)}_{\Delta_{\rm train}} .
$$

Đặt $\texttt{gapF}=\Delta_{\rm test}-\Delta_{\rm train}$: phần gap do đám mây. Nếu lý thuyết dựa trên đám mây giải thích được tổng quát hoá thì `gapF` phải đáng kể và thay đổi theo $\eta$.

### Các độ đo độ phức tạp được so sánh

**Phía thuật toán (Camuto):**

$$
\mathcal R=\frac{\ln n}{-\mathbb E\ln\lVert J\rVert_{\rm op}}
\ \overset{b<d}{=}\ \frac{\ln n}{-\ln(1-\eta\lambda)}\approx\frac{\ln n}{\eta\lambda}
$$

Theo E3, $\mathcal R$ chỉ phụ thuộc $(n,\eta,\lambda)$ và **mù với dữ liệu**.

**Chiều Kaplan–Yorke** với entropy $h$ và các tốc độ co tăng dần $\chi_1\le\chi_2\le\dots$: gọi $j$ là chỉ số lớn nhất với $\sum_{i\le j}\chi_i\le h$. Khi đó

$$
D_{KY}=j+\frac{h-\sum_{i\le j}\chi_i}{\chi_{j+1}}\qquad(\text{bão hoà ở }d\text{ nếu }h\ge\textstyle\sum_i\chi_i).
$$

Code dùng hai giá trị entropy:

- entropy thô $h=\ln n$;
- entropy hiệu dụng sau khi gộp các ánh xạ "gần như chỉ co" thành một. Với $\kappa_i=\eta\thinspace \mathbb E_\mu[\sigma(-m_i)]\thinspace \lVert z_i\rVert$ là độ lớn cú đẩy của điểm $i$, đặt $k_{\rm eff}=\operatorname{card}\lbrace i:\kappa_i\ge0.1\max_j\kappa_j\rbrace $. Khi đó

$$
h_{\rm eff}=\frac{k_{\rm eff}}{n}\ln n-p_0\ln p_0,\qquad p_0=1-\frac{k_{\rm eff}}{n}.
$$

**Phía dữ liệu (cổ điển, mù thuật toán):**

$$
\text{LOO (Vapnik):}\ \ \mathbb E\big[L_{01}(\hat w_{n-1})\big]\le\frac{\mathbb E[k]}{n},
\qquad
\text{margin:}\ \ \frac{R^2}{\gamma^2n},\quad R=\max_i\lVert z_i\rVert .
$$

**Cỡ đám mây** (đo được):

$$
\frac{\sqrt{\mathbb E_\mu\lVert w-\bar w\rVert^2}}{\mathbb E_\mu\lVert w\rVert} .
$$

Theo E4, $\Sigma\approx\eta C/(2H)$, nên cỡ đám mây $\propto\sqrt\eta$.

**Kendall $\tau$.** Với mỗi tập train và mỗi $\lambda$, chỉ đổi $\eta$ (3 giá trị), rồi tính

$$
\tau=\frac{N_{\rm cùng}-N_{\rm ngược}}{\binom{3}{2}}\in\lbrace \pm1,\pm\tfrac13\rbrace 
$$

giữa $\mathcal R$ và gap (hoặc lỗi test), trong đó $N_{\rm cùng}$ và $N_{\rm ngược}$ là số cặp được xếp cùng thứ tự và ngược thứ tự. Lấy trung bình trên $40\times3=120$ nhóm. Câu hỏi: khi dữ liệu cố định, $\mathcal R$ có xếp đúng thứ tự cấu hình nào tổng quát hoá tốt hơn không?

### Code (`run_generalization.py`)

- `E5()`: với $n\in\lbrace 20,80\rbrace $, sinh 40 tập train; với mỗi $(\eta,\lambda)\in\lbrace 0.05,0.2,0.8\rbrace \times\lbrace 10^{-3},10^{-2},10^{-1}\rbrace $, chạy 8 chuỗi SGD ($b=1$) cho mỗi tập, bắt đầu tại $w^\star_\lambda$. Burn-in $2\tau+50$, rồi ghi 40 mẫu, mỗi $\tau/4$ bước, với `lyap=True`. Tổng cộng $2\times9\times40=720$ dòng, lưu vào `out/E5_rows.json`.
- `E5_analyze()`: tính các đại lượng dẫn xuất, bảng trung bình (18 cấu hình), Kendall $\tau$, các cận cổ điển, rồi vẽ hình. Kết quả lưu vào `out/E5.json`.

### Kết quả (`out/E5.json`)

**Gap 0-1 ($n=20$, điểm %):**

| $\lambda$ | $\eta=0.05$ | $\eta=0.2$ | $\eta=0.8$ | gap của tâm | $\mathcal R$ ($\eta=0.05\to0.8$) |
|---|---|---|---|---|---|
| $10^{-3}$ | 2.12 | 2.12 | 2.13 | 2.12 | 59 913 → 3 743 |
| $10^{-2}$ | 1.86 | 1.83 | 1.62 | 1.87 | 5 990 → 373 |
| $10^{-1}$ | 0.14 | 0.15 | 0.18 | 0.19 | 598 → 36 |

$\mathcal R$ thay đổi 16 lần, nhưng gap gần như không đổi và trùng với gap của tâm. $\lvert\texttt{gapF}\rvert\le0.24$ điểm %. Gap nhỏ ở $\lambda=0.1$ là do underfit: lỗi train khoảng 4.5% và lỗi test khoảng 4.7%, cả hai đều xấu hơn.

**Nhiễu SGD tăng cả hai lỗi:** $\Delta_{\rm test}$ và $\Delta_{\rm train}$ đều dương, tối đa khoảng 0.5 điểm %, và gần bằng nhau. Vì vậy chúng triệt tiêu trong gap. Cỡ đám mây tăng như $\sqrt\eta$: ở $n=20$, $\lambda=10^{-3}$, giá trị là $0.0085\to0.017\to0.035$ khi $\eta$ tăng 4 lần mỗi bước.

**Kendall $\tau(\mathcal R,\cdot)$ khi chỉ đổi $\eta$:**

| | gap 0-1 | gap logistic | lỗi test |
|---|---|---|---|
| $n=20$ | −0.07 | −0.08 | −0.35 |
| $n=80$ | +0.03 | −0.05 | −0.54 |

$\mathcal R$ không xếp hạng được gap ($\tau\approx0$). Với lỗi test, nó còn **ngược chiều**: $\mathcal R$ lớn ($\eta$ nhỏ) đi cùng lỗi test thấp hơn.

**Các cận cổ điển:**

| | lỗi test SVM | $\mathbb E[k]/n$ | $R^2/(\gamma^2n)$ | $\mathbb E[k]$ |
|---|---|---|---|---|
| $n=20$ | 1.99% | 9.75% | 53.7 | 1.95 |
| $n=80$ | 0.27% | 2.47% | 70.8 | 1.98 |

Cận LOO đúng và giảm theo $n$ đúng chiều. Cận margin vô nghĩa ở đây (> 1), vì phân phối có margin rất nhỏ. Chiều Kaplan–Yorke bằng 2.00 ở mọi cấu hình, kể cả với $h_{\rm eff}$, vì $h\gg\chi_1+\chi_2$. Trong setting này nó không phân biệt được gì.

### Kết luận

1. gap $\approx$ gap của tâm $w^\star_\lambda$. Tâm do dữ liệu và $\lambda$ quyết định.
2. Đám mây SGD, đối tượng của lý thuyết fractal, làm tăng lỗi train và lỗi test như nhau, nên gần như không đóng góp vào gap.
3. $\mathcal R$ của Camuto mù với dữ liệu khi $b<d$ (E3), và không dự đoán được gap.
4. Đại lượng có thông tin là đại lượng phụ thuộc dữ liệu: số SV. Nó cũng chính là số chiều của đám mây (E4), và là thứ cận LOO của SVM sử dụng.

---

## Về E6

Thư mục `out/` vẫn còn `E6.json` và `E6.log` (đối chứng với $\eta\lambda$ lớn trong 2D) từ một phiên bản cũ. Code hiện tại **không còn** E6, nên các file này không tái tạo được từ repo.

## Tài liệu tham khảo

- D. Soudry, E. Hoffer, M. S. Nacson, S. Gunasekar, N. Srebro. *The implicit bias of gradient descent on separable data.* JMLR, 2018.
- M. S. Nacson, N. Srebro, D. Soudry. *Stochastic gradient descent on separable data: exact convergence with a fixed learning rate.* AISTATS, 2019.
- A. Camuto, G. Deligiannidis, M. A. Erdogdu, M. Gürbüzbalaban, U. Şimşekli, L. Zhu. *Fractal structure and generalization properties of stochastic optimization algorithms.* NeurIPS, 2021.
- V. Vapnik. *Statistical Learning Theory.* Wiley, 1998 (cận leave-one-out cho SVM).
- J. L. Kaplan, J. A. Yorke. *Chaotic behavior of multidimensional difference equations.* Lecture Notes in Mathematics 730, 1979.
