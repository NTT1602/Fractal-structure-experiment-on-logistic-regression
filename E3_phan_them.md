# Phần thêm của E3: công thức chính xác cho độ lệch

Đọc tiếp từ E3.1 trong [README](README.md). Không cần phần này để hiểu README.

README dừng ở mức: SGD co nhanh hơn con số của Camuto một lượng Δ, cỡ η(h_min − λ). Ở đây có hai việc:

- **E3.4:** tính Δ chính xác hơn, và kẹp nó giữa hai cận.
- **E3.5:** kiểm giả định mà công thức đó dựa vào.

Nhắc lại vài ký hiệu:

| Ký hiệu | Là gì |
|---|---|
| Δ | độ lệch: tốc độ co thật của hướng chậm nhất trừ con số của Camuto |
| $`s_i = \sigma(m_i)\,\sigma(-m_i)`$ | độ cong mà mẫu i đóng góp |
| h_min và v₁ | trị riêng nhỏ nhất của Hessian tại tâm, và hướng của nó |
| u | hướng nối hai bản SGD chạy cùng dãy mẫu |
| a = (a₁, a₂) | khoảng cách ngang từ hai SV tới trục max-margin |

---

## E3.4. Công thức và hai cận của độ lệch

![E3.4](figs/E3_4_formula.png)

**Mục tiêu.** Tính Δ thẳng từ dữ liệu, không cần chạy SGD, và chính xác hơn mức η(h_min − λ).

**Công thức.**

```math
\Delta = \eta\,(h_{\min}-\lambda)(1+\eta\lambda)
+ \Delta_1 + \Delta_2 + \Delta_3 + O(\eta^{5/2}),
\qquad
\Delta_1 = \frac{\eta^2}{2n}\sum_i s_i^2\,(z_i^\top v_1)^4
```

Ba phần hiệu chỉnh: $`\Delta_1`$ là "cú đá hiếm", $`\Delta_2`$ là "đám mây", $`\Delta_3`$ là "ghép" (giải thích ở Insight). $`v_1`$ là hướng co chậm nhất, tức vector riêng ứng với $`h_{\min}`$. Ngoài ra có hai cận kẹp Δ. Đặt

```math
t_i = \frac{\eta\, s_i \lVert z_i\rVert^2}{1-\eta\lambda}
```

thì (kỳ vọng lấy theo w trong đám mây):

```math
\Delta \ge \frac{\eta}{1-\eta\lambda}\;\mathbb{E}_w\,\lambda_{\min}\Big(\frac1n\sum_i s_i\big(1-\tfrac{t_i}{2}\big)\, z_i z_i^\top\Big),
\qquad
\Delta \le \frac1d\;\mathbb{E}_w\,\frac1n\sum_i -\ln\lvert 1-t_i\rvert
```

**Insight.** Ba phần đó là ba lý do khiến SGD không co đúng theo độ cong tại tâm:

- **Cú đá hiếm:** co lúc mạnh lúc yếu thì trung bình của log khác log của trung bình.
- **Đám mây:** w rung quanh tâm, nên độ cong trung bình khác độ cong tại tâm.
- **Ghép:** cùng một mẫu vừa đẩy w vừa xoay hướng u, nên hai thứ dính nhau.

**Nhận xét.** Với a = (1, 0.5), λ = 10⁻³:

| η | Sai số nếu chỉ dùng η(h_min − λ) | Sai số khi đủ công thức | Nhiễu của phép đo |
|---|---|---|---|
| 0.1 | 0.22% | 0.05% | 0.08% |
| 0.4 | 0.80% | 0.15% | 0.16% |
| 1.6 | 2.75% | 0.20% | 0.30% |

- Trên 24 cấu hình của E3.1, 21 cấu hình khớp trong mức nhiễu. Lệch nhiều nhất là 2.1%, ở a = (2, 2) với η = 0.5.
- Cú đá hiếm là phần lớn nhất khi SV nằm xa trục.
- Cận dưới rất sát: 0.82–1.00 lần Δ. Cận trên lỏng: 1.1–5 lần.

<details>
<summary>Phần "đám mây" (Δ₂) và "ghép" (Δ₃) viết đầy đủ</summary>

Mọi thứ tính tại tâm. Ký hiệu:

- $`s_i'`$ và $`s_i''`$ là đạo hàm bậc một, bậc hai của $`s_i`$ theo margin.
- $`b`$ và $`\Sigma`$ là độ dịch trung bình và hiệp phương sai của đám mây.
- $`X`$ là tương quan giữa độ lệch của w và độ lệch của u.
- $`\xi_i`$ là nhiễu gradient tại tâm, $`C`$ là hiệp phương sai của nó.
- $`Q`$ là phép chiếu bỏ hướng $`v_1`$.

$`\displaystyle \Delta_2 = \frac{\eta}{n}\sum_i\Big[s_i'\, z_i^\top b + \tfrac12 s_i''\, z_i^\top\Sigma z_i\Big](z_i^\top v_1)^2`$

$`\displaystyle \Delta_3 = \eta\,\mathrm{tr}(BX)`$

Ba ma trận phụ:

$`\displaystyle B = \frac1n\sum_i s_i'\,(z_i^\top v_1)\, Qz_i z_i^\top`$

$`\displaystyle K = \frac1n\sum_i s_i\,(z_i^\top v_1)\,\xi_i (Qz_i)^\top`$

$`\displaystyle D = \frac1n\sum_i s_i\, Qz_i (Qz_i)^\top - (h_{\min}-\lambda)\,Q`$

Khi đó $`\Sigma`$, $`X`$, $`b`$ là nghiệm của hệ tuyến tính:

$`\displaystyle H\Sigma+\Sigma H = \eta C`$

$`\displaystyle HX + XD = -\Sigma B^\top + \eta K`$

$`\displaystyle Hb = -\frac{1}{2n}\sum_i s_i'\,(z_i^\top\Sigma z_i)\, z_i`$

Trong code: hàm `theory` ở `e3_tools.py`.

</details>

<details>
<summary>Chứng minh hai cận</summary>

**Cận dưới.** Khai triển bình phương độ dài của $`J_i u`$ được

$`\displaystyle \lVert J_i u\rVert^2 = (1-\eta\lambda)^2(1-q_i)`$

$`\displaystyle q_i = \frac{2\eta\, s_i(z_i^\top u)^2}{1-\eta\lambda}\Big(1-\frac{t_i}{2}\Big)`$

Vì $`-\ln(1-q)\ge q`$ nên mỗi bước co thêm ít nhất $`q_i/2`$. Lấy trung bình theo mẫu bốc được thì ra một dạng toàn phương của u, mà dạng toàn phương thì không nhỏ hơn trị riêng nhỏ nhất. Bước này xoá hẳn u khỏi bài toán.

**Cận trên.** Tổng tất cả các tốc độ co tính được chính xác từ định thức của J. Tốc độ nhỏ nhất không vượt quá trung bình, nên Δ không vượt quá phần dư của tổng chia cho d.

Cả hai đúng với mọi số chiều d ≥ 2, miễn là $`\eta\max_i\lVert z_i\rVert^2\le 8(1-\eta\lambda)`$.

</details>

---

## E3.5. Hướng u có thật sự bám vào v₁ không?

![E3.5](figs/E3_5_direction.png)

**Mục tiêu.** Công thức ở E3.4 giả định hướng u luôn quanh quẩn gần v₁, hướng co chậm nhất. Đây là chỗ khó nhất về lý thuyết, nên phải kiểm riêng.

**Công thức (Bổ đề 4, 2D).** Gọi θ là góc giữa u và v₁. Khi η đủ nhỏ:

```math
\mathbb{E}\sin^2\theta = c\,\eta + O(\eta^{3/2}),
\qquad
\Pr\big(\sin^2\theta \ge \tfrac34\big) \le C_p\,\eta^{p}
```

Vế sau đúng với mọi bậc p, tức là u gần như không bao giờ lạc xa v₁. Hằng số c tính được từ dữ liệu.

**Insight.** Hướng v₁ hút u về. Hướng vuông góc v₂ cũng là một điểm cân bằng, nhưng kiểu bút chì dựng trên đầu nhọn: không ai chạm thì đứng, chạm nhẹ là đổ. Nhiễu của SGD chạm liên tục, nên u không đứng ở đó được.

**Nhận xét.**

- Ba bộ dữ liệu đầu: đo được bằng 0.97–1.07 lần dự đoán, với mọi η đã thử.
- a = (2, 2): lệch dưới 9% khi η ≤ 0.1, rồi trượt dần khi η lớn (1.6 lần ở η = 0.4). Vùng đó đã ra ngoài điều kiện của bổ đề.
- Cố tình đặt u vào đúng v₂: thời gian thoát ra khớp dự đoán trong 10%.
- **Mới chứng minh cho 2D.** Với d > 2 còn mở.

---

## Cái nào chứng minh được, cái nào mới đo

| Kết quả | Tình trạng |
|---|---|
| Hai cận của Δ (E3.4) | Chứng minh, mọi d ≥ 2 |
| Công thức Δ (E3.4), hướng u bám v₁ (E3.5) | Chứng minh trong 2D khi η đủ nhỏ. d > 2 còn mở |

Chạy lại: `python run_e3.py E3.4` và `python run_e3.py E3.5`.
