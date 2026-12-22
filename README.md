# Support vector quyết định hình học của SGD tới đâu?

Hai paper cùng nói về SGD:

- **Nacson et al. 2019:** dữ liệu tách được thì SGD tự đi về hướng max-margin. Hướng này do vài support vector (SV) quyết định.
- **Camuto et al. 2021:** SGD với learning rate cố định không đứng yên. Số chiều fractal nhỏ thì cận tổng quát hoá càng tốt.

**Câu hỏi:** SV có quyết định luôn hình dạng đám mây không? Nếu có, dùng được nó để siết cận tổng quát hoá không?

**Trả lời ngắn:** vế đầu là **có**. Vế sau là **chưa**: đưa SV vào thì cận tốt lên tới 6.6 lần, nhưng vẫn vô nghĩa (vài trăm trở lên, trong khi số chiều thật không quá 2).

## Ba điều chính

**1. Nối được hai bài.** Khi λ nhỏ, tâm đám mây SGD của Camuto tiến về nghiệm max-margin của Nacson. SV quyết định cả tốc độ co lẫn hình dạng đám mây ([E2](#e2), [E3](#e3), [E4](#e4)).

**2. Cận của Camuto rộng vì hai chuyện khác nhau.** Cận có dạng ln(số mẫu) / (tốc độ co). Ví dụ với 100 mẫu trong 2D:

| | Cận số chiều | Vì sao |
|---|---|---|
| Camuto | 919 | |
| Sửa "hướng bị lọt" | 359 | Batch nhỏ hơn số chiều (b < d) thì bước nào cũng có một hướng không được co thêm. Camuto chỉ nhìn hướng đó, nên **không thấy dữ liệu** ([E3](#e3)) |
| Số chiều thật | không quá 2 | SGD co quá ít, 100 bản sao của đám mây **chồng lên nhau** mà công thức vẫn đếm đủ 100 ([E3.3](#e33)) |

**3. Vấn đề gốc: R của Camuto không phân biệt được học thật với học vẹt.** Giữ nguyên dữ liệu, chỉ thay nhãn thật bằng nhãn ngẫu nhiên ([E6](#e6)):

| | Nhãn thật | Nhãn ngẫu nhiên |
|---|---|---|
| Gap (lỗi test trừ lỗi train) | 0.4 điểm % | 39.8 điểm % |
| R của Camuto | 918.73 | 918.73 |
| Số support vector (trên 100 mẫu) | 59.5 | 86.5 |

Định lý của Camuto **không sai**. Cái cần xem lại là dùng R làm thước đo tổng quát hoá. Kết luận này mới cho mô hình tuyến tính, chưa nói gì về mạng sâu.

## Các thí nghiệm

| | Hỏi gì | Thấy gì |
|---|---|---|
| [E1](#e1) | (Kiểm chứng Nacson) Không regularize, SGD đi về đâu? | Về max-margin, nhưng rất chậm (kiểu 1/ln t) |
| [E2](#e2) | (Nối 2 bài) Thêm λ nhỏ thì còn max-margin không? | Còn. λ đóng vai 1/t |
| [E3](#e3) | SGD co nhanh cỡ nào, ai quyết định? | SV. Con số của Camuto thì không thấy dữ liệu |
| [E3.1](#e31) | Con số của Camuto lệch bao nhiêu? | Thấp hơn thật 1.6–6.6 lần, cỡ h_min/λ |
| [E3.2](#e32) | Lệch như thế nào? | Luôn cùng một phía, do vài cú co hiếm khi trúng SV |
| [E3.3](#e33) | Sửa xong thì cận có dùng được không? | Chưa. Các bản sao của đám mây chồng lên nhau |
| [E4](#e4) | Đám mây trông thế nào? | Số hướng dày = số SV |
| [E5](#e5) | Đổi η thì R có đoán được gap không? | Không. Đám mây to hay nhỏ, gap vẫn vậy |
| [E6](#e6) | R có phân biệt học thật với học vẹt không? | Không. Margin và số SV thì có |

---

## Setup

Logistic regression tuyến tính, không bias, dữ liệu tách được, chủ yếu 2D.

| Ký hiệu | Là gì |
|---|---|
| $`z_i = y_i x_i`$ | mẫu thứ i, đã nhân nhãn. Phân loại đúng khi $`w^\top z_i > 0`$ |
| $`m_i = w^\top z_i`$ | margin của mẫu i |
| $`\hat w`$ | nghiệm SVM cứng, viết theo đối ngẫu: $`\hat w = \sum_i \alpha_i z_i`$ |
| $`\gamma`$ | margin của SVM |
| $`k`$ | số support vector |
| $`\eta`$ và $`\lambda`$ | learning rate và hệ số regularization |
| $`w^\star_\lambda`$ | nghiệm có regularization. Đây là **tâm** của đám mây SGD |
| đám mây | các vị trí SGD nhảy tới nhảy lui sau khi đã ổn định (phân phối dừng) |
| $`\mathcal R`$ | độ phức tạp của Camuto: ln n / (tốc độ co) |
| b và d | batch size và số chiều |

Mỗi bước, SGD bốc ngẫu nhiên một mẫu i rồi cập nhật:

```math
w \leftarrow (1-\eta\lambda)\, w + \eta\, \sigma(-m_i)\, z_i
```

Main idea: lực kéo của mẫu i là $`\sigma(-m_i) \approx e^{-m_i}`$. Mẫu có margin lớn gần như không kéo được w, nên cuối cùng chỉ còn SV kéo.

---

<a id="e1"></a>

## E1. Không regularize: SGD đi về max-margin

![E1](figs/E1_nacson.png)

**Mục tiêu.** Dựng lại kết quả của Nacson với λ = 0: SGD có về hướng max-margin không, nhanh cỡ nào?

**Công thức.**

```math
w_t = \hat w \ln t + r_t
```

với phần dư $`r_t`$ bị chặn. Suy ra ba thứ để đo: chuẩn tăng như $`\frac{1}{\gamma}\ln t`$, loss giảm như $`1/t`$, hướng lệch giảm như $`1/\ln t`$.

**Insight.** w càng dài thì margin càng lớn, mà margin lớn thì gradient tắt dần. Mẫu xa tắt trước, SV tắt sau cùng, nên về cuối chỉ còn SV ảnh hưởng hướng. Lực của SV cũng yếu dần theo hàm mũ, vì vậy chuẩn chỉ tăng kiểu ln t.

**Nhận xét.**

- Độ dốc của chuẩn theo ln t là 0.92 (lý thuyết: 1). Độ dốc của ln loss là −0.93 (lý thuyết: −1). Chưa khít vì mới chạy 30 000 epoch.
- Loss giảm nhanh nhưng hướng thì rất chậm. Chạy 3 triệu bước (batch 1), hướng vẫn lệch 0.05.
- Trong hình, độ lệch hướng còn tăng lúc đầu. Khi đó mọi mẫu đều kéo, w gần max-margin chỉ là tình cờ do dữ liệu đối xứng. Phải đợi mẫu xa tắt hẳn thì mới thấy quy luật 1/ln t.
- Batch 1, 4, 16 với η tỉ lệ với batch cho ba đường trùng nhau theo epoch.

---

<a id="e2"></a>

## E2. Nối hai paper: cho λ → 0

![E2](figs/E2_bridge.png)

**Mục tiêu.** Ở E1, w chạy ra vô cùng nên không có đám mây fractal nào để đo. Cách nối là thêm λ nhỏ. Cần kiểm tra: khi λ → 0, nghiệm có quay lại max-margin không?

**Công thức.** Đặt hai nghiệm cạnh nhau:

```math
w^\star_\lambda = \frac{1}{n\lambda}\sum_i \sigma(-m_i)\, z_i
\qquad\qquad
\hat w = \sum_i \alpha_i\, z_i
```

Từ đó tính được độ dài của nghiệm, viết qua $`\rho = \gamma \lVert w^\star_\lambda \rVert`$:

```math
\rho + \ln\rho = \ln\frac{k_{\mathrm{eff}}\, \gamma^2}{n\lambda}
```

với $`k_{\mathrm{eff}}`$ là số SV hiệu dụng: bằng k nếu các SV góp đều nhau, nhỏ hơn k nếu không đều.

**Insight.** Hai nghiệm có cùng dạng: mỗi mẫu một trọng số. Khi λ → 0, trọng số gradient $`\sigma(-m_i)`$ biến thành đúng trọng số $`\alpha_i`$ của SVM (sau khi chuẩn hoá). Độ dài nghiệm cỡ $`\ln(1/\lambda)`$, trong khi ở E1 là $`\ln t`$, nên **λ nhỏ tương đương chạy lâu**.

**Nhận xét.**

| λ | 10⁻³ | 10⁻⁴ | 10⁻⁶ | 10⁻⁸ |
|---|---|---|---|---|
| ρ thật | 2.96 | 4.19 | 7.81 | 11.98 |
| ρ theo công thức | 2.17 | 3.88 | 7.79 | 11.97 |
| Trọng số gradient còn cách α (0 là trùng, 1 là khác hẳn) | 0.48 | 0.18 | 0.035 | 0.022 |

- Công thức tốt từ khoảng λ = 10⁻⁴ trở xuống. Với λ lớn thì mẫu xa vẫn còn kéo nên lệch.
- Tâm đám mây SGD trùng với nghiệm: ở λ = 10⁻⁴, cả hai cùng lệch 3.13° so với max-margin.
- Hướng về max-margin rất chậm: λ = 10⁻⁸ vẫn còn lệch 1.9°. Độ rộng đám mây thì co nhanh hơn nhiều.

<details>
<summary>Công thức ρ ở đâu ra?</summary>

Khi λ nhỏ, coi như $`w^\star_\lambda \approx \rho\, \hat w`$ và chỉ SV còn trọng số. So hệ số của từng SV ở hai công thức trên:

$`\displaystyle \frac{1}{n\lambda}\, e^{-m_i} = \rho\, \alpha_i \quad\Longrightarrow\quad m_i = \ln\frac{1}{n\lambda\,\rho\,\alpha_i}`$

Lấy trung bình các $`m_i`$ với trọng số $`p_i = \gamma^2\alpha_i`$ (tổng bằng 1). Vế trái ra đúng ρ, vế phải ra công thức trên, với $`\ln k_{\mathrm{eff}} = -\sum_i p_i\ln p_i`$.

</details>

---

<a id="e3"></a>

## E3. SGD co nhanh cỡ nào?

![E3](figs/E3_hessian_lyapunov.png)

**Mục tiêu.** Thả hai bản SGD ở hai điểm gần nhau, cho bốc cùng một dãy mẫu. Chúng sẽ hút lại gần nhau. Camuto dùng tốc độ hút này để chặn số chiều đám mây, nên cần biết nó phụ thuộc gì.

**Công thức.** Mỗi bước nhân khoảng cách giữa hai bản với ma trận

```math
J_i = (1-\eta\lambda)\, I - \eta\, s_i\, z_i z_i^\top,
\qquad s_i = \sigma(m_i)\,\sigma(-m_i)
```

Có hai cách đo tốc độ co. Camuto đo **từng bước**:

```math
\chi_C = -\mathbb{E}\ln\lVert J_i\rVert = -\ln(1-\eta\lambda)
```

Số mũ Lyapunov đo **cả chặng đường**:

```math
\chi_j = -\lim_{T\to\infty}\frac1T\ln\lVert J_T\cdots J_2 J_1\, u_j\rVert \approx \eta\, h_j
```

$`u_j`$ là hướng thứ j, $`h_j`$ là các trị riêng của Hessian H tại tâm. Gần max-margin, H viết được bằng SV:

```math
H \approx \lambda\Big(I + \rho \sum_{i} \alpha_i\, z_i z_i^\top\Big)
```

**Insight.** Hình dung khoảng cách giữa hai bản SGD là một cục đất nặn, mỗi mẫu là một cú ép.

- **Camuto nhìn từng cú ép** và hỏi: "hướng nào ít bị ép nhất?". Ở đây batch 1, mỗi cú chỉ ép theo một hướng $`z_i`$, nên luôn có một hướng bị lọt, chỉ co phần của λ. Câu trả lời luôn là 1 − ηλ, dữ liệu nào cũng vậy.
- **Số mũ Lyapunov nhìn cả chặng đường.** Hướng bị lọt thay đổi theo từng bước: cú này bỏ sót thì cú khác ép. Nhờ vậy nó thấy được dữ liệu.

**Chỉ đúng khi b < d.** Batch lớn thì một bước có thể ép đủ mọi hướng, và con số của Camuto bắt đầu thấy dữ liệu. Đo với d = 2, a = (2, 2), λ = 10⁻², η = 0.5:

| Batch b | Con số của Camuto | Số mũ thật |
|---|---|---|
| 1 (nhỏ hơn d) | 0.0050, đúng bằng −ln(1 − ηλ) | 0.0129 |
| 2 | 0.0066 | 0.0125 |
| 16 | 0.0106 | 0.0122 |
| 100 | 0.0119 | 0.0122 |

**Nhận xét.**

- Công thức Hessian gần như chính xác khi λ nhỏ. Ở λ = 10⁻⁸ với 2 SV: hai trị riêng chia λ là 12.97 và 25.16, dự đoán 12.97 và 24.94.
- Hướng nào không có SV thì chỉ còn λ: với k = 1, trị riêng nhỏ nhất chia λ là 1.0005.
- Cả 15 lần chạy, con số của Camuto đúng bằng −ln(1 − ηλ), không đổi theo dữ liệu. Số mũ thật lớn hơn 1.7–6.9 lần.
- Ở lần đo này, χ₁ cao hơn dự đoán 3–16%, chủ yếu **vì chạy còn ngắn**: hướng xuất phát ngẫu nhiên góp thêm cỡ ln 2 / T. E3.1 đo lại lâu hơn thì khớp.

---

<a id="e31"></a>

### E3.1. Con số của Camuto lệch bao nhiêu?

![E3.1](figs/E3_1_delta.png)

**Mục tiêu.** Đo chính xác độ lệch giữa số mũ thật và con số trong paper. Chạy 24 cấu hình: 4 bộ dữ liệu, 3 giá trị λ, 2 giá trị η.

**Công thức.**

```math
\Delta = \chi_1 - \chi_C \approx \eta\,(h_{\min} - \lambda)
\qquad\Longleftrightarrow\qquad
\frac{\chi_1}{\chi_C} \approx \frac{h_{\min}}{\lambda}
```

$`\chi_1`$ là tốc độ co của hướng chậm nhất, $`h_{\min}`$ là trị riêng nhỏ nhất của Hessian tại tâm.

**Insight.** Camuto chỉ tính phần co do regularization (λ). SGD thật co theo độ cong thật của loss (h_min). Phần dư là công của dữ liệu.

**Nhận xét.** Tỉ số χ₁ / χ_C đo được với η = 0.5. Trong ngoặc là phần Δ do SV góp:

| Dữ liệu | λ = 10⁻² | λ = 10⁻³ | λ = 10⁻⁴ |
|---|---|---|---|
| k = 1 | 1.61 (0%) | 1.80 (0%) | 1.72 (0%) |
| k = 2, a = (0.5, 0.5) | 1.63 (8%) | 1.88 (27%) | 2.13 (66%) |
| k = 2, a = (1, 0.5) | 1.71 (18%) | 2.22 (47%) | 3.04 (79%) |
| k = 2, a = (2, 2) | 2.56 (60%) | 5.78 (84%) | 6.60 (55%) |

*a là khoảng cách ngang từ hai SV tới trục max-margin.*

- Công thức sai dưới 2% khi η = 0.1 và dưới 10% khi η = 0.5. Bản chính xác hơn để riêng ở [E3_phan_them.md](E3_phan_them.md).
- **SV phủ hết các hướng (k = 2 trong 2D):** λ càng nhỏ, Camuto càng lệch.
- **SV không phủ hết (k = 1):** hướng co chậm nhất vuông góc với SV, nên SV không giúp gì. Khi λ → 0, Camuto trở lại đúng cho hướng này.

<details>
<summary>Vì sao chuẩn của J luôn là 1 − ηλ, và vì sao Δ không bao giờ âm?</summary>

Xét mô hình tuyến tính, batch 1. $`J_i`$ đối xứng và chỉ có hai loại trị riêng:

- $`1-\eta\lambda`$ trên mọi hướng vuông góc với $`z_i`$. Khi d ≥ 2 thì luôn có hướng như vậy (tổng quát: khi b < d).
- $`1-\eta\lambda-\eta s_i\lVert z_i\rVert^2`$ theo hướng $`z_i`$.

Vì $`s_i \le 1/4`$, chỉ cần $`\eta \max_i\lVert z_i\rVert^2 \le 8(1-\eta\lambda)`$ là trị riêng thứ hai không vượt trị riêng thứ nhất về độ lớn. Vậy chuẩn bằng $`1-\eta\lambda`$.

Chuẩn của một tích không vượt quá tích các chuẩn. Nên sau T bước, khoảng cách bị nhân với nhiều nhất $`(1-\eta\lambda)^T`$, trên **mọi** quỹ đạo. Tức là SGD luôn co ít nhất bằng con số của Camuto.

</details>

---

<a id="e32"></a>

### E3.2. Độ lệch nhìn theo xác suất

![E3.2](figs/E3_2_probability.png)

**Mục tiêu.** Δ là giới hạn khi chạy vô hạn bước. Nếu chỉ chạy T bước thì đo được bao nhiêu, dao động cỡ nào, và dao động đó từ đâu ra? Chạy 512 chuỗi song song để xem cả phân phối.

**Công thức.** Gọi u là hướng nối hai bản SGD. Mỗi bước, SGD co thêm so với Camuto một lượng $`Y_t`$. Độ lệch đo được là trung bình của chúng:

```math
D_T = \frac1T\sum_{t=1}^{T} Y_t,
\qquad Y_t = \ln(1-\eta\lambda) - \ln\lVert J_t\, u_t\rVert \ge 0
```

Khi T lớn, nó dao động quanh Δ theo phân phối chuẩn:

```math
\sqrt{T}\,(D_T-\Delta) \to \mathcal N(0,\sigma^2)
```

**Insight.** Phần lớn bước bốc trúng mẫu xa và gần như không co thêm gì. Thỉnh thoảng trúng SV thì co một phát rất mạnh. **Δ là trung bình của những cú hiếm đó.** Giống mua vé số: đa số lần gần như không được gì, vài lần trúng lớn.

**Nhận xét.** Với a = (1, 0.5), λ = 10⁻³, η = 0.5:

| Số bước T | Trung bình của D_T / Δ | 90% số chuỗi nằm trong |
|---|---|---|
| 100 | 1.00 | 0.51 – 1.68 |
| 1 000 | 1.00 | 0.86 – 1.15 |
| 10 000 | 1.00 | 0.96 – 1.03 |
| 100 000 | 1.00 | 0.99 – 1.01 |

- **Dấu là chắc chắn:** mọi chuỗi, mọi T đều dương. Không phải chỉ dương khi lấy trung bình.
- **Độ rộng giảm như 1/√T.** Muốn đo Δ với sai số ±10% cần cỡ 2 000 bước, bằng một chu kỳ 1/(ηλ).
- **Cú hiếm:** ở λ = 10⁻⁴, trúng hai SV thì co thêm gấp 56 và 23 lần mức trung bình. Chỉ 2 trong 100 mẫu mà gánh 79% của Δ.
- Phân phối chuẩn ở đây mới là đo được. Muốn chứng minh cần giả thiết chuỗi trộn đủ nhanh.

---

<a id="e33"></a>

### E3.3. Sửa xong thì cận có dùng được không?

![E3.3](figs/E3_3_bound.png)

**Mục tiêu.** Đặt số mũ thật vào chỗ con số của Camuto trong cận số chiều, xem được gì.

**Công thức.** Với batch 1, cận của Camuto và bản đã thay số mũ thật là

```math
\frac{\ln n}{\chi_C} \approx \frac{\ln n}{\eta\lambda}
\qquad\longrightarrow\qquad
\frac{\ln n}{\chi_1}
```

Được phép thay vì gộp T bước SGD thành một bước lớn thì đám mây vẫn vậy. Áp dụng định lý của Camuto cho bước lớn đó, rồi cho T tăng dần, thì mẫu số thành χ₁.

**Insight: tử số ln n đếm "100 bản sao".**

1. Cho 10 000 bản SGD chạy cùng lúc, mỗi bản là một chấm, cả đám chấm là đám mây.
2. Đi thêm một bước, các chấm chia thành 100 nhóm theo mẫu vừa bốc. Nhóm nào cũng là một phần ngẫu nhiên của đám mây, nên trông giống cả đám mây.
3. Cả nhóm cùng bị một mẫu kéo: co lại một chút, dời đi một chút. Vậy mỗi nhóm là **một bản thu nhỏ của đám mây**, và 100 bản ghép lại ra chính đám mây đó.

![Bản sao](figs/E3_3_copies.png)

Công thức chỉ biết có bao nhiêu bản và mỗi bản nhỏ cỡ nào. Nó **không biết các bản có đè lên nhau hay không**. Ví dụ đám mây là đoạn [0, 1], có 2 mẫu:

| Mỗi bản còn | Hai bản sao | Công thức | Tối đa |
|---|---|---|---|
| 1/3 | [0, 0.33] và [0.67, 1], rời nhau | ln 2 / ln 3 = 0.63 | 1 |
| 90% | [0, 0.9] và [0.1, 1], chồng 80% | ln 2 / ln(1/0.9) = 6.6 | 1 |

SGD giống dòng dưới nhưng nặng hơn: 100 bản, mỗi bản còn khoảng 96% diện tích.

**Vậy lý thuyết sai ở đâu?** Không sai. Nó là dấu "≤", và chỉ thành dấu "=" khi có đủ hai điều kiện mà SGD đều trượt:

| Điều kiện để cận sát | SGD | Cận phình thêm |
|---|---|---|
| Co đều mọi hướng | Chỉ co thêm theo hướng $`z_i`$ | 2.6 lần (359 → 919) |
| Các bản sao tách rời nhau | Chồng gần hết lên nhau | khoảng 180 lần (2 → 359) |

E3 chỉ sửa được dòng đầu, nên không cứu được cận.

**Nhận xét.** Trường hợp có lợi nhất, a = (2, 2), η = 0.5:

| λ | Cận của Camuto | Cận với số mũ thật | Số chiều tối đa |
|---|---|---|---|
| 10⁻² | 919 | 359 | 2 |
| 10⁻³ | 9 208 | 1 593 | 2 |
| 10⁻⁴ | 92 101 | 13 955 | 2 |

- Tốt lên 2.6–6.6 lần, nhưng **vẫn vô nghĩa**. Muốn cận xuống dưới 2 thì χ₁ phải trên ln(100)/2 = 2.3, trong khi lớn nhất ở đây mới là 0.013.
- Nhiều chiều mà ít SV (d = 20 hoặc 50, k = 5) thì gần như không được lợi gì: tỉ số chỉ 1.02–1.05.
- **Hai paper kéo λ về hai phía.** Max-margin cần λ → 0, nhưng khi đó cận nổ tung. Mệnh đề 3 của Camuto cho logistic còn đòi $`\lambda > \frac14\max_i\lVert z_i\rVert^2`$, tức khoảng 2.7 với dữ liệu ở đây.

**Tăng số chiều thì sao?** Cận không nhỏ đi, vì công thức không có d. Cái tăng lên là số chiều thật (dữ liệu hai cụm Gauss, η = 0.5, λ = 10⁻²):

| n | d | Camuto | Đã sửa | Số chiều dự đoán (Kaplan–Yorke) |
|---|---|---|---|---|
| 100 | 2 | 919 | 494 | 2 |
| 100 | 50 | 919 | 897 | 50 |
| 100 | 1 000 | 919 | 718 | 100 |
| 2 000 | 2 000 | 1 516 | 1 516 | 1 484 |

- Càng nhiều chiều, các bản sao càng có chỗ để lệch nhau, nên đếm đủ n bản trở nên hợp lý.
- Phải tăng **cả số mẫu**. Chỉ có 100 mẫu thì đám mây dày theo tối đa 100 hướng, d = 1 000 cũng vậy.
- Dòng cuối: cận đã sát số chiều dự đoán, chỉ lệch 2%. Nhưng sát số chiều chưa có nghĩa là đoán được gap, xem [E6](#e6).

---

<a id="e4"></a>

## E4. Đám mây dày theo hướng của SV

![E4](figs/E4_cloud_geometry.png)

**Mục tiêu.** Nhìn thẳng vào đám mây: SV có quyết định hình dạng và số chiều của nó không?

**Công thức.** Gần tâm, hiệp phương sai Σ của đám mây thoả

```math
\Sigma = A\,\Sigma A^\top + \eta^2 C, \qquad A = I-\eta H
```

C là hiệp phương sai của nhiễu gradient. Đọc gọn theo từng hướng: **độ rộng² ≈ η × nhiễu / (2 × độ cong)**.

**Insight.** Muốn đám mây dày theo hướng nào thì phải có mẫu đẩy nó theo hướng đó. Chỉ SV còn đẩy, nên đám mây chỉ dày trong không gian do SV sinh ra.

**Nhận xét.**

- **2D:** k = 2 cho đám mây gần tròn (độ lệch chuẩn 0.061 × 0.055). k = 1 cho một sợi mảnh (0.070 × 0.00066), dẹt khoảng 100 lần.
- **d = 10:** phương sai rơi mạnh ngay sau đúng k hướng. Với k = 3: từ 0.39 xuống 0.013. Với k = 5: từ 0.78 xuống 0.011. Với k = 1 thì rơi ít hơn (1 xuống 0.10), vì λ = 10⁻³ chưa đủ nhỏ.
- **λ → 0, k = 1:** phần đám mây lọt ra ngoài hướng SV giảm từ 53% (λ = 10⁻²) xuống 1.9% (λ = 10⁻⁴). Mẫu khác càng xa SV về margin thì giảm càng nhanh.
- **Cẩn thận chữ "số chiều".** Với k = 1, nhìn thô thì đám mây là đường thẳng (độ dốc đếm ô 0.7–1.0), nhìn thật gần lại thấy bề dày (1.5–1.7). "Số chiều = số SV" chỉ đúng khi nhìn ở thang thô.

---

<a id="e5"></a>

## E5. Đổi η: đám mây to nhỏ, gap vẫn vậy

![E5](figs/E5_generalization.png)

**Mục tiêu.** Kiểm tra câu quan trọng nhất: độ phức tạp của Camuto có đoán được gap (lỗi test trừ lỗi train) không? Dùng 40 tập train ngẫu nhiên, quét η và λ.

**Công thức.** Tách làm hai: **gap của SGD = gap của tâm + phần do đám mây.** Rồi so với hai thước đo, một của Camuto (trái) và một của SVM cổ điển, leave-one-out (phải):

```math
\mathcal R = \frac{\ln n}{-\ln(1-\eta\lambda)}
\qquad\qquad
\frac{k}{n}
```

**Insight.** Đổi η chỉ làm đám mây to nhỏ, không dời tâm. Đám mây rung thì lỗi train và lỗi test cùng tăng gần như nhau, trừ đi là gần hết.

**Nhận xét.**

- Với n = 20, λ = 10⁻³: cho η tăng 16 lần, $`\mathcal R`$ tụt từ 59 913 xuống 3 743, còn gap đứng yên (2.12 → 2.13 điểm %).
- Phần do đám mây không quá 0.25 điểm % ở mọi cấu hình.
- Giữ nguyên dữ liệu, chỉ đổi η: $`\mathcal R`$ không xếp hạng được gap (Kendall −0.07 với n = 20, 0.03 với n = 80). Với lỗi test nó còn xếp **ngược** (−0.35 và −0.54).
- Cận k/n thì có nghĩa: 9.75%, so với lỗi test thật 1.99% của SVM (n = 20). Cận margin cổ điển ra 53.7, vô nghĩa, vì phân phối này có margin rất nhỏ.
- **Đổi cả λ thì R và gap lại đi cùng nhau** (Spearman 0.78, so với −0.06 khi chỉ đổi η). Nhưng đó là do λ: λ lớn làm R nhỏ, đồng thời làm mô hình học kém đi nên gap cũng nhỏ. Lỗi test thì cao hơn (2.2% lên 4.7%).
- "Gap nằm ở tâm" chỉ đúng khi nhiễu SGD nhỏ. Thử nhiễu lớn (d = 200, η = 1, λ = 0.1, nhãn ngẫu nhiên): gap của tâm là 43.3, của SGD chỉ 9.4.
- Đây là bài toán tuyến tính 2D. Paper gốc báo có tương quan trên VGG, nên kết quả này chưa nói gì về mạng sâu.

---

<a id="e6"></a>

## E6. R có phân biệt được học thật với học vẹt không?

![E6](figs/E6_labels.png)

**Mục tiêu.** Học thật là tìm ra quy luật. Học vẹt là nhớ đáp án. Giữ nguyên dữ liệu, chỉ thay nhãn thật bằng nhãn tung đồng xu: không còn quy luật nào để học, mô hình chỉ còn cách học vẹt. Một thước đo tổng quát hoá tốt phải thấy được sự khác nhau này.

**Công thức.** Với n = 100, η = 0.5, λ = 10⁻²:

```math
\mathcal R = \frac{\ln n}{-\ln(1-\eta\lambda)} = \frac{\ln 100}{-\ln(1-0.5\times 0.01)} = 918.73
```

**Insight.** Trong công thức chỉ có số mẫu, learning rate và λ, **không có chỗ nào cho nhãn**. Đổi nhãn có thể làm cú ép mạnh hay nhẹ đi, nhưng không xoá được hướng bị lọt, mà Camuto chỉ nhìn đúng hướng đó. Giống như chấm học sinh bằng số buổi học mà không xem bài làm.

**Nhận xét.** Logistic, d = 200, trung bình 20 lần chạy:

| Phần nhãn ngẫu nhiên | R | Lỗi train | Lỗi test | Gap | Margin | Số SV |
|---|---|---|---|---|---|---|
| 0% | 918.73 | 0.0% | 0.4% | 0.4 | 0.374 | 59.5 |
| 10% | 918.73 | 2.7% | 6.2% | 3.6 | 0.268 | 65.0 |
| 50% | 918.73 | 7.9% | 32.7% | 24.8 | 0.165 | 80.0 |
| 100% | 918.73 | 9.9% | 49.8% | 39.8 | 0.146 | 86.5 |

- **Margin và số SV thì thấy được:** càng học vẹt, margin càng hẹp và càng cần nhiều SV.
- **Least squares cũng vậy:** gap từ 0.5 lên 40.1, R không đổi. Ở đây J không chứa nhãn, nên mọi số mũ Lyapunov cũng không đổi.
- **Không phải do cận lỏng.** Ở n = d = 2 000, chỗ cận đã sát, số chiều dự đoán gần như đứng yên (1 484 → 1 480) trong khi gap của tâm nhảy từ 0.1 lên 35.8. Tức là bản thân số chiều không nói gì về nhãn.

---

## Chốt lại

1. **SV quyết định gần hết hình học của SGD gần max-margin:** hướng (E1, E2), tốc độ co (E3), hình dạng đám mây (E4). Đây là chỗ nối hai bài.
2. **Con số của Camuto không thấy điều đó khi b < d,** vì nó chỉ nhìn từng bước. Độ lệch tính được bằng công thức: khoảng η(h_min − λ).
3. **Sửa chỗ này không cứu được cận ở 2D,** vì các bản sao của đám mây chồng lên nhau. Tăng cả n và d thì cận sát số chiều.
4. **Nhưng sát số chiều vẫn không đoán được gap.** Ở mô hình tuyến tính, số chiều không phân biệt được học thật với học vẹt, còn margin và số SV thì có.

| | Tuyến tính, ít chiều hoặc ít mẫu | Tuyến tính, nhiều chiều và nhiều mẫu |
|---|---|---|
| Cận áp dụng được không? | Được | Được |
| Có sát số chiều thật không? | Không | Khá sát |
| Có đoán được gap không? | Không | Không |

**Cái nào chứng minh được, cái nào mới đo:**

| Kết quả | Tình trạng |
|---|---|
| Con số của Camuto = −ln(1 − ηλ) (E3), nên R không đổi theo nhãn (E6) | Chứng minh cho mô hình tuyến tính, b < d, η không quá lớn |
| Δ ≥ 0 (E3.1) | Chứng minh |
| Δ ≈ η(h_min − λ) (E3.1) | Chứng minh trong 2D khi η đủ nhỏ ([phần thêm](E3_phan_them.md)). d > 2 mới đo |
| Δ đo trong T bước có phân phối chuẩn (E3.2) | Cần giả thiết trộn, chưa chứng minh |
| Công thức ρ (E2), Hessian theo SV (E3) | Suy luận khi λ → 0, đã đo khớp |
| Số chiều thật ở E3.3 và E6 | Dự đoán bằng công thức Kaplan–Yorke, chưa đo trực tiếp |
| Đổi η không đổi gap (E5) | Chỉ đo |

**Đáng làm tiếp:**

- Vẫn giữ hình học làm trọng tâm nhưng đổi thước đo: thay số chiều bằng số hướng mà đám mây thật sự dày (E4: bằng số SV), kết hợp với margin. Đây mới là ý tưởng, chưa kiểm kỹ.
- Viết E6 thành định lý, và thử nhãn ngẫu nhiên trên mạng nơ-ron.
- Sửa tử số ln n để tính cả chuyện chồng nhau thì cận sát số chiều hơn, nhưng theo E6 thì vẫn chưa giúp đoán gap.

---

## Cách chạy

```
python run_mechanism.py all          # E1–E4, khoảng 5 phút
python run_e3.py all                 # E3.1–E3.3 và phần thêm
python run_generalization.py E5      # E5, khoảng 5 phút
python run_e6.py all                 # E6, bảng batch ở E3, bảng tăng chiều ở E3.3, dưới 1 phút
```

- Chạy lẻ được: `python run_mechanism.py E2`, `python run_e3.py E3.1`. Chỉ vẽ lại hình: `python run_e3.py figs`, `python run_generalization.py E5a`.
- Cần `numpy`, `scipy`, `matplotlib`. Số liệu ra `out/`, hình ra `figs/`.
- `run_e3.py` có gcc thì chạy khoảng 2 phút. Không có gcc thì tự chuyển sang numpy, khoảng 15–20 phút.
- Windows: gõ `$env:PYTHONIOENCODING="utf-8"` trong PowerShell trước khi chạy, để in được tiếng Việt.
- `out/E6.json` và `out/E6.log` là của một thí nghiệm cũ đã bỏ. E6 hiện tại ghi ra `out/E6_*`.

## Tài liệu

- Nacson, Srebro, Soudry. *Stochastic Gradient Descent on Separable Data: Exact Convergence with a Fixed Learning Rate.* AISTATS 2019.
- Camuto, Deligiannidis, Erdogdu, Gürbüzbalaban, Şimşekli, Zhu. *Fractal Structure and Generalization Properties of Stochastic Optimization Algorithms.* NeurIPS 2021.
- Soudry, Hoffer, Nacson, Gunasekar, Srebro. *The Implicit Bias of Gradient Descent on Separable Data.* JMLR 2018.
- Tan et al. *On the Limitations of Fractal Dimension as a Measure of Generalization.* NeurIPS 2024 (cũng nghi tương quan giữa số chiều fractal và gap là do learning rate, nhưng với loại số chiều khác).
- Vapnik. *Statistical Learning Theory.* Wiley 1998 (cận leave-one-out).
