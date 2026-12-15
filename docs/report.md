# Báo cáo Đồ án Môn học IT3190: Phát hiện bất thường trên dữ liệu cảm biến máy nén khí MetroPT-3

> **Phiên bản trình bày chuẩn HUST (PDF & nguồn LaTeX):** [report.pdf](report.pdf) · [report.tex](report.tex) · Logo: [Logo_HUST.png](reference/Logo_HUST.png)
>
> **Học phần:** IT3190 — Nhập môn Học máy và Khai phá dữ liệu (Đại học Bách khoa Hà Nội, Trường CNTT&TT)
> **Giảng viên hướng dẫn:** Thân Quang Khoát
> **Sinh viên thực hiện:** Nguyễn Trí Hiếu (`202416203`) · Nguyễn Thế Khải (`202400050`) · Phạm Gia Linh (`202416262`) · Nguyễn Đăng Long (`202400057`)

---

## 1. Tóm tắt (Abstract)

Báo cáo trình bày cơ sở toán học, thiết kế hệ thống và đánh giá thực nghiệm so sánh bốn thuật toán phát hiện bất thường không giám sát (*unsupervised anomaly detection*) trên dữ liệu chuỗi thời gian đa biến từ hệ thống máy nén khí tàu điện ngầm **MetroPT-3** (UCI Machine Learning Repository, `1.516.948` bản ghi, thu thập từ tháng 02 đến tháng 09/2020): **MAD** (*Median Absolute Deviation*), **Isolation Forest**, **ECOD** (*Empirical Cumulative Distribution-based Outlier Detection*) cố định tham chiếu và **Autoencoder**.

Toàn bộ hệ thống được chuẩn hóa theo một hợp đồng dữ liệu và giao thức đánh giá chặt chẽ:

1. **Xây dựng đặc trưng và làm sạch chống rò rỉ:** Trích xuất $35$ đặc trưng thống kê ($5$ thống kê $\times$ $7$ cảm biến analog) trên cửa sổ lùi $5$ phút, bước trượt $1$ phút; loại bỏ các cửa sổ thiếu mẫu ($<15$ mẫu), có khoảng ngắt $>120\,\text{s}$ và các đoạn cảm biến bị đứng (*flatline*) liên tiếp $\ge 30$ phút trên cả $7$ cảm biến.
2. **Giao thức 2-fold Expanding Window:** Chia theo trục thời gian để bảo đảm mỗi fold có $14$ ngày `calibration` sạch và đúng $2$ sự cố rò khí có nhãn: **Fold 1** chọn và khóa cấu hình trên `validation` (`E01`, `E02`; `48.487` phút hợp lệ); **Fold 2** đánh giá khóa trên `test` (`E03`, `E04`; `67.912` phút hợp lệ); kèm tập kiểm chứng ổn định dài hạn **tháng 8** (`fold2_aug_stability`, `36.450` phút hợp lệ $\approx 25{,}31$ ngày sạch không có sự cố).
3. **Cơ chế cảnh báo nhân quả `m/k` và khóa cấu hình:** Trên lưới $12$ cấu hình ($q \in \{0{,}90;\, 0{,}95;\, 0{,}975;\, 0{,}99\} \times m/k \in \{1/1,\, 3/5,\, 5/10\}$), quy tắc chung tối đa hóa $F_1$ trung bình đồng thời phát hiện đủ $2/2$ sự cố trên Fold 1 là **$q = 0{,}90$, persistence `5/10`** ($F_1$ trung bình `0,5269`).

**Kết quả chính trên tập kiểm thử khóa Fold 2 (`E03`, `E04`) và tháng 8 sạch:**

- **Isolation Forest (seed 42)** đạt hiệu năng tổng thể cao nhất: $\text{AP} = 0{,}7560$, $\text{Precision} = 0{,}9164$, $\text{Recall} = 0{,}7913$, $F_1 = 0{,}8493$, tỷ lệ báo giả thấp nhất (`0,57` đợt/ngày hợp lệ trên Fold 2 và `0,28` đợt/ngày trên tháng 8), phát hiện `2/2` sự cố (trễ `0` phút ở `E03`, `146` phút ở `E04`).
- **ECOD cố định tham chiếu** đạt hiệu năng sát sau ($\text{AP} = 0{,}7055$, $F_1 = 0{,}7925$, `0,64` đợt/ngày trên Fold 2 và `0,32` đợt/ngày trên tháng 8), phát hiện `2/2` sự cố với độ trễ cân bằng nhất (`44` phút ở `E03`, `6` phút ở `E04`), hoàn toàn tất định và không cần chuẩn hóa đầu vào.
- **Autoencoder (seed 42)** phát hiện tức thời `2/2` sự cố (trễ `0` phút ở cả `E03` và `E04`) nhưng chịu ảnh hưởng lớn bởi dịch chuyển phân phối mùa vụ ($F_1 = 0{,}4733$, `5,32` FA/ngày trên Fold 2; `2,41` FA/ngày trên tháng 8).
- **MAD** làm đường cơ sở đơn biến có khả năng giải thích trực quan, đạt $F_1 = 0{,}6529$ (`5,13` FA/ngày) nhưng bỏ sót sự cố rò khí chậm `E04` (`1/2` sự cố).

---

## 2. Đặt bài toán và Phân tích khám phá dữ liệu (EDA)

### 2.1. Tổng quan dữ liệu MetroPT-3 và 7 cảm biến analog

- **Nguồn:** [MetroPT-3 trên UCI](https://archive.ics.uci.edu/dataset/791/metropt3%2Bdataset) (dataset 791), `metropt+3+dataset.zip` (`218.381.995` byte, SHA256 `aab991a9...8e1721a`), `MetroPT3(AirCompressor).csv` (`1.516.948` bản ghi, lấy mẫu khoảng $10\,\text{s}$, từ `2020-02-01 00:00:00` đến `2020-09-01 03:59:50`).
- **7 cảm biến analog sử dụng:**

| STT | Kênh cảm biến | Ý nghĩa vật lý trong cụm máy nén khí | Vai trò trong chẩn đoán rò khí |
|---:|---|---|---|
| 1 | `TP2` | Áp suất đầu nén (bar) | Tăng bất thường và kéo dài khi máy phải nén bù liên tục |
| 2 | `TP3` | Áp suất bảng khí nén (bar) | Giảm dần dưới ngưỡng hoạt động khi rò khí nặng |
| 3 | `H1` | Áp suất sau bộ lọc tách dầu (bar) | Tụt đột ngột về $\approx 0$ khi van xả/rò khí mở |
| 4 | `DV_pressure` | Sụt áp trên tháp sấy khí (bar) | Biến động mạnh ở các chu kỳ nạp/xả bất thường |
| 5 | `Reservoirs` | Áp suất bình chứa khí nén (bar) | Bám sát `TP3`, phản ánh suy giảm áp suất tích trữ |
| 6 | `Oil_temperature` | Nhiệt độ dầu máy nén ($^\circ\text{C}$) | Tăng mạnh ($+15\text{--}25^\circ\text{C}$) khi máy nén chạy quá tải |
| 7 | `Motor_current` | Dòng điện động cơ máy nén (A) | Dâng từ trạng thái nghỉ ($\approx 0\,\text{A}$) lên mức kéo tải ($\approx 5\text{--}6\,\text{A}$) |

Các kênh tín hiệu số (*digital*: `COMP`, `DV_eletric`, `Towers`, `MPG`, `LPS`, `Pressure_switch`, `Oil_level`, `Caudal_impulses`) không được đưa vào đặc trưng mô hình để bảo đảm đánh giá công bằng năng lực phát hiện từ tín hiệu cảm biến vật lý liên tục và tránh rò rỉ cờ báo động nội bộ (`LPS`).

### 2.2. Danh sách 4 sự cố rò khí có nhãn

| Mã | Thời điểm bắt đầu | Thời điểm kết thúc | Thời lượng | Mức độ & phân bổ fold |
|---|---|---|---:|---|
| `E01` | `2020-04-18 00:00` | `2020-04-18 23:59` | 24,0 giờ | Rò khí nặng · **Fold 1 (`validation`)** |
| `E02` | `2020-05-29 23:30` | `2020-05-30 06:00` | 6,5 giờ | Rò khí nặng · **Fold 1 (`validation`)** |
| `E03` | `2020-06-05 10:00` | `2020-06-07 14:30` | 52,5 giờ | Rò khí nặng · **Fold 2 (`test`)** |
| `E04` | `2020-07-15 14:30` | `2020-07-15 19:00` | 4,5 giờ | Rò khí vừa · **Fold 2 (`test`)** |

### 2.3. Kiểm toán dữ liệu (Data Audit) và EDA

Xem chi tiết trong [data-audit.md](data-audit.md) và [visualization.md](visualization.md):

- **Không có `NaN` hay timestamp trùng**, nhưng có **51 khoảng ngắt** $>120\,\text{s}$ (tổng thời gian mất dữ liệu khoảng $31{,}7$ ngày; lớn nhất là $226{,}6$ giờ giữa tháng 3) và **57 đoạn flatline** (cả $7$ cảm biến đứng im liên tiếp $\ge 30$ phút, tổng $23{,}8$ ngày).
- **Trôi phân phối mùa vụ:** Nhiệt độ dầu trung bình tăng dần từ mùa đông sang mùa hè (tháng 2 $\to$ tháng 8), tạo thách thức rõ rệt cho các mô hình nhạy biên độ như Autoencoder.
- **Đa chế độ vận hành:** Phân bố `TP2` và `Motor_current` có tính hai đỉnh (nghỉ / chạy tải), và nhóm cặp (`TP3`, `Reservoirs`), (`TP2`, `Motor_current`, `Oil_temperature`) có tương quan tuyến tính mạnh.

![Phân phối 7 cảm biến](figures/eda/sensor_distributions.png)
![Trôi phân phối theo tháng](figures/eda/monthly_drift.png)
![Ma trận tương quan](figures/eda/correlation_heatmap.png)

---

## 3. Mô hình hóa toán học bài toán & Giao thức đánh giá

### 3.1. Không gian đặc trưng cửa sổ lùi 5 phút

Cho chuỗi quan sát thô $\{(t_i, \mathbf{s}_i)\}_{i=1}^{N_{\text{raw}}}$ với $\mathbf{s}_i \in \mathbb{R}^7$ là giá trị $7$ cảm biến analog tại thời điểm $t_i$. Trên lưới thời gian đều theo phút $\tau_t \in \mathcal{T}$ (bước $\Delta = 1$ phút), ta định nghĩa cửa sổ lùi nhân quả dài $W = 5$ phút:

$$\mathcal{W}_t = \left\{ i \in \{1,\dots,N_{\text{raw}}\} \;\middle|\; \tau_t - 5\,\text{phút} < t_i \le \tau_t \right\}.$$

Một phút $\tau_t$ được gán cờ hợp lệ $v_t \in \{0, 1\}$ (`is_valid`) bằng $1$ khi và chỉ khi đồng thời thỏa ba điều kiện:

1. Đủ mật độ lấy mẫu: $|\mathcal{W}_t| \ge 15$.
2. Không có khoảng ngắt lớn trong cửa sổ: $\max_{j} (t_{i_{j+1}} - t_{i_j}) \le 120\,\text{s}$ với $i_1 < \dots < i_{|\mathcal{W}_t|} \in \mathcal{W}_t$.
3. Không chứa bất kỳ mẫu nào thuộc đoạn flatline (cả $7$ cảm biến giữ nguyên giá trị liên tiếp $\ge 30$ phút).

Với mỗi phút hợp lệ $v_t = 1$ và mỗi cảm biến $c \in \{1,\dots,7\}$, ta trích xuất $5$ thống kê trên chuỗi $\{(u_j, s_{j,c})\}_{j=1}^{n_t}$ (với $u_j = (t_{i_j} - t_{i_1})/60$ tính theo phút):

$$\mu_{t,c} = \frac{1}{n_t}\sum_{j=1}^{n_t} s_{j,c}, \qquad \sigma_{t,c} = \sqrt{\frac{1}{n_t - 1}\sum_{j=1}^{n_t} (s_{j,c} - \mu_{t,c})^2},$$

$$s^{\min}_{t,c} = \min_j s_{j,c}, \qquad s^{\max}_{t,c} = \max_j s_{j,c}, \qquad \beta_{t,c} = \frac{\sum_{j=1}^{n_t} (u_j - \bar{u})(s_{j,c} - \mu_{t,c})}{\sum_{j=1}^{n_t} (u_j - \bar{u})^2}.$$

Ghép nối $7$ cảm biến thu được vector đặc trưng $\mathbf{x}_t \in \mathbb{R}^{d}$ với $d = 7 \times 5 = 35$.

### 3.2. Phân chia 2-fold Expanding Window chống rò rỉ

Mỗi fold $f \in \{1, 2\}$ phân hoạch trục thời gian thành ba tập không giao nhau $\mathcal{D}_{\text{train}}^{(f)} \prec \mathcal{D}_{\text{cal}}^{(f)} \prec \mathcal{D}_{\text{eval}}^{(f)}$. Tập tham chiếu huấn luyện chỉ giữ các phút hợp lệ **và sạch hoàn toàn** (cửa sổ 5 phút không giao với bất kỳ sự cố nào):

$$\mathcal{R}_{\text{train}}^{(f)} = \left\{ t \in \mathcal{D}_{\text{train}}^{(f)} \;\middle|\; v_t = 1,\; y_t = 0,\; (\tau_t - 5\,\text{phút},\, \tau_t] \cap \mathcal{I} = \emptyset \right\}.$$

| Fold | Train tham chiếu $\mathcal{R}_{\text{train}}^{(f)}$ | Calibration $\mathcal{D}_{\text{cal}}^{(f)}$ | Đánh giá $\mathcal{D}_{\text{eval}}^{(f)}$ | Sự cố |
|---|---|---|---|---|
| **Fold 1** (chọn & khóa cấu hình) | `01/02 → <01/04` (`73.482` phút) | `01/04 → <15/04` (`15.533` phút) | `validation`: `15/04 → <01/06` (`48.487` phút hợp lệ) | `E01`, `E02` |
| **Fold 2** (kiểm thử khóa) | `01/02 → <15/05` (`118.854` phút) | `15/05 → <29/05` (`13.378` phút) | `test`: `01/06 → <01/08` (`67.912` phút hợp lệ) | `E03`, `E04` |
| **Tháng 8** (ổn định dài hạn) | Dùng model & ngưỡng khóa Fold 2 | — | `aug_stability`: `01/08 → 01/09 04:00` (`36.450` phút hợp lệ) | 0 sự cố |

### 3.3. Ngưỡng phân vị, cơ chế persistence nhân quả `m/k` và hàm mục tiêu

Mỗi detector học một hàm chấm điểm bất thường $a: \mathbb{R}^{35} \to \mathbb{R}$ chỉ từ $\mathcal{R}_{\text{train}}^{(f)}$ (score càng lớn càng bất thường).

- **Ngưỡng phân vị trên calibration sạch:** Với mức phân vị $q \in \{0{,}90;\, 0{,}95;\, 0{,}975;\, 0{,}99\}$, ngưỡng $\theta_q$ là phân vị bậc $q$ (nội suy tuyến tính) của tập điểm $\{a(\mathbf{x}_t) : t \in \mathcal{D}_{\text{cal}}^{(f)},\, v_t = 1\}$.
- **Vượt ngưỡng từng phút:** $e_t = \mathbb{I}[v_t = 1 \land a(\mathbf{x}_t) > \theta_q]$.
- **Cơ chế persistence nhân quả `m/k`:** Phút $t$ phát cảnh báo khi và chỉ khi có ít nhất $m$ lần vượt ngưỡng trong $k$ phút lịch sử gần nhất trên trục thời gian đầy đủ (kể cả phút `is_valid=0`):

$$\hat{y}_t = \mathbb{I}\!\left[v_t = 1 \;\land\; \sum_{r=0}^{k-1} e_{t-r} \ge m\right], \qquad (m, k) \in \{(1,1),\; (3,5),\; (5,10)\}.$$

- **Hệ độ đo thống nhất (`src/evaluate.py`):**
  - **Cấp điểm số:** $\text{AP}$ (*Average Precision*) trên toàn bộ phút hợp lệ có score hữu hạn.
  - **Cấp phút:** $\text{Precision}$, $\text{Recall}$, $F_1$ giữa $\hat{y}_t$ và $y_t$ trên các phút hợp lệ.
  - **Cấp đợt cảnh báo (episode):** Gộp các chuỗi phút $\hat{y}_t = 1$ liên tiếp (cách nhau $\le 1$ phút) thành từng đợt; một đợt không giao với bất kỳ sự cố nào là một đợt báo giả (*False Alarm Episode*), chuẩn hóa theo số ngày hợp lệ $D_{\text{valid}} = \frac{1}{1440}\sum_t v_t$:

  $$\text{FA/ngày} = \frac{\#\{\text{đợt báo giả}\}}{D_{\text{valid}}}.$$

  - **Cấp sự cố:** Sự cố $E_j = [\tau_j^{\text{start}}, \tau_j^{\text{end}}]$ được phát hiện nếu $\exists t \in E_j$ sao cho $\hat{y}_t = 1$, với độ trễ $L_j = \min\{\tau_t - \tau_j^{\text{start}} : t \in E_j,\; \hat{y}_t = 1\}$.

---

## 4. Cơ sở toán học các thuật toán và Thiết kế cho MetroPT-3

### 4.1. MAD — Median Absolute Deviation

#### Cơ sở toán học (Leys et al., 2013)
Với mẫu đơn biến $\{x_{1,j},\dots,x_{n,j}\}$ của đặc trưng thứ $j$, trung vị mẫu và độ lệch tuyệt đối trung vị là:

$$M_j = \operatorname{median}_i(x_{i,j}), \qquad \operatorname{MAD}_j = \operatorname{median}_i\!\left(|x_{i,j} - M_j|\right).$$

Dưới phân phối chuẩn $\mathcal{N}(\mu, \sigma^2)$, $\mathbb{E}[\operatorname{MAD}] = \Phi^{-1}(0{,}75)\,\sigma \approx 0{,}6745\,\sigma$, nên hệ số nhất quán chuẩn là $c = 1/\Phi^{-1}(0{,}75) \approx 1{,}4826$ và **modified z-score** được định nghĩa là:

$$z_{t,j} = \frac{|x_{t,j} - M_j|}{c \cdot \operatorname{MAD}_j} = \frac{0{,}6745\,|x_{t,j} - M_j|}{\operatorname{MAD}_j}.$$

Điểm mạnh của MAD là **điểm gãy (breakdown point) đạt $50\%$** (tối ưu trong lớp ước lượng vị trí–tỷ lệ), miễn nhiễm với các giá trị ngoại lai cực đoan sót lại trong tập huấn luyện.

#### Thiết kế toán học cho MetroPT-3 (`src/mad.py`)
1. **Xử lý đặc trưng suy biến ($\operatorname{MAD}_j = 0$):** Do máy nén thường xuyên nằm ở trạng thái nghỉ, $14/35$ đặc trưng trên Fold 1 (như `TP2_min`, `Motor_current_std`, các `slope`) có $\operatorname{MAD}_j = 0$. Thay vì gán $+\infty$ hoặc bỏ cột, hệ thống áp dụng fallback phân cấp trên $\mathcal{R}_{\text{train}}$:
   $$\hat{\sigma}_j = \begin{cases} 1{,}4826 \cdot \operatorname{MAD}_j & \text{nếu } \operatorname{MAD}_j > 0, \\ \operatorname{IQR}_j / 1{,}349 & \text{nếu } \operatorname{MAD}_j = 0 \text{ và } \operatorname{IQR}_j > 0, \\ \operatorname{std}_j & \text{nếu cả hai bằng } 0 \text{ và } \operatorname{std}_j > 0, \\ 1{,}0 & \text{nếu cột hằng.} \end{cases}$$
2. **Tổng hợp đa biến chống bùng nổ bằng $\ln(1 + z)$:**
   $$a_{\text{MAD}}(\mathbf{x}_t) = \frac{1}{d}\sum_{j=1}^{d} \ln\!\left(1 + \frac{|x_{t,j} - M_j|}{\hat{\sigma}_j}\right), \qquad d = 35.$$
   Phép nén logarit ngăn một đột biến cục bộ ở một kênh `slope` lấn át $34$ đặc trưng còn lại, đồng thời cho phép **phân rã cộng tính chính xác** theo $7$ cảm biến: $a_{\text{MAD}}(\mathbf{x}_t) = \sum_{c=1}^{7} C_c(\mathbf{x}_t)$ với $C_c(\mathbf{x}_t) = \frac{1}{35}\sum_{j \in \mathcal{F}_c} \ln(1 + z_{t,j})$.

---

### 4.2. Isolation Forest

#### Cơ sở toán học (Liu, Ting & Zhou, 2008)
Isolation Forest xây dựng rừng gồm $T$ cây cô lập (*iTrees*), mỗi cây huấn luyện trên một tập con ngẫu nhiên kích thước $\psi$ không hoàn lại. Tại mỗi nút trong, thuật toán chọn ngẫu nhiên một đặc trưng $j \in \{1,\dots,d\}$ và một ngưỡng chia đều $p \sim \mathcal{U}(\min x_{\cdot,j}, \max x_{\cdot,j})$ cho đến khi mỗi nút lá chứa $1$ điểm hoặc đạt độ sâu tối đa $l_{\max} = \lceil \log_2 \psi \rceil$.

Do các điểm bất thường vừa hiếm vừa khác biệt, chúng dễ bị cô lập gần gốc với độ dài đường đi $h_b(\mathbf{x})$ ngắn hơn hẳn điểm bình thường. Chuẩn hóa theo độ dài đường đi trung bình của tìm kiếm thất bại trên BST kích thước $n$:

$$c(n) = 2H(n-1) - \frac{2(n-1)}{n}, \qquad H(k) \approx \ln(k) + \gamma,$$

điểm bất thường được định nghĩa là:

$$s(\mathbf{x}, \psi) = 2^{-\frac{\mathbb{E}[h(\mathbf{x})]}{c(\psi)}} \in (0, 1], \qquad \mathbb{E}[h(\mathbf{x})] = \frac{1}{T}\sum_{b=1}^{T} h_b(\mathbf{x}).$$

Khi $\mathbb{E}[h(\mathbf{x})] \to 0$ thì $s \to 1$ (rất bất thường); khi $\mathbb{E}[h(\mathbf{x})] \approx c(\psi)$ thì $s \approx 0{,}5$ (bình thường).

#### Thiết kế toán học cho MetroPT-3 (`src/isolation_forest.py`)
- **Bất biến đơn điệu theo phép chia trục:** Vì mỗi phép chia chỉ so sánh $x_j < p$, cây hoàn toàn bất biến với mọi phép biến đổi đơn điệu dương theo từng chiều — **không áp dụng chuẩn hóa đầu vào**, tránh thêm tham số thống kê dễ trôi theo mùa.
- **Siêu tham số chuẩn bài báo:** $T = 100$ cây, $\psi = 256$ (`max_samples=256`) giúp giảm hiệu ứng *masking/swamping* trên $73\text{K}\text{--}119\text{K}$ điểm đa chế độ vận hành; điểm đầu ra là $a_{\text{IF}}(\mathbf{x}_t) = -\texttt{score\_samples}(\mathbf{x}_t) = s(\mathbf{x}_t, 256) \in (0, 1]$.
- **Kiểm soát ngẫu nhiên:** Chạy $3$ seed `{42, 7, 123}` trên Fold 1; chốt `seed=42` cho so sánh chính và Fold 2.

---

### 4.3. ECOD — Empirical Cumulative Distribution-based Outlier Detection

#### Cơ sở toán học (Li et al., 2022)
Giả sử các chiều đặc trưng có đóng góp độc lập theo đuôi biên, ECOD ước lượng xác suất đuôi trái và đuôi phải bằng hàm phân phối tích lũy thực nghiệm (ECDF) trên từng chiều $j \in \{1,\dots,d\}$:

$$\hat{F}_{\text{left}}^{(j)}(x) = \frac{1}{n}\sum_{i=1}^{n} \mathbb{I}[x_{i,j} \le x], \qquad \hat{F}_{\text{right}}^{(j)}(x) = \frac{1}{n}\sum_{i=1}^{n} \mathbb{I}[x_{i,j} \ge x].$$

Kết hợp trên $d$ chiều bằng negative log-likelihood cho ba điểm thành phần (đuôi trái, đuôi phải, và đuôi chọn theo dấu độ lệch mẫu $\hat{\gamma}_j$):

$$O_{\text{left}}(\mathbf{x}) = -\sum_{j=1}^{d} \ln \hat{F}_{\text{left}}^{(j)}(x_j), \qquad O_{\text{right}}(\mathbf{x}) = -\sum_{j=1}^{d} \ln \hat{F}_{\text{right}}^{(j)}(x_j),$$

$$O_{\text{auto}}(\mathbf{x}) = -\sum_{j=1}^{d} \left[\mathbb{I}[\hat{\gamma}_j < 0]\ln \hat{F}_{\text{left}}^{(j)}(x_j) + \mathbb{I}[\hat{\gamma}_j \ge 0]\ln \hat{F}_{\text{right}}^{(j)}(x_j)\right],$$

$$a_{\text{ECOD}}(\mathbf{x}) = \max\!\left\{O_{\text{left}}(\mathbf{x}),\; O_{\text{right}}(\mathbf{x}),\; O_{\text{auto}}(\mathbf{x})\right\}.$$

#### Thiết kế toán học cho MetroPT-3: ECOD cố định tham chiếu (`src/ecod.py`)
ECOD nguyên bản (PyOD) tính ECDF **trực tiếp trên tập cần chấm** (*transductive*) — điều này vi phạm tính nhân quả chuỗi thời gian và gây rò rỉ thông tin từ tương lai. Nhóm **tự cài đặt biến thể quy nạp cố định tham chiếu (*reference-frozen ECOD*)**:
1. **Cố định tham chiếu trên $\mathcal{R}_{\text{train}}$:** Lưu $35$ mảng giá trị đã sắp xếp $\mathbf{r}^{(j)}$ và hệ số lệch $\hat{\gamma}_j$ từ $\mathcal{R}_{\text{train}}$.
2. **Tra cứu nhân quả $O(d \log n)$ bằng tìm kiếm nhị phân + làm mượt Laplace:**
   $$\hat{F}_{\text{left}}^{(j)}(x) = \frac{\operatorname{count}(\mathbf{r}^{(j)} \le x) + 1}{n_{\text{train}} + 1}, \qquad \hat{F}_{\text{right}}^{(j)}(x) = \frac{\operatorname{count}(\mathbf{r}^{(j)} \ge x) + 1}{n_{\text{train}} + 1}.$$
   Cộng $1$ ở tử và mẫu giúp xác suất đuôi luôn nằm trong $\left[\frac{1}{n_{\text{train}}+1},\, 1\right]$, tránh $-\ln(0) = +\infty$ khi cảm biến vượt kỷ lục lịch sử trong sự cố rò khí (như `E03`, `E04`). Mô hình **0 siêu tham số điều chỉnh**, hoàn toàn **tất định** và bất biến đơn điệu theo từng chiều.

---

### 4.4. Autoencoder

#### Cơ sở toán học (Alhammadi et al., 2025)
Autoencoder học một đa tạp nén (*low-dimensional manifold*) bậc $k \ll d$ biểu diễn quan hệ tương quan phi tuyến giữa các cảm biến khi máy nén vận hành bình thường thông qua cặp ánh xạ mã hóa $f_{\theta}: \mathbb{R}^d \to \mathbb{R}^k$ và giải mã $g_{\phi}: \mathbb{R}^k \to \mathbb{R}^d$:

$$\mathbf{z}_t = f_{\theta}(\tilde{\mathbf{x}}_t), \qquad \hat{\mathbf{x}}_t = g_{\phi}(\mathbf{z}_t),$$

với mục tiêu tối thiểu hóa sai số tái tạo trung bình bình phương (MSE) chỉ trên tập dữ liệu bình thường:

$$\min_{\theta,\phi}\; \mathcal{L}(\theta,\phi) = \frac{1}{|\mathcal{R}_{\text{train}}|}\sum_{t \in \mathcal{R}_{\text{train}}} \frac{1}{d}\left\|\tilde{\mathbf{x}}_t - g_{\phi}(f_{\theta}(\tilde{\mathbf{x}}_t))\right\|_2^2.$$

Khi sự cố phá vỡ tương quan vật lý giữa các cảm biến (ví dụ `TP2` tăng cao nhưng `TP3`/`Reservoirs` vẫn tụt), điểm $\tilde{\mathbf{x}}_t$ rời khỏi đa tạp bình thường làm sai số tái tạo tăng vọt:

$$a_{\text{AE}}(\mathbf{x}_t) = \frac{1}{d}\sum_{j=1}^{d} \left(\tilde{x}_{t,j} - \hat{x}_{t,j}\right)^2.$$

#### Thiết kế toán học cho MetroPT-3 (`src/autoencoder.py`)
- **Chuẩn hóa chống rò rỉ:** `StandardScaler` ($\tilde{x}_{t,j} = (x_{t,j} - \bar{x}_j)/\sigma_j$) chỉ fit trên $80\%$ đầu của $\mathcal{R}_{\text{train}}$; $20\%$ cuối theo trục thời gian làm tập *internal validation* cho *early stopping* (tránh rò rỉ tương lai khi shuffle ngẫu nhiên).
- **Kiến trúc cổ chai đối xứng:** $35 \to 24 \to 8 \to 24 \to 35$ với kích hoạt `ReLU` tại các tầng ẩn và đầu ra tuyến tính (tổng `2.163` tham số). Không gian tiềm ẩn $k = 8$ phản ánh số bậc tự do vật lý của hệ $7$ cảm biến + chế độ vận hành.
- **Tối ưu & tái lập:** Adam ($\eta = 10^{-3}$), batch size $256$, tối đa $100$ epoch, *early stopping* (`patience = 10`), cố định seed `{42, 7, 123}` và tắt bất định thuật toán PyTorch CPU.
- **Giải thích đóng góp cảm biến:** $a_{\text{AE}}(\mathbf{x}_t) = \sum_{c=1}^{7} \frac{1}{35}\sum_{j \in \mathcal{F}_c} (\tilde{x}_{t,j} - \hat{x}_{t,j})^2$.

### 4.5. Bảng tổng hợp đối chiếu thiết kế toán học 4 thuật toán

| Thuộc tính | MAD | Isolation Forest | ECOD (cố định) | Autoencoder |
|---|---|---|---|---|
| Mô hình hóa tương quan | Đơn biến (từng đặc trưng) | Đa biến (chia không gian trục) | Đơn biến biên (tổng $-\ln F$) | Đa biến phi tuyến (đa tạp $k=8$) |
| Chuẩn hóa đầu vào | Không (tự chuẩn bằng MAD) | Không (bất biến đơn điệu) | Không (bất biến đơn điệu) | Bắt buộc (`StandardScaler` 80% train) |
| Tính tất định | Tuyệt đối | Ngẫu nhiên (3 seed, khóa 42) | Tuyệt đối | Ngẫu nhiên (3 seed, khóa 42) |
| Độ nhạy trôi mùa vụ | Trung bình | **Thấp** | **Thấp** | Cao (do `StandardScaler` + MSE) |
| Phân rã 7 cảm biến | Cộng tính chính xác ($\ln(1+z)$) | Không trực tiếp | Cộng tính theo đuôi | Cộng tính chính xác (MSE) |

---

## 5. Thực nghiệm Giai đoạn 1: Chọn và khóa cấu hình trên Fold 1

### 5.1. Quét lưới 12 cấu hình (`q × m/k`)

Chi tiết đầy đủ trong [issue9/shared.csv](issue9/shared.csv) và [issue9/README.md](issue9/README.md):

| Phân vị $q$ | Persistence $m/k$ | $F_1$ trung bình | FA/ngày xấu nhất | Số sự cố nhỏ nhất | Cả 4 $\le 5$ FA/ngày |
|---:|:---:|---:|---:|:---:|:---:|
| 0,900 | `1/1` | 0,4156 | 28,01 | 2/2 | Không |
| 0,900 | `3/5` | 0,4772 | 16,45 | 2/2 | Không |
| **0,900** | **`5/10` (Khóa)** | **0,5269** | **10,10** | **2/2** | **Không** |
| 0,950 | `1/1` | 0,4131 | 21,00 | 2/2 | Không |
| 0,950 | `3/5` | 0,4187 | 11,85 | 2/2 | Không |
| 0,950 | `5/10` | 0,4218 | 6,24 | 2/2 | Không |
| 0,975 | `1/1` | 0,3222 | 16,13 | 1/2 | Không |
| 0,975 | `3/5` | 0,3104 | 5,85 | 0/2 | Không |
| 0,975 | `5/10` | 0,3078 | 1,72 | 0/2 | Không |
| 0,990 | `1/1` | 0,2335 | 7,69 | 1/2 | Không |
| 0,990 | `3/5` | 0,2241 | 2,38 | 0/2 | Không |
| 0,990 | `5/10` | 0,2229 | 1,34 | 0/2 | Không |

Quy tắc chung **`q = 0,90`, persistence `5/10`** đạt $F_1$ trung bình cao nhất (`0,5269`) trong nhóm phát hiện đủ `2/2` sự cố ở cả 4 detector và được khóa trong [issue9/locked_config.json](issue9/locked_config.json).

### 5.2. So sánh 4 detector trên Fold 1 và độ ổn định theo seed

| Detector | Seed | AP | Precision | Recall | $F_1$ | FA/ngày | Trễ `E01` / `E02` |
|---|:---:|---:|---:|---:|---:|---:|:---:|
| MAD | fixed | 0,1732 | 0,3196 | 0,5765 | 0,4112 | 10,10 | 31' / 0' |
| **ECOD** | **fixed** | 0,2366 | **0,4092** | **0,9978** | **0,5804** | **3,83** | 31' / 0' |
| Isolation Forest | 42 | 0,2391 | 0,3853 | 0,9978 | 0,5559 | 8,55 | 31' / 0' |
| *Isolation Forest (ổn định)* | *7* | *0,2264* | *0,3901* | *0,9972* | *0,5608* | *8,20* | *31' / 0'* |
| *Isolation Forest (ổn định)* | *123* | *0,2503* | *0,3920* | *0,9972* | *0,5628* | *7,57* | *31' / 0'* |
| Autoencoder | 42 | **0,3133** | 0,3892 | 0,9972 | 0,5599 | 5,38 | 31' / 0' |
| *Autoencoder (ổn định)* | *7* | *0,3155* | *0,3937* | *0,9972* | *0,5646* | *4,57* | *31' / 0'* |
| *Autoencoder (ổn định)* | *123* | *0,3007* | *0,3873* | *0,9978* | *0,5580* | *5,58* | *31' / 0'* |

- Độ trễ `31` phút ở `E01` do dữ liệu đầu sự cố bị thiếu: phút hợp lệ đầu tiên là `00:27` và phút hợp lệ thứ năm (đủ `m=5`) là `00:31`.
- Biến động $F_1$ giữa 3 seed rất nhỏ ($\le 0{,}007$).
- **Phân tích phụ theo ngân sách $\le 5{,}0$ FA/ngày ([issue9/budget.csv](issue9/budget.csv)):** Autoencoder (`q=0,975, 5/10`, $F_1=0{,}6309$, `0,24` FA/ngày), ECOD (`q=0,900, 5/10`, $F_1=0{,}5804$, `3,83` FA/ngày), Isolation Forest (`q=0,950, 5/10`, $F_1=0{,}5432$, `1,69` FA/ngày) đều đạt ngân sách; riêng MAD vượt ngân sách ở mọi cấu hình phát hiện `2/2` sự cố.
- **Hai đoạn bất thường ngoài nhãn (`13–14/05` và `19–21/05`):** Bị ECOD, Isolation Forest và Autoencoder đồng loạt cảnh báo dù không thuộc 4 sự cố UCI, là nguyên nhân chính khiến Precision Fold 1 chỉ quanh `0,39–0,41`.

![Timeline Fold 1 validation](figures/timelines/fold1_compare_validation.png)

---

## 6. Thực nghiệm Giai đoạn 2: Đánh giá khóa trên Fold 2, Tháng 8 và Demo đầu-cuối

### 6.1. Kết quả đánh giá khóa trên Fold 2 `test` (`E03`, `E04`)

Chấm khóa bằng 4 model refit Fold 2 (`118.854` phút tham chiếu train, `13.378` phút calibration, `67.912` phút hợp lệ trên `test` $\approx 47{,}16$ ngày hợp lệ, `3.129` phút nhãn sự cố hợp lệ; [issue9/fold2_test.csv](issue9/fold2_test.csv)):

| Detector | Ngưỡng $Q_{0{,}90}$ | AP | Precision | Recall | $F_1$ | FA (Tổng đợt) | FA/ngày | Sự cố | Trễ `E03` | Trễ `E04` |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|
| MAD | 2,8619 | 0,3140 | 0,8230 | 0,5411 | 0,6529 | 242 (428) | 5,13 | 1/2 | 0' | *Bỏ sót* |
| **ECOD** | 91,3442 | 0,7055 | 0,8713 | 0,7267 | 0,7925 | 30 (92) | 0,64 | **2/2** | 44' | **6'** |
| **Isolation Forest** | 0,6332 | **0,7560** | **0,9164** | **0,7913** | **0,8493** | **27 (119)** | **0,57** | **2/2** | **0'** | 146' |
| Autoencoder | 0,0601 | 0,3824 | 0,5129 | 0,4394 | 0,4733 | 251 (387) | 5,32 | **2/2** | **0'** | **0'** |

- **Isolation Forest và ECOD vượt trội rõ rệt về tổng quát hóa:** Khi mở rộng train lên `118,9K` phút, cả hai tăng mạnh AP (`0,24 → 0,71–0,76`), $F_1$ (`0,56–0,58 → 0,79–0,85`) và giảm FA/ngày xuống `0,57` và `0,64`.
- **Đánh đổi độ trễ trên `E04`:** ECOD nhạy với dịch chuyển đuôi áp suất nên báo chỉ sau `6` phút, trong khi Isolation Forest cần `146` phút để đạt độ cô lập vượt ngưỡng $Q_{0{,}90}$.
- **Suy giảm của Autoencoder & giới hạn của MAD:** Ngưỡng $Q_{0{,}90}$ của Autoencoder tăng $2{,}2\times$ từ Fold 1 (`0,0270`) sang Fold 2 (`0,0601`) do nhạy với trôi phân phối mùa vụ; MAD bỏ sót hoàn toàn `E04` vì phép nén trung bình trên 35 đặc trưng bị pha loãng khi áp suất tụt chậm.

![Timeline Fold 2 test](figures/timelines/fold2_compare_test.png)

### 6.2. Kiểm chứng ổn định dài hạn trên tháng 8 sạch (`fold2_aug_stability`)

Chấm 4 model và ngưỡng khóa Fold 2 trên `2020-08-01 00:00 → 2020-09-01 04:00` (`36.450 / 44.881` phút hợp lệ $= 25{,}31$ ngày hợp lệ, `0` sự cố):

| Detector | Phút cảnh báo | Tỷ lệ phút cảnh báo | Số đợt báo giả | FA/ngày hợp lệ |
|---|---:|---:|---:|---:|
| MAD | 118 | 0,32% | 110 | 4,35 |
| **ECOD** | 49 | 0,13% | 8 | **0,32** |
| **Isolation Forest (seed 42)** | **19** | **0,05%** | **7** | **0,28** |
| Autoencoder (seed 42) | 211 | 0,58% | 61 | 2,41 |

### 6.3. Demo đầu-cuối và giải thích đóng góp cảm biến trên `E01`

Xem chi tiết trong [demo/E01/README.md](demo/E01/README.md) (`scripts/demo_incident.py`):

- Trung vị `TP2_mean` nhảy từ `-0,015` lên `+8,624 bar`, `H1_mean` tụt từ `+8,742` xuống `-0,008 bar`, `Oil_temperature_mean` tăng `+21,02 °C`, `Motor_current_mean` tăng từ `0,042` lên `5,665 A`.
- **Phân rã đóng góp cảm biến:** Ở MAD, đóng góp tăng mạnh nhất tại `DV_pressure` (`6,29×`) và `TP2` (`3,59×`); ở Autoencoder, sai số tái tạo tăng vọt tại `TP2` (`1149,9×`), `DV_pressure` (`870,4×`) và `H1` (`711,8×`).

![Giải thích đóng góp cảm biến E01](demo/E01/attribution.png)

### 6.4. Phân tích mở rộng và chẩn đoán sau khóa (`#9`)

Các thí nghiệm phụ dưới đây giữ nguyên hoàn toàn bảng kết quả khóa ở mục 6.1 và làm rõ hành vi của từng detector trên Fold 2 *(lưu ý: các số liệu ablation và 2 hình `raw_unlabeled_may*.png` là phân tích chẩn đoán mở rộng sau khóa, tách biệt với pipeline tái lập bắt buộc của `#12` trong `scripts/`)*:

1. **Chẩn đoán 2 đoạn không nhãn `13–14/05` và `19–21/05`:** Soi trực tiếp 7 cảm biến thô ([13–14/05](figures/timelines/raw_unlabeled_may13_14.png), [19–21/05](figures/timelines/raw_unlabeled_may19_21.png)) cho thấy đoạn `19–21/05` (nằm trong tập calibration Fold 2) mang đặc trưng vận hành bất thường giống rò khí nhẹ chưa ghi nhãn: `H1 < 0,5 bar` chiếm `50,1%` thời gian (bình thường `13,9%`), `Oil_temperature > 70 °C` chiếm `45,8%` (bình thường `7,6%`), `DV_pressure` trung bình `0,74 bar` (bình thường `0,07 bar`). Khi thử loại `19–21/05` khỏi calibration Fold 2 (`9.852` phút còn lại, `q=0,90`, `5/10`), ngưỡng Autoencoder giảm từ `0,0601` về `0,0257` ($F_1$ tăng `0,473 → 0,717`, Recall `0,996`), ECOD tăng $F_1$ `0,792 → 0,844` (trễ `0'` cả `E03`/`E04`), MAD phát hiện đủ `2/2` ($F_1 = 0{,}802$), và độ trễ `E04` của Isolation Forest giảm từ `146'` về `0'` (đổi lại FA/ngày tăng do `q=0,90` lỏng trên calibration sạch).
2. **Ngưỡng ngân sách riêng & làm mượt score nhân quả (Moving Average):**
   - Áp phân vị ngân sách riêng Fold 1 (`IF q=0,95`, `AE q=0,975`) lên calibration Fold 2 làm tụt mạnh Recall (`IF` $F_1=0{,}206$, `AE` $F_1=0{,}061$) vì `19–21/05` nằm ở đuôi trên calibration — xác nhận quyết định khóa `q=0,90` của `#9` là hợp lý.
   - Làm mượt score bằng trung bình trượt nhân quả `30` phút (tính lại $Q_{0{,}90}$ trên calibration đã làm mượt, giữ `5/10`) giúp **MAD** tăng $F_1$ `0,653 → 0,928` và giảm FA/ngày `5,13 → 0,23` (vẫn bỏ sót `E04`), **Isolation Forest** tăng $F_1$ `0,849 → 0,907` (`0,61` FA/ngày), **ECOD** ổn định ($F_1=0{,}763$, `0,66` FA/ngày), còn **Autoencoder** giảm FA/ngày `5,32 → 1,36` nhưng $F_1$ giảm (`0,197`) do ngưỡng $Q_{0{,}90}$ bị đẩy lên `0,0808`.
3. **Demo và giải thích cảm biến trên `E03`/`E04` ([demo/E03](demo/E03/README.md), [demo/E04](demo/E04/README.md)):** Ở `E03`, `DV_pressure` tăng `+2,08 bar` (MAD tăng `6,22×`) nên cả 4 detector đều bắt được. Ngược lại ở `E04`, `DV_pressure` đứng phẳng quanh `-0,009 bar`, nền 6 giờ trước đó đã nóng sẵn (`Oil_temperature = 74,6 °C`), và độ lệch chuẩn giảm khi rò khí liên tục khiến mọi đóng góp đơn biến của MAD đều $\le 1{,}00\times$ và bỏ sót `E04`; Autoencoder bắt ngay phút `0` nhờ sai số tương quan đa biến (`Oil_temperature` `3,85×`, `DV_pressure` `2,49×`, `TP3` `1,56×`).
4. **Độ ổn định theo seed (`7, 42, 123`) trên Fold 2 `test` (`q=0,90`, `5/10`):**

| Detector | Seed | AP | $F_1$ | FA/ngày | Sự cố | Trễ `E03` / `E04` |
|---|---:|---:|---:|---:|:---:|---|
| Autoencoder | 7 / 42 / 123 | 0,362 / 0,382 / 0,192 | 0,627 / 0,473 / 0,292 | 5,64 / 5,32 / 6,72 | 2/2 cả 3 | 0' / 0' cả 3 |
| Isolation Forest | 7 / 42 / 123 | 0,660 / 0,756 / 0,810 | 0,758 / 0,849 / 0,934 | 1,23 / 0,57 / 0,38 | 2/2 · 2/2 · **1/2** | 29'/5' · 0'/146' · 0'/*Bỏ sót* |

   Autoencoder dao động mạnh theo seed ($F_1$ trải `0,29–0,63`), Isolation Forest nhạy theo seed ở sự cố ngắn `E04` (seed `123` bỏ sót `E04` dù $F_1 = 0{,}934$). Đặt cạnh **ECOD** tất định hoàn toàn ($F_1=0{,}7925$, `0,64` FA/ngày, `2/2`, trễ `44'/6'`), ECOD là mô hình cân bằng và đáng tin cậy nhất về mặt vận hành.

---

## 7. Hạn chế hiện tại và Hướng phát triển

1. **Số lượng sự cố ít và mất cân bằng thời lượng:** Mỗi fold chỉ có 2 sự cố và cả 4 đều là rò khí; `E03` (52,5 giờ) chiếm `91,4%` số phút dương hợp lệ của Fold 2 (`2.861/3.129`).
2. **Tính hồi cứu của Fold 2:** Một nhánh thử nghiệm trước PR #32 từng quan sát Fold 2; dù quy trình khóa cấu hình và kiểm tra checksum ở #9 nghiêm ngặt, kết quả Fold 2 cần được hiểu là đánh giá hồi cứu.
3. **Lọc flatline offline:** Hiện quét toàn chuỗi trước khi dựng đặc trưng; khi triển khai streaming cần thay bằng bộ đếm trạng thái nhân quả.
4. **Bất thường ngoài nhãn (`13–14/05`, `19–21/05`):** Bị đa số detector đồng loạt cảnh báo nhưng bị tính là FP theo danh sách 4 nhãn UCI.
5. **Hướng phát triển:** Bổ sung biến ngữ cảnh chế độ vận hành từ kênh digital (`COMP`, `MPG`, `Towers`) và thử nghiệm kết hợp nhẹ giữa **Isolation Forest** (chính xác cao, ít báo giả) và **ECOD** (phản ứng nhanh với dịch chuyển đuôi đơn biến như `E04`).

---

## 8. Phân công thực hiện và Liên kết kho mã nguồn

- **Kho mã nguồn:** <https://github.com/DrGamingScience/metropt3-compressor-monitoring> (nhánh `main`, `196` kiểm thử `pytest`).
- **Gói artifact 2-fold (GitHub Releases):** `mad-issue-24-2fold-v1`, `ecod-issue-24-2fold-v1`, `isolation-forest-issue-24-2fold-v1`, `autoencoder-issue-24-2fold-v1`.

| Thành viên | MSSV | Issues | Phạm vi công việc chính |
|---|---|---|---|
| Nguyễn Trí Hiếu | `202416203` | #1, #7, #9 (B1), #24 | Đặc tả giao thức & khung repo, triển khai Autoencoder PyTorch, chọn và khóa cấu hình Fold 1 (`locked_config.json`), tổng hợp gói 2-fold và chạy Fold 2 test. |
| Nguyễn Thế Khải | `202400050` | #5, #11, #12, #24 | Triển khai Isolation Forest (2-fold, 3-seed), bộ công cụ trực quan hóa EDA & timeline 4 detector, kiểm chứng tái lập sạch, xây dựng pipeline demo `E01`/`E02` và bản nháp báo cáo. |
| Phạm Gia Linh | `202416262` | #2, #3, #4, #22, #24 | Script tải dữ liệu kèm SHA256, audit dữ liệu thô, xây dựng bảng 35 đặc trưng & giao thức 2-fold lọc flatline, triển khai MAD baseline kèm giải thích 7 cảm biến. |
| Nguyễn Đăng Long | `202400057` | #6, #8, #9 (B2), #23, #24 | Triển khai ECOD cố định tham chiếu, xây dựng bộ chấm chung `src/evaluate.py` & quy tắc persistence `m/k`, kiểm chứng chéo Fold 2 test, phân tích ổn định tháng 8 và hoàn thiện báo cáo. |

---

## Phụ lục

### Phụ lục A. Quy trình tái lập sạch hệ thống

```powershell
# 1. Môi trường Python 3.13 và kiểm thử tự động
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -q   # Kỳ vọng: 196 passed

# 2. Tải dữ liệu UCI (tự động kiểm tra SHA256) và dựng 2-fold
.venv\Scripts\python scripts\download_data.py
.venv\Scripts\python scripts\build_features.py --protocol all-folds

# 3. Tải 4 release #24 vào outputs/releases và xác thực Fold 1 + khóa cấu hình
.venv\Scripts\python -m scripts.issue9_validation

# 4. Chấm và đánh giá khóa trên Fold 2 test (E03, E04)
.venv\Scripts\python -m scripts.issue9_fold2
```

### Phụ lục B. Bảng ánh xạ bằng chứng và checksum

| Hạng mục | Mục báo cáo | Tệp bằng chứng & Checksum SHA256 rút gọn |
|---|---|---|
| Dữ liệu gốc UCI | Mục 2 | `metropt_dataset.zip` (`aab991a9...8e1721a`), `MetroPT3(AirCompressor).csv` (`db30ccb4...69793e24`) |
| Bảng đặc trưng 2-fold | Mục 3 | `fold1/features.csv` (`67f7e78e...`), `fold2/features.csv` (`5ba2564d...`), `fold2/timeline.csv` (`23072d78...`) |
| 4 mô hình & gói #24 | Mục 4 | `src/mad.py`, `isolation_forest.py`, `ecod.py`, `autoencoder.py`; 4 release ZIP verify SHA256 trong `locked_config.json` |
| Benchmark Fold 1 | Mục 5 | `scripts/issue9_validation.py`, `docs/issue9/` (`grid.csv`, `shared.csv`, `budget.csv`, `validation.csv`), `locked_config.json` |
| Benchmark Fold 2 & Tháng 8 | Mục 6 | `scripts/issue9_fold2.py`, `docs/issue9/fold2_test.csv`, `fold2_test_incidents.csv`, `fold2_test_summary.json` |
| Trực quan hóa & Demo | Mục 2, 5, 6 | `src/visualize.py`, `scripts/demo_incident.py`, `docs/figures/`, `docs/demo/E01/`, `docs/demo/E02/` |
| Kiểm thử tự động | Toàn bộ | `tests/test_*.py` (10 file kiểm thử, `196 passed` trên Python 3.13) |

### Phụ lục C. Tổ chức kho mã nguồn

- `src/` — Các module lõi: `audit.py`, `features.py`, `mad.py`, `isolation_forest.py`, `ecod.py`, `autoencoder.py`, `evaluate.py`, `visualize.py`.
- `scripts/` — Kịch bản thực thi pipeline: `download_data.py`, `run_audit.py`, `build_features.py`, `issue9_validation.py`, `issue9_fold2.py`, `demo_incident.py`.
- `tests/` — Bộ `196` kiểm thử đơn vị và tích hợp.
- `docs/` — Đặc tả dự án, tài liệu mô hình, kết quả benchmark (`docs/issue9/`), hình EDA & timeline (`docs/figures/`), demo (`docs/demo/`), và báo cáo cuối kỳ (`report.tex`, `report.pdf`, `report.md`).
- `papers/` — Danh mục bài báo gốc kèm DOI và ghi chú đọc.
- `examples/` — Bảng dữ liệu mẫu phục vụ phát triển song song và kiểm thử nhanh.
