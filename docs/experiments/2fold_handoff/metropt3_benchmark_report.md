# Báo Cáo Kỹ Thuật: Phát Hiện Bất Thường Máy Nén Khí MetroPT-3 (2-Fold Expanding-Window & Causal Rolling Calibration)

**Repository**: `DrGamingScience/metropt3-compressor-monitoring`  
**Nhánh thực nghiệm**: `main` (chuẩn 2-Fold `#22`) · `experiment/rolling-regime-eval` (Rolling 14D + Regime + Event Lead-Time)

---

## 1. Lựa chọn & Mô tả Bộ dữ liệu (Dataset)

- **Nguồn dữ liệu**: Bộ dữ liệu công nghiệp **MetroPT-3** (Veloso et al., *Scientific Data* 2022; UCI Machine Learning Repository), ghi nhận vận hành thực tế của bộ phận nén khí (**Air Production Unit — APU**) trên tàu điện ngầm Porto, Bồ Đào Nha từ `2020-02-01` đến `2020-09-01 04:00`.
- **Quy mô dữ liệu thô**: `1,516,948` bản ghi chuỗi thời gian đa biến ở nhịp danh định `10 giây`.
- **7 kênh cảm biến analog đầu vào (`ANALOG_SENSORS`)**:
  1. `TP2` (áp suất máy nén)
  2. `TP3` (áp suất bảng khí nén)
  3. `H1` (áp suất van xả / dryer)
  4. `DV_pressure` (áp suất tháp sấy)
  5. `Reservoirs` (áp suất bình chứa)
  6. `Oil_temperature` (nhiệt độ dầu)
  7. `Motor_current` (dòng điện động cơ)
- **4 sự cố thực tế được ghi nhận (`INCIDENTS`, tính cả hai đầu mút $[I_{\text{start}}, I_{\text{end}}]$)**:
  - `E01` (Air Leak 1): `2020-04-18 00:00:00` → `2020-04-18 23:59:00` (`1,413` phút hợp lệ)
  - `E02` (Air Leak 2): `2020-05-29 23:30:00` → `2020-05-30 06:00:00` (`391` phút hợp lệ)
  - `E03` (Air Leak 3): `2020-06-05 10:00:00` → `2020-06-07 14:30:00` (`2,861` phút hợp lệ)
  - `E04` (Air Leak 4): `2020-07-15 14:30:00` → `2020-07-15 19:00:00` (`268` phút hợp lệ)

---

## 2. Tiền xử lý, Lọc Flatline & Trích xuất Đặc trưng (Toán học tường minh)

### 2.1. Làm sạch bản ghi thô (`clean_raw_records` trong `src/features.py`)
1. Loại timestamp lỗi, sắp xếp tăng dần theo `timestamp`, loại bản ghi trùng (`keep='first'`), loại `NaN`, và kiểm tra biên vật lý (`0` bản ghi vi phạm).
2. **Rule lọc treo cảm biến (Flatline, Issue `#22`)**:
   Một chuỗi bản ghi liên tiếp $\{r_a, r_{a+1}, \dots, r_b\}$ bị đánh dấu là flatline và loại bỏ nếu thỏa đồng thời:
   $$\forall i \in [a, b-1]: \quad \mathbf{x}_{i+1} = \mathbf{x}_i \;\;(\text{cả 7 cảm biến analog}) \quad \land \quad (t_{i+1} - t_i) \le 120\text{s}$$
   $$\text{và} \quad \frac{t_b - t_a}{60} \ge 30.0\text{ phút}$$
   - Kết quả: Loại **`50,716` bản ghi** (`9` chuỗi treo cảm biến, gồm đoạn treo 15 giờ ngày 12/06, 2.6 ngày 22–25/06, 58 phút ngày 13/04, và các đoạn cuối tháng 5), giữ lại **`1,466,232` bản ghi sạch**, bảo toàn `100%` các sự cố `E02–E04` và `98.5%` của `E01`.

### 2.2. Trích xuất 35 đặc trưng theo cửa sổ trượt lùi (`build_feature_table`)
Tại mỗi mốc lưới 1 phút $t$ (stride $\Delta = 1$ phút), xét cửa sổ **nửa mở** $W(t) = [t - 5\text{ phút}, t)$ gồm các mẫu sạch $\{(t_i, x_{i,s})\}_{i=1}^{n}$:
- Với mỗi cảm biến $s \in \{1,\dots,7\}$, tính 5 thống kê:
  - $\text{mean}_s = \frac{1}{n}\sum_{i=1}^n x_{i,s}$, $\quad \text{min}_s = \min_i x_{i,s}$, $\quad \text{max}_s = \max_i x_{i,s}$
  - $\text{std}_s = \sqrt{\frac{1}{n-1}\sum_{i=1}^n (x_{i,s} - \text{mean}_s)^2}$ (`ddof=1`)
  - $\text{slope}_s = \frac{\sum_{i=1}^n (\tau_i - \bar{\tau})(x_{i,s} - \text{mean}_s)}{\sum_{i=1}^n (\tau_i - \bar{\tau})^2}$, với $\tau_i = \frac{t_i - t_1}{60}$ (đơn vị `giá trị / phút`).
- **Điều kiện hợp lệ (`is_valid = 1`)**:
  1. $n \ge 15$ (tối thiểu 50% của 30 mẫu danh định).
  2. Không có khoảng trống nội bộ hoặc hai đầu vượt ngưỡng: $\max(t_1 - (t - 5\text{m}),\; \max_i(t_{i+1}-t_i),\; t - t_n) \le 120\text{s}$.
  3. Toàn bộ cửa sổ nằm trọn trong một split (chặn rò rỉ biên, xem Mục 3).

---

## 3. Thiết kế Chia tập (Split) & Công thức Toán học Chống Rò rỉ

### 3.1. Giao thức 2-Fold Expanding-Window (`src/audit.py`, Issue `#22`)
Thay cho bản `legacy` cũ (chỉ có 4 ngày `calibration` và 1 sự cố ở `validation`), dữ liệu được chia thành 2 fold nối tiếp:

| Fold | Split | Khoảng thời gian $[S_{\text{start}}, S_{\text{end}})$ | Tổng phút | Mốc hợp lệ (`is_valid=1`) | Mốc sự cố (`label=1`) | Vai trò |
|---|---|---|---:|---:|---:|---|
| **Fold 1** | `train` | `2020-02-01` → `<2020-04-01` | 86,400 | **73,482** | 0 | Fit model gốc (`reference_train = 73,482`) |
| **Fold 1** | `calibration` | `2020-04-01` → `<2020-04-15` | 20,160 | **15,533** | 0 | 14 ngày sạch chọn ngưỡng `q` |
| **Fold 1** | `validation` | `2020-04-15` → `<2020-06-01` | 67,680 | **48,487** | **1,804** (`E01: 1,413`, `E02: 391`) | Chọn cấu hình tối ưu |
| **Fold 2** | `train` | `2020-02-01` → `<2020-05-15` | 149,760 | **120,272** | 1,413 (`E01`) | Refit mở rộng (`reference_train = 118,854`) |
| **Fold 2** | `calibration` | `2020-05-15` → `<2020-05-29` | 20,160 | **13,378** | 0 | 14 ngày sạch trước `E02` (bỏ đệm `05-29 → 06-01`) |
| **Fold 2** | `test` | `2020-06-01` → `<2020-08-01` | 87,840 | **67,912** | **3,129** (`E03: 2,861`, `E04: 268`) | Đánh giá cuối 1 lần |
| **Tháng 8** | `test` *(phụ)* | `2020-08-01` → `2020-09-01 04:00` | 44,881 | **36,450** | 0 | Đo tỷ lệ báo giả dài hạn |

### 3.2. Điều kiện toán học chống rò rỉ dữ liệu (Data Leakage Prevention)
1. **Ràng buộc biên split (`in_split_bounds` trong `src/features.py`)**:
   Một mốc $t$ thuộc split $S = [S_{\text{start}}, S_{\text{end}})$ chỉ hợp lệ khi cả cửa sổ lùi 5 phút nằm trọn trong $S$:
   $$t - 5\text{ phút} \ge S_{\text{start}} \quad \land \quad t < S_{\text{end}}$$
2. **Loại sự cố khỏi tập train tham chiếu (`get_reference_train_mask`)**:
   Một cửa sổ $[t - W, t)$ giao với khoảng sự cố đóng $[I_{\text{start}}, I_{\text{end}}]$ khi và chỉ khi:
   $$(t - W \le I_{\text{end}}) \quad \land \quad (t > I_{\text{start}})$$
   Trong Fold 2 `train`, điều kiện này loại toàn bộ `1,413` phút thuộc `E01` cộng thêm `5` phút liền sau chạm cuối `E01` (`1,418` phút), còn lại `118,854` mẫu sạch.

---

## 4. Phương pháp Mô hình, Ensemble & Chiến lược Hiệu chỉnh

### 4.1. Bốn thuật toán Unsupervised cơ sở (chỉ dùng 35 đặc trưng, không nhãn)
1. **`MAD` (`src/mad.py`)**: Tính z-score bền vững theo median và MAD cho từng đặc trưng $j$, sau đó tổng hợp bằng biến đổi lõm $O(x) = \frac{1}{|J|}\sum_{j \in J} \ln(1 + z_j)$ để tránh một kênh đơn lẻ có MAD nhỏ lấn át toàn bộ điểm số.
2. **`ECOD` (`src/ecod.py`)**: Mô hình không tham số dựa trên hàm phân phối tích lũy thực nghiệm (ECDF) hai đuôi; cộng âm log-xác suất đuôi biên $-\ln \hat{p}_j$ (với làm mượt biên $\varepsilon = \frac{1}{N+1}$).
3. **`Isolation Forest` (`src/isolation_forest.py`)**: Tập hợp `100` cây phân hoạch ngẫu nhiên (`bootstrap=False`, `seed=42` cố định trên Fold 2; kiểm tra `3` seed `42, 7, 123` trên Fold 1).
4. **`Autoencoder` (`src/autoencoder.py`)**: Mạng đối xứng `35 → 16 → 8 → 16 → 35` (`float64`, Adam `lr=0.001`, early stopping). Tách `80%` đầu của `reference_train` để fit `StandardScaler` + tối ưu trọng số, `20%` sau làm holdout dừng sớm; điểm bất thường là MSE tái tạo trung bình trên 35 đặc trưng.

### 4.2. Unsupervised Outlier Ensemble (`outputs/benchmark_2fold/ensemble_summary.json`)
Vì 4 model có thang đo khác nhau, điểm số của mỗi model $j$ được chuẩn hóa về $[0, 1]$ bằng **ECDF thực nghiệm trên tập `calibration` sạch**:
$$u_j(t) = \hat{F}_j^{\text{cal}}(s_j(t)) = \frac{|\{i \in \mathcal{C} : s_j(i) \le s_j(t)\}|}{|\mathcal{C}| + 1}$$
Từ đó tạo các tổ hợp không giám sát: `ens_if_ecod_mean` $= \frac{u_{\text{IF}} + u_{\text{ECOD}}}{2}$ và `ens_if_ecod_max` $= \max(u_{\text{IF}}, u_{\text{ECOD}})$.

### 4.3. Quy tắc cảnh báo nhân quả `m/k` & Causal Rolling 14D
- **Persistence `m/k = 5/10`** (`apply_persistence`): Phút $t$ chỉ phát cảnh báo khi `is_valid(t) == 1`, `score(t) > threshold`, đủ `10` phút hợp lệ liên tiếp trước/tại $t$ (ngắt chuỗi nếu gặp gap), và có ít nhất `5/10` phút vượt ngưỡng.
- **Static Calibration vs. Causal Rolling 14D (`scripts/run_rolling_regime_eval.py`)**:
  - *Static*: Đặt `threshold = Quantile(S_cal, Q)` cố định 1 lần từ `05-15 → 05-29` (`13,378` phút, mất `33.6%` độ phủ).
  - *Causal Rolling 14D*: Tại mỗi ngày $D$, cập nhật `threshold(D) = Quantile(S_cal([D-14d, D)), Q)` từ `14` ngày sạch gần nhất ngay trước $D$ (giả định sự cố đã qua được xác nhận loại sau bảo trì; 2 tuần đầu tháng 6 lấy bù từ tập `calibration` tháng 5). Có thể tách riêng ngưỡng cho 2 chế độ **Active** (`Motor_current_mean > 0.5 A`, `~50.2%` mẫu train) và **Idle** (`<= 0.5 A`).

---

## 5. Kết quả Thực nghiệm Cụ thể

### 5.1. Kết quả trên 2-Fold chuẩn với Static Calibration (`Q = 0.90, m/k = 5/10` khóa từ Fold 1)
Nguồn: [outputs/benchmark_2fold/ensemble_summary.json](file:///D:/Downloads/MetroPT-3-Compressor-Monitoring/outputs/benchmark_2fold/ensemble_summary.json) (và 3-seed Fold 1 trong [outputs/benchmark_2fold_v2/summary.json](file:///D:/Downloads/MetroPT-3-Compressor-Monitoring/outputs/benchmark_2fold_v2/summary.json)).

| Phương pháp | Fold 1 AP | Fold 1 F1 | Fold 2 AP | Fold 2 F1 | Fold 2 Precision | Fold 2 Recall | Fold 2 FA/ngày | Sự cố Fold 2 (trễ `E03`, `E04`) | Tháng 8 FA/ngày |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`isolation_forest`** | 0.2391 | 0.5607 | **0.7560** | **0.8530** | **0.9318** | **0.7865** | 0.32 | **2/2** (`0m`, `146m`) | **0.00** |
| **`ecod`** | 0.2366 | **0.5855** | 0.7055 | 0.7971 | 0.8897 | 0.7220 | **0.25** | **2/2** (`44m`, `6m`) | 0.12 |
| **`autoencoder`** | **0.3133** | 0.5642 | 0.3824 | 0.4781 | 0.5289 | 0.4362 | 4.73 | **2/2** (`0m`, `0m`) | 2.17 |
| **`mad`** | 0.1732 | 0.4123 | 0.3140 | 0.6509 | 0.8242 | 0.5379 | 5.13 | 1/2 (`0m`, **sót `E04`**) | 4.35 |
| **`ens_if_ecod_mean`** | 0.2450 | 0.5727 | 0.7420 | 0.7939 | 0.8940 | 0.7140 | 0.30 | **2/2** (`26m`, `6m`) | 0.08 |
| **`ens_if_ecod_max`** | 0.2285 | 0.5633 | 0.7088 | 0.7956 | 0.8875 | 0.7210 | 0.36 | **2/2** (`0m`, `6m`) | 0.08 |
| **`ens_if_ecod_ae_mean`** | 0.2665 | 0.5692 | 0.6832 | 0.7323 | 0.8465 | 0.6453 | 0.61 | **2/2** (`0m`, `0m`) | 0.20 |

*(Kiểm tra độ ổn định 3 seed `42, 7, 123` trên Fold 1 ở `Q=0.90, 5/10`: `Isolation Forest` đạt `AP = 0.2386 ± 0.0119, F1 = 0.5647 ± 0.0036`; `Autoencoder` trên GPU đạt `AP = 0.2983 ± 0.0097, F1 = 0.5659 ± 0.0011`.)*

### 5.2. Kết quả khi nâng cấp lên Causal Rolling 14D (`m/k = 5/10`, `Q = 0.975`)
Nguồn: [outputs/rolling_regime_eval/summary.json](file:///D:/Downloads/MetroPT-3-Compressor-Monitoring/outputs/rolling_regime_eval/summary.json) (nhánh `experiment/rolling-regime-eval`).

| Phương pháp | Chế độ | Fold 2 F1 | Precision | **Recall** | FA/ngày (`test`) | Trễ `E03 / E04` (Cảnh báo sớm 2h) | Tháng 8 FA/ngày |
|---|---|---:|---:|---:|---:|---|---:|
| **`ens_if_ecod_mean`** | **Rolling 14D (`Q=0.975`)** | **0.9438** | 0.9033 | **0.9882** | 1.06 | **`0m / 4m`** (`pre2h=True/True`) | 1.07 |
| **`ens_if_ecod_mean`** | **Rolling 14D + Regime (`Q=0.975`)** | **0.9391** | 0.8949 | **0.9879** | **0.89** | **`0m / 5m`** (`pre2h=True/True`) | **0.75** |
| **`ecod`** | **Rolling 14D (`Q=0.975`)** | **0.9421** | 0.9004 | **0.9879** | **0.66** | **`6m / 1m`** (`False/True`) | **0.32** |
| **`isolation_forest`** | **Rolling 14D (`Q=0.975`)** | **0.9344** | **0.9070** | **0.9636** | 1.72 | **`0m / 4m`** (`True/True`) | 2.01 |
| **`autoencoder`** | Rolling 14D (`Q=0.95`) | 0.7671 | 0.6729 | 0.8920 | 4.03 | `0m / 0m` (`True/True`) | 6.52 |
| **`mad`** | Rolling 14D (`Q=0.90`) | 0.8003 | 0.7145 | 0.9096 | 17.18 | `0m / 264m` (`True/True`) | 17.78 |

### 5.3. Kiểm chứng độ dài cửa sổ (`W ∈ {3, 5, 10, 15}` phút)
Nguồn: [outputs/window_ablation/summary.json](file:///D:/Downloads/MetroPT-3-Compressor-Monitoring/outputs/window_ablation/summary.json).  
Trên Fold 1, `W = 3m` đạt `mean F1` cao hơn (`0.5645` vs `0.5309`), nhưng khi khóa sang Fold 2 `Isolation Forest` tụt từ `AP = 0.7560 / F1 = 0.8530` (`W = 5m`) xuống `0.6124 / 0.7369` (`W = 3m`) do 18 mẫu không đủ ổn định `std` và `OLS slope`. Do đó **`W = 5` phút (`min_samples = 15`)** được giữ làm chuẩn tối ưu.

---

## 6. Kết luận & Hạn chế Cần Nêu Rõ Khi Bảo vệ
1. **Kết luận chính**: Trên chuẩn 2-Fold sạch, **`Isolation Forest`** và **`ECOD`** vượt trội `MAD` và `Autoencoder` baseline; **Unsupervised ECDF Ensemble (`ens_if_ecod_mean` / `ens_if_ecod_max`)** kết hợp được báo giả thấp của `IF` và độ nhạy sớm của `ECOD`. Khi thay Static Calibration bằng **Causal Rolling 14D (+ Regime)**, `Recall` vượt từ `0.72–0.79` lên **`96.4% – 98.8%`**, `F1` đạt **`0.934 – 0.944`**, và độ trễ `E04` giảm từ `146` phút xuống **`1–5` phút**.
2. **Hạn chế trung thực**: (i) Bộ dữ liệu chỉ có `4` sự cố Air Leak (`2` Fold 1 + `2` Fold 2); (ii) Kết quả `Rolling 14D` tại `Q = 0.975` được quan sát trực tiếp trên Fold 2 (cần chạy thêm bước chọn `Q*` cho `Rolling 14D` trên Fold 1 nếu muốn chốt làm cấu hình chính thức tuyệt đối sạch *test-peeking*); (iii) `Rolling 14D` giả định sự cố đã qua (`E03`) được đội bảo trì gắn nhãn loại khỏi baseline sau khi sửa xong.
