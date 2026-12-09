# Bảng đặc trưng cảm biến theo phút MetroPT-3 (#3 & #22)

**Issues**: [#3 Build the per-minute sensor feature table](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/3) · [#22 Upgrade to 2-fold expanding-window split and flatline cleaning rule](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/22)  
**Phụ trách**: `Linh126-minari` (Linh) · `DrGamingScience` (Hiếu)  
**Lệnh tái lập (2-Fold Expanding-Window chuẩn cho #24 và #9)**:
```bash
python scripts/build_features.py --protocol all-folds
```

---

## 1. Cấu hình trích xuất đặc trưng & Rule lọc Flatline

- **Cửa sổ trượt lùi**: `[t - 5 phút, t)` (nửa mở, không rò rỉ tương lai tại hoặc sau `t`)
- **Bước trượt (stride)**: `1 phút`
- **Số mẫu tối thiểu (`min_samples`)**: `15` mẫu hợp lệ trong cửa sổ 5 phút (≥ 50% của 30 mẫu danh định ở nhịp 10 giây)
- **Ngưỡng loại khoảng trống (`max_gap_seconds`)**: `120.0 giây` (áp dụng cho cả khoảng trống nội bộ và khoảng trống hai đầu cửa sổ)
- **Rule lọc flatline (`flatline_min_minutes = 30.0`)**:
  - Định nghĩa chuỗi flatline: chuỗi bản ghi liên tiếp có **cả 7 cảm biến analog giữ nguyên giá trị hoàn toàn giống nhau**, ngắt chuỗi khi khoảng cách thời gian `dt > 120s`.
  - **Kết quả audit trên toàn bộ 1,516,948 bản ghi thô**:
    - Vận hành bình thường (`< 5 phút`): độ dài trùng lớn nhất chỉ là **10 giây (`0.167 phút`)**; có **0 chuỗi** trong khoảng `[1, 5)` phút.
    - Treo cảm biến thực sự: có **10 chuỗi** $\ge 5$ phút, trong đó **9 chuỗi $\ge 30$ phút** (tổng `50,716` bản ghi = `3.34%` dữ liệu thô), bao gồm đoạn treo 15 giờ ngày **12/06** (`2020-06-12 02:01:46 → 17:06:06`, `904.33 phút`), đoạn treo 2.6 ngày (`2020-06-22 → 2020-06-25`, `3,722.40 phút`), đoạn treo 58 phút trong Fold 1 calibration (`2020-04-13`), và các đoạn treo cuối tháng 5 trong Fold 2 calibration (`2020-05-26 → 05-28`).
    - **Kiểm chứng không cắt mất `E01–E04`**: `E02`, `E03`, `E04` mất **0 phút** (`391`, `2,861`, `268` phút hợp lệ). Với `E01`, đoạn treo DAQ kéo dài từ `2020-04-17 09:20:33` đến `2020-04-18 00:18:07` (cảm biến kẹt cứng ở `Oil_temperature=49.45°C, Motor_current=0.04A` trước khi sự cố xảy ra) chỉ loại đúng 18 phút kẹt đầu ngày, giữ nguyên **1,413 phút** (`98.5%`) của `E01`.
- **35 cột đặc trưng theo đúng thứ tự `#1`**: `TP2_mean`, `TP2_std`, `TP2_min`, `TP2_max`, `TP2_slope`, `TP3_mean`, `TP3_std`, `TP3_min`, `TP3_max`, `TP3_slope`, `H1_mean`, `H1_std`, `H1_min`, `H1_max`, `H1_slope`, `DV_pressure_mean`, `DV_pressure_std`, `DV_pressure_min`, `DV_pressure_max`, `DV_pressure_slope`, `Reservoirs_mean`, `Reservoirs_std`, `Reservoirs_min`, `Reservoirs_max`, `Reservoirs_slope`, `Oil_temperature_mean`, `Oil_temperature_std`, `Oil_temperature_min`, `Oil_temperature_max`, `Oil_temperature_slope`, `Motor_current_mean`, `Motor_current_std`, `Motor_current_min`, `Motor_current_max`, `Motor_current_slope`

---

## 2. Kết quả làm sạch bản ghi thô (chung cho Fold 1 & Fold 2)

| Hạng mục | Số bản ghi |
|---|---:|
| Tổng bản ghi thô ban đầu | 1,516,948 |
| Loại bỏ do timestamp lỗi / trùng / `NaN` / ngoài biên vật lý | 0 |
| Loại bỏ do flatline (`>= 30.0 phút`, 9 chuỗi treo cảm biến) | 50,716 |
| **Bản ghi sạch đưa vào trích xuất** | **1,466,232** |

---

## 3. Thống kê mốc thời gian hợp lệ (2-Fold Expanding-Window)

### Fold 1 (`data/processed/fold1/` — Validation: `E01 + E02`)

| Tập (`split`) | Khoảng thời gian | Tổng phút timeline | Mốc hợp lệ (`is_valid=1`) | Mốc bị loại (`is_valid=0`) | Mốc sự cố hợp lệ (`label=1`) |
|---|---|---:|---:|---:|---:|
| `train` | `2020-02-01 → <2020-04-01` | 86,400 | 73,482 | 12,918 | 0 |
| `calibration` | `2020-04-01 → <2020-04-15` | 20,160 | 15,533 | 4,627 | 0 |
| `validation` | `2020-04-15 → <2020-06-01` | 67,680 | 48,487 | 19,193 | 1,804 |
| **Tổng Fold 1** | | **174,240** | **137,502** | **36,738** | **1,804** |

- **Train tham chiếu Fold 1 (`train_reference_features.csv`)**: `73,482` mốc (sạch tự nhiên, 0 mốc giao sự cố).

### Fold 2 (`data/processed/fold2/` — Final Test: `E03 + E04`)

| Tập (`split`) | Khoảng thời gian | Tổng phút timeline | Mốc hợp lệ (`is_valid=1`) | Mốc bị loại (`is_valid=0`) | Mốc sự cố hợp lệ (`label=1`) |
|---|---|---:|---:|---:|---:|
| `train` | `2020-02-01 → <2020-05-15` | 149,760 | 120,272 | 29,488 | 1,413 |
| `calibration` | `2020-05-15 → <2020-05-29` | 20,160 | 13,378 | 6,782 | 0 |
| `test` | `2020-06-01 → <2020-08-01` | 87,840 | 67,912 | 19,928 | 3,129 |
| **Tổng Fold 2** | | **257,760** | **201,562** | **56,198** | **4,542** |

- **Train tham chiếu Fold 2 (`train_reference_features.csv`)**: `118,854` mốc (loại `1,413` mốc `label=1` của `E01` + `5` mốc cửa sổ 5 phút chạm cuối `E01`).
- Đoạn đệm `2020-05-29 00:00 → <2020-06-01 00:00` chứa `E02` bị loại khỏi Fold 2.

### Báo cáo phụ tháng 8 (`data/processed/fold2_aug_stability/`)

| Tập (`split`) | Khoảng thời gian | Tổng phút timeline | Mốc hợp lệ (`is_valid=1`) | Mốc bị loại (`is_valid=0`) | Mốc sự cố hợp lệ (`label=1`) |
|---|---|---:|---:|---:|---:|
| `test` | `2020-08-01 → 2020-09-01 04:00` | 44,881 | 36,450 | 8,431 | 0 |

---

## 4. Checksum SHA256 bàn giao dữ liệu cho #24 (LF `\n`)

| Thư mục | Tệp | SHA256 |
|---|---|---|
| `data/processed/fold1/` | `features.csv` | `67f7e78e42a0a6d19e55d62147183ef81e84d8a063242978e596cd8bc612e91e` |
| `data/processed/fold1/` | `timeline.csv` | `9545c0ca05f917bba1523268056710eb038dd09c5befd38b6d06249ce0a5f679` |
| `data/processed/fold1/` | `train_reference_features.csv` | `e9e911c89ac8cc5864a2fb09555107d91872ade68f1376baa07663c8e0ce7ea8` |
| `data/processed/fold2/` | `features.csv` | `5ba2564d5f070070233c3e7f25e68d78f803252403e3a9bdfa30f47f73d631a5` |
| `data/processed/fold2/` | `timeline.csv` | `23072d78c9806ae3dc20e4f513440515848c692c59355fc5ec9aa61675c416eb` |
| `data/processed/fold2/` | `train_reference_features.csv` | `78acffe42c1cf4eb5e45f93bcd40c86120223c1a076da561b741fb8036af229b` |
| `data/processed/fold2_aug_stability/` | `features.csv` | `6b53f45ac903ca7d96ce311985b5d3b328002cfce5890a6f799607b2aedef9d8` |
| `data/processed/fold2_aug_stability/` | `timeline.csv` | `429ba1aae57ce5dd5df2474a261ba782b2a1f81ab1f47021a35006c7bd9b2921` |
| `data/processed/fold2_aug_stability/` | `train_reference_features.csv` | `e2412bf4c9b897d3b0ae7fb2d341c09ccd1704f2e2223c6cedee1595a1f9db40` |
