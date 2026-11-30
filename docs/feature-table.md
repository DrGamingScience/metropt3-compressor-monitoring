# Bảng đặc trưng cảm biến theo phút MetroPT-3 (Issue #3)

**Issue**: [#3 Build the per-minute sensor feature table](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/3)  
**Phụ trách**: `Linh126-minari` (Linh)  
**Lệnh tái lập**:
```bash
python scripts/build_features.py
```

---

## 1. Cấu hình trích xuất đặc trưng

- **Cửa sổ trượt lùi**: `[t - 5 phút, t)` (nửa mở, không rò rỉ tương lai tại hoặc sau `t`)
- **Bước trượt (stride)**: `1 phút`
- **Số mẫu tối thiểu (`min_samples`)**: `15` mẫu hợp lệ trong cửa sổ 5 phút (≥ 50% của 30 mẫu danh định ở nhịp 10 giây)
- **Ngưỡng loại khoảng trống (`max_gap_seconds`)**: `120.0 giây` (áp dụng cho cả khoảng trống nội bộ giữa 2 mẫu liên tiếp và khoảng trống ở hai đầu cửa sổ)
- **Điều kiện suy biến**: Loại bỏ cửa sổ có `n < 2`, độ rộng thời gian bằng 0 (`ss_x <= 0`), hoặc bất kỳ đặc trưng nào không hữu hạn (`NaN`/`Inf`).
- **Quy ước tính toán**:
  - `std`: độ lệch chuẩn mẫu (`ddof=1`)
  - `slope`: độ dốc hồi quy tuyến tính OLS theo thời gian đo thực tế, đơn vị `giá trị / phút`
  - **35 cột đặc trưng theo đúng thứ tự `#1`**: `TP2_mean`, `TP2_std`, `TP2_min`, `TP2_max`, `TP2_slope`, `TP3_mean`, `TP3_std`, `TP3_min`, `TP3_max`, `TP3_slope`, `H1_mean`, `H1_std`, `H1_min`, `H1_max`, `H1_slope`, `DV_pressure_mean`, `DV_pressure_std`, `DV_pressure_min`, `DV_pressure_max`, `DV_pressure_slope`, `Reservoirs_mean`, `Reservoirs_std`, `Reservoirs_min`, `Reservoirs_max`, `Reservoirs_slope`, `Oil_temperature_mean`, `Oil_temperature_std`, `Oil_temperature_min`, `Oil_temperature_max`, `Oil_temperature_slope`, `Motor_current_mean`, `Motor_current_std`, `Motor_current_min`, `Motor_current_max`, `Motor_current_slope`

---

## 2. Kết quả làm sạch bản ghi thô (áp dụng từ #2)

| Hạng mục | Số bản ghi |
|---|---:|
| Tổng bản ghi thô ban đầu | 1,516,948 |
| Loại bỏ do timestamp lỗi | 0 |
| Loại bỏ do timestamp trùng lặp (`keep='first'`) | 0 |
| Loại bỏ do khuyết giá trị (`NaN` trên 7 cảm biến) | 0 |
| Loại bỏ do lỗi vật lý ngoài cận | 0 |
| **Bản ghi sạch đưa vào trích xuất** | **1,516,948** |

---

## 3. Thống kê mốc thời gian hợp lệ theo từng tập

| Tập (`split`) | Tổng số phút timeline | Số mốc hợp lệ (`is_valid=1`) | Số mốc bị loại (`is_valid=0`) | Tỷ lệ hợp lệ | Số mốc sự cố hợp lệ (`label=1`) |
|---|---:|---:|---:|---:|---:|
| `train` | 174,240 | 142,197 | 32,043 | 81.61% | 1,825 |
| `calibration` | 5,760 | 5,005 | 755 | 86.89% | 0 |
| `validation` | 37,440 | 31,542 | 5,898 | 84.25% | 2,861 |
| `test` | 89,521 | 73,318 | 16,203 | 81.90% | 268 |

- **Tổng số phút trên `timeline.csv`**: `306,961`
- **Tổng số mốc hợp lệ trên `features.csv`**: `252,062`
- **Số mốc tập Train tham chiếu (`train_reference_features.csv`)**: `140,362`
- **Số mốc hợp lệ thuộc `train` bị loại do giao `E01` hoặc `E02`**: `1,835` (bao gồm cả các phút sự cố `label=1` và các phút liền sau có cửa sổ `[t - 5 phút, t)` còn chạm vào khoảng sự cố)

---

## 4. Đầu ra bàn giao cho #4–#9

Các tệp đầu ra mặc định được ghi tại `data/processed/` (không commit dữ liệu lớn lên Git):

1. `data/processed/features.csv`: `timestamp` (`YYYY-MM-DDTHH:MM:SS`, tăng dần) + 35 cột đặc trưng cho mọi mốc `is_valid=1`.
2. `data/processed/timeline.csv`: `timestamp,split,is_valid,label,event_id` cho toàn bộ lưới 1 phút (giữ lại mốc bị loại với `is_valid=0`).
3. `data/processed/train_reference_features.csv`: Tập con của `features.csv` chỉ chứa các mốc `train` hợp lệ, `label=0`, và cửa sổ 5 phút không giao `E01`/`E02` — dùng chung để fit cả 4 mô hình (`#4`–`#7`).
4. `data/processed/feature_summary.json`: Metadata JSON ghi lại cấu hình và số lượng mốc của lần chạy.
