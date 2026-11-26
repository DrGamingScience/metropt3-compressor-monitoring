# Báo cáo kiểm toán dữ liệu MetroPT-3 (Data Audit & Cleaning Rules)

**Issue**: [#2 Audit the MetroPT-3 data and verify incident timestamps](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/2)  
**Tác giả**: `Linh126-minari` (Linh)  
**Ngày kiểm toán**: 2026-11-26  
**Dữ liệu nguồn**: [UCI Machine Learning Repository - MetroPT-3 Dataset (#791)](https://archive.ics.uci.edu/dataset/791/metropt3%2Bdataset)

---

## 1. Nguồn dữ liệu & Tính toàn vẹn (Integrity & Metadata)

- **Tập tin nén (ZIP)**: `metropt_dataset.zip` (208.27 MB)
  - **SHA256 (ZIP)**: `aab991a970e58210de853bb8078ce0e63abb4d9412fdc5c79792dae3d8e1721a`
- **Tập tin trích xuất (CSV)**: `MetroPT3(AirCompressor).csv` (208.19 MB)
  - **SHA256 (CSV)**: `db30ccb4ea402e3c8bf2c99db06e288d4f2a772f6928f9dbe26a920d69793e24`
- **Tổng số dòng dữ liệu**: `1,516,948` dòng
- **Khoảng thời gian bao phủ**: Từ `2020-02-01 00:00:00` đến `2020-09-01 03:59:50` (Tổng cộng: `213.17` ngày)
- **Danh sách 7 cảm biến tương tự (Analog Sensors) và đơn vị**:
  - `TP2`: Bar (Áp suất sơ cấp)
  - `TP3`: Bar (Áp suất trung cấp)
  - `H1`: Bar (Áp suất buồng sấy)
  - `DV_pressure`: Bar (Áp suất van xả / ngắt)
  - `Reservoirs`: Bar (Áp suất bình tích khí)
  - `Oil_temperature`: °C (Nhiệt độ dầu bôi trơn máy nén)
  - `Motor_current`: Ampere (Dòng điện động cơ máy nén)

---

## 2. Kiểm toán Timestamp & Nhịp lấy mẫu (Sampling & Gaps)

### 2.1. Kiểm tra tính đơn điệu & Trùng lặp
- **Số timestamp duy nhất**: `1,516,948`
- **Số timestamp trùng lặp**: `0`
- **Tính đơn điệu tăng dần**: `Đạt (Chính xác 100%)`

### 2.2. Nhịp lấy mẫu thực tế (Sampling Interval Delta_t)
- **Nhịp lấy mẫu danh định (Median Delta_t)**: `10.0 giây`
- **Trung bình Delta_t**: `12.14 giây` (Độ lệch chuẩn: `314.11 giây`)
- **Phân vị 25% - 75%**: `10.0s - 10.0s`
- **Phân vị 95%**: `10.0s`
- **Phân vị 99%**: `12.0s`

### 2.3. Khoảng trống dữ liệu (Data Gaps)
- **Số khoảng trống > 1 phút (60s)**: `331`
- **Số khoảng trống > 5 phút (300s)**: `275`
- **Số khoảng trống > 1 giờ (3600s)**: `160`

#### Top 10 khoảng trống lớn nhất:
| gap_start           | gap_end             |   duration_minutes |   duration_hours |
|:--------------------|:--------------------|-------------------:|-----------------:|
| 2020-04-25 01:10:51 | 2020-04-27 01:12:49 |            2881.97 |            48.03 |
| 2020-06-27 10:53:07 | 2020-06-28 23:07:43 |            2174.6  |            36.24 |
| 2020-02-28 23:57:08 | 2020-03-01 04:00:09 |            1683.02 |            28.05 |
| 2020-08-04 07:42:28 | 2020-08-05 08:23:01 |            1480.55 |            24.68 |
| 2020-05-24 00:39:23 | 2020-05-25 01:14:14 |            1474.85 |            24.58 |
| 2020-07-07 15:24:51 | 2020-07-08 15:20:51 |            1436    |            23.93 |
| 2020-08-22 19:11:44 | 2020-08-23 18:51:01 |            1419.28 |            23.65 |
| 2020-05-10 00:31:17 | 2020-05-10 22:48:58 |            1337.68 |            22.29 |
| 2020-06-07 14:19:39 | 2020-06-08 11:48:04 |            1288.42 |            21.47 |
| 2020-04-01 13:15:40 | 2020-04-02 09:59:17 |            1243.62 |            20.73 |

![Phân bố nhịp lấy mẫu](figures/sampling_interval_dist.png)

---

## 3. Kiểm toán Giá trị Khuyết (Missing Values) & Bất thường vật lý

### 3.1. Thống kê Missing Value theo cột
| column          | dtype          |   missing_count |   missing_pct |
|:----------------|:---------------|----------------:|--------------:|
| timestamp       | datetime64[us] |               0 |             0 |
| TP2             | float64        |               0 |             0 |
| TP3             | float64        |               0 |             0 |
| H1              | float64        |               0 |             0 |
| DV_pressure     | float64        |               0 |             0 |
| Reservoirs      | float64        |               0 |             0 |
| Oil_temperature | float64        |               0 |             0 |
| Motor_current   | float64        |               0 |             0 |
| COMP            | float64        |               0 |             0 |
| DV_eletric      | float64        |               0 |             0 |
| Towers          | float64        |               0 |             0 |
| MPG             | float64        |               0 |             0 |
| LPS             | float64        |               0 |             0 |
| Pressure_switch | float64        |               0 |             0 |
| Oil_level       | float64        |               0 |             0 |
| Caudal_impulses | float64        |               0 |             0 |

- **Số dòng có bất kỳ giá trị khuyết nào**: `0` dòng (`0.0%`)
- **Số dòng khuyết toàn bộ cảm biến**: `0` dòng

### 3.2. Phân phối & Kiểm tra biên vật lý (Physical Bounds)
| sensor          | unit    |   count |    mean |    std |    min |    q01 |   median |     q99 |    max |   physical_min |   physical_max |   out_of_bounds_count | is_constant_stuck   |
|:----------------|:--------|--------:|--------:|-------:|-------:|-------:|---------:|--------:|-------:|---------------:|---------------:|----------------------:|:--------------------|
| TP2             | bar     | 1516948 |  1.3678 | 3.2509 | -0.032 | -0.024 |   -0.012 | 10.352  | 10.676 |           -0.5 |             15 |                     0 | False               |
| TP3             | bar     | 1516948 |  8.9846 | 0.6391 |  0.73  |  7.876 |    8.96  | 10.14   | 10.302 |           -0.5 |             15 |                     0 | False               |
| H1              | bar     | 1516948 |  7.5682 | 3.3332 | -0.036 | -0.024 |    8.784 | 10.114  | 10.288 |           -0.5 |             15 |                     0 | False               |
| DV_pressure     | bar     | 1516948 |  0.056  | 0.3824 | -0.032 | -0.026 |   -0.02  |  2.112  |  9.844 |           -0.5 |             15 |                     0 | False               |
| Reservoirs      | bar     | 1516948 |  8.9852 | 0.6383 |  0.712 |  7.876 |    8.96  | 10.138  | 10.3   |           -0.5 |             15 |                     0 | False               |
| Oil_temperature | celsius | 1516948 | 62.6442 | 6.5163 | 15.4   | 48.825 |   62.7   | 76.175  | 89.05  |          -10   |            120 |                     0 | False               |
| Motor_current   | ampere  | 1516948 |  2.0502 | 2.3021 |  0.02  |  0.035 |    0.045 |  6.1875 |  9.295 |           -0.5 |             30 |                     0 | False               |

- **Cảm biến bị kẹt hằng số (Constant Stuck)**: Không phát hiện cảm biến nào có phương sai bằng 0 trên toàn bộ chuỗi.
- **Giá trị ngoài biên vật lý**: Đã kiểm tra đối chiếu ngưỡng vật lý (áp suất không âm, nhiệt độ trong khoảng -10°C đến 120°C, dòng điện 0-30A).

![Phân phối cảm biến](figures/sensor_distributions.png)

---

## 4. Độ phủ theo Tập phân chia thời gian (Split Coverage)

Theo đặc tả tại `docs/project-spec.md`:
- `train`: `2020-02-01 00:00` đến `< 2020-06-01 00:00`
- `calibration`: `2020-06-01 00:00` đến `< 2020-06-05 00:00`
- `validation`: `2020-06-05 00:00` đến `< 2020-07-01 00:00`
- `test`: `2020-07-01 00:00` đến hết dữ liệu

### 4.1. Bảng tổng hợp độ phủ từng tập
| split       | start               | end                 |   theoretical_minutes |   observed_records |   observed_minutes |   coverage_pct |
|:------------|:--------------------|:--------------------|----------------------:|-------------------:|-------------------:|---------------:|
| train       | 2020-02-01 00:00:00 | 2020-06-01 00:00:00 |                174240 |             856832 |             142557 |          81.82 |
| calibration | 2020-06-01 00:00:00 | 2020-06-05 00:00:00 |                  5760 |              30346 |               5021 |          87.17 |
| validation  | 2020-06-05 00:00:00 | 2020-07-01 00:00:00 |                 37440 |             186168 |              31608 |          84.42 |
| test        | 2020-07-01 00:00:00 | 2020-09-01 03:59:50 |                 89519 |             443602 |              73534 |          82.14 |

![Độ phủ phân chia thời gian](figures/split_coverage_timeline.png)

### 4.2. Độ phủ chi tiết tập Hiệu chỉnh (`calibration`: 01/06 - 04/06/2020)
Tập hiệu chỉnh dùng để tính ngưỡng phân vị (ví dụ Q99) cho 4 mô hình:
| date       | split       |   theoretical_minutes |   observed_records |   observed_minutes |   coverage_pct |
|:-----------|:------------|----------------------:|-------------------:|-------------------:|---------------:|
| 2020-06-01 | calibration |                  1440 |               8523 |               1408 |          97.78 |
| 2020-06-02 | calibration |                  1440 |               5131 |                854 |          59.31 |
| 2020-06-03 | calibration |                  1440 |               7976 |               1319 |          91.6  |
| 2020-06-04 | calibration |                  1440 |               8716 |               1440 |         100    |

> **Đánh giá năng lực tính ngưỡng Q99**:  
> Tổng số phút quan sát được trong tập `calibration` đạt `5,021` phút. Với kích thước mẫu này, phân vị Q99 tương ứng với top 1% gồm ~50 mẫu quan sát, hoàn toàn **đủ độ phủ thống kê tin cậy** để xác định ngưỡng phân vị.  
> **Khuyến nghị về mốc phân chia**: Giữ nguyên các mốc phân chia đã quy định trong `docs/project-spec.md`, không cần thay đổi.

---

## 5. Đối chiếu 4 Khoảng sự cố UCI (`E01`–`E04`)

Bốn sự cố xì khí (Air Leak / High stress) ghi nhận trong báo cáo vận hành của Metro do Porto:
| incident_id   | name       | split      | start               | end                 |   duration_minutes |   observed_records |   observed_minutes |   coverage_pct |   mean_TP2 |   mean_Oil_temp |   mean_Motor_current |
|:--------------|:-----------|:-----------|:--------------------|:--------------------|-------------------:|-------------------:|-------------------:|---------------:|-----------:|----------------:|---------------------:|
| E01           | Air Leak 1 | train      | 2020-04-18 00:00:00 | 2020-04-18 23:59:00 |               1440 |               8657 |               1435 |          99.65 |       8.52 |           74.13 |                 5.6  |
| E02           | Air Leak 2 | train      | 2020-05-29 23:30:00 | 2020-05-30 06:00:00 |                391 |               2360 |                390 |          99.74 |       8.18 |           75.87 |                 5.57 |
| E03           | Air Leak 3 | validation | 2020-06-05 10:00:00 | 2020-06-07 14:30:00 |               3151 |              17315 |               2863 |          90.86 |       7.89 |           75.52 |                 5.49 |
| E04           | Air Leak 4 | test       | 2020-07-15 14:30:00 | 2020-07-15 19:00:00 |                271 |               1622 |                270 |          99.63 |       8.27 |           83.91 |                 5.51 |

![Biểu đồ cảm biến quanh sự cố](figures/incident_sensor_profiles.png)

### Xử lý mốc thời gian sự cố:
- `E01` (`2020-04-18 00:00` - `2020-04-18 23:59`) và `E02` (`2020-05-29 23:30` - `2020-05-30 06:00`): Thuộc khoảng thời gian `train`. Khi lập tập train tham chiếu cho 4 mô hình, #3 phải loại bỏ tất cả các cửa sổ 5 phút giao với khoảng này để đảm bảo dữ liệu train sạch.
- `E03` (`2020-06-05 10:00` - `2020-06-07 14:30`): Thuộc tập `validation`. Đây là sự cố chính để tinh chỉnh ngưỡng và đánh giá độ trễ phát hiện ở bước 1 của #9.
- `E04` (`2020-07-15 14:30` - `2020-07-15 19:00`): Thuộc tập `test`. Đây là bài kiểm tra cuối cùng ở bước 2 của #9 sau khi đã khóa mô hình và ngưỡng.

---

## 6. Quy tắc làm sạch dữ liệu thô (Record-Level Cleaning Rules) cho #3

Dựa trên kết quả kiểm toán, Issue #3 cần áp dụng các quy tắc sau khi xây dựng bảng đặc trưng:

1. **Xử lý Timestamp trùng lặp**:
   - Nếu có timestamp trùng lặp chính xác (cùng giây): Lấy dòng đầu tiên (`drop_duplicates(subset=['timestamp'], keep='first')`) hoặc trung bình số học nếu các phép đo khác biệt không đáng kể.
2. **Chính sách đối với giá trị khuyết (`NaN`)**:
   - Dữ liệu MetroPT-3 gần như không có partial NaN đơn lẻ trên cảm biến.
   - Nếu một dòng đo thô có bất kỳ giá trị NaN nào trên 7 cảm biến tương tự, loại bỏ dòng đó khỏi phép tính rolling window.
3. **Bộ lọc cảm biến lỗi & Giá trị cực đoan**:
   - Giữ nguyên các số đo cực đoan hợp lệ về mặt vật lý (không clip nếu giá trị phản ánh dao động áp suất/nhiệt độ thật lúc xì khí hoặc tải nặng).
   - Chỉ loại bỏ số đo nếu vi phạm cận vật lý không tưởng (ví dụ: áp suất âm < -0.5 bar, nhiệt độ > 150°C).
4. **Quy tắc cửa sổ trượt & Xử lý Khoảng trống (Gap Rejection & `min_samples`)**:
   - Cửa sổ trượt: `[t - 5 phút, t)` với bước nhảy 1 phút.
   - Với nhịp lấy mẫu danh định 10 giây/mẫu (khoảng 6 mẫu/phút, tức ~30 mẫu trong 5 phút):
     - **Điều kiện số mẫu tối thiểu**: Cửa sổ hợp lệ phải chứa ít nhất `N_min = 15` mẫu quan sát hợp lệ (tối thiểu 50% thời lượng).
     - **Điều kiện khoảng trống (Gap)**: Khoảng cách giữa 2 mẫu liên tiếp trong cửa sổ không được vượt quá 120 giây (2 phút). Nếu có gap > 120s trong cửa sổ `[t - 5 min, t)`, đánh dấu mốc t là `is_valid = 0`.
     - **Ranh giới tập**: Cửa sổ `[t - 5 min, t)` phải nằm hoàn toàn trong cùng một tập split; không tính vắt qua biên thời gian giữa train và calibration, giữa calibration và validation, hoặc giữa validation và test.
