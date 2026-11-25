# Kế hoạch triển khai MetroPT-3

Tài liệu này mô tả thứ tự thực hiện theo đợt, biểu đồ đường găng và phân công chi tiết cho 4 thành viên. Quy ước kỹ thuật (dữ liệu, cửa sổ, metric) nằm trong [Đặc tả dự án](project-spec.md); tiêu chí nghiệm thu chi tiết nằm trên [GitHub Issues](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues).

> Ghi chú: Issue `#10` (*Evaluate the test period containing E04*) đã đóng và gộp vào giai đoạn 2 của `#9`.

## Biểu đồ đường găng (Critical Path)

Đường găng màu nổi (`==>`) là chuỗi đầu việc quyết định tiến độ toàn dự án: **`#1 → #2 → #3 → #9 (Validation & Lock) → #9 (Test) → #12`**. Các mô hình (`#5`, `#6`, `#7`), bộ chấm (`#8`) và phần vẽ EDA/khung timeline (`#11`) có thể phát triển song song ngay khi `#1` cung cấp `examples/*.csv`.

```mermaid
flowchart LR
    classDef critical fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#111827
    classDef parallel fill:#eff6ff,stroke:#2563eb,stroke-width:1px,color:#111827

    I1["#1 Giao thức, khung repo & examples (Hiếu)"]:::critical
    I2["#2 Tải data, audit & cleaning rules (Linh)"]:::critical
    I3["#3 Build bảng 35 feature & timeline (Linh)"]:::critical

    I4["#4 MAD baseline (Linh)"]:::parallel
    I5["#5 Isolation Forest (Khải)"]:::parallel
    I6["#6 ECOD fixed-ref (Long)"]:::parallel
    I7["#7 Autoencoder (Hiếu)"]:::parallel
    I8["#8 Shared Evaluator (Long)"]:::parallel
    I11["#11 EDA & Visualization dùng chung (Khải)"]:::parallel

    I9P1["#9 Bước 1: Validation & khóa cấu hình (Hiếu)"]:::critical
    I9P2["#9 Bước 2: Chấm Test E04 (Long)"]:::critical
    I12["#12 Tái lập sạch & Demo báo cáo (Khải + 4 thành viên)"]:::critical

    I1 ==> I2
    I1 ==> I3
    I2 ==> I3

    I1 -. "Code trên examples" .-> I5
    I1 -. "Code trên examples" .-> I6
    I1 -. "Code trên examples" .-> I7
    I1 -. "Code trên examples" .-> I8
    I1 -. "Code trên examples" .-> I11
    I2 -. "Dữ liệu & sự cố E01-E04" .-> I11

    I3 ==> I4
    I3 ==> I5
    I3 ==> I6
    I3 ==> I7

    I3 ==> I9P1
    I4 --> I9P1
    I5 --> I9P1
    I6 --> I9P1
    I7 --> I9P1
    I8 --> I9P1

    I9P1 ==> I9P2
    I11 --> I9P2
    I9P2 ==> I12
    I11 --> I12
```

## Thứ tự triển khai theo 5 đợt

### Đợt 0 — Gỡ nút thắt khởi đầu (làm ngay)
1. **Hiếu (`#1`)**: Merge nhánh `hieu/issue-1-protocol` (`docs/project-spec.md` và `examples/*.csv`) vào `main`, bổ sung `.gitignore`, cấu trúc thư mục (`src/`, `scripts/`, `tests/`), danh sách dependencies và quy ước CLI/artifact chung cho các detector.
2. **Linh (`#2`)**: Chạy song song ngay — viết script tải dữ liệu MetroPT-3 kèm kiểm tra SHA256 checksum, audit missing/duplicate/gap và độ phủ tập `calibration` (`2020-06-01` đến `< 2020-06-05`), xác nhận 4 khoảng sự cố `E01–E04` và chốt quy tắc làm sạch dữ liệu thô cho `#3`. Nếu độ phủ yêu cầu đổi mốc chia tập, báo lại `#1` trước khi build feature.

### Đợt 1 — Build dữ liệu thật & phát triển song song trên `examples/`
- **Đường găng — Linh (`#3`)**: Ngay sau khi `#1` và `#2` chốt, build `features.csv` và `timeline.csv` kèm bộ test `pytest` (cửa sổ hợp lệ, gap, biên split, kiểm tra không rò rỉ dữ liệu tương lai).
- **Song song trong lúc đợi `#3`** (dùng `examples/*.csv` từ `#1`):
  - **Long (`#8` trước, rồi `#6`)**: Hoàn thiện bộ chấm dùng chung (`#8`) để chốt công cụ kiểm tra format và metric, sau đó code ECOD fixed-reference (`#6`).
  - **Khải (`#5` + phần EDA của `#11`)**: Code Isolation Forest (`#5`) trên `examples/`, đồng thời chuẩn bị script vẽ tín hiệu cảm biến quanh `E01–E04` hỗ trợ `#2` và `#12`.
  - **Hiếu (`#7`)**: Code Autoencoder + `pytest` trên `examples/`.
- **Linh (`#4`)**: Sau khi hoàn thành `#3`, triển khai MAD baseline (`#4`).

### Đợt 2 — Huấn luyện & nộp score Validation trên dữ liệu thật
- Khi `#3` merge lên `main`:
  - **Linh (`#4`), Khải (`#5`), Long (`#6`), Hiếu (`#7`)** cùng fit trên tập train tham chiếu từ `#3`, xuất `calibration_scores.csv` và `validation_scores.csv`, kèm model/preprocessing artifact và lệnh chấm bàn giao cho `#9`.
  - **Khải (`#11`)**: Vẽ timeline điểm Isolation Forest từ kết quả `#5` và hoàn thiện hàm vẽ so sánh 4 mô hình cho `#9`.

### Đợt 3 — Đánh giá Validation, khóa cấu hình & chấm Test (`#9`)
1. **Bước 1 (`Hiếu` dẫn, `Long` phối hợp)**: Kiểm tra khớp timestamp từ `#4`–`#7`, áp cùng quy tắc phân vị trên `calibration_scores.csv` để chốt ngưỡng, tổng hợp kết quả `validation` (`E03`) và commit file cấu hình khóa (`locked_config.json`) trước khi chạm tập `test`.
2. **Bước 2 (`Long` dẫn, `Khải` hỗ trợ `#11`)**: Nạp đúng 4 mô hình từ `locked_config.json` để chấm tập `test` (`E04`), xuất bảng so sánh chung và timeline 4 mô hình.

### Đợt 4 — Kiểm chứng tái lập & Demo (`#12`)
- **Khải (`#12`)**: Chạy lại độc lập toàn bộ pipeline trên môi trường sạch theo hướng dẫn cài đặt để đối chiếu với bảng kết quả cuối ở `#9`.
- **Cả 4 thành viên**: Hoàn thiện báo cáo (nguồn dữ liệu, thư viện/mã sử dụng, hạn chế thực nghiệm), demo một đoạn từ tín hiệu cảm biến đến điểm bất thường/cảnh báo và trình bày phần việc phụ trách.

## Phân công theo từng thành viên

| Thành viên | GitHub | Issues phụ trách | Thứ tự ưu tiên cá nhân |
|---|---|---|---|
| Hiếu | `DrGamingScience` | [#1](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/1) · [#7](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/7) · [#9](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/9) (Bước 1) | `#1` → `#7` → `#9` (Bước 1) → phần trình bày `#12` |
| Linh | `Linh126-minari` | [#2](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/2) · [#3](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/3) · [#4](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/4) | `#2` → `#3` → `#4` → phần trình bày `#12` |
| Long | `vincentlalo-long` | [#6](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/6) · [#8](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/8) · [#9](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/9) (Bước 2) | `#8` → `#6` → `#9` (Bước 2) → phần trình bày `#12` |
| Khải | `khaivnhust` | [#5](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/5) · [#11](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/11) · [#12](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/12) | `#5` + `#11` (EDA & timeline) → `#12` (tái lập sạch & demo) |
