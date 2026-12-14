# Báo cáo cuối: phát hiện bất thường máy nén khí MetroPT-3

Đồ án IT3190. Nhóm: Linh (`Linh126-minari`), Khải (`khaivnhust`), Long
(`vincentlalo-long`), Hiếu (`DrGamingScience`). Issue tổng hợp: #12.

> **Trạng thái bản nháp.** Phần 1–5 và 7 đã có số liệu từ Fold 1 và lượt chạy
> lại trong môi trường sạch. Mục 6 (kết quả `test` Fold 2, E03/E04) để trống,
> chờ bước 2 của #9. Các ô ghi `TODO(#9)` được điền sau khi có `test_scores.csv`.

## 1. Bài toán

Phát hiện bất thường trong vận hành máy nén khí của tàu metro, không dùng nhãn
khi huấn luyện. Mỗi detector đọc một vector đặc trưng theo phút và trả về một
score, score càng cao càng bất thường. Bộ chấm chung (#8, #23) biến score thành
cảnh báo bằng một ngưỡng phân vị trên tập calibration sạch và quy tắc
persistence `m/k`. Bốn detector được so sánh trên cùng dữ liệu và cùng quy tắc
đánh giá: MAD, Isolation Forest, ECOD và Autoencoder.

## 2. Dữ liệu

- **Nguồn:** [MetroPT-3 trên UCI](https://archive.ics.uci.edu/dataset/791/metropt3%2Bdataset)
  (dataset 791). File `metropt+3+dataset.zip`, 218.381.995 byte, SHA256
  `aab991a970e58210de853bb8078ce0e63abb4d9412fdc5c79792dae3d8e1721a`.
  1.516.948 dòng, lấy mẫu khoảng 10 giây, 02–09/2020.
- **Cảm biến dùng:** 7 cảm biến analog: `TP2`, `TP3`, `H1`, `DV_pressure`,
  `Reservoirs`, `Oil_temperature`, `Motor_current`. Các kênh số không được dùng.
- **Sự cố có nhãn:** 4 đợt rò khí do UCI công bố: E01 (18/04), E02 (29–30/05),
  E03 (05–07/06) và E04 (15/07, 14:30–19:00). Khoảng thời gian chính xác nằm trong `src/audit.py`.
- **Audit và làm sạch (#2, #22):** xem [data-audit.md](data-audit.md) và
  [feature-table.md](feature-table.md).
  - Loại cửa sổ có dưới 15 mẫu hoặc có khoảng trống lớn hơn 120 giây.
  - Loại đoạn cả 7 cảm biến cùng giữ nguyên giá trị ít nhất 30 phút (flatline).
  - Phút bị loại vẫn nằm trên timeline với `is_valid=0`.
- **Đặc trưng (#3):** cửa sổ lùi 5 phút, bước 1 phút. Mỗi cảm biến có 5 thống kê
  (`mean`, `std`, `min`, `max`, `slope`), tổng cộng 35 đặc trưng.

## 3. Giao thức đánh giá (#22)

Chia theo thời gian, mở rộng dần (2-fold expanding window). Mỗi fold có 14 ngày
calibration sạch và hai sự cố.

| Fold | Train (fit) | Calibration (ngưỡng) | Đánh giá | Sự cố |
|---|---|---|---|---|
| Fold 1: chọn cấu hình | 01/02 → <01/04 (73.482 phút tham chiếu) | 01/04 → <15/04 (15.533) | `validation` 15/04 → <01/06 (48.487 phút hợp lệ) | E01, E02 |
| Fold 2: kiểm tra cuối | 01/02 → <15/05 (118.854) | 15/05 → <29/05 (13.378) | `test` 01/06 → <01/08 (67.912) | E03, E04 |

- Train tham chiếu chỉ gồm các phút hợp lệ, không thuộc sự cố, và có cửa sổ 5 phút
  không chạm E01/E02.
- **Metric:**
  - AP tính trên score liên tục.
  - Precision, recall và F1 tính theo phút.
  - Số đợt báo giả trên mỗi ngày hợp lệ.
  - Số sự cố phát hiện được và độ trễ tính từ đầu sự cố.
- **Seed:** IF và AE chạy 3 seed (`42, 7, 123`) trên Fold 1. So sánh chính và
  Fold 2 dùng seed 42, chốt trước khi xem kết quả.

## 4. Mô hình

| Detector | Phụ trách | Cấu hình | Tài liệu |
|---|---|---|---|
| MAD | Linh, #4 | Modified z-score theo từng đặc trưng (hệ số 1,4826), gộp bằng trung bình `log1p` | [mad.md](mad.md) · Leys và cộng sự (2013), [DOI](https://doi.org/10.1016/j.jesp.2013.03.013) |
| Isolation Forest | Khải, #5 | scikit-learn, 100 cây, ψ=256, không chuẩn hóa, score = `-score_samples` | [isolation_forest.md](isolation_forest.md) · Liu, Ting và Zhou (2008), [DOI](https://doi.org/10.1109/ICDM.2008.17) |
| ECOD | Long, #6 | ECDF từng đặc trưng cố định trên train; score = max của tổng −log xác suất đuôi trái, đuôi phải và đuôi chọn theo độ lệch mẫu | [ecod.md](ecod.md) · Li và cộng sự (2022), [DOI](https://doi.org/10.1109/TKDE.2022.3159580) |
| Autoencoder | Hiếu, #7 | 35→24→8→24→35, ReLU, Adam 1e-3, StandardScaler, early stopping trên 20% cuối của train | [autoencoder.md](autoencoder.md) · Alhammadi và cộng sự (2025), [DOI](https://doi.org/10.1109/GCAIoT68269.2025.11275546) |

**Thư viện:** Python 3.13, numpy 2.3.5, pandas 2.3.3, scipy 1.16.3,
scikit-learn 1.7.2, torch 2.10.0, matplotlib 3.10.6, pytest 8.4.2
(`requirements.txt`). Nhóm tự cài MAD và ECOD theo công thức trong bài báo,
không dùng PyOD. Isolation Forest dùng scikit-learn; Autoencoder dùng PyTorch.

## 5. Chọn cấu hình trên Fold 1 (#9 bước 1, #23)

Lưới gồm `q ∈ {0.90, 0.95, 0.975, 0.99}` × `m/k ∈ {1/1, 3/5, 5/10}`.
- **Quy tắc khóa:** cặp có F1 trung bình cao nhất trong các cặp mà cả bốn
  detector đều phát hiện đủ 2/2 sự cố, tức `q=0.90` và `5/10`.
- **Ngân sách báo giả:** không có cặp chung nào vừa đạt ngân sách ≤ 5 đợt báo
  giả mỗi ngày vừa phát hiện 2/2 cho cả bốn detector.

Chi tiết ở [issue9/README.md](issue9/README.md).

| Detector | AP | Precision | Recall | F1 | Đợt báo giả/ngày | E01 / E02 |
|---|---:|---:|---:|---:|---:|---|
| MAD | 0,1732 | 0,3196 | 0,5765 | 0,4112 | 10,10 | trễ 31 phút / 0 phút |
| ECOD | 0,2366 | 0,4092 | 0,9978 | 0,5804 | 3,83 | 31 / 0 |
| Isolation Forest (seed 42) | 0,2391 | 0,3853 | 0,9978 | 0,5559 | 8,55 | 31 / 0 |
| Autoencoder (seed 42) | 0,3133 | 0,3892 | 0,9972 | 0,5599 | 5,38 | 31 / 0 |

**Độ ổn định theo seed** (cùng cấu hình, seed 42 / 7 / 123):
- Isolation Forest: F1 0,556 / 0,561 / 0,563; báo giả 8,55 / 8,20 / 7,57 đợt/ngày.
- Autoencoder: F1 0,560 / 0,565 / 0,558; báo giả 5,38 / 4,57 / 5,58 đợt/ngày.

Hình so sánh bốn detector: [visualization.md](visualization.md#hình-so-sánh-4-detector-trên-fold-1-cấu-hình-khóa-của-9).
Demo từng sự cố: [demo/](demo/README.md).

## 6. Kết quả kiểm tra cuối trên Fold 2 (E03, E04)

`TODO(#9)`: điền sau khi Long chấm `test` bằng artifact Fold 2 và ngưỡng từ
calibration Fold 2 (`docs/issue9/locked_config.json`).

| Detector | AP | Precision | Recall | F1 | Đợt báo giả/ngày | E03 / E04 |
|---|---:|---:|---:|---:|---:|---|
| MAD | TODO | | | | | |
| ECOD | TODO | | | | | |
| Isolation Forest | TODO | | | | | |
| Autoencoder | TODO | | | | | |

Báo cáo phụ tháng 8 (không có sự cố, chỉ đo tỉ lệ báo giả dài hạn): `TODO(#9)`.

## 7. Tái lập

Lượt chạy lại trong môi trường sạch (comment ở #12, 14/12/2026):
- **Các bước:** clone mới `main` @ `7d293e6`, tạo venv mới, tải lại dữ liệu từ
  UCI, dựng feature, fit lại cả bốn detector trên Fold 1.
- **Score:** ECOD và Isolation Forest ra score giống từng byte với bản bàn giao.
  MAD và Autoencoder chỉ lệch ở mức làm tròn số thực (≤ 1e-12 tương đối), và
  mọi metric ở mục 5 trùng khớp.
- **Script #9:** tạo lại bốn bảng CSV giống từng byte bản đã commit.
- **Test:** `pytest` 188 test pass.

Checksum dữ liệu và artifact nằm trong các tài liệu bàn giao của từng model và
trong `docs/issue9/locked_config.json`.

## 8. Giới hạn

1. **Ít sự cố.** Mỗi fold chỉ có hai sự cố, và cả bốn đều cùng loại (rò khí).
   Chênh lệch giữa các detector chỉ áp dụng trong phạm vi này, chưa đủ để kết
   luận chung.
2. **Cấu hình khóa vượt ngân sách báo giả.** Ở `q=0.90`, `5/10`, ba trên bốn
   detector vượt 5 đợt báo giả/ngày (MAD 10,1; IF 8,6; AE 5,4). Tiêu chí chọn đã
   đổi từ "theo ngân sách" (#23) sang "F1 trung bình, phát hiện đủ 2/2" (#9).
3. **Fold 2 đã bị xem trước.** Một nhánh thử nghiệm trước #32 đã xem Fold 2, nên
   kết quả mục 6 là đánh giá hồi cứu, không hoàn toàn mù.
4. **Có thể có bất thường không được gán nhãn.** Hai đoạn dài 13–14/05 và
   19–21/05 được ECOD, IF và AE cùng cảnh báo nhưng không có nhãn sự cố, và
   chiếm phần lớn số phút báo giả trên Fold 1. Cần đối chiếu dữ liệu thô trước
   khi coi chúng là báo giả thật.
5. **Làm sạch dùng thông tin cả đoạn.** Bộ lọc flatline xét cả một đoạn dữ liệu
   (cần biết đoạn đứng kéo dài ≥ 30 phút), nên không áp dụng được y hệt khi
   giám sát trực tuyến.
6. **Độ trễ E01 phụ thuộc dữ liệu thiếu.** Phút hợp lệ đầu tiên của E01 là
   00:27, nên độ trễ 31 phút phần lớn do thiếu dữ liệu, không phải do detector.

## 9. Đóng góp

| Thành viên | Phần việc |
|---|---|
| Linh | Audit dữ liệu (#2), bảng đặc trưng và giao thức 2-fold (#3, #22), MAD (#4) |
| Khải | Isolation Forest (#5), hình EDA và timeline (#11), chạy lại trong môi trường sạch và demo (#12) |
| Long | ECOD (#6), bộ chấm và quy tắc persistence (#8, #23), chấm tập test (#9 bước 2) |
| Hiếu | Đặc tả giao thức (#1), Autoencoder (#7), chọn và khóa cấu hình (#9 bước 1) |
