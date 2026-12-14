# Benchmark #9 · Fold 1 validation

Giao thức 2-fold của #22 và #24 dùng E01/E02 để chọn cấu hình. Fold 1 có 15.533 phút calibration và 48.487 phút validation hợp lệ trên 67.680 phút. Nhãn theo các khoảng sự cố trong timeline. Mỗi CSV khớp từng timestamp và được kiểm tra bằng cách nạp lại đúng artifact để tái tạo score (rtol 1e-8, atol 1e-10).

## So sánh với một quy tắc chung

Theo tiêu chí của báo cáo thử nghiệm, chọn cặp phát hiện đủ 2/2 ở cả bốn detector và tối đa hóa F1 trung bình. Mỗi detector có trọng số bằng nhau. Dùng seed 42 cho hai model ngẫu nhiên, seed 7 và 123 để khảo sát độ ổn định. Trong 12 cặp, q = 0,90 và 5/10 đạt F1 trung bình 0,5269. Mỗi detector lấy phân vị từ calibration riêng. Phút hiện tại phải vượt ngưỡng và có ít nhất 5 lần vượt trong tối đa 10 phút liên tiếp kết thúc ở phút đó.

| Detector | AP | Precision | Recall | F1 | Đợt báo giả/ngày hợp lệ |
|---|---:|---:|---:|---:|---:|
| MAD | 0,1732 | 0,3196 | 0,5765 | 0,4112 | 10,10 |
| ECOD | 0,2366 | 0,4092 | 0,9978 | 0,5804 | 3,83 |
| Isolation Forest | 0,2391 | 0,3853 | 0,9978 | 0,5559 | 8,55 |
| Autoencoder | 0,3133 | 0,3892 | 0,9972 | 0,5599 | 5,38 |

Cả bốn phát hiện E01 sau 31 phút và E02 sau 0 phút. E01 có phút hợp lệ đầu tiên ở 00:27 và phút thứ năm ở 00:31. Độ trễ tính từ đầu sự cố bao gồm thời gian thiếu dữ liệu.

## Chọn riêng theo ngân sách báo giả

Với từng detector, evaluator chọn F1 cao nhất trong các cấu hình phát hiện đủ E01 và E02 và có tối đa 5 đợt báo giả mỗi ngày hợp lệ. Trong 12 cặp đã thử, không có cặp chung nào thỏa cả hai điều kiện cho cả bốn detector.

| Detector | q | m/k | Precision | Recall | F1 | FA/ngày | Đạt ngân sách |
|---|---:|---|---:|---:|---:|---:|---|
| MAD | 0,900 | 5/10 | 31,96% | 57,65% | 0,4112 | 10,10 | **Không đạt** |
| ECOD | 0,900 | 5/10 | 40,92% | 99,78% | 0,5804 | 3,83 | Đạt |
| Isolation Forest | 0,950 | 5/10 | 40,05% | 84,42% | 0,5432 | 1,69 | Đạt |
| Autoencoder | 0,975 | 5/10 | 46,19% | 99,50% | 0,6309 | 0,24 | Đạt |

**MAD** vượt ngân sách ở mọi cấu hình phát hiện đủ hai sự cố. Bảng hiển thị cấu hình có F1 cao nhất trong nhóm phát hiện đủ để người đọc đối chiếu. Trong [CSV theo ngân sách](budget.csv), dòng này giữ cả `meets_budget=False` và `is_best=False`.

Bảng này là phân tích phụ trên validation. Cấu hình khóa cho bước đánh giá Fold 2 dùng quy tắc chung q = 0,90 và 5/10 ở bảng đầu.

## Tái lập và bàn giao

Từ gốc repo, dùng Python 3.13 và requirements.txt. Cần bảng #22 trong data/processed/fold1 và fold2. Dùng PowerShell để tải đúng bốn bản phát hành từ repo.

```powershell
New-Item -ItemType Directory -Force outputs/releases | Out-Null
foreach ($name in 'mad','ecod','isolation-forest','autoencoder') {
    gh release download "$name-issue-24-2fold-v1" --pattern '*.zip' --dir outputs/releases --skip-existing
}
python -m scripts.issue9_validation
```

[Grid](grid.csv) có 96 dòng cho 8 lượt × 12 cấu hình. [Bảng chung](shared.csv) so sánh 12 cặp. [Validation](validation.csv) gồm các seed phụ, fixed chỉ model tất định. [Cấu hình](locked_config.json) ghi checksum, dữ liệu, artifact, tham số, lệnh score và ngưỡng số ở từng fold.

Bước 2 của Long dùng model refit và ngưỡng từ 13.378 phút calibration Fold 2. Chuẩn bị outputs/issue9/test_features.csv bằng cách lấy đúng các timestamp test hợp lệ của timeline Fold 2 trong features.csv, giữ thứ tự và 35 cột đặc trưng sau timestamp. Dùng score_command của từng model trong JSON, kiểm tra timestamp rồi áp threshold và persistence đã ghi. Giai đoạn test từ 01/06 đến trước 01/08/2020 gồm E03 và E04.

Lượt này chỉ tính metric Fold 1. Nhánh thử nghiệm trước đã xem Fold 2. Đây là đánh giá hồi cứu với lọc flatline offline. Cấu hình khóa ghi nhận quy trình hiện tại. Chỉ có hai sự cố validation nên chênh lệch giữa model cần được diễn giải trong phạm vi giai đoạn này.

---

## Đánh giá Fold 2 test (Bước 2 — cấu hình đã khóa)

Đánh giá test Fold 2 (`2020-06-01` đến trước `2020-08-01`) sử dụng đúng bốn model refit Fold 2, quy tắc cảnh báo khóa từ Fold 1 (`q = 0,90`, persistence `5/10`) và ngưỡng số tính từ 13.378 phút calibration Fold 2 trong [locked_config.json](locked_config.json).

- **Độ phủ tập test:** `67.912 / 87.840` phút hợp lệ (`77,31%`, tương đương `47,16` ngày hợp lệ), gồm `3.129` phút nhãn sự cố hợp lệ.
- **Độ phủ hai sự cố test:**
  - `E03` (`2020-06-05 10:00` – `2020-06-07 14:30`): `2.861 / 3.151` phút hợp lệ (`90,80%`).
  - `E04` (`2020-07-15 14:30` – `2020-07-15 19:00`): `268 / 271` phút hợp lệ (`98,89%`).

### Bảng so sánh 4 detector trên Fold 2 test

| Detector | Ngưỡng Fold 2 | AP | Precision | Recall | F1 | Đợt báo giả (tổng đợt) | FA/ngày hợp lệ | Sự cố phát hiện | Trễ E03 (phút) | Trễ E04 (phút) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MAD | 2,8619 | 0,3140 | 0,8230 | 0,5411 | 0,6529 | 242 (428) | 5,13 | 1/2 | 0 | Không phát hiện |
| ECOD | 91,3442 | 0,7055 | 0,8713 | 0,7267 | 0,7925 | 30 (92) | 0,64 | 2/2 | 44 | 6 |
| Isolation Forest (seed 42) | 0,6332 | 0,7560 | 0,9164 | 0,7913 | 0,8493 | 27 (119) | 0,57 | 2/2 | 0 | 146 |
| Autoencoder (seed 42) | 0,0601 | 0,3824 | 0,5129 | 0,4394 | 0,4733 | 251 (387) | 5,32 | 2/2 | 0 | 0 |

Chi tiết từng phút (`TP/FP/FN/TN`) và từng sự cố được lưu trong [fold2_test.csv](fold2_test.csv), [fold2_test_incidents.csv](fold2_test_incidents.csv) và [fold2_test_summary.json](fold2_test_summary.json).

### Hình so sánh 4 detector trên Fold 2 test

![Fold 2 test](../figures/timelines/fold2_compare_test.png)
![Fold 2 quanh E03](../figures/timelines/fold2_compare_E03.png)
![Fold 2 quanh E04](../figures/timelines/fold2_compare_E04.png)

### Diễn giải & giới hạn

- **Isolation Forest** đạt `AP = 0,7560`, `F1 = 0,8493` và tỷ lệ báo giả thấp nhất (`0,57` FA/ngày), phát hiện `2/2` sự cố nhưng trễ `146` phút ở `E04`.
- **ECOD** đạt `AP = 0,7055`, `F1 = 0,7925`, `0,64` FA/ngày, phát hiện `2/2` sự cố với độ trễ cân bằng hơn (`44` phút ở `E03`, `6` phút ở `E04`).
- **Autoencoder** phát hiện `2/2` sự cố ngay ở phút đầu (`0` phút trễ), nhưng `F1` giảm xuống `0,4733` và báo giả cao (`5,32` FA/ngày).
- **MAD** chỉ phát hiện `1/2` sự cố (bỏ sót `E04`) và có `5,13` FA/ngày.
- **Giới hạn đánh giá:** Tập test chỉ có 2 sự cố (`E03`, `E04`), trong đó `E03` chiếm `91,4%` tổng số phút dương hợp lệ (`2.861 / 3.129`) nên các chỉ số theo phút (`Precision`, `Recall`, `F1`, `AP`) chịu chi phối mạnh bởi `E03`. Nhãn được suy ra từ các khoảng sự cố đã công bố trong timeline trên dữ liệu đã lọc flatline offline.

### Tái lập Bước 2 (Fold 2 test)

```powershell
python -m scripts.issue9_fold2
```

Vẽ lại ba hình so sánh Fold 2:

```powershell
$args_common = @(
  "--detector", "MAD", "outputs/issue9/mad/test_scores.csv", "outputs/issue9/outputs/mad/fold2/calibration_scores.csv",
  "--detector", "ECOD", "outputs/issue9/ecod/test_scores.csv", "outputs/issue9/outputs/ecod/fold2/calibration_scores.csv",
  "--detector", "Isolation Forest", "outputs/issue9/isolation_forest/test_scores.csv", "outputs/issue9/outputs/isolation_forest/fold2/seed42/calibration_scores.csv",
  "--detector", "Autoencoder", "outputs/issue9/autoencoder/test_scores.csv", "outputs/issue9/outputs/autoencoder/fold2/seed42/calibration_scores.csv",
  "--log-scale", "Autoencoder", "--timeline", "data/processed/fold2/timeline.csv", "--split", "test",
  "--quantile", "0.90", "--persistence", "5/10"
)
python -m src.visualize compare @args_common --out docs/figures/timelines/fold2_compare_test.png
python -m src.visualize compare @args_common --start 2020-06-05T00:00:00 --end 2020-06-08T00:00:00 --out docs/figures/timelines/fold2_compare_E03.png
python -m src.visualize compare @args_common --start 2020-07-15T06:00:00 --end 2020-07-16T06:00:00 --out docs/figures/timelines/fold2_compare_E04.png
```
