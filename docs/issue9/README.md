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
