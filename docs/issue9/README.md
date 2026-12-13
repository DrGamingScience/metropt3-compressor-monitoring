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

## Phân tích phụ theo ngân sách của evaluator

Không có cặp chung nào trong lưới đạt cả 2/2 sự cố và tối đa 5 đợt báo giả/ngày hợp lệ cho cả bốn model. Cột is_best trong grid.csv chọn riêng từng lượt chạy theo evaluate_grid. Các dòng này chỉ dùng phân tích độ nhạy. Nếu ngân sách là yêu cầu bắt buộc cho mọi detector, kết luận là chưa có cấu hình chung khả thi.

| Detector | q | m/k | F1 | FA/ngày |
|---|---:|---|---:|---:|
| MAD | — | — | — | — |
| ECOD | 0,90 | 5/10 | 0,5804 | 3,83 |
| Isolation Forest | 0,95 | 5/10 | 0,5432 | 1,69 |
| Autoencoder | 0,975 | 5/10 | 0,6309 | 0,24 |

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
