# Thử ngưỡng và quy tắc m-trong-k cho cảnh báo Autoencoder

Thí nghiệm trên nhánh `experiment/tune-alerts`, bắt đầu từ `3f261ca`. Dùng điểm
reconstruction error đã xuất từ cùng mô hình Autoencoder GPU, với cùng bộ
đặc trưng, tập train, scaler và calibration.

## Thiết lập

- Căn chỉnh toàn bộ tệp điểm calibration và validation với timeline chuẩn trước
  khi giới hạn đánh giá ở `[2020-06-05T00:00:00, 2020-06-22T00:00:00)`.
  Calibration có 5.005 phút hợp lệ. Phạm vi đánh giá có 24.480 phút timeline,
  trong đó 21.078 phút hợp lệ (14,6375 ngày hợp lệ) và 1.353 phút hợp lệ
  ngày 12/06. Đoạn tín hiệu giữ nguyên ngày 12/06 vẫn nằm trong phạm vi.
  Sự cố E03 giữ đủ 3.151 phút timeline, trong đó có 2.861 phút hợp lệ.
- Tính ngưỡng từ các phân vị 0,85, 0,90, 0,925, 0,95, 0,975, 0,99 và 0,995
  của điểm calibration. Mỗi ngưỡng kết hợp với 5 cặp `(m, k)` gồm `(1, 1)`,
  `(2, 3)`, `(3, 5)`, `(4, 5)` và `(5, 10)`.
- Phút hiện tại chỉ phát cảnh báo khi điểm cao hơn ngưỡng, có đủ `k` phút
  timeline hợp lệ liên tiếp tính đến phút hiện tại, và ít nhất `m` điểm trong
  cửa sổ đó cao hơn ngưỡng. Phút thiếu hoặc không hợp lệ làm cửa sổ bắt đầu lại.
  Cửa sổ bắt đầu trống ở đầu phạm vi. Do đó, trong `k - 1` phút hợp lệ đầu
  tiên sau khi bắt đầu lại, quy tắc chưa thể cảnh báo. Cửa sổ dài có thể trễ
  hoặc bỏ sót sự cố ngắn. Quy tắc `(1, 1)` là cảnh báo theo từng phút.
- Bộ chấm chung dùng các quyết định cảnh báo để tính precision, recall, F1,
  số đợt và độ trễ. `raw_score_ap` được tính từ điểm liên tục trên cùng
  21.078 phút hợp lệ. Giá trị bằng **0,7635121** ở cả 35 cấu hình.
- Một đợt gồm chuỗi phút cảnh báo liền nhau. Đợt ngoài sự cố là đợt không
  chồng lấp phút sự cố nào. Số đợt ngoài sự cố/ngày hợp lệ bằng số đợt chia
  cho 14,6375 ngày. Độ trễ tính từ phút đầu trên timeline của E03 đến phút
  cảnh báo đầu tiên trong E03.

## Kết quả trên validation

| Cấu hình | Precision | Recall | F1 | Đợt ngoài sự cố | Đợt ngoài sự cố/ngày hợp lệ | Trễ E03 (phút) |
|---|---:|---:|---:|---:|---:|---:|
| Q95, 1/1 (baseline) | 0,767774 | 0,751136 | 0,759364 | 391 | 26,7122 | 0 |
| Q90, 5/10 (F1 cao nhất) | 0,929319 | 0,992660 | 0,959946 | 83 | 5,6704 | 0 |
| Q85, 1/1 (recall cao nhất) | 0,523035 | 1,000000 | 0,686832 | 1.565 | 106,9172 | 0 |

Q90, 5/10 cảnh báo ngay phút đầu E03 tại 10:00 ngày 05/06 vì cửa sổ khi ấy
đã đủ điểm vượt ngưỡng. Quy tắc có thể cần thêm thời gian để thu thập các
điểm hợp lệ tại thời điểm khác. Chẳng hạn Q99, 5/10 chỉ phát hiện E03 sau
2.035 phút, với recall 0,002097.

| Mức đợt ngoài sự cố/ngày hợp lệ | Cấu hình đạt mức và phát hiện E03 | F1 cao nhất ở mức đó | Precision | Recall | F1 | Đợt ngoài sự cố/ngày hợp lệ | Trễ E03 (phút) |
|---:|---:|---|---:|---:|---:|---:|---:|
| ≤ 1 | 13 / 35 | Q97,5, 3/5 | 0,897959 | 0,276826 | 0,423190 | 0,4782 | 0 |
| ≤ 5 | 19 / 35 | Q92,5, 5/10 | 0,948365 | 0,962950 | 0,955602 | 2,9377 | 0 |
| ≤ 10 | 24 / 35 | Q90, 5/10 | 0,929319 | 0,992660 | 0,959946 | 5,6704 | 0 |

Các mức trên là kịch bản thăm dò. Số cấu hình đạt từng mức bằng số cấu hình
vừa đạt mức vừa phát hiện E03 trong thí nghiệm này. Ở mức 1 đợt/ngày hợp lệ,
cấu hình có F1 cao nhất vẫn bỏ qua phần lớn phút sự cố. F1, recall và độ trễ
chỉ dựa trên một sự cố validation. Việc chọn và khóa cấu hình cần một bước
riêng với tiêu chí vận hành đã thống nhất. Đánh giá test chỉ diễn ra sau khi
khóa cấu hình.

## Tái lập

Chạy từ worktree của nhánh, trỏ `$projectRoot` tới thư mục chứa dữ liệu,
Python 3.13 và tệp của mô hình GPU. Lệnh sử dụng điểm đã lưu và không chấm test.

```powershell
$projectRoot = (Resolve-Path '../../..').Path
& "$projectRoot/.venv/Scripts/python.exe" -m src.alert_tuning `
  --calibration-scores "$projectRoot/outputs/autoencoder_gpu_20261205/calibration_scores.csv" `
  --validation-scores "$projectRoot/outputs/autoencoder_gpu_20261205/validation_scores.csv" `
  --timeline "$projectRoot/data/processed/timeline.csv" `
  --model-dir "$projectRoot/artifacts/autoencoder_gpu_20261205" `
  --out-dir outputs/alert_tuning_gpu_20261205
& "$projectRoot/.venv/Scripts/python.exe" -m pytest -q
```

`outputs/alert_tuning_gpu_20261205/alert_tuning.json` lưu từng sự cố và đợt
cảnh báo, ngưỡng, chỉ số, SHA-256 input/mô hình/mã, seed, môi trường và lệnh
chạy. `candidates.csv` lưu bảng 35 cấu hình. Bản tóm tắt được lưu tại
[docs/experiments/tuning-alerts.json](experiments/tuning-alerts.json).
