# Thử nghiệm validation kết thúc trước 22/06/2020

Branch: `experiment/validation-before-june22`, bắt đầu từ `20611b3`.
Đây là thí nghiệm thay phạm vi đánh giá, chưa thay giao thức benchmark chính.

## Thiết lập

- Phạm vi cũ: `[2020-06-05T00:00:00, 2020-07-01T00:00:00)`.
- Phạm vi thử: `[2020-06-05T00:00:00, 2020-06-22T00:00:00)`.
- Dùng cùng Autoencoder đã train trên GPU RTX 5060 Ti: seed 42, float64,
  best epoch 62, dừng epoch 77; 112.289 mốc optimization và 28.073 holdout.
- Không train lại, không thay scaler, không thay calibration, không chấm test.
- Xuất lại calibration/validation bằng model đã lưu cho CSV giống từng byte
  với kết quả lần GPU. Training dùng CUDA; xuất score dùng CPU như CLI hiện có.
- Mỗi phân vị có cùng ngưỡng số cho hai phạm vi. Cảnh báo `score > threshold`;
  giữ quy tắc gộp phút liên tiếp của bộ chấm, không thêm smoothing/persistence.
- Kiểm tra toàn bộ input và đủ timestamp trước khi rút ngắn timeline/score.
  Không thay `split` hoặc `is_valid` trong dataset gốc.

## Kết quả

| Phạm vi | Mốc hợp lệ | Mốc sự cố hợp lệ | AP | Tỷ lệ phút sự cố |
|---|---:|---:|---:|---:|
| Cũ | 31.542 | 2.861 | 0,2328 | 9,07% |
| Trước 22/06 | 21.078 | 2.861 | 0,7635 | 13,57% |

Toàn bộ E03 được giữ: 3.151 phút timeline, 2.861 phút có score. Tập rút ngắn
có 24.480 phút timeline (17 ngày lịch), tương đương 14,6375 ngày hợp lệ.
AP không phụ thuộc phân vị. Tỷ lệ sự cố thay đổi khi thay phạm vi, vì thế
AP giữa hai phạm vi không phải phép so sánh hai model trên cùng dữ liệu.

| Phạm vi | Phân vị | Precision | Recall | F1 | FP phút | Đợt ngoài sự cố/ngày hợp lệ | Trễ E03 (phút) |
|---|---|---:|---:|---:|---:|---:|---:|
| Cũ | Q90 | 0,3298 | 0,9990 | 0,4959 | 5.808 | 59,03 | 0 |
| Trước 22/06 | Q90 | 0,6398 | 0,9990 | 0,7800 | 1.609 | 66,81 | 0 |
| Cũ | Q95 | 0,3217 | 0,7511 | 0,4505 | 4.531 | 22,74 | 0 |
| Trước 22/06 | Q95 | 0,7678 | 0,7511 | 0,7594 | 650 | 26,71 | 0 |
| Cũ | Q99 | 0,3182 | 0,0073 | 0,0143 | 45 | 0,27 | 2.026 |
| Trước 22/06 | Q99 | 0,3281 | 0,0073 | 0,0144 | 43 | 0,27 | 2.026 |

Ngưỡng: Q90 = `0.013276581709194267`; Q95 = `0.026856379455296654`;
Q99 = `0.40373412252043644`. Cả ba đều phát hiện E03 nhưng Q99 rất muộn.
Q95 của phạm vi mới có 391 đợt ngoài sự cố trên 14,6375 ngày hợp lệ.
Số FP phút giảm không đảm bảo số đợt/ngày giảm: các cảnh báo liên tiếp dài
chỉ tính một đợt, còn các cảnh báo ngắn rải rác có thể tạo nhiều đợt.

## Audit bổ sung: phạm vi rút ngắn chưa hoàn toàn sạch

CSV UCI tải mới có SHA256
`db30ccb4ea402e3c8bf2c99db06e288d4f2a772f6928f9dbe26a920d69793e24`.
Trong 126.758 bản ghi từ 05/06 đến trước 22/06, phát hiện một chuỗi cả bảy
analog giữ nguyên liên tục từ `2020-06-12 02:01:46` đến
`2020-06-12 17:06:06`: 4.502 bản ghi, khoảng 904,33 phút (15 giờ).
Khi audit, ngắt chuỗi nếu khoảng cách timestamp vượt 120 giây.

Đoạn này được giữ nguyên trong mọi kết quả trên. Chưa kết luận nguyên nhân
đứng giá trị. Chọn ngày kết thúc trước 22/06 không giải quyết hết vấn đề dữ liệu.
Thí nghiệm chỉ áp dụng cho một model, một seed và một sự cố validation; chưa
khóa Q90/Q95 hoặc kết luận tổng quát cho test và các detector khác.

## Tái lập

Từ gốc repo, dùng Python 3.13 và dependencies trong `requirements.txt`.
Model GPU thử nghiệm ở `artifacts/autoencoder_gpu_20261205/` chỉ có cục bộ,
không commit lên Git. Bộ release CPU #7 có training gần như tương đương,
nhưng không được giả định sẽ cho CSV/checksum giống bộ GPU.

```powershell
.venv/Scripts/python -m src.autoencoder export --features data/processed/features.csv --timeline data/processed/timeline.csv --model-dir artifacts/autoencoder_gpu_20261205 --out-dir outputs/validation_before_june22_20261205/scores
.venv/Scripts/python -m src.validation_comparison --calibration-scores outputs/validation_before_june22_20261205/scores/calibration_scores.csv --validation-scores outputs/validation_before_june22_20261205/scores/validation_scores.csv --timeline data/processed/timeline.csv --validation-end 2020-06-22T00:00:00 --quantiles 0.90 0.95 0.99 --out-dir outputs/validation_before_june22_20261205
.venv/Scripts/python -m pytest -q
```

Lệnh so sánh dùng được cho detector khác có score đúng schema. Nó xuất
`comparison.json` (metric, sự cố, các đợt cảnh báo và checksum input),
`comparison.csv` (bảng tóm tắt). Phần 22-30/06 bị loại khỏi phạm vi thử,
không được chuyển sang train hoặc test. Test vẫn chưa được chấm.

Snapshot số liệu và checksum nằm ở `docs/experiments/validation-before-june22.json`.
