# Demo end-to-end (#12)

Mỗi thư mục theo dõi một sự cố qua toàn bộ pipeline: dữ liệu thô → đặc trưng
theo phút → score của bốn detector → đợt cảnh báo theo cấu hình khóa của #9
(`q=0.90`, `5/10`) → cảm biến đóng góp vào bất thường (MAD #4, Autoencoder #7).

| Sự cố | Fold / split | Trạng thái |
|---|---|---|
| [E01](E01/README.md) | Fold 1 `validation` | xong |
| [E02](E02/README.md) | Fold 1 `validation` | xong |
| E03, E04 | Fold 2 `test` | chạy lại sau bước 2 của #9 (Long chấm `test_scores.csv`) |

Mỗi thư mục có `README.md` (bảng và lệnh tái tạo), `summary.json` (số liệu
đầy đủ) và 3 hình. Script: [`scripts/demo_incident.py`](../../scripts/demo_incident.py).

Đầu vào cần có:
- bảng `data/processed/fold*/` dựng bằng `build_features.py --protocol all-folds`;
- CSV thô `data/raw/extracted/MetroPT3(AirCompressor).csv` từ `download_data.py`;
- score của bốn detector và artifact `artifacts/mad/fold1`,
  `artifacts/autoencoder/fold1/seed42` lấy từ các release `*-issue-24-2fold-v1`.

Cho E03/E04, dùng timeline/feature của Fold 2, `--split test`, `test_scores.csv`
của từng detector với `calibration_scores.csv` của Fold 2, và artifact
`fold2` của MAD/Autoencoder.

**Đọc nhanh E01 và E02.** Cả bốn detector đều phát hiện hai sự cố: E01 trễ 31
phút (dữ liệu hợp lệ đầu tiên của E01 là 00:27, và quy tắc `5/10` cần đủ 5 phút
vượt ngưỡng), còn E02 được báo ngay phút đầu. Trong cả hai sự cố, máy nén chạy liên
tục: so với 360 phút hợp lệ gần nhất trước sự cố, trung vị TP2 tăng khoảng 8,3–8,6 bar,
DV pressure tăng khoảng 1,9–2,0 bar, H1 giảm khoảng 8,6–8,7 bar và dòng motor tăng khoảng
4,1 A (E02) đến 5,6 A (E01). Với E01, baseline nằm trước một khoảng trống dữ liệu
(16–17/04), không phải ngay trước 00:00 ngày 18/04.
MAD quy phần lớn bất thường
cho TP2 và DV pressure. Sai số tái tạo của Autoencoder tăng ở cả 7 cảm biến,
lớn nhất ở TP2, DV pressure và H1.
