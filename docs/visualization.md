# Hình EDA và timeline bất thường

Issue #11. Module `src/visualize.py` vẽ ba loại hình trực tiếp từ các bảng CSV
của dự án: dữ liệu thô quanh sự cố, timeline score của một detector, và
timeline so sánh nhiều detector. Ngưỡng và đợt cảnh báo dùng lại bộ chấm #8
(`compute_quantile_threshold`, `align_split`, `extract_alert_episodes`), nên
số phút cảnh báo trên hình khớp với báo cáo của `python -m src.evaluate`.

## Lệnh tái tạo

Chạy từ thư mục gốc repo sau khi có `data/` (#2, #3) và các bảng score.
ECOD và Autoencoder lấy từ release `ecod-issue-6-v1` và
`autoencoder-issue-7-v1`; chỉ giải nén `outputs/` (ZIP của Autoencoder có
`requirements.txt` và `data/processed/feature_summary.json` sẽ ghi đè file
hiện có nếu giải nén cả gói):

```bash
unzip -o ecod-issue-6-v1.zip 'outputs/ecod/*'
unzip -o autoencoder-issue-7-cc31c56.zip 'outputs/autoencoder/*'
```

```bash
# 1. Dữ liệu thô quanh E01–E04 (một PNG mỗi sự cố, ±6 giờ)
python -m src.visualize raw --out-dir docs/figures/timelines

# 2. Timeline Isolation Forest trên validation, ngưỡng Q99 từ calibration
python -m src.visualize timeline \
  --scores outputs/isolation_forest/validation_scores.csv \
  --calibration-scores outputs/isolation_forest/calibration_scores.csv \
  --timeline data/processed/timeline.csv --split validation \
  --out docs/figures/timelines/if_validation.png
#    Phóng to quanh E03
python -m src.visualize timeline \
  --scores outputs/isolation_forest/validation_scores.csv \
  --calibration-scores outputs/isolation_forest/calibration_scores.csv \
  --timeline data/processed/timeline.csv --split validation \
  --start 2020-06-04T12:00:00 --end 2020-06-08T12:00:00 \
  --out docs/figures/timelines/if_validation_E03.png

# 3. So sánh các detector (thêm --detector MAD ... khi #4 bàn giao)
python -m src.visualize compare \
  --detector "Isolation Forest" outputs/isolation_forest/validation_scores.csv outputs/isolation_forest/calibration_scores.csv \
  --detector ECOD outputs/ecod/validation_scores.csv outputs/ecod/calibration_scores.csv \
  --detector Autoencoder outputs/autoencoder/validation_scores.csv outputs/autoencoder/calibration_scores.csv \
  --log-scale Autoencoder \
  --timeline data/processed/timeline.csv --split validation \
  --out docs/figures/timelines/compare_validation.png
#    Cùng lệnh với --start 2020-06-04T12:00:00 --end 2020-06-08T12:00:00
#    cho docs/figures/timelines/compare_validation_E03.png
```

Tùy chọn chung: `--start`/`--end` cắt khung thời gian (đầu mút phải không tính),
`--quantile` đổi phân vị calibration (mặc định `0.99`). Với `timeline`,
`--threshold X` dùng ngưỡng cố định thay cho `--calibration-scores`. Với
`compare`, `--threshold NAME=X` cố định ngưỡng của một detector, khi đó cột
CALIBRATION của detector đó có thể là `-`. Khi #9 khóa ngưỡng, truyền ngưỡng
khóa bằng các tùy chọn này và đổi `--split test`.

`--persistence m/k` (cho `timeline` và `compare`, mặc định `1/1`) vẽ phút cảnh
báo theo đúng quy tắc của bộ chấm #23: phút `t` cảnh báo khi score vượt ngưỡng
và có ít nhất `m` trong `k` phút hợp lệ liên tiếp gần nhất vượt ngưỡng. Lịch sử
reset ở phút `is_valid=0` hoặc khi timeline thiếu phút. Mặt nạ được tính trên
cả split rồi mới cắt theo `--start`/`--end`, nên các phút đầu khung phóng to
vẫn giữ lịch sử như trong `python -m src.evaluate`. Số phút cảnh báo và số đợt
trên tiêu đề vì vậy khớp với báo cáo của bộ chấm trên cùng khung thời gian.
Với `1/1`, phút cảnh báo và số đợt giống hệt bản trước.

Ví dụ trên giao thức 2-Fold: Fold 1 `validation`, phóng to quanh `E01`, với
cấu hình `q=0.95`, `5/10` (cấu hình `BEST` của `--grid` cho Isolation Forest
trên Fold 1, chưa phải cấu hình khóa của #9):

```bash
python -m src.visualize compare \
  --detector "Isolation Forest" outputs/isolation_forest/fold1/seed42/validation_scores.csv outputs/isolation_forest/fold1/seed42/calibration_scores.csv \
  --detector ECOD outputs/ecod/fold1/validation_scores.csv outputs/ecod/fold1/calibration_scores.csv \
  --timeline data/processed/fold1/timeline.csv --split validation \
  --quantile 0.95 --persistence 5/10 \
  --start 2020-04-17T18:00:00 --end 2020-04-19T06:00:00 \
  --out docs/figures/timelines/fold1_compare_E01.png
```

## Cách đọc từng hình

Quy ước chung: vùng **hồng** là khoảng sự cố được báo cáo, vùng **xám gạch
chéo** là thời gian không có dữ liệu. Trục thời gian giữ nguyên mốc giờ trong
CSV gốc của UCI.

### Dữ liệu thô quanh sự cố (`raw_sensors_E0x.png`)

- Bảy panel, mỗi cảm biến một trục riêng với đơn vị: áp suất `bar` (TP2, TP3,
  H1, DV pressure, Reservoirs), nhiệt độ dầu `°C`, dòng motor `A`. Vẽ chung một
  trục sẽ làm các tín hiệu áp suất 0–10 bar dẹt xuống dưới nhiệt độ 40–90 °C.
- Đường bị ngắt và tô xám khi hai mẫu liên tiếp cách nhau quá 120 giây, đúng
  ngưỡng loại gap của #3. Một đoạn dốc thẳng sẽ không bao giờ là nội suy qua
  khoảng mất dữ liệu.
- Tiêu đề ghi số mẫu và tổng số phút không có dữ liệu trong khung vẽ.
- Ở trạng thái bình thường máy nén chạy theo chu kỳ nạp/xả: TP2, Motor current
  và DV pressure dao động dạng răng cưa, H1 nhảy giữa 0 và ~10 bar. Trong các
  sự cố rò khí, máy nén chạy liên tục: TP2 và dòng motor ở mức cao gần như
  không nghỉ, H1 về 0, nhiệt độ dầu tăng và giữ ở khoảng 73–90 °C. Ở E01 và
  E03, DV pressure giữ quanh 1–2 bar suốt sự cố; ở E04, TP3 và Reservoirs tụt
  dần từ ~10 xuống ~6 bar vì máy nén không giữ được áp.

### Timeline một detector (`if_validation*.png`)

- Đường xanh: score theo phút, càng cao càng bất thường. Đường bị ngắt ở các
  phút `is_valid=0` (không có score), các phút này được tô xám.
- Đường cam nét đứt: ngưỡng, ghi rõ nguồn (ví dụ `calibration Q99 = 0.627327`).
- Chấm đỏ: phút cảnh báo, tức `score > threshold` tại phút hợp lệ (thêm điều
  kiện `m/k` khi có `--persistence`; chú thích và tiêu đề ghi quy tắc đang dùng).
- Tiêu đề: số phút cảnh báo, số đợt cảnh báo (các phút cảnh báo liền nhau;
  một phút mất dữ liệu ngắt đợt) và số đợt nằm hoàn toàn ngoài khoảng sự cố,
  tính trong khung thời gian đang vẽ.

### So sánh detector (`compare_validation*.png`)

- Mỗi detector một panel với trục và ngưỡng riêng, vì score của các detector
  không cùng thang: Isolation Forest ∈ (0, 1], ECOD khoảng 25–125, Autoencoder
  là MSE trải nhiều bậc độ lớn (nên dùng `--log-scale`). Chỉ so sánh vị trí của
  score so với ngưỡng của chính detector đó, không so độ cao tuyệt đối giữa
  các panel.
- Panel cuối: mỗi hàng là các phút cảnh báo của một detector trên cùng trục
  thời gian, để thấy detector nào báo sớm hơn, phủ sự cố nhiều hơn, và báo
  ngoài sự cố ở đâu.
- Lệnh dừng nếu các detector không có cùng tập timestamp trên split và khung
  thời gian đã chọn.

## Hình hiện có

`docs/figures/timelines/`, tạo ngày 2026-12-06 từ bảng feature #3
(`features.csv` SHA256 `b2ffa27a…`), score Isolation Forest của PR #14, và
score ECOD/Autoencoder từ hai release nêu trên. Ngưỡng là Q99 của calibration
từng detector; đây chưa phải ngưỡng khóa của #9.

| File | Nội dung |
|---|---|
| `raw_sensors_E01.png` … `raw_sensors_E04.png` | 7 cảm biến thô ±6 giờ quanh từng sự cố |
| `if_validation.png` | Isolation Forest, toàn bộ validation |
| `if_validation_E03.png` | Isolation Forest, 2020-06-04 12:00 → 2020-06-08 12:00 |
| `compare_validation.png` | Isolation Forest, ECOD, Autoencoder trên toàn bộ validation |
| `compare_validation_E03.png` | Như trên, phóng to quanh E03 |

## Quan sát khi vẽ: đoạn dữ liệu thô bị "đứng"

Trên `compare_validation.png`, score của cả ba detector nằm ngang hoàn toàn
từ `2020-06-12T02:07` đến `17:08` và từ `2020-06-22T15:12` đến
`2020-06-25T05:10`. Đây không phải lỗi vẽ hay lỗi bảng feature: trong các
khoảng này CSV gốc vẫn có mẫu mỗi ~10 giây (không bị coi là gap), nhưng mọi
mẫu lặp lại đúng cùng một giá trị (ví dụ TP2 = 8.39 bar, nhiệt độ dầu
= 65.15 °C), nên mọi cửa sổ 5 phút cho cùng một vector đặc trưng với `std = 0`
và `slope = 0`.

Trên toàn bộ `features.csv` có 7 đoạn dài hơn 60 phút như vậy, tổng
10.109 dòng:

| Từ | Đến | Số dòng | Tập |
|---|---|---:|---|
| 2020-04-17 09:26 | 2020-04-18 00:20 | 895 | train (ngay trước E01, xem `raw_sensors_E01.png`) |
| 2020-04-20 04:54 | 2020-04-21 01:18 | 1,225 | train |
| 2020-05-26 09:25 | 2020-05-28 03:18 | 2,503 | train |
| 2020-06-12 02:07 | 2020-06-12 17:08 | 902 | validation |
| 2020-06-22 15:12 | 2020-06-25 05:10 | 3,719 | validation |
| 2020-07-21 13:50 | 2020-07-21 22:05 | 496 | test |
| 2020-07-22 06:49 | 2020-07-22 13:04 | 376 | test |

Ba đoạn đầu (4.623 dòng) nằm trong tập train tham chiếu dùng để fit cả bốn
detector. Audit #2 chỉ kiểm tra cảm biến hằng trên toàn chuỗi nên không bắt
các đoạn này. Có xử lý chúng hay không là quyết định của #3/#9; hình vẽ chỉ
ghi nhận hiện tượng.

## Hình so sánh 4 detector trên Fold 1 (cấu hình khóa của #9)

Score lấy từ các gói bàn giao #24: `mad-issue-24-2fold-v1`,
`ecod-issue-24-2fold-v1`, `isolation-forest-issue-24-2fold-v1` và
`autoencoder-issue-24-2fold-v1`. Isolation Forest và Autoencoder dùng seed 42.
Ngưỡng và quy tắc cảnh báo là cấu hình #9 đã khóa
(`docs/issue9/locked_config.json`, PR #32): phân vị calibration `q=0.90` và
persistence `5/10`.

```bash
D=(--detector MAD outputs/mad/fold1/validation_scores.csv outputs/mad/fold1/calibration_scores.csv
   --detector ECOD outputs/ecod/fold1/validation_scores.csv outputs/ecod/fold1/calibration_scores.csv
   --detector "Isolation Forest" outputs/isolation_forest/fold1/seed42/validation_scores.csv outputs/isolation_forest/fold1/seed42/calibration_scores.csv
   --detector Autoencoder outputs/autoencoder/fold1/seed42/validation_scores.csv outputs/autoencoder/fold1/seed42/calibration_scores.csv
   --log-scale Autoencoder --timeline data/processed/fold1/timeline.csv --split validation
   --quantile 0.90 --persistence 5/10)
python -m src.visualize compare "${D[@]}" --out docs/figures/timelines/fold1_compare_validation.png
python -m src.visualize compare "${D[@]}" --start 2020-04-17T18:00:00 --end 2020-04-19T06:00:00 --out docs/figures/timelines/fold1_compare_E01.png
python -m src.visualize compare "${D[@]}" --start 2020-05-29T12:00:00 --end 2020-05-30T12:00:00 --out docs/figures/timelines/fold1_compare_E02.png
```

![Fold 1 validation](figures/timelines/fold1_compare_validation.png)
![Fold 1 quanh E01](figures/timelines/fold1_compare_E01.png)
![Fold 1 quanh E02](figures/timelines/fold1_compare_E02.png)

Số phút cảnh báo và số đợt trên hình khớp `python -m src.evaluate` và bảng
`docs/issue9/README.md`:

| Detector | Phút cảnh báo (TP+FP) | Đợt | Đợt báo giả | FA/ngày |
|---|---:|---:|---:|---:|
| MAD | 3.254 | 461 | 340 | 10,10 |
| ECOD | 4.399 | 131 | 129 | 3,83 |
| Isolation Forest | 4.672 | 290 | 288 | 8,55 |
| Autoencoder | 4.622 | 183 | 181 | 5,38 |

Những điểm đọc được từ hình:

- **Phát hiện sự cố:** cả bốn detector đều phát hiện E01 và E02.
- **MAD phát hiện yếu nhất:** cảnh báo của MAD trong E01 bị vụn (nhiều đợt
  ngắn, recall 0,58).
- **Hai đoạn dài ngoài sự cố có nhãn,** khoảng 13–14/05 và 19–21/05, được cả
  bốn detector cảnh báo. Chúng chiếm phần lớn số phút báo giả. Nên kiểm tra dữ
  liệu thô ở hai đoạn này (#12) trước khi kết luận đó là báo giả.

Hình test Fold 2 (E03, E04) dùng cùng lệnh với timeline Fold 2,
`--split test` và `test_scores.csv` của bước 2 #9. Ngưỡng lấy từ
`calibration_scores.csv` của Fold 2.
